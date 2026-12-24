"""Create independent LeRobot v3 datasets with shortened idle episode boundaries."""

import argparse
import csv
import json
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats, sample_indices
from lerobot.datasets.utils import flatten_dict, write_info, write_stats


CAMERAS = ("observation.images.front", "observation.images.wrist")
THRESHOLD = 2.0


def idle_frames(values):
    """Find the first persistent departure from either endpoint pose."""
    smoothed = pd.DataFrame(values).rolling(5, center=True, min_periods=1).median().to_numpy()
    idle = []
    for poses in (smoothed, smoothed[::-1]):
        distance = np.max(np.abs(poses - np.median(poses[:5], axis=0)), axis=1)
        moved = distance > THRESHOLD
        sustained = np.flatnonzero(moved[:-2] & moved[1:-1] & moved[2:])
        idle.append(int(sustained[0]) if len(sustained) else len(poses))
    return idle


def image_statistics(histogram, count):
    """Compute sampled RGB statistics in LeRobot's (3, 1, 1) format."""
    bins = np.arange(256)
    totals = histogram.sum(axis=1)
    means = (histogram * bins).sum(axis=1) / totals
    stds = np.sqrt((histogram * (bins - means[:, None]) ** 2).sum(axis=1) / totals)
    cumulative = histogram.cumsum(axis=1)
    stats = {
        "min": np.argmax(histogram > 0, axis=1),
        "max": 255 - np.argmax(histogram[:, ::-1] > 0, axis=1),
        "mean": means,
        "std": stds,
    }
    for quantile in (1, 10, 50, 90, 99):
        stats[f"q{quantile:02d}"] = np.argmax(cumulative >= totals[:, None] * quantile / 100, axis=1)
    return {**{key: np.asarray(value).reshape(3, 1, 1) / 255.0 for key, value in stats.items()},
            "count": np.array([count])}


def trim_video(job):
    """Decode a source video once, write each retained episode losslessly."""
    source, output, fps, ranges = job
    ranges = sorted(ranges)
    results = {}
    time_base = Fraction(1, fps)
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        assert stream.average_rate == fps and stream.start_time == 0, source
        decoded = iter(container.decode(stream))
        for first, stop, episode in ranges:
            path = output / f"file-{episode:03d}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            sample = set(sample_indices(stop - first))
            histogram = np.zeros((3, 256), dtype=np.int64)
            written = 0
            with av.open(str(path), "w") as target:
                encoder = target.add_stream("libx264", rate=fps)
                encoder.width = stream.width
                encoder.height = stream.height
                encoder.pix_fmt = "yuv420p"
                encoder.time_base = time_base
                encoder.codec_context.thread_count = 2
                encoder.codec_context.gop_size = fps
                encoder.codec_context.max_b_frames = 0
                encoder.options = {"preset": "ultrafast", "crf": "0"}
                for frame in decoded:
                    source_index = round(frame.pts * frame.time_base * fps)
                    if source_index < first:
                        continue
                    if source_index != first + written:
                        raise ValueError(f"Frame discontinuity in {source}: {source_index} != {first + written}")
                    if written in sample:
                        rgb = frame.to_ndarray(format="rgb24")[::4, ::4]
                        for channel in range(3):
                            histogram[channel] += np.bincount(rgb[:, :, channel].ravel(), minlength=256)
                    frame = frame.reformat(format="yuv420p")
                    frame.pts = written
                    frame.time_base = time_base
                    for packet in encoder.encode(frame):
                        target.mux(packet)
                    written += 1
                    if written == stop - first:
                        break
                for packet in encoder.encode():
                    target.mux(packet)
            if written != stop - first:
                raise ValueError(f"Incomplete video for episode {episode}: {written} of {stop - first}")
            with av.open(str(path)) as check:
                video = check.streams.video[0]
                assert video.frames == written and video.average_rate == fps and video.start_time == 0, path
            results[episode] = image_statistics(histogram, len(sample))
    return results


def prepare_dataset(source, destination, workers):
    if destination.exists():
        raise FileExistsError(destination)
    stage = destination.with_name(destination.name + ".building")
    if stage.exists():
        raise FileExistsError(stage)
    info = json.loads((source / "meta/info.json").read_text())
    fps = info["fps"]
    data = pq.read_table(str(source / "data"))
    episodes = pq.read_table(str(source / "meta/episodes"))
    data_schema, episode_schema = data.schema, episodes.schema
    df = data.to_pandas().sort_values(["episode_index", "frame_index"])
    meta = {row["episode_index"]: row for row in episodes.to_pylist()}
    if len(meta) != info["total_episodes"] or len(df) != info["total_frames"]:
        raise ValueError(f"Inconsistent source metadata: {source}")
    stage.mkdir(parents=True)
    data_parts, metadata, manifest, all_stats = [], [], [], {}
    jobs = defaultdict(list)
    keep_state = round(0.4 * fps)
    keep_action = round(0.3 * fps)
    cursor = 0
    for episode, group in df.groupby("episode_index", sort=True):
        episode = int(episode)
        original = meta[episode]
        n = len(group)
        if n != original["length"] or not np.array_equal(group.frame_index, np.arange(n)):
            raise ValueError(f"Invalid frame sequence in episode {episode}")
        state_idle = idle_frames(np.stack(group["observation.state"]))
        action_idle = idle_frames(np.stack(group["action"]))
        # Preserve early commands and late motion, even when a boundary is already short.
        start, end = [max(0, min(s - keep_state, a - keep_action)) for s, a in zip(state_idle, action_idle)]
        # Some source recordings have fewer camera frames than robot samples.
        # Keep only timestamps that are available in both cameras.
        missing_video_frames = max(0, *(n - round((original[f"videos/{camera}/to_timestamp"]
                                                  - original[f"videos/{camera}/from_timestamp"]) * fps)
                                         for camera in CAMERAS))
        end = max(end, missing_video_frames)
        if n - start - end < 16:
            raise ValueError(f"Episode {episode} would be too short")
        sliced = group.iloc[start:n-end].copy()
        length = len(sliced)
        sliced["frame_index"] = np.arange(length, dtype=np.int64)
        sliced["timestamp"] = (np.arange(length) / fps).astype(np.float32)
        sliced["index"] = np.arange(cursor, cursor + length, dtype=np.int64)
        data_parts.append(pa.Table.from_pandas(sliced, schema=data_schema, preserve_index=False))
        ep = {key: value for key, value in original.items() if not key.startswith("stats/")}
        ep.update({"length": length, "data/chunk_index": 0, "data/file_index": 0,
                   "dataset_from_index": cursor, "dataset_to_index": cursor + length,
                   "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0})
        cursor += length
        for camera in CAMERAS:
            prefix = f"videos/{camera}"
            file_start = round(original[f"{prefix}/from_timestamp"] * fps)
            file_end = round(original[f"{prefix}/to_timestamp"] * fps)
            retained_end = file_start + n - end
            if retained_end > file_end:
                raise ValueError(f"Video length mismatch for {camera} episode {episode}")
            video = source / prefix / f"chunk-{original[f'{prefix}/chunk_index']:03d}" / f"file-{original[f'{prefix}/file_index']:03d}.mp4"
            jobs[(camera, video)].append((file_start + start, retained_end, episode))
            ep.update({f"{prefix}/chunk_index": 0, f"{prefix}/file_index": episode,
                       f"{prefix}/from_timestamp": 0.0, f"{prefix}/to_timestamp": length / fps})
        metadata.append(ep)
        numeric = {key: np.stack(sliced[key].to_numpy()) for key in data_schema.names}
        all_stats[episode] = compute_episode_stats(numeric, info["features"])
        manifest.append({"episode_index": episode, "original_frames": n, "removed_start_frames": start,
                         "removed_end_frames": end, "retained_frames": length, "source_missing_video_frames": missing_video_frames,
                         "estimated_start_idle_frames": state_idle[0]-start,
                         "estimated_end_idle_frames": state_idle[1]-end})
    print(f"{source.name}: {len(metadata)} episodes, {len(df)} -> {cursor} frames; {len(jobs)} video files to process", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(trim_video, (video, stage / "videos" / camera / "chunk-000", fps, ranges)): (camera, video)
                   for (camera, video), ranges in jobs.items()}
        for future in as_completed(futures):
            camera, video = futures[future]
            for episode, stats in future.result().items():
                all_stats[episode][camera] = stats
            print(f"  {source.name}: {camera.split('.')[-1]}/{video.name} done", flush=True)
    stats_list = []
    for ep in metadata:
        stats = all_stats[ep["episode_index"]]
        stats_list.append(stats)
        ep.update({key: value.tolist() for key, value in flatten_dict({"stats": stats}).items()})
    for relative, table in (("data/chunk-000/file-000.parquet", pa.concat_tables(data_parts)),
                            ("meta/episodes/chunk-000/file-000.parquet", pa.Table.from_pylist(metadata, schema=episode_schema))):
        path = stage / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
    shutil.copy2(source / "meta/tasks.parquet", stage / "meta/tasks.parquet")
    info["total_frames"] = cursor
    for camera in CAMERAS:
        info["features"][camera]["info"]["video.codec"] = "h264"
    write_info(info, stage)
    write_stats(aggregate_stats(stats_list), stage)
    with (stage / "meta/trim_manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    stage.rename(destination)
    print(f"Completed {destination}: {cursor} frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", default=["blue_zone_v2", "red_zone_v3"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    for name in args.datasets:
        source = Path("datasets") / name
        prepare_dataset(source, source.with_name(source.name + "_trimmed"), args.workers)


if __name__ == "__main__":
    main()
