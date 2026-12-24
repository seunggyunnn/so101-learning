"""Match a post-release arm pose to a recorded return trajectory."""

import json
from pathlib import Path

import numpy as np


def check_act_deadline(elapsed, deadline, *, duration, release_grace, task_pending, replan_pending):
    """Allow one bounded extension to finish a grasp or confirmed release."""
    if elapsed < deadline:
        return deadline, False

    if deadline == duration and task_pending and release_grace > 0:
        deadline = duration + release_grace
        if elapsed < deadline:
            print(f"ACT GRACE: waiting for release and return | deadline={deadline:.1f}s")
            return deadline, False

    if replan_pending:
        raise RuntimeError("SAFETY STOP: replan did not complete before timeout")
    if deadline > duration:
        raise RuntimeError("SAFETY STOP: release or recorded return not completed within grace period")
    return deadline, True


def load_return_trajectories(color):
    path = Path(__file__).with_name("act_return_paths.json")
    data = json.loads(path.read_text())[color]
    return [(entry["episode_index"], np.asarray(entry["poses"], dtype=float))
            for entry in data["routes"]]


def match_return_trajectory(actual, home_pose, trajectories):
    """Return a nearby recorded suffix only after the caller confirms release."""
    if actual["gripper.pos"] > 5.0:
        return None

    arm_names = [name for name in home_pose if name != "gripper.pos"]
    current = np.array([actual[name] for name in arm_names], dtype=float)
    best = None
    for episode, poses in trajectories:
        errors = np.abs(poses - current)
        eligible = np.flatnonzero(np.max(errors, axis=1) <= 4.0)
        if not len(eligible):
            continue
        distances = np.linalg.norm(errors[eligible], axis=1)
        nearest = int(distances.argmin())
        if best is None or distances[nearest] < best[0]:
            index = int(eligible[nearest])
            best = (float(distances[nearest]), episode, poses[index:])

    if best is None:
        return None

    distance, episode, poses = best
    waypoints = []
    anchor = current
    for pose in poses:
        # Keep the demonstrated return shape without stopping on every video frame.
        if np.max(np.abs(pose - anchor)) >= 8.0:
            waypoints.append(pose)
            anchor = pose
    if np.max(np.abs(poses[-1] - anchor)) > 2.0:
        waypoints.append(poses[-1])

    route = []
    for pose in waypoints:
        waypoint = dict(zip(arm_names, pose.tolist()))
        waypoint["gripper.pos"] = home_pose["gripper.pos"]
        route.append(waypoint)

    return episode, distance, route
