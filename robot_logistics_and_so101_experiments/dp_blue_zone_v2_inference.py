import argparse
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.robots.so_follower import (
    SO101Follower,
    SO101FollowerConfig,
)
from lerobot.cameras.opencv.configuration_opencv import (
    OpenCVCameraConfig,
)
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.diffusion.modeling_diffusion import (
    DiffusionPolicy,
)
from lerobot.policies.factory import make_pre_post_processors


# =========================
# 기본 설정
# =========================

MODEL_PATH = Path("./models/diffusion_blue_zone_v2_20000")
TARGET_COLOR = "BLUE"

DEVICE = "cuda"
DURATION = 30
FPS = 30

JOINT_NAMES = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


# =========================
# 실행 옵션
# =========================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--move",
    action="store_true",
    help="Send predicted actions to the robot",
)

parser.add_argument(
    "--fp32",
    action="store_true",
    help="Disable mixed precision inference",
)

parser.add_argument(
    "--inference-steps",
    type=int,
    default=20,
    help="Number of diffusion inference steps",
)

args = parser.parse_args()

if not 1 <= args.inference_steps <= 100:
    parser.error("Inference steps must be between 1 and 100")


# =========================
# CUDA 확인
# =========================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")

print("GPU:", torch.cuda.get_device_name(0))

if not MODEL_PATH.is_dir():
    raise FileNotFoundError(MODEL_PATH)


# =========================
# Diffusion Policy 로딩
# =========================

print("\nLoading Diffusion Policy...")

config = PreTrainedConfig.from_pretrained(MODEL_PATH)

if config.type != "diffusion":
    raise RuntimeError("Model is not a Diffusion Policy")

config.device = DEVICE
config.num_inference_steps = args.inference_steps

policy = DiffusionPolicy.from_pretrained(
    MODEL_PATH,
    config=config,
)

policy.to(DEVICE)
policy.eval()
policy.reset()

use_amp = bool(config.use_amp) and not args.fp32


# =========================
# 전처리 / 후처리
# =========================

preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=config,
    pretrained_path=str(MODEL_PATH),
    preprocessor_overrides={
        "device_processor": {
            "device": DEVICE,
        }
    },
)

print("\n===== DIFFUSION POLICY CONFIG =====")
print("Target:", TARGET_COLOR)
print("Model:", MODEL_PATH)
print("Device:", DEVICE)
print("AMP:", use_amp)
print("Observation steps:", config.n_obs_steps)
print("Horizon:", config.horizon)
print("Action steps:", config.n_action_steps)
print("Train timesteps:", config.num_train_timesteps)
print("Inference steps:", config.num_inference_steps)
print("Duration:", DURATION)
print("Target FPS:", FPS)

print("\nDiffusion Policy loaded")


# =========================
# 카메라 설정
# =========================

cameras = {
    "front": OpenCVCameraConfig(
        index_or_path=2,
        width=640,
        height=480,
        fps=30,
        fourcc="MJPG",
    ),
    "wrist": OpenCVCameraConfig(
        index_or_path=0,
        width=640,
        height=480,
        fps=30,
        fourcc="MJPG",
    ),
}


# =========================
# 로봇 설정
# =========================

robot_config = SO101FollowerConfig(
    port="/dev/ttyACM1",
    id="my_follower_arm",
    cameras=cameras,
    use_degrees=True,
    max_relative_target=5.0,
    disable_torque_on_disconnect=True,
)

robot = SO101Follower(robot_config)


# =========================
# 이미지 변환
# =========================

def image_to_tensor(image):
    return (
        torch.from_numpy(
            np.ascontiguousarray(image)
        )
        .permute(2, 0, 1)
        .float()
        .div(255.0)
        .unsqueeze(0)
    )


# =========================
# 실시간 추론
# =========================

total_frames = 0
total_policy_time = 0.0
max_policy_time = 0.0

start_time = None
last_print = -1

try:
    robot.connect()

    print("\nRobot connected")
    print("Calibrated:", robot.is_calibrated)

    if not robot.is_calibrated:
        raise RuntimeError("Calibration mismatch")

    if args.move:
        print(f"\nStart {TARGET_COLOR} inference")
        print(f"Duration: {DURATION} seconds")
    else:
        print("\nTEST MODE")
        print("No action commands will be sent.")

    policy.reset()

    torch.cuda.reset_peak_memory_stats()

    start_time = time.monotonic()

    with torch.inference_mode():

        while True:

            elapsed = time.monotonic() - start_time

            if elapsed >= DURATION:
                break

            loop_start = time.monotonic()

            # -------------------------
            # 로봇 상태 / 이미지 수집
            # -------------------------

            observation = robot.get_observation()

            state = torch.tensor(
                [
                    observation[name]
                    for name in JOINT_NAMES
                ],
                dtype=torch.float32,
            ).unsqueeze(0)

            if not torch.isfinite(state).all():
                raise RuntimeError("Invalid robot state")

            batch = {
                "observation.state": state,
                "observation.images.front":
                    image_to_tensor(observation["front"]),
                "observation.images.wrist":
                    image_to_tensor(observation["wrist"]),
            }

            # -------------------------
            # 전처리
            # -------------------------

            batch = preprocessor(batch)

            # -------------------------
            # Diffusion Policy 추론
            # -------------------------

            torch.cuda.synchronize()

            policy_start = time.monotonic()

            with torch.autocast(
                device_type="cuda",
                enabled=use_amp,
            ):
                action = policy.select_action(batch)

            action = postprocessor(action)

            torch.cuda.synchronize()

            policy_time = (
                time.monotonic() - policy_start
            )

            total_policy_time += policy_time

            max_policy_time = max(
                max_policy_time,
                policy_time,
            )

            # -------------------------
            # 행동 변환
            # -------------------------

            action = (
                action.detach()
                .float()
                .cpu()
                .numpy()
                .reshape(-1)
            )

            if (
                action.size != 6
                or not np.isfinite(action).all()
            ):
                raise RuntimeError(
                    "Invalid predicted action"
                )

            robot_action = {
                name: float(value)
                for name, value in zip(
                    JOINT_NAMES,
                    action,
                )
            }

            # -------------------------
            # Dry-run
            # -------------------------

            if not args.move:

                total_frames += 1

                print("\n===== PREDICTED ACTION =====")

                for name, value in robot_action.items():
                    print(f"{name:22s}: {value:8.2f}")

                print(
                    f"\nPolicy time: "
                    f"{policy_time * 1000:.2f} ms"
                )

                print("Dry-run test successful")

                break

            # -------------------------
            # 추론 시간 확인
            # -------------------------

            if (
                time.monotonic() - start_time
                >= DURATION
            ):
                break

            # -------------------------
            # 실제 로봇 제어
            # -------------------------

            robot.send_action(robot_action)

            total_frames += 1

            elapsed = time.monotonic() - start_time
            second = int(elapsed)

            # -------------------------
            # 상태 출력
            # -------------------------

            if second != last_print:

                current_fps = (
                    total_frames / max(elapsed, 1e-6)
                )

                memory = (
                    torch.cuda.memory_allocated()
                    / 1024**2
                )

                print(
                    f"[{second:02d}/{DURATION}s] "
                    f"FPS: {current_fps:.1f} | "
                    f"Policy: {policy_time * 1000:.1f}ms | "
                    f"VRAM: {memory:.0f}MB"
                )

                last_print = second

            # -------------------------
            # FPS 제한
            # -------------------------

            loop_time = (
                time.monotonic() - loop_start
            )

            time.sleep(
                max(0, 1.0 / FPS - loop_time)
            )


except KeyboardInterrupt:

    print("\nInference stopped by user")


finally:

    end_time = time.monotonic()

    if robot.is_connected:
        robot.disconnect()

    print("\n===== INFERENCE SUMMARY =====")

    print("Target:", TARGET_COLOR)
    print("Total frames:", total_frames)

    if start_time is not None:

        elapsed = end_time - start_time

        print(f"Elapsed: {elapsed:.2f}s")

        if total_frames > 0:

            print(
                f"Average FPS: "
                f"{total_frames / max(elapsed, 1e-6):.2f}"
            )

    if total_frames > 0:

        print(
            f"Average policy time: "
            f"{total_policy_time / total_frames * 1000:.2f}ms"
        )

        print(
            f"Max policy time: "
            f"{max_policy_time * 1000:.2f}ms"
        )

    print(
        f"Peak PyTorch VRAM: "
        f"{torch.cuda.max_memory_allocated() / 1024**2:.0f}MB"
    )

    print("\nInference finished")
    print("No episode data saved")

