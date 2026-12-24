import argparse
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors


# =========================
# 설정
# =========================

MODEL_PATH = Path("./models/act_blue_zone_v2_20000")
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


parser = argparse.ArgumentParser()
parser.add_argument("--move", action="store_true")
args = parser.parse_args()


# =========================
# ACT 모델 로딩
# =========================

config = PreTrainedConfig.from_pretrained(MODEL_PATH)
config.device = DEVICE

policy = ACTPolicy.from_pretrained(
    MODEL_PATH,
    config=config,
)

policy.to(DEVICE)
policy.eval()
policy.reset()

preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=config,
    pretrained_path=str(MODEL_PATH),
    preprocessor_overrides={
        "device_processor": {
            "device": DEVICE
        }
    },
)

print("ACT model loaded")


# =========================
# 카메라 설정
# =========================

cameras = {
    "wrist": OpenCVCameraConfig(
        index_or_path=0,
        width=640,
        height=480,
        fps=30,
        fourcc="MJPG",
    ),
    "front": OpenCVCameraConfig(
        index_or_path=2,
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
    max_relative_target=5.0,
    disable_torque_on_disconnect=True,
)

robot = SO101Follower(robot_config)


# =========================
# 이미지 전처리
# =========================

def image_to_tensor(image):
    return (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .float()
        .div(255.0)
        .unsqueeze(0)
    )


# =========================
# 실시간 추론
# =========================

try:
    robot.connect()
    print("Robot connected")

    if not args.move:
        print("TEST MODE: No action commands will be sent.")
    else:
        print(f"Start inference: {DURATION} seconds")

    start_time = time.monotonic()
    last_print = -1

    with torch.inference_mode():

        while True:
            elapsed = time.monotonic() - start_time

            if elapsed >= DURATION:
                break

            loop_start = time.monotonic()

            observation = robot.get_observation()

            state = torch.tensor(
                [observation[name] for name in JOINT_NAMES],
                dtype=torch.float32,
            ).unsqueeze(0)

            batch = {
                "observation.state": state,
                "observation.images.front":
                    image_to_tensor(observation["front"]),
                "observation.images.wrist":
                    image_to_tensor(observation["wrist"]),
            }

            batch = preprocessor(batch)

            with torch.autocast(
                device_type="cuda",
                enabled=config.use_amp,
            ):
                action = policy.select_action(batch)

            action = postprocessor(action)

            action = (
                action.detach()
                .float()
                .cpu()
                .numpy()
                .reshape(-1)
            )

            if action.size != 6 or not np.isfinite(action).all():
                raise RuntimeError("Invalid predicted action")

            robot_action = {
                name: float(value)
                for name, value in zip(JOINT_NAMES, action)
            }

            if not args.move:
                print("Predicted action:", robot_action)
                print("Dry-run test successful")
                break

            if time.monotonic() - start_time >= DURATION:
                break

            robot.send_action(robot_action)

            second = int(time.monotonic() - start_time)

            if second != last_print:
                print(f"Inference: {second}/{DURATION}s")
                last_print = second

            loop_time = time.monotonic() - loop_start

            time.sleep(
                max(0, 1.0 / FPS - loop_time)
            )

except KeyboardInterrupt:
    print("\nInference stopped by user")

finally:
    if robot.is_connected:
        robot.disconnect()

    print("Inference finished")
    print("No episode data saved")
