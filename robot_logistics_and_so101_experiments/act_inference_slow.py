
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
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors


# =========================
# 1. 기본 설정
# =========================

MODEL_PATH = Path("./models/act_red_v4_50000")

DEVICE = "cuda"
DURATION = 30
FPS = 15

JOINT_NAMES = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


# =========================
# 2. 실행 옵션
# =========================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--move",
    action="store_true",
)

parser.add_argument(
    "--n-action-steps",
    type=int,
    default=100,
)

args = parser.parse_args()


# =========================
# 3. ACT 모델 로딩
# =========================

config = PreTrainedConfig.from_pretrained(
    MODEL_PATH
)

config.device = DEVICE

if not 1 <= args.n_action_steps <= config.chunk_size:
    raise ValueError("Invalid n_action_steps")

config.n_action_steps = args.n_action_steps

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

print("\n===== ACT MODEL LOADED =====")
print("Model:", MODEL_PATH)
print("Device:", DEVICE)
print("Chunk size:", config.chunk_size)
print("N action steps:", config.n_action_steps)
print("Temporal ensemble:", config.temporal_ensemble_coeff)
print("Inference duration:", DURATION)
print("Target FPS:", FPS)


# =========================
# 4. 카메라 설정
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
# 5. 로봇 설정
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
# 6. 이미지 전처리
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
# 7. 실시간 추론
# =========================

try:

    robot.connect()

    print("\nRobot connected")

    if not args.move:

        print(
            "TEST MODE: "
            "No action commands will be sent."
        )

    else:

        print(
            f"Start inference: {DURATION} seconds"
        )

        print(
            "Press Ctrl+C to stop inference"
        )

    start_time = time.monotonic()
    last_print = -1
    frame_count = 0

    previous_sent_action = None

    # 테스트 전체에서 발생한 최대 오차 기록
    max_clip_error = np.zeros(6)
    max_tracking_error = np.zeros(6)

    with torch.inference_mode():

        while True:

            elapsed = (
                time.monotonic() - start_time
            )

            if elapsed >= DURATION:
                break

            loop_start = time.monotonic()


            # =========================
            # 현재 로봇 상태 읽기
            # =========================

            observation = robot.get_observation()

            current_state = np.array(
                [
                    observation[name]
                    for name in JOINT_NAMES
                ],
                dtype=np.float32,
            )

            if not np.isfinite(current_state).all():
                raise RuntimeError(
                    "Invalid robot state"
                )


            # =========================
            # 관절 추종 오차 확인
            # =========================

            tracking_error = None

            if previous_sent_action is not None:

                tracking_error = np.array([
                    previous_sent_action[name]
                    - observation[name]
                    for name in JOINT_NAMES
                ])

                max_tracking_error = np.maximum(
                    max_tracking_error,
                    np.abs(tracking_error),
                )


            # =========================
            # ACT 입력 구성
            # =========================

            state = torch.from_numpy(
                current_state
            ).unsqueeze(0)

            batch = {
                "observation.state": state,

                "observation.images.front":
                    image_to_tensor(
                        observation["front"]
                    ),

                "observation.images.wrist":
                    image_to_tensor(
                        observation["wrist"]
                    ),
            }


            # =========================
            # 정규화
            # =========================

            batch = preprocessor(batch)


            # =========================
            # ACT 행동 예측
            # =========================

            with torch.autocast(
                device_type="cuda",
                enabled=config.use_amp,
            ):

                action = policy.select_action(
                    batch
                )


            # =========================
            # 역정규화
            # =========================

            action = postprocessor(action)

            action = (
                action.detach()
                .float()
                .cpu()
                .numpy()
                .reshape(-1)
            )


            # =========================
            # 예측값 유효성 검사
            # =========================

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


            # =========================
            # Dry Run
            # =========================

            if not args.move:

                print("\nCurrent state:")

                for name in JOINT_NAMES:

                    print(
                        f"{name:22s}: "
                        f"{observation[name]:8.2f}"
                    )

                print("\nPredicted action:")

                for name, value in robot_action.items():

                    print(
                        f"{name:22s}: "
                        f"{value:8.2f}"
                    )

                print("\nDry-run test successful")

                break


            # =========================
            # 실제 로봇 제어
            # =========================

            if (
                time.monotonic() - start_time
                >= DURATION
            ):
                break

            sent_action = robot.send_action(
                robot_action
            )


            # =========================
            # 명령 제한 오차 확인
            # =========================

            clip_error = np.array([
                robot_action[name]
                - sent_action[name]
                for name in JOINT_NAMES
            ])

            max_clip_error = np.maximum(
                max_clip_error,
                np.abs(clip_error),
            )

            previous_sent_action = dict(sent_action)

            frame_count += 1


            # =========================
            # 실제 추론 FPS
            # =========================

            elapsed = (
                time.monotonic() - start_time
            )

            actual_fps = (
                frame_count / max(elapsed, 1e-6)
            )

            second = int(elapsed)


            # =========================
            # 1초마다 상태 출력
            # =========================

            if second != last_print:

                print(
                    f"\n===== "
                    f"{second}/{DURATION}s "
                    f"| FPS: {actual_fps:.1f} "
                    f"====="
                )

                for i, name in enumerate(JOINT_NAMES):

                    actual = float(
                        observation[name]
                    )

                    predicted = float(
                        robot_action[name]
                    )

                    sent = float(
                        sent_action[name]
                    )

                    clipping = predicted - sent

                    tracking = (
                        f"{tracking_error[i]:7.2f}"
                        if tracking_error is not None
                        else "    N/A"
                    )

                    print(
                        f"{name:20s} "
                        f"actual={actual:7.2f} "
                        f"pred={predicted:7.2f} "
                        f"sent={sent:7.2f} "
                        f"clip={clipping:7.2f} "
                        f"track={tracking}"
                    )

                last_print = second


            # =========================
            # FPS 유지
            # =========================

            loop_time = (
                time.monotonic() - loop_start
            )

            time.sleep(
                max(
                    0,
                    1.0 / FPS - loop_time,
                )
            )


except KeyboardInterrupt:

    print("\nInference stopped by user")


finally:

    if args.move and frame_count > 0:

        print("\n===== ERROR SUMMARY =====")

        for i, name in enumerate(JOINT_NAMES):

            print(
                f"{name:20s} "
                f"max_clip={max_clip_error[i]:7.2f} "
                f"max_track={max_tracking_error[i]:7.2f}"
            )

        print("Total frames:", frame_count)

    if robot.is_connected:

        robot.disconnect()

    print("\nInference finished")
    print("No episode data saved")
