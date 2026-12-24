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
# 기본 설정
# =========================

MODEL_PATH = Path("./models/act_red_zone_v3_60000")
TARGET_COLOR = "RED"

DEVICE = "cuda"
FPS = 30
DURATION = 30

MAX_RELATIVE_TARGET = 5.0

JOINT_NAMES = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]

ARM_JOINTS = JOINT_NAMES[:5]


# =========================
# 안전 점검 설정
# =========================

# 팔 관절 목표값과 실제값의 차이
ARM_ERROR_LIMIT = 15.0
ARM_ERROR_TIMEOUT = 0.5

# 매우 큰 오차가 발생하면 즉시 중단
ARM_HARD_ERROR_LIMIT = 35.0

# 그리퍼 닫기 방향 정체 감지
GRIPPER_ERROR_LIMIT = 5.0
GRIPPER_STALL_TIMEOUT = 0.7
GRIPPER_MIN_MOVEMENT = 0.8


# =========================
# 실행 옵션
# =========================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--move",
    action="store_true",
)

parser.add_argument(
    "--hardware-checked",
    action="store_true",
    help="Confirm hardware inspection is complete",
)

parser.add_argument(
    "--duration",
    type=float,
    default=DURATION,
)

args = parser.parse_args()

if not 0 < args.duration <= 30:
    parser.error("Duration must be between 0 and 30 seconds")

if args.move and not args.hardware_checked:
    parser.error(
        "Inspect the robot first, then use "
        "--move --hardware-checked"
    )


# =========================
# CUDA 및 모델 확인
# =========================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")

if not MODEL_PATH.is_dir():
    raise FileNotFoundError(MODEL_PATH)

print("GPU:", torch.cuda.get_device_name(0))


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
            "device": DEVICE,
        }
    },
)

print("\n===== ACT CONFIG =====")
print("Target:", TARGET_COLOR)
print("Model:", MODEL_PATH)
print("Chunk size:", config.chunk_size)
print("Action steps:", config.n_action_steps)
print("AMP:", config.use_amp)
print("Duration:", args.duration)
print("FPS:", FPS)

print("\nACT model loaded")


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

robot = SO101Follower(
    SO101FollowerConfig(
        port="/dev/ttyACM1",
        id="my_follower_arm",
        cameras=cameras,
        use_degrees=True,
        max_relative_target=MAX_RELATIVE_TARGET,
        disable_torque_on_disconnect=True,
    )
)


# =========================
# 이미지 전처리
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
# 안전 감시 클래스
# =========================

class SafetyMonitor:

    def __init__(self):

        self.arm_error_since = {
            name: None for name in ARM_JOINTS
        }

        self.gripper_reference = None
        self.gripper_stall_since = None

    def check(self, actual, predicted):

        now = time.monotonic()

        # -------------------------
        # 팔 관절 추종 오차 검사
        # -------------------------

        for name in ARM_JOINTS:

            error = abs(
                predicted[name] - actual[name]
            )

            if error >= ARM_HARD_ERROR_LIMIT:

                raise RuntimeError(
                    f"SAFETY STOP: {name} "
                    f"large error={error:.2f} deg"
                )

            if error > ARM_ERROR_LIMIT:

                if self.arm_error_since[name] is None:

                    self.arm_error_since[name] = now

                elif (
                    now - self.arm_error_since[name]
                    >= ARM_ERROR_TIMEOUT
                ):

                    raise RuntimeError(
                        f"SAFETY STOP: {name} "
                        f"persistent error={error:.2f} deg"
                    )

            else:

                self.arm_error_since[name] = None

        # -------------------------
        # 그리퍼 닫기 방향 정체 검사
        # -------------------------

        actual_gripper = actual["gripper.pos"]
        target_gripper = predicted["gripper.pos"]

        closing_error = (
            actual_gripper - target_gripper
        )

        if closing_error <= GRIPPER_ERROR_LIMIT:

            self.gripper_reference = None
            self.gripper_stall_since = None

            return

        # 닫기 명령과 실제 위치 차이가 큰 경우

        if self.gripper_reference is None:

            self.gripper_reference = actual_gripper
            self.gripper_stall_since = now

            return

        movement = abs(
            actual_gripper - self.gripper_reference
        )

        if movement >= GRIPPER_MIN_MOVEMENT:

            self.gripper_reference = actual_gripper
            self.gripper_stall_since = now

            return

        stalled_time = (
            now - self.gripper_stall_since
        )

        if stalled_time >= GRIPPER_STALL_TIMEOUT:

            raise RuntimeError(
                "SAFETY STOP: gripper closing stall "
                f"| actual={actual_gripper:.2f} "
                f"| target={target_gripper:.2f} "
                f"| duration={stalled_time:.2f}s"
            )


monitor = SafetyMonitor()

GRIPPER_MIN_TARGET = 13.0
GRIPPER_OPEN_THRESHOLD = 25.0

# 기존 정체 구간보다 낮게 설정한
# 실험용 추가 부하 감시 기준
GRIPPER_LOAD_ABORT_RAW = 300
GRIPPER_CURRENT_ABORT_RAW = 40

gripper_open_seen = False
gripper_clamp_count = 0


GRIPPER_MONITOR_INTERVAL = 0.15

last_gripper_monitor = 0.0

GRIPPER_TELEMETRY_REGISTERS = [
    "Present_Load",
    "Present_Current",
    "Present_Temperature",
    "Present_Voltage",
]


# Adaptive Action Execution
ACTION_HOLD_THRESHOLD = 8.0
ACTION_HOLD_TIMEOUT = 0.75

pending_action = None
pending_since = None

policy_steps = 0
hold_frames = 0



# =========================
# 추론 통계
# =========================

max_clip = np.zeros(6)
max_track = np.zeros(6)
total_frames = 0

previous_sent = None

start_time = None
last_print = -1

stop_reason = "Normal completion"
failed = False


# =========================
# 실시간 추론
# =========================

try:

    # 캘리브레이션이 다르면 자동 변경하지 않음
    robot.connect(calibrate=False)

    print("\nRobot connected")
    print("Calibrated:", robot.is_calibrated)

    if not robot.is_calibrated:
        raise RuntimeError("Calibration mismatch")

    policy.reset()

    if args.move:

        print("\n===== ACT MOVE MODE =====")

    else:

        print("\n===== DRY-RUN MODE =====")
        print("No action commands will be sent.")

    start_time = time.monotonic()

    with torch.inference_mode():

        while True:

            loop_start = time.monotonic()

            elapsed = loop_start - start_time

            if elapsed >= args.duration:
                break

            # -------------------------
            # 관측값 수집
            # -------------------------

            observation = robot.get_observation()

            actual = {
                name: float(observation[name])
                for name in JOINT_NAMES
            }

            state_array = np.array(
                [actual[name] for name in JOINT_NAMES],
                dtype=np.float32,
            )

            if not np.isfinite(state_array).all():

                raise RuntimeError(
                    "Invalid robot observation"
                )

            state = torch.from_numpy(
                state_array
            ).unsqueeze(0)

            batch = {
                "observation.state": state,
                "observation.images.front":
                    image_to_tensor(observation["front"]),
                "observation.images.wrist":
                    image_to_tensor(observation["wrist"]),
            }

            # -------------------------
            # 모델 추론
            # -------------------------

            if pending_action is None:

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

                if (
                    action.size != 6
                    or not np.isfinite(action).all()
                ):

                    raise RuntimeError(
                        "Invalid predicted action"
                    )

                predicted = dict(
                    zip(JOINT_NAMES, action.tolist())
                )

                policy_steps += 1

            else:

                predicted = pending_action.copy()
                hold_frames += 1

            # -------------------------
            # Dry-run
            # -------------------------

            if not args.move:

                print("\n===== DRY-RUN RESULT =====")

                for name in JOINT_NAMES:

                    error = (
                        predicted[name] - actual[name]
                    )

                    print(
                        f"{name:22s} "
                        f"actual={actual[name]:8.2f} "
                        f"pred={predicted[name]:8.2f} "
                        f"error={error:+8.2f}"
                    )

                stop_reason = "Dry-run completed"
                break

            # -------------------------
            # 추론 시간 및 안전 검사
            # -------------------------

            if (
                time.monotonic() - start_time
                >= args.duration
            ):
                break

            # 원래 모델 예측값 보존
            command = predicted.copy()

            # 실제 그리퍼가 열린 이후부터 보정 적용
            if actual["gripper.pos"] >= GRIPPER_OPEN_THRESHOLD:
                gripper_open_seen = True

            if gripper_open_seen:

                command["gripper.pos"] = max(
                    predicted["gripper.pos"],
                    GRIPPER_MIN_TARGET,
                )

                if (
                    command["gripper.pos"]
                    != predicted["gripper.pos"]
                ):
                    gripper_clamp_count += 1

            monitor_now = time.monotonic()


            if (
                monitor_now - last_gripper_monitor
                >= GRIPPER_MONITOR_INTERVAL
            ):

                telemetry = {}

                for register in GRIPPER_TELEMETRY_REGISTERS:

                    telemetry[register] = robot.bus.read(
                        register,
                        "gripper",
                        normalize=False,
                    )

                gripper_actual = actual["gripper.pos"]
                gripper_target = predicted["gripper.pos"]

                closing_gap = (
                    gripper_actual - gripper_target
                )

                print(
                    "[GRIPPER] "
                    f"actual={gripper_actual:.2f} "
                    f"target={gripper_target:.2f} "
                    f"cmd={command['gripper.pos']:.2f} "
                    f"gap={closing_gap:.2f} "

                    f"load_raw={telemetry['Present_Load']} "
                    f"current_raw={telemetry['Present_Current']} "
                    f"temp_raw={telemetry['Present_Temperature']} "
                    f"voltage_raw={telemetry['Present_Voltage']}"
                )

                last_gripper_monitor = monitor_now

                load = abs(telemetry["Present_Load"])
                current = abs(telemetry["Present_Current"])

                if (
                    load >= GRIPPER_LOAD_ABORT_RAW
                    or current >= GRIPPER_CURRENT_ABORT_RAW
                ):
                    raise RuntimeError(
                        "SAFETY STOP: gripper telemetry "
                        f"| load_raw={load} "
                        f"| current_raw={current}"
                    )


            monitor.check(actual, command)


            # 팔 관절의 최대 예측 위치 오차
            arm_gap = max(
                abs(predicted[name] - actual[name])
                for name in ARM_JOINTS
            )

            now = time.monotonic()

            if arm_gap > ACTION_HOLD_THRESHOLD:

                if pending_action is None:

                    pending_action = predicted.copy()
                    pending_since = now

                elif (
                    now - pending_since
                    >= ACTION_HOLD_TIMEOUT
                ):

                    raise RuntimeError(
                        "SAFETY STOP: action hold timeout "
                        f"| arm_gap={arm_gap:.2f} deg"
                    )

            else:

                pending_action = None
                pending_since = None


            # -------------------------
            # 이전 명령 추종 오차
            # -------------------------

            if previous_sent is not None:

                track = np.array([
                    previous_sent[name] - actual[name]
                    for name in JOINT_NAMES
                ])

            else:

                track = np.zeros(6)

            max_track = np.maximum(
                max_track,
                np.abs(track),
            )

            # -------------------------
            # 실제 로봇 제어
            # -------------------------

            sent = robot.send_action(command)

            sent = {
                name: float(sent[name])
                for name in JOINT_NAMES
            }

            clip = np.array([
                predicted[name] - sent[name]
                for name in JOINT_NAMES
            ])

            max_clip = np.maximum(
                max_clip,
                np.abs(clip),
            )

            previous_sent = sent.copy()
            total_frames += 1

            # -------------------------
            # 실시간 상태 출력
            # -------------------------

            elapsed = time.monotonic() - start_time
            second = int(elapsed)

            if second != last_print:

                actual_fps = (
                    total_frames / max(elapsed, 1e-6)
                )

                print(
                    f"\n===== {second}/{args.duration:.0f}s "
                    f"| FPS: {actual_fps:.1f} ====="
                )

                for i, name in enumerate(JOINT_NAMES):

                    print(
                        f"{name:22s} "
                        f"actual={actual[name]:7.2f} "
                        f"pred={predicted[name]:7.2f} "
                        f"sent={sent[name]:7.2f} "
                        f"clip={clip[i]:7.2f} "
                        f"track={track[i]:7.2f}"
                    )

                print(
                    "Action mode:",
                    "HOLD" if pending_action is not None
                    else "NEXT"
                )

                print(
                    f"Arm gap: {arm_gap:.2f} deg"
                    f" | Policy steps: {policy_steps}"
                    f" | Hold frames: {hold_frames}"
                )

                last_print = second

            loop_time = (
                time.monotonic() - loop_start
            )

            time.sleep(
                max(0, 1.0 / FPS - loop_time)
            )


except KeyboardInterrupt:

    stop_reason = "Stopped by user"
    print("\nInference stopped by user")


except Exception as e:

    failed = True
    stop_reason = str(e)

    print("\n===== INFERENCE ABORTED =====")
    print(type(e).__name__, e)


finally:

    # -------------------------
    # 종료 처리
    # -------------------------

    try:

        if robot.is_connected:

            robot.disconnect()

            print("\nRobot disconnected")

        elif robot.bus.is_connected:

            robot.bus.disconnect(
                disable_torque=True
            )

    except Exception as e:

        failed = True

        print("\n===== DISCONNECT ERROR =====")
        print(type(e).__name__, e)

        print(
            "WARNING: Torque release is NOT confirmed. "
            "Safely isolate motor power."
        )

    # 카메라 연결이 일부 남았을 경우 정리
    for camera in robot.cameras.values():

        try:

            if camera.is_connected:
                camera.disconnect()

        except Exception as e:

            print("Camera cleanup error:", e)
            failed = True

    # -------------------------
    # 최종 결과
    # -------------------------

    print("\n===== ERROR SUMMARY =====")

    for i, name in enumerate(JOINT_NAMES):

        print(
            f"{name:22s} "
            f"max_clip={max_clip[i]:7.2f} "
            f"max_track={max_track[i]:7.2f}"
        )

    print("\nTarget:", TARGET_COLOR)
    print("Total frames:", total_frames)
    print("Policy steps:", policy_steps)
    print("Hold frames:", hold_frames)
    print("Gripper clamp count:", gripper_clamp_count)

    print(
        "Hold ratio:",
        f"{100 * hold_frames / max(total_frames, 1):.1f}%"
    )
    print("Stop reason:", stop_reason)
    print("Inference loop finished")
    print("No episode data saved")

if failed:
    raise SystemExit(1)

