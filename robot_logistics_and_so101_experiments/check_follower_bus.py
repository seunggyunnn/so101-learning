"""Read-only communication check for the six SO-101 follower motors."""

import argparse
import json
import time
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/ttyACM1")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--compare-calibration", action="store_true")
    parser.add_argument("--calibration-file", type=Path,
                        default=HF_LEROBOT_CALIBRATION / ROBOTS / "so_follower" / "my_follower_arm.json")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")

    names = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    motors = {
        name: Motor(i, "sts3215", MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES)
        for i, name in enumerate(names, start=1)
    }
    bus = FeetechMotorsBus(port=args.port, motors=motors)
    failures = 0
    try:
        # Bypass the all-motor handshake so a missing motor does not hide the others.
        bus.connect(handshake=False)
        print(f"Port: {args.port} | baudrate: {bus.get_baudrate()}")
        for round_number in range(1, args.rounds + 1):
            print(f"\n===== CHECK {round_number}/{args.rounds} =====")
            for name, motor in motors.items():
                try:
                    model = bus.ping(name, raise_on_error=True)
                    position = bus.read("Present_Position", name, normalize=False)
                    torque = bus.read("Torque_Enable", name, normalize=False)
                    voltage = bus.read("Present_Voltage", name, normalize=False)
                    print(f"ID {motor.id} {name:15s} OK | model={model} position_raw={position} "
                          f"torque={torque} voltage_raw={voltage}")
                except (ConnectionError, RuntimeError) as error:
                    failures += 1
                    print(f"ID {motor.id} {name:15s} FAILED | {error}")
            time.sleep(0.2)

        if args.compare_calibration:
            print(f"\n===== CALIBRATION COMPARISON =====\nSaved file: {args.calibration_file}")
            saved = json.loads(args.calibration_file.read_text())
            actual = bus.read_calibration()
            fields = ("homing_offset", "range_min", "range_max")
            for name, motor in motors.items():
                if name not in saved:
                    failures += 1
                    print(f"ID {motor.id} {name:15s} MISSING from saved calibration")
                    continue
                differences = [f"{field}: saved={saved[name][field]}, motor={getattr(actual[name], field)}"
                               for field in fields if saved[name][field] != getattr(actual[name], field)]
                if differences:
                    failures += 1
                    print(f"ID {motor.id} {name:15s} MISMATCH | " + " | ".join(differences))
                else:
                    print(f"ID {motor.id} {name:15s} MATCH")
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
    total_checks = 6 * args.rounds + (6 if args.compare_calibration else 0)
    print(f"\nRead-only check complete: {failures} failed checks out of {total_checks}.")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
