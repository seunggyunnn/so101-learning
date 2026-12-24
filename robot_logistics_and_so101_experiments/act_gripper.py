"""Position-limited cube grasp control for the ACT pick-and-place task."""

import time


class CubeGraspController:
    # The recorded blue/red cube grasps settle around 12.4–13.2.
    OPEN_THRESHOLD = 25.0
    CONTACT_MIN = 12.0
    CONTACT_MAX = 14.0
    CONTACT_SETTLE_SECONDS = 0.25
    HOLD_CLOSING_OFFSET = 2.0

    # Existing limits from act_red_zone_v3_60000_gripper_control.py.
    LOAD_ABORT_RAW = 300
    CURRENT_ABORT_RAW = 40
    TELEMETRY_INTERVAL = 0.15

    def __init__(self, closing_error_limit, min_movement):
        self.closing_error_limit = closing_error_limit
        self.min_movement = min_movement
        self.open_seen = False
        self.reference = None
        self.stable_since = None
        self.hold_target = None
        self.last_telemetry = None
        self.release_completed = False

    def command(self, robot, actual, predicted):
        now = time.monotonic()

        if self.hold_target is not None and actual >= self.CONTACT_MAX + self.closing_error_limit:
            print("GRIPPER RELEASE: measured opening")
            self.release_completed = True
            self.hold_target = None
            self.open_seen = False
            self.reference = None
            self.stable_since = None
            self.last_telemetry = None

        if actual >= self.OPEN_THRESHOLD:
            self.open_seen = True
            self.hold_target = None
            self.reference = None
            self.stable_since = None
            self.last_telemetry = None

        if self.hold_target is not None:
            if now - self.last_telemetry >= self.TELEMETRY_INTERVAL:
                load = abs(robot.bus.read("Present_Load", "gripper", normalize=False, num_retry=1))
                current = abs(robot.bus.read("Present_Current", "gripper", normalize=False, num_retry=1))
                if load >= self.LOAD_ABORT_RAW or current >= self.CURRENT_ABORT_RAW:
                    raise RuntimeError(f"SAFETY STOP: gripper telemetry | load_raw={load} current_raw={current}")
                self.last_telemetry = now
            return max(predicted, self.hold_target)

        possible_contact = (
            self.open_seen
            and self.CONTACT_MIN <= actual <= self.CONTACT_MAX
            and actual - predicted > self.closing_error_limit
        )
        if not possible_contact:
            self.reference = None
            self.stable_since = None
            return predicted

        if self.reference is None or abs(actual - self.reference) >= self.min_movement:
            self.reference = actual
            self.stable_since = now
            return predicted

        if now - self.stable_since >= self.CONTACT_SETTLE_SECONDS:
            # Maintain a fixed, small closing offset; do not ratchet the target tighter.
            self.hold_target = max(predicted, actual - self.HOLD_CLOSING_OFFSET)
            self.release_completed = False
            self.last_telemetry = now
            print(f"GRIPPER CONTACT: actual={actual:.2f} pred={predicted:.2f} hold={self.hold_target:.2f}")
            return self.hold_target

        return predicted
