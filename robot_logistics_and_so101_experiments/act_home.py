"""Move an SO-101 follower to a known ACT episode starting pose."""

import time

import numpy as np


def move_to_home(robot, home_pose, *, monitor, fps, max_relative_target,
                 gripper_stall_timeout, gripper_min_movement, phase, previous_action=None):
    """Return to the pose using rate-limited position commands and feedback.

    The caller must confirm that the path is clear before enabling auto-home.
    A failed or interrupted return raises an exception instead of starting ACT.
    """
    joint_names = list(home_pose)
    target = np.array([home_pose[name] for name in joint_names], dtype=float)
    if not np.isfinite(target).all():
        raise ValueError("Invalid home pose")

    # Body joints use degrees; the gripper uses LeRobot's normalized position.
    period = 1.0 / fps
    max_step = 15.0 * period
    tolerance = 2.0
    stable_seconds = 0.4
    stall_seconds = np.full(len(joint_names), 2.0)
    timeout_seconds = 30.0
    progress_threshold = np.full(len(joint_names), 0.5)
    gripper_index = joint_names.index("gripper.pos")
    stall_seconds[gripper_index] = gripper_stall_timeout
    progress_threshold[gripper_index] = gripper_min_movement

    print(f"\n===== AUTO HOME: {phase} =====")
    print("Home target:", home_pose)

    started = time.monotonic()
    previous_sent = None
    if previous_action is not None:
        previous_sent = np.array([previous_action[name] for name in joint_names], dtype=float)
        if not np.isfinite(previous_sent).all():
            raise ValueError("Invalid previous action")
    progress_reference = None
    progress_since = None
    stable_since = None

    while True:
        loop_start = time.monotonic()
        if loop_start - started >= timeout_seconds:
            raise RuntimeError(f"AUTO HOME STOP ({phase}): timeout")

        observation = robot.get_observation()
        actual = np.array([observation[name] for name in joint_names], dtype=float)
        if not np.isfinite(actual).all():
            raise RuntimeError(f"AUTO HOME STOP ({phase}): invalid observation")

        now = time.monotonic()
        if now - started >= timeout_seconds:
            raise RuntimeError(f"AUTO HOME STOP ({phase}): timeout")
        actual_dict = dict(zip(joint_names, actual.tolist()))
        if progress_reference is None:
            if previous_sent is None:
                previous_sent = actual.copy()
            progress_reference = actual.copy()
            progress_since = np.full(len(joint_names), now)

        # Monitor the last commanded position rather than the distant final pose.
        monitor.check(actual_dict, dict(zip(joint_names, previous_sent.tolist())))

        error = np.abs(target - actual)
        at_home = error <= tolerance
        progressed = np.abs(target - progress_reference) - error >= progress_threshold
        progress = at_home | progressed
        progress_reference[progress] = actual[progress]
        progress_since[progress] = now

        stalled = (~at_home) & (now - progress_since >= stall_seconds)
        if stalled.any():
            name = joint_names[int(np.flatnonzero(stalled)[0])]
            raise RuntimeError(f"AUTO HOME STOP ({phase}): {name} made no progress")

        if at_home.all():
            if stable_since is None:
                stable_since = now
            elif now - stable_since >= stable_seconds:
                print(f"AUTO HOME COMPLETE ({phase}) | max error={error.max():.2f}")
                return dict(zip(joint_names, previous_sent.tolist()))
        else:
            stable_since = None

        # Enforce both the command slew limit and the relative target cap.
        lower = np.maximum(previous_sent - max_step, actual - max_relative_target)
        upper = np.minimum(previous_sent + max_step, actual + max_relative_target)
        if np.any(lower > upper):
            name = joint_names[int(np.flatnonzero(lower > upper)[0])]
            raise RuntimeError(f"AUTO HOME STOP ({phase}): {name} tracking gap too large")
        command = np.clip(target, lower, upper)
        sent = robot.send_action(dict(zip(joint_names, command.tolist())))
        previous_sent = np.array([sent[name] for name in joint_names], dtype=float)
        if not np.isfinite(previous_sent).all():
            raise RuntimeError(f"AUTO HOME STOP ({phase}): invalid sent action")

        time.sleep(max(0.0, period - (time.monotonic() - loop_start)))
