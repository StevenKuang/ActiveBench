"""Explicit synthetic sync_wall execution of the held smooth takeoff profile.

No leases or physical wall-time claims are made. Execution receipts expose only
command identity and timing; executed geometry remains owned by the runner.
"""
import math

from activebench.api import ActionKind
from activebench.realtime_takeoff import TakeoffPath, get_profile

SCHEMA = "sync_timed_takeoff_execution_v1"


def execute_timed_takeoff(runner, state, action, provide_depth):
    spec = runner.spec
    if action.kind != ActionKind.TIMED_TAKEOFF:
        raise ValueError("named timed_takeoff action required")
    if spec.clock_mode != "sync_wall" or spec.capture_interval is not None or spec.collision != "none":
        raise ValueError("timed_takeoff requires sync_wall, capture_interval=None and collision=none")
    profile = get_profile(action.profile_id)
    if (not math.isfinite(spec.motion.speed) or not math.isfinite(spec.motion.yaw_rate)
            or spec.motion.speed < profile.peak_vertical_speed
            or spec.motion.yaw_rate < profile.peak_yaw_rate):
        raise ValueError("timed_takeoff exceeds configured controller motion limits")
    start = float(state.time)
    if not math.isfinite(start) or start < 0 or start >= spec.max_sim_time:
        raise ValueError("invalid timed_takeoff execution start")
    duration = min(profile.duration_s, max(0., spec.max_sim_time - start))
    end = start + duration
    path = TakeoffPath(state.pose, action.profile_id)

    def pose_at(stamp):
        return path.pose_at((stamp - start) / profile.duration_s)

    if runner.imu is not None:
        runner.imu.sample_until(end, pose_at, include_endpoint=True)
    if spec.reconstruction_interval is not None:
        stamp = state.next_reconstruction_time
        while stamp is not None and stamp <= end:
            if stamp < start - 1e-9:
                raise RuntimeError("reconstruction clock fell behind timed_takeoff")
            runner._capture_reconstruction(state, pose_at(stamp), stamp, provide_depth)
            stamp += spec.reconstruction_interval
        state.next_reconstruction_time = stamp
    fraction = duration / profile.duration_s
    state.path_length += path.distance_between(0., fraction)
    state.pose = path.pose_at(fraction)
    state.time = end
    completed = duration == profile.duration_s
    return dict(schema=SCHEMA, profile_id=action.profile_id,
        source_step=int(state.action_log[-1]["step"]), start_time_s=start,
        terminal_time_s=end, requested_duration_s=profile.duration_s,
        executed_duration_s=duration, status="completed" if completed else "deadline_truncated",
        completed=completed, clock_mode="sync_wall")
