"""A virtual camera-aligned IMU sampled from the runner's executed motion.

This is a kinematic sensor model, not a flight dynamics simulation. In
particular, velocity jumps at polyline corners become finite-difference
acceleration impulses. Never reconstruct this signal from sparse video poses
or commanded targets: neither records the executed path and stationary waits.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from activebench.convention import pose_to_c2w_cv


ONLINE_SYNTHESIS = ("causal_backward_v1", "causal_delayed_centered_v2")


@dataclass(frozen=True)
class SyntheticImuConfig:
    frequency: float = 100.0
    accelerometer_noise_density: float = 0.002
    gyroscope_noise_density: float = 0.0002
    accelerometer_random_walk: float = 0.0004
    gyroscope_random_walk: float = 0.00001
    synthesis: str = "centered_offline_v1"

    def __post_init__(self):
        if self.synthesis not in ("centered_offline_v1",) + ONLINE_SYNTHESIS:
            raise ValueError("unknown IMU synthesis: %r" % self.synthesis)
        for name, value in asdict(self).items():
            if name == "synthesis":
                continue
            if not np.isfinite(value) or value < 0 or (name == "frequency" and value <= 0):
                raise ValueError("IMU %s must be finite and %s" % (
                    name, "positive" if name == "frequency" else "non-negative"))


def synthesize_imu(times, poses_c2w, config, seed=0):
    """Return [seconds, gyro rad/s, specific force m/s²] in camera CV axes.

    f_b = R_wb.T @ (p_ddot_w - g_w); omega = log(R_i.T R_{i+1}) / dt.
    Habitat is Y-up. The virtual body is rigidly colocated with the camera,
    so T_camera_body is identity and there is no lever-arm acceleration.
    White noise densities use sigma/sqrt(dt), bias walks sigma*sqrt(dt).
    """
    from scipy.spatial.transform import Rotation

    times = np.asarray(times, dtype=np.float64)
    poses = np.asarray(poses_c2w, dtype=np.float64)
    if config.synthesis == "causal_backward_v1":
        if times.ndim != 1 or poses.shape != (len(times), 4, 4) or not len(times):
            raise ValueError("causal IMU synthesis needs time-ordered poses")
        stream = _CausalSynthesis(config, seed)
        return np.asarray([stream.append(t, p) for t, p in zip(times, poses)])
    if config.synthesis == "causal_delayed_centered_v2":
        if times.ndim != 1 or poses.shape != (len(times), 4, 4) or not len(times):
            raise ValueError("delayed IMU synthesis needs uniform executed poses")
        stream = _DelayedCenteredSynthesis(config, seed)
        rows = []
        for stamp, pose in zip(times, poses):
            row = stream.append(stamp, pose)
            if row is not None:
                rows.append(row)
        return np.asarray(rows, dtype=np.float64).reshape(-1, 7)
    if (times.ndim != 1 or len(times) < 3 or poses.shape != (len(times), 4, 4)
            or not np.isfinite(times).all() or not np.isfinite(poses).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("IMU synthesis needs >=3 finite, strictly time-ordered poses")
    rotations, positions = poses[:, :3, :3], poses[:, :3, 3]
    velocity = np.gradient(positions, times, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, times, axis=0, edge_order=2)
    specific_force = np.einsum("nji,nj->ni", rotations, acceleration - [0, -9.81, 0])
    dt = np.diff(times)
    relative = np.einsum("nji,njk->nik", rotations[:-1], rotations[1:])
    interval_gyro = Rotation.from_matrix(relative).as_rotvec() / dt[:, None]
    # Estimator interpolates measurements at interval boundaries. Center rates on
    # each sample, retaining one-sided endpoint estimates.
    gyro = np.vstack((interval_gyro[0],
                      (interval_gyro[:-1] * dt[1:, None]
                       + interval_gyro[1:] * dt[:-1, None]) / (dt[:-1] + dt[1:])[:, None],
                      interval_gyro[-1]))
    rng = np.random.default_rng(seed)
    sample_dt = np.r_[dt[0], dt]
    for signal, noise, walk in (
        (gyro, config.gyroscope_noise_density, config.gyroscope_random_walk),
        (specific_force, config.accelerometer_noise_density, config.accelerometer_random_walk),
    ):
        increments = rng.normal(size=signal.shape) * walk * np.sqrt(sample_dt[:, None])
        increments[0] = 0
        signal += np.cumsum(increments, axis=0)
        signal += rng.normal(size=signal.shape) * noise / np.sqrt(sample_dt[:, None])
    return np.column_stack((times, gyro, specific_force))


class _CausalSynthesis:
    """Immutable backward stencil, with one persistent per-sample RNG.

    v_i = (p_i-p_{i-1})/dt_i;
    a_i = 2*(v_i-v_{i-1})/(dt_i+dt_{i-1}). The velocity estimates
    live at interval midpoints; this nonuniform stencil is exact for quadratic
    positions after startup. Acceleration is delivered at the interval end.
    The first row assumes zero gyro/acceleration, and the first interval sets
    velocity without estimating acceleration (initial velocity is unknown).
    Rates/acceleration describe the completed interval and incur backward phase
    delay. Start/stop/corner jumps appear at the first affected interval, not
    before it. This discretization is not a smooth flight dynamics simulator.
    Startup white noise uses nominal 1/frequency; subsequent white noise and
    bias walks use actual dt, including declared off-grid boundary samples.
    Splitting the same timestamps into chunks cannot change RNG draw order.
    """

    def __init__(self, config, seed):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.previous_time = self.previous_pose = self.previous_velocity = None
        self.previous_dt = None
        self.gyro_bias = np.zeros(3)
        self.accel_bias = np.zeros(3)

    def append(self, stamp, pose):
        from scipy.spatial.transform import Rotation

        stamp, pose = float(stamp), np.asarray(pose, dtype=np.float64)
        if (not np.isfinite(stamp) or stamp < 0 or pose.shape != (4, 4)
                or not np.isfinite(pose).all()):
            raise ValueError("causal IMU needs finite non-negative timestamps and SE(3) poses")
        rotation = pose[:3, :3]
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)
                or not np.allclose(pose[3], [0, 0, 0, 1])):
            raise ValueError("causal IMU pose must be SE(3)")
        acceleration, gyro, velocity = np.zeros(3), np.zeros(3), None
        dt = 1.0 / self.config.frequency
        if self.previous_time is not None:
            dt = stamp - self.previous_time
            if dt <= 0:
                raise ValueError("causal IMU timestamps must strictly increase")
            velocity = (pose[:3, 3] - self.previous_pose[:3, 3]) / dt
            if self.previous_velocity is not None:
                acceleration = 2 * (velocity - self.previous_velocity) / (dt + self.previous_dt)
            relative = self.previous_pose[:3, :3].T @ rotation
            gyro = Rotation.from_matrix(relative).as_rotvec() / dt
        specific_force = rotation.T @ (acceleration - [0, -9.81, 0])
        # Draw every component even for zero noise so the recipe's stream is
        # stable under packetization; do not draw fresh batches per decision.
        draws = self.rng.normal(size=(4, 3))
        if self.previous_time is not None:
            self.gyro_bias += draws[0] * self.config.gyroscope_random_walk * np.sqrt(dt)
            self.accel_bias += draws[1] * self.config.accelerometer_random_walk * np.sqrt(dt)
        gyro += self.gyro_bias + draws[2] * self.config.gyroscope_noise_density / np.sqrt(dt)
        specific_force += self.accel_bias + draws[3] * self.config.accelerometer_noise_density / np.sqrt(dt)
        self.previous_time, self.previous_pose = stamp, pose.copy()
        self.previous_velocity = velocity
        self.previous_dt = dt
        row = np.r_[stamp, gyro, specific_force]
        row.setflags(write=False)
        return row


class _DelayedCenteredSynthesis:
    """Fixed-grid central signal released one grid period after measurement.

    Row k>=1 uses executed poses k-1,k,k+1; it is immutable and becomes
    available at (k+1)/frequency. Row0 assumes initial rest, checked against the
    first grid interval. No terminal/future pose is invented to flush a row.
    Noise and bias steps use fixed h and persistent per-row draws. This is an
    explicit kinematic discretization, pending native preintegration validation.
    """

    def __init__(self, config, seed):
        self.config = config
        self.h = 1. / config.frequency
        self.rng = np.random.default_rng(seed)
        self.history = []
        self.count = 0
        self.gyro_bias = np.zeros(3)
        self.accel_bias = np.zeros(3)

    def append(self, stamp, pose):
        from scipy.spatial.transform import Rotation

        pose = np.asarray(pose, dtype=np.float64)
        if (not np.isfinite(stamp) or stamp != self.count / self.config.frequency
                or pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8)
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-6)):
            raise ValueError("delayed IMU requires uniform time-zero grid and finite SE(3)")
        if self.count == 1 and not np.allclose(pose, self.history[0], atol=1e-10, rtol=0):
            raise ValueError("delayed IMU initial-rest contract violated in first grid interval")
        self.history.append(pose.copy())
        self.history = self.history[-3:]
        self.count += 1
        if self.count == 1:
            return None
        index = self.count - 2
        center = self.history[-2]
        gyro, acceleration = np.zeros(3), np.zeros(3)
        if index >= 1:
            previous, center, following = self.history
            acceleration = (following[:3, 3] - 2 * center[:3, 3] + previous[:3, 3]) / self.h**2
            gyro = (center[:3, :3].T @ previous[:3, :3]
                    @ Rotation.from_matrix(previous[:3, :3].T @ following[:3, :3]).as_rotvec()
                    / (2 * self.h))
        force = center[:3, :3].T @ (acceleration - [0, -9.81, 0])
        draws = self.rng.normal(size=(4, 3))
        if index > 0:
            self.gyro_bias += draws[0] * self.config.gyroscope_random_walk * np.sqrt(self.h)
            self.accel_bias += draws[1] * self.config.accelerometer_random_walk * np.sqrt(self.h)
        gyro += self.gyro_bias + draws[2] * self.config.gyroscope_noise_density / np.sqrt(self.h)
        force += self.accel_bias + draws[3] * self.config.accelerometer_noise_density / np.sqrt(self.h)
        row = np.r_[index / self.config.frequency, gyro, force]
        row.setflags(write=False)
        return row


class ImuRecorder:
    """Sample the executed path at IMU rate on the shared episode timeline."""

    def __init__(self, config, seed):
        self.config, self.seed = config, seed
        self.times, self.poses = [], []
        self.rows = []
        self._grid_index = 0
        self._grid_samples = 0
        self._endpoint_samples = 0
        self._packet_end = 0
        self._last_packet_time = None
        self._causal = (_CausalSynthesis(config, seed)
                        if config.synthesis == "causal_backward_v1" else None)
        self._delayed = (_DelayedCenteredSynthesis(config, seed)
                         if config.synthesis == "causal_delayed_centered_v2" else None)
        self.available_times = []

    def _append(self, stamp, pose):
        matrix = pose_to_c2w_cv(pose)
        if self._causal is not None:
            self.rows.append(self._causal.append(stamp, matrix))
        elif self._delayed is not None:
            row = self._delayed.append(stamp, matrix)
            if row is not None:
                self.rows.append(row)
                self.available_times.append(float(stamp))
        self.times.append(float(stamp))
        self.poses.append(matrix)

    def sample_until(self, end, pose_at, *, include_endpoint=False):
        if not np.isfinite(end) or end < 0:
            raise ValueError("IMU end time must be finite and non-negative")
        if self._delayed is not None:
            while self._grid_index / self.config.frequency <= end:
                stamp = self._grid_index / self.config.frequency
                self._append(stamp, pose_at(stamp))
                self._grid_index += 1
                self._grid_samples += 1
            # include_endpoint deliberately cannot change this fixed grid.
            return
        if self._causal is not None:
            # Grid index is independent of extra endpoint rows. Never call a
            # callback beyond end, even for floating-point-nearby grid ticks.
            while self._grid_index / self.config.frequency <= end:
                stamp = self._grid_index / self.config.frequency
                # Defer a grid tick immediately before an off-grid endpoint;
                # the exact endpoint takes its place without rewriting a row.
                if 0 < end - stamp <= 1e-9:
                    break
                self._grid_index += 1
                if not self.times or stamp > self.times[-1] + 1e-9:
                    self._append(stamp, pose_at(stamp))
                    self._grid_samples += 1
            if include_endpoint and (not self.times or end > self.times[-1]):
                if self.times and end - self.times[-1] <= 1e-9:
                    raise ValueError("IMU endpoint is too close to immutable prior row; sample execution with include_endpoint=True")
                self._append(end, pose_at(end))
                self._endpoint_samples += 1
            return
        index = len(self.times)
        while index / self.config.frequency <= end + 1e-10:
            stamp = index / self.config.frequency
            self.times.append(stamp)
            self.poses.append(pose_to_c2w_cv(pose_at(stamp)))
            index += 1

    def calibration(self):
        """Sensor-only metadata; never include trajectory or evaluator poses."""
        if self._causal is None and self._delayed is None:
            raise ValueError("online calibration requires synthesis='causal_backward_v1'")
        calibration = {
            "synthesis": self.config.synthesis, "imu_is_si_seconds": True,
            "sensor_frame": "camera_opencv", "T_camera_body": np.eye(4).tolist(),
            "gravity_world_m_s2": [0.0, -9.81, 0.0], "time_unit": "seconds",
            "gyro_unit": "rad/s", "accel_unit": "m/s^2", "seed": self.seed,
            "config": asdict(self.config),
            "derivative": "backward_interval_velocity_midpoint_acceleration",
            "startup": "row0 zero kinematic gyro/acceleration; first interval acceleration unknown, set zero",
            "phase": "gyro completed interval; acceleration between velocity midpoints, delivered at end; impulses after velocity jumps",
            "noise_timing": "nominal dt at startup, actual dt thereafter; persistent per-row RNG",
            "sampling": "uniform grid plus exact executed segment and observation endpoints; grid ticks within 1e-9 s of endpoint suppressed",
        }
        if self._delayed is not None:
            h = 1. / self.config.frequency
            calibration.update({
                "derivative": "fixed_grid_delayed_central_second_difference_and_transported_rotation_log",
                "delivery_latency_s": h, "sample_latency_s": h, "frequency_hz": self.config.frequency,
                "initial_rest_required_s": 2 * h,
                "startup": "initial row zero kinematic gyro/acceleration, released at h; pose(h)==pose(0) required",
                "phase": "measurement at grid center; delivered only when next executed grid pose exists",
                "availability_rule": "(round(time_s*frequency_hz)+1)/frequency_hz",
                "noise_timing": "fixed grid h for white noise and bias walk; persistent per-row RNG",
                "sampling": "strict uniform source/measurement grid; no off-grid endpoints or terminal flush",
            })
        return calibration

    def packet(self, end, final_pose):
        """New rows plus two preceding rows for interpolation/integration.

        Endpoint rows must be appended before advancing execution again. The
        returned read-only copy cannot mutate the authoritative saved rows.
        Repacketizing without extra endpoint timestamps is chunk invariant;
        adding off-grid endpoints changes the declared physical sample recipe.
        """
        if self._causal is None and self._delayed is None:
            raise ValueError("online IMU requires synthesis='causal_backward_v1'")
        if self._last_packet_time is not None and end < self._last_packet_time:
            raise ValueError("IMU packet snapshots must not go backwards")
        if self.times and self.times[-1] > end:
            raise ValueError("cannot packetize earlier than recorded IMU history")
        if self._delayed is not None:
            if not self.times:
                self.sample_until(0., lambda _: final_pose)
            if self._grid_index / self.config.frequency <= end:
                raise ValueError("delayed IMU packet needs executed source sampling through snapshot")
        else:
            self.sample_until(end, lambda _: final_pose, include_endpoint=True)
        start = max(0, self._packet_end - 2)
        rows = np.asarray(self.rows[start:], dtype=np.float64).reshape(-1, 7).copy()
        rows.setflags(write=False)
        self._packet_end, self._last_packet_time = len(self.rows), float(end)
        return rows

    def save(self, directory: Path, end, final_pose):
        if not self.times:
            self.sample_until(0.0, lambda _: final_pose)
        # Include an off-grid episode endpoint so all recorded RGB is covered.
        if self._delayed is not None:
            if self.times[-1] > end or self._grid_index / self.config.frequency <= end:
                raise ValueError("delayed IMU save requires recorded executed source history, no terminal flush")
            samples = np.asarray(self.rows).reshape(-1, 7)
        elif self._causal is not None:
            if self.times[-1] > end:
                raise ValueError("cannot finalize before recorded IMU history")
            self.sample_until(end, lambda _: final_pose, include_endpoint=True)
            samples = np.asarray(self.rows)
        elif end > self.times[-1] + 1e-9:
            self.times.append(float(end))
            self.poses.append(pose_to_c2w_cv(final_pose))
        if self._causal is None and self._delayed is None:
            samples = synthesize_imu(self.times, self.poses, self.config, self.seed)
        path = Path(directory) / "sensors/imu.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        online = self._causal is not None or self._delayed is not None
        np.savetxt(path, samples, delimiter=",", fmt="%.17g" if online else "%.12g",
                   header="time_s,gx_rad_s,gy_rad_s,gz_rad_s,ax_m_s2,ay_m_s2,az_m_s2")
        return {
            "path": "sensors/imu.csv", "source": "executed_kinematic_trajectory",
            "sensor_frame": "camera_opencv", "T_camera_body": np.eye(4).tolist(),
            "gravity_world_m_s2": [0.0, -9.81, 0.0], "time_unit": "seconds",
            "gyro_unit": "rad/s", "accel_unit": "m/s^2", "seed": self.seed,
            "samples": len(samples), "start_time_s": float(samples[0, 0]) if len(samples) else None,
            "end_time_s": float(samples[-1, 0]) if len(samples) else None, "config": asdict(self.config),
            "derivative": self.calibration()["derivative"] if online else "second_order_finite_difference",
            **({"calibration": self.calibration(), "online_rows_immutable": True,
                "packet_overlap_rows": 2,
                "latency_assumption": "benchmark synthesis/persistence excluded; consumption and RPC inside agent.act charged",
                "grid_samples": self._grid_samples,
                "offgrid_samples": self._endpoint_samples} if online else {}),
            **({"delivery_latency_s": 1. / self.config.frequency, "sample_latency_s": 1. / self.config.frequency,
                "grid_samples": len(samples), "source_pose_samples": len(self.times),
                "source_pose_watermark_s": self.times[-1],
                "measurement_watermark_s": float(samples[-1, 0]) if len(samples) else None,
                "availability_watermark_s": self.available_times[-1] if self.available_times else None,
                "pending_terminal_source_pose_samples": len(self.times) - len(samples),
                "terminal_uncovered_rgb_tail_s": end - samples[-1, 0] if len(samples) else end,
                "terminal_flush": False} if self._delayed is not None else {}),
            "limitation": "Piecewise constant motion has acceleration impulses; not UAV dynamics.",
        }
