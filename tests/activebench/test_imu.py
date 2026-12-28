"""Calibrated inertial axes and causal delayed availability."""
import numpy as np
from scipy.spatial.transform import Rotation
from activebench.common.camera import CameraPose
from activebench.imu import ImuRecorder, SyntheticImuConfig, synthesize_imu


def test_delayed_measurement_never_queries_future_pose_or_releases_early():
    config = SyntheticImuConfig(synthesis='causal_delayed_centered_v2',
        accelerometer_noise_density=0, gyroscope_noise_density=0,
        accelerometer_random_walk=0, gyroscope_random_walk=0)
    recorder = ImuRecorder(config, 0)
    calls = []
    def pose(t):
        calls.append(t)
        return CameraPose.from_xyz_yaw_pitch([0, 0, 0])
    fixed = CameraPose.from_xyz_yaw_pitch([0, 0, 0])
    recorder.sample_until(.00999, pose, include_endpoint=True)
    assert calls == [0.] and recorder.packet(.00999, fixed).shape == (0, 7)
    recorder.sample_until(.01, pose)
    np.testing.assert_array_equal(recorder.packet(.01, fixed)[:, 0], [0.])
    assert calls == [0., .01]
    recorder.sample_until(.02, pose)
    np.testing.assert_array_equal(np.asarray(recorder.rows)[:, 0], [0., .01])
    assert recorder.available_times == [.01, .02]


def test_full_rotation_gravity_preserves_si_units():
    times = np.arange(101) / 100
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    rotation = Rotation.from_euler('xyz', [.4, -.3, .5]).as_matrix()
    poses[:, :3, :3] = rotation
    config = SyntheticImuConfig(accelerometer_noise_density=0, gyroscope_noise_density=0,
        accelerometer_random_walk=0, gyroscope_random_walk=0)
    samples = synthesize_imu(times, poses, config)
    np.testing.assert_allclose(samples[:, 1:4], 0, atol=1e-12)
    np.testing.assert_allclose(samples[:, 4:], np.tile(rotation.T @ [0, 9.81, 0], (len(times), 1)), atol=1e-10)
