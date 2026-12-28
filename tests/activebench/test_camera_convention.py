"""CameraPose direction convention: the camera looks along the pose frame's -z axis.

CameraPose.forward() keeps its historical meaning (the frame's +z axis, behind the camera) for existing callers and the
method's pinned port; the viewing direction is view_direction(pose), which is what the renderer and fusion path use
(pose_to_c2w_cv). The convention is documented in the activebench.common.camera module docstring."""
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.baselines import RandomAgent
from activebench.common.camera import CameraPose, view_direction
from activebench.convention import pose_to_c2w_cv

ANGLES = [(0.0, 0.0), (0.7, 0.0), (-2.4, 0.3), (3.0, -1.2), (1.57, 1.5)]


def test_yaw_zero_looks_along_world_minus_z():
    pose = CameraPose.from_xyz_yaw_pitch([1, 2, 3])
    assert np.allclose(view_direction(pose), [0, 0, -1])
    assert np.allclose(pose.forward(), [0, 0, 1])                      # historical: the frame's +z, behind the camera
    assert np.allclose(view_direction(CameraPose.from_xyz_yaw_pitch([0, 0, 0], yaw=np.pi / 2)), [-1, 0, 0])
    assert view_direction(CameraPose.from_xyz_yaw_pitch([0, 0, 0], pitch=0.4))[1] > 0   # +pitch looks up


@pytest.mark.parametrize('yaw,pitch', ANGLES)
def test_view_direction_is_the_renderer_and_fusion_optical_axis(yaw, pitch):
    pose = CameraPose.from_xyz_yaw_pitch([0.5, 1.0, -2.0], yaw=yaw, pitch=pitch)
    c2w_cv = pose_to_c2w_cv(pose)
    assert np.allclose(view_direction(pose), c2w_cv[:3, 2])           # OpenCV +z: the optical axis
    assert np.allclose(view_direction(pose), -pose.forward())
    assert np.isclose(np.linalg.norm(view_direction(pose)), 1.0)


def test_random_baseline_still_steps_where_the_camera_faces():
    """The only platform caller compensates (position - forward()); its behaviour is unchanged."""
    agent = RandomAgent()
    agent.reset(seed=4)
    pose = CameraPose.from_xyz_yaw_pitch([0, 1, 0], yaw=0.3, pitch=0.1)
    action = agent.act(SimpleNamespace(pose=pose, depth=np.full((9, 9), 5.0)))
    step = action.target.position - pose.position
    heading = CameraPose.from_xyz_yaw_pitch(pose.position, yaw=action.target.yaw, pitch=0.0)
    assert np.allclose(step, view_direction(heading) * agent.step_size)
