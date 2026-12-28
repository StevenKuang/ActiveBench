"""TRACE adapter contracts: the released horizon loop over ActiveBench frames (CPU)."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from activebench import registry
from activebench.adapters.trace import PROTOCOL, TraceAgent, closest_frames_to_waypoints
from activebench.api import ActionKind, StreamFrame
from activebench.common.camera import CameraIntrinsics, CameraPose
from activebench.convention import WORLD_YUP_TO_ZUP, pose_to_c2w_cv
from activebench.embodiment_receivers import configure_receiver, validate_receipt

ROOT = Path(__file__).resolve().parents[2]


def released_choice(frame_xyz, waypoint_xyz):
    """mapper.py:229-249 of the released code, transcribed with torch."""
    import torch
    wp = torch.tensor(np.asarray(waypoint_xyz, dtype=np.float32))
    pend = torch.tensor(np.asarray(frame_xyz, dtype=np.float32))
    d = (wp.unsqueeze(1) - pend.unsqueeze(0)).norm(dim=-1)
    seen = set()
    return [i for i in d.argmin(dim=1).tolist() if not (i in seen or seen.add(i))]


def test_waypoint_aligned_frame_choice_equals_the_release():
    rng = np.random.default_rng(1)
    for _ in range(200):
        frames = rng.uniform(-3, 3, (int(rng.integers(1, 60)), 3))
        waypoints = rng.uniform(-3, 3, (10, 3))
        assert closest_frames_to_waypoints(frames, waypoints) == released_choice(frames, waypoints)


def test_info_factory_and_receiver():
    agent = registry._REGISTRY['trace']['factory']({'scene_bbox': [[0, 0, 0], [1, 1, 1]], 'start_pose': [0] * 5,
                                                   'candidate_positions': None, 'mapper_overrides': {'x': 1}})
    assert isinstance(agent, TraceAgent) and agent.mapper_overrides == {'x': 1}
    info = agent.info()
    assert (info.name, info.protocol, info.required_services, info.required_priors, info.needs_depth) == (
        'trace', PROTOCOL, [], ['workspace_bounds'], True)
    limits = dict(schema='activebench_embodiment_limits_v1', max_speed_m_s=.5, max_yaw_rate_rad_s=np.pi / 3,
                  max_pitch_rate_rad_s=np.pi / 3, body_radius_m=.15, contact_margin_m=.005)
    # TRACE exposes voxel_map.safety_margin: the platform clearance (0.155 m) is installed over the released 0.15 m
    # (max(released, platform); both are a single cell of the 0.2 m lattice, so its planning is unchanged).
    returned, receipt = configure_receiver(agent, 'trace', limits, 'native_optional_v1')
    assert returned is agent and agent.mapper_overrides == {'x': 1, 'voxel_map': {'safety_margin': .155}}
    assert validate_receipt(receipt, 'trace', limits, 'native_optional_v1') is receipt


def test_adapter_never_reads_platform_feedback():
    tree = ast.parse((ROOT / 'src/activebench/adapters/trace.py').read_text())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {'action_feedback', 'execution_outcome'}


class FakeVoxel:
    def __init__(self):
        self.frames = []

    def update(self, frame, verbose=True):
        self.frames.append(frame)


class FakeGaussians:
    def __init__(self):
        self.batches, self.trained, self.post = [], [], []
        self.training_data = []

    def add_gaussians_batch(self, frames):
        self.batches.append(frames)

    def train(self, steps=None, do_post_processing=True):
        self.trained.append((steps, do_post_processing))

    def post_processing(self, num_new_frames=1):
        self.post.append(num_new_frames)


class FakePlanner:
    batch_train_steps = 12
    gaussian_samples_per_horizon = 10

    def __init__(self, terminate_after):
        import torch
        self.terminate_after = terminate_after
        self.plans = []
        self.pose = torch.eye(4)
        self.last_waypoint_poses = None

    def plan(self, maps, simulator, recorder):
        import torch
        assert simulator is None and recorder is None
        self.plans.append(self.pose.clone())
        target = self.pose.clone()
        target[0, 3] += 1.0
        self.pose = target  # the released planner adopts its planned endpoint
        self.last_waypoint_poses = torch.stack([self.plans[-1], target])
        return torch.stack([self.plans[-1], target])

    def should_terminate(self):
        return len(self.plans) >= self.terminate_after


def observation(x, stream=(), tmp=None):
    pose = CameraPose.from_xyz_yaw_pitch(np.array([x, 1.0, 0.0]), yaw=0., pitch=0.)
    rgb = np.full((4, 6, 3), 100, np.uint8)
    depth = np.full((4, 6), 2.0, np.float32)
    frames = []
    for i, sx in enumerate(stream):
        from PIL import Image
        Image.fromarray(rgb).save(tmp / ('s%.2f.png' % sx))
        np.save(tmp / ('s%.2f.npy' % sx), depth)
        frames.append(StreamFrame(CameraPose.from_xyz_yaw_pitch(np.array([sx, 1.0, 0.0]), yaw=0., pitch=0.), .1 * i,
                                  str(tmp / ('s%.2f.png' % sx)), str(tmp / ('s%.2f.npy' % sx))))
    return SimpleNamespace(rgb=rgb, depth=depth, pose=pose, intrinsics=CameraIntrinsics(6, 4, 3., 3., 2.5, 1.5),
                           stream_frames=frames, action_feedback={'status': 'rejected', 'reason': 'forbidden'})


def test_released_loop_over_stream_frames_and_measured_endpoint(monkeypatch, tmp_path):
    agent = TraceAgent(scene_bbox=[[-5, -1, -5], [5, 3, 5]], device='cpu')
    agent.reset(0)
    planner, voxel, gaussians = FakePlanner(terminate_after=3), FakeVoxel(), FakeGaussians()

    def init(obs):
        import torch
        agent._device = torch.device('cpu')
        agent._intrinsic = torch.eye(3)
        agent.planner, agent.voxel_map, agent.gaussian_map = planner, voxel, gaussians
        agent._initialized = True
    monkeypatch.setattr(agent, '_initialize', init)
    first = agent.act(observation(0.))
    assert first.kind == ActionKind.TRAJECTORY and first.capture_mode == 'last'
    assert voxel.frames == [] and len(agent._pending) == 1  # the start frame opens horizon 1
    # Horizon 1 flown with two stream frames; it stopped at x=0.6 instead of the planned x=1.0.
    agent.act(observation(.6, stream=(.2, .4), tmp=tmp_path))
    xs = [float((WORLD_YUP_TO_ZUP.T @ f['extrinsic'].numpy())[0, 3]) for f in voxel.frames]
    assert np.allclose(xs, [0., .2, .4, .6])
    assert gaussians.trained == [(12, False)] and gaussians.post == [len(gaussians.batches[0])]
    measured = WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(observation(.6).pose)
    assert np.allclose(planner.plans[-1].numpy(), measured, atol=1e-6)  # plan 2 starts at the measured endpoint
    # Horizon 2 completes; the planner reports convergence after its third plan only.
    action = agent.act(observation(1.6, stream=(1.,), tmp=tmp_path))
    assert action.kind == ActionKind.TRAJECTORY and len(planner.plans) == 3
    assert agent.act(observation(2.6, tmp=tmp_path)).kind == ActionKind.DONE
    assert agent._horizons == 3 and agent._frames_mapped == 4 + 2 + 1
