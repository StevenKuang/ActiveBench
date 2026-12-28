"""MAGICIAN adapter v3 contracts: start-anchored lattice and executed-pose camera updates (CPU)."""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from activebench import registry
from activebench.adapters.magician import MagicianAgent, pose_to_magician
from activebench.adapters.magician_adapter_v3 import (PROTOCOL, MagicianAdapterV3, anchored_camera_bounds,
                                                      lattice_cost, lattice_counts)
from activebench.api import AgentAction
from activebench.common.camera import CameraPose

ROOT = Path(__file__).resolve().parents[2]
# H200 mp3d_17DRP5sb8fy: simulator scene AABB (Habitat y-up) and episode start.
MP3D_BBOX = np.array([[-11.593441, -0.127553, -5.392021], [4.757027, 2.678783, 2.886620]])
MP3D_START = np.array([-1.591, 1.105, -0.174])


def v2_counts(bbox, scale, spacing):
    # Verbatim arithmetic of MagicianAgent._author_settings (pinned v2).
    lo = (bbox[0] * scale).tolist()
    hi = (bbox[1] * scale).tolist()
    extent = np.asarray(hi) - np.asarray(lo)
    grid = [max(2, int(np.ceil(e / 9.0))) for e in extent]
    pose_dims = [max(2, int(round(e / spacing))) for e in extent]
    return lo, hi, grid, pose_dims


def node_centres(cam_lo, cam_hi, dims):
    step = (np.asarray(cam_hi) - np.asarray(cam_lo)) / np.asarray(dims)
    return [cam_lo[a] + (np.arange(dims[a]) + .5) * step[a] for a in range(3)]


def test_counts_equal_v2_and_mp3d_lattice_is_8x2x4():
    scale = 30. / float(np.mean(MP3D_BBOX[1] - MP3D_BBOX[0]))
    lo, hi, grid, dims = lattice_counts(MP3D_BBOX, scale, 6.5)
    old = v2_counts(MP3D_BBOX, scale, 6.5)
    assert np.allclose(lo, old[0]) and np.allclose(hi, old[1]) and grid == old[2] and dims == old[3]
    assert dims == [8, 2, 4]


def test_anchor_is_a_node_and_the_lattice_moves_less_than_half_a_step():
    scale = 30. / float(np.mean(MP3D_BBOX[1] - MP3D_BBOX[0]))
    lo, hi, _, dims = lattice_counts(MP3D_BBOX, scale, 6.5)
    anchor = MP3D_START * scale
    cam_lo, cam_hi, index = anchored_camera_bounds(lo, hi, dims, anchor)
    step = (hi - lo) / np.asarray(dims)
    assert np.allclose((cam_hi - cam_lo) / np.asarray(dims), step)
    assert np.all(np.abs(cam_lo - lo) <= step / 2 + 1e-9)
    centres = node_centres(cam_lo, cam_hi, dims)
    for axis in range(3):
        assert abs(centres[axis][index[axis]] - anchor[axis]) < 1e-9
        assert centres[axis].min() >= lo[axis] - 1e-9 and centres[axis].max() <= hi[axis] + 1e-9
    # v2 snapped this start to a node about 0.97 m away (study 2026-11-08); here the start is a node.
    v2_centres = node_centres(lo, hi, dims)
    v2_nearest = np.array([v2_centres[a][np.argmin(np.abs(v2_centres[a] - anchor[a]))] for a in range(3)])
    assert np.linalg.norm(v2_nearest - anchor) / scale > .5


def test_random_anchors_inside_bounds_keep_all_nodes_inside():
    rng = np.random.default_rng(3)
    for _ in range(200):
        lo = rng.uniform(-30, 0, 3)
        hi = lo + rng.uniform(5, 40, 3)
        dims = [int(v) for v in rng.integers(2, 9, 3)]
        anchor = rng.uniform(lo, hi)
        cam_lo, cam_hi, index = anchored_camera_bounds(lo, hi, dims, anchor)
        centres = node_centres(cam_lo, cam_hi, dims)
        for axis in range(3):
            assert abs(centres[axis][index[axis]] - anchor[axis]) < 1e-9
            assert lo[axis] - 1e-9 <= centres[axis].min() and centres[axis].max() <= hi[axis] + 1e-9


def test_vectorized_cost_selects_the_same_node_as_the_v2_loop():
    rng = np.random.default_rng(5)
    keys = ['[%d, %d, %d, %d, %d]' % (i, j, k, e, a) for i in range(3) for j in range(2) for k in range(3)
            for e in range(4) for a in range(6)]
    poses = {key: np.array([*(rng.uniform(-10, 10, 3)), -90 + 180 * (1 + int(key[-5])) / 5,
                            360 * int(key[-2]) / 6], dtype=np.float32) for key in keys}
    table = np.stack([poses[k].astype(np.float64) for k in keys])
    for _ in range(300):
        x, elev, azim = rng.uniform(-10, 10, 3), rng.uniform(-80, 80), rng.uniform(0, 360)
        best_key, best_cost = None, None
        target = np.asarray([*x, elev, azim])
        for key, p in poses.items():  # MagicianAgent._nearest_pose_idx
            azim_diff = min(abs(p[4] - azim), 360.0 - abs(p[4] - azim))
            cost = np.linalg.norm(p[:3] - target[:3]) + 0.05 * abs(p[3] - elev) + 0.05 * azim_diff
            if best_cost is None or cost < best_cost:
                best_key, best_cost = key, cost
        assert keys[int(np.argmin(lattice_cost(table, x, elev, azim)))] == best_key


def test_pinned_v2_adapter_is_untouched_and_v3_only_overrides_io_methods():
    tree = ast.parse((ROOT / 'src/activebench/adapters/magician_adapter_v3.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MagicianAdapterV3')
    overridden = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    assert overridden == {'__post_init__', '_reset_adapter_state', 'info', 'reset', 'export_reconstruction',
                          '_init_stack', '_author_settings', '_nearest_pose_idx', '_apply_executed_pose', 'act'}
    # The released planning cycle and frame ingestion stay v2's.
    for name in ('_plan_step', '_process_current_frame', '_write_frame', '_segment_hits_gt', '_set_camera_state'):
        assert getattr(MagicianAdapterV3, name) is getattr(MagicianAgent, name)


class FakeCamera:
    """Bookkeeping of MAGICIAN's Camera.update_camera (macarons_utils.py:4009-4048), n_interpolation_steps = 1."""

    def __init__(self, poses):
        import torch
        self.pose_space = {key: torch.tensor(value, dtype=torch.float32) for key, value in poses.items()}
        self.pose_history = {key: False for key in poses}
        self.updates = []

    def get_idx_from_key(self, key):
        import torch
        return torch.tensor([int(c) for c in key[1:-1].split(',')]).long()

    def key(self, idx):
        return str([int(v) for v in idx.tolist()])

    def get_pose_from_idx(self, idx):
        key = self.key(idx)
        return self.pose_space[key], self.pose_history[key]

    def update_camera(self, idx, interpolation_step=None):
        assert interpolation_step == 1
        self.cam_idx = idx
        self.pose_history[self.key(idx)] = True
        self.updates.append(self.key(idx))


def make_agent(monkeypatch, plan, tmp_path):
    monkeypatch.setattr(sys, 'path', list(sys.path))  # the adapter prepends its repo root
    agent = MagicianAdapterV3(scene_bbox=np.array([[0., 0., 0.], [3., 3., 3.]]), surface_samples_path='/unused.npz',
                              world_scale=10., repo_root=str(tmp_path))
    agent.reset(0)
    poses = {'[0, 0, 0, 0, 0]': [5., 5., 5., 0., 0.], '[1, 0, 0, 0, 0]': [15., 5., 5., 0., 0.]}
    camera = FakeCamera(poses)
    states = []

    def init_stack(observation):
        agent._camera = camera
        agent._anchor = np.asarray(observation.pose.position) * agent.world_scale
        agent._initialized = True
    monkeypatch.setattr(agent, '_init_stack', init_stack)
    monkeypatch.setattr(agent, '_check_intrinsics', lambda observation: None)
    monkeypatch.setattr(agent, '_write_frame', lambda observation: None)
    monkeypatch.setattr(agent, '_set_camera_state', lambda cam, x, elev, azim: states.append((list(x), elev, azim)))
    monkeypatch.setattr(agent, '_plan_step', lambda: camera.get_idx_from_key(plan.pop(0)))
    return agent, camera, states


def observe(position_units, yaw=np.pi, pitch=0.):
    pose = CameraPose.from_xyz_yaw_pitch(np.asarray(position_units, float) / 10., yaw=yaw, pitch=pitch)
    return SimpleNamespace(pose=pose)


def test_refused_command_updates_the_camera_with_the_reached_node_and_keeps_the_target_unvisited(monkeypatch, tmp_path):
    plan = ['[1, 0, 0, 0, 0]', '[1, 0, 0, 0, 0]']
    agent, camera, states = make_agent(monkeypatch, plan, tmp_path)
    action = agent.act(observe([5., 5., 5.]))
    assert action.kind == AgentAction.move_to(observe([15., 5., 5.]).pose).kind
    assert np.allclose(action.target.position, [1.5, .5, .5])
    assert camera.updates == []  # no simulator update before execution
    # Refused: the endpoint observation is still at node [0, 0, 0, 0, 0].
    agent.act(observe([5., 5., 5.]))
    assert camera.updates == ['[0, 0, 0, 0, 0]']
    assert camera.pose_history['[1, 0, 0, 0, 0]'] is False
    assert np.allclose(states[-1][0], [5., 5., 5.])
    assert agent._execution == dict(commands=2, endpoint_updates=1, reached_commanded_node=0, other_node=1)


def test_completed_and_partial_commands_record_the_measured_pose(monkeypatch, tmp_path):
    plan = ['[1, 0, 0, 0, 0]', '[0, 0, 0, 0, 0]', '[1, 0, 0, 0, 0]']
    agent, camera, states = make_agent(monkeypatch, plan, tmp_path)
    agent.act(observe([5., 5., 5.]))
    agent.act(observe([15., 5., 5.]))  # completed
    assert camera.updates == ['[1, 0, 0, 0, 0]'] and camera.pose_history['[1, 0, 0, 0, 0]']
    agent.act(observe([11., 5., 5.]))  # stopped 0.4 m short of [0,...]: nearest node is still [1, 0, 0, 0, 0]
    assert camera.updates[-1] == '[1, 0, 0, 0, 0]'
    assert np.allclose(states[-1][0], [11., 5., 5.])
    assert agent._execution['reached_commanded_node'] == 1 and agent._execution['other_node'] == 1


def test_protocol_and_registry_factory(monkeypatch):
    monkeypatch.setattr(sys, 'path', list(sys.path))  # the adapters prepend their repo root
    info = MagicianAdapterV3(scene_bbox=np.zeros((2, 3)) + [[0.] * 3, [1.] * 3],
                             surface_samples_path='/unused.npz').info()
    old = MagicianAgent(scene_bbox=np.zeros((2, 3)) + [[0.] * 3, [1.] * 3], surface_samples_path='/unused.npz').info()
    assert info.protocol == PROTOCOL and info.name == old.name == 'magician'
    assert (info.required_priors, info.required_services, info.needs_depth) == (
        old.required_priors, old.required_services, old.needs_depth)
    factory = registry._REGISTRY['magician-adapter-v3']['factory']
    agent = factory({'scene_bbox': [[0, 0, 0], [1, 1, 1]], 'surface_samples_path': '/s.npz', 'beam_width': 3,
                     'start_pose': [0, 0, 0, 0, 0], 'max_captures': 7})
    assert isinstance(agent, MagicianAdapterV3) and agent.beam_width == 3 and agent.max_captures == 7
    with pytest.raises(ValueError, match='surface_samples_path'):
        factory({'scene_bbox': [[0, 0, 0], [1, 1, 1]]})


def test_released_camera_bookkeeping_in_the_magician_environment():
    """Executed with the released Camera when the magician environment's macarons is importable."""
    macarons_utils = pytest.importorskip('macarons.utility.macarons_utils')
    pytest.importorskip('pytorch3d')
    import torch
    from activebench.adapters.magician import MagicianAgent as V2

    agent = MagicianAdapterV3(scene_bbox=MP3D_BBOX, surface_samples_path='/unused.npz')
    agent._anchor = MP3D_START * agent.world_scale
    settings = agent._author_settings(torch.device('cpu'))
    camera = macarons_utils.Camera(
        x_min=settings.camera.x_min, x_max=settings.camera.x_max, pose_l=settings.camera.pose_l,
        pose_w=settings.camera.pose_w, pose_h=settings.camera.pose_h, pose_n_elev=settings.camera.pose_n_elev,
        pose_n_azim=settings.camera.pose_n_azim, n_interpolation_steps=1, zfar=1000.,
        renderer=SimpleNamespace(rasterizer=SimpleNamespace(raster_settings=SimpleNamespace(image_size=(480, 640)))),
        device=torch.device('cpu'), contrast_factor=1., gathering_factor=.05, occupied_pose_data=None,
        save_dir_path='/tmp/unused')
    start = CameraPose.from_xyz_yaw_pitch(MP3D_START, yaw=0., pitch=0.)
    start_idx = agent._nearest_pose_idx(camera, start)
    start_pose, _ = camera.get_pose_from_idx(start_idx)
    assert np.allclose(start_pose[:3].numpy() / agent.world_scale, MP3D_START, atol=1e-5)
    camera.initialize_camera(start_idx)
    agent._camera = camera
    V2._set_camera_state(agent, camera, *pose_to_magician(start, agent.world_scale))
    neighbours = camera.get_neighboring_poses(pose_idx=camera.cam_idx)
    target = next(row for row in neighbours if int(row[0]) != int(start_idx[0]))
    agent._pending_idx = target
    agent._apply_executed_pose(SimpleNamespace(pose=start))  # refused: still at the start
    assert camera.cam_idx.tolist() == start_idx.tolist()
    assert camera.pose_history[camera.get_key_from_idx(target)] is False
    assert np.allclose(camera.X_cam_history[-1].numpy() / agent.world_scale, MP3D_START, atol=1e-5)
    assert np.allclose(camera.fov_camera.get_camera_center()[0].numpy() / agent.world_scale, MP3D_START, atol=1e-4)
