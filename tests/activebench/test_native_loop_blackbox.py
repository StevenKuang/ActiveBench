"""Public-boundary contract doubles only; these tests are not native/GPU qualification."""
from types import SimpleNamespace
import os
import threading
import time

import numpy as np
import pytest

from activebench.common.camera import CameraPose
from activebench.convention import WORLD_YUP_TO_ZUP, pose_to_c2w_cv
from activebench.adapters.native_loop_blackbox import (
    NativeLoopBlackboxAgent, NativeLoopChannel, PublicRecorderBridge, UnsupportedExecutionFeedback,
)


def observation(x=0.):
    return SimpleNamespace(pose=CameraPose.from_xyz_yaw_pitch([x, 0., 0.], yaw=0., pitch=0.),
                           rgb=np.zeros((2, 2, 3), np.uint8), depth=np.ones((2, 2), np.float32),
                           intrinsics=SimpleNamespace(width=2, height=2, fx=1., fy=1., cx=.5, cy=.5), time=x)


def matrix(x):
    return WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(observation(x).pose)


def agent_with_loop(monkeypatch, *, error=None):
    agent = NativeLoopBlackboxAgent('activegs', [[-1, -1, -1], [1, 1, 1]], operation_timeout_s=2.)
    agent.begin_episode(dict(deadline_monotonic_s=time.monotonic() + 3.))
    calls = []
    class NativeRecorder:
        def update_path(self, path, length):
            calls.append(('public_record_path', path.copy()))
        def update_time(self, *args):
            calls.append(('time', args))
    def create(initial):
        agent._channel.pose_feedback = lambda actual: calls.append(('pose_feedback', actual.copy()))
        recorder = PublicRecorderBridge(NativeRecorder(), agent._channel)
        class NativeMapper:
            def run(self):
                if error:
                    raise error
                path = np.stack([matrix(0.), matrix(.1)])
                original = path.copy()
                recorder.update_path(path, .1)
                actual = agent._channel.capture(path[-1])
                calls.append(('native_receives_actual', actual))
                np.testing.assert_array_equal(path, original)
        return NativeMapper(), recorder
    monkeypatch.setattr(agent, '_create_native', create)
    return agent, calls


def test_complete_loop_yields_unchanged_path_and_real_endpoint(monkeypatch):
    agent, calls = agent_with_loop(monkeypatch)
    agent.reset(7)
    action = agent.act(observation())
    assert action.capture_mode == 'last'
    assert [p.position[0] for p in action.waypoints] == [0., .1]
    assert agent.act(observation(.1)).kind == 'done'
    assert calls[-1][0] == 'native_receives_actual'
    assert calls[-1][1].time == .1
    assert agent.close()['clean']


def test_partial_motion_preserved_as_unsupported_not_pose_repair(monkeypatch):
    agent, calls = agent_with_loop(monkeypatch)
    agent.execution_pose_feedback = 'require_exact_v1'
    agent.act(observation())
    with pytest.raises(RuntimeError, match='unsupported_execution_feedback') as error:
        agent.act(observation(.04))
    assert isinstance(error.value.__cause__, UnsupportedExecutionFeedback)
    assert not any(c[0] == 'native_receives_actual' for c in calls)
    row = next(r for r in agent._rows if r['event'] == 'actual_capture')
    assert row['position_error_m'] == pytest.approx(.06)
    assert agent.close()['clean']


def test_native_exception_is_preserved(monkeypatch):
    original = ValueError('native failure evidence')
    agent, _ = agent_with_loop(monkeypatch, error=original)
    with pytest.raises(RuntimeError, match='native failure evidence') as error:
        agent.act(observation())
    assert error.value.__cause__ is original
    agent.close()


def test_close_unblocks_waiting_capture_without_fabricated_frame(monkeypatch):
    agent, calls = agent_with_loop(monkeypatch)
    agent.act(observation())
    assert agent.close()['clean']
    assert not any(c[0] == 'native_receives_actual' for c in calls)
    assert any(r['event'] == 'native_loop_stopped' for r in agent._rows)


def test_deadline_yields_done_and_no_observation(monkeypatch):
    agent, calls = agent_with_loop(monkeypatch)
    monkeypatch.setattr('activebench.adapters.native_loop_blackbox.time.monotonic', lambda: agent._deadline + .01)
    assert agent.act(observation()).kind == 'done'
    agent.close()
    assert not any(c[0] == 'native_receives_actual' for c in calls)


def test_trace_blocks_without_splitting_continuous_native_path():
    agent = NativeLoopBlackboxAgent('trace', [[0]*3, [1]*3])
    with pytest.raises(RuntimeError, match='blocked_acquisition: TRACE'):
        agent.act(observation())
    assert agent._thread is None


def test_native_clearance_configuration_acknowledges_only_clearance():
    agent = NativeLoopBlackboxAgent('r3con-pano', [[0]*3, [1]*3])
    fields = agent.configure_embodiment(dict(body_radius_m=.15, contact_margin_m=.005, max_speed_m_s=.5))
    assert fields == ['body_radius_m', 'contact_margin_m']
    assert agent._clearance == pytest.approx(.155)
    assert agent.planner_config == 'confidence_pano'
    with pytest.raises(RuntimeError, match='already configured'):
        agent.configure_embodiment(dict(body_radius_m=.1))


def test_public_recorder_path_is_copied_not_rewritten():
    channel = NativeLoopChannel(deadline=time.monotonic()+1.)
    path = np.stack([matrix(0.), matrix(.1)])
    original = path.copy()
    channel.record_path(path)
    np.testing.assert_array_equal(path, original)
    path[:] = 0.
    np.testing.assert_array_equal(channel.pending_path, original)
    channel.stopped.set()


def test_no_unaccounted_first_act_relative_deadline():
    agent = NativeLoopBlackboxAgent('activegs', [[0]*3, [1]*3])
    with pytest.raises(RuntimeError, match='common acquisition deadline setter'):
        agent.act(observation())
    assert agent._thread is None


def test_candidate_service_is_requested_on_act_owner(monkeypatch, tmp_path):
    agent, _ = agent_with_loop(monkeypatch)
    agent.has_missing_surface = True
    owner = threading.get_ident()
    depths = tmp_path / 'depth.npy'
    np.save(depths, np.ones((2, 2), np.float32))
    service_threads = []
    def query(payload):
        service_threads.append(threading.get_ident())
        assert payload['service'] == 'candidate_depth'
        return dict(depth_path=str(depths))
    agent.set_scene_query(query)
    def create(initial):
        class Mapper:
            def run(self):
                mask = agent._channel.query_mask(pose_to_c2w_cv(initial.pose))
                assert mask.all()
        return Mapper(), None
    monkeypatch.setattr(agent, '_create_native', create)
    assert agent.act(observation()).kind == 'done'
    assert service_threads == [owner]
    agent.close()


def test_native_config_only_uses_original_hydra_keys_and_actual_start():
    pytest.importorskip('hydra')
    from pathlib import Path
    source = Path(os.environ.get("ACTIVEGS_REPO", Path.home() / "Projects/active-gs"))
    if not (source / 'config/main.yaml').is_file():
        pytest.skip('original ActiveGS source unavailable; no fabricated config')
    agent = NativeLoopBlackboxAgent('activegs', [[0]*3, [1]*3],
                                   native_overrides={'planner.radius': .7})
    agent.configure_embodiment(dict(body_radius_m=.15, contact_margin_m=.005))
    cfg = agent._compose_configuration(observation(.4))
    # the platform clearance (0.155 m) is a lower bound: the released 0.3 m margin is kept, not lowered
    assert cfg.mapper.voxel_map.safety_margin == pytest.approx(.3)
    assert agent._config_original_safety_margin == pytest.approx(.3)
    assert cfg.planner.radius == .7
    assert cfg.use_gui is False
    np.testing.assert_allclose(cfg.planner.init_pose, matrix(.4))
    agent.native_overrides = {'planner.invented_knob': 1}
    with pytest.raises(ValueError, match='unknown native'):
        agent._compose_configuration(observation())
    agent.native_overrides = {'planner.init_pose': np.eye(4).tolist()}
    with pytest.raises(ValueError, match='actual initial observation'):
        agent._compose_configuration(observation())


def test_opt_in_deadline_setter_is_idempotent_and_close_contract_declared():
    agent = NativeLoopBlackboxAgent('activegs', [[0]*3, [1]*3])
    assert agent.realtime_capabilities() == dict(execution='legacy_blocking', legacy_runtime_hooks='deadline_close_v1')
    agent.set_acquisition_deadline(123.)
    agent.set_acquisition_deadline(123.)
    with pytest.raises(ValueError, match='changed'):
        agent.set_acquisition_deadline(124.)
    with pytest.raises(ValueError, match='finite'):
        agent.set_acquisition_deadline(float('nan'))
    assert NativeLoopBlackboxAgent('r3con-pano', [[0]*3, [1]*3]).info().native_reconstruction is None


def test_native_normalized_pixel_center_convention_preserves_platform_rays():
    pytest.importorskip('torch')
    from activebench.adapters.native_loop_blackbox import PublicSimulatorBridge
    obs = observation()
    obs.intrinsics = SimpleNamespace(width=6, height=4, fx=3., fy=3., cx=2.5, cy=1.5)
    bridge = PublicSimulatorBridge(obs, [[0]*3, [1]*3], NativeLoopChannel(deadline=time.monotonic()+1),
                                   depth_range=(0., 5.), method='r3con-pano')
    uv = bridge.xy_ray.numpy().reshape(4, 6, 2)
    k = bridge.intrinsic.numpy()
    v, u = np.mgrid[:4, :6]
    np.testing.assert_allclose((uv[..., 0] - k[0, 2]) / k[0, 0], (u - 2.5) / 3., atol=1e-7)
    np.testing.assert_allclose((uv[..., 1] - k[1, 2]) / k[1, 1], (v - 1.5) / 3., atol=1e-7)


def test_recorder_preserves_native_view_and_horizon_termination():
    channel = NativeLoopChannel(deadline=time.monotonic()+1.)
    native = SimpleNamespace(is_alive=False, keep_running=lambda n_done: n_done < 2)
    # An exhausted virtual seconds budget is replaced by the common wall clock.
    assert PublicRecorderBridge(native, channel).is_alive
    # Native R3CON view budgets are additional count termination, never discarded.
    view_recorder = PublicRecorderBridge(native, channel, budget_units='views')
    assert not view_recorder.is_alive
    native.is_alive = True
    assert view_recorder.is_alive
    # TRACE's original max_horizons decision is queried rather than reimplemented.
    horizon = PublicRecorderBridge(native, channel, preserve_horizon_limit=True)
    assert horizon.keep_running(1)
    assert not horizon.keep_running(2)
    channel.stopped.set()
    assert not view_recorder.is_alive and not horizon.keep_running(0)


@pytest.mark.parametrize('method', ['activegs', 'r3con-pano'])
def test_simulator_public_rgbd_schema_and_r3con_pixel_grid(method):
    torch = pytest.importorskip('torch')
    from activebench.adapters.native_loop_blackbox import PublicSimulatorBridge
    obs = observation()
    obs.intrinsics.width = 3
    obs.rgb = np.zeros((2, 3, 3), np.uint8)
    obs.depth = np.ones((2, 3), np.float32)
    channel = SimpleNamespace(capture=lambda requested: obs)
    sim = PublicSimulatorBridge(obs, [[-1]*3, [1]*3], channel,
                                depth_range=(0., 5.), method=method)
    payload = sim.simulate(matrix(0.))
    assert set(payload) == {'extrinsic', 'intrinsic', 'rgb', 'depth', 'depth_range'} | ({'uv'} if method == 'r3con-pano' else set())
    assert payload['rgb'].shape == (3, 2, 3) and payload['depth'].shape == (1, 2, 3)
    if method == 'r3con-pano':
        assert payload['uv'] is sim.xy_ray
        assert payload['uv'].shape == (6, 1, 2)
        expected = torch.tensor([[1/6, 1/4], [3/6, 1/4], [5/6, 1/4],
                                 [1/6, 3/4], [3/6, 3/4], [5/6, 3/4]])
        torch.testing.assert_close(payload['uv'][:, 0], expected)
        assert payload['uv'].device.type == 'cpu' and payload['uv'].dtype == torch.float32
    else:
        assert not hasattr(sim, 'xy_ray')


def test_observed_pose_feedback_delivers_real_partial_capture_without_path_change(monkeypatch):
    agent, calls = agent_with_loop(monkeypatch)
    action = agent.act(observation())
    assert [p.position[0] for p in action.waypoints] == [0., .1]
    assert agent.act(observation(.04)).kind == 'done'
    feedback = next(value for label, value in calls if label == 'pose_feedback')
    np.testing.assert_array_equal(feedback, matrix(.04))
    actual = next(value for label, value in calls if label == 'native_receives_actual')
    assert actual.time == .04 and actual.pose.position[0] == .04
    row = next(row for row in agent._rows if row['event'] == 'adapter_execution_pose_feedback')
    assert row['policy'] == 'observed_pose_v1'
    assert row['platform_collision_feedback_used'] is False
    assert row['position_error_m'] == pytest.approx(.06)
    assert agent.close()['clean']


def test_platform_clearance_raises_a_smaller_released_margin_and_never_lowers_a_larger_one():
    pytest.importorskip('hydra')
    from pathlib import Path
    source = Path(os.environ.get("ACTIVEGS_REPO", Path.home() / "Projects/active-gs"))
    if not (source / 'config/main.yaml').is_file():
        pytest.skip('original ActiveGS source unavailable; no fabricated config')
    for radius, expected in ((.15, .3), (.40, .405)):     # released ActiveGS margin 0.3 m
        agent = NativeLoopBlackboxAgent('activegs', [[0]*3, [1]*3])
        agent.configure_embodiment(dict(body_radius_m=radius, contact_margin_m=.005))
        cfg = agent._compose_configuration(observation(.4))
        assert cfg.mapper.voxel_map.safety_margin == pytest.approx(expected)
