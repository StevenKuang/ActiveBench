"""Actual process/DDS setup; no native inference or GPU qualification."""
import json
from pathlib import Path
import sys
import time

import pytest

from activebench.episode import AgentMotionModel
from activebench.realtime_protocol import RealtimeConfig, embodiment_limits
from activebench.realtime_rpc import RealtimeProcessProxy
from activebench.realtime_runner import run_realtime_episode
from activebench.runtime import conda_python
from platform_fixture import Clock, Sim, Transport, specification


def limits(model=None):
    from activebench.motion_dynamics import MotionDynamics
    return embodiment_limits(AgentMotionModel(.5, 1., 1., body_radius=.15),
        collision_config=dict(body_radius_m=.15, contact_margin_m=.005),
        dynamics=None if model is None else MotionDynamics(model=model))


@pytest.mark.parametrize('transport,original_worker', [('pipe', False), ('ros2_v1', True)])
@pytest.mark.parametrize('model', ['jerk_limited_bspline_v2', 'jerk_limited_bspline_v3'])
def test_actual_random_receiver_preserves_blocking_contract_and_cleanup(tmp_path, transport, original_worker, model):
    python = sys.executable
    kwargs = {}
    if transport == 'ros2_v1':
        pytest.importorskip('rclpy')
        python = conda_python('r3con') if original_worker else python
        if not Path(python).is_file():
            pytest.skip('original native worker interpreter unavailable')
        kwargs.update(ros_python=sys.executable, ros_sensor_payloads=True)
    proxy = RealtimeProcessProxy('random', {}, python, transport=transport,
        output_dir=tmp_path/'worker', state_root=tmp_path/'method', setup_timeout_s=10., **kwargs)
    try:
        ready = proxy.initialize(seed=0, input_mode='minimal', timeout_s=10.,
            embodiment=limits(model), embodiment_policy='native_optional_v1')
        receipt = ready['embodiment_receipt']
        assert receipt['limits'] == limits(model)
        assert all(row['status'] == 'environment_only' for row in receipt['fields'].values())
        assert not receipt['native_variant']
        assert ready['capabilities']['execution'] == 'legacy_blocking'
        assert ready['capabilities']['legacy_observation_contract'] == 'latest_periodic_v1'
        assert not ready['capabilities']['sensor_stream']
    finally:
        cleanup = proxy.close()
    assert cleanup['reaped'] and cleanup['threads_stopped'] and not cleanup['remaining_owned_pids']


def test_runner_persists_receiver_receipt_and_disabled_default(tmp_path):
    assert RealtimeConfig().embodiment_policy == 'disabled'
    spec = specification(rgb_hz=10., decision_hz=2., setup_timeout_s=5.,
                         embodiment_policy='native_optional_v1')
    spec.max_sim_time = .65
    spec.motion = AgentMotionModel(.5, 1., 1., body_radius=.15)
    proxy = RealtimeProcessProxy('random', {}, sys.executable,
        output_dir=tmp_path/'worker', state_root=tmp_path/'method')
    try:
        result = run_realtime_episode(spec, proxy, tmp_path, Sim())
    finally:
        proxy.close()
    assert result['failure'] is None
    receipt = result['runtime']['embodiment_receipt']
    assert receipt['limits']['body_radius_m'] == .15
    assert receipt['limits']['max_speed_m_s'] == .5
    assert result['runtime']['cleanup']['reaped']


FACTORY = '''
import json
from pathlib import Path
from activebench.api import MethodInfo, AgentAction
class Agent:
    def __init__(self, options): self.log=Path(options['log']);self.bad=options.get('bad',False)
    def record(self, event):
        with self.log.open('a') as f: f.write(event+'\\n')
    def info(self):
        return MethodInfo('receiver-fixture', needs_rgb=False, needs_intrinsics=False, pose_access='none')
    def reset(self, **kwargs): self.stage='reset';self.record('reset')
    def prepare_planning(self): self.stage='prepared';self.record('prepared')
    def configure_embodiment(self, limits):
        assert self.stage=='prepared'
        self.record('configured')
        if self.bad: raise ValueError('receiver rejected setup')
        self.limits=limits;return list(set(limits)-{'schema'})
    def realtime_capabilities(self):
        return dict(execution='streaming', streaming_api='activebench_streaming_v1',
                    action_feedback=True, compute_control=True, plan_without_state=True)
    def start_streaming(self, **kwargs): self.record('started')
    def begin_episode(self, context):
        assert context['embodiment']==self.limits
        self.record('begun')
    def enqueue_sensor(self, packet): pass
    def plan(self, observation, **kwargs): return AgentAction.hover(.1)
    def on_action_feedback(self, feedback): pass
    def set_compute_enabled(self, enabled, **kwargs): pass
    def end_input(self, last_sequence): pass
    def close_streaming(self, **kwargs):
        self.record('closed');return dict(method_threads_stopped=True,perception_stopped=True)
    def close_planning(self): self.record('planner_closed')
def build(options): return Agent(options)
'''


@pytest.mark.parametrize('bad', [False, True])
def test_streaming_receiver_runs_after_preparation_and_failure_closes_owners(tmp_path, bad):
    factory = tmp_path/'receiver.py';factory.write_text(FACTORY)
    log = tmp_path/'events.txt'
    proxy = RealtimeProcessProxy(str(factory)+':build', dict(log=str(log), bad=bad), sys.executable,
        output_dir=tmp_path/'worker', state_root=tmp_path/'method', setup_timeout_s=5.)
    try:
        if bad:
            with pytest.raises(RuntimeError, match='receiver rejected setup'):
                proxy.initialize(seed=0, input_mode='minimal', timeout_s=5.,
                    embodiment=limits(), embodiment_policy='native_optional_v1')
        else:
            ready = proxy.initialize(seed=0, input_mode='minimal', timeout_s=5.,
                embodiment=limits(), embodiment_policy='native_optional_v1')
            assert all(r['status'] == 'configured' for r in ready['embodiment_receipt']['fields'].values())
            now = time.monotonic()
            context = dict(protocol='realtime_wall_v1', epoch_monotonic_s=now,
                deadline_monotonic_s=now+2., embodiment=limits(),
                input_contract=dict(mode='minimal', rgb='withheld', intrinsics='withheld',
                    pose='withheld', depth='withheld', imu='withheld', oracle_services={}),
                calibrations={'camera':dict(camera_intrinsics=None, imu_calibration=None)})
            broken = dict(context, embodiment=dict(limits(), body_radius_m=.2))
            with pytest.raises(ValueError, match='differs'):
                proxy.begin_episode(broken)
            proxy.begin_episode(context)
    finally:
        cleanup = proxy.close(grace_s=2.)
    assert cleanup['reaped'] and cleanup['threads_stopped'] and not cleanup['remaining_owned_pids']
    events = log.read_text().splitlines()
    assert events[:3] == ['reset', 'prepared', 'configured']
    assert 'closed' in events and 'planner_closed' in events
    assert ('started' in events) is (not bad)


def test_collision_limits_resolve_omitted_body_and_reject_conflict():
    collision = dict(body_radius_m=.15, contact_margin_m=0.)
    assert embodiment_limits(AgentMotionModel(), collision_config=collision)['body_radius_m'] == .15
    with pytest.raises(ValueError, match='differs'):
        embodiment_limits(AgentMotionModel(body_radius=.2), collision_config=collision)


def test_runner_rejects_transport_that_ignores_requested_receiver(tmp_path):
    clock = Clock()
    transport = Transport(clock, [], [])
    transport.agent_name = 'script'
    spec = specification(embodiment_policy='report_only_v1')
    with pytest.raises(ValueError, match='receipt fields mismatch'):
        run_realtime_episode(spec, transport, tmp_path, Sim(clock), clock=clock, sleep=clock.sleep)
