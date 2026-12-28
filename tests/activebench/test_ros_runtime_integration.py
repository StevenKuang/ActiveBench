"""Real process boundaries; CPU fixtures establish contracts, not method quality."""
import json
from pathlib import Path
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from activebench.realtime_rpc import RealtimeProcessProxy
from activebench.realtime_runner import run_realtime_episode
from activebench.ros_wire import RosWireEndpoint, RosWireProtocolError
from activebench.runtime import conda_python
from platform_fixture import Sim, specification


def test_original_environment_receives_minimal_typed_inputs_and_cleans_up(tmp_path):
    pytest.importorskip('rclpy')
    original = Path(conda_python('r3con'))
    if not original.exists():
        pytest.skip('original environment unavailable')
    spec = specification(rgb_hz=10., decision_hz=2., setup_timeout_s=10.)
    spec.max_sim_time = .65
    spec.provide_depth = True
    proxy = RealtimeProcessProxy('random', {}, str(original), output_dir=tmp_path/'worker',
        state_root=tmp_path/'method', transport='ros2_v1', ros_python=sys.executable,
        ros_sensor_payloads=True, setup_timeout_s=10.)
    try:
        result = run_realtime_episode(spec, proxy, tmp_path, Sim())
    finally:
        proxy.close()
    assert result['failure'] is None
    assert any(not row['discarded'] for row in result['actions'])
    receipts = result['method_input_consumption']
    assert receipts and all(row['depth'] and row['pose'] for row in receipts)
    assert all(not row['rgb'] and not row['intrinsics'] and not row['imu_rows'] for row in receipts)
    cleanup = result['runtime']['cleanup']
    assert cleanup['reaped'] and cleanup['threads_stopped'] and not cleanup['remaining_owned_pids']
    assert cleanup['ros_wire']['sensor_payloads']['consume_acknowledged'] > 0


FACTORY = '''
from activebench.api import MethodInfo, AgentAction
class Agent:
    def info(self):
        return MethodInfo('snapshot-contract', pose_access='none', needs_rgb=False,
            needs_intrinsics=False, native_reconstruction='points')
    def reset(self, **kwargs): pass
    def act(self, observation): return AgentAction.hover(.1)
    def export_reconstruction(self, directory):
        from activebench.native import save_points
        return save_points(directory, [[0., 0., 1.]])
def build(options): return Agent()
'''


def test_native_snapshot_qualifies_before_deadline_without_refreshing_action(tmp_path):
    factory = tmp_path/'agent.py'
    factory.write_text(FACTORY)
    out = tmp_path/'episode'
    spec = specification(rgb_hz=10., decision_hz=2., setup_timeout_s=5., require_native_deadline_map=True)
    spec.max_sim_time = .65
    proxy = RealtimeProcessProxy(str(factory)+':build', {}, sys.executable,
        output_dir=out/'worker', state_root=out/'method', native_deadline_policy='completed_operation_v1')
    try:
        result = run_realtime_episode(spec, proxy, out, Sim())
    finally:
        proxy.close()
    native = result['native_reconstruction']
    assert native['status'] == 'eligible' and native['native']['kind'] == 'points'
    assert native['validated_monotonic_s'] < result['clock']['deadline_monotonic_s']
    action = result['actions'][0]
    first = result['native_snapshot_publications'][0]['envelope_record']
    assert action['created_monotonic_s'] <= first['export_begin_monotonic_s']
    assert action['envelope']['reference_time_s'] == first['request']['reference_time_s']


def test_required_native_export_failure_remains_a_failed_qualification(tmp_path):
    factory = tmp_path/'agent.py'
    factory.write_text(FACTORY.replace('return save_points(directory, [[0., 0., 1.]])',
                                      "raise ValueError('native fixture export failed')"))
    out = tmp_path/'episode'
    spec = specification(rgb_hz=10., decision_hz=2., setup_timeout_s=5., require_native_deadline_map=True)
    spec.max_sim_time = .3
    proxy = RealtimeProcessProxy(str(factory)+':build', {}, sys.executable,
        output_dir=out/'worker', state_root=out/'method', native_deadline_policy='completed_operation_v1')
    try:
        with pytest.raises(RuntimeError, match='required native map'):
            run_realtime_episode(spec, proxy, out, Sim())
    finally:
        proxy.close()
    result = json.loads((out/'manifest.json').read_text())
    assert result['failure']['type'] == 'NativeDeadlineMapUnavailable'
    assert result['native_snapshot_publications'][0]['status'] == 'error'
    assert 'fixture export failed' in result['native_snapshot_publications'][0]['reason']


def test_sensor_batches_share_the_frozen_episode_deadline():
    endpoint = object.__new__(RosWireEndpoint)
    endpoint._setup_complete = True
    endpoint._sensor_acquisition_deadline = None
    frame = lambda deadline: json.dumps(dict(op='act', request=dict(deadline_monotonic_s=deadline))).encode()
    assert endpoint._sensor_deadline(frame(123.)) == 123.
    assert endpoint._sensor_deadline(frame(123.)) == 123.
    with pytest.raises(RosWireProtocolError, match='renew'):
        endpoint._sensor_deadline(frame(124.))


def test_actual_ros_wire_deadline_censors_partial_batch_and_still_delivers_cancel(tmp_path):
    pytest.importorskip('rclpy')
    from PIL import Image
    import numpy as np
    episode = 'deadline-batch-' + uuid.uuid4().hex
    endpoints = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        setup = time.monotonic()+5.
        futures = [pool.submit(RosWireEndpoint, role, episode, 16, 65536,
            setup, tmp_path/(role+'.jsonl'), sensor_payloads=True) for role in ('host', 'worker')]
        try:
            endpoints = [future.result(timeout=6.) for future in futures]
            host, worker = endpoints
            for endpoint in endpoints:
                endpoint.mark_setup_complete()
            Image.fromarray(np.zeros((3, 4, 3), np.uint8)).save(tmp_path/'rgb.png')
            np.save(tmp_path/'depth.npy', np.ones((3, 4), np.float32))
            original = worker._sensor_codec._value
            entered = __import__('threading').Event()
            def slow_materialize(kind, message, schema):
                result = original(kind, message, schema)
                entered.set()
                time.sleep(.2)
                return result
            worker._sensor_codec._value = slow_materialize
            deadline = time.monotonic()+.12
            observation = dict(time=.01, rgb_path=str(tmp_path/'rgb.png'),
                depth_path=str(tmp_path/'depth.npy'), pose=None, intrinsics=None,
                imu_samples=None, stream_frames=[])
            data = json.dumps(dict(op='act', request=dict(deadline_monotonic_s=deadline),
                observation=observation)).encode()
            received = pool.submit(worker.receive)
            host.send(data)
            assert entered.is_set()
            assert time.monotonic() >= deadline
            # Further queued sensor packets are dropped before metadata admission,
            # preserving wire sequence and the bounded late-asset identity set.
            sequence = host.stats()['tx_sequence']
            host.send(data)
            assert host.stats()['tx_sequence'] == sequence
            cancel = b'{"op":"cancel","reason":"deadline"}\n'
            host.send(cancel)
            assert received.result(timeout=2.) == cancel
            assert host.stats()['sensor_batches_censored_send'] == 2
            assert worker.stats()['sensor_batches_censored_receive'] == 1
            assert host.stats()['error'] is None and worker.stats()['error'] is None
            assert worker.stats()['sensor_payloads']['pending_messages'] == 0
        finally:
            for endpoint in endpoints:
                endpoint.close(deadline_monotonic_s=time.monotonic()+1.)


def test_deadline_censor_does_not_mask_corruption_or_delayed_native_error():
    from activebench.ros_sensors import SensorPayloadError, SensorPayloadDeadline
    from activebench.realtime_runner import RealtimeEpisodeRunner
    endpoint = object.__new__(RosWireEndpoint)
    endpoint._setup_complete = True
    endpoint._sensor_acquisition_deadline = time.monotonic()-1.
    assert not endpoint._censor_sensor_deadline(SensorPayloadError('integrity mismatch'), b'{}', None, 'send')
    endpoint._setup_complete = False
    assert not endpoint._censor_sensor_deadline(SensorPayloadDeadline('setup deadline'), b'{}', None, 'send')
    runner = object.__new__(RealtimeEpisodeRunner)
    runner.transport = SimpleNamespace(poll_events=lambda: [dict(type='error', message='original native failure')])
    with pytest.raises(RuntimeError, match='original native failure'):
        runner._events(time.monotonic())


def test_scene_query_cancellation_is_a_control_receipt_not_native_failure(tmp_path):
    factory = tmp_path/'query_agent.py'
    factory.write_text('''
from activebench.api import MethodInfo
class Agent:
    def info(self):
        return MethodInfo('query-contract', needs_rgb=False, needs_intrinsics=False,
            pose_access='none', required_services=['candidate_depth'])
    def reset(self, **kwargs): pass
    def set_scene_query(self, query): self.query = query
    def act(self, observation): return self.query({'service': 'candidate_depth'})
def build(options): return Agent()
''')
    proxy = RealtimeProcessProxy(str(factory)+':build', {}, sys.executable,
        output_dir=tmp_path/'worker', state_root=tmp_path/'method', setup_timeout_s=5.)
    try:
        proxy.initialize(seed=0, input_mode='minimal', timeout_s=5.)
        from activebench.api import Observation
        now = time.monotonic()
        request = dict(request_id='q-request', anchor_id='original-anchor',
            submitted_monotonic_s=now, deadline_monotonic_s=now+2.,
            motion_generation=0, reference_time_s=0., state_ref=None)
        proxy.submit_act(Observation(rgb=None, pose=None, time=0., intrinsics=None, step=0), request)
        until = time.monotonic()+2.
        while not any(row['type'] == 'query' for row in proxy.poll_events()):
            assert time.monotonic() < until
            time.sleep(.01)
        proxy.cancel('deadline')
        receipt = proxy.close(grace_s=2.)
        assert receipt['returncode'] == 0
        assert receipt['reaped'] and receipt['threads_stopped']
        assert receipt['worker_closed_receipt']['interrupted_operation'] == 'scene_query'
        assert receipt['worker_closed_receipt']['interrupted_request_id'] == 'q-request'
    finally:
        proxy.close()


def test_public_ros_cache_receives_during_blocking_act_without_background_estimation(tmp_path):
    pytest.importorskip('rclpy')
    factory = tmp_path/'blocking_agent.py'
    factory.write_text('''
import time
from activebench.api import MethodInfo, AgentAction
class Agent:
    def info(self):
        return MethodInfo('blocking-rgb-contract', pose_access='none',
            needs_rgb=True, needs_intrinsics=False)
    def reset(self, **kwargs): pass
    def act(self, observation):
        assert observation.rgb is not None
        assert observation.pose is None and observation.depth is None
        time.sleep(.4)
        return AgentAction.hover(.1)
def build(options): return Agent()
''')
    out = tmp_path/'episode'
    spec = specification(rgb_hz=10., decision_hz=2., setup_timeout_s=10.)
    spec.max_sim_time = 1.05
    spec.provide_depth = True
    proxy = RealtimeProcessProxy(str(factory)+':build', {}, sys.executable,
        output_dir=out/'worker', state_root=out/'method', transport='ros2_v1',
        ros_python=sys.executable, ros_sensor_payloads=True, setup_timeout_s=10.)
    try:
        result = run_realtime_episode(spec, proxy, out, Sim())
    finally:
        proxy.close()
    assert result['failure'] is None
    assert result['runtime']['capabilities']['execution'] == 'legacy_blocking'
    assert result['runtime']['transport_capabilities']['continuous_sensor_cache']
    cache = result['runtime']['cleanup']['transport_sensor_cache']
    assert cache['enqueued'] >= 10
    rows = [json.loads(line) for line in (out/'worker/worker-ros-wire.jsonl').read_text().splitlines()]
    materialized = [row for row in rows if row['event'] == 'sensor_cache_materialized']
    assert len(materialized) >= 10
    assert [row['sensor_sequence'] for row in materialized] == list(range(len(materialized)))
    first_action = result['actions'][0]
    during_act = [row for row in materialized if first_action['planning_started_monotonic_s']
        < row['monotonic_s'] < first_action['created_monotonic_s']]
    assert len(during_act) >= 3
    for row in materialized:
        assert row['availability_monotonic_s'] <= row['enqueued_monotonic_s'] <= row['monotonic_s']
    consumed = result['method_input_consumption']
    assert len(consumed) < len(materialized)
    assert all(row['rgb'] and not row['depth'] and not row['pose'] for row in consumed)
    stats = result['runtime']['cleanup']['ros_wire']['sensor_payloads']
    assert stats['reused_outgoing_assets'] > 0
    assert stats['published'] <= cache['enqueued']


@pytest.mark.parametrize('failed_during_acquisition', [True, False])
def test_delayed_native_error_keeps_its_original_failure_time(tmp_path, failed_during_acquisition):
    from platform_fixture import Clock, Transport
    from activebench.api import AgentAction
    clock = Clock()
    class DelayedError(Transport):
        def poll_events(self):
            if self.closed:
                return [dict(type='error', message='native failure with delayed receipt',
                    failed_monotonic_s=self.requests[0]['submitted_monotonic_s']+.01
                        if failed_during_acquisition else clock()-.01,
                    received_monotonic_s=clock())]
            return []
        def close(self, **kwargs):
            clock.sleep(.3)
            return super().close(**kwargs)
    transport = DelayedError(clock, [AgentAction.hover(.1)], [10.])
    spec = specification()
    spec.max_sim_time = .3
    if failed_during_acquisition:
        with pytest.raises(RuntimeError, match='native failure with delayed receipt'):
            run_realtime_episode(spec, transport, tmp_path, Sim(clock), clock=clock, sleep=clock.sleep)
        manifest = json.loads((tmp_path/'manifest.json').read_text())
        assert manifest['failure']['type'] == 'LateMethodFailure'
    else:
        manifest = run_realtime_episode(spec, transport, tmp_path, Sim(clock), clock=clock, sleep=clock.sleep)
        assert manifest['failure'] is None
    assert manifest['post_acquisition_method_events'][0]['eligible_online'] is False


def test_query_seen_at_deadline_is_censored_before_the_terminal_cancel(tmp_path):
    from platform_fixture import Clock, Transport
    from activebench.api import AgentAction
    clock = Clock()
    class LateQuery(Transport):
        def poll_events(self):
            if self.pending and clock() >= self.pending['request']['deadline_monotonic_s']:
                return super().poll_events()
            return []
    transport = LateQuery(clock, [AgentAction.hover(.1)], [10.], query=True)
    spec = specification()
    spec.max_sim_time = .3
    manifest = run_realtime_episode(spec, transport, tmp_path, Sim(clock), clock=clock, sleep=clock.sleep)
    assert manifest['failure'] is None
    assert not transport.query_replies  # A failed service reply would kill the native owner.
    assert transport.cancel_reason == 'max_sim_time'
