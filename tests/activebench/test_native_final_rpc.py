"""Bounded isolated CPU owners export one terminal model, never per action."""
import json
from pathlib import Path
import sys
import time

import pytest

from activebench.api import Observation
from activebench.realtime_rpc import RealtimeProcessProxy


FACTORY = '''
import json
import time
from pathlib import Path
from activebench.api import AgentAction, MethodInfo
class Agent:
 def __init__(self, options):
  self.options = options
  self.steps = 0
 def record(self, kind):
  with open(self.options['log'], 'a') as stream:
   stream.write(json.dumps(dict(kind=kind, step=self.steps)) + '\\n')
 def info(self):
  return MethodInfo('final-cpu-fixture', needs_rgb=False, needs_intrinsics=False,
   pose_access='none', native_reconstruction=self.options.get('kind', 'gaussians'),
   required_services=('fixture',) if self.options.get('query_step') else ())
 def reset(self, **kwargs): pass
 def set_scene_query(self, callback): self.query = callback
 def act(self, observation):
  self.steps += 1
  self.record('act')
  time.sleep(self.options.get('act_delay', 0.))
  if self.steps == self.options.get('query_step'):
   self.query({'service': 'fixture'})
  return AgentAction.hover(.1)
 def export_reconstruction(self, directory):
  self.record('export')
  time.sleep(self.options.get('export_delay', 0.))
  if self.options.get('export_error'):
   raise ValueError('preserved terminal exporter failure')
  from activebench.native import save_gaussians
  return save_gaussians(directory, centers=[[0., 0., 1.]], scales=[[.1, .1, .1]],
   rotations=[[1., 0., 0., 0.]], opacities=[.9], colors=[[.3, .5, .7]])
def build(options): return Agent(options)
'''


STREAMING_FACTORY = '''
class StreamingAgent(Agent):
 def realtime_capabilities(self):
  return dict(execution='streaming', streaming_api='activebench_streaming_v1',
   action_feedback=True, compute_control=True, plan_without_state=True)
 def start_streaming(self, **kwargs): pass
 def begin_episode(self, context): pass
 def enqueue_sensor(self, packet): pass
 def plan(self, observation, **kwargs): return AgentAction.hover(.1)
 def on_action_feedback(self, feedback): pass
 def set_compute_enabled(self, *args): pass
 def end_input(self, sequence): pass
 def close_streaming(self, **kwargs):
  self.record('stream_terminal')
  return dict(method_threads_stopped=True, perception_stopped=True)
def build(options): return StreamingAgent(options)
'''


def _proxy(tmp_path, *, policy='final_gaussian_v1', streaming=False, transport='pipe', **options):
    factory = tmp_path / 'factory.py'
    factory.write_text(FACTORY + (STREAMING_FACTORY if streaming else ''))
    return RealtimeProcessProxy(str(factory) + ':build',
        dict(log=str(tmp_path / 'callbacks.jsonl'), **options), sys.executable,
        output_dir=tmp_path / 'worker', state_root=tmp_path / 'method',
        native_deadline_policy=policy, legacy_drain_timeout_s=.4,
        legacy_cleanup_grace_s=1., transport=transport,
        ros_python=sys.executable if transport == 'ros2_v1' else None,
        setup_timeout_s=10.)


def _request(number, *, deadline=None):
    now = time.monotonic()
    deadline = now + 5. if deadline is None else deadline
    return dict(request_id=f'act-{number}', anchor_id=f'anchor-{number}',
        submitted_monotonic_s=min(now, deadline - 1.),
        deadline_monotonic_s=deadline, reference_time_s=0.,
        motion_generation=0, state_ref=None)


def _act(proxy, number, *, deadline=None):
    request = _request(number, deadline=deadline)
    proxy.submit_act(Observation(None, None, 0., None), request)
    return request


def _events_until(proxy, kind):
    events = []
    end = time.monotonic() + 5.
    while time.monotonic() < end:
        events.extend(proxy.poll_events())
        errors = [row for row in events if row['type'] == 'error']
        assert not errors, errors
        if any(row['type'] == kind for row in events):
            return events
        time.sleep(.002)
    pytest.fail(f'worker did not emit {kind}: {events}')


def _callbacks(tmp_path, kind):
    path = tmp_path / 'callbacks.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [row for row in rows if row['kind'] == kind]


def _clean(cleanup):
    assert cleanup['returncode'] == 0
    assert cleanup['reaped'] and cleanup['threads_stopped']
    assert cleanup['remaining_owned_pids'] == cleanup['signalled'] == []


def test_multiple_decisions_export_one_final_model_on_close(tmp_path):
    proxy = _proxy(tmp_path)
    try:
        ready = proxy.initialize(seed=0, timeout_s=5.)
        assert ready['capabilities']['native_export'] is True
        deadline = time.monotonic() + 5.
        for number in range(3):
            request = _act(proxy, number, deadline=deadline)
            events = _events_until(proxy, 'action')
            assert not any(row['type'] == 'native_snapshot' for row in events)
            assert _callbacks(tmp_path, 'export') == []
    finally:
        cleanup = proxy.close()
    _clean(cleanup)
    assert proxy.close() == cleanup
    assert len(_callbacks(tmp_path, 'export')) == 1
    record = cleanup['worker_closed_receipt']['native_final']
    assert record['status'] == 'exported'
    assert record['last_completed_operation']['request'] == request
    assert record['acquisition_deadline_monotonic_s'] == deadline
    assert record['online_credit'] is record['acquisition_credit'] is False
    target = tmp_path / 'reconstructions' / 'native'
    assert record['directory'] == str(target)
    assert (target / 'native.json').is_file() and (target / 'export.json').is_file()
    assert not (tmp_path / 'method' / 'native_snapshots').exists()


@pytest.mark.parametrize('terminal', ['close', 'cancel'])
def test_no_decision_terminal_has_unknown_deadline_and_one_export(tmp_path, terminal):
    proxy = _proxy(tmp_path)
    try:
        proxy.initialize(seed=0, timeout_s=5.)
        if terminal == 'cancel':
            proxy.cancel('owner_shutdown')
            _events_until(proxy, 'closed')
    finally:
        cleanup = proxy.close()
    _clean(cleanup)
    record = cleanup['worker_closed_receipt']['native_final']
    assert record['status'] == 'exported'
    assert record['acquisition_deadline_monotonic_s'] is None
    assert record['last_completed_operation'] is None
    assert len(_callbacks(tmp_path, 'export')) == 1


@pytest.mark.parametrize('kind', [None, 'points'])
def test_navigation_only_and_missing_native_models_do_not_export(tmp_path, kind):
    proxy = _proxy(tmp_path, kind=kind)
    try:
        ready = proxy.initialize(seed=0, timeout_s=5.)
        assert ready['capabilities']['native_export'] is False
        _act(proxy, 0)
        _events_until(proxy, 'action')
    finally:
        cleanup = proxy.close()
    _clean(cleanup)
    record = cleanup['worker_closed_receipt']['native_final']
    assert record['status'] == 'unavailable' and record['export_attempted'] is False
    assert _callbacks(tmp_path, 'export') == []
    assert not (tmp_path / 'reconstructions' / 'native').exists()


def test_failed_export_is_reported_without_fallback_or_retry(tmp_path):
    proxy = _proxy(tmp_path, export_error=True)
    try:
        proxy.initialize(seed=0, timeout_s=5.)
        _act(proxy, 0)
        _events_until(proxy, 'action')
    finally:
        cleanup = proxy.close()
    _clean(cleanup)
    record = cleanup['worker_closed_receipt']['native_final']
    assert record['status'] == 'error' and record['export_attempted'] is True
    assert 'preserved terminal exporter failure' in record['reason']
    assert (tmp_path / 'reconstructions' / 'native' / 'export.json').is_file()
    assert len(_callbacks(tmp_path, 'export')) == 1
    assert proxy.close() == cleanup


def test_streaming_owner_keeps_its_terminal_hook_without_generic_duplicate(tmp_path):
    proxy = _proxy(tmp_path, streaming=True)
    try:
        ready = proxy.initialize(seed=0, timeout_s=5.)
        assert ready['capabilities']['execution'] == 'streaming'
        assert ready['capabilities']['native_export'] is False
    finally:
        cleanup = proxy.close()
    _clean(cleanup)
    assert cleanup['worker_cleanup']['clean'] is True
    assert 'native_final' not in cleanup['worker_closed_receipt']
    assert len(_callbacks(tmp_path, 'stream_terminal')) == 1
    assert _callbacks(tmp_path, 'export') == []
    assert not (tmp_path / 'reconstructions' / 'native').exists()


def test_expired_queued_request_does_not_run_but_exports_terminal_model(tmp_path):
    proxy = _proxy(tmp_path)
    try:
        proxy.initialize(seed=0, timeout_s=5.)
        request = _act(proxy, 0, deadline=time.monotonic() - .01)
        events = _events_until(proxy, 'closed')
    finally:
        cleanup = proxy.close()
    _clean(cleanup)
    closed = next(row for row in events if row['type'] == 'closed')
    assert closed['reason'] == 'expired_queued_request'
    assert closed['native_export_attempted'] is True and closed['online_credit'] is False
    record = closed['native_final']
    assert record['last_completed_operation'] is None
    assert record['interrupted_operation']['request'] == request
    assert record['interrupted_operation']['started_monotonic_s'] is None
    assert _callbacks(tmp_path, 'act') == []
    assert len(_callbacks(tmp_path, 'export')) == 1


def test_late_act_and_export_use_existing_teardown_bound_without_online_credit(tmp_path):
    proxy = _proxy(tmp_path, act_delay=.10, export_delay=.5)
    try:
        proxy.initialize(seed=0, timeout_s=5.)
        request = _act(proxy, 0, deadline=time.monotonic() + .04)
        time.sleep(.06)
        proxy.cancel('episode_deadline')
        teardown = proxy._legacy_teardown_deadline
    finally:
        cleanup = proxy.close(grace_s=.001, term_s=.1, kill_s=.1)
    _clean(cleanup)
    closed = cleanup['worker_closed_receipt']
    assert closed['reason'] == 'postdeadline_act_drained' and closed['online_credit'] is False
    assert closed['received_monotonic_s'] > proxy._legacy_drain_deadline
    assert closed['received_monotonic_s'] < teardown
    assert proxy._legacy_teardown_deadline == teardown
    record = closed['native_final']
    assert record['status'] == 'exported' and record['export_wall_time_s'] >= .5
    assert record['last_completed_operation']['request'] == request
    assert record['operation_completed_after_deadline'] is True
    assert record['model_computation_completed_before_deadline'] is False
    assert len(_callbacks(tmp_path, 'export')) == 1
    assert not any(row['type'] in ('action', 'native_snapshot') for row in proxy.poll_events())


def test_query_cancel_retains_previous_completed_and_interrupted_operation(tmp_path):
    proxy = _proxy(tmp_path, query_step=2)
    try:
        proxy.initialize(seed=0, timeout_s=5.)
        deadline = time.monotonic() + 5.
        first = _act(proxy, 0, deadline=deadline)
        _events_until(proxy, 'action')
        second = _act(proxy, 1, deadline=deadline)
        _events_until(proxy, 'query')
        proxy.cancel('query_cancel')
        _events_until(proxy, 'closed')
    finally:
        cleanup = proxy.close()
    _clean(cleanup)
    closed = cleanup['worker_closed_receipt']
    assert closed['interrupted_operation'] == 'scene_query'
    record = closed['native_final']
    assert record['last_completed_operation']['request'] == first
    assert record['interrupted_operation']['request'] == second
    assert record['interrupted_operation']['reason'] == 'scene_query_cancelled'
    assert record['model_computation_completed_before_deadline'] is False
    assert len(_callbacks(tmp_path, 'export')) == 1


def test_actual_ros_sidecar_preserves_one_final_model_and_existing_teardown(tmp_path, monkeypatch):
    pytest.importorskip('rclpy')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path / 'ros-log'))
    proxy = _proxy(tmp_path, transport='ros2_v1', act_delay=.10, export_delay=.5)
    try:
        proxy.initialize(seed=0, timeout_s=10.)
        deadline = time.monotonic() + 1.3
        for number in range(3):
            _act(proxy, number, deadline=deadline)
            assert not any(row['type'] == 'native_snapshot'
                           for row in _events_until(proxy, 'action'))
            assert _callbacks(tmp_path, 'export') == []
        time.sleep(max(0., deadline - .04 - time.monotonic()))
        _act(proxy, 3, deadline=deadline)
        time.sleep(max(0., deadline + .02 - time.monotonic()))
        proxy.cancel('episode_deadline')
    finally:
        cleanup = proxy.close(term_s=.2, kill_s=.2)
    _clean(cleanup)
    closed = cleanup['worker_closed_receipt']
    assert closed['native_final']['status'] == 'exported'
    assert closed['native_final']['operation_completed_after_deadline'] is True
    assert len(_callbacks(tmp_path, 'act')) == 4
    assert len(_callbacks(tmp_path, 'export')) == 1
    summaries = [json.loads(line) for line in
        (tmp_path / 'worker' / 'realtime-worker.stderr.log').read_text().splitlines()
        if line.startswith('{"event": "ros_bridge_summary"')]
    summary, = summaries
    assert summary['method_pid'] != proxy.pid
    assert summary['method_returncode'] == 0 and summary['receiver_stopped']
    assert summary['method_closed_observed_monotonic_s'] > summary['legacy_drain_deadline_monotonic_s']
    assert summary['method_exit_observed_monotonic_s'] < summary['cleanup_deadline_monotonic_s']
    assert summary['method_native_deadline_policy'] == 'final_gaussian_v1'


@pytest.mark.parametrize('policy', ['none', 'completed_operation_v1'])
def test_historical_policies_keep_existing_export_frequency_and_receipts(tmp_path, policy):
    proxy = _proxy(tmp_path, policy=policy)
    try:
        proxy.initialize(seed=0, timeout_s=5.)
        deadline = time.monotonic() + 5.
        publications = []
        for number in range(2):
            _act(proxy, number, deadline=deadline)
            publications.extend(row for row in _events_until(proxy, 'action')
                                if row['type'] == 'native_snapshot')
    finally:
        cleanup = proxy.close()
    _clean(cleanup)
    count = 2 if policy == 'completed_operation_v1' else 0
    assert len(publications) == len(_callbacks(tmp_path, 'export')) == count
    assert 'native_final' not in cleanup['worker_closed_receipt']
    assert not (tmp_path / 'reconstructions' / 'native').exists()


def test_hung_export_is_killed_within_existing_teardown_budget(tmp_path):
    proxy = _proxy(tmp_path, export_delay=30.)
    proxy._legacy_drain_timeout_s = .03
    proxy._legacy_cleanup_grace_s = .03
    proxy.initialize(seed=0, timeout_s=5.)
    started = time.monotonic()
    cleanup = proxy.close(grace_s=10., term_s=.1, kill_s=.1)
    assert time.monotonic() - started < 1.5
    assert cleanup['reaped'] and not cleanup['remaining_owned_pids']
    assert cleanup['signalled'] and cleanup['worker_closed_receipt'] is None
    assert len(_callbacks(tmp_path, 'export')) == 1


def test_terminal_validator_rejects_changed_deadline_and_false_online_credit():
    proxy = object.__new__(RealtimeProcessProxy)
    proxy._agent_name = 'fixture'
    proxy._native_final_deadline = 30.
    base = dict(native_export_attempted=False, native_final=dict(
        schema='native_final_gaussian_export_v1', status='unavailable',
        method_name='fixture', acquisition_deadline_monotonic_s=30.,
        online_credit=False, acquisition_credit=False, export_attempted=False))
    proxy._validate_native_final_closed(base)
    for key, value in [('acquisition_deadline_monotonic_s', 31.), ('online_credit', True),
                       ('export_attempted', True), ('status', 'published')]:
        damaged = json.loads(json.dumps(base))
        damaged['native_final'][key] = value
        with pytest.raises(ValueError, match='terminal native Gaussian receipt'):
            proxy._validate_native_final_closed(damaged)
