"""Deadline abort is distinct from exact graceful streaming EOS; CPU only."""
from dataclasses import asdict
import json
import sys
import time
from types import SimpleNamespace

import pytest

from activebench.api import AgentAction, MethodInfo
from activebench import realtime_rpc as rpc
from activebench.realtime_runner import RealtimeEpisodeRunner, run_realtime_episode
from platform_fixture import Clock, Sim, specification


class Streaming:
    episode_id = 'deadline-cancellation-fixture'

    def __init__(self, clock, *, censored=False, blocked=False, done=False, late_failure=False):
        self.clock = clock
        self.censored, self.blocked, self.done = censored, blocked, done
        self.late_failure = late_failure
        self.events, self.calls, self.admitted = [], [], []
        self.last_delivered = -1

    def initialize(self, **kwargs):
        return dict(info=asdict(MethodInfo('deadline-fixture', pose_access='none')),
            capabilities=dict(execution='streaming', streaming_api='activebench_streaming_v1',
                action_feedback=True, compute_control=True, plan_without_state=True,
                periodic_endpoint_capture_v1=True))

    def begin_episode(self, context):
        self.context = context

    def try_publish_sensor(self, packet):
        if self.blocked and packet['sequence'] >= 1:
            return False
        self.publish_sensor(packet)
        return True

    def publish_sensor(self, packet):
        self.admitted.append(packet['sequence'])
        if self.censored and packet['sequence'] >= 1:
            return packet['packet_id']
        self.last_delivered = packet['sequence']
        self.events.append(dict(type='sensor_ack', sequence=packet['sequence'],
            packet_id=packet['packet_id'], ack_scope='method_input_queue',
            received_monotonic_s=self.clock()))
        return packet['packet_id']

    def submit_act(self, observation, request):
        action = AgentAction.done() if self.done else AgentAction.hover(.03)
        self.events.append(dict(type='action', request_id=request['request_id'],
            request=request, action=action.to_dict(), created_monotonic_s=self.clock(),
            received_monotonic_s=self.clock()))

    def poll_events(self):
        events, self.events = self.events, []
        return events

    def submit_feedback(self, feedback):
        self.calls.append(('feedback', feedback['event']))

    def set_compute_enabled(self, *args):
        pass

    def end_input(self, sequence):
        self.calls.append(('eos', sequence))
        if sequence != self.last_delivered:
            raise ValueError('invalid or duplicate end input sequence')

    def cancel(self, reason):
        self.calls.append(('cancel', reason))

    def close(self, **kwargs):
        self.calls.append(('close', kwargs))
        if self.late_failure:
            self.events.append(dict(type='error', message='original native failure',
                failed_monotonic_s=self.context['epoch_monotonic_s']+.01,
                received_monotonic_s=self.clock()))
        return dict(remaining_owned_pids=[], reaped=True, threads_stopped=True)


def execute(tmp_path, *, max_captures=100, **options):
    clock = Clock()
    transport = Streaming(clock, **options)
    spec = specification(scheduling='overlap', rgb_hz=10., decision_hz=10.)
    spec.max_sim_time = .35
    spec.max_captures = max_captures
    manifest = run_realtime_episode(spec, transport, tmp_path, Sim(clock),
        clock=clock, sleep=clock.sleep)
    events = [json.loads(line) for line in (tmp_path/'runtime-events.jsonl').read_text().splitlines()]
    return manifest, transport, events


@pytest.mark.parametrize('censored,blocked', [(False, False), (True, False), (False, True)])
def test_deadline_abort_preserves_feedback_and_truthful_admission_scope(tmp_path, censored, blocked):
    result, transport, events = execute(tmp_path, censored=censored, blocked=blocked)
    assert result['failure'] is None
    assert result['clock']['deadline_monotonic_s'] == 100.35
    receipt, = [row for row in events if row['type'] == 'sensor_end_of_input_omitted']
    assert receipt['stopped_at_monotonic_s'] >= receipt['original_deadline_monotonic_s'] == 100.35
    assert receipt['eos_sent'] is receipt['eos_ack_expected'] is receipt['online_credit'] is False
    assert receipt['last_admitted_sequence'] == max(transport.admitted)
    assert receipt['admitted_scope'] == 'host_admission_not_method_delivery_or_consumption'
    assert not any(row['type'] == 'sensor_end_of_input_submitted' for row in events)
    assert not any(call[0] == 'eos' for call in transport.calls)
    assert transport.calls[-3][0:2] == ('feedback', 'episode_ended')
    assert transport.calls[-2] == ('cancel', 'max_sim_time')
    assert transport.calls[-1][0] == 'close'
    if censored:
        assert receipt['last_admitted_sequence'] > transport.last_delivered
        # The unchanged exact EOS would reject this admitted-but-undelivered tail.
        with pytest.raises(ValueError, match='invalid or duplicate'):
            transport.end_input(receipt['last_admitted_sequence'])
    if blocked:
        pending, = [row for row in events if row['type'] == 'sensor_transport_pending_censored']
        assert receipt['unsent_count'] == pending['count'] > 0
        assert receipt['first_unsent_sequence'] == pending['first_sequence']
        assert receipt['last_unsent_sequence'] == pending['last_sequence']
        assert receipt['unsent_scope'] == pending['delivery_scope']
    else:
        assert receipt['unsent_count'] == 0
        assert receipt['first_unsent_sequence'] is receipt['last_unsent_sequence'] is None


@pytest.mark.parametrize('done,max_captures', [(True, 100), (False, 1)])
def test_early_stop_retains_exact_graceful_eos_before_feedback(tmp_path, done, max_captures):
    result, transport, events = execute(tmp_path, done=done, max_captures=max_captures)
    assert result['failure'] is None
    assert result['clock']['actual_acquisition_wall_s'] < result['clock']['max_sim_time']
    assert ('eos', transport.last_delivered) in transport.calls
    eos_index = next(index for index, call in enumerate(transport.calls) if call[0] == 'eos')
    assert transport.calls[eos_index+1] == ('feedback', 'episode_ended')
    assert any(row['type'] == 'sensor_end_of_input_submitted' for row in events)
    assert not any(row['type'] == 'sensor_end_of_input_omitted' for row in events)


def test_deadline_cancellation_does_not_hide_delayed_native_failure(tmp_path):
    with pytest.raises(RuntimeError, match='original native failure'):
        execute(tmp_path, late_failure=True)
    result = json.loads((tmp_path/'manifest.json').read_text())
    assert result['failure']['type'] == 'LateMethodFailure'
    assert result['failure']['message'] == 'original native failure'
    assert result['post_acquisition_method_events'][0]['eligible_online'] is False


def test_cancellation_does_not_convert_predeadline_or_malformed_errors_to_censorship(monkeypatch):
    from activebench.ros_sensors import SensorPayloadDeadline, SensorPayloadError
    from activebench.ros_wire import RosWireEndpoint
    endpoint = object.__new__(RosWireEndpoint)
    endpoint._setup_complete = True
    endpoint._sensor_acquisition_deadline = 200.
    monkeypatch.setattr(rpc.time, 'monotonic', lambda: 199.)
    assert not endpoint._censor_sensor_deadline(SensorPayloadDeadline('early'), b'{}', None, 'receive')
    monkeypatch.setattr(rpc.time, 'monotonic', lambda: 201.)
    assert not endpoint._censor_sensor_deadline(SensorPayloadError('corrupt sensor'), b'{}', None, 'receive')


def test_max_time_reason_without_actual_cutoff_keeps_graceful_eos(tmp_path, monkeypatch):
    # A reason string alone is not evidence that the shared clock expired.
    begin = Streaming.begin_episode
    def stop_before_deadline(self, context):
        begin(self, context)
        runner.termination = 'max_sim_time'
    monkeypatch.setattr(Streaming, 'begin_episode', stop_before_deadline)
    clock = Clock()
    spec = specification(scheduling='overlap')
    runner = RealtimeEpisodeRunner(spec, Sim(clock), tmp_path, clock=clock, sleep=clock.sleep)
    runner.setup_started = clock()
    runner.simulator_setup_wall_s = 0.
    runner.simulator_setup_measurement = 'deterministic CPU fixture'
    transport = Streaming(clock)
    runner.run(transport)
    assert ('eos', -1) in transport.calls
    assert not any(row['type'] == 'sensor_end_of_input_omitted' for row in runner.events)


def test_worker_exact_eos_validation_and_cancellation_deadline_are_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv('ACTIVEBENCH_RUNTIME_MAX_PENDING_MESSAGES', '16')
    monkeypatch.setenv('ACTIVEBENCH_RUNTIME_STATE_ROOT', str(tmp_path))
    monkeypatch.setattr(rpc.time, 'monotonic', lambda: 120.)
    calls = []
    agent = SimpleNamespace(end_input=lambda sequence: calls.append(('eos', sequence)),
        close_streaming=lambda **kwargs: dict(method_threads_stopped=True, perception_stopped=True))
    worker = rpc._StreamingWorker(agent, None, {}, dict(options={}), None, None, 'fixture', 65536)
    worker.context = {}
    worker.last_sensor = 2
    for sequence in (1, 3, True, '2'):
        with pytest.raises(ValueError):
            worker._dispatch(dict(op='end_input', last_sequence=sequence))
    assert calls == []
    worker._dispatch(dict(op='end_input', last_sequence=2))
    assert calls == [('eos', 2)]
    ack = json.loads(worker.outgoing[0][1])
    assert ack['type'] == 'end_of_input_ack' and ack['last_sequence'] == 2
    with pytest.raises(ValueError, match='invalid or duplicate'):
        worker._dispatch(dict(op='end_input', last_sequence=2))
    with pytest.raises(ValueError, match='sensor received after end input'):
        worker._dispatch(dict(op='sensor', packet=None))
    worker.planner = SimpleNamespace(join=lambda timeout: None, is_alive=lambda: False)
    worker.planner_cleanup_completed = True
    receipt = worker._shutdown(dict(cleanup_deadline_monotonic_s=120.25))
    assert receipt['clean'] and receipt['cleanup_deadline_monotonic_s'] == 120.25
    assert receipt['acquisition_credit_added'] is False


FACTORY = r'''
import json
from pathlib import Path
from activebench.api import AgentAction, MethodInfo
class Agent:
    def __init__(self, options): self.log = Path(options['log'])
    def record(self, kind, **fields):
        with self.log.open('a') as stream:
            stream.write(json.dumps(dict(kind=kind, **fields))+'\n')
    def info(self):
        return MethodInfo('deadline-cpu', needs_rgb=True, needs_intrinsics=False, pose_access='none')
    def reset(self, **kwargs): pass
    def realtime_capabilities(self):
        return dict(execution='streaming', streaming_api='activebench_streaming_v1',
            action_feedback=True, compute_control=True, plan_without_state=True,
            periodic_endpoint_capture_v1=True)
    def start_streaming(self, **kwargs): pass
    def begin_episode(self, context): self.record('begin', deadline=context['deadline_monotonic_s'])
    def enqueue_sensor(self, packet): self.record('sensor', sequence=packet['sequence'])
    def plan(self, observation, **kwargs): return AgentAction.hover(.05)
    def on_action_feedback(self, feedback): self.record('feedback', event=feedback['event'])
    def set_compute_enabled(self, *args, **kwargs): pass
    def end_input(self, sequence): self.record('eos', sequence=sequence)
    def cancel_streaming(self, reason, **kwargs): self.record('cancel', reason=reason, **kwargs)
    def close_streaming(self, **kwargs):
        self.record('close', **kwargs)
        return dict(method_threads_stopped=True, perception_stopped=True)
    def close_planning(self): self.record('planner_close')
def build(options): return Agent(options)
'''


@pytest.mark.parametrize('transport', ['pipe', 'ros2_v1'])
def test_actual_cpu_worker_early_eos_has_real_exact_ack(tmp_path, monkeypatch, transport):
    if transport == 'ros2_v1':
        pytest.importorskip('rclpy')
    from activebench.realtime_protocol import embodiment_limits
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path/'ros-log'))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    factory = tmp_path/'early_agent.py'
    factory.write_text(FACTORY)
    log = tmp_path/'agent.jsonl'
    proxy = rpc.RealtimeProcessProxy(str(factory)+':build', dict(log=str(log)), sys.executable,
        output_dir=tmp_path/'worker', state_root=tmp_path/'method', transport=transport,
        ros_python=sys.executable if transport == 'ros2_v1' else None,
        ros_sensor_payloads=transport == 'ros2_v1', setup_timeout_s=10.)
    events = []
    try:
        proxy.initialize(seed=0, input_mode='minimal', timeout_s=10.)
        epoch = time.monotonic()
        deadline = epoch+1.
        proxy.begin_episode(dict(protocol='realtime_wall_v1', epoch_monotonic_s=epoch,
            deadline_monotonic_s=deadline, embodiment=embodiment_limits(specification().motion),
            input_contract=dict(mode='minimal', rgb='simulator', intrinsics='withheld',
                pose='withheld', depth='withheld', imu='withheld', oracle_services={}),
            calibrations={'camera': dict(camera_intrinsics=None, imu_calibration=None)}))
        proxy.end_input(-1)
        while not proxy._end_input_acked:
            events.extend(proxy.poll_events())
            assert time.monotonic() < deadline
            time.sleep(.001)
        events.extend(proxy.poll_events())
        ack, = [row for row in events if row['type'] == 'end_of_input_ack']
        assert ack['last_sequence'] == -1 and ack['ack_scope'] == 'method_input_queue_end'
        with pytest.raises(ValueError, match='final accepted sequence exactly once'):
            proxy.end_input(-1)
    finally:
        cleanup = proxy.close()
    assert cleanup['returncode'] == 0 and cleanup['worker_cleanup']['clean']
    assert cleanup['reaped'] and cleanup['threads_stopped']
    assert cleanup['remaining_owned_pids'] == cleanup['signalled'] == []
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row['sequence'] for row in records if row['kind'] == 'eos'] == [-1]


@pytest.mark.parametrize('transport,censor_tail', [('pipe', False), ('ros2_v1', False), ('ros2_v1', True)])
def test_actual_cpu_worker_deadline_abort_and_dds_censored_final_sensor(tmp_path, monkeypatch, transport, censor_tail):
    if transport == 'ros2_v1':
        pytest.importorskip('rclpy')
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path/'ros-log'))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    factory = tmp_path/'deadline_agent.py'
    factory.write_text(FACTORY)
    log = tmp_path/'agent.jsonl'
    proxy = rpc.RealtimeProcessProxy(str(factory)+':build', dict(log=str(log)), sys.executable,
        output_dir=tmp_path/'worker', state_root=tmp_path/'method', transport=transport,
        ros_python=sys.executable if transport == 'ros2_v1' else None,
        ros_sensor_payloads=transport == 'ros2_v1', setup_timeout_s=10.)
    delayed = []
    if censor_tail:
        # Delay only the final sensor's typed payload after its real DDS metadata
        # admission. The separate bridge/worker must censor it at the actual
        # original clock; no native worker/codec receive logic is replaced.
        original_send = proxy._wire.send
        original_flush = proxy._wire._sensor_codec.flush_outgoing
        selected = [False]
        def flush(*, deadline_monotonic_s):
            if selected[0]:
                delayed.append(deadline_monotonic_s)
                time.sleep(max(0., deadline_monotonic_s-time.monotonic())+.02)
            return original_flush(deadline_monotonic_s=deadline_monotonic_s)
        def send(data):
            payload = json.loads(data)
            selected[0] = payload.get('op') == 'sensor' and payload['packet']['sequence'] == 1
            try:
                return original_send(data)
            finally:
                selected[0] = False
        monkeypatch.setattr(proxy._wire._sensor_codec, 'flush_outgoing', flush)
        monkeypatch.setattr(proxy._wire, 'send', send)
    spec = specification(scheduling='overlap', rgb_hz=2., decision_hz=2., setup_timeout_s=10.)
    spec.reconstruction_interval = .5
    spec.max_sim_time = .8
    spec.max_captures = 100
    try:
        result = run_realtime_episode(spec, proxy, tmp_path/'episode', Sim())
    finally:
        cleanup = proxy.close()
    assert result['failure'] is None
    assert cleanup['returncode'] == 0 and cleanup['reaped'] and cleanup['threads_stopped']
    assert cleanup['remaining_owned_pids'] == cleanup['signalled'] == []
    worker_close = cleanup['worker_cleanup']
    assert worker_close['clean'] and worker_close['acquisition_credit_added'] is False
    assert worker_close['cleanup_deadline_monotonic_s']-worker_close['cleanup_began_monotonic_s'] <= rpc.STREAMING_CLEANUP_BUDGET_S
    assert proxy._end_input is proxy._end_input_acked is False
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert not any(row['kind'] == 'eos' for row in records)
    assert any(row['kind'] == 'cancel' for row in records)
    assert any(row['kind'] == 'close' for row in records)
    assert any(row['kind'] == 'planner_close' for row in records)
    events = [json.loads(line) for line in (tmp_path/'episode/runtime-events.jsonl').read_text().splitlines()]
    assert sum(row['type'] == 'sensor_end_of_input_omitted' for row in events) == 1
    assert any(row['event'] == 'episode_ended' for row in result['action_feedback'])
    if transport == 'ros2_v1':
        summaries = [json.loads(line) for line in (tmp_path/'worker/realtime-worker.stderr.log').read_text().splitlines()
            if line.startswith('{"event": "ros_bridge_summary"')]
        summary, = summaries
        assert summary['method_returncode'] == 0 and summary['error'] is None
        assert summary['receiver_stopped'] and summary['wire']['cleanup_complete']
    if censor_tail:
        deadline = result['clock']['deadline_monotonic_s']
        assert delayed == [deadline]
        assert proxy._last_sensor == 1 and proxy._sensor_acked == {0}
        assert [row['sequence'] for row in records if row['kind'] == 'sensor'] == [0]
        wire = [json.loads(line) for line in (tmp_path/'worker/worker-ros-wire.jsonl').read_text().splitlines()]
        censored, = [row for row in wire if row['event'] == 'sensor_batch_censored']
        assert censored['direction'] == 'receive' and censored['op'] == 'sensor'
        assert censored['metadata_admitted'] is True
        assert censored['monotonic_s'] >= censored['deadline_monotonic_s'] == deadline
        assert not any(row.get('op') == 'end_input' for row in wire)
        host_wire = [json.loads(line) for line in (tmp_path/'worker/host-ros-wire.jsonl').read_text().splitlines()]
        host_censored = [row for row in host_wire if row['event'] == 'sensor_batch_censored']
        # The sender also censors the act queued behind the delayed sensor;
        # its metadata was never admitted. Neither is method consumption.
        assert [(row['op'], row['metadata_admitted']) for row in host_censored] == [('sensor', True), ('act', False)]
        assert all(row['direction'] == 'send' and row['monotonic_s'] >= row['deadline_monotonic_s'] == deadline
            for row in host_censored)
        assert cleanup['ros_wire']['sensor_batches_censored_send'] == len(host_censored) == 2
        assert proxy._wire._sensor_acquisition_deadline == deadline
