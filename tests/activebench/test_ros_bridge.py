"""Transport-only sidecar checks; no simulator, CUDA, or baseline substitution."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid

import pytest

from activebench.ros_bridge import (BridgeError, PipeFrames, SensorCacheAdmission,
                                   SensorCacheDeadline, relay)
from activebench.runtime import conda_python


class MemoryWire:
    def __init__(self, incoming=()):
        self.queue = queue.Queue()
        for frame in incoming:
            self.queue.put(frame)
        self.sent = []
        self.ready = False
        self.closed = False
        self.episode_id = 'bridge-unit-episode'
        self.records = []

    def receive(self):
        return self.queue.get()

    def send(self, data):
        self.sent.append(data)

    def mark_setup_complete(self):
        self.ready = True

    def close(self, **kwargs):
        self.closed = True
        self.queue.put(b'')

    def stats(self):
        return dict(closed=self.closed)

    def _record(self, event, **fields):
        self.records.append(dict(event=event, **fields))


def child(code):
    return subprocess.Popen([sys.executable, '-B', '-c', code],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))


def test_frames_preserve_batched_bytes_and_reject_truncation_and_overflow():
    frames = PipeFrames(12)
    assert frames.feed(b'one\ntwo\n') == b'one\n'
    assert frames.feed(b'') == b'two\n'
    assert frames.feed(b'partial') is None
    with pytest.raises(BridgeError, match='incomplete'):
        frames.eof()
    with pytest.raises(BridgeError, match='bound'):
        frames.feed(b'x' * 13)


def test_bidirectional_relay_preserves_exact_frames_and_lifecycle():
    frame = b'{ "request_id":"a", "anchor_id":"original", "ttl":0.25 }\n'
    wire = MemoryWire([frame])
    process = child('import sys;sys.stdout.buffer.write(b\'{"type":"ready"}\\n\');'
                    'sys.stdout.buffer.flush(); data=sys.stdin.buffer.readline();'
                    'sys.stdout.buffer.write(data);sys.stdout.buffer.flush()')
    stats = relay(wire, process, max_bytes=1024, setup_deadline=time.monotonic()+3,
                  parent_alive=lambda: True)
    assert wire.sent == [b'{"type":"ready"}\n', frame]
    assert wire.ready and stats['receiver_stopped'] and stats['method_returncode'] == 0


@pytest.mark.parametrize('reason', ['deadline', 'parent', 'oversize', 'truncated', 'input_stall'])
def test_failed_boundaries_reap_worker_and_stop_receiver(reason):
    if reason == 'oversize':
        code = 'import os;os.write(1,b"x"*1024);import time;time.sleep(30)'
    elif reason == 'truncated':
        code = 'import os;os.write(1,b"partial")'
    else:
        code = 'import time;time.sleep(30)'
    wire = MemoryWire([b'x' * (2**20 - 1) + b'\n'] if reason == 'input_stall' else [])
    process = child(code)
    start = time.monotonic()
    with pytest.raises(BridgeError):
        relay(wire, process, max_bytes=2**20 if reason == 'input_stall' else 1024,
              setup_deadline=start+(.12 if reason == 'deadline' else 5),
              parent_alive=lambda: reason != 'parent', stall_timeout_s=.12)
    assert time.monotonic()-start < 2.
    assert process.poll() is not None
    assert not any(t.name == 'activebench-bridge-input' and t.is_alive()
                   for t in threading.enumerate())


def test_actual_dds_sidecar_original_python39_random_worker(tmp_path):
    pytest.importorskip('rclpy')
    from activebench.ros_wire import RosWireEndpoint
    method_python = Path(conda_python('r3con'))
    if not method_python.exists():
        pytest.skip('original isolated CPython3.9 environment unavailable')
    episode = 'bridge-test-' + uuid.uuid4().hex
    deadline = time.monotonic()+10.
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
        ACTIVEBENCH_RUNTIME_TRANSPORT='ros2_v1', ACTIVEBENCH_RUNTIME_OWNER=episode,
        ACTIVEBENCH_RUNTIME_MAX_FRAME_BYTES='65536', ACTIVEBENCH_RUNTIME_MAX_PENDING_MESSAGES='8',
        ACTIVEBENCH_RUNTIME_STATE_ROOT=str(tmp_path), ACTIVEBENCH_ROS_SETUP_DEADLINE=str(deadline),
        ACTIVEBENCH_ROS_LOG_PATH=str(tmp_path/'bridge-wire.jsonl'))
    peer = subprocess.Popen([sys.executable, '-B', '-m', 'activebench.ros_bridge',
        '--method-python', str(method_python), '--agent', 'random'], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    wire = None
    try:
        wire = RosWireEndpoint('host', episode, 8, 65536, deadline, tmp_path/'host-wire.jsonl')
        def send(op, **payload):
            wire.send((json.dumps(dict(protocol='activebench_realtime_rpc_v1',
                episode_id=episode, op=op, **payload))+'\n').encode())
        send('initialize', options={}, seed=0, task=None, input_mode='minimal')
        response = json.loads(wire.receive())
        assert response['type'] == 'ready', response
        assert response['capabilities']['execution'] == 'legacy_blocking'
        wire.mark_setup_complete()
        from activebench.api import Observation
        from activebench.common.camera import CameraPose
        now = time.monotonic()
        request = dict(request_id='original-request', anchor_id='original-anchor',
            submitted_monotonic_s=now, deadline_monotonic_s=now+2.,
            motion_generation=3, reference_time_s=.1, state_ref=None)
        observation = Observation(rgb=None, pose=CameraPose.from_xyz_yaw_pitch([0., 0., 0.]),
                                  time=.1, intrinsics=None)
        send('act', request=request, observation=observation.to_dict())
        action = json.loads(wire.receive())
        assert action['type'] == 'action', action
        assert action['request'] == request
        assert now <= action['planning_started_monotonic_s'] <= action['created_monotonic_s']
        send('close', reason='CPU relay check')
        assert json.loads(wire.receive())['type'] == 'closed'
        stdout, stderr = peer.communicate(timeout=5.)
        assert peer.returncode == 0, stderr
        assert not stdout
        events = [json.loads(line) for line in stderr.splitlines() if line.startswith('{')]
        assert events[0]['method_python'] == str(method_python)
        assert events[-1]['receiver_stopped']
        assert events[-1]['from_method_frames'] == 3
    finally:
        if wire is not None:
            wire.close(deadline_monotonic_s=time.monotonic()+1.)
        if peer.poll() is None:
            peer.kill()
            peer.communicate(timeout=2.)


def cache_packet(sequence=0, context=None):
    from activebench.api import Observation
    now = time.monotonic()
    contract = dict(mode='minimal', rgb='withheld', depth='withheld', pose='withheld',
                    intrinsics='withheld', imu='withheld', oracle_services={})
    context = context or dict(epoch_monotonic_s=now-1., deadline_monotonic_s=now+2., input_contract=contract)
    measurement = now-context['epoch_monotonic_s']
    obs = Observation(rgb=None, pose=None, time=measurement, intrinsics=None).to_dict()
    return dict(protocol='activebench_realtime_rpc_v1', episode_id='bridge-unit-episode', op='sensor_cache',
        sensor_sequence=sequence, measurement_time_s=measurement, availability_monotonic_s=now,
        enqueued_monotonic_s=now, context=context, observation=obs)


def cache_admission():
    admission = SensorCacheAdmission()
    admission.info = dict(needs_rgb=False, needs_depth=False, pose_access='none',
                          needs_intrinsics=False, needs_imu=False, required_services=[])
    admission.input_mode = 'minimal'
    admission.ready_at = time.monotonic()-2.
    return admission


@pytest.mark.parametrize('change', ['session', 'sequence', 'context', 'privilege', 'withheld', 'time', 'extra'])
def test_sensor_cache_protocol_sequence_context_and_privileges_are_strict(change):
    admission = cache_admission()
    first = cache_packet()
    admission.accept(first, 'bridge-unit-episode', time.monotonic())
    packet = cache_packet(1, context=first['context'])
    if change == 'session':
        packet['episode_id'] = 'other'
    elif change == 'sequence':
        packet['sensor_sequence'] = 3
    elif change == 'context':
        packet['context'] = dict(packet['context'], deadline_monotonic_s=time.monotonic()+3)
    elif change == 'privilege':
        packet['context'] = dict(packet['context'], input_contract=dict(packet['context']['input_contract'], pose='gt'))
    elif change == 'withheld':
        packet['observation']['pose'] = [0., 0., 0., 0., 0.]
    elif change == 'time':
        packet['observation']['time'] += .01
    else:
        packet['evaluator_geometry'] = 'forbidden'
    with pytest.raises(BridgeError):
        admission.accept(packet, 'bridge-unit-episode', time.monotonic())


def test_cache_ops_terminate_at_bridge_while_original_worker_is_computing():
    info = cache_admission().info
    code = ('import sys,json,time; assert json.loads(sys.stdin.buffer.readline())["op"]=="initialize";'
            'print(json.dumps({"type":"ready","info":'+repr(info)+'}),flush=True);'
            'assert json.loads(sys.stdin.buffer.readline())["op"]=="act";'
            'print(json.dumps({"type":"compute_started","stamp":time.monotonic()}),flush=True);'
            'time.sleep(.4);print(json.dumps({"type":"action","stamp":time.monotonic()}),flush=True);'
            'assert json.loads(sys.stdin.buffer.readline())["op"]=="close";'
            'print(json.dumps({"type":"closed"}),flush=True)')
    wire = MemoryWire([b'{"op":"initialize","input_mode":null,"options":{}}\n'])
    process = child(code)
    errors = []
    def feed():
        try:
            until = time.monotonic()+2.
            while not any(json.loads(frame).get('type') == 'ready' for frame in wire.sent):
                assert time.monotonic() < until
                time.sleep(.005)
            wire.queue.put(b'{"op":"act"}\n')
            while not any(json.loads(frame).get('type') == 'compute_started' for frame in wire.sent):
                assert time.monotonic() < until
                time.sleep(.005)
            context = None
            for sequence in range(3):
                packet = cache_packet(sequence, context)
                context = packet['context']
                wire.queue.put((json.dumps(packet)+'\n').encode())
                time.sleep(.1)
            wire.queue.put(b'{"op":"close"}\n')
        except BaseException as error:
            errors.append(error)
            wire.close()
    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    stats = relay(wire, process, max_bytes=16384, setup_deadline=time.monotonic()+3,
                  parent_alive=lambda: True)
    feeder.join(timeout=1.)
    assert not errors and not feeder.is_alive()
    events = [json.loads(frame) for frame in wire.sent]
    start = next(event['stamp'] for event in events if event['type'] == 'compute_started')
    end = next(event['stamp'] for event in events if event['type'] == 'action')
    assert stats['sensor_cache_packets'] == 3 and stats['to_method_frames'] == 3
    assert all(start <= record['materialized_monotonic_s'] < end for record in wire.records)
    assert [record['sensor_sequence'] for record in wire.records] == [0, 1, 2]
    assert all(record['scope'] == 'transport_materialized_not_estimator_consumed' for record in wire.records)


def test_cache_receipt_uses_true_materialization_time_and_late_is_typed_censor():
    admission = cache_admission()
    packet = cache_packet()
    materialized = time.monotonic()
    packet['context']['deadline_monotonic_s'] = materialized+.01
    time.sleep(.02)  # Receive-owner scheduling delay, not sensor availability.
    assert time.monotonic() > packet['context']['deadline_monotonic_s']
    receipt = admission.accept(packet, 'bridge-unit-episode', materialized)
    assert receipt['materialized_monotonic_s'] == materialized
    late = cache_packet(1, context=packet['context'])
    # The packet was genuinely enqueued before end but finished afterwards.
    late['measurement_time_s'] = packet['measurement_time_s']+.001
    late['observation']['time'] = late['measurement_time_s']
    late['availability_monotonic_s'] = packet['availability_monotonic_s']+.001
    late['enqueued_monotonic_s'] = packet['enqueued_monotonic_s']+.001
    with pytest.raises(SensorCacheDeadline):
        admission.accept(late, 'bridge-unit-episode', time.monotonic())
    late['observation']['pose'] = [0., 0., 0., 0., 0.]
    with pytest.raises(BridgeError, match='withheld') as error:
        admission.accept(late, 'bridge-unit-episode', time.monotonic())
    assert not isinstance(error.value, SensorCacheDeadline)


def teardown_child(delay, exit_code=0):
    return child('import sys,os,json,time;print(\'{"type":"ready"}\',flush=True);'
        'assert json.loads(sys.stdin.buffer.readline())["op"] in ("cancel","close");'
        'print(\'{"type":"closed"}\',flush=True);os.close(1);'
        'time.sleep('+repr(delay)+');os._exit('+repr(exit_code)+')')


def test_stdout_eof_waits_for_normal_teardown_within_original_cleanup_deadline():
    deadline = time.monotonic()+1.5
    wire = MemoryWire([(json.dumps(dict(op='close', cleanup_deadline_monotonic_s=deadline))+'\n').encode()])
    process = teardown_child(.65)
    stats = relay(wire, process, max_bytes=4096, setup_deadline=time.monotonic()+3,
                  parent_alive=lambda: True)
    assert stats['method_returncode'] == 0 and stats['error'] is None
    assert stats['cleanup_deadline_monotonic_s'] == deadline
    assert stats['method_exit_observed_monotonic_s'] < deadline
    assert stats['method_exit_observed_monotonic_s']-stats['method_stdout_eof_monotonic_s'] >= .6


@pytest.mark.parametrize('case', ['timeout', 'parent_death', 'nonzero'])
def test_teardown_deadline_parent_liveness_and_nonzero_exit_still_fail_and_reap(case):
    start = time.monotonic()
    deadline = start+(.15 if case == 'timeout' else 2.)
    wire = MemoryWire([(json.dumps(dict(op='cancel', cleanup_deadline_monotonic_s=deadline))+'\n').encode()])
    process = teardown_child(.05 if case == 'nonzero' else 30., exit_code=7 if case == 'nonzero' else 0)
    with pytest.raises(BridgeError, match=('code 7' if case == 'nonzero' else 'parent exited' if case == 'parent_death' else 'cleanup deadline')):
        relay(wire, process, max_bytes=4096, setup_deadline=start+3,
              parent_alive=lambda: case != 'parent_death' or time.monotonic()-start < .15)
    assert time.monotonic()-start < 1.
    assert process.poll() is not None


@pytest.mark.parametrize('second_offset', [.15, 3.])
def test_later_cleanup_control_cannot_renew_and_can_shorten_original_deadline(second_offset):
    start = time.monotonic()
    first = start+.35
    second = start+second_offset
    wire = MemoryWire([(json.dumps(dict(op=op, cleanup_deadline_monotonic_s=deadline))+'\n').encode()
                       for op, deadline in [('cancel', first), ('close', second)]])
    # Read both controls so the second is unambiguously received before EOF.
    process = child('import sys,os,time;print(\'{"type":"ready"}\',flush=True);'
        'sys.stdin.buffer.readline();sys.stdin.buffer.readline();'
        'print(\'{"type":"closed"}\',flush=True);os.close(1);time.sleep(30)')
    with pytest.raises(BridgeError, match='cleanup deadline'):
        relay(wire, process, max_bytes=4096, setup_deadline=start+5,
              parent_alive=lambda: True)
    assert time.monotonic()-start < min(.7, min(first, second)-start+.25)
    assert process.poll() is not None


@pytest.mark.parametrize('closed_delay,exit_delay,passes',[(.02,.25,True),(.25,0.,False)])
def test_legacy_drain_deadline_distinct_from_reserved_teardown(closed_delay,exit_delay,passes):
    start=time.monotonic();drain=start+.18;cleanup=start+.65
    frame=(json.dumps(dict(op='cancel',legacy_drain_policy='bounded_postdeadline_v1',
        legacy_drain_deadline_monotonic_s=drain,cleanup_deadline_monotonic_s=cleanup))+'\n').encode()
    wire=MemoryWire([frame])
    process=child('import sys,time,json,os;print(\'{"type":"ready"}\',flush=True);'
        'sys.stdin.buffer.readline();time.sleep('+repr(closed_delay)+');'
        'print(\'{"type":"closed"}\',flush=True);os.close(1);time.sleep('+repr(exit_delay)+')')
    if passes:
        stats=relay(wire,process,max_bytes=4096,setup_deadline=start+3,parent_alive=lambda:True)
        assert stats['method_returncode']==0
        assert stats['method_closed_observed_monotonic_s']<drain
        assert stats['method_exit_observed_monotonic_s']>drain
        assert stats['reserved_teardown_s']==pytest.approx(.47)
    else:
        with pytest.raises(BridgeError,match='legacy drain deadline'):
            relay(wire,process,max_bytes=4096,setup_deadline=start+3,parent_alive=lambda:True)
        assert process.poll() is not None


@pytest.mark.parametrize('policy,ready_policy,closed_delay,passes', [
    ('final_gaussian_v1', 'final_gaussian_v1', .25, True),
    ('none', 'none', .25, False),
    ('completed_operation_v1', 'completed_operation_v1', .25, False),
    ('final_gaussian_v1', 'none', .25, False),
    ('none', 'final_gaussian_v1', .25, False),
    ('final_gaussian_v1', 'final_gaussian_v1', 1., False),
])
def test_final_native_policy_only_uses_existing_cleanup_window(policy, ready_policy, closed_delay, passes):
    start = time.monotonic()
    drain, cleanup = start + .18, start + .65
    frames = [dict(op='initialize', native_deadline_policy=policy),
        dict(op='cancel', legacy_drain_policy='bounded_postdeadline_v1',
             legacy_drain_deadline_monotonic_s=drain, cleanup_deadline_monotonic_s=cleanup)]
    wire = MemoryWire([(json.dumps(frame) + '\n').encode() for frame in frames])
    ready = dict(type='ready', capabilities=dict(execution='legacy_blocking',
        native_deadline_policy=ready_policy))
    terminal = dict(type='closed', native_final=dict(schema='native_final_gaussian_export_v1',
        status='unavailable', export_attempted=False, online_credit=False, acquisition_credit=False))
    process = child('import json,sys,time;'
        'sys.stdin.buffer.readline();print(' + repr(json.dumps(ready)) + ',flush=True);'
        'sys.stdin.buffer.readline();time.sleep(' + repr(closed_delay) + ');'
        'print(' + repr(json.dumps(terminal)) + ',flush=True)')
    if passes:
        stats = relay(wire, process, max_bytes=4096, setup_deadline=start+3, parent_alive=lambda: True)
        assert stats['method_closed_observed_monotonic_s'] > drain
        assert stats['method_exit_observed_monotonic_s'] < cleanup
        assert stats['cleanup_deadline_monotonic_s'] == cleanup
        assert json.loads(wire.sent[-1]) == terminal
    else:
        message = 'cleanup deadline' if closed_delay == 1. else 'legacy drain deadline'
        with pytest.raises(BridgeError, match=message):
            relay(wire, process, max_bytes=4096, setup_deadline=start+3, parent_alive=lambda: True)
    assert process.poll() is not None


@pytest.mark.parametrize('damage', [None, 'online_credit', 'wrong_schema', 'wrong_episode', 'attempt_mismatch'])
def test_final_native_redundant_control_requires_truthful_terminal_receipt(damage):
    deadline = time.monotonic() + 3.
    episode = 'bridge-unit-episode'
    def frame(op, **fields):
        return (json.dumps(dict(protocol='activebench_realtime_rpc_v1', episode_id=episode,
            op=op, **fields)) + '\n').encode()
    native = dict(schema='native_final_gaussian_export_v1', status='unavailable',
        online_credit=False, acquisition_credit=False, export_attempted=False)
    closed = dict(protocol='activebench_realtime_rpc_v1', episode_id=episode, type='closed',
        request_id=None, reason='owner_shutdown', native_export_attempted=False, native_final=native)
    if damage == 'online_credit':
        native['online_credit'] = True
    elif damage == 'wrong_schema':
        native['schema'] = 'other'
    elif damage == 'wrong_episode':
        closed['episode_id'] = 'other'
    elif damage == 'attempt_mismatch':
        closed['native_export_attempted'] = True
    ready = dict(type='ready', capabilities=dict(execution='legacy_blocking',
        native_deadline_policy='final_gaussian_v1'))
    process = child('import sys,json;sys.stdin.buffer.readline();'
        'print(' + repr(json.dumps(ready)) + ',flush=True);sys.stdin.buffer.readline();'
        'print(' + repr(json.dumps(closed)) + ',flush=True)')
    trailing_received = threading.Event()
    class FinalRaceWire(MemoryWire):
        def receive(self):
            if self.queue.qsize() == 1:
                process.wait(timeout=2.)
                trailing_received.set()
            return super().receive()
        def send(self, data):
            super().send(data)
            if json.loads(data).get('type') == 'closed':
                assert trailing_received.wait(2.)
    controls = [frame('initialize', native_deadline_policy='final_gaussian_v1'),
        frame('cancel', reason='owner_shutdown', cleanup_deadline_monotonic_s=deadline),
        frame('close', cleanup_deadline_monotonic_s=deadline)]
    wire = FinalRaceWire(controls)
    if damage is None:
        stats = relay(wire, process, max_bytes=4096, setup_deadline=deadline, parent_alive=lambda: True)
        assert stats['deferred_terminal_control_accepted'] is True
        assert stats['method_returncode'] == 0 and stats['receiver_stopped']
        assert json.loads(wire.sent[-1]) == closed
    else:
        with pytest.raises(BridgeError, match='redundant terminal control lacks clean'):
            relay(wire, process, max_bytes=4096, setup_deadline=deadline, parent_alive=lambda: True)
    assert process.poll() == 0
