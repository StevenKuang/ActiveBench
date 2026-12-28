"""Immediate real pipe exits; these fixtures establish lifecycle contracts only."""
import hashlib
import fcntl
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from activebench.ros_bridge import BridgeError, relay
from activebench.ros_sensors import SensorPayloadError
from activebench.ros_wire import RosWireProtocolError


PROTOCOL = 'activebench_realtime_rpc_v1'
EPISODE = 'terminal-race-cpu'


class ExitRaceWire:
    episode_id = EPISODE

    def __init__(self, process, first, trailing, *, force_write=False, wait_exit=True):
        self.process, self.frames = process, [first, trailing]
        self.sent = []
        self.closed = False
        self.second_received = threading.Event()
        self.force_write = force_write
        self.wait_exit = wait_exit
        self.closed_received = threading.Event()

    def receive(self):
        if self.frames:
            if len(self.frames) == 1:
                if self.wait_exit:
                    self.process.wait(timeout=2)
                else:
                    assert self.closed_received.wait(2)
                if self.force_write:
                    original = self.process.poll
                    def poll_once():
                        self.process.poll = original
                        return None
                    self.process.poll = poll_once
                self.second_received.set()
            return self.frames.pop(0)
        raise AssertionError('receiver must stop after the one deferred control')

    def send(self, data):
        self.sent.append(data)
        if b'"type": "closed"' in data:
            self.closed_received.set()
            if self.wait_exit:
                assert self.second_received.wait(2)

    def mark_setup_complete(self):
        pass

    def close(self, **kwargs):
        self.closed = True

    def stats(self):
        return dict(closed=self.closed)


def fixture(mode='valid', *, first_op='cancel', trailing_op='close', force_write=False,
            first_protocol=PROTOCOL, trailing_protocol=PROTOCOL, budget=3., method_reserve=None,
            trailing_extension=0.):
    deadline = time.monotonic()+budget
    def control(op, protocol, extension=0.):
        payload = dict(protocol=protocol,episode_id=EPISODE,op=op,
            reason='deadline',cleanup_deadline_monotonic_s=deadline+extension)
        if method_reserve is not None:
            payload['method_cleanup_deadline_monotonic_s'] = deadline-method_reserve+extension
        return (json.dumps(payload)+'\n').encode()
    first, trailing = control(first_op, first_protocol), control(trailing_op, trailing_protocol,trailing_extension)
    code = '''import json,os,sys,time
print(json.dumps(dict(type='ready',info={})),flush=True)
request=json.loads(sys.stdin.buffer.readline())
now=time.monotonic()
cleanup=dict(schema='activebench_cooperative_shutdown_v1',clean=True,
 planner_stopped=True,planner_cleanup_completed=True,perception_stopped=True,
 live_owner_threads=[],errors=[],acquisition_credit_added=False,
 perception_receipt=None,censored_queued_jobs=0,
 cleanup_began_monotonic_s=now,cleanup_completed_monotonic_s=now,
 cleanup_deadline_monotonic_s=request.get('method_cleanup_deadline_monotonic_s',request['cleanup_deadline_monotonic_s']))
if 'method_cleanup_deadline_monotonic_s' in request:
 cleanup['cleanup_transport_deadline_monotonic_s']=request['cleanup_deadline_monotonic_s']
closed=dict(protocol='activebench_realtime_rpc_v1',episode_id='terminal-race-cpu',
 type='closed',request_id=None,reason='deadline',cleanup=cleanup)
mode=sys.argv[1]
if mode=='dirty': cleanup['clean']=False
if mode=='owner': cleanup['live_owner_threads']=['still-live']
if mode=='errors': cleanup['errors']=['failed close']
if mode=='wrong_episode': closed['episode_id']='other'
if mode=='wrong_protocol': closed['protocol']='other'
if mode=='request': closed['request_id']='stale'
if mode=='missing_cleanup': del closed['cleanup']
if mode=='bad_schema': cleanup['schema']='other'
if mode=='malformed_cleanup': del cleanup['censored_queued_jobs']
if mode=='bad_time': cleanup['cleanup_completed_monotonic_s']=request['cleanup_deadline_monotonic_s']+1
if mode=='bad_transport_time': cleanup['cleanup_transport_deadline_monotonic_s']=request['cleanup_deadline_monotonic_s']+1
if mode=='bad_inner_time': cleanup['cleanup_deadline_monotonic_s']=request['cleanup_deadline_monotonic_s']
if mode=='error_frame': print(json.dumps(dict(type='error',message='failed')),flush=True)
if mode=='malformed': print('{bad json',flush=True)
elif mode!='missing': print(json.dumps(closed),flush=True)
if mode=='duplicate': print(json.dumps(closed),flush=True)
if mode=='after_closed': print(json.dumps(dict(type='action')),flush=True)
if mode=='truncated': sys.stdout.write('partial');sys.stdout.flush()
os.close(0)
if mode=='hung': os.close(1);time.sleep(30)
raise SystemExit(7 if mode=='nonzero' else 0)
'''
    process = subprocess.Popen([sys.executable,'-B','-c',code,mode],stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))
    wire = ExitRaceWire(process,first,trailing,force_write=force_write,wait_exit=mode!='hung')
    return wire,process,deadline,trailing


@pytest.mark.parametrize('force_write',[False,True])
@pytest.mark.parametrize('first_op,trailing_op',[('cancel','close'),('cancel','cancel'),('close','close')])
def test_immediate_real_worker_exit_defers_only_redundant_terminal_control(force_write,first_op,trailing_op):
    wire,process,deadline,trailing = fixture(force_write=force_write,first_op=first_op,trailing_op=trailing_op)
    stats = relay(wire,process,max_bytes=8192,setup_deadline=deadline,parent_alive=lambda:True)
    assert process.returncode == 0 and stats['receiver_stopped']
    assert stats['to_method_frames'] == 1 and stats['from_method_frames'] == 2
    assert stats['deferred_terminal_control_accepted'] is True
    deferred = stats['deferred_terminal_control']
    assert deferred['frame_sha256'] == hashlib.sha256(trailing).hexdigest()
    assert deferred['frame_bytes'] == len(trailing) and 'frame_hex' not in deferred
    assert deferred['operation'] == trailing_op and deferred['previously_delivered_operation'] == first_op
    assert deferred['bytes_delivered'] == 0 and deferred['error_type'] == 'BrokenPipeError'
    assert deferred['cleanup_deadline_monotonic_s'] == deadline
    assert stats['method_stdout_eof_monotonic_s'] <= stats['method_exit_observed_monotonic_s'] < deadline
    assert json.loads(wire.sent[-1])['cleanup']['clean'] is True
    process.stderr.close()


def test_separate_method_deadline_is_valid_in_redundant_terminal_exit_race():
    wire,process,deadline,_ = fixture(method_reserve=.5,trailing_extension=5.)
    stats = relay(wire,process,max_bytes=8192,setup_deadline=deadline,parent_alive=lambda:True)
    assert stats['deferred_terminal_control_accepted'] is True
    assert stats['cleanup_deadline_monotonic_s'] == deadline
    assert stats['method_cleanup_deadline_monotonic_s'] == deadline-.5
    receipt = json.loads(wire.sent[-1])['cleanup']
    assert receipt['cleanup_deadline_monotonic_s'] == deadline-.5
    assert receipt['cleanup_transport_deadline_monotonic_s'] == deadline
    assert process.returncode == 0
    process.stderr.close()


@pytest.mark.parametrize('mode',['bad_transport_time','bad_inner_time'])
def test_new_cleanup_receipt_cannot_claim_a_later_deadline(mode):
    wire,process,deadline,_ = fixture(mode,method_reserve=.5)
    with pytest.raises(BridgeError,match='lacks clean protocol-bound'):
        relay(wire,process,max_bytes=8192,setup_deadline=deadline,parent_alive=lambda:True)
    assert process.returncode == 0 and wire.closed
    process.stderr.close()


@pytest.mark.parametrize('mode', ['dirty','owner','errors','wrong_episode','wrong_protocol','request',
    'missing_cleanup','bad_schema','malformed_cleanup','bad_time','error_frame','malformed','missing',
    'duplicate','after_closed','truncated','nonzero'])
def test_redundant_control_does_not_hide_bad_or_missing_closure(mode):
    wire,process,deadline,_ = fixture(mode)
    with pytest.raises((RuntimeError,ValueError)):
        relay(wire,process,max_bytes=8192,setup_deadline=deadline,parent_alive=lambda:True)
    assert process.poll() is not None and wire.closed
    process.stderr.close()


@pytest.mark.parametrize('method_reserve',[None,.1])
def test_deferred_control_cannot_extend_original_deadline_for_hung_worker(method_reserve):
    wire,process,deadline,_ = fixture('hung',budget=.3,method_reserve=method_reserve)
    start = time.monotonic()
    with pytest.raises(RuntimeError,match='original cleanup deadline'):
        relay(wire,process,max_bytes=8192,setup_deadline=deadline,parent_alive=lambda:True)
    assert time.monotonic()-start < 1. and process.poll() is not None
    process.stderr.close()


def test_method_can_finish_at_inner_boundary_then_exit_in_transport_reserve():
    outer = time.monotonic()+3.
    inner = outer-2.5
    control = (json.dumps(dict(protocol=PROTOCOL,episode_id=EPISODE,op='close',
        reason='deadline',cleanup_deadline_monotonic_s=outer,
        method_cleanup_deadline_monotonic_s=inner))+'\n').encode()
    code = '''import json,os,sys,time
print(json.dumps(dict(type='ready',info={})),flush=True)
request=json.loads(sys.stdin.buffer.readline())
inner=request['method_cleanup_deadline_monotonic_s']
began=time.monotonic()
time.sleep(max(0.,inner-.03-time.monotonic()))
cleanup=dict(schema='activebench_cooperative_shutdown_v1',clean=True,
 planner_stopped=True,planner_cleanup_completed=True,perception_stopped=True,
 live_owner_threads=[],errors=[],acquisition_credit_added=False,
 perception_receipt=None,censored_queued_jobs=0,
 cleanup_began_monotonic_s=began,cleanup_completed_monotonic_s=time.monotonic(),
 cleanup_deadline_monotonic_s=inner,
 cleanup_transport_deadline_monotonic_s=request['cleanup_deadline_monotonic_s'])
print(json.dumps(dict(protocol='activebench_realtime_rpc_v1',episode_id='terminal-race-cpu',
 type='closed',request_id=None,reason='deadline',cleanup=cleanup)),flush=True)
os.close(1)
time.sleep(max(0.,inner+.06-time.monotonic()))
'''
    process = subprocess.Popen([sys.executable,'-B','-c',code],stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'))

    class ReservedWire:
        episode_id = EPISODE
        def __init__(self):
            self.first = control
            self.sent = []
            self.closed = threading.Event()
        def receive(self):
            if self.first is not None:
                value,self.first = self.first,None
                return value
            assert self.closed.wait(5)
            return b''
        def send(self,data):self.sent.append(data)
        def mark_setup_complete(self):pass
        def close(self,*,deadline_monotonic_s):
            self.close_deadline = deadline_monotonic_s
            # Endpoint teardown owns all of the original remaining outer
            # window, including more than the previous hardcoded one second.
            assert deadline_monotonic_s-time.monotonic() > 1.2
            self.closed.set()
        def stats(self):return dict(closed=self.closed.is_set())

    wire = ReservedWire()
    stats = relay(wire,process,max_bytes=8192,setup_deadline=outer,parent_alive=lambda:True)
    assert process.returncode == 0 and stats['receiver_stopped']
    assert stats['method_exit_observed_monotonic_s'] > inner
    assert stats['method_exit_observed_monotonic_s'] < outer
    receipt = json.loads(wire.sent[-1])['cleanup']
    assert inner-.1 < receipt['cleanup_completed_monotonic_s'] <= inner
    assert wire.close_deadline == outer
    process.stderr.close()


@pytest.mark.parametrize('invalid_inner',['nan','after_outer',True])
def test_invalid_method_cleanup_deadline_is_not_forwarded(invalid_inner):
    wire,process,deadline,_ = fixture()
    payload = json.loads(wire.frames[0])
    payload['method_cleanup_deadline_monotonic_s'] = (
        float('nan') if invalid_inner=='nan' else deadline+1 if invalid_inner=='after_outer' else invalid_inner)
    wire.frames[0] = (json.dumps(payload)+'\n').encode()
    with pytest.raises(BridgeError,match='method cleanup deadline'):
        relay(wire,process,max_bytes=8192,setup_deadline=deadline,parent_alive=lambda:True)
    assert process.poll() is not None and wire.closed
    process.stderr.close()


def test_exit_and_eof_observation_crossing_original_cutoff_cannot_recover(monkeypatch):
    """The worker exits immediately; bridge scheduling crosses the cutoff."""
    from activebench import ros_bridge
    wire,process,deadline,_ = fixture(budget=.25)
    read = os.read
    def delayed_eof(fd,size):
        data = read(fd,size)
        if fd == process.stdout.fileno() and not data:
            time.sleep(max(0.,deadline-time.monotonic())+.01)
        return data
    monkeypatch.setattr(ros_bridge.os,'read',delayed_eof)
    with pytest.raises(RuntimeError,match='lacks clean protocol-bound'):
        relay(wire,process,max_bytes=8192,setup_deadline=deadline,parent_alive=lambda:True)
    assert process.returncode == 0 and wire.closed
    process.stderr.close()


def test_partial_first_terminal_delivery_is_not_prior_control_proof(monkeypatch,capsys):
    from activebench import ros_bridge
    deadline = time.monotonic()+3
    # The child exits after the first byte, before a
    # complete JSON control can have crossed its deliberately small pipe.
    process = subprocess.Popen([sys.executable,'-B','-c',
        'import os; os.read(0,1); os.close(0)'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,bufsize=0,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    fcntl.fcntl(process.stdin.fileno(),fcntl.F_SETPIPE_SZ,4096)
    first = (json.dumps(dict(protocol=PROTOCOL,episode_id=EPISODE,op='cancel',
        reason='x'*6000,cleanup_deadline_monotonic_s=deadline))+'\n').encode()
    wire = ExitRaceWire(process,first,b'{}\n')
    writes = []
    original = os.write
    def observed_write(fd,data):
        size = original(fd,data)
        if fd == process.stdin.fileno():
            writes.append(size)
        return size
    monkeypatch.setattr(ros_bridge.os,'write',observed_write)
    with pytest.raises((RuntimeError,BrokenPipeError)):
        relay(wire,process,max_bytes=8192,setup_deadline=deadline,parent_alive=lambda:True)
    assert 0 < sum(writes) < len(first)
    summary = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert summary['to_method_frames'] == 0 and 'deferred_terminal_control' not in summary
    process.stderr.close()


@pytest.mark.parametrize('options', [dict(first_op='act'),dict(trailing_op='act'),
    dict(first_protocol='wrong'),dict(trailing_protocol='wrong')])
def test_exit_delivery_failure_needs_prior_and_repeated_valid_terminal_controls(options):
    wire,process,deadline,_ = fixture(**options)
    with pytest.raises((RuntimeError,BrokenPipeError)):
        relay(wire,process,max_bytes=8192,setup_deadline=deadline,parent_alive=lambda:True)
    assert process.poll() is not None and wire.closed
    process.stderr.close()


@pytest.mark.parametrize('error_type',[None,SensorPayloadError,RosWireProtocolError])
def test_receive_validation_errors_survive_clean_worker_eof_and_local_close(error_type,capsys):
    """Real child exits0; codec/protocol failure resumes only after wire close."""
    wire,process,deadline,_ = fixture()
    failure = error_type('integrity/schema failure after local close') if error_type else None

    class CloseReleasedWire(ExitRaceWire):
        def __init__(self):
            super().__init__(process,wire.frames[0],b'')
            self.blocked = threading.Event()
            self.released = threading.Event()

        def receive(self):
            if len(self.frames) == 2:
                return self.frames.pop(0)
            self.blocked.set()
            assert self.released.wait(2)
            if failure is not None:
                raise failure
            return b''

        def send(self,data):
            self.sent.append(data)
            if b'"type": "closed"' in data:
                assert self.blocked.wait(2)

        def close(self,**kwargs):
            self.closed = True
            self.released.set()

    endpoint = CloseReleasedWire()
    if failure is not None:
        with pytest.raises(error_type) as caught:
            relay(endpoint,process,max_bytes=8192,setup_deadline=deadline,parent_alive=lambda:True)
        assert caught.value is failure
    else:
        stats = relay(endpoint,process,max_bytes=8192,setup_deadline=deadline,parent_alive=lambda:True)
        assert stats['error'] is None and stats['receiver_stopped']
    assert process.returncode == 0 and endpoint.closed
    assert json.loads(endpoint.sent[-1])['cleanup']['clean'] is True
    summary = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert summary['receiver_stopped'] is True and summary['method_returncode'] == 0
    assert (summary['error'] is None) == (failure is None)
    process.stderr.close()
