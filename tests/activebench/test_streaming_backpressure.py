"""Real bounded RPC admission, consumed-input credit and runner FIFO retry."""
from collections import deque
import copy
import json
import threading
from types import SimpleNamespace

import pytest

from activebench import realtime_rpc as rpc
from activebench.realtime_protocol import SensorPacket, StateRef
from activebench.realtime_runner import RealtimeEpisodeRunner


def context():
    contract={name:'withheld' for name in ('rgb','depth','pose','intrinsics','imu')}
    contract.update(mode='minimal',oracle_services={})
    return dict(protocol='realtime_wall_v1',epoch_monotonic_s=100.,deadline_monotonic_s=200.,
        input_contract=contract,calibrations={'camera':dict(camera_intrinsics=None,imu_calibration=None)})


def packet(sequence=0):
    stamp=sequence*.1
    observation=dict(pose=None,time=stamp,step=sequence,task=None,rgb_path=None,depth_path=None,
        stream_frames=[],action_candidates=[],imu_samples=None,imu_calibration=None,intrinsics=None)
    return dict(SensorPacket(sequence,stamp,100.+stamp,'camera','','','sensor-%d'%sequence,0).to_dict(),
        packet_id='fixture:sensor:%d'%sequence,observation=observation)


def proxy(count=256,byte_limit=8388608):
    value=object.__new__(rpc.RealtimeProcessProxy)
    value.episode_id='fixture';value._initialized=True;value._capabilities={'execution':'streaming'}
    value._context=context();value._condition=threading.Condition()
    value._cancelled=value._stopping=False;value._fatal=None;value._end_input=False
    value._max_count=count;value._max_bytes=byte_limit
    value._outgoing=deque();value._out_count=value._out_bytes=0
    value._peak_out_count=value._peak_out_bytes=0
    value._last_sensor=value._last_consumed=value._last_revision=-1
    value._packets={};value._imu_rows={};value._sensor_acked=set()
    value._sensor_credits={};value._sensor_credit_bytes=0
    value._publications={};value._payload_paths=set()
    return value


def publication(value,consumed,revision=0):
    original=value._packets[consumed]
    return dict(type='state',request_id=None,received_monotonic_s=120.,validated_payload_path='/fixture/%d.json'%revision,
        publication=dict(state_ref=StateRef(revision,original['measurement_time_s'],119.,119.5,'/fixture/%d.json'%revision).to_dict(),
            planning_anchor=dict(controller_anchor_id=original['controller_anchor_id'],measurement_time_s=original['measurement_time_s'],motion_generation=0),
            consumed_sensor_sequence=consumed,payload_format='fixture',payload_sha256='a'*64,ready_for_planning=False))


def acknowledge(value,sequence):
    value._validate_stream_event(dict(type='sensor_ack',request_id=None,sequence=sequence,
        packet_id='fixture:sensor:%d'%sequence,ack_scope='method_input_queue'))


def worker(monkeypatch,tmp_path):
    monkeypatch.setenv('ACTIVEBENCH_RUNTIME_MAX_PENDING_MESSAGES','256')
    monkeypatch.setenv('ACTIVEBENCH_RUNTIME_STATE_ROOT',str(tmp_path))
    agent=SimpleNamespace(enqueue_sensor=lambda payload:None)
    value=rpc._StreamingWorker(agent,None,{},dict(options={}),None,None,'fixture',8388608)
    value.context=context()
    return value


def test_exact_ack_credit_window_ack_never_returns_credit_unready_state_does(monkeypatch):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    value=proxy();assert rpc._sensor_admission_limits(256,8388608)==(80,7340032)
    for sequence in range(80):
        assert value.try_publish_sensor(packet(sequence))
        acknowledge(value,sequence)
    before=(value._last_sensor,value._last_consumed,value._sensor_credit_bytes,copy.deepcopy(value._imu_rows),len(value._outgoing))
    # Full credit is checked before any copy/validation of a retry payload.
    assert value.try_publish_sensor(None) is False
    assert before==(value._last_sensor,value._last_consumed,value._sensor_credit_bytes,value._imu_rows,len(value._outgoing))
    first=value._sensor_credits[0]
    assert first==len(value._outgoing[0])+len(rpc._encoded(rpc._sensor_ack_frame('fixture',packet())))
    value._validate_stream_event(publication(value,0))
    assert value._last_consumed==0 and value._sensor_credit_bytes==before[2]-first
    assert value.try_publish_sensor(packet(80))
    # Another revision at the same consumed watermark grants no extra credit.
    value._validate_stream_event(publication(value,0,revision=1))
    assert not value.try_publish_sensor(None)


def test_byte_backpressure_is_atomic_and_impossible_single_packet_fails(monkeypatch):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    value=proxy(byte_limit=2400)
    assert value.try_publish_sensor(packet())
    before=(value._last_sensor,dict(value._packets),value._sensor_credit_bytes,value._out_count)
    large=packet(1);large['observation']['task']='x'*700
    assert value.try_publish_sensor(large) is False
    assert before==(value._last_sensor,value._packets,value._sensor_credit_bytes,value._out_count)
    impossible=packet(1);impossible['observation']['task']='x'*2400
    with pytest.raises(rpc.TransportOverflow,match='exact ACK'):value.try_publish_sensor(impossible)
    assert before==(value._last_sensor,value._packets,value._sensor_credit_bytes,value._out_count)


@pytest.mark.parametrize('kind',['count','bytes','enqueue'])
def test_worker_pair_failure_rolls_back_before_ack_and_never_half_admits(monkeypatch,tmp_path,kind):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    value=worker(monkeypatch,tmp_path);calls=[]
    value.agent.enqueue_sensor=lambda payload:calls.append(payload)
    if kind=='count':
        for index in range(255):value._reserve('existing:%d'%index,1)
    elif kind=='bytes':value._reserve('existing',value.max_bytes-10)
    else:
        def fail(payload):raise RuntimeError('enqueue rejected')
        value.agent.enqueue_sensor=fail
    before=(dict(value.charges),value.bytes)
    with pytest.raises((rpc.TransportOverflow,RuntimeError)):
        value._dispatch(dict(op='sensor',packet=packet()))
    assert before==(value.charges,value.bytes)
    assert value.last_sensor==-1 and value.packets=={} and not value.acknowledged and not value.imu_rows
    assert not value.outgoing and not calls


def test_worker_pre_reserved_ack_matches_host_bytes_and_preserves_full_original_packet(monkeypatch,tmp_path):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    value=worker(monkeypatch,tmp_path);captured=[];value.agent.enqueue_sensor=captured.append
    original=packet();payload=dict(op='sensor',packet=original)
    value._dispatch(payload)
    assert captured==[original] and captured[0] is not original
    assert len(value.charges)==2 and value.last_sensor==0 and value.acknowledged=={0}
    token,data,exit_code=value.outgoing[0]
    assert data==rpc._encoded(rpc._sensor_ack_frame('fixture',original))
    assert value.charges[token]==len(data) and value.charges['sensor:0']==len(rpc._encoded(payload))


def test_blocked_writer_still_charged_and_headroom_allows_control_feedback(monkeypatch,tmp_path):
    value=worker(monkeypatch,tmp_path);entered=threading.Event();unblock=threading.Event();released=threading.Event()
    def blocked_write(output,data):entered.set();assert unblock.wait(2)
    monkeypatch.setattr(rpc,'_write_frame',blocked_write)
    original=value._release
    def release(token):original(token);released.set()
    value._release=release
    for index in range(80):value._reserve('sensor:%d'%index,100)
    value._send('sensor_ack',sequence=0,packet_id='fixture:sensor:0',ack_scope='method_input_queue')
    value.writer.start();assert entered.wait(2)
    assert not value.outgoing and len(value.charges)==81 and value.bytes>8000
    value._send('control_ack',control_id='control',compute_enabled=True,quiescent=False)
    value._send('feedback_ack',feedback_id=0,ack_scope='planner_owner_processed')
    assert len(value.charges)==83 and value.peak_count<=256 and value.peak_bytes<=8388608
    unblock.set();assert released.wait(2)


def test_worker_unready_publication_returns_sensor_charge_without_initialization(monkeypatch,tmp_path):
    value=worker(monkeypatch,tmp_path);original=packet()
    value.packets={0:original};value.acknowledged={0};value.last_sensor=0
    value._reserve('sensor:0',100)
    pub=publication(SimpleNamespace(_packets=value.packets),0)['publication']
    thread=threading.Thread(target=value.emit_state,args=(pub,));thread.start();thread.join(2)
    assert not thread.is_alive() and not value.fatal and value.last_consumed==0
    assert 'sensor:0' not in value.charges
    assert json.loads(value.outgoing[0][1])['publication']['ready_for_planning'] is False


def test_runner_denied_admission_retries_original_fifo_without_duplicate_provision_or_log():
    runner=object.__new__(RealtimeEpisodeRunner)
    runner.streaming=True;runner.deadline=200.;runner._last_sensor_submitted=-1
    runner.sensor_catalog={};runner._now=lambda:120.;events=[];provisions=[];attempts=[];accept=[False]
    runner._emit=lambda kind,**payload:events.append(dict(type=kind,**payload))
    raw=packet();record=dict(packet=SensorPacket.from_dict({k:v for k,v in raw.items() if k not in ('packet_id','observation')}))
    records=[record,dict(packet=SensorPacket(1,.1,100.1,'camera','','','sensor-1',0))]
    runner.queue=SimpleNamespace(items=lambda:records)
    runner._provision_wire=lambda row:provisions.append(row) or raw['observation']
    def attempt(wire):attempts.append(wire);return accept[0]
    runner.transport=SimpleNamespace(episode_id='fixture',try_publish_sensor=attempt)
    for _ in range(4):runner._flush_streaming_sensors()
    assert len(provisions)==1 and len(events)==1 and events[0]['type']=='sensor_transport_deferred'
    assert not runner.sensor_catalog and runner._last_sensor_submitted==-1
    assert all(item is attempts[0] for item in attempts)
    accept[0]=True;runner._flush_streaming_sensors()
    assert runner._last_sensor_submitted==0 and runner.sensor_catalog[0]['packet_id']=='fixture:sensor:0'
    assert len(records)==2 and attempts[-1]['measurement_time_s']==0.
    # Existing injected transports can keep the strict packet-ID API.
    def strict(wire):
        assert wire['observation']['time']==wire['measurement_time_s']
        return wire['packet_id']
    runner.transport=SimpleNamespace(episode_id='fixture',publish_sensor=strict)
    runner._provision_wire=lambda row:packet(row['packet'].sequence)['observation']
    runner._flush_streaming_sensors()
    assert runner._last_sensor_submitted==1 and sorted(runner.sensor_catalog)==[0,1]


def test_strict_publish_interface_remains_packet_id_and_original_timestamp(monkeypatch):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    value=proxy();raw=packet()
    assert value.publish_sensor(raw)=='fixture:sensor:0'
    assert value._packets[0]['measurement_time_s']==raw['measurement_time_s']
    assert value._packets[0]['availability_monotonic_s']==raw['availability_monotonic_s']
    value._cancelled=True
    with pytest.raises(RuntimeError,match='stopped'):value.try_publish_sensor(packet(1))


@pytest.mark.parametrize('count',[2,3,8,18])
def test_existing_small_message_limits_keep_one_atomic_sensor_admission(monkeypatch,count):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    value=proxy(count=count)
    assert value.try_publish_sensor(packet())
    assert rpc._sensor_admission_limits(count,8388608)[0]>=1
    assert value._max_count==count and value._sensor_credits[0]>0


@pytest.mark.parametrize('mode',['absent','success','perception_live','watchdog_live','planner_live','cleanup_incomplete','missing_stop_proof','error','late','empty_receipt','running_receipt','missing_flags'])
def test_final_diagnostics_after_all_owners_and_with_original_deadline(monkeypatch,tmp_path,mode):
    value=worker(monkeypatch,tmp_path);clock=[120.];calls=[]
    monkeypatch.setattr(rpc.time,'monotonic',lambda:clock[0])
    value.planner=SimpleNamespace(join=lambda timeout:None,is_alive=lambda:mode=='planner_live')
    value.planner_cleanup_completed=mode!='cleanup_incomplete'
    value.agent.close_streaming=lambda:dict(perception_stopped=mode!='perception_live',
        **({} if mode=='missing_stop_proof' else dict(method_threads_stopped=mode not in ('perception_live','watchdog_live'))))
    if mode!='absent':
        def finalize(*,deadline_monotonic_s):
            calls.append(deadline_monotonic_s)
            assert value.planner_cleanup_completed and not value.planner.is_alive()
            if mode=='error':raise OSError('sync failed')
            if mode=='late':clock[0]=deadline_monotonic_s+.01
            if mode=='empty_receipt':return {}
            if mode=='running_receipt':return dict(status='running',clean=True,within_deadline=True)
            if mode=='missing_flags':return dict(status='completed')
            return dict(status='completed',clean=True,within_deadline=True)
        value.agent.finalize_diagnostics=finalize
    receipt=value._shutdown(dict(cleanup_deadline_monotonic_s=121.))
    expected_call=mode in ('success','error','late','empty_receipt','running_receipt','missing_flags')
    assert bool(calls)==expected_call
    if calls:assert calls==[121.]
    assert receipt['cleanup_deadline_monotonic_s']==121.
    assert receipt['clean'] is (mode in ('absent','success'))
    if mode=='absent':assert 'diagnostic_finalization' not in receipt
    if mode in ('error','late','empty_receipt','running_receipt','missing_flags'):
        assert any('diagnostic finalization' in error for error in receipt['errors'])


def test_actual_feedback_owner_progress_with_sensor_window_and_undrained_ack_outputs(monkeypatch,tmp_path):
    monkeypatch.setattr(rpc.time,'monotonic',lambda:120.)
    value=worker(monkeypatch,tmp_path);observed=[]
    for sequence in range(80):value._dispatch(dict(op='sensor',packet=packet(sequence)))
    assert len(value.charges)==160  # No writer has drained any input ACK.
    value.agent.on_action_feedback=observed.append
    value.planner.start();assert value.planner_setup_ready.wait(2)
    feedback=dict(feedback_id=0,event='command_completed',request_id='request',command_id='command',
        source_ref=dict(anchor_id='sensor-0',reference_time_s=0.,state_ref=None),episode_time_s=.2,reason=None)
    value._dispatch(dict(op='feedback',feedback=feedback))
    with value.condition:
        assert value.condition.wait_for(lambda:any(json.loads(data).get('type')=='feedback_ack'
            for _,data,_ in value.outgoing),timeout=2)
        value.closing=True;value.condition.notify_all()
    value.planner.join(2)
    assert not value.planner.is_alive() and observed==[feedback] and value.planner_cleanup_completed
    assert len(value.charges)==161 and value.peak_count<=256 and value.peak_bytes<=8388608


def test_actual_runner_capture_and_control_continue_while_all_input_admission_denied(tmp_path):
    from dataclasses import asdict
    from activebench.api import MethodInfo
    from activebench.realtime_runner import run_realtime_episode
    from platform_fixture import Clock,Sim,specification
    clock=Clock();sim=Sim(clock);spec=specification(scheduling='overlap');spec.max_sim_time=.6
    class DeniedTransport:
        episode_id='fixture'
        def initialize(self,**kwargs):
            return dict(info=asdict(MethodInfo('fixture',pose_access='none')),
                capabilities=dict(execution='streaming',streaming_api='activebench_streaming_v1',
                    action_feedback=True,compute_control=True,plan_without_state=True,bundled_diagnostics=True))
        def begin_episode(self,value):self.context=value
        def try_publish_sensor(self,value):return False
        def publish_sensor(self,value):raise AssertionError('strict fallback must not run when try is present')
        def set_compute_enabled(self,enabled,control_id):pass
        def poll_events(self):return []
        def end_input(self,last):raise AssertionError('deadline cancellation must not send EOS')
        def submit_feedback(self,value):pass
        def cancel(self,reason):pass
        def close(self,**kwargs):return dict(remaining_owned_pids=[],reaped=True,threads_stopped=True)
    transport=DeniedTransport()
    result=run_realtime_episode(spec,transport,tmp_path,sim,clock=clock,sleep=clock.sleep)
    assert result['clock']['final_sim_time']==pytest.approx(.6)
    assert len(sim.observed)>=6 and result['runtime']['num_decision_requests']==0
    assert result['runtime']['input_not_submitted_count']==len(sim.observed)
    assert result['runtime']['input_without_online_state_count']==len(sim.observed)
    assert result['runtime']['input_submitted_without_online_state_count']==0
    events=[json.loads(line) for line in (tmp_path/'runtime-events.jsonl').read_text().splitlines()]
    deferred=[row for row in events if row['type']=='sensor_transport_deferred']
    censored=[row for row in events if row['type']=='sensor_transport_pending_censored']
    omitted=[row for row in events if row['type']=='sensor_end_of_input_omitted']
    assert len(deferred)==1 and censored[0]['count']==len(sim.observed)
    assert len(omitted)==1 and omitted[0]['last_admitted_sequence']==-1
    assert omitted[0]['unsent_count']==len(sim.observed)
    assert omitted[0]['eos_sent'] is omitted[0]['eos_ack_expected'] is False
    timing=[json.loads(line) for line in (tmp_path/'runtime-timing.jsonl').read_text().splitlines()]
    assert sum(row['type']=='control_actor_update' for row in timing)>=50
