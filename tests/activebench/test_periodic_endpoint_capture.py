"""Main-only periodic endpoint joining; real owner/clock CPU contracts."""
from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

from activebench.api import AgentAction,MethodInfo
from activebench import realtime_rpc as rpc
from activebench.realtime_protocol import ActionEnvelope,SensorPacket
from activebench.realtime_runner import RealtimeEpisodeRunner,run_realtime_episode
from platform_fixture import Clock,Sim,specification


class Streaming:
    episode_id='periodic-fixture'
    def __init__(self,clock,*,periodic=True,action=None):
        self.clock=clock;self.periodic=periodic;self.action=action;self.events=[];self.pending=None;self.requests=[]
    def initialize(self,**kwargs):
        caps=dict(execution='streaming',streaming_api='activebench_streaming_v1',action_feedback=True,
            compute_control=True,plan_without_state=True,bundled_diagnostics=True)
        if self.periodic:caps['periodic_endpoint_capture_v1']=True
        return dict(info=asdict(MethodInfo('sampling-fixture',pose_access='none')),capabilities=caps)
    def begin_episode(self,context):self.context=context
    def publish_sensor(self,packet):
        self.events.append(dict(type='sensor_ack',sequence=packet['sequence'],packet_id=packet['packet_id'],
            ack_scope='method_input_queue',received_monotonic_s=self.clock()))
        return packet['packet_id']
    def submit_act(self,observation,request):
        self.requests.append(request)
        action=self.action if self.action is not None and len(self.requests)==1 else AgentAction.hover(.037)
        self.pending=dict(type='action',request_id=request['request_id'],request=request,action=action.to_dict(),
            created_monotonic_s=self.clock()+.001,received_monotonic_s=self.clock()+.001)
    def poll_events(self):
        result,self.events=self.events,[]
        if self.pending is not None and self.clock()>=self.pending['received_monotonic_s']:
            result.append(self.pending);self.pending=None
        return result
    def submit_feedback(self,feedback):pass
    def set_compute_enabled(self,*args):pass
    def end_input(self,last):self.last_sequence=last
    def cancel(self,reason):pass
    def close(self,**kwargs):return dict(remaining_owned_pids=[],reaped=True,threads_stopped=True)


def execute(tmp_path,*,duration=1.,periodic=True,action=None,sim_factory=None):
    clock=Clock();sim=Sim(clock) if sim_factory is None else sim_factory(clock)
    spec=specification(scheduling='overlap',decision_hz=20.,rgb_hz=10.,control_hz=100.)
    spec.max_sim_time=duration;spec.max_captures=100000
    transport=Streaming(clock,periodic=periodic,action=action)
    manifest=run_realtime_episode(spec,transport,tmp_path,sim,clock=clock,sleep=clock.sleep)
    events=[json.loads(line) for line in (tmp_path/'runtime-events.jsonl').read_text().splitlines()]
    return manifest,events,transport


def test_120_seconds_integer_half_open_ticks_and_many_hovers_never_add_exposures(tmp_path):
    manifest,events,transport=execute(tmp_path,duration=120.)
    exposures=manifest['sensor_publications']
    assert len(exposures)==1200 and manifest['failure'] is None
    assert [row['nominal_tick_s'] for row in exposures]==[tick/10 for tick in range(1200)]
    assert all('periodic_rgb' in row['capture_reason'] for row in exposures)
    assert sum(row['capture_reason']=='action_arrival' for row in exposures)==0
    assert len(transport.requests)>100 and manifest['runtime']['config']['max_rgb_queue']==1200
    assert manifest['runtime']['config']['max_source_age_s']==manifest['runtime']['config']['action_ttl_s']==2.


def test_true_motion_endpoint_gets_next_real_periodic_rgb_with_original_ttl(tmp_path):
    manifest,events,_=execute(tmp_path,action=AgentAction.move_rel([.037,0,0]))
    started=next(row for row in events if row['type']=='command_started')
    reached=next(row for row in events if row['type']=='waypoint_reached' and row['command_id']==started['command_id'])
    completed=next(row for row in events if row['type']=='command_completed' and row['command_id']==started['command_id'])
    frame=manifest['sensor_publications'][completed['endpoint_sensor_sequence']]
    assert frame['time']>=reached['boundary_time_s'] and frame['time']-reached['boundary_time_s']<=.1000001
    assert frame['capture_reason']=='periodic_rgb_and_action_arrival'
    assert frame['availability_monotonic_s']<manifest['clock']['deadline_monotonic_s']
    assert started['valid_until_monotonic_s']==min(started['created_monotonic_s']+2.,manifest['clock']['deadline_monotonic_s'])
    assert manifest['clock']['path_length_m']>0


def test_default_streaming_retains_immediate_endpoint_exposure(tmp_path):
    manifest,_,_=execute(tmp_path,duration=.6,periodic=False)
    assert any(row['capture_reason']=='action_arrival' for row in manifest['sensor_publications'])
    assert 'periodic_endpoint_capture_v1' not in manifest['runtime']['capabilities']


def pending_owner(*,source=.2,availability=100.21,deadline=101.,remaining=False,terminal=False):
    owner=object.__new__(RealtimeEpisodeRunner)
    owner.periodic_endpoint_capture=True;owner._action_capture_due=True
    command=dict(command_id='original',nominal_end_monotonic_s=100.15,valid_until_monotonic_s=100.9,
        remaining=['next-stage'] if remaining else [],waypoint_capture_sequence=2)
    if terminal:command.update(trajectory_id='takeoff',terminal_sent=True,endpoint_capture_sequence=2)
    owner._continuation=command;owner.epoch=100.;owner.deadline=deadline;owner.elapsed=.2
    owner._last_capture_record=dict(packet=SensorPacket(2,source,availability,'camera','','','sensor-2',0))
    owner._now=lambda:100.22;owner._advance=lambda now:None;owner.legacy_endpoint=False
    owner._emit=lambda kind,**payload:owner.receipts.append(dict(type=kind,**payload))
    owner.receipts=[];owner._offer_endpoint=lambda *args,**kwargs:None
    return owner,command


@pytest.mark.parametrize('source,availability',[(.1,100.21),(.2,101.),(.2,101.1)])
def test_capture_called_but_wrong_source_or_late_availability_does_not_clear_pending(source,availability):
    owner,command=pending_owner(source=source,availability=availability)
    owner._resume_after_capture()
    assert owner._continuation is command and owner._action_capture_due and not owner.receipts


@pytest.mark.parametrize('kind',['terminal','waypoint','expired'])
def test_startup_waypoint_and_original_expiry_after_eligible_periodic_capture(kind):
    owner,command=pending_owner(remaining=kind=='waypoint',terminal=kind=='terminal')
    resumed=[];owner._start_stage=lambda original,now:resumed.append((original,now))
    if kind=='expired':owner._now=lambda:100.95;owner._legacy_fail=lambda *args,**kwargs:None
    original_ttl=command['valid_until_monotonic_s'];owner._resume_after_capture()
    assert owner._continuation is None and command['valid_until_monotonic_s']==original_ttl
    if kind=='terminal':assert owner.receipts[0]['type']=='takeoff_terminal_capture_available'
    elif kind=='waypoint':assert resumed[0][0] is command
    else:assert owner.receipts[0]['type']=='command_expired' and not resumed


def test_late_render_at_cutoff_keeps_pending_and_explicitly_censors(tmp_path):
    class LateSim(Sim):
        def observe(self,*args,**kwargs):
            result=super().observe(*args,**kwargs)
            if len(self.observed)==2:self.clock.sleep(.2)
            return result
    manifest,events,_=execute(tmp_path,duration=.25,sim_factory=LateSim)
    assert any(row['type']=='endpoint_capture_censored' for row in events)
    assert manifest['sensor_publications'][-1]['eligible_online'] is False
    assert not any(row['type']=='command_completed' for row in events)


def test_actual_clipped_boundary_is_used_for_endpoint_capture():
    owner,command=pending_owner(source=.12,terminal=True)
    command.update(end_monotonic_s=100.1,nominal_end_monotonic_s=100.8,truncated=True)
    owner._resume_after_capture()
    assert owner._continuation is None
    assert owner.receipts[0]['type']=='takeoff_terminal_capture_available'
    assert owner.receipts[0]['physical_goal_monotonic_s']==100.1


def test_terminal_startup_late_render_has_capture_censor_without_second_command_terminal(tmp_path):
    clock=Clock()
    class LateSim(Sim):
        def observe(self,*args,**kwargs):
            result=super().observe(*args,**kwargs)
            if len(self.observed)==2:self.clock.sleep(.2)
            return result
    sim=LateSim(clock);spec=specification(scheduling='overlap',decision_hz=20.)
    spec.max_sim_time=.25;spec.max_captures=10000
    owner=RealtimeEpisodeRunner(spec,sim,tmp_path,clock=clock,sleep=clock.sleep)
    owner.setup_started=clock()
    owner.simulator_setup_wall_s=0.
    owner.simulator_setup_measurement='CPU fixture'
    advance=owner._advance
    def startup_terminal(now):
        advance(now)
        command=owner._continuation
        # Isolate the real startup terminal/capture lifecycle without running a
        # separate physical startup experiment in this CPU boundary contract.
        if command and not command.get('terminal_sent'):
            command.update(trajectory_id='startup-fixture',terminal_sent=True)
            owner._emit('command_completed',command_id=command['command_id'],
                source_time_s=command['end_monotonic_s']-owner.epoch,receipt_scope='synthetic_physical_goal_boundary')
    owner._advance=startup_terminal
    owner.run(Streaming(clock))
    events=[json.loads(line) for line in (tmp_path/'runtime-events.jsonl').read_text().splitlines()]
    completed=[row for row in events if row['type']=='command_completed']
    assert len(completed)==1
    command_id=completed[0]['command_id']
    assert any(row['type']=='takeoff_terminal_capture_unavailable' and row['command_id']==command_id for row in events)
    assert any(row['type']=='endpoint_capture_censored' and row['command_id']==command_id for row in events)
    assert not any(row['type']=='command_expired' and row['command_id']==command_id for row in events)
    assert owner._continuation is None and owner._action_capture_due is False


@pytest.mark.parametrize('kind',['scan','takeoff'])
@pytest.mark.parametrize('stage',['entry','feedback'])
def test_control_start_cannot_overwrite_pending_at_entry_or_after_expensive_feedback(kind,stage):
    import math
    from activebench.realtime_scan import ScanControlReply
    from activebench.realtime_takeoff import TakeoffControlReply
    from activebench.realtime_protocol import RealtimeConfig
    from unittest.mock import patch
    owner,original=pending_owner();owner.streaming=True;owner.motion_generation=0
    owner.capabilities={'continuous_scan_control_v1':True,'continuous_takeoff_control_v1':True}
    owner.config=RealtimeConfig(scheduling='overlap');owner.spec=SimpleNamespace(motion=SimpleNamespace(yaw_rate=math.pi/3,speed=1.))
    # Takeoff admission reads the start pitch (pitch-excitation profile check, 4f9d2f0a) and the declared
    # dynamics (None when the spec declares no motion_dynamics, as the constructor sets it).
    owner.pose=SimpleNamespace(pitch=0.);owner.dynamics=None
    owner.scan=owner.takeoff=None;owner.scan_attempted=owner.takeoff_attempted=False;owner.takeoff_starts=0
    owner.scan_replies=[];owner.takeoff_replies=[];owner.command_sources={};owner.active=None;owner.segments=[]
    request=dict(request_id='new',anchor_id='input',reference_time_s=0.,state_ref=None,
        submitted_monotonic_s=100.2,motion_generation=0,deadline_monotonic_s=101.)
    owner.pending={'request':request}
    owner.delivered_anchors={'input':dict(anchor=SimpleNamespace(measurement_time_s=0.,motion_generation=0),sequence=0)}
    owner._feedback=lambda *args,**kwargs:None
    if stage=='feedback':owner._continuation=None;owner._action_capture_due=False
    count=[0]
    def advance(now):
        count[0]+=1
        if count[0]>=(1 if stage=='entry' else 2):owner._continuation=original;owner._action_capture_due=True
    owner._advance=advance
    reply=ScanControlReply.start('new') if kind=='scan' else TakeoffControlReply.start('new')
    event=dict(request_id='new',request=request,created_monotonic_s=100.21,**{kind+'_control':reply.to_dict()})
    with patch('activebench.realtime_runner.action_rejection',return_value=None):
        getattr(owner,'_'+kind+'_event')(event)
    assert owner._continuation is original and owner._action_capture_due and owner.active is None
    assert owner.receipts[-1]['reason']=='awaiting_periodic_endpoint_capture'


@pytest.mark.parametrize('stage',['entry','route_prepare','receipt','feedback'])
def test_inflight_action_cannot_overwrite_pending_even_after_costly_advance(stage):
    owner,command=pending_owner();owner.streaming=True;owner.pose=SimpleNamespace(copy=lambda:None)
    # _commit reads the optional declared pitch range from spec.motion for every action (2897cbfe/a4cc1d78);
    # this motion declares none.
    owner.spec=SimpleNamespace(collision='none',motion=SimpleNamespace());owner.config=SimpleNamespace()
    owner.command_sources={};owner.scan=owner.takeoff=None;owner.motion_generation=0
    calls=[0]
    if stage!='entry':owner._continuation=None;owner._action_capture_due=False
    def advance(now):
        calls[0]+=1
        threshold=dict(entry=1,route_prepare=2,receipt=3,feedback=4)[stage]
        if calls[0]>=threshold:owner._continuation=command;owner._action_capture_due=True
    owner._advance=advance
    owner._feedback=lambda *args,**kwargs:None
    request=dict(request_id='new')
    envelope=SimpleNamespace(created_monotonic_s=100.2,command_id='new')
    # This boundary fixture isolates the pending guard; action authority is
    # independently covered by existing real runtime contracts.
    from unittest.mock import patch
    with patch('activebench.realtime_runner.action_rejection',return_value=None):
        reason,_=owner._commit(AgentAction.hover(.1),envelope,request,100.2)
    assert reason=='awaiting_periodic_endpoint_capture' and owner._continuation is command
    assert owner._action_capture_due


@pytest.mark.parametrize('flag',[False,1,None,'true'])
def test_capability_is_strict_true_and_unified_only(flag):
    declaration=dict(execution='streaming',streaming_api='activebench_streaming_v1',action_feedback=True,compute_control=True,plan_without_state=True)
    with pytest.raises(rpc.UnsupportedCapability):rpc._streaming_capabilities(dict(declaration,periodic_endpoint_capture_v1=flag))
    assert 'periodic_endpoint_capture_v1' not in rpc._streaming_capabilities(declaration)
    pytest.importorskip('raum.policy.unified')   # the method's agents; absent from the release
    from raum.policy.unified import RaumUnifiedAgent
    from raum.policy.joint import RaumJointAgent
    main=object.__new__(RaumUnifiedAgent);main.config={'bootstrap_policy':'lr_fb_v1'}
    old=object.__new__(RaumJointAgent);old.config=main.config
    assert main.realtime_capabilities()['periodic_endpoint_capture_v1'] is True
    assert 'periodic_endpoint_capture_v1' not in old.realtime_capabilities()
