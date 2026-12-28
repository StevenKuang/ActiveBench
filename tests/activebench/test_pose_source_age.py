"""Named estimated-pose ablation; original anchors and other clocks survive."""
import copy
from dataclasses import asdict
import hashlib
import json

import pytest

from activebench.api import AgentAction, MethodInfo
from activebench.realtime_protocol import RealtimeConfig, StateRef, StatePublication, PlanningAnchor, action_rejection
from activebench.realtime_selection import FreshAnchorSelector
from activebench.realtime_runner import run_realtime_episode
from platform_fixture import Clock, Sim, specification


def publication(stamp=1., generation=3, revision=1):
    return StatePublication(StateRef(revision, stamp, 103., 103., 'old.json'),
        PlanningAnchor('source',stamp,generation),0,'fixture', '0'*64,True)


def selection_context(pub, policy='bounded_v1'):
    return dict(now=105.,epoch=100.,deadline=120.,motion_generation=3,last_planned_revision=-1,
        max_source_age_s=2.,delivered_anchors={'source':{'anchor':pub.planning_anchor}},pose_source_age_policy=policy)


@pytest.mark.parametrize('policy,selected',[('bounded_v1',False),('no_upper_bound_v1',True)])
def test_selector_only_removes_upper_comparison(policy, selected):
    pub = publication()
    selector = FreshAnchorSelector(); selector.admit(pub)
    result, events = selector.select(**selection_context(pub,policy))
    assert (result is pub) is selected
    if not selected:
        assert events[0]['reason'] == 'source_expired'
    assert pub.planning_anchor.measurement_time_s == 1.


@pytest.mark.parametrize('mutation,reason',[
    ({'now':100.5},'source_future'),({'motion_generation':4},'motion_generation'),
    ({'delivered_anchors':{}},'anchor_not_delivered'),({'last_planned_revision':1},'submitted_floor'),
    ({'now':120.},'episode_deadline')])
def test_unbounded_selector_keeps_every_independent_gate(mutation, reason):
    pub=publication(); context=selection_context(pub,'no_upper_bound_v1'); context.update(mutation)
    assert FreshAnchorSelector.rejection(pub,**context) == reason


@pytest.mark.parametrize('value',['infinite',None,True])
def test_config_rejects_unsupported_age_policy(value):
    with pytest.raises(ValueError,match='pose_source_age_policy'):
        RealtimeConfig(pose_source_age_policy=value)


def request():
    return dict(request_id='old',submitted_monotonic_s=105.,deadline_monotonic_s=120.,
        anchor_id='source',motion_generation=3,reference_time_s=1.,state_ref=publication().state_ref.to_dict())


def test_reply_treatment_preserves_raw_age_future_motion_completion_ttl_and_episode():
    req=request(); original=copy.deepcopy(req)
    def reject(value, config, **overrides):
        arguments=dict(now=105.2,created_at=105.1,epoch=100.,deadline=120.,motion_generation=3,config=config)
        arguments.update(overrides)
        return action_rejection(value,**arguments)
    bounded=RealtimeConfig(); relaxed=RealtimeConfig(pose_source_age_policy='no_upper_bound_v1')
    assert reject(req,bounded)=='source_age_exceeded'
    assert reject(req,relaxed) is None
    assert reject(dict(req,state_ref=None),relaxed)=='source_age_exceeded'
    assert reject(dict(req,reference_time_s=6.),relaxed)=='source_reference_future'
    assert reject(req,relaxed,motion_generation=4)=='anchor_motion_invalidated'
    assert reject(req,relaxed,now=107.2)=='action_expired'
    assert reject(req,relaxed,created_at=105.3)=='invalid_completion_time'
    assert reject(req,relaxed,now=120.)=='deadline_before_submission'
    assert req==original
    with pytest.raises(ValueError,match='finite'):
        reject(dict(req,reference_time_s=float('nan')),relaxed)


class DelayedEstimatedTransport:
    """Authentic runner/selector/action boundary; fake estimator and transport reader."""
    episode_id='old-pose-fixture'
    def __init__(self,clock,out):
        self.clock=clock; self.out=out; self.events=[]; self.pending=None; self.requests=[]; self.first=None; self.published=False
    def initialize(self,**kwargs):
        return dict(info=asdict(MethodInfo('fixture',pose_access='none')),
            capabilities=dict(execution='streaming',streaming_api='activebench_streaming_v1',
                action_feedback=True,compute_control=True,plan_without_state=False))
    def begin_episode(self,context): self.context=context
    def publish_sensor(self,packet):
        if self.first is None:self.first=packet
        self.events.append(dict(type='sensor_ack',sequence=packet['sequence'],packet_id=packet['packet_id'],
            ack_scope='method_input_queue',received_monotonic_s=self.clock()))
        return packet['packet_id']
    def submit_act(self,observation,req):
        self.requests.append(copy.deepcopy(req))
        self.pending=dict(type='action',request_id=req['request_id'],request=req,
            action=AgentAction.move_rel([.1,0,0]).to_dict(),created_monotonic_s=self.clock()+.01)
    def poll_events(self):
        result,self.events=self.events,[]
        if self.first is not None and not self.published and self.clock()>=self.context['epoch_monotonic_s']+3.:
            self.published=True; p=self.out/'method'/'old.json';p.parent.mkdir(exist_ok=True);p.write_text('{}')
            first=self.first
            pub=StatePublication(StateRef(1,first['measurement_time_s'],self.clock(),self.clock(),str(p)),
                PlanningAnchor(first['controller_anchor_id'],first['measurement_time_s'],first['motion_generation']),
                first['sequence'],'fixture_estimate_v1',hashlib.sha256(p.read_bytes()).hexdigest(),True)
            result.append(dict(type='state',publication=pub.to_dict(),received_monotonic_s=self.clock(),
                payload_validated=True,validated_payload_path=str(p)))
        if self.pending is not None and self.clock()>=self.pending['created_monotonic_s']:
            result.append(dict(self.pending,received_monotonic_s=self.clock()));self.pending=None
        return result
    def submit_feedback(self,feedback):pass
    def set_compute_enabled(self,*args):pass
    def end_input(self,last):pass
    def cancel(self,reason):pass
    def close(self,**kwargs):return dict(remaining_owned_pids=[],reaped=True,threads_stopped=True)


@pytest.mark.parametrize('policy,expected',[('bounded_v1',0),('no_upper_bound_v1',1)])
def test_full_runner_forwards_selector_policy_and_accepts_only_named_old_estimated_reply(tmp_path,policy,expected):
    clock=Clock();sim=Sim(clock);transport=DelayedEstimatedTransport(clock,tmp_path)
    spec=specification(scheduling='overlap',decision_hz=2.,planning_state_policy='freshest_valid_anchor_v1',
        pose_source_age_policy=policy)
    spec.max_sim_time=4.;spec.max_captures=100000
    manifest=run_realtime_episode(spec,transport,tmp_path,sim,clock=clock,sleep=clock.sleep)
    assert manifest['failure'] is None and len(transport.requests)==expected
    assert manifest['runtime']['config']['pose_source_age_policy']==policy
    if expected:
        action=manifest['actions'][0]
        assert not action['discarded'] and action['snapshot_time_s']==0.
        assert action['action_age_at_submission_s']>2.
        assert transport.requests[0]['state_ref']['revision']==1
        assert action['envelope']['valid_until_monotonic_s']==min(action['created_monotonic_s']+2.,manifest['clock']['deadline_monotonic_s'])
    events=[json.loads(s) for s in (tmp_path/'runtime-events.jsonl').read_text().splitlines()]
    selections=[e for e in events if e['type']=='state_selection']
    assert selections and all(e['pose_source_age_policy']==policy for e in selections)
