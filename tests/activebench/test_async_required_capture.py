"""CPU owner/writer contract fixtures; no native algorithms or GPU."""
from pathlib import Path
from dataclasses import asdict
import numpy as np
import pytest
from activebench.api import AgentAction,MethodInfo
from activebench.realtime_runner import run_realtime_episode
from platform_fixture import Clock,Sim,Transport,specification

class Writer:
    instances=[]
    def __init__(self,root,**kwargs):
        self.root=Path(root);self.jobs=[];self.completed=[];self.endpoints=[]
        self.instances.append(self)
    def submit(self,sequence,exposure_s,assets):
        # This stands in for synchronous bounded SHM copy, not deferred aliases.
        self.jobs.append((sequence,exposure_s,{p:dict(v,array=v['array'].copy()) for p,v in assets.items()}))
    def poll(self):return []
    def receipt(self):return dict(process_integrity_pass=True,remaining_owned_pids=[])
    def begin_close(self,*args):self.endpoints.append(args)
    def finish_close(self,*args):self.endpoints.append(args);return self.receipt()

class SensorWriter(Writer):
    clock=None;delay=.949;missing=False;reverse=False;base_epoch=103.
    def poll(self):
        ready=[]
        for sequence,exposure,assets in self.jobs:
            if sequence in self.completed or self.clock()<self.base_epoch+exposure+self.delay:continue
            for rel,asset in assets.items():
                path=self.root/rel;path.parent.mkdir(parents=True,exist_ok=True)
                if not self.missing:
                    if asset['kind']=='rgb_png':
                        from activebench.common.image import save_rgb_png
                        save_rgb_png(path,asset['array'])
                    else:
                        with path.open('wb') as f:np.save(f,asset['array'])
            self.completed.append(sequence);ready.append(dict(sequence=sequence,exposure_s=exposure,
                completion={'e':self.base_epoch+exposure+self.delay-.01},owner_received_monotonic_s=self.clock()))
        return list(reversed(ready)) if self.reverse else ready


def execute(tmp_path,monkeypatch,*,duration=1.5,depth=False,missing=False,endpoint=False,mask_failure=None):
    import activebench.realtime_eval_writer as writers
    Writer.instances=[];clock=Clock();SensorWriter.clock=clock;SensorWriter.missing=missing
    monkeypatch.setattr(writers,'EvalWriter',Writer)
    monkeypatch.setattr(writers,'RequiredSensorWriter',SensorWriter)
    spec=specification(rgb_hz=10.,decision_hz=2.,capture_persistence_policy='causal_required_async_sensor_v1')
    if mask_failure:spec.realtime['evaluator_mask_storage_policy']='bundle_npz_v1'
    spec.max_sim_time=duration
    info=MethodInfo('fixture',needs_depth=depth,pose_access='gt' if depth else 'none')
    transport=Transport(clock,[AgentAction.hover(.1)]*100,[0.]*100,info)
    if endpoint:
        initialize=transport.initialize
        def completed_endpoint(**kwargs):
            ready=initialize(**kwargs);ready['capabilities']['legacy_observation_contract']='completed_action_endpoint_v1'
            return ready
        transport.initialize=completed_endpoint
    sim=Sim(clock)
    if mask_failure:
        observe=sim.observe
        def malformed(*args,**kwargs):
            result=observe(*args,**kwargs)
            if mask_failure=='missing':del result['distractor_mask']
            elif mask_failure=='nonbool':result['human_mask']=np.zeros((3,4),np.uint8)
            else:result['object_mask']=np.zeros((2,4),bool)
            return result
        sim.observe=malformed
    result=run_realtime_episode(spec,transport,tmp_path,sim,clock=clock,sleep=clock.sleep)
    return result,transport,sim,clock,Writer.instances


def test_949ms_writer_stall_does_not_stall_exposures_or_publish_early(tmp_path,monkeypatch):
    result,transport,sim,clock,writers=execute(tmp_path,monkeypatch)
    times=[x[0] for x in sim.observed]
    assert len(times)>=14 and max(np.diff(times))<.101
    assert transport.observations and all(r['submitted_monotonic_s']>=103.949 for r in transport.requests)
    assert [row['index'] for row in result['sensor_publications']]==list(range(len(result['sensor_publications'])))
    assert all(row['availability_monotonic_s']>=103.+row['time']+.949 for row in result['sensor_publications'] if row['eligible_online'])
    assert result['runtime']['cleanup']['required_sensor_writer']['process_integrity_pass']
    assert writers[0].endpoints==writers[1].endpoints
    assert result['runtime']['required_sensor_persistence']['pending_recording_only_sequences']


def test_required_assets_immutable_and_GT_only_in_evaluator(tmp_path,monkeypatch):
    _,_,_,_,writers=execute(tmp_path,monkeypatch)
    sensor=next(w for w in writers if isinstance(w,SensorWriter));evaluator=next(w for w in writers if not isinstance(w,SensorWriter))
    assert all(set(a['kind'] for a in assets.values())=={'rgb_png'} for _,_,assets in sensor.jobs)
    assert any('depth' in p for _,_,assets in evaluator.jobs for p in assets)
    first=sensor.jobs[0][2];last=sensor.jobs[-1][2]
    assert not np.shares_memory(next(iter(first.values()))['array'],next(iter(last.values()))['array'])


def test_missing_completed_asset_fails_closed(tmp_path,monkeypatch):
    with pytest.raises(RuntimeError,match='completed required sensor asset missing'):
        execute(tmp_path,monkeypatch,missing=True)


def test_postdeadline_completions_never_online(tmp_path,monkeypatch):
    result,transport,sim,clock,writers=execute(tmp_path,monkeypatch,duration=.5)
    assert not transport.observations and not any(r['eligible_online'] for r in result['sensor_publications'])


def test_required_writer_overflow_and_death_remain_failure(tmp_path,monkeypatch):
    original=SensorWriter.submit
    def overflow(*args,**kwargs):raise RuntimeError('bounded sensor writer full')
    monkeypatch.setattr(SensorWriter,'submit',overflow)
    with pytest.raises(RuntimeError,match='bounded sensor writer full'):execute(tmp_path/'overflow',monkeypatch)
    monkeypatch.setattr(SensorWriter,'submit',original)
    monkeypatch.setattr(SensorWriter,'poll',lambda *a:(_ for _ in ()).throw(RuntimeError('writer child died')))
    with pytest.raises(RuntimeError,match='writer child died'):execute(tmp_path/'dead',monkeypatch)


def test_out_of_order_completions_are_published_FIFO(tmp_path,monkeypatch):
    monkeypatch.setattr(SensorWriter,'reverse',True)
    result,_,_,_,_=execute(tmp_path,monkeypatch)
    rows=[r for r in result['sensor_publications'] if r['eligible_online']]
    assert [r['index'] for r in rows]==list(range(len(rows)))


def test_actual_two_writer_processes_cpu(tmp_path):
    import time
    class ActualClock:
        def __call__(self):return time.monotonic()
        def sleep(self,duration):time.sleep(duration)
    clock=ActualClock();sim=Sim();spec=specification(rgb_hz=10.,decision_hz=2.,capture_persistence_policy='causal_required_async_sensor_v1')
    spec.max_sim_time=.35
    class ActualTransport(Transport):
        def initialize(self,**kwargs):
            return dict(info=asdict(self.info),capabilities=dict(execution='legacy_blocking',bundled_diagnostics=True,
                legacy_observation_contract='latest_periodic_v1',legacy_observation_contract_source='method_hook'))
    transport=ActualTransport(clock,[AgentAction.hover(.1)]*10,[0.]*10)
    result=run_realtime_episode(spec,transport,tmp_path,sim,clock=clock,sleep=clock.sleep)
    assert result['failure'] is None
    cleanup=result['runtime']['cleanup']
    for key in ['evaluator_writer','required_sensor_writer']:
        assert cleanup[key]['process_integrity_pass'] and cleanup[key]['returncode']==0
        assert cleanup[key]['remaining_owned_pids']==[]
    assert any(r['eligible_online'] for r in result['sensor_publications'])


def test_pending_endpoint_binds_one_exposure_without_duplicate_arrival_capture(tmp_path,monkeypatch):
    result,transport,sim,clock,writers=execute(tmp_path,monkeypatch,duration=2.5,endpoint=True)
    arrivals=[r for r in result['sensor_publications'] if 'action_arrival' in r['capture_reason']]
    assert arrivals
    assert all(b['time']-a['time']>=.949 for a,b in zip(arrivals,arrivals[1:]))
    available=[r for r in arrivals if r['eligible_online']]
    assert all('command_id' in r for r in available)
    assert len({r['command_id'] for r in available})==len(available)


def test_new_policy_streaming_periodic_endpoint_keeps_exposure_grid_and_join(tmp_path,monkeypatch):
    import activebench.realtime_eval_writer as writers
    from test_periodic_endpoint_capture import Streaming
    import json
    clock=Clock();SensorWriter.clock=clock
    monkeypatch.setattr(SensorWriter,'base_epoch',100.)
    monkeypatch.setattr(SensorWriter,'delay',.2)
    monkeypatch.setattr(writers,'EvalWriter',Writer)
    monkeypatch.setattr(writers,'RequiredSensorWriter',SensorWriter)
    spec=specification(scheduling='overlap',decision_hz=20.,rgb_hz=10.,control_hz=100.,
        capture_persistence_policy='causal_required_async_sensor_v1')
    spec.max_sim_time=1.5;spec.max_captures=100000
    transport=Streaming(clock,action=AgentAction.move_rel([.037,0,0]))
    result=run_realtime_episode(spec,transport,tmp_path,Sim(clock),clock=clock,sleep=clock.sleep)
    rows=result['sensor_publications']
    assert len(rows)==15 and [r['nominal_tick_s'] for r in rows]==[tick/10 for tick in range(15)]
    assert not any(r['capture_reason']=='action_arrival' for r in rows)
    events=[json.loads(line) for line in (tmp_path/'runtime-events.jsonl').read_text().splitlines()]
    completed=[e for e in events if e['type']=='command_completed']
    assert completed
    for event in completed:
        row=rows[event['endpoint_sensor_sequence']]
        assert row['eligible_online'] and row['availability_monotonic_s']>=100.+row['time']+.2
        assert row['command_id']==event['command_id']


@pytest.mark.parametrize('mask_failure',['missing','nonbool','shape'])
def test_bundle_original_mask_contract_never_fabricates_GT_masks(tmp_path,monkeypatch,mask_failure):
    with pytest.raises(RuntimeError,match='bundle.*(original|Boolean)'):
        execute(tmp_path,monkeypatch,mask_failure=mask_failure)


def test_child_completion_owner_poll_and_availability_are_distinct(tmp_path,monkeypatch):
    result,_,_,_,_=execute(tmp_path,monkeypatch)
    rows=[r for r in result['sensor_publications'] if r['eligible_online']]
    assert rows
    for row in rows:
        assert row['required_persistence_completed_monotonic_s']<row['required_owner_received_monotonic_s']
        assert row['required_owner_received_monotonic_s']<=row['availability_monotonic_s']


def test_queue_admission_failure_preserves_exactly_one_row_per_real_exposure(tmp_path,monkeypatch):
    from activebench.realtime_runner import BoundedFIFO
    import json
    monkeypatch.setattr(BoundedFIFO,'append',lambda *a:(_ for _ in ()).throw(RuntimeError('queue full')))
    with pytest.raises(RuntimeError,match='queue full'):execute(tmp_path,monkeypatch)
    manifest=json.loads((tmp_path/'manifest.json').read_text())
    rows=manifest['sensor_publications']
    assert [r['index'] for r in rows]==list(range(len(rows)))
    assert rows[0]['admission_failure']=='queue full' and rows[0]['eligible_online'] is False


def test_superseded_pending_endpoint_never_resumes_or_clears_new_command(tmp_path,monkeypatch):
    from activebench.realtime_runner import RealtimeEpisodeRunner
    clock=Clock();sim=Sim(clock);spec=specification(capture_persistence_policy='causal_required_async_sensor_v1')
    runner=RealtimeEpisodeRunner(spec,sim,tmp_path,clock=clock,sleep=clock.sleep)
    runner.epoch=100.;runner.deadline=110.;runner.info=MethodInfo('fixture',pose_access='none')
    runner.capabilities={};runner.imu=None;runner.transport=type('Transport',(),{})()
    sensor=SensorWriter(tmp_path);SensorWriter.clock=clock
    monkeypatch.setattr(SensorWriter,'base_epoch',100.)
    runner._sensor_writer=sensor;runner._eval_writer=Writer(tmp_path)
    old=dict(command_id='old',remaining=[]);new=dict(command_id='new',remaining=[])
    runner._continuation=old;runner._action_capture_due=True
    pose=sim.start_pose();result=sim.observe(pose,0.)
    runner._capture_required_async(result,pose,0,0.,0.,100.,100.,'action_arrival',None,None)
    runner._continuation=new
    runner._resume_after_capture=lambda:pytest.fail('superseded command completion resumed new command')
    clock.sleep(1.)
    runner._drain_required_writer()
    assert runner._continuation is new and runner._action_capture_due is True
    assert runner.sensor_log[0]['command_id']=='old'
    assert 'endpoint_capture_sequence' not in new


@pytest.mark.parametrize('kind',['rgba','float','invalid'])
def test_required_rgb_matches_original_saver_and_freezes_source(tmp_path,monkeypatch,kind):
    from activebench.common.image import save_rgb_png
    from activebench.realtime_runner import RealtimeEpisodeRunner
    from PIL import Image
    clock=Clock();sim=Sim(clock);spec=specification(capture_persistence_policy='causal_required_async_sensor_v1')
    runner=RealtimeEpisodeRunner(spec,sim,tmp_path,clock=clock,sleep=clock.sleep)
    runner.epoch=100.;runner.deadline=110.;runner.info=MethodInfo('fixture',pose_access='none')
    runner.capabilities={};runner.imu=None
    runner._sensor_writer=Writer(tmp_path);runner._eval_writer=Writer(tmp_path)
    source=np.arange(3*4*4,dtype=np.uint8).reshape(3,4,4)
    if kind=='float':source=source.astype(np.float32)*20.-10.
    if kind=='invalid':source=source[:,:,:2]
    original=source.copy();result=dict(rgb=source,depth=np.ones((3,4),np.float32),distractor_mask=np.zeros((3,4),bool))
    if kind=='invalid':
        with pytest.raises(ValueError,match='HxWx3 or HxWx4'):
            runner._capture_required_async(result,sim.start_pose(),0,0.,0.,100.,100.,'periodic_rgb',None,None)
        assert not runner._sensor_writer.jobs
        return
    runner._capture_required_async(result,sim.start_pose(),0,0.,0.,100.,100.,'periodic_rgb',None,None)
    asset=next(iter(runner._sensor_writer.jobs[0][2].values()))['array']
    observation=runner._required_pending[0]['observation']
    source[:]=0
    expected=tmp_path/'old-save.png';save_rgb_png(expected,original)
    decoded=np.asarray(Image.open(expected))
    assert asset.dtype==np.uint8 and asset.shape==(3,4,3)
    assert np.array_equal(asset,decoded) and np.array_equal(observation.rgb,decoded)
    assert not np.shares_memory(observation.rgb,source)
    assert observation.rgb.flags.writeable is False
