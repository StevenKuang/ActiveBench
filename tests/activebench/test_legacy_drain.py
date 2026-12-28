"""Real isolated CPU workers; no simulator/native/GPU execution."""
import json
from pathlib import Path
import sys
import time
import pytest
from activebench.api import Observation
from activebench.realtime_rpc import RealtimeProcessProxy

FACTORY='''
import time
from pathlib import Path
from activebench.api import MethodInfo,AgentAction
class Agent:
 def __init__(self,options):self.options=options
 def info(self):return MethodInfo('drain-fixture',needs_rgb=False,needs_intrinsics=False,pose_access='none',emits_decision_diagnostics=True)
 def reset(self,**kwargs):pass
 def act(self,observation):
  Path(self.options['log']).write_text('act')
  time.sleep(self.options['delay'])
  return AgentAction.hover(.1)
 def decision_diagnostics(self):
  Path(self.options['log']).write_text('diagnostics')
  return {}
def build(options):return Agent(options)
'''

@pytest.mark.parametrize('transport,late,drain',[('pipe',False,.5),('pipe',True,.5),('pipe',True,0.),('ros2_v1',True,.5)])
def test_actual_worker_late_boundary_and_historical_default(tmp_path,transport,late,drain):
    if transport=='ros2_v1':pytest.importorskip('rclpy')
    factory=tmp_path/'factory.py';factory.write_text(FACTORY)
    log=tmp_path/'callback'
    proxy=RealtimeProcessProxy(str(factory)+':build',dict(log=str(log),delay=.16 if late else 0.),sys.executable,
        output_dir=tmp_path/'worker',state_root=tmp_path/'state',transport=transport,
        ros_python=sys.executable if transport=='ros2_v1' else None,
        legacy_drain_timeout_s=drain,legacy_cleanup_grace_s=.5)
    try:
        proxy.initialize(seed=0,timeout_s=10.)
        now=time.monotonic()
        request=dict(request_id='one',anchor_id='anchor',submitted_monotonic_s=now,
            deadline_monotonic_s=now+.10,reference_time_s=0.,motion_generation=0,state_ref=None)
        proxy.submit_act(Observation(rgb=None,pose=None,intrinsics=None,time=0.),request)
        events=[];end=time.monotonic()+5
        while time.monotonic()<end:
            events.extend(proxy.poll_events())
            if any(e['type'] in ('closed','action','error') for e in events):break
            time.sleep(.005)
        assert not any(e['type']=='error' for e in events),events
        if late and drain:
            event=next(e for e in events if e['type']=='closed')
            assert event['reason']=='postdeadline_act_drained' and event['online_credit'] is False
            assert event['native_export_attempted'] is False and log.read_text()=='act'
            assert not any(e['type'] in ('action','native_snapshot') for e in events)
        else:
            assert any(e['type']=='action' for e in events) and log.read_text()=='diagnostics'
    finally:cleanup=proxy.close(grace_s=1.)
    assert cleanup['returncode']==0 and cleanup['signalled']==[] and cleanup['threads_stopped']


def test_single_absolute_host_control_and_streaming_ignores_optin(monkeypatch):
    proxy=object.__new__(RealtimeProcessProxy)
    proxy._legacy_drain_timeout_s=120.;proxy._legacy_cleanup_grace_s=5.
    proxy._legacy_drain_deadline=proxy._legacy_teardown_deadline=None
    proxy._capabilities={'execution':'legacy_blocking'}
    import activebench.realtime_rpc as rpc
    monkeypatch.setattr(rpc.time,'monotonic',lambda:10.)
    first=proxy._legacy_cleanup_control()
    monkeypatch.setattr(rpc.time,'monotonic',lambda:50.)
    assert proxy._legacy_cleanup_control()==first
    assert first['legacy_drain_deadline_monotonic_s']==130.
    assert first['cleanup_deadline_monotonic_s']==135.
    proxy._capabilities={'execution':'streaming'}
    assert proxy._legacy_cleanup_control() is None
    proxy._capabilities={'execution':'legacy_blocking'}
    proxy._legacy_drain_deadline=proxy._legacy_teardown_deadline=None
    proxy._pending_request={'deadline_monotonic_s':20.}
    delayed=proxy._legacy_cleanup_control()
    assert delayed['legacy_drain_deadline_monotonic_s']==140.
    assert delayed['cleanup_deadline_monotonic_s']==145.


@pytest.mark.parametrize('delay,drain,normal',[(.2,.5,True),(.8,.05,False),(.16,.05,False)])
def test_cancel_and_close_preserve_absolute_bound_and_timeout_failure(tmp_path,delay,drain,normal):
    factory=tmp_path/'factory.py';factory.write_text(FACTORY)
    proxy=RealtimeProcessProxy(str(factory)+':build',dict(log=str(tmp_path/'log'),delay=delay),sys.executable,
        output_dir=tmp_path/'worker',legacy_drain_timeout_s=drain,legacy_cleanup_grace_s=.05)
    proxy.initialize(seed=0,timeout_s=5.)
    now=time.monotonic()
    request=dict(request_id='one',anchor_id='anchor',submitted_monotonic_s=now,
        deadline_monotonic_s=now+.05,reference_time_s=0.,motion_generation=0,state_ref=None)
    proxy.submit_act(Observation(rgb=None,pose=None,intrinsics=None,time=0.),request)
    time.sleep(.08)
    proxy.cancel('episode_deadline');original=proxy._legacy_drain_deadline
    proxy.cancel('again')
    cleanup=proxy.close(grace_s=.01,term_s=.1,kill_s=.1)
    assert proxy._legacy_drain_deadline==original
    assert cleanup['reaped'] and cleanup['remaining_owned_pids']==[]
    if normal:
        assert cleanup['returncode']==0 and cleanup['signalled']==[]
        assert cleanup['worker_closed_receipt']['online_credit'] is False
    else:
        assert cleanup['returncode']!=0 and cleanup['signalled']


@pytest.mark.parametrize('mode',['expired','query'])
def test_expired_queued_request_never_runs_and_query_cancel_remains_immediate(tmp_path,mode):
    text=FACTORY
    if mode=='query':
        text=text.replace("pose_access='none',emits_decision_diagnostics=True", "pose_access='none',emits_decision_diagnostics=True,required_services=('fixture',)")
        text=text.replace(' def act(self,observation):',' def set_scene_query(self,callback):self.query=callback\n def act(self,observation):')
        text=text.replace("  time.sleep(self.options['delay'])", "  self.query({'service':'fixture'})")
    factory=tmp_path/'factory.py';factory.write_text(text)
    log=tmp_path/'log'
    proxy=RealtimeProcessProxy(str(factory)+':build',dict(log=str(log),delay=0.),sys.executable,
        output_dir=tmp_path/'worker',legacy_drain_timeout_s=.5,legacy_cleanup_grace_s=.5,
        native_deadline_policy='completed_operation_v1')
    try:
        proxy.initialize(seed=0,timeout_s=5.)
        now=time.monotonic()
        request=dict(request_id='one',anchor_id='anchor',submitted_monotonic_s=now-1.,
            deadline_monotonic_s=now-.1 if mode=='expired' else now+5.,reference_time_s=0.,motion_generation=0,state_ref=None)
        proxy.submit_act(Observation(rgb=None,pose=None,intrinsics=None,time=0.),request)
        events=[];end=time.monotonic()+3
        while time.monotonic()<end:
            events.extend(proxy.poll_events())
            if any(e['type']==('closed' if mode=='expired' else 'query') for e in events):break
            time.sleep(.005)
        if mode=='expired':
            assert not log.exists()
            assert next(e for e in events if e['type']=='closed')['reason']=='expired_queued_request'
        else:
            assert any(e['type']=='query' for e in events),events
            proxy.cancel('query_cancel')
    finally:cleanup=proxy.close(grace_s=.01)
    assert cleanup['returncode']==0 and cleanup['signalled']==[]
    if mode=='query':assert cleanup['worker_closed_receipt']['interrupted_operation']=='scene_query'


COMPONENT_FACTORY = '''
import json
import subprocess
import sys
import time
from pathlib import Path
from activebench.api import AgentAction, MethodInfo
from activebench.adapters.component_blackbox import AcquisitionDeadlineExceeded, run_native_trainer
class DerivedDeadline(AcquisitionDeadlineExceeded): pass
class Agent:
 def __init__(self,options): self.options=options; self.steps=0; self.model_step=0
 def info(self):
  return MethodInfo('component-lifecycle-cpu',needs_rgb=False,needs_intrinsics=False,
   pose_access='none',native_reconstruction='gaussians')
 def reset(self,**kwargs): pass
 def realtime_capabilities(self):
  result=dict(execution='legacy_blocking',legacy_runtime_hooks='deadline_close_v1')
  if self.options.get('optin',True): result['legacy_deadline_censoring']='component_acquisition_deadline_v1'
  return result
 def set_acquisition_deadline(self,deadline): self.deadline=deadline
 def close(self,timeout_s=5.): return dict(clean=True)
 def act(self,observation):
  self.steps+=1
  if self.steps==1:
   self.model_step=1
   return AgentAction.hover(.1)
  mode=self.options['mode']
  if mode=='early': raise AcquisitionDeadlineExceeded('early typed exception stays fatal')
  if mode=='trainer_timeout':
   folder=Path(self.options['folder'])
   run_native_trainer([sys.executable,'-c','import time; time.sleep(5.)'],folder,
    folder/'trainer.log',self.deadline,folder/'trainer_operation.json')
  while time.monotonic()<self.deadline+.02: time.sleep(.002)
  if mode=='generic': raise RuntimeError('true native failure after deadline')
  if mode=='other_timeout': raise TimeoutError('unrelated native timeout')
  if mode=='derived': raise DerivedDeadline('subclasses are not the exact public signal')
  if mode=='native_exit': raise subprocess.CalledProcessError(7,['native-trainer'])
  self.model_step=2  # Public trainer returned a changed model before its post-call deadline check.
  raise AcquisitionDeadlineExceeded('public trainer returned after acquisition deadline')
 def export_reconstruction(self,directory):
  Path(self.options['folder'],'exported_model_step.json').write_text(json.dumps(self.model_step))
  from activebench.native import save_gaussians
  return save_gaussians(directory,centers=[[0.,0.,1.]],scales=[[.1,.1,.1]],
   rotations=[[1.,0.,0.,0.]],opacities=[.9],colors=[[.3,.5,.7]])
def build(options): return Agent(options)
'''


def component_events(proxy):
    events=[]; end=time.monotonic()+5.
    while time.monotonic()<end:
        events.extend(proxy.poll_events())
        if any(e['type'] in ('action','closed','error') for e in events): return events
        time.sleep(.005)
    pytest.fail('isolated component worker did not produce a bounded terminal event')


@pytest.mark.parametrize('mode,optin,drain,censored',[
    ('late_typed',True,1.5,True), ('trainer_timeout',True,1.5,True),
    ('early',True,1.5,False), ('generic',True,1.5,False),
    ('other_timeout',True,1.5,False), ('derived',True,1.5,False),
    ('native_exit',True,1.5,False), ('late_typed',False,1.5,False),
    ('late_typed',True,0.,False),
])
def test_optin_exact_component_deadline_closes_but_native_errors_stay_fatal(tmp_path,mode,optin,drain,censored):
    factory=tmp_path/'component_factory.py'; factory.write_text(COMPONENT_FACTORY)
    proxy=RealtimeProcessProxy(str(factory)+':build',dict(folder=str(tmp_path),mode=mode,optin=optin),
        sys.executable,output_dir=tmp_path/'worker',state_root=tmp_path/'state',transport='pipe',
        legacy_drain_timeout_s=drain,legacy_cleanup_grace_s=.5,native_deadline_policy='final_gaussian_v1')
    try:
        ready=proxy.initialize(seed=0,timeout_s=10.)
        now=time.monotonic(); deadline=now+.35
        def request(name):
            return dict(request_id=name,anchor_id='anchor',submitted_monotonic_s=time.monotonic(),
                        deadline_monotonic_s=deadline,reference_time_s=0.,motion_generation=0,state_ref=None)
        first=request('completed')
        proxy.submit_act(Observation(rgb=None,pose=None,intrinsics=None,time=0.),first)
        assert any(e['type']=='action' for e in component_events(proxy))
        second=request('censored-or-error')
        proxy.submit_act(Observation(rgb=None,pose=None,intrinsics=None,time=0.),second)
        events=component_events(proxy)
        if censored:
            assert not any(e['type'] in ('action','error','native_snapshot') for e in events)
            closed=next(e for e in events if e['type']=='closed')
            assert closed['reason']=='postdeadline_act_drained' and closed['online_credit'] is False
            assert closed['operation_outcome']=='budget_censored'
            assert closed['interrupted_request_id']==second['request_id']
            assert closed['original_deadline_monotonic_s']==deadline
            assert closed['act_returned_monotonic_s'] is None
            assert closed['act_interrupted_monotonic_s']>=deadline
            final=closed['native_final']
            assert final['status']=='exported' and final['online_credit'] is False
            assert final['acquisition_credit'] is False and final['additional_training'] is False
            assert final['last_completed_operation']['request']==first
            assert final['interrupted_operation']['request']==second
            assert final['model_computation_completed_before_deadline'] is False
            assert final['interrupted_operation']['exception_type']=='AcquisitionDeadlineExceeded'
            exported=json.loads((tmp_path/'exported_model_step.json').read_text())
            assert exported==(1 if mode=='trainer_timeout' else 2)
            if mode=='trainer_timeout':
                trainer=json.loads((tmp_path/'trainer_operation.json').read_text())
                assert trainer['status']=='failed' and trainer['reason']=='acquisition_deadline'
                assert trainer['returncode']!=0 and trainer['ended_monotonic_s']>=deadline
        else:
            error=next(e for e in events if e['type']=='error')
            assert error['fatal'] is True
            assert not any(e['type']=='closed' and e.get('operation_outcome')=='budget_censored' for e in events)
            assert not (tmp_path/'exported_model_step.json').exists()
    finally:
        cleanup=proxy.close(grace_s=.3,term_s=.1,kill_s=.1)
    assert cleanup['reaped'] and cleanup['remaining_owned_pids']==[] and cleanup['threads_stopped']
    assert cleanup['returncode']==(0 if censored else 1)
