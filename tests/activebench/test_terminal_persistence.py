"""CPU-only ownership and durable method-stage boundaries; no native execution."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from activebench.terminal_persistence import TAG, persist, required, stage_command, verify_reaped

CLEANUP = dict(reaped=True, threads_stopped=True, remaining_owned_pids=[])


def write(path, value):
    path.write_text(json.dumps(value))


def proof_fixture(tmp_path):
    command = ['method', '--agent-python', sys.executable]
    proof = dict(schema='activebench_persistence_owner_v1', pid=123, pgid=123,
                 start_time_ticks='50', tag_key=TAG, tag='unique', command=command)
    proof_path = tmp_path/'persistence-owner.json'
    process_path = tmp_path/'acquisition-process.json'
    write(proof_path, proof)
    wrapped = [sys.executable,'-m','activebench.terminal_persistence','launch',
               '--proof',str(proof_path),'--tag','unique','--',*command]
    write(process_path,dict(pid=123,pgid=123,returncode=0,remaining_owned_pids=[],command=wrapped))
    proc = tmp_path/'proc';proc.mkdir()
    add_process(proc, 999, 999, '100', b'')
    return command, proof_path, process_path, proc


def add_process(root, pid, group, start, environment, state='S'):
    path=root/str(pid);path.mkdir()
    fields=[state,'1',str(group)]+['0']*16+[str(start)]
    (path/'stat').write_text(f'{pid} (fixture) '+' '.join(fields))
    (path/'environ').write_bytes(environment)


def test_positive_scan_and_pid_reuse_do_not_mistake_unrelated_process(tmp_path):
    command, proof, process, proc=proof_fixture(tmp_path)
    add_process(proc,123,789,'51',b'OTHER=1\0')
    result=verify_reaped(proof,process,CLEANUP,command,proc_root=proc)
    assert result['remaining_owners']=={} and result['reused_original_pids']==[123]
    assert result['observed_processes']==2


@pytest.mark.parametrize('start,group,pid,allowed', [
    ('49',789,444,True), ('50',789,444,False), ('51',789,444,False),
    ('49',123,444,False), ('49',789,123,False)])
def test_protected_same_uid_exclusion_requires_strictly_preexisting_unrelated_identity(
        tmp_path,monkeypatch,start,group,pid,allowed):
    command,proof,process,proc=proof_fixture(tmp_path)
    add_process(proc,pid,group,start,b'')
    original=Path.read_bytes
    def protected(path):
        if path==proc/str(pid)/'environ':
            raise PermissionError('protected process environment')
        return original(path)
    monkeypatch.setattr(Path,'read_bytes',protected)
    if allowed:
        result=verify_reaped(proof,process,CLEANUP,command,proc_root=proc)
        assert result['excluded_preexisting_unreadable']==[dict(pid=pid,start_time_ticks=start,
            reason='unreadable_environment_preexisting_unrelated_kernel_identity')]
        assert result['remaining_owners']=={}
    else:
        with pytest.raises(RuntimeError,match='cannot inspect same-user'):
            verify_reaped(proof,process,CLEANUP,command,proc_root=proc)


def protected_reread(monkeypatch, proc, pid, *, state='Z', start='60', group=789,
                     initial_denied=False, reread_denied=False, disappeared=False):
    """Reproduce a kernel identity change between stat and denied environ."""
    read_text, read_bytes = Path.read_text, Path.read_bytes
    stat_reads = []
    def text(path, *args, **kwargs):
        if path == proc/str(pid)/'stat':
            stat_reads.append(path)
            if len(stat_reads) == 1:
                if initial_denied:
                    raise PermissionError('first stat denied')
            else:
                if disappeared:
                    raise FileNotFoundError('process exited')
                if reread_denied:
                    raise PermissionError('protected stat denied')
                fields=[state,'1',str(group)]+['0']*16+[str(start)]
                return f'{pid} (fixture) '+' '.join(fields)
        return read_text(path, *args, **kwargs)
    def environment(path):
        if path == proc/str(pid)/'environ':
            raise PermissionError('protected process environment')
        return read_bytes(path)
    monkeypatch.setattr(Path, 'read_text', text)
    monkeypatch.setattr(Path, 'read_bytes', environment)
    return stat_reads


def test_same_identity_zombie_reread_preserves_explicit_exclusion_evidence(tmp_path, monkeypatch):
    command, proof, process, proc = proof_fixture(tmp_path)
    add_process(proc,444,789,'60',b'')
    reads = protected_reread(monkeypatch,proc,444)
    result = verify_reaped(proof,process,CLEANUP,command,proc_root=proc)
    assert len(reads) == 2 and result['remaining_owners'] == {}
    exclusion, = result['excluded_terminal_reread']
    assert exclusion == dict(pid=444,scan_uid=os.getuid(),process_uid=os.getuid(),
        inspection_stage='environment',initial_identity=dict(state='S',pgid=789,start_time_ticks='60'),
        reread_identity=dict(state='Z',pgid=789,start_time_ticks='60'),
        initial_error=dict(type='PermissionError',message='protected process environment'),
        reason='same_identity_observed_zombie_after_environment_denial')
    assert result['excluded_preexisting_unreadable'] == []


@pytest.mark.parametrize('state,start,group', [
    ('Z','61',789), ('Z','49',789), ('Z','60',790), ('S','60',789)])
def test_protected_reread_rejects_changed_start_group_or_live_identity(
        tmp_path,monkeypatch,state,start,group):
    command,proof,process,proc = proof_fixture(tmp_path)
    add_process(proc,444,789,'60',b'')
    protected_reread(monkeypatch,proc,444,state=state,start=start,group=group)
    with pytest.raises(RuntimeError,match='cannot inspect same-user') as caught:
        verify_reaped(proof,process,CLEANUP,command,proc_root=proc)
    evidence = caught.value.ownership_scan_failure
    assert evidence['pid'] == 444 and evidence['process_uid'] == os.getuid()
    assert evidence['initial_identity'] == dict(state='S',pgid=789,start_time_ticks='60')
    assert evidence['reread_identity'] == dict(state=state,pgid=group,start_time_ticks=start)


@pytest.mark.parametrize('reread_denied', [False, True])
def test_initial_stat_denial_has_no_identity_proof_for_newer_process(
        tmp_path,monkeypatch,reread_denied):
    command,proof,process,proc = proof_fixture(tmp_path)
    add_process(proc,444,789,'60',b'')
    protected_reread(monkeypatch,proc,444,initial_denied=True,reread_denied=reread_denied)
    with pytest.raises(RuntimeError,match='cannot inspect same-user') as caught:
        verify_reaped(proof,process,CLEANUP,command,proc_root=proc)
    evidence = caught.value.ownership_scan_failure
    assert evidence['initial_identity'] is None
    assert evidence['inspection_stage'] == 'initial_stat'
    assert evidence['initial_error']['message'] == 'first stat denied'
    if reread_denied:
        assert evidence['reread_identity'] is None
        assert evidence['reread_error']['message'] == 'protected stat denied'
    else:
        assert evidence['reread_identity']['state'] == 'Z'


def test_protected_reread_disappearance_keeps_existing_exit_semantics(tmp_path,monkeypatch):
    command,proof,process,proc = proof_fixture(tmp_path)
    add_process(proc,444,789,'60',b'')
    protected_reread(monkeypatch,proc,444,disappeared=True)
    result = verify_reaped(proof,process,CLEANUP,command,proc_root=proc)
    assert result['remaining_owners'] == {} and result['excluded_terminal_reread'] == []


@pytest.mark.parametrize('stage', ['before','after'])
def test_persist_saves_structured_ownership_failure_at_both_scans(tmp_path,monkeypatch,stage):
    cell = cell_fixture(tmp_path)
    command,proof,process,proc = proof_fixture(tmp_path)
    add_process(proc,444,789,'60',b'')
    protected_reread(monkeypatch,proc,444,state='S')
    scans = []
    def verify(*args):
        scans.append(args)
        if stage == 'after' and len(scans) == 1:
            return dict(remaining_owners={},observed_processes=1)
        return verify_reaped(proof,process,CLEANUP,command,proc_root=proc)
    result = persist(cell,tmp_path,{'cleanup':CLEANUP},run=success_run,verify=verify)
    saved = json.loads((tmp_path/'terminal-persistence.json').read_text())
    assert saved == result and saved['complete'] is False
    assert saved['error_type'] == 'RuntimeError'
    failure = saved['ownership_scan_failure']
    assert failure['scan_stage'] == stage and failure['pid'] == 444
    assert failure['initial_identity'] == failure['reread_identity']
    assert failure['initial_error']['type'] == 'PermissionError'
    assert len(scans) == (1 if stage == 'before' else 2)


@pytest.mark.parametrize('kind',['same_identity','escaped_tag','group'])
def test_live_owner_detection_including_escaped_group(tmp_path,kind):
    command, proof, process, proc=proof_fixture(tmp_path)
    add_process(proc,123 if kind=='same_identity' else 444,
                123 if kind=='group' else 789,'50',
                (TAG+'=unique\0').encode() if kind=='escaped_tag' else b'')
    with pytest.raises(RuntimeError,match='live acquisition owners'):
        verify_reaped(proof,process,CLEANUP,command,proc_root=proc)


def test_missing_contradictory_and_unobserved_proofs_rejected(tmp_path):
    command,proof,process,proc=proof_fixture(tmp_path)
    with pytest.raises(FileNotFoundError):
        verify_reaped(tmp_path/'missing',process,CLEANUP,command,proc_root=proc)
    value=json.loads(process.read_text());value['pid']=456;write(process,value)
    with pytest.raises(ValueError,match='bind'):
        verify_reaped(proof,process,CLEANUP,command,proc_root=proc)
    value['pid']=123;write(process,value)
    empty=tmp_path/'emptyproc';empty.mkdir()
    with pytest.raises(ValueError,match='unobserved'):
        verify_reaped(proof,process,CLEANUP,command,proc_root=empty)
    with pytest.raises(ValueError,match='cleanup'):
        verify_reaped(proof,process,{},command,proc_root=proc)


def test_signal_termination_is_reaped_but_not_normal(tmp_path):
    command, proof, process, proc = proof_fixture(tmp_path)
    record = json.loads(process.read_text())
    record['returncode'] = -9
    write(process, record)
    result = verify_reaped(proof, process, CLEANUP, command, proc_root=proc)
    assert result['remaining_owners'] == {}
    assert result['normal_reap'] is False


def test_real_exec_preserves_pid_and_records_inherited_tag(tmp_path):
    output=tmp_path/'tag.txt'
    command=[sys.executable,'-c','import os,sys;open(sys.argv[1],"w").write(str(os.getpid())+" "+os.environ["'+TAG+'"])',str(output)]
    wrapped=stage_command(command,tmp_path)
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[2]/'src'),PYTHONDONTWRITEBYTECODE='1')
    process=subprocess.Popen(wrapped,env=env,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    stdout,stderr=process.communicate(timeout=10)
    assert process.returncode==0,(stdout,stderr)
    proof=json.loads((tmp_path/'persistence-owner.json').read_text())
    pid,tag=output.read_text().split()
    assert int(pid)==process.pid==proof['pid'] and tag==proof['tag']
    write(tmp_path/'acquisition-process.json',dict(pid=process.pid,pgid=process.pid,
        returncode=0,remaining_owned_pids=[],command=wrapped))
    assert verify_reaped(tmp_path/'persistence-owner.json',tmp_path/'acquisition-process.json',
                         CLEANUP,command)['remaining_owners']=={}


def test_real_tag_scan_finds_live_owner_that_escaped_acquisition_group(tmp_path):
    from activebench.processes import group_members
    command = [sys.executable, '-c', 'pass']
    wrapped = stage_command(command, tmp_path)
    environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / 'src'),
                       PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
    launcher = subprocess.Popen(wrapped, env=environment, start_new_session=True,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _, stderr = launcher.communicate(timeout=10)
    assert launcher.returncode == 0, stderr
    proof = tmp_path / 'persistence-owner.json'
    observed = json.loads(proof.read_text())
    process = tmp_path / 'acquisition-process.json'
    remaining = group_members(launcher.pid)
    assert remaining == []
    write(process, dict(pid=launcher.pid, pgid=launcher.pid, returncode=launcher.returncode,
                        remaining_owned_pids=remaining, command=wrapped))
    child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)'],
        env=dict(os.environ,**{TAG:observed['tag']}),start_new_session=True,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        with pytest.raises(RuntimeError,match=str(child.pid)):
            verify_reaped(proof,process,CLEANUP,command)
    finally:
        child.terminate();child.wait(timeout=5)


def cell_fixture(tmp_path):
    launcher=Path(__file__).resolve().parents[2]/'scripts/run_benchmark.py'
    cell=dict(command=[sys.executable,str(launcher),'--agent-python',sys.executable],identity_data=dict(method=dict(
        agent='raum',python=sys.executable,options=dict(persistence_policy='end_of_run',native_python_exe=sys.executable))))
    (tmp_path/'episode').mkdir()
    return cell


def success_run(command, *, stdout, timeout, receipt, env):
    root=Path(receipt).parent
    assert env[TAG].startswith('checkpoint-')
    assert env['CUDA_VISIBLE_DEVICES']==''
    write(root/'episode-checkpoint.json',dict(schema='raum_publication_checkpoint_v1',
        complete=True,receipt_durable=True,remaining_owners={},output=str(root/'episode'),
        native_publication_authentication={'verified':True}))
    write(Path(receipt),dict(returncode=0,remaining_owned_pids=[]))
    return subprocess.CompletedProcess(command,0)


def test_checkpoint_success_with_bound_interpreter_and_two_scans(tmp_path):
    cell=cell_fixture(tmp_path);scans=[]
    def verify(*args):
        scans.append(args);return {'remaining_owners':{},'observed_processes':1}
    result=persist(cell,tmp_path,{'cleanup':CLEANUP},run=success_run,verify=verify)
    assert result['complete'] and len(scans)==2
    assert (tmp_path/'terminal-persistence.json').exists()
    assert result['command'][0]==cell['identity_data']['method']['python']


@pytest.mark.parametrize('forced_stage', ['acquisition', 'checkpoint'])
def test_forced_cleanup_retains_checkpoint_without_qualifying_success(tmp_path, forced_stage):
    cell=cell_fixture(tmp_path)
    def run(command, **kwargs):
        completed=success_run(command, **kwargs)
        if forced_stage=='checkpoint':
            path=Path(kwargs['receipt']);record=json.loads(path.read_text())
            record['terminated_owned_pids']=[456];write(path,record)
        return completed
    result=persist(cell,tmp_path,{'cleanup':CLEANUP},run=run,
        verify=lambda *args:dict(remaining_owners={},observed_processes=1,
            normal_reap=forced_stage!='acquisition',terminated_owned_pids=[123] if forced_stage=='acquisition' else []))
    assert not result['complete'] and result['normal_reap'] is False
    assert 'forced owned-process cleanup' in result['error']
    assert Path(result['checkpoint_receipt']).is_file()


def test_reap_scan_records_forced_cleanup_without_hiding_diagnostic_evidence(tmp_path):
    command,proof,process,proc=proof_fixture(tmp_path)
    record=json.loads(process.read_text());record['terminated_owned_pids']=[456];write(process,record)
    result=verify_reaped(proof,process,CLEANUP,command,proc_root=proc)
    assert result['remaining_owners']=={} and result['normal_reap'] is False
    assert result['terminated_owned_pids']==[456]


@pytest.mark.parametrize('kind',['timeout','callback_failure','nonzero','bad_receipt'])
def test_checkpoint_failure_preserves_original_failure(tmp_path,kind):
    cell=cell_fixture(tmp_path)
    def run(command,**kwargs):
        if kind=='timeout':raise subprocess.TimeoutExpired(command,1)
        if kind=='callback_failure':raise RuntimeError('checkpoint callback failed')
        result=success_run(command,**kwargs)
        if kind=='nonzero':result.returncode=1
        if kind=='bad_receipt':write(tmp_path/'episode-checkpoint.json',{'complete':False})
        return result
    original={'type':'OriginalMethodFailure'}
    result=persist(cell,tmp_path,{'cleanup':CLEANUP,'failure':original},run=run,
                   verify=lambda *args:{'remaining_owners':{},'observed_processes':1})
    assert not result['complete'] and result['acquisition_failure']==original
    assert result.get('error_type')


def test_default_and_unrelated_methods_do_not_request_new_stage():
    assert not required({})
    assert not required({'identity_data':{'method':{'agent':'raum','options':{}}}})
    assert not required({'identity_data':{'method':{'agent':'random','options':{'persistence_policy':'end_of_run'}}}})


def test_interpreter_mismatch_rejected_before_callback(tmp_path):
    cell=cell_fixture(tmp_path);cell['identity_data']['method']['python']='/unrelated/python'
    result=persist(cell,tmp_path,{'cleanup':CLEANUP},
        run=lambda *args,**kwargs:pytest.fail('must not launch'),
        verify=lambda *args:{'remaining_owners':{},'observed_processes':1})
    assert not result['complete'] and 'interpreter differs' in result['error']


@pytest.mark.parametrize('original_failure',[None,{'type':'OriginalMethodFailure'}])
def test_campaign_checkpoint_failure_blocks_next_cell_offline_and_preserves_failure(tmp_path,monkeypatch,original_failure):
    from activebench import realtime_campaign as campaign, terminal_persistence, processes
    config={'episode':{'clock_mode':'realtime_wall_v1','max_sim_time':300}}
    methods={'raum':{'agent':'raum','python':sys.executable,'options':{
        'persistence_policy':'end_of_run','native_python_exe':sys.executable}},
        'random':{'agent':'random','environment':None,'options':{}}}
    plan=campaign.plan_campaign([('room__d0__s0',Path('/frozen/config'),config)],methods,tmp_path,
        habitat_python=sys.executable,ros_python=sys.executable,sources={'test':'frozen'})
    launched=[]
    def stage(command,*,stdout,timeout,receipt,**kwargs):
        launched.append(command)
        assert 'activebench.terminal_persistence' in command
        original=command[command.index('--')+1:]
        episode=Path(original[original.index('--out')+1]);episode.mkdir()
        write(episode/'manifest.json',dict(failure=original_failure,clock={'mode':'realtime_wall_v1'},
              runtime={'cleanup':CLEANUP}))
        write(Path(receipt),dict(pid=123,pgid=123,returncode=0,remaining_owned_pids=[],command=command))
        return subprocess.CompletedProcess(command,0)
    monkeypatch.setattr(processes,'run_stage',stage)
    monkeypatch.setattr(terminal_persistence,'persist',lambda *a,**k:{'complete':False,'error':'fsync failed'})
    statuses=campaign.execute_campaign(plan, tmp_path, source_check=lambda: {'test': 'frozen'},
            gpu_check=lambda: [], machine_check=lambda: {'busy_reason': None})
    assert len(launched)==1 and statuses[0]['acquisition']=='failed'
    assert statuses[0]['failure']==(original_failure or 'terminal_persistence_failed')
    assert statuses[0]['qualification_failure']=='terminal_persistence_failed'
    assert statuses[1]['acquisition']=='blocked_not_started'
    assert statuses[1]['block_reason']=='previous_terminal_persistence_failed'
    plan['offline_recipe']['backend']='gsplat'
    with pytest.raises(RuntimeError,match='terminal persistence'):
        campaign.execute_offline(plan,tmp_path,stages=object())


def test_actual_cpu_exec_and_method_owned_checkpoint_empty_fixture(tmp_path,monkeypatch):
    """Real OS stages/fsync on a CPU fixture, explicitly NOT native qualification."""
    # The method is optional in a standalone benchmark checkout.
    checkpoint = pytest.importorskip('raum.perception.checkpoint')
    from activebench import processes
    # GPU telemetry is outside this CPU ownership test; no NVIDIA command runs.
    monkeypatch.setattr(processes,'gpu_usage',lambda:None)
    root = Path(__file__).resolve().parents[2]
    if not (root / 'src/raum').is_dir():
        # Two sibling checkouts can both be importable in pytest. The isolated
        # checkpoint worker must see the real method under its frozen source root.
        import shutil
        source = tmp_path / 'campaign-source'
        (source / 'scripts').mkdir(parents=True)
        shutil.copy2(root / 'scripts/run_benchmark.py', source / 'scripts')
        ignore = shutil.ignore_patterns('__pycache__', '*.egg-info')
        shutil.copytree(root / 'src', source / 'src', ignore=ignore)
        method = Path(checkpoint.__file__).resolve().parents[1]
        shutil.copytree(method, source / 'src/raum', ignore=ignore)
        root = source
    command=[sys.executable,str(root/'scripts/run_benchmark.py'),'--help',
             '--agent-python',sys.executable]
    cell=dict(command=command,identity_data=dict(method=dict(agent='raum',
        python=sys.executable,options=dict(persistence_policy='end_of_run',native_python_exe=sys.executable))))
    episode=tmp_path/'episode';episode.mkdir()
    (episode/'cpu-fixture.txt').write_text('Completed CPU fixture; no native publication.\n')
    environment=dict(os.environ,PYTHONPATH=str(root/'src'),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
    wrapped=stage_command(command,tmp_path)
    with (tmp_path/'launcher.log').open('x') as log:
        completed=processes.run_stage(wrapped,stdout=log,timeout=15,
            receipt=tmp_path/'acquisition-process.json',env=environment)
    assert completed.returncode==0
    result=persist(cell,tmp_path,{'cleanup':CLEANUP},timeout_s=30)
    assert result['complete'],result
    assert result['ownership_before']['remaining_owners']=={}
    assert result['ownership_after']['remaining_owners']=={}
    authentication=result['native_publication_authentication']
    assert authentication['authentication']=='no_committed_native_publications'
    native=json.loads((tmp_path/'episode-checkpoint.json').read_text())
    assert native['complete'] and native['receipt_durable']
    assert native['files']==1 and native['bytes']>0
    stage=json.loads((tmp_path/'checkpoint-process.json').read_text())
    assert stage['returncode']==0 and stage['remaining_owned_pids']==[]


def test_campaign_interrupt_retains_failed_persistence_and_reraises_original(tmp_path,monkeypatch):
    from activebench import realtime_campaign as campaign, terminal_persistence, processes
    config={'episode':{'clock_mode':'realtime_wall_v1','max_sim_time':300}}
    methods={'raum':{'agent':'raum','python':sys.executable,'options':{
        'persistence_policy':'end_of_run','native_python_exe':sys.executable}},
        'random':{'agent':'random','environment':None,'options':{}}}
    plan=campaign.plan_campaign([('room__d0__s0',Path('/frozen/config'),config)],methods,tmp_path,
        habitat_python=sys.executable,ros_python=sys.executable,sources={'test':'frozen'})
    interruption=KeyboardInterrupt('original interrupt');launched=[];attempted=[]
    def stage(command,**kwargs):
        launched.append(command)
        raise interruption
    actual_persist=terminal_persistence.persist
    def checkpoint(cell,folder,status):
        attempted.append(dict(status))
        return actual_persist(cell,folder,status)
    monkeypatch.setattr(processes,'run_stage',stage)
    monkeypatch.setattr(terminal_persistence,'persist',checkpoint)
    with pytest.raises(KeyboardInterrupt) as caught:
        campaign.execute_campaign(plan, tmp_path, source_check=lambda: {'test': 'frozen'},
            gpu_check=lambda: [], machine_check=lambda: {'busy_reason': None})
    assert caught.value is interruption and len(launched)==1 and len(attempted)==1
    assert attempted[0].get('cleanup') is None
    folder=tmp_path/'cells'/plan['cells'][0]['key']
    status=json.loads((folder/'status.json').read_text())
    receipt=json.loads((folder/'terminal-persistence.json').read_text())
    assert status['acquisition']=='interrupted' and status['qualification']=='failed'
    assert status['comparable'] is False and not receipt['complete']
    assert receipt['error_type']=='FileNotFoundError'
    next_status=json.loads((tmp_path/'cells'/plan['cells'][1]['key']/'status.json').read_text())
    assert next_status['acquisition']=='planned'


def test_campaign_preserves_pre_epoch_runtime_failure_without_checkpoint_attempt(tmp_path,monkeypatch):
    from activebench import realtime_campaign as campaign, terminal_persistence, processes
    config={'episode':{'clock_mode':'realtime_wall_v1','max_sim_time':120}}
    methods={'raum':{'agent':'raum','python':sys.executable,'options':{
        'persistence_policy':'end_of_run','native_python_exe':sys.executable}}}
    plan=campaign.plan_campaign([('room__d0__s0',Path('/frozen/config'),config)],methods,tmp_path,
        habitat_python=sys.executable,ros_python=sys.executable,sources={'test':'frozen'})
    original=dict(schema='realtime_wall_v1',stage='sensor_setup',
        error=dict(type='RuntimeError',message='CameraInfo failed'),epoch_monotonic_s=None,
        cleanup=CLEANUP,cleanup_errors=[])
    def stage(command,**kwargs):
        args=command[command.index('--')+1:]
        episode=Path(args[args.index('--out')+1]);episode.mkdir()
        write(episode/'runtime-failure.json',original)
        return subprocess.CompletedProcess(command,1)
    monkeypatch.setattr(processes,'run_stage',stage)
    monkeypatch.setattr(terminal_persistence,'persist',lambda *a,**k:pytest.fail('startup must not invoke checkpoint'))
    status=campaign.execute_campaign(plan, tmp_path, source_check=lambda: {'test': 'frozen'},
            gpu_check=lambda: [], machine_check=lambda: {'busy_reason': None})[0]
    assert status['failure']==original['error'] and status['runtime_failure']==original
    assert len(status['runtime_failure_sha256'])==64 and status['cleanup']==CLEANUP
    assert status['acquisition']=='failed' and status['comparable'] is False
    assert status['terminal_persistence']['complete'] is False
    assert status['terminal_persistence']['attempted'] is False
    folder=tmp_path/'cells'/plan['cells'][0]['key']
    assert json.loads((folder/'terminal-persistence.json').read_text())['acquisition_failure']==original['error']
