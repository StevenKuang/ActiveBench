"""Local API, allowlisted files and subprocess serialization without a renderer."""
import copy
from http.client import HTTPConnection, RemoteDisconnected
import io
import json
from pathlib import Path
import sys
import threading
import time

import pytest

from activebench.editor.document import new_project
from activebench.editor import server


@pytest.fixture
def project(tmp_path):
    return new_project([dict(habitat=dict(scene_path=str(tmp_path/'scene.glb')),
        campaign=dict(scene='room',difficulty='d0'),start_pose=[0.,1.,0.,0.,0.],
        episode=dict(clock_mode='realtime_wall_v1',max_sim_time=2.,collision='none'))])


@pytest.fixture
def workspace(tmp_path,project,monkeypatch):
    # These CPU contracts replace Popen below; do not accidentally replace the
    # nvidia-smi subprocess used by the real GPU admission check.
    monkeypatch.setattr(server,'gpu_compute_apps',lambda:[])
    ws=server.EditorWorkspace(tmp_path/'workspace',dict(project=project,scenes=project['scenes'],presets={}),sys.executable)
    yield ws
    ws.executor.shutdown(wait=True,cancel_futures=True)


@pytest.fixture
def http(workspace,monkeypatch):
    monkeypatch.setattr(server.EditorHandler,'log_message',lambda *args:None)
    service=server.make_server(workspace,0)
    thread=threading.Thread(target=service.serve_forever,daemon=True);thread.start()
    def request(method,path,body=None,headers=None):
        connection=HTTPConnection('127.0.0.1',service.server_address[1],timeout=5)
        try:
            connection.request(method,path,body=body,headers=headers or {})
            response=connection.getresponse();data=response.read()
            return response.status,dict(response.getheaders()),data
        finally: connection.close()
    yield request
    service.shutdown();service.server_close();thread.join(timeout=5)


def post(http,path,payload,**headers):
    return http('POST',path,json.dumps(payload),dict({'Content-Type':'application/json'},**headers))


def test_save_reload_and_immutable_export(http,project,workspace):
    project['scenes'][0]['start_pose'][0]=4.
    code,_,data=post(http,'/api/project',dict(project=project))
    assert code==200 and json.loads(data)['project']==project
    code,_,data=http('GET','/api/project')
    assert code==200 and json.loads(data)['project']==project
    code,_,data=post(http,'/api/export',dict(project=project,name='example'))
    assert code==200
    result=json.loads(data)
    assert Path(result['campaign']).is_file()
    assert len(result['manifest']['configs'])==4
    assert result['validation']['clearance_verified'] is False
    assert Path(result['root']).parent==workspace.root/'exports'
    assert post(http,'/api/export',dict(project=project,name='example'))[0]==400
    assert post(http,'/api/export',dict(project=project,name='../escape'))[0]==400


def test_invalid_save_preserves_last_draft(http,project):
    changed=copy.deepcopy(project);changed['scenes'][0]['constraints']['body_radius_m']=0.
    assert post(http,'/api/project',dict(project=changed))[0]==400
    assert json.loads(http('GET','/api/project')[2])['project']==project


@pytest.mark.parametrize('headers',[{'Host':'attacker.example'},{'Origin':'https://evil.example'}])
def test_local_host_and_same_origin_enforced(http,headers):
    assert http('GET','/api/project',headers=headers)[0]==400


def test_allowlist_head_and_byte_ranges(http,workspace,tmp_path):
    path=tmp_path/'model.ply';path.write_bytes(b'0123456789')
    url=workspace.asset(path)
    status,headers,data=http('GET',url,headers={'Range':'bytes=2-5'})
    assert status==206 and data==b'2345' and headers['Content-Range']=='bytes 2-5/10'
    assert http('GET',url,headers={'Range':'bytes=-3'})[2]==b'789'
    assert http('GET',url,headers={'Range':'bytes=8-999'})[2]==b'89'
    assert http('HEAD',url)[2]==b''
    assert http('GET',url,headers={'Range':'bytes=12-13'})[0]==416
    assert http('GET',url,headers={'Range':'bytes=0-1,3-4'})[0]==416
    assert http('GET','/api/assets/not-registered')[0]==404
    assert http('GET','/api/assets/../../project.yaml')[0]==404
    assert http('GET','/%2e%2e/project.yaml')[0]==404


def test_json_must_be_object_and_finite(http,project):
    # Some stdlib parsers accept NaN; the local executable API must not.
    raw=json.dumps(dict(project=project,unused=float('nan')))
    assert http('POST','/api/project',raw,{'Content-Type':'application/json'})[0]==400
    for raw in ['[]','null','true']:
        try:status=http('POST','/api/jobs',raw,{'Content-Type':'application/json'})[0]
        except RemoteDisconnected:status=None
        assert status==400


def test_json_head_writes_no_body():
    handler=object.__new__(server.EditorHandler)
    handler.command='HEAD';handler.wfile=io.BytesIO()
    handler.send_response=lambda code:None
    handler.send_header=lambda *args:None
    handler.end_headers=lambda:None
    handler._json(200,dict(ok=True))
    assert handler.wfile.getvalue()==b''


def _wait_terminal(workspace,jids):
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        with workspace.lock:
            if all(workspace.jobs[j]['status'] in ('complete','failed') for j in jids):
                return
        time.sleep(.005)
    raise AssertionError('mock subprocess jobs did not finish')


def test_jobs_are_serial_and_preserve_venv_entry(workspace,project,monkeypatch):
    started=threading.Event();release=threading.Event();calls=[]
    class Process:
        pid=12345
        def __init__(self,command,**kwargs):
            self.command=command;calls.append(command)
            Path(command[-1]).write_text(json.dumps(dict(ok=True,result=dict(value=len(calls)))))
            started.set()
        def wait(self):
            assert release.wait(5)
            return 0
    monkeypatch.setattr(server.subprocess,'Popen',Process)
    request=dict(operation='geometry',project=project,scene_id='room',difficulty='d0')
    first=workspace.submit(request)['id']
    assert started.wait(3)
    second=workspace.submit(request)['id']
    try:
        assert len(calls)==1
        assert workspace.jobs[second]['status']=='queued'
        assert calls[0][0]==workspace.habitat_python
    finally:release.set()
    _wait_terminal(workspace,[first,second])
    assert len(calls)==2
    assert all(workspace.jobs[j]['status']=='complete' for j in (first,second))
    assert (workspace.root/'jobs'/first/'request.json').is_file()
    assert workspace.jobs[first]['exit_code']==0


def test_nonzero_process_cannot_claim_success(workspace,project,monkeypatch):
    class Process:
        pid=12346
        def __init__(self,command,**kwargs):
            Path(command[-1]).write_text(json.dumps(dict(ok=True,result=dict(fake=True))))
        def wait(self):return 7
    monkeypatch.setattr(server.subprocess,'Popen',Process)
    jid=workspace.submit(dict(operation='geometry',project=project,scene_id='room'))['id']
    _wait_terminal(workspace,[jid])
    assert workspace.jobs[jid]['status']=='failed'


def test_worker_failure_is_preserved(workspace,project,monkeypatch):
    class Process:
        pid=12347
        def __init__(self,command,**kwargs):
            Path(command[-1]).write_text(json.dumps(dict(ok=False,error='specific geometry error')))
        def wait(self):return 1
    monkeypatch.setattr(server.subprocess,'Popen',Process)
    jid=workspace.submit(dict(operation='geometry',project=project,scene_id='room'))['id']
    _wait_terminal(workspace,[jid])
    assert workspace.jobs[jid]['status']=='failed'
    assert 'specific geometry error' in workspace.jobs[jid]['error']
    assert Path(workspace.jobs[jid]['log_path']).is_file()


def test_cancel_queued_job_never_launches(workspace,project,monkeypatch):
    started=threading.Event();release=threading.Event();calls=[]
    class Process:
        pid=12348
        def __init__(self,command,**kwargs):
            calls.append(command)
            Path(command[-1]).write_text(json.dumps(dict(ok=True,result={})))
            started.set()
        def wait(self):
            assert release.wait(5)
            return 0
    monkeypatch.setattr(server.subprocess,'Popen',Process)
    request=dict(operation='geometry',project=project,scene_id='room')
    first=workspace.submit(request)['id'];assert started.wait(3)
    second=workspace.submit(request)['id']
    result=workspace.cancel(second)
    assert result['status']=='cancelled' and result['cleanup']['spawned'] is False
    release.set();_wait_terminal(workspace,[first])
    workspace.executor.submit(lambda:None).result(timeout=3)
    assert len(calls)==1 and workspace.jobs[second]['status']=='cancelled'


def test_cancel_owned_running_group_and_allow_next_job(workspace,project,monkeypatch):
    real_popen=server.subprocess.Popen
    started=threading.Event();pids=[]
    def sleeping_worker(command,**kwargs):
        program=('import subprocess,sys,time,pathlib; child=subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]); '
                 + 'pathlib.Path('+repr(str(workspace.root/'child.pid'))+').write_text(str(child.pid)); time.sleep(60)')
        process=real_popen([sys.executable,'-c',program],**kwargs)
        pids.append(process.pid);started.set();return process
    monkeypatch.setattr(server.subprocess,'Popen',sleeping_worker)
    jid=workspace.submit(dict(operation='geometry',project=project,scene_id='room'))['id']
    assert started.wait(3)
    deadline=time.monotonic()+3
    while not (workspace.root/'child.pid').is_file() and time.monotonic()<deadline:
        time.sleep(.01)
    assert (workspace.root/'child.pid').is_file(), 'descendant did not start'
    result=workspace.cancel(jid)
    assert result['status']=='cancelled'
    assert result['cleanup']['remaining_owned_pids']==[]
    assert result['cleanup']['reaped'] is True
    workspace.executor.submit(lambda:None).result(timeout=3)
    assert workspace.jobs[jid]['status']=='cancelled'
    assert workspace.cancel(jid)['status']=='cancelled'


def test_cancel_endpoint_preserves_completed_job(http,workspace):
    jid='a'*12;workspace.jobs[jid]=dict(id=jid,status='complete',result=dict(value=1))
    code,_,data=post(http,'/api/jobs/'+jid+'/cancel',{})
    assert code==200 and json.loads(data)['status']=='complete'
    assert post(http,'/api/jobs/'+'b'*12+'/cancel',{})[0]==400


def test_gpu_busy_refuses_renderer_without_launch(workspace,project,monkeypatch):
    monkeypatch.setattr(server,'gpu_compute_apps',lambda:['4321, another-method'])
    monkeypatch.setattr(server.subprocess,'Popen',lambda *a,**k:pytest.fail('busy GPU launched worker'))
    jid=workspace.submit(dict(operation='preview',project=project,scene_id='room'))['id']
    _wait_terminal(workspace,[jid])
    assert workspace.jobs[jid]['status']=='failed'
    assert 'Shared GPU is busy' in workspace.jobs[jid]['error']
