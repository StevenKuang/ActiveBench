"""Local campaign editor HTTP service with serialized isolated simulator jobs."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import signal
import time
import subprocess
import threading
from urllib.parse import urlparse, unquote, parse_qs
import uuid

from campaign_editor.backend import load_backend
from campaign_editor.files import DocumentStore
from campaign_editor.processes import worker_environment

STATIC = Path(__file__).parent / 'static'


def gpu_compute_apps():
    """Observe shared GPU ownership without importing a simulator platform."""
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name',
                             '--format=csv,noheader,nounits'], capture_output=True,
                            text=True, timeout=5, check=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


class EditorWorkspace:
    def __init__(self, root, catalog, habitat_python, python_by_scene=None, gs_python=None, backend=None):
        self.backend = load_backend('activebench') if backend is None else backend
        self.root = Path(root).expanduser().absolute()
        self.root.mkdir(parents=True,exist_ok=True)
        self.catalog = catalog
        self.habitat_python = str(Path(habitat_python).expanduser().absolute())
        self.python_by_scene = python_by_scene or {}
        self.gs_python = str(Path(gs_python).expanduser().absolute()) if gs_python else None
        self.jobs, self.assets = {}, {}
        self._processes = {}
        self._cancel_completion = {}
        self._blocked_reason = None
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1,thread_name_prefix='campaign-editor')
        self.documents = DocumentStore(self.root, self.backend, catalog['project'])

    @property
    def project_path(self):
        return self.documents.path

    def save(self, project, revision=None):
        with self.lock:
            return self.documents.save(project, revision)

    def load(self):
        with self.lock:
            return self.documents.reload()

    def open_project(self, path):
        with self.lock:
            return self.documents.open(path)

    def save_as(self, project, path):
        with self.lock:
            return self.documents.save_as(project, path)

    def list_files(self, path=None):
        with self.lock:
            return self.documents.list_files(path)

    def asset(self, path):
        path = Path(path).expanduser().resolve(strict=True)
        # Never derive a filesystem path from GET input. Only actual job output is registered.
        with self.lock:
            for token, existing in self.assets.items():
                if existing == path:
                    return '/api/assets/' + token
            token = uuid.uuid4().hex + path.suffix
            self.assets[token] = path
        return '/api/assets/' + token

    def scene_assets(self, project, scene_id):
        project = self.backend.validate_project(project)
        resolver = getattr(self.backend, 'scene_assets', None)
        if resolver is None:
            raise ValueError('The selected backend does not provide scene appearance assets')
        result = copy.deepcopy(resolver(project, scene_id))
        for key, path in result.pop('_assets', {}).items():
            result[key] = self.asset(path)
        return result

    def actor_assets(self, project, scene_id, kind, preset_index):
        if kind not in ('object', 'human'):
            raise ValueError('Actor appearance kind must be object or human')
        if type(preset_index) is not int or preset_index < 0:
            raise ValueError('Actor preset index must be a nonnegative integer')
        presets = self.catalog.get('presets', {})
        if isinstance(presets, list):
            choices = [value for value in presets if value.get('kind') == kind]
        else:
            key = 'humans' if kind == 'human' else 'objects'
            choices = presets.get(key, presets.get('distractors', []) if kind == 'object' else [])
        if not isinstance(choices, list) or preset_index >= len(choices):
            raise ValueError('Unknown actor preset index')
        preset = choices[preset_index]
        spec = preset.get('spec', preset)
        resolver = getattr(self.backend, 'actor_assets', None)
        if resolver is None:
            raise ValueError('The selected backend does not provide actor appearance assets')
        project = self.backend.validate_project(project)
        result = copy.deepcopy(resolver(project, scene_id, kind, copy.deepcopy(spec)))
        for key, path in result.pop('_assets', {}).items():
            result[key] = self.asset(path)
        return result

    def actor_instances(self, project, scene_id, difficulty):
        resolver = getattr(self.backend, 'actor_instances', None)
        if resolver is None:
            raise ValueError('The selected backend does not provide current actor models')
        project = self.backend.validate_project(project)
        presets = self.catalog.get('presets', {})
        trusted = ([value for value in presets if value.get('kind') == 'human']
                   if isinstance(presets, list) else presets.get('humans', []))
        result = copy.deepcopy(resolver(project, scene_id, difficulty, copy.deepcopy(trusted)))
        for row in result.get('actors', []):
            appearance = row.get('appearance')
            if appearance is not None:
                try:
                    for key, path in appearance.pop('_assets', {}).items():
                        appearance[key] = self.asset(path)
                except (OSError, ValueError) as exc:
                    row.pop('appearance', None)
                    row.pop('gait', None)
                    row['error'] = str(exc)
        return result

    def actor_placement(self, project, scene_id, difficulty, kind, preset_index, actor_index):
        if kind not in ('object', 'human'):
            raise ValueError('Actor placement kind must be object or human')
        if type(preset_index) is not int or preset_index < 0:
            raise ValueError('Actor preset index must be a nonnegative integer')
        presets = self.catalog.get('presets', {})
        if isinstance(presets, list):
            choices = [value for value in presets if value.get('kind') == kind]
        else:
            choices = presets.get('humans' if kind == 'human' else 'objects',
                presets.get('distractors', []) if kind == 'object' else [])
        if not isinstance(choices, list) or preset_index >= len(choices):
            raise ValueError('Unknown actor preset index')
        preset = choices[preset_index]
        spec = copy.deepcopy(preset.get('spec', preset))
        resolver = getattr(self.backend, 'actor_placement', None)
        if resolver is None:
            raise ValueError('The selected backend does not provide CPU actor placement')
        project = self.backend.validate_project(project)
        result = copy.deepcopy(resolver(project, scene_id, difficulty, kind, actor_index, spec))
        result.setdefault('request_binding', {})['preset_index'] = preset_index
        return result

    def submit(self, request):
        if request.get('operation') not in self.backend.operations:
            raise ValueError('unsupported editor operation')
        request = copy.deepcopy(request)
        request = self.backend.validate_request(request)
        jid = uuid.uuid4().hex[:12]
        folder = self.root / 'jobs' / jid
        folder.mkdir(parents=True)
        (folder / 'request.json').write_text(json.dumps(request,indent=2,allow_nan=False)+'\n')
        with self.lock:
            self._cancel_completion[jid] = threading.Event()
            self.jobs[jid] = dict(id=jid,status='queued',progress='Waiting for the simulator worker',
                                  operation=request['operation'],log_path=str(folder/'worker.log'))
        self.executor.submit(self._run,jid,request,folder)
        return dict(id=jid)

    def _run(self, jid, request, folder):
        with self.lock:
            if self.jobs[jid].get('cancel_requested'):
                self.jobs[jid].update(status='cancelled', progress='Cancelled before launch', cleanup=dict(spawned=False, reaped=True))
                return
            self.jobs[jid].update(status='running',progress='Isolated simulator process running')
        try:
            executable = self.backend.select_interpreter(request, self.habitat_python,
                                                         self.python_by_scene, self.gs_python)
            command = [executable,'-m',self.backend.worker_module,'--request',str(folder/'request.json'),
                       '--output',str(folder/'result.json')]
            needs_gpu = self.backend.requires_gpu(request)
            if needs_gpu:
                if self._blocked_reason:
                    raise RuntimeError(self._blocked_reason)
                try:
                    active = gpu_compute_apps()
                except FileNotFoundError:
                    active = []  # Hosts without nvidia-smi may use a CPU renderer.
                if active:
                    raise RuntimeError('Shared GPU is busy; retry after these compute applications finish: ' + '; '.join(active))
            if not Path(executable).is_file():
                raise ValueError('Simulator interpreter is missing: '+executable)
            env = worker_environment(import_root=folder/'python-packages')
            with (folder/'worker.log').open('w') as log:
                with self.lock:
                    if self.jobs[jid].get('cancel_requested'):
                        self.jobs[jid].update(status='cancelled', progress='Cancelled before launch', cleanup=dict(spawned=False, reaped=True))
                        return
                    process = subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                    self._processes[jid] = process
                    self.jobs[jid].update(pid=process.pid,command=command,owned_process_group=process.pid)
                code = process.wait()
            with self.lock:
                if self.jobs[jid].get('cancel_requested'):
                    self.jobs[jid].update(exit_code=code)
                    return
            output = folder/'result.json'
            if not output.exists():
                tail = (folder/'worker.log').read_text(errors='replace')[-3000:]
                raise RuntimeError('Simulator exited %s without a result. %s' % (code,tail))
            payload = json.loads(output.read_text())
            if not payload.get('ok'):
                raise RuntimeError(payload.get('error','Simulator operation failed'))
            if code != 0:
                raise RuntimeError('Worker returned a nonzero exit code despite a result: '+str(code))
            result = payload['result']
            for key,path in result.pop('_assets',{}).items():
                result[key] = self.asset(path)
            with self.lock:
                if self.jobs[jid].get('cancel_requested'):
                    self.jobs[jid].update(exit_code=code)
                else:
                    self.jobs[jid].update(status='complete',result=result,progress='Completed',exit_code=code)
        except Exception as exc:
            with self.lock:
                if self.jobs[jid].get('cancel_requested'):
                    if jid not in self._processes:
                        self.jobs[jid].update(status='cancelled', progress='Cancelled before launch', cleanup=dict(spawned=False, reaped=True))
                else:
                    self.jobs[jid].update(status='failed',error=str(exc),progress='See the preserved worker log')
        finally:
            with self.lock:
                self._processes.pop(jid, None)
                cancellation = self._cancel_completion.get(jid) if self.jobs[jid].get('cancel_requested') else None
            if cancellation is not None:
                cancellation.wait()  # The serial queue stays owned through descendant cleanup.

    def cancel(self, jid):
        """Stop only a job's newly created session, preserving all partial files."""
        with self.lock:
            job = self.jobs.get(jid)
            if job is None:
                raise ValueError('unknown job')
            if job['status'] in ('complete', 'failed', 'cancelled'):
                return copy.deepcopy(job)
            job['cancel_requested'] = True
            process = self._processes.get(jid)
            if job['status'] == 'queued':
                job.update(status='cancelled', progress='Cancelled before launch',
                           cleanup=dict(spawned=False, reaped=True))
                self._cancel_completion[jid].set()
                return copy.deepcopy(job)
            job.update(status='cancelling', progress='Stopping the owned simulator process group')
        try:
            if process is not None:
                sent = []
                # A running direct child and its session are owned by this workspace.
                # Never signal a process group obtained from a caller-supplied PID.
                try:
                    if process.poll() is None:
                        if os.getpgid(process.pid) != process.pid:
                            raise RuntimeError('Refusing cancellation: worker has no dedicated process group')
                        os.killpg(process.pid, signal.SIGTERM)
                        sent.append('SIGTERM')
                        try:
                            process.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            sent.append('SIGKILL')
                            process.wait(timeout=3)
                    else:
                        process.wait()
                except ProcessLookupError:
                    process.wait(timeout=3)  # Natural exit raced the signal; still reap it.
                # Descendants inherit the session; confirm none can keep doing work.
                def group_members():
                    found = []
                    for item in Path('/proc').iterdir():
                        if not item.name.isdigit():
                            continue
                        try:
                            fields = (item/'stat').read_text().rsplit(')', 1)[1].split()
                            if int(fields[2]) == process.pid and fields[0] != 'Z':
                                found.append(int(item.name))
                        except (OSError, ValueError, IndexError):
                            continue
                    return found
                remaining = group_members()
                if remaining:
                    os.killpg(process.pid, signal.SIGKILL)
                    sent.append('SIGKILL')
                    deadline = time.monotonic() + 3
                    while remaining and time.monotonic() < deadline:
                        time.sleep(.05)
                        remaining = group_members()
                with self.lock:
                    if remaining:
                        self._blocked_reason = 'GPU work blocked: cancelled worker still has live owned descendants; inspect cleanup receipt before restarting the editor.'
                    self.jobs[jid].update(status='cancelled' if not remaining else 'failed',
                        progress='Cancelled; owned process group stopped' if not remaining else 'Cancellation cleanup failed',
                        cleanup=dict(spawned=True, reaped=process.returncode is not None,
                                     signals=sent, remaining_owned_pids=remaining), exit_code=process.returncode)
        except Exception as exc:
            with self.lock:
                self._blocked_reason = 'GPU work blocked: cancellation ownership could not be resolved: ' + str(exc)
                self.jobs[jid].update(status='failed', error=self._blocked_reason)
            raise
        finally:
            self._cancel_completion[jid].set()
        with self.lock:
            return copy.deepcopy(self.jobs[jid])

    def export(self, project, name=None):
        project = self.backend.validate_project(project)
        label = name or project['name']
        if not isinstance(label,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',label):
            raise ValueError('export name must use letters, digits, underscores, dots or hyphens')
        folder = self.root/'exports'/label
        if folder.exists():
            raise ValueError('Export already exists; choose a new name to preserve it: '+label)
        return self.backend.export_project(project,folder)


class EditorHandler(BaseHTTPRequestHandler):
    server_version = 'CampaignEditor/1'
    def _json(self, code, payload):
        data = (json.dumps(payload,allow_nan=False)+'\n').encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(data)

    def _local_request(self):
        # Block cross-origin requests against a local service that can open local assets.
        host = self.headers.get('Host','')
        expected = {'127.0.0.1','localhost','[::1]'}
        hostname = urlparse('http://'+host).hostname
        if hostname not in ('127.0.0.1','localhost','::1'):
            raise ValueError('local Host header required')
        origin = self.headers.get('Origin')
        if origin and origin != 'http://'+host:
            raise ValueError('same-origin requests required')

    @property
    def workspace(self):
        return self.server.workspace

    def _file(self, path):
        size = path.stat().st_size
        start,end = 0,size-1
        value = self.headers.get('Range')
        partial = False
        if value:
            match = re.fullmatch(r'bytes=(\d*)-(\d*)',value)
            if not match or not any(match.groups()):
                return self._json(416,dict(error='unsupported byte range'))
            left,right = match.groups()
            if left:
                start = int(left)
                end = int(right) if right else size-1
            else:
                start = max(0,size-int(right))
            if start >= size or end < start:
                self.send_response(416); self.send_header('Content-Range','bytes */'+str(size)); self.send_header('Content-Length','0'); self.end_headers(); return
            end = min(end,size-1); partial = True
        self.send_response(206 if partial else 200)
        mime = mimetypes.guess_type(str(path))[0] or 'application/octet-stream'
        if path.suffix == '.js': mime = 'text/javascript'
        self.send_header('Content-Type',mime)
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Length',str(max(0,end-start+1)))
        self.send_header('X-Content-Type-Options','nosniff')
        if partial: self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
        self.end_headers()
        if self.command == 'HEAD': return
        with path.open('rb') as source:
            source.seek(start)
            remaining = end-start+1
            while remaining > 0:
                block = source.read(min(1024*1024,remaining))
                if not block: break
                self.wfile.write(block); remaining -= len(block)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        try:
            self._local_request()
            path = unquote(urlparse(self.path).path)
            if path == '/api/catalog':
                catalog = copy.deepcopy(self.workspace.catalog)
                catalog.update(self.workspace.load())
                return self._json(200,catalog)
            if path == '/api/project':
                return self._json(200,self.workspace.load())
            if path == '/api/files':
                query = parse_qs(urlparse(self.path).query)
                return self._json(200,self.workspace.list_files(query.get('path',[None])[0]))
            if path.startswith('/api/jobs/'):
                jid = path.rsplit('/',1)[-1]
                with self.workspace.lock:
                    result = copy.deepcopy(self.workspace.jobs.get(jid))
                return self._json(200,result) if result else self._json(404,dict(error='unknown job'))
            if path.startswith('/api/assets/'):
                token = path.removeprefix('/api/assets/')
                with self.workspace.lock:
                    asset = self.workspace.assets.get(token)
                return self._file(asset) if asset and asset.is_file() else self._json(404,dict(error='unknown asset'))
            relative = 'index.html' if path == '/' else path.lstrip('/')
            asset = (STATIC/relative).resolve()
            if not asset.is_relative_to(STATIC.resolve()) or not asset.is_file():
                return self._json(404,dict(error='unknown route'))
            return self._file(asset)
        except (BrokenPipeError,ConnectionResetError):
            pass
        except (ValueError,KeyError,OSError,TypeError,RuntimeError) as exc:
            self._json(400,dict(error=str(exc)))

    def do_POST(self):
        try:
            self._local_request()
            if self.headers.get('Content-Type','').split(';')[0] != 'application/json':
                raise ValueError('JSON Content-Type required')
            length = int(self.headers.get('Content-Length','0'))
            if not 0 < length <= 16*1024*1024:
                raise ValueError('request size must be 1..16MiB')
            def reject_constant(value):
                raise ValueError('nonfinite JSON value: '+value)
            payload = json.loads(self.rfile.read(length),parse_constant=reject_constant)
            if not isinstance(payload,dict):
                raise ValueError('JSON request must be an object')
            path = urlparse(self.path).path
            if path == '/api/project': return self._json(200,self.workspace.save(payload['project'],payload.get('revision')))
            if path == '/api/project/open': return self._json(200,self.workspace.open_project(payload['path']))
            if path == '/api/project/save-as': return self._json(200,self.workspace.save_as(payload['project'],payload['path']))
            if path == '/api/scene-assets': return self._json(200,self.workspace.scene_assets(payload['project'],payload['scene_id']))
            if path == '/api/actor-assets': return self._json(200,self.workspace.actor_assets(
                payload['project'],payload['scene_id'],payload['kind'],payload['preset_index']))
            if path == '/api/actor-instances': return self._json(200,self.workspace.actor_instances(
                payload['project'],payload['scene_id'],payload['difficulty']))
            if path == '/api/actor-placement': return self._json(200,self.workspace.actor_placement(
                payload['project'],payload['scene_id'],payload['difficulty'],payload['kind'],
                payload['preset_index'],payload['actor_index']))
            if path == '/api/jobs': return self._json(202,self.workspace.submit(payload))
            if re.fullmatch(r'/api/jobs/[a-f0-9]{12}/cancel', path):
                return self._json(200,self.workspace.cancel(path.split('/')[3]))
            if path == '/api/export': return self._json(200,self.workspace.export(payload['project'],payload.get('name')))
            return self._json(404,dict(error='unknown route'))
        except (ValueError,KeyError,OSError,TypeError,RuntimeError,subprocess.SubprocessError) as exc:
            self._json(400,dict(error=str(exc)))


def make_server(workspace, port=8770):
    server = ThreadingHTTPServer(('127.0.0.1',port),EditorHandler)
    server.workspace = workspace
    return server


def main(argv=None):
    """Compatibility entry point; command parsing belongs to the application."""
    from campaign_editor.cli import main as application_main
    return application_main(argv)

if __name__ == '__main__':
    main()
