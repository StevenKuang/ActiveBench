"""Application ownership and compatibility checks without simulator/GPU work."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _probe(script, tmp_path, *arguments):
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-c', script, *arguments],
                            cwd=tmp_path, env=env, capture_output=True, text=True,
                            timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize('name,canonical', [
    ('server', 'campaign_editor.server'),
    ('document', 'campaign_editor.backends.activebench.document'),
    ('catalog', 'campaign_editor.backends.activebench.catalog'),
    ('evaluation', 'campaign_editor.backends.activebench.evaluation'),
    ('worker', 'campaign_editor.backends.activebench.worker'),
    ('campaign', 'campaign_editor.backends.activebench.campaign'),
    ('collision_builder', 'activebench.collision_builder'),
])
def test_legacy_modules_alias_the_canonical_implementation(name, canonical):
    """Old monkeypatches and imports must reach the same implementation object."""
    current = importlib.import_module(canonical)
    legacy = importlib.import_module('activebench.editor.' + name)
    assert legacy is current
    assert sys.modules['activebench.editor.' + name] is current


def test_application_imports_and_help_do_not_load_platform_or_simulator(tmp_path):
    output = _probe('''
import importlib.abc
import runpy
import sys

forbidden = ('activebench', 'raum', 'habitat_sim', 'torch')
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + '.') for name in forbidden):
            raise AssertionError('Application core imported backend dependency: ' + fullname)
sys.meta_path.insert(0, Block())
import campaign_editor
import campaign_editor.server
assert not any(name in sys.modules for name in forbidden)
sys.argv = ['campaign-editor', '--help']
try:
    runpy.run_module('campaign_editor', run_name='__main__')
except SystemExit as exc:
    assert exc.code in (None, 0), exc.code
''', tmp_path)
    assert '--workspace' in output


def test_collision_preparation_does_not_depend_on_editor(tmp_path):
    output = _probe('''
import importlib.abc
import runpy
import sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname == 'campaign_editor' or fullname.startswith('campaign_editor.')
                or fullname == 'activebench.editor' or fullname.startswith('activebench.editor.')):
            raise AssertionError('Platform collision tool imported editor: ' + fullname)
sys.meta_path.insert(0, Block())
import activebench.collision_builder
sys.argv = [sys.argv[1], '--help']
try:
    runpy.run_path(sys.argv[0], run_name='__main__')
except SystemExit as exc:
    assert exc.code in (None, 0), exc.code
assert not any(name == 'campaign_editor' or name.startswith('campaign_editor.') for name in sys.modules)
''', tmp_path, str(ROOT / 'scripts/prepare_collision_proxy.py'))
    assert '--body-radius' in output


def test_selecting_uninstalled_backend_explains_optional_dependency(tmp_path):
    _probe('''
import importlib.abc
import sys

class MissingPlatform(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'activebench' or fullname.startswith('activebench.'):
            raise ModuleNotFoundError('ActiveBench intentionally unavailable', name='activebench')
sys.meta_path.insert(0, MissingPlatform())
from campaign_editor.backend import BackendUnavailable, load_backend
try:
    load_backend('activebench')
except BackendUnavailable as exc:
    assert 'campaign-editor[activebench]' in str(exc), str(exc)
else:
    raise AssertionError('Unavailable backend was silently accepted')
''', tmp_path)


def test_browser_resources_belong_to_application():
    from campaign_editor import server
    assert server.STATIC.parent.name == 'campaign_editor'
    for name in ('index.html', 'app.js', 'style.css'):
        assert (server.STATIC / name).is_file()
        assert not (ROOT / 'src/activebench/editor/static' / name).exists()


def test_core_http_uses_injected_backend_without_platform_import(tmp_path):
    """Save/load/export must use the selected backend, not a hidden platform path."""
    _probe('''
import copy
from http.client import HTTPConnection
import importlib.abc
import json
from pathlib import Path
import sys
import threading
import yaml

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'activebench' or fullname.startswith('activebench.'):
            raise AssertionError('Injected-backend service imported ActiveBench: ' + fullname)
sys.meta_path.insert(0, Block())

from campaign_editor.server import EditorWorkspace, make_server

class FakeBackend:
    name = 'fixture'
    worker_module = 'fixture.worker'
    operations = frozenset()
    def validate_project(self, project):
        if project.get('schema') != 'fixture_project':
            raise ValueError('fixture schema required')
        return copy.deepcopy(project)
    def load_project(self, path):
        return self.validate_project(yaml.safe_load(Path(path).read_text()))
    def export_project(self, project, destination):
        destination.mkdir(parents=True, exist_ok=False)
        (destination / 'fixture.json').write_text(json.dumps(project))
        return dict(root=str(destination), backend=self.name)

initial = dict(schema='fixture_project', name='example', views=[1])
workspace = EditorWorkspace(Path(sys.argv[1]) / 'workspace', dict(project=initial),
                            sys.executable, backend=FakeBackend())
service = make_server(workspace, 0)
thread = threading.Thread(target=service.serve_forever, daemon=True)
thread.start()
def request(method, path, payload=None):
    connection = HTTPConnection('127.0.0.1', service.server_address[1], timeout=5)
    try:
        body = None if payload is None else json.dumps(payload)
        connection.request(method, path, body, {'Content-Type': 'application/json'})
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()
try:
    changed = dict(initial, views=[1, 2])
    status, saved = request('POST', '/api/project', dict(project=changed))
    assert status == 200 and saved['project'] == changed, (status, saved)
    status, loaded = request('GET', '/api/project')
    assert status == 200 and loaded['project'] == changed, (status, loaded)
    status, exported = request('POST', '/api/export', dict(project=changed))
    assert status == 200 and exported['backend'] == 'fixture', (status, exported)
    assert json.loads((Path(exported['root']) / 'fixture.json').read_text()) == changed
    assert not any(name == 'activebench' or name.startswith('activebench.') for name in sys.modules)
finally:
    service.shutdown()
    service.server_close()
    thread.join(timeout=5)
    workspace.executor.shutdown(wait=True, cancel_futures=True)
''', tmp_path, str(tmp_path))
