"""Actor appearance browsing resolves catalog entries, not client-authored paths."""
import copy
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
import threading

import pytest

from campaign_editor.server import EditorWorkspace, make_server


class ActorBackend:
    def load_project(self, path):
        import yaml
        return self.validate_project(yaml.safe_load(Path(path).read_text()))

    def validate_project(self, project):
        if project != {'schema': 'fixture'}:
            raise ValueError('unsupported project')
        return copy.deepcopy(project)

    def actor_assets(self, project, scene_id, kind, spec):
        if scene_id != 'room':
            raise ValueError('unknown scene')
        self.selected = copy.deepcopy(spec)
        spec['mutated_by_backend'] = True
        return dict(schema='campaign_editor_actor_assets_v1', appearance_key='test',
                    file_type='glb', _assets={'model_url': str(self.path)})


@pytest.fixture
def workspace(tmp_path):
    backend = ActorBackend()
    backend.path = tmp_path/'original.glb'
    backend.path.write_bytes(b'original-model-with-materials')
    catalog = dict(project={'schema': 'fixture'}, presets=dict(
        objects=[dict(name='cup', object_template='cup.json')], humans=[]))
    ws = EditorWorkspace(tmp_path/'workspace', catalog, sys.executable, backend=backend)
    try:
        yield ws
    finally:
        ws.executor.shutdown(wait=True, cancel_futures=True)


def test_actor_api_streams_original_catalog_asset_without_job_copy_or_draft_edit(workspace):
    ws = workspace
    before = ws.project_path.read_bytes()
    catalog_before = copy.deepcopy(ws.catalog)
    server = make_server(ws, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def request(method, path, payload=None):
        conn = HTTPConnection('127.0.0.1', server.server_address[1], timeout=5)
        try:
            conn.request(method, path, None if payload is None else json.dumps(payload),
                         {'Content-Type': 'application/json'})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()
    try:
        status, raw = request('POST', '/api/actor-assets', dict(project={'schema':'fixture'},
            scene_id='room', kind='object', preset_index=0, spec={'object_template':'forged.json'}))
        value = json.loads(raw)
        assert status == 200 and '_assets' not in value
        assert request('GET', value['model_url']) == (200, b'original-model-with-materials')
        assert ws.backend.selected['object_template'] == 'cup.json'
        assert ws.catalog == catalog_before and ws.project_path.read_bytes() == before
        assert ws.jobs == {} and not (ws.root/'jobs').exists()
        assert not list(ws.root.rglob('*.glb'))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize('kind,index', [('bad',0), ('object',-1), ('object',True),
                                     ('object',1.0), ('object',9), ('human',0)])
def test_invalid_catalog_selection_fails_before_resolver(workspace, kind, index):
    with pytest.raises(ValueError):
        workspace.actor_assets({'schema':'fixture'},'room',kind,index)
    assert not hasattr(workspace.backend, 'selected')


def test_optional_actor_extension_failure_is_explicit(workspace):
    workspace.backend.actor_assets = None
    with pytest.raises(ValueError, match='does not provide actor appearance'):
        workspace.actor_assets({'schema':'fixture'},'room','object',0)


def test_flat_catalog_and_spec_wrapper_remain_supported(workspace):
    workspace.catalog['presets'] = [dict(kind='human', spec={'asset':'avatar.urdf'})]
    workspace.actor_assets({'schema':'fixture'}, 'room', 'human', 0)
    assert workspace.backend.selected == {'asset':'avatar.urdf'}
