"""Viewer metadata registers explicit model files without queueing Habitat."""
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
import threading

import pytest

from campaign_editor.server import EditorHandler, EditorWorkspace, make_server


class AssetBackend:
    def validate_project(self, project):
        if project != {'schema': 'fixture'}:
            raise ValueError('unsupported fixture')
        return project

    def load_project(self, path):
        import yaml
        return self.validate_project(yaml.safe_load(Path(path).read_text()))

    def scene_assets(self, project, scene_id):
        if scene_id != 'room':
            raise ValueError('unknown scene')
        return dict(scene_kind='mesh', file_type='glb', bytes=5,
                    _assets={'scene_url': self.path})


def test_scene_asset_api_streams_original_file_without_worker_or_copy(tmp_path):
    backend = AssetBackend()
    backend.path = tmp_path / 'real-scene.glb'
    backend.path.write_bytes(b'glTF!')
    workspace = EditorWorkspace(tmp_path / 'workspace', dict(project={'schema':'fixture'}),
                                sys.executable, backend=backend)
    service = make_server(workspace, 0)
    thread = threading.Thread(target=service.serve_forever, daemon=True)
    thread.start()

    def request(method, path, payload=None):
        conn = HTTPConnection('127.0.0.1', service.server_address[1], timeout=5)
        try:
            conn.request(method, path, None if payload is None else json.dumps(payload),
                         {'Content-Type':'application/json'})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    try:
        code, data = request('POST', '/api/scene-assets', dict(project={'schema':'fixture'}, scene_id='room'))
        result = json.loads(data)
        assert code == 200 and result['file_type'] == 'glb'
        assert '_assets' not in result
        assert result['scene_url'].startswith('/api/assets/')
        assert request('GET', result['scene_url']) == (200, b'glTF!')
        assert workspace.assets[result['scene_url'].rsplit('/',1)[-1]] == backend.path
        assert workspace.jobs == {} and not (workspace.root/'jobs').exists()
        assert not list(workspace.root.rglob('*.glb'))
        assert request('POST', '/api/scene-assets', dict(project={'schema':'fixture'}, scene_id='missing'))[0] == 400
    finally:
        service.shutdown()
        service.server_close()
        thread.join(timeout=5)
        workspace.executor.shutdown(wait=True, cancel_futures=True)


def test_backend_without_asset_extension_has_explicit_error(tmp_path):
    backend = AssetBackend()
    backend.scene_assets = None
    workspace = EditorWorkspace(tmp_path/'workspace', dict(project={'schema':'fixture'}),
                                sys.executable, backend=backend)
    try:
        with pytest.raises(ValueError, match='does not provide'):
            workspace.scene_assets({'schema':'fixture'}, 'room')
    finally:
        workspace.executor.shutdown(wait=True, cancel_futures=True)


@pytest.mark.parametrize('disconnect', [BrokenPipeError, ConnectionResetError])
def test_aborted_large_scene_download_does_not_write_an_error_response(disconnect):
    handler = object.__new__(EditorHandler)
    handler.path = '/app.js'
    handler._local_request = lambda: None
    def interrupted(path):
        raise disconnect('scene changed during download')
    def unexpected_response(*args):
        raise AssertionError('The client already closed this connection')
    handler._file = interrupted
    handler._json = unexpected_response
    handler.do_GET()
