"""Editable document ownership, import isolation and conflict-aware local saves."""
from __future__ import annotations

import copy
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
import threading
from urllib.parse import quote

import pytest
import yaml

from campaign_editor.files import DocumentStore
from campaign_editor.server import EditorWorkspace, make_server


class FixtureBackend:
    """Minimal external backend, intentionally without the optional importer."""

    def validate_project(self, project):
        if not isinstance(project, dict) or project.get('schema') != 'fixture':
            raise ValueError('fixture project required')
        return copy.deepcopy(project)

    def load_project(self, path):
        return self.validate_project(yaml.safe_load(Path(path).read_text()))


@pytest.fixture
def store(tmp_path):
    root = tmp_path / 'workspace'
    root.mkdir()
    return DocumentStore(root, FixtureBackend(), dict(schema='fixture', name='original'))


def write_project(path, name='loaded'):
    path.write_text(yaml.safe_dump(dict(schema='fixture', name=name)))
    return path


def test_open_edit_update_selected_file_and_restore_session(store, tmp_path):
    original = store.path.read_bytes()
    selected = write_project(tmp_path / 'existing.yaml')
    opened = store.open(selected)
    assert opened['document']['path'] == str(selected)
    assert opened['document']['source_path'] == str(selected)
    assert opened['document']['writable'] is True
    changed = dict(opened['project'], name='edited')
    result = store.save(changed, opened['document']['revision'])
    assert yaml.safe_load(selected.read_text()) == changed
    assert (store.root / 'project.yaml').read_bytes() == original
    assert result['document']['revision'] != opened['document']['revision']
    restored = DocumentStore(store.root, FixtureBackend(), dict(schema='fixture', name='unused'))
    assert restored.path == selected
    assert restored.project == changed


@pytest.mark.parametrize('extension', ['yaml', 'yml', 'json'])
def test_save_as_selects_new_file_without_changing_source(store, tmp_path, extension):
    source, content = store.path, store.path.read_bytes()
    target = tmp_path / ('new.' + extension)
    project = dict(store.project, name='copy')
    result = store.save_as(project, target)
    assert source.read_bytes() == content
    assert result['project'] == project and store.path == target
    if extension == 'json':
        assert json.loads(target.read_text()) == project
    else:
        assert yaml.safe_load(target.read_text()) == project
    store.save(dict(project, name='updated'), result['document']['revision'])
    assert store.reload()['project']['name'] == 'updated'


def test_save_as_never_replaces_existing_or_symlink_file(store, tmp_path):
    selected, before = store.path, store.path.read_bytes()
    target = write_project(tmp_path / 'existing.yaml', 'preserved')
    target_bytes = target.read_bytes()
    with pytest.raises(ValueError, match='already exists'):
        store.save_as(store.project, target)
    link = tmp_path / 'link.yaml'
    missing = tmp_path / 'missing.yaml'
    link.symlink_to(missing)
    with pytest.raises(ValueError, match='already exists'):
        store.save_as(store.project, link)
    assert not missing.exists() and link.is_symlink()
    assert target.read_bytes() == target_bytes
    assert store.path == selected and selected.read_bytes() == before


@pytest.mark.parametrize('text', ['schema: other\n', 'schema: [unclosed'])
def test_invalid_open_preserves_current_file_and_session(store, tmp_path, text):
    before, session = store.payload(), store.session_path.read_bytes()
    bad = tmp_path / 'invalid.yaml'
    bad.write_text(text)
    with pytest.raises(ValueError):
        store.open(bad)
    assert store.payload() == before
    assert store.session_path.read_bytes() == session


def test_external_edit_requires_reload_or_save_as(store):
    opened = store.payload()
    external = dict(store.project, name='external')
    store.path.write_text(yaml.safe_dump(external))
    for revision in (opened['document']['revision'], None):
        with pytest.raises(ValueError, match='changed on disk'):
            store.save(dict(opened['project'], name='browser'), revision)
    assert yaml.safe_load(store.path.read_text()) == external
    assert store.reload()['project'] == external
    store.save(dict(external, name='updated'))  # Historical API remains supported.


def test_identical_content_in_another_document_rejects_old_browser_revision(store, tmp_path):
    old = store.payload()
    second = tmp_path / 'second.yaml'
    second.write_bytes(store.path.read_bytes())
    opened = store.open(second)
    assert opened['document']['revision'] != old['document']['revision']
    with pytest.raises(ValueError, match='changed on disk'):
        store.save(dict(old['project'], name='stale-tab'), old['document']['revision'])
    assert yaml.safe_load(second.read_text()) == old['project']


def test_save_keeps_file_permissions_and_no_partial_temporary_files(store):
    store.path.chmod(0o640)
    store.save(dict(store.project, name='updated'))
    assert store.path.stat().st_mode & 0o777 == 0o640
    assert not list(store.root.glob('*.tmp'))
    assert not list(store.root.glob('.*.tmp'))


def test_update_rechecks_backend_file_ownership(store, monkeypatch):
    original = store.path.read_bytes()
    def became_frozen(path):
        raise ValueError('configuration became part of an immutable campaign')
    monkeypatch.setattr(store.backend, 'validate_save_path', became_frozen, raising=False)
    with pytest.raises(ValueError, match='immutable campaign'):
        store.save(dict(store.project, name='blocked'))
    assert store.path.read_bytes() == original


@pytest.mark.parametrize('failure', ['deleted', 'invalid'])
def test_restart_with_unavailable_selection_opens_workspace_and_keeps_warning(store, tmp_path, failure):
    selected = write_project(tmp_path / 'selected.yaml')
    store.open(selected)
    session = store.session_path.read_bytes()
    if failure == 'deleted':
        selected.unlink()
    else:
        selected.write_text('schema: [invalid')
    restored = DocumentStore(store.root, FixtureBackend(), dict(schema='fixture', name='unused'))
    assert restored.path == store.root / 'project.yaml'
    assert restored.project['name'] == 'original'
    assert 'Could not reopen' in restored.payload()['document_warning']
    assert 'document_warning' in restored.reload()
    assert restored.session_path.read_bytes() == session
    replacement = write_project(tmp_path / 'replacement.yaml', 'replacement')
    assert 'document_warning' not in restored.open(replacement)
    assert json.loads(restored.session_path.read_text())['source_path'] == str(replacement)


def test_restart_with_invalid_session_metadata_preserves_it(store):
    store.session_path.write_text('{broken')
    restored = DocumentStore(store.root, FixtureBackend(), dict(schema='fixture', name='unused'))
    assert restored.path == store.root / 'project.yaml'
    assert 'document_warning' in restored.payload()
    assert restored.session_path.read_text() == '{broken'


def test_picker_filters_formats_and_caps_response(store, tmp_path):
    folder = tmp_path / 'browse'
    folder.mkdir()
    (folder / 'directory').mkdir()
    (folder / 'ignored.ply').write_text('model')
    for name in ('a.yaml', 'b.yml', 'c.json'):
        (folder / name).write_text('{}')
    listing = store.list_files(folder)
    assert listing['path'] == str(folder) and listing['parent'] == str(tmp_path)
    assert [item['name'] for item in listing['entries']] == ['directory', 'a.yaml', 'b.yml', 'c.json']
    assert listing['entries'][0]['directory'] is True
    assert listing['truncated'] is False and listing['roots']
    for number in range(510):
        (folder / f'config-{number}.yaml').write_text('{}')
    listing = store.list_files(folder)
    assert len(listing['entries']) == 500 and listing['truncated'] is True


def test_imported_campaign_is_read_only_until_save_as(tmp_path):
    from campaign_editor.backend import load_backend
    from campaign_editor.backends.activebench.document import export_project, new_project

    project = new_project([dict(habitat=dict(scene_path=str(tmp_path / 'scene.glb')),
                               campaign=dict(scene='room', difficulty='d0'),
                               start_pose=[0., 1., 0., 0., 0.],
                               episode=dict(clock_mode='realtime_wall_v1', max_sim_time=2., collision='none'))])
    exported = tmp_path / 'frozen'
    export_project(project, exported)
    files = {path: path.read_bytes() for path in exported.rglob('*') if path.is_file()}
    root = tmp_path / 'workspace'
    root.mkdir()
    store = DocumentStore(root, load_backend(), project)
    loaded = store.open(exported / 'campaign.yaml')
    assert loaded['project'] == project
    assert loaded['document']['writable'] is False
    assert loaded['document']['format'] == 'campaign_bundle'
    changed = dict(project, name='new-campaign')
    with pytest.raises(ValueError, match='Save As'):
        store.save(changed, loaded['document']['revision'])
    with pytest.raises(ValueError, match='outside.*bundle'):
        store.save_as(changed, exported / 'provenance' / 'copy.yaml')
    assert not (exported / 'provenance' / 'copy.yaml').exists()
    assert store.payload() == loaded
    saved = store.save_as(changed, tmp_path / 'editable.yaml')
    assert saved['document']['writable'] is True
    store.save(dict(changed, name='updated-campaign'), saved['document']['revision'])
    assert all(path.read_bytes() == content for path, content in files.items())


def test_http_open_save_as_catalog_and_picker_routes(tmp_path):
    ws = EditorWorkspace(tmp_path / 'workspace', dict(project=dict(schema='fixture', name='original')),
                         sys.executable, backend=FixtureBackend())
    service = make_server(ws, 0)
    thread = threading.Thread(target=service.serve_forever, daemon=True)
    thread.start()

    def request(method, path, payload=None):
        connection = HTTPConnection('127.0.0.1', service.server_address[1], timeout=5)
        try:
            connection.request(method, path, None if payload is None else json.dumps(payload),
                               {'Content-Type': 'application/json'})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    try:
        source = write_project(tmp_path / 'source.yaml')
        code, opened = request('POST', '/api/project/open', dict(path=str(source)))
        assert code == 200 and opened['document']['path'] == str(source)
        code, catalog = request('GET', '/api/catalog')
        assert code == 200 and catalog['document'] == opened['document']
        code, listing = request('GET', '/api/files?path=' + quote(str(tmp_path)))
        assert code == 200 and any(item['name'] == 'source.yaml' for item in listing['entries'])
        target = tmp_path / 'copy.json'
        code, saved = request('POST', '/api/project/save-as', dict(project=opened['project'], path=str(target)))
        assert code == 200 and saved['document']['path'] == str(target)
        bad = tmp_path / 'bad.yaml'
        bad.write_text('schema: [unclosed')
        code, error = request('POST', '/api/project/open', dict(path=str(bad)))
        assert code == 400 and 'Invalid YAML' in error['error']
        assert request('GET', '/api/project')[1]['document']['path'] == str(target)
    finally:
        service.shutdown()
        service.server_close()
        thread.join(timeout=5)
        ws.executor.shutdown(wait=True, cancel_futures=True)
