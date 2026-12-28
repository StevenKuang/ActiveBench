"""The scene fetch of scripts/install_scenes.py (`install --fetch`): standard library only, every file checked.

A first user has no simulator yet, so the fetch must not need one. These tests serve toy sources from the loopback
interface (nothing leaves the machine) and check what a fetch must guarantee: the declared bytes or nothing, the
directory link of a source as a relative link (a collision proxy is bound to the resolved paths of its scene
files, and the data directory is mounted elsewhere inside a container), an archive unpacked with its terms of use,
and a dry run that changes nothing. CPU only.
"""
import functools
import hashlib
import http.server
import importlib.util
import os
from pathlib import Path
import threading
import types
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load():
    spec = importlib.util.spec_from_file_location('install_scenes', ROOT / 'scripts/install_scenes.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def served(tmp_path):
    """A directory served on the loopback interface; yields (directory, base URL)."""
    directory = tmp_path / 'served'
    directory.mkdir()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    handler.log_message = lambda *args: None
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield directory, 'http://127.0.0.1:%d' % server.server_address[1]
    server.shutdown()
    server.server_close()


@pytest.fixture
def roots(tmp_path, monkeypatch):
    data = tmp_path / 'data'
    for variable, name in (('ACTIVEBENCH_DATA', 'data'), ('HABITAT_SIM_ROOT', 'habitat-sim'),
                           ('HABITAT_GS_ROOT', 'habitat-gs')):
        monkeypatch.setenv(variable, str(data / name))
    monkeypatch.setenv('ACTIVEBENCH_ROOT', str(ROOT))
    return data


def record(path, content):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))


def hub_source(directory, files, revision='0' * 40):
    for relative, content in files.items():
        target = directory / 'datasets/owner/toy/resolve' / revision / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return dict(kind='hub', repo='owner/toy', revision=revision, notices=('README.md',), read='-',
                root='${HABITAT_SIM_ROOT}/data/versioned_data/toy',
                link='${HABITAT_SIM_ROOT}/data/scene_datasets/toy-link')


def test_a_hub_source_is_fetched_file_by_file_behind_a_relative_link(served, roots, monkeypatch, tmp_path):
    module = load()
    directory, base = served
    monkeypatch.setattr(module, 'HUB', base)
    stage, mesh = b'stage bytes' * 1000, b'navigation mesh'
    config = hub_source(directory, {'scene.glb': stage, 'sub dir/scene.navmesh': mesh, 'README.md': b'terms'})
    rows = [record('${HABITAT_SIM_ROOT}/data/scene_datasets/toy-link/scene.glb', stage),   # named through the link
            record('${HABITAT_SIM_ROOT}/data/versioned_data/toy/sub dir/scene.navmesh', mesh)]
    module._fetch_hub('toy', config, rows)
    assert all(module.check_file(row)[0] == 'ok' for row in rows)
    sim = roots / 'habitat-sim/data'
    assert (sim / 'versioned_data/toy/scene.glb').read_bytes() == stage
    assert (sim / 'versioned_data/toy/sub dir/scene.navmesh').read_bytes() == mesh
    assert (sim / 'versioned_data/toy/README.md').read_bytes() == b'terms'          # the source's terms come along
    link = sim / 'scene_datasets/toy-link'
    assert link.is_symlink() and not os.path.isabs(os.readlink(link))
    assert (link / 'scene.glb').resolve() == (sim / 'versioned_data/toy/scene.glb').resolve()
    assert not list(roots.rglob('*.download'))
    moved = tmp_path / 'mounted-elsewhere'                # a container mounts the data directory at another path
    roots.rename(moved)
    assert (moved / 'habitat-sim/data/scene_datasets/toy-link/scene.glb').read_bytes() == stage


def test_other_bytes_than_declared_install_nothing(served, roots, monkeypatch):
    module = load()
    directory, base = served
    monkeypatch.setattr(module, 'HUB', base)
    config = hub_source(directory, {'scene.glb': b'what the source serves today'})
    declared = record('${HABITAT_SIM_ROOT}/data/versioned_data/toy/scene.glb', b'what the manifest pinned!!!!')
    with pytest.raises(SystemExit) as stop:
        module._fetch_hub('toy', config, [declared])
    assert 'declared are' in str(stop.value) and declared['sha256'] in str(stop.value)
    assert not [path for path in roots.rglob('*') if path.is_file()]


def test_a_file_the_source_no_longer_holds_ends_with_a_message(served, roots, monkeypatch):
    module = load()
    directory, base = served
    monkeypatch.setattr(module, 'HUB', base)
    config = hub_source(directory, {})
    with pytest.raises(SystemExit) as stop:
        module._fetch_hub('toy', config, [record('${HABITAT_SIM_ROOT}/data/versioned_data/toy/gone.glb', b'x')])
    assert '404' in str(stop.value) and 'gone.glb' in str(stop.value)


def test_an_unreachable_source_is_tried_again_and_then_reported(roots, monkeypatch):
    module = load()
    monkeypatch.setattr(module.time, 'sleep', lambda seconds: None)
    with pytest.raises(SystemExit) as stop:
        module._download('http://127.0.0.1:9/nothing-listens-here', roots / 'file', size=1, attempts=2)
    assert 'after 2 attempts' in str(stop.value)
    assert not (roots / 'file').exists() and not list(roots.rglob('*.download'))


def test_an_archive_source_is_unpacked_with_its_terms_and_checked(served, roots, monkeypatch):
    module = load()
    directory, base = served
    stage = b'matterport stage' * 500
    archive = directory / 'example.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr('17DRP5sb8fy/17DRP5sb8fy.glb', stage)
        bundle.writestr('MP_TOS.pdf', b'terms of use')
    config = dict(kind='zip', url=base + '/example.zip', bytes=archive.stat().st_size, read='-',
                  root='${HABITAT_SIM_ROOT}/data/versioned_data/example_1.1',
                  link='${HABITAT_SIM_ROOT}/data/scene_datasets/example')
    rows = [record('${HABITAT_SIM_ROOT}/data/scene_datasets/example/17DRP5sb8fy/17DRP5sb8fy.glb', stage)]
    module._fetch_zip('example', config, rows)
    sim = roots / 'habitat-sim/data'
    assert (sim / 'versioned_data/example_1.1/17DRP5sb8fy/17DRP5sb8fy.glb').read_bytes() == stage
    assert (sim / 'versioned_data/example_1.1/MP_TOS.pdf').read_bytes() == b'terms of use'
    assert os.readlink(sim / 'scene_datasets/example') == '../versioned_data/example_1.1'
    assert not list(sim.rglob('*.zip')) and not list(sim.rglob('*.download'))
    with pytest.raises(SystemExit):   # the archive holds other bytes than the manifest declares
        module._fetch_zip('example', config, [dict(rows[0], path=rows[0]['path'], sha256='0' * 64)])


def test_an_archive_member_cannot_leave_its_directory(served, roots):
    module = load()
    directory, base = served
    archive = directory / 'bad.zip'
    with zipfile.ZipFile(archive, 'w') as bundle:
        bundle.writestr('../../outside.txt', b'no')
    config = dict(kind='zip', url=base + '/bad.zip', bytes=archive.stat().st_size, read='-',
                  root='${HABITAT_SIM_ROOT}/data/versioned_data/bad')
    with pytest.raises(SystemExit) as stop:
        module._fetch_zip('bad', config, [])
    assert 'leaves the archive' in str(stop.value)
    assert not (roots / 'habitat-sim/outside.txt').exists() and not (roots / 'habitat-sim/data/outside.txt').exists()


def test_what_a_bare_machine_lacks_is_what_the_scene_manifests_declare(roots):
    module = load()
    missing = module.missing_upstream_files(['apartment_1'])
    assert {name: len(rows) for name, rows in missing.items()} == {
        'habitat_test_scenes': 2, 'replica_cad_dataset': 9, 'habitat_humanoids': 16}
    stage = next(row for row in missing['habitat_test_scenes'] if row['path'].endswith('apartment_1.glb'))
    # the sealed stage is built from the upstream file: the fetch brings the original, at the stage's own path
    assert stage['sha256'] == 'c0b1314d1b948170e4110d1cf1a001c54ef02788092d49586ad73591b871785e'
    assert stage['path'] == '${HABITAT_SIM_ROOT}/data/scene_datasets/habitat-test-scenes/apartment_1.glb'
    everything = module.missing_upstream_files(list(module.SCENES))
    assert set(everything) == set(module.FETCH) == set(module.SOURCES)
    total = 0
    for name, rows in everything.items():
        config = module.FETCH[name]
        assert config['kind'] in module.FETCHERS and config['read']
        for row in rows:
            assert len(row['sha256']) == 64 and row['bytes'] > 0
            if config['kind'] != 'humanoids':
                relative = module._relative(config, row['path'])
                assert relative and not relative.startswith('/') and '..' not in relative.split('/')
        total += config['bytes'] if config['kind'] == 'zip' else sum(row['bytes'] for row in rows)
    assert 1.1e9 < total < 1.3e9      # the 1.2 GB the documents state
    for name in ('habitat_test_scenes', 'replica_cad_dataset', 'interiorgs_gs_scenes'):
        assert len(module.FETCH[name]['revision']) == 40      # pinned, not a branch


def test_a_dry_run_changes_nothing_and_says_what_is_missing(roots, capsys):
    module = load()
    arguments = types.SimpleNamespace(scenes=['apartment_1'], fetch=False, dry_run=True, skip_episodes=False,
                                      habitat_python=None, original_backup=None)
    with pytest.raises(SystemExit) as stop:
        module.install(arguments)
    assert 'install --fetch' in str(stop.value)
    arguments.fetch = True
    assert module.install(arguments) == 0
    output = capsys.readouterr().out
    assert 'missing habitat_test_scenes: 2 files' in output and 'CC BY-NC 4.0' in output
    assert 'nothing was fetched' in output
    assert not roots.exists()


def test_a_present_file_with_other_content_is_never_replaced(roots):
    module = load()
    target = roots / 'habitat-sim/data/versioned_data/replica_cad_dataset/objects/frl_apartment_basket.glb'
    target.parent.mkdir(parents=True)
    target.write_bytes(b'something else')
    with pytest.raises(SystemExit) as stop:
        module.missing_upstream_files(['apartment_1'])
    assert 'refusing to replace a changed file' in str(stop.value)
    assert target.read_bytes() == b'something else'

def test_sealed_navmesh_uses_verified_upstream_bytes(served, roots, monkeypatch):
    module = load()
    directory, base = served
    monkeypatch.setattr(module, 'HUB', base)
    content = b'navigation data'
    config = hub_source(directory, {'original.navmesh': content, 'README.md': b'terms'})
    root = config['root']
    source = root + '/original.navmesh'
    target = root + '/sealed/edited.navmesh'
    mesh = dict(record(target, content), source='toy', upstream_copy=source)
    manifest = {'external_assets': [mesh]}
    monkeypatch.setattr(module, 'load_manifest', lambda scene: manifest)
    missing = module.missing_upstream_files(['example'])
    assert missing == {'toy': [record(source, content)]}
    module._fetch_hub('toy', config, missing['toy'])
    assert not module.missing_upstream_files(['example'])
    local = Path(module.expand(target))
    assert module.install_copies(manifest, 'example', dry_run=True) == [str(local)]
    assert not local.exists()
    original = Path(module.expand(source))
    original.write_bytes(b'changed source')
    with pytest.raises(SystemExit, match='changed upstream'):
        module.missing_upstream_files(['example'])
    with pytest.raises(SystemExit, match='invalid copy source'):
        module.install_copies(manifest, 'example')
    assert not local.exists()
    original.write_bytes(content)
    module.install_copies(manifest, 'example')
    assert local.read_bytes() == original.read_bytes() == content
    assert not module.install_copies(manifest, 'example')
    local.write_bytes(b'existing')
    with pytest.raises(SystemExit, match='refusing to replace'):
        module.install_copies(manifest, 'example')
    assert local.read_bytes() == b'existing'


def test_sealed_navmesh_is_external():
    module = load()
    manifest = module.load_manifest('interior_0637')
    mesh, = [r for r in manifest['external_assets'] if r['path'].endswith('.navmesh')]
    assert mesh['upstream_copy'].endswith('/interior_0637_841444.navmesh')
    assert 'packaged_copy' not in mesh
    assert not any((ROOT / 'scenes/interior_0637').rglob('*.navmesh'))
