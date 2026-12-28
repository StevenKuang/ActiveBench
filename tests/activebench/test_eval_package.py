"""The evaluation package: scripts/build_eval_package.py (maintainer) and scripts/install_evaluation.py (user).

A small export is built in a temporary directory with the layout of a prepared campaign export (documents,
references of two scenes, preparation receipts, one symbolic link) and a frozen plan that names its reference
files. CPU only; nothing leaves the machine (the one served package is on the loopback interface).
"""
import functools
import hashlib
import http.server
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tarfile
import threading
import types
import urllib.request

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load('build_eval_package')
installer = load('install_evaluation')
PROJECT = 'a' * 64


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


@pytest.fixture
def export(tmp_path):
    """<tmp>/src/export with scenes alpha and beta, and <tmp>/plan.json binding to it."""
    root = tmp_path / 'src' / 'export'
    write(root / 'campaign.yaml', 'schema: activebench_editor_campaign_v1\nname: toy_campaign\n')
    write(root / 'provenance' / 'project.yaml', 'name: toy\n')
    prepared = root / 'evaluation' / 'prepared'
    write(prepared / 'preparation.json', json.dumps({'binding': {'project_sha256': PROJECT}}))
    cube, regional, cells = {}, {}, []
    for scene in ('alpha', 'beta'):
        group = scene + '__s0'
        write(root / 'configs' / (scene + '__d0__s0.yaml'), 'seed: 0\n')
        write(root / 'evaluation' / scene / 'uniform.json', '{}')
        write(root / 'trajectories' / scene / 'd1' / 'humans.npz', scene.encode() * 5)
        for name, content in (('eval/%s/gt/eval_0000.png' % group, b'png' + scene.encode()),
                              ('eval/%s/gt/eval_0000.npy' % group, b'npy' + scene.encode()),
                              ('eval/%s/transforms_eval_shared.json' % group, b'{}'),
                              ('surface/%s.npz' % scene, b'surface' + scene.encode())):
            cube[name] = sha(write(prepared / 'assets' / name, content))
        files = {}
        for name, content in (('gt/eval_0000.png', b'regional' + scene.encode()), ('masks_d1.npz', b'mask'),
                              ('meta.json', b'{}')):
            files[name] = sha(write(prepared / 'regional' / group / name, content))
        write(prepared / 'regional' / group / 'assets.json', json.dumps({'files': files}))
        regional[group] = {'protocol': 'severe-clean-editor-v1', 'files': files, 'config_digests': {'d0': 'c' + scene},
                           'recipe': {'seed': 1}, 'input_files': {'d0': {'/data/%s.glb' % scene: 'f' * 64}}}
        write(prepared / 'workers' / scene / 'process.json', '{"pid": 1}')
        cells.append({'scene_cell': scene + '__d0__s0', 'config': {'scene': scene}})
    catalog = {'schema_version': 1, 'files': cube, 'recipe': {'editor_project_sha256': PROJECT},
               'groups': {scene + '__s0': {'scene_identity': 'i' + scene, 'scene_files': {'/data/%s.glb' % scene: 'f' * 64}}
                          for scene in ('alpha', 'beta')},
               'coverage_reference_policy': 'policy', 'coverage_references': {'alpha': {'n': 1}, 'beta': {'n': 2}}}
    write(prepared / 'assets' / 'assets.json', json.dumps(catalog))
    (prepared / 'workers' / 'alpha' / 'python-packages').mkdir()
    os.symlink('/opt/activebench/src/activebench', prepared / 'workers' / 'alpha' / 'python-packages' / 'activebench')
    plan = {'offline_recipe': {
        'backend': 'gsplat', 'iterations': 3000, 'resolution': [640, 480], 'input_selection': 'x',
        'regional_scoring': 'y', 'native_final_evaluation': 'z', 'benchmark_metrics': {'schema': 'm'},
        'assets_dir': '/work/export/evaluation/prepared/assets', 'regional_dir': '/work/export/evaluation/prepared/regional',
        'assets': catalog, 'regional_assets': regional}, 'cells': cells}
    write(tmp_path / 'plan.json', json.dumps(plan))
    return root


def build(tmp_path, export, name='package', plan=True):
    out = tmp_path / name
    arguments = ['--out', str(out), '--export', 'export=%s' % export, '--rate-mb-s', '0', '--created', '2026-12-03']
    if plan:
        arguments += ['--plan', str(tmp_path / 'plan.json')]
    assert builder.main(arguments) == 0
    return out


def run(*arguments):
    return installer.main([str(argument) for argument in arguments])


def test_the_package_splits_by_scene_is_deterministic_and_checks_itself_against_the_plan(tmp_path, export):
    first, second = build(tmp_path, export), build(tmp_path, export, 'again')
    manifest = json.loads((first / 'manifest.json').read_text())
    assert (first / 'manifest.json').read_bytes() == (second / 'manifest.json').read_bytes()
    names = [row['name'] for row in manifest['archives']]
    assert names == ['activebench-eval-documents.tar', 'activebench-eval-receipts.tar',
                     'activebench-eval-scene-alpha.tar', 'activebench-eval-scene-beta.tar']
    for row in manifest['archives']:
        assert sha(first / row['name']) == sha(second / row['name']) == row['sha256']
        assert (first / row['name']).stat().st_size == row['bytes']
    by_archive = {}
    for name, entry in manifest['files'].items():
        assert sha(export.parent / name) == entry['sha256']
        by_archive.setdefault(entry['archive'], []).append(name.partition('/')[2])
    assert sorted(by_archive['activebench-eval-scene-alpha.tar']) == [
        'evaluation/prepared/assets/eval/alpha__s0/gt/eval_0000.npy', 'evaluation/prepared/assets/eval/alpha__s0/gt/eval_0000.png',
        'evaluation/prepared/assets/surface/alpha.npz', 'evaluation/prepared/regional/alpha__s0/gt/eval_0000.png',
        'evaluation/prepared/regional/alpha__s0/masks_d1.npz']
    assert by_archive['activebench-eval-receipts.tar'] == ['evaluation/prepared/workers/alpha/process.json',
                                                           'evaluation/prepared/workers/beta/process.json']
    assert 'evaluation/prepared/assets/assets.json' in by_archive['activebench-eval-documents.tar']
    assert manifest['omitted_symlinks'] == [{'path': 'export/evaluation/prepared/workers/alpha/python-packages/activebench',
                                             'target': '/opt/activebench/src/activebench'}]
    assert manifest['checked_against_plans'] == {'plans': 1, 'reference_files': 14, 'identical': 14,
                                                  'different': [], 'missing': []}
    paper = manifest['exports']['export']['paper']
    assert paper['editor_project_sha256'] == PROJECT and sorted(paper['cube_groups']) == ['alpha', 'beta']
    assert paper['bound_inputs'] == {'/data/alpha.glb': 'f' * 64, '/data/beta.glb': 'f' * 64}
    assert 'cube_files' not in paper and '/home/' not in (first / 'manifest.json').read_text()
    readme = (first / 'README.md').read_text()
    assert 'toy_campaign' in readme and readme.startswith('---\nlicense: other\n') and 'license_link: LICENSE' in readme
    assert 'viewer: false' in readme.split('---')[1] and 'arXiv:2612.04350' in readme
    # the card's gate: what is accepted before a download, with the links to the three sets of terms
    card = readme.split('\n---\n')[0]
    assert all(key in card for key in ('extra_gated_heading:', 'extra_gated_prompt:', 'extra_gated_fields:',
                                       'extra_gated_button_content:'))
    assert all(link in card for link in (builder.MATTERPORT_AGREEMENT, builder.INTERIORGS_TERMS, builder.CC_BY_NC))
    # one acceptance checkbox; no further field and nothing about recording or sharing a visitor's details
    fields = card.split('extra_gated_fields:\n')[1].split('extra_gated_button_content:')[0].splitlines()
    assert fields == ['  "I accept these terms and use the package for non-commercial research and education only": checkbox']
    assert card.split('extra_gated_prompt:')[1].split('extra_gated_fields:')[0].rstrip().endswith(
        'The scenes themselves are obtained from their sources.')
    assert 'institution' not in card and 'shared' not in card and 'recorded' not in card and 'HF_TOKEN' in readme
    # the receipts are built and listed, and are not part of the published set
    assert [row['name'] for row in manifest['archives'] if row.get('published') is False] == ['activebench-eval-receipts.tar']
    assert '| `activebench-eval-receipts.tar` |' not in readme and 'Not part of the published set' in readme
    assert 'non-commercial research and education only' in (first / 'LICENSE').read_text()


def test_the_terms_of_every_scene_are_stated(tmp_path):
    """Each scene of the paper has its source, ActiveBench's change, terms, attribution and where it is obtained;
    the texts render into the README's table and the LICENSE."""
    assert sorted(builder.SCENE_TERMS) == ['apartment_1', 'interior_0007', 'interior_0044', 'interior_0637',
                                           'mp3d_17DRP5sb8fy', 'skokloster-castle']
    for scene, terms in builder.SCENE_TERMS.items():
        assert all(terms[key] for key in ('rendered_from', 'changed', 'terms', 'attribution', 'obtain', 'sources'))
        assert all(source.startswith('http') for source in terms['sources'])
        assert 'undetermined' not in json.dumps(terms)
        block = builder.LICENSE_SCENE % dict(
            archive=scene, sources='\n'.join(terms['sources']),
            **{key: builder.wrapped(builder.plain(terms[key]), 29)
               for key in ('rendered_from', 'changed', 'terms', 'attribution', 'obtain')})
        assert '`' not in block and max(len(line) for line in block.splitlines()) <= 118
    assert {scene for scene, terms in builder.SCENE_TERMS.items() if terms['changed'] != 'no'} == {
        'apartment_1', 'interior_0637', 'skokloster-castle'}


def test_a_reference_file_that_differs_from_the_plan_fails_the_build(tmp_path, export):
    write(export / 'evaluation/prepared/assets/surface/beta.npz', b'changed after the flights')
    out = tmp_path / 'package'
    assert builder.main(['--out', str(out), '--export', 'export=%s' % export, '--rate-mb-s', '0',
                         '--plan', str(tmp_path / 'plan.json')]) == 1
    assert json.loads((out / 'manifest.json').read_text())['checked_against_plans']['different'] == [
        'export/evaluation/prepared/assets/surface/beta.npz']


def test_install_verifies_every_file_and_a_second_install_changes_nothing(tmp_path, export, capsys):
    package, dest = build(tmp_path, export), tmp_path / 'work'
    assert run('verify', '--from', package) == 0
    assert run('install', '--from', package, '--dest', dest, '--receipts') == 0
    manifest = json.loads((package / 'manifest.json').read_text())
    for name, entry in manifest['files'].items():
        assert sha(dest / name) == entry['sha256']
    assert not (dest / 'export/evaluation/prepared/workers/alpha/python-packages').exists()
    assert run('status', '--dest', dest) == 0
    capsys.readouterr()
    assert run('install', '--from', package, '--dest', dest, '--receipts') == 0
    assert '0 files written' in capsys.readouterr().out
    write(dest / 'export/configs/alpha__d0__s0.yaml', 'seed: 1\n')
    assert run('status', '--dest', dest) == 1
    assert run('install', '--from', package, '--dest', dest) == 1         # kept and reported, never replaced
    assert 'content differs from the package' in capsys.readouterr().out
    assert (dest / 'export/configs/alpha__d0__s0.yaml').read_text() == 'seed: 1\n'


def test_a_damaged_archive_is_refused(tmp_path, export, capsys):
    package = build(tmp_path, export)
    archive = package / 'activebench-eval-scene-beta.tar'
    data = bytearray(archive.read_bytes())
    data[600] ^= 1
    archive.write_bytes(bytes(data))
    assert run('verify', '--from', package) == 1
    assert 'DAMAGED' in capsys.readouterr().out
    with pytest.raises(SystemExit, match='damaged archives'):
        run('install', '--from', package, '--dest', tmp_path / 'work')
    assert not (tmp_path / 'work').exists()


def test_an_archive_member_the_manifest_does_not_name_is_refused(tmp_path, export):
    package = build(tmp_path, export)
    manifest = json.loads((package / 'manifest.json').read_text())
    rogue = tmp_path / 'rogue.tar'
    with tarfile.open(rogue, 'w') as archive:
        archive.add(write(tmp_path / 'x', 'x'), arcname='export/../../escape')
    with pytest.raises(SystemExit, match='does not name'):
        installer.extract(rogue, 'activebench-eval-documents.tar', manifest, tmp_path / 'work')


def test_the_published_set_has_no_receipts_and_that_is_not_a_missing_archive(tmp_path, export, capsys):
    package, dest = build(tmp_path, export), tmp_path / 'work'
    published = tmp_path / 'published'
    published.mkdir()
    for path in package.iterdir():
        if 'receipts' not in path.name:
            os.symlink(path, published / path.name)
    assert run('verify', '--from', published) == 0
    out = capsys.readouterr().out
    assert 'not part of the published set' in out and '3 archives verified, 0 not in the source, 0 damaged' in out
    assert run('install', '--from', published, '--dest', dest, '--receipts') == 0
    out = capsys.readouterr().out
    assert 'activebench-eval-receipts.tar is not part of the published set' in out and '0 scenes withheld' in out
    assert run('status', '--dest', dest) == 0


def test_a_withheld_scene_is_reported_and_the_installed_scenes_stay_usable(tmp_path, export, capsys):
    package, dest = build(tmp_path, export), tmp_path / 'work'
    partial = tmp_path / 'partial'
    partial.mkdir()
    for path in package.iterdir():
        if 'beta' not in path.name:
            os.symlink(path, partial / path.name)
    assert run('install', '--from', partial, '--dest', dest) == 0
    out = capsys.readouterr().out
    assert 'scene withheld: beta' in out and '--prepare-references' in out and 'compare-references' in out
    assert '--without-references' in out
    assets = dest / 'export/evaluation/prepared/assets'
    original = (export / 'evaluation/prepared/assets/assets.json').read_bytes()
    catalog = json.loads((assets / 'assets.json').read_text())
    assert sorted(catalog['groups']) == ['alpha__s0'] and sorted(catalog['coverage_references']) == ['alpha']
    assert all(name.startswith(('eval/alpha__s0/', 'surface/alpha')) for name in catalog['files'])
    assert all(sha(assets / name) == value for name, value in catalog['files'].items())   # what campaign-ros checks
    assert (assets / 'assets.json.full').read_bytes() == original
    assert not (assets / 'surface/beta.npz').exists()
    assert run('status', '--dest', dest) == 0
    assert 'without beta' in capsys.readouterr().out
    # the scene's archive arrives later: the complete catalog is back, byte for byte
    assert run('install', '--from', package, '--dest', dest) == 0
    assert (assets / 'assets.json').read_bytes() == original and not (assets / 'assets.json.full').exists()
    assert (assets / 'surface/beta.npz').is_file()


def test_documents_without_references_are_an_export_to_render_again(tmp_path, export):
    package, dest = build(tmp_path, export), tmp_path / 'regenerate'
    assert run('install', '--from', package, '--dest', dest, '--without-references') == 0
    assert (dest / 'export/campaign.yaml').is_file() and (dest / 'export/configs/beta__d0__s0.yaml').is_file()
    assert (dest / 'export/evaluation/alpha/uniform.json').is_file()
    assert not (dest / 'export/evaluation/prepared').exists()


def test_check_plan_compares_a_plan_with_the_papers_identities(tmp_path, export, capsys):
    package, dest = build(tmp_path, export), tmp_path / 'work'
    assert run('install', '--from', package, '--dest', dest) == 0
    capsys.readouterr()
    assert run('check-plan', tmp_path / 'plan.json', '--dest', dest) == 0
    out = capsys.readouterr().out
    assert 'DIFFERENT' not in out and "binds to the paper's episodes, references and scoring recipe for alpha, beta" in out
    plan = json.loads((tmp_path / 'plan.json').read_text())
    # another code tree, another machine: the same export identities
    plan['cells'][0]['identity_data'] = {'source': {'src/x.py': 'other'}}
    # a plan frozen against a catalog restricted to alpha
    plan['offline_recipe']['assets']['files'] = {name: value for name, value in plan['offline_recipe']['assets']['files'].items()
                                                 if 'beta' not in name}
    plan['offline_recipe']['assets']['groups'].pop('beta__s0')
    plan['offline_recipe']['assets']['coverage_references'].pop('beta')
    plan['offline_recipe']['regional_assets'].pop('beta__s0')
    plan['cells'] = plan['cells'][:1]
    write(tmp_path / 'alpha.json', json.dumps(plan))
    assert run('check-plan', tmp_path / 'alpha.json', '--from', package) == 0
    assert 'for alpha' in capsys.readouterr().out
    plan['offline_recipe']['assets']['files']['surface/alpha.npz'] = '0' * 64       # other reference bytes
    plan['cells'][0]['config'] = {'scene': 'alpha', 'max_sim_time': 10}              # another episode
    write(tmp_path / 'other.json', json.dumps(plan))
    assert run('check-plan', tmp_path / 'other.json', '--from', package) == 1
    out = capsys.readouterr().out
    assert 'alpha: cube references' in out and 'alpha__d0__s0: frozen episode' in out and out.count('DIFFERENT') == 2
    plan['offline_recipe']['assets']['recipe']['editor_project_sha256'] = 'b' * 64
    write(tmp_path / 'foreign.json', json.dumps(plan))
    assert run('check-plan', tmp_path / 'foreign.json', '--from', package) == 1
    assert "none of the paper's exports" in capsys.readouterr().out


def test_compare_references_and_check_inputs(tmp_path, export, capsys):
    package, dest = build(tmp_path, export), tmp_path / 'work'
    assert run('install', '--from', package, '--dest', dest) == 0
    capsys.readouterr()
    assert run('compare-references', '--dest', dest, '--prepared', export) == 0
    assert '5 files identical' in capsys.readouterr().out
    write(export / 'evaluation/prepared/assets/eval/beta__s0/gt/eval_0000.png', b'rendered on another GPU')
    assert run('compare-references', '--from', package, '--prepared', export) == 1
    out = capsys.readouterr().out
    assert 'beta' in out and '1 different' in out and 'same cameras' in out
    assert run('check-inputs', '--dest', dest) == 1                # /data/alpha.glb does not exist here
    assert '0 identical, 2 absent' in capsys.readouterr().out


def no_token_lookup():
    raise AssertionError('a token was looked up for an address that is not the Hub')


def test_the_package_installs_from_a_base_url(tmp_path, export, capsys, monkeypatch):
    """Served from this machine's loopback interface: the archives are fetched into the cache, verified and
    installed; an archive the server does not hold is a withheld scene; a damaged cached archive is fetched again.
    The address is not the Hub: no token is looked up for it."""
    monkeypatch.setattr(installer, 'hub_token', no_token_lookup)
    package, dest, cache = build(tmp_path, export), tmp_path / 'work', tmp_path / 'cache'
    served = tmp_path / 'served'
    served.mkdir()
    for path in package.iterdir():
        if 'beta' not in path.name:
            os.symlink(path, served / path.name)
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *arguments):
            pass

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Quiet, directory=str(served)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = 'http://127.0.0.1:%d/' % server.server_address[1]
        assert run('verify', '--from', url, '--cache', cache) == 0
        assert 'scene withheld: beta' in capsys.readouterr().out
        archive = cache / 'activebench-eval-scene-alpha.tar'
        archive.write_bytes(b'truncated')
        assert run('install', '--from', url, '--cache', cache, '--dest', dest) == 0
        manifest = json.loads((package / 'manifest.json').read_text())
        assert sha(archive) == next(row['sha256'] for row in manifest['archives'] if row['name'] == archive.name)
        assert sha(dest / 'export/evaluation/prepared/assets/surface/alpha.npz') == \
            manifest['files']['export/evaluation/prepared/assets/surface/alpha.npz']['sha256']
        assert not (dest / 'export/evaluation/prepared/assets/surface/beta.npz').exists()
        assert not list(cache.glob('*.part'))
    finally:
        server.shutdown()
        server.server_close()
    with pytest.raises(SystemExit, match='cannot be reached'):
        run('verify', '--from', url, '--cache', tmp_path / 'cache2')


def serve(handler):
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def gated(tmp_path, export, monkeypatch):
    """Two servers on the loopback interface, standing in for a gated repository. The first plays the Hub: it
    answers 401 without a token, 403 to the token of an account that has not accepted the terms, and otherwise
    redirects an archive to the second server (the storage host, another origin) and the manifest to another path
    of its own. Both record the Authorization header of every request. No real token is read anywhere."""
    package = build(tmp_path, export)
    seen = {'hub': [], 'storage': []}
    expected = secrets.token_urlsafe(24)

    def send(handler, code, data=b'', location=None):
        handler.send_response(code)
        if location:
            handler.send_header('Location', location)
        handler.send_header('Content-Length', str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    class Storage(http.server.BaseHTTPRequestHandler):
        def log_message(self, *arguments):
            pass

        def do_GET(self):
            seen['storage'].append((self.path, self.headers.get('Authorization')))
            send(self, 200, (package / self.path.split('?')[0].lstrip('/')).read_bytes())

    storage = serve(Storage)

    class Hub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *arguments):
            pass

        def do_GET(self):
            header = self.headers.get('Authorization')
            seen['hub'].append((self.path, header))
            name = self.path.rsplit('/', 1)[1]
            if header is None:
                send(self, 401)
            elif header != 'Bearer ' + expected:
                send(self, 403)
            elif not (package / name).is_file():
                send(self, 404)
            elif self.path.startswith('/cache/'):
                send(self, 200, (package / name).read_bytes())
            elif name.endswith('.tar'):
                send(self, 302, location='http://127.0.0.1:%d/%s?signature=x' % (storage.server_address[1], name))
            else:
                send(self, 302, location='/cache/' + name)

    hub = serve(Hub)
    monkeypatch.setattr(installer, 'HUB_ORIGIN', 'http://127.0.0.1:%d' % hub.server_address[1])
    monkeypatch.delenv('HF_TOKEN', raising=False)
    yield types.SimpleNamespace(url=installer.HUB_ORIGIN + '/datasets/someone/package/resolve/abc/',
                                seen=seen, access_value=expected,
                                package=package)
    for server in (hub, storage):
        server.shutdown()
        server.server_close()


def test_the_token_goes_to_the_hub_and_never_to_the_storage_host(tmp_path, gated, capsys, monkeypatch):
    token = gated.access_value
    monkeypatch.setattr(installer, 'hub_token', lambda: token)
    assert run('verify', '--from', gated.url, '--cache', tmp_path / 'cache') == 0
    assert run('install', '--from', gated.url, '--cache', tmp_path / 'cache', '--dest', tmp_path / 'work') == 0
    manifest = json.loads((gated.package / 'manifest.json').read_text())
    assert sha(tmp_path / 'work/export/evaluation/prepared/assets/surface/beta.npz') == \
        manifest['files']['export/evaluation/prepared/assets/surface/beta.npz']['sha256']
    # every archive came from the storage host, and no request there carried the token
    assert len({path for path, _ in gated.seen['storage']}) == 4
    assert all(header is None for _, header in gated.seen['storage'])
    # every request to the Hub carried it, also the one a redirect within the Hub led to
    assert all(header == 'Bearer ' + token for _, header in gated.seen['hub'])
    assert any(path.startswith('/cache/') for path, _ in gated.seen['hub'])
    output = capsys.readouterr()
    assert token not in output.out and token not in output.err


def test_without_a_token_or_without_acceptance_the_installer_says_what_to_do(tmp_path, gated, capsys, monkeypatch):
    page = installer.HUB_ORIGIN + '/datasets/someone/package'
    monkeypatch.setattr(installer, 'hub_token', lambda: None)
    with pytest.raises(SystemExit) as stop:
        run('verify', '--from', gated.url, '--cache', tmp_path / 'cache')
    message = str(stop.value)
    assert 'open %s, log in and accept the terms' % page in message and '/resolve/' not in message
    assert installer.TOKENS_PAGE in message and 'export HF_TOKEN=' in message and 'run this command again' in message
    assert gated.seen['hub'] == [('/datasets/someone/package/resolve/abc/manifest.json', None)]
    # a token of an account that has not accepted the terms
    monkeypatch.setattr(installer, 'hub_token', lambda: 'hf_not_accepted_test_token')
    with pytest.raises(SystemExit) as stop:
        run('install', '--from', gated.url, '--cache', tmp_path / 'cache', '--dest', tmp_path / 'work')
    message = str(stop.value)
    assert 'Open %s with that account and accept the terms' % page in message and 'answered 403' in message
    assert 'hf_not_accepted_test_token' not in message and not (tmp_path / 'work').exists()
    assert not gated.seen['storage'] and not list((tmp_path / 'cache').glob('*'))
    output = capsys.readouterr()
    assert 'hf_not_accepted_test_token' not in output.out + output.err
    # the real address: the page of the dataset, not the file's address
    real = installer.access_message(installer.PACKAGE_URL.rstrip('/').replace('https://huggingface.co', installer.HUB_ORIGIN),
                                    401, False)
    assert '/datasets/StevenLKK/activebench-eval, log in and accept the terms' in real
    assert 'mistyped, expired or revoked' in installer.access_message(gated.url, 401, True)


def test_the_token_is_the_environments_or_the_stored_login_and_only_for_the_hub(tmp_path, monkeypatch):
    monkeypatch.setenv('HF_TOKEN', '  hf_from_the_environment \n')
    assert installer.hub_token() == 'hf_from_the_environment'
    monkeypatch.delenv('HF_TOKEN')
    monkeypatch.setitem(sys.modules, 'huggingface_hub', None)              # the library is not installed
    assert installer.hub_token() is None
    monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(get_token=lambda: 'hf_stored_login'))
    assert installer.hub_token() == 'hf_stored_login'
    # the header is added for the Hub's origin only: same host over http, another port, another host get none
    assert installer.HUB_ORIGIN == 'https://huggingface.co'
    seen = []
    monkeypatch.setattr(urllib.request.OpenerDirector, 'open',
                        lambda self, request, timeout=None: seen.append(dict(request.unredirected_hdrs)))
    for url in ('https://huggingface.co/datasets/a/b/resolve/main/manifest.json', 'http://huggingface.co/x',
                'https://huggingface.co:8443/x', 'https://huggingface.co.example.org/x', 'https://cas-bridge.xethub.hf.co/x'):
        installer.open_url(url, 'hf_some_token')
    assert seen == [{'Authorization': 'Bearer hf_some_token'}, {}, {}, {}, {}]
    # a redirect: the token is dropped unless the new address is on the Hub's origin again
    redirects = installer.HubRedirects('hf_some_token')
    first = urllib.request.Request('https://huggingface.co/datasets/a/b/resolve/main/x.tar', headers={'Authorization': 'leak'})
    away = redirects.redirect_request(first, None, 302, 'Found', {}, 'https://cas-bridge.xethub.hf.co/x.tar?signed=1')
    assert not away.has_header('Authorization') and away.unredirected_hdrs == {} and away.headers == {}
    within = redirects.redirect_request(first, None, 307, 'Temporary Redirect', {}, 'https://huggingface.co/api/resolve-cache/x')
    assert within.unredirected_hdrs == {'Authorization': 'Bearer hf_some_token'} and within.headers == {}


def test_the_published_address_is_one_pinned_revision_of_the_dataset_repository(tmp_path):
    """Nothing is fetched here. The default source is the repository the builder names, at a full commit id, so
    that the bytes behind the address cannot change; a URL source needs a cache directory."""
    match = re.fullmatch(r'(https://huggingface\.co/datasets/[^/]+/[^/]+)/resolve/[0-9a-f]{40}/', installer.PACKAGE_URL)
    assert match and match.group(1) == builder.PUBLISHED_AT
    source = installer.Source(None, tmp_path / 'cache')
    assert source.remote and source.location + '/' == installer.PACKAGE_URL
    with pytest.raises(SystemExit, match='--cache'):
        installer.Source(None, None)
    with pytest.raises(SystemExit, match='--cache'):
        installer.Source('https://example.invalid/package', None)
    assert not installer.Source(tmp_path, None).remote
