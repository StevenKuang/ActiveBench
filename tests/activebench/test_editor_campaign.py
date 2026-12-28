"""CPU reproduction/export contracts, with explicitly synthetic worker results."""
import copy
import json
from pathlib import Path
import sys

import pytest
import yaml

from activebench.configuration import digest, file_digest, input_file_hashes, reference_scene, write_json
from activebench.editor import campaign as cli
from activebench.editor.document import new_project, export_project


@pytest.fixture
def exported(tmp_path, monkeypatch):
    import activebench.realtime_campaign
    monkeypatch.setattr(activebench.realtime_campaign, 'source_identity', lambda: {'CPU fixture': 'source'})
    monkeypatch.setattr(cli, '_requirements', lambda export: None)
    # The real probe runs in its own tests; these fixtures stand in for a torch+CUDA reference interpreter.
    monkeypatch.setattr(cli, '_probe_reference_interpreter', _probe_ok)
    configs = []
    for sid in ('room', 'other'):
        asset = tmp_path / (sid + '.glb')
        asset.write_bytes(('CPU synthetic scene ' + sid).encode())
        configs.append(dict(habitat=dict(scene_path=str(asset), width=16, height=16, hfov=75),
            start_pose=[0,1,0,0,0], seed=0, trajectory_seed=0, distractors=[], humans=[],
            campaign=dict(scene=sid, difficulty='d0', protocol='cpu'),
            episode=dict(clock_mode='realtime_wall_v1', max_sim_time=2, capture_cost=0)))
    project = new_project(configs, name='reproduction-test')
    export_project(project, tmp_path/'export')
    return cli.load_export(tmp_path/'export'/'campaign.yaml')


def _proof_worker(request, directory, interpreter, timeout):
    directory.mkdir(parents=True)
    write_json(directory/'request.json', request)
    write_json(directory/'result.json', dict(ok=True, result=dict(valid=True, status='passed')))
    write_json(directory/'process.json', dict(returncode=0, remaining_owned_pids=[]))
    return dict(valid=True, status='passed')


def _inputs(export):
    interpreters = {sid: sys.executable for sid in export['configs']}
    return cli._binding(export, interpreters), interpreters


def _probe_ok(interpreter, timeout=600):
    """Synthetic probe of a reference interpreter that has torch with CUDA."""
    return dict(ok=True, problems=[], python=interpreter, torch='synthetic', cuda=True)


def test_export_roster_and_direct_dependencies_are_verified(exported):
    assert set(exported['configs']) == {'room','other'}
    assert all(set(group) == {'d0','d1','d2','d3'} for group in exported['configs'].values())
    assert len(list((exported['root']/'configs').glob('*.yaml'))) == 8
    assert exported['external_missing'] == []
    before = digest(exported['configs'])
    assert digest(cli.load_export(exported['root']/'campaign.yaml')['configs']) == before


@pytest.mark.parametrize('target', ['config','project','external','extra_config'])
def test_changed_or_unindexed_input_is_rejected(exported, target):
    root = exported['root']
    if target == 'config':
        path = next((root/'configs').glob('*.yaml'))
        path.write_text(path.read_text() + '\nchanged: true\n')
    elif target == 'project':
        path = root/'provenance'/'project.yaml'
        path.write_text(path.read_text() + '\nchanged: true\n')
    elif target == 'external':
        path = Path(exported['configs']['room']['d0']['habitat']['scene_path'])
        path.write_bytes(b'changed bytes')
    else:
        (root/'configs'/'unmanifested.yaml').write_text('extra: true\n')
    with pytest.raises(ValueError, match='changed|exact exported roster'):
        cli.load_export(root/'campaign.yaml')


def test_manifest_paths_cannot_escape_export(exported):
    path = exported['root']/'provenance'/'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['files']['../../outside'] = '0'*64
    write_json(path, manifest)
    with pytest.raises(ValueError, match='escapes'):
        cli.load_export(exported['root']/'campaign.yaml')


def test_pending_inspection_does_not_start_workers_or_methods(exported, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail('inspection must never launch GPU/native work')
    monkeypatch.setattr(cli, '_worker', forbidden)
    assert cli.main(['--campaign', str(exported['root']/'campaign.yaml')]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state['validation'] == state['references'] == 'pending'
    assert state['execution_started'] is False
    assert not (exported['root']/'runs').exists()


def test_validate_passes_exact_exported_configs_to_serial_worker_and_reuses_proof(exported, monkeypatch):
    binding, interpreters = _inputs(exported)
    original = copy.deepcopy(exported['configs'])
    calls = []
    def worker(request, directory, interpreter, timeout):
        calls.append((request, interpreter))
        assert request['operation'] == 'validate_export'
        assert request['compiled_configs_by_scene'] == original
        return _proof_worker(request, directory, interpreter, timeout)
    monkeypatch.setattr(cli, '_worker', worker)
    result = cli.validate_export(exported, binding, interpreters, 1)
    assert result['complete'] is True and len(result['rows']) == 8 and len(calls) == 8
    assert cli.validate_export(exported, binding, interpreters, 1) == result
    assert len(calls) == 8
    first = next(iter(result['files']))
    (exported['root']/'provenance'/'startup-validation'/first).write_text('corrupt')
    with pytest.raises(ValueError, match='proof changed'):
        cli.validate_export(exported, binding, interpreters, 1)


def test_start_failure_is_preserved_and_stops_later_validation(exported, monkeypatch):
    binding, interpreters = _inputs(exported)
    def unsafe(request, directory, interpreter, timeout):
        _proof_worker(request, directory, interpreter, timeout)
        return dict(valid=False, status='failed', contacts=[dict(actor='human', time=0)])
    monkeypatch.setattr(cli, '_worker', unsafe)
    with pytest.raises(ValueError, match='unsafe or unknown'):
        cli.validate_export(exported, binding, interpreters, 1)
    proof = json.loads((exported['root']/'provenance'/'startup-validation'/'status.json').read_text())
    assert proof['complete'] is False and len(proof['rows']) == 1
    assert proof['rows'][0]['result']['contacts'][0]['time'] == 0


def _coverage_worker(request, directory, interpreter, timeout):
    """A synthetic prepare_coverage_reference destination (bytes and record), not a rendering qualification."""
    _proof_worker(request, directory, interpreter, timeout)
    assert request['operation'] == 'prepare_coverage_reference'
    destination = Path(request['destination'])
    sid, configs = next(iter(request['compiled_configs_by_scene'].items()))
    name = configs['d0']['campaign']['scene']
    (destination/'surface').mkdir(parents=True)
    surface = destination/'surface'/(name+'.npz')
    surface.write_bytes(b'CPU synthetic surface ' + name.encode())
    entries = dict()
    entries[name] = dict(policy='coverage_reference_v2_shell_policy_v1', reference_version='flyable_consistent_v2',
                         recipe=request['coverage_reference_recipe'], shell_aabb=None, declared_default=None,
                         file_sha256=file_digest(surface), built_by=interpreter)
    record = dict(schema='activebench_editor_coverage_references_v1', complete=True,
                  coverage_reference_policy='coverage_reference_v2_shell_policy_v1',
                  recipe=request['coverage_reference_recipe'], coverage_references=entries)
    write_json(destination/'coverage_references.json', record)
    return record


def _reference_worker(request, directory, interpreter, timeout):
    """Minimal byte-valid reference manifests, not a rendering qualification."""
    if request['operation'] == 'prepare_coverage_reference':
        return _coverage_worker(request, directory, interpreter, timeout)
    _proof_worker(request, directory, interpreter, timeout)
    assert request['operation'] == 'prepare_export_references'
    destination = Path(request['destination'])
    sid, configs = next(iter(request['compiled_configs_by_scene'].items()))
    group = sid + '__s0'
    assets, regional = destination/'assets', destination/'regional'/group
    (assets/'surface').mkdir(parents=True)
    (assets/'eval'/group).mkdir(parents=True)
    write_json(assets/'eval'/group/'transforms_eval_shared.json', dict(frames=[]))
    name = configs['d0']['campaign']['scene']
    surface = assets/'surface'/(sid+'.npz')
    if 'coverage_references' in request:          # built under the reference interpreter; it moves in unchanged
        built = Path(request['coverage_references'])
        (built/'surface'/(name+'.npz')).rename(surface)
        entries = json.loads((built/'coverage_references.json').read_text())['coverage_references']
    else:                                         # historical surface_grid_v1, rendered by the simulator itself
        surface.write_bytes(b'CPU synthetic surface')
        entries = dict()
        entries[name] = dict(reference_version='surface_grid_v1', recipe=request['coverage_reference_recipe'],
                             shell_aabb=None, file_sha256=file_digest(surface))
    record = dict(schema_version=1, groups={group: dict(scene_identity=digest(reference_scene(configs['d0'])),
        scene_files=input_file_hashes(dict(configs['d0'], distractors=[],humans=[])))},
        coverage_reference_policy='coverage_reference_v2_shell_policy_v1', coverage_references=entries)
    record['files'] = {str(p.relative_to(assets)):file_digest(p) for p in assets.rglob('*') if p.is_file()}
    write_json(assets/'assets.json', record)
    regional.mkdir(parents=True)
    write_json(regional/'meta.json', dict(class_counts={d:dict(severe=1,clean=1) for d in ('d1','d2','d3')}))
    write_json(regional/'transforms_eval_shared.json', dict(frames=[]))
    regional_record = dict(schema_version=1,protocol='severe-clean-editor-v1', configs=configs,
        config_digests={d:digest(p) for d,p in configs.items()},
        input_files={d:input_file_hashes(p) for d,p in configs.items()}, recipe=dict(synthetic=True))
    regional_record['files'] = {str(p.relative_to(regional)):file_digest(p) for p in regional.rglob('*') if p.is_file()}
    write_json(regional/'assets.json', regional_record)
    return dict(complete=True, assets_dir=str(assets), regional_dir=str(regional.parent))


def test_prepare_uses_exact_configs_per_interpreter_and_moves_once(exported, monkeypatch):
    binding, interpreters = _inputs(exported)
    calls = []
    def worker(request, directory, interpreter, timeout):
        sid = next(iter(request['compiled_configs_by_scene']))
        assert request['compiled_configs_by_scene'][sid] == exported['configs'][sid]
        assert [s['id'] for s in request['project']['scenes'] if s['enabled']] == [sid]
        calls.append(sid)
        return _reference_worker(request, directory, interpreter, timeout)
    monkeypatch.setattr(cli, '_worker', worker)
    prepared = cli.prepare_references(exported, binding, interpreters, 1)
    # Per scene one coverage reference worker, then one simulator worker.
    assert prepared['complete'] is True and calls == ['room', 'room', 'other', 'other']
    assert len(prepared['relocations']) == 6
    for relocation in prepared['relocations']:
        assert not Path(relocation['source']).exists()
        assert Path(relocation['destination']).exists()
    assert cli.prepare_references(exported, binding, interpreters, 1) == prepared
    assert len(calls) == 4   # the prepared root is reused; no worker starts
    assert digest(cli.load_export(exported['root']/'campaign.yaml')['configs']) == digest(exported['configs'])


def test_references_without_the_coverage_reference_policy_are_refused(exported, monkeypatch):
    """A worker (or a prepared root) from before the policy records no reference_version: v1."""
    binding, interpreters = _inputs(exported)
    def pre_policy(request, directory, interpreter, timeout):
        result = _reference_worker(request, directory, interpreter, timeout)
        if request['operation'] != 'prepare_export_references':
            return result
        path = Path(request['destination'])/'assets'/'assets.json'
        record = json.loads(path.read_text())
        del record['coverage_reference_policy'], record['coverage_references']
        path.write_text(json.dumps(record))
        return result
    monkeypatch.setattr(cli, '_worker', pre_policy)
    with pytest.raises(ValueError, match='another coverage reference policy'):
        cli.prepare_references(exported, binding, interpreters, 1)
    receipt = json.loads((exported['root']/'evaluation'/'prepared'/'preparation.json').read_text())
    assert receipt['complete'] is False
    with pytest.raises(ValueError, match='unknown coverage reference recipe'):
        cli.prepare_references(exported, binding, interpreters, 1, 'v3')


def test_prepared_root_from_before_the_policy_needs_the_historical_recipe(exported, monkeypatch):
    from activebench.configuration import digest as manifest_digest
    binding, interpreters = _inputs(exported)
    monkeypatch.setattr(cli, '_worker', _reference_worker)
    prepared = cli.prepare_references(exported, binding, interpreters, 1)
    root = exported['root']/'evaluation'/'prepared'
    record = json.loads((root/'assets'/'assets.json').read_text())
    del record['coverage_reference_policy'], record['coverage_references']
    write_json(root/'assets'/'assets.json', record)               # the shape of an editor root prepared before the fix
    receipt = json.loads((root/'preparation.json').read_text())
    receipt['assets_sha256'] = manifest_digest(record)
    write_json(root/'preparation.json', receipt)
    with pytest.raises(ValueError, match='surface_grid_v1'):
        cli.prepare_references(exported, binding, interpreters, 1)
    with pytest.raises(ValueError, match='not the requested historical recipe flyable_consistent_v2'):
        cli.prepare_references(exported, binding, interpreters, 1, 'flyable_consistent_v2')
    assert cli.prepare_references(exported, binding, interpreters, 1, 'surface_grid_v1')['complete'] is True
    assert prepared['complete'] is True


def test_execute_requires_references_and_never_launches_acquisition_early(exported, monkeypatch):
    import activebench.realtime_campaign
    monkeypatch.setattr(cli, '_worker', _proof_worker)
    monkeypatch.setattr(activebench.realtime_campaign, 'main', lambda args: pytest.fail('no references: no acquisition'))
    with pytest.raises(SystemExit) as exc:
        cli.main(['--campaign',str(exported['root']/'campaign.yaml'),'--habitat-python',sys.executable,'--execute'])
    assert exc.value.code == 2


@pytest.mark.parametrize('explicit_destination', [False, True])
def test_prepared_both_catalogs_dispatch_to_public_ros_runner(exported, monkeypatch, explicit_destination, tmp_path):
    import activebench.realtime_campaign
    binding, interpreters = _inputs(exported)
    monkeypatch.setattr(cli, '_worker', _reference_worker)
    cli.prepare_references(exported, binding, interpreters, 1)
    calls = []
    monkeypatch.setattr(activebench.realtime_campaign, 'main', lambda args: calls.append(args) or 0)
    command = ['--campaign',str(exported['root']/'campaign.yaml'),'--habitat-python',sys.executable]
    destination = tmp_path/'new-campaign/results' if explicit_destination else exported['root']/'results'
    if explicit_destination:
        command += ['--out-dir', str(destination)]
    assert cli.main(command) == 0
    args = calls[0]
    assert args[args.index('--configs-dir')+1] == str(exported['root']/'configs')
    assert args[args.index('--assets-dir')+1] == str(exported['root']/'evaluation'/'prepared'/'assets')
    assert args[args.index('--regional-dir')+1] == str(exported['root']/'evaluation'/'prepared'/'regional')
    assert args[args.index('--offline-backend')+1] == 'gsplat'
    assert args[args.index('--native-deadline-policy')+1] == 'final_gaussian_v1'
    assert Path(args[args.index('--out-dir')+1]) == destination.absolute()
    assert '--execute' not in args


def test_partial_reference_failure_is_preserved_without_automatic_retry(exported, monkeypatch):
    binding, interpreters = _inputs(exported)
    def failed(*args):
        raise RuntimeError('synthetic render failure')
    monkeypatch.setattr(cli,'_worker',failed)
    with pytest.raises(RuntimeError,match='synthetic'):
        cli.prepare_references(exported,binding,interpreters,1)
    receipt = json.loads((exported['root']/'evaluation'/'prepared'/'preparation.json').read_text())
    assert receipt['complete'] is False and 'synthetic' in receipt['failure']
    with pytest.raises(ValueError,match='incomplete'):
        cli.prepare_references(exported,binding,interpreters,1)


def test_gaussian_interpreter_selection_and_explicit_override(exported, monkeypatch, tmp_path):
    config = copy.deepcopy(exported['configs']['room']['d0'])
    gs = tmp_path/'stage.gs.ply'
    gs.write_bytes(b'CPU synthetic GS asset')
    config['habitat']['scene_path'] = str(gs)
    project = new_project([config], name='gs-test')
    export_project(project, tmp_path/'gs-export')
    observed = []
    monkeypatch.setattr(cli, '_binding', lambda export, interpreters: observed.append(interpreters) or {})
    args = ['--campaign',str(tmp_path/'gs-export'/'campaign.yaml'), '--habitat-python',sys.executable,
            '--gs-python','/bin/sh']
    assert cli.main(args) == 0
    assert observed[-1] == {'room':'/bin/sh'}
    assert cli.main(args + ['--habitat-python-by-scene',json.dumps({'room':sys.executable})]) == 0
    assert observed[-1] == {'room':sys.executable}


# --- The coverage reference interpreter (torch with CUDA) and the declared default set ----------------------------

def test_coverage_reference_builds_under_the_reference_interpreter_and_moves_in(exported, monkeypatch):
    """The flyable build needs torch with CUDA, which the mesh simulator venv lacks: it runs under its own interpreter."""
    binding, interpreters = _inputs(exported)
    calls = []
    def worker(request, directory, interpreter, timeout):
        calls.append((request['operation'], next(iter(request['compiled_configs_by_scene'])), interpreter))
        if request['operation'] == 'prepare_export_references':
            assert Path(request['coverage_references']).parent.parent.name == 'reference-workers'
        return _reference_worker(request, directory, interpreter, timeout)
    monkeypatch.setattr(cli, '_worker', worker)
    reference = '/bin/sh'                       # an existing file; the probe is synthetic in this fixture
    prepared = cli.prepare_references(exported, binding, interpreters, 1,
                                      reference_interpreters=dict.fromkeys(exported['configs'], reference))
    assert calls == [('prepare_coverage_reference', 'room', reference),
                     ('prepare_export_references', 'room', sys.executable),
                     ('prepare_coverage_reference', 'other', reference),
                     ('prepare_export_references', 'other', sys.executable)]
    root = exported['root']/'evaluation'/'prepared'
    record = json.loads((root/'assets'/'assets.json').read_text())
    for sid in ('room', 'other'):
        entry = record['coverage_references'][sid]
        assert entry['built_by'] == reference
        assert entry['file_sha256'] == file_digest(root/'assets'/'surface'/(sid + '.npz'))
        assert not (root/'reference-workers'/sid/'coverage'/'surface'/(sid + '.npz')).exists()   # moved, not copied
        assert prepared['reference_interpreters'][sid]['entry'] == reference
        assert prepared['reference_interpreters'][sid]['probe']['ok'] is True
    assert cli._scene_ids(prepared['reference_workers']) == set(('room', 'other'))
    assert prepared['binding'] == binding       # provenance only: the acquisition binding is unchanged
    assert cli.prepare_references(exported, binding, interpreters, 1) == prepared
    assert len(calls) == 4


def test_reference_interpreter_without_torch_is_refused_before_any_work(exported, monkeypatch):
    binding, interpreters = _inputs(exported)
    monkeypatch.setattr(cli, '_worker', lambda *args: pytest.fail('no worker may start before the probe passes'))
    monkeypatch.setattr(cli, '_probe_reference_interpreter', lambda interpreter, timeout=600: dict(
        ok=False, python=interpreter, problems=['torch is not importable (ModuleNotFoundError)']))
    with pytest.raises(ValueError, match='reference-python.*cannot build the reference of room: torch is not importable'):
        cli.prepare_references(exported, binding, interpreters, 1)
    assert not (exported['root']/'evaluation'/'prepared').exists()      # nothing created: a corrected run starts fresh
    # The historical grid recipe renders with the acquisition simulator only and needs no torch: no probe.
    operations = []
    def worker(request, *args):
        operations.append(request['operation'])
        return _reference_worker(request, *args)
    monkeypatch.setattr(cli, '_worker', worker)
    assert cli.prepare_references(exported, binding, interpreters, 1, 'surface_grid_v1')['complete'] is True
    assert operations == ['prepare_export_references', 'prepare_export_references']


def test_scene_that_cannot_reproduce_its_declared_default_is_refused_before_any_work(exported, monkeypatch):
    from activebench.eval import coverage_reference as policy
    binding, interpreters = _inputs(exported)
    clean = exported['configs']['room']['d0']
    declared = dict(reference_version='flyable_consistent_v2', shell_aabb=None, points=1, file_sha256='f' * 64,
                    arrays_sha256='a' * 64, inputs=dict(scene_sha256=file_digest(clean['habitat']['scene_path']),
                                                        proxy_sha256='b' * 64, start=[0.0, 1.0, 0.0]))
    monkeypatch.setitem(policy.DEFAULT_REFERENCES, 'room', declared)
    monkeypatch.setattr(cli, '_worker', lambda *args: pytest.fail('no worker may start'))
    with pytest.raises(ValueError, match='room: the coverage reference policy cannot reproduce .*proxy_sha256 None'):
        cli.prepare_references(exported, binding, interpreters, 1)
    assert not (exported['root']/'evaluation'/'prepared').exists()


MESH_PYTHON = Path.home()/'.venvs'/'habitat-ros312'/'bin'/'python'


@pytest.mark.skipif(not MESH_PYTHON.is_file(), reason='no habitat-ros312 venv on this machine')
def test_real_probe_imports_the_builder_under_the_mesh_venv_and_finds_no_torch():
    """The default mesh simulator interpreter imports Habitat and the real builder path but has no torch."""
    found = cli._probe_reference_interpreter(str(MESH_PYTHON))
    assert found['ok'] is False and found['python'].endswith('python')
    assert any('torch is not importable' in problem for problem in found['problems'])
    assert not any('does not import' in problem for problem in found['problems'])


def test_real_probe_reports_an_interpreter_that_does_not_run(tmp_path):
    found = cli._probe_reference_interpreter(str(tmp_path/'missing'/'python'))
    assert found['ok'] is False and 'did not run' in found['problems'][0]


def test_cli_reference_python_reaches_preparation_but_not_the_binding(exported, monkeypatch):
    observed = []
    def prepare(export, binding, interpreters, timeout, recipe, reference_interpreters=None):
        observed.append((interpreters, reference_interpreters, binding))
    monkeypatch.setattr(cli, 'prepare_references', prepare)
    command = ['--campaign', str(exported['root']/'campaign.yaml'), '--habitat-python', sys.executable,
               '--prepare-references']
    assert cli.main(command + ['--reference-python', '/bin/sh']) == 0
    interpreters, references, binding = observed[-1]
    assert references == dict.fromkeys(('room', 'other'), '/bin/sh')
    assert interpreters == dict.fromkeys(('room', 'other'), sys.executable)
    assert binding['simulators']['room']['entry'] == sys.executable
    assert cli.main(command) == 0 and observed[-1][1] is None and observed[-1][2] == binding
