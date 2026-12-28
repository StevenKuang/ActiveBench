"""Verify, prepare and run an immutable campaign exported by the GUI.

Examples::

    campaign-editor campaign --campaign export/campaign.yaml
    campaign-editor campaign --campaign export/campaign.yaml --validate
    campaign-editor campaign --campaign export/campaign.yaml --prepare-references --gs-python GS_PY --reference-python GS_PY
    campaign-editor campaign --campaign export/campaign.yaml --execute

The first command only inspects state. Preparation uses serial isolated Habitat
workers and the exported camera poses and trajectory paths, without recompiling
them. The coverage reference of each scene is built first, under --reference-python
(a Habitat interpreter with torch and CUDA, such as the Habitat-GS environment;
default: the simulator interpreter of the scene, probed before any work).
Execution requires a matching startup proof and both immutable catalogs.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import uuid

import yaml

from activebench.configuration import digest, file_digest, write_json, cell_identity
from campaign_editor.backends.activebench.document import load_project, collision_requirements
from campaign_editor.paths import local_path


def _inside(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError('export paths must be relative strings')
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('export path escapes its root: ' + relative)
    return path


def load_export(campaign):
    """Verify every frozen file and external byte identity before reading state."""
    path = Path(campaign).expanduser().absolute()
    root = path.parent
    recipe = yaml.safe_load(path.read_text())
    if not isinstance(recipe, dict) or recipe.get('schema') != 'activebench_editor_campaign_v1':
        raise ValueError('unsupported exported campaign schema')
    manifest_path = _inside(root, recipe.get('manifest'))
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != 'activebench_editor_export_manifest_v1':
        raise ValueError('unsupported exported manifest schema')
    if _inside(root, manifest.get('campaign')) != path.resolve():
        raise ValueError('campaign and manifest entry paths disagree')
    for relative, expected in manifest['files'].items():
        frozen = _inside(root, relative)
        if not frozen.is_file() or file_digest(frozen) != expected:
            raise ValueError('frozen export file changed: ' + relative)
    for relative in (manifest['campaign'], recipe['project']):
        if relative not in manifest['files']:
            raise ValueError('manifest omits required export file: ' + relative)
    project = load_project(_inside(root, recipe['project']))
    if digest(project) != manifest.get('project_sha256'):
        raise ValueError('project identity differs from the export manifest')
    for key in ('name', 'seed', 'trajectory_seed', 'budget_seconds', 'methods'):
        if recipe.get(key) != project.get(key):
            raise ValueError('campaign recipe differs from its project: ' + key)
    if recipe.get('configs') != manifest.get('configs') or recipe.get('evaluation') != manifest.get('evaluation'):
        raise ValueError('campaign config/evaluation indexes disagree with the manifest')
    enabled = {s['id']: s for s in project['scenes'] if s['enabled']}
    if recipe['evaluation'] != {sid: scene['evaluation'] for sid, scene in enabled.items()}:
        raise ValueError('evaluation cameras disagree with the saved project')
    configs = {sid: {} for sid in enabled}
    for entry in recipe['configs']:
        sid, difficulty = entry['scene_id'], entry['difficulty']
        if sid not in configs or difficulty in configs[sid] or entry['path'] not in manifest['files']:
            raise ValueError('duplicate, unknown or unmanifested compiled config')
        frozen = _inside(root, entry['path'])
        payload = yaml.safe_load(frozen.read_text())
        scene_name, condition, seed = cell_identity(payload)
        if (scene_name, condition, seed) != (sid, difficulty, project['seed']):
            raise ValueError('compiled scene identity differs from export index')
        if payload.get('editor', {}).get('project_sha256') != digest(project):
            raise ValueError('compiled config is not bound to the exported project')
        configs[sid][difficulty] = payload
    if not configs or any(set(group) != {'d0','d1','d2','d3'} for group in configs.values()):
        raise ValueError('export must contain all four conditions for every enabled scene')
    expected_files = {_inside(root, entry['path']) for entry in recipe['configs']}
    actual_files = {p.resolve() for p in (root / 'configs').glob('*.yaml')}
    if actual_files != expected_files:
        raise ValueError('public configs directory differs from the exact exported roster')
    missing = []
    for name, identity in manifest['external_asset_identities'].items():
        asset = local_path(name)  # portable ${VAR} identity keys name this machine's files
        if identity.get('missing'):
            missing.append(name)
        elif (not asset.is_file() or asset.stat().st_size != identity['bytes'] or
              file_digest(asset) != identity['sha256']):
            raise ValueError('external simulator asset changed: ' + name)
    return dict(root=root, recipe=recipe, project=project, configs=configs,
        manifest_sha256=file_digest(manifest_path), external_missing=missing)


def _selected(export):
    # Reference validation uses ${VAR}-expanded payloads, as campaign-ros (load_yaml) does.
    from campaign_editor.backends.activebench.evaluation import expanded_configs
    return [(sid+'__'+difficulty+'__s'+str(export['project']['seed']), Path('frozen.yaml'), payload)
        for sid, configs in expanded_configs(export['configs']).items() for difficulty, payload in configs.items()]


def _binding(export, interpreters):
    from activebench.realtime_campaign import source_identity
    return dict(export_manifest_sha256=export['manifest_sha256'], project_sha256=digest(export['project']),
        configs_sha256=digest(export['configs']), code_sha256=digest(source_identity()),
        simulators={sid: dict(entry=entry, binary_sha256=file_digest(entry) if Path(entry).is_file() else None)
                    for sid, entry in interpreters.items()})


def _worker(request, directory, interpreter, timeout):
    """One owned process group at a time; preserve failed requests and logs."""
    from activebench.processes import run_stage, group_members
    from activebench.realtime_campaign import gpu_compute_apps
    if gpu_compute_apps():
        raise RuntimeError('shared GPU has active compute; simulator worker was not started')
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / 'request.json', request)
    command = [interpreter, '-m', 'campaign_editor.backends.activebench.worker', '--request', str(directory/'request.json'),
               '--output', str(directory/'result.json')]
    from campaign_editor.processes import worker_environment
    env = worker_environment(import_root=directory / 'python-packages')
    with (directory/'worker.log').open('wb') as log:
        process = run_stage(command, stdout=log, timeout=timeout, receipt=directory/'process.json', env=env)
    receipt = json.loads((directory/'process.json').read_text())
    if (process.returncode != 0 or receipt.get('remaining_owned_pids') != [] or
            receipt.get('terminated_owned_pids') != [] or group_members(receipt['pgid'])):
        raise RuntimeError('simulator worker failed or did not close cleanly: ' + str(directory))
    payload = json.loads((directory/'result.json').read_text())
    if payload.get('ok') is not True:
        raise RuntimeError(payload.get('error', 'simulator worker failed'))
    return payload['result']


def _requirements(export):
    if export['external_missing']:
        raise ValueError('export contains missing/unfrozen simulator assets; prepare resources and make a new export: ' +
                         ', '.join(export['external_missing']))
    for scene in export['project']['scenes']:
        if scene['enabled']:
            for difficulty, config in export['configs'][scene['id']].items():
                state = collision_requirements(config, scene['constraints'])
                if state['requires_prepare_collision']:
                    raise ValueError('qualified collision resource required for %s/%s: %s' %
                                     (scene['id'], difficulty, ', '.join(state['reasons'])))


def validate_export(export, binding, interpreters, timeout, *, force=False):
    """Prove each unchanged start/body/actor sweep through its simulator stack."""
    _requirements(export)
    root = export['root'] / 'provenance' / 'startup-validation'
    status = root / 'status.json'
    if not force and status.is_file():
        previous = json.loads(status.read_text())
        if previous.get('binding') == binding and previous.get('complete') is True:
            expected = {(sid, difficulty) for sid in export['configs'] for difficulty in ('d0','d1','d2','d3')}
            rows = previous.get('rows', [])
            if (len(rows) != len(expected) or {(row['scene_id'],row['difficulty']) for row in rows} != expected
                    or any(row.get('result', {}).get('valid') is not True for row in rows)):
                raise ValueError('startup validation proof lacks the full successful condition roster')
            for relative, expected in previous['files'].items():
                if file_digest(_inside(root, relative)) != expected:
                    raise ValueError('startup validation proof changed')
            return previous
    attempt = root / 'attempts' / uuid.uuid4().hex[:12]
    result = dict(schema='activebench_editor_startup_validation_v1', complete=False,
                  binding=binding, rows=[], files={})
    try:
        for sid, configs in export['configs'].items():
            if not Path(interpreters[sid]).is_file():
                raise ValueError('simulator interpreter is missing: ' + interpreters[sid])
            for difficulty in ('d0','d1','d2','d3'):
                print('[editor-campaign] Validate %s/%s' % (sid, difficulty), flush=True)
                directory = attempt / sid / difficulty
                directory.parent.mkdir(parents=True, exist_ok=True)
                measured = _worker(dict(operation='validate_export', project=export['project'],
                    compiled_configs_by_scene=export['configs'], scene_id=sid, difficulty=difficulty),
                    directory, interpreters[sid], timeout)
                result['rows'].append(dict(scene_id=sid, difficulty=difficulty, result=measured))
                if measured.get('valid') is not True:
                    raise ValueError('unsafe or unknown startup for %s/%s; see %s' % (sid, difficulty, directory))
        if _binding(load_export(export['root']/'campaign.yaml'), interpreters) != binding:
            raise ValueError('export, asset or source identity changed during startup validation')
        result['complete'] = True
    except Exception as exc:
        result['failure'] = type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        result['files'] = {str(p.relative_to(root)): file_digest(p) for p in sorted(attempt.rglob('*')) if p.is_file()}
        write_json(status, result)
    return result


def _coverage_shells(export):
    """Each enabled scene's declared coverage shell, keyed by its reference name (campaign.scene of its configs)."""
    from campaign_editor.backends.activebench.evaluation import _coverage_shell
    shells = {}
    for scene in export['project']['scenes']:
        if scene['enabled']:
            name = export['configs'][scene['id']]['d0']['campaign']['scene']
            shells[name] = _coverage_shell(scene)
    return shells


def _check_coverage_references(export, record, recipe):
    """Refuse coverage references whose reference_version differs from the policy (activebench.eval.coverage_reference).

    Preparations before the policy record no version (surface_grid_v1); they and historical recipes pass only when
    the historical recipe is requested explicitly (--coverage-reference-recipe)."""
    from activebench.eval import coverage_reference as policy
    versions = policy.check_assets(record, _coverage_shells(export), allow_historical=recipe != policy.CURRENT)
    if recipe != policy.CURRENT and any(version != recipe for version in versions.values()):
        raise ValueError('prepared coverage references are %s, not the requested historical recipe %s'
                         % (sorted(set(versions.values())), recipe))
    return versions


def _validate_references(export, prepared, binding, coverage_reference_recipe='current'):
    from activebench.campaign import validate_assets, validate_regional_assets
    from activebench.eval import coverage_reference as policy
    receipt = json.loads((prepared/'preparation.json').read_text())
    if receipt.get('complete') is not True or receipt.get('binding') != binding:
        raise ValueError('prepared references are incomplete or differ from the exported inputs/source/interpreters')
    assets = validate_assets(prepared/'assets', _selected(export))
    _check_coverage_references(export, assets, coverage_reference_recipe)
    regional = validate_regional_assets(prepared/'regional', _selected(export))
    if digest(assets) != receipt['assets_sha256'] or digest(regional) != receipt['regional_sha256']:
        raise ValueError('prepared reference manifests changed')
    workers, built = receipt.get('workers', []), receipt.get('reference_workers', [])
    if _scene_ids(workers) != set(export['configs']):
        raise ValueError('prepared reference worker roster is incomplete')
    if receipt.get('coverage_reference_recipe') in policy.FLYABLE_RECIPES and _scene_ids(built) != set(export['configs']):
        raise ValueError('prepared coverage reference worker roster is incomplete')
    for worker in workers + built:
        process = Path(worker['process'])
        if not process.resolve().is_relative_to(prepared.resolve()) or file_digest(process) != worker['process_sha256']:
            raise ValueError('prepared reference process proof changed')
    return receipt


def _scene_ids(rows):
    return set(row.get('scene_id') for row in rows)


# The real flyable builder import path, run under a candidate reference interpreter (no rendering, no GPU work).
_PROBE = '\n'.join((
    'import json, sys',
    'try:',
    '    from activebench.eval.coverage_reference import flyable_builder_requirements',
    '    found = flyable_builder_requirements()',
    'except BaseException as exc:',
    '    found = dict(ok=False, problems=["the coverage reference policy does not import: %s: %s" % (type(exc).__name__, exc)])',
    'found.update(python=sys.executable, version=sys.version.split()[0])',
    'print("ACTIVEBENCH_REFERENCE_PROBE " + json.dumps(found))',
))


def _probe_reference_interpreter(interpreter, timeout=600):
    """Import the flyable reference builder (Habitat, proxy loader, scipy, torch with CUDA) under ``interpreter``.

    It runs from an empty directory with the same import bridge as the simulator workers and never renders."""
    import subprocess
    import tempfile
    from campaign_editor.processes import worker_environment
    with tempfile.TemporaryDirectory(prefix='activebench-reference-probe-') as scratch:
        env = worker_environment(import_root=Path(scratch) / 'python-packages')
        try:
            completed = subprocess.run([interpreter, '-c', _PROBE], cwd=scratch, env=env, capture_output=True,
                                       text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            return dict(ok=False, python=interpreter, problems=['the interpreter did not run: %s: %s'
                                                                 % (type(exc).__name__, exc)])
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith('ACTIVEBENCH_REFERENCE_PROBE '):
            return json.loads(line.split(' ', 1)[1])
    return dict(ok=False, python=interpreter, problems=['no probe result (exit %s): %s'
                                                         % (completed.returncode, completed.stderr.strip()[-800:])])


def _check_declared_defaults(export):
    """Refuse, before rendering, a scene whose build inputs cannot reproduce its declared default reference."""
    from activebench.eval import coverage_reference as policy
    from campaign_editor.backends.activebench.evaluation import expanded_configs
    shells = _coverage_shells(export)
    for configs in expanded_configs(export['configs']).values():
        clean = configs['d0']
        name = clean['campaign']['scene']
        policy.check_default_inputs(name, policy.reference_inputs(clean), shells[name])


def _reference_preflight(export, interpreters, reference_interpreters, recipe):
    """Before preparation creates anything: check the declared defaults (policy) and probe each reference interpreter.

    Returns per scene the reference interpreter entry, its binary sha256 and its probe."""
    from activebench.eval import coverage_reference as policy
    chosen = dict(interpreters if reference_interpreters is None else reference_interpreters)
    if set(chosen) != set(export['configs']):
        raise ValueError('coverage reference interpreters must name exactly the enabled scenes')
    if recipe == policy.CURRENT:
        _check_declared_defaults(export)
    probes, references = {}, {}
    for sid in export['configs']:
        entry = str(chosen[sid])
        if not Path(entry).is_file():
            raise ValueError('coverage reference interpreter is missing: ' + entry)
        if entry not in probes:
            probes[entry] = _probe_reference_interpreter(entry)
        probe = probes[entry]
        if probe.get('ok') is not True:
            raise ValueError('%s. Interpreter %s cannot build the reference of %s: %s'
                             % (policy.INTERPRETER_REQUIREMENT, entry, sid,
                                '; '.join(probe.get('problems') or ['no probe result'])))
        references[sid] = dict(entry=entry, binary_sha256=file_digest(entry), probe=probe)
    return references


def prepare_references(export, binding, interpreters, timeout, coverage_reference_recipe='current',
                       reference_interpreters=None):
    """Prepare scene-specific stacks serially, then move targets into one catalog.

    Coverage references follow the coverage reference policy (activebench.eval.coverage_reference) unless an explicit
    historical ``coverage_reference_recipe`` is requested; assets.json records the reference_version of each scene.
    A flyable reference (the policy, ``flyable_consistent_v2``) needs torch with CUDA, so it is built first, per scene,
    under ``reference_interpreters[sid]`` (default: the simulator interpreter of the scene); the evaluation cameras
    are then rendered by the acquisition simulator ``interpreters[sid]``. Before anything is created, each reference
    interpreter is probed with the real builder import path and, under the policy, the build inputs of each scene are
    checked against the declared default reference set. The reference interpreters are recorded in preparation.json
    as provenance; they are not part of the acquisition binding."""
    from activebench.eval import coverage_reference as policy
    policy.expected_version(None, coverage_reference_recipe)
    prepared = export['root'] / 'evaluation' / 'prepared'
    if prepared.exists():
        return _validate_references(export, prepared, binding, coverage_reference_recipe)
    _requirements(export)
    _coverage_shells(export)
    flyable = coverage_reference_recipe in policy.FLYABLE_RECIPES
    references = (_reference_preflight(export, interpreters, reference_interpreters, coverage_reference_recipe)
                  if flyable else {})
    prepared.mkdir(parents=True)
    result = dict(schema='activebench_editor_prepared_references_v1', complete=False, binding=binding,
                  coverage_reference_recipe=coverage_reference_recipe, reference_interpreters=references,
                  reference_workers=[], workers=[], relocations=[], assets_dir=str(prepared/'assets'),
                  regional_dir=str(prepared/'regional'))
    assets = dict(schema_version=1, groups={}, files={}, recipe={'editor_project_sha256': digest(export['project']),
                                                               'fixed_edited_poses': True},
                  coverage_reference_policy=policy.POLICY, coverage_references={})
    (prepared/'assets'/'surface').mkdir(parents=True)
    (prepared/'assets'/'eval').mkdir()
    (prepared/'regional').mkdir()
    try:
        for sid, configs in export['configs'].items():
            if not Path(interpreters[sid]).is_file():
                raise ValueError('simulator interpreter is missing: ' + interpreters[sid])
            print('[editor-campaign] Prepare fixed references for ' + sid, flush=True)
            project = copy.deepcopy(export['project'])
            for scene in project['scenes']:
                scene['enabled'] = scene['id'] == sid
            coverage, built = None, None
            if flyable:
                entry = references[sid]['entry']
                print('[editor-campaign] Build the coverage reference for %s under %s' % (sid, entry), flush=True)
                built_dir = prepared/'reference-workers'/sid
                built_dir.parent.mkdir(parents=True, exist_ok=True)
                coverage = built_dir/'coverage'
                built = _worker(dict(operation='prepare_coverage_reference', project=project,
                    compiled_configs_by_scene={sid: configs}, destination=str(coverage),
                    coverage_reference_recipe=coverage_reference_recipe), built_dir, entry, timeout)
                if built.get('complete') is not True:
                    raise ValueError('coverage reference worker did not complete: ' + sid)
                result['reference_workers'].append(dict(scene_id=sid, interpreter=entry, output=built,
                    process=str(built_dir/'process.json'), process_sha256=file_digest(built_dir/'process.json')))
            directory = prepared/'workers'/sid
            destination = directory/'references'
            directory.parent.mkdir(parents=True, exist_ok=True)
            request = dict(operation='prepare_export_references', project=project,
                compiled_configs_by_scene={sid: configs}, destination=str(destination),
                coverage_reference_recipe=coverage_reference_recipe)
            if coverage is not None:
                request['coverage_references'] = str(coverage)
            measured = _worker(request, directory, interpreters[sid], timeout)
            if measured.get('complete') is not True:
                raise ValueError('reference worker did not complete: ' + sid)
            partial = json.loads((destination/'assets'/'assets.json').read_text())
            if partial.get('coverage_reference_policy') != policy.POLICY:
                raise ValueError('reference worker used another coverage reference policy: ' + sid)
            if built is not None and partial.get('coverage_references') != built['coverage_references']:
                raise ValueError('reference worker did not install the coverage reference built for ' + sid)
            assets['groups'].update(partial['groups'])
            assets['coverage_references'].update(partial['coverage_references'])
            result['workers'].append(dict(scene_id=sid, output=measured,
                process=str(directory/'process.json'), process_sha256=file_digest(directory/'process.json')))
            group = '%s__s%d' % (sid, export['project']['seed'])
            for source, target in ((destination/'assets'/'surface'/(sid+'.npz'), prepared/'assets'/'surface'/(sid+'.npz')),
                    (destination/'assets'/'eval'/group, prepared/'assets'/'eval'/group),
                    (destination/'regional'/group, prepared/'regional'/group)):
                if target.exists():
                    raise ValueError('duplicate generated reference group: ' + group)
                source.rename(target)
                result['relocations'].append(dict(source=str(source), destination=str(target), operation='same_filesystem_rename'))
        assets['files'] = {str(p.relative_to(prepared/'assets')): file_digest(p)
            for p in sorted((prepared/'assets').rglob('*')) if p.is_file()}
        write_json(prepared/'assets'/'assets.json', assets)
        from activebench.campaign import validate_assets, validate_regional_assets
        validated = validate_assets(prepared/'assets', _selected(export))
        _check_coverage_references(export, validated, coverage_reference_recipe)
        regional = validate_regional_assets(prepared/'regional', _selected(export))
        if _binding(load_export(export['root']/'campaign.yaml'), interpreters) != binding:
            raise ValueError('export, asset or source identity changed during reference preparation')
        result.update(complete=True, assets_sha256=digest(validated), regional_sha256=digest(regional))
    except Exception as exc:
        result['failure'] = type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        write_json(prepared/'preparation.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--habitat-python', default=str(Path.home()/'.venvs/habitat-ros312/bin/python'))
    parser.add_argument('--gs-python', help='separate Habitat-GS interpreter for Gaussian stages')
    parser.add_argument('--habitat-python-by-scene', type=json.loads, default={})
    parser.add_argument('--ros-python', default=str(Path.home()/'.venvs/active-recon-ros312/bin/python'))
    parser.add_argument('--method-config', type=Path)
    parser.add_argument('--out-dir', type=Path)
    parser.add_argument('--validate', action='store_true', help='measure every startup in serial isolated simulator processes')
    parser.add_argument('--prepare-references', action='store_true', help='render the exact saved cameras; never resample or recompile paths')
    parser.add_argument('--execute', action='store_true', help='validate and execute the frozen public ROS campaign')
    parser.add_argument('--offline-iterations', type=int, default=3000)
    parser.add_argument('--coverage-reference-recipe', default='current',
                        choices=('current', 'surface_grid_v1', 'flyable_consistent_v2'),
                        help='coverage reference: the current policy (v2, clipped to a declared shell) or an explicit '
                             'historical recipe, never mixed with current scores')
    parser.add_argument('--reference-python',
                        help='Habitat interpreter with torch and CUDA that builds the coverage reference of every '
                             'scene (build_flyable_reference), for example the Habitat-GS environment; default: the '
                             'simulator interpreter of each scene. Preparation probes it before any work. It is '
                             'provenance in preparation.json, not part of the acquisition binding')
    parser.add_argument('--worker-timeout', type=float, default=3600)
    args = parser.parse_args(argv)
    try:
        if not math.isfinite(args.worker_timeout) or args.worker_timeout <= 0 or args.offline_iterations <= 0:
            raise ValueError('worker timeout and offline iterations must be positive')
        export = load_export(args.campaign)
        if not isinstance(args.habitat_python_by_scene, dict) or set(args.habitat_python_by_scene) - set(export['configs']):
            raise ValueError('simulator overrides must map enabled scene names to interpreter entry paths')
        if any(not isinstance(value, str) or not value for value in args.habitat_python_by_scene.values()):
            raise ValueError('simulator interpreter entries must be nonempty strings')
        interpreters = {sid: str(Path(args.habitat_python_by_scene.get(sid,
            args.gs_python if args.gs_python and str(configs['d0']['habitat']['scene_path']).endswith('.gs.ply')
            else args.habitat_python)).expanduser().absolute()) for sid, configs in export['configs'].items()}
        binding = _binding(export, interpreters)
        reference_interpreters = None
        if args.reference_python:
            entry = str(Path(args.reference_python).expanduser().absolute())
            reference_interpreters = dict.fromkeys(export['configs'], entry)
        validation = export['root']/'provenance'/'startup-validation'/'status.json'
        if args.validate or args.execute:
            validate_export(export, binding, interpreters, args.worker_timeout, force=args.validate)
        if args.prepare_references:
            prepare_references(export, binding, interpreters, args.worker_timeout, args.coverage_reference_recipe,
                               reference_interpreters=reference_interpreters)
        prepared = export['root']/'evaluation'/'prepared'
        state = dict(campaign=str(args.campaign.absolute()), export_verified=True,
            missing_resources=export['external_missing'], validation='pending', references='pending', execution_started=False)
        if validation.is_file():
            proof = json.loads(validation.read_text())
            state['validation'] = 'passed' if proof.get('binding') == binding and proof.get('complete') is True else 'failed_or_stale'
        if prepared.exists():
            _validate_references(export, prepared, binding, args.coverage_reference_recipe)
            state['references'] = 'prepared'
        if state['references'] != 'prepared':
            if args.execute:
                raise ValueError('reference preparation is pending; run --prepare-references before --execute')
            print(json.dumps(state, indent=2))
            return 0
        if args.execute and state['validation'] != 'passed':
            raise ValueError('startup validation is pending or failed')
        from activebench.realtime_campaign import main as run_campaign
        command = ['--configs-dir', str(export['root']/'configs'), '--methods', *export['recipe']['methods'],
            '--out-dir', str((args.out_dir or export['root']/'results').expanduser().absolute()),
            '--habitat-python', str(Path(args.habitat_python).expanduser().absolute()),
            '--habitat-python-by-scene', json.dumps(interpreters),
            '--ros-python', str(Path(args.ros_python).expanduser().absolute()),
            '--assets-dir', str(prepared/'assets'), '--regional-dir', str(prepared/'regional'),
            '--offline-backend', 'gsplat', '--offline-iterations', str(args.offline_iterations),
            '--native-deadline-policy', 'final_gaussian_v1', '--evaluate-native-final']
        if args.method_config:
            command += ['--method-config', str(args.method_config.expanduser().absolute())]
        if args.execute:
            command.append('--execute')
        state.update(execution_started=args.execute, public_runner='campaign-ros', arguments=command)
        print(json.dumps(state, indent=2))
        return run_campaign(command)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
