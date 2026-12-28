"""Unattended, sequential ROS comparisons over the frozen four-scene roster.

Historical recipe (the archived v5/v6 configs, static/'dyn' pairs, 2026-10
overnight comparisons). Its explicit realtime values are the historical ones and
stay unchanged so old roots reproduce: causal_required_async_eval_v1 by default,
cleanup_grace_s 5, writer jobs 16 and one sensor IO worker. New comparisons use
`campaign-ros` with the default campaign episodes, which carry the 2026-11-06
platform defaults.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml
from activebench.configuration import digest, expand_text, file_digest, load_yaml, write_json
from activebench.entry_tables import table as entry_table
from activebench.episode import CAMPAIGN_COLLISION_RESPONSE

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path(expand_text('${ACTIVEBENCH_DATA}/repo_minimal_20261015/working-tree-archive'))
SCENES = {'apartment_1': 'v5', 'mp3d_17DRP5sb8fy': 'v5',
          'interior_0007': 'v6', 'interior_0044': 'v6'}
# The roster of those comparisons; its other entries are first adapters that the released registry does not carry.
METHODS = entry_table('overnight.methods', ['random'])
MESH_PY = str(Path.home()/'.venvs/habitat-ros312/bin/python')
GS_PY = str(Path.home()/'miniconda3/envs/habitat-gs/bin/python')
ROS_PY = str(Path.home()/'.venvs/active-recon-ros312/bin/python')


def offline_runtime_identity():
    """Probe the actual evaluator dependency without constructing CUDA state."""
    from activebench.runtime import conda_python
    command = [conda_python('bencheval'), '-c',
        'import json; from activebench.eval.gsplat_backend import gsplat_runtime_identity; '
        'print(json.dumps(gsplat_runtime_identity(), sort_keys=True, allow_nan=False))']
    environment = dict(os.environ, PYTHONPATH=str(ROOT/'src'), CUDA_VISIBLE_DEVICES='')
    result = subprocess.run(command, env=environment, capture_output=True, text=True,
                            check=True, timeout=30)
    return json.loads(result.stdout)


def wait_for_gpu(root, timeout_s, *, gpu_check=None, clock=time.monotonic, sleep=time.sleep):
    """Wait before starting an attempt; never terminate another GPU owner."""
    from activebench.realtime_campaign import gpu_compute_apps
    if not math.isfinite(timeout_s) or timeout_s < 0:
        raise ValueError('GPU wait timeout must be finite and nonnegative')
    gpu_check = gpu_check or gpu_compute_apps
    deadline = clock() + timeout_s
    empty_samples = 0
    while True:
        active = gpu_check()
        empty_samples = empty_samples + 1 if not active else 0
        record = dict(state='idle' if empty_samples >= 2 else 'waiting',
                      gpu_compute_apps=active, remaining_wait_s=max(0., deadline-clock()))
        write_json(Path(root)/'queue.json', record)
        if empty_samples >= 2:
            return
        if clock() >= deadline:
            raise TimeoutError('shared GPU did not become idle before the queue deadline')
        sleep(min(5., max(0., deadline-clock())))


@contextmanager
def campaign_lock(root):
    """One process owns preparation, acquisition and offline work together."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root/'owner.lock').open('a+') as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('another process owns this overnight campaign') from exc
        handle.seek(0); handle.truncate(); handle.write(str(os.getpid())); handle.flush()
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def converted_config(original, scene, *, capture_persistence_policy='causal_required_async_eval_v1', sensor_writer_io_workers=1,
                     evaluator_writer_io_workers=1, terminal_owner_policy='inherited_tag_v1'):
    from activebench.realtime_protocol import RealtimeConfig
    RealtimeConfig(terminal_owner_policy=terminal_owner_policy)
    value = copy.deepcopy(original)
    value['habitat'].update(width=640, height=480, hfov=75.1781789379499)
    value['seed'] = 0
    conversion = {'yaw_source_units': 'radians', 'yaw_transform': 'identity'}
    if SCENES[scene] == 'v6':
        value['start_pose'][3] = math.radians(float(original['start_pose'][3]))
        conversion = {'yaw_source_units': 'degrees', 'yaw_transform': 'deg2rad',
                      'original_yaw': original['start_pose'][3], 'radian_yaw': value['start_pose'][3]}
    value['motion'] = {'speed': .5, 'yaw_rate_deg': 60., 'pitch_rate_deg': 60.}
    episode = value.setdefault('episode', {})
    episode.update(clock_mode='realtime_wall_v1', max_sim_time=300., max_captures=100000, capture_cost=0.,
                   capture_interval=None, reconstruction_interval=.1, stream_observations=True,
                   input_mode='minimal')
    episode['realtime'] = dict(scheduling='overlap', decision_hz=2., control_hz=100.,
        rgb_hz=10., imu_hz=100., max_source_age_s=2., action_ttl_s=2.,
        max_pending_messages=256, max_pending_bytes=8388608, setup_timeout_s=120.,
        cleanup_grace_s=5., cleanup_term_s=1., cleanup_kill_s=1.,
        capture_persistence_policy=capture_persistence_policy, evaluator_writer_max_jobs=16,
        evaluator_writer_max_bytes=134217728, evaluator_mask_storage_policy='bundle_npz_v1',
        planning_state_policy='freshest_valid_anchor_v1',
        # No method gets an estimated-pose age ceiling: baselines already run to the
        # episode deadline, and the policy only applies to estimated state_ref requests.
        pose_source_age_policy='no_upper_bound_v1')
    if capture_persistence_policy == 'causal_required_async_sensor_v1':
        episode['realtime'].update(sensor_writer_max_jobs=16, sensor_writer_max_bytes=134217728)
    # The asynchronous sensor policy's code default became 16 IO workers on
    # 2026-11-06; this historical recipe keeps its declared count (CLI default 1)
    # explicitly so the episode does not silently change with the code default.
    if (capture_persistence_policy == 'causal_required_async_sensor_v1' or sensor_writer_io_workers != 1
            or type(sensor_writer_io_workers) is not int):
        episode['realtime']['sensor_writer_io_workers'] = sensor_writer_io_workers
    if evaluator_writer_io_workers != 1 or type(evaluator_writer_io_workers) is not int:
        episode['realtime']['evaluator_writer_io_workers'] = evaluator_writer_io_workers
    if terminal_owner_policy != 'inherited_tag_v1':
        episode['realtime']['terminal_owner_policy'] = terminal_owner_policy
    RealtimeConfig.from_dict(episode['realtime'])
    from dataclasses import asdict
    from activebench.imu import SyntheticImuConfig
    value['imu'] = asdict(SyntheticImuConfig(frequency=100., synthesis='causal_delayed_centered_v2'))
    value['campaign']['protocol'] = 'overnight-ros-common-offline-v1'
    return value, conversion


def _collision_catalog(value):
    """Freeze an explicit complete catalog; no simulator or GPU construction."""
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser().absolute()
        raw = path.read_bytes()
        content = json.loads(raw)
        source_path, checksum, scope = str(path), hashlib.sha256(raw).hexdigest(), 'original_catalog_file_bytes'
    elif isinstance(value, dict):
        content = json.loads(json.dumps(value, allow_nan=False))
        source_path, checksum, scope = None, digest(content), 'canonical_catalog_mapping'
    else:
        raise ValueError('collision proxies must be a catalog path or scene mapping')
    if not isinstance(content, dict) or set(content) != set(SCENES):
        raise ValueError('collision proxy catalog must contain exactly all four campaign scenes')
    required = {'proxy_path', 'proxy_sha256', 'body_radius_m', 'contact_margin_m'}
    for entry in content.values():
        if not isinstance(entry, dict) or set(entry) != required:
            raise ValueError('collision proxy catalog entry requires exactly the four collision fields')
        if entry['body_radius_m'] != .15 or entry['contact_margin_m'] != .005:
            raise ValueError('common collision body radius/margin must be 0.15/0.005 metres')
    return dict(content=content, sha256=checksum, source_path=source_path, hash_scope=scope)


def _validate_collision_proxy(entry, config):
    from activebench.collision import FrozenVoxelCollider
    from activebench.configuration import input_file_hashes
    from activebench.episode import EpisodeSpec
    # Reuse the strict episode field/path/hash/dimension contract.
    candidate = copy.deepcopy(config)
    candidate['episode'].update(collision='swept3d_v1', collision_config=entry)
    EpisodeSpec.from_dict(candidate)
    if entry['body_radius_m'] != .15 or entry['contact_margin_m'] != .005:
        raise ValueError('common collision body radius/margin changed')
    collider = FrozenVoxelCollider.load(entry['proxy_path'], entry['proxy_sha256'],
        body_radius=entry['body_radius_m'], margin=entry['contact_margin_m'])
    source, proxyrecipe = collider.metadata['source'], collider.metadata['proxyrecipe']
    if (proxyrecipe.get('qualified_for_runtime') is not True or
            proxyrecipe.get('unknown_blocked') is not True or
            source.get('clean_static_gt') is not True or source.get('dynamic_actors_removed') is not True or
            proxyrecipe.get('body_radius_m') != .15 or proxyrecipe.get('contact_margin_m') != .005):
        raise ValueError('collision proxy is not qualified clean static GT with unknown blocked')
    scene_path = Path(config['habitat']['scene_path']).expanduser().resolve(strict=True)
    if str(scene_path).endswith('.gs.ply') and (proxyrecipe.get('geometry_model') != 'gs_ellipsoid_union_v1' or
            proxyrecipe.get('visibility_cell_contract') != 'closed_supercover_v1'):
        raise ValueError('GS collision requires a qualified geometric surrogate, not expected-depth surfaces')
    if (source.get('scene_path') != str(scene_path) or source.get('scene_sha256') != file_digest(scene_path)):
        raise ValueError('collision proxy static scene identity mismatch')
    clean = dict(config, distractors=[], humans=[])
    expected_files = input_file_hashes(clean)
    files = source.get('scene_files')
    if not isinstance(files, dict) or any(files.get(path) != checksum for path, checksum in expected_files.items()):
        raise ValueError('collision proxy static scene file identity mismatch')
    for path, checksum in files.items():
        if not Path(path).is_absolute() or file_digest(path) != checksum:
            raise ValueError('collision proxy source file changed')
    if not config.get('start_pose') or not collider.clearpose(config['start_pose'][:3]):
        raise ValueError('collision proxy does not qualify the campaign start sphere')
    return dict(scene_path=str(scene_path), scene_sha256=source['scene_sha256'],
                scene_files=files, identity=digest(dict(scene_path=str(scene_path), scene_files=files)),
                geometry_model=proxyrecipe.get('geometry_model', 'unclassified'),
                report_group=proxyrecipe.get('report_group', 'unclassified'))


def freeze_inputs(root, *, archive=ARCHIVE, iterations=3000, offline_backend='gsplat',
                  points=24, resolution=512, surface_spacing=2., surface_points_per_frame=4000,
                  reference_seed=20260727, native_deadline_policy='none', backend_options=None,
                  collision_proxies=None, capture_persistence_policy='causal_required_async_eval_v1', sensor_writer_io_workers=1,
                  evaluator_writer_io_workers=1, terminal_owner_policy='inherited_tag_v1',
                  benchmark_metrics=None, collision_response=None):
    from activebench.realtime_campaign import source_identity
    from activebench.realtime_protocol import RealtimeConfig
    if benchmark_metrics is not None:
        from activebench.eval.benchmark_metrics import validate_policy
        validate_policy(benchmark_metrics)
    if collision_response not in (None, 'prefix_cutoff_v1', 'reject_whole_action_v1', 'lookahead_stop_v1'):
        raise ValueError('unsupported collision response')
    RealtimeConfig(capture_persistence_policy=capture_persistence_policy,
                   sensor_writer_io_workers=sensor_writer_io_workers,
                   evaluator_writer_io_workers=evaluator_writer_io_workers,
                   terminal_owner_policy=terminal_owner_policy)
    root = Path(root).expanduser().absolute()
    root.mkdir(parents=True, exist_ok=True)
    receipt = root/'overnight.json'
    if receipt.exists():
        raise ValueError('overnight recipe already frozen; use execute/status or a new root')
    if any(path.name != 'owner.lock' for path in root.iterdir()):
        raise ValueError('root contains untracked outputs; choose a new root')
    if iterations <= 0 or min(points, resolution, surface_spacing, surface_points_per_frame) <= 0:
        raise ValueError('iteration/reference settings must be positive')
    if backend_options is not None and not isinstance(backend_options, dict):
        raise ValueError('backend options must be a mapping')
    catalog = _collision_catalog(collision_proxies) if collision_proxies is not None else None
    collision_scenes = {}
    backend_options = json.loads(json.dumps(backend_options or {}, allow_nan=False))
    if offline_backend == 'gsplat':
        actual_runtime = offline_runtime_identity()
        if backend_options.get('runtime_identity', actual_runtime) != actual_runtime:
            raise ValueError('requested gsplat runtime differs from the actual evaluator')
        backend_options['runtime_identity'] = actual_runtime
    (root/'methods.yaml').write_bytes((ROOT/'configs/methods.yaml').read_bytes())
    records = []
    (root/'configs').mkdir(); (root/'originals').mkdir()
    for scene, version in SCENES.items():
        for condition in ('d0', 'dyn'):
            name = f'{scene}__{condition}__s0.yaml'
            source = Path(archive)/'configs/bench'/('campaign_'+version)/name
            original = load_yaml(source)
            config, conversion = converted_config(original, scene, capture_persistence_policy=capture_persistence_policy,
                                                  sensor_writer_io_workers=sensor_writer_io_workers,
                                                  evaluator_writer_io_workers=evaluator_writer_io_workers,
                                                  terminal_owner_policy=terminal_owner_policy)
            if catalog is not None:
                entry = catalog['content'][scene]
                collision_scenes[scene] = _validate_collision_proxy(entry, config)
                config['episode'].update(collision='swept3d_v1', collision_config=copy.deepcopy(entry))
                if collision_response is not None:
                    config['episode']['collision_response'] = collision_response
                config['campaign']['protocol'] = 'overnight-ros-common-offline-swept3d-v1'
            (root/'originals'/name).write_bytes(source.read_bytes())
            target = root/'configs'/name
            target.write_text(yaml.safe_dump(config, sort_keys=False))
            records.append(dict(scene=scene, condition=condition, original=original,
                source=str(source), source_sha256=file_digest(source), generated_sha256=file_digest(target),
                config=str(target), conversion=conversion))
    roster = []
    unsupported = {}
    for scene in SCENES:
        for method_index, method in enumerate(METHODS):
            conditions = ('d0', 'dyn') if method_index % 2 == 0 else ('dyn', 'd0')
            for condition in conditions:
                key = f'{scene}__{condition}__s0__{method}'
                reason = None
                if method == 'magician' and SCENES[scene] == 'v6':
                    reason = 'MAGICIAN requires a static collision mesh; GS-only scene is unsupported'
                    unsupported[key] = reason
                roster.append(dict(key=key, unsupported_reason=reason))
    recipe = dict(schema='activebench_overnight_v1', denominator=56, methods=METHODS,
        method_config_sha256=file_digest(root/'methods.yaml'), configs=records, roster=roster, pair_order_policy='scene_method_condition_alternating_v1',
        source_guard_scope='independent_baselines_v1', unsupported_cells=unsupported,
        habitat_python_by_scene={scene: GS_PY if version == 'v6' else MESH_PY for scene, version in SCENES.items()},
        ros_python=ROS_PY, iterations=iterations, offline_backend=offline_backend,
        backend_options=backend_options,
        offline_iterations=iterations if offline_backend == 'gsplat' else 1000, raum_final_iterations=1000, native_deadline_policy=native_deadline_policy,
        reference=dict(points=points, resolution=resolution, surface_spacing=surface_spacing,
            surface_points_per_frame=surface_points_per_frame, seed=reference_seed),
        source=source_identity(), acquisition_budget_seconds=300.,
        sensor_contract=dict(rgb_hz=10., imu_hz=100., imu_synthesis='causal_delayed_centered_v2',
            estimator_inputs='MethodInfo minimal; evaluator data excluded from sensor estimators'),
        offline_excluded_from_acquisition_budget=True,
        interpretation='Exploratory single-seed simulated deployment; common offline reconstruction is not an online map',
        primary_quality_metric='clean held-out cube RGB PSNR',
        secondary_quality_metrics=['SSIM', 'LPIPS when available', 'depth MAE', 'surface completeness at 5cm', 'surface accuracy'],
        failure_policy='All 56 cells retained; no automatic retries, input substitutions, backend fallbacks or failed-cell scores',
        scripts={str(path.relative_to(ROOT)):file_digest(path) for path in
                 (ROOT/'scripts/prepare_evaluation.py', ROOT/'scripts/build_uniform_eval_set.py',
                  ROOT/'scripts/run_ros_campaign_overnight.py')})
    if terminal_owner_policy != 'inherited_tag_v1':
        recipe['terminal_owner_policy'] = terminal_owner_policy
    if benchmark_metrics is not None:
        recipe['benchmark_metrics'] = copy.deepcopy(benchmark_metrics)
        recipe['assets_dir'] = str(root/'assets')
        recipe['scene_configs'] = {record['scene']: load_yaml(record['config']) for record in records}
    if collision_response is not None and catalog is not None:
        recipe['collision_response'] = collision_response
    if catalog is not None:
        recipe['collision_proxy_catalog'] = catalog
        recipe['collision_static_scene_identities'] = collision_scenes
        recipe['collision_protocol'] = dict(name='swept3d_v1', body_radius_m=.15,
            contact_margin_m=.005, acquisition_path='continuous_original_straight_path_prefix_cutoff',
            geometry='approximate clean static voxel proxy plus declared dynamic interval envelopes',
            native_planner_state_unmodified=True,
            partial_endpoint_feedback='provided; algorithm consumption is not asserted',
            deployment_limitations='native target mismatch or stalling after cutoff retained as outcomes')
        if collision_response == 'reject_whole_action_v1':
            recipe['collision_protocol'].update(acquisition_path='reject_whole_action_v1',
                partial_endpoint_feedback='whole proposed action refused; no obstacle class supplied',
                deployment_limitations='conservative nominal-schedule collision oracle; elapsed safety remains enabled')
        if collision_response == 'lookahead_stop_v1':
            recipe['collision_protocol'].update(acquisition_path='lookahead_stop_v1',
                partial_endpoint_feedback='command braked to rest and ended; reason lookahead_stop, no obstacle class',
                deployment_limitations='brake at collision_brake_decel_m_s2 along the committed trajectory once the '
                                       'contingency track (committed for collision_reaction_s, then braked to rest) makes '
                                       'contact (static: within the stopping distance; actors: until collision_lookahead_s) '
                                       'and braking now avoids or postpones it; actors walking into a stopped vehicle are '
                                       'not prevented; collision proxies thicker than the render in places stop the '
                                       'vehicle earlier than the declared clearance; elapsed safety remains enabled',
                safety_layer='oracle, identical for every method: scene geometry from the evaluator collision proxy, '
                             'actors from their recorded future bodies over collision_lookahead_s')
    recipe['identity'] = digest(recipe)
    write_json(receipt, recipe)
    return recipe


def prepare_commands(root, recipe):
    commands = []
    for group, scenes, python in [('mesh', [s for s,v in SCENES.items() if v=='v5'], MESH_PY),
                                  ('gs', [s for s,v in SCENES.items() if v=='v6'], GS_PY)]:
        ref = recipe['reference']
        command = [python, str(ROOT/'scripts/prepare_evaluation.py'), '--configs-dir', str(Path(root)/'configs'),
            '--out-dir', str(Path(root)/('assets-'+group)), '--scenes', *scenes,
            '--points', str(ref['points']), '--resolution', str(ref['resolution']),
            '--surface-spacing', str(ref['surface_spacing']),
            '--surface-points-per-frame', str(ref['surface_points_per_frame']), '--seed', str(ref['seed'])]
        commands.append((group, command))
    return commands


def merge_assets(sources, destination):
    """Merge actual validated manifests with identical recipes and disjoint groups."""
    destination = Path(destination)
    if destination.exists():
        raise ValueError('merged assets already exist; never overwrite references')
    merged = {'schema_version':1, 'recipe':None, 'groups':{}, 'files':{}}
    inputs = []
    for source in map(Path, sources):
        record = json.loads((source/'assets.json').read_text())
        if record.get('schema_version') != 1:
            raise ValueError('unsupported assets schema')
        if merged['recipe'] is not None and merged['recipe'] != record['recipe']:
            raise ValueError('reference recipes differ')
        if set(merged['groups']) & set(record['groups']) or set(merged['files']) & set(record['files']):
            raise ValueError('reference manifest overlap')
        for rel, expected in record['files'].items():
            path = source/rel
            if not path.resolve().is_relative_to(source.resolve()) or file_digest(path) != expected:
                raise ValueError('reference asset hash mismatch or path escape')
        merged['recipe'] = record['recipe']; merged['groups'].update(record['groups']); merged['files'].update(record['files'])
        inputs.append((source, record))
    destination.mkdir(parents=True)
    for source, record in inputs:
        for rel in record['files']:
            target = destination/rel; target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source/rel, target)
    write_json(destination/'assets.json', merged)
    return merged


def validate_frozen(root, recipe):
    from activebench.realtime_campaign import source_identity, guarded_source
    identity_payload = {key:value for key,value in recipe.items() if key != 'identity'}
    if digest(identity_payload) != recipe.get('identity'):
        raise ValueError('frozen overnight recipe identity changed')
    if file_digest(Path(root)/'methods.yaml') != recipe['method_config_sha256']:
        raise ValueError('frozen method configuration changed')
    catalog = recipe.get('collision_proxy_catalog')
    if catalog is not None:
        current = _collision_catalog(catalog['source_path'] if catalog['source_path'] else catalog['content'])
        if current != catalog:
            raise ValueError('frozen collision proxy catalog changed')
    for record in recipe['configs']:
        if file_digest(record['config']) != record['generated_sha256']:
            raise ValueError('generated configuration changed')
        if catalog is not None:
            config = load_yaml(record['config'])
            entry = catalog['content'][record['scene']]
            if (config['episode'].get('collision') != 'swept3d_v1' or
                    config['episode'].get('collision_config') != entry or
                    config['campaign'].get('protocol') != 'overnight-ros-common-offline-swept3d-v1'):
                raise ValueError('frozen collision protocol configuration changed')
            identity = _validate_collision_proxy(entry, config)
            if identity != recipe['collision_static_scene_identities'][record['scene']]:
                raise ValueError('frozen collision static scene identity changed')
        original = Path(root)/'originals'/Path(record['config']).name
        if file_digest(original) != record['source_sha256']:
            raise ValueError('frozen original configuration changed')
    if guarded_source(source_identity(), recipe['source_guard_scope']) != guarded_source(recipe['source'], recipe['source_guard_scope']):
        raise ValueError('maintained source changed since overnight freeze')
    for path, expected in recipe['scripts'].items():
        if file_digest(ROOT/path) != expected:
            raise ValueError('campaign script changed since freeze')


def prepare_references(root, recipe):
    from activebench.processes import run_stage
    from activebench.realtime_campaign import gpu_compute_apps
    for group, command in prepare_commands(root, recipe):
        validate_frozen(root, recipe)
        if gpu_compute_apps():
            raise RuntimeError('shared GPU has active compute; reference preparation not launched')
        claim = Path(root)/(group+'-prepare-process.json')
        if claim.exists():
            raise ValueError('reference stage already attempted; preserve results and use a new root')
        with (Path(root)/(group+'-prepare.log')).open('xb') as log:
            result = run_stage(command, stdout=log, timeout=7200, receipt=claim)
        if result.returncode != 0:
            raise RuntimeError('reference preparation failed: '+group)
    validate_frozen(root, recipe)
    return merge_assets([Path(root)/'assets-mesh',Path(root)/'assets-gs'],Path(root)/'assets')


def progress(root):
    recipe_path = Path(root)/'overnight.json'
    recipe = json.loads(recipe_path.read_text())
    counts = Counter()
    offline_counts = Counter()
    rows = []
    for item in recipe['roster']:
        path = Path(root)/'runs/cells'/item['key']/'status.json'
        state = json.loads(path.read_text()) if path.exists() else {'acquisition':'not_started'}
        if not path.exists() and item['unsupported_reason']:
            state = {'acquisition':'unsupported_not_started', 'reason':item['unsupported_reason']}
        counts[state['acquisition']] += 1
        offline_counts[state.get('offline_reconstruction', 'not_started')] += 1
        fields = ('acquisition','qualification','comparable','failure','block_reason','reason',
                  'unsupported_reason',
                  'launch_state','offline_reconstruction','offline_failure','offline_output',
                  'returncode','clock','native_deadline_map','started_unix_s','finished_unix_s')
        rows.append(dict(key=item['key'], **{key:state[key] for key in fields if key in state}))
    return dict(denominator=len(recipe['roster']), counts=dict(counts), offline_counts=dict(offline_counts), cells=rows,
                reference_assets_ready=(Path(root)/'assets/assets.json').exists())


def execute(root, recipe, *, prepare=False):
    from activebench import realtime_campaign as campaign
    from activebench.campaign import select_configs, resolve_methods, validate_assets
    validate_frozen(root, recipe)
    if campaign.gpu_compute_apps():
        raise RuntimeError('shared GPU has active compute; campaign not launched')
    assets = Path(root)/'assets'
    if not (assets/'assets.json').exists():
        if not prepare:
            raise ValueError('references are missing; run prepare --execute or execute --prepare')
        prepare_references(root, recipe)
    selected = select_configs(Path(root)/'configs')
    methods = resolve_methods(METHODS, Path(root)/'methods.yaml')
    plan = campaign.plan_campaign(selected, methods, Path(root)/'runs', habitat_python=MESH_PY,
        ros_python=recipe['ros_python'], habitat_python_by_scene=recipe['habitat_python_by_scene'],
        unsupported_cells=recipe['unsupported_cells'], sources=recipe['source'], offline_backend=recipe['offline_backend'],
        offline_iterations=recipe['offline_iterations'],
        offline_backend_options=recipe.get('backend_options', {}),
        offline_resolution=(640,480), assets_dir=assets, asset_record=validate_assets(assets,selected),
        native_deadline_policy=recipe['native_deadline_policy'], output_layout=None,
        benchmark_metrics=recipe.get('benchmark_metrics'), collision_response=recipe.get('collision_response'))
    # Freeze the declared paired order before any campaign metadata is written.
    by_key = {cell['key']:cell for cell in plan['cells']}
    plan['cells'] = [by_key[item['key']] for item in recipe['roster']]
    plan['identity'] = digest(plan['cells'])
    campaign.prepare_campaign(plan, Path(root)/'runs')
    from activebench.campaign_summary import write_results
    evaluation = None
    try:
        acquisitions = campaign.execute_campaign(plan, Path(root)/'runs')
        if any(row.get('launch_state') == 'started' and not campaign.qualified_cleanup(row)
               for row in acquisitions):
            raise RuntimeError('acquisition cleanup is unknown or incomplete; offline phase refused')
        # Every acquisition is terminal before any offline GPU operation begins.
        campaign.execute_offline(plan, Path(root)/'runs')
        evaluation = write_results(root, recipe)
    finally:
        if evaluation is None and recipe.get('benchmark_metrics'):
            from activebench.campaign_output import TERMINAL
            statuses = [Path(root)/'runs/cells'/cell['key']/'status.json' for cell in plan['cells']]
            if all(path.is_file() and json.loads(path.read_text()).get('acquisition') in TERMINAL
                   for path in statuses):
                # Preserve terminal operational evidence even when a later stage
                # raises; reporting does not change failure states or launch work.
                from activebench.campaign_summary import interrupted_report_dir
                write_results(root, recipe, output_dir=interrupted_report_dir(root, statuses))
    summary = progress(root)
    summary['evaluation'] = evaluation
    write_json(Path(root)/'summary.json', summary)
    print(json.dumps({key:summary[key] for key in ('denominator','counts','offline_counts','reference_assets_ready')}), flush=True)
    return 0 if evaluation['eval_error_count'] == 0 and all(
        row.get('offline_reconstruction')=='completed' or row['acquisition']=='unsupported_not_started'
        for row in summary['cells']) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['prepare','execute','status'])
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--iterations', type=int, default=3000, help='common gsplat iterations only')
    parser.add_argument('--offline-backend', choices=['gsplat','raum-native'], default='gsplat')
    parser.add_argument('--collision-proxies', type=Path, help='Complete frozen four-scene collision proxy catalog JSON')
    parser.add_argument('--benchmark-metrics', choices=['activebench_metrics_v1', 'none'], default='activebench_metrics_v1')
    parser.add_argument('--dynamic-frame-threshold', type=float, default=.10)
    parser.add_argument('--collision-response', choices=['prefix_cutoff_v1', 'reject_whole_action_v1', 'lookahead_stop_v1'], default=CAMPAIGN_COLLISION_RESPONSE)
    parser.add_argument('--backend-options', default='{}', help='Frozen backend-specific JSON options')
    parser.add_argument('--native-deadline-policy', choices=['none','completed_operation_v1','final_gaussian_v1'], default='none')
    parser.add_argument('--capture-persistence-policy', choices=['causal_required_async_eval_v1','causal_required_async_sensor_v1'],
                        default='causal_required_async_eval_v1',
                        help='historical overnight default; the platform default is causal_required_async_sensor_v1')
    parser.add_argument('--sensor-writer-io-workers', type=int, default=1,
                        help='historical overnight default; written explicitly into the frozen episodes')
    parser.add_argument('--evaluator-writer-io-workers', type=int, default=1)
    parser.add_argument('--terminal-owner-policy', choices=['inherited_tag_v1', 'inherited_no_new_privs_v2'], default='inherited_tag_v1')
    parser.add_argument('--points',type=int,default=24); parser.add_argument('--resolution',type=int,default=512)
    parser.add_argument('--surface-spacing',type=float,default=2.)
    parser.add_argument('--surface-points-per-frame',type=int,default=4000)
    parser.add_argument('--reference-seed',type=int,default=20260727)
    parser.add_argument('--execute',action='store_true',help='launch reference preparation with prepare')
    parser.add_argument('--prepare',action='store_true',help='prepare missing references before execution')
    parser.add_argument('--wait-for-gpu-seconds',type=float,default=0.,
                        help='bounded prelaunch queue; two idle observations required')
    args = parser.parse_args(argv)
    root = args.root.expanduser().absolute()
    try:
        if args.command=='status':
            print(json.dumps(progress(root)),flush=True); return 0
        with campaign_lock(root):
            if args.command=='prepare':
                from activebench.eval.benchmark_metrics import metric_policy
                recipe = freeze_inputs(root,archive=args.archive,iterations=args.iterations,
                    offline_backend=args.offline_backend,native_deadline_policy=args.native_deadline_policy,
                    backend_options=json.loads(args.backend_options), collision_proxies=args.collision_proxies,
                    capture_persistence_policy=args.capture_persistence_policy, sensor_writer_io_workers=args.sensor_writer_io_workers,
                    evaluator_writer_io_workers=args.evaluator_writer_io_workers,
                    terminal_owner_policy=args.terminal_owner_policy,
                    benchmark_metrics=(metric_policy(args.dynamic_frame_threshold) if args.benchmark_metrics != 'none' else None),
                    collision_response=(args.collision_response if args.benchmark_metrics != 'none' else None),
                    points=args.points,resolution=args.resolution,surface_spacing=args.surface_spacing,
                    surface_points_per_frame=args.surface_points_per_frame,reference_seed=args.reference_seed)
                print(json.dumps({'denominator':56,'reference_commands':prepare_commands(root,recipe)}),flush=True)
                if args.execute: prepare_references(root,recipe)
                return 0
            recipe=json.loads((root/'overnight.json').read_text())
            if args.wait_for_gpu_seconds:
                validate_frozen(root,recipe)
                wait_for_gpu(root,args.wait_for_gpu_seconds)
            return execute(root,recipe,prepare=args.prepare)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        # Preserve machine-readable failure without changing any frozen recipe.
        if root.exists() and (root/'overnight.json').exists() and args.command != 'status':
            failure_path = root/('error-' + str(os.getpid()) + '.json')
            if not failure_path.exists():
                write_json(failure_path, {'error':type(exc).__name__, 'message':str(exc)})
        print(json.dumps({'error':type(exc).__name__,'message':str(exc)}),flush=True)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
