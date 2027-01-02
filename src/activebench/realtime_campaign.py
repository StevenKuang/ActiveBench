"""Sequential actual-wall acquisitions with an immutable, failure-inclusive roster."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from activebench import workspace_box
from activebench.configuration import digest, file_digest, write_json
from activebench.episode import CAMPAIGN_COLLISION_RESPONSE
from activebench.campaign_output import SCHEMA as OUTPUT_LAYOUT
from activebench.entry_tables import table as entry_table

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOTS = ('src', 'native', 'third_party/r3con')
# Entries that run without the reference method's sources: a campaign of these alone guards the platform only.
INDEPENDENT_BASELINES = entry_table('campaign.independent_baselines', {
    'random', 'activegamer-adapter-v2', 'magician-adapter-v3', 'trace',
    'random-public-v1', 'activegs-native-loop-v1', 'r3con-pano-native-loop-v1', 'gavis-public-api-v1',
    'fisherrf-public-api-v1'})
# Declared per-method process environment (`method_environments:` in --method-config, e.g.
# configs/container/methods.yaml): only method-owned selectors. Ownership tags, transport, ROS,
# interpreter search paths, GPU selection and the other platform ACTIVEBENCH_* selectors stay
# platform-owned and identical for every cell.
METHOD_ENVIRONMENT_PREFIXES = ('RAUM_NATIVE_', 'RAUM_')
METHOD_ENVIRONMENT_KEYS = frozenset({
    'ACTIVEBENCH_GS_EXPORT_TIMING', 'ACTIVEBENCH_HOST_PUBLICATION_TIMING',  # read only by raum
    'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE',
    'HF_HOME', 'HF_HUB_OFFLINE', 'TORCH_HOME'})
# The declared variables apply to the whole acquisition stage of that method's cells (host,
# ROS sidecar and method worker), as raum.launch.environment() applies a recipe's
# environment block to its host command; inherited RAUM_NATIVE_*/RAUM_* values are removed first.
METHOD_ENVIRONMENT_POLICY = 'declared_acquisition_stage_v1'
# raum with continuous_motion issues commands while moving; its recipe flies
# realtime.anchor_motion_policy anchored (configs/activebench/apartment_1_d0_anchored.yaml).
CONTINUOUS_MOTION_ANCHOR_POLICY = 'raum_continuous_motion_anchored_v1'


def validate_method_environments(environments, methods):
    """Frozen {alias: {NAME: value}} for selected aliases; refuse platform-owned names."""
    if environments is None:
        return {}
    if not isinstance(environments, dict) or any(alias not in methods for alias in environments):
        raise ValueError('method environments must map selected method aliases to variable mappings')
    result = {}
    for alias, variables in environments.items():
        if not isinstance(variables, dict) or not variables:
            raise ValueError('method environment of %s must be a nonempty mapping' % alias)
        for name, value in variables.items():
            if (not isinstance(name, str) or not name.isidentifier() or name.upper() != name
                    or not (name in METHOD_ENVIRONMENT_KEYS or name.startswith(METHOD_ENVIRONMENT_PREFIXES))):
                raise ValueError('method environment of %s may set only method-owned selectors: %r' % (alias, name))
            if not isinstance(value, str) or '\0' in value:
                raise ValueError('method environment values must be strings: %s.%s' % (alias, name))
        result[alias] = dict(sorted(variables.items()))
    return result


def load_method_environments(path, methods):
    """Read the method config's optional top-level `method_environments` for the selected aliases."""
    from activebench.configuration import load_yaml
    catalog = load_yaml(path)
    declared = catalog.get('method_environments', {})
    if declared is None:
        declared = {}
    if not isinstance(declared, dict) or set(declared) - set(catalog.get('methods', {})):
        raise ValueError('method_environments must name methods of the same method config')
    return {alias: variables for alias, variables in declared.items() if alias in methods}


def cell_environment(cell, base=None):
    """Acquisition-stage environment of one frozen cell; None inherits the owner's unchanged."""
    declared = cell['identity_data'].get('method_environment')
    if declared is None:
        return None, []
    if declared.get('policy') != METHOD_ENVIRONMENT_POLICY:
        raise ValueError('unsupported frozen method environment policy')
    base = os.environ if base is None else base
    prefixes = tuple(declared['removed_inherited_prefixes'])  # as frozen, not the current constant
    removed = sorted(name for name in base if name.startswith(prefixes))
    environment = {name: value for name, value in base.items() if name not in removed}
    environment.update(declared['variables'])
    return environment, removed


def guarded_source(identity, scope):
    """Exclude only independently unimported method/viewer code from the guard.

    The complete identities are still retained before and after each run.
    Unknown/custom factories retain the conservative full-checkout guard.
    """
    if scope != 'independent_baselines_v1':
        return identity
    from activebench.method_packages import source_packages
    method_sources = tuple('src/%s/' % package for package in source_packages())
    return {name: value for name, value in identity.items() if not (
        name.startswith(method_sources) or name.startswith('src/activebench/visualization/'))}


def source_identity(root=ROOT):
    """Hash maintained source, including dirty/untracked files, without asset traversal."""
    names = {'scripts/run_benchmark.py', 'scripts/prepare_collision_proxy.py',
             'scripts/check_collision_proxy.py'}
    suffixes = {'.py', '.cpp', '.cc', '.c', '.cu', '.cuh', '.h', '.hpp', '.yaml', '.yml', '.json', '.toml', '.cmake'}
    for relative in SOURCE_ROOTS:
        for directory, folders, files in os.walk(root / relative, followlinks=False):
            folders[:] = [name for name in folders if name not in {'__pycache__', '.git', 'build', 'dist', '.pytest_cache'}]
            for name in list(folders):
                path = Path(directory) / name
                if path.is_symlink():
                    names.add(str(path.relative_to(root)))
                    folders.remove(name)
            for name in files:
                path = Path(directory) / name
                if path.is_symlink() or path.suffix in suffixes or name == 'CMakeLists.txt':
                    names.add(str(path.relative_to(root)))
    # Keep one fingerprint per independently guarded package, not a copy of
    # every header path in every cell. Each digest includes paths as well as bytes.
    result, groups = {}, {}
    for name in sorted(names):
        path = root / name
        if path.is_symlink():
            result[name] = {'symlink': os.readlink(path)}
        elif path.is_file():
            if name.startswith('src/activebench/visualization/'):
                group = 'src/activebench/visualization/'
            elif name.startswith('src/') and len(path.relative_to(root).parts) > 2:
                group = 'src/' + name.split('/')[1] + '/'
            else:
                group = name.split('/')[0] + '/'
            groups.setdefault(group, {})[name] = file_digest(path)
        else:
            result[name] = {'missing': True}
    for group, files in groups.items():
        result[group] = dict(files=len(files), sha256=digest(files))
    return result


def source_changed_since_freeze(cell, current, scope):
    """External file factories can be outside the platform source directories."""
    identity = cell['identity_data']
    if guarded_source(current, scope) != guarded_source(identity['source'], scope):
        return True
    method = identity.get('method') or {}
    if 'method_config_sha256' in identity:
        config = Path(method['options']['config_path'])
        if not config.is_file() or file_digest(config) != identity['method_config_sha256']:
            return True
    expected = method.get('source_sha256')
    if expected is not None:
        source = Path(method['agent'].rsplit(':', 1)[0])
        return not source.is_file() or file_digest(source) != expected
    return False


def _apply_episode_deadline_freshness(runtime, max_sim_time):
    """Episode-length source age and TTL with a FIFO retaining every RGB/decision."""
    from activebench.realtime_protocol import RealtimeConfig
    defaults = RealtimeConfig()
    budget = float(max_sim_time)
    runtime['max_source_age_s'] = budget
    runtime['action_ttl_s'] = budget
    retention = math.ceil(budget * (float(runtime.get('rgb_hz', defaults.rgb_hz)) +
                                    float(runtime.get('decision_hz', defaults.decision_hz)))) + 2
    runtime['max_rgb_queue'] = max(runtime.get('max_rgb_queue', defaults.max_rgb_queue), retention)


def plan_campaign(selected, methods, out_dir, *, habitat_python, ros_python,
                  transport='ros2_v1', budget_seconds=None, track='minimal_required_gt_v1',
                  sources=None, native_deadline_policy='none',
                  offline_backend='none', offline_iterations=30000, offline_resolution=None,
                  assets_dir=None, asset_record=None, regional_dir=None, regional_record=None,
                  habitat_python_by_scene=None, unsupported_cells=None,
                  offline_backend_options=None, terminal_owner_policy=None,
                  evaluate_native_final=False, benchmark_metrics=None, collision_response=None,
                  output_layout=OUTPUT_LAYOUT, method_environments=None):
    from activebench.campaign_output import validate_cell_names
    from activebench.registry import method_owned_freshness as owns_freshness
    method_environments = validate_method_environments(copy.deepcopy(method_environments), methods)
    if benchmark_metrics is not None:
        from activebench.eval.benchmark_metrics import validate_policy
        validate_policy(benchmark_metrics)
    if collision_response not in (None, 'prefix_cutoff_v1', 'reject_whole_action_v1', 'lookahead_stop_v1'):
        raise ValueError('unsupported collision response')
    if output_layout not in (None, OUTPUT_LAYOUT):
        raise ValueError('unsupported campaign output layout')
    from activebench.realtime_protocol import RealtimeConfig
    if terminal_owner_policy is not None:
        RealtimeConfig(terminal_owner_policy=terminal_owner_policy)
    habitat_python_by_scene = copy.deepcopy({} if habitat_python_by_scene is None else habitat_python_by_scene)
    unsupported_cells = copy.deepcopy({} if unsupported_cells is None else unsupported_cells)
    if not isinstance(habitat_python_by_scene, dict) or any(
            not isinstance(scene, str) or not isinstance(entry, str) or not Path(entry).is_absolute()
            for scene, entry in habitat_python_by_scene.items()):
        raise ValueError('scene interpreters must map scene names to absolute entry paths')
    if not isinstance(unsupported_cells, dict) or any(
            not isinstance(key, str) or not isinstance(reason, str) or not reason.strip()
            for key, reason in unsupported_cells.items()):
        raise ValueError('unsupported cells require nonempty predeclared reasons')
    if offline_backend not in ('none', 'gsplat', 'raum-native'):
        raise ValueError('common offline backend must be none, gsplat or raum-native')
    if offline_iterations <= 0:
        raise ValueError('offline iterations must be positive')
    if offline_backend_options is not None and not isinstance(offline_backend_options, dict):
        raise ValueError('offline backend options must be a mapping')
    backend_options = json.loads(json.dumps(offline_backend_options or {}, allow_nan=False))
    if offline_backend != 'none' and not assets_dir:
        raise ValueError('offline evaluation requires frozen --assets-dir references')
    recipe = dict(backend=offline_backend, iterations=offline_iterations,
                  backend_options=backend_options,
                  resolution=list(offline_resolution) if offline_resolution else None,
                  input_selection='recorded_greedy_minimum_gap_1s_v1' if offline_backend == 'gsplat' else 'all_recorded_cadence_v1',
                  acquisition_budget_excluded=True, native_fallback=False,
                  assets_dir=str(Path(assets_dir).expanduser().absolute()) if assets_dir else None, assets=asset_record)
    if benchmark_metrics is not None:
        recipe['benchmark_metrics'] = copy.deepcopy(benchmark_metrics)
    if regional_dir is not None:
        if offline_backend == 'none':
            raise ValueError('regional evaluation requires a common offline backend')
        from activebench.campaign import validate_regional_assets
        measured = validate_regional_assets(Path(regional_dir), selected)
        if regional_record is not None and measured != regional_record:
            raise ValueError('regional assets differ from the supplied frozen record')
        recipe.update(regional_dir=str(Path(regional_dir).expanduser().absolute()),
                      regional_assets=measured,
                      regional_scoring='same_exported_map_eval_only_v1')
    elif regional_record is not None:
        raise ValueError('regional record requires regional directory')
    if evaluate_native_final:
        if offline_backend == 'none' or native_deadline_policy != 'final_gaussian_v1':
            raise ValueError('native final evaluation requires offline references and final_gaussian_v1 export')
        recipe['native_final_evaluation'] = 'existing_export_eval_only_v1'
    if native_deadline_policy not in ('none', 'completed_operation_v1', 'final_gaussian_v1'):
        raise ValueError('unsupported native deadline policy')
    if track != 'minimal_required_gt_v1':
        raise ValueError('only minimal_required_gt_v1 is currently qualified for planning')
    if transport != 'ros2_v1':
        raise ValueError('unsupported transport')
    if budget_seconds is not None and (not math.isfinite(budget_seconds) or budget_seconds <= 0):
        raise ValueError('budget must be finite and positive')
    out_dir = Path(out_dir).absolute()
    sources = source_identity() if sources is None else sources
    source_scope = ('independent_baselines_v1' if all(
        method['agent'] in INDEPENDENT_BASELINES for method in methods.values()) else 'full_checkout_v1')
    cells = []
    for scene_cell, config_path, original in selected:
        payload = copy.deepcopy(original)
        regional_payload = copy.deepcopy(original)
        if budget_seconds is not None:
            regional_payload.setdefault('episode', {})['max_sim_time'] = budget_seconds
        scene_name = payload.get('campaign', {}).get('scene')
        cell_habitat_python = habitat_python_by_scene.get(scene_name, str(habitat_python))
        episode = payload.setdefault('episode', {})
        if collision_response is not None and episode.get('collision') == 'swept3d_v1':
            episode['collision_response'] = collision_response
            regional_payload.setdefault('episode', {})['collision_response'] = collision_response
            if collision_response == 'lookahead_stop_v1':
                # Every frozen cell declares the look-ahead parameters; a source config without them keeps the defaults.
                for target in (episode, regional_payload['episode']):
                    for key, value in lookahead_parameter_defaults(payload.get('motion')).items():
                        target.setdefault(key, value)
        realtime = episode.get('realtime', {})
        if terminal_owner_policy is not None and (terminal_owner_policy != 'inherited_tag_v1' or 'terminal_owner_policy' in realtime):
            episode.setdefault('realtime', {})['terminal_owner_policy'] = terminal_owner_policy
        RealtimeConfig(terminal_owner_policy=episode.get('realtime', {}).get('terminal_owner_policy', 'inherited_tag_v1'))
        if episode.get('input_mode', 'minimal') != 'minimal':
            raise ValueError('common comparison requires per-method minimal inputs')
        if episode.get('clock_mode') != 'realtime_wall_v1':
            raise ValueError('actual-wall campaigns require explicit realtime_wall_v1 configs')
        # Availability is common; actual delivery remains MethodInfo-masked.
        # This supplies required depth without granting it to RGB/IMU methods.
        episode['provide_depth'] = True
        if 'max_sim_time' not in episode:
            from activebench.episode import EpisodeSpec
            episode['max_sim_time'] = EpisodeSpec.__dataclass_fields__['max_sim_time'].default
        if budget_seconds is not None:
            episode['max_sim_time'] = budget_seconds
        if regional_dir is not None:
            from activebench.configuration import cell_identity
            name, difficulty, seed = cell_identity(regional_payload)
            group = '%s__s%d' % (name, seed)
            if recipe['regional_assets'].get(group, {}).get('config_digests', {}).get(difficulty) != digest(regional_payload):
                raise ValueError('regional labels do not match effective campaign duration/configuration: ' + group)
        for alias, original_method in methods.items():
            validate_cell_names(scene_cell, alias)
            method = copy.deepcopy(original_method)
            cell_payload = copy.deepcopy(payload)
            method_owned_freshness = owns_freshness(method['agent'])
            freshness_policy = 'method_configured_v1'
            episode_override = None
            if method['agent'] == 'raum' or not method_owned_freshness:
                # Legacy baselines have no common 2-second SLA. Their original
                # anchors stay fixed, and every accepted command ends no later
                # than the one acquisition deadline. RAUM gets the same
                # episode-length age/TTL/retention plus its launcher contract
                # (raum.launch.validate_source_age_contract, 300 s
                # campaign: 300/300, no_upper_bound_v1, queue 3602); its
                # estimated-pose anchors stay stationary unless its options
                # declare continuous_motion (below). RAUM keeps each
                # executed route prefix 0.5 s inside this TTL.
                runtime = cell_payload['episode'].setdefault('realtime', {})
                _apply_episode_deadline_freshness(runtime, cell_payload['episode']['max_sim_time'])
                freshness_policy = 'episode_deadline_only_v1'
                if method['agent'] == 'raum':
                    runtime['pose_source_age_policy'] = 'no_upper_bound_v1'
                    # Runtime side only: the method options come from --method-config, so the platform does not
                    # claim the launcher's campaign_budget_source_age_v1 recipe contract for the cell.
                    freshness_policy = 'episode_deadline_no_upper_bound_v1'
                    if method.get('options', {}).get('continuous_motion') is True:
                        # Per-method episode override, frozen in this cell's episode and identity
                        # only: a continuous-motion raum commands while moving, which the
                        # default stationary policy rejects. Baseline cells keep the episode's
                        # policy; runs with different policies are different embodiments.
                        declared = runtime.get('anchor_motion_policy')
                        if declared not in (None, 'anchored'):
                            raise ValueError('%s declares anchor_motion_policy %r; %s declares continuous_motion'
                                             % (scene_cell, declared, alias))
                        runtime['anchor_motion_policy'] = 'anchored'
                        episode_override = dict(policy=CONTINUOUS_MOTION_ANCHOR_POLICY,
                            realtime=dict(anchor_motion_policy='anchored'), episode_declared=declared)
            if method['agent'] in ('magician', 'magician-adapter-v3') and assets_dir:
                method.setdefault('options', {}).setdefault('surface_samples_path', str(
                    Path(assets_dir).expanduser().absolute() / 'surface' / (scene_cell.rsplit('__', 2)[0] + '.npz')))
            if method['agent'] == 'activegamer-adapter-v2':
                # The released configuration of the scene's dataset, frozen into this cell's identity.
                from activebench.adapters.activegamer_adapter_v2 import resolve_cell_options
                method['options'] = resolve_cell_options(method['agent'], method.get('options', {}),
                                                         cell_payload.get('habitat', {}))
            key = scene_cell + '__' + alias
            cell_root = out_dir / 'cells' / key
            command = [cell_habitat_python, str(ROOT / 'scripts/run_benchmark.py'),
                       '--config', str(cell_root / 'episode.yaml'), '--agent', method['agent'],
                       '--out', str(cell_root / 'episode'), '--realtime-transport', transport,
                       '--ros-python', str(ros_python), '--ros-sensor-payloads', '--native-deadline-policy', native_deadline_policy, '--agent-options',
                       json.dumps(method.get('options', {}), sort_keys=True, allow_nan=False)]
            if method.get('python'):
                command += ['--agent-python', method['python']]
            elif method.get('environment') == 'inline':
                # The realtime runtime always owns an isolated method process.
                # Model-free baselines use the qualified public ROS interpreter.
                command += ['--agent-python', str(ros_python)]
            elif method.get('environment'):
                command += ['--agent-env', method['environment']]
            identity_data = dict(config=cell_payload, method=method, source=sources,
                                 source_guard_scope=source_scope,
                                 habitat_python=cell_habitat_python, ros_python=str(ros_python),
                                 declared_unsupported_reason=unsupported_cells.get(key),
                                 transport=transport, track=track, native_deadline_policy=native_deadline_policy,
                                 offline_recipe=recipe, ros_sensor_payloads=True,
                                 action_freshness_policy=freshness_policy,
                                 input_policy='per_method_minimal_required_gt_v1')
            if (cell_payload.get('motion') or {}).get('dynamics') is not None:
                # Declared dynamics carry run-time cross-checks (EpisodeSpec: realtime_wall_v1, no navmesh, no
                # reject_whole_action_v1, look-ahead brake == A, reaction >= tau + 0.05 s); validate the effective cell
                # before anything is frozen, so a refused combination never becomes a campaign of failed cells.
                from activebench.episode import EpisodeSpec
                try:
                    EpisodeSpec.from_dict(cell_payload)
                except ValueError as error:
                    raise ValueError('%s: %s' % (key, error)) from error
            # Added only where they apply, so cells without them keep their previous identity.
            if method['agent'] == 'raum' and method.get('options', {}).get('config_path'):
                # The launch YAML is already resolved into options. The native
                # settings referenced by that YAML are read later by the worker.
                identity_data['method_config_sha256'] = file_digest(method['options']['config_path'])
            if episode_override is not None:
                identity_data['episode_override'] = episode_override
            if alias in method_environments:
                identity_data['method_environment'] = dict(policy=METHOD_ENVIRONMENT_POLICY,
                    variables=method_environments[alias], removed_inherited_prefixes=list(METHOD_ENVIRONMENT_PREFIXES))
            # ACTIVEBENCH_WORKSPACE_BOX_POLICY of this owner, which every cell inherits: nothing under scene_v1
            # (the default); under another campaign policy, the policy that applies to this cell's method.
            identity_data.update(workspace_box.identity_entry(method['agent']))
            cells.append(dict(key=key, scene_cell=scene_cell, alias=alias, identity=digest(identity_data), identity_data=identity_data,
                              source_config=str(config_path), command=command, config=cell_payload,
                              habitat_python=cell_habitat_python,
                              declared_unsupported_reason=unsupported_cells.get(key)))
    if not cells:
        raise ValueError('campaign denominator cannot be empty')
    if len({cell['key'] for cell in cells}) != len(cells):
        raise ValueError('duplicate campaign cell')
    if set(unsupported_cells) - {cell['key'] for cell in cells}:
        raise ValueError('unsupported cell declaration names unknown campaign cells')
    plan = dict(schema='activebench_realtime_campaign_v1', track=track,
                identity=digest(cells), denominator=len(cells), offline_recipe=recipe, cells=cells)
    if output_layout is not None:
        plan['output_layout'] = output_layout
    from activebench.motion_dynamics import MotionDynamics

    def _declared(cell):
        block = (cell['config'].get('motion') or {}).get('dynamics')
        return None if block is None else MotionDynamics.from_dict(block).declaration()
    declared = {json.dumps(_declared(cell), sort_keys=True) for cell in cells}
    if len(declared) > 1:
        raise ValueError('campaign cells declare different motion dynamics (one platform version per campaign)')
    dynamics = (cells[0]['config'].get('motion') or {}).get('dynamics')
    if dynamics is not None:
        plan['motion_dynamics'] = dict(_declared(cells[0]),
            scope='every cell executes its commands within these limits')
    if collision_response == 'lookahead_stop_v1':
        plan['collision_protocol'] = LOOKAHEAD_PROTOCOL if dynamics is None else LOOKAHEAD_DYNAMICS_PROTOCOL
    return plan


# Declared with every lookahead_stop_v1 campaign plan.
LOOKAHEAD_PROTOCOL = dict(
    name='lookahead_stop_v1',
    parameters='per cell episode: collision_lookahead_s, collision_reaction_s, collision_brake_decel_m_s2',
    safety_layer='oracle, identical for every method: scene geometry from the evaluator collision proxy, actors from '
                 'their recorded future bodies over collision_lookahead_s',
    method_feedback='the command is braked to rest and ended; reason lookahead_stop only, no obstacle class, distance, '
                    'time to contact or geometry; the method replans',
    not_prevented='actors walking into a hovering, turning or just-stopped vehicle (recorded by the elapsed-interval '
                  'sweep)',
    escape='an obstacle the vehicle already touches at the start of a motion cuts it only where it would bring the '
           'vehicle closer to it than at the start: static proxy voxels and world-box faces in every elapsed interval '
           'and look-ahead piece (the vehicle may leave or hold, never go deeper; touching and deeper within a 1e-12 m '
           'roundoff tolerance; a push deeper is cut at its start, an impact but not a new contact onset; static '
           'escape, 2026-11-09), actors already touching it not at all; every other obstacle cuts as before',
    contact_placement='a cut holds the vehicle at the latest executed pose clear of the static proxy: placed where the '
                      'executed position reaches the elapsed chord\'s safe fraction (the brake\'s decelerating clock '
                      'bisected, committed vertices as its knots), then backed off along the executed path, never '
                      'before the interval start; a stop at the '
                      'first control instant of a start from rest holds the vehicle where it is; static contact onsets '
                      'by contact continuity (one per contact whichever voxel; a re-contact from the unchanged held '
                      'pose of the last static cut is not a new onset) (contact placement fixes, 2026-11-09)')


# lookahead_stop_v1 under declared motion dynamics: the brake is the control delay plus the
# jerk-limited stop along the executed path, and the method is never told of the stop.
LOOKAHEAD_PROTOCOL.update(
    purpose='keeps every method flyable (stopped before contact, the method replans); not an avoidance test',
    safety_statistics='look-ahead stops by kind per started motion command and per 100 m; contact episodes moving / hovering and GT-visible contacts per 300 s; avoidable stops (route_conflict_v1) are a diagnostic',
    known_limitations='collision proxies are thicker than the render in places, so static stops come earlier than the declared body clearance; identical for every method',
)

LOOKAHEAD_DYNAMICS_PROTOCOL = dict(LOOKAHEAD_PROTOCOL,
    brake='control delay tau, then the minimum jerk-limited stop along the executed path at the declared A and J '
          '(collision_brake_decel_m_s2 == A)',
    method_feedback='none: the command ends as an ordinary completion or supersession; the stop reason, timing and '
                    'location stay in platform statistics only; the method replans from its own observations',
    contact_placement='a cut (an impact) holds the vehicle at the latest executed pose clear of the static proxy: '
                      'placed by chord progress, then backed off along the executed path (a curved piece\'s chord '
                      'sagitta), never before the interval start; '
                      'static contact onsets by contact continuity (one per contact whichever voxel; a re-contact from '
                      'the unchanged held pose of the last static cut is not a new onset); lookahead_stop brake_s is '
                      'the body\'s brake, rotation_rest_s until every rotation axis is at rest (contact placement '
                      'fixes, 2026-11-09)')


def lookahead_parameter_defaults(motion=None):
    """The EpisodeSpec defaults of the three look-ahead parameters (the values a config without them runs with);
    with declared motion dynamics the brake deceleration defaults to their max_acceleration_m_s2."""
    from dataclasses import fields
    from activebench.episode import EpisodeSpec
    names = ('collision_lookahead_s', 'collision_reaction_s', 'collision_brake_decel_m_s2')
    defaults = {f.name: f.default for f in fields(EpisodeSpec) if f.name in names}
    dynamics = (motion or {}).get('dynamics') if isinstance(motion, dict) else None
    if dynamics is not None:
        from activebench.motion_dynamics import MotionDynamics
        defaults['collision_brake_decel_m_s2'] = MotionDynamics.from_dict(dynamics).A
    return defaults


def prepare_campaign(plan, out_dir):
    """Freeze the entire denominator before launching any subprocess."""
    import yaml
    root = Path(out_dir)
    from activebench.campaign_output import initialize_output
    receipt = root / 'campaign.json'
    if receipt.exists():
        if json.loads(receipt.read_text()) != plan:
            raise ValueError('campaign identity changed; choose a new --out-dir')
        for cell in plan['cells']:
            folder = root / 'cells' / cell['key']
            if json.loads((folder / 'benchmark-run.json').read_text()) != cell:
                raise ValueError('cell identity changed: ' + cell['key'])
            if yaml.safe_load((folder / 'episode.yaml').read_text()) != cell['config']:
                raise ValueError('frozen episode changed: ' + cell['key'])
        initialize_output(plan, root)
        return
    if root.exists() and any(root.iterdir()):
        raise ValueError('untracked existing campaign output; choose a new --out-dir')
    root.mkdir(parents=True, exist_ok=True)
    for cell in plan['cells']:
        folder = root / 'cells' / cell['key']
        folder.mkdir(parents=True)
        write_json(folder / 'benchmark-run.json', cell)
        (folder / 'episode.yaml').write_text(yaml.safe_dump(cell['config'], sort_keys=False))
        write_json(folder / 'status.json', dict(acquisition='planned',
                   native_deadline_map='not_measured', offline_reconstruction='not_requested'))
    write_json(receipt, plan)
    initialize_output(plan, root)


def gpu_compute_apps():
    """Observe shared GPU compute ownership without terminating any process."""
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name',
                             '--format=csv,noheader,nounits'], capture_output=True,
                            text=True, timeout=5, check=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


MACHINE_BUSY_LOAD_PER_CORE = .5    # 1-minute load average per core above this blocks a launch
MACHINE_BUSY_GPU_UTIL_PCT = 20.    # GPU utilisation (two 1 s samples) above this blocks a launch
# A declared campaign lane (parallel lanes on multi-GPU machines): the launcher runs with
# ACTIVEBENCH_LANE=<label> and a CPU affinity that is the lane (taskset; one GPU visible to the container). The host's
# load average then counts the other lanes of the same machine, so the CPU part of the gate observes this lane's own
# CPUs instead: their busy fraction over the check's window, against the same per-core limit. Without the
# declaration the gate is unchanged.
LANE_ENVIRONMENT = 'ACTIVEBENCH_LANE'
LANE_CPU_SCOPE = 'lane_affinity_busy_fraction_v1'
HOST_CPU_SCOPE = 'host_load_average_1min_v1'
LANE_CPU_WINDOW_S = 2.             # the lane's CPUs are observed for at least this long


def cpu_times(cpus, path='/proc/stat'):
    """(busy, total) jiffies summed over the given CPUs; idle and iowait are not busy."""
    wanted = {'cpu%d' % cpu for cpu in cpus}
    busy = total = 0
    with open(path) as stream:
        for line in stream:
            fields = line.split()
            if fields and fields[0] in wanted:
                values = [int(value) for value in fields[1:9]]   # user nice system idle iowait irq softirq steal
                total += sum(values)
                busy += sum(values) - values[3] - values[4]
    return busy, total


def machine_idle_check(load_per_core=MACHINE_BUSY_LOAD_PER_CORE, gpu_util_pct=MACHINE_BUSY_GPU_UTIL_PCT):
    """Observe whether the machine is idle enough for an actual-wall acquisition: 1-minute load average per
    core and GPU utilisation. Returns the measurements and `busy_reason` (None when idle). Never terminates
    anything. In a declared lane (`LANE_ENVIRONMENT`) the CPU criterion is the busy fraction of the lane's own
    CPUs (the process affinity); the host load average is still recorded.

    A guard only, not a diagnosed cause: sensor ticks are also lost when the owner loop itself stalls (an
    inline static collision scan once cost 138 to 209 s of a 300 s flight), which no idle machine prevents."""
    cores = os.cpu_count() or 1
    try:
        load = os.getloadavg()[0]
    except (OSError, AttributeError):
        load = None
    lane = os.environ.get(LANE_ENVIRONMENT) or None
    lane_cpus = lane_before = None
    if lane is not None:
        try:
            lane_cpus = sorted(os.sched_getaffinity(0))
            lane_before = cpu_times(lane_cpus)
        except (OSError, AttributeError, ValueError):
            lane_cpus = lane_before = None
        lane_started = time.monotonic()
    util = None
    try:
        samples = []
        for _ in range(2):
            result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                                    capture_output=True, text=True, timeout=5, check=True)
            samples.append(max(float(x) for x in result.stdout.split() if x.strip()))
            time.sleep(1.)
        util = max(samples)
    except (subprocess.SubprocessError, ValueError, OSError):
        util = None
    lane_busy = None
    if lane is not None and lane_before is not None:
        remaining = LANE_CPU_WINDOW_S - (time.monotonic() - lane_started)
        if remaining > 0:
            time.sleep(remaining)
        try:
            lane_after = cpu_times(lane_cpus)
            if lane_after[1] > lane_before[1]:
                lane_busy = (lane_after[0] - lane_before[0]) / (lane_after[1] - lane_before[1])
        except (OSError, ValueError):
            lane_busy = None
    reason = None
    if lane is not None:
        # An unobserved lane (no affinity or /proc/stat reading) does not pass as idle.
        if lane_busy is None:
            reason = 'machine_busy_load_unobserved'
        elif lane_busy > load_per_core:
            reason = 'machine_busy_load'
    elif load is not None and load > load_per_core * cores:
        reason = 'machine_busy_load'
    if reason is None and util is not None and util > gpu_util_pct:
        reason = 'machine_busy_gpu'
    result = dict(load_average_1min=load, cores=cores, gpu_utilization_pct=util, load_limit=load_per_core * cores,
                  gpu_util_limit_pct=gpu_util_pct, busy_reason=reason,
                  cpu_scope=LANE_CPU_SCOPE if lane is not None else HOST_CPU_SCOPE)
    if lane is not None:
        result.update(lane=lane, lane_cpus=lane_cpus, lane_cpu_busy_fraction=lane_busy,
                      lane_cpu_busy_limit=load_per_core)
    return result


LAUNCH_MACHINE_CHECK = machine_idle_check   # the gate real campaign launches take (tests substitute)


def qualified_cleanup(status):
    cleanup = status.get('cleanup')
    measured = status.get('acquisition_process')
    if status.get('process_receipt_error') or (measured is not None and (
            not isinstance(measured, dict) or measured.get('remaining_owned_pids') != []
            or type(measured.get('returncode')) is not int
            or measured.get('terminated_owned_pids', []) != [])):
        return False
    if not (isinstance(cleanup, dict) and cleanup.get('reaped') is True
            and cleanup.get('threads_stopped') is True
            and cleanup.get('remaining_owned_pids') == []):
        return False
    # Historical receipts may contain only the three ownership fields above.
    # Once runtime evidence is present, never ignore a contradictory failure.
    if 'returncode' in cleanup and (type(cleanup['returncode']) is not int or cleanup['returncode'] != 0):
        return False
    if cleanup.get('signalled', []) != []:
        return False
    if ('worker_closed_receipt' in cleanup or 'worker_cleanup' in cleanup
            or cleanup.get('transport') in ('pipe', 'ros2_v1')):
        closed, worker = cleanup.get('worker_closed_receipt'), cleanup.get('worker_cleanup')
        if not isinstance(closed, dict) or closed.get('type') != 'closed':
            return False
        if 'cleanup' in closed:
            if not isinstance(worker, dict) or worker != closed['cleanup'] or worker.get('clean') is not True:
                return False
        elif worker is not None:  # Legacy blocking closed frames have no cleanup field.
            return False
    wire = cleanup.get('ros_wire')
    if wire is not None or cleanup.get('transport') == 'ros2_v1':
        if (not isinstance(wire, dict) or wire.get('error') is not None
                or wire.get('cleanup_error') is not None or any(wire.get(key) is not True for key in
                    ('cleanup_complete', 'executor_thread_stopped', 'cleanup_thread_stopped'))):
            return False
    return True


def clean_failed_acquisition_resources(status):
    """Allow scheduling after a reaped application error, never qualify its data.

    Error exits may omit the normal worker closed frame. In that narrow case
    require independent process, transport and both writer termination proofs.
    """
    process, cleanup = status.get('acquisition_process'), status.get('cleanup')
    if (status.get('acquisition') != 'failed' or status.get('process_receipt_error')
            or not isinstance(process, dict) or not isinstance(cleanup, dict)):
        return False
    for receipt in (process, cleanup):
        if (type(receipt.get('returncode')) is not int or receipt['returncode'] <= 0
                or receipt.get('remaining_owned_pids') != []
                or type(receipt.get('pgid')) is not int or receipt['pgid'] <= 0):
            return False
    if (process.get('terminated_owned_pids') != [] or cleanup.get('signalled') != []
            or cleanup.get('reaped') is not True or cleanup.get('threads_stopped') is not True):
        return False
    if not isinstance(cleanup.get('episode_id'), str) or not cleanup['episode_id']:
        return False  # runtime ownership-tag scan must have an episode identity
    # Do not reinterpret a malformed or explicitly unclean closed receipt.
    closed, worker = cleanup.get('worker_closed_receipt'), cleanup.get('worker_cleanup')
    if worker is not None or closed is not None:
        return False
    if cleanup.get('transport') != 'ros2_v1':
        return False
    wire = cleanup.get('ros_wire')
    if (not isinstance(wire, dict) or wire.get('error') is not None
            or wire.get('cleanup_error') is not None or any(wire.get(key) is not True for key in
                ('closed', 'cleanup_complete', 'executor_stopped',
                 'executor_thread_stopped', 'cleanup_thread_stopped'))):
        return False
    for name in ('required_sensor_writer', 'evaluator_writer'):
        writer = cleanup.get(name)
        if (not isinstance(writer, dict) or writer.get('process_integrity_pass') is not True
                or writer.get('returncode') != 0 or writer.get('remaining_owned_pids') != []
                or writer.get('forced_signals') != [] or writer.get('error') is not None
                or writer.get('failed_jobs') != 0 or writer.get('remaining_buffer_paths') != []
                or writer.get('pending_jobs') != 0
                or type(writer.get('accepted_jobs')) is not int
                or writer['accepted_jobs'] < 0
                or writer.get('accepted_jobs') != writer.get('completed_jobs')):
            return False
    from activebench.processes import group_members
    try:
        return all(group_members(pgid) == [] for pgid in {process['pgid'], cleanup['pgid']})
    except Exception:
        return False


def _existing_raum_final_model(folder, persistence):
    """Expose the authenticated method-owned terminal export without copying it."""
    result = dict(status='unavailable', provider='raum_existing_terminal_export',
                  additional_training=False, online_credit=False, acquisition_credit=False)
    auth = persistence.get('native_publication_authentication') or {}
    terminal = auth.get('terminal_export') or {}
    if not (persistence.get('complete') is True and terminal.get('present') is True
            and terminal.get('verified') is True):
        return dict(result, reason='no authenticated RAUM terminal Gaussian model')
    try:
        episode = (Path(folder) / 'episode').absolute()
        journal = Path(auth['journal_path'])
        directory = journal.parent / 'online_gaussians'
        if (not directory.resolve().is_relative_to(episode.resolve())
                or directory.is_symlink() or not journal.is_file()
                or not (directory / 'gaussians.npz').is_file()
                or not (directory / 'export.json').is_file()):
            raise ValueError('authenticated terminal export path is missing or outside the episode')
        return dict(result, status='exported', directory=str(directory),
                    artifact='gaussians.npz', method_receipt='export.json',
                    source_revision=terminal['source_revision'],
                    gaussian_count=terminal['gaussian_count'],
                    reused_existing_terminal_export=True)
    except (KeyError, TypeError, ValueError) as error:
        return dict(result, status='error', reason=str(error))


def _deduplicate_terminal_sensor_storage(folder, status, *, persistence_valid=True):
    """Share immutable sensor files only after the entire episode has exited.

    This runs in the campaign owner after subprocess export/checkpoint work, so
    its I/O never enters the acquisition clock or the method cleanup deadline.
    Storage errors remain separate from the acquisition's scientific outcome.
    """
    episode = Path(folder) / 'episode'
    process, cleanup = status.get('acquisition_process'), status.get('cleanup')
    stopped = (persistence_valid and not status.get('process_receipt_error')
        and isinstance(process, dict) and type(process.get('returncode')) is int
        and process.get('remaining_owned_pids') == []
        and type(process.get('pgid')) is int and process['pgid'] > 0
        and isinstance(cleanup, dict) and cleanup.get('reaped') is True
        and cleanup.get('threads_stopped') is True
        and cleanup.get('remaining_owned_pids') == [])
    if not stopped or not episode.is_dir():
        return dict(attempted=False, reason='episode_consumers_not_proven_stopped')
    try:
        from activebench.processes import group_members
        groups = {process['pgid']}
        if type(cleanup.get('pgid')) is int and cleanup['pgid'] > 0:
            groups.add(cleanup['pgid'])
        if any(group_members(group) for group in groups):
            return dict(attempted=False, reason='episode_process_group_still_alive')
        from activebench.common.sensor_storage import deduplicate_sensor_cache
        # PNG file hashes are immutable native witnesses. Terminal compaction
        # therefore shares only exact encoded bytes, including for RGB.
        receipt = deduplicate_sensor_cache(episode, consumers_stopped=True)
        path = episode / 'sensor-storage.json'
        write_json(path, receipt)
        return dict(attempted=True, receipt=str(path), schema=receipt['schema'],
            files_linked=receipt['files_linked'],
            estimated_reclaimed_bytes=receipt['estimated_reclaimed_bytes'],
            errors=len(receipt.get('errors', [])), acquisition_budget_excluded=True)
    except Exception as error:
        return dict(attempted=True, error=type(error).__name__ + ': ' + str(error),
                    acquisition_budget_excluded=True)


_STATUS_LOCK = __import__('threading').RLock()


def _save_status(plan, root, path, status):
    # Concurrent offline cells share the root progress file.
    with _STATUS_LOCK:
        write_json(path, status)
        from activebench.campaign_output import write_progress
        write_progress(plan, root)


class _PauseRequested(Exception):
    """The host will resume the frozen campaign before admitting another job."""


def _pause_point():
    # Only the managed benchmark sets this path. Never sample it in the flight loop.
    request = os.environ.get('ACTIVEBENCH_BENCH_PAUSE')
    if request and Path(request).is_file():
        raise _PauseRequested


def execute_campaign(plan, out_dir, *, run=subprocess.run, source_check=source_identity,
                     gpu_check=gpu_compute_apps, max_new_acquisitions=None, machine_check=None):
    if max_new_acquisitions is not None and (type(max_new_acquisitions) is not int or max_new_acquisitions <= 0):
        raise ValueError('max_new_acquisitions must be a positive integer')
    if plan.get('catalog_only') is True:
        raise ValueError('imported result catalog is read-only')
    prepare_campaign(plan, out_dir)
    statuses = []
    source_changed = False
    launch_block = None
    newly_started = 0
    terminal = ('completed', 'failed', 'interrupted', 'blocked_not_started', 'unsupported_not_started')
    for cell in plan['cells']:
        _pause_point()
        folder = Path(out_dir) / 'cells' / cell['key']
        status_path = folder / 'status.json'
        status = json.loads(status_path.read_text())
        if status['acquisition'] in terminal:
            statuses.append(status)
            if status.get('launch_state') != 'not_started' and not (
                    qualified_cleanup(status) or clean_failed_acquisition_resources(status)):
                launch_block = 'previous_cleanup_unknown_or_incomplete'
            if status.get('qualification_failure') == 'source_changed_during_run':
                source_changed = True
            from activebench.terminal_persistence import required
            if required(cell) and status.get('launch_state') != 'not_started' and status.get('terminal_persistence', {}).get('complete') is not True:
                launch_block = 'previous_terminal_persistence_failed'
            continue
        if max_new_acquisitions is not None and newly_started >= max_new_acquisitions:
            statuses.append(status)
            continue
        if status['acquisition'] != 'planned' or (folder / 'episode').exists():
            raise ValueError('cell already started or has unaccounted output: ' + cell['key'])
        unsupported_reason = cell.get('declared_unsupported_reason')
        if unsupported_reason:
            if unsupported_reason != cell['identity_data'].get('declared_unsupported_reason'):
                raise ValueError('unsupported declaration differs from frozen identity')
            status.update(acquisition='unsupported_not_started', launch_state='not_started',
                          unsupported_reason=unsupported_reason, comparable=False,
                          offline_reconstruction='blocked_acquisition', finished_unix_s=time.time())
            _save_status(plan, out_dir, status_path, status)
            statuses.append(status)
            continue
        if launch_block:
            status.update(acquisition='blocked_not_started', launch_state='not_started',
                          block_reason=launch_block, finished_unix_s=time.time())
            _save_status(plan, out_dir, status_path, status)
            statuses.append(status)
            continue
        # The cell process resolves the workspace box policy from this owner's environment. A launch under
        # another policy or exception list than the frozen one is refused; the cell stays planned.
        workspace_box.require_frozen_policy(cell['identity_data'], (cell['identity_data'].get('method') or {}).get('agent'))
        scope = cell['identity_data'].get('source_guard_scope', 'full_checkout_v1')
        if source_changed or source_changed_since_freeze(cell, source_check(), scope):
            source_changed = True
            status.update(acquisition='failed', launch_state='not_started',
                          failure='source_changed', finished_unix_s=time.time())
            _save_status(plan, out_dir, status_path, status)
            statuses.append(status)
            continue
        try:
            active_compute = gpu_check()
            gpu_error = None
        except Exception as exc:
            active_compute, gpu_error = [], type(exc).__name__ + ': ' + str(exc)
        if active_compute or gpu_error:
            launch_block = 'shared_gpu_busy' if active_compute else 'shared_gpu_state_unknown'
            status.update(acquisition='blocked_not_started', launch_state='not_started',
                          block_reason=launch_block, gpu_compute_apps=active_compute,
                          gpu_query_error=gpu_error, finished_unix_s=time.time())
            _save_status(plan, out_dir, status_path, status)
            statuses.append(status)
            continue
        # Real launches (run is subprocess.run) take the module's launch gate; test doubles pass their own or none.
        gate = machine_check if machine_check is not None else (LAUNCH_MACHINE_CHECK if run is subprocess.run else None)
        machine = gate() if gate is not None else None
        if machine is not None and machine.get('busy_reason'):
            # The machine is not idle (load or GPU utilisation): an actual-wall acquisition launched now
            # would be measured under foreign load. Blocked, never silently delayed.
            status.update(acquisition='blocked_not_started', launch_state='not_started',
                          block_reason=machine['busy_reason'], machine_idle_check=machine,
                          gpu_compute_apps=active_compute, finished_unix_s=time.time())
            _save_status(plan, out_dir, status_path, status)
            statuses.append(status)
            continue
        stage_environment, removed_environment = cell_environment(cell)
        with (folder / 'launch-claim.json').open('x') as claim:
            json.dump({'owner_pid': os.getpid(), 'claimed_unix_s': time.time()}, claim)
        newly_started += 1
        status.update(acquisition='running', launch_state='started', started_unix_s=time.time(),
                      command=cell['command'], prelaunch_gpu_compute_apps=active_compute,
                      **({'prelaunch_machine_idle_check': machine} if machine is not None else {}))
        if stage_environment is not None:
            status['method_environment'] = dict(cell['identity_data']['method_environment'],
                                                removed_inherited=removed_environment)
        _save_status(plan, out_dir, status_path, status)
        pending_interrupt = None
        try:
            if run is subprocess.run:
                runtime = cell['config']['episode'].get('realtime', {})
                from activebench.realtime_protocol import RealtimeConfig
                defaults = RealtimeConfig()  # an omitted field runs with its code default
                timeout = (float(cell['config']['episode']['max_sim_time'])
                    + float(runtime.get('setup_timeout_s', defaults.setup_timeout_s))
                    + float(runtime.get('cleanup_grace_s', defaults.cleanup_grace_s))
                    + float(runtime.get('legacy_drain_timeout_s', defaults.legacy_drain_timeout_s)) + 120.)
                with (folder / 'launcher.log').open('xb') as log:
                    from activebench.processes import run_stage
                    from activebench.terminal_persistence import required, stage_command
                    effective_command = cell['command']
                    if required(cell):
                        policy = runtime.get('terminal_owner_policy', 'inherited_tag_v1')
                        effective_command = (stage_command(cell['command'], folder) if policy == 'inherited_tag_v1'
                            else stage_command(cell['command'], folder, ownership_policy=policy))
                    if required(cell):
                        status['effective_command'] = effective_command
                        _save_status(plan, out_dir, status_path, status)
                    # Cells without a declared method environment keep the previous call (inherit).
                    stage_options = {} if stage_environment is None else {'env': stage_environment}
                    result = run_stage(effective_command, stdout=log, timeout=timeout,
                                       receipt=folder / 'acquisition-process.json', **stage_options)
            else:
                result = run(cell['command'], check=False,
                             **({} if stage_environment is None else {'env': stage_environment}))
            manifest_path = folder / 'episode' / 'manifest.json'
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            failure = manifest.get('failure')
            valid_clock = manifest.get('clock', {}).get('mode') == 'realtime_wall_v1'
            status.update(acquisition='completed' if result.returncode == 0 and manifest and not failure and valid_clock else 'failed',
                          returncode=result.returncode, failure=failure,
                          manifest_present=bool(manifest), actualwall_manifest=valid_clock,
                          native_deadline_map=manifest.get('native_reconstruction', {'status': 'unavailable'}),
                          clock=manifest.get('clock'), cleanup=manifest.get('runtime', {}).get('cleanup'),
                          input_contract=manifest.get('input_contract'), capabilities=manifest.get('runtime', {}).get('capabilities'),
                          offline_reconstruction='not_requested', finished_unix_s=time.time())
            if 'native_final_reconstruction' in manifest:
                status['native_final_reconstruction'] = manifest['native_final_reconstruction']
        except Exception as exc:
            status.update(acquisition='failed', failure=type(exc).__name__ + ': ' + str(exc),
                          finished_unix_s=time.time())
        except KeyboardInterrupt as exc:
            status.update(acquisition='interrupted', finished_unix_s=time.time())
            from activebench.terminal_persistence import required
            if not required(cell):
                _save_status(plan, out_dir, status_path, status)
                raise
            pending_interrupt = exc
            manifest_path = folder / 'episode' / 'manifest.json'
            try:
                if manifest_path.exists():
                    manifest = json.loads(manifest_path.read_text())
                    status['cleanup'] = manifest.get('runtime', {}).get('cleanup')
                    status['failure'] = manifest.get('failure')
            except Exception as error:
                status['interrupt_manifest_error'] = type(error).__name__ + ': ' + str(error)
        runtime_failure_path = folder / 'episode' / 'runtime-failure.json'
        if not (folder / 'episode' / 'manifest.json').exists() and runtime_failure_path.exists():
            try:
                status['runtime_failure_sha256'] = file_digest(runtime_failure_path)
                runtime_failure = json.loads(runtime_failure_path.read_text())
                if not isinstance(runtime_failure, dict) or not isinstance(runtime_failure.get('error'), dict):
                    raise ValueError('runtime failure receipt lacks structured error')
                status['runtime_failure'] = runtime_failure
                status['failure'] = status.get('failure') or runtime_failure['error']
                status['cleanup'] = runtime_failure.get('cleanup')
                status['runtime_startup_failed'] = runtime_failure.get('epoch_monotonic_s') is None
            except Exception as exc:
                status['runtime_failure_read_error'] = type(exc).__name__ + ': ' + str(exc)
        process_receipt = folder / 'acquisition-process.json'
        if process_receipt.exists():
            try:
                measured = read_process_receipt(process_receipt)
                status['acquisition_process'] = measured
                status['acquisition_process_sha256'] = file_digest(process_receipt)
                if (folder / 'episode').is_dir():
                    copy_process_receipt(process_receipt, folder / 'episode' / 'acquisition-process.json')
            except Exception as exc:
                status['process_receipt_error'] = type(exc).__name__ + ': ' + str(exc)
        try:
            post_source = source_check()
            status['postcell_source_identity'] = post_source
            source_changed = source_changed_since_freeze(cell, post_source, scope)
        except Exception as exc:
            source_changed = True
            status['postcell_source_error'] = type(exc).__name__ + ': ' + str(exc)
        from activebench.terminal_persistence import required, persist
        persistence_valid = True
        if required(cell):
            try:
                if source_changed:
                    raise RuntimeError('source changed before terminal checkpoint; method stage refused')
                if status.get('runtime_startup_failed'):
                    raise RuntimeError('runtime startup failed before acquisition epoch; native checkpoint refused')
                persistence = persist(cell, folder, status)
            except Exception as exc:
                persistence = dict(complete=False, error=type(exc).__name__ + ': ' + str(exc),
                                   existing_evidence_preserved=True)
                if status.get('runtime_startup_failed'):
                    persistence.update(required=True, attempted=False,
                                       acquisition_failure=status.get('failure'))
                    diagnostic_path = folder / 'terminal-persistence.json'
                    if not diagnostic_path.exists():
                        write_json(diagnostic_path, persistence)
            status['terminal_persistence'] = persistence
            if cell['identity_data'].get('native_deadline_policy') == 'final_gaussian_v1':
                status['native_final_reconstruction'] = _existing_raum_final_model(folder, persistence)
            persistence_valid = persistence['complete'] is True
            if not persistence_valid:
                status['acquisition_before_persistence'] = status['acquisition']
                if pending_interrupt is None:
                    status['acquisition'] = 'failed'
                status['failure'] = status.get('failure') or 'terminal_persistence_failed'
                status['persistence_failure'] = persistence.get('error', 'checkpoint incomplete')
                launch_block = 'previous_terminal_persistence_failed'
            try:
                post_source = source_check()
                status['postcheckpoint_source_identity'] = post_source
                source_changed = source_changed or source_changed_since_freeze(cell, post_source, scope)
            except Exception as exc:
                source_changed = True
                status['postcheckpoint_source_error'] = type(exc).__name__ + ': ' + str(exc)
        cleanup_valid = (qualified_cleanup(status) or clean_failed_acquisition_resources(status)) and persistence_valid and pending_interrupt is None
        comparable = cleanup_valid and not source_changed and status['acquisition'] == 'completed'
        status['qualification'] = 'qualified' if comparable else 'failed'
        status['comparable'] = comparable
        if source_changed:
            status['qualification_failure'] = 'source_changed_during_run'
        elif not persistence_valid:
            status['qualification_failure'] = 'terminal_persistence_failed'
        elif not cleanup_valid:
            status['qualification_failure'] = 'cleanup_unknown_or_incomplete'
        elif status['acquisition'] != 'completed':
            status['qualification_failure'] = 'acquisition_failed'
        if not cleanup_valid and persistence_valid:
            launch_block = 'previous_cleanup_unknown_or_incomplete'
        if pending_interrupt is None:
            status['sensor_storage'] = _deduplicate_terminal_sensor_storage(
                folder, status, persistence_valid=persistence_valid)
        _save_status(plan, out_dir, status_path, status)
        statuses.append(status)
        if pending_interrupt is not None:
            raise pending_interrupt
    return statuses


def read_process_receipt(path):
    """Require a finalized stage record; missing historical records stay missing."""
    record = json.loads(Path(path).read_text())
    required = {'pid', 'pgid', 'command', 'gpu_used_mib_before', 'returncode',
                'remaining_owned_pids', 'gpu_used_mib_after'}
    if not isinstance(record, dict) or not required <= record.keys():
        raise ValueError('missing or incomplete measured acquisition process receipt')
    return record


def copy_process_receipt(source, destination):
    """Copy finalized measured bytes once without synthesizing a GPU baseline."""
    read_process_receipt(source)
    with Path(destination).open('xb') as stream:
        stream.write(Path(source).read_bytes())


def recorded_offline_mirror(source, destination, recipe):
    """Select existing exposures only, preserving their original times and poses."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise ValueError('offline mirror already exists; preserve partial output')
    acquisition_receipt = source / 'acquisition-process.json'
    read_process_receipt(acquisition_receipt)
    payload = json.loads((source / 'transforms_stream.json').read_text())
    dimensions = [payload['w'], payload['h']]
    if recipe['resolution'] and recipe['resolution'] != dimensions:
        raise ValueError('resolution mismatch: exact-exposure rerender qualification required')
    selected, previous = [], None
    for index, frame in enumerate(payload['frames']):
        stamp = float(frame['time'])
        if not math.isfinite(stamp) or (previous is not None and stamp <= previous):
            raise ValueError('recorded exposure times must be finite and increasing')
        previous = stamp
        if recipe['backend'] != 'gsplat' or not selected or stamp - selected[-1][1]['time'] >= 1.0:
            selected.append((index, copy.deepcopy(frame)))
    if not selected:
        raise ValueError('recorded stream is empty')
    destination.mkdir(parents=True)
    copy_process_receipt(acquisition_receipt, destination / 'acquisition-process.json')
    hashes = {}
    def retain(path_value):
        original = Path(path_value)
        original = original if original.is_absolute() else source / original
        # Materialize a private hardlink name; backend reads inputs and writes
        # outputs exclusively below reconstructions/, never original inputs.
        target = destination / 'inputs' / (str(len(hashes)) + original.suffix)
        target.parent.mkdir(exist_ok=True)
        os.link(original, target)
        key = str(target.relative_to(destination))
        hashes[key] = dict(source=str(original.absolute()), sha256=file_digest(original))
        return key
    frames = []
    for _, frame in selected:
        for key in ('file_path', 'depth_path'):
            if frame.get(key):
                frame[key] = retain(frame[key])
        frames.append(frame)
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest.get('imu'):
        manifest['imu'] = dict(manifest['imu'], path=retain(manifest['imu']['path']))
    payload['frames'] = frames
    write_json(destination / 'transforms_stream.json', payload)
    write_json(destination / 'transforms.json', payload)
    manifest['reconstruction'] = dict(manifest.get('reconstruction', {}),
        frames=[dict(frame) for frame in frames], num_frames=len(frames),
        transforms='transforms_stream.json', streamed_to_agent=False,
        policy=recipe['input_selection'], acquisition_budget_excluded=True)
    write_json(destination / 'manifest.json', manifest)
    receipt = dict(schema='activebench_recorded_offline_inputs_v1', source_episode=str(source.absolute()),
                   source_transforms_sha256=file_digest(source / 'transforms_stream.json'),
                   acquisition_process_sha256=file_digest(acquisition_receipt),
                   source_frame_indices=[index for index, _ in selected],
                   original_measurement_times=[frame['time'] for _, frame in selected],
                   files=hashes, recipe=recipe, resolution=dimensions,
                   pose_interpolation=False, new_exposures=False, masks_used=False,
                   evaluator_poses='offline gsplat only; withheld from native estimator')
    write_json(destination / 'offline-inputs.json', receipt)
    return receipt


def gpu_free_memory_gib():
    """Free memory of the visible GPU(s) in GiB (the minimum when several are visible)."""
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, timeout=5, check=True)
    values = [float(line) for line in result.stdout.split() if line.strip()]
    if not values:
        raise RuntimeError('nvidia-smi reported no GPU memory')
    return min(values) / 1024.


OFFLINE_CONCURRENCY_POLICY = 'concurrent_cells_v1'


def execute_offline(plan, out_dir, *, stages=None, source_check=source_identity, gpu_check=gpu_compute_apps,
                    jobs=1, min_free_gib=None, gpu_free_gib=gpu_free_memory_gib, poll_seconds=10.):
    """Run common reconstruction only after the complete acquisition phase.

    ``jobs`` > 1 trains up to that many cells at once on the job's GPU. Offline reconstruction is
    outside the acquisition budget and untimed, so concurrency changes throughput only. Foreign GPU
    compute is checked once before the first launch; ``min_free_gib`` delays (never fails) each
    further launch until that much GPU memory is free. A cell whose cleanup is unqualified, or a
    source change, stops new launches; cells already running finish and keep their own status.
    """
    if plan.get('catalog_only') is True:
        raise ValueError('imported result catalog is read-only')
    if type(jobs) is not int or jobs < 1:
        raise ValueError('offline jobs must be a positive integer')
    if min_free_gib is not None and not (isinstance(min_free_gib, (int, float)) and min_free_gib > 0):
        raise ValueError('offline min_free_gib must be positive')
    recipe = plan['offline_recipe']
    if recipe['backend'] == 'none':
        return []
    from activebench.campaign import validate_assets, validate_regional_assets
    from activebench.configuration import cell_identity
    if stages is None:
        from activebench import campaign_stages as stages
    root = Path(out_dir)
    cells = plan['cells']
    statuses = [json.loads((root/'cells'/cell['key']/'status.json').read_text()) for cell in cells]
    # A stale status is not evidence that an offline owner has exited. Refuse
    # unresolved output before touching any stage state or launching a child.
    for cell, status in zip(cells, statuses):
        mirror = root/'offline'/cell['scene_cell']/cell['alias']
        state = status.get('offline_reconstruction')
        if state == 'running' or (mirror.exists() and state not in
                ('completed', 'failed', 'blocked_acquisition')):
            raise ValueError('offline stage already started or has unaccounted output: '+cell['key'])
    from activebench.terminal_persistence import required
    if any(required(cell) and status.get('launch_state') != 'not_started'
           and status.get('terminal_persistence', {}).get('complete') is not True
           for cell, status in zip(cells, statuses)):
        raise RuntimeError('RAUM terminal persistence is missing/failed; offline phase refused')
    if any(row['acquisition'] not in ('completed', 'failed', 'interrupted', 'blocked_not_started', 'unsupported_not_started') for row in statuses):
        raise ValueError('all acquisition cells must terminate before offline work')
    selected = [(cell['scene_cell'], Path(cell['source_config']), cell['config']) for cell in cells]
    # Reference validation is repeated after acquisition; changed targets cannot
    # silently become the evaluation target of a frozen comparison.
    assets = Path(recipe['assets_dir'])
    current_assets = validate_assets(assets, selected)
    if current_assets != recipe['assets']:
        raise ValueError('evaluation assets changed after campaign freeze')
    regional = recipe.get('regional_dir')
    if regional is not None:
        # Regional manifests preserve the original scenario configs. Per-method
        # input/freshness injection must not redefine the exposure-label recipe.
        frozen_selected = [(group + '__' + difficulty, Path('frozen-regional.yaml'), payload)
            for group, record in recipe['regional_assets'].items()
            for difficulty, payload in record['configs'].items()]
        if validate_regional_assets(Path(regional), frozen_selected) != recipe['regional_assets']:
            raise ValueError('regional evaluation assets changed after campaign freeze')
    import threading
    shared = dict(changed=False, launch_block=None)
    lock = threading.Lock()
    concurrent = jobs > 1

    def admit(cell, status):
        """Decide one cell before launch; True means launch it now (status set to running)."""
        _pause_point()
        status_path = root/'cells'/cell['key']/'status.json'
        with lock:
            if status.get('offline_reconstruction') in ('completed', 'failed', 'blocked_acquisition'):
                if status.get('offline_retrain_invoked') and not status.get('offline_cleanup_qualified'):
                    shared['launch_block'] = 'previous_offline_cleanup_unknown_or_incomplete'
                if status.get('offline_qualification_failure') == 'source_changed_during_offline':
                    shared['changed'] = True
                return False
            if status['acquisition'] != 'completed' or status.get('comparable') is False:
                status['offline_reconstruction'] = 'blocked_acquisition'
                _save_status(plan, out_dir, status_path, status)
                return False
            if shared['launch_block']:
                status.update(offline_reconstruction='failed', offline_failure=shared['launch_block'],
                              offline_launch_state='not_started')
                _save_status(plan, out_dir, status_path, status)
                return False
            if not qualified_cleanup(status):
                status.update(offline_reconstruction='failed', offline_failure='acquisition_cleanup_not_qualified')
                _save_status(plan, out_dir, status_path, status)
                return False
            scope = cell['identity_data'].get('source_guard_scope', 'full_checkout_v1')
            if shared['changed'] or source_changed_since_freeze(cell, source_check(), scope):
                shared['changed'] = True
                status.update(offline_reconstruction='failed', offline_failure='source_changed')
                _save_status(plan, out_dir, status_path, status)
                return False
            status.update(offline_reconstruction='running', offline_acquisition_budget_excluded=True)
            if concurrent:
                status['offline_concurrency'] = dict(policy=OFFLINE_CONCURRENCY_POLICY, jobs=jobs,
                                                     min_free_gib=min_free_gib)
                status['offline_started_at_unix'] = time.time()
            _save_status(plan, out_dir, status_path, status)
            return True

    def launch(cell, status):
        status_path = root/'cells'/cell['key']/'status.json'
        scope = cell['identity_data'].get('source_guard_scope', 'full_checkout_v1')
        mirror = root/'offline'/cell['scene_cell']/cell['alias']
        retrain_invoked = False
        regional_invoked = False
        interrupted = None
        # Concurrent cells share the GPU by design; their handoff checks only the acquisition group.
        release = {'release_check': 'acquisition_group_exited_v1'} if concurrent else {}
        try:
            if not concurrent and gpu_check():
                raise RuntimeError('shared GPU has active compute; offline stage not launched')
            recorded_offline_mirror(root/'cells'/cell['key']/'episode', mirror, recipe)
            scene, _, _ = cell_identity(cell['config'])
            samples = assets/'surface'/(scene + '.npz')
            stages.run_coverage(mirror, samples)
            retrain_invoked = True
            stages.run_retrain(mirror, samples, backend=recipe['backend'],
                run_name='common-' + recipe['backend'], iterations=recipe['iterations'],
                shared_dir=str(assets/'eval'), expected_resolution=recipe['resolution'],
                backend_options=json.dumps(recipe.get('backend_options', {}), sort_keys=True, allow_nan=False),
                **release)
            if regional is not None:
                scene, _, seed = cell_identity(cell['config'])
                regional_invoked = True
                with lock:
                    status['offline_regional_reconstruction'] = 'running'
                    _save_status(plan, out_dir, status_path, status)
                stages.run_extra_eval(mirror, samples, backend=recipe['backend'],
                    run_name='common-' + recipe['backend'],
                    eval_set=Path(regional) / ('%s__s%d' % (scene, seed)),
                    suffix='-regional', strict=True, **release)
                status['offline_regional_reconstruction'] = 'completed'
            status.update(offline_reconstruction='completed', offline_output=str(mirror))
        except Exception as exc:
            status.update(offline_reconstruction='failed',
                          offline_failure=type(exc).__name__ + ': ' + str(exc))
        except KeyboardInterrupt as exc:
            interrupted = exc
            status.update(offline_reconstruction='failed', offline_failure='KeyboardInterrupt')
        status['offline_retrain_invoked'] = retrain_invoked
        if regional is not None:
            status['offline_regional_invoked'] = regional_invoked
            if regional_invoked and status.get('offline_regional_reconstruction') != 'completed':
                status['offline_regional_reconstruction'] = 'failed'
        block = None
        process_receipt = mirror/'reconstructions'/('common-' + recipe['backend'])/'evaluation-process.json'
        if retrain_invoked:
            try:
                from activebench.processes import group_members
                measured = read_process_receipt(process_receipt)
                status['offline_process'] = measured
                status['offline_process_sha256'] = file_digest(process_receipt)
                if measured['returncode'] != 0 and status['offline_reconstruction'] == 'completed':
                    status.update(offline_reconstruction='failed',
                                  offline_failure='offline_process_nonzero_returncode')
                live_members = group_members(measured['pgid'])
                status['offline_remaining_owned_pids_at_check'] = live_members
                status['offline_cleanup_qualified'] = measured['remaining_owned_pids'] == [] and live_members == []
            except Exception as exc:
                status['offline_process_receipt_error'] = type(exc).__name__ + ': ' + str(exc)
                status['offline_cleanup_qualified'] = False
            if not status['offline_cleanup_qualified']:
                block = 'previous_offline_cleanup_unknown_or_incomplete'
                status['offline_qualification_failure'] = 'cleanup_unknown_or_incomplete'
        if regional_invoked:
            regional_receipt = mirror/'reconstructions'/('common-' + recipe['backend'] + '-regional')/'evaluation-process.json'
            try:
                from activebench.processes import group_members
                measured = read_process_receipt(regional_receipt)
                status['offline_regional_process'] = measured
                status['offline_regional_process_sha256'] = file_digest(regional_receipt)
                live_members = group_members(measured['pgid'])
                status['offline_regional_remaining_owned_pids_at_check'] = live_members
                closed = measured['remaining_owned_pids'] == [] and live_members == []
                status['offline_regional_cleanup_qualified'] = closed
                status['offline_cleanup_qualified'] = status['offline_cleanup_qualified'] and closed
                if measured['returncode'] != 0:
                    status.update(offline_reconstruction='failed', offline_regional_reconstruction='failed',
                                  offline_failure='regional_process_nonzero_returncode')
            except Exception as exc:
                status['offline_regional_process_receipt_error'] = type(exc).__name__ + ': ' + str(exc)
                status['offline_regional_cleanup_qualified'] = False
                status['offline_cleanup_qualified'] = False
            if not status['offline_cleanup_qualified']:
                block = 'previous_offline_cleanup_unknown_or_incomplete'
                status['offline_qualification_failure'] = 'cleanup_unknown_or_incomplete'
        try:
            post_source = source_check()
            status['postoffline_source_identity'] = post_source
            changed = source_changed_since_freeze(cell, post_source, scope)
        except Exception as exc:
            changed = True
            status['postoffline_source_error'] = type(exc).__name__ + ': ' + str(exc)
        if changed:
            status['offline_qualification_failure'] = 'source_changed_during_offline'
        status['offline_comparable'] = not changed and (not retrain_invoked or status['offline_cleanup_qualified'])
        if not status['offline_comparable'] and status['offline_reconstruction'] == 'completed':
            status['offline_reconstruction'] = 'failed'
            status['offline_failure'] = status['offline_qualification_failure']
        with lock:
            if concurrent:
                status['offline_finished_at_unix'] = time.time()
            if block:
                shared['launch_block'] = block
            # A later cell sees the change; an earlier cell's change is never cleared.
            shared['changed'] = shared['changed'] or changed
            _save_status(plan, out_dir, status_path, status)
        if interrupted is not None:
            raise interrupted

    if not concurrent:
        for cell, status in zip(cells, statuses):
            if admit(cell, status):
                launch(cell, status)
        return statuses

    if gpu_check():
        raise RuntimeError('shared GPU has active compute; concurrent offline stage not launched')
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    running = set()

    def reap(block):
        done, _ = wait(running, timeout=None if block else 0, return_when=FIRST_COMPLETED)
        for future in done:
            running.discard(future)
            future.result()

    with ThreadPoolExecutor(max_workers=jobs, thread_name_prefix='offline') as pool:
        try:
            for cell, status in zip(cells, statuses):
                while len(running) >= jobs:
                    reap(True)
                if running and min_free_gib is not None:
                    # Wait for memory instead of failing the cell; a finished cell frees its share.
                    while running and gpu_free_gib() < min_free_gib:
                        reap(False)
                        if running:
                            time.sleep(poll_seconds)
                if admit(cell, status):
                    running.add(pool.submit(launch, cell, status))
            while running:
                reap(True)
        except BaseException:
            # Stop admitting: unlaunched cells keep their untouched status for a later resume;
            # running cells finish and record their own outcome before the error propagates.
            wait(running)
            raise
    return statuses


def execute_native_evaluations(plan, out_dir, *, stages=None, source_check=source_identity, gpu_check=gpu_compute_apps):
    """Evaluate native final models after all common work; preserve both outcomes."""
    recipe = plan['offline_recipe']
    if not recipe.get('native_final_evaluation'):
        return []
    if plan.get('catalog_only'):
        raise ValueError('imported result catalog is read-only')
    from activebench.campaign import validate_assets, validate_regional_assets
    from activebench.configuration import cell_identity
    from activebench.processes import group_members
    if stages is None:
        from activebench import campaign_stages as stages
    root = Path(out_dir)
    cells = plan['cells']
    statuses = [json.loads((root/'cells'/cell['key']/'status.json').read_text()) for cell in cells]
    if any(row['acquisition'] in ('planned', 'running') or row.get('offline_reconstruction') == 'running' for row in statuses):
        raise ValueError('native scoring waits for all acquisition and common offline owners')
    if any(row.get('native_final_evaluation') == 'running' for row in statuses):
        raise ValueError('native evaluation owner unresolved; inspect the existing process')
    assets = Path(recipe['assets_dir'])
    selected = [(c['scene_cell'], Path(c['source_config']), c['config']) for c in cells]
    if validate_assets(assets, selected) != recipe['assets']:
        raise ValueError('evaluation assets changed before native scoring')
    regional = recipe.get('regional_dir')
    if regional:
        frozen = [(group+'__'+difficulty, Path('frozen.yaml'), payload)
            for group, record in recipe['regional_assets'].items() for difficulty, payload in record['configs'].items()]
        if validate_regional_assets(Path(regional), frozen) != recipe['regional_assets']:
            raise ValueError('regional assets changed before native scoring')
    blocked = None
    for cell, status in zip(cells, statuses):
        _pause_point()
        folder = root/'cells'/cell['key']
        status_path = folder/'status.json'
        state = status.get('native_final_evaluation')
        if state in ('completed','failed','not_applicable','blocked_acquisition'):
            if status.get('native_evaluation_invoked') and status.get('native_evaluation_cleanup_qualified') is not True:
                blocked = 'previous_native_evaluation_cleanup_unknown'
            continue
        method = cell['identity_data']['method']
        expected = method.get('native_reconstruction') == 'gaussians' or method.get('agent') == 'raum'
        if not expected:
            status.update(native_final_evaluation='not_applicable', native_evaluation_reason='no native Gaussian appearance model')
        elif status['acquisition'] != 'completed' or status.get('comparable') is False:
            status['native_final_evaluation'] = 'blocked_acquisition'
        elif blocked or not qualified_cleanup(status) or (status.get('offline_retrain_invoked') and status.get('offline_cleanup_qualified') is not True):
            status.update(native_final_evaluation='failed', native_evaluation_failure=blocked or 'previous_cleanup_unknown')
            blocked = status['native_evaluation_failure']
        else:
            scope = cell['identity_data'].get('source_guard_scope','full_checkout_v1')
            if source_changed_since_freeze(cell, source_check(), scope):
                status.update(native_final_evaluation='failed', native_evaluation_failure='source_changed')
                blocked = 'source_changed'
            elif (folder/'native-evaluation').exists():
                raise ValueError('unaccounted native evaluation output: ' + cell['key'])
            else:
                status['native_final_evaluation'] = 'running'
                _save_status(plan, out_dir, status_path, status)
                invoked = False
                try:
                    if gpu_check():
                        raise RuntimeError('shared GPU has active compute; native scoring not started')
                    scene, _, seed = cell_identity(cell['config'])
                    group = '%s__s%d' % (scene, seed)
                    invoked = True
                    result = stages.run_native_final_evaluation(folder, assets/'surface'/(scene+'.npz'),
                        cube_set=assets/'eval'/group,
                        regional_set=Path(regional)/group if regional else None)
                    if not isinstance(result, dict) or result.get('complete') is not True:
                        raise ValueError('native evaluation completion receipt is missing')
                    status.update(native_final_evaluation='completed', native_evaluation_result=result)
                except Exception as exc:
                    status.update(native_final_evaluation='failed', native_evaluation_failure=type(exc).__name__+': '+str(exc))
                finally:
                    status['native_evaluation_invoked'] = invoked
                    if invoked:
                        receipt = folder/'native-evaluation'/'process.json'
                        try:
                            process = read_process_receipt(receipt)
                            closed = (process['remaining_owned_pids'] == [] and group_members(process['pgid']) == []
                                      and process.get('terminated_owned_pids', []) == [])
                            status.update(native_evaluation_process=process, native_evaluation_process_sha256=file_digest(receipt),
                                native_evaluation_cleanup_qualified=closed)
                            if process['returncode'] != 0 or not closed:
                                status.update(native_final_evaluation='failed', native_evaluation_failure='native_process_failed_or_not_closed')
                        except Exception as exc:
                            status.update(native_evaluation_cleanup_qualified=False,
                                native_evaluation_process_error=type(exc).__name__+': '+str(exc), native_final_evaluation='failed')
                        if status.get('native_evaluation_cleanup_qualified') is not True:
                            blocked = 'previous_native_evaluation_cleanup_unknown'
                    if source_changed_since_freeze(cell, source_check(), scope):
                        status.update(native_final_evaluation='failed', native_evaluation_failure='source_changed_during_native_evaluation')
                        blocked = 'source_changed'
        _save_status(plan, out_dir, status_path, status)
    return statuses


def write_campaign_report(plan, out_dir, *, interrupted=False):
    """Finalize all frozen cells independently of reconstruction availability."""
    if plan.get('output_layout') != OUTPUT_LAYOUT:
        return None
    from activebench.campaign_summary import write_results, interrupted_report_dir
    recipe = dict(identity=plan['identity'], denominator=plan['denominator'],
        offline_backend=plan['offline_recipe']['backend'],
        regional_evaluation=bool(plan['offline_recipe'].get('regional_dir')),
        native_final_evaluation=bool(plan['offline_recipe'].get('native_final_evaluation')),
        benchmark_metrics=plan['offline_recipe'].get('benchmark_metrics'),
        assets_dir=plan['offline_recipe'].get('assets_dir'),
        scene_configs={c['scene_cell'].rsplit('__', 2)[0]: c['config'] for c in plan['cells']},
        roster=[dict(key=c['key'], unsupported_reason=c.get('declared_unsupported_reason')) for c in plan['cells']])
    destination = Path(out_dir)/'report'
    if interrupted:
        destination = interrupted_report_dir(destination,
            [Path(out_dir)/'cells'/c['key']/'status.json' for c in plan['cells']])
    return write_results(out_dir, recipe, campaign_root=out_dir, output_dir=destination)


def main(argv=None):
    from activebench.campaign import select_configs, resolve_methods, validate_assets
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs-dir', type=Path, help='episode YAML directory for a new campaign')
    parser.add_argument('--resume', action='store_true',
                        help='resume the frozen plan at --out-dir; terminal cells are never rerun')
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', default=['random'])
    parser.add_argument('--method-config', type=Path, default=ROOT / 'configs/methods.yaml')
    parser.add_argument('--habitat-python', default=str(Path.home() / '.venvs/habitat-ros312/bin/python'))
    parser.add_argument('--habitat-python-by-scene', type=json.loads, default={},
                        help='JSON mapping from campaign scene to absolute simulator interpreter')
    parser.add_argument('--unsupported-cells', type=json.loads, default={},
                        help='JSON mapping from full cell key to prelaunch unsupported reason')
    parser.add_argument('--ros-python', default=str(Path.home() / '.venvs/active-recon-ros312/bin/python'))
    parser.add_argument('--transport', choices=['ros2_v1'], default='ros2_v1')
    parser.add_argument('--budget-seconds', type=float)
    parser.add_argument('--track', choices=['minimal_required_gt_v1'], default='minimal_required_gt_v1')
    parser.add_argument('--scenes', nargs='+')
    parser.add_argument('--conditions', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--ros-sensor-payloads', action='store_true', default=True,
                        help='mandatory standard ROS sensor data for this comparison path')
    parser.add_argument('--native-deadline-policy',
                        choices=['none', 'completed_operation_v1', 'final_gaussian_v1'], default='none')
    parser.add_argument('--terminal-owner-policy', choices=['inherited_tag_v1', 'inherited_no_new_privs_v2'])
    parser.add_argument('--offline-backend', choices=['none', 'gsplat', 'raum-native'], default='none')
    parser.add_argument('--offline-iterations', type=int, default=30000)
    parser.add_argument('--offline-backend-options', default='{}', help='Frozen backend-specific JSON options')
    parser.add_argument('--offline-resolution', help='WIDTHxHEIGHT; must match recorded dimensions')
    parser.add_argument('--assets-dir', type=Path)
    parser.add_argument('--regional-dir', type=Path,
                        help='immutable severe/clean catalogs; score the same exported map without retraining')
    parser.add_argument('--evaluate-native-final', action='store_true',
                        help='score retained native Gaussian exports on both catalogs after common work')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--offline-jobs', type=int, default=1,
                        help='train up to N offline cells concurrently on the GPU (untimed stage; operational, not part of the recipe)')
    parser.add_argument('--offline-min-free-gib', type=float,
                        help='with --offline-jobs > 1, wait until this much GPU memory is free before each further launch')
    parser.add_argument('--acquisition-limit', type=int,
                        help='operational gate: start at most N new acquisitions; skip all evaluation stages')
    parser.add_argument('--benchmark-metrics', choices=['activebench_metrics_v1', 'none'], default='activebench_metrics_v1',
                        help='freeze appearance/geometry/coverage/collision/exposure reporting for new campaigns')
    parser.add_argument('--dynamic-frame-threshold', type=float, default=.10,
                        help='primary strict distractor pixel fraction; 5/10/20 percent also retained')
    parser.add_argument('--collision-response', choices=['prefix_cutoff_v1', 'reject_whole_action_v1', 'lookahead_stop_v1'],
                        help='override for swept3d cells; default reject_whole_action_v1 (activebench.episode.'
                             'CAMPAIGN_COLLISION_RESPONSE) unless --benchmark-metrics none, then each config keeps its own; '
                             'cells declaring motion.dynamics need lookahead_stop_v1')
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    if args.offline_jobs < 1:
        parser.error('--offline-jobs must be a positive integer')
    if args.offline_min_free_gib is not None and args.offline_min_free_gib <= 0:
        parser.error('--offline-min-free-gib must be positive')
    if args.acquisition_limit is not None and (args.acquisition_limit <= 0 or not args.execute):
        parser.error('--acquisition-limit requires --execute and a positive integer')
    try:
        args.out_dir = args.out_dir.expanduser().absolute()
        if args.resume:
            allowed = {'--resume', '--out-dir', '--execute', '--acquisition-limit', '--offline-jobs', '--offline-min-free-gib'}
            if any(token.startswith('--') and token.split('=', 1)[0] not in allowed for token in argv):
                raise ValueError('--resume accepts only --out-dir, --execute, --acquisition-limit, --offline-jobs and --offline-min-free-gib; the recipe is frozen')
            from activebench.campaign_output import load_resume
            plan = load_resume(args.out_dir)
            if args.execute:
                current = source_identity()
                for cell in plan['cells']:
                    scope = cell['identity_data'].get('source_guard_scope', 'full_checkout_v1')
                    if source_changed_since_freeze(cell, current, scope):
                        raise ValueError('source changed since freeze; choose a new --out-dir')
        else:
            from activebench.eval.benchmark_metrics import metric_policy
            if args.configs_dir is None:
                raise ValueError('--configs-dir is required for a new campaign')
            args.configs_dir = args.configs_dir.expanduser().absolute()
            args.method_config = args.method_config.expanduser().absolute()
            if args.assets_dir:
                args.assets_dir = args.assets_dir.expanduser().absolute()
            if args.regional_dir:
                args.regional_dir = args.regional_dir.expanduser().absolute()
            selected = select_configs(args.configs_dir, args.scenes, args.conditions, args.seeds)
            methods = resolve_methods(list(dict.fromkeys(args.methods)), args.method_config)
            method_environments = load_method_environments(args.method_config, methods)
            asset_record = validate_assets(args.assets_dir, selected) if args.assets_dir else None
            resolution = tuple(map(int, args.offline_resolution.lower().split('x'))) if args.offline_resolution else None
            if resolution and (len(resolution) != 2 or min(resolution) <= 0):
                raise ValueError('resolution must be positive WIDTHxHEIGHT')
            plan = plan_campaign(selected, methods, args.out_dir,
                                 habitat_python=str(Path(args.habitat_python).expanduser().absolute()),
                                 ros_python=str(Path(args.ros_python).expanduser().absolute()),
                                 transport=args.transport, budget_seconds=args.budget_seconds, track=args.track,
                                 native_deadline_policy=args.native_deadline_policy, offline_backend=args.offline_backend,
                                 offline_iterations=args.offline_iterations, offline_resolution=resolution,
                                 offline_backend_options=json.loads(args.offline_backend_options),
                                 assets_dir=args.assets_dir, asset_record=asset_record,
                                 regional_dir=args.regional_dir,
                                 evaluate_native_final=args.evaluate_native_final,
                                 benchmark_metrics=(None if args.benchmark_metrics == 'none' else
                                     metric_policy(args.dynamic_frame_threshold)),
                                 collision_response=(args.collision_response or
                                     (CAMPAIGN_COLLISION_RESPONSE if args.benchmark_metrics != 'none' else None)),
                                 habitat_python_by_scene=args.habitat_python_by_scene,
                                 unsupported_cells=args.unsupported_cells,
                                 method_environments=method_environments,
                                 **({'terminal_owner_policy': args.terminal_owner_policy} if args.terminal_owner_policy is not None else {}))
        prepare_campaign(plan, args.out_dir)
        print(json.dumps({'denominator': plan['denominator'], 'identity': plan['identity'],
                          'commands': [cell['command'] for cell in plan['cells']]}, indent=2))
        if args.execute:
            from activebench.campaign_output import campaign_lock, write_progress
            with campaign_lock(args.out_dir):
                report = None
                paused = False
                try:
                    statuses = execute_campaign(plan, args.out_dir,
                        **({'max_new_acquisitions': args.acquisition_limit} if args.acquisition_limit is not None else {}))
                    if args.acquisition_limit is not None:
                        return 1 if any(item['acquisition'] in ('failed', 'interrupted', 'blocked_not_started')
                                        or (item['acquisition'] == 'completed' and item.get('comparable') is False)
                                        for item in statuses) else 0
                    concurrency = {k: v for k, v in (('jobs', args.offline_jobs),
                                                     ('min_free_gib', args.offline_min_free_gib))
                                   if v not in (None, 1)}
                    _pause_point()
                    offline = execute_offline(plan, args.out_dir, **concurrency)
                    _pause_point()
                    native = execute_native_evaluations(plan, args.out_dir)
                    report = write_campaign_report(plan, args.out_dir)
                    return 1 if (any(item['acquisition'] != 'completed' or item.get('comparable') is False
                                     for item in statuses)
                        or any(item.get('offline_reconstruction') == 'failed' for item in offline)
                        or any(item.get('native_final_evaluation') == 'failed' for item in native)
                        or (report is not None and report['eval_error_count'])) else 0
                except _PauseRequested:
                    # A clean pause has no final group report. Re-enter through
                    # load_resume and let the existing stage owners skip finished work.
                    paused = True
                    return 130
                finally:
                    if not paused and args.acquisition_limit is None and report is None and plan['offline_recipe'].get('benchmark_metrics'):
                        # A failed post-acquisition stage must not erase the
                        # terminal acquisition/collision/exposure evidence.
                        from activebench.campaign_output import TERMINAL
                        statuses = [args.out_dir/'cells'/c['key']/'status.json' for c in plan['cells']]
                        if all(path.is_file() and json.loads(path.read_text()).get('acquisition') in TERMINAL
                               for path in statuses):
                            write_campaign_report(plan, args.out_dir, interrupted=True)
                    write_progress(plan, args.out_dir)
        return 0
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
