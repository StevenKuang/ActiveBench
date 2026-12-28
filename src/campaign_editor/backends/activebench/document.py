"""Editable campaign documents and immutable, reproducible export bundles.

This module never starts a renderer or claims geometric clearance. Draft exports
remain pending until the isolated simulator validates actors, starts and targets.
"""
from __future__ import annotations

import copy
import io
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np
import yaml

from activebench.configuration import digest, file_digest, safe_name
from activebench.distractors import make_trajectory
from activebench.entry_tables import table as entry_table
from activebench.file_identity import matches
from campaign_editor.paths import child_key, expand, expanded_values, is_portable, local_path

SCHEMA = 'activebench_campaign_editor_v1'
DIFFICULTIES = ('d0', 'd1', 'd2', 'd3')
CONSTRAINTS = {'body_radius_m', 'contact_margin_m', 'max_speed_m_s',
               'max_yaw_rate_deg_s', 'max_pitch_rate_deg_s', 'startup_clearance_window_s'}
# Optional camera pitch range (deg, positive looks up), declared as a pair. The default is a
# conservative SIYI A8 mini nose-mode gimbal range.
DEFAULT_PITCH_RANGE_DEG = (-90., 25.)
PITCH_CONSTRAINTS = {'min_pitch_deg', 'max_pitch_deg'}
# Declared embodiment dynamics, all or none: constraint key -> (motion.dynamics key, corner sub-key or None).
# Preserve an explicit imported model; newly enabled declarations use the platform default (v2).
DYNAMICS_KEYS = {
    'max_acceleration_m_s2': ('max_acceleration_m_s2', None), 'max_jerk_m_s3': ('max_jerk_m_s3', None),
    'control_delay_s': ('control_delay_s', None),
    'max_yaw_acceleration_deg_s2': ('max_yaw_acceleration_deg_s2', None),
    'max_pitch_acceleration_deg_s2': ('max_pitch_acceleration_deg_s2', None),
    'corner_max_deviation_m': ('max_deviation_m', 'corner'),
    'corner_max_cut_distance_m': ('max_cut_distance_m', 'corner'),
    'corner_max_deflection_deg': ('max_deflection_deg', 'corner'),
    'corner_geometric_budget_fraction': ('geometric_budget_fraction', 'corner')}
DYNAMICS_CONSTRAINTS = set(DYNAMICS_KEYS)


def _dynamics_declaration(limits, model=None):
    """The motion.dynamics block of a constraint group (validated by MotionDynamics)."""
    from activebench.motion_dynamics import CORNER_POLICY, MODEL, MotionDynamics
    block, corner = dict(model=MODEL if model is None else model), dict(policy=CORNER_POLICY)
    for key, (name, sub) in DYNAMICS_KEYS.items():
        (corner if sub else block)[name] = float(limits[key])
    block['corner'] = corner
    return MotionDynamics.from_dict(block).declaration()


def _dynamics_conflict(config):
    """Why a scene config cannot execute motion.dynamics (EpisodeSpec: realtime_wall_v1, no navmesh), or None."""
    episode = config.get('episode') or {}
    clock = episode.get('clock_mode', 'sync_wall')
    if clock != 'realtime_wall_v1':
        return ('motion dynamics constraints require clock_mode realtime_wall_v1 (this scene uses %s); remove the '
                'dynamics group' % clock)
    if episode.get('collision') == 'navmesh':
        return ('motion dynamics constraints do not support navmesh collision (prepare the swept collision first, '
                'or remove the dynamics group)')
    motion = config.get('motion') or {}
    declared = motion.get('dynamics')
    if motion.get('pitch_enforcement', 'warn_only') == 'saturate_v1' and not (
            isinstance(declared, dict) and declared.get('model') == 'jerk_limited_bspline_v4'):
        return ('pitch_enforcement saturate_v1 runs on the constant-rate executor; with motion dynamics only '
                'jerk_limited_bspline_v4 enforces the pitch range (remove the dynamics group or the pitch enforcement)')
    return None


def _dynamics_constraints(motion):
    """Constraint group from an imported motion.dynamics block, else the declared defaults."""
    from activebench.motion_dynamics import MotionDynamics
    declared = motion.get('dynamics')
    dynamics = MotionDynamics.from_dict(declared) if isinstance(declared, dict) else MotionDynamics()
    block = dynamics.declaration()
    return {key: (block[sub][name] if sub else block[name]) for key, (name, sub) in DYNAMICS_KEYS.items()}


def _number(value, label, *, minimum=0., strict=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(label + ' must be finite')
    if value < minimum or (strict and value == minimum):
        raise ValueError(label + ' is out of range')
    return float(value)


def _integer(value, label, *, minimum=0, maximum=2**32-1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(label + ' must be a bounded integer')
    return value


def _vector(value, n, label):
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError(label + ' must have length ' + str(n))
    return [_number(x, label, minimum=-math.inf) for x in value]


def _points(value, label):
    if not isinstance(value, list):
        raise ValueError(label + ' must be a list')
    return [_vector(row, 3, label) for row in value]


def _name(value):
    text = re.sub(r'[^A-Za-z0-9_.-]+', '_', str(value)).strip('_.-') or 'scene'
    text = re.sub('_+', '_', text)
    return safe_name(text)


def _scene_asset_key(config):
    """Local stage identity: a portable and an absolute config of the same file are one scene."""
    habitat = config['habitat']
    try:
        path = local_path(habitat['scene_path'])
        dataset = habitat.get('scene_dataset_config_file', 'default')
        dataset = str(local_path(dataset)) if dataset not in (None, '', 'default') else dataset
    except ValueError:  # unresolved variable: the written text is the only identity
        return (str(habitat['scene_path']), habitat.get('scene_dataset_config_file', 'default'))
    return str(path.resolve()) if path.is_file() else (str(path), dataset)


def _constraints(config):
    motion, episode = config.get('motion', {}), config.get('episode', {})
    collision = episode.get('collision_config') or {}
    return dict(body_radius_m=collision.get('body_radius_m', motion.get('body_radius_m', .15)),
                contact_margin_m=collision.get('contact_margin_m', .005),
                max_speed_m_s=motion.get('speed', .5), max_yaw_rate_deg_s=motion.get('yaw_rate_deg', 60.),
                max_pitch_rate_deg_s=motion.get('pitch_rate_deg', 60.),
                startup_clearance_window_s=min(30., float(episode.get('max_sim_time', 300.))),
                min_pitch_deg=motion.get('pitch_min_deg', DEFAULT_PITCH_RANGE_DEG[0]),
                max_pitch_deg=motion.get('pitch_max_deg', DEFAULT_PITCH_RANGE_DEG[1]),
                # the declared defaults only where the scene can execute them; an imported block is always kept
                **(_dynamics_constraints(motion) if isinstance(motion.get('dynamics'), dict)
                   or _dynamics_conflict(config) is None else {}))


def _evaluation():
    return dict(uniform=dict(count=24, seed=20260727, points=[], resolution=512,
                             min_valid_fraction=.5),
                regional=dict(severe_count=20, clean_count=20, candidate_count=160,
                              seed=20260715, reference_interval_s=1., clearance_dt_s=.1,
                              clean_margin_m=.25, severe_threshold=.4, views=[]))


# The roster of a new project: the random walk and the R3CON baseline. The author edits the list.
NEW_PROJECT_METHODS = entry_table('editor.new_project_methods', ['random', 'r3con-pano-native-loop-v1'])


def new_project(configs: list[dict], name='campaign') -> dict:
    """Import real episode payloads; each scene gets four independent profiles."""
    project = dict(schema=SCHEMA, name=_name(name), seed=0, trajectory_seed=0,
                   budget_seconds=300., methods=list(NEW_PROJECT_METHODS), scenes=[])
    by_scene, explicit_profiles, legacy_dynamic = {}, {}, {}
    for original in configs:
        config = copy.deepcopy(original)
        if not isinstance(config, dict) or not isinstance(config.get('habitat'), dict):
            raise ValueError('an imported config must contain habitat settings')
        campaign = config.get('campaign') or {}
        raw_name = campaign.get('scene') or Path(config['habitat']['scene_path']).name.split('.')[0]
        sid = _name(raw_name)
        if sid in by_scene and _scene_asset_key(by_scene[sid]['config']) != _scene_asset_key(config):
            sid += '-' + digest(config['habitat'])[:8]
        if sid not in by_scene:
            scene = dict(id=sid, label=str(raw_name), enabled=True, config=config,
                         start_pose=copy.deepcopy(config.get('start_pose') or [0., 1.5, 0., 0., 0.]),
                         constraints=_constraints(config), difficulty_profiles={}, evaluation=_evaluation())
            for difficulty in DIFFICULTIES:
                scene['difficulty_profiles'][difficulty] = dict(distractors=[], humans=[])
            by_scene[sid] = scene
            explicit_profiles[sid] = set()
            project['scenes'].append(scene)
            if len(project['scenes']) == 1:
                project['seed'] = int(config.get('seed', 0))
                project['trajectory_seed'] = int(config.get('trajectory_seed', config.get('seed', 0)))
                project['budget_seconds'] = float(config.get('episode', {}).get('max_sim_time', 300.))
        scene = by_scene[sid]
        actors = dict(distractors=copy.deepcopy(config.get('distractors', [])),
                      humans=copy.deepcopy(config.get('humans', [])))
        difficulty = str(campaign.get('difficulty', 'dyn' if any(actors.values()) else 'd0'))
        if difficulty == 'd0' and not any(actors.values()):
            # Static settings are the shared base; profile actors stay separate.
            scene['config'] = config
            scene['start_pose'] = copy.deepcopy(config.get('start_pose') or scene['start_pose'])
            scene['constraints'] = _constraints(config)
        if difficulty in DIFFICULTIES[1:]:
            scene['difficulty_profiles'][difficulty] = actors
            explicit_profiles[sid].add(difficulty)
        elif any(actors.values()):
            legacy_dynamic[sid] = actors
        scene['difficulty_profiles']['d0'] = dict(distractors=[], humans=[])
    for scene in project['scenes']:
        sid = scene['id']
        explicit = explicit_profiles[sid]
        source = legacy_dynamic.get(sid)
        initialized = {}
        if source is not None:
            # Deterministic nested subsets are only a starting arrangement. Camera
            # occlusion must still be measured; actor count cannot certify order.
            for level, difficulty in enumerate(DIFFICULTIES[1:], start=1):
                if difficulty in explicit:
                    continue
                scene['difficulty_profiles'][difficulty] = {
                    group: copy.deepcopy(actors[:math.ceil(len(actors) * level / 3)])
                    for group, actors in source.items()}
                initialized[difficulty] = 'legacy_dynamic_nested_actor_subset_v1'
        populated = [scene['difficulty_profiles'][d] for d in DIFFICULTIES[1:]
                     if any(scene['difficulty_profiles'][d].values())]
        if source is None and populated:
            for difficulty in DIFFICULTIES[1:]:
                if difficulty not in explicit:
                    scene['difficulty_profiles'][difficulty] = copy.deepcopy(populated[-1])
                    initialized[difficulty] = 'clone_imported_profile_for_editing_v1'
        scene['difficulty_initialization'] = dict(
            explicit_profiles=sorted(explicit), initialized_profiles=initialized,
            legacy_group_counts={group: len(actors) for group, actors in source.items()} if source else {},
            ordering_status='unmeasured; actor count does not establish occlusion difficulty',
            editing='independent profiles; sample both evaluation groups after changes')
    return validate_project(project)


def _runtime_actor(actor):
    return {k: copy.deepcopy(v) for k, v in actor.items()
            if k not in ('editor_provenance', 'kind', 'id')}


def _validate_actor(actor, *, human=False):
    if not isinstance(actor, dict) or not isinstance(actor.get('name'), str) or not actor['name']:
        raise ValueError('actors require nonempty names')
    trajectory = actor.get('trajectory')
    if not isinstance(trajectory, dict):
        raise ValueError('actor trajectory must be an object')
    if human:
        from activebench.humans import HumanSpec
        if 'heading_offset_rad' in trajectory:
            if trajectory.get('type') != 'waypoint_patrol':
                raise ValueError('human heading_offset_rad requires waypoint_patrol')
            _number(trajectory['heading_offset_rad'], 'human heading offset', minimum=-math.inf)
        if trajectory.get('type') == 'waypoint_patrol':
            candidate = dict(_runtime_actor(actor), trajectory=dict(type='recorded_crowd'))
            HumanSpec.from_dict(candidate)
            _points(trajectory.get('waypoints'), 'human waypoints')
            path = make_trajectory(trajectory)
            if not np.isfinite(path.waypoints).all():
                raise ValueError('human waypoints must be finite')
        elif trajectory.get('type') == 'recorded_crowd':
            HumanSpec.from_dict(_runtime_actor(actor))
            if not isinstance(trajectory.get('path'), str) or not trajectory['path']:
                raise ValueError('recorded human requires a recording path')
            _integer(trajectory.get('index'), 'human recording index')
            if trajectory.get('sha256') is not None and not re.fullmatch('[0-9a-f]{64}', trajectory['sha256']):
                raise ValueError('recording sha256 must be lowercase hexadecimal')
        else:
            raise ValueError('human trajectory must be waypoint_patrol or recorded_crowd')
    else:
        from activebench.distractors import DistractorSpec
        spec = DistractorSpec.from_dict(actor)
        if not spec.object_template:
            raise ValueError('object template is required')
        path = spec.build_trajectory()
        for time in (0., 1.):
            point, yaw = path.pose_at(time)
            if not np.isfinite(point).all() or not math.isfinite(yaw):
                raise ValueError('object trajectory must be finite')
        if actor.get('scale') is not None:
            _number(actor['scale'], 'object scale', strict=True)


def _validate_surface(surface):
    """Bound actual SurfaceSampleConfig overrides without inventing new knobs."""
    from dataclasses import fields
    from activebench.eval.surface_samples import SurfaceSampleConfig
    if surface is None:
        return {}
    allowed = {field.name for field in fields(SurfaceSampleConfig)}
    if not isinstance(surface, dict) or set(surface) - allowed:
        raise ValueError('surface overrides must use SurfaceSampleConfig fields only')
    config = SurfaceSampleConfig(**surface)
    for key in ('grid_spacing', 'max_depth', 'voxel_size'):
        _number(getattr(config, key), 'surface ' + key, strict=True)
    for key in ('margin', 'min_depth'):
        _number(getattr(config, key), 'surface ' + key)
    if config.max_depth <= config.min_depth:
        raise ValueError('surface max_depth must exceed min_depth')
    if _number(config.min_view_cos, 'surface min_view_cos') > 1:
        raise ValueError('surface min_view_cos must be <=1')
    for key, maximum in (('num_heights',128), ('yaw_bins',1024), ('points_per_frame',10_000_000)):
        _integer(getattr(config, key), 'surface ' + key, minimum=1, maximum=maximum)
    _integer(config.seed, 'surface seed')
    if not isinstance(config.pitches_deg, (list, tuple)) or not 1 <= len(config.pitches_deg) <= 181:
        raise ValueError('surface pitches_deg must contain 1..181 angles')
    for pitch in config.pitches_deg:
        if not -90 <= _number(pitch, 'surface pitch', minimum=-math.inf) <= 90:
            raise ValueError('surface pitch must be between -90 and 90 degrees')
    return copy.deepcopy(surface)


def validate_project(project) -> dict:
    """Validate syntax and supported contracts, without geometric certification."""
    if not isinstance(project, dict) or project.get('schema') != SCHEMA:
        raise ValueError('unsupported editor project schema')
    # JSON roundtrip rejects nonportable payloads, NaN and object instances.
    try:
        result = json.loads(json.dumps(project, allow_nan=False))
    except (ValueError, TypeError) as exc:
        raise ValueError('project must contain finite JSON-compatible values') from exc
    safe_name(result.get('name'))
    _integer(result.get('seed'), 'seed')
    _integer(result.get('trajectory_seed'), 'trajectory seed')
    duration = _number(result.get('budget_seconds'), 'budget_seconds', strict=True)
    if not isinstance(result.get('methods'), list) or not result['methods']:
        raise ValueError('project needs at least one method')
    for method in result['methods']:
        safe_name(method)
    if len(set(result['methods'])) != len(result['methods']):
        raise ValueError('method names must be unique')
    if not isinstance(result.get('scenes'), list):
        raise ValueError('project scenes must be a list')
    seen = set()
    for scene in result['scenes']:
        if not isinstance(scene, dict):
            raise ValueError('each scene must be an object')
        sid = safe_name(scene.get('id'))
        if sid in seen:
            raise ValueError('duplicate scene id: ' + sid)
        seen.add(sid)
        if type(scene.get('enabled')) is not bool:
            raise ValueError('scene enabled must be boolean')
        config = scene.get('config')
        if not isinstance(config, dict) or not isinstance(config.get('habitat'), dict):
            raise ValueError('scene requires original habitat config')
        if not isinstance(config['habitat'].get('scene_path'), str) or not config['habitat']['scene_path']:
            raise ValueError('scene_path must be nonempty')
        # Validate the imported model before preserving it during export. Retired models must not be
        # silently replaced with a current model under the same project digest.
        motion = config.get('motion')
        declared = motion.get('dynamics') if isinstance(motion, dict) else None
        if declared is not None:
            from activebench.motion_dynamics import MotionDynamics
            try:
                MotionDynamics.from_dict(declared)
            except ValueError as exc:
                raise ValueError('scene %s config: %s' % (sid, exc)) from exc
        _vector(scene.get('start_pose'), 5, 'start pose')
        limits = scene.get('constraints')
        if not isinstance(limits, dict) or set(limits) - PITCH_CONSTRAINTS - DYNAMICS_CONSTRAINTS != CONSTRAINTS:
            raise ValueError('only supported embodiment constraints are accepted')
        for key, value in limits.items():
            if key in PITCH_CONSTRAINTS:
                _number(value, key, minimum=-90.)
            elif key in DYNAMICS_CONSTRAINTS:
                _number(value, key)
            else:
                _number(value, key, strict=key not in ('contact_margin_m', 'startup_clearance_window_s'))
        if PITCH_CONSTRAINTS & set(limits) and (not PITCH_CONSTRAINTS <= set(limits)
                or not limits['min_pitch_deg'] < limits['max_pitch_deg'] <= 90.):
            raise ValueError('pitch range requires -90 <= min_pitch_deg < max_pitch_deg <= 90')
        if DYNAMICS_CONSTRAINTS & set(limits):
            if not DYNAMICS_CONSTRAINTS <= set(limits):
                raise ValueError('motion dynamics constraints are declared all or none: '
                                 + ', '.join(sorted(DYNAMICS_CONSTRAINTS)))
            conflict = _dynamics_conflict(config)
            if conflict is not None:
                raise ValueError(conflict)
            _dynamics_declaration(limits)    # ranges (MotionDynamics)
            if (config.get('episode') or {}).get('collision') == 'swept3d_v1' and \
                    0.3 < limits['control_delay_s'] + .05 - 1e-12:
                raise ValueError('the look-ahead reaction time 0.3 s must be at least control_delay_s + 0.05 s')
        if limits['startup_clearance_window_s'] > duration:
            raise ValueError('startup clearance window exceeds acquisition budget')
        profiles = scene.get('difficulty_profiles')
        if not isinstance(profiles, dict) or set(profiles) != set(DIFFICULTIES):
            raise ValueError('exactly four difficulty profiles d0/d1/d2/d3 are required')
        for difficulty, profile in profiles.items():
            if not isinstance(profile, dict) or set(profile) != {'humans', 'distractors'}:
                raise ValueError('profiles require humans and distractors')
            names = []
            for group in ('distractors', 'humans'):
                if not isinstance(profile[group], list):
                    raise ValueError('profile actors must be lists')
                for actor in profile[group]:
                    _validate_actor(actor, human=group == 'humans')
                    names.append(actor['name'])
            if len(names) != len(set(names)):
                raise ValueError('actor names must be unique within a profile')
            if difficulty == 'd0' and names:
                raise ValueError('d0 is static and cannot contain dynamic actors')
        evaluation = scene.get('evaluation')
        if (not isinstance(evaluation, dict) or not {'uniform', 'regional'} <= set(evaluation)
                or set(evaluation) - {'uniform', 'regional', 'surface', 'coverage_shell_aabb'}):
            raise ValueError('two evaluation catalogs are required')
        if 'surface' in evaluation:
            evaluation['surface'] = _validate_surface(evaluation['surface'])
        if 'coverage_shell_aabb' in evaluation:
            # Reviewed scene metadata (scene_declared_coverage_shell_v1): the coverage reference keeps only surfaces
            # inside this shell (activebench.eval.coverage_reference); it contains the declared workspace box.
            from activebench.eval.coverage_reference import declared_shell
            try:
                declared_shell(evaluation['coverage_shell_aabb'], config['habitat'].get('workspace_aabb'))
            except ValueError as exc:
                raise ValueError('scene %s: %s' % (sid, exc)) from exc
        uniform, regional = evaluation['uniform'], evaluation['regional']
        _integer(uniform.get('count'), 'uniform count', minimum=1, maximum=4096)
        _integer(uniform.get('seed'), 'uniform seed')
        _integer(uniform.get('resolution'), 'cube resolution', minimum=16, maximum=4096)
        if _number(uniform.get('min_valid_fraction'), 'minimum valid fraction', strict=True) > 1:
            raise ValueError('minimum valid fraction must be <=1')
        _points(uniform.get('points'), 'uniform camera centers')
        for key in ('severe_count', 'clean_count', 'candidate_count'):
            _integer(regional.get(key), key, minimum=1, maximum=10000)
        _integer(regional.get('seed'), 'regional seed')
        for key in ('reference_interval_s', 'clearance_dt_s'):
            _number(regional.get(key), key, strict=True)
        _number(regional.get('clean_margin_m'), 'clean margin')
        if _number(regional.get('severe_threshold'), 'severe threshold', strict=True) > 1:
            raise ValueError('severe threshold must be <=1')
        if not isinstance(regional.get('views'), list):
            raise ValueError('regional views must be a list')
        for view in regional['views']:
            if not isinstance(view, dict):
                raise ValueError('regional view must be an object')
            if set(view) - {'position', 'yaw', 'pitch', 'stratum'}:
                raise ValueError('regional measured labels cannot be authored in camera views')
            _vector(view.get('position'), 3, 'regional position')
            _number(view.get('yaw'), 'regional yaw', minimum=-math.inf)
            _number(view.get('pitch'), 'regional pitch', minimum=-math.inf)
            if view.get('stratum', 'level') not in ('level', 'lookup', 'lookdown', 'route', 'up', 'down', 'edited'):
                raise ValueError('invalid regional camera orientation stratum')
        if 'measurement' in regional:
            from .measurements import validate_measurement
            validate_measurement(regional['measurement'])
    return result


def _scene(project, scene_id):
    for scene in project['scenes']:
        if scene['id'] == scene_id:
            return scene
    raise ValueError('unknown scene: ' + str(scene_id))


def _write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('x') as out:
        out.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n')


def _write_npz(path, arrays):
    """Use fixed ZIP headers so equal trajectories have identical file hashes."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('xb') as stream, zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for key, array in sorted(arrays.items()):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asarray(array), allow_pickle=False)
            entry = zipfile.ZipInfo(key + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o600 << 16
            archive.writestr(entry, buffer.getvalue())


def _turning_times(trajectory, duration):
    speed, phase = trajectory.speed, trajectory.phase
    length = trajectory._path_length
    period = length if trajectory.mode == 'loop' else 2 * length
    offsets = trajectory._cum
    if trajectory.mode == 'pingpong':
        offsets = np.concatenate([offsets, 2 * length - offsets])
    low = phase * speed
    high = (duration + phase) * speed
    times = [0., duration]
    for offset in offsets:
        first = math.ceil((low - float(offset)) / period)
        last = math.floor((high - float(offset)) / period)
        if last-first > 1_000_000:
            raise ValueError('trajectory has too many turns for bounded export')
        for cycle in range(first, last + 1):
            t = (float(offset) + cycle * period) / speed - phase
            if 0 < t < duration:
                times.append(t)
    return np.unique(times)


def compile_human_recording(humans, duration, path, frequency=30.) -> dict:
    """Compile GUI polylines including exact corner/reversal times and horizon."""
    if duration * frequency > 2_000_000 or len(humans) > 128:
        raise ValueError('human recording exceeds bounded export size')
    trajectories = [make_trajectory(h['trajectory']) for h in humans]
    times = np.unique(np.concatenate([np.linspace(0., duration, max(2, math.ceil(duration * frequency) + 1))]
                                     + [_turning_times(t, duration) for t in trajectories]))
    positions = np.empty((len(times), len(humans), 3), dtype='<f8')
    headings = np.empty((len(times), len(humans)), dtype='<f8')
    for index, trajectory in enumerate(trajectories):
        heading_offset = _number(humans[index]['trajectory'].get('heading_offset_rad', 0.),
                                 'human heading offset', minimum=-math.inf)
        for k, time in enumerate(times):
            position, _ = trajectory.pose_at(float(time))
            positions[k, index] = position
            # Habitat articulated humanoid asset base axes differ from rigid objects.
            dt = min(1e-5, max(1e-9, duration / 1e8))
            before = trajectory.pose_at(max(0., float(time) - dt))[0]
            after = trajectory.pose_at(min(duration, float(time) + dt))[0]
            direction = after-before
            if float(np.linalg.norm(direction)) < 1e-10:
                after = trajectory.pose_at(float(time) + dt)[0]
                direction = after-position
            headings[k, index] = (math.atan2(-float(direction[2]), float(direction[0])) if trajectory.face_motion else 0.) + heading_offset
    metadata = dict(schema='activebench_editor_human_waypoint_recording_v1', duration_s=duration,
                    frequency_hz=frequency, turning_knots_included=True, heading='atan2(-dz, dx)',
                    paths=[dict(name=h['name'], trajectory=h['trajectory']) for h in humans],
                    clearance='not_certified; requires simulator validation')
    if any(h['trajectory'].get('heading_offset_rad', 0.) != 0. for h in humans):
        metadata.update(heading='atan2(-dz, dx) + explicit per-trajectory heading_offset_rad',
                        heading_offset_scope='Opt-in native avatar alignment; default recordings retain legacy headings.')
    _write_npz(path, dict(times=times, positions=positions, headings=headings,
                          metadata=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False))))
    return dict(type='recorded_crowd', path=str(Path(path).absolute()), sha256=file_digest(path))


def import_recorded_human(human, max_waypoints=64) -> dict:
    """Explicit, approximate GUI conversion; retain the immutable original track."""
    from activebench.humans import RecordedHumanTrajectory
    _integer(max_waypoints, 'max waypoints', minimum=2, maximum=10000)
    result = copy.deepcopy(human)
    track = RecordedHumanTrajectory(human['trajectory'])
    times, positions, _, distances, _ = track.data
    indices = np.unique(np.linspace(0, len(times)-1, min(max_waypoints, len(times))).astype(int))
    points = positions[indices, track.index]
    walked = float(distances[-1, track.index])
    if walked <= 0:
        raise ValueError('stationary recordings cannot be converted to a patrol')
    result['trajectory'] = dict(type='waypoint_patrol', waypoints=points.tolist(),
                               speed=walked / float(times[-1]), mode='pingpong', phase=0., face_motion=True)
    # Keep provenance outside HumanSpec because its constructor is deliberately strict.
    return dict(human=result, conversion=dict(approximate=True,
                policy='uniform_time_downsample_to_pingpong_v1', source=copy.deepcopy(human['trajectory']),
                source_samples=len(times), waypoint_count=len(points), original_duration_s=float(times[-1])))


def collision_requirements(config, constraints) -> dict:
    """Inspect proxy recipe identity, never infer start or path clearance."""
    episode = config.get('episode', {})
    collision = episode.get('collision_config') or {}
    result = dict(status='pending', clearance_verified=False, requires_prepare_collision=False,
                  reasons=[])
    if episode.get('collision', 'none') != 'swept3d_v1':
        result.update(requires_prepare_collision=True)
        result['reasons'].append('swept3d_collision_not_configured')
        return result
    try:
        path = local_path(collision.get('proxy_path', ''))
        if not path.is_file():
            raise ValueError('collision_proxy_missing')
        # the published version of the named proxy with cleaned metadata counts as that proxy (activebench.file_identity)
        if not isinstance(collision.get('proxy_sha256'), str) or not matches(path, collision['proxy_sha256'],
                                                                              file_digest(path)):
            raise ValueError('collision_proxy_hash_mismatch')
        with np.load(path, allow_pickle=False) as arrays:
            if 'schema' not in arrays or str(arrays['schema'].item()) != 'activebench_frozen_voxel_collision_v1':
                raise ValueError('collision_proxy_schema_mismatch')
            recipe = json.loads(str(arrays['proxyrecipe'].item()))
        if recipe.get('qualified_for_runtime') is not True:
            raise ValueError('collision_proxy_not_qualified')
        for key in ('body_radius_m', 'contact_margin_m'):
            if recipe.get(key) != constraints[key] or collision.get(key) != constraints[key]:
                raise ValueError('collision_proxy_clearance_recipe_mismatch')
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        result['requires_prepare_collision'] = True
        result['reasons'].append(str(exc))
    result['reasons'].append('start_and_actor_sweeps_not_validated')
    return result


def compile_scene(project, scene_id, difficulty, directory: Path) -> dict:
    project = validate_project(project)
    if difficulty not in DIFFICULTIES:
        raise ValueError('unknown difficulty: ' + str(difficulty))
    scene = _scene(project, scene_id)
    config = copy.deepcopy(scene['config'])
    config['seed'], config['trajectory_seed'] = project['seed'], project['trajectory_seed']
    config['start_pose'] = copy.deepcopy(scene['start_pose'])
    limits = scene['constraints']
    motion = config.setdefault('motion', {})
    motion.update(speed=limits['max_speed_m_s'],
        yaw_rate_deg=limits['max_yaw_rate_deg_s'], pitch_rate_deg=limits['max_pitch_rate_deg_s'],
        body_radius_m=limits['body_radius_m'])
    for key in ('pitch_min_deg', 'pitch_max_deg'):
        motion.pop(key, None)  # the document's declaration replaces any imported range
    if 'min_pitch_deg' in limits:
        motion.update(pitch_min_deg=limits['min_pitch_deg'], pitch_max_deg=limits['max_pitch_deg'])
    declared = motion.pop('dynamics', None)  # constraints replace values while preserving an explicit model
    model = declared['model'] if isinstance(declared, dict) else None
    dynamics = _dynamics_declaration(limits, model=model) if DYNAMICS_CONSTRAINTS <= set(limits) else None
    if dynamics is not None:
        motion['dynamics'] = dynamics
    episode = config.setdefault('episode', {})
    episode['max_sim_time'] = project['budget_seconds']
    # Preserve original clocks/runtime/IMU and do not silently change algorithms.
    if episode.get('collision') == 'swept3d_v1':
        # New exports use the platform's campaign response (activebench.episode.campaign_collision_response): whole-action
        # rejection on the constant-rate executor, the look-ahead stop when the document declares
        # motion dynamics (2026-11-08). Existing frozen exports keep their declared response.
        from activebench.episode import campaign_collision_response
        for key in ('collision_lookahead_s', 'collision_reaction_s', 'collision_brake_decel_m_s2'):
            episode.pop(key, None)  # look-ahead parameters belong to the look-ahead response only
        episode['collision_response'] = campaign_collision_response(motion)
        if episode['collision_response'] == 'lookahead_stop_v1':
            episode['collision_lookahead_s'] = 1.0
            episode['collision_reaction_s'] = 0.3
            # Declared dynamics: the look-ahead brake is the jerk-limited stop at A.
            episode['collision_brake_decel_m_s2'] = dynamics['max_acceleration_m_s2']
        episode.setdefault('collision_config', {}).update(
            body_radius_m=limits['body_radius_m'], contact_margin_m=limits['contact_margin_m'])
    profile = scene['difficulty_profiles'][difficulty]
    config['distractors'] = [_runtime_actor(h) for h in profile['distractors']]
    config['humans'] = [_runtime_actor(h) for h in profile['humans']]
    editable = [h for h in config['humans'] if h['trajectory']['type'] == 'waypoint_patrol']
    if editable:
        recording = compile_human_recording(editable, project['budget_seconds'], Path(directory) / 'humans.npz')
        index = 0
        for human in config['humans']:
            if human['trajectory']['type'] == 'waypoint_patrol':
                human['trajectory'] = dict(recording, index=index)
                index += 1
    # Existing recordings must really cover the new budget; keep their hashes.
    from activebench.humans import RecordedHumanTrajectory
    for human in config['humans']:
        # The compiled config keeps the recording path as written; only the read expands it.
        track = RecordedHumanTrajectory(expanded_values(human['trajectory']))
        if track.data[0][-1] < project['budget_seconds'] - 1e-7:
            raise ValueError('human recording does not cover the full acquisition horizon: ' + human['name'])
    config.setdefault('campaign', {}).update(scene=scene['id'], difficulty=difficulty,
                                            protocol='activebench-editor-ros-v1')
    config['editor'] = dict(schema=SCHEMA, project_sha256=digest(project),
        startup_clearance_window_s=limits['startup_clearance_window_s'],
        collision_validation=collision_requirements(config, limits),
        difficulty_ordering='unmeasured; evaluate occlusion after edits')
    from activebench.episode import EpisodeSpec
    EpisodeSpec.from_dict(config)
    return config


def _read_mapping(path):
    try:
        path = Path(path)
        # YAML 1.1 reads JSON numbers such as 1e-05 as strings. Native JSON
        # parsing preserves calibration values and derived source fingerprints.
        value = json.loads(path.read_text()) if path.suffix.lower() == '.json' else yaml.safe_load(path.read_text())
    except (yaml.YAMLError, json.JSONDecodeError) as exc:
        raise ValueError('invalid YAML/JSON configuration: ' + str(path)) from exc
    if not isinstance(value, dict):
        raise ValueError('configuration must contain a mapping: ' + str(path))
    return value


def _bundle_path(root, relative):
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError('export paths must be nonempty relative strings')
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('export path escapes its root: ' + relative)
    return path


def _import_bundle(root, source):
    """Read the original editable document, never reconstruct it from cells.

    Only the small project/recipe identities are checked here. Execution still
    uses the campaign runner's complete frozen-file and external-asset checks.
    """
    campaign_path = root / 'campaign.yaml'
    campaign = _read_mapping(campaign_path)
    if campaign.get('schema') != 'activebench_editor_campaign_v1':
        raise ValueError('unsupported exported campaign schema')
    manifest = _read_mapping(_bundle_path(root, campaign.get('manifest')))
    if manifest.get('schema') != 'activebench_editor_export_manifest_v1':
        raise ValueError('unsupported exported manifest schema')
    if _bundle_path(root, manifest.get('campaign')) != campaign_path:
        raise ValueError('campaign and manifest entry paths disagree')
    project_path = _bundle_path(root, campaign.get('project'))
    files = manifest.get('files')
    if not isinstance(files, dict):
        raise ValueError('export manifest requires file identities')
    for path in (campaign_path, project_path):
        relative = str(path.relative_to(root))
        if relative not in files or file_digest(path) != files[relative]:
            raise ValueError('frozen export file changed: ' + relative)
    project = validate_project(_read_mapping(project_path))
    if digest(project) != manifest.get('project_sha256'):
        raise ValueError('project identity differs from the export manifest')
    for key in ('name', 'seed', 'trajectory_seed', 'budget_seconds', 'methods'):
        if campaign.get(key) != project.get(key):
            raise ValueError('campaign recipe differs from its project: ' + key)
    return dict(project=project, path=str(project_path), source_path=str(source),
                writable=False, format='campaign_bundle')


def _episode_asset_paths(config, directory):
    """Anchor direct file references while preserving Habitat template handles.

    A portable value (``${ACTIVEBENCH_ROOT}/...``) that names an absolute location is kept as
    written, so a draft imported from a packaged episode saves without machine paths.
    """
    config = copy.deepcopy(config)

    def anchor(value, *, handle=False):
        if not isinstance(value, str) or not value or value == 'default':
            return value
        expanded = expand(value)
        path = Path(expanded)
        if is_portable(value) and path.is_absolute():
            return value
        if handle and not path.suffix and path.name == expanded and not (directory / path).exists():
            return expanded
        return str((directory / path).resolve())

    habitat = config['habitat']
    dataset_handle = habitat.get('scene_dataset_config_file', 'default') != 'default'
    habitat['scene_path'] = anchor(habitat['scene_path'], handle=dataset_handle)
    for key in ('scene_dataset_config_file', 'physics_config_file'):
        if key in habitat:
            habitat[key] = anchor(habitat[key])
    for actor in config.get('distractors', []):
        if 'object_template' in actor:
            actor['object_template'] = anchor(actor['object_template'], handle=True)
    for actor in config.get('humans', []):
        for key in ('asset', 'motion'):
            if key in actor:
                actor[key] = anchor(actor[key])
        trajectory = actor.get('trajectory', {})
        if 'path' in trajectory:
            trajectory['path'] = anchor(trajectory['path'])
    collision = config.get('episode', {}).get('collision_config') or {}
    if 'proxy_path' in collision:
        collision['proxy_path'] = anchor(collision['proxy_path'])
    return config


def import_project(path: Path) -> dict:
    """Load an editable document or import a frozen campaign/episode as a draft.

    ``path`` is the actual file used for revision checks, ``source_path`` is the
    user's selection, and ``writable`` permits updating only native project
    files outside immutable bundles. Imports reference assets without copying.
    """
    source = Path(path).expanduser().absolute()
    selected = source.resolve()
    if not selected.exists():
        raise FileNotFoundError('configuration does not exist: ' + str(source))
    # Resolve symlinks before ownership detection, including a direct selection
    # of provenance/project.yaml or an individual compiled episode in a bundle.
    folder = selected if selected.is_dir() else selected.parent
    for root in (folder, *folder.parents):
        campaign_path = root / 'campaign.yaml'
        if campaign_path.is_file():
            if _read_mapping(campaign_path).get('schema') == 'activebench_editor_campaign_v1':
                return _import_bundle(root, source)
    if selected.is_dir():
        candidates = [selected / name for name in ('project.yaml', 'project.yml', 'project.json')
                      if (selected / name).is_file()]
        if not candidates:
            raise ValueError('directory contains no editor project or exported campaign')
        if len(candidates) != 1:
            raise ValueError('directory contains multiple project files; choose one explicitly')
        selected = candidates[0]
    if selected.suffix.lower() not in ('.yaml', '.yml', '.json'):
        raise ValueError('configuration must be a YAML or JSON file')
    payload = _read_mapping(selected)
    if payload.get('schema') == SCHEMA:
        project = validate_project(payload)
        if not project['scenes']:
            raise ValueError('editor project contains no scenes; choose a configured project or episode')
        return dict(project=project, path=str(selected), source_path=str(source),
                    writable=True, format='editor_project')
    if payload.get('schema') == 'activebench_editor_campaign_v1':
        # A recipe without its provenance cannot recover independent actor
        # profiles, camera groups and other editable state faithfully.
        raise ValueError('exported campaign requires its project and provenance manifest')
    if 'schema' in payload or not isinstance(payload.get('habitat'), dict):
        raise ValueError('unsupported configuration; choose an editor project, exported campaign or episode')
    if not isinstance(payload['habitat'].get('scene_path'), str) or not payload['habitat']['scene_path']:
        raise ValueError('episode configuration requires habitat.scene_path')
    try:
        payload = _episode_asset_paths(payload, selected.parent)
        from activebench.episode import EpisodeSpec
        EpisodeSpec.from_dict(payload)
        project = new_project([payload], name=selected.stem)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('invalid episode configuration: ' + str(exc)) from exc
    return dict(project=project, path=str(selected), source_path=str(source),
                writable=False, format='episode_config')


def load_project(path: Path) -> dict:
    return import_project(path)['project']


def validate_save_path(path: Path) -> None:
    """Keep every file in a frozen export outside editable Save/Save As targets."""
    destination = Path(path).expanduser().resolve()
    for root in (destination.parent, *destination.parent.parents):
        campaign = root / 'campaign.yaml'
        if campaign.is_file() and _read_mapping(campaign).get('schema') == 'activebench_editor_campaign_v1':
            raise ValueError('Choose a destination outside the immutable campaign bundle')


def _stage_asset_dependencies(template, key=None):
    """Follow explicit stage files without discovering unrelated dataset assets.

    A calibrated stage can reference an unchanged source GLB, separate collision
    geometry and a newly built navigation mesh. Freeze that complete declared
    chain, including external glTF buffers/images, rather than only its small
    stage JSON. Never infer the source model's adjacent, potentially unscaled
    navmesh as a dependency of the calibrated stage.

    Returns {resolved file: portable identity text or None}; ``key`` is the
    template's portable project text, which relative dependencies inherit.
    """
    from urllib.parse import unquote, urlsplit
    pending, paths = [(Path(template).expanduser().resolve(), key)], {}
    fields = ('render_asset', 'collision_asset', 'nav_asset', 'semantic_asset',
              'semantic_descriptor_filename')
    while pending:
        path, path_key = pending.pop()
        if path in paths:
            continue
        paths[path] = path_key
        if not path.is_file():
            continue
        if path.suffix.lower() == '.json':
            try:
                metadata = json.loads(path.read_text())
            except (OSError, ValueError) as exc:
                raise ValueError('Cannot freeze stage asset metadata: ' + str(path)) from exc
            if not isinstance(metadata, dict):
                raise ValueError('Stage asset metadata must contain an object: ' + str(path))
            for field in fields:
                value = metadata.get(field)
                if value is None or value in ('', 'NONE', 'none', 'default'):
                    continue
                if not isinstance(value, str):
                    raise ValueError('Stage asset reference must be a path string: ' + field)
                dependency = Path(value).expanduser()
                dependency = (path.parent / dependency).resolve()
                # Unsuffixed primitive/template handles are not direct files.
                if dependency.suffix or dependency.is_file() or Path(value).is_absolute():
                    pending.append((dependency, child_key(path_key, value)))
        elif path.suffix.lower() in ('.glb', '.gltf'):
            from .assets import _gltf_resources
            resources = {}
            uris = _gltf_resources(path, resources, '', [])
            pending.extend((Path(resources[name]).resolve(), child_key(path_key, unquote(urlsplit(uri).path)))
                           for uri, name in uris.items())
    return paths


def _external_asset_records(project):
    """Freeze known direct dependencies without copying any large payloads.

    A portable project value keeps its written text as the identity key, and a
    file it declares by a relative path gets the joined portable text; the record
    hashes the expanded local file. Other values keep their resolved absolute key.
    """
    paths = {}

    def add(path, key=None):
        if paths.get(path) is None:
            paths[path] = key

    def reference(value):
        return local_path(value), (value if is_portable(value) else None)

    for scene in project['scenes']:
        if not scene['enabled']:
            continue
        habitat = scene['config']['habitat']
        for name in ('scene_path', 'scene_dataset_config_file', 'physics_config_file'):
            value = habitat.get(name)
            if value and value != 'default':
                path, key = reference(value)
                if name != 'scene_path' or path.suffix or path.is_file():
                    add(path, key)
                if name == 'scene_path':
                    if path.name.endswith('.stage_config.json'):
                        for dependency, dependency_key in _stage_asset_dependencies(path, key).items():
                            add(dependency, dependency_key)
                    nav = path.with_name(path.name.removesuffix('.gs.ply') + '.navmesh') if path.name.endswith('.gs.ply') else path.with_suffix('.navmesh')
                    if nav.is_file():
                        add(nav, child_key(key, nav.name))
        for profile in scene['difficulty_profiles'].values():
            for actor in profile['distractors']:
                path, key = reference(actor['object_template'])
                if path.suffix == '.json':
                    add(path, key)
                    if path.is_file():
                        try:
                            spec = json.loads(path.read_text())
                            for name in ('render_asset', 'collision_asset'):
                                if spec.get(name):
                                    add(path.parent / spec[name], child_key(key, spec[name]))
                        except (ValueError, OSError):
                            pass
            for actor in profile['humans']:
                asset, asset_key = reference(actor['asset'])
                template = asset.with_suffix('.ao_config.json')
                template_key = child_key(asset_key, template.name)
                add(asset, asset_key)
                add(*reference(actor['motion']))
                add(template, template_key)
                if template.is_file():
                    try:
                        spec = json.loads(template.read_text())
                        if spec.get('render_asset'):
                            add(template.parent / spec['render_asset'], child_key(template_key, spec['render_asset']))
                    except (ValueError, OSError):
                        pass
                trajectory = actor['trajectory']
                if trajectory['type'] == 'recorded_crowd':
                    add(*reference(trajectory['path']))
        proxy = (scene['config'].get('episode', {}).get('collision_config') or {}).get('proxy_path')
        if proxy:
            add(*reference(proxy))
    records = {}
    for path, key in sorted(paths.items(), key=lambda item: str(item[0])):
        if key is not None:
            try:
                if local_path(key).resolve() != path.resolve():
                    key = None  # a symlinked '..' makes the joined text name another file
            except ValueError:
                key = None
        if path.is_file():
            records[key or str(path.resolve())] = dict(sha256=file_digest(path), bytes=path.stat().st_size)
        else:
            records[key or str(path.absolute())] = dict(missing=True)
    return records


def export_project(project, destination: Path) -> dict:
    """Write a new fixed-layout bundle. Existing outputs are never overwritten."""
    project = validate_project(project)
    destination = Path(destination).expanduser().absolute()
    destination.mkdir(parents=True, exist_ok=False)
    for name in ('configs', 'trajectories', 'evaluation', 'provenance'):
        (destination / name).mkdir()
    with (destination / 'provenance' / 'project.yaml').open('x') as out:
        yaml.safe_dump(project, out, sort_keys=False)
    configs, evaluations, diagnostics = [], {}, []
    for scene in project['scenes']:
        if not scene['enabled']:
            continue
        evaluations[scene['id']] = copy.deepcopy(scene['evaluation'])
        for group, settings in scene['evaluation'].items():
            if group == 'coverage_shell_aabb':  # scene metadata, not a camera catalog
                continue
            _write_json(destination / 'evaluation' / scene['id'] / (group + '.json'),
                        dict(schema='activebench_editor_evaluation_draft_v1', group=group,
                             settings=settings, status='pending_reference_preparation'))
        for difficulty in DIFFICULTIES:
            folder = destination / 'trajectories' / scene['id'] / difficulty
            payload = compile_scene(project, scene['id'], difficulty, folder)
            relative = Path('configs') / ('%s__%s__s%d.yaml' % (scene['id'], difficulty, project['seed']))
            path = destination / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x') as out:
                yaml.safe_dump(payload, out, sort_keys=False)
            configs.append(dict(scene_id=scene['id'], difficulty=difficulty,
                                seed=project['seed'], path=str(relative)))
            diagnostics.append(dict(scene_id=scene['id'], difficulty=difficulty,
                                    **payload['editor']['collision_validation']))
    if not configs:
        raise ValueError('export needs at least one enabled scene')
    campaign = dict(schema='activebench_editor_campaign_v1', name=project['name'],
        seed=project['seed'], trajectory_seed=project['trajectory_seed'],
        budget_seconds=project['budget_seconds'], methods=project['methods'], configs=configs,
        project='provenance/project.yaml', manifest='provenance/manifest.json',
        evaluation=evaluations, evaluation_assets='evaluation/prepared/assets',
        regional_assets='evaluation/prepared/regional',
        runs='runs', validation_status='pending_simulator_validation')
    with (destination / 'campaign.yaml').open('x') as out:
        yaml.safe_dump(campaign, out, sort_keys=False)
    external_assets = _external_asset_records(project)
    hashes = {str(p.relative_to(destination)): file_digest(p)
              for p in sorted(destination.rglob('*')) if p.is_file()}
    manifest = dict(schema='activebench_editor_export_manifest_v1', project_sha256=digest(project),
        campaign='campaign.yaml', configs=configs, evaluation=evaluations,
        files=hashes, external_asset_identities=external_assets, validation=dict(status='pending_simulator_validation', clearance_verified=False,
        profiles_ordered_by_measured_occlusion=False, diagnostics=diagnostics),
        external_assets='referenced by path and content hash; original RGB/depth/model files are never copied',
        coordinate_frame='Habitat Y-up; meters, radians; camera center positions')
    _write_json(destination / 'provenance' / 'manifest.json', manifest)
    return dict(root=str(destination), path=str(destination), campaign=str(destination / 'campaign.yaml'),
                project=str(destination / 'provenance' / 'project.yaml'), manifest=manifest,
                configs=configs, evaluation=evaluations, validation=manifest['validation'])
