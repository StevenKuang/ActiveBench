"""Explicit, read-only migration of one authored scene into calibrated metres.

Geometry is supplied by a verified wrapper around unchanged source GLB bytes.
This function returns a new project and receipt; it never saves a document,
copies an asset, starts a simulator, or certifies clearance/evaluation targets.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re

from campaign_editor.paths import local_path
from .calibration_assets import inspect_calibrated_stage
from .document import validate_project

SCHEMA = 'campaign_editor_scene_metric_calibration_v1'
_DERIVED = frozenset({'measurement', 'labels', 'counts', 'shortfalls', 'reference_times',
    'valid_depth_fractions', 'rejected', 'certified_clean', 'frac', 'frac_persistent'})
_FROZEN = frozenset({'geometry', 'geometry_receipt', 'proxy_path', 'surface_path',
    'surface_file', 'navmesh_path', 'navmesh', 'prepared_references', 'reference_path',
    'references_path', 'assets_path', 'asset_dir'})


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False).encode()).hexdigest()


def _nonempty(value):
    return value is not None and value != '' and value != [] and value != {}


def _reject_frozen(value, path):
    if isinstance(value, list):
        for index, item in enumerate(value):
            _reject_frozen(item, path + '[' + str(index) + ']')
        return
    if not isinstance(value, dict):
        return
    for key, item in value.items():
        if key in _FROZEN and _nonempty(item):
            raise ValueError('Metric calibration cannot reuse frozen geometry/reference resource: ' + path + '.' + key)
        if key not in _DERIVED:
            _reject_frozen(item, path + '.' + key)


def calibrate_scene(project, scene_id, meters_per_source_unit, stage_path,
                    source_sha256, provenance=None):
    """Return ``(project_copy, receipt)`` for one explicit source-frame conversion.

    Root/world coordinates scale about the origin. SI model dimensions, model
    scales, speeds, angular rates, seconds and camera intrinsics stay unchanged.
    Unsupported recordings and frozen scene geometry fail before any output is
    exposed. A matching already-bound calibration returns an unchanged copy.
    """
    factor = meters_per_source_unit
    if (isinstance(factor, bool) or not isinstance(factor, (int, float))
            or not math.isfinite(factor) or factor <= 0):
        raise ValueError('Metric calibration factor must be finite and positive')
    factor = float(factor)
    if not isinstance(source_sha256, str) or not re.fullmatch('[0-9a-f]{64}', source_sha256):
        raise ValueError('Metric calibration requires an explicit source SHA256')
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError('Metric calibration provenance must be an object')
    # The same portable finite-value contract applies to optional provenance.
    provenance = json.loads(json.dumps(provenance or {}, allow_nan=False))
    result = validate_project(project)
    scene = next((s for s in result['scenes'] if s['id'] == scene_id), None)
    if scene is None:
        raise ValueError('Unknown scene for metric calibration: ' + str(scene_id))
    binding = inspect_calibrated_stage(stage_path, source_sha256)
    if binding['meters_per_source_unit'] != factor:
        raise ValueError('Metric wrapper scale differs from the requested calibration')
    previous = scene.get('metric_calibration')
    habitat = scene['config']['habitat']
    selected_path = str(local_path(habitat['scene_path']).resolve())
    if previous is not None:
        if (not isinstance(previous, dict) or previous.get('schema') != SCHEMA
                or previous.get('binding') != binding or previous.get('scene_id') != scene_id
                or selected_path != binding['stage_path']):
            raise ValueError('Conflicting prior metric calibration; preserve the existing document')
        return result, dict(copy.deepcopy(previous), applied=False)
    if selected_path != binding['source_path']:
        raise ValueError('Selected scene is not the original GLB bound to this metric stage')
    if _nonempty(scene.get('overview_geometry')):
        raise ValueError('Metric calibration cannot reuse frozen overview_geometry')
    episode = scene['config'].get('episode', {})
    if episode.get('collision') == 'swept3d_v1' or _nonempty(episode.get('collision_config')):
        raise ValueError('Metric calibration cannot reuse a frozen collision proxy; prepare it in the calibrated frame')
    if _nonempty(scene['config'].get('eval')):
        raise ValueError('Legacy embedded eval resources need an explicit calibrated-frame migration')
    _reject_frozen(scene, 'scene')
    for key in ('nav_asset', 'semantic_asset', 'navmesh_path'):
        if _nonempty(habitat.get(key)):
            raise ValueError('Metric calibration cannot reuse an unscaled habitat ' + key)
    before_sha = _digest(scene)
    changed, invalidated = [], []

    def xyz(value, path):
        if (not isinstance(value, (list, tuple)) or len(value) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) for v in value)):
            raise ValueError('Unsupported metric world coordinate at ' + path)
        scaled = [float(v) * factor for v in value]
        if not all(math.isfinite(v) for v in scaled):
            raise ValueError('Metric coordinate overflow at ' + path)
        changed.append(path)
        return scaled

    def pose(owner, key, path):
        if key in owner and owner[key] is not None:
            value = owner[key]
            if not isinstance(value, (list, tuple)) or len(value) != 5:
                raise ValueError('Unsupported metric pose at ' + path)
            owner[key] = xyz(value[:3], path + '.xyz') + list(value[3:])

    def invalidate(owner, key, path):
        if key in owner:
            invalidated.append(dict(path=path, previous_sha256=_digest(owner[key]),
                reason='Geometry and traversal timing changed; regenerate in the calibrated frame'))
            owner.pop(key)

    def actor_paths(actors, path):
        for index, actor in enumerate(actors):
            prefix = path + '[' + str(index) + ']'
            trajectory = actor.get('trajectory', {})
            kind = trajectory.get('type')
            if kind == 'waypoint_patrol':
                trajectory['waypoints'] = [xyz(p, prefix + '.trajectory.waypoints[' + str(i) + ']')
                    for i, p in enumerate(trajectory['waypoints'])]
            elif kind == 'circle':
                trajectory['center'] = xyz(trajectory['center'], prefix + '.trajectory.center')
                trajectory['radius'] *= factor
                changed.append(prefix + '.trajectory.radius')
            elif kind == 'random_walk':
                for key in ('bounds_min', 'bounds_max'):
                    trajectory[key] = xyz(trajectory[key], prefix + '.trajectory.' + key)
            else:
                raise ValueError('Unsupported external or noneditable trajectory for metric calibration: ' + prefix)
            # Native model/gait grounding belongs to the unchanged asset. Scene
            # placement/route proofs have their original project snapshot and
            # must be regenerated rather than presented as a new certificate.
            invalidate(actor, 'editor_provenance', prefix + '.editor_provenance')

    pose(scene, 'start_pose', 'scene.start_pose')
    pose(scene['config'], 'start_pose', 'scene.config.start_pose')
    for difficulty, profile in scene['difficulty_profiles'].items():
        for group in ('humans', 'distractors'):
            actor_paths(profile[group], 'scene.difficulty_profiles.' + difficulty + '.' + group)
    for group in ('humans', 'distractors'):
        if group in scene['config']:
            actor_paths(scene['config'][group], 'scene.config.' + group)
    evaluation = scene['evaluation']
    uniform, regional = evaluation['uniform'], evaluation['regional']
    uniform['points'] = [xyz(p, 'scene.evaluation.uniform.points[' + str(i) + ']')
                         for i, p in enumerate(uniform['points'])]
    for index, view in enumerate(regional['views']):
        view['position'] = xyz(view['position'], 'scene.evaluation.regional.views[' + str(index) + '].position')
    # Some imported catalogs retain in-memory surface coordinates alongside the
    # standard SI sampling recipe. Explicit XYZ arrays are portable; external
    # frozen surface files are rejected above instead of silently reused.
    for group, catalog in (('uniform', uniform), ('regional', regional)):
        for key in ('surface_points', 'world_points', 'surface_bounds'):
            if key in catalog:
                catalog[key] = [xyz(p, 'scene.evaluation.' + group + '.' + key + '[' + str(i) + ']')
                                for i, p in enumerate(catalog[key])]
        for key in ('bounds_min', 'bounds_max', 'center'):
            if key in catalog:
                catalog[key] = xyz(catalog[key], 'scene.evaluation.' + group + '.' + key)
        for key in sorted(_DERIVED):
            invalidate(catalog, key, 'scene.evaluation.' + group + '.' + key)
    for key in ('statistics', 'difficulty_statistics', 'startup_validation', 'validation'):
        invalidate(scene, key, 'scene.' + key)
    invalidate(scene['config'], 'editor', 'scene.config.editor')
    habitat['scene_path'] = binding['stage_path']
    if 'editor_catalog' in scene['config']:
        scene['config']['editor_catalog']['start_status'] = 'pending_validation_after_metric_calibration'
    if 'difficulty_initialization' in scene:
        scene['difficulty_initialization']['ordering_status'] = 'unmeasured; metric calibration changed geometry and traversal timing'
    receipt = dict(schema=SCHEMA, scene_id=scene_id, binding=binding,
        input_scene_sha256=before_sha, provenance=provenance,
        coordinates='World XYZ scaled about the origin into Habitat Y-up metres; orientations unchanged',
        preserved='SI embodiment limits, model sizes/scales, gait grounding, speeds, seconds and camera intrinsics',
        transformed_coordinates=changed, invalidated=invalidated,
        status='pending_native_start_path_and_evaluation_validation',
        reference_status='pending_regeneration_in_calibrated_frame',
        navigation_status=('calibrated_navmesh_bound; actor path validation remains pending'
            if binding.get('navmesh_path') else
            'original_navmesh_not_reused; calibrated navigation must be built and validated'))
    scene['metric_calibration'] = copy.deepcopy(receipt)
    return validate_project(result), dict(receipt, applied=True)
