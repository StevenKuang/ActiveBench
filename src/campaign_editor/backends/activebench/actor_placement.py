"""CPU-only upward floor correction for an existing rigid root trajectory.

Bounds and floor rasters are conservative proxies. This does not certify static
collision clearance, support contact, or a new model's physical stability.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from activebench.distractors import CircleOrbit, WaypointPatrol, make_trajectory
from activebench.file_identity import matches
from campaign_editor.paths import local_path
from .actor_assets import _object
from .actor_library import object_local_bounds

SCHEMA = 'campaign_editor_actor_placement_v1'
MAX_CELLS = 2_000_000


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def _packaged_round_copy(declared, path, scene_id):
    """True when ``path`` is this scene's packaged copy of the experiment-round file ``declared`` names.

    The default campaign packages the round file ``<round>/<rest>`` of the authoring checkout's rounds directory as
    ``scenes/<scene_id>/actors/<round>/<rest>`` (docs/BENCHMARK.md, "Scenes"):
    rasters byte for byte, receipts with their machine paths in the path-root notation
    (``${ACTIVEBENCH_ROOT}``-relative); a receipt keeps the round path it was written with, so the
    round is matched by path parts here. The caller has already checked that
    the selected raster's SHA256 equals the receipt's.
    """
    source = Path(declared).parts
    tail = next((source[i + 2:] for i in range(len(source) - 1) if source[i:i + 2] == ('experiments', 'rounds')), None)
    marker = ('scenes', scene_id, 'actors')
    return bool(tail) and len(tail) >= 2 and any(
        target[j:j + 3] == marker and target[j + 3:] == tail
        for target in {path.absolute().parts, path.resolve().parts} for j in range(len(target) - 2))


def _floor(scene, actor):
    binding = scene.get('overview_geometry') or actor.get('editor_provenance', {}).get('geometry')
    if not isinstance(binding, dict):
        raise ValueError('Known hash-bound floor geometry is unavailable; no implicit ground plane is used')
    path, receipt_path = local_path(binding['geometry']), local_path(binding['geometry_receipt'])
    # The receipt may be the published version of the bound one with cleaned metadata (activebench.file_identity).
    if _hash(path) != binding['geometry_sha256'] or not matches(receipt_path, binding['geometry_receipt_sha256']):
        raise ValueError('Floor geometry or receipt hash mismatch')
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('scene_id') != scene['id']:
        raise ValueError('Floor receipt belongs to a different scene')
    relocation = {}
    if receipt.get('source_scene'):
        current = local_path(scene['config']['habitat']['scene_path']).resolve()
        # A receipt may name its source scene by a path root (${HABITAT_SIM_ROOT}/...): expanded like the
        # project's own paths (expand_text); an absolute path keeps its meaning.
        source_scene = local_path(receipt['source_scene'])
        if source_scene.resolve() != current:
            # The runtime's declared simulator-root relocation (relocated_root_v1), as for proxies.
            from activebench.runtime import relocated_asset_path
            if relocated_asset_path(str(source_scene)).resolve() != current:
                raise ValueError('Floor receipt source scene differs from current scene asset')
            relocation['source_scene_binding'] = 'relocated_root_v1'
    declared = receipt.get('geometry', {})
    if declared:
        if declared.get('sha256') != binding['geometry_sha256']:
            raise ValueError('Floor receipt does not bind the selected support raster')
        declared_path = local_path(declared.get('path', ''))   # expanded as source_scene above
        if declared_path.resolve() != path.resolve():
            if not _packaged_round_copy(str(declared_path), path, scene['id']):
                raise ValueError('Floor receipt does not bind the selected support raster')
            relocation['geometry_binding'] = 'packaged_round_copy_v1'
    try:
        with zipfile.ZipFile(path) as archive:
            if sum(info.file_size for info in archive.infolist()) > 128 * 1024 * 1024:
                raise ValueError('Floor raster exceeds the bounded CPU placement size')
    except zipfile.BadZipFile as exc:
        raise ValueError('Floor support is not a valid NPZ raster') from exc
    with np.load(path, allow_pickle=False) as archive:
        origin = np.asarray(archive['origin'], dtype=float)
        cell = float(archive['cell'])
        heights = np.asarray(archive['support_y'], dtype=float)
        known = np.asarray(archive['floor_supported'], dtype=bool)
    if (origin.shape != (2,) or not np.isfinite(origin).all() or not np.isfinite(cell) or cell <= 0
            or heights.ndim != 2 or not all(heights.shape) or heights.size > MAX_CELLS
            or known.shape != heights.shape):
        raise ValueError('Invalid bounded support floor raster')
    source = dict(binding, support_scope=receipt.get('support_scope', 'Declared support raster; not exact physical geometry'),
                  **relocation)
    return origin, cell, heights, known, source


def _segments(actor, seed, cell):
    trajectory = make_trajectory(actor['trajectory'], seed=seed)
    if isinstance(trajectory, WaypointPatrol):
        points = trajectory.waypoints
        if trajectory.mode == 'loop':
            points = np.vstack([points, points[0]])
        extra = 0.
        scope = 'All native deterministic polyline segments, including loop closing segment'
    elif isinstance(trajectory, CircleOrbit):
        radius = abs(float(trajectory.radius))
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('Circle placement requires a finite positive radius')
        if trajectory.angular_speed == 0:
            position, _ = trajectory.pose_at(0.)
            return np.vstack([position, position]), 0., 'Native zero-speed circle remains at its exact phase-resolved root'
        # The sagitta-expanded chord capsules cover the complete exact circle.
        count = max(16, int(math.ceil(math.pi / math.acos(max(-1., 1 - min(cell / 32 / radius, 1.))))))
        if count > 20000:
            raise ValueError('Circle placement exceeds bounded segment count')
        angles = np.linspace(0., 2 * math.pi, count + 1)
        points = np.tile(trajectory.center, (count + 1, 1))
        points[:, 0] += radius * np.cos(angles)
        points[:, 2] += radius * np.sin(angles)
        extra = radius * (1 - math.cos(math.pi / count))
        scope = 'Complete native circle enclosed by chord capsules with explicit sagitta allowance'
    else:
        raise ValueError('Unsupported native object trajectory for floor placement')
    if len(points) > 20001 or not np.isfinite(points).all():
        raise ValueError('Object path exceeds finite bounded CPU placement contract')
    return points, extra, scope


def _lift(points, radius, minimum_y, origin, cell, heights, known):
    """Maximum floor-root gap over conservative complete swept cell coverage."""
    coverage = radius + cell / math.sqrt(2)
    maximum_gap, visited = -math.inf, 0
    for a3, b3 in zip(points[:-1], points[1:]):
        a, b = a3[[0, 2]], b3[[0, 2]]
        lo = np.ceil((np.minimum(a, b) - coverage - origin) / cell).astype(int)
        hi = np.floor((np.maximum(a, b) + coverage - origin) / cell).astype(int)
        if np.any(lo < 0) or np.any(hi >= heights.shape):
            raise ValueError('Object swept footprint extends beyond known floor raster')
        count = int(np.prod(hi - lo + 1))
        visited += count
        if visited > MAX_CELLS:
            raise ValueError('Object swept floor query exceeds bounded CPU cell count')
        indices = np.stack(np.meshgrid(np.arange(lo[0], hi[0] + 1),
            np.arange(lo[1], hi[1] + 1), indexing='ij'), -1).reshape(-1, 2)
        world = origin + indices * cell
        delta, relative = b - a, world - a
        squared = float(delta @ delta)
        if squared <= 1e-20:
            include = np.linalg.norm(relative, axis=1) <= coverage + 1e-12
            lower_t, upper_t = np.zeros(len(indices)), np.ones(len(indices))
        else:
            center_t = (relative @ delta) / squared
            residual = np.sum(relative * relative, axis=1) - center_t * center_t * squared
            width2 = (coverage * coverage - residual) / squared
            width = np.sqrt(np.maximum(width2, 0.))
            lower_t, upper_t = np.maximum(0., center_t - width), np.minimum(1., center_t + width)
            include = (width2 >= -1e-12) & (lower_t <= upper_t + 1e-12)
        selected = indices[include]
        if not len(selected):
            raise ValueError('No known floor cells cover an object path segment')
        key = tuple(selected.T)
        if not np.all(known[key]) or not np.isfinite(heights[key]).all():
            raise ValueError('Unknown floor under the complete object swept footprint')
        y0 = a3[1] + lower_t[include] * (b3[1] - a3[1])
        y1 = a3[1] + upper_t[include] * (b3[1] - a3[1])
        maximum_gap = max(maximum_gap, float(np.max(heights[key] - np.minimum(y0, y1) - minimum_y)))
    if not math.isfinite(maximum_gap):
        raise ValueError('No finite floor placement bound was established')
    return max(0., maximum_gap), visited


def actor_placement(project, scene_id, difficulty, kind, actor_index, spec):
    if kind not in ('object', 'human') or difficulty not in ('d1', 'd2', 'd3'):
        raise ValueError('Placement requires an object/human in a dynamic difficulty')
    if type(actor_index) is not int or actor_index < 0:
        raise ValueError('Actor index must be a nonnegative integer')
    scene = next((s for s in project['scenes'] if s['id'] == scene_id), None)
    if scene is None:
        raise ValueError('Unknown scene')
    actors = scene['difficulty_profiles'][difficulty]['humans' if kind == 'human' else 'distractors']
    if actor_index >= len(actors):
        raise ValueError('Unknown actor index')
    old = actors[actor_index]
    binding = dict(scene_id=scene_id, difficulty=difficulty, kind=kind, actor_index=actor_index,
        project_sha256=_digest(project), old_actor_sha256=_digest(old), new_spec_sha256=_digest(spec))
    if kind == 'human':
        return dict(schema=SCHEMA, success=True, lift_m=0., request_binding=binding,
            reason='native_grounding', scope='Human placement uses its new asset native gait grounding; no rigid floor certificate')
    model, _, _, asset_binding, attributes, _ = _object(spec, scene['config']['habitat'])
    com = np.asarray(attributes.get('COM', [0, 0, 0]), dtype=float)
    if (com.shape != (3,) or not np.isfinite(com).all() or np.any(com)
            or 'COM' not in attributes
            or attributes.get('compute_COM') is True or attributes.get('recenter') is True):
        raise ValueError('Object COM/recentering requires explicit zero COM; native origin is otherwise unqualified')
    lower, upper = object_local_bounds(model, attributes)
    radius = float(np.linalg.norm(np.maximum(np.abs(lower[[0, 2]]), np.abs(upper[[0, 2]]))))
    origin, cell, heights, known, floor_source = _floor(scene, old)
    seed = int(project.get('trajectory_seed', project.get('seed', 0))) + actor_index
    points, sagitta, path_scope = _segments(old, seed, cell)
    lift, cells = _lift(points, radius + sagitta, float(lower[1]), origin, cell, heights, known)
    return dict(schema=SCHEMA, success=True, lift_m=lift, minimum_local_y_m=float(lower[1]),
        local_bounds_xyz=[lower.tolist(), upper.tolist()], floor_source=floor_source,
        swept_horizontal_radius_m=radius, circle_sagitta_allowance_m=sagitta,
        queried_cell_count=cells, path_scope=path_scope, request_binding=binding,
        asset_source=dict(model=str(model), template=spec['object_template'], binding=asset_binding),
        scope='Minimum nonnegative lift for conservative transformed accessor-AABB and yaw-safe swept footprint over declared raster cells; not exact mesh contact, collision clearance, or physical support certification',
        trajectory_mutated=False)
