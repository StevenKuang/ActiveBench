"""Source-bound, actual-size actor envelopes for CPU swept-volume analysis.

Rigid actors use their complete native-axis static accessor bounds. Human
envelopes come from the original skin over the native gait clip. These enclose
model geometry; they are not material-volume or collision certificates. No
simulator, renderer, document save, or source-asset copy is performed here.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import json
import math
from pathlib import Path
import threading

import numpy as np

from .actor_assets import _object
from .actor_library import object_local_bounds
from .document import _runtime_actor, validate_project

SCHEMA = 'campaign_editor_volume_envelopes_v1'
_HASH_CACHE = OrderedDict()
_HASH_CACHE_LIMIT = 128
_HASH_LOCK = threading.RLock()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False).encode()).hexdigest()


def _file_state(path):
    stat = path.stat()
    return (str(path), stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns)


def file_identity(path):
    """Hash each unchanged source file once; detect changes during a read."""
    path = Path(path).expanduser().resolve(strict=True)
    state = _file_state(path)
    with _HASH_LOCK:
        if state in _HASH_CACHE:
            _HASH_CACHE.move_to_end(state)
            return copy.deepcopy(_HASH_CACHE[state])
        sha = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                sha.update(block)
        if _file_state(path) != state:
            raise ValueError('Model source changed while hashing: ' + str(path))
        result = dict(path=str(path), bytes=state[3], sha256=sha.hexdigest())
        _HASH_CACHE[state] = result
        while len(_HASH_CACHE) > _HASH_CACHE_LIMIT:
            _HASH_CACHE.popitem(last=False)
        return copy.deepcopy(result)


def _measure_human(actor, trusted_humans):
    # Kept lazy: rigid-only callers need neither the trusted motion path nor
    # the optional CPU skin evaluator.
    from .skin_envelope import measure_human_envelope
    return measure_human_envelope(actor, trusted_humans=trusted_humans)


def _rigid(scene, actor):
    model, matrix, axes, bindings, attributes, _ = _object(actor, scene['config']['habitat'])
    com = np.asarray(attributes.get('COM', []), dtype=float)
    if (com.shape != (3,) or not np.isfinite(com).all() or np.any(com)
            or attributes.get('compute_COM') is True or attributes.get('recenter') is True
            or attributes.get('compute_COM_from_shape') is True):
        raise ValueError('Swept volume requires an explicit zero-COM native object origin without recentering')
    before = file_identity(model)
    for binding in bindings.values():
        if file_identity(binding['path'])['sha256'] != binding['sha256']:
            raise ValueError('Rigid template metadata changed while resolving the envelope')
    lower, upper = object_local_bounds(model, attributes)
    size = upper - lower
    if not np.isfinite([lower, upper]).all() or np.any(size <= 0):
        raise ValueError('Rigid volume envelope requires finite positive XYZ extent')
    if file_identity(model) != before:
        raise ValueError('Rigid model changed while resolving its volume envelope')
    return dict(shape='box', local_min=lower.tolist(), local_max=upper.tolist(),
        envelope_volume_m3=float(np.prod(size)),
        source=dict(model=before, **bindings, effective_attributes_sha256=_digest(attributes),
            world_from_asset=matrix, authored_axes=axes, native_origin='explicit_zero_COM',
            scope='Merged active static POSITION accessor AABB in native object axes; rotate by native root yaw for world OBB; not material volume'))


def _human(actor, trusted_humans):
    measured = _measure_human(actor, trusted_humans)
    radius = float(measured['radius_m'])
    floor = float(measured['floor_offset_m'])
    height = float(measured['height_m'])
    if not all(math.isfinite(v) for v in (radius, floor, height)) or min(radius, height) <= 0:
        raise ValueError('Human model-derived envelope requires finite positive radius and height')
    return dict(shape='cylinder', radius_m=radius, height_m=height,
        floor_offset_m=floor, envelope_volume_m3=math.pi * radius * radius * height,
        declared_body=dict(radius_m=actor.get('body_radius', .3), height_m=actor.get('body_height', 1.8),
            root_height_m=actor.get('root_height', .9), uniform_scale=actor.get('uniform_scale', 1.)),
        source=copy.deepcopy(measured['source']))


def scene_envelopes(project, scene_id, *, trusted_humans=()):
    """Return all four levels, retaining every failed actor in its denominator.

    Each row contains ``kind/index/name/actor`` plus a box or cylinder contract,
    or an explicit ``error``. ``complete=False`` blocks an all-actor volume
    result; an unresolved actor is never silently removed or assigned zero.
    Rigid local bounds and human dimensions are already in physical metres.
    """
    project = validate_project(project)
    scene = next((s for s in project['scenes'] if s['id'] == scene_id), None)
    if scene is None:
        raise ValueError('Unknown scene for volume envelopes: ' + str(scene_id))
    levels, errors, counts = {}, [], {}
    for difficulty in ('d0', 'd1', 'd2', 'd3'):
        rows = []
        profile = scene['difficulty_profiles'][difficulty]
        for kind, group in (('object', 'distractors'), ('human', 'humans')):
            for index, actor in enumerate(profile[group]):
                row = dict(kind=kind, index=index, name=actor['name'],
                           actor=copy.deepcopy(_runtime_actor(actor)))
                try:
                    envelope = _rigid(scene, actor) if kind == 'object' else _human(actor, trusted_humans)
                    row.update(envelope)
                except Exception as exc:
                    # Each independent source loader may reject its own file
                    # format. Preserve that actor and block completeness; a
                    # failed loader never becomes a dropped/zero-volume actor.
                    row.update(shape=None, error=str(exc), error_type=type(exc).__name__)
                    errors.append(dict(difficulty=difficulty, kind=kind, index=index,
                                       name=actor['name'], error=str(exc), error_type=type(exc).__name__))
                rows.append(row)
        levels[difficulty] = rows
        counts[difficulty] = dict(all=len(rows), objects=len(profile['distractors']),
                                  humans=len(profile['humans']), errors=sum('error' in row for row in rows))
    return dict(schema=SCHEMA, scene_id=scene_id, complete=not errors, levels=levels,
        counts=counts, errors=errors, scene_source_sha256=_digest(scene),
        scope='Actual loaded-size model envelopes for continuous XYZ/yaw swept unions; not solid material volume, measured occlusion, or collision certification')
