"""Small, hash-bound world framing for interactive scene presentation.

This reads existing CPU support rasters, never source models or a simulator.
Unavailable framing is explicit and does not prevent loading original assets.
"""
from __future__ import annotations

import json
from pathlib import Path
import zipfile
import zlib

import numpy as np

from campaign_editor.paths import local_path
from activebench.file_identity import matches
from .actor_placement import _floor, _hash

SCHEMA = 'campaign_editor_editing_frame_v1'
PADDING_M = .6
SCOPE = ('Viewer-only floor and work-area framing from a declared support raster; '
         'not an exact physical boundary, source reconstruction, or collision certificate.')


def _reference_actor(scene):
    if scene.get('overview_geometry') is not None:
        if not isinstance(scene['overview_geometry'], dict):
            raise ValueError('Scene overview geometry must be an explicit hash-bound mapping')
        return {}, 'scene.overview_geometry'
    choices = {}
    for profile in scene.get('difficulty_profiles', {}).values():
        for group in ('humans', 'distractors'):
            for actor in profile.get(group, []):
                binding = actor.get('editor_provenance', {}).get('geometry')
                if isinstance(binding, dict):
                    key = json.dumps(binding, sort_keys=True, separators=(',', ':'), allow_nan=False)
                    choices.setdefault(key, actor)
    if not choices:
        raise ValueError('No hash-bound measured floor framing is available for this scene')
    if len(choices) != 1:
        raise ValueError('Actor floor references differ; select explicit scene overview geometry for framing')
    return next(iter(choices.values())), 'unique_actor_geometry'


def _measured_frame(scene):
    actor, selection = _reference_actor(scene)
    binding = scene.get('overview_geometry') or actor['editor_provenance']['geometry']
    path, receipt_path = local_path(binding['geometry']), local_path(binding['geometry_receipt'])
    if receipt_path.stat().st_size > 1024 * 1024:
        raise ValueError('Editing-frame receipt exceeds the bounded 1 MiB metadata size')
    receipt = json.loads(receipt_path.read_text())
    if not isinstance(receipt, dict) or not isinstance(receipt.get('source_scene'), str) or not receipt['source_scene']:
        raise ValueError('Editing-frame receipt must identify its source scene')
    declared = receipt.get('geometry')
    if not isinstance(declared, dict) or not declared.get('path') or not declared.get('sha256'):
        raise ValueError('Editing-frame receipt must bind the selected support raster')
    origin, cell, heights, known, floor_source = _floor(scene, actor)
    with np.load(path, allow_pickle=False) as archive:
        original = np.asarray(archive['nav'])
    if (original.ndim != 2 or original.shape != heights.shape
            or original.dtype.kind not in 'buif'
            or not np.isfinite(original).all() or not np.isin(original, (0, 1)).all()):
        raise ValueError('Editing-frame navigation mask must be a finite matching boolean raster')
    nav = original.astype(bool)
    if not nav.any():
        raise ValueError('Editing-frame navigation mask is empty')
    supported = nav & known & np.isfinite(heights)
    if not supported.any():
        raise ValueError('Editing-frame raster has no finite measured supported navigation floor')
    indices = np.argwhere(nav)
    lower = origin + indices.min(0) * cell - cell / 2
    upper = origin + indices.max(0) * cell + cell / 2
    if not np.isfinite([lower, upper]).all() or np.any(upper <= lower):
        raise ValueError('Editing-frame bounds must have finite positive extent')
    # Both reads remain bound to the declared versions, including the second
    # archive read for nav. No source GLB/PLY data is read or hashed here.
    if _hash(path) != binding['geometry_sha256'] or not matches(receipt_path, binding['geometry_receipt_sha256']):
        raise ValueError('Editing-frame geometry or receipt changed while reading')
    source = {key: binding[key] for key in ('geometry', 'geometry_sha256',
              'geometry_receipt', 'geometry_receipt_sha256')}
    source.update(scene_id=scene['id'], source_scene=receipt['source_scene'],
                  selection=selection, source_scene_identity='resolved path bound by hashed receipt; source bytes not reread')
    source.update({key: floor_source[key] for key in ('source_scene_binding', 'geometry_binding') if key in floor_source})
    return dict(schema=SCHEMA, status='ready', floor_y=float(np.median(heights[supported])),
        bounds_xz=[(lower - PADDING_M).tolist(), (upper + PADDING_M).tolist()],
        nav_bounds_xz=[lower.tolist(), upper.tolist()], padding_m=PADDING_M,
        floor_source='median_measured_supported_navigation_floor',
        nav_cells=int(nav.sum()), measured_floor_cells=int(supported.sum()),
        source_geometry=source, scope=SCOPE)


def editing_frame(scene):
    """Return measured framing or an additive explicit unavailable state."""
    try:
        return _measured_frame(scene)
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError,
            EOFError, zipfile.BadZipFile, zlib.error, RuntimeError) as exc:
        return dict(schema=SCHEMA, status='unavailable', error=str(exc), scope=SCOPE)
