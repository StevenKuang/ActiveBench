"""Real current-profile actors and small native gait clips for the editor.

Source models remain in place. Only server-catalog matched humanoid motion
pickles may be loaded; unsupported motion keeps an explicit rest-pose status.
No simulator, renderer, replay bundle, or generated sensor data is involved.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import fields
import json
from pathlib import Path
import pickle
import threading
import xml.etree.ElementTree as ET

import numpy as np

from campaign_editor.paths import expanded_values, local_path
from .actor_assets import actor_assets, _object

SCHEMA = 'campaign_editor_actor_instances_v1'
GAIT_SCHEMA = 'campaign_editor_human_gait_v1'
_CACHE_LIMIT = 24
_GAIT_CACHE = OrderedDict()
_CACHE_LOCK = threading.RLock()


def _resolved(value):
    # A portable ${ACTIVEBENCH_DATA}/... actor and the catalog's absolute preset name one file.
    return str(local_path(value).resolve())


def _trusted(spec, presets):
    selected = (_resolved(spec['asset']), _resolved(spec['motion']))
    for entry in presets:
        candidate = entry.get('spec', entry)
        if (isinstance(candidate, dict) and candidate.get('asset') and candidate.get('motion')
                and (_resolved(candidate['asset']), _resolved(candidate['motion'])) == selected):
            return
    raise ValueError('Native gait is unavailable: asset and motion are not a trusted server-catalog pair')


def _file_state(paths):
    return tuple((str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in paths)


def human_gait(actor, trusted_humans):
    """Return native frame data, independently of route/name/live gait phase."""
    from activebench.humans import HumanSpec, validate_grounding_assets, validate_grounding_motion
    from activebench.web_humans import _rotation

    _trusted(actor, trusted_humans)
    native = {field.name: copy.deepcopy(actor[field.name]) for field in fields(HumanSpec) if field.name in actor}
    # Read the files the runtime would read: EpisodeSpec.from_dict expands the same ${VAR} paths
    # (asset, motion and the grounding receipt's asset_hashes keys).
    native = expanded_values(native)
    native['trajectory'] = dict(type='recorded_crowd')
    spec = HumanSpec.from_dict(native)
    paths = spec.asset_files()
    if not all(p.is_file() for p in paths):
        raise FileNotFoundError('Native gait requires the complete original humanoid asset quartet')
    if Path(spec.motion).stat().st_size > 16 * 1024 * 1024:
        raise ValueError('Native gait motion exceeds the bounded 16 MiB clip size')
    state = _file_state(paths)
    key = (state, float(spec.root_height), float(spec.uniform_scale),
           json.dumps(spec.grounding, sort_keys=True, separators=(',', ':')))
    with _CACHE_LOCK:
        if key in _GAIT_CACHE:
            _GAIT_CACHE.move_to_end(key)
            return copy.deepcopy(_GAIT_CACHE[key])
        # Bind opted-in receipts before entering the same trusted local pickle
        # path used by AnimatedHuman. Custom client-authored paths never reach it.
        validate_grounding_assets(spec)
        with Path(spec.motion).open('rb') as stream:
            motion = pickle.load(stream)['walk_motion']
        offsets_y = validate_grounding_motion(spec, motion)
        rotations = np.asarray(motion['joints_array'], dtype=float)
        offsets = np.asarray(motion['transform_array'], dtype=float)
        displacement = np.asarray(motion['displacement'], dtype=float) * spec.uniform_scale
        skeleton = ET.parse(spec.asset).getroot()
        joints = skeleton.findall('joint')
        if (rotations.ndim != 3 or not 1 <= len(rotations) <= 4096
                or not 1 <= len(joints) <= 512 or rotations.shape[1:] != (len(joints), 4)
                or offsets.shape != (len(rotations), 4, 4) or displacement.shape != (len(rotations),)
                or rotations.size + offsets.size + displacement.size > 262144
                or not all(np.isfinite(value).all() for value in (rotations, offsets, displacement))
                or np.any(np.diff(displacement) < 0) or displacement[0] < 0 or displacement[-1] <= 0):
            raise ValueError('Native gait has unsupported shapes, nonfinite states, or displacement')
        positions, child_names = [], []
        for joint in joints:
            origin = joint.find('origin')
            if (joint.get('type') != 'spherical' or origin is None
                    or any(float(v) != 0 for v in origin.get('rpy', '0 0 0').split())):
                raise ValueError('Native gait requires the supported spherical zero-RPY skeleton')
            position = np.asarray([float(v) for v in origin.get('xyz', '').split()])
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError('Native gait bone positions must be finite XYZ')
            positions.append(position.tolist())
            child_names.append(joint.find('child').get('link'))
        roots = {link.get('name') for link in skeleton.findall('link')} - set(child_names)
        if len(roots) != 1 or len(set(child_names)) != len(child_names):
            raise ValueError('Native gait requires one root and unique child bone names')
        # Exact floor=(0,0,0), yaw=0 transform from web_humans / AnimatedHuman.
        axes = _rotation('z', -np.pi / 2) @ _rotation('y', -np.pi / 2)
        base = _rotation('y', -np.pi / 2) @ _rotation('x', -np.pi / 2)
        base[1, 3] = spec.root_height
        offsets = _rotation('y', np.pi) @ offsets
        offsets[:, 2, 3] = 0
        offsets[:, :3, 3] *= spec.uniform_scale
        transforms = base @ np.linalg.inv(axes) @ offsets
        if offsets_y is not None:
            transforms[:, 1, 3] += offsets_y * spec.uniform_scale
        transforms[:, :3, :3] *= spec.uniform_scale
        result = dict(schema=GAIT_SCHEMA, displacement=displacement.tolist(),
            roots=transforms.reshape(-1, 16).tolist(), joints=rotations.tolist(),
            bone_names=child_names, bone_positions=positions, root_bone=roots.pop())
        if _file_state(paths) != state:
            raise ValueError('Native gait assets changed while reading; retry loading the current actors')
        _GAIT_CACHE[key] = result
        while len(_GAIT_CACHE) > _CACHE_LIMIT:
            _GAIT_CACHE.popitem(last=False)
        return copy.deepcopy(result)


def actor_instances(project, scene_id, difficulty, trusted_humans=()):
    """Resolve actual selected project actors; preserve explicit per-actor failures."""
    if difficulty not in ('d0', 'd1', 'd2', 'd3'):
        raise ValueError('Unknown actor difficulty')
    scene = next((s for s in project['scenes'] if s['id'] == scene_id), None)
    if scene is None:
        raise ValueError('Unknown actor scene')
    rows = []
    profile = scene['difficulty_profiles'][difficulty]
    for kind, group in (('object', 'distractors'), ('human', 'humans')):
        for index, actor in enumerate(profile[group]):
            row = dict(kind=kind, index=index)
            try:
                if kind == 'object':
                    # Habitat can recenter implicit/nonzero COM templates. The
                    # viewer only declares exact native-root alignment when the
                    # current template explicitly opts into its zero COM frame.
                    attributes = _object(actor, scene['config']['habitat'])[4]
                    com = np.asarray(attributes.get('COM', []), dtype=float)
                    if (com.shape != (3,) or not np.isfinite(com).all() or np.any(com)
                            or attributes.get('compute_COM') is True or attributes.get('recenter') is True):
                        raise ValueError('Actual model origin requires an explicit zero COM template without recentering')
                row['appearance'] = actor_assets(project, scene_id, kind, actor)
            except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
                row['error'] = str(exc)
                rows.append(row)
                continue
            if kind == 'human':
                try:
                    row['gait'] = human_gait(actor, trusted_humans)
                except (ValueError, OSError, KeyError, TypeError, IndexError, ET.ParseError, pickle.UnpicklingError,
                        EOFError, AttributeError) as exc:
                    row['gait_error'] = str(exc)
            rows.append(row)
    return dict(schema=SCHEMA, scene_id=scene_id, difficulty=difficulty, actors=rows)
