"""Persist derived regional exposure labels separately from authored cameras.

A receipt binds measured results to exact editor inputs. Its hash detects source
changes; it is not a geometric certificate or a signature. Reference preparation
always measures exposure and swept clearance again with the simulator.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re

REGIONAL_PROTOCOL = 'severe-clean-editor-v1'
SOURCE_SCHEMA = 'activebench_editor_regional_source_v1'
MEASUREMENT_SCHEMA = 'activebench_editor_regional_measurement_v1'
PROFILES = ('d1', 'd2', 'd3')
CLASSES = ('severe', 'clean', 'mixed')


def regional_source(project, scene, views=None):
    """Return the portable source contract mirrored by the browser.

    All original configuration bindings, calibration, start and embodiment
    settings are included conservatively. Presentation, method selection and
    the independent uniform catalog do not change these exposure measurements.
    Asset *bindings* are recorded here; immutable exports hash asset contents.
    """
    regional = scene['evaluation']['regional']
    return copy.deepcopy(dict(schema=SOURCE_SCHEMA, seed=project['seed'],
        trajectory_seed=project['trajectory_seed'], budget_seconds=project['budget_seconds'],
        scene={key: scene[key] for key in
               ('id', 'config', 'start_pose', 'constraints', 'difficulty_profiles')} |
              {'regional_options': {key: value for key, value in regional.items()
                                    if key not in ('views', 'measurement')}},
        views=regional['views'] if views is None else views))


def _portable_numbers(value):
    # JavaScript serializes 1.0 as 1 and -0 as 0. Preserve fingerprints through
    # a browser load/save round trip without quantizing nonintegral values.
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('measurement source must contain finite values')
        return int(value) if value.is_integer() else value
    if isinstance(value, dict):
        return {key: _portable_numbers(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable_numbers(item) for item in value]
    return value


def source_fingerprint(source):
    canonical = json.dumps(_portable_numbers(source), sort_keys=True,
        separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def attach_measurement(result, project, scene):
    """Attach a small derived receipt without persisting reference RGB/depth."""
    source = regional_source(project, scene, result['views'])
    receipt = dict(schema=MEASUREMENT_SCHEMA, protocol=REGIONAL_PROTOCOL,
        source=source, source_fingerprint=source_fingerprint(source),
        labels=copy.deepcopy(result['labels']),
        counts=copy.deepcopy(result['counts']) or
            {difficulty: dict.fromkeys(CLASSES, 0) for difficulty in PROFILES},
        shortfalls=list(result['shortfalls']),
        reference_times=list(result.get('reference_times', [])))
    for field in ('candidate_seed', 'candidates_total', 'topup'):
        if field in result:
            receipt[field] = copy.deepcopy(result[field])
    validate_measurement(receipt)
    return dict(result, measurement=receipt)


def measurement_current(project, scene):
    """Whether a valid saved receipt still describes the current edited scene."""
    receipt = scene['evaluation']['regional'].get('measurement')
    if receipt is None:
        return False
    try:
        validate_measurement(receipt)
        return receipt['source_fingerprint'] == source_fingerprint(regional_source(project, scene))
    except (KeyError, TypeError, ValueError):
        return False


def _finite(value, name, *, minimum=0, maximum=math.inf):
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or not minimum <= value <= maximum):
        raise ValueError('regional measurement ' + name + ' must be finite and in range')
    return value


def validate_measurement(receipt):
    """Validate a derived receipt's structure and consistency, not its truth.

    Stale receipts remain valid evidence and survive Save As; currentness is a
    separate exact-input comparison. Authored camera objects never carry labels.
    """
    required = {'schema', 'protocol', 'source', 'source_fingerprint', 'labels',
                'counts', 'shortfalls', 'reference_times'}
    optional = {'candidate_seed', 'candidates_total', 'topup'}
    if (not isinstance(receipt, dict) or not required <= set(receipt) or
            set(receipt) - required - optional or receipt['schema'] != MEASUREMENT_SCHEMA or
            receipt['protocol'] != REGIONAL_PROTOCOL):
        raise ValueError('unsupported regional measurement receipt')
    source = receipt['source']
    if (not isinstance(source, dict) or set(source) !=
            {'schema', 'seed', 'trajectory_seed', 'budget_seconds', 'scene', 'views'} or
            source['schema'] != SOURCE_SCHEMA or not isinstance(source['scene'], dict) or
            set(source['scene']) != {'id', 'config', 'start_pose', 'constraints',
                                    'difficulty_profiles', 'regional_options'}):
        raise ValueError('invalid regional measurement source contract')
    scene = source['scene']
    if (not isinstance(scene['id'], str) or not scene['id'] or
            not isinstance(scene['config'], dict) or not isinstance(scene['config'].get('habitat'), dict) or
            not isinstance(scene['config']['habitat'].get('scene_path'), str) or
            not scene['config']['habitat']['scene_path'] or
            not isinstance(scene['constraints'], dict) or not isinstance(scene['regional_options'], dict) or
            not isinstance(scene['difficulty_profiles'], dict) or
            set(scene['difficulty_profiles']) != {'d0', 'd1', 'd2', 'd3'} or
            not isinstance(scene['start_pose'], list) or len(scene['start_pose']) != 5):
        raise ValueError('invalid regional measurement source scene')
    for value in scene['start_pose']:
        _finite(value, 'source start pose', minimum=-math.inf)
    for profile in scene['difficulty_profiles'].values():
        if (not isinstance(profile, dict) or set(profile) != {'humans', 'distractors'} or
                any(not isinstance(profile[group], list) for group in ('humans', 'distractors'))):
            raise ValueError('invalid regional measurement source profile')
    fingerprint = receipt['source_fingerprint']
    if (not isinstance(fingerprint, str) or not re.fullmatch('[0-9a-f]{64}', fingerprint) or
            fingerprint != source_fingerprint(source)):
        raise ValueError('regional measurement source fingerprint does not match')
    for field in ('seed', 'trajectory_seed'):
        if type(source[field]) is not int or not 0 <= source[field] < 2**32:
            raise ValueError('invalid regional measurement source seed')
    if _finite(source['budget_seconds'], 'budget') == 0:
        raise ValueError('regional measurement budget must be positive')
    threshold = _finite(source['scene']['regional_options'].get('severe_threshold'),
                        'severe threshold', maximum=1)
    if threshold == 0:
        raise ValueError('regional measurement severe threshold must be positive')
    views, labels, counts = source['views'], receipt['labels'], receipt['counts']
    if (not isinstance(views, list) or len(views) > 10000 or
            not isinstance(labels, list) or len(labels) != len(views)):
        raise ValueError('regional measurement labels must match source cameras')
    for view in views:
        if (not isinstance(view, dict) or not {'position', 'yaw', 'pitch'} <= set(view) or
                set(view) - {'position', 'yaw', 'pitch', 'stratum'} or
                not isinstance(view['position'], list) or len(view['position']) != 3):
            raise ValueError('invalid regional measurement source camera')
        for value in view['position'] + [view['yaw'], view['pitch']]:
            _finite(value, 'camera', minimum=-math.inf)
    if not isinstance(counts, dict) or set(counts) != set(PROFILES):
        raise ValueError('regional measurement requires every dynamic profile')
    actual = {difficulty: dict.fromkeys(CLASSES, 0) for difficulty in PROFILES}
    for by_difficulty in labels:
        if not isinstance(by_difficulty, dict) or set(by_difficulty) != set(PROFILES):
            raise ValueError('regional measurement labels require every dynamic profile')
        for difficulty, item in by_difficulty.items():
            if not isinstance(item, dict) or set(item) != {'frac', 'frac_persistent', 'certified_clean', 'class'}:
                raise ValueError('invalid regional measurement label')
            fraction = _finite(item['frac'], 'exposure fraction', maximum=1)
            _finite(item['frac_persistent'], 'persistent fraction', maximum=fraction)
            if type(item['certified_clean']) is not bool:
                raise ValueError('regional measurement clearance must be boolean')
            expected = ('severe' if fraction >= threshold else 'clean'
                        if item['certified_clean'] and fraction == 0 else 'mixed')
            if item['class'] != expected:
                raise ValueError('regional measurement class disagrees with measured exposure/clearance')
            actual[difficulty][item['class']] += 1
    for difficulty in PROFILES:
        if (not isinstance(counts[difficulty], dict) or set(counts[difficulty]) != set(CLASSES) or
                any(type(value) is not int or value < 0 for value in counts[difficulty].values()) or
                counts[difficulty] != actual[difficulty]):
            raise ValueError('regional measurement counts disagree with labels')
    if not isinstance(receipt['shortfalls'], list) or any(not isinstance(item, str) for item in receipt['shortfalls']):
        raise ValueError('regional measurement shortfalls must be strings')
    times = receipt['reference_times']
    if not isinstance(times, list) or (labels and not times):
        raise ValueError('regional measurement reference times must be a list')
    previous = -math.inf
    for time in times:
        # np.arange uses the existing inclusive endpoint; allow only its
        # floating-point endpoint noise, without changing the sampling recipe.
        _finite(time, 'reference time', maximum=source['budget_seconds'] + 1e-8)
        if time <= previous:
            raise ValueError('regional measurement reference times must increase')
        previous = time
    for field in ('candidate_seed', 'candidates_total'):
        if field in receipt and (type(receipt[field]) is not int or receipt[field] < 0):
            raise ValueError('regional measurement candidate metadata must be nonnegative integers')
    if 'topup' in receipt:
        topup = receipt['topup']
        if (not isinstance(topup, dict) or not isinstance(topup.get('rule'), str) or
                any(type(topup.get(key)) is not int or topup[key] < 0 for key in ('cap', 'batch', 'drawn')) or
                not isinstance(topup.get('rounds'), list) or
                not isinstance(topup.get('selected_origins'), list) or len(topup['selected_origins']) != len(views)):
            raise ValueError('invalid regional measurement top-up record')
    return receipt
