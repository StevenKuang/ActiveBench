"""Opt-in embodiment settings; configuration receipts are not native-run proof.

Historical adapter classes, native source and constructor defaults stay intact.
Only reviewed equivalent clearance and pitch knobs are installed by native_optional_v1;
unsupported limits remain explicitly environment-enforced.
"""
import copy
import hashlib
import importlib
import json
from collections.abc import Mapping

import numpy as np

from activebench.entry_tables import table as entry_table
from activebench.realtime_protocol import validate_embodiment

SCHEMA = 'activebench_embodiment_receipt_v1'
POLICIES = ('report_only_v1', 'native_optional_v1')
METHODS = entry_table('embodiment.methods', (
    'random', 'raum', 'activegamer-adapter-v2', 'magician-adapter-v3', 'trace'))
CLEARANCE_FIELDS = {'body_radius_m', 'contact_margin_m'}
PITCH_FIELDS = {'min_pitch_rad', 'max_pitch_rad'}
CONSUMERS = entry_table('embodiment.consumers', {
    'random': 'max_pitch',
    'trace': 'mapper_overrides.voxel_map.safety_margin',
    'activegamer-adapter-v2': 'config_overrides.planner.collision_thre',
    'raum': 'configure_embodiment',
})
# Adapters that take the declared clearance as a native setting, by registered name: the module and class of
# the reviewed adapter, and the setting (a name of _CLEARANCE_SETTINGS, or a pair of functions: a check of the
# agent before anything is installed, and the installation, which returns the agent to use).
NATIVE_CLEARANCE = entry_table('embodiment.native_clearance', {
    'activegamer-adapter-v2': ('activebench.adapters.activegamer_adapter_v2', 'ActiveGAMERAdapterV2',
                               'planner_collision_threshold'),
    'trace': ('activebench.adapters.trace', 'TraceAgent', 'voxel_safety_margin'),
})


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _checked(method, limits, policy):
    if not isinstance(method, str) or not method.strip():
        raise ValueError('embodiment receiver method must be a nonempty name')
    if policy not in POLICIES:
        raise ValueError('unsupported embodiment receiver policy')
    if method == 'raum' and policy == 'report_only_v1':
        raise ValueError('RAUM begin_episode already consumes embodiment; use disabled historical mode or native_optional_v1')
    validate_embodiment(limits)
    # Round-trip only this small metadata record; never sensor/map arrays.
    return json.loads(_canonical(limits))


def _mapping_copy(value, label):
    if not isinstance(value, Mapping):
        raise ValueError(label + ' must be a mapping')
    return copy.deepcopy(dict(value))


def _install_voxel_safety_margin(agent, clearance):
    overrides = _mapping_copy(agent.mapper_overrides, 'mapper_overrides')
    voxel = _mapping_copy(overrides.get('voxel_map', {}), 'voxel_map overrides')
    voxel['safety_margin'] = clearance
    overrides['voxel_map'] = voxel
    agent.mapper_overrides = overrides
    return agent


def _install_planner_collision_threshold(agent, clearance):
    overrides = _mapping_copy(agent.config_overrides, 'config_overrides')
    if 'planner' in overrides:
        planner = _mapping_copy(overrides['planner'], 'planner overrides')
        planner['collision_thre'] = clearance
        overrides['planner'] = planner
    overrides['planner.collision_thre'] = clearance
    agent.config_overrides = overrides
    return agent


_CLEARANCE_SETTINGS = {'voxel_safety_margin': (None, _install_voxel_safety_margin),
                       'planner_collision_threshold': (None, _install_planner_collision_threshold)}


def configure_receiver(agent, method, limits, policy):
    """Return the optional adapter and a hash-bound installed-settings receipt.

    configured is an initialization claim only. It does not establish native
    inference, calibrated physical clearance, or consumption of every limit.
    """
    declared = _checked(method, limits, policy)
    if getattr(agent, '_activebench_embodiment_receipt', None) is not None:
        raise ValueError('agent embodiment handshake is already configured')
    configured = set()
    result = agent
    if policy == 'native_optional_v1':
        callback = getattr(agent, 'configure_embodiment', None)
        if method == 'raum' or (method not in METHODS and callable(callback)):
            if not callable(callback):
                raise ValueError('RAUM embodiment configuration callback is absent')
            fields = callback(copy.deepcopy(declared))
            if not isinstance(fields, (list, tuple, set, frozenset)) or any(not isinstance(k, str) for k in fields):
                raise ValueError('RAUM callback must return configured field names')
            configured = set(fields)
            if len(configured) != len(fields) or not configured <= set(declared) - {'schema'}:
                raise ValueError('RAUM callback reports duplicate or undeclared fields')
        elif method in NATIVE_CLEARANCE:
            # A matching name alone is insufficient to authorize native mutation.
            module_name, class_name, setting = NATIVE_CLEARANCE[method]
            expected = getattr(importlib.import_module(module_name), class_name)
            check, install = _CLEARANCE_SETTINGS[setting] if isinstance(setting, str) else setting
            if method == 'trace' and type(agent) is not expected:
                raise TypeError('TRACE native embodiment mapping requires the exact reviewed adapter class')
            if not isinstance(agent, expected):
                raise TypeError('native embodiment mapping requires the reviewed adapter class')
            if getattr(agent, '_initialized', False):
                raise ValueError('embodiment must be configured before native initialization')
            if check is not None:
                check(agent, expected)
            if 'body_radius_m' in declared:
                clearance = declared['body_radius_m'] + declared.get('contact_margin_m', 0.)
                if not np.isfinite(clearance):
                    raise ValueError('combined native clearance must be finite')
                result = install(agent, clearance)
                configured = set(declared) & CLEARANCE_FIELDS
        elif method == 'random' and PITCH_FIELDS <= set(declared):
            # Its symmetric native pitch clamp can only tighten, and only a range
            # containing level maps onto it; otherwise the limit stays environment-only.
            from activebench.baselines import RandomAgent
            if type(agent) is not RandomAgent:
                raise TypeError('native embodiment mapping requires the reviewed adapter class')
            low, high = declared['min_pitch_rad'], declared['max_pitch_rad']
            if low <= 0. <= high:
                agent.max_pitch = float(min(agent.max_pitch, -low, high))
                configured = set(PITCH_FIELDS)
    consumer = CONSUMERS.get(method, 'configure_embodiment')
    fields = {}
    for name in sorted(set(declared) - {'schema'}):
        active = name in configured
        fields[name] = dict(status='configured' if active else 'environment_only',
            consumer=consumer if active else 'platform_execution',
            note='Installed adapter setting; native execution not verified.' if active else
                 'Acknowledged limit; no reviewed equivalent native algorithm consumer applied.')
    receipt = dict(schema=SCHEMA, method=method, policy=policy, limits=declared,
        limits_sha256=hashlib.sha256(_canonical(declared).encode()).hexdigest(),
        fields=fields, native_variant=bool(configured))
    validate_receipt(receipt, method, declared, policy)
    # Real adapter instances retain a one-handshake marker; immutable report-only
    # sentinel objects need no artificial wrapper just to store metadata.
    if hasattr(agent, '__dict__'):
        agent._activebench_embodiment_receipt = copy.deepcopy(receipt)
    return result, receipt


def validate_receipt(receipt, method, limits, policy):
    """Reject missing, mismatched, overclaiming or unbound setup receipts."""
    declared = _checked(method, limits, policy)
    required = {'schema', 'method', 'policy', 'limits', 'limits_sha256', 'fields', 'native_variant'}
    if not isinstance(receipt, dict) or set(receipt) != required:
        raise ValueError('embodiment receipt fields mismatch')
    if receipt['schema'] != SCHEMA or receipt['method'] != method or receipt['policy'] != policy:
        raise ValueError('embodiment receipt identity mismatch')
    digest = hashlib.sha256(_canonical(declared).encode()).hexdigest()
    if _canonical(receipt['limits']) != _canonical(declared) or receipt['limits_sha256'] != digest:
        raise ValueError('embodiment receipt limits/hash mismatch')
    fields = receipt['fields']
    if not isinstance(fields, dict) or set(fields) != set(declared) - {'schema'}:
        raise ValueError('embodiment receipt declared field mismatch')
    configured = set()
    for name, value in fields.items():
        if not isinstance(value, dict) or set(value) != {'status', 'consumer', 'note'}:
            raise ValueError('embodiment field receipt malformed')
        if not isinstance(value['note'], str) or not value['note']:
            raise ValueError('embodiment field note required')
        if value['status'] == 'configured':
            callback_method = method == 'raum' or method not in METHODS
            native = PITCH_FIELDS if method == 'random' else CLEARANCE_FIELDS
            if policy != 'native_optional_v1' or (not callback_method and (method not in CONSUMERS or name not in native)):
                raise ValueError('unsupported native embodiment consumption claim')
            if value['consumer'] != CONSUMERS.get(method, 'configure_embodiment'):
                raise ValueError('wrong native embodiment consumer')
            configured.add(name)
        elif value['status'] != 'environment_only' or value['consumer'] != 'platform_execution':
            raise ValueError('unknown embodiment status/consumer')
    if type(receipt['native_variant']) is not bool or receipt['native_variant'] != bool(configured):
        raise ValueError('native embodiment variant flag mismatch')
    if policy == 'native_optional_v1' and method in NATIVE_CLEARANCE:
        if configured != set(declared) & CLEARANCE_FIELDS:
            raise ValueError('native clearance receipt omits applied declared fields')
    return receipt
