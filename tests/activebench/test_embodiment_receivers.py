"""CPU initialization receiver contracts; no native execution qualification."""
import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.embodiment_receivers import configure_receiver, validate_receipt, METHODS


def limits(body=True, margin=True):
    result = dict(schema='activebench_embodiment_limits_v1', max_speed_m_s=.5,
                  max_yaw_rate_rad_s=np.pi/3, max_pitch_rate_rad_s=np.pi/3)
    if body:
        result['body_radius_m'] = .15
    if margin:
        result['contact_margin_m'] = .005
    return result


@pytest.mark.parametrize('method', [name for name in METHODS if name != 'raum'])
def test_report_only_all_reviewed_names_preserve_agent(method):
    agent = object()
    returned, receipt = configure_receiver(agent, method, limits(), 'report_only_v1')
    assert returned is agent
    assert not receipt['native_variant']
    assert all(v['status'] == 'environment_only' for v in receipt['fields'].values())
    assert validate_receipt(receipt, method, limits(), 'report_only_v1') is receipt
    expected = hashlib.sha256(json.dumps(limits(), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    assert receipt['limits_sha256'] == expected


def test_raum_requires_successful_callback_and_reports_exact_configured_fields():
    seen = []
    class Agent:
        def configure_embodiment(self, declared):
            seen.append(declared)
            return list(set(declared) - {'schema'})
    agent = Agent()
    _, receipt = configure_receiver(agent, 'raum', limits(), 'native_optional_v1')
    assert seen == [limits()]
    assert all(v['status'] == 'configured' for v in receipt['fields'].values())
    with pytest.raises(ValueError, match='callback is absent'):
        configure_receiver(object(), 'raum', limits(), 'native_optional_v1')
    for result in ['body_radius_m', ['gt_pose'], ['body_radius_m', 'body_radius_m'], None]:
        bad = SimpleNamespace(configure_embodiment=lambda x: result)
        with pytest.raises(ValueError):
            configure_receiver(bad, 'raum', limits(), 'native_optional_v1')
    def failed(x):
        raise RuntimeError('configuration failed')
    with pytest.raises(RuntimeError, match='configuration failed'):
        configure_receiver(SimpleNamespace(configure_embodiment=failed), 'raum', limits(), 'native_optional_v1')


@pytest.mark.parametrize('mutation', ['hash', 'method', 'limits', 'status', 'extra', 'native_flag', 'consumer', 'missing_field'])
def test_tampered_or_overclaiming_receipts_fail(mutation):
    _, receipt = configure_receiver(object(), 'random', limits(), 'report_only_v1')
    if mutation == 'hash': receipt['limits_sha256'] = '0'*64
    elif mutation == 'method': receipt['method'] = 'trace'
    elif mutation == 'limits': receipt['limits']['body_radius_m'] = .2
    elif mutation == 'status': receipt['fields']['max_speed_m_s']['status'] = 'configured'
    elif mutation == 'extra': receipt['gt_pose'] = []
    elif mutation == 'native_flag': receipt['native_variant'] = True
    elif mutation == 'consumer': receipt['fields']['max_speed_m_s']['consumer'] = 'pretend_native'
    elif mutation == 'missing_field': del receipt['fields']['body_radius_m']
    with pytest.raises(ValueError):
        validate_receipt(receipt, 'random', limits(), 'report_only_v1')


@pytest.mark.parametrize('bad', [None, [], dict(limits(), max_speed_m_s=True),
    dict(limits(), body_radius_m=-1.), dict(limits(), contact_margin_m=-1.),
    dict(limits(False, False), contact_margin_m=0.), dict(limits(), gt_pose=[0, 0, 0])])
def test_invalid_si_or_privileged_limits_fail_before_callback(bad):
    with pytest.raises(ValueError):
        configure_receiver(object(), 'random', bad, 'report_only_v1')


def test_zero_contact_margin_and_unknown_method_policy():
    value = dict(limits(), contact_margin_m=0.)
    _, receipt = configure_receiver(object(), 'random', value, 'report_only_v1')
    assert receipt['limits']['contact_margin_m'] == 0.
    for method, policy in [('', 'report_only_v1'), ('random', 'disabled'), (None, 'native_optional_v1')]:
        with pytest.raises(ValueError):
            configure_receiver(object(), method, value, policy)


def test_external_callback_is_opt_in_and_input_and_receipt_remain_bound():
    original = limits()
    calls = []
    def configure(declared):
        calls.append(copy.deepcopy(declared))
        fields = list(set(declared) - {'schema'})
        declared['max_speed_m_s'] = 99.
        return fields
    agent = SimpleNamespace(configure_embodiment=configure)
    returned, report = configure_receiver(agent, 'external_trace_future', original, 'report_only_v1')
    assert returned is agent and calls == [] and not report['native_variant']
    native_agent = SimpleNamespace(configure_embodiment=configure)
    returned, receipt = configure_receiver(native_agent, 'external_trace_future', original, 'native_optional_v1')
    assert returned is native_agent and calls == [limits()]
    assert original == limits() and receipt['limits'] == limits()
    assert all(v['status'] == 'configured' for v in receipt['fields'].values())
    assert validate_receipt(receipt, 'external_trace_future', original, 'native_optional_v1') is receipt


def test_unknown_method_without_callback_does_not_fabricate_native_consumption():
    returned, receipt = configure_receiver(object(), 'trace_future', limits(), 'native_optional_v1')
    assert not receipt['native_variant']
    assert all(v['status'] == 'environment_only' for v in receipt['fields'].values())


def test_raum_report_only_rejected_because_begin_already_consumes_context():
    called = []
    agent = SimpleNamespace(configure_embodiment=lambda x: called.append(x))
    with pytest.raises(ValueError, match='begin_episode already consumes'):
        configure_receiver(agent, 'raum', limits(), 'report_only_v1')
    assert called == []


def test_ordinary_agent_rejects_second_handshake_without_calling_again():
    called = []
    def configure(value):
        called.append(value)
        return ['body_radius_m']
    agent = SimpleNamespace(configure_embodiment=configure)
    _, receipt = configure_receiver(agent, 'external_method', limits(), 'native_optional_v1')
    with pytest.raises(ValueError, match='already configured'):
        configure_receiver(agent, 'external_method', limits(), 'native_optional_v1')
    assert len(called) == 1
    receipt['limits']['body_radius_m'] = 99.
    assert agent._activebench_embodiment_receipt['limits']['body_radius_m'] == .15


def test_trace_installs_public_clearance_config_before_initialization_without_mutating_inputs():
    from activebench.adapters.trace import TraceAgent
    original = {'voxel_map': {'min_gaussian_per_voxel': 60, 'safety_margin': .15}, 'use_voxel_filter': False}
    agent = TraceAgent(scene_bbox=np.zeros((2, 3)), mapper_overrides=original)
    returned, receipt = configure_receiver(agent, 'trace', limits(), 'native_optional_v1')
    assert returned is agent
    assert agent.mapper_overrides['voxel_map'] == {'min_gaussian_per_voxel': 60, 'safety_margin': .155}
    assert original['voxel_map']['safety_margin'] == .15
    assert agent.planner_overrides == {}
    for key in ('body_radius_m', 'contact_margin_m'):
        assert receipt['fields'][key]['status'] == 'configured'
        assert receipt['fields'][key]['consumer'] == 'mapper_overrides.voxel_map.safety_margin'
    assert receipt['fields']['max_speed_m_s']['status'] == 'environment_only'
    assert validate_receipt(receipt, 'trace', limits(), 'native_optional_v1') is receipt


def test_trace_report_only_and_no_handshake_preserve_native_defaults():
    from activebench.adapters.trace import TraceAgent
    agent = TraceAgent(scene_bbox=np.zeros((2, 3)))
    assert agent.mapper_overrides == {}  # constructor/no handshake
    _, receipt = configure_receiver(agent, 'trace', limits(), 'report_only_v1')
    assert agent.mapper_overrides == {} and not receipt['native_variant']


def test_trace_configuration_requires_exact_uninitialized_reviewed_adapter():
    from activebench.adapters.trace import TraceAgent
    class UnreviewedTrace(TraceAgent):
        pass
    with pytest.raises(TypeError, match='exact reviewed'):
        configure_receiver(UnreviewedTrace(scene_bbox=np.zeros((2, 3))), 'trace', limits(), 'native_optional_v1')
    with pytest.raises(TypeError):
        configure_receiver(object(), 'trace', limits(), 'native_optional_v1')
    agent = TraceAgent(scene_bbox=np.zeros((2, 3)))
    agent._initialized = True
    with pytest.raises(ValueError, match='before native initialization'):
        configure_receiver(agent, 'trace', limits(), 'native_optional_v1')
    assert agent.mapper_overrides == {}


@pytest.mark.parametrize('method', ['activegamer-adapter-v2', 'trace'])
def test_method_name_alone_does_not_authorize_native_mapping(method):
    with pytest.raises(TypeError):
        configure_receiver(object(), method, limits(), 'native_optional_v1')


@pytest.mark.parametrize('method', ['random', 'magician-adapter-v3'])
def test_methods_without_equivalent_knobs_are_explicit_environment_only(method):
    agent = object()
    returned, receipt = configure_receiver(agent, method, limits(), 'native_optional_v1')
    assert returned is agent and not receipt['native_variant']
    assert all(f['status'] == 'environment_only' for f in receipt['fields'].values())


def test_activegamer_adapter_v2_configures_metric_threshold_preserving_other_fields():
    from activebench.adapters.activegamer_adapter_v2 import ActiveGAMERAdapterV2
    original = {'planner': {'other': 3, 'collision_thre': 1.}, 'slam.foo': 'same'}
    agent = ActiveGAMERAdapterV2(scene_bbox=np.zeros((2, 3)), config_overrides=original)
    returned, receipt = configure_receiver(agent, 'activegamer-adapter-v2', limits(), 'native_optional_v1')
    assert returned is agent
    assert agent.config_overrides['planner.collision_thre'] == .155
    assert agent.config_overrides['planner'] == dict(other=3, collision_thre=.155)
    assert original['planner']['collision_thre'] == 1.
    assert agent.config_overrides['slam.foo'] == 'same' and receipt['native_variant']
    assert validate_receipt(receipt, 'activegamer-adapter-v2', limits(), 'native_optional_v1') is receipt


def test_trace_overflow_clearance_fails_before_mutating_native_configuration():
    from activebench.adapters.trace import TraceAgent
    agent = TraceAgent(scene_bbox=np.zeros((2, 3)))
    oversized = dict(limits(), body_radius_m=1e308, contact_margin_m=1e308)
    with pytest.raises(ValueError, match='combined native clearance'):
        configure_receiver(agent, 'trace', oversized, 'native_optional_v1')
    assert agent.mapper_overrides == {}


def test_trace_native_receipt_cannot_hide_applied_clearance():
    from activebench.adapters.trace import TraceAgent
    agent = TraceAgent(scene_bbox=np.zeros((2, 3)))
    _, receipt = configure_receiver(agent, 'trace', limits(), 'native_optional_v1')
    receipt['fields']['body_radius_m'].update(status='environment_only', consumer='platform_execution')
    with pytest.raises(ValueError, match='omits applied'):
        validate_receipt(receipt, 'trace', limits(), 'native_optional_v1')
