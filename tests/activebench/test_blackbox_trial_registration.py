"""The new registrations are additive; only public setup interfaces are called."""
import pytest

from activebench.registry import build_agent
from activebench.embodiment_receivers import configure_receiver
from activebench.episode import AgentMotionModel
from activebench.realtime_protocol import embodiment_limits
from activebench.native_deadline import _primitive_model


def test_real_factory_prior_and_native_configuration_boundary():
    for name in ('activegs-native-loop-v1', 'r3con-pano-native-loop-v1'):
        agent = build_agent(name, {'scene_bbox': [[0, 0, 0], [2, 2, 2]]}, allow_streaming=True,
                            factory_input_policy='realtime_factory_inputs_v1')
        limits = embodiment_limits(AgentMotionModel(body_radius=.15),
            collision_config={'body_radius_m': .15, 'contact_margin_m': .005})
        agent.reset(0)
        same, receipt = configure_receiver(agent, name, limits, 'native_optional_v1')
        assert same is agent and agent._thread is None
        assert receipt['fields']['body_radius_m']['status'] == 'configured'
        assert receipt['fields']['max_speed_m_s']['status'] == 'environment_only'


def test_random_public_wrapper_retains_periodic_contract_and_constructor_limits():
    agent = build_agent('random-public-v1', {'step_size': .2}, allow_streaming=True,
                        factory_input_policy='realtime_factory_inputs_v1')
    agent.reset(3)
    assert agent.realtime_capabilities()['legacy_observation_contract'] == 'latest_periodic_v1'
    assert agent.agent.step_size == .2


def test_native_surfel_alias_cannot_claim_generic_three_dimensional_gaussians():
    receipt = {'kind': 'gaussians', 'method': 'activegs',
               'model': 'native_mapper_run_public_map_getters', 'native_loop': True}
    assert _primitive_model('activegs-native-loop-v1', receipt) == 'activegs_surfel_2d_v1'
    with pytest.raises(ValueError, match='representation'):
        _primitive_model('activegs-native-loop-v1', dict(receipt, native_loop=False))
