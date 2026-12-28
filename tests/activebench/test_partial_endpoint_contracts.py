"""CPU checks for actual endpoint ingestion; no native planner qualification."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from activebench.api import MethodInfo, Observation, provision_observation
from activebench.baselines import RandomAgent, PoolNBVAgent
from activebench.common.camera import CameraPose


def test_local_controller_receipt_and_actual_endpoint_survive_rpc_masking(observation):
    receipt = {'command_id': 'command-1', 'outcome': 'translation_truncated',
               'executed_fraction': .25}
    actual = replace(observation, action_feedback=receipt)
    receipt['executed_fraction'] = 1.
    restored = Observation.from_dict(actual.to_dict())
    assert restored.action_feedback['executed_fraction'] == .25
    assert restored.pose.as_list() == actual.pose.as_list()
    np.testing.assert_array_equal(restored.rgb, actual.rgb)
    masked = provision_observation(restored, MethodInfo('sensor-only', pose_access='none'))
    assert masked.pose is None and masked.action_feedback == actual.action_feedback
    assert not {'position', 'pose', 'target', 'world_position'} & set(masked.action_feedback)
    # This proves serialization/provisioning only, not receipt-producer privacy.


def test_random_starts_next_translation_from_actual_stop(observation):
    stop = replace(observation, pose=CameraPose.from_xyz_yaw_pitch([.25, 0, 0]))
    prior_target = replace(observation, pose=CameraPose.from_xyz_yaw_pitch([3., 0, 0]))
    agent, reference = RandomAgent(), RandomAgent()
    agent.reset(11); reference.reset(11)
    actual_action, target_action = agent.act(stop), reference.act(prior_target)
    np.testing.assert_allclose(target_action.target.position - actual_action.target.position, [2.75, 0, 0])


@pytest.mark.parametrize('name', ['fisherrf', 'gavis-fix1'])
def test_local_selector_history_tracker_and_candidate_anchor_use_actual_stop(observation, name):
    anchors, updates, histories = [], [], []
    def positions(center, *args):
        anchors.append(center.copy())
        return np.array([[.2, 0, .3]])
    selector = SimpleNamespace(select=lambda history, candidates: histories.append(list(history)) or 0)
    agent = PoolNBVAgent(selector=selector, name=name, pool_mode='local',
                         scene_bbox=[[-4]*3, [4]*3])
    agent._tracker = SimpleNamespace(candidate_positions=positions,
        update=lambda depth, pose, intrinsics: updates.append(pose))
    agent._rng = np.random.default_rng(0)
    first = replace(observation, pose=CameraPose.from_xyz_yaw_pitch([0, 0, 0]))
    stop = replace(observation, pose=CameraPose.from_xyz_yaw_pitch([.05, 0, .1]), time=3.)
    commanded = agent.act(first)
    agent.act(stop)
    assert histories[-1][-1].pose is stop.pose and updates[-1] is stop.pose
    np.testing.assert_allclose(anchors[-1], stop.pose.position)
    assert not np.allclose(commanded.target.position, histories[-1][-1].pose.position)


@pytest.mark.archived_entry     # the first ActiveGS adapter (activebench.adapters.activegs)
def test_activegs_maps_actual_endpoint_without_silently_repairing_native_planner(observation):
    torch = pytest.importorskip('torch')
    from activebench.adapters.activegs import ActiveGSAgent
    from activebench.convention import WORLD_YUP_TO_ZUP, pose_to_c2w_cv
    agent = ActiveGSAgent([[-4]*3, [4]*3], device='cpu')
    planned = torch.eye(4); planned[0, 3] = 3.
    mapped = []
    agent._initialized = True
    agent._device = torch.device('cpu')
    agent._intrinsic, agent._uv, agent._shim = torch.eye(3), torch.zeros((12, 1, 2)), None
    agent.gaussian_map = SimpleNamespace(update=lambda frame: mapped.append(frame))
    agent.voxel_map = SimpleNamespace(update=lambda frame: None)
    agent.planner = SimpleNamespace(pose=planned)
    def plan(*args):
        assert agent.planner.pose is planned
        return [planned]
    agent.planner.plan = plan
    stop = replace(observation, pose=CameraPose.from_xyz_yaw_pitch([.25, .1, 0], .4, .1))
    agent.act(stop)
    np.testing.assert_allclose(mapped[0]['extrinsic'].numpy(),
        WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(stop.pose), rtol=1e-6, atol=1e-6)
    assert agent.planner.pose is planned
