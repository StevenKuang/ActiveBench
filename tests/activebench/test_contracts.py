"""Input privileges, historical interfaces and immutable state/action boundaries."""
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from activebench import registry
from activebench.api import AgentAction, MethodInfo, Observation, provision_observation
from activebench.plugins import FACTORY_INPUT_POLICY
from activebench.realtime_protocol import (
    RealtimeConfig, BoundedFIFO, QueueOverflow, action_rejection,
    validate_state_publication, verify_state_payload)
from platform_fixture import publication_fixture


def test_input_privileges_mask_arrays_paths_streams_and_rpc(observation):
    for rgb, k, pose, depth in itertools.product((False, True), repeat=4):
        info = MethodInfo('contract', needs_rgb=rgb, needs_intrinsics=k, needs_depth=depth,
            pose_access='gt' if pose else 'none')
        direct = provision_observation(observation, info)
        restored = Observation.from_dict(direct.to_dict())
        for current in (direct, restored):
            assert (current.rgb is not None) == rgb
            assert (current.rgb_path is not None) == rgb
            assert (current.intrinsics is not None) == k
            assert (current.pose is not None) == pose
            assert (current.depth is not None) == depth
            assert (current.depth_path is not None) == depth
            assert (current.stream_frames[0].pose is not None) == pose
            assert (current.stream_frames[0].rgb_path is not None) == rgb
            assert (current.stream_frames[0].depth_path is not None) == depth


@pytest.mark.archived_entry
def test_faithful_baselines_require_published_inputs_and_services():
    bbox = [[-2, -1, -3], [4, 2, 5]]
    for name in ('r3con-pano', 'activegs', 'activegamer'):
        info = registry.build_agent(name, {'scene_bbox': bbox}).info()
        assert info.pose_access == 'gt' and info.needs_depth
        assert 'workspace_bounds' in info.required_priors
        if name == 'activegamer':
            assert info.required_services == ['candidate_depth']
    with pytest.raises(ValueError, match='Removed experimental'):
        registry.build_agent('activegamer', {'scene_bbox': bbox, 'tracking_iterations': 40})


def test_raum_factory_cannot_receive_reserved_gt_inputs(monkeypatch):
    delivered = []
    class Agent:
        def info(self):
            return MethodInfo('sensor-only', pose_access='none', needs_imu=True)
    # `raum` is an entry that a method package declared (activebench.method_packages). Its factory is replaced
    # here: the platform's provisioning of a declared method is under test, not the method
    # (tests/raum/test_activebench_registration.py checks that RAUM's factory is reached).
    monkeypatch.setitem(registry._REGISTRY['raum'], 'factory',
                        lambda options: delivered.append(options) or Agent())
    options = {'seed': 3, 'start_pose': [0] * 5, 'scene_bbox': [[0]*3, [1]*3],
        'candidate_positions': [[0]*3], 'surface_samples_path': '/gt', 'width': 640,
        'height': 480, 'hfov': 75}
    receipt = {}
    registry.build_agent('raum', options, factory_input_policy=FACTORY_INPUT_POLICY,
                         factory_input_receipt=receipt)
    assert delivered == [{'seed': 3}]
    assert receipt['delivered_keys'] == []
    assert registry.required_clock_mode('raum') == 'realtime_wall_v1'


def test_original_anchor_clock_source_age_and_ttl_fail_closed():
    request = dict(request_id='r1', submitted_monotonic_s=101., deadline_monotonic_s=110.,
        anchor_id='rgb-1', motion_generation=3, reference_time_s=.5, state_ref=None)
    config = RealtimeConfig()
    assert config.action_ttl_s == 2. and config.max_source_age_s == 2.
    for now, created, generation, reason in (
        (110., 109., 3, 'deadline_before_submission'),
        (103.2, 101.1, 3, 'action_expired'),
        (102.6, 102.5, 3, 'source_age_exceeded'),
        (101.2, 101.1, 4, 'anchor_motion_invalidated'),
        (101.2, 101.3, 3, 'invalid_completion_time')):
        assert action_rejection(request, now=now, created_at=created, epoch=100., deadline=110.,
            motion_generation=generation, config=config) == reason
    assert request['anchor_id'] == 'rgb-1' and request['reference_time_s'] == .5


def test_bounded_fifo_and_immutable_publications_preserve_admitted_state(tmp_path):
    for items, byte_limit in ((2, 100), (5, 20)):
        queue = BoundedFIFO(items, byte_limit)
        queue.append('first', 10)
        queue.append('second', 10)
        with pytest.raises(QueueOverflow):
            queue.append('rejected', 1)
        assert queue.items() == ('first', 'second') and queue.bytes == 20

    publication, path, options = publication_fixture(tmp_path)
    valid, owned = validate_state_publication(publication, **options)
    assert valid == publication and owned == str(path)
    with pytest.raises(ValueError):
        validate_state_publication(publication, **dict(options, max_payload_bytes=2))
    path.write_text('changed after publication')
    with pytest.raises(ValueError, match='SHA256'):
        verify_state_payload(publication, options['payload_root'], max_bytes=1024)


@pytest.mark.archived_entry     # the first ActiveGS adapter (activebench.adapters.activegs)
def test_activegs_maps_only_executed_endpoints_without_repairing_planner_state(observation):
    from types import SimpleNamespace
    from activebench.adapters.activegs import ActiveGSAgent
    torch = pytest.importorskip("torch")

    agent = ActiveGSAgent([[-2, -2, -2], [2, 2, 2]], device="cpu")
    events = []
    commanded_pose = torch.eye(4)
    agent.planner = SimpleNamespace(pose=commanded_pose)

    def plan(*args):
        assert agent.planner.pose is commanded_pose
        events.append("plan")
        return [torch.eye(4)]

    def initialize(obs):
        agent._initialized = True
        agent._device = torch.device("cpu")
        agent._intrinsic = torch.eye(3)
        agent._uv = torch.zeros((12, 1, 2))
        agent._shim = None
        agent.gaussian_map = SimpleNamespace(update=lambda frame: events.append("gaussian_map"))
        agent.voxel_map = SimpleNamespace(update=lambda frame: events.append("voxel_map"))

    agent._initialize = initialize
    agent._initialized = False
    agent.planner.plan = plan
    # The passive frame in the fixture must not add an upstream mapper update.
    agent.act(observation)
    assert events == ["plan"]
    agent.act(observation)
    assert events == ["plan", "gaussian_map", "voxel_map", "plan"]


def test_maintained_backends_use_monorepo_roots_and_preserve_explicit_overrides(monkeypatch):
    from pathlib import Path
    from activebench.runtime import external_repo
    for key in ('RAUM-NATIVE_REPO', 'RAUM_NATIVE_REPO', 'R3CON_REPO', 'ACTIVEGS_REPO'):
        monkeypatch.delenv(key, raising=False)
    root = Path(__file__).resolve().parents[2]
    assert Path(external_repo('raum-native')) == root/'native'
    assert Path(external_repo('R3CON')) == root/'third_party/r3con'
    monkeypatch.setenv('RAUM_NATIVE_REPO', '/explicit/historical-estimator')
    monkeypatch.setenv('R3CON_REPO', '/explicit/historical-r3con')
    monkeypatch.setenv('ACTIVEGS_REPO', '/explicit/baseline-activegs')
    assert external_repo('raum-native') == '/explicit/historical-estimator'
    assert external_repo('R3CON') == '/explicit/historical-r3con'
    assert external_repo('activegs') == '/explicit/baseline-activegs'
