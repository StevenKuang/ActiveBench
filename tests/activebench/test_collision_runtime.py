"""Elapsed-time collision execution, actual endpoint feedback, and provenance gates."""
from dataclasses import asdict
import itertools
import json

import numpy as np
import pytest

from activebench.api import AgentAction, MethodInfo
from activebench.collision import FREE, OCCUPIED, FrozenVoxelCollider
from activebench.collision_motion import TruncatedPath
from activebench.common.camera import CameraPose
from activebench.configuration import input_file_hashes
from activebench.realtime_runner import RealtimeEpisodeRunner, _Segment, run_realtime_episode
from activebench.runner import SegmentPath
from platform_fixture import Clock, Sim, Transport, specification


class CollisionSim(Sim):
    def __init__(self, clock=None):
        super().__init__(clock)
        self.scene_updates = []
        self.obstacle_queries = []
        self.obstacles = lambda left, right: []

    def advance_scene(self, stamp):
        self.scene_updates.append(stamp)
        return {"time_s": stamp}

    def collision_obstacles(self, left, right):
        self.obstacle_queries.append((left, right))
        return self.obstacles(left, right)

    def navmesh_route(self, *args):
        pytest.fail("swept3d must not plan navmesh routes")


class EndpointTransport(Transport):
    def initialize(self, **kwargs):
        result = super().initialize(**kwargs)
        result["capabilities"]["legacy_observation_contract"] = "completed_action_endpoint_v1"
        return result


def proxy_spec(tmp_path, *, wall=True, qualified=True):
    spec = specification(rgb_hz=10., decision_hz=10., max_source_age_s=100., action_ttl_s=100.)
    spec.max_sim_time = 3.
    scene = tmp_path/"stage.glb"
    scene.write_bytes(b"CPU fixture stage identity")
    spec.scene.habitat.scene_path = str(scene)
    states = np.full((50, 30, 30), FREE, np.uint8)
    if wall:
        states[20] = OCCUPIED  # x=1.0; a .155m inflated body stops just below .845.
    from activebench.collision import SCHEMA
    from activebench.configuration import file_digest
    np.savez_compressed(tmp_path/"proxy.npz", schema=np.array(SCHEMA), states=states,
        origin=np.array([-1., -1., -1.]), voxel_size=np.array(.1),
        source=np.array(json.dumps(dict(scene_path=str(scene.resolve()),
            scene_files=input_file_hashes({"habitat": asdict(spec.scene.habitat)}),
            clean_static_gt=True, dynamic_actors_removed=True))),
        proxyrecipe=np.array(json.dumps(dict(qualified_for_runtime=qualified, unknown_blocked=True,
                         body_radius_m=.15, contact_margin_m=.005))))
    sha = file_digest(tmp_path/"proxy.npz")
    spec.collision = "swept3d_v1"
    spec.collision_config = dict(proxy_path=str(tmp_path/"proxy.npz"), proxy_sha256=sha,
                                 body_radius_m=.15, contact_margin_m=.005)
    return spec


@pytest.mark.parametrize("pose_access", ["gt", "none"])
def test_partial_action_keeps_rotation_actual_endpoint_and_clock(tmp_path, pose_access):
    spec = proxy_spec(tmp_path)
    clock, sim = Clock(), CollisionSim()
    target = CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.], yaw=1.2)
    action = AgentAction.move_to(target)
    transport = EndpointTransport(clock, itertools.chain([action], itertools.repeat(AgentAction.hover(.2))),
        itertools.repeat(.0), info=MethodInfo("fixture", pose_access=pose_access))
    result = run_realtime_episode(spec, transport, tmp_path/"episode", sim, clock=clock, sleep=clock.sleep)
    assert result["failure"] is None
    assert result["clock"]["final_sim_time"] == spec.max_sim_time
    assert sim.scene_updates[-1] == spec.max_sim_time
    assert len(transport.observations) >= 2
    feedback = transport.observations[1].action_feedback
    assert feedback["status"] == "truncated" and feedback["target_reached"] is False
    assert feedback['reason'] == 'execution_obstructed'
    assert not {'pose', 'actual_stop', 'obstacle_id', 'kind'} & set(feedback)
    if pose_access == "gt":
        actual = transport.observations[1].pose
        assert .844 < actual.position[0] < .845
        assert actual.yaw == pytest.approx(target.yaw)
    else:
        assert transport.observations[1].pose is None
    assert result["clock"]["path_length_m"] == pytest.approx(.844999, abs=2e-6)
    assert action.target.as_list() == target.as_list()
    events = json.loads((tmp_path/"episode/runtime-events.json").read_text())["events"]
    partial = next(e for e in events if e["type"] == "motion_truncated")
    command = partial["command_id"]
    assert not any(e["type"] == "waypoint_reached" and e.get("command_id") == command for e in events)
    assert any(e["type"] == "command_completed" and e.get("command_id") == command
               and e["reason"] == "partial_collision" for e in events)
    assert all(right <= spec.max_sim_time and left <= right for left, right in sim.obstacle_queries)


def manual_runner(tmp_path, *, wall=True):
    spec = proxy_spec(tmp_path, wall=wall)
    clock, sim = Clock(), CollisionSim()
    runner = RealtimeEpisodeRunner(spec, sim, tmp_path/"manual", clock=clock, sleep=clock.sleep)
    runner._prepare_collision()
    runner.epoch, runner.deadline = clock(), clock()+spec.max_sim_time
    runner.capabilities = {}
    return runner, clock, sim


def test_collision_cancels_later_waypoints_and_can_move_away(tmp_path):
    runner, clock, sim = manual_runner(tmp_path)
    start = runner.pose.copy()
    goal = CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.], yaw=1.)
    later = CameraPose.from_xyz_yaw_pitch([1.5, 0., 1.])
    runner._start_stage(dict(command_id="c", valid_until_monotonic_s=110., capture_each=False,
        remaining=[(SegmentPath(start, goal), 1.5), (SegmentPath(goal, later), 1.)]), clock())
    clock.sleep(1.)
    runner._advance(clock())
    assert len(runner.segments) == 1 and runner.active["remaining"] == []
    assert isinstance(runner.segments[0].path, TruncatedPath)
    stop = runner.pose.copy()
    assert runner.collider.clearpose(stop.position)
    assert not runner.collider.sweep(stop.position, start.position)["blocked"]
    clock.sleep(.6)
    runner._advance(clock())
    assert runner.pose.position[0] == pytest.approx(stop.position[0])
    assert runner.pose.yaw == pytest.approx(1.)
    assert runner.active is None and runner._continuation["truncated"]


def test_capture_all_does_not_resume_suffix_and_next_command_uses_stop(tmp_path):
    from activebench.imu import SyntheticImuConfig
    spec = proxy_spec(tmp_path)
    spec.max_sim_time = 3.8
    spec.max_captures = 100
    spec.imu = SyntheticImuConfig(synthesis="causal_delayed_centered_v2")
    clock, sim = Clock(), CollisionSim()
    first = CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])
    later = CameraPose.from_xyz_yaw_pitch([1.5, 0., 1.])
    proposal = AgentAction.trajectory([first, later], capture_mode="all")
    back = AgentAction.move_to(CameraPose.from_xyz_yaw_pitch([0., 0., 0.]))
    transport = EndpointTransport(clock, itertools.chain([proposal, back], itertools.repeat(AgentAction.hover(.2))),
        itertools.repeat(.0), info=MethodInfo("fixture", pose_access="gt", needs_imu=True))
    result = run_realtime_episode(spec, transport, tmp_path/"episode", sim, clock=clock, sleep=clock.sleep)
    assert result["failure"] is None and len(transport.observations) >= 3
    assert transport.observations[1].pose.position[0] == pytest.approx(.844999, abs=2e-6)
    assert transport.observations[2].pose.position[0] == pytest.approx(0.)
    assert all(abs(pose[2]) < 1e-12 for _, pose, _ in sim.observed)
    assert all(pose[0] <= .845 for _, pose, _ in sim.observed)
    assert result["clock"]["path_length_m"] == pytest.approx(2*.844999, abs=4e-6)
    with np.load(tmp_path/"episode"/result["imu"]["evaluator_source_trace"]) as trace:
        positions = trace["poses_c2w_cv"][:, :3, 3]
        assert np.max(positions[:, 0]) <= .845
        assert np.max(abs(positions[:, 2])) < 1e-12
    events = json.loads((tmp_path/"episode/runtime-events.json").read_text())["events"]
    assert not any(event["type"] == "command_resumed" for event in events)


def test_dynamic_crossing_hover_is_checked_only_in_elapsed_intervals(tmp_path):
    runner, clock, sim = manual_runner(tmp_path, wall=False)
    def moving(left, right):
        bounds = lambda t: [[-.1, -.1, -1.+2*t], [.1, .1, -.8+2*t]]
        return [dict(id="crossing", bounds_start=bounds(left), bounds_end=bounds(right))]
    sim.obstacles = moving
    clock.sleep(.1)
    runner._advance(clock())
    assert not any(e["type"] == "collision_contact" for e in runner.events)
    clock.sleep(.5)
    runner._advance(clock())
    assert any(e["type"] == "collision_contact" and e["collision"]["kind"] == "dynamic" for e in runner.events)
    assert np.array_equal(runner.pose.position, np.zeros(3))
    assert max(right for _, right in sim.obstacle_queries) <= .60000000001


def test_dynamic_collision_cancels_rotation_stage_suffix(tmp_path):
    runner, clock, sim = manual_runner(tmp_path, wall=False)
    start = runner.pose.copy()
    turn = CameraPose.from_xyz_yaw_pitch(start.position, yaw=1.)
    later = CameraPose.from_xyz_yaw_pitch([.7, 0., 0.], yaw=1.)
    runner._start_stage(dict(command_id="c", valid_until_monotonic_s=110., capture_each=False,
        remaining=[(SegmentPath(start, turn), 1.), (SegmentPath(turn, later), .7)]), clock())
    bounds = lambda t: [[-.1, -.1, -1.+2*t], [.1, .1, -.8+2*t]]
    sim.obstacles = lambda left, right: [dict(id="crossing", bounds_start=bounds(left), bounds_end=bounds(right))]
    clock.sleep(2.)  # One update crosses the contact and both proposed waypoint ends.
    runner._advance(clock())
    assert len(runner.segments) == 1 and runner._continuation["remaining"] == []
    assert runner._continuation["truncated"] is True
    assert np.array_equal(runner.pose.position, start.position)
    assert runner.pose.yaw == pytest.approx(1.)


def test_dynamic_hover_contact_is_attached_to_command(tmp_path):
    runner, clock, sim = manual_runner(tmp_path, wall=False)
    runner._start_stage(dict(command_id="hover", valid_until_monotonic_s=110., capture_each=False,
        remaining=[], stationary_duration=1.), clock())
    bounds = lambda t: [[-.1, -.1, -1.+2*t], [.1, .1, -.8+2*t]]
    sim.obstacles = lambda left, right: [dict(id="crossing", bounds_start=bounds(left), bounds_end=bounds(right))]
    clock.sleep(1.1)
    runner._advance(clock())
    assert runner._collision_outcomes["hover"]["target_reached"] is False
    assert any(e["type"] == "hover_contact" for e in runner.events)


@pytest.mark.parametrize("change,match", [("debug", "not qualified"), ("scene", "identities differ"),
                                        ("hash", "hash mismatch"), ("start", "initial sphere")])
def test_runtime_refuses_unqualified_stale_or_blocked_proxy(tmp_path, change, match):
    spec = proxy_spec(tmp_path, qualified=change != "debug")
    if change == "scene":
        (tmp_path/"stage.glb").write_bytes(b"changed stage")
    elif change == "hash":
        spec.collision_config["proxy_sha256"] = "0"*64
    elif change == "start":
        spec.start_pose = [1., 0., 0., 0., 0.]
    runner = RealtimeEpisodeRunner(spec, CollisionSim(), tmp_path/"reject")
    with pytest.raises(ValueError, match=match):
        runner._prepare_collision()


def test_takeoff_receipt_reports_actual_clipped_height(tmp_path):
    from activebench.realtime_takeoff import TakeoffAuthority, TakeoffPath
    runner, clock, sim = manual_runner(tmp_path, wall=False)
    runner.collider = FrozenVoxelCollider(np.concatenate([
        np.full((30, 14, 30), FREE, np.uint8), np.full((30, 16, 30), OCCUPIED, np.uint8)], axis=1),
        [-1., -1., -1.], .1)
    runner.spec.max_sim_time = 22.
    runner.deadline = runner.epoch+22.
    profile = "vertical_cycle_040_020_4s_cw_v1"
    path = TakeoffPath(runner.pose, profile)
    runner.takeoff = TakeoffAuthority(trajectory_id="t", command_id="c", start_monotonic_s=clock(),
        goal_monotonic_s=clock()+21., lease_end_monotonic_s=clock()+22., source_sequence=0, profile=profile)
    runner.segments = [_Segment(0., 21., 21., path, "c")]
    runner.active = dict(command_id="c", trajectory_id="t", valid_until_monotonic_s=clock()+22.,
        nominal_end_monotonic_s=clock()+21., end_monotonic_s=clock()+21., remaining=[], capture_each=False)
    clock.sleep(21.)
    runner._advance(clock())
    receipt = next(e for e in runner.events if e["type"] == "takeoff_motion_terminal")
    assert receipt["status"] == "truncated" and receipt["reason"] == "partial_collision"
    assert receipt["executed_height_m"] == pytest.approx(.244999, abs=2e-6)
    assert receipt["nominal_height_m"] == pytest.approx(.2)
    assert runner.path_length == pytest.approx(.244999, abs=2e-6)


def test_truncated_full_rotation_still_counts_as_executed_motion():
    from activebench.realtime_takeoff import TakeoffPath
    from activebench.realtime_scan import ScanPath
    start = CameraPose.from_xyz_yaw_pitch([0.,0.,0.])
    for original in (TakeoffPath(start, 'takeoff_020m_4s_v1'), ScanPath(start)):
        path = TruncatedPath(original, 0.)
        assert np.allclose(path.pose_at(0.).rotation_matrix(), path.pose_at(1.).rotation_matrix())
        assert path.moves_between(0., 1.)
        assert path.distance_between(0., 1.) == 0.
