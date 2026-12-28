"""Continuous flight: anchored commands while moving and timed trajectories."""
import pytest

from activebench.api import AgentAction
from activebench.realtime_protocol import RealtimeConfig, action_rejection
from activebench.realtime_selection import FreshAnchorSelector
from platform_fixture import run
from test_pose_source_age import publication, request, selection_context


def test_default_policy_is_stationary_and_unknown_rejected():
    assert RealtimeConfig().anchor_motion_policy == 'stationary'
    with pytest.raises(ValueError, match='anchor_motion_policy'):
        RealtimeConfig(anchor_motion_policy='rebase')


def test_anchored_policy_only_removes_motion_gate():
    def reject(config, **overrides):
        arguments = dict(now=105.2, created_at=105.1, epoch=100., deadline=120., motion_generation=3, config=config)
        arguments.update(overrides)
        return action_rejection(dict(request(), reference_time_s=4.), **arguments)
    stationary, anchored = RealtimeConfig(), RealtimeConfig(anchor_motion_policy='anchored')
    assert reject(stationary, motion_generation=4) == 'anchor_motion_invalidated'
    assert reject(anchored, motion_generation=4) is None
    assert reject(anchored, now=107.2, motion_generation=4) == 'action_expired'
    assert reject(anchored, now=106.5, created_at=106.4, motion_generation=4) == 'source_age_exceeded'
    assert reject(anchored, now=120., motion_generation=4) == 'deadline_before_submission'


def test_selector_keeps_moved_anchor_only_when_anchored():
    pub = publication(stamp=4.)
    context = dict(selection_context(pub), motion_generation=9)
    assert FreshAnchorSelector.rejection(pub, **context) == 'motion_generation'
    assert FreshAnchorSelector.rejection(pub, **context, anchor_motion_policy='anchored') is None


def test_moving_commands_resolve_in_anchor_frame_without_rebasing(tmp_path):
    manifest, worker, sim, _ = run(tmp_path,
        actions=[AgentAction.move_rel([1, 0, 0]), AgentAction.move_rel([1, 0, 0]), AgentAction.done()],
        latencies=[.1, .2, .2], runtime=dict(scheduling="overlap", anchor_motion_policy='anchored'), max_captures=3)
    first, second, _ = manifest["actions"]
    assert not first["discarded"] and not second["discarded"]
    assert second["anchor_motion_generations"] > 0 and second["anchor_displacement_m_evaluator_only"] > 0
    anchor_x = next(c["pose"][0] for c in manifest["captures"] if c["request_id"] == second["request_id"])
    assert 0 < anchor_x < 1
    target = second["resolved_action"]["target"]
    # The second offset is applied to the anchor camera pose, not the pose at admission.
    assert target[0] == pytest.approx(anchor_x + 1)
    assert all(obs.pose is None for obs in worker.observations)


def test_times_round_trip_and_validation():
    from activebench.common.camera import CameraPose
    wps = [CameraPose.from_xyz_yaw_pitch([0, 0, z], yaw=0., pitch=0.) for z in (.1, .2)]
    action = AgentAction.trajectory(wps, capture_mode="last", frame="camera", times=[.5, 1.])
    assert AgentAction.from_dict(action.to_dict()).to_dict() == action.to_dict()
    assert "times" not in AgentAction.trajectory(wps).to_dict()
    for bad in ([.5], [0., 1.], [1., .5], [.5, float('nan')]):
        with pytest.raises(ValueError, match='times'):
            AgentAction.trajectory(wps, times=bad)


def test_timed_legs_follow_given_durations_and_respect_limits(tmp_path):
    from activebench.common.camera import CameraPose
    wps = [CameraPose.from_xyz_yaw_pitch([0, 0, z], yaw=0., pitch=0.) for z in (.2, .4)]
    slow = AgentAction.trajectory(wps, capture_mode="last", frame="camera", times=[.4, 1.2])
    manifest, _, sim, _ = run(tmp_path / 'slow', actions=[slow, AgentAction.done()], latencies=[.1, 1.6])
    assert not manifest["actions"][0]["discarded"]
    first = manifest["actions"][0]["execution_time_s"]
    z = {round(stamp - first, 2): abs(pose[2]) for stamp, pose, _ in sim.observed if stamp >= first}
    # 0.2 m in 0.4 s, then 0.2 m in 0.8 s (speed limit is 1 m/s in the fixture).
    assert z[.2] == pytest.approx(.1, abs=1e-6) and z[.8] == pytest.approx(.3, abs=1e-6)
    fast = AgentAction.trajectory(wps, capture_mode="last", frame="camera", times=[.1, .2])
    manifest, _, sim, _ = run(tmp_path / 'fast', actions=[fast, AgentAction.done()], latencies=[.1, .6])
    first = manifest["actions"][0]["execution_time_s"]
    z = {round(stamp - first, 2): abs(pose[2]) for stamp, pose, _ in sim.observed if stamp >= first}
    # Slowed to the 1 m/s fixture limit: 0.2 m legs take 0.2 s each, not 0.1 s.
    assert z[.1] == pytest.approx(.1, abs=1e-6) and z[.3] == pytest.approx(.3, abs=1e-6)



@pytest.mark.parametrize('later,expected', [(AgentAction.keep(), .3), (AgentAction.hover(.037), None)])
def test_continue_keeps_the_current_command(tmp_path, later, expected):
    from test_periodic_endpoint_capture import Streaming
    from activebench.realtime_runner import run_realtime_episode
    from platform_fixture import Clock, Sim, specification

    class Replies(Streaming):
        def submit_act(self, observation, request):
            super().submit_act(observation, request)
            if len(self.requests) > 1:
                self.pending['action'] = later.to_dict()
    clock = Clock(); sim = Sim(clock)
    spec = specification(scheduling='overlap', decision_hz=20., anchor_motion_policy='anchored')
    spec.max_sim_time, spec.max_captures = 1., 100000
    manifest = run_realtime_episode(spec, Replies(clock, periodic=False, action=AgentAction.move_rel([.3, 0, 0])),
                                    tmp_path, sim, clock=clock, sleep=clock.sleep)
    path = manifest['clock']['path_length_m']
    assert path == pytest.approx(expected) if expected is not None else path < .3
