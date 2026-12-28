"""v4 hard pitch saturation: real fake-clock execution, continuous plans, and historical controls (CPU only)."""
import itertools
import json
import math
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from activebench.api import AgentAction, MethodInfo, resolve_action_frame
from activebench.common.camera import CameraPose
from activebench.motion_dynamics import (MODEL, MODEL_V2, MODEL_V3, MODEL_V4, Leg, MotionDynamics,
    PitchBoundsError, audit_segments, plan_items, require_pitch_path)
from activebench.motion_execution import begin_profile, stop_now
from activebench.realtime_runner import RealtimeEpisodeRunner, run_realtime_episode
from activebench.realtime_takeoff import TakeoffPath, PITCH_EXCITATION_PROFILE_ID
from activebench.runner import SegmentPath
from platform_fixture import Clock
from test_collision_runtime import CollisionSim, EndpointTransport, proxy_spec

P = CameraPose.from_xyz_yaw_pitch
BOUNDS = (-.45, .35)


def spec_for(folder, model=MODEL_V4, *, seconds=8.):
    spec = proxy_spec(folder, wall=False)
    spec.max_sim_time, spec.max_captures = seconds, 1000
    spec.motion.speed, spec.motion.pitch_range = .5, BOUNDS
    spec.motion_dynamics = MotionDynamics(model=model)
    spec.collision_response, spec.collision_lookahead_s = 'lookahead_stop_v1', 1.
    spec.collision_reaction_s, spec.collision_brake_decel_m_s2 = .3, 5.
    return spec


def run_actions(folder, actions, model=MODEL_V4, seconds=8.):
    spec = spec_for(folder, model, seconds=seconds)
    clock, sim = Clock(), CollisionSim()
    transport = EndpointTransport(clock, itertools.chain(actions, itertools.repeat(AgentAction.hover(.2))),
        itertools.repeat(0.), info=MethodInfo('fixture', pose_access='gt'))
    m = run_realtime_episode(spec, transport, folder/'episode', sim, clock=clock, sleep=clock.sleep)
    events = json.loads((folder/'episode/runtime-events.json').read_text())['events']
    return m, transport, events


@pytest.mark.parametrize('target_pitch,bound', [(1.2, BOUNDS[1]), (-1.2, BOUNDS[0])])
def test_saturation_executes_real_effective_endpoint_without_mutating_request(tmp_path, target_pitch, bound):
    action = AgentAction.move_to(P([.3, 0., 0.], yaw=.2, pitch=target_pitch))
    original = action.to_dict()
    m, transport, events = run_actions(tmp_path, [action])
    assert m['failure'] is None
    assert action.to_dict() == original
    receipt = next(x for x in events if x['type'] == 'pitch_targets_effective')
    assert receipt['requested_targets'][0][-1] == target_pitch
    assert receipt['effective_targets'][0][-1] == bound
    assert transport.observations[1].pose.pitch == pytest.approx(bound)
    assert transport.observations[1].pose.position == pytest.approx([.3, 0., 0.])
    completed = next(x for x in events if x['type'] == 'command_completed'
                     and x.get('command_id') == receipt['command_id'])
    assert completed['effective_target_reached'] is True and completed['requested_target_reached'] is False
    assert completed['target_scope'] == 'effective_execution_target'
    audit = m['runtime']['motion_dynamics']['audit']
    assert audit['violations'] == [] and audit['maxima']['pitch_range_excess_rad'] < 1e-9


@pytest.mark.parametrize('model', [MODEL_V2, MODEL_V3])
def test_old_models_still_execute_warn_only_out_of_range_targets(tmp_path, model):
    m, transport, events = run_actions(tmp_path, [AgentAction.move_to(P([.3, 0., 0.], pitch=.7))], model)
    assert m['failure'] is None
    assert transport.observations[1].pose.pitch == pytest.approx(.7)
    audit = m['runtime']['motion_dynamics']['audit']
    assert audit['maxima']['pitch_range_excess_rad'] > .3 and audit['violations'] == []
    assert not any(x['type'] == 'pitch_targets_effective' for x in events)
    assert MODEL == MODEL_V2


def manual(folder):
    spec = spec_for(folder, seconds=40.)
    clock = Clock()
    runner = RealtimeEpisodeRunner(spec, CollisionSim(), folder/'manual', clock=clock, sleep=clock.sleep)
    runner._prepare_collision()
    runner.epoch, runner.deadline = clock(), clock()+spec.max_sim_time
    runner.capabilities, runner.streaming = {}, True
    runner._feedback = lambda *args, **kwargs: None
    return runner, clock


def advance(runner, clock, duration, step=.01):
    for _ in range(round(duration/step)):
        clock.sleep(step)
        runner._advance(clock())


def commit(runner, clock, action, name):
    envelope = SimpleNamespace(command_id=name, created_monotonic_s=clock(), valid_until_monotonic_s=runner.deadline)
    envelope.to_dict = lambda: {'command_id': name}
    request = dict(request_id=name, anchor_id='original-anchor', reference_time_s=0., state_ref=None)
    # Isolate numeric execution here; the full transport tests above exercise real request validation.
    with patch('activebench.realtime_runner.action_rejection', return_value=None):
        reason, _ = runner._commit(action, envelope, request, clock())
    assert reason is None


def test_moving_handover_and_hover_stop_remain_inside_bounds_without_rate_jumps(tmp_path):
    runner, clock = manual(tmp_path)
    commit(runner, clock, AgentAction.move_to(P([1., 0., 0.], pitch=2.)), 'outward')
    advance(runner, clock, .55)
    commit(runner, clock, AgentAction.move_to(P([1.2, 0., 0.], pitch=-2.)), 'reverse')
    advance(runner, clock, .25)
    stop_now(runner, 'cancel', reason='cancel_stops')
    advance(runner, clock, 5.)
    audit = audit_segments(runner.segments, runner.dynamics, runner.spec.motion, runner.elapsed)
    assert audit['violations'] == []
    assert audit['maxima']['pitch_range_excess_rad'] <= 1e-9
    assert runner._dyn_stats['cancel_stops'] > 0


def test_repeated_saturated_noop_commands_take_real_time(tmp_path):
    action = AgentAction.move_to(P([0., 0., 0.], pitch=2.))
    m, transport, _ = run_actions(tmp_path, itertools.repeat(action), seconds=5.)
    assert m['failure'] is None and m['clock']['final_sim_time'] == 5.
    assert 2 < len(transport.requests) < 50
    assert m['runtime']['motion_dynamics']['audit']['violations'] == []


def test_timed_capture_all_preserves_duplicate_saturated_waypoints(tmp_path):
    points = [P([.1, 0., 0.], pitch=2.), P([.1, 0., 0.], pitch=2.), P([.2, 0., 0.], pitch=-2.)]
    action = AgentAction.trajectory(points, capture_mode='all', times=[2., 4., 6.])
    original = action.to_dict()
    m, _, events = run_actions(tmp_path, [action], seconds=9.)
    assert m['failure'] is None and action.to_dict() == original
    receipt = next(x for x in events if x['type'] == 'pitch_targets_effective')
    reached = [x for x in events if x['type'] == 'waypoint_reached' and x.get('command_id') == receipt['command_id']]
    assert len(reached) == 3
    assert reached[-1]['boundary_time_s'] >= 6. - 1e-9
    assert m['runtime']['motion_dynamics']['audit']['violations'] == []


def test_initial_pitch_and_illegal_named_profile_fail_closed(tmp_path):
    spec = spec_for(tmp_path)
    spec.start_pose = [0., 0., 0., 0., .8]
    clock = Clock()
    with pytest.raises(PitchBoundsError, match='initial'):
        RealtimeEpisodeRunner(spec, CollisionSim(), tmp_path/'bad', clock=clock, sleep=clock.sleep)
    spec.start_pose = [0., 0., 0., 0., .34]
    runner = RealtimeEpisodeRunner(spec, CollisionSim(), tmp_path/'manual', clock=clock, sleep=clock.sleep)
    runner.epoch, runner.deadline = clock(), clock()+40.
    with pytest.raises(PitchBoundsError):
        begin_profile(runner, 'profile', lambda pose:(TakeoffPath(pose, PITCH_EXCITATION_PROFILE_ID), 'profile'),21.,40.)


def test_valid_scan_and_profile_stop_envelopes_are_certified(tmp_path):
    from activebench.realtime_scan import ScanPath
    from activebench.realtime_takeoff import get_profile
    runner, clock = manual(tmp_path)
    begin_profile(runner, 'scan', lambda pose:(ScanPath(pose), 'rotation'), 6., 2.)
    advance(runner, clock, 4.)
    assert audit_segments(runner.segments, runner.dynamics, runner.spec.motion, runner.elapsed)['violations'] == []
    profile = get_profile(PITCH_EXCITATION_PROFILE_ID)
    valid = TakeoffPath(P([0., 0., 0.]), profile.profile_id)
    require_pitch_path(valid, runner.dynamics, runner.spec.motion)


def test_hard_audit_does_not_excuse_out_of_bounds_command_envelope(tmp_path):
    runner, clock = manual(tmp_path)
    v3 = MotionDynamics(model=MODEL_V3)
    items, _ = plan_items([Leg(SegmentPath(runner.pose, P([.2, 0., 0.], pitch=.8)), 2.)], v3, runner.spec.motion)
    from activebench.realtime_runner import _Segment
    segments, t = [], 0.
    for _, path, duration in items:
        segments.append(_Segment(t,t+duration,duration,path,'historical-invalid'))
        t += duration
    audit = audit_segments(segments, runner.dynamics, runner.spec.motion, t)
    assert any(x['quantity'] == 'pitch_range_excess_rad' for x in audit['violations'])
    with pytest.raises(PitchBoundsError):
        require_pitch_path(items[0][1], runner.dynamics, runner.spec.motion)


def test_actual_endpoint_receipt_does_not_claim_truncated_effective_target_reached(tmp_path):
    runner, clock = manual(tmp_path)
    commit(runner, clock, AgentAction.move_to(P([1.5, 0., 0.], pitch=2.)), 'target')
    command = runner.active
    advance(runner, clock, .4)
    # A terminal cut before either endpoint: receipt must inspect the actual path, not the saturation flag.
    command['end_monotonic_s'] = runner.epoch + runner.elapsed
    receipt = runner._execution_target_receipt(command)
    assert receipt['requested_target_reached'] is False
    assert receipt['effective_target_reached'] is False


def test_v4_raw_audit_includes_constant_dwell_and_nominal_profile(tmp_path):
    runner, _ = manual(tmp_path)
    from activebench.realtime_runner import _Segment
    # Independent raw audit of a deliberately invalid historical hold, without command-envelope widening.
    bad = P([0., 0., 0.], pitch=.8)
    segment = _Segment(0.,1.,1.,SegmentPath(bad,bad),'bad-hold')
    audit = audit_segments([segment], runner.dynamics, runner.spec.motion, 1.)
    assert any(x['quantity'] == 'pitch_range_excess_rad' for x in audit['violations'])


@pytest.mark.parametrize('capture_mode', ['last', 'all'])
def test_full_trajectory_terminal_compares_actual_requested_and_effective_targets(tmp_path, capture_mode):
    action = AgentAction.trajectory([P([.1, 0., 0.], pitch=1.), P([.3, 0., 0.], pitch=2.)],
                                    capture_mode=capture_mode)
    m, transport, events = run_actions(tmp_path, [action])
    assert m['failure'] is None
    saturation = next(x for x in events if x['type'] == 'pitch_targets_effective')
    terminal = [x for x in events if x['type'] == 'command_completed'
                and x.get('command_id') == saturation['command_id']]
    assert len(terminal) == 1
    assert terminal[0]['requested_target_reached'] is False
    assert terminal[0]['effective_target_reached'] is True
    assert transport.observations[1].pose.pitch == pytest.approx(BOUNDS[1])
    # The extra target comparisons are evaluator-only, not additional native observation feedback.
    feedback = transport.observations[1].action_feedback or {}
    assert not {'target_scope', 'requested_target_reached', 'effective_target_reached',
                'actual_endpoint_evaluator_only'} & set(feedback)


def test_ttl_stop_during_saturated_angular_motion_is_continuous_and_truthful(tmp_path):
    spec = spec_for(tmp_path, seconds=3.)
    spec.realtime['action_ttl_s'] = .3
    clock, sim = Clock(), CollisionSim()
    action = AgentAction.move_to(P([.4, 0., 0.], pitch=2.))
    transport = EndpointTransport(clock, itertools.chain([action], itertools.repeat(AgentAction.hover(.2))),
        itertools.repeat(0.), info=MethodInfo('fixture', pose_access='gt'))
    with pytest.raises(RuntimeError, match='action_expired_before_endpoint'):
        run_realtime_episode(spec, transport, tmp_path/'episode', sim, clock=clock, sleep=clock.sleep)
    m = json.loads((tmp_path/'episode/manifest.json').read_text())
    assert m['failure'] is not None  # A missed endpoint remains failed even though the physical stop is legal.
    events = json.loads((tmp_path/'episode/runtime-events.json').read_text())['events']
    audit = m['runtime']['motion_dynamics']['audit']
    assert audit['violations'] == [] and audit['maxima']['pitch_range_excess_rad'] <= 1e-9
    assert m['runtime']['motion_dynamics']['statistics']['expiry_stops'] > 0
    terminal = next(x for x in events if x['type'] == 'command_expired' and x.get('target_scope'))
    assert terminal['requested_target_reached'] is False
    assert terminal['effective_target_reached'] is False
    assert abs(terminal['actual_endpoint_evaluator_only'][-1]) < BOUNDS[1]


def test_physical_terminal_branch_keeps_effective_target_receipt(tmp_path):
    """Physical-authority completion can set terminal_sent before endpoint publication; it must retain comparisons."""
    from activebench.realtime_scan import ScanAuthority
    runner, clock = manual(tmp_path)
    commit(runner, clock, AgentAction.move_to(P([.3, 0., 0.], pitch=2.)), 'physical')
    # Exercise the shared physical-authority terminal path with genuine executed angular/translation segments.
    # Real scans carry no saturated target; this explicit metadata fixture catches dropping future authority targets.
    runner.scan = ScanAuthority('fixture-scan', 'physical', runner.epoch, runner.deadline, runner.deadline, 0)
    runner.active['scan_id'] = 'fixture-scan'
    advance(runner, clock, 4.)
    terminal = next(x for x in runner.events if x['type'] == 'command_completed' and x['command_id'] == 'physical')
    assert terminal['receipt_scope'] == 'physical_goal'
    assert terminal['requested_target_reached'] is False and terminal['effective_target_reached'] is True
    assert runner._continuation['terminal_sent'] is True


# ---- constant-rate executor with pitch_enforcement saturate_v1 (the campaign default since 2026-11-10) ----
def constant_rate_spec(folder, enforcement='saturate_v1', *, seconds=8.):
    spec = proxy_spec(folder, wall=False)
    spec.max_sim_time, spec.max_captures = seconds, 1000
    spec.motion.speed, spec.motion.pitch_range = .5, BOUNDS
    spec.motion.pitch_enforcement = enforcement
    assert spec.motion_dynamics is None
    spec.collision_response = 'reject_whole_action_v1'
    return spec


def run_constant_rate(folder, actions, enforcement='saturate_v1'):
    spec = constant_rate_spec(folder, enforcement)
    clock, sim = Clock(), CollisionSim()
    transport = EndpointTransport(clock, itertools.chain(actions, itertools.repeat(AgentAction.hover(.2))),
        itertools.repeat(0.), info=MethodInfo('fixture', pose_access='gt'))
    m = run_realtime_episode(spec, transport, folder/'episode', sim, clock=clock, sleep=clock.sleep)
    events = json.loads((folder/'episode/runtime-events.json').read_text())['events']
    return m, transport, events


@pytest.mark.parametrize('target_pitch,bound', [(1.2, BOUNDS[1]), (-1.2, BOUNDS[0])])
def test_constant_rate_saturation_executes_to_the_bound_for_every_method(tmp_path, target_pitch, bound):
    action = AgentAction.move_to(P([.3, 0., 0.], yaw=.2, pitch=target_pitch))
    original = action.to_dict()
    m, transport, events = run_constant_rate(tmp_path, [action])
    assert m['failure'] is None and 'motion_dynamics' not in m['runtime']
    assert action.to_dict() == original                               # the method's action is never mutated
    assert any(x['type'] == 'attitude_limit_exceeded' for x in events)   # still reported
    receipt = next(x for x in events if x['type'] == 'pitch_targets_effective')
    assert receipt['policy'] == 'absolute_target_pitch_saturation_v1' and receipt['saturated_indices'] == [0]
    assert receipt['requested_targets'][0][-1] == target_pitch and receipt['effective_targets'][0][-1] == bound
    assert transport.observations[1].pose.pitch == pytest.approx(bound)
    assert transport.observations[1].pose.position == pytest.approx([.3, 0., 0.])     # translation and yaw unchanged
    assert transport.observations[1].pose.yaw == pytest.approx(.2)
    assert m['runtime']['pitch_enforcement'] == dict(declared='saturate_v1', policy='absolute_target_pitch_saturation_v1',
                                                     pitch_range_rad=list(BOUNDS))
    from activebench.eval.benchmark_metrics import attitude_enforcement_mode
    assert attitude_enforcement_mode(m) == 'target_saturation_v1'
    executed = [o.pose.pitch for o in transport.observations]
    assert min(executed) >= BOUNDS[0] - 1e-9 and max(executed) <= BOUNDS[1] + 1e-9


def test_constant_rate_without_the_declaration_stays_warn_only(tmp_path):
    action = AgentAction.move_to(P([.3, 0., 0.], yaw=.2, pitch=1.2))
    m, transport, events = run_constant_rate(tmp_path, [action], enforcement='warn_only')
    assert m['failure'] is None and 'pitch_enforcement' not in m['runtime']
    assert not any(x['type'] == 'pitch_targets_effective' for x in events)
    assert transport.observations[1].pose.pitch == pytest.approx(1.2)                # historical behaviour kept
    from activebench.eval.benchmark_metrics import attitude_enforcement_mode
    assert attitude_enforcement_mode(m) == 'warn_only'


def test_in_range_targets_are_untouched_under_saturation(tmp_path):
    action = AgentAction.move_to(P([.3, 0., 0.], yaw=.2, pitch=.2))
    m, transport, events = run_constant_rate(tmp_path, [action])
    receipt = next(x for x in events if x['type'] == 'pitch_targets_effective')
    assert receipt['saturated_indices'] == [] and receipt['requested_targets'] == receipt['effective_targets']
    assert transport.observations[1].pose.pitch == pytest.approx(.2)
    assert not any(x['type'] == 'attitude_limit_exceeded' for x in events)


def test_pitch_enforcement_declaration_is_validated():
    from activebench.episode import AgentMotionModel
    with pytest.raises(ValueError, match='requires a declared pitch range'):
        AgentMotionModel(pitch_enforcement='saturate_v1')
    with pytest.raises(ValueError, match='warn_only or saturate_v1'):
        AgentMotionModel(pitch_range=BOUNDS, pitch_enforcement='clip')
    assert AgentMotionModel(pitch_range=BOUNDS).pitch_enforcement == 'warn_only'


def test_editor_import_of_a_saturating_episode_keeps_the_constant_rate_executor(tmp_path):
    from pathlib import Path
    import yaml
    from campaign_editor.backends.activebench.document import (DYNAMICS_CONSTRAINTS, compile_scene, import_project,
                                                                validate_project)
    episode = Path(__file__).resolve().parents[2] / 'scenes/apartment_1/episodes/apartment_1__d0__s0.yaml'
    raw = yaml.safe_load(episode.read_text())
    assert raw['motion']['pitch_enforcement'] == 'saturate_v1' and 'dynamics' not in raw['motion']
    project = import_project(episode)['project']
    scene = project['scenes'][0]
    assert not DYNAMICS_CONSTRAINTS & set(scene['constraints'])      # no v2 defaults over a saturating episode
    config = compile_scene(project, scene['id'], 'd0', tmp_path / 'd0')
    assert 'dynamics' not in config['motion'] and config['motion']['pitch_enforcement'] == 'saturate_v1'
    assert config['episode']['collision_response'] == 'reject_whole_action_v1'
    scene['constraints'].update(max_acceleration_m_s2=5.0, max_jerk_m_s3=10.0, control_delay_s=0.1,
        max_yaw_acceleration_deg_s2=30.0, max_pitch_acceleration_deg_s2=30.0, corner_max_deviation_m=0.03,
        corner_max_cut_distance_m=0.5, corner_max_deflection_deg=60.0, corner_geometric_budget_fraction=0.5)
    with pytest.raises(ValueError, match='saturate_v1 runs on the constant-rate executor'):
        validate_project(project)


def test_episode_refuses_saturation_with_dynamics_other_than_v4(tmp_path):
    spec = constant_rate_spec(tmp_path)
    for model in (MODEL_V2, MODEL_V3):
        spec.motion_dynamics = MotionDynamics(model=model)
        spec.collision_response = 'lookahead_stop_v1'
        with pytest.raises(ValueError, match='needs jerk_limited_bspline_v4'):
            spec.__post_init__()
