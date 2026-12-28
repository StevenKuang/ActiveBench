"""CPU proposal oracle/refusal contracts; no Habitat or native backend."""
import itertools

import pytest

from activebench.api import AgentAction, MethodInfo
from activebench.collision_motion import preflight_proposal, proposal_statistics
from activebench.common.camera import CameraPose
from activebench.realtime_runner import run_realtime_episode
from activebench.runner import SegmentPath
from test_collision_runtime import proxy_spec, manual_runner, CollisionSim, EndpointTransport
from platform_fixture import Clock


def test_both_flags_late_waypoint_and_once(tmp_path):
    runner, clock, sim = manual_runner(tmp_path)
    runner.spec.collision_response = 'reject_whole_action_v1'
    sim.obstacles = lambda a, b: [dict(id='actor', bounds_start=[[1.3,-.1,-.1],[1.4,.1,.1]],
                                     bounds_end=[[1.3,-.1,-.1],[1.4,.1,.1]])]
    mid = CameraPose.from_xyz_yaw_pitch([.3,0,0])
    goal = CameraPose.from_xyz_yaw_pitch([1.6,0,0], yaw=1.)
    legs = [(SegmentPath(runner.pose, mid), 1.), (SegmentPath(mid, goal), 2.)]
    assert preflight_proposal(runner, 'c', legs)
    assert preflight_proposal(runner, 'c', legs)
    row = runner._collision_proposals['c']
    assert row['static_collision'] and row['dynamic_collision']
    assert row['end_time_s'] == 3.
    assert not runner.segments and runner.pose.position[0] == 0
    counts = proposal_statistics(runner)
    assert counts['tested_proposals'] == counts['both_collision_actions'] == 1
    assert len([e for e in runner.events if e['type'] == 'collision_proposal_evaluated']) == 1


def test_refusal_blocking_method_gets_next_observation_and_time_continues(tmp_path):
    spec = proxy_spec(tmp_path)
    spec.collision_response = 'reject_whole_action_v1'
    spec.max_captures = 100
    clock, sim = Clock(), CollisionSim()
    action = AgentAction.move_to(CameraPose.from_xyz_yaw_pitch([1.5,0,0], yaw=1.))
    transport = EndpointTransport(clock, itertools.chain([action], itertools.repeat(AgentAction.hover(.2))),
        itertools.repeat(0.), info=MethodInfo('fixture', pose_access='gt'))
    result = run_realtime_episode(spec, transport, tmp_path/'episode', sim, clock=clock, sleep=clock.sleep)
    assert result['failure'] is None
    assert len(transport.observations) >= 2
    second = transport.observations[1]
    assert second.action_feedback['status'] == 'rejected'
    assert second.pose.position[0] == 0 and second.pose.yaw == 0
    assert result['clock']['final_sim_time'] == spec.max_sim_time
    assert sim.scene_updates[-1] == spec.max_sim_time
    assert result['collision_proposals']['static_collision_actions'] == 1
    assert not {'static_collision','dynamic_collision'} & set(second.action_feedback)


def test_policy_validation_and_unknown_separate(tmp_path):
    spec = proxy_spec(tmp_path)
    spec.collision_response = 'reject_whole_action_v1'
    spec.__post_init__()
    spec.collision = 'none'
    with pytest.raises(ValueError, match='requires swept3d'):
        spec.__post_init__()
    (tmp_path/'unknown').mkdir()
    runner, _, _ = manual_runner(tmp_path/'unknown', wall=False)
    runner.spec.collision_response = 'reject_whole_action_v1'
    goal = CameraPose.from_xyz_yaw_pitch([-3,0,0])
    assert preflight_proposal(runner, 'outside', [(SegmentPath(runner.pose,goal),1.)])
    row = runner._collision_proposals['outside']
    assert row['unknown_or_outside'] and not row['static_collision']
    stats = proposal_statistics(runner)
    assert stats['any_collision_actions'] == 0 and stats['rejected_actions'] == 1


def test_effective_timing_full_horizon_even_past_deadline(tmp_path):
    spec = proxy_spec(tmp_path, wall=False)
    spec.collision_response = 'reject_whole_action_v1'
    spec.max_captures = 100
    clock, sim = Clock(), CollisionSim()
    # Actor appears only beyond the episode deadline. Full nominal proposal
    # checking must still reject instead of testing only the executable prefix.
    sim.obstacles = lambda a, b: ([dict(id='late', bounds_start=[[.8,-.1,-.1],[1.2,.1,.1]],
        bounds_end=[[.8,-.1,-.1],[1.2,.1,.1]])] if b > 3 else [])
    action = AgentAction.trajectory([CameraPose.from_xyz_yaw_pitch([1.,0,0])], times=[5.])
    transport = EndpointTransport(clock, itertools.chain([action], itertools.repeat(AgentAction.hover(.2))),
        itertools.repeat(0.), info=MethodInfo('fixture', pose_access='gt'))
    result = run_realtime_episode(spec, transport, tmp_path/'episode', sim, clock=clock, sleep=clock.sleep)
    row = result['collision_proposals']['proposals'][0]
    assert row['nominal_duration_s'] == pytest.approx(5.)
    assert row['end_time_s'] > spec.max_sim_time
    assert row['dynamic_collision'] and not row['static_collision']
    assert transport.observations[1].pose.position[0] == 0


def test_recorded_human_forecast_horizon_refuses_without_hiding_other_errors(tmp_path):
    import numpy as np
    from activebench.humans import RecordedHumanTimeUnavailable, RecordedHumanTrajectory

    runner, clock, sim = manual_runner(tmp_path)
    runner.spec.collision_response = 'reject_whole_action_v1'
    clock.sleep(2.9)
    runner.elapsed = clock()-runner.epoch
    trajectory = RecordedHumanTrajectory.__new__(RecordedHumanTrajectory)
    trajectory.data = (np.array([0., 3.]), np.zeros((2, 1, 3)), np.zeros((2, 1)),
                       np.zeros((2, 1)), {})
    trajectory.index = 0
    trajectory.state_at(3.)
    trajectory.state_at(3.+5e-8)  # Preserve the existing boundary tolerance.
    with pytest.raises(RecordedHumanTimeUnavailable, match='outside human recording'):
        trajectory.state_at(3.2)
    with pytest.raises(ValueError) as invalid_time:
        trajectory.state_at(float('nan'))
    assert type(invalid_time.value) is ValueError
    calls = []
    def recorded_obstacles(left, right):
        calls.append((left, right))
        trajectory.pose_at(left)
        trajectory.pose_at(right)
        return []
    sim.obstacles = recorded_obstacles
    goal = CameraPose.from_xyz_yaw_pitch([1.5, 0., 0.])
    legs = [(SegmentPath(runner.pose, runner.pose), .2), (SegmentPath(runner.pose, goal), 1.)]
    assert preflight_proposal(runner, 'recorded', legs)
    row = runner._collision_proposals['recorded']
    assert row['blocked'] and row['operational_refusal'] == 'dynamic_forecast_unavailable'
    assert row['dynamic_collision'] is False and row['dynamic_collision_status'] == 'unavailable'
    assert row['dynamic_forecast']['requested_interval_s'] == pytest.approx([2.9, 3.2])
    assert row['dynamic_forecast']['recording_interval_s'] == [0., 3.]
    assert row['dynamic_forecast']['requested_time_s'] == pytest.approx(3.2)
    assert row['dynamic_forecast']['status'] == 'unavailable'
    assert row['nominal_duration_s'] == pytest.approx(1.2) and row['end_time_s'] == pytest.approx(4.1)
    assert row['horizon'] == 'full_effective_nominal_action_not_ttl_clipped'
    assert len(calls) == 1 and row['operations']['static_sweeps'] == 2
    assert row['static_collision']  # The later nominal leg still receives its full static check.
    assert not runner.segments and runner.pose.position[0] == 0
    assert goal.as_list() == legs[-1][0].target.as_list()
    assert proposal_statistics(runner)['dynamic_forecast_unavailable_actions'] == 1
    def malformed_obstacles(left, right):
        raise ValueError('malformed collision geometry')
    sim.obstacles = malformed_obstacles
    with pytest.raises(ValueError, match='malformed collision geometry'):
        preflight_proposal(runner, 'malformed', legs)
    assert 'malformed' not in runner._collision_proposals


def test_simultaneous_static_dynamic_contact_keeps_both_flags(tmp_path):
    runner, _, sim = manual_runner(tmp_path)
    bounds = [[1.,-.5,-.5],[1.1,.5,.5]]
    result = runner.collider.sweep([0,0,0],[1.5,0,0],
        dynamic_obstacles=[dict(id='same', bounds_start=bounds, bounds_end=bounds)], classify=True)
    assert result['kind'] == 'static_occupied'
    assert result['static_collision'] and result['dynamic_collision']


@pytest.mark.parametrize('kind', ['scan', 'takeoff'])
def test_startup_preflight_rejects_before_authority_mutation(tmp_path, kind):
    import math
    from dataclasses import replace
    from types import SimpleNamespace
    from activebench.realtime_scan import ScanControlReply
    from activebench.realtime_takeoff import TakeoffControlReply
    runner, clock, sim = manual_runner(tmp_path, wall=False)
    runner.spec.collision_response = 'reject_whole_action_v1'
    runner.config = replace(runner.config, scheduling='overlap')
    runner.spec.motion.yaw_rate = math.pi/3
    runner.streaming = True
    runner.capabilities = {'continuous_scan_control_v1': True, 'continuous_takeoff_control_v1': True}
    request = dict(request_id='startup', anchor_id='anchor', reference_time_s=0., state_ref=None,
        submitted_monotonic_s=clock(), deadline_monotonic_s=runner.deadline, motion_generation=0)
    runner.pending = dict(request=request)
    runner.delivered_anchors['anchor'] = dict(anchor=SimpleNamespace(measurement_time_s=0., motion_generation=0), sequence=0)
    runner._feedback = lambda *a, **kw: None
    # Future occupancy intersects the startup hover or lift, not initial sphere.
    sim.obstacles = lambda a,b: ([dict(id='actor', bounds_start=[[-.1,-.1,-.1],[.1,.5,.1]],
        bounds_end=[[-.1,-.1,-.1],[.1,.5,.1]])] if b > .5 else [])
    reply = ScanControlReply.start('startup') if kind == 'scan' else TakeoffControlReply.start('startup')
    event = dict(request_id='startup', request=request, created_monotonic_s=clock(),
                 **{kind+'_control': reply.to_dict()})
    getattr(runner, '_'+kind+'_event')(event)
    assert runner.active is None and runner.scan is None and runner.takeoff is None
    assert not runner.segments
    assert len(runner._collision_proposals) == 1
    assert runner.events[-1]['reason'] == 'collision_proposal_refused'
    if kind == 'takeoff':  # refused before it started: another (smaller) profile may follow once
        assert runner.takeoff_attempted is False


def test_refusal_preserves_prior_authority_and_anchor(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import patch
    runner, clock, sim = manual_runner(tmp_path)
    runner.spec.collision_response = 'reject_whole_action_v1'
    runner._start_stage(dict(command_id='previous', valid_until_monotonic_s=runner.deadline,
        remaining=[], capture_each=False, stationary_duration=2.), clock())
    previous = runner.active
    goal = CameraPose.from_xyz_yaw_pitch([1.5,0,0], yaw=1.)
    action = AgentAction.move_to(goal)
    envelope = SimpleNamespace(command_id='new', created_monotonic_s=clock(), valid_until_monotonic_s=runner.deadline)
    request = dict(request_id='new')
    with patch('activebench.realtime_runner.action_rejection', return_value=None):
        reason, _ = runner._commit(action, envelope, request, clock())
    assert reason == 'collision_proposal_refused'
    assert runner.active is previous
    assert goal.as_list() == action.target.as_list()
    assert runner.pose.yaw == 0 and runner.pose.position[0] == 0


def _valid_request(runner, clock):
    return dict(request_id='timed', anchor_id='anchor', reference_time_s=0., state_ref=None,
                submitted_monotonic_s=clock(), deadline_monotonic_s=runner.deadline, motion_generation=0)


@pytest.mark.parametrize('expiry', [None, 'source', 'ttl', 'schedule'])
def test_preflight_cpu_time_envelope_and_real_age_validation(tmp_path, expiry):
    from dataclasses import replace
    from types import SimpleNamespace
    runner, clock, sim = manual_runner(tmp_path, wall=False)
    runner.spec.collision_response = 'reject_whole_action_v1'
    if expiry == 'source':
        runner.config = replace(runner.config, max_source_age_s=.1)
    if expiry == 'ttl':
        runner.config = replace(runner.config, action_ttl_s=.1)
    request = _valid_request(runner, clock)
    envelope = SimpleNamespace(command_id='timed', created_monotonic_s=clock(),
        valid_until_monotonic_s=min(clock()+runner.config.action_ttl_s, runner.deadline))
    calls = []
    def occupancy(left, right):
        calls.append((left,right))
        if len(calls) == 1:
            clock.sleep(.5 if expiry else .1)  # Actual CPU cost before a possible admission.
        # Occupancy is after the original .2s hover schedule, but before the
        # delayed .5s start. A nominal instant-only query would wrongly accept.
        return ([dict(id='shifted', bounds_start=[[-.1,-.1,-.1],[.1,.1,.1]],
                      bounds_end=[[-.1,-.1,-.1],[.1,.1,.1]])]
                if right >= .25 else [])
    sim.obstacles = occupancy
    reason, _ = runner._commit(AgentAction.hover(.2), envelope, request, clock())
    expected = {'source':'source_age_exceeded', 'ttl':'action_expired', None:'collision_proposal_refused', 'schedule':'preflight_schedule_expired'}[expiry]
    assert reason == expected
    assert runner.active is None and not runner.segments
    row = runner._collision_proposals['timed']
    assert row['admission_start_min_s'] == 0
    assert row['admission_start_max_s'] <= runner.deadline-runner.epoch
    if expiry == 'schedule':
        assert row['operational_refusal'] == 'preflight_schedule_expired'
        assert proposal_statistics(runner)['operational_refusal_actions'] == 1
    if expiry is None:
        assert row['dynamic_collision']
        assert row['admission_start_min_s'] <= .1 <= row['admission_start_max_s']
        assert row['dynamic_time_envelope_end_s'] == pytest.approx(.45)


def test_accepted_schedule_inside_bounded_envelope_after_cpu_cost(tmp_path):
    import json
    from activebench.realtime_protocol import ActionEnvelope
    runner, clock, sim = manual_runner(tmp_path, wall=False)
    runner.spec.collision_response = 'reject_whole_action_v1'
    request = _valid_request(runner, clock)
    action = AgentAction.move_to(CameraPose.from_xyz_yaw_pitch([.3,0,0]))
    envelope = ActionEnvelope(request['request_id'], 'accepted', request['anchor_id'], 0., clock(),
                              runner.deadline, json.dumps(action.to_dict()))
    calls = []
    def occupancy(left, right):
        calls.append((left,right))
        if len(calls) == 1:
            clock.sleep(.1)
        return []
    sim.obstacles = occupancy
    reason, admitted = runner._commit(action, envelope, request, clock())
    assert reason is None
    row = runner._collision_proposals['accepted']
    assert runner.segments[0].start == pytest.approx(.1)
    assert row['admission_start_min_s'] <= admitted-runner.epoch <= row['admission_start_max_s']
    assert row['admission_start_max_s'] == pytest.approx(.25)
    assert row['admission_uncertainty_bound_s'] == .25
    assert not row['blocked']


@pytest.mark.parametrize('motion,expected', [('crossing', True), ('reversal', True), ('orbit', False)])
def test_hierarchy_matches_control_leaves_for_interval_motion(tmp_path, motion, expected):
    import math
    import numpy as np
    from activebench.collision_motion import _dynamic_interval_collision
    runner, _, sim = manual_runner(tmp_path, wall=False)
    duration, hz = 10., 100
    path = SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([.5,0,0]))
    if motion == 'crossing':
        position = lambda t: np.array([.25, .5-.1*t, 0.])
        speed = .1
    elif motion == 'reversal':
        position = lambda t: np.array([.25, .5*(abs(t%4.-2.)-1.), 0.])
        speed = .5
    else:
        position = lambda t: np.array([.25, .5*math.sin(t), .5*math.cos(t)])
        speed = .5
    def envelope(left, right):
        # Same Lipschitz endpoint-chord padding invariant as Sim's rigid
        # interval proxy, including full orbits and waypoint reversals.
        padding = speed*(right-left)/2
        a, b = position(left), position(right)
        return [dict(id=motion, bounds_start=[(a-.05-padding).tolist(), (a+.05+padding).tolist()],
                     bounds_end=[(b-.05-padding).tolist(), (b+.05+padding).tolist()])]
    sim.obstacles = envelope
    boundaries = [index/hz for index in range(int(duration*hz)+1)]
    counts = lambda: dict(dynamic_queries=0, dynamic_sweeps=0, refined_intervals=0)
    hierarchy, leaves = counts(), counts()
    actual = _dynamic_interval_collision(runner, path, duration, 0., .25,
        boundaries, 0, len(boundaries)-1, hierarchy)
    reference = _dynamic_interval_collision(runner, path, duration, 0., .25,
        boundaries, 0, len(boundaries)-1, leaves, hierarchical=False)
    assert actual == reference == expected
    assert hierarchy['dynamic_queries'] < leaves['dynamic_queries']


def test_long_clear_action_prunes_full_interval_without_tick_sweeps(tmp_path):
    from dataclasses import replace
    runner, _, sim = manual_runner(tmp_path, wall=False)
    runner.spec.collision_response = 'reject_whole_action_v1'
    runner.config = replace(runner.config, control_hz=100.)
    sim.obstacles = lambda left,right: [dict(id='safe', bounds_start=[[2.,-.1,-.1],[2.2,.1,.1]],
        bounds_end=[[2.,-.1,-.1],[2.2,.1,.1]])]
    path = SegmentPath(runner.pose, CameraPose.from_xyz_yaw_pitch([.5,0,0]))
    assert not preflight_proposal(runner, 'long', [(path,300.)])
    row = runner._collision_proposals['long']
    assert row['nominal_duration_s'] == 300.
    assert row['operations'] == dict(static_sweeps=1, dynamic_queries=1, dynamic_sweeps=1, refined_intervals=0)
    assert row['traversal'] == 'static_geometric_legs_dynamic_hierarchy_control_leaves_v1'


def test_moving_vehicle_reanchors_first_leg_instead_of_rejecting(tmp_path):
    """A command prepared while the vehicle still moves starts where the vehicle is."""
    runner, clock, sim = manual_runner(tmp_path)
    runner.spec.collision_response = 'reject_whole_action_v1'
    mid = CameraPose.from_xyz_yaw_pitch([.3, 0, 0])
    goal = CameraPose.from_xyz_yaw_pitch([.5, 0, 0], yaw=1.)
    legs = [(SegmentPath(runner.pose, mid), 1.), (SegmentPath(mid, goal), 2.)]
    assert not preflight_proposal(runner, 'c', legs)
    runner.pose = CameraPose.from_xyz_yaw_pitch([.1, .02, 0])  # moved during preparation
    prepared, blocked = runner._reanchor_first_leg(legs, 'c', 1, runner.deadline, .1)
    assert not blocked and prepared[1] is legs[1]
    assert prepared[0][0].start.as_list() == runner.pose.as_list()  # no teleport back
    assert prepared[0][0].target.as_list() == mid.as_list() and prepared[0][1] >= 1.
    stats = proposal_statistics(runner)
    assert stats['tested_proposals'] == 1 and stats['reanchored_leg_checks'] == 1
    assert [e['type'] for e in runner.events].count('command_reanchored') == 1


def test_reanchored_leg_into_an_obstacle_refuses_the_command(tmp_path):
    runner, clock, sim = manual_runner(tmp_path)
    runner.spec.collision_response = 'reject_whole_action_v1'
    sim.obstacles = lambda a, b: [dict(id='actor', bounds_start=[[.05, -.1, -.1], [.15, .1, .1]],
                                     bounds_end=[[.05, -.1, -.1], [.15, .1, .1]])]
    start = CameraPose.from_xyz_yaw_pitch([0., .5, 0.])
    mid = CameraPose.from_xyz_yaw_pitch([.3, .5, 0])
    legs = [(SegmentPath(start, mid), 1.)]
    runner.pose = CameraPose.from_xyz_yaw_pitch([.1, 0., 0.])  # now inside the actor's bounds region
    runner._collision_proposals['c'] = dict(command_id='c', blocked=False, static_collision=False, dynamic_collision=False,
                                            unknown_or_outside=False)
    _, blocked = runner._reanchor_first_leg(legs, 'c', 1, runner.deadline, .1)
    assert blocked and runner._collision_proposals['c']['reanchor_blocked']
    assert proposal_statistics(runner)['rejected_actions'] == 1
    # Feed the actual producer ledger through the public metric consumer boundary.
    from activebench.eval.benchmark_metrics import _collisions
    record = proposal_statistics(runner)
    metric = _collisions({'collision_proposals': record})
    assert metric['status'] == 'completed'
    assert metric['rejected_actions'] == metric['reanchor_blocked_actions'] == 1
    assert metric['any_collision_actions'] == 0  # Original proposal was clear.
    for key, bad in (('rejected_actions', 0), ('reanchor_blocked_actions', 0),
                     ('reanchor_blocked_actions', 2), ('reanchor_blocked_actions', True)):
        with pytest.raises(ValueError, match='refusal counts'):
            _collisions({'collision_proposals': dict(record, **{key: bad})})
    legacy = {key: value for key, value in record.items()
              if key not in ('rejected_actions', 'operational_refusal_actions', 'reanchor_blocked_actions')}
    old_metric = _collisions({'collision_proposals': legacy})
    assert old_metric['status'] == 'completed'
    assert all(key not in old_metric for key in
               ('rejected_actions', 'operational_refusal_actions', 'reanchor_blocked_actions'))
