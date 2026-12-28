"""Continuous-time phase authoring, independently checked against native motion."""
import copy
import math

import numpy as np
import pytest

from activebench.distractors import WaypointPatrol
from campaign_editor.backends.activebench.timed_routes import (
    choose_safe_phase, minimum_timed_clearance,
)


def trajectory(points, *, mode='loop', speed=1., phase=0.):
    return dict(type='waypoint_patrol', waypoints=points, mode=mode,
                speed=speed, phase=phase, face_motion=True)


def vertical(x, z):
    # Nondegenerate 3D motion with stationary XZ, supported by native semantics.
    return trajectory([[x, 0., z], [x, 1., z]])


def native(recipe):
    return WaypointPatrol(**{key: value for key, value in recipe.items() if key != 'type'})


def dense_positions(recipe, times):
    """Vectorize native fields for dense comparison, not the analytic oracle."""
    patrol = native(recipe)
    distance = (times + patrol.phase) * patrol.speed
    if patrol.mode == 'loop':
        s = distance % patrol._path_length
        points = np.vstack([patrol.waypoints, patrol.waypoints[:1]])
    else:
        period = 2 * patrol._path_length
        s = distance % period
        s = np.where(s > patrol._path_length, period - s, s)
        points = patrol.waypoints
    index = np.clip(np.searchsorted(patrol._cum, s, side='right') - 1, 0, len(patrol._lengths) - 1)
    length = patrol._lengths[index]
    alpha = np.divide(s - patrol._cum[index], length, out=np.zeros_like(s), where=length > 0)
    return (points[index] + alpha[:, None] * (points[index+1] - points[index]))[:, [0, 2]]


def test_interval_interior_crossing_is_not_missed_by_clear_endpoints():
    a = trajectory([[-1, 0, 0], [1, 0, 0]], mode='pingpong')
    b = trajectory([[0, 0, -1], [0, 0, 1]], mode='pingpong')
    result = minimum_timed_clearance(a, b, 2.)
    assert result['minimum_distance_m'] == pytest.approx(0.)
    assert result['time_s'] == pytest.approx(1.)
    assert result['interval_s'] == [0., 2.]
    assert result['interval_fraction'] == pytest.approx(.5)
    assert math.dist(native(a).pose_at(0)[0][[0, 2]], native(b).pose_at(0)[0][[0, 2]]) > 1.


def test_turning_knots_and_pingpong_reversal_are_included():
    a = trajectory([[0, 0, 0], [2, 0, 0]], mode='pingpong')
    result = minimum_timed_clearance(a, vertical(1., 1.), 4.)
    assert result['minimum_distance_m'] == pytest.approx(1.)
    assert result['time_s'] == pytest.approx(1.)
    assert result['turning_knots_a'] == 1
    assert result['analytic_intervals'] >= 2


def test_implicit_closing_edge_contains_the_true_minimum():
    a = trajectory([[0, 0, 0], [2, 0, 0], [2, 0, 2]])
    result = minimum_timed_clearance(a, vertical(1., 1.), 7.)
    assert result['minimum_distance_m'] == pytest.approx(0., abs=1e-15)
    assert result['time_s'] == pytest.approx(4 + math.sqrt(2))
    assert result['turning_knots_a'] >= 3


def test_timing_uses_3d_arc_length_not_horizontal_distance():
    a = trajectory([[0, 0, 0], [3, 4, 0]], mode='pingpong')
    result = minimum_timed_clearance(a, vertical(1.5, 2.), 5.)
    assert result['minimum_distance_m'] == pytest.approx(2.)
    assert result['time_s'] == pytest.approx(2.5)
    assert result['period_a_s'] == pytest.approx(10.)


def test_zero_relative_velocity_chooses_earliest_time():
    a = trajectory([[0, 0, 0], [2, 0, 0]], phase=-.3)
    b = trajectory([[0, 0, .5], [2, 0, .5]], phase=-.3)
    result = minimum_timed_clearance(a, b, 12.)
    assert result['minimum_distance_m'] == .5
    assert result['time_s'] == 0.


def test_negative_phase_and_zero_horizon_match_native_pose():
    a = trajectory([[0, 0, 0], [2, 0, 0]], mode='pingpong', speed=.5, phase=-3.)
    b = vertical(1., 2.)
    result = minimum_timed_clearance(a, b, 0.)
    assert result['minimum_distance_m'] == pytest.approx(math.sqrt(.5**2 + 2**2))
    assert result['time_s'] == 0 and result['analytic_intervals'] == 0
    result = minimum_timed_clearance(a, b, 3.)
    assert result['minimum_distance_m'] == pytest.approx(2.)
    assert result['time_s'] == pytest.approx(1.)


def test_duplicate_consecutive_waypoints_keep_native_semantics():
    a = trajectory([[0, 0, 0], [0, 0, 0], [2, 0, 0], [2, 0, 0]])
    result = minimum_timed_clearance(a, vertical(1, 0), 4.)
    assert result['minimum_distance_m'] == pytest.approx(0.)
    assert result['time_s'] == pytest.approx(1.)


def test_phase_search_shares_a_loop_safely_and_preserves_inputs():
    a = trajectory([[0, 0, 0], [2, 0, 0], [2, 0, 2], [0, 0, 2]], phase=-8.)
    a['custom_metadata'] = dict(identity='preserve')
    # Published trajectory only contains native trajectory keys in real recipes;
    # arbitrary additive metadata must nevertheless survive the authoring helper.
    clean = {key: value for key, value in a.items() if key != 'custom_metadata'}
    occupied = [dict(trajectory=clean, radius=.2, name='leader')]
    original_a, original_occupied = copy.deepcopy(a), copy.deepcopy(occupied)
    updated, evidence = choose_safe_phase(a, .2, occupied, 24., phase_candidates=16)
    assert updated is not None and evidence['success']
    assert updated['phase'] != 0.
    assert evidence['best_minimum_margin_m'] == max(row['minimum_margin_m'] for row in evidence['candidates'])
    assert evidence['best_minimum_margin_m'] > 0
    assert evidence['passing_candidates'] > 0
    assert updated['custom_metadata'] == original_a['custom_metadata']
    assert a == original_a and occupied == original_occupied
    assert not evidence['candidates'][0]['valid']
    assert evidence['pairs'][0]['valid']
    actual = minimum_timed_clearance({key: value for key, value in updated.items()
                                     if key != 'custom_metadata'}, clean, 24.)
    assert actual['minimum_distance_m'] > .2 + .2 + .12


def test_exact_body_contact_is_rejected_without_tolerance_relaxation():
    a, b = vertical(0., 0.), vertical(.32, 0.)
    updated, evidence = choose_safe_phase(a, .1, [dict(trajectory=b, radius=.1, name='touch')],
                                        4., phase_candidates=8)
    assert updated is None and not evidence['success']
    assert evidence['passing_candidates'] == 0
    assert evidence['best_minimum_margin_m'] == 0
    assert evidence['shortfall'] and len(evidence['candidates']) == 8
    b = vertical(np.nextafter(.32, np.inf), 0.)
    assert choose_safe_phase(a, .1, [dict(trajectory=b, radius=.1)], 4., phase_candidates=8)[0] is not None


def test_same_pingpong_corridor_cannot_be_fixed_by_phase_over_a_full_period():
    a = trajectory([[0, 0, 0], [2, 0, 0]], mode='pingpong')
    original = copy.deepcopy(a)
    updated, evidence = choose_safe_phase(a, .1, [dict(trajectory=a, radius=.1)], 4., phase_candidates=32)
    assert updated is None and evidence['passing_candidates'] == 0
    assert all(not candidate['valid'] for candidate in evidence['candidates'])
    assert evidence['pairs'][0]['clearance']['minimum_distance_m'] < 1e-15
    assert a == original


def test_every_occupied_route_participates_and_empty_roster_is_json_finite():
    a = vertical(0., 0.)
    occupied = [dict(trajectory=vertical(100., 100.), radius=.1, name='far'),
                dict(trajectory=vertical(.1, 0.), radius=.1, name='near')]
    updated, evidence = choose_safe_phase(a, .1, occupied, 5., phase_candidates=4)
    assert updated is None
    assert all(candidate['limiting_actor'] == 'near' for candidate in evidence['candidates'])
    assert len(evidence['pairs']) == 2
    updated, evidence = choose_safe_phase(a, .1, [], 5., phase_candidates=4)
    assert updated is not a and updated is not None
    assert evidence['success'] and evidence['best_minimum_margin_m'] is None
    import json
    json.dumps(evidence, allow_nan=False)


@pytest.mark.parametrize('seed', range(12))
def test_analytic_minimum_matches_dense_randomized_native_oracle(seed):
    rng = np.random.default_rng(seed)
    recipes = [trajectory(rng.normal(size=(int(rng.integers(2, 7)), 3)).tolist(),
                          mode=mode, speed=float(rng.uniform(.2, 2.)),
                          phase=float(rng.uniform(-20., 20.)))
               for mode in (('loop', 'pingpong') if seed % 2 else ('pingpong', 'loop'))]
    horizon = float(rng.uniform(2., 12.))
    times = np.linspace(0, horizon, 20001)
    pa, pb = [dense_positions(recipe, times) for recipe in recipes]
    dense_min = float(np.min(np.linalg.norm(pa - pb, axis=1)))
    result = minimum_timed_clearance(*recipes, horizon)
    bound = sum(recipe['speed'] for recipe in recipes) * (times[1] - times[0]) / 2
    assert result['minimum_distance_m'] <= dense_min + 1e-10
    assert dense_min - result['minimum_distance_m'] <= bound + 1e-10
    # Evaluate actual native pose_at at the reported analytic critical time.
    native_a, native_b = [native(recipe).pose_at(result['time_s'])[0][[0, 2]] for recipe in recipes]
    assert np.linalg.norm(native_a - native_b) == pytest.approx(result['minimum_distance_m'], abs=2e-12)


@pytest.mark.parametrize('change', [dict(type='circle'), dict(mode='unknown'),
    dict(speed=0), dict(speed=-1), dict(speed=float('inf')), dict(phase=float('nan')),
    dict(waypoints=[[0, 0], [1, 1]]), dict(waypoints=[[0, 0, 0]]),
    dict(waypoints=[[0, 0, 0], [0, 0, 0]]), dict(waypoints=[[0, 0, 0], [1, float('nan'), 1]])])
def test_invalid_trajectory_contracts_fail(change):
    a = vertical(0, 0)
    a.update(change)
    with pytest.raises(ValueError):
        minimum_timed_clearance(a, vertical(1, 1), 5.)


@pytest.mark.parametrize('horizon', [-1, float('nan'), float('inf'), True])
def test_invalid_horizon_fails(horizon):
    with pytest.raises(ValueError):
        minimum_timed_clearance(vertical(0, 0), vertical(1, 1), horizon)


@pytest.mark.parametrize('kwargs', [dict(radius=-1), dict(radius=float('inf')),
    dict(gap_m=-.1), dict(gap_m=float('nan')), dict(phase_candidates=0),
    dict(phase_candidates=2.5), dict(phase_candidates=True),
    dict(occupied=[dict(trajectory=vertical(0, 0), radius=-1)]),
    dict(occupied=[{}]), dict(occupied=None)])
def test_invalid_phase_search_contracts_fail(kwargs):
    options = dict(radius=.1, occupied=[], horizon_s=5.)
    options.update(kwargs)
    with pytest.raises(ValueError):
        choose_safe_phase(vertical(0, 0), **options)
