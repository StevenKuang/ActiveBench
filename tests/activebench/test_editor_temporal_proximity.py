"""Spatial sharing is distinct from exact simultaneous local proximity."""
import copy
import math

import numpy as np
import pytest

from campaign_editor.backends.activebench.temporal_proximity import (
    _centre_offset, interval_union_duration, level_temporal_proximity, proximity_interval,
)


def actor(name, points, **kwargs):
    return dict(name=name, shape='cylinder', radius_m=.3, height_m=1., floor_offset_m=0.,
        actor={'trajectory': dict(type='waypoint_patrol', waypoints=points, speed=1.,
            mode='loop', phase=0., face_motion=True) | kwargs})


def test_linear_encounter_stationary_boundary_tangent_and_xyz_separation():
    assert proximity_interval([-2, 0, 0], [2, 0, 0], 1.) == pytest.approx((.25, .75))
    assert proximity_interval([0, 1, 0], [0, 1, 0], 1.) == (0., 1.)
    assert proximity_interval([0, 1.01, 0], [0, 1.01, 0], 1.) is None
    assert proximity_interval([-2, 1, 0], [2, 1, 0], 1.) is None  # Zero-duration tangency.
    assert proximity_interval([-2, 2, 0], [2, 2, 0], 1.) is None


def test_interval_union_counts_overlapping_neighbours_once():
    assert interval_union_duration([(0, 2), (1, 3), (5, 6), (6, 7)]) == 5.
    assert interval_union_duration([]) == 0.


def test_same_route_and_phase_has_full_duration_and_actor_multiplicity():
    rows = [actor('a', [[0, 0, 0], [10, 0, 0]]), actor('b', [[0, 0, 0], [10, 0, 0]])]
    result = level_temporal_proximity(rows, 30.)['radii']['1.0']
    assert result['pair_seconds'] == 30.
    assert result['mean_close_pairs'] == 1.
    assert result['fraction_actor_time_with_neighbour'] == 1.
    assert result['fraction_time_with_any_close_pair'] == 1.


def test_identical_spatial_route_with_half_cycle_phase_can_have_no_neighbours():
    path = [[0, 0, 0], [10, 0, 0], [10, 0, 10], [0, 0, 10]]
    rows = [actor('a', path), actor('b', path, phase=20.)]
    result = level_temporal_proximity(rows, 300.)['radii']['2.0']
    assert result['mean_close_pairs'] == 0.
    assert result['fraction_actor_time_with_neighbour'] == 0.


def test_partial_horizon_uses_phase_and_has_analytic_encounter_duration():
    rows = [actor('a', [[0, 0, 0], [10, 0, 0]], mode='pingpong'),
            actor('b', [[10, 0, 0], [0, 0, 0]], mode='pingpong')]
    result = level_temporal_proximity(rows, 6.)['radii']['1.0']
    assert result['pair_seconds'] == pytest.approx(1.)
    assert result['mean_close_pairs'] == pytest.approx(1 / 6)
    assert result['fraction_actor_time_with_neighbour'] == pytest.approx(1 / 6)


def test_vertical_separation_and_model_origin_offsets_use_geometry_centres():
    box = dict(shape='box', local_min=[2, 0, 0], local_max=[4, 2, 2])
    np.testing.assert_allclose(_centre_offset(box, math.pi / 2), [1, 1, -3], atol=1e-12)
    human = dict(shape='cylinder', floor_offset_m=-.1, height_m=1.8)
    np.testing.assert_allclose(_centre_offset(human, 0.), [0, .8, 0])
    rows = [actor('a', [[0, 0, 0], [10, 0, 0]]), actor('b', [[0, 3, 0], [10, 3, 0]])]
    assert level_temporal_proximity(rows, 30.)['radii']['2.0']['pair_seconds'] == 0.


def test_three_coincident_actors_count_three_pairs_but_neighbour_time_only_once():
    rows = [actor(name, [[0, 0, 0], [10, 0, 0]]) for name in ['a', 'b', 'c']]
    result = level_temporal_proximity(rows, 7.)['radii']['1.0']
    assert result['pair_seconds'] == 21.
    assert result['actor_seconds_with_neighbour'] == 21.
    assert result['mean_close_pairs'] == 3.
    assert result['fraction_actor_time_with_neighbour'] == 1.
    shuffled = level_temporal_proximity(rows[::-1], 7.)['radii']['1.0']
    for key in ('pair_seconds', 'actor_seconds_with_neighbour', 'mean_close_pairs',
                'fraction_actor_time_with_neighbour', 'fraction_time_with_any_close_pair'):
        assert shuffled[key] == result[key]


def test_empty_and_one_actor_denominators_are_explicit():
    empty = level_temporal_proximity([], 300.)['radii']['1.0']
    assert empty['mean_close_pairs'] == 0.
    assert empty['fraction_actor_time_with_neighbour'] is None
    one = level_temporal_proximity([actor('a', [[0, 0, 0], [10, 0, 0]])], 300.)['radii']['1.0']
    assert one['fraction_actor_time_with_neighbour'] == 0.


@pytest.mark.parametrize('radius', [0., -1., float('nan')])
def test_invalid_radius_rejected(radius):
    with pytest.raises(ValueError, match='positive'):
        proximity_interval([0, 0, 0], [1, 0, 0], radius)


def test_invalid_trajectories_and_excessive_intervals_rejected():
    row = actor('a', [[0, 0, 0], [1, 0, 0]])
    with pytest.raises(ValueError, match='interval limit'):
        level_temporal_proximity([row], 300., max_intervals=1)
    row['actor']['trajectory']['phase'] = float('inf')
    with pytest.raises(ValueError, match='finite'):
        level_temporal_proximity([row], 300.)
