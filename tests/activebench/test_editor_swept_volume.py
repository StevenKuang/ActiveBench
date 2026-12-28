"""Analytic solids and trajectory failures for continuous 3D envelope unions."""
import math

import numpy as np
import pytest

from campaign_editor.backends.activebench.swept_volume import (
    actor_sweeps, box_sweep, cylinder_sweep, trajectory_pieces, union_volume,
)


def volume(sweeps, cell=.1):
    return union_volume({'test': sweeps}, cell)['levels']['test']


def bounded(result, analytic):
    assert result['lower_m3'] <= analytic + 1e-9 <= result['upper_m3'] + 1e-9
    assert result['lower_m3'] <= result['volume_m3'] <= result['upper_m3']


def test_stationary_box_and_axis_translation_have_analytic_volume():
    stationary = box_sweep([0, 0, 0], [1, 2, 3], [0, 0, 0], [0, 0, 0], 0.)
    translated = box_sweep([0, 0, 0], [1, 2, 3], [0, 0, 0], [2, 0, 0], 0.)
    for sweep, expected in ((stationary, 6.), (translated, 18.)):
        result = volume([sweep])
        assert result['volume_m3'] == pytest.approx(expected)
        bounded(result, expected)


def test_diagonal_box_sweep_does_not_fill_path_aabb_and_subdivision_is_invariant():
    a, b, mid = [0, 0, 0], [2, 0, 2], [1, 0, 1]
    whole = box_sweep([0, 0, 0], [1, 1, 1], a, b, 0.)
    split = [box_sweep([0, 0, 0], [1, 1, 1], a, mid, 0.),
             box_sweep([0, 0, 0], [1, 1, 1], mid, b, 0.)]
    result = volume([whole], .05)
    assert result == volume(split, .05)
    bounded(result, 5.)
    assert abs(result['volume_m3'] - 5.) < .11
    assert result['volume_m3'] < 6.  # Path AABB would incorrectly give 9 m^3.


@pytest.mark.parametrize('delta', [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .5], [1, -1, -.5]])
def test_cylinder_sweep_matches_analytic_extrusion(delta):
    radius, height = .3, 1.
    sweep = cylinder_sweep([0, 0, 0], delta, radius, height)
    result = volume([sweep], .04)
    expected = (math.pi * radius ** 2 * (height + abs(delta[1])) +
                2 * radius * height * math.hypot(delta[0], delta[2]))
    bounded(result, expected)
    assert abs(result['volume_m3'] - expected) / expected < .05


def test_cylinder_horizontal_and_vertical_constraints_require_common_parameter():
    sweep = cylinder_sweep([0, 0, 0], [1, 1, 0], .1, .2)
    hits = sweep.contains(np.array([[0., 1., 0.], [.5, .6, 0.], [.5, 1.5, 0.]]))
    assert hits.tolist() == [False, True, False]


def test_duplicate_overlap_and_disjoint_solids_are_unioned_once():
    base = box_sweep([0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 0], 0.)
    overlap = box_sweep([0, 0, 0], [1, 1, 1], [.5, 0, 0], [.5, 0, 0], 0.)
    separate = box_sweep([0, 0, 0], [1, 1, 1], [3, 0, 0], [3, 0, 0], 0.)
    assert volume([base, base])['volume_m3'] == pytest.approx(1.)
    assert volume([base, overlap])['volume_m3'] == pytest.approx(1.5)
    assert volume([base, separate])['volume_m3'] == pytest.approx(2.)


def test_instantaneous_corner_does_not_sweep_unexecuted_rotation():
    first = box_sweep([-1, 0, -.1], [1, 1, .1], [0, 0, 0], [0, 0, 0], 0.)
    second = box_sweep([-1, 0, -.1], [1, 1, .1], [0, 0, 0], [0, 0, 0], math.pi / 2)
    point = np.array([[1., .5, -1.]])
    assert not first.contains(point)[0] and not second.contains(point)[0]
    assert volume([first, second], .05)['volume_m3'] == pytest.approx(.76)


def test_negative_coordinates_and_native_box_yaw_are_preserved():
    sweep = box_sweep([0, 0, 0], [1, 2, 3], [-4, -3, -2], [-4, -3, -2], math.pi / 2)
    np.testing.assert_allclose(sweep.minimum, [-4, -3, -3])
    np.testing.assert_allclose(sweep.maximum, [-1, -1, -2])
    assert volume([sweep])['volume_m3'] == pytest.approx(6.)


def route(**overrides):
    return dict(type='waypoint_patrol', waypoints=[[0, 0, 0], [10, 0, 0]],
                speed=1., mode='pingpong', phase=0., face_motion=False) | overrides


def test_phase_and_partial_horizon_do_not_fill_an_unvisited_cycle():
    row = dict(shape='box', local_min=[0, 0, 0], local_max=[1, 1, 1],
               actor={'trajectory': route(phase=4.)})
    sweeps = actor_sweeps(row, 1.)
    assert min(s.minimum[0] for s in sweeps) == pytest.approx(4.)
    assert max(s.maximum[0] for s in sweeps) == pytest.approx(6.)
    assert volume(sweeps)['volume_m3'] == pytest.approx(2.)
    reverse = trajectory_pieces(route(phase=10., face_motion=True), 1.)
    assert any(b[0] < a[0] for a, b, _ in reverse)


def test_fully_covered_cycle_is_phase_invariant_and_repetitions_add_no_volume():
    def sweeps(phase, horizon):
        row = dict(shape='box', local_min=[-.2, 0, -.1], local_max=[.4, 1, .2],
                   actor={'trajectory': route(phase=phase, face_motion=True)})
        return actor_sweeps(row, horizon)
    assert volume(sweeps(0., 20.)) == volume(sweeps(7., 300.))


def test_full_cycle_preserves_native_isolated_heading_at_repeated_endpoint():
    row = dict(shape='box', local_min=[-.1, 0, -1], local_max=[.1, 1, 1],
               actor={'trajectory': route(waypoints=[[0, 0, 0], [0, 0, 10], [0, 0, 10]],
                                          face_motion=True)})
    sweeps = actor_sweeps(row, 30.)
    assert any(s.contains(np.array([[.5, .5, 10.]]))[0] for s in sweeps)


@pytest.mark.parametrize('overrides', [dict(speed=float('nan')), dict(phase=float('inf')),
    dict(waypoints=[[0, 0, 0], [float('nan'), 1, 1]])])
def test_nonfinite_trajectories_fail_explicitly(overrides):
    with pytest.raises(ValueError, match='finite'):
        trajectory_pieces(route(**overrides), 300.)


def test_scene_levels_use_common_grid_and_nested_sets():
    first = cylinder_sweep([0, 0, 0], [1, 0, 0], .2, 1.)
    second = cylinder_sweep([1, 1, 0], [1, 2, 0], .2, 1.)
    result = union_volume({'d0': [], 'd1': [first], 'd2': [first, second], 'd3': [first, second, first]}, .1)
    assert result['levels']['d0']['volume_m3'] == 0
    assert result['levels']['d1']['volume_m3'] < result['levels']['d2']['volume_m3']
    assert result['levels']['d2'] == result['levels']['d3']
    assert all(check['passed'] for check in result['nesting'].values())


def test_unsupported_motion_and_excessive_allocation_fail_explicitly():
    with pytest.raises(ValueError, match='waypoint_patrol'):
        trajectory_pieces({'type': 'circle'}, 300.)
    sweep = box_sweep([0, 0, 0], [10, 10, 10], [0, 0, 0], [0, 0, 0], 0.)
    with pytest.raises(ValueError, match='cell limit'):
        union_volume({'x': [sweep]}, .01, max_cells=10)
    with pytest.raises(ValueError, match='byte limit'):
        union_volume({'x': [sweep]}, .1, max_mask_bytes=10)
