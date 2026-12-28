"""CPU regression gates for qualified, spatially extended closed routes."""
import copy
import math

import numpy as np
import pytest

from campaign_editor.backends.activebench.route_generation import (
    FLATNESS_M, GAP_M, START_RADIUS_M, _Grid, _geometry, _segment_distances,
    _segments, _simple, plan_route,
)


def grid(shape=(41, 41), cell=.2):
    return {'origin': np.array([-4., -4.]), 'cell': np.asarray(cell),
            'nav': np.ones(shape, bool), 'floor_supported': np.ones(shape, bool),
            'nav_y': np.full(shape, .7), 'support_y': np.full(shape, .72),
            'nav_distance': np.full(shape, 5.), 'region_labels': np.ones(shape, int)}


def plan(data, **kwargs):
    options = dict(radius=.1, start_xz=[-3.5, -3.5], occupied_routes=[],
                   min_length_m=4., target_length_m=6., seed=42)
    options.update(kwargs)
    return plan_route(data, **options)


def test_extended_simple_closed_loop_and_grounding_heights():
    data = grid()
    original = copy.deepcopy(data)
    route, evidence = plan(data)
    assert evidence['success'] and len(route) >= 3
    assert evidence['length_m'] >= 4
    assert evidence['extent_m'] >= 1.5 and evidence['area_m2'] >= .5
    assert not np.array_equal(route[0], route[-1])
    assert _simple(route)
    support = evidence['support']
    assert support['closing_edge_checked']
    assert len(support['edges']) == len(route)
    assert support['nav_y'] == pytest.approx([.7] * len(route))
    assert support['endpoint_support_y'] == pytest.approx([.72] * len(route))
    assert support['visual_nav_offset_m'] == pytest.approx(.02)
    assert evidence['length_m'] == pytest.approx(sum(np.linalg.norm(b-a) for a, b in _segments(route)))
    assert all(np.array_equal(data[key], original[key]) for key in data)
    again, again_evidence = plan(data)
    assert np.array_equal(again, route) and again_evidence == evidence


def test_no_support_returns_explicit_shortfall_without_tiny_fallback():
    data = grid()
    data['floor_supported'][:] = False
    route, evidence = plan(data)
    assert route is None and not evidence['success']
    assert evidence['shortfall'] and evidence['best_available'] is None
    assert evidence['qualified_graph_edges'] == 0
    assert evidence['capsule_checks'] == 0


def test_small_patch_does_not_repeat_tiny_cycle_to_meet_length():
    data = grid((11, 11), .1)
    route, evidence = plan(data, min_length_m=4, target_length_m=6)
    assert route is None
    assert evidence['minimum_length_m'] == 4
    assert evidence['minimum_extent_m'] == 1.5


def test_object_loop_uses_own_minimum_and_configurable_extent():
    route, evidence = plan(grid(), min_length_m=1.5, target_length_m=2.2,
                           min_extent_m=.9)
    assert route is not None and evidence['length_m'] >= 1.5
    assert evidence['extent_m'] >= .9
    assert evidence['minimum_extent_m'] == .9


@pytest.mark.parametrize('height_mode', ['constant', 'follow_support_y_v1', 'sparse_follow_support_y_v2'])
def test_all_edges_keep_robot_start_and_existing_closed_route_clear(height_mode):
    data = grid()
    start = np.array([0., 0.])
    occupied = [{'route': [[-.8, -.8], [.8, -.8], [.8, .8], [-.8, .8]], 'radius': .2}]
    route, evidence = plan(data, start_xz=start, occupied_routes=occupied, height_mode=height_mode)
    assert route is not None
    for a, b in _segments(route):
        assert float(_segment_distances(a, b, start, start)) > .1 + START_RADIUS_M + GAP_M
        for c, d in _segments(np.asarray(occupied[0]['route'])):
            assert float(_segment_distances(a, b, c, d)) > .1 + .2 + GAP_M
    assert evidence['support']['closing_edge_checked']


def test_closing_edge_is_not_an_unchecked_chord():
    data = grid()
    route = data['origin'] + np.array([[10, 10], [30, 10], [30, 30], [10, 30]]) * .2
    # Put hole only at the closing side, away from the other three sides.
    data = grid()
    data['floor_supported'][9:12, 18:23] = False
    checker = _Grid(data, .05, np.array([100., 100.]), [])
    assert all(checker.capsule(a, b)[1] is None for a, b in list(_segments(route))[:-1])
    assert checker.capsule(route[-1], route[0])[1] == 'unsupported_capsule'


def test_capsule_checks_cells_between_endpoints_and_radius_footprint():
    data = grid()
    a = data['origin'] + np.array([10, 20]) * .2
    b = data['origin'] + np.array([30, 20]) * .2
    # Centerline remains supported, but the swept body intersects this cell.
    data['floor_supported'][20, 21] = False
    checker = _Grid(data, .15, np.array([100., 100.]), [])
    assert checker.capsule(a, b)[1] == 'unsupported_capsule'


def test_strict_wall_clearance_contact_is_rejected():
    data = grid()
    required = .1 + GAP_M + .2 / math.sqrt(2) + .2 / 8
    data['nav_distance'][:] = required
    route, evidence = plan(data)
    assert route is None and evidence['qualified_graph_edges'] == 0
    data['nav_distance'][:] = np.nextafter(required, np.inf)
    assert plan(data)[0] is not None


@pytest.mark.parametrize('field', ['nav_y', 'support_y'])
def test_whole_loop_height_range_rejects_gradual_per_edge_drift(field):
    data = grid((41, 41), .1)
    # Each local capsule is flat (<.03m), but an extended loop spans >.03m.
    data[field] += (np.arange(41)[:, None] + np.arange(41)[None, :]) * .0045
    route, evidence = plan(data, min_extent_m=1.5)
    assert route is None
    assert evidence['flatness_m'] == FLATNESS_M
    assert evidence['rejections'].get('whole_loop_uneven', 0) + evidence['rejections'].get('uneven_capsule', 0) > 0


@pytest.mark.parametrize('field', ['nav_y', 'support_y'])
def test_unknown_floor_heights_never_become_valid(field):
    data = grid()
    data[field][:] = np.nan
    assert plan(data)[0] is None


def test_occupied_closing_segment_is_reserved_and_exact_contact_rejected():
    data = grid()
    occupied = [(np.array([[0., -1.], [2., -1.], [2., 1.], [0., 1.]]), .2, True)]
    checker = _Grid(data, .1, np.array([100., 100.]), occupied)
    assert not checker.separation_mask(np.array([-.5, 0.]), np.array([.5, 0.]))
    assert not checker.separation_mask(np.array([-.42, -.5]), np.array([-.42, .5]))
    open_checker = _Grid(data, .1, np.array([100., 100.]), [(occupied[0][0], .2, False)])
    assert open_checker.separation_mask(np.array([-.5, 0.]), np.array([.5, 0.]))


def test_zero_length_and_parallel_segment_clearance_are_finite():
    assert _segment_distances(np.array([0., 0.]), np.array([0., 0.]),
                              np.array([1., 0.]), np.array([2., 0.])) == 1
    assert _segment_distances(np.array([0., 0.]), np.array([2., 0.]),
                              np.array([1., -1.]), np.array([1., 1.])) == 0
    assert _segment_distances(np.array([0., 0.]), np.array([2., 0.]),
                              np.array([0., 1.]), np.array([2., 1.])) == 1


def test_repeated_or_crossing_loop_cannot_qualify_as_spatial_length():
    assert not _simple(np.array([[0., 0.], [2., 2.], [0., 2.], [2., 0.]]))
    assert not _simple(np.array([[0., 0.], [2., 0.], [2., 2.], [0., 0.]]))
    assert _geometry(np.array([[1e8, 1e8], [1e8 + 1, 1e8], [1e8 + 1, 1e8 + 1], [1e8, 1e8 + 1]]))['area_m2'] == 1


@pytest.mark.parametrize('kwargs', [dict(radius=-1), dict(min_length_m=0),
                                  dict(target_length_m=1), dict(min_extent_m=0),
                                  dict(min_area_m2=0),
                                  dict(height_mode='unqualified_terrain'),
                                  dict(start_xz=[float('nan'), 0]),
                                  dict(occupied_routes=[{'route': [[0, 0]], 'radius': -1}])])
def test_invalid_contract_raises(kwargs):
    with pytest.raises(ValueError):
        plan(grid(), **kwargs)


def test_qualified_edges_reuse_full_capsule_gate():
    data = grid((19, 21), .2)
    data['floor_supported'][6:9, 9:12] = False
    data['support_y'][12:, :] += .1
    checker = _Grid(data, .1, np.array([-3., -3.]), [])
    for direction in ((1, 0), (0, 1)):
        edge_mask = checker.edge_mask(direction)
        for index in np.argwhere(edge_mask):
            a = checker.origin + index * checker.cell
            b = a + np.asarray(direction) * checker.cell
            assert checker.capsule(a, b)[1] is None


def test_minimum_area_rejects_narrow_return_strip_and_capsule_work_is_bounded():
    data = grid((15, 45), .1)
    # One thin supported strip: enough length and XZ extent, insufficient area.
    data['floor_supported'][:] = False
    data['floor_supported'][6:8, 3:42] = True
    route, evidence = plan(data, radius=0., min_length_m=4., target_length_m=6.)
    assert route is None and evidence['minimum_area_m2'] == .5
    assert evidence['rejections'].get('minimum_area', 0) > 0
    assert evidence['best_available']['support_start_pair_clearance_checked']
    assert 'area_m2' in evidence['best_available']['failed_minimums']
    assert evidence['capsule_checks'] <= evidence['capsule_check_budget'] == 512


def test_explicit_area_policy_is_honored():
    route, evidence = plan(grid(), min_area_m2=2.)
    assert route is not None and evidence['area_m2'] >= 2.


def test_deterministic_enumeration_finds_rare_off_origin_rectangle(monkeypatch):
    import campaign_editor.backends.activebench.route_generation as routing

    data = grid((100, 110), .1)
    data['floor_supported'][:] = False
    # A thin, isolated rectangular ring has exactly one axis rectangle. Its
    # 3-by-18 integer dimensions were absent from the former aspect-ratio menu,
    # so no number of its 320 random anchor draws could propose this loop.
    x, z, dx, dz = 71, 69, 3, 18
    data['floor_supported'][x:x + dx + 1, z] = True
    data['floor_supported'][x:x + dx + 1, z + dz] = True
    data['floor_supported'][x, z:z + dz + 1] = True
    data['floor_supported'][x + dx, z:z + dz + 1] = True
    # Isolate the axis proposal regression: graph-cycle sampling is a separate
    # bounded fallback and must not be required to rescue this missing rectangle.
    monkeypatch.setattr(routing, '_graph_candidates', lambda *args, **kwargs: iter(()))
    route, evidence = plan(data, radius=0., start_xz=[-100., -100.],
                           min_length_m=4., target_length_m=6.)
    assert route is not None and len(route) == 4
    assert evidence['length_m'] == pytest.approx(4.2)
    assert evidence['area_m2'] == pytest.approx(.54)
    expected = data['origin'] + np.array([[x, z], [x+dx, z], [x+dx, z+dz], [x, z+dz]]) * .1
    assert np.allclose(route, expected)
    strategy = evidence['proposal_strategy']
    assert strategy['strategy'] == 'all_axis_rectangles_vectorized_topk_v1'
    assert strategy['graph_qualified_rectangles'] == strategy['proposals_retained'] == 1
    assert evidence['capsule_checks'] == 4


def test_axis_enumeration_is_seed_independent_and_topk_bounded():
    from campaign_editor.backends.activebench.route_generation import _rectangle_candidates

    data = grid((25, 27), .2)
    checker = _Grid(data, .1, np.array([-100., -100.]), [])
    ex, ez = checker.edge_mask((1, 0)), checker.edge_mask((0, 1))
    stats_a, stats_b = {}, {}
    a = list(_rectangle_candidates(checker, ex, ez, 4., 6., np.random.default_rng(1),
                                  limit=7, min_extent_m=1.5, min_area_m2=.5, stats=stats_a))
    b = list(_rectangle_candidates(checker, ex, ez, 4., 6., np.random.default_rng(999),
                                  limit=7, min_extent_m=1.5, min_area_m2=.5, stats=stats_b))
    assert len(a) == len(b) == 7
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert stats_a == stats_b and stats_a['graph_qualified_rectangles'] > 7


def test_constant_height_mode_remains_the_default_exact_contract():
    data = grid()
    default_route, default_evidence = plan(data)
    constant_route, constant_evidence = plan(data, height_mode='constant')
    assert np.array_equal(default_route, constant_route)
    assert default_evidence == constant_evidence
    assert default_evidence['height_mode'] == 'constant'
    assert default_evidence['whole_loop_constant_height_required']


def test_follow_support_encodes_actual_floor_while_preserving_local_bound():
    data = grid((41, 41), .1)
    slope = (np.arange(41)[:, None] + np.arange(41)[None, :]) * .0045
    data['nav_y'] += slope
    data['support_y'] += slope
    assert plan(data, height_mode='constant')[0] is None
    route, evidence = plan(data, height_mode='follow_support_y_v1')
    assert route is not None
    support = evidence['support']
    assert evidence['height_mode'] == support['height_mode'] == 'follow_support_y_v1'
    assert not evidence['whole_loop_constant_height_required']
    assert not support['whole_loop_constant_height_required']
    assert support['support_range_m'] > FLATNESS_M
    assert support['nav_range_m'] > FLATNESS_M
    assert support['max_local_support_range_m'] <= FLATNESS_M
    assert support['max_local_nav_range_m'] <= FLATNESS_M
    assert support['floor_following_residual_bound_m'] == FLATNESS_M
    assert evidence['dense_edge_count'] == len(route) == len(support['edges']) > 4
    # Closing segment has exactly the same dense spacing and support gate.
    steps = np.roll(route, -1, axis=0) - route
    assert np.linalg.norm(steps, axis=1) == pytest.approx([.1] * len(route))
    assert np.all(np.count_nonzero(np.abs(steps) > 1e-12, axis=1) == 1)
    indices = np.rint((route - data['origin']) / .1).astype(int)
    expected_support = data['support_y'][tuple(indices.T)]
    assert support['endpoint_support_y'] == pytest.approx(expected_support)
    assert support['nav_y'] == pytest.approx(data['nav_y'][tuple(indices.T)])
    assert np.ptp(expected_support) > FLATNESS_M
    # Any interpolated root support height remains within the same .03m local
    # envelope as every raster support cell under that complete body capsule.
    for index, edge in enumerate(support['edges']):
        ends = expected_support[[index, (index + 1) % len(route)]]
        for y in np.linspace(*ends, 5):
            assert abs(y - edge['support_min_y']) <= FLATNESS_M
            assert abs(y - edge['support_max_y']) <= FLATNESS_M
    assert evidence['capsule_checks'] <= 512


def test_sharp_floor_step_breaks_the_only_circuit_in_both_modes():
    data = grid((35, 40), .1)
    data['floor_supported'][:] = False
    x, z, dx, dz = 8, 8, 10, 20
    data['floor_supported'][x:x+dx+1, z] = True
    data['floor_supported'][x:x+dx+1, z+dz] = True
    data['floor_supported'][x, z:z+dz+1] = True
    data['floor_supported'][x+dx, z:z+dz+1] = True
    for mode in ('constant', 'follow_support_y_v1'):
        assert plan(data, radius=0., start_xz=[-100., -100.], height_mode=mode)[0] is not None
    data['nav_y'][13:] += .1
    data['support_y'][13:] += .1
    for mode in ('constant', 'follow_support_y_v1'):
        route, evidence = plan(data, radius=0., start_xz=[-100., -100.], height_mode=mode)
        assert route is None
        assert evidence['local_flatness_m'] == FLATNESS_M


@pytest.mark.parametrize('height_mode', ['constant', 'follow_support_y_v1', 'sparse_follow_support_y_v2'])
def test_irregular_l_boundary_finds_long_loop_missed_by_axis_and_bfs(monkeypatch, height_mode):
    import campaign_editor.backends.activebench.route_generation as routing

    data = grid((40, 40), .1)
    data['floor_supported'][:] = False
    # Each arm is 1.2m long/.3m wide: every contained axis rectangle has
    # perimeter <4m, but the irregular outer L circuit is 4.8m/.63m².
    data['floor_supported'][10:23, 10:14] = True
    data['floor_supported'][10:14, 10:23] = True
    original = routing._boundary_candidates
    monkeypatch.setattr(routing, '_boundary_candidates', lambda *a, **k: iter(()))
    missing, old = plan(data, radius=0., start_xz=[-100., -100.], height_mode=height_mode)
    assert missing is None
    assert old['proposal_strategy']['graph_qualified_rectangles'] == 0
    monkeypatch.setattr(routing, '_boundary_candidates', original)
    route, evidence = plan(data, radius=0., start_xz=[-100., -100.], height_mode=height_mode)
    assert route is not None
    assert evidence['length_m'] == pytest.approx(4.8)
    assert evidence['area_m2'] == pytest.approx(.63)
    assert evidence['boundary_strategy']['qualifying_geometry_cycles'] == 1
    assert evidence['support']['closing_edge_checked']
    assert _simple(route)


def test_articulation_lobes_are_split_instead_of_added_as_fake_long_cycle():
    from campaign_editor.backends.activebench.route_generation import _split_face_walk

    assert list(_split_face_walk([0, 1, 2, 0, 3, 4])) == [[0, 1, 2], [0, 3, 4]]
    assert list(_split_face_walk([0, 1, 2, 1])) == []  # bridge-only traversal
    data = grid((40, 40), .1)
    data['floor_supported'][:] = False
    # Two .7m squares meet at exactly one articulation vertex. Their summed
    # perimeter exceeds4m, but each real simple cycle is shorter than4m.
    data['floor_supported'][11:19, 11:19] = True
    data['floor_supported'][18:26, 18:26] = True
    route, evidence = plan(data, radius=0., start_xz=[-100., -100.])
    assert route is None
    assert evidence['boundary_strategy']['qualifying_geometry_cycles'] == 0
    assert evidence['capsule_checks'] <= 512


def _only_proposal(monkeypatch, indices):
    import campaign_editor.backends.activebench.route_generation as routing
    monkeypatch.setattr(routing, '_rectangle_candidates', lambda *a, **k: iter([indices]))
    monkeypatch.setattr(routing, '_boundary_candidates', lambda *a, **k: iter(()))
    monkeypatch.setattr(routing, '_graph_candidates', lambda *a, **k: iter(()))


def test_sparse_long_edges_keep_four_turns_and_complete_dense_closure(monkeypatch):
    data = grid((311, 51), .05)
    indices = np.array([[10, 10], [290, 10], [290, 30], [10, 30]])
    _only_proposal(monkeypatch, indices)
    # Gradual, linear terrain is compatible with sparse endpoint interpolation.
    slope = np.arange(311)[:, None] * .0005
    data['support_y'] += slope
    data['nav_y'] += slope
    route, evidence = plan(data, min_length_m=28., target_length_m=30.,
                           start_xz=[-100., -100.], height_mode='sparse_follow_support_y_v2')
    assert route is not None and len(route) == 4
    assert np.linalg.norm(np.roll(route, -1, axis=0) - route, axis=1) == pytest.approx([14, 1, 14, 1])
    support = evidence['support']
    assert 'edges' not in support
    assert len(support['dense_edges']) == evidence['dense_edge_count'] == 600
    assert evidence['capsule_checks'] == 600 <= evidence['capsule_check_budget']
    assert support['endpoint_support_y'] == pytest.approx(data['support_y'][tuple(indices.T)])
    assert len(support['nav_y']) == len(route)
    assert support['max_floor_following_residual_m'] <= FLATNESS_M
    closing = [e for e in support['dense_edges'] if e['sparse_edge_index'] == 3]
    assert closing[0]['edge_fraction'][0] == 0 and closing[-1]['edge_fraction'][1] == 1


def test_sparse_rejects_nonlinear_slope_despite_locally_flat_capsules(monkeypatch):
    data = grid((81, 41), .1)
    indices = np.array([[10, 10], [70, 10], [70, 30], [10, 30]])
    _only_proposal(monkeypatch, indices)
    # Endpoint heights agree, but the middle of both long edges rises 8cm.
    bump = .08 * np.sin(np.clip((np.arange(81) - 10) / 60, 0, 1) * np.pi)
    data['support_y'] += bump[:, None]
    data['nav_y'] += bump[:, None]
    dense, _ = plan(data, start_xz=[-100., -100.], height_mode='follow_support_y_v1')
    assert dense is not None
    sparse, evidence = plan(data, start_xz=[-100., -100.], height_mode='sparse_follow_support_y_v2')
    assert sparse is None
    assert evidence['rejections']['sparse_support_interpolation_residual'] == 1


def test_sparse_long_edge_cannot_cut_furniture_between_turns(monkeypatch):
    data = grid()
    indices = np.array([[8, 8], [30, 8], [30, 30], [8, 30]])
    _only_proposal(monkeypatch, indices)
    # A furniture footprint on the middle of the closing edge is invisible
    # to endpoint-only checks. It must invalidate the full sparse route.
    data['floor_supported'][7:10, 17:21] = False
    route, evidence = plan(data, height_mode='sparse_follow_support_y_v2')
    assert route is None and evidence['rejections']['unsupported_capsule'] == 1


def test_route_filter_can_reject_a_fully_qualified_route(monkeypatch):
    indices = np.array([[8, 8], [30, 8], [30, 30], [8, 30]])
    _only_proposal(monkeypatch, indices)
    calls = []

    def reject(route, support):
        calls.append((route.copy(), support))
        assert support['closing_edge_checked']
        assert len(support['endpoint_support_y']) == len(route)
        return False

    route, evidence = plan(grid(), height_mode='sparse_follow_support_y_v2', route_filter=reject)
    assert route is None and not evidence['success']
    assert len(calls) == 1
    assert evidence['additional_route_constraint']
    assert evidence['rejections']['additional_route_constraint'] == 1


def test_route_filter_acceptance_preserves_qualified_geometry_and_support(monkeypatch):
    indices = np.array([[8, 8], [30, 8], [30, 30], [8, 30]])
    _only_proposal(monkeypatch, indices)
    baseline, original = plan(grid(), height_mode='sparse_follow_support_y_v2')
    calls = []

    def accept(route, support):
        calls.append(route.copy())
        assert support == original['support']
        return True

    route, evidence = plan(grid(), height_mode='sparse_follow_support_y_v2', route_filter=accept)
    assert np.array_equal(route, baseline) and len(calls) == 1
    assert evidence['success'] and evidence['additional_route_constraint']
    assert evidence['support'] == original['support']


@pytest.mark.parametrize('failure', ['support', 'start', 'minimum'])
def test_route_filter_cannot_admit_an_unsafe_or_undersized_candidate(monkeypatch, failure):
    data = grid()
    indices = np.array([[8, 8], [30, 8], [30, 30], [8, 30]])
    _only_proposal(monkeypatch, indices)
    options = {}
    if failure == 'support':
        data['floor_supported'][7:10, 17:21] = False
    elif failure == 'start':
        options['start_xz'] = data['origin'] + indices[0] * float(data['cell'])
    else:
        options.update(min_length_m=20., target_length_m=22.)
    calls = []

    def would_accept(route, support):
        calls.append(route)
        return True

    route, evidence = plan(data, height_mode='sparse_follow_support_y_v2',
                           route_filter=would_accept, **options)
    assert route is None and not evidence['success']
    assert not calls
    assert 'additional_route_constraint' not in evidence['rejections']


def zigzag_indices():
    return np.array([[10,10],[40,10],[40,30],[36,30],[36,31],[32,31],
        [32,30],[28,30],[28,31],[24,31],[24,30],[20,30],[20,31],
        [16,31],[16,30],[10,30]])


@pytest.mark.parametrize('mode', ['constant', 'sparse_follow_support_y_v2'])
def test_bounded_simplification_removes_small_zigzags_and_keeps_large_loop(monkeypatch, mode):
    data = grid((61,51), .1)
    _only_proposal(monkeypatch, zigzag_indices())
    original, _ = plan(data, radius=0., start_xz=[-100.,-100.], height_mode=mode)
    route, proof = plan(data, radius=0., start_xz=[-100.,-100.], height_mode=mode,
                        simplify_tolerance_m=.15)
    assert route is not None and len(route) <= 6 < len(original)
    assert _simple(route) and proof['support']['closing_edge_checked']
    assert proof['length_m'] >= 4 and proof['extent_m'] >= 1.5
    assert proof['simplification']['vertices_removed'] >= 10
    assert proof['simplification']['shortcut_checks'] <= 256
    assert proof['simplification']['capsule_checks'] <= 4096
    # Every final chord follows an original subchain within the declared bound.
    for a,b in _segments(route):
        ai = next(i for i,p in enumerate(original) if np.array_equal(p,a))
        bi = next(i for i,p in enumerate(original) if np.array_equal(p,b))
        chain = np.arange(ai, ai+(bi-ai)%len(original)+1)%len(original)
        from campaign_editor.backends.activebench.route_generation import _point_segment
        assert np.max(_point_segment(original[chain],a,b)) <= .15


def test_simplification_refuses_furniture_corner_and_preserves_valid_route(monkeypatch):
    data = grid((61,51), .1)
    _only_proposal(monkeypatch, zigzag_indices())
    data['floor_supported'][34,30] = False
    original, _ = plan(data, radius=0., start_xz=[-100.,-100.], height_mode='sparse_follow_support_y_v2')
    assert original is not None
    route, proof = plan(data, radius=0., start_xz=[-100.,-100.],
        height_mode='sparse_follow_support_y_v2', simplify_tolerance_m=.15)
    assert route is not None and _simple(route)
    assert proof['simplification']['rejections'].get('unsupported_capsule',0) > 0
    checker = _Grid(data, 0., np.array([-100.,-100.]), [])
    from campaign_editor.backends.activebench.route_generation import _sparse_support_checks
    supports, reason = _sparse_support_checks(route, checker)
    assert reason is None and supports


def test_simplification_rejects_new_chord_with_unmeasured_height_jump(monkeypatch):
    data = grid((61,51), .1)
    _only_proposal(monkeypatch, zigzag_indices())
    data['support_y'][34,30] += .08
    data['nav_y'][34,30] += .08
    route, proof = plan(data, radius=0., start_xz=[-100.,-100.],
        height_mode='sparse_follow_support_y_v2', simplify_tolerance_m=.15)
    assert route is not None
    assert proof['simplification']['rejections'].get('uneven_capsule',0) > 0
    assert proof['support']['max_floor_following_residual_m'] <= FLATNESS_M


def test_zero_simplification_option_preserves_default_route_and_receipt():
    original, old = plan(grid())
    route, evidence = plan(grid(), simplify_tolerance_m=0.)
    assert np.array_equal(route, original) and evidence == old


def test_static_margin_variant_changes_only_static_clearance_contract():
    data = grid((41,41), .1)
    data['nav_distance'][:] = .25
    assert plan(data, start_xz=[-100.,-100.])[0] is None
    route, proof = plan(data, start_xz=[-100.,-100.], static_contact_margin_m=.02)
    assert route is not None
    assert proof['static_contact_margin_m'] == proof['support']['static_contact_margin_m'] == .02
    assert proof['gap_m'] == GAP_M == .12
    assert proof['required_nav_clearance_m'] == pytest.approx(.1+.02+.1/math.sqrt(2)+.1/8)
    a,b = next(iter(_segments(route)))
    mid = (a+b)/2
    normal = np.array([-(b-a)[1],(b-a)[0]])/np.linalg.norm(b-a)
    # Smaller static padding cannot reduce the protected start or actor gap.
    start = mid+normal*(.1+START_RADIUS_M+GAP_M-.01)
    occupied = [(np.array([mid+normal*(.1+.1+GAP_M-.01)]), .1, True)]
    for margin in (.02, .12):
        assert not bool(_Grid(data,.1,start,[],static_contact_margin_m=margin).separation_mask(a,b))
        assert not bool(_Grid(data,.1,np.array([-100.,-100.]),occupied,static_contact_margin_m=margin).separation_mask(a,b))


@pytest.mark.parametrize('margin', [-.01, float('nan'), float('inf')])
def test_static_margin_must_be_finite_nonnegative(margin):
    with pytest.raises(ValueError, match='static_contact_margin_m'):
        plan(grid(), static_contact_margin_m=margin)


def test_default_static_margin_preserves_explicit_legacy_contract():
    a, ea = plan(grid())
    b, eb = plan(grid(), static_contact_margin_m=.12)
    assert np.array_equal(a,b) and ea == eb


def test_pruned_rectangle_enumeration_matches_bruteforce_order_and_count():
    from campaign_editor.backends.activebench.route_generation import _rectangle_candidates
    data = grid((11,12), .2)
    checker = _Grid(data, 0., np.array([-100.,-100.]), [])
    rng = np.random.default_rng(23)
    ex,ez = rng.random((11,12)) < .13, rng.random((11,12)) < .13
    ex[-1,:] = False
    ez[:,-1] = False
    ex[2:6,2] = ex[2:6,8] = True
    ez[2,2:8] = ez[6,2:8] = True
    minimum,target = .8,3.
    expected = []
    maximum_sum = math.floor(target*1.5/(2*checker.cell))
    minimum_sum = max(2,math.ceil(minimum/(2*checker.cell)))
    for dx in range(1,checker.shape[0]):
        for dz in range(1,checker.shape[1]):
            if not minimum_sum <= dx+dz <= maximum_sum:
                continue
            for x in range(checker.shape[0]-dx):
                for z in range(checker.shape[1]-dz):
                    if (ex[x:x+dx,z].all() and ex[x:x+dx,z+dz].all() and
                            ez[x,z:z+dz].all() and ez[x+dx,z:z+dz].all()):
                        perimeter = 2*(dx+dz)*checker.cell
                        expected.append(((abs(perimeter-target),-dx*dz*checker.cell**2,dx,dz,x,z),
                            np.array([[x,z],[x+dx,z],[x+dx,z+dz],[x,z+dz]])))
    expected.sort(key=lambda item:item[0])
    stats = {}
    actual = list(_rectangle_candidates(checker,ex,ez,minimum,target,limit=7,stats=stats))
    assert expected and len(actual) == min(7,len(expected))
    assert all(np.array_equal(a,b[1]) for a,b in zip(actual,expected[:7]))
    assert stats['graph_qualified_rectangles'] == len(expected)
    assert stats['size_pairs_pruned_by_run_bounds'] > 0
    assert stats['size_pairs_after_run_bounds'] < stats['size_pairs_before_run_bounds']


def test_area_per_length_gate_rejects_long_thin_go_return_loop(monkeypatch):
    data = grid((131,31), .1)
    indices = np.array([[10,10],[110,10],[110,11],[10,11]])
    _only_proposal(monkeypatch, indices)
    assert plan(data, radius=0., start_xz=[-100.,-100.])[0] is not None
    route, proof = plan(data, radius=0., start_xz=[-100.,-100.], min_area_per_length_m=.2)
    assert route is None and not proof['success']
    assert proof['min_area_per_length_m'] == .2
    assert proof['rejections']['minimum_area_per_length'] == 1
    assert proof['best_available']['failed_minimums'] == ['area_per_length_m']


def test_area_per_length_filter_applies_before_rectangle_topk_retention():
    from campaign_editor.backends.activebench.route_generation import _rectangle_candidates
    data = grid((41,41), .1)
    checker = _Grid(data,0.,np.array([-100.,-100.]),[])
    ex,ez = checker.edge_mask((1,0)),checker.edge_mask((0,1))
    stats={}
    proposals=list(_rectangle_candidates(checker,ex,ez,4.,6.,limit=7,
        min_area_per_length_m=.2,stats=stats))
    assert len(proposals) == 7
    assert stats['area_per_length_dimensions_rejected'] > 0
    for indices in proposals:
        metrics=_geometry(checker.origin+indices*checker.cell)
        assert metrics['area_m2'] >= .2*metrics['length_m']


def test_area_per_length_accepts_nonrectangle_corridor_and_survives_simplification():
    data=grid((51,51),.1)
    data['floor_supported'][:]=False
    data['floor_supported'][10:31,10:16]=True
    data['floor_supported'][10:16,10:31]=True
    route, proof=plan(data,radius=0.,start_xz=[-100.,-100.],target_length_m=8.,
        min_area_per_length_m=.2,simplify_tolerance_m=.2)
    assert route is not None and len(route) == 6
    assert proof['length_m'] == pytest.approx(8.)
    assert proof['area_per_length_m'] >= .2
    assert _simple(route) and proof['support']['closing_edge_checked']


def test_zero_area_per_length_preserves_legacy_route_and_receipt():
    old, old_proof=plan(grid())
    route, proof=plan(grid(),min_area_per_length_m=0.)
    assert np.array_equal(route,old) and proof == old_proof


@pytest.mark.parametrize('value', [-.1,float('nan'),float('inf')])
def test_area_per_length_parameter_requires_finite_nonnegative(value):
    with pytest.raises(ValueError,match='min_area_per_length_m'):
        plan(grid(),min_area_per_length_m=value)
