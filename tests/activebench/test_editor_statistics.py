"""Analytic trajectories, missing evidence and overlap must remain distinct."""
import copy
import csv
import io
import json
import math

import numpy as np
import pytest

from campaign_editor.backends.activebench.statistics import scene_statistics, statistics_csv, statistics_rows


def actor(name='box', points=None, *, mode='pingpong', speed=.5, phase=0., **extra):
    return dict(name=name, object_diag_m=.4, trajectory=dict(type='waypoint_patrol',
        waypoints=points if points is not None else [[0, 0, 0], [1, 0, 0]],
        mode=mode, speed=speed, phase=phase), **extra)


def project(*, objects=(), humans=(), horizon=300.):
    return dict(budget_seconds=horizon,trajectory_seed=17,scenes=[dict(id='room',difficulty_profiles={
        d:dict(distractors=copy.deepcopy(list(objects)) if d=='d1' else [],
               humans=copy.deepcopy(list(humans)) if d=='d1' else []) for d in ('d0','d1','d2','d3')})])


def first(stats):
    return stats['levels']['d1']['actors'][0]


def grid():
    shape = (121, 121)
    labels = np.ones(shape,dtype=np.int32)
    labels[60:] = 2
    return dict(origin=np.array([-3.,-3.]), cell=np.asarray(.1), nav=np.ones(shape,bool),
                floor_supported=np.ones(shape,bool),region_labels=labels)


def test_tiny_retracing_patrol_is_not_a_long_closed_route():
    old = actor(points=[[0,0,0],[.6,0,0]],speed=.35)
    old_stats = scene_statistics(project(objects=[old]),'room')
    row = first(old_stats)
    assert row['unique_route_length_m'] == pytest.approx(.6)
    assert row['cycle_travel_m'] == pytest.approx(1.2)
    assert row['executed_travel_m'] == pytest.approx(105.)
    assert row['period_s'] == pytest.approx(1.2/.35)
    assert row['reversal_count'] == 175
    assert row['convex_hull_area_m2'] == 0
    loop = actor(points=[[0,0,0],[4,0,0],[4,0,2],[0,0,2]],mode='loop')
    row = first(scene_statistics(project(objects=[loop]),'room'))
    assert row['unique_route_length_m'] == pytest.approx(12.)  # Includes closing edge.
    assert row['cycle_travel_m'] == pytest.approx(12.)
    assert row['convex_hull_area_m2'] == pytest.approx(8.)
    assert row['configured_enclosed_area_m2'] == pytest.approx(8.)
    assert row['horizontal_extent_m'] == pytest.approx(math.sqrt(20))
    assert row['reversal_count'] == 0


def test_repeated_loop_edges_count_once_as_geometric_length():
    repeated = actor(points=[[0,0,0],[2,0,0],[0,0,0],[2,0,0]],mode='loop')
    row = first(scene_statistics(project(objects=[repeated]),'room'))
    assert row['unique_route_length_m'] == pytest.approx(2.)
    assert row['cycle_travel_m'] == pytest.approx(8.)
    assert row['visited_unique_route_length_m'] == pytest.approx(2.)
    assert row['bbox_area_m2'] == row['convex_hull_area_m2'] == 0
    assert row['configured_enclosed_area_m2'] is None


def test_concave_loop_area_does_not_become_its_convex_hull_and_crossings_are_unknown():
    points = [[0,0,0],[3,0,0],[3,0,1],[1,0,1],[1,0,3],[0,0,3]]
    row = first(scene_statistics(project(objects=[actor(points=points,mode='loop')]),'room'))
    assert row['configured_enclosed_area_m2'] == 5.
    assert row['convex_hull_area_m2'] == 7.
    crossing = [[0,0,0],[2,0,2],[0,0,2],[2,0,0]]
    row = first(scene_statistics(project(objects=[actor(points=crossing,mode='loop')]),'room'))
    assert row['configured_enclosed_area_m2'] is None


def test_partial_horizon_preserves_phase_turns_and_negative_phase():
    moving = actor(points=[[0,0,0],[1,0,1]],speed=1.,phase=-.25)
    stats = scene_statistics(project(objects=[moving],horizon=.5),'room')
    row = first(stats)
    assert row['executed_travel_m'] == pytest.approx(.5)
    assert row['visited_unique_route_length_m'] == pytest.approx(.25)
    assert row['reversal_count'] == 1  # Pass through phase=0 once, not twice.
    assert row['reversal_rate_hz'] == 2
    loop = actor(points=[[0,0,0],[4,0,0],[4,0,2],[0,0,2]],mode='loop')
    row = first(scene_statistics(project(objects=[loop],horizon=3.),'room'))
    assert row['executed_travel_m'] == row['visited_unique_route_length_m'] == 1.5
    assert row['convex_hull_area_m2'] == 0


def test_circle_arc_is_analytic_even_with_negative_angular_speed():
    circle = dict(name='orbit',object_diag_m=.4,trajectory=dict(type='circle',
        center=[0,2,0],radius=2.,angular_speed=-math.pi/2,phase=0.))
    row = first(scene_statistics(project(objects=[circle],horizon=1.),'room'))
    assert row['unique_route_length_m'] == pytest.approx(4*math.pi)
    assert row['executed_travel_m'] == row['visited_unique_route_length_m'] == pytest.approx(math.pi)
    assert row['extent_xyz_m'] == pytest.approx([2.,0,2.])
    assert row['convex_hull_area_m2'] == pytest.approx(math.pi-2.)
    assert row['period_s'] == 4
    assert row['reversal_count'] == 0
    circle['trajectory']['angular_speed'] = 0.
    row = first(scene_statistics(project(objects=[circle],horizon=1.),'room'))
    assert row['executed_travel_m'] == row['visited_unique_route_length_m'] == 0
    assert row['extent_xyz_m'] == [0.,0.,0.]
    assert row['period_s'] is None


def test_nested_union_does_not_double_count_overlapping_actors_or_regions():
    p = project(objects=[actor()])
    profiles = p['scenes'][0]['difficulty_profiles']
    profiles['d2']['distractors'] = [actor(),actor('overlap')]
    profiles['d3']['distractors'] = profiles['d2']['distractors'] + [actor('other',[[6,0,0],[7,0,0]])]
    original = copy.deepcopy(p)
    stats = scene_statistics(p,'room',grid=grid(),grid_metadata=dict(floor_area_m2=100.,support_scope='test raster'))
    assert p == original
    levels = stats['levels']
    assert levels['d0']['spatial']['envelope_union_area_m2'] == 0
    assert levels['d1']['spatial']['envelope_union_area_m2'] == levels['d2']['spatial']['envelope_union_area_m2']
    assert levels['d3']['spatial']['envelope_union_area_m2'] > levels['d2']['spatial']['envelope_union_area_m2']
    assert levels['d1']['spatial']['regions_touched'] == 1
    assert levels['d3']['spatial']['regions_touched'] == 2
    assert levels['d2']['density']['actors_per_m2'] == .02
    spatial = levels['d3']['spatial']
    assert spatial['raster_inner_area_m2'] <= spatial['envelope_union_area_m2'] <= spatial['raster_outer_area_m2']
    assert 'not measured camera exposure' in stats['scope']


def test_missing_object_bounds_never_become_default_one_metre_geometry():
    unknown = actor(); unknown.pop('object_diag_m')
    stats = scene_statistics(project(objects=[unknown]),'room',grid=grid())
    row, level = first(stats), stats['levels']['d1']
    assert row['radius_m'] is row['height_m'] is row['envelope_volume_m3'] is None
    assert level['spatial']['envelope_union_area_m2'] is None
    assert level['spatial']['support_coverage_fraction'] is None
    assert level['spatial']['envelope_complete'] is False
    assert level['summaries']['all']['radius_m']['missing'] == 1
    assert level['density']['envelope_volume_m3_per_m2'] is None
    assert stats['diagnostics']
    provided = scene_statistics(project(objects=[unknown]),'room', actor_bounds={
        'object:box':dict(radius_m=.2,height_m=.4,volume_m3=.03,source='qualified test bounds')})
    assert first(provided)['envelope_volume_m3'] == .03
    assert first(provided)['bounds_source'] == 'qualified test bounds'


def test_raster_domain_clipping_is_visible_and_never_a_complete_sweep():
    stats = scene_statistics(project(objects=[actor(points=[[20,0,0],[21,0,0]])]),'room',grid=grid())
    spatial = stats['levels']['d1']['spatial']
    assert spatial['domain_clipped_actor_count'] == 1
    assert spatial['known_envelope_union_area_m2'] == 0
    assert spatial['envelope_union_area_m2'] is None
    assert spatial['envelope_complete'] is False


def test_object_scale_override_cannot_be_assumed_to_multiply_template_bounds():
    scaled = actor(scale=.5)
    stats = scene_statistics(project(objects=[scaled]),'room')
    assert first(stats)['radius_m'] is None
    assert first(stats)['bounds_source'] == 'explicit_object_scale_requires_qualified_bounds'
    stats = scene_statistics(project(objects=[scaled]),'room',actor_bounds={
        'object:box':dict(radius_m=.4,height_m=.8,source='native override-qualified')})
    assert first(stats)['radius_m'] == .4


def test_independent_known_bounds_keep_coverage_and_unknown_volume_separate():
    p = project(objects=[actor(),actor('second')])
    overrides = {'object:box':dict(radius_m=.2,height_m=None,volume_m3=None),
                 'object:second':dict(radius_m=.2,height_m=.4,volume_m3=.02)}
    stats = scene_statistics(p,'room',grid=grid(),actor_bounds=overrides)
    level = stats['levels']['d1']
    assert level['spatial']['envelope_complete'] is True
    assert level['spatial']['envelope_union_area_m2'] > 0
    assert level['summaries']['all']['height_m']['missing'] == 1
    assert level['density']['unknown_volume_count'] == 1
    assert level['density']['envelope_volume_m3_per_m2'] is None
    overrides['object:box'] = dict(radius_m=None,height_m=.5,volume_m3=.03)
    level = scene_statistics(p,'room',grid=grid(),actor_bounds=overrides)['levels']['d1']
    assert level['spatial']['envelope_complete'] is False
    assert level['density']['envelope_volume_m3_per_m2'] == pytest.approx(.05/146.41)


def test_recorded_knots_capture_short_excursion_and_recheck_source_hash(tmp_path):
    path = tmp_path/'track.npz'
    def write(scale):
        np.savez(path,times=np.array([0.,.01,.02,1.]),
            positions=np.array([[0,0,0],[scale,0,0],[0,0,0],[0,0,0.]])[:,None,:],
            headings=np.zeros((4,1)),metadata=np.asarray('{}'))
    write(1.)
    human = dict(name='walker',trajectory=dict(type='recorded_crowd',path=str(path),index=0))
    p = project(humans=[human],horizon=.5)
    before = scene_statistics(p,'room')
    row = first(before)
    assert row['executed_travel_m'] == 2.
    assert row['unique_route_length_m'] == 1.
    assert row['reversal_count'] == 1
    assert row['period_s'] is None
    write(2.)
    after = scene_statistics(p,'room')
    assert first(after)['executed_travel_m'] == 4.
    assert before['source_fingerprint'] != after['source_fingerprint']
    p['scenes'][0]['difficulty_profiles']['d1']['humans'][0]['trajectory']['sha256'] = row['source_recording_sha256']
    with pytest.raises(ValueError,match='hash mismatch'):
        scene_statistics(p,'room')


def test_json_csv_have_all_levels_actor_details_and_finite_summaries():
    stats = scene_statistics(project(objects=[actor(),actor('second',speed=1.)]),'room',grid=grid())
    json.dumps(stats,allow_nan=False)
    rows = statistics_rows(stats)
    assert len(rows) == 4
    assert rows[1]['summaries.all.speed_m_s.mean'] == .75
    assert rows[1]['summaries.all.speed_m_s.p95'] == pytest.approx(.975)
    assert rows[0]['summaries.all.radius_m.mean'] is None
    assert rows[0]['counts.all'] == 0
    parsed = list(csv.DictReader(io.StringIO(statistics_csv([stats,stats]))))
    assert len(parsed) == 8
    assert parsed[1]['scene_id'] == 'room'
    assert parsed[1]['counts.objects'] == '2'
    assert len(stats['levels']['d1']['actors']) == 2


def test_seeded_random_trajectory_is_reproducible_and_seed_bound():
    random = dict(name='random',object_diag_m=.4,trajectory=dict(type='random_walk',
        bounds_min=[0,0,0],bounds_max=[3,0,3],num_waypoints=6,speed=.4))
    p = project(objects=[random])
    a, b = scene_statistics(p,'room'), scene_statistics(p,'room')
    assert a == b
    p['trajectory_seed'] += 1
    assert scene_statistics(p,'room')['source_fingerprint'] != a['source_fingerprint']


def test_invalid_or_excessive_raster_is_rejected_before_allocation():
    with pytest.raises(ValueError,match='bounded cell count'):
        scene_statistics(project(objects=[actor(points=[[0,0,0],[1e10,0,1e10]],speed=1e8)]),'room')
    invalid = grid(); invalid['region_labels'] = np.zeros((2,2))
    with pytest.raises(ValueError,match='region labels'):
        scene_statistics(project(),'room',grid=invalid)
    with pytest.raises(ValueError,match='budget_seconds'):
        scene_statistics(project(horizon=float('nan')),'room')
