"""CPU authoring contracts; these fixtures do not qualify native actor assets."""
import copy

import numpy as np
import pytest

from campaign_editor.backends.activebench import drafts
from campaign_editor.backends.activebench.timed_routes import choose_safe_phase


def actor(name='object', human=False):
    value = dict(name=name, trajectory=dict(type='waypoint_patrol', mode='loop',
        waypoints=[[-1., .31, -1.], [1., .31, -1.], [1., .31, 1.], [-1., .31, 1.]],
        speed=.35 if human else .08, phase=0., face_motion=human),
        editor_provenance=dict(model=name + '.glb', swept_horizontal_radius_m=.1,
            support=dict(support_y=.2), support_root_offset_m=.1,
            timed_separation=dict(success=True, horizon_s=1., stale_fixture=True),
            route=dict(static_contact_margin_m=.02)))
    if human:
        # The CPU authoring adapter preserves opaque caller-owned grounding.
        # This deliberately is not a native calibration certificate.
        value.update(body_radius=.1, root_height=.9, grounding={'fixture_only': True})
    return value


def project(humans=None, objects=None, *, enabled=True):
    profile = dict(humans=humans or [], distractors=objects or [])
    return dict(name='fixture', budget_seconds=24., scenes=[dict(id='scene', enabled=enabled,
        config=dict(habitat=dict(scene_path='fixture.glb')), start_pose=[-10., 2., -10., 0., 0.],
        constraints={'unchanged': True}, evaluation={'unchanged': True},
        difficulty_profiles={d: copy.deepcopy(profile if d != 'd0' else dict(humans=[], distractors=[]))
                             for d in ('d0', 'd1', 'd2', 'd3')})])


def geometry(*, ring=False):
    shape, cell = (31, 31), .2
    origin = np.array([-3., -3.])
    free = np.ones(shape, bool)
    distance = np.full(shape, 5.)
    if ring:
        # Exact distances for a square annular corridor: only its central
        # square circuit fits the unchanged radius+.12+raster-margin gate.
        points = origin + np.indices(shape).transpose(1, 2, 0) * cell
        absolute = np.abs(points)
        outer = 1.425 - absolute.max(axis=-1)
        inner = np.linalg.norm(np.maximum(absolute - .575, 0), axis=-1)
        distance = np.maximum(np.minimum(outer, inner), 0)
        free = distance > 0
    data = dict(origin=origin, cell=np.array(cell), nav=free, floor_supported=free.copy(),
                nav_y=np.full(shape, .7), support_y=np.full(shape, .72),
                nav_distance=distance, region_labels=np.ones(shape, int))
    return {'scene': dict(data=data, receipt=dict(main_island_area_m2=50., support_scope='synthetic CPU raster fixture'),
                          source={'fixture_only': True})}


@pytest.mark.parametrize('policies', [[], False, {'unknown': {}}, {'scene': []},
    {'scene': {'unexpected': 1}}, {'scene': {'humans': True}}, {'scene': {'humans': -1}},
    {'scene': {'distractors': 1.5}}, {'scene': {'phase_candidates': 0}},
    {'scene': {'phase_candidates': True}}, {'scene': {'phase_candidates': 2.5}},
    {'scene': {'phase_candidates': 4097}}, {'scene': {'human_min_length_m': 3.999}},
    {'scene': {'object_min_length_m': 1.499}}, {'scene': {'human_target_length_m': 3.}},
    {'scene': {'object_target_length_m': 1.}}, {'scene': {'human_min_length_m': 9.}},
    {'scene': {'human_target_length_m': float('nan')}}, {'scene': {'object_target_length_m': float('inf')}},
    {'scene': {'human_min_length_m': True}}, {'scene': {'human_target_length_m': '24'}},
    {'scene': {'human_min_extent_m': 0}}, {'scene': {'human_min_extent_m': float('nan')}},
    {'scene': {'simplify_tolerance_m': -.01}}, {'scene': {'simplify_tolerance_m': True}},
    {'scene': {'human_pair_separation': 'trust_source_metadata'}},
    {'scene': {'static_contact_margin_m': .019}}, {'scene': {'static_contact_margin_m': float('nan')}},
    {'scene': {'human_min_area_per_length_m': -.01}},
    {'scene': {'human_min_area_per_length_m': float('nan')}},
    {'scene': {'human_min_area_per_length_m': True}},
    {'scene': {'allow_corridor_patrol': 1}}, {'scene': {'allow_corridor_patrol': 'true'}}])
def test_invalid_policy_fails_before_geometry_or_route_search(monkeypatch, policies):
    calls = []
    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError('invalid policy reached route search')
    monkeypatch.setattr(drafts, 'plan_route', forbidden)
    # No geometry is provided: eager validation must precede even that lookup.
    with pytest.raises(ValueError):
        drafts.revise_profiles(project(), {}, scene_policies=policies)
    assert not calls


def test_disabled_scene_policy_is_eagerly_validated_before_enabled_scene_search(monkeypatch):
    source = project()
    disabled = copy.deepcopy(source['scenes'][0])
    disabled.update(id='disabled', enabled=False)
    source['scenes'].append(disabled)
    monkeypatch.setattr(drafts, 'plan_route', lambda *a, **k: pytest.fail('route search must not run'))
    with pytest.raises(ValueError, match='phase_candidates'):
        drafts.revise_profiles(source, {}, scene_policies={'disabled': {'phase_candidates': 4097}})


def test_valid_policy_bounds_include_disabled_scenes_and_preserve_input():
    source = project(enabled=False)
    policy = {'scene': dict(humans=0, distractors=0, phase_candidates=4096,
        human_min_length_m=4., human_target_length_m=24., object_min_length_m=1.5,
        object_target_length_m=3., human_min_extent_m=.5, simplify_tolerance_m=0.,
        static_contact_margin_m=.02, human_pair_separation='timed_horizon_v1')}
    before = copy.deepcopy(policy)
    revised, report = drafts.revise_profiles(source, {}, scene_policies=policy)
    assert policy == before and source == project(enabled=False)
    assert revised['scenes'] == source['scenes'] and report['scenes'] == []


def test_repeated_revision_preserves_pinned_object_bottom_and_clears_old_timed_proof():
    source = project(objects=[actor()])
    original = copy.deepcopy(source)
    policy = {'scene': dict(humans=0, distractors=1)}
    revised, _ = drafts.revise_profiles(source, geometry(), scene_policies=policy,
                                      height_mode='sparse_follow_support_y_v2')
    generated = revised['scenes'][0]['difficulty_profiles']['d3']['distractors'][0]
    assert generated['editor_provenance']['support_root_offset_m'] == .1
    assert all(point[1] == pytest.approx(.82) for point in generated['trajectory']['waypoints'])
    assert 'timed_separation' not in generated['editor_provenance']
    assert source == original
    again, _ = drafts.revise_profiles(revised, geometry(), scene_policies=policy,
                                    height_mode='sparse_follow_support_y_v2')
    second = again['scenes'][0]['difficulty_profiles']['d3']['distractors'][0]
    assert second['editor_provenance']['support_root_offset_m'] == .1
    assert second['trajectory']['waypoints'] == generated['trajectory']['waypoints']
    profiles = again['scenes'][0]['difficulty_profiles']
    assert profiles['d1'] == profiles['d2'] == profiles['d3']


def test_actor_metadata_cannot_override_default_production_static_margin():
    source = project(objects=[actor()])
    revised, report = drafts.revise_profiles(source, geometry(),
        scene_policies={'scene': dict(humans=0, distractors=1)})
    generated = revised['scenes'][0]['difficulty_profiles']['d3']['distractors'][0]
    assert generated['editor_provenance']['route']['static_contact_margin_m'] == .12
    assert report['scenes'][0]['trials'][0]['evidence']['static_contact_margin_m'] == .12
    revised, report = drafts.revise_profiles(source, geometry(),
        scene_policies={'scene': dict(humans=0, distractors=1, static_contact_margin_m=.02)})
    generated = revised['scenes'][0]['difficulty_profiles']['d3']['distractors'][0]
    assert generated['editor_provenance']['route']['static_contact_margin_m'] == .02
    assert report['scenes'][0]['trials'][0]['evidence']['static_contact_margin_m'] == .02


def test_real_temporal_filter_failure_keeps_replayable_last_route_and_proof():
    source = project(humans=[actor('leader', True), actor('follower', True)])
    before = copy.deepcopy(source)
    revised, report = drafts.revise_profiles(source, geometry(ring=True),
        scene_policies={'scene': dict(humans=2, distractors=0,
            human_pair_separation='timed_horizon_v1', phase_candidates=1)})
    profiles = revised['scenes'][0]['difficulty_profiles']
    assert len(profiles['d3']['humans']) == 1
    generated = profiles['d3']['humans'][0]
    proof = generated['editor_provenance']['timed_separation']
    assert proof['success'] and proof['horizon_s'] == 24 and 'stale_fixture' not in proof
    failed = report['scenes'][0]['trials'][1]
    assert not failed['placed']
    assert not failed['evidence']['spatial_first_failure']['success']
    attempt = failed['last_phase_attempt']
    assert attempt['trajectory']['type'] == 'waypoint_patrol'
    assert len(attempt['trajectory']['waypoints']) == 4
    assert not attempt['proof']['success']
    assert attempt['proof']['passing_candidates'] == 0
    assert attempt['proof']['pairs'][0]['clearance']['minimum_distance_m'] == pytest.approx(0.)
    assert attempt['proof']['candidate_records_retained'] == 1
    assert profiles['d1'] == profiles['d2'] == profiles['d3']
    assert source == before


def test_large_real_failure_proof_is_bounded_without_changing_its_best_margin():
    first = dict(type='waypoint_patrol', waypoints=[[0., 0., 0.], [0., 1., 0.]], speed=1., mode='loop')
    second = dict(first, waypoints=[[.1, 0., 0.], [.1, 1., 0.]])
    updated, proof = choose_safe_phase(first, .1, [dict(trajectory=second, radius=.1)],
                                       5., phase_candidates=256)
    assert updated is None
    original = copy.deepcopy(proof)
    bounded = drafts._bounded_phase_proof(proof)
    assert len(bounded['candidates']) == bounded['candidate_records_retained'] == 128
    assert bounded['candidate_records_total'] == 256 and bounded['candidate_records_truncated']
    assert bounded['best_minimum_margin_m'] == proof['best_minimum_margin_m']
    assert bounded['pairs'] == proof['pairs']
    assert any(record['phase_s'] == proof['best_tested_phase_s'] for record in bounded['candidates'])
    assert proof == original


def test_timed_policy_prefers_a_real_spatially_disjoint_route(monkeypatch):
    original_plan = drafts.plan_route
    calls = []
    def observed(*args, **kwargs):
        calls.append(len(args[3]))
        return original_plan(*args, **kwargs)
    monkeypatch.setattr(drafts, 'plan_route', observed)
    source = project(humans=[actor('one', True), actor('two', True)])
    revised, report = drafts.revise_profiles(source, geometry(),
        scene_policies={'scene': dict(humans=2, distractors=0,
            human_pair_separation='timed_horizon_v1', phase_candidates=8)})
    assert len(revised['scenes'][0]['difficulty_profiles']['d3']['humans']) == 2
    assert calls == [0, 1]
    for trial in report['scenes'][0]['trials']:
        assert trial['evidence']['human_route_search'] == 'spatial_first'
        assert 'spatial_first_failure' not in trial['evidence']


def test_safe_temporal_fallback_preserves_spatial_failure_and_actual_phase(monkeypatch):
    from campaign_editor.backends.activebench.timed_routes import minimum_timed_clearance

    original_plan = drafts.plan_route
    calls = []
    def observed(*args, **kwargs):
        calls.append(len(args[3]))
        return original_plan(*args, **kwargs)
    monkeypatch.setattr(drafts, 'plan_route', observed)
    source = project(humans=[actor('one', True), actor('two', True)])
    revised, report = drafts.revise_profiles(source, geometry(ring=True),
        scene_policies={'scene': dict(humans=2, distractors=0,
            human_pair_separation='timed_horizon_v1', phase_candidates=16)})
    people = revised['scenes'][0]['difficulty_profiles']['d3']['humans']
    assert len(people) == 2 and calls == [0, 1, 0]
    evidence = report['scenes'][0]['trials'][1]['evidence']
    assert evidence['success'] and not evidence['spatial_first_failure']['success']
    assert evidence['human_route_search'] == 'timed_fallback_after_spatial_failure'
    assert people[1]['trajectory']['phase'] != people[0]['trajectory']['phase']
    assert people[1]['editor_provenance']['timed_separation']['success']
    distance = minimum_timed_clearance(people[0]['trajectory'], people[1]['trajectory'], 24.)
    assert distance['minimum_distance_m'] > .1 + .1 + .12


def test_human_area_per_length_policy_reaches_real_gate_but_does_not_restrict_objects():
    source = project(humans=[actor('person', True)], objects=[actor('object')])
    revised, report = drafts.revise_profiles(source, geometry(), scene_policies={
        'scene': dict(humans=1, distractors=1, human_min_area_per_length_m=.2)})
    profile = revised['scenes'][0]['difficulty_profiles']['d3']
    assert len(profile['humans']) == len(profile['distractors']) == 1
    human_route = profile['humans'][0]['editor_provenance']['route']
    object_route = profile['distractors'][0]['editor_provenance']['route']
    assert human_route['min_area_per_length_m'] == .2
    assert human_route['area_per_length_m'] >= .2
    assert object_route['min_area_per_length_m'] == 0
    # No feasible candidate in this bounded grid can have area/perimeter >=2m;
    # source actor provenance must not be treated as a substitute certificate.
    source['scenes'][0]['difficulty_profiles']['d3']['humans'][0]['editor_provenance']['route']['min_area_per_length_m'] = 0
    revised, report = drafts.revise_profiles(source, geometry(), scene_policies={
        'scene': dict(humans=1, distractors=0, human_min_area_per_length_m=2.)})
    assert not revised['scenes'][0]['difficulty_profiles']['d3']['humans']
    assert not report['scenes'][0]['trials'][0]['placed']


def straight_corridor_geometry():
    value = geometry()
    data = value['scene']['data']
    points = data['origin'] + np.indices(data['nav'].shape).transpose(1, 2, 0) * float(data['cell'])
    distance = np.minimum(.5 - np.abs(points[..., 0]), 2.8 - np.abs(points[..., 1]))
    data['nav_distance'] = np.maximum(distance, 0)
    data['nav'] = distance > 0
    data['floor_supported'] = data['nav'].copy()
    return value


def test_corridor_fallback_adapter_contract_retains_failed_simple_loop(monkeypatch):
    from campaign_editor.backends.activebench import corridor_patrol

    calls = []
    def controlled_failure(grid_data, radius, start_xz, occupied_routes,
                           min_unique_length_m=4., min_extent_m=2.5,
                           target_length_m=18., seed=0, *, height_mode='constant',
                           static_contact_margin_m=.02, simplify_tolerance_m=.4,
                           route_filter=None):
        # An explicit failure-only contract stub cannot fabricate qualification.
        calls.append(dict(radius=radius, occupied=len(occupied_routes), minimum=min_unique_length_m,
                          extent=min_extent_m, target=target_length_m, static_margin=static_contact_margin_m))
        return None, dict(success=False, shortfall='controlled_interface_failure', route_topology='closed_corridor_walk_v1')
    monkeypatch.setattr(corridor_patrol, 'plan_corridor_patrol', controlled_failure)
    revised, report = drafts.revise_profiles(project(humans=[actor('person', True)]),
        straight_corridor_geometry(), scene_policies={'scene': dict(humans=1, distractors=0,
            allow_corridor_patrol=True, human_target_length_m=18., human_min_area_per_length_m=.2)})
    assert calls == [dict(radius=.1, occupied=0, minimum=4., extent=2.5, target=18., static_margin=.12)]
    assert not revised['scenes'][0]['difficulty_profiles']['d3']['humans']
    evidence = report['scenes'][0]['trials'][0]['evidence']
    assert evidence['shortfall'] == 'controlled_interface_failure'
    assert not evidence['simple_loop_failure']['success']


def test_real_corridor_fallback_preserves_unique_length_topology_and_prefixes():
    source = project(humans=[actor('person', True)])
    original = copy.deepcopy(source)
    no_fallback, _ = drafts.revise_profiles(source, straight_corridor_geometry(),
        scene_policies={'scene': dict(humans=1, distractors=0, human_min_area_per_length_m=.2)})
    assert not no_fallback['scenes'][0]['difficulty_profiles']['d3']['humans']
    revised, report = drafts.revise_profiles(source, straight_corridor_geometry(),
        scene_policies={'scene': dict(humans=1, distractors=0, allow_corridor_patrol=True,
            human_min_area_per_length_m=.2, human_pair_separation='timed_horizon_v1', phase_candidates=8)})
    profiles = revised['scenes'][0]['difficulty_profiles']
    assert len(profiles['d3']['humans']) == 1
    assert profiles['d1'] == profiles['d2'] == profiles['d3']
    person = profiles['d3']['humans'][0]
    route = person['editor_provenance']['route']
    assert route['route_topology'] == 'closed_corridor_walk_v1'
    assert route['unique_spatial_length_m'] >= 4.
    assert route['extent_m'] >= 2.5
    assert route['length_m'] == pytest.approx(2 * route['unique_spatial_length_m'])
    assert route['min_area_per_length_m'] == route['area_per_length_m'] == route['area_m2'] == 0.
    assert len(person['trajectory']['waypoints']) == 2
    assert person['trajectory']['mode'] == 'loop'
    assert person['editor_provenance']['timed_separation']['success']
    evidence = report['scenes'][0]['trials'][0]['evidence']
    assert evidence['human_route_search'] == 'spatial_corridor_fallback'
    assert not evidence['simple_loop_failure']['success']
    assert source == original


def test_corridor_is_human_only_and_never_replaces_a_successful_simple_loop(monkeypatch):
    from campaign_editor.backends.activebench import corridor_patrol

    monkeypatch.setattr(corridor_patrol, 'plan_corridor_patrol',
                        lambda *a, **k: pytest.fail('corridor helper must not run'))
    revised, _ = drafts.revise_profiles(project(objects=[actor()]), straight_corridor_geometry(),
        scene_policies={'scene': dict(humans=0, distractors=1, allow_corridor_patrol=True)})
    assert not revised['scenes'][0]['difficulty_profiles']['d3']['distractors']
    revised, _ = drafts.revise_profiles(project(humans=[actor('person', True)]), geometry(),
        scene_policies={'scene': dict(humans=1, distractors=0, allow_corridor_patrol=True)})
    assert len(revised['scenes'][0]['difficulty_profiles']['d3']['humans']) == 1


def test_failed_spatial_corridor_still_reaches_original_safe_timed_loop_fallback():
    revised, report = drafts.revise_profiles(project(humans=[actor('one', True), actor('two', True)]),
        geometry(ring=True), scene_policies={'scene': dict(humans=2, distractors=0,
            allow_corridor_patrol=True, human_pair_separation='timed_horizon_v1', phase_candidates=16)})
    people = revised['scenes'][0]['difficulty_profiles']['d3']['humans']
    assert len(people) == 2
    evidence = report['scenes'][0]['trials'][1]['evidence']
    assert evidence['human_route_search'] == 'timed_fallback_after_spatial_failure'
    failed_corridor = evidence['spatial_first_failure']
    assert failed_corridor['route_topology'] == 'closed_corridor_walk_v1'
    assert not failed_corridor['success'] and not failed_corridor['simple_loop_failure']['success']
    assert people[1]['editor_provenance']['timed_separation']['success']
