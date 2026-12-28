"""Revise authored profiles into bounded, geometry-qualified loop drafts.

The caller supplies qualified floor grids and already qualified unique actors.
This function neither loads assets nor changes the source document. Missing
capacity remains a shortfall, rather than a reduced safety or route-length gate.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .route_generation import plan_route


_POLICY_KEYS = {'humans', 'distractors', 'human_min_length_m', 'human_target_length_m',
                'object_min_length_m', 'object_target_length_m', 'human_min_extent_m',
                'human_pair_separation', 'phase_candidates', 'simplify_tolerance_m',
                'static_contact_margin_m', 'human_min_area_per_length_m', 'allow_corridor_patrol'}


def _validate_scene_policies(project, scene_policies):
    """Validate all policy entries before any scene lookup or route search."""
    if scene_policies is None:
        return {}
    if not isinstance(scene_policies, dict):
        raise ValueError('scene_policies must be a mapping of scene IDs to policies')
    scene_ids = {scene['id'] for scene in project['scenes']}
    for scene_id, policy in scene_policies.items():
        if scene_id not in scene_ids:
            raise ValueError('unknown route policy scene: ' + str(scene_id))
        if not isinstance(policy, dict) or set(policy) - _POLICY_KEYS:
            raise ValueError('unsupported route authoring policy: ' + str(scene_id))
        for key in ('humans', 'distractors', 'phase_candidates'):
            if key not in policy:
                continue
            value = policy[key]
            if isinstance(value, bool) or not isinstance(value, int) or value < (1 if key == 'phase_candidates' else 0):
                raise ValueError(key + ' must be a non-boolean integer in its allowed range')
            if key == 'phase_candidates' and value > 4096:
                raise ValueError('phase_candidates exceeds the 4096-candidate authoring bound')
        if 'allow_corridor_patrol' in policy and not isinstance(policy['allow_corridor_patrol'], bool):
            raise ValueError('allow_corridor_patrol must be a boolean')
        for key in _POLICY_KEYS - {'humans', 'distractors', 'human_pair_separation', 'phase_candidates', 'allow_corridor_patrol'}:
            if key not in policy:
                continue
            value = policy[key]
            if (isinstance(value, (bool, np.bool_)) or
                    not isinstance(value, (int, float, np.integer, np.floating))):
                raise ValueError(key + ' must be a finite number')
            try:
                finite = math.isfinite(float(value))
            except (OverflowError, ValueError):
                finite = False
            if not finite:
                raise ValueError(key + ' must be a finite number')
        for prefix, minimum, target in (('human', 4., 8.), ('object', 1.5, 3.)):
            requested_minimum = policy.get(prefix + '_min_length_m', minimum)
            if requested_minimum < minimum:
                raise ValueError(prefix + ' route minimum cannot be lower than ' + str(minimum))
            if policy.get(prefix + '_target_length_m', target) < requested_minimum:
                raise ValueError(prefix + ' route target must be at least its minimum')
        if policy.get('human_min_extent_m', 1.5) <= 0:
            raise ValueError('human_min_extent_m must be positive')
        if policy.get('simplify_tolerance_m', 0.) < 0:
            raise ValueError('simplify_tolerance_m must be nonnegative')
        if policy.get('static_contact_margin_m', .12) < .02:
            raise ValueError('static_contact_margin_m must be at least .02m')
        if policy.get('human_min_area_per_length_m', 0.) < 0:
            raise ValueError('human_min_area_per_length_m must be nonnegative')
        if policy.get('human_pair_separation', 'spatial_v1') not in ('spatial_v1', 'timed_horizon_v1'):
            raise ValueError('unsupported human pair separation policy')
    return copy.deepcopy(scene_policies)


def _bounded_phase_proof(proof, limit=128):
    """Keep one failed route's proof, including its best tested phase."""
    result = {key: copy.deepcopy(value) for key, value in proof.items() if key != 'candidates'}
    records = proof.get('candidates', [])
    indices = list(range(max(0, len(records) - limit), len(records)))
    best = proof.get('best_tested_phase_s')
    best_index = next((i for i, record in enumerate(records) if record.get('phase_s') == best), None)
    if best_index is not None and best_index not in indices and indices:
        indices[0] = best_index
        indices.sort()
    result['candidates'] = [copy.deepcopy(records[index]) for index in indices]
    result.update(candidate_records_total=len(records), candidate_records_retained=len(indices),
                  candidate_records_truncated=len(records) > len(indices))
    return result


def _authored_trajectory(actor, route, support, human, height_mode):
    follows = height_mode in ('follow_support_y_v1', 'sparse_follow_support_y_v2')
    if human:
        heights = support['endpoint_support_y'] if follows else support['nav_y']
        offset = 0.
    else:
        provenance = actor['editor_provenance']
        offset = float(provenance['support_root_offset_m']) if 'support_root_offset_m' in provenance else (
            float(actor['trajectory']['waypoints'][0][1]) - float(provenance['support']['support_y']))
        floor = support['endpoint_support_y'] if follows else [support['support_y']] * len(route)
        heights = [height + offset for height in floor]
    return dict(type='waypoint_patrol', mode='loop',
                waypoints=[[float(p[0]), float(y), float(p[1])] for p, y in zip(route, heights)],
                speed=float(actor['trajectory']['speed']), phase=0., face_motion=human), offset


def revise_profiles(project, geometry_by_scene, *, seed=20261027, actor_catalog=None,
                    height_mode='constant', scene_policies=None, name_suffix='-long-loops'):
    """Return a separate editable project and placement diagnostics.

    Each geometry entry has ``data`` (the support-grid arrays), ``receipt``
    (including main_island_area_m2/support_scope), and optional ``source``
    provenance. Actors are drawn from the saved D3, retaining calibrated models,
    bounds, scale and grounding. No method-specific or evaluation-view input is
    used to choose routes.
    """
    scene_policies = _validate_scene_policies(project, scene_policies)
    revised = copy.deepcopy(project)
    revised['name'] = project['name'] + name_suffix
    report = dict(schema='campaign_editor_long_loop_draft_v1', seed=int(seed),
                  height_mode=height_mode, scenes=[])
    for scene_index, scene in enumerate(revised['scenes']):
        if not scene.get('enabled'):
            continue
        geometry = geometry_by_scene[scene['id']]
        scene_height_mode = height_mode
        if height_mode == 'mesh_follow_support_y_v1':
            scene_height_mode = 'constant' if scene['config']['habitat']['scene_path'].endswith('.gs.ply') else 'follow_support_y_v1'
        if height_mode == 'mesh_sparse_follow_support_y_v2':
            scene_height_mode = 'constant' if scene['config']['habitat']['scene_path'].endswith('.gs.ply') else 'sparse_follow_support_y_v2'
        data, metadata = geometry['data'], geometry['receipt']
        area = float(metadata['main_island_area_m2'])
        source = copy.deepcopy(scene['difficulty_profiles']['d3'])
        for group, candidates in (actor_catalog or {}).items():
            known = {a['editor_provenance']['model'] for a in source[group]}
            for item in candidates:
                if item['editor_provenance']['model'] in known:
                    continue
                candidate = copy.deepcopy(item)
                candidate['name'] = scene['id'] + '_' + candidate['name']
                source[group].append(candidate)
                known.add(candidate['editor_provenance']['model'])
        targets = dict(humans=min(4, max(1, math.ceil(area / 35.))),
                       distractors=min(8, max(4, math.ceil(area / 25.))))
        policy = scene_policies.get(scene['id'], {})
        for group in targets:
            if group in policy:
                targets[group] = policy[group]
        pair_policy = policy.get('human_pair_separation', 'spatial_v1')
        timed = []
        placed, accepted, trials = [], dict(humans=[], distractors=[]), []
        start = np.asarray(scene['start_pose'], float)[[0, 2]]
        used_models = set()
        for group in ('humans', 'distractors'):
            human = group == 'humans'
            # Keep the original qualified model order. Larger profiles will
            # retain these accepted actors byte-for-byte as exact prefixes.
            for actor_index, original in enumerate(source[group]):
                if len(accepted[group]) >= targets[group]:
                    break
                actor = copy.deepcopy(original)
                actor.get('editor_provenance', {}).pop('timed_separation', None)
                provenance = actor.get('editor_provenance', {})
                model = provenance.get('model')
                if not model or model in used_models:
                    raise ValueError('qualified unique model identity required: ' + actor['name'])
                radius = float(provenance['swept_horizontal_radius_m'])
                if human and radius < float(actor['body_radius']):
                    raise ValueError('route radius cannot understate the calibrated human envelope')
                phase_result = {}
                def temporal_filter(candidate, support):
                    from .timed_routes import choose_safe_phase
                    trajectory, _ = _authored_trajectory(original, candidate, support, True, scene_height_mode)
                    chosen, proof = choose_safe_phase(trajectory, radius, timed,
                        float(project['budget_seconds']), phase_candidates=policy.get('phase_candidates', 128))
                    phase_result.clear()
                    phase_result.update(trajectory=chosen, proof=proof, tested_trajectory=trajectory)
                    return chosen is not None
                sharing = human and pair_policy == 'timed_horizon_v1'
                route_options = dict(
                    min_length_m=policy.get('human_min_length_m' if human else 'object_min_length_m', 4. if human else 1.5),
                    target_length_m=policy.get('human_target_length_m' if human else 'object_target_length_m', 8. if human else 3.),
                    min_extent_m=policy.get('human_min_extent_m') if human else None,
                    seed=int(seed) + scene_index * 1000 + (0 if human else 500) + actor_index,
                    height_mode=scene_height_mode, route_filter=temporal_filter if sharing else None,
                    simplify_tolerance_m=policy.get('simplify_tolerance_m', 0.),
                    static_contact_margin_m=policy.get('static_contact_margin_m', .12),
                    min_area_per_length_m=policy.get('human_min_area_per_length_m', 0.) if human else 0.)
                route, evidence = plan_route(data, radius, start, placed, **route_options)
                corridor_accepted = False
                if route is None and human and policy.get('allow_corridor_patrol', False):
                    from .corridor_patrol import plan_corridor_patrol
                    loop_failure = evidence
                    route, evidence = plan_corridor_patrol(data, radius, start, placed,
                        min_unique_length_m=4., min_extent_m=2.5,
                        target_length_m=policy.get('human_target_length_m', 8.),
                        seed=route_options['seed'], height_mode=scene_height_mode,
                        static_contact_margin_m=route_options['static_contact_margin_m'],
                        simplify_tolerance_m=route_options['simplify_tolerance_m'],
                        route_filter=route_options['route_filter'])
                    evidence['simple_loop_failure'] = loop_failure
                    corridor_accepted = route is not None
                    if corridor_accepted:
                        evidence['human_route_search'] = 'spatial_corridor_fallback'
                if sharing:
                    if route is None:
                        spatial_failure = evidence
                        route, evidence = plan_route(data, radius, start, [], **route_options)
                        evidence['spatial_first_failure'] = spatial_failure
                        evidence['human_route_search'] = 'timed_fallback_after_spatial_failure'
                    elif not corridor_accepted:
                        evidence['human_route_search'] = 'spatial_first'
                trial = dict(kind='human' if human else 'object', name=actor['name'],
                             model=model, placed=route is not None, evidence=evidence)
                trials.append(trial)
                if route is None:
                    if sharing and phase_result:
                        trial['last_phase_attempt'] = dict(
                            trajectory=copy.deepcopy(phase_result['tested_trajectory']),
                            proof=_bounded_phase_proof(phase_result['proof']))
                    continue
                support = evidence['support']
                if human:
                    follows = scene_height_mode in ('follow_support_y_v1', 'sparse_follow_support_y_v2')
                    actor['root_height'] = .9 if follows else .9 + support['visual_nav_offset_m']
                    if actor['root_height'] <= 0 or not actor.get('grounding'):
                        raise ValueError('positive root height and qualified native skin grounding required')
                actor['trajectory'], root_offset = _authored_trajectory(original, route, support, human, scene_height_mode)
                if sharing:
                    actor['trajectory'] = phase_result['trajectory']
                    actor['editor_provenance']['timed_separation'] = phase_result['proof']
                    timed.append(dict(name=actor['name'], trajectory=copy.deepcopy(actor['trajectory']), radius=radius))
                actor['editor_provenance'].update(schema='long_loop_scene_draft_actor_v1',
                    support_root_offset_m=0. if human else root_offset,
                    support=copy.deepcopy(support), geometry=copy.deepcopy(geometry.get('source')),
                    support_scope=metadata['support_scope'],
                    route=dict(length_m=evidence['length_m'], extent_m=evidence['extent_m'],
                               area_m2=evidence['area_m2'], closed=True, height_mode=scene_height_mode,
                               static_contact_margin_m=evidence['static_contact_margin_m'],
                               min_area_per_length_m=evidence['min_area_per_length_m'],
                               area_per_length_m=evidence['area_per_length_m'],
                               closing_edge_checked=support['closing_edge_checked']))
                if 'route_topology' in evidence:
                    actor['editor_provenance']['route'].update(
                        route_topology=evidence['route_topology'],
                        unique_spatial_length_m=evidence['unique_spatial_length_m'])
                actor['editor_provenance'].pop('navigation_region_id', None)
                actor['editor_provenance'].pop('region_scope', None)
                if 'region_labels' in data:
                    indices = np.rint((route - data['origin']) / float(data['cell'])).astype(int)
                    actor['editor_provenance']['navigation_region_ids'] = sorted(set(
                        int(x) for x in data['region_labels'][tuple(indices.T)]))
                accepted[group].append(actor)
                used_models.add(model)
                placed.append(dict(route=route.tolist(), radius=radius, closed=True))
        scene['difficulty_profiles'] = dict(d0=dict(humans=[], distractors=[]))
        for level, fraction in (('d1', 1 / 3), ('d2', 2 / 3), ('d3', 1.)):
            scene['difficulty_profiles'][level] = {
                group: copy.deepcopy(values[:math.ceil(len(values) * fraction)])
                for group, values in accepted.items()}
        counts = {level: {group: len(actors) for group, actors in profile.items()}
                  for level, profile in scene['difficulty_profiles'].items()}
        shortfalls = [f'{group}: {len(accepted[group])}/{target} long loops accepted'
                      for group, target in targets.items() if len(accepted[group]) < target]
        report['scenes'].append(dict(scene_id=scene['id'], floor_area_m2=area,
            height_mode=scene_height_mode,
            authoring_policy=copy.deepcopy(policy),
            requested_d3=targets, achieved=counts, shortfalls=shortfalls, trials=trials,
            geometry_scope=metadata['support_scope'],
            difficulty_scope='Authored nested levels; actual exposure ordering requires separate fixed-camera measurement.'))
    return revised, report
