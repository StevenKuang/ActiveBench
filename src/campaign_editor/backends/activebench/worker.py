"""Single-job Habitat worker. JSON files keep renderer logs out of the API."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import traceback
import sys

import numpy as np
import yaml

from campaign_editor.backends.activebench.document import compile_scene, import_recorded_human, validate_project
from campaign_editor.paths import local_path


def _scene(project, sid):
    return next(s for s in project['scenes'] if s['id'] == sid)


def _compile(project, scene, directory):
    return {d: compile_scene(project, scene['id'], d, directory / d)
            for d in ('d0', 'd1', 'd2', 'd3')}


def simulator(payload):
    from activebench.episode import EpisodeSpec
    from activebench.sim import DynamicSceneSim
    return DynamicSceneSim(EpisodeSpec.from_dict(payload).scene)


def geometry(scene, difficulty, time_s, duration=None, trajectory_seed=0):
    import habitat_sim
    from campaign_editor.backends.activebench.motion import geometry_motion, motion_pose
    habitat = scene['config']['habitat']
    path = local_path(habitat['scene_path'])
    navmesh = navigation_path(habitat)
    pf = habitat_sim.PathFinder()
    loaded = navmesh is not None and navmesh.is_file() and pf.load_nav_mesh(str(navmesh))
    fallback = None
    if not loaded and not path.is_file():
        # Dataset handles resolve their navigation mesh through the configured
        # simulator dataset rather than an adjacent filename.
        payload = copy.deepcopy(scene['config'])
        payload.update(distractors=[],humans=[])
        payload['habitat'].update(width=32,height=32)
        fallback = simulator(payload)
        pf = fallback.env.sim.pathfinder
        loaded = pf.is_loaded
        handle = fallback.env.sim.get_stage_initialization_template().render_asset_handle
        if Path(handle).is_file():
            path = Path(handle)
    vertices = np.asarray(pf.build_navmesh_vertices()) if loaded else np.empty((0, 3))
    triangles = np.asarray(pf.build_navmesh_vertex_indices()).reshape(-1) if loaded else np.empty(0, dtype=int)
    bounds = [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()] if len(vertices) else None
    if fallback is not None:
        fallback.close()
    if duration is None:
        duration = scene['config'].get('episode', {}).get('max_sim_time', 300.)
    profiles = geometry_motion(scene, duration, trajectory_seed)
    for actors in profiles.values():
        for actor in actors:
            position, yaw = motion_pose(actor['motion'], time_s)
            actor.update(position=np.asarray(position).tolist(), yaw=float(yaw))
    result = dict(vertices=vertices.tolist(), triangles=triangles.tolist(), bounds=bounds,
                  scene_kind='gaussian' if str(path).endswith('.gs.ply') else 'mesh',
                  actors=profiles[difficulty], actor_profiles=profiles, navmesh_available=bool(loaded), navmesh_path=str(navmesh) if navmesh else None,
                  geometry_scope='navigation floor triangles; not physical collision geometry')
    if path.is_file() and (path.suffix == '.glb' or str(path).endswith('.gs.ply')):
        result['_assets'] = {'scene_url': str(path.absolute())}
    if not loaded:
        result['diagnostics'] = ['No adjacent navmesh. Load appearance for viewing; placement and validation still require real geometry.']
    return result


def navigation_path(habitat):
    """Follow explicit stage navigation without guessing the old model sidecar."""
    path = local_path(habitat['scene_path'])
    if path.is_file() and path.name.endswith('.stage_config.json'):
        from .assets import _json
        declared = _json(path).get('nav_asset')
        if declared in (None, '', 'NONE', 'none'):
            return None
        if not isinstance(declared, str):
            raise ValueError('Stage nav_asset must be a path string')
        return (path.parent / Path(declared).expanduser()).resolve()
    return (path.with_name(path.name.removesuffix('.gs.ply') + '.navmesh')
            if str(path).endswith('.gs.ply') else path.with_suffix('.navmesh'))


def validate_start(sim, payload, scene, *, dt=.05):
    """Reuse the runtime's exact static identity and initial collision gate."""
    from activebench.episode import EpisodeSpec
    from activebench.realtime_runner import RealtimeEpisodeRunner
    spec = EpisodeSpec.from_dict(payload)
    if spec.collision != 'swept3d_v1':
        return dict(valid=False, status='collision_preparation_required', reasons=['Prepare a qualified swept3d collision resource first.'])
    owner = SimpleNamespace(spec=spec, sim=sim, pose=spec.resolved_start_pose(sim.start_pose()),
                            _emit=lambda *args, **kwargs: None)
    try:
        RealtimeEpisodeRunner._prepare_collision(owner)
    except ValueError as exc:
        return dict(valid=False,status='failed_initial_or_resource_gate',reasons=[str(exc)])
    window = scene['constraints']['startup_clearance_window_s']
    events = []
    for t0 in np.arange(0., window, dt):
        t1 = min(window, float(t0)+dt)
        gate = owner.collider.sweep(owner.pose.position, owner.pose.position,
            dynamic_obstacles=sim.collision_obstacles(float(t0), t1))
        if gate['blocked']:
            events.append(dict(start_s=float(t0),end_s=t1,collision=gate))
            if len(events) == 20:
                break
    # Navigation checks certify floor-root segments only, never full skinned meshes.
    paths = []
    pf = sim.env.sim.pathfinder
    for human in spec.scene.humans:
        from activebench.human_navigation import HumanNavigation
        track = human.build_trajectory()
        positions = track.data[1][:, track.index]
        try:
            navigation = HumanNavigation(pf, float(positions[0,1]), human.body_radius)
            unsafe = [i for i in range(len(positions)-1) if not navigation.segment_safe(positions[i], positions[i+1])]
            paths.append(dict(name=human.name,valid=not unsafe,unsafe_segments=unsafe[:20],
                              scope='floor-root navmesh with declared body-radius clearance; not animated mesh collision'))
        except (ValueError, RuntimeError) as exc:
            paths.append(dict(name=human.name,valid=False,error=str(exc)))
    return dict(valid=not events and all(p['valid'] for p in paths),
                status='passed' if not events and all(p['valid'] for p in paths) else 'failed',
                startup_window_s=window, interval_s=dt, contacts=events, human_paths=paths,
                initial_sphere_clear=True, geometry_scope=owner._collision_setup['geometry_scope'],
                rigid_path_scope='conservative moving bounds checked against stationary start; rigid/static scene intersections are not certified')


def run_job(request, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    project = validate_project(request['project'])
    operation = request['operation']
    if operation == 'prepare_coverage_reference':
        # The flyable coverage reference alone, under the declared reference interpreter (torch with CUDA).
        from campaign_editor.backends.activebench.evaluation import prepare_coverage_reference
        return prepare_coverage_reference(project,request['compiled_configs_by_scene'],Path(request['destination']),
            coverage_reference_recipe=request.get('coverage_reference_recipe','current'))
    if operation == 'prepare_export_references':
        from campaign_editor.backends.activebench.evaluation import prepare_fixed_references
        return prepare_fixed_references(project,request['compiled_configs_by_scene'],Path(request['destination']),simulator,
            coverage_reference_recipe=request.get('coverage_reference_recipe','current'),
            coverage_references=request.get('coverage_references'))
    scene = _scene(project, request['scene_id'])
    difficulty = request.get('difficulty', 'd1')
    time_s = float(request.get('time_s', 0.))
    if not np.isfinite(time_s) or not 0 <= time_s <= project['budget_seconds']:
        raise ValueError('preview time is outside the campaign horizon')
    operation = request['operation']
    if operation == 'geometry':
        return geometry(scene, difficulty, time_s, project['budget_seconds'], project['trajectory_seed'])
    if operation == 'motion':
        from campaign_editor.backends.activebench.motion import geometry_motion, motion_pose
        profiles = geometry_motion(scene, project['budget_seconds'], project['trajectory_seed'])
        for actors in profiles.values():
            for actor in actors:
                position, yaw = motion_pose(actor['motion'], time_s)
                actor.update(position=position, yaw=yaw)
        return dict(actor_profiles=profiles, actors=profiles[difficulty], scene_id=scene['id'],
                    difficulty=difficulty, time_s=time_s, trajectory_seed=project['trajectory_seed'],
                    preview_scope='Exact simulator actor root trajectories; placeholder geometry is not an articulated-body or physical collision preview.')
    if operation == 'editable_path':
        kind = request.get('actor_kind')
        if kind not in ('human','object'):
            raise ValueError('unknown actor kind')
        actors = scene['difficulty_profiles'][difficulty]['humans' if kind == 'human' else 'distractors']
        index = request.get('actor_index')
        if type(index) is not int or not 0 <= index < len(actors):
            raise ValueError('actor index is out of range')
        actor = actors[index]
        if kind == 'human':
            converted = import_recorded_human(actor)
            return dict(trajectory=converted['human']['trajectory'], provenance=converted['conversion'])
        from activebench.distractors import make_trajectory, CircleOrbit
        built = make_trajectory(actor['trajectory'],seed=project['trajectory_seed']+index)
        if isinstance(built,CircleOrbit):
            period = 2*np.pi/abs(built.angular_speed)
            points = [built.pose_at(t)[0].tolist() for t in np.linspace(0,period,32,endpoint=False)]
            speed = abs(built.angular_speed)*built.radius
            mode = 'loop'
        else:
            points, speed, mode = built.waypoints.tolist(), built.speed, built.mode
        return dict(trajectory=dict(type='waypoint_patrol',waypoints=points,speed=speed,mode=mode,phase=0.,face_motion=True),
                    provenance=dict(approximate=True,source=actor['trajectory'],policy='explicit conversion to editable polyline'))
    if operation == 'validate_export':
        payload = request['compiled_configs_by_scene'][scene['id']][difficulty]
        sim = simulator(payload)
        try:
            return validate_start(sim,payload,scene)
        finally:
            sim.close()
    if operation == 'preview':
        # A paired frame uses one condition only. Compiling other conditions
        # also generates their full-horizon human recordings, which neither
        # this frame nor its native clean/human-attribution passes consume.
        configs = {difficulty: compile_scene(project, scene['id'], difficulty,
                                             directory / 'trajectories' / difficulty)}
    else:
        configs = _compile(project, scene, directory / 'trajectories')
    if operation == 'sample_regional':
        from campaign_editor.backends.activebench.evaluation import sample_regional
        return sample_regional(simulator, configs, scene, project=project)
    if operation == 'measure_regional':
        from campaign_editor.backends.activebench.evaluation import measure_current_regional
        return measure_current_regional(simulator, configs, scene, project=project)
    if operation == 'prepare_references':
        from campaign_editor.backends.activebench.evaluation import prepare_fixed_references
        # This button prepares the selected scene; exports use the reproduction CLI for all scenes.
        selected = copy.deepcopy(project)
        for candidate in selected['scenes']:
            candidate['enabled'] = candidate['id'] == scene['id']
        return prepare_fixed_references(selected, {scene['id']: configs}, directory / 'references', simulator)
    if operation == 'prepare_collision':
        from activebench.collision_builder import main as build_proxy
        payload = configs['d0']
        config_path = directory / 'collision-input.yaml'
        config_path.write_text(yaml.safe_dump(payload,sort_keys=False))
        target = directory / 'collision.npz'
        limits = scene['constraints']
        args = ['--config', str(config_path), '--out', str(target),
                '--body-radius', str(limits['body_radius_m']), '--contact-margin', str(limits['contact_margin_m'])]
        if str(payload['habitat']['scene_path']).endswith('.gs.ply'):
            args += ['--geometry-model', 'gs_ellipsoid_union_v1']
        build_proxy(args)
        receipt = json.loads(target.with_suffix('.receipt.json').read_text())
        episode = copy.deepcopy(scene['config']['episode'])
        episode.update(collision='swept3d_v1', collision_config=dict(proxy_path=str(target.absolute()),
            proxy_sha256=receipt['sha256'], body_radius_m=limits['body_radius_m'], contact_margin_m=limits['contact_margin_m']))
        return dict(config_updates=dict(episode=episode), receipt=receipt)
    payload = configs[difficulty]
    if operation == 'sample_uniform' or (operation == 'preview' and request.get('uniform_cube')):
        from campaign_editor.backends.activebench.evaluation import sample_uniform, cube_payload
        payload = cube_payload(configs[difficulty] if operation == 'preview' else configs['d0'], scene)
        if operation == 'preview':
            payload['distractors'] = configs[difficulty]['distractors']
            payload['humans'] = configs[difficulty]['humans']
    sim = simulator(payload)
    try:
        if operation == 'sample_uniform':
            return sample_uniform(sim, scene)
        if operation == 'validate':
            return validate_start(sim, payload, scene)
        if operation == 'preview':
            from activebench.common.camera import CameraPose
            from activebench.common.image import save_rgb_png
            pose = np.asarray(request.get('pose', scene['start_pose']), dtype=float)
            if pose.shape != (5,) or not np.isfinite(pose).all():
                raise ValueError('preview pose must be finite XYZ/yaw/pitch')
            frame = sim.observe(CameraPose.from_xyz_yaw_pitch(pose[:3],pose[3],pose[4]),time_s,include_clean=True,include_mask=True)
            # Classification uses the existing front-of-clean depth rule, not RGB differences.
            mask = (frame['depth_clean'] - frame['depth']) > .005
            files = {}
            for key, pixels in [('rgb_url',frame['rgb']),('clean_url',frame['rgb_clean']),('mask_url',np.repeat(mask[...,None],3,axis=2).astype(np.uint8)*255)]:
                path = directory / (key + '.png')
                save_rgb_png(path, pixels[...,:3])
                files[key] = str(path.absolute())
            return dict(time_s=time_s,pose=pose.tolist(),occlusion_fraction=float(mask.mean()),_assets=files,
                        occlusion_rule='clean_depth - dynamic_depth > 0.005m',
                        human_occlusion_fraction=float((mask & frame['human_mask']).mean()) if 'human_mask' in frame else None)
        raise ValueError('unknown operation: ' + operation)
    finally:
        sim.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run_job(json.loads(args.request.read_text()),args.output.parent)
        payload = dict(ok=True,result=result)
    except BaseException as exc:
        traceback.print_exc()
        payload = dict(ok=False,error=type(exc).__name__ + ': ' + str(exc))
    payload['provenance'] = dict(python_executable=sys.executable,python_version=sys.version)
    if 'habitat_sim' in sys.modules:
        module = sys.modules['habitat_sim']
        payload['provenance']['habitat_sim'] = dict(path=getattr(module,'__file__',None),version=getattr(module,'__version__',None))
    args.output.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    return 0 if payload['ok'] else 1

if __name__ == '__main__':
    raise SystemExit(main())
