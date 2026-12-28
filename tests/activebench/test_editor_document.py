"""Editor contracts: real settings, immutable exports and exact trajectory geometry."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from activebench.editor.document import (new_project, validate_project, compile_scene,
    export_project, load_project, import_recorded_human, collision_requirements)
from activebench.editor.catalog import build_catalog
from activebench.humans import RecordedHumanTrajectory
from activebench.configuration import file_digest


@pytest.fixture
def config(tmp_path):
    stage = tmp_path / 'stage.glb'
    stage.write_bytes(b'fixture; rendering deliberately not invoked')
    return dict(habitat=dict(scene_path=str(stage), width=640, height=480, hfov=75.),
        campaign=dict(scene='test-room', difficulty='dyn', protocol='retained-test-protocol'),
        seed=7, trajectory_seed=11, start_pose=[1., 1.2, 3., .2, -.1],
        motion=dict(speed=.5, yaw_rate_deg=60., pitch_rate_deg=50.),
        episode=dict(clock_mode='realtime_wall_v1', max_sim_time=2., capture_cost=0.,
            reconstruction_interval=.1, stream_observations=True, collision='none',
            realtime=dict(scheduling='overlap', rgb_hz=10., cleanup_grace_s=17.)),
        imu=dict(frequency=100.),
        distractors=[dict(name='chair', object_template='chair', trajectory=dict(
            type='waypoint_patrol', waypoints=[[0., 1., 0.], [2., 1., 0.]], speed=.2, mode='pingpong'))],
        humans=[])


def human():
    return dict(name='walker', asset='person.urdf', motion='walk.pkl', appearance='custom',
        root_height=.9, body_radius=.6, body_height=1.8, gait_phase=.2,
        trajectory=dict(type='waypoint_patrol', waypoints=[[0., 0., 0.], [.07, 0., 0.], [.07, 0., .09]],
                        speed=1., mode='pingpong'))


def test_four_profiles_independent_and_native_settings_preserved(config, tmp_path):
    original = copy.deepcopy(config)
    project = new_project([config])
    scene = project['scenes'][0]
    assert set(scene['difficulty_profiles']) == {'d0', 'd1', 'd2', 'd3'}
    assert scene['difficulty_profiles']['d0'] == dict(distractors=[], humans=[])
    scene['difficulty_profiles']['d1']['distractors'][0]['trajectory']['speed'] = .3
    assert scene['difficulty_profiles']['d2']['distractors'][0]['trajectory']['speed'] == .2
    scene['constraints'].update(max_speed_m_s=.9, max_yaw_rate_deg_s=80.)
    payload = compile_scene(project, scene['id'], 'd1', tmp_path / 'tracks')
    assert payload['habitat'] == original['habitat']
    assert payload['imu'] == original['imu']
    assert payload['episode']['realtime'] == original['episode']['realtime']
    assert payload['motion']['speed'] == .9
    assert payload['motion']['yaw_rate_deg'] == 80.
    assert payload['motion']['pitch_rate_deg'] == 50.
    assert config == original
    assert payload['editor']['collision_validation']['requires_prepare_collision']
    assert not payload['editor']['collision_validation']['clearance_verified']


@pytest.mark.parametrize('mutation', [
    # an unsupported key (max_acceleration_m_s2 is a declared motion dynamics constraint since 2026-11-09)
    lambda p: p['scenes'][0]['constraints'].update(max_snap_m_s4=1.),
    lambda p: p['scenes'][0]['constraints'].pop('max_jerk_m_s3'),
    lambda p: p['scenes'][0]['constraints'].update(max_acceleration_m_s2=.1),
    lambda p: p['scenes'][0]['constraints'].update(body_radius_m=0.),
    lambda p: p['scenes'][0]['start_pose'].__setitem__(0, float('nan')),
    lambda p: p['scenes'][0]['difficulty_profiles']['d0']['distractors'].append({'name': 'forbidden'}),
    lambda p: p['scenes'][0]['difficulty_profiles'].pop('d3'),
    lambda p: p['scenes'][0]['evaluation']['regional']['views'].append(dict(position=[0,0,0],yaw=0,pitch=0,label='clean')),
])
def test_invalid_project_rejected(config, mutation):
    project = new_project([config])
    mutation(project)
    with pytest.raises(ValueError):
        validate_project(project)


def test_human_compile_turning_knots_full_horizon_and_determinism(config, tmp_path):
    p = new_project([config])
    s = p['scenes'][0]
    h = human()
    h['editor_provenance'] = dict(explicit_conversion=True)
    h['kind'] = 'human'
    s['difficulty_profiles']['d1']['humans'] = [h]
    a = compile_scene(p, s['id'], 'd1', tmp_path / 'a')
    b = compile_scene(p, s['id'], 'd1', tmp_path / 'b')
    ta, tb = a['humans'][0]['trajectory'], b['humans'][0]['trajectory']
    assert ta['sha256'] == tb['sha256']
    assert 'editor_provenance' not in a['humans'][0]
    track = RecordedHumanTrajectory(ta)
    times, positions, headings, _, metadata = track.data
    assert times[0] == 0 and times[-1] == 2.
    assert np.any(np.isclose(times, .07, atol=1e-14))
    assert np.any(np.isclose(times, .16, atol=1e-14))
    assert np.allclose(track.pose_at(.07)[0], [.07, 0., 0.])
    assert np.allclose(track.pose_at(.10)[0], [.07, 0., .03])
    assert np.allclose(track.pose_at(.19)[0], [.07, 0., .06])
    assert headings[0, 0] == pytest.approx(0.)
    assert track.pose_at(.10)[1] == pytest.approx(-np.pi/2)
    assert metadata['turning_knots_included']
    assert h['trajectory']['type'] == 'waypoint_patrol'


def test_export_layout_manifest_hashes_and_reopen(config, tmp_path):
    p = new_project([config])
    p['scenes'][0]['evaluation']['uniform']['points'] = [[1., 1.2, 3.]]
    out = tmp_path / 'export'
    result = export_project(p, out)
    assert sorted(x.name for x in out.iterdir()) == ['campaign.yaml', 'configs', 'evaluation', 'provenance', 'trajectories']
    assert load_project(out) == p
    recipe = yaml.safe_load((out / 'campaign.yaml').read_text())
    assert len(recipe['configs']) == 4
    assert len(list((out / 'configs').glob('*.yaml'))) == 4
    assert recipe['evaluation_assets'] == 'evaluation/prepared/assets'
    assert recipe['regional_assets'] == 'evaluation/prepared/regional'
    assert recipe['evaluation']['test-room']['uniform']['points'] == [[1., 1.2, 3.]]
    assert result['validation']['status'] == 'pending_simulator_validation'
    for relative, sha in result['manifest']['files'].items():
        assert file_digest(out / relative) == sha
    assert result['manifest']['external_asset_identities'][config['habitat']['scene_path']]['sha256'] == file_digest(config['habitat']['scene_path'])
    assert not any(x.suffix in ('.png', '.jpg', '.glb', '.ply') for x in out.rglob('*'))
    with pytest.raises(FileExistsError):
        export_project(p, out)


def test_recorded_human_import_explicit_and_short_horizon_rejected(config, tmp_path):
    p = new_project([config]);s=p['scenes'][0]
    s['difficulty_profiles']['d1']['humans'] = [human()]
    compiled = compile_scene(p, s['id'], 'd1', tmp_path / 'tracks')
    h = compiled['humans'][0]
    converted = import_recorded_human(h, max_waypoints=8)
    assert converted['conversion']['approximate']
    assert converted['conversion']['source'] == h['trajectory']
    assert len(converted['human']['trajectory']['waypoints']) == 8
    s['difficulty_profiles']['d1']['humans'] = [h]
    p['budget_seconds'] = 3.
    with pytest.raises(ValueError, match='full acquisition horizon'):
        compile_scene(p, s['id'], 'd1', tmp_path / 'later')


def test_changed_body_requires_real_matching_proxy(config, tmp_path):
    proxy = tmp_path / 'proxy.npz'
    np.savez(proxy, schema=np.asarray('activebench_frozen_voxel_collision_v1'), proxyrecipe=np.asarray(json.dumps(dict(qualified_for_runtime=True, body_radius_m=.15, contact_margin_m=.005))))
    config['episode'].update(collision='swept3d_v1', collision_config=dict(proxy_path=str(proxy),
        proxy_sha256=file_digest(proxy), body_radius_m=.15, contact_margin_m=.005))
    p = new_project([config]);s=p['scenes'][0]
    assert not collision_requirements(config, s['constraints'])['requires_prepare_collision']
    s['constraints']['body_radius_m'] = .2
    payload = compile_scene(p, s['id'], 'd0', tmp_path / 't')
    assert payload['episode']['collision_config']['body_radius_m'] == .2
    assert payload['editor']['collision_validation']['requires_prepare_collision']
    assert payload['editor']['collision_validation']['clearance_verified'] is False


def test_catalog_import_and_standalone_discovery(config, tmp_path):
    folder = tmp_path / 'inputs';folder.mkdir()
    (folder / 'scene.yaml').write_text(yaml.safe_dump(config))
    c = build_catalog(configs_dir=folder, dataset_roots=[])
    assert len(c['scenes']) == 1
    assert c['scenes'][0]['enabled'] is True
    assert c['presets']['objects'][0]['object_template'] == 'chair'
    root = tmp_path / 'data';(root / 'scenes').mkdir(parents=True)
    (root / 'scenes' / 'room.glb').write_bytes(b'mesh')
    cat = tmp_path / 'catalog.yaml'
    cat.write_text(yaml.safe_dump(dict(schema_version=1, datasets=dict(local=dict(
        capability='habitat', root='scenes', discovery=dict(scene_glob='*.glb'))))))
    d = build_catalog(dataset_roots=[root], catalog_path=cat)
    assert d['scenes'][0]['id'] == 'room'
    assert d['scenes'][0]['enabled'] is False
    assert d['scenes'][0]['config']['episode']['clock_mode'] == 'realtime_wall_v1'
    assert d['scenes'][0]['config']['editor_catalog']['start_status'].startswith('unvalidated')
    assert d['presets'] == dict(objects=[], humans=[])


def test_named_dynamic_import_fills_new_profiles_and_deduplicates_real_asset(config, tmp_path):
    config['campaign']['difficulty'] = 'd1'
    alias = tmp_path / 'alias.glb'
    alias.symlink_to(config['habitat']['scene_path'])
    other = copy.deepcopy(config)
    other['habitat']['scene_path'] = str(alias)
    project = new_project([config, other])
    assert len(project['scenes']) == 1
    profiles = project['scenes'][0]['difficulty_profiles']
    assert profiles['d2']['distractors'] == profiles['d1']['distractors']
    assert profiles['d3']['distractors'] == profiles['d1']['distractors']
    profiles['d2']['distractors'][0]['name'] = 'edited'
    assert profiles['d3']['distractors'][0]['name'] == 'chair'


@pytest.mark.parametrize('stratum', ['level','lookup','lookdown','route','up','down','edited'])
def test_actual_regional_sampler_strata_roundtrip(config, stratum):
    project = new_project([config])
    project['scenes'][0]['evaluation']['regional']['views'] = [dict(position=[1.,2.,3.], yaw=0., pitch=0., stratum=stratum)]
    assert validate_project(project)['scenes'][0]['evaluation']['regional']['views'][0]['stratum'] == stratum


def test_legacy_dyn_import_initializes_nested_profiles_without_claiming_occlusion(config):
    config['distractors'] = [dict(copy.deepcopy(config['distractors'][0]), name='object-%d' % i) for i in range(3)]
    config['humans'] = [dict(human(), name='human-%d' % i) for i in range(3)]
    scene = new_project([config])['scenes'][0]
    for level, difficulty in enumerate(('d1','d2','d3'),start=1):
        profile = scene['difficulty_profiles'][difficulty]
        assert [a['name'] for a in profile['distractors']] == ['object-%d' % i for i in range(level)]
        assert [a['name'] for a in profile['humans']] == ['human-%d' % i for i in range(level)]
    descriptor = scene['difficulty_initialization']
    assert descriptor['explicit_profiles'] == []
    assert descriptor['ordering_status'].startswith('unmeasured')
    scene['difficulty_profiles']['d1']['humans'][0]['trajectory']['speed'] = .7
    assert scene['difficulty_profiles']['d3']['humans'][0]['trajectory']['speed'] == 1.


@pytest.mark.parametrize('explicit_first', [False,True])
def test_explicit_profiles_survive_legacy_and_static_import_order(config,explicit_first):
    legacy = copy.deepcopy(config)
    legacy['distractors'] = [dict(copy.deepcopy(config['distractors'][0]),name='legacy-%d' % i) for i in range(3)]
    explicit = copy.deepcopy(config)
    explicit['campaign']['difficulty'] = 'd2'
    explicit['distractors'][0]['name'] = 'exact-explicit'
    static = copy.deepcopy(config);static['campaign']['difficulty'] = 'd0';static['distractors']=[]
    inputs = [explicit,legacy,static] if explicit_first else [legacy,static,explicit]
    scene = new_project(inputs)['scenes'][0]
    assert scene['difficulty_profiles']['d2']['distractors'] == explicit['distractors']
    assert len(scene['difficulty_profiles']['d1']['distractors']) == 1
    assert len(scene['difficulty_profiles']['d3']['distractors']) == 3
    assert scene['difficulty_initialization']['explicit_profiles'] == ['d2']


def test_explicit_empty_profile_is_preserved(config):
    explicit = copy.deepcopy(config);explicit['campaign']['difficulty']='d1';explicit['distractors']=[]
    scene = new_project([explicit,config])['scenes'][0]
    assert scene['difficulty_profiles']['d1'] == dict(distractors=[],humans=[])


def test_optional_surface_sampler_overrides_and_none_roundtrip(config, tmp_path):
    project = new_project([config])
    overrides = dict(grid_spacing=10.,num_heights=1,yaw_bins=2,pitches_deg=[0.],points_per_frame=128)
    project['scenes'][0]['evaluation']['surface'] = overrides
    validated = validate_project(project)
    assert validated['scenes'][0]['evaluation']['surface'] == overrides
    result = export_project(project, tmp_path / 'with-surface')
    assert result['manifest']['evaluation']['test-room']['surface'] == overrides
    project['scenes'][0]['evaluation']['surface'] = None
    assert validate_project(project)['scenes'][0]['evaluation']['surface'] == {}


@pytest.mark.parametrize('bad', [dict(grid_spacing=-1.), dict(voxel_size=0.),dict(margin=-.1),
    dict(min_depth=2.,max_depth=1.),dict(min_view_cos=1.1),dict(yaw_bins=0),dict(num_heights=True),
    dict(points_per_frame=-1),dict(pitches_deg=[]),dict(pitches_deg=[91.]),dict(seed=-1),dict(unapplied_setting=3)])
def test_invalid_surface_overrides_are_rejected(config, bad):
    project = new_project([config])
    project['scenes'][0]['evaluation']['surface'] = bad
    with pytest.raises(ValueError,match='surface'):
        validate_project(project)


def test_discovery_never_resets_saved_selection(config, tmp_path):
    scene_root = Path(config['habitat']['scene_path']).parent
    catalog_path = tmp_path / 'discovery.yaml'
    catalog_path.write_text(yaml.safe_dump(dict(schema_version=1,datasets=dict(local=dict(
        capability='habitat',root=str(scene_root),discovery=dict(scene_glob='*.glb'))))))
    catalog = build_catalog(dataset_roots=[scene_root],catalog_path=catalog_path)
    assert catalog['project']['scenes'][0]['enabled'] is False
    saved = catalog['project'];saved['scenes'][0]['enabled'] = True
    path = tmp_path / 'saved.yaml';path.write_text(yaml.safe_dump(saved))
    assert load_project(path)['scenes'][0]['enabled'] is True


@pytest.mark.parametrize('group,key', [('regional','severe_count'),('regional','clean_count'),
    ('regional','candidate_count'),('regional','severe_threshold'),('uniform','min_valid_fraction')])
def test_sampler_zero_boundaries_rejected_before_jobs(config,group,key):
    project = new_project([config])
    project['scenes'][0]['evaluation'][group][key] = 0
    with pytest.raises(ValueError):
        validate_project(project)


def test_sampler_positive_count_and_fraction_boundaries_accepted(config):
    project = new_project([config]); evaluation = project['scenes'][0]['evaluation']
    evaluation['uniform']['min_valid_fraction'] = 1.
    evaluation['regional'].update(severe_count=1,clean_count=1,candidate_count=1,severe_threshold=1.)
    assert validate_project(project)['scenes'][0]['evaluation'] == evaluation


def test_a_project_carrying_a_retired_dynamics_model_is_refused(config, tmp_path):
    """Review fix 3 (v2): compile_scene replaces an imported motion.dynamics block with the current model's declaration
    of the dynamics constraints, so a project saved with jerk_limited_bspline_v1 blocks exported v2 episodes stamped
    with that project's digest. validate_project now validates every scene's declared block (the retirement message);
    the current model still compiles."""
    from activebench.motion_dynamics import MODEL, MotionDynamics
    project = new_project([config])
    scene = project['scenes'][0]
    scene['config']['motion']['dynamics'] = dict(MotionDynamics().declaration(), model='jerk_limited_bspline_v1')
    with pytest.raises(ValueError, match='scene test-room config: .*jerk_limited_bspline_v1 is retired'):
        validate_project(project)
    with pytest.raises(ValueError, match='retired'):
        compile_scene(project, scene['id'], 'd0', tmp_path / 'tracks')
    scene['config']['motion']['dynamics'] = MotionDynamics().declaration()
    payload = compile_scene(project, scene['id'], 'd0', tmp_path / 'tracks')
    assert payload['motion']['dynamics']['model'] == MODEL


@pytest.mark.parametrize('model', ['jerk_limited_bspline_v2', 'jerk_limited_bspline_v3'])
def test_export_preserves_explicit_dynamics_model(config, tmp_path, model):
    from activebench.motion_dynamics import MotionDynamics
    config['motion']['dynamics'] = MotionDynamics(model=model).declaration()
    project = new_project([config])
    scene = project['scenes'][0]
    scene['constraints']['max_acceleration_m_s2'] = 4.
    payload = compile_scene(project, scene['id'], 'd0', tmp_path / model)
    assert payload['motion']['dynamics']['model'] == model
    assert payload['motion']['dynamics']['max_acceleration_m_s2'] == 4.


def test_new_dynamics_declaration_stays_v2(config, tmp_path):
    from activebench.motion_dynamics import MotionDynamics
    from activebench.editor.document import DYNAMICS_KEYS
    project = new_project([config])
    scene = project['scenes'][0]
    defaults = MotionDynamics().declaration()
    for key, (name, sub) in DYNAMICS_KEYS.items():
        scene['constraints'][key] = (defaults[sub] if sub else defaults)[name]
    payload = compile_scene(project, scene['id'], 'd0', tmp_path / 'new')
    assert payload['motion']['dynamics']['model'] == 'jerk_limited_bspline_v2'
