"""Explicit metric scene migration preserves physical settings and source data."""
import copy
from pathlib import Path

import numpy as np
import pytest

from campaign_editor.backends.activebench.calibration import calibrate_scene
from campaign_editor.backends.activebench.calibration_assets import create_calibrated_stage
from campaign_editor.backends.activebench.document import new_project, validate_project
from campaign_editor.backends.activebench.measurements import attach_measurement
from test_editor_calibration_assets import glb
from test_editor_document import human


@pytest.fixture
def draft(tmp_path):
    source, sha, original, *_ = glb(tmp_path)
    binding = create_calibrated_stage(source, tmp_path / 'calibrated', .5, sha)
    config = dict(habitat=dict(scene_path=str(source), scene_dataset_config_file='default',
        width=640, height=480, hfov=90., sensor_height=1.4, near_plane=.1, far_plane=20.),
        campaign=dict(scene='castle',difficulty='d0'), seed=13,trajectory_seed=29,
        start_pose=[-2.,1.2,4.,.4,-.2], motion=dict(speed=.6,yaw_rate_deg=70.,pitch_rate_deg=50.),
        episode=dict(max_sim_time=10.,clock_mode='realtime_wall_v1',collision='none'))
    p = new_project([config]);scene=p['scenes'][0]
    scene['start_pose']=[1.,1.5,3.,.5,-.3]
    walker=human();walker.update(root_height=.81,body_radius=.3,body_height=1.62,uniform_scale=.9,
        grounding=dict(schema='native_gait_skin_floor_v1',offsets_y_m=[.01]*130,
            reference_root_height_m=.9,asset_hashes={str(i):'0'*64 for i in range(4)}))
    box=dict(name='box',object_template='unchanged-template',scale=.8,object_diag_m=.7,
        trajectory=dict(type='waypoint_patrol',waypoints=[[2.,.4,6.],[4.,.4,7.]],speed=.2,
                        phase=3.,mode='loop',face_motion=True))
    circle=dict(name='orbit',object_template='unchanged-circle',scale=1.1,
        trajectory=dict(type='circle',center=[2.,1.,4.],radius=2.,angular_speed=.3,phase=.5))
    random=dict(name='seeded',object_template='unchanged-random',object_diag_m=.5,
        trajectory=dict(type='random_walk',bounds_min=[-3.,1.,-4.],bounds_max=[4.,1.,6.],
                        num_waypoints=5,speed=.4,seed=47))
    for n,d in enumerate(('d1','d2','d3'),1):
        scene['difficulty_profiles'][d]=dict(distractors=copy.deepcopy([box,circle,random][:n]),
            humans=[dict(copy.deepcopy(walker),name='human'+str(i)) for i in range(n)])
    scene['config']['humans']=[copy.deepcopy(walker)]
    scene['config']['distractors']=[copy.deepcopy(box)]
    scene['evaluation']['uniform'].update(points=[[1.,2.,3.],[-1.,0.,4.]],
        surface_recipe=dict(grid_spacing=2.,margin=.4,min_depth=.5,max_depth=8.,voxel_size=.04),
        surface_points=[[8.,4.,2.],[3.,1.,2.]],surface_bounds=[[-3.,0.,-4.],[4.,3.,6.]],
        surface_normals=[[0.,1.,0.]],center=[1.,2.,4.])
    scene['evaluation']['regional']['views']=[dict(position=[4.,1.,3.],yaw=.4,pitch=-.2,stratum='level'),
        dict(position=[-1.,2.,5.],yaw=-.5,pitch=.3,stratum='edited')]
    scene['evaluation']['regional'].update(bounds_min=[-4.,0.,-3.],bounds_max=[4.,3.,6.])
    other=copy.deepcopy(scene);other['id']='other';other['label']='Other scene'
    p['scenes'].append(other)
    return p,binding,source,sha,original


def apply(draft, project=None, **kwargs):
    p,binding,source,sha,original=draft
    return calibrate_scene(p if project is None else project,'castle',.5,binding['stage_path'],sha,**kwargs)


def test_scale_all_authored_world_coordinates_without_mutating_source_or_other_scenes(draft):
    original=copy.deepcopy(draft[0]);result,receipt=apply(draft)
    scene=result['scenes'][0];before=original['scenes'][0]
    np.testing.assert_allclose(scene['start_pose'][:3],np.array(before['start_pose'][:3])*.5)
    assert scene['start_pose'][3:]==before['start_pose'][3:]
    np.testing.assert_allclose(scene['config']['start_pose'][:3],np.array(before['config']['start_pose'][:3])*.5)
    assert scene['config']['start_pose'][3:]==before['config']['start_pose'][3:]
    assert scene['config']['habitat']['scene_path']==draft[1]['stage_path']
    for d in ('d0','d1','d2','d3'):
        for group in ('humans','distractors'):
            for old,new in zip(before['difficulty_profiles'][d][group],scene['difficulty_profiles'][d][group]):
                a,b=old['trajectory'],new['trajectory']
                for key in ('waypoints','center','bounds_min','bounds_max'):
                    if key in a:np.testing.assert_allclose(b[key],np.array(a[key])*.5)
                if 'radius'in a:assert b['radius']==a['radius']*.5
                for key in ('speed','angular_speed','phase','mode','face_motion','heading_offset_rad','seed','num_waypoints'):
                    if key in a:assert b[key]==a[key]
                assert {k:v for k,v in new.items() if k!='trajectory'}=={k:v for k,v in old.items() if k!='trajectory'}
    for group in ('humans','distractors'):
        np.testing.assert_allclose(scene['config'][group][0]['trajectory']['waypoints'],
                                  np.array(before['config'][group][0]['trajectory']['waypoints'])*.5)
    np.testing.assert_allclose(scene['evaluation']['uniform']['points'],np.array(before['evaluation']['uniform']['points'])*.5)
    for old,new in zip(before['evaluation']['regional']['views'],scene['evaluation']['regional']['views']):
        np.testing.assert_allclose(new['position'],np.array(old['position'])*.5)
        assert {k:v for k,v in new.items() if k!='position'}=={k:v for k,v in old.items() if k!='position'}
    assert result['scenes'][1]==original['scenes'][1]
    assert draft[0]==original and draft[2].read_bytes()==draft[4]
    assert validate_project(result)==result and receipt['applied'] is True


def test_sampling_surface_coordinates_scale_but_si_recipe_and_model_limits_do_not(draft):
    result,_=apply(draft);old=draft[0]['scenes'][0];new=result['scenes'][0]
    assert new['constraints']==old['constraints']
    assert new['config']['motion']==old['config']['motion']
    assert new['config']['episode']==old['config']['episode']
    for key in ('width','height','hfov','sensor_height','near_plane','far_plane'):
        assert new['config']['habitat'][key]==old['config']['habitat'][key]
    u0,u1=[s['evaluation']['uniform'] for s in (old,new)]
    assert u1['surface_recipe']==u0['surface_recipe']
    assert u1['surface_normals']==u0['surface_normals']
    for key in ('surface_points','surface_bounds','center'):
        np.testing.assert_allclose(u1[key],np.array(u0[key])*.5)
    for key in ('bounds_min','bounds_max'):
        np.testing.assert_allclose(new['evaluation']['regional'][key],np.array(old['evaluation']['regional'][key])*.5)
    for key in ('budget_seconds','seed','trajectory_seed','methods'):
        assert result[key]==draft[0][key]


def test_second_application_is_exact_noop_and_binding_conflicts_fail(draft):
    first,receipt=apply(draft,provenance={'source':'author units-per-metre'})
    again,repeated=apply(draft,first)
    assert again==first and again is not first and repeated['applied'] is False
    assert repeated['binding']==receipt['binding']
    assert apply(draft,provenance={'source':'author units-per-metre'})[0]==first
    changed=copy.deepcopy(first);changed['scenes'][0]['metric_calibration']['binding']['wrapper_sha256']='0'*64
    with pytest.raises(ValueError,match='Conflicting prior'):
        apply(draft,changed)
    with pytest.raises(ValueError,match='scale differs'):
        calibrate_scene(first,'castle',.25,draft[1]['stage_path'],draft[3])


def test_derived_labels_and_scene_route_proofs_are_invalidated_not_recursively_scaled(draft):
    p=copy.deepcopy(draft[0]);scene=p['scenes'][0]
    regional=scene['evaluation']['regional'];views=regional['views']
    labels=[{d:dict(frac=0.,frac_persistent=0.,certified_clean=True,**{'class':'clean'})
             for d in ('d1','d2','d3')} for _ in views]
    synthetic=dict(views=views,labels=labels,counts={d:dict(severe=0,clean=len(views),mixed=0)
        for d in ('d1','d2','d3')},shortfalls=[],reference_times=[0.,1.])
    regional['measurement']=attach_measurement(synthetic,p,scene)['measurement']
    regional['labels']=copy.deepcopy(labels)
    scene['evaluation']['uniform']['valid_depth_fractions']=[[1.]*6]
    scene['statistics']={'static_sweep':'old-frame'}
    scene['difficulty_profiles']['d1']['humans'][0]['editor_provenance']={'route':{'length_m':4.},'collision_safety':'old-proof'}
    result,receipt=apply(draft,p);new=result['scenes'][0]
    assert 'measurement'not in new['evaluation']['regional']
    assert 'labels'not in new['evaluation']['regional']
    assert 'valid_depth_fractions'not in new['evaluation']['uniform']
    assert 'statistics'not in new
    assert 'editor_provenance'not in new['difficulty_profiles']['d1']['humans'][0]
    paths={r['path']for r in receipt['invalidated']}
    assert 'scene.evaluation.regional.measurement'in paths
    assert 'scene.evaluation.uniform.valid_depth_fractions'in paths
    assert all(len(r['previous_sha256'])==64 for r in receipt['invalidated'])
    assert 'pending'in receipt['reference_status']
    assert scene['evaluation']['regional']['measurement']['labels']==labels


@pytest.mark.parametrize('edit',[
    lambda s:s.update(overview_geometry={'geometry':'old-frame.npz'}),
    lambda s:s['config']['episode'].update(collision='swept3d_v1',collision_config={'proxy_path':'old-proxy.npz'}),
    lambda s:s['evaluation']['uniform'].update(surface_path='old-surface.npz'),
    lambda s:s['difficulty_profiles']['d1']['humans'][0].update(editor_provenance={'geometry':{'path':'old.npz'}}),
    lambda s:s['config'].update(eval={'shared_asset_dir':'old-evaluation'}),
])
def test_frozen_old_geometry_and_external_resources_fail_explicitly(draft,edit):
    p=copy.deepcopy(draft[0]);edit(p['scenes'][0]);before=copy.deepcopy(p)
    with pytest.raises(ValueError,match='frozen|Legacy embedded'):
        apply(draft,p)
    assert p==before


def test_external_recording_fails_without_loading_or_mutating_it(draft):
    p=copy.deepcopy(draft[0]);p['scenes'][0]['difficulty_profiles']['d1']['humans'][0]['trajectory']={
        'type':'recorded_crowd','path':'/must-not-load/crowd.npz','index':0}
    before=copy.deepcopy(p)
    with pytest.raises(ValueError,match='external or noneditable'):
        apply(draft,p)
    assert p==before


@pytest.mark.parametrize('factor',[0,-1,True,float('nan'),float('inf')])
def test_invalid_scale_never_changes_project(draft,factor):
    before=copy.deepcopy(draft[0])
    with pytest.raises(ValueError,match='finite and positive'):
        calibrate_scene(draft[0],'castle',factor,draft[1]['stage_path'],draft[3])
    assert draft[0]==before


def test_original_identity_and_selected_source_path_are_both_required(draft):
    with pytest.raises(ValueError,match='identity changed'):
        calibrate_scene(draft[0],'castle',.5,draft[1]['stage_path'],'0'*64)
    changed=copy.deepcopy(draft[0]);changed['scenes'][0]['config']['habitat']['scene_path']='different.glb'
    with pytest.raises(ValueError,match='not the original GLB'):
        apply(draft,changed)
    with pytest.raises(ValueError,match='Unknown scene'):
        calibrate_scene(draft[0],'missing',.5,draft[1]['stage_path'],draft[3])
