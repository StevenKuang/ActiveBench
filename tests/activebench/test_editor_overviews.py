"""CPU framing/immutability contracts, independent of native rendering."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from campaign_editor.overviews import build_overview_specs


def project_fixture(tmp_path):
    path = tmp_path/'support.npz'
    nav = np.ones((5,7),bool)
    np.savez(path,origin=np.array([10.,-5.]),cell=np.array(.2),nav=nav,
             support_y=np.full(nav.shape,1.25),floor_supported=nav)
    reference = {'geometry':str(path),'geometry_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    actor = {'name':'person','asset':'native.urdf','motion':'native.pkl','appearance':'fixture',
        'body_radius':.5,'body_height':1.7,'root_height':.9,
        'trajectory':{'type':'waypoint_patrol','mode':'loop','speed':.35,
                      'waypoints':[[10.,1.25,-5.],[11.,1.25,-5.],[11.,1.25,-4.]]},
        'editor_provenance':{'model':'native.glb','geometry':reference,
                            'support':{'height_mode':'constant','edges':[{'large_proof':True}]}}}
    scenes = []
    for index in range(4):
        profiles = {level:{'humans':[],'distractors':[]} for level in ('d0','d1','d2','d3')}
        for level in ('d1','d2','d3'):
            profiles[level]['humans'] = [copy.deepcopy(actor)]
        profiles['d3']['humans'][0]['trajectory']['waypoints'][1][0] = 20.
        scenes.append({'id':'scene_'+str(index),'label':'Scene '+str(index),'enabled':True,
            'config':{'habitat':{'scene_path':'original.glb','width':640,'height':480,'hfov':90.,'ceiling_fixture':True}},
            'start_pose':[9.,2.,-5.,0.,0.],'difficulty_profiles':profiles})
    scenes.append({'id':'disabled','enabled':False})
    return {'schema':'fixture','scenes':scenes},path


def test_four_enabled_scene_triptychs_share_camera_and_preserve_source(tmp_path):
    project,path = project_fixture(tmp_path)
    before = copy.deepcopy(project)
    source = tmp_path/'project.yaml'
    source.write_text('source byte fixture\n')
    specs = build_overview_specs(project,source)
    assert len(specs)==4 and project==before
    for spec in specs:
        assert [level['id'] for level in spec['levels']]==['d1','d2','d3']
        assert all(level['camera']==spec['camera'] for level in spec['levels'])
        assert spec['floor_y']==1.25 and spec['cut_y']==3.15
        assert spec['camera']['world_axes']=={'image_right':'+X','image_up':'-Z'}
        assert spec['habitat']['ceiling_fixture'] is True
        assert spec['source_fingerprint']['source_file_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
        assert spec['levels'][0]['counts']=={'humans':1,'objects':0}
        returned = spec['levels'][0]['actors'][0]
        assert returned['trajectory']==before['scenes'][0]['difficulty_profiles']['d1']['humans'][0]['trajectory']
        assert returned['kind']=='human' and returned['root_height']==.9
        assert 'edges' not in returned['editor_provenance']['support']
    json.dumps(specs,allow_nan=False)


def test_d3_far_route_and_start_expand_every_frame_with_padding(tmp_path):
    project,_ = project_fixture(tmp_path)
    spec = build_overview_specs(project,width=1200,height=600)[0]
    lo,hi = spec['bounds_xz']
    assert lo[0]<=9.-.6 and hi[0]>=20.+.6
    assert hi[1]>=-3.7+.6  # Full last nav-cell square, not only its center.
    assert (hi[0]-lo[0])/(hi[1]-lo[1])==pytest.approx(2.)
    assert spec['levels'][0]['camera']['bounds_xz']==spec['levels'][2]['camera']['bounds_xz']


def test_corrupt_qualified_geometry_cannot_be_bypassed_by_explicit_options(tmp_path):
    project,path = project_fixture(tmp_path)
    with path.open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='SHA256'):
        build_overview_specs(project,bounds_by_scene={'scene_0':[[0,0],[1,1]]},floor_by_scene={'scene_0':0.})


def test_missing_geometry_requires_explicit_bounds_and_floor(tmp_path):
    project,_ = project_fixture(tmp_path)
    project['scenes'] = project['scenes'][:1]
    for profile in project['scenes'][0]['difficulty_profiles'].values():
        for actor in profile['humans']:actor['editor_provenance'].pop('geometry')
    with pytest.raises(ValueError,match='explicit bounds and floor'):
        build_overview_specs(project)
    result = build_overview_specs(project,bounds_by_scene={'scene_0':[[0.,0.],[3.,4.]]},floor_by_scene={'scene_0':-1.})
    assert result[0]['geometry'] is None and result[0]['cut_y']==pytest.approx(.9)
    assert result[0]['floor_source']=='explicit_caller_floor'


def test_unknown_levels_or_trajectory_fail_instead_of_empty_frames(tmp_path):
    project,_ = project_fixture(tmp_path)
    del project['scenes'][0]['difficulty_profiles']['d2']
    with pytest.raises(ValueError,match='d2'):
        build_overview_specs(project)
    project,_ = project_fixture(tmp_path)
    project['scenes'][0]['difficulty_profiles']['d1']['humans'][0]['trajectory']['type']='unknown'
    with pytest.raises(ValueError,match='waypoint_patrol'):
        build_overview_specs(project)


def test_relative_geometry_resolves_against_source_project(tmp_path):
    project,path = project_fixture(tmp_path)
    for scene in project['scenes'][:4]:
        for profile in scene['difficulty_profiles'].values():
            for actor in profile['humans']:
                actor['editor_provenance']['geometry']['geometry']=path.name
    with pytest.raises(ValueError,match='source_path'):
        build_overview_specs(project)
    source = tmp_path/'project.yaml';source.write_text('fixture\n')
    specs = build_overview_specs(project,source)
    assert specs[0]['geometry']['path']==str(path.resolve())


def test_mixed_geometry_snapshots_rejected(tmp_path):
    project,path = project_fixture(tmp_path)
    other = tmp_path/'other.npz';other.write_bytes(path.read_bytes())
    project['scenes'][0]['difficulty_profiles']['d3']['humans'][0]['editor_provenance']['geometry']['geometry']=str(other)
    with pytest.raises(ValueError,match='mixes different'):
        build_overview_specs(project)


def test_empty_supported_floor_not_guessed_from_navmesh(tmp_path):
    project,path = project_fixture(tmp_path)
    nav = np.ones((5,7),bool)
    np.savez(path,origin=np.array([10.,-5.]),cell=np.array(.2),nav=nav,
             support_y=np.full(nav.shape,np.nan),floor_supported=np.zeros_like(nav))
    for scene in project['scenes'][:4]:
        for profile in scene['difficulty_profiles'].values():
            for actor in profile['humans']:
                actor['editor_provenance']['geometry']['geometry_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='no measured supported floor'):
        build_overview_specs(project)


def test_explicit_framing_keeps_distinct_actor_geometry_roles(tmp_path):
    project,path = project_fixture(tmp_path)
    project['scenes'] = project['scenes'][:1]
    scene = project['scenes'][0]
    reference = copy.deepcopy(scene['difficulty_profiles']['d1']['humans'][0]['editor_provenance']['geometry'])
    other = tmp_path/'different-placement.npz'
    other.write_bytes(path.read_bytes())
    scene['difficulty_profiles']['d3']['humans'][0]['editor_provenance']['geometry']['geometry'] = str(other)
    scene['overview_geometry'] = reference
    before = copy.deepcopy(project)
    spec = build_overview_specs(project)[0]
    assert spec['geometry']['path'] == str(path.resolve())
    assert 'framing only' in spec['geometry']['framing_scope']
    assert project == before
    assert spec['levels'][2]['actors'][0]['editor_provenance']['geometry']['geometry'] == str(other)


def test_explicit_framing_cannot_hide_corrupt_actor_placement_geometry(tmp_path):
    project,path = project_fixture(tmp_path)
    project['scenes'] = project['scenes'][:1]
    scene = project['scenes'][0]
    scene['overview_geometry'] = copy.deepcopy(scene['difficulty_profiles']['d1']['humans'][0]['editor_provenance']['geometry'])
    other = tmp_path/'different-placement.npz'
    other.write_bytes(path.read_bytes()+b'changed')
    scene['difficulty_profiles']['d3']['humans'][0]['editor_provenance']['geometry']['geometry'] = str(other)
    with pytest.raises(ValueError,match='SHA256'):
        build_overview_specs(project)


@pytest.mark.parametrize('kwargs',[{'width':0},{'height':True},{'cut_height_m':float('nan')},{'time_s':-1},
                                  {'floor_by_scene':{'unknown':0.}}])
def test_invalid_or_unknown_framing_rejected(tmp_path,kwargs):
    project,_ = project_fixture(tmp_path)
    with pytest.raises(ValueError):
        build_overview_specs(project,**kwargs)
