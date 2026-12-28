"""Current actor appearance and trusted native gait stay read-only and bounded."""
import copy
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import pickle
import struct
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.humans import HumanSpec, RecordedHumanTrajectory
from activebench.web_humans import export_human_tracks
from campaign_editor.backends.activebench import actor_instances as instances
from campaign_editor.backends.activebench.motion import geometry_motion
from campaign_editor.server import EditorWorkspace, make_server


@pytest.fixture(autouse=True)
def clear_gait_cache():
    instances._GAIT_CACHE.clear()
    yield
    instances._GAIT_CACHE.clear()


def glb(path):
    chunk = json.dumps(dict(asset={'version': '2.0'})).encode()
    chunk += b' ' * (-len(chunk) % 4)
    path.write_bytes(struct.pack('<4sIIII', b'glTF', 2, 20 + len(chunk), len(chunk), 0x4E4F534A) + chunk)
    return path


@pytest.fixture
def assets(tmp_path):
    asset = tmp_path / 'person.urdf'
    asset.write_text('<robot><link name="pelvis"/><link name="limb"/>'
        '<joint name="joint" type="spherical"><parent link="pelvis"/><child link="limb"/>'
        '<origin xyz=".12 .2 -.1" rpy="0 0 0"/></joint></robot>')
    model = glb(tmp_path / 'person.glb')
    config = asset.with_suffix('.ao_config.json')
    config.write_text(json.dumps(dict(render_asset=model.name)))
    motion = tmp_path / 'walk.pkl'
    transforms = np.tile(np.eye(4), (130, 1, 1))
    transforms[:, :3, 3] = np.column_stack((np.linspace(-.1, .1, 130),
        np.linspace(.01, .03, 130), np.linspace(0., .7, 130)))
    walk = dict(joints_array=np.tile([0., 0., 0., 1.], (130, 1, 1)),
                transform_array=transforms, displacement=np.linspace(0., 1.3, 130))
    motion.write_bytes(pickle.dumps(dict(walk_motion=walk)))
    spec = dict(name='walker', asset=str(asset), motion=str(motion), root_height=1.04,
        uniform_scale=.9, gait_phase=.25,
        trajectory=dict(type='waypoint_patrol', waypoints=[[0., 0., 0.], [1., 0., 0.]], speed=.5))
    obj_model = glb(tmp_path / 'object.glb')
    template = tmp_path / 'object.object_config.json'
    template.write_text(json.dumps(dict(render_asset=obj_model.name, COM=[0, 0, 0], scale=[2, 3, 4])))
    obj = dict(name='box', object_template=str(template), scale=.7,
               trajectory=copy.deepcopy(spec['trajectory']))
    return SimpleNamespace(spec=spec, obj=obj, walk=walk, files=[asset, config, model, motion],
                           template=template, obj_model=obj_model)


def project(assets):
    return dict(scenes=[dict(id='room', config=dict(habitat={'scene_path':'unused.glb'}),
        difficulty_profiles={difficulty:dict(humans=[copy.deepcopy(assets.spec)] if difficulty=='d1' else [],
            distractors=[copy.deepcopy(assets.obj)] if difficulty=='d1' else [])
            for difficulty in ('d0','d1','d2','d3')})])


def grounding(assets):
    return dict(schema='native_gait_skin_floor_v1', offsets_y_m=np.linspace(-.04,.07,130).tolist(),
        reference_root_height_m=.9,
        asset_hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in assets.files})


def test_instances_use_current_profile_actual_scale_without_mutation_or_copy(assets, tmp_path):
    p = project(assets); before = copy.deepcopy(p)
    files_before = {f:f.read_bytes() for f in tmp_path.iterdir()}
    result = instances.actor_instances(p,'room','d1',[assets.spec])
    assert result['schema']=='campaign_editor_actor_instances_v1'
    obj,human=result['actors']
    assert (obj['kind'],obj['index'])==('object',0)
    np.testing.assert_allclose(obj['appearance']['world_from_asset'],np.diag([.7,.7,.7,1.]))
    assert human['gait']['schema']=='campaign_editor_human_gait_v1'
    assert len(human['gait']['roots'])==130 and 'phase' not in human['gait']
    assert p==before and {f:f.read_bytes() for f in tmp_path.iterdir()}==files_before
    assert instances.actor_instances(p,'room','d0',[assets.spec])['actors']==[]


@pytest.mark.parametrize('difficulty',['bad',None,1])
def test_unknown_selection_fails_before_assets(assets,difficulty):
    with pytest.raises(ValueError,match='difficulty'):
        instances.actor_instances(project(assets),'room',difficulty,[])
    with pytest.raises(ValueError,match='scene'):
        instances.actor_instances(project(assets),'other','d1',[])


def test_per_actor_missing_model_and_untrusted_gait_leave_siblings(assets):
    p=project(assets)
    missing=copy.deepcopy(assets.obj);missing['object_template']='missing.json'
    p['scenes'][0]['difficulty_profiles']['d1']['distractors'].append(missing)
    rows=instances.actor_instances(p,'room','d1',[])['actors']
    assert 'appearance' in rows[0] and 'error' not in rows[0]
    assert 'error' in rows[1] and 'appearance' not in rows[1]
    assert 'appearance' in rows[2] and 'gait' not in rows[2]
    assert 'trusted server-catalog pair' in rows[2]['gait_error']


@pytest.mark.parametrize('override',[{}, {'COM':[.1,0,0]}, {'COM':[0,0,0],'recenter':True},
                                     {'COM':[0,0,0],'compute_COM':True}])
def test_uncertified_native_object_origin_is_explicit(assets,override):
    assets.template.write_text(json.dumps(dict(render_asset=assets.obj_model.name,**override)))
    rows=instances.actor_instances(project(assets),'room','d1',[assets.spec])['actors']
    assert 'zero COM' in rows[0]['error'] and 'gait' in rows[1]


def test_untrusted_asset_or_motion_is_never_unpickled(assets,monkeypatch):
    monkeypatch.setattr(instances.pickle,'load',lambda *_:pytest.fail('untrusted pickle loaded'))
    changed=copy.deepcopy(assets.spec);changed['motion']='untrusted.pkl'
    with pytest.raises(ValueError,match='trusted server-catalog pair'):
        instances.human_gait(changed,[assets.spec])


def test_grounding_hash_rejected_before_pickle(assets,monkeypatch):
    spec=dict(assets.spec,grounding=grounding(assets))
    assets.files[2].write_bytes(assets.files[2].read_bytes()+b'changed')
    monkeypatch.setattr(instances.pickle,'load',lambda *_:pytest.fail('mismatched pickle loaded'))
    with pytest.raises(ValueError,match='grounding asset hash mismatch'):
        instances.human_gait(spec,[assets.spec])


def test_gait_cache_ignores_path_phase_name_but_tracks_size_and_file_state(assets,monkeypatch):
    original=instances.pickle.load;loads=[]
    def load(stream):
        loads.append(stream.name);return original(stream)
    monkeypatch.setattr(instances.pickle,'load',load)
    first=instances.human_gait(assets.spec,[assets.spec])
    changed=copy.deepcopy(assets.spec)
    changed.update(name='second',gait_phase=.8,trajectory=dict(type='recorded_crowd'))
    second=instances.human_gait(changed,[dict(spec=assets.spec)])
    assert first==second and len(loads)==1
    second['roots'][0][0]=999
    assert instances.human_gait(assets.spec,[assets.spec])==first
    changed['root_height']+=.1
    higher=instances.human_gait(changed,[assets.spec])
    np.testing.assert_allclose(np.array(higher['roots'])[:,7]-np.array(first['roots'])[:,7],.1)
    assert len(loads)==2
    Path(assets.spec['motion']).write_bytes(Path(assets.spec['motion']).read_bytes()+b' ')
    instances.human_gait(assets.spec,[assets.spec]);assert len(loads)==3


def test_gait_matches_existing_native_spark_export_exactly(assets,tmp_path):
    spec=dict(assets.spec,grounding=grounding(assets))
    record=tmp_path/'track.npz'
    np.savez(record,times=np.array([0.,1.,2.]),positions=np.zeros((3,1,3)),
        headings=np.zeros((3,1)),metadata=np.asarray('{}'))
    spec['trajectory']=dict(type='recorded_crowd',path=str(record),index=0)
    track=RecordedHumanTrajectory(spec['trajectory'])
    replay=SimpleNamespace(manifest=dict(humans=[spec]),humans=[('walker',track)],t_end=2.)
    expected=export_human_tracks(replay,tmp_path/'export','data')[0]['gait']
    result=instances.human_gait(spec,[assets.spec])
    assert 'phase' not in result
    for key in ('displacement','roots','joints','bone_names','bone_positions','root_bone'):
        assert result[key]==expected[key],key


def test_native_gait_invalid_motion_does_not_poison_next_load(assets):
    path=Path(assets.spec['motion']);before=path.read_bytes()
    damaged=copy.deepcopy(assets.walk);damaged['joints_array'][0,0,0]=float('nan')
    path.write_bytes(pickle.dumps(dict(walk_motion=damaged)))
    with pytest.raises(ValueError,match='unsupported shapes'):
        instances.human_gait(assets.spec,[assets.spec])
    path.write_bytes(before)
    assert len(instances.human_gait(assets.spec,[assets.spec])['roots'])==130


def test_gait_cache_eviction_is_bounded(assets,monkeypatch):
    monkeypatch.setattr(instances,'_CACHE_LIMIT',2)
    for height in (.9,1.,1.1):
        instances.human_gait(dict(assets.spec,root_height=height),[assets.spec])
    assert len(instances._GAIT_CACHE)==2
    assert [key[1] for key in instances._GAIT_CACHE]==[1.,1.1]


def test_native_human_distances_preserve_recorded_distance_across_clipped_knots(tmp_path):
    path=tmp_path/'track.npz'
    np.savez(path,times=np.array([0.,.3,.6,1.]),positions=np.array(
        [[[0.,0.,0.]],[[1.,0.,0.]],[[1.,0.,2.]],[[3.,0.,2.]]]),
        headings=np.zeros((4,1)),metadata=np.asarray('{}'))
    actor=dict(name='walker',trajectory=dict(type='recorded_crowd',path=str(path),index=0))
    scene=dict(difficulty_profiles={d:dict(distractors=[],humans=[actor] if d=='d1' else [])
                                   for d in ('d0','d1','d2','d3')})
    motion=geometry_motion(scene,.8)['d1'][0]['motion']
    native=RecordedHumanTrajectory(actor['trajectory'])
    np.testing.assert_allclose(motion['distances'],[native.state_at(t)[2] for t in motion['times']])


class FixtureBackend:
    def validate_project(self,project):return copy.deepcopy(project)
    def load_project(self,path):
        import yaml
        return yaml.safe_load(Path(path).read_text())
    def actor_instances(self,project,scene_id,difficulty,trusted_humans):
        self.received=(copy.deepcopy(project),scene_id,difficulty,trusted_humans)
        trusted_humans[0]['asset']='backend-mutated'
        return dict(schema=instances.SCHEMA,scene_id=scene_id,difficulty=difficulty,
            actors=[dict(kind='human',index=0,appearance=dict(_assets={'model_url':str(self.model)})),
                    dict(kind='object',index=0,error='missing source')])


def test_http_instances_select_project_register_original_assets_and_keep_document(assets,tmp_path):
    backend=FixtureBackend();backend.model=assets.files[2]
    catalog=dict(project={'schema':'fixture'},presets=dict(humans=[copy.deepcopy(assets.spec)]))
    ws=EditorWorkspace(tmp_path/'workspace',catalog,sys.executable,backend=backend)
    before=ws.project_path.read_bytes();catalog_before=copy.deepcopy(catalog)
    server=make_server(ws,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    conn=HTTPConnection('127.0.0.1',server.server_address[1],timeout=5)
    try:
        conn.request('POST','/api/actor-instances',json.dumps(dict(project={'schema':'current-draft'},
            scene_id='room',difficulty='d2',spec={'motion':'client-forged.pkl'},trusted_humans=[])),
            {'Content-Type':'application/json'})
        response=conn.getresponse();result=json.loads(response.read())
        assert response.status==200 and result['actors'][1]['error']=='missing source'
        appearance=result['actors'][0]['appearance'];assert '_assets' not in appearance
        assert ws.assets[appearance['model_url'].rsplit('/',1)[-1]]==backend.model
        assert backend.received[:3]==({'schema':'current-draft'},'room','d2')
        assert catalog==catalog_before and ws.project_path.read_bytes()==before
        assert not ws.jobs and not (ws.root/'jobs').exists() and not list(ws.root.rglob('*.glb'))
    finally:
        conn.close();server.shutdown();server.server_close();thread.join(timeout=5)
        ws.executor.shutdown(wait=True,cancel_futures=True)
