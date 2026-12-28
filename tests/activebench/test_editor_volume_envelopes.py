"""Volume envelope extraction preserves actual native size and source identity."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from campaign_editor.backends.activebench import volume_envelopes as envelopes
from campaign_editor.backends.activebench.document import new_project
from test_editor_actor_library import metadata, write_glb
from test_editor_document import human


@pytest.fixture(autouse=True)
def reset_hash_cache():
    envelopes._HASH_CACHE.clear()
    yield
    envelopes._HASH_CACHE.clear()


@pytest.fixture
def draft(tmp_path):
    model=write_glb(tmp_path/'object.glb',metadata(False))
    template=tmp_path/'object.object_config.json'
    template.write_text(json.dumps(dict(render_asset=model.name,COM=[0,0,0],
        scale=[2,3,4],units_to_meters=.5)))
    actor=dict(name='box',object_template=str(template),object_diag_m=999.,
        editor_provenance={'unrelated':'preserve author evidence'},
        trajectory=dict(type='waypoint_patrol',waypoints=[[1.,2.,3.],[4.,5.,6.]],
            speed=.3,phase=1.7,face_motion=True,mode='pingpong'))
    project=new_project([dict(habitat=dict(scene_path='unused.glb'),
        campaign=dict(scene='room',difficulty='d1'),start_pose=[0.,1.,0.,0.,0.],
        episode=dict(max_sim_time=300.,clock_mode='realtime_wall_v1'),distractors=[actor])])
    return project,template,model


def test_rigid_size_combines_native_nodes_units_and_template_scale_without_proxy_diameter(draft):
    p,template,model=draft;before=copy.deepcopy(p)
    original_files={x:x.read_bytes()for x in (template,model)}
    result=envelopes.scene_envelopes(p,'room')
    assert result['complete'] and result['levels']['d0']==[] and result['errors']==[]
    assert set(result['levels'])=={'d0','d1','d2','d3'}
    for d in ('d1','d2','d3'):
        row=result['levels'][d][0]
        assert row['kind']=='object' and row['shape']=='box'
        np.testing.assert_allclose(row['local_min'],[-1.,-.75,-.5])
        np.testing.assert_allclose(row['local_max'],[1.,.75,.5])
        assert row['envelope_volume_m3']==pytest.approx(3.)
        assert row['actor']['trajectory']==before['scenes'][0]['difficulty_profiles'][d]['distractors'][0]['trajectory']
        assert 'editor_provenance'not in row['actor']
        assert row['source']['model']['sha256']==hashlib.sha256(model.read_bytes()).hexdigest()
        assert row['source']['template']['sha256']==hashlib.sha256(template.read_bytes()).hexdigest()
        assert result['counts'][d]==dict(all=1,objects=1,humans=0,errors=0)
    assert p==before and {x:x.read_bytes()for x in (template,model)}==original_files


def test_actor_scale_replaces_template_scale_and_preserves_native_root_origin(draft):
    p,template,model=draft;data=metadata(False)
    data['nodes']=[dict(children=[1],translation=[1.,2.,3.],scale=[.01,.01,.01]),
                   dict(mesh=0,translation=[10.,0.,0.])]
    write_glb(model,data)
    for d in ('d1','d2','d3'):p['scenes'][0]['difficulty_profiles'][d]['distractors'][0]['scale']=1.6
    row=envelopes.scene_envelopes(p,'room')['levels']['d1'][0]
    # Native effective frame is .5 units * scale override1.6 = .8;
    # geometry center is source node (1,2,3)+.01*(10,0,0), never recentered.
    np.testing.assert_allclose(row['local_min'],[.08,1.2,2.2])
    np.testing.assert_allclose(row['local_max'],[1.68,2.,2.6])
    assert row['envelope_volume_m3']==pytest.approx(.512)
    assert row['actor']['scale']==1.6


@pytest.mark.parametrize('attributes',[
    {'COM':[.1,0,0]}, {}, {'COM':[0,0,0],'recenter':True},
    {'COM':[0,0,0],'compute_COM':True}, {'COM':[0,0,0],'compute_COM_from_shape':True},
])
def test_unqualified_object_origins_are_errors_with_actors_retained(draft,attributes):
    p,template,model=draft
    template.write_text(json.dumps(dict(render_asset=model.name,**attributes)))
    result=envelopes.scene_envelopes(p,'room')
    assert not result['complete'] and len(result['errors'])==3
    for d in ('d1','d2','d3'):
        assert len(result['levels'][d])==1
        row=result['levels'][d][0]
        assert row['shape'] is None and 'zero-COM'in row['error']
        assert row['name']=='box' and row['actor']['trajectory']


def test_missing_model_does_not_discard_successful_siblings_or_change_denominator(draft):
    p,template,model=draft
    for d in ('d1','d2','d3'):
        actor=copy.deepcopy(p['scenes'][0]['difficulty_profiles'][d]['distractors'][0])
        actor.update(name='missing',object_template='/missing/object.object_config.json')
        p['scenes'][0]['difficulty_profiles'][d]['distractors'].append(actor)
    result=envelopes.scene_envelopes(p,'room')
    assert not result['complete'] and len(result['errors'])==3
    for d in ('d1','d2','d3'):
        assert result['counts'][d]==dict(all=2,objects=2,humans=0,errors=1)
        assert result['levels'][d][0]['shape']=='box'
        assert result['levels'][d][1]['shape'] is None


def test_human_consumes_actual_skin_cylinder_without_declared_or_uniform_rescaling(draft,monkeypatch):
    p,_,_=draft;trusted=[{'asset':'person.urdf','motion':'walk.pkl'}];seen=[]
    def measured(actor,trust):
        assert trust is trusted;seen.append(copy.deepcopy(actor))
        return dict(radius_m=.31,floor_offset_m=-.06,height_m=1.72,
            source=dict(scope='all native skin frames; model bound fixture',asset_hashes={'person.glb':'a'*64}))
    monkeypatch.setattr(envelopes,'_measure_human',measured)
    actor=human();actor.update(uniform_scale=.9,body_radius=9.,body_height=12.,root_height=2.7)
    p['scenes'][0]['difficulty_profiles']['d3']['humans']=[actor]
    before=copy.deepcopy(p)
    result=envelopes.scene_envelopes(p,'room',trusted_humans=trusted)
    row=result['levels']['d3'][1]
    assert row['shape']=='cylinder' and row['radius_m']==.31
    assert row['floor_offset_m']==-.06 and row['height_m']==1.72
    assert row['envelope_volume_m3']==pytest.approx(np.pi*.31**2*1.72)
    assert row['declared_body']==dict(radius_m=9.,height_m=12.,root_height_m=2.7,uniform_scale=.9)
    assert row['source']['asset_hashes']=={'person.glb':'a'*64}
    assert seen==[actor] and p==before


def test_untrusted_or_unavailable_skin_is_explicit_incomplete_with_rigid_siblings(draft,monkeypatch):
    p,_,_=draft
    p['scenes'][0]['difficulty_profiles']['d3']['humans']=[human()]
    def fail(actor,trust):
        assert not trust
        raise ValueError('asset and motion are not a trusted server-catalog pair')
    monkeypatch.setattr(envelopes,'_measure_human',fail)
    result=envelopes.scene_envelopes(p,'room')
    assert not result['complete'] and len(result['errors'])==1
    assert result['counts']['d3']==dict(all=2,objects=1,humans=1,errors=1)
    assert result['levels']['d3'][0]['shape']=='box'
    assert 'trusted server-catalog'in result['levels']['d3'][1]['error']


def test_file_hash_cache_reuses_unchanged_bytes_and_invalidates_source_edits(tmp_path,monkeypatch):
    path=tmp_path/'asset';path.write_bytes(b'first');original_open=Path.open;reads=[]
    def opened(self,*args,**kwargs):
        if self==path.resolve():reads.append(self)
        return original_open(self,*args,**kwargs)
    monkeypatch.setattr(Path,'open',opened)
    first=envelopes.file_identity(path);second=envelopes.file_identity(path)
    assert first==second and len(reads)==1
    second['sha256']='changed returned copy'
    assert envelopes.file_identity(path)==first and len(reads)==1
    path.write_bytes(b'next');count=len(reads)
    after=envelopes.file_identity(path)
    assert len(reads)==count+1 and after['sha256']!=first['sha256']


def test_hash_cache_is_bounded_and_unknown_scene_is_not_silently_empty(draft,tmp_path,monkeypatch):
    monkeypatch.setattr(envelopes,'_HASH_CACHE_LIMIT',2)
    for i in range(3):
        path=tmp_path/f'asset{i}';path.write_bytes(str(i).encode());envelopes.file_identity(path)
    assert len(envelopes._HASH_CACHE)==2
    with pytest.raises(ValueError,match='Unknown scene'):
        envelopes.scene_envelopes(draft[0],'absent')
