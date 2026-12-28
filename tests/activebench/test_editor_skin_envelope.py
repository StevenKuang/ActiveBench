"""Model vertices, full-clip extrema and trusted motion boundaries stay explicit."""
import copy
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from campaign_editor.backends.activebench import skin_envelope as skin


@pytest.fixture
def avatar(tmp_path, monkeypatch):
    skin._CACHE.clear()
    binary, views, accessors = bytearray(), [], []

    def add(values, component, kind):
        array = np.asarray(values, dtype={5126:'<f4',5123:'<u2'}[component])
        binary.extend(b'\0' * (-len(binary) % 4))
        begin = len(binary)
        binary.extend(array.tobytes())
        views.append(dict(buffer=0, byteOffset=begin, byteLength=array.nbytes))
        accessors.append(dict(bufferView=len(views)-1, componentType=component, count=len(array), type=kind))
        return len(accessors)-1

    positions = [[-.1,-.2,0.],[.3,.6,0.],[0.,.1,.4]]
    attributes = dict(POSITION=add(positions,5126,'VEC3'),
        JOINTS_0=add(np.zeros((3,4),int),5123,'VEC4'),
        WEIGHTS_0=add([[1,0,0,0]]*3,5126,'VEC4'))
    inverse = add(np.tile(np.eye(4,dtype='<f4').reshape(1,16),(3,1)),5126,'MAT4')
    document = dict(asset={'version':'2.0'},buffers=[{'byteLength':len(binary)}],bufferViews=views,accessors=accessors,
        nodes=[dict(mesh=0,skin=0,rotation=[2**-.5,0,0,2**-.5]),
               {'name':'pelvis'},{'name':'limb'},{'name':'root'}],
        meshes=[{'primitives':[{'attributes':attributes}]}],
        skins=[{'joints':[1,2,3],'inverseBindMatrices':inverse}])
    model=tmp_path/'person.glb'

    def write_model():
        header=json.dumps(document).encode();header+=b' '*(-len(header)%4)
        content=bytes(binary);content+=b'\0'*(-len(content)%4)
        raw=struct.pack('<4sII',b'glTF',2,28+len(header)+len(content))
        model.write_bytes(raw+struct.pack('<II',len(header),0x4E4F534A)+header+
                         struct.pack('<II',len(content),0x004E4942)+content)

    write_model()
    asset=tmp_path/'person.urdf'
    asset.write_text('<robot><link name="pelvis"/><link name="limb"/>'
        '<joint name="joint" type="spherical"><parent link="pelvis"/><child link="limb"/>'
        '<origin xyz="0 0 0" rpy="0 0 0"/></joint></robot>')
    config=asset.with_suffix('.ao_config.json');config.write_text(json.dumps({'render_asset':model.name}))
    motion=tmp_path/'walk.pkl';motion.write_bytes(b'Trusted test fixture does not deserialize this file')
    actor=dict(name='walker',asset=str(asset),motion=str(motion),root_height=.9)
    calls=[]

    def gait(value, trusted):
        calls.append(copy.deepcopy(value))
        scale=value.get('uniform_scale',1.)
        roots=np.tile(np.diag([scale,scale,scale,1.]),(130,1,1))
        roots[:,1,3]=value.get('root_height',.9)-.9
        roots[-1,0,3]=scale
        if value.get('grounding'):
            roots[:,1,3]+=np.asarray(value['grounding']['offsets_y_m'])*scale
        return dict(roots=roots.reshape(130,16).tolist(),
            joints=np.tile([0.,0.,0.,1.],(130,1,1)).tolist(),
            root_bone='pelvis',bone_names=['limb'],bone_positions=[[0.,0.,0.]])

    monkeypatch.setattr(skin,'human_gait',gait)
    yield dict(actor=actor,trusted=[actor],calls=calls,model=model,document=document,
               write_model=write_model,files=[asset,config,model,motion])
    skin._CACHE.clear()


def test_full_clip_extreme_last_frame_and_original_files_unchanged(avatar):
    before=copy.deepcopy(avatar['actor']);files={p:p.read_bytes() for p in avatar['files']}
    result=skin.measure_human_envelope(avatar['actor'],trusted_humans=avatar['trusted'])
    assert result['frame_count']==130 and result['vertex_count']==3
    assert result['radius_m']==pytest.approx(1.3)
    assert result['floor_offset_m']==pytest.approx(-.2)
    assert result['height_m']==pytest.approx(.8)
    assert result['maximum_y_m']==pytest.approx(.6)
    assert len(result['source']['asset_hashes'])==4
    assert avatar['actor']==before and {p:p.read_bytes() for p in avatar['files']}==files


def test_cache_binds_height_scale_grounding_and_returns_independent_values(avatar):
    measure=lambda actor:skin.measure_human_envelope(actor,trusted_humans=avatar['trusted'])
    a=avatar['actor'];base=measure(a)
    renamed=measure(dict(a,name='other',gait_phase=.7,trajectory={'speed':100}))
    assert len(avatar['calls'])==1 and renamed==base
    scaled=measure(dict(a,uniform_scale=2.))
    assert scaled['radius_m']==pytest.approx(base['radius_m']*2)
    assert scaled['height_m']==pytest.approx(base['height_m']*2)
    elevated=measure(dict(a,root_height=1.2))
    assert elevated['floor_offset_m']==pytest.approx(base['floor_offset_m']+.3)
    grounded=measure(dict(a,grounding={'offsets_y_m':[.4]*130}))
    assert grounded['floor_offset_m']==pytest.approx(base['floor_offset_m']+.4)
    assert len(avatar['calls'])==4
    base['source']['parameters']['root_height']=99
    assert measure(a)['source']['parameters']['root_height']==.9


def test_untrusted_call_cannot_use_cache_or_reach_motion_loader(avatar,monkeypatch):
    skin.measure_human_envelope(avatar['actor'],trusted_humans=avatar['trusted'])
    monkeypatch.setattr(skin,'human_gait',lambda *_:pytest.fail('Untrusted motion path entered'))
    with pytest.raises(ValueError,match='trusted server-catalog pair'):
        skin.measure_human_envelope(avatar['actor'])
    changed=dict(avatar['actor'],motion='/untrusted.pkl')
    with pytest.raises(ValueError,match='trusted server-catalog pair'):
        skin.measure_human_envelope(changed,trusted_humans=avatar['trusted'])


@pytest.mark.parametrize('damage',['morph','weights','accessor'])
def test_unsupported_or_malformed_skin_is_explicit(avatar,damage):
    document=avatar['document']
    if damage=='morph':document['meshes'][0]['primitives'][0]['targets']=[{}]
    elif damage=='weights':document['accessors'][2]['count']=2
    else:document['accessors'][0]['byteOffset']=1000000
    avatar['write_model']()
    with pytest.raises(ValueError,match='Unsupported|invalid|exceeds'):
        skin.measure_human_envelope(avatar['actor'],trusted_humans=avatar['trusted'])


def test_changed_model_bytes_invalidate_bound_result(avatar):
    first=skin.measure_human_envelope(avatar['actor'],trusted_humans=avatar['trusted'])
    avatar['document']['asset']['generator']='changed source metadata'
    avatar['write_model']()
    second=skin.measure_human_envelope(avatar['actor'],trusted_humans=avatar['trusted'])
    path=str(avatar['model'])
    assert first['source']['asset_hashes'][path]!=second['source']['asset_hashes'][path]
    assert len(avatar['calls'])==2
