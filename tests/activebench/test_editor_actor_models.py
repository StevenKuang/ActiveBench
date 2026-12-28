"""CPU contracts for native gait indexing and asynchronous viewport ownership."""
import base64
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest


def node_check(program):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for actor viewport contracts')
    source = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/actor_models.js'
    # These contracts exercise pure arithmetic and state ownership without
    # downloading Three.js or allocating a WebGL context. Real GLTF, skinning
    # and depth behavior are covered by the editor's actual browser check.
    body = re.sub(r'^import .+;\n', '', source.read_text(), flags=re.MULTILINE)
    module = 'data:text/javascript;base64,' + base64.b64encode(body.encode()).decode()
    code = "import assert from 'node:assert/strict';\nconst {gaitFrame,actorWalkedDistance,ActorViewportModels}=await import(process.argv[1]);\n" + program
    result = subprocess.run([node, '--input-type=module', '-e', code, module],
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout) if result.stdout else None


def test_gait_seek_and_phase_match_native_searchsorted():
    displacements = [0., .03, .11, .24, .46, .71, 1.]
    cases = [[float(distance), float(phase)]
             for distance in np.concatenate([np.linspace(0, 8, 117), displacements])
             for phase in (-1.25, 0., .25, .5, 1., 2.7)]
    frames = node_check('''
const displacement=DISPLACEMENTS, cases=CASES;
const gait={displacement,joints:displacement.map(()=>[])};
process.stdout.write(JSON.stringify(cases.map(([distance,phase])=>gaitFrame(gait,distance,phase))));
'''.replace('DISPLACEMENTS', json.dumps(displacements)).replace('CASES', json.dumps(cases)))
    expected = [min(int(np.searchsorted(displacements, (distance + phase) % 1.)), len(displacements)-1)
                for distance, phase in cases]
    assert frames == expected


@pytest.mark.parametrize('bad', ['NaN', 'Infinity', '-Infinity', "'1'"])
def test_invalid_gait_distance_is_explicit(bad):
    node_check('''
const gait={displacement:[0,.5,1],joints:[[],[],[]]};
assert.throws(()=>gaitFrame(gait,BAD,0),/finite/);
assert.throws(()=>gaitFrame(gait,0,BAD),/finite/);
'''.replace('BAD', bad))


def test_live_route_phase_does_not_jump_gait_or_reset_distance_at_loop():
    node_check('''
for(const mode of ['loop','pingpong']) {
 const item={a:{name:'walker',trajectory:{type:'waypoint_patrol',speed:.4,phase:50,mode,
  waypoints:[[0,0,0],[1,0,0],[1,0,2]]}}};
 for(const t of [0,1,2.5,5,7.5,15,30]) assert.equal(actorWalkedDistance(item,t,null),t*.4);
 item.a.trajectory.phase=-22;
 assert.equal(actorWalkedDistance(item,0,null),0);
 assert.equal(actorWalkedDistance(item,30,null),12);
}
''')


def test_matching_native_recorded_distance_precedes_live_speed_fallback():
    node_check('''
const trajectory={type:'waypoint_patrol',speed:1,waypoints:[[0,0,0],[1,0,0],[1,0,1]]};
const item={a:{name:'walker',trajectory}};
const record={name:'walker',source_trajectory:{waypoints:trajectory.waypoints,speed:1,type:'waypoint_patrol'},
 motion:{type:'recorded',times:[0,1,2],distances:[0,.98,1.96]}};
assert.equal(actorWalkedDistance(item,1,record),.98);
assert.equal(actorWalkedDistance(item,1.5,record),1.47);
assert.equal(actorWalkedDistance(item,2,record),1.96);
record.source_trajectory.speed=.5;
assert.equal(actorWalkedDistance(item,1.5,record),1.5);
''')


def test_imported_recording_uses_additive_distance_and_rejects_stale_track():
    node_check('''
const trajectory={type:'recorded_crowd',path:'human.npz',index:0};
const item={a:{name:'walker',trajectory}};
const record={name:'walker',source_trajectory:structuredClone(trajectory),
 motion:{type:'recorded',times:[0,.3,1,4],distances:[5,5.12,5.4,6.6]}};
assert.equal(actorWalkedDistance(item,0,record),5);
assert.ok(Math.abs(actorWalkedDistance(item,.15,record)-5.06)<1e-12);
assert.equal(actorWalkedDistance(item,2.5,record),6);
assert.equal(actorWalkedDistance(item,4,record),6.6);
for(const change of [{name:'other'}, {source_trajectory:{...trajectory,index:1}}, {motion:{...record.motion,distances:undefined}},
 {motion:{...record.motion,distances:[5,4,6,7]}}]) assert.throws(()=>actorWalkedDistance(item,.15,{...record,...change}));
for(const t of [-1,NaN,Infinity,4.1]) assert.throws(()=>actorWalkedDistance(item,t,record));
''')


def test_model_metadata_is_reused_after_handle_redraw_and_visibility_toggle():
    node_check('''
let requests=0, notifications=0;
const group={add(){}};
const models=new ActorViewportModels({group,resolveMetadata:async()=>{
 requests++;return {actors:[{kind:'object',index:0,error:'missing declared asset'}]};
},onStatus:()=>notifications++});
const actor={name:'box'},node=()=>({userData:{},visible:true});
const old=node();
await models.sync([{a:actor,node:old,kind:'object',index:0}],{contextKey:'room:d1',appearanceKey:'assets1'});
assert.equal(requests,1);assert.equal(models.stats.errors,1);assert.equal(old.userData.modelReady,false);
const current=node();
await models.sync([{a:actor,node:current,kind:'object',index:0}],{contextKey:'room:d1',appearanceKey:'assets1'});
assert.equal(requests,1);assert.equal(models._bindings.get('object:0').item.node,current);
models.setVisible(false);assert.equal(group.visible,false);
models.setVisible(true);assert.equal(group.visible,true);assert.equal(requests,1);
assert.match(models.stats.entries[0].error,/missing declared asset/);
models.clear();assert.equal(models.stats.bindings,0);assert.equal(current.userData.modelReady,false);
models.dispose();models.dispose();assert.equal(models.stats.disposed,true);assert.ok(notifications<15);
''')


def test_late_metadata_cannot_attach_to_new_document_or_deleted_actor():
    node_check('''
let resolveOld,requests=0;
const models=new ActorViewportModels({group:{add(){throw Error('stale metadata attached');}},resolveMetadata:()=>{
 requests++;return requests===1 ? new Promise(resolve=>resolveOld=resolve) : Promise.resolve({actors:[]});
}});
const node={userData:{}},item={a:{name:'old'},kind:'human',index:0,node};
const old=models.sync([item],{contextKey:'old',appearanceKey:'old-assets'});
const empty=models.sync([],{contextKey:'new',appearanceKey:'new-assets'});
resolveOld({actors:[{kind:'human',index:0,appearance:{appearance_key:'late'}}]});
await Promise.all([old,empty]);
assert.equal(models.stats.bindings,0);assert.equal(models.stats.downloads,0);assert.equal(node.userData.modelReady,false);
assert.equal(models.stats.pending,0);
models.dispose();
''')


def test_disabled_models_do_no_per_frame_gait_work():
    node_check('''
const models=new ActorViewportModels({group:{add(){}},resolveMetadata:async()=>({actors:[]})});
models._bindings.set('human:0',{item:{a:{name:'walker'},kind:'human',index:0,node:{userData:{}}},
 root:{},human:{},status:'ready'});
models._copyPlacement=()=>{throw Error('hidden model work');};
models.setVisible(false);
models.update(3,()=>{throw Error('hidden gait sampling');});
models._bindings.clear();models.dispose();
''')


def test_pending_decode_coalesces_leases_and_cache_hits_remain_owned():
    node_check('''
const models=new ActorViewportModels({group:{add(){}},resolveMetadata:async()=>({actors:[]})});
let finish,decodes=0;
models._decode=async(metadata,key,pending)=>{
 decodes++;await new Promise(resolve=>finish=resolve);
 const entry={key,refs:pending.consumers,bytes:10,roots:[],description:{}};
 models._cache.set(key,entry);return entry;
};
const a=models._acquire({appearance_key:'one'}),b=models._acquire({appearance_key:'one'});
await Promise.resolve();finish();
const [first,second]=await Promise.all([a,b]);
assert.equal(first,second);assert.equal(decodes,1);assert.equal(first.refs,2);
models._releaseEntry(first);assert.equal(second.refs,1);
models._releaseEntry(second);assert.equal(first.refs,0);
const cached=await models._acquire({appearance_key:'one'});
assert.equal(cached,first);assert.equal(cached.refs,1);assert.equal(decodes,1);
assert.equal(models.stats.deduplicated,1);assert.equal(models.stats.hits,1);
models._releaseEntry(cached);models.dispose();assert.equal(first.disposed,true);
''')


def test_cache_evicts_inactive_assets_but_preserves_visible_model_leases():
    node_check('''
const models=new ActorViewportModels({group:{add(){}},resolveMetadata:async()=>({actors:[]})});
const make=(key,refs=0,bytes=10)=>({key,refs,bytes,roots:[],description:{}});
const pinned=make('visible',1);models._cache.set(pinned.key,pinned);
for(let i=0;i<11;i++) models._cache.set('old'+i,make('old'+i));
models._makeRoom(10);
assert.equal(models._cache.size,11);assert.equal(models._cache.get('visible'),pinned);
assert.equal(models._cache.has('old0'),false);assert.equal(pinned.disposed,undefined);
const large=make('large',1,128*1024*1024);models._cache.clear();models._cache.set('large',large);
assert.throws(()=>models._makeRoom(1),/cache limit/);assert.equal(large.disposed,undefined);
models._releaseEntry(large);models.dispose();assert.equal(large.disposed,true);
''')


def test_releasing_clone_disposes_its_skeleton_and_keeps_shared_geometry_until_eviction():
    node_check('''
const models=new ActorViewportModels({group:{add(){}},resolveMetadata:async()=>({actors:[]})});
let geometryDisposals=0,cloneSkeletonDisposals=0,sourceSkeletonDisposals=0,materialDisposals=0,
 textureDisposals=0,imageCloses=0,removed=0;
const geometry={dispose(){geometryDisposals++;}},texture={isTexture:true,image:{close(){imageCloses++;}},dispose(){textureDisposals++;}},
 material={map:texture,dispose(){materialDisposals++;}},
 source={geometry,material,skeleton:{dispose(){sourceSkeletonDisposals++;}}};
const root={traverse(callback){callback(source);callback(source);}};
const entry={key:'asset',refs:1,bytes:10,roots:[root,root],description:{}};
models._cache.set(entry.key,entry);
const node={userData:{modelReady:true}};
const binding={item:{a:{},kind:'human',index:0,node},entry,
 root:{removeFromParent(){removed++;}},model:{traverse(callback){callback({geometry,material,
  skeleton:{dispose(){cloneSkeletonDisposals++;}}});}},meshes:[]};
models._releaseBinding(binding);
assert.equal(node.userData.modelReady,false);assert.equal(removed,1);
assert.equal(cloneSkeletonDisposals,1);assert.equal(geometryDisposals,0);assert.equal(entry.refs,0);
models.dispose();models._disposeEntry(entry);models.dispose();
assert.equal(geometryDisposals,1);assert.equal(sourceSkeletonDisposals,1);
assert.equal(materialDisposals,1);assert.equal(textureDisposals,1);assert.equal(imageCloses,1);
''')
