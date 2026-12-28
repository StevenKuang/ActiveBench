"""Display-only drone placement, local loading and independent resource ownership."""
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
        pytest.skip('Node is required for drone display contracts')
    source = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/embodiment_model.js'
    body = re.sub(r'^import .+;\n', '', source.read_text(), flags=re.MULTILINE)
    module = 'data:text/javascript;base64,' + base64.b64encode(body.encode()).decode()
    code = "import assert from 'node:assert/strict';\nconst {embodimentDisplayTransform,embodimentHeading,EmbodimentModel}=await import(process.argv[1]);\n" + program
    result = subprocess.run([node, '--input-type=module', '-e', code, module],
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, (result.stdout + result.stderr).replace(module, '<embodiment_model.js>')
    return json.loads(result.stdout) if result.stdout else None


METADATA = dict(schema='campaign_editor_embodiment_model_v1', model_url='drone.glb',
                source_up='y', source_forward=[0, 0, -1], center_m=[0, 0, 0], bounding_radius_m=2.)


def test_declared_center_and_entire_radius_fit_preserve_source_shape():
    metadata = dict(METADATA, center_m=[2., -3., 4.])
    nodes = node_check('''
const metadata=METADATA;
const before=structuredClone(metadata), fit=embodimentDisplayTransform(metadata,.15);
assert.deepEqual(metadata,before);assert.equal(fit.scale,.075);
const c=Math.cos(fit.sourceYaw),s=Math.sin(fit.sourceYaw);
const points=[[4,-3,4],[0,-3,4],[2,-1,4],[2,-5,4],[2,-3,6],[2,-3,2],[2,-3,4]];
const placed=points.map(point=>{
 const local=point.map((v,i)=>(v+fit.offset[i])*fit.scale);
 return [c*local[0]+s*local[2],local[1],-s*local[0]+c*local[2]];
});
for(const p of placed) assert.ok(Math.hypot(...p)<=.15+1e-12);
assert.deepEqual(placed.at(-1),[0,0,0]);
process.stdout.write(JSON.stringify(placed));
'''.replace('METADATA', json.dumps(metadata)))
    assert np.allclose(np.linalg.norm(nodes[:-1], axis=1), .15)


def test_declared_front_matches_camera_minus_z_at_every_start_yaw():
    node_check('''
const base=METADATA;
for(const front of [[0,0,-1],[0,0,1],[1,0,0],[-1,0,0],[1,0,1],[-3,0,2]]) {
 const fit=embodimentDisplayTransform({...base,source_forward:front},.15);
 const norm=Math.hypot(...front);
 for(const yaw of [-Math.PI,-1,0,.3,Math.PI/2,Math.PI]) {
  const c=Math.cos(yaw+fit.sourceYaw),s=Math.sin(yaw+fit.sourceYaw);
  const actual=[(c*front[0]+s*front[2])/norm,0,(-s*front[0]+c*front[2])/norm];
  const expected=[-Math.sin(yaw),0,-Math.cos(yaw)];
  assert.ok(actual.every((v,i)=>Math.abs(v-expected[i])<1e-12));
 }
}
'''.replace('METADATA', json.dumps(METADATA)))


@pytest.mark.parametrize('bad', ['NaN', 'Infinity', '-1', '0', "'.15'", '1001'])
def test_invalid_body_radius_fails_explicitly(bad):
    node_check('''
assert.throws(()=>embodimentDisplayTransform(METADATA,BAD),/radius/);
'''.replace('METADATA', json.dumps(METADATA)).replace('BAD', bad))


def test_invalid_source_frames_and_unbounded_fit_fail_without_mutation():
    node_check('''
const base=METADATA;
for(const invalid of [
 {schema:'other'}, {source_up:'z'}, {center_m:[0,1]}, {center_m:[0,NaN,0]},
 {source_forward:[0,0,0]}, {source_forward:[0,1,-1]},
 {bounding_radius_m:0}, {bounding_radius_m:Infinity},{bounding_radius_m:1e-300}
]) assert.throws(()=>embodimentDisplayTransform({...base,...invalid},.15));
'''.replace('METADATA', json.dumps(METADATA)))


def test_heading_follows_yaw_once_and_keeps_body_level_with_camera_pitch():
    node_check('''
for(const yaw of [-3,-1,0,.7,Math.PI/2,3]) {
 for(const pitch of [-1.2,-.5,0,.8,1.2]) {
  const sy=Math.sin(yaw/2),cy=Math.cos(yaw/2),sx=Math.sin(pitch/2),cx=Math.cos(pitch/2);
  // Camera orientation is Y yaw followed by local X pitch.
  const q=[cy*sx,sy*cx,-sy*sx,cy*cx];
  const actual=embodimentHeading(q);
  assert.ok(Math.abs(Math.sin(actual-yaw))<1e-12);
  assert.ok(Math.cos(actual-yaw)>.999999999);
  assert.ok(Math.abs(embodimentHeading(q.map(v=>v*3))-actual)<1e-12);
 }
}
for(const bad of [[0,0,0,0],[NaN,0,0,1],[0,0,1],null]) assert.throws(()=>embodimentHeading(bad));
''')


def test_loading_is_coalesced_local_and_reused_across_updates():
    node_check('''
globalThis.location={href:'http://127.0.0.1:8774/',origin:'http://127.0.0.1:8774'};
let requests=0,decodes=0,notifications=0;
globalThis.fetch=async(url,options)=>{
 requests++;assert.equal(url,'http://127.0.0.1:8774/assets/drone/model.json');
 assert.equal(options.redirect,'error');assert.equal(options.credentials,'same-origin');
 return {ok:true,text:async()=>JSON.stringify(METADATA)};
};
const model=new EmbodimentModel({group:{add(){}},onStatus:()=>notifications++});
model._readModel=async(url)=>{decodes++;assert.equal(url,'http://127.0.0.1:8774/assets/drone/drone.glb');return {scene:{traverse(){}}};};
model._install=(gltf,metadata)=>{model.metadata=metadata;model.root={visible:true,removeFromParent(){}};model._asset=gltf;};
const first=model.load(),second=model.load();assert.equal(first,second);
await Promise.all([first,second]);assert.equal(model.ready,true);assert.equal(model.stats.status,'ready');
await model.load();assert.equal(requests,1);assert.equal(decodes,1);assert.equal(model.stats.loads,1);
assert.ok(notifications<=3);model.dispose();assert.equal(model.ready,false);model.dispose();
await assert.rejects(model.load(),/disposed/);
'''.replace('METADATA', json.dumps(METADATA)))


def test_loading_errors_can_retry_and_remote_urls_never_fetch():
    node_check('''
globalThis.location={href:'http://127.0.0.1:8774/',origin:'http://127.0.0.1:8774'};
let requests=0;
globalThis.fetch=async()=>{requests++;return {ok:true,text:async()=>JSON.stringify(METADATA)};};
const model=new EmbodimentModel({group:{add(){}}});
await assert.rejects(model.load('https://other.invalid/drone.json'),/same-origin/);
assert.equal(requests,0);assert.equal(model.stats.status,'error');
model._readModel=async()=>{throw Error('missing bundled model');};
await assert.rejects(model.load(),/missing bundled model/);assert.equal(requests,1);
model._readModel=async()=>({scene:{traverse(){}}});
model._install=(gltf,metadata)=>{model.root={visible:true,removeFromParent(){}};model.metadata=metadata;model._asset=gltf;};
await model.load();assert.equal(model.ready,true);assert.equal(requests,2);assert.equal(model.stats.loads,3);
model.dispose();
'''.replace('METADATA', json.dumps(METADATA)))


def test_dispose_cancels_loading_and_cannot_attach_a_late_model():
    node_check('''
globalThis.location={href:'http://127.0.0.1:8774/',origin:'http://127.0.0.1:8774'};
globalThis.fetch=async()=>({ok:true,text:async()=>JSON.stringify(METADATA)});
let finish,installed=0,released=0;
const model=new EmbodimentModel({group:{add(){}}});
model._readModel=()=>new Promise(resolve=>finish=resolve);
model._install=()=>{installed++;};
const loading=model.load();await new Promise(resolve=>setTimeout(resolve,0));
model.dispose();finish({scene:{traverse:visit=>visit({geometry:{dispose:()=>released++}})}});
await assert.rejects(loading,/cancelled/);assert.equal(installed,0);assert.equal(released,1);assert.equal(model.stats.status,'disposed');
'''.replace('METADATA', json.dumps(METADATA)))


def test_update_tracks_live_start_and_visibility_without_mutating_it():
    node_check('''
const vec=values=>({values:[...values],toArray(){return [...this.values];},fromArray(v){this.values=[...v];}});
const rotation=()=>({values:[],set(...v){this.values=v;}});
const model=new EmbodimentModel({group:{add(){}}});
model.metadata=METADATA;model._status='ready';
model.root={position:vec([0,0,0]),rotation:rotation(),visible:false};
model._fit={rotation:rotation(),scale:{setScalar(v){this.value=v;}}};
model._offset={position:vec([0,0,0])};
const node={position:vec([1,2,3]),quaternion:{toArray:()=>[0,Math.sin(.6/2),0,Math.cos(.6/2)]},visible:true};
const before=node.position.toArray();
model.update({node,radius:.15,pitch:Math.PI/2});
assert.deepEqual(model.root.position.toArray(),[1,2,3]);assert.ok(Math.abs(model.root.rotation.values[1]-.6)<1e-12);
assert.equal(model.root.rotation.values[0],0);assert.equal(model.root.rotation.values[2],0);
assert.equal(model._fit.scale.value,.075);assert.equal(model.root.visible,true);
model.update({node,radius:.15,volumesVisible:true});assert.equal(model.root.visible,true);
model.update({node,radius:.15,modelsVisible:false});assert.equal(model.root.visible,false);
model.update({node,radius:.15,cameraInside:true});assert.equal(model.root.visible,false);
node.visible=false;model.update({node,radius:.15});assert.equal(model.root.visible,false);
node.visible=true;node.position.values=[4,5,6];model.update({node,radius:.3});
assert.deepEqual(model.root.position.toArray(),[4,5,6]);assert.equal(model._fit.scale.value,.15);
assert.deepEqual(before,[1,2,3]);assert.deepEqual(node.position.toArray(),[4,5,6]);
model.update({node:null,radius:.3});assert.equal(model.root.visible,false);
'''.replace('METADATA', json.dumps(METADATA)))
