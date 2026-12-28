"""CPU edge and lifecycle contracts for reversible GPU Gaussian cutaway views."""
import base64
import json
from pathlib import Path
import shutil
import subprocess

import pytest


SOURCE = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/gaussian_cutaway.js'


def node_check(program):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for the Gaussian cutaway contracts')
    source = SOURCE.read_text().replace("import * as THREE from 'three';", 'const THREE = globalThis.__cutawayThree;')
    module = 'data:text/javascript;base64,' + base64.b64encode(source.encode()).decode()
    code = '''
import assert from 'node:assert/strict';
class Vector3 { constructor(x=0,y=0,z=0){this.set(x,y,z);} set(x,y,z){Object.assign(this,{x,y,z});return this;} }
globalThis.__cutawayThree={Vector3};
const {cutawayParameters, pointVisibleInCutaway, GaussianCutaway}=await import(process.argv[1]);
const defaults={enabled:true,floorY:1,roofY:3,cropEnabled:true,boundsXZ:[[-2,-4],[8,6]],
 sideEnabled:true,sideFace:'auto',sideDepth:.8,cameraPosition:[12,4,1],target:[3,1,1]};
class Uniform {constructor({value}){this.value=value;}}
class Dyno {constructor(options){this.options=options;}}
const dyno={Dyno,DynoFloat:Uniform,DynoVec3:Uniform,Gsplat:{type:'Gsplat'}};
const mesh=()=>({versions:0,updateVersion(){this.versions++;},updateGenerator(){throw Error('The fixed graph must not be rebuilt');},dispose(){throw Error('The view does not own the source mesh');}});
''' + program
    result = subprocess.run([node, '--input-type=module', '-e', code, module], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout) if result.stdout else None


def test_roof_and_horizontal_footprint_have_inclusive_boundary_edges():
    node_check('''
const p={...defaults,sideEnabled:false};
for(const point of [[-2,1,-4],[8,3,6],[3,.85,1],[3,-100,1]]) assert.equal(pointVisibleInCutaway(point,p),true);
for(const point of [[-2.00001,1,0],[8.00001,1,0],[0,1,-4.00001],[0,1,6.00001],[3,3.00001,1]])
 assert.equal(pointVisibleInCutaway(point,p),false);
assert.equal(pointVisibleInCutaway([3,-100,1],{...p,cropEnabled:false}),true);
assert.equal(pointVisibleInCutaway([900,900,900],{...p,enabled:false}),true);
''')


def test_multilevel_scene_floor_below_navigation_reference_survives_footprint_crop():
    node_check('''
const p={...defaults,floorY:0,roofY:2.2,sideEnabled:false};
for(const y of [-100,-4.4,-.151,-.15,0,1,2.2]) {
 assert.equal(pointVisibleInCutaway([0,y,0],p),true);
 assert.equal(pointVisibleInCutaway([0,y,0],{...p,floorY:1}),true);
 assert.equal(pointVisibleInCutaway([-2.001,y,0],p),false);
}
assert.equal(pointVisibleInCutaway([0,2.20001,0],p),false);
const view=new GaussianCutaway({dyno}),source=mesh();view.attach(source);view.update(p);
const versions=source.versions;view.update({...p,floorY:1});
assert.equal(source.versions,versions);
assert.equal(view._uniforms.cropMin.value.y,0);
''')


@pytest.mark.parametrize('face,kept,hidden', [
    ('x+', [7.2,2,0], [7.20001,2,0]),
    ('x-', [-1.2,2,0], [-1.20001,2,0]),
    ('z+', [0,2,5.2], [0,2,5.20001]),
    ('z-', [0,2,-3.2], [0,2,-3.20001]),
])
def test_side_faces_cut_only_the_requested_near_strip(face, kept, hidden):
    node_check(f'''
const p={{...defaults,sideFace:{json.dumps(face)}}};
assert.equal(pointVisibleInCutaway({json.dumps(kept)},p),true);
assert.equal(pointVisibleInCutaway({json.dumps(hidden)},p),false);
const floor={json.dumps(hidden)};floor[1]=1.1;
assert.equal(pointVisibleInCutaway(floor,p),true);
floor[1]=1.10001;assert.equal(pointVisibleInCutaway(floor,p),false);
''')


def test_auto_face_uses_camera_azimuth_and_disables_side_cut_for_top_view():
    node_check('''
for(const [camera,face] of [[[12,4,1],'x+'],[[-12,4,1],'x-'],[[3,4,12],'z+'],[[3,4,-12],'z-'],[[5,1,3],'x+']]) {
 const p=cutawayParameters({...defaults,cameraPosition:camera});assert.equal(p.face,face);assert.equal(p.effectiveSideEnabled,true);
}
for(const cameraPosition of [[3,50,1],[3,-50,1],[3.00001,1,1],[3,1,1]]) {
 const p=cutawayParameters({...defaults,cameraPosition});assert.equal(p.face,null);assert.equal(p.effectiveSideEnabled,false);
 assert.equal(pointVisibleInCutaway([7.9,2,0],{...defaults,cameraPosition}),true);
}
const manual=cutawayParameters({...defaults,sideFace:'x+',cameraPosition:[3,50,1]});
assert.equal(manual.face,'x+');assert.equal(manual.effectiveSideEnabled,true);
''')


@pytest.mark.parametrize('patch', [
    {'floorY': None}, {'roofY': 1.1}, {'boundsXZ': [[0, 0], [0, 2]]},
    {'boundsXZ': [[0, 0], [2, -1]]}, {'sideFace': 'ceiling'}, {'sideDepth': 0},
    {'sideDepth': 10}, {'cameraPosition': [1, 2]}, {'enabled': 'true'},
    {'cropEnabled': 1}, {'sideEnabled': None},
])
def test_invalid_or_ambiguous_cut_settings_fail_explicitly(patch):
    node_check(f'assert.throws(()=>cutawayParameters({{...defaults,...{json.dumps(patch)}}}));')


def test_nonfinite_coordinates_and_invalid_updates_do_not_replace_valid_state():
    node_check('''
for(const value of [NaN,Infinity,-Infinity]) {
 assert.throws(()=>cutawayParameters({...defaults,roofY:value}));
 assert.throws(()=>pointVisibleInCutaway([0,value,0],defaults));
}
const view=new GaussianCutaway({dyno});view.update(defaults);const previous=view.stats.params;
assert.throws(()=>view.update({...defaults,sideDepth:200}));assert.deepEqual(view.stats.params,previous);
''')


def test_same_auto_quadrant_and_disabled_controls_do_not_regenerate_or_recompile():
    node_check('''
const view=new GaussianCutaway({dyno}),source=mesh(),modifier=view.modifier;
view.attach(source);assert.equal(source.versions,1);
view.update(defaults);assert.equal(source.versions,2);
for(let i=0;i<100;i++) view.update({...defaults,cameraPosition:[12+i*.01,4+i*.001,1+i*.01]});
assert.equal(source.versions,2);assert.equal(view.modifier,modifier);
view.update({...defaults,cameraPosition:[3,4,12]});assert.equal(source.versions,3);assert.equal(view.stats.face,'z+');
view.update({...defaults,enabled:false});assert.equal(source.versions,4);
view.update({...defaults,enabled:false,roofY:4,sideDepth:2,boundsXZ:[[-30,-40],[80,60]]});assert.equal(source.versions,4);
view.update({...defaults,sideEnabled:false,cropEnabled:false});assert.equal(source.versions,5);
view.update({...defaults,sideEnabled:false,cropEnabled:false,sideFace:'z-',sideDepth:2,boundsXZ:[[-30,-40],[80,60]]});
assert.equal(source.versions,5);
''')


def test_detach_restores_source_and_reattach_reuses_fixed_graph_without_owning_mesh():
    node_check('''
const view=new GaussianCutaway({dyno}),first=mesh(),second=mesh();
view.update(defaults);assert.equal(view.stats.versionUpdates,0);
view.attach(first);assert.equal(first.versions,1);
view.attach(first);assert.equal(first.versions,1);
view.detach();assert.equal(first.versions,2);assert.equal(view.stats.attached,false);assert.equal(view._uniforms.enabled.value,0);
view.attach(second);assert.equal(second.versions,1);assert.equal(view._uniforms.enabled.value,1);
view.dispose();assert.equal(second.versions,2);assert.equal(view.stats.disposed,true);
view.dispose();assert.equal(second.versions,2);
assert.throws(()=>view.update(defaults),/disposed/);assert.throws(()=>view.attach(first),/disposed/);
''')


def test_input_bounds_and_stats_are_independent_from_live_caller_mutation():
    node_check('''
const view=new GaussianCutaway({dyno}),p=structuredClone(defaults);view.update(p);
p.boundsXZ[0][0]=-100;p.cameraPosition[0]=-100;
assert.equal(view.stats.params.boundsXZ[0][0],-2);assert.equal(view.stats.face,'x+');
const stats=view.stats;stats.params.boundsXZ[1][0]=999;assert.equal(view.stats.params.boundsXZ[1][0],8);
''')
