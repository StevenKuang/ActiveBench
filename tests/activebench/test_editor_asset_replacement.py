"""Execute the browser's pure replacement contract in real Node, CPU only."""
import base64
import json
from pathlib import Path
import shutil
import subprocess

import pytest


def node_check(program):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for browser asset replacement contracts')
    source = Path(__file__).resolve().parents[2]/'src/campaign_editor/static/actor_editing.js'
    module = 'data:text/javascript;base64,'+base64.b64encode(source.read_bytes()).decode()
    code = "import assert from 'node:assert/strict';\nconst {replaceObjectAsset: replace, replaceHumanAsset: replaceHuman, liftActorPath: lift} = await import(process.argv[1]);\n"+program
    completed = subprocess.run([node, '--input-type=module', '-e', code, module],
                               text=True, capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stdout+completed.stderr


@pytest.mark.parametrize('trajectory', [
    dict(type='waypoint_patrol', mode='loop', waypoints=[[1, 3, 2], [4, 5, 6]], speed=.3,
         phase=.2, face_motion=True, heading_offset_rad=1.57, seed=7),
    dict(type='circle', center=[1, 2, 3], radius=4, angular_speed=.2, phase=.4),
    dict(type='random_walk', seed=41, bounds=[[-2, 0, -1], [2, 0, 1]], speed=.5),
    dict(type='recorded', recording={'path': 'fixture.npz', 'index': 2}, interpolation='linear'),
])
def test_replacement_keeps_every_path_field_and_uses_only_new_asset(trajectory):
    node_check('''
const trajectory = TRAJECTORY;
const actor = {name:'selected', object_template:'old.json', scale:2, object_diag_m:8,
  old_asset_dimension:99, trajectory, editor_provenance:{support:{valid:true}}};
const preset = {kind:'object', label:'UI label', spec:{object_template:'new.json',
  object_diag_m:.6, collision:{shape:'box', dimensions:[1,2,3]}, label:'UI', id:'catalog',
  support_root_offset_m:99, geometry:{valid:true}, qualification:'passed',
  placement:{safe:true}, native_qualification:{passed:true}, grounding:'measured',
  gait:{safe:true}, measurement_status:'passed', editor_provenance:{support:{valid:true}}}};
const before=structuredClone({actor,preset});
const result=replace(actor,preset);
assert.deepEqual({actor,preset},before);
assert.deepEqual(result.trajectory,trajectory);
assert.equal(result.name,'selected');
assert.equal(result.object_template,'new.json');
assert.equal(result.object_diag_m,.6);
for(const key of ['scale','old_asset_dimension','label','id','kind','support_root_offset_m','geometry','qualification','placement','native_qualification','grounding','gait','measurement_status','collision']) assert.ok(!(key in result));
assert.ok(!('collision' in result));
assert.deepEqual(result.editor_provenance,{schema:'object_asset_replacement_v1',asset_replacement:{
 previous_template:'old.json',new_template:'new.json',path_preserved:true,validation_status:'pending',grounding_status:'unverified'}});
result.trajectory.extra={value:1};
if(result.trajectory.waypoints) result.trajectory.waypoints[0][1]=999;
result.object_diag_m=999;
assert.deepEqual({actor,preset},before);
const repeated=replace(result,{object_template:'third.json',scale:.8,object_diag_m:.2});
assert.deepEqual(repeated.trajectory,result.trajectory);
assert.equal(repeated.scale,.8);
assert.equal(repeated.editor_provenance.asset_replacement.previous_template,'new.json');
'''.replace('TRAJECTORY', json.dumps(trajectory)))


def test_noop_preserves_evidence_but_returns_deep_copy_and_scale_presence_matters():
    node_check('''
const actor={name:'a',object_template:'same.json',scale:1,object_diag_m:.6,
 trajectory:{type:'circle',center:[0,7,0]},editor_provenance:{validated:true}};
const result=replace(actor,{kind:'object',spec:{object_template:'same.json',scale:1,object_diag_m:.6}});
assert.deepEqual(result,actor);assert.notEqual(result,actor);assert.notEqual(result.trajectory,actor.trajectory);
result.editor_provenance.validated=false;assert.equal(actor.editor_provenance.validated,true);
const omitted=replace(actor,{object_template:'same.json',object_diag_m:.6});
assert.ok(!('scale' in omitted));assert.equal(omitted.editor_provenance.asset_replacement.validation_status,'pending');
const sizeChanged=replace(actor,{object_template:'same.json',scale:1,object_diag_m:.9});
assert.equal(sizeChanged.object_diag_m,.9);assert.equal(sizeChanged.trajectory.center[1],7);
const absent={object_template:'same.json',trajectory:{type:'random_walk',seed:13}};
assert.deepEqual(replace(absent,{object_template:'same.json'}),absent);
''')


def test_invalid_input_is_atomic_and_rejects_humans_and_bad_dimensions():
    node_check('''
const actor={name:'a',object_template:'old.json',trajectory:{type:'circle',center:[1,2,3]}};
for(const preset of [null,[],{}, {spec:null}, {object_template:''}, {object_template:42},
 {kind:'human',spec:{object_template:'new.json'}}, {object_template:'new.json',asset:'human.urdf'},
 {spec:{kind:'human',object_template:'new.json'}},
 {object_template:'new.json',object_diag_m:null},
 ...[0,-1,NaN,Infinity,'1'].flatMap(value=>[
 {object_template:'new.json',scale:value},{object_template:'new.json',object_diag_m:value}])]) {
 const before=structuredClone(actor);assert.throws(()=>replace(actor,preset));assert.deepEqual(actor,before);
}
assert.throws(()=>replace({asset:'human.urdf',trajectory:{}},{object_template:'new.json'}));
assert.throws(()=>replace({object_template:'old.json'},{object_template:'new.json'}));
''')


def test_null_scale_is_native_default_and_equivalent_to_absent_override():
    node_check('''
const actor={name:'old',object_template:'old.json',scale:null,
 trajectory:{type:'circle',center:[0,9,0]},editor_provenance:{valid:true}};
const changed=replace(actor,{object_template:'new.json',scale:null});
assert.ok(!('scale' in changed));
assert.equal(changed.trajectory.center[1],9);assert.equal(actor.scale,null);
const scaled={...actor,scale:2};
assert.ok(!('scale' in replace(scaled,{object_template:'new.json',scale:null})));
const noop=replace(actor,{object_template:'old.json'});
assert.deepEqual(noop,actor);assert.notEqual(noop,actor);
assert.deepEqual(replace({object_template:'old.json',trajectory:actor.trajectory},
 {object_template:'old.json',scale:null}),{object_template:'old.json',trajectory:actor.trajectory});
assert.equal(replace(actor,{object_template:'new.json',scale:.5}).scale,.5);
''')


@pytest.mark.parametrize('trajectory', [
    dict(type='waypoint_patrol', waypoints=[[1, 2, 3], [4, 5, 6]], mode='loop', speed=.4,
         heading_offset_rad=1.5708, face_motion=True, phase=.8),
    dict(type='recorded_crowd', path='recorded.npz', index=3, heading_offset_rad=.3,
         source_revision='immutable', sample_times=[0, .5, 1]),
])
def test_human_replacement_binds_new_grounding_and_keeps_motion_contract(trajectory):
    node_check('''
function human(model) {
 const asset=`/humans/${model}.urdf`,motion=`/humans/${model}.pkl`;
 return {asset,motion,appearance:model,root_height:.855,body_radius:.5,body_height:1.6,
 uniform_scale:.95,gait_phase:.2,grounding:{schema:'native_gait_skin_floor_v1',
 reference_root_height_m:.9,offsets_y_m:Array(130).fill(.01),asset_hashes:{
 [asset]:'a'.repeat(64),[motion]:'b'.repeat(64),
 [`/humans/${model}.ao_config.json`]:'c'.repeat(64),[`/humans/${model}.glb`]:'d'.repeat(64)}}};
}
const actor={...human('old'),name:'keep',trajectory:TRAJECTORY,
 editor_provenance:{support:{passed:true}}};
const preset={kind:'human',spec:{...human('new'),root_height:.9,uniform_scale:1,
 body_height:1.8,gait_phase:.6,editor_provenance:{qualification:'old'},native_qualification:'passed'}};
const before=structuredClone({actor,preset});
const result=replaceHuman(actor,preset);
assert.equal(result.name,'keep');assert.deepEqual(result.trajectory,actor.trajectory);
assert.equal(result.asset,preset.spec.asset);assert.equal(result.root_height,.9);
assert.equal(result.body_height,1.8);assert.equal(result.gait_phase,.6);
assert.deepEqual(result.grounding,preset.spec.grounding);
assert.notDeepEqual(result.grounding,actor.grounding);
assert.equal(result.editor_provenance.asset_replacement.validation_status,'pending');
assert.ok(!('native_qualification' in result));assert.ok(!('support' in result.editor_provenance));
result.grounding.offsets_y_m[0]=99;result.trajectory.extra={a:1};
assert.deepEqual({actor,preset},before);
assert.deepEqual(replaceHuman(actor,{kind:'human',spec:human('old')}),actor);
const bad={...human('new'),grounding:actor.grounding};
assert.throws(()=>replaceHuman(actor,bad));assert.deepEqual({actor,preset},before);
const ungrounded={...human('new'),grounding:null};delete ungrounded.uniform_scale;
const historical=replaceHuman(actor,ungrounded);
assert.ok(!('grounding' in historical));assert.ok(!('uniform_scale' in historical));
assert.equal(historical.editor_provenance.asset_replacement.grounding_status,'unverified');
const omitted={...human('new')};delete omitted.grounding;
assert.ok(!('grounding' in replaceHuman(actor,omitted)));
assert.throws(()=>replaceHuman(actor,{object_template:'box.json'}));
assert.throws(()=>replaceHuman(actor,{kind:'object',spec:human('new')}));
for(const value of [null,0,-1,Infinity,'1']) assert.throws(()=>replaceHuman(actor,{...human('new'),uniform_scale:value}));
'''.replace('TRAJECTORY', json.dumps(trajectory)))


@pytest.mark.parametrize('trajectory,points', [
    (dict(type='waypoint_patrol', mode='pingpong', waypoints=[[1, 2, 3], [4, 5, 6]],
          speed=.2, phase=.4, heading_offset_rad=.1, face_motion=True), 't.waypoints'),
    (dict(type='circle', center=[2, -1, 5], radius=2, angular_speed=.3, phase=.8), '[t.center]'),
    (dict(type='random_walk', bounds_min=[-2, 0, 1], bounds_max=[4, 2, 6],
          seed=53, mode='loop', speed=.2, num_waypoints=17), '[t.bounds_min,t.bounds_max]'),
])
def test_backend_lift_only_translates_y_and_marks_scene_validation_pending(trajectory, points):
    node_check('''
const trajectory=TRAJECTORY;
const actor={name:'object',object_template:'new.json',scale:null,trajectory,
 editor_provenance:{geometry:{passed:true},support:{safe:true},asset_replacement:{
 previous_template:'old.json',new_template:'new.json',path_preserved:true}}};
const before=structuredClone(actor),t=structuredClone(trajectory);
for(const point of POINTS) point[1]+=.37;
const result=lift(actor,.37);
assert.deepEqual(result.trajectory,t);assert.deepEqual(actor,before);
assert.equal(result.editor_provenance.asset_replacement.floor_adjustment.lift_m,.37);
assert.equal(result.editor_provenance.asset_replacement.floor_adjustment.source,'backend_lift_m');
assert.equal(result.editor_provenance.asset_replacement.geometry_validation_status,'pending');
assert.equal(result.editor_provenance.asset_replacement.validation_status,'pending');
assert.equal(result.editor_provenance.asset_replacement.previous_template,'old.json');
assert.ok(!('support' in result.editor_provenance));assert.ok(!('geometry' in result.editor_provenance));
const zero=lift(actor,0);assert.deepEqual(zero,actor);assert.notEqual(zero,actor);
result.trajectory.extra='isolated';assert.deepEqual(actor,before);
for(const amount of [-.1,NaN,Infinity,null,'1']) {assert.throws(()=>lift(actor,amount));assert.deepEqual(actor,before);}
'''.replace('TRAJECTORY', json.dumps(trajectory)).replace('POINTS', points))


def test_lift_rejects_unknown_recordings_humans_and_malformed_coordinates():
    node_check('''
for(const trajectory of [{type:'recorded_crowd',path:'x.npz'}, {type:'other'},
 {type:'waypoint_patrol',waypoints:[[1,NaN,3]]},
 {type:'circle',center:[1,2]}, {type:'random_walk',bounds_min:[1,2,3]}]) {
 const actor={object_template:'box.json',trajectory};
 const before=structuredClone(actor);assert.throws(()=>lift(actor,.1));assert.deepEqual(actor,before);
}
assert.throws(()=>lift({asset:'human.urdf',trajectory:{type:'circle',center:[0,0,0]}},.1));
''')
