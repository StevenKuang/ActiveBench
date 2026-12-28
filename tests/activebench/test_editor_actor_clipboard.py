"""Native-seed and real-Node contracts for the in-memory single-actor clipboard."""
import base64
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from activebench.distractors import make_trajectory


def node_check(program):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for browser actor clipboard contracts')
    source = Path(__file__).resolve().parents[2]/'src/campaign_editor/static/actor_clipboard.js'
    module = 'data:text/javascript;base64,'+base64.b64encode(source.read_bytes()).decode()
    code = "import assert from 'node:assert/strict';\nconst {copyActor: copy,pasteActor: paste}=await import(process.argv[1]);\n"+program
    result = subprocess.run([node, '--input-type=module', '-e', code, module],
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout+result.stderr
    return json.loads(result.stdout) if result.stdout else None


CONTEXT = "const ctx={sceneId:'room',sceneIdentity:{asset:'scene.ply',revision:'sha'},documentGeneration:3,difficulty:'d2'};"


@pytest.mark.parametrize('trajectory', [
    dict(type='waypoint_patrol', waypoints=[[1, 2, 3], [4, 5, 6]], speed=.4,
         phase=.7, mode='pingpong', heading_offset_rad=1.5708, face_motion=True),
    dict(type='circle', center=[1, 2, 3], radius=4, angular_speed=.4, phase=.9),
    dict(type='random_walk', bounds_min=[0, 1, 2], bounds_max=[4, 5, 6],
         seed=0, speed=.3, mode='loop', num_waypoints=10),
])
def test_paths_assets_deep_copy_name_collisions_and_condition_evidence(trajectory):
    node_check(CONTEXT+'''
const actor={name:'box',object_template:'box.json',scale:null,object_diag_m:.7,
 trajectory:TRAJECTORY,pose:{quaternion:[0,0,0,1]},editor_provenance:{
 geometry:{sha256:'mesh_hash'},support:{success:true,endpoint_support_y:[2,5],
 schema:'full_static_sweep'},asset_hashes:{'box.json':'immutable_hash'},
 timed_separation:{success:true},phase_proof:{success:true},initial_clearance:{success:true},
 overall_validation:{passed:true},validation:{success:true},
 nested:{object_pairs:[{success:true}],static_contact_margin_m:.02}}};
const before=structuredClone(actor);
const clipboard=copy({...ctx,actor,kind:'object',actorIndex:2,trajectorySeed:41});
assert.deepEqual(actor,before);assert.deepEqual(clipboard.actor.trajectory,actor.trajectory);
const first=paste(clipboard,{...ctx,difficulty:'d3',actors:[]});
assert.equal(first.name,'box');assert.deepEqual(first.trajectory,actor.trajectory);
assert.deepEqual(first.pose,actor.pose);assert.equal(first.scale,null);
assert.deepEqual(first.editor_provenance.support,actor.editor_provenance.support);
assert.deepEqual(first.editor_provenance.geometry,actor.editor_provenance.geometry);
assert.deepEqual(first.editor_provenance.asset_hashes,actor.editor_provenance.asset_hashes);
for(const key of ['timed_separation','phase_proof','initial_clearance','overall_validation','validation']) assert.ok(!(key in first.editor_provenance));
assert.ok(!('object_pairs' in first.editor_provenance.nested));
assert.equal(first.editor_provenance.clipboard.interaction_validation_status,'pending');
const actors=[actor,{...actor,name:'box_2'}],originalActors=structuredClone(actors);
const second=paste(clipboard,{...ctx,difficulty:'d1',actors});assert.equal(second.name,'box_3');
assert.deepEqual(actors,originalActors);
const third=paste(clipboard,{...ctx,actors:[...actors,second]});assert.equal(third.name,'box_4');
second.trajectory.extra='second';second.editor_provenance.support.endpoint_support_y[0]=999;
clipboard.actor.trajectory.extra='clipboard';clipboard.actor.pose.quaternion[0]=2;
assert.deepEqual(actor,before);assert.ok(!('extra' in first.trajectory));assert.equal(first.pose.quaternion[0],0);
'''.replace('TRAJECTORY', json.dumps(trajectory)))


def test_implicit_random_seed_is_frozen_and_native_executed_positions_match():
    trajectory = dict(type='random_walk', bounds_min=[-2, 0, -1], bounds_max=[3, 1, 4],
                      num_waypoints=8, speed=.5, mode='pingpong')
    result = node_check(CONTEXT+'''
const actor={name:'random',object_template:'box.json',trajectory:TRAJECTORY};
const clipboard=copy({...ctx,actor,kind:'object',actorIndex:4,trajectorySeed:23});
const pasted=paste(clipboard,{...ctx,difficulty:'d3',actors:[actor]});
assert.equal(pasted.trajectory.seed,27);assert.ok(!('seed' in actor.trajectory));
assert.equal(pasted.editor_provenance.clipboard.frozen_random_walk_seed,27);
process.stdout.write(JSON.stringify(pasted.trajectory));
'''.replace('TRAJECTORY', json.dumps(trajectory)))
    original = make_trajectory(trajectory, seed=23+4)
    copied = make_trajectory(result, seed=23+99)
    for time in np.linspace(0, 300, 137):
        np.testing.assert_array_equal(original.pose_at(float(time))[0], copied.pose_at(float(time))[0])


def test_human_recording_and_grounding_are_deep_copied_without_rewriting_hashes():
    node_check(CONTEXT+'''
const actor={name:'walker',asset:'female.urdf',motion:'walk.pkl',uniform_scale:.95,
 root_height:.855,body_radius:.5,body_height:1.6,gait_phase:.3,
 grounding:{schema:'native_gait_skin_floor_v1',offsets_y_m:[.1,.2],asset_hashes:{'female.urdf':'asset_sha'}},
 trajectory:{type:'recorded_crowd',path:'/immutable/record.npz',index:2,sha256:'record_sha',
 heading_offset_rad:1.5708,immutable_revision:'snapshot'}};
const before=structuredClone(actor),clipboard=copy({...ctx,actor,kind:'human',actorIndex:2});
const pasted=paste(clipboard,{...ctx,difficulty:'d3',actors:[]});
for(const key of Object.keys(actor)) assert.deepEqual(pasted[key],actor[key]);
pasted.grounding.offsets_y_m[0]=8;clipboard.actor.grounding.asset_hashes['female.urdf']='changed';
assert.deepEqual(actor,before);assert.equal(pasted.grounding.asset_hashes['female.urdf'],'asset_sha');
assert.equal(pasted.trajectory.path,'/immutable/record.npz');
const waypoint={...actor,trajectory:{type:'waypoint_patrol',waypoints:[[0,1,2],[3,4,5]],speed:.2}};
assert.deepEqual(paste(copy({...ctx,actor:waypoint,kind:'human',actorIndex:0}),{...ctx,actors:[]}).trajectory,waypoint.trajectory);
''')


def test_d0_cross_document_scene_and_invalid_input_are_atomic():
    node_check(CONTEXT+'''
const actor={name:'box',object_template:'box.json',trajectory:{type:'circle',center:[0,0,0],radius:1}};
const clipboard=copy({...ctx,actor,kind:'object',actorIndex:0}),before=structuredClone({actor,clipboard});
for(const changes of [{difficulty:'d0'},{sceneId:'other'},{sceneIdentity:{asset:'different'}},
 {documentGeneration:4},{actors:null}]) assert.throws(()=>paste(clipboard,{...ctx,actors:[],...changes}));
for(const changes of [{difficulty:'d0'},{kind:'animal'},{kind:'human'},
 {documentGeneration:null},{actorIndex:-1}]) assert.throws(()=>copy({...ctx,actor,kind:'object',actorIndex:0,...changes}));
assert.throws(()=>copy({...ctx,actor:{...actor,trajectory:{type:'random_walk'}},kind:'object',actorIndex:2}));
assert.deepEqual({actor,clipboard},before);
const zero={...actor,trajectory:{type:'random_walk',seed:0,bounds_min:[0,0,0],bounds_max:[1,0,1]}};
assert.equal(copy({...ctx,actor:zero,kind:'object',actorIndex:9}).actor.trajectory.seed,0);
''')
