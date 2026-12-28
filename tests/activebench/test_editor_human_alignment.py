"""Trusted native heading migration is explicit, immutable and idempotent."""
import base64
from pathlib import Path
import shutil
import subprocess

import pytest


def test_missing_native_heading_alignment_preserves_authoring_and_explicit_values():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for browser heading alignment contracts')
    source = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/actor_editing.js'
    module = 'data:text/javascript;base64,' + base64.b64encode(source.read_bytes()).decode()
    program = '''
import assert from 'node:assert/strict';
const {alignMissingHumanHeadings: align,alignMissingHumanHeading: alignOne} = await import(process.argv[1]);
const walker = {name:'walker',asset:'/a.urdf',motion:'/walk.pkl',grounding:{offsets:[.1]},
 editor_provenance:{source:'original'},trajectory:{type:'waypoint_patrol',speed:.4,
 phase:.7,mode:'loop',waypoints:[[1,2,3],[4,5,6]],face_motion:true}};
const variant = changes => ({...structuredClone(walker),...changes});
const humans = [walker,
 variant({trajectory:{...walker.trajectory,heading_offset_rad:0}}),
 variant({trajectory:{...walker.trajectory,heading_offset_rad:.3}}),
 variant({trajectory:{...walker.trajectory,type:'recorded_crowd',path:'old.npz'}}),
 variant({trajectory:{...walker.trajectory,face_motion:false}}),
 variant({asset:'/unknown.urdf'}),variant({motion:'/other.pkl'}),
 variant({asset:'/a.urdf/../a.urdf'}),
 variant({trajectory:{...walker.trajectory,heading_offset_rad:null}}),
 variant({trajectory:{...walker.trajectory,heading_offset_rad:undefined}})];
const project={schema:'fixture',scenes:['s1','s2'].map(id=>({id,
 difficulty_profiles:Object.fromEntries(['d1','d2','d3'].map(d=>[d,{humans:structuredClone(humans),distractors:[]}]))}))};
const presets=[{spec:{asset:'/a.urdf',motion:'/walk.pkl'}}];
const before=structuredClone({project,presets});
for(const [index,actor] of humans.entries()) {
 const snapshot=structuredClone(actor), result=alignOne(actor,presets);
 assert.equal(result.aligned,index===0);
 assert.deepEqual(actor,snapshot);
 if(index) assert.equal(result.actor,actor);
 else {
  assert.notEqual(result.actor,actor);
  const expected=structuredClone(actor);
  expected.trajectory.heading_offset_rad=Math.PI/2;
  expected.editor_provenance.heading_alignment={schema:'native_gait_travel_alignment_v1',previous_offset:'omitted',heading_offset_rad:Math.PI/2,validation_status:'pending'};
  assert.deepEqual(result.actor,expected);
  assert.equal(alignOne(result.actor,presets).actor,result.actor);
  result.actor.grounding.offsets[0]=999;
  assert.deepEqual(actor,snapshot);
 }
}
assert.equal(alignOne(walker,[]).actor,walker);
assert.equal(alignOne({...walker,trajectory:{...walker.trajectory,face_motion:undefined}},presets).aligned,true);

const result=align(project,presets);
assert.deepEqual({project,presets},before);
assert.notEqual(result.project,project);
assert.equal(result.aligned.length,6);
const expected=structuredClone(project);
for(const scene of expected.scenes) for(const profile of Object.values(scene.difficulty_profiles)) {
 const actor=profile.humans[0];
 actor.trajectory.heading_offset_rad=Math.PI/2;
 actor.editor_provenance.heading_alignment={schema:'native_gait_travel_alignment_v1',previous_offset:'omitted',heading_offset_rad:Math.PI/2,validation_status:'pending'};
}
assert.deepEqual(result.project,expected);
assert.deepEqual(result.aligned[0],{sceneId:'s1',difficulty:'d1',index:0,name:'walker'});
const repeated=align(result.project,presets);
assert.equal(repeated.project,result.project);assert.deepEqual(repeated.aligned,[]);
assert.equal(align(project,[]).project,project);
assert.deepEqual(align(project,[presets[0].spec]).project,expected);
result.project.scenes[0].difficulty_profiles.d1.humans[0].grounding.offsets[0]=999;
assert.deepEqual({project,presets},before);
'''
    result = subprocess.run([node, '--input-type=module', '-e', program, module],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_aligned_authoring_heading_reaches_native_recording_without_changing_travel(tmp_path):
    import copy
    import json
    import math

    import numpy as np

    from activebench.humans import RecordedHumanTrajectory
    from campaign_editor.backends.activebench.document import compile_human_recording

    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for the authoring-to-native recording contract')
    actor = dict(name='walker', asset='/trusted.urdf', motion='/trusted.pkl',
                 trajectory=dict(type='waypoint_patrol', mode='loop', speed=1., phase=0.,
                                 face_motion=True,
                                 waypoints=[[0., 0., 0.], [1., 0., 0.],
                                            [1., 0., 1.], [0., 0., 1.]]))
    before = copy.deepcopy(actor)
    source = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/actor_editing.js'
    module = 'data:text/javascript;base64,' + base64.b64encode(source.read_bytes()).decode()
    program = '''
import fs from 'node:fs';
import assert from 'node:assert/strict';
const {alignMissingHumanHeading:align} = await import(process.argv[1]);
const actor=JSON.parse(fs.readFileSync(0,'utf8')), before=structuredClone(actor);
const result=align(actor,[{spec:{asset:actor.asset,motion:actor.motion}}]);
assert.equal(result.aligned,true);assert.deepEqual(actor,before);
process.stdout.write(JSON.stringify(result.actor));
'''
    output = subprocess.run([node, '--input-type=module', '-e', program, module],
                            input=json.dumps(actor), capture_output=True, text=True,
                            check=True, timeout=30)
    aligned = json.loads(output.stdout)
    assert actor == before
    for field in ('waypoints', 'speed', 'phase'):
        assert aligned['trajectory'][field] == before['trajectory'][field]
    legacy_spec = compile_human_recording([actor], 4., tmp_path / 'legacy.npz')
    aligned_spec = compile_human_recording([aligned], 4., tmp_path / 'aligned.npz')
    legacy = RecordedHumanTrajectory(dict(legacy_spec, index=0))
    track = RecordedHumanTrajectory(dict(aligned_spec, index=0))
    np.testing.assert_array_equal(track.data[0], legacy.data[0])
    np.testing.assert_array_equal(track.data[1], legacy.data[1])
    np.testing.assert_allclose(track.data[2] - legacy.data[2], math.pi / 2,
                               atol=1e-14, rtol=0.)
    for time in (.5, 1.5, 2.5, 3.5):
        _, yaw, _ = track.state_at(time)
        travel = track.state_at(time + .01)[0] - track.state_at(time - .01)[0]
        travel /= np.linalg.norm(travel)
        np.testing.assert_allclose([math.sin(yaw), 0., math.cos(yaw)], travel,
                                   atol=1e-12, rtol=0.)
