"""Opt-in native gait alignment across export, recordings and live preview.

These are CPU/interface contracts. They do not load avatar assets or establish
scene clearance; the quarter-turn maps the measured native clip +Z to path +X.
"""
import base64
import copy
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from activebench.distractors import make_trajectory
from activebench.humans import RecordedHumanTrajectory
from campaign_editor.backends.activebench.document import (
    compile_human_recording, compile_scene, new_project,
)
from campaign_editor.backends.activebench.motion import geometry_motion


DURATION = 18.
OFFSET = math.pi/2


def human(*, offset=None):
    trajectory = dict(type='waypoint_patrol', mode='loop', speed=.5, phase=.37,
        face_motion=True,
        waypoints=[[0.,0.,0.],[2.,0.,0.],[2.,0.,2.],[0.,0.,2.]])
    if offset is not None:
        trajectory['heading_offset_rad'] = offset
    # Shape-only fixture: no native model or motion asset is loaded by tests.
    return dict(name='walker',asset='fixture.urdf',motion='fixture.pkl',
        appearance='fixture',root_height=.9,body_radius=.53,body_height=1.8,
        trajectory=trajectory)


def recording(actor, path):
    result = compile_human_recording([actor],DURATION,path)
    return RecordedHumanTrajectory(dict(result,index=0)),result


def profiles(actor):
    return dict(difficulty_profiles={difficulty:dict(humans=[copy.deepcopy(actor)] if difficulty=='d3' else [],
        distractors=[]) for difficulty in ('d0','d1','d2','d3')})


def browser(cases):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for the pure browser motion contract')
    source = Path(__file__).resolve().parents[2]/'src/campaign_editor/static/motion.js'
    url = 'data:text/javascript;base64,'+base64.b64encode(source.read_bytes()).decode()
    program = '''
      import fs from 'node:fs';
      const {actorPose} = await import(process.argv[1]);
      const cases = JSON.parse(fs.readFileSync(0,'utf8'));
      process.stdout.write(JSON.stringify(cases.map(c=>actorPose(c.actor,c.kind,c.time,c.record))));
    '''
    result = subprocess.run([node,'--input-type=module','-e',program,url],
        input=json.dumps(cases),text=True,capture_output=True,check=True,timeout=30)
    return json.loads(result.stdout)


def assert_pose(actual, expected):
    np.testing.assert_allclose(actual[0],expected[0],atol=1e-10,rtol=1e-10)
    error = (actual[1]-expected[1]+math.pi)%(2*math.pi)-math.pi
    assert error == pytest.approx(0.,abs=1e-10)


def test_opt_in_changes_only_headings_and_aligns_native_forward_on_every_straight_segment(tmp_path):
    legacy = human()
    aligned = human(offset=OFFSET)
    before = copy.deepcopy([legacy,aligned])
    old,_ = recording(legacy,tmp_path/'legacy.npz')
    new,_ = recording(aligned,tmp_path/'aligned.npz')
    np.testing.assert_array_equal(new.data[0],old.data[0])
    np.testing.assert_array_equal(new.data[1],old.data[1])
    np.testing.assert_allclose(new.data[2]-old.data[2],OFFSET,atol=1e-14,rtol=0.)
    assert [legacy,aligned] == before
    assert old.data[4]['heading'] == 'atan2(-dz, dx)'
    assert 'heading_offset_scope' not in old.data[4]
    assert 'explicit per-trajectory heading_offset_rad' in new.data[4]['heading']
    times,positions,yaws,_,_ = new.data
    checked_directions = set()
    for index in range(1,len(times)-1):
        incoming = positions[index,0,[0,2]]-positions[index-1,0,[0,2]]
        outgoing = positions[index+1,0,[0,2]]-positions[index,0,[0,2]]
        incoming /= np.linalg.norm(incoming)
        outgoing /= np.linalg.norm(outgoing)
        # Exact turn knots retain the historical recording interpolation. All
        # straight-segment samples independently check clip-forward alignment.
        if not np.allclose(incoming,outgoing,atol=1e-12,rtol=0.):
            continue
        native_clip_forward = [math.sin(yaws[index,0]),math.cos(yaws[index,0])]
        np.testing.assert_allclose(native_clip_forward,outgoing,atol=1e-10,rtol=0.)
        checked_directions.add(tuple(np.round(outgoing,8)))
    assert checked_directions == {(1.,0.),(0.,1.),(-1.,0.),(0.,-1.)}


def test_explicit_zero_preserves_legacy_recording_values_and_metadata_heading(tmp_path):
    omitted,_ = recording(human(),tmp_path/'omitted.npz')
    zero,_ = recording(human(offset=0.),tmp_path/'zero.npz')
    for index in (0,1,2):
        np.testing.assert_array_equal(omitted.data[index],zero.data[index])
    assert zero.data[4]['heading'] == omitted.data[4]['heading'] == 'atan2(-dz, dx)'
    assert 'heading_offset_scope' not in zero.data[4]


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),True,False])
def test_invalid_heading_offset_is_rejected_before_writing_a_recording(tmp_path,bad):
    path = tmp_path/'invalid.npz'
    with pytest.raises(ValueError,match='heading offset'):
        compile_human_recording([human(offset=bad)],DURATION,path)
    assert not path.exists()


def test_compile_scene_keeps_authoring_project_and_opt_in_fields_immutable(tmp_path):
    stage = tmp_path/'scene.glb'
    stage.write_bytes(b'CPU fixture; no renderer is loaded')
    config = dict(habitat=dict(scene_path=str(stage),width=640,height=480,hfov=75.),
        campaign=dict(scene='fixture',difficulty='d0',protocol='heading-contract'),
        start_pose=[0.,1.5,0.,0.,0.],seed=0,trajectory_seed=0,
        motion=dict(speed=.5,yaw_rate_deg=60.,pitch_rate_deg=60.),
        episode=dict(clock_mode='realtime_wall_v1',max_sim_time=DURATION,
            reconstruction_interval=.1,stream_observations=True,collision='none',
            realtime=dict(scheduling='overlap',rgb_hz=10.,cleanup_grace_s=17.)),
        humans=[],distractors=[])
    project = new_project([config])
    scene = project['scenes'][0]
    scene['difficulty_profiles']['d3']['humans'] = [human(offset=OFFSET)]
    before = copy.deepcopy(project)
    result = compile_scene(project,scene['id'],'d3',tmp_path/'compiled')
    assert project == before
    assert result['habitat'] == before['scenes'][0]['config']['habitat']
    assert result['humans'][0]['trajectory']['type'] == 'recorded_crowd'
    assert 'heading_offset_rad' not in result['humans'][0]['trajectory']
    native = RecordedHumanTrajectory(result['humans'][0]['trajectory'])
    assert native.pose_at(.43)[1] == pytest.approx(OFFSET)


def test_browser_live_and_resolved_records_apply_offset_once_and_leave_objects_unchanged(tmp_path):
    actor = human(offset=OFFSET)
    source = copy.deepcopy(actor)
    native,compiled = recording(actor,tmp_path/'aligned.npz')
    record = geometry_motion(profiles(actor),DURATION)['d3'][0]
    with np.load(compiled['path'],allow_pickle=False) as saved:
        np.testing.assert_array_equal(record['motion']['times'],saved['times'])
        np.testing.assert_array_equal(record['motion']['positions'],saved['positions'][:,0])
        np.testing.assert_array_equal(record['motion']['yaws'],saved['headings'][:,0])
    cases,expected = [],[]
    # Away from turn interpolation, live authored motion and native recording
    # must agree on all four travel directions without a backend record.
    for time in (.43,4.31,8.41,12.79):
        cases.append(dict(actor=actor,kind='human',time=time))
        expected.append(native.pose_at(time))
    # A matching backend record already contains the offset. Include exact
    # turns and their interpolation neighborhoods to catch a second addition.
    for time in (0.,3.62,3.63,3.64,7.63,12.79,DURATION):
        cases.append(dict(actor=actor,kind='human',time=time,record=record))
        expected.append(native.pose_at(time))
    imported = dict(name=actor['name'],trajectory=dict(compiled,index=0))
    imported_record = geometry_motion(profiles(imported),DURATION)['d3'][0]
    for time in (3.62,3.63,3.64,9.2):
        cases.append(dict(actor=imported,kind='human',time=time,record=imported_record))
        expected.append(native.pose_at(time))
    rigid = make_trajectory(actor['trajectory'])
    for time in (.43,4.31,8.41,12.79):
        cases.append(dict(actor=actor,kind='object',time=time))
        expected.append(rigid.pose_at(time))
    for actual,target in zip(browser(cases),expected):
        assert_pose(actual,target)
    assert actor == source
