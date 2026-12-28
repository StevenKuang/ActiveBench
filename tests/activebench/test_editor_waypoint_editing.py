"""Local route edits keep all other coordinates and motion settings intact."""
import base64
import copy
import json
from pathlib import Path
import shutil
import subprocess

import pytest


def edit(actor, time, positions):
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node is needed for browser route editing checks')
    source = Path(__file__).resolve().parents[2]/'src/campaign_editor/static/motion.js'
    module = 'data:text/javascript;base64,'+base64.b64encode(source.read_bytes()).decode()
    script = '''
      import fs from 'node:fs';
      const {moveActorWaypoint} = await import(process.argv[1]);
      const {actor,time,positions} = JSON.parse(fs.readFileSync(0,'utf8'));
      let pointIndex=null; const edits=[];
      try {
        for(const position of positions) {
          const result=moveActorWaypoint(actor,time,position,pointIndex);
          if(result.changed)pointIndex=result.pointIndex;
          edits.push(result);
        }
        process.stdout.write(JSON.stringify({actor,edits}));
      } catch(error) {process.stdout.write(JSON.stringify({actor,error:error.message}));}
    '''
    result = subprocess.run([node,'--input-type=module','-e',script,module],
        input=json.dumps(dict(actor=actor,time=time,positions=positions)),
        capture_output=True,text=True,check=True,timeout=30)
    return json.loads(result.stdout)


def actor(**settings):
    return dict(name='occluder',body_radius=.5,
        trajectory=dict(type='waypoint_patrol',mode='loop',speed=1.,phase=0.,
            face_motion=True,heading_offset_rad=1.5707963267948966,
            waypoints=[[0.,0.,0.],[2.,0.,0.],[2.,0.,2.],[0.,0.,2.]],**settings))


def assert_settings_preserved(before, after):
    assert {k:v for k,v in before['trajectory'].items() if k!='waypoints'} == {
        k:v for k,v in after['trajectory'].items() if k!='waypoints'}
    assert {k:v for k,v in before.items() if k!='trajectory'} == {
        k:v for k,v in after.items() if k!='trajectory'}


@pytest.mark.parametrize('time,index',[(0.,0),(2.,1),(4.,2),(6.,3),(8.,0)])
def test_dragging_at_existing_knots_changes_only_one_point(time,index):
    source=actor();before=copy.deepcopy(source)
    result=edit(source,time,[[3.,.2,4.],[4.,.3,5.]])
    assert 'error' not in result
    expected=copy.deepcopy(before['trajectory']['waypoints']);expected[index]=[4.,.3,5.]
    assert result['actor']['trajectory']['waypoints']==expected
    assert [r['pointIndex'] for r in result['edits']]==[index,index]
    assert not any(r['inserted'] for r in result['edits'])
    assert_settings_preserved(before,result['actor'])


@pytest.mark.parametrize('mode,time,index',[('loop',1.,1),('loop',7.,4),('pingpong',1.,1),('pingpong',11.,1)])
def test_dragging_segment_inserts_only_once_including_closing_and_return_edges(mode,time,index):
    source=actor();source['trajectory']['mode']=mode;before=copy.deepcopy(source)
    result=edit(source,time,[[3.,.2,4.],[6.,.3,7.],[-2.,.4,5.]])
    assert 'error' not in result
    expected=copy.deepcopy(before['trajectory']['waypoints']);expected.insert(index,[-2.,.4,5.])
    assert result['actor']['trajectory']['waypoints']==expected
    assert [r['pointIndex'] for r in result['edits']]==[index]*3
    assert [r['inserted'] for r in result['edits']]==[True,False,False]
    assert_settings_preserved(before,result['actor'])


def test_zero_movement_does_not_insert_or_dirty_a_segment():
    source=actor();result=edit(source,1.,[[1.,0.,0.]])
    assert result['actor']==source
    assert result['edits']==[dict(pointIndex=None,inserted=False,changed=False)]


def test_pingpong_end_reuses_final_point_and_coincident_start_uses_outgoing_knot():
    source=actor();source['trajectory']['mode']='pingpong'
    result=edit(source,6.,[[0.,.1,3.]])
    assert result['edits'][0]['pointIndex']==3
    assert not result['edits'][0]['inserted']
    source=actor();source['trajectory']['waypoints'].insert(0,[0.,0.,0.])
    result=edit(source,0.,[[1.,0.,1.]])
    assert result['edits'][0]['pointIndex']==1
    assert result['actor']['trajectory']['waypoints'][0]==[0.,0.,0.]


def test_nonzero_phase_and_crossing_route_use_active_segment_not_nearest_edge():
    source=actor();source['trajectory']['phase']=7.
    result=edit(source,0.,[[1.,0.,1.]])
    assert result['edits'][0]['pointIndex']==4
    assert result['actor']['trajectory']['phase']==7.
    source=actor();source['trajectory']['waypoints']=[[-2.,0.,-2.],[2.,0.,2.],[-2.,0.,2.],[2.,0.,-2.]]
    result=edit(source,4.+6.*2.**.5,[[.5,0.,.5]])
    assert result['edits'][0]['pointIndex']==3
    assert result['actor']['trajectory']['waypoints'][:3]==source['trajectory']['waypoints'][:3]
    assert result['actor']['trajectory']['waypoints'][-1]==source['trajectory']['waypoints'][-1]


@pytest.mark.parametrize('kind',['circle','recorded_crowd','random_walk'])
def test_immutable_or_analytic_paths_require_explicit_conversion(kind):
    source=dict(name='occluder',trajectory=dict(type=kind,center=[0.,0.,0.],path='original.npz'))
    result=edit(source,0.,[[1.,0.,1.]])
    assert 'Convert this trajectory' in result['error']
    assert result['actor']==source


@pytest.mark.parametrize('position',[[1.,2.],[1.,None,3.],[1.,True,3.]])
def test_invalid_target_does_not_partially_mutate_route(position):
    source=actor();result=edit(source,1.,[position])
    assert 'finite XYZ' in result['error']
    assert result['actor']==source
