"""Travel arrows follow position changes independently of native avatar yaw."""
import base64
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


def browser(cases):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for browser motion contracts')
    source = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/motion.js'
    url = 'data:text/javascript;base64,' + base64.b64encode(source.read_bytes()).decode()
    script = '''
      import fs from 'node:fs';
      const {actorPose,actorTravelDirection} = await import(process.argv[1]);
      const cases=JSON.parse(fs.readFileSync(0,'utf8'));
      process.stdout.write(JSON.stringify(cases.map(c=>{
        try {
          const direction=actorTravelDirection(c.actor,c.kind||'human',c.time,c.record);
          const pose=t=>actorPose(c.actor,c.kind||'human',t,c.record)[0];
          const t0=c.before??c.time,t1=c.after??c.time+1e-6;
          return {direction,positions:c.noPose?null:[pose(t0),pose(t1)]};
        } catch(error) {return {error:error.message};}
      })));
    '''
    result = subprocess.run([node, '--input-type=module', '-e', script, url],
        input=json.dumps(cases), text=True, capture_output=True, check=True, timeout=30)
    return json.loads(result.stdout)


def assert_difference(result):
    assert 'error' not in result, result
    before, after = np.asarray(result['positions'])
    delta = after - before
    delta[1] = 0
    norm = np.linalg.norm(delta)
    if norm == 0:
        assert result['direction'] is None
    else:
        np.testing.assert_allclose(result['direction'], delta/norm, atol=1e-6)


def patrol(**updates):
    return dict(name='walker', trajectory=dict(type='waypoint_patrol', speed=1.,
        mode='loop', waypoints=[[0,0,0],[1,0,0],[1,0,1],[0,0,1]], **updates))


def test_axes_offsets_and_loop_knots_follow_measured_positions():
    cases = [dict(actor=patrol(heading_offset_rad=offset, face_motion=False),time=t)
             for offset in (0., np.pi/2) for t in (0.,1.,2.,3.,4.,3.5)]
    results = browser(cases)
    for result in results:
        assert_difference(result)
    assert results[:6] == results[6:]
    assert {tuple(r['direction']) for r in results} == {(1,0,0),(0,0,1),(-1,0,0),(0,0,-1)}


def test_pingpong_outgoing_reversal_and_zero_speed():
    actor = patrol()
    actor['trajectory']['mode'] = 'pingpong'
    results = browser([dict(actor=actor,time=t) for t in (0.,2.5,3.,3.5,6.)])
    for result in results:
        assert_difference(result)
    actor['trajectory']['speed'] = 0
    assert_difference(browser([dict(actor=actor,time=1.)])[0])


@pytest.mark.parametrize('speed', [-.8,0.,.8])
def test_circle_direction_matches_position_difference(speed):
    actor = dict(trajectory=dict(type='circle',center=[1,2,3],radius=2.,angular_speed=speed,phase=.4))
    for result in browser([dict(actor=actor,time=t) for t in (0.,1.,3.)]):
        assert_difference(result)


def recorded():
    actor = dict(name='walker',trajectory=dict(type='recorded',path='fixture.npz'))
    record = dict(name='walker',source_trajectory=actor['trajectory'].copy(),motion=dict(
        type='recorded',times=[0,1,2,3],positions=[[0,0,0],[1,0,0],[1,0,0],[1,0,1]],
        yaws=[99,99,99,99],horizon_s=3))
    return actor, record


def test_recorded_outgoing_pause_end_and_yaw_independence():
    actor, record = recorded()
    cases = [dict(actor=actor,record=record,time=t) for t in (0.,.5,1.,1.5,2.)]
    cases.append(dict(actor=actor,record=record,time=3.,before=3.-1e-6,after=3.))
    for result in browser(cases):
        assert_difference(result)


def test_recorded_stale_name_source_horizon_and_invalid_time_reject():
    actor, record = recorded()
    cases = [dict(actor=actor,record=record,time=t) for t in (-1.,3.01)]
    cases += [dict(actor=actor,record=dict(record, name='other'),time=0.),
              dict(actor=actor,record=dict(record, source_trajectory={'type':'other'}),time=0.)]
    assert all('error' in result for result in browser(cases))


def test_resolved_random_walk_and_vertical_only_motion():
    actor = dict(name='walker',trajectory=dict(type='random_walk',seed=7))
    resolved = patrol()['trajectory']
    record = dict(name='walker',source_trajectory=actor['trajectory'],motion=resolved)
    assert_difference(browser([dict(actor=actor,record=record,time=.2)])[0])
    actor, record = recorded()
    record['motion']['positions'] = [[0,0,0],[0,1,0],[0,2,0],[0,3,0]]
    assert_difference(browser([dict(actor=actor,record=record,time=.2)])[0])


def test_immutable_large_track_validates_once_and_uses_logarithmic_sampling():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for browser motion contracts')
    source = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/motion.js'
    url = 'data:text/javascript;base64,' + base64.b64encode(source.read_bytes()).decode()
    script = '''
      const {actorTravelDirection}=await import(process.argv[1]);
      let reads=0;
      const counted=values=>new Proxy(values,{get(target,key,receiver){
        if(typeof key==='string' && /^\\d+$/.test(key)) reads++;
        return Reflect.get(target,key,receiver);
      }});
      const n=16384;
      const times=counted(Array.from({length:n},(_,i)=>i));
      const positions=counted(Array.from({length:n},(_,i)=>[i,0,0]));
      const actor={name:'walker',trajectory:{type:'recorded',path:'fixture'}};
      const motion={type:'recorded',times,positions};
      const record={name:'walker',source_trajectory:actor.trajectory,motion};
      actorTravelDirection(actor,'human',n-2,record);
      const validationReads=reads;
      reads=0;
      for(let i=0;i<100;i++) {
        const d=actorTravelDirection(actor,'human',(i*137)%(n-1),record);
        if(JSON.stringify(d)!=='[1,0,0]') throw Error('Wrong travel direction');
      }
      const samplingReads=reads;
      // A new array reference is a new snapshot and must be validated fully.
      motion.positions=Array.from({length:n},(_,i)=>[0,0,i]);
      motion.positions[n-1]=[0,0,NaN];
      let replacementRejected=false;
      try {actorTravelDirection(actor,'human',0,record);} catch {replacementRejected=true;}
      // Replacing times also invalidates the cached snapshot.
      motion.positions=positions;
      motion.times=Array.from({length:n},(_,i)=>i);
      motion.times[n-1]=0;
      let timesRejected=false;
      try {actorTravelDirection(actor,'human',0,record);} catch {timesRejected=true;}
      // Local guards catch accidental mutation of a selected cached segment.
      motion.times=times;
      actorTravelDirection(actor,'human',0,record);
      positions[1][0]=NaN;
      let segmentRejected=false;
      try {actorTravelDirection(actor,'human',0,record);} catch {segmentRejected=true;}
      process.stdout.write(JSON.stringify({validationReads,samplingReads,replacementRejected,timesRejected,segmentRejected}));
    '''
    result = subprocess.run([node, '--input-type=module', '-e', script, url],
        text=True, capture_output=True, check=True, timeout=30)
    measurements = json.loads(result.stdout)
    assert measurements['validationReads'] >= 16384 * 2
    # 100 queries into a 16k track require only bounded logarithmic/local reads.
    assert measurements['samplingReads'] < 4000
    assert measurements['replacementRejected']
    assert measurements['timesRejected']
    assert measurements['segmentRejected']
