"""Opt-in diagnostic receipts from fresh isolated CPU persistence owners."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest

from activebench import realtime_eval_writer as m


def batch(sensor, sequence):
    grid=np.arange(12).reshape(3,4)
    if sensor:
        return {
            f'stream/frame_{sequence:05d}.png':dict(kind='rgb_png',array=np.repeat(grid[...,None],3,axis=-1).astype(np.uint8)),
            f'stream/depth_{sequence:05d}.npy':dict(kind='depth_npy',array=np.asfortranarray(grid.astype(np.float32))),
            f'sensors/packets/imu_{sequence:05d}.npy':dict(kind='imu_npy',array=np.zeros((0,7),np.float64)),
        }
    return {
        f'stream/depth_{sequence:05d}.npy':dict(kind='npy',array=np.asfortranarray(grid.astype(np.float32))),
        f'stream/mask_{sequence:05d}.png':dict(kind='mask_png',array=grid%2==0),
        f'stream/masks_{sequence:05d}.npz':dict(kind='mask_bundle_npz',array=(grid%2==0)[None],modalities=['distractor']),
    }


@pytest.fixture
def make(tmp_path):
    owners=[]
    def create(sensor=False,**kwargs):
        cls=m.RequiredSensorWriter if sensor else m.EvalWriter
        owner=cls(tmp_path/f'writer-{len(owners)}',setup_deadline_monotonic_s=time.monotonic()+10,**kwargs)
        owners.append(owner)
        return owner
    yield create
    for owner in owners:
        if not owner._closed:
            now=time.monotonic();owner.finish_close(now+3,now+4,now+5)
        assert not owner.receipt()['remaining_owned_pids']
        assert not owner.receipt()['remaining_buffer_paths']


def close(owner):
    now=time.monotonic()
    return owner.finish_close(now+5,now+6,now+7)


@pytest.mark.parametrize('sensor',[False,True])
@pytest.mark.parametrize('workers',[1,3])
def test_actual_timed_untimed_bytes_wire_and_after_drain_export(make,sensor,workers):
    owners=[make(sensor=sensor,io_workers=workers,storage_timing_max_events=limit) for limit in (0,10000)]
    receipts=[]
    for owner in owners:
        for sequence in range(3):owner.submit(sequence,sequence/10,batch(sensor,sequence))
        assert not list(owner.root.glob('*-storage-timing.json'))
        receipts.append(close(owner))
    plain,timed=receipts
    assert plain['process_integrity_pass'] and timed['process_integrity_pass']
    assert 'storage_timing' not in plain
    assert '--storage-timing-max-events' not in plain['command']
    assert not any('storage_timing' in name for name in plain['setup']['module_paths'])
    assert set(plain['setup'])==set(timed['setup'])-{'storage_timing_helper_sha256','storage_timing_max_events','storage_timing_schema'}
    diagnostic=timed['storage_timing']
    assert diagnostic['complete'] and not diagnostic['error'] and diagnostic['dropped_events']==0
    assert diagnostic['export_started_monotonic']<=diagnostic['export_finished_monotonic']
    assert hashlib.sha256(Path(diagnostic['path']).read_bytes()).hexdigest()==diagnostic['sha256']
    data=json.loads(Path(diagnostic['path']).read_text())
    assert data['events']
    stages={event['stage'] for event in data['events']}
    assert ('validate_imu' in stages)==sensor
    assert ('eval_npy_save' in stages)==(not sensor)
    assert 'encode_eval_npy' not in stages
    assert data['export_started_monotonic']==diagnostic['export_started_monotonic']
    assert diagnostic['export_duration_s']==diagnostic['export_finished_monotonic']-diagnostic['export_started_monotonic']
    for event in data['events']:
        q=event['sequence'];index=event['asset_index'];record=timed['completion_records'][q]
        asset=record['assets'][index]
        assert event['path']==asset['p'] and event['kind']==asset['k']
        assert event['role']==('required_sensor' if sensor else 'evaluator')
        assert event['descriptor_sha256']==record['descriptor_sha256']
        assert event['begin_monotonic']<=event['end_monotonic']<=diagnostic['export_started_monotonic']
        assert event['status'] in ('ok','skipped')
    for sequence in range(3):
        for path in batch(sensor,sequence):assert (owners[0].root/path).read_bytes()==(owners[1].root/path).read_bytes()
        a,b=(receipt['completion_records'][sequence]['completion'] for receipt in receipts)
        assert set(a)==set(b)
        assert 'events' not in b
        assert len(m._json(b))+1<=(1024 if sensor else 512)
    assert owners[1]._reply==b''  # No terminal or per-stage stdout frames.
    # Receipt is cached after exit; deleting sidecars cannot cause repeated reads.
    Path(diagnostic['path']).unlink()
    assert owners[1].receipt()['storage_timing']==diagnostic


@pytest.mark.parametrize('sensor',[False,True])
@pytest.mark.parametrize('value',[True,False,-1,200001,1.0,'1',None])
def test_invalid_bounds_rejected_before_launch(make,sensor,value):
    with pytest.raises(ValueError,match='storage timing'):make(sensor=sensor,storage_timing_max_events=value)


@pytest.mark.parametrize('sensor',[False,True])
def test_event_drop_is_explicit_but_does_not_change_successful_persistence(make,sensor):
    owner=make(sensor=sensor,io_workers=3,storage_timing_max_events=1)
    for q in range(3):owner.submit(q,q/10,batch(sensor,q))
    receipt=close(owner)
    assert receipt['process_integrity_pass']
    diagnostic=receipt['storage_timing']
    assert diagnostic['event_count']==1 and diagnostic['dropped_events']>0 and not diagnostic['complete']
    assert diagnostic['error']=='storage timing event limit exceeded'


@pytest.mark.parametrize('sensor',[False,True])
def test_exclusive_sidecar_failure_is_reported_without_masking_persistence(make,sensor):
    owner=make(sensor=sensor,storage_timing_max_events=1000)
    path=owner.root/(owner._role_prefix+'-writer-storage-timing.json')
    path.write_text('preserved prior artifact')
    owner.submit(0,0.,batch(sensor,0))
    receipt=close(owner)
    assert receipt['process_integrity_pass']
    assert not receipt['storage_timing']['complete'] and receipt['storage_timing']['error']
    assert path.read_text()=='preserved prior artifact'
    assert 'storage timing export failed' in (owner.root/(owner._role_prefix+'-writer-stderr.log')).read_text()


@pytest.mark.parametrize('sensor',[False,True])
@pytest.mark.parametrize('workers',[1,3])
def test_failed_raw_authentication_keeps_original_failure_and_error_event(make,monkeypatch,sensor,workers):
    def command(root,buffers,owner,jobs,bytes_):
        code="""import sys
from activebench import realtime_eval_writer as m
m._buffer_sha=lambda *args:'0'*64
root,buffers,owner,jobs,bytes_=sys.argv[2:7]
workers=int(sys.argv[sys.argv.index('--io-workers')+1]) if '--io-workers' in sys.argv else 1
limit=int(sys.argv[sys.argv.index('--storage-timing-max-events')+1])
m._serve(root,buffers,owner,int(jobs),int(bytes_),sys.argv[1]=='--sensor-child',workers,limit)
"""
        return [sys.executable,'-c',code,'--child',str(root),str(buffers),owner,str(jobs),str(bytes_)]
    monkeypatch.setattr(m,'_command',command)
    owner=make(sensor=sensor,io_workers=workers,storage_timing_max_events=1000)
    owner.submit(0,0.,batch(sensor,0))
    receipt=close(owner)
    assert not receipt['process_integrity_pass'] and receipt['error']
    assert receipt['returncode']!=0
    assert receipt['storage_timing']['complete']  # Complete diagnostic of a failed persistence job.
    data=json.loads(Path(receipt['storage_timing']['path']).read_text())
    errors=[event for event in data['events'] if event['status']=='error']
    assert len(errors)==1 and errors[0]['stage']=='raw_authentication'
    assert errors[0]['exception_type']=='ValueError' and 'raw payload hash differs' in errors[0]['exception']
    assert 'raw payload hash differs' in receipt['error']['message']


def test_abrupt_owner_death_reports_missing_diagnostic(make):
    owner=make(storage_timing_max_events=1000)
    owner._proc.kill();owner._proc.wait(timeout=3)
    receipt=close(owner)
    assert not receipt['process_integrity_pass']
    assert not receipt['storage_timing']['complete']
    assert 'FileNotFoundError' in receipt['storage_timing']['error']
