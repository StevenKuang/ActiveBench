"""Bounded CPU subprocess and required-batch contracts; no native/GPU work."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest

from activebench import realtime_eval_writer as m


def assets(sequence=0, *, empty_imu=False):
    return {
        f'stream/frame_{sequence:05d}.png': dict(kind='rgb_png',array=np.arange(36,dtype=np.uint8).reshape(3,4,3)),
        f'stream/depth_{sequence:05d}.npy': dict(kind='depth_npy',array=np.arange(12,dtype=np.float32).reshape(3,4)),
        f'sensors/packets/imu_{sequence:05d}.npy': dict(kind='imu_npy',array=np.zeros((0 if empty_imu else 2,7),dtype=np.float64)),
    }


@pytest.fixture
def writers(tmp_path):
    owners=[]
    def make(kind=m.RequiredSensorWriter, **kwargs):
        writer=kind(tmp_path/f'writer{len(owners)}',setup_deadline_monotonic_s=time.monotonic()+10,**kwargs)
        owners.append(writer)
        return writer
    yield make
    for writer in owners:
        if not writer._closed:
            deadlines=writer._deadlines or (time.monotonic()+2,time.monotonic()+3,time.monotonic()+4)
            writer.finish_close(*deadlines)
        assert writer.receipt()['remaining_owned_pids']==[]
        assert writer.receipt()['remaining_buffer_paths']==[]


def wait(writer):
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        rows=writer.poll()
        if rows:return rows
        time.sleep(.005)
    pytest.fail('CPU writer did not complete')


def close(writer):
    now=time.monotonic()
    return writer.finish_close(now+2,now+3,now+4)


@pytest.mark.parametrize('empty_imu',[False,True])
def test_actual_required_batch_is_immutable_authenticated_and_durable(writers,empty_imu):
    writer=writers();batch=assets(empty_imu=empty_imu)
    original={path:entry['array'].copy() for path,entry in batch.items()}
    admission=writer.submit(0,.1,batch)
    for entry in batch.values():entry['array'].fill(9)
    rows=wait(writer)
    assert len(rows)==1
    row=rows[0]
    assert row['sequence']==0 and row['exposure_s']==.1
    assert row['descriptor_sha256']==admission['descriptor_sha256']==row['completion']['h']
    assert row['evaluator_only'] is False and row['online_observation_credit'] is False
    assert row['completion']['ok'] and len(row['completion']['f'])==3
    assert row['completion']['e']<=row['owner_received_monotonic_s']
    for entry,completed in zip(row['assets'],row['completion']['f']):
        path=writer.root/entry['p']
        assert path.stat().st_size==completed['bytes']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==completed['sha256']
        if entry['k']!='rgb_png':assert np.array_equal(np.load(path,allow_pickle=False),original[entry['p']])
    # PNG bytes must represent the original RGB, not the mutated caller buffer.
    expected=writer.root/'expected.png'
    m.save_rgb_png(expected,original['stream/frame_00000.png'])
    assert expected.read_bytes()==(writer.root/'stream/frame_00000.png').read_bytes()
    receipt=close(writer)
    assert receipt['schema']=='activebench_required_sensor_writer_v1'
    assert receipt['process_integrity_pass'] is True
    assert receipt['accepted_jobs']==receipt['completed_jobs']==1
    assert receipt['role']=='required_sensor' and receipt['completion_frame_cap']==1024


def test_required_and_evaluator_namespaces_and_defaults_stay_independent(writers):
    sensor=writers();evaluator=m.EvalWriter(sensor.root,setup_deadline_monotonic_s=time.monotonic()+10)
    try:
        assert sensor.buffers.name.startswith('activebench-sensor-')
        assert evaluator.buffers.name.startswith('activebench-eval-')
        assert sensor._setup['sensor_writer_owner']==sensor.owner
        assert evaluator._setup['evaluator_writer_owner']==evaluator.owner
        assert (sensor.root/'sensor-writer-setup.json').is_file()
        assert (sensor.root/'evaluator-writer-setup.json').is_file()
        evaluator.submit(0,.1,{'stream/mask_00000.png':dict(kind='mask_png',array=np.zeros((3,4),bool))})
        assert wait(evaluator)[0]['evaluator_only'] is True
        receipt=close(evaluator)
        assert receipt['schema']=='activebench_eval_writer_v1' and receipt['completion_frame_cap']==512
        assert receipt['role']=='evaluator' and receipt['evaluator_only'] is True
        assert receipt['io_workers']==1 and receipt['process_integrity_pass']
        assert 'file_authentication' not in receipt
    finally:
        if not evaluator._closed:close(evaluator)


@pytest.mark.parametrize('kind,dtype,shape',[
    ('rgb_png','float32',[2,2,3]),('rgb_png','uint8',[2,2,4]),
    ('depth_npy','object',[2,2]),('depth_npy','float32',[2,2,1]),
    ('imu_npy','float64',[2,6]),('imu_npy','float64',[-1,7]),
    ('mask_png','bool',[2,2]),
])
def test_strict_required_modality_schema(kind,dtype,shape):
    with pytest.raises(ValueError):m._sensor_spec(kind,np.dtype(dtype),shape)


@pytest.mark.parametrize('mutation',['path','missing_rgb','nan_imu','extra_field','dimension'])
def test_required_submission_fails_closed(writers,mutation):
    writer=writers();batch=assets()
    if mutation=='path':batch['stream/frame_00001.png']=batch.pop('stream/frame_00000.png')
    elif mutation=='missing_rgb':batch.pop('stream/frame_00000.png')
    elif mutation=='nan_imu':batch['sensors/packets/imu_00000.npy']['array'][0,0]=np.nan
    elif mutation=='extra_field':batch['stream/frame_00000.png']['privileged']='mask'
    else:batch['stream/depth_00000.npy']['array']=np.zeros((2,2))
    with pytest.raises(RuntimeError):writer.submit(0,.1,batch)
    assert writer.receipt()['accepted_jobs']==0
    assert not close(writer)['process_integrity_pass']


def test_evaluator_refuses_required_rgb_and_imu(writers):
    writer=writers(m.EvalWriter)
    with pytest.raises(RuntimeError):writer.submit(0,.1,assets())
    assert writer.receipt()['accepted_jobs']==0


def test_required_overflow_is_failure_without_partial_admission(writers):
    writer=writers(max_bytes=16)
    with pytest.raises(RuntimeError,match='capacity'):writer.submit(0,.1,assets())
    assert writer.receipt()['accepted_jobs']==0 and writer.receipt()['pending_jobs']==0


def test_job_capacity_and_duplicate_sequence_are_fail_closed(writers):
    writer=writers(max_jobs=1)
    writer.submit(0,.1,assets())
    with pytest.raises(RuntimeError,match='capacity'):writer.submit(1,.2,assets(1))
    assert writer.receipt()['accepted_jobs']==1
    second=writers();second.submit(0,.1,assets())
    with pytest.raises(RuntimeError,match='sequence'):second.submit(0,.2,assets())


def test_child_death_is_observed_and_cannot_qualify_cleanup(writers):
    writer=writers();writer._proc.kill();writer._proc.wait(timeout=2)
    with pytest.raises(RuntimeError,match='died'):writer.poll()
    assert close(writer)['process_integrity_pass'] is False


def test_wrong_completion_identity_never_returns_batch(writers,monkeypatch):
    writer=writers();writer.submit(0,.1,assets())
    reply=dict(v=1,q=0,h='0'*64,n=3,ok=True,b=time.monotonic(),e=time.monotonic(),s=[],f=[])
    monkeypatch.setattr(writer,'_read_frames',lambda:[reply])
    with pytest.raises(RuntimeError,match='identity'):writer.poll()
    assert writer.receipt()['completed_jobs']==0 and writer.receipt()['completion_records']==[]
    monkeypatch.undo()


def test_child_checks_shared_copy_hash_before_writing(writers,monkeypatch):
    def delayed_hash(root,buffers,owner,jobs,bytes_):
        program=('import sys,time;from activebench import realtime_eval_writer as m;'
                 'old=m._buffer_sha;m._buffer_sha=lambda *a:(time.sleep(.15),old(*a))[1];'
                 'root,buffers,owner,jobs,bytes_=sys.argv[2:];'
                 'm._serve(root,buffers,owner,int(jobs),int(bytes_),True)')
        return [sys.executable,'-c',program,'--child',str(root),str(buffers),owner,str(jobs),str(bytes_)]
    monkeypatch.setattr(m,'_command',delayed_hash)
    writer=writers();writer.submit(0,.1,assets())
    buffer=Path(writer._jobs[0]['buffer_path'])
    with buffer.open('r+b') as stream:stream.write(b'\xff')
    with pytest.raises(RuntimeError,match='raw payload hash'):wait(writer)
    assert not (writer.root/'stream/frame_00000.png').exists()
    assert writer.receipt()['completed_jobs']==0


def test_late_asset_error_cannot_earn_partial_batch_credit(writers):
    writer=writers()
    target=writer.root/'stream/depth_00000.npy';target.parent.mkdir()
    target.write_bytes(b'existing evidence')
    writer.submit(0,.1,assets())
    with pytest.raises(RuntimeError,match='existing output'):wait(writer)
    assert target.read_bytes()==b'existing evidence'
    assert writer.receipt()['completed_jobs']==0 and writer.receipt()['failed_jobs']==1
    assert all(not row['online_observation_credit'] for row in writer.receipt()['completion_records'])
    assert close(writer)['process_integrity_pass'] is False


def test_no_parent_asset_disk_io_and_no_completion_before_child_finishes(writers,monkeypatch):
    original=m._command
    def delayed(root,buffers,owner,jobs,bytes_):
        program=('import sys,time;from activebench import realtime_eval_writer as m;'
                 'old=m._write_sensor_asset;'
                 'def_write=lambda *a:(time.sleep(.15),old(*a));'
                 'm._write_sensor_asset=def_write;'
                 'root,buffers,owner,jobs,bytes_=sys.argv[2:];'
                 'm._serve(root,buffers,owner,int(jobs),int(bytes_),True)')
        return [sys.executable,'-c',program,'--child',str(root),str(buffers),owner,str(jobs),str(bytes_)]
    monkeypatch.setattr(m,'_command',delayed)
    writer=writers()
    def forbidden(*args,**kwargs):raise AssertionError('parent performed asset disk I/O')
    monkeypatch.setattr(m,'save_rgb_png',forbidden)
    monkeypatch.setattr(m,'_destination',forbidden)
    writer.submit(0,.1,assets())
    assert writer.poll()==[]
    writer.submit(1,.2,assets(1,empty_imu=True))
    assert writer.receipt()['accepted_jobs']==2
    assert [row['sequence'] for row in wait(writer)]==[0]
    assert [row['sequence'] for row in wait(writer)]==[1]
    assert close(writer)['process_integrity_pass']


def test_close_deadlines_are_absolute_and_cannot_renew(writers):
    writer=writers();now=time.monotonic()
    writer.begin_close(now+2,now+3,now+4)
    with pytest.raises(ValueError,match='cannot restart'):writer.begin_close(now+3,now+4,now+5)
    assert writer.finish_close(now+2,now+3,now+4)['process_integrity_pass']
