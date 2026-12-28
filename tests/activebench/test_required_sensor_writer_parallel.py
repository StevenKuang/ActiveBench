"""Actual isolated CPU writer concurrency; no native/GPU imports or Data I/O."""
import hashlib
import json
import sys
import time
import numpy as np
import pytest
from activebench import realtime_eval_writer as m


def assets(q):
    return {f'stream/frame_{q:05d}.png':dict(kind='rgb_png',array=np.arange(36,dtype=np.uint8).reshape(3,4,3)),
            f'stream/depth_{q:05d}.npy':dict(kind='depth_npy',array=np.ones((3,4),np.float32)),
            f'sensors/packets/imu_{q:05d}.npy':dict(kind='imu_npy',array=np.zeros((2,7),np.float64))}


@pytest.fixture
def make(tmp_path):
    writers=[]
    def factory(**kwargs):
        w=m.RequiredSensorWriter(tmp_path/f'writer{len(writers)}',setup_deadline_monotonic_s=time.monotonic()+10,**kwargs)
        writers.append(w);return w
    yield factory
    for w in writers:
        if not w._closed:
            now=time.monotonic();w.finish_close(*(w._deadlines or (now+3,now+4,now+5)))
        assert not w.receipt()['remaining_owned_pids'] and not w.receipt()['remaining_buffer_paths']


def injected(monkeypatch,delay=.21,first_extra=.3,fail=False):
    def command(root,buffers,owner,jobs,bytes_):
        code='''import sys,time
from activebench import realtime_eval_writer as m
old=m._write_sensor_asset
def write(path,kind,array):
    time.sleep(DELAY)
    if 'frame_00000' in str(path):time.sleep(EXTRA)
    if FAIL and 'depth_00001' in str(path):raise OSError('injected durable write failure')
    return old(path,kind,array)
m._write_sensor_asset=write
root,buffers,owner,jobs,bytes_=sys.argv[2:7]
workers=int(sys.argv[-1]) if '--io-workers' in sys.argv else 1
m._serve(root,buffers,owner,int(jobs),int(bytes_),True,workers)
'''.replace('DELAY',repr(delay)).replace('EXTRA',repr(first_extra)).replace('FAIL',repr(fail))
        return [sys.executable,'-c',code,'--child',str(root),str(buffers),owner,str(jobs),str(bytes_)]
    monkeypatch.setattr(m,'_command',command)


def drain(w,count):
    rows=[];deadline=time.monotonic()+6
    while len(rows)<count and time.monotonic()<deadline:
        rows.extend(w.poll());time.sleep(.005)
    assert len(rows)==count
    return rows


def test_actual_overlapping_assets_outoforder_work_FIFO_receipts_and_pixels(make,monkeypatch):
    injected(monkeypatch);w=make(io_workers=4)
    batches=[assets(q) for q in range(4)]
    for q,batch in enumerate(batches):w.submit(q,q/10,batch)
    for batch in batches:
        for asset in batch.values():asset['array'].fill(9)
    rows=drain(w,4)
    assert [r['sequence'] for r in rows]==[0,1,2,3]
    assert rows[1]['completion']['e']<rows[0]['completion']['e']
    assert max(r['completion']['b'] for r in rows)<min(r['completion']['e'] for r in rows)
    for row in rows:
        reply=row['completion'];assert reply['r']<=reply['b']<=reply['e']<=reply['u']<=row['owner_received_monotonic_s']
        assert len(m._json(reply))+1<=1024
        for asset,file in zip(row['assets'],reply['f']):
            path=w.root/asset['p'];assert hashlib.sha256(path.read_bytes()).hexdigest()==file['sha256']
        assert np.array_equal(np.load(w.root/f"stream/depth_{row['sequence']:05d}.npy"),np.ones((3,4),np.float32))
    expected=w.root/'expected.png';m.save_rgb_png(expected,np.arange(36,dtype=np.uint8).reshape(3,4,3))
    assert expected.read_bytes()==(w.root/'stream/frame_00000.png').read_bytes()
    now=time.monotonic();receipt=w.finish_close(now+2,now+3,now+4)
    assert receipt['process_integrity_pass'] and receipt['io_workers']==4 and receipt['setup']['io_workers']==4


@pytest.mark.parametrize('workers',[True,0,17,1.5])
def test_workers_strict_validation_before_child(make,workers):
    with pytest.raises(ValueError,match='IO workers'):make(io_workers=workers)


def test_workers_cannot_exceed_existing_jobs(make):
    with pytest.raises(ValueError,match='IO workers'):make(io_workers=4,max_jobs=2)


@pytest.mark.parametrize('limit',['jobs','bytes'])
def test_original_capacity_bound_includes_unreclaimed_jobs(make,monkeypatch,limit):
    injected(monkeypatch,delay=.21,first_extra=.2)
    size=sum(a['array'].nbytes for a in assets(0).values())
    w=make(io_workers=2,max_jobs=4 if limit=='bytes' else 2,max_bytes=size*2 if limit=='bytes' else 134217728)
    w.submit(0,0.,assets(0));w.submit(1,.1,assets(1))
    with pytest.raises(RuntimeError,match='capacity overflow'):w.submit(2,.2,assets(2))
    assert w.receipt()['accepted_jobs']==2
    assert w.receipt()['peak_jobs']==2 and w.receipt()['peak_shared_input_bytes']<=w.max_bytes


def test_parallel_durable_error_no_partial_success_credit(make,monkeypatch):
    injected(monkeypatch,delay=.01,first_extra=0,fail=True);w=make(io_workers=2)
    w.submit(0,0.,assets(0));w.submit(1,.1,assets(1))
    with pytest.raises(RuntimeError,match='injected|write failed'):
        drain(w,2)
    assert w.receipt()['error'] is not None


def test_STOP_drains_admitted_work_without_deadline_renewal(make,monkeypatch):
    injected(monkeypatch,delay=.05,first_extra=.02);w=make(io_workers=2)
    w.submit(0,0.,assets(0));w.submit(1,.1,assets(1))
    now=time.monotonic();deadlines=(now+2,now+3,now+4)
    w.begin_close(*deadlines);receipt=w.finish_close(*deadlines)
    assert receipt['process_integrity_pass'] and receipt['accepted_jobs']==receipt['completed_jobs']==2
    with pytest.raises(ValueError,match='cannot restart'):w.begin_close(now+3,now+4,now+5)


def test_blocked_parallel_work_forces_failure_and_all_threads_reaped(make,monkeypatch):
    injected(monkeypatch,delay=1.,first_extra=0);w=make(io_workers=2)
    w.submit(0,0.,assets(0));w.submit(1,.1,assets(1))
    now=time.monotonic();receipt=w.finish_close(now+.05,now+.2,now+.35)
    assert not receipt['process_integrity_pass'] and receipt['forced_signals']
    assert receipt['returncode']!=0 and receipt['remaining_owned_pids']==[]


def test_default_serial_wire_retains_original_reply_fields(make):
    w=make();w.submit(0,0.,assets(0));row=drain(w,1)[0]
    assert set(row['completion'])=={'v','q','h','n','ok','b','e','s','f'}
    assert '--io-workers' not in w._argv and 'io_workers' not in w._setup
    assert w.receipt()['io_workers']==1


def test_unexpected_parallel_child_death_fails_and_reaps(make):
    w=make(io_workers=2);w._proc.kill();w._proc.wait(timeout=2)
    with pytest.raises(RuntimeError,match='exited before input close'):w.poll() if w._error else w.submit(0,0.,assets(0))
    now=time.monotonic();receipt=w.finish_close(now+.1,now+.2,now+.3)
    assert not receipt['process_integrity_pass'] and receipt['remaining_owned_pids']==[]


def test_future_FIFO_send_time_rejected_before_credit(make,monkeypatch):
    w=make(io_workers=2);w.submit(0,0.,assets(0));original=w._read_frames
    def future_send():
        rows=original()
        for row in rows:row['u']=time.monotonic()+10.
        return rows
    monkeypatch.setattr(w,'_read_frames',future_send)
    with pytest.raises(RuntimeError,match='FIFO-send clocks differ'):drain(w,1)
    assert w.receipt()['completed_jobs']==0
    monkeypatch.setattr(w,'_read_frames',original)


@pytest.mark.parametrize('limit',['jobs','bytes'])
@pytest.mark.parametrize('job_budget',[2,32])
def test_child_rejects_valid_overbudget_descriptor_before_missing_buffer_open(make,monkeypatch,limit,job_budget):
    import copy,os
    injected(monkeypatch,delay=.21,first_extra=.3)
    size=sum(asset['array'].nbytes for asset in assets(0).values())
    count=job_budget if limit=='jobs' else 2
    w=make(io_workers=min(16,job_budget),max_jobs=job_budget if limit=='jobs' else 32,
           max_bytes=134217728 if limit=='jobs' else size*2)
    for q in range(count):w.submit(q,q/10,assets(q))
    # Deliberately bypass parent admission in this hostile-child fixture. The
    # next SHM buffer does not exist: capacity must fail before opening it.
    declarations=copy.deepcopy(w._jobs[0]['assets'])
    for asset in declarations:asset['p']=asset['p'].replace('00000',f'{count:05d}')
    descriptor=dict(v=1,owner=w.owner,q=count,t=count/10,buf='%020d.buf'%count,n=size,a=declarations)
    frame=m._json(dict(d=descriptor,h=hashlib.sha256(m._json(descriptor)).hexdigest()))+b'\n'
    assert os.write(w._proc.stdin.fileno(),frame)==len(frame)
    w._proc.wait(timeout=5)
    stderr=(w.root/'sensor-writer-stderr.log').read_text()
    assert 'parallel admitted input capacity overflow' in stderr
    assert 'No such file' not in stderr
    assert w._completed==0


def test_later_worker_error_cannot_bypass_blocked_first_before_original_grace(make,monkeypatch):
    injected(monkeypatch,delay=.01,first_extra=.8,fail=True)
    w=make(io_workers=2);w.submit(0,0.,assets(0));w.submit(1,.1,assets(1))
    time.sleep(.12)
    assert w.poll()==[] and w.receipt()['completed_jobs']==0
    assert 'injected durable write failure' in (w.root/'sensor-writer-stderr.log').read_text()
    now=time.monotonic();deadlines=(now+.05,now+.2,now+.35)
    receipt=w.finish_close(*deadlines)
    assert not receipt['process_integrity_pass'] and receipt['forced_signals']
    assert receipt['completed_jobs']==0 and receipt['completion_records']==[]
    assert receipt['cleanup_deadlines']==deadlines
    assert receipt['remaining_owned_pids']==receipt['remaining_buffer_paths']==[]


def test_explicit_32_jobs_sealed_descriptor_and_completion_bursts(make):
    import os
    import signal
    w=make(max_jobs=32,io_workers=16,storage_timing_max_events=200000)
    os.kill(w._proc.pid,signal.SIGSTOP)
    try:
        # Wait for actual stopped state, then fill every host slot without any
        # child progress. STOP must also fit without waiting for a consumer.
        from pathlib import Path
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            if Path(f'/proc/{w._proc.pid}/stat').read_text().rsplit(')',1)[1].split()[0]=='T':break
            time.sleep(.001)
        else:pytest.fail('child did not stop')
        for q in range(32):w.submit(q,q/10,assets(q))
        assert len(w._jobs)==32 and not w._pending
        assert w._descriptor_capacity>=33*w._pipe_buf
        assert w._completion_capacity>=32*1024
        now=time.monotonic();deadlines=(now+8,now+9,now+10)
        w.begin_close(*deadlines)
        assert w._stop_sent and w._stdin_closed and not w._pending
    finally:os.kill(w._proc.pid,signal.SIGCONT)
    # Let every completion accumulate without host polling: the verified pipe
    # must allow normal child exit, including the bounded timing export.
    w._proc.wait(timeout=7)
    rows=w.poll()
    assert len(rows)==32 and [r['sequence'] for r in rows]==list(range(32))
    receipt=w.finish_close(*deadlines)
    assert receipt['process_integrity_pass']
    assert receipt['peak_jobs']==receipt['accepted_jobs']==receipt['completed_jobs']==32
    assert receipt['max_shared_input_bytes']==128<<20 and receipt['io_workers']==16
    assert receipt['setup']['max_jobs']==32
    timing=json.loads((w.root/'sensor-writer-storage-timing.json').read_text())
    assert timing['max_events']==200000 and len(timing['events'])<=200000
    assert receipt['storage_timing']['complete']
    assert all(len(m._json(row['completion']))+1<=1024 for row in rows)


@pytest.mark.parametrize('limit',['jobs','bytes'])
def test_32_capacity_remains_fatal_and_never_reclaims_without_poll(make,monkeypatch,limit):
    injected(monkeypatch,delay=.01,first_extra=0)
    size=sum(a['array'].nbytes for a in assets(0).values())
    w=make(max_jobs=32,io_workers=16,max_bytes=size*31 if limit=='bytes' else 128<<20)
    count=31 if limit=='bytes' else 32
    for q in range(count):w.submit(q,q/10,assets(q))
    # Even completed-but-unreclaimed buffers remain in both budgets.
    time.sleep(.3)
    with pytest.raises(RuntimeError,match='capacity overflow'):w.submit(count,count/10,assets(count))
    assert w.receipt()['accepted_jobs']==count and w.receipt()['completed_jobs']==0
    with pytest.raises(RuntimeError,match='capacity overflow'):w.poll()


@pytest.mark.parametrize('jobs',[True,0,33,32.0])
def test_sensor_hard_limit_32_before_child(make,jobs):
    with pytest.raises(ValueError,match='writer jobs|IO workers'):make(max_jobs=jobs)


def test_role_limits_and_protocol_defaults_remain_explicit(tmp_path):
    from dataclasses import asdict
    from activebench.realtime_protocol import RealtimeConfig
    default=RealtimeConfig()
    # 2026-11-06 defaults: 32 required-sensor jobs, evaluator writer unchanged.
    assert default.sensor_writer_max_jobs==32 and default.evaluator_writer_max_jobs==16
    assert default.capture_persistence_policy=='causal_required_async_sensor_v1' and default.sensor_writer_io_workers==16
    assert default.sensor_writer_max_bytes==default.evaluator_writer_max_bytes==128<<20
    variant=RealtimeConfig(capture_persistence_policy='causal_required_async_sensor_v1',
        sensor_writer_max_jobs=32,sensor_writer_io_workers=16)
    assert RealtimeConfig.from_dict(asdict(variant))==variant
    for value in (True,0,33,32.0):
        with pytest.raises(ValueError,match='sensor_writer_max_jobs'):
            RealtimeConfig(sensor_writer_max_jobs=value)
    with pytest.raises(ValueError,match='evaluator_writer_max_jobs'):
        RealtimeConfig(evaluator_writer_max_jobs=17)
    with pytest.raises(ValueError,match='writer jobs'):
        m.EvalWriter(tmp_path/'eval',max_jobs=17,setup_deadline_monotonic_s=time.monotonic()+5)
    with pytest.raises(ValueError,match='IO workers'):
        m.RequiredSensorWriter(tmp_path/'sensor',max_jobs=32,io_workers=17,
            setup_deadline_monotonic_s=time.monotonic()+5)
    with pytest.raises(ValueError,match='writer bytes'):
        m.RequiredSensorWriter(tmp_path/'bytes',max_jobs=32,max_bytes=(128<<20)+1,
            setup_deadline_monotonic_s=time.monotonic()+5)
