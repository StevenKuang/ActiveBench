"""Bounded CPU evaluator persistence; no estimator, simulator or clock authority.

Only shared input buffers are counted by max_bytes. Caller arrays and the
child's per-worker PNG/compression scratch are additional, explicitly separate RAM.
"""
import argparse
from collections import deque
import copy
import fcntl
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import select
import signal
import stat
import subprocess
import sys
import time
import uuid
from io import BytesIO

import numpy as np
from activebench.common.image import save_rgb_png, _write_bytes_atomic_verified
from activebench.common import mask_bundle as _mask_bundle

REPLY_CAP=512
MAX_JOBS=16  # Historical default and evaluator hard cap.
MAX_SENSOR_JOBS=32  # Explicit required-sensor resource variant; IO workers stay <=16.
MAX_BYTES=128<<20
SCHEMA='activebench_eval_writer_v1'
# Linux UAPI /usr/include/linux/fcntl.h: BASE1024 +7/+8. Some isolated
# Python3.9 builds omit these names despite the same available kernel ABI.
F_SETPIPE_SZ=getattr(fcntl,'F_SETPIPE_SZ',1031)
F_GETPIPE_SZ=getattr(fcntl,'F_GETPIPE_SZ',1032)


def _json(value):return json.dumps(value,separators=(',',':'),allow_nan=False).encode()
def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _require(value,message):
    if not value:raise ValueError(message)


def _integer(value):return type(value) is int and 0<=value<=2**63-1


def _limits(jobs,bytes_,sensor=False):
    maximum=MAX_SENSOR_JOBS if sensor else MAX_JOBS
    _require(type(jobs) is int and 0<jobs<=maximum,'writer jobs must be an integer in1..%d'%maximum)
    _require(type(bytes_) is int and 0<bytes_<=MAX_BYTES,'writer bytes must be an integer in1..128MiB')


def _asset_path(path,sequence,kind,sensor=False):
    rel=Path(path)
    _require(not rel.is_absolute() and '..' not in rel.parts and str(rel)==path,'writer asset path must be canonical relative')
    allowed={'npy':{'stream/depth_%05d.npy'%sequence},'mask_png':{
        'stream/mask_%05d.png'%sequence,'stream/human_mask_%05d.png'%sequence,'stream/object_mask_%05d.png'%sequence},
        'mask_bundle_npz':{'stream/masks_%05d.npz'%sequence}}
    if sensor:
        allowed={'rgb_png':{'stream/frame_%05d.png'%sequence},
                 'depth_npy':{'stream/depth_%05d.npy'%sequence},
                 'imu_npy':{'sensors/packets/imu_%05d.npy'%sequence}}
    _require(kind in allowed and path in allowed[kind],'writer asset role/path differs from capture sequence')


def _destination(root,path):
    dest=root/path
    _require(dest.resolve().is_relative_to(root),'writer destination escaped episode root')
    _require(not dest.exists() and not dest.is_symlink(),'writer refuses existing output: '+path)
    return dest


def _birth(pid):
    try:return Path('/proc/%d/stat'%pid).read_text().rsplit(')',1)[1].split()[19]
    except OSError:return None


def _bundle_spec(dtype,shape,modalities):
    _require(dtype==np.dtype(bool) and len(shape)==3 and all(type(x) is int and x>0 for x in shape),
        'bundle requires a strict Boolean [modalities,height,width] array')
    _require(type(modalities) is list and 1<=len(modalities)<=3 and all(type(x) is str for x in modalities),
        'bundle modalities must be a canonical list')
    _require(modalities==[name for name in ('distractor','human','object') if name in modalities] and modalities[0]=='distractor',
        'bundle requires distractor and canonical unique modalities')
    _require(shape[0]==len(modalities) and max(shape[1:])<=_mask_bundle.MAX_MASK_BUNDLE_DIMENSION
        and math.prod(shape)<=_mask_bundle.MAX_MASK_BUNDLE_RAW_BYTES,'bundle shape/modalities/capture cap differs')


def _buffer_sha(mapping,offset,length):
    view=memoryview(mapping)[offset:offset+length]
    try:return hashlib.sha256(view).hexdigest()
    finally:view.release()


def _sensor_spec(kind,dtype,shape):
    _require(type(shape) is list and all(type(x) is int for x in shape),'invalid required sensor shape')
    if kind=='rgb_png':
        _require(dtype==np.dtype('uint8') and len(shape)==3 and shape[2]==3 and min(shape)>0,
                 'required RGB must be uint8 HxWx3')
    elif kind=='depth_npy':
        _require(dtype.kind in 'biuf' and len(shape)==2 and min(shape)>0,'required depth must be numeric HxW')
    elif kind=='imu_npy':
        _require(dtype.kind in 'iuf' and len(shape)==2 and shape[0]>=0 and shape[1]==7,
                 'required IMU must be numeric Nx7')
    else:raise ValueError('unknown required sensor modality')


def _sensor_batch(assets):
    kinds=[asset['k'] for asset in assets]
    _require(kinds.count('rgb_png')==1 and len(kinds)==len(set(kinds)) and len(kinds)<=3,
             'required batch needs one RGB and at most one depth/IMU')
    rgb=next(asset for asset in assets if asset['k']=='rgb_png')
    for asset in assets:
        if asset['k']=='depth_npy':_require(asset['s']==rgb['s'][:2],'required RGB/depth dimensions differ')


def _write_sensor_asset(path,kind,array):
    if kind=='rgb_png':save_rgb_png(path,array)
    else:
        if kind=='imu_npy':_require(np.isfinite(array).all(),'required IMU contains nonfinite values')
        stream=BytesIO();np.save(stream,array,allow_pickle=False)
        _write_bytes_atomic_verified(path,stream.getvalue())


def _timing_limit(value):
    _require(type(value) is int and 0<=value<=200000,
        'storage timing max events must be an integer in0..200000')


def _timed_asset(dest,mapping,asset,array,sequence,exposure,digest,index,sensor,timing):
    trace=timing.bind(role='required_sensor' if sensor else 'evaluator',sequence=sequence,
        asset_index=index,path=asset['p'],kind=asset['k'],descriptor_sha256=digest)
    kind=asset['k']
    if sensor or kind=='mask_bundle_npz':
        with trace.span('raw_authentication'):
            _require(_buffer_sha(mapping,asset['off'],asset['n'])==asset['raw_payload_sha256'],
                'required shared raw payload hash differs' if sensor else 'bundle shared raw payload hash differs')
    else:trace.skip('raw_authentication','no raw digest in evaluator descriptor')
    if kind in ('rgb_png','mask_png'):
        if kind=='mask_png':
            with trace.span('encode_mask_rgb'):
                array=np.repeat((array.astype(np.uint8)*255)[...,None],3,axis=-1)
        save_rgb_png(dest,array,timing=trace)
    elif kind=='mask_bundle_npz':
        with trace.span('encode_mask_bundle'):
            payload=_mask_bundle.encode_mask_bundle({name:array[i] for i,name in enumerate(asset['m'])},sequence,exposure)
        _write_bytes_atomic_verified(dest,payload,timing=trace)
    elif sensor:
        if kind=='imu_npy':
            with trace.span('validate_imu'):
                _require(np.isfinite(array).all(),'required IMU contains nonfinite values')
        with trace.span('encode_npy'):
            stream=BytesIO();np.save(stream,array,allow_pickle=False);payload=stream.getvalue()
        _write_bytes_atomic_verified(dest,payload,timing=trace)
    else:
        with trace.span('eval_npy_save'):
            dest.parent.mkdir(parents=True,exist_ok=True)
            np.save(dest,array,allow_pickle=False)
    if sensor:
        with trace.span('encoded_sha256_stat'):
            return dict(sha256=_sha(dest),bytes=dest.stat().st_size)


def _command(root,buffers,owner,jobs,bytes_):
    return [sys.executable,'-m','activebench.realtime_eval_writer','--child',str(root),str(buffers),owner,str(jobs),str(bytes_)]


def _closure(sensor=False):
    forbidden=sorted(name for name in sys.modules if name.split('.')[0] in ('torch','habitat','habitat_sim','cv2','estimator','droid_backends','gsplat'))
    modules={name:str(Path(m.__file__).resolve()) for name,m in list(sys.modules.items()) if getattr(m,'__file__',None)}
    result=dict(forbidden_imports=forbidden,module_paths=modules,python_executable=sys.executable,python_version=sys.version,
        runtime_owner_tag_absent='ACTIVEBENCH_RUNTIME_OWNER' not in os.environ,evaluator_writer_owner=os.environ.get('ACTIVEBENCH_EVAL_WRITER_OWNER'),
        helper_sha256=_sha(__file__),PNG_helper_sha256=_sha(sys.modules['activebench.common.image'].__file__),
        mask_bundle_codec_sha256=_sha(_mask_bundle.__file__),pid=os.getpid(),birth_identity=_birth(os.getpid()))
    if sensor:
        result.pop('evaluator_writer_owner')
        result['sensor_writer_owner']=os.environ.get('ACTIVEBENCH_SENSOR_WRITER_OWNER')
        result['role']='required_sensor'
    return result


def _write_asset(path,kind,array,modalities=None,sequence=None,exposure_s=None):
    if kind=='npy':
        path.parent.mkdir(parents=True,exist_ok=True)
        np.save(path,array,allow_pickle=False)
    elif kind=='mask_bundle_npz':
        payload=_mask_bundle.encode_mask_bundle({name:array[i] for i,name in enumerate(modalities)},sequence,exposure_s)
        _write_bytes_atomic_verified(path,payload)
    else:save_rgb_png(path,np.repeat((array.astype(np.uint8)*255)[...,None],3,axis=-1))


def _send(value,cap=REPLY_CAP):
    frame=_json(value)+b'\n'
    if len(frame)>cap and 'err' in value:
        value=dict(value,err=[str(value['err'][0]).encode('ascii','replace').decode()[:24],'details retained in stderr'])
        frame=_json(value)+b'\n'
    _require(len(frame)<=cap,'completion exceeds512-byte frame bound' if cap==REPLY_CAP else 'completion exceeds required sensor frame bound')
    # Blocking is safe ONLY because one completion per admitted job fits the
    # actual pipe, setup was drained, and no terminal stdout message is emitted.
    count=os.write(1,frame);_require(count==len(frame),'partial child completion frame')


def _parallel_job(root,buffers,descriptor,digest,received,sensor,storage_timing=None):
    # Independent per-sequence data/file operands; coordinator owns all protocol.
    sequence,exposure=descriptor['q'],descriptor['t']
    assets,size,name=descriptor['a'],descriptor['n'],descriptor['buf']
    started=time.monotonic();spans=[];file_records=[];error=None;fd=None;mapping=None;array=None
    try:
        path=buffers/name;fd=os.open(str(path),os.O_RDONLY|os.O_NOFOLLOW)
        info=os.fstat(fd);_require(stat.S_ISREG(info.st_mode) and info.st_size==size,'shared buffer size/type differs')
        mapping=mmap.mmap(fd,size,access=mmap.ACCESS_READ)
        for index,asset in enumerate(assets):
            dest=_destination(root,asset['p']);array=np.ndarray(asset['s'],dtype=np.dtype(asset['d']),buffer=mapping,
                offset=asset['off'],order=asset['o']);_require(not array.flags.writeable,'child buffer is mutable')
            a=time.monotonic()
            if storage_timing is not None:
                record=_timed_asset(dest,mapping,asset,array,sequence,exposure,digest,index,sensor,storage_timing)
                if sensor:file_records.append(record)
            elif sensor:
                _require(_buffer_sha(mapping,asset['off'],asset['n'])==asset['raw_payload_sha256'],'required shared raw payload hash differs')
                _write_sensor_asset(dest,asset['k'],array)
                file_records.append(dict(sha256=_sha(dest),bytes=dest.stat().st_size))
            elif asset['k']=='mask_bundle_npz':
                _require(_buffer_sha(mapping,asset['off'],asset['n'])==asset['raw_payload_sha256'],'bundle shared raw payload hash differs')
                _write_asset(dest,asset['k'],array,asset['m'],sequence,exposure)
            else:_write_asset(dest,asset['k'],array)
            b=time.monotonic();spans.append([a,b]);array=None
    except Exception as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr,flush=True)
        error=[type(exc).__name__,str(exc).encode('ascii','replace').decode()[:80]]
    finally:
        array=None
        if mapping is not None:mapping.close()
        if fd is not None:os.close(fd)
    reply=dict(v=1,q=sequence,h=digest,n=len(assets),ok=error is None,b=started,e=time.monotonic(),s=spans)
    if sensor:reply['f']=file_records
    if error is not None:reply['err']=error
    reply['r']=received
    return reply


def _parallel_sensor_job(root,buffers,descriptor,digest,received,storage_timing=None):
    return _parallel_job(root,buffers,descriptor,digest,received,True,storage_timing)


def _parallel_eval_job(root,buffers,descriptor,digest,received,storage_timing=None):
    return _parallel_job(root,buffers,descriptor,digest,received,False,storage_timing)


def _serve(root,buffers,owner,jobs,bytes_,sensor=False,io_workers=1,storage_timing_max_events=0):
    root,buffers=Path(root).resolve(),Path(buffers).resolve();_limits(jobs,bytes_,sensor)
    _timing_limit(storage_timing_max_events);storage_timing=None
    if storage_timing_max_events:
        from activebench.common import storage_timing as timing_helper
        storage_timing=timing_helper.BoundedStorageTiming(storage_timing_max_events)
    _require(type(io_workers) is int and 1<=io_workers<=16 and io_workers<=jobs,
        'writer IO workers must be integer1..16 and no more than max_jobs')
    prefix='activebench-sensor-' if sensor else 'activebench-eval-'
    reply_cap=1024 if sensor else REPLY_CAP
    _require(buffers.parent==Path('/dev/shm') and buffers.name==prefix+owner,'foreign writer buffer namespace')
    _require(stat.S_IMODE(buffers.stat().st_mode)==0o700,'buffer directory must be private0700')
    cap=os.fpathconf(0,'PC_PIPE_BUF');capacity=fcntl.fcntl(1,F_GETPIPE_SZ)
    _require(capacity>=jobs*reply_cap,'completion pipe lacks all-inflight capacity')
    if io_workers>1:
        from concurrent.futures import ThreadPoolExecutor
        pool=ThreadPoolExecutor(max_workers=io_workers,thread_name_prefix='required-sensor-io' if sensor else 'evaluator-io')
        pending=deque();active_bytes=0
        os.set_blocking(0,False)
    else:pool=None
    setup=_closure(sensor)
    setup.update(max_jobs=jobs,max_shared_input_bytes=bytes_,completion_frame_cap=reply_cap)
    if storage_timing is not None:
        setup.update(storage_timing_helper_sha256=_sha(timing_helper.__file__),
            storage_timing_max_events=storage_timing_max_events,storage_timing_schema='activebench.storage_timing.v1')
    if not sensor:setup.update(role='evaluator',evaluator_only=True,io_workers=io_workers)
    if pool is not None:setup.update(io_workers=io_workers,completion_order='FIFO_coordinator_actual_worker_clocks')
    _require(not setup['forbidden_imports'],'writer imported forbidden native/simulator module')
    setup_path=root/('sensor-writer-setup.json' if sensor else 'evaluator-writer-setup.json')
    with setup_path.open('x') as f:json.dump(setup,f,indent=2,sort_keys=True);f.write('\n')
    _send(dict(v=1,ready=owner,pid=os.getpid(),proof=_sha(setup_path)),reply_cap)
    expected_sequence=-1;expected_exposure=-1.;used_paths=set();read=b''
    def emit_ready(wait=False):
        nonlocal active_bytes
        while pending and (wait or pending[0][0].done()):
            future,size=pending.popleft()
            reply=future.result();reply['u']=time.monotonic()
            _send(reply,reply_cap);active_bytes-=size
            if not reply['ok']:raise RuntimeError('required sensor write failed' if sensor else 'evaluator write failed')
    try:
      while True:
        if pool is not None:
            emit_ready()
            if not select.select([0],[],[],.005)[0]:continue
        block=os.read(0,cap)
        if not block:
            _require(not read,'partial descriptor at EOF')
            if pool is not None:emit_ready(wait=True)
            return
        read+=block
        _require(len(read)<=cap*jobs,'descriptor input backlog exceeded admitted bound')
        while b'\n' in read:
            line,read=read.split(b'\n',1);_require(len(line)+1<=cap,'descriptor exceeds actual PIPE_BUF')
            packet=json.loads(line)
            if 'stop' in packet:
                _require(packet==dict(v=1,stop=owner) and not read,'invalid writer STOP/order')
                # STOP is dispatched only after host closes the descriptor fd.
                if pool is not None:
                    while not select.select([0],[],[],.005)[0]:emit_ready()
                _require(os.read(0,cap)==b'','writer input followed sealed STOP')
                if pool is not None:emit_ready(wait=True)
                return
            _require(set(packet)=={'d','h'},'unknown writer packet fields')
            descriptor=packet['d'];digest=hashlib.sha256(_json(descriptor)).hexdigest()
            _require(set(descriptor)=={'v','owner','q','t','buf','n','a'},'unknown writer descriptor fields')
            _require(packet['h']==digest,'descriptor digest differs')
            sequence=descriptor['q'];exposure=descriptor['t']
            _require(descriptor['v']==1 and descriptor['owner']==owner and _integer(sequence) and sequence>expected_sequence,
                'writer owner/sequence order differs')
            _require(type(exposure) in (int,float) and math.isfinite(exposure) and exposure>=expected_exposure,'writer source exposure differs')
            expected_sequence,expected_exposure=sequence,exposure
            assets=descriptor['a'];size=descriptor['n'];name=descriptor['buf']
            _require(0<len(assets)<=4 and type(size) is int and 0<size<=bytes_ and name=='%020d.buf'%sequence,'invalid buffer/asset declaration')
            cursor=0;names=[]
            for asset in assets:
                fields={'p','k','d','s','o','off','n'}|({'raw_payload_sha256'} if sensor else {'m','raw_payload_sha256'} if asset.get('k')=='mask_bundle_npz' else set())
                _require(set(asset)==fields,'unknown writer asset fields')
                _asset_path(asset['p'],sequence,asset['k'],sensor);_require(asset['p'] not in used_paths,'duplicate writer asset path')
                dtype=np.dtype(asset['d']);shape=asset['s'];length=asset['n']
                if sensor:
                    _sensor_spec(asset['k'],dtype,shape)
                    raw_hash=asset['raw_payload_sha256']
                    _require(type(raw_hash) is str and len(raw_hash)==64 and all(x in '0123456789abcdef' for x in raw_hash),'invalid required raw payload hash')
                elif asset['k']=='mask_bundle_npz':
                    _bundle_spec(dtype,shape,asset['m'])
                    raw_hash=asset['raw_payload_sha256']
                    _require(type(raw_hash) is str and len(raw_hash)==64 and all(x in '0123456789abcdef' for x in raw_hash),'invalid bundle raw payload hash')
                else:_require(dtype.kind in 'biufc' and len(shape)==2 and all(type(x) is int and x>0 for x in shape),'invalid numeric image dtype/shape')
                _require(asset['k']!='mask_png' or dtype==np.dtype(bool),'mask descriptor must be boolean')
                _require(asset['o'] in ('C','F') and asset['off']==cursor and length==math.prod(shape)*dtype.itemsize,'overlapping/out-of-bounds array slice')
                cursor+=length;_require(cursor<=size,'array exceeds allocated buffer');names.append(asset['p'])
            _require(cursor==size,'buffer byte population differs');used_paths.update(names)
            if sensor:_sensor_batch(assets)
            if pool is not None:
                _require(len(pending)<jobs and active_bytes+size<=bytes_,'parallel admitted input capacity overflow')
                received=time.monotonic()
                job=_parallel_sensor_job if sensor else _parallel_eval_job
                if storage_timing is None:future=pool.submit(job,root,buffers,descriptor,digest,received)
                else:future=pool.submit(job,root,buffers,descriptor,digest,received,storage_timing)
                pending.append((future,size))
                active_bytes+=size
                continue
            started=time.monotonic();spans=[];file_records=[];error=None;fd=None;mapping=None;array=None
            try:
                path=buffers/name;fd=os.open(str(path),os.O_RDONLY|os.O_NOFOLLOW)
                info=os.fstat(fd);_require(stat.S_ISREG(info.st_mode) and info.st_size==size,'shared buffer size/type differs')
                mapping=mmap.mmap(fd,size,access=mmap.ACCESS_READ)
                for index,asset in enumerate(assets):
                    dest=_destination(root,asset['p']);array=np.ndarray(asset['s'],dtype=np.dtype(asset['d']),buffer=mapping,
                        offset=asset['off'],order=asset['o']);_require(not array.flags.writeable,'child buffer is mutable')
                    a=time.monotonic()
                    if storage_timing is not None:
                        record=_timed_asset(dest,mapping,asset,array,sequence,exposure,digest,index,sensor,storage_timing)
                        if sensor:file_records.append(record)
                    elif sensor:
                        _require(_buffer_sha(mapping,asset['off'],asset['n'])==asset['raw_payload_sha256'],'required shared raw payload hash differs')
                        _write_sensor_asset(dest,asset['k'],array)
                        file_records.append(dict(sha256=_sha(dest),bytes=dest.stat().st_size))
                    elif asset['k']=='mask_bundle_npz':
                        _require(_buffer_sha(mapping,asset['off'],asset['n'])==asset['raw_payload_sha256'],'bundle shared raw payload hash differs')
                        _write_asset(dest,asset['k'],array,asset['m'],sequence,exposure)
                    else:_write_asset(dest,asset['k'],array)
                    b=time.monotonic();spans.append([a,b]);array=None
            except Exception as exc:
                print(type(exc).__name__+': '+str(exc),file=sys.stderr,flush=True)
                error=[type(exc).__name__,str(exc).encode('ascii','replace').decode()[:80]]
            finally:
                array=None
                if mapping is not None:mapping.close()
                if fd is not None:os.close(fd)
            reply=dict(v=1,q=sequence,h=digest,n=len(assets),ok=error is None,b=started,e=time.monotonic(),s=spans)
            if sensor:reply['f']=file_records
            if error is not None:reply['err']=error
            _send(reply,reply_cap)
            if error is not None:raise RuntimeError('required sensor write failed' if sensor else 'evaluator write failed')
    finally:
        if pool is not None:pool.shutdown(wait=True)
        if storage_timing is not None:
            try:
                export_receipt=storage_timing.export(root/(('sensor' if sensor else 'evaluator')+'-writer-storage-timing.json'),
                    role='required_sensor' if sensor else 'evaluator',owner=owner,pid=os.getpid(),
                    storage_timing_helper_sha256=_sha(timing_helper.__file__))
                receipt_path=root/(('sensor' if sensor else 'evaluator')+'-writer-storage-timing-export.json')
                with receipt_path.open('x') as handle:
                    json.dump(export_receipt,handle,sort_keys=True,allow_nan=False);handle.write('\n')
                    handle.flush();os.fsync(handle.fileno())
                directory=os.open(str(root),os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(directory)
                finally:os.close(directory)
            except Exception as exc:
                print('storage timing export failed: '+type(exc).__name__+': '+str(exc),file=sys.stderr,flush=True)



class EvalWriter:
    """Single-owner API; required RGB/IMU/depth never enter this evaluator job."""
    _sensor_role=False
    def __init__(self,root,max_jobs=MAX_JOBS,max_bytes=MAX_BYTES,setup_deadline_monotonic_s=None,io_workers=1,*,storage_timing_max_events=0):
        _timing_limit(storage_timing_max_events)
        self._storage_timing_max_events=storage_timing_max_events;self._storage_timing_receipt=None
        _limits(max_jobs,max_bytes,self._sensor_role)
        _require(type(io_workers) is int and 1<=io_workers<=16 and io_workers<=max_jobs,
            'writer IO workers must be integer1..16 and no more than max_jobs')
        self._io_workers=io_workers
        _require(sys.platform=='linux','evaluator writer requires the reviewed Linux tmpfs/pipe ABI')
        _require(type(setup_deadline_monotonic_s) in (int,float) and math.isfinite(setup_deadline_monotonic_s),
            'writer requires the existing absolute setup deadline')
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.max_jobs,self.max_bytes=max_jobs,max_bytes;self.owner=uuid.uuid4().hex
        self._role_prefix='sensor' if self._sensor_role else 'evaluator'
        self._reply_cap=1024 if self._sensor_role else REPLY_CAP
        self._owner_env='ACTIVEBENCH_SENSOR_WRITER_OWNER' if self._sensor_role else 'ACTIVEBENCH_EVAL_WRITER_OWNER'
        self.buffers=Path('/dev/shm')/(('activebench-sensor-' if self._sensor_role else 'activebench-eval-')+self.owner)
        self._jobs={};self._pending=deque();self._sent=deque();self._history=[];self._reply=b''
        self._used_paths=set();self._last_sequence=-1;self._last_exposure=-1.;self._bytes=0
        self._accepted=self._completed=self._failed=0;self._peak_jobs=self._peak_bytes=0
        self._error=None;self._forced=[];self._sealed=False;self._stdin_closed=False;self._closed=False
        self._stop_sent=False
        self._proc=None;self._stderr=None;self._setup=None;self._deadlines=None;self._birth=None
        self._started=time.monotonic();self._closing_started=None;self._finished=None
        try:
            _require(time.monotonic()<setup_deadline_monotonic_s,'writer setup deadline already expired')
            _require(not (self.root/(self._role_prefix+'-writer-setup.json')).exists(),'writer setup artifacts already exist')
            self.buffers.mkdir(mode=0o700)
            self._stderr=(self.root/(self._role_prefix+'-writer-stderr.log')).open('xb')
            env=dict(os.environ);env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
            env.pop('ACTIVEBENCH_RUNTIME_OWNER',None)
            if self._sensor_role:env.pop('ACTIVEBENCH_EVAL_WRITER_OWNER',None)
            env[self._owner_env]=self.owner
            env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
            self._argv=_command(self.root,self.buffers,self.owner,max_jobs,max_bytes)
            if self._sensor_role:
                self._argv[3]='--sensor-child'
            if self._io_workers>1:self._argv.extend(['--io-workers',str(self._io_workers)])
            if storage_timing_max_events:self._argv.extend(['--storage-timing-max-events',str(storage_timing_max_events)])
            self._proc=subprocess.Popen(self._argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self._stderr,bufsize=0,env=env,close_fds=True)
            self._birth=_birth(self._proc.pid);os.set_blocking(self._proc.stdin.fileno(),False);os.set_blocking(self._proc.stdout.fileno(),False)
            self._pipe_buf=os.fpathconf(self._proc.stdin.fileno(),'PC_PIPE_BUF')
            self._descriptor_capacity=fcntl.fcntl(self._proc.stdin.fileno(),F_GETPIPE_SZ)
            if self._descriptor_capacity<(max_jobs+1)*self._pipe_buf:
                fcntl.fcntl(self._proc.stdin.fileno(),F_SETPIPE_SZ,(max_jobs+1)*self._pipe_buf)
                self._descriptor_capacity=fcntl.fcntl(self._proc.stdin.fileno(),F_GETPIPE_SZ)
            _require(self._descriptor_capacity>=(max_jobs+1)*self._pipe_buf,'descriptor pipe lacks all-inflight-plus-STOP capacity')
            self._completion_capacity=fcntl.fcntl(self._proc.stdout.fileno(),F_GETPIPE_SZ)
            if self._sensor_role and self._completion_capacity<max_jobs*self._reply_cap:
                fcntl.fcntl(self._proc.stdout.fileno(),F_SETPIPE_SZ,max_jobs*self._reply_cap)
                self._completion_capacity=fcntl.fcntl(self._proc.stdout.fileno(),F_GETPIPE_SZ)
            _require(self._completion_capacity>=max_jobs*self._reply_cap,'completion pipe lacks all-inflight capacity')
            ready=None
            while time.monotonic()<setup_deadline_monotonic_s:
                frames=self._read_frames()
                if frames:
                    _require(len(frames)==1,'extra setup stdout messages');ready=frames[0];break
                _require(self._proc.poll() is None,'writer died before ready')
                select.select([self._proc.stdout],[],[],min(.01,max(0.,setup_deadline_monotonic_s-time.monotonic())))
            _require(ready is not None and time.monotonic()<setup_deadline_monotonic_s,'writer setup deadline expired')
            path=self.root/(self._role_prefix+'-writer-setup.json')
            _require(ready.get('v')==1 and ready.get('ready')==self.owner and ready.get('pid')==self._proc.pid and ready.get('proof')==_sha(path),'writer setup identity differs')
            self._setup=json.loads(path.read_text())
            _require(self._setup.get('max_jobs')==max_jobs
                and self._setup.get('max_shared_input_bytes')==max_bytes
                and self._setup.get('completion_frame_cap')==self._reply_cap,
                'writer selected capacity differs at setup')
            _require(self._setup['pid']==self._proc.pid and self._setup['birth_identity']==self._birth and not self._setup['forbidden_imports'],
                'writer setup ownership/import closure differs')
            _require(self._setup['runtime_owner_tag_absent'] and self._setup['sensor_writer_owner' if self._sensor_role else 'evaluator_writer_owner']==self.owner,'writer inherited unrelated runtime owner tag')
            _require(self._setup['helper_sha256']==_sha(__file__) and self._setup['PNG_helper_sha256']==_sha(sys.modules['activebench.common.image'].__file__),
                'writer/PNG source differs at setup')
            _require(self._setup['mask_bundle_codec_sha256']==_sha(_mask_bundle.__file__),'writer mask bundle codec differs at setup')
            if not self._sensor_role or self._io_workers>1:
                _require(self._setup.get('io_workers')==self._io_workers,'writer selected IO worker count differs')
            if not self._sensor_role:
                _require(self._setup.get('role')=='evaluator' and self._setup.get('evaluator_only') is True,
                    'writer evaluator role differs')
            if storage_timing_max_events:
                from activebench.common import storage_timing as timing_helper
                _require(self._setup.get('storage_timing_helper_sha256')==_sha(timing_helper.__file__)
                    and self._setup.get('storage_timing_max_events')==storage_timing_max_events
                    and self._setup.get('storage_timing_schema')=='activebench.storage_timing.v1',
                    'writer storage timing source/bound/schema differs at setup')
            self._setup['ready_monotonic_s']=time.monotonic()
        except Exception as exc:
            self._error={'type':type(exc).__name__,'message':str(exc)}
            now=time.monotonic()
            try:self.finish_close(now,now+.2,now+.4)
            except Exception as cleanup_exc:
                # Preserve original startup failure AND actual ownership even
                # if a partial process/file handle fails cleanup itself.
                self._cleanup_exception=str(cleanup_exc)
            try:
                with (self.root/(self._role_prefix+'-writer-setup-failure.json')).open('x') as f:json.dump(self.receipt(),f,indent=2)
            except OSError:pass
            raise

    def _fatal(self,message):
        if self._error is None:self._error={'type':'RequiredSensorWriterError' if self._sensor_role else 'EvaluatorWriterError','message':str(message)}
        raise RuntimeError(self._error['message'])

    def _healthy(self):
        if self._error is not None:self._fatal(self._error['message'])
        if self._proc.poll() is not None and not self._sealed:self._fatal('writer exited before input close')

    def _flush(self):
        if self._stdin_closed:return
        while self._pending:
            sequence,frame=self._pending[0]
            try:written=os.write(self._proc.stdin.fileno(),frame)
            except BlockingIOError:return
            except OSError as exc:self._fatal('descriptor channel failed: '+str(exc))
            if written!=len(frame):self._fatal('partial atomic descriptor write')
            self._pending.popleft();self._sent.append(sequence);self._jobs[sequence]['sent_monotonic_s']=time.monotonic()
        if self._sealed:
            stop=_json(dict(v=1,stop=self.owner))+b'\n'
            try:written=os.write(self._proc.stdin.fileno(),stop)
            except OSError as exc:self._fatal('STOP dispatch failed: '+str(exc))
            if written!=len(stop):self._fatal('partial atomic STOP write')
            self._stop_sent=True
            self._proc.stdin.close();self._stdin_closed=True

    def submit(self,sequence,exposure_s,assets):
        self._healthy();_require(not self._sealed,'writer input is sealed')
        if not (_integer(sequence) and sequence>self._last_sequence and type(exposure_s) in (int,float)
                and math.isfinite(exposure_s) and exposure_s>=self._last_exposure):self._fatal('capture sequence/exposure order invalid')
        if type(assets) is not dict or not 0<len(assets)<=4:self._fatal('capture requires1..4 evaluator assets')
        declarations=[];arrays=[];total=0
        try:
            for relative,asset in assets.items():
                kind=asset['kind'];_asset_path(relative,sequence,kind,self._sensor_role)
                if not self._sensor_role:_destination(self.root,relative)
                _require(relative not in self._used_paths,'duplicate evaluator output')
                _require(isinstance(asset['array'],np.ndarray),'evaluator assets must be captured NumPy arrays')
                array=np.asarray(asset['array'])
                if self._sensor_role:
                    _require(set(asset)=={'kind','array'},'unknown required sensor fields')
                    _sensor_spec(kind,array.dtype,list(array.shape))
                    if kind=='imu_npy':_require(np.isfinite(array).all(),'required IMU contains nonfinite values')
                elif kind=='mask_bundle_npz':
                    _require(set(asset)=={'kind','array','modalities'},'unknown bundle asset fields')
                    _bundle_spec(array.dtype,list(array.shape),asset['modalities'])
                else:_require(array.ndim==2 and all(x>0 for x in array.shape) and array.dtype.kind in 'biufc','invalid evaluator numeric image')
                dtype=np.dtype(bool) if kind=='mask_png' else array.dtype
                length=array.size*dtype.itemsize
                order='F' if array.flags.f_contiguous and not array.flags.c_contiguous else 'C'
                declarations.append(dict(p=relative,k=kind,d=dtype.str,s=list(array.shape),o=order,off=total,n=length))
                if self._sensor_role:declarations[-1]['raw_payload_sha256']='0'*64
                elif kind=='mask_bundle_npz':
                    declarations[-1].update(m=list(asset['modalities']),raw_payload_sha256='0'*64)
                arrays.append(array);total+=length
            if self._sensor_role:_sensor_batch(declarations)
            descriptor=dict(v=1,owner=self.owner,q=sequence,t=float(exposure_s),buf='%020d.buf'%sequence,n=total,a=declarations)
            digest=hashlib.sha256(_json(descriptor)).hexdigest();frame=_json(dict(d=descriptor,h=digest))+b'\n'
            _require(len(frame)<=self._pipe_buf,'descriptor exceeds actual PIPE_BUF')
            _require(len(self._jobs)<self.max_jobs and self._bytes+total<=self.max_bytes,'evaluator shared-input capacity overflow')
        except Exception as exc:self._fatal(str(exc))
        path=self.buffers/descriptor['buf'];started=time.monotonic()
        job=dict(sequence=sequence,exposure_s=float(exposure_s),descriptor_sha256=digest,asset_count=len(declarations),assets=declarations,
            buffer_path=str(path),bytes=total,reserved_monotonic_s=started)
        self._jobs[sequence]=job;self._bytes+=total;fd=None;mapping=None;view=None
        try:
            fd=os.open(str(path),os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_NOFOLLOW,0o600)
            os.posix_fallocate(fd,0,total);allocated=time.monotonic();mapping=mmap.mmap(fd,total,access=mmap.ACCESS_WRITE)
            for declaration,array in zip(declarations,arrays):
                view=np.ndarray(declaration['s'],dtype=np.dtype(declaration['d']),buffer=mapping,offset=declaration['off'],order=declaration['o'])
                np.copyto(view,array,casting='unsafe' if declaration['k']=='mask_png' else 'no');view=None
                if self._sensor_role or declaration['k']=='mask_bundle_npz':declaration['raw_payload_sha256']=_buffer_sha(mapping,declaration['off'],declaration['n'])
            if self._sensor_role or any(declaration['k']=='mask_bundle_npz' for declaration in declarations):
                digest=hashlib.sha256(_json(descriptor)).hexdigest();frame=_json(dict(d=descriptor,h=digest))+b'\n'
                _require(len(frame)<=self._pipe_buf,'sealed descriptor exceeds actual PIPE_BUF')
                job['descriptor_sha256']=digest
            mapping.close();mapping=None;os.close(fd);fd=None
            job.update(allocation_wall_s=allocated-started,copy_wall_s=time.monotonic()-allocated,admitted_monotonic_s=time.monotonic())
        except Exception as exc:
            view=None
            if mapping is not None:mapping.close()
            if fd is not None:os.close(fd)
            if path.exists():path.unlink()
            del self._jobs[sequence];self._bytes-=total;self._fatal('capture allocation/copy failed: '+str(exc))
        self._used_paths.update(assets);self._last_sequence=sequence;self._last_exposure=float(exposure_s)
        self._accepted+=1;self._peak_jobs=max(self._peak_jobs,len(self._jobs));self._peak_bytes=max(self._peak_bytes,self._bytes)
        self._pending.append((sequence,frame));self._flush()
        return dict(sequence=sequence,exposure_s=float(exposure_s),descriptor_sha256=digest,bytes=total,asset_count=len(declarations),
            admitted_monotonic_s=job['admitted_monotonic_s'],allocation_wall_s=job['allocation_wall_s'],copy_wall_s=job['copy_wall_s'])

    def _read_frames(self):
        rows=[];received=0
        while True:
            try:block=os.read(self._proc.stdout.fileno(),self._reply_cap*self.max_jobs)
            except BlockingIOError:break
            if not block:break
            received+=len(block)
            _require(received<=self._reply_cap*self.max_jobs,'writer reply burst exceeds all-inflight bound')
            self._reply+=block
            while b'\n' in self._reply:
                line,self._reply=self._reply.split(b'\n',1)
                _require(len(line)+1<=self._reply_cap,'reply exceeds512-byte bound' if not self._sensor_role else 'reply exceeds required sensor frame bound');rows.append(json.loads(line))
                _require(len(rows)<=self.max_jobs,'too many writer completion frames')
            _require(len(self._reply)<self._reply_cap,'unframed oversized writer reply')
        return rows

    def _pump(self):
        completed=[]
        try:
            self._flush()
            for reply in self._read_frames():
                parallel=getattr(self,'_io_workers',1)>1
                owner_received=time.monotonic() if parallel else None
                _require(self._sent and reply['q']==self._sent[0],'missing/duplicate/reordered writer completion')
                job=self._jobs[reply['q']]
                _require(reply['v']==1 and reply['h']==job['descriptor_sha256'] and reply['n']==job['asset_count'] and type(reply['ok']) is bool,
                    'writer completion identity differs')
                _require(type(reply['b']) in (int,float) and type(reply['e']) in (int,float) and math.isfinite(reply['b']) and math.isfinite(reply['e'])
                    and job['admitted_monotonic_s']<=reply['b']<=reply['e'],'writer completion clock/order differs')
                if parallel:
                    _require(type(reply.get('r')) in (int,float) and type(reply.get('u')) in (int,float)
                        and math.isfinite(reply['r']) and math.isfinite(reply['u'])
                        and job['admitted_monotonic_s']<=reply['r']<=reply['b']<=reply['e']<=reply['u']<=owner_received,
                        'parallel descriptor/worker/FIFO-send clocks differ')
                spans=reply['s'];_require(len(spans)==job['asset_count'] if reply['ok'] else len(spans)<=job['asset_count'],'writer asset count differs')
                previous=reply['b']
                for a,b in spans:
                    _require(type(a) in (float,int) and type(b) in (float,int) and math.isfinite(a) and math.isfinite(b)
                        and previous<=a<=b<=reply['e'],'writer asset span differs');previous=b
                if reply['ok']:
                    if self._sensor_role:
                        _require('err' not in reply,'successful writer reply contains error')
                    else:
                        _require('err' not in reply and all((self.root/a['p']).is_file() for a in job['assets']),'successful writer reply lacks files')
                    if self._sensor_role:
                        files=reply['f']
                        _require(type(files) is list and len(files)==job['asset_count'],'required completion file inventory differs')
                        for asset,file in zip(job['assets'],files):
                            _require(set(file)=={'sha256','bytes'} and type(file['sha256']) is str and len(file['sha256'])==64
                                and all(x in '0123456789abcdef' for x in file['sha256']) and _integer(file['bytes'])
                                and file['bytes']>0,'required completion file readiness differs')
                    Path(job['buffer_path']).unlink();self._bytes-=job['bytes'];del self._jobs[job['sequence']];self._sent.popleft();self._completed+=1
                else:
                    self._failed+=1;self._sent.popleft()
                    self._error={'type':'RequiredSensorWriteError' if self._sensor_role else 'EvaluatorWriteError','message':str(reply.get('err','unknown writer error'))}
                record=dict(job,completion=reply,owner_received_monotonic_s=owner_received if parallel else time.monotonic(),evaluator_only=not self._sensor_role,online_observation_credit=False)
                self._history.append(record);completed.append(record)
                self._check_completion_grace()
            if self._proc.poll() is not None:
                _require(not self._reply,'writer exited with partial reply')
                _require(self._sealed and not self._jobs and self._proc.returncode==0,'writer died/failed with pending evaluator jobs')
        except Exception as exc:
            if self._error is None:self._error={'type':type(exc).__name__,'message':str(exc)}
        return completed

    def poll(self):
        if self._error is not None:self._fatal(self._error['message'])
        completed=self._pump()
        if self._error is not None:self._fatal(self._error['message'])
        return completed

    def _check_completion_grace(self):
        # Parent may be blocked in transport.close while this process drains.
        # Ordinary exit cannot erase an authenticated late persistence end.
        if self._deadlines is not None and any(row['completion']['e']>self._deadlines[0] for row in self._history):
            if self._error is None:self._error={
                'type':'RequiredSensorWriterDeadlineError' if self._sensor_role else 'EvaluatorWriterDeadlineError',
                'message':('required sensor' if self._sensor_role else 'evaluator')+' persistence completed after shared grace deadline'}

    def begin_close(self,grace_deadline,term_deadline,kill_deadline):
        deadlines=(grace_deadline,term_deadline,kill_deadline)
        _require(all(type(x) in (float,int) and math.isfinite(x) for x in deadlines) and grace_deadline<=term_deadline<=kill_deadline,'invalid shared cleanup deadlines')
        if self._deadlines is not None:_require(deadlines==self._deadlines,'writer cleanup allowances cannot restart')
        else:self._deadlines=deadlines;self._closing_started=time.monotonic()
        self._check_completion_grace()
        self._sealed=True
        if self._proc is not None:
            try:self._flush()
            except Exception as exc:
                if self._error is None:self._error={'type':type(exc).__name__,'message':str(exc)}
            if self._pending or not self._stdin_closed:
                if self._error is None:self._error={'type':'EvaluatorWriterCloseError','message':'pending descriptors/STOP not dispatched before transport close'}

    def finish_close(self,grace_deadline,term_deadline,kill_deadline):
        self.begin_close(grace_deadline,term_deadline,kill_deadline)
        if self._closed:return self.receipt()
        if self._proc is not None:
            for sig,deadline in ((None,grace_deadline),(signal.SIGTERM,term_deadline),(signal.SIGKILL,kill_deadline)):
                if sig is not None and self._proc.poll() is None:
                    try:self._proc.send_signal(sig)
                    except ProcessLookupError:pass
                    except OSError as exc:
                        if self._error is None:self._error={'type':type(exc).__name__,'message':str(exc)}
                    else:self._forced.append(dict(pid=self._proc.pid,signal=int(sig),monotonic_s=time.monotonic()))
                while time.monotonic()<deadline:
                    self._pump()
                    if self._proc.poll() is not None:break
                    select.select([self._proc.stdout],[],[],min(.01,max(0.,deadline-time.monotonic())))
                if self._proc.poll() is not None:break
            self._pump()
            reaped=self._proc.poll() is not None
        else:reaped=True
        if reaped:
            for job in self._jobs.values():
                path=Path(job['buffer_path'])
                try:
                    if path.exists():path.unlink()
                except OSError as exc:
                    if self._error is None:self._error={'type':type(exc).__name__,'message':str(exc)}
            self._jobs.clear();self._bytes=0;self._pending.clear();self._sent.clear()
            try:
                if self.buffers.exists():self.buffers.rmdir()
            except OSError as exc:
                if self._error is None:self._error={'type':type(exc).__name__,'message':str(exc)}
            if self._proc is not None:
                for name in ('stdin','stdout'):
                    handle=getattr(self._proc,name,None)
                    try:
                        if handle is not None:handle.close()
                    except (OSError,ValueError) as exc:
                        if self._error is None:self._error={'type':type(exc).__name__,'message':str(exc)}
                self._stdin_closed=True
            if self._stderr is not None:
                try:self._stderr.close()
                except (OSError,ValueError) as exc:
                    if self._error is None:self._error={'type':type(exc).__name__,'message':str(exc)}
        self._closed=True;self._finished=time.monotonic()
        return self.receipt()

    def _read_storage_timing(self):
        if self._storage_timing_receipt is not None:return
        path=self.root/(self._role_prefix+'-writer-storage-timing.json')
        receipt_path=self.root/(self._role_prefix+'-writer-storage-timing-export.json')
        diagnostic=dict(path=str(path),export_receipt_path=str(receipt_path),complete=False,
            max_events=self._storage_timing_max_events,error=None)
        try:
            payload=path.read_bytes();data=json.loads(payload)
            export=json.loads(receipt_path.read_text())
            digest=hashlib.sha256(payload).hexdigest()
            _require(export['path']==str(path) and export['sha256']==digest,'storage timing sidecar hash/path differs')
            _require(data['schema']=='activebench.storage_timing.v1' and data['max_events']==self._storage_timing_max_events,
                'storage timing sidecar schema/bound differs')
            header=data['header']
            _require(header['owner']==self.owner and header['pid']==self._proc.pid
                and header['role']==('required_sensor' if self._sensor_role else 'evaluator')
                and header['storage_timing_helper_sha256']==self._setup['storage_timing_helper_sha256'],
                'storage timing sidecar ownership/source differs')
            _require(type(data['events']) is list and len(data['events'])<=self._storage_timing_max_events
                and type(data['dropped_events']) is int and data['dropped_events']>=0
                and type(data['complete']) is bool and data['complete']==(data['dropped_events']==0),
                'storage timing sidecar completeness differs')
            _require(export['event_count']==len(data['events']) and export['dropped_events']==data['dropped_events']
                and export['complete']==data['complete'],'storage timing export inventory differs')
            begin,end=export['export_started_monotonic'],export['export_finished_monotonic']
            duration=export['export_duration_s'];read_time=time.monotonic()
            _require(type(begin) in (int,float) and type(end) in (int,float)
                and math.isfinite(begin) and math.isfinite(end) and 0<=begin<=end<=read_time
                and data['export_started_monotonic']==begin
                and type(duration) in (int,float) and math.isfinite(duration) and duration==end-begin
                and all(row['completion']['e']<=begin for row in self._history),
                'storage timing export preceded worker drain')
            diagnostic.update(export)
            if not data['complete']:diagnostic['error']='storage timing event limit exceeded'
        except Exception as exc:
            diagnostic['error']=type(exc).__name__+': '+str(exc)
        self._storage_timing_receipt=diagnostic

    def receipt(self):
        code=None if self._proc is None else self._proc.poll()
        remaining=[] if self._proc is None or code is not None else [self._proc.pid]
        buffers=sorted(str(p) for p in self.buffers.glob('*')) if self.buffers.exists() else []
        within_grace=self._deadlines is not None and all(row['completion']['e']<=self._deadlines[0] for row in self._history)
        integrity=bool(self._closed and code==0 and not self._error and not self._forced and not remaining and not buffers
            and self._accepted==self._completed and not self._jobs and within_grace)
        result=dict(schema='activebench_required_sensor_writer_v1' if self._sensor_role else SCHEMA,process_integrity_pass=integrity,child_pid=None if self._proc is None else self._proc.pid,
            child_birth_identity=self._birth,returncode=code,remaining_owned_pids=remaining,remaining_buffer_paths=buffers,
            forced_signals=copy.deepcopy(self._forced),pending_jobs=len(self._jobs),accepted_jobs=self._accepted,completed_jobs=self._completed,
            failed_jobs=self._failed,peak_jobs=self._peak_jobs,peak_shared_input_bytes=self._peak_bytes,max_jobs=self.max_jobs,max_shared_input_bytes=self.max_bytes,
            buffer_bound_covers='queued/inflight/completed-unreclaimed shared input only; caller arrays/child codec scratch additional',
            error=copy.deepcopy(self._error),setup=copy.deepcopy(self._setup),command=getattr(self,'_argv',None),
            cleanup_exception=getattr(self,'_cleanup_exception',None),
            descriptor_pipe_buf=getattr(self,'_pipe_buf',None),completion_pipe_capacity=getattr(self,'_completion_capacity',None),completion_frame_cap=self._reply_cap,
            descriptor_pipe_capacity=getattr(self,'_descriptor_capacity',None),
            input_close_dispatched=self._stop_sent and self._stdin_closed and not self._pending,
            completion_records=copy.deepcopy(self._history),cleanup_deadlines=self._deadlines,cleanup_started_monotonic_s=self._closing_started,
            completion_within_shared_grace=within_grace,
            cleanup_completed_monotonic_s=self._finished,online_observation_credit=False)
        if self._sensor_role:result.update(role='required_sensor',evaluator_only=False,io_workers=getattr(self,'_io_workers',1),
            file_authentication='ordered completion.f SHA256/size of child durable verified encoded files; descriptor SHA and per-asset raw_payload_sha256 bind captured inputs')
        else:result.update(role='evaluator',evaluator_only=True,io_workers=self._io_workers)
        if self._storage_timing_max_events:
            if code is not None:self._read_storage_timing()
            result['storage_timing']=copy.deepcopy(self._storage_timing_receipt) if self._storage_timing_receipt is not None else dict(
                path=str(self.root/(self._role_prefix+'-writer-storage-timing.json')),complete=False,
                max_events=self._storage_timing_max_events,status='awaiting_child_exit')
        return result


class RequiredSensorWriter(EvalWriter):
    """Required assets: default16 jobs, explicit up to32; completion earns no online credit.

    The unchanged128MiB shared-input cap includes queued, executing and
    completed-but-unreclaimed jobs. Codec scratch remains bounded separately
    by at most16 IO workers. Larger capacity is not timing equivalence.
    """
    _sensor_role=True

    def __init__(self,root,max_jobs=MAX_JOBS,max_bytes=MAX_BYTES,setup_deadline_monotonic_s=None,io_workers=1,*,storage_timing_max_events=0):
        _require(type(io_workers) is int and 1<=io_workers<=16 and io_workers<=max_jobs,
            'sensor IO workers must be integer1..16 and no more than max_jobs')
        self._io_workers=io_workers
        super().__init__(root,max_jobs,max_bytes,setup_deadline_monotonic_s,io_workers=io_workers,storage_timing_max_events=storage_timing_max_events)


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--child',nargs=5);group.add_argument('--sensor-child',nargs=5)
    parser.add_argument('--io-workers',type=int,default=1)
    parser.add_argument('--storage-timing-max-events',type=int,default=0)
    arguments=parser.parse_args();sensor=arguments.sensor_child is not None
    _require(1<=arguments.io_workers<=16,'invalid child IO workers')
    root,buffers,owner,jobs,bytes_=arguments.sensor_child if sensor else arguments.child
    _serve(root,buffers,owner,int(jobs),int(bytes_),sensor,arguments.io_workers,arguments.storage_timing_max_events)
