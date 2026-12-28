"""Bounded actual CPU evaluator children; injected delays are contract fixtures."""
import copy
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import pytest

from activebench import realtime_eval_writer as m


def assets(sequence, *, four=False):
    grid = np.arange(48).reshape(6, 8)
    masks = np.stack(((grid+sequence) % 3 == 0, grid % 5 == 0, grid % 7 == 0))
    batch = {
        f'stream/depth_{sequence:05d}.npy': dict(kind='npy',
            array=np.asfortranarray((grid+sequence).astype(np.float32))),
        f'stream/masks_{sequence:05d}.npz': dict(kind='mask_bundle_npz',
            array=masks, modalities=['distractor', 'human', 'object']),
    }
    if four:
        batch[f'stream/human_mask_{sequence:05d}.png'] = dict(kind='mask_png', array=masks[1])
        batch[f'stream/object_mask_{sequence:05d}.png'] = dict(kind='mask_png', array=masks[2])
    return batch


@pytest.fixture
def make(tmp_path):
    owners = []
    def create(**kwargs):
        writer = m.EvalWriter(tmp_path/f'writer-{len(owners)}',
            setup_deadline_monotonic_s=time.monotonic()+10, **kwargs)
        owners.append(writer)
        return writer
    yield create
    for writer in owners:
        if not writer._closed:
            now = time.monotonic()
            writer.finish_close(*(writer._deadlines or (now+3, now+4, now+5)))
        assert writer.receipt()['remaining_owned_pids'] == []
        assert writer.receipt()['remaining_buffer_paths'] == []


def injected(monkeypatch, *, delay=.02, first_extra=0., fail_sequence=None,
             fail_delay=0., corrupt=False, burst=False):
    """Instrument real child functions without adding a production slow option."""
    def command(root, buffers, owner, jobs, bytes_):
        code = '''import sys,time
from activebench import realtime_eval_writer as m
old=m._write_asset
def write(path,kind,array,*args):
    if kind=='mask_bundle_npz':
        sequence=args[1]
        time.sleep((.4+.05*(sequence%3)) if {BURST} else {DELAY})
        if sequence==0: time.sleep({EXTRA})
        if sequence=={FAIL}:
            time.sleep({FAIL_DELAY})
            raise OSError('injected evaluator mask write failure')
    return old(path,kind,array,*args)
m._write_asset=write
if {CORRUPT}:
    old_hash=m._buffer_sha
    def raw_hash(*args):
        time.sleep(.15)
        return old_hash(*args)
    m._buffer_sha=raw_hash
root,buffers,owner,jobs,bytes_=sys.argv[2:7]
workers=int(sys.argv[-1]) if '--io-workers' in sys.argv else 1
m._serve(root,buffers,owner,int(jobs),int(bytes_),False,workers)
'''
        for name, value in [('BURST', burst), ('DELAY', delay), ('EXTRA', first_extra),
                            ('FAIL_DELAY', fail_delay), ('FAIL', fail_sequence), ('CORRUPT', corrupt)]:
            code = code.replace('{'+name+'}', repr(value))
        return [sys.executable, '-c', code, '--child', str(root), str(buffers), owner, str(jobs), str(bytes_)]
    monkeypatch.setattr(m, '_command', command)


def drain(writer, count):
    rows = []
    deadline = time.monotonic()+5
    while len(rows) < count and time.monotonic() < deadline:
        rows.extend(writer.poll())
        time.sleep(.002)
    assert len(rows) == count
    return rows


def close(writer, grace=3.):
    now = time.monotonic()
    return writer.finish_close(now+grace, now+grace+1, now+grace+2)


def assert_payload(writer, sequence, batch, exposure):
    for relative, item in batch.items():
        path = writer.root/relative
        if item['kind'] == 'npy':
            decoded = np.load(path, allow_pickle=False)
            assert decoded.dtype == item['array'].dtype
            assert decoded.flags.f_contiguous and np.array_equal(decoded, item['array'])
            expected = BytesIO()
            np.save(expected, item['array'], allow_pickle=False)
            assert path.read_bytes() == expected.getvalue()
        elif item['kind'] == 'mask_bundle_npz':
            masks = dict(zip(item['modalities'], item['array']))
            payload = path.read_bytes()
            assert payload == m._mask_bundle.encode_mask_bundle(masks, sequence, exposure)
            decoded = m._mask_bundle.decode_mask_bundle(payload, sequence=sequence,
                exposure_s=exposure, shape=list(item['array'].shape[1:]), modalities=item['modalities'])
            assert all(np.array_equal(decoded[name], mask) for name, mask in masks.items())
        else:
            decoded = np.asarray(Image.open(path))
            assert np.array_equal(decoded, np.repeat((item['array'].astype(np.uint8)*255)[..., None], 3, axis=-1))


@pytest.mark.parametrize('workers', [1, 8])
def test_actual_child_exact_original_depth_bundle_and_pngs(make, workers):
    writer = make(io_workers=workers)
    batch = assets(0, four=True)
    expected = {path: dict(item, array=item['array'].copy(order='K')) for path, item in batch.items()}
    admitted = writer.submit(0, .125, batch)
    for item in batch.values():
        item['array'].fill(0)
    row, = drain(writer, 1)
    assert row['descriptor_sha256'] == admitted['descriptor_sha256'] == row['completion']['h']
    assert row['evaluator_only'] is True and row['online_observation_credit'] is False
    assert len(m._json(row['completion']))+1 <= 512 and 'f' not in row['completion']
    assert_payload(writer, 0, expected, .125)
    bundle = next(asset for asset in row['assets'] if asset['k'] == 'mask_bundle_npz')
    assert bundle['raw_payload_sha256'] == hashlib.sha256(expected['stream/masks_00000.npz']['array'].tobytes()).hexdigest()
    depth = next(asset for asset in row['assets'] if asset['k'] == 'npy')
    assert 'raw_payload_sha256' not in depth  # Exact legacy evaluator descriptor.
    assert writer._setup['role'] == 'evaluator' and writer._setup['evaluator_only'] is True
    assert writer._setup['io_workers'] == workers
    assert writer._setup['evaluator_writer_owner'] == writer.owner
    assert 'sensor_writer_owner' not in writer._setup and writer._setup['forbidden_imports'] == []
    receipt = close(writer)
    assert receipt['process_integrity_pass'] and receipt['role'] == 'evaluator'
    assert receipt['io_workers'] == workers and receipt['completion_frame_cap'] == 512
    assert receipt['accepted_jobs'] == receipt['completed_jobs'] == 1
    assert receipt['forced_signals'] == []
    if workers == 1:
        assert set(row['completion']) == {'v', 'q', 'h', 'n', 'ok', 'b', 'e', 's'}
        assert '--io-workers' not in writer._argv
    else:
        reply = row['completion']
        assert row['admitted_monotonic_s'] <= reply['r'] <= reply['b'] <= reply['e'] <= reply['u'] <= row['owner_received_monotonic_s']


def test_eight_real_workers_finish_out_of_order_but_only_emit_fifo(make, monkeypatch):
    injected(monkeypatch, delay=.1, first_extra=.3)
    writer = make(io_workers=8)
    for sequence in range(8):
        writer.submit(sequence, sequence/10, assets(sequence))
    time.sleep(.18)
    assert writer.poll() == []  # Later work cannot bypass the slow first job.
    rows = drain(writer, 8)
    assert [row['sequence'] for row in rows] == list(range(8))
    assert max(row['completion']['b'] for row in rows) < min(row['completion']['e'] for row in rows)
    assert rows[1]['completion']['e'] < rows[0]['completion']['e']
    assert rows[1]['completion']['u']-rows[1]['completion']['e'] > .1
    for row in rows:
        reply = row['completion']
        assert row['admitted_monotonic_s'] <= reply['r'] <= reply['b'] <= reply['e'] <= reply['u'] <= row['owner_received_monotonic_s']
        assert len(m._json(reply))+1 <= 512 and len(reply['s']) == 2 and 'f' not in reply
        assert_payload(writer, row['sequence'], assets(row['sequence']), row['exposure_s'])
    receipt = close(writer)
    assert receipt['process_integrity_pass'] and receipt['peak_jobs'] <= 16


@pytest.mark.parametrize('workers,max_jobs', [(True, 16), (0, 16), (17, 16), (1.5, 16), (8, 4)])
def test_worker_count_rejected_before_start(make, workers, max_jobs):
    with pytest.raises(ValueError, match='IO workers'):
        make(io_workers=workers, max_jobs=max_jobs)


@pytest.mark.parametrize('limit', ['jobs', 'bytes'])
def test_job_and_byte_limits_include_completed_unreclaimed_operands(make, limit):
    size = sum(item['array'].nbytes for item in assets(0).values())
    writer = make(io_workers=8, max_jobs=16, max_bytes=16*size if limit == 'bytes' else m.MAX_BYTES)
    for sequence in range(16):
        writer.submit(sequence, sequence/10, assets(sequence))
    # Withhold poll even after child work is complete; SHM credit belongs to
    # authenticated owner receipt, not an unobserved thread completion.
    deadline = time.monotonic()+3
    while not (writer.root/'stream/masks_00015.npz').exists() and time.monotonic() < deadline:
        time.sleep(.005)
    assert (writer.root/'stream/masks_00015.npz').exists()
    with pytest.raises(RuntimeError, match='capacity overflow'):
        writer.submit(16, 1.6, assets(16))
    receipt = writer.receipt()
    assert receipt['accepted_jobs'] == receipt['pending_jobs'] == receipt['peak_jobs'] == 16
    assert receipt['peak_shared_input_bytes'] == 16*size <= writer.max_bytes
    assert not close(writer)['process_integrity_pass']


def test_byte_limit_can_fail_below_job_limit(make, monkeypatch):
    injected(monkeypatch, delay=.2)
    size = sum(item['array'].nbytes for item in assets(0).values())
    writer = make(io_workers=2, max_jobs=16, max_bytes=2*size)
    writer.submit(0, 0., assets(0)); writer.submit(1, .1, assets(1))
    with pytest.raises(RuntimeError, match='capacity overflow'):
        writer.submit(2, .2, assets(2))
    assert writer.receipt()['peak_jobs'] == 2


def test_partial_asset_failure_cannot_earn_batch_credit(make, monkeypatch):
    injected(monkeypatch, fail_sequence=1)
    writer = make(io_workers=8)
    writer.submit(0, 0., assets(0)); writer.submit(1, .1, assets(1))
    with pytest.raises(RuntimeError, match='injected evaluator mask write failure'):
        drain(writer, 2)
    receipt = close(writer)
    assert not receipt['process_integrity_pass'] and receipt['failed_jobs'] == 1
    assert receipt['completed_jobs'] == 1
    assert (writer.root/'stream/depth_00001.npy').is_file()
    assert not (writer.root/'stream/masks_00001.npz').exists()
    assert all(row['online_observation_credit'] is False for row in receipt['completion_records'])
    assert all(len(m._json(row['completion']))+1 <= 512 for row in receipt['completion_records'])


def test_mask_raw_sha_corruption_is_rejected_in_actual_parallel_child(make, monkeypatch):
    injected(monkeypatch, corrupt=True)
    writer = make(io_workers=8)
    writer.submit(0, 0., assets(0))
    job = writer._jobs[0]
    bundle = next(asset for asset in job['assets'] if asset['k'] == 'mask_bundle_npz')
    with Path(job['buffer_path']).open('r+b') as stream:
        stream.seek(bundle['off']); stream.write(b'\xff')
    with pytest.raises(RuntimeError, match='bundle shared raw payload hash differs'):
        drain(writer, 1)
    assert writer.receipt()['completed_jobs'] == 0
    assert not (writer.root/'stream/masks_00000.npz').exists()


@pytest.mark.parametrize('mutation', ['digest', 'duplicate_sequence', 'duplicate_path', 'capacity', 'byte_capacity'])
def test_child_rejects_hostile_descriptor_without_false_completion(make, monkeypatch, mutation):
    injected(monkeypatch, delay=.3, first_extra=.3)
    size = sum(item['array'].nbytes for item in assets(0).values())
    writer = make(io_workers=2, max_jobs=4 if mutation == 'byte_capacity' else 2,
        max_bytes=2*size if mutation == 'byte_capacity' else m.MAX_BYTES)
    writer.submit(0, 0., assets(0)); writer.submit(1, .1, assets(1))
    descriptor = dict(v=1, owner=writer.owner, q=2, t=.2, buf='%020d.buf'%2,
        n=writer._jobs[0]['bytes'], a=copy.deepcopy(writer._jobs[0]['assets']))
    for asset in descriptor['a']:
        asset['p'] = asset['p'].replace('00000', '00002')
    if mutation == 'duplicate_sequence':
        descriptor['q'] = 1
    if mutation == 'duplicate_path':
        descriptor['a'][0]['p'] = 'stream/depth_00000.npy'
    digest = hashlib.sha256(m._json(descriptor)).hexdigest()
    frame = m._json(dict(d=descriptor, h='0'*64 if mutation == 'digest' else digest))+b'\n'
    assert os.write(writer._proc.stdin.fileno(), frame) == len(frame)
    writer._proc.wait(timeout=4)
    stderr = (writer.root/'evaluator-writer-stderr.log').read_text()
    expected = dict(digest='descriptor digest differs', duplicate_sequence='writer owner/sequence order differs',
        duplicate_path='writer asset role/path differs', capacity='parallel admitted input capacity overflow',
        byte_capacity='parallel admitted input capacity overflow')[mutation]
    assert expected in stderr and 'No such file' not in stderr
    assert not close(writer)['process_integrity_pass']


def test_original_STOP_drains_and_cannot_renew_absolute_cleanup(make, monkeypatch):
    injected(monkeypatch, delay=.05)
    writer = make(io_workers=8)
    for sequence in range(8):
        writer.submit(sequence, sequence/10, assets(sequence))
    now = time.monotonic(); deadlines = (now+2, now+3, now+4)
    writer.begin_close(*deadlines)
    receipt = writer.finish_close(*deadlines)
    assert receipt['process_integrity_pass'] and receipt['accepted_jobs'] == receipt['completed_jobs'] == 8
    assert receipt['input_close_dispatched'] and receipt['cleanup_deadlines'] == deadlines
    with pytest.raises(ValueError, match='cannot restart'):
        writer.begin_close(now+3, now+4, now+5)


def test_blocked_head_and_later_failure_still_fail_at_original_grace(make, monkeypatch):
    injected(monkeypatch, delay=.01, first_extra=1., fail_sequence=1)
    writer = make(io_workers=8)
    writer.submit(0, 0., assets(0)); writer.submit(1, .1, assets(1))
    time.sleep(.1)
    assert writer.poll() == [] and writer.receipt()['completed_jobs'] == 0
    assert 'injected evaluator mask write failure' in (writer.root/'evaluator-writer-stderr.log').read_text()
    now = time.monotonic(); deadlines = (now+.05, now+.2, now+.4)
    receipt = writer.finish_close(*deadlines)
    assert not receipt['process_integrity_pass'] and receipt['forced_signals']
    assert receipt['completed_jobs'] == 0 and receipt['completion_records'] == []
    assert receipt['cleanup_deadlines'] == deadlines


def test_authenticated_completion_after_grace_remains_failure_even_if_exit_zero(make, monkeypatch):
    injected(monkeypatch, delay=.12)
    writer = make(io_workers=8)
    writer.submit(0, 0., assets(0))
    now = time.monotonic(); deadlines = (now+.03, now+.4, now+.6)
    writer.begin_close(*deadlines)
    writer._proc.wait(timeout=2)
    receipt = writer.finish_close(*deadlines)
    assert receipt['returncode'] == 0 and receipt['forced_signals'] == []
    assert not receipt['process_integrity_pass'] and not receipt['completion_within_shared_grace']
    assert receipt['error']['type'] == 'EvaluatorWriterDeadlineError'


def test_unexpected_child_death_never_qualifies(make):
    writer = make(io_workers=8)
    writer._proc.kill(); writer._proc.wait(timeout=2)
    with pytest.raises(RuntimeError, match='exited before input close'):
        writer.submit(0, 0., assets(0))
    assert not close(writer)['process_integrity_pass']


@pytest.mark.parametrize('corruption', ['future_clock', 'wrong_hash', 'reordered', 'oversized_stdout'])
def test_bad_parallel_completion_never_returns_capacity(make, monkeypatch, corruption):
    writer = make(io_workers=8)
    writer.submit(0, 0., assets(0))
    original = writer._read_frames
    if corruption == 'oversized_stdout':
        read = os.read
        once = [False]
        def oversized(fd, size):
            if fd == writer._proc.stdout.fileno() and not once[0]:
                once[0] = True
                return b'x'*512
            return read(fd, size)
        monkeypatch.setattr(m.os, 'read', oversized)
    else:
        def corrupt():
            rows = original()
            for row in rows:
                if corruption == 'future_clock': row['u'] = time.monotonic()+10
                if corruption == 'wrong_hash': row['h'] = '0'*64
                if corruption == 'reordered': row['q'] = 1
            return rows
        monkeypatch.setattr(writer, '_read_frames', corrupt)
    with pytest.raises(RuntimeError):
        drain(writer, 1)
    assert writer.receipt()['completed_jobs'] == 0
    monkeypatch.undo()


def test_declared_400_to_500ms_mask_burst_serial_overflows_parallel_stays_bounded(make, monkeypatch, tmp_path):
    injected(monkeypatch, burst=True)
    receipts = {}
    for workers in (1, 8):
        writer = make(io_workers=workers)
        start = time.monotonic(); failure = None
        for sequence in range(24):
            time.sleep(max(0., start+sequence/10-time.monotonic()))
            writer.poll()
            try:
                writer.submit(sequence, sequence/10, assets(sequence))
            except RuntimeError as exc:
                failure = exc
                break
        if workers == 1:
            assert failure is not None and 'capacity overflow' in str(failure)
            now = time.monotonic()
            receipts[workers] = writer.finish_close(now+.05, now+.2, now+.4)
            assert not receipts[workers]['process_integrity_pass']
            assert receipts[workers]['peak_jobs'] == 16
        else:
            assert failure is None
            receipts[workers] = close(writer)
            assert receipts[workers]['process_integrity_pass']
            assert receipts[workers]['accepted_jobs'] == receipts[workers]['completed_jobs'] == 24
            rows = receipts[workers]['completion_records']
            assert [row['sequence'] for row in rows] == list(range(24))
            events = sorted([(row['completion']['b'], 1) for row in rows]+[(row['completion']['e'], -1) for row in rows])
            active = peak = 0
            for _, delta in events:
                active += delta; peak = max(peak, active)
            assert 4 <= peak <= 8
            assert receipts[workers]['peak_jobs'] <= 16
            assert receipts[workers]['peak_shared_input_bytes'] <= 134217728
    keys = ('accepted_jobs', 'completed_jobs', 'failed_jobs', 'pending_jobs', 'peak_jobs',
        'peak_shared_input_bytes', 'max_jobs', 'max_shared_input_bytes', 'process_integrity_pass',
        'returncode', 'error', 'forced_signals', 'remaining_owned_pids', 'remaining_buffer_paths')
    with (tmp_path/'mechanism.json').open('x') as stream:
        json.dump(dict(scope='Injected 400-500ms mask-service CPU contract fixture; no native/GPU speedup claim',
            hz=10, requested_jobs=24, parallel_observed_peak_overlap=peak,
            writers={str(count): {key: receipt[key] for key in keys} for count, receipt in receipts.items()}), stream, indent=2)


def test_decode_rejects_corrupt_or_rebound_bundle():
    """Platform mask reads (load_frame_masks) refuse damaged or mismatched bundles (coverage formerly in a round test)."""
    from activebench.common.mask_bundle import decode_mask_bundle, encode_mask_bundle
    masks = {'distractor': np.array([[False, True, False], [True, False, True]])}
    payload = encode_mask_bundle(masks, 0, 0.0)
    kw = dict(exposure_s=0.0, shape=[2, 3], modalities=['distractor'])
    assert np.array_equal(decode_mask_bundle(payload, sequence=0, **kw)['distractor'], masks['distractor'])
    with pytest.raises(ValueError, match='end record'):
        decode_mask_bundle(b'corrupt real sampled bundle', sequence=0, **kw)
    with pytest.raises(ValueError, match='source/time/schema metadata mismatch'):
        decode_mask_bundle(payload, sequence=1, **kw)
    damaged = bytearray(payload)
    damaged[payload.find(b'distractor.npy') + len(b'distractor.npy') + 1] ^= 1
    with pytest.raises(ValueError, match='corrupt archive/metadata'):
        decode_mask_bundle(bytes(damaged), sequence=0, **kw)
