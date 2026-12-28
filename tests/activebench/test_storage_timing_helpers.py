"""Contracts for opt-in measurement without changing persisted bytes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from activebench.common import image
from activebench.common.storage_timing import BoundedStorageTiming


@pytest.mark.parametrize('bound', [0, -1, True, 1.0, '10', 200001])
def test_strict_bounds(bound):
    with pytest.raises(ValueError):
        BoundedStorageTiming(bound)


def test_bounded_concurrent_scalar_events():
    collector = BoundedStorageTiming(17)
    trace = collector.bind(role='required_sensor', sequence=1)
    def record(_):
        with trace.span('test'):
            pass
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(record, range(100)))
    snap = collector.snapshot()
    assert len(snap['events']) == 17
    assert snap['dropped_events'] == 83
    assert not snap['complete']
    with pytest.raises(TypeError):
        collector.bind(payload=np.zeros(3))
    snap['events'][0]['stage'] = 'changed'
    assert collector.snapshot()['events'][0]['stage'] == 'test'


def test_png_bytes_and_durable_order(tmp_path, monkeypatch):
    rgb = np.arange(3 * 4 * 5, dtype=np.uint8).reshape(4, 5, 3)
    original_fsync, original_replace = os.fsync, Path.replace
    calls = []
    def fsync(fd):
        calls.append('fsync')
        return original_fsync(fd)
    def replace(source, target):
        calls.append('rename')
        return original_replace(source, target)
    monkeypatch.setattr(os, 'fsync', fsync)
    monkeypatch.setattr(Path, 'replace', replace)
    image.save_rgb_png(tmp_path / 'plain.png', rgb)
    plain_calls = list(calls)
    calls.clear()
    timing = BoundedStorageTiming(100)
    image.save_rgb_png(tmp_path / 'timed.png', rgb, timing=timing.bind(path='timed.png'))
    assert plain_calls == calls == ['fsync', 'rename', 'fsync']
    assert (tmp_path / 'plain.png').read_bytes() == (tmp_path / 'timed.png').read_bytes()
    events = timing.snapshot()['events']
    assert [e['stage'] for e in events] == ['mkdir', 'encode_png', 'mkdir', 'temp_open', 'buffered_write_flush', 'file_fsync', 'temp_close', 'rename', 'directory_fsync', 'verification_readback', 'byte_compare']
    assert all(e['end_monotonic'] >= e['begin_monotonic'] for e in events)
    assert all(not isinstance(v, (list, dict, bytes, np.ndarray)) for e in events for v in e.values())


def test_default_old_internal_signature(tmp_path, monkeypatch):
    monkeypatch.setattr(image, '_write_png_rgb', lambda p, a: p)
    assert image.save_rgb_png(tmp_path / 'x', np.zeros((1, 1, 3))) == tmp_path / 'x'


def test_retries_errors_and_skipped_directory(tmp_path, monkeypatch):
    original_open, original_replace = os.open, Path.replace
    attempts = []
    def opened(path, flags, *args, **kwargs):
        if flags & os.O_DIRECTORY:
            raise NotImplementedError('no directory descriptor')
        return original_open(path, flags, *args, **kwargs)
    def replace(source, target):
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError('injected rename failure')
        return original_replace(source, target)
    monkeypatch.setattr(os, 'open', opened)
    monkeypatch.setattr(Path, 'replace', replace)
    timing = BoundedStorageTiming(100)
    image._write_bytes_atomic_verified(tmp_path / 'bytes', b'payload', timing=timing.bind())
    events = timing.snapshot()['events']
    assert (tmp_path / 'bytes').read_bytes() == b'payload'
    assert any(e['stage'] == 'rename' and e['status'] == 'error' and e['attempt'] == 1 for e in events)
    assert any(e['stage'] == 'retry' for e in events)
    assert any(e['stage'] == 'cleanup' for e in events)
    assert any(e['stage'] == 'directory_fsync' and e['status'] == 'skipped' for e in events)
    assert not list(tmp_path.glob('*.tmp'))


def test_export_exclusive_and_errors(tmp_path):
    timing = BoundedStorageTiming(10)
    with pytest.raises(RuntimeError):
        with timing.bind().span('failure'):
            raise RuntimeError('kept failure')
    path = tmp_path / 'timing.json'
    receipt = timing.export(path, role='test')
    data = json.loads(path.read_text())
    assert data['events'][0]['exception_type'] == 'RuntimeError'
    assert receipt['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert receipt['export_finished_monotonic'] >= receipt['export_started_monotonic']
    with pytest.raises(FileExistsError):
        timing.export(path)


def test_persistent_readback_mismatch_is_retained(tmp_path, monkeypatch):
    import builtins
    import io
    original = builtins.open
    def opened(path, mode='r', *args, **kwargs):
        if mode == 'rb' and Path(path) == tmp_path / 'bad':
            return io.BytesIO(b'corrupted')
        return original(path, mode, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', opened)
    timing = BoundedStorageTiming(100)
    with pytest.raises(IOError, match='failed after 3 attempts'):
        image._write_bytes_atomic_verified(tmp_path / 'bad', b'expected', timing=timing.bind())
    events = timing.snapshot()['events']
    failed = [e for e in events if e['stage'] == 'verification_error']
    assert [e['attempt'] for e in failed] == [1, 2, 3]
    assert all(e['status'] == 'error' for e in failed)
    assert events[-1]['stage'] == 'retry_exhausted'
    assert (tmp_path / 'bad').read_bytes() == b'expected'
