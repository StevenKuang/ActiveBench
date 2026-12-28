"""Terminal deduplication preserves paths, byte witnesses and failure evidence."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from activebench.common import sensor_storage as storage


def episode(tmp_path):
    source = tmp_path/'episode'/'stream'
    cache = tmp_path/'episode'/'method'/'ros-sensors-worker'
    source.mkdir(parents=True)
    cache.mkdir(parents=True)
    return source.parent, source, cache


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize('stopped', [False, None, 1, 'yes'])
def test_requires_literal_stopped_consumers(tmp_path, stopped):
    root, _, _ = episode(tmp_path)
    with pytest.raises(ValueError, match='stopped consumers'):
        storage.deduplicate_sensor_cache(root, consumers_stopped=stopped)


def test_exact_depth_dedup_preserves_paths_and_bytes(tmp_path):
    root, source, cache = episode(tmp_path)
    depth = np.arange(24, dtype='<f4').reshape(4, 6)
    np.save(source/'depth_00000.npy', depth)
    target = cache/'content.npy'
    target.write_bytes((source/'depth_00000.npy').read_bytes())
    old = target.stat()
    before = sha(target)
    receipt = storage.deduplicate_sensor_cache(root, consumers_stopped=True)
    assert receipt['files_linked'] == receipt['exact_byte_files_linked'] == 1
    assert receipt['estimated_reclaimed_bytes'] == old.st_blocks * 512
    assert sha(target) == before
    assert target.stat().st_ino == (source/'depth_00000.npy').stat().st_ino
    np.testing.assert_array_equal(np.load(target), depth)
    assert not receipt['errors']
    json.dumps(receipt)
    again = storage.deduplicate_sensor_cache(root, consumers_stopped=True)
    assert again['already_linked_files'] == 1
    assert again['files_linked'] == again['estimated_reclaimed_bytes'] == 0


def test_default_does_not_change_encoded_png_witness(tmp_path):
    from PIL import Image
    from activebench.common.image import save_rgb_png
    root, source, cache = episode(tmp_path)
    pixels = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
    save_rgb_png(source/'frame_00000.png', pixels)
    target = cache/'rgb.png'
    Image.fromarray(pixels).save(target, format='PNG')
    before = sha(target)
    assert sha(source/'frame_00000.png') != before
    receipt = storage.deduplicate_sensor_cache(root, consumers_stopped=True)
    assert receipt['files_linked'] == 0
    assert receipt['unshared_files'] == 1
    assert sha(target) == before


def test_explicit_pixel_normalization_records_changed_encoding(tmp_path):
    from PIL import Image
    from activebench.common.image import save_rgb_png
    root, source, cache = episode(tmp_path)
    pixels = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
    save_rgb_png(source/'frame_00000.png', pixels)
    target = cache/'rgb.png'
    Image.fromarray(pixels).save(target, format='PNG')
    before = sha(target)
    receipt = storage.deduplicate_sensor_cache(root, consumers_stopped=True, normalize_png=True)
    assert receipt['png_pixel_files_linked'] == 1
    change, = receipt['changes']
    assert change['old_sha256'] == before
    assert change['new_sha256'] == sha(source/'frame_00000.png')
    assert change['encoded_bytes_changed']
    assert target.stat().st_ino == (source/'frame_00000.png').stat().st_ino
    np.testing.assert_array_equal(np.asarray(Image.open(target)), pixels)


def test_pixel_normalization_never_discards_alpha_or_changes_pixels(tmp_path):
    from PIL import Image
    root, source, cache = episode(tmp_path)
    Image.fromarray(np.zeros((4, 6, 3), dtype=np.uint8)).save(source/'frame_00000.png')
    Image.fromarray(np.zeros((4, 6, 4), dtype=np.uint8)).save(cache/'rgba.png')
    Image.fromarray(np.ones((4, 6, 3), dtype=np.uint8)).save(cache/'other.png')
    before = {p.name: p.read_bytes() for p in cache.iterdir()}
    receipt = storage.deduplicate_sensor_cache(root, consumers_stopped=True, normalize_png=True)
    assert receipt['files_linked'] == 0
    assert {p.name: p.read_bytes() for p in cache.iterdir()} == before


def test_depth_requires_exact_encoded_bytes_not_numeric_equality(tmp_path):
    root, source, cache = episode(tmp_path)
    np.save(source/'depth_00000.npy', np.zeros((4, 6), dtype='<f4'))
    np.save(cache/'other.npy', np.zeros((4, 6), dtype='<f8'))
    receipt = storage.deduplicate_sensor_cache(root, consumers_stopped=True)
    assert receipt['files_linked'] == 0
    assert np.load(cache/'other.npy').dtype == np.dtype('<f8')


def test_skips_symlink_assets_and_directories(tmp_path):
    root, source, cache = episode(tmp_path)
    outside = tmp_path/'outside.npy'
    np.save(outside, np.zeros((4, 6), dtype='<f4'))
    (source/'source.npy').symlink_to(outside)
    (cache/'cache.npy').symlink_to(outside)
    (root/'ros-sensors-host').symlink_to(cache, target_is_directory=True)
    receipt = storage.deduplicate_sensor_cache(root, consumers_stopped=True)
    assert receipt['skipped_symlinks'] == 3
    assert receipt['files_linked'] == 0
    assert outside.stat().st_nlink == 1


def test_rejects_symlink_episode_root(tmp_path):
    root, _, _ = episode(tmp_path)
    alias = tmp_path/'alias'
    alias.symlink_to(root, target_is_directory=True)
    with pytest.raises(ValueError, match='without symlinks'):
        storage.deduplicate_sensor_cache(alias, consumers_stopped=True)


def test_link_failure_is_nonfatal_and_keeps_both_files(tmp_path, monkeypatch):
    root, source, cache = episode(tmp_path)
    (source/'depth_00000.npy').write_bytes(b'encoded-depth')
    (cache/'content.npy').write_bytes(b'encoded-depth')
    def fail(*args, **kwargs):
        raise OSError('simulated filesystem refusal')
    monkeypatch.setattr(storage.os, 'link', fail)
    receipt = storage.deduplicate_sensor_cache(root, consumers_stopped=True)
    assert receipt['files_linked'] == 0
    assert len(receipt['errors']) == 1
    assert (cache/'content.npy').read_bytes() == b'encoded-depth'
    assert sorted(p.name for p in cache.iterdir()) == ['content.npy']


def test_mutation_between_hash_and_link_is_rejected(tmp_path, monkeypatch):
    root, source, cache = episode(tmp_path)
    (source/'depth_00000.npy').write_bytes(b'encoded-depth')
    target = cache/'content.npy'
    target.write_bytes(b'encoded-depth')
    original = storage._link
    def mutate(source_path, target_path, source_stat, target_stat):
        target_path.write_bytes(b'changed-depth')
        return original(source_path, target_path, source_stat, target_stat)
    monkeypatch.setattr(storage, '_link', mutate)
    receipt = storage.deduplicate_sensor_cache(root, consumers_stopped=True)
    assert receipt['files_linked'] == 0
    assert 'changed before deduplication' in receipt['errors'][0]['error']
    assert target.read_bytes() == b'changed-depth'


def test_shared_old_inode_is_not_credited_as_reclaimed(tmp_path):
    root, source, cache = episode(tmp_path)
    (source/'depth_00000.npy').write_bytes(b'encoded-depth')
    target = cache/'content.npy'
    target.write_bytes(b'encoded-depth')
    os.link(target, tmp_path/'retained-other-link.npy')
    receipt = storage.deduplicate_sensor_cache(root, consumers_stopped=True)
    assert receipt['files_linked'] == 1
    assert receipt['estimated_reclaimed_bytes'] == 0
    assert (tmp_path/'retained-other-link.npy').read_bytes() == b'encoded-depth'


def test_runtime_worker_cache_and_linear_source_hashing(tmp_path, monkeypatch):
    root, source, _ = episode(tmp_path)
    worker = root/'runtime_worker'/'ros-sensors-worker'
    worker.mkdir(parents=True)
    for index in range(5):
        data = np.full((4, 6), index, dtype='<f4')
        np.save(source/('depth_%05d.npy' % index), data)
        np.save(worker/('cached%d.npy' % index), data)
    calls = []
    original = storage._sha
    def count(path, expected):
        calls.append(path)
        return original(path, expected)
    monkeypatch.setattr(storage, '_sha', count)
    receipt = storage.deduplicate_sensor_cache(root, consumers_stopped=True)
    assert receipt['files_linked'] == 5
    assert len([path for path in calls if path.parent == source]) == 5
    assert len(calls) == 10
