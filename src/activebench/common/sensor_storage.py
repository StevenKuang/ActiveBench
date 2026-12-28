"""Post-episode sensor deduplication; never changes live ROS delivery.

Compatibility paths remain usable through hard links. The default preserves
encoded file bytes, including hashes recorded by native estimator witnesses.
PNG normalization is explicit because equal pixels can have different hashes.
"""
import hashlib
import os
from pathlib import Path
import stat
import uuid


def _identity(value):
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns,
            value.st_ctime_ns, value.st_nlink)


def _content_identity(value):
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)


def _snapshot(path):
    value = path.lstat()
    if not stat.S_ISREG(value.st_mode):
        raise ValueError('sensor asset must be a regular file without symlinks')
    return value


def _sha(path, expected):
    digest = hashlib.sha256()
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, 'rb') as handle:
        if _identity(os.fstat(handle.fileno())) != _identity(expected):
            raise RuntimeError('sensor asset changed before hashing')
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
        if _identity(os.fstat(handle.fileno())) != _identity(expected):
            raise RuntimeError('sensor asset changed during hashing')
    if _identity(_snapshot(path)) != _identity(expected):
        raise RuntimeError('sensor asset path changed during hashing')
    return digest.hexdigest()


def _pixels(path, expected):
    import numpy as np
    from PIL import Image
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, 'rb') as handle:
        if _identity(os.fstat(handle.fileno())) != _identity(expected):
            raise RuntimeError('PNG changed before decoding')
        with Image.open(handle) as image:
            if image.mode != 'RGB':
                return None
            array = np.asarray(image)
            if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
                return None
            result = (array.shape, array.tobytes())
        if _identity(os.fstat(handle.fileno())) != _identity(expected):
            raise RuntimeError('PNG changed during decoding')
    if _identity(_snapshot(path)) != _identity(expected):
        raise RuntimeError('PNG path changed during decoding')
    return result


def _files(directory, suffixes, receipt):
    if directory.is_symlink():
        receipt['skipped_symlinks'] += 1
        return []
    if not directory.is_dir():
        return []
    result = []
    for path in sorted(directory.iterdir()):
        if path.is_symlink():
            receipt['skipped_symlinks'] += 1
        elif path.suffix in suffixes and path.is_file():
            result.append(path)
    return result


def _link(source, target, source_stat, target_stat):
    if (_identity(_snapshot(source)) != _identity(source_stat)
            or _identity(_snapshot(target)) != _identity(target_stat)):
        raise RuntimeError('sensor asset changed before deduplication')
    temporary = target.with_name('.sensor-dedup-' + uuid.uuid4().hex)
    try:
        os.link(source, temporary, follow_symlinks=False)
        linked = _snapshot(temporary)
        # link changes source ctime/link count, but cannot change its content.
        source_now = _snapshot(source)
        if (_content_identity(linked) != _content_identity(source_stat)
                or _content_identity(source_now) != _content_identity(source_stat)
                or _identity(_snapshot(target)) != _identity(target_stat)):
            raise RuntimeError('sensor asset changed while creating hard link')
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def deduplicate_sensor_cache(episode_dir, *, consumers_stopped, normalize_png=False):
    """Share identical source/cache files after all episode consumers exit.

    The caller owns process-lifecycle proof and persists the returned receipt.
    This function never deletes a path or follows symlinks. File errors are
    reported without failing acquisition. Estimated reclaimed blocks are not a
    filesystem free-space measurement. ``normalize_png`` must remain false when
    immutable receipts depend on the cache's encoded PNG hash.
    """
    if consumers_stopped is not True:
        raise ValueError('sensor deduplication requires stopped consumers')
    if type(normalize_png) is not bool:
        raise ValueError('normalize_png must be a Boolean')
    root = Path(episode_dir).absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError('episode root must be an existing directory without symlinks')
    root = root.resolve()
    receipt = dict(schema='activebench_sensor_storage_dedup_v1',
        episode_dir=str(root), consumers_stopped=True, normalize_png=normalize_png,
        files_linked=0, exact_byte_files_linked=0, png_pixel_files_linked=0,
        already_linked_files=0, unshared_files=0, cross_filesystem_files=0,
        skipped_symlinks=0, estimated_reclaimed_bytes=0, changes=[], errors=[])
    def failure(path, error):
        receipt['errors'].append(dict(path=str(path), error=str(error)))
    sources = _files(root/'stream', {'.png', '.npy'}, receipt)
    caches = []
    for parent in (root, root/'method', root/'runtime_worker'):
        if parent.is_symlink():
            receipt['skipped_symlinks'] += 1
            continue
        for role in ('host', 'worker'):
            caches.extend(_files(parent/('ros-sensors-' + role), {'.png', '.npy'}, receipt))
    by_size, source_inodes, pixel_sources = {}, set(), {}
    for path in sources:
        try:
            value = _snapshot(path)
            source_inodes.add((value.st_dev, value.st_ino))
            by_size.setdefault((path.suffix, value.st_size), []).append(path)
        except OSError as error:
            failure(path, error)
    exact_sources, hashed_sizes = {}, set()
    pixel_sources_built = False
    for target in caches:
        try:
            target_stat = _snapshot(target)
            if (target_stat.st_dev, target_stat.st_ino) in source_inodes:
                receipt['already_linked_files'] += 1
                continue
            target_digest = _sha(target, target_stat)
            match = None
            size_key = (target.suffix, target_stat.st_size)
            if size_key not in hashed_sizes:
                hashed_sizes.add(size_key)
                for source in by_size.get(size_key, []):
                    try:
                        source_stat = _snapshot(source)
                        digest = _sha(source, source_stat)
                        exact_sources.setdefault((*size_key, digest), []).append(
                            (source, _content_identity(source_stat)))
                    except (OSError, ValueError, RuntimeError) as error:
                        failure(source, error)
            for source, content_identity in exact_sources.get((*size_key, target_digest), []):
                source_stat = _snapshot(source)
                if _content_identity(source_stat) != content_identity:
                    raise RuntimeError('source content changed after indexing')
                match = (source, source_stat, target_digest, False)
                break
            if match is None and normalize_png and target.suffix == '.png':
                pixels = _pixels(target, target_stat)
                if pixels is not None:
                    # Build this catalog lazily; no image decoding in default mode.
                    if not pixel_sources_built:
                        pixel_sources_built = True
                        for source in sources:
                            if source.suffix != '.png':
                                continue
                            source_stat = _snapshot(source)
                            source_pixels = _pixels(source, source_stat)
                            if source_pixels is not None:
                                signature = (source_pixels[0], hashlib.sha256(source_pixels[1]).digest())
                                pixel_sources.setdefault(signature, []).append(source)
                    signature = (pixels[0], hashlib.sha256(pixels[1]).digest())
                    for source in pixel_sources.get(signature, []):
                        source_stat = _snapshot(source)
                        if _pixels(source, source_stat) == pixels:
                            match = (source, source_stat, _sha(source, source_stat), True)
                            break
            if match is None:
                receipt['unshared_files'] += 1
                continue
            source, source_stat, source_digest, pixel_match = match
            if source_stat.st_dev != target_stat.st_dev:
                receipt['cross_filesystem_files'] += 1
                continue
            _link(source, target, source_stat, target_stat)
            receipt['files_linked'] += 1
            receipt['png_pixel_files_linked' if pixel_match else 'exact_byte_files_linked'] += 1
            if target_stat.st_nlink == 1:
                receipt['estimated_reclaimed_bytes'] += target_stat.st_blocks * 512
            receipt['changes'].append(dict(path=str(target), canonical_path=str(source),
                kind='rgb' if target.suffix == '.png' else 'depth', old_sha256=target_digest,
                new_sha256=source_digest, encoded_bytes_changed=target_digest != source_digest))
        except (OSError, ValueError, RuntimeError) as error:
            failure(target, error)
    return receipt
