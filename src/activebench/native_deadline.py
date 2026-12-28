"""Immutable exports of completed native operations, with charged deadline validation."""
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np

from activebench.entry_tables import table as entry_table

# Entries whose native map is the online Gaussian map of the released ActiveGS loop driven step by step (the
# released distribution has none: its ActiveGS entry runs the native loop, see _primitive_model).
ONLINE_MAP_ENTRIES = entry_table('native_deadline.online_map_entries', ())

SCHEMA = 'native_completed_operation_snapshot_v1'
LIMIT = 2 * 1024 ** 3


def _time(value):
    return type(value) in (int, float) and np.isfinite(value)


def _hash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _json(path, data):
    temporary = path.with_suffix('.tmp')
    with temporary.open('x') as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.rename(path)


def _path(root, relative):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError('unsafe artifact path')
    result = root / p
    if any(part.is_symlink() for part in [result, *result.parents]):
        raise ValueError('symlink artifact path')
    if not result.resolve().is_relative_to(root.resolve()) or not result.is_file():
        raise ValueError('artifact missing or outside root')
    return result


def _primitive_model(method_name, receipt):
    """Bind native dimensionality to an external method identity and receipt."""
    if method_name in ('activegs-native-loop-v1', 'trace-blackbox-v1'):
        canonical = 'activegs' if method_name.startswith('activegs') else 'trace'
        if (receipt.get('kind') != 'gaussians' or receipt.get('method') != canonical or
                receipt.get('model') != 'native_mapper_run_public_map_getters' or
                receipt.get('native_loop') is not True):
            raise ValueError('black-box native surfel representation identity mismatch')
        return 'activegs_surfel_2d_v1'
    if method_name in ONLINE_MAP_ENTRIES:
        if (receipt.get('kind') != 'gaussians' or receipt.get('method') != 'activegs' or
                receipt.get('model') != 'released_online_gaussian_map'):
            raise ValueError('ActiveGS native representation identity mismatch')
        return 'activegs_surfel_2d_v1'
    if method_name == 'trace':
        # TRACE's mapping/gaussian_map.py keeps ActiveGS's surfel primitives unchanged (two scales, raw RGB).
        if (receipt.get('kind') != 'gaussians' or receipt.get('method') != 'trace' or
                receipt.get('model') != 'released_online_2dgs_map'):
            raise ValueError('TRACE native representation identity mismatch')
        return 'activegs_surfel_2d_v1'
    if receipt.get('kind') == 'points':
        return 'points_v1'
    if receipt.get('kind') == 'gaussians':
        return 'gaussian_3d_v1'
    raise ValueError('unknown native primitive kind')


def publish_snapshot(agent, directory, *, revision, request, method_name,
                     deadline_monotonic_s, clock=time.monotonic):
    """Call only the existing exporter, on its method owner after an operation."""
    event = dict(status='unavailable', revision=revision, request=request,
                 method_name=method_name, schema=SCHEMA)
    try:
        request = json.loads(json.dumps(request, allow_nan=False))
        event['request'] = request
        info = agent.info()
        kind = info.get('native_reconstruction') if isinstance(info, dict) else info.native_reconstruction
        if kind is None or not callable(getattr(agent, 'export_reconstruction', None)):
            return dict(event, reason='native exporter unavailable')
        if type(revision) is not int or revision < 0:
            raise ValueError('invalid revision')
        begin = clock()
        if not _time(begin) or not _time(deadline_monotonic_s):
            raise ValueError('invalid deadline or export timestamp')
        if begin >= deadline_monotonic_s:
            return dict(event, status='unavailable', reason='export request reached owner after deadline')
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        target = root / f'snapshot-{revision:012d}'
        target.mkdir(exist_ok=False)
        agent.export_reconstruction(target)
        end = clock()
        if not _time(end) or end < begin:
            raise ValueError('invalid export completion timestamp')
        native = _path(target, 'native.json')
        receipt = json.loads(native.read_text())
        if receipt.get('kind') != kind:
            raise ValueError('native kind differs from method declaration')
        envelope = dict(schema=SCHEMA, revision=revision, request=request,
                        method_name=method_name, export_begin_monotonic_s=begin,
                        export_end_monotonic_s=end, deadline_monotonic_s=deadline_monotonic_s,
                        native_artifact='native.json', native_sha256=_hash(native),
                        primitive_model=_primitive_model(method_name, receipt))
        _json(target / 'snapshot.json', envelope)
        return dict(event, status='published', envelope_path=str((target / 'snapshot.json').relative_to(root)),
                    envelope=str((target / 'snapshot.json').relative_to(root)),
                    sha256=_hash(target / 'snapshot.json'))
    except Exception as exc:
        return dict(event, status='error', reason=f'{type(exc).__name__}: {exc}')


def _arrays(path, kind, count, limit, *, primitive_model):
    # Expanded archive limit bounds resident arrays; finite checks also allocate
    # temporary boolean masks (up to one array size), plus decompressor overhead.
    if path.stat().st_size > limit:
        raise ValueError('artifact exceeds size limit')
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) > 32 or sum(i.file_size for i in members) > limit:
            raise ValueError('archive exceeds expanded size limit')
        if len({i.filename for i in members}) != len(members):
            raise ValueError('duplicate archive members')
    with np.load(path, allow_pickle=False) as arrays:
        data = {key: arrays[key] for key in arrays.files}
    if any(not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all() for a in data.values()):
        raise ValueError('non-numeric or non-finite native arrays')
    xyz = data['centers' if kind == 'gaussians' else 'points']
    n = len(xyz)
    if n == 0 or xyz.shape != (n, 3) or type(count) is not int or count != n:
        raise ValueError('empty or malformed native geometry')
    if kind == 'points':
        if 'colors' in data and data['colors'].shape != (n, 3):
            raise ValueError('invalid point colors shape')
        return
    for key, shape in [('scales', (n, 3)), ('quats_wxyz', (n, 4)),
                       ('opacities', (n,)), ('colors', (n, 3)), ('sh0', (n, 1, 3))]:
        if data[key].shape != shape:
            raise ValueError(f'invalid {key} shape')
    if primitive_model == 'activegs_surfel_2d_v1':
        if not ((data['scales'][:, :2] > 0).all() and (data['scales'][:, 2] == 0).all()):
            raise ValueError('invalid ActiveGS surfel scales')
    elif primitive_model != 'gaussian_3d_v1' or not (data['scales'] > 0).all():
        raise ValueError('nonpositive scales or invalid Gaussian primitive model')
    if not np.allclose(np.linalg.norm(data['quats_wxyz'], axis=1), 1, atol=1e-3):
        raise ValueError('invalid quaternion')
    if not ((data['opacities'] >= 0) & (data['opacities'] <= 1)).all():
        raise ValueError('invalid opacity')
    degree = data['sh_degree']
    if degree.shape != () or not np.issubdtype(degree.dtype, np.integer) or degree.item() not in range(4):
        raise ValueError('invalid SH degree')
    if data.get('sh_rest', np.empty((n, 0, 3))).shape != (n, (int(degree) + 1) ** 2 - 1, 3):
        raise ValueError('invalid SH shape')


def validate_snapshot(publication, root, *, deadline_monotonic_s, expected_request,
                      expected_method, previous_revision, used_paths,
                      received_monotonic_s, clock=time.monotonic, max_artifact_bytes=LIMIT):
    """Validate outside transport/mailbox locks; completion time counts in eligibility."""
    result = dict(publication)
    try:
        revision = publication.get('revision')
        if (publication.get('schema') != SCHEMA or
                publication.get('status') not in ('published', 'unavailable', 'error') or
                publication.get('request') != expected_request or
                publication.get('method_name') != expected_method or
                type(revision) is not int or revision < 0 or
                (previous_revision is not None and revision <= previous_revision)):
            raise ValueError('invalid publication identity, revision or status')
        if not _time(deadline_monotonic_s) or not _time(received_monotonic_s):
            raise ValueError('invalid deadline or received timestamp')
        if publication['status'] != 'published':
            now = clock()
            if not _time(now) or now < received_monotonic_s:
                raise ValueError('invalid validation timestamp')
            return dict(result, validated_monotonic_s=now,
                        received_monotonic_s=received_monotonic_s)
        root = Path(root)
        if publication.get('envelope_path', publication.get('envelope')) != publication.get('envelope'):
            raise ValueError('envelope path alias mismatch')
        envelope_path = _path(root, publication['envelope'])
        canonical = str(envelope_path.resolve())
        if canonical in used_paths or publication['envelope'] in used_paths:
            raise ValueError('reused snapshot path')
        if envelope_path.stat().st_size > 1024 * 1024 or _hash(envelope_path) != publication['sha256']:
            raise ValueError('envelope size or hash mismatch')
        e = json.loads(envelope_path.read_text())
        revision = e['revision']
        if type(revision) is not int or revision < 0 or (previous_revision is not None and revision <= previous_revision):
            raise ValueError('reused or invalid revision')
        if any(e.get(k) != v for k, v in [('schema', SCHEMA), ('request', expected_request), ('method_name', expected_method), ('revision', publication['revision']), ('deadline_monotonic_s', deadline_monotonic_s)]):
            raise ValueError('envelope identity mismatch')
        if publication.get('request') != expected_request or publication.get('method_name') != expected_method:
            raise ValueError('publication identity mismatch')
        native = _path(envelope_path.parent, e['native_artifact'])
        if native.stat().st_size > 1024 * 1024 or _hash(native) != e['native_sha256']:
            raise ValueError('native receipt hash mismatch')
        r = json.loads(native.read_text())
        if (r.get('schema_version') != 1 or r.get('kind') not in ('gaussians', 'points') or
                r.get('coordinate_frame') != 'benchmark_world_y_up_meters' or
                r.get('source') != 'method_native' or r.get('additional_training') is not False):
            raise ValueError('invalid native contract')
        artifact = _path(native.parent, r['artifact'])
        if artifact.stat().st_size > max_artifact_bytes:
            raise ValueError('artifact exceeds size limit')
        if _hash(artifact) != r['sha256']:
            raise ValueError('native array hash mismatch')
        primitive_model = _primitive_model(expected_method, r)
        if e.get('primitive_model') != primitive_model:
            raise ValueError('native primitive model declaration mismatch')
        _arrays(artifact, r['kind'], r['primitives'], max_artifact_bytes,
                primitive_model=primitive_model)
        now = clock()
        times = [e['export_begin_monotonic_s'], e['export_end_monotonic_s'], received_monotonic_s, now]
        if not all(_time(t) for t in times) or times != sorted(times):
            raise ValueError('invalid snapshot time ordering')
        eligible = all(t < deadline_monotonic_s for t in times)
        return dict(result, status='eligible' if eligible else 'ineligible',
                    reason='validated before deadline' if eligible else 'snapshot missed deadline',
                    validated_monotonic_s=now, received_monotonic_s=received_monotonic_s,
                    artifact=str(artifact.relative_to(root)), native=r, envelope_record=e)
    except Exception as exc:
        return dict(result, status='error', reason=f'{type(exc).__name__}: {exc}', validated_monotonic_s=clock())


def select_eligible(records, deadline, *, acquisition_stopped_monotonic_s=None):
    if not _time(deadline) or (acquisition_stopped_monotonic_s is not None
            and not _time(acquisition_stopped_monotonic_s)):
        raise ValueError('finite acquisition cutoff required')
    cutoff = min(deadline, acquisition_stopped_monotonic_s) if acquisition_stopped_monotonic_s is not None else deadline
    candidates = [r for r in records if r.get('status') == 'eligible' and
                  r.get('validated_monotonic_s', float('inf')) < cutoff]
    return max(candidates, key=lambda r: r['revision']) if candidates else dict(status='unavailable', reason='no native snapshot validated before acquisition ended')
