"""Small metric wrappers referencing original GLB geometry and textures in place.

Habitat 0.3.3 does not apply stage scale to actual geometry. A glTF parent node
does affect rendering, collision and rebuilt navigation. Its external buffer is
the original GLB container; shifted buffer views address the original BIN bytes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
from urllib.parse import quote, unquote, urlsplit

SCHEMA = 'campaign_editor_metric_stage_v1'
_JSON_LIMIT = 16 * 1024 * 1024


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def _factor(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError('Metric scale must be a finite positive number')
    return float(value)


def _glb(path):
    size = path.stat().st_size
    with path.open('rb') as stream:
        header = stream.read(20)
        if len(header) != 20:
            raise ValueError('Metric wrapper requires a complete GLB header')
        magic, version, length, json_size, chunk_type = struct.unpack('<4s4I', header)
        if (magic != b'glTF' or version != 2 or length != size or
                chunk_type != 0x4E4F534A or json_size > _JSON_LIMIT):
            raise ValueError('Metric wrapper requires a bounded GLB 2 JSON chunk')
        metadata = json.loads(stream.read(json_size))
        chunk = stream.read(8)
        if len(chunk) != 8:
            raise ValueError('Metric wrapper requires an internal GLB BIN chunk')
        bin_size, bin_type = struct.unpack('<II', chunk)
        offset = stream.tell()
    if bin_type != 0x004E4942 or offset + bin_size != size:
        raise ValueError('Metric wrapper requires exactly one complete GLB BIN chunk')
    buffers = metadata.get('buffers', [])
    if (len(buffers) != 1 or 'uri' in buffers[0] or
            not 0 <= bin_size - buffers[0].get('byteLength', -1) <= 3):
        raise ValueError('Metric wrapper supports one internal GLB buffer only')
    # External resource rebasing is intentionally not guessed. The current
    # Castle asset stores every mesh and image in its original BIN chunk.
    if any('uri' in item for item in metadata.get('images', [])):
        raise ValueError('Metric wrapper requires embedded source images')
    if len(metadata.get('scenes', [])) != 1 or metadata.get('scene', 0) != 0:
        raise ValueError('Metric wrapper requires one explicit source scene')
    return metadata, offset, size


def _wrapper(source, wrapper, factor):
    metadata, bin_offset, size = _glb(source)
    result = copy.deepcopy(metadata)
    result['buffers'][0].update(uri=quote(Path(os.path.relpath(source, wrapper.parent)).as_posix(), safe='/.'),
                                byteLength=size)
    for view in result.get('bufferViews', []):
        if view.get('buffer', 0) != 0 or view.get('byteOffset', 0) + view['byteLength'] > metadata['buffers'][0]['byteLength']:
            raise ValueError('Source GLB buffer view is outside its declared buffer')
        view['byteOffset'] = view.get('byteOffset', 0) + bin_offset
    nodes = result.setdefault('nodes', [])
    roots = list(result['scenes'][0].get('nodes', []))
    if not roots or any(type(i) is not int or not 0 <= i < len(nodes) for i in roots):
        raise ValueError('Metric wrapper requires valid source root nodes')
    result['scenes'][0]['nodes'] = [len(nodes)]
    nodes.append(dict(name='campaign_editor_metric_root', scale=[factor] * 3, children=roots))
    return result


def _read(path):
    if path.stat().st_size > _JSON_LIMIT:
        raise ValueError('Metric wrapper metadata exceeds the document limit')
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError('Metric wrapper metadata must be an object')
    return value


def inspect_calibrated_stage(stage_path, expected_source_sha256=None):
    """Verify source bytes and the complete single-scale wrapper, not just tags."""
    stage_path = Path(stage_path).expanduser().resolve()
    stage = _read(stage_path)
    if (stage.get('up') != [0, 0, 1] or stage.get('front') != [0, 1, 0] or
            stage.get('scale') != [1, 1, 1] or stage.get('units_to_meters') != 1 or
            'nav_asset' not in stage or stage.get('render_asset') != stage.get('collision_asset')):
        raise ValueError('Calibrated stage requires explicit axes, identity units and no original navmesh')
    wrapper_path = (stage_path.parent / stage['render_asset']).resolve()
    metadata = _read(wrapper_path)
    try:
        uri = metadata['buffers'][0]['uri']
        parsed = urlsplit(uri)
        if parsed.scheme or parsed.netloc or Path(unquote(parsed.path)).is_absolute():
            raise ValueError('Metric source buffer must use a local relative URI')
        source = (wrapper_path.parent / unquote(parsed.path)).resolve()
        root = metadata['nodes'][metadata['scenes'][0]['nodes'][0]]
        factor = _factor(root['scale'][0])
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError('Incomplete metric wrapper') from exc
    if metadata != _wrapper(source, wrapper_path, factor):
        raise ValueError('Metric wrapper differs from the original GLB plus one scaled root')
    source_sha = _sha(source)
    if expected_source_sha256 is not None and source_sha != expected_source_sha256:
        raise ValueError('Metric source GLB identity changed')
    result = dict(schema=SCHEMA, stage_path=str(stage_path), stage_sha256=_sha(stage_path),
                wrapper_path=str(wrapper_path), wrapper_sha256=_sha(wrapper_path),
                source_path=str(source), source_sha256=source_sha,
                source_bytes=source.stat().st_size, meters_per_source_unit=factor)
    if stage['nav_asset']:
        # Navigation must be explicitly rebuilt beside this metric wrapper.
        # The original source's adjacent navmesh must never be inferred/reused.
        nav = (stage_path.parent / stage['nav_asset']).resolve()
        expected_nav = wrapper_path.with_suffix('.navmesh')
        if nav != expected_nav or nav == source.with_suffix('.navmesh') or not nav.is_file():
            raise ValueError('Calibrated stage requires no original navmesh; build its own metric navigation')
        result.update(navmesh_path=str(nav), navmesh_sha256=_sha(nav))
    return result


def create_calibrated_stage(source_path, directory, meters_per_source_unit, source_sha256):
    """Create two small immutable metadata files; never copy source payloads."""
    source = Path(source_path).expanduser().resolve()
    factor = _factor(meters_per_source_unit)
    if not isinstance(source_sha256, str) or not re.fullmatch('[0-9a-f]{64}', source_sha256):
        raise ValueError('Metric source SHA256 must be explicit')
    if _sha(source) != source_sha256:
        raise ValueError('Metric source GLB identity changed')
    directory = Path(directory).expanduser().resolve()
    wrapper_path = directory / (source.stem + '-metric.gltf')
    stage_path = directory / (source.stem + '-metric.stage_config.json')
    metadata = _wrapper(source, wrapper_path, factor)
    stage = dict(render_asset=wrapper_path.name, collision_asset=wrapper_path.name,
                 up=[0, 0, 1], front=[0, 1, 0], scale=[1, 1, 1], units_to_meters=1,
                 nav_asset='')
    expected = {wrapper_path: metadata, stage_path: stage}
    if stage_path.exists() and _read(stage_path).get('nav_asset'):
        binding = inspect_calibrated_stage(stage_path, source_sha256)
        if binding['meters_per_source_unit'] != factor:
            raise ValueError('Existing metric asset uses a different scale; preserved')
        return binding
    # Inspect every pre-existing destination before creating either file.
    for path, value in expected.items():
        if path.exists() and _read(path) != value:
            raise ValueError('Existing metric asset differs; preserved: ' + str(path))
    directory.mkdir(parents=True, exist_ok=True)
    for path, value in expected.items():
        if not path.exists():
            with path.open('x') as stream:
                json.dump(value, stream, indent=2, allow_nan=False)
                stream.write('\n')
    return inspect_calibrated_stage(stage_path, source_sha256)
