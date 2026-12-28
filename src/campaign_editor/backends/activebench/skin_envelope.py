"""CPU full-clip skin envelopes for trusted native human asset/motion pairs.

The result is an upright cylinder enclosing discrete gait vertices, not a
watertight solid volume, continuous animation proof, or scene collision test.
Original models, declared body bounds and campaign configurations are unchanged.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import json
from pathlib import Path
import struct
import threading
import xml.etree.ElementTree as ET

import numpy as np

from campaign_editor.paths import local_path
from .actor_assets import _human
from .actor_instances import _file_state, _trusted, human_gait
from .actor_library import _node_matrix

_CACHE = OrderedDict()
_LOCK = threading.RLock()
_CACHE_LIMIT = 24
_MAX_MODEL_BYTES = 64 * 1024 * 1024


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _skin(path):
    """Read the bounded, embedded one-skin representation of supported avatars."""
    path = Path(path)
    if path.suffix.lower() != '.glb' or path.stat().st_size > _MAX_MODEL_BYTES:
        raise ValueError('Skin envelope requires a self-contained GLB within 64 MiB')
    raw = path.read_bytes()
    if len(raw) < 28 or struct.unpack_from('<4sII', raw) != (b'glTF', 2, len(raw)):
        raise ValueError('Skin envelope requires a complete GLB 2 header')
    chunks, cursor = [], 12
    while cursor < len(raw):
        if cursor + 8 > len(raw):
            raise ValueError('Truncated skin GLB chunk')
        size, kind = struct.unpack_from('<II', raw, cursor)
        cursor += 8
        if cursor + size > len(raw):
            raise ValueError('Skin GLB chunk exceeds file bounds')
        chunks.append((kind, raw[cursor:cursor + size]))
        cursor += size
    if [kind for kind, _ in chunks] != [0x4E4F534A, 0x004E4942]:
        raise ValueError('Skin envelope requires embedded JSON and BIN chunks')
    document, blob = json.loads(chunks[0][1]), chunks[1][1]
    buffers = document.get('buffers', [])
    if (document.get('extensionsRequired') or len(buffers) != 1 or 'uri' in buffers[0]
            or type(buffers[0].get('byteLength')) is not int
            or not 0 < buffers[0]['byteLength'] <= len(blob)):
        raise ValueError('Unsupported skin GLB buffers or required extension')

    def accessor(index, expected, components):
        a = document['accessors'][index]
        count = a.get('count')
        if (a.get('sparse') or a.get('normalized', False) or a.get('type') != expected
                or a.get('componentType') not in components or type(count) is not int
                or not 0 < count <= 100000):
            raise ValueError('Unsupported or unbounded skin accessor')
        view = document['bufferViews'][a['bufferView']]
        if view.get('buffer', 0) != 0:
            raise ValueError('Skin accessor must use the embedded buffer')
        dtype = np.dtype({5126: '<f4', 5121: 'u1', 5123: '<u2'}[a['componentType']])
        width = {'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[expected]
        stride = view.get('byteStride', width * dtype.itemsize)
        offset = a.get('byteOffset', 0)
        begin = view.get('byteOffset', 0)
        length = view.get('byteLength')
        if (any(type(v) is not int or v < 0 for v in (stride, offset, begin, length))
                or stride < width * dtype.itemsize
                or offset + (count - 1) * stride + width * dtype.itemsize > length
                or begin + length > buffers[0]['byteLength']):
            raise ValueError('Skin accessor exceeds its embedded buffer view')
        result = np.ndarray((count, width), dtype=dtype, buffer=blob,
                            offset=begin + offset, strides=(stride, dtype.itemsize)).copy()
        if not np.isfinite(result).all():
            raise ValueError('Skin accessor contains nonfinite values')
        return result

    nodes = document.get('nodes', [])
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 10000:
        raise ValueError('Skin envelope requires bounded GLB nodes')
    meshes = [(i, node) for i, node in enumerate(nodes) if 'mesh' in node]
    if len(meshes) != 1 or len(document.get('skins', [])) != 1:
        raise ValueError('Skin envelope requires exactly one skinned mesh')
    mesh_index, mesh_node = meshes[0]
    primitives = document['meshes'][mesh_node['mesh']]['primitives']
    if (mesh_node.get('skin') != 0 or len(primitives) != 1 or primitives[0].get('targets')
            or primitives[0].get('mode', 4) != 4
            or set(primitives[0]['attributes']) - {'POSITION', 'NORMAL', 'TEXCOORD_0', 'JOINTS_0', 'WEIGHTS_0'}):
        raise ValueError('Unsupported skin mesh primitive or additional influences')
    parents = {}
    for i, node in enumerate(nodes):
        for child in node.get('children', []):
            if type(child) is not int or not 0 <= child < len(nodes) or child in parents:
                raise ValueError('Skin GLB has invalid or multiple parents')
            parents[child] = i
    world, visited, current = np.eye(4), set(), mesh_index
    while True:
        if current in visited:
            raise ValueError('Cyclic skin GLB hierarchy')
        visited.add(current)
        world = _node_matrix(nodes[current]) @ world
        if current not in parents:
            break
        current = parents[current]
    from activebench.web_humans import _rotation
    if not np.allclose(_rotation('x', -np.pi / 2) @ world, np.eye(4), atol=1e-6, rtol=0):
        raise ValueError('Skin GLB lacks the qualified native asset-frame cancellation')
    attributes = primitives[0]['attributes']
    position = accessor(attributes['POSITION'], 'VEC3', {5126}).astype(float)
    joints = accessor(attributes['JOINTS_0'], 'VEC4', {5121, 5123})
    weights = accessor(attributes['WEIGHTS_0'], 'VEC4', {5126}).astype(float)
    skin = document['skins'][0]
    inverse_bind = accessor(skin['inverseBindMatrices'], 'MAT4', {5126}).reshape(-1, 4, 4).transpose(0, 2, 1)
    names = [nodes[index].get('name') for index in skin['joints']]
    if (not 1 <= len(names) <= 512 or len(names) != len(inverse_bind) or len(set(names)) != len(names)
            or any(not isinstance(name, str) or not name for name in names)
            or joints.shape != (len(position), 4) or weights.shape != joints.shape
            or np.any(joints >= len(names)) or np.any(weights < 0)
            or not np.allclose(weights.sum(axis=1), 1., atol=1e-5, rtol=0)):
        raise ValueError('Skin joint bindings, indices or weights are invalid')
    return np.column_stack((position, np.ones(len(position)))), joints, weights, inverse_bind, names


def measure_human_envelope(actor, *, trusted_humans=()):
    """Measure every skin vertex in every trusted discrete native gait frame.

    ``trusted_humans`` is the server catalog, never a list constructed from an
    untrusted request. Route, name and live gait phase do not affect a full-clip
    envelope. Asset quartet, scale, root height and complete grounding do.
    Coordinates are Habitat Y-up, floor=(0,0,0), native heading=0.
    """
    _trusted(actor, trusted_humans)  # Always gate before cache lookup or pickle.
    model = _human(actor)[0]
    paths = [local_path(actor['asset']).resolve(),
             local_path(actor['asset']).resolve().with_suffix('.ao_config.json'),
             model.resolve(), local_path(actor['motion']).resolve()]
    state = _file_state(paths)
    parameters = dict(uniform_scale=actor.get('uniform_scale', 1.), root_height=actor.get('root_height', .9),
                      grounding=copy.deepcopy(actor.get('grounding')))
    source_text = json.dumps(parameters, sort_keys=True, separators=(',', ':'), allow_nan=False)
    key = (state, source_text)
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return copy.deepcopy(_CACHE[key])
        gait = human_gait(actor, trusted_humans)
        position, joints, weights, inverse_bind, names = _skin(model)
        skeleton = ET.parse(paths[0]).getroot()
        if any(link.find('inertial') is not None for link in skeleton.findall('link')):
            raise ValueError('Skin envelope does not support URDF inertial frames')
        native_joints = skeleton.findall('joint')
        root_name = gait['root_bone']
        if set(names) - {'root'} != {root_name, *gait['bone_names']}:
            raise ValueError('Skin and native URDF bone names differ')
        parents = [joint.find('parent').get('link') for joint in native_joints]
        if [joint.find('child').get('link') for joint in native_joints] != gait['bone_names']:
            raise ValueError('Skin envelope requires native URDF joint ordering')
        roots = np.asarray(gait['roots'], float).reshape(-1, 4, 4)
        rotations = np.asarray(gait['joints'], float)
        if len(roots) != 130:
            raise ValueError('Full-clip skin envelope requires the supported 130-frame gait')
        minimum, maximum, radius = np.full(3, np.inf), np.full(3, -np.inf), 0.
        for frame, root in enumerate(roots):
            links = {root_name: root}
            for i, (parent, child) in enumerate(zip(parents, gait['bone_names'])):
                if parent not in links or child in links:
                    raise ValueError('Skin envelope requires a rooted, topologically ordered skeleton')
                transform = _node_matrix(dict(translation=gait['bone_positions'][i], rotation=rotations[frame, i]))
                links[child] = links[parent] @ transform
            matrices = np.stack([links[name] @ inverse_bind[i] if name in links else root
                                 for i, name in enumerate(names)])
            vertices = np.zeros_like(position)
            for influence in range(4):
                vertices += weights[:, influence, None] * np.einsum('nij,nj->ni', matrices[joints[:, influence]], position)
            vertices = vertices[:, :3]
            if not np.isfinite(vertices).all():
                raise ValueError('Native-formula skin vertices are nonfinite')
            minimum, maximum = np.minimum(minimum, vertices.min(0)), np.maximum(maximum, vertices.max(0))
            radius = max(radius, float(np.linalg.norm(vertices[:, [0, 2]], axis=1).max()))
        asset_hashes = {str(path): _hash(path) for path in paths}
        if _file_state(paths) != state:
            raise ValueError('Skin assets changed during measurement')
        height = float(maximum[1] - minimum[1])
        if radius <= 0 or height <= 0:
            raise ValueError('Skin envelope must have positive radius and height')
        result = dict(schema='campaign_editor_full_gait_skin_cylinder_v1', radius_m=radius,
            floor_offset_m=float(minimum[1]), height_m=height,
            minimum_y_m=float(minimum[1]), maximum_y_m=float(maximum[1]),
            bounds_xyz_m=[minimum.tolist(), maximum.tolist()], frame_count=len(roots), vertex_count=len(position),
            source=dict(asset_hashes=asset_hashes, parameters=parameters, module_sha256=_hash(__file__),
                axes='Habitat Y-up, floor=(0,0,0), native heading=0',
                scope='All mesh vertices in all 130 discrete native-formula FK/LBS frames; model-derived upright cylinder, not watertight solid volume, interpolated-motion proof or scene collision certification.'))
        _CACHE[key] = result
        while len(_CACHE) > _CACHE_LIMIT:
            _CACHE.popitem(last=False)
        return copy.deepcopy(result)
