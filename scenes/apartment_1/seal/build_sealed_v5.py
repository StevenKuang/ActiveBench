#!/usr/bin/env python3
"""Rebuild the sealed apartment_1 v5 stage from the public Habitat test-scene asset.

The sealed asset is the original ``apartment_1.glb`` (Habitat test scenes, sha256
c0b1314d...) with one appended root node ``void_seal``: two unlit, double-sided
primitives (walls/downward faces and floor-like faces) whose geometry is the
extruded seal mesh ``patch_mesh_v5.npz`` and whose textures are two tiles cut
from apartment_1's own texture atlas (``tile_1.png``, ``tile_11.png``). Original
JSON entries and binary bytes are kept; the binary chunk only grows.

This is the ``scene_tiles_v1`` / ``extrude_v1`` recipe of the builder the seal
was developed with, reduced to that one recipe and to numpy (no OpenCV). The
output must have sha256
c5a7fa4302dd116e8319b4cb0dcb318b4fb36103f3d038027fe6ca07ad5b92fb; the builder
refuses to write anything else. The navmesh is the original, unchanged.

Usage:
    python build_sealed_v5.py --original /path/apartment_1.glb --out /new/apartment_1.glb
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL_SHA256 = 'c0b1314d1b948170e4110d1cf1a001c54ef02788092d49586ad73591b871785e'
SEALED_SHA256 = 'c5a7fa4302dd116e8319b4cb0dcb318b4fb36103f3d038027fe6ca07ad5b92fb'
NAME = 'apartment_1_sealed_v5'
# Packaged patch inputs (exact bytes of the 2026-11-05 build inputs).
INPUTS = {
    'patch_mesh_v5.npz': 'd0de37d6dd61fb9439ce6f1df57b9709722b4d664ad92545101bd1ed67e13ecc',
    'tile_1.png': '5841216716ce773f2600a4e0a6200524a2bd683411eb82c127bbff8e4ccb62b8',
    'tile_11.png': 'ca85d51c0d7014157004d9614d400cf83b70740486ba80051488ba36feb298c2',
    'wall_tile.json': '26f1dbeaf8e033d1235bb9f4589e01150969386470613e9acaf607d8daa1c2b6',
}
# Habitat loads this Z-up glTF stage rotated to Y-up: Habitat (x, y, z) = glTF (x, z, -y).
# The patch mesh is in Habitat coordinates and is written with the inverse rotation.
HABITAT_TO_GLTF = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
MIRRORED_REPEAT = 33648
SCENE_FACTOR = [.64, .64, .64, 1.]  # apartment_1's own material baseColorFactor


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def _pad4(blob, fill=b'\x00'):
    return blob + fill * ((-len(blob)) % 4)


def _read_glb(data):
    magic, version, length = struct.unpack('<4sII', data[:12])
    if magic != b'glTF' or version != 2 or length != len(data):
        raise ValueError('not a glTF 2 binary')
    json_length, json_type = struct.unpack('<I4s', data[12:20])
    if json_type != b'JSON':
        raise ValueError('first GLB chunk is not JSON')
    gltf = json.loads(data[20:20 + json_length])
    offset = 20 + json_length
    bin_length, bin_type = struct.unpack('<I4s', data[offset:offset + 8])
    if bin_type != b'BIN\x00':
        raise ValueError('second GLB chunk is not BIN')
    return gltf, bytearray(data[offset + 8:offset + 8 + bin_length])


def _parts(inputs):
    """(name, triangle mask, PNG bytes, tile metres, description) per primitive."""
    mesh = np.load(inputs / 'patch_mesh_v5.npz')
    up = mesh['part'] == 1  # floor-like (upward-facing) triangles
    info = json.loads((inputs / 'wall_tile.json').read_text())
    size = {i: c['size'] for i, c in enumerate(info['candidates'])}
    parts = []
    for name, mask, index in (('wall', ~up, 1), ('floor', up, 11)):
        if mask.any():
            parts.append(('void_seal_' + name, mask, (inputs / ('tile_%d.png' % index)).read_bytes(),
                          size[index] * info['metres_per_texel'],
                          'apartment_1 atlas candidate %d (wall_tile.json), shading removed' % index))
    return mesh, parts


def build(original: Path, inputs: Path = HERE) -> bytes:
    data = Path(original).read_bytes()
    if hashlib.sha256(data).hexdigest() != ORIGINAL_SHA256:
        raise ValueError('original apartment_1.glb has an unexpected sha256 (need %s)' % ORIGINAL_SHA256)
    for name, expected in INPUTS.items():
        if sha256(inputs / name) != expected:
            raise ValueError('seal input changed: ' + name)
    mesh, parts = _parts(inputs)
    tri = mesh['triangles']
    gltf, binary = _read_glb(data)
    if len(gltf['buffers']) != 1 or gltf['buffers'][0]['byteLength'] > len(binary):
        raise ValueError('unexpected original buffer layout')
    binary = bytearray(_pad4(bytes(binary[:gltf['buffers'][0]['byteLength']])))

    def view(blob, target=None):
        nonlocal binary
        offset = len(binary)
        binary += _pad4(blob)
        entry = dict(buffer=0, byteOffset=offset, byteLength=len(blob))
        if target:
            entry['target'] = target
        gltf['bufferViews'].append(entry)
        return len(gltf['bufferViews']) - 1

    def accessor(array, kind, component, target, minmax=False):
        entry = dict(bufferView=view(array.tobytes(), target), componentType=component,
                     count=int(len(array) if array.ndim > 1 else array.size), type=kind)
        if minmax:
            entry['min'], entry['max'] = array.min(axis=0).tolist(), array.max(axis=0).tolist()
        gltf['accessors'].append(entry)
        return len(gltf['accessors']) - 1

    primitives = []
    for part, mask, png, tile_m, _ in parts:
        corners = tri[mask].reshape(-1)
        positions = mesh['vertices'][corners].astype(float)
        normals = mesh['normals'][corners].astype(float)
        uvs = (mesh['uv_m'][corners] / tile_m).astype(np.float32)
        indices = np.arange(len(corners), dtype=np.uint32)
        positions = (positions @ HABITAT_TO_GLTF.T).astype(np.float32)
        normals = (normals @ HABITAT_TO_GLTF.T).astype(np.float32)
        image_index = len(gltf['images'])
        gltf['images'].append(dict(bufferView=view(png), mimeType='image/png', name=NAME + '-' + part + '-texture'))
        gltf['samplers'].append(dict(magFilter=9729, minFilter=9987, wrapS=MIRRORED_REPEAT,
                                     wrapT=MIRRORED_REPEAT, name=part))
        gltf['textures'].append(dict(sampler=len(gltf['samplers']) - 1, source=image_index, name=part))
        gltf['materials'].append(dict(name=part, doubleSided=True, pbrMetallicRoughness=dict(
            baseColorFactor=SCENE_FACTOR, baseColorTexture=dict(index=len(gltf['textures']) - 1, texCoord=0),
            metallicFactor=0., roughnessFactor=1., extensions=dict(KHR_materials_unlit={}))))
        attributes = dict(POSITION=accessor(positions, 'VEC3', 5126, 34962, minmax=True),
                          NORMAL=accessor(normals, 'VEC3', 5126, 34962),
                          TEXCOORD_0=accessor(uvs, 'VEC2', 5126, 34962))
        primitives.append(dict(attributes=attributes, indices=accessor(indices, 'SCALAR', 5125, 34963),
                               material=len(gltf['materials']) - 1, mode=4))
    gltf['meshes'].append(dict(name='void_seal', primitives=primitives))
    gltf['nodes'].append(dict(name='void_seal', mesh=len(gltf['meshes']) - 1))
    gltf['scenes'][gltf.get('scene', 0)]['nodes'].append(len(gltf['nodes']) - 1)
    gltf['extensionsUsed'] = sorted(set(gltf.get('extensionsUsed', [])) | {'KHR_materials_unlit'})
    gltf['buffers'][0]['byteLength'] = len(binary)
    blob_json = _pad4(json.dumps(gltf, separators=(',', ':')).encode(), b' ')
    blob_bin = _pad4(bytes(binary))
    total = 12 + 8 + len(blob_json) + 8 + len(blob_bin)
    glb = (struct.pack('<4sII', b'glTF', 2, total) + struct.pack('<I4s', len(blob_json), b'JSON') + blob_json
           + struct.pack('<I4s', len(blob_bin), b'BIN\x00') + blob_bin)
    actual = hashlib.sha256(glb).hexdigest()
    if actual != SEALED_SHA256:
        raise ValueError('rebuilt sealed asset sha256 %s differs from %s' % (actual, SEALED_SHA256))
    return glb


def write_new(glb: bytes, out: Path) -> None:
    """Publish a complete new file atomically; never replace an existing path."""
    out = Path(out)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + out.name + '.', suffix='.tmp', dir=out.parent)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(glb)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, out)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--original', type=Path, required=True, help='original apartment_1.glb (sha256 c0b1314d...)')
    parser.add_argument('--out', type=Path, help='new output path (never overwritten); omit to only verify')
    args = parser.parse_args(argv)
    glb = build(args.original)
    if args.out:
        write_new(glb, args.out)
    print(json.dumps(dict(original=str(args.original), original_sha256=ORIGINAL_SHA256, output=str(args.out),
                          output_sha256=SEALED_SHA256, bytes=len(glb), verified=True)))


if __name__ == '__main__':
    main()
