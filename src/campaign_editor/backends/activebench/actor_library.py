"""Discover installed actor assets and group appearance without changing presets.

The editor library is a presentation index over immutable native specifications.
Existing presets retain their exact order and fields. Discovery references local
assets; it never downloads models, opens Habitat or changes a scene document.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import struct

import numpy as np

from campaign_editor.paths import expand, local_path
from .assets import _frame, _gltf_resources, _json, _path


HUMAN_SOURCE = 'https://huggingface.co/datasets/ai-habitat/habitat_humanoids'
HUMAN_REVISION = '79cd237f3cd009f1119ebedf0e7f0eff5f6581d7'
REPLICA_SOURCE = 'https://huggingface.co/datasets/ai-habitat/ReplicaCAD_dataset'
JSON_LIMIT = 16 * 1024 * 1024


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_gltf_metadata(path):
    """Read the bounded JSON portion only, retaining all authored node transforms."""
    path = Path(path)
    if path.suffix.lower() == '.gltf':
        value = _json(path)
    elif path.suffix.lower() == '.glb':
        with path.open('rb') as stream:
            header = stream.read(20)
            if len(header) != 20:
                raise ValueError('GLB header is incomplete')
            magic, version, total, length, chunk = struct.unpack('<4sIIII', header)
            if (magic != b'glTF' or version != 2 or total != path.stat().st_size or
                    chunk != 0x4E4F534A or length > JSON_LIMIT or length > total - 20):
                raise ValueError('GLB requires a bounded glTF 2 JSON chunk')
            raw = stream.read(length)
            if len(raw) != length:
                raise ValueError('GLB JSON chunk is incomplete')
            value = json.loads(raw)
    else:
        raise ValueError('Actor library supports original GLB/glTF render assets only')
    if not isinstance(value, dict) or value.get('asset', {}).get('version') != '2.0':
        raise ValueError('Actor library requires glTF 2 metadata')
    return value


def _vector(value, size, label):
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(label + ' must be a finite vector')
    return array


def _node_matrix(node):
    if 'matrix' in node:
        if set(node) & {'translation', 'rotation', 'scale'}:
            raise ValueError('glTF node must use matrix or TRS, not both')
        result = _vector(node['matrix'], 16, 'node matrix').reshape(4, 4).T
        if not np.allclose(result[3], [0, 0, 0, 1], atol=1e-12, rtol=0):
            raise ValueError('glTF node matrix must be affine')
        return result
    position = _vector(node.get('translation', [0, 0, 0]), 3, 'node translation')
    scale = _vector(node.get('scale', [1, 1, 1]), 3, 'node scale')
    x, y, z, w = _vector(node.get('rotation', [0, 0, 0, 1]), 4, 'node quaternion')
    if not np.isclose(x*x + y*y + z*z + w*w, 1., atol=1e-5):
        raise ValueError('glTF node quaternion must be normalized')
    rotation = np.asarray([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                           [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                           [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation @ np.diag(scale), position
    return result


def object_local_bounds(model, attributes):
    """Merged active static POSITION accessor AABBs in native object axes."""
    model = Path(model)
    gltf = read_gltf_metadata(model)
    if gltf.get('animations'):
        raise ValueError('Animated object nodes require independently qualified bounds')
    nodes, meshes, accessors = (gltf.get(key, []) for key in ('nodes', 'meshes', 'accessors'))
    scenes = gltf.get('scenes', [])
    selected = gltf.get('scene', 0)
    if (not isinstance(scenes, list) or type(selected) is not int or not 0 <= selected < len(scenes) or
            not isinstance(nodes, list) or len(nodes) > 10000):
        raise ValueError('Object glTF requires an explicit active scene hierarchy')
    roots = scenes[selected].get('nodes', [])
    if not isinstance(roots, list) or not roots:
        raise ValueError('Object active scene has no nodes')
    frame, _, _ = _frame(attributes, model, stage=False)
    lower, upper = np.full(3, math.inf), np.full(3, -math.inf)
    visited = 0

    def visit(index, parent, ancestors):
        nonlocal lower, upper, visited
        if type(index) is not int or not 0 <= index < len(nodes) or index in ancestors:
            raise ValueError('Object glTF contains an invalid or cyclic node hierarchy')
        visited += 1
        if visited > 100000:
            raise ValueError('Object node expansion exceeds the bounded library limit')
        node = nodes[index]
        if not isinstance(node, dict):
            raise ValueError('Object glTF node must be an object')
        world = parent @ _node_matrix(node)
        if 'mesh' in node:
            mesh_index = node['mesh']
            if type(mesh_index) is not int or not 0 <= mesh_index < len(meshes) or 'skin' in node:
                raise ValueError('Object bounds require a valid static, unskinned mesh')
            primitives = meshes[mesh_index].get('primitives', [])
            if not primitives:
                raise ValueError('Object mesh has no primitives')
            for primitive in primitives:
                if primitive.get('targets'):
                    raise ValueError('Object morph targets require independently qualified bounds')
                accessor_index = primitive.get('attributes', {}).get('POSITION')
                if type(accessor_index) is not int or not 0 <= accessor_index < len(accessors):
                    raise ValueError('Object POSITION accessor is missing')
                accessor = accessors[accessor_index]
                if (accessor.get('type') != 'VEC3' or 'min' not in accessor or 'max' not in accessor or
                        type(accessor.get('count')) is not int or accessor['count'] <= 0):
                    raise ValueError('Object POSITION accessor requires declared VEC3 bounds')
                lo, hi = (_vector(accessor[key], 3, 'POSITION bounds') for key in ('min', 'max'))
                if np.any(hi < lo):
                    raise ValueError('Object POSITION bounds are inverted')
                corners = np.asarray([list(corner) + [1.] for corner in itertools.product(*zip(lo, hi))])
                transformed = corners @ world.T
                if not np.isfinite(transformed).all():
                    raise ValueError('Object transformed bounds are nonfinite')
                lower = np.minimum(lower, transformed[:, :3].min(axis=0))
                upper = np.maximum(upper, transformed[:, :3].max(axis=0))
        children = node.get('children', [])
        if not isinstance(children, list):
            raise ValueError('Object glTF children must be a list')
        for child in children:
            visit(child, world, ancestors | {index})

    for root in roots:
        visit(root, frame, set())
    if not np.isfinite([lower, upper]).all():
        raise ValueError('Object active scene provides no finite mesh bounds')
    return lower, upper


def object_origin_diameter(model, attributes):
    """Twice the transformed-accessor AABB corner radius about native origin."""
    lower, upper = object_local_bounds(model, attributes)
    maximum = float(np.linalg.norm(np.maximum(np.abs(lower), np.abs(upper))))
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError('Object active scene provides no positive mesh bounds')
    # Accessor metadata and native float32 transforms can differ by a few ulps.
    # Round outward, without changing the underlying mesh or actor scale.
    return float(np.nextafter(2 * maximum * (1 + 4 * np.finfo(np.float32).eps), math.inf))


def _roots(dataset_roots, presets, include_standard_roots):
    values = [Path(value).expanduser() for value in dataset_roots]
    for group, field in (('objects', 'object_template'), ('humans', 'asset')):
        for spec in presets[group]:
            value = spec.get(field)
            try:
                path = local_path(value) if isinstance(value, str) else None
            except ValueError:  # unresolved variable: no local root to offer
                path = None
            if path is not None and path.is_file():
                path = path.resolve()
                values.extend(list(path.parents)[:4])
    for value in os.environ.get('ACTIVEBENCH_HUMAN_ASSETS', '').split(os.pathsep):
        if value:
            values.append(Path(value).expanduser())
    if include_standard_roots:
        # The portable data root of tracked campaigns (docs/DEPLOYMENT.md), then the historical locations.
        values.append(local_path('${ACTIVEBENCH_DATA}/assets/habitat_humanoids'))
        values.append(Path('/media') / Path.home().name / 'Data/activebench/assets/habitat_humanoids')
        values.append(Path.home() / '.local/share/activebench/assets/habitat_humanoids')
    return list(dict.fromkeys(path.resolve() for path in values))


def _object_roots(roots):
    found = []
    for root in roots:
        for candidate in (root, root / 'replica_cad', root / 'versioned_data/replica_cad_dataset',
                          root / 'data/replica_cad', root / 'data/versioned_data/replica_cad_dataset'):
            if (candidate / 'configs/objects').is_dir():
                found.append(candidate.resolve())
    return list(dict.fromkeys(found))


def _human_roots(roots):
    found = []
    for root in roots:
        for candidate in (root, root / 'habitat_humanoids', root / 'assets/habitat_humanoids',
                          root / 'data/habitat_humanoids', root / 'data/assets/habitat_humanoids'):
            if (candidate / 'source.json').is_file():
                found.append(candidate.resolve())
    return list(dict.fromkeys(found))


def _diagnostic(diagnostics, path, error):
    diagnostics.append(dict(path=str(path), error='Actor library: ' + str(error)))


def _default_route():
    return dict(type='waypoint_patrol', waypoints=[[0., 0., 0.], [1.5, 0., 0.]],
                speed=.35, mode='pingpong', phase=0., face_motion=True)


def _discover_objects(roots, diagnostics):
    result = []
    for root in _object_roots(roots):
        dataset_path = root / 'replicaCAD.scene_dataset_config.json'
        try:
            defaults = _json(dataset_path).get('objects', {}).get('default_attributes', {}) if dataset_path.is_file() else {}
        except (OSError, ValueError, TypeError, AttributeError) as error:
            _diagnostic(diagnostics, dataset_path, error)
            continue
        paths = sorted((root / 'configs/objects').glob('*.object_config.json'))
        if len(paths) > 10000:
            _diagnostic(diagnostics, root, 'more than 10000 object templates')
            continue
        for template in paths:
            try:
                attributes = dict(defaults, **_json(template))
                model = _path(attributes['render_asset'], template.parent)
                if not model.is_file():
                    raise ValueError('object render asset is missing')
                _gltf_resources(model, {}, '', [])
                if np.any(_vector(attributes.get('COM', [0, 0, 0]), 3, 'object COM')):
                    raise ValueError('nonzero object COM requires independently qualified native bounds')
                collision = attributes.get('collision_asset')
                # ReplicaCAD's explicit collision bindings are mesh files. A
                # primitive handle in unrelated imports is not a file failure.
                if collision and Path(collision).suffix and not _path(collision, template.parent).is_file():
                    raise ValueError('declared object collision asset is missing')
                diameter = object_origin_diameter(model, attributes)
                result.append(dict(name=template.name.removesuffix('.object_config.json'),
                    object_template=str(template), object_diag_m=diameter, trajectory=_default_route()))
            except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, struct.error) as error:
                _diagnostic(diagnostics, template, error)
    return result


def _discover_humans(roots, diagnostics):
    result = []
    for root in _human_roots(roots):
        try:
            manifest = _json(root / 'source.json')
            if (not isinstance(manifest.get('source'), str) or
                    manifest['source'].rstrip('/') != HUMAN_SOURCE or manifest.get('revision') != HUMAN_REVISION or
                    not isinstance(manifest.get('files'), dict)):
                raise ValueError('human source is not the trusted pinned official revision')
            envelopes_path = root / 'editor_envelopes.json'
            if not envelopes_path.is_file():
                raise ValueError('new human presets need editor_envelopes.json from native gait qualification')
            envelopes = _json(envelopes_path)
            if (envelopes.get('schema') != 'campaign_editor_human_envelopes_v1' or
                    envelopes.get('source_revision') != HUMAN_REVISION or
                    not isinstance(envelopes.get('entries'), dict)):
                raise ValueError('human envelope receipt has an unsupported schema/source revision')
        except (OSError, ValueError, TypeError) as error:
            _diagnostic(diagnostics, root, error)
            continue
        for folder in sorted(root.iterdir()):
            name = folder.name
            if not folder.is_dir() or not re.fullmatch(r'(female|male|neutral)_[0-3]', name):
                continue
            try:
                urdf = folder / (name + '.urdf')
                config = folder / (name + '.ao_config.json')
                motion = folder / (name + '_motion_data_smplx.pkl')
                attributes = _json(config)
                model = _path(attributes['render_asset'], folder)
                required = (urdf, config, model, motion)
                actual = {}
                for path in required:
                    relative = str(path.relative_to(root))
                    expected = manifest.get('files', {}).get(relative)
                    if not isinstance(expected, str) or _file_hash(path) != expected:
                        raise ValueError('human asset is missing or differs from the pinned source manifest: ' + relative)
                    actual[str(path.resolve())] = expected
                entry = envelopes['entries'].get(name)
                if (not isinstance(entry, dict) or not isinstance(entry.get('scope'), str) or not entry['scope'] or
                        not isinstance(entry.get('asset_hashes'), dict) or
                        any(entry['asset_hashes'].get(path) != sha for path, sha in actual.items())):
                    raise ValueError('human needs a matching native envelope entry for all four assets')
                dimensions = {key: entry.get(key) for key in ('body_radius', 'body_height', 'root_height')}
                if any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                       not math.isfinite(value) or value <= 0 for value in dimensions.values()):
                    raise ValueError('human native envelope dimensions must be positive and finite')
                result.append(dict(name=name, asset=str(urdf), motion=str(motion), appearance=name,
                    gait_phase=0., trajectory=_default_route(), **dimensions))
            except (OSError, ValueError, TypeError, KeyError) as error:
                _diagnostic(diagnostics, folder, error)
    return result


def _binding(kind, spec):
    if kind == 'object':
        template = _path(expand(spec['object_template']))
    else:
        template = _path(expand(spec['asset'])).with_suffix('.ao_config.json')
    attributes = _json(template)
    model = _path(attributes['render_asset'], template.parent)
    metadata = read_gltf_metadata(model)
    resources = {}
    uris = _gltf_resources(model, resources, '', [])
    material_binding = {key: metadata.get(key, []) for key in ('materials', 'textures', 'images', 'samplers')}
    material_binding['resources'] = {uri: resources[key] for uri, key in uris.items()}
    # Renderer overrides belong to the binding; scale and orientation belong to
    # selectable native variants of this same original material/model.
    material_binding['render_overrides'] = {key: attributes[key] for key in
        ('shader_type', 'force_flat_shading', 'requires_lighting') if key in attributes}
    used = {primitive.get('material') for mesh in metadata.get('meshes', [])
            for primitive in mesh.get('primitives', []) if 'material' in primitive}
    materials = metadata.get('materials', [])
    active = [materials[index] for index in used if type(index) is int and 0 <= index < len(materials)]
    if not used:
        active = materials
    textured = any(isinstance(material.get('pbrMetallicRoughness', {}).get('baseColorTexture'), dict)
                   for material in active)
    name = model.stem.removeprefix('frl_apartment_').replace('_', ' ')
    source = dict(name='Imported actor asset', url='')
    if kind == 'human' and re.fullmatch(r'(female|male|neutral)_[0-3]', model.stem):
        source = dict(name='Habitat Humanoids', url=HUMAN_SOURCE)
    elif model.name.startswith('frl_apartment_') and (template.parents[2] / 'replicaCAD.scene_dataset_config.json').is_file():
        source = dict(name='ReplicaCAD', url=REPLICA_SOURCE)
    elif 'test_assets' in model.parts:
        source = dict(name='HabitatGS test asset', url='https://github.com/zju3dv/habitat-gs')
    identity = dict(kind=kind, model=str(model), material_binding=material_binding)
    return identity, model, name[:1].upper() + name[1:], source, dict(textured=textured,
        label='Textured material' if textured else 'Solid material (no base-color texture)')


def _variant(spec):
    return {key: value for key, value in spec.items() if key not in ('name', 'trajectory')}


def _unresolved_binding(kind, spec):
    declared = str(spec.get('object_template' if kind == 'object' else 'asset', '<unresolved>'))
    path = Path(declared)
    label = path.name.removesuffix('.object_config.json').removesuffix('.urdf') or 'Imported actor'
    return (dict(kind=kind, unresolved_asset_binding=declared), path, label,
        dict(name='Imported actor asset', url=''),
        dict(textured=None, label='Material not indexed'))


def _summary(kind, spec):
    if kind == 'object':
        scale = spec.get('scale')
        text = 'Template scale' if scale is None else 'Scale %g' % scale
        if spec.get('object_diag_m') is not None:
            text += ' · origin bound diameter %.3g m' % spec['object_diag_m']
        return text
    text = 'Radius %.3g m · height %.3g m · pelvis %.3g m · gait phase %.3g' % (
        spec.get('body_radius', .3), spec.get('body_height', 1.8),
        spec.get('root_height', .9), spec.get('gait_phase', 0.))
    if spec.get('uniform_scale', 1.) != 1.:
        text += ' · model scale %g' % spec['uniform_scale']
    return text


def extend_actor_library(presets, dataset_roots, diagnostics, *, include_standard_roots=True):
    """Append qualified discoveries; group UI appearances over every raw preset."""
    result = copy.deepcopy(presets)
    original_counts = {group: len(result[group]) for group in ('objects', 'humans')}
    roots = _roots(dataset_roots, result, include_standard_roots)
    for group, discoveries in (('objects', _discover_objects(roots, diagnostics)),
                               ('humans', _discover_humans(roots, diagnostics))):
        seen = {_digest(_variant(spec)) for spec in result[group]}
        for spec in discoveries:
            key = _digest(_variant(spec))
            if key not in seen:
                try:
                    _binding('object' if group == 'objects' else 'human', spec)
                except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, struct.error) as error:
                    _diagnostic(diagnostics, spec.get('object_template') or spec.get('asset'), error)
                else:
                    result[group].append(spec)
                    seen.add(key)
    library = dict(objects=[], humans=[])
    for group, kind in (('objects', 'object'), ('humans', 'human')):
        by_appearance, by_variant = {}, {}
        for index, spec in enumerate(result[group]):
            binding_diagnostics = []
            try:
                binding, model, label, source, material = _binding(kind, spec)
            except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, struct.error) as error:
                _diagnostic(diagnostics, spec.get('object_template') or spec.get('asset') or '<imported>', error)
                if index >= original_counts[group]:
                    continue
                # A missing/recoverable original binding must remain selectable
                # alongside the working library. Its explicit unresolved card
                # conveys no renderability or native qualification claim.
                binding, model, label, source, material = _unresolved_binding(kind, spec)
                binding_diagnostics = [str(error)]
            key = _digest(binding)
            if key not in by_appearance:
                item = dict(id=key, kind=kind, label=label, model_basename=model.name,
                    source=source, material=material, representative_index=index, variants=[],
                    preset_indices=[], diagnostics=binding_diagnostics)
                by_appearance[key] = item
                by_variant[key] = {}
                library[group].append(item)
            variant_key = _digest(_variant(spec))
            by_appearance[key]['preset_indices'].append(index)
            if variant_key not in by_variant[key]:
                variant = dict(id=variant_key, label=label, preset_index=index,
                    summary=_summary(kind, spec), aliases=[index], preset_indices=[index])
                by_variant[key][variant_key] = variant
                by_appearance[key]['variants'].append(variant)
            else:
                by_variant[key][variant_key]['aliases'].append(index)
                by_variant[key][variant_key]['preset_indices'].append(index)
    return result, library
