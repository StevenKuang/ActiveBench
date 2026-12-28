"""Discover viewer assets from declared Habitat configs without opening a simulator.

Large models are referenced in place. Only JSON metadata and bounded PLY headers
are read here; discovery must never copy or hash an entire scene model. Asset URLs
are assigned by the editor core, so paths remain internal to the backend boundary.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from urllib.parse import unquote, urlsplit

import numpy as np

from campaign_editor.paths import expand


_JSON_LIMIT = 16 * 1024 * 1024
_SUFFIXES = {'stages': '.stage_config.json', 'objects': '.object_config.json',
             'scene_instances': '.scene_instance.json'}


def _json(path):
    path = Path(path)
    if path.stat().st_size > _JSON_LIMIT:
        raise ValueError(f'Scene metadata exceeds 16 MiB: {path}')
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'Scene metadata must be an object: {path}')
    return value


def _path(value, root=None):
    # Literal path text, as Habitat reads it from dataset/template metadata. Project path values are
    # expanded first (campaign_editor.paths.expand); metadata is never variable-expanded.
    result = Path(str(value)).expanduser()
    return (root / result if root is not None and not result.is_absolute() else result).resolve()


def _identity(path):
    stat = path.stat()
    return dict(resolved_path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _type(path):
    name = path.name.lower()
    if name.endswith(('.gs.ply', '.3dgs.ply')):
        return 'gaussian', 'ply'
    if path.suffix.lower() == '.ply':
        with path.open('rb') as handle:
            header = handle.read(128 * 1024).split(b'end_header', 1)[0]
        gaussian = all(field in header for field in (b'f_dc_0', b'opacity', b'scale_0'))
        return ('gaussian' if gaussian else 'mesh'), 'ply'
    if path.suffix.lower() in ('.glb', '.gltf'):
        return 'mesh', path.suffix.lower()[1:]
    raise ValueError(f'Viewer does not support scene asset type: {path.suffix or path.name}')


def _metadata_candidates(dataset, config_path, group):
    """Search only paths declared by the Habitat dataset registration."""
    section = dataset.get(group, {})
    result = set()
    for extension, patterns in section.get('paths', {}).items():
        for pattern in patterns:
            expanded = _path(pattern, config_path.parent)
            # Habitat registration accepts both directories and path globs.
            import glob
            for match in glob.glob(str(expanded), recursive=True):
                candidate = Path(match)
                if candidate.is_dir():
                    result.update(candidate.rglob('*' + str(extension)))
                elif candidate.is_file():
                    result.add(candidate)
            if len(result) > 10000:
                raise ValueError('Dataset registration contains more than 10000 scene metadata files')
    return sorted(p for p in result if p.name.endswith(_SUFFIXES[group]))


def _find_template(handle, dataset, config_path, group):
    name = str(handle)
    direct = _path(name, config_path.parent)
    if direct.is_file() and direct.name.endswith(_SUFFIXES[group]):
        return direct
    suffix = _SUFFIXES[group]
    wanted = Path(name).name.removesuffix(suffix)
    matches = [p for p in _metadata_candidates(dataset, config_path, group)
               if p.name.removesuffix(suffix) == wanted]
    if len(matches) != 1:
        detail = 'not registered' if not matches else 'ambiguous'
        raise ValueError(f'Habitat {group} template {name!r} is {detail} in {config_path}')
    return matches[0]


def _frame(attributes, path, stage):
    # Habitat StageAttributesManager::setDefaultAssetNameBasedAttributes uses
    # Z-up/front +Y for .glb stages, Y-up/front -Z otherwise. Object templates
    # start with Y-up/front -Z regardless of filename. Dataset/template attrs
    # override these defaults. Keep the asset's own glTF node transforms intact.
    z_up = stage and path.suffix.lower() == '.glb'
    up = np.asarray(attributes.get('up', [0, 0, 1] if z_up else [0, 1, 0]), dtype=float)
    front = np.asarray(attributes.get('front', [0, 1, 0] if z_up else [0, 0, -1]), dtype=float)
    if (up.shape != (3,) or front.shape != (3,) or not np.isfinite([up, front]).all()
            or not np.isclose(np.linalg.norm(up), 1) or not np.isclose(np.linalg.norm(front), 1)
            or not np.isclose(np.dot(up, front), 0, atol=1e-7)):
        raise ValueError('Scene asset frame requires finite orthogonal unit up/front vectors')
    # Source basis columns map source right/up/back into canonical Habitat axes.
    rotation = np.stack([np.cross(front, up), up, -front], axis=1).T
    origin = np.asarray(attributes.get('origin', [0, 0, 0]), dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all() or np.any(origin):
        raise ValueError('Nonzero stage origins require simulator-derived appearance transforms')
    scale = np.asarray(attributes.get('scale', [1, 1, 1]), dtype=float)
    units = float(attributes.get('units_to_meters', 1))
    if (scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0)
            or not np.isfinite(units) or units <= 0):
        raise ValueError('Scene asset scale and units_to_meters must be finite and positive')
    matrix = np.eye(4)
    matrix[:3, :3] = rotation @ np.diag(scale * units)
    return matrix, up.tolist(), front.tolist()


def _quaternion_matrix(wxyz):
    q = np.asarray(wxyz, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError('Scene instance rotation must be a finite nonzero [w,x,y,z] quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _transform(matrix):
    scale = np.linalg.norm(matrix[:3, :3], axis=0)
    if np.any(scale <= 0):
        raise ValueError('Scene asset scale must be positive')
    rotation = matrix[:3, :3] / scale
    # Stable rotation-matrix -> quaternion conversion; matrix remains the exact
    # representation when nonuniform instance scales introduce a shear.
    values, vectors = np.linalg.eigh(np.array([
        [rotation[0, 0]-rotation[1, 1]-rotation[2, 2], rotation[1, 0]+rotation[0, 1], rotation[2, 0]+rotation[0, 2], rotation[2, 1]-rotation[1, 2]],
        [rotation[1, 0]+rotation[0, 1], rotation[1, 1]-rotation[0, 0]-rotation[2, 2], rotation[2, 1]+rotation[1, 2], rotation[0, 2]-rotation[2, 0]],
        [rotation[2, 0]+rotation[0, 2], rotation[2, 1]+rotation[1, 2], rotation[2, 2]-rotation[0, 0]-rotation[1, 1], rotation[1, 0]-rotation[0, 1]],
        [rotation[2, 1]-rotation[1, 2], rotation[0, 2]-rotation[2, 0], rotation[1, 0]-rotation[0, 1], np.trace(rotation)]]))
    quaternion = vectors[:, np.argmax(values)]
    if quaternion[3] < 0:
        quaternion = -quaternion
    return dict(position=matrix[:3, 3].tolist(), quaternion_xyzw=quaternion.tolist(), scale=scale.tolist())


def _gltf_resources(path, assets, prefix, diagnostics):
    suffix = path.suffix.lower()
    if suffix == '.gltf':
        metadata = _json(path)
    elif suffix == '.glb':
        with path.open('rb') as handle:
            header = handle.read(20)
            if len(header) != 20 or header[:4] != b'glTF':
                return {}
            length, chunk_type = struct.unpack('<II', header[12:20])
            if chunk_type != 0x4E4F534A or length > _JSON_LIMIT:
                raise ValueError('glTF JSON metadata chunk is missing or exceeds 16 MiB')
            metadata = json.loads(handle.read(length))
    else:
        return {}
    resources = {}
    for item in metadata.get('buffers', []) + metadata.get('images', []):
        uri = item.get('uri')
        if not uri or uri.startswith('data:') or uri in resources:
            continue
        parsed = urlsplit(uri)
        if parsed.scheme or parsed.netloc or Path(unquote(parsed.path)).is_absolute():
            raise ValueError(f'External glTF resource must be a local relative URI: {uri}')
        target = _path(unquote(parsed.path), path.parent)
        if not target.is_file():
            raise FileNotFoundError(f'External glTF resource is missing: {target}')
        key = f'{prefix}resource_{len(resources)}_url'
        assets[key] = str(target)
        resources[uri] = key
    return resources


def scene_assets(project, scene_id):
    """Return truthful original viewer assets and Habitat-world transforms."""
    scene = next((s for s in project['scenes'] if s['id'] == scene_id), None)
    if scene is None:
        raise ValueError('unknown scene')
    habitat = scene['config']['habitat']
    requested = str(habitat['scene_path'])
    config_value = str(habitat.get('scene_dataset_config_file', 'default'))
    # Portable ${VAR} project paths name local files only here; the result keeps the written text.
    local_requested = expand(requested)
    config_path = _path(expand(config_value)) if config_value != 'default' else None
    dataset = _json(config_path) if config_path else {}
    diagnostics, assets = [], {}
    direct = _path(local_requested)
    if not direct.is_file() and config_path:
        relative = _path(local_requested, config_path.parent)
        if relative.is_file():
            direct = relative
    attributes = dict(dataset.get('stages', {}).get('default_attributes', {}))
    instance_config = None
    stage_instance = {}
    template_path = None
    if direct.is_file() and direct.name.endswith('.scene_instance.json'):
        instance_path = direct
        instance_config = _json(instance_path)
    elif direct.is_file() and direct.name.endswith('.stage_config.json'):
        template_path = direct
        attributes.update(_json(template_path))
        path = _path(attributes['render_asset'], template_path.parent)
    elif direct.is_file():
        path = direct
        sidecar = path.with_suffix('.stage_config.json')
        if sidecar.is_file():
            template_path = sidecar
            attributes.update(_json(sidecar))
    else:
        if not config_path:
            raise FileNotFoundError(f'Scene asset does not exist and no dataset config resolves it: {requested}')
        try:
            instance_path = _find_template(local_requested, dataset, config_path, 'scene_instances')
        except ValueError as instance_error:
            try:
                template_path = _find_template(local_requested, dataset, config_path, 'stages')
            except ValueError:
                raise instance_error
            attributes.update(_json(template_path))
            path = _path(attributes['render_asset'], template_path.parent)
        else:
            instance_config = _json(instance_path)
    if instance_config is not None:
        if not config_path:
            raise ValueError('Scene instance files require their declared scene_dataset_config_file')
        stage_instance = instance_config.get('stage_instance', {})
        template_path = _find_template(stage_instance.get('template_name', ''), dataset, config_path, 'stages')
        attributes.update(_json(template_path))
        path = _path(attributes['render_asset'], template_path.parent)
    if not path.is_file():
        raise FileNotFoundError(f'Scene appearance asset is missing: {path}')
    kind, file_type = _type(path)
    matrix, up, front = _frame(attributes, path, stage=True)
    if stage_instance:
        matrix = _instance_matrix(stage_instance) @ matrix
    assets['scene_url'] = str(path)
    resources = _gltf_resources(path, assets, '', diagnostics)
    source = dict(scene_path=requested, scene_dataset_config_file=config_value, **_identity(path))
    if config_path:
        source['dataset_config_sha256'] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if template_path:
        source['stage_template_path'] = str(template_path)
    result = dict(scene_kind=kind, file_type=file_type, source=source, bytes=source['bytes'],
                  world_axes='habitat_y_up', authored_axes=dict(up=up, front=front),
                  world_from_asset=matrix.tolist(), transform=_transform(matrix),
                  viewer_only=True, diagnostics=diagnostics, _assets=assets,
                  resource_assets=resources, instances=[])
    if instance_config:
        source['scene_instance_path'] = str(instance_path)
        source['scene_instance_sha256'] = hashlib.sha256(instance_path.read_bytes()).hexdigest()
        _instances(instance_config, dataset, config_path, result)
    from .cutaway_framing import editing_frame
    result['editing_frame'] = editing_frame(scene)
    return result


def _instance_matrix(instance):
    matrix = np.eye(4)
    scale = np.asarray(instance.get('non_uniform_scale', [1, 1, 1]), dtype=float)
    scale = scale * float(instance.get('uniform_scale', 1))
    position = np.asarray(instance.get('translation', [0, 0, 0]), dtype=float)
    if (scale.shape != (3,) or position.shape != (3,) or not np.isfinite([scale, position]).all()
            or np.any(scale <= 0)):
        raise ValueError('Scene instance requires finite translation and positive scale')
    matrix[:3, :3] = _quaternion_matrix(instance.get('rotation', [1, 0, 0, 0])) @ np.diag(scale)
    matrix[:3, 3] = position
    return matrix


def _instances(instance_config, dataset, config_path, result):
    defaults = dataset.get('objects', {}).get('default_attributes', {})
    for i, instance in enumerate(instance_config.get('object_instances', [])):
        name = str(instance.get('template_name', ''))
        try:
            template = _find_template(name, dataset, config_path, 'objects')
            attributes = dict(defaults, **_json(template))
            if instance.get('is_instance_visible') is False or attributes.get('is_visible') is False:
                continue
            origin = instance.get('translation_origin', instance_config.get('translation_origin', 'asset_local'))
            if str(origin).lower() == 'com':
                # Reproducing COM-derived placement requires loaded mesh bounds
                # or the native physics manager; never substitute asset origin.
                raise ValueError('COM-origin placement requires simulator-derived geometry')
            path = _path(attributes['render_asset'], template.parent)
            if not path.is_file():
                raise FileNotFoundError(f'object render asset missing: {path}')
            kind, file_type = _type(path)
            frame, up, front = _frame(attributes, path, stage=False)
            matrix = _instance_matrix(instance) @ frame
            key = f'instance_{i}_url'
            result['_assets'][key] = str(path)
            resources = _gltf_resources(path, result['_assets'], f'instance_{i}_', result['diagnostics'])
            result['instances'].append(dict(id=f'object_{i}', name=name, asset_key=key,
                file_type=file_type, scene_kind=kind, transform=_transform(matrix),
                world_from_asset=matrix.tolist(), resource_assets=resources, source=_identity(path)))
        except (OSError, ValueError, KeyError) as exc:
            result['diagnostics'].append(f'Object {name!r} omitted: {exc}')
    articulated = instance_config.get('articulated_object_instances', [])
    if articulated:
        result['diagnostics'].append(f'{len(articulated)} articulated object instances require simulator-derived geometry')
    result['assembly_complete'] = not result['diagnostics']
