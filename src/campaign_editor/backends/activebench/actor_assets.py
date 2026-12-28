"""Resolve real occluder appearance assets without starting a simulator.

Only small JSON metadata, bounded GLB headers and file stats are read. Models
and textures remain in place; the editor core registers the returned paths as
opaque URLs. Human thumbnails use the original skinned GLB's rest pose, never
the URDF's debug/collision primitives or the trusted native motion pickle.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from campaign_editor.paths import expand
from .assets import _find_template, _frame, _gltf_resources, _identity, _json, _path


SCHEMA = 'campaign_editor_actor_assets_v1'


def _json_identity(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _dataset(habitat):
    value = habitat.get('scene_dataset_config_file', 'default')
    if value in (None, '', 'default'):
        return {}, None
    path = _path(expand(value))
    if not path.is_file():
        raise FileNotFoundError(f'Actor dataset configuration is missing: {path}')
    return _json(path), path


def _object(spec, habitat):
    value = spec.get('object_template')
    if not isinstance(value, str) or not value:
        raise ValueError('Object preview requires a real object_template')
    dataset, dataset_path = _dataset(habitat)
    local = expand(value)  # portable ${VAR} template paths; registered handles stay literal
    direct = _path(local)
    if direct.is_file() and direct.suffix.lower() == '.json':
        template = direct
    elif dataset_path is not None:
        template = _find_template(local, dataset, dataset_path, 'objects')
    else:
        raise FileNotFoundError('Object template is missing or is an unregistered handle: ' + value)
    original = _json(template)
    attributes = dict(dataset.get('objects', {}).get('default_attributes', {}), **original)
    render = attributes.get('render_asset')
    if not isinstance(render, str) or not render:
        raise ValueError(f'Object template declares no real render_asset: {template}')
    model = _path(render, template.parent)
    # DynamicScene._spawn_distractors replaces the template scale vector when
    # an actor override is present; multiplying it would change native size.
    if spec.get('scale') is not None:
        scale = spec['scale']
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            raise ValueError('Object preview scale must be finite and positive')
        attributes['scale'] = [float(scale)] * 3
    matrix, up, front = _frame(attributes, model, stage=False)
    metadata = dict(template=_json_identity(template))
    if dataset_path is not None:
        metadata['dataset'] = _json_identity(dataset_path)
    return model, matrix.tolist(), dict(up=up, front=front), metadata, attributes, str(
        spec.get('label') or template.name.removesuffix('.object_config.json'))


def _human(spec):
    value = spec.get('asset')
    if not isinstance(value, str) or not value:
        raise ValueError('Human preview requires a real articulated asset path')
    urdf = _path(expand(value))
    if not urdf.is_file():
        raise FileNotFoundError(f'Human articulated asset is missing: {urdf}')
    template = urdf.with_suffix('.ao_config.json')
    if not template.is_file():
        raise FileNotFoundError(f'Human appearance configuration is missing: {template}')
    attributes = _json(template)
    render = attributes.get('render_asset')
    if not isinstance(render, str) or not render:
        raise ValueError(f'Human configuration declares no real render_asset: {template}')
    model = _path(render, template.parent)
    # These are original render assets, already containing their glTF root
    # conversion and skeleton/bind transforms. Do not apply the stage GLB frame.
    from activebench.humans import validate_uniform_scale
    scale = validate_uniform_scale(spec.get('uniform_scale', 1.))
    matrix = [[scale, 0., 0., 0.], [0., scale, 0., 0.],
              [0., 0., scale, 0.], [0., 0., 0., 1.]]
    metadata = dict(template=_json_identity(template), articulated_asset=_identity(urdf))
    return model, matrix, dict(up=[0, 1, 0], front=[0, 0, -1]), metadata, attributes, str(
        spec.get('label') or spec.get('appearance') or urdf.stem)


def actor_assets(project, scene_id, kind, spec):
    """Return one native actor's real appearance plus its rest-frame metadata.

    ``spec`` is an unmodified native preset selected by the caller. Cache keys
    deliberately exclude names, trajectories and human gait/envelope fields.
    Errors remain explicit; unsupported or missing assets never become proxies.
    """
    scene = next((scene for scene in project.get('scenes', []) if scene.get('id') == scene_id), None)
    if scene is None:
        raise ValueError('unknown scene')
    if kind not in ('object', 'human'):
        raise ValueError('Actor preview kind must be object or human')
    if not isinstance(spec, dict):
        raise ValueError('Actor preview requires a native actor specification')
    spec = copy.deepcopy(spec)
    if kind == 'object':
        model, matrix, axes, metadata, attributes, label = _object(spec, scene['config']['habitat'])
    else:
        model, matrix, axes, metadata, attributes, label = _human(spec)
    if not model.is_file():
        raise FileNotFoundError(f'Actor appearance asset is missing: {model}')
    suffix = model.suffix.lower()
    if suffix not in ('.glb', '.gltf'):
        raise ValueError(f'Actor preview does not support the real render asset type: {suffix or model.name}')
    assets, diagnostics = {'model_url': str(model)}, []
    resources = _gltf_resources(model, assets, '', diagnostics)
    resource_sources = {uri: _identity(Path(assets[key])) for uri, key in resources.items()}
    model_identity = _identity(model)
    # Human URDF geometry and motion never affect the static GLB appearance.
    appearance_metadata = {key: value for key, value in metadata.items() if key != 'articulated_asset'}
    cache_source = dict(schema=SCHEMA, kind=kind, asset=model_identity,
        metadata=appearance_metadata, world_from_asset=matrix, resources=resource_sources)
    appearance_key = hashlib.sha256(json.dumps(cache_source, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    source = dict(asset=model_identity, **metadata, resource_sources=resource_sources,
                  appearance_metadata_sha256=hashlib.sha256(json.dumps(attributes, sort_keys=True,
                    separators=(',', ':'), allow_nan=False).encode()).hexdigest())
    return dict(schema=SCHEMA, kind=kind, label=label, appearance_key=appearance_key,
        file_type=suffix[1:], model_basename=model.name, bytes=model_identity['bytes'], world_from_asset=matrix,
        world_axes='habitat_y_up', authored_axes=axes, source=source,
        diagnostics=diagnostics, pose='asset rest pose', viewer_only=True,
        resource_assets=resources, _assets=assets)
