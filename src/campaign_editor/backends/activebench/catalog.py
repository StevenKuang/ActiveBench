"""Machine-local scene and actor inventory for the campaign editor.

Import supplied configs/campaigns first, then discover installed scenes using the
public dataset catalog and user-configurable simulator roots. No experiment
folder or research campaign is required to start the editor.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

from campaign_editor.backends.activebench.document import new_project, _scene_asset_key
from activebench.scene_datasets import load_scene_catalog, dataset_scenes
from activebench.configuration import digest, load_yaml


def _paths(value):
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [Path(value).expanduser()]
    return [Path(p).expanduser() for p in value]


def _read_config(path, diagnostics):
    try:
        payload = load_yaml(path)
        if isinstance(payload.get('habitat'), dict) and payload['habitat'].get('scene_path'):
            return payload
    except (ValueError, OSError, yaml.YAMLError) as exc:
        diagnostics.append(dict(path=str(path), error=str(exc)))
    return None


def _campaign_configs(root, diagnostics):
    """Read public manifests, keeping failed/unstarted cell configs in scope."""
    root = Path(root)
    payloads, files = [], []
    campaign_yaml = root / 'campaign.yaml'
    if campaign_yaml.is_file():
        try:
            recipe = yaml.safe_load(campaign_yaml.read_text())
            if isinstance(recipe, dict):
                for item in recipe.get('configs', []):
                    value = item.get('path') if isinstance(item, dict) else item
                    if value:
                        files.append(root / value)
        except (OSError, yaml.YAMLError) as exc:
            diagnostics.append(dict(path=str(campaign_yaml), error=str(exc)))
    for manifest in (root / 'campaign.json', root / 'results' / 'campaign.json'):
        if not manifest.is_file():
            continue
        try:
            import json
            recipe = json.loads(manifest.read_text())
            for cell in recipe.get('cells', []):
                if isinstance(cell.get('config'), dict):
                    payloads.append(cell['config'])
                elif cell.get('source_config'):
                    files.append(Path(cell['source_config']))
        except (OSError, ValueError, AttributeError) as exc:
            diagnostics.append(dict(path=str(manifest), error=str(exc)))
    for folder in (root / 'configs', root / 'cells', root / 'results' / 'cells'):
        if folder.is_dir():
            # The cells layout has exactly one episode.yaml per cell; recursive
            # traversal of episode payloads/assets is unnecessary.
            files.extend(folder.glob('*/episode.yaml') if folder.name == 'cells' else folder.rglob('*.yaml'))
    for path in sorted(set(files)):
        payload = _read_config(path, diagnostics)
        if payload is not None:
            payloads.append(payload)
    return payloads


def _default_roots():
    roots = []
    for value in os.environ.get('ACTIVEBENCH_DATA_ROOTS', '').split(os.pathsep):
        if value:
            roots.append(Path(value).expanduser())
    for name, variable in (('habitat-sim', 'HABITAT_SIM_ROOT'), ('habitat-gs', 'HABITAT_GS_ROOT')):
        roots.append(Path(os.environ.get(variable, str(Path.home() / 'Projects' / name))).expanduser() / 'data')
    return list(dict.fromkeys(roots))


def _starter(candidate):
    """Explicit editable defaults, with start/proxy validation still pending.

    collision stays 'none' only because a newly discovered scene has no frozen
    proxy yet: collision_requirements() marks it requires_prepare_collision and
    the editor's prepare_collision job switches the scene to swept3d_v1 with the
    new proxy. The realtime block states the 2026-11-06 platform defaults
    (asynchronous required-sensor writer, 32 jobs / 16 IO workers, 60 s grace)
    so an export does not depend on code defaults.
    """
    return dict(habitat=dict(scene_path=candidate['scene_path'],
                scene_dataset_config_file=candidate.get('scene_dataset_config_file', 'default'),
                width=640, height=480, hfov=90., enable_physics=True),
        campaign=dict(scene=candidate['name'], difficulty='d0', protocol='activebench-editor-ros-v1'),
        start_pose=[0., 1.5, 0., 0., 0.], seed=0, trajectory_seed=0,
        motion=dict(speed=.5, yaw_rate_deg=60., pitch_rate_deg=60., body_radius_m=.15),
        episode=dict(max_captures=100000, max_sim_time=300., capture_cost=0.,
            reconstruction_interval=.1, stream_observations=True, provide_depth=True,
            clock_mode='realtime_wall_v1', input_mode='minimal', collision='none',
            realtime=dict(scheduling='overlap', rgb_hz=10., imu_hz=100., control_hz=100.,
                          embodiment_policy='native_optional_v1', cleanup_grace_s=60.,
                          capture_persistence_policy='causal_required_async_sensor_v1',
                          sensor_writer_max_jobs=32, sensor_writer_io_workers=16)),
        editor_catalog=dict(dataset=candidate['dataset'], imported=False,
                            start_status='unvalidated_default; choose a real scene position'))


def _presets(configs):
    groups = dict(objects=[], humans=[])
    seen = dict(objects=set(), humans=set())
    for payload in configs:
        for source, target in (('distractors', 'objects'), ('humans', 'humans')):
            for actor in payload.get(source, []):
                value = copy.deepcopy(actor)
                # Keep full native spec fields so the GUI can really instantiate it.
                key = digest(value)
                if key not in seen[target]:
                    groups[target].append(value)
                    seen[target].add(key)
    return groups


def build_catalog(configs_dir=None, campaign_root=None, dataset_roots=None, catalog_path=None):
    """Return actual SceneDrafts, actor specs and an editable starter project."""
    diagnostics, configs = [], []
    for folder in _paths(configs_dir):
        paths = [folder] if folder.is_file() else sorted(folder.rglob('*.yaml')) + sorted(folder.rglob('*.yml'))
        for path in paths:
            value = _read_config(path, diagnostics)
            if value is not None:
                configs.append(value)
    for root in _paths(campaign_root):
        configs.extend(_campaign_configs(root, diagnostics))
    imported_count = len(configs)
    from activebench.resources import resource_path
    source = Path(catalog_path) if catalog_path else resource_path('configs/datasets.yaml')
    roots = _paths(dataset_roots) if dataset_roots is not None else _default_roots()
    imported_assets = {_scene_asset_key(p) for p in configs}
    explicit_assets = set(imported_assets)
    discovered = []
    if source.is_file():
        catalog = load_scene_catalog(source)
        for root in roots:
            for dataset, spec in catalog['datasets'].items():
                for candidate in dataset_scenes(catalog, dataset, root):
                    path = Path(candidate.scene_path)
                    installed = (Path(candidate.scene_dataset_config_file).is_file()
                                 if spec.get('scene_paths_are_handles') else path.is_file())
                    starter = _starter(candidate.as_dict())
                    key = _scene_asset_key(starter)
                    if installed and key not in imported_assets:
                        configs.append(starter)
                        imported_assets.add(key)
                        discovered.append(candidate.as_dict())
    # Exact duplicate imports are common when campaign.json and cells coexist.
    unique = list({digest(payload): payload for payload in configs}.values())
    project = new_project(unique)
    for scene in project['scenes']:
        # Discovered starts are placeholders, never selected campaign cells. A
        # saved project is loaded independently and keeps its explicit choices.
        scene['enabled'] = _scene_asset_key(scene['config']) in explicit_assets
    from .actor_library import extend_actor_library
    presets, actor_library = extend_actor_library(_presets(unique), roots, diagnostics,
        include_standard_roots=dataset_roots is None)
    return dict(scenes=copy.deepcopy(project['scenes']), presets=presets, actor_library=actor_library, project=project,
                datasets=discovered, diagnostics=diagnostics, imported_config_count=imported_count,
                dataset_roots=[str(p) for p in roots], catalog_path=str(source))


load_catalog = build_catalog
discover_catalog = build_catalog
