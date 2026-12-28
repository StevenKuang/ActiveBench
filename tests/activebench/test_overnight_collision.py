"""CPU-only opt-in collision catalog freezing; historical configs stay unchanged."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from activebench import overnight_campaign as overnight
from activebench.collision import SCHEMA
from activebench.configuration import file_digest


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    import activebench.realtime_campaign
    monkeypatch.setattr(activebench.realtime_campaign, 'source_identity', lambda: {'source': 'frozen'})
    archive = tmp_path/'archive'
    catalog = {}
    for scene, version in overnight.SCENES.items():
        asset = tmp_path/(scene + '.glb')
        asset.write_bytes(('static-scene-' + scene).encode())
        for condition in ('d0', 'dyn'):
            folder = archive/'configs/bench'/('campaign_' + version)
            folder.mkdir(parents=True, exist_ok=True)
            config = dict(habitat=dict(scene_path=str(asset), width=640, height=480,
                          hfov=75.1781789379499), start_pose=[1., 1., 1., 168. if version == 'v6' else .4, 0.],
                          campaign=dict(scene=scene, difficulty=condition, protocol='historical'),
                          episode=dict(collision='navmesh' if version == 'v5' else 'none'),
                          distractors=[], humans=[])
            (folder/(scene + '__' + condition + '__s0.yaml')).write_text(yaml.safe_dump(config))
        proxy = tmp_path/(scene + '.npz')
        source = dict(scene_path=str(asset), scene_sha256=file_digest(asset),
                      scene_files={str(asset): file_digest(asset)}, clean_static_gt=True,
                      dynamic_actors_removed=True)
        recipe = dict(qualified_for_runtime=True, unknown_blocked=True,
                      body_radius_m=.15, contact_margin_m=.005)
        np.savez_compressed(proxy, schema=SCHEMA, origin=np.zeros(3), voxel_size=.05,
                            states=np.ones((40, 40, 40), dtype=np.uint8),
                            source=json.dumps(source), proxyrecipe=json.dumps(recipe))
        catalog[scene] = dict(proxy_path=str(proxy), proxy_sha256=file_digest(proxy),
                              body_radius_m=.15, contact_margin_m=.005)
    path = tmp_path/'catalog.json'
    path.write_text(json.dumps(catalog))
    return archive, catalog, path


def freeze(root, archive, catalog=None):
    return overnight.freeze_inputs(root, archive=archive, offline_backend='raum-native',
                                   collision_proxies=catalog)


def rewrite_proxy(entry, *, source_changes=None, recipe_changes=None):
    path = Path(entry['proxy_path'])
    with np.load(path, allow_pickle=False) as arrays:
        data = {key: arrays[key] for key in arrays.files}
    for key, changes in [('source', source_changes), ('proxyrecipe', recipe_changes)]:
        if changes:
            value = json.loads(str(data[key]))
            value.update(changes)
            data[key] = json.dumps(value)
    np.savez_compressed(path, **data)
    entry['proxy_sha256'] = file_digest(path)


def test_complete_catalog_freezes_new_protocol_and_revalidates(tmp_path, inputs):
    archive, catalog, path = inputs
    root = tmp_path/'run'
    recipe = freeze(root, archive, path)
    assert recipe['collision_proxy_catalog']['content'] == catalog
    assert recipe['collision_proxy_catalog']['sha256'] == file_digest(path)
    assert recipe['collision_protocol']['native_planner_state_unmodified'] is True
    assert 'not asserted' in recipe['collision_protocol']['partial_endpoint_feedback']
    assert len(recipe['configs']) == 8 and recipe['denominator'] == 56
    for item in recipe['configs']:
        config = yaml.safe_load(Path(item['config']).read_text())
        assert config['episode']['collision'] == 'swept3d_v1'
        assert config['episode']['collision_config'] == catalog[item['scene']]
        assert config['campaign']['protocol'] == 'overnight-ros-common-offline-swept3d-v1'
    overnight.validate_frozen(root, recipe)
    path.write_text(json.dumps(catalog, indent=2))
    with pytest.raises(ValueError, match='catalog changed'):
        overnight.validate_frozen(root, recipe)


def test_legacy_default_preserves_collision_and_has_no_new_recipe_fields(tmp_path, inputs):
    archive, _, _ = inputs
    root = tmp_path/'legacy'
    recipe = freeze(root, archive)
    assert 'collision_proxy_catalog' not in recipe and 'collision_protocol' not in recipe
    for item in recipe['configs']:
        config = yaml.safe_load(Path(item['config']).read_text())
        expected = 'navmesh' if overnight.SCENES[item['scene']] == 'v5' else 'none'
        assert config['episode']['collision'] == expected
        assert 'collision_config' not in config['episode']
        assert config['campaign']['protocol'] == 'overnight-ros-common-offline-v1'
    overnight.validate_frozen(root, recipe)


def test_missing_scene_rejected(tmp_path, inputs):
    archive, catalog, _ = inputs
    del catalog['apartment_1']
    with pytest.raises(ValueError, match='all four'):
        freeze(tmp_path/'incomplete', archive, catalog)


def test_proxy_tamper_after_freeze_rejected(tmp_path, inputs):
    archive, catalog, _ = inputs
    root = tmp_path/'run'
    recipe = freeze(root, archive, catalog)
    proxy = Path(catalog['apartment_1']['proxy_path'])
    proxy.write_bytes(proxy.read_bytes() + b'mutation')
    with pytest.raises(ValueError, match='proxy hash mismatch'):
        overnight.validate_frozen(root, recipe)


@pytest.mark.parametrize('source_changes,recipe_changes', [
    (dict(clean_static_gt=False), None),
    (dict(dynamic_actors_removed=False), None),
    (None, dict(qualified_for_runtime=False)),
    (None, dict(unknown_blocked=False)),
    (dict(scene_sha256='a'*64), None),
    (dict(scene_files={}), None),
])
def test_unqualified_or_wrong_scene_proxy_rejected(tmp_path, inputs, source_changes, recipe_changes):
    archive, catalog, _ = inputs
    rewrite_proxy(catalog['apartment_1'], source_changes=source_changes, recipe_changes=recipe_changes)
    with pytest.raises(ValueError):
        freeze(tmp_path/'bad', archive, catalog)


def test_scene_file_drift_after_freeze_rejected(tmp_path, inputs):
    archive, catalog, _ = inputs
    root = tmp_path/'run'
    recipe = freeze(root, archive, catalog)
    (tmp_path/'apartment_1.glb').write_bytes(b'different scene')
    with pytest.raises(ValueError, match='scene identity mismatch'):
        overnight.validate_frozen(root, recipe)


def test_catalog_dimensions_and_extra_fields_are_rejected(tmp_path, inputs):
    archive, catalog, _ = inputs
    for changes in [dict(body_radius_m=.1), dict(contact_margin_m=0), dict(extra='undeclared')]:
        changed = copy.deepcopy(catalog)
        changed['apartment_1'].update(changes)
        with pytest.raises(ValueError):
            freeze(tmp_path/('bad-' + next(iter(changes))), archive, changed)
