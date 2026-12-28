"""The extension campaign (configs/campaign/extension.yaml: interior_0637, skokloster-castle) flies under the default
campaign's protocol.

The two added scenes have their own campaign document because every compiled episode carries the digest of its whole
document: adding scenes to configs/campaign/default.yaml would change the identity of the four scenes' flown cells.
What must not differ between the two documents is the protocol: schema, methods, seed, budget, embodiment, camera
and runtime settings. A scene belongs to exactly one document (scripts/install_scenes.py campaign_of)."""
import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / 'configs/campaign/default.yaml'
EXTENSION = ROOT / 'configs/campaign/extension.yaml'
SCENES = ('interior_0637', 'skokloster-castle')


def _documents():
    if not EXTENSION.is_file():
        pytest.skip('configs/campaign/extension.yaml is not in this checkout')
    return yaml.safe_load(DEFAULT.read_text()), yaml.safe_load(EXTENSION.read_text())


def test_extension_document_holds_the_two_added_scenes_and_no_machine_paths():
    _, extension = _documents()
    assert [scene['id'] for scene in extension['scenes']] == list(SCENES)
    assert all(scene['enabled'] for scene in extension['scenes'])
    text = EXTENSION.read_text()
    assert '/home/' not in text and '/media/' not in text


def test_extension_protocol_equals_the_default_campaign():
    default, extension = _documents()
    for key in ('schema', 'seed', 'trajectory_seed', 'budget_seconds'):
        assert extension[key] == default[key], key
    # extension.yaml keeps the paper's bytes (its sha256 is part of the protocol), whose roster names the reference
    # method by its registry key of then; the method declares it as a former name (method_packages.current_name)
    from activebench.method_packages import current_name
    assert [current_name(name) for name in extension['methods']] == [current_name(name) for name in default['methods']]
    reference = default['scenes'][0]
    for scene in extension['scenes']:
        episode = {k: v for k, v in scene['config']['episode'].items() if k != 'collision_config'}
        assert episode == {k: v for k, v in reference['config']['episode'].items() if k != 'collision_config'}
        assert scene['constraints'] == reference['constraints']
        for key in ('motion', 'imu'):
            assert scene['config'][key] == reference['config'][key], key
        for key in ('width', 'height', 'hfov', 'enable_physics'):
            assert scene['config']['habitat'][key] == reference['config']['habitat'][key], key
        collision = scene['config']['episode']['collision_config']
        assert collision['proxy_path'].startswith('${ACTIVEBENCH_ROOT}/scenes/%s/collision/' % scene['id'])
        assert (collision['body_radius_m'], collision['contact_margin_m']) == (0.15, 0.005)


def test_extension_scenes_carry_prepared_evaluation_cameras_and_nested_levels():
    _, extension = _documents()
    for scene in extension['scenes']:
        uniform, regional = scene['evaluation']['uniform'], scene['evaluation']['regional']
        assert len(uniform['points']) == uniform['count'] == 24
        assert regional['views'] and 'measurement' in regional
        profiles = scene['difficulty_profiles']
        assert not profiles['d0']['humans'] and not profiles['d0']['distractors']
        for lower, upper in (('d1', 'd2'), ('d2', 'd3')):
            for group in ('humans', 'distractors'):
                # exact inherited prefixes; editor_provenance only records how the editor copied an actor
                def spec(actor):
                    return {key: value for key, value in actor.items() if key != 'editor_provenance'}
                above = {actor['name']: spec(actor) for actor in profiles[upper][group]}
                for actor in profiles[lower][group]:
                    assert above.get(actor['name']) == spec(actor), (scene['id'], lower, actor['name'])
        counts = [len(profiles[level]['humans']) for level in ('d1', 'd2', 'd3')]
        assert counts[0] >= 1 and counts[1] >= 2 and counts[2] >= 3
    gs = next(scene for scene in extension['scenes'] if scene['id'] == 'interior_0637')
    assert 'workspace_aabb' in gs['config']['habitat'] and 'coverage_shell_aabb' in gs['evaluation']


def test_each_scene_belongs_to_one_campaign_document():
    spec = importlib.util.spec_from_file_location('install_scenes', ROOT / 'scripts/install_scenes.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.SCENES == module.DEFAULT_SCENES + module.EXTENSION_SCENES == module.DEFAULT_SCENES + SCENES
    for scene in module.DEFAULT_SCENES:
        assert module.campaign_of(scene) == DEFAULT
    for scene in module.EXTENSION_SCENES:
        assert module.campaign_of(scene) == EXTENSION
    assert set(module.NOTES) == set(module.SCENES)
