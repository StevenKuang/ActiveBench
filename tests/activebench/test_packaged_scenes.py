"""The packaged scenes (scenes/<scene>/episodes, docs/BENCHMARK.md) load through the platform's own loaders.

Portable paths (${ACTIVEBENCH_ROOT}/..., ${ACTIVEBENCH_DATA}/...) are expanded in values and in mapping keys: human
grounding receipts key their asset hashes by path, and an unexpanded key failed every grounded human at simulator
setup (2026-11-06 release verification, blocker B1)."""
import os
from pathlib import Path

import pytest

from activebench.configuration import expand_text, expand_values, load_yaml, root_defaults
from activebench.episode import EpisodeSpec
from activebench.humans import HumanSpec, validate_grounding_assets

ROOT = Path(__file__).resolve().parents[2]
EPISODES = sorted((ROOT / 'scenes').glob('*/episodes/*.yaml'))
SCENES = {'apartment_1': (1, 2, 4), 'interior_0007': (1, 3, 5), 'interior_0044': (1, 2, 6),
          'mp3d_17DRP5sb8fy': (1, 2, 3),
          # extension campaign (configs/campaign/extension.yaml), added 2026-11-11
          'interior_0637': (1, 2, 4), 'skokloster-castle': (1, 2, 3)}


def test_mapping_keys_and_root_defaults_expand(monkeypatch):
    monkeypatch.setenv('ACTIVEBENCH_DATA', '/data/ab')
    monkeypatch.delenv('HABITAT_SIM_ROOT', raising=False)
    value = expand_values({'${ACTIVEBENCH_DATA}/a.glb': 'sha', 'path': '${HABITAT_SIM_ROOT}/data/x.glb', 'n': 3})
    assert value == {'/data/ab/a.glb': 'sha', 'path': root_defaults()['HABITAT_SIM_ROOT'] + '/data/x.glb', 'n': 3}
    with pytest.raises(ValueError, match='unresolved environment variable'):
        expand_text('${ACTIVEBENCH_NO_SUCH_ROOT}/x')
    assert expand_text('plain') == 'plain'


def test_every_scene_and_difficulty_is_packaged():
    names = {path.stem for path in EPISODES}
    assert names == {'%s__d%d__s0' % (scene, d) for scene in SCENES for d in range(4)}


@pytest.mark.parametrize('path', EPISODES, ids=lambda p: p.stem)
def test_packaged_episode_loads_and_its_humans_ground(path):
    payload = load_yaml(path)
    text = path.read_text()
    assert '/home/' not in text and '/media/' not in text      # no machine paths, only ${VAR} roots
    spec = EpisodeSpec.from_dict(payload)
    scene, difficulty = path.stem.split('__')[:2]
    level = int(difficulty[1:])
    assert len(spec.scene.humans) == (0 if level == 0 else SCENES[scene][level - 1])
    for human in spec.scene.humans:
        if human.grounding is None:
            continue
        if not all(Path(p).is_file() for p in human.asset_files()):
            pytest.skip('humanoid assets not installed (scripts/install_scenes.py)')
        validate_grounding_assets(human)
    # A spec built from the raw file (keys and paths unexpanded) grounds the same way at validation.
    import yaml
    raw = [HumanSpec.from_dict(expand_values(dict(h, grounding=None)) | {'grounding': h.get('grounding')})
           for h in yaml.safe_load(text).get('humans', [])]
    for human in raw:
        if human.grounding is not None and all(Path(p).is_file() for p in human.asset_files()):
            validate_grounding_assets(human)
