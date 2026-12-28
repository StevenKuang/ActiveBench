"""Editor navigation uses the same explicit metric asset as native Habitat."""
import json

import pytest

from campaign_editor.backends.activebench.worker import navigation_path


def test_metric_stage_uses_declared_navigation_instead_of_filename_guess(tmp_path):
    stage = tmp_path / 'room-metric.stage_config.json'
    nav = tmp_path / 'room-metric.navmesh'
    nav.write_bytes(b'explicit calibrated navigation')
    stage.write_text(json.dumps({'nav_asset': nav.name}))
    stage.with_suffix('.navmesh').write_bytes(b'wrong guessed navigation')
    assert navigation_path({'scene_path': str(stage)}) == nav


@pytest.mark.parametrize('value', ['', None, 'NONE'])
def test_explicitly_missing_navigation_never_reuses_old_sidecar(tmp_path, value):
    stage = tmp_path / 'room.stage_config.json'
    stage.write_text(json.dumps({'nav_asset': value}))
    stage.with_suffix('.navmesh').write_bytes(b'old navigation must not be used')
    assert navigation_path({'scene_path': str(stage)}) is None


def test_direct_legacy_mesh_and_gaussians_keep_their_existing_path_contract(tmp_path):
    assert navigation_path({'scene_path': str(tmp_path / 'room.glb')}) == tmp_path / 'room.navmesh'
    assert navigation_path({'scene_path': str(tmp_path / 'room.gs.ply')}) == tmp_path / 'room.navmesh'
