"""CPU-only shared-region scoring, without a renderer or reconstruction backend."""
import json

import numpy as np
import pytest

from activebench.eval import ghosts


def fixture(tmp_path, monkeypatch, *, masks='normal'):
    episode = tmp_path/'episode'
    episode.mkdir()
    np.save(episode/'depth.npy', np.ones((1, 2), dtype=np.float32))
    transforms = dict(w=2, h=1, fl_x=10., fl_y=10., cx=0., cy=0., frames=[
        dict(depth_path='depth.npy', transform_matrix=np.eye(4).tolist())])
    (episode/'transforms_stream.json').write_text(json.dumps(transforms))
    states = np.ones((30, 30, 30), dtype=np.uint8)
    states[25, 20, 20] = 0  # UNKNOWN, not background free space.
    states[20, 10, 10] = 2  # Occupied and its near-static exclusion.
    proxy = tmp_path/'proxy.npz'
    np.savez(proxy, states=states, origin=np.array([-1., -1., -2.]), voxel_size=.1,
        proxyrecipe=np.array(json.dumps(dict(report_group='mesh'))))
    config = dict(humans=[{}], distractors=[{}], episode=dict(collision_config=dict(proxy_path=str(proxy))))
    def load(*args):
        if masks == 'missing': raise ValueError('missing masks')
        return dict(human=np.array([[True, False]]), object=np.array([[False, False]]))
    monkeypatch.setattr(ghosts, 'load_frame_masks', load)
    centers = np.array([[0.,0.,-1.], [1.,1.,0.], [0.,0.,-1.], [0.,0.,-1.],
                        [1.5,1.,0.], [.9,0.,-1.]])
    opacities = np.array([.9,.9,.2,.5,.9,.9])
    model = tmp_path/'model.npz'
    np.savez(model, centers=centers, opacities=opacities)
    return episode, config, centers, opacities, model


def test_primary_all_center_counts_share_regions_and_exclude_unknown_near_static(tmp_path, monkeypatch):
    episode, config, centers, opacity, _ = fixture(tmp_path, monkeypatch)
    regions = ghosts.build_observed_ghost_regions(episode, config)
    primary = ghosts.score_ghost_regions(regions, centers, opacity, provenance=dict(alignment='shared_SE3_scale1'))
    auxiliary = ghosts.score_ghost_regions(regions, centers, opacity, opacity_threshold=None)
    p, a = primary['kinds']['human'], auxiliary['kinds']['human']
    assert (p['ghost_gaussians'], p['background_floaters']) == (1, 1)
    assert (a['ghost_gaussians'], a['background_floaters']) == (3, 1)
    for name in ('dynamic_free_m3','background_free_m3'):
        assert p[name] == a[name] > 0
    assert a['ghost_background_ratio'] == pytest.approx(3*p['ghost_background_ratio'])
    assert auxiliary['recipe']['center_population'] == 'all_centers'
    assert 'opaque_ghost_gaussians' not in a
    assert primary['provenance']['alignment'] == 'shared_SE3_scale1'
    assert primary['kinds']['distractor']['union_mask_fallback_frames'] == 1
    assert primary['kinds']['object']['status'] == 'not_applicable_no_observed_dynamic_volume'
    # Scoring the second arm reuses region arrays and cannot rebuild GT geometry.
    monkeypatch.setattr(ghosts, 'load_frame_masks', lambda *args: pytest.fail('regions were rebuilt'))
    second = ghosts.score_ghost_regions(regions, centers[[1]], opacity[[1]])
    assert second['kinds']['human']['ghost_background_ratio'] == 0.
    assert second['kinds']['human']['dynamic_free_m3'] == p['dynamic_free_m3']


def test_zero_background_is_undefined_not_success(tmp_path, monkeypatch):
    episode, config, centers, opacity, _ = fixture(tmp_path, monkeypatch)
    regions = ghosts.build_observed_ghost_regions(episode, config)
    result = ghosts.score_ghost_regions(regions, centers[[0]], opacity[[0]])['kinds']['human']
    assert result['ghost_gaussians'] == 1 and result['background_floaters'] == 0
    assert result['ghost_background_ratio'] is None
    assert result['ratio_status'] == 'undefined_zero_background_density'


def test_missing_masks_and_no_actors_retain_unknown_and_na(tmp_path, monkeypatch):
    episode, config, centers, opacity, _ = fixture(tmp_path, monkeypatch, masks='missing')
    result = ghosts.score_ghost_regions(ghosts.build_observed_ghost_regions(episode, config), centers, opacity)
    assert result['status'] == 'partial_unknown_missing_masks'
    assert result['kinds']['human']['missing_mask_frames'] == 1
    assert 'ghost_gaussians' not in result['kinds']['human']
    config.update(humans=[], distractors=[])
    result = ghosts.score_ghost_regions(ghosts.build_observed_ghost_regions(episode, config), centers, opacity)
    assert result['status'] == 'not_applicable_no_dynamic_actors'
    assert all(r['status'] == 'not_applicable_no_kind_actors' for r in result['kinds'].values())


def test_common_wrapper_keeps_legacy_schema_and_opaque_keys(tmp_path, monkeypatch):
    episode, config, centers, opacity, model = fixture(tmp_path, monkeypatch)
    legacy = ghosts.common_ghost_diagnostic(episode, model, config)
    generic = ghosts.score_ghost_regions(ghosts.build_observed_ghost_regions(episode, config), centers, opacity)
    assert legacy['schema'] == 'common_observed_ghosts_v1'
    assert legacy['recipe']['frame'] == 'benchmark_world_y_up_meters_GT_camera_common_backend'
    assert legacy['recipe']['alignment'] == 'none'
    for kind in ('human','object','distractor'):
        expected = dict(generic['kinds'][kind])
        for name, old in [('ghost_gaussians','opaque_ghost_gaussians'),('background_floaters','opaque_background_floaters')]:
            if name in expected: expected[old] = expected.pop(name)
        assert legacy['kinds'][kind] == expected
