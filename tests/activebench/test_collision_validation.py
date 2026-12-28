"""CPU raycast/fixed-view contracts; no Habitat simulator is constructed."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from activebench.collision import FrozenVoxelCollider
from activebench.common.camera import CameraPose
from activebench.convention import pose_to_c2w_cv

SCRIPT = Path(__file__).resolve().parents[2]/'scripts/check_collision_proxy.py'
spec = importlib.util.spec_from_file_location('check_collision_proxy', SCRIPT)
validation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validation)


def test_first_wall_geometry_survives_unknown_and_no_tunnelling():
    states = np.ones((10,10,10), dtype=np.uint8)
    states[4,:,:] = 2
    states[2,:,:] = 0
    hit, unknown = validation._ray(states, np.zeros(3), 1., np.array([.5,5.5,5.5]),
                                    np.array([1.,0.,0.]), 8.)
    assert hit == pytest.approx(3.5)
    assert unknown == pytest.approx(1.5)


def test_closed_face_tangent_wall_is_not_missed():
    states = np.ones((10,10,10), dtype=np.uint8)
    states[4,4,5] = 2
    # Constant y=5 lies on the closed voxel face, while floor(y) indexes
    # the FREE cell y=5. Point-query DDA would skip the occupied neighbor.
    hit, _ = validation._ray(states, np.zeros(3), 1., np.array([.5,5.,5.5]),
                              np.array([1.,0.,0.]), 8.)
    assert hit == pytest.approx(3.5)


def test_closed_corner_tangent_wall_is_not_missed():
    states = np.ones((10,10,10), dtype=np.uint8)
    states[4,3,5] = 2
    hit, _ = validation._ray(states, np.zeros(3), 1., np.array([.5,.5,5.5]),
                              np.array([1.,1.,0.]), 8.)
    assert hit == pytest.approx(3.5)


def test_outside_unknown_is_recorded_separately_from_geometry():
    states = np.ones((10,10,10), dtype=np.uint8)
    states[4,:,:] = 2
    hit, unknown = validation._ray(states, np.zeros(3), 1., np.array([-1.,5.5,5.5]),
                                    np.array([1.,0.,0.]), 8.)
    assert hit == pytest.approx(5.) and unknown == 0.


def recipe():
    return dict(actual_start_pose=[2.,2.,2.,0.,0.], scan_records=[
        dict(origin_yup=[float(i),2.,float(i+1)], qualified=i%2==0) for i in range(6)])


def test_fixed_views_use_original_indices_not_clearance_and_negative_z_look():
    value = recipe()
    poses, indices = validation.fixed_views(value)
    assert indices == [-1,-1,-1,-1,2,4]
    value['scan_records'][2]['qualified'] = False
    assert validation.fixed_views(value)[1] == indices
    for pose in poses[4:]:
        direction = pose_to_c2w_cv(pose)[:3,2]
        toward = np.array(value['actual_start_pose'][:3])-pose.position
        toward[1] = 0.
        assert np.allclose(direction/np.linalg.norm(direction), toward/np.linalg.norm(toward))


def test_png_npz_keep_failed_clearances_and_unknown_annotation(tmp_path):
    collider = FrozenVoxelCollider(np.ones((10,10,10), dtype=np.uint8), np.zeros(3), 1.)
    poses = [CameraPose.from_xyz_yaw_pitch([.01,2.,2.])]*6
    rgbs = [np.zeros((16,24,3), dtype=np.uint8)]*6
    real = [np.ones((16,24))]*6
    hit = [np.full((16,24),2.)]*6
    unknown = [np.full((16,24),.5)]*6
    probes = [collider.sweep([2.,2.,2.], [3.,2.,2.])]*6
    out = tmp_path/'new'
    metadata = dict(six_axis_directions=np.concatenate([np.eye(3),-np.eye(3)]).tolist(),
        max_range_m=8., ray_stride=8, geometry_label='GS-derived surrogate, not physical mesh GT')
    validation.save_outputs(out,collider,poses,[-1]*6,np.eye(3),rgbs,real,hit,unknown,probes,metadata)
    assert len(list(out.glob('*.png'))) == 7
    assert not list(out.glob('*.json')) and not list(out.glob('*.md'))
    with np.load(out/'validation.npz',allow_pickle=False) as arrays:
        assert arrays['real_depth'].shape == (6,16,24)
        assert not arrays['pose_full_sphere_clear'].any()
        recorded = json.loads(str(arrays['metadata']))
        assert 'unknown does not occlude' in recorded['occupied_rays']
        assert 'runtime additionally blocks unknown' in recorded['unknown_rays']
        assert recorded['geometry_label'] == metadata['geometry_label']
    from PIL import Image
    image = np.asarray(Image.open(out/'view-00.png'))
    assert np.array_equal(image[40,3*24+5], [153,0,153])
    with pytest.raises(FileExistsError):
        validation.save_outputs(out,collider,poses,[-1]*6,np.eye(3),rgbs,real,hit,unknown,probes,metadata)


def test_cli_rejects_existing_output_before_loading_or_sim(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('existing output must be rejected before proxy/simulator work')
    monkeypatch.setattr(validation.FrozenVoxelCollider, 'load', forbidden)
    with pytest.raises(SystemExit):
        validation.main(['--proxy','/does/not/exist','--sha256','0'*64,
                         '--config','/does/not/exist.yaml','--out',str(tmp_path)])


def test_cli_fake_renderer_outputs_all_fixed_views_and_source_hashes(tmp_path, monkeypatch):
    import activebench.sim
    import yaml
    from activebench.collision import SCHEMA
    from activebench.configuration import file_digest
    from activebench.common.camera import CameraIntrinsics
    scene = tmp_path/'scene.glb'
    scene.write_bytes(b'CPU test scene identity; not real mesh')
    proxy = tmp_path/'proxy.npz'
    width, height, hfov = 24, 16, 75.
    proxyrecipe = recipe()
    proxyrecipe.update(render_wh=[width,height], hfov_deg=hfov, max_depth_m=3.,
                       K=CameraIntrinsics.from_hfov(width,height,hfov).as_matrix().tolist())
    source = dict(scene_path=str(scene), scene_sha256=file_digest(scene),
        scene_files={str(scene):file_digest(scene)}, clean_static_gt=True, dynamic_actors_removed=True)
    np.savez_compressed(proxy, schema=SCHEMA, states=np.ones((40,40,40),dtype=np.uint8),
        origin=np.zeros(3), voxel_size=.1, source=json.dumps(source), proxyrecipe=json.dumps(proxyrecipe))
    config = tmp_path/'config.yaml'
    config.write_text(yaml.safe_dump(dict(habitat=dict(scene_path=str(scene)))))
    calls = []
    class FakeRenderer:
        def __init__(self, config):
            assert not config.distractors and not config.humans
            assert config.habitat.width == width and config.habitat.height == height
        def render_clean(self, pose):
            calls.append(pose.as_list())
            return dict(rgb=np.zeros((height,width,3),dtype=np.uint8), depth=np.ones((height,width)))
        def close(self):
            calls.append('closed')
    monkeypatch.setattr(activebench.sim, 'DynamicSceneSim', FakeRenderer)
    out = tmp_path/'output'
    args = ['--proxy',str(proxy),'--sha256',file_digest(proxy),'--config',str(config),'--out',str(out)]
    assert validation.main(args) == 0
    assert len(calls) == 7 and calls[-1] == 'closed'
    with np.load(out/'validation.npz',allow_pickle=False) as data:
        assert data['poses'].shape == (6,5) and data['six_axis_fraction'].shape == (6,)
        metadata = json.loads(str(data['metadata']))
        assert metadata['source_assets'][str(scene)] == file_digest(scene)
        assert metadata['proxy_sha256'] == file_digest(proxy)
        assert metadata['ray_stride'] == 8
    with pytest.raises(SystemExit):
        validation.main(args)
    scene.write_bytes(b'changed')
    with pytest.raises(ValueError,match='identity mismatch'):
        validation.main(args[:-1]+[str(tmp_path/'changed-source-output')])


def test_negative_direction_hits_closed_wall_upper_face():
    states = np.ones((10,10,10), dtype=np.uint8)
    states[4,:,:] = 2
    states[7,:,:] = 0
    hit, unknown = validation._ray(states,np.zeros(3),1.,np.array([9.5,5.5,5.5]),
                                    np.array([-1.,0.,0.]),8.)
    assert hit == pytest.approx(4.5)
    assert unknown == pytest.approx(1.5)
