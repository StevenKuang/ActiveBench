"""CPU boundary checks; these do not qualify native CUDA components."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from activebench.adapters.component_blackbox import (GavisPublicSelector, PublicInterfaceUnavailable,
    build_blocked_complete, write_nerf_observations)
from activebench.common.camera import CameraIntrinsics, CameraPose
from activebench.convention import pose_to_c2w_cv


def test_unavailable_complete_entrypoint_never_initializes_a_substitute():
    for method in ('magician', 'activegamer'):
        with pytest.raises(PublicInterfaceUnavailable, match='blocked_acquisition'):
            build_blocked_complete(method, forbidden_fallback=object())


def test_observation_conversion_roundtrips_pose_and_never_invents_test_views(tmp_path):
    source = tmp_path / 'actual.png'
    Image.new('RGB', (8, 6), (20, 40, 60)).save(source)
    pose = CameraPose.from_xyz_yaw_pitch([.3, .7, -.2], yaw=.8, pitch=-.4)
    intr = CameraIntrinsics.from_hfov(8, 6, 75.)
    folder = tmp_path / 'native'
    write_nerf_observations([SimpleNamespace(rgb_path=str(source), pose=pose)], intr, folder)
    train = json.loads((folder / 'transforms_train.json').read_text())
    test = json.loads((folder / 'transforms_test.json').read_text())
    restored = np.asarray(train['frames'][0]['transform_matrix'])
    restored[:3, 1:3] *= -1
    np.testing.assert_array_equal(restored, pose_to_c2w_cv(pose))
    assert test['frames'] == []
    assert len(train['frames']) == 1
    np.testing.assert_array_equal(np.asarray(Image.open(folder / 'observed_00000.png'))[..., :3],
                                  np.asarray(Image.open(source)))


def test_gavis_contract_does_not_enable_existing_fix1_or_claim_complete_method():
    selector = GavisPublicSelector(CameraIntrinsics.from_hfov(8, 6, 75.), [[0, 0, 0], [1, 1, 1]])
    assert selector.contract['single_center_extent_fallback'] is False
    assert selector.contract['depth_supervision'] is False
    assert selector.contract['complete_native_method'] is False


def test_real_omegaconf_accepts_public_gavis_camera_configuration():
    from omegaconf import OmegaConf
    from activebench.adapters.component_blackbox import gavis_render_configuration
    intr = CameraIntrinsics.from_hfov(640, 480, 75.17817894)
    values = gavis_render_configuration(intr, np.array([[-1., 1.], [-2., 2.], [-3., 3.]]))
    configured = OmegaConf.create(values)
    assert configured.W == 640 and configured.H == 480
    assert configured.fovx == pytest.approx(2 * np.arctan(640 / (2 * intr.fx)))
    assert configured.fovy == pytest.approx(2 * np.arctan(480 / (2 * intr.fy)))


def test_native_trainer_timeout_reaps_owned_process_and_records_failure(tmp_path):
    import os
    import sys
    import time
    from activebench.adapters.component_blackbox import AcquisitionDeadlineExceeded, run_native_trainer
    receipt = tmp_path / 'operation.json'
    with pytest.raises(AcquisitionDeadlineExceeded):
        run_native_trainer([sys.executable, '-c', 'import time; time.sleep(30)'], str(tmp_path),
                           tmp_path / 'trainer.log', time.monotonic() + .1, receipt)
    result = json.loads(receipt.read_text())
    assert result['status'] == 'failed' and result['reason'] == 'acquisition_deadline'
    assert result['returncode'] is not None
    with pytest.raises(ProcessLookupError):
        os.kill(result['pid'], 0)


def test_expired_public_selector_stops_before_native_import():
    import time
    from activebench.adapters.component_blackbox import AcquisitionDeadlineExceeded
    selector = GavisPublicSelector(CameraIntrinsics.from_hfov(8, 6, 75.), [[0, 0, 0], [1, 1, 1]])
    selector.set_acquisition_deadline(time.monotonic() - 1)
    with pytest.raises(AcquisitionDeadlineExceeded):
        selector.select([], [])


def test_public_ply_conversion_activates_parameters_without_native_state():
    from activebench.adapters.component_blackbox import decode_native_ply_vertex
    names = ['x', 'y', 'z', 'opacity'] + ['scale_%d' % i for i in range(3)] + ['rot_%d' % i for i in range(4)]
    names += ['f_dc_%d' % i for i in range(3)] + ['f_rest_%d' % i for i in range(9)]
    vertex = np.zeros(1, dtype=[(name, 'f8') for name in names])
    vertex['scale_0'] = np.log(2.)
    vertex['rot_0'] = 2.
    for i in range(9):
        vertex['f_rest_%d' % i] = i + 1
    decoded = decode_native_ply_vertex(vertex)
    assert decoded['degree'] == 1
    np.testing.assert_allclose(decoded['scales'], [[2., 1., 1.]])
    np.testing.assert_allclose(decoded['opacities'], [[.5]])
    np.testing.assert_allclose(decoded['rotations'], [[1., 0., 0., 0.]])
    np.testing.assert_array_equal(decoded['harmonics'][0, 1:], [[1, 4, 7], [2, 5, 8], [3, 6, 9]])


def test_fisher_centered_projection_matches_platform_and_rejects_offcenter():
    from activebench.adapters.component_blackbox import require_fisher_nerf_calibration
    intr = CameraIntrinsics.from_hfov(640, 480, 75.)
    require_fisher_nerf_calibration(intr)
    assert intr.cx == 319.5 and intr.cy == 239.5
    offcenter = CameraIntrinsics(width=640, height=480, fx=intr.fx, fy=intr.fy, cx=320., cy=240.)
    with pytest.raises(ValueError, match='centered'):
        require_fisher_nerf_calibration(offcenter)


def test_public_initialization_ply_preserves_declared_prior_recipe(tmp_path):
    from activebench.adapters.component_blackbox import write_initialization_ply
    box = np.array([[3., -2., 5.], [4., 0., 8.]])
    path = tmp_path / 'points3d.ply'
    receipt = write_initialization_ply(path, box, count=4, seed=7)
    lines = path.read_text().split('end_header\n')[1].splitlines()
    rows = np.array([[float(x) for x in line.split()] for line in lines])
    rng = np.random.default_rng(7)
    expected = rng.uniform(box[0], box[1], (4, 3))
    colors = (rng.uniform(0, 1, (4, 3)) * 255).astype(np.uint8)
    np.testing.assert_array_equal(rows[:, :3], expected)
    np.testing.assert_array_equal(rows[:, 6:], colors)
    assert receipt['count'] == 4 and receipt['seed'] == 7


def test_native_checkpoint_state_is_forwarded_opaquely_to_original_restore():
    from activebench.adapters.component_blackbox import restore_native_training_checkpoint
    opaque = object()
    options = SimpleNamespace(iterations=100)
    calls = []
    class NativeModel:
        def restore(self, state, opt):
            calls.append((state, opt))
    def load(path, *, weights_only):
        assert path == 'chkpnt100.pth' and weights_only is False
        return opaque, 100
    assert restore_native_training_checkpoint(NativeModel(), options, 'chkpnt100.pth', 100, loader=load) == 100
    assert calls == [(opaque, options)]


def test_colmap_input_roundtrips_through_original_native_text_parser(tmp_path):
    import importlib.util
    from pathlib import Path
    from activebench.adapters.component_blackbox import write_colmap_observations, write_initialization_ply
    native = Path.home() / 'Projects/FisherRF/scene/colmap_loader.py'
    if not native.exists():
        pytest.skip('native parser source is not installed on this host')
    spec = importlib.util.spec_from_file_location('fisher_public_colmap_parser', native)
    parser = importlib.util.module_from_spec(spec); spec.loader.exec_module(parser)
    source = tmp_path / 'actual.png'
    Image.new('RGB', (8, 6), (23, 47, 91)).save(source)
    poses = [CameraPose.from_xyz_yaw_pitch([.3, .7, -.2], yaw=.8, pitch=-.4),
             CameraPose.from_xyz_yaw_pitch([-.2, .4, .1], yaw=-1.2, pitch=.2)]
    records = [SimpleNamespace(rgb_path=str(source), pose=p) for p in poses]
    intr = CameraIntrinsics(width=8,height=6,fx=7.,fy=6.,cx=3.5,cy=2.5)
    sparse = write_colmap_observations(records, intr, tmp_path/'colmap', rotation_to_quaternion=parser.rotmat2qvec)
    cameras = parser.read_intrinsics_text(str(sparse/'cameras.txt'))
    images = parser.read_extrinsics_text(str(sparse/'images.txt'))
    np.testing.assert_array_equal(cameras[1].params, [intr.fx,intr.fy,intr.cx,intr.cy])
    assert len(images) == len(poses)
    for index, pose in enumerate(poses):
        image = images[index+1]
        w2c = np.eye(4); w2c[:3,:3] = parser.qvec2rotmat(image.qvec); w2c[:3,3] = image.tvec
        np.testing.assert_allclose(np.linalg.inv(w2c), pose_to_c2w_cv(pose), atol=1e-14)
        # A noncentral pixel ray reconstructed from native PINHOLE fields and
        # read pose is the same world ray as the original calibrated observation.
        ray = np.array([(1-intr.cx)/intr.fx,(4-intr.cy)/intr.fy,1.])
        np.testing.assert_allclose(np.linalg.inv(w2c)[:3,:3] @ ray, pose_to_c2w_cv(pose)[:3,:3] @ ray, atol=1e-14)
        np.testing.assert_array_equal(np.asarray(Image.open(tmp_path/'colmap/images'/image.name)), np.asarray(Image.open(source)))
    # Changing dataset schema cannot change the supplied initialization prior.
    box = [[3.,-2.,5.],[4.,0.,8.]]
    first, second = tmp_path/'points3d.ply', sparse/'points3D.ply'
    write_initialization_ply(first, box, 4, 7); write_initialization_ply(second, box, 4, 7)
    assert first.read_bytes() == second.read_bytes()


def test_colmap_input_rejects_unposed_records_before_native_training(tmp_path):
    from activebench.adapters.component_blackbox import write_colmap_observations
    intr = CameraIntrinsics.from_hfov(8,6,75.)
    with pytest.raises(ValueError, match='genuine captured'):
        write_colmap_observations([SimpleNamespace(rgb_path='unused',pose=None)],intr,tmp_path/'bad',
                                  rotation_to_quaternion=lambda unused: pytest.fail('unposed input reached converter'))


def _stub_gavis(monkeypatch, selector, cross_deadline_at):
    """Stand-ins for the two published GAVIS entry points select() calls. The trainer returns a tagged object and, for
    the listed history lengths, lets the acquisition deadline pass while it 'trains' (it has no cooperative stop)."""
    import sys
    import time
    import types

    def train_gaussian_model(images, **kwargs):
        if len(images) in cross_deadline_at:
            selector.set_acquisition_deadline(time.monotonic() - 1.)
        return 'model-trained-on-%d' % len(images)

    class GAVIS:
        def __init__(self, config): pass
        def load_model(self, model, poses): self.model = model
        def render_uncertainty_map(self, c2w): return np.full((2, 2), float(c2w[0, 3]))

    package = types.ModuleType('gavis'); package.GAVIS = GAVIS
    train_utils = types.ModuleType('gavis.train_utils'); train_utils.train_gaussian_model = train_gaussian_model
    package.train_utils = train_utils
    monkeypatch.setitem(sys.modules, 'gavis', package)
    monkeypatch.setitem(sys.modules, 'gavis.train_utils', train_utils)
    monkeypatch.setattr(sys, 'path', list(sys.path))  # select() prepends the repository root


def _gavis_history(tmp_path, count):
    source = tmp_path / 'actual.png'
    Image.new('RGB', (8, 6), (20, 40, 60)).save(source)
    return [SimpleNamespace(rgb_path=str(source), depth_path=None,
                            pose=CameraPose.from_xyz_yaw_pitch([.1 * i, .5, .5], yaw=0., pitch=0.)) for i in range(count)]


def test_gavis_training_that_crosses_the_deadline_is_discarded_and_the_last_in_time_model_stays(tmp_path, monkeypatch):
    import time
    import activebench.adapters.component_blackbox as module
    selector = GavisPublicSelector(CameraIntrinsics.from_hfov(8, 6, 75.), [[0, 0, 0], [1, 1, 1]], use_depth=False)
    _stub_gavis(monkeypatch, selector, cross_deadline_at={2})
    candidates = [CameraPose.from_xyz_yaw_pitch([x, .5, .5], yaw=0., pitch=0.) for x in (.2, .9, .4)]
    selector.set_acquisition_deadline(time.monotonic() + 60.)
    assert selector.select(_gavis_history(tmp_path, 1), candidates) == 1
    assert (selector._model, selector._model_views) == ('model-trained-on-1', 1)
    with pytest.raises(module.AcquisitionDeadlineExceeded):
        selector.select(_gavis_history(tmp_path, 2), candidates)
    assert (selector._model, selector._model_views) == ('model-trained-on-1', 1)
    exported = {}
    monkeypatch.setattr(module, '_export_public_gaussians',
                        lambda model, directory, method, contract: exported.update(model=model, contract=contract))
    selector.export_reconstruction(tmp_path / 'export')
    assert exported['model'] == 'model-trained-on-1'
    assert exported['contract']['exported_model'] == 'last_training_completed_before_acquisition_deadline'
    assert exported['contract']['exported_model_views'] == 1


def test_gavis_first_training_past_the_deadline_leaves_nothing_to_export(tmp_path, monkeypatch):
    from activebench.adapters.component_blackbox import AcquisitionDeadlineExceeded
    selector = GavisPublicSelector(CameraIntrinsics.from_hfov(8, 6, 75.), [[0, 0, 0], [1, 1, 1]], use_depth=False)
    _stub_gavis(monkeypatch, selector, cross_deadline_at={1})
    with pytest.raises(AcquisitionDeadlineExceeded):
        selector.select(_gavis_history(tmp_path, 1), [CameraPose.from_xyz_yaw_pitch([.2, .5, .5], yaw=0., pitch=0.)])
    assert selector._model is None
    with pytest.raises(ValueError, match='no completed native training output'):
        selector.export_reconstruction(tmp_path / 'export')


def selector_under_deadline(tmp_path, native_select, expire_after_polls=None, expired_after_return=False):
    """Run select_under_deadline with a deadline that the native selector's Nth poll (or its return) crosses."""
    from activebench.adapters.component_blackbox import AcquisitionDeadlineExceeded, select_under_deadline
    state = dict(polls=0, expired=False)

    def expired():
        return state['expired']

    def poll(exit_func):
        state['polls'] += 1
        if expire_after_polls is not None and state['polls'] >= expire_after_polls:
            state['expired'] = True
        return exit_func()

    def check_deadline():
        if expired():
            raise AcquisitionDeadlineExceeded('public component acquisition deadline reached')

    def run(exit_func):
        chosen = native_select(lambda: poll(exit_func))
        state['expired'] = state['expired'] or expired_after_return
        return chosen

    selection, path = dict(operation='native_HRegSelector', status='running'), tmp_path / 'selector_operation.json'
    try:
        return select_under_deadline(run, expired, check_deadline, selection, path), selection, path
    except Exception as error:
        return error, selection, path


def native_loop(exit_func, candidates=4, fail_at=None):
    """The native selector's shape: poll exit_func per candidate and raise its own RuntimeError when it says stop."""
    for index in range(candidates):
        if exit_func():
            raise RuntimeError('csm should exit early')
        if fail_at == index:
            raise RuntimeError('CUDA error: device-side assert triggered')
    return [2]


def test_native_selector_stop_after_the_deadline_signal_is_the_censored_deadline(tmp_path):
    from activebench.adapters.component_blackbox import AcquisitionDeadlineExceeded
    error, selection, path = selector_under_deadline(tmp_path, native_loop, expire_after_polls=3)
    assert type(error) is AcquisitionDeadlineExceeded and type(error.__cause__) is RuntimeError
    record = json.loads(path.read_text())
    assert record == selection and record['status'] == 'failed' and record['reason'] == 'acquisition_deadline'
    assert record['native_stop_after_deadline_signal'] is True and record['error'] == 'csm should exit early'


def test_native_selector_error_without_a_deadline_signal_stays_a_native_error(tmp_path):
    error, selection, path = selector_under_deadline(tmp_path, lambda exit_func: native_loop(exit_func, fail_at=1))
    assert type(error) is RuntimeError and 'CUDA error' in str(error)
    record = json.loads(path.read_text())
    assert record['reason'] == 'native_selector_error' and record['native_stop_after_deadline_signal'] is False


def test_other_exception_after_the_deadline_signal_is_not_reclassified(tmp_path):
    def native(exit_func):
        exit_func()
        raise ValueError('not the selector stop')
    error, selection, path = selector_under_deadline(tmp_path, native, expire_after_polls=1)
    assert type(error) is ValueError and json.loads(path.read_text())['native_stop_after_deadline_signal'] is False


def test_selector_that_returns_in_time_gives_its_choice_and_a_late_return_is_the_deadline(tmp_path):
    from activebench.adapters.component_blackbox import AcquisitionDeadlineExceeded
    chosen, selection, path = selector_under_deadline(tmp_path, native_loop)
    assert chosen == [2] and selection['status'] == 'running' and not path.exists()
    error, selection, path = selector_under_deadline(tmp_path, native_loop, expired_after_return=True)
    assert type(error) is AcquisitionDeadlineExceeded and error.__cause__ is None
    assert json.loads(path.read_text())['native_stop_after_deadline_signal'] is False
