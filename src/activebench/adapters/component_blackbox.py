"""Published components with explicit benchmark-owned acquisition policy.

No native optimizer/search loop is copied or patched. These selectors are NOT
complete published embodied methods. Native imports remain lazy and isolated by
the method environment. Every training operation is inside select() and charged.
"""
from dataclasses import dataclass
from pathlib import Path
from argparse import ArgumentParser, Namespace
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import os
import signal
import math
import inspect

import numpy as np

from activebench.convention import pose_to_c2w_cv
from activebench.runtime import external_repo


class PublicInterfaceUnavailable(RuntimeError):
    pass


def gavis_render_configuration(intrinsics, aabb):
    """Public OmegaConf payload: native Python scalar types, unchanged field of view."""
    return dict(H=int(intrinsics.height), W=int(intrinsics.width),
        fovx=float(2 * np.arctan(intrinsics.width / (2 * intrinsics.fx))),
        fovy=float(2 * np.arctan(intrinsics.height / (2 * intrinsics.fy))),
        aabb=np.asarray(aabb).tolist())


BLOCKED_COMPLETE = {
    'magician': 'Published run_magician_test owns Camera construction, capture_image(mesh), and the beam loop; '
                'its parameters have no external sensor/action callback. Camera field writes or copying that loop '
                'are forbidden. Source: macarons/testers/magician_planning.py:352-405,430-481,726-734,742-758.',
    'activegamer': 'Published src/main/activegamer.py owns init_simulator and its main loop; init_simulator accepts only '
                  'habitat/habitat_v2, not a supplied simulator instance. Public slam/planner methods exist but '
                  'composing them would copy the original orchestration rather than run the complete entrypoint. '
                  'Source: src/main/activegamer.py:72-85,111-184; src/simulator/__init__.py:47-63.',
}


def build_blocked_complete(method, **kwargs):
    """Fail before GPU initialization; never fall back to a mutating adapter."""
    key = method.lower()
    if key not in BLOCKED_COMPLETE:
        raise ValueError('no blocked complete-method contract for ' + method)
    raise PublicInterfaceUnavailable(key + ': blocked_acquisition: ' + BLOCKED_COMPLETE[key])


def source_receipt(repo, files):
    """Exact loaded source evidence, including existing dirt; not a clean-pin claim."""
    repo = Path(repo).resolve()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    return dict(repo=str(repo), commit=git('rev-parse', 'HEAD'), dirty=git('status', '--porcelain'),
                files={name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in files})


class AcquisitionDeadlineExceeded(TimeoutError):
    pass


class DeadlineAwareSelector:
    """Public wrapper lifecycle; no claim that a native call is preemptible."""
    _acquisition_deadline = None

    def set_acquisition_deadline(self, deadline):
        deadline = float(deadline)
        if not math.isfinite(deadline):
            raise ValueError('acquisition deadline must be finite monotonic time')
        self._acquisition_deadline = deadline

    def _expired(self):
        return self._acquisition_deadline is not None and time.monotonic() >= self._acquisition_deadline

    def _check_deadline(self):
        if self._expired():
            raise AcquisitionDeadlineExceeded('public component acquisition deadline reached')


def select_under_deadline(native_select, expired, check_deadline, selection, operation_path):
    """Run a native view selector under the acquisition deadline and return its choice.

    The native selector polls ``exit_func`` and raises its own RuntimeError as soon as it returns True (FisherRF
    H_reg: "csm should exit early"). That stop is this adapter's deadline signal, not a native error, so it is
    reported with the exception the runtime censors as a deadline loss (``AcquisitionDeadlineExceeded``,
    component_acquisition_deadline_v1), exactly as a deadline found after the selector returned. The classification
    uses the signal this function gave, never the error text or the time alone: a RuntimeError raised before any
    signal, or any other exception, is raised unchanged as a native selector error (2026-11-10: a deadline inside
    the selector loop left the worker without a closed receipt and the shared root refused the later cells)."""
    signalled = []

    def exit_func():
        if expired():
            signalled.append(time.monotonic())
            return True
        return False

    try:
        chosen = native_select(exit_func)
        check_deadline()
    except Exception as error:
        stopped = bool(signalled) and type(error) is RuntimeError
        selection.update(status='failed', error=str(error), ended_monotonic_s=time.monotonic(),
                         reason='acquisition_deadline' if expired() else 'native_selector_error',
                         native_stop_after_deadline_signal=stopped)
        operation_path.write_text(json.dumps(selection, indent=2))
        if stopped:
            raise AcquisitionDeadlineExceeded('native selector stopped at the acquisition deadline signal') from error
        raise
    return chosen


def run_native_trainer(command, cwd, log_path, deadline, receipt_path):
    """Bound one owned native process group; timeout is failure, never a model output."""
    started = time.monotonic()
    remaining = None if deadline is None else deadline - started
    receipt = dict(operation='native_trainer', command=command, started_monotonic_s=started,
                   deadline_monotonic_s=deadline, status='starting')
    def save():
        Path(receipt_path).write_text(json.dumps(receipt, indent=2))
    save()
    if remaining is not None and remaining <= 0:
        receipt.update(status='failed', reason='deadline_before_start'); save()
        raise AcquisitionDeadlineExceeded('native trainer deadline before start')
    with Path(log_path).open('w') as log:
        try:
            process = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            receipt.update(status='failed', reason='native_start_error', error=str(error)); save()
            raise
        receipt.update(pid=process.pid, process_group=process.pid, status='running'); save()
        try:
            code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=1.)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            receipt.update(status='failed', reason='acquisition_deadline', returncode=process.returncode,
                           ended_monotonic_s=time.monotonic()); save()
            raise AcquisitionDeadlineExceeded('native trainer terminated at acquisition deadline')
    receipt.update(status='completed' if code == 0 else 'failed', returncode=code,
                   ended_monotonic_s=time.monotonic()); save()
    if code:
        raise subprocess.CalledProcessError(code, command)


@dataclass
class GavisPublicSelector(DeadlineAwareSelector):
    intrinsics: object
    scene_bbox: object
    repo_root: str = None
    seed: int = 0
    train_iterations: int = 3500
    use_depth: bool = True
    single_center_extent_fallback: bool = False
    output_dir: str = None

    def __post_init__(self):
        self.repo_root = str(Path(self.repo_root or external_repo('gavis')).resolve())
        self._model = None
        self.contract = dict(scope='published_library_components_plus_benchmark_pool',
                             complete_native_method=False, depth_supervision=False,
                             single_center_extent_fallback=self.single_center_extent_fallback,
                             aabb='declared_workspace_plus_10_percent',
                             exported_model='last_training_completed_before_acquisition_deadline')
        self._model_views = 0

    def select(self, history, candidates):
        self._check_deadline()
        import torch
        from PIL import Image
        sys.path.insert(0, self.repo_root)
        from gavis import GAVIS
        from gavis.train_utils import train_gaussian_model
        from omegaconf import OmegaConf
        if not history or not candidates:
            raise ValueError('GAVIS requires actual history and candidates')
        # self._model keeps the last training completed before the deadline until a newer one completes in time.
        if self.output_dir:
            folder = Path(self.output_dir); folder.mkdir(parents=True, exist_ok=True)
            receipt = source_receipt(self.repo_root, ['gavis/train_utils.py', 'scripts/example.py'])
            (folder / 'public_component_contract.json').write_text(json.dumps(dict(self.contract, source=receipt), indent=2))
        torch.manual_seed(self.seed + len(history))
        images, poses, depths = [], [], []
        for record in history:
            images.append(np.asarray(Image.open(record.rgb_path).convert('RGB'), dtype=np.float32) / 255.)
            poses.append(pose_to_c2w_cv(record.pose))
            if self.use_depth:
                if not record.depth_path:
                    raise ValueError('depth initialization requires every observed depth')
                depths.append(np.load(record.depth_path))
        box = np.asarray(self.scene_bbox, dtype=float)
        padding = .1 * (box[1] - box[0])
        aabb = np.stack((box[0] - padding, box[1] + padding)).T
        intr = self.intrinsics
        public_config = gavis_render_configuration(intr, aabb)
        render_config = OmegaConf.create(public_config)  # validate before native training starts
        fovx, fovy = public_config['fovx'], public_config['fovy']
        # Existing maintained fix1 is an explicit public parameter, never a native edit here.
        native_options = {}
        if self.single_center_extent_fallback:
            if 'single_center_extent_fallback' not in inspect.signature(train_gaussian_model).parameters:
                raise PublicInterfaceUnavailable('selected GAVIS trainer does not expose maintained fix1 parameter')
            native_options['single_center_extent_fallback'] = True
        model = train_gaussian_model(images=images, poses=poses, fovx=fovx, fovy=fovy,
            H=intr.height, W=intr.width, aabb=aabb, depths=depths or None,
            use_depth_init=self.use_depth, use_depth_supervision=False, iterations=self.train_iterations,
            depth_init_pts_per_view=10000, verbose=False, **native_options)
        # Native trainer has no cooperative stop API: a call that crosses the deadline is discarded, never exported.
        self._check_deadline()
        self._model, self._model_views = model, len(history)
        uq = GAVIS(render_config)
        uq.load_model(self._model, poses)
        scores = [float(uq.render_uncertainty_map(pose_to_c2w_cv(p)).mean()) for p in candidates]
        if not np.isfinite(scores).all():
            raise ValueError('GAVIS returned nonfinite candidate scores')
        self._check_deadline()
        return int(np.argmax(scores))

    def export_reconstruction(self, directory):
        return _export_public_gaussians(self._model, directory, 'gavis',
                                        dict(self.contract, exported_model_views=self._model_views))


def require_fisher_nerf_calibration(intrinsics):
    """Original FOV projection + CUDA ndc2Pix centers at ((W-1)/2,(H-1)/2).

    The NeRF loader derives vertical FOV from horizontal focal length, so its
    train images also require fx=fy. Reject unsupported calibration; never alter it.
    """
    values = np.asarray([intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy], dtype=float)
    expected = np.asarray([intrinsics.fx, intrinsics.fx, (intrinsics.width - 1) / 2.,
                           (intrinsics.height - 1) / 2.])
    if not np.isfinite(values).all() or intrinsics.fx <= 0 or not np.allclose(values, expected, rtol=0., atol=1e-7):
        raise ValueError('native Fisher NeRF schema requires centered principal point and fx=fy')


def write_nerf_observations(history, intrinsics, directory):
    """Convert genuine observed frames to the native trainer's documented NeRF input."""
    from PIL import Image
    require_fisher_nerf_calibration(intrinsics)
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    frames = []
    for index, record in enumerate(history):
        name = 'observed_%05d' % index
        Image.open(record.rgb_path).convert('RGBA').save(directory / (name + '.png'))
        c2w = np.asarray(pose_to_c2w_cv(record.pose), dtype=float).copy()
        c2w[:3, 1:3] *= -1  # OpenCV -> published Blender camera convention.
        frames.append(dict(file_path=name, transform_matrix=c2w.tolist()))
    angle = float(2 * np.arctan(intrinsics.width / (2 * intrinsics.fx)))
    for split, values in (('train', frames), ('test', [])):
        (directory / ('transforms_%s.json' % split)).write_text(json.dumps(dict(camera_angle_x=angle, frames=values)))


def write_colmap_observations(history, intrinsics, directory, *, rotation_to_quaternion):
    """Original native COLMAP text schema; genuine observed RGB and OpenCV poses.

    The native loader accepts PINHOLE fx/fy but its FOV Camera ignores off-center
    cx/cy, so admit only the centered calibration it can faithfully represent.
    No image rectification, hidden candidate RGB or native parser patch is used.
    """
    from PIL import Image
    expected = [(intrinsics.width - 1) / 2., (intrinsics.height - 1) / 2.]
    values = [intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy]
    if (not history or not np.isfinite(values).all() or min(intrinsics.fx, intrinsics.fy) <= 0
            or not np.allclose(values[2:], expected, rtol=0., atol=1e-7)):
        raise ValueError('native Fisher COLMAP FOV requires actual poses and centered calibration')
    directory = Path(directory)
    sparse = directory / 'sparse' / '0'; sparse.mkdir(parents=True, exist_ok=True)
    images = directory / 'images'; images.mkdir(exist_ok=True)
    (sparse / 'cameras.txt').write_text(
        '1 PINHOLE %d %d %.17g %.17g %.17g %.17g\n' %
        (intrinsics.width, intrinsics.height, intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy))
    rows = []
    for index, record in enumerate(history):
        if record.pose is None or record.rgb_path is None:
            raise ValueError('COLMAP input requires a genuine captured RGB and pose for each frame')
        name = 'observed_%05d.png' % index
        Image.open(record.rgb_path).convert('RGB').save(images / name)
        c2w = np.asarray(pose_to_c2w_cv(record.pose), dtype=float)
        if c2w.shape != (4, 4) or not np.isfinite(c2w).all():
            raise ValueError('captured camera transform must be finite 4x4')
        w2c = np.linalg.inv(c2w)
        qwxyz = np.asarray(rotation_to_quaternion(w2c[:3, :3]), dtype=float)
        if qwxyz.shape != (4,) or not np.isfinite(qwxyz).all():
            raise ValueError('native COLMAP converter returned an invalid WXYZ quaternion')
        rows.append('%d %.17g %.17g %.17g %.17g %.17g %.17g %.17g 1 %s\n\n' %
                    (index + 1, *qwxyz, *w2c[:3, 3], name))
    (sparse / 'images.txt').write_text(''.join(rows))
    # Existing supplied points3D.ply is the native initialization boundary; no
    # artificial observations/correspondences are fabricated for points3D.txt.
    return sparse


def write_initialization_ply(path, scene_bbox, count=100000, seed=0):
    """Native NeRF loader honors supplied points3d.ply instead of its synthetic cube.

    Positions/colors follow the historical input recipe, with only the native
    public PLY's uint8 RGB quantization. This is an explicitly supplied prior.
    """
    box = np.asarray(scene_bbox, dtype=float)
    if box.shape != (2, 3) or not np.isfinite(box).all() or np.any(box[1] <= box[0]) or count <= 0:
        raise ValueError('initialization needs finite nonempty bbox and positive count')
    rng = np.random.default_rng(seed)
    points = rng.uniform(box[0], box[1], size=(count, 3))
    colors = rng.uniform(0., 1., size=points.shape)
    encoded = (colors * 255.).astype(np.uint8)
    path = Path(path)
    with path.open('w') as stream:
        stream.write('ply\nformat ascii 1.0\nelement vertex %d\n' % count)
        for name in ('x', 'y', 'z', 'nx', 'ny', 'nz'):
            stream.write('property float ' + name + '\n')
        for name in ('red', 'green', 'blue'):
            stream.write('property uchar ' + name + '\n')
        stream.write('end_header\n')
        for xyz, rgb in zip(points, encoded):
            stream.write('%.17g %.17g %.17g 0 0 0 %d %d %d\n' % (*xyz, *rgb))
    return dict(schema='benchmark_supplied_native_points3d_v1', count=int(count), seed=int(seed),
                bbox=box.tolist(), file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                source='declared workspace prior; no hidden scene points',
                positions='default_rng(seed).uniform(bbox)', colors='next uniform draws quantized to native uint8 RGB')


def restore_native_training_checkpoint(model, options, checkpoint, expected_iteration, loader=None):
    """Use the original train-resume boundary, forwarding model state as opaque data.

    Only checkpoints just produced by our owned native trainer are accepted by
    this wrapper. No private tuple members are inspected or rewritten.
    """
    if loader is None:
        import torch
        loader = torch.load
    # Native capture includes optimizer data; this is trusted locally generated
    # native output, not an arbitrary downloaded checkpoint.
    model_params, iteration = loader(str(checkpoint), weights_only=False)
    if iteration != expected_iteration:
        raise ValueError('native trainer checkpoint iteration differs from completed operation')
    model.restore(model_params, options)
    return iteration


@dataclass
class FisherRFPublicSelector(DeadlineAwareSelector):
    intrinsics: object
    scene_bbox: object
    repo_root: str = None
    seed: int = 0
    train_iterations: int = None
    num_init_points: int = 100000
    output_dir: str = None

    def __post_init__(self):
        self.repo_root = str(Path(self.repo_root or external_repo('FisherRF')).resolve())
        self._model = None
        self._round = 0
        self._temporary = None
        self.contract = dict(scope='published_trainer_cli_and_HRegSelector_plus_benchmark_pool',
            complete_native_method=False, native_trainer='train.py', state_handoff='original capture checkpoint -> original restore opaque resume API',
            initialization='benchmark supplied points3d.ply: same bbox/count/default_rng(seed) recipe as historical adapter',
            init_count=self.num_init_points, init_seed=self.seed,
            init_color_encoding='public PLY uint8 floor(255*color); max quantization error <1/255',
            seed_scope='native train.py safe_state fixed default 0; selector seed declared',
            iterations='explicit or 100 per observed endpoint', depth_in_selector=False,
            input_schema='original native COLMAP text with supplied points3D.ply',
            camera_calibration='requires cx=(W-1)/2,cy=(H-1)/2; fx/fy preserved independently',
            input_adaptation='avoid native NeRF signed-byte Pillow loader failure; no native edits')

    def select(self, history, candidates):
        self._check_deadline()
        import torch
        from PIL import Image
        sys.path.insert(0, self.repo_root)
        from active.H_reg import HRegSelector
        from arguments import PipelineParams, OptimizationParams
        from scene.gaussian_model import GaussianModel
        from scene.cameras import Camera
        from scene.colmap_loader import rotmat2qvec
        if not history or not candidates:
            raise ValueError('FisherRF requires actual history and candidates')
        # Keep the last completed model available if the new native trainer is
        # budget-censored. Replace it only after a successful public restore.
        # Release only unused cache; the retained completed model remains live.
        torch.cuda.empty_cache()
        if self.output_dir is None and self._temporary is None:
            self._temporary = tempfile.TemporaryDirectory(prefix='fisherrf-public-')
        root = Path(self.output_dir or self._temporary.name)
        folder = root / ('round_%04d' % self._round); folder.mkdir(parents=True, exist_ok=False)
        self._round += 1
        data, model = folder / 'observations', folder / 'native-model'
        sparse = write_colmap_observations(history, self.intrinsics, data, rotation_to_quaternion=rotmat2qvec)
        initialization = write_initialization_ply(sparse / 'points3D.ply', self.scene_bbox, self.num_init_points, self.seed)
        (folder / 'initialization.json').write_text(json.dumps(initialization, indent=2))
        count = self.train_iterations if self.train_iterations is not None else 100 * len(history)
        command = [sys.executable, str(Path(self.repo_root) / 'train.py'), '-s', str(data.resolve()),
                   '-m', str(model.resolve()), '--iterations', str(count), '--save_iterations', str(count),
                   '--test_iterations', str(count), '--checkpoint_iterations', str(count),
                   '--port', '0', '--resolution', '1', '--quiet']
        (folder / 'public_component_contract.json').write_text(json.dumps(dict(self.contract, command=command,
            source=source_receipt(self.repo_root, ['train.py', 'active/H_reg.py', 'scene/dataset_readers.py'])), indent=2))
        # Original trainer owns initialization, optimizer, densification and native save.
        # A failed native invocation is a failed gate, never a custom-SGD fallback.
        run_native_trainer(command, self.repo_root, folder / 'trainer.log', self._acquisition_deadline,
                           folder / 'trainer_operation.json')
        self._check_deadline()
        gaussians = GaussianModel(3)
        # Original train.py resume API preserves active SH degree and optimizer
        # state. PLY reload would wrongly activate every stored SH band.
        opt_parser = ArgumentParser(); opt_group = OptimizationParams(opt_parser)
        native_options = opt_group.extract(opt_parser.parse_args([]))
        native_options.iterations = count
        restore_native_training_checkpoint(gaussians, native_options, model / ('chkpnt%d.pth' % count), count)
        self._model = gaussians
        intr = self.intrinsics
        fovx = float(2 * np.arctan(intr.width / (2 * intr.fx)))
        fovy = float(2 * np.arctan(intr.height / (2 * intr.fy)))
        def camera(pose, image, uid):
            w2c = np.linalg.inv(pose_to_c2w_cv(pose))
            return Camera(colmap_id=uid, R=w2c[:3, :3].T, T=w2c[:3, 3], FoVx=fovx, FoVy=fovy,
                          image=image, gt_alpha_mask=None, image_name=str(uid), uid=uid)
        train = [camera(r.pose, torch.from_numpy(np.asarray(Image.open(r.rgb_path).convert('RGB'),
                         dtype=np.float32) / 255.).permute(2, 0, 1), i) for i, r in enumerate(history)]
        blank = torch.zeros(3, intr.height, intr.width)
        pool = [camera(p, blank, 10000 + i) for i, p in enumerate(candidates)]
        # The native selector's own scene protocol, with no hidden test images.
        class ObservedScene:
            def get_candidate_set(self): return list(range(len(pool)))
            def getTrainCameras(self): return train
            def getTestCameras(self): return []
            def getCandidateCameras(self): return pool
        parser = ArgumentParser(); group = PipelineParams(parser); pipe = group.extract(parser.parse_args([]))
        args = Namespace(seed=self.seed, reg_lambda=1e-6, I_test=False, I_acq_reg=False, filter_out_grad=['rotation'])
        selection = dict(operation='native_HRegSelector', status='running',
                         deadline_monotonic_s=self._acquisition_deadline, started_monotonic_s=time.monotonic())
        operation_path = folder / 'selector_operation.json'
        operation_path.write_text(json.dumps(selection, indent=2))
        chosen = select_under_deadline(
            lambda exit_func: HRegSelector(args).nbvs(gaussians, ObservedScene(), 1, pipe,
                                                      torch.zeros(3, device='cuda'), exit_func=exit_func),
            self._expired, self._check_deadline, selection, operation_path)
        selection.update(status='completed', selected_index=int(chosen[0]), ended_monotonic_s=time.monotonic())
        operation_path.write_text(json.dumps(selection, indent=2))
        return int(chosen[0])

    def export_reconstruction(self, directory):
        return _export_public_gaussians(self._model, directory, 'fisherrf', self.contract)


def decode_native_ply_vertex(vertex):
    """Decode the published 3DGS PLY schema on CPU; never inspect native state.

    Native save_ply stores log scale, opacity logits, unnormalised WXYZ
    quaternions and channel-major SH coefficients. Degree here describes all
    stored coefficients; the file does not expose an active training degree.
    """
    names = vertex.dtype.names or ()
    def columns(keys):
        if any(key not in names for key in keys):
            raise ValueError('native PLY is missing required public fields')
        return np.stack([vertex[key] for key in keys], axis=1).astype(np.float64)
    def numbered(prefix):
        keys = sorted((key for key in names if key.startswith(prefix)), key=lambda key: int(key[len(prefix):]))
        if keys != [prefix + str(i) for i in range(len(keys))]:
            raise ValueError('native PLY coefficient indices are not contiguous')
        return keys
    xyz = columns(['x', 'y', 'z'])
    log_scale = columns(numbered('scale_'))
    quaternion = columns(numbered('rot_'))
    dc = columns(numbered('f_dc_'))
    rest_keys = numbered('f_rest_')
    if log_scale.shape[1] != 3 or quaternion.shape[1] != 4 or dc.shape[1] != 3 or len(rest_keys) % 3:
        raise ValueError('unsupported native PLY parameter shape')
    coefficients = 1 + len(rest_keys) // 3
    degree = math.isqrt(coefficients) - 1
    if (degree + 1) ** 2 != coefficients:
        raise ValueError('native PLY SH coefficient count is not a complete degree')
    rest = columns(rest_keys).reshape(len(vertex), 3, coefficients - 1).transpose(0, 2, 1) if rest_keys else np.empty((len(vertex), 0, 3))
    harmonics = np.concatenate([dc[:, None, :], rest], axis=1)
    logits = columns(['opacity'])
    raw = [xyz, log_scale, quaternion, harmonics, logits]
    if not len(vertex) or any(not np.isfinite(array).all() for array in raw):
        raise ValueError('native PLY is empty or nonfinite')
    norm = np.linalg.norm(quaternion, axis=1, keepdims=True)
    if np.any(norm <= 0):
        raise ValueError('native PLY contains zero quaternion')
    with np.errstate(over='ignore', under='ignore'):
        scales = np.exp(log_scale)
        # Stable sigmoid exactly expresses the native opacity activation.
        opacity = np.exp(-np.logaddexp(0., -logits))
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError('native PLY activated scale is invalid')
    return dict(centers=xyz, scales=scales, rotations=quaternion / norm,
                opacities=opacity, harmonics=harmonics, degree=degree)


def _export_public_gaussians(model, directory, method, contract):
    if model is None:
        raise ValueError('no completed native training output is available')
    from plyfile import PlyData
    from activebench.native import save_gaussians
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    native_file = directory / 'native.ply'
    # Public native save is the sole output boundary. No model attribute reads.
    model.save_ply(str(native_file))
    arrays = decode_native_ply_vertex(PlyData.read(str(native_file))['vertex'].data)
    return save_gaussians(directory, **arrays, metadata=dict(method=method, model='published_component_output',
        blackbox_contract=contract, public_output='native.ply',
        native_ply_sha256=hashlib.sha256(native_file.read_bytes()).hexdigest(),
        sh_degree_scope='all coefficients stored by native public PLY'))
