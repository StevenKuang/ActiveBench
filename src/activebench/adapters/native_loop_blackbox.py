"""Native mapper.run composition with explicitly declared execution-pose adaptation.

This is an additive trial adapter, not a replacement for historical adapters.
Native imports happen inside the method worker on its original environment.
"""
from dataclasses import dataclass
from pathlib import Path
import os
import importlib
import json
import math
import queue
import random
import sys
import threading
import time

import numpy as np

from activebench.api import AgentAction, MethodInfo
from activebench.convention import WORLD_YUP_TO_ZUP, pose_to_c2w_cv, c2w_cv_to_pose, world_bounds_to_zup


class UnsupportedExecutionFeedback(RuntimeError):
    """The released planner has no public interface for this actual endpoint."""


class _EndNative(BaseException):
    pass


def _array(value):
    """Convert a public path output without modifying its storage."""
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.array(value, dtype=np.float64, copy=True)


@dataclass
class _Capture:
    path: np.ndarray
    requested: np.ndarray


@dataclass
class _CandidateMask:
    c2w_cv: np.ndarray


class NativeLoopChannel:
    """Single native owner, one immutable path request and one real observation reply."""
    def __init__(self, *, deadline, record=None, execution_pose_feedback='observed_pose_v1'):
        if execution_pose_feedback not in ('observed_pose_v1', 'require_exact_v1'):
            raise ValueError('unknown execution pose feedback policy')
        self.execution_pose_feedback = execution_pose_feedback
        self.pose_feedback = None
        self.deadline = deadline
        self.requests, self.replies = queue.Queue(maxsize=1), queue.Queue(maxsize=1)
        self.stopped = threading.Event()
        self.pending_path = None
        self.record = record or (lambda row: None)

    def alive(self):
        return not self.stopped.is_set() and time.monotonic() < self.deadline

    def record_path(self, path):
        array = _array(path)
        if array.ndim != 3 or array.shape[1:] != (4, 4) or not len(array) or not np.isfinite(array).all():
            raise ValueError('native public path must be a nonempty finite Nx4x4 output')
        self.pending_path = array
        self.record(dict(event='native_public_path', samples=len(array), path=array.tolist(),
                         first_point_preserved=True, schedule='endpoint_blocking'))

    def query_mask(self, c2w_cv):
        if not self.alive():
            raise _EndNative()
        self.requests.put(_CandidateMask(_array(c2w_cv)))
        while self.alive():
            try:
                result = self.replies.get(timeout=.05)
                if isinstance(result, BaseException):
                    raise result
                return result
            except queue.Empty:
                pass
        raise _EndNative()

    def capture(self, requested):
        target = _array(requested)
        if target.shape != (4, 4) or not np.isfinite(target).all():
            raise ValueError('native simulate requested an invalid pose')
        if self.pending_path is None:
            raise RuntimeError('native simulate before public recorder.update_path')
        path = self.pending_path
        if not np.allclose(target, path[-1], atol=1e-6, rtol=0):
            raise RuntimeError('native endpoint simulate differs from public path endpoint')
        if not self.alive():
            raise _EndNative()
        self.requests.put(_Capture(path.copy(), target.copy()))
        while self.alive():
            try:
                observation = self.replies.get(timeout=.05)
                break
            except queue.Empty:
                pass
        else:
            raise _EndNative()
        actual = WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(observation.pose)
        if not np.isfinite(actual).all():
            raise ValueError('actual observation pose is nonfinite')
        distance = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
        cosine = np.clip((np.trace(actual[:3, :3].T @ target[:3, :3]) - 1.) / 2., -1., 1.)
        angle = float(np.arccos(cosine))
        self.record(dict(event='actual_capture', time_s=observation.time,
                         requested=target.tolist(), actual=actual.tolist(),
                         position_error_m=distance, rotation_error_rad=angle))
        # Only float32 serialization roundoff, never a physical arrival allowance.
        numeric_atol = 8 * np.finfo(np.float32).eps * max(1., float(np.abs(target).max()))
        if self.execution_pose_feedback == 'observed_pose_v1':
            if self.pose_feedback is None:
                raise RuntimeError('observed_pose_v1 native planner feedback callback is absent')
            self.pose_feedback(actual.copy())
            self.record(dict(event='adapter_execution_pose_feedback', policy=self.execution_pose_feedback,
                             source='declared_observation_pose', adaptation='direct planner.pose assignment; no native public setter',
                             actual=actual.tolist(), requested=target.tolist(),
                             position_error_m=distance, rotation_error_rad=angle,
                             platform_collision_feedback_used=False))
        elif not np.allclose(actual, target, rtol=0., atol=numeric_atol):
            raise UnsupportedExecutionFeedback(
                'unsupported_execution_feedback: requested endpoint not reached '
                f'(position {distance:.6g} m, rotation {angle:.6g} rad); native pose untouched')
        return observation


class PublicRecorderBridge:
    """The load_recorder interface; native recording delegates to original recorder."""
    def __init__(self, native, channel, *, budget_units='virtual_seconds', preserve_horizon_limit=False):
        self.native, self.channel = native, channel
        self.budget_units = budget_units
        self.preserve_horizon_limit = preserve_horizon_limit
        if budget_units not in ('virtual_seconds', 'views'):
            raise ValueError('unknown native recorder budget units')

    def __getattr__(self, name):
        return getattr(self.native, name)

    @property
    def is_alive(self):
        # R3CON budget_type=1 is a native view-count limit, not virtual time.
        return self.channel.alive() and (self.budget_units != 'views' or self.native.is_alive)

    def keep_running(self, n_done):
        # TRACE max_horizons is algorithm termination and must remain native-owned.
        if self.preserve_horizon_limit:
            return self.channel.alive() and self.native.keep_running(n_done)
        return self.is_alive

    def update_path(self, path, path_length):
        self.channel.record_path(path)
        return self.native.update_path(path, path_length)

    def update_time(self, item, value):
        # Native diagnostics only; the common wall deadline charges all work once.
        return self.native.update_time(item, value)


class PublicSimulatorBridge:
    """Real RGB-D/pose delivery and separately declared candidate-mask queries."""
    def __init__(self, observation, bbox, channel, *, depth_range, method, candidate_query=None,
                 has_missing_surface=False):
        import torch
        self.resolution = np.array([observation.intrinsics.height, observation.intrinsics.width])
        h, w = self.resolution
        k = observation.intrinsics
        # Platform pixels use integer center coordinates; native UV is (index+.5)/size.
        # Shift the principal point into that normalized boundary-coordinate convention.
        self.intrinsic = torch.tensor([[k.fx / w, 0., (k.cx + .5) / w],
                                       [0., k.fy / h, (k.cy + .5) / h], [0., 0., 1.]], dtype=torch.float32)
        self.bbox, self.channel = world_bounds_to_zup(bbox), channel
        self.depth_range, self.method = list(depth_range), method
        self.has_missing_surface, self.candidate_query = has_missing_surface, candidate_query
        self.valid_mask = None  # R3CON native simulator's declared default
        if method == 'r3con-pano':
            # Public simulator dataframe schema: normalized pixel-centre (x,y), row-major.
            yy, xx = torch.meshgrid((torch.arange(int(h)) + .5) / int(h),
                                    (torch.arange(int(w)) + .5) / int(w), indexing='ij')
            self.xy_ray = torch.stack((xx, yy), dim=-1).reshape(int(h) * int(w), 1, 2)

    def simulate(self, c2w, valid_mask_only=False, require_gt=False):
        import torch
        if require_gt:
            raise ValueError('evaluation-only require_gt simulator call is unsupported')
        if valid_mask_only:
            if not self.has_missing_surface or self.candidate_query is None:
                raise RuntimeError('undeclared candidate_depth service request')
            return self.channel.query_mask(WORLD_YUP_TO_ZUP.T @ _array(c2w))
        observation = self.channel.capture(c2w)
        if any(v is None for v in (observation.rgb, observation.depth, observation.pose, observation.intrinsics)):
            raise ValueError('native loop requires genuine posed calibrated RGB-D')
        depth = np.asarray(observation.depth, np.float32).copy()
        invalid = ~np.isfinite(depth) | (depth <= 0)
        depth[(depth <= self.depth_range[0]) | (depth >= self.depth_range[1])] = -1.
        depth[invalid] = -1. if self.method == 'r3con-pano' else -2.
        frame = dict(extrinsic=torch.from_numpy((WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(observation.pose)).astype(np.float32)),
                    intrinsic=self.intrinsic,
                    rgb=torch.from_numpy(np.asarray(observation.rgb[..., :3], np.float32).copy() / 255.).permute(2, 0, 1),
                    depth=torch.from_numpy(depth).unsqueeze(0), depth_range=torch.tensor(self.depth_range))
        if self.method == 'r3con-pano':
            frame['uv'] = self.xy_ray
        return frame


class NativeLoopBlackboxAgent:
    """Retain native loop and document the necessary actual-execution pose assignment."""
    def __init__(self, method, scene_bbox, repo_root=None, output_dir=None, device='cuda',
                 planner_config=None, native_overrides=None, depth_range=(0., 5.),
                 has_missing_surface=False, operation_timeout_s=120., max_duration_s=300.,
                 execution_pose_feedback='observed_pose_v1'):
        if method not in ('activegs', 'r3con-pano', 'trace'):
            raise ValueError('unknown native-loop method')
        # Same source resolution as the released-loop adapters (adapters/activegs.py, r3con.py, trace.py): the
        # declared *_REPO environment of the method image, else the workstation checkouts / the local R3CON fork.
        from activebench.runtime import external_repo
        defaults = {'activegs': os.environ.get('ACTIVEGS_REPO', str(Path.home() / 'Projects/active-gs')),
                    'r3con-pano': external_repo('R3CON'),
                    'trace': os.environ.get('TRACE_REPO', str(Path.home() / 'Projects/trace-active-reconstruction'))}
        self.method, self.repo_root = method, Path(repo_root or defaults[method]).absolute()
        self.scene_bbox, self.device = scene_bbox, device
        self.output_dir = Path(output_dir) if output_dir else None
        self.planner_config = planner_config or {'activegs': 'confidence', 'r3con-pano': 'confidence_pano',
                                                  'trace': 'trace_default'}[method]
        self.native_overrides = dict(native_overrides or {})
        if execution_pose_feedback not in ('observed_pose_v1', 'require_exact_v1'):
            raise ValueError('unknown execution pose feedback policy')
        self.execution_pose_feedback = execution_pose_feedback
        self.depth_range, self.has_missing_surface = depth_range, has_missing_surface
        self.operation_timeout_s, self.max_duration_s = float(operation_timeout_s), float(max_duration_s)
        self._thread, self._channel, self._waiting, self._error = None, None, False, None
        self._deadline, self._clearance, self._scene_query = None, None, None
        self._mapper, self._recorder, self._native_cfg = None, None, None
        self._rows = []

    def info(self):
        return MethodInfo(name=self.method, protocol='native_mapper_run_bridge_v1', needs_depth=True,
                          conda_env={'activegs': 'activegs', 'trace': 'trace', 'r3con-pano': 'r3con'}[self.method],
                          native_reconstruction=None if self.method == 'r3con-pano' else 'gaussians',
                          required_priors=['workspace_bounds'],
                          required_services=['candidate_depth'] if self.has_missing_surface else [])

    def _record(self, row):
        self._rows.append(row)
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with (self.output_dir / 'native-loop.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')

    def set_scene_query(self, callback):
        self._scene_query = callback

    def configure_embodiment(self, limits):
        if self._thread is not None:
            raise RuntimeError('native configuration must precede initialization')
        if self._clearance is not None:
            raise RuntimeError('embodiment already configured')
        if 'body_radius_m' not in limits:
            return []
        self._clearance = float(limits['body_radius_m']) + float(limits.get('contact_margin_m', 0.))
        if not math.isfinite(self._clearance) or self._clearance <= 0:
            raise ValueError('native safety_margin must be finite positive')
        return [k for k in ('body_radius_m', 'contact_margin_m') if k in limits]

    def reset(self, seed, task=None):
        if self._thread is not None:
            raise RuntimeError('one native loop per worker; do not reset a live/completed loop')
        self.seed = int(seed)

    def realtime_capabilities(self):
        return dict(execution='legacy_blocking', legacy_runtime_hooks='deadline_close_v1')

    def set_acquisition_deadline(self, deadline_monotonic_s):
        value = float(deadline_monotonic_s)
        if not math.isfinite(value):
            raise ValueError('acquisition deadline must be finite')
        if self._deadline is not None and value != self._deadline:
            raise ValueError('acquisition deadline changed during native loop')
        self._deadline = value

    def begin_episode(self, context):
        self.set_acquisition_deadline(context['deadline_monotonic_s'])

    def _compose_configuration(self, observation):
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        root = self.repo_root.resolve()
        with initialize_config_dir(config_dir=str(root / 'config'), version_base=None):
            cfg = compose(config_name='main', overrides=['planner=' + self.planner_config])
        cfg.use_gui = False
        for key, value in self.native_overrides.items():
            if key == 'planner.init_pose':
                raise ValueError('planner.init_pose is supplied only by the actual initial observation')
            if not (key.startswith('planner.') or key.startswith('mapper.') or key.startswith('experiment.')):
                raise ValueError('only explicit native planner/mapper/experiment config overrides are allowed')
            if OmegaConf.select(cfg, key, default='__MISSING__') == '__MISSING__':
                raise ValueError('unknown native configuration key: ' + key)
            OmegaConf.update(cfg, key, value, merge=False)
        cfg.planner.init_pose = (WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(observation.pose)).tolist()
        self._config_original_safety_margin = float(cfg.mapper.voxel_map.safety_margin)
        if self._clearance is not None:
            # The platform clearance is a lower bound, never a replacement: the releases turn the margin into a
            # structuring element of margin / voxel cells, so 0.155 m on the 0.2 m lattice is a single cell and
            # would remove the released 0.3 m inflation of ActiveGS / R3CON.
            cfg.mapper.voxel_map.safety_margin = max(self._config_original_safety_margin, self._clearance)
        return cfg

    def _create_native(self, observation):
        import torch
        from omegaconf import OmegaConf
        root = self.repo_root.resolve()
        # Native methods own their import namespace in independent original-env workers.
        for name in ('mapping', 'planning', 'utils'):
            existing = sys.modules.get(name)
            if existing is not None and (not getattr(existing, '__file__', None)
                                         or not Path(existing.__file__).resolve().is_relative_to(root)):
                raise RuntimeError('native import namespace already belongs to another repository: ' + name)
        sys.path.insert(0, str(root))
        cfg = self._compose_configuration(observation)
        original = self._config_original_safety_margin
        random.seed(getattr(self, 'seed', 0)); np.random.seed(getattr(self, 'seed', 0)); torch.manual_seed(getattr(self, 'seed', 0))
        mapper = importlib.import_module('mapping').get_mapper(cfg, torch.device(self.device))
        planner = importlib.import_module('planning').get_planner(cfg, torch.device(self.device))
        # Explicit trial adaptation: the releases provide no actual-execution pose setter.
        # Match the documented historical pose_sync_v2 convention using only declared GT pose.
        def apply_observed_pose(actual):
            planner.pose = torch.from_numpy(actual.astype(np.float32))
        self._channel.pose_feedback = apply_observed_pose
        recorder_type = importlib.import_module('utils.common').MissionRecorder
        destination = self.output_dir or Path('native-loop-output')
        destination.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, destination / 'native-effective-config.yaml')
        (destination / 'native').mkdir(parents=True, exist_ok=True)
        native_recorder = recorder_type(str(destination / 'native'), cfg.experiment)
        simulator = PublicSimulatorBridge(observation, self.scene_bbox, self._channel, depth_range=self.depth_range,
                                          method=self.method, candidate_query=self._scene_query,
                                          has_missing_surface=self.has_missing_surface)
        budget_units = 'views' if self.method == 'r3con-pano' and cfg.experiment.get('budget_type', 0) else 'virtual_seconds'
        preserve_horizons = self.method == 'trace' and cfg.experiment.get('max_horizons', None) is not None
        recorder = PublicRecorderBridge(native_recorder, self._channel, budget_units=budget_units,
                                        preserve_horizon_limit=preserve_horizons)
        mapper.load_simulator(simulator); mapper.load_recorder(recorder); mapper.load_planner(planner)
        if self.method == 'r3con-pano':
            mapper.load_metric_processor(cfg)
        self._native_cfg = cfg
        self._record(dict(event='native_loop_composed', method=self.method, repo_root=str(root),
                          planner_config=self.planner_config, native_loop='mapper.run',
                          original_safety_margin_m=original, effective_safety_margin_m=float(cfg.mapper.voxel_map.safety_margin),
                          native_budget_units=budget_units, native_budget=cfg.experiment.budget,
                          native_max_horizons=cfg.experiment.get('max_horizons', None),
                          native_count_termination_preserved=True,
                          budget_clock_override='virtual_seconds_only_to_common_monotonic_deadline',
                          clearance_scope='native configuration only: max(released margin, platform clearance); original dilation '
                                          'kernel unchanged',
                          observation_schedule='native_per_pose_blocking' if self.method == 'trace' else 'native_endpoint_blocking',
                          depth_delivery='genuine platform depth; no native synthetic depth-noise injection',
                          execution_feedback=self.execution_pose_feedback,
                          execution_feedback_adaptation='direct planner.pose synchronization because no native public setter',
                          pure_black_box=False))
        return mapper, recorder

    def _run_native(self, observation):
        try:
            self._mapper, self._recorder = self._create_native(observation)
            self._mapper.run()
        except _EndNative:
            self._record(dict(event='native_loop_stopped', reason='common_deadline_or_close',
                              no_fabricated_capture=True))
        except BaseException as error:
            self._error = error
            self._record(dict(event='native_loop_error', error=type(error).__name__, message=str(error)))
        finally:
            self._channel.stopped.set()

    def act(self, observation):
        if self.method == 'trace':
            raise RuntimeError('blocked_acquisition: TRACE native horizon requires real per-pose observations '
                               'during one continuous path; standard blocking act cannot provide them without '
                               'stop-and-go or delayed horizon mapping; no substitute adapter is run')
        if any(v is None for v in (observation.rgb, observation.depth, observation.pose, observation.intrinsics)):
            raise ValueError('native loop requires posed calibrated RGB-D')
        if self._thread is None:
            if self._deadline is None:
                raise RuntimeError('native-loop adapter requires public common acquisition deadline setter')
            self._channel = NativeLoopChannel(deadline=self._deadline, record=self._record,
                                              execution_pose_feedback=self.execution_pose_feedback)
            self._thread = threading.Thread(target=self._run_native, args=(observation,), name='native-mapper-owner', daemon=True)
            self._thread.start()
        elif self._waiting:
            self._channel.replies.put(observation, timeout=1.)
            self._waiting = False
        end = min(time.monotonic() + self.operation_timeout_s, self._deadline)
        while time.monotonic() < end:
            if self._error is not None:
                raise RuntimeError('native mapper.run failed: ' + str(self._error)) from self._error
            try:
                request = self._channel.requests.get(timeout=.05)
                if isinstance(request, _CandidateMask):
                    from activebench.adapters.scene_query import candidate_depth
                    try:
                        result = candidate_depth(self._scene_query, request.c2w_cv) > 0
                    except BaseException as error:
                        self._channel.replies.put(error, timeout=1.)
                        raise
                    self._channel.replies.put(result, timeout=1.)
                    continue
                poses = [c2w_cv_to_pose(WORLD_YUP_TO_ZUP.T @ matrix) for matrix in request.path]
                for matrix, pose in zip(request.path, poses):
                    roundtrip = WORLD_YUP_TO_ZUP @ pose_to_c2w_cv(pose)
                    atol = 8 * np.finfo(np.float32).eps * max(1., float(np.abs(matrix).max()))
                    if not np.allclose(matrix, roundtrip, rtol=0., atol=atol):
                        raise ValueError('unsupported native path attitude: yaw/pitch action cannot preserve full SE3')
                self._waiting = True
                return AgentAction.trajectory(poses, capture_mode='last')
            except queue.Empty:
                if self._channel.stopped.is_set():
                    if self._error is not None:
                        raise RuntimeError('native mapper.run failed: ' + str(self._error)) from self._error
                    return AgentAction.done()
        if time.monotonic() >= self._deadline:
            self._channel.stopped.set()
            return AgentAction.done()
        raise TimeoutError('native loop did not produce public path before operation timeout')

    def close(self, timeout_s=5., deadline_monotonic_s=None):
        if self._channel:
            self._channel.stopped.set()
        if deadline_monotonic_s is not None:
            timeout_s = max(0., float(deadline_monotonic_s) - time.monotonic())
        if self._thread:
            self._thread.join(timeout=float(timeout_s))
        clean = self._thread is None or not self._thread.is_alive()
        self._record(dict(event='native_loop_close', clean=clean, native_exception=None if self._error is None else repr(self._error)))
        if not clean:
            raise TimeoutError('native loop still running; Python cannot cancel native GPU operations')
        return dict(clean=clean)

    def close_streaming(self, *args, **kwargs):
        return self.close(**{k:v for k,v in kwargs.items() if k == 'deadline_monotonic_s'})

    def export_reconstruction(self, directory):
        if self.method == 'r3con-pano':
            raise RuntimeError('native R3CON renderability loop has no qualified Gaussian export interface; '
                               'no internal hash-map conversion or proxy reconstruction supplied')
        # Legacy terminal export invokes this public hook before process teardown.
        # Stop only at bridge boundaries; never read a map concurrently with native work.
        self.close(timeout_s=5.)
        if self._mapper is None:
            raise RuntimeError('no initialized native mapper')
        # current_map and activated getters are native public output properties.
        model = self._mapper.current_map[0]
        self._recorder.save_map(model, 'terminal')
        from activebench.native import save_gaussians
        return save_gaussians(directory, centers=model.get_means, scales=model.get_scales,
                              rotations=model.get_rotations, opacities=model.get_opacities,
                              colors=model.get_harmonics[:, 0, :], transform=WORLD_YUP_TO_ZUP.T,
                              metadata=dict(method=self.method, model='native_mapper_run_public_map_getters',
                                            native_loop=True, additional_training=False))


def build_activegs(options):
    return NativeLoopBlackboxAgent(method='activegs', **options)


def build_r3con(options):
    return NativeLoopBlackboxAgent(method='r3con-pano', **options)


def build_trace(options):
    return NativeLoopBlackboxAgent(method='trace', **options)


for factory in (build_activegs, build_r3con, build_trace):
    factory.activebench_factory_inputs = {'schema': 'activebench_factory_inputs_v1', 'requires': ['scene_bbox']}
