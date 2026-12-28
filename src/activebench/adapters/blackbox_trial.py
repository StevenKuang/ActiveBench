"""Additive trial factories; native methods remain opaque beyond declared APIs."""
import math

from activebench.adapters.pool_adapter_v2 import PitchEnvelopePoolAgent


class PublicComponentPool(PitchEnvelopePoolAgent):
    """Benchmark-owned candidate policy around a declared public selector component."""
    def realtime_capabilities(self):
        return dict(execution='legacy_blocking', legacy_runtime_hooks='deadline_close_v1',
                    legacy_deadline_censoring='component_acquisition_deadline_v1')

    def set_acquisition_deadline(self, deadline):
        self.selector.set_acquisition_deadline(deadline)

    def close(self, timeout_s=5.):
        callback = getattr(self.selector, 'close', None)
        return callback(timeout_s=timeout_s) if callable(callback) else dict(clean=True)


def build_component(options, method):
    from activebench.adapters.component_blackbox import GavisPublicSelector, FisherRFPublicSelector
    from activebench.common.camera import CameraIntrinsics
    cls = {'gavis': GavisPublicSelector, 'fisherrf': FisherRFPublicSelector}[method]
    kwargs = {key: options[key] for key in ('repo_root', 'seed', 'train_iterations', 'output_dir') if key in options}
    if method == 'gavis' and 'use_depth' in options:
        kwargs['use_depth'] = options['use_depth']
    if method == 'gavis' and 'single_center_extent_fallback' in options:
        kwargs['single_center_extent_fallback'] = options['single_center_extent_fallback']
    if method == 'fisherrf' and 'num_init_points' in options:
        kwargs['num_init_points'] = options['num_init_points']
    selector = cls(CameraIntrinsics.from_hfov(int(options['width']), int(options['height']), float(options['hfov'])),
                   options['scene_bbox'], **kwargs)
    return PublicComponentPool(selector=selector, name=method + '-public-components-v1',
        needs_depth=method == 'gavis', pool_mode='local', scene_bbox=options['scene_bbox'],
        radius=float(options.get('pool_radius', 2.)), sample_num=int(options.get('pool_sample_num', 50)),
        seed=int(options.get('seed', 0)))


class RandomPublicAdapter:
    """Only the reference RandomAgent constructor/reset/act interfaces are used."""
    def __init__(self, **options):
        self.options = {key: options[key] for key in ('step_size', 'min_clearance', 'max_pitch') if key in options}
        self.seed, self.task, self.agent = 0, None, None
        self._construct()

    def _construct(self):
        from activebench.baselines import RandomAgent
        self.agent = RandomAgent(**self.options)
        self.agent.reset(self.seed, self.task)

    def info(self):
        return self.agent.info()

    def realtime_capabilities(self):
        # Preserve the original reference baseline's observation cadence.
        return dict(execution='legacy_blocking', legacy_observation_contract='latest_periodic_v1')

    def reset(self, seed, task=None):
        self.seed, self.task = int(seed), task
        self._construct()

    def configure_embodiment(self, limits):
        if 'min_pitch_rad' not in limits:
            return []
        low, high = float(limits['min_pitch_rad']), float(limits['max_pitch_rad'])
        if not low <= 0 <= high:
            return []
        self.options['max_pitch'] = min(float(self.options.get('max_pitch', math.pi / 6)), -low, high)
        self._construct()  # setup only, before any decision; original constructor and reset
        return ['min_pitch_rad', 'max_pitch_rad']

    def act(self, observation):
        return self.agent.act(observation)
