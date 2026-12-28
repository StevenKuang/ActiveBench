"""Agent registry: build benchmark agents by name, in-process or in a worker.

The same factory runs on both sides of the RPC boundary, so ``options`` must
stay JSON-serializable. ``default_env`` names the conda env a method expects;
``None`` means the current interpreter is fine.

The entries below are the adapters of the published comparison and the agent of a
first flight. A method that lives in its own distribution adds its entries itself
(``activebench.method_packages``). A checkout may carry further entries in a module
``activebench.registry_archive``. Both are merged at the end of this module.
"""

import importlib
import importlib.util
from typing import Any, Dict, List, Optional

import numpy as np


def _build_random(options: Dict[str, Any]):
    from activebench.baselines import RandomAgent

    return RandomAgent()


def _build_blackbox_native(options, method):
    from activebench.adapters.native_loop_blackbox import NativeLoopBlackboxAgent
    kwargs = {key: options[key] for key in ('scene_bbox', 'repo_root', 'output_dir', 'device',
        'planner_config', 'native_overrides', 'depth_range', 'has_missing_surface', 'operation_timeout_s',
        'max_duration_s', 'execution_pose_feedback') if key in options}
    return NativeLoopBlackboxAgent(method=method, **kwargs)


def _build_blackbox_component(options, method):
    from activebench.adapters.blackbox_trial import build_component
    return build_component(options, method)


def _build_blackbox_random(options):
    from activebench.adapters.blackbox_trial import RandomPublicAdapter
    return RandomPublicAdapter(**options)


def _build_blackbox_unavailable(options, method):
    from activebench.adapters.component_blackbox import build_blocked_complete
    return build_blocked_complete(method, **options)


def _build_trace(options: Dict[str, Any]):
    from activebench.adapters.trace import TraceAgent

    kwargs = {k: options[k] for k in ("repo_root", "planner_config", "planner_overrides", "mapper_overrides",
                                      "depth_range", "device", "output_dir") if k in options}
    return TraceAgent(scene_bbox=options["scene_bbox"], **kwargs)


def _build_activegamer_adapter_v2(options: Dict[str, Any]):
    from activebench.adapters.activegamer_adapter_v2 import ActiveGAMERAdapterV2, RESOLVE_PER_SCENE

    removed = set(options) & {"workspace_bounds", "max_frames", "tracking_iterations"}
    if removed:
        raise ValueError("Removed experimental ActiveGAMER options: %s; use explicit upstream config_overrides" % sorted(removed))
    family = options.get("config_family", "replica_office0")
    if family == RESOLVE_PER_SCENE:
        raise ValueError("config_family %r must be resolved from the episode scene before construction" % family)
    kwargs = {k: options[k] for k in ("input_mode", "repo_root", "output_dir", "config_overrides") if k in options}
    return ActiveGAMERAdapterV2(scene_bbox=options["scene_bbox"], config_family=family, **kwargs)


def _build_magician_adapter_v3(options: Dict[str, Any]):
    from activebench.adapters.magician_adapter_v3 import MagicianAdapterV3

    samples = options.get("surface_samples_path")
    if not samples:
        raise ValueError(
            "magician-adapter-v3 needs surface_samples_path in --agent-options (GT surface npz; "
            "used for MAGICIAN's GT coverage printout only). Collision checks separately require "
            "the static_mesh_segment service.")
    return MagicianAdapterV3(
        scene_bbox=np.asarray(options["scene_bbox"], dtype=np.float64),
        surface_samples_path=str(samples),
        world_scale=options.get("world_scale"),
        beam_width=int(options.get("beam_width", 10)),
        beam_steps=int(options.get("beam_steps", 10)),
        max_captures=int(options.get("max_captures", 20)),
        seed=int(options.get("seed", 0)),
    )


def needs_global_candidate_pool(name: str, options: Dict[str, Any]) -> bool:
    """Whether the agent consumes benchmark-sampled NavMesh positions (no entry of this module does)."""
    return _ARCHIVE is not None and _ARCHIVE.needs_global_candidate_pool(name, options)


def method_owned_freshness(name: str) -> bool:
    """Whether a campaign cell of the agent keeps a freshness contract of its own (no entry of this module does)."""
    return _ARCHIVE is not None and _ARCHIVE.method_owned_freshness(name)


def provision_factory_options(name: str, options: Dict[str, Any]) -> Dict[str, Any]:
    """Withhold unused factory inputs; keep declared workspace bounds."""
    if name in _METHOD_PACKAGE_PROVISION:
        return _METHOD_PACKAGE_PROVISION[name](options)
    if _ARCHIVE is not None:
        provisioned = _ARCHIVE.provision_factory_options(name, options)
        if provisioned is not None:
            return provisioned
    if name in _REGISTRY and not needs_global_candidate_pool(name, options):
        return {k: v for k, v in options.items() if k != "candidate_positions"}
    return dict(options)


_REGISTRY: Dict[str, Dict[str, Any]] = {
    'random-public-v1': {'factory': _build_blackbox_random, 'default_env': None},
    'activegs-native-loop-v1': {'factory': lambda o: _build_blackbox_native(o, 'activegs'), 'default_env': 'activegs', 'native_reconstruction': 'gaussians'},
    'r3con-pano-native-loop-v1': {'factory': lambda o: _build_blackbox_native(o, 'r3con-pano'), 'default_env': 'r3con'},
    'gavis-public-api-v1': {'factory': lambda o: _build_blackbox_component(o, 'gavis'), 'default_env': 'gavis', 'native_reconstruction': 'gaussians'},
    'fisherrf-public-api-v1': {'factory': lambda o: _build_blackbox_component(o, 'fisherrf'), 'default_env': 'fisherrf', 'native_reconstruction': 'gaussians'},
    "random": {"factory": _build_random, "default_env": None},
    # TRACE (arXiv 2608.02304), released code spikelab-jhu/trace-active-reconstruction; docs/METHODS.md.
    "trace": {"factory": _build_trace, "default_env": "trace", "native_reconstruction": "gaussians"},
    # Adapter revisions of the released ActiveGAMER and MAGICIAN (docs/METHODS.md).
    "activegamer-adapter-v2": {"factory": _build_activegamer_adapter_v2, "default_env": "activegamer",
                               "native_reconstruction": "gaussians"},
    "magician-adapter-v3": {"factory": _build_magician_adapter_v3, "default_env": "magician",
                            "native_reconstruction": "points"},
}


def available_agents() -> List[str]:
    return sorted(_REGISTRY)


def default_env(name: str) -> Optional[str]:
    return _entry(name)["default_env"]


def required_clock_mode(name: str) -> Optional[str]:
    return _entry(name).get("required_clock_mode")


def native_reconstruction(name: str) -> Optional[str]:
    return _entry(name).get("native_reconstruction")




# Reviewed constructor requirements for the opt-in realtime loader only.
_REALTIME_FACTORY_INPUTS = {
    'random-public-v1': [],
    'activegs-native-loop-v1': ['scene_bbox'],
    'r3con-pano-native-loop-v1': ['scene_bbox'],
    'gavis-public-api-v1': ['scene_bbox', 'width', 'height', 'hfov'],
    'fisherrf-public-api-v1': ['scene_bbox', 'width', 'height', 'hfov'],
    "random": [],
    "activegamer-adapter-v2": ["scene_bbox"],
    "trace": ["scene_bbox"],
    "magician-adapter-v3": ["scene_bbox", "surface_samples_path"],
}

def build_agent(name: str, options: Dict[str, Any], *, allow_streaming: bool = False,
                factory_input_policy=None, factory_input_receipt=None):
    from activebench.plugins import (FACTORY_INPUT_POLICY, build_external,
        provision_factory_inputs, validate_factory_inputs, adapt_agent)
    if factory_input_policy not in (None, FACTORY_INPUT_POLICY):
        raise ValueError("unknown factory input policy: %s" % factory_input_policy)
    if factory_input_receipt is not None and not isinstance(factory_input_receipt, dict):
        raise TypeError("factory_input_receipt must be a dictionary")
    if ":" in name and (allow_streaming or factory_input_policy is not None):
        return build_external(name, options, allow_streaming=allow_streaming,
            factory_input_policy=factory_input_policy, factory_input_receipt=factory_input_receipt)
    entry = _entry(name)
    if factory_input_policy is None:
        return adapt_agent(entry["factory"](options))
    if name not in _REALTIME_FACTORY_INPUTS:
        raise ValueError("realtime constructor inputs have not been reviewed for %s" % name)
    constructor_options, receipt = provision_factory_inputs(options,
        {"schema": "activebench_factory_inputs_v1", "requires": _REALTIME_FACTORY_INPUTS[name]},
        source="registry:" + name)
    agent = adapt_agent(entry["factory"](constructor_options))
    validate_factory_inputs(agent.info(), options, receipt)
    if factory_input_receipt is not None:
        factory_input_receipt.clear()
        factory_input_receipt.update(receipt)
    return agent


def _entry(name: str) -> Dict[str, Any]:
    if ":" in name:
        from activebench.plugins import build_external, normalize_factory

        factory = normalize_factory(name)
        return {"factory": lambda options: build_external(factory, options), "default_env": None}
    if name not in _REGISTRY:
        raise KeyError(
            "unknown agent %r (available: %s)" % (name, ", ".join(available_agents()))
        )
    return _REGISTRY[name]


# The module of further entries where the checkout carries one (see the module docstring), else None.
_ARCHIVE: Any = None


def _merge_archive() -> None:
    """Add the entries of ``activebench.registry_archive`` where the checkout carries that module."""
    global _ARCHIVE
    if importlib.util.find_spec('activebench.registry_archive') is None:
        return
    archive = importlib.import_module('activebench.registry_archive')
    for name, entry in archive.ENTRIES.items():
        if name in _REGISTRY:
            raise ValueError("archived entry %r collides with a registered agent" % name)
        _REGISTRY[name] = entry
    for name, inputs in archive.REALTIME_FACTORY_INPUTS.items():
        if name in _REALTIME_FACTORY_INPUTS:
            raise ValueError("archived constructor inputs of %r collide with a registered agent" % name)
        _REALTIME_FACTORY_INPUTS[name] = inputs
    _ARCHIVE = archive


# Options provisioning declared by method packages, by registered name (provision_factory_options).
_METHOD_PACKAGE_PROVISION: Dict[str, Any] = {}


def _merge_method_packages() -> None:
    """Add the entries that installed method packages declared; an entry of this repository is never replaced."""
    from activebench import method_packages

    declared = method_packages.registration()
    for name, entry in declared.methods.items():
        if name in _REGISTRY:
            raise ValueError("method package entry %r collides with a registered agent" % name)
        _REGISTRY[name] = dict(entry)
    for name, inputs in declared.realtime_factory_inputs.items():
        _REALTIME_FACTORY_INPUTS[name] = list(inputs)
    _METHOD_PACKAGE_PROVISION.update(declared.provision_options)


_merge_archive()
_merge_method_packages()
