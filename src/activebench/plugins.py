"""Load external ActiveAgent factories without importing them in the launcher."""

import importlib
import importlib.util
from pathlib import Path
from typing import Any, Dict

from activebench.api import MethodInfo

FACTORY_INPUT_POLICY = "realtime_factory_inputs_v1"
FACTORY_RESERVED_KEYS = frozenset({"start_pose", "scene_bbox", "candidate_positions",
    "surface_samples_path", "width", "height", "hfov"})
FACTORY_CALIBRATION_KEYS = frozenset({"width", "height", "hfov"})


def adapt_agent(agent):
    """Keep native platform agents unchanged; lazily bridge method-owned records."""
    info = agent.info()
    if isinstance(info, MethodInfo):
        return agent
    # A method package may keep its own record type and declare the bridge to the platform's (method_packages).
    from activebench.method_packages import agent_bridge
    bridge = agent_bridge(type(info))
    if bridge is not None:
        return bridge(agent)
    raise TypeError("agent.info() must return activebench.api.MethodInfo or a supported optional method record")


def provision_factory_inputs(options, declaration, *, source):
    """Enforce the trusted-loader constructor boundary before calling a factory."""
    if (not isinstance(declaration, dict)
            or set(declaration) != {"schema", "requires"}
            or declaration["schema"] != "activebench_factory_inputs_v1"
            or not isinstance(declaration["requires"], list)):
        raise ValueError("invalid activebench_factory_inputs declaration")
    requires = declaration["requires"]
    if any(not isinstance(key, str) or key not in FACTORY_RESERVED_KEYS for key in requires):
        raise ValueError("unknown reserved factory input declaration")
    if len(set(requires)) != len(requires):
        raise ValueError("duplicate factory input declaration")
    declared = set(requires)
    if declared & FACTORY_CALIBRATION_KEYS and not FACTORY_CALIBRATION_KEYS <= declared:
        raise ValueError("width, height and hfov must be declared together")
    missing = [key for key in requires if key not in options or options[key] is None]
    if missing:
        raise ValueError("missing required factory inputs: %s" % sorted(missing))
    delivered = sorted(declared)
    receipt = {"schema": "activebench_factory_input_receipt_v1",
        "policy": FACTORY_INPUT_POLICY, "declaration_source": source,
        "declared_keys": sorted(declared), "delivered_keys": delivered,
        "withheld_keys": sorted(set(options) & FACTORY_RESERVED_KEYS - declared),
        "sources": {key: "caller_supplied_unspecified" for key in delivered},
        "all_gt_overrides": []}
    return {key: value for key, value in options.items()
            if key not in FACTORY_RESERVED_KEYS or key in declared}, receipt


def validate_factory_inputs(info, options, receipt):
    """Check constructor privileges against the method's declared input contract."""
    if not isinstance(info, MethodInfo):
        raise TypeError("agent.info() must return activebench.api.MethodInfo")
    delivered = set(receipt["delivered_keys"])
    for key, prior in (("scene_bbox", "workspace_bounds"),
                       ("candidate_positions", "supplied_candidate_pool"),
                       ("surface_samples_path", "gt_surface_coverage_prior")):
        if key in delivered and prior not in info.required_priors:
            raise ValueError("factory input %s requires declared prior %s" % (key, prior))
    overrides = []
    if "start_pose" in delivered and info.pose_access != "gt":
        if options.get("input_mode", "minimal") != "all_gt":
            raise ValueError("factory start_pose requires pose_access='gt'")
        overrides.append("start_pose")
    if delivered & FACTORY_CALIBRATION_KEYS and not info.needs_intrinsics:
        if options.get("input_mode", "minimal") != "all_gt":
            raise ValueError("factory calibration requires needs_intrinsics=True")
        overrides.extend(sorted(FACTORY_CALIBRATION_KEYS))
    receipt["all_gt_overrides"] = overrides


def normalize_factory(value: str) -> str:
    """Accept ``package.module:factory`` or ``/path/agent.py:factory``."""
    module, separator, function = value.rpartition(":")
    if not separator or not module or not function.isidentifier():
        raise ValueError("external agent must be package.module:factory or /path/agent.py:factory")
    if module.endswith(".py"):
        path = Path(module).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        module = str(path)
    elif not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("invalid Python module in external agent: %s" % module)
    return module + ":" + function


def build_external(value: str, options: Dict[str, Any], *, allow_streaming: bool = False,
                   factory_input_policy=None, factory_input_receipt=None):
    if factory_input_policy not in (None, FACTORY_INPUT_POLICY):
        raise ValueError("unknown factory input policy: %s" % factory_input_policy)
    if factory_input_receipt is not None and not isinstance(factory_input_receipt, dict):
        raise TypeError("factory_input_receipt must be a dictionary")
    module_name, function = normalize_factory(value).rsplit(":", 1)
    if module_name.endswith(".py"):
        spec = importlib.util.spec_from_file_location("activebench_external_agent", module_name)
        module = importlib.util.module_from_spec(spec)
        # Dataclasses and other introspection need a registered module.
        import sys
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    factory = getattr(module, function)
    if not callable(factory):
        raise TypeError("external factory is not callable: %s" % value)
    constructor_options = dict(options)
    receipt = None
    if factory_input_policy is not None:
        declaration = getattr(factory, "activebench_factory_inputs",
            {"schema": "activebench_factory_inputs_v1", "requires": []})
        constructor_options, receipt = provision_factory_inputs(constructor_options,
            declaration, source="external_callable:" + normalize_factory(value))
    agent = adapt_agent(factory(constructor_options))
    required = ("info", "reset", "act")
    if allow_streaming:
        capability = getattr(agent, "realtime_capabilities", None)
        declared = capability() if callable(capability) else None
        if isinstance(declared, dict) and declared.get("execution") == "streaming":
            if declared.get("streaming_api") != "activebench_streaming_v1":
                raise TypeError("streaming external agent requires activebench_streaming_v1")
            required = ("info", "reset", "start_streaming", "begin_episode", "enqueue_sensor",
                        "plan", "on_action_feedback", "set_compute_enabled", "end_input", "close_streaming")
    for name in required:
        if not callable(getattr(agent, name, None)):
            raise TypeError("external agent must implement %s()" % name)
    info = agent.info()
    if not isinstance(info, MethodInfo):
        raise TypeError("agent.info() must return activebench.api.MethodInfo")
    if info.pose_access not in ("gt", "none"):
        raise ValueError("MethodInfo.pose_access must be 'gt' or 'none'")
    if receipt is not None:
        validate_factory_inputs(info, options, receipt)
        if factory_input_receipt is not None:
            factory_input_receipt.clear()
            factory_input_receipt.update(receipt)
    return agent
