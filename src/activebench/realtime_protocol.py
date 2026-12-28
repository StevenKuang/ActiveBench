"""Contracts for the opt-in, measured-wall ActiveBench runtime.

These objects describe orchestration, not estimator state or method algorithms.
Times in requests are host monotonic seconds; source times are episode offsets.
"""
from dataclasses import asdict, dataclass, fields
from collections import deque
from collections.abc import Mapping
import json
import math
import hashlib
import os
from pathlib import Path
import stat
from types import MappingProxyType


PROTOCOL = "realtime_wall_v1"
SCHEMA = "activebench_runtime_v2"
ANCHOR_CONTRACT = "anchor_stationary_reject_v1"


def finite_time(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("%s must be finite" % name)
    return float(value)


EMBODIMENT_SCHEMA = "activebench_embodiment_limits_v1"
EMBODIMENT_FIELDS = {"schema", "max_speed_m_s", "max_yaw_rate_rad_s", "max_pitch_rate_rad_s"}
EMBODIMENT_OPTIONAL_FIELDS = {"body_radius_m", "contact_margin_m", "min_pitch_rad", "max_pitch_rad"}
# Camera pitch range (rad, positive looks up); declared only as a pair.
PITCH_RANGE_FIELDS = {"min_pitch_rad", "max_pitch_rad"}
# Declared embodiment dynamics (motion.dynamics; SI units), sent only when the scene declares them, all or none.
MOTION_DYNAMICS_MODELS = ("jerk_limited_bspline_v2", "jerk_limited_bspline_v3", "jerk_limited_bspline_v4")
CORNER_POLICIES = ("bspline_c2_v1",)
DYNAMICS_FIELDS = {"motion_dynamics_model", "max_acceleration_m_s2", "max_jerk_m_s3", "control_delay_s",
                   "max_yaw_acceleration_rad_s2", "max_pitch_acceleration_rad_s2", "corner_policy",
                   "corner_max_deviation_m", "corner_max_cut_distance_m", "corner_max_deflection_rad",
                   "corner_geometric_budget_fraction"}
DYNAMICS_STRING_FIELDS = {"motion_dynamics_model", "corner_policy"}
NONNEGATIVE_FIELDS = {"contact_margin_m", "control_delay_s", "corner_max_deflection_rad"}


def embodiment_limits(motion, *, collision_config=None, dynamics=None):
    """Executable SI limits; collision geometry itself never crosses this boundary.

    Passing the collision configuration is opt-in for historical callers. It
    resolves the actual executable sphere even when old motion YAML omitted it.
    Declared dynamics (an object with protocol_fields() or a mapping of the
    DYNAMICS_FIELDS) add their all-or-none group; without them the limits are
    unchanged.
    """
    limits = {"schema": EMBODIMENT_SCHEMA, "max_speed_m_s": finite_time(motion.speed, 'max_speed_m_s'),
              "max_yaw_rate_rad_s": finite_time(motion.yaw_rate, 'max_yaw_rate_rad_s'),
              "max_pitch_rate_rad_s": finite_time(motion.pitch_rate, 'max_pitch_rate_rad_s')}
    if getattr(motion, "body_radius", None) is not None:
        limits["body_radius_m"] = finite_time(motion.body_radius, 'body_radius_m')
    if getattr(motion, "pitch_range", None) is not None:
        limits["min_pitch_rad"], limits["max_pitch_rad"] = (finite_time(value, name) for value, name in
            zip(motion.pitch_range, ('min_pitch_rad', 'max_pitch_rad')))
    if collision_config is not None:
        if not isinstance(collision_config, Mapping):
            raise ValueError('collision config must be a mapping')
        radius = finite_time(collision_config.get('body_radius_m'), 'body_radius_m')
        margin = finite_time(collision_config.get('contact_margin_m'), 'contact_margin_m')
        if 'body_radius_m' in limits and limits['body_radius_m'] != radius:
            raise ValueError('motion body radius differs from collision body radius')
        limits.update(body_radius_m=radius, contact_margin_m=margin)
    if dynamics is not None:
        limits.update(dynamics.protocol_fields() if hasattr(dynamics, 'protocol_fields') else dict(dynamics))
    validate_embodiment(limits)
    return limits


def validate_embodiment(value):
    if (not isinstance(value, Mapping) or not EMBODIMENT_FIELDS <= set(value)
            or set(value) - EMBODIMENT_FIELDS - EMBODIMENT_OPTIONAL_FIELDS - DYNAMICS_FIELDS
            or value["schema"] != EMBODIMENT_SCHEMA):
        raise ValueError("embodiment must contain exactly the declared motion limits")
    if 'contact_margin_m' in value and 'body_radius_m' not in value:
        raise ValueError('contact margin requires a declared body radius')
    if PITCH_RANGE_FIELDS & set(value):
        if not PITCH_RANGE_FIELDS <= set(value):
            raise ValueError('pitch range requires both min_pitch_rad and max_pitch_rad')
        low, high = (finite_time(value[name], name) for name in ('min_pitch_rad', 'max_pitch_rad'))
        if not -math.pi / 2 <= low < high <= math.pi / 2:
            raise ValueError('pitch range must satisfy -pi/2 <= min < max <= pi/2')
    if DYNAMICS_FIELDS & set(value):
        if not DYNAMICS_FIELDS <= set(value):
            raise ValueError('motion dynamics limits must be declared together')
        if (value['motion_dynamics_model'] not in MOTION_DYNAMICS_MODELS
                or value['corner_policy'] not in CORNER_POLICIES):
            raise ValueError('unknown motion dynamics model or corner policy')
        if not 0 < finite_time(value['corner_geometric_budget_fraction'], 'corner_geometric_budget_fraction') < 1:
            raise ValueError('corner_geometric_budget_fraction must be in (0, 1)')
        if not finite_time(value['corner_max_deflection_rad'], 'corner_max_deflection_rad') <= 2 * math.pi / 3:
            raise ValueError('corner_max_deflection_rad must be in [0, 2 pi / 3]')
    for name in set(value) - {"schema"} - PITCH_RANGE_FIELDS - DYNAMICS_STRING_FIELDS:
        actual = finite_time(value[name], name)
        invalid = actual < 0 if name in NONNEGATIVE_FIELDS else actual <= 0
        if invalid:
            raise ValueError("embodiment limits must be positive")
    return value


POSE_SOURCE_AGE_POLICIES = ('bounded_v1', 'no_upper_bound_v1')
# stationary: a command is rejected once the camera moved after its anchor
# frame. anchored: camera-frame waypoints are resolved in the anchor frame's
# executed pose even if the camera moved since (no rebasing to the current pose);
# TTL, source age and deadline checks are unchanged.
ANCHOR_MOTION_POLICIES = ('stationary', 'anchored')
TERMINAL_OWNER_POLICIES = ('inherited_tag_v1', 'inherited_no_new_privs_v2')
CAPTURE_PERSISTENCE_POLICIES = ('inline_v1', 'causal_required_async_eval_v1', 'causal_required_async_sensor_v1')
# Required RGB/depth/IMU are written by a bounded writer off the owner thread;
# a packet is published (and consumable) only after its authenticated
# completion, in sequence order. Qualified in the 2026-10-24 campaign-v8 cohort.
DEFAULT_CAPTURE_PERSISTENCE_POLICY = 'causal_required_async_sensor_v1'
DEFAULT_SENSOR_WRITER_IO_WORKERS = 16


class _PolicyDefault:
    """Marks a field whose omitted value depends on another field."""
    __slots__ = ()

    def __repr__(self):
        return 'POLICY_DEFAULT'


POLICY_DEFAULT = _PolicyDefault()


@dataclass(frozen=True)
class RealtimeConfig:
    scheduling: str = "serial_wait"
    decision_hz: float = 2.0
    control_hz: float = 100.0
    rgb_hz: float = 10.0
    imu_hz: float = 100.0
    max_source_age_s: float = 2.0
    action_ttl_s: float = 2.0
    max_rgb_queue: int = 1200
    max_pending_messages: int = 256
    max_pending_bytes: int = 8388608
    setup_timeout_s: float = 120.0
    # Defaults since 2026-11-06: 60 s method/writer grace
    # after the deadline (was 1.0), the asynchronous required-sensor writer
    # (was inline_v1) with 32 jobs (was 16) and, for that policy, 16 IO workers
    # (was 1). Historical recipes that relied on the old implicit values must
    # state them; inline_v1 and causal_required_async_eval_v1 stay selectable.
    cleanup_grace_s: float = 60.0
    legacy_drain_timeout_s: float = 0.0
    cleanup_term_s: float = 1.0
    cleanup_kill_s: float = 1.0
    require_native_deadline_map: bool = False
    capture_persistence_policy: str = DEFAULT_CAPTURE_PERSISTENCE_POLICY
    evaluator_writer_max_jobs: int = 16
    evaluator_writer_max_bytes: int = 134217728
    evaluator_writer_io_workers: int = 1
    sensor_writer_max_jobs: int = 32
    sensor_writer_max_bytes: int = 134217728
    # Omitted: min(16, sensor_writer_max_jobs) under the asynchronous sensor
    # policy, 1 (the only supported count) under the other policies.
    sensor_writer_io_workers: int = POLICY_DEFAULT
    storage_writer_timing_max_events: int = 0
    evaluator_mask_storage_policy: str = "png_v1"
    planning_state_policy: str = "latest_ready_v1"
    pose_source_age_policy: str = "bounded_v1"
    anchor_motion_policy: str = "stationary"
    embodiment_policy: str = "disabled"
    terminal_owner_policy: str = "inherited_tag_v1"

    def __post_init__(self):
        if not isinstance(self.terminal_owner_policy, str) or self.terminal_owner_policy not in TERMINAL_OWNER_POLICIES:
            raise ValueError('unsupported terminal_owner_policy')
        if self.embodiment_policy not in ("disabled", "report_only_v1", "native_optional_v1"):
            raise ValueError("unsupported embodiment_policy")
        if self.anchor_motion_policy not in ANCHOR_MOTION_POLICIES:
            raise ValueError('unsupported anchor_motion_policy')
        if self.pose_source_age_policy not in POSE_SOURCE_AGE_POLICIES:
            raise ValueError('unsupported pose_source_age_policy')
        if self.planning_state_policy not in ("latest_ready_v1", "freshest_valid_anchor_v1"):
            raise ValueError("unsupported planning_state_policy")
        if self.scheduling not in ("serial_wait", "overlap"):
            raise ValueError("scheduling must be serial_wait or overlap")
        if self.capture_persistence_policy not in CAPTURE_PERSISTENCE_POLICIES:
            raise ValueError("unsupported capture_persistence_policy")
        if self.evaluator_mask_storage_policy not in ("png_v1", "bundle_npz_v1"):
            raise ValueError("unsupported evaluator_mask_storage_policy")
        if self.evaluator_mask_storage_policy == "bundle_npz_v1" and self.capture_persistence_policy not in ("causal_required_async_eval_v1", "causal_required_async_sensor_v1"):
            raise ValueError("bundle masks require asynchronous evaluator persistence")
        if isinstance(self.evaluator_writer_max_jobs, bool) or not isinstance(self.evaluator_writer_max_jobs, int) or not 1 <= self.evaluator_writer_max_jobs <= 16:
            raise ValueError("evaluator_writer_max_jobs must be an integer in [1,16]")
        if isinstance(self.evaluator_writer_max_bytes, bool) or not isinstance(self.evaluator_writer_max_bytes, int) or not 1 <= self.evaluator_writer_max_bytes <= 134217728:
            raise ValueError("evaluator_writer_max_bytes must be an integer in [1,134217728]")
        if (type(self.evaluator_writer_io_workers) is not int or not 1 <= self.evaluator_writer_io_workers <= 16
                or self.evaluator_writer_io_workers > self.evaluator_writer_max_jobs):
            raise ValueError("evaluator_writer_io_workers must be an integer in [1,16] and no greater than evaluator_writer_max_jobs")
        if self.evaluator_writer_io_workers != 1 and self.capture_persistence_policy not in ("causal_required_async_eval_v1", "causal_required_async_sensor_v1"):
            raise ValueError("nondefault evaluator_writer_io_workers requires asynchronous evaluator persistence")
        for name, maximum in (("sensor_writer_max_jobs", 32), ("sensor_writer_max_bytes", 134217728)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                raise ValueError(name + " must be an integer in [1," + str(maximum) + "]")
        if self.sensor_writer_io_workers is POLICY_DEFAULT:
            object.__setattr__(self, "sensor_writer_io_workers",
                min(DEFAULT_SENSOR_WRITER_IO_WORKERS, self.sensor_writer_max_jobs)
                if self.capture_persistence_policy == "causal_required_async_sensor_v1" else 1)
        if (type(self.sensor_writer_io_workers) is not int or not 1 <= self.sensor_writer_io_workers <= 16
                or self.sensor_writer_io_workers > self.sensor_writer_max_jobs):
            raise ValueError("sensor_writer_io_workers must be an integer in [1,16] and no greater than sensor_writer_max_jobs")
        if self.sensor_writer_io_workers != 1 and self.capture_persistence_policy != "causal_required_async_sensor_v1":
            raise ValueError("nondefault sensor_writer_io_workers requires causal_required_async_sensor_v1")
        if type(self.storage_writer_timing_max_events) is not int or not 0 <= self.storage_writer_timing_max_events <= 200000:
            raise ValueError("storage_writer_timing_max_events must be an integer in [0,200000]")
        if self.storage_writer_timing_max_events and self.capture_persistence_policy != "causal_required_async_sensor_v1":
            raise ValueError("storage_writer_timing_max_events requires causal_required_async_sensor_v1")
        integers = {"max_rgb_queue", "max_pending_messages", "max_pending_bytes", "evaluator_writer_max_jobs", "evaluator_writer_max_bytes", "evaluator_writer_io_workers", "sensor_writer_max_jobs", "sensor_writer_max_bytes", "sensor_writer_io_workers"}
        for item in fields(self):
            if item.name in ("embodiment_policy", "scheduling", "capture_persistence_policy", "evaluator_mask_storage_policy", "planning_state_policy", "pose_source_age_policy", "anchor_motion_policy", "terminal_owner_policy"):
                continue
            if item.name == "storage_writer_timing_max_events":
                continue  # Validated above; zero explicitly disables diagnostics.
            value = getattr(self, item.name)
            if item.name == "require_native_deadline_map":
                if not isinstance(value, bool):
                    raise ValueError("require_native_deadline_map must be boolean")
            elif item.name == "legacy_drain_timeout_s":
                if not 0 <= finite_time(value, item.name) <= 120:
                    raise ValueError("legacy_drain_timeout_s must be in [0,120] seconds")
            elif item.name in integers:
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError("%s must be a positive integer" % item.name)
            elif finite_time(value, item.name) <= 0:
                raise ValueError("%s must be positive" % item.name)

    @classmethod
    def from_dict(cls, payload=None):
        if isinstance(payload, cls):
            return payload
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise ValueError("episode.realtime must be a mapping")
        unknown = set(payload) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError("unknown realtime fields: %s" % sorted(unknown))
        return cls(**payload)

    def to_dict(self):
        return asdict(self)


def immutable_json(value):
    """Detach JSON metadata and recursively prevent callback mutation."""
    detached = json.loads(json.dumps(value, allow_nan=False))

    def freeze(node):
        if isinstance(node, dict):
            return MappingProxyType({k: freeze(v) for k, v in node.items()})
        if isinstance(node, list):
            return tuple(freeze(v) for v in node)
        return node
    return freeze(detached)


@dataclass(frozen=True)
class StateRef:
    revision: int
    source_watermark_s: float
    completed_monotonic_s: float
    published_monotonic_s: float
    payload_ref: str

    def __post_init__(self):
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 0:
            raise ValueError("state revision must be a nonnegative integer")
        for name in ("source_watermark_s", "completed_monotonic_s", "published_monotonic_s"):
            finite_time(getattr(self, name), name)
        if self.source_watermark_s < 0 or self.completed_monotonic_s > self.published_monotonic_s:
            raise ValueError("invalid state chronology")
        if not isinstance(self.payload_ref, str) or not self.payload_ref:
            raise ValueError("state payload_ref must be nonempty")

    def to_dict(self):
        return {"schema": SCHEMA, **asdict(self)}

    @classmethod
    def from_dict(cls, payload):
        payload = dict(payload)
        if payload.pop("schema", None) != SCHEMA:
            raise ValueError("unsupported state schema")
        return cls(**payload)


@dataclass(frozen=True)
class SensorPacket:
    sequence: int
    measurement_time_s: float
    availability_monotonic_s: float
    calibration_id: str
    rgb_ref: str
    imu_ref: str
    controller_anchor_id: str
    motion_generation: int

    def __post_init__(self):
        for name in ("sequence", "motion_generation"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("%s must be a nonnegative integer" % name)
        for name in ("measurement_time_s", "availability_monotonic_s"):
            finite_time(getattr(self, name), name)
        if self.measurement_time_s < 0:
            raise ValueError("negative sensor measurement time")
        for name in ("calibration_id", "rgb_ref", "imu_ref", "controller_anchor_id"):
            if not isinstance(getattr(self, name), str):
                raise ValueError("sensor references must be strings")
        if not self.controller_anchor_id:
            raise ValueError("anchor reference must be nonempty")

    def to_dict(self):
        return {"schema": SCHEMA, **asdict(self)}

    @classmethod
    def from_dict(cls, payload):
        payload = dict(payload)
        if payload.pop("schema", None) != SCHEMA:
            raise ValueError("unsupported sensor schema")
        return cls(**payload)


@dataclass(frozen=True)
class ActionEnvelope:
    request_id: str
    command_id: str
    controller_anchor_id: str
    reference_time_s: float
    created_monotonic_s: float
    valid_until_monotonic_s: float
    action_json: str
    state_ref: object = None

    def __post_init__(self):
        from activebench.api import AgentAction
        for name in ("request_id", "command_id", "controller_anchor_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError("action identity must be nonempty")
        for name in ("reference_time_s", "created_monotonic_s", "valid_until_monotonic_s"):
            finite_time(getattr(self, name), name)
        if self.reference_time_s < 0 or self.valid_until_monotonic_s <= self.created_monotonic_s:
            raise ValueError("invalid action lifetime")
        payload = json.loads(self.action_json)
        json.dumps(payload, allow_nan=False)
        AgentAction.from_dict(payload)
        object.__setattr__(self, "action_json", json.dumps(payload, allow_nan=False, sort_keys=True))
        if self.state_ref is not None and not isinstance(self.state_ref, StateRef):
            raise ValueError("state_ref must be immutable StateRef or null")

    @property
    def action(self):
        from activebench.api import AgentAction
        return AgentAction.from_dict(json.loads(self.action_json))

    def to_dict(self):
        return {"schema": SCHEMA, "request_id": self.request_id, "command_id": self.command_id,
                "controller_anchor_id": self.controller_anchor_id, "reference_time_s": self.reference_time_s,
                "created_monotonic_s": self.created_monotonic_s, "valid_until_monotonic_s": self.valid_until_monotonic_s,
                "state_ref": self.state_ref.to_dict() if self.state_ref else None, "action": json.loads(self.action_json)}

    @classmethod
    def from_dict(cls, payload):
        payload = dict(payload)
        if payload.pop("schema", None) != SCHEMA:
            raise ValueError("unsupported action schema")
        payload["action_json"] = json.dumps(payload.pop("action"), allow_nan=False, sort_keys=True)
        if payload.get("state_ref") is not None:
            payload["state_ref"] = StateRef.from_dict(payload["state_ref"])
        return cls(**payload)


@dataclass(frozen=True)
class PlanningAnchor:
    controller_anchor_id: str
    measurement_time_s: float
    motion_generation: int

    def __post_init__(self):
        if not isinstance(self.controller_anchor_id, str) or not self.controller_anchor_id:
            raise ValueError("planning anchor identity must be nonempty")
        if finite_time(self.measurement_time_s, "measurement_time_s") < 0:
            raise ValueError("negative planning measurement time")
        if isinstance(self.motion_generation, bool) or not isinstance(self.motion_generation, int) or self.motion_generation < 0:
            raise ValueError("invalid planning motion generation")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict) or set(payload) != {"controller_anchor_id", "measurement_time_s", "motion_generation"}:
            raise ValueError("invalid planning anchor fields")
        return cls(**payload)


@dataclass(frozen=True)
class StatePublication:
    state_ref: StateRef
    planning_anchor: PlanningAnchor
    consumed_sensor_sequence: int
    payload_format: str
    payload_sha256: str
    ready_for_planning: bool

    def __post_init__(self):
        if not isinstance(self.state_ref, StateRef) or not isinstance(self.planning_anchor, PlanningAnchor):
            raise ValueError("state publication requires immutable reference and anchor")
        value = self.consumed_sensor_sequence
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("consumed sensor sequence must be nonnegative integer")
        if not isinstance(self.payload_format, str) or not self.payload_format:
            raise ValueError("explicit state payload format required")
        if (not isinstance(self.payload_sha256, str) or len(self.payload_sha256) != 64 or
                any(c not in "0123456789abcdef" for c in self.payload_sha256)):
            raise ValueError("state manifest requires lowercase SHA256")
        if not isinstance(self.ready_for_planning, bool):
            raise ValueError("ready_for_planning must be boolean")

    def to_dict(self):
        return dict(state_ref=self.state_ref.to_dict(), planning_anchor=self.planning_anchor.to_dict(),
                    consumed_sensor_sequence=self.consumed_sensor_sequence, payload_format=self.payload_format,
                    payload_sha256=self.payload_sha256, ready_for_planning=self.ready_for_planning)

    @classmethod
    def from_dict(cls, payload):
        required = {"state_ref", "planning_anchor", "consumed_sensor_sequence", "payload_format", "payload_sha256", "ready_for_planning"}
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("invalid state publication fields")
        values = dict(payload)
        values["state_ref"] = StateRef.from_dict(values["state_ref"])
        values["planning_anchor"] = PlanningAnchor.from_dict(values["planning_anchor"])
        return cls(**values)


def verify_state_payload(publication, payload_root, *, max_bytes):
    """Validate the owned immutable manifest, including before each plan."""
    root = Path(payload_root).resolve()
    reference = Path(publication.state_ref.payload_ref)
    path = (reference if reference.is_absolute() else root / reference).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError("state payload outside host-owned method root")
    metadata = path.stat()
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > max_bytes:
        raise ValueError("state payload must be a bounded regular manifest")
    with path.open("rb") as source:
        content = source.read(max_bytes + 1)
    if len(content) > max_bytes or hashlib.sha256(content).hexdigest() != publication.payload_sha256:
        raise ValueError("state payload changed or SHA256 mismatch")
    return str(path)


def validate_state_publication(publication, *, epoch, received_monotonic_s, delivered_anchors,
                               highest_revision, highest_consumed_sequence, payload_root, used_payload_paths,
                               max_payload_bytes, validated_payload_path=None):
    """Require actual method-queue receipts, causal clocks and immutable versions."""
    if not isinstance(publication, StatePublication):
        publication = StatePublication.from_dict(publication)
    state, anchor = publication.state_ref, publication.planning_anchor
    finite_time(epoch, "epoch")
    received = finite_time(received_monotonic_s, "received_monotonic_s")
    if state.revision <= highest_revision or publication.consumed_sensor_sequence < highest_consumed_sequence:
        raise ValueError("state revision or consumed sensor sequence regressed")
    record = delivered_anchors.get(anchor.controller_anchor_id)
    if record is None:
        raise ValueError("state planning anchor was not delivered")
    if anchor != record["anchor"]:
        raise ValueError("state planning anchor identity/time/generation mismatch")
    consumed = next((r for r in delivered_anchors.values() if r["sequence"] == publication.consumed_sensor_sequence), None)
    if consumed is None or record["sequence"] > publication.consumed_sensor_sequence:
        raise ValueError("state consumed sequence is not a delivered causal prefix")
    if not (anchor.measurement_time_s <= state.source_watermark_s <= consumed["anchor"].measurement_time_s and
            epoch + state.source_watermark_s <= state.completed_monotonic_s <= state.published_monotonic_s <= received and
            consumed["availability_monotonic_s"] <= state.completed_monotonic_s):
        raise ValueError("state source/completion/publication chronology is not causal")
    if validated_payload_path is None:
        path = verify_state_payload(publication, payload_root, max_bytes=max_payload_bytes)
    else:
        # The isolated transport reader already checked bytes/hash. The
        # simulator owner only checks the canonical reference metadata.
        root = Path(payload_root).absolute()
        reference = Path(state.payload_ref)
        reference_path = Path(os.path.normpath(reference if reference.is_absolute() else root / reference))
        path = str(Path(validated_payload_path))
        if not reference_path.is_relative_to(root) or not Path(path).is_relative_to(root):
            raise ValueError("transport validated path differs from owned state root")
    if path in used_payload_paths:
        raise ValueError("state payload path reused across revisions")
    return publication, path


def validate_feedback(feedback):
    required = {"feedback_id", "event", "request_id", "command_id", "source_ref", "episode_time_s", "reason"}
    events = {"command_accepted", "command_started", "waypoint_reached", "command_completed",
              "command_expired", "command_rejected", "episode_ended"}
    if not isinstance(feedback, dict) or set(feedback) != required or feedback["event"] not in events:
        raise ValueError("invalid feedback contract")
    ident = feedback["feedback_id"]
    if isinstance(ident, bool) or not isinstance(ident, int) or ident < 0:
        raise ValueError("feedback_id must be nonnegative integer")
    if finite_time(feedback["episode_time_s"], "episode_time_s") < 0:
        raise ValueError("negative feedback episode time")
    for name in ("request_id", "command_id", "reason"):
        if feedback[name] is not None and (not isinstance(feedback[name], str) or not feedback[name]):
            raise ValueError("feedback identities/reason must be strings or null")
    source = feedback["source_ref"]
    if feedback["event"] == "episode_ended":
        if source is not None:
            raise ValueError("episode_ended source_ref must be null")
    else:
        if not isinstance(source, dict) or set(source) != {"anchor_id", "reference_time_s", "state_ref"}:
            raise ValueError("invalid feedback source reference")
        if not isinstance(source["anchor_id"], str) or not source["anchor_id"]:
            raise ValueError("feedback anchor must be nonempty")
        if finite_time(source["reference_time_s"], "reference_time_s") < 0:
            raise ValueError("negative feedback reference time")
        if source["state_ref"] is not None:
            StateRef.from_dict(source["state_ref"])
    return immutable_json(feedback)


class QueueOverflow(RuntimeError):
    pass


class BoundedFIFO:
    """Fail closed, without dropping or replacing retained input."""
    def __init__(self, max_items, max_bytes):
        for name, value in (("max_items", max_items), ("max_bytes", max_bytes)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("%s must be a positive integer" % name)
        self.max_items, self.max_bytes = max_items, max_bytes
        self._items = deque()
        self.bytes = self.peak_items = self.peak_bytes = 0

    def __len__(self):
        return len(self._items)

    def append(self, item, byte_count):
        if isinstance(byte_count, bool) or not isinstance(byte_count, int) or byte_count < 0:
            raise ValueError("queue byte count must be a nonnegative integer")
        if len(self) + 1 > self.max_items or self.bytes + byte_count > self.max_bytes:
            raise QueueOverflow("sensor FIFO overflow: items %d/%d, bytes %d/%d" % (
                len(self) + 1, self.max_items, self.bytes + byte_count, self.max_bytes))
        self._items.append((item, byte_count))
        self.bytes += byte_count
        self.peak_items, self.peak_bytes = max(self.peak_items, len(self)), max(self.peak_bytes, self.bytes)

    def items(self):
        return tuple(item for item, _ in self._items)

    def consume(self, count):
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= len(self):
            raise ValueError("invalid FIFO consume count")
        values = []
        for _ in range(count):
            item, size = self._items.popleft()
            self.bytes -= size
            values.append(item)
        return tuple(values)

    def rollback_latest(self, item):
        """Undo an unpublished reservation if admission crosses the deadline."""
        if not self._items or self._items[-1][0] is not item:
            raise RuntimeError("only the newest unpublished reservation may be rolled back")
        _, size = self._items.pop()
        self.bytes -= size


def validate_request(request):
    required = {"request_id", "submitted_monotonic_s", "deadline_monotonic_s", "anchor_id",
                "motion_generation", "reference_time_s", "state_ref"}
    if not isinstance(request, dict) or set(request) != required:
        raise ValueError("request requires the frozen realtime request fields")
    for name in ("request_id", "anchor_id"):
        if not isinstance(request[name], str) or not request[name]:
            raise ValueError("%s must be nonempty" % name)
    for name in ("submitted_monotonic_s", "deadline_monotonic_s", "reference_time_s"):
        finite_time(request[name], name)
    generation = request["motion_generation"]
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError("motion_generation must be nonnegative integer")
    if request["reference_time_s"] < 0 or request["submitted_monotonic_s"] >= request["deadline_monotonic_s"]:
        raise ValueError("request chronology invalid")
    if request["state_ref"] is not None:
        StateRef.from_dict(request["state_ref"])
    return immutable_json(request)


def action_rejection(request, *, now, created_at, epoch, deadline,
                     motion_generation, config):
    """Validate the conservative source anchor without GT rebasing."""
    validate_request(request)
    for name, value in (("now", now), ("created_at", created_at), ("epoch", epoch), ("deadline", deadline)):
        finite_time(value, name)
    if now >= deadline or created_at >= deadline:
        return "deadline_before_submission"
    if epoch + request["reference_time_s"] > min(request["submitted_monotonic_s"], now):
        return "source_reference_future"
    if created_at < request["submitted_monotonic_s"] or created_at > now:
        return "invalid_completion_time"
    if now >= min(created_at + config.action_ttl_s, deadline):
        return "action_expired"
    unbounded_pose = (config.pose_source_age_policy == 'no_upper_bound_v1'
        and request.get('state_ref') is not None)
    if not unbounded_pose and now - epoch - request["reference_time_s"] > config.max_source_age_s:
        return "source_age_exceeded"
    if config.anchor_motion_policy == 'stationary' and motion_generation != request["motion_generation"]:
        return "anchor_motion_invalidated"
    return None


# Separate opt-in reply; ordinary ActionEnvelope and AgentAction wire remain unchanged.
from activebench.realtime_scan import ScanControlReply

from activebench.realtime_takeoff import TakeoffControlReply
