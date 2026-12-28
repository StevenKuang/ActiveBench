"""Bounded asynchronous transport for isolated ActiveBench methods.

Only setup and owned cleanup wait on the worker. During an episode, the owner
enqueues requests and drains events; dedicated threads own all pipe I/O. Scene
queries are events, never callbacks from a transport thread. Streaming separates
metadata reception, planner/feedback ownership and method-owned perception.
Generic lifecycle support does not establish native estimator performance.
"""

from collections import deque
import copy
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import threading
import time
import traceback
import uuid

from activebench.api import AgentAction, MethodInfo, Observation, provision_observation
from activebench.realtime_scan import ScanControlReply, CAPABILITY as SCAN_CAPABILITY
from activebench.realtime_takeoff import TakeoffControlReply, CAPABILITY as TAKEOFF_CAPABILITY
TAKEOFF_RETRY_CAPABILITY = "takeoff_retry_v1"


WIRE_PROTOCOL = "activebench_realtime_rpc_v1"
REQUEST_FIELDS = frozenset(("request_id", "submitted_monotonic_s",
    "deadline_monotonic_s", "anchor_id", "motion_generation",
    "reference_time_s", "state_ref"))
STREAMING_API = "activebench_streaming_v1"
STREAMING_CLEANUP_BUDGET_S = 4.0
SENSOR_PROGRESS_HEADROOM_ITEMS = 16
PERIODIC_ENDPOINT_CAPTURE_CAPABILITY = 'periodic_endpoint_capture_v1'


def _sensor_admission_limits(max_count, max_bytes):
    # Input, its queue ACK and one state-output slot. This leaves ordinary
    # metadata progress room, not an arbitrary-size response guarantee.
    headroom=min(SENSOR_PROGRESS_HEADROOM_ITEMS,max_count//2)
    window=max(1,(max_count-headroom)//3) if max_count>=2 else 0
    return window, max_bytes-min(1048576,max_bytes//4)


def _sensor_ack_frame(episode_id, packet):
    return dict(protocol=WIRE_PROTOCOL, episode_id=episode_id, type="sensor_ack", request_id=None,
        packet_id=packet["packet_id"], sequence=packet["sequence"], ack_scope="method_input_queue")


CONTEXT_FIELDS = {"protocol", "epoch_monotonic_s", "deadline_monotonic_s",
                  "input_contract", "calibrations", "embodiment"}

SENSOR_FIELDS = {"schema", "sequence", "measurement_time_s", "availability_monotonic_s",
    "calibration_id", "rgb_ref", "imu_ref", "controller_anchor_id", "motion_generation",
    "packet_id", "observation"}
FEEDBACK_FIELDS = {"feedback_id", "event", "request_id", "command_id", "source_ref",
                   "episode_time_s", "reason"}
FEEDBACK_EVENTS = {"command_accepted", "command_started", "waypoint_reached",
    "command_completed", "command_expired", "command_rejected", "episode_ended"}
PUBLICATION_FIELDS = {"state_ref", "planning_anchor", "consumed_sensor_sequence",
    "payload_format", "payload_sha256", "ready_for_planning"}
STREAMING_HOOKS = ("start_streaming", "begin_episode", "enqueue_sensor", "plan",
    "on_action_feedback", "set_compute_enabled", "end_input", "close_streaming")
LEGACY_OBSERVATION_CONTRACTS = {"completed_action_endpoint_v1", "latest_periodic_v1"}


def _legacy_observation_contract(declared, registry_identity):
    # Registry identity is the trusted constructor selector, never info.name.
    if "legacy_observation_contract" in declared:
        contract, source = declared["legacy_observation_contract"], "method_hook"
    elif registry_identity == "random":
        contract, source = "latest_periodic_v1", "reviewed_registry_catalog"
    else:
        contract, source = "completed_action_endpoint_v1", "conservative_default"
    if not isinstance(contract, str) or contract not in LEGACY_OBSERVATION_CONTRACTS:
        raise UnsupportedCapability("unsupported legacy_observation_contract")
    return {"legacy_observation_contract": contract, "legacy_observation_contract_source": source}


def _legacy_runtime_hook_contract(agent, declared):
    """Opt-in public lifecycle for a native loop; old blocking adapters are unchanged."""
    policy = declared.get('legacy_runtime_hooks')
    censoring = declared.get('legacy_deadline_censoring')
    if policy is None:
        if censoring is not None:
            raise UnsupportedCapability('deadline censoring requires deadline_close_v1 hooks')
        return {}
    if policy != 'deadline_close_v1':
        raise UnsupportedCapability('unsupported legacy runtime hooks')
    for name in ('set_acquisition_deadline', 'close'):
        if not callable(getattr(agent, name, None)):
            raise UnsupportedCapability('legacy runtime hook missing: ' + name)
    result = {'legacy_runtime_hooks': policy}
    if censoring is not None:
        if censoring != 'component_acquisition_deadline_v1':
            raise UnsupportedCapability('unsupported legacy deadline censoring')
        result['legacy_deadline_censoring'] = censoring
    return result


def _component_deadline_censored(exc, *, hooks, request, acquisition_deadline, failed_at, drain):
    """Narrow opt-in budget boundary; never classify native errors by text or time alone."""
    if (hooks.get('legacy_deadline_censoring') != 'component_acquisition_deadline_v1'
            or hooks.get('legacy_runtime_hooks') != 'deadline_close_v1' or drain <= 0
            or not isinstance(request, dict)):
        return False
    # Import only for the explicitly opted-in component; historical workers do not acquire a new dependency.
    from activebench.adapters.component_blackbox import AcquisitionDeadlineExceeded
    if type(exc) is not AcquisitionDeadlineExceeded:
        return False
    deadline = request.get('deadline_monotonic_s')
    return (type(deadline) in (int, float) and math.isfinite(deadline)
            and type(acquisition_deadline) in (int, float) and math.isfinite(acquisition_deadline)
            and type(failed_at) in (int, float) and math.isfinite(failed_at)
            and acquisition_deadline == deadline and failed_at >= deadline)


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("%s must be finite" % name)
    return float(value)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError("%s must be an integer >= %s" % (name, minimum))
    return value


def _streaming_capabilities(declared, agent=None):
    if (not isinstance(declared, dict) or declared.get("execution") != "streaming"
            or declared.get("streaming_api") != STREAMING_API
            or declared.get("action_feedback") is not True
            or declared.get("compute_control") is not True
            or not isinstance(declared.get("plan_without_state"), bool)):
        raise UnsupportedCapability("unsupported streaming lifecycle capabilities")
    if agent is not None:
        missing = [name for name in STREAMING_HOOKS if not callable(getattr(agent, name, None))]
        if missing:
            raise UnsupportedCapability("unsupported streaming lifecycle hooks: %s" % missing)
    result = dict(execution="streaming", streaming_api=STREAMING_API,
        action_feedback=True, compute_control=True,
        plan_without_state=declared["plan_without_state"],
        supported_ops=["act", "scene_query", "bundled_diagnostics", "begin_episode",
            "sensor", "feedback", "compute_control", "end_input"],
        bundled_diagnostics=True, native_export=False, sensor_stream=True)
    if PERIODIC_ENDPOINT_CAPTURE_CAPABILITY in declared:
        if declared[PERIODIC_ENDPOINT_CAPTURE_CAPABILITY] is not True:
            raise UnsupportedCapability('periodic endpoint capture capability must be true when declared')
        result[PERIODIC_ENDPOINT_CAPTURE_CAPABILITY] = True
    if SCAN_CAPABILITY in declared:
        if declared[SCAN_CAPABILITY] is not True:
            raise UnsupportedCapability("continuous scan capability must be true when declared")
        result[SCAN_CAPABILITY] = True
    if TAKEOFF_CAPABILITY in declared:
        if declared[TAKEOFF_CAPABILITY] is not True:
            raise UnsupportedCapability("takeoff capability must be true when declared")
        result[TAKEOFF_CAPABILITY] = True
    if TAKEOFF_RETRY_CAPABILITY in declared:
        # Counted further takeoff starts (realtime_runner takeoff_retry_v1); relayed through the
        # negotiation only with continuous takeoff control and as an integer 0..10 (2026-11-04: the
        # allowlist dropped it and the first retry stroke was refused takeoff_start_already_attempted).
        retries = declared[TAKEOFF_RETRY_CAPABILITY]
        if result.get(TAKEOFF_CAPABILITY) is not True or type(retries) is not int or not 0 <= retries <= 10:
            raise UnsupportedCapability("takeoff retry capability requires continuous takeoff control and an integer 0..10")
        result[TAKEOFF_RETRY_CAPABILITY] = retries
    return result


def _validate_context(context, info, input_mode, now):
    if not isinstance(context, dict) or set(context) != CONTEXT_FIELDS:
        raise ValueError("begin context must contain only the frozen allowlisted fields")
    if context["protocol"] != "realtime_wall_v1":
        raise ValueError("unsupported begin episode protocol")
    epoch = _finite(context["epoch_monotonic_s"], "epoch")
    deadline = _finite(context["deadline_monotonic_s"], "deadline")
    if not epoch <= now < deadline:
        raise ValueError("begin episode must occur within the declared epoch/deadline")
    contract = context["input_contract"]
    fields = {"mode", "rgb", "intrinsics", "pose", "depth", "imu", "oracle_services"}
    if not isinstance(contract, dict) or set(contract) != fields or contract["mode"] != input_mode:
        raise ValueError("input contract must match the explicit setup input mode")
    all_gt = input_mode == "all_gt"
    expected = {"mode": input_mode,
        "rgb": "simulator" if all_gt or info.needs_rgb else "withheld",
        "intrinsics": "simulator_calibration" if all_gt or info.needs_intrinsics else "withheld",
        "pose": "gt" if all_gt or info.pose_access == "gt" else "withheld",
        "depth": "gt" if all_gt or info.needs_depth else "withheld",
        "imu": "causal_executed_kinematic_sensor" if info.needs_imu else "withheld"}
    if any(contract[name] != value for name, value in expected.items()):
        raise ValueError("begin input contract conflicts with method privileges")
    services = contract["oracle_services"]
    if (not isinstance(services, dict) or set(services) != set(info.required_services)
            or any(value not in ("simulator_gt", "static_collision_mesh_gt", "static_collision_proxy_gt",
                                 "native_calibrated_depth_sensor")
                   for value in services.values())):
        raise ValueError("begin services must be declared names and allowlisted provenance")
    from activebench.realtime_protocol import validate_embodiment
    validate_embodiment(context["embodiment"])
    calibrations = context["calibrations"]
    if not isinstance(calibrations, dict) or not calibrations:
        raise ValueError("begin context requires an immutable calibration catalog")
    imu_keys = {"synthesis", "imu_is_si_seconds", "sensor_frame", "T_camera_body",
        "gravity_world_m_s2", "time_unit", "gyro_unit", "accel_unit", "seed", "config",
        "derivative", "startup", "phase", "noise_timing", "sampling", "delivery_latency_s",
        "sample_latency_s", "frequency_hz", "initial_rest_required_s", "availability_rule"}
    config_keys = {"frequency", "accelerometer_noise_density", "gyroscope_noise_density",
        "accelerometer_random_walk", "gyroscope_random_walk", "synthesis"}
    for calibration_id, calibration in calibrations.items():
        if not isinstance(calibration_id, str) or not calibration_id or not isinstance(calibration, dict) or set(calibration) != {"camera_intrinsics", "imu_calibration"}:
            raise ValueError("invalid calibration catalog entry")
        camera, imu = calibration["camera_intrinsics"], calibration["imu_calibration"]
        if contract["intrinsics"] == "withheld" and camera is not None:
            raise ValueError("camera calibration is withheld by the input contract")
        if contract["imu"] == "withheld" and imu is not None:
            raise ValueError("IMU calibration is withheld by the input contract")
        if contract["intrinsics"] != "withheld" and camera is None:
            raise ValueError("declared camera calibration is unavailable")
        if contract["imu"] != "withheld" and imu is None:
            raise ValueError("declared IMU calibration is unavailable")
        if camera is not None:
            if not isinstance(camera, dict) or set(camera) != {"width", "height", "fx", "fy", "cx", "cy"}:
                raise ValueError("camera calibration must contain calibrated intrinsics only")
            for name in ("width", "height"):
                _integer(camera[name], name, 1)
            for name in ("fx", "fy", "cx", "cy"):
                _finite(camera[name], name)
            if camera["fx"] <= 0 or camera["fy"] <= 0:
                raise ValueError("camera focal lengths must be positive")
        if imu is not None:
            if not isinstance(imu, dict) or set(imu) - imu_keys:
                raise ValueError("IMU calibration contains undeclared non-calibration fields")
            if not isinstance(imu.get("config", {}), dict) or set(imu.get("config", {})) - config_keys:
                raise ValueError("IMU config contains undeclared non-calibration fields")
            if imu.get("synthesis") not in ("causal_backward_v1", "causal_delayed_centered_v2"):
                raise ValueError("streaming requires causal calibrated IMU")
            for name, value in imu.items():
                if name in ("config", "T_camera_body", "gravity_world_m_s2"):
                    continue
                if name == "imu_is_si_seconds":
                    if not isinstance(value, bool):
                        raise ValueError("IMU SI declaration must be boolean")
                elif name == "seed":
                    _integer(value, "IMU seed")
                elif name in ("delivery_latency_s", "sample_latency_s", "frequency_hz", "initial_rest_required_s"):
                    _finite(value, "IMU calibration scalar")
                elif not isinstance(value, str):
                    raise ValueError("IMU descriptive calibration fields must be strings")
            for name, value in imu.get("config", {}).items():
                if name == "synthesis":
                    if not isinstance(value, str):
                        raise ValueError("IMU synthesis must be a string")
                else:
                    _finite(value, "IMU config scalar")
            for name, rows, width in (("T_camera_body", imu.get("T_camera_body"), 4),
                                      ("gravity_world_m_s2", [imu.get("gravity_world_m_s2")], 3)):
                if rows is None or rows == [None]:
                    continue
                if not isinstance(rows, list) or (name == "T_camera_body" and len(rows) != 4):
                    raise ValueError("invalid IMU calibration transform/vector")
                for row in rows:
                    if not isinstance(row, list) or len(row) != width:
                        raise ValueError("invalid IMU calibration transform/vector")
                    for value in row:
                        _finite(value, "IMU calibration transform/vector")
    _encoded(context)  # Reject non-JSON and nonfinite nested calibration metadata.


def _mask_wire_observation(payload, contract):
    """Provision already serialized references without decoding any files."""
    payload = copy.deepcopy(payload)
    privileges = {"rgb_path": "rgb", "intrinsics": "intrinsics", "pose": "pose",
                  "depth_path": "depth", "imu_samples": "imu", "imu_calibration": "imu"}
    for name, source in privileges.items():
        if contract[source] == "withheld":
            payload[name] = None
    for frame in payload.get("stream_frames", []):
        for name, source in (("rgb_path", "rgb"), ("depth_path", "depth"), ("pose", "pose")):
            if contract[source] == "withheld":
                frame[name] = None
    return payload


def _validate_sensor(packet, context, episode_id, last_sequence, now, imu_rows):
    if not isinstance(packet, dict) or set(packet) != SENSOR_FIELDS or packet["schema"] != "activebench_runtime_v2":
        raise ValueError("sensor packet must contain the frozen streaming fields")
    sequence = _integer(packet["sequence"], "sensor sequence")
    if sequence != last_sequence + 1:
        raise ValueError("sensor sequence must be continuous, unique and increasing")
    if packet["packet_id"] != "%s:sensor:%s" % (episode_id, sequence):
        raise ValueError("sensor packet ID does not match its episode/sequence")
    measurement = _finite(packet["measurement_time_s"], "sensor measurement time")
    availability = _finite(packet["availability_monotonic_s"], "sensor availability")
    if measurement < 0 or not context["epoch_monotonic_s"] + measurement <= availability <= now:
        raise ValueError("sensor packet violates source/availability chronology")
    if availability >= context["deadline_monotonic_s"]:
        raise ValueError("postdeadline sensor admission is forbidden")
    _integer(packet["motion_generation"], "sensor motion generation")
    if not isinstance(packet["controller_anchor_id"], str) or not packet["controller_anchor_id"]:
        raise ValueError("sensor anchor ID must be nonempty")
    calibration = context["calibrations"].get(packet["calibration_id"])
    if calibration is None:
        raise ValueError("unknown sensor calibration ID")
    obs = packet["observation"]
    obs_fields = {"pose", "time", "step", "task", "rgb_path", "depth_path", "stream_frames",
                  "action_candidates", "imu_samples", "imu_calibration", "intrinsics"}
    if not isinstance(obs, dict) or set(obs) != obs_fields or obs.get("time") != measurement:
        raise ValueError("sensor observation must bind its measurement timestamp")
    if obs.get("intrinsics") != calibration["camera_intrinsics"] or obs.get("imu_calibration") != calibration["imu_calibration"]:
        raise ValueError("sensor packet conflicts with frozen calibration")
    if packet["rgb_ref"] != (obs.get("rgb_path") or "") or not isinstance(packet["imu_ref"], str):
        raise ValueError("sensor top-level references conflict with provisioned observation")
    contract = context["input_contract"]
    if obs != _mask_wire_observation(obs, contract) or (contract["imu"] == "withheld" and packet["imu_ref"]):
        raise ValueError("sensor packet exposes inputs withheld by its contract")
    for frame in obs.get("stream_frames", []):
        if not isinstance(frame, dict) or set(frame) != {"pose", "time", "rgb_path", "depth_path"}:
            raise ValueError("passive frames must not contain undeclared privileged fields")
        stamp = _finite(frame["time"], "passive frame time")
        if stamp < 0 or stamp > measurement:
            raise ValueError("streaming passive frame must be causal")
    rows = obs.get("imu_samples")
    additions = {}
    previous = -1.
    next_delayed_tick = None
    if rows is not None:
        for row in rows:
            if not isinstance(row, list) or len(row) != 7:
                raise ValueError("IMU packet rows must have seven finite columns")
            values = tuple(_finite(value, "IMU value") for value in row)
            stamp = values[0]
            if stamp < 0 or stamp <= previous or stamp > measurement:
                raise ValueError("IMU packet must be ordered and causal")
            imu = calibration["imu_calibration"]
            if imu is None:
                raise ValueError("IMU samples require their frozen calibration")
            if imu["synthesis"] == "causal_delayed_centered_v2":
                frequency = imu.get("frequency_hz", imu.get("config", {}).get("frequency"))
                if frequency is None or _finite(frequency, "IMU frequency") <= 0:
                    raise ValueError("delayed IMU requires a positive frequency")
                index = round(stamp * frequency)
                if abs(stamp - index / frequency) > 1e-12 or (index + 1) / frequency > measurement:
                    raise ValueError("IMU sample is not available at the RGB source time")
                if next_delayed_tick is None:
                    next_delayed_tick = max((round(value * frequency) for value in imu_rows), default=-1) + 1
                if stamp not in imu_rows:
                    if index != next_delayed_tick:
                        raise ValueError("delayed IMU received prefix has missing integration ticks")
                    next_delayed_tick += 1
            if stamp in imu_rows and imu_rows[stamp] != values:
                raise ValueError("conflicting overlapping IMU samples")
            additions[stamp] = values
            previous = stamp
    return additions


def _validate_feedback(feedback, last_id):
    if not isinstance(feedback, dict) or set(feedback) != FEEDBACK_FIELDS:
        raise ValueError("feedback must contain exactly seven allowlisted execution fields")
    if _integer(feedback["feedback_id"], "feedback ID") != last_id + 1:
        raise ValueError("feedback ID must be continuous, unique and increasing")
    if feedback["event"] not in FEEDBACK_EVENTS:
        raise ValueError("unknown command feedback event")
    for name in ("request_id", "command_id", "reason"):
        if feedback[name] is not None and not isinstance(feedback[name], str):
            raise ValueError("feedback identities and reasons must be strings or null")
    if feedback["event"] != "episode_ended" and not feedback["request_id"]:
        raise ValueError("command feedback requires a nonempty request ID")
    if feedback["event"] not in ("command_rejected", "episode_ended") and not feedback["command_id"]:
        raise ValueError("executed command feedback requires a nonempty command ID")
    if _finite(feedback["episode_time_s"], "feedback episode time") < 0:
        raise ValueError("negative feedback episode time")
    source = feedback["source_ref"]
    if source is None:
        if feedback["event"] != "episode_ended":
            raise ValueError("only episode_ended feedback may omit a source reference")
    else:
        if not isinstance(source, dict) or set(source) != {"anchor_id", "reference_time_s", "state_ref"}:
            raise ValueError("feedback source reference must not include execution GT")
        if not isinstance(source["anchor_id"], str) or not source["anchor_id"] or _finite(source["reference_time_s"], "feedback source time") < 0:
            raise ValueError("invalid feedback source anchor")
        if source["state_ref"] is not None:
            from activebench.realtime_protocol import StateRef
            StateRef.from_dict(source["state_ref"])


def _validate_publication(publication, context, packets, acknowledged, last_revision,
                          last_consumed, now):
    from activebench.realtime_protocol import StateRef
    if not isinstance(publication, dict) or set(publication) != PUBLICATION_FIELDS:
        raise ValueError("state publication must contain exactly the frozen fields")
    state = StateRef.from_dict(publication["state_ref"])
    if state.revision <= last_revision:
        raise ValueError("state revisions must strictly increase")
    consumed = _integer(publication["consumed_sensor_sequence"], "consumed sensor sequence")
    if consumed < last_consumed or consumed not in acknowledged:
        raise ValueError("state consumed watermark must be nondecreasing and acknowledged")
    anchor = publication["planning_anchor"]
    if not isinstance(anchor, dict) or set(anchor) != {"controller_anchor_id", "measurement_time_s", "motion_generation"}:
        raise ValueError("invalid state planning anchor schema")
    matches = [packet for sequence, packet in packets.items() if sequence in acknowledged
               and packet["controller_anchor_id"] == anchor["controller_anchor_id"]]
    if len(matches) != 1:
        raise ValueError("state anchor must identify one already acknowledged sensor")
    packet = matches[0]
    if (packet["sequence"] > consumed or anchor["measurement_time_s"] != packet["measurement_time_s"]
            or anchor["motion_generation"] != packet["motion_generation"]):
        raise ValueError("state anchor does not match its delivered sensor")
    if not (packet["measurement_time_s"] <= state.source_watermark_s <= packets[consumed]["measurement_time_s"]
            and context["epoch_monotonic_s"] + state.source_watermark_s <= state.completed_monotonic_s
            <= state.published_monotonic_s <= now):
        raise ValueError("state publication violates source/completion/availability chronology")
    if not isinstance(publication["ready_for_planning"], bool):
        raise ValueError("state readiness must be an explicit boolean")
    if not isinstance(publication["payload_format"], str) or not publication["payload_format"]:
        raise ValueError("state payload requires a declared format")
    digest = publication["payload_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("state manifest hash must be a SHA256 hex digest")
    return state.revision, consumed


def _verify_manifest(publication, root, max_bytes):
    """Hash one bounded immutable manifest off the simulator-owner thread."""
    root = Path(root).resolve()
    path = Path(publication["state_ref"]["payload_ref"])
    path = (path if path.is_absolute() else root / path).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError("state manifest is outside the host-owned method root")
    descriptor = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                         | getattr(os, "O_NONBLOCK", 0))
    try:
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode) or details.st_size > max_bytes:
            raise ValueError("state manifest must be a regular bounded file")
        with os.fdopen(descriptor, "rb", closefd=False) as source:
            data = source.read(max_bytes + 1)
        if len(data) > max_bytes or hashlib.sha256(data).hexdigest() != publication["payload_sha256"]:
            raise ValueError("state manifest size/hash mismatch")
    finally:
        os.close(descriptor)
    return str(path)


class Busy(RuntimeError):
    """A stateful method already has a decision in flight."""


class UnsupportedCapability(RuntimeError):
    """The transport cannot faithfully provide the requested operation."""


class TransportOverflow(RuntimeError):
    """An explicit item or byte limit was exceeded; the run must fail."""


def _encoded(payload):
    return (json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n").encode()


def _validate_request(request):
    if not isinstance(request, dict) or set(request) != REQUEST_FIELDS:
        raise ValueError("decision request needs exactly the frozen reference fields")
    for key in ("request_id", "anchor_id"):
        if not isinstance(request[key], str) or not request[key]:
            raise ValueError("%s must be a nonempty string" % key)
    for key in ("submitted_monotonic_s", "deadline_monotonic_s", "reference_time_s"):
        if isinstance(request[key], bool) or not isinstance(request[key], (int, float)) or not math.isfinite(request[key]):
            raise ValueError("%s must be finite" % key)
    if request["deadline_monotonic_s"] <= request["submitted_monotonic_s"]:
        raise ValueError("request deadline must follow submission")
    generation = request["motion_generation"]
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 0:
        raise ValueError("motion_generation must be a nonnegative integer")
    if request["reference_time_s"] < 0:
        raise ValueError("reference_time_s must be nonnegative")
    if request["state_ref"] is not None and not isinstance(request["state_ref"], dict):
        raise ValueError("state_ref must be an object or null")


def _write_frame(destination, data):
    """One complete bounded frame, using the explicitly selected channel."""
    if callable(getattr(destination, 'send', None)):
        destination.send(data)
        if json.loads(data).get('type') == 'ready':
            # send() returns only after bounded peer admission was ACKed.
            destination.mark_setup_complete()
        return
    view = memoryview(data)
    while view:
        size = os.write(destination.fileno(), view)
        if not size:
            raise BrokenPipeError('zero-length protocol pipe write')
        view = view[size:]


class RealtimeProcessProxy:
    """One isolated process, one decision in flight, bounded local mailboxes."""

    def __init__(self, agent_name, options, python_exe, *, repo_src=None,
                 output_dir, env=None, worker_module="activebench.realtime_rpc",
                 max_pending_messages=256, max_pending_bytes=8388608, state_root=None,
                 factory_option_sources=None, transport='pipe', setup_timeout_s=120.,
                 ros_python=None, native_deadline_policy='none', ros_sensor_payloads=False,
                 legacy_drain_timeout_s=0.0, legacy_cleanup_grace_s=5.0,
                 streaming_cleanup_grace_s=STREAMING_CLEANUP_BUDGET_S):
        if transport not in ('pipe', 'ros2_v1'):
            raise ValueError('unsupported realtime transport')
        if not math.isfinite(setup_timeout_s) or setup_timeout_s <= 0:
            raise ValueError('setup timeout must be finite and positive')
        if ros_python is not None and transport != 'ros2_v1':
            raise ValueError('ros_python requires ros2_v1 transport')
        if ros_sensor_payloads and transport != 'ros2_v1':
            raise ValueError('standard ROS sensor payloads require ros2_v1')
        if native_deadline_policy not in ('none', 'completed_operation_v1', 'final_gaussian_v1'):
            raise ValueError('unsupported native deadline policy')
        for value in (legacy_drain_timeout_s, legacy_cleanup_grace_s):
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value < 0:
                raise ValueError('legacy drain/cleanup bounds must be finite nonnegative seconds')
        if legacy_drain_timeout_s > 120:
            raise ValueError('legacy drain timeout exceeds 120 seconds')
        self._legacy_drain_timeout_s = float(legacy_drain_timeout_s)
        self._legacy_cleanup_grace_s = float(legacy_cleanup_grace_s)
        if (type(streaming_cleanup_grace_s) not in (int,float)
                or not math.isfinite(streaming_cleanup_grace_s) or streaming_cleanup_grace_s < 0):
            raise ValueError('streaming cleanup grace must be finite nonnegative seconds')
        self._streaming_cleanup_grace_s = float(streaming_cleanup_grace_s)
        self._streaming_cleanup_control_cached = None
        self._legacy_drain_deadline = None
        self._legacy_teardown_deadline = None
        self._native_deadline_policy = native_deadline_policy
        self._native_final_deadline = None
        self.ros_python = ros_python
        self._ros_sensor_cache = bool(ros_python is not None and ros_sensor_payloads)
        self._cache_context = None
        self._cache_last_sensor = -1
        self._cache_enqueued = 0
        self.transport_mode = transport
        self._wire = None
        self._setup_deadline = None
        for value in (max_pending_messages, max_pending_bytes):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("transport bounds must be positive integers")
        self.episode_id = uuid.uuid4().hex
        self._agent_name = agent_name
        self._options = copy.deepcopy(options)
        if factory_option_sources is not None and (not isinstance(factory_option_sources, dict)
                or any(not isinstance(key, str) or not isinstance(value, str) or not value
                       for key, value in factory_option_sources.items())):
            raise ValueError("factory_option_sources must map option keys to nonempty source labels")
        self._factory_option_sources = copy.deepcopy(factory_option_sources or {})
        self._factory_inputs = None
        self._embodiment_receipt = None
        self._max_count = max_pending_messages
        self._max_bytes = max_pending_bytes
        self._condition = threading.Condition()
        self._outgoing = deque()
        self._incoming = deque()
        self._out_count = self._out_bytes = self._in_bytes = 0
        self._peak_out_count = self._peak_out_bytes = 0
        self._peak_in_count = self._peak_in_bytes = 0
        self._fatal = None
        self._fatal_delivered = False
        self._stopping = False
        self._cancelled = False
        self._close_requested = False
        self._worker_closed = False
        self._worker_cleanup = None
        self._worker_closed_receipt = None
        self._initialized = False
        self._initializing = False
        self._pending = None
        self._pending_request = None
        self._queries = {}
        self._used_query_ids = set()
        self._used_ids = set()
        self._finished_ids = set()
        self._cleanup = None
        self._info = None
        self._capabilities = None
        self._context = None
        self._episode_ack = False
        self._packets = {}
        self._sensor_acked = set()
        self._last_sensor = -1
        self._imu_rows = {}
        self._end_input = False
        self._end_input_acked = False
        self._last_feedback = -1
        self._feedback_acked = set()
        self._controls = {}
        self._control_acked = set()
        self._publications = {}
        self._payload_paths = set()
        self._last_revision = -1
        self._last_consumed = -1
        self._sensor_credit_bytes = 0
        self._sensor_credits = {}
        self._native_revision = -1
        self._native_paths = set()
        self.native_publications = []
        self._output_dir = Path(output_dir)
        self._state_root = Path(state_root) if state_root is not None else self._output_dir / "method"
        self._output_dir.mkdir(parents=True, exist_ok=True)
        # A new attempt needs a new output directory; preserve previous evidence.
        self._stderr = open(self._output_dir / "realtime-worker.stderr.log", "xb")
        worker_env = dict(os.environ)
        worker_env.update(env or {})
        canonical_sensor_dir = None
        if (transport == 'ros2_v1' and ros_sensor_payloads and state_root is not None
                and self._state_root.name == 'method'
                and worker_env.get('ACTIVEBENCH_ROS_CANONICAL_SENSOR_DIR') != ''):
            canonical_sensor_dir = (self._state_root.parent / 'stream').absolute()
        # Workers/bridges inherit exactly this episode's optional storage root.
        # An empty value also suppresses a stale inherited root when disabled.
        worker_env['ACTIVEBENCH_ROS_CANONICAL_SENSOR_DIR'] = (
            str(canonical_sensor_dir) if canonical_sensor_dir is not None else '')
        repo_src = repo_src or str(Path(__file__).resolve().parent.parent)
        worker_env["PYTHONPATH"] = repo_src + os.pathsep + worker_env.get("PYTHONPATH", "")
        worker_env["PYTHONFAULTHANDLER"] = "1"
        # Descendants inherit this tag, including ones that escape our session.
        worker_env["ACTIVEBENCH_RUNTIME_OWNER"] = self.episode_id
        worker_env["ACTIVEBENCH_RUNTIME_MAX_FRAME_BYTES"] = str(max_pending_bytes)
        worker_env["ACTIVEBENCH_RUNTIME_MAX_PENDING_MESSAGES"] = str(max_pending_messages)
        worker_env["ACTIVEBENCH_RUNTIME_STATE_ROOT"] = str(self._state_root.resolve())
        worker_env['ACTIVEBENCH_RUNTIME_TRANSPORT'] = transport
        if transport == 'ros2_v1':
            setup_deadline = time.monotonic() + setup_timeout_s
            self._setup_deadline = setup_deadline
            worker_env['ACTIVEBENCH_ROS_SETUP_DEADLINE'] = str(setup_deadline)
            worker_env['ACTIVEBENCH_ROS_LOG_PATH'] = str((self._output_dir / 'worker-ros-wire.jsonl').resolve())
            worker_env['ACTIVEBENCH_ROS_SENSOR_PAYLOADS'] = '1' if ros_sensor_payloads else '0'
            worker_env['ACTIVEBENCH_ROS_SENSOR_REUSE'] = '1' if self._ros_sensor_cache else '0'
        try:
            command = [python_exe, "-m", worker_module, agent_name]
            if ros_python is not None:
                command = [str(Path(ros_python).expanduser().absolute()), '-m',
                    'activebench.ros_bridge', '--method-python', str(python_exe),
                    '--worker-module', worker_module, '--agent', agent_name]
            self._proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE if transport == 'pipe' else subprocess.DEVNULL,
                stdout=subprocess.PIPE if transport == 'pipe' else subprocess.DEVNULL,
                stderr=self._stderr, env=worker_env,
                start_new_session=True, bufsize=0)
            if transport == 'ros2_v1':
                from activebench.ros_wire import RosWireEndpoint
                self._wire = RosWireEndpoint(role='host', episode_id=self.episode_id,
                    max_messages=max_pending_messages, max_bytes=max_pending_bytes,
                    setup_deadline_monotonic_s=setup_deadline,
                    log_path=self._output_dir / 'host-ros-wire.jsonl', sensor_payloads=ros_sensor_payloads,
                    reuse_sensor_payloads=self._ros_sensor_cache,
                    canonical_sensor_dir=canonical_sensor_dir if canonical_sensor_dir is not None else False)
                self._wire.set_peer_alive(lambda: self._proc.poll() is None)
        except BaseException:
            if getattr(self, '_proc', None) is not None:
                self._proc.kill()
                self._proc.wait(timeout=1.)
            if self._wire is not None:
                self._wire.close()
            self._stderr.close()
            raise
        self.pid = self._proc.pid
        self.pgid = self._proc.pid
        self._writer = threading.Thread(target=self._write_loop, daemon=True,
                                        name="activebench-rpc-writer-%s" % self.pid)
        self._reader = threading.Thread(target=self._read_loop, daemon=True,
                                        name="activebench-rpc-reader-%s" % self.pid)
        self._writer.start()
        self._reader.start()

    def _frame(self, op, **payload):
        return dict(protocol=WIRE_PROTOCOL, episode_id=self.episode_id, op=op, **payload)

    def _enqueue(self, payload, *, allow_cancelled=False):
        data = _encoded(payload)
        with self._condition:
            if self._fatal is not None:
                raise RuntimeError(self._fatal["message"])
            if self._stopping or (self._cancelled and not allow_cancelled):
                raise RuntimeError("transport has stopped admitting requests")
            if self._out_count >= self._max_count or self._out_bytes + len(data) > self._max_bytes:
                raise TransportOverflow("outgoing transport queue exceeded item/byte bound")
            self._outgoing.append(data)
            # A writer-held frame is included until the pipe write finishes.
            self._out_count += 1
            self._out_bytes += len(data)
            self._peak_out_count = max(self._peak_out_count, self._out_count)
            self._peak_out_bytes = max(self._peak_out_bytes, self._out_bytes)
            self._condition.notify_all()

    def _fail(self, message):
        with self._condition:
            if self._fatal is None and not self._stopping:
                self._fatal = dict(type="error", request_id=self._pending,
                    received_monotonic_s=time.monotonic(), episode_id=self.episode_id,
                    message=message, fatal=True)
                self._condition.notify_all()

    def _write_loop(self):
        try:
            while True:
                with self._condition:
                    while not self._outgoing and not self._stopping:
                        self._condition.wait()
                    if self._stopping:
                        return
                    data = self._outgoing.popleft()
                _write_frame(self._wire if self._wire is not None else self._proc.stdin, data)
                with self._condition:
                    self._out_count -= 1
                    self._out_bytes -= len(data)
        except Exception as exc:
            self._fail("worker input channel failed: %s" % exc)

    def _read_loop(self):
        try:
            while True:
                line = (self._wire.receive() if self._wire is not None else
                        self._proc.stdout.readline(self._max_bytes + 1))
                if not line:
                    if self._worker_closed and (self._cancelled or self._close_requested or self._legacy_drain_timeout_s > 0):
                        return
                    self._fail("worker closed output pipe (exit code %s)" % self._proc.poll())
                    return
                if len(line) > self._max_bytes or not line.endswith(b"\n"):
                    raise ValueError("worker frame exceeded byte bound or was unterminated")
                event = json.loads(line)
                if not isinstance(event, dict) or event.get("protocol") != WIRE_PROTOCOL or event.get("episode_id") != self.episode_id:
                    raise ValueError("worker protocol/episode mismatch")
                kind = event.get("type")
                if kind not in ("ready", "action", "scan_control", "takeoff_control", "query", "error", "closed", "state",
                                "sensor_ack", "control_ack", "feedback_ack", "episode_ack", "end_of_input_ack", "native_snapshot", "input_consumed"):
                    raise ValueError("unsupported worker event type %r" % kind)
                event["received_monotonic_s"] = time.monotonic()
                if kind == "state":
                    self._prepare_state_event(event)
                if kind == "native_snapshot":
                    self._prepare_native_event(event)
                with self._condition:
                    if self._stopping:
                        return
                    request_id = event.get("request_id")
                    if kind in ("action", "scan_control", "takeoff_control", "query") and (self._pending is None or request_id != self._pending):
                        raise ValueError("worker reply has stale/unknown request_id")
                    if kind == 'input_consumed' and (self._pending is None or request_id != self._pending
                            or event.get('receipt', {}).get('request_id') != self._pending):
                        raise ValueError('unanchored method input receipt')
                    if kind in ("action", "scan_control", "takeoff_control", "query", "error") and request_id in self._finished_ids:
                        raise ValueError("worker sent a duplicate/finished decision reply")
                    if kind == "error" and request_id is not None and request_id != self._pending:
                        raise ValueError("worker error has stale/unknown request_id")
                    if kind == "ready" and (not self._initializing or self._initialized):
                        raise ValueError("unexpected worker ready event")
                    if kind == "closed":
                        final_policy = (self._native_deadline_policy == 'final_gaussian_v1'
                            and self._capabilities is not None
                            and self._capabilities.get('execution') == 'legacy_blocking')
                        if final_policy:
                            self._validate_native_final_closed(event)
                        drain_limit = self._legacy_drain_timeout_s
                        if final_policy:
                            # A final copy shares the existing teardown grace;
                            # historical deadline snapshots keep their bound.
                            drain_limit += self._legacy_cleanup_grace_s
                        drained = (self._legacy_drain_timeout_s > 0 and self._capabilities is not None
                            and self._capabilities.get('execution') == 'legacy_blocking'
                            and event.get('reason') in ('expired_queued_request','postdeadline_act_drained')
                            and event.get('interrupted_request_id') == self._pending
                            and self._pending_request is not None
                            and event.get('original_deadline_monotonic_s') == self._pending_request['deadline_monotonic_s']
                            and event['received_monotonic_s'] >= self._pending_request['deadline_monotonic_s']
                            and event['received_monotonic_s'] <= self._pending_request['deadline_monotonic_s'] + drain_limit
                            and (self._legacy_drain_deadline is None or event['received_monotonic_s'] <
                                 (self._legacy_teardown_deadline if final_policy else self._legacy_drain_deadline))
                            and event.get('online_credit') is False
                            and (final_policy or event.get('native_export_attempted') is False))
                        if event.get('reason') in ('expired_queued_request','postdeadline_act_drained') and not drained:
                            raise ValueError('invalid or late legacy drain close receipt')
                        if request_id is not None or not (self._cancelled or self._close_requested or drained):
                            raise ValueError("unsolicited or mismatched worker closed receipt")
                        self._worker_closed = True
                        self._worker_cleanup = copy.deepcopy(event.get("cleanup"))
                        self._worker_closed_receipt = copy.deepcopy(event)
                    if kind in ("state", "sensor_ack", "control_ack", "feedback_ack", "episode_ack", "end_of_input_ack"):
                        self._validate_stream_event(event)
                    if kind == "query":
                        query_id = event.get("query_id")
                        if not isinstance(query_id, str) or not query_id or query_id in self._used_query_ids:
                            raise ValueError("invalid/duplicate scene query ID")
                        if not isinstance(event.get("request"), dict):
                            raise ValueError("scene query request must be an object")
                        self._queries[query_id] = request_id
                        self._used_query_ids.add(query_id)
                    if kind in ("action", "scan_control", "takeoff_control") and self._queries:
                        raise ValueError("worker action arrived before pending scene-query reply")
                    if kind in ("action", "scan_control", "takeoff_control"):
                        if event.get("request") != self._pending_request:
                            raise ValueError("worker action changed the frozen request reference")
                        stamps = [self._pending_request["submitted_monotonic_s"]]
                        for key in ("planning_started_monotonic_s", "created_monotonic_s", "completed_monotonic_s"):
                            stamp = event.get(key)
                            if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
                                raise ValueError("worker action timestamps must be finite")
                            stamps.append(stamp)
                        stamps.append(event["received_monotonic_s"])
                        if any(left > right for left, right in zip(stamps, stamps[1:])):
                            raise ValueError("worker action timestamps violate monotonic ordering")
                        if kind == "takeoff_control":
                            if self._capabilities.get(TAKEOFF_CAPABILITY) is not True:
                                raise UnsupportedCapability("unnegotiated takeoff control reply")
                            TakeoffControlReply.from_dict(event.get("takeoff_control"))
                        elif kind == "scan_control":
                            if self._capabilities.get(SCAN_CAPABILITY) is not True:
                                raise UnsupportedCapability("unnegotiated scan control reply")
                            ScanControlReply.from_dict(event.get("scan_control"))
                        else:
                            if not isinstance(event.get("action"), dict):
                                raise ValueError("worker action payload must be an object")
                            AgentAction.from_dict(event["action"])
                    if len(self._incoming) >= self._max_count or self._in_bytes + len(line) > self._max_bytes:
                        raise TransportOverflow("incoming transport queue exceeded item/byte bound")
                    if kind in ("action", "scan_control", "takeoff_control", "error") and request_id is not None:
                        self._finished_ids.add(request_id)
                    self._incoming.append((event, len(line)))
                    if kind == "error" and event.get("fatal"):
                        # Preserve the actual worker failure and stop admission;
                        # an ensuing EOF must not replace it or enable a retry.
                        self._fatal = event
                    self._in_bytes += len(line)
                    self._peak_in_count = max(self._peak_in_count, len(self._incoming))
                    self._peak_in_bytes = max(self._peak_in_bytes, self._in_bytes)
                    self._condition.notify_all()
        except Exception as exc:
            # Schema decoders can also raise KeyError, IndexError or recursion
            # errors. A malformed frame must never silently kill the reader.
            self._fail("invalid worker output: %s" % exc)

    def initialize(self, *, seed, task=None, timeout_s=120.0, input_mode=None,
                   embodiment=None, embodiment_policy=None):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("setup timeout must be finite and positive")
        if self._initialized or self._initializing:
            raise RuntimeError("transport initialize may run only once")
        started = time.monotonic()
        end = min(started + timeout_s, self._setup_deadline) if self._setup_deadline is not None else started + timeout_s
        self._initializing = True
        try:
            receiver_setup = {}
            if embodiment is not None or embodiment_policy is not None:
                from activebench.realtime_protocol import validate_embodiment
                if embodiment_policy not in ("report_only_v1", "native_optional_v1"):
                    raise ValueError("unsupported embodiment receiver policy")
                validate_embodiment(embodiment)
                receiver_setup = dict(embodiment=copy.deepcopy(dict(embodiment)),
                                      embodiment_policy=embodiment_policy)
            if input_mode is not None:
                if input_mode not in ("minimal", "all_gt"):
                    raise ValueError("authoritative episode input_mode must be minimal or all_gt")
                if "input_mode" in self._options and self._options["input_mode"] != input_mode:
                    raise ValueError("episode input_mode conflicts with factory options input_mode")
                self._options.setdefault("input_mode", input_mode)
            self._enqueue(self._frame("initialize", options=self._options,
                factory_option_sources=self._factory_option_sources,
                input_mode=input_mode, seed=int(seed), task=task,
                native_deadline_policy=self._native_deadline_policy,
                legacy_drain_timeout_s=self._legacy_drain_timeout_s,
                input_receipts=True,
                setup_deadline_monotonic_s=end, **receiver_setup))
            while True:
                with self._condition:
                    if self._incoming:
                        event, size = self._incoming.popleft()
                        self._in_bytes -= size
                        if event["type"] != "ready":
                            raise RuntimeError(event.get("message", "unexpected setup event"))
                        if time.monotonic() >= end:
                            raise TimeoutError("method ready arrived after original setup deadline")
                        self._info = MethodInfo(**event["info"])
                        self._capabilities = event["capabilities"]
                        if self._capabilities.get("execution") == "streaming":
                            _streaming_capabilities(self._capabilities)
                        elif self._capabilities.get("execution") != "legacy_blocking":
                            raise UnsupportedCapability("unsupported method execution capability")
                        elif self._capabilities.get("legacy_observation_contract", "completed_action_endpoint_v1") not in LEGACY_OBSERVATION_CONTRACTS:
                            raise UnsupportedCapability("unsupported legacy_observation_contract")
                        embodiment_receipt = event.get("embodiment_receipt")
                        if receiver_setup:
                            from activebench.embodiment_receivers import validate_receipt
                            validate_receipt(embodiment_receipt, self._agent_name,
                                             receiver_setup["embodiment"], embodiment_policy)
                        elif embodiment_receipt is not None:
                            raise ValueError("unsolicited embodiment receiver receipt")
                        self._embodiment_receipt = copy.deepcopy(embodiment_receipt)
                        self._initialized = True
                        if self._wire is not None:
                            self._wire.mark_setup_complete()
                        self._factory_inputs = copy.deepcopy(event.get("factory_inputs"))
                        return dict(info=copy.deepcopy(event["info"]),
                            capabilities=copy.deepcopy(self._capabilities),
                            transport_capabilities=dict(continuous_sensor_cache=self.continuous_sensor_cache,
                                sensor_reuse=self._ros_sensor_cache,
                                cache_scope='transport reception, not algorithm perception'),
                            setup_wall_s=time.monotonic() - started,
                            factory_inputs=copy.deepcopy(self._factory_inputs),
                            embodiment_receipt=copy.deepcopy(embodiment_receipt))
                    if self._fatal is not None:
                        raise RuntimeError(self._fatal["message"])
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("method setup exceeded %.3f seconds" % timeout_s)
                    self._condition.wait(timeout=remaining)
        except BaseException:
            self.close(grace_s=0, term_s=.2, kill_s=.5)
            raise
        finally:
            self._initializing = False

    def submit_act(self, observation, request: dict):
        if not self._initialized:
            raise RuntimeError("initialize transport before episode requests")
        streaming = self._capabilities["execution"] == "streaming"
        if streaming:
            self._require_streaming_episode()
            if time.monotonic() >= self._context["deadline_monotonic_s"]:
                raise RuntimeError("postdeadline planning admission is forbidden")
        _validate_request(request)
        if streaming:
            if request["deadline_monotonic_s"] != self._context["deadline_monotonic_s"]:
                raise ValueError("plan deadline must match its episode")
            if request["state_ref"] is None:
                if not self._capabilities["plan_without_state"]:
                    raise UnsupportedCapability("method does not support planning without state")
            else:
                self._validate_plan_reference(request)
            if not isinstance(observation, (Observation, dict)):
                raise TypeError("streaming plan observation must be Observation or serialized metadata")
            wire = observation if isinstance(observation, dict) else observation.to_dict()
            observation_payload = _mask_wire_observation(wire, self._context["input_contract"])
            with self._condition:
                sources = [packet for sequence, packet in self._packets.items()
                    if sequence in self._sensor_acked and packet["controller_anchor_id"] == request["anchor_id"]]
            if len(sources) != 1:
                raise ValueError("plan must bind an already acknowledged sensor anchor")
            source = sources[0]
            if (source["measurement_time_s"] != request["reference_time_s"]
                    or source["motion_generation"] != request["motion_generation"]):
                raise ValueError("plan reference does not match its source sensor")
            if set(observation_payload) != set(source["observation"]):
                raise ValueError("serialized plan observation has undeclared fields")
            for name in set(observation_payload) - {"step"}:
                if observation_payload[name] != source["observation"][name]:
                    raise ValueError("plan observation must retain its exact frozen sensor inputs")
        else:
            if request["state_ref"] is not None:
                raise UnsupportedCapability("legacy decisions require input_reference_only state_ref=None")
            if not isinstance(observation, Observation):
                raise TypeError("legacy plan observation must be Observation")
            if (not math.isfinite(observation.time) or observation.time < 0
                    or not math.isclose(observation.time, request["reference_time_s"], rel_tol=0, abs_tol=1e-9)):
                raise ValueError("observation time must equal the frozen source reference")
            if any(not math.isfinite(frame.time) or frame.time < 0 or frame.time > observation.time
                   for frame in observation.stream_frames):
                raise ValueError("passive sensor frames must be finite and causal at observation time")
            provisioned = provision_observation(observation, self._info,
                                self._options.get("input_mode", "minimal"))
            if provisioned.rgb is not None and provisioned.rgb_path is None:
                raise ValueError("RPC transport needs observation.rgb_path to be set")
            if provisioned.depth is not None and provisioned.depth_path is None:
                raise ValueError("RPC transport needs observation.depth_path to be set")
            observation_payload = provisioned.to_dict()
        frozen = copy.deepcopy(request)
        with self._condition:
            if self._pending is not None:
                raise Busy("one decision is already in flight")
            if request["request_id"] in self._used_ids:
                raise ValueError("decision request_id must not be reused")
            self._pending = request["request_id"]
            self._pending_request = frozen
            try:
                self._enqueue(self._frame("act", request=frozen,
                                        observation=observation_payload))
            except BaseException:
                self._pending = None
                self._pending_request = None
                raise
            self._used_ids.add(request["request_id"])
            if not streaming and self._native_deadline_policy == 'final_gaussian_v1':
                self._native_final_deadline = frozen['deadline_monotonic_s']

    @property
    def agent_name(self):
        return self._agent_name

    @property
    def factory_inputs(self):
        return copy.deepcopy(self._factory_inputs)

    @property
    def continuous_sensor_cache(self):
        return (self._ros_sensor_cache and self._initialized
                and self._capabilities.get('execution') == 'legacy_blocking')

    def prefetch_sensor(self, observation, *, sensor_sequence, measurement_time_s,
                        availability_monotonic_s, context):
        """Publish the common sensor source independently of a legacy act owner."""
        if not self.continuous_sensor_cache:
            raise UnsupportedCapability('continuous transport cache requires a public ROS legacy sidecar')
        frozen = copy.deepcopy(context)
        if self._cache_context is not None and frozen != self._cache_context:
            raise ValueError('transport sensor context is immutable')
        if type(sensor_sequence) is not int or sensor_sequence != self._cache_last_sensor+1:
            raise ValueError('transport cache sensor sequence must be continuous')
        now = time.monotonic()
        if not (0 <= measurement_time_s and frozen['epoch_monotonic_s']+measurement_time_s
                <= availability_monotonic_s <= now < frozen['deadline_monotonic_s']):
            raise ValueError('transport cache must retain causal acquisition times')
        masked = _mask_wire_observation(observation, frozen['input_contract'])
        if masked['time'] != measurement_time_s:
            raise ValueError('transport cache observation time mismatch')
        self._enqueue(self._frame('sensor_cache', sensor_sequence=sensor_sequence,
            measurement_time_s=measurement_time_s, availability_monotonic_s=availability_monotonic_s,
            enqueued_monotonic_s=now, context=frozen, observation=masked))
        self._cache_context = frozen
        self._cache_last_sensor = sensor_sequence
        self._cache_enqueued += 1

    def _require_streaming_episode(self):
        if not self._initialized or self._capabilities["execution"] != "streaming":
            raise UnsupportedCapability("legacy_blocking worker has no independent sensor estimator channel")
        if self._context is None:
            raise RuntimeError("begin_episode must precede streaming input and plans")
        if self._cancelled or self._stopping or self._fatal:
            raise RuntimeError("transport has stopped admitting requests")

    def begin_episode(self, context: dict):
        if not self._initialized or self._capabilities["execution"] != "streaming":
            raise UnsupportedCapability("begin_episode requires streaming capability")
        with self._condition:
            if self._context is not None:
                raise ValueError("begin_episode may be sent exactly once")
            frozen = copy.deepcopy(context)
            _validate_context(frozen, self._info, self._options.get("input_mode", "minimal"), time.monotonic())
            if self._embodiment_receipt is not None and frozen['embodiment'] != self._embodiment_receipt['limits']:
                raise ValueError('begin_episode embodiment differs from initialized receiver limits')
            self._enqueue(self._frame("begin_episode", context=frozen))
            self._context = frozen

    def publish_sensor(self, packet: dict):
        """Strict historical interface; admission failures remain exceptions."""
        return self._publish_sensor(packet, nonblocking=False)

    def try_publish_sensor(self, packet: dict):
        """Nonblocking consumed-input credit; False leaves all admission state alone."""
        return self._publish_sensor(packet, nonblocking=True) is not False

    def enable_sensor_admission_diagnostics(self, enabled: bool):
        """Opt in to an in-memory snapshot of the exact deferred attempt."""
        if type(enabled) is not bool:
            raise ValueError("sensor admission diagnostics requires a boolean")
        with self._condition:
            if enabled:
                self._sensor_admission_diagnostics_enabled = True
                self._sensor_admission_last_attempt = None
            else:
                self.__dict__.pop('_sensor_admission_diagnostics_enabled', None)
                self.__dict__.pop('_sensor_admission_last_attempt', None)

    def sensor_admission_diagnostics(self):
        """Return captured counters, never a later resampling of admission state."""
        with self._condition:
            return copy.deepcopy(getattr(self, '_sensor_admission_last_attempt', None))

    def _record_sensor_deferral(self, packet, window, byte_budget, *, frame_bytes=None, pair_bytes=None):
        # Called only while the original admission condition is held. No payload
        # copy, filesystem access, ACK handling or admission mutation occurs here.
        count_blocked = self._out_count >= self._max_count
        current_bytes_blocked = self._sensor_credit_bytes >= byte_budget
        projected_bytes_blocked = (None if pair_bytes is None else
                                   self._sensor_credit_bytes + pair_bytes > byte_budget)
        mailbox_bytes_blocked = (None if frame_bytes is None else
                                 self._out_bytes + frame_bytes > self._max_bytes)
        sequence = dict.get(packet, 'sequence') if isinstance(packet, dict) else None
        packet_id = dict.get(packet, 'packet_id') if isinstance(packet, dict) else None
        self._sensor_admission_last_attempt = dict(
            schema='activebench_sensor_admission_attempt_v1',
            attempt_monotonic_s=time.monotonic(),
            sequence=sequence if type(sequence) is int else None,
            packet_id=packet_id if type(packet_id) is str else None,
            phase='before_packet_copy' if frame_bytes is None else 'encoded_packet',
            consumption_window_blocked=self._last_sensor-self._last_consumed >= window,
            sensor_byte_budget_blocked=current_bytes_blocked or projected_bytes_blocked is True,
            outbound_mailbox_blocked=count_blocked or mailbox_bytes_blocked is True,
            current_sensor_bytes_blocked=current_bytes_blocked,
            projected_sensor_bytes_blocked=projected_bytes_blocked,
            outbound_count_blocked=count_blocked, outbound_bytes_blocked=mailbox_bytes_blocked,
            last_sensor_sequence=self._last_sensor, last_consumed_sensor_sequence=self._last_consumed,
            consumption_window_used=self._last_sensor-self._last_consumed,
            consumption_window_limit=window, sensor_credit_bytes=self._sensor_credit_bytes,
            sensor_byte_budget=byte_budget, outbound_message_count=self._out_count,
            outbound_message_limit=self._max_count, outbound_bytes=self._out_bytes,
            outbound_byte_limit=self._max_bytes, packet_frame_bytes=frame_bytes,
            packet_and_ack_bytes=pair_bytes,
            credit_return_scope='state_consumption_only_not_sensor_ack')

    def _publish_sensor(self, packet, *, nonblocking):
        self._require_streaming_episode()
        with self._condition:
            if self._end_input:
                raise RuntimeError("sensor input is closed after end_input")
            window, byte_budget = _sensor_admission_limits(self._max_count, self._max_bytes)
            if nonblocking:
                if window < 1:
                    raise TransportOverflow("atomic sensor and ACK admission requires at least two message slots")
                # Retry the same packet without repeated full-wire copies while
                # the consumption window or writer mailbox remains blocked.
                if (self._last_sensor-self._last_consumed >= window or self._sensor_credit_bytes >= byte_budget
                        or self._out_count >= self._max_count):
                    if getattr(self, '_sensor_admission_diagnostics_enabled', False):
                        self._record_sensor_deferral(packet, window, byte_budget)
                    return False
            frozen = copy.deepcopy(packet)
            frozen["observation"] = _mask_wire_observation(frozen["observation"], self._context["input_contract"])
            if self._context["input_contract"]["rgb"] == "withheld":
                frozen["rgb_ref"] = ""
            if self._context["input_contract"]["imu"] == "withheld":
                frozen["imu_ref"] = ""
            additions = _validate_sensor(frozen, self._context, self.episode_id,
                                         self._last_sensor, time.monotonic(), self._imu_rows)
            if self._last_sensor >= 0 and frozen["measurement_time_s"] < self._packets[self._last_sensor]["measurement_time_s"]:
                raise ValueError("sensor source times must not regress")
            if any(record["controller_anchor_id"] == frozen["controller_anchor_id"] for record in self._packets.values()):
                raise ValueError("sensor anchor ID must not be reused")
            frame=self._frame("sensor", packet=frozen)
            size=len(_encoded(frame))
            pair_size=size+len(_encoded(_sensor_ack_frame(self.episode_id,frozen)))
            if nonblocking:
                if pair_size > byte_budget:
                    raise TransportOverflow("sensor plus exact ACK exceeds fixed sensor byte budget")
                if self._sensor_credit_bytes+pair_size > byte_budget or self._out_bytes+size > self._max_bytes:
                    if getattr(self, '_sensor_admission_diagnostics_enabled', False):
                        self._record_sensor_deferral(packet, window, byte_budget,
                                                     frame_bytes=size, pair_bytes=pair_size)
                    return False
            self._enqueue(frame)
            self._packets[frozen["sequence"]] = frozen
            self._last_sensor = frozen["sequence"]
            self._imu_rows.update(additions)
            self._sensor_credits[frozen["sequence"]]=pair_size
            self._sensor_credit_bytes+=pair_size
            if getattr(self, '_sensor_admission_diagnostics_enabled', False):
                self._sensor_admission_last_attempt = None
            return frozen["packet_id"]

    def submit_feedback(self, feedback: dict):
        self._require_streaming_episode()
        with self._condition:
            frozen = copy.deepcopy(feedback)
            _validate_feedback(frozen, self._last_feedback)
            if frozen["episode_time_s"] > time.monotonic() - self._context["epoch_monotonic_s"]:
                raise ValueError("feedback cannot include future execution facts")
            self._enqueue(self._frame("feedback", feedback=frozen))
            self._last_feedback = frozen["feedback_id"]

    def set_compute_enabled(self, enabled: bool, control_id: str):
        self._require_streaming_episode()
        if not isinstance(enabled, bool) or not isinstance(control_id, str) or not control_id:
            raise ValueError("compute control requires a boolean and a stable nonempty ID")
        with self._condition:
            if control_id in self._controls:
                raise ValueError("compute control ID must not be reused")
            self._enqueue(self._frame("compute_control", enabled=enabled, control_id=control_id))
            self._controls[control_id] = enabled

    def end_input(self, last_sequence: int):
        self._require_streaming_episode()
        with self._condition:
            if self._end_input or _integer(last_sequence, "end input sequence", -1) != self._last_sensor:
                raise ValueError("end input must identify the final accepted sequence exactly once")
            self._enqueue(self._frame("end_input", last_sequence=last_sequence))
            self._end_input = True

    def _validate_plan_reference(self, request):
        reference = request["state_ref"]
        from activebench.realtime_protocol import StateRef
        state = StateRef.from_dict(reference)
        publication = self._publications.get(state.revision)
        if publication is None or publication["state_ref"] != reference or not publication["ready_for_planning"]:
            raise ValueError("plan must reference an exact validated ready revision")
        anchor = publication["planning_anchor"]
        if (request["anchor_id"] != anchor["controller_anchor_id"]
                or request["reference_time_s"] != anchor["measurement_time_s"]
                or request["motion_generation"] != anchor["motion_generation"]):
            raise ValueError("plan source must bind the selected revision's sensor anchor")

    def _validate_stream_event(self, event):
        if self._capabilities is None or self._capabilities.get("execution") != "streaming" or self._context is None:
            raise ValueError("streaming receipt arrived before begin_episode")
        if event.get("request_id") is not None:
            raise ValueError("independent streaming receipts must not impersonate planner replies")
        kind = event["type"]
        if kind == "episode_ack":
            if self._episode_ack or event.get("epoch_monotonic_s") != self._context["epoch_monotonic_s"]:
                raise ValueError("invalid or duplicate episode acknowledgement")
            self._episode_ack = True
        elif kind == "sensor_ack":
            sequence = event.get("sequence")
            packet = self._packets.get(sequence)
            if packet is None or sequence in self._sensor_acked or event.get("packet_id") != packet["packet_id"] or event.get("ack_scope") != "method_input_queue":
                raise ValueError("invalid or duplicate sensor acknowledgement")
            if sequence != len(self._sensor_acked):
                raise ValueError("sensor acknowledgements must preserve FIFO order")
            self._sensor_acked.add(sequence)
        elif kind == "control_ack":
            control_id = event.get("control_id")
            enabled, quiescent = event.get("compute_enabled"), event.get("quiescent")
            if control_id not in self._controls or control_id in self._control_acked or not isinstance(enabled, bool) or not isinstance(quiescent, bool) or enabled != self._controls[control_id] or (not enabled and not quiescent):
                raise ValueError("invalid or duplicate compute-control acknowledgement")
            self._control_acked.add(control_id)
        elif kind == "feedback_ack":
            feedback_id = event.get("feedback_id")
            if isinstance(feedback_id, bool) or not isinstance(feedback_id, int) or feedback_id > self._last_feedback or feedback_id != len(self._feedback_acked):
                raise ValueError("invalid or duplicate feedback acknowledgement")
            self._feedback_acked.add(feedback_id)
        elif kind == "end_of_input_ack":
            if not self._end_input or self._end_input_acked or event.get("last_sequence") != self._last_sensor or event.get("ack_scope") != "method_input_queue_end":
                raise ValueError("invalid end-of-input acknowledgement")
            self._end_input_acked = True
        elif kind == "state":
            publication = event["publication"]
            revision, consumed = _validate_publication(publication, self._context,
                self._packets, self._sensor_acked, self._last_revision, self._last_consumed,
                event["received_monotonic_s"])
            path = event["validated_payload_path"]
            if path in self._payload_paths:
                raise ValueError("state revisions must own distinct immutable manifest paths")
            self._payload_paths.add(path)
            self._publications[revision] = copy.deepcopy(publication)
            self._last_revision, self._last_consumed = revision, consumed
            # Readiness never gates consumption: an initialized state is not
            # required to return input credit. A queue ACK returns none.
            for sequence in tuple(self._sensor_credits):
                if sequence <= consumed:
                    self._sensor_credit_bytes-=self._sensor_credits.pop(sequence)

    def _prepare_state_event(self, event):
        # Snapshot only small immutable metadata while holding the mailbox lock.
        # All filesystem access/hash work is outside it so owner calls progress.
        with self._condition:
            if self._context is None or self._capabilities is None or self._capabilities.get("execution") != "streaming":
                raise ValueError("state arrived before the streaming epoch")
            context = self._context
            packets = dict(self._packets)
            acknowledged = set(self._sensor_acked)
            last_revision, last_consumed = self._last_revision, self._last_consumed
        publication = event["publication"]
        _validate_publication(publication, context, packets, acknowledged,
                              last_revision, last_consumed, event["received_monotonic_s"])
        path = _verify_manifest(publication, self._state_root, self._max_bytes)
        event["wire_received_monotonic_s"] = event["received_monotonic_s"]
        event["received_monotonic_s"] = time.monotonic()
        event["payload_validated"] = True
        event["validated_payload_path"] = path
        event["late"] = event["received_monotonic_s"] >= context["deadline_monotonic_s"]

    def _prepare_native_event(self, event):
        # Validation and hashing run in the reader, never on the simulator owner.
        from activebench.native_deadline import validate_snapshot
        with self._condition:
            if (self._native_deadline_policy != 'completed_operation_v1'
                    or self._pending_request is None
                    or event.get('request_id') != self._pending):
                raise ValueError('unnegotiated or unanchored native snapshot')
            request = copy.deepcopy(self._pending_request)
        record = validate_snapshot(event['publication'], self._state_root / 'native_snapshots',
            deadline_monotonic_s=request['deadline_monotonic_s'], expected_request=request,
            expected_method=self._agent_name, previous_revision=self._native_revision,
            used_paths=self._native_paths, received_monotonic_s=event['received_monotonic_s'])
        revision = event['publication']['revision']
        if revision <= self._native_revision:
            raise ValueError('native snapshot revisions must increase')
        self._native_revision = revision
        path = event['publication'].get('envelope_path')
        if path is not None:
            self._native_paths.add(path)
        event['validation'] = record
        self.native_publications.append(copy.deepcopy(record))

    def _validate_native_final_closed(self, event):
        """Validate terminal metadata without adding model I/O to the reader."""
        record = event.get('native_final')
        if (not isinstance(record, dict)
                or record.get('schema') != 'native_final_gaussian_export_v1'
                or record.get('status') not in ('exported', 'unavailable', 'error')
                or record.get('method_name') != self._agent_name
                or record.get('acquisition_deadline_monotonic_s') != self._native_final_deadline
                or record.get('online_credit') is not False
                or record.get('acquisition_credit') is not False
                or type(record.get('export_attempted')) is not bool
                or event.get('native_export_attempted') is not record['export_attempted']):
            raise ValueError('invalid terminal native Gaussian receipt')
        if record['status'] == 'exported':
            begin = _finite(record.get('export_begin_monotonic_s'), 'native export begin')
            end = _finite(record.get('export_end_monotonic_s'), 'native export end')
            if not begin <= end <= event['received_monotonic_s'] or not record['export_attempted']:
                raise ValueError('invalid terminal native Gaussian export timing')

    def poll_events(self):
        with self._condition:
            events = [event for event, _ in self._incoming]
            self._incoming.clear()
            self._in_bytes = 0
            if any(event is self._fatal for event in events):
                self._fatal_delivered = True
            if self._fatal is not None and not self._fatal_delivered:
                events.append(copy.deepcopy(self._fatal))
                self._fatal_delivered = True
            for event in events:
                if event["type"] in ("action", "scan_control", "takeoff_control", "error") and event.get("request_id") == self._pending:
                    self._pending = None
                    self._pending_request = None
                if self._cancelled:
                    event["cancelled"] = True
            return events

    def reply_query(self, query_id: str, *, result=None, error=None):
        if result is not None and error is not None:
            raise ValueError("scene query reply cannot contain both result and error")
        with self._condition:
            if query_id not in self._queries:
                raise ValueError("unknown or already replied scene query ID")
            request_id = self._queries[query_id]
            self._enqueue(self._frame("query_reply", query_id=query_id,
                request_id=request_id, ok=error is None, result=result,
                error=None if error is None else str(error)))
            del self._queries[query_id]

    def _legacy_cleanup_control(self):
        if (self._legacy_drain_timeout_s <= 0 or self._capabilities is None
                or self._capabilities.get('execution') != 'legacy_blocking'):
            return None
        if self._legacy_drain_deadline is None:
            origin = time.monotonic()
            pending = getattr(self, '_pending_request', None)
            if pending is not None:
                origin = min(origin, pending['deadline_monotonic_s'])
            self._legacy_drain_deadline = origin + self._legacy_drain_timeout_s
            self._legacy_teardown_deadline = self._legacy_drain_deadline + self._legacy_cleanup_grace_s
        return dict(legacy_drain_policy='bounded_postdeadline_v1',
                    legacy_drain_deadline_monotonic_s=self._legacy_drain_deadline,
                    cleanup_deadline_monotonic_s=self._legacy_teardown_deadline)

    def _streaming_cleanup_control(self, close_grace_s=None):
        """Freeze first-cancel absolute bounds; close can tighten, never extend."""
        with self._condition:
            return self._streaming_cleanup_control_locked(close_grace_s)

    def _streaming_cleanup_control_locked(self, close_grace_s=None):
        now = time.monotonic()
        configured = getattr(self, '_streaming_cleanup_grace_s', STREAMING_CLEANUP_BUDGET_S)
        duration = configured if close_grace_s is None else min(configured,close_grace_s)
        cached = getattr(self, '_streaming_cleanup_control_cached', None)
        if cached is None:
            outer = now + duration
            inner = outer - min(2.,duration*.2)
        else:
            outer = cached['cleanup_deadline_monotonic_s']
            inner = cached['method_cleanup_deadline_monotonic_s']
            if close_grace_s is not None and now+close_grace_s < outer:
                outer = now+close_grace_s
                inner = min(inner,outer-min(2.,close_grace_s*.2))
        self._streaming_cleanup_control_cached = dict(cleanup_deadline_monotonic_s=outer,
            method_cleanup_deadline_monotonic_s=inner)
        return dict(self._streaming_cleanup_control_cached)

    def cancel(self, reason: str):
        with self._condition:
            if self._cancelled or self._stopping:
                return
            self._cancelled = True
        try:
            control = self._legacy_cleanup_control() or self._streaming_cleanup_control()
            self._enqueue(self._frame("cancel", reason=str(reason), **control), allow_cancelled=True)
        except (RuntimeError, TransportOverflow):
            # Admission stopped immediately; close owns escalation of hung work.
            pass

    def _owned_processes(self):
        """Discover live owned groups, descendants, and inherited ownership tags.

        Linux /proc permits finding reparented setsid descendants that retain the
        tag. Processes deliberately clearing their environment after escaping
        are outside this best-effort process boundary; this is not a sandbox.
        """
        parents, live, owned = {}, set(), set()
        tag = ("ACTIVEBENCH_RUNTIME_OWNER=" + self.episode_id).encode()
        for path in Path("/proc").glob("[0-9]*"):
            try:
                fields = (path / "stat").read_text().rsplit(") ", 1)[1].split()
                pid = int(path.name)
                parents[pid] = int(fields[1])
                if fields[0] == "Z":
                    continue
                live.add(pid)
                if int(fields[2]) == self.pgid or tag in (path / "environ").read_bytes().split(b"\0"):
                    owned.add(pid)
            except (OSError, ValueError, IndexError):
                continue
        owned.add(self.pid)
        changed = True
        while changed:
            extra = {pid for pid, parent in parents.items() if parent in owned} - owned
            changed = bool(extra)
            owned.update(extra)
        return sorted(owned & live)

    def close(self, *, grace_s=5.0, term_s=1.0, kill_s=1.0):
        if self._cleanup is not None:
            return copy.deepcopy(self._cleanup)
        for duration in (grace_s, term_s, kill_s):
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("cleanup durations must be finite and nonnegative")
        started = time.monotonic()
        legacy_control = self._legacy_cleanup_control()
        if legacy_control is not None:
            grace_s = max(0., self._legacy_teardown_deadline - started)
        else:
            streaming_control = self._streaming_cleanup_control(grace_s)
            grace_s = max(0.,streaming_control['cleanup_deadline_monotonic_s']-started)
        with self._condition:
            self._close_requested = True
            if not self._worker_closed:
                try:
                    control = legacy_control or streaming_control
                    self._enqueue(self._frame("close", **control), allow_cancelled=True)
                except (RuntimeError, TransportOverflow):
                    pass
        signalled = []
        process_deadline = started + grace_s + term_s + kill_s
        channel_deadline = process_deadline
        if self._wire is not None:
            process_deadline = max(started, process_deadline - .1)
        for signum, duration in ((None, grace_s), (signal.SIGTERM, term_s), (signal.SIGKILL, kill_s)):
            end = min(time.monotonic() + duration, process_deadline)
            owned = self._owned_processes()
            returncode = self._proc.poll()
            if signum is not None:
                # Discovery can omit this known child while it is exiting.
                # Popen handles its own poll/signal identity and exit races.
                if returncode is None:
                    self._proc.send_signal(signum)
                    if self._proc.returncode is None:
                        signalled.append(dict(pid=self.pid, signal=int(signum)))
                for pid in owned:
                    if pid == self.pid:
                        continue
                    try:
                        os.kill(pid, signum)
                        signalled.append(dict(pid=pid, signal=int(signum)))
                    except ProcessLookupError:
                        pass
            while time.monotonic() < end:
                if (signum is None and legacy_control is not None and not self._worker_closed
                        and time.monotonic() >= (self._legacy_teardown_deadline
                            if self._native_deadline_policy == 'final_gaussian_v1'
                            else self._legacy_drain_deadline)):
                    break
                returncode = self._proc.poll()
                if not owned and returncode is not None:
                    break
                remaining_s = min(end, process_deadline) - time.monotonic()
                if remaining_s <= 0:
                    break
                if not owned and returncode is None:
                    # A protocol ACK/empty live scan is not a reap receipt.
                    # No condition lock is held and no extra budget is added.
                    try:
                        self._proc.wait(timeout=min(5., remaining_s))
                    except subprocess.TimeoutExpired:
                        pass  # Proceed to the existing TERM/KILL escalation.
                else:
                    time.sleep(min(.02, remaining_s))
                owned = self._owned_processes()
            if not owned and self._proc.poll() is not None:
                break
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        if self._wire is not None:
            self._wire.close(deadline_monotonic_s=channel_deadline)
        # Killing the worker unblocks pipe I/O. Joins remain bounded even when
        # an escaped descendant keeps an inherited file descriptor open.
        self._writer.join(timeout=.1)
        self._reader.join(timeout=.1)
        remaining = self._owned_processes()
        returncode = self._proc.poll()
        threads_stopped = not self._writer.is_alive() and not self._reader.is_alive()
        if self._wire is not None:
            wire_stats = self._wire.stats()
            threads_stopped = threads_stopped and all(wire_stats.get(key) is True for key in
                ('cleanup_complete', 'executor_thread_stopped', 'cleanup_thread_stopped'))
        if threads_stopped:
            for stream in (self._proc.stdin, self._proc.stdout):
                if stream is not None:
                    stream.close()
        self._stderr.close()
        self._cleanup = dict(pid=self.pid, pgid=self.pgid, episode_id=self.episode_id,
            returncode=returncode, reaped=returncode is not None,
            remaining_owned_pids=remaining, signalled=signalled,
            threads_stopped=threads_stopped, cleanup_wall_s=time.monotonic() - started,
            worker_cleanup=copy.deepcopy(self._worker_cleanup),
            worker_closed_receipt=copy.deepcopy(self._worker_closed_receipt),
            legacy_drain_control=legacy_control,
            transport_sensor_cache=dict(enabled=self.continuous_sensor_cache,
                enqueued=self._cache_enqueued, last_sensor_sequence=self._cache_last_sensor,
                scope='host admission, not DDS completion or method consumption'),
            peak_outgoing_messages=self._peak_out_count,
            peak_outgoing_bytes=self._peak_out_bytes,
            peak_incoming_messages=self._peak_in_count,
            peak_incoming_bytes=self._peak_in_bytes,
            transport=self.transport_mode,
            ros_wire=None if self._wire is None else self._wire.stats())
        (self._output_dir / "realtime-cleanup.json").write_text(json.dumps(self._cleanup, indent=2) + "\n")
        return copy.deepcopy(self._cleanup)


class _StreamingWorker:
    """Receiver, planner owner, perception callbacks and one bounded writer.

    Sensor reservations survive their queue ACK until a completed state reports
    consumption. Planner/feedback jobs and outgoing frames share the aggregate
    bounds, including frames held by a blocked writer. No queue silently drops.
    """

    def __init__(self, agent, info, capabilities, setup, read, proto_out, episode_id, max_bytes):
        self.agent, self.info, self.capabilities = agent, info, capabilities
        self.setup, self.read, self.proto_out = setup, read, proto_out
        self.episode_id, self.max_bytes = episode_id, max_bytes
        self.max_count = int(os.environ["ACTIVEBENCH_RUNTIME_MAX_PENDING_MESSAGES"])
        self.state_root = Path(os.environ["ACTIVEBENCH_RUNTIME_STATE_ROOT"])
        self.receiver_ident = threading.get_ident()
        self.perception_ident = None
        self.condition = threading.Condition()
        self.callback_order = threading.RLock()
        self.charges = {}
        self.bytes = self.peak_count = self.peak_bytes = 0
        self.outgoing, self.jobs = deque(), deque()
        self.closing = self.fatal = False
        self.context = None
        self.packets, self.acknowledged, self.imu_rows = {}, set(), {}
        self.last_sensor = self.last_feedback = self.last_revision = self.last_consumed = -1
        self.feedback_ended = self.input_ended = False
        self.controls, self.control_acked = {}, set()
        self.publications, self.used_paths = {}, set()
        self.seen_requests = set()
        self.planning_request = None
        self.planner_busy = None
        self.planner_cleanup_error = None
        self.planner_cleanup_completed = False
        self.planner_setup_ready = threading.Event()
        self.planner_setup_error = None
        self.cleanup_deadline_monotonic_s = None
        self.query_sequence = 0
        self.pending_query = None
        self.query_result = None
        self.writer = threading.Thread(target=self._writer_loop, daemon=True,
                                       name="activebench-stream-writer")
        self.planner = threading.Thread(target=self._planner_loop, daemon=True,
                                        name="activebench-stream-planner-owner")

    def _reserve(self, token, size):
        self._reserve_many(((token,size),))

    def _reserve_many(self, reservations):
        with self.condition:
            if self.fatal or self.closing:
                raise RuntimeError("streaming worker has stopped admission")
            tokens=[token for token,size in reservations]
            size=sum(size for token,size in reservations)
            if len(set(tokens))!=len(tokens) or any(token in self.charges for token in tokens):
                raise ValueError("duplicate worker reservation ID")
            if len(self.charges)+len(tokens) > self.max_count or self.bytes + size > self.max_bytes:
                raise TransportOverflow("aggregate streaming worker item/byte queue overflow")
            self.charges.update(reservations)
            self.bytes += size
            self.peak_count = max(self.peak_count, len(self.charges))
            self.peak_bytes = max(self.peak_bytes, self.bytes)

    def _release(self, token):
        with self.condition:
            self.bytes -= self.charges.pop(token, 0)

    def _send(self, kind, request_id=None, **payload):
        data = _encoded(dict(protocol=WIRE_PROTOCOL, episode_id=self.episode_id,
                             type=kind, request_id=request_id, **payload))
        token = "output:" + uuid.uuid4().hex
        with self.condition:
            # The default Condition uses an RLock: reserve and commit are one
            # admission transaction with cancellation, never two lock windows.
            self._reserve(token, len(data))
            self.outgoing.append((token, data, None))
            self.condition.notify_all()

    def _fail(self, error, request_id=None):
        with self.condition:
            if self.fatal or self.closing:
                return
            self.fatal = True
            # One bounded terminal frame bypasses a full mailbox. It does not
            # replace retained work and is the only overload exception.
            message = str(error)[:min(1024, max(64, self.max_bytes // 4))]
            frame = dict(protocol=WIRE_PROTOCOL, episode_id=self.episode_id,
                type="error", request_id=request_id, message=message, fatal=True,
                worker_peak_messages=self.peak_count, worker_peak_bytes=self.peak_bytes)
            self.outgoing.append((None, _encoded(frame), 1))
            self.condition.notify_all()

    def _writer_loop(self):
        try:
            while True:
                with self.condition:
                    while not self.outgoing:
                        self.condition.wait()
                    token, data, exit_code = self.outgoing.popleft()
                _write_frame(self.proto_out, data)
                if token is not None:
                    self._release(token)
                if exit_code is not None:
                    os._exit(exit_code)
        except Exception:
            # The host detects EOF and owns cleanup of descendants.
            os._exit(1)

    def _assert_perception_owner(self):
        identity = threading.get_ident()
        if identity in (self.receiver_ident, self.planner.ident):
            raise RuntimeError("state/control callbacks require the independent perception owner")
        # Release this lock before entering callback_order; no reversed nested
        # lock acquisition is introduced into metadata reception/publication.
        with self.condition:
            if self.perception_ident is None:
                self.perception_ident = identity
            elif self.perception_ident != identity:
                raise RuntimeError("only one perception owner may publish estimator state/control")

    def emit_state(self, publication):
        try:
            if self.closing or self.fatal:
                return
            self._assert_perception_owner()
            frozen = copy.deepcopy(publication)
            with self.callback_order:
                if self.context is None:
                    raise ValueError("state cannot publish before begin_episode")
                revision, consumed = _validate_publication(frozen, self.context, self.packets,
                    self.acknowledged, self.last_revision, self.last_consumed, time.monotonic())
                # Payload validation/hashing belongs to the host reader and
                # immediately-before-plan worker check, not perception callbacks.
                for sequence in range(self.last_consumed + 1, consumed + 1):
                    self._release("sensor:%s" % sequence)
                self.publications[revision] = frozen
                self.last_revision, self.last_consumed = revision, consumed
                self._send("state", publication=frozen)
        except Exception as exc:
            self._fail("state callback failed: %s" % exc)

    def emit_control(self, control):
        try:
            if self.closing or self.fatal:
                return
            self._assert_perception_owner()
            if not isinstance(control, dict) or set(control) != {"control_id", "compute_enabled", "quiescent"}:
                raise ValueError("compute control callback requires its exact receipt fields")
            with self.callback_order:
                control_id = control["control_id"]
                enabled, quiescent = control["compute_enabled"], control["quiescent"]
                if (control_id not in self.controls or control_id in self.control_acked
                        or not isinstance(enabled, bool) or not isinstance(quiescent, bool)
                        or enabled != self.controls[control_id] or (not enabled and not quiescent)):
                    raise ValueError("unknown/duplicate or nonquiescent compute control callback")
                self._release("control:" + control_id)
                self._send("control_ack", **copy.deepcopy(control))
                self.control_acked.add(control_id)
        except Exception as exc:
            self._fail("compute control callback failed: %s" % exc)

    def emit_error(self, message):
        self._fail("method streaming error: %s" % message)

    def query(self, request):
        if threading.get_ident() != self.planner.ident or self.planning_request is None:
            raise RuntimeError("scene queries require the planner owner")
        if not isinstance(request, dict) or request.get("service") not in self.info.required_services:
            raise RuntimeError("undeclared scene-query service")
        request_id = self.planning_request["request_id"]
        with self.condition:
            self.query_sequence += 1
            query_id = "%s:q%s" % (request_id, self.query_sequence)
            self.pending_query = (query_id, request_id)
            self._send("query", request_id=request_id, query_id=query_id,
                       request=request, requested_monotonic_s=time.monotonic())
            while self.query_result is None and not self.fatal and not self.closing:
                self.condition.wait()
            if self.fatal or self.closing:
                raise RuntimeError("scene query cancelled by runtime")
            result = self.query_result
            self.query_result = self.pending_query = None
            self._release("query_reply:" + query_id)
        if not result["ok"]:
            raise RuntimeError("scene query error: %s" % result.get("error"))
        return result.get("result")

    def _plan(self, payload):
        request = payload["request"]
        reference = request["state_ref"]
        if reference is None:
            if not self.capabilities["plan_without_state"]:
                raise UnsupportedCapability("method requires a ready immutable state")
        else:
            from activebench.realtime_protocol import StateRef
            state = StateRef.from_dict(reference)
            with self.callback_order:
                publication = copy.deepcopy(self.publications.get(state.revision))
            if publication is None or publication["state_ref"] != reference or not publication["ready_for_planning"]:
                raise ValueError("planner must read the exact published ready revision")
            anchor = publication["planning_anchor"]
            if (request["anchor_id"] != anchor["controller_anchor_id"]
                    or request["reference_time_s"] != anchor["measurement_time_s"]
                    or request["motion_generation"] != anchor["motion_generation"]):
                raise ValueError("planner request does not bind its revision anchor")
            _verify_manifest(publication, self.state_root, self.max_bytes)
        observation = Observation.from_dict(payload["observation"])
        started = time.monotonic()
        self.planning_request = request
        try:
            action = self.agent.plan(observation, state_ref=copy.deepcopy(reference), request=copy.deepcopy(request))
            created = time.monotonic()
            if isinstance(action, TakeoffControlReply):
                if self.capabilities.get(TAKEOFF_CAPABILITY) is not True:
                    raise UnsupportedCapability("agent returned unnegotiated takeoff control")
            elif isinstance(action, ScanControlReply):
                if self.capabilities.get(SCAN_CAPABILITY) is not True:
                    raise UnsupportedCapability("agent returned unnegotiated scan control")
            elif not isinstance(action, AgentAction):
                raise TypeError("agent.plan must return an AgentAction or negotiated ScanControlReply")
            diagnostics = None
            if self.info.emits_decision_diagnostics:
                callback = getattr(self.agent, "decision_diagnostics", None)
                if not callable(callback):
                    raise UnsupportedCapability("declared diagnostics callback is absent")
                diagnostics = callback()
                if diagnostics is not None and not isinstance(diagnostics, dict):
                    raise ValueError("decision diagnostics must be an object or null")
            with self.condition:
                self.planner_busy = None
            reply_type = "takeoff_control" if isinstance(action, TakeoffControlReply) else "scan_control" if isinstance(action, ScanControlReply) else "action"
            self._send(reply_type, request_id=request["request_id"], **{reply_type: action.to_dict()},
                diagnostics=diagnostics, request=request, planning_started_monotonic_s=started,
                created_monotonic_s=created, completed_monotonic_s=time.monotonic())
        finally:
            self.planning_request = None

    def _planner_loop(self):
        try:
            try:
                preparation = getattr(self.agent, "prepare_planning", None)
                if callable(preparation):
                    preparation()
            except BaseException as exc:
                # Do not emit an error that makes the writer exit before owned
                # partial-setup resources have been closed.
                self.planner_setup_error = "%s: %s" % (type(exc).__name__, exc)
                return
            finally:
                self.planner_setup_ready.set()
            while True:
                with self.condition:
                    while not self.jobs and not self.closing and not self.fatal:
                        self.condition.wait()
                    if self.closing or self.fatal:
                        return
                    token, payload = self.jobs.popleft()
                try:
                    if payload["op"] == "act":
                        self._plan(payload)
                    else:
                        feedback = payload["feedback"]
                        self.agent.on_action_feedback(copy.deepcopy(feedback))
                        self._send("feedback_ack", feedback_id=feedback["feedback_id"],
                                   ack_scope="planner_owner_processed")
                except Exception as exc:
                    if not self.closing:
                        traceback.print_exc()
                        request_id = payload["request"]["request_id"] if payload["op"] == "act" else None
                        self._fail("%s: %s" % (type(exc).__name__, exc), request_id=request_id)
                    return
                finally:
                    self._release(token)
        finally:
            # Resource teardown belongs to the same owner that planned/mutated.
            try:
                callback = getattr(self.agent,"close_planning",None)
                if callable(callback): callback()
                self.planner_cleanup_completed = True
            except Exception as exc:
                self.planner_cleanup_error = "%s: %s" % (type(exc).__name__,exc)

    def _shutdown(self, payload):
        started = time.monotonic()
        declared = payload.get("cleanup_deadline_monotonic_s", started+STREAMING_CLEANUP_BUDGET_S)
        outer = _finite(declared,"cleanup deadline")
        deadline = _finite(payload.get('method_cleanup_deadline_monotonic_s',outer), 'method cleanup deadline')
        if deadline > outer:
            raise ValueError('method cleanup deadline exceeds transport deadline')
        self.cleanup_deadline_monotonic_s = deadline
        with self.condition:
            self.closing = True
            self.condition.notify_all()
        errors = []
        cancel = getattr(self.agent,"cancel_streaming",None)
        if callable(cancel):
            try: cancel(payload.get("reason","close"),deadline_monotonic_s=deadline)
            except Exception as exc: errors.append("cancel hook: %s: %s" % (type(exc).__name__,exc))
        perception = None
        try:
            callback = self.agent.close_streaming
            # Explicit compatibility for the existing no-keyword close hook.
            parameters = inspect.signature(callback).parameters
            accepts_deadline = "deadline_monotonic_s" in parameters or any(p.kind==inspect.Parameter.VAR_KEYWORD for p in parameters.values())
            perception = callback(deadline_monotonic_s=deadline) if accepts_deadline else callback()
            if perception is not None and not isinstance(perception,dict):
                raise ValueError("stream close receipt must be an object or null")
        except Exception as exc: errors.append("perception close: %s: %s" % (type(exc).__name__,exc))
        self.planner.join(timeout=max(0.,deadline-time.monotonic()))
        planner_stopped = not self.planner.is_alive()
        # Legacy hooks promise owner teardown on return; verify conventional
        # owner handles when available and preserve their declared interface.
        owners = [getattr(self.agent,name,None) for name in ("thread","consumer")]
        live_owners = [owner.name for owner in owners if isinstance(owner,threading.Thread) and owner.is_alive()]
        perception_stopped = (perception.get("perception_stopped") is True if isinstance(perception,dict) else not live_owners)
        if isinstance(perception,dict) and perception.get("method_threads_stopped") is False: perception_stopped = False
        if live_owners: perception_stopped = False
        if isinstance(perception,dict) and perception.get("cleanup_error"): errors.append(str(perception["cleanup_error"]))
        if self.planner_cleanup_error: errors.append("planner close: "+self.planner_cleanup_error)
        diagnostic_finalization = None
        finalize = getattr(self.agent, "finalize_diagnostics", None)
        if callable(finalize):
            owners_stopped = (planner_stopped and self.planner_cleanup_completed and perception_stopped
                and isinstance(perception,dict) and perception.get('method_threads_stopped') is True)
            if not owners_stopped:
                diagnostic_finalization = dict(status="not_called_owners_live", original_deadline_monotonic_s=deadline)
                errors.append("diagnostic finalization: method owners not confirmed stopped")
            elif time.monotonic() >= deadline:
                diagnostic_finalization = dict(status="not_called_deadline", original_deadline_monotonic_s=deadline)
                errors.append("diagnostic finalization: original cleanup deadline exhausted")
            else:
                try:
                    diagnostic_finalization = finalize(deadline_monotonic_s=deadline)
                    if not isinstance(diagnostic_finalization, dict):
                        raise ValueError("diagnostic finalization receipt must be an object")
                    if (diagnostic_finalization.get('clean') is not True
                            or diagnostic_finalization.get('within_deadline') is not True
                            or diagnostic_finalization.get('status') != 'completed'):
                        errors.append("diagnostic finalization lacks an affirmative completed receipt")
                    if time.monotonic() > deadline:
                        errors.append("diagnostic finalization exceeded original cleanup deadline")
                except Exception as exc:
                    errors.append("diagnostic finalization: %s: %s" % (type(exc).__name__, exc))
                    detail=getattr(exc,'receipt',None)
                    diagnostic_finalization = (copy.deepcopy(detail) if isinstance(detail,dict) else
                        dict(status="failed", error=str(exc), original_deadline_monotonic_s=deadline))
        clean = planner_stopped and self.planner_cleanup_completed and perception_stopped and not errors and time.monotonic()<=deadline
        receipt = dict(schema="activebench_cooperative_shutdown_v1",clean=clean,
            cleanup_began_monotonic_s=started,cleanup_deadline_monotonic_s=deadline,cleanup_completed_monotonic_s=time.monotonic(),
            cleanup_transport_deadline_monotonic_s=outer,cleanup_transport_reserve_s=outer-deadline,
            planner_stopped=planner_stopped,planner_cleanup_completed=self.planner_cleanup_completed,
            perception_stopped=perception_stopped,perception_receipt=perception,live_owner_threads=live_owners,
            errors=errors,censored_queued_jobs=len(self.jobs),acquisition_credit_added=False)
        if callable(finalize):
            receipt['diagnostic_finalization'] = diagnostic_finalization
        return receipt

    def _dispatch(self, payload):
        op = payload["op"]
        size = len(_encoded(payload))
        if op == "begin_episode":
            if self.context is not None:
                raise ValueError("duplicate begin_episode")
            context = copy.deepcopy(payload["context"])
            _validate_context(context, self.info, self.setup["options"].get("input_mode", "minimal"), time.monotonic())
            self.context = context
            self.agent.begin_episode(copy.deepcopy(context))
            self._send("episode_ack", epoch_monotonic_s=context["epoch_monotonic_s"])
            return
        if self.context is None:
            raise ValueError("begin_episode must precede streaming requests")
        if op == "sensor":
            if self.input_ended:
                raise ValueError("sensor received after end input")
            packet = copy.deepcopy(payload["packet"])
            additions = _validate_sensor(packet, self.context, self.episode_id,
                                          self.last_sensor, time.monotonic(), self.imu_rows)
            if self.last_sensor >= 0 and packet["measurement_time_s"] < self.packets[self.last_sensor]["measurement_time_s"]:
                raise ValueError("sensor source times must not regress")
            if any(item["controller_anchor_id"] == packet["controller_anchor_id"] for item in self.packets.values()):
                raise ValueError("duplicate sensor anchor")
            token = "sensor:%s" % packet["sequence"]
            ack_token="output:"+uuid.uuid4().hex
            ack_data=_encoded(_sensor_ack_frame(self.episode_id,packet))
            with self.callback_order:
                # Both charges precede the agent side effect. A full mailbox
                # cannot admit an input and then fail to reserve its queue ACK.
                self._reserve_many(((token,size),(ack_token,len(ack_data))))
                try:
                    self.packets[packet["sequence"]] = packet
                    self.agent.enqueue_sensor(copy.deepcopy(packet))
                except BaseException:
                    self.packets.pop(packet["sequence"],None)
                    self._release(token)
                    self._release(ack_token)
                    raise
                with self.condition:
                    self.acknowledged.add(packet["sequence"])
                    self.last_sensor = packet["sequence"]
                    self.imu_rows.update(additions)
                    self.outgoing.append((ack_token,ack_data,None))
                    self.condition.notify_all()
        elif op in ("act", "feedback"):
            if op == "act":
                request = payload["request"]
                _validate_request(request)
                if (request["request_id"] in self.seen_requests or self.planner_busy is not None):
                    raise Busy("duplicate or second planner request while a plan is in flight")
                if time.monotonic() >= self.context["deadline_monotonic_s"] or request["deadline_monotonic_s"] != self.context["deadline_monotonic_s"]:
                    raise ValueError("planner request is outside its episode deadline")
                token = "plan:" + request["request_id"]
                self.planner_busy = request["request_id"]
                self.seen_requests.add(request["request_id"])
            else:
                feedback = payload["feedback"]
                _validate_feedback(feedback, self.last_feedback)
                if self.feedback_ended or feedback["episode_time_s"] > time.monotonic() - self.context["epoch_monotonic_s"]:
                    raise ValueError("feedback is future or follows episode end")
                token = "feedback:%s" % feedback["feedback_id"]
                self.last_feedback = feedback["feedback_id"]
                self.feedback_ended = feedback["event"] == "episode_ended"
            self._reserve(token, size)
            with self.condition:
                self.jobs.append((token, copy.deepcopy(payload)))
                self.condition.notify_all()
        elif op == "compute_control":
            control_id, enabled = payload["control_id"], payload["enabled"]
            if not isinstance(control_id, str) or not control_id or control_id in self.controls or not isinstance(enabled, bool):
                raise ValueError("invalid/duplicate compute control ID")
            self._reserve("control:" + control_id, size)
            with self.callback_order:
                self.controls[control_id] = enabled
                self.agent.set_compute_enabled(enabled, control_id)
        elif op == "end_input":
            last_sequence = _integer(payload["last_sequence"], "end input sequence", -1)
            if self.input_ended or last_sequence != self.last_sensor:
                raise ValueError("invalid or duplicate end input sequence")
            with self.callback_order:
                self.agent.end_input(last_sequence)
                self.input_ended = True
                self._send("end_of_input_ack", last_sequence=last_sequence,
                           ack_scope="method_input_queue_end")
        elif op == "query_reply":
            with self.condition:
                if self.pending_query != (payload.get("query_id"), payload.get("request_id")) or self.query_result is not None:
                    raise ValueError("unknown/duplicate scene query reply ID")
                self._reserve("query_reply:" + payload["query_id"], size)
                self.query_result = copy.deepcopy(payload)
                self.condition.notify_all()
        else:
            raise ValueError("unknown streaming operation %r" % op)

    def serve(self):
        # Capability and hook checks have already completed before reset.
        self.agent.reset(seed=self.setup["seed"], task=self.setup.get("task"))
        setter = getattr(self.agent, "set_scene_query", None)
        if callable(setter):
            setter(self.query)
        self.writer.start()
        self.planner.start()
        try:
            setup_deadline = self.setup.get("setup_deadline_monotonic_s", time.monotonic() + 120.)
            remaining = max(0., _finite(setup_deadline, "setup deadline") - time.monotonic())
            if (not self.planner_setup_ready.wait(remaining) or self.planner_setup_error is not None
                    or time.monotonic() >= setup_deadline):
                cleanup = self._shutdown(dict(reason="planner_setup_failed", cleanup_deadline_monotonic_s=time.monotonic() + STREAMING_CLEANUP_BUDGET_S))
                self._setup_failure(self.planner_setup_error or "planner preparation exceeded original setup deadline", cleanup)
                return 1
            try:
                self.agent, embodiment_receipt = _configure_worker_embodiment(self.agent, self.setup)
            except Exception as exc:
                cleanup = self._shutdown(dict(reason="embodiment_setup_failed",
                    cleanup_deadline_monotonic_s=time.monotonic() + STREAMING_CLEANUP_BUDGET_S))
                self._setup_failure("embodiment setup failed: %s: %s" % (type(exc).__name__, exc), cleanup)
                return 1
            self.agent.start_streaming(emit_state=self.emit_state,
                emit_control=self.emit_control, emit_error=self.emit_error)
            if time.monotonic() >= setup_deadline:
                cleanup = self._shutdown(dict(reason="planner_setup_failed", cleanup_deadline_monotonic_s=time.monotonic() + STREAMING_CLEANUP_BUDGET_S))
                self._setup_failure("stream callbacks exceeded original setup deadline", cleanup)
                return 1
            self._send("ready", info=self.info.__dict__, capabilities=self.capabilities,
                       factory_inputs=self.setup["factory_inputs"],
                       **({"embodiment_receipt": embodiment_receipt} if embodiment_receipt is not None else {}))
            while True:
                payload = self.read()
                if payload["op"] in ("cancel", "close"):
                    cleanup = self._shutdown(payload)
                    frame = dict(protocol=WIRE_PROTOCOL, episode_id=self.episode_id,
                        type="closed", request_id=None, reason=payload.get("reason", "close"),
                        worker_peak_messages=self.peak_count, worker_peak_bytes=self.peak_bytes,cleanup=cleanup)
                    with self.condition:
                        self.outgoing.append((None, _encoded(frame), 0 if cleanup["clean"] else 1))
                        self.condition.notify_all()
                    self.writer.join()
                    return 0 if cleanup["clean"] else 1
                self._dispatch(payload)
        except EOFError:
            return 0
        except Exception as exc:
            traceback.print_exc()
            self._fail("%s: %s" % (type(exc).__name__, exc))
            self.writer.join()
            return 1

    def _setup_failure(self, message, cleanup):
        # Admission remains closed after cleanup. Send one terminal evidence
        # frame directly; _fail deliberately suppresses frames while closing.
        frame = dict(protocol=WIRE_PROTOCOL, episode_id=self.episode_id,
            type="error", request_id=None, message=str(message), fatal=True,
            setup_cleanup=cleanup, worker_peak_messages=self.peak_count,
            worker_peak_bytes=self.peak_bytes)
        with self.condition:
            self.outgoing.append((None, _encoded(frame), 1))
            self.condition.notify_all()
        self.writer.join()


def _configure_worker_embodiment(agent, setup):
    """Setup-only receiver hook, after reset/preparation and before ready."""
    if "embodiment" not in setup and "embodiment_policy" not in setup:
        return agent, None
    from activebench.embodiment_receivers import configure_receiver
    return configure_receiver(agent, sys.argv[1], setup.get("embodiment"),
                              setup.get("embodiment_policy"))


def _worker_main():
    wire = None
    transport = os.environ.get('ACTIVEBENCH_RUNTIME_TRANSPORT', 'pipe')
    if transport not in ('pipe', 'ros2_v1'):
        raise ValueError('unsupported realtime worker transport')
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    import pdb
    def no_debugger(*args, **kwargs):
        raise RuntimeError("interactive debugger unavailable in benchmark worker")
    pdb.set_trace = no_debugger
    max_bytes = int(os.environ.get("ACTIVEBENCH_RUNTIME_MAX_FRAME_BYTES", "8388608"))
    episode_id = os.environ["ACTIVEBENCH_RUNTIME_OWNER"]
    if transport == 'ros2_v1':
        from activebench.ros_wire import RosWireEndpoint
        proto_out.close()
        parent_pid = os.getppid()
        wire = RosWireEndpoint(role='worker', episode_id=episode_id,
            max_messages=int(os.environ['ACTIVEBENCH_RUNTIME_MAX_PENDING_MESSAGES']),
            max_bytes=max_bytes,
            setup_deadline_monotonic_s=float(os.environ['ACTIVEBENCH_ROS_SETUP_DEADLINE']),
            log_path=os.environ['ACTIVEBENCH_ROS_LOG_PATH'])
        wire.set_peer_alive(lambda: parent_pid > 1 and os.getppid() == parent_pid)
        proto_out = wire
    owner_thread = threading.get_ident()
    current_request = None
    query_sequence = 0
    native_revision = 0
    native_policy = 'none'
    acquisition_deadline = None
    last_completed_operation = None
    interrupted_operation = None
    final_native_receipt = None
    agent = None
    info = None
    legacy_hooks = {}
    adapter_cleanup = None
    adapter_close_attempted = False

    def close_legacy_adapter(deadline=None):
        nonlocal adapter_cleanup, adapter_close_attempted
        if not legacy_hooks or adapter_close_attempted:
            return adapter_cleanup
        adapter_close_attempted = True
        timeout = 10. if deadline is None else max(0., min(10., float(deadline) - time.monotonic()))
        adapter_cleanup = agent.close(timeout_s=timeout)
        # Only public JSON evidence crosses the owner boundary.
        adapter_cleanup = json.loads(json.dumps(adapter_cleanup, allow_nan=False))
        return adapter_cleanup

    def read():
        line = wire.receive() if wire is not None else sys.stdin.buffer.readline(max_bytes + 1)
        if not line:
            raise EOFError("runtime closed worker input")
        if len(line) > max_bytes or not line.endswith(b"\n"):
            raise ValueError("runtime frame exceeded byte bound")
        payload = json.loads(line)
        if payload.get("protocol") != WIRE_PROTOCOL or payload.get("episode_id") != episode_id:
            raise ValueError("runtime protocol/episode mismatch")
        return payload

    def respond(kind, **payload):
        data = _encoded(dict(protocol=WIRE_PROTOCOL, episode_id=episode_id,
            type=kind, request_id=None if current_request is None else current_request["request_id"], **payload))
        if len(data) > max_bytes:
            raise TransportOverflow("worker response exceeded byte bound")
        _write_frame(proto_out, data)

    def terminal_close(reason, cleanup_deadline_monotonic_s=None, **payload):
        nonlocal current_request, final_native_receipt
        current_request = None
        if legacy_hooks:
            payload['adapter_cleanup'] = close_legacy_adapter(cleanup_deadline_monotonic_s)
        if native_policy == 'final_gaussian_v1':
            if final_native_receipt is None:
                from activebench.native_final import export_final_gaussians
                final_native_receipt = export_final_gaussians(agent,
                    Path(os.environ['ACTIVEBENCH_RUNTIME_STATE_ROOT']).parent / 'reconstructions' / 'native',
                    method_name=sys.argv[1], acquisition_deadline_monotonic_s=acquisition_deadline,
                    last_completed_operation=last_completed_operation,
                    interrupted_operation=interrupted_operation)
            payload.update(native_final=final_native_receipt,
                native_export_attempted=final_native_receipt['export_attempted'])
        respond('closed', reason=reason, **payload)

    class QueryCancelled(Exception):
        def __init__(self, response):
            self.response = response
            super().__init__('scene query cancelled by runtime')

    def query(request):
        nonlocal query_sequence
        if threading.get_ident() != owner_thread or current_request is None:
            raise RuntimeError("scene queries require the active method owner operation")
        if not isinstance(request, dict) or request.get("service") not in info.required_services:
            raise RuntimeError("undeclared scene-query service")
        query_sequence += 1
        query_id = "%s:q%s" % (current_request["request_id"], query_sequence)
        respond("query", query_id=query_id, request=request,
                requested_monotonic_s=time.monotonic())
        response = read()
        if response.get("op") in ("cancel", "close"):
            raise QueryCancelled(response)
        if (response.get("op") != "query_reply" or response.get("query_id") != query_id
                or response.get("request_id") != current_request["request_id"]):
            raise ValueError("scene query reply ID mismatch")
        if not response.get("ok"):
            raise RuntimeError("scene query error: %s" % response.get("error"))
        return response.get("result")

    try:
        setup = read()
        if setup.get("op") != "initialize":
            raise ValueError("worker requires initialize before any other request")
        legacy_drain = setup.get('legacy_drain_timeout_s', 0.)
        if isinstance(legacy_drain,bool) or not isinstance(legacy_drain,(int,float)) or not math.isfinite(legacy_drain) or not 0 <= legacy_drain <= 120:
            raise ValueError('invalid legacy drain timeout')
        native_policy = setup.get('native_deadline_policy', 'none')
        if native_policy not in ('none', 'completed_operation_v1', 'final_gaussian_v1'):
            raise ValueError('unsupported native deadline policy')
        from activebench.registry import build_agent
        authoritative_mode = setup.get("input_mode")
        if authoritative_mode is not None:
            if authoritative_mode not in ("minimal", "all_gt"):
                raise ValueError("authoritative episode input_mode must be minimal or all_gt")
            if "input_mode" in setup["options"] and setup["options"]["input_mode"] != authoritative_mode:
                raise ValueError("episode input_mode conflicts with factory options input_mode")
            setup["options"] = copy.deepcopy(setup["options"])
            setup["options"].setdefault("input_mode", authoritative_mode)
        factory_inputs = {}
        agent = build_agent(sys.argv[1], setup["options"], allow_streaming=True,
            factory_input_policy="realtime_factory_inputs_v1", factory_input_receipt=factory_inputs)
        sources = setup.get("factory_option_sources", {})
        for key in factory_inputs["delivered_keys"]:
            if key in sources:
                factory_inputs["sources"][key] = sources[key]
        setup["factory_inputs"] = factory_inputs
        info = agent.info()
        capability_hook = getattr(agent, "realtime_capabilities", None)
        declared = capability_hook() if callable(capability_hook) else {"execution": "legacy_blocking"}
        if isinstance(declared, dict) and declared.get("execution") == "streaming":
            capabilities = _streaming_capabilities(declared, agent)
            return _StreamingWorker(agent, info, capabilities, setup, read,
                proto_out, episode_id, max_bytes).serve()
        if not isinstance(declared, dict) or declared.get("execution") != "legacy_blocking":
            raise UnsupportedCapability("G1a worker rejects unsupported streaming execution before reset")
        legacy_contract = _legacy_observation_contract(declared, sys.argv[1])
        legacy_hooks = _legacy_runtime_hook_contract(agent, declared)
        setter = getattr(agent, "set_scene_query", None)
        if callable(setter):
            setter(query)
        agent.reset(seed=setup["seed"], task=setup.get("task"))
        agent, embodiment_receipt = _configure_worker_embodiment(agent, setup)
        respond("ready", info=info.__dict__, factory_inputs=factory_inputs,
                **({"embodiment_receipt": embodiment_receipt} if embodiment_receipt is not None else {}), capabilities=dict(
            execution="legacy_blocking", supported_ops=["act", "scene_query", "bundled_diagnostics"],
            bundled_diagnostics=True,
            native_export=native_policy in ('completed_operation_v1', 'final_gaussian_v1')
                and info.native_reconstruction is not None
                and (native_policy != 'final_gaussian_v1' or info.native_reconstruction == 'gaussians')
                and callable(getattr(agent, 'export_reconstruction', None)),
            native_deadline_policy=native_policy, sensor_stream=False, **legacy_contract, **legacy_hooks))
        if wire is not None:
            wire.mark_setup_complete()
        seen = set()
        while True:
            payload = read()
            op = payload.get("op")
            if op in ("close", "cancel"):
                terminal_close(payload.get("reason", "close"),
                               cleanup_deadline_monotonic_s=payload.get('cleanup_deadline_monotonic_s'))
                return 0
            if op != "act":
                raise UnsupportedCapability("G1a worker does not support %r" % op)
            current_request = payload["request"]
            _validate_request(current_request)
            acquisition_deadline = current_request['deadline_monotonic_s']
            if current_request["request_id"] in seen:
                raise ValueError("duplicate decision request ID")
            seen.add(current_request["request_id"])
            try:
                observation = Observation.from_dict(payload["observation"])
                consumed = dict(schema='activebench_method_input_consumption_v1',
                    request_id=current_request['request_id'], time=observation.time,
                    rgb=observation.rgb is not None, depth=observation.depth is not None,
                    pose=observation.pose is not None, intrinsics=observation.intrinsics is not None,
                    imu_rows=0 if observation.imu_samples is None else len(observation.imu_samples),
                    stream_frames=len(observation.stream_frames),
                    scope='decoded at method owner before act; not proof of algorithm use')
                if setup.get('input_receipts', False):
                    respond('input_consumed', receipt=consumed)
                started = time.monotonic()
                if legacy_drain > 0 and started >= current_request['deadline_monotonic_s']:
                    expired = current_request
                    if native_policy == 'final_gaussian_v1':
                        interrupted_operation = dict(request=copy.deepcopy(expired), started_monotonic_s=None,
                            interrupted_monotonic_s=started, reason='expired_queued_request')
                    terminal_close('expired_queued_request', interrupted_request_id=expired['request_id'],
                        original_deadline_monotonic_s=expired['deadline_monotonic_s'],
                        act_started_monotonic_s=None, act_returned_monotonic_s=None,
                        late_action_discarded=True, native_export_attempted=False, online_credit=False)
                    return 0
                if legacy_hooks:
                    agent.set_acquisition_deadline(acquisition_deadline)
                action = agent.act(observation)
                created = time.monotonic()
                if native_policy == 'final_gaussian_v1':
                    last_completed_operation = dict(request=copy.deepcopy(current_request),
                        started_monotonic_s=started, completed_monotonic_s=created)
                if legacy_drain > 0 and created >= current_request['deadline_monotonic_s']:
                    expired = current_request
                    terminal_close('postdeadline_act_drained', interrupted_request_id=expired['request_id'],
                        original_deadline_monotonic_s=expired['deadline_monotonic_s'],
                        act_started_monotonic_s=started, act_returned_monotonic_s=created,
                        late_action_discarded=True, native_export_attempted=False, online_credit=False)
                    return 0
                if not isinstance(action, AgentAction):
                    raise TypeError("agent.act must return an AgentAction")
                diagnostics = None
                if info.emits_decision_diagnostics:
                    callback = getattr(agent, "decision_diagnostics", None)
                    if not callable(callback):
                        raise UnsupportedCapability("declared diagnostics callback is absent")
                    diagnostics = callback()
                    if diagnostics is not None and not isinstance(diagnostics, dict):
                        raise ValueError("decision diagnostics must be an object or null")
                if native_policy == 'completed_operation_v1':
                    from activebench.native_deadline import publish_snapshot
                    publication = publish_snapshot(agent,
                        Path(os.environ['ACTIVEBENCH_RUNTIME_STATE_ROOT']) / 'native_snapshots',
                        revision=native_revision, request=current_request, method_name=sys.argv[1],
                        deadline_monotonic_s=current_request['deadline_monotonic_s'])
                    native_revision += 1
                    respond('native_snapshot', publication=publication)
                respond("action", action=action.to_dict(), diagnostics=diagnostics,
                    input_consumption=consumed,
                    request=current_request, planning_started_monotonic_s=started,
                    created_monotonic_s=created, completed_monotonic_s=time.monotonic())
            except QueryCancelled as exc:
                interrupted = current_request['request_id']
                if native_policy == 'final_gaussian_v1':
                    interrupted_operation = dict(request=copy.deepcopy(current_request), started_monotonic_s=started,
                        interrupted_monotonic_s=time.monotonic(), reason='scene_query_cancelled')
                terminal_close(exc.response.get('reason', 'close'),
                    interrupted_request_id=interrupted, interrupted_operation='scene_query',
                    cancelled_monotonic_s=time.monotonic())
                return 0
            except Exception as exc:
                failed_at = time.monotonic()
                if _component_deadline_censored(exc, hooks=legacy_hooks, request=current_request,
                        acquisition_deadline=acquisition_deadline, failed_at=failed_at, drain=legacy_drain):
                    expired = copy.deepcopy(current_request)
                    # The public trainer may have changed its current model before noticing the deadline. Never
                    # reuse an older completed-act timestamp as proof that this current model existed online.
                    interrupted_operation = dict(request=expired, started_monotonic_s=started,
                        interrupted_monotonic_s=failed_at, reason='component_acquisition_deadline',
                        exception_type=type(exc).__name__, exception_message=str(exc))
                    terminal_close('postdeadline_act_drained', interrupted_request_id=expired['request_id'],
                        original_deadline_monotonic_s=expired['deadline_monotonic_s'],
                        act_started_monotonic_s=started, act_returned_monotonic_s=None,
                        act_interrupted_monotonic_s=failed_at, operation_outcome='budget_censored',
                        interrupted_operation=copy.deepcopy(interrupted_operation),
                        late_action_discarded=True, native_export_attempted=False, online_credit=False)
                    return 0
                traceback.print_exc()
                respond("error", message="%s: %s" % (type(exc).__name__, exc),
                    request=current_request, fatal=True, failed_monotonic_s=failed_at)
                return 1
            finally:
                current_request = None
    except EOFError:
        return 0
    except Exception as exc:
        traceback.print_exc()
        try:
            respond("error", message="%s: %s" % (type(exc).__name__, exc), fatal=True)
        except Exception:
            pass
        return 1
    finally:
        if legacy_hooks and not adapter_close_attempted:
            try:
                close_legacy_adapter()
            except Exception:
                # Preserve the primary operation failure; the host still reaps owned processes.
                traceback.print_exc()
        if wire is not None:
            wire.close()


if __name__ == "__main__":
    sys.exit(_worker_main())
