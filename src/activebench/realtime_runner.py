"""Single-owner simulator/controller loop under an actual monotonic budget.

Legacy methods keep isolated blocking calls. Explicit streaming methods consume
independent causal packets and publish immutable states while planning runs.
"""
from dataclasses import asdict, dataclass, replace
from collections import Counter
import bisect
import json
import math
import os
from pathlib import Path
import threading
import time

import numpy as np

from activebench.api import AgentAction, ActionKind, MethodInfo, Observation, StreamFrame
from activebench.api import provision_observation, resolve_action_frame
from activebench.realtime_scan import ScanControlReply, ScanAuthority, ScanPath, CAPABILITY as SCAN_CAPABILITY, YAW_CONVENTION
from activebench.realtime_takeoff import TAKEOFF_RETURN_MIN_M, TakeoffReturnPath, TakeoffReturnProfile
from activebench.realtime_takeoff import TakeoffControlReply, TakeoffAuthority, TakeoffPath, get_profile, PITCH_EXCITATION_PROFILE_ID, CAPABILITY as TAKEOFF_CAPABILITY
from activebench.common.image import save_rgb_png
from activebench.common.io import ensure_dir, save_json
from activebench.common.transforms_export import export_transforms_json, frame_from_pose
from activebench.imu import ImuRecorder
from activebench.realtime_protocol import (PROTOCOL, SCHEMA, ANCHOR_CONTRACT, RealtimeConfig, embodiment_limits,
    SensorPacket, StateRef, PlanningAnchor, ActionEnvelope, BoundedFIFO, action_rejection,
    immutable_json, validate_request, validate_state_publication, validate_feedback)
from activebench.realtime_selection import FreshAnchorSelector


def _takeoff_pitch_rejection(profile, start_pitch, motion):
    """New pitch-profile admission only; never clamp or change legacy profiles."""
    if profile.profile_id != PITCH_EXCITATION_PROFILE_ID:
        return None
    rate = motion.pitch_rate
    if not math.isfinite(rate) or rate+1e-12 < profile.peak_pitch_rate:
        return 'takeoff_pitch_rate_incompatible'
    bounds = getattr(motion, 'pitch_range', None)
    if bounds is not None:
        low, high = profile.pitch_offset_range_rad
        if start_pitch+low < bounds[0]-1e-12 or start_pitch+high > bounds[1]+1e-12:
            return 'takeoff_pitch_range_incompatible'
    return None


def _frozen_array(value):
    array = np.ascontiguousarray(value)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _pose_on_segments(segments, initial, stamp):
    """Executed pose at ``stamp``. Segments are appended in time order and never
    overlap (a superseded segment is truncated before the next starts), so the
    first segment ending at or after ``stamp`` is found by bisection instead of
    evaluating every earlier segment: same result as the original linear scan."""
    index = bisect.bisect_left(segments, stamp, key=lambda segment: segment.end)
    if index < len(segments) and segments[index].start <= stamp:
        return segments[index].pose_at(stamp)
    return segments[index - 1].pose_at(segments[index - 1].end) if index else initial


@dataclass
class _Segment:
    start: float
    end: float
    duration: float
    path: object
    command_id: str
    completed: bool = False

    def pose_at(self, stamp):
        if self.completed and stamp >= self.end:
            return self.path.target.copy()
        return self.path.pose_at(np.clip((stamp - self.start) / self.duration, 0., 1.))


OWNER_LOOP_STALL_S = 0.5   # owner-loop iteration longer than this is journaled with its stage breakdown


def proxy_scene_binding(source, static_files, scene_path):
    """Bind a frozen collision proxy to the current static scene files by content.

    Proxies record the resolved absolute paths and SHA256 of the scene files they
    were built from. 'exact_path_v1': the same paths and digests. 'relocated_root_v1':
    the recorded .../Projects/habitat-sim/... or .../Projects/habitat-gs/... paths,
    relocated through HABITAT_SIM_ROOT / HABITAT_GS_ROOT (runtime.relocated_asset_path),
    name exactly the current files with the same digests, so a packaged proxy works on
    another machine. A proxy published with cleaned metadata records its paths in path-root
    notation (${HABITAT_SIM_ROOT}/...), expanded as in a config (configuration.expand_text);
    an absolute path is unchanged by that expansion. Anything else is refused.
    """
    from activebench.configuration import expand_text
    from activebench.runtime import relocated_asset_path
    current_scene = str(Path(scene_path).resolve())
    recorded_files, recorded_scene = source.get("scene_files"), source.get("scene_path")

    def relocate(value):
        return str(Path(relocated_asset_path(expand_text(value))).resolve())

    files_exact = recorded_files == static_files
    files_relocated = (isinstance(recorded_files, dict) and all(isinstance(k, str) for k in recorded_files)
        and len({relocate(k) for k in recorded_files}) == len(recorded_files)
        and {relocate(k): v for k, v in recorded_files.items()} == static_files)
    if not (files_exact or files_relocated):
        raise ValueError("collision proxy static asset identities differ from the current scene")
    scene_exact = recorded_scene == current_scene
    if not (scene_exact or isinstance(recorded_scene, str) and relocate(recorded_scene) == current_scene):
        raise ValueError("collision proxy belongs to a different scene")
    return "exact_path_v1" if files_exact and scene_exact else "relocated_root_v1"


class RealtimeEpisodeRunner:
    def __init__(self, spec, sim, out_dir, *, clock=time.monotonic, sleep=time.sleep, event_sink=None):
        self.spec, self.sim = spec, sim
        self.config = RealtimeConfig.from_dict(getattr(spec, "realtime", None))
        self.clock, self.sleep, self.event_sink = clock, sleep, event_sink
        self.out_dir = Path(out_dir).resolve()
        if any((self.out_dir / name).exists() for name in ("manifest.json", "stream", "runtime-events.jsonl", "runtime-failure.json", "runtime-timing.jsonl")):
            raise FileExistsError("runtime artifacts already exist; choose a fresh output directory")
        ensure_dir(self.out_dir)
        self.owner = threading.get_ident()
        self.events, self.frames, self.sensor_log, self.actions, self.queries = [], [], [], [], []
        self.decision_frames, self.decision_log = [], []
        self.queue = BoundedFIFO(self.config.max_rgb_queue, self.config.max_pending_bytes)
        self.segments, self.active, self.pending = [], None, None
        self.motion_generation = self.requests = self.missed_ticks = self.delivered_frames = 0
        self.path_length = self.elapsed = self.last_clock = 0.
        self.failure = self.termination = None
        self._source_imu_seen = {}
        self._action_capture_due = False
        self._continuation = None
        self.streaming = False
        self.periodic_endpoint_capture = False
        self.scan = None
        self.scan_attempted = False
        self.scan_replies = []
        self.takeoff = None
        self.takeoff_attempted = False
        self.takeoff_starts = 0  # started takeoffs (the first plus declared takeoff_retry_v1 strokes)
        self._takeoff_origin = None   # the first takeoff's start position (takeoff_return's target height)
        self._takeoff_returns = []    # trajectory ids returned from (one takeoff_return each)
        self.takeoff_replies = []
        self.sensor_catalog, self.delivered_anchors = {}, {}
        self._last_sensor_submitted = -1
        self.state_publications, self.feedback_log = [], []
        self.native_publications = []
        self.input_consumption = []
        self.post_acquisition_method_events = []
        self.highest_revision = self.highest_consumed = self.last_sensor_ack = -1
        self.highest_eligible_consumed = -1
        self.latest_state = None
        self.state_selector = (FreshAnchorSelector()
            if self.config.planning_state_policy == "freshest_valid_anchor_v1" else None)
        self.used_payload_paths = set()
        self.last_planned_revision = self.last_bootstrap_sequence = -1
        self.feedback_id = self.control_id = 0
        self.control_pending = self.proposal = None
        self.compute_enabled = True
        self.command_sources = {}
        self.legacy_endpoint = False
        self.endpoint_token = None
        self.endpoint_tokens = []
        self.endpoint_cycle = None
        self._last_capture_record = None
        self._legacy_deadline_recorded = False
        self._timing_sequence = 0
        self._last_control_started = None
        self._sensor_writer = None
        self._sensor_writer_setup = None
        self._sensor_writer_cleanup = None
        self._required_pending = {}
        self._required_completed = {}
        self._required_endpoint_sequence = None
        self._eval_writer = None
        self._eval_writer_setup = None
        self._eval_writer_cleanup = None
        self._cleanup_endpoints = None
        self.collider = None
        self._collision_outcomes = {}
        self._collision_proposals = {}
        self._collision_last_contact = None
        self._collision_contacts = set()   # lookahead_stop_v1: obstacles in contact on the last elapsed interval
        self._static_contact_hold = None   # lookahead_stop_v1: held position of the last static contact cut
        self._collision_setup = None
        from activebench.collision_motion import new_lookahead_stats
        self._lookahead_static, self._lookahead_stats, self._lookahead_next = {}, new_lookahead_stats(), 0.
        self._initial_pose = self.spec.resolved_start_pose(self.sim.start_pose())
        self.pose = self._initial_pose.copy()
        self.imu = ImuRecorder(spec.imu, spec.seed) if spec.imu is not None else None
        # Declared embodiment dynamics (motion.dynamics); None keeps the historical constant-rate segments.
        self.dynamics = getattr(spec, 'motion_dynamics', None)
        from activebench.motion_execution import new_stats
        self._dyn_stats, self._dyn_lease, self._dyn_motion_start = new_stats(), {}, {}
        self._validate_spec()
        from activebench.motion_dynamics import require_pitch_pose
        require_pitch_pose(self._initial_pose, self.dynamics, self.spec.motion)

    def _validate_spec(self):
        if self.spec.clock_mode != PROTOCOL:
            raise ValueError("realtime runner requires realtime_wall_v1")
        if self.spec.capture_interval is not None or self.spec.capture_cost != 0:
            raise ValueError("G1a requires capture_interval=None and capture_cost=0")
        if self.spec.imu is not None:
            if self.spec.imu.synthesis != "causal_delayed_centered_v2":
                raise ValueError("G1a IMU requires causal_delayed_centered_v2")
            if self.spec.imu.frequency != self.config.imu_hz:
                raise ValueError("realtime imu_hz must equal calibrated IMU frequency")
        if self.dynamics is not None and (self.spec.collision == "navmesh"
                                          or self.spec.collision_response == "reject_whole_action_v1"):
            raise ValueError("motion.dynamics does not support navmesh routes or reject_whole_action_v1")
        if self.spec.reconstruction_interval is not None and not np.isclose(
                self.spec.reconstruction_interval, 1. / self.config.rgb_hz, atol=1e-12, rtol=0):
            raise ValueError("reconstruction_interval must match realtime rgb_hz")

    def _assert_owner(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError("simulator access outside owner thread")

    def _prepare_collision(self):
        if self.spec.collision != "swept3d_v1":
            return
        from activebench.collision import FrozenVoxelCollider
        from activebench.configuration import input_file_hashes
        config = self.spec.collision_config
        declared = self.spec.motion.body_radius
        if declared is not None and declared != config["body_radius_m"]:
            raise ValueError("motion body_radius_m differs from the collision body radius")
        collider = FrozenVoxelCollider.load(config["proxy_path"], config["proxy_sha256"],
            body_radius=config["body_radius_m"], margin=config["contact_margin_m"])
        source, recipe = collider.metadata["source"], collider.metadata["proxyrecipe"]
        if (recipe.get("qualified_for_runtime") is not True or recipe.get("unknown_blocked") is not True
                or source.get("clean_static_gt") is not True or source.get("dynamic_actors_removed") is not True):
            raise ValueError("collision proxy is not qualified clean static geometry with blocked unknowns")
        if (recipe.get("body_radius_m") != config["body_radius_m"] or
                recipe.get("contact_margin_m") != config["contact_margin_m"]):
            raise ValueError("collision proxy clearance recipe differs from the requested body")
        if (str(self.spec.scene.habitat.scene_path).endswith('.gs.ply') and
                (recipe.get('geometry_model') != 'gs_ellipsoid_union_v1' or
                 recipe.get('visibility_cell_contract') != 'closed_supercover_v1')):
            raise ValueError("GS collision requires an explicitly qualified geometric surrogate")
        static_files = input_file_hashes({"habitat": asdict(self.spec.scene.habitat)})
        scene_binding = proxy_scene_binding(source, static_files, self.spec.scene.habitat.scene_path)
        if not callable(getattr(self.sim, "collision_obstacles", None)):
            raise ValueError("simulator has no qualified dynamic collision geometry")
        obstacles = self.sim.collision_obstacles(0., 0.)
        gate = collider.sweep(self.pose.position, self.pose.position, dynamic_obstacles=obstacles)
        if gate["blocked"]:
            self._emit('initial_collision_gate_failed', collision=gate, time_s=0., evaluator_only=True)
            raise ValueError("initial sphere is not clear in the collision proxy: " + gate["kind"])
        self.collider = collider
        geometry_scope = ('GS ellipsoid union and renderer-bounded visibility surrogate; not mesh GT'
            if recipe.get('report_group') == 'gs_surrogate' else
            'approximate frozen clean mesh-depth voxels')
        response = None
        if self.dynamics is not None and self.spec.collision_response == "lookahead_stop_v1":
            response = ("every 0.05 s: stop (after the control delay %g s, the minimum jerk-limited stop along the executed "
                        "path at A %g m/s^2, J %g m/s^3 and each piece's bounds, to rest, the command ended) when the "
                        "contingency track (the executed path for %g s, then that stop, then held) makes contact: static "
                        "geometry along the executed path up to the contingency rest point (at most %g s ahead), actors "
                        "until %g s ahead; a dynamic contact only when braking now (tau, then the stop) avoids or postpones "
                        "it; retain elapsed execution safety on the executed path (static geometry touched at an "
                        "interval start cuts only motion closer to it; a cut holds the vehicle at the latest executed "
                        "pose clear of the static proxy); the method is never told of the stop"
                        % (self.dynamics.tau, self.dynamics.A, self.dynamics.J, self.spec.collision_reaction_s,
                           self.spec.collision_lookahead_s, self.spec.collision_lookahead_s))
        elif self.dynamics is not None:
            response = ("longest collision-free prefix of the executed path, held there (an impact: instantaneous cut "
                        "excluded from the dynamics audit); later segments cancelled")
        self._collision_setup = dict(config=config, proxy=collider.metadata, initial_sphere_clear=True,
            scene_binding=scene_binding,
            geometry_scope=geometry_scope + '; conservative moving body bounds',
            body_center='executed camera origin',
            dynamic_geometry_at_start=obstacles,
            dynamic_geometry_model='rigid scaled local-AABB interval bounds; declared human body envelopes, not skinned meshes',
            unknown_policy="blocked", response=("reject complete nominal proposal; retain elapsed execution safety"
                if self.spec.collision_response == "reject_whole_action_v1" else
                ("every 0.05 s: stop (brake along the committed trajectory at %g m/s^2 to rest, end the command; held "
                 "where it is when the stop comes at the first control instant of a start from rest) when the "
                 "contingency track (the committed trajectory for %g s, then braked to rest, then held) makes contact: static "
                 "geometry within the stopping distance v*%g + v^2/(2*%g) (at most %g s ahead), actors until %g s ahead; a "
                 "dynamic contact only when braking now avoids or postpones it; retain elapsed execution safety "
                 "(static geometry touched at an interval start cuts only motion closer to it; a cut holds the vehicle "
                 "at the latest executed pose clear of the static proxy)"
                 % (self.spec.collision_brake_decel_m_s2, self.spec.collision_reaction_s, self.spec.collision_reaction_s,
                    self.spec.collision_brake_decel_m_s2, self.spec.collision_lookahead_s, self.spec.collision_lookahead_s))
                if self.spec.collision_response == "lookahead_stop_v1" else
                "longest collision-free prefix of original translation; original rotation clock"),
            method_access="none; geometry and contact world coordinates remain evaluator-only")
        if response is not None:
            self._collision_setup['response'] = response
            self._collision_setup['executed_path'] = dict(motion_dynamics=self.dynamics.model,
                elapsed_sweep='per control tick, cut at executed piece junctions; chord sagitta <= beta A dt^2 / 8',
                lookahead_samples='window ends, piece junctions, 50 ms lattice, 12.5 ms lattice on curved pieces')

    def _now(self):
        stamp = float(self.clock())
        if not np.isfinite(stamp) or stamp < self.last_clock:
            raise RuntimeError("nonfinite or nonmonotonic runtime clock")
        self.last_clock = stamp
        return stamp

    def _emit(self, kind, **payload):
        row = {"type": kind, **payload}
        # Detach mutable method/geometry data before storing or notifying.
        row = json.loads(json.dumps(row, allow_nan=False))
        self.events.append(row)
        # Preserve partial evidence if the owning stage is killed externally.
        with (self.out_dir / "runtime-events.jsonl").open("a") as trace:
            trace.write(json.dumps(row, allow_nan=False) + "\n")
            trace.flush()
        if self.event_sink is not None:
            self.event_sink(immutable_json(row))
        if self.streaming and kind in {"command_started", "waypoint_reached", "command_completed", "command_expired"}:
            source = self.command_sources.get(payload.get("command_id"))
            if source is not None:
                self._feedback(kind, source, command_id=payload["command_id"], reason=payload.get("reason"))
        if self.streaming and kind in {"command_completed", "command_expired"}:
            self._resume_compute()

    def _timing(self, kind, **payload):
        """Owner-only observed timing, with no callback, fsync or clock advance.

        Append/close flushes partial evidence. Its real cost remains inside the
        shared wall budget; target cadence is never reported as achieved cadence.
        """
        self._assert_owner()
        row = dict(schema="activebench_owner_timing_v1", type=kind,
            sequence=self._timing_sequence, owner_pid=os.getpid(), owner_thread=self.owner,
            epoch_monotonic_s=self.epoch, deadline_monotonic_s=self.deadline, **payload)
        with (self.out_dir / "runtime-timing.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self._timing_sequence += 1

    def _feedback(self, event, request, *, command_id=None, reason=None):
        feedback = {"feedback_id": self.feedback_id, "event": event,
            "request_id": request["request_id"] if request else None, "command_id": command_id,
            "source_ref": {k: request[k] for k in ("anchor_id", "reference_time_s", "state_ref")} if request else None,
            "episode_time_s": self.elapsed, "reason": reason}
        validate_feedback(feedback)
        self.transport.submit_feedback(feedback)
        self.feedback_id += 1
        self.feedback_log.append(feedback)
        self._emit("feedback_submitted", feedback=feedback)

    def _method_reason(self, command):
        """The method-facing reason of a truncated command: under declared dynamics a look-ahead stop is never
        reported (the platform statistics keep it); contacts stay partial_collision."""
        if not command.get('truncated'):
            return None
        reason = command.get('stop_reason') or 'partial_collision'
        if self.dynamics is not None and reason == 'lookahead_stop':
            return None
        return reason

    def _control(self, enabled):
        ident = "compute-%d" % self.control_id
        self.control_id += 1
        self.transport.set_compute_enabled(enabled, ident)
        self.control_pending = {"control_id": ident, "compute_enabled": enabled}
        self._emit("compute_control_submitted", **self.control_pending, time_s=self.elapsed)

    def _resume_compute(self):
        if self.streaming and self.config.scheduling == "serial_wait" and (
                not self.compute_enabled or self.control_pending and not self.control_pending["compute_enabled"]):
            self._control(True)

    def _legacy_fail(self, cause, *, loss_monotonic_s=None, **details):
        if not self.legacy_endpoint or (self.termination is not None and not (
                self.termination == "max_sim_time" and loss_monotonic_s is not None and loss_monotonic_s < self.deadline)):
            return
        now = self._now()
        loss = now if loss_monotonic_s is None else loss_monotonic_s
        timing = {"loss_monotonic_s": float(loss), "detected_monotonic_s": float(now), "late_detection": bool(now > loss)}
        if loss >= self.deadline:
            self.termination = "max_sim_time"
            if not self._legacy_deadline_recorded:
                self._legacy_deadline_recorded = True
                self._emit("legacy_cycle_censored", reason="episode_deadline", deadline_loss=True,
                           cycle=self.endpoint_cycle, **timing, **details)
            return
        self.failure = {"type": "LegacyCycleError", "message": "legacy_cycle_not_completed: " + cause,
                        "cause": cause}
        self.termination = "legacy_cycle_not_completed"
        self._emit("legacy_cycle_not_completed", cause=cause, cycle=self.endpoint_cycle, **timing, **details)

    def _collision_refusal(self, command_id, reason="execution_obstructed"):
        """Complete a refused blocking proposal with a fresh stationary endpoint."""
        if not self.legacy_endpoint:
            return
        self._collision_outcomes[command_id] = dict(status='rejected', target_reached=False,
            reason=reason, command_id=command_id,
            feedback_scope='local execution receipt; no collider geometry or world pose')
        self._continuation = dict(command_id=command_id, remaining=[], capture_each=False,
            valid_until_monotonic_s=self.deadline, nominal_end_monotonic_s=self._now(),
            end_monotonic_s=self._now(), rejected=True)
        self._action_capture_due = True

    def _offer_endpoint(self, record, *, command=None, completion=None):
        if not self.legacy_endpoint or self.termination is not None:
            return
        if self.endpoint_token is not None:
            raise RuntimeError("legacy endpoint token already available")
        packet = record["packet"]
        now = self._now()
        if now >= self.deadline or packet.availability_monotonic_s >= self.deadline:
            if now >= self.deadline and command is not None and completion is not None:
                self._emit("endpoint_token_suppressed_deadline", command_id=command, sensor_sequence=packet.sequence,
                           completion_monotonic_s=completion, checked_monotonic_s=now, deadline_loss=True)
            self.termination = "max_sim_time"
            return
        token = {"schema": "activebench_legacy_endpoint_v1", "token_id": "endpoint-%d" % len(self.endpoint_tokens),
                 "kind": "completed_endpoint" if command else "bootstrap", "command_id": command,
                 "sensor_sequence": packet.sequence, "measurement_time_s": packet.measurement_time_s,
                 "availability_monotonic_s": packet.availability_monotonic_s, "completion_monotonic_s": completion}
        if command in self._collision_outcomes and not (self.dynamics is not None and
                self._collision_outcomes[command].get('reason') == 'lookahead_stop'):
            token["execution_outcome"] = self._collision_outcomes[command]
        # Keep the token separate from its mutable host admission ledger.
        self.endpoint_token = immutable_json(token)
        self.endpoint_tokens.append({"token": token, "request_id": None, "status": "available"})
        self.endpoint_cycle = None
        self._emit("token_available", token=token)

    def _pose_at(self, stamp):
        if stamp > self.elapsed + 1e-12:
            raise RuntimeError("IMU requested an unexecuted future pose")
        return _pose_on_segments(self.segments, self._initial_pose, stamp).copy()

    def _advance(self, now):
        self._assert_owner()
        started = self._now()
        previous_elapsed = self.elapsed
        end = min(self.spec.max_sim_time, max(0., now - self.epoch))
        if end < self.elapsed:
            raise RuntimeError("controller time moved backwards")
        collision_completed = started
        if self.collider is not None:
            from activebench.collision_motion import advance_collision
            advance_collision(self, end)
            collision_completed = self._now()
        moved = False
        # Only segments ending after the last advance can overlap (elapsed, end]; in
        # time order they start at the bisection index and stop past ``end``.
        first = bisect.bisect_right(self.segments, self.elapsed, key=lambda segment: segment.end)
        for segment in self.segments[first:]:
            if segment.start >= end:
                break
            left, right = max(self.elapsed, segment.start), min(end, segment.end)
            if right <= left:
                continue
            if hasattr(segment.path, "distance_between"):
                u0,u1=(left-segment.start)/segment.duration,(right-segment.start)/segment.duration
                moved = moved or segment.path.moves_between(u0,u1)
                self.path_length += segment.path.distance_between(u0,u1)
            else:
                rotation = getattr(segment.path, "is_scan", False) or not np.allclose(segment.path.start.rotation_matrix(), segment.path.target.rotation_matrix(), atol=1e-12, rtol=0)
                moved = moved or segment.path.length > 0 or rotation
                self.path_length += segment.path.length * (right - left) / segment.duration
        # Absolute monotonic stamps and relative durations can differ by an
        # ulp. A genuinely reached waypoint owns its exact target; no residual
        # segment may invent later motion after the controller has stopped.
        # (Declared dynamics: executed paths end exactly on their targets at rest; a clipped segment keeps its
        # executed pose, so no segment is marked completed.)
        if self.dynamics is None and self.active is not None and now >= self.active["end_monotonic_s"] and (
                self.active["valid_until_monotonic_s"] > self.active["nominal_end_monotonic_s"]):
            for segment in self.segments:
                if segment.command_id == self.active["command_id"] and self.epoch + segment.end <= now:
                    segment.end = min(segment.end, end)
                    segment.completed = True
        self.elapsed = end
        self.pose = self._pose_at(end)
        from activebench.motion_dynamics import require_pitch_pose
        require_pitch_pose(self.pose, self.dynamics, self.spec.motion)
        if moved:
            self.motion_generation += 1
        actor_started = self._now()
        advance_scene = getattr(self.sim, "advance_scene", None)
        actor_update = advance_scene(end) if callable(advance_scene) else None
        actor_completed = self._now()
        if self.imu is not None:
            first_row = len(self.imu.rows)
            first_source = len(self.imu.times)
            generated_started = self._now()
            self.imu.sample_until(end, self._pose_at)
            generated = self._now()
            rows = self.imu.rows[first_row:]
            if rows:
                lag = [generated-self.epoch-float(row[0]) for row in rows]
                availability = [self.epoch+float(row[0])+1./self.config.imu_hz for row in rows]
                self._timing("imu_generation_batch", generated_started_monotonic_s=generated_started,
                    generated_completed_monotonic_s=generated, actual_availability_monotonic_s=generated,
                    first_row=first_row, generated_row_count=len(rows),
                    source_pose_sample_count=len(self.imu.times)-first_source,
                    measurement_start_time_s=float(rows[0][0]), measurement_end_time_s=float(rows[-1][0]),
                    nominal_availability_start_monotonic_s=availability[0], nominal_availability_end_monotonic_s=availability[-1],
                    catchup_count=sum(generated-stamp>1./self.config.imu_hz+1e-9 for stamp in availability),
                    catchup_threshold_s=1./self.config.imu_hz, max_generation_lag_s=max(lag),
                    executed_source_watermark_s=self.imu.times[-1],
                    future_pose_used=False, delivery_scope="runtime_generated_not_method_consumed")
        completed = self._now()
        if end > previous_elapsed or self._last_control_started is None:
            gap = None if self._last_control_started is None else started-self._last_control_started
            nominal = math.floor(max(0.,started-self.epoch)*self.config.control_hz)/self.config.control_hz
            self._timing("control_actor_update", started_monotonic_s=started, completed_monotonic_s=completed,
                scene_time_s=end, previous_scene_time_s=previous_elapsed, target_control_hz=self.config.control_hz,
                actual_start_gap_s=gap, gap_over_target_period_s=None if gap is None else max(0.,gap-1./self.config.control_hz),
                nominal_opportunity_time_s=nominal, opportunity_lateness_s=started-self.epoch-nominal,
                actor_started_monotonic_s=actor_started, actor_completed_monotonic_s=actor_completed,
                actor_update_supported=callable(advance_scene), actor_update=actor_update,
                collision_check_wall_s=collision_completed-started if self.collider is not None else None,
                active_command_id=None if self.active is None else self.active["command_id"],
                motion_generation=self.motion_generation, camera_pose_evaluator_only=self.pose.as_list(),
                evaluator_only=True)
            self._last_control_started = started
        if self.active is not None and now >= self.active["end_monotonic_s"]:
            active, self.active = self.active, None
            expiry = active["valid_until_monotonic_s"] <= active["nominal_end_monotonic_s"]
            if active.get("scan_id") is not None:
                self.scan.status = "expired" if expiry else "completed"
                self._scan_terminal("episode_deadline" if expiry and active["valid_until_monotonic_s"] >= self.deadline else "lease_expired" if expiry else "goal_completed", active["end_monotonic_s"])
            if active.get("trajectory_id") is not None:
                self.takeoff.status = "expired" if expiry else "truncated" if active.get("truncated") else "completed"
                self._takeoff_terminal("episode_deadline" if expiry and active["valid_until_monotonic_s"] >= self.deadline else "lease_expired" if expiry else (active.get("stop_reason") or "partial_collision") if active.get("truncated") else "goal_completed", active["end_monotonic_s"])
            self._emit("command_expired" if expiry else "waypoint_truncated" if active.get("truncated") else "waypoint_reached",
                       command_id=active["command_id"], source_time_s=end,
                       boundary_time_s=active["end_monotonic_s"] - self.epoch,
                       reason=("episode_deadline" if active["valid_until_monotonic_s"] >= self.deadline else "action_ttl") if expiry else (active.get("stop_reason") or "partial_collision") if active.get("truncated") else None,
                       **(self._execution_target_receipt(active) if expiry else {}))
            if (active.get("scan_id") is not None or active.get("trajectory_id") is not None) and not expiry:
                active["terminal_sent"] = True
                extra = ({"platform_stop_reason": active.get("stop_reason")} if self.dynamics is not None
                         and active.get("truncated") and self._method_reason(active) is None else {})
                self._emit("command_completed", command_id=active["command_id"], source_time_s=active["end_monotonic_s"]-self.epoch,
                    boundary_monotonic_s=active["end_monotonic_s"], completed_monotonic_s=now,
                    receipt_scope="physical_stop" if active.get("truncated") else "physical_goal", endpoint_sensor_sequence=None,
                    reason=self._method_reason(active),
                    target_reached=not active.get("truncated", False),
                    **self._execution_target_receipt(active), **extra)
            self._action_capture_due = not expiry
            self._continuation = None if expiry else active
            if expiry:
                self._legacy_fail("action_expired_before_endpoint", command_id=active["command_id"],
                                  loss_monotonic_s=active["valid_until_monotonic_s"])

    def _start_stage(self, command, now):
        """Commit only through the next required shutter point."""
        if self.dynamics is not None:
            # tau, then the stage's executed motion from the handover state (motion_execution.begin_stage)
            from activebench.motion_execution import begin_stage
            begin_stage(self, command)
            if getattr(self.spec, 'collision_response', None) == 'lookahead_stop_v1':
                self._lookahead_next = 0.
            return
        start = self.elapsed
        expiry = command["valid_until_monotonic_s"] - self.epoch
        remaining = list(command["remaining"])
        stage = remaining[:1] if command["capture_each"] else remaining
        command["remaining"] = remaining[len(stage):]
        nominal_end = start
        if not stage:
            nominal_end = start + command["stationary_duration"]
        for path, duration in stage:
            nominal_end = start + duration
            end = min(nominal_end, expiry)
            if end > start:
                self.segments.append(_Segment(start, end, duration, path, command["command_id"]))
            start = nominal_end
            if start >= expiry:
                command["remaining"] = []
                break
        command["nominal_end_monotonic_s"] = self.epoch + nominal_end
        command["end_monotonic_s"] = self.epoch + min(nominal_end, expiry)
        self.active = command
        if getattr(self.spec, 'collision_response', None) == 'lookahead_stop_v1':
            self._lookahead_next = 0.   # check the new stage at its first control instant

    def _periodic_endpoint_pending(self):
        return bool(getattr(self,'periodic_endpoint_capture',False)
            and self._action_capture_due and self._continuation is not None)

    def _endpoint_capture_rejection(self):
        return 'awaiting_periodic_endpoint_capture' if self._periodic_endpoint_pending() else None

    def _eligible_periodic_endpoint_capture(self):
        command,record=self._continuation,self._last_capture_record
        if command is None or record is None:
            return False
        packet=record['packet']
        return bool(command.get('waypoint_capture_sequence')==packet.sequence
            and self.epoch+packet.measurement_time_s>=command.get('end_monotonic_s',command['nominal_end_monotonic_s'])
            and packet.availability_monotonic_s<self.deadline)

    def _execution_target_receipt(self, command):
        """Evaluator-only comparison with the actually executed endpoint, never a wire saturation reason."""
        targets = command.get('pitch_execution_targets')
        if targets is None:
            return {}
        boundary = command.get('end_monotonic_s', command['nominal_end_monotonic_s']) - self.epoch
        actual = self._pose_at(min(self.elapsed, boundary))
        def reached(values):
            yaw_delta = math.atan2(math.sin(actual.yaw - values[3]), math.cos(actual.yaw - values[3]))
            return bool(np.linalg.norm(np.asarray(actual.position) - np.asarray(values[:3])) <= 1e-6
                        and abs(yaw_delta) <= 1e-6 and abs(actual.pitch - values[4]) <= 1e-6)
        return dict(target_scope='effective_execution_target',
                    requested_target_reached=reached(targets['requested']),
                    effective_target_reached=reached(targets['effective']),
                    actual_endpoint_evaluator_only=actual.as_list())

    def _resume_after_capture(self):
        if getattr(self,'periodic_endpoint_capture',False) and not self._eligible_periodic_endpoint_capture():
            return
        command, self._continuation = self._continuation, None
        if command is None:
            return
        physical_end=(command.get('end_monotonic_s',command['nominal_end_monotonic_s'])
            if getattr(self,'periodic_endpoint_capture',False) else command['nominal_end_monotonic_s'])
        now = self._now()
        self._advance(now)
        if command.get("scan_id") is not None and command.get("terminal_sent") is True:
            # Physical completion is terminal even if rendering outlives the lease.
            # This receipt describes capture availability, never new movement authority.
            record = self._last_capture_record
            if (record is not None and command.get("endpoint_capture_sequence") == record["packet"].sequence
                    and record["packet"].availability_monotonic_s < self.deadline
                    and self.epoch + record["packet"].measurement_time_s >= physical_end):
                self._emit("scan_terminal_capture_available", command_id=command["command_id"],scan_id=command["scan_id"],
                    sensor_sequence=record["packet"].sequence,measurement_time_s=record["packet"].measurement_time_s,
                    availability_monotonic_s=record["packet"].availability_monotonic_s,
                    physical_goal_monotonic_s=physical_end)
            else:
                self._emit("scan_terminal_capture_unavailable", command_id=command["command_id"],scan_id=command["scan_id"],
                    observed_monotonic_s=now,physical_goal_monotonic_s=physical_end,
                    reason="episode_deadline" if now >= self.deadline else "no_matching_eligible_capture")
            return
        if command.get("trajectory_id") is not None and command.get("terminal_sent") is True:
            # Physical completion is terminal even if rendering outlives the lease.
            # This receipt describes capture availability, never new movement authority.
            record = self._last_capture_record
            if (record is not None and command.get("endpoint_capture_sequence") == record["packet"].sequence
                    and record["packet"].availability_monotonic_s < self.deadline
                    and self.epoch + record["packet"].measurement_time_s >= physical_end):
                self._emit("takeoff_terminal_capture_available", command_id=command["command_id"],trajectory_id=command["trajectory_id"],
                    sensor_sequence=record["packet"].sequence,measurement_time_s=record["packet"].measurement_time_s,
                    availability_monotonic_s=record["packet"].availability_monotonic_s,
                    physical_goal_monotonic_s=physical_end)
            else:
                self._emit("takeoff_terminal_capture_unavailable", command_id=command["command_id"],trajectory_id=command["trajectory_id"],
                    observed_monotonic_s=now,physical_goal_monotonic_s=physical_end,
                    reason="episode_deadline" if now >= self.deadline else "no_matching_eligible_capture")
            return
        if now >= command["valid_until_monotonic_s"]:
            self._emit("command_expired", command_id=command["command_id"], source_time_s=self.elapsed,
                       reason="episode_deadline" if command["valid_until_monotonic_s"] >= self.deadline else "expiry_during_waypoint_capture",
                       **self._execution_target_receipt(command))
            self._legacy_fail("action_expired_before_endpoint", command_id=command["command_id"], phase="waypoint_capture",
                              loss_monotonic_s=command["valid_until_monotonic_s"])
        elif command["remaining"]:
            self._start_stage(command, now)
            self._emit("command_resumed", command_id=command["command_id"], execution_time_s=self.elapsed,
                       valid_until_monotonic_s=command["valid_until_monotonic_s"])
        else:
            record = self._last_capture_record
            if self.legacy_endpoint and (record is None or command.get("endpoint_capture_sequence") != record["packet"].sequence):
                self._legacy_fail("endpoint_capture_not_published", command_id=command["command_id"])
                return
            extra = ({"platform_stop_reason": command.get("stop_reason")} if self.dynamics is not None
                     and command.get("truncated") and self._method_reason(command) is None else {})
            self._emit("command_completed", command_id=command["command_id"], source_time_s=self.elapsed,
                       completed_monotonic_s=now,
                       reason="collision_proposal_refused" if command.get("rejected") else self._method_reason(command),
                       target_reached=not (command.get("truncated", False) or command.get("rejected", False)),
                       endpoint_sensor_sequence=command.get("endpoint_capture_sequence"),
                       **self._execution_target_receipt(command), **extra)
            self._offer_endpoint(record, command=command["command_id"], completion=now)

    def _capture(self, nominal_tick, now, *, capture_reason="periodic_rgb"):
        self._assert_owner()
        if self._eval_writer is not None:
            self._drain_eval_writer()
        if self.config.capture_persistence_policy != 'causal_required_async_sensor_v1':
            self._last_capture_record = None
        now = self._now()
        if now >= self.deadline:
            self._emit("sensor_suppressed_deadline", nominal_tick_s=nominal_tick, capture_reason=capture_reason)
            return False
        self._advance(now)
        if self._action_capture_due and capture_reason == "periodic_rgb":
            capture_reason = "periodic_rgb_and_action_arrival"
        source = self.elapsed
        pose, generation = self.pose.copy(), self.motion_generation
        scan_lineage = ({"scan_id": self.scan.scan_id, "command_id": self.scan.command_id,
            "start_monotonic_s": self.scan.start_monotonic_s} if self.scan is not None and self.scan.status == "active" else None)
        takeoff_lineage = ({"trajectory_id":self.takeoff.trajectory_id,"profile":self.takeoff.profile,
            "command_id":self.takeoff.command_id,"start_monotonic_s":self.takeoff.start_monotonic_s}
            if self.takeoff is not None and self.takeoff.status == "active" else None)
        started = self._now()
        result = self.sim.observe(pose, source, include_mask=True)
        rendered = self._now()
        if self.config.capture_persistence_policy == 'causal_required_async_sensor_v1':
            return self._capture_required_async(result, pose, generation, source, nominal_tick,
                started, rendered, capture_reason, scan_lineage, takeoff_lineage)
        index = len(self.frames)
        rgb_rel, depth_rel = "stream/frame_%05d.png" % index, "stream/depth_%05d.npy" % index
        mask_rel = "stream/mask_%05d.png" % index
        ensure_dir(self.out_dir / "stream")
        async_eval = self.config.capture_persistence_policy == "causal_required_async_eval_v1"
        bundle_masks = self.config.evaluator_mask_storage_policy == "bundle_npz_v1"
        if async_eval and self._eval_writer is None:
            raise RuntimeError("asynchronous evaluator writer is not prepared")
        provide_depth = self._input_contract()["depth"] != "withheld"
        asset_spans, evaluator_assets = [], {}
        asset_started = self._now() if async_eval else None
        save_rgb_png(self.out_dir / rgb_rel, result["rgb"])
        if async_eval:
            asset_spans.append(dict(asset="rgb", began_monotonic_s=asset_started, ended_monotonic_s=self._now()))
        if not async_eval or provide_depth:
            asset_started = self._now() if async_eval else None
            np.save(self.out_dir / depth_rel, result["depth"])
            if async_eval:
                asset_spans.append(dict(asset="required_depth", began_monotonic_s=asset_started, ended_monotonic_s=self._now()))
        else:
            evaluator_assets[depth_rel] = dict(kind="npy", array=result["depth"])
        if bundle_masks and "distractor_mask" not in result:
            raise ValueError("bundle requires original distractor mask")
        supplied_mask = result["distractor_mask"] if bundle_masks else result.get("distractor_mask", np.zeros(result["depth"].shape, bool))
        mask = np.asarray(supplied_mask) if bundle_masks else np.asarray(supplied_mask, bool)
        masks = {"distractor": mask} if bundle_masks else None
        if bundle_masks:
            if mask.dtype != np.dtype(bool) or mask.ndim != 2 or mask.shape != result["depth"].shape:
                raise ValueError("bundle distractor mask must be original Boolean image")
        elif async_eval:
            evaluator_assets[mask_rel] = dict(kind="mask_png", array=mask)
        else:
            save_rgb_png(self.out_dir / mask_rel, np.repeat((mask.astype(np.uint8) * 255)[..., None], 3, axis=-1))
        frame = frame_from_pose(pose, rgb_rel, depth_path=depth_rel)
        frame.update(time=source)
        if not bundle_masks:
            frame["mask_path"] = mask_rel
        for name in ("human", "object"):
            if name + "_mask" in result:
                path = "stream/%s_mask_%05d.png" % (name, index)
                pixels = np.asarray(result[name + "_mask"]) if bundle_masks else np.asarray(result[name + "_mask"], bool)
                if bundle_masks:
                    if pixels.dtype != np.dtype(bool) or pixels.shape != mask.shape:
                        raise ValueError("bundle optional mask must be original Boolean image")
                    masks[name] = pixels
                elif async_eval:
                    evaluator_assets[path] = dict(kind="mask_png", array=pixels)
                else:
                    save_rgb_png(self.out_dir / path, np.repeat((pixels.astype(np.uint8) * 255)[..., None], 3, axis=-1))
                if not bundle_masks:
                    frame[name + "_mask_path"] = path
        if bundle_masks:
            from .common.mask_bundle import MASK_BUNDLE_SCHEMA
            bundle_rel = "stream/masks_%05d.npz" % index
            frame["sensor_sequence"] = index
            frame["mask_storage"] = dict(policy="bundle_npz_v1", path=bundle_rel,
                schema=MASK_BUNDLE_SCHEMA, sequence=index, exposure_s=source,
                shape=list(mask.shape), modalities=list(masks))
        self.frames.append(frame)
        imu_rows, calibration = None, None
        imu_started = self._now() if async_eval else None
        if self.imu is not None:
            imu_rows = self.imu.packet(source, pose)
            calibration = self.imu.calibration()
            for row in imu_rows:
                stamp = float(row[0])
                if stamp in self._source_imu_seen and not np.array_equal(row, self._source_imu_seen[stamp]):
                    raise RuntimeError("mutable IMU overlap")
                self._source_imu_seen[stamp] = row.copy()
            ensure_dir(self.out_dir / "sensors/packets")
            imu_rel = "sensors/packets/imu_%05d.npy" % index
            np.save(self.out_dir / imu_rel, imu_rows)
        else:
            imu_rel = ""
        if async_eval:
            asset_spans.append(dict(asset="imu_packet", began_monotonic_s=imu_started, ended_monotonic_s=self._now()))
            asset_started = self._now()
            failure_scope = "evaluator_buffer_admission"
            try:
                if bundle_masks:
                    failure_scope = "evaluator_mask_pack"
                    evaluator_assets[bundle_rel] = dict(kind="mask_bundle_npz", array=np.stack(list(masks.values())), modalities=list(masks))
                    asset_spans.append(dict(asset="evaluator_mask_pack", began_monotonic_s=asset_started, ended_monotonic_s=self._now()))
                    asset_started = self._now()
                    failure_scope = "evaluator_buffer_admission"
                self._eval_writer.submit(index, source, evaluator_assets)
            except Exception as exc:
                failed_at = self._now()
                self.sensor_log.append(dict(index=index, time=source, pose=pose.as_list(),
                    distractor_pixel_fraction=float(mask.mean()), nominal_tick_s=nominal_tick,
                    availability_monotonic_s=failed_at, publication_time_s=None,
                    render_wall_s=rendered-started, persistence_wall_s=failed_at-rendered,
                    capture_reason=capture_reason, publication_lateness_s=None, eligible_online=False,
                    admission_failure=str(exc), failure_scope=failure_scope))
                self._timing("rgb_capture", sensor_sequence=index, source_time_s=source,
                    source_monotonic_s=self.epoch+source, nominal_tick_s=nominal_tick,
                    render_started_monotonic_s=started, render_completed_monotonic_s=rendered,
                    persistence_completed_monotonic_s=failed_at, availability_monotonic_s=failed_at,
                    actor_source_time_s=source, eligible_online=False, capture_reason=capture_reason,
                    admission_failure=str(exc))
                self._emit("sensor_evaluator_admission_failed", sensor_sequence=index,
                    source_time_s=source, eligible_online=False, error=str(exc))
                raise
            asset_spans.append(dict(asset="evaluator_buffer_admission", began_monotonic_s=asset_started, ended_monotonic_s=self._now()))
        persisted = self._now()
        serialized_started = self._now() if async_eval else None
        observation = Observation(rgb=_frozen_array(result["rgb"]),
            depth=_frozen_array(result["depth"]) if provide_depth else None,
            pose=pose, time=source, intrinsics=self.sim.intrinsics, task=self.spec.task, step=index,
            rgb_path=str(self.out_dir / rgb_rel), depth_path=str(self.out_dir / depth_rel) if provide_depth else None,
            imu_samples=imu_rows if self.info.needs_imu else None,
            imu_calibration=calibration if self.info.needs_imu else None)
        availability = self._now()
        packet = SensorPacket(index, source, availability, "calibrated-imu-v1" if calibration else "camera-v1",
            observation.rgb_path, str(self.out_dir / imu_rel) if imu_rel else "", "sensor-%d" % index, generation)
        eligible = availability < self.deadline
        record = None
        if eligible:
            wire_json = json.dumps(observation.to_dict(), allow_nan=False)
            byte_count = len(wire_json.encode()) + len(json.dumps(packet.to_dict()).encode()) + 40
            record = {"wire_json": wire_json, "packet": packet, "pose": pose, "generation": generation}
            if self.capabilities.get(SCAN_CAPABILITY) is True:
                record["scan_lineage"] = scan_lineage
            if self.capabilities.get(TAKEOFF_CAPABILITY) is True:
                record["takeoff_lineage"] = takeoff_lineage
            try:
                self.queue.append(record, int(byte_count))
            except Exception as exc:
                self._timing("rgb_capture", sensor_sequence=index, source_time_s=source,
                    source_monotonic_s=self.epoch+source, nominal_tick_s=nominal_tick,
                    render_started_monotonic_s=started, render_completed_monotonic_s=rendered,
                    persistence_completed_monotonic_s=persisted, availability_monotonic_s=availability,
                    actor_source_time_s=source, eligible_online=False, capture_reason=capture_reason,
                    admission_failure=str(exc))
                self.sensor_log.append({"index": index, "time": source, "pose": pose.as_list(),
                    "distractor_pixel_fraction": float(mask.mean()), "nominal_tick_s": nominal_tick,
                    "availability_monotonic_s": availability, "publication_time_s": None,
                    "render_wall_s": rendered - started, "persistence_wall_s": availability - rendered,
                    "capture_reason": capture_reason, "publication_lateness_s": None,
                    "eligible_online": False, "admission_failure": str(exc)})
                self._emit("sensor_queue_admission_failed", **packet.to_dict(), queue_items=len(self.queue), queue_bytes=self.queue.bytes)
                raise
            availability = self._now()
            packet = replace(packet, availability_monotonic_s=availability)
            eligible = availability < self.deadline
            if not eligible:
                self.queue.rollback_latest(record)
            else:
                record["packet"] = packet
                self.delivered_frames += 1
        row = {"index": index, "time": source, "pose": pose.as_list(),
               "distractor_pixel_fraction": float(mask.mean()), "nominal_tick_s": nominal_tick,
               "availability_monotonic_s": availability, "publication_time_s": availability - self.epoch,
               "render_wall_s": rendered - started, "persistence_wall_s": availability - rendered, "capture_reason": capture_reason,
               "publication_lateness_s": availability - self.epoch - nominal_tick, "eligible_online": eligible}
        self._timing("rgb_capture", sensor_sequence=index, source_time_s=source,
            source_monotonic_s=self.epoch+source, nominal_tick_s=nominal_tick,
            render_started_monotonic_s=started, render_completed_monotonic_s=rendered,
            persistence_completed_monotonic_s=persisted, availability_monotonic_s=availability,
            actor_source_time_s=source, eligible_online=eligible, capture_reason=capture_reason)
        if async_eval:
            self._timing("capture_required_assets", sensor_sequence=index, source_time_s=source,
                persistence_scope="causal_required_assets_and_evaluator_buffer_admission",
                required_depth=provide_depth, spans=asset_spans,
                serialization_began_monotonic_s=serialized_started, availability_monotonic_s=availability,
                evaluator_assets_ready=False, evaluator_write_credit="recording_only")
        if self.capabilities.get(SCAN_CAPABILITY) is True:
            row["scan_lineage"] = scan_lineage
        if self.capabilities.get(TAKEOFF_CAPABILITY) is True:
            row["takeoff_lineage"] = takeoff_lineage
        self.sensor_log.append(row)
        if eligible:
            self._last_capture_record = record
            if "action_arrival" in capture_reason and self._continuation is not None:
                command = self._continuation
                if self.periodic_endpoint_capture:
                    command['waypoint_capture_sequence']=packet.sequence
                row["command_id"] = command["command_id"]
                row["final_command_endpoint"] = not command["remaining"]
                if not command["remaining"]:
                    command["endpoint_capture_sequence"] = packet.sequence
        self._emit("sensor_published" if eligible else "sensor_late_deadline", **packet.to_dict(),
                   nominal_tick_s=nominal_tick, queue_items=len(self.queue), queue_bytes=self.queue.bytes,
                   availability_scope="framework_fifo_admission", capture_reason=capture_reason,
                   command_id=row.get("command_id"), final_command_endpoint=row.get("final_command_endpoint"))
        if eligible and self.streaming:
            self._flush_streaming_sensors()
        elif eligible and getattr(self.transport, 'continuous_sensor_cache', False):
            self._prefetch_sensor(record)
        if eligible and self.legacy_endpoint and not self.endpoint_tokens and source >= self.legacy_warmup:
            self._offer_endpoint(record)
        return True

    def _capture_required_async(self, result, pose, generation, source, nominal_tick,
                                started, rendered, capture_reason, scan_lineage, takeoff_lineage):
        if self._sensor_writer is None or self._eval_writer is None:
            raise RuntimeError('required sensor/evaluator writer is not prepared')
        index = len(self.frames)
        # One endpoint exposure stays bound until its FIFO completion; later
        # periodic exposures cannot replace it or resume another command.
        bound_command = None
        if 'action_arrival' in capture_reason:
            if self._required_endpoint_sequence is None:
                bound_command = self._continuation
                self._required_endpoint_sequence = index
            else:
                capture_reason = 'periodic_rgb'
        rgb_rel, depth_rel = 'stream/frame_%05d.png' % index, 'stream/depth_%05d.npy' % index
        provide_depth = self._input_contract()['depth'] != 'withheld'
        # Preserve save_rgb_png's existing rendered-pixel contract exactly;
        # Habitat's color sensor normally supplies uint8 RGBA.
        rgb_source = np.asarray(result['rgb'])
        if rgb_source.ndim != 3 or rgb_source.shape[2] not in (3, 4):
            raise ValueError('image must have shape HxWx3 or HxWx4')
        rgb_source = rgb_source[:, :, :3]
        if rgb_source.dtype != np.uint8:
            rgb_source = np.clip(rgb_source, 0, 255).astype(np.uint8)
        rgb = _frozen_array(rgb_source)
        depth = _frozen_array(result['depth'])
        bundle_masks=self.config.evaluator_mask_storage_policy == 'bundle_npz_v1'
        if bundle_masks and 'distractor_mask' not in result:
            raise ValueError('bundle requires original distractor mask')
        raw_mask=np.asarray(result.get('distractor_mask',np.zeros(depth.shape,bool)))
        if self.config.evaluator_mask_storage_policy == 'bundle_npz_v1' and (raw_mask.dtype!=np.dtype(bool) or raw_mask.shape!=depth.shape):
            raise ValueError('bundle distractor mask must be original Boolean image')
        mask = _frozen_array(np.asarray(raw_mask,bool))
        frame = frame_from_pose(pose, rgb_rel, depth_path=depth_rel)
        frame.update(time=source)
        required = {rgb_rel: dict(kind='rgb_png', array=rgb)}
        evaluator = {}
        if provide_depth:
            required[depth_rel] = dict(kind='depth_npy', array=depth)
        else:
            evaluator[depth_rel] = dict(kind='npy', array=depth)
        if self.config.evaluator_mask_storage_policy == 'bundle_npz_v1':
            from .common.mask_bundle import MASK_BUNDLE_SCHEMA
            names=['distractor']+[name for name in ('human','object') if name+'_mask' in result]
            masks=[mask]
            for name in names[1:]:
                pixels=np.asarray(result[name+'_mask'])
                if pixels.dtype!=np.dtype(bool) or pixels.shape!=mask.shape:
                    raise ValueError('bundle optional mask must be original Boolean image')
                masks.append(_frozen_array(pixels))
            rel='stream/masks_%05d.npz' % index
            frame.update(sensor_sequence=index, mask_storage=dict(policy='bundle_npz_v1',path=rel,
                schema=MASK_BUNDLE_SCHEMA,sequence=index,exposure_s=source,shape=list(mask.shape),modalities=names))
            evaluator[rel]=dict(kind='mask_bundle_npz',array=np.stack(masks),modalities=names)
        else:
            for name,pixels in [('distractor',mask)]+[(name,_frozen_array(np.asarray(result[name+'_mask'],bool))) for name in ('human','object') if name+'_mask' in result]:
                rel='stream/mask_%05d.png' % index if name=='distractor' else 'stream/%s_mask_%05d.png' % (name,index)
                frame['mask_path' if name=='distractor' else name+'_mask_path']=rel
                evaluator[rel]=dict(kind='mask_png',array=pixels)
        imu_rows, calibration, imu_rel = None, None, ''
        if self.imu is not None:
            imu_rows=_frozen_array(self.imu.packet(source,pose))
            calibration=self.imu.calibration()
            for row in imu_rows:
                stamp=float(row[0])
                if stamp in self._source_imu_seen and not np.array_equal(row,self._source_imu_seen[stamp]):
                    raise RuntimeError('mutable IMU overlap')
                self._source_imu_seen[stamp]=row.copy()
            imu_rel='sensors/packets/imu_%05d.npy' % index
            required[imu_rel]=dict(kind='imu_npy',array=imu_rows)
        observation=Observation(rgb=rgb,depth=depth if provide_depth else None,pose=pose,time=source,
            intrinsics=self.sim.intrinsics,task=self.spec.task,step=index,rgb_path=str(self.out_dir/rgb_rel),
            depth_path=str(self.out_dir/depth_rel) if provide_depth else None,
            imu_samples=imu_rows if self.info.needs_imu else None,
            imu_calibration=calibration if self.info.needs_imu else None)
        self.frames.append(frame)
        self.sensor_log.append(dict(index=index,time=source,pose=pose.as_list(),
            distractor_pixel_fraction=float(mask.mean()),nominal_tick_s=nominal_tick,
            availability_monotonic_s=None,publication_time_s=None,render_wall_s=rendered-started,
            persistence_wall_s=None,capture_reason=capture_reason,publication_lateness_s=None,
            eligible_online=False,required_sensor_pending=True))
        self._required_pending[index]=dict(index=index,source=source,nominal_tick=nominal_tick,
            started=started,rendered=rendered,pose=pose,generation=generation,mask=mask,
            observation=observation,calibration=calibration,imu_rel=imu_rel,
            capture_reason=capture_reason,scan_lineage=scan_lineage,takeoff_lineage=takeoff_lineage,
            bound_command=bound_command,required_paths=list(required))
        writer_role = 'required_sensor'
        try:
            self._sensor_writer.submit(index,source,required)
            writer_role = 'evaluator'
            self._eval_writer.submit(index,source,evaluator)
        except Exception as error:
            failure_scope = writer_role + '_writer_admission'
            self.sensor_log[index].update(admission_failure=type(error).__name__+': '+str(error),
                writer_role=writer_role,failure_scope=failure_scope)
            self._emit('required_sensor_admission_failed',sensor_sequence=index,source_time_s=source,
                error=str(error),writer_role=writer_role,failure_scope=failure_scope)
            raise
        self._timing('required_sensor_admitted',sensor_sequence=index,source_time_s=source,
            render_started_monotonic_s=started,render_completed_monotonic_s=rendered,
            admitted_monotonic_s=self._now(),online_observation_credit=False,
            capture_reason=capture_reason,command_id=None if bound_command is None else bound_command['command_id'])
        return True

    def _drain_required_writer(self):
        self._assert_owner()
        if self._sensor_writer is None:
            return
        for completion in self._sensor_writer.poll():
            sequence=completion['sequence']
            if sequence not in self._required_pending or sequence in self._required_completed:
                raise RuntimeError('unknown/duplicate required sensor completion')
            pending=self._required_pending[sequence]
            if completion['exposure_s'] != pending['source']:
                raise RuntimeError('required sensor exposure mismatch')
            if not all((self.out_dir/path).is_file() for path in pending['required_paths']):
                raise RuntimeError('completed required sensor asset missing')
            self._required_completed[sequence]=completion
        while self._required_pending:
            sequence=next(iter(self._required_pending))
            if sequence not in self._required_completed:
                break
            pending=self._required_pending.pop(sequence)
            completion=self._required_completed.pop(sequence)
            self._timing('required_sensor_assets_completed',sensor_sequence=sequence,
                completion=completion,availability_scope='owner_FIFO_acceptance')
            self._complete_required_capture(completion=completion,**pending)
            if self._required_endpoint_sequence==sequence:
                self._required_endpoint_sequence=None
                if (self._now()<self.deadline and self._continuation is pending['bound_command']
                        and self._continuation is not None):
                    self._resume_after_capture()
                    self._action_capture_due=False

    def _complete_required_capture(self, *, index,source,nominal_tick,started,rendered,pose,generation,
                                   mask,observation,calibration,imu_rel,capture_reason,scan_lineage,
                                   takeoff_lineage,bound_command,required_paths,completion):
        persisted=completion['completion']['e']
        owner_received=completion['owner_received_monotonic_s']
        if not (np.isfinite(persisted) and np.isfinite(owner_received)
                and rendered<=persisted<=owner_received<=self._now()):
            raise RuntimeError('invalid authenticated required completion clocks')
        availability = self._now()
        packet = SensorPacket(index, source, availability, "calibrated-imu-v1" if calibration else "camera-v1",
            observation.rgb_path, str(self.out_dir / imu_rel) if imu_rel else "", "sensor-%d" % index, generation)
        eligible = availability < self.deadline
        record = None
        if eligible:
            wire_json = json.dumps(observation.to_dict(), allow_nan=False)
            byte_count = len(wire_json.encode()) + len(json.dumps(packet.to_dict()).encode()) + 40
            record = {"wire_json": wire_json, "packet": packet, "pose": pose, "generation": generation}
            if self.capabilities.get(SCAN_CAPABILITY) is True:
                record["scan_lineage"] = scan_lineage
            if self.capabilities.get(TAKEOFF_CAPABILITY) is True:
                record["takeoff_lineage"] = takeoff_lineage
            try:
                self.queue.append(record, int(byte_count))
            except Exception as exc:
                self._timing("rgb_capture", sensor_sequence=index, source_time_s=source,
                    source_monotonic_s=self.epoch+source, nominal_tick_s=nominal_tick,
                    render_started_monotonic_s=started, render_completed_monotonic_s=rendered,
                    persistence_completed_monotonic_s=persisted, availability_monotonic_s=availability,
                    actor_source_time_s=source, eligible_online=False, capture_reason=capture_reason,
                    admission_failure=str(exc))
                self.sensor_log[index] = {"index": index, "time": source, "pose": pose.as_list(),
                    "distractor_pixel_fraction": float(mask.mean()), "nominal_tick_s": nominal_tick,
                    "availability_monotonic_s": availability, "publication_time_s": None,
                    "render_wall_s": rendered - started, "persistence_wall_s": availability - rendered,
                    "capture_reason": capture_reason, "publication_lateness_s": None,
                    "eligible_online": False, "admission_failure": str(exc)}
                self._emit("sensor_queue_admission_failed", **packet.to_dict(), queue_items=len(self.queue), queue_bytes=self.queue.bytes)
                raise
            availability = self._now()
            packet = replace(packet, availability_monotonic_s=availability)
            eligible = availability < self.deadline
            if not eligible:
                self.queue.rollback_latest(record)
            else:
                record["packet"] = packet
                self.delivered_frames += 1
        row = {"index": index, "time": source, "pose": pose.as_list(),
               "distractor_pixel_fraction": float(mask.mean()), "nominal_tick_s": nominal_tick,
               "availability_monotonic_s": availability, "publication_time_s": availability - self.epoch,
               "render_wall_s": rendered - started, "persistence_wall_s": availability - rendered, "capture_reason": capture_reason,
               "publication_lateness_s": availability - self.epoch - nominal_tick, "eligible_online": eligible}
        self._timing("rgb_capture", sensor_sequence=index, source_time_s=source,
            source_monotonic_s=self.epoch+source, nominal_tick_s=nominal_tick,
            render_started_monotonic_s=started, render_completed_monotonic_s=rendered,
            persistence_completed_monotonic_s=persisted, availability_monotonic_s=availability,
            actor_source_time_s=source, eligible_online=eligible, capture_reason=capture_reason,
            required_owner_received_monotonic_s=owner_received,
            availability_scope="owner_FIFO_acceptance_after_authenticated_child_completion")
        if self.capabilities.get(SCAN_CAPABILITY) is True:
            row["scan_lineage"] = scan_lineage
        if self.capabilities.get(TAKEOFF_CAPABILITY) is True:
            row["takeoff_lineage"] = takeoff_lineage
        row.update(required_persistence_completed_monotonic_s=persisted,
                   required_owner_received_monotonic_s=owner_received)
        self.sensor_log[index] = row
        if eligible:
            self._last_capture_record = record
            if "action_arrival" in capture_reason and bound_command is not None:
                command = bound_command
                if self.periodic_endpoint_capture:
                    command['waypoint_capture_sequence']=packet.sequence
                row["command_id"] = command["command_id"]
                row["final_command_endpoint"] = not command["remaining"]
                if not command["remaining"]:
                    command["endpoint_capture_sequence"] = packet.sequence
        self._emit("sensor_published" if eligible else "sensor_late_deadline", **packet.to_dict(),
                   nominal_tick_s=nominal_tick, queue_items=len(self.queue), queue_bytes=self.queue.bytes,
                   availability_scope="framework_fifo_admission", capture_reason=capture_reason,
                   command_id=row.get("command_id"), final_command_endpoint=row.get("final_command_endpoint"))
        if eligible and self.streaming:
            self._flush_streaming_sensors()
        elif eligible and getattr(self.transport, 'continuous_sensor_cache', False):
            self._prefetch_sensor(record)
        if eligible and self.legacy_endpoint and not self.endpoint_tokens and source >= self.legacy_warmup:
            self._offer_endpoint(record)
        return True


    def _drain_eval_writer(self):
        self._assert_owner()
        if self._eval_writer is None:
            return
        for completion in self._eval_writer.poll():
            self._timing("evaluator_assets_completed", completion=completion,
                online_observation_credit=False)

    def _close_runtime(self, transport):
        """Keep recording deadlines fixed even when a legacy method drains longer.

        The transport owns its separate, uncredited legacy operation drain.
        A writer already reaped during that drain is accepted by finish_close;
        its authenticated completion times still use these original endpoints.
        """
        if self._eval_writer is None:
            return transport.close(grace_s=self.config.cleanup_grace_s,
                term_s=self.config.cleanup_term_s, kill_s=self.config.cleanup_kill_s)
        if self._eval_writer_cleanup is not None:
            return self.cleanup_receipt
        if self._cleanup_endpoints is None:
            started = time.monotonic()
            grace = started + self.config.cleanup_grace_s
            term = grace + self.config.cleanup_term_s
            self._cleanup_endpoints = (grace, term, term + self.config.cleanup_kill_s)
        grace, term, kill = self._cleanup_endpoints
        errors = []
        if getattr(self,'_sensor_writer',None) is not None:
            try:self._sensor_writer.begin_close(grace,term,kill)
            except Exception as exc:errors.append('required sensor writer begin-close: '+str(exc))
        try:
            self._eval_writer.begin_close(grace, term, kill)
        except Exception as exc:
            errors.append("evaluator writer begin-close: %s: %s" % (type(exc).__name__, exc))
        now = time.monotonic()
        try:
            cleanup = transport.close(grace_s=max(0., grace-now),
                term_s=max(0., term-max(now, grace)), kill_s=max(0., kill-max(now, term)))
            if not isinstance(cleanup, dict):
                raise RuntimeError("cleanup receipt is not a mapping")
        except Exception as exc:
            cleanup = dict(status="failed", reaped=False, threads_stopped=False,
                remaining_owned_pids=[], error="%s: %s" % (type(exc).__name__, exc))
            errors.append("transport close: " + cleanup["error"])
        try:
            writer = self._eval_writer.finish_close(grace, term, kill)
            if writer.get("process_integrity_pass") is not True:
                errors.append("evaluator persistence/process cleanup incomplete")
        except Exception as exc:
            try:
                writer = dict(self._eval_writer.receipt())
            except Exception as receipt_exc:
                writer = dict(self._eval_writer_setup or {},
                    ownership_receipt_error="%s: %s" % (type(receipt_exc).__name__, receipt_exc),
                    current_liveness_unavailable=True)
            writer.update(process_integrity_pass=False, error="%s: %s" % (type(exc).__name__, exc))
            errors.append("evaluator writer close: " + writer["error"])
        self._eval_writer_cleanup = writer
        if getattr(self,'_sensor_writer',None) is not None:
            try:
                sensor_writer=self._sensor_writer.finish_close(grace,term,kill)
                if sensor_writer.get('process_integrity_pass') is not True:
                    errors.append('required sensor writer persistence/process cleanup incomplete')
            except Exception as exc:
                try:sensor_writer=dict(self._sensor_writer.receipt())
                except Exception as receipt_error:
                    sensor_writer=dict(self._sensor_writer_setup or {},current_liveness_unavailable=True,
                        ownership_receipt_error=str(receipt_error))
                sensor_writer.update(process_integrity_pass=False,error=str(exc))
                errors.append('required sensor writer close: '+str(exc))
            self._sensor_writer_cleanup=sensor_writer
            cleanup['required_sensor_writer']=sensor_writer
            cleanup['remaining_owned_pids']=sorted(set(cleanup.get('remaining_owned_pids',[]))|set(sensor_writer.get('remaining_owned_pids',[])))
            if sensor_writer.get('remaining_owned_pids'):cleanup['reaped']=False
            # finish_close authenticates recording only; never publishes late observations.
            for sequence,pending in self._required_pending.items():
                self._emit('required_sensor_capture_censored',sensor_sequence=sequence,
                    measurement_time_s=pending['source'],reason='acquisition_ended_before_owner_availability')
        cleanup = dict(cleanup, evaluator_writer=writer,
            recording_cleanup_deadlines=dict(grace_monotonic_s=grace, term_monotonic_s=term, kill_monotonic_s=kill),
            recording_cleanup_completed_monotonic_s=time.monotonic())
        cleanup["remaining_owned_pids"] = sorted(set(cleanup.get("remaining_owned_pids", [])) | set(writer.get("remaining_owned_pids", [])))
        if writer.get("remaining_owned_pids"):
            cleanup["reaped"] = False
        if errors:
            cleanup["errors"] = [*cleanup.get("errors", []), *errors]
        self.cleanup_receipt = cleanup
        return cleanup

    def _prefetch_sensor(self, record):
        packet = record['packet']
        if self._now() >= self.deadline:
            self._emit('sensor_cache_deadline_loss', sensor_sequence=packet.sequence)
            return
        self.transport.prefetch_sensor(self._provision_wire(record),
            sensor_sequence=packet.sequence, measurement_time_s=packet.measurement_time_s,
            availability_monotonic_s=packet.availability_monotonic_s,
            context=dict(epoch_monotonic_s=self.epoch, deadline_monotonic_s=self.deadline,
                         input_contract=self._input_contract()))
        self._emit('sensor_cache_submitted', sensor_sequence=packet.sequence,
            measurement_time_s=packet.measurement_time_s, submitted_monotonic_s=self._now(),
            delivery_scope='transport cache only; legacy estimator remains blocking')

    def _publish_sensor(self, record):
        # Provision both wrapper references and nested fields; opaque anchors
        # grant no evaluator geometry access.
        wire=record.get('_stream_wire')
        if wire is None:
            wire_obs = self._provision_wire(record)
            packet = record["packet"]
            packet = replace(packet, rgb_ref=wire_obs["rgb_path"] or "",
                             imu_ref=packet.imu_ref if wire_obs["imu_samples"] is not None else "")
            ident = "%s:sensor:%d" % (self.transport.episode_id, packet.sequence)
            wire = dict(packet.to_dict(), packet_id=ident, observation=wire_obs)
            record['_stream_wire']=wire
        else:
            packet=record['packet']
            ident=wire['packet_id']
        if self._now() >= self.deadline:
            self._emit("sensor_transport_deadline_loss", packet_id=ident, sequence=packet.sequence)
            return False
        attempt=getattr(self.transport,'try_publish_sensor',None)
        if callable(attempt):
            admitted=attempt(wire)
            if type(admitted) is not bool:
                raise RuntimeError("try_publish_sensor must return a boolean")
            if not admitted:
                if not record.get('_stream_deferred'):
                    diagnostic = {}
                    if getattr(getattr(self, 'config', None), 'storage_writer_timing_max_events', 0) > 0:
                        snapshot = getattr(self.transport, 'sensor_admission_diagnostics', None)
                        if callable(snapshot):
                            captured = snapshot()
                            if captured is not None:
                                if (not isinstance(captured, dict)
                                        or captured.get('schema') != 'activebench_sensor_admission_attempt_v1'
                                        or captured.get('sequence') != packet.sequence
                                        or captured.get('packet_id') != ident):
                                    raise RuntimeError('sensor admission telemetry-invalid: attempt identity mismatch')
                                diagnostic['admission_attempt'] = captured
                    record['_stream_deferred']=True
                    self._emit('sensor_transport_deferred',sequence=packet.sequence,
                        measurement_time_s=packet.measurement_time_s,
                        reason='consumed_input_credit_or_writer_capacity',
                        delivery_scope='retained_in_original_host_fifo_not_method_consumed', **diagnostic)
                return False
        else:
            returned = self.transport.publish_sensor(wire)
            if returned != ident:
                raise RuntimeError("transport changed sensor packet identity")
        # Keep the provisioned references, including privilege masking, identical
        # to the exact packet admitted by the transport.
        packet=replace(packet,rgb_ref=wire['rgb_ref'],imu_ref=wire['imu_ref'])
        record.pop('_stream_wire',None)
        self.sensor_catalog[packet.sequence] = dict(record, packet=packet, packet_id=ident)
        self._last_sensor_submitted=packet.sequence
        self._emit("sensor_transport_submitted", packet_id=ident, sequence=packet.sequence,
                   submitted_monotonic_s=self._now(), delivery_scope="host_transport_queue")
        return True

    def _flush_streaming_sensors(self):
        """One original FIFO input per owner poll; never wait behind perception."""
        if not self.streaming or self._now() >= self.deadline:
            return
        following=getattr(self,'_last_sensor_submitted',-1)+1
        for record in self.queue.items():
            sequence=record['packet'].sequence
            if sequence < following:
                continue
            if sequence != following:
                raise RuntimeError('streaming host FIFO lost an unsubmitted sensor')
            self._publish_sensor(record)
            return

    def _provision_wire(self, record):
        wire = json.loads(record["wire_json"])
        contract = self._input_contract()
        for name, permission in (("rgb_path", "rgb"), ("depth_path", "depth"), ("pose", "pose"),
                ("intrinsics", "intrinsics"), ("imu_samples", "imu"), ("imu_calibration", "imu")):
            if contract[permission] == "withheld":
                wire[name] = None
        wire["stream_frames"] = []
        return wire

    def _decision_inputs(self, records, observation):
        auxiliary = [record["packet"].sequence for record, frame in zip(records[:-1], observation.stream_frames)
                     if frame.rgb_path is not None or frame.depth_path is not None or frame.pose is not None]
        primary = ([records[-1]["packet"].sequence] if observation.rgb_path is not None or
                   observation.depth_path is not None or observation.pose is not None else [])
        samples = observation.imu_samples
        return {"input_sensor_sequences": auxiliary + primary, "auxiliary_sensor_sequences": auxiliary,
                "sensor_sequence_summary_scope": "provisioned RGB/depth/pose frame inputs; not RGB-only delivery",
                "imu_sample_count": len(samples) if samples is not None else None,
                "imu_last_time_s": float(samples[-1][0]) if samples is not None and len(samples) else None}

    def _selection_context(self, now):
        return dict(now=now, epoch=self.epoch, deadline=self.deadline,
            motion_generation=self.motion_generation, last_planned_revision=self.last_planned_revision,
            max_source_age_s=self.config.max_source_age_s, delivered_anchors=self.delivered_anchors,
            pose_source_age_policy=self.config.pose_source_age_policy,
            anchor_motion_policy=self.config.anchor_motion_policy)

    def _selection_events(self, events, now, **extra):
        for row in events:
            self._emit("state_selection", **row, decision_monotonic_s=now,
                       pose_source_age_policy=self.config.pose_source_age_policy,
                       motion_generation=self.motion_generation, last_planned_revision=self.last_planned_revision, **extra)

    def _submit_streaming(self, now):
        if self._periodic_endpoint_pending():
            return False
        publication = self.latest_state
        if self.state_selector is not None:
            now = self._now()
            publication, events = self.state_selector.select(**self._selection_context(now))
            latest_revision = self.latest_state.state_ref.revision if self.latest_state is not None else None
            self._selection_events(events, now, latest_ready_revision=latest_revision,
                bypassed_latest_revision=(latest_revision
                if publication is not None and publication.state_ref.revision != latest_revision else None))
            if publication is None and self.state_selector.ready_seen:
                return False
        if publication is not None:
            if publication.state_ref.revision <= self.last_planned_revision:
                return False
            anchor = publication.planning_anchor
            record = self.delivered_anchors[anchor.controller_anchor_id]
            state_ref = publication.state_ref.to_dict()
        else:
            if not self.capabilities.get("plan_without_state") or self.last_sensor_ack <= self.last_bootstrap_sequence:
                return False
            record = self.delivered_anchors[self.sensor_catalog[self.last_sensor_ack]["packet"].controller_anchor_id]
            state_ref = None
        # One pinned observation at exactly the validated planning anchor.
        latest = record["record"]
        wire = self._provision_wire(latest)
        wire["step"] = self.requests
        # This metadata-only object supports declared owner scene services;
        # the transport receives the exact wire dict and worker decodes pixels.
        observation = obs = Observation(rgb=None, depth=None,
            pose=latest["pose"].copy() if wire["pose"] is not None else None,
            time=wire["time"], intrinsics=self.sim.intrinsics if wire["intrinsics"] else None,
            task=wire["task"], step=wire["step"], rgb_path=wire["rgb_path"], depth_path=wire["depth_path"],
            imu_samples=wire["imu_samples"], imu_calibration=wire["imu_calibration"])
        now = self._now()
        self._advance(now)
        if self._periodic_endpoint_pending():
            return False
        if self.state_selector is not None and publication is not None:
            now = self._now()
            reason = self.state_selector.rejection(publication, **self._selection_context(now))
            if reason is not None:
                self._selection_events(self.state_selector.prune(**self._selection_context(now)), now,
                                       phase="final_submit")
                return False
        if now >= self.deadline:
            return False
        packet = latest["packet"]
        request = {"request_id": "decision-%d" % self.requests, "submitted_monotonic_s": now,
            "deadline_monotonic_s": self.deadline, "anchor_id": packet.controller_anchor_id,
            "motion_generation": packet.motion_generation, "reference_time_s": packet.measurement_time_s, "state_ref": state_ref}
        validate_request(request)
        self.transport.submit_act(wire, request)
        self.pending = {"request": request, "observation": observation, "pose": latest["pose"].copy()}
        self.requests += 1
        if publication is not None:
            self.last_planned_revision = publication.state_ref.revision
        else:
            self.last_bootstrap_sequence = packet.sequence
        self.decision_frames.append(dict(self.frames[packet.sequence]))
        self.decision_log.append({"index": self.requests - 1, "time": obs.time, "pose": latest["pose"].as_list(),
            "sensor_sequence": packet.sequence, "request_id": request["request_id"],
            "state_ref": state_ref, "distractor_pixel_fraction": self.sensor_log[packet.sequence]["distractor_pixel_fraction"]})
        self._emit("decision_submitted", **request, state_kind="estimated_state" if state_ref else "input_reference_only",
            pose_source_age_policy=self.config.pose_source_age_policy,
            input_frames=1, source_age_s=now - self.epoch - obs.time, queue_items=len(self.queue),
            **self._decision_inputs([latest], observation))
        return True

    def _submit(self, now):
        if self.streaming:
            return self._submit_streaming(now)
        records = self.queue.items()
        if not records:
            return False
        token = self.endpoint_token
        if self.legacy_endpoint:
            if token is None:
                return False
            if now - self.epoch - token["measurement_time_s"] > self.config.max_source_age_s:
                self._legacy_fail("stale_endpoint_before_submit", token_id=token["token_id"])
                return False
            records = [r for r in records if r["packet"].sequence <= token["sensor_sequence"]
                       and r["packet"].availability_monotonic_s <= token["availability_monotonic_s"]]
            if not records or records[-1]["packet"].sequence != token["sensor_sequence"]:
                raise RuntimeError("legacy endpoint no longer owns its FIFO prefix")
        latest = records[-1]
        # Only the latest decision pixels need loading on this side of RPC.
        wires = [json.loads(record["wire_json"]) for record in records]
        obs = Observation.from_dict(wires[-1])
        stream = [StreamFrame(record["pose"].copy(), wire["time"], wire["rgb_path"], wire["depth_path"])
                  for record, wire in zip(records[:-1], wires[:-1])] if self.spec.stream_observations else []
        rows = None
        if self.info.needs_imu:
            unique = {}
            for wire in wires:
                for row in wire["imu_samples"]:
                    unique[float(row[0])] = row
            rows = _frozen_array(np.asarray([unique[t] for t in sorted(unique)], dtype=np.float64).reshape(-1, 7))
            if len(rows) > 1 and not np.allclose(np.diff(rows[:, 0]), 1. / self.config.imu_hz, atol=1e-12, rtol=0):
                raise RuntimeError("missing continuous IMU samples")
        observation = replace(obs, step=self.requests, stream_frames=stream,
                              imu_samples=rows if self.info.needs_imu else None,
                              action_feedback=dict(token["execution_outcome"]) if token and "execution_outcome" in token else obs.action_feedback)
        now = self._now()
        self._advance(now)
        if now >= self.deadline:
            return False
        if self.legacy_endpoint and now - self.epoch - token["measurement_time_s"] > self.config.max_source_age_s:
            self._legacy_fail("stale_endpoint_before_submit", token_id=token["token_id"])
            return False
        request = {"request_id": "decision-%d" % self.requests, "submitted_monotonic_s": now,
            "deadline_monotonic_s": self.deadline, "anchor_id": latest["packet"].controller_anchor_id,
            "motion_generation": latest["generation"], "reference_time_s": obs.time, "state_ref": None}
        validate_request(request)
        if self.legacy_endpoint:
            ledger = self.endpoint_tokens[-1]
            ledger["request_id"] = request["request_id"]
            self.endpoint_cycle = {"token_id": token["token_id"], "request_id": request["request_id"], "command_id": None}
        delivered = provision_observation(observation, self.info, self.spec.input_mode)
        input_summary = self._decision_inputs(records, delivered)
        try:
            self.transport.submit_act(delivered, request)
        except Exception:
            if self.legacy_endpoint:
                ledger["status"] = "submission_failed_uncertain_delivery"
                self._emit("request_failed", token_id=token["token_id"], request_id=request["request_id"],
                           reason="submission_failed_uncertain_delivery", deadline_loss=False)
            raise
        self.queue.consume(len(records))
        self.pending = {"request": request, "observation": observation, "pose": latest["pose"].copy()}
        if self.legacy_endpoint:
            self.endpoint_token = None
            ledger["status"] = "submitted"
            self._emit("token_submitted", token_id=token["token_id"], request_id=request["request_id"],
                       acknowledgment_scope="host_transport_admission", sensor_sequence=token["sensor_sequence"])
        self.requests += 1
        self.decision_frames.append(dict(self.frames[latest["packet"].sequence]))
        self.decision_log.append({"index": self.requests - 1, "time": obs.time, "pose": latest["pose"].as_list(),
            "sensor_sequence": latest["packet"].sequence, "request_id": request["request_id"],
            "distractor_pixel_fraction": self.sensor_log[latest["packet"].sequence]["distractor_pixel_fraction"]})
        self._emit("decision_submitted", **request, state_kind="input_reference_only", input_frames=len(records),
                   source_age_s=now - self.epoch - obs.time, queue_items=len(self.queue),
                   input_frames_scope="FIFO records contributing to causal batch; not RGB delivery count", **input_summary)
        return True

    def _query(self, event):
        self._assert_owner()
        if self.pending is None or event.get("request_id") != self.pending["request"]["request_id"]:
            self.transport.reply_query(event["query_id"], error="unknown or stale decision request")
            return
        started = self._now()
        self._advance(started)
        if started >= self.deadline:
            # The terminal cancel follows immediately. A censored service is
            # not a failed native query and must not turn orderly cancellation
            # into an algorithm exception in a blocking worker.
            self._emit('scene_query_censored', query_id=event['query_id'],
                request_id=event['request_id'], reason='acquisition_deadline',
                observed_monotonic_s=started, service_executed=False)
            return
        from activebench.runner import EpisodeRunner
        # Reuse declared historical service geometry/path rules only. Its
        # sync_wall arithmetic is disabled under this protocol.
        state = type("QueryState", (), {"time": self.elapsed, "oracle_queries": self.queries})()
        try:
            result = EpisodeRunner._scene_query(self, event["request"], state, self.info, started,
                                               self.pending["observation"])
            self.transport.reply_query(event["query_id"], result=result)
            error = None
        except Exception as exc:
            error = "%s: %s" % (type(exc).__name__, exc)
            self.transport.reply_query(event["query_id"], error=error)
        completed = self._now()
        self._emit("scene_query", query_id=event["query_id"], request_id=event["request_id"],
                   request=event["request"], started_monotonic_s=started, completed_monotonic_s=completed,
                   service_wall_s=completed - started, error=error)

    def _reanchor_first_leg(self, prepared, command_id, attempt, latest_start_monotonic_s, stationary_duration):
        """reject_whole_action_v1 with a moving vehicle: start the new command where it is.

        A command superseding one in progress is prepared and preflighted while the
        vehicle keeps executing the old one. Instead of refusing it because the start
        moved (and never teleporting back), the first free-flight leg is rebuilt from
        the current pose to the same first target (never faster than the motion
        limits) and that leg alone is preflighted again from the current time; later
        legs keep their already preflighted targets. Returns (prepared, blocked).
        """
        from activebench.collision_motion import preflight_proposal
        from activebench.runner import SegmentPath
        key = '%s#reanchor%d' % (command_id, attempt)
        if not prepared:  # hover: the stationary check is rebuilt at the current pose
            blocked = preflight_proposal(self, key, prepared, stationary_duration=stationary_duration,
                                         latest_start_monotonic_s=latest_start_monotonic_s)
            if blocked and command_id in self._collision_proposals:
                self._collision_proposals[command_id]['reanchor_blocked'] = True
            return prepared, blocked
        path, duration = prepared[0]
        leg = SegmentPath(self.pose, path.target)
        duration = max(duration, self.spec.motion.travel_time_along(leg.length, self.pose, path.target),
                       self.spec.minimum_action_time_s)
        blocked = preflight_proposal(self, key, [(leg, duration)], latest_start_monotonic_s=latest_start_monotonic_s)
        if blocked and command_id in self._collision_proposals:
            self._collision_proposals[command_id]['reanchor_blocked'] = True
        self._emit("command_reanchored", command_id=command_id, attempt=attempt, blocked=bool(blocked),
                   prepared_start=path.start.as_list(), actual_start=self.pose.as_list())
        return [(leg, duration)] + list(prepared[1:]), blocked

    def _commit(self, action, envelope, request, now):
        from activebench.runner import SegmentPath
        self._advance(now)
        if self._periodic_endpoint_pending():
            return self._endpoint_capture_rejection(),now
        targets = ([action.target] if action.kind == ActionKind.MOVE_TO else action.waypoints)
        pitch_range = getattr(self.spec.motion, "pitch_range", None)
        pitch_execution_targets = None
        if pitch_range is not None:
            # Declared limit: always measured; enforced below under v4 dynamics or pitch_enforcement saturate_v1.
            outside = [dict(index=i, pitch_rad=float(t.pitch)) for i, t in enumerate(targets)
                       if not pitch_range[0] - 1e-6 <= t.pitch <= pitch_range[1] + 1e-6]
            if outside:
                self._emit("attitude_limit_exceeded", command_id=envelope.command_id,
                           pitch_range_rad=list(pitch_range), waypoints=outside)
        from activebench.motion_dynamics import MODEL_V4
        # Commanded pitch beyond the range executes to the bound: under v4 dynamics, and on any executor when the
        # episode declares pitch_enforcement saturate_v1 (the campaign default; constant-rate legs between two
        # in-range targets stay in range).
        if pitch_range is not None and ((self.dynamics is not None and self.dynamics.model == MODEL_V4)
                or getattr(self.spec.motion, 'pitch_enforcement', 'warn_only') == 'saturate_v1'):
            # action is already resolved from its original frozen anchor. Never mutate it or its envelope.
            requested = [target.as_list() for target in targets]
            effective = []
            for target in targets:
                target = target.copy()
                target.pitch = min(max(target.pitch, pitch_range[0]), pitch_range[1])
                effective.append(target)
            self._emit('pitch_targets_effective', command_id=envelope.command_id,
                policy='absolute_target_pitch_saturation_v1', pitch_range_rad=list(pitch_range),
                requested_targets=requested, effective_targets=[target.as_list() for target in effective],
                saturated_indices=[i for i, (before, after) in enumerate(zip(targets, effective))
                                   if before.pitch != after.pitch], evaluator_only=True,
                anchor_policy='original_resolved_anchor_unchanged')
            if effective:
                pitch_execution_targets = dict(requested=requested[-1], effective=effective[-1].as_list())
            targets = effective
        prepared = []
        pose = self.pose.copy()
        preparation_started = self._now()
        for target in targets:
            route = None
            if self.spec.collision == "navmesh":
                found = self.sim.navmesh_route(pose.position, target.position)
                if found is None:
                    if self.legacy_endpoint:
                        return "unreachable_target", self._now()
                    target = type(pose).from_xyz_yaw_pitch(pose.position, yaw=target.yaw, pitch=target.pitch)
                    self._emit("unreachable_target", command_id=envelope.command_id, target=target.as_list())
                else:
                    route = found[0]
            path = SegmentPath(pose, target, route)
            duration = self.spec.motion.travel_time_along(path.length, pose, target)
            if action.times is not None:
                # Follow the method's timing, but never faster than the episode limits.
                index = len(prepared)
                timed = action.times[index] - (action.times[index - 1] if index else 0.)
                if timed < duration - 1e-9:
                    self._emit("timed_leg_slowed", request_id=request["request_id"], leg=index,
                               requested_s=timed, limit_s=duration)
                duration = max(timed, duration)
            duration = max(duration, self.spec.minimum_action_time_s)
            prepared.append((path, duration))
            pose = target.copy()
        # Preparing routes is computation, not execution of the new command.
        now = self._now()
        self._advance(now)
        reason = self._endpoint_capture_rejection() or action_rejection(request, now=now, created_at=envelope.created_monotonic_s,
            epoch=self.epoch, deadline=self.deadline, motion_generation=self.motion_generation, config=self.config)
        self._emit("command_prepared", request_id=request["request_id"], preparation_wall_s=now - preparation_started,
                   completed_monotonic_s=now, rejection_reason=reason)
        now = self._now()
        self._advance(now)
        reason = reason or self._endpoint_capture_rejection() or action_rejection(request, now=now, created_at=envelope.created_monotonic_s,
            epoch=self.epoch, deadline=self.deadline, motion_generation=self.motion_generation, config=self.config)
        if reason:
            return reason, now
        if getattr(self.spec, 'collision_response', 'prefix_cutoff_v1') == 'reject_whole_action_v1':
            from activebench.collision_motion import (preflight_proposal, preflight_schedule_rejection,
                                                      preflight_static_refusal)
            stationary = action.duration_s if action.kind == ActionKind.HOVER else self.spec.minimum_action_time_s
            reanchors = 0
            if prepared and self.pose.as_list() != prepared[0][0].start.as_list():
                # Moved during preparation: preflight the whole proposal from the current pose.
                from activebench.runner import SegmentPath
                path, duration = prepared[0]
                leg = SegmentPath(self.pose, path.target)
                prepared = [(leg, max(duration, self.spec.motion.travel_time_along(leg.length, self.pose, path.target),
                                      self.spec.minimum_action_time_s))] + list(prepared[1:])
            tested_pose = prepared[0][0].start.as_list() if prepared else self.pose.as_list()
            blocked = preflight_proposal(self, envelope.command_id, prepared,
                stationary_duration=stationary,
                latest_start_monotonic_s=envelope.valid_until_monotonic_s)
            now = self._now()
            self._advance(now)
            reason = self._endpoint_capture_rejection() or action_rejection(request, now=now,
                created_at=envelope.created_monotonic_s, epoch=self.epoch, deadline=self.deadline,
                motion_generation=self.motion_generation, config=self.config)
            if reason:
                return reason, now
            if preflight_static_refusal(self, envelope.command_id):
                self._collision_refusal(envelope.command_id)
                return 'collision_proposal_refused', now
            reason = preflight_schedule_rejection(self, envelope.command_id, now)
            if reason:
                self._collision_refusal(envelope.command_id, reason="admission_schedule_expired")
                return reason, now
            if not blocked and self.pose.as_list() != tested_pose:
                reanchors += 1
                prepared, blocked = self._reanchor_first_leg(prepared, envelope.command_id, reanchors,
                    envelope.valid_until_monotonic_s, stationary)
                tested_pose = self.pose.as_list()
            if blocked:
                self._collision_refusal(envelope.command_id)
                return 'collision_proposal_refused', now
        if self.streaming:
            self.command_sources[envelope.command_id] = request
            self._feedback("command_accepted", request, command_id=envelope.command_id)
            # Feedback queue admission and trace writes consume real time too.
            now = self._now()
            self._advance(now)
            reason = self._endpoint_capture_rejection() or action_rejection(request, now=now, created_at=envelope.created_monotonic_s,
                epoch=self.epoch, deadline=self.deadline, motion_generation=self.motion_generation, config=self.config)
            if reason:
                return reason, now
        if getattr(self.spec, 'collision_response', 'prefix_cutoff_v1') == 'reject_whole_action_v1':
            reason = preflight_schedule_rejection(self, envelope.command_id, now)
            if reason:
                self._collision_refusal(envelope.command_id, reason="admission_schedule_expired")
                return reason, now
        if (getattr(self.spec, "collision_response", "prefix_cutoff_v1") == "reject_whole_action_v1"
                and self.pose.as_list() != tested_pose):
            # No time advances between this last check and committing the stage below.
            reanchors += 1
            prepared, blocked = self._reanchor_first_leg(prepared, envelope.command_id, reanchors,
                envelope.valid_until_monotonic_s, stationary)
            if blocked:
                self._collision_refusal(envelope.command_id)
                return 'collision_proposal_refused', now
        if (getattr(self.spec, 'collision_response', 'prefix_cutoff_v1') == 'lookahead_stop_v1' and prepared
                and self.dynamics is None and self.pose.as_list() != prepared[0][0].start.as_list()):
            # The vehicle kept executing the old command during preparation: the new one starts where it is
            # (first leg rebuilt from the current pose, never faster than the motion limits; no teleport back).
            path, duration = prepared[0]
            leg = SegmentPath(self.pose, path.target)
            self._emit("command_reanchored", command_id=envelope.command_id, attempt=1, blocked=False,
                       prepared_start=path.start.as_list(), actual_start=self.pose.as_list())
            prepared = [(leg, max(duration, self.spec.motion.travel_time_along(leg.length, self.pose, path.target),
                                  self.spec.minimum_action_time_s))] + list(prepared[1:])
        # Until this point the previously committed command retains authority.
        if self.scan is not None and self.scan.status == "active":
            self._stop_scan("superseded", now)
        if self.takeoff is not None and self.takeoff.status == "active":
            self._stop_takeoff("superseded", now)
        if self._periodic_endpoint_pending():
            return self._endpoint_capture_rejection(),self._now()
        if self.dynamics is None:
            self.segments = [s for s in self.segments if s.start < self.elapsed]
            for segment in self.segments:
                segment.end = min(segment.end, self.elapsed)
        # Under declared dynamics the committed trajectory continues for tau (motion_execution.begin_stage).
        self._continuation = None
        self._action_capture_due = False
        deferred_supersession = None
        if (self.streaming and self.active is not None and
                getattr(self.spec, 'collision_response', 'prefix_cutoff_v1') == 'reject_whole_action_v1'):
            deferred_supersession = self.active
        if (self.streaming and self.active is not None and
                getattr(self.spec, 'collision_response', 'prefix_cutoff_v1') != 'reject_whole_action_v1'):
            previous, self.active = self.active, None
            if previous.get("stop_reason") == "lookahead_stop" and self.dynamics is not None:
                # Declared dynamics: the method never learns of the platform's stop; a supersession during the
                # brake is an ordinary supersession (the evaluator-only event keeps the stop).
                self._emit("lookahead_stop_superseded", command_id=previous["command_id"], supersession_monotonic_s=now,
                           evaluator_only=True)
                self._emit("command_expired", command_id=previous["command_id"], reason="superseded",
                           original_valid_until_monotonic_s=previous["valid_until_monotonic_s"], supersession_monotonic_s=now)
            elif previous.get("stop_reason") == "lookahead_stop":
                # lookahead_stop_v1: the superseded command was stopped and braking; the method learns of the stop
                # (command_completed / lookahead_stop), as it would at the rest time, not of a supersession.
                self._emit("command_completed", command_id=previous["command_id"], source_time_s=self.elapsed,
                           completed_monotonic_s=now, reason="lookahead_stop", target_reached=False,
                           superseded_during_brake=True, endpoint_sensor_sequence=None)
            else:
                self._emit("command_expired", command_id=previous["command_id"], reason="superseded",
                           original_valid_until_monotonic_s=previous["valid_until_monotonic_s"], supersession_monotonic_s=now)
            now = self._now()
            self._advance(now)
            reason = action_rejection(request, now=now, created_at=envelope.created_monotonic_s,
                epoch=self.epoch, deadline=self.deadline, motion_generation=self.motion_generation, config=self.config)
            if reason:
                return reason, now
        command = {"command_id": envelope.command_id, "valid_until_monotonic_s": envelope.valid_until_monotonic_s,
                   "remaining": prepared, "capture_each": action.capture_mode == "all",
                   "stationary_duration": action.duration_s if action.kind == ActionKind.HOVER else self.spec.minimum_action_time_s}
        if pitch_execution_targets is not None:
            command['pitch_execution_targets'] = pitch_execution_targets
        self._start_stage(command, now)
        if deferred_supersession is not None:
            self._emit("command_expired", command_id=deferred_supersession["command_id"], reason="superseded",
                original_valid_until_monotonic_s=deferred_supersession["valid_until_monotonic_s"], supersession_monotonic_s=now)
        self._emit("command_started", **envelope.to_dict(), execution_time_s=now - self.epoch)
        return None, now

    def _scan_terminal(self, reason, boundary):
        scan = self.scan
        progress = min(2*math.pi, max(0., boundary - scan.start_monotonic_s) * math.pi/3)
        if self.dynamics is not None:
            from activebench.motion_execution import executed_progress
            progress = min(2*math.pi, executed_progress(self, scan.command_id, boundary - self.epoch))
        self._emit("scan_motion_terminal", scan_id=scan.scan_id, command_id=scan.command_id,
            status=scan.status, reason=reason, boundary_monotonic_s=boundary,
            observed_monotonic_s=self.last_clock, executed_yaw_rad=progress,
            renewal_sequence=scan.renewal_sequence, lease_end_monotonic_s=scan.lease_end_monotonic_s)

    def _stop_scan(self, reason, now):
        scan = self.scan
        if scan is None or scan.status != "active":
            return
        self._advance(now)
        if scan.status != "active":
            return
        active, self.active = self.active, None
        if self.dynamics is not None:
            if reason != "superseded":   # a successor's begin_stage hands over itself
                from activebench.motion_execution import stop_now
                stop_now(self, scan.command_id, reason='cancel_stops')
        else:
            for segment in self.segments:
                if segment.command_id == scan.command_id:
                    segment.end = min(segment.end, self.elapsed)
        scan.status = "cancelled" if reason == "scan_cancel" else "superseded" if reason == "superseded" else "stopped"
        self._continuation = None
        self._action_capture_due = False
        self._scan_terminal(reason, self.epoch + self.elapsed)
        self._emit("command_expired", command_id=scan.command_id, reason=reason,
                   boundary_time_s=self.elapsed, original_valid_until_monotonic_s=active["valid_until_monotonic_s"])

    def _scan_event(self, event):
        if not self.streaming or self.capabilities.get(SCAN_CAPABILITY) is not True:
            raise RuntimeError("unnegotiated scan control")
        reply = ScanControlReply.from_dict(event.get("scan_control"))
        scan_config = replace(self.config, action_ttl_s=min(self.config.action_ttl_s,2.),
                              max_source_age_s=min(self.config.max_source_age_s,2.), pose_source_age_policy='bounded_v1',
                              anchor_motion_policy='stationary')
        now = self._now()
        self._advance(now)
        if self.pending is None or event.get("request_id") != self.pending["request"]["request_id"]:
            self._emit("scan_control_rejected", request_id=event.get("request_id"), reason="unknown_or_stale_request")
            return
        pending, self.pending = self.pending, None
        request = pending["request"]
        if event.get("request") != request:
            raise RuntimeError("worker changed frozen scan request")
        created = event["created_monotonic_s"]
        receipt = dict(request_id=request["request_id"], request=request, scan_control=reply.to_dict(),
            planning_started_monotonic_s=event.get("planning_started_monotonic_s",request["submitted_monotonic_s"]),
            created_monotonic_s=created, received_monotonic_s=event.get("received_monotonic_s",now),
            validated_monotonic_s=now, source_age_s=now-self.epoch-request["reference_time_s"],
            planning_wall_time_s=now-request["submitted_monotonic_s"])
        self.scan_replies.append(receipt)
        if reply.kind == "no_command":
            self._emit("scan_request_completed", **receipt, grants_authority=False)
            return
        if reply.kind == "scan_cancel":
            reason = None if self.scan is not None and self.scan.status == "active" and self.scan.scan_id == reply.scan_id else "scan_not_active"
            if reason is None:
                self._stop_scan("scan_cancel", now)
            self._emit("scan_cancel_accepted" if reason is None else "scan_control_rejected", **receipt, reason=reason)
            return
        if reply.kind == "scan_renew":
            scan = self.scan
            anchor = self.delivered_anchors.get(request["anchor_id"])
            record = anchor["record"] if anchor else None
            reason = self._endpoint_capture_rejection() or ("scan_not_active" if scan is None else scan.renewal_rejection(reply,request,record,
                now=now,created=created,epoch=self.epoch,deadline=self.deadline,
                ttl_s=scan_config.action_ttl_s,max_source_age_s=scan_config.max_source_age_s))
            if reason is None:
                # Validate at the actual commit clock, after the initial reader/host work.
                now = self._now(); self._advance(now)
                reason = self._endpoint_capture_rejection() or scan.renewal_rejection(reply,request,record,now=now,created=created,epoch=self.epoch,deadline=self.deadline,
                ttl_s=scan_config.action_ttl_s,max_source_age_s=scan_config.max_source_age_s)
            if reason is None:
                scan.renew(reply,record,created=created,deadline=self.deadline,ttl_s=scan_config.action_ttl_s)
                self.active["valid_until_monotonic_s"] = scan.lease_end_monotonic_s
                if self.dynamics is not None:
                    from activebench.motion_execution import apply_lease
                    self.active["end_monotonic_s"] = self.epoch + apply_lease(self, scan.command_id,
                        scan.lease_end_monotonic_s - self.epoch)
                else:
                    self.active["end_monotonic_s"] = min(scan.goal_monotonic_s,scan.lease_end_monotonic_s)
                    for segment in self.segments:
                        if segment.command_id == scan.command_id:
                            segment.end = self.active["end_monotonic_s"]-self.epoch
            self._emit("scan_lease_accepted" if reason is None else "scan_lease_rejected", **receipt,
                reason=reason, accepted_monotonic_s=now if reason is None else None,
                effective_lease_end_monotonic_s=scan.lease_end_monotonic_s if scan else None,
                scan_start_monotonic_s=scan.start_monotonic_s if scan else None,
                renewal_sequence=reply.sequence)
            return
        if self._periodic_endpoint_pending():
            self._emit('scan_control_rejected',**receipt,reason=self._endpoint_capture_rejection())
            self._feedback('command_rejected',request,reason=self._endpoint_capture_rejection())
            return
        reason = "scan_start_already_attempted" if self.scan_attempted else None
        self.scan_attempted = True
        if self.config.scheduling != "overlap":
            reason = reason or "scan_requires_overlap_scheduling"
        if not math.isclose(float(self.spec.motion.yaw_rate),math.pi/3,rel_tol=0.,abs_tol=1e-12):
            reason = reason or "scan_yaw_rate_incompatible"
        reason = reason or action_rejection(request,now=now,created_at=created,epoch=self.epoch,
            deadline=self.deadline,motion_generation=self.motion_generation,config=scan_config)
        if request["state_ref"] is not None:
            reason = reason or "scan_requires_state_free_anchor"
        anchor = self.delivered_anchors.get(request["anchor_id"])
        if anchor is None:
            reason = reason or "scan_anchor_not_delivered"
        elif (anchor["anchor"].measurement_time_s != request["reference_time_s"] or
                anchor["anchor"].motion_generation != request["motion_generation"]):
            reason = reason or "scan_anchor_mismatch"
        if reason:
            self._emit("scan_control_rejected", **receipt, reason=reason)
            self._feedback("command_rejected",request,reason=reason)
            return
        command_id = "scan-command-" + reply.scan_id
        if getattr(self.spec, 'collision_response', 'prefix_cutoff_v1') == 'reject_whole_action_v1':
            from activebench.collision_motion import (preflight_proposal, preflight_schedule_rejection,
                                                      preflight_static_refusal)
            tested_pose = self.pose.as_list()
            blocked = preflight_proposal(self, command_id, [(ScanPath(self.pose), reply.yaw_rad/reply.yaw_rate_rad_s)], kind='scan',
                latest_start_monotonic_s=min(created+scan_config.action_ttl_s,self.deadline))
            now = self._now()
            self._advance(now)
            reason = action_rejection(request, now=now, created_at=created, epoch=self.epoch,
                deadline=self.deadline, motion_generation=self.motion_generation, config=scan_config)
            reason = reason or preflight_static_refusal(self, command_id)
            reason = reason or preflight_schedule_rejection(self, command_id, now)
            if blocked:
                reason = reason or 'collision_proposal_refused'
            if self.spec.collision_response == 'reject_whole_action_v1' and self.pose.as_list() != tested_pose:
                reason = reason or 'collision_preflight_start_changed'
            if reason:
                self._emit('scan_control_rejected', **receipt, reason=reason)
                self._feedback('command_rejected', request, command_id=command_id, reason=reason)
                return
        self.command_sources[command_id] = request
        self._feedback("command_accepted",request,command_id=command_id)
        now=self._now();self._advance(now)
        reason=self._endpoint_capture_rejection() or action_rejection(request,now=now,created_at=created,epoch=self.epoch,
            deadline=self.deadline,motion_generation=self.motion_generation,config=scan_config)
        if reason:
            self._emit("scan_control_rejected",**receipt,reason=reason)
            self._feedback("command_rejected",request,command_id=command_id,reason=reason)
            return
        if getattr(self.spec, 'collision_response', 'prefix_cutoff_v1') == 'reject_whole_action_v1':
            reason = preflight_schedule_rejection(self, command_id, now)
            if reason:
                self._emit('scan_control_rejected', **receipt, reason=reason)
                self._feedback('command_rejected', request, command_id=command_id, reason=reason)
                return
        if (getattr(self.spec, 'collision_response', 'prefix_cutoff_v1') == 'reject_whole_action_v1'
                and self.pose.as_list() != tested_pose):
            self._emit('scan_control_rejected', **receipt, reason='collision_preflight_start_changed')
            self._feedback('command_rejected', request, command_id=command_id, reason='collision_preflight_start_changed')
            return
        # A start supersedes the previous ordinary command, never adds a sector endpoint.
        if self.takeoff is not None and self.takeoff.status == "active":
            self._stop_takeoff("superseded", now)
        if self._periodic_endpoint_pending():
            self._emit('scan_control_rejected',**receipt,reason=self._endpoint_capture_rejection())
            self._feedback('command_rejected',request,command_id=command_id,reason=self._endpoint_capture_rejection())
            return
        if self.active is not None:
            previous,self.active=self.active,None
            self._emit("command_expired",command_id=previous["command_id"],reason="superseded")
        if self.dynamics is None:
            self.segments=[s for s in self.segments if s.start < self.elapsed]
            for segment in self.segments: segment.end=min(segment.end,self.elapsed)
        self._continuation=None;self._action_capture_due=False
        lease=min(created+scan_config.action_ttl_s,self.deadline)
        duration=reply.yaw_rad/reply.yaw_rate_rad_s
        start_pose = self.pose
        if self.dynamics is not None:
            # tau (and a brake to rest when moving), then one rotation run (yaw acceleration ramps); the lease tail
            # stops after lease end + tau
            from activebench.motion_execution import begin_profile
            yaw = reply.yaw_rad
            planned = begin_profile(self, command_id, lambda pose: (ScanPath(pose, yaw), 'rotation'), duration,
                                    lease - self.epoch)
            goal, end, start_pose = self.epoch + planned['goal_s'], self.epoch + planned['end_s'], planned['start_pose']
            self.scan=ScanAuthority(reply.scan_id,command_id,now,goal,lease,anchor["sequence"])
            self.active=dict(command_id=command_id,scan_id=reply.scan_id,valid_until_monotonic_s=lease,
                nominal_end_monotonic_s=goal,end_monotonic_s=end,remaining=[],capture_each=False,
                motion_start_monotonic_s=self.epoch + planned['start_s'])
        else:
            goal = now+duration
            self.scan=ScanAuthority(reply.scan_id,command_id,now,now+duration,lease,anchor["sequence"])
            self.segments.append(_Segment(self.elapsed,min(now+duration,lease)-self.epoch,duration,ScanPath(self.pose),command_id))
            self.active=dict(command_id=command_id,scan_id=reply.scan_id,valid_until_monotonic_s=lease,
                nominal_end_monotonic_s=now+duration,end_monotonic_s=min(now+duration,lease),remaining=[],capture_each=False)
        self._emit("scan_started",**receipt,command_id=command_id,scan_id=reply.scan_id,
            execution_monotonic_s=now,effective_lease_end_monotonic_s=lease,
            goal_monotonic_s=goal,yaw_convention=YAW_CONVENTION,
            operational_start_pose=start_pose.as_list(),yaw_rad=reply.yaw_rad,yaw_rate_rad_s=reply.yaw_rate_rad_s)
        self._emit("command_started",command_id=command_id,request_id=request["request_id"],execution_time_s=self.elapsed)

    def _takeoff_terminal(self, reason, boundary):
        takeoff = self.takeoff
        motion_start = self._dyn_motion_start.get(takeoff.command_id, takeoff.start_monotonic_s)
        progress = get_profile(takeoff.profile).state(max(0., boundary-motion_start))
        nominal_height = progress["height_m"]
        if self.collider is not None:
            segments = [s for s in self.segments if s.command_id == takeoff.command_id]
            if segments:
                progress["height_m"] = float(segments[-1].pose_at(min(boundary-self.epoch, segments[-1].end)).position[1]
                    - segments[0].path.start.position[1])
        self._emit("takeoff_motion_terminal", trajectory_id=takeoff.trajectory_id, command_id=takeoff.command_id,
            status=takeoff.status, reason=reason, boundary_monotonic_s=boundary,
            observed_monotonic_s=self.last_clock, executed_yaw_rad=progress["yaw_rad"],executed_height_m=progress["height_m"],profile=takeoff.profile,
            nominal_height_m=nominal_height,
            renewal_sequence=takeoff.renewal_sequence, lease_end_monotonic_s=takeoff.lease_end_monotonic_s)

    def _stop_takeoff(self, reason, now):
        takeoff = self.takeoff
        if takeoff is None or takeoff.status != "active":
            return
        self._advance(now)
        if takeoff.status != "active":
            return
        active, self.active = self.active, None
        if self.dynamics is not None:
            if reason != "superseded":   # a successor's begin_stage hands over itself
                from activebench.motion_execution import stop_now
                stop_now(self, takeoff.command_id, reason='cancel_stops')
        else:
            for segment in self.segments:
                if segment.command_id == takeoff.command_id:
                    segment.end = min(segment.end, self.elapsed)
        takeoff.status = "cancelled" if reason == "takeoff_cancel" else "superseded" if reason == "superseded" else "stopped"
        self._continuation = None
        self._action_capture_due = False
        self._takeoff_terminal(reason, self.epoch + self.elapsed)
        self._emit("command_expired", command_id=takeoff.command_id, reason=reason,
                   boundary_time_s=self.elapsed, original_valid_until_monotonic_s=active["valid_until_monotonic_s"])

    def _owner_loop_stall(self, started, ended, stages, sleep_s):
        """Journal one owner-loop iteration that exceeded OWNER_LOOP_STALL_S: stage breakdown of that
        iteration, the sleep it asked for, the 1-minute load average and missed ticks so far."""
        try:
            load = os.getloadavg()[0]
        except (OSError, AttributeError):
            load = None
        self.stall_count = getattr(self, "stall_count", 0) + 1
        self._emit("owner_loop_stall", started_s=started - self.epoch, duration_s=ended - started,
                   requested_sleep_s=sleep_s, unexplained_s=max(0., ended - started - sleep_s - sum(stages.values())),
                   stages={k: round(v, 4) for k, v in stages.items()}, load_average_1min=load,
                   missed_ticks_so_far=self.missed_ticks, stall_count=self.stall_count)

    def _takeoff_retry_allowance(self):
        """Extra takeoff starts the method declared (`takeoff_retry_v1`, validated at setup); 0 otherwise."""
        value = self.capabilities.get('takeoff_retry_v1', 0) if self.capabilities else 0
        return value if type(value) is int and value > 0 else 0

    def _takeoff_lookahead_stopped(self, takeoff):
        """lookahead_stop_v1 stopped this takeoff (braking or at rest, also after a contact cut the brake): renewing it
        would rewrite the hold and brake segments (overlap, pose jump) and delay its terminal to the profile goal."""
        return bool(takeoff is not None and self.active is not None and self.active.get('lookahead_stopped')
                    and self.active.get('command_id') == takeoff.command_id)

    def _takeoff_return(self, reply, request, receipt, created, now, takeoff_config):
        """takeoff_return {trajectory_id}: after that takeoff ended (e.g. stopped by lookahead_stop_v1 under a low
        ceiling), one C2 vertical leg back to the takeoff origin height (the first takeoff's start), so the next
        takeoff_retry_v1 profile starts at the height the first one did; a profile is relative to its start, and one
        started up in the air rises into the same ceiling again. Once per takeoff, with no command active; not a
        takeoff start. It runs as an ordinary command (command_* feedback; the collision response applies). The
        method receives no height, pose or distance (a flight controller holds its height above takeoff)."""
        takeoff, origin = self.takeoff, self._takeoff_origin
        reason = self._endpoint_capture_rejection()
        if takeoff is None or origin is None:
            reason = reason or 'takeoff_not_started'
        elif reply.trajectory_id != takeoff.trajectory_id:
            reason = reason or 'trajectory_identity_mismatch'
        elif takeoff.status == 'active' or self.active is not None:
            reason = reason or 'takeoff_return_while_moving'
        elif reply.trajectory_id in self._takeoff_returns:
            reason = reason or 'takeoff_return_already_used'
        if self.spec.collision_response == 'reject_whole_action_v1':
            reason = reason or 'takeoff_return_requires_execution_collision_response'   # no whole-leg preflight here
        if request['state_ref'] is not None:
            reason = reason or 'takeoff_requires_state_free_anchor'
        if self.delivered_anchors.get(request['anchor_id']) is None:
            reason = reason or 'takeoff_anchor_not_delivered'
        reason = reason or action_rejection(request, now=now, created_at=created, epoch=self.epoch,
            deadline=self.deadline, motion_generation=self.motion_generation, config=takeoff_config)
        delta = None if origin is None else float(origin[1] - self.pose.position[1])
        if reason is None and abs(delta) < TAKEOFF_RETURN_MIN_M:
            reason = 'takeoff_return_at_origin'
        receipt.update(takeoff_starts=self.takeoff_starts, takeoff_returns=len(self._takeoff_returns))
        if reason:
            self._emit('takeoff_control_rejected', **receipt, reason=reason)
            self._feedback('command_rejected', request, reason=reason)
            return
        command_id = 'takeoff-return-' + reply.trajectory_id
        self._takeoff_returns.append(reply.trajectory_id)
        self.command_sources[command_id] = request
        self._feedback('command_accepted', request, command_id=command_id)
        now = self._now(); self._advance(now)
        reason = (self._endpoint_capture_rejection() or ('takeoff_return_while_moving' if self.active is not None else None)
                  or action_rejection(request, now=now, created_at=created, epoch=self.epoch, deadline=self.deadline,
                                      motion_generation=self.motion_generation, config=takeoff_config))
        if reason:
            self._emit('takeoff_control_rejected', **receipt, reason=reason)
            self._feedback('command_rejected', request, command_id=command_id, reason=reason)
            return
        delta = float(origin[1] - self.pose.position[1])
        profile = TakeoffReturnProfile.for_delta(delta, self.spec.motion.speed)
        if self.dynamics is None:
            self.segments = [s for s in self.segments if s.start < self.elapsed]
            for segment in self.segments:
                segment.end = min(segment.end, self.elapsed)
        self._continuation = None; self._action_capture_due = False
        start_pose = self.pose.copy()
        self._start_stage(dict(command_id=command_id, valid_until_monotonic_s=self.deadline, capture_each=False,
                               remaining=[(TakeoffReturnPath(start_pose, profile), profile.duration_s)],
                               takeoff_return_of=reply.trajectory_id), now)
        self._emit('takeoff_return_started', **receipt, command_id=command_id, trajectory_id=reply.trajectory_id,
                   execution_monotonic_s=now, start_pose=start_pose.as_list(), origin_height_m=float(origin[1]),
                   height_change_m=delta, profile_parameters=profile.to_dict(), evaluator_only=True)
        self._emit('command_started', command_id=command_id, request_id=request['request_id'], execution_time_s=self.elapsed)

    def _takeoff_event(self, event):
        if not self.streaming or self.capabilities.get(TAKEOFF_CAPABILITY) is not True:
            raise RuntimeError("unnegotiated takeoff control")
        reply = TakeoffControlReply.from_dict(event.get("takeoff_control"))
        takeoff_config = replace(self.config, action_ttl_s=min(self.config.action_ttl_s,2.),
                              max_source_age_s=min(self.config.max_source_age_s,2.), pose_source_age_policy='bounded_v1',
                              anchor_motion_policy='stationary')
        now = self._now()
        self._advance(now)
        if self.pending is None or event.get("request_id") != self.pending["request"]["request_id"]:
            self._emit("takeoff_control_rejected", request_id=event.get("request_id"), reason="unknown_or_stale_request")
            return
        pending, self.pending = self.pending, None
        request = pending["request"]
        if event.get("request") != request:
            raise RuntimeError("worker changed frozen takeoff request")
        created = event["created_monotonic_s"]
        receipt = dict(request_id=request["request_id"], request=request, takeoff_control=reply.to_dict(),
            planning_started_monotonic_s=event.get("planning_started_monotonic_s",request["submitted_monotonic_s"]),
            created_monotonic_s=created, received_monotonic_s=event.get("received_monotonic_s",now),
            validated_monotonic_s=now, source_age_s=now-self.epoch-request["reference_time_s"],
            planning_wall_time_s=now-request["submitted_monotonic_s"])
        self.takeoff_replies.append(receipt)
        if reply.kind == "no_command":
            self._emit("takeoff_request_completed", **receipt, grants_authority=False)
            return
        if reply.kind == "takeoff_cancel":
            reason = None if self.takeoff is not None and self.takeoff.status == "active" and self.takeoff.trajectory_id == reply.trajectory_id else "takeoff_not_active"
            if reason is None:
                self._stop_takeoff("takeoff_cancel", now)
            self._emit("takeoff_cancel_accepted" if reason is None else "takeoff_control_rejected", **receipt, reason=reason)
            return
        if reply.kind == "takeoff_renew":
            takeoff = self.takeoff
            anchor = self.delivered_anchors.get(request["anchor_id"])
            record = anchor["record"] if anchor else None
            reason = self._endpoint_capture_rejection() or ("takeoff_not_active" if takeoff is None else takeoff.renewal_rejection(reply,request,record,
                now=now,created=created,epoch=self.epoch,deadline=self.deadline,
                ttl_s=takeoff_config.action_ttl_s,max_source_age_s=takeoff_config.max_source_age_s))
            if reason is None and self._takeoff_lookahead_stopped(takeoff):
                # lookahead_stop_v1: the takeoff was stopped and is braking to rest; extending it would rewrite the
                # hold and brake segments (overlap, pose jump) and delay the stop's terminal to the profile goal.
                reason = 'takeoff_stopped'
            if reason is None:
                # Validate at the actual commit clock, after the initial reader/host work.
                now = self._now(); self._advance(now)
                reason = self._endpoint_capture_rejection() or takeoff.renewal_rejection(reply,request,record,now=now,created=created,epoch=self.epoch,deadline=self.deadline,
                ttl_s=takeoff_config.action_ttl_s,max_source_age_s=takeoff_config.max_source_age_s)
            if reason is None and self._takeoff_lookahead_stopped(takeoff):
                reason = 'takeoff_stopped'   # stopped in the re-validation advance
            if reason is None:
                takeoff.renew(reply,record,created=created,deadline=self.deadline,ttl_s=takeoff_config.action_ttl_s)
                self.active["valid_until_monotonic_s"] = takeoff.lease_end_monotonic_s
                if self.dynamics is not None:
                    from activebench.motion_execution import apply_lease
                    self.active["end_monotonic_s"] = self.epoch + apply_lease(self, takeoff.command_id,
                        takeoff.lease_end_monotonic_s - self.epoch)
                else:
                    self.active["end_monotonic_s"] = min(takeoff.goal_monotonic_s,takeoff.lease_end_monotonic_s)
                    for segment in self.segments:
                        if segment.command_id == takeoff.command_id:
                            segment.end = self.active["end_monotonic_s"]-self.epoch
            self._emit("takeoff_lease_accepted" if reason is None else "takeoff_lease_rejected", **receipt,
                reason=reason, accepted_monotonic_s=now if reason is None else None,
                effective_lease_end_monotonic_s=takeoff.lease_end_monotonic_s if takeoff else None,
                takeoff_start_monotonic_s=takeoff.start_monotonic_s if takeoff else None,
                renewal_sequence=reply.sequence)
            return
        if reply.kind == "takeoff_return":
            self._takeoff_return(reply, request, receipt, created, now, takeoff_config)
            return
        if self._periodic_endpoint_pending():
            self._emit('takeoff_control_rejected',**receipt,reason=self._endpoint_capture_rejection())
            self._feedback('command_rejected',request,reason=self._endpoint_capture_rejection())
            return
        # One started takeoff per episode, unless the method declared `takeoff_retry_v1: N` (streaming,
        # continuous takeoff control): then up to N further starts are admitted, each only after the
        # previous takeoff reached a terminal state (completed, stopped, cancelled or superseded) and
        # with no other command active. Declared and counted (takeoff_starts in every takeoff receipt);
        # the extra strokes run on the shared acquisition clock like any other command.
        retries = self._takeoff_retry_allowance()
        previous_terminal = self.takeoff is not None and self.takeoff.status != "active" and self.active is None
        reason = None
        if self.takeoff_attempted and not (retries > 0 and previous_terminal and self.takeoff_starts <= retries):
            reason = ("takeoff_retry_allowance_exhausted" if retries > 0 and previous_terminal
                      else "takeoff_start_already_attempted")
        receipt.update(takeoff_starts=self.takeoff_starts, takeoff_retry_allowance=retries)
        self.takeoff_attempted = True
        if self.config.scheduling != "overlap":
            reason = reason or "takeoff_requires_overlap_scheduling"
        profile=get_profile(reply.profile)
        if self.spec.motion.yaw_rate+1e-12 < profile.peak_yaw_rate or self.spec.motion.speed+1e-12 < profile.peak_vertical_speed:
            reason = reason or "takeoff_motion_limits_incompatible"
        reason = reason or _takeoff_pitch_rejection(profile,self.pose.pitch,self.spec.motion)
        if self.dynamics is not None:
            from activebench.motion_dynamics import profile_rejection
            reason = reason or profile_rejection(profile, self.dynamics)
        reason = reason or action_rejection(request,now=now,created_at=created,epoch=self.epoch,
            deadline=self.deadline,motion_generation=self.motion_generation,config=takeoff_config)
        if request["state_ref"] is not None:
            reason = reason or "takeoff_requires_state_free_anchor"
        anchor = self.delivered_anchors.get(request["anchor_id"])
        if anchor is None:
            reason = reason or "takeoff_anchor_not_delivered"
        elif (anchor["anchor"].measurement_time_s != request["reference_time_s"] or
                anchor["anchor"].motion_generation != request["motion_generation"]):
            reason = reason or "takeoff_anchor_mismatch"
        if reason:
            self._emit("takeoff_control_rejected", **receipt, reason=reason)
            self._feedback("command_rejected",request,reason=reason)
            return
        command_id = "takeoff-command-" + reply.trajectory_id
        if getattr(self.spec, 'collision_response', 'prefix_cutoff_v1') == 'reject_whole_action_v1':
            from activebench.collision_motion import (preflight_proposal, preflight_schedule_rejection,
                                                      preflight_static_refusal)
            tested_pose = self.pose.as_list()
            blocked = preflight_proposal(self, command_id, [(TakeoffPath(self.pose,reply.profile), profile.duration_s)], kind='takeoff',
                latest_start_monotonic_s=min(created+takeoff_config.action_ttl_s,self.deadline))
            now = self._now()
            self._advance(now)
            reason = action_rejection(request, now=now, created_at=created, epoch=self.epoch,
                deadline=self.deadline, motion_generation=self.motion_generation, config=takeoff_config)
            reason = reason or preflight_static_refusal(self, command_id)
            reason = reason or preflight_schedule_rejection(self, command_id, now)
            if blocked:
                reason = reason or 'collision_proposal_refused'
            if self.spec.collision_response == 'reject_whole_action_v1' and self.pose.as_list() != tested_pose:
                reason = reason or 'collision_preflight_start_changed'
            if reason:
                if reason in ('collision_proposal_refused', 'preflight_schedule_expired'):
                    # Refused whole before it started: not an attempt, so a method may
                    # request the same or a different (e.g. smaller) takeoff profile once.
                    self.takeoff_attempted = False
                self._emit('takeoff_control_rejected', **receipt, reason=reason)
                self._feedback('command_rejected', request, command_id=command_id, reason=reason)
                return
        self.command_sources[command_id] = request
        self._feedback("command_accepted",request,command_id=command_id)
        now=self._now();self._advance(now)
        reason=self._endpoint_capture_rejection() or action_rejection(request,now=now,created_at=created,epoch=self.epoch,
            deadline=self.deadline,motion_generation=self.motion_generation,config=takeoff_config)
        if reason:
            self._emit("takeoff_control_rejected",**receipt,reason=reason)
            self._feedback("command_rejected",request,command_id=command_id,reason=reason)
            return
        if getattr(self.spec, 'collision_response', 'prefix_cutoff_v1') == 'reject_whole_action_v1':
            reason = preflight_schedule_rejection(self, command_id, now)
            if reason:
                self.takeoff_attempted = False  # expired before it started, as above
                self._emit('takeoff_control_rejected', **receipt, reason=reason)
                self._feedback('command_rejected', request, command_id=command_id, reason=reason)
                return
        if (getattr(self.spec, 'collision_response', 'prefix_cutoff_v1') == 'reject_whole_action_v1'
                and self.pose.as_list() != tested_pose):
            self._emit('takeoff_control_rejected', **receipt, reason='collision_preflight_start_changed')
            self._feedback('command_rejected', request, command_id=command_id, reason='collision_preflight_start_changed')
            return
        reason = _takeoff_pitch_rejection(profile,self.pose.pitch,self.spec.motion)
        if reason:
            self._emit('takeoff_control_rejected',**receipt,reason=reason)
            self._feedback('command_rejected',request,command_id=command_id,reason=reason)
            return
        # A start supersedes the previous ordinary command, never adds a sector endpoint.
        if self.scan is not None and self.scan.status == "active":
            self._stop_scan("superseded", now)
        if self._periodic_endpoint_pending():
            self._emit('takeoff_control_rejected',**receipt,reason=self._endpoint_capture_rejection())
            self._feedback('command_rejected',request,command_id=command_id,reason=self._endpoint_capture_rejection())
            return
        if self.active is not None:
            previous,self.active=self.active,None
            self._emit("command_expired",command_id=previous["command_id"],reason="superseded")
        if self.dynamics is None:
            self.segments=[s for s in self.segments if s.start < self.elapsed]
            for segment in self.segments: segment.end=min(segment.end,self.elapsed)
        self._continuation=None;self._action_capture_due=False
        lease=min(created+takeoff_config.action_ttl_s,self.deadline)
        duration=profile.duration_s
        self.takeoff_starts += 1
        start_pose, goal, motion_start, end = self.pose, now+duration, None, min(now+duration,lease)
        if self.dynamics is not None:
            # tau (and a brake to rest when moving), then the profile at its nominal clock from the rest pose; the
            # lease tail stops (profile_stop) after lease end + tau. The authority keeps the commit time (lineage).
            from activebench.motion_execution import begin_profile
            profile_id = reply.profile
            planned = begin_profile(self, command_id, lambda pose: (TakeoffPath(pose, profile_id), 'profile'), duration,
                                    lease - self.epoch)
            start_pose, goal = planned['start_pose'], self.epoch + planned['goal_s']
            motion_start, end = self.epoch + planned['start_s'], self.epoch + planned['end_s']
            self._dyn_motion_start[command_id] = motion_start
        self.takeoff=TakeoffAuthority(reply.trajectory_id,reply.profile,command_id,now,goal,lease,anchor["sequence"])
        if self._takeoff_origin is None:
            self._takeoff_origin = start_pose.position.copy()
        if self.dynamics is None:
            self.segments.append(_Segment(self.elapsed,min(now+duration,lease)-self.epoch,duration,TakeoffPath(self.pose,reply.profile),command_id))
        self.active=dict(command_id=command_id,trajectory_id=reply.trajectory_id,valid_until_monotonic_s=lease,
            nominal_end_monotonic_s=goal,end_monotonic_s=end,remaining=[],capture_each=False)
        if motion_start is not None:
            self.active['motion_start_monotonic_s'] = motion_start
        self._emit("takeoff_started",**receipt,command_id=command_id,trajectory_id=reply.trajectory_id,
            execution_monotonic_s=now,effective_lease_end_monotonic_s=lease,
            goal_monotonic_s=goal,yaw_convention=YAW_CONVENTION,
            operational_start_pose=start_pose.as_list(),profile=reply.profile,profile_parameters=profile.to_dict(),
            **({} if motion_start is None else dict(motion_start_monotonic_s=motion_start)))
        self._emit("command_started",command_id=command_id,request_id=request["request_id"],execution_time_s=self.elapsed)

    def _stream_event(self, event):
        kind = event["type"]
        if kind == "sensor_ack":
            sequence = event.get("sequence")
            record = self.sensor_catalog.get(sequence)
            if (record is None or sequence != self.last_sensor_ack + 1 or
                    event.get("packet_id") != record["packet_id"] or event.get("ack_scope") != "method_input_queue"):
                raise RuntimeError("invalid or reordered method sensor acknowledgment")
            packet = record["packet"]
            self.last_sensor_ack = sequence
            self.delivered_anchors[packet.controller_anchor_id] = {
                "anchor": PlanningAnchor(packet.controller_anchor_id, packet.measurement_time_s, packet.motion_generation),
                "sequence": sequence, "availability_monotonic_s": packet.availability_monotonic_s,
                "ack_received_monotonic_s": event["received_monotonic_s"], "record": record}
            self._emit("sensor_method_acknowledged", sequence=sequence, packet_id=record["packet_id"],
                       received_monotonic_s=event["received_monotonic_s"], ack_scope="method_input_queue")
        elif kind == "state":
            if event.get("payload_validated") is not True or not isinstance(event.get("validated_payload_path"), str):
                raise RuntimeError("state manifest was not validated by transport reader")
            available = self._now()
            if event.get("received_monotonic_s", float("inf")) > available:
                raise RuntimeError("state transport receipt is in the host future")
            publication, path = validate_state_publication(event["publication"], epoch=self.epoch,
                received_monotonic_s=event["received_monotonic_s"], delivered_anchors=self.delivered_anchors,
                highest_revision=self.highest_revision, highest_consumed_sequence=self.highest_consumed,
                payload_root=self.out_dir / "method", used_payload_paths=self.used_payload_paths,
                max_payload_bytes=self.config.max_pending_bytes, validated_payload_path=event.get("validated_payload_path"))
            self.highest_revision = publication.state_ref.revision
            self.highest_consumed = publication.consumed_sensor_sequence
            self.used_payload_paths.add(path)
            available = self._now()
            eligible = available < self.deadline and event["received_monotonic_s"] < self.deadline
            if eligible:
                self.highest_eligible_consumed = publication.consumed_sensor_sequence
            if publication.ready_for_planning and eligible:
                self.latest_state = publication
            consumed = sum(r["packet"].sequence <= self.highest_consumed for r in self.queue.items())
            self.queue.consume(consumed)
            row = dict(publication.to_dict(), received_monotonic_s=event["received_monotonic_s"],
                       host_available_monotonic_s=available, eligible_online=eligible)
            self.state_publications.append(row)
            self._emit("state_validated" if eligible else "state_late_deadline", **row, queue_items=len(self.queue))
            if self.state_selector is not None and publication.ready_for_planning and eligible:
                events = self.state_selector.prune(**self._selection_context(available))
                events.extend(self.state_selector.admit(publication))
                self._selection_events(events, available, phase="admission")
        elif kind == "control_ack":
            expected = self.control_pending
            if expected is None or event.get("control_id") != expected["control_id"]:
                self._emit("compute_ack_rejected", control_id=event.get("control_id"), reason="unknown_or_stale_control")
                return
            enabled = expected["compute_enabled"]
            if event.get("compute_enabled") is not enabled or (not enabled and event.get("quiescent") is not True):
                raise RuntimeError("compute pause acknowledgment is not quiescent")
            self.control_pending = None
            self.compute_enabled = enabled
            self._emit("compute_control_acknowledged", control_id=expected["control_id"], compute_enabled=enabled,
                       quiescent=event.get("quiescent"), time_s=self.elapsed,
                       received_monotonic_s=event["received_monotonic_s"], observed_monotonic_s=self._now())
            if not enabled and self.proposal is not None:
                proposal, self.proposal = self.proposal, None
                reason, actual = self._commit(proposal["action"], proposal["envelope"], proposal["request"], self._now())
                row = proposal["row"]
                row["execution_time_s"] = actual - self.epoch if reason is None else None
                row["discarded"], row["discard_reason"] = reason is not None, reason
                row["quiescence_wait_wall_s"] = actual - proposal["pause_started"]
                if reason:
                    row["resolved_action"] = None
                    self._feedback("command_rejected", proposal["request"], command_id=proposal["envelope"].command_id, reason=reason)
                    self._resume_compute()
        elif kind in {"episode_ack", "feedback_ack", "end_of_input_ack"}:
            self._emit("method_" + kind, **{k: v for k, v in event.items() if k != "type"})
        else:
            raise RuntimeError("unsupported streaming event: %s" % kind)

    def _events(self, now):
        events = self.transport.poll_events()
        for event in events:
            if event.get("type") == "error":
                raise RuntimeError("method transport error: %s" % event.get("message"))
        for event in events:
            kind = event.get("type")
            if kind == 'native_snapshot':
                record = dict(event['validation'], host_observed_monotonic_s=self._now())
                self.native_publications.append(record)
                self._emit('native_snapshot', **record)
                continue
            if kind == 'input_consumed':
                record = dict(event['receipt'], host_observed_monotonic_s=self._now(),
                    received_monotonic_s=event['received_monotonic_s'])
                self.input_consumption.append(record)
                self._emit('method_input_consumed', **record)
                continue
            if kind == "query":
                self._query(event)
                continue
            if kind == "closed":
                raise RuntimeError("method worker closed during acquisition")
            if kind == "takeoff_control":
                self._takeoff_event(event)
                continue
            if kind == "scan_control":
                self._scan_event(event)
                continue
            if self.streaming and kind != "action":
                self._stream_event(event)
                continue
            if kind != "action":
                raise RuntimeError("unsupported G1a event: %s" % kind)
            received = self._now()
            self._advance(received)
            if self.pending is None or event.get("request_id") != self.pending["request"]["request_id"]:
                self._emit("action_rejected", request_id=event.get("request_id"), reason="unknown_or_stale_request")
                continue
            pending, self.pending = self.pending, None
            request = pending["request"]
            if event.get("request") is not None and event["request"] != request:
                raise RuntimeError("worker changed frozen request reference")
            if "created_monotonic_s" not in event:
                raise RuntimeError("action event has no completion-based created timestamp")
            created = event["created_monotonic_s"]
            reason = action_rejection(request, now=received, created_at=created, epoch=self.epoch,
                deadline=self.deadline, motion_generation=self.motion_generation, config=self.config)
            raw = AgentAction.from_dict(event["action"])
            resolved = None if reason else resolve_action_frame(raw, pending["pose"])
            row = {"step": self.requests - 1, "request_id": request["request_id"],
                   "time": min(received - self.epoch, self.spec.max_sim_time),
                   "snapshot_time_s": request["reference_time_s"], "source_state_kind": "estimated_state" if request["state_ref"] else "input_reference_only",
                   "state_ref": request["state_ref"],
                   "planning_wall_time_s": received - request["submitted_monotonic_s"],
                   "created_monotonic_s": created, "received_monotonic_s": received,
                   "submission_time_s": received - self.epoch,
                   "action_age_at_submission_s": received - self.epoch - request["reference_time_s"],
                   "raw_action": raw.to_dict(), "resolved_action": resolved.to_dict() if resolved else None,
                   "discarded": reason is not None, "discard_reason": reason,
                   "agent_diagnostics": event.get("diagnostics")}
            row['input_consumption'] = event.get('input_consumption')
            # Motion between the anchor frame and admission (evaluator-only geometry).
            row["anchor_motion_policy"] = self.config.anchor_motion_policy
            row["anchor_motion_generations"] = self.motion_generation - request["motion_generation"]
            row["anchor_displacement_m_evaluator_only"] = float(np.linalg.norm(
                np.asarray(self.pose.position) - np.asarray(pending["pose"].position)))
            row["anchor_yaw_change_rad_evaluator_only"] = float(abs(
                (self.pose.yaw - pending["pose"].yaw + np.pi) % (2 * np.pi) - np.pi))
            planning_started = event.get("planning_started_monotonic_s", request["submitted_monotonic_s"])
            row["planning_started_monotonic_s"] = planning_started
            row["planning_anchor_age_at_start_s"] = planning_started - self.epoch - request["reference_time_s"]
            row["estimated_source_age_at_start_s"] = (planning_started - self.epoch - request["state_ref"]["source_watermark_s"]
                if request["state_ref"] else None)
            row["state_host_available_monotonic_s"] = next((s["host_available_monotonic_s"] for s in self.state_publications
                if request["state_ref"] and s["state_ref"]["revision"] == request["state_ref"]["revision"]), None)
            self.actions.append(row)
            if self.legacy_endpoint:
                ledger = self.endpoint_tokens[-1]
                ledger["status"] = "request_completed"
                ledger["request_completed_monotonic_s"] = received
                self._emit("request_completed", token_id=ledger["token"]["token_id"], request_id=request["request_id"],
                           received_monotonic_s=received, created_monotonic_s=created)
            if reason:
                self._emit("action_rejected", request_id=request["request_id"], reason=reason)
                if self.streaming:
                    self._feedback("command_rejected", request, reason=reason)
                self._legacy_fail("action_rejected", rejection_reason=reason, raw_action=raw.to_dict())
            elif raw.kind == ActionKind.CONTINUE and self.streaming:
                self._emit("action_continued", request_id=request["request_id"],
                           active_command_id=None if self.active is None else self.active["command_id"])
            elif raw.kind == ActionKind.DONE:
                self.termination = "agent_done"
                self._emit("done_accepted", request_id=request["request_id"], time_s=self.elapsed)
            else:
                envelope = ActionEnvelope(request["request_id"], "command-%d" % (self.requests - 1),
                    request["anchor_id"], request["reference_time_s"], created,
                    min(created + self.config.action_ttl_s, self.deadline), json.dumps(resolved.to_dict(), allow_nan=False),
                    StateRef.from_dict(request["state_ref"]) if request["state_ref"] else None)
                row["envelope"] = envelope.to_dict()
                if self.legacy_endpoint:
                    self.endpoint_cycle["command_id"] = envelope.command_id
                if self.streaming and self.config.scheduling == "serial_wait":
                    self.proposal = {"action": resolved, "envelope": envelope, "request": request,
                                     "row": row, "pause_started": received}
                    self._control(False)
                    continue
                reason, actual = self._commit(resolved, envelope, request, received)
                row["execution_time_s"] = actual - self.epoch if reason is None else None
                row["discarded"], row["discard_reason"] = reason is not None, reason
                if reason:
                    row["resolved_action"] = None
                    self._emit("action_rejected", request_id=request["request_id"], reason=reason)
                    if self.streaming:
                        self._feedback("command_rejected", request, command_id=envelope.command_id, reason=reason)
                    if reason not in {"collision_proposal_refused", "preflight_schedule_expired"}:
                        self._legacy_fail("action_rejected", rejection_reason=reason, raw_action=raw.to_dict())

        if self.streaming:
            self._flush_streaming_sensors()

    def run(self, transport):
        self.transport = transport
        if getattr(self.config, 'storage_writer_timing_max_events', 0) > 0:
            enable = getattr(transport, 'enable_sensor_admission_diagnostics', None)
            if callable(enable):
                enable(True)
        self.stage = "initialize_and_preflight"
        setup_started = self._now()
        self.transport_setup_started = setup_started
        self._prepare_collision()
        receiver_setup = {}
        self._embodiment_limits = embodiment_limits(self.spec.motion,
            collision_config=(self.spec.collision_config if self.spec.collision == 'swept3d_v1'
                              and self.config.embodiment_policy != 'disabled' else None),
            dynamics=self.dynamics)
        if self.config.embodiment_policy != 'disabled':
            receiver_setup = dict(embodiment=self._embodiment_limits,
                                  embodiment_policy=self.config.embodiment_policy)
        initialized = transport.initialize(seed=self.spec.seed, task=self.spec.task,
            timeout_s=self.config.setup_timeout_s, input_mode=self.spec.input_mode, **receiver_setup)
        if receiver_setup:
            from activebench.embodiment_receivers import validate_receipt
            validate_receipt(initialized.get('embodiment_receipt'), transport.agent_name,
                             self._embodiment_limits, self.config.embodiment_policy)
        self.info = MethodInfo(**initialized["info"])
        capabilities = self.capabilities = dict(initialized.get("capabilities", {}))
        self.streaming = capabilities.get("execution") == "streaming"
        if 'periodic_endpoint_capture_v1' in capabilities and (
                not self.streaming or capabilities['periodic_endpoint_capture_v1'] is not True):
            raise ValueError('periodic endpoint capture requires an explicit streaming true capability')
        self.periodic_endpoint_capture = capabilities.get('periodic_endpoint_capture_v1') is True
        if 'takeoff_retry_v1' in capabilities:
            retries = capabilities['takeoff_retry_v1']
            if (not self.streaming or capabilities.get(TAKEOFF_CAPABILITY) is not True or type(retries) is not int
                    or not 0 <= retries <= 10):
                raise ValueError('takeoff_retry_v1 requires streaming continuous takeoff control and an integer 0..10')
        if capabilities.get("execution") not in {"legacy_blocking", "streaming"}:
            raise ValueError("unsupported runtime execution capability")
        if not self.streaming:
            source = "method_hook" if "legacy_observation_contract" in capabilities else "conservative_default"
            contract = capabilities.setdefault("legacy_observation_contract", "completed_action_endpoint_v1")
            capabilities.setdefault("legacy_observation_contract_source", source)
            if not isinstance(contract, str) or contract not in {"completed_action_endpoint_v1", "latest_periodic_v1"}:
                raise ValueError("unsupported legacy_observation_contract")
            self.legacy_endpoint = contract == "completed_action_endpoint_v1"
        initialized["capabilities"] = capabilities
        if self.streaming and (capabilities.get("streaming_api") != "activebench_streaming_v1" or
                capabilities.get("action_feedback") is not True or capabilities.get("compute_control") is not True or
                not isinstance(capabilities.get("plan_without_state"), bool)):
            raise ValueError("unsupported streaming lifecycle capability")
        if self.streaming and (not isinstance(getattr(transport, "episode_id", None), str) or
                any(not callable(getattr(transport, name, None)) for name in
                    ("begin_episode", "publish_sensor", "submit_feedback", "set_compute_enabled", "end_input"))):
            raise ValueError("streaming transport requires the complete lifecycle interface")
        if self.info.action_space == "uav_macro":
            raise ValueError("G1a does not implement faithful uav_macro provisioning")
        if self.info.needs_imu and self.imu is None:
            raise ValueError("method requests IMU but calibrated IMU is absent")
        if self.info.emits_decision_diagnostics and not capabilities.get("bundled_diagnostics"):
            raise ValueError("method diagnostics require bundled_diagnostics capability")
        if self.config.require_native_deadline_map and not capabilities.get('native_export'):
            raise ValueError("method/transport has no qualified immutable native deadline-map provider")
        supported = {"candidate_depth", "static_mesh_segment", "gleam_depth_ring", "gleam_collision_depth"}
        if set(self.info.required_services) - supported:
            raise ValueError("unsupported declared scene services")
        if "static_mesh_segment" in self.info.required_services:
            from activebench.runner import static_segment_source
            if static_segment_source(self.spec.scene.habitat.scene_path) == "static_collision_proxy_gt":
                # A GS-only stage has no triangle mesh: the declared service is answered from the proxy below.
                if self.collider is None:
                    raise ValueError("static_mesh_segment on a GS-only stage requires the qualified swept3d_v1 "
                                     "collision proxy")
                self._collision_setup["method_access"] = (
                    "declared static_mesh_segment service only: zero-radius static segment hits from this proxy "
                    "(entries into occupied or unknown cells, or leaving its box; no body radius); "
                    "contact geometry otherwise evaluator-only")
        if self.spec.collision == "navmesh":
            self.sim.set_navigation_anchor(self.pose.position)
        if self.config.capture_persistence_policy in ('causal_required_async_eval_v1','causal_required_async_sensor_v1'):
            self.stage = "prepare_evaluator_writer"
            from activebench.realtime_eval_writer import EvalWriter
            evaluator_options = ({'io_workers': self.config.evaluator_writer_io_workers}
                                 if self.config.evaluator_writer_io_workers != 1 else {})
            if self.config.storage_writer_timing_max_events:
                evaluator_options['storage_timing_max_events'] = self.config.storage_writer_timing_max_events
            self._eval_writer = EvalWriter(self.out_dir,
                max_jobs=self.config.evaluator_writer_max_jobs, max_bytes=self.config.evaluator_writer_max_bytes,
                setup_deadline_monotonic_s=setup_started+self.config.setup_timeout_s, **evaluator_options)
            self._eval_writer_setup = self._eval_writer.receipt()
        if self.config.capture_persistence_policy == 'causal_required_async_sensor_v1':
            from activebench.realtime_eval_writer import RequiredSensorWriter
            self.stage = 'prepare_required_sensor_writer'
            sensor_options = ({'storage_timing_max_events': self.config.storage_writer_timing_max_events}
                              if self.config.storage_writer_timing_max_events else {})
            self._sensor_writer = RequiredSensorWriter(self.out_dir,
                max_jobs=self.config.sensor_writer_max_jobs,max_bytes=self.config.sensor_writer_max_bytes,
                io_workers=self.config.sensor_writer_io_workers,
                setup_deadline_monotonic_s=setup_started+self.config.setup_timeout_s, **sensor_options)
            self._sensor_writer_setup=self._sensor_writer.receipt()
        # Owner GC policy (opt-in via ACTIVEBENCH_OWNER_GC_POLICY, activebench.owner_gc):
        # any setup-time collection/freeze happens before the epoch, outside the budget.
        from activebench.owner_gc import OwnerGc
        self._owner_gc = OwnerGc()
        self._owner_gc.begin()
        self.epoch = self._now()
        self.deadline = self.epoch + self.spec.max_sim_time
        self._emit("ready", epoch_monotonic_s=self.epoch, deadline_monotonic_s=self.deadline,
                   setup_wall_s=self.epoch - setup_started)
        if self.streaming:
            contract = self._input_contract()
            calibrations = {"calibrated-imu-v1" if self.imu else "camera-v1": {
                "camera_intrinsics": {k: getattr(self.sim.intrinsics, k) for k in ("width", "height", "fx", "fy", "cx", "cy")}
                    if contract["intrinsics"] != "withheld" else None,
                "imu_calibration": self.imu.calibration() if self.imu and self.info.needs_imu else None}}
            self.transport.begin_episode({"protocol": PROTOCOL, "epoch_monotonic_s": self.epoch,
                "deadline_monotonic_s": self.deadline, "input_contract": contract, "calibrations": calibrations,
                "embodiment": self._embodiment_limits})
            self._emit("episode_context_submitted", time_s=self._now() - self.epoch, input_contract=contract)
        next_rgb = next_decision = 0.
        next_rgb_tick = 0
        warmup = 2. / self.config.imu_hz if self.imu is not None else 0.
        self.legacy_warmup = warmup
        self.stage = "acquisition"
        # Owner-loop stall receipts (2026-11-04): an iteration longer than OWNER_LOOP_STALL_S is journaled
        # with its stage breakdown (writer drains, actor advance, events, capture, decision, sleep), the
        # 1-minute load average and the configured sleep, so a frozen world (missed ticks) can be
        # attributed from the receipts instead of guessed. Nothing else changes.
        stall_t0 = self._now()
        stall_stages = {}
        stall_sleep = 0.
        try:
            while self.termination is None:
                loop_now = self._now()
                if loop_now - stall_t0 > OWNER_LOOP_STALL_S:
                    self._owner_loop_stall(stall_t0, loop_now, stall_stages, stall_sleep)
                stall_t0, stall_stages, stall_sleep = loop_now, {}, 0.
                self._drain_required_writer()
                stall_stages["required_writer_drain"] = self._now() - loop_now
                if self._eval_writer is not None:
                    self._drain_eval_writer()
                    stall_stages["eval_writer_drain"] = self._now() - loop_now - stall_stages["required_writer_drain"]
                now = self._now()
                self._advance(now)
                stall_stages["advance_1"] = self._now() - now
                if self.termination is not None and now < self.deadline:
                    break
                if now >= self.deadline:
                    self._events(now)
                    if self.failure is None:
                        self.termination = "max_sim_time"
                    break
                stage_t = self._now()
                self._events(now)
                stall_stages["events"] = self._now() - stage_t
                if self.termination:
                    break
                now = self._now()
                self._advance(now)
                stall_stages["advance_2"] = self._now() - now
                if now >= self.deadline:
                    continue
                captured = False
                stage_t = self._now()
                if now >= self.epoch + next_rgb:
                    missed = max(0, int(np.floor((self.elapsed - next_rgb + 1e-12) * self.config.rgb_hz)))
                    if missed:
                        self._emit("sensor_ticks_missed", first_tick_s=next_rgb, count=missed)
                        self.missed_ticks += missed
                        if self.periodic_endpoint_capture:
                            next_rgb_tick += missed
                            next_rgb = next_rgb_tick / self.config.rgb_hz
                        else:
                            next_rgb += missed / self.config.rgb_hz
                    if not self.periodic_endpoint_capture or next_rgb < self.spec.max_sim_time:
                        captured = self._capture(next_rgb, now, capture_reason="periodic_rgb_and_action_arrival" if self._action_capture_due else "periodic_rgb")
                        if self.periodic_endpoint_capture:
                            next_rgb_tick += 1
                            next_rgb = next_rgb_tick / self.config.rgb_hz
                        else:
                            next_rgb += 1. / self.config.rgb_hz
                if (self._action_capture_due and not captured and not self.periodic_endpoint_capture
                        and self._required_endpoint_sequence is None):
                    self._capture(self.elapsed, self._now(), capture_reason="action_arrival")
                if self._action_capture_due and self._required_endpoint_sequence is None:
                    if not self.periodic_endpoint_capture or self._eligible_periodic_endpoint_capture():
                        self._resume_after_capture()
                        self._action_capture_due = False
                stall_stages["capture"] = self._now() - stage_t
                now = self._now()
                self._advance(now)
                stall_stages["advance_3"] = self._now() - now
                if now >= self.deadline:
                    continue
                stage_t = self._now()
                if now >= self.epoch + next_decision:
                    opportunity = next_decision
                    interval = 1. / self.config.decision_hz
                    next_decision = max(opportunity + interval, (np.floor(self.elapsed * self.config.decision_hz) + 1) * interval)
                    if self.epoch + next_decision <= now:
                        next_decision += interval
                    blocked = (self.pending is not None or self.proposal is not None or self.control_pending is not None or self.elapsed < warmup or
                               ((self.config.scheduling == "serial_wait" or self.legacy_endpoint) and
                                (self.active is not None or self._continuation is not None)))
                    if not blocked and self.requests < self.spec.max_captures:
                        submitted = self._submit(now)
                        if not submitted:
                            self._emit("decision_opportunity_missed", nominal_time_s=opportunity, reason="no_new_rgb")
                    else:
                        self._emit("decision_opportunity_missed", nominal_time_s=opportunity, reason="busy_or_warmup_or_request_cap")
                if (self.requests >= self.spec.max_captures and self.pending is None and self.active is None
                        and self._continuation is None and self.proposal is None and not self._action_capture_due):
                    self.termination = "max_captures"
                    break
                future = min(self.deadline, self.epoch + next_rgb, self.epoch + next_decision,
                             now + 1. / self.config.control_hz)
                if self.active is not None:
                    future = min(future, self.active["end_monotonic_s"])
                stall_stages["decision"] = self._now() - stage_t
                duration = max(0., future - self._now())
                if duration:
                    stall_sleep = duration
                    self.sleep(duration)
        except Exception as exc:
            self.failure = {"type": type(exc).__name__, "message": str(exc)}
            self.termination = "runtime_error"
        # Clock/controller errors and cleanup failures must still leave a
        # failed receipt and invoke bounded owned-process cleanup.
        try:
            stopped_at = self._now()
            self._advance(stopped_at)
        except Exception as exc:
            stopped_at = self.last_clock
            self.failure = self.failure or {"type": type(exc).__name__, "message": str(exc)}
            self.termination = "runtime_error"
        owner_gc = getattr(self, "_owner_gc", None)
        if owner_gc is not None:
            try:
                owner_gc.end()
            except Exception as exc:
                cleanup_errors_gc = "owner gc restore: %s: %s" % (type(exc).__name__, exc)
                self.failure = self.failure or {"type": type(exc).__name__, "message": cleanup_errors_gc}
        if self.scan is not None and self.scan.status == "active":
            try:
                self._stop_scan(self.termination or "runtime_shutdown", stopped_at)
            except Exception as exc:
                self.failure = self.failure or {"type": type(exc).__name__, "message": str(exc)}
        if self.takeoff is not None and self.takeoff.status == "active":
            try:
                self._stop_takeoff(self.termination or "runtime_shutdown", stopped_at)
            except Exception as exc:
                self.failure = self.failure or {"type": type(exc).__name__, "message": str(exc)}
        if self.pending is not None:
            self._emit("decision_censored", request_id=self.pending["request"]["request_id"],
                       reference_time_s=self.pending["request"]["reference_time_s"],
                       submitted_monotonic_s=self.pending["request"]["submitted_monotonic_s"],
                       reason=self.termination, deadline_loss=self.termination == "max_sim_time")
        if self.legacy_endpoint:
            if self.endpoint_tokens and self.endpoint_tokens[-1]["status"] == "submitted":
                ledger = self.endpoint_tokens[-1]
                ledger["status"] = "request_censored" if self.termination == "max_sim_time" else "request_failed"
                self._emit(ledger["status"], token_id=ledger["token"]["token_id"], request_id=ledger["request_id"],
                           reason=self.termination, deadline_loss=self.termination == "max_sim_time")
            if self.endpoint_cycle is not None and self.termination == "max_sim_time" and not self._legacy_deadline_recorded:
                self._legacy_deadline_recorded = True
                self._emit("legacy_cycle_censored", cycle=self.endpoint_cycle, reason="episode_deadline", deadline_loss=True)
            if self.endpoint_token is not None:
                self._emit("endpoint_token_unused", token_id=self.endpoint_token["token_id"], reason=self.termination)
        cleanup_errors = []
        if self._periodic_endpoint_pending() and not self._eligible_periodic_endpoint_capture():
            endpoint=self._continuation
            self._emit('endpoint_capture_censored',command_id=self._continuation['command_id'],
                physical_goal_monotonic_s=self._continuation.get('end_monotonic_s',self._continuation['nominal_end_monotonic_s']),
                reason='acquisition_deadline' if stopped_at>=self.deadline else self.termination,
                original_valid_until_monotonic_s=self._continuation['valid_until_monotonic_s'],
                observation_scope='no eligible post-endpoint periodic RGB before acquisition stopped')
            if endpoint.get('terminal_sent') is True:
                # Startup already reported its physical terminal. Missing the
                # subsequent image is not a second command expiration.
                kind='scan' if endpoint.get('scan_id') is not None else 'takeoff'
                identity={'scan_id':endpoint['scan_id']} if kind=='scan' else {'trajectory_id':endpoint['trajectory_id']}
                self._emit(kind+'_terminal_capture_unavailable',command_id=endpoint['command_id'],**identity,
                    observed_monotonic_s=stopped_at,
                    physical_goal_monotonic_s=endpoint.get('end_monotonic_s',endpoint['nominal_end_monotonic_s']),
                    reason='episode_deadline' if stopped_at>=self.deadline else self.termination)
                self._continuation=None
                self._action_capture_due=False
        if self.proposal is not None:
            proposal, self.proposal = self.proposal, None
            proposal["row"]["discarded"] = True
            proposal["row"]["discard_reason"] = "deadline_before_quiescence" if self.termination == "max_sim_time" else self.termination
            self._emit("action_censored", request_id=proposal["request"]["request_id"], reason=proposal["row"]["discard_reason"],
                       deadline_loss=self.termination == "max_sim_time")
            try:
                self._feedback("command_rejected", proposal["request"], command_id=proposal["envelope"].command_id,
                               reason=proposal["row"]["discard_reason"])
            except Exception as exc:
                cleanup_errors.append("proposal rejection feedback: %s: %s" % (type(exc).__name__, exc))
        if self.streaming and self._continuation is not None and self._continuation.get("terminal_sent") is True:
            try:
                self._resume_after_capture()
            except Exception as exc:
                cleanup_errors.append("completed scan capture receipt: %s: %s" % (type(exc).__name__, exc))
        if self.streaming and self._continuation is not None and stopped_at >= self._continuation["valid_until_monotonic_s"]:
            try:
                self._emit("command_expired", command_id=self._continuation["command_id"], reason="deadline_before_waypoint_capture")
            except Exception as exc:
                cleanup_errors.append("continuation expiration feedback: %s: %s" % (type(exc).__name__, exc))
            self._continuation = None
        if self.streaming:
            try:
                unsent=[record['packet'].sequence for record in self.queue.items()
                    if record['packet'].sequence > self._last_sensor_submitted]
                if unsent:
                    self._emit('sensor_transport_pending_censored',count=len(unsent),
                        first_sequence=unsent[0],last_sequence=unsent[-1],reason=self.termination,
                        delivery_scope='retained_host_fifo_never_submitted_not_method_consumed')
                if self.termination == "max_sim_time" and stopped_at >= self.deadline:
                    # Deadline cancellation is an abort, not a graceful EOS:
                    # the transport may have censored an admitted sensor tail.
                    # The existing cancel/close path owns bounded teardown;
                    # neither an EOS nor an ACK for that tail is fabricated.
                    self._emit("sensor_end_of_input_omitted", reason="deadline_cancellation",
                        original_deadline_monotonic_s=self.deadline, stopped_at_monotonic_s=stopped_at,
                        last_admitted_sequence=max(self.sensor_catalog, default=-1),
                        admitted_scope="host_admission_not_method_delivery_or_consumption",
                        unsent_count=len(unsent), first_unsent_sequence=unsent[0] if unsent else None,
                        last_unsent_sequence=unsent[-1] if unsent else None,
                        unsent_scope="retained_host_fifo_never_submitted_not_method_consumed",
                        eos_sent=False, eos_ack_expected=False, online_credit=False)
                else:
                    self.transport.end_input(max(self.sensor_catalog, default=-1))
                    self._emit("sensor_end_of_input_submitted", last_sequence=max(self.sensor_catalog, default=-1), time_s=self.elapsed)
                self._feedback("episode_ended", None, reason=self.termination)
            except Exception as exc:
                cleanup_errors.append("stream end: %s: %s" % (type(exc).__name__, exc))
        try:
            self.transport.cancel(self.termination)
        except Exception as exc:
            cleanup_errors.append("cancel: %s: %s" % (type(exc).__name__, exc))
        try:
            cleanup = self._close_runtime(self.transport)
            if not isinstance(cleanup, dict):
                raise RuntimeError("cleanup receipt is not a mapping")
            if ("remaining_owned_pids" not in cleanup or cleanup.get("remaining_owned_pids") or
                    cleanup.get("reaped") is not True or cleanup.get("threads_stopped") is not True):
                cleanup_errors.append("owned process/thread cleanup incomplete")
            cleanup_errors.extend(cleanup.get("errors", []))
        except Exception as exc:
            cleanup_errors.append("close: %s: %s" % (type(exc).__name__, exc))
            cleanup = {"status": "failed", "error": cleanup_errors[-1]}
        try:
            for event in self.transport.poll_events():
                # Retain late legacy replies as well as streaming updates. A
                # failure that occurred during acquisition remains a failure
                # even when its receipt was delayed until cleanup.
                row = {"event": event, "eligible_online": False, "observation_scope": "post_acquisition_cleanup"}
                self.post_acquisition_method_events.append(row)
                self._emit("method_event_after_acquisition", **row)
                failed_at = event.get('failed_monotonic_s', event.get('received_monotonic_s'))
                if (event.get('type') == 'error' and type(failed_at) in (int, float)
                        and np.isfinite(failed_at) and failed_at < min(stopped_at, self.deadline)):
                    self.failure = self.failure or dict(type='LateMethodFailure', message=event.get('message'))
        except Exception as exc:
            cleanup_errors.append("late event receipt: %s: %s" % (type(exc).__name__, exc))
        if cleanup_errors:
            cleanup["errors"] = cleanup_errors
            self.failure = self.failure or {"type": "CleanupError", "message": "; ".join(cleanup_errors)}
            self.termination = "cleanup_error"
        self.cleanup_receipt = cleanup
        self.stage = "export_receipts"
        manifest = self._finalize(initialized, stopped_at, cleanup)
        if self.failure:
            raise RuntimeError(self.failure["message"])
        return manifest

    def _finalize(self, initialized, stopped_at, cleanup):
        eligible = [i for i, row in enumerate(self.sensor_log) if row["eligible_online"] and "periodic_rgb" in row["capture_reason"]]
        eval_frames = [self.frames[i] for i in eligible]
        eval_log = [self.sensor_log[i] for i in eligible]
        transforms = export_transforms_json(self.out_dir, self.sim.intrinsics, self.decision_frames)
        stream = export_transforms_json(self.out_dir, self.sim.intrinsics, eval_frames, filename="transforms_stream.json")
        # Evaluator-only cleanup export covers every real eligible exposure.
        # Reuse captured full matrices; never capture/render or provision this
        # catalog to the method, and preserve the original periodic artifact.
        import hashlib
        sensor_export_started = time.monotonic()
        if len(self.frames) != len(self.sensor_log):
            raise ValueError("actual sensor frame/log population mismatch")
        sensor_frames = []
        for index, (frame, row) in enumerate(zip(self.frames, self.sensor_log)):
            if type(row["index"]) is not int or row["index"] != index or frame["time"] != row["time"]:
                raise ValueError("actual sensor frame/log identity or exposure mismatch")
            if not row["eligible_online"]:
                continue
            matrix = np.asarray(frame["transform_matrix"], dtype=float)
            if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix[3], [0., 0., 0., 1.], rtol=0, atol=1e-12)
                    or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), rtol=0, atol=1e-8)
                    or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., rtol=0, atol=1e-8)):
                raise ValueError("invalid actual rendered sensor matrix")
            rgb = (self.out_dir / frame["file_path"]).resolve()
            if frame["file_path"] != "stream/frame_%05d.png" % index or not rgb.is_relative_to(self.out_dir):
                raise ValueError("actual sensor RGB path identity mismatch")
            sensor_frames.append(dict(frame, source_id="stream:%06d" % index,
                source_index=index, sensor_index=index, sensor_sequence=index,
                eligible_online=True, capture_reason=row["capture_reason"],
                nominal_tick_s=row["nominal_tick_s"], availability_monotonic_s=row["availability_monotonic_s"],
                rgb_sha256=hashlib.sha256(rgb.read_bytes()).hexdigest()))
        sensors = export_transforms_json(self.out_dir, self.sim.intrinsics, sensor_frames,
            filename="transforms_sensors.json")
        sensor_catalog = json.loads(sensors.read_text())
        sensor_catalog.update(schema="activebench_evaluator_sensor_transforms_v1", evaluator_only=True,
            provenance=dict(type="actual_captured_sensor_frames",
                pose_source="original_self.frames_full_rendered_matrix",
                capture_population="all_eligible_actual_sensor_exposures"))
        save_json(sensors, sensor_catalog)
        sensor_export_wall_s = time.monotonic() - sensor_export_started
        clock = {"schema_version": SCHEMA, "mode": PROTOCOL, "scheduling": self.config.scheduling,
                 "policy_timing_applied_by_driver": True, "epoch_monotonic_s": self.epoch,
                 "deadline_monotonic_s": self.deadline, "acquisition_stop_monotonic_s": stopped_at,
                 "final_sim_time": self.elapsed, "actual_acquisition_wall_s": stopped_at - self.epoch,
                 "deadline_observation_overrun_s": max(0., stopped_at - self.deadline),
                 "max_sim_time": self.spec.max_sim_time, "path_length_m": self.path_length,
                 "planning_wall_time_s": sum(row["planning_wall_time_s"] for row in self.actions) + sum(row["planning_wall_time_s"] for row in self.scan_replies) + sum(row["planning_wall_time_s"] for row in self.takeoff_replies),
                 "planning_duration_is_not_added_to_scene_time": True,
                 "termination_reason": self.termination, "capture_cost": self.spec.capture_cost,
                 "max_agent_captures": self.spec.max_captures,
                 "excluded_wall_time": ["pre-READY initialization", "post-acquisition cleanup and export"],
                 "planning_scope": "RPC, method work and bundled diagnostics; overlaps counted once in elapsed budget"}
        method = dict(initialized["info"])
        acquisition_duration = min(self.spec.max_sim_time, max(0., stopped_at - self.epoch))
        scheduled_rgb_ticks = int(np.ceil(acquisition_duration * self.config.rgb_hz - 1e-9))
        periodic_publications = len(eval_frames)
        from activebench.native_deadline import select_eligible
        native = select_eligible(getattr(self.transport, 'native_publications', self.native_publications), self.deadline,
            acquisition_stopped_monotonic_s=stopped_at)
        if native.get('status') == 'eligible':
            native = dict(native, directory=str(Path('method/native_snapshots') / Path(native['artifact']).parent),
                policy='completed_operation_v1', acquisition_credit=True)
        elif not self.capabilities.get('native_export'):
            native = dict(native, reason='native snapshots disabled or no qualified provider', acquisition_credit=False)
        if self.config.require_native_deadline_map and native.get('status') != 'eligible':
            self.failure = self.failure or dict(type='NativeDeadlineMapUnavailable',
                message='required native map was not fully validated before the acquisition deadline')
        if self._collision_setup is not None:
            self._collision_setup['statistics'] = dict(truncated_commands=sum(r.get('status') == 'truncated' for r in self._collision_outcomes.values()),
                contact_onsets_by_kind=dict(Counter(e['collision']['kind'] for e in self.events
                    if e['type'] == 'collision_contact')),
                motion_truncations_by_kind=dict(Counter(e['collision']['kind'] for e in self.events
                    if e['type'] in ('motion_truncated', 'hover_contact'))),
                scope='evaluator-only causes; method receipts contain no obstacle class or geometry')
            if self.spec.collision_response == 'lookahead_stop_v1':
                stats = dict(self._lookahead_stats, stops_by_kind=dict(self._lookahead_stats['stops_by_kind']))
                self._collision_setup['statistics']['lookahead'] = dict(stats,
                    lookahead_s=self.spec.collision_lookahead_s, brake_decel_m_s2=self.spec.collision_brake_decel_m_s2,
                    reaction_s=self.spec.collision_reaction_s,
                    window='contingency: committed for reaction_s, braked to rest, held; static over the stopping distance (at most lookahead_s), actors until lookahead_s',
                    stops=sum(stats['stops_by_kind'].values()))
        from activebench.collision_motion import proposal_statistics
        motion_dynamics = None
        if self.dynamics is not None:
            from activebench.motion_dynamics import audit_segments
            audit_started = time.perf_counter()
            audit = audit_segments(self.segments, self.dynamics, self.spec.motion, self.elapsed)
            motion_dynamics = dict(schema='activebench_motion_dynamics_v1',
                declaration=self.dynamics.to_dict(speed=self.spec.motion.speed, yaw_rate=self.spec.motion.yaw_rate,
                                                  pitch_rate=self.spec.motion.pitch_rate),
                statistics=self._dyn_stats, audit=dict(audit, wall_s=time.perf_counter() - audit_started),
                method_feedback='no look-ahead stop reason, timing or location; embodiment limits carry the declaration',
                scope='executed trajectory of this episode; contact impacts excluded')
        manifest = {"method": method, "runtime": {"protocol": PROTOCOL, "config": self.config.to_dict(),
            "owner_timing_trace": dict(path="runtime-timing.jsonl", schema="activebench_owner_timing_v1",
                records=self._timing_sequence, target_cadence_is_not_achieved_cadence=True,
                virtual_imu_generation_is_not_method_consumption=True, per_record_fsync=False),
            "factory_inputs": initialized.get("factory_inputs"),
            "embodiment_receipt": initialized.get("embodiment_receipt"),
            "transport_capabilities": initialized.get('transport_capabilities'),
            "capabilities": initialized.get("capabilities"), "anchor_contract": ANCHOR_CONTRACT,
            "legacy_observation_contract": self.capabilities.get("legacy_observation_contract"),
            "legacy_observation_contract_source": self.capabilities.get("legacy_observation_contract_source"),
            "legacy_endpoint_tokens": self.endpoint_tokens,
            "legacy_invocation_scope": "completed endpoints only; sensors progress during act; compute-motion overlap not promised" if self.legacy_endpoint else None,
            "state_kind": "estimated_state_publications" if self.streaming else "input_reference_only", "setup_wall_s": self.epoch - self.setup_started,
            "simulator_setup_wall_s": self.simulator_setup_wall_s,
            "simulator_setup_measurement": self.simulator_setup_measurement,
            "transport_setup_wall_s": initialized.get("setup_wall_s"), "cleanup": cleanup,
            "sensor_missed_ticks": self.missed_ticks, "eligible_rgb_publications": self.delivered_frames,
            "scheduled_rgb_ticks": scheduled_rgb_ticks, "eligible_periodic_rgb_publications": periodic_publications,
            "periodic_rgb_publication_losses": max(0, scheduled_rgb_ticks - periodic_publications),
            "queue_peak_items": self.queue.peak_items, "queue_peak_bytes": self.queue.peak_bytes,
            "queue_remaining_items": len(self.queue), "queue_remaining_bytes": self.queue.bytes,
            "rgb_timestamp_contract": "actual_wall_measurement_with_jitter; not historical Estimator stream-grid-v2",
            "num_decision_requests": self.requests, "num_action_captures": sum("action_arrival" in r["capture_reason"] for r in self.sensor_log),
            "num_sensor_records": len(self.sensor_log), "num_eval_frames": len(eval_frames),
            "transforms_policy": "pinned_state_anchor_or_explicit_bootstrap" if self.streaming else
                "one_shot_completed_endpoint_or_bootstrap" if self.legacy_endpoint else "latest_sensor_observation_selected_for_each_legacy_decision",
            "input_delivery": "independent_streaming_sensor_fifo" if self.streaming else "legacy_batches_when_idle", "intentional_rgb_skips": [],
            "method_acknowledged_sensor_count": self.last_sensor_ack + 1 if self.streaming else None,
            "method_acknowledgment_scope": "method_input_queue, not processed; owner observed during acquisition" if self.streaming else None,
            "state_publication_count": len(self.state_publications), "processed_sensor_sequence": self.highest_consumed if self.streaming else None,
            "processed_sequence_scope": "all validated states, including late diagnostic states" if self.streaming else None,
            "online_processed_sensor_sequence": self.highest_eligible_consumed if self.streaming else None,
            "input_without_online_state_count": sum(row['eligible_online'] for row in self.sensor_log) - self.highest_eligible_consumed - 1 if self.streaming else None,
            "input_not_submitted_count": sum(record['packet'].sequence > self._last_sensor_submitted
                for record in self.queue.items()) if self.streaming else None,
            "input_submitted_without_online_state_count": len(self.sensor_catalog)-self.highest_eligible_consumed-1 if self.streaming else None},
            "clock": clock, "seed": self.spec.seed, "task": self.spec.task,
            "collision": self.spec.collision, "collision_execution": self._collision_setup,
            "collision_outcomes": self._collision_outcomes,
            "collision_proposals": proposal_statistics(self),
            "input_contract": self._input_contract(),
            "state_publications": self.state_publications, "action_feedback": self.feedback_log,
            "post_acquisition_method_events": self.post_acquisition_method_events,
            "captures": self.decision_log, "sensor_publications": self.sensor_log, "actions": self.actions, "oracle_queries": self.queries,
            "method_input_consumption": self.input_consumption,
            "native_snapshot_publications": getattr(self.transport, 'native_publications', self.native_publications),
            "num_captures": self.requests, "failure": self.failure, "transforms": transforms.name,
            "evaluator_sensor_transforms": dict(path=sensors.name,
                schema="activebench_evaluator_sensor_transforms_v1", evaluator_only=True,
                eligible_frame_count=len(sensor_frames), evaluator_sensor_export_wall_s=sensor_export_wall_s,
                acquisition_or_reconstruction_credit=False),
            "native_reconstruction": native, "reconstruction": {"policy": "wall-paced", "interval_s": 1. / self.config.rgb_hz,
                "streamed_to_agent": self.streaming or self.spec.stream_observations, "num_frames": len(eval_frames),
                "eligibility": "predeadline FIFO publication, periodic RGB role only; arrival-only and late records retained separately",
                "frames": eval_log, "transforms": stream.name},
            "distractors": [{"name": d.name, "object_template": d.object_template, "trajectory": d.trajectory}
                            for d in self.spec.scene.distractors]}
        if motion_dynamics is not None:
            manifest["runtime"]["motion_dynamics"] = motion_dynamics
        if getattr(self.spec.motion, 'pitch_enforcement', 'warn_only') == 'saturate_v1':
            manifest["runtime"]["pitch_enforcement"] = dict(declared='saturate_v1',
                policy='absolute_target_pitch_saturation_v1', pitch_range_rad=list(self.spec.motion.pitch_range))
        owner_gc = getattr(self, "_owner_gc", None)
        if owner_gc is not None and owner_gc.declared:
            manifest["runtime"]["owner_gc"] = owner_gc.receipt()
        workspace_box = getattr(self, "workspace_box", None)
        if workspace_box is not None:
            manifest["runtime"]["workspace_box"] = dict(workspace_box)
        if self._eval_writer is not None:
            manifest["runtime"]["evaluator_persistence"] = dict(
                policy=self.config.capture_persistence_policy, cleanup=self._eval_writer_cleanup,
                online_credit=False, required_asset_availability_scope="required_assets_and_evaluator_buffer_admission",
                evaluator_completion_scope="owner_consumed_writer_receipts_and_uncredited_cleanup")
            if self.config.evaluator_mask_storage_policy == "bundle_npz_v1":
                manifest["runtime"]["evaluator_persistence"]["mask_storage_policy"] = self.config.evaluator_mask_storage_policy
        if getattr(self,'_sensor_writer',None) is not None:
            manifest['runtime']['required_sensor_persistence']=dict(policy=self.config.capture_persistence_policy,
                setup=self._sensor_writer_setup,cleanup=self._sensor_writer_cleanup,
                availability_scope='authenticated_required_assets_then_owner_FIFO_acceptance',
                pending_recording_only_sequences=list(self._required_pending),online_credit=False)
        if self.imu is not None:
            manifest["imu"] = self.imu.save(self.out_dir, self.elapsed, self.pose)
            manifest["imu"]["latency_assumption"] = "synthesis/persistence counted in actual elapsed wall budget; availability logged separately"
            source_trace = "sensors/executed_imu_source.npz"
            np.savez(self.out_dir / source_trace, times=np.asarray(self.imu.times, dtype=np.float64),
                     poses_c2w_cv=np.asarray(self.imu.poses, dtype=np.float64))
            manifest["imu"]["evaluator_source_trace"] = source_trace
        final_native = (cleanup.get('worker_closed_receipt') or {}).get('native_final')
        if final_native is not None:
            # Terminal export is a final model, not a strict map-at-deadline
            # snapshot. Preserve its separate operation/export timing receipt.
            manifest['native_final_reconstruction'] = final_native
        elif (getattr(self.transport, '_native_deadline_policy', None) == 'final_gaussian_v1'
                and not self.streaming):
            manifest['native_final_reconstruction'] = dict(
                status='unavailable', policy='final_gaussian_v1',
                reason='method exited without a terminal Gaussian export receipt',
                online_credit=False, acquisition_credit=False)
        save_json(self.out_dir / "runtime-events.json", {"schema": SCHEMA, "events": self.events})
        save_json(self.out_dir / "manifest.json", manifest)
        return manifest

    def _input_contract(self):
        from activebench.runner import static_segment_source
        return {
                "mode": self.spec.input_mode, "rgb": "simulator" if self.spec.input_mode == "all_gt" or self.info.needs_rgb else "withheld",
                "intrinsics": "simulator_calibration" if self.spec.input_mode == "all_gt" or self.info.needs_intrinsics else "withheld",
                "pose": "gt" if self.spec.input_mode == "all_gt" or self.info.pose_access == "gt" else "withheld",
                "depth": "gt" if self.spec.input_mode == "all_gt" or self.spec.provide_depth and self.info.needs_depth else "withheld",
                "imu": "causal_executed_kinematic_sensor" if self.info.needs_imu else "withheld",
                "oracle_services": {service: "native_calibrated_depth_sensor" if service.startswith("gleam_") else
                    static_segment_source(self.spec.scene.habitat.scene_path) if service == "static_mesh_segment"
                    else "simulator_gt"
                    for service in self.info.required_services}}


def run_realtime_episode(spec, transport, out_dir, sim=None, *, clock=time.monotonic,
                         sleep=time.sleep, event_sink=None, workspace_box=None):
    setup_started = float(clock())
    owns_sim = sim is None
    runner = None
    stage = "simulator_setup"
    original_error = None
    manifest = None
    try:
        simulator_started = float(clock())
        if sim is None:
            from activebench.sim import DynamicSceneSim
            sim = DynamicSceneSim(spec.scene)
        simulator_setup_wall_s = float(clock()) - simulator_started
        stage = "runtime_preflight"
        runner = RealtimeEpisodeRunner(spec, sim, out_dir, clock=clock, sleep=sleep, event_sink=event_sink)
        runner.setup_started = setup_started
        runner.simulator_setup_wall_s = simulator_setup_wall_s
        runner.simulator_setup_measurement = "measured_inside_runtime" if owns_sim else "caller_owned_before_entry_not_observed"
        # The launcher's activebench.workspace_box receipt (which box scene_bbox was resolved to); None when not supplied.
        runner.workspace_box = workspace_box
        manifest = runner.run(transport)
        return manifest
    except BaseException as exc:
        original_error = exc
        cleanup_errors = []
        try:
            cleanup = runner._close_runtime(transport) if runner is not None and runner._eval_writer is not None else transport.close(
                grace_s=runner.config.cleanup_grace_s if runner else 1.,
                term_s=runner.config.cleanup_term_s if runner else 1.,
                kill_s=runner.config.cleanup_kill_s if runner else 1.)
            if (not isinstance(cleanup, dict) or cleanup.get("remaining_owned_pids") or
                    cleanup.get("reaped") is not True or cleanup.get("threads_stopped") is not True):
                cleanup_errors.append("owned process/thread cleanup incomplete")
        except Exception as cleanup_exc:
            cleanup = {"error": "%s: %s" % (type(cleanup_exc).__name__, cleanup_exc)}
            cleanup_errors.append(cleanup["error"])
        # Refusing an occupied output is never permission to alter its evidence.
        if not (runner is None and isinstance(exc, FileExistsError)):
            path = Path(out_dir) / "runtime-failure.json"
            failure = {"schema": SCHEMA, "stage": getattr(runner, "stage", stage),
                       "error": {"type": type(exc).__name__, "message": str(exc)},
                       "epoch_monotonic_s": getattr(runner, "epoch", None),
                       "deadline_monotonic_s": getattr(runner, "deadline", None),
                       "cleanup": cleanup, "cleanup_errors": cleanup_errors}
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x") as output:
                    json.dump(failure, output, indent=2, allow_nan=False)
                    output.write("\n")
            except Exception:
                # Preserve the original failure even when storage itself fails.
                pass
        raise
    finally:
        if owns_sim and sim is not None:
            try:
                sim.close()
            except Exception as close_exc:
                if original_error is None:
                    failure = {"type": type(close_exc).__name__, "message": str(close_exc)}
                    if manifest is not None:
                        manifest["failure"] = failure
                        manifest["runtime"]["simulator_cleanup_error"] = failure
                        manifest["clock"]["termination_reason"] = "simulator_cleanup_error"
                    receipt = {"schema": SCHEMA, "stage": "simulator_cleanup", "error": failure,
                               "cleanup": getattr(runner, "cleanup_receipt", None),
                               "epoch_monotonic_s": getattr(runner, "epoch", None),
                               "deadline_monotonic_s": getattr(runner, "deadline", None)}
                    try:
                        if manifest is not None:
                            save_json(Path(out_dir) / "manifest.json", manifest)
                        with (Path(out_dir) / "runtime-failure.json").open("x") as output:
                            json.dump(receipt, output, indent=2, allow_nan=False)
                            output.write("\n")
                    except Exception:
                        pass
                    raise
