"""Episode runner: drives an ActiveAgent through a dynamic scene and logs data.

Output layout (one directory per episode):

- ``frames/`` — captured RGB (png), GT depth (npy), distractor masks (png)
- ``transforms.json`` — planner observations at method decision poses
- ``stream/`` + ``transforms_stream.json`` — the recorded video stream
  (uniform-time trajectory samples); input to coverage and Tier-2. Distinct
  from ``reconstructions/``, which holds models built FROM it.
- ``manifest.json`` — episode spec summary, per-capture clock log, totals
"""

from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np

from activebench.api import (
    ActiveAgent,
    AgentAction,
    ActionKind,
    MethodInfo,
    Observation,
    provision_observation,
    resolve_action_frame,
)
from activebench.episode import EpisodeSpec, interpolate_pose
from activebench.sim import (
    DynamicSceneSim,
    NAVMESH_COLLISION_CONTRACT,
    NAVMESH_HORIZONTAL_ENDPOINT_TOLERANCE_M,
)
from activebench.common.transforms_export import export_transforms_json, frame_from_pose
from activebench.common.camera import CameraPose
from activebench.common.image import save_rgb_png
from activebench.common.io import ensure_dir, save_json


@dataclass
class EpisodeState:
    """Mutable episode progress shared by the capture/motion helpers."""

    pose: CameraPose
    time: float = 0.0
    captures: int = 0
    frames: List[Dict[str, Any]] = field(default_factory=list)
    capture_log: List[Dict[str, Any]] = field(default_factory=list)
    # Every policy command is retained both before and after the runner alone
    # resolves a camera-frame action. This makes pose-free/VLA action codecs
    # auditable without leaking the world pose back to the agent.
    action_log: List[Dict[str, Any]] = field(default_factory=list)
    reconstruction_frames: List[Dict[str, Any]] = field(default_factory=list)
    reconstruction_log: List[Dict[str, Any]] = field(default_factory=list)
    next_reconstruction_time: Optional[float] = None
    # Protocol v3: reconstruction frames not yet delivered to the agent.
    pending_stream: List[Any] = field(default_factory=list)
    path_length: float = 0.0
    planning_wall_time: float = 0.0
    stationary_wait_log: List[Dict[str, Any]] = field(default_factory=list)
    policy_timing_applied: bool = False
    termination_reason: Optional[str] = None
    # v5 navmesh collision: targets no route could reach (rotation-only).
    unreachable_targets: int = 0
    oracle_queries: List[Dict[str, Any]] = field(default_factory=list)
    failure: Optional[Dict[str, Any]] = None
    pending_action_feedback: Optional[Dict[str, Any]] = None

    def budget_left(self, spec: EpisodeSpec) -> bool:
        return self.captures < spec.max_captures and self.time < spec.max_sim_time


def _save_mask_png(path: Path, mask: np.ndarray) -> None:
    gray = mask.astype(np.uint8) * 255
    save_rgb_png(path, np.repeat(gray[..., None], 3, axis=-1))


GS_STAGE_SUFFIXES = (".gs.ply", ".3dgs.ply")


def static_segment_source(scene_path) -> str:
    """Provenance of static_mesh_segment answers: the stage mesh, or the static proxy on GS-only stages."""
    return "static_collision_proxy_gt" if str(scene_path).endswith(GS_STAGE_SUFFIXES) else "static_collision_mesh_gt"


def static_segment_locations(runner, start, end):
    """Static scene hits of a zero-radius segment, from the stage mesh or, on a GS-only stage
    (no triangle mesh), from the qualified swept3d_v1 collision proxy the runner enforces."""
    source = static_segment_source(runner.spec.scene.habitat.scene_path)
    if source == "static_collision_mesh_gt":
        return runner.sim.static_mesh_segment(start, end), source
    collider = getattr(runner, "collider", None)
    if collider is None:
        raise ValueError("static_mesh_segment on a GS-only stage requires the qualified swept3d_v1 collision proxy")
    return collider.segment_hits(start, end), source


class SegmentPath:
    """One motion segment as a piecewise-linear path with endpoint rotations.

    Free flight is the straight line start→target. Under navmesh collision
    the position rides the routed floor polyline lifted to camera height
    (the endpoints' heights above their floor points, blended by arc
    length), while yaw/pitch interpolate exactly as in free flight. The
    charged length is the 3D length of the traversed polyline.
    """

    def __init__(self, start: CameraPose, target: CameraPose, route_points=None):
        self.start = start.copy()
        self.target = target.copy()
        verts = None
        if route_points is not None:
            floor = np.asarray(route_points, dtype=np.float64)
            if (floor.ndim != 2 or floor.shape[1] != 3 or len(floor) < 2
                    or not np.isfinite(floor).all()):
                raise ValueError("navmesh route must contain at least two finite XYZ points")
            for requested, snapped in ((start.position, floor[0]),
                                       (target.position, floor[-1])):
                horizontal_distance = np.linalg.norm(requested[[0, 2]] - snapped[[0, 2]])
                if (not np.isfinite(horizontal_distance)
                        or horizontal_distance > NAVMESH_HORIZONTAL_ENDPOINT_TOLERANCE_M):
                    raise ValueError(
                        "navmesh_horizontal_endpoints_v2: supplied route endpoint "
                        "differs horizontally from requested camera endpoint")
            seg = np.linalg.norm(np.diff(floor, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            if cum[-1] > 0.0:
                blend = cum / cum[-1]
                height_start = start.position[1] - floor[0, 1]
                height_end = target.position[1] - floor[-1, 1]
                verts = floor.copy()
                verts[:, 1] += (1.0 - blend) * height_start + blend * height_end
                verts[0] = start.position
                verts[-1] = target.position
        if verts is None:
            verts = np.stack([start.position, target.position]).astype(np.float64)
        self._verts = verts
        seg = np.linalg.norm(np.diff(verts, axis=0), axis=1)
        self._cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self._cum[-1])

    def pose_at(self, alpha: float) -> CameraPose:
        alpha = float(np.clip(alpha, 0.0, 1.0))
        if self.length <= 0.0:
            position = self.start.position
        else:
            distance = alpha * self.length
            index = int(np.searchsorted(self._cum, distance, side="right"))
            index = min(max(index, 1), len(self._verts) - 1)
            span = self._cum[index] - self._cum[index - 1]
            local = 0.0 if span <= 0.0 else (distance - self._cum[index - 1]) / span
            position = (1.0 - local) * self._verts[index - 1] + local * self._verts[index]
        # Rotation semantics identical to interpolate_pose (shortest-arc yaw).
        rotated = interpolate_pose(self.start, self.target, alpha)
        return CameraPose.from_xyz_yaw_pitch(position, yaw=rotated.yaw, pitch=rotated.pitch)


class EpisodeRunner:
    def __init__(self, spec: EpisodeSpec, sim: DynamicSceneSim, out_dir: Path) -> None:
        self.spec = spec
        self.sim = sim
        # Resolved so Observation/StreamFrame path references stay valid in
        # worker processes that chdir (e.g. the MAGICIAN adapter) — the api
        # contract promises absolute paths.
        self.out_dir = ensure_dir(Path(out_dir)).resolve()
        self.frames_dir = ensure_dir(self.out_dir / "frames")
        from activebench.imu import ImuRecorder
        self.imu = ImuRecorder(spec.imu, spec.seed) if spec.imu is not None else None
        self._needs_imu = False
        self._imu_packet_log = []
        self._imu_delivered_count = 0

    def _save_dynamic_masks(self, result, frame, directory, index):
        for kind in ("human", "object"):
            key = kind + "_mask"
            if key in result:
                path = "%s/%s_mask_%05d.png" % (directory, kind, index)
                _save_mask_png(self.out_dir / path, result[key])
                frame[key + "_path"] = path

    @staticmethod
    def _dynamic_fractions(result):
        return {kind + "_pixel_fraction": float(result[kind + "_mask"].mean())
                for kind in ("human", "object") if kind + "_mask" in result}

    def _capture(self, state: EpisodeState, provide_depth: bool) -> Observation:
        """Render at (pose, time), persist the frame, and charge capture cost."""

        index = state.captures
        result = self.sim.observe(state.pose, state.time, include_mask=True)
        rgb_rel = "frames/frame_%05d.png" % index
        depth_rel = "frames/depth_%05d.npy" % index
        mask_rel = "frames/mask_%05d.png" % index
        save_rgb_png(self.out_dir / rgb_rel, result["rgb"])
        np.save(self.out_dir / depth_rel, result["depth"])
        _save_mask_png(self.out_dir / mask_rel, result["distractor_mask"])

        frame = frame_from_pose(state.pose, rgb_rel, depth_path=depth_rel)
        frame["time"] = float(state.time)
        frame["mask_path"] = mask_rel
        self._save_dynamic_masks(result, frame, "frames", index)
        state.frames.append(frame)
        state.capture_log.append(
            {
                "index": index,
                "time": float(state.time),
                "pose": state.pose.as_list(),
                "distractor_pixel_fraction": float(result["distractor_mask"].mean()),
                **self._dynamic_fractions(result),
            }
        )

        imu_samples = imu_calibration = None
        if self._needs_imu:
            imu_samples = self.imu.packet(state.time, state.pose)
            imu_calibration = self.imu.calibration()
            new_count = len(self.imu.rows) - self._imu_delivered_count
            self._imu_packet_log.append({
                "step": index, "snapshot_time_s": float(state.time),
                "rows": len(imu_samples), "new_rows": new_count,
                "overlap_rows": len(imu_samples) - new_count,
                "start_time_s": float(imu_samples[0, 0]) if len(imu_samples) else None,
                "end_time_s": float(imu_samples[-1, 0]) if len(imu_samples) else None,
                **({"measurement_watermark_s": float(imu_samples[-1, 0]) if len(imu_samples) else None,
                    "availability_watermark_s": self.imu.available_times[-1] if self.imu.available_times else None,
                    "source_pose_watermark_s": self.imu.times[-1] if self.imu.times else None,
                    "sample_latency_s": 1. / self.spec.imu.frequency}
                   if self.spec.imu.synthesis == "causal_delayed_centered_v2" else {}),
            })
            self._imu_delivered_count = len(self.imu.rows)
        elif self.imu is not None and self.spec.imu.synthesis in ("causal_backward_v1", "causal_delayed_centered_v2"):
            self.imu.sample_until(state.time, lambda _: state.pose, include_endpoint=True)

        observation = Observation(
            rgb=result["rgb"],
            depth=result["depth"] if provide_depth else None,
            pose=state.pose.copy(),
            time=state.time,
            intrinsics=self.sim.intrinsics,
            task=self.spec.task,
            step=index,
            rgb_path=str(self.out_dir / rgb_rel),
            depth_path=str(self.out_dir / depth_rel) if provide_depth else None,
            stream_frames=list(state.pending_stream),
            imu_samples=imu_samples,
            imu_calibration=imu_calibration,
            action_feedback=state.pending_action_feedback,
        )
        state.pending_action_feedback = None
        state.pending_stream.clear()
        state.captures += 1
        if self.spec.clock_mode == "sync_wall":
            # Pixels are a snapshot at observation.time. Frames recorded during
            # shutter/hover time are newer and can only join a later observation.
            self._advance_stationary(state, self.spec.capture_cost, provide_depth, reason="capture")
        else:
            state.time += self.spec.capture_cost
        return observation

    def _advance_stationary(
        self, state: EpisodeState, duration: float, provide_depth: bool, *, reason: str
    ) -> float:
        """Charge stationary scene time and sample moving distractors uniformly.

        This replays scene timestamps after a blocking policy call; it does not
        stream observations into a policy that is still computing. New frames
        remain pending until the next capture/decision. Rendering/export cost is
        benchmark overhead and never recursively charged to the scene clock.
        """
        duration = float(duration)
        if not np.isfinite(duration) or duration < 0.0:
            raise ValueError("stationary duration must be finite and non-negative")
        start = float(state.time)
        if not np.isfinite(start) or start > self.spec.max_sim_time:
            raise ValueError("invalid stationary-wait start time")
        charged = min(duration, max(0.0, self.spec.max_sim_time - start))
        end = start + charged
        if self.imu is not None:
            self.imu.sample_until(end, lambda _: state.pose, include_endpoint=True)
        if charged > 0.0 and self.spec.reconstruction_interval is not None:
            next_time = state.next_reconstruction_time
            while next_time is not None and next_time <= end:
                if next_time < start - 1e-9:
                    raise RuntimeError("reconstruction clock fell behind stationary wait")
                self._capture_reconstruction(state, state.pose, next_time, provide_depth)
                next_time += self.spec.reconstruction_interval
            state.next_reconstruction_time = next_time
        state.time = end
        if duration > 0.0:
            state.stationary_wait_log.append({
                "reason": reason, "start_time_s": start, "end_time_s": end,
                "requested_duration_s": duration, "charged_duration_s": charged,
                "truncated_at_deadline": charged < duration,
            })
        return charged

    def _capture_reconstruction(
        self,
        state: EpisodeState,
        pose: CameraPose,
        capture_time: float,
        provide_depth: bool = False,
    ) -> None:
        """Record an evaluation frame; under protocol v3 it is also queued
        for delivery to the agent with the next observation."""

        index = len(state.reconstruction_frames)
        result = self.sim.observe(pose, capture_time, include_mask=True)
        rgb_rel = "stream/frame_%05d.png" % index
        depth_rel = "stream/depth_%05d.npy" % index
        mask_rel = "stream/mask_%05d.png" % index
        ensure_dir(self.out_dir / "stream")
        save_rgb_png(self.out_dir / rgb_rel, result["rgb"])
        np.save(self.out_dir / depth_rel, result["depth"])
        _save_mask_png(self.out_dir / mask_rel, result["distractor_mask"])

        frame = frame_from_pose(pose, rgb_rel, depth_path=depth_rel)
        frame["time"] = float(capture_time)
        frame["mask_path"] = mask_rel
        self._save_dynamic_masks(result, frame, "stream", index)
        state.reconstruction_frames.append(frame)
        state.reconstruction_log.append(
            {
                "index": index,
                "time": float(capture_time),
                "pose": pose.as_list(),
                "distractor_pixel_fraction": float(result["distractor_mask"].mean()),
                **self._dynamic_fractions(result),
            }
        )
        if self.spec.stream_observations:
            from activebench.api import StreamFrame

            state.pending_stream.append(StreamFrame(
                pose=pose.copy(),
                time=float(capture_time),
                rgb_path=str(self.out_dir / rgb_rel),
                depth_path=str(self.out_dir / depth_rel) if provide_depth else None,
            ))

    def _move_segment(self, state: EpisodeState, target: CameraPose, provide_depth: bool) -> None:
        """Advance the clock along one motion segment, capturing en route.

        Under ``collision="navmesh"`` the segment follows the scene's
        shortest navigable route and is charged for the routed length; an
        unreachable target translates nothing (rotation only) — the method
        discovers the outcome in its next observation.
        """

        if self.spec.collision == "navmesh":
            found = self.sim.navmesh_route(state.pose.position, target.position)
            if found is None:
                state.unreachable_targets += 1
                target = CameraPose.from_xyz_yaw_pitch(
                    state.pose.position, yaw=target.yaw, pitch=target.pitch)
                path = SegmentPath(state.pose, target)
            else:
                path = SegmentPath(state.pose, target, found[0])
        else:
            path = SegmentPath(state.pose, target)

        full_duration = self.spec.motion.travel_time_along(path.length, state.pose, target)
        if self.spec.clock_mode == "sync_wall" and full_duration <= 0.0:
            self._advance_stationary(state, self.spec.minimum_action_time_s, provide_depth,
                                     reason="zero_motion")
            return
        # En-route shutter dwells extend execution in sync mode; they must not
        # be overwritten by the original motion-only end timestamp below.
        if self.spec.clock_mode == "sync_wall" and self.spec.capture_interval is not None:
            travelled_time = 0.0
            while travelled_time < full_duration and state.budget_left(self.spec):
                remaining_motion = full_duration - travelled_time
                duration = min(self.spec.capture_interval, remaining_motion,
                               max(0.0, self.spec.max_sim_time - state.time))
                if duration <= 0.0:
                    break
                travelled_time += duration
                state.pose = path.pose_at(travelled_time / full_duration)
                state.path_length += path.length * duration / full_duration
                state.time += duration
                if travelled_time < full_duration and state.budget_left(self.spec):
                    self._capture(state, provide_depth)
            return
        start_time = state.time
        duration = min(full_duration, max(0.0, self.spec.max_sim_time - start_time))
        alpha_end = 1.0 if full_duration <= 0.0 else duration / full_duration
        end_pose = path.pose_at(alpha_end)
        if self.imu is not None:
            self.imu.sample_until(start_time + duration, lambda t: path.pose_at(
                (t - start_time) / full_duration if full_duration > 0 else 0.0),
                include_endpoint=True)

        interval = self.spec.capture_interval
        if interval is not None and duration > 0.0:
            elapsed = interval
            while elapsed < duration and state.budget_left(self.spec):
                state.pose = path.pose_at(elapsed / full_duration)
                state.time = start_time + elapsed
                self._capture(state, provide_depth)
                # Capture cost pushes the clock forward; keep en-route samples
                # on the original traversal schedule.
                elapsed = (state.time - start_time) + interval

        reconstruction_interval = self.spec.reconstruction_interval
        if reconstruction_interval is not None and duration > 0.0:
            next_time = state.next_reconstruction_time
            end_limit = start_time + duration + (1e-9 if self.spec.clock_mode == "motion_only" else 0.0)
            while next_time is not None and next_time <= end_limit:
                sample_pose = path.pose_at((next_time - start_time) / full_duration)
                self._capture_reconstruction(state, sample_pose, next_time, provide_depth)
                next_time += reconstruction_interval
            state.next_reconstruction_time = next_time

        state.path_length += alpha_end * path.length
        state.pose = end_pose
        state.time = start_time + duration

    def _uav_macro_route_is_safe(
        self, state: EpisodeState, action: AgentAction
    ) -> bool:
        """Reject candidate chunks whose navmesh route detours around a wall.

        The common action set is safe only when each intended local segment is
        locally navigable.  Accepting a long shortest-path detour would turn a
        nominal 0.25 m macro into a hidden global planner command.
        """

        if self.spec.collision != "navmesh":
            return True
        previous = state.pose
        for target in action.waypoints:
            route = self.sim.navmesh_route(previous.position, target.position)
            if route is None:
                return False
            direct_distance = float(np.linalg.norm(target.position - previous.position))
            local_route_limit = max(0.05, 1.25 * direct_distance + 0.05)
            if route[1] > local_route_limit:
                return False
            previous = target
        return True

    def _uav_macro_candidates(self, state: EpisodeState) -> List[Dict[str, Any]]:
        """Build and audit the shared, current-state-safe macro candidate set."""

        from activebench.adapters.uav_action_codec import (
            UavActionChunkCodec,
            calibrated_uav_macro_candidates,
        )

        codec = UavActionChunkCodec()
        candidates: List[Dict[str, Any]] = []
        for macro in calibrated_uav_macro_candidates(codec.config):
            raw_action = codec.decode(macro.chunk).action
            resolved = resolve_action_frame(raw_action, state.pose)
            if self._uav_macro_route_is_safe(state, resolved):
                candidates.append(
                    {
                        **macro.to_dict(),
                        # The runner later uses this canonical representation
                        # to reject an agent action outside the shared set.
                        "action": raw_action.to_dict(),
                    }
                )
        if not candidates:
            raise RuntimeError("no locally safe UAV macro candidates at current pose")
        return self._apply_uav_macro_translation_floor(state, candidates, codec)

    def _apply_uav_macro_translation_floor(
        self,
        state: EpisodeState,
        candidates: List[Dict[str, Any]],
        codec: Any,
    ) -> List[Dict[str, Any]]:
        """Apply an optional fixed-clock grammar to every macro-policy method.

        This is deliberately runner-owned rather than a learned-policy mask:
        R3 greedy, random, PPO, and future VLA agents all receive the identical
        feasible table.  The value is a nominal camera-frame chunk distance;
        actual routed distance remains in ``state.path_length`` and is logged.
        """

        floor = float(self.spec.uav_min_translation_m)
        macro_duration = codec.config.control_period_s * codec.config.execute_prefix_steps
        remaining_steps = int(
            np.ceil(
                max(0.0, self.spec.max_sim_time - state.time) / macro_duration
                - 1e-6
            )
        )
        translations = np.asarray(
            [
                np.linalg.norm(
                    np.asarray(row["chunk"], dtype=np.float64)[:, :3], axis=1
                ).sum()
                for row in candidates
            ],
            dtype=np.float64,
        )
        grammar: Dict[str, Any] = {
            "schema_version": "r3_macro_translation_floor_v1",
            "min_translation_m": floor,
            "translation_so_far_m": float(state.path_length),
            "remaining_macro_steps": remaining_steps,
            "floor_active": False,
            "floor_feasible": True,
        }
        selected = candidates
        if floor > 0.0 and remaining_steps > 0:
            max_current_translation = float(np.max(translations))
            possible = (
                state.path_length
                + translations
                + max(0, remaining_steps - 1) * max_current_translation
            )
            keep = possible + 1e-9 >= floor
            if bool(keep.any()):
                selected = [row for row, keep_row in zip(candidates, keep) if keep_row]
                grammar["floor_active"] = bool(np.any(~keep))
            else:
                # Never replace the physical-safe table with a distance goal
                # that cannot be satisfied at this navmesh location.
                grammar["floor_feasible"] = False
        return [{**row, "uav_action_grammar": dict(grammar)} for row in selected]

    def _scene_query(self, request, state, info, planning_started, observation=None):
        """Serve only declared oracle inputs, at the current global clock."""
        service = request.get("service")
        if service not in info.required_services or service not in ("candidate_depth", "static_mesh_segment", "gleam_depth_ring", "gleam_collision_depth"):
            raise ValueError("undeclared or unsupported scene-query service: %s" % service)
        from activebench.convention import c2w_cv_to_pose, pose_to_c2w_cv

        query_time = state.time
        if self.spec.clock_mode == "sync_wall":
            query_time = min(self.spec.max_sim_time, query_time + time.perf_counter() - planning_started)
        if service == "static_mesh_segment":
            locations, source = static_segment_locations(self, request["start"], request["end"])
            state.oracle_queries.append({"service": service, "source": source,
                                         "time_s": float(query_time), "start": request["start"],
                                         "end": request["end"], "locations": locations})
            return {"locations": locations}
        if service in ("gleam_depth_ring", "gleam_collision_depth"):
            if observation is None or observation.pose is None:
                raise ValueError("native GLEAM sensors need the current observation pose")
            # Physical sensor bundle belongs to the same acquisition instant;
            # it cannot request a future pose/time or arbitrary candidate views.
            query_time = observation.time
            if service == "gleam_depth_ring":
                poses = [CameraPose.from_xyz_yaw_pitch(observation.pose.position, yaw, 0.)
                         for yaw in (0., np.pi / 2, np.pi, 3 * np.pi / 2)]
                profile = "gleam_ring"
            else:
                position = observation.pose.position - np.array([0., .1, 0.])
                direction = np.asarray(request["target"], float) - position
                if direction.shape != (3,) or not np.isfinite(direction).all():
                    raise ValueError("invalid GLEAM collision-camera target")
                yaw = float(np.arctan2(-direction[0], -direction[2]))
                pitch = float(np.arctan2(direction[1], np.linalg.norm(direction[[0, 2]])))
                poses = [CameraPose.from_xyz_yaw_pitch(position, yaw, pitch)]
                profile = "gleam_collision"
            frames = []
            for pose in poses:
                depth = self.sim.sensor_depth(pose, query_time, profile)
                relative = "method_sensors/depth_%06d.npy" % len(state.oracle_queries)
                ensure_dir(self.out_dir / "method_sensors")
                np.save(self.out_dir / relative, depth)
                row = {"service": service, "source": "native_calibrated_depth_sensor",
                       "time_s": float(query_time), "pose": pose.as_list(), "depth_path": relative,
                       "sensor_profile": profile}
                state.oracle_queries.append(row)
                frames.append({**row, "depth_path": str((self.out_dir / relative).resolve())})
            result = {"frames": frames}
            if profile == "gleam_collision":
                h, w = depth.shape
                result["central_depth_min"] = float(np.abs(depth[h//2-1:h//2+1, w//2-1:w//2+1]).min())
            return result
        matrix = np.asarray(request["c2w_cv"], dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("candidate pose must be a finite 4x4 OpenCV camera-to-world matrix")
        pose = c2w_cv_to_pose(matrix)
        depth = self.sim.query_depth(pose, query_time)
        relative_path = "oracle_queries/depth_%06d.npy" % len(state.oracle_queries)
        ensure_dir(self.out_dir / "oracle_queries")
        np.save(self.out_dir / relative_path, depth)
        state.oracle_queries.append({
            "service": service, "source": "simulator_gt", "time_s": float(query_time),
            "requested_c2w_cv": matrix.tolist(), "rendered_c2w_cv": pose_to_c2w_cv(pose).tolist(),
            "depth_path": relative_path,
        })
        return {"depth_path": str((self.out_dir / relative_path).resolve()), "time_s": float(query_time)}

    def run(self, agent: ActiveAgent) -> Dict[str, Any]:
        if self.spec.clock_mode == "realtime_wall_v1":
            raise ValueError("realtime_wall_v1 requires run_episode or run_realtime_episode, not EpisodeRunner.run")
        info = agent.info()
        if info.needs_imu:
            if self.imu is None:
                raise ValueError("method requests IMU but EpisodeSpec.imu is absent")
            if self.spec.imu.synthesis not in ("causal_backward_v1", "causal_delayed_centered_v2"):
                raise ValueError("online IMU requires causal_backward_v1 or causal_delayed_centered_v2; legacy offline synthesis is not causal")
        self._needs_imu = info.needs_imu
        provide_depth = self.spec.input_mode == "all_gt" or (self.spec.provide_depth and info.needs_depth)
        agent.reset(seed=self.spec.seed, task=self.spec.task)

        state = EpisodeState(pose=self.spec.resolved_start_pose(self.sim.start_pose()))
        state.policy_timing_applied = True
        if self.spec.collision == "navmesh":
            self.sim.set_navigation_anchor(state.pose.position)
        delayed_imu = self.imu is not None and self.spec.imu.synthesis == "causal_delayed_centered_v2"
        if delayed_imu:
            self.imu.sample_until(0., lambda _: state.pose)
        if self.spec.reconstruction_interval is not None:
            self._capture_reconstruction(state, state.pose, 0.0, provide_depth)
            # The t=0 sample duplicates the first decision frame exactly.
            if not delayed_imu:
                state.pending_stream.clear()
            state.next_reconstruction_time = self.spec.reconstruction_interval
        if delayed_imu:
            # Shared initial-rest protocol, including methods that do not
            # request IMU. This consumes episode time before any translation.
            self._advance_stationary(state, 2. / self.spec.imu.frequency, provide_depth, reason="imu_warmup")
        observation = self._capture(state, provide_depth)

        while state.budget_left(self.spec):
            candidate_actions: List[Dict[str, Any]] = []
            selected_candidate_name: Optional[str] = None
            action_observation = observation
            if info.action_space == "uav_macro":
                candidate_actions = self._uav_macro_candidates(state)
                action_observation = replace(
                    observation, action_candidates=candidate_actions
                )
            decision_start_time = float(state.time)
            decision_pose = state.pose.copy()
            planning_started = time.perf_counter()
            setter = getattr(agent, "set_scene_query", None)
            if callable(setter):
                setter(lambda request: self._scene_query(request, state, info, planning_started, observation))
            try:
                raw_action = agent.act(provision_observation(action_observation, info, self.spec.input_mode))
                if not isinstance(raw_action, AgentAction):
                    raise TypeError("agent.act must return AgentAction")
            except Exception as exc:
                elapsed = time.perf_counter() - planning_started
                state.planning_wall_time += elapsed
                if self.spec.clock_mode == "sync_wall":
                    self._advance_stationary(state, elapsed, provide_depth, reason="planning")
                state.termination_reason = "method_error"
                state.failure = {"type": type(exc).__name__, "message": str(exc), "step": observation.step}
                state.action_log.append({"step": observation.step, "time": float(state.time),
                                         "planning_wall_time_s": elapsed, "raw_action": None,
                                         "resolved_action": None, "failure": state.failure})
                self.finalize(state, info)
                raise
            finally:
                if callable(setter):
                    setter(None)
            planning_elapsed = time.perf_counter() - planning_started
            if not np.isfinite(planning_elapsed) or planning_elapsed < 0.0:
                raise RuntimeError("policy wall clock must be finite and monotonic")
            state.planning_wall_time += planning_elapsed
            charged_planning = 0.0
            if self.spec.clock_mode == "sync_wall":
                charged_planning = self._advance_stationary(
                    state, planning_elapsed, provide_depth, reason="planning"
                )
            submission_time = decision_start_time + (
                planning_elapsed if self.spec.clock_mode == "sync_wall" else 0.0
            )
            timing = {
                "snapshot_time_s": float(observation.time),
                "decision_start_time_s": decision_start_time,
                "submission_time_s": submission_time,
                "action_age_at_submission_s": submission_time - float(observation.time),
                "charged_planning_time_s": charged_planning,
                "clock_mode": self.spec.clock_mode,
            }
            if self.spec.clock_mode == "sync_wall" and not state.budget_left(self.spec):
                # Includes DONE: an answer that arrives at/after the deadline is
                # not an earlier completion and its command must never execute.
                state.action_log.append({
                    "step": int(observation.step), "time": float(state.time),
                    "decision_pose": decision_pose.as_list(),
                    "planning_wall_time_s": planning_elapsed, **timing,
                    "raw_action": raw_action.to_dict(), "resolved_action": None,
                    "discarded": True, "discard_reason": "deadline_before_submission",
                    "candidate_actions": candidate_actions, "selected_candidate_name": None,
                })
                state.termination_reason = "max_sim_time"
                break
            decision_diagnostics = None
            if info.emits_decision_diagnostics:
                callback = getattr(agent, "decision_diagnostics", None)
                if not callable(callback):
                    raise RuntimeError(
                        "method declares decision diagnostics but implements no callback"
                    )
                decision_diagnostics = callback()
                if not isinstance(decision_diagnostics, dict):
                    raise RuntimeError("decision diagnostics must be a JSON object")
                try:
                    json.dumps(decision_diagnostics)
                except (TypeError, ValueError) as exc:
                    raise RuntimeError("decision diagnostics must be JSON serializable") from exc
            if candidate_actions:
                allowed = {json.dumps(row["action"], sort_keys=True) for row in candidate_actions}
                actual = json.dumps(raw_action.to_dict(), sort_keys=True)
                if actual not in allowed:
                    raise RuntimeError(
                        "uav_macro agent returned an action outside the benchmark-owned candidate set"
                    )
                selected_candidate_name = next(
                    row["name"]
                    for row in candidate_actions
                    if json.dumps(row["action"], sort_keys=True) == actual
                )
            # Camera-frame actions (pose-free methods) become world targets
            # here; only the runner ever holds the true pose.
            action = resolve_action_frame(raw_action, decision_pose)
            state.action_log.append(
                {
                    "step": int(observation.step),
                    "time": float(state.time),
                    "decision_pose": decision_pose.as_list(),
                    "planning_wall_time_s": float(planning_elapsed),
                    **timing,
                    "discarded": False,
                    "candidate_actions": candidate_actions,
                    "selected_candidate_name": selected_candidate_name,
                    "raw_action": raw_action.to_dict(),
                    "resolved_action": action.to_dict(),
                    **(
                        {"agent_diagnostics": decision_diagnostics}
                        if decision_diagnostics is not None
                        else {}
                    ),
                }
            )
            if action.kind == ActionKind.DONE:
                state.termination_reason = "agent_done"
                break
            if action.kind == ActionKind.CAPTURE:
                if self.spec.clock_mode == "sync_wall" and self.spec.capture_cost == 0.0:
                    self._advance_stationary(state, self.spec.minimum_action_time_s, provide_depth,
                                             reason="zero_cost_capture")
                if state.budget_left(self.spec):
                    observation = self._capture(state, provide_depth)
                continue
            if action.kind == ActionKind.HOVER:
                self._advance_stationary(state, action.duration_s, provide_depth, reason="explicit_hover")
                if state.budget_left(self.spec):
                    observation = self._capture(state, provide_depth)
                continue
            if action.kind == ActionKind.TIMED_TAKEOFF:
                from activebench.sync_takeoff import execute_timed_takeoff
                feedback = execute_timed_takeoff(self, state, action, provide_depth)
                state.action_log[-1]["execution_feedback"] = feedback
                state.pending_action_feedback = feedback
                if state.budget_left(self.spec):
                    observation = self._capture(state, provide_depth)
                continue
            targets = [action.target] if action.kind == ActionKind.MOVE_TO else action.waypoints
            for index, target in enumerate(targets):
                self._move_segment(state, target, provide_depth)
                if not state.budget_left(self.spec):
                    break
                if action.capture_mode == "all" or index == len(targets) - 1:
                    observation = self._capture(state, provide_depth)

        if state.termination_reason is None:
            state.termination_reason = "max_sim_time" if state.time >= self.spec.max_sim_time else "max_captures"
        manifest = self.finalize(state, info)
        if info.native_reconstruction:
            started = time.perf_counter()
            try:
                native = agent.export_reconstruction(self.out_dir / "reconstructions/native")
                manifest["native_reconstruction"] = {
                    "status": "exported", "record": native,
                    "snapshot": "map_at_worker_exit_no_additional_updates",
                    "last_action_discarded": bool(state.action_log and state.action_log[-1].get("discarded")),
                    "export_wall_time_s": time.perf_counter() - started}
            except Exception as exc:
                # Acquisition evidence remains valid; a failed native export
                # must not become a Estimator fallback or an acquisition rerun.
                manifest["native_reconstruction"] = {"status": "failed",
                    "error": "%s: %s" % (type(exc).__name__, exc)}
            save_json(self.out_dir / "manifest.json", manifest)
        return manifest

    def finalize(self, state: EpisodeState, info: MethodInfo) -> Dict[str, Any]:
        """Persist one partially or fully executed episode.

        The normal agent loop calls this when it reaches ``done`` or a budget.
        The stepwise RL pilot uses the same finalizer after its terminal action,
        so it produces exactly the stream and manifest consumed by the ordinary
        reconstruction evaluation rather than a parallel data format.
        """

        transforms_path = export_transforms_json(self.out_dir, self.sim.intrinsics, state.frames)
        reconstruction = None
        if state.reconstruction_frames:
            reconstruction_path = export_transforms_json(
                self.out_dir,
                self.sim.intrinsics,
                state.reconstruction_frames,
                filename="transforms_stream.json",
            )
            reconstruction = {
                "policy": "uniform-time",
                "interval_s": self.spec.reconstruction_interval,
                "streamed_to_agent": self.spec.stream_observations,
                "num_frames": len(state.reconstruction_frames),
                "frames": state.reconstruction_log,
                "transforms": reconstruction_path.name,
            }

        manifest = {
            "method": {
                "name": info.name,
                "needs_depth": info.needs_depth,
                "action_space": info.action_space,
                "pose_access": info.pose_access,
                "needs_rgb": info.needs_rgb,
                "needs_intrinsics": info.needs_intrinsics,
                "needs_imu": info.needs_imu,
                "required_priors": info.required_priors,
                "required_services": info.required_services,
                "implementation": info.implementation,
                "protocol": info.protocol,
                "native_reconstruction": info.native_reconstruction,
            },
            "input_contract": {
                "mode": self.spec.input_mode,
                "rgb": "simulator" if self.spec.input_mode == "all_gt" or info.needs_rgb else "withheld",
                "intrinsics": "simulator_calibration" if self.spec.input_mode == "all_gt" or info.needs_intrinsics else "withheld",
                "pose": "gt" if self.spec.input_mode == "all_gt" or info.pose_access == "gt" else "withheld",
                "depth": "gt" if self.spec.input_mode == "all_gt" or (self.spec.provide_depth and info.needs_depth) else "withheld",
                "imu": "causal_executed_kinematic_sensor" if info.needs_imu else "withheld",
                "oracle_services": {name: ("native_calibrated_depth_sensor" if name.startswith("gleam_")
                                           else static_segment_source(self.spec.scene.habitat.scene_path)
                                           if name == "static_mesh_segment"
                                           else "simulator_gt") for name in info.required_services},
            },
            "seed": self.spec.seed,
            "task": self.spec.task,
            "collision": self.spec.collision,
            "collision_contract": (NAVMESH_COLLISION_CONTRACT
                                   if self.spec.collision == "navmesh" else "free_flight_v1"),
            "collision_horizontal_endpoint_tolerance_m": (
                NAVMESH_HORIZONTAL_ENDPOINT_TOLERANCE_M
                if self.spec.collision == "navmesh" else None),
            "clock": {
                "schema_version": "activebench_clock_v1",
                "mode": self.spec.clock_mode,
                "policy_timing_applied_by_driver": state.policy_timing_applied,
                "scheduling": "synchronous",
                "planning_scope": "entire blocking agent.act call, including policy RPC transport and method-requested oracle queries",
                "excluded_wall_time": ["agent reset/model setup", "scheduled sensor rendering and persistence (oracle queries are charged)",
                                       "candidate provisioning", "diagnostic callback", "final evaluation/export"],
                "minimum_action_time_s": self.spec.minimum_action_time_s,
                "final_sim_time": float(state.time),
                "max_sim_time": self.spec.max_sim_time,
                "capture_cost": self.spec.capture_cost,
                "max_agent_captures": self.spec.max_captures,
                "path_length_m": float(state.path_length),
                "planning_wall_time_s": float(state.planning_wall_time),
                "planning_sim_time_s": sum(row["charged_duration_s"] for row in state.stationary_wait_log
                                           if row["reason"] == "planning"),
                "imu_warmup_time_s": sum(row["charged_duration_s"] for row in state.stationary_wait_log
                                         if row["reason"] == "imu_warmup"),
                "termination_reason": state.termination_reason,
                "unreachable_targets": state.unreachable_targets,
            },
            "stationary_waits": state.stationary_wait_log,
            "captures": state.capture_log,
            "actions": state.action_log,
            "oracle_queries": state.oracle_queries,
            "failure": state.failure,
            "num_captures": state.captures,
            "reconstruction": reconstruction,
            "distractors": [
                {"name": d.name, "object_template": d.object_template, "trajectory": d.trajectory}
                for d in self.spec.scene.distractors
            ],
            "transforms": transforms_path.name,
        }
        if self.imu is not None:
            manifest["imu"] = self.imu.save(self.out_dir, state.time, state.pose)
            if self.spec.imu.synthesis in ("causal_backward_v1", "causal_delayed_centered_v2"):
                manifest["imu"].update({
                    "streamed_to_agent": self._needs_imu,
                    "packet_count": len(self._imu_packet_log),
                    "delivered_unique_samples": self._imu_delivered_count,
                    "delivered_total_rows": sum(p["rows"] for p in self._imu_packet_log),
                    "packets": self._imu_packet_log,
                    "undelivered_samples": len(self.imu.rows) - self._imu_delivered_count,
                })
        if self.spec.scene.humans:
            from activebench.humans import export_humans
            manifest["humans"] = export_humans(self.spec.scene.humans, self.out_dir)
        save_json(self.out_dir / "manifest.json", manifest)
        return manifest

def run_episode(
    spec: EpisodeSpec,
    agent: ActiveAgent,
    out_dir: Path,
    sim: Optional[DynamicSceneSim] = None,
    *,
    workspace_box: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run one episode end to end; creates (and closes) the sim if not given.

    ``workspace_box`` is the launcher's activebench.workspace_box receipt. The realtime owner
    records it as ``runtime.workspace_box``; the synchronous manifest has no runtime section
    and does not record it.
    """

    if spec.clock_mode == "realtime_wall_v1":
        from activebench.realtime_runner import run_realtime_episode
        return run_realtime_episode(spec, agent, out_dir, sim=sim, workspace_box=workspace_box)

    owns_sim = sim is None
    if sim is None:
        sim = DynamicSceneSim(spec.scene)
    try:
        return EpisodeRunner(spec, sim, out_dir).run(agent)
    finally:
        if owns_sim:
            sim.close()
