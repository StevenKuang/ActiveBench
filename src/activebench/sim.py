"""Dynamic scene simulator: Habitat rendering plus time-scripted distractors.

Wraps :class:`activebench.common.habitat_env.HabitatSimWrapper` and adds
kinematic rigid objects whose poses are deterministic functions of sim time.
Any (pose, t) can be rendered with distractors present or parked out of the
scene, which yields clean ground truth and exact distractor masks.
"""

import os
from numbers import Real
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from activebench.distractors import DistractorSpec
from activebench.humans import HumanSpec, AnimatedHuman
from activebench.common.camera import CameraPose
from activebench.common.habitat_env import HabitatEnvConfig, HabitatSimWrapper

# Depth difference (meters) above which a pixel is attributed to a distractor.
MASK_DEPTH_EPS = 0.005

# Shared floor-routing contract, not a 3D obstacle clearance guarantee.
NAVMESH_COLLISION_CONTRACT = "navmesh_horizontal_endpoints_v2"
NAVMESH_HORIZONTAL_ENDPOINT_TOLERANCE_M = 1e-4

# Parked distractors live far below the scene so they cannot appear in renders.
_PARK_BASE = np.array([0.0, -1000.0, 0.0])
_PARK_SPACING = np.array([10.0, 0.0, 0.0])


@dataclass
class DynamicSceneConfig:
    """Scene, distractor set, and trajectory seed for one benchmark scene."""

    habitat: HabitatEnvConfig
    distractors: List[DistractorSpec] = field(default_factory=list)
    trajectory_seed: int = 0
    humans: List[HumanSpec] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len({h.name for h in self.humans}) != len(self.humans):
            raise ValueError("human names must be unique")
        # Kinematic rigid objects require physics support in the simulator.
        self.habitat.enable_physics = True


def _ensure_nvidia_egl_vendor() -> None:
    """Prefer NVIDIA's EGL vendor when a conda env ships mesa EGL libraries.

    Conda CUDA toolchains pull in a mesa-based glvnd stack whose device list
    hides the NVIDIA GPU from Habitat's windowless EGL context. Pinning the
    vendor file restores direct rendering; users can override by setting the
    variable themselves.
    """

    if "__EGL_VENDOR_LIBRARY_FILENAMES" in os.environ:
        return
    prefix = os.environ.get("CONDA_PREFIX", "")
    nvidia_json = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if prefix and nvidia_json.exists():
        if list(Path(prefix, "lib").glob("libEGL_anaconda_mesa*")):
            os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(nvidia_json)


class DynamicSceneSim:
    """Habitat renderer over a 4D scene: static stage + scripted distractors."""

    def __init__(self, config: DynamicSceneConfig) -> None:
        self._scene_owner = threading.get_ident()
        _ensure_nvidia_egl_vendor()
        self.config = config
        self.env = HabitatSimWrapper(config.habitat)
        self.intrinsics = config.habitat.intrinsics
        self._objects: List[Any] = []
        self._sensor_sims = {}
        # Cache the static bounds before any dynamic body enlarges the graph BB.
        self._static_aabb = self.scene_aabb()
        try:
            self._spawn_distractors()
            self._humans = [AnimatedHuman(self.env.sim, spec) for spec in config.humans]
        except Exception:
            self.env.close()
            raise

    def _spawn_distractors(self) -> None:
        if not self.config.distractors:
            return
        import habitat_sim  # noqa: F401  (available because env imported it)

        sim = self.env.sim
        template_manager = sim.get_object_template_manager()
        object_manager = sim.get_rigid_object_manager()
        for index, spec in enumerate(self.config.distractors):
            handles = self._resolve_template(template_manager, spec.object_template)
            if spec.scale is not None:
                template = template_manager.get_template_by_handle(handles)
                template.scale = np.full(3, float(spec.scale))
                template_manager.register_template(template, handles)
            obj = object_manager.add_object_by_template_handle(handles)
            if obj is None:
                raise RuntimeError(
                    "failed to spawn distractor %r from template %r" % (spec.name, handles)
                )
            obj.motion_type = self.env.habitat_sim.physics.MotionType.KINEMATIC
            obj.translation = (_PARK_BASE + index * _PARK_SPACING).tolist()
            self._objects.append(obj)
            spec.build_trajectory(seed=self.config.trajectory_seed + index)

    @staticmethod
    def _resolve_template(template_manager: Any, template: str) -> str:
        """Load/lookup an object template, accepting a path or a handle substring."""

        path = Path(template).expanduser()
        if path.suffix == ".json" and path.exists():
            template_manager.load_configs(str(path.parent))
            return str(path)
        handles = template_manager.get_template_handles(template)
        if not handles:
            raise FileNotFoundError(
                "no object template matches %r; pass an .object_config.json path "
                "or a handle substring of an already-loaded template" % template
            )
        return handles[0]

    def _pose_distractors(self, t: float, clean: bool) -> None:
        import magnum as mn

        for index, (spec, obj) in enumerate(zip(self.config.distractors, self._objects)):
            if clean:
                obj.translation = (_PARK_BASE + index * _PARK_SPACING).tolist()
                continue
            position, yaw = spec.build_trajectory().pose_at(t)
            obj.translation = position.tolist()
            obj.rotation = mn.Quaternion.rotation(mn.Rad(yaw), mn.Vector3.y_axis())

    def _assert_scene_owner(self) -> None:
        # Fixtures constructing an object without Habitat may bind on first use.
        if not hasattr(self, "_scene_owner"):
            self._scene_owner = threading.get_ident()
        if threading.get_ident() != self._scene_owner:
            raise RuntimeError("dynamic scene access outside simulator owner")

    def collision_obstacles(self, start_s: float, end_s: float) -> List[Dict[str, Any]]:
        """Pure host-owner envelopes over the supplied executed time interval.

        This never moves actors, cameras or physics. Rigid trajectories are
        enclosed by a speed-bound chord tube; yaw uses a local-origin bounding
        sphere so an intermediate rotation cannot escape endpoint AABBs.
        Human bounds use the declared gait/body envelope, not skinned triangles.
        Unsupported trajectories raise instead of silently dropping an actor.
        """
        self._assert_scene_owner()
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
               for value in (start_s, end_s)):
            raise ValueError('collision interval must be finite with 0 <= start <= end')
        try:
            start_s, end_s = float(start_s), float(end_s)
        except (OverflowError, ValueError):
            raise ValueError('collision interval must be finite with 0 <= start <= end') from None
        if not np.isfinite(start_s) or not np.isfinite(end_s) or not 0 <= start_s <= end_s:
            raise ValueError('collision interval must be finite with 0 <= start <= end')
        from activebench.distractors import WaypointPatrol, CircleOrbit, make_trajectory
        from activebench.humans import RecordedHumanTrajectory
        if len(self.config.distractors) != len(self._objects):
            raise RuntimeError('collision actor roster differs from spawned rigid objects')
        if len(self.config.humans) != len(getattr(self, '_humans', [])):
            raise RuntimeError('collision actor roster differs from spawned humans')
        result = []
        dt = float(end_s - start_s)
        for index, (spec, obj) in enumerate(zip(self.config.distractors, self._objects)):
            trajectory = getattr(spec, '_built', None)
            if trajectory is None:
                # Do not populate a spec cache during this read-only query.
                trajectory = make_trajectory(spec.trajectory, seed=self.config.trajectory_seed + index)
            if isinstance(trajectory, WaypointPatrol):
                speed = float(trajectory.speed)
            elif isinstance(trajectory, CircleOrbit):
                speed = abs(float(trajectory.angular_speed)) * float(trajectory.radius)
            else:
                raise ValueError('unsupported rigid collision trajectory: ' + type(trajectory).__name__)
            a, yaw_a = trajectory.pose_at(start_s)
            b, yaw_b = trajectory.pose_at(end_s)
            a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
            local = np.asarray([list(obj.aabb.min), list(obj.aabb.max)], dtype=float)
            if (local.shape != (2, 3) or not np.isfinite(local).all() or
                    np.any(local[1] < local[0]) or not np.isfinite(speed) or speed < 0 or
                    a.shape != (3,) or b.shape != (3,) or not np.isfinite([a, b]).all() or
                    not np.isfinite([yaw_a, yaw_b]).all()):
                raise ValueError('invalid rigid collision shape or motion')
            corners = np.asarray([[local[x, 0], local[y, 1], local[z, 2]]
                                  for x in (0, 1) for y in (0, 1) for z in (0, 1)])
            def world_bounds(position, yaw):
                c, v = np.cos(yaw), np.sin(yaw)
                rotation = np.asarray([[c, 0., v], [0., 1., 0.], [-v, 0., c]])
                points = corners @ rotation.T + position
                return [points.min(axis=0).tolist(), points.max(axis=0).tolist()]
            # For a v-Lipschitz path p(u), distance from its endpoint chord is
            # <= 2*v*dt*u*(1-u) <= v*dt/2. This includes waypoint reversal and
            # complete orbits without sampling outside [start_s,end_s].
            padding = speed * dt / 2.
            radius = None
            endpoint_bounds = [world_bounds(a, yaw_a), world_bounds(b, yaw_b)]
            straight_waypoint = False
            if isinstance(trajectory, WaypointPatrol) and dt > 0:
                # Chord-length equality alone is insufficient near floating
                # point tolerance: also exclude every interior waypoint/reversal
                # event. Endpoint heading jumps are covered by the two shapes.
                length = trajectory._path_length
                period = length if trajectory.mode == 'loop' else 2. * length
                offsets = trajectory._cum
                if trajectory.mode == 'pingpong':
                    offsets = np.concatenate([offsets, 2. * length - offsets])
                d0, d1 = (start_s + trajectory.phase) * speed, (end_s + trajectory.phase) * speed
                internal_event = any(
                    offset + (np.floor((d0 - offset) / period) + 1.) * period < d1
                    for offset in offsets)
                tolerance = 32 * np.finfo(float).eps * max(1., np.linalg.norm(a), np.linalg.norm(b), speed*dt)
                straight_waypoint = (not internal_event and
                    abs(float(np.linalg.norm(b-a)) - speed*dt) <= tolerance)
            if dt == 0:
                lo, hi = np.asarray(endpoint_bounds[0]) - a
                rotation_model = 'instantaneous_rotated_local_aabb'
            elif straight_waypoint:
                offsets_a = np.asarray(endpoint_bounds[0]) - a
                offsets_b = np.asarray(endpoint_bounds[1]) - b
                lo, hi = np.minimum(offsets_a[0], offsets_b[0]), np.maximum(offsets_a[1], offsets_b[1])
                rotation_model = 'straight_waypoint_endpoint_heading_aabb_union'
            elif trajectory.face_motion:
                radius = float(np.linalg.norm(corners, axis=1).max())
                lo, hi = np.full(3, -radius), np.full(3, radius)
                rotation_model = 'conservative_local_origin_bounding_sphere_aabb'
            else:
                lo, hi = local
                rotation_model = 'fixed_zero_yaw_local_aabb'
            result.append(dict(id='rigid:' + spec.name,
                bounds_start=[(a + lo - padding).tolist(), (a + hi + padding).tolist()],
                bounds_end=[(b + lo - padding).tolist(), (b + hi + padding).tolist()],
                approximation=dict(kind='conservative_rigid_interval_proxy_v1',
                    interval_s=[float(start_s), float(end_s)],
                    motion='endpoint_chord_plus_speed_dt_over_2', speed_bound_m_s=speed,
                    chord_padding_m=padding, rotation=rotation_model,
                    local_origin_sphere_radius_m=radius, local_aabb_scaled=local.tolist(),
                    endpoint_world_aabbs=endpoint_bounds,
                    scope='evaluator_only; no actor or camera mutation')))
        for human in getattr(self, '_humans', []):
            spec, trajectory = human.spec, human.trajectory
            if not isinstance(trajectory, RecordedHumanTrajectory):
                raise ValueError('unsupported human collision trajectory: ' + type(trajectory).__name__)
            times, positions = trajectory.data[:2]
            # Linear interpolation remains inside the convex hull of endpoint
            # and interior recording knots. No pose query after end_s occurs.
            a, _ = trajectory.pose_at(start_s)
            b, _ = trajectory.pose_at(end_s)
            interior = positions[(times > start_s) & (times < end_s), trajectory.index]
            points = np.vstack([a, interior, b])
            radius, height = float(spec.body_radius), float(spec.body_height)
            if not np.isfinite(points).all() or not np.isfinite([radius, height]).all() or min(radius, height) <= 0:
                raise ValueError('invalid human collision body envelope')
            grounded = getattr(spec, 'grounding', None) is not None
            floor_delta = float(spec.visual_floor_offset) if grounded else 0.
            if not np.isfinite(floor_delta):
                raise ValueError('invalid human visual floor delta')
            bounds = [(points.min(axis=0) + [-radius, floor_delta, -radius]).tolist(),
                      (points.max(axis=0) + [radius, height + floor_delta, radius]).tolist()]
            approximation = dict(kind='conservative_recorded_human_interval_body_box_v1',
                interval_s=[float(start_s), float(end_s)],
                body_radius_m=radius, body_height_m=height,
                geometry='declared gait/body envelope above recording floor points; not skinned mesh',
                center_motion='convex hull of interval endpoint and interior recording knots',
                scope='evaluator_only; no actor, joint or camera mutation')
            if grounded:
                approximation.update(floor_delta_m=floor_delta,
                    grounding_schema=spec.grounding['schema'],
                    geometry='declared grounded gait/body envelope above visual floor; not skinned mesh')
            result.append(dict(id='human:' + spec.name, bounds_start=bounds,
                bounds_end=[list(bounds[0]), list(bounds[1])],
                approximation=approximation))
        return result

    def _observer_actor_display(self, t: float) -> Dict[str, Any]:
        """Actual owner-read bounds, exclusively for the optional GT viewer."""
        self._assert_scene_owner()
        if len(self._objects) + len(self._humans) > 64:
            raise ValueError("observer actor roster exceeds64")
        actors = []
        for spec, obj in zip(self.config.distractors, self._objects):
            transform = np.array(obj.transformation, dtype=float)
            bounds = np.asarray([list(obj.aabb.min), list(obj.aabb.max)], dtype=float)
            center = np.eye(4); center[:3, 3] = bounds.mean(axis=0)
            actors.append(dict(id='rigid:' + spec.name, kind='rigid',
                T_world_actor=(transform @ center).tolist(), size_xyz=(bounds[1] - bounds[0]).tolist(),
                representation='rigid_bounds'))
        for human in self._humans:
            spec = human.spec
            root = np.array(human.obj.transformation, dtype=float)
            envelope = np.eye(4)
            if getattr(spec, 'grounding', None) is not None:
                floor, _ = human.trajectory.pose_at(t)
                envelope[:3, 3] = np.asarray(floor, dtype=float) + [0., spec.visual_floor_offset + spec.body_height / 2, 0.]
                center_policy = 'world_upright_recorded_floor_plus_visual_floor_delta_plus_half_body_height'
            else:
                envelope[:3, 3] = root[:3, 3] + [0., spec.body_height / 2 - spec.root_height, 0.]
                center_policy = 'world_upright_actual_root_minus_declared_root_height_plus_half_body_height'
            actors.append(dict(id='human:' + spec.name, kind='human',
                T_world_actor=envelope.tolist(), T_world_root=root.tolist(),
                size_xyz=[2 * spec.body_radius, spec.body_height, 2 * spec.body_radius],
                representation='human_body_envelope',
                center_policy=center_policy))
        # Use the same strict CPU contract as the independent file observer.
        from activebench.ros_observer import actor_display
        return actor_display(dict(schema='observer_actor_display_v1', frame='habitat_yup',
            scene_time_s=float(t), actors=actors))

    def advance_scene(self, t: float) -> Dict[str, Any]:
        """Pose live actors at an actual owner-selected time, without rendering.

        This does not mutate the camera or integrate unobserved physics. Actors
        remain the declared deterministic trajectories sampled at this time.
        """
        self._assert_scene_owner()
        if not np.isfinite(t) or t < 0:
            raise ValueError("scene time must be finite and nonnegative")
        self._pose_distractors(t, clean=False)
        for human in self._humans:
            human.pose_at(t)
        self._scene_time = float(t)
        result = dict(scene_time_s=float(t), distractor_count=len(self._objects), human_count=len(self._humans))
        if os.environ.get('ACTIVEBENCH_OBSERVER_ACTORS') == '1':
            previous = getattr(self, '_observer_actor_time', None)
            if previous is None or t < previous or t - previous >= .1 - 1e-9:
                self._observer_actor_time = float(t)
                try:
                    result['actor_display'] = self._observer_actor_display(t)
                except Exception as exc:
                    result['actor_display_error'] = dict(type=type(exc).__name__[:128], message=str(exc)[:1024])
        return result

    def observe(
        self,
        pose: CameraPose,
        t: float,
        include_clean: bool = False,
        include_mask: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Render the scene at (pose, t).

        Returns ``rgb`` and ``depth`` with distractors posed at time ``t``.
        With ``include_clean``/``include_mask``, adds ``rgb_clean``,
        ``depth_clean``, and a boolean ``distractor_mask`` (True on pixels the
        distractors changed, judged by depth difference).
        """

        self.advance_scene(t)
        full = self.env.render(pose)
        result: Dict[str, np.ndarray] = {"rgb": full["rgb"], "depth": full["depth"]}
        if include_clean or include_mask:
            try:
                return self._observe_evaluator_passes(pose, t, full, result, include_mask)
            finally:
                # Evaluator-only views must never leave the live scene parked.
                self.advance_scene(t)
        return result

    def _observe_evaluator_passes(self, pose, t, full, result, include_mask):
        # With humans hidden, object-only depth identifies visible human
        # pixels, including human/object occlusions, without GT to planners.
        for human in self._humans:
            human.park()
        objects_only = self.env.render(pose) if include_mask and self._humans else full
        self._pose_distractors(t, clean=True)
        clean = self.env.render(pose)
        result["rgb_clean"] = clean["rgb"]
        result["depth_clean"] = clean["depth"]
        if include_mask:
            result["distractor_mask"] = (
                np.abs(full["depth"] - clean["depth"]) > MASK_DEPTH_EPS
            )
            if self._humans:
                human_mask = np.abs(full["depth"] - objects_only["depth"]) > MASK_DEPTH_EPS
                result["human_mask"] = human_mask & result["distractor_mask"]
                result["object_mask"] = result["distractor_mask"] & ~result["human_mask"]
        return result

    def query_depth(self, pose: CameraPose, t: float) -> np.ndarray:
        """Temporary oracle view; preserve the executed camera and scene state."""
        self._assert_scene_owner()
        previous_scene_time = getattr(self, "_scene_time", None)
        camera = self.env.agent.get_state()
        current_pose = self.env.current_pose.copy() if self.env.current_pose is not None else None
        objects = [(obj.translation, obj.rotation) for obj in self._objects]
        humans = [(h.obj.transformation, h.obj.joint_positions.copy())
                  for h in getattr(self, "_humans", [])]
        try:
            return self.observe(pose, t)["depth"].copy()
        finally:
            self.env.agent.set_state(camera, reset_sensors=False)
            self.env.current_pose = current_pose
            for obj, (translation, rotation) in zip(self._objects, objects):
                obj.translation = translation
                obj.rotation = rotation
            for human, (transform, joints) in zip(getattr(self, "_humans", []), humans):
                human.obj.joint_positions = joints
                human.obj.transformation = transform
            self._scene_time = previous_scene_time

    def sensor_depth(self, pose: CameraPose, t: float, profile: str) -> np.ndarray:
        """Render a declared physical sensor with its native calibration."""
        from dataclasses import replace

        profiles = {"gleam_ring": (256, 32, 90.),
                    "gleam_collision": (40, 40, float(np.degrees(np.arctan(40 / 256))))}
        if profile not in profiles:
            raise ValueError("unsupported physical sensor profile")
        if profile not in self._sensor_sims:
            w, h, hfov = profiles[profile]
            habitat = replace(self.config.habitat, width=w, height=h, hfov=hfov,
                              near_plane=.001, far_plane=2_000_000.)
            self._sensor_sims[profile] = DynamicSceneSim(replace(self.config, habitat=habitat))
        return self._sensor_sims[profile].observe(pose, t)["depth"].copy()

    def static_mesh_segment(self, start, end):
        """GT triangle hits in the loaded stage's collision mesh; no margin."""
        if str(self.env.scene_path).endswith((".gs.ply", ".3dgs.ply")):
            raise ValueError("this method requires a static triangle mesh; a GS-only stage supplies none")
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        if start.shape != (3,) or end.shape != (3,) or not np.isfinite([start, end]).all():
            raise ValueError("segment endpoints must be finite 3-vectors")
        length = float(np.linalg.norm(end - start))
        if length < 1e-6:
            return []
        ray = self.env.habitat_sim.geo.Ray(start, (end - start) / length)
        hits = self.env.sim.cast_ray(ray, max_distance=length)
        # Use Habitat's exported stage ID. Dynamic rigid objects are not part of
        # the static GT mesh passed to the released MAGICIAN implementation.
        return [list(hit.point) for hit in hits.hits
                if hit.object_id == self.env.habitat_sim.stage_id and hit.ray_distance < length]

    def render_clean(self, pose: CameraPose) -> Dict[str, np.ndarray]:
        """Render distractor-free ground truth at a pose (time-invariant)."""

        self._pose_distractors(0.0, clean=True)
        for human in self._humans:
            human.park()
        return self.env.render(pose)

    def scene_aabb(self) -> np.ndarray:
        """Return the stage bounding box in world coordinates, shape (2, 3).

        Mesh stages report their geometry AABB from the scene graph. Gaussian-
        splat (``.gs.ply``) stages render via CUDA and carry no mesh scene-graph
        geometry, so that cumulative bounding box is degenerate (all zeros); in
        that case fall back to the navmesh bounds, which bracket the walkable
        extent. The navmesh only covers the floor, so pad the vertical span to
        bracket plausible room height (methods size their free-space grid from
        this box).
        """

        if hasattr(self, "_static_aabb"):
            return self._static_aabb.copy()
        bb = self.env.sim.get_active_scene_graph().get_root_node().cumulative_bb
        aabb = np.array([list(bb.min), list(bb.max)], dtype=np.float64)
        degenerate = (
            not np.all(np.isfinite(aabb))
            or float(np.prod(aabb[1] - aabb[0])) <= 0.0
        )
        if degenerate:
            pathfinder = self.env.sim.pathfinder
            if getattr(pathfinder, "is_loaded", False):
                lo, hi = pathfinder.get_bounds()
                aabb = np.array([list(lo), list(hi)], dtype=np.float64)
                aabb[0, 1] -= 0.5  # a little below the floor
                aabb[1, 1] += 3.0  # bracket a room's height above the floor
        return aabb

    def workspace_aabb(self):
        """Workspace bounds delivered to methods as ``scene_bbox``, with a provenance label.

        Mesh stages: the static scene-graph AABB. GS-only stages: rule gs_stage_workspace_v1
        (activebench.gs_workspace): navmesh x/z padded by 0.5 m, the floor 0.5 m below the navmesh,
        and the ceiling taken from the stage's opaque splats above the walkable column.
        A scene that declares ``habitat.workspace_aabb`` (scene_declared_workspace_v1) gets that box instead.
        ``scene_aabb`` keeps its historical navmesh fallback for proxy and reference builders.
        """
        if hasattr(self, "_workspace"):
            return self._workspace[0].copy(), dict(self._workspace[1])
        declared = getattr(self.config.habitat, "workspace_aabb", None)
        if declared is not None:
            from activebench.gs_workspace import declared_workspace
            box, receipt = declared_workspace(declared)
            self._workspace = (box.copy(), dict(receipt, source="scene_declared_workspace_v1"))
            return box.copy(), dict(self._workspace[1])
        aabb = self.scene_aabb()
        # Decide by the stage file, not the live scene graph: spawned actors make a GS graph non-degenerate.
        if not str(self.env.scene_path).endswith((".gs.ply", ".3dgs.ply")):
            result = (aabb, dict(source="simulator_scene_aabb_gt"))
        else:
            from activebench.gs_workspace import gs_workspace_aabb, read_gs_positions
            pathfinder = self.env.sim.pathfinder
            if not getattr(pathfinder, "is_loaded", False):
                raise ValueError("GS-only stage without a navmesh has no declared workspace rule")
            lo, hi = pathfinder.get_bounds()
            xyz, opacity = read_gs_positions(self.env.scene_path)
            box, receipt = gs_workspace_aabb(xyz, opacity, list(lo), list(hi))
            result = (box, dict(receipt, source="gs_stage_workspace_aabb_gt_v1"))
        self._workspace = (result[0].copy(), dict(result[1]))
        return result[0].copy(), dict(result[1])

    def start_pose(self) -> CameraPose:
        """Return Habitat's default camera pose for the scene."""

        return self.env.current_camera_pose()

    def set_navigation_anchor(self, xyz) -> None:
        """Pin routing/snapping to the navmesh island containing ``xyz``.

        A flying camera's 3D-nearest navmesh point can belong to a
        disconnected island (window sills, outdoor patches), which would
        make every route from it "unreachable". Anchoring on the episode
        start island removes that snap ambiguity.
        """

        self._nav_island = -1
        pathfinder = self.env.sim.pathfinder
        if not pathfinder.is_loaded:
            return
        snapped = np.asarray(pathfinder.snap_point(np.asarray(xyz, dtype=np.float32)))
        if np.isfinite(snapped).all():
            self._nav_island = int(pathfinder.get_island(snapped.astype(np.float32)))

    def snap_navigable(self, xyz) -> Optional[np.ndarray]:
        """Nearest navmesh (floor) point to ``xyz``, or None if unresolvable.

        Honors the island pinned by :meth:`set_navigation_anchor`.
        """

        pathfinder = self.env.sim.pathfinder
        if not pathfinder.is_loaded:
            return None
        point = np.asarray(pathfinder.snap_point(
            np.asarray(xyz, dtype=np.float32),
            island_index=getattr(self, "_nav_island", -1),
        ))
        return point.astype(np.float64) if np.isfinite(point).all() else None

    def navmesh_route(self, start_xyz, end_xyz):
        """Shortest navigable floor route between two points.

        Returns ``(points, length)`` — a polyline of at least the two snapped
        endpoints and its geodesic length — or None when either endpoint
        cannot be snapped to the navmesh, a horizontal snap exceeds the
        numerical endpoint tolerance, or no path connects them. Camera height
        is intentionally unrestricted by this floor-routing contract.
        """

        start = self.snap_navigable(start_xyz)
        end = self.snap_navigable(end_xyz)
        if start is None or end is None:
            return None
        for requested, snapped in ((start_xyz, start), (end_xyz, end)):
            horizontal_distance = np.linalg.norm(
                np.asarray(requested, dtype=np.float64)[[0, 2]] - snapped[[0, 2]])
            if (not np.isfinite(horizontal_distance)
                    or horizontal_distance > NAVMESH_HORIZONTAL_ENDPOINT_TOLERANCE_M):
                return None

        import habitat_sim

        path = habitat_sim.ShortestPath()
        path.requested_start = start.astype(np.float32)
        path.requested_end = end.astype(np.float32)
        pathfinder = self.env.sim.pathfinder
        if not pathfinder.find_path(path) or not np.isfinite(path.geodesic_distance):
            return None
        points = np.asarray(path.points, dtype=np.float64)
        if len(points) < 2:
            points = np.stack([start, end])
        return points, float(path.geodesic_distance)

    def sample_navigable_points(
        self, count: int, seed: int, anchor_xyz=None
    ) -> Optional[np.ndarray]:
        """Seeded navmesh floor samples for benchmark-owned candidate pools.

        With ``anchor_xyz`` the samples are kept on the anchor's navmesh
        island (scenes expose disconnected patches, e.g. terrain seen
        through windows, which would be unreachable pool candidates). If the
        island cannot be filled, remaining slots fall back to unfiltered
        samples rather than shrinking the pool.
        """

        pathfinder = self.env.sim.pathfinder
        if not pathfinder.is_loaded:
            return None
        pathfinder.seed(int(seed))
        island = None
        if anchor_xyz is not None:
            snapped = self.snap_navigable(anchor_xyz)
            if snapped is not None:
                island = int(pathfinder.get_island(snapped.astype(np.float32)))
        points = []
        tries = 0
        while len(points) < count and tries < 50 * count:
            tries += 1
            point = np.asarray(pathfinder.get_random_navigable_point(), dtype=np.float64)
            if not np.isfinite(point).all():
                continue
            if island is not None and island >= 0:
                if int(pathfinder.get_island(point.astype(np.float32))) != island:
                    continue
            points.append(point)
        while len(points) < count:
            point = np.asarray(pathfinder.get_random_navigable_point(), dtype=np.float64)
            if np.isfinite(point).all():
                points.append(point)
        return np.stack(points) if points else None

    def close(self) -> None:
        for sensor_sim in self._sensor_sims.values():
            sensor_sim.close()
        self.env.close()
