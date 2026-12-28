"""Shared preparation samplers for cube and regional evaluation catalogs.

Extracted without algorithm changes from build_uniform_eval_set.py and
build_shared_eval_set.py. Their historical command line entry points re-export
these exact helpers; the campaign editor uses the same implementation from an
installed package. Fixed editor targets and corrected labels are separate.
"""
from dataclasses import dataclass, field
from typing import Dict, List
import time
import numpy as np
from activebench.common.camera import CameraPose
from activebench.common.transforms_export import frame_from_pose
from activebench.episode import EpisodeSpec
from activebench.sim import MASK_DEPTH_EPS, DynamicSceneSim
from activebench.eval.geometry import unproject_depth_cv
from activebench.eval.shared_eval import (
    DEFAULT_CLEAN_MARGIN_M, DEFAULT_SEVERE_THRESHOLD, aim_at,
    candidate_orientations, certify_clean, farthest_point_indices,
    route_biased_positions, select_two_pole, sweep_centers,
)


# Sampling the navmesh densely and thinning by farthest-point gives an even
# spread; a plain random draw clumps.
NAV_SAMPLES = 4000


def farthest_points(points: np.ndarray, count: int) -> np.ndarray:
    """Indices of up to ``count`` points in greedy farthest-point order.

    Returning fewer than requested is fine; returning them *unordered* is not.
    An earlier version short-circuited to ``arange`` whenever ``count`` reached
    the input size, which silently handed back navmesh sampling order -- so a
    caller that over-requests a ranked pool and then keeps a prefix got an
    arbitrary subset with no spreading at all. The prefix-stability this
    function promises has to hold in that branch too, so the greedy loop now
    always runs.
    """

    count = min(int(count), len(points))
    if count <= 0:
        return np.asarray([], dtype=int)
    picked = [int(np.argmax(np.linalg.norm(points - points.mean(0), axis=1)))]
    distances = np.linalg.norm(points - points[picked[0]], axis=1)
    distances[picked[0]] = -1.0
    for _ in range(count - 1):
        nxt = int(np.argmax(distances))
        picked.append(nxt)
        distances = np.minimum(distances, np.linalg.norm(points - points[nxt], axis=1))
        # Never re-pick: duplicate coordinates would otherwise tie at distance 0.
        distances[picked] = -1.0
    return np.asarray(picked)


def view_is_valid(depth: np.ndarray, min_valid_frac: float) -> bool:
    """True when the camera actually saw geometry over enough of the frame.

    A ray that escapes the scene returns depth 0. A view that is mostly escape
    is not a reconstruction test: both the GT and any reconstruction render
    nothing there, so the matching region is free score. At the limit -- no
    valid depth at all -- ``psnr()`` hits its ``99.0`` identical-images sentinel
    and contributes a per-view constant to every model ever scored.
    """

    return float((np.asarray(depth) > 0.0).mean()) >= min_valid_frac


def standing_points(
    sim: DynamicSceneSim,
    surface: np.ndarray,
    count: int,
    min_clearance: float,
    seed: int,
    eye_height: float,
    band: float,
    pool: int = 0,
    clearance_floor: float = 0.4,
) -> np.ndarray:
    """Evenly spread navigable positions that keep clear of walls and furniture.

    Clearance is horizontal distance to surface samples lying within ``band``
    metres of eye height. Restricting to that slab is what makes the measure
    mean anything: projecting the whole cloud to the ground plane would include
    the floor and ceiling, which blanket the entire footprint and drive the
    nearest-surface distance to zero everywhere -- the filter would then keep
    only positions over gaps in the surface sampling.

    ``pool`` returns that many *ranked* candidates instead of exactly ``count``,
    so the caller can walk the ranking and skip points whose panorama escapes
    the scene. The greedy farthest-point order is built incrementally, so its
    first ``count`` entries do not depend on how many were requested: with no
    rejections the selection is identical to asking for ``count`` directly.
    """

    nav = sim.sample_navigable_points(NAV_SAMPLES, seed=seed)
    if nav is None or len(nav) == 0:
        raise RuntimeError("navmesh sampling returned no points")

    want = max(int(count), int(pool))

    if len(surface):
        from scipy.spatial import cKDTree

        # 4.9M GT surface samples: a strided subset resolves clearance to well
        # under the tolerance we care about and builds the tree in a blink.
        thinned = surface[:: max(1, len(surface) // 400_000)]
        eye_y = float(np.median(nav[:, 1])) + eye_height
        slab = thinned[np.abs(thinned[:, 1] - eye_y) <= band]
        if len(slab) < 100:
            print(
                "[uniform-eval] WARN only %d surface samples within %.2f m of eye "
                "height %.2f m; clearance filter disabled" % (len(slab), band, eye_y),
                flush=True,
            )
            return nav[farthest_points(nav, want)]
        tree = cKDTree(slab[:, [0, 2]])
        clearance, _ = tree.query(nav[:, [0, 2]])
        # Adaptive threshold. A fixed clearance is scene-dependent: in a
        # furnished room almost nothing clears 0.75 m, and the survivors are
        # the middles of the few open areas -- a candidate pool too small and
        # too clustered to spread over, whatever the sampler does afterwards.
        # So take the LARGEST threshold that still supplies a full pool, and
        # clamp it to the requested clearance above and to a physical floor
        # below (the same 0.4 m the route audit calls "clear of obstacles").
        # Open scenes are unaffected: the quantile lands above min_clearance
        # and the clamp restores the original behaviour exactly.
        quantile = float(np.quantile(clearance, max(0.0, 1.0 - want / len(nav))))
        threshold = float(np.clip(quantile, clearance_floor, min_clearance))
        keep = clearance >= threshold
        if int(keep.sum()) < count:
            order = np.argsort(-clearance)[: max(count, 1)]
            print(
                "[uniform-eval] WARN only %d/%d navigable points clear the %.2f m "
                "floor; falling back to the %d most-clear points (min %.2f m)"
                % (int(keep.sum()), len(nav), threshold, len(order),
                   float(clearance[order].min())),
                flush=True,
            )
            nav = nav[order]
        else:
            if threshold < min_clearance - 1e-9:
                print(
                    "[uniform-eval] clearance relaxed %.2f -> %.2f m to supply "
                    "%d candidates (%d/%d navigable points pass)"
                    % (min_clearance, threshold, want, int(keep.sum()), len(nav)),
                    flush=True,
                )
            nav = nav[keep]
    return nav[farthest_points(nav, want)]


# The six cube-face directions as (yaw, pitch) in degrees. Four horizontal
# faces at 90 deg spacing plus straight up and straight down; at a 90 deg
# square FOV these tile the whole sphere with no gaps and no overlap. The
# benchmark's poses are OpenGL-style (-Z view), so +pitch looks up, matching
# the shared catalog's "lookup" stratum convention.
CUBE_DIRECTIONS = (
    ("front", 0.0, 0.0),
    ("right", 90.0, 0.0),
    ("back", 180.0, 0.0),
    ("left", 270.0, 0.0),
    ("up", 0.0, 90.0),
    ("down", 0.0, -90.0),
)


def cube_poses(centers: np.ndarray, eye_height) -> List[CameraPose]:
    """The six cube-face views at every standing point, in point-major order.

    ``eye_height`` is metres above the navigable floor, either one value for
    every centre or one per centre.
    """

    heights = np.broadcast_to(np.asarray(eye_height, dtype=float), (len(centers),))
    poses: List[CameraPose] = []
    for center, height in zip(centers, heights):
        eye = [float(center[0]), float(center[1]) + float(height), float(center[2])]
        for _, yaw_deg, pitch_deg in CUBE_DIRECTIONS:
            poses.append(
                CameraPose.from_xyz_yaw_pitch(
                    eye, yaw=np.radians(yaw_deg), pitch=np.radians(pitch_deg)
                )
            )
    return poses


def _central_depth(depth: np.ndarray, frac: float = 0.1) -> float:
    """Median valid depth in a central box: the perpendicular range of the view.

    The median over a whole 90 deg frame is dominated by oblique rays and
    overstates the distance to a flat surface; the centre of an up- or
    down-facing view looks straight at the ceiling or the floor.
    """

    h, w = depth.shape[:2]
    dy, dx = max(1, int(h * frac / 2)), max(1, int(w * frac / 2))
    patch = depth[h // 2 - dy: h // 2 + dy, w // 2 - dx: w // 2 + dx]
    valid = patch[patch > 0.0]
    return float(np.median(valid)) if valid.size else 0.0


def mid_height_correction(
    sim,
    center: np.ndarray,
    height: float,
    limits=(0.4, 3.0),
) -> float:
    """Attempt to center camera height using rendered up/down depth probes.

    This assumes the probes measure a meaningful floor and ceiling. Missing or
    out-of-range corrections fall back to the supplied height; plausible numeric
    depths alone do not establish a physical midpoint. The archived GS catalogs
    retain an unresolved depth/height issue and require independent validation.
    """

    probe = cube_poses(np.asarray([center]), height)
    up_depth = _central_depth(sim.observe(probe[4], 0.0)["depth"])
    down_depth = _central_depth(sim.observe(probe[5], 0.0)["depth"])
    if up_depth <= 0.0 or down_depth <= 0.0:
        return height
    corrected = height + 0.5 * (up_depth - down_depth)
    if not (limits[0] <= corrected <= limits[1]):
        return height
    return corrected


_GL_CV_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


MAX_REGION_DEPTH_M = 8.0


VISIBLE_POINT_STRIDE = 4


EYE_HEIGHT_RANGE_M = (1.2, 1.7)


MIN_CLEAR_FRAC = 0.5


@dataclass
class Candidate:
    pose: CameraPose
    stratum: str
    rgb: np.ndarray
    depth: np.ndarray
    visible_points: np.ndarray = field(default=None, repr=False)


def visible_region_points(candidate: Candidate, intrinsics) -> np.ndarray:
    """Subsampled world-space points seen from a candidate (clean cert region)."""

    from activebench.common.camera import CameraIntrinsics

    frame = frame_from_pose(candidate.pose, "unused")
    c2w_cv = np.asarray(frame["transform_matrix"], dtype=np.float64) @ _GL_CV_FLIP
    depth = candidate.depth[::VISIBLE_POINT_STRIDE, ::VISIBLE_POINT_STRIDE]
    strided = CameraIntrinsics(
        width=depth.shape[1], height=depth.shape[0],
        fx=intrinsics.fx / VISIBLE_POINT_STRIDE, fy=intrinsics.fy / VISIBLE_POINT_STRIDE,
        cx=intrinsics.cx / VISIBLE_POINT_STRIDE, cy=intrinsics.cy / VISIBLE_POINT_STRIDE,
    )
    cam = unproject_depth_cv(depth.astype(np.float64), strided)
    valid = (depth > 0.0) & (depth < MAX_REGION_DEPTH_M)
    return cam[valid] @ c2w_cv[:3, :3].T + c2w_cv[:3, 3]


def _in_box(points: np.ndarray, box) -> np.ndarray:
    box = np.asarray(box, dtype=np.float64)
    return np.all((points >= box[0]) & (points <= box[1]), axis=-1)


def build_candidates(
    sim: DynamicSceneSim, rng: np.random.Generator, args, route_points=None, workspace_box=None
) -> List[Candidate]:
    """Regional candidates from navmesh samples.

    ``workspace_box`` (a scene's declared habitat.workspace_aabb, [[x, y, z], [x, y, z]]) keeps only navmesh samples
    inside it and drops a candidate whose camera lies outside it; the random draws are unchanged. ``None`` (the
    historical callers) applies no restriction.
    """
    pathfinder = sim.env.sim.pathfinder
    if not pathfinder.is_loaded:
        return []
    pathfinder.seed(int(rng.integers(2**31 - 1)))
    nav = np.asarray(
        [pathfinder.get_random_navigable_point() for _ in range(args.nav_samples)],
        dtype=np.float64,
    )
    nav = nav[np.isfinite(nav).all(axis=1)]
    if workspace_box is not None:
        nav = nav[_in_box(nav, workspace_box)]
    if len(nav) == 0:
        return []

    # A third of the budget stands near patrol routes, aimed at them, so the
    # severe pool survives in large scenes; the rest spreads scene-wide.
    route_points = (
        np.zeros((0, 3)) if route_points is None else np.asarray(route_points)
    )
    route_quota = args.candidates // 3 if len(route_points) else 0
    route_indices = route_biased_positions(nav, route_points, route_quota)
    spread = farthest_point_indices(nav, args.candidates - len(route_indices))
    orientations = candidate_orientations(len(spread), rng)

    plans = []
    for nav_index, (yaw, pitch, stratum) in zip(spread, orientations):
        plans.append((nav_index, yaw, pitch, stratum))
    for nav_index in route_indices:
        nearest = route_points[
            np.linalg.norm(
                route_points[:, [0, 2]] - nav[nav_index][[0, 2]], axis=1
            ).argmin()
        ]
        eye = nav[nav_index].copy()
        eye[1] += np.mean(EYE_HEIGHT_RANGE_M)
        yaw, pitch = aim_at(eye, nearest)
        yaw += float(rng.uniform(-0.35, 0.35))
        pitch = float(np.clip(pitch + rng.uniform(-0.15, 0.15), -0.6, 0.6))
        plans.append((nav_index, yaw, pitch, "route"))

    candidates: List[Candidate] = []
    for nav_index, yaw, pitch, stratum in plans:
        position = nav[nav_index].copy()
        position[1] += rng.uniform(*EYE_HEIGHT_RANGE_M)
        if workspace_box is not None and not _in_box(position, workspace_box):
            continue
        pose = CameraPose.from_xyz_yaw_pitch(position, yaw=yaw, pitch=pitch)
        render = sim.render_clean(pose)
        if float((render["depth"] > 0.25).mean()) <= MIN_CLEAR_FRAC:
            continue
        candidate = Candidate(
            pose=pose, stratum=stratum,
            rgb=render["rgb"][..., :3].copy(), depth=render["depth"].copy(),
        )
        candidate.visible_points = visible_region_points(candidate, sim.intrinsics)
        candidates.append(candidate)
    return candidates


def occlusion_counts(
    sim: DynamicSceneSim, candidates: List[Candidate], train_times: np.ndarray
) -> List[np.ndarray]:
    """Per candidate: count of sampled reference times a dynamic body sat in front.

    These labels describe potential exposure, not a method's actual keyframes.
    """

    # uint16: 300 s missions have 301 training times, overflowing uint8.
    counts = [np.zeros(c.depth.shape, dtype=np.uint16) for c in candidates]
    started = time.monotonic()
    for index, t in enumerate(train_times):
        for candidate, count in zip(candidates, counts):
            observed = sim.observe(candidate.pose, float(t))
            in_front = (candidate.depth - observed["depth"]) > MASK_DEPTH_EPS
            count += in_front.astype(np.uint16)
        if index % 30 == 0 or index == len(train_times) - 1:
            print("[regional] reference time %.1f / %.1f s; elapsed %.1f s" %
                  (t, train_times[-1], time.monotonic() - started), flush=True)
    return counts


def clean_certifications(
    spec: EpisodeSpec, payload: dict, candidates: List[Candidate], t_end: float, margin: float
) -> np.ndarray:
    trajectories, radii = [], []
    for index, distractor in enumerate(spec.scene.distractors):
        trajectories.append(
            distractor.build_trajectory(seed=spec.scene.trajectory_seed + index)
        )
        raw = payload["distractors"][index]
        diag = float(raw.get("object_diag_m", 1.0)) * float(raw.get("scale") or 1.0)
        radii.append(diag / 2.0)
    centers, sphere_radii = sweep_centers(trajectories, radii, t_end=t_end)
    # A conservative whole-body sphere centered above each recorded floor root.
    # Include all recording knots, so clean certification cannot miss a human
    # between the coarser rigid-object sampling times.
    for human in spec.scene.humans:
        trajectory = human.build_trajectory()
        times, positions = trajectory.data[:2]
        roots = positions[times <= t_end + 1e-8, trajectory.index].copy()
        roots[:, 1] += human.body_height / 2
        # The shared clearance test below adds the margin exactly once.
        radius = np.hypot(human.body_height / 2, human.body_radius)
        centers = np.concatenate([centers, roots])
        sphere_radii = np.concatenate([sphere_radii, np.full(len(roots), radius)])
    return np.asarray(
        [certify_clean(c.visible_points, centers, sphere_radii, margin) for c in candidates]
    )

