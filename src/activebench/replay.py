"""UI-independent episode replay core for the demo viewer.

Loads a recorded episode and answers time queries so the Spark frontend can
replay the scan: interpolated camera pose at any sim time, which captures are
already taken, per-capture fused point-cloud chunks, and distractor poses
reconstructed from the manifest's trajectory configs. Kept UI-independent so
the replay logic is testable headlessly.
"""

import html
import json
import copy
from functools import lru_cache
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from activebench.convention import pose_to_c2w_cv
from activebench.distractors import make_trajectory
from activebench.episode import interpolate_pose
from activebench.eval.geometry import unproject_depth_cv
from activebench.eval.reconstruction import (
    resolve_reconstruction_eval,
    resolve_shared_eval,
)
from activebench.common.mask_bundle import load_frame_masks
from activebench.common.camera import CameraIntrinsics, CameraPose
from activebench.common.transforms import rotation_to_yaw_pitch

_GL_CV_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])

# Shared-eval view classes (see eval/shared_eval.py): severe = red, clean =
# green, mixed = gray. Used by the viewer's shared-eval camera frustums.
SHARED_CLASS_COLORS = {
    "severe": (230, 60, 60),
    "clean": (70, 200, 90),
    "mixed": (170, 170, 170),
}


@dataclass(frozen=True)
class ReplaySources:
    """Viewer inputs: recorded acquisition and independently produced models."""

    episode_dir: Path
    model_dir: Optional[Path]
    scene: str
    difficulty: str
    seed: str
    method: str
    shared_eval_root: Optional[Path] = None
    status: Optional[Dict[str, Any]] = None


def replay_sources(episode_dir: Path) -> ReplaySources:
    """Resolve legacy episodes or ROS campaign cells without changing artifacts.

    New campaigns explicitly link offline outputs in status.json. Incomplete or
    unqualified outputs are kept out of model discovery, but remain replayable.
    """

    episode_dir = Path(episode_dir)
    cell = episode_dir.parent
    metadata = cell / "benchmark-run.json"
    if episode_dir.name == "episode" and metadata.is_file():
        entry = json.loads(metadata.read_text())
        config = entry["config"]
        campaign = config["campaign"]
        status_path = cell / "status.json"
        status = json.loads(status_path.read_text()) if status_path.is_file() else {}
        offline = status.get("offline_output")
        model_dir = None
        if (offline and status.get("acquisition") == "completed"
                and status.get("qualification") == "qualified"
                and status.get("comparable") is True and not status.get("failure")
                and status.get("offline_reconstruction") == "completed"
                and status.get("offline_comparable") is True):
            model_dir = Path(offline)
            if not model_dir.is_absolute():
                model_dir = cell / model_dir
        assets = entry.get("identity_data", {}).get("offline_recipe", {}).get("assets_dir")
        shared_root = Path(assets) / "eval" if assets else None
        if shared_root is not None and not shared_root.is_absolute():
            shared_root = cell / shared_root
        return ReplaySources(
            episode_dir, model_dir, str(campaign["scene"]),
            str(campaign["difficulty"]), "s%s" % config["seed"],
            str(entry["alias"]), shared_root, status,
        )
    parts = cell.name.rsplit("__", 2)
    scene, difficulty, seed = parts if len(parts) == 3 else (cell.name, "-", "-")
    return ReplaySources(episode_dir, episode_dir, scene, difficulty, seed, episode_dir.name)


_VIEWER_METADATA_LOCK = threading.RLock()
_VIEWER_STATUS_FIELDS = ('acquisition', 'qualification', 'comparable', 'failure',
    'unsupported_reason', 'offline_output', 'offline_reconstruction', 'offline_comparable')


def _viewer_file_identity(path):
    real = path.resolve()
    try:
        stat = real.stat()
    except FileNotFoundError:
        return (str(real), None)
    return (str(real), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=128)
def _viewer_metadata(metadata_identity, status_identity):
    # Retain ONLY compact fields, never the large original source/cleanup trees.
    entry = json.loads(Path(metadata_identity[0]).read_text())
    config = entry['config']
    status = (json.loads(Path(status_identity[0]).read_text())
              if status_identity[1] is not None else {})
    compact = {key: status[key] for key in _VIEWER_STATUS_FIELDS if key in status}
    final = status.get('native_final_reconstruction')
    if isinstance(final, dict):
        compact['native_final_reconstruction'] = {key: final[key] for key in
            ('status', 'directory', 'artifact', 'sha256') if key in final}
    return dict(scene=str(config['campaign']['scene']),
        difficulty=str(config['campaign']['difficulty']), seed='s%s' % config['seed'],
        method=str(entry['alias']), assets=entry.get('identity_data', {}).get('offline_recipe', {}).get('assets_dir'),
        status=compact)


def viewer_replay_sources(episode_dir: Path) -> ReplaySources:
    """Viewer-only bounded compact cache; full replay_sources remains unchanged.

    Physical stat identity shares reads across symlink catalogs, while each
    returned source preserves its caller's logical episode/cell relationships.
    """
    episode = Path(episode_dir)
    cell = episode.parent
    metadata = cell/'benchmark-run.json'
    if episode.name != 'episode' or not metadata.is_file():
        return replay_sources(episode)
    with _VIEWER_METADATA_LOCK:
        for _ in range(3):
            before = (_viewer_file_identity(metadata), _viewer_file_identity(cell/'status.json'))
            value = _viewer_metadata(*before)
            after = (_viewer_file_identity(metadata), _viewer_file_identity(cell/'status.json'))
            if before == after:
                value = copy.deepcopy(value)
                break
        else:
            raise RuntimeError('Viewer metadata changed repeatedly while reading')
    status = value['status']; offline = status.get('offline_output'); model = None
    if (offline and status.get('acquisition') == 'completed'
            and status.get('qualification') == 'qualified' and status.get('comparable') is True
            and not status.get('failure') and status.get('offline_reconstruction') == 'completed'
            and status.get('offline_comparable') is True):
        model = Path(offline)
        if not model.is_absolute(): model = cell/model
    shared = Path(value['assets'])/'eval' if value['assets'] else None
    if shared is not None and not shared.is_absolute(): shared = cell/shared
    return ReplaySources(episode, model, value['scene'], value['difficulty'],
                         value['seed'], value['method'], shared, status)


def shared_eval_set_dir(episode_dir: Path, shared_root: Path) -> Optional[Path]:
    """Shared eval set directory for an episode's (scene, seed) group, if built."""

    source = viewer_replay_sources(episode_dir)
    candidate = Path(shared_root) / ("%s__%s" % (source.scene, source.seed))
    if (candidate / "transforms_eval_shared.json").exists():
        return candidate
    return None


def shared_view_class(frame: Dict[str, Any], difficulty: str) -> str:
    """Class label of a shared eval frame under one difficulty's occlusion.

    Falls back to the hardest labeled difficulty (e.g. for d0 episodes, which
    are compared against the dynamic difficulties' class splits).
    """

    occlusion = frame.get("occlusion", {})
    entry = occlusion.get(difficulty)
    if entry is None and occlusion:
        entry = occlusion[sorted(occlusion)[-1]]
    return entry.get("class", "mixed") if entry else "mixed"


@dataclass
class ReplayFrame:
    index: int
    time: float
    pose: CameraPose
    c2w_gl: np.ndarray
    rgb_path: Path
    depth_path: Path
    mask_path: Optional[Path]
    mask_record: Optional[Dict[str, Any]] = None


@dataclass
class FrameChunk:
    """World-space points contributed by one capture."""

    points: np.ndarray
    colors: np.ndarray
    distractor_points: np.ndarray


def resolve_render_asset(object_template: str) -> Optional[Path]:
    """Path of the GLB render asset referenced by an object_config.json."""

    from activebench.runtime import relocated_asset_path

    template = relocated_asset_path(object_template)
    if not template.exists():
        return None
    try:
        asset = json.loads(template.read_text()).get("render_asset")
    except (json.JSONDecodeError, OSError):
        return None
    if not asset:
        return None
    path = (template.parent / asset).resolve()
    return path if path.exists() else None


class EpisodeReplay:
    def __init__(
        self,
        episode_dir: Path,
        point_stride: int = 6,
        max_depth: float = 8.0,
        *, sources: Optional[ReplaySources] = None,
    ) -> None:
        self.episode_dir = Path(episode_dir)
        self.sources = sources if sources is not None else replay_sources(self.episode_dir)
        self.manifest = json.loads((self.episode_dir / "manifest.json").read_text())
        reconstruction = self.manifest.get("reconstruction") or {}
        transforms_name = reconstruction.get("transforms", "transforms.json")
        payload = json.loads((self.episode_dir / transforms_name).read_text())
        capture_entries = reconstruction.get("frames", self.manifest["captures"])
        self.capture_entries = capture_entries
        self.intrinsics = CameraIntrinsics(
            width=int(payload["w"]), height=int(payload["h"]),
            fx=float(payload["fl_x"]), fy=float(payload["fl_y"]),
            cx=float(payload["cx"]), cy=float(payload["cy"]),
        )
        self.frames: List[ReplayFrame] = []
        for capture, frame in zip(capture_entries, payload["frames"]):
            m = np.asarray(frame["transform_matrix"], dtype=np.float64)
            yaw, pitch = rotation_to_yaw_pitch(m[:3, :3])
            self.frames.append(
                ReplayFrame(
                    index=int(capture["index"]),
                    time=float(capture["time"]),
                    pose=CameraPose.from_xyz_yaw_pitch(m[:3, 3], yaw=yaw, pitch=pitch),
                    c2w_gl=m,
                    rgb_path=self.episode_dir / frame["file_path"],
                    depth_path=self.episode_dir / frame["depth_path"],
                    mask_path=(self.episode_dir / frame["mask_path"]) if frame.get("mask_path") else None,
                    mask_record=dict(frame),
                )
            )
        if len(capture_entries) != len(payload["frames"]):
            raise ValueError("replay capture metadata and transforms have different frame counts")
        self.t_end = self.frames[-1].time if self.frames else 0.0
        self.point_stride = point_stride
        self.max_depth = max_depth
        self._chunks: List[Optional[FrameChunk]] = [None] * len(self.frames)

        self.distractors: List[Tuple[str, Any, Optional[Path]]] = []
        for spec in self.manifest.get("distractors", []):
            try:
                trajectory = make_trajectory(dict(spec["trajectory"]))
            except Exception:
                continue
            self.distractors.append(
                (spec["name"], trajectory, resolve_render_asset(spec["object_template"]))
            )
        from activebench.humans import RecordedHumanTrajectory
        self.humans = []
        for spec in self.manifest.get("humans", []):
            config = dict(spec["trajectory"])
            config["path"] = str(self.episode_dir / config["path"])
            self.humans.append((spec["name"], RecordedHumanTrajectory(config)))

    # -- time queries ---------------------------------------------------------

    def capture_index_at(self, t: float) -> int:
        """Index of the last capture taken at or before sim time ``t`` (>= 0)."""

        times = [f.time for f in self.frames]
        return max(0, int(np.searchsorted(times, t + 1e-9) - 1))

    def camera_pose_at(self, t: float) -> CameraPose:
        """Camera pose at sim time ``t``, interpolated between captures."""

        k = self.capture_index_at(t)
        if k >= len(self.frames) - 1:
            return self.frames[-1].pose
        a, b = self.frames[k], self.frames[k + 1]
        span = max(b.time - a.time, 1e-9)
        alpha = float(np.clip((t - a.time) / span, 0.0, 1.0))
        return interpolate_pose(a.pose, b.pose, alpha)

    def distractor_poses_at(self, t: float) -> List[Tuple[str, np.ndarray, float]]:
        return [
            (name, *trajectory.pose_at(t))
            for name, trajectory, _ in self.distractors
        ]

    def human_poses_at(self, t: float) -> List[Tuple[str, np.ndarray, float]]:
        """Pedestrian floor roots, distinct from rigid-object distractors."""
        return [(name, *trajectory.pose_at(t)) for name, trajectory in self.humans]

    # -- geometry --------------------------------------------------------------

    def _strided_depth(self, frame: "ReplayFrame", stride: int) -> np.ndarray:
        """``depth[::stride, ::stride]`` of ``frame``: from the stream file, or, in a trimmed episode whose
        full-resolution stream depth was removed, from the compact replay depth store (same samples)."""
        if frame.depth_path.is_file():
            return np.load(frame.depth_path)[::stride, ::stride]
        if not hasattr(self, "_depth_store"):
            from activebench.replay_depth import ReplayDepthStore
            self._depth_store = ReplayDepthStore.open(self.episode_dir)
        if self._depth_store is None:
            raise FileNotFoundError("replay depth %s is missing and the episode has no replay depth store"
                                    % frame.depth_path)
        return self._depth_store.depth(frame.depth_path.relative_to(self.episode_dir).as_posix(), stride)

    def chunk(self, index: int) -> FrameChunk:
        """Fused points of capture ``index`` (computed lazily, cached)."""

        if self._chunks[index] is None:
            from PIL import Image

            frame = self.frames[index]
            stride = self.point_stride
            depth = self._strided_depth(frame, stride).astype(np.float64)
            try:
                with Image.open(frame.rgb_path) as image:
                    rgb = np.asarray(image)[::stride, ::stride, :3]
            except OSError as exc:
                raise OSError("Cannot decode replay RGB frame %d: %s" % (
                    frame.index, frame.rgb_path)) from exc
            distractor = None
            record = frame.mask_record
            if record is None:  # Compatibility for legacy programmatic ReplayFrame callers.
                record = ({"mask_path": str(frame.mask_path.relative_to(self.episode_dir))}
                          if frame.mask_path is not None else {})
            masks = load_frame_masks(self.episode_dir, record,
                                     (self.intrinsics.height, self.intrinsics.width))
            if "distractor" in masks:
                distractor = masks["distractor"][::stride, ::stride]
            sub = CameraIntrinsics(
                width=depth.shape[1], height=depth.shape[0],
                fx=self.intrinsics.fx / stride, fy=self.intrinsics.fy / stride,
                cx=self.intrinsics.cx / stride, cy=self.intrinsics.cy / stride,
            )
            valid = (depth > 0.0) & (depth < self.max_depth)
            cam = unproject_depth_cv(depth, sub)
            c2w = frame.c2w_gl @ _GL_CV_FLIP
            world = cam[valid] @ c2w[:3, :3].T + c2w[:3, 3]
            colors = rgb[valid]
            if distractor is not None:
                dmask = distractor[valid]
                chunk = FrameChunk(world[~dmask], colors[~dmask], world[dmask])
            else:
                chunk = FrameChunk(world, colors, np.zeros((0, 3)))
            self._chunks[index] = chunk
        return self._chunks[index]

    def summary(self, reconstruction_run: Optional[str] = "auto") -> str:
        from activebench.audit import world_fingerprint

        method = self.manifest["method"]["name"]
        reconstruction = self.manifest.get("reconstruction") or {}
        frame_count = reconstruction.get("num_frames", self.manifest["num_captures"])
        clock = self.manifest["clock"]
        actual_wall = clock.get("mode") == "realtime_wall_v1"
        text = "**%s**: %d recorded frames, %d agent captures, %.1fs %s, world %s" % (
            method,
            frame_count,
            self.manifest["num_captures"],
            clock.get("actual_acquisition_wall_s", clock["final_sim_time"]) if actual_wall else clock["final_sim_time"],
            "wall time" if actual_wall else "sim time",
            world_fingerprint(self.manifest),
        )
        if self.sources.status is not None:
            status = self.sources.status
            acquisition = str(status.get("acquisition", "pending"))
            label = "COMPLETE" if acquisition == "completed" and status.get("comparable") is True else acquisition.upper()
            text += " | acquisition " + html.escape(label)
            reason = status.get("failure") or status.get("unsupported_reason")
            if isinstance(reason, dict):
                reason = reason.get("message", reason)
            if reason:
                text += ": " + html.escape(str(reason).split(";", 1)[0])
            text += " | offline reconstruction " + html.escape(str(status.get("offline_reconstruction", "pending")))
        status_path = self.episode_dir / "benchmark-status.json"
        if status_path.is_file():
            status = json.loads(status_path.read_text())
            if status.get("ok") is True:
                text += " | benchmark COMPLETE"
            elif status.get("ok") is False:
                reason = str(status.get("error", "see run logs")).split(";", 1)[0]
                text += " | benchmark FAILED: " + html.escape(reason)
        budget = self.manifest["clock"].get("max_sim_time")
        if budget is not None:
            text += " | budget %.0fs" % budget
            if self.manifest["clock"]["final_sim_time"] < budget - 1.0:
                text += " (ended early)"
        coverage = self.episode_dir / "coverage.json"
        if coverage.exists():
            overall = json.loads(coverage.read_text()).get("overall", {})
            if "observed_frac" in overall:
                text += " | observed surface %.1f%% (diagnostic)" % (100 * overall["observed_frac"])
        model_dir = self.sources.model_dir
        retrain = resolve_reconstruction_eval(model_dir, reconstruction_run) if model_dir is not None else None
        verified_psnr = None
        if retrain is not None:
            verified_path = retrain.parent / "psnr_verification.json"
            if verified_path.exists():
                verified_psnr = json.loads(verified_path.read_text())
        if retrain is not None:
            rt = json.loads(retrain.read_text())
            text += " | recon PSNR %.1f" % (
                verified_psnr["psnr"] if verified_psnr else rt["appearance_per_stratum"]["all"]["psnr"])
            completeness = rt.get("geometry", {}).get("completeness@0.05")
            if completeness is None:
                text += ", cmp@5cm unavailable"
            else:
                text += ", cmp@5cm %.0f%%" % (100 * completeness)
        shared = resolve_shared_eval(model_dir, reconstruction_run) if model_dir is not None else None
        if shared is not None:
            payload = json.loads(shared.read_text())
            key = payload.get("difficulty")
            if key not in payload["class_psnr"] and payload["class_psnr"]:
                key = sorted(payload["class_psnr"])[-1]
            groups = payload["class_psnr"].get(key, {})
            if verified_psnr:
                groups = verified_psnr["class_psnr"]
            if groups:
                cell = lambda label: (
                    "%.1f" % groups[label]["psnr"] if label in groups else "-")
                text += " | shared[%s] sev/clean %s/%s" % (
                    key, cell("severe"), cell("clean"))
        return text


@dataclass
class RunIndex:
    """Scene/difficulty/seed/method index over supported run directories."""

    runs: Dict[str, Dict[str, Dict[str, Dict[str, Path]]]] = field(default_factory=dict)

    @classmethod
    def scan(cls, roots: List[Path]) -> "RunIndex":
        index = cls()
        for root in roots:
            root = Path(root)
            campaign_path = root / "campaign.json"
            if not campaign_path.is_file():
                campaign_path = root / "runs" / "campaign.json"
            if campaign_path.is_file():
                campaign = json.loads(campaign_path.read_text())
                if campaign.get("schema") == "activebench_realtime_campaign_v1":
                    if campaign.get('output_layout') is not None:
                        from activebench.campaign_output import validate_manifest
                        validate_manifest(campaign_path.parent, campaign)
                    for entry in campaign["cells"]:
                        config = entry["config"]
                        group = config["campaign"]
                        index.runs.setdefault(str(group["scene"]), {}).setdefault(
                            str(group["difficulty"]), {}).setdefault("s%s" % config["seed"], {})[
                                str(entry["alias"])
                            ] = campaign_path.parent / "cells" / entry["key"] / "episode"
                    continue
            manifests = set(root.glob("*/*/manifest.json"))
            manifests.update(root.glob("*/manifest.json"))
            for manifest in sorted(manifests):
                episode_dir = manifest.parent
                if episode_dir.parent == root:
                    payload = json.loads(manifest.read_text())
                    scene, difficulty = episode_dir.name, "-"
                    raw_seed = payload.get("seed")
                    seed = "-" if raw_seed is None else "s%s" % raw_seed
                    method = payload.get("method", {}).get("name", episode_dir.name)
                else:
                    method = episode_dir.name
                    parts = episode_dir.parent.name.rsplit("__", 2)
                    if len(parts) == 3:
                        scene, difficulty, seed = parts
                    else:
                        scene, difficulty, seed = episode_dir.parent.name, "-", "-"
                index.runs.setdefault(scene, {}).setdefault(difficulty, {}).setdefault(seed, {})[
                    method
                ] = episode_dir
        return index

    def scenes(self) -> List[str]:
        return sorted(self.runs)

    def difficulties(self, scene: str) -> List[str]:
        return sorted(self.runs.get(scene, {}))

    def seeds(self, scene: str, difficulty: str) -> List[str]:
        seeds = self.runs.get(scene, {}).get(difficulty, {})

        def sort_key(seed: str) -> Tuple[int, Any]:
            if seed.startswith("s") and seed[1:].isdigit():
                return (0, int(seed[1:]))
            return (1, seed)

        return sorted(seeds, key=sort_key)

    def methods(self, scene: str, difficulty: str, seed: str) -> List[str]:
        return sorted(self.runs.get(scene, {}).get(difficulty, {}).get(seed, {}))

    def episode_dir(self, scene: str, difficulty: str, seed: str, method: str) -> Path:
        return self.runs[scene][difficulty][seed][method]


@dataclass(frozen=True)
class ExperimentRound:
    """A named, immutable campaign result set discoverable by the viewer."""

    round_id: str
    label: str
    runs_dir: Path
    manifest_path: Path

    @classmethod
    def load(cls, path: Path) -> "ExperimentRound":
        import yaml

        path = Path(path)
        payload = yaml.safe_load(path.read_text())
        results = payload.get("results", {})
        runs_dir = results.get("runs_dir")
        if not payload.get("id") or not runs_dir:
            raise ValueError("round manifest needs id and results.runs_dir: %s" % path)
        resolved = (path.parent / runs_dir).resolve()
        return cls(
            round_id=str(payload["id"]),
            label=str(payload.get("label", payload["id"])),
            runs_dir=resolved,
            manifest_path=path.resolve(),
        )

    @classmethod
    def scan(cls, rounds_dir: Path) -> List["ExperimentRound"]:
        rounds = [cls.load(path) for path in sorted(Path(rounds_dir).glob("*.yaml"))]
        ids = [round_.round_id for round_ in rounds]
        if len(ids) != len(set(ids)):
            raise ValueError("experiment round ids must be unique")
        return rounds
