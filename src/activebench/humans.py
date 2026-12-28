"""Articulated pedestrians driven by immutable, global-time crowd recordings.

Habitat SMPL-X assets/motion clips are external data, never bundled here.
The coordinate conversion follows Habitat's HumanoidRearrangeController
(Meta Platforms, MIT); no Habitat-Lab dependency is needed at runtime.
"""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Optional
import json
import pickle
import re

import numpy as np


@lru_cache(maxsize=8)
def load_recording(path, sha256=None):
    from activebench.configuration import file_digest
    if sha256 and file_digest(path) != sha256:
        raise ValueError("human trajectory hash mismatch: %s" % path)
    with np.load(path, allow_pickle=False) as data:
        times = data["times"].astype(float)
        positions = data["positions"].astype(float)
        headings = data["headings"].astype(float)
        metadata = json.loads(str(data["metadata"]))
    if (times.ndim != 1 or len(times) < 2 or times[0] != 0
            or np.any(np.diff(times) <= 0) or positions.ndim != 3
            or headings.ndim != 2
            or positions.shape != (len(times), headings.shape[1], 3)
            or headings.shape != positions.shape[:2]
            or not all(np.isfinite(v).all() for v in (times, positions, headings))):
        raise ValueError("invalid human trajectory recording")
    distances = np.vstack([np.zeros(positions.shape[1]),
                           np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=2), axis=0)])
    for value in (times, positions, headings, distances):
        value.setflags(write=False)
    return times, positions, headings, distances, metadata


class RecordedHumanTimeUnavailable(ValueError):
    """A finite requested time exceeds an immutable crowd recording's horizon."""

    def __init__(self, requested_time_s, recording_end_s):
        self.requested_time_s = float(requested_time_s)
        self.recording_end_s = float(recording_end_s)
        super().__init__("time %.6f outside human recording [0, %.6f]" %
                         (self.requested_time_s, self.recording_end_s))


class RecordedHumanTrajectory:
    def __init__(self, config):
        if config.get("type") != "recorded_crowd":
            raise ValueError("human trajectory must be recorded_crowd")
        self.data = load_recording(str(Path(config["path"]).resolve()), config.get("sha256"))
        self.index = int(config["index"])
        if not 0 <= self.index < self.data[1].shape[1]:
            raise ValueError("human trajectory index out of range")

    def state_at(self, t):
        times, positions, headings, distances, _ = self.data
        if np.isfinite(t) and t > times[-1] + 1e-7:
            raise RecordedHumanTimeUnavailable(t, times[-1])
        if not np.isfinite(t) or t < -1e-7:
            raise ValueError("time %.6f outside human recording [0, %.6f]" % (t, times[-1]))
        k = min(max(int(np.searchsorted(times, t, side="right")) - 1, 0), len(times) - 2)
        a = float(np.clip((t - times[k]) / (times[k + 1] - times[k]), 0, 1))
        i = self.index
        delta = (headings[k + 1, i] - headings[k, i] + np.pi) % (2 * np.pi) - np.pi
        return ((1-a) * positions[k, i] + a * positions[k + 1, i],
                float(headings[k, i] + a * delta),
                float((1-a) * distances[k, i] + a * distances[k + 1, i]))

    def pose_at(self, t):
        position, yaw, _ = self.state_at(t)
        return position, yaw


def _validated_grounding_offsets(value):
    if (not isinstance(value, dict)
            or set(value) != {"schema", "offsets_y_m", "asset_hashes", "reference_root_height_m"}
            or value.get("schema") != "native_gait_skin_floor_v1"):
        raise ValueError("unsupported human grounding receipt")
    offsets = value["offsets_y_m"]
    if (not isinstance(offsets, list) or len(offsets) != 130
            or any(isinstance(v, (bool, str)) or not isinstance(v, (int, float))
                   or not np.isfinite(v) for v in offsets)):
        raise ValueError("human grounding needs 130 finite gait offsets")
    if (isinstance(value["reference_root_height_m"], bool)
            or not isinstance(value["reference_root_height_m"], (int, float))
            or value["reference_root_height_m"] != 0.9):
        raise ValueError("human grounding reference root height must be 0.9 m")
    hashes = value["asset_hashes"]
    if (not isinstance(hashes, dict) or len(hashes) != 4
            or any(not isinstance(p, str) or not p
                   or not isinstance(h, str) or re.fullmatch(r"[0-9a-f]{64}", h) is None
                   for p, h in hashes.items())):
        raise ValueError("human grounding needs four SHA256 asset bindings")
    result = np.asarray(offsets, dtype=float)
    result.setflags(write=False)
    return result


def validate_uniform_scale(value):
    """Validate model-space scale independently of files or native allocation."""
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not np.isfinite(value) or value <= 0):
        raise ValueError("human uniform_scale must be positive and finite")
    return float(value)


@dataclass
class HumanSpec:
    name: str
    asset: str  # Habitat articulated .urdf, with adjacent .ao_config.json/.glb
    motion: str  # trusted Habitat walking .pkl
    trajectory: dict
    appearance: str = "custom"
    root_height: float = 0.9
    gait_phase: float = 0.0  # cycle fraction, independent of route seed
    body_radius: float = 0.3
    body_height: float = 1.8
    grounding: Optional[dict] = None
    # Model-space scale only. Declared body/root dimensions remain actual metres;
    # callers scaling a calibrated person must scale those dimensions explicitly.
    uniform_scale: float = 1.0

    def __post_init__(self):
        validate_uniform_scale(self.uniform_scale)
        if not self.name or self.trajectory.get("type") != "recorded_crowd":
            raise ValueError("human needs a name and a recorded_crowd trajectory")
        if not all(np.isfinite(x) and x > 0 for x in
                   (self.root_height, self.body_radius, self.body_height)):
            raise ValueError("human dimensions must be positive and finite")
        if not np.isfinite(self.gait_phase):
            raise ValueError("gait_phase must be finite")
        if self.grounding is not None:
            _validated_grounding_offsets(self.grounding)

    @classmethod
    def from_dict(cls, value):
        return cls(**value)

    def to_dict(self):
        result = asdict(self)
        if self.grounding is None:
            result.pop("grounding")
        if self.uniform_scale == 1.0:
            result.pop("uniform_scale")  # preserve historical serialized bytes
        return result

    @property
    def visual_floor_offset(self):
        return self.root_height - 0.9 * self.uniform_scale if self.grounding is not None else 0.

    def build_trajectory(self):
        return RecordedHumanTrajectory(self.trajectory)

    def asset_files(self):
        asset = Path(self.asset)
        config = asset.with_suffix(".ao_config.json")
        render_asset = json.loads(config.read_text())["render_asset"]
        return [asset, config, config.parent / render_asset, Path(self.motion)]


def validate_grounding_assets(spec, asset_files=None):
    """Bind an opt-in receipt before native allocation or trusted pickle load.

    For relocated replay assets, asset_files may be a mapping from the original
    receipt paths to actual local paths. Its values must equal the complete
    quartet declared by the relocated HumanSpec; hashes retain their identity.
    No file is read for a historical spec without the opt-in receipt.
    """
    if spec.grounding is None:
        return None
    from activebench.configuration import expand_text, file_digest
    offsets = _validated_grounding_offsets(spec.grounding)
    # Portable receipts key the hashes by ${ACTIVEBENCH_DATA}/... paths; specs built from a raw payload (not via
    # EpisodeSpec.from_dict / load_yaml) still carry them unexpanded.
    expected = {str(Path(expand_text(p)).resolve()): h for p, h in spec.grounding["asset_hashes"].items()}
    declared = {str(p.resolve()) for p in spec.asset_files()}
    if isinstance(asset_files, dict):
        mapping = {str(Path(p).resolve()): Path(actual).resolve() for p, actual in asset_files.items()}
        if len(mapping) != 4 or set(mapping) != set(expected) or {str(p) for p in mapping.values()} != declared:
            raise ValueError("human grounding relocated asset bindings mismatch")
        actual = {p: file_digest(actual) for p, actual in mapping.items()}
    else:
        paths = spec.asset_files() if asset_files is None else asset_files
        actual = {str(Path(p).resolve()): file_digest(p) for p in paths}
        if set(actual) != declared:
            raise ValueError("human grounding declared asset bindings mismatch")
    if len(expected) != 4 or len(actual) != 4 or expected != actual:
        raise ValueError("human grounding asset hash mismatch")
    return offsets


def validate_grounding_motion(spec, motion):
    """Validate the already-loaded walk_motion; never load another motion file."""
    if spec.grounding is None:
        return None
    offsets = _validated_grounding_offsets(spec.grounding)
    joints = np.asarray(motion["joints_array"])
    transforms = np.asarray(motion["transform_array"])
    displacement = np.asarray(motion["displacement"])
    if (joints.ndim != 3 or joints.shape[2] != 4
            or len(offsets) != len(joints)
            or transforms.shape != (len(offsets), 4, 4)
            or displacement.shape != (len(offsets),)
            or not all(np.isfinite(v).all() for v in (joints, transforms, displacement))):
        raise ValueError("human grounding gait frame count or motion mismatch")
    return offsets


class AnimatedHuman:
    """Random-access SMPL-X walking animation; root motion comes from the crowd."""

    def __init__(self, sim, spec, *, load_trajectory=True):
        self.spec = spec
        self.trajectory = spec.build_trajectory() if load_trajectory else None
        for path in spec.asset_files():
            if not path.is_file():
                raise FileNotFoundError(path)
        # Opt-in receipts bind the exact render/skeleton/motion quartet before
        # native allocation or loading the existing trusted motion pickle.
        self._grounding_offsets = validate_grounding_assets(spec)
        self.obj = sim.get_articulated_object_manager().add_articulated_object_from_urdf(
            spec.asset, fixed_base=True, maintain_link_order=True,
            **(dict(global_scale=spec.uniform_scale, force_reload=True) if spec.uniform_scale != 1.0 else {}))
        if self.obj is None:
            raise RuntimeError("failed to load humanoid: %s" % spec.asset)
        import habitat_sim
        self.obj.motion_type = habitat_sim.physics.MotionType.KINEMATIC
        for motor in list(self.obj.existing_joint_motor_ids):
            self.obj.remove_joint_motor(motor)
        # Only trusted asset files; pickle is Habitat's published motion format.
        with open(spec.motion, "rb") as stream:
            motion = pickle.load(stream)["walk_motion"]
        self.joints = np.asarray(motion["joints_array"])
        self.transforms = np.asarray(motion["transform_array"])
        self.displacement = np.asarray(motion["displacement"]) * spec.uniform_scale
        self._grounding_offsets = validate_grounding_motion(spec, motion)
        if self.joints.shape[1] * 4 != len(self.obj.joint_positions):
            raise ValueError("human motion skeleton does not match asset")
        self.park()

    def park(self):
        import magnum as mn
        self.obj.translation = mn.Vector3(0, -1000, 0)

    def pose_at(self, t):
        position, yaw, distance = self.trajectory.state_at(t)
        self.pose_gait(position, yaw, distance)

    def pose_gait(self, position, yaw, distance):
        """Place a gait pose, also used to measure the full walking envelope."""
        import magnum as mn
        cycle = float(self.displacement[-1])
        phase = (distance + self.spec.gait_phase * cycle) % cycle
        frame = min(int(np.searchsorted(self.displacement, phase)), len(self.joints) - 1)
        # Published Habitat gait convention: remove clip forward translation,
        # then place its root on the crowd's floor point plus pelvis height.
        offset = mn.Matrix4.rotation(mn.Rad(np.pi), mn.Vector3.y_axis()) @ mn.Matrix4(self.transforms[frame])
        offset.translation *= mn.Vector3(1, 1, 0)
        offset.translation *= self.spec.uniform_scale
        root_height = self.spec.root_height
        if self._grounding_offsets is not None:
            root_height += float(self._grounding_offsets[frame]) * self.spec.uniform_scale
        root = mn.Vector3(position + [0, root_height, 0])
        forward = mn.Vector3(np.cos(yaw), 0, -np.sin(yaw))
        base = mn.Matrix4.look_at(root, root + forward, mn.Vector3.y_axis())
        base = base @ mn.Matrix4.rotation(mn.Rad(-np.pi / 2), mn.Vector3.x_axis())
        # KinematicHumanoid.set_joint_transform also converts from the
        # controller's base axes to the URDF skeleton axes.
        axes = (mn.Matrix4.rotation(mn.Rad(-np.pi / 2), mn.Vector3.z_axis())
                @ mn.Matrix4.rotation(mn.Rad(-np.pi / 2), mn.Vector3.y_axis()))
        self.obj.joint_positions = self.joints[frame].reshape(-1)
        self.obj.transformation = base @ axes.inverted() @ offset


def measure_gait_envelope(sim, specs, surface_padding=0.12):
    """Skeleton sweep plus an explicit skin/clothing allowance, in metres.

    This is a conservative proxy, not exact skinned-mesh collision geometry.
    All clip frames are measured; the proxy covers arbitrary heading changes.
    """
    from activebench.configuration import file_digest
    if not np.isfinite(surface_padding) or surface_padding <= 0:
        raise ValueError("gait surface padding must be positive and finite")
    result = []
    seen = set()
    for spec in specs:
        identity = (spec.asset, spec.motion, spec.root_height, spec.uniform_scale,
                    spec.body_radius, spec.body_height)
        if spec.grounding is not None:
            identity += (json.dumps(spec.grounding, sort_keys=True),)
        if identity in seen:
            continue
        seen.add(identity)
        avatar = AnimatedHuman(sim, replace(spec, gait_phase=0.), load_trajectory=False)
        try:
            radius, height = 0., 0.
            for distance in avatar.displacement:
                # Avoid modulo wrapping the last frame onto the first frame.
                avatar.pose_gait(np.zeros(3), 0., min(float(distance), float(avatar.displacement[-1]) - 1e-8))
                points = np.asarray([list(avatar.obj.get_link_scene_node(j).absolute_translation)
                                     for j in avatar.obj.get_link_ids()])
                radius = max(radius, float(np.linalg.norm(points[:, [0, 2]], axis=1).max()))
                height = max(height, float(points[:, 1].max()))
            result.append({"appearance": spec.appearance, "joint_sweep_radius": radius,
                           "surface_padding": surface_padding,
                           "radius": max(spec.body_radius, radius + surface_padding),
                           "height": max(spec.body_height, height + surface_padding),
                           "asset_hashes": {str(p): file_digest(p) for p in spec.asset_files()}})
        finally:
            sim.get_articulated_object_manager().remove_object_by_id(avatar.obj.object_id)
    return result


def export_humans(specs, out_dir):
    """Keep crowd recordings with each episode; record appearance asset hashes."""
    import shutil
    from activebench.configuration import file_digest
    out_dir = Path(out_dir)
    result = []
    for spec in specs:
        item = spec.to_dict()
        source = Path(spec.trajectory["path"])
        checksum = file_digest(source)
        if spec.trajectory.get("sha256", checksum) != checksum:
            raise ValueError("human trajectory changed during the episode")
        target = out_dir / "dynamics" / (checksum + ".npz")
        target.parent.mkdir(exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        item["trajectory"] = dict(spec.trajectory, path=str(target.relative_to(out_dir)), sha256=checksum)
        item["asset_hashes"] = {str(p): file_digest(p) for p in spec.asset_files()}
        result.append(item)
    return result
