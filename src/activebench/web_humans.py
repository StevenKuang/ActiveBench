"""Export recorded Habitat pedestrians for the CPU-only Spark replay viewer."""

import json
import pickle
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from activebench.runtime import relocated_asset_path


def _rotation(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    result = np.eye(4)
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    result[a, a] = result[b, b] = c
    result[a, b], result[b, a] = -s, s
    return result


def export_human_tracks(replay, out_dir, data_prefix):
    """Keep people separate from rigid objects, using the recorded clock/gait.

    Preserve the crowd's original sample times (usually 30 Hz). Resampling at
    the much coarser object replay interval would cut corners near furniture.
    The gait is indexed by walked distance, just like AnimatedHuman.pose_gait;
    pausing or seeking the viewer must never accumulate animation time.
    """
    tracks = []
    specs = {spec["name"]: spec for spec in replay.manifest.get("humans", [])}
    for index, (name, trajectory) in enumerate(replay.humans):
        spec = specs[name]
        from activebench.humans import validate_uniform_scale
        scale = validate_uniform_scale(spec.get("uniform_scale", 1.))
        asset = relocated_asset_path(spec["asset"])
        config = asset.with_suffix(".ao_config.json")
        render = config.parent / json.loads(config.read_text())["render_asset"]
        motion_path = relocated_asset_path(spec["motion"])
        # Episode manifests record the hashes of the trusted Habitat assets.
        from activebench.configuration import file_digest
        for path, expected in spec.get("asset_hashes", {}).items():
            if file_digest(relocated_asset_path(path)) != expected:
                raise ValueError("human replay asset hash mismatch: %s" % path)
        grounded_spec = None
        if spec.get("grounding") is not None:
            # Validate the explicit receipt before entering the existing trusted
            # motion-pickle path. Archived hash keys retain their original names;
            # the shared validator binds them to the relocated actual quartet.
            from dataclasses import fields
            from activebench.humans import HumanSpec, validate_grounding_assets
            value = {field.name: spec[field.name] for field in fields(HumanSpec) if field.name in spec}
            value.update(asset=str(asset), motion=str(motion_path))
            grounded_spec = HumanSpec.from_dict(value)
            validate_grounding_assets(grounded_spec, asset_files={
                path: relocated_asset_path(path) for path in grounded_spec.grounding["asset_hashes"]})
        if render.suffix.lower() != ".glb":
            raise ValueError("human replay requires a self-contained GLB: %s" % render)
        # This is the same trusted local motion file used by AnimatedHuman.
        with motion_path.open("rb") as stream:
            motion = pickle.load(stream)["walk_motion"]
        grounding_offsets = None
        if grounded_spec is not None:
            from activebench.humans import validate_grounding_motion
            grounding_offsets = validate_grounding_motion(grounded_spec, motion)
        skeleton = ET.parse(asset).getroot()
        joints = skeleton.findall("joint")
        rotations = np.asarray(motion["joints_array"])
        if rotations.shape[1:] != (len(joints), 4) or any(
            joint.get("type") != "spherical"
            or any(float(v) != 0 for v in joint.find("origin").get("rpy", "0 0 0").split())
            for joint in joints
        ):
            raise ValueError("unsupported human replay skeleton: %s" % asset)
        child_names = [joint.find("child").get("link") for joint in joints]
        roots = {link.get("name") for link in skeleton.findall("link")} - set(child_names)
        if len(roots) != 1:
            raise ValueError("human replay skeleton must have one root")

        # Same root axes as AnimatedHuman.pose_gait, at floor=(0,0,0), yaw=0.
        # The browser supplies floor translation and heading independently.
        axes = _rotation("z", -np.pi / 2) @ _rotation("y", -np.pi / 2)
        base = _rotation("y", -np.pi / 2) @ _rotation("x", -np.pi / 2)
        base[1, 3] = float(spec.get("root_height", 0.9))
        offsets = _rotation("y", np.pi) @ np.asarray(motion["transform_array"])
        offsets[:, 2, 3] = 0  # remove clip forward motion; crowd owns translation
        offsets[:, :3, 3] *= scale
        transforms = base @ np.linalg.inv(axes) @ offsets
        if grounding_offsets is not None:
            transforms[:, 1, 3] += grounding_offsets * scale
        # The original GLB and bone offsets remain unchanged. Scale the entire
        # articulated skin once at its root, matching Habitat's global_scale.
        transforms[:, :3, :3] *= scale

        times, positions, headings, distances, _ = trajectory.data
        stop = min(len(times), int(np.searchsorted(times, replay.t_end, side="right")) + 1)
        i = trajectory.index
        rows = np.column_stack((positions[:stop, i], headings[:stop, i], distances[:stop, i]))
        relative = "%s/humans/%d.glb" % (data_prefix, index)
        target = Path(out_dir) / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(render, target)
        tracks.append({
            "name": name, "appearance": spec.get("appearance", "custom"),
            "glb": relative, "times": times[:stop].tolist(), "track": rows.tolist(),
            "gait": {
                "phase": float(spec.get("gait_phase", 0)),
                "displacement": (np.asarray(motion["displacement"]) * scale).tolist(),
                "roots": transforms.reshape(-1, 16).tolist(),
                "joints": rotations.tolist(), "bone_names": child_names,
                "bone_positions": [[float(v) for v in joint.find("origin").get("xyz").split()]
                                   for joint in joints],
                "root_bone": roots.pop(),
            },
        })
    return tracks
