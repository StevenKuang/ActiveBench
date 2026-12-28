"""The explicit skin-floor protocol must not alter historical human configs."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from activebench.humans import (AnimatedHuman, HumanSpec, validate_grounding_assets,
                                validate_grounding_motion)


def _receipt(files=None):
    return {"schema": "native_gait_skin_floor_v1", "offsets_y_m": [0.] * 130,
            "reference_root_height_m": 0.9,
            "asset_hashes": files or {str(i): "0" * 64 for i in range(4)}}


def _spec(**kwargs):
    return HumanSpec(name="walker", asset="walker.urdf", motion="walk.pkl",
                     trajectory={"type": "recorded_crowd", "path": "track.npz", "index": 0},
                     **kwargs)


def test_historical_serialized_spec_is_unchanged_and_opt_in_roundtrips():
    old = {"name": "walker", "asset": "walker.urdf", "motion": "walk.pkl",
           "trajectory": {"type": "recorded_crowd", "path": "track.npz", "index": 0},
           "appearance": "custom", "root_height": 0.9, "gait_phase": 0.0,
           "body_radius": 0.3, "body_height": 1.8}
    assert _spec().to_dict() == old
    assert list(_spec().to_dict()) == list(old)
    assert HumanSpec.from_dict(old).to_dict() == old
    value = dict(old, grounding=_receipt())
    assert HumanSpec.from_dict(json.loads(json.dumps(value))).to_dict() == value
    assert replace(_spec(grounding=_receipt()), grounding=None).to_dict() == old


@pytest.mark.parametrize("field,value", [
    ("schema", "invented"), ("offsets_y_m", [0.] * 129),
    ("offsets_y_m", [float("nan")] * 130),
    ("offsets_y_m", [True] * 130), ("offsets_y_m", ["0"] * 130),
    ("reference_root_height_m", 1.0), ("reference_root_height_m", True),
    ("asset_hashes", {"x": "0" * 64}),
    ("asset_hashes", {str(i): "not-a-hash" for i in range(4)}),
])
def test_malformed_grounding_is_rejected_without_asset_io(field, value):
    receipt = _receipt()
    receipt[field] = value
    with pytest.raises(ValueError, match="grounding"):
        _spec(grounding=receipt)


class _Vector(np.ndarray):
    def __new__(cls, *value):
        return np.asarray(value[0] if len(value) == 1 else value, dtype=float).view(cls)

    @staticmethod
    def x_axis():
        return _Vector([1, 0, 0])

    @staticmethod
    def y_axis():
        return _Vector([0, 1, 0])

    @staticmethod
    def z_axis():
        return _Vector([0, 0, 1])


class _Matrix:
    def __init__(self, value):
        self.value = np.array(value, dtype=float)

    def __matmul__(self, other):
        return _Matrix(self.value @ other.value)

    def inverted(self):
        return _Matrix(np.linalg.inv(self.value))

    @property
    def translation(self):
        return self.value[:3, 3].view(_Vector)

    @translation.setter
    def translation(self, value):
        self.value[:3, 3] = value

    @staticmethod
    def rotation(angle, axis):
        from scipy.spatial.transform import Rotation
        result = np.eye(4)
        result[:3, :3] = Rotation.from_rotvec(angle * axis).as_matrix()
        return _Matrix(result)

    @staticmethod
    def look_at(root, target, up):
        forward = target - root
        forward /= np.linalg.norm(forward)
        side = np.cross(forward, up)
        side /= np.linalg.norm(side)
        result = np.eye(4)
        result[:3, :3] = np.column_stack((side, np.cross(side, forward), -forward))
        result[:3, 3] = root
        return _Matrix(result)


@pytest.fixture
def native_stub(monkeypatch):
    """Exercise runtime placement without starting Habitat or any renderer."""
    monkeypatch.setitem(sys.modules, "magnum", SimpleNamespace(Vector3=_Vector, Matrix4=_Matrix, Rad=float))
    monkeypatch.setitem(sys.modules, "habitat_sim", SimpleNamespace(
        physics=SimpleNamespace(MotionType=SimpleNamespace(KINEMATIC="kinematic"))))
    objects = []

    def add(*args, **kwargs):
        obj = SimpleNamespace(joint_positions=np.zeros(4), existing_joint_motor_ids=[])
        objects.append(obj)
        return obj

    sim = SimpleNamespace(get_articulated_object_manager=lambda: SimpleNamespace(
        add_articulated_object_from_urdf=add))
    return sim, objects


@pytest.fixture
def asset_fixture(tmp_path):
    folder = tmp_path / "human_0"
    folder.mkdir()
    asset = folder / "human.urdf"
    config = asset.with_suffix(".ao_config.json")
    render = folder / "human.glb"
    motion = folder / "human_motion.pkl"
    asset.write_text("<robot/>")
    config.write_text(json.dumps({"render_asset": render.name}))
    render.write_bytes(b"fixture-render-bytes")
    walk = {"joints_array": np.tile([0., 0., 0., 1.], (130, 1, 1)),
            "transform_array": np.tile(np.eye(4), (130, 1, 1)),
            "displacement": np.arange(130, dtype=float)}
    motion.write_bytes(pickle.dumps({"walk_motion": walk}))
    files = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (asset, config, render, motion)}
    spec = _spec()
    spec.asset, spec.motion = str(asset), str(motion)
    return spec, files, walk


def test_default_skips_hash_protocol_and_keeps_unshifted_pose(native_stub, asset_fixture, monkeypatch):
    import activebench.configuration
    spec, _, _ = asset_fixture
    monkeypatch.setattr(activebench.configuration, "file_digest", lambda path: pytest.fail("default hashed assets"))
    actor = AnimatedHuman(native_stub[0], spec, load_trajectory=False)
    actor.pose_gait(np.array([1., 2., 3.]), .3, 10.)
    assert actor._grounding_offsets is None
    assert actor.obj.transformation.value[1, 3] == pytest.approx(2.9)


@pytest.mark.parametrize("changed", ["human.urdf", "human.ao_config.json", "human.glb", "human_motion.pkl"])
def test_receipt_binds_all_four_assets_before_native_allocation(native_stub, asset_fixture, changed):
    spec, files, _ = asset_fixture
    spec = replace(spec, grounding=_receipt(files))
    target = Path(spec.asset).parent / changed
    target.write_bytes(target.read_bytes() + b"\n ")
    with pytest.raises(ValueError, match="grounding asset hash"):
        AnimatedHuman(native_stub[0], spec, load_trajectory=False)
    assert native_stub[1] == []


def test_grounding_matches_selected_native_frame_including_phase_wrap_and_yaw(native_stub, asset_fixture):
    spec, files, _ = asset_fixture
    receipt = _receipt(files)
    receipt["offsets_y_m"] = (np.arange(130) / 1000).tolist()
    ordinary = AnimatedHuman(native_stub[0], replace(spec, gait_phase=.25), load_trajectory=False)
    grounded = AnimatedHuman(native_stub[0], replace(spec, gait_phase=.25, grounding=receipt), load_trajectory=False)
    for distance in (0., .1, 50.5, 129., 258.5):
        for yaw in (0., .9, -1.7):
            ordinary.pose_gait(np.array([1., 2., 3.]), yaw, distance)
            grounded.pose_gait(np.array([1., 2., 3.]), yaw, distance)
            frame = np.searchsorted(np.arange(130), (distance + .25 * 129) % 129)
            difference = grounded.obj.transformation.value - ordinary.obj.transformation.value
            expected = np.zeros((4, 4))
            expected[1, 3] = receipt["offsets_y_m"][frame]
            np.testing.assert_allclose(difference, expected, atol=1e-14)
            np.testing.assert_array_equal(grounded.obj.joint_positions, ordinary.obj.joint_positions)


def test_receipt_frame_count_is_checked_against_loaded_motion(native_stub, asset_fixture):
    spec, _, walk = asset_fixture
    for key in walk:
        walk[key] = walk[key][:-1]
    Path(spec.motion).write_bytes(pickle.dumps({"walk_motion": walk}))
    files = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in spec.asset_files()}
    with pytest.raises(ValueError, match="frame count"):
        AnimatedHuman(native_stub[0], replace(spec, grounding=_receipt(files)), load_trajectory=False)


def test_shared_guards_preserve_relocated_asset_identity_and_readonly_offsets(asset_fixture):
    spec, files, walk = asset_fixture
    source = Path(spec.asset).parent
    relocated = source.parent / "relocated"
    shutil.copytree(source, relocated)
    moved = replace(spec, asset=str(relocated / Path(spec.asset).name),
                    motion=str(relocated / Path(spec.motion).name), grounding=_receipt(files))
    mapping = {p: relocated / Path(p).name for p in files}
    offsets = validate_grounding_assets(moved, mapping)
    assert len(offsets) == 130 and not offsets.flags.writeable
    assert not validate_grounding_motion(moved, walk).flags.writeable
    keys = list(mapping)
    mapping[keys[0]], mapping[keys[1]] = mapping[keys[1]], mapping[keys[0]]
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_grounding_assets(moved, mapping)
    mapping.pop(keys[0])
    with pytest.raises(ValueError, match="relocated asset bindings"):
        validate_grounding_assets(moved, mapping)


def test_shared_guards_leave_default_without_asset_or_motion_reads():
    assert validate_grounding_assets(_spec()) is None
    assert validate_grounding_motion(_spec(), None) is None


def test_native_skeleton_envelope_does_not_deduplicate_opt_in_and_old_protocol(
        asset_fixture, monkeypatch):
    import activebench.humans as humans
    spec, hashes, _ = asset_fixture
    builds = []

    class Actor:
        def __init__(self, sim, spec, **kwargs):
            builds.append(spec.grounding)
            self.displacement = np.array([0., 1.])
            self.obj = SimpleNamespace(object_id=len(builds), get_link_ids=lambda: [1],
                                       get_link_scene_node=lambda j: SimpleNamespace(absolute_translation=[0, 1.6, 0]))

        def pose_gait(self, *args):
            pass

    monkeypatch.setattr(humans, "AnimatedHuman", Actor)
    sim = SimpleNamespace(get_articulated_object_manager=lambda: SimpleNamespace(remove_object_by_id=lambda i: None))
    result = humans.measure_gait_envelope(sim, [spec, replace(spec, grounding=_receipt(hashes)), spec])
    assert len(result) == 2
    assert builds[0] is None and builds[1] is not None
