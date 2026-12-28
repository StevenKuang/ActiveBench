"""Editing code is allowed between runs. Frozen inputs must still match."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import time

import pytest
import yaml

from activebench import configuration, methods, realtime_campaign as campaign

ROOT = Path(__file__).resolve().parents[2]


def test_asset_identity_is_shared_only_inside_one_pass(tmp_path, monkeypatch):
    check = runpy.run_path(str(ROOT / "scripts/install_scenes.py"))["check_file"]
    path = tmp_path / "model.glb"
    path.write_bytes(b"first")
    record = dict(path=str(path), bytes=5, sha256=hashlib.sha256(b"first").hexdigest())
    reads = []
    original = Path.open

    def counted(self, mode="r", *args, **kwargs):
        if self == path and mode == "rb":
            reads.append(self)
        return original(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", counted)
    with configuration.verification_pass():
        assert check(record)[0] == "ok"
        with configuration.verification_pass():
            assert configuration.file_digest(path) == record["sha256"]
        assert len(reads) == 1
        modified = path.stat().st_mtime_ns
        time.sleep(0.002)
        path.write_bytes(b"other")
        os.utime(path, ns=(modified, modified))
        assert check(record)[0] == "mismatch"
        assert len(reads) == 2
    with configuration.verification_pass():
        assert check(record)[0] == "mismatch"
        assert len(reads) == 3
    path.unlink()
    assert check(record)[0] == "missing"


def test_scene_files_are_bound_directly_to_each_scene():
    manifests = list((ROOT / "scenes").glob("*/scene.yaml"))
    assert len(manifests) == 6
    for manifest in manifests:
        scene = manifest.parent
        data = yaml.safe_load(manifest.read_text())
        paths = data["packaged"]
        assert not any(key.endswith("episodes/manifest.json") for key in paths)
        for level in range(4):
            path = scene / "episodes" / f"{scene.name}__d{level}__s0.yaml"
            key = str(path.relative_to(scene))
            assert paths[key]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_scene_presence_is_only_a_download_hint(tmp_path):
    installation = methods.Installation()
    installation.data = tmp_path / "data"
    installation.root = tmp_path
    folder = tmp_path / "scenes" / "test"
    folder.mkdir(parents=True)
    (folder / "scene.yaml").write_text("external_assets:\n- path: ${HABITAT_SIM_ROOT}/test.glb\n  bytes: 3\n")
    path = installation.data / "habitat-sim" / "test.glb"
    assert installation.needs_scene_install("test")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"bad")
    assert not installation.needs_scene_install("test")
    assert "install_scenes.py verify" in (ROOT / "docker/fly.sh").read_text()
    path.write_bytes(b"")
    assert installation.needs_scene_install("test")


def test_yaml_options_apply_the_same_input_guards_as_inline_json(tmp_path):
    config = tmp_path / "options.yaml"
    config.write_text("turn_deg: 15\n")
    assert methods.agent_options("@" + str(config)) == methods.agent_options('{"turn_deg": 15}')
    for text in ("width: 4", "scene_bbox: []", "seed: 9", "input_mode: all_gt",
                 "gain: .nan", "when: 2020-01-01", "[1, 2]", "x: ["):
        config.write_text(text)
        with pytest.raises(argparse.ArgumentTypeError):
            methods.agent_options("@" + str(config))


def test_source_scope_names_and_external_resume(tmp_path):
    src = tmp_path / "src/activebench"
    src.mkdir(parents=True)
    file = src / "policy.py"
    file.write_text("value = 1")
    original = campaign.source_identity(tmp_path)
    assert original["src/activebench/"]["files"] == 1
    assert "src/activebench/policy.py" not in original
    renamed = file.rename(src / "new_name.py")
    assert campaign.source_identity(tmp_path) != original
    renamed.rename(file)
    outside = tmp_path / "other" / "agent.py"
    outside.parent.mkdir()
    outside.write_text("def make(): pass")
    method = dict(agent=str(outside) + ":make", source_sha256=configuration.file_digest(outside))
    cell = dict(identity_data=dict(source=original, method=method))
    changed = campaign.source_changed_since_freeze
    assert not changed(cell, campaign.source_identity(tmp_path), "full_checkout_v1")
    (src / "visualization").mkdir()
    (src / "visualization/show.py").write_text("# presentation")
    assert changed(cell, campaign.source_identity(tmp_path), "full_checkout_v1")
    assert not changed(cell, campaign.source_identity(tmp_path), "independent_baselines_v1")
    outside.write_text("def make(): return 1")
    assert changed(cell, original, "full_checkout_v1")
    outside.unlink()
    assert changed(cell, original, "full_checkout_v1")


def test_frozen_method_settings_cannot_be_edited_in_place(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("iterations: 1")
    identity = dict(source={}, method=dict(agent="raum", options=dict(config_path=str(path))),
                    method_config_sha256=configuration.file_digest(path))
    cell = dict(identity_data=identity)
    assert not campaign.source_changed_since_freeze(cell, {}, "full_checkout_v1")
    path.write_text("iterations: 2")
    assert campaign.source_changed_since_freeze(cell, {}, "full_checkout_v1")


def test_existing_verified_weight_can_be_shared_between_installs(tmp_path):
    fetch = runpy.run_path(str(ROOT / "docker/fetch_weights.py"))["main"]
    fetch.__globals__["HERE"] = tmp_path / "docker"
    path = tmp_path / "docker/methods/r3con/weights.json"
    path.parent.mkdir(parents=True)
    row = dict(id="lpips", bytes=4, sha256=hashlib.sha256(b"data").hexdigest(), target="hub/model")
    path.write_text(json.dumps([row]))
    src = tmp_path / "methods/other/hub/model"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"data")
    args = ["--data", str(tmp_path), "evaluator"]
    assert fetch(args) == 0
    target = tmp_path / "methods/r3con/hub/model"
    assert target.is_symlink() and target.resolve() == src
    src.write_bytes(b"xxxx")
    assert fetch(["--check", *args]) != 0
    assert src.read_bytes() == b"xxxx"
