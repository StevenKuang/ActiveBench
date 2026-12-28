"""Read-only, CPU tests of the opt-in live player and saved score binding."""
import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from activebench import demo, live_view
from activebench.common.mask_bundle import encode_mask_bundle
from activebench.flight_view import episode_path, latest_flight, scored_views


def append(path, **row):
    with path.open("a") as out:
        out.write(json.dumps(row) + "\n")


def sample(root, sequence, t, x=0., *, publish=True, command=None):
    stream = root / "stream"
    stream.mkdir(exist_ok=True)
    append(root / "runtime-timing.jsonl", type="control_actor_update", scene_time_s=t,
           epoch_monotonic_s=10., deadline_monotonic_s=30., active_command_id=command,
           camera_pose_evaluator_only=[x, 0., 0., 0., 0.])
    Image.new("RGB", (40, 30), (200, 125, 10)).save(stream / f"frame_{sequence:05d}.png")
    np.save(stream / f"depth_{sequence:05d}.npy", np.ones((30, 40), np.float32))
    bundle = encode_mask_bundle({k: np.zeros((30, 40), bool) for k in ("distractor", "object", "human")}, sequence, t)
    (stream / f"masks_{sequence:05d}.npz").write_bytes(bundle)
    if publish:
        append(root / "runtime-events.jsonl", type="sensor_published", sequence=sequence,
               measurement_time_s=t, rgb_ref="/on/another/machine/ignored")


@pytest.fixture
def episode(tmp_path):
    path = tmp_path / "runs" / "activegs-apartment_1-d1-20261228-112855-226529"
    path.mkdir(parents=True)
    Path(str(path) + ".episode.yaml").write_text(
        "habitat: {width: 40, height: 30, hfov: 75}\ncampaign: {scene: apartment_1, difficulty: d1}\n")
    return path


def test_exact_exposure_pose_only_and_shared_budget(episode, monkeypatch):
    s = live_view.Stream(episode)
    now = [0.]
    monkeypatch.setattr(live_view, "time", SimpleNamespace(monotonic=lambda: now[0]))
    append(episode / "runtime-events.jsonl", type="command_started", command_id="a",
           action={"frame": "world", "waypoints": [[0., 0., -1., 0., 0.]]})
    sample(episode, 0, .1, command="a")
    sample(episode, 1, .2, 1., publish=False)
    first = s.update(0)
    assert first["summary"] == "Apartment 1 · D1"
    assert first["frames"][0]["time"] == .1 and first["frames"][0]["c2w"][3] == 0.
    assert first["frames"][0]["target"] == [0., 0., -1.]
    assert first["count"] > 0 and first["points"]["chunks"][0]["count"] == first["count"]
    assert base64.b64decode(first["still"]) == (episode / "stream/frame_00000.png").read_bytes()
    assert "another/machine" not in json.dumps(first)
    append(episode / "runtime-events.jsonl", type="sensor_published", sequence=1, measurement_time_s=.2)
    assert s.update(1)["status"] == "waiting"
    assert s.update(0) == first
    now[0] += 1
    second = s.update(1)
    assert len(second["frames"]) == 1 and second["frames"][0]["distance_m"] == 1.
    assert second["frames"][0]["target"] is None
    assert len(s.update(0)["frames"]) == 2
    append(episode / "runtime-events.jsonl", type="sensor_published", sequence=2, measurement_time_s=.31)
    sample(episode, 2, .30, 2., publish=False)
    now[0] += 1
    assert s.update(2)["status"] == "waiting"  # never substitute the nearest pose


def test_incomplete_packets_and_late_depth_do_not_block_the_reader(episode):
    sample(episode, 0, .1)
    file = episode / "stream/frame_00000.png"
    data = file.read_bytes()
    file.write_bytes(data[:-5])
    s = live_view.Stream(episode)
    s._sample()
    assert not s.frames
    (episode / "stream/depth_00000.npy").unlink()
    file.write_bytes(data)
    s._sample()
    assert len(s.frames) == 1 and len(s.voxels) == 0
    sample(episode, 1, .2)
    s._sample()
    assert len(s.frames) == 2 and len(s.voxels) > 0
    file = episode / "stream/frame_00001.png"
    file.unlink()
    file.symlink_to(episode.parent / "outside.png")
    with pytest.raises(ValueError, match="sensor file"):
        live_view.Stream(episode)._sample()


def test_completed_failure_partial_manifest_and_nested_layout(episode):
    sample(episode, 0, .1)
    root = episode.parent
    assert live_view.active_episode(root) == episode
    display = live_view.Viewer(episode)
    assert b"connect-src 'self'" in display.html
    assert "connect-src" not in demo.page()
    assert display.update(0)["status"] == "live"
    path = episode / "manifest.json"
    path.write_text('{\n  "test": {\n  }\n')
    assert display.update(1)["status"] == "waiting"
    with pytest.raises(ValueError, match="not finished"):
        display.recording()
    path.write_text('{\n  "test": {}\n}\n')
    assert display.update(1)["status"] == "complete"
    assert live_view.active_episode(root) is None
    (episode / "runtime-failure.json").write_text("{}")
    assert display.update(1)["status"] == "failed"
    nested = root / "first/episode"
    nested.mkdir(parents=True)
    (nested / "manifest.json").write_text("{}")
    path.unlink()
    assert latest_flight(root) == episode_path(root / "first") == nested


def test_flight_score_identity_and_render_pairs(tmp_path):
    episode = tmp_path / "first/episode"
    models = episode / "method/native_client/native/online_gaussians"
    models.mkdir(parents=True)
    (episode / "transforms_stream.json").write_bytes(b"stream")
    (models / "gaussians.npz").write_bytes(b"model")
    replay = SimpleNamespace(episode_dir=episode, frames=[1], manifest={
        "clock": {"final_sim_time": 300, "mode": "realtime_wall_v1"}, "method": {"name": "raum"}})
    scores = tmp_path / "first-scores"
    scores.mkdir()
    metrics = dict(psnr=24., ssim=.75, lpips=.4)
    report = dict(scene="apartment_1", level="d3", recorded_frames=1, coverage_percent=70,
                  native_at_deadline=metrics, common_offline=metrics,
                  stream_sha256=hashlib.sha256(b"stream").hexdigest(), model_sha256=hashlib.sha256(b"model").hexdigest())
    (scores / "scores.json").write_text(json.dumps(report))
    for group in ("deadline/reconstructions/native", "offline/reconstructions/common-gsplat"):
        image = scores / group / "renders/front_001_pred_vs_gt.png"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (8, 4), "red").save(image)
    key = "apartment_1/d3"
    result = scored_views(replay, tmp_path, None, key)
    assert result["coverage_percent"] == 70 and result["views"] == ["front_001"]
    with Image.open(tmp_path / "common_front_001.webp") as saved:
        assert saved.size == (4, 4)
    Image.new("RGB", (8, 4), "blue").save(image)
    with pytest.raises(ValueError, match="Different evaluation views"):
        scored_views(replay, tmp_path, scores, key)
    for path in (episode / "transforms_stream.json", models / "gaussians.npz"):
        original = path.read_bytes()
        path.write_bytes(b"x" * len(original))
        with pytest.raises(ValueError, match="do not match"):
            scored_views(replay, tmp_path, scores, key)
        path.write_bytes(original)


@pytest.mark.parametrize("args", [["--live", "--last"], ["--port", "8000"], ["--live", "--output", "a.html"],
                                  ["--live", "--scores", "a"], ["--live", "--port", "65536"]])
def test_bad_flags_start_no_server(args):
    with pytest.raises(SystemExit):
        demo.view(args)
