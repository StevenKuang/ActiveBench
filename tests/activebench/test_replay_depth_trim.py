"""Trimmed campaign runs: the compact replay depth store gives the replay the same points, and trim removes only
what it declares (full-resolution stream depth, oracle replies, sensor-payload caches)."""

import json
import os

import numpy as np
import pytest
from PIL import Image

from activebench.replay import EpisodeReplay
from activebench.replay_depth import INDEX_NAME, STORE_NAME, ReplayDepthStore, write_store
from activebench.trim import RECEIPT, replay_transforms, trim_episode, trim_root

H, W = 13, 19


def _episode(root, n=3, seed=0):
    episode = root / "cells" / "room__d1__s0__method" / "episode"
    (episode / "stream").mkdir(parents=True)
    rng = np.random.default_rng(seed)
    frames, captures = [], []
    for i in range(n):
        depth = rng.uniform(0.0, 10.0, (H, W)).astype(np.float32)
        depth[0, :3] = 0.0
        np.save(episode / "stream" / ("depth_%05d.npy" % i), depth)
        Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8)).save(
            episode / "stream" / ("frame_%05d.png" % i))
        pose = np.eye(4)
        pose[:3, 3] = [0.1 * i, 0.0, 0.0]
        frames.append({"file_path": "stream/frame_%05d.png" % i, "depth_path": "stream/depth_%05d.npy" % i,
                       "time": 0.1 * i, "transform_matrix": pose.tolist()})
        captures.append({"index": i, "time": 0.1 * i, "pose": [0.1 * i, 0, 0, 0, 0]})
    (episode / "transforms_stream.json").write_text(json.dumps(
        {"w": W, "h": H, "fl_x": 10.0, "fl_y": 10.0, "cx": W / 2, "cy": H / 2, "frames": frames}))
    (episode / "manifest.json").write_text(json.dumps({
        "method": {"name": "method"}, "captures": captures[:1],
        "runtime": {"config": {"reconstruction": "a string value, not the replay object"}},
        "reconstruction": {"transforms": "transforms_stream.json", "frames": captures}}))
    return episode


def _points(episode, stride):
    replay = EpisodeReplay(episode, point_stride=stride)
    return [replay.chunk(i) for i in range(len(replay.frames))]


def test_trimmed_episode_replays_identical_points_and_keeps_shared_training_frames(tmp_path):
    episode = _episode(tmp_path)
    before = _points(episode, 3)
    training = tmp_path / "offline" / "inputs"
    training.mkdir(parents=True)
    os.link(episode / "stream" / "depth_00000.npy", training / "0.npy")      # offline training-frame input
    caches = episode / "runtime_worker" / "ros-sensors-worker"
    caches.mkdir(parents=True)
    os.link(episode / "stream" / "depth_00001.npy", caches / "abc.npy")       # delivered payload copy
    (episode / "oracle_queries").mkdir()
    np.save(episode / "oracle_queries" / "depth_q.npy", np.zeros((H, W), np.float32))
    (episode / "sensors").mkdir()
    (episode / "sensors" / "imu.npz").write_bytes(b"imu")

    result = trim_episode(episode, stride=3, dry_run=False)

    assert result["status"] == "trimmed"
    assert not list((episode / "stream").glob("depth_*.npy"))
    assert sorted(p.name for p in (episode / "stream").iterdir()) == ["frame_00000.png", "frame_00001.png",
                                                                      "frame_00002.png"]
    assert not (episode / "oracle_queries").exists() and not caches.exists()
    assert (episode / "sensors" / "imu.npz").read_bytes() == b"imu"
    assert np.load(training / "0.npy").shape == (H, W)                      # full resolution survives
    one = H * W * 4 + 128
    depth = result["removed"]["stream_depth"]
    assert depth["files"] == 3 and depth["shared_bytes"] == one and depth["freed_bytes"] == 2 * one
    assert result["removed"]["sensor_caches"]["freed_bytes"] == 0              # freed with its stream twin
    receipt = json.loads((episode / RECEIPT).read_text())
    assert receipt["status"] == "complete" and receipt["replay_depth"]["shape"] == [3, 5, 7]
    after = _points(episode, 3)
    for a, b in zip(before, after):
        np.testing.assert_array_equal(a.points, b.points)
        np.testing.assert_array_equal(a.colors, b.colors)
    coarser = _points(episode, 6)                                            # multiples of the kept stride
    assert all(c.points.shape[1] == 3 for c in coarser)
    assert trim_episode(episode, stride=3, dry_run=False)["status"] == "already_trimmed"


def test_missing_depth_without_store_fails_loudly(tmp_path):
    episode = _episode(tmp_path, n=1)
    (episode / "stream" / "depth_00000.npy").unlink()
    with pytest.raises(FileNotFoundError, match="no replay depth store"):
        EpisodeReplay(episode).chunk(0)


def test_store_rejects_strides_that_are_not_multiples(tmp_path):
    episode = _episode(tmp_path, n=1)
    write_store(episode, ["stream/depth_00000.npy"], 3)
    with pytest.raises(ValueError, match="not a multiple"):
        ReplayDepthStore(episode).depth("stream/depth_00000.npy", 4)


def test_inconsistent_depth_aborts_before_anything_is_removed(tmp_path):
    episode = _episode(tmp_path, n=2)
    np.save(episode / "stream" / "depth_00001.npy", np.zeros((H + 1, W), np.float32))
    with pytest.raises(ValueError, match="shape"):
        trim_episode(episode, stride=3, dry_run=False)
    assert len(list((episode / "stream").glob("depth_*.npy"))) == 2
    assert not (episode / RECEIPT).exists() and not (episode / INDEX_NAME).exists()


def test_root_needs_a_report_and_dry_run_changes_nothing(tmp_path):
    episode = _episode(tmp_path, n=2)
    root = tmp_path
    (root / "campaign.json").write_text("{}")
    with pytest.raises(ValueError, match="no report"):
        trim_root(root, 3, dry_run=True)
    (root / "report").mkdir()
    (root / "report" / "results.json").write_text("[]")
    summary = trim_root(root, 3, dry_run=True)
    assert summary["status"] == {"dry_run": 1} and summary["freed_bytes"] > 0
    assert len(list((episode / "stream").glob("depth_*.npy"))) == 2
    assert not (episode / STORE_NAME).exists() and not (root / RECEIPT).exists()


def test_replay_transforms_ignores_nested_string_values(tmp_path):
    episode = _episode(tmp_path, n=1)
    assert replay_transforms(episode) == "transforms_stream.json"
