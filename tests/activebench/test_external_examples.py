"""Public plugin checks. No simulator, GPU, source registration or external data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from queue import Queue
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from activebench import methods
from activebench.api import ActionKind
from activebench.campaign import resolve_methods
from activebench.check_agent import observation
from activebench.plugins import build_external, FACTORY_INPUT_POLICY
from activebench.realtime_protocol import StatePublication, verify_state_payload

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
NAMES = ["minimal_agent", "rgbd_agent", "streaming_agent"]


def load(name, tmp_path, **options):
    source = methods.external_agent(str(EXAMPLES / name))
    receipt = {}
    agent = build_external(source.factory, dict(
        options, output_dir=str(tmp_path), input_mode="minimal", scene_bbox=[[-20, -5, -20], [20, 5, 20]],
        start_pose=[0] * 5, width=160, height=120, hfov=75),
        allow_streaming=True, factory_input_policy=FACTORY_INPUT_POLICY, factory_input_receipt=receipt)
    assert receipt["delivered_keys"] == (["scene_bbox"] if name == "rgbd_agent" else [])
    agent.reset(seed=0)
    return agent, observation(tmp_path, agent.info())


@pytest.mark.parametrize("name,action", zip(NAMES, ["move_rel", "trajectory", "move_rel"]))
def test_public_check_in_child_from_outside_checkout(name, action, tmp_path):
    agent = tmp_path / "my agent"
    shutil.copytree(EXAMPLES / name, agent)
    result = subprocess.run([sys.executable, "-B", "-m", "activebench", "check", agent,
                             "--agent-python", sys.executable],
                            env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES=""),
                            cwd=tmp_path, check=True, capture_output=True, text=True, timeout=30)
    assert name in result.stdout and action in result.stdout
    assert "Worker exited cleanly" in result.stdout
    assert ("State " in result.stdout) == (name == "streaming_agent")


def test_minimal_uses_only_rgb_and_honors_a_custom_turn(tmp_path):
    agent, obs = load("minimal_agent", tmp_path, turn_deg=12)
    assert obs.pose is obs.intrinsics is obs.depth is obs.depth_path is obs.imu_samples is None
    assert obs.rgb is not None
    left = agent.act(obs)
    obs.rgb = obs.rgb[:, ::-1]
    right = agent.act(obs)
    assert left.frame == right.frame == "camera"
    assert left.target.yaw == pytest.approx(np.deg2rad(12))
    assert right.target.yaw == -left.target.yaw


def test_rgbd_world_points_and_trajectory_obey_the_camera_convention(tmp_path):
    agent, obs = load("rgbd_agent", tmp_path)
    assert obs.imu_samples is None and obs.depth is not None and obs.pose is not None
    action = agent.act(obs)
    assert action.kind == ActionKind.TRAJECTORY and action.frame == "world"
    np.testing.assert_allclose([p.position for p in action.waypoints], [[0, 0, -.1], [0, 0, -.2]])
    k = obs.intrinsics
    with np.load(tmp_path / "points/00000.npz") as cloud:
        np.testing.assert_allclose(cloud["xyz"][0], [-2 * k.cx / k.fx, 2 * k.cy / k.fy, -2])
        np.testing.assert_equal(cloud["rgb"][0], obs.rgb[0, 0])
    obs.step += 1
    obs.depth[:] = np.nan
    assert agent.act(obs).frame == "camera"
    obs.step += 1
    obs.depth[:] = 2.
    obs.pose.position[2] = -19.98
    assert agent.act(obs).frame == "camera"


def test_streaming_pause_and_exact_revision_while_frames_advance(tmp_path):
    agent, obs = load("streaming_agent", tmp_path)
    assert obs.imu_samples.shape == (2, 7)
    assert obs.pose is obs.depth is obs.intrinsics is obs.depth_path is None
    states, controls, errors = Queue(), Queue(), Queue()
    agent.start_streaming(emit_state=states.put, emit_control=controls.put, emit_error=errors.put)
    agent.begin_episode({"deadline_monotonic_s": time.monotonic() + 10})

    def enqueue(seq):
        agent.enqueue_sensor(dict(sequence=seq, controller_anchor_id=f"a{seq}", motion_generation=seq,
                                  measurement_time_s=obs.time, observation=obs.to_dict()))

    try:
        agent.set_compute_enabled(False, "pause")
        assert controls.get(timeout=2) == dict(control_id="pause", compute_enabled=False, quiescent=True)
        enqueue(0)
        assert states.empty()
        agent.set_compute_enabled(True, "resume")
        assert controls.get(timeout=2)["compute_enabled"]
        old = StatePublication.from_dict(states.get(timeout=2))
        obs.time = .04
        obs.imu_samples = np.array([[.01, 0, 0, 0, 0, -9.81, 0], [.02, 0, 2, 0, 0, -9.81, 0]])
        enqueue(1)
        new = StatePublication.from_dict(states.get(timeout=2))
        assert old.consumed_sensor_sequence == 0 and new.consumed_sensor_sequence == 1
        assert new.planning_anchor.controller_anchor_id == "a1"
        assert new.planning_anchor.motion_generation == 1
        data = Path(verify_state_payload(new, tmp_path, max_bytes=1024)).read_bytes()
        assert json.loads(data)["spin_rad_s"] == 2  # overlap at .01 was ignored
        before = agent.plan(obs, state_ref=old.state_ref.to_dict(), request={})
        after = agent.plan(obs, state_ref=new.state_ref.to_dict(), request={})
        assert before.target.yaw > after.target.yaw
        agent.on_action_feedback(dict(event="command_started", command_id="c"))
        assert agent.plan(obs, state_ref=new.state_ref.to_dict(), request={}).kind == ActionKind.CONTINUE
        agent.on_action_feedback(dict(event="command_completed", command_id="c"))
        assert agent.plan(obs, state_ref=new.state_ref.to_dict(), request={}).kind == ActionKind.MOVE_TO
        agent.end_input(1)
        with pytest.raises(RuntimeError, match="closed"):
            enqueue(2)
        assert errors.empty()
    finally:
        assert agent.close_streaming(deadline_monotonic_s=time.monotonic() + 2)["perception_stopped"]


def test_campaign_reuses_the_three_public_factories():
    catalog = resolve_methods(NAMES, EXAMPLES / "methods.yaml")
    for name in NAMES:
        entry = catalog[name]
        script = EXAMPLES / name / "agent.py"
        assert entry["agent"] == str(script) + ":build"
        assert entry["python"] == "/work/agent/bin/python"
        assert entry["source_sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()


@pytest.mark.parametrize("value", ['[]', '{"scene_bbox":[]}', '{"output_dir":"elsewhere"}',
                                    '{"input_mode":"all_gt"}', '{"width":640}', '{"x":NaN}'])
def test_user_options_cannot_replace_benchmark_inputs(value):
    with pytest.raises(argparse.ArgumentTypeError):
        methods.agent_options(value)


def test_native_worker_entry_preserves_venv_symlink_and_options(monkeypatch, tmp_path):
    worker = tmp_path / "bin/python"
    worker.parent.mkdir()
    worker.symlink_to(sys.executable)
    monkeypatch.setenv("ACTIVEBENCH_ROOT", str(ROOT))
    monkeypatch.setenv("ACTIVEBENCH_SIM_PYTHON", sys.executable)
    monkeypatch.delenv("ACTIVEGS_REPO", raising=False)
    monkeypatch.setenv("ACTIVEBENCH_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("ACTIVEBENCH_OUT_DIR", str(tmp_path / "out"))
    calls = []

    def record(args, env, log):
        assert "ACTIVEGS_REPO" not in env
        log.parent.mkdir(exist_ok=True, parents=True)
        log.touch()
        calls.append(args)

    monkeypatch.setattr(methods, "run_command", record)
    source = EXAMPLES / "minimal_agent"
    methods.main(["run", "--method", str(source), "--agent-python", str(worker),
                  "--agent-options", '{"turn_deg":12}', "--scene", "apartment_1", "--level", "d1"])
    fetch, launch = calls
    assert "--fetch" in fetch and str(source / "agent.py") + ":build" in launch
    assert launch[launch.index("--agent-python") + 1] == str(worker)
    assert json.loads(launch[launch.index("--agent-options") + 1]) == {"turn_deg": 12}


def test_container_mounts_only_the_requested_external_source(tmp_path):
    env = {}
    source = EXAMPLES / "minimal_agent/agent.py"
    assert methods.external_agent(str(source)).in_container(ROOT, env) == \
        "/opt/activebench/examples/minimal_agent/agent.py:build"
    assert not env
    custom = tmp_path / "my agent.py"
    shutil.copyfile(source, custom)
    factory = methods.external_agent(str(custom) + ":my_factory")
    assert factory.in_container(ROOT, env) == "/opt/activebench-agent/agent.py:my_factory"
    assert env["ACTIVEBENCH_AGENT_SOURCE"] == str(custom)
    result = subprocess.check_output(
        [ROOT / "docker/run.sh", "--image", "activebench-core", "--data", tmp_path,
         "--dry-run", "--", "true"], text=True, cwd=tmp_path, env=dict(os.environ, **env))
    assert "/opt/activebench-agent/agent.py:ro" in result and "ACTIVEBENCH_AGENT_SOURCE=" not in result
    assert methods.external_agent("my_package.agent:factory").factory == "my_package.agent:factory"

    project = tmp_path / "linked"
    project.mkdir()
    (project / "agent.py").symlink_to(custom)
    methods.external_agent(str(project)).in_container(ROOT, env)
    assert env["ACTIVEBENCH_AGENT_SOURCE"] == str(custom)


def test_missing_source_and_worker_fail_before_any_build(tmp_path):
    with pytest.raises(argparse.ArgumentTypeError, match="agent.py"):
        methods.external_agent(str(tmp_path))
    with pytest.raises(ValueError, match="not executable"):
        methods.worker_python(tmp_path / "missing")
    with pytest.raises(ValueError, match="inside the container"):
        methods.worker_python(".agent/bin/python", container=True)
