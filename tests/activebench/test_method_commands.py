"""Host commands must select the paper entries without opening a viewer during flight."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from activebench import demo, methods, registry
from activebench.flight_view import latest_flight, trajectory_goals

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setenv("ACTIVEBENCH_ROOT", str(ROOT))
    monkeypatch.setenv("ACTIVEBENCH_ENGINE", "docker")
    monkeypatch.delenv("ACTIVEBENCH_SIM_PYTHON", raising=False)
    monkeypatch.delenv("ACTIVEBENCH_IMAGE_PREFIX", raising=False)
    for var in ("DATA", "WORK", "OUT"):
        monkeypatch.setenv("ACTIVEBENCH_" + var + "_DIR", str(tmp_path / var.lower()))
    return methods.Installation()


def test_catalog_is_offline_and_covers_the_paper(local, monkeypatch, capsys):
    monkeypatch.setattr(methods.Installation, "images", lambda self: None)
    methods.main(["methods"])
    listing = capsys.readouterr().out
    for name, (key, sensors, extras) in methods.METHODS.items():
        assert name in listing and sensors in listing and extras in listing
        if name != "raum":
            assert key in registry.available_agents()
            assert methods.method_name(key) == name
    assert "engine offline" in listing
    assert not local.work.exists() and not local.data.exists()
    methods.main(["methods", "--names"])
    assert capsys.readouterr().out.splitlines() == list(registry.available_agents())


@pytest.mark.parametrize("target,expected", [
    ("core", ["core"]),
    ("activegs", ["core", "gs", "r3con", "activegs"]),
    ("trace", ["core", "gs", "r3con", "activegs", "trace"]),
    ("activegamer", ["core", "gs", "activegamer"]),
    ("fisherrf", ["core", "gs", "fisherrf"]),
    ("gavis", ["core", "gs", "gavis"]),
    ("magician", ["core", "gs", "magician"]),
])
def test_container_dependencies_use_the_existing_recipes(local, target, expected):
    env = dict(os.environ, ACTIVEBENCH_DRY_RUN="1")
    text = subprocess.check_output([local.wrapper, "ensure", target], env=env, text=True)
    assert [line.split()[-1].strip("()") for line in text.splitlines()
            if line.startswith("== building")] == expected
    assert "Dockerfile.campaign" not in text


def test_installed_dependencies_are_skipped(local, tmp_path):
    # This command recorder only tests the host's decision to invoke a build.
    docker = tmp_path / "docker"
    docker.write_text("""#!/bin/sh
if [ "$1" = image ]; then
    case "$3" in activebench-gs|activebench-r3con) exit 0;; *) exit 1;; esac
fi
echo "$@"
""")
    docker.chmod(0o755)
    env = dict(os.environ, ACTIVEBENCH_DRY_RUN="0", PATH=f"{tmp_path}:{os.environ['PATH']}")
    output = subprocess.check_output([local.wrapper, "ensure", "activegs"], env=env, text=True)
    assert output.count("== building") == 1
    assert "activebench-activegs" in output and "R3CON_IMAGE=activebench-r3con" in output


def test_install_selects_only_requested_weights(local, monkeypatch):
    calls = []
    monkeypatch.setattr(methods.Installation, "images", lambda self: set())
    monkeypatch.setattr(methods, "run_command", lambda cmd, env, log=None: calls.append((cmd, env)))
    methods.main(["install", "activegs"])
    assert calls[0][0] == [local.wrapper, "ensure", "activegs"]
    assert calls[1][0][-1] == "activegs" and calls[1][0][1].name == "fetch_weights.py"
    assert len(calls) == 2
    assert local.status("activegs", {"activebench-activegs:latest"}) == "needs weights"
    monkeypatch.setenv("RAUM_ROOT", str(local.work / "absent"))
    with pytest.raises(SystemExit, match="separately"):
        methods.main(["install", "raum"])


def test_plan_uses_build_graph_once_without_installing(local, monkeypatch, capsys):
    monkeypatch.setenv("RAUM_ROOT", str(local.work / "absent"))
    monkeypatch.setattr(methods, "run_command", lambda *args: pytest.fail("unexpected installation"))
    monkeypatch.setattr(methods.Installation, "images", lambda self: pytest.fail("engine contacted"))
    methods.main(["install", "trace", "r3con", "trace", "raum", "--dry-run"])
    report = capsys.readouterr().out
    assert "mesh simulator → Gaussian simulator → r3con → activegs → trace → evaluator" in report
    assert "RAUM_ROOT" in report
    assert report.count("244.4 MB") == 1
    assert not local.data.exists() and not local.work.exists()


def test_raum_routes_through_the_companion_only(local, monkeypatch, tmp_path):
    root = tmp_path / "companion"
    launcher = root / "docker/raum.sh"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\nexit 99\n")
    launcher.chmod(0o755)
    monkeypatch.setenv("RAUM_ROOT", str(root))
    monkeypatch.setenv("HF_TOKEN", "test-token")
    calls = []
    monkeypatch.setattr(methods, "run_command", lambda cmd, env, log=None: calls.append((cmd, env)))
    methods.main(["install", "raum", "raum"])
    assert [cmd for cmd, env in calls] == [[launcher, "setup"]]
    config = root / "custom.yaml"
    config.write_text("{}")
    run = ["run", "--method", "raum", "--scene", "apartment_1", "--level", "d3"]
    methods.main([*run, "--config", str(config), "--prepare-only"])
    cmd, env = calls[-1]
    assert cmd[:5] == [launcher, "run", "apartment_1", "d3", "--out"]
    assert cmd[-4:] == ["--config", config, "--ros-sensor-payloads", "--prepare-only"]
    assert "HF_TOKEN" not in env and env["ACTIVEBENCH_ROOT"] == str(ROOT)
    methods.main([*run, "--recipe", "paper", "--out", "my-first-run"])
    assert "--ros-sensor-payloads" not in calls[-1][0]
    assert calls[-1][0][-2:] == ["--out", "my-first-run"]
    for extra in (["--seconds", "4"], ["--prepare-only", "--view"], ["--out", "../my-old-run"]):
        with pytest.raises(SystemExit):
            methods.main(run + extra)
    assert len(calls) == 3


def test_scenes_and_saved_results_use_the_public_catalog(local, capsys):
    from activebench.__main__ import main
    main(["scenes"])
    scenes = capsys.readouterr().out
    assert scenes.count("D0 D1 D2 D3") == 6 and scenes.count("Gaussian") == 3
    main(["results", "--method", "raum"])
    results = capsys.readouterr().out
    assert "saved flight scores" in results and "72/72" in results and "21.09" in results

def test_weight_check_refuses_damaged_file(local):
    weight = local.data / "methods/activegs/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"not weights")
    result = subprocess.run([sys.executable, ROOT / "docker/fetch_weights.py", "--data", local.data,
                             "--check", "activegs"], text=True, capture_output=True)
    assert result.returncode and "DIFFERS" in result.stdout
    assert weight.read_bytes() == b"not weights"


def test_scene_specific_options_and_required_resources(local):
    def options(name, scene="apartment_1"):
        return methods.paper_options(ROOT, name, scene, "d1", local.work)

    assert options("activegs") == {"execution_pose_feedback": "observed_pose_v1"}
    assert options("activegamer")["config_family"] == "replica_office0"
    assert options("activegamer", "mp3d_17DRP5sb8fy")["config_family"] == "mp3d"
    with pytest.raises(ValueError, match="surface"):
        options("magician")
    samples = local.work / "export/evaluation/prepared/assets/surface/apartment_1.npz"
    samples.parent.mkdir(parents=True)
    samples.touch()
    assert options("magician")["surface_samples_path"] == "/work/export/evaluation/prepared/assets/surface/apartment_1.npz"
    assert "surface_samples_path" not in options("activegs")


@pytest.mark.parametrize("switch", [[], ["--headless"], ["--view"]])
@pytest.mark.parametrize("needs_download", [True, False])
def test_headless_default_and_explicit_replay_only_after_termination(local, monkeypatch, switch, needs_download):
    order = []
    monkeypatch.setattr(methods.Installation, "needs_scene_install", lambda self, scene: needs_download)
    monkeypatch.setattr(methods.Installation, "images", lambda self: {"activebench-activegs:latest"})
    monkeypatch.setattr(methods, "weights_ready", lambda *args: True)
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setattr(demo, "view", lambda argv: order.append("view"))

    def invoke(cmd, env, log=None):
        if "--check" in cmd:
            order.append("weights")
        elif "fetch" in cmd:
            assert cmd[-2:] == ["--scenes", "apartment_1"]
            order.append("scene")
        else:
            assert cmd[1:5] == ["fly", "apartment_1", "d1", "activegs-native-loop-v1"]
            assert cmd[6].startswith("/out/activegs-apartment_1-d1-")
            assert json.loads(cmd[-1]) == {"execution_pose_feedback": "observed_pose_v1"}
            assert env["ACTIVEBENCH_IMAGE"] == "activebench-activegs"
            assert "HF_TOKEN" not in env
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("episode complete: fixture\n")
            order.append("flight-completed")

    monkeypatch.setattr(methods, "run_command", invoke)
    methods.main(["run", "--method", "activegs", "--scene", "apartment_1", "--level", "d1", *switch])
    expected = ["weights", "scene"] if needs_download else ["weights"]
    assert order == expected + ["flight-completed"] + (["view"] if switch == ["--view"] else [])


@pytest.mark.parametrize("extra", [["--seconds", "0"], ["--seconds", "nan"], ["--seconds", "301"],
                                    ["--headless", "--view"]])
def test_invalid_trials_do_not_start(local, monkeypatch, extra):
    monkeypatch.setattr(methods, "run_command", lambda *args: pytest.fail("unexpected launch"))
    with pytest.raises(SystemExit):
        methods.main(["run", "--method", "activegs", "--scene", "apartment_1", "--level", "d1", *extra])


def test_default_view_never_falls_back_to_demo(local, tmp_path):
    with pytest.raises(ValueError, match="No recorded flight"):
        latest_flight(local.out)
    flight = local.out / "flight"
    flight.mkdir(parents=True)
    (flight / "manifest.json").touch()
    (local.out / "unfinished").mkdir()
    assert latest_flight(local.out) == flight


def test_endpoint_goals_are_bounded_by_execution_receipts(tmp_path):
    from types import SimpleNamespace
    replay = SimpleNamespace(episode_dir=tmp_path, manifest=dict(
        clock=dict(final_sim_time=20), action_feedback=[], actions=[]))
    events = [
        dict(type="command_started", execution_time_s=3, command_id="a", action=dict(
            frame="world", waypoints=[[1, 2, 3, 0, 0]])),
        dict(type="command_completed", source_time_s=4, command_id="a"),
        dict(type="command_started", execution_time_s=6, command_id="b", action=dict(
            frame="camera", waypoints=[[5, 6, 7, 0, 0]])),
    ]
    (tmp_path / "runtime-events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    assert trajectory_goals(replay) == [dict(start=3, end=4, xyz=[1, 2, 3])]


def test_native_shortcut_stops_before_a_failed_flight_without_opening_a_browser(local, monkeypatch):
    sim = sys.executable
    monkeypatch.setenv("ACTIVEBENCH_SIM_PYTHON", sim)
    monkeypatch.setattr(methods.Installation, "status", lambda *args: "installed")
    monkeypatch.setattr(demo, "view", lambda *args: pytest.fail("failed flight opened a viewer"))
    calls = []

    def invoke(cmd, env, log=None):
        calls.append(cmd)
        if "--out" in cmd:
            assert env["ACTIVEBENCH_SIM_PYTHON"] == sim
            assert Path(env["ACTIVEGS_REPO"]) == local.base / "active-gs"
            assert Path(env["ACTIVEBENCH_ENVS_DIR"]) == local.base / "envs"
            assert cmd[3] == ROOT / "docker/fly.sh" and cmd[4:7] == ["apartment_1", "d1", "activegs-native-loop-v1"]
            assert cmd[cmd.index("--seconds") + 1] == "20.0"
            raise SystemExit(17)

    monkeypatch.setattr(methods, "run_command", invoke)
    with pytest.raises(SystemExit) as exc:
        methods.main(["run", "--method", "activegs", "--scene", "apartment_1", "--level", "d1",
                      "--view", "--seconds", "20"])
    assert exc.value.code == 17
    assert "--check" in calls[0] and "--fetch" in calls[1] and len(calls) == 3


def test_headless_dispatch_never_imports_the_player(local):
    code = """
import sys
from activebench import methods
from activebench.__main__ import main
methods.Installation.fly = lambda self, args: print('headless', not args.view)
main(['run', '--method=activegs', '--scene', 'apartment_1', '--level', 'd1'])
for name in ['activebench.demo', 'activebench.flight_view', 'activebench.web_live',
             'activebench.visualization', 'webbrowser', 'torch', 'rclpy']:
    assert name not in sys.modules, name
"""
    result = subprocess.check_output([sys.executable, "-B", "-c", code], cwd=ROOT, text=True,
                                    env=dict(os.environ, PYTHONPATH=str(ROOT / "src")))
    assert result.strip() == "headless True"
