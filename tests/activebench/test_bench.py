"""CPU contract tests for the external-agent benchmark. No container or GPU starts."""
import csv
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import pytest
import yaml

from activebench import bench, methods
from activebench.__main__ import main
from activebench.bench_progress import Progress
from activebench.bench_report import summarize
from activebench.campaign_output import manifest_for
from activebench.configuration import digest, write_json

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def local(tmp_path, monkeypatch):
    agent = tmp_path / "my agent"
    shutil.copytree(ROOT / "examples/minimal_agent", agent)
    monkeypatch.setenv("ACTIVEBENCH_ROOT", str(ROOT))
    monkeypatch.setenv("ACTIVEBENCH_ENGINE", "docker")
    for key in ("IMAGE", "IMAGE_PREFIX", "SIM_PYTHON", "DRY_RUN", "AGENT_SOURCE"):
        monkeypatch.delenv(f"ACTIVEBENCH_{key}", raising=False)
    for key in ("WORK", "DATA", "OUT"):
        monkeypatch.setenv(f"ACTIVEBENCH_{key}_DIR", str(tmp_path / key.lower()))
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setattr(methods, "run_command", lambda *a, **k: pytest.fail("Unexpected subprocess"))
    monkeypatch.setattr(methods.Installation, "images", lambda self: pytest.fail("Unexpected engine lookup"))
    return ["bench", "--method", str(agent)]


def test_preview_is_offline_and_does_not_import_the_agent(local, tmp_path, capsys):
    (Path(local[-1]) / "agent.py").write_text("raise RuntimeError('cannot import')\n")
    main([*local, "--dry-run"])
    text = capsys.readouterr().out
    assert "6 scenes × 4 levels × 3 passes = 72 flights" in text
    assert "seed 0" in text and "300 s" in text and "6 h" in text
    assert all(s in text for s in bench.SCENES)
    assert not any((tmp_path / d).exists() for d in ("work", "data", "out"))
    main([*local, "--dry-run", "--scene", "apartment_1", "--level", "D2", "--passes", "1"])
    text = capsys.readouterr().out
    assert "Custom selection" in text and "1 flight" in text and "5 min" in text


@pytest.mark.parametrize("flags", [
    ["--passes", "0"], ["--passes", "-1"], ["--out", "../old"], ["--level", "d4"],
    ["--scene", "none"], ["--agent-python", "python3"], ["--seconds", "20"],
    ["--agent-options", '{"seed": 1}'], ["--agent-options", '{"scene_bbox": null}'],
    ["--prepare-only", "--dry-run"], ["--resume"], ["--resume", "--out", "missing"],
])
def test_bad_request_stops_before_setup(local, flags):
    with pytest.raises(SystemExit) as exc:
        main(local + flags)
    assert exc.value.code == 2


def test_gate_before_download(local, monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(SystemExit) as exc:
        main(local)
    assert exc.value.code == 2 and not (tmp_path / "work").exists()


class CampaignRecorder:
    """Replace only the container boundary. Fixtures contain no camera data."""
    def __init__(self, work):
        self.work = work
        self.calls = []
        self.failure = None
        self.stop_at = None

    def host(self, path):
        return self.work / Path(path).relative_to("/work")

    def __call__(self, cmd, env, log=None):
        stage = cmd[2] if cmd[1] == "paper" else cmd[1]
        self.calls.append((stage, cmd, env.copy()))
        if stage == "install":
            assert env["HF_TOKEN"] == "test-token"
            return
        assert "HF_TOKEN" not in env
        assert not any(key in env for key in ("ACTIVEBENCH_SIM_PYTHON", "ACTIVEBENCH_ROOT_OVERRIDE",
                                              "ACTIVEBENCH_WORKSPACE_BOX_POLICY",
                                              "ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS",
                                              "ACTIVEBENCH_OWNER_GC_POLICY"))
        if stage in ("ensure", "fetch"):
            assert "ACTIVEBENCH_AGENT_SOURCE" not in env
            return
        assert env["ACTIVEBENCH_IMAGE"] == "activebench"
        assert Path(env["ACTIVEBENCH_AGENT_SOURCE"]).name == "my agent"
        if stage == "python":
            assert env["ACTIVEBENCH_GPU"] == "0"
            if cmd[2] == "-c":
                assert cmd[-1] == "/work/env/bin/python"
            else:
                assert "check-plan" in cmd
            return
        scene, level = cmd[3:5]
        group = self.host(env["ACTIVEBENCH_PAPER_ROOTS"]) / f"{scene}__{level}"
        if stage == "freeze":
            assert env["ACTIVEBENCH_GPU"] == "0"
            spec = yaml.safe_load(self.host(env["ACTIVEBENCH_PAPER_METHOD_CONFIG"]).read_text())
            method = cmd[5]
            entry = spec["methods"][method]
            assert entry["agent"] == "/opt/activebench-agent/agent.py:build"
            cells = []
            for lv in spec["levels"]:
                scene_cell = f"{scene}__{lv}__s0"
                data = dict(method=dict(entry, source_sha256=spec["source_sha256"]),
                            input_policy="per_method_minimal_required_gt_v1",
                            workspace_box_policy="start_box_40x40x10_v1",
                            transport="ros2_v1", ros_sensor_payloads=True)
                config = dict(seed=0, episode=dict(max_sim_time=300, clock_mode="realtime_wall_v1"))
                cells.append(dict(key=scene_cell+"__"+method, scene_cell=scene_cell, alias=method,
                                  identity_data=data, config=config))
            plan = dict(denominator=len(cells), cells=cells, identity=digest(cells),
                        output_layout="activebench_campaign_output_v1")
            write_json(group / "campaign.json", plan)
            write_json(group / "manifest.json", manifest_for(plan))
            return
        assert stage == "execute"
        if self.stop_at == (scene, group.parent.name):
            raise SystemExit(130)
        plan = json.loads((group / "campaign.json").read_text())
        rows = []
        for c in reversed(plan["cells"]):
            condition = c["scene_cell"].split("__")[1]
            row = dict(method=c["alias"], scene=scene, condition=condition, seed=0, acquisition="completed",
                       comparable=True, qualification="qualified", offline_reconstruction="completed",
                       coverage_status="completed", coverage_observed_frac=0.25, psnr=21, ssim=.75, lpips=.3)
            if self.failure == (scene, condition, group.parent.name):
                row.update(qualification="failed", comparable=False, failure="failed test fixture")
            rows.append(row)
        write_json(group / "report/results.json", dict(schema="activebench_campaign_results_v1",
                   rows=rows, denominator=len(rows), recipe_identity=plan["identity"], offline_backend="gsplat"))
        (group / "report/results.csv").touch()
        if any(not row["comparable"] for row in rows):
            raise SystemExit(1)


@pytest.fixture
def mock_launch(local, tmp_path, monkeypatch):
    recorder = CampaignRecorder(tmp_path / "work")
    monkeypatch.setattr(methods.Installation, "images", lambda self: set())
    monkeypatch.setattr(methods, "run_command", recorder)
    return recorder


def test_full_schedule_freezes_before_the_first_flight(local, mock_launch, tmp_path, monkeypatch):
    monkeypatch.setenv("ACTIVEBENCH_SIM_PYTHON", "/host/only/python")
    monkeypatch.setenv("ACTIVEBENCH_WORKSPACE_BOX_POLICY", "scene_v1")
    monkeypatch.setenv("ACTIVEBENCH_WORKSPACE_BOX_SCENE_METHODS", "/opt/activebench-agent/agent.py:build")
    args = [*local, "--out", "case", "--agent-python", "/work/env/bin/python",
            "--agent-options", '{"learning_rate": 1e-5}']
    main(args)
    stages = [x[0] for x in mock_launch.calls]
    assert stages == ["ensure", "fetch", "install", "python"] + ["freeze"]*18 + ["execute"]*18
    base = tmp_path / "work/benchmarks/case"
    plan = yaml.safe_load((base / "plan.yaml").read_text())
    assert len(plan["slots"]) == 72
    assert plan["methods"]["my-agent"]["options"] == {"learning_rate": 1e-5}
    assert plan["methods"]["my-agent"]["python"] == "/work/env/bin/python"
    assert all(s["seed"] == 0 and s["seconds"] == 300 for s in plan["slots"])
    assert len({(s["pass_number"], s["scene"], s["level"]) for s in plan["slots"]}) == 72
    assert set(plan["scenes"]) == {p.parent.name for p in (ROOT / "scenes").glob("*/scene.yaml")}
    summary = json.loads((base / "summary.json").read_text())
    assert summary["total"] == summary["valid"] == 72
    assert summary["metrics"]["coverage_percent"] == dict(mean=25., sd=0., valid_passes=3)
    with (base / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 72
    assert [r["level"] for r in rows[:4]] == list(bench.LEVELS)
    assert all(r["valid"] == "True" for r in rows)


def test_prepare_resume_and_failures_are_counted(local, mock_launch, tmp_path):
    args = [*local, "--out", "test", "--scene", "apartment_1", "--level", "d1"]
    main(args + ["--prepare-only"])
    assert "execute" not in [x[0] for x in mock_launch.calls]
    root = tmp_path / "work/benchmarks/test"
    assert not (root / "results.csv").exists()
    with pytest.raises(SystemExit):
        main(args)
    with pytest.raises(SystemExit):
        main(args + ["--resume", "--passes", "1"])
    mock_launch.stop_at = "apartment_1", "pass-2"
    with pytest.raises(SystemExit) as exc:
        main(args + ["--resume"])
    assert exc.value.code == 130
    assert json.loads((root / "summary.json").read_text())["valid"] == 1
    assert len(list(csv.DictReader((root / "results.csv").open()))) == 3
    mock_launch.calls.clear()
    mock_launch.stop_at = None
    mock_launch.failure = "apartment_1", "d1", "pass-2"
    with pytest.raises(SystemExit) as exc:
        main(args + ["--resume"])
    assert exc.value.code == 1
    assert [x[0] for x in mock_launch.calls] == ["ensure", "fetch", "install"] + ["python"]*3 + ["execute"]*2
    summary = json.loads((root / "summary.json").read_text())
    assert (summary["valid"],summary["total"]) == (2,3)
    assert [x["valid"] for x in summary["passes"]] == [1, 0, 1]
    with (root / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows[1]["failure"] == "failed test fixture" and not rows[1]["psnr"]
    mock_launch.calls.clear()
    with pytest.raises(SystemExit) as exc:
        main(args + ["--resume"])
    assert exc.value.code == 1
    assert "execute" not in [x[0] for x in mock_launch.calls]
    (Path(local[-1]) / "agent.py").write_text("# changed\n")
    mock_launch.calls.clear()
    with pytest.raises(SystemExit):
        main(args + ["--resume"])
    assert not mock_launch.calls


@pytest.mark.parametrize("fault", ["wrong method", "wrong recipe", "duplicate", "missing"])
def test_foreign_or_truncated_report_fails_closed(local, mock_launch, tmp_path, fault):
    args = [*local, "--out", "scores", "--scene", "apartment_1", "--passes", "1"]
    main(args)
    file = tmp_path / "work/benchmarks/scores/pass-1/apartment_1__all/report/results.json"
    data = json.loads(file.read_text())
    if fault == "wrong method":
        data["rows"][0]["method"] = "someone-else"
    elif fault == "wrong recipe":
        data["recipe_identity"] = "unrelated"
    elif fault == "duplicate":
        data["rows"][0] = data["rows"][1]
    else:
        data["rows"].pop()
    write_json(file, data)
    with pytest.raises(SystemExit) as exc:
        main(args + ["--resume"])
    assert exc.value.code == 2


def test_equal_pass_means_and_missing_scores():
    def row(p, score):
        return dict(pass_number=p, valid=score is not None, psnr=score, ssim=score, lpips=score,
                    coverage_percent=score)
    result = summarize([row(1, 1.), row(1, 3.), row(2, 6.), row(2, None), row(3, None)], 3)
    assert result["total"] == 5 and result["valid"] == 3
    assert result["metrics"]["psnr"] == dict(mean=4., sd=8**.5, valid_passes=2)
    assert summarize([row(1, None)], 1)["metrics"]["psnr"] == dict(mean=None, sd=None, valid_passes=0)


def test_paper_execute_runs_existing_serial_path(tmp_path):
    """Record argv only. No campaign or GPU process may run here."""
    group = tmp_path / "apartment_1__all"
    group.mkdir()
    (group / "campaign.json").write_text("{}")
    recorder = tmp_path / "bencheval/bin/python"
    recorder.parent.mkdir(parents=True)
    recorder.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$ARGS_OUT"\n')
    recorder.chmod(0o755)
    log = tmp_path / "commands"
    env = dict(os.environ, ACTIVEBENCH_ROOT=str(ROOT), ACTIVEBENCH_PAPER_ROOTS=str(tmp_path),
               ACTIVEBENCH_SIM_PYTHON=str(recorder), ACTIVEBENCH_ENVS_DIR=str(tmp_path),
               ARGS_OUT=str(log), OFFLINE_JOBS="2")
    subprocess.run(["bash", ROOT / "docker/paper.sh", "execute", "apartment_1", "all"],
                   env=env, cwd=tmp_path, check=True)
    execution, table = log.read_text().splitlines()
    assert execution.startswith(f"-m activebench campaign-ros --resume --out-dir {group} --execute ")
    assert "--offline-jobs 1 " in execution and "--acquisition-limit" not in execution
    assert "docker/paper_table.py" in table


def test_all_groups_checked_first_even_on_resume(local, mock_launch, tmp_path):
    args = [*local, "--out", "cohort", "--passes", "1"]
    main(args + ["--prepare-only"])
    root = tmp_path / "work/benchmarks/cohort"
    last = root / "pass-1" / f"{bench.SCENES[-1]}__all" / "manifest.json"
    data = json.loads(last.read_text())
    data["denominator"] = 3
    write_json(last, data)
    with pytest.raises(SystemExit) as exc:
        main(args + ["--resume"])
    assert exc.value.code == 2
    assert not any(action == "execute" for action, _, _ in mock_launch.calls)


def test_installed_references_and_override(local, mock_launch, tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("ACTIVEBENCH_IMAGE", "research/bench:local")
    write_json(tmp_path / "work/activebench-eval-install.json", {"installed_scenes": {"export": ["apartment_1"]}})
    calls = []
    monkeypatch.setattr(methods, "run_command", lambda cmd, env: calls.append((cmd, env)))
    bench.prepare_inputs(methods.Installation(), ["apartment_1"], {"ACTIVEBENCH_IMAGE": "research/bench:local"})
    assert [c[0][1] for c in calls] == ["fetch"]
    assert calls[0][0][2:] == ["--scenes", "apartment_1", "--weights", "evaluator"]
    assert "HF_TOKEN" not in calls[0][1]


def test_missing_custom_python_stops_before_freeze(local, mock_launch, tmp_path, monkeypatch):
    def dispatch(cmd, env, log=None):
        if cmd[1:3] == ["python", "-c"]:
            assert env["ACTIVEBENCH_GPU"] == "0" and "HF_TOKEN" not in env
            proc = subprocess.run([sys.executable, *cmd[2:]], text=True, capture_output=True)
            assert proc.returncode == 1 and "not executable inside the container" in proc.stderr
            raise SystemExit(proc.returncode)
        mock_launch(cmd, env, log)

    monkeypatch.setattr(methods, "run_command", dispatch)
    with pytest.raises(SystemExit) as exc:
        main(local + ["--agent-python", str(tmp_path / "missing/python"), "--out", "missing"])
    assert exc.value.code == 1
    assert not (tmp_path / "work/benchmarks/missing").exists()
    assert [c[0] for c in mock_launch.calls] == ["ensure", "fetch", "install"]


@pytest.mark.parametrize("policy", ["workspace_box_policy", "input_policy"])
def test_changed_permissions_stop_before_dispatch(local, mock_launch, tmp_path, policy):
    args = [*local, "--out", "box", "--scene", "apartment_1", "--passes", "1"]
    main(args + ["--prepare-only"])
    group = tmp_path / "work/benchmarks/box/pass-1/apartment_1__all"
    plan = json.loads((group / "campaign.json").read_text())
    plan["cells"][0]["identity_data"][policy] = "scene_v1"
    plan["identity"] = digest(plan["cells"])
    write_json(group / "campaign.json", plan)
    write_json(group / "manifest.json", manifest_for(plan))
    with pytest.raises(SystemExit) as exc:
        main(args + ["--resume"])
    assert exc.value.code == 2
    assert "execute" not in [stage for stage, _, _ in mock_launch.calls]


def test_invalid_scores_never_count_as_valid(local, mock_launch, tmp_path):
    args = [*local, "--out", "numbers", "--scene", "apartment_1", "--passes", "1"]
    main(args)
    root = tmp_path / "work/benchmarks/numbers"
    path = root / "pass-1/apartment_1__all/report/results.json"
    data = json.loads(path.read_text())
    data["rows"][0]["psnr"] = float("nan")
    data["rows"][1]["coverage_observed_frac"] = 1.1
    data["rows"][2]["ssim"] = None
    data["rows"][3]["coverage_status"] = "unavailable"
    path.write_text(json.dumps(data))
    with pytest.raises(SystemExit) as exc:
        main(args + ["--resume"])
    assert exc.value.code == 1
    result = json.loads((root / "summary.json").read_text())
    assert (result["valid"], result["total"]) == (0, 4)
    assert all(v["mean"] is None for v in result["metrics"].values())


def test_short_resume_restores_frozen_settings_and_checks_code(local, mock_launch, tmp_path, capsys):
    args = [*local, "--out", "original", "--scene", "interior_0637", "--level", "d2", "--passes", "2",
            "--agent-python", "/work/env/bin/python", "--agent-options", '{"lr":1e-5}']
    main(args + ["--prepare-only"])
    root = tmp_path / "work/benchmarks/original"
    saved = (root / "plan.yaml").read_bytes()
    main(["bench", "--resume", "original"])
    assert saved == (root / "plan.yaml").read_bytes()
    assert json.loads((root / "summary.json").read_text())["valid"] == 2
    assert len([c for c in mock_launch.calls if c[0] == "execute"]) == 2
    assert "\r" not in capsys.readouterr().out
    (Path(local[-1]) / "agent.py").write_text("# changed during pause\n")
    mock_launch.calls.clear()
    for flags in ([], ["--passes", "1"], ["--agent-options", '{"lr":1}']):
        with pytest.raises(SystemExit) as exc:
            main(["bench", "--resume", "original", *flags])
        assert exc.value.code == 2
    assert not mock_launch.calls


def test_pause_restores_signal_handler_and_skips_finished_group(local, mock_launch, tmp_path, monkeypatch, capsys):
    prior = signal.getsignal(signal.SIGINT)
    root = tmp_path / "work/benchmarks/pause"

    def hit_interrupt(cmd, env, log=None):
        mock_launch(cmd, env, log)
        if cmd[1:3] == ["paper", "execute"]:
            assert env["ACTIVEBENCH_BENCH_PAUSE"] == "/work/benchmarks/pause/.pause"
            assert signal.getsignal(signal.SIGINT) is not prior
            signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(methods, "run_command", hit_interrupt)
    with pytest.raises(SystemExit) as exc:
        main([*local, "--out", "pause", "--scene", "apartment_1"])
    assert exc.value.code == 130 and (root / ".pause").is_file()
    assert signal.getsignal(signal.SIGINT) is prior
    assert "activebench bench --resume pause" in capsys.readouterr().out
    snapshot = Progress.open(root).read()
    assert snapshot["pause"] and snapshot["valid"] == 4 and snapshot["total"] == 12
    assert [r["phase"] for r in snapshot["rows"]] == ["Scored"]*4 + ["Pending"]*8
    monkeypatch.setattr(methods, "run_command", mock_launch)
    main(["bench", "--resume", "pause"])
    assert not (root / ".pause").exists()
    assert [Path(env["ACTIVEBENCH_PAPER_ROOTS"]).name for phase, _, env in mock_launch.calls
            if phase == "execute"] == ["pass-1", "pass-2", "pass-3"]
    assert Progress.open(root).read()["valid"] == 12


def test_monitor_reads_only_changed_status_and_keeps_settings_private(local, mock_launch, tmp_path, monkeypatch):
    main([*local, "--out", "ui", "--agent-options", '{"secret":"never-forward"}', "--prepare-only"])
    root = tmp_path / "work/benchmarks/ui"
    monitor = Progress.open(root)
    group = (1, "apartment_1")
    paths = [path for path, _ in monitor.files[group]]
    for path in paths:
        write_json(path, dict(acquisition="planned"))
    assert len(monitor.read()["rows"]) == 72
    changes = []
    original = Path.read_text

    def read(path, *args, **kwargs):
        changes.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    monitor.read(group)
    assert changes == []
    write_json(paths[0], dict(acquisition="completed", offline_reconstruction="completed"))
    write_json(paths[1], dict(acquisition="completed", offline_reconstruction="running"))
    write_json(paths[2], dict(acquisition="failed", failure="never-forward"))
    data = monitor.read(group)
    assert changes == paths[:3]
    assert [r["phase"] for r in data["rows"][:4]] == ["Evaluated", "Scoring", "Failed", "Pending"]
    assert (data["captured"], data["evaluated"], data["valid"], data["failed"]) == (2, 1, 0, 1)
    assert "never-forward" not in json.dumps(data)
    assert str(tmp_path) not in json.dumps(data)
    assert not (root / "results.csv").exists()


def test_offline_monitor_snapshot_is_read_only(local, mock_launch, tmp_path):
    mock_launch.failure = "apartment_1", "d1", "pass-1"
    with pytest.raises(SystemExit) as exc:
        main([*local, "--out", "snapshot", "--scene", "apartment_1", "--passes", "1"])
    assert exc.value.code == 1
    root = tmp_path / "work/benchmarks/snapshot"
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*")}
    output = tmp_path / "view.html"
    main(["view", str(root), "--no-browser", "--output", str(output)])
    html = output.read_text()
    assert "const live = false" in html and '"coverage": 25.0' in html
    assert '"phase": "Failed"' in html and '"failed": 1' in html
    assert str(tmp_path) not in html and "failed test fixture" not in html
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*")}


@pytest.mark.parametrize("arg", ["../unsafe", "/tmp", "missing"])
def test_bad_short_resume_precedes_setup(local, arg):
    with pytest.raises(SystemExit) as exc:
        main(["bench", "--resume", arg])
    assert exc.value.code == 2


def test_second_owner_cannot_clear_a_pending_pause(local, mock_launch, tmp_path):
    main([*local, "--out", "owned", "--passes", "1", "--prepare-only"])
    root = tmp_path / "work/benchmarks/owned"
    mock_launch.calls.clear()
    with bench.campaign_lock(root):
        (root / ".pause").touch()
        with pytest.raises(SystemExit) as exc:
            main(["bench", "--resume", "owned"])
        assert exc.value.code == 2
        assert not mock_launch.calls and (root / ".pause").exists()


def test_pause_during_preparation_keeps_frozen_groups(local, mock_launch, tmp_path, monkeypatch):
    def interrupt(cmd, env, log=None):
        mock_launch(cmd, env, log)
        if cmd[1:3] == ["paper", "freeze"]:
            signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(methods, "run_command", interrupt)
    with pytest.raises(SystemExit) as exc:
        main([*local, "--out", "prep", "--passes", "1", "--prepare-only"])
    assert exc.value.code == 130
    root = tmp_path / "work/benchmarks/prep"
    frozen, = root.glob("pass-*/*/campaign.json")
    stamp = frozen.stat().st_mtime_ns
    monkeypatch.setattr(methods, "run_command", mock_launch)
    main(["bench", "--resume", "prep", "--prepare-only"])
    assert len(list(root.glob("pass-*/*/campaign.json"))) == 6
    assert frozen.stat().st_mtime_ns == stamp and not (root / ".pause").exists()
    assert "execute" not in [stage for stage, _, _ in mock_launch.calls]
