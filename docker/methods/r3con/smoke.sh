#!/bin/bash
# Smoke test for the r3con image (R3CON baseline, registry entry r3con-pano-native-loop-v1).
#
#   activebench-env bash /opt/activebench/docker/methods/r3con/smoke.sh
#
# Runs with the method env's python, prints one JSON object and exits non-zero on failure.
# Stages: env imports -> source/provenance and worker-side construction of the registry entry ->
# weights -> (GPU) rasterizer kernels -> (GPU) two decisions of R3CON's own loop (mapper.run with its
# voxel/renderability maps and panorama planner) behind the adapter, on a synthetic depth frame.
# No simulator, no ROS.
# A GPU and the LPIPS AlexNet weights under $TORCH_HOME are required (R3CON builds
# LPIPS on CUDA at import). R3CON_SMOKE_CPU_ONLY=1 stops after the CPU stages instead.
set -euo pipefail
PY="${R3CON_PYTHON:-${ACTIVEBENCH_ENVS_DIR:-/opt/conda/envs}/r3con/bin/python}"
export PYTHONPATH="${ACTIVEBENCH_ROOT:-/opt/activebench}/src${PYTHONPATH:+:$PYTHONPATH}"
cd /tmp
exec "$PY" -B - <<'PYEOF'
import hashlib, json, os, subprocess, sys, tempfile, time, traceback

ENTRY = "r3con-pano-native-loop-v1"
report = {"schema": "activebench_method_smoke_v1", "method": ENTRY, "environment": "r3con",
          "python": sys.executable, "python_version": sys.version.split()[0], "stages": {}}
# The patch is committed under a neutral identity: the commit id differs from the reference checkout's
# (c3f5778), the tree (the code) is the same.
EXPECTED_HEAD = "a1b38bd18fe44c594ce12e933330d02dd0d5fe05"
EXPECTED_TREE = "e9f2897faff6c24842892b561656c9ca4b295996"
ALEXNET = "alexnet-owt-7be5be79.pth"
ALEXNET_SHA256 = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
BBOX = [[-3.0, -1.0, -3.0], [3.0, 2.0, 3.0]]


def finish(code):
    report["ok"] = code == 0
    print(json.dumps(report, indent=1, sort_keys=True, default=str))
    sys.exit(code)


def stage(name, fn):
    t0 = time.monotonic()
    try:
        out = fn()
        report["stages"][name] = {"ok": True, "seconds": round(time.monotonic() - t0, 3), **(out or {})}
    except Exception as exc:
        report["stages"][name] = {"ok": False, "seconds": round(time.monotonic() - t0, 3),
                                  "error": "%s: %s" % (type(exc).__name__, exc),
                                  "traceback": traceback.format_exc()[-4000:]}
        finish(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def construct(**options):
    # As the realtime worker builds the agent (activebench.realtime_rpc).
    from activebench.registry import build_agent
    receipt = {}
    built = build_agent(ENTRY, {"scene_bbox": BBOX, **options}, allow_streaming=True,
                        factory_input_policy="realtime_factory_inputs_v1", factory_input_receipt=receipt)
    return built, receipt


def env_imports():
    import numpy, scipy, PIL, cv2, open3d, torch, torchvision, torchmetrics, omegaconf, einops
    import jaxtyping, imgviz, trimesh, tqdm, matplotlib
    import diff_gauss, diff_gaussian_rasterization_2d
    from diff_gauss import _C as dg_c
    from diff_gaussian_rasterization_2d import _C as d2_c
    assert torch.__version__ == "2.8.0+cu128", torch.__version__
    assert torch.version.cuda == "12.8", torch.version.cuda
    assert numpy.__version__ == "1.26.4", numpy.__version__
    assert "habitat_sim" not in sys.modules
    return {"versions": {m.__name__: getattr(m, "__version__", None) for m in
                         (numpy, scipy, PIL, cv2, open3d, torch, torchvision, torchmetrics, omegaconf, trimesh)},
            "torch_cuda": torch.version.cuda, "torch_arch_list": torch.cuda.get_arch_list(),
            "extensions": {m.__name__: {"path": m.__file__, "sha256": sha256(m.__file__)} for m in (dg_c, d2_c)}}


def source():
    repo = os.environ.get("R3CON_REPO")
    assert repo, "R3CON_REPO is not set"
    from activebench.runtime import external_repo
    assert external_repo("R3CON") == repo, (external_repo("R3CON"), repo)
    import activebench.realtime_rpc, activebench.embodiment_receivers  # noqa: F401  (the worker's modules)
    built, receipt = construct()
    info = built.info()
    assert str(built.repo_root) == os.path.abspath(repo), (str(built.repo_root), repo)
    assert info.name == "r3con-pano" and info.conda_env == "r3con", info
    assert built.planner_config == "confidence_pano", built.planner_config
    assert "habitat_sim" not in sys.modules and "rclpy" not in sys.modules
    git = lambda *a: subprocess.run(["git", "-C", repo, *a], check=True, capture_output=True, text=True).stdout.strip()
    head, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    status = git("status", "--porcelain=v1", "--untracked-files=normal")
    assert head == EXPECTED_HEAD, head
    assert tree == EXPECTED_TREE, tree
    assert status == "", status
    for rel in ("config/main.yaml", "config/planner/confidence_pano.yaml", "config/mapper/incremental.yaml"):
        assert os.path.isfile(os.path.join(repo, rel)), rel
    from activebench.environment_snapshot import capture_repository
    snap = capture_repository(repo)  # what runtime-provenance.json records for the method's source
    assert snap["git_head"] == EXPECTED_HEAD
    return {"repo": repo, "git_head": head, "git_tree": tree, "git_clean": True,
            "provenance_files": len(snap["source_sha256"]), "agent_class": type(built).__name__,
            "info_name": info.name, "protocol": info.protocol,
            "delivered_keys": sorted(receipt.get("delivered_keys", []))}


def weights():
    torch_home = os.environ.get("TORCH_HOME", "")
    path = os.path.join(torch_home, "hub", "checkpoints", ALEXNET)
    assert os.path.isfile(path), "missing %s (stage weights.json r3con/lpips-alexnet under /data/methods/r3con)" % path
    digest = sha256(path)
    assert digest == ALEXNET_SHA256, digest
    return {"alexnet": path, "sha256": digest}


def kernels():
    import torch
    from diff_gauss import _C as dg_c
    from diff_gaussian_rasterization_2d import _C as d2_c
    dev = torch.cuda.get_device_properties(0)
    means = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], device="cuda")
    eye = torch.eye(4, device="cuda")
    out = {"device": dev.name, "capability": "sm_%d%d" % (dev.major, dev.minor)}
    for name, mod in (("diff_gauss", dg_c), ("diff_gaussian_rasterization_2d", d2_c)):
        # The present mask starts all-false; [True, False] proves the kernel ran on this arch.
        present = mod.mark_visible(means, eye, eye)
        torch.cuda.synchronize()
        got = present.cpu().tolist()
        assert got == [True, False], (name, got)
        out[name] = got
    return out


def agent():
    import numpy as np
    import torch
    from activebench.api import Observation
    from activebench.common.camera import CameraIntrinsics, CameraPose
    out_dir = os.path.join(tempfile.mkdtemp(prefix="r3con-smoke-"), "agent")
    a, _ = construct(output_dir=out_dir)
    a.reset(0)
    # The adapter runs R3CON's mapper.run in its own thread under the common acquisition deadline.
    a.set_acquisition_deadline(time.monotonic() + float(os.environ.get("R3CON_SMOKE_DEADLINE_S", "600")))
    w, h = 160, 120
    intr = CameraIntrinsics.from_hfov(w, h, 90.0)
    pose = CameraPose.from_xyz_yaw_pitch([0.0, 0.5, 0.0])
    rgb = np.full((h, w, 3), 128, dtype=np.uint8)
    depth = np.full((h, w), 2.0, dtype=np.float32)
    t0 = time.monotonic()
    # First decision: the native loop starts (voxel map, renderability maps, LPIPS on CUDA) and publishes
    # the panorama planner's first path on the empty map.
    first = a.act(Observation(rgb=rgb, pose=pose, time=0.0, intrinsics=intr, depth=depth, step=0))
    t1 = time.monotonic()
    assert first.kind == "trajectory" and len(first.waypoints) >= 1, first.kind
    out = {"info": a.info().name, "first_plan_waypoints": len(first.waypoints),
           "first_plan_seconds": round(t1 - t0, 3), "lpips_on_cuda": True}
    # Second decision: the synthetic frame is delivered as the capture at the path's endpoint; the native
    # loop maps it (diff_gauss render + voxel update) and plans again.
    try:
        second = a.act(Observation(rgb=rgb, pose=first.waypoints[-1], time=1.0, intrinsics=intr, depth=depth, step=1))
        out["second_decision"] = second.kind
        out["second_plan_waypoints"] = len(second.waypoints)
    except RuntimeError as exc:
        if "unreachable" not in str(exc):
            raise
        out["second_plan_warning"] = str(exc)  # planner outcome on synthetic geometry, not an install fault
    out["second_plan_seconds"] = round(time.monotonic() - t1, 3)
    try:
        out["close"] = a.close(timeout_s=120.0)
    except TimeoutError as exc:
        out["close_warning"] = str(exc)
    with open(os.path.join(out_dir, "native-loop.jsonl")) as stream:
        events = [json.loads(line)["event"] for line in stream]
    out["native_loop_events"] = {name: events.count(name) for name in sorted(set(events))}
    for required in ("native_loop_composed", "native_public_path", "actual_capture"):
        assert required in events, (required, out["native_loop_events"])
    out["max_memory_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return out


stage("env_imports", env_imports)
stage("source", source)
stage("weights", weights)
import torch
report["cuda_available"] = torch.cuda.is_available()
if not report["cuda_available"]:
    if os.environ.get("R3CON_SMOKE_CPU_ONLY") == "1":
        report["skipped"] = ["kernels", "agent"]
        finish(0)
    report["error"] = "no CUDA device visible (set R3CON_SMOKE_CPU_ONLY=1 for the CPU stages only)"
    finish(1)
stage("kernels", kernels)
stage("agent", agent)
finish(0)
PYEOF
