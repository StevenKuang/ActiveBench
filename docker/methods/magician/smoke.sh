#!/bin/bash
# MAGICIAN image smoke test (registry entry magician-adapter-v3). Run inside the image:
#   activebench-env bash /opt/activebench/docker/methods/magician/smoke.sh
# Prints one JSON object on stdout (method chatter goes to stderr); exits non-zero when
# any required check fails.
#
# Checks: locked env versions, the four rebuilt CUDA extensions (import + recorded SASS
# archs), the pinned MAGICIAN checkout and the platform's provenance capture of it, the
# adapter's worker-side construction (registry.build_agent('magician-adapter-v3'), as the
# realtime worker builds it), the staged weights
# against weights.json and, when a GPU and the weights are present, one real planning step
# of the released pipeline on a synthetic box room (model load, SCONE occupancy, RaDe-GS
# rasterizer renders, beam search) with a no-hit static_mesh_segment stub. The box room is
# a contract check, not a benchmark scene.
#
# Environment knobs:
#   MAGICIAN_SMOKE_ALLOW_MISSING_WEIGHTS=1   do not fail when /data/methods/magician is absent
#   MAGICIAN_SMOKE_GPU=0|1|auto (default auto) run the GPU planning step
set -uo pipefail
PY="${ACTIVEBENCH_ENVS_DIR:-/opt/conda/envs}/magician/bin/python"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export MAGICIAN_SMOKE_WEIGHTS_JSON="${MAGICIAN_SMOKE_WEIGHTS_JSON:-$HERE/weights.json}"
MAGICIAN_SMOKE_SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/magician-smoke.XXXXXX")" || exit 2
export MAGICIAN_SMOKE_SCRATCH
trap 'rm -rf "$MAGICIAN_SMOKE_SCRATCH"' EXIT
cd "$MAGICIAN_SMOKE_SCRATCH" || exit 2
"$PY" -B - <<'PYEOF'
import hashlib, json, os, subprocess, sys, time, traceback
from pathlib import Path

# Keep stdout for the JSON report; route everything the method prints to stderr.
report_out = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
sys.stdout = sys.stderr

ENTRY = "magician-adapter-v3"
report = {"schema": "activebench_method_smoke_v1", "method": ENTRY, "environment": "magician",
          "python": sys.executable, "checks": {}}
failed = []


def check(name, fn, required=True):
    t0 = time.monotonic()
    try:
        value = fn()
        report["checks"][name] = {"ok": True, "value": value,
                                  "seconds": round(time.monotonic() - t0, 3)}
        return value
    except Exception as exc:
        report["checks"][name] = {"ok": False, "required": required,
                                  "error": "%s: %s" % (type(exc).__name__, exc),
                                  "trace": traceback.format_exc()[-2000:]}
        if required:
            failed.append(name)
        return None


REPO = os.environ.get("MAGICIAN_REPO", "")
PINNED = "1aad178728910d0a514a7c69b09f339fa558223f"
SITE = Path(sys.prefix) / "lib/python3.10/site-packages"


def env_versions():
    import numpy, torch, torchvision
    out = {"python": sys.version.split()[0], "numpy": numpy.__version__,
           "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "torchvision": torchvision.__version__,
           "cuda_available": torch.cuda.is_available()}
    assert out["python"] == "3.10.20", out
    assert out["torch"] == "2.11.0+cu130" and out["torch_cuda"] == "13.0", out
    assert out["numpy"] == "2.2.5", out
    if torch.cuda.is_available():
        out["device"] = torch.cuda.get_device_name(0)
        out["capability"] = list(torch.cuda.get_device_capability(0))
        out["torch_arch_list"] = torch.cuda.get_arch_list()
    return out


def extensions():
    import importlib
    import torch  # noqa: F401  (extensions resolve libc10/libtorch/libcudart through torch)
    out = {}
    for mod in ("pytorch3d._C", "diff_gaussian_rasterization._C", "simple_knn._C",
                "fused_ssim_cuda"):
        m = importlib.import_module(mod)
        assert str(m.__file__).startswith(str(SITE)), m.__file__
        out[mod] = m.__file__
    import pytorch3d, fused_ssim  # noqa: F401
    out["pytorch3d_version"] = pytorch3d.__version__
    archs = Path("/opt/wheels/magician/cuda-archs.txt").read_text().strip().splitlines()
    assert len(archs) == 4 and all("sm_90" in line for line in archs), archs
    out["build_archs"] = archs
    out["build"] = json.loads(Path("/opt/wheels/magician/BUILD.json").read_text())
    return out


def other_imports():
    import importlib
    return {mod: getattr(importlib.import_module(mod), "__version__", "ok")
            for mod in ("trimesh", "lmdb", "scipy", "matplotlib", "plotly", "iopath", "rtree")}


def optional_imports():
    import importlib
    mods = {}
    for mod in ("open3d", "cv2", "skimage", "plyfile"):
        try:
            mods[mod] = getattr(importlib.import_module(mod), "__version__", "ok")
        except Exception as exc:
            mods[mod] = "unavailable: %s" % exc
    return mods


def repository():
    assert REPO, "MAGICIAN_REPO is not set"
    head = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    assert head == PINNED, head
    status = subprocess.check_output(["git", "-C", REPO, "status", "--porcelain=v1"], text=True)
    from activebench.runtime import external_repo
    assert external_repo("MAGICIAN") == REPO, external_repo("MAGICIAN")
    from activebench.environment_snapshot import capture_repository
    snap = capture_repository(REPO)
    results = Path(REPO) / "results"
    assert os.access(results, os.W_OK), "%s is not writable (adapter frame scratch)" % results
    return {"head": head, "status": status.splitlines(),
            "provenance_hashed_files": snap["coverage"]["hashed_files"]}


def weights():
    entries = json.load(open(os.environ["MAGICIAN_SMOKE_WEIGHTS_JSON"]))
    out = {}
    for e in entries:
        staged = Path("/data/methods/magician") / e["target"]
        seen = Path(REPO) / e["target"]  # the in-image symlink the upstream code opens
        if not staged.is_file():
            out[e["id"]] = "missing: %s" % staged
            continue
        assert seen.is_symlink() and os.path.realpath(seen) == os.path.realpath(staged), seen
        h = hashlib.sha256()
        with open(seen, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        out[e["id"]] = "ok" if h.hexdigest() == e["sha256"] else "SHA MISMATCH " + h.hexdigest()
    bad = {k: v for k, v in out.items() if v != "ok"}
    allow = os.environ.get("MAGICIAN_SMOKE_ALLOW_MISSING_WEIGHTS") == "1"
    if bad and not (allow and all(v.startswith("missing") for v in bad.values())):
        raise RuntimeError("weights not usable: %s" % bad)
    return out


import numpy as np
BBOX = np.array([[0.0, 0.0, 0.0], [4.0, 2.5, 4.0]])
AGENT = {}


def surface_npz():
    rng = np.random.default_rng(0)
    pts = []
    for axis in range(3):
        for side in (0, 1):
            p = rng.uniform(BBOX[0], BBOX[1], size=(4000, 3))
            p[:, axis] = BBOX[side, axis]
            pts.append(p)
    path = Path(os.environ["MAGICIAN_SMOKE_SCRATCH"]) / "surface.npz"
    np.savez(path, points=np.concatenate(pts).astype(np.float32))
    return str(path)


def build_agent():
    # As the realtime worker builds the agent (activebench.realtime_rpc).
    from activebench.registry import build_agent
    receipt = {}
    agent = build_agent(ENTRY, {"scene_bbox": BBOX.tolist(),
                                "surface_samples_path": surface_npz(),
                                "beam_width": 3, "beam_steps": 2, "seed": 0},
                        allow_streaming=True, factory_input_policy="realtime_factory_inputs_v1",
                        factory_input_receipt=receipt)
    import macarons.testers.magician_planning  # noqa: F401  (RaDe-GS path + pytorch3d)
    from macarons.utility.macarons_utils import Settings, Camera, Scene  # noqa: F401
    info = agent.info()
    assert info.conda_env == "magician" and info.protocol == "released_beam_mesh_v3", info
    assert os.path.realpath(agent.repo_root) == os.path.realpath(REPO), agent.repo_root
    AGENT["agent"] = agent
    return {"repo_root": agent.repo_root, "world_scale": agent.world_scale,
            "info": dict(info.__dict__), "delivered_keys": sorted(receipt.get("delivered_keys", []))}


def gpu_step():
    import torch
    from activebench.api import Observation
    from activebench.common.camera import CameraIntrinsics, CameraPose
    agent = AGENT["agent"]
    size = 128
    f = (size / 2.0) / np.tan(np.deg2rad(30.0))  # the adapter's fov=60 deg contract
    intr = CameraIntrinsics(width=size, height=size, fx=f, fy=f, cx=size / 2.0, cy=size / 2.0)
    pose = CameraPose.from_xyz_yaw_pitch([2.0, 1.2, 2.0], yaw=0.3, pitch=0.0)
    u, v = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    local = np.stack([(u - intr.cx) / f, -(v - intr.cy) / f, np.ones_like(u)], -1)
    world = local @ pose.rotation_matrix().T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(world > 0, (BBOX[1] - pose.position) / world,
                     (BBOX[0] - pose.position) / world)
    depth = np.where(np.isfinite(t) & (t > 0), t, np.inf).min(-1).astype(np.float32)
    rgb = np.full((size, size, 3), 128, dtype=np.uint8)
    agent.set_scene_query(lambda request: {"locations": []})
    agent.reset(seed=0)
    obs = Observation(rgb=rgb, pose=pose, time=0.0, intrinsics=intr, depth=depth)
    t0 = time.monotonic()
    action = agent.act(obs)
    torch.cuda.synchronize()
    d = action.to_dict()
    assert d["kind"] == "move_to", d
    return {"action": d, "seconds": round(time.monotonic() - t0, 2),
            "native_points": int(agent._full_pc.shape[0])}


check("env_versions", env_versions)
check("cuda_extensions", extensions)
check("imports", other_imports)
check("optional_imports", optional_imports, required=False)
check("repository", repository)
weights_state = check("weights", weights)
if check("adapter", build_agent) is not None:
    import torch
    mode = os.environ.get("MAGICIAN_SMOKE_GPU", "auto")
    have_weights = weights_state is not None and all(v == "ok" for v in weights_state.values())
    if mode == "1" or (mode == "auto" and torch.cuda.is_available() and have_weights):
        check("gpu_planning_step", gpu_step)
    else:
        report["checks"]["gpu_planning_step"] = {"ok": None, "skipped": True,
            "reason": "cuda_available=%s weights_ok=%s mode=%s" % (
                torch.cuda.is_available(), have_weights, mode)}
report["failed"] = failed
report["ok"] = not failed
report_out.write(json.dumps(report, indent=1, default=str) + "\n")
report_out.flush()
sys.exit(1 if failed else 0)
PYEOF
