#!/bin/bash
# FisherRF method-image smoke test (registry entry fisherrf-public-api-v1). Run inside the image:
#   activebench-env bash /opt/activebench/docker/methods/fisherrf/smoke.sh
# Prints one JSON object on stdout; exits non-zero on any failure.
#
# Without a GPU it checks the interpreter, the locked torch build, the three rebuilt CUDA
# extensions (import + .so location), the upstream FisherRF modules the adapter imports,
# the realtime worker module, and builds the registry entry fisherrf-public-api-v1 exactly as
# the method process does (registry.build_agent, both the legacy and the realtime factory-input
# path). With a visible GPU (and FISHERRF_SMOKE_GPU != 0) it also runs one tiny selection round
# of the entry's public FisherRF selector: the released trainer train.py (3DGS fit with
# simple-knn + vanilla rasterizer fwd/bwd), the released Hessian acquisition HRegSelector
# (modified rasterizer fwd/bwd) and the native Gaussian export, on synthetic frames.
set -euo pipefail
PY="${FISHERRF_PYTHON:-${ACTIVEBENCH_ENVS_DIR:-/opt/conda/envs}/fisherrf/bin/python}"
SMOKE_TMP="$(mktemp -d "${TMPDIR:-/tmp}/fisherrf-smoke.XXXXXX")"
trap 'rm -rf "$SMOKE_TMP"' EXIT
export FISHERRF_SMOKE_TMP="$SMOKE_TMP"
cd "$SMOKE_TMP"
"$PY" - <<'PYEOF'
import contextlib
import json
import os
import sys
import traceback
from pathlib import Path

ENTRY = "fisherrf-public-api-v1"
report = {"schema": "activebench_method_smoke_v1", "method": ENTRY, "environment": "fisherrf", "ok": False,
          "python": sys.executable, "python_version": sys.version.split()[0], "checks": {}}


def check(name, fn):
    # Method code prints progress (and tqdm bars); keep stdout for the JSON report only.
    try:
        with contextlib.redirect_stdout(sys.stderr):
            value = fn()
        report["checks"][name] = {"ok": True, "value": value}
        return value
    except BaseException as exc:  # recorded, then the whole smoke fails
        report["checks"][name] = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc),
                                  "traceback": traceback.format_exc().splitlines()[-6:]}
        return None


def interpreter():
    assert sys.version_info[:2] == (3, 10), sys.version
    envs = Path(os.environ.get("ACTIVEBENCH_ENVS_DIR", "/opt/conda/envs"))
    assert Path(sys.prefix) == envs / "fisherrf", (sys.prefix, str(envs))
    from activebench.runtime import conda_python
    assert os.path.abspath(conda_python("fisherrf")) == os.path.abspath(sys.executable), \
        (conda_python("fisherrf"), sys.executable)
    return {"prefix": sys.prefix, "envs_dir": str(envs)}


def torch_build():
    import numpy
    import torch
    assert torch.__version__ == "2.8.0+cu128", torch.__version__
    assert torch.version.cuda.startswith("12.8"), torch.version.cuda
    assert numpy.__version__ == "2.2.6", numpy.__version__
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "numpy": numpy.__version__,
            "arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else None,
            "cuda_available": torch.cuda.is_available()}


def extensions():
    import importlib
    import torch  # noqa: F401  (loads libc10/libcudart before the extensions)
    site = Path(sys.prefix) / "lib" / "python3.10" / "site-packages"
    out = {}
    for name in ("diff_gaussian_rasterization", "diff_gaussian_rasterization._C",
                 "modified_diff_gaussian_rasterization", "modified_diff_gaussian_rasterization._C",
                 "simple_knn._C"):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        assert site.resolve() in path.parents, (name, str(path))
        out[name] = str(path)
    vanilla = importlib.import_module("diff_gaussian_rasterization")
    modified = importlib.import_module("modified_diff_gaussian_rasterization")
    assert vanilla.GaussianRasterizer is not modified.GaussianRasterizer
    assert out["diff_gaussian_rasterization._C"] != out["modified_diff_gaussian_rasterization._C"]
    return out


def repository():
    from activebench.registry import build_agent
    from activebench.runtime import external_repo
    repo = external_repo("FisherRF")
    assert repo == os.environ.get("FISHERRF_REPO"), (repo, os.environ.get("FISHERRF_REPO"))
    # The source root the released entry's selector resolves (FISHERRF_REPO).
    selector = build_agent(ENTRY, dict(OPTIONS)).selector
    assert selector.repo_root == str(Path(repo).resolve()), selector.repo_root
    for name in ("active/H_reg.py", "train.py", "scene/dataset_readers.py"):
        assert (Path(repo) / name).is_file(), name
    # The same provenance probe every realtime cell runs on FISHERRF_REPO (cli.py).
    from activebench.environment_snapshot import capture_repository
    captured = capture_repository(repo)
    provenance = Path("/opt/wheels/fisherrf/ACTIVEBENCH_SOURCE.json")
    summary = {k: v for k, v in captured.items() if not isinstance(v, (dict, list))} \
        if isinstance(captured, dict) else str(type(captured))
    return {"repo": repo, "capture_repository": summary,
            "provenance": json.loads(provenance.read_text()) if provenance.is_file() else None}


def upstream_modules():
    repo = os.environ["FISHERRF_REPO"]
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import importlib
    out = {}
    for name in ("arguments", "scene.cameras", "scene.gaussian_model", "scene.colmap_loader",
                 "gaussian_renderer", "utils.graphics_utils", "utils.loss_utils", "active.H_reg"):
        module = importlib.import_module(name)
        assert Path(module.__file__).resolve().is_relative_to(Path(repo).resolve()), module.__file__
        out[name] = module.__file__
    from active.H_reg import HRegSelector  # noqa: F401
    return out


def worker_modules():
    import activebench.realtime_rpc  # the method-process entry (python -m activebench.realtime_rpc)
    import activebench.rpc  # noqa: F401
    from activebench.registry import default_env, native_reconstruction
    assert default_env(ENTRY) == "fisherrf"
    return {"realtime_rpc": activebench.realtime_rpc.WIRE_PROTOCOL,
            "native_reconstruction": native_reconstruction(ENTRY)}


OPTIONS = {"scene_bbox": [[-2.0, 0.0, -2.0], [2.0, 2.5, 2.0]], "width": 64, "height": 48,
           "hfov": 90.0, "seed": 0}


def build_agents():
    from activebench.plugins import FACTORY_INPUT_POLICY
    from activebench.registry import build_agent
    legacy = build_agent(ENTRY, dict(OPTIONS))
    receipt = {}
    realtime = build_agent(ENTRY, dict(OPTIONS), allow_streaming=True, factory_input_policy=FACTORY_INPUT_POLICY,
                           factory_input_receipt=receipt)
    info = realtime.info()
    as_dict = info.__dict__ if hasattr(info, "__dict__") else dict(info)
    return {"legacy": type(legacy).__name__, "realtime": type(realtime).__name__,
            "info": json.loads(json.dumps(as_dict, default=str)),
            "factory_receipt_keys": sorted(receipt)}


def gpu_round():
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        return {"skipped": "no visible CUDA device"}
    if os.environ.get("FISHERRF_SMOKE_GPU", "1") == "0":
        return {"skipped": "FISHERRF_SMOKE_GPU=0"}
    import time
    from PIL import Image
    from activebench.api import CaptureRecord
    from activebench.common.camera import CameraPose
    from activebench.registry import build_agent
    tmp = Path(os.environ["FISHERRF_SMOKE_TMP"])
    rng = np.random.default_rng(0)
    history = []
    for index in range(3):
        path = tmp / ("rgb_%02d.png" % index)
        Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(path)
        pose = CameraPose.from_xyz_yaw_pitch([0.3 * index - 0.3, 1.2, 0.0], yaw=0.4 * index)
        history.append(CaptureRecord(pose=pose, time=float(index), rgb_path=str(path)))
    candidates = [CameraPose.from_xyz_yaw_pitch([0.0, 1.2, 0.5 * k], yaw=1.0 * k) for k in range(3)]
    # The released entry's selector (the released train.py, then HRegSelector) under the common
    # acquisition deadline, as the worker runs it; 30 trainer iterations and 2000 initial points keep it short.
    agent = build_agent(ENTRY, dict(OPTIONS, train_iterations=30, num_init_points=2000,
                                    output_dir=str(tmp / "selector")))
    agent.reset(0)
    agent.set_acquisition_deadline(time.monotonic() + float(os.environ.get("FISHERRF_SMOKE_DEADLINE_S", "600")))
    best = agent.selector.select(history, candidates)
    assert 0 <= best < len(candidates), best
    # The export decodes the released PLY output; it fails on an empty or non-finite model.
    export = agent.export_reconstruction(tmp / "native")
    return {"device": torch.cuda.get_device_name(0),
            "capability": "sm_%d%d" % torch.cuda.get_device_capability(0),
            "best": best, "gaussians": int(export["primitives"]),
            "export": json.loads(json.dumps(export, default=str))}


check("interpreter", interpreter)
check("torch", torch_build)
check("extensions", extensions)
check("repository", repository)
check("upstream_modules", upstream_modules)
check("worker_modules", worker_modules)
check("build_agent", build_agents)
check("gpu_round", gpu_round)
report["ok"] = all(item["ok"] for item in report["checks"].values())
sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
sys.exit(0 if report["ok"] else 1)
PYEOF
