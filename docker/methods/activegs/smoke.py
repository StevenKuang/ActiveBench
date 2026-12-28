"""ActiveGS image smoke test (run by smoke.sh with the activegs env python).

Stages: env imports, rebuilt rasterizer, upstream source pin, LPIPS weights, worker-side
construction of the registry entry activegs-native-loop-v1 (exactly as the realtime worker
builds it), and, when a GPU is visible, two decisions of ActiveGS's own loop (mapper.run with
its Gaussian map, voxel map and confidence planner) behind the adapter, plus a native Gaussian
export. Prints one JSON object on stdout; exits non-zero if any executed stage failed. No
simulator is needed: the synthetic frame is a fronto-parallel wall, and
has_missing_surface=False means the planner never calls the candidate_depth service.
"""
import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback

PINNED_COMMIT = "558121a00b2eca84d9851a609e99ebb8e26ea2d8"
DGR2D_COMMIT = "53be5e91b2d81081ae0829d5b5c16d47b98293fb"
ALEXNET = ("torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
           "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02", 244408911)
ENTRY = "activegs-native-loop-v1"
BBOX_YUP = [[-3.0, 0.0, -3.0], [3.0, 2.5, 3.0]]

report = {"schema": "activebench_method_smoke_v1", "method": ENTRY, "environment": "activegs", "stages": {}}
failed = []
# Upstream and native libraries print progress on fd 1: keep fd 1 for the JSON only.
sys.stdout.flush()
real_stdout = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)


def stage(name):
    def wrap(fn):
        t0 = time.monotonic()
        try:
            result = fn()
            report["stages"][name] = {"ok": True, "seconds": round(time.monotonic() - t0, 3),
                                      **(result or {})}
        except BaseException as error:  # includes pdb's BdbQuit from upstream set_trace
            failed.append(name)
            report["stages"][name] = {"ok": False, "seconds": round(time.monotonic() - t0, 3),
                                      "error": "%s: %s" % (type(error).__name__, error),
                                      "traceback": traceback.format_exc()[-4000:]}
        return fn
    return wrap


@stage("env_imports")
def _():
    versions = {"python": sys.version.split()[0], "executable": sys.executable}
    for name in ("torch", "torchvision", "torchmetrics", "numpy", "scipy", "open3d", "cv2",
                 "omegaconf", "einops", "jaxtyping", "imgviz", "trimesh", "PIL", "tqdm"):
        module = importlib.import_module(name)
        versions[name] = getattr(module, "__version__", "?")
    import torch
    versions["torch_cuda"] = torch.version.cuda
    assert sys.version.startswith("3.9.19"), sys.version
    assert torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8", torch.__version__
    habitat = importlib.util.find_spec("habitat_sim")
    return {"versions": versions,
            "habitat_sim_in_env": habitat is not None,
            "note": "habitat_sim intentionally omitted from the method env (sim runs in the platform process)"}


@stage("rasterizer")
def _():
    import torch  # noqa: F401  (loads libcudart.so.12 before the extension)
    import diff_gaussian_rasterization_2d
    from diff_gaussian_rasterization_2d import _C
    out = {"module": diff_gaussian_rasterization_2d.__file__, "extension": _C.__file__,
           "pinned_commit": DGR2D_COMMIT}
    receipt = "/opt/wheels/activegs/cuda-archs.txt"
    if os.path.exists(receipt):
        out["build_cuda_archs"] = open(receipt).read().strip()
        assert "sm_90" in out["build_cuda_archs"], "build receipt lacks sm_90"
    return out


@stage("upstream_source")
def _():
    repo = os.environ.get("ACTIVEGS_REPO", "")
    assert repo and os.path.isdir(repo), "ACTIVEGS_REPO unset or missing: %r" % repo
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], check=True,
                          capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "-C", repo, "status", "--porcelain"], check=True,
                            capture_output=True, text=True).stdout
    for rel in ("config/mapper/incremental.yaml", "config/planner/confidence.yaml",
                "mapping/gaussian_map.py", "planning/confidence.py"):
        assert os.path.isfile(os.path.join(repo, rel)), rel
    assert head == PINNED_COMMIT, head
    assert status.strip() == "", status
    from activebench.environment_snapshot import capture_repository
    snapshot = capture_repository(repo)
    assert snapshot["git_head"] == PINNED_COMMIT
    return {"repo": repo, "git_head": head, "clean": True,
            "provenance_source_files": len(snapshot["source_sha256"])}


@stage("weights")
def _():
    torch_home = os.environ.get("TORCH_HOME", "")
    path = os.path.join(torch_home, "hub", "checkpoints", os.path.basename(ALEXNET[0]))
    assert os.path.isfile(path), "missing %s (stage weights.json into /data/methods/activegs/)" % path
    size = os.path.getsize(path)
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    assert size == ALEXNET[2] and digest.hexdigest() == ALEXNET[1], (size, digest.hexdigest())
    return {"path": path, "bytes": size, "sha256": digest.hexdigest()}


def construct(**options):
    # As the realtime worker builds the agent (activebench.realtime_rpc).
    from activebench.registry import build_agent
    receipt = {}
    agent = build_agent(ENTRY, {"scene_bbox": BBOX_YUP, **options}, allow_streaming=True,
                        factory_input_policy="realtime_factory_inputs_v1",
                        factory_input_receipt=receipt)
    return agent, receipt


@stage("worker_construction")
def _():
    import activebench.realtime_rpc, activebench.embodiment_receivers  # noqa: F401,E401  (the worker's modules)
    agent, receipt = construct()
    info = agent.info()
    assert info.name == "activegs" and info.conda_env == "activegs", info
    assert str(agent.repo_root) == os.path.abspath(os.environ.get("ACTIVEGS_REPO", "")), agent.repo_root
    assert agent.planner_config == "confidence", agent.planner_config
    assert "habitat_sim" not in sys.modules and "rclpy" not in sys.modules
    # Nothing native is built before the first decision, so this stage needs no GPU.
    return {ENTRY: {"class": type(agent).__name__, "info_name": info.name, "protocol": info.protocol,
                    "conda_env": info.conda_env, "needs_depth": info.needs_depth,
                    "required_priors": list(info.required_priors),
                    "required_services": list(info.required_services),
                    "repo_root": str(agent.repo_root), "planner_config": agent.planner_config,
                    "delivered_keys": sorted(receipt.get("delivered_keys", []))}}


def synthetic_observation(pose, step, t):
    import numpy as np
    from activebench.api import Observation
    from activebench.common.camera import CameraIntrinsics
    width, height = 320, 240
    intrinsics = CameraIntrinsics.from_hfov(width, height, 90.0)
    v, u = np.mgrid[0:height, 0:width]
    rgb = np.stack([(u * 255 // width), (v * 255 // height), ((u + v) % 64) * 4], -1).astype(np.uint8)
    depth = np.full((height, width), 2.0, dtype=np.float32)  # wall 2 m ahead
    return Observation(rgb=rgb, pose=pose, time=t, intrinsics=intrinsics, depth=depth, step=step)


def run_loop(decisions, output_dir):
    import numpy as np
    import torch
    from activebench.common.camera import CameraPose
    agent, _ = construct(output_dir=output_dir)
    agent.reset(0)
    # The adapter runs ActiveGS's mapper.run in its own thread under the common acquisition deadline.
    agent.set_acquisition_deadline(time.monotonic() + float(os.environ.get("ACTIVEGS_SMOKE_DEADLINE_S", "600")))
    pose = CameraPose.from_xyz_yaw_pitch([0.0, 1.2, 0.0], 0.0, 0.0)
    steps = []
    # Decision 1 starts the native loop on the initial frame; the planner publishes its first path on the empty
    # map. Each later decision delivers the frame captured at the previous path's endpoint: the native loop maps
    # it (Gaussian and voxel map) and plans again.
    for step in range(decisions):
        t0 = time.monotonic()
        action = agent.act(synthetic_observation(pose, step, float(step)))
        torch.cuda.synchronize()
        assert action.kind == "trajectory", action.kind
        waypoints = list(action.waypoints)
        assert waypoints, "empty trajectory"
        for item in waypoints:
            assert np.isfinite(item.position).all() and np.isfinite([item.yaw, item.pitch]).all()
        pose = waypoints[-1]
        steps.append({"step": step, "seconds": round(time.monotonic() - t0, 3),
                      "waypoints": len(waypoints), "capture_mode": action.capture_mode,
                      "endpoint": [round(float(x), 4) for x in pose.position]})
    return agent, steps


def native_loop_events(output_dir):
    with open(os.path.join(output_dir, "native-loop.jsonl")) as stream:
        events = [json.loads(line)["event"] for line in stream]
    return events, {name: events.count(name) for name in sorted(set(events))}


if "worker_construction" not in failed:
    import torch
    if torch.cuda.is_available():
        report["gpu"] = {"name": torch.cuda.get_device_name(0),
                         "capability": "sm_%d%d" % torch.cuda.get_device_capability(0),
                         "torch_arch_list": torch.cuda.get_arch_list()}

        @stage("native_loop_activegs")
        def _():
            decisions = int(os.environ.get("ACTIVEGS_SMOKE_DECISIONS", "2"))
            output_dir = os.path.join(tempfile.mkdtemp(prefix="activegs-smoke-"), "agent")
            agent, steps = run_loop(decisions, output_dir)
            out = {"decisions": steps}
            if decisions >= 2:
                # The export stops the native loop at its bridge (close) and saves the native map through the
                # public map getters; it fails on an empty or non-finite map.
                with tempfile.TemporaryDirectory() as directory:
                    exported = agent.export_reconstruction(directory)
                    out["gaussians"] = int(exported["primitives"])
                    out["export"] = {"files": sorted(os.listdir(directory)),
                                     "result": exported if isinstance(exported, (dict, str, list)) else str(exported)}
                assert out["gaussians"] > 0, "no Gaussians after a mapped frame"
            else:
                out["close"] = agent.close(timeout_s=120.0)
            events, out["native_loop_events"] = native_loop_events(output_dir)
            required = ["native_loop_composed", "native_public_path"] + (["actual_capture"] if decisions >= 2 else [])
            for name in required:
                assert name in events, (name, out["native_loop_events"])
            return out
        # No stage for the zero-step initialization variant of ActiveGS: it has no released entry.
    else:
        report["gpu"] = None
        report["stages"]["native_loop_activegs"] = {"ok": None, "skipped": "no CUDA device visible"}

report["ok"] = not failed
report["failed"] = failed
real_stdout.write(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
real_stdout.flush()
sys.exit(1 if failed else 0)
