"""Validate TRACE's image contract; optional CPU gate or required CUDA map/plan/export.

The synthetic CUDA loop is an interface smoke, not a simulator flight or a quality
comparison. Source, adapter and native algorithms are not patched by this check.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

PIN = "17364d424437958f6b7cc2247bf51262d1a77a27"
WEIGHT_SHA = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/out/trace-smoke.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite " + str(args.output))
    report = dict(schema="activebench_method_smoke_v1", method="trace", environment="trace",
                  scope="cpu_contract" if args.cpu_only else "synthetic_cuda_map_plan_export", stages={})

    def stage(name, fn):
        started = time.monotonic()
        try:
            result = fn()
            report["stages"][name] = dict(ok=True, result=result)
        except Exception as exc:
            report["stages"][name] = dict(ok=False, error=str(exc), traceback=traceback.format_exc())
        report["stages"][name]["seconds"] = time.monotonic() - started

    def env():
        versions = dict(python=sys.version.split()[0], executable=sys.executable)
        for name in ("torch", "torchvision", "torchmetrics", "numpy", "scipy", "open3d", "cv2",
                     "omegaconf", "einops", "jaxtyping", "imgviz", "trimesh", "skimage", "plyfile"):
            module = importlib.import_module(name)
            versions[name] = getattr(module, "__version__", None)
        import torch
        from diff_gaussian_rasterization_2d import _C
        assert versions["python"] == "3.9.19", versions
        assert torch.__version__ == "2.8.0+cu128", torch.__version__
        assert torch.version.cuda == "12.8", torch.version.cuda
        assert versions["torchmetrics"] == "1.6.1", versions
        assert versions["trimesh"] == "4.4.1", versions
        assert versions["cv2"] == "4.6.0", versions
        pins = Path(__file__).with_name("requirements-delta.txt").read_text().splitlines()
        for entry in pins:
            if entry and not entry.startswith("#"):
                name, version = entry.split("==")
                assert importlib.metadata.version(name) == version, entry
        versions["rasterizer"] = _C.__file__
        return versions

    def source():
        repo = os.environ["TRACE_REPO"]
        head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", repo, "status", "--porcelain"], text=True)
        assert head == PIN, head
        assert not dirty.strip(), dirty
        for path in ("LICENSE", "config/planner/trace_default.yaml", "config/mapper/incremental.yaml"):
            assert (Path(repo) / path).is_file(), path
        return dict(repo=repo, commit=head, clean=True)

    agents = []

    def worker():
        from activebench.registry import build_agent
        import activebench.realtime_rpc
        agent = build_agent("trace", {"scene_bbox": [[-3., 0., -3.], [3., 2.5, 3.]]}, allow_streaming=True,
                            factory_input_policy="realtime_factory_inputs_v1")
        info = agent.info()
        assert info.conda_env == "trace" and agent.repo_root == os.environ["TRACE_REPO"]
        assert "habitat_sim" not in sys.modules
        agents.append(agent)
        return dict(agent=type(agent).__name__, environment=info.conda_env, protocol=info.protocol)

    def weights():
        path = Path(os.environ["TORCH_HOME"]) / "hub/checkpoints/alexnet-owt-7be5be79.pth"
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for data in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(data)
        assert path.stat().st_size == 244408911 and digest.hexdigest() == WEIGHT_SHA, str(path)
        return dict(path=str(path), sha256=digest.hexdigest())

    def cuda_loop():
        import numpy as np
        import torch
        from activebench.api import Observation
        from activebench.common.camera import CameraIntrinsics, CameraPose
        assert torch.cuda.is_available(), "CUDA is required; use --cpu-only only for the CPU contract gate"
        agent = agents[0]
        agent.reset(0)
        pose = CameraPose.from_xyz_yaw_pitch([0., 1.2, 0.], 0., 0.)
        width, height = 320, 240
        intrinsics = CameraIntrinsics.from_hfov(width, height, 90.)
        v, u = np.mgrid[0:height, 0:width]
        rgb = np.stack([u * 255 // width, v * 255 // height, ((u + v) % 64) * 4], -1).astype(np.uint8)
        depth = np.full((height, width), 2., dtype=np.float32)
        steps = []
        for step in range(2):
            obs = Observation(rgb=rgb, pose=pose, time=float(step), intrinsics=intrinsics, depth=depth, step=step)
            action = agent.act(obs)
            torch.cuda.synchronize()
            assert action.waypoints, "empty native trajectory"
            for item in action.waypoints:
                assert np.isfinite(item.position).all() and np.isfinite([item.yaw, item.pitch]).all()
            pose = action.waypoints[-1]
            steps.append(dict(waypoints=len(action.waypoints), capture_mode=action.capture_mode))
        # Read the existing adapter's declared export; do not edit native state.
        with tempfile.TemporaryDirectory() as directory:
            exported = agent.export_reconstruction(directory)
            files = sorted(path.name for path in Path(directory).iterdir())
            assert files, "native export is empty"
        return dict(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                    decisions=steps, export=exported, export_files=files)

    stage("environment", env)
    stage("source", source)
    stage("worker", worker)
    if not args.cpu_only:
        stage("weights", weights)
        if all(value["ok"] for value in report["stages"].values()):
            stage("cuda_map_plan_export", cuda_loop)
        else:
            report["stages"]["cuda_map_plan_export"] = dict(ok=False, blocked="prerequisite stage failed")
    report["ok"] = all(value["ok"] for value in report["stages"].values())
    report["gpu_qualified"] = report["ok"] and not args.cpu_only
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(dict(ok=report["ok"], gpu_qualified=report["gpu_qualified"], receipt=str(args.output))))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
