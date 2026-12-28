#!/bin/bash
# ActiveGAMER method image smoke test (registry entry activegamer-adapter-v2). Run inside the image:
#   activebench-env bash /opt/activebench/docker/methods/activegamer/smoke.sh
# Prints one JSON object and exits non-zero on any failure.
#
# Checks, all with the method env's own interpreter (conda_python("activegamer")):
#   1. interpreter and key package versions match the locks (py 3.9.19, torch 2.8.0 cu12.8,
#      numpy 2.0.2, cv2 5.0.0, open3d 0.17.0, mmengine 0.10.7, torchmetrics 1.8.2);
#   2. $ACTIVEGAMER_REPO is what external_repo("ActiveGAMER") resolves, at the pinned
#      upstream/submodule commits, with exactly the build-time tree diff
#      (update_splatam.sh copy + activebench_fix1);
#   3. method-process imports (activebench.rpc, activebench.realtime_rpc, the adapter, the
#      released configuration files of both configuration families and the CPU part of
#      ActiveGAMER's planner) load without habitat_sim or rclpy, and habitat_sim is absent
#      from the env (declared drop);
#   4. both fix1 changes behave: lerp_quaternions on identical orientations and the batched
#      find_free_indices equal the dense reference on a small grid (CPU);
#   5. registry.build_agent("activegamer-adapter-v2", ...) constructs the worker-side agent for
#      both configuration families, as the realtime worker does, and `config_family:
#      released_dataset` resolves per scene (MP3D -> mp3d, others -> replica_office0);
#   6. GPU (skipped only in build mode): the rebuilt w-depth rasterizer carries SASS for this
#      GPU and runs forward+backward; the AlexNet LPIPS weight is present under TORCH_HOME
#      with the weights.json sha256; upstream splatam imports; the adapter's _initialize runs
#      on a synthetic RGB-D frame (SplaTAM map + ActiveGSPlanner construction, no simulator)
#      with the configuration family ACTIVEGAMER_SMOKE_FAMILY (default replica_office0).
#   ACTIVEGAMER_SMOKE_STEP=1 additionally runs one act() against a synthetic constant-depth
#   candidate_depth service. Synthetic inputs check interfaces only; they are not results.
#
# ACTIVEGAMER_SMOKE_BUILD=1 (no GPU, no /data mount): step 6 is reported as skipped.
set -euo pipefail
ENVS_DIR="${ACTIVEBENCH_ENVS_DIR:-/opt/conda/envs}"
PY="${ENVS_DIR}/activegamer/bin/python"
[ -x "$PY" ] || { echo "{\"ok\": false, \"error\": \"missing ${PY}\"}"; exit 1; }
export ACTIVEGAMER_SMOKE_WEIGHTS="${ACTIVEGAMER_SMOKE_WEIGHTS:-${ACTIVEBENCH_ROOT:-/opt/activebench}/docker/methods/activegamer/weights.json}"
exec "$PY" -B - <<'PY'
import hashlib, json, os, subprocess, sys, tempfile, traceback
from pathlib import Path

COMMITS = {"activegamer": "2b6dfebc1048cc25961823e9a6ca441fe2d03db3",
           "splatam": "da6bbcd24c248dc884ac7f49d62e91b841b26ccc",
           "dgr": "cb65e4b86bc3bd8ed42174b72a62e8d3a3a71110"}
WHEELS = Path(os.environ.get("ACTIVEGAMER_SMOKE_WHEELS", "/opt/wheels/activegamer"))
ENTRY = "activegamer-adapter-v2"
build_mode = os.environ.get("ACTIVEGAMER_SMOKE_BUILD") == "1"
report = {"schema": "activebench_method_smoke_v1", "method": ENTRY, "environment": "activegamer",
          "ok": False, "build_mode": build_mode, "python": sys.executable,
          "python_version": sys.version.split()[0]}
failures = []


def check(name, condition, detail=None):
    report.setdefault("checks", {})[name] = bool(condition) if detail is None else {"ok": bool(condition), "detail": detail}
    if not condition:
        failures.append(name)


def git(repo, *args):
    # The tree is root-owned in the image; enroot/podman may run us as another uid.
    return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), *args],
                          check=True, capture_output=True, text=True).stdout


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


try:
    import numpy as np
    import torch
    import cv2, open3d, mmengine, torchmetrics

    versions = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "numpy": np.__version__,
                "cv2": cv2.__version__, "open3d": open3d.__version__, "mmengine": mmengine.__version__,
                "torchmetrics": torchmetrics.__version__}
    report["versions"] = versions
    check("python_3_9_19", report["python_version"] == "3.9.19")
    check("torch_2_8_0_cu128", torch.__version__ == "2.8.0+cu128" and torch.version.cuda == "12.8", torch.__version__)
    check("locked_versions", versions["numpy"] == "2.0.2" and versions["cv2"] == "5.0.0"
          and versions["open3d"] == "0.17.0" and versions["mmengine"] == "0.10.7"
          and versions["torchmetrics"] == "1.8.2", versions)

    # 2. source tree
    from activebench.runtime import conda_python, external_repo
    check("conda_python_resolves_env",
          os.path.realpath(conda_python("activegamer")) == os.path.realpath(sys.executable), conda_python("activegamer"))
    repo = Path(external_repo("ActiveGAMER"))
    report["activegamer_repo"] = str(repo)
    check("repo_from_env", str(repo) == os.environ.get("ACTIVEGAMER_REPO") == "/opt/methods/ActiveGAMER", str(repo))
    heads = {"activegamer": git(repo, "rev-parse", "HEAD").strip(),
             "splatam": git(repo / "third_party/splatam", "rev-parse", "HEAD").strip(),
             "dgr": git(repo / "third_party/splatam/diff-gaussian-rasterization-w-depth.git", "rev-parse", "HEAD").strip()}
    check("pinned_commits", heads == COMMITS, heads)
    tree = git(repo, "diff") == (WHEELS / "activegamer-tree.diff").read_text()
    sub = git(repo / "third_party/splatam", "diff") == (WHEELS / "splatam-tree.diff").read_text()
    check("tree_diff_matches_build", tree and sub)
    check("fix1_markers", all("ACTIVEBENCH_FIX1" in (repo / p).read_text() for p in
                              ("src/planner/rotation_planner_v2.py", "src/slam/splatam/exploration_map.py")))

    # 3. method-process imports
    import importlib.util
    import activebench.rpc, activebench.realtime_rpc, activebench.embodiment_receivers
    import activebench.adapters.activegamer_adapter_v2 as adapter_module
    from activebench.registry import build_agent
    sys.path[:0] = [str(repo), str(repo / "third_party/splatam")]
    from mmengine import Config
    report["upstream_num_iter"] = {}
    for family, (main_config, room_config) in sorted(adapter_module.CONFIG_FAMILIES.items()):
        cfg = Config.fromfile(str(repo / main_config), lazy_import=False)
        Config.fromfile(str(repo / room_config), lazy_import=False)
        report["upstream_num_iter"][family] = cfg.general.num_iter
    from src.planner.active_gs_planner import ActiveGSPlanner  # noqa: F401
    from src.planner.rotation_planner_v2 import lerp_quaternions
    from src.slam.splatam.exploration_map import ExplorationMap
    check("no_habitat_sim_or_rclpy_loaded", "habitat_sim" not in sys.modules and "rclpy" not in sys.modules)
    check("habitat_sim_absent_from_env", importlib.util.find_spec("habitat_sim") is None)

    # 4. fix1 behavior (CPU)
    q = np.array([0.0, 0.0, 0.0, 1.0])
    quats, steps = lerp_quaternions(q, q.copy(), 10)
    check("fix1_lerp_identical_orientation", steps == 1 and len(quats) == 2 and np.isfinite(quats).all())
    grid = torch.zeros(12, 12, 12)
    grid[3, 4, 5] = grid[8, 2, 9] = grid[6, 6, 6] = 1
    query = torch.stack(torch.meshgrid(*(torch.arange(12),) * 3, indexing="ij"), -1).reshape(-1, 3)
    emap = ExplorationMap.__new__(ExplorationMap)
    emap.voxel_size = 0.1
    kept, dropped = emap.find_free_indices(grid, query, dist_thre=0.25, batch_size=7)
    dense = torch.norm(query[:, None, :].float() - torch.nonzero(grid == 1).float()[None], dim=2).min(1)[0]
    mask = dense * 0.1 > 0.25
    check("fix1_batched_free_indices_equal_dense",
          torch.equal(kept, query[mask]) and torch.equal(dropped, query[~mask]))

    # 5. worker-side adapter construction, as the realtime worker builds it (activebench.realtime_rpc)
    scene_bbox = [[-2.0, 0.0, -2.0], [2.0, 2.5, 2.0]]

    def construct(family, **options):
        receipt = {}
        built = build_agent(ENTRY, {"scene_bbox": scene_bbox, "config_family": family, **options},
                            allow_streaming=True, factory_input_policy="realtime_factory_inputs_v1",
                            factory_input_receipt=receipt)
        return built, receipt

    infos = {}
    for family in sorted(adapter_module.CONFIG_FAMILIES):
        agent, receipt = construct(family)
        info = agent.info()
        infos[family] = {"name": info.name, "protocol": info.protocol, "conda_env": info.conda_env,
                         "required_services": list(info.required_services),
                         "delivered_keys": sorted(receipt.get("delivered_keys", []))}
        check("adapter_info_" + family, info.name == "activegamer" and info.conda_env == "activegamer"
              and info.protocol == adapter_module.PROTOCOL and agent.config_family == family
              and info.required_services == ["candidate_depth"]
              and os.path.realpath(agent.repo_root) == os.path.realpath(str(repo)), infos[family])
    report["adapter_info"] = infos
    # The campaign passes config_family: released_dataset, which is resolved from the episode's scene
    # before construction (activegamer_adapter_v2.resolve_cell_options).
    resolved = {path: adapter_module.resolve_cell_options(
        ENTRY, {"config_family": adapter_module.RESOLVE_PER_SCENE}, {"scene_path": path})["config_family"]
        for path in ("data/scene_datasets/mp3d/17DRP5sb8fy/17DRP5sb8fy.glb",
                     "data/scene_datasets/habitat-test-scenes/apartment_1.glb")}
    check("config_family_resolution", list(resolved.values()) == ["mp3d", "replica_office0"], resolved)
    report["cuda_available"] = torch.cuda.is_available()
    family = os.environ.get("ACTIVEGAMER_SMOKE_FAMILY", "replica_office0")

    # 6. GPU, weights and upstream construction
    if build_mode and not torch.cuda.is_available():
        report["gpu_checks"] = "skipped (build mode)"
    else:
        check("cuda_available", torch.cuda.is_available())
        major, minor = torch.cuda.get_device_capability()
        arch = "sm_%d%d" % (major, minor)
        report["gpu"] = {"name": torch.cuda.get_device_name(), "arch": arch}
        archs = (WHEELS / "cuda-archs.txt").read_text()
        check("rasterizer_has_sass_for_gpu", arch in archs.split("elf=[")[1].split("]")[0], archs.strip())

        weights = json.load(open(os.environ["ACTIVEGAMER_SMOKE_WEIGHTS"]))
        torch_home = Path(os.environ.get("TORCH_HOME", ""))
        for item in weights:
            path = Path("/data/methods/activegamer") / item["target"]
            ok = path.is_file() and path.stat().st_size == item["bytes"] and sha256(path) == item["sha256"]
            check("weight_" + item["id"], ok, str(path))
        alex = torch_home / "hub/checkpoints/alexnet-owt-7be5be79.pth"
        check("torch_home_resolves_alexnet", alex.is_file(), str(alex))
        if not failures:
            from utils.recon_helpers import setup_camera
            from diff_gaussian_rasterization import GaussianRasterizer
            w, h = 64, 48
            k = np.array([[40.0, 0, w / 2], [0, 40.0, h / 2], [0, 0, 1]])
            cam = setup_camera(w, h, k, np.eye(4))
            n = 64
            g = torch.Generator(device="cuda").manual_seed(0)
            means = torch.cat([torch.rand(n, 2, device="cuda", generator=g) - 0.5,
                               torch.full((n, 1), 2.0, device="cuda")], 1).requires_grad_()
            colors = torch.rand(n, 3, device="cuda", generator=g).requires_grad_()
            out, radii, depth = GaussianRasterizer(cam)(
                means3D=means, means2D=torch.zeros_like(means, requires_grad=True),
                opacities=torch.full((n, 1), 0.8, device="cuda"), colors_precomp=colors,
                scales=torch.full((n, 3), 0.05, device="cuda"),
                rotations=torch.tensor([[1.0, 0, 0, 0]], device="cuda").repeat(n, 1))
            (out.sum() + depth.sum()).backward()
            torch.cuda.synchronize()
            check("rasterizer_forward_backward", out.shape == (3, h, w) and bool(out.sum() > 0)
                  and bool(torch.isfinite(means.grad).all()) and int((radii > 0).sum()) > 0,
                  {"rendered_sum": float(out.sum()), "visible": int((radii > 0).sum())})

            from src.slam.splatam import splatam as upstream  # LPIPS(alex).cuda() at import
            check("upstream_splatam_import", hasattr(upstream, "SplatamOurs"))

            from activebench.api import Observation
            from activebench.common.camera import CameraIntrinsics, CameraPose
            W, H = 160, 120
            intr = CameraIntrinsics.from_hfov(W, H, 90.0)
            rgb = (np.random.default_rng(0).random((H, W, 3)) * 255).astype(np.uint8)
            obs = Observation(rgb=rgb, pose=CameraPose(position=np.array([0.0, 1.2, 0.0])), time=0.0,
                              intrinsics=intr, depth=np.full((H, W), 1.5, np.float32))
            out_dir = tempfile.mkdtemp(prefix="activegamer-smoke-")
            agent, _ = construct(family, output_dir=out_dir)
            agent.reset(0)
            agent._initialize(obs)
            check("adapter_initialize", agent._initialized and len(agent.slam.params["means3D"]) > 0,
                  {"gaussians": int(len(agent.slam.params["means3D"])), "config_family": family})
            if os.environ.get("ACTIVEGAMER_SMOKE_STEP") == "1":
                def scene_query(request):
                    path = os.path.join(out_dir, "candidate_depth.npy")
                    np.save(path, np.full((H, W), 1.5, np.float32))
                    return {"depth_path": path}
                agent.set_scene_query(scene_query)
                action = agent.act(obs)
                report["step"] = {"action": type(action).__name__, "diagnostics": agent.decision_diagnostics()}
                check("adapter_one_act", agent._frame_index == 1)
except Exception:
    failures.append("exception")
    report["traceback"] = traceback.format_exc()

report["failures"] = failures
report["ok"] = not failures
print(json.dumps(report, indent=1, default=str))
sys.exit(0 if report["ok"] else 1)
PY
