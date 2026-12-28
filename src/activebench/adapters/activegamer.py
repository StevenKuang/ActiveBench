"""I/O adapter for ActiveGAMER's published posed-RGB-D execution loop.

Algorithm defaults, supplied-pose consumers and candidate simulator queries
remain upstream behavior. This adapter does not turn the pipeline into SLAM.
"""

import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from activebench.api import AgentAction, MethodInfo, Observation
from activebench.adapters.scene_query import candidate_depth
from activebench.convention import (c2w_cv_to_pose, pose_to_c2w_cv, world_bounds_to_zup,
                                    WORLD_YUP_TO_ZUP as WORLD_TO_ZUP)
from activebench.runtime import external_repo


GL_TO_CV = np.diag([1., -1, -1, 1])


def zup_bounds(scene_bbox):
    # Python floats preserve upstream torch's default float32 inference.
    return world_bounds_to_zup(scene_bbox).T.tolist()


@dataclass
class ActiveGAMERAgent:
    scene_bbox: Any
    input_mode: str = "minimal"
    repo_root: str = field(default_factory=lambda: external_repo("ActiveGAMER"))
    output_dir: Optional[str] = None
    config_overrides: Dict[str, Any] = field(default_factory=dict)

    def info(self) -> MethodInfo:
        return MethodInfo(name="activegamer", needs_depth=True, conda_env="activegamer",
                          native_reconstruction="gaussians",
                          pose_access="gt", emits_decision_diagnostics=True,
                          required_priors=["workspace_bounds"],
                          required_services=["candidate_depth"])

    def set_scene_query(self, callback) -> None:
        self._scene_query = callback

    def export_reconstruction(self, directory):
        import torch
        from activebench.native import save_gaussians
        if not self._initialized:
            raise ValueError('native map has not been initialized in this episode')
        params = self.slam.params
        return save_gaussians(directory, centers=params['means3D'],
            scales=torch.exp(params['log_scales']), rotations=params['unnorm_rotations'],
            opacities=torch.sigmoid(params['logit_opacities']), colors=params['rgb_colors'],
            transform=WORLD_TO_ZUP.T @ self._origin,
            metadata={"method": "activegamer", "num_training_views": self._frame_index,
                      "model": "released_online_splatam_map"})

    def reset(self, seed: int, task: Optional[str] = None) -> None:
        import random
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self._seed = seed
        self._initialized = False
        self._frame_index = 0
        self._diagnostics = {}

    def _initialize(self, observation: Observation) -> None:
        import torch
        from mmengine import Config

        repo = Path(self.repo_root).expanduser().resolve()
        sys.path[:0] = [str(repo), str(repo / "third_party/splatam")]
        from src.slam.splatam import splatam as upstream
        from src.planner.active_gs_planner import ActiveGSPlanner
        from src.utils.general_utils import InfoPrinter
        from src.utils.timer import Timer

        intr = observation.intrinsics
        result_dir = self.output_dir or tempfile.mkdtemp(prefix="activebench-activegamer-")
        Path(result_dir).mkdir(parents=True, exist_ok=True)
        cfg = Config.fromfile(str(repo / "configs/Replica/office0/ActiveGAMER.py"), lazy_import=False)
        cfg.merge_from_dict(self.config_overrides)
        cfg.general.seed = self._seed
        cfg.dirs.result_dir = str(Path(result_dir).resolve())
        cfg.slam.room_cfg = str(repo / "configs/Replica/ActiveGAMER/replica_splatam_s.py")
        cfg.slam.bbox_bound = zup_bounds(self.scene_bbox)
        # The first observation supplies the initial pose instead of a dataset file.
        cfg.planner.use_traj_pose = False
        rgb0 = torch.as_tensor(observation.rgb[..., :3].copy(), device="cuda", dtype=torch.float32)
        depth0 = torch.as_tensor(observation.depth.copy(), device="cuda", dtype=torch.float32)
        k0 = torch.tensor([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1]],
                          device="cuda", dtype=torch.float32)

        class OnlineSplaTAM(upstream.SplatamOurs):
            def load_splatam_dataset_config(inner):
                # Upstream only needs frame 0 to initialize. No dataset or
                # offline evaluation poses enter this online implementation.
                inner.config["data"].update(desired_image_height=intr.height,
                                             desired_image_width=intr.width,
                                             tracking_image_height=intr.height,
                                             tracking_image_width=intr.width,
                                             densification_image_height=max(1, intr.height // 2),
                                             densification_image_width=max(1, intr.width // 2))
                inner.dataset_sample = [(rgb0, depth0[..., None], k0, torch.eye(4, device="cuda"))]
                inner.seperate_tracking_res = False
                inner.seperate_densification_res = True
                h, w = max(1, intr.height // 2), max(1, intr.width // 2)
                rgb = torch.nn.functional.interpolate(rgb0.permute(2, 0, 1)[None], (h, w), mode="bilinear")[0].permute(1, 2, 0)
                depth = torch.nn.functional.interpolate(depth0[None, None], (h, w), mode="nearest")[0, 0, ..., None]
                k = k0.clone()
                k[0] *= w / intr.width
                k[1] *= h / intr.height
                inner.densify_dataset_sample = [(rgb, depth, k, torch.eye(4, device="cuda"))]

        class SimulatorInputs:
            def simulate(inner, c2w_gl, no_print=False):
                matrix = WORLD_TO_ZUP.T @ np.asarray(c2w_gl) @ GL_TO_CV
                depth = candidate_depth(getattr(self, "_scene_query", None), matrix)
                return {"depth": torch.as_tensor(depth, device="cuda", dtype=torch.float32)}

        printer = InfoPrinter("ActiveGAMER", cfg.general.num_iter, "ActiveBench")
        self.slam = OnlineSplaTAM(cfg, printer, None)
        self.planner = ActiveGSPlanner(cfg, printer)
        self.planner.update_sim(SimulatorInputs())
        self.planner.timer = Timer()
        self._origin = WORLD_TO_ZUP @ pose_to_c2w_cv(observation.pose)
        sim2slam = torch.tensor(np.linalg.inv(self._origin), device="cuda", dtype=torch.float32)
        self.slam.init_exploration_map(sim2slam)
        self.planner.init_data(sim2slam)
        self.planner.init_local_planner()
        (Path(result_dir) / "effective_config.json").write_text(json.dumps({
            "adapter_protocol": "published_loop_v1", "input_mode": self.input_mode,
            "main": cfg.to_dict(), "slam": self.slam.config,
            "candidate_depth_source": "simulator_gt", "observation_schedule": "decision_frames",
            "config_overrides": self.config_overrides,
        }, indent=2, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value)) + "\n")
        self._cfg = cfg
        self._map_iters = self.slam.config["mapping"]["num_iters"]
        self._initialized = True

    def act(self, observation: Observation) -> AgentAction:
        if any(item is None for item in (observation.rgb, observation.depth, observation.pose, observation.intrinsics)):
            raise ValueError("ActiveGAMER's published pipeline requires external pose, RGB-D and intrinsics")
        import torch

        if not self._initialized:
            self._initialize(observation)
        i = self._frame_index
        if i >= self._cfg.general.num_iter:
            self._diagnostics["status"] = "upstream_iteration_limit"
            return AgentAction.done()
        self.slam.update_step(i)
        self.planner.update_step(i)
        current = torch.tensor(np.linalg.solve(self._origin, WORLD_TO_ZUP @ pose_to_c2w_cv(observation.pose)),
                               device="cuda", dtype=torch.float32)
        color = torch.as_tensor(observation.rgb[..., :3].copy(), device="cuda", dtype=torch.float32) / 255
        depth = torch.as_tensor(observation.depth.copy(), device="cuda", dtype=torch.float32)
        force_map = self.planner.state == "planning" or self.planner.planning_state == "post_refinement"
        dont_add_kf = self.planner.state == "planning"
        only_global = self._cfg.slam.use_global_keyframe and self.planner.planning_state == "post_refinement"
        self.slam.seperate_densification_res = self.planner.planning_state != "post_refinement"
        self.slam.online_recon_step(i, color, depth, current, force_map, dont_add_kf, only_global)
        if i == 0:
            self.planner.add_refine_pool_cand(self.slam.keyframe_list)
        with torch.no_grad():
            target = self.planner.main(current, self.slam)
        if self.planner.planning_state in ("refinement", "post_refinement"):
            self.slam.config["mapping"]["num_iters"] = self._cfg.slam.refine_map_iter if force_map else self._map_iters
        self._frame_index += 1
        self._diagnostics = {
            "adapter_protocol": "published_loop_v1", "status": "running",
            "pose_source": "external_gt", "frames_ingested": self._frame_index,
            "tracking_use_gt_poses": self.slam.config["tracking"]["use_gt_poses"],
            "tracking_iterations_configured": self.slam.config["tracking"]["num_iters"],
            "keyframes": len(self.slam.keyframe_list),
            "planning_state": self.planner.planning_state, "motion_state": self.planner.state,
            "candidate_depth_source": "simulator_gt",
        }
        if self.planner.planning_state == "done":
            return AgentAction.done()
        target_cv = WORLD_TO_ZUP.T @ self._origin @ target.detach().cpu().numpy()
        return AgentAction.move_to(c2w_cv_to_pose(target_cv))

    def decision_diagnostics(self) -> Dict[str, Any]:
        return dict(self._diagnostics)
