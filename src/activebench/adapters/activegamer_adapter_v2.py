"""ActiveGAMER adapter v2: the published loop with the released configuration of the scene's dataset.

The pinned v1 adapter (``adapters/activegamer.py``, kept for historical reproduction) always loads the Replica
office0 configuration. On MP3D scenes that is not what the authors ran. Their release ships MP3D configurations,
which differ in:
- ``num_iter`` 5000 (Replica: 2000);
- ``surface_dist_thre`` 0.3 (Replica: 0.5);
- ``find_free_indices_bs`` 1000 (batching only);
- dataset labels and evaluation paths.

v2 loads the released configuration of the declared family. Every other part of the adapter is v1's:
- algorithm defaults and the open-loop path following;
- external poses and candidate GT-depth queries;
- the overrides and the embodiment receiver.

The five released MP3D scene configurations differ only in:
- ``bbox_bound``, which the adapter replaces with the scene box;
- ``start_c2w``, which the adapter never reads (the first observation is the start);
- the stage-2 z-levels.

The z-levels are ``[20, 50]`` in GdvgFV5R1Z5, HxpKQynjfin and YmJkqBEsHnH (3.2-6.6 m high) and ``[20, 60, 100]``
in gZ6f7yhEvPG and pLe4wQe7qrG (5.4 and 10.7 m). GdvgFV5R1Z5 is the representative used here. Its ``[20, 50]``
equals Replica office0's, and every campaign MP3D scene so far is lower than any released one (17DRP5sb8fy: 2.8 m).
"""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, Mapping

import numpy as np

from activebench.api import MethodInfo, Observation
from activebench.adapters.activegamer import ActiveGAMERAgent, GL_TO_CV, zup_bounds
from activebench.adapters.scene_query import candidate_depth
from activebench.convention import pose_to_c2w_cv, WORLD_YUP_TO_ZUP as WORLD_TO_ZUP

PROTOCOL = "published_loop_v2"
RESOLVE_PER_SCENE = "released_dataset"
CONFIG_FAMILIES = {
    "replica_office0": ("configs/Replica/office0/ActiveGAMER.py", "configs/Replica/ActiveGAMER/replica_splatam_s.py"),
    "mp3d": ("configs/MP3D/GdvgFV5R1Z5/ActiveGAMER.py", "configs/MP3D/ActiveGAMER/mp3d_splatam_s.py"),
}


def released_config_family(habitat: Mapping[str, Any]) -> str:
    """``mp3d`` for scenes of the Matterport3D dataset, else ``replica_office0``.

    The rule reads the Habitat scene declaration only. An MP3D dataset config file or a path component starting with
    ``mp3d`` marks MP3D. Scenes of datasets without a released ActiveGAMER configuration keep v1's Replica office0
    choice.
    """
    names = [Path(str(habitat.get("scene_dataset_config_file") or "")).name]
    names += list(Path(str(habitat.get("scene_path") or "")).parts)
    return "mp3d" if any(name.lower().startswith("mp3d") for name in names if name) else "replica_office0"


def resolve_cell_options(agent: str, options: Mapping[str, Any], habitat: Mapping[str, Any]) -> Dict[str, Any]:
    """Freeze ``config_family: released_dataset`` to the scene's released family for one campaign cell."""
    resolved = dict(options)
    if agent == "activegamer-adapter-v2" and resolved.get("config_family") == RESOLVE_PER_SCENE:
        resolved["config_family"] = released_config_family(habitat)
    return resolved


@dataclass
class ActiveGAMERAdapterV2(ActiveGAMERAgent):
    config_family: str = "replica_office0"

    def __post_init__(self) -> None:
        if self.config_family not in CONFIG_FAMILIES:
            raise ValueError("config_family must be one of %s (resolve %r per scene before construction)"
                             % (sorted(CONFIG_FAMILIES), RESOLVE_PER_SCENE))

    def info(self) -> MethodInfo:
        return replace(super().info(), protocol=PROTOCOL)

    def decision_diagnostics(self) -> Dict[str, Any]:
        diagnostics = super().decision_diagnostics()
        if diagnostics:
            diagnostics.update(adapter_protocol=PROTOCOL, config_family=self.config_family,
                               released_offline_evaluations_skipped=list(getattr(self, "_skipped_evaluations", [])))
        return diagnostics

    def _initialize(self, observation: Observation) -> None:
        # v1's _initialize with the released configuration of self.config_family (two path lines and the
        # recorded configuration differ; tests/activebench/test_activegamer_adapter_v2.py checks the rest).
        import torch
        from mmengine import Config

        repo = Path(self.repo_root).expanduser().resolve()
        sys.path[:0] = [str(repo), str(repo / "third_party/splatam")]
        from src.slam.splatam import splatam as upstream
        from src.planner.active_gs_planner import ActiveGSPlanner
        from src.utils.general_utils import InfoPrinter
        from src.utils.timer import Timer

        main_config, room_config = CONFIG_FAMILIES[self.config_family]
        intr = observation.intrinsics
        result_dir = self.output_dir or tempfile.mkdtemp(prefix="activebench-activegamer-")
        Path(result_dir).mkdir(parents=True, exist_ok=True)
        cfg = Config.fromfile(str(repo / main_config), lazy_import=False)
        cfg.merge_from_dict(self.config_overrides)
        cfg.general.seed = self._seed
        cfg.dirs.result_dir = str(Path(result_dir).resolve())
        cfg.slam.room_cfg = str(repo / room_config)
        cfg.slam.bbox_bound = zup_bounds(self.scene_bbox)
        # The first observation supplies the initial pose instead of a dataset file.
        cfg.planner.use_traj_pose = False
        rgb0 = torch.as_tensor(observation.rgb[..., :3].copy(), device="cuda", dtype=torch.float32)
        depth0 = torch.as_tensor(observation.depth.copy(), device="cuda", dtype=torch.float32)
        k0 = torch.tensor([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1]],
                          device="cuda", dtype=torch.float32)

        skipped_evaluations = self._skipped_evaluations = []

        class OnlineSplaTAM(upstream.SplatamOurs):
            def print_and_save_result(inner, eval_dir_suffix="", is_prune_gaussians=False, ignore_first_frame=False):
                # The released stage-end evaluation renders the authors' NVS evaluation dataset, which an online run
                # does not have (load_splatam_dataset_config below supplies frame 0 only), so v1 would raise
                # AttributeError here. It works on copies and never feeds planning; ActiveBench evaluates the export
                # separately. Record the call and skip it.
                skipped_evaluations.append(dict(suffix=eval_dir_suffix, prune=bool(is_prune_gaussians)))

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
            "adapter_protocol": PROTOCOL, "input_mode": self.input_mode,
            "config_family": self.config_family, "config_files": [main_config, room_config],
            "main": cfg.to_dict(), "slam": self.slam.config,
            "candidate_depth_source": "simulator_gt", "observation_schedule": "decision_frames",
            "config_overrides": self.config_overrides,
        }, indent=2, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value)) + "\n")
        self._cfg = cfg
        self._map_iters = self.slam.config["mapping"]["num_iters"]
        self._initialized = True
