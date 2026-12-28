"""Persistent RGB-only i3dgs map worker.

This is intentionally a narrow adapter around i3dgs's *existing* incremental
state machine.  ``run_reconstruction`` resets that state and consumes a fixed
dataset, so invoking it once per action would not be online at all.  The
session below initializes the upstream modules once, then feeds one RGB frame
at a time through the same bootstrap/incremental methods that its training
entrypoint uses.

It must run in the standalone i3dgs conda environment.  Keep this module free
of Habitat imports and do not add GT pose/depth transport: a worker summary is
policy-visible and therefore must stay deployable.
"""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from activebench.online_map import OnlineMapSummary


class _LiveDataset:
    """The tiny part of i3dgs's static dataset contract used while tracking."""

    def __init__(self, height: int, width: int) -> None:
        self.height = int(height)
        self.width = int(width)

    def __len__(self) -> int:
        # i3dgs uses ``frameID == len(dataset)-1`` to flush a completed offline
        # sequence.  A live session has no known last frame, so never claim one.
        return 2**31 - 1

    def get_image_size(self):
        return self.height, self.width


class _NullProgress:
    """Satisfy i3dgs's progress hook without writing protocol bytes to stdout."""

    def set_postfix_str(self, value, refresh=True):
        del value, refresh


def _read_rgb(path: Path, downsampling: float):
    """Load one RGB capture with the same resize/RGB convention as ImageDataset."""

    import cv2
    import torch

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError("could not load RGB frame %s" % path)
    if downsampling > 0.0 and downsampling != 1.0:
        image = cv2.resize(
            image, (0, 0), fx=1.0 / downsampling, fy=1.0 / downsampling,
            interpolation=cv2.INTER_AREA,
        )
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    return tensor.cuda()[None]


class I3DGSOnlineSession:
    """Stateful wrapper around the upstream pose-free incremental loop."""

    def __init__(self, options: Dict[str, Any]) -> None:
        self.repo_root = Path(options["repo_root"]).resolve()
        if not self.repo_root.is_dir():
            raise FileNotFoundError("i3dgs repo not found at %s" % self.repo_root)
        self.seed = int(options.get("seed", 0))
        self.extra_args = tuple(str(arg) for arg in options.get("extra_args", ()))
        self._tempdir = tempfile.TemporaryDirectory(prefix="i3dgs_online_")
        self._task = None
        self._frames_seen = 0
        self._redundant_frames = 0
        self._last_summary = OnlineMapSummary()
        self._pbar = _NullProgress()

    def _initialize(self, first_path: Path) -> None:
        """Build upstream modules once dimensions are known from the first RGB."""

        from activebench.eval.i3dgs_backend import (
            _build_i3dgs_args,
            _disable_xformers_flash_attention,
            _ensure_cupy_cuda_runtime,
        )

        if str(self.repo_root) not in sys.path:
            sys.path.insert(0, str(self.repo_root))
        # These must happen before cupy/DINOv2 are imported by i3dgs.
        _ensure_cupy_cuda_runtime()
        _disable_xformers_flash_attention()
        import torch
        import cv2

        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)
        np.random.seed(self.seed)
        random.seed(self.seed)

        original = cv2.imread(str(first_path), cv2.IMREAD_COLOR)
        if original is None:
            raise FileNotFoundError("could not load first RGB frame %s" % first_path)
        height, width = original.shape[:2]
        workdir = Path(self._tempdir.name)
        # Online updates should be bounded.  The upstream default is 30; users
        # may override this explicit default in ``extra_args`` for ablations.
        default_args = ("--num_iterations", "30", "--num_global_ba_rounds", "0")
        args = _build_i3dgs_args(
            str(self.repo_root), workdir, workdir / "model", default_args + self.extra_args
        )

        # ``ReconstructionTask.__init__`` assumes a fixed on-disk image list.
        # Its downstream incremental helpers require only attributes below, so
        # construct the task without ImageDataset and provide a live sentinel.
        from train import ReconstructionTask

        task = ReconstructionTask.__new__(ReconstructionTask)
        task.args = args
        task.model_path = args.model_path
        task.height = height
        task.width = width
        task.dataset = _LiveDataset(height, width)
        task.viewer = None
        task.viewer_thd = None
        task.scene_model = None

        # i3dgs JIT-compiles CUDA and opens weights through repo-relative
        # paths during later incremental calls too.  This dedicated worker owns
        # its process, so leaving its cwd at the upstream root is intentional.
        os.chdir(str(self.repo_root))
        task.initialize_modules()
        task._init_reconstruction_state()
        self._task = task

    @staticmethod
    def _shelf_reason(task, previous_shelf_count: int) -> Optional[str]:
        if len(task._recon_shelf_dicts) <= previous_shelf_count:
            return None
        reason = task._recon_shelf_dicts[-1].get("reason", "tracking_failure")
        allowed = {
            "no_parallax", "no_matches", "low_nTri", "bootstrap_shelf",
        }
        return reason if reason in allowed else "tracking_failure"

    def _summary(
        self,
        event: str,
        rejection_reason: Optional[str],
        old_keyframes: int,
        old_gaussians: int,
        ingest_ms: Optional[float],
    ) -> OnlineMapSummary:
        task = self._task
        assert task is not None
        keyframes = len(task.scene_model.keyframes)
        gaussians = int(task.scene_model.n_active_gaussians)
        new_keyframes = keyframes - old_keyframes
        new_gaussians = gaussians - old_gaussians
        accepted = new_keyframes > 0
        phase = "bootstrap" if task._recon_bootstrap_keyframe_dicts is not None else "tracking"
        if accepted and event == "bootstrap_pending":
            event = "bootstrap_complete"
        return OnlineMapSummary(
            phase=phase,
            frames_seen=self._frames_seen,
            keyframes=keyframes,
            gaussians=gaussians,
            shelved_frames=len(task._recon_shelf_dicts),
            redundant_frames=self._redundant_frames,
            no_parallax_frames=int(task._recon_kf_stats["no_parallax"]),
            accepted=accepted,
            event=event,
            rejection_reason=rejection_reason,
            new_keyframes=new_keyframes,
            new_gaussians=new_gaussians,
            ingest_ms=ingest_ms,
        )

    def ingest(self, rgb_path: Path) -> OnlineMapSummary:
        rgb_path = Path(rgb_path).resolve()
        if not rgb_path.is_file():
            raise FileNotFoundError("online-map RGB frame not found: %s" % rgb_path)
        if self._task is None:
            self._initialize(rgb_path)
        task = self._task
        assert task is not None
        started = time.perf_counter()
        image = _read_rgb(rgb_path, task.args.downsampling)
        height, width = image.shape[-2:]
        if (height, width) != (task.height, task.width):
            raise ValueError(
                "online-map frame size changed from %dx%d to %dx%d"
                % (task.width, task.height, width, height)
            )
        old_keyframes = len(task.scene_model.keyframes)
        old_gaussians = int(task.scene_model.n_active_gaussians)
        old_shelf = len(task._recon_shelf_dicts)
        old_no_parallax = int(task._recon_kf_stats["no_parallax"])
        info = {
            "is_test": False,
            "next_is_test": False,
            "name": "%06d.png" % self._frames_seen,
        }
        frame_id = self._frames_seen
        self._frames_seen += 1

        # This is the body of train.py's online loop, without its static-dataset
        # finalization branch.  No GT pose, depth, mask, or benchmark metadata
        # enters this path.
        desc_kpts = task.detector(image)
        task._recon_last_kf_match = None
        event = "feature_failure"
        rejection_reason = "tracking_failure"
        if desc_kpts.full_feats is not None:
            if (
                task._recon_bootstrap_keyframe_dicts is None
                and len(task.scene_model.keyframes) > 0
                and task._is_stationary_redundant(desc_kpts, info)
            ):
                event = "redundant_frame"
                rejection_reason = "no_parallax"
                self._redundant_frames += 1
            else:
                vpr_feature = task.vpr_model(image)
                if task._recon_bootstrap_keyframe_dicts is not None:
                    task._process_bootstrap_frame(
                        image, info, desc_kpts, vpr_feature, frame_id, self._pbar
                    )
                    event = "bootstrap_pending"
                    rejection_reason = None
                else:
                    task._process_incremental_frame(
                        image, info, desc_kpts, vpr_feature, frame_id, self._pbar
                    )
                    if int(task._recon_kf_stats["no_parallax"]) > old_no_parallax:
                        event = "redundant_frame"
                        rejection_reason = "no_parallax"
                        self._redundant_frames += 1
                    else:
                        rejection_reason = self._shelf_reason(task, old_shelf)
                        if rejection_reason:
                            event = "shelved_frame"
                        elif len(task.scene_model.keyframes) > old_keyframes:
                            event = "accepted_keyframe"
                        else:
                            # The normal low-displacement gate should be
                            # visible as redundant, never as a new map view.
                            event = "redundant_frame"
                            rejection_reason = "no_parallax"
                            self._redundant_frames += 1
        summary = self._summary(
            event=event,
            rejection_reason=rejection_reason,
            old_keyframes=old_keyframes,
            old_gaussians=old_gaussians,
            ingest_ms=1000.0 * (time.perf_counter() - started),
        )
        self._last_summary = summary
        return summary

    def reset(self) -> OnlineMapSummary:
        # A fresh state intentionally rebuilds the upstream modules lazily on
        # the first RGB capture; this permits a changed camera resolution while
        # avoiding a hidden map carry-over between RL episodes.
        if self._task is not None:
            self._task.stop_viewer()
        self._task = None
        self._frames_seen = 0
        self._redundant_frames = 0
        self._last_summary = OnlineMapSummary()
        return self._last_summary

    def summary(self) -> OnlineMapSummary:
        return self._last_summary

    def close(self) -> None:
        self.reset()
        self._tempdir.cleanup()


def _worker_main() -> int:
    # Preserve one stdout handle for NDJSON, redirect all i3dgs logs/progress to
    # stderr.  This matches ActiveBench's existing multi-env agent RPC boundary.
    proto_out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    options = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    session = I3DGSOnlineSession(options)

    def respond(payload: Dict[str, Any]) -> None:
        proto_out.write(json.dumps(payload) + "\n")
        proto_out.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            op = request["op"]
            if op == "reset":
                respond({"ok": True, "result": session.reset().to_dict()})
            elif op == "ingest":
                result = session.ingest(Path(request["rgb_path"]))
                respond({"ok": True, "result": result.to_dict()})
            elif op == "summary":
                respond({"ok": True, "result": session.summary().to_dict()})
            elif op == "close":
                session.close()
                respond({"ok": True})
                return 0
            else:
                respond({"ok": False, "error": "unknown op %r" % op})
        except Exception as exc:
            traceback.print_exc()
            respond({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})
    session.close()
    return 0


if __name__ == "__main__":
    sys.exit(_worker_main())
