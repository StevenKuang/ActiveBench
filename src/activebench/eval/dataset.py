"""Dataset-stream selection shared by coverage and standardized retraining."""

from pathlib import Path
import json

import numpy as np

from activebench.common.mask_bundle import load_frame_masks


class LazyFrames:
    """Decode only when accessed; path-consuming backends need no image cache."""

    def __init__(self, items, loader):
        self._items, self._loader = list(items), loader

    def __len__(self):
        return len(self._items)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self._loader(x) for x in self._items[index]]
        return self._loader(self._items[index])


def load_training_dataset(episode_dir, payload, camera, gt_points, backend, config):
    """Enforce the backend input contract before any pixel/depth loading.

    In RGB+IMU mode the model receives no GT depth, masks, poses or bounds.
    Simulator state is used only by the virtual sensor and, after fitting,
    by the evaluator's coordinate alignment and reference metrics.
    """
    from PIL import Image
    from activebench.eval.reconstruction import ReconstructionDataset

    root = Path(episode_dir)
    rgb_imu = getattr(backend, "requires_imu", False)
    if rgb_imu and config.use_masks:
        raise ValueError("RGB+IMU reconstruction cannot use evaluator GT masks")
    frames = payload["frames"]
    image_paths = [root / frame["file_path"] for frame in frames]

    def load_rgb(path):
        return np.asarray(Image.open(path))[..., :3].astype(np.float32) / 255.0

    def load_depth(path):
        depth = np.load(path).astype(np.float32)
        depth[depth > config.max_depth] = 0.0
        return depth

    def load_mask(frame):
        masks = load_frame_masks(root, frame, (camera.height, camera.width))
        if "distractor" in masks:
            return (~masks["distractor"]).astype(np.float32)
        return np.ones((camera.height, camera.width), dtype=np.float32)

    def sequence(items, loader):
        return (LazyFrames(items, loader) if getattr(backend, "consumes_frame_paths", False)
                else [loader(item) for item in items])

    poses = depths = depth_paths = masks = aabb = imu_path = imu_meta = times = None
    if rgb_imu:
        imu_meta = json.loads((root / "manifest.json").read_text()).get("imu")
        if not imu_meta:
            raise ValueError("RGB+IMU reconstruction requires an episode recorded with imu: {}")
        imu_path = root / imu_meta["path"]
        if not imu_path.is_file():
            raise FileNotFoundError(imu_path)
        times = [frame["time"] for frame in frames]
    else:
        poses = [np.asarray(frame["transform_matrix"], dtype=np.float64)
                 @ np.diag([1., -1., -1., 1.]) for frame in frames]
        depth_paths = [root / frame["depth_path"] for frame in frames]
        depths = sequence(depth_paths, load_depth)
        masks = sequence(frames, load_mask) if config.use_masks else None
        lo, hi = gt_points.min(axis=0), gt_points.max(axis=0)
        pad = config.aabb_margin * (hi - lo)
        aabb = np.stack([lo - pad, hi + pad]).T
    return ReconstructionDataset(
        images=sequence(image_paths, load_rgb), poses_c2w_cv=poses, depths=depths,
        alpha_masks=masks, width=camera.width, height=camera.height,
        fovx=camera.fovx, fovy=camera.fovy, aabb=aabb,
        image_paths=image_paths, depth_paths=depth_paths, timestamps=times,
        imu_path=imu_path, imu_metadata=imu_meta, camera=camera if rgb_imu else None,
    )


def training_transforms_path(episode_dir: Path) -> Path:
    """Prefer the uniform trajectory stream, oldest-name fallbacks last.

    ``transforms_stream.json`` is the current name (the recorded 1 Hz video
    stream); ``transforms_reconstruction.json`` covers v2/v3-era episodes and
    ``transforms.json`` the v1 decision-frames protocol.
    """

    episode_dir = Path(episode_dir)
    for name in ("transforms_stream.json", "transforms_reconstruction.json"):
        candidate = episode_dir / name
        if candidate.exists():
            return candidate
    return episode_dir / "transforms.json"
