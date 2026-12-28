"""Compact replay depth: the depth samples the web/Spark replay reads, kept after a campaign run is trimmed.

The replay point cloud (``EpisodeReplay.chunk``) unprojects every recorded stream frame at a pixel stride
(``point_stride``, 6 by default), so it reads ``depth[::stride, ::stride]`` of each full-resolution frame. A trimmed
episode keeps exactly those samples, bit-identical and in the source dtype, as one stacked array
(``replay_depth.npy``, frames in transforms order) with an index (``replay_depth.json``), and drops the
full-resolution ``stream/depth_*.npy`` files.

Only the replay reads this store. Consumers that need full-resolution depth (coverage, regional evaluation, an
offline-mirror rebuild) find the stream depth missing and fail instead of reading a different array; the depth
can be re-rendered from the frozen scene, the recorded camera poses and the recorded actor states.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

SCHEMA = "activebench_replay_depth_v1"
STORE_NAME = "replay_depth.npy"
INDEX_NAME = "replay_depth.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_store(episode_dir: Path, depth_paths: Iterable[str], stride: int) -> Dict:
    """Write ``replay_depth.npy`` + index from the full-resolution depth files (relative to ``episode_dir``).

    Returns the index. The store is written to a temporary name and renamed, then read back and compared with
    the strided source arrays, so a returned index means every sample matches the source bit for bit.
    """
    episode_dir = Path(episode_dir)
    names: List[str] = [str(p) for p in depth_paths]
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if not names:
        raise ValueError("no depth frames to store")
    samples = []
    source_shape = None
    for name in names:
        full = np.load(episode_dir / name)
        if full.ndim != 2:
            raise ValueError("depth %s is not a 2-D array (shape %s)" % (name, full.shape))
        if source_shape is None:
            source_shape = full.shape
        elif full.shape != source_shape or full.dtype != samples[0].dtype:
            raise ValueError("depth %s has shape/dtype %s/%s, expected %s/%s"
                             % (name, full.shape, full.dtype, source_shape, samples[0].dtype))
        samples.append(np.ascontiguousarray(full[::stride, ::stride]))
    stacked = np.stack(samples)
    store = episode_dir / STORE_NAME
    partial = store.with_name(store.name + ".partial")
    with partial.open("wb") as stream:
        np.save(stream, stacked)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(partial, store)
    check = np.load(store, mmap_mode="r")
    if check.shape != stacked.shape or check.dtype != stacked.dtype:
        raise ValueError("replay depth store read back with shape/dtype %s/%s" % (check.shape, check.dtype))
    for i, sample in enumerate(samples):
        if not np.array_equal(check[i], sample, equal_nan=True):
            raise ValueError("replay depth store differs from %s" % names[i])
    del check
    index = {
        "schema": SCHEMA,
        "store": STORE_NAME,
        "stride": int(stride),
        "source_shape": [int(v) for v in source_shape],
        "shape": [int(v) for v in stacked.shape],
        "dtype": str(stacked.dtype),
        "frames": names,
        "sha256": _sha256(store),
        "reader": "activebench.replay.EpisodeReplay.chunk: depth[::point_stride, ::point_stride]",
    }
    (episode_dir / INDEX_NAME).write_text(json.dumps(index, indent=1) + "\n")
    return index


class ReplayDepthStore:
    """Read-only access to a compact replay depth store of one episode."""

    def __init__(self, episode_dir: Path):
        episode_dir = Path(episode_dir)
        self.index = json.loads((episode_dir / INDEX_NAME).read_text())
        if self.index.get("schema") != SCHEMA:
            raise ValueError("unsupported replay depth schema: %r" % self.index.get("schema"))
        self.stride = int(self.index["stride"])
        self.array = np.load(episode_dir / self.index["store"], mmap_mode="r")
        if list(self.array.shape) != list(self.index["shape"]):
            raise ValueError("replay depth store shape %s does not match its index" % (self.array.shape,))
        self._rows = {name: i for i, name in enumerate(self.index["frames"])}

    @classmethod
    def open(cls, episode_dir: Path) -> Optional["ReplayDepthStore"]:
        """The episode's store, or None when it has none."""
        return cls(episode_dir) if (Path(episode_dir) / INDEX_NAME).is_file() else None

    def depth(self, name: str, stride: int) -> np.ndarray:
        """``full_depth[::stride, ::stride]`` of frame ``name``; ``stride`` must be a multiple of the store's."""
        if stride % self.stride:
            raise ValueError("replay depth was kept at stride %d; stride %d is not a multiple of it"
                             % (self.stride, stride))
        row = self._rows.get(str(name))
        if row is None:
            raise FileNotFoundError("depth %s is neither on disk nor in the replay depth store" % name)
        step = stride // self.stride
        return np.asarray(self.array[row][::step, ::step])
