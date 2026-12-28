"""Trim finished campaign roots to what replay and re-scoring need (policy ``replay_depth_stride6_v1``).

  python -m activebench.trim ROOT [ROOT ...] [--dry-run] [--stride 6]

A root is trimmed only when its report exists and none of its cells is still running. Per episode
(``cells/*/episode``):

  write   ``replay_depth.npy`` + ``.json``: ``depth[::stride, ::stride]`` of every replay frame, read back and
          compared bit for bit before anything is removed (activebench.replay_depth).
  remove  the full-resolution ``stream/depth_*.npy`` of the replay frames, ``oracle_queries/`` (declared
          simulator-service replies, e.g. ActiveGAMER's GT depth; the query receipts stay in the manifest) and the
          ``ros-sensors-*`` sensor-payload caches (copies of delivered stream payloads).
  keep    everything else: manifest, transforms, receipts and timing, ``sensors/`` (IMU), stream RGB and masks,
          ``method/`` (native maps and archives), ``reconstructions/``; the root's ``offline/`` (models, evaluation,
          and the training-frame inputs, which keep their own links to the selected full-resolution frames),
          ``report/`` and ``viewer/``.
  record  ``trim-receipt.json`` per episode and one per root: files and bytes removed, bytes actually freed
          (inodes with no remaining link) and bytes still shared with kept files.

Afterwards the web/Spark replay builds the same point cloud from the store; coverage, regional evaluation and an
offline-mirror rebuild need full-resolution depth again, which can be re-rendered from the frozen scene at the
recorded camera poses with the recorded actor states.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from activebench.replay_depth import ReplayDepthStore, write_store

POLICY = "replay_depth_stride6_v1"
SCHEMA = "activebench_trim_v1"
RECEIPT = "trim-receipt.json"
CACHE_PREFIX = "ros-sensors-"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay_transforms(episode: Path) -> str:
    """The transforms file the replay reads (``manifest.reconstruction.transforms``), without loading the whole
    manifest (hundreds of MB): decode only the ``"reconstruction"`` objects and take the one with frames."""
    data = (episode / "manifest.json").read_bytes()
    decoder = json.JSONDecoder()
    found = []
    start = 0
    while True:
        at = data.find(b'"reconstruction"', start)
        if at < 0:
            break
        start = at + 1
        colon = data.find(b":", at + len(b'"reconstruction"'))
        if colon < 0 or data[at + len(b'"reconstruction"'):colon].strip():
            continue
        text_start = colon + 1
        while data[text_start:text_start + 1] in (b" ", b"\n", b"\t", b"\r"):
            text_start += 1
        if data[text_start:text_start + 1] != b"{":
            continue
        try:
            obj, _ = decoder.raw_decode(data[text_start:text_start + 64_000_000].decode("utf-8", "replace"))
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("frames"), list):
            found.append(obj.get("transforms", "transforms.json"))
    names = set(found)
    if len(names) != 1:
        raise ValueError("manifest names %d replay transforms (%s)" % (len(names), sorted(names)))
    return names.pop()


def _plan(episode: Path, stride: int) -> Dict:
    transforms_name = replay_transforms(episode)
    frames = json.loads((episode / transforms_name).read_text())["frames"]
    depth = [f["depth_path"] for f in frames]
    if any(Path(p).is_absolute() or not p.startswith("stream/") for p in depth):
        raise ValueError("replay depth paths are not under stream/")
    listed = set(depth)
    unlisted = [p for p in (episode / "stream").glob("depth_*.npy") if "stream/" + p.name not in listed]
    groups = {"stream_depth": [episode / p for p in depth if (episode / p).is_file()]}
    oracle = episode / "oracle_queries"
    groups["oracle_queries"] = [p for p in oracle.rglob("*") if p.is_file() or p.is_symlink()] if oracle.is_dir() else []
    caches = sorted(p for p in episode.rglob(CACHE_PREFIX + "*") if p.is_dir())
    groups["sensor_caches"] = [p for c in caches for p in c.rglob("*") if p.is_file() or p.is_symlink()]
    return {"transforms": transforms_name, "depth": depth, "groups": groups, "unlisted_depth": len(unlisted),
            "dirs": ([oracle] if oracle.is_dir() else []) + caches}


def _account(groups: Dict[str, List[Path]]) -> Dict:
    """Bytes freed (every link of the inode removed) vs still shared with kept files, per group."""
    stats = {}
    inode_links = Counter()
    for files in groups.values():
        for p in files:
            st = p.lstat()
            inode_links[(st.st_dev, st.st_ino)] += 1
    seen = set()
    for name, files in groups.items():
        freed = shared = size = 0
        for p in files:
            st = p.lstat()
            key = (st.st_dev, st.st_ino)
            size += st.st_size
            if key in seen:
                continue
            seen.add(key)
            if inode_links[key] >= st.st_nlink:
                freed += st.st_size
            else:
                shared += st.st_size
        stats[name] = {"files": len(files), "bytes": size, "freed_bytes": freed, "shared_bytes": shared}
    return stats


def trim_episode(episode: Path, stride: int, dry_run: bool) -> Dict:
    receipt_path = episode / RECEIPT
    if receipt_path.is_file():
        old = json.loads(receipt_path.read_text())
        if old.get("status") == "complete":
            return {"episode": str(episode), "status": "already_trimmed"}
    plan = _plan(episode, stride)
    if not plan["depth"]:
        return {"episode": str(episode), "status": "no_replay_frames"}
    stats = _account(plan["groups"])
    result = {"episode": str(episode), "transforms": plan["transforms"], "frames": len(plan["depth"]),
              "unlisted_depth_kept": plan["unlisted_depth"], "removed": stats,
              "freed_bytes": sum(s["freed_bytes"] for s in stats.values()),
              "shared_bytes": sum(s["shared_bytes"] for s in stats.values())}
    if dry_run:
        return dict(result, status="dry_run")
    started = time.time()
    store = ReplayDepthStore.open(episode)
    if len(plan["groups"]["stream_depth"]) == len(plan["depth"]):
        index = write_store(episode, plan["depth"], stride)        # verified bit for bit before it returns
    elif store is not None and store.index["frames"] == plan["depth"] and store.stride == stride:
        index = store.index                                         # resumed after an interrupted removal
        if _sha256(episode / index["store"]) != index["sha256"]:
            raise ValueError("replay depth store of %s does not match its index" % episode)
    else:
        raise ValueError("%s: %d of %d replay depth files present and no matching store"
                         % (episode, len(plan["groups"]["stream_depth"]), len(plan["depth"])))
    receipt = {"schema": SCHEMA, "policy": POLICY, "status": "removing", "stride": stride,
               "started_unix_s": started, "transforms": plan["transforms"], "frames": len(plan["depth"]),
               "replay_depth": {k: index[k] for k in ("store", "shape", "dtype", "sha256", "source_shape")},
               "removed": stats, "freed_bytes": result["freed_bytes"], "shared_bytes": result["shared_bytes"],
               "kept": "manifest, transforms, receipts, sensors/, stream RGB and masks, method/, reconstructions/; "
                       "the root's offline/ (incl. training-frame inputs), report/, viewer/",
               "regeneration": "full-resolution depth: re-render the frozen scene at the recorded camera poses "
                               "with the recorded actor states",
               "tool": {"module": "activebench.trim", "sha256": _sha256(Path(__file__)),
                        "replay_depth_sha256": _sha256(Path(__file__).with_name("replay_depth.py"))}}
    receipt_path.write_text(json.dumps(receipt, indent=1) + "\n")
    for p in plan["groups"]["stream_depth"]:
        p.unlink(missing_ok=True)
    for d in plan["dirs"]:
        shutil.rmtree(d)
    receipt.update(status="complete", finished_unix_s=time.time())
    receipt_path.write_text(json.dumps(receipt, indent=1) + "\n")
    return dict(result, status="trimmed", seconds=round(time.time() - started, 1))


def trim_root(root: Path, stride: int, dry_run: bool) -> Dict:
    root = Path(root)
    if not (root / "campaign.json").is_file():
        raise ValueError("%s is not a campaign root" % root)
    if not (root / "report" / "results.json").is_file():
        raise ValueError("%s has no report yet; trim only finished roots" % root)
    running = []
    for status in sorted((root / "cells").glob("*/status.json")):
        if json.loads(status.read_text()).get("acquisition") == "running":
            running.append(status.parent.name)
    if running:
        raise ValueError("%s has running cells: %s" % (root, running))
    episodes = sorted(p for p in (root / "cells").glob("*/episode") if (p / "manifest.json").is_file())
    results = []
    for episode in episodes:
        try:
            results.append(trim_episode(episode, stride, dry_run))
        except Exception as exc:  # one bad episode must not stop the others; it stays untouched
            results.append({"episode": str(episode), "status": "error", "error": "%s: %s" % (type(exc).__name__, exc)})
        print(json.dumps(results[-1]), flush=True)
    summary = {"schema": SCHEMA, "policy": POLICY, "root": str(root), "dry_run": dry_run, "stride": stride,
               "episodes": len(episodes), "status": dict(Counter(r["status"] for r in results)),
               "freed_bytes": sum(r.get("freed_bytes", 0) for r in results if r["status"] in ("trimmed", "dry_run")),
               "shared_bytes": sum(r.get("shared_bytes", 0) for r in results if r["status"] in ("trimmed", "dry_run")),
               "errors": [r for r in results if r["status"] == "error"], "finished_unix_s": time.time()}
    if not dry_run:
        (root / RECEIPT).write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--stride", type=int, default=6, help="pixel stride kept (EpisodeReplay.point_stride)")
    parser.add_argument("--dry-run", action="store_true", help="report what would be removed; change nothing")
    args = parser.parse_args(argv)
    status = 0
    for root in args.roots:
        try:
            summary = trim_root(root, args.stride, args.dry_run)
        except ValueError as exc:
            print(json.dumps({"root": str(root), "status": "refused", "error": str(exc)}), flush=True)
            status = 1
            continue
        print(json.dumps({k: v for k, v in summary.items() if k != "errors"}), flush=True)
        status = status or (1 if summary["errors"] else 0)
    return status


if __name__ == "__main__":
    sys.exit(main())
