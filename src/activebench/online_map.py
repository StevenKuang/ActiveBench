"""Small, non-privileged contract for an online reconstruction-map worker.

The policy process and i3dgs deliberately live in different environments.  The
policy may submit an RGB capture path and read this bounded summary, but it
must never receive the worker's estimated pose, an evaluator render, GT depth,
or an alignment to the benchmark frame.  This keeps the eventual RL state
usable on a vehicle and prevents a convenience diagnostic from becoming a
privileged observation by accident.

``I3DGSOnlineMapProxy`` is intentionally *not* wired into ``rl_env`` yet.  It
is the validated process boundary for the next experiment; PPO integration
comes only after its latency and summary--terminal-PSNR correlation are
measured.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, IO, Optional, Sequence


_PHASES = frozenset(("empty", "bootstrap", "tracking"))
_EVENTS = frozenset((
    "empty",
    "bootstrap_pending",
    "bootstrap_complete",
    "accepted_keyframe",
    "redundant_frame",
    "shelved_frame",
    "feature_failure",
))
_REJECTION_REASONS = frozenset((
    "no_parallax",
    "no_matches",
    "low_nTri",
    "bootstrap_shelf",
    "tracking_failure",
))


@dataclass(frozen=True)
class OnlineMapSummary:
    """A fixed, RGB-only summary of the current incremental map.

    This intentionally contains no proxy called ``uncertainty``.  i3dgs's
    source computes an image-edge confidence while initializing Gaussians, but
    discards it rather than persisting a map-confidence product.  Reporting a
    synthetic scalar as model uncertainty would be misleading.
    """

    schema_version: str = "online_map_v1"
    phase: str = "empty"
    frames_seen: int = 0
    keyframes: int = 0
    gaussians: int = 0
    shelved_frames: int = 0
    redundant_frames: int = 0
    no_parallax_frames: int = 0
    accepted: bool = False
    event: str = "empty"
    rejection_reason: Optional[str] = None
    new_keyframes: int = 0
    new_gaussians: int = 0
    ingest_ms: Optional[float] = None

    def __post_init__(self) -> None:
        if self.schema_version != "online_map_v1":
            raise ValueError("unsupported online-map schema %r" % self.schema_version)
        if self.phase not in _PHASES:
            raise ValueError("unknown map phase %r" % self.phase)
        if self.event not in _EVENTS:
            raise ValueError("unknown map event %r" % self.event)
        if self.rejection_reason is not None and self.rejection_reason not in _REJECTION_REASONS:
            raise ValueError("unknown rejection reason %r" % self.rejection_reason)
        for key in (
            "frames_seen", "keyframes", "gaussians", "shelved_frames", "redundant_frames",
            "no_parallax_frames", "new_keyframes",
        ):
            if getattr(self, key) < 0:
                raise ValueError("%s must be non-negative" % key)
        if self.accepted != (self.new_keyframes > 0):
            raise ValueError("accepted must agree with new_keyframes")
        if self.ingest_ms is not None and self.ingest_ms < 0:
            raise ValueError("ingest_ms must be non-negative")

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-safe data for the subprocess boundary."""

        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "OnlineMapSummary":
        """Reject missing or unexpected fields rather than silently drifting."""

        expected = set(cls.__dataclass_fields__)
        actual = set(payload)
        missing = expected - actual
        extra = actual - expected
        if missing or extra:
            raise ValueError(
                "invalid online-map summary fields: missing=%s extra=%s"
                % (sorted(missing), sorted(extra))
            )
        return cls(**payload)


@dataclass(frozen=True)
class I3DGSOnlineMapOptions:
    """Configuration that is safe to send to the isolated i3dgs worker."""

    repo_root: str = str(Path.home() / "Projects" / "i3dgs")
    seed: int = 0
    extra_args: Sequence[str] = ()

    def to_dict(self) -> Dict[str, Any]:
        repo = Path(self.repo_root).expanduser().resolve()
        if not repo.is_dir():
            raise FileNotFoundError("i3dgs repo not found at %s" % repo)
        return {
            "repo_root": str(repo),
            "seed": int(self.seed),
            "extra_args": [str(arg) for arg in self.extra_args],
        }


class I3DGSOnlineMapProxy:
    """Long-lived NDJSON client for ``activebench.i3dgs_online_worker``.

    The worker's Python executable must be the dedicated ``i3dgs`` environment.
    RGB pixels stay on disk; only their resolved path moves across the process
    boundary.  No method here accepts a pose, depth frame, or evaluator camera.
    """

    def __init__(
        self,
        python_exe: str,
        options: Optional[I3DGSOnlineMapOptions] = None,
        repo_src: Optional[str] = None,
        stderr_log: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
        worker_module: str = "activebench.i3dgs_online_worker",
    ) -> None:
        self.options = options or I3DGSOnlineMapOptions()
        worker_options = self.options.to_dict()
        repo_src = repo_src or str(Path(__file__).resolve().parent.parent)
        worker_env = dict(os.environ)
        worker_env["PYTHONPATH"] = repo_src + os.pathsep + worker_env.get("PYTHONPATH", "")
        worker_env["PYTHONFAULTHANDLER"] = "1"
        worker_env.update(env or {})

        self._stderr_log = Path(stderr_log) if stderr_log else None
        self._stderr_file: Optional[IO[bytes]] = None
        if self._stderr_log is not None:
            self._stderr_log.parent.mkdir(parents=True, exist_ok=True)
            self._stderr_file = open(self._stderr_log, "wb")
        self._proc = subprocess.Popen(
            [python_exe, "-m", worker_module, json.dumps(worker_options)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_file if self._stderr_file is not None else None,
            env=worker_env,
            text=True,
        )

    def _call(self, request: Dict[str, Any]) -> Any:
        if self._proc.poll() is not None:
            raise RuntimeError(self._death_notice("online-map worker already exited"))
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(request) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError(self._death_notice("online-map worker closed its pipe"))
        response = json.loads(line)
        if not response.get("ok"):
            raise RuntimeError("online-map worker error: %s" % response.get("error"))
        return response.get("result")

    def _death_notice(self, reason: str) -> str:
        detail = ""
        if self._stderr_log is not None and self._stderr_log.exists():
            tail = self._stderr_log.read_text(errors="replace").splitlines()[-15:]
            detail = "\nworker stderr tail:\n" + "\n".join(tail)
        return "%s (exit code %s)%s" % (reason, self._proc.poll(), detail)

    def reset(self) -> OnlineMapSummary:
        return OnlineMapSummary.from_dict(self._call({"op": "reset"}))

    def ingest(self, rgb_path: Path) -> OnlineMapSummary:
        path = Path(rgb_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError("online-map RGB frame not found: %s" % path)
        return OnlineMapSummary.from_dict(
            self._call({"op": "ingest", "rgb_path": str(path)})
        )

    def summary(self) -> OnlineMapSummary:
        return OnlineMapSummary.from_dict(self._call({"op": "summary"}))

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._call({"op": "close"})
            except RuntimeError:
                pass
            self._proc.wait(timeout=30)
        if self._stderr_file is not None:
            self._stderr_file.close()

    def __enter__(self) -> "I3DGSOnlineMapProxy":
        return self

    def __exit__(self, exc_type, exc_value, traceback_value) -> None:
        del exc_type, exc_value, traceback_value
        self.close()

    def __del__(self) -> None:
        try:
            if self._proc.poll() is None:
                self._proc.kill()
        except Exception:
            pass
