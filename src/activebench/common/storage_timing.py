"""Bounded, process-local diagnostic timing; never stores image payloads."""

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time


STORAGE_TIMING_SCHEMA = "activebench.storage_timing.v1"


def _metadata(values):
    if len(values) > 64:
        raise ValueError("timing metadata exceeds 64 fields")
    result = {}
    for key, value in values.items():
        if not isinstance(key, str):
            raise TypeError("timing metadata keys must be strings")
        if value is not None and type(value) not in (str, int, float, bool):
            raise TypeError("timing metadata must contain scalar values only")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("timing metadata must be finite")
        if isinstance(value, str) and len(value) > 4096:
            raise ValueError("timing metadata string exceeds 4096 characters")
        result[key] = value
    return result


class BoundedStorageTiming:
    """Retain at most ``max_events`` complete events across worker threads."""

    def __init__(self, max_events):
        if type(max_events) is not int or not 1 <= max_events <= 200000:
            raise ValueError("max_events must be an integer in [1, 200000]")
        self.max_events = max_events
        self._events = []
        self._dropped = 0
        self._lock = threading.Lock()

    def bind(self, **identity):
        return _BoundTrace(self, _metadata(identity))

    def _record(self, event):
        with self._lock:
            if len(self._events) < self.max_events:
                self._events.append(event)
            else:
                self._dropped += 1

    def snapshot(self):
        with self._lock:
            return {"schema": STORAGE_TIMING_SCHEMA,
                    "events": [dict(event) for event in self._events],
                    "dropped_events": self._dropped,
                    "complete": self._dropped == 0, "max_events": self.max_events}

    def export(self, path, **header):
        """Exclusively write a durable sidecar after callers drain their pool."""
        started = time.monotonic()
        data = self.snapshot()
        data["header"] = _metadata(header)
        data["export_started_monotonic"] = started
        payload = (json.dumps(data, sort_keys=True, allow_nan=False) + "\n").encode()
        path = Path(path)
        with path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        directory = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        finished = time.monotonic()
        return {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest(),
                "event_count": len(data["events"]), "complete": data["complete"],
                "dropped_events": data["dropped_events"],
                "export_started_monotonic": started,
                "export_finished_monotonic": finished,
                "export_duration_s": finished - started}


class _BoundTrace:
    def __init__(self, collector, identity):
        self._collector = collector
        self._identity = identity

    def bind(self, **identity):
        return _BoundTrace(self._collector, {**self._identity, **_metadata(identity)})

    @contextmanager
    def span(self, stage, **metadata):
        stage = _metadata({"stage": stage})["stage"]
        event = {**self._identity, **_metadata(metadata), "stage": stage,
                 "attempt": metadata.get("attempt", 0)}
        event["begin_monotonic"] = time.monotonic()
        try:
            yield
        except BaseException as exc:
            event["status"] = "error"
            event["exception_type"] = type(exc).__name__
            event["exception"] = str(exc)[:4096]
            raise
        else:
            event["status"] = "ok"
        finally:
            event["end_monotonic"] = time.monotonic()
            self._collector._record(event)

    def skip(self, stage, reason, **metadata):
        stage = _metadata({"stage": stage})["stage"]
        now = time.monotonic()
        self._collector._record({**self._identity, **_metadata(metadata),
            "stage": stage, "attempt": metadata.get("attempt", 0),
            "begin_monotonic": now, "end_monotonic": now,
            "status": "skipped", "reason": str(reason)[:4096]})
