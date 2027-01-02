"""Follow the existing flight logs from a separate, read-only browser process."""
import base64
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import secrets
import tempfile
import threading
import time
from urllib.parse import urlsplit
import webbrowser

import numpy as np
from PIL import Image
import yaml

from activebench.common.camera import CameraIntrinsics, CameraPose
from activebench.common.mask_bundle import decode_mask_bundle
from activebench.convention import pose_to_c2w_cv
from activebench.demo import page, render
from activebench.eval.geometry import unproject_depth_cv
from activebench.flight_view import episode_path, flight_files, launch_info, prepare
from activebench.methods import checkout, directory
from activebench.ros_observer import JsonlTail
from activebench.web_export import pack_point_chunks

INTERVAL = 0.5
MAX_POINTS = 80_000
VOXEL = .055


def recording_closed(episode):
    """The runtime streams its indented manifest to disk, sometimes for several seconds."""
    try:
        with (episode / "manifest.json").open("rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - 8))
            tail = stream.read(8).rstrip()
            # save_json places the closing top-level brace on its own line.
            return tail.endswith(b"\n}") or tail == b"{}"
    except FileNotFoundError:
        return False

def active_episode(root):
    """Exclude finished recordings and abandoned, stale directories."""
    newest, chosen = time.time() - 30, None
    for log in flight_files(root, "runtime-events.jsonl"):
        try:
            stamp = log.stat().st_mtime
        except FileNotFoundError:
            continue
        if stamp > newest and not (log.parent / "runtime-failure.json").exists() and not recording_closed(log.parent):
            newest, chosen = stamp, log.parent
    return chosen


def metadata(episode):
    method, scene, level = launch_info(episode)
    recipe = episode.parent / "episode.yaml" if episode.name == "episode" else Path(str(episode) + ".episode.yaml")
    if not recipe.is_file() and scene and Path(scene).name == scene:
        recipe = checkout() / "scenes" / scene / "episodes" / f"{scene}__{level}__s0.yaml"
    data = yaml.safe_load(recipe.read_text()) if recipe.is_file() else {}
    campaign = data.get("campaign") or {}
    scene = campaign.get("scene") or scene
    level = campaign.get("difficulty") or level
    title = f"{scene.replace('_', ' ').title()} · {level.upper()}" if scene and level else "Flight"
    h = data.get("habitat") or {}
    camera = None
    if all(key in h for key in ("width", "height", "hfov")):
        camera = CameraIntrinsics.from_hfov(h["width"], h["height"], h["hfov"])
    return dict(method=method, summary=title, episode=f"{scene}/{level}", inputs="",
                intrinsics=vars(camera) if camera else None, voxel_m=VOXEL), camera


def _encoded(data):
    return base64.b64encode(data).decode("ascii")


class Stream:
    """An update consumes a bounded tail of each log and at most one RGB-D pair."""

    def __init__(self, episode):
        self.episode = episode.resolve()
        self.info, self.camera = metadata(self.episode)
        self.timing = JsonlTail(episode / "runtime-timing.jsonl", max_read_bytes=2 << 20)
        self.events = JsonlTail(episode / "runtime-events.jsonl", max_read_bytes=1 << 20)
        self.frames, self.clouds = [], []
        self.voxels = set()
        self.poses, self.targets = OrderedDict(), OrderedDict()
        self.previous = self.publication = self.rgb = None
        self.last_poll = -math.inf
        self.distance = 0.
        self.partial = False

    def _rows(self, log):
        try:
            size = log.path.stat().st_size
        except FileNotFoundError:
            return []
        if log.path.is_symlink():
            raise ValueError("Expected local recording logs")
        if size - log.offset > log.max_read_bytes:
            # Join near the current camera even in a long flight. Do not
            # credit any distance across an interval we did not observe.
            log.offset = size - log.max_read_bytes
            log.partial, log.discard_partial = b"", True
            if log is self.timing:
                self.previous, self.distance, self.partial = None, 0., True
                self.poses.clear()
        rows = log.poll()
        if log.resets:
            raise ValueError("This recording was replaced. Restart the viewer for the new flight.")
        return rows

    def _read_logs(self):
        for row in self._rows(self.timing):
            if row.get("type") != "control_actor_update":
                continue
            stamp = row["scene_time_s"]
            pose = row["camera_pose_evaluator_only"]
            if len(pose) != 5 or not all(math.isfinite(x) for x in (*pose, stamp)):
                continue
            if self.previous is not None:
                self.distance += math.dist(self.previous, pose[:3])
            self.previous = pose[:3]
            self.poses[stamp] = pose, self.distance, row.get("active_command_id")
            if len(self.poses) > 4000:
                self.poses.popitem(last=False)
            self.info["t_end"] = row["deadline_monotonic_s"] - row["epoch_monotonic_s"]
        for row in self._rows(self.events):
            if row.get("type") == "sensor_published":
                self.publication = row
            elif row.get("type") == "command_started":
                action = row.get("action") or {}
                target = (action.get("waypoints") or [action.get("target")])[-1]
                if action.get("frame") == "world" and target and len(target) >= 3:
                    self.targets[row["command_id"]] = target[:3]
                    if len(self.targets) > 64:
                        self.targets.popitem(last=False)

    def _asset(self, name):
        # The ledger may contain paths from a different host. Read only the
        # canonical sensor sequence below this episode, never a path from JSON.
        path = self.episode / "stream" / name
        if path.is_symlink() or path.parent.is_symlink() or path.stat().st_size > (16 << 20):
            raise ValueError("Invalid live sensor file")
        return path

    def _points(self, seq, stamp, pose, rgb):
        empty = (np.empty((0, 3)), np.empty((0, 3)))
        k = self.camera
        if k is None or len(self.voxels) >= MAX_POINTS:
            return empty
        # GT depth is evaluator output. It can arrive later than the RGB.
        # Missing or incomplete files simply yield no geometry this tick.
        try:
            depth = np.load(self._asset(f"depth_{seq:05d}.npy"), mmap_mode="r", allow_pickle=False)
            if depth.shape != (k.height, k.width) or depth.dtype.kind != "f":
                return empty
            step = 10
            depth = depth[::step, ::step].astype(float)
            keep = (depth > 0) & (depth < 8)
            mask = self._asset(f"masks_{seq:05d}.npz")
            masks = decode_mask_bundle(mask.read_bytes(), sequence=seq, exposure_s=stamp,
                                       shape=(k.height, k.width), modalities=["distractor", "human", "object"])
            keep &= ~masks["distractor"][::step, ::step]
            with Image.open(io.BytesIO(rgb)) as frame:
                if frame.size != (k.width, k.height):
                    return empty
                colors = np.asarray(frame.convert("RGB"))[::step, ::step]
        except (OSError, EOFError, ValueError):
            return empty
        intrinsics = CameraIntrinsics(depth.shape[1], depth.shape[0], k.fx / step, k.fy / step,
                                      k.cx / step, k.cy / step)
        transform = pose_to_c2w_cv(pose)
        points = unproject_depth_cv(depth, intrinsics)[keep] @ transform[:3, :3].T + transform[:3, 3]
        colors = colors[keep]
        keys = np.floor(points / VOXEL).astype(np.int32)
        indices = []
        ceiling = self.frames[0]["c2w"][7] + .85 if self.frames else pose.position[1] + .85
        for i in np.flatnonzero(points[:, 1] < ceiling):
            key = tuple(keys[i])
            if key not in self.voxels:
                self.voxels.add(key)
                indices.append(i)
                if len(self.voxels) == MAX_POINTS:
                    break
        return points[indices], colors[indices]

    def _sample(self):
        self._read_logs()
        if not self.publication:
            return
        seq, stamp = self.publication["sequence"], self.publication["measurement_time_s"]
        if self.frames and seq <= self.frames[-1]["index"]:
            return
        # Use the exposure's own pose, even when the controller has advanced.
        if stamp not in self.poses:
            return
        coords, distance, command = self.poses[stamp]
        pose = CameraPose.from_xyz_yaw_pitch(coords[:3], *coords[3:])
        try:
            rgb = self._asset(f"frame_{seq:05d}.png").read_bytes()
        except FileNotFoundError:
            return
        if not rgb.startswith(b"\x89PNG\r\n\x1a\n") or not rgb.endswith(b"IEND\xaeB\x60\x82"):
            return
        self.clouds.append(self._points(seq, stamp, pose, rgb))
        self.frames.append(dict(index=seq, time=stamp, distance_m=distance, target=self.targets.get(command),
                                c2w=pose.as_matrix().round(7).ravel().tolist()))
        self.rgb = _encoded(rgb)

    def update(self, since):
        if (self.episode / "runtime-failure.json").is_file():
            return {"status": "failed"}
        if recording_closed(self.episode):
            return {"status": "complete"}
        now = time.monotonic()
        if now - self.last_poll >= INTERVAL:
            self.last_poll = now
            self._sample()
        if since >= len(self.frames):
            return {"status": "waiting"}
        blob, chunks = pack_point_chunks(self.clouds[since:])
        return dict(self.info, status="live", partial=self.partial, frames=self.frames[since:],
                    points=dict(bin=_encoded(blob), chunks=chunks), still=self.rgb, count=len(self.voxels))


class Viewer:
    """One local session follows one flight. All tabs share the same sampling budget."""

    def __init__(self, path=None):
        self.path = episode_path(path) if path else None
        self.root = None if path else directory("OUT", checkout() / "runs")
        self.stream = self.replay = None
        self.lock = threading.Lock()
        self.token = "/" + secrets.token_urlsafe(24) + "/"
        self.html = render({"runs": [{"live": True}]}).encode()

    def update(self, since):
        if self.stream is None:
            self.path = self.path or active_episode(self.root)
            if self.path is None:
                return {"status": "waiting"}
            self.stream = Stream(self.path)
        return self.stream.update(since)

    def recording(self):
        if not self.path or not recording_closed(self.path):
            raise ValueError("The flight has not finished")
        if self.replay is None:
            with tempfile.TemporaryDirectory() as work:
                prepare(self.path, Path(work))
                self.replay = page(Path(work)).encode()
        return self.replay


class BenchmarkViewer:
    """Use the flight viewer's loopback transport without touching sensor data."""

    def __init__(self, path):
        from activebench.bench_progress import Progress
        self.path = path
        self.progress = Progress.open(path)
        self.lock = threading.Lock()
        self.token = "/" + secrets.token_urlsafe(24) + "/"
        self.html = self.progress.page(live=True).encode()
        self.updated = 0
        self.snapshot = None

    def update(self, since):
        now = time.monotonic()
        if self.snapshot is None or now - self.updated >= 1:
            self.snapshot = self.progress.read()
            self.updated = now
        return self.snapshot


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            self.route()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def route(self):
        # No directory server, arbitrary asset paths, CORS or control requests.
        viewer = self.server.viewer
        request = urlsplit(self.path)
        if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
            return self.send_error(403)
        if request.path == viewer.token:
            return self.send(viewer.html, "text/html")
        if request.path == viewer.token + "frame" and request.query.isdecimal() and len(request.query) <= 6:
            try:
                with viewer.lock:
                    frame = viewer.update(int(request.query))
                data = json.dumps(frame, separators=(",", ":"), allow_nan=False).encode()
            except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
                print(f"Live view: {exc}", flush=True)
                data = b'{"status":"error"}'
            return self.send(data, "application/json")
        if request.path == viewer.token + "replay" and isinstance(viewer, Viewer):
            try:
                with viewer.lock:
                    data = viewer.recording()
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                print(f"Replay: {exc}", flush=True)
                return self.send(b"Replay unavailable. Check the viewer terminal and the flight log.",
                                 "text/plain", 409)
            return self.send(data, "text/html")
        return self.send_error(404)


def serve(flight, *, port=0, browser=True):
    if flight and not flight.expanduser().is_dir():
        raise ValueError(f"No flight directory at {flight}. Omit the path to wait for the next flight.")
    if flight and (flight.expanduser() / "plan.yaml").is_file():
        viewer = BenchmarkViewer(flight.expanduser().absolute())
    else:
        viewer = Viewer(flight)
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.viewer = viewer
        url = f"http://127.0.0.1:{server.server_port}{viewer.token}"
        print(f"Following {viewer.path or viewer.root}. Ctrl+C stops only the viewer.", flush=True)
        print(url, flush=True)
        if browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
