"""Paths, frame geometry and post-flight export for the compact Web Viewer."""
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from activebench.replay import EpisodeReplay
from activebench.web_export import pack_point_chunks, run_manifest


def visible_surface(replay, *, step, ceiling, voxel, limit):
    """Emit the first recorded sample in each voxel, with the ceiling cut away."""
    seen = set()
    for i in range(len(replay.frames)):
        if i % step or len(seen) >= limit:
            yield np.empty((0, 3)), np.empty((0, 3))
            continue
        chunk = replay.chunk(i)
        ids = np.flatnonzero(chunk.points[:, 1] < ceiling)
        xyz = np.floor(chunk.points[ids] / voxel).astype(np.int32)
        _, first = np.unique(xyz, axis=0, return_index=True)
        keep = []
        for j in first:
            key = tuple(xyz[j])
            if key not in seen:
                seen.add(key)
                keep.append(ids[j])
                if len(seen) >= limit:
                    break
        yield chunk.points[keep], chunk.colors[keep]


def flight_trace(replay):
    """Distance at capture time, sampled from the controller's executed poses."""
    times, positions = [], []
    with (replay.episode_dir / "runtime-timing.jsonl").open() as log:
        for line in log:
            if '"control_actor_update"' in line:
                event = json.loads(line)
                times.append(event["scene_time_s"])
                positions.append(event["camera_pose_evaluator_only"][:3])
    if not positions:
        raise ValueError("No executed poses in the controller log")
    length = np.linalg.norm(np.diff(positions, axis=0), axis=1).cumsum()
    return np.interp([f.time for f in replay.frames], times, np.r_[0, length])


def trajectory_goals(replay):
    """Only show the resolved endpoint while its command is actually active."""
    manifest = replay.manifest
    actions = {a["request_id"]: a.get("resolved_action") for a in manifest["actions"]}
    active = {}
    goals = []
    events = manifest["action_feedback"]
    # Endpoint agents have execution receipts, but no streaming feedback channel.
    log = replay.episode_dir / "runtime-events.jsonl"
    if not events and log.is_file():
        with log.open() as stream:
            events = [json.loads(line) for line in stream if '"command_' in line]
    for event in events:
        kind = event.get("event", event.get("type"))
        key = event.get("command_id")
        t = event.get("episode_time_s", event.get("execution_time_s", event.get("source_time_s")))
        if t is None or not key:
            continue
        if kind == "command_started":
            action = event.get("action") or actions.get(event["request_id"])
            if not action or action.get("frame") != "world":
                continue
            endpoint = (action.get("waypoints") or [action.get("target")])[-1]
            if endpoint is not None:
                target = [round(x, 4) for x in endpoint[:3]]
                active[key] = {"start": t, "end": manifest["clock"]["final_sim_time"], "xyz": target}
                goals.append(active[key])
        elif key in active and kind in ("command_completed", "command_expired", "command_cancelled"):
            active.pop(key)["end"] = t
    return goals


def pack_recording(replay, out, *, method, episode, label, tracks, **surface):
    n = len(replay.frames)
    clock = replay.manifest["clock"]
    blob, chunks = pack_point_chunks(visible_surface(replay, **surface))
    (out / "points.bin").write_bytes(blob)
    run = run_manifest(replay, method, "points.bin", "", [], chunks, [None] * n,
                       [None] * n, tracks, [], [], summary=label)
    # The compact viewer uses one continuous RGB track in place of thumbnails.
    del run["contam"]
    run["episode"] = episode
    run["t_end"] = clock["final_sim_time"]
    run["path_length_m"] = clock["path_length_m"]
    run["goals"] = trajectory_goals(replay)
    run["voxel_m"] = surface["voxel"]
    for frame, length in zip(run["frames"], flight_trace(replay)):
        del frame["thumb"]
        frame["c2w"] = np.round(frame["c2w"], 6).tolist()
        frame["time"] = round(frame["time"], 6)
        frame["distance_m"] = round(length, 4)
    return run


def episode_path(flight):
    path = Path(flight).expanduser().absolute()
    return path / "episode" if (path / "episode").is_dir() else path


def flight_files(root, name):
    """Look in the two published output layouts without walking sensor files."""
    for pattern in ("*/" + name, "*/episode/" + name):
        yield from root.glob(pattern)


def latest_flight(root):
    """Only completed exports have a manifest. Never fall back to the sample."""
    manifest = max(flight_files(root, "manifest.json"), key=lambda f: f.stat().st_mtime_ns, default=None)
    if manifest is None:
        raise ValueError(f"No recorded flight under {root}. Run 'activebench run --method …' first.")
    return manifest.parent


def launch_info(episode):
    """Recover the CLI's method and packaged scene from its recorded output name."""
    name = episode.parent.name if episode.name == "episode" else episode.name
    pattern = r"^(.+?)-([a-z0-9_-]+)-(d[0-3])-\d{8}-\d{6}-\d{6}$"
    match = re.fullmatch(pattern, name)
    if match:
        method, scene, level = match.groups()
        # A method may itself contain hyphens. Public scenes are known.
        for path in (Path(__file__).resolve().parents[2] / "scenes").glob("*/scene.yaml"):
            marker = f"-{path.parent.name}-{level}-"
            if marker in name:
                return name.rsplit(marker, 1)[0], path.parent.name, level
        return method, scene, level
    if episode.name == "episode":
        name = "raum" if (episode.parent / "recipe.yaml").is_file() else "Flight"
    return name, None, None


def title(replay):
    scene, level = replay.sources.scene, replay.sources.difficulty
    _, launch_scene, launch_level = launch_info(replay.episode_dir)
    if launch_scene:
        scene, level = launch_scene, launch_level
    elif replay.episode_dir.name == "episode" and (replay.episode_dir.parent / "episode.yaml").is_file():
        import yaml
        campaign = yaml.safe_load((replay.episode_dir.parent / "episode.yaml").read_text()).get("campaign", {})
        scene, level = campaign.get("scene", scene), campaign.get("difficulty", level)
    if level == "-":
        return "Flight replay", "flight"
    return f"{scene.replace('_', ' ').title()} · {level.upper()}", f"{scene}/{level}"


def encode_video(frames, duration, output):
    # Use the recorded files directly, including runs where exposure indices have gaps.
    executable = shutil.which("ffmpeg")
    if executable is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
        except ImportError as exc:
            raise ValueError("Install the viewer with: python -m pip install -e '.[viewer]'") from exc
        executable = get_ffmpeg_exe()
    command = [executable, "-nostdin", "-loglevel", "error", "-n", "-threads", "2",
               "-framerate", f"{len(frames) / duration:.6f}", "-f", "image2pipe", "-vcodec", "png",
               "-i", "pipe:0", "-an", "-vf", "scale=512:-2,format=yuv420p", "-c:v", "libx264",
               "-preset", "veryfast", "-profile:v", "baseline", "-bf", "0", "-crf", "26",
               "-g", "20", "-threads", "2", "-movflags", "+faststart", output]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in frames:
            encoder.stdin.write(frame.rgb_path.read_bytes())
        encoder.stdin.close()
        if encoder.wait():
            raise ValueError("Could not encode the recorded RGB video. Check ffmpeg and libx264.")


def scored_views(replay, output, folder, episode_key):
    """Attach existing paired renders only when the stream and deadline model match."""
    from PIL import Image, ImageChops
    from activebench.configuration import file_digest
    episode = replay.episode_dir
    if folder is None:
        if episode.name != "episode":
            return None
        folder = episode.parent.with_name(episode.parent.name + "-scores")
        if not (folder / "scores.json").is_file():
            return None
    folder = folder.expanduser().absolute()
    report = json.loads((folder / "scores.json").read_text())
    model = episode / "method/native_client/native/online_gaussians/gaussians.npz"
    clock = replay.manifest["clock"]
    method = replay.manifest["method"]["name"]
    if method != "raum" and not method.startswith("raum-room-unified-"):
        raise ValueError("This score format requires a RAUM flight")
    if (clock["final_sim_time"] != 300 or clock["mode"] != "realtime_wall_v1"
            or f"{report.get('scene')}/{report.get('level')}" != episode_key
            or report.get("recorded_frames") != len(replay.frames)
            or report.get("stream_sha256") != file_digest(episode / "transforms_stream.json")
            or report.get("model_sha256") != file_digest(model)):
        raise ValueError(f"Scores do not match this flight's episode, recorded stream or deadline model: {folder}")
    results = {}
    try:
        for name in ("native_at_deadline", "common_offline"):
            results[name] = {k: float(report[name][k]) for k in ("psnr", "ssim", "lpips")}
            if not all(np.isfinite(v) for v in results[name].values()):
                raise ValueError
        results["coverage_percent"] = float(report["coverage_percent"])
        if not 0 <= results["coverage_percent"] <= 100:
            raise ValueError
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"Missing or invalid per-flight metrics in {folder}") from exc
    # The evaluator writes each prediction on the left and its target on the
    # right. Match actual reference pixels before comparing two predictions.
    native = folder / "deadline/reconstructions/native/renders"
    offline = folder / "offline/reconstructions/common-gsplat/renders"
    pairs = sorted(p.name for p in native.glob("*_pred_vs_gt.png")
                   if (offline / p.name).is_file() and re.fullmatch(r"[a-z]+_\d+_pred_vs_gt\.png", p.name))
    if not pairs:
        raise ValueError(f"Missing paired evaluation images under {folder}")
    results["views"] = []
    # Prefer horizontal views and sample one per direction without using any scores.
    selected = []
    for direction in ("front", "left", "back", "right"):
        candidates = [p for p in pairs if p.startswith(direction + "_")]
        if candidates:
            selected.append(candidates[len(candidates) // 2])
    for filename in (selected or pairs)[:3]:
        key = filename.removesuffix("_pred_vs_gt.png")
        with Image.open(native / filename) as first, Image.open(offline / filename) as second:
            width, height = first.size
            target = (width // 2, 0, width, height)
            if (width != 2 * height or second.size != first.size or
                    ImageChops.difference(first.crop(target).convert("RGB"),
                                          second.crop(target).convert("RGB")).getbbox()):
                raise ValueError(f"Different evaluation views in {filename}")
            for name, image in (("native", first), ("common", second)):
                image.crop((0, 0, width // 2, height)).save(output / f"{name}_{key}.webp", quality=86)
        results["views"].append(key)
    return results

def prepare(episode, out, *, scores=None):
    """Build the small Web Viewer payload in a temporary directory, after acquisition."""
    from PIL import Image

    if not (episode / "manifest.json").is_file():
        raise ValueError(f"No finished flight at {episode}. Pass a folder containing manifest.json.")
    replay = EpisodeReplay(episode, point_stride=8)
    clock = replay.manifest["clock"]
    frames = replay.frames
    if not frames or clock["final_sim_time"] <= 0 or replay.manifest.get("failure"):
        raise ValueError(f"Flight is empty or failed. Check {episode / 'manifest.json'}.")
    label, key = title(replay)
    method = replay.manifest["method"]["name"]
    if method.startswith("raum-room-unified-"):
        method = "RAUM"
    results = scored_views(replay, out, scores, key)
    # Bound point-cloud work on long recordings. This never changes the saved samples.
    ceiling = np.median([f.c2w_gl[1, 3] for f in frames]) + .85
    run = pack_recording(replay, out, method=method, episode=key, label=label, tracks=[],
                         step=max(3, (len(frames) + 399) // 400), ceiling=ceiling, voxel=.045, limit=180_000)
    run["trial"] = clock["max_sim_time"] < 300
    if results:
        run["results"] = results
    run["observations"] = [c["time"] for c in replay.manifest["captures"]]
    contract = replay.manifest["input_contract"]
    run["inputs"] = " + ".join(label for key, label in (
        ("rgb", "RGB"), ("depth", "GT depth"), ("pose", "GT pose"), ("imu", "IMU"))
        if (contract.get(key) == "gt" if key in ("depth", "pose")
            else contract.get(key) not in (None, "withheld")))
    run["moments"] = []
    for i in np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int):
        with Image.open(frames[i].rgb_path) as image:
            image.thumbnail((384, 288))
            image.save(out / f"at_{i}.webp", quality=82)
        run["moments"].append([int(i), ""])
    encode_video(frames, run["t_end"], out / "rgb.mp4")
    doc = dict(mode="single", up="+y", runs=[run])
    (out / "manifest.json").write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
