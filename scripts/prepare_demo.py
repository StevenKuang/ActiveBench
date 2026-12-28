#!/usr/bin/env python3
"""Pack an existing, scored Apartment D3 recording for the Web Viewer.

Maintainers only. Needs an ActiveBench checkout, Pillow and ffmpeg with x264
and WebP. This reads the recorded stream and saved renders without running
the simulator, a method or an evaluator.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from activebench.humans import RecordedHumanTrajectory
from activebench.replay import EpisodeReplay
from activebench.web_export import sample_tracks
from activebench.flight_view import pack_recording

VOXEL = 0.035
VIEWS = ("front_084", "back_014", "left_009")
MOMENTS = ((0, "Takeoff"), (208, "First crossing"), (792, "Living room"),
           (1199, "Close pass"), (1498, "Return to sofa"), (2605, "Dining room"))


def pack_flight(flight, scores, out):
    episode = flight / "episode"
    spec = yaml.safe_load((flight / "episode.yaml").read_text())
    stream = (episode / "transforms_stream.json").read_bytes()
    if (scores["scene"], scores["level"]) != ("apartment_1", "d3") or (
            hashlib.sha256(stream).hexdigest() != scores["stream_sha256"]):
        raise ValueError("Expected the Apartment D3 scores for this exact recording")
    replay = EpisodeReplay(episode, point_stride=5)
    n = len(replay.frames)
    clock = replay.manifest["clock"]
    if n != scores["recorded_frames"] or n != 3000 or clock["final_sim_time"] != 300:
        raise ValueError("Expected a complete 300 second recording at 10 Hz")
    for i, frame in enumerate(replay.frames):
        if frame.rgb_path != episode / ("stream/frame_%05d.png" % i) or abs(i / 10 - frame.time) >= 0.1:
            raise ValueError("Unexpected RGB frame or capture time at frame %d" % i)
    tracks = sample_tracks(replay)
    for person in spec["humans"]:
        path = ROOT / "scenes/apartment_1/episodes/trajectories/d3/humans.npz"
        route = RecordedHumanTrajectory(dict(person["trajectory"], path=str(path)))
        rows = []
        for t in np.arange(0, 300.1, 0.2):
            xyz, yaw = route.pose_at(t)
            rows.append([*xyz, yaw])
        tracks.append(dict(name=person["name"], person=True, dt=0.2, track=rows))
    for track in tracks:
        track["track"] = np.round(track["track"], 4).tolist()

    run = pack_recording(replay, out, method="RAUM", episode="apartment_1/d3", label="Apartment 1 · D3",
                         tracks=tracks, step=4, ceiling=0.12, voxel=VOXEL, limit=200_000)
    run["moments"] = MOMENTS
    run["results"] = {k: scores[k] for k in (
        "coverage_percent", "native_at_deadline", "common_offline", "common_views")}
    run["results"]["views"] = VIEWS
    doc = dict(mode="single", up="+y", runs=[run])
    (out / "manifest.json").write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"{n} captures, {sum(c['count'] for c in run['points']['chunks']):,} points, {len(run['goals'])} targets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flight", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="A new directory for the viewer assets")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    pack_flight(args.flight, json.loads((args.scores / "scores.json").read_text()), args.out)
    ffmpeg = [args.ffmpeg, "-nostdin", "-loglevel", "error", "-n"]
    subprocess.run(ffmpeg + [
        "-framerate", "10", "-i", args.flight / "episode/stream/frame_%05d.png", "-frames:v", "3000",
        "-an", "-vf", "scale=512:384:flags=lanczos,format=yuv420p", "-c:v", "libx264",
        "-preset", "slow", "-profile:v", "baseline", "-bf", "0", "-crf", "27", "-g", "20", "-threads", "5",
        "-movflags", "+faststart", "-map_metadata", "-1", args.out / "rgb.mp4",
    ], check=True)
    for frame, _ in MOMENTS:
        image = args.flight / "episode/stream" / f"frame_{frame:05d}.png"
        subprocess.run(ffmpeg + ["-i", image, "-vf", "scale=384:288", "-frames:v", "1",
                                 "-quality", "84", args.out / f"at_{frame}.webp"], check=True)
    for name, folder in (("native", "deadline/reconstructions/native"),
                         ("common", "offline/reconstructions/common-gsplat")):
        for view in VIEWS:
            source = args.scores / folder / "renders" / f"{view}_pred_vs_gt.png"
            # The evaluator saved prediction | reference. Ship only the prediction.
            subprocess.run(ffmpeg + ["-i", source, "-vf", "crop=iw/2:ih:0:0", "-frames:v", "1",
                                     "-quality", "86", args.out / f"{name}_{view}.webp"], check=True)


if __name__ == "__main__":
    main()
