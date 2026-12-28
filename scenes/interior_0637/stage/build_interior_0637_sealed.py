"""Derived Gaussian stage `interior_0637_841444_sealed_v2`: the upstream scene with a closed entrance door and
without the floaters inside two open sliding-door panels.

What the build changes, chosen from rendered views (2026-11-11):
  * the entrance door of the living room (south wall, opening x -4.60..-3.95, 2.05 m high) leads out of the flat;
    the scene ends there, and an open doorway changes what a monocular depth network sees. A door leaf of opaque
    Gaussians is added in the wall plane;
  * the second open panel of the kitchen sliding door and the open panel of the balcony sliding door hold faint
    floaters (opacity 0.1-0.3). Every splat whose centre lies inside the two boxes (5 cm inside the door frames) is
    removed, so that renders and the collision proxy agree.
Nothing else changes: all other splats keep their bytes and their order. The build is deterministic; it refuses
an input whose sha256 is not the upstream file's and prints the sha256 of the output.

usage: python build_interior_0637_sealed.py UPSTREAM.gs.ply OUT.gs.ply
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

UPSTREAM_SHA256 = "3b2cf90890d6384cab01ccca4611f3fef30cc3a43fe171fa188429c4399cd9ae"
REMOVE_BOXES = {
    # z starts at 5.65: a floor lamp stands 5.2..5.65 in front of this panel (its shade reaches x -8.28)
    "kitchen door, second open panel": ((-8.40, 0.12, 5.65), (-7.85, 2.22, 6.15)),
    "balcony door, open panel": ((-13.70, 0.12, 0.33), (-12.80, 2.20, 1.08)),
}
# v2: 1 cm spacing with 0.8 cm in-plane sigma. v1 used 2 cm / 1.2 cm and showed a faint
# lattice of the splat spacing from 1.5 m; v1 was never bound to a project or flown.
DOOR = dict(x=(-4.66, -3.89), y=(-0.02, 2.10), z=-1.05, step=0.01, sigma_in_plane=0.008, sigma_normal=0.002,
            opacity_logit=8.0, frame_sample=((-4.80, 0.30, -1.25), (-4.62, 2.00, -0.80)))
SH_C0 = 0.28209479177387814
TYPES = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4"}


def read(path):
    with open(path, "rb") as fh:
        header, props, count = [], [], 0
        while True:
            line = fh.readline()
            header.append(line)
            text = line.decode().strip()
            if text.startswith("element vertex"):
                count = int(text.split()[-1])
            elif text.startswith("property"):
                props.append((text.split()[2], TYPES[text.split()[1]]))
            elif text == "end_header":
                break
        return header, np.fromfile(fh, dtype=np.dtype(props), count=count)


def inside(v, lo, hi):
    return ((v["x"] > lo[0]) & (v["x"] < hi[0]) & (v["y"] > lo[1]) & (v["y"] < hi[1]) & (v["z"] > lo[2]) & (v["z"] < hi[2]))


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if hashlib.sha256(src.read_bytes()).hexdigest() != UPSTREAM_SHA256:
        raise SystemExit("input is not the upstream interior_0637_841444.gs.ply")
    if dst.exists():
        raise SystemExit(f"refusing to overwrite {dst}")
    header, v = read(src)
    opacity = 1 / (1 + np.exp(-v["opacity"]))
    remove = np.zeros(len(v), bool)
    removed = {}
    for name, (lo, hi) in REMOVE_BOXES.items():
        m = inside(v, lo, hi)
        removed[name] = dict(box_min=list(lo), box_max=list(hi), splats=int(m.sum()),
                             opacity_below_0_1=int((opacity[m] < 0.1).sum()), opacity_0_1_to_0_5=int(((opacity[m] >= 0.1) & (opacity[m] < 0.5)).sum()),
                             opacity_from_0_5=int((opacity[m] >= 0.5).sum()))
        remove |= m
    kept = v[~remove]
    # door leaf: colour of the door frame next to the opening, with a simple panel pattern for texture
    lo, hi = DOOR["frame_sample"]
    frame = inside(v, lo, hi) & (opacity > 0.8)
    base = np.array([np.median(v[f"f_dc_{c}"][frame]) for c in range(3)]) * SH_C0 + 0.5
    xs = np.arange(DOOR["x"][0], DOOR["x"][1] + 1e-9, DOOR["step"])
    ys = np.arange(DOOR["y"][0], DOOR["y"][1] + 1e-9, DOOR["step"])
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    u = (gx - DOOR["x"][0]) / (DOOR["x"][1] - DOOR["x"][0])
    w = (gy - DOOR["y"][0]) / (DOOR["y"][1] - DOOR["y"][0])
    shade = np.full(gx.shape, 0.92)
    for (u0, u1, w0, w1) in ((0.14, 0.86, 0.08, 0.44), (0.14, 0.86, 0.52, 0.92)):      # two recessed panels
        edge = ((np.abs(u - u0) < 0.025) | (np.abs(u - u1) < 0.025)) & (w > w0 - 0.01) & (w < w1 + 0.01) | \
               ((np.abs(w - w0) < 0.01) | (np.abs(w - w1) < 0.01)) & (u > u0 - 0.025) & (u < u1 + 0.025)
        shade[edge] = 0.70
        shade[(u > u0 + 0.03) & (u < u1 - 0.03) & (w > w0 + 0.012) & (w < w1 - 0.012)] = 0.85
    shade[(np.abs(u - 0.90) < 0.03) & (np.abs(w - 0.48) < 0.012)] = 0.35                 # handle
    door = np.zeros(gx.size, dtype=v.dtype)
    door["x"], door["y"], door["z"] = gx.ravel(), gy.ravel(), DOOR["z"]
    rgb = np.clip(base[None, :] * shade.ravel()[:, None], 0.02, 0.98)
    for c in range(3):
        door[f"f_dc_{c}"] = (rgb[:, c] - 0.5) / SH_C0
    door["opacity"] = DOOR["opacity_logit"]
    door["scale_0"] = door["scale_1"] = np.log(DOOR["sigma_in_plane"])
    door["scale_2"] = np.log(DOOR["sigma_normal"])                                       # thin along world z
    door["rot_0"] = 1.0                                                                  # identity (w, x, y, z)
    out = np.concatenate([kept, door])
    new_header = [(b"element vertex %d\n" % len(out)) if line.startswith(b"element vertex") else line for line in header]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "xb") as fh:
        fh.writelines(new_header)
        out.tofile(fh)
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()
    receipt = dict(schema="activebench_derived_gs_stage_v1", name="interior_0637_841444_sealed_v2",
                   upstream=dict(path=str(src), sha256=UPSTREAM_SHA256, splats=int(len(v))),
                   output=dict(path=str(dst), sha256=digest, bytes=dst.stat().st_size, splats=int(len(out))),
                   removed=removed, removed_total=int(remove.sum()),
                   added_door=dict(splats=int(len(door)), **{k: (list(val) if isinstance(val, tuple) else val) for k, val in DOOR.items() if k != "frame_sample"},
                                   frame_colour_rgb=[round(float(c), 4) for c in base], frame_sample_splats=int(frame.sum())),
                   decided_by="the authors of ActiveBench, 2026-11-11, from rendered views", builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   licence="derived from InteriorGS interior_0637_841444 (upstream terms apply); not redistributed, built locally")
    dst.with_name(dst.name.replace(".gs.ply", ".build-receipt.json")).write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
