"""Per-scene workspace bounds of GS-only stages, from the stage's own static geometry.

Mesh stages report their scene-graph AABB, the full static mesh. GS-only stages have no scene graph. The historical
fallback, the navmesh bounds with the vertical span padded to -0.5 / +3.0 m, cut tall rooms: interior_0044's hall
ceiling is at about 7 m, above the box's 4.6 m. It also cut the walls just outside the walkable extent.

Rule ``gs_stage_workspace_v1``. All of it is fixed in advance; nothing is tuned per scene.
- **Horizontal.** The navmesh x/z bounds padded by 0.5 m, so the walls bounding the walkable area lie inside.
- **Floor.** The navmesh floor minus 0.5 m, unchanged. Geometry below the floor is not explorable and is not
  included.
- **Ceiling.** The 99.5th percentile height of the opaque splats above that floor within the padded x/z column, plus
  0.2 m. Opaque means peak alpha >= 0.10, the GS collision proxy's threshold. The percentile drops sparse floaters.
  The ceiling is never below the navmesh top plus 0.5 m.

The splats are read from the stage PLY itself, with the same layout as ``gs_collision_proxy`` but without numba.
"""

from pathlib import Path

import numpy as np

RULE = "gs_stage_workspace_v1"
XZ_MARGIN_M = 0.5
FLOOR_MARGIN_M = 0.5
CEILING_QUANTILE = 99.5
CEILING_MARGIN_M = 0.2
MIN_PEAK_ALPHA = 0.10


def read_gs_positions(path):
    """x, y, z and raw opacity of a binary little-endian 3DGS PLY (memory-mapped)."""
    with Path(path).open("rb") as stream:
        if stream.readline() != b"ply\n":
            raise ValueError("requires PLY header")
        properties, count, fmt = [], None, False
        for _ in range(4096):
            line = stream.readline()
            if not line or len(line) > 4096:
                raise ValueError("invalid bounded PLY header")
            tokens = line.decode("ascii").strip().split()
            if tokens == ["end_header"]:
                offset = stream.tell()
                break
            if not tokens or tokens[0] in ("comment", "obj_info"):
                continue
            if tokens[0] == "format":
                fmt = tokens == ["format", "binary_little_endian", "1.0"]
            elif tokens[0] == "element":
                if tokens[1] != "vertex" or count is not None:
                    raise ValueError("only one vertex element supported")
                count = int(tokens[2])
            elif tokens[0] == "property":
                if len(tokens) != 3 or tokens[1] not in ("float", "float32"):
                    raise ValueError("requires scalar float32 properties")
                properties.append((tokens[2], "<f4"))
        else:
            raise ValueError("PLY header too long")
    if not fmt or not count:
        raise ValueError("missing binary_little_endian format or vertices")
    dtype = np.dtype(properties)
    if not {"x", "y", "z", "opacity"} <= set(dtype.names):
        raise ValueError("GS PLY lacks x/y/z/opacity")
    if Path(path).stat().st_size != offset + count * dtype.itemsize:
        raise ValueError("PLY size does not match header")
    raw = np.memmap(path, mode="r", offset=offset, dtype=dtype, shape=(count,))
    xyz = np.column_stack([raw["x"], raw["y"], raw["z"]]).astype(np.float64)
    return xyz, np.asarray(raw["opacity"], dtype=np.float64)


DECLARED_RULE = "scene_declared_workspace_v1"


def declared_workspace(value):
    """Validate a scene's declared workspace box (habitat.workspace_aabb); returns the box and a receipt.

    A declared box is reviewed scene metadata. It replaces gs_stage_workspace_v1 where the rule
    cannot see the building: mirror walls render reflected rooms that the navmesh also covers, and a
    glossy floor hides the physical floor height.
    """
    box = np.asarray(value, dtype=np.float64)
    if box.shape != (2, 3) or not np.isfinite(box).all() or not np.all(box[1] > box[0]):
        raise ValueError("habitat.workspace_aabb must be [[x, y, z], [x, y, z]] with finite min < max")
    return box, dict(rule=DECLARED_RULE, declared_box=box.tolist())


def gs_workspace_aabb(xyz, opacity, navmesh_lo, navmesh_hi):
    """Apply rule gs_stage_workspace_v1; returns the (2, 3) box and a receipt."""
    lo = np.asarray(navmesh_lo, dtype=np.float64)
    hi = np.asarray(navmesh_hi, dtype=np.float64)
    if lo.shape != (3,) or hi.shape != (3,) or not np.all(hi >= lo):
        raise ValueError("navmesh bounds must be ordered 3-vectors")
    box = np.array([lo, hi])
    box[0, [0, 2]] -= XZ_MARGIN_M
    box[1, [0, 2]] += XZ_MARGIN_M
    box[0, 1] = lo[1] - FLOOR_MARGIN_M
    with np.errstate(over="ignore"):
        alpha = 1.0 / (1.0 + np.exp(-opacity))
    column = (np.isfinite(xyz).all(axis=1) & (alpha >= MIN_PEAK_ALPHA)
              & np.all((xyz[:, [0, 2]] >= box[0, [0, 2]]) & (xyz[:, [0, 2]] <= box[1, [0, 2]]), axis=1)
              & (xyz[:, 1] >= box[0, 1]))
    floor_top = hi[1] + FLOOR_MARGIN_M
    ceiling = float(np.percentile(xyz[column, 1], CEILING_QUANTILE)) if column.any() else floor_top
    box[1, 1] = max(floor_top, ceiling + CEILING_MARGIN_M)
    receipt = dict(rule=RULE, navmesh_bounds=[lo.tolist(), hi.tolist()], splats_in_column=int(column.sum()),
                   ceiling_quantile_height_m=ceiling, xz_margin_m=XZ_MARGIN_M, floor_margin_m=FLOOR_MARGIN_M,
                   ceiling_quantile=CEILING_QUANTILE, ceiling_margin_m=CEILING_MARGIN_M,
                   min_peak_alpha=MIN_PEAK_ALPHA)
    return box, receipt
