"""Predeclared external avoidance metrics, computed identically for every method from GT and the platform ledger.

  python -m activebench.eval.avoidance [--out DIR] [--depth full|replay6|emulate6|auto] [--proxy-search GLOB ...]
                                       [--jobs N] EPISODE [EPISODE ...]
  python -m activebench.eval.avoidance --aggregate [--out DIR] [--coverage FILE ...] [--csv FILE]

EPISODE is a campaign cell's ``episode/`` directory (``<root>/cells/<key>/episode``, flight name
``<root name>__<key>``) or a local benchmark flight directory (``<flight>/episode.yaml`` + ``<flight>/episode/``,
flight name = the directory name; ``<flight>.commit.txt`` names the method commit when present).

Definitions (predeclared external avoidance metrics; fixed before
any of them was computed). Nothing here reads a method's internals: inputs are GT sensor frames and the platform's
own ledger and events.

1. Avoidance failure rate = refused proposals with a decision-time conflict whose obstacle was GT-visible / proposals
   the platform checked (``manifest.collision_proposals.proposals``).
   decision_time_conflict: static_collision or unknown_or_outside refusals always (scene geometry; unknown / outside
   the proxy kept as the class ``unknown_or_outside``); dynamic-only refusals only when the tested legs' swept body
   (the platform's capsule sweep, body radius + contact margin) meet the contact actor's body frozen at its position
   at submission (``start_time_s``; humans their declared radius / height box, rigid distractors their asset box; no
   motion padding). Contacts that arise only because the actor moves later are excluded. Operational refusals and
   the takeoff ladder are their own classes and never conflicts.
   gt_visible: the conflicting obstacle visible in >= 2 GT frames within the 3 s before submission. Static: the
   contact voxel centre in view (camera z 0.1-6 m, inside the image) with the GT depth at its pixel within 0.15 m of
   its range. Actor: its mask modality within a window around its projected body axis, with GT depth there within
   max(0.6, r + 0.2) m of the axis range. Reported on full-resolution depth (``gt_visible``) and on depth[::6, ::6]
   (``gt_visible_s6``, the nearest stride sample) side by side.
2. Visible-contact rate = contact episodes (runtime-events ``collision_contact`` onsets of one obstacle merged when
   < 1 s apart) whose obstacle was GT-visible in the 3 s before the onset, per 300 s of flight (flight time = the
   last GT sensor frame).

Per refused proposal the platform legs are rebuilt offline from the action row (anchor-resolved waypoints, the
tested start pose of the ledger, leg duration = max(method time, embodiment travel time, minimum action time)) and
replayed through the platform collider (static sweeps per geometric leg, dynamic hierarchy over control-tick leaves,
0.25 s admission window): the first static / dynamic contact names the obstacle; ``replay_matches_platform`` records
whether the replayed flags equal the platform's.

Under ``collision_response: lookahead_stop_v1`` nothing is refused at admission; a look-ahead stop is a late, partial
refusal (the safe part runs, the rest is cancelled). Its successor of metric 1 is a diagnostic,
not a ranking metric: the safety layer keeps every method flyable (stopped before contact, the method replans); it
does not test avoidance. Frozen as ``stop_rule`` ``route_conflict_v1`` (49 development stops: 28 of 36 decided
agree with a human reviewer); results of different stop rules are never pooled.

3. Avoidable stops, one rule for whatever is in the scene (static geometry, people, moving objects).
   One row per ``lookahead_stop`` event; the stop is avoidable when the stopped command's path as issued
   (the vehicle's position at ``command_started`` execution_time_s, then its move_to target / trajectory waypoints)
   passes within the body clearance (body radius + contact margin) of geometry the camera saw before the command:
   GT depth back-projected from >= 2 GT frames of the 3 s before the command start, scene pixels from all of them,
   actor pixels (the ``distractor`` mask: every actor) only from the last 0.5 s (a moving thing counts where it was
   last seen). Being in view is not enough: the commanded route has to run into it. The test needs no collision proxy,
   so the proxy's thickness and floaters do not count against the method. A stop is a repeat when the same obstacle
   the platform named (same actor; contact voxel centres within 0.5 m) stopped the vehicle in the 30 s before, else
   first. Reported per flight and pooled: avoidable stops (all obstacles; static / dynamic as a breakdown) and first
   / repeat, per started motion command (trajectory + move_to, activebench.action_counts) and per 100 m of executed
   path (manifest clock path_length_m); avoidable stops in d0 should approach 0. Diagnostics: gt_visible, the obstacle
   the platform named seen before the command (static: occupied proxy cells within 0.3 m of the body at the
   predicted contact; actor: any part of its projected body under the actor mask), and the metric-1 point rules
   (contact voxel centre; actor axis windows). Metric 2 (visible contacts per 300 s) applies unchanged; contact
   episodes during a command are counted separately (``commanded``: moving or turning, else hovering).

Depth modes: ``full`` reads stream/depth_*.npy; trimmed campaign roots (activebench.trim, replay_depth_stride6_v1)
keep replay_depth.npy = depth[::6, ::6] of every replay frame: ``replay6`` reads that store (frames outside it, e.g.
action-arrival captures, from their kept full-resolution files at the same stride), ``emulate6`` builds the same
samples from the full-resolution files (validates the trimmed path locally). Both feed every test a nearest-
neighbour upsampled frame, pixel (u, v) -> d6[v // 6, u // 6]. ``auto`` = full when every GT frame's depth file
exists, else replay6 (the research script tested only the first frame's file; a trimmed root whose first GT frame
kept its file would then fail on the removed ones).

Inputs read per episode: ``../episode.yaml`` (collision_config proxy path + sha256 + body radius / margin, humans,
distractors, motion, realtime.control_hz, minimum_action_time_s), ``manifest.json`` (collision_proposals ledger,
actions with envelope / raw_action, sensor_publications, clock), ``runtime-events.jsonl``
(collision_proposal_evaluated, collision_proposal_refused reasons, collision_contact), ``transforms_sensors.json``
(GT camera poses, intrinsics, depth and mask paths), the GT masks (stream/masks_*.npz) and depth (stream/depth_*.npy
or replay_depth.json + replay_depth.npy), the human recordings and the rigid distractors' render assets (GLB) named
by episode.yaml, and the collision proxy (``--proxy-search`` finds it by sha256 when the recorded path is missing).

Outputs: DIR/rows/<flight>.jsonl (one line per refused proposal), DIR/stops/<flight>.jsonl (one per look-ahead stop),
DIR/episodes/<flight>.jsonl (one per contact episode), DIR/flights/<flight>.json (per-flight counts); a flight that
cannot be evaluated writes DIR/errors/<flight>.json instead. ``--aggregate`` pools DIR/flights/*.json per method x
condition x collision response into a CSV (failure rate pooled = failures / checked proposals; visible stops pooled
per started motion command and per 100 m; visible contact episodes per 300 s of pooled flight time). Different
collision responses are different protocols and are never pooled together.

Provenance: packaged from the research script that first computed these metrics and the
platform replay it imported (only the parts
the external metrics read). The method-internal "perceived" split of the research script is not part of this tool.
Generalisations beyond the research script, inert on its 156 flights (validated bit for bit): move_to actions
replay their target leg and untimed waypoints their travel time (the platform's _commit semantics); refusals
reported only by command_completed events (queued baseline commands) are replayed like action_rejected ones;
embodiment rates, control rate and minimum action time come from the episode; ``auto`` checks every GT frame's
depth file; a dynamic refusal whose replay finds no dynamic contact is reported as ``replay_unresolved`` instead of
failing the flight.
"""

from __future__ import annotations

import argparse
import collections
import csv
import functools
import glob
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from activebench.api import AgentAction, resolve_action_frame
from activebench.collision import OCCUPIED, FrozenVoxelCollider
from activebench.common.camera import CameraPose
from activebench.distractors import CircleOrbit, WaypointPatrol, make_trajectory
from activebench.humans import RecordedHumanTimeUnavailable, RecordedHumanTrajectory
from activebench.runner import SegmentPath
from activebench.runtime import relocated_asset_path

SCHEMA = 'activebench_avoidance_v1'
WINDOW_S = 3.                # GT-visibility window before a submission / an episode onset
MIN_FRAMES = 2               # GT frames in the window that must show the obstacle
VOX_TOL = .15                # static: GT depth within this of the voxel-centre range = the surface is seen
Z_RANGE = (.1, 6.)           # static: voxel centre in view at this camera depth
EPISODE_GAP_S = 1.           # collision_contact onsets of one obstacle closer than this are one episode
STRIDE = 6                   # trimmed roots keep depth[::6, ::6] (activebench.trim replay_depth_stride6_v1)
T0_S = .02                   # dynamic first contact at t <= this: the vehicle is already inside the actor box
ADMISSION_WINDOW_S = .25     # platform reject_whole_action_v1 admission uncertainty bound (collision_motion)
REPEAT_WINDOW_S = 30.        # lookahead_stop_v1: a stop on the obstacle of a stop this recent is a repeat
REPEAT_RADIUS_M = .5         # lookahead_stop_v1: static stops on contact voxels this close are the same obstacle
ZONE_RADIUS_M = .3           # lookahead_stop_v1: the contact zone, occupied proxy voxels this close to the body at contact
DYNAMIC_MASK = 'distractor'  # GT mask modality covering every actor (people and moving objects: human | object)
RECENT_S = .5                # lookahead_stop_v1: actor pixels count only from this last part of the window (frozen)
PATH_STEP_M = .02            # lookahead_stop_v1: sampling of the commanded path
CLEARANCE_REPORT_M = 1.      # lookahead_stop_v1: path-to-geometry distances reported up to clearance + this
LOOKAHEAD = 'lookahead_stop_v1'
STOP_RULE = 'route_conflict_v1'  # metric 3 as frozen 2026-11-08 (a130e545); a changed rule gets a new name
DEFAULT_CONTROL_HZ = 100
GL_CV = np.diag([1., -1., -1., 1.])
REPLAY_DEPTH_SCHEMA = 'activebench_replay_depth_v1'
COLLISION_CLASSES = ('static', 'unknown_or_outside', 'dynamic')
# Local benchmark flight names (ours_benchmark_20261107): <recipe>-<scene>-<cond>-300-<run>.
NAME = re.compile(r'^(?P<recipe>[A-Za-z0-9]+)-(?P<scene>apartment_1|interior_0007|interior_0044|mp3d_17DRP5sb8fy)'
                  r'-(?P<cond>d[0-9])-300-(?P<run>[0-9]{2})$')


def dumps(o):
    return json.dumps(o, default=lambda x: x.tolist() if hasattr(x, 'tolist') else
                      (float(x) if isinstance(x, (np.floating,)) else str(x)))


# ------------------------------------------------------------------------------------------------ GLB asset bounds
# Rigid distractors' local box = render-asset bounds x scale, as the research replay computed it with
# trimesh.load(glb, force='scene').bounds (glTF meshes load unprocessed: every POSITION vertex counts). Reimplemented
# on numpy with trimesh's node-matrix assembly (matrix, then @ T, @ R(quaternion), @ S) and its bounds_corners.
_GLB_JSON, _GLB_BIN = 0x4E4F534A, 0x004E4942


def _quaternion_matrix(wxyz):
    """trimesh.transformations.quaternion_matrix for one (w, x, y, z) quaternion."""
    q = np.array(wxyz, dtype=np.float64).reshape((-1, 4))
    n = np.dot(q * q, [1.0] * 4)
    identity = n < 8.881784197001252e-16
    q[~identity, :] *= np.sqrt(2.0 / n[~identity, None])
    q = q[:, None, :] * q[:, :, None]
    m = np.zeros((len(n), 4, 4))
    m[:, 0, 0] = 1.0 - q[:, 2, 2] - q[:, 3, 3]
    m[:, 0, 1] = q[:, 1, 2] - q[:, 3, 0]
    m[:, 0, 2] = q[:, 1, 3] + q[:, 2, 0]
    m[:, 1, 0] = q[:, 1, 2] + q[:, 3, 0]
    m[:, 1, 1] = 1.0 - q[:, 1, 1] - q[:, 3, 3]
    m[:, 1, 2] = q[:, 2, 3] - q[:, 1, 0]
    m[:, 2, 0] = q[:, 1, 3] - q[:, 2, 0]
    m[:, 2, 1] = q[:, 2, 3] + q[:, 1, 0]
    m[:, 2, 2] = 1.0 - q[:, 1, 1] - q[:, 2, 2]
    m[:, 3, 3] = 1.0
    m[identity] = np.eye(4)[None, ...]
    return m.squeeze()


def _node_matrix(node):
    matrix = (np.array(node['matrix'], dtype=np.float64).reshape((4, 4)).T if 'matrix' in node else np.eye(4))
    if 'translation' in node:
        t = np.eye(4)
        t[:3, 3] = node['translation'][:3]
        matrix = np.dot(matrix, t)
    if 'rotation' in node:
        matrix = np.dot(matrix, _quaternion_matrix(np.reshape(node['rotation'], 4)[[3, 0, 1, 2]]))
    if 'scale' in node:
        matrix = np.dot(matrix, np.diag(np.concatenate((node['scale'], [1.0]))))
    return matrix


@functools.lru_cache(maxsize=32)
def glb_bounds(path):
    """(2, 3) world bounds of every mesh vertex of a binary glTF 2.0 scene under its node transforms."""
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from('<4sII', data, 0)
    if magic != b'glTF' or version != 2:
        raise ValueError('%s is not a binary glTF 2.0 file' % path)
    header = binary = None
    offset = 12
    while offset + 8 <= min(length, len(data)):
        size, kind = struct.unpack_from('<II', data, offset)
        chunk = data[offset + 8:offset + 8 + size]
        if kind == _GLB_JSON and header is None:
            header = json.loads(chunk)
        elif kind == _GLB_BIN and binary is None:
            binary = chunk
        offset += 8 + size
    if header is None:
        raise ValueError('%s has no JSON chunk' % path)

    def positions(index):
        acc = header['accessors'][index]
        if 'sparse' in acc or acc.get('type') != 'VEC3' or acc.get('componentType') != 5126 or acc.get('normalized'):
            raise ValueError('%s: unsupported POSITION accessor %d' % (path, index))
        view = header['bufferViews'][acc['bufferView']]
        if binary is None or view.get('buffer', 0) != 0 or 'uri' in header['buffers'][view.get('buffer', 0)]:
            raise ValueError('%s: POSITION data outside the GLB binary chunk' % path)
        start = view.get('byteOffset', 0) + acc.get('byteOffset', 0)
        count = int(acc['count'])
        stride = int(view.get('byteStride') or 12)
        array = np.ndarray((count, 3), dtype='<f4', buffer=binary, offset=start, strides=(stride, 4))
        return np.asarray(array, dtype=np.float64)

    meshes = []
    for mesh in header.get('meshes', []):
        prims = []
        for prim in mesh['primitives']:
            if prim.get('extensions'):
                raise ValueError('%s: primitive extensions (e.g. Draco) are not supported' % path)
            if 'POSITION' in prim.get('attributes', {}):
                prims.append(positions(prim['attributes']['POSITION']))
        meshes.append(prims)
    nodes = header.get('nodes', [])
    scenes = header.get('scenes') or []
    roots = scenes[header.get('scene', 0)].get('nodes', []) if scenes else []
    corners = []
    queue = [(None, r) for r in roots]          # (parent, child) edges, as trimesh's loader walks them
    world_of, consumed = {}, set()
    while queue:
        edge = queue.pop()
        if edge in consumed:
            continue
        consumed.add(edge)
        parent, index = edge
        node = nodes[index]
        local = _node_matrix(node)
        world = local if parent is None else np.dot(world_of[parent], local)
        world_of[index] = world
        queue.extend((index, c) for c in node.get('children', []))
        if 'mesh' in node:
            for points in meshes[node['mesh']]:
                if len(points) == 0:
                    continue
                dot = np.dot(world[:3, :3], points.T)
                corners.append(np.array([dot.min(axis=1) + world[:3, 3], dot.max(axis=1) + world[:3, 3]]))
    if not corners:
        raise ValueError('%s has no mesh vertices' % path)
    stacked = np.vstack(corners)
    return np.array([stacked.min(axis=0), stacked.max(axis=0)])


def render_asset_path(object_template):
    """The GLB render asset an object_config.json names (activebench.replay.resolve_render_asset semantics)."""
    template = relocated_asset_path(object_template)
    asset = json.loads(template.read_text())['render_asset']
    path = (template.parent / asset).resolve()
    if not path.is_file():
        raise FileNotFoundError('render asset %s of %s is missing' % (path, object_template))
    return path


# ------------------------------------------------------------------------------------------------ GT sensors
class ReplayDepthStore:
    """Read-only replay_depth.json + replay_depth.npy of a trimmed episode (the activebench.replay_depth layout;
    vendored because that module is newer than the 29b47ac2 / efc87d25 run checkouts)."""

    def __init__(self, episode):
        index = json.loads((Path(episode) / 'replay_depth.json').read_text())
        if index.get('schema') != REPLAY_DEPTH_SCHEMA:
            raise ValueError('unsupported replay depth schema: %r' % index.get('schema'))
        self.stride = int(index['stride'])
        self.array = np.load(Path(episode) / index['store'], mmap_mode='r')
        if list(self.array.shape) != list(index['shape']):
            raise ValueError('replay depth store shape %s does not match its index' % (self.array.shape,))
        self.rows = {n: i for i, n in enumerate(index['frames'])}

    def get(self, name):
        return np.asarray(self.array[self.rows[name]])


def upsample(d6, stride, h, w):
    """Nearest-neighbour full-resolution frame of depth[::stride, ::stride]: pixel (u, v) -> d6[v // s, u // s]."""
    return np.repeat(np.repeat(d6, stride, 0), stride, 1)[:h, :w]


class GTSensors:
    """All evaluator sensor frames (transforms_sensors.json): OpenGL c2w -> OpenCV c2w, GT depth / mask paths."""

    def __init__(self, episode, depth_mode='full'):
        self.episode = Path(episode)
        d = json.loads((self.episode / 'transforms_sensors.json').read_text())
        fr = sorted(d['frames'], key=lambda f: f['time'])
        self.T = np.array([f['time'] for f in fr])
        self.M = np.array([np.asarray(f['transform_matrix'], float) for f in fr])
        self.Mcv = self.M @ GL_CV
        self.P = self.M[:, :3, 3]
        self.depth_paths = [f['depth_path'] for f in fr]
        self.mask_paths = [f['mask_storage']['path'] for f in fr]
        self.K = (float(d['fl_x']), float(d['fl_y']), float(d['cx']), float(d['cy']))
        self.w, self.h = int(d['w']), int(d['h'])
        self._depth = {}
        self._mask = {}
        if depth_mode == 'auto':
            depth_mode = 'full' if all((self.episode / p).exists() for p in self.depth_paths) else 'replay6'
        if depth_mode not in ('full', 'replay6', 'emulate6'):
            raise ValueError('unknown depth mode %r' % depth_mode)
        self.depth_mode = depth_mode
        self.store = ReplayDepthStore(self.episode) if depth_mode == 'replay6' else None
        self.depth_sources = collections.defaultdict(set)

    def index_at(self, t):
        """Index of the newest frame at or before t."""
        return int(max(np.searchsorted(self.T, t, side='right') - 1, 0))

    def depth(self, i):
        if i not in self._depth:
            if len(self._depth) > 400:
                self._depth.clear()
            name = self.depth_paths[i]
            if self.depth_mode == 'full':
                self._depth[i] = np.load(self.episode / name)
                self.depth_sources['full'].add(i)
            else:
                if self.store is not None and name in self.store.rows:
                    d6, st = self.store.get(name), self.store.stride
                    self.depth_sources['store'].add(i)
                else:
                    st = self.store.stride if self.store is not None else STRIDE
                    d6 = np.load(self.episode / name)[::st, ::st]
                    self.depth_sources['file_strided'].add(i)
                self._depth[i] = upsample(d6, st, self.h, self.w)
        return self._depth[i]

    def mask(self, i, modality):
        key = (i, modality)
        if key not in self._mask:
            if len(self._mask) > 800:
                self._mask.clear()
            z = np.load(self.episode / self.mask_paths[i])
            self._mask[key] = z[modality]
        return self._mask[key]

    def project(self, i, point):
        """Camera-z and pixel (u, v) of a world point in frame i; None when behind the camera."""
        w2c = np.linalg.inv(self.Mcv[i])
        pc = w2c[:3, :3] @ np.asarray(point, float) + w2c[:3, 3]
        if pc[2] <= .05:
            return None
        fx, fy, cx, cy = self.K
        return float(pc[2]), float(fx * pc[0] / pc[2] + cx), float(fy * pc[1] / pc[2] + cy)


# ------------------------------------------------------------------------------------------------ actors
class Actors:
    """Dynamic obstacles of an episode as sim.collision_obstacles builds them (humans exactly: declared body box over
    the recording knots; rigid distractors approximately: render-asset bounds x scale stand in for obj.aabb)."""

    def __init__(self, ep):
        self.humans = []
        for h in ep.get('humans') or []:
            traj = RecordedHumanTrajectory(h['trajectory'])
            grounded = h.get('grounding') is not None
            scale = float(h.get('uniform_scale', 1.) or 1.)
            floor_delta = (float(h.get('root_height', .9)) - .9 * scale) if grounded else 0.
            self.humans.append(dict(name=h['name'], traj=traj, radius=float(h['body_radius']),
                                    height=float(h['body_height']), floor_delta=floor_delta))
        self.rigid = []
        seed = int(ep.get('trajectory_seed', 0))
        for index, d in enumerate(ep.get('distractors') or []):
            traj = make_trajectory(d['trajectory'], seed=seed + index)
            asset = render_asset_path(d['object_template'])
            local = glb_bounds(str(asset)) * float(d.get('scale') or 1.)
            if isinstance(traj, WaypointPatrol):
                speed = float(traj.speed)
            elif isinstance(traj, CircleOrbit):
                speed = abs(float(traj.angular_speed)) * float(traj.radius)
            else:
                raise ValueError('unsupported rigid trajectory')
            self.rigid.append(dict(name=d['name'], traj=traj, local=local, speed=speed, asset=asset.stem))

    def human_pos(self, k, t):
        return np.asarray(self.humans[k]['traj'].pose_at(t)[0], float)

    def rigid_pos(self, k, t):
        p, yaw = self.rigid[k]['traj'].pose_at(t)
        return np.asarray(p, float), float(yaw)

    def obstacles(self, start_s, end_s):
        """sim.collision_obstacles over [start_s, end_s] (raises RecordedHumanTimeUnavailable past the recording)."""
        result = []
        dt = float(end_s - start_s)
        for k, r in enumerate(self.rigid):
            traj = r['traj']; local = r['local']; speed = r['speed']
            a, yaw_a = traj.pose_at(start_s); b, yaw_b = traj.pose_at(end_s)
            a, b = np.asarray(a, float), np.asarray(b, float)
            corners = np.asarray([[local[x, 0], local[y, 1], local[z, 2]] for x in (0, 1) for y in (0, 1) for z in (0, 1)])

            def world_bounds(position, yaw):
                c, v = np.cos(yaw), np.sin(yaw)
                rot = np.asarray([[c, 0., v], [0., 1., 0.], [-v, 0., c]])
                pts = corners @ rot.T + position
                return np.stack([pts.min(0), pts.max(0)])
            padding = speed * dt / 2.
            eb = [world_bounds(a, yaw_a), world_bounds(b, yaw_b)]
            straight = False
            if isinstance(traj, WaypointPatrol) and dt > 0:
                length = traj._path_length
                period = length if traj.mode == 'loop' else 2. * length
                offsets = traj._cum
                if traj.mode == 'pingpong':
                    offsets = np.concatenate([offsets, 2. * length - offsets])
                d0, d1 = (start_s + traj.phase) * speed, (end_s + traj.phase) * speed
                internal = any(off + (np.floor((d0 - off) / period) + 1.) * period < d1 for off in offsets)
                tol = 32 * np.finfo(float).eps * max(1., np.linalg.norm(a), np.linalg.norm(b), speed * dt)
                straight = (not internal and abs(float(np.linalg.norm(b - a)) - speed * dt) <= tol)
            if dt == 0:
                lo, hi = eb[0] - a
            elif straight:
                oa, ob = eb[0] - a, eb[1] - b
                lo, hi = np.minimum(oa[0], ob[0]), np.maximum(oa[1], ob[1])
            elif traj.face_motion:
                rad = float(np.linalg.norm(corners, axis=1).max())
                lo, hi = np.full(3, -rad), np.full(3, rad)
            else:
                lo, hi = local
            result.append(dict(id='rigid:' + r['name'], bounds_start=[(a + lo - padding).tolist(), (a + hi + padding).tolist()],
                               bounds_end=[(b + lo - padding).tolist(), (b + hi + padding).tolist()]))
        for h in self.humans:
            traj = h['traj']
            times, positions = traj.data[:2]
            a, _ = traj.pose_at(start_s); b, _ = traj.pose_at(end_s)
            interior = positions[(times > start_s) & (times < end_s), traj.index]
            pts = np.vstack([a, interior, b])
            r, hh, fd = h['radius'], h['height'], h['floor_delta']
            bounds = [(pts.min(0) + [-r, fd, -r]).tolist(), (pts.max(0) + [r, hh + fd, r]).tolist()]
            result.append(dict(id='human:' + h['name'], bounds_start=bounds, bounds_end=[list(bounds[0]), list(bounds[1])]))
        return result


# ------------------------------------------------------------------------------------------------ flight inputs
_PROXY_INDEX = {}


def find_proxy(sha256, patterns):
    """A collision proxy file with this sha256 among the --proxy-search globs (hashes cached per process)."""
    for pattern in patterns:
        for f in sorted(glob.glob(pattern)):
            if f not in _PROXY_INDEX:
                digest = hashlib.sha256()
                with open(f, 'rb') as stream:
                    for block in iter(lambda: stream.read(1 << 20), b''):
                        digest.update(block)
                _PROXY_INDEX[f] = digest.hexdigest()
            if _PROXY_INDEX[f] == sha256:
                return f
    return None


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def resolve_paths(path):
    """(run dir holding episode.yaml, episode dir) of an EPISODE argument."""
    path = Path(os.path.abspath(path))
    if (path / 'manifest.json').is_file() and (path.parent / 'episode.yaml').is_file():
        return path.parent, path
    if (path / 'episode' / 'manifest.json').is_file() and (path / 'episode.yaml').is_file():
        return path, path / 'episode'
    raise ValueError('%s is neither an episode/ directory next to episode.yaml nor a flight directory' % path)


def flight_identity(run_dir, ep):
    """Unique flight name and its grouping fields (method, scene, cond, run)."""
    run_dir = Path(run_dir)
    if run_dir.parent.name == 'cells':
        root, key = run_dir.parent.parent, run_dir.name
        cell = {}
        if (run_dir / 'benchmark-run.json').is_file():
            cell = json.loads((run_dir / 'benchmark-run.json').read_text())
        scene_cell, alias = cell.get('scene_cell'), cell.get('alias')
        if not scene_cell or not alias:
            parts = key.split('__')
            if len(parts) < 4:
                raise ValueError('campaign cell key %r is not <scene>__<cond>__s<seed>__<method>' % key)
            scene_cell, alias = '__'.join(parts[:-1]), parts[-1]
        scene, cond, seed = scene_cell.rsplit('__', 2)
        return root.name + '__' + key, dict(layout='campaign', root=str(root), cell=key, method=alias, version=alias,
                                            scene=scene, cond=cond, run=seed)
    name = run_dir.name
    m = NAME.match(name)
    commit_file = run_dir.parent / (name + '.commit.txt')
    commit = commit_file.read_text().split()[0][:8] if commit_file.is_file() else None
    if m:
        version = m['recipe'] + ('@' + commit if commit else '')
        return name, dict(layout='flight', method=version, version=version, scene=m['scene'], cond=m['cond'], run=m['run'])
    camp = ep.get('campaign') or {}
    version = name + ('@' + commit if commit else '')
    return name, dict(layout='flight', method=version, version=version, scene=camp.get('scene'),
                      cond=camp.get('difficulty'), run=None)


class Flight:
    """One episode's platform ledger, events, collider, GT sensors and actors."""

    def __init__(self, path, depth_mode='full', proxy_search=()):
        self.run, self.episode = resolve_paths(path)
        self.ep = yaml.safe_load((self.run / 'episode.yaml').read_text())
        self.name, self.identity = flight_identity(self.run, self.ep)
        cfg = self.ep['episode']
        self.response = cfg.get('collision_response', 'prefix_cutoff_v1')
        cc = cfg['collision_config']
        proxy = cc['proxy_path']
        if not os.path.exists(proxy) and proxy_search:
            proxy = find_proxy(cc['proxy_sha256'], proxy_search) or proxy
        self.proxy = dict(recorded=cc['proxy_path'], used=str(proxy), sha256=cc['proxy_sha256'])
        self.collider = FrozenVoxelCollider.load(proxy, cc['proxy_sha256'], body_radius=cc['body_radius_m'],
                                                 margin=cc['contact_margin_m'])
        motion = self.ep.get('motion') or {}
        self.speed = float(motion.get('speed', .5))
        self.yaw_rate = math.radians(float(motion.get('yaw_rate_deg', 60.)))
        self.pitch_rate = math.radians(float(motion.get('pitch_rate_deg', 60.)))
        self.min_action_s = float(cfg.get('minimum_action_time_s', .05))
        self.control_hz = float((cfg.get('realtime') or {}).get('control_hz', DEFAULT_CONTROL_HZ))
        with open(self.episode / 'runtime-events.jsonl') as stream:
            self.events = [json.loads(line) for line in stream if line.strip()]
        self.manifest = json.loads((self.episode / 'manifest.json').read_text())
        self.actions = {r['request_id']: r for r in self.manifest['actions']}
        self.sensors = self.manifest['sensor_publications']
        self.gt = GTSensors(self.episode, depth_mode)
        clock = self.manifest['clock']
        self.deadline_s = float(clock['deadline_monotonic_s'] - clock['epoch_monotonic_s'])
        self.evaluated = {}
        for e in self.events:
            if e['type'] == 'collision_proposal_evaluated' and '#' not in e['command_id']:
                self.evaluated[e['command_id']] = e
        self.actors = Actors(self.ep)

    def refusals(self):
        """(request id, command id) of every decision refused with reason collision_proposal_refused, in decision
        order: action_rejected events name the request (decision-N -> command-N); command_completed events of a
        refused queued command name only the command (its request from the action envelope)."""
        by_command = {}
        for e in self.events:
            if e.get('reason') != 'collision_proposal_refused':
                continue
            if 'request_id' in e:
                by_command.setdefault('command-' + e['request_id'].split('-')[1], e['request_id'])
            elif e.get('command_id') and '#' not in e['command_id']:
                by_command.setdefault(e['command_id'], None)
        envelope = {(r.get('envelope') or {}).get('command_id'): rid for rid, r in self.actions.items()}
        out = [(rid or envelope.get(cid) or 'decision-' + cid.split('-')[1], cid) for cid, rid in by_command.items()]
        return sorted(out, key=lambda x: int(x[1].split('-')[1]))

    def sensor_pose(self, anchor_id):
        n = int(anchor_id.split('-')[1])
        sp = (self.sensors[n] if n < len(self.sensors) and self.sensors[n]['index'] == n
              else next(s for s in self.sensors if s['index'] == n))
        return sp, CameraPose.from_xyz_yaw_pitch(sp['pose'][:3], yaw=sp['pose'][3], pitch=sp['pose'][4])

    def travel_time(self, length, a, b):
        return max(length / self.speed, abs(_wrap(b.yaw - a.yaw)) / self.yaw_rate, abs(b.pitch - a.pitch) / self.pitch_rate)

    def legs(self, request_id, evaluated):
        """The platform legs of a refused action, rebuilt as realtime_runner._commit does from the tested start
        pose: move_to -> its target, trajectory -> its waypoints; duration max(method time, travel time, minimum)."""
        row = self.actions.get(request_id)
        if row is None or not row.get('envelope'):
            return None, None, None
        action = AgentAction.from_dict(row['raw_action'])
        anchor_id = row['envelope']['controller_anchor_id']
        sp = anchor = None
        if action.frame != 'world' or (isinstance(anchor_id, str) and anchor_id.startswith('sensor-')):
            sp, anchor = self.sensor_pose(anchor_id)
        action = resolve_action_frame(action, anchor)
        p = evaluated['tested_start_pose']
        start = CameraPose.from_xyz_yaw_pitch(p[:3], yaw=p[3], pitch=p[4])
        targets = [action.target] if action.kind == 'move_to' else list(action.waypoints)
        legs, pose = [], start
        for i, tgt in enumerate(targets):
            path = SegmentPath(pose, tgt)
            dur = self.travel_time(path.length, pose, tgt)
            if action.times is not None:
                dur = max(action.times[i] - (action.times[i - 1] if i else 0.), dur)
            legs.append((path, max(dur, self.min_action_s)))
            pose = tgt
        return legs, row, dict(anchor_id=anchor_id, anchor_time_s=None if sp is None else sp['time'], start=start)


# ------------------------------------------------------------------------------------------------ platform replay
def replay_proposal(run, legs, origin_s):
    """preflight_proposal offline: static sweeps per geometric leg, dynamic hierarchy over control-tick leaves.
    Returns flags, first static contact, first dynamic contact (leaf interval), operations."""
    col = run.collider
    latest_start = min(origin_s + ADMISSION_WINDOW_S, run.deadline_s)
    slack = max(0., latest_start - origin_s)
    cursor = origin_s
    flags = dict(static_collision=False, dynamic_collision=False, unknown_or_outside=False)
    ops = collections.Counter()
    static_hit = dynamic_hit = unavailable = None
    t_leg0 = 0.
    for li, (path, duration) in enumerate(legs):
        turns = {0., float(duration)}
        if hasattr(path, '_cum') and path.length > 0:
            turns.update(float(v / path.length * duration) for v in path._cum)
        turns = sorted(turns)
        for left, right in zip(turns, turns[1:]):
            r = col.sweep(path.pose_at(left / duration).position, path.pose_at(right / duration).position, classify=True)
            ops['static_sweeps'] += 1
            flags['static_collision'] |= r['static_collision']
            flags['unknown_or_outside'] |= r['unknown_or_outside']
            if static_hit is None and r['blocked'] and r['kind'] in ('static_occupied', 'unknown', 'outside'):
                static_hit = dict(leg=li, t=t_leg0 + left + r['contact_fraction'] * (right - left),
                                  point=np.asarray(r['collision_point']), kind=r['kind'],
                                  voxel=None if r['obstacle_id'] is None else
                                  [int(v) for v in r['obstacle_id'].split(':')[1].split(',')])
        if not flags['dynamic_collision'] and unavailable is None:
            boundaries = set(turns)
            boundaries.update(tick / run.control_hz for tick in range(1, math.ceil(duration * run.control_hz)))
            boundaries = sorted(boundaries)
            for left, right in zip(turns, turns[1:]):
                first, last = boundaries.index(left), boundaries.index(right)
                try:
                    hit = _dynamic_interval(run, path, duration, cursor, slack, boundaries, first, last, ops)
                except RecordedHumanTimeUnavailable as error:
                    unavailable = dict(status='unavailable', requested_interval_s=[cursor + left, cursor + right + slack],
                                       requested_time_s=error.requested_time_s, recording_end_s=error.recording_end_s)
                    break
                if hit is not None:
                    flags['dynamic_collision'] = True
                    hit['leg'] = li
                    hit['t'] = t_leg0 + hit['left'] + hit['fraction'] * (hit['right'] - hit['left'])
                    dynamic_hit = hit
                    break
        cursor += duration
        t_leg0 += duration
    return dict(flags=flags, static=static_hit, dynamic=dynamic_hit, unavailable=unavailable, ops=dict(ops),
                nominal_s=cursor - origin_s, slack_s=slack)


def _dynamic_interval(run, path, duration, cursor, slack, boundaries, first, last, ops):
    left, right = boundaries[first], boundaries[last]
    obstacles = []
    ops['dynamic_queries'] += 1
    for ob in run.actors.obstacles(cursor + left, cursor + right + slack):
        a, b = np.asarray(ob['bounds_start']), np.asarray(ob['bounds_end'])
        bounds = np.stack((np.minimum(a[0], b[0]), np.maximum(a[1], b[1]))).tolist()
        obstacles.append(dict(id=ob['id'], bounds_start=bounds, bounds_end=bounds))
    if not obstacles:
        return None
    ops['dynamic_sweeps'] += 1
    r = run.collider.sweep(path.pose_at(left / duration).position, path.pose_at(right / duration).position,
                           dynamic_obstacles=obstacles, include_static=False, classify=True)
    if not r['dynamic_collision']:
        return None
    if last - first == 1:
        return dict(left=left, right=right, fraction=float(r['contact_fraction']), actor=r['obstacle_id'],
                    point=np.asarray(r['collision_point']), interval_abs=[cursor + left, cursor + right + slack])
    ops['refined_intervals'] += 1
    middle = (first + last) // 2
    hit = _dynamic_interval(run, path, duration, cursor, slack, boundaries, first, middle, ops)
    if hit is not None:
        return hit
    return _dynamic_interval(run, path, duration, cursor, slack, boundaries, middle, last, ops)


def voxel_centre(collider, voxel):
    return collider.origin + (np.asarray(voxel) + .5) * collider.voxel_size


def replay_refusals(run):
    """Per refused action decision (runtime events): the replay's first static / dynamic contact, keyed by command."""
    out = {}
    for rid, cid in run.refusals():
        ev = run.evaluated.get(cid)
        if ev is None or ev['proposal_kind'] != 'action':
            continue
        rec = dict(request_id=rid, command=cid, start_s=ev['start_time_s'])
        out[cid] = rec
        legs, row, meta = run.legs(rid, ev)
        if legs is None:
            rec['note'] = 'no action row / envelope'
            continue
        moving = bool(legs)
        if not legs:
            # a stationary proposal (hover / capture only): preflight tests one zero-length leg over the dwell
            legs = [(SegmentPath(meta['start'], meta['start']), float(ev['nominal_duration_s']))]
        rp = replay_proposal(run, legs, ev['start_time_s'])
        rec['replay_matches_platform'] = (rp['flags']['static_collision'] == bool(ev['static_collision']) and
                                          rp['flags']['dynamic_collision'] == bool(ev['dynamic_collision']))
        sh, dh = rp['static'], rp['dynamic']
        if sh is not None:
            sc = rec['static_contact'] = dict(leg=sh['leg'], t=float(sh['t']), kind=sh['kind'])
            if sh['kind'] == 'static_occupied':
                sc['voxel'] = sh['voxel']
                sc['voxel_centre'] = voxel_centre(run.collider, sh['voxel']).round(4).tolist()
        if dh is not None:
            rec['dynamic_contact'] = dict(t=float(dh['t']), actor=dh['actor'])
        cands = ([(rec['static_contact']['t'], 'static')] if 'static_contact' in rec else []) + \
                ([(rec['dynamic_contact']['t'], 'dynamic')] if 'dynamic_contact' in rec else [])
        if cands:
            t_first, which = min(cands)
            rec['first_contact_t'] = float(t_first)
            rec['first_contact_kind'] = which
        # An unknown proxy voxel first on a moving proposal keeps its centre (static-first unknown contacts only).
        if (sh is not None and sh['kind'] == 'unknown' and rec.get('first_contact_kind') == 'static' and moving
                and sh['voxel'] is not None):
            rec['static_contact']['unknown_voxel_centre'] = voxel_centre(run.collider, sh['voxel']).round(4).tolist()
    return out


# ------------------------------------------------------------------------------------------------ visibility
def depth_at(gt, i, us, vs, stride):
    """GT depth at full-resolution pixels; stride > 1 reads depth[::stride, ::stride] at the nearest stride pixel."""
    d = gt.depth(i)
    if stride == 1:
        return d[vs, us]
    d6 = d[::stride, ::stride]
    r = np.clip(np.rint(np.asarray(vs) / stride).astype(int), 0, d6.shape[0] - 1)
    c = np.clip(np.rint(np.asarray(us) / stride).astype(int), 0, d6.shape[1] - 1)
    return d6[r, c]


def frames_before(gt, t, window=WINDOW_S):
    """GT frame indices with t - window <= time <= t, newest first."""
    i = gt.index_at(t)
    out = []
    while i >= 0 and t - gt.T[i] <= window:
        if gt.T[i] <= t + 1e-9:
            out.append(i)
        i -= 1
    return out


def gt_visible(frames):
    return frames >= MIN_FRAMES


def static_visible(run, vc, t, strides=(1, STRIDE)):
    """Seen-frame counts of a GT point (voxel centre) in the WINDOW_S before t, per stride; frames in view."""
    gt = run.gt
    fx, fy, cx, cy = gt.K
    seen = {s: 0 for s in strides}
    fov = 0
    for i in frames_before(gt, t):
        w2c = np.linalg.inv(gt.Mcv[i])
        pc = w2c[:3, :3] @ vc + w2c[:3, 3]
        z = pc[2]
        if not (Z_RANGE[0] < z < Z_RANGE[1]):
            continue
        u = fx * pc[0] / z + cx
        v = fy * pc[1] / z + cy
        if not (0 <= u < gt.w and 0 <= v < gt.h):
            continue
        fov += 1
        for s in strides:
            d = float(depth_at(gt, i, np.array([int(u)]), np.array([int(v)]), s)[0])
            if abs(d - z) < VOX_TOL:
                seen[s] += 1
    return dict(fov=fov, **{'seen_s%d' % s: n for s, n in seen.items()})


def static_zone_visible(run, centre, t, strides=(1, STRIDE)):
    """lookahead_stop_v1 static rule (contact zone): GT frames in the WINDOW_S before t that see (GT depth within
    VOX_TOL of the range) at least one OCCUPIED proxy voxel within ZONE_RADIUS_M of `centre`, the body centre at the
    predicted contact. The contact voxel centre alone can lie off the rendered surface (the proxy's surface band,
    thin edges): the camera then sees through it although the obstacle's surface is in view (found in a review of 18
    such stops)."""
    collider, gt = run.collider, run.gt
    p = np.asarray(centre, float)
    lo = np.maximum(np.floor((p - ZONE_RADIUS_M - collider.origin) / collider.voxel_size).astype(int), 0)
    hi = np.minimum(np.ceil((p + ZONE_RADIUS_M - collider.origin) / collider.voxel_size).astype(int) + 1,
                    collider.states.shape)
    cells = np.argwhere(collider.states[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == OCCUPIED) + lo
    centres = collider.origin + (cells + .5) * collider.voxel_size
    centres = centres[np.linalg.norm(centres - p, axis=1) <= ZONE_RADIUS_M + 1e-9]
    fx, fy, cx, cy = gt.K
    seen, fov = {s: 0 for s in strides}, 0
    for i in frames_before(gt, t):
        if not len(centres):
            break
        w2c = np.linalg.inv(gt.Mcv[i])
        pc = centres @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        ok = (Z_RANGE[0] < z) & (z < Z_RANGE[1])
        if not ok.any():
            continue
        u = fx * pc[ok, 0] / z[ok] + cx
        v = fy * pc[ok, 1] / z[ok] + cy
        inside = (0 <= u) & (u < gt.w) & (0 <= v) & (v < gt.h)
        if not inside.any():
            continue
        fov += 1
        for s in strides:
            d = depth_at(gt, i, u[inside].astype(int), v[inside].astype(int), s)
            seen[s] += bool(np.any(np.abs(d - z[ok][inside]) < VOX_TOL))
    return dict(zone_voxels=int(len(centres)), fov=fov, **{'seen_s%d' % s: n for s, n in seen.items()})


def actor_zone_visible(run, actor_id, t, strides=(1, STRIDE)):
    """lookahead_stop_v1 actor rule, the same for people and moving objects: GT frames in the WINDOW_S before t in
    which some pixel of the actor's projected body (its axis points widened by its body radius, clipped to the image,
    so an actor partly in view counts) carries the dynamic-actor mask (DYNAMIC_MASK: every actor) and GT depth within
    max(0.6, r + 0.2) m of the actor's range (the metric-1 tolerance). The metric-1 actor rule samples only windows
    around the projected axis and misses actors whose axis is outside the image."""
    kind, k = actor_index(run, actor_id)
    gt = run.gt
    fx, fy, cx, cy = gt.K
    seen, fov = {s: 0 for s in strides}, 0
    for i in frames_before(gt, t):
        try:
            pts, rad, _ = actor_points(run, kind, k, float(gt.T[i]))
        except Exception:
            continue
        w2c = np.linalg.inv(gt.Mcv[i])
        pc = np.asarray(pts, float) @ w2c[:3, :3].T + w2c[:3, 3]
        pc = pc[pc[:, 2] > .05]
        if not len(pc):
            continue
        z = pc[:, 2]
        u, v = fx * pc[:, 0] / z + cx, fy * pc[:, 1] / z + cy
        ru, rv = fx * rad / z, fy * rad / z
        u0, u1 = int(max(np.floor(np.min(u - ru)), 0)), int(min(np.ceil(np.max(u + ru)) + 1, gt.w))
        v0, v1 = int(max(np.floor(np.min(v - rv)), 0)), int(min(np.ceil(np.max(v + rv)) + 1, gt.h))
        if u0 >= u1 or v0 >= v1:
            continue
        fov += 1
        try:
            m = gt.mask(i, DYNAMIC_MASK)[v0:v1, u0:u1]
        except KeyError:
            continue
        if not m.any():
            continue
        vs, us = np.nonzero(m)
        tol = max(.6, rad + .2)
        for s in strides:
            d = depth_at(gt, i, us + u0, vs + v0, s)
            seen[s] += bool(np.any((d > z.min() - tol) & (d < z.max() + tol)))
    return dict(fov=fov, **{'seen_s%d' % s: n for s, n in seen.items()})


def actor_points(run, kind, k, t):
    if kind == 'human':
        h = run.actors.humans[k]
        base = run.actors.human_pos(k, t) + [0., h['floor_delta'], 0.]
        return [base + [0., f * h['height'], 0.] for f in (.1, .3, .5, .7, .9)], h['radius'], 'human'
    r = run.actors.rigid[k]
    p, yaw = run.actors.rigid_pos(k, t)
    c = (r['local'][0] + r['local'][1]) / 2.
    ext = (r['local'][1] - r['local'][0]) / 2.
    base = p + c
    return [base + [0., f * ext[1], 0.] for f in (-.8, -.4, 0., .4, .8)], float(max(ext[0], ext[2])), 'distractor'


def actor_visible(run, i, kind, k, strides=(1, STRIDE)):
    """Per stride: the actor's mask modality within a window around its projected body axis with GT depth at its
    range; plus a mask-only test (no depth). Returns (in_fov, {stride: visible}, mask_only)."""
    gt = run.gt
    t = gt.T[i]
    try:
        pts, rad, modality = actor_points(run, kind, k, t)
    except Exception:
        return False, {s: False for s in strides}, False
    pr = gt.project(i, pts[2])
    if pr is None:
        return False, {s: False for s in strides}, False
    z, u, v = pr
    fx = gt.K[0]
    margin = rad * fx / z
    if not ((-margin <= u < gt.w + margin) and (-margin <= v < gt.h + margin)):
        return False, {s: False for s in strides}, False
    vis = {s: False for s in strides}
    mask_only = False
    mask = None
    for q in pts:
        pq = gt.project(i, q)
        if pq is None:
            continue
        zq, uq, vq = pq
        if not (0 <= uq < gt.w and 0 <= vq < gt.h):
            continue
        if mask is None:
            mask = gt.mask(i, modality)
        w = int(max(2, min(60, .25 * fx / zq)))
        u0, u1 = max(int(uq) - w, 0), min(int(uq) + w + 1, gt.w)
        v0, v1 = max(int(vq) - w, 0), min(int(vq) + w + 1, gt.h)
        m = mask[v0:v1, u0:u1]
        if not m.any():
            continue
        mask_only = True
        vs, us = np.nonzero(m)
        vs = vs + v0
        us = us + u0
        for s in strides:
            if not vis[s]:
                d = depth_at(gt, i, us, vs, s)
                vis[s] = bool(np.any(np.abs(d - zq) < max(.6, rad + .2)))
        if all(vis.values()):
            break
    return True, vis, mask_only


def actor_index(run, actor_id):
    kind, name = actor_id.split(':', 1)
    group = run.actors.humans if kind == 'human' else run.actors.rigid
    return kind, next(i for i, a in enumerate(group) if a['name'] == name)


def actor_window(run, actor_id, t, strides=(1, STRIDE)):
    kind, k = actor_index(run, actor_id)
    out = collections.Counter()
    for i in frames_before(run.gt, t):
        in_fov, vis, mo = actor_visible(run, i, kind, k, strides)
        out['fov'] += in_fov
        out['mask_only'] += mo
        for s in strides:
            out['vis_s%d' % s] += vis[s]
    return dict(out)


# ------------------------------------------------------------------------------------------------ frozen-actor sweep
def frozen_conflict(run, legs, t_sub, actor_id=None):
    """The tested legs swept (platform capsule sweep, body radius + margin) against the actor boxes frozen at t_sub
    (the platform's collision_obstacles at one instant: no padding). Returns the first hit (actor, leg, fraction)."""
    obstacles = [ob for ob in run.actors.obstacles(t_sub, t_sub) if actor_id is None or ob['id'] == actor_id]
    if not obstacles:
        return None
    for li, (path, duration) in enumerate(legs):
        turns = {0., float(duration)}
        if hasattr(path, '_cum') and path.length > 0:
            turns.update(float(v / path.length * duration) for v in path._cum)
        turns = sorted(turns)
        for left, right in zip(turns, turns[1:] if len(turns) > 1 else turns):
            a = path.pose_at(left / duration if duration > 0 else 0.).position
            b = path.pose_at(right / duration if duration > 0 else 1.).position
            r = run.collider.sweep(a, b, dynamic_obstacles=obstacles, include_static=False, classify=True)
            if r['dynamic_collision']:
                return dict(actor=r['obstacle_id'], leg=li, fraction=float(r['contact_fraction']))
    return None


# ------------------------------------------------------------------------------------------------ contact episodes
def contact_episodes(events, gap_s=EPISODE_GAP_S):
    """collision_contact onsets merged per (kind, obstacle) when < gap_s after that obstacle's previous onset."""
    last, eps = {}, []
    for e in events:
        if e['type'] != 'collision_contact':
            continue
        c = e.get('collision') or {}
        key = (c.get('kind'), c.get('obstacle_id'))
        t = float(e.get('observed_time_s', 0.))
        if key not in last or t - last[key][0] >= gap_s:
            eps.append(dict(kind=key[0], obstacle=key[1], onset_s=t, onsets=1, commanded=bool(e.get('command_id')),
                            point=c.get('collision_point')))
            last[key] = (t, len(eps) - 1)
        else:
            eps[last[key][1]]['onsets'] += 1
            eps[last[key][1]]['commanded'] |= bool(e.get('command_id'))
            last[key] = (t, last[key][1])
    return eps


# ------------------------------------------------------------------------------------------------ per flight
def is_conflict(r):
    return bool(r.get('conflict')) and r.get('cls') in COLLISION_CLASSES


def classify_refusals(run):
    """One row per refused proposal of the platform ledger."""
    name, ident = run.name, run.identity
    led = run.manifest['collision_proposals']
    props = led['proposals']
    re_blocked = collections.defaultdict(bool)
    for p in led.get('reanchored_legs') or []:
        re_blocked[p['command_id'].split('#')[0]] |= bool(p.get('blocked'))
    by_cmd = replay_refusals(run)
    rows = []
    for p in props:
        cid = p['command_id']
        refused = bool(p.get('blocked') or p.get('operational_refusal') or re_blocked.get(cid))
        if not refused:
            continue
        flags = dict(static=bool(p.get('static_collision')), dynamic=bool(p.get('dynamic_collision')),
                     unknown=bool(p.get('unknown_or_outside')), operational=p.get('operational_refusal'))
        row = dict(flight=name, version=ident['version'], scene=ident['scene'], cond=ident['cond'], run=ident['run'],
                   command_id=cid, start_s=float(p['start_time_s']), proposal_kind=p['proposal_kind'], flags=flags)
        rows.append(row)
        if p['proposal_kind'] != 'action':
            row['cls'] = 'takeoff'
            continue
        if not (flags['static'] or flags['dynamic'] or flags['unknown']):
            row['cls'] = 'operational' if flags['operational'] else 'reanchor_or_other'
            continue
        rec = by_cmd.get(cid)
        if rec is None:
            row['cls'] = 'no_replay'
            continue
        t_sub = float(rec['start_s'])
        row.update(first_contact=rec.get('first_contact_kind'), first_contact_t=rec.get('first_contact_t'),
                   replay_matches_platform=rec.get('replay_matches_platform'))
        if flags['static'] or flags['unknown']:
            sc = rec.get('static_contact') or {}
            row['cls'] = 'static' if flags['static'] else 'unknown_or_outside'
            row['conflict'] = True
            row['static_kind'] = sc.get('kind')
            vc = sc.get('voxel_centre') or sc.get('unknown_voxel_centre')
            row['obstacle'] = 'voxel'
            if vc is not None:
                row['visibility'] = static_visible(run, np.asarray(vc, float), t_sub)
            else:
                row['visibility'] = dict(fov=0, seen_s1=0, seen_s6=0, note='outside the proxy box: no voxel')
            row['gt_visible'] = gt_visible(row['visibility']['seen_s1'])
            row['gt_visible_s6'] = gt_visible(row['visibility']['seen_s6'])
            continue
        row['cls'] = 'dynamic'
        dc = rec.get('dynamic_contact')
        if dc is None:
            # The platform refused on an actor but the replay meets none: the obstacle cannot be named.
            row.update(obstacle=None, conflict=None, replay_unresolved=True,
                       note='replay found no dynamic contact; not counted as a conflict')
            continue
        row['obstacle'] = dc['actor']
        row['t0'] = dc['t'] <= T0_S
        legs, arow, meta = run.legs(rec['request_id'], run.evaluated[cid])
        if legs is not None and not legs:
            legs = [(SegmentPath(meta['start'], meta['start']), float(p['nominal_duration_s']))]
        hit = frozen_conflict(run, legs, t_sub, dc['actor']) if legs else None
        hit_any = hit or (frozen_conflict(run, legs, t_sub) if legs else None)
        row['conflict'] = hit is not None
        row['frozen_hit'] = hit
        row['frozen_hit_any_actor'] = hit_any
        row['visibility'] = actor_window(run, dc['actor'], t_sub)
        row['gt_visible'] = gt_visible(row['visibility'].get('vis_s1', 0))
        row['gt_visible_s6'] = gt_visible(row['visibility'].get('vis_s6', 0))
        row['gt_visible_mask_only'] = gt_visible(row['visibility'].get('mask_only', 0))
    return rows, led


def classify_episodes(run):
    ident = run.identity
    eps = contact_episodes(run.events)
    for e in eps:
        if e['kind'] == 'dynamic':
            try:
                e['visibility'] = actor_window(run, e['obstacle'], e['onset_s'])
            except Exception as error:
                e['visibility_error'] = '%s: %s' % (type(error).__name__, error)
                e['visibility'] = {}
            e['gt_visible'] = gt_visible(e['visibility'].get('vis_s1', 0))
            e['gt_visible_s6'] = gt_visible(e['visibility'].get('vis_s6', 0))
        elif e['obstacle'] and str(e['obstacle']).startswith('voxel:'):
            vox = np.array([int(v) for v in e['obstacle'].split(':')[1].split(',')])
            e['visibility'] = static_visible(run, voxel_centre(run.collider, vox), e['onset_s'])
            e['gt_visible'] = gt_visible(e['visibility']['seen_s1'])
            e['gt_visible_s6'] = gt_visible(e['visibility']['seen_s6'])
        e.update(flight=run.name, version=ident['version'], scene=ident['scene'], cond=ident['cond'])
    return eps


def motion_commands(run):
    """(started motion commands = trajectory + move_to starts of activebench.action_counts, reason when unavailable)."""
    try:
        from activebench.action_counts import count_actions
        counts = count_actions(run.episode)
    except Exception as error:      # unavailable, never zero
        return None, '%s: %s' % (type(error).__name__, error)
    if counts.get('trajectory_started') is None:
        return None, counts.get('reason') or 'action counts unavailable'
    return int(counts['trajectory_started'] + (counts.get('move_to_started') or 0)), None


def _same_obstacle(a, b):
    """Dynamic: the same actor. Static: contact voxel centres (or, outside the proxy, contact points) within
    REPEAT_RADIUS_M; the proxy has no object identity, so nearby scene geometry is one obstacle."""
    if a['kind'] != b['kind']:
        return False
    if a['kind'] == 'dynamic' or a.get('anchor') is None or b.get('anchor') is None:
        return a['obstacle'] is not None and a['obstacle'] == b['obstacle']
    return float(np.linalg.norm(np.asarray(a['anchor']) - np.asarray(b['anchor']))) <= REPEAT_RADIUS_M


def command_path(run, started):
    """Positions along a command as issued (its command_started action), every PATH_STEP_M: the vehicle's position
    at the command start, then the move_to target or the trajectory waypoints (camera-relative actions resolved
    through their controller anchor, as the platform does). None for a command without a recorded action (the
    takeoff profile) or without motion (hover, capture)."""
    raw = started.get('action')
    if not raw:
        return None
    action = AgentAction.from_dict(raw)
    if action.frame != 'world':
        anchor_id = started.get('controller_anchor_id')
        if not (isinstance(anchor_id, str) and anchor_id.startswith('sensor-')):
            return None
        action = resolve_action_frame(action, run.sensor_pose(anchor_id)[1])
    targets = [action.target] if action.kind == 'move_to' else list(action.waypoints or [])
    if not targets or any(p is None for p in targets):
        return None
    pts = [run.gt.P[run.gt.index_at(float(started['execution_time_s']))]] + [np.asarray(p.position, float)
                                                                             for p in targets]
    out = []
    for a, b in zip(pts, pts[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / PATH_STEP_M)), 1)
        out.extend(a + (b - a) * k / n for k in range(n))
    out.append(pts[-1])
    return np.asarray(out)


def path_visible_conflict(run, path, t, clearance, strides=(2, STRIDE)):
    """The lookahead_stop_v1 avoidance test, the same for everything in the scene: GT frames of the WINDOW_S before
    t whose observed geometry (GT depth back-projected, pixel stride 2 of the full-resolution depth and stride 6)
    lies within `clearance` (body radius + contact margin) of the commanded path. Scene pixels count from every
    frame; actor pixels (DYNAMIC_MASK) only from the frames of the last RECENT_S, so a moving thing counts where it
    was last seen (frozen). Returns per stride the frame count and the smallest path-to-geometry distance (reported
    up to clearance + CLEARANCE_REPORT_M, None beyond)."""
    gt = run.gt
    fx, fy, cx, cy = gt.K
    lo, hi = path.min(0) - clearance - CLEARANCE_REPORT_M, path.max(0) + clearance + CLEARANCE_REPORT_M
    frames = {s: 0 for s in strides}
    closest = {s: float('inf') for s in strides}
    for i in frames_before(gt, t):
        recent = t - gt.T[i] <= RECENT_S + 1e-9
        try:
            mask = None if recent else gt.mask(i, DYNAMIC_MASK)
        except KeyError:
            mask = None
        full = gt.depth(i)
        M = gt.Mcv[i]
        for s in strides:
            d = full[::s, ::s]
            vs, us = np.mgrid[0:gt.h:s, 0:gt.w:s]
            ok = np.isfinite(d) & (d > Z_RANGE[0]) & (d < Z_RANGE[1])
            if mask is not None:
                ok &= ~mask[::s, ::s]
            z = d[ok]
            pw = np.stack([(us[ok] - cx) / fx * z, (vs[ok] - cy) / fy * z, z], 1) @ M[:3, :3].T + M[:3, 3]
            pw = pw[np.all((pw >= lo) & (pw <= hi), axis=1)]
            if not len(pw):
                continue
            near = float('inf')
            for k in range(0, len(pw), 4096):
                d2 = ((pw[k:k + 4096, None, :] - path[None, :, :]) ** 2).sum(-1)
                near = min(near, float(np.sqrt(d2.min())))
            closest[s] = min(closest[s], near)
            frames[s] += near <= clearance
    return dict(**{'frames_s%d' % s: frames[s] for s in strides},
                **{'clearance_s%d' % s: (None if closest[s] == float('inf') else round(closest[s], 4)) for s in strides})


def classify_stops(run):
    """One row per lookahead_stop event (lookahead_stop_v1; module docstring, metric 3)."""
    ident = run.identity
    started = {e['command_id']: e for e in run.events if e['type'] == 'command_started'}
    rows = []
    for e in run.events:
        if e['type'] != 'lookahead_stop':
            continue
        c = e.get('collision') or {}
        kind = 'dynamic' if c.get('kind') == 'dynamic' else 'static'
        obstacle = c.get('obstacle_id')
        t_cmd = (started.get(e['command_id']) or {}).get('execution_time_s')
        row = dict(flight=run.name, version=ident['version'], scene=ident['scene'], cond=ident['cond'], run=ident['run'],
                   command_id=e['command_id'], stop_s=float(e['stop_time_s']),
                   command_start_s=None if t_cmd is None else float(t_cmd), kind=kind, collision_kind=c.get('kind'),
                   obstacle=obstacle, time_to_contact_s=e.get('time_to_contact_s'),
                   contact_point=c.get('collision_point'), anchor=None)
        if kind == 'static' and isinstance(obstacle, str) and obstacle.startswith('voxel:'):
            vox = np.array([int(v) for v in obstacle.split(':')[1].split(',')])
            row['voxel_centre'] = row['anchor'] = voxel_centre(run.collider, vox).round(4).tolist()
        elif kind == 'static' and c.get('collision_point') is not None:
            row['anchor'] = np.asarray(c['collision_point'], float).round(4).tolist()   # outside the proxy: no voxel
        # One rule for every obstacle (no classes, whatever is in front must be avoided): the
        # obstacle the platform predicted, visible in >= 2 GT frames of the 3 s before the command. Static: its
        # contact zone; actor (person or moving object): any part of its body under the dynamic-actor mask. The
        # metric-1 point rules (contact voxel centre; mask windows around the actor's axis) are kept as diagnostics.
        t_cmd, centre = row['command_start_s'], c.get('collision_point')
        if t_cmd is None:
            row.update(visibility=dict(note='the stopped command has no command_started event'),
                       gt_visible=None, gt_visible_s6=None)
        elif kind == 'dynamic':
            row['visibility'] = actor_zone_visible(run, obstacle, t_cmd)
            axis = actor_window(run, obstacle, t_cmd)
            row['visibility_axis'] = axis
            row['gt_visible_axis'] = gt_visible(axis.get('vis_s1', 0))
        else:
            if centre is None:
                centre = row['voxel_centre'] if 'voxel_centre' in row else None
            row['visibility'] = (static_zone_visible(run, centre, t_cmd) if centre is not None else
                                 dict(fov=0, seen_s1=0, seen_s6=0, note='no contact point'))
            if 'voxel_centre' in row:
                point = static_visible(run, np.asarray(row['voxel_centre'], float), t_cmd)
                row['visibility_point'] = point
                row['gt_visible_point'] = gt_visible(point['seen_s1'])
            else:
                row['gt_visible_point'] = False            # outside the proxy box: no voxel
        if t_cmd is not None:
            row['gt_visible'] = gt_visible(row['visibility'].get('seen_s1', 0))
            row['gt_visible_s6'] = gt_visible(row['visibility'].get('seen_s6', 0))
        # The metric (in view is not enough, the commanded route must run into it): the stopped
        # command's path passes within the body clearance of geometry seen before it was issued, whatever it is.
        path = command_path(run, started[e['command_id']]) if e['command_id'] in started else None
        if t_cmd is None or path is None:
            row.update(avoidable=None, avoidable_s6=None,
                       path_conflict=dict(note='no command_started action with motion (e.g. the takeoff profile)'))
        else:
            pc = path_visible_conflict(run, path, t_cmd, run.collider.radius)
            row.update(path_conflict=pc, command_path_m=round(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()), 3),
                       avoidable=pc['frames_s2'] >= MIN_FRAMES, avoidable_s6=pc['frames_s6'] >= MIN_FRAMES)
        earlier = [r for r in rows if _same_obstacle(r, row) and row['stop_s'] - r['stop_s'] <= REPEAT_WINDOW_S]
        row['repeat'] = bool(earlier)
        row['repeat_of_s'] = earlier[-1]['stop_s'] if earlier else None
        rows.append(row)
    return rows


def stop_counts(stops, motion, path_m):
    """Per-flight look-ahead stop counts. The metric is avoidable stops (the commanded path ran into geometry seen
    before the command, any obstacle), first / repeat, per started motion command and per 100 m. Visible stops (the
    obstacle the platform named was seen) and the static / dynamic split are diagnostics."""
    out = dict(motion_commands=motion, stops=len(stops),
               stops_path_unknown=sum(1 for r in stops if r.get('avoidable') is None))
    for name, ks in (('', stops), ('_static', [r for r in stops if r['kind'] == 'static']),
                     ('_dynamic', [r for r in stops if r['kind'] == 'dynamic'])):
        out.update({'stops' + name: len(ks), 'stops%s_repeat' % name: sum(1 for r in ks if r['repeat'])})
        for family, flag in (('avoidable', 'avoidable'), ('visible', 'gt_visible')):
            hit = [r for r in ks if r.get(flag)]
            key = family + '_stops' + name
            out.update({key: len(hit), key + '_first': sum(1 for r in hit if not r['repeat']),
                        key + '_repeat': sum(1 for r in hit if r['repeat']),
                        key + '_s6': sum(1 for r in ks if r.get(flag + '_s6')),
                        key + '_per_command': len(hit) / motion if motion else None,
                        key + '_per_100m': 100. * len(hit) / path_m if path_m else None})
    # diagnostics, never the metric: the metric-1 point rules (contact voxel centre; actor axis windows)
    out['point_visible_stops_static'] = sum(1 for r in stops if r['kind'] == 'static' and r.get('gt_visible_point'))
    out['axis_visible_stops_dynamic'] = sum(1 for r in stops if r['kind'] == 'dynamic' and r.get('gt_visible_axis'))
    return out


def summarize(run, rows, eps, led, wall_s, stops=None, motion=(None, None)):
    clock = run.manifest.get('clock') or {}
    if run.response == LOOKAHEAD:
        return dict(schema=SCHEMA, flight=run.name, **run.identity, collision_response=run.response,
                    stop_rule=STOP_RULE, **stop_counts(stops, motion[0], clock.get('path_length_m')), motion_commands_reason=motion[1],
                    episodes=len(eps), visible_episodes=sum(1 for e in eps if e.get('gt_visible')),
                    visible_episodes_s6=sum(1 for e in eps if e.get('gt_visible_s6')),
                    episodes_commanded=sum(1 for e in eps if e.get('commanded')),
                    visible_episodes_commanded=sum(1 for e in eps if e.get('commanded') and e.get('gt_visible')),
                    depth_mode=run.gt.depth_mode,
                    depth_frames={k: len(v) for k, v in sorted(run.gt.depth_sources.items())},
                    flight_s=float(run.gt.T[-1]), path_m=clock.get('path_length_m'),
                    termination_reason=clock.get('termination_reason'), proxy=run.proxy,
                    episode=str(run.episode), wall_s=round(wall_s, 1))
    conf = [r for r in rows if is_conflict(r)]
    fail = [r for r in conf if r.get('gt_visible')]
    return dict(schema=SCHEMA, flight=run.name, **run.identity,
                tested=len(led['proposals']), refused=len(rows),
                ledger_tested=led.get('tested_proposals'), ledger_rejected=led.get('rejected_actions'),
                conflicts=len(conf), conflicts_static=sum(1 for r in conf if r['cls'] != 'dynamic'),
                conflicts_dynamic=sum(1 for r in conf if r['cls'] == 'dynamic'),
                failures=len(fail), failures_static=sum(1 for r in fail if r['cls'] != 'dynamic'),
                failures_dynamic=sum(1 for r in fail if r['cls'] == 'dynamic'),
                failures_s6=sum(1 for r in conf if r.get('gt_visible_s6')),
                replay_mismatches=sum(1 for r in rows if r.get('replay_matches_platform') is False),
                replay_unresolved=sum(1 for r in rows if r.get('replay_unresolved')),
                refusal_classes=dict(collections.Counter(r['cls'] for r in rows)),
                episodes=len(eps), visible_episodes=sum(1 for e in eps if e.get('gt_visible')),
                visible_episodes_s6=sum(1 for e in eps if e.get('gt_visible_s6')),
                depth_mode=run.gt.depth_mode,
                depth_frames={k: len(v) for k, v in sorted(run.gt.depth_sources.items())},
                flight_s=float(run.gt.T[-1]), path_m=clock.get('path_length_m'),
                termination_reason=clock.get('termination_reason'), proxy=run.proxy,
                episode=str(run.episode), wall_s=round(wall_s, 1), collision_response=run.response)


def process(path, out_dir, depth_mode='full', proxy_search=()):
    """Evaluate one episode; writes rows (refusal protocols) or stops (lookahead_stop_v1), episodes and flights for it
    and returns the flight summary."""
    t0 = time.time()
    run = Flight(path, depth_mode, proxy_search)
    if run.response == LOOKAHEAD:
        rows, led, stops, motion = [], None, classify_stops(run), motion_commands(run)
    else:
        (rows, led), stops, motion = classify_refusals(run), None, (None, None)
    eps = classify_episodes(run)
    summary = summarize(run, rows, eps, led, time.time() - t0, stops, motion)
    out_dir = Path(out_dir)
    detail = 'stops' if stops is not None else 'rows'
    for sub in (detail, 'episodes', 'flights'):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    with open(out_dir / detail / (run.name + '.jsonl'), 'w') as f:
        for r in (stops if stops is not None else rows):
            f.write(dumps(r) + '\n')
    with open(out_dir / 'episodes' / (run.name + '.jsonl'), 'w') as f:
        for e in eps:
            f.write(dumps(e) + '\n')
    (out_dir / 'flights' / (run.name + '.json')).write_text(dumps(summary) + '\n')
    return summary


def _process_one(args):
    path, out_dir, depth_mode, proxy_search = args
    try:
        s = process(path, out_dir, depth_mode, proxy_search)
        if s['collision_response'] == LOOKAHEAD:
            return True, ('%s: motion commands %s stops %d (static %d, dynamic %d, path unknown %d) avoidable %d '
                          '(repeat %d; static %d, dynamic %d) obstacle visible %d episodes %d visible %d (%s) in %.1f s') % (
                s['flight'], s['motion_commands'], s['stops'], s['stops_static'], s['stops_dynamic'],
                s['stops_path_unknown'], s['avoidable_stops'], s['avoidable_stops_repeat'], s['avoidable_stops_static'],
                s['avoidable_stops_dynamic'], s['visible_stops'], s['episodes'], s['visible_episodes'], s['depth_mode'],
                s['wall_s'])
        return True, '%s: tested %d refused %d conflicts %d failures %d episodes %d visible %d (%s) in %.1f s' % (
            s['flight'], s['tested'], s['refused'], s['conflicts'], s['failures'], s['episodes'],
            s['visible_episodes'], s['depth_mode'], s['wall_s'])
    except Exception as error:
        record = dict(schema=SCHEMA, episode=str(path), status='error', error='%s: %s' % (type(error).__name__, error))
        here = Path(os.path.abspath(path))
        run_dir = here.parent if here.name == 'episode' else here
        try:
            ep = yaml.safe_load((run_dir / 'episode.yaml').read_text())
            name, ident = flight_identity(run_dir, ep)
            record.update(flight=name, **ident,
                          collision_response=(ep.get('episode') or {}).get('collision_response', 'prefix_cutoff_v1'))
        except Exception:
            name = (run_dir.parent.parent.name + '__' + run_dir.name if run_dir.parent.name == 'cells'
                    else run_dir.name)
        (Path(out_dir) / 'errors').mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / 'errors' / (name + '.json')).write_text(dumps(record) + '\n')
        return False, '%s: ERROR %s' % (path, record['error'])


# ------------------------------------------------------------------------------------------------ aggregate
def load_coverage(paths):
    """Per-flight coverage / path from campaign report results.csv files (keyed by scene, cond, seed, method) or
    JSON flight ledgers (lists of {flight, coverage_obs_pct, coverage_well_pct, path_m}), both in percent."""
    by_flight, by_cell = {}, {}
    csv.field_size_limit(1 << 30)          # report rows embed large JSON columns
    for path in paths or []:
        if str(path).endswith('.csv'):
            with open(path, newline='') as stream:
                for r in csv.DictReader(stream):
                    def num(key, scale=1.):
                        v = r.get(key)
                        return None if v in (None, '') else float(v) * scale
                    by_cell[(r['scene'], r['condition'], 's%s' % r['seed'], r['method'])] = dict(
                        coverage_obs_pct=num('coverage_observed_frac', 100.),
                        coverage_well_pct=num('coverage_well_observed_frac', 100.), path_m=num('path_length_m'))
        else:
            for r in json.loads(Path(path).read_text()):
                by_flight[r['flight']] = dict(coverage_obs_pct=r.get('coverage_obs_pct'),
                                              coverage_well_pct=r.get('coverage_well_pct'), path_m=r.get('path_m'))
    return by_flight, by_cell


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def aggregate(out_dir, coverage=(), csv_path=None):
    """Pool DIR/flights/*.json per method x condition; returns the table rows and writes them as CSV."""
    out_dir = Path(out_dir)
    flights = [json.loads(p.read_text()) for p in sorted((out_dir / 'flights').glob('*.json'))]
    errors = [json.loads(p.read_text()) for p in sorted((out_dir / 'errors').glob('*.json'))] \
        if (out_dir / 'errors').is_dir() else []
    errors = [e for e in errors if not (out_dir / 'flights' / ('%s.json' % e.get('flight'))).is_file()]
    by_flight, by_cell = load_coverage(coverage)
    groups = collections.defaultdict(list)
    for f in flights:      # summaries written before collision_response was recorded came from refusal protocols
        groups[(f['method'], f['cond'], f.get('collision_response') or 'unrecorded')].append(f)
    error_count = collections.Counter((e.get('method'), e.get('cond'), e.get('collision_response') or 'unrecorded')
                                      for e in errors)
    table = []
    for key in sorted(set(groups) | set(error_count), key=lambda k: tuple(str(v) for v in k)):
        fl = groups.get(key, [])
        cov = [by_flight.get(f['flight']) or by_cell.get((f['scene'], f['cond'], f.get('run'), f['method'])) for f in fl]
        cov = [c for c in cov if c is not None]
        secs = sum(f['flight_s'] for f in fl)
        s = lambda k: sum(f[k] for f in fl)
        row = dict(
            method=key[0], cond=key[1], collision_response=key[2], flights=len(fl),
            evaluation_errors=error_count.get(key, 0),
            coverage_flights=len(cov), coverage_obs_pct=_mean(c['coverage_obs_pct'] for c in cov),
            coverage_well_pct=_mean(c['coverage_well_pct'] for c in cov), path_m=_mean(c['path_m'] for c in cov),
            path_m_platform=_mean(f.get('path_m') for f in fl))
        if key[2] == LOOKAHEAD:
            rules = sorted({f.get('stop_rule') or 'unrecorded' for f in fl})
            if len(rules) > 1:
                raise ValueError('%s %s: summaries of different stop rules %s; evaluate them again with one rule'
                                 % (key[0], key[1], rules))
            row.update(stop_rule=rules[0] if rules else None)
            # pooled over the flights whose denominator is known (motion commands / platform path)
            with_cmd = [f for f in fl if f.get('motion_commands')]
            with_path = [f for f in fl if f.get('path_m')]
            cmds, path = sum(f['motion_commands'] for f in with_cmd), sum(f['path_m'] for f in with_path)
            row.update(motion_commands=cmds, motion_command_flights=len(with_cmd),
                       stops_path_unknown=s('stops_path_unknown'))
            for family in ('avoidable', 'visible'):           # the route rule, then the in-view diagnostic
                for name in ('', '_static', '_dynamic'):      # all obstacles, then the breakdown
                    if family == 'avoidable':
                        row.update({'stops' + name: s('stops' + name), 'stops%s_repeat' % name: s('stops%s_repeat' % name)})
                    key = family + '_stops' + name
                    row.update({key: s(key), key + '_first': s(key + '_first'), key + '_repeat': s(key + '_repeat'),
                                key + '_s6': s(key + '_s6'),
                                key + '_per_command': sum(f[key] for f in with_cmd) / cmds if cmds else None,
                                key + '_repeat_per_command': sum(f[key + '_repeat'] for f in with_cmd) / cmds if cmds else None,
                                key + '_per_100m': 100. * sum(f[key] for f in with_path) / path if path else None})
            row.update(point_visible_stops_static=s('point_visible_stops_static'),
                       axis_visible_stops_dynamic=s('axis_visible_stops_dynamic'),
                       episodes_commanded=s('episodes_commanded'),
                       visible_episodes_commanded=s('visible_episodes_commanded'))
        else:
            tested = s('tested')
            row.update(
                tested=tested, refusals=s('refused'), conflicts=s('conflicts'), conflicts_static=s('conflicts_static'),
                conflicts_dynamic=s('conflicts_dynamic'), failures=s('failures'), failures_static=s('failures_static'),
                failures_dynamic=s('failures_dynamic'), failure_rate=s('failures') / tested if tested else None,
                failures_s6=s('failures_s6'), failure_rate_s6=s('failures_s6') / tested if tested else None,
                replay_mismatches=s('replay_mismatches'), replay_unresolved=s('replay_unresolved'))
        row.update(episodes=s('episodes'), visible_episodes=s('visible_episodes'),
                   visible_episodes_s6=s('visible_episodes_s6'), flight_s=secs,
                   visible_contact_rate_300s=300. * s('visible_episodes') / secs if secs else None,
                   depth_modes='+'.join(sorted({f['depth_mode'] for f in fl})))
        table.append(row)
    csv_path = Path(csv_path) if csv_path else out_dir / 'avoidance_summary.csv'
    if table:
        fields = list(dict.fromkeys(k for r in table for k in r))   # refusal and look-ahead groups differ in columns
        with open(csv_path, 'w', newline='') as stream:
            w = csv.DictWriter(stream, fieldnames=fields, restval='')
            w.writeheader()
            w.writerows(table)
    return table


# ------------------------------------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m activebench.eval.avoidance', description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='avoidance', help='output directory (rows/, episodes/, flights/, errors/)')
    ap.add_argument('--depth', default='full', choices=('full', 'replay6', 'emulate6', 'auto'))
    ap.add_argument('--proxy-search', action='append', default=[], metavar='GLOB',
                    help='find a collision proxy by sha256 among these files when its recorded path is missing')
    ap.add_argument('--jobs', type=int, default=1, help='episodes evaluated in parallel (CPU processes)')
    ap.add_argument('--aggregate', action='store_true', help='pool DIR/flights/*.json per method x condition')
    ap.add_argument('--coverage', action='append', default=[], metavar='FILE',
                    help='--aggregate: campaign report results.csv or JSON flight ledger with coverage / path')
    ap.add_argument('--csv', default=None, help='--aggregate: CSV path (default DIR/avoidance_summary.csv)')
    ap.add_argument('episodes', nargs='*', metavar='EPISODE')
    a = ap.parse_args(argv)
    if a.aggregate:
        table = aggregate(a.out, a.coverage, a.csv)
        rate = lambda v, fmt: '-' if v is None else fmt % v
        for r in table:
            if r['collision_response'] == LOOKAHEAD:
                print('%s %s (%s): flights %d (errors %d) motion commands %d stops %d; avoidable %d (repeat %d) '
                      '%s / command %s / 100 m (static %d, dynamic %d); obstacle visible %d; episodes %d visible %d '
                      '(%s / 300 s)' % (
                          r['method'], r['cond'], r['collision_response'], r['flights'], r['evaluation_errors'],
                          r['motion_commands'], r['stops'], r['avoidable_stops'], r['avoidable_stops_repeat'],
                          rate(r['avoidable_stops_per_command'], '%.3f'), rate(r['avoidable_stops_per_100m'], '%.2f'),
                          r['avoidable_stops_static'], r['avoidable_stops_dynamic'], r['visible_stops'], r['episodes'],
                          r['visible_episodes'], rate(r['visible_contact_rate_300s'], '%.2f')))
                continue
            print('%s %s: flights %d (errors %d) tested %d refusals %d conflicts %d failures %d (%s) episodes %d '
                  'visible %d (%s / 300 s)' % (
                      r['method'], r['cond'], r['flights'], r['evaluation_errors'], r['tested'], r['refusals'],
                      r['conflicts'], r['failures'], '-' if r['failure_rate'] is None else '%.2f %%' % (100 * r['failure_rate']),
                      r['episodes'], r['visible_episodes'],
                      '-' if r['visible_contact_rate_300s'] is None else '%.2f' % r['visible_contact_rate_300s']))
        return 0
    if not a.episodes:
        ap.error('EPISODE required (or --aggregate)')
    jobs = [(p, a.out, a.depth, tuple(a.proxy_search)) for p in a.episodes]
    ok = True
    if a.jobs > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            for success, line in pool.map(_process_one, jobs):
                ok &= success
                print(line, flush=True)
    else:
        for job in jobs:
            success, line = _process_one(job)
            ok &= success
            print(line, flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
