"""Continuous spherical-body cutoff against a frozen approximate voxel world.

The proxy (typically h=0.05 m) approximates world geometry. The swept sphere
versus each voxel AABB is exact up to floating point; it is not a mesh physics
engine. Collision locations and proxy metadata are evaluator-only information.
The one exception is segment_hits: on GS-only stages it answers a method's
declared static_mesh_segment service (zero radius, no contact outcome).
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

UNKNOWN, FREE, OCCUPIED = 0, 1, 2
SCHEMA = 'activebench_frozen_voxel_collision_v1'


def _xyz(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError('position must be a finite three-vector')
    return result


def _bounds(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (2, 3) or not np.isfinite(result).all() or np.any(result[1] < result[0]):
        raise ValueError('obstacle bounds must be finite ordered [min,max] vectors')
    return result


def _contact(start, end, lower, upper, radius):
    """First closed-sphere contact with a closed AABB along a segment.

    Squared distance to the AABB is a quadratic between successive crossings
    of its six planes. Testing every interval prevents thin-wall tunnelling.
    """
    direction = end - start
    breaks = [0., 1.]
    for axis in range(3):
        if direction[axis] != 0:
            for plane in (lower[axis], upper[axis]):
                value = (plane - start[axis]) / direction[axis]
                if 0 < value < 1:
                    breaks.append(float(value))
    breaks = sorted(set(breaks))
    r2 = radius * radius
    for left, right in zip(breaks[:-1], breaks[1:]):
        point = start + direction * left
        offset = point - np.clip(point, lower, upper)
        if float(offset @ offset) <= r2:
            return left
        middle = start + direction * ((left + right) / 2)
        active = (middle < lower) | (middle > upper)
        boundary = np.where(middle < lower, lower, upper)
        # Shift the polynomial to the left endpoint for stable short steps.
        a = direction[active]
        b = (point - boundary)[active]
        aa, bb, cc = float(a @ a), float(2 * (a @ b)), float(b @ b - r2)
        if aa == 0:
            continue
        discriminant = bb * bb - 4 * aa * cc
        if discriminant < 0:
            # Only roundoff-scale negative discriminants can be tangencies.
            tolerance = 32 * np.finfo(float).eps * (bb * bb + abs(4 * aa * cc))
            if discriminant < -tolerance:
                continue
            discriminant = 0.
        root = np.sqrt(discriminant)
        # Stable lower quadratic root (cc > 0 at the interval start).
        q = -.5 * (bb + np.copysign(root, bb))
        roots = [q / aa]
        if q != 0:
            roots.append(cc / q)
        for delta in sorted(roots):
            if 0 <= delta <= right - left:
                return float(left + delta)
    offset = end - np.clip(end, lower, upper)
    return 1. if float(offset @ offset) <= r2 else None


# static_escape roundoff tolerance (m). Exactly tangent motion is interpolated ((1 - l) x0 + l x0), so a coordinate
# held constant drifts by an ulp on some chords, toward or away from a touched obstacle: geometry within this distance
# of contact at a segment start is touched, and a start derivative of the signed distance down to minus this per
# segment is not a push deeper.
ESCAPE_TOLERANCE_M = 1e-12


def _escape_contact(start, end, lower, upper, radius):
    """_contact for a sweep that may escape a contact it starts in (static_escape).

    A box farther than radius + ESCAPE_TOLERANCE_M from the start cuts as in _contact. A box it touches (start
    distance d0 <= radius, the closed contact _contact reports at 0, or within the tolerance of it) cuts at 0 when the
    motion pushes deeper, otherwise not at all. The signed distance to a convex box is convex along the segment, so
    d(s) >= d0 + s d'(0) with d'(0) its one-sided derivative at the start: outside the box
    (start - nearest point) . direction / d0, inside or on it the largest outward speed through the nearest faces.
    A push deeper is d'(0) < -ESCAPE_TOLERANCE_M; any other segment (out, along the box, holding, roundoff drift of a
    tangent motion) never gets more than ESCAPE_TOLERANCE_M closer than d0 and is not cut.
    """
    offset = start - np.clip(start, lower, upper)
    distance2 = float(offset @ offset)
    if distance2 > (radius + ESCAPE_TOLERANCE_M) ** 2:
        return _contact(start, end, lower, upper, radius)
    direction = end - start
    if offset.any():   # derivative offset . direction / d0, compared without dividing by d0
        receding = float(offset @ direction) >= -ESCAPE_TOLERANCE_M * np.sqrt(distance2)
    else:
        depth = np.concatenate((start - lower, upper - start))
        receding = float(np.concatenate((-direction, direction))[depth == depth.min()].max()) >= -ESCAPE_TOLERANCE_M
    return None if receding else 0.


class FrozenVoxelCollider:
    UNKNOWN, FREE, OCCUPIED = UNKNOWN, FREE, OCCUPIED

    def __init__(self, states, origin, voxel_size, *, body_radius=.15, margin=.005):
        states = np.asarray(states)
        if (states.dtype != np.uint8 or states.ndim != 3 or any(n <= 0 for n in states.shape)
                or not np.isin(states, [UNKNOWN, FREE, OCCUPIED]).all()):
            raise ValueError('states must be a nonempty uint8 xyz grid containing 0,1,2')
        self.origin = _xyz(origin).copy()
        if (isinstance(voxel_size, (bool, np.bool_)) or np.ndim(voxel_size) != 0 or
                not np.isfinite(voxel_size) or voxel_size <= 0):
            raise ValueError('voxel size must be finite and positive')
        if (not np.isfinite(body_radius) or body_radius <= 0 or
                not np.isfinite(margin) or margin < 0):
            raise ValueError('body radius must be positive and margin nonnegative')
        self.voxel_size = float(voxel_size)
        self.body_radius, self.margin = float(body_radius), float(margin)
        self.radius = self.body_radius + self.margin
        self.upper = self.origin + np.asarray(states.shape) * self.voxel_size
        if not np.isfinite(self.upper).all() or not (self.upper > self.origin).all():
            raise ValueError('invalid grid world bounds')
        self.states = states.copy()
        self.states.flags.writeable = False
        self.origin.flags.writeable = False
        self.upper.flags.writeable = False
        self.metadata = dict(schema=SCHEMA, source=None, proxyrecipe=None,
                             world_geometry='approximate voxel proxy; sphere/AABB narrowphase continuous')
        self.sha256 = None

    @classmethod
    def load(cls, path, expected_sha256, *, body_radius=.15, margin=.005):
        """Load only a hash-matched frozen proxy; pickle/object arrays are forbidden.

        The file must have the sha256 the episode names, or be the published version of that proxy with cleaned
        metadata: listed for this path and that identity in the checkout's scenes/cleaned_files.json, with the
        listed sha256 and the listed numeric content digest (activebench.file_identity). The record of such a
        substitution is kept in ``metadata['cleaned_metadata']``."""
        path = Path(path)
        h = hashlib.sha256()
        cleaned = None
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
            actual = h.hexdigest()
            if actual != expected_sha256:
                from activebench.file_identity import matches
                cleaned = matches(path, expected_sha256, actual)
                if cleaned is None:
                    raise ValueError('frozen collision proxy hash mismatch')
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as arrays:
                def scalar_string(key):
                    value = arrays[key]
                    if value.shape != () or value.dtype.kind not in ('U', 'S'):
                        raise ValueError('proxy metadata must be scalar strings')
                    value = value.item()
                    return value.decode('utf8') if isinstance(value, bytes) else value
                if scalar_string('schema') != SCHEMA:
                    raise ValueError('unsupported collision proxy schema')
                source, recipe = json.loads(scalar_string('source')), json.loads(scalar_string('proxyrecipe'))
                if not isinstance(source, dict) or not isinstance(recipe, dict):
                    raise ValueError('source and proxyrecipe must encode JSON objects')
                result = cls(arrays['states'], arrays['origin'], arrays['voxel_size'],
                             body_radius=body_radius, margin=margin)
        result.sha256 = actual
        result.metadata.update(source=source, proxyrecipe=recipe, path=str(path.absolute()))
        if cleaned is not None:
            result.metadata['cleaned_metadata'] = cleaned
        return result

    def _static_contact(self, start, end, lo, hi, escape=False):
        """First contact over the non-free voxels in [lo, hi], equal to testing each in argwhere order.

        Returns (contact, voxel index, kinds with any contact). Every candidate test is the
        scalar _contact (_escape_contact with escape); numpy only discards voxels that cannot reach the swept sphere
        (centre farther than radius plus half diagonal from the segment) and orders the rest by a lower
        bound on their contact fraction, so the scan stops once no later voxel can be earlier.
        Ties keep the first voxel in argwhere order, as the per-voxel scan did. With escape the broad phase and the
        bounds use the reach radius + ESCAPE_TOLERANCE_M, so they stay sound: an escape contact is the _contact one,
        or 0 or none for a voxel within that reach of the start.
        """
        slices = tuple(slice(int(lo[i]), int(hi[i]) + 1) for i in range(3))
        index = np.argwhere(self.states[slices] != FREE) + lo
        if not len(index):
            return None, None, set()
        size, radius, slack = self.voxel_size, self.radius, 1e-6
        reach = radius + ESCAPE_TOLERANCE_M if escape else radius
        lower = self.origin + index * size
        relative = lower + size / 2 - start
        direction = end - start
        length2 = float(direction @ direction)
        gap = relative - np.clip(relative @ direction / length2, 0., 1.)[:, None] * direction if length2 > 0 else relative
        gap2 = np.einsum('ij,ij->i', gap, gap)
        near = gap2 <= (reach + size * np.sqrt(3) / 2 + slack) ** 2
        order = np.flatnonzero(near)
        if length2 > 0:
            # Contact needs some box point within reach of the centre: t >= (min box projection - reach) / |d|.
            bound = (relative[order] @ direction - size / 2 * np.abs(direction).sum() - reach * np.sqrt(length2)) / length2 - slack
        else:
            bound = np.zeros(len(order))
        rank = np.argsort(bound, kind='stable')
        order, bound = order[rank], bound[rank]
        occupied = self.states[tuple(index.T)] == OCCUPIED
        tried = np.zeros(len(index), bool)
        best, best_at, kinds = None, None, set()

        narrowphase = _escape_contact if escape else _contact

        def test(at):
            tried[at] = True
            contact = narrowphase(start, end, lower[at], lower[at] + size, radius)
            if contact is not None:
                kinds.add('static_occupied' if occupied[at] else 'unknown')
            return contact
        for at, low in zip(order, bound):
            if best is not None and low > best:
                break
            contact = test(at)
            if contact is not None and (best is None or contact < best or (contact == best and at < best_at)):
                best, best_at = contact, at
            if best == 0.:
                break
        if best == 0.:
            # Nothing precedes the start; only an earlier voxel touching the start sphere can win the tie.
            offset = start - np.clip(start, lower[:best_at], lower[:best_at] + size)
            touching = np.einsum('ij,ij->i', offset, offset) <= reach * reach * (1 + 1e-9) + slack * slack
            for at in np.flatnonzero(touching & near[:best_at] & ~tried[:best_at]):
                if test(at) == 0.:
                    best_at = at
                    break
        # The kind flags report any contact of each kind, not only the first one.
        for cell_kind, mask in (('static_occupied', occupied), ('unknown', ~occupied)):
            if cell_kind not in kinds:
                rest = order[mask[order] & ~tried[order]]
                for at in rest[np.argsort(gap2[rest], kind='stable')]:
                    if test(at) is not None:
                        break
        return best, (None if best_at is None else index[best_at]), kinds

    def sweep(self, start_xyz, end_xyz, *, dynamic_obstacles=(), classify=False, include_static=True,
              static_escape=False):
        """First contact of the sphere swept from start to end with the static proxy, the world box and the given
        actors. static_escape (lookahead_stop_v1 only): static geometry the sphere already touches at the start (within
        ESCAPE_TOLERANCE_M) cuts the sweep only where it would bring the centre closer to it than at the start (voxels:
        _escape_contact; the world box per face: a start on, beyond or within the tolerance of a face is cut only by
        motion further out through it), so a vehicle resting in contact may leave or hold, never go deeper (beyond the
        tolerance per segment); all other geometry cuts as before."""
        start, end = _xyz(start_xyz), _xyz(end_xyz)
        first, kind, identifier, approximation = None, None, None, None
        flags = dict(static_collision=False, dynamic_collision=False, unknown_or_outside=False)
        def retain(contact, candidate_kind, candidate_id, model=None):
            nonlocal first, kind, identifier, approximation
            if contact is not None:
                flags["static_collision" if candidate_kind == "static_occupied" else "dynamic_collision" if candidate_kind == "dynamic" else "unknown_or_outside"] = True
            if contact is not None and (first is None or contact < first):
                first, kind, identifier, approximation = contact, candidate_kind, candidate_id, model
        if include_static:
            # The sphere must remain strictly inside the known world box. Contact
            # with its boundary is blocked just like contact with unknown voxels.
            lower, upper = self.origin + self.radius, self.upper - self.radius
            direction = end - start
            if static_escape:
                # Per face: one the start is on, beyond or within ESCAPE_TOLERANCE_M of (touched) cuts at 0 only motion
                # further out through it; any other face cuts where the sphere reaches it.
                for gap, outward, reached in zip(np.concatenate((start - lower, upper - start)),
                                                 np.concatenate((-direction, direction)),
                                                 np.concatenate((end <= lower, end >= upper))):
                    if gap <= ESCAPE_TOLERANCE_M:
                        if outward > ESCAPE_TOLERANCE_M:
                            retain(0., 'outside', None)
                    elif reached and outward > 0:
                        retain(float(gap / outward), 'outside', None)
            elif np.any(start <= lower) or np.any(start >= upper):
                retain(0., 'outside', None)
            else:
                for axis in range(3):
                    if end[axis] <= lower[axis] and direction[axis] < 0:
                        retain(float((lower[axis] - start[axis]) / direction[axis]), 'outside', None)
                    if end[axis] >= upper[axis] and direction[axis] > 0:
                        retain(float((upper[axis] - start[axis]) / direction[axis]), 'outside', None)
            # Segment capsule AABB broadphase. Exact sphere/AABB distance below
            # removes its corner false positives. Grid boundary contacts include
            # adjacent cells on both sides, including a zero-length segment.
            lo = np.floor((np.minimum(start, end) - self.radius - self.origin) / self.voxel_size).astype(np.int64)
            hi = np.floor((np.maximum(start, end) + self.radius - self.origin) / self.voxel_size).astype(np.int64)
            lo = np.maximum(lo - 1, 0)
            hi = np.minimum(hi, np.asarray(self.states.shape) - 1)
            if np.all(hi >= lo):
                contact, index, kinds = self._static_contact(start, end, lo, hi, static_escape)
                for cell_kind in kinds:
                    flags['static_collision' if cell_kind == 'static_occupied' else 'unknown_or_outside'] = True
                if contact is not None:
                    cell_kind = 'static_occupied' if self.states[tuple(index)] == OCCUPIED else 'unknown'
                    retain(contact, cell_kind, 'voxel:' + ','.join(map(str, index.tolist())))
        for obstacle in dynamic_obstacles:
            a, b = _bounds(obstacle['bounds_start']), _bounds(obstacle['bounds_end'])
            identifier_value = obstacle.get('id')
            if not isinstance(identifier_value, (str, int)) or isinstance(identifier_value, bool):
                raise ValueError('dynamic obstacle id must be a string or integer')
            displacement = b[0] - a[0]
            if np.array_equal(b[1] - a[1], displacement):
                contact = _contact(start, end - displacement, a[0], a[1], self.radius)
                model = 'exact_translating_aabb'
            else:
                contact = _contact(start, end, np.minimum(a[0], b[0]), np.maximum(a[1], b[1]), self.radius)
                model = 'conservative_swept_aabb_for_changing_bounds'
            retain(contact, 'dynamic', identifier_value, model)
        blocked = first is not None
        # A fractional nextafter can still round to the same world coordinate.
        # Retreat by at most one micrometre along the original segment instead.
        distance = float(np.linalg.norm(end - start))
        retreat = min(1e-6, first * distance) if blocked else 0.
        fraction = (max(0., float(first - retreat / distance)) if distance > 0 else
                    max(0., float(np.nextafter(first, 0.)))) if blocked else 1.
        return dict(fraction=fraction, blocked=blocked, kind=kind, obstacle_id=identifier,
                    contact_fraction=first, collision_point=(start + (end - start) * first).tolist() if blocked else None,
                    collision_point_scope='evaluator_only_body_center_at_first_contact',
                    dynamic_model=approximation, **(flags if classify else {}))

    def clearpose(self, xyz, *, dynamic_obstacles=()):
        """Whether a stationary body has strictly positive clearance."""
        return not self.sweep(xyz, xyz, dynamic_obstacles=dynamic_obstacles)['blocked']

    def clear_by(self, xyz, margin):
        """Whether a stationary body has static clearance greater than ``margin`` (the proxy and the world box only):
        the clearpose test of a body ``margin`` larger, on a shallow copy so this collider is never mutated."""
        probe = copy.copy(self)
        probe.radius = self.radius + float(margin)
        return not probe.sweep(xyz, xyz)['blocked']

    def segment_hits(self, start_xyz, end_xyz):
        """Zero-radius segment query against the frozen static proxy (no body radius, no margin).

        Serves a ray/scene-geometry query where the stage has no triangle mesh (static_mesh_segment
        on GS-only stages). Each maximal run of non-free cells (occupied or unknown) crossed by the
        segment contributes the point where the segment enters it; leaving the known grid box counts
        as a hit at the exit point, and a start outside the box is a hit at the start. Points are
        ordered from the start and lie strictly before the end. Cells the line only touches at a
        face, edge or corner may be reported, which is conservative.
        """
        start, end = _xyz(start_xyz), _xyz(end_xyz)
        direction = end - start
        if not np.any(direction):
            return []
        low, high = 0., 1.
        for axis in range(3):
            if direction[axis] == 0:
                if not self.origin[axis] <= start[axis] <= self.upper[axis]:
                    return [start.tolist()]
                continue
            a = (self.origin[axis] - start[axis]) / direction[axis]
            b = (self.upper[axis] - start[axis]) / direction[axis]
            low, high = max(low, min(a, b)), min(high, max(a, b))
        if low > 0. or low > high:
            return [start.tolist()]
        shape = np.asarray(self.states.shape, dtype=np.int64)
        size = self.voxel_size
        cell = np.clip(np.floor((start - self.origin) / size).astype(np.int64), 0, shape - 1)
        step = np.sign(direction).astype(np.int64)
        moving = direction != 0
        inverse = np.zeros(3)
        inverse[moving] = 1. / direction[moving]
        boundary = self.origin + (cell + (step > 0)) * size
        t_max = np.where(moving, (boundary - start) * inverse, np.inf)
        t_delta = np.where(moving, size * np.abs(inverse), np.inf)
        hits, t, free_before, stop = [], 0., True, min(1., high)
        while True:
            free = self.states[tuple(cell)] == FREE
            if free_before and not free:
                hits.append(t)
            free_before = free
            axis = int(np.argmin(t_max))
            t = float(t_max[axis])
            if t >= stop:
                break
            cell[axis] += step[axis]
            if not 0 <= cell[axis] < shape[axis]:
                break
            t_max[axis] += t_delta[axis]
        if high < 1. and free_before:
            hits.append(high)
        return [(start + direction * value).tolist() for value in hits if value < 1.]
