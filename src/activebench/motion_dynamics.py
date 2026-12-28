"""Embodiment dynamics limits enforced by the platform (``motion.dynamics``, models jerk_limited_bspline_v2 (default), v3 and v4).

Declared once per episode: linear acceleration / braking cap A, linear
jerk J, control onset delay tau, yaw / camera-pitch angular acceleration, and the corner (blend) policy. Without the
block the historical constant-rate kinematics run unchanged.

Executed motion (planned when the commanded motion changes, never per control tick, so the executed path does not
depend on owner-loop jitter):

- a leg is one prepared (path, duration); translation legs (> 1e-4 m) form translation runs whose interior vertices
  are merged (collinear, same rotation per metre), blended (deflection <= max_deflection) or rest vertices;
- the executed position of a translation run is one uniform cubic B-spline through a control polygon with inserted
  points near blended vertices (bspline_c2_v1, built in (x, y, z, yaw, pitch) as in v1; only x, y, z are executed):
  exactly on the commanded line away from corners, within max_deviation of the commanded polyline near them,
  curvature continuous everywhere;
- its speed profile is planned on executed arc length with piecewise-constant jerk per piece from translation terms
  only: straight pieces at their own leg's timing cap, curved pieces with a curvature / jerk limited cap and
  tangential bounds (geometric_budget_fraction) and their own leg's timing cap (curved segments split at the
  waypoints' sync stations), so |a| <= A (total, incl. lateral) and |j| <= J; a = 0 at piece junctions;
- yaw and pitch are their own axes (v2): each a C1 function of executed time with
  piecewise-constant angular acceleration that reaches every commanded waypoint's angle exactly when the translation
  passes that waypoint, within the declared angular rate and acceleration; where the angular limits need more time
  the synchroniser slows that leg and up to two neighbours on each side (tapered), then speeds legs with slack back
  up, with neighbourhood and whole-run scaling fallbacks (rotation-dominant legs execute at the angular limits); its
  work per candidate plan is bounded (SYNC_WORK_BUDGET leg-rounds); beyond it, or when its rounds end (or stall)
  without a synchronised plan, a run from rest takes the closed-form uniform time scaling and a join is infeasible;
- in-place rotations, dwells, scans and takeoff profiles keep their exact geometry; runs meet at rest;
- a stop (hover while moving, TTL / lease end, cancel, the look-ahead safety net) is the minimum-distance stop along
  the committed path under each piece's own bounds, each rotation axis braking on its own at its full angular
  acceleration; a supersession while moving either joins the new polyline from the current state (G2 in translation,
  rotation rates continuous; an inherited rotation rate that would carry the axis past both commands is braked at
  the full angular acceleration first) or brakes to rest first, whichever completes first; a supersession while only
  the rotation axes move (a stop's rotation tail) starts from rest in translation with the axes continuing;
- v3/v4 (Q1, reachable_join_candidates): where that translation join is infeasible, the handover joins
  the first reachable kept waypoint of the new polyline instead, skipping leading waypoints that lie behind the vehicle
  or inside its stopping distance (within the declared cut distance); brake-then-start remains the fallback and the
  earliest finish still decides. v2 executes every command exactly as before.
- v4 adds absolute target pitch saturation in the runner and hard continuous pitch certification here.
  Historical v2/v3 remain warn-only.

Pure numpy; imports no runner code. Angular jerk is not declared: rotation profiles may step their angular
acceleration.
"""
from dataclasses import dataclass
import bisect
import math

import numpy as np

MODEL = 'jerk_limited_bspline_v2'
# v2 stays loadable and executes exactly as it did; v3 adds the Q1
# handover (reachable_join_candidates) and nothing else
MODEL_V2 = MODEL
MODEL_V3 = 'jerk_limited_bspline_v3'
MODEL_V4 = 'jerk_limited_bspline_v4'
MODELS = (MODEL_V2, MODEL_V3, MODEL_V4)
# v1 carried yaw / pitch as functions of executed arc length and capped curved pieces by their neighbours' timing
# caps (heading turns over millimetres crawled)
RETIRED_MODELS = ('jerk_limited_bspline_v1',)
CORNER_POLICY = 'bspline_c2_v1'
DEFAULTS = dict(max_acceleration_m_s2=5.0, max_jerk_m_s3=10.0, control_delay_s=0.1,
                max_yaw_acceleration_deg_s2=30.0, max_pitch_acceleration_deg_s2=30.0)
CORNER_DEFAULTS = dict(max_deviation_m=0.03, max_cut_distance_m=0.5, max_deflection_deg=60.0,
                       geometric_budget_fraction=0.5)
FIELDS = tuple(DEFAULTS)
CORNER_FIELDS = tuple(CORNER_DEFAULTS)
# (low, high, low exclusive, high exclusive)
RANGES = dict(max_acceleration_m_s2=(.5, 20., False, False), max_jerk_m_s3=(.5, 1000., False, False),
              control_delay_s=(0., .5, False, False), max_yaw_acceleration_deg_s2=(0., 3600., True, False),
              max_pitch_acceleration_deg_s2=(0., 3600., True, False),
              max_deviation_m=(0., .2, True, False), max_cut_distance_m=(0., 5., True, False),
              max_deflection_deg=(0., 120., False, False), geometric_budget_fraction=(0., 1., True, True))
BASIS = ('PX4 MPC_ACC_HOR_MAX 5 m/s^2; PX4 '
         'emergency braking jerk 1 g/s; Agilicious arXiv 2307.06100 35-40 ms dead time + 39 ms motor time constant; '
         'PX4 waypoint acceptance-radius corner smoothing, ArduPilot WP_RADIUS S-curves')
PROFILE = 'jerk_limited_piecewise_v1'
REST_V = 1e-9       # |v| (m/s), |omega| (rad/s) and |a| at or below this are at rest
ZERO_LEG = 1e-9     # a leg with L and |dyaw|, |dpitch| at or below this is a rest dwell
TRANSLATION_M = 1e-4  # LOOKAHEAD_MOVING_M: legs at or below this translation are rotations / micro legs, never blended
COLLINEAR_RAD = 1e-6
SAME_SLOPE = 1e-9
LIMIT_REL, LIMIT_ABS = 1e-9, 1e-12
BOUND_MARGIN = 1.05  # sampled curvature / rotation maxima of a curved segment are inflated by this factor
SAMPLES = 33         # samples per part of a B-spline segment for maxima and the deviation check
PARTS = 1            # bound parts per curved segment (4 parts: corners up to 1 % faster, dense arcs 22 % slower)
MERGE_RATIO = .8
REFINE_ROUNDS = 4


def _check_number(name, value, label='motion.dynamics'):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('%s %s must be a finite number' % (label, name))
    low, high, low_open, high_open = RANGES[name]
    if value > high or value < low or (low_open and value <= low) or (high_open and value >= high):
        raise ValueError('%s %s must be in %s%g, %g%s' % (label, name, '(' if low_open else '[', low, high,
                                                           ')' if high_open else ']'))
    return float(value)


def stop_time_distance(v, A, J):
    """Jerk-limited stop from speed v with zero initial acceleration: (time, distance, peak deceleration)."""
    v = abs(float(v))
    if v <= 0.:
        return 0., 0., 0.
    if math.isinf(J):
        return v / A, v * v / (2. * A), A
    if v <= A * A / J:
        return 2. * math.sqrt(v / J), v * math.sqrt(v / J), math.sqrt(v * J)
    return v / A + A / J, v * v / (2. * A) + v * A / (2. * J), A


@dataclass(frozen=True)
class MotionDynamics:
    """The declared embodiment dynamics limits (SI properties A, J, tau, yaw/pitch acceleration in rad/s^2) and the
    corner policy (e_max, d_max, delta_max in rad, beta)."""

    max_acceleration_m_s2: float = DEFAULTS['max_acceleration_m_s2']
    max_jerk_m_s3: float = DEFAULTS['max_jerk_m_s3']
    control_delay_s: float = DEFAULTS['control_delay_s']
    max_yaw_acceleration_deg_s2: float = DEFAULTS['max_yaw_acceleration_deg_s2']
    max_pitch_acceleration_deg_s2: float = DEFAULTS['max_pitch_acceleration_deg_s2']
    corner_max_deviation_m: float = CORNER_DEFAULTS['max_deviation_m']
    corner_max_cut_distance_m: float = CORNER_DEFAULTS['max_cut_distance_m']
    corner_max_deflection_deg: float = CORNER_DEFAULTS['max_deflection_deg']
    corner_geometric_budget_fraction: float = CORNER_DEFAULTS['geometric_budget_fraction']
    model: str = MODEL
    corner_policy: str = CORNER_POLICY

    def __post_init__(self):
        if self.model in RETIRED_MODELS:
            raise ValueError('motion.dynamics model %s is retired (rotation coupled to arc length; heading turns '
                             'crawled): declare %s and re-fly; old flights replay from their frozen source'
                             % (self.model, MODEL))
        if self.model not in MODELS:
            raise ValueError('motion.dynamics model must be one of ' + ', '.join(MODELS))
        if self.corner_policy != CORNER_POLICY:
            raise ValueError('motion.dynamics corner policy must be ' + CORNER_POLICY)
        for name in FIELDS:
            object.__setattr__(self, name, _check_number(name, getattr(self, name)))
        for name in CORNER_FIELDS:
            object.__setattr__(self, 'corner_' + name,
                               _check_number(name, getattr(self, 'corner_' + name), 'motion.dynamics corner'))

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict):
            raise ValueError('motion.dynamics must be a mapping')
        unknown = set(payload) - set(FIELDS) - {'model', 'corner'}
        if unknown:
            raise ValueError('unknown motion.dynamics fields: ' + ', '.join(sorted(map(str, unknown))))
        if 'model' not in payload:
            raise ValueError('motion.dynamics requires model: ' + ' or '.join(MODELS))
        corner = payload.get('corner')
        if not isinstance(corner, dict):
            raise ValueError('motion.dynamics requires a corner mapping with policy: ' + CORNER_POLICY)
        unknown = set(corner) - set(CORNER_FIELDS) - {'policy'}
        if unknown:
            raise ValueError('unknown motion.dynamics corner fields: ' + ', '.join(sorted(map(str, unknown))))
        if 'policy' not in corner:
            raise ValueError('motion.dynamics corner requires policy: ' + CORNER_POLICY)
        values = {k: v for k, v in payload.items() if k != 'corner'}
        values.update({'corner_' + k: v for k, v in corner.items() if k != 'policy'})
        return cls(corner_policy=corner['policy'], **values)

    @property
    def join_reachable(self):
        """Q1 (v3): an infeasible in-motion join may skip leading waypoints to the first reachable one."""
        return self.model in (MODEL_V3, MODEL_V4)

    @property
    def A(self):
        return self.max_acceleration_m_s2

    @property
    def J(self):
        return self.max_jerk_m_s3

    @property
    def tau(self):
        return self.control_delay_s

    @property
    def yaw_acceleration(self):
        return math.radians(self.max_yaw_acceleration_deg_s2)

    @property
    def pitch_acceleration(self):
        return math.radians(self.max_pitch_acceleration_deg_s2)

    @property
    def e_max(self):
        return self.corner_max_deviation_m

    @property
    def d_max(self):
        return self.corner_max_cut_distance_m

    @property
    def delta_max(self):
        return math.radians(self.corner_max_deflection_deg)

    @property
    def beta(self):
        return self.corner_geometric_budget_fraction

    def declaration(self):
        """The YAML block (motion.dynamics) this object was declared by."""
        return dict(model=self.model, **{name: getattr(self, name) for name in FIELDS},
                    corner=dict(policy=self.corner_policy,
                                **{name: getattr(self, 'corner_' + name) for name in CORNER_FIELDS}))

    def protocol_fields(self):
        """The optional all-or-none group of activebench_embodiment_limits_v1 (SI units)."""
        return dict(motion_dynamics_model=self.model, max_acceleration_m_s2=self.A, max_jerk_m_s3=self.J,
                    control_delay_s=self.tau, max_yaw_acceleration_rad_s2=self.yaw_acceleration,
                    max_pitch_acceleration_rad_s2=self.pitch_acceleration, corner_policy=self.corner_policy,
                    corner_max_deviation_m=self.e_max, corner_max_cut_distance_m=self.d_max,
                    corner_max_deflection_rad=self.delta_max,
                    corner_geometric_budget_fraction=self.beta)

    def to_dict(self, speed=None, yaw_rate=None, pitch_rate=None):
        """Declaration plus derived receipt values (stops from the limits, two-leg corner caps)."""
        result = self.declaration()
        if speed is not None:
            t, d, peak = stop_time_distance(speed, self.A, self.J)
            result['stop_from_max_speed'] = dict(speed_m_s=float(speed), onset_delay_s=self.tau, brake_s=t,
                time_s=self.tau + t, distance_m=float(speed) * self.tau + d, peak_deceleration_m_s2=peak)
        if yaw_rate is not None:
            t, d, _ = stop_time_distance(yaw_rate, self.yaw_acceleration, math.inf)
            result['angular_stop_from_max_rate'] = dict(rate_deg_s=math.degrees(yaw_rate), onset_delay_s=self.tau,
                brake_s=t, time_s=self.tau + t, angle_deg=math.degrees(yaw_rate * self.tau + d))
        if speed is not None:
            result['corner_caps_two_1m_legs'] = corner_reference(self, speed, yaw_rate or math.pi / 3,
                                                                 pitch_rate or math.pi / 3)
        result['basis'] = BASIS
        return result


# --- one-dimensional piecewise-constant-jerk profiles --------------------------------------------------------------

def _step(q, v, a, j, dt):
    return (q + dt * (v + dt * (a / 2. + dt * j / 6.)), v + dt * (a + dt * j / 2.), a + dt * j)


class Profile1D:
    """q(t) on [0, duration]: pieces of constant jerk. A piece may declare its start acceleration (a step), which only
    rotation runs (no declared angular jerk) use.

    Each piece keeps its planned duration dt: a piece is evaluated on [t0, t0 + dt] only (the rounding gap up to the
    next start t0' = fl(t0 + dt) holds its end state). Re-deriving dt as t0' - t0 adds up to half an ulp of t0, which a
    piece of jerk |j| turns into |j| ulp(t0) of acceleration: on a rotation run whose legs carry a nanometre
    translation (J_q = J / |dp/dq| ~ 1e11 rad/s^3) that is ~1e-5 rad/s^2 above the planned bound."""

    __slots__ = ('t0', 'dt', 'q0', 'v0', 'a0', 'j', 'duration', '_end', 'start')

    def __init__(self, q, v, a):
        self.t0, self.dt, self.q0, self.v0, self.a0, self.j = [], [], [], [], [], []
        self.duration = 0.
        self._end = (float(q), float(v), float(a))
        self.start = self._end

    def append(self, dt, j, a=None):
        q, v, a_end = self._end
        if a is not None:
            a_end = float(a)
        if dt <= 0.:
            self._end = (q, v, a_end)
            return
        self.t0.append(self.duration)
        self.dt.append(float(dt))
        self.q0.append(q)
        self.v0.append(v)
        self.a0.append(a_end)
        self.j.append(float(j))
        self.duration += float(dt)
        self._end = _step(q, v, a_end, float(j), float(dt))

    def extend(self, pieces):
        for piece in pieces:
            self.append(*piece)

    def settle(self, q=None, v=None, a=None):
        """Snap the end state (removes floating-point drift at planned junctions)."""
        end = list(self._end)
        for index, value in enumerate((q, v, a)):
            if value is not None:
                end[index] = float(value)
        self._end = tuple(end)

    @property
    def end(self):
        return self._end

    def state(self, t):
        """(q, v, a, j) at local time t (clamped to the profile)."""
        if not self.t0 or t >= self.duration:
            q, v, a = self._end
            return q, v, a, 0.
        t = max(0., float(t))
        index = max(0, bisect.bisect_right(self.t0, t) - 1)
        dt = min(t - self.t0[index], self.dt[index])
        j = self.j[index]
        q, v, a = _step(self.q0[index], self.v0[index], self.a0[index], j, dt)
        return q, v, a, j

    def pieces(self):
        """(t0, dt, q0, v0, a0, j) per piece (dt as planned)."""
        return list(zip(self.t0, self.dt, self.q0, self.v0, self.a0, self.j))

    def time_at(self, q_target):
        """Earliest local time at which the (non-decreasing) q reaches q_target."""
        if not self.t0 or q_target <= self.q0[0]:
            return 0.
        if q_target >= self._end[0]:
            return self.duration
        index = max(0, bisect.bisect_right(self.q0, q_target) - 1)
        lo = self.t0[index]
        hi = self.t0[index + 1] if index + 1 < len(self.t0) else self.duration
        for _ in range(80):
            mid = (lo + hi) / 2.
            if self.state(mid)[0] < q_target:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-15:
                break
        return hi

    def times_at(self, targets):
        """time_at for sorted targets of a non-decreasing q: per piece a safeguarded Newton solve of the cubic."""
        result, index, n = [], 0, len(self.t0)
        for q_target in targets:
            if not self.t0 or q_target <= self.q0[0]:
                result.append(0.)
                continue
            if q_target >= self._end[0]:
                result.append(self.duration)
                continue
            while index + 1 < n and self.q0[index + 1] < q_target:
                index += 1
            t0, dt, q0, v0, a0, j = (self.t0[index], self.dt[index], self.q0[index], self.v0[index], self.a0[index],
                                     self.j[index])
            lo, hi = 0., dt
            tau = min(max((q_target - q0) / v0, 0.), dt) if v0 > 0. else .5 * dt
            for _ in range(100):
                q, v, _ = _step(q0, v0, a0, j, tau)
                f = q - q_target
                if f < 0.:
                    lo = tau
                else:
                    hi = tau
                if abs(f) <= 1e-15 * max(1., abs(q_target)) or hi - lo <= 1e-15 * max(1., t0):
                    break
                step = tau - f / v if v > 0. else .5 * (lo + hi)
                tau = step if lo < step < hi else .5 * (lo + hi)
            result.append(t0 + min(max(tau, 0.), dt))
        return result

    def maxima(self, t_from=0., t_to=None):
        """Exact max |v|, |a|, |j| over [t_from, t_to]."""
        t_to = self.duration if t_to is None else min(t_to, self.duration)
        vmax = amax = jmax = 0.
        state = self.state(t_from)
        vmax, amax = abs(state[1]), abs(state[2])
        for t0, dt, q0, v0, a0, j in self.pieces():
            left, right = max(t_from - t0, 0.), min(t_to - t0, dt)      # local, within the planned duration
            if right <= left:
                continue
            for t in (left, right):
                _, v, a = _step(q0, v0, a0, j, t)
                vmax, amax = max(vmax, abs(v)), max(amax, abs(a))
            if j != 0. and left < -a0 / j < right:
                _, v, _ = _step(q0, v0, a0, j, -a0 / j)
                vmax = max(vmax, abs(v))
            jmax = max(jmax, abs(j))
        return vmax, amax, jmax

    def extrema(self, t_from=0., t_to=None):
        """Exact ((min q, its time), (max q, its time)) over [t_from, t_to]: the ends and every interior rest of the
        rate (v = 0) on each piece."""
        t_to = self.duration if t_to is None else min(t_to, self.duration)
        q = self.state(t_from)[0]
        low, high = (q, float(t_from)), (q, float(t_from))
        for t0, dt, q0, v0, a0, j in self.pieces():
            left, right = max(t_from - t0, 0.), min(t_to - t0, dt)
            if right <= left:
                continue
            stamps = [left, right]
            if j != 0.:
                disc = a0 * a0 - 2. * j * v0
                if disc >= 0.:
                    root = math.sqrt(disc)
                    stamps += [(-a0 + root) / j, (-a0 - root) / j]
            elif a0 != 0.:
                stamps.append(-v0 / a0)
            for t in stamps:
                if left <= t <= right:
                    value = _step(q0, v0, a0, j, t)[0]
                    if value < low[0]:
                        low = (value, t0 + t)
                    if value > high[0]:
                        high = (value, t0 + t)
        if t_to >= self.duration:
            q = self._end[0]
            if q < low[0]:
                low = (q, self.duration)
            if q > high[0]:
                high = (q, self.duration)
        return low, high


def _integrate(v0, a0, pieces):
    q, v, a, T = 0., float(v0), float(a0), 0.
    for dt, j, a_start in pieces:
        if a_start is not None:
            a = a_start
        q, v, a = _step(q, v, a, j, dt)
        T += dt
    return T, q, v, a


def _largest_at_most(f, lo, hi, target, flo=None, fhi=None):
    """Largest x in [lo, hi] (to ~1e-13 relative) with f(x) <= target for a nondecreasing f with f(lo) <= target <
    f(hi): Illinois regula falsi with a bisection safeguard (deterministic)."""
    flo = (f(lo) if flo is None else flo) - target
    fhi = (f(hi) if fhi is None else fhi) - target
    side, width = 0, hi - lo
    for iteration in range(200):
        if hi - lo <= 1e-13 * max(1., abs(hi)) + 1e-300:
            break
        if iteration % 3 == 2 and hi - lo > .5 * width:
            x = .5 * (lo + hi)
            width = hi - lo
        else:
            x = (lo * fhi - hi * flo) / (fhi - flo) if fhi != flo else .5 * (lo + hi)
            if not lo < x < hi:
                x = .5 * (lo + hi)
        if iteration % 3 == 0:
            width = hi - lo
        fx = f(x) - target
        if fx <= 0.:
            lo, flo = x, fx
            if side == -1:
                fhi /= 2.
            side = -1
        else:
            hi, fhi = x, fx
            if side == 1:
                flo /= 2.
            side = 1
    return lo


def velocity_change(v0, a0, v1, A, J):
    """Time-optimal change from (v0, a0) to (v1, a = 0) with |a| <= A, |j| <= J: pieces (dt, jerk, start accel)."""
    if math.isinf(J):
        dv = v1 - v0
        if abs(dv) <= 1e-15:
            return [(0., 0., 0.)]
        return [(abs(dv) / A, 0., math.copysign(A, dv)), (0., 0., 0.)]
    vb = v0 + a0 * abs(a0) / (2. * J)
    s = 1. if v1 >= vb else -1.
    w0, b0, w1 = s * v0, s * a0, s * v1
    ap = min(A, math.sqrt(max(J * (w1 - w0) + b0 * b0 / 2., 0.)))
    ap = max(ap, b0)
    t1 = max((ap - b0) / J, 0.)
    t3 = ap / J
    t2 = max((w1 - w0 - (ap * ap - b0 * b0) / (2. * J) - ap * ap / (2. * J)) / ap, 0.) if ap > 0. else 0.
    return [p for p in ((t1, s * J, None), (t2, 0., None), (t3, -s * J, None)) if p[0] > 0.]


def stop(v0, a0, A, J):
    """Minimum-distance stop from (v0 >= 0, a0) without reversal."""
    if not math.isinf(J) and a0 < 0. and v0 < a0 * a0 / (2. * J) - 1e-9:
        raise RuntimeError('stop from a state that would reverse (v %.3g, a %.3g)' % (v0, a0))
    return velocity_change(v0, a0, 0., A, J)


def change_distance(v1, v2, A, J):
    """(time, distance) of a change v1 -> v2 with a = 0 at both ends."""
    delta = abs(v2 - v1)
    if delta <= 0.:
        return 0., 0.
    if math.isinf(J):
        T = delta / A
    elif delta <= A * A / J:
        T = 2. * math.sqrt(delta / J)
    else:
        T = delta / A + A / J
    return T, (v1 + v2) * T / 2.


def _vb(v, a, J):
    return v if math.isinf(J) else v + a * abs(a) / (2. * J)


def _change_extent(v0, a0, v1, A, J):
    return _integrate(v0, a0, velocity_change(v0, a0, v1, A, J))[1]


def plan_leg(L, v_in, a_in, v_out, c, A, J):
    """Pieces covering exactly L from (v_in, a_in) to (v_out, 0) with cruise speed vp <= c (the initial
    deceleration of a vehicle faster than c excepted); None when infeasible."""
    def f(vp):
        return _change_extent(v_in, a_in, vp, A, J) + change_distance(vp, v_out, A, J)[1]
    tol = 1e-12 * max(1., L)
    vb = _vb(v_in, a_in, J)
    lo = max(vb, v_out)
    vp = None
    if lo <= c * (1. + 1e-12) + 1e-15 and f(min(lo, c)) <= L + tol:
        lo = min(lo, c)
        f_c = f(c)
        if f_c <= L + tol:
            vp = c
        else:
            vp = _largest_at_most(f, lo, c, L, fhi=f_c)
    elif vb > v_out:
        for candidate in (c, v_out):
            if candidate < vb and f(candidate) <= L + tol and (candidate > 1e-12 or L - f(candidate) <= tol):
                vp = candidate
                break
    if vp is None:
        return None
    rest = L - f(vp)
    if rest < -tol:
        return None
    if vp <= 1e-12:
        if rest > tol:
            return None
        cruise = 0.
    else:
        cruise = max(rest, 0.) / vp
    return velocity_change(v_in, a_in, vp, A, J) + [(cruise, 0., 0.)] + velocity_change(vp, 0., v_out, A, J)


def _reach_down(v_next, L, cap, A, J):
    """Largest v in [v_next, cap] that decelerates to v_next within L."""
    if cap <= v_next:
        return cap
    d_cap = change_distance(cap, v_next, A, J)[1]
    if d_cap <= L:
        return cap
    return _largest_at_most(lambda v: change_distance(v, v_next, A, J)[1], v_next, cap, L, flo=0., fhi=d_cap)


def _reach_up(v_prev, a_prev, L, hi, A, J):
    """Largest v <= hi reachable from (v_prev, a_prev) within L (hi itself when no acceleration is needed)."""
    vb = _vb(v_prev, a_prev, J)
    if hi <= vb:
        return hi

    def d(v):
        return _change_extent(v_prev, a_prev, v, A, J)
    d_hi = d(hi)
    if d_hi <= L:
        return hi
    d_vb = d(vb)
    if d_vb > L:
        return vb
    return _largest_at_most(d, vb, hi, L, flo=d_vb, fhi=d_hi)


def plan_chain(pieces, v_in=0., a_in=0., *, junctions=None):
    """Profile1D (q from 0) through pieces [(Q, c, A, J[, curved])] from (v_in, a_in) to rest at their end, a = 0 at
    every junction; None when the first piece cannot be planned from this state (including a start above the cap of a
    curved first piece, whose bounds only hold for v <= c_dyn, and an accelerating start whose speed would peak above
    it: zeroing a_in at the piece's own jerk J_t reaches v_in + a_in |a_in| / (2 J_t); and a decelerating start whose
    speed would reverse on the way: on the final +J ramp of a stop v_in = a_in^2 / (2 J), so a curved first piece with
    J_t < J would back up along the path). `junctions` (a list) receives the local time at each piece end."""
    if len(pieces[0]) > 4 and pieces[0][4] and \
            max(v_in, _vb(v_in, a_in, pieces[0][3])) > pieces[0][-1] * (1. + 1e-9) + 1e-12:
        return None
    if a_in < 0. and _vb(v_in, a_in, pieces[0][3]) < -1e-12:
        return None
    if abs(a_in) > pieces[0][2] * (1. + 1e-9) + 1e-12:
        return None
    pieces = [p[:4] for p in pieces]
    n = len(pieces)
    u = [0.] * (n + 1)
    u[0] = float(v_in)
    for i in range(n - 1, 0, -1):
        Q, c, A, J = pieces[i]
        u[i] = _reach_down(u[i + 1], Q, min(pieces[i - 1][1], c), A, J)
    for i in range(1, n):
        Q, c, A, J = pieces[i - 1]
        u[i] = min(u[i], _reach_up(u[i - 1], a_in if i == 1 else 0., Q, u[i], A, J))
    profile = Profile1D(0., v_in, a_in)
    total = 0.
    for i, (Q, c, A, J) in enumerate(pieces):
        legs = plan_leg(Q, u[i], a_in if i == 0 else 0., u[i + 1], c, A, J)
        if legs is None:
            if i == 0:
                return None
            raise RuntimeError('motion plan piece %d of %d could not be planned (Q %.6g, %.6g -> %.6g, cap %.6g)'
                               % (i, n, Q, u[i], u[i + 1], c))
        profile.extend(legs)
        total += Q
        q, v, a = profile.end
        if (abs(q - total) > 1e-9 * max(1., total) or abs(v - u[i + 1]) > 1e-9 * max(1., u[i + 1])
                or (not math.isinf(J) and abs(a) > 1e-9)):
            raise RuntimeError('motion plan does not reach its piece end (q %.12g of %.12g, v %.3g, a %.3g)'
                               % (q, total, v, a))
        profile.settle(q=total, v=u[i + 1], a=0.)
        if junctions is not None:
            junctions.append(profile.duration)
    return profile


def plan_run(legs, v_in, a_in, A, J):
    """v0 single-bound run: plan_chain with the same (A, J) on every piece."""
    return plan_chain([(Q, c, A, J) for Q, c in legs], v_in, a_in)


def stop_profile(q0, v0, a0, A, J):
    profile = Profile1D(q0, v0, a0)
    profile.extend(stop(max(v0, 0.), a0, A, J))
    q, v, a = profile.end
    if abs(v) > 1e-9 or (not math.isinf(J) and abs(a) > 1e-9):
        raise RuntimeError('stop profile does not end at rest (v %.3g, a %.3g)' % (v, a))
    profile.settle(v=0., a=0.)
    return profile


def chain_stop(pieces, v, a, *, scale=None):
    """Minimum-distance stop from (v, a) over pieces [(Q, c, A, J)] (the first starting at the current state): inside
    the first piece with its own bounds (closed form), else at the lowest junction speed each later piece allows
    (a = 0 at junctions, each piece's own bounds; the minimum of plan_chain over a free end). Returns
    (Profile1D from q = 0, distance).

    `scale` is the absolute station of the committed plan's far end (the executed chain length): plan_chain lets a
    piece end miss its station by up to 1e-9 max(1, station) before it snaps it, so a state sampled on a planned
    final ramp may need that much more than the remaining length; extents are tested against that tolerance."""
    pieces = [p[:4] for p in pieces]
    tol = 1e-9 * max(1., sum(p[0] for p in pieces) if scale is None else float(scale))
    Q0, c0, A0, J0 = pieces[0]
    first = stop(max(v, 0.), a, A0, J0)
    extent = _integrate(v, a, first)[1]
    profile = Profile1D(0., v, a)
    if extent <= Q0 + 1e-12 * max(1., Q0) or len(pieces) == 1:
        if extent > Q0 + tol:
            raise RuntimeError('stop leaves the committed pieces')
        profile.extend(first)
        profile.settle(v=0., a=0.)
        return profile, profile.end[0]
    # the first piece is crossed: exit it at the lowest speed it allows, a = 0
    exit_v, exit_pieces = _lowest_exit(v, a, Q0, A0, J0, tol)
    profile.extend(exit_pieces)
    _absorb(profile, Q0, exit_v)
    total = Q0
    current = exit_v
    for index, (Q, c, A, J) in enumerate(pieces[1:], 1):
        if current > c + 1e-9 * max(1., c):     # the plan's junction tolerance (plan_chain settle)
            raise RuntimeError('stop enters piece %d above its cap (%.6g > %.6g)' % (index, current, c))
        T, d = change_distance(current, 0., A, J)
        if d <= Q + 1e-12 * max(1., Q) or index == len(pieces) - 1:
            if d > Q + tol:
                raise RuntimeError('stop leaves the committed pieces')
            profile.extend(velocity_change(current, 0., 0., A, J))
            profile.settle(q=total + d, v=0., a=0.)
            return profile, total + d
        nxt = _lowest_change(current, Q, A, J)
        profile.extend(velocity_change(current, 0., nxt, A, J))
        total += Q
        _absorb(profile, total, nxt)
        current = nxt
    raise RuntimeError('stop did not reach rest')


def _absorb(profile, q_target, v):
    """Close a solver residual (<= ~1e-12 m) by a short cruise, then snap the junction state."""
    q = profile.end[0]
    if q_target - q > 0. and v > 1e-12:
        profile.append((q_target - q) / v, 0., 0.)
    profile.settle(q=q_target, v=v, a=0.)


def _zero_acceleration(v, a, A, J):
    """The pieces that only zero a (v -> vb): the single jerk ramp in closed form. velocity_change(v, a, vb) reaches
    it through the square root of a discriminant that cancels to rounding there, which adds a spurious ramp of
    ~1e-9 m extent."""
    if math.isinf(J) or _vb(v, a, J) < 0.:
        return velocity_change(v, a, max(_vb(v, a, J), 0.), A, J)
    return [(abs(a) / J, -math.copysign(J, a), None)] if a != 0. else []


def _lowest_exit(v, a, Q, A, J, tol=None):
    """(x, pieces): the lowest x >= 0 with extent(velocity_change(v, a, x)) <= Q and the pieces reaching it. The
    extent is smallest at x = vb (only zeroing a) and exceeds the full-stop extent (> Q here) below the root, so the
    feasible set is [x*, vb].

    On the final jerk ramp of a planned deceleration into a junction the committed plan itself only zeroes a, so the
    extent at vb equals Q up to the plan's settle drift (plan_chain snaps piece ends within 1e-9 max(1, station);
    `tol`, default 1e-9 max(1, Q)): within it vb is the exit (the caller snaps the junction); only a real excess
    raises."""
    vb = max(_vb(v, a, J), 0.)
    zero = _zero_acceleration(v, a, A, J)
    extent = _integrate(v, a, zero)[1]
    if extent > Q + (1e-9 * max(1., Q) if tol is None else tol):
        raise RuntimeError('stop cannot zero its acceleration inside the committed piece')
    if extent >= Q:
        return vb, zero
    lo, hi = 0., vb
    for _ in range(200):
        mid = .5 * (lo + hi)
        if _change_extent(v, a, mid, A, J) <= Q:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-14 * max(1., hi):
            break
    if hi == vb:
        return vb, zero
    return hi, velocity_change(v, a, hi, A, J)


def _lowest_change(v, Q, A, J):
    """Lowest x in [0, v] with change_distance(v, x) <= Q."""
    lo, hi = 0., v
    for _ in range(200):
        mid = .5 * (lo + hi)
        if change_distance(v, mid, A, J)[1] <= Q:
            hi = mid
        else:
            lo = mid
        if hi - lo <= 1e-14 * max(1., hi):
            break
    return hi


# --- legs ----------------------------------------------------------------------------------------------------------

def _wrap(angle):
    return float((angle + math.pi) % (2. * math.pi) - math.pi)


class Leg:
    """One prepared leg (path, duration). kind: translation (> 1e-4 m), rotation (in-place turn or scan; q = the
    dominant angle), micro (translation <= 1e-4 m without rotation; q = arc length, never blended) or zero (dwell)."""

    __slots__ = ('path', 'duration', 'kind', 'Q', 'L', 'dp', 'u', 'dyaw', 'dpitch', 'k_yaw', 'k_pitch', 'cap',
                 'dp_dq', 'dyaw_dq', 'dpitch_dq')

    def __init__(self, path, duration):
        self.path, self.duration = path, float(duration)
        if getattr(path, 'is_scan', False):
            yaw = float(path.yaw_rad)
            self.kind, self.Q, self.L = 'rotation', abs(yaw), 0.
            self.dp, self.u, self.dyaw, self.dpitch = np.zeros(3), np.zeros(3), yaw, 0.
            self.dp_dq, self.dyaw_dq, self.dpitch_dq = np.zeros(3), math.copysign(1., yaw), 0.
        else:
            if getattr(path, 'profile', None) is not None or len(getattr(path, '_verts', ((), ()))) > 2:
                raise ValueError('motion dynamics legs must be straight free-flight or scan paths')
            dp = np.asarray(path.target.position, float) - np.asarray(path.start.position, float)
            L = float(np.linalg.norm(dp))
            dyaw, dpitch = _wrap(path.target.yaw - path.start.yaw), float(path.target.pitch - path.start.pitch)
            self.dp, self.L, self.dyaw, self.dpitch = dp, L, dyaw, dpitch
            self.u = dp / L if L > 0. else np.zeros(3)
            rotation = max(abs(dyaw), abs(dpitch))
            if L > TRANSLATION_M or (L > ZERO_LEG and rotation <= ZERO_LEG):
                self.kind = 'translation' if L > TRANSLATION_M else 'micro'
                self.Q = L
                self.dp_dq, self.dyaw_dq, self.dpitch_dq = dp / L, dyaw / L, dpitch / L
            elif rotation > ZERO_LEG:
                self.kind, self.Q = 'rotation', rotation
                self.dp_dq, self.dyaw_dq, self.dpitch_dq = dp / rotation, dyaw / rotation, dpitch / rotation
            else:
                self.kind, self.Q = 'zero', 0.
                self.dp_dq, self.dyaw_dq, self.dpitch_dq = np.zeros(3), 0., 0.
        self.k_yaw = self.dyaw / self.L if self.L > 0. and self.kind == 'translation' else 0.
        self.k_pitch = self.dpitch / self.L if self.L > 0. and self.kind == 'translation' else 0.
        if self.kind != 'zero' and not self.duration > 0.:
            raise ValueError('a moving leg needs a positive duration')
        self.cap = self.Q / self.duration if self.kind != 'zero' else 0.

    def pose(self, q_local):
        if q_local >= self.Q * (1. - 1e-14):
            return self.path.target.copy()
        return self.path.pose_at(max(0., q_local) / self.Q)

    def bounds(self, dynamics):
        """(Aq, Jq): q-acceleration and q-jerk bounds of a run of this key (linear terms through |dp/dq|)."""
        limits = [(abs(self.dyaw_dq), dynamics.yaw_acceleration), (abs(self.dpitch_dq), dynamics.pitch_acceleration)]
        lin = float(np.linalg.norm(self.dp_dq))
        if lin > 0.:
            limits.append((lin, dynamics.A))
        Aq = min(lim / k for k, lim in limits if k > 0.)
        Jq = dynamics.J / lin if lin > 0. else math.inf
        return Aq, Jq

    def key(self):
        return (self.kind, self.dp_dq, self.dyaw_dq, self.dpitch_dq)


def _same_k(a, b):
    return abs(a - b) <= SAME_SLOPE * max(1., abs(a)) and np.sign(a) == np.sign(b)


def same_run(a, b):
    """v0 rule (rotation runs): legs a and b continue one another on one run (same key)."""
    if a.kind != b.kind or a.kind in ('zero', 'micro'):
        return False
    if float(np.dot(a.dp_dq, b.dp_dq)) < math.cos(COLLINEAR_RAD) * float(np.linalg.norm(a.dp_dq) * np.linalg.norm(b.dp_dq)):
        return False
    return _same_k(a.dyaw_dq, b.dyaw_dq) and _same_k(a.dpitch_dq, b.dpitch_dq)


def deflection(u_in, u_out):
    return math.acos(max(-1., min(1., float(np.dot(u_in, u_out)))))


def vertex_class(a, b, dynamics):
    """'merge', 'blend' or 'rest' for the vertex between consecutive legs a and b."""
    if a.kind != 'translation' or b.kind != 'translation':
        return 'rest'
    delta = deflection(a.u, b.u)
    slopes_equal = abs(a.k_yaw - b.k_yaw) <= SAME_SLOPE and abs(a.k_pitch - b.k_pitch) <= SAME_SLOPE
    if delta <= COLLINEAR_RAD and slopes_equal:
        return 'merge'
    if dynamics.delta_max > 0. and delta <= dynamics.delta_max:
        return 'blend'
    return 'rest'


# --- B-spline chains -----------------------------------------------------------------------------------------------

_M = np.array([[-1., 3., -3., 1.], [3., -6., 3., 0.], [-3., 0., 3., 0.], [1., 4., 1., 0.]]) / 6.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)
_KNOTS = 9


class _Line:
    """Collinear translation legs with equal rotation slopes (merged vertices): stations along it, exact leg poses."""

    def __init__(self, legs, start5):
        self.legs = list(legs)
        self.st = [0.]
        for leg in self.legs:
            self.st.append(self.st[-1] + leg.L)
        self.L = self.st[-1]
        self.v5 = [np.asarray(start5, float)]
        for leg in self.legs:
            self.v5.append(self.v5[-1] + np.r_[leg.dp, leg.dyaw, leg.dpitch])
        self.u = self.legs[0].u
        self.dir5 = np.r_[self.u, self.legs[0].k_yaw, self.legs[0].k_pitch]

    def leg_index(self, station):
        return min(max(bisect.bisect_right(self.st, station) - 1, 0), len(self.legs) - 1)

    def point5(self, station):
        i = self.leg_index(station)
        f = (station - self.st[i]) / self.legs[i].L
        return self.v5[i] + f * (self.v5[i + 1] - self.v5[i])

    def pose(self, station):
        i = self.leg_index(station)
        leg = self.legs[i]
        local = station - self.st[i]
        if i == len(self.legs) - 1 and local >= leg.L * (1. - 1e-14):
            return leg.path.target.copy()
        return leg.path.pose_at(min(max(local / leg.L, 0.), 1.))

    def cap_between(self, a, b):
        lo, hi = min(a, b), max(a, b)
        caps = [leg.cap for leg, s0, s1 in zip(self.legs, self.st, self.st[1:]) if s1 > lo - 1e-12 and s0 < hi + 1e-12]
        return min(caps) if caps else self.legs[self.leg_index(lo)].cap

    def on_line(self, value5, tol=1e-9):
        """Station when value5's position lies on this line's affine extension (within tol), else None (v2: rotation
        is not part of the executed geometry)."""
        rel = value5[:3] - self.v5[0][:3]
        station = float(rel @ self.u)
        if np.abs(self.v5[0][:3] + self.u * station - value5[:3]).max() <= tol:
            return station
        return None

    def distance(self, points):
        """Distance of 3-D points from this line's legs (segments)."""
        best = np.full(len(points), np.inf)
        for i, leg in enumerate(self.legs):
            a = self.v5[i][:3]
            ab = leg.dp
            t = np.clip(((points - a) @ ab) / float(ab @ ab), 0., 1.)
            best = np.minimum(best, np.linalg.norm(points - (a + t[:, None] * ab), axis=1))
        return best


class _CurvedSeg:
    """A curved uniform cubic B-spline segment: coefficients (power basis, 5 components), arc-length tables."""

    __slots__ = ('C', 'C1', 'C2', 'knot_u', 'knot_s', 'knot_ds', 'length', 'lines', 'cap', 'bounds', 'raw', 'parts',
                 'r4', 'Cr')

    def __init__(self, P):
        C = _M @ P
        self.C = C
        self.C1 = np.array([3. * C[0], 2. * C[1], C[2]])
        self.C2 = np.array([6. * C[0], 2. * C[1]])
        self.knot_u = np.linspace(0., 1., _KNOTS)
        ds = []
        s = [0.]
        for a, b in zip(self.knot_u, self.knot_u[1:]):
            s.append(s[-1] + self._arc(a, b))
        self.knot_s = np.array(s)
        self.knot_ds = np.array([self._speed(u) for u in self.knot_u])
        self.length = float(self.knot_s[-1])

    def value(self, u):
        C = self.C
        return ((C[0] * u + C[1]) * u + C[2]) * u + C[3]

    def d1(self, u):
        C1 = self.C1
        return (C1[0] * u + C1[1]) * u + C1[2]

    def d2(self, u):
        return self.C2[0] * u + self.C2[1]

    def d3(self):
        return self.C2[0]

    def _speed(self, u):
        return float(np.linalg.norm(self.d1(u)[:3]))

    def _arc(self, a, b):
        if b <= a:
            return 0.
        x = a + (_GL_X + 1.) * (b - a) / 2.
        d = (self.C1[0][None, :3] * x[:, None] + self.C1[1][None, :3]) * x[:, None] + self.C1[2][None, :3]
        return float((b - a) / 2. * (_GL_W @ np.linalg.norm(d, axis=1)))

    def u_of_s(self, s):
        if s <= 0.:
            return 0.
        if s >= self.length:
            return 1.
        k = min(max(int(np.searchsorted(self.knot_s, s, side='right')) - 1, 0), _KNOTS - 2)
        s0, s1 = self.knot_s[k], self.knot_s[k + 1]
        u0, u1 = self.knot_u[k], self.knot_u[k + 1]
        h = s1 - s0
        t = (s - s0) / h
        t2, t3 = t * t, t * t * t
        u = ((2. * t3 - 3. * t2 + 1.) * u0 + (t3 - 2. * t2 + t) * h / self.knot_ds[k]
             + (-2. * t3 + 3. * t2) * u1 + (t3 - t2) * h / self.knot_ds[k + 1])
        u = min(max(u, u0), u1)
        for _ in range(2):
            err = s0 + self._arc(u0, u) - s
            sp = self._speed(u)
            if sp <= 0.:
                break
            u = min(max(u - err / sp, u0), u1)
            if abs(err) <= 1e-13:
                break
        return u

    def set_stations(self, r4):
        """The commanded run stations of the segment's four control points (strictly increasing): r(u), the uniform
        cubic B-spline of them, maps the executed curve to the commanded polyline's stations (exact on straight
        segments, monotone everywhere)."""
        self.r4 = np.asarray(r4, float)
        self.Cr = _M @ self.r4

    def r_of_u(self, u):
        c = self.Cr
        return ((c[0] * u + c[1]) * u + c[2]) * u + c[3]

    def u_of_r(self, r):
        """The parameter u in [0, 1] with r(u) = r (safeguarded Newton on the monotone cubic)."""
        lo, hi = 0., 1.
        f_lo, f_hi = self.r_of_u(0.) - r, self.r_of_u(1.) - r
        if f_lo >= 0.:
            return 0.
        if f_hi <= 0.:
            return 1.
        c = self.Cr
        u = -f_lo / (f_hi - f_lo)
        for _ in range(60):
            f = self.r_of_u(u) - r
            if f > 0.:
                hi = u
            else:
                lo = u
            if abs(f) <= 1e-15 * max(1., abs(r)) or hi - lo <= 1e-15:
                break
            fp = (3. * c[0] * u + 2. * c[1]) * u + c[2]
            step = u - f / fp if fp > 0. else .5 * (lo + hi)
            u = step if lo < step < hi else .5 * (lo + hi)
        return u

    def s_of_u(self, u):
        """Executed arc length from the segment start to u."""
        if u <= 0.:
            return 0.
        if u >= 1.:
            return self.length
        k = min(int(u * (_KNOTS - 1)), _KNOTS - 2)
        return float(self.knot_s[k]) + self._arc(float(self.knot_u[k]), u)

    def derivatives(self, u):
        """Arc-length derivatives at u: (value5, T, p_ss, p_sss, rot_s (2), rot_ss (2))."""
        d1, d2, d3 = self.d1(u), self.d2(u), self.d3()
        p1, p2, p3 = d1[:3], d2[:3], d3[:3]
        sigma = float(np.linalg.norm(p1))
        T = p1 / sigma
        sigma1 = float(p1 @ p2) / sigma
        sigma2 = (float(p2 @ p2) + float(p1 @ p3) - sigma1 * sigma1) / sigma
        p_ss = (p2 - sigma1 * T) / (sigma * sigma)
        p_sss = (p3 - 3. * sigma * sigma1 * p_ss - sigma2 * T) / sigma ** 3
        r1, r2 = d1[3:], d2[3:]
        rot_s = r1 / sigma
        rot_ss = (r2 - sigma1 * rot_s) / (sigma * sigma)
        return self.value(u), T, p_ss, p_sss, rot_s, rot_ss

    def sample(self, n=SAMPLES, parts=PARTS):
        """Vectorized maxima of K, K1, Y1, Y2, P1, P2 over each of `parts` equal parameter ranges (n samples per
        range), and the sampled positions. Returns ([maxima per part], positions)."""
        u = np.concatenate([np.linspace(k / parts, (k + 1) / parts, n) for k in range(parts)])[:, None]
        C, C1, C2 = self.C, self.C1, self.C2
        val = ((C[0] * u + C[1]) * u + C[2]) * u + C[3]
        d1 = (C1[0] * u + C1[1]) * u + C1[2]
        d2 = C2[0] * u + C2[1]
        d3 = np.broadcast_to(C2[0], d1.shape)
        p1, p2, p3 = d1[:, :3], d2[:, :3], d3[:, :3]
        sigma = np.linalg.norm(p1, axis=1)
        T = p1 / sigma[:, None]
        sigma1 = np.einsum('ij,ij->i', p1, p2) / sigma
        sigma2 = (np.einsum('ij,ij->i', p2, p2) + np.einsum('ij,ij->i', p1, p3) - sigma1 ** 2) / sigma
        p_ss = (p2 - sigma1[:, None] * T) / (sigma ** 2)[:, None]
        p_sss = (p3 - 3. * (sigma * sigma1)[:, None] * p_ss - sigma2[:, None] * T) / (sigma ** 3)[:, None]
        normal = p_sss - np.einsum('ij,ij->i', p_sss, T)[:, None] * T
        rot_s = d1[:, 3:] / sigma[:, None]
        rot_ss = (d2[:, 3:] - sigma1[:, None] * rot_s) / (sigma ** 2)[:, None]
        values = dict(K=np.linalg.norm(p_ss, axis=1), K1=np.linalg.norm(normal, axis=1), Y1=np.abs(rot_s[:, 0]),
                      Y2=np.abs(rot_ss[:, 0]), P1=np.abs(rot_s[:, 1]), P2=np.abs(rot_ss[:, 1]), sigma_min=-sigma)
        result = []
        for k in range(parts):
            rows = slice(k * n, (k + 1) * n)
            maxima = {key: float(v[rows].max()) for key, v in values.items()}
            maxima['sigma_min'] = -maxima['sigma_min']
            result.append(maxima)
        return result, val[:, :3]


def curved_bounds(raw, cap, dynamics, motion):
    """(c, A_t, J_t, c_dyn) of a curved piece from inflated maxima (without the rotation terms: yaw and
    pitch are their own axes in v2). c_dyn is the dynamic cap the tangential bounds are derived at (speed limit,
    curvature and jerk terms); c = min(c_dyn, cap) is the cruise cap with the piece's timing cap. A vehicle may enter
    faster than a timing cap (it decelerates, as on straight legs), never faster than c_dyn."""
    A, J, beta = dynamics.A, dynamics.J, dynamics.beta
    K, K1 = (raw[k] * BOUND_MARGIN for k in ('K', 'K1'))
    caps = [float(motion.speed)]
    if K > 0.:
        caps.append(math.sqrt(beta * A / K))
    if K * K + K1 > 0.:
        caps.append((beta * J / (K * K + K1)) ** (1. / 3.))
    c = min(caps)
    geo_j = c ** 3 * (K * K + K1)
    tangential = [math.sqrt(max(A * A - (c * c * K) ** 2, 0.))]
    if K > 0. and c > 0.:
        tangential.append((J - geo_j) / (6. * c * K))
    A_t = min(tangential)
    J_t = J - geo_j - 3. * c * K * A_t
    if not (c > 0. and A_t > 0. and J_t > 0.):
        raise RuntimeError('curved piece without dynamic headroom (c %.3g, A_t %.3g, J_t %.3g)' % (c, A_t, J_t))
    return min(c, float(cap)), A_t, J_t, c


class ChainGeometry:
    """The executed path of one translation run: straight segments on the commanded legs, curved B-spline segments
    near blended vertices, the waypoints' sync stations on it, and the speed-profile pieces over executed arc length s
    (each within one commanded leg's timing cap)."""

    def __init__(self, lines, ctrl, members, caps, dynamics, motion, *, start_state=None, stations=None):
        self.lines = lines
        self.legs = [leg for line in lines for leg in line.legs]
        self.start_state = start_state
        self.line_offsets = [0.]
        self.line_leg0 = [0]
        for line in lines:
            self.line_offsets.append(self.line_offsets[-1] + line.L)
            self.line_leg0.append(self.line_leg0[-1] + len(line.legs))
        if stations is None:
            stations = [self.line_offsets[next(iter(m))] + m[next(iter(m))] for m in members]
        self.segs = []          # ('straight', line, st0, st1) | ('curved', _CurvedSeg, positions, j)
        self.seg_r = []         # commanded run-station range of each segment
        seg_s = [0.]
        for j in range(len(ctrl) - 3):
            common = set(members[j]).intersection(members[j + 1], members[j + 2], members[j + 3])
            if common:
                li = min(common)
                st = [members[j + k][li] for k in range(4)]
                st0 = (st[0] + 4. * st[1] + st[2]) / 6.
                st1 = (st[1] + 4. * st[2] + st[3]) / 6.
                if st1 - st0 <= 1e-15:
                    continue
                self.segs.append(('straight', li, st0, st1))
                self.seg_r.append((self.line_offsets[li] + st0, self.line_offsets[li] + st1))
                seg_s.append(seg_s[-1] + st1 - st0)
            else:
                seg = _CurvedSeg(np.asarray(ctrl[j:j + 4], float))
                if seg.length <= 1e-15:
                    continue
                seg.cap = math.inf          # v2: timing caps per commanded leg (_build_atoms), not per segment
                seg.set_stations(stations[j:j + 4])
                seg.lines = sorted(set().union(*members[j:j + 4]))
                parts, seg_positions = seg.sample()
                seg.raw = {key: max(part[key] for part in parts) for key in parts[0]}
                seg.bounds = curved_bounds(seg.raw, seg.cap, dynamics, motion)[:3]
                # per-part bounds over the arc-length ranges of u in [k / PARTS, (k + 1) / PARTS] (knot table at u = i / 8)
                step = (_KNOTS - 1) // PARTS
                seg.parts = [(float(seg.knot_s[k * step]), float(seg.knot_s[(k + 1) * step]),
                              curved_bounds(part, seg.cap, dynamics, motion)) for k, part in enumerate(parts)]
                self.segs.append(('curved', seg, seg_positions, j))
                self.seg_r.append((float(seg.r_of_u(0.)), float(seg.r_of_u(1.))))
                seg_s.append(seg_s[-1] + seg.length)
        self.seg_s = seg_s
        self.S = seg_s[-1]
        self.start = self.pose_s(0.)
        self.target = self.pose_s(self.S)
        self.speed = float(motion.speed)
        self._sync_stations()
        self._build_atoms(dynamics, motion)
        self.commanded_caps = [leg.cap for leg in self.legs]
        self.set_leg_caps(self.commanded_caps)

    def _sync_stations(self):
        """sync_s[k]: the executed station of commanded waypoint k (the run's start, every leg end): on a straight
        segment its own station, on a curved one the point whose commanded station r(u) is the waypoint's."""
        R = [0.]
        for leg in self.legs:
            R.append(R[-1] + leg.L)
        sync = [0.]
        j = 0
        for r in R[1:-1]:
            while j < len(self.segs) - 1 and self.seg_r[j][1] < r:
                j += 1
            seg = self.segs[j]
            r0, r1 = self.seg_r[j]
            if seg[0] == 'straight':
                s = self.seg_s[j] + min(max(r - r0, 0.), self.seg_s[j + 1] - self.seg_s[j])
            else:
                s = self.seg_s[j] + seg[1].s_of_u(seg[1].u_of_r(r))
            sync.append(min(max(s, sync[-1]), self.S))
        sync.append(self.S)
        self.sync_R = R
        self.sync_s = sync
        self.leg_L = [b - a for a, b in zip(sync, sync[1:])]

    def leg_at(self, s):
        """Index of the commanded leg whose executed sync range holds station s."""
        return min(max(bisect.bisect_right(self.sync_s, s) - 1, 0), len(self.legs) - 1)

    def _build_atoms(self, dynamics, motion):
        """Pieces before timing caps: [s0, s1, leg, curved, c_dyn, A, J], each inside one commanded leg."""
        atoms = []
        for index, seg in enumerate(self.segs):
            s0 = self.seg_s[index]
            if seg[0] == 'straight':
                _, li, st0, st1 = seg
                line = self.lines[li]
                cuts = sorted({st0, st1} | {s for s in line.st if st0 < s < st1})
                for a, b in zip(cuts, cuts[1:]):
                    leg = self.line_leg0[li] + line.leg_index((a + b) / 2.)
                    atoms.append([s0 + a - st0, s0 + b - st0, leg, False, math.inf, dynamics.A, dynamics.J])
            else:
                end = s0 + seg[1].length
                for a, b, (_, A_t, J_t, c_dyn) in seg[1].parts:
                    a, b = s0 + a, min(s0 + b, end)
                    if b - a <= 1e-15:
                        continue
                    cuts = [a] + [s for s in self.sync_s[1:-1] if a + 1e-12 < s < b - 1e-12] + [b]
                    for x, y in zip(cuts, cuts[1:]):
                        atoms.append([x, y, self.leg_at((x + y) / 2.), True, c_dyn, A_t, J_t])
                atoms[-1][1] = end
        self.atoms = atoms

    def set_leg_caps(self, leg_caps):
        """Speed-profile pieces [s0, s1, cap, A, J, curved, c_dyn, timing min, timing max] with every leg's timing cap
        leg_caps[k] (the commanded L / duration, or lower where the rotation axes need the time). Straight atoms merge
        with equal rows (v1); curved ones while their cap and tangential bounds stay within MERGE_RATIO of the merged
        minima (v1) and their timing caps within one MERGE_RATIO band, so a merged curved piece runs no leg more than 20 % below
        its own timing cap (v1 took the slowest control point's cap for the whole segment)."""
        self.leg_caps = list(leg_caps)
        pieces = []
        for s0, s1, leg, curved, c_dyn, A_, J_ in self.atoms:
            timing = min(self.leg_caps[leg], self.speed)
            row = [s0, s1, min(timing, c_dyn), A_, J_, curved, c_dyn if curved else math.inf, timing, timing]
            last = pieces[-1] if pieces else None
            if last is not None and abs(last[1] - s0) < 1e-12 and last[5] == curved:
                if not curved and last[2:5] == row[2:5]:
                    last[1] = s1
                    continue
                low, high = min(last[7], timing), max(last[8], timing)
                if curved and low >= MERGE_RATIO * high and all(min(x, y) / max(x, y) >= MERGE_RATIO for x, y in
                                                                ((last[2], row[2]), (last[3], A_), (last[4], J_))):
                    c = min(last[6], c_dyn)
                    pieces[-1] = [last[0], s1, min(low, c), min(last[3], A_), min(last[4], J_), True, c, low, high]
                    continue
            pieces.append(row)
        self.pieces = pieces
        self.piece_s = [p[0] for p in pieces] + [self.S]

    def plan_pieces(self):
        return [(p[1] - p[0], p[2], p[3], p[4], p[5], p[6]) for p in self.pieces]

    def piece_index(self, s):
        return min(max(bisect.bisect_right(self.piece_s, s) - 1, 0), len(self.pieces) - 1)

    def pieces_from(self, s):
        """Plan pieces from station s on (the first truncated to start at s)."""
        k = self.piece_index(s)
        while k < len(self.pieces) - 1 and self.pieces[k][1] - s <= 1e-12:
            k += 1
        first = self.pieces[k]
        rows = [(max(first[1] - s, 0.), first[2], first[3], first[4], first[5], first[6])]
        rows += [(p[1] - p[0], p[2], p[3], p[4], p[5], p[6]) for p in self.pieces[k + 1:]]
        return rows

    def _seg(self, s):
        j = min(max(bisect.bisect_right(self.seg_s, s) - 1, 0), len(self.segs) - 1)
        return j, s - self.seg_s[j]

    def pose_s(self, s):
        from activebench.common.camera import CameraPose
        # The chain ends on V_n (build_chain checks it), so from S on, and within rounding of S (a segment's end
        # evaluated at (end - start) / duration < 1), the pose is the exact target (the legs' own rule, Leg.pose).
        if s >= self.S - 1e-14 * max(1., self.S):
            return self.legs[-1].path.target.copy()
        j, local = self._seg(max(s, 0.))
        seg = self.segs[j]
        if seg[0] == 'straight':
            return self.lines[seg[1]].pose(seg[2] + local)
        value = seg[1].value(seg[1].u_of_s(local))
        return CameraPose.from_xyz_yaw_pitch(value[:3], yaw=_wrap(value[3]), pitch=float(value[4]))

    def position_s(self, s):
        """Executed position at station s (v2: the pose's rotation comes from the run's rotation axes)."""
        if s >= self.S - 1e-14 * max(1., self.S):
            return np.asarray(self.legs[-1].path.target.position, float).copy()
        j, local = self._seg(max(s, 0.))
        seg = self.segs[j]
        if seg[0] == 'straight':
            return np.asarray(self.lines[seg[1]].pose(seg[2] + local).position, float)
        return np.asarray(seg[1].value(seg[1].u_of_s(local))[:3], float)

    def derivatives_s(self, s):
        """(T, p_ss, p_sss, (yaw_s, pitch_s), (yaw_ss, pitch_ss), curved) at station s (the rotation terms are the
        B-spline's own, used only to build control polygons; v2 executes rotation on its own axes)."""
        j, local = self._seg(min(max(s, 0.), self.S))
        seg = self.segs[j]
        if seg[0] == 'straight':
            line = self.lines[seg[1]]
            leg = line.legs[line.leg_index(seg[2] + local)]
            zero = np.zeros(3)
            return leg.u, zero, zero, np.array([leg.k_yaw, leg.k_pitch]), np.zeros(2), False
        _, T, p_ss, p_sss, rot_s, rot_ss = seg[1].derivatives(seg[1].u_of_s(local))
        return T, p_ss, p_sss, rot_s, rot_ss, True

    def curved_s_spans(self):
        return [(p[0], p[1]) for p in self.pieces if p[5]]

    def join_deviation(self):
        """Max sampled distance of the curved segments that start a G2 join from the new first leg (momentum)."""
        worst = 0.
        for seg in self.segs:
            if seg[0] == 'curved' and seg[3] <= 2:
                worst = max(worst, float(np.min([line.distance(seg[2]) for line in self.lines], axis=0).max()))
        return worst

    def join_deviation_beyond_first_line(self):
        """Max sampled distance from the commanded polyline of the join's curved segments past the end of the first
        line (the momentum part reaching later legs or the run end; reported, not bounded by max_deviation)."""
        if self.start_state is None:
            return 0.
        first = self.lines[0]
        worst = 0.
        for seg in self.segs:
            if seg[0] == 'curved' and seg[3] <= 2:
                points = seg[2]
                beyond = points[(points - first.v5[0][:3]) @ first.u > first.L]
                if len(beyond):
                    worst = max(worst, float(np.min([line.distance(beyond) for line in self.lines], axis=0).max()))
        return worst

    def max_deviation(self):
        """Max sampled distance of curved segments from the commanded polyline (straight segments lie on it); computed
        once by build_chain's deviation check (planning statistics and the audit read it per command)."""
        cached = getattr(self, '_max_deviation', None)
        if cached is not None:
            return cached
        worst = 0.
        for seg in self.segs:
            if seg[0] == 'curved' and not (self.start_state is not None and seg[3] <= 2):
                candidates = seg[1].lines or range(len(self.lines))
                worst = max(worst, float(np.min([self.lines[i].distance(seg[2]) for i in candidates], axis=0).max()))
        return worst


# A leg whose end spacings both reach (1 - DENSE_TOLERANCE) of its length is dense: no inserted point (the design's
# exact rule inserts a midpoint for any shorter spacing; on dense polylines a 0.1 mm leg-length noise then puts
# midpoints on a random subset of legs, the curvature ripples and the 5 cm-leg R 0.57 m arc cap halves from 0.50 to
# 0.26 m/s; with 0.25 the cap stays 0.49 m/s at 1 mm noise). max_deviation stays enforced by the post-build check.
DENSE_TOLERANCE = .25


def _stations(L, ga, gb, dense_tolerance=None):
    tol = DENSE_TOLERANCE if dense_tolerance is None else dense_tolerance
    if 2. * (ga + gb) <= L:
        stations = [ga, 2. * ga, L - 2. * gb, L - gb]
    elif ga + gb < L:
        stations = [ga, L - gb]
    elif min(ga, gb) < L * (1. - tol):
        stations = [L / 2.]
    else:
        stations = []
    result = []
    for value in stations:
        if 1e-6 < value < L - 1e-6 and (not result or value - result[-1] > 1e-6):
            result.append(value)
    return result


def _lines_of(legs, start5):
    """Merge consecutive legs with merge vertices into lines; returns (lines, blend deflections between lines)."""
    lines, groups = [], [[legs[0]]]
    for a, b in zip(legs, legs[1:]):
        if deflection(a.u, b.u) <= COLLINEAR_RAD and abs(a.k_yaw - b.k_yaw) <= SAME_SLOPE and \
                abs(a.k_pitch - b.k_pitch) <= SAME_SLOPE:
            groups[-1].append(b)
        else:
            groups.append([b])
    point = np.asarray(start5, float)
    for group in groups:
        line = _Line(group, point)
        lines.append(line)
        point = line.v5[-1]
    return lines


def build_chain(legs, dynamics, motion, *, start_state=None, g_scale=None):
    """ChainGeometry of a translation run whose interior vertices are all merge/blend; or ('rest', vertex) when a
    blended vertex keeps violating max_deviation after REFINE_ROUNDS halvings (the caller rests there).

    start_state (supersession join): dict(pose5, d1, d2) arc-length derivatives of the current motion at the
    handover; the first leg must start at pose5's position."""
    start = legs[0].path.start
    start5 = np.r_[np.asarray(start.position, float), float(start.yaw), float(start.pitch)]
    lines = _lines_of(legs, start5)
    n = len(lines)
    g_scale = list(g_scale) if g_scale is not None else [1.] * (n + 1)
    half = dynamics.d_max / 2.
    g = [0.] * (n + 1)
    deltas = [0.] * (n + 1)
    g[0] = min(half, lines[0].L)
    g[n] = min(half, lines[-1].L)
    offsets = np.cumsum([0.] + [line.L for line in lines])
    if start_state is not None:
        g[0] = min(half, float(offsets[-1]) / 4.)
    for i in range(1, n):
        delta = deflection(lines[i - 1].u, lines[i].u)
        deltas[i] = delta
        geo = 3. * dynamics.e_max / math.sin(delta / 2.) if delta > 1e-12 else math.inf
        g[i] = min(half, geo, lines[i - 1].L, lines[i].L) * g_scale[i]
    ctrl, members, caps, vertex_at = [], [], [], {}
    for i, line in enumerate(lines):
        if i == 0:
            vertex_at[0] = len(ctrl)
            ctrl.append(line.point5(0.))
            members.append({0: 0.})
            caps.append(line.legs[0].cap)
        for st in _stations(line.L, g[i], g[i + 1]):
            ctrl.append(line.point5(st))
            members.append({i: st})
            leg = line.legs[line.leg_index(st)]
            caps.append(leg.cap)
        vertex_at[i + 1] = len(ctrl)
        ctrl.append(line.v5[-1].copy())
        members.append({i: line.L, i + 1: 0.} if i + 1 < n else {i: line.L})
        caps.append(min(line.legs[-1].cap, lines[i + 1].legs[0].cap) if i + 1 < n else line.legs[-1].cap)
    # phantom ends (reflection): B(0) = V0, B'(0) along the first leg, B''(0) = 0; same at the end
    head = 2. * ctrl[0] - ctrl[1]
    tail = 2. * ctrl[-1] - ctrl[-2]
    head_members = {0: -members[1][0]} if 0 in members[1] else {}
    li = n - 1
    tail_members = {li: 2. * lines[-1].L - members[-2][li]} if li in members[-2] else {}
    ctrl = [head] + ctrl + [tail]
    members = [head_members] + members + [tail_members]
    caps = [caps[0]] + caps + [caps[-1]]
    vertex_at = {k: v + 1 for k, v in vertex_at.items()}
    if start_state is not None:
        # G2 join from the moving state: three control points from the state's pose and its first
        # and second arc-length derivatives, a control point on the new polyline at run station 2 g0, then the usual
        # control points beyond. g0 = min(d_max / 2, S / 4) with S the new run's length (the design's L_1 / 4 would
        # make g0 about 1 cm on the 5 cm legs methods send, so every non-collinear supersession would brake to rest).
        X, D1, D2 = (np.asarray(start_state[k], float) for k in ('pose5', 'd1', 'd2'))
        g0 = g[0]
        D1, D2 = g0 * D1, g0 * g0 * D2
        Q = [X - D1 + D2 / 3., X - D2 / 6., X + D1 + D2 / 3.]
        target = 2. * g0
        k = min(int(np.searchsorted(offsets, target, side='right')) - 1, n - 1)
        station = target - float(offsets[k])
        anchor_members = {k: station}
        if station <= 1e-12 and k > 0:
            anchor_members[k - 1] = lines[k - 1].L
        anchor = (lines[k].point5(station), anchor_members, lines[k].legs[lines[k].leg_index(station)].cap)

        def run_station(mem):
            key, value = next(iter(mem.items()))
            return float(offsets[key]) + value
        kept = [(c, m, cap) for c, m, cap in zip(ctrl[1:], members[1:], caps[1:]) if m and run_station(m) > target + .5 * g0]
        q_members = []
        for value in Q:
            st = lines[0].on_line(value)
            q_members.append({0: st} if st is not None else {})
        ctrl = Q + [anchor[0]] + [c for c, _, _ in kept]
        members = q_members + [anchor[1]] + [m for _, m, _ in kept]
        caps = [lines[0].legs[0].cap] * 3 + [anchor[2]] + [cap for _, _, cap in kept]
        # commanded run stations of the control points (the waypoints' sync map r(u)): the state points span g0 of
        # arc length each (D1 = g0 X_s), so they take -g0, 0, g0; then the anchor at 2 g0 and the kept points
        stations = [-g0, 0., g0, target] + [run_station(m) for _, m, _ in kept]
        stations[-1] = 2. * stations[-2] - stations[-3]
        # The end reflection must mirror V_n's predecessor in this polygon: the filter above drops every point up to
        # run station 2.5 g0, which on a short run (1/3 < S < 2/3 m at d_max 0.5) includes the one the tail was
        # reflected from, and B(1) would miss V_n (up to 1.3 cm, a pose jump at the command end).
        ctrl[-1] = 2. * ctrl[-2] - ctrl[-3]
        members[-1] = {n - 1: 2. * lines[-1].L - members[-3][n - 1]} if n - 1 in members[-3] else {}
        vertex_at = {}
        for index, mem in enumerate(members):
            for key, value in mem.items():
                if key > 0 and abs(value) <= 1e-12:
                    vertex_at.setdefault(key, index)
                elif abs(value - lines[key].L) <= 1e-12:
                    vertex_at.setdefault(key + 1, index)
    # the executed run ends exactly on its commanded target (pose_s returns the target itself from S on)
    end5 = (ctrl[-3] + 4. * ctrl[-2] + ctrl[-1]) / 6.
    miss = float(np.abs(end5 - lines[-1].v5[-1]).max())
    if miss > 1e-9 * max(1., float(offsets[-1])):
        raise RuntimeError('motion chain does not end at its commanded target (%.3g)' % miss)
    if start_state is None:
        stations = [float(offsets[next(iter(m))]) + m[next(iter(m))] for m in members]
    geometry = ChainGeometry(lines, ctrl, members, caps, dynamics, motion, start_state=start_state, stations=stations)
    geometry.vertex_g = g
    geometry.vertex_delta = deltas
    geometry.vertex_ctrl = vertex_at
    # deviation check per blended vertex (the join start is momentum, logged separately)
    violations, deviation = {}, 0.
    for seg in geometry.segs:
        if seg[0] != 'curved':
            continue
        cseg, positions, j = seg[1], seg[2], seg[3]
        candidates = cseg.lines or range(len(lines))
        dist = np.min([lines[i].distance(positions) for i in candidates], axis=0)
        worst = float(dist.max())
        near = [k for k, at in vertex_at.items() if 0 < k < n and j - 1 <= at <= j + 4]
        if start_state is not None and j <= 2:
            continue
        deviation = max(deviation, worst)
        if worst > dynamics.e_max + 1e-9 and near:
            vertex = min(near, key=lambda k: abs(vertex_at[k] - (j + 1.5)))
            violations[vertex] = max(violations.get(vertex, 0.), worst)
    geometry.violations = violations
    geometry._max_deviation = deviation        # max_deviation()'s value (the same samples and lines)
    return geometry


def plan_translation_run(legs, dynamics, motion, *, start_state=None):
    """[(ChainGeometry, rest_after)] for a translation run (blend/merge vertices), splitting at vertices that keep
    violating max_deviation; the first geometry carries start_state."""
    pending = [(list(legs), start_state)]
    result = []
    while pending:
        part, state = pending.pop(0)
        scale = None
        for _ in range(REFINE_ROUNDS + 1):
            geometry = build_chain(part, dynamics, motion, start_state=state, g_scale=scale)
            if not geometry.violations:
                break
            scale = scale or [1.] * (len(geometry.lines) + 1)
            for vertex in geometry.violations:
                scale[vertex] *= .5
        if geometry.violations:
            vertex = min(geometry.violations)
            lines = geometry.lines
            split = sum(len(line.legs) for line in lines[:vertex])
            pending.insert(0, (part[split:], None))
            pending.insert(0, (part[:split], state))
            continue
        result.append(geometry)
    return result


# --- rotation axes of a translation run (v2) ------------------------------------------------------------------------

SYNC_LOCAL_ROUNDS = 16      # rounds that slow only the legs whose rotation needs more time
SYNC_NEIGHBOUR_ROUNDS = 20  # then the violating legs' neighbourhoods x SYNC_UNIFORM_SCALE per round
SYNC_UNIFORM_ROUNDS = 30    # then every leg's cap x SYNC_UNIFORM_SCALE per round (terminates: alpha* ~ scale^2)
SYNC_MARGIN = 1.002
SYNC_RELAX = .8         # a slowed leg whose axes need less than this is sped up again
SYNC_RELAX_ROUNDS = 3   # at most this many speed-up rounds, while each gains more than SYNC_RELAX_GAIN
SYNC_RELAX_GAIN = .005
SYNC_RELAX_STEP = 1.25  # at most this speed-up of a leg's cap per round
SYNC_UNIFORM_SCALE = .8
SYNC_SPREAD = 2          # legs on each side of a violating leg slowed with it (tapered)
# Review fix 4: the synchronisation work of one candidate plan (plan_items call) is bounded, in leg-rounds (a round is
# one pass over a run's legs); beyond it the closed-form uniform time scaling (a run from rest) or infeasible (a join)
SYNC_WORK_BUDGET = 1600
SYNC_FALLBACK_ROUNDS = 8   # closed-form scalings of a rotating start whose first interval does not scale with 1 / F^2


def _two_phase(w0, w1, d, h):
    """(alpha*, x, a1, a2): the C1 profile of least peak acceleration over [0, h] from rate w0 to w1 covering d,
    acceleration a1 on [0, x] and a2 on [x, h] (|a1| = |a2| = alpha*)."""
    dw = w1 - w0
    e = d - (w0 + w1) * h / 2.
    alpha = (2. * abs(e) + math.sqrt(4. * e * e + h * h * dw * dw)) / (h * h)
    if alpha <= 0.:
        return 0., h, 0., 0.
    if e >= 0.:
        return alpha, min(max((h + dw / alpha) / 2., 0.), h), alpha, -alpha
    return alpha, min(max((h - dw / alpha) / 2., 0.), h), -alpha, alpha


def waypoint_rates(times, values, w_start):
    """Axis rates at the waypoints: w_start, then the derivative of the parabola through each waypoint's neighbours
    (0 where the mean rates change sign, |w| <= 2 min |mean rate| so no interval reverses), 0 at the end."""
    n = len(times) - 1
    h = [b - a for a, b in zip(times, times[1:])]
    m = [(values[k + 1] - values[k]) / h[k] for k in range(n)]
    w = [float(w_start)] + [0.] * n
    for k in range(1, n):
        if m[k - 1] * m[k] <= 0.:
            continue
        rate = (h[k] * m[k - 1] + h[k - 1] * m[k]) / (h[k - 1] + h[k])
        bound = 2. * min(abs(m[k - 1]), abs(m[k]))
        w[k] = math.copysign(min(abs(rate), bound), rate)
    return w


OVERSHOOT_TOL = 1e-9    # rad: an executed rotation beyond its interval's hull by more than this is an overshoot


def _two_phase_extrema(q0, w0, x, a1, a2, h):
    """(min q, max q) of the two-phase interval profile from (q0, w0): its ends, its switch and its rate's rests."""
    values = [q0]
    if a1 != 0. and 0. < -w0 / a1 < x:
        t = -w0 / a1
        values.append(q0 + w0 * t + .5 * a1 * t * t)
    qx, wx = q0 + w0 * x + .5 * a1 * x * x, w0 + a1 * x
    values.append(qx)
    rest = h - x
    if a2 != 0. and 0. < -wx / a2 < rest:
        t = -wx / a2
        values.append(qx + wx * t + .5 * a2 * t * t)
    values.append(qx + wx * rest + .5 * a2 * rest * rest)
    return min(values), max(values)


def first_interval_hull(q0, q1, w0, acc_limit):
    """The angles a join's (or a rotating start's) first rotation interval may pass: its start, its first waypoint and
    the minimum stop from the inherited rate, q0 + w0 |w0| / (2 alpha) (review fix 1)."""
    stop = q0 + w0 * abs(w0) / (2. * acc_limit)
    return min(q0, q1, stop), max(q0, q1, stop)


def _rest_to_rest_time(d, rate_limit, acc_limit):
    """Time-optimal rest-to-rest rotation over |d| at the rate / acceleration limits."""
    d = abs(float(d))
    if d * acc_limit <= rate_limit * rate_limit:
        return 2. * math.sqrt(d / acc_limit)
    return d / rate_limit + rate_limit / acc_limit


def axis_profile(times, values, w_start, rate_limit, acc_limit, info=None):
    """(Profile1D in executed time, per-interval need): one rotation axis through values[k] at times[k] (C1,
    piecewise-constant acceleration). need[k] = max(alpha* / acc_limit, (peak rate / rate_limit)^2), the square of the
    factor by which interval k must last longer for the axis to hold its limits (<= 1: within them).

    A start rate w_start (a G2 join, or a rotating start) carries into the first interval. Where the least-peak profile
    of that interval would leave the hull of its start, its first waypoint and the minimum stop from w_start (a long
    interval keeps turning for w0^2 / (2 alpha*) with alpha* << alpha), the axis instead brakes w_start at the full
    acceleration first (its minimum stop is a phase point at rate 0, after |w_start| / alpha) and interpolates from
    there; need[0] is then ((brake time + the rest's required time) / h)^2. `info` (a dict) receives brake_s (0 without
    a brake phase)."""
    n = len(times) - 1
    if info is not None:
        info['brake_s'] = 0.
    if w_start == 0. and all(v == values[0] for v in values):
        return Profile1D(values[0], 0., 0.), [0.] * n
    w = waypoint_rates(times, values, w_start)
    brake = None
    if w_start != 0. and n and times[1] > times[0]:
        h = times[1] - times[0]
        alpha, x, a1, a2 = _two_phase(w[0], w[1], values[1] - values[0], h)
        low, high = _two_phase_extrema(values[0], w[0], x, a1, a2, h)
        hull = first_interval_hull(values[0], values[1], w_start, acc_limit)
        if low < hull[0] - OVERSHOOT_TOL or high > hull[1] + OVERSHOOT_TOL:
            t_b = abs(w_start) / acc_limit
            brake = (t_b, values[0] + w_start * t_b / 2.)
    if brake is not None:
        t_b, q_b = brake
        if info is not None:
            info['brake_s'] = t_b
        h = times[1] - times[0]
        if t_b >= h * (1. - 1e-12):
            # the brake alone outlasts the interval: the leg must last at least the brake and a rest-to-rest rest
            # (the overshooting profile is returned only with a need above 1, so it is never executed)
            required = t_b + max(_rest_to_rest_time(values[1] - q_b, rate_limit, acc_limit), 1e-9)
            prof, need = _intervals(Profile1D(values[0], w[0], 0.), times, values, w_start, rate_limit, acc_limit, w)
            need[0] = max(need[0], (required / h) ** 2, 1. + 1e-6)
            return prof, need
        prof = Profile1D(values[0], w_start, 0.)
        prof.append(t_b, 0., -math.copysign(acc_limit, w_start))
        prof.settle(q=q_b, v=0.)
        rest, need = _intervals(prof, [times[0] + t_b] + list(times[1:]), [q_b] + list(values[1:]), 0.,
                                rate_limit, acc_limit)
        need[0] = ((t_b + (h - t_b) * math.sqrt(max(need[0], 0.))) / h) ** 2
        return rest, need
    return _intervals(Profile1D(values[0], w[0], 0.), times, values, w_start, rate_limit, acc_limit, w)


def _intervals(prof, times, values, w_start, rate_limit, acc_limit, w=None):
    """Append the two-phase intervals through values[k] at times[k] (rates from waypoint_rates) to prof."""
    n = len(times) - 1
    w = waypoint_rates(times, values, w_start) if w is None else w
    need = []
    for k in range(n):
        h, d = times[k + 1] - times[k], values[k + 1] - values[k]
        if h <= 0.:
            need.append(math.inf if d != 0. or w[k] != w[k + 1] else 0.)
            continue
        alpha, x, a1, a2 = _two_phase(w[k], w[k + 1], d, h)
        peak = max(abs(w[k]), abs(w[k + 1]), abs(w[k] + a1 * x))
        need.append(max(alpha / acc_limit, (peak / rate_limit) ** 2))
        prof.append(x, 0., a1)
        prof.append(h - x, 0., a2)
        prof.settle(q=values[k + 1], v=w[k + 1])
    prof.settle(a=0.)
    return prof, need


def _axis_stop(state, alpha):
    """Minimum-angle stop of one rotation axis from (q, rate, ...): the full angular acceleration at once."""
    q, w = float(state[0]), float(state[1])
    prof = Profile1D(q, w if abs(w) > REST_V else 0., 0.)
    if abs(w) > REST_V:
        a = -math.copysign(alpha, w)
        prof.append(abs(w) / alpha, 0., a)
    prof.settle(v=0., a=0.)
    return prof


class ChainPath:
    """A translation run's executed path: ChainGeometry at s(t) from a Profile1D (s absolute along the chain, so a
    stop clone shares the geometry with another profile), and yaw / pitch as their own axes (Profile1D in local time,
    synchronised at the waypoints' sync times). pose_at(f) is at local time f * duration."""

    nonuniform_clock = True
    profile = None
    is_scan = False

    def __init__(self, geometry, prof, *, rotation, is_stop=False, junctions=None, sync_t=None):
        self.geometry, self.prof, self.is_stop = geometry, prof, bool(is_stop)
        self.yaw, self.pitch = rotation
        self.translation_duration = float(prof.duration)
        self.duration = max(float(prof.duration), self.yaw.duration, self.pitch.duration) if is_stop \
            else float(prof.duration)
        self.sync_t = list(sync_t) if sync_t is not None else [0., self.duration]
        self.sync_rounds, self.sync_stretch_s, self.sync_uniform_rounds = 1, 0., 0
        self.sync_work, self.sync_fallback_scale, self.rotation_brake_s = 0, None, (0., 0.)
        self.sync_stalled = None
        s0, s1 = prof.state(0.)[0], prof.end[0]
        if junctions is None:
            junctions = [prof.time_at(s) for s in geometry.piece_s[1:-1] if s0 < s < s1]
        knots = [t for t in junctions if 0. < t < self.duration]
        if self.is_stop and 0. < self.translation_duration < self.duration - 1e-12:
            knots.append(self.translation_duration)        # the body is at rest; rotation axes may still brake
        self._knots = sorted(knots)
        self.start, self.target = self.pose_at(0.), self.pose_at(1.)
        self.length = self.distance_between(0., 1.)

    def s_state(self, t):
        return self.prof.state(min(max(float(t), 0.), self.duration))

    def rotation_state(self, t):
        t = min(max(float(t), 0.), self.duration)
        return self.yaw.state(t), self.pitch.state(t)

    def rotating_at(self, t):
        yaw, pitch = self.rotation_state(t)
        return abs(yaw[1]) > REST_V or abs(pitch[1]) > REST_V

    def pose_t(self, t):
        from activebench.common.camera import CameraPose
        t = min(max(float(t), 0.), self.duration)
        position = self.geometry.position_s(self.prof.state(t)[0])
        return CameraPose.from_xyz_yaw_pitch(position, yaw=_wrap(self.yaw.state(t)[0]), pitch=float(self.pitch.state(t)[0]))

    def pose_at(self, fraction):
        f = min(max(float(fraction), 0.), 1.)
        if f >= 1. and not self.is_stop:
            return self.geometry.legs[-1].path.target.copy()
        return self.pose_t(f * self.duration)

    def distance_between(self, left, right):
        if right <= left:
            return 0.
        return max(0., self.s_state(right * self.duration)[0] - self.s_state(left * self.duration)[0])

    def moves_between(self, left, right):
        if right <= left:
            return False
        if self.s_state(right * self.duration)[0] > self.s_state(left * self.duration)[0] + 1e-15:
            return True
        (ya, _, _, _), (pa, _, _, _) = self.rotation_state(left * self.duration)
        (yb, _, _, _), (pb, _, _, _) = self.rotation_state(right * self.duration)
        return abs(yb - ya) > 1e-15 or abs(pb - pa) > 1e-15

    def knot_times(self):
        return list(self._knots)

    def curved_spans(self):
        """Local time spans of curved pieces."""
        s0, s1 = self.prof.state(0.)[0], self.prof.end[0]
        spans = []
        for a, b in self.geometry.curved_s_spans():
            if b <= s0 or a >= s1:
                continue
            spans.append((self.prof.time_at(max(a, s0)), self.prof.time_at(min(b, s1))))
        return spans

    def kinematics_t(self, t):
        s, v, a, j = self.s_state(t)
        T, p_ss, p_sss, _, _, curved = self.geometry.derivatives_s(s)
        (yq, yr, ya, _), (pq, pr, pa, _) = self.rotation_state(t)
        return dict(s=s, v=v, a_t=a, j_t=j, curved=curved, tangent=T, curvature=p_ss,
                    velocity=T * v, acceleration=a * T + v * v * p_ss, jerk=j * T + 3. * v * a * p_ss + v ** 3 * p_sss,
                    yaw=yq, yaw_rate=yr, yaw_acceleration=ya, pitch=pq, pitch_rate=pr, pitch_acceleration=pa,
                    p_sss=p_sss)

    def kinematics(self, fraction):
        return self.kinematics_t(min(max(float(fraction), 0.), 1.) * self.duration)

    def stop_from(self, t, dynamics):
        """The minimum stop from the state at local time t (a ChainPath clone), or None at rest: the translation along
        this chain under each piece's bounds, each rotation axis at its full angular acceleration."""
        s, v, a, _ = self.s_state(t)
        yaw, pitch = self.rotation_state(t)
        moving = abs(v) > REST_V or abs(a) > REST_V
        if not moving and abs(yaw[1]) <= REST_V and abs(pitch[1]) <= REST_V:
            return None
        shifted = Profile1D(s, v if moving else 0., a if moving else 0.)
        if moving:
            prof, distance = chain_stop(self.geometry.pieces_from(s), v, a, scale=self.geometry.S)
            for t0, dt, q0, v0, a0, j in prof.pieces():
                shifted.append(dt, j, a0)
            shifted.settle(q=min(s + distance, self.geometry.S), v=0., a=0.)
        rotation = (_axis_stop(yaw, dynamics.yaw_acceleration), _axis_stop(pitch, dynamics.pitch_acceleration))
        return ChainPath(self.geometry, shifted, rotation=rotation, is_stop=True)


class RunPath:
    """A rotation (or micro translation) run's executed path: the legs' own pose interpolation at q(t) from a
    jerk-limited profile (q absolute along the run, so a stop clone shares the legs with another profile)."""

    nonuniform_clock = True
    profile = None

    def __init__(self, legs, prof, *, is_stop=False):
        self.legs, self.prof, self.is_stop = list(legs), prof, bool(is_stop)
        self.kind = self.legs[0].kind
        self.q_knots = [0.]
        for leg in self.legs:
            self.q_knots.append(self.q_knots[-1] + leg.Q)
        self.Q = self.q_knots[-1]
        self.duration = float(prof.duration)
        self.is_scan = any(getattr(leg.path, 'is_scan', False) for leg in self.legs)
        self.start, self.target = self.pose_at(0.), self.pose_at(1.)
        self.length = self.distance_between(0., 1.)
        q0, q1 = prof.state(0.)[0], prof.end[0]
        self._knots = [prof.time_at(q) for q in self.q_knots[1:-1] if q0 < q < q1]

    def q_state(self, t):
        return self.prof.state(min(max(float(t), 0.), self.duration))

    def leg_index(self, q):
        return min(max(bisect.bisect_right(self.q_knots, q) - 1, 0), len(self.legs) - 1)

    def pose_q(self, q):
        q = min(max(float(q), 0.), self.Q)
        index = self.leg_index(q)
        return self.legs[index].pose(q - self.q_knots[index])

    def pose_at(self, fraction):
        return self.pose_q(self.q_state(min(max(float(fraction), 0.), 1.) * self.duration)[0])

    def distance_between(self, left, right):
        if right <= left:
            return 0.
        a, b = self.q_state(left * self.duration)[0], self.q_state(right * self.duration)[0]
        total = 0.
        for leg, q0, q1 in zip(self.legs, self.q_knots, self.q_knots[1:]):
            overlap = min(b, q1) - max(a, q0)
            if overlap > 0.:
                total += float(np.linalg.norm(leg.dp_dq)) * overlap
        return total

    def moves_between(self, left, right):
        return right > left and self.q_state(right * self.duration)[0] > self.q_state(left * self.duration)[0] + 1e-15

    def knot_times(self):
        return list(self._knots)

    def curved_spans(self):
        return []

    def kinematics_t(self, t):
        q, qd, qdd, qddd = self.q_state(t)
        leg = self.legs[self.leg_index(q)]
        return dict(q=q, qd=qd, qdd=qdd, qddd=qddd, leg=leg,
                    velocity=leg.dp_dq * qd, acceleration=leg.dp_dq * qdd, jerk=leg.dp_dq * qddd,
                    yaw_rate=leg.dyaw_dq * qd, pitch_rate=leg.dpitch_dq * qd,
                    yaw_acceleration=leg.dyaw_dq * qdd, pitch_acceleration=leg.dpitch_dq * qdd)

    def kinematics(self, fraction):
        return self.kinematics_t(min(max(float(fraction), 0.), 1.) * self.duration)

    def stop_from(self, t, dynamics):
        """The minimum stop along this run from its state at local time t (a RunPath clone), or None at rest."""
        q, qd, qdd, _ = self.q_state(t)
        if abs(qd) <= REST_V and abs(qdd) <= REST_V:
            return None
        Aq, Jq = run_bounds(self.legs[self.leg_index(q):], dynamics)     # every leg the stop may cross
        prof = stop_profile(q, qd, qdd, Aq, Jq)
        if prof.end[0] > self.Q + 1e-9 * max(1., self.Q):
            raise RuntimeError('stop would leave the committed run')
        prof.settle(q=min(prof.end[0], self.Q))
        return RunPath(self.legs, prof, is_stop=True)


# --- planning a command stage --------------------------------------------------------------------------------------

def group_motion(legs, dynamics):
    """[('translation', [Leg]) | ('rotation', [Leg]) | ('micro', [Leg]) | ('dwell', Leg)] in order; translation runs
    split at rest vertices, rotation runs at key changes (v0)."""
    groups = []
    for leg in legs:
        if leg.kind == 'zero':
            groups.append(('dwell', leg))
        elif leg.kind == 'micro':
            groups.append(('micro', [leg]))
        elif leg.kind == 'rotation':
            if groups and groups[-1][0] == 'rotation' and same_run(groups[-1][1][-1], leg):
                groups[-1][1].append(leg)
            else:
                groups.append(('rotation', [leg]))
        else:
            if groups and groups[-1][0] == 'translation' and vertex_class(groups[-1][1][-1], leg, dynamics) != 'rest':
                groups[-1][1].append(leg)
            else:
                groups.append(('translation', [leg]))
    return groups


def run_bounds(legs, dynamics):
    """(Aq, Jq) of one profile shared by `legs`: the tightest of the legs' own bounds. same_run groups legs by the
    direction of dp/dq, not its magnitude (a camera turn's waypoints carry translations of 1e-10 m that differ from leg
    to leg), and J_q = J / |dp/dq| scales inversely with it: the first leg's bounds alone let a later leg with a 2.5x
    larger |dp/dq| execute 2.5 J."""
    bounds = [leg.bounds(dynamics) for leg in legs]
    return min(b[0] for b in bounds), min(b[1] for b in bounds)


def plan_rotation(legs, v_in, a_in, dynamics):
    Aq, Jq = run_bounds(legs, dynamics)
    prof = plan_run([(leg.Q, leg.cap) for leg in legs], v_in, a_in, Aq, Jq)
    return None if prof is None else RunPath(legs, prof)


def _time_scaled(prof, F):
    """The translation profile prof (from rest) on the time scale t' = F t: v / F, a / F^2, j / F^3 (within every bound
    the original holds, curved pieces included: their normal acceleration v^2 K and jerk terms fall with the speed)."""
    scaled = Profile1D(prof.start[0], 0., 0.)
    for _, dt, _, _, a0, j in prof.pieces():
        scaled.append(dt * F, j / F ** 3, a0 / (F * F))
    scaled.settle(q=prof.end[0], v=0., a=0.)
    return scaled


def plan_geometry(geometry, v_in=0., a_in=0., *, dynamics, motion, rotation=None, budget=None):
    """ChainPath of a translation run from (v_in, a_in) and the rotation axes' rates `rotation` = ((yaw, rate),
    (pitch, rate)) (None: at rest), or None when the translation cannot be planned from that state.

    The translation is planned on its own bounds and timing caps; yaw and pitch pass every waypoint's commanded value
    when the translation passes its sync station (axis_profile). Where an axis needs more time on a leg (alpha* > alpha
    or a peak rate above the declared rate), that leg is slowed by F = sqrt(need) SYNC_MARGIN and up to SYNC_SPREAD
    neighbours on each side by F^(1 / (1 + distance)) (cap = L / (h F - its ramp time)); once a plan is synchronised, a
    slowed leg whose axes have slack (need < SYNC_RELAX) is sped up by need^(-1/4) (at most SYNC_RELAX_STEP) toward
    its commanded cap; the run is re-planned and the fastest synchronised plan is kept.
    Without one after SYNC_LOCAL_ROUNDS, the violating legs' neighbourhoods, and after SYNC_NEIGHBOUR_ROUNDS more every
    leg, are scaled by SYNC_UNIFORM_SCALE per round until the axes hold their limits (as the caps go to zero the run is
    cruise-dominated and alpha* falls with the square of the scale).

    `budget` (dict remaining / used, in leg-rounds: a round costs one pass over the run's legs) bounds the work
    (review fix 4). Every run plans its first round; a later round that would exceed the budget is not run: the
    fastest synchronised plan so far is kept; without one,
    a run from rest takes the closed-form uniform time scaling of the cheapest plan so far (t' = F t with F =
    sqrt(max need) SYNC_MARGIN: translation rates scale by 1 / F, angular accelerations by 1 / F^2) and a run from a
    moving state (a G2 join) is infeasible (None: brake-then-start). Deterministic: the budget counts work, not time.

    The same holds whenever the rounds end without a synchronised plan (second review, fix 5): after the last round,
    or when a later round's translation cannot be planned (plan_chain None, or its RuntimeError once the caps have
    collapsed: a join's first interval is fixed by its inherited speed, so slowing legs need not converge). A join is
    then infeasible and a run from rest takes the closed-form scaling (path.sync_stalled records a stalled round). A
    first round that cannot be planned (the commanded caps) is not the synchroniser's: None where plan_chain finds the
    start state infeasible, plan_chain's error otherwise."""
    legs = geometry.legs
    moving = abs(v_in) > REST_V or abs(a_in) > REST_V
    yaws, pitches = [float(legs[0].path.start.yaw)], [float(legs[0].path.start.pitch)]
    for leg in legs:
        yaws.append(yaws[-1] + leg.dyaw)
        pitches.append(pitches[-1] + leg.dpitch)
    w_yaw, w_pitch = (float(rotation[0][1]), float(rotation[1][1])) if rotation is not None else (0., 0.)
    yaw_limits = (float(motion.yaw_rate), dynamics.yaw_acceleration)
    pitch_limits = (float(motion.pitch_rate), dynamics.pitch_acceleration)
    commanded = list(geometry.commanded_caps)
    caps = list(commanded)
    first = best = cheapest = None
    relaxed = uniform = done = work = 0
    stalled = None
    for rounds in range(1, SYNC_LOCAL_ROUNDS + SYNC_NEIGHBOUR_ROUNDS + SYNC_UNIFORM_ROUNDS + 2):
        if budget is not None:
            if rounds > 1 and budget['remaining'] < len(legs):
                break
            budget['remaining'] -= len(legs)
            budget['used'] += len(legs)
        work += len(legs)
        done = rounds
        geometry.set_leg_caps(caps)
        junctions = []
        try:
            prof = plan_chain(geometry.plan_pieces(), v_in, a_in, junctions=junctions)
        except RuntimeError as error:
            if rounds == 1:
                raise
            stalled = str(error)
            break
        if prof is None:
            if rounds == 1:
                return None
            stalled = 'round %d: the translation cannot be planned from its start state' % rounds
            break
        if first is None:
            first = prof.duration
        times = [0.] + prof.times_at(geometry.sync_s[1:-1]) + [prof.duration]
        yaw_info, pitch_info = {}, {}
        yaw, yaw_need = axis_profile(times, yaws, w_yaw, *yaw_limits, info=yaw_info)
        pitch, pitch_need = axis_profile(times, pitches, w_pitch, *pitch_limits, info=pitch_info)
        need = [max(a, b) for a, b in zip(yaw_need, pitch_need)]
        feasible = max(need) <= 1. + LIMIT_REL
        improved = feasible and (best is None or prof.duration < best[0].duration * (1. - SYNC_RELAX_GAIN))
        if feasible and (best is None or prof.duration < best[0].duration):
            best = (prof, yaw, pitch, times, junctions, list(caps), (yaw_info, pitch_info))
        scaled_duration = prof.duration * math.sqrt(max(max(need), 1.))
        if cheapest is None or scaled_duration < cheapest[0]:
            cheapest = (scaled_duration, prof, times, junctions, list(caps), max(need))
        relax = [k for k, value in enumerate(need) if caps[k] < commanded[k] and value < SYNC_RELAX] \
            if feasible and improved and relaxed < SYNC_RELAX_ROUNDS else []
        if rounds > SYNC_LOCAL_ROUNDS or (feasible and not relax) or (best is not None and relaxed >= SYNC_RELAX_ROUNDS):
            if best is not None:
                break
        relaxed += 1 if relax else 0
        h = [b - a for a, b in zip(times, times[1:])]
        if rounds <= SYNC_LOCAL_ROUNDS:
            # a violating leg is slowed by F = sqrt(need) SYNC_MARGIN and its neighbours by F^(1 / (1 + distance)) up to
            # SYNC_SPREAD legs away: a local time scaling keeps the axis's rate ratios, so the neighbours' intervals do
            # not take over the violation (slowing one leg alone moves it to the next leg round after round)
            factor = [1.] * len(need)
            for k, value in enumerate(need):
                if value > 1. + LIMIT_REL:
                    F = math.sqrt(value) * SYNC_MARGIN
                    for j in range(max(k - SYNC_SPREAD, 0), min(k + SYNC_SPREAD, len(need) - 1) + 1):
                        factor[j] = max(factor[j], F ** (1. / (1. + abs(j - k))))
            for k, F in enumerate(factor):
                if F > 1.:
                    # the leg must last H = h F; the time it spends above L / cap (its own speed ramps) is kept
                    target = max(h[k], 1e-12) * F
                    overhead = min(max(h[k] - geometry.leg_L[k] / caps[k], 0.), .5 * target)
                    caps[k] = min(caps[k], geometry.leg_L[k] / (target - overhead))
            for k in relax:
                caps[k] = min(commanded[k], caps[k] * min(max(need[k], 1e-6) ** -.25, SYNC_RELAX_STEP))
        elif rounds <= SYNC_LOCAL_ROUNDS + SYNC_NEIGHBOUR_ROUNDS:
            # not converged: the violating legs and their SYNC_SPREAD neighbours x SYNC_UNIFORM_SCALE per round
            slow = {j for k, value in enumerate(need) if value > 1. + LIMIT_REL
                    for j in range(max(k - SYNC_SPREAD, 0), min(k + SYNC_SPREAD, len(need) - 1) + 1)}
            caps = [c * SYNC_UNIFORM_SCALE if k in slow else c for k, c in enumerate(caps)]
            uniform += 1
        else:
            caps = [c * SYNC_UNIFORM_SCALE for c in caps]
            uniform += 1
    rounds = done
    scale = None
    if best is None:
        # no synchronised plan: the budget ran out, the rounds did, or a later round stalled (fix 5)
        if moving:
            return None
        _, base, base_times, base_junctions, caps, worst = cheapest
        scale = math.sqrt(max(worst, 1.)) * SYNC_MARGIN
        for _ in range(SYNC_FALLBACK_ROUNDS):
            prof = _time_scaled(base, scale)
            times = [t * scale for t in base_times]
            yaw_info, pitch_info = {}, {}
            yaw, yaw_need = axis_profile(times, yaws, w_yaw, *yaw_limits, info=yaw_info)
            pitch, pitch_need = axis_profile(times, pitches, w_pitch, *pitch_limits, info=pitch_info)
            worst = max(max(yaw_need), max(pitch_need))
            if worst <= 1. + LIMIT_REL:
                best = (prof, yaw, pitch, times, [t * scale for t in base_junctions], caps, (yaw_info, pitch_info))
                break
            # a rotating start's first interval (fixed start rate) does not scale with 1 / F^2: scale on
            scale *= math.sqrt(worst) * SYNC_MARGIN
        else:
            return None
    prof, yaw, pitch, times, junctions, caps, (yaw_info, pitch_info) = best
    geometry.set_leg_caps(caps)
    path = ChainPath(geometry, prof, rotation=(yaw, pitch), junctions=junctions, sync_t=times)
    path.sync_rounds, path.sync_stretch_s, path.sync_uniform_rounds = rounds, prof.duration - first, uniform
    path.sync_work, path.sync_fallback_scale, path.sync_stalled = work, scale, stalled
    path.rotation_brake_s = (yaw_info.get('brake_s', 0.), pitch_info.get('brake_s', 0.))
    return path


def plan_items(legs, dynamics, motion, *, join=None, rotation=None, budget=None):
    """Executed items [(kind, path, duration)] for a stage's legs (kind chain / rotation / micro / dwell) and the
    planning statistics. Without `join` every run starts from rest. With join = dict(pose5, d1, d2, v, a) (the moving
    translation state at legs[0]'s start) the first run joins it in G2: returns None when the first
    group is not a translation, the deflection exceeds max_deflection or the joined run is infeasible from (v, a).

    With `rotation` = ((yaw, rate), (pitch, rate)) and no join (review fix 2: the body rests in translation while its
    rotation axes still move, a stop's rotation tail) the first run starts from rest in translation on its own straight
    geometry and its rotation axes continue from their rates; None when the first group is not a translation run.

    `budget` (leg-rounds, default SYNC_WORK_BUDGET; None or inf: unbounded) bounds the synchronisation work of this
    call (review fix 4, plan_geometry). A join (or a rotating start) whose rotation axes cannot be synchronised is
    infeasible (None), never an error (second review, fix 5)."""
    items, stats = [], dict(merged=0, blended=0, rest=0, rest_reasons={}, deviation_m=0., corners=[], sync_rounds=0,
                            sync_stretch_s=0., sync_uniform_rounds=0, sync_work=0, sync_fallback_runs=0,
                            sync_stalled_runs=0, rotation_brakes=0)
    limit = SYNC_WORK_BUDGET if budget is None else budget
    budget = None if limit is None or math.isinf(limit) else dict(remaining=int(limit), used=0)
    groups = group_motion(legs, dynamics)
    if (join is not None or rotation is not None) and groups[0][0] != 'translation':
        return None
    if join is not None:
        tangent = np.asarray(join['d1'], float)[:3]
        phi = deflection(tangent / np.linalg.norm(tangent), groups[0][1][0].u)
        if phi > dynamics.delta_max + 1e-12:
            return None
        stats['join_deflection_deg'] = math.degrees(phi)
    previous = None
    for index, (kind, value) in enumerate(groups):
        if previous is not None:
            stats['rest'] += 1
            reason = 'deflection' if kind == 'translation' and previous == 'translation' else 'rotation_or_dwell'
            stats['rest_reasons'][reason] = stats['rest_reasons'].get(reason, 0) + 1
        previous = kind
        if kind == 'dwell':
            items.append(('dwell', value.path, value.duration))
        elif kind == 'rotation':
            items.append(('rotation', plan_rotation(value, 0., 0., dynamics), None))
        elif kind == 'micro':
            Aq, Jq = value[0].bounds(dynamics)
            prof = plan_run([(value[0].Q, value[0].cap)], 0., 0., Aq, Jq)
            items.append(('micro', RunPath(value, prof), None))
        else:
            joined = join if index == 0 else None
            parts = plan_translation_run(value, dynamics, motion, start_state=joined)
            for part, geometry in enumerate(parts):
                if part:
                    stats['rest'] += 1
                    stats['rest_reasons']['deviation'] = stats['rest_reasons'].get('deviation', 0) + 1
                _count(stats, geometry)
                if joined is not None and part == 0:
                    path = plan_geometry(geometry, joined['v'], joined['a'], dynamics=dynamics, motion=motion,
                                         rotation=joined['rotation'], budget=budget)
                    if path is None:
                        return None
                    stats['join_max_deviation_m'] = geometry.join_deviation()
                    stats['join_spacing_m'] = geometry.vertex_g[0]
                elif rotation is not None and index == 0 and part == 0:
                    path = plan_geometry(geometry, dynamics=dynamics, motion=motion, rotation=rotation, budget=budget)
                    if path is None:
                        return None
                else:
                    path = plan_geometry(geometry, dynamics=dynamics, motion=motion, budget=budget)
                if path is None:
                    raise RuntimeError('a run from rest could not be planned')
                stats['sync_rounds'] = max(stats['sync_rounds'], path.sync_rounds)
                stats['sync_uniform_rounds'] = max(stats['sync_uniform_rounds'], path.sync_uniform_rounds)
                stats['sync_stretch_s'] += path.sync_stretch_s
                stats['sync_work'] += path.sync_work
                stats['sync_fallback_runs'] += 1 if path.sync_fallback_scale is not None else 0
                stats['sync_stalled_runs'] += 1 if path.sync_stalled is not None else 0
                stats['rotation_brakes'] += sum(1 for t in path.rotation_brake_s if t > 0.)
                items.append(('chain', path, None))
    for index, (kind, path, duration) in enumerate(items):
        if path is None:
            raise RuntimeError('a run from rest could not be planned')
        if duration is None:
            items[index] = (kind, path, path.duration)
    if dynamics.model == MODEL_V4:
        for _, path, _ in items:
            try:
                require_pitch_path(path, dynamics, motion)
            except PitchBoundsError:
                # Keep the inherited angular rate continuous: an infeasible join is not a license to clamp it.
                # The original bounded minimum stop / rest-start candidate remains available to the executor.
                if join is not None or rotation is not None:
                    return None
                raise
    return items, stats


def rest_start_lower_bound(legs, dynamics, motion):
    """A lower bound of the executed duration of plan_items(legs) from rest (review fix 4: the brake-then-start
    candidate is planned only when it might win): the dwells, plus the longest of the time-optimal rest-to-rest
    translation over the chord at the acceleration A and the speed min(declared speed, the fastest leg's L / duration)
    (any executed path is at least as long; no executed piece runs faster than the commanded timing cap of a leg it
    covers, and the synchroniser only lowers caps), each rotation axis's rest-to-rest over its net commanded change and
    its total commanded variation at the declared rate (the axis passes every waypoint value in order)."""
    dwell = sum(leg.duration for leg in legs if leg.kind == 'zero')
    chord = float(np.linalg.norm(np.asarray(legs[-1].path.target.position, float)
                                 - np.asarray(legs[0].path.start.position, float)))
    fastest = max([leg.L / leg.duration for leg in legs if leg.kind != 'zero' and leg.duration > 0.] or [0.])
    speed = min(float(motion.speed), fastest)
    bound = _rest_to_rest_time(chord, speed, dynamics.A) if speed > 0. else 0.
    for name, rate, alpha in (('dyaw', float(motion.yaw_rate), dynamics.yaw_acceleration),
                              ('dpitch', float(motion.pitch_rate), dynamics.pitch_acceleration)):
        steps = [getattr(leg, name) for leg in legs]
        bound = max(bound, _rest_to_rest_time(sum(steps), rate, alpha), sum(abs(x) for x in steps) / rate)
    return dwell + bound


def join_state(path, t):
    """The G2 join state of a ChainPath at local time t: dict(pose5, d1, d2, v, a, pose, rotation) with the
    translation's arc-length derivatives (the control polygon's rotation components are not executed in v2) and the
    rotation axes' ((yaw, rate), (pitch, rate))."""
    s, v, a, _ = path.s_state(t)
    T, p_ss, _, _, _, _ = path.geometry.derivatives_s(s)
    pose = path.pose_t(t)
    yaw, pitch = path.rotation_state(t)
    zero = np.zeros(2)
    return dict(pose5=np.r_[pose.position, pose.yaw, pose.pitch], d1=np.r_[T, zero], d2=np.r_[p_ss, zero],
                v=float(v), a=float(a), pose=pose,
                rotation=((float(yaw[0]), float(yaw[1])), (float(pitch[0]), float(pitch[1]))))


# --- Q1 (jerk_limited_bspline_v3): join at the first reachable point --------------------------------------------------

# At most this many Q1 candidates (after the cheap checks below) are planned per handover; each is one plan_items call
# with its own synchronisation work budget (SYNC_WORK_BUDGET). Deterministic: it counts plans, not time.
JOIN_REACHABLE_PLANS = 6
# Counts prepared legs inspected plus suffix legs submitted to candidate planners. A finite structural budget,
# independent of hardware speed, agent identity and elapsed wall time. Over-budget commands retain v2 fallback.
JOIN_REACHABLE_LEG_WORK = 256


def first_projection(point, vertices):
    """(station, distance) of the first local minimum of the distance from `point` along the polyline `vertices`
    (stations from vertices[0]). Legs are scanned in order and the first whose closest point is not its far end is
    taken (the distance still falls at a leg's far end), so a loop or detour that returns near the point later along
    the polyline is never taken for the vehicle's place on it."""
    point = np.asarray(point, float)
    station = 0.
    for a, b in zip(vertices, vertices[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ab = b - a
        length2 = float(ab @ ab)
        if length2 <= 1e-24:
            continue
        f = min(max(float((point - a) @ ab) / length2, 0.), 1.)
        if f < 1.:
            return station + f * math.sqrt(length2), float(np.linalg.norm(point - (a + f * ab)))
        station += math.sqrt(length2)
    return station, float(np.linalg.norm(point - np.asarray(vertices[-1], float)))


def reachable_join_candidates(legs, position, tangent, stop_distance, dynamics):
    """Q1 (v3): the waypoint indices k >= 1 at which a superseding stage may be joined instead of its first waypoint,
    in arc-length order, and the skip geometry.

    `legs` are the stage's prepared Legs (leg k ends at waypoint w_k; leg 0 starts at the prepared start); joining at
    w_k replaces legs 0..k by one approach leg from the handover `position` to w_k. Waypoint w_i (never the final
    one) may be skipped when it lies behind the vehicle or inside its stopping distance along the new polyline
    (station sigma_i <= sigma_h + stop_distance, sigma_h the first projection of the handover position onto
    anchored polyline, with stations relative to w_0) and its signed lead along the executed tangent is at most
    stop_distance. It must also lie within the declared cut distance d_max of the handover position. The leading run of such waypoints
    is the skip region; the waypoint after each skippable one is a candidate. The region also ends at a commanded leg
    (w_{i-1} -> w_i, i >= 1) that is not a translation leg (commanded rotation, micro and dwell legs rest at their
    waypoints, including leg zero) and at a forward rest corner (vertex_class 'rest'). A candidate at most
    TRANSLATION_M from the
    handover position, or (moving handover, `tangent` given) whose approach deflects from the tangent by more than
    max_deflection (plan_items would refuse the join), is dropped without planning. Returns (candidates, info)."""
    if not legs:
        return [], dict(projection_station_m=0., projection_distance_m=0., stop_distance_m=float(stop_distance),
                        stations=[], skippable=0, dropped=0)
    waypoints = [np.asarray(leg.path.target.position, float) for leg in legs]
    position = np.asarray(position, float)
    stations = [0.]
    for a, b in zip(waypoints, waypoints[1:]):
        stations.append(stations[-1] + float(np.linalg.norm(b - a)))
    # Project on the anchored original polyline, including the approach leg. Starting at w_0 would clamp every
    # forward first waypoint to station zero and wrongly make a mandatory detour look already passed.
    anchor = np.asarray(legs[0].path.start.position, float)
    # A prepared approach pointing backwards is itself stale. Project on the ordered new waypoint run there;
    # otherwise retain the anchor so the distance still needed to a forward w_0 is represented.
    forward_approach = tangent is not None and float((waypoints[0] - anchor) @ np.asarray(tangent, float)) >= 0.
    sigma_h, distance = first_projection(position, ([anchor] + waypoints) if forward_approach else waypoints)
    if forward_approach:
        sigma_h -= float(np.linalg.norm(waypoints[0] - anchor))
    info = dict(projection_station_m=sigma_h, projection_distance_m=distance, stop_distance_m=float(stop_distance),
                stations=stations, skippable=0, dropped=0)
    candidates = []
    # A rotating rest has no translational tangent: there is no measured evidence that a point is behind it.
    # Preserve its ordinary rest_rotating / brake candidates instead of inferring direction from camera yaw.
    if tangent is None or legs[0].kind != 'translation':
        return candidates, info
    direction = np.asarray(tangent, float)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-12:
        return candidates, info
    direction = direction / norm
    for i in range(len(legs) - 1):
        if legs[i + 1].kind != 'translation':
            break
        signed_lead = float((waypoints[i] - position) @ direction)
        if signed_lead > stop_distance + 1e-12 or stations[i] > sigma_h + stop_distance + 1e-12 or \
                float(np.linalg.norm(waypoints[i] - position)) > dynamics.d_max + 1e-12:
            break
        if signed_lead > 1e-12 and vertex_class(legs[i], legs[i + 1], dynamics) == 'rest':
            break
        info['skippable'] = i + 1
        lead = waypoints[i + 1] - position
        length = float(np.linalg.norm(lead))
        if length <= TRANSLATION_M or deflection(direction, lead / length) > dynamics.delta_max + 1e-12:
            info['dropped'] += 1
            continue
        candidates.append(i + 1)
    return candidates, info


def _count(stats, geometry):
    n = len(geometry.lines)
    stats['merged'] += sum(len(line.legs) - 1 for line in geometry.lines)
    stats['blended'] += max(n - 1, 0)
    stats['deviation_m'] = max(stats['deviation_m'], geometry.max_deviation())
    for k in range(1, n):
        caps = [p[2] for p in geometry.pieces if p[5]]
        stats['corners'].append(dict(deflection_deg=round(math.degrees(geometry.vertex_delta[k]), 6),
                                     spacing_m=geometry.vertex_g[k], cut_distance_m=2. * geometry.vertex_g[k]))
    caps = [p[2] for p in geometry.pieces if p[5]]
    if caps:
        stats.setdefault('min_corner_cap_m_s', min(caps))
        stats['min_corner_cap_m_s'] = min(stats['min_corner_cap_m_s'], min(caps))


def corner_reference(dynamics, speed, yaw_rate, pitch_rate):
    """Corner caps and durations of two 1 m legs at 30 / 45 / 60 deg (at the declared speed), for receipts."""
    from activebench.common.camera import CameraPose
    from activebench.runner import SegmentPath
    motion = _Motion(speed, yaw_rate, pitch_rate)
    # This metadata reference is a level-only synthetic corner, not the episode's camera range.
    if dynamics.model == MODEL_V4:
        motion.pitch_range = (-math.pi / 2., math.pi / 2.)
    rows = {}
    for deg in (30., 45., 60.):
        a = CameraPose.from_xyz_yaw_pitch([0., 0., 0.])
        b = CameraPose.from_xyz_yaw_pitch([1., 0., 0.])
        c = CameraPose.from_xyz_yaw_pitch([1. + math.cos(math.radians(deg)), 0., math.sin(math.radians(deg))])
        legs = [Leg(SegmentPath(a, b), 1. / speed), Leg(SegmentPath(b, c), 1. / speed)]
        items, stats = plan_items(legs, dynamics, motion)
        rows['%g_deg' % deg] = dict(blended=stats['blended'] > 0, corner_cap_m_s=stats.get('min_corner_cap_m_s'),
                                    deviation_m=stats['deviation_m'], duration_s=sum(i[2] for i in items))
    return rows


class _Motion:
    def __init__(self, speed, yaw_rate, pitch_rate):
        self.speed, self.yaw_rate, self.pitch_rate = float(speed), float(yaw_rate), float(pitch_rate)


# --- profile (takeoff) paths on a sigma warp ------------------------------------------------------------------------

def profile_derivatives(profile, sigma):
    """d/dsigma and d2/dsigma2 of position (3-vector), yaw and pitch of a takeoff / takeoff-return profile."""
    state = profile.state(float(sigma))
    p1 = np.array([state.get('x_velocity_m_s', 0.), state['vertical_velocity_m_s'], state.get('z_velocity_m_s', 0.)])
    p2 = np.array([state.get('x_acceleration_m_s2', 0.), state['vertical_acceleration_m_s2'],
                   state.get('z_acceleration_m_s2', 0.)])
    return (p1, p2, state['yaw_rate_rad_s'], state['yaw_acceleration_rad_s2'],
            state.get('pitch_rate_rad_s', 0.), state.get('pitch_acceleration_rad_s2', 0.))


_TABLE_STEP = .01
_TABLES = {}


def _profile_table(profile):
    table = _TABLES.get(profile)
    if table is None:
        sigma = np.arange(0., profile.duration_s + _TABLE_STEP / 2., _TABLE_STEP)
        rows = [profile_derivatives(profile, s) for s in sigma]
        p1 = np.array([r[0] for r in rows])
        p2 = np.array([r[1] for r in rows])
        p3 = np.gradient(p2, _TABLE_STEP, axis=0)
        yaw1, yaw2 = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
        pitch1, pitch2 = np.array([r[4] for r in rows]), np.array([r[5] for r in rows])
        table = dict(lin1=np.linalg.norm(p1, axis=1), lin2=np.linalg.norm(p2, axis=1), lin3=np.linalg.norm(p3, axis=1),
                     yaw1=np.abs(yaw1), yaw2dec=np.where(yaw1 * yaw2 < 0., np.abs(yaw2), 0.),
                     pitch1=np.abs(pitch1), pitch2dec=np.where(pitch1 * pitch2 < 0., np.abs(pitch2), 0.))
        table['peaks'] = dict(acceleration_m_s2=float(table['lin2'].max()), jerk_m_s3=float(table['lin3'].max()),
                              yaw_acceleration_rad_s2=float(np.abs(yaw2).max()),
                              pitch_acceleration_rad_s2=float(np.abs(pitch2).max()))
        _TABLES[profile] = table
    return table


def profile_rest_instants(profile):
    """Profile times at which every component is at rest (velocities and accelerations zero)."""
    candidates = {0., float(profile.duration_s)}
    candidates.add(float(getattr(profile, 'rest_s', 0.)))
    candidates.update(float(t) for t, *_ in getattr(profile, 'height_knots', ()))
    if profile.duration_s > 21.:
        candidates.add(21.)
    rests = []
    for sigma in sorted(candidates):
        if 0. <= sigma <= profile.duration_s:
            p1, p2, y1, y2, t1, t2 = profile_derivatives(profile, sigma)
            if max(np.abs(p1).max(), np.abs(p2).max(), abs(y1), abs(y2), abs(t1), abs(t2)) <= 1e-12:
                rests.append(sigma)
    return rests


def _window_maxima(profile, low, high):
    table = _profile_table(profile)
    i0 = max(0, int(math.floor(low / _TABLE_STEP)))
    i1 = min(len(table['lin1']), int(math.ceil(high / _TABLE_STEP)) + 2)
    return {key: float(values[i0:i1].max()) * 1.02 if i1 > i0 else 0. for key, values in table.items()
            if key != 'peaks'}


def _sigma_bounds(m, dynamics):
    """(A_sigma, J_sigma) for a stop of the profile clock rate r: 1 -> 0 inside a window with maxima m.

    |a| <= lin2 r^2 + lin1 |rd| and |j| <= lin3 r^3 + 3 lin2 r |rd| + lin1 |rdd| (r <= 1). The jerk budget is split:
    A_sigma <= (J - lin3) / (6 lin2) leaves J_sigma >= (J - lin3) / (2 lin1) > 0, so the rate stop is feasible
    wherever the profile has jerk headroom (the largest A_sigma alone left a negative J_sigma at low stroke speed and
    the stop followed the profile for seconds)."""
    candidates = []
    if m['lin1'] > 1e-12:
        candidates.append((dynamics.A - m['lin2']) / m['lin1'])
        if m['lin2'] > 1e-12:
            candidates.append((dynamics.J - m['lin3']) / (6. * m['lin2']))
    if m['yaw1'] > 1e-12:
        candidates.append((dynamics.yaw_acceleration - m['yaw2dec']) / m['yaw1'])
    if m['pitch1'] > 1e-12:
        candidates.append((dynamics.pitch_acceleration - m['pitch2dec']) / m['pitch1'])
    if not candidates:
        return None
    A_sigma = min(candidates)
    if A_sigma <= 0.:
        return A_sigma, 0.
    J_sigma = ((dynamics.J - m['lin3'] - 3. * m['lin2'] * A_sigma) / m['lin1'] if m['lin1'] > 1e-12 else math.inf)
    return A_sigma, J_sigma


class ProfileStopPath:
    """A takeoff / takeoff-return path on a sigma warp: sigma(t) from a Profile1D in profile seconds (its rate r is
    the warp's velocity). Used for stops of nominal-clock profiles (or to follow one to its next rest instant)."""

    nonuniform_clock = True
    profile = None
    is_scan = False
    is_stop = True

    def __init__(self, base, sigma_profile, *, mode):
        self.base, self.sprof, self.mode = base, sigma_profile, mode
        self.D = float(base.profile.duration_s)
        self.duration = float(sigma_profile.duration)
        self.start, self.target = self.pose_at(0.), self.pose_at(1.)
        self.length = self.distance_between(0., 1.)
        s0, s1 = sigma_profile.state(0.)[0], sigma_profile.end[0]
        self._knots = [sigma_profile.time_at(t) for t, *_ in getattr(base.profile, 'height_knots', ()) if s0 < t < s1]

    def sigma_state(self, t):
        return self.sprof.state(min(max(float(t), 0.), self.duration))

    def pose_at(self, fraction):
        sigma = self.sigma_state(min(max(float(fraction), 0.), 1.) * self.duration)[0]
        return self.base.pose_at(min(max(sigma / self.D, 0.), 1.))

    def distance_between(self, left, right):
        if right <= left:
            return 0.
        s0, s1 = self.sigma_state(left * self.duration)[0], self.sigma_state(right * self.duration)[0]
        return self.base.distance_between(s0 / self.D, s1 / self.D) if s1 > s0 else 0.

    def moves_between(self, left, right):
        if right <= left:
            return False
        s0, s1 = self.sigma_state(left * self.duration)[0], self.sigma_state(right * self.duration)[0]
        return s1 > s0 and self.base.moves_between(s0 / self.D, s1 / self.D)

    def knot_times(self):
        return list(self._knots)

    def curved_spans(self):
        return [(0., self.duration)]

    def kinematics_t(self, t):
        sigma, r, rd, rdd = self.sigma_state(t)
        return profile_kinematics(self.base.profile, sigma, r, rd, rdd)

    def kinematics(self, fraction):
        return self.kinematics_t(min(max(float(fraction), 0.), 1.) * self.duration)


def profile_kinematics(profile, sigma, r=1., rd=0., rdd=0.):
    p1, p2, y1, y2, t1, t2 = profile_derivatives(profile, sigma)
    return dict(sigma=sigma, r=r, rd=rd, velocity=p1 * r, acceleration=p2 * r * r + p1 * rd,
                yaw_rate=y1 * r, pitch_rate=t1 * r, yaw_acceleration=y2 * r * r + y1 * rd,
                pitch_acceleration=t2 * r * r + t1 * rd)


def profile_stop(base, sigma0, dynamics):
    """Stop a nominal-clock (r = 1) profile path at profile time sigma0: the rate r goes 1 -> 0 (jerk-limited in sigma
    with headroom bounds over the window it covers), or, without headroom, the profile is followed to its next rest
    instant. Returns (ProfileStopPath, sigma_rest) or (None, sigma0) at rest."""
    profile = base.profile
    p1, p2, y1, y2, t1, t2 = profile_derivatives(profile, sigma0)
    if max(np.abs(p1).max(), np.abs(p2).max(), abs(y1), abs(y2), abs(t1), abs(t2)) <= REST_V:
        return None, sigma0
    rests = [s for s in profile_rest_instants(profile) if s > sigma0 + 1e-12] or [float(profile.duration_s)]
    following = rests[0]
    window = .5
    for _ in range(6):
        high = min(profile.duration_s, sigma0 + window)
        bounds = _sigma_bounds(_window_maxima(profile, sigma0, high), dynamics)
        if bounds is None or bounds[0] <= 0. or bounds[1] <= 0.:
            break
        pieces = stop(1., 0., bounds[0], bounds[1])
        extent = _integrate(1., 0., pieces)[1]
        if sigma0 + extent >= following:
            break
        if sigma0 + extent <= high + 1e-12:
            prof = Profile1D(sigma0, 1., 0.)
            prof.extend(pieces)
            prof.settle(v=0., a=0.)
            return ProfileStopPath(base, prof, mode='jerk_limited_rate_stop'), prof.end[0]
        window = max(window * 1.25, extent * 1.05)
    prof = Profile1D(sigma0, 1., 0.)
    prof.append(following - sigma0, 0., 0.)
    prof.settle(q=following)
    return ProfileStopPath(base, prof, mode='follow_profile_to_rest'), following


# --- takeoff profile peaks (admission) -----------------------------------------------------------------------------

def profile_peaks(profile):
    """Peak linear acceleration / jerk and angular accelerations of a profile (dense 10 ms table; jerk by finite
    differences of the analytic acceleration)."""
    return dict(_profile_table(profile)['peaks'])


def profile_rejection(profile, dynamics):
    """'takeoff_dynamics_incompatible' when a profile's declared peaks exceed the dynamics limits."""
    peaks = profile_peaks(profile)
    limits = dict(acceleration_m_s2=dynamics.A, jerk_m_s3=dynamics.J,
                  yaw_acceleration_rad_s2=dynamics.yaw_acceleration,
                  pitch_acceleration_rad_s2=dynamics.pitch_acceleration)
    # the 10 ms finite-difference jerk of the analytic acceleration carries a 2 % tolerance
    slack = dict(jerk_m_s3=.02 * dynamics.J)
    if any(not within(peaks[k], limits[k] + slack.get(k, 0.)) for k in limits):
        return 'takeoff_dynamics_incompatible'
    return None


def within(value, limit):
    return value <= limit * (1. + LIMIT_REL) + LIMIT_ABS


class PitchBoundsError(RuntimeError):
    """v4 hard bound cannot be established; never repair it by clipping executed poses."""


def require_pitch_pose(pose, dynamics, motion):
    if dynamics is None or dynamics.model != MODEL_V4:
        return
    bounds = getattr(motion, 'pitch_range', None)
    if bounds is None:
        raise PitchBoundsError('v4 requires a declared pitch range')
    pitch = float(pose.pitch)
    if not math.isfinite(pitch) or not bounds[0] - OVERSHOOT_TOL <= pitch <= bounds[1] + OVERSHOOT_TOL:
        raise PitchBoundsError('v4 executed/initial pitch outside declared hard bounds')


def require_pitch_path(path, dynamics, motion):
    """Certify the complete continuous pitch path before admission, including the inherited angular stop.

    Chain extrema are analytic roots of piecewise angular profiles. Rotation/micro runs interpolate monotonically
    in q, so their extrema occur at executed leg ends. Named takeoff profiles declare their full offset envelope;
    their stops are time-warps of the same bounded path. Unknown paths fail closed rather than sampling a guess.
    """
    if dynamics is None or dynamics.model != MODEL_V4:
        return
    from activebench.runner import SegmentPath
    from activebench.realtime_scan import ScanPath
    from activebench.realtime_takeoff import TakeoffPath, TakeoffReturnPath
    require_pitch_pose(path.start, dynamics, motion)
    if isinstance(path, ChainPath):
        low, high = path.pitch.extrema(0., path.duration)
        values = (low[0], high[0])
    elif isinstance(path, RunPath):
        q0, q1 = path.q_state(0.)[0], path.q_state(path.duration)[0]
        q = [q0, q1] + [x for x in path.q_knots if q0 < x < q1]
        values = [path.pose_q(x).pitch for x in q]
    elif isinstance(path, ProfileStopPath):
        # The sigma clock may stop early; certifying the whole original envelope is conservative and exact.
        return require_pitch_path(path.base, dynamics, motion)
    elif type(path) in (TakeoffPath, TakeoffReturnPath):
        offsets = getattr(path.profile, 'pitch_offset_range_rad', (0., 0.))
        values = (path.start.pitch + offsets[0], path.start.pitch + offsets[1])
    elif type(path) in (SegmentPath, ScanPath):
        values = (path.start.pitch, path.target.pitch)
    else:
        raise PitchBoundsError('v4 unsupported continuous pitch path: ' + type(path).__name__)
    low, high = motion.pitch_range
    if any(not math.isfinite(float(x)) or x < low - OVERSHOOT_TOL or x > high + OVERSHOOT_TOL for x in values):
        raise PitchBoundsError('v4 continuous pitch path exceeds declared hard bounds')


# --- audit -----------------------------------------------------------------------------------------------------------

def _kinematics_at(segment, stamp):
    path = segment.path
    local = min(max(stamp - segment.start, 0.), segment.duration)
    if hasattr(path, 'kinematics_t'):
        return path.kinematics_t(local)
    profile = getattr(path, 'profile', None)
    if profile is not None and hasattr(profile, 'duration_s') and hasattr(profile, 'state'):
        return profile_kinematics(profile, local * profile.duration_s / segment.duration)
    return None


JUNCTION_EPS_S = 1e-9


def _sampled(path, t0, t1, sample_s, inset=0.):
    """(local times, analytic kinematics rows) every sample_s over [t0 + inset, t1 - inset] (both ends included).

    A curved chain piece is sampled `inset` = JUNCTION_EPS_S inside its junctions: the time of a station found by
    bisection can fall an ulp before the profile piece that starts there, where the left piece's jerk (a straight
    piece's J) meets the right segment's v^3 dkappa/ds; the executed jerk steps at a junction and both one-sided limits
    are within the bounds, a sample mixing them is not."""
    if t1 - t0 > 4. * inset:
        t0, t1 = t0 + inset, t1 - inset
    times = np.arange(t0, t1 + sample_s / 2., sample_s)
    if len(times) == 0 or times[-1] < t1 - 1e-12:
        times = np.append(times, t1)
    times = np.minimum(times, t1)
    return times, [path.kinematics_t(t) for t in times]


def _path_class(path):
    """(class name, mode) of an executed path for the audit's argmax context."""
    if isinstance(path, ChainPath):
        return 'ChainPath', ('stop' if path.is_stop else 'join' if path.geometry.start_state is not None else 'plan')
    if isinstance(path, RunPath):
        return 'RunPath', '%s_%s' % (path.kind, 'stop' if path.is_stop else 'plan')
    if isinstance(path, ProfileStopPath):
        return 'ProfileStopPath', path.mode
    return type(path).__name__, None


def audit_segments(segments, dynamics, motion, upto, *, sample_s=1e-3):
    """Executed-trajectory audit up to `upto`: maxima of |v|, |a|, |j| and angular rates / accelerations; violations of
    the declared limits; position / velocity / acceleration continuity at executed segment junctions. Straight pieces
    and rotation runs exact (profile pieces); curved pieces and profile stops sampled every sample_s with analytic
    kinematics. Contact cuts are excluded and counted. `argmax` locates each maximum: the segment (index in
    `segments`, command id, start), the path class and mode, the chain piece, and the local / episode time of the
    sample (sampled pieces) or the local time span of the exact piece.

    Audit v5 (review fix 1) adds the rotation hull: a chain's yaw / pitch never leave the hull of each
    synchronisation interval (the waypoint values at its ends; on the first interval also the minimum stop from the
    start rate, so a join's or a stop's braking is allowed and a turn past both commands is not), and the executed
    pitch against motion.pitch_range (`pitch_range_excess_rad` whatever its cause; a violation only beyond the
    pitches the path was commanded to, which the runner reports to the method as attitude_limit_exceeded). A chain's
    commanded pitches are its waypoint values (a stop: its start) and the minimum stop from its start rate, the same
    first-interval hull; a rotation run's are its legs' ends; a profile stop's are its base profile's, every pitch it
    passes (second review, fix 6). v4 additionally hard-bounds raw executed pitch, including holds and nominal
    profiles, under audit_v6_hard_pitch; command-envelope widening never excuses its raw range violations."""
    from activebench.collision_motion import TruncatedPath
    maxima = dict(speed_m_s=0., acceleration_m_s2=0., jerk_m_s3=0., yaw_rate_rad_s=0., pitch_rate_rad_s=0.,
                  yaw_acceleration_rad_s2=0., pitch_acceleration_rad_s2=0., corner_deviation_m=0.,
                  join_deviation_m=0., join_deviation_beyond_first_leg_m=0., yaw_overshoot_rad=0.,
                  pitch_overshoot_rad=0., pitch_range_excess_rad=0., pitch_range_excess_beyond_command_rad=0.)
    argmax = {}
    pitch_range = getattr(motion, 'pitch_range', None)
    pitch_range = None if pitch_range is None else (float(pitch_range[0]), float(pitch_range[1]))

    def take_pitch(low, high, commanded):
        """Executed pitch extremes ((value, local time) pairs) of a path against the declared range, and against the
        range widened by the pitches the path was commanded to (a method's waypoint outside the range is its own,
        measured by attitude_limit_exceeded; the platform's motion must not add to it)."""
        if pitch_range is None:
            return
        for (value, local), bound, sign in ((low, pitch_range[0], -1.), (high, pitch_range[1], 1.)):
            take('pitch_range_excess_rad', max(sign * (value - bound), 0.), local)
            allowed = min([bound] + list(commanded)) if sign < 0. else max([bound] + list(commanded))
            take('pitch_range_excess_beyond_command_rad', max(sign * (value - allowed), 0.), local)
    contacts = audited = sampled = 0
    jumps, endpoint_jumps, rate_jumps, geometries = [], [], [], {}
    where = {}

    def take(name, value, local=None, span=None):
        value = float(value)
        if value > maxima[name] or (name not in argmax and value > 0.):
            maxima[name] = max(maxima[name], value)
            at = dict(where)
            if local is not None:
                at.update(local_s=float(local), time_s=float(at['segment_start_s'] + local))
            if span is not None:
                at['local_span_s'] = [float(span[0]), float(span[1])]
            argmax[name] = at

    def take_rows(times, rows, rotation=True):
        for t, r in zip(times, rows):
            take('speed_m_s', np.linalg.norm(r['velocity']), t)
            take('acceleration_m_s2', np.linalg.norm(r['acceleration']), t)
            if 'jerk' in r:
                take('jerk_m_s3', np.linalg.norm(r['jerk']), t)
            if rotation:
                for name in ('yaw', 'pitch'):
                    take(name + '_rate_rad_s', abs(r[name + '_rate']), t)
                    take(name + '_acceleration_rad_s2', abs(r[name + '_acceleration']), t)

    executed = [(index, s) for index, s in enumerate(segments) if s.start < upto and min(s.end, upto) > s.start]
    for index, segment in executed:
        path = segment.path
        if isinstance(path, TruncatedPath):
            contacts += 1
            if dynamics.model == MODEL_V4:
                # Impact acceleration is excluded, but its actual held orientation is not exempt from hard bounds.
                values = [(float(segment.pose_at(t).pitch), t - segment.start)
                          for t in (segment.start, min(segment.end, upto))]
                if pitch_range is not None:
                    maxima['pitch_range_excess_rad'] = max(maxima['pitch_range_excess_rad'],
                        max(max(pitch_range[0] - x, x - pitch_range[1], 0.) for x, _ in values))
            continue
        t_end = min(segment.end, upto) - segment.start
        cls, mode = _path_class(path)
        where.clear()
        where.update(segment=index, command_id=segment.command_id, segment_start_s=float(segment.start),
                     path=cls, mode=mode)
        # intra-segment continuity at the executed end: the left limit meets the end pose (a path whose end pose is
        # its exact target, but whose curve ends elsewhere, jumps there in one tick)
        delta = min(1e-6, t_end / 2.)
        if delta > 0.:
            stamp = segment.start + t_end
            pjump = float(np.linalg.norm(np.asarray(segment.pose_at(stamp).position)
                                         - np.asarray(segment.pose_at(stamp - delta).position)))
            if pjump > 1e-6 + float(motion.speed) * delta:
                endpoint_jumps.append(dict(time_s=stamp, position_jump_m=pjump, command_id=segment.command_id))
        if dynamics.model == MODEL_V4 and not isinstance(path, (ChainPath, RunPath, ProfileStopPath)):
            # Dwell / nominal-clock profiles are not part of the historical v5 kinematic audit. In v4 their
            # executed raw pitch is still hard-bounded. Named pitch excitation is monotone between declared knots.
            stamps = [0., t_end]
            profile = getattr(path, 'profile', None)
            if profile is not None and hasattr(profile, 'duration_s'):
                scale = segment.duration / profile.duration_s
                stamps += [t * scale for t, _ in getattr(profile, 'pitch_knots', ()) if 0. < t * scale < t_end]
            values = [(float(segment.pose_at(segment.start + t).pitch), t) for t in stamps]
            take_pitch(min(values), max(values), [])
        if isinstance(path, ChainPath):
            audited += 1
            geometry = path.geometry
            geometries.setdefault(id(geometry), (geometry, dict(where)))
            s_lo, s_hi = path.s_state(0.)[0], path.s_state(t_end)[0]
            for k, p in enumerate(geometry.pieces):
                if p[1] <= s_lo or p[0] >= s_hi:
                    continue
                t0 = path.prof.time_at(max(p[0], s_lo))
                t1 = min(path.prof.time_at(min(p[1], s_hi)), t_end)
                where.update(piece=k, piece_kind='curved' if p[5] else 'straight')
                if p[5]:
                    times, rows = _sampled(path, t0, t1, sample_s, JUNCTION_EPS_S)
                    sampled += len(rows)
                    take_rows(times, rows, rotation=False)
                else:
                    v, a, j = path.prof.maxima(t0, t1)
                    span = (t0, t1)
                    take('speed_m_s', v, span=span)
                    take('acceleration_m_s2', a, span=span)
                    take('jerk_m_s3', j, span=span)
            # v2 rotation axes: exact per synchronisation interval (piecewise-constant angular acceleration)
            where.pop('piece', None)
            where.pop('piece_kind', None)
            bounds = list(path.sync_t) + ([path.duration] if path.sync_t[-1] < path.duration else [])
            pitch_low = pitch_high = None
            for k, (t0, t_full) in enumerate(zip(bounds, bounds[1:])):
                t1 = min(t_full, t_end)
                if t1 <= t0:
                    continue
                where.update(sync_interval=k)
                span = (t0, t1)
                for name, axis, alpha in (('yaw', path.yaw, dynamics.yaw_acceleration),
                                          ('pitch', path.pitch, dynamics.pitch_acceleration)):
                    rate, acceleration, _ = axis.maxima(t0, t1)
                    take(name + '_rate_rad_s', rate, span=span)
                    take(name + '_acceleration_rad_s2', acceleration, span=span)
                    # review fix 1: no executed rotation leaves its interval's hull: the waypoint values at both
                    # ends, and on the first interval the minimum stop from the start rate (a join's or a stop's)
                    q0, w0 = axis.state(t0)[:2]
                    q1 = axis.state(t_full)[0]
                    hull = first_interval_hull(q0, q1, w0, alpha) if k == 0 else (min(q0, q1), max(q0, q1))
                    low, high = axis.extrema(t0, t1)
                    take(name + '_overshoot_rad', max(hull[0] - low[0], 0.), low[1])
                    take(name + '_overshoot_rad', max(high[0] - hull[1], 0.), high[1])
                    if name == 'pitch':
                        pitch_low = low if pitch_low is None or low[0] < pitch_low[0] else pitch_low
                        pitch_high = high if pitch_high is None or high[0] > pitch_high[0] else pitch_high
            where.pop('sync_interval', None)
            if pitch_low is not None:
                # second review, fix 6: the pitches a chain was commanded to are its waypoint values (a stop: its
                # start) and, as in the hull above, the minimum stop from its start rate: a stop's or a join's first
                # interval carrying an out-of-range commanded rotation on by w0 |w0| / (2 alpha) is the declared
                # minimum stop, not platform motion past the command
                q0, w0 = path.pitch.state(0.)[:2]
                commanded = [q0] if path.is_stop else [path.pitch.state(t)[0] for t in path.sync_t]
                commanded.append(q0 + w0 * abs(w0) / (2. * dynamics.pitch_acceleration))
                take_pitch(pitch_low, pitch_high, commanded)
        elif isinstance(path, RunPath):
            audited += 1
            for k, (leg, q0, q1) in enumerate(zip(path.legs, path.q_knots, path.q_knots[1:])):
                t0, t1 = path.prof.time_at(q0), min(path.prof.time_at(q1), t_end)
                if t1 <= t0:
                    continue
                where.update(leg=k)
                qd, qdd, qddd = path.prof.maxima(t0, t1)
                lin = float(np.linalg.norm(leg.dp_dq))
                span = (t0, t1)
                take('speed_m_s', lin * qd, span=span)
                take('acceleration_m_s2', lin * qdd, span=span)
                take('jerk_m_s3', lin * qddd, span=span)
                for name, kq in (('yaw', leg.dyaw_dq), ('pitch', leg.dpitch_dq)):
                    take(name + '_rate_rad_s', abs(kq) * qd, span=span)
                    take(name + '_acceleration_rad_s2', abs(kq) * qdd, span=span)
            # pitch is linear in the non-decreasing q on each leg: its extremes are at the executed leg ends
            where.pop('leg', None)
            stamps = [0.] + [path.prof.time_at(q) for q in path.q_knots[1:-1]] + [t_end]
            pitches = [(float(path.pose_at(min(t / path.duration, 1.) if path.duration > 0. else 1.).pitch), t)
                       for t in stamps if t <= t_end]
            take_pitch(min(pitches), max(pitches), [leg.path.start.pitch for leg in path.legs]
                       + [leg.path.target.pitch for leg in path.legs])
        elif isinstance(path, ProfileStopPath):
            audited += 1
            times, rows = _sampled(path, 0., t_end, sample_s)
            sampled += len(rows)
            acc = np.array([r['acceleration'] for r in rows])
            take_rows(times, rows)
            pitches = [(float(path.pose_at(min(t / path.duration, 1.) if path.duration > 0. else 1.).pitch), t)
                       for t in times]
            # second review, fix 6: a profile stop moves along its base profile's commanded pose path (a sigma
            # warp): the pitches it was commanded to are the base profile's over the profile time it covers
            profile_pitches = [float(path.base.pose_at(min(max(path.sigma_state(t)[0] / path.D, 0.), 1.)).pitch)
                               for t in times]
            take_pitch(min(pitches), max(pitches), [min(profile_pitches), max(profile_pitches)])
            if len(acc) > 1:
                fd = np.linalg.norm(np.diff(acc, axis=0), axis=1) / sample_s
                i = int(np.argmax(fd))
                take('jerk_m_s3', fd[i], span=(times[i], times[i + 1]))
    executed = [s for _, s in executed]
    for left, right in zip(executed, executed[1:]):
        if abs(left.end - right.start) > 1e-12 or isinstance(left.path, TruncatedPath) or isinstance(right.path, TruncatedPath):
            continue
        a, b = _kinematics_at(left, left.end), _kinematics_at(right, right.start)
        pa, pb = left.pose_at(left.end).position, right.pose_at(right.start).position
        pjump = float(np.linalg.norm(np.asarray(pa) - np.asarray(pb)))
        vjump = ajump = wjump = 0.
        if a is not None and b is not None:
            vjump = float(np.linalg.norm(np.asarray(a['velocity']) - np.asarray(b['velocity'])))
            ajump = float(np.linalg.norm(np.asarray(a['acceleration']) - np.asarray(b['acceleration'])))
            wjump = max(abs(float(a['yaw_rate']) - float(b['yaw_rate'])),
                        abs(float(a['pitch_rate']) - float(b['pitch_rate'])))
        elif a is not None or b is not None:
            k = a if a is not None else b
            vjump = float(np.linalg.norm(k['velocity']))
            ajump = float(np.linalg.norm(k['acceleration']))
            wjump = max(abs(float(k['yaw_rate'])), abs(float(k['pitch_rate'])))
        if max(pjump, vjump, ajump) > 1e-6:
            jumps.append(dict(time_s=right.start, position_jump_m=pjump, velocity_jump_m_s=vjump,
                              acceleration_jump_m_s2=ajump, command_id=right.command_id))
        if wjump > 1e-6:
            rate_jumps.append(dict(time_s=right.start, rate_jump_rad_s=wjump, command_id=right.command_id))
    for geometry, at in geometries.values():
        where.clear()
        where.update(at)
        take('corner_deviation_m', geometry.max_deviation())
        if geometry.start_state is not None:
            take('join_deviation_m', geometry.join_deviation())
            take('join_deviation_beyond_first_leg_m', geometry.join_deviation_beyond_first_line())
    # The G2 join's deviation (momentum from the superseded motion) is reported, not bounded by max_deviation.
    limits = dict(speed_m_s=motion.speed, acceleration_m_s2=dynamics.A, jerk_m_s3=dynamics.J,
                  yaw_rate_rad_s=motion.yaw_rate, pitch_rate_rad_s=motion.pitch_rate,
                  yaw_acceleration_rad_s2=dynamics.yaw_acceleration,
                  pitch_acceleration_rad_s2=dynamics.pitch_acceleration, corner_deviation_m=dynamics.e_max)
    # Profile stops are sampled (1 ms finite-difference jerk); their limits carry the sampling tolerance.
    slack = dict(jerk_m_s3=1e-3 * dynamics.J if sampled else 0.)
    # review fix 1 (audit v5): rotation overshoot beyond its interval's hull, and the executed pitch beyond the
    # declared pitch range (and beyond the commanded pitches of the same path)
    limits.update(yaw_overshoot_rad=OVERSHOOT_TOL, pitch_overshoot_rad=OVERSHOOT_TOL)
    if pitch_range is not None:
        limits['pitch_range_excess_beyond_command_rad'] = OVERSHOOT_TOL
        if dynamics.model == MODEL_V4:
            limits['pitch_range_excess_rad'] = OVERSHOOT_TOL
    violations = [dict(quantity=key, maximum=maxima[key], limit=limit, argmax=argmax.get(key))
                  for key, limit in limits.items() if not within(maxima[key], limit + slack.get(key, 0.))]
    return dict(schema=('activebench_motion_dynamics_audit_v6_hard_pitch' if dynamics.model == MODEL_V4
                        else 'activebench_motion_dynamics_audit_v5'), maxima=maxima, argmax=argmax, limits=limits,
                pitch_range_rad=None if pitch_range is None else list(pitch_range),
                violations=violations + [dict(quantity='g2_continuity', **jump) for jump in jumps]
                + [dict(quantity='endpoint_continuity', **jump) for jump in endpoint_jumps]
                + [dict(quantity='angular_rate_continuity', **jump) for jump in rate_jumps],
                audited_segments=audited, sampled_states=sampled, contact_impacts_excluded=contacts,
                scope='exact per-piece maxima over straight chain pieces and rotation runs; 1 ms analytic samples of '
                      'curved chain pieces and profile stops; exact per-interval maxima of chain yaw / pitch axes; '
                      'nominal-clock takeoff profiles are checked at admission; contact cuts are impacts; position '
                      'continuity at every executed segment end (1 us left limit) and junction; yaw / pitch rate '
                      'continuity at every junction; corner deviation of executed chains (planning samples) against '
                      'max_deviation; G2 join deviation (momentum, in total and beyond the first leg) reported '
                      'without a limit; chain yaw / pitch exact extrema per synchronisation interval against the '
                      'interval hull (its waypoint values, on the first interval also the minimum stop from the start '
                      'rate); executed pitch of chains, rotation runs and profile stops against the declared pitch '
                      'range (excess reported; a violation where it also exceeds the pitches the path was commanded '
                      'to: a chain\'s waypoint values and the minimum stop from its start rate, a rotation run\'s leg '
                      'ends, a profile stop\'s base profile)')
