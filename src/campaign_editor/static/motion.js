// Pure motion helpers. World positions are metres, +Y is up. Human root yaw
// follows Habitat's articulated-asset convention; rigid yaw rotates around +Y.
const TAU = 2 * Math.PI;
const mod = (value, period) => (value % period + period) % period;
const length = value => Math.hypot(...value);
const difference = (b, a) => b.map((v, i) => v - a[i]);
const ordered = value => value && typeof value === 'object' ?
  (Array.isArray(value) ? value.map(ordered) :
    Object.fromEntries(Object.keys(value).sort().map(k => [k, ordered(value[k])]))) : value;
const canonical = value => JSON.stringify(ordered(value));
// Backend tracks are immutable snapshots. Replacing either track array forces
// validation again; each sample still guards the selected local segment.
const travelTracks = new WeakMap();

function travelTrack(motion) {
  const {times, positions} = motion;
  const cached = travelTracks.get(motion);
  if (cached?.times === times && cached.positions === positions) return cached;
  if (!Array.isArray(times) || times.length < 2 || !times.every((v, i) => Number.isFinite(v) && (!i || v > times[i - 1])) ||
      !Array.isArray(positions) || positions.length !== times.length ||
      !positions.every(p => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite))) throw new Error('Invalid recorded travel track.');
  const track = {times, positions};
  travelTracks.set(motion, track);
  return track;
}

/** Envelope/root dimensions are actual metres; only the source-floor reference scales. */
export function humanVisualFloorOffset(actor) {
  const scale = actor.uniform_scale ?? 1;
  if (typeof scale !== 'number' || !Number.isFinite(scale) || scale <= 0) throw new Error('Human uniform_scale must be positive and finite.');
  return actor.grounding?.schema === 'native_gait_skin_floor_v1' ?
    actor.root_height - actor.grounding.reference_root_height_m * scale : 0;
}

function recordedPose(motion, time) {
  const times = motion.times;
  if (!times?.length || times.length < 2) throw new Error('Motion record requires at least two knots.');
  if (time < times[0] - 1e-7 || time > times.at(-1) + 1e-7) throw new Error('Time is outside the recorded trajectory.');
  time = Math.max(times[0], Math.min(time, times.at(-1)));
  let lo = 0, hi = times.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid] <= time) lo = mid + 1; else hi = mid;
  }
  const i = Math.min(Math.max(lo - 1, 0), times.length - 2);
  const weight = Math.max(0, Math.min(1, (time - times[i]) / (times[i + 1] - times[i])));
  const a = motion.positions[i], b = motion.positions[i + 1];
  const delta = mod(motion.yaws[i + 1] - motion.yaws[i] + Math.PI, TAU) - Math.PI;
  return [a.map((v, axis) => v + weight * (b[axis] - v)), motion.yaws[i] + weight * delta];
}

function patrolCursor(trajectory, time) {
  const mode = trajectory.mode ?? 'loop';
  const points = mode === 'loop' ? [...trajectory.waypoints, trajectory.waypoints[0]] : trajectory.waypoints;
  const lengths = points.slice(1).map((p, i) => length(difference(p, points[i])));
  const total = lengths.reduce((sum, value) => sum + value, 0);
  if (!(total > 0)) throw new Error('Trajectory has zero path length.');
  let distance = (time + (trajectory.phase ?? 0)) * (trajectory.speed ?? .5);
  let reverse = false;
  if (mode === 'loop') distance = mod(distance, total);
  else {
    distance = mod(distance, 2 * total);
    if (distance > total) { distance = 2 * total - distance; reverse = true; }
  }
  // NumPy's searchsorted(side='right') selects the outgoing segment at knots.
  let index = 0;
  while (index < lengths.length - 1 && distance >= lengths[index]) distance -= lengths[index++];
  const a = points[index], b = points[index + 1];
  const alpha = lengths[index] > 0 ? distance / lengths[index] : 0;
  return {index, a, b, alpha, reverse};
}

function patrolPose(trajectory, kind, time) {
  const {a, b, alpha, reverse} = patrolCursor(trajectory, time);
  let tangent = difference(b, a);
  if (length(tangent) === 0) tangent = [1, 0, 0];
  if (reverse) tangent = tangent.map(v => -v);
  const yaw = trajectory.face_motion === false ? 0 : kind === 'human' ?
    Math.atan2(-tangent[2], tangent[0]) : Math.atan2(tangent[0], tangent[2]);
  const offset = kind === 'human' ? (trajectory.heading_offset_rad ?? 0) : 0;
  if (typeof offset !== 'number' || !Number.isFinite(offset)) throw new Error('Human heading offset must be finite.');
  return [a.map((v, axis) => v + alpha * (b[axis] - v)), yaw + offset];
}

/** Move one path point. A gesture must reuse the returned index on later moves.
 * At an interior cursor position insert one local point; existing coordinates,
 * speed and phase stay unchanged. Closing edges append before loop closure.
 */
export function moveActorWaypoint(actor, time, position, pointIndex = null) {
  if (!Array.isArray(position) || position.length !== 3 || !position.every(Number.isFinite)) throw new Error('Waypoint must be finite XYZ metres.');
  if (!Number.isFinite(time) || time < 0) throw new Error('Scene time must be finite and nonnegative.');
  const trajectory = actor.trajectory || {};
  if (trajectory.type !== 'waypoint_patrol') throw new Error('Convert this trajectory to editable waypoints before moving a path point.');
  const points = trajectory.waypoints;
  let inserted = false;
  if (pointIndex === null) {
    const {index, a, b, alpha} = patrolCursor(trajectory, time);
    const origin = a.map((v, axis) => v + alpha * (b[axis] - v));
    if (length(difference(position, origin)) <= 1e-10) return {pointIndex: null, inserted: false, changed: false};
    if (length(difference(origin, a)) <= 1e-7) pointIndex = index;
    else if (length(difference(origin, b)) <= 1e-7) pointIndex = (index + 1) % points.length;
    else {
      pointIndex = index + 1;
      points.splice(pointIndex, 0, origin);
      inserted = true;
    }
  }
  if (!Number.isInteger(pointIndex) || pointIndex < 0 || pointIndex >= points.length) throw new Error('Waypoint index is out of range.');
  const changed = inserted || points[pointIndex].some((v, axis) => v !== position[axis]);
  points[pointIndex] = [...position];
  return {pointIndex, inserted, changed};
}

/** Evaluate a live actor, using a matching backend record for resolved tracks. */
export function actorPose(actor, kind, time, record = null) {
  time = Number(time);
  if (!Number.isFinite(time) || time < 0) throw new Error('Scene time must be finite and nonnegative.');
  const trajectory = actor.trajectory || {};
  const matching = record?.motion && (!record.name || record.name === actor.name) &&
    (!record.source_trajectory || canonical(record.source_trajectory) === canonical(trajectory));
  if (matching && (record.motion.type === 'recorded' || trajectory.type === 'random_walk')) {
    const motion = record.motion;
    if (motion.horizon_s != null && time > motion.horizon_s + 1e-7) throw new Error('Time is outside the motion horizon.');
    return motion.type === 'recorded' ? recordedPose(motion, time) : patrolPose(motion, kind, time);
  }
  if (trajectory.type === 'waypoint_patrol') return patrolPose(trajectory, kind, time);
  if (trajectory.type === 'circle') {
    const speed = trajectory.angular_speed ?? .5;
    const angle = (trajectory.phase ?? 0) + speed * time;
    const yaw = trajectory.face_motion === false ? 0 : Math.atan2(-Math.sin(angle) * Math.sign(speed), Math.cos(angle) * Math.sign(speed));
    return [[trajectory.center[0] + Math.cos(angle) * trajectory.radius, trajectory.center[1], trajectory.center[2] + Math.sin(angle) * trajectory.radius], yaw];
  }
  // A seeded random path and immutable recording cannot be inferred faithfully
  // from one proxy position. The caller can show a stale/unavailable marker.
  throw new Error('Load current motion data before previewing this trajectory.');
}

/** World horizontal travel tangent, independent of asset/root heading.
 * Exact knots select the outgoing segment; a recording's final knot uses its
 * last segment. Stationary or vertical-only motion has no horizontal arrow.
 */
export function actorTravelDirection(actor, kind, time, record = null) {
  time = Number(time);
  if (!Number.isFinite(time) || time < 0) throw new Error('Scene time must be finite and nonnegative.');
  const unit = delta => {
    if (!Array.isArray(delta) || delta.length !== 3 || !delta.every(Number.isFinite)) throw new Error('Travel displacement must be finite XYZ.');
    const norm = Math.hypot(delta[0], delta[2]);
    return norm > 0 ? [delta[0] / norm, 0, delta[2] / norm] : null;
  };
  const trajectory = actor.trajectory || {};
  const matching = record?.motion && (!record.name || record.name === actor.name) &&
    (!record.source_trajectory || canonical(record.source_trajectory) === canonical(trajectory));
  let motion = trajectory;
  if (matching && (record.motion.type === 'recorded' || trajectory.type === 'random_walk')) {
    motion = record.motion;
    if (motion.horizon_s != null) {
      if (!Number.isFinite(motion.horizon_s) || motion.horizon_s < 0) throw new Error('Invalid motion horizon.');
      if (time > motion.horizon_s + 1e-7) throw new Error('Time is outside the motion horizon.');
    }
  }
  if (motion.type === 'recorded' && matching) {
    const {times, positions} = travelTrack(motion);
    if (time < times[0] - 1e-7 || time > times.at(-1) + 1e-7) throw new Error('Time is outside the recorded trajectory.');
    let lo = 0, hi = times.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (times[mid] <= time) lo = mid + 1; else hi = mid;
    }
    const i = Math.min(Math.max(lo - 1, 0), times.length - 2);
    const a = positions[i], b = positions[i + 1];
    if (!Number.isFinite(times[i]) || !Number.isFinite(times[i + 1]) || !(times[i + 1] > times[i]) ||
        ![a, b].every(p => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite))) throw new Error('Invalid recorded travel segment.');
    return unit(difference(b, a));
  }
  if (motion.type === 'waypoint_patrol') {
    const speed = motion.speed ?? .5;
    if (!Number.isFinite(speed) || speed < 0) throw new Error('Travel speed must be finite and nonnegative.');
    if (speed === 0) return null;
    const {a, b, alpha, reverse} = patrolCursor(motion, time);
    const backwards = reverse || ((motion.mode ?? 'loop') !== 'loop' && alpha === 1);
    return unit(difference(b, a).map(v => backwards ? -v : v));
  }
  if (motion.type === 'circle') {
    const speed = motion.angular_speed ?? .5, radius = motion.radius;
    const angle = (motion.phase ?? 0) + speed * time;
    return unit([-Math.sin(angle) * speed * radius, 0, Math.cos(angle) * speed * radius]);
  }
  throw new Error('Load current motion data before previewing this trajectory.');
}

/** Translate the complete authored path, preserving its timing and shape. */
export function translateActor(actor, delta) {
  if (!Array.isArray(delta) || delta.length !== 3 || !delta.every(Number.isFinite)) throw new Error('Translation must be finite XYZ metres.');
  const trajectory = actor.trajectory || {};
  const translate = point => {
    if (!Array.isArray(point) || point.length !== 3 || !point.every(Number.isFinite)) throw new Error('Trajectory contains an invalid position.');
    return point.map((value, i) => value + delta[i]);
  };
  if (trajectory.type === 'waypoint_patrol') trajectory.waypoints = trajectory.waypoints.map(translate);
  else if (trajectory.type === 'circle') trajectory.center = translate(trajectory.center);
  else throw new Error('Convert this trajectory to editable waypoints before moving the whole route.');
  return actor;
}
