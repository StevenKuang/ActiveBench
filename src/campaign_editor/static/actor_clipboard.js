/** In-memory single-actor snapshots. No file copying or collision certification. */
const own = (value, key) => Object.prototype.hasOwnProperty.call(value, key);
const record = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const clone = value => structuredClone(value);
const stable = value => JSON.stringify(value, (_key, item) => record(item)
  ? Object.fromEntries(Object.keys(item).sort().map(key => [key, item[key]])) : item);
const kinds = new Set(['human', 'object']);

function context(value) {
  if (!record(value) || typeof value.sceneId !== 'string' || !value.sceneId.trim() ||
      value.sceneIdentity == null || value.documentGeneration == null ||
      !['string', 'number'].includes(typeof value.documentGeneration) ||
      (typeof value.documentGeneration === 'number' && !Number.isFinite(value.documentGeneration))) {
    throw new TypeError('Clipboard requires scene identity and document generation');
  }
  if (!['d1', 'd2', 'd3'].includes(value.difficulty)) throw new TypeError('Actor copy/paste requires D1, D2 or D3');
}

function actorKind(actor, kind) {
  if (!record(actor) || !kinds.has(kind) || typeof actor.name !== 'string' || !actor.name.trim() || !record(actor.trajectory)) {
    throw new TypeError('Clipboard requires a named human or object with a trajectory');
  }
  if (own(actor, 'kind') && actor.kind !== kind && !(kind === 'object' && actor.kind === 'distractor')) {
    throw new TypeError('Clipboard actor kind mismatch');
  }
  if (kind === 'object') {
    if (typeof actor.object_template !== 'string' || !actor.object_template.trim() || own(actor, 'asset') ||
        !['waypoint_patrol', 'circle', 'random_walk'].includes(actor.trajectory.type)) {
      throw new TypeError('Clipboard object requires a native object template and trajectory');
    }
  } else if (typeof actor.asset !== 'string' || !actor.asset.trim() || typeof actor.motion !== 'string' ||
      !actor.motion.trim() || own(actor, 'object_template') || !['waypoint_patrol', 'recorded_crowd'].includes(actor.trajectory.type)) {
    throw new TypeError('Clipboard human requires an asset, motion and supported trajectory');
  }
}

// Scene geometry/support and asset measurements remain applicable at the exact
// same pose and size. Actor interactions and condition-wide results do not.
function stripInteractions(value, root = true) {
  if (Array.isArray(value)) return value.map(item => stripInteractions(item, false));
  if (!record(value)) return clone(value);
  const result = {};
  for (const [key, item] of Object.entries(value)) {
    const normalized = key.toLowerCase().replace(/[^a-z0-9]/g, '');
    if (/^(timedseparation|phase(?:s|proof|search|validation|clearance)?|initialclearance|initialcollision|overallvalidation|conditionvalidation|actorinteractions|objectpairs|humanpairs|pair|actorclearance|objectclearance|humanseparation|objectseparation|humanclearance|protectedstart|startclearance|startvalidation|startmargin)/.test(normalized) ||
        (normalized.includes('initial') && /clearance|collision|validation/.test(normalized)) ||
        (root && ['validation', 'validated', 'validationstatus', 'success', 'clipboard'].includes(normalized))) continue;
    result[key] = stripInteractions(item, false);
  }
  return result;
}

export function copyActor(options) {
  context(options);
  const {actor, kind, actorIndex, trajectorySeed} = options;
  actorKind(actor, kind);
  if (!Number.isSafeInteger(actorIndex) || actorIndex < 0) throw new RangeError('Source actor index must be a nonnegative integer');
  const snapshot = clone(actor);
  let inferredSeed = null;
  if (kind === 'object' && snapshot.trajectory.type === 'random_walk' && !own(snapshot.trajectory, 'seed')) {
    if (!Number.isSafeInteger(trajectorySeed) || trajectorySeed < 0 || !Number.isSafeInteger(trajectorySeed + actorIndex)) {
      throw new RangeError('Implicit random walk requires a valid source trajectory seed');
    }
    inferredSeed = trajectorySeed + actorIndex;
    snapshot.trajectory.seed = inferredSeed;
  }
  return {schema: 'single_actor_clipboard_v1', kind, actor: snapshot,
    sceneId: options.sceneId, sceneIdentity: clone(options.sceneIdentity),
    documentGeneration: options.documentGeneration, difficulty: options.difficulty,
    actorIndex, sourceName: actor.name, inferredSeed};
}

export function pasteActor(clipboard, target) {
  context(target);
  if (!record(clipboard) || clipboard.schema !== 'single_actor_clipboard_v1') throw new TypeError('Invalid actor clipboard');
  context(clipboard);
  actorKind(clipboard.actor, clipboard.kind);
  if (clipboard.sceneId !== target.sceneId || stable(clipboard.sceneIdentity) !== stable(target.sceneIdentity) ||
      clipboard.documentGeneration !== target.documentGeneration) {
    throw new TypeError('Actor clipboard belongs to another scene or document');
  }
  if (!Array.isArray(target.actors)) throw new TypeError('Paste requires the current target actor list');
  const result = clone(clipboard.actor), names = new Set(target.actors.map(actor => actor?.name));
  const base = result.name;
  for (let suffix = 2; names.has(result.name); suffix++) result.name = `${base}_${suffix}`;
  result.editor_provenance = stripInteractions(result.editor_provenance || {});
  result.editor_provenance.clipboard = {schema: 'same_scene_actor_copy_v1',
    source_scene_id: clipboard.sceneId, source_difficulty: clipboard.difficulty,
    source_actor_index: clipboard.actorIndex, source_name: clipboard.sourceName,
    target_difficulty: target.difficulty, path_preserved: true,
    interaction_validation_status: 'pending', initial_clearance_status: 'pending',
    collision_safety: 'not_certified'};
  if (clipboard.inferredSeed !== null) result.editor_provenance.clipboard.frozen_random_walk_seed = clipboard.inferredSeed;
  return result;
}
