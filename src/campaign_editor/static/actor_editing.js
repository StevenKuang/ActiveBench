/** Pure object-asset replacement. Native origins differ: path Y is never adjusted. */
const own = (value, key) => Object.prototype.hasOwnProperty.call(value, key);
const record = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const clone = value => structuredClone(value);
// Only native asset fields and the editor's explicit size metadata are supported.
const assetFields = ['object_template', 'scale', 'object_diag_m'];

function trustedHumanPairs(presets) {
  return new Set((presets || []).flatMap(preset => {
    const spec = preset?.spec ?? preset;
    return typeof spec?.asset === 'string' && typeof spec?.motion === 'string' ?
      [JSON.stringify([spec.asset, spec.motion])] : [];
  }));
}

function needsHumanHeading(actor, trusted) {
  const trajectory = actor?.trajectory;
  return trajectory?.type === 'waypoint_patrol' && trajectory.face_motion !== false &&
    !own(trajectory, 'heading_offset_rad') &&
    trusted.has(JSON.stringify([actor.asset, actor.motion]));
}

function applyHumanHeading(actor) {
  actor.trajectory.heading_offset_rad = Math.PI / 2;
  actor.editor_provenance = {...actor.editor_provenance, heading_alignment: {
    schema: 'native_gait_travel_alignment_v1', previous_offset: 'omitted',
    heading_offset_rad: Math.PI / 2, validation_status: 'pending',
  }};
}

/** Align an explicit authoring action only when its trusted native heading is missing. */
export function alignMissingHumanHeading(actor, presets) {
  if (!needsHumanHeading(actor, trustedHumanPairs(presets))) return {actor, aligned: false};
  const result = clone(actor);
  applyHumanHeading(result);
  return {actor: result, aligned: true};
}

/** Align trusted native walking assets without changing authored routes or history. */
export function alignMissingHumanHeadings(project, presets) {
  const trusted = trustedHumanPairs(presets);
  const aligned = [];
  for (const scene of project.scenes || []) {
    const sceneId = scene.id;
    for (const [difficulty, profile] of Object.entries(scene.difficulty_profiles || {})) {
      (profile.humans || []).forEach((actor, index) => {
        if (needsHumanHeading(actor, trusted)) {
          aligned.push({sceneId, difficulty, index, name: actor.name});
        }
      });
    }
  }
  if (!aligned.length) return {project, aligned};
  const result = clone(project);
  for (const {sceneId, difficulty, index} of aligned) {
    const actor = result.scenes.find(scene => scene.id === sceneId).difficulty_profiles[difficulty].humans[index];
    applyHumanHeading(actor);
  }
  return {project: result, aligned};
}

function objectSpec(value, description) {
  if (!record(value)) throw new TypeError(`${description} must be an object`);
  if (own(value, 'kind') && !['object', 'distractor'].includes(value.kind)) {
    throw new TypeError(`${description} must select an object, not a human`);
  }
  if (['asset', 'motion', 'appearance', 'root_height'].some(key => own(value, key))) {
    throw new TypeError(`${description} contains human asset fields`);
  }
  if (typeof value.object_template !== 'string' || !value.object_template.trim()) {
    throw new TypeError(`${description} requires an object_template`);
  }
  for (const key of ['scale', 'object_diag_m']) {
    if (key === 'scale' && value[key] === null) continue;
    if (own(value, key) && (typeof value[key] !== 'number' || !Number.isFinite(value[key]) || value[key] <= 0)) {
      throw new RangeError(`${description} ${key} must be a positive finite number`);
    }
  }
}

export function replaceObjectAsset(actor, preset) {
  objectSpec(actor, 'Actor');
  if (!record(actor.trajectory)) throw new TypeError('Actor requires a trajectory');
  if (!record(preset)) throw new TypeError('Preset must be an object');
  if (own(preset, 'kind') && !['object', 'distractor'].includes(preset.kind)) {
    throw new TypeError('Preset must select an object, not a human');
  }
  const spec = own(preset, 'spec') ? preset.spec : preset;
  objectSpec(spec, 'Preset');
  const sameScale = (actor.scale ?? null) === (spec.scale ?? null);
  const same = sameScale && ['object_template', 'object_diag_m'].every(key =>
    own(actor, key) === own(spec, key) && actor[key] === spec[key]);
  if (same) return clone(actor);

  // Construct from the new native spec. In particular an omitted scale means
  // use the new template's native scale, never the previous actor's override.
  const result = {};
  for (const key of assetFields) {
    if (own(spec, key) && !(key === 'scale' && spec[key] === null)) result[key] = clone(spec[key]);
  }
  if (own(actor, 'name')) result.name = clone(actor.name);
  result.trajectory = clone(actor.trajectory);
  result.editor_provenance = {
    schema: 'object_asset_replacement_v1',
    asset_replacement: {
      previous_template: actor.object_template,
      new_template: spec.object_template,
      path_preserved: true,
      validation_status: 'pending',
      grounding_status: 'unverified',
    },
  };
  return result;
}

const humanFields = ['asset', 'motion', 'appearance', 'root_height', 'body_radius',
  'body_height', 'uniform_scale', 'gait_phase', 'grounding'];
const humanDefaults = {appearance: 'custom', root_height: .9, body_radius: .3,
  body_height: 1.8, uniform_scale: 1, gait_phase: 0, grounding: null};
const stable = value => JSON.stringify(value, (_key, item) => record(item)
  ? Object.fromEntries(Object.keys(item).sort().map(key => [key, item[key]])) : item);

function humanSpec(value, description) {
  if (!record(value) || (own(value, 'kind') && value.kind !== 'human') || own(value, 'object_template')) {
    throw new TypeError(`${description} must select a human`);
  }
  for (const key of ['asset', 'motion']) {
    if (typeof value[key] !== 'string' || !value[key].trim()) throw new TypeError(`${description} requires ${key}`);
  }
  for (const key of ['root_height', 'body_radius', 'body_height', 'uniform_scale']) {
    if (own(value, key) && (typeof value[key] !== 'number' || !Number.isFinite(value[key]) || value[key] <= 0)) {
      throw new RangeError(`${description} ${key} must be positive and finite`);
    }
  }
  if (own(value, 'gait_phase') && (typeof value.gait_phase !== 'number' || !Number.isFinite(value.gait_phase))) {
    throw new RangeError(`${description} gait_phase must be finite`);
  }
  if (value.grounding != null) {
    const g = value.grounding;
    if (!record(g) || stable(Object.keys(g).sort()) !== stable(['asset_hashes', 'offsets_y_m', 'reference_root_height_m', 'schema']) ||
        g.schema !== 'native_gait_skin_floor_v1' || g.reference_root_height_m !== .9 ||
        !Array.isArray(g.offsets_y_m) || g.offsets_y_m.length !== 130 ||
        !g.offsets_y_m.every(v => typeof v === 'number' && Number.isFinite(v)) ||
        !record(g.asset_hashes) || Object.keys(g.asset_hashes).length !== 4 ||
        !Object.entries(g.asset_hashes).every(([path, hash]) => path && typeof hash === 'string' && /^[a-f0-9]{64}$/.test(hash)) ||
        !own(g.asset_hashes, value.asset) || !own(g.asset_hashes, value.motion) ||
        !own(g.asset_hashes, value.asset.replace(/\.[^/.]+$/, '.ao_config.json'))) {
      throw new TypeError(`${description} grounding must bind the new human asset and motion`);
    }
    // This checks receipt structure/path binding only. Native code independently
    // checks the complete asset quartet and actual hashes before allocation.
  }
}

export function replaceHumanAsset(actor, preset) {
  humanSpec(actor, 'Actor');
  if (!record(actor.trajectory) || !['waypoint_patrol', 'recorded_crowd'].includes(actor.trajectory.type)) {
    throw new TypeError('Human requires an editable waypoint or recorded_crowd trajectory');
  }
  if (!record(preset) || (own(preset, 'kind') && preset.kind !== 'human')) throw new TypeError('Preset must select a human');
  const spec = own(preset, 'spec') ? preset.spec : preset;
  humanSpec(spec, 'Preset');
  const same = humanFields.every(key => stable(actor[key] ?? humanDefaults[key]) === stable(spec[key] ?? humanDefaults[key]));
  if (same) return clone(actor);
  const result = {};
  for (const key of humanFields) {
    if (own(spec, key) && !(key === 'grounding' && spec[key] === null)) result[key] = clone(spec[key]);
  }
  if (own(actor, 'name')) result.name = clone(actor.name);
  result.trajectory = clone(actor.trajectory);
  result.editor_provenance = {schema: 'human_asset_replacement_v1', asset_replacement: {
    previous_asset: actor.asset, new_asset: spec.asset, path_preserved: true,
    validation_status: 'pending', grounding_status: spec.grounding == null ? 'unverified' : 'preset_receipt_requires_native_validation',
  }};
  return result;
}

/** Apply the nonnegative lift returned by backend floor checking, never certify it. */
export function liftActorPath(actor, liftM) {
  objectSpec(actor, 'Actor');
  if (typeof liftM !== 'number' || !Number.isFinite(liftM) || liftM < 0) throw new RangeError('Path lift must be nonnegative and finite');
  const t = actor.trajectory;
  if (!record(t) || !['waypoint_patrol', 'circle', 'random_walk'].includes(t.type)) {
    throw new TypeError('Floor lift supports waypoint_patrol, circle and random_walk objects only');
  }
  const points = t.type === 'waypoint_patrol' ? t.waypoints : t.type === 'circle' ? [t.center] : [t.bounds_min, t.bounds_max];
  if (!Array.isArray(points) || !points.length || !points.every(point =>
      Array.isArray(point) && point.length === 3 && point.every(v => typeof v === 'number' && Number.isFinite(v)) && Number.isFinite(point[1] + liftM))) {
    throw new TypeError('Floor lift requires finite XYZ path coordinates');
  }
  const result = clone(actor);
  if (liftM === 0) return result;
  const lifted = result.trajectory.type === 'waypoint_patrol' ? result.trajectory.waypoints :
    result.trajectory.type === 'circle' ? [result.trajectory.center] : [result.trajectory.bounds_min, result.trajectory.bounds_max];
  for (const point of lifted) point[1] += liftM;
  // Drop all prior scene placement/support certificates. The helper only applies
  // backend lift_m; it does not measure floor clearance or prove grounding.
  result.editor_provenance = {schema: 'object_asset_replacement_v1', asset_replacement: {
    ...(clone(actor.editor_provenance?.asset_replacement || {})),
    path_preserved: false, validation_status: 'pending', geometry_validation_status: 'pending',
    grounding_status: 'backend_lift_requires_validation',
    floor_adjustment: {lift_m: liftM, source: 'backend_lift_m', verification: 'not_performed_by_helper'},
  }};
  return result;
}
