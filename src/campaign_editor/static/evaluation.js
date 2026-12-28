/** Measured evaluation labels belong to exact scene, trajectory and camera inputs.
 * No simulator or renderer dependencies: these helpers also run in contract tests. */
export const DYNAMIC_PROFILES = ['d1', 'd2', 'd3'];

export function stableJSON(value) {
  if (Array.isArray(value)) return `[${value.map(stableJSON).join(',')}]`;
  if (value !== null && typeof value === 'object') return `{${Object.keys(value).sort().filter(key => value[key] !== undefined).map(key => `${JSON.stringify(key)}:${stableJSON(value[key])}`).join(',')}}`;
  return JSON.stringify(value);
}

export function regionalSource(project, scene, views = scene?.evaluation?.regional?.views || []) {
  const regional = scene?.evaluation?.regional || {};
  return {
    schema: 'activebench_editor_regional_source_v1',
    seed: project.seed,
    trajectory_seed: project.trajectory_seed,
    budget_seconds: project.budget_seconds,
    scene: {
      id: scene.id,
      config: scene.config,
      start_pose: scene.start_pose,
      constraints: scene.constraints,
      difficulty_profiles: scene.difficulty_profiles,
      regional_options: Object.fromEntries(Object.entries(regional).filter(([key]) => !['views', 'measurement'].includes(key)))
    },
    views
  };
}

export function regionalStatus(project, scene) {
  const measurement = scene?.evaluation?.regional?.measurement;
  if (!measurement) return {current: false, measurement: null, reason: 'not-generated'};
  const current = measurement.schema === 'activebench_editor_regional_measurement_v1' && measurement.protocol === 'severe-clean-editor-v1' &&
    stableJSON(measurement.source) === stableJSON(regionalSource(project, scene));
  return {current, measurement, reason: current ? 'measured' : 'stale'};
}

export function regionalViewInfo(project, scene, index, difficulty) {
  const status = regionalStatus(project, scene);
  const metric = status.measurement?.labels?.[index]?.[difficulty];
  if (difficulty === 'd0') return {kind: 'other', label: 'Static', metric: null, ...status};
  if (!status.current) return {kind: 'other', label: status.measurement ? 'Stale' : 'Unmeasured', metric, ...status};
  const kind = metric?.class === 'severe' ? 'severe' : metric?.class === 'clean' ? 'clean' : 'other';
  return {kind, label: kind === 'other' ? 'Other' : kind === 'clean' ? 'Clean' : 'Severe', metric, ...status};
}

export function regionalCounts(project, scene, difficulty) {
  const counts = {severe: 0, clean: 0, other: 0};
  (scene?.evaluation?.regional?.views || []).forEach((_, index) => counts[regionalViewInfo(project, scene, index, difficulty).kind]++);
  return counts;
}
