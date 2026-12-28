/** Local Campaign Studio. Habitat work stays in the server serial queue.
 * World coordinates: Y up, metres; OpenGL cameras look along −Z at zero yaw/pitch; positive pitch looks up.
 * The editable project is the only serialized UI state. Geometry, selections
 * and job receipts are session data, never hidden method inputs. */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { createGLTFLoader } from './gltf_compat.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { actorPose as motionActorPose, actorTravelDirection, translateActor, moveActorWaypoint, humanVisualFloorOffset } from './motion.js';
import { replaceObjectAsset, replaceHumanAsset, liftActorPath, alignMissingHumanHeading, alignMissingHumanHeadings } from './actor_editing.js';
import { copyActor, pasteActor } from './actor_clipboard.js';
import { ActorViewportModels } from './actor_models.js';
import { EmbodimentModel } from './embodiment_model.js';
import { MoveNavigation, navigationDelta, flushOrbitMotion } from './viewport_navigation.js';
import { DYNAMIC_PROFILES, regionalSource, regionalStatus, regionalViewInfo, regionalCounts, stableJSON } from './evaluation.js';
import { initLayout } from './layout.js';
const $ = id => document.getElementById(id);
const clone = value => structuredClone(value);
const DEG = 180 / Math.PI;
const C = {
  object: 0xc9855a,
  human: 0xa48bb8,
  start: 0x27866d,
  uniform: 0x548aad,
  regional: 0x9475b7,
  severe: 0xc24d43,
  clean: 0x228b7b,
  other: 0x85918c,
  selected: 0xeeb85b
};
const state = {
  project: null,
  catalog: null,
  sceneId: null,
  difficulty: 'd1',
  tab: 'actors',
  evaluationTab: 'uniform',
  selection: null,
  expandedActor: null,
  actorClipboard: null,
  mode: 'edit',
  time: 0,
  playing: false,
  playbackSpeed: 1,
  loop: true,
  framePreview: null,
  previewRendering: null,
  previewError: null,
  framePreviewScale: 'fit',
  previewRequest: 0,
  history: {undo: [], redo: [], snapshot: null, saved: null, grouping: false},
  dirty: false,
  revision: 0,
  document: null,
  documentGeneration: 0,
  fileBusy: false,
  fileSwitching: false,
  fileDialog: {mode: 'open', directory: '', parent: null, roots: [], request: 0},
  jobs: [],
  geometry: new Map(),
  motion: new Map(),
  motionErrors: new Map(),
  motionKeys: new Map(),
  geometryJobs: new Map(),
  gaussianViews: new Map(),
  lastResults: new Map(),
  placing: null,
  cubeFace: 0,
  viewMode: 'scene',
  meshShading: 'texture',
  appearance: {key: null, status: 'idle', data: null, error: null, bounds: null, loaded: 0, total: 0},
  selectedActorPresets: {object: 0, human: 0},
  actorAssetPicker: {kind: 'object', selection: {object: 0, human: 0}, context: null, replacement: null, busy: false, generation: 0, query: {object: '', human: ''}},
  actorModelRequests: new Map(),
  actorModelRequest: 0,
  actorShowUntextured: {object: true, human: false},
  actorAssetPreviewRequests: 0,
  actorAssetPreviewErrors: 0,
  actorAssetPreviewStatus: new Map()
};
let scene3D,
  camera,
  renderer,
  orbit,
  transform,
  geometryGroup,
  appearanceGroup,
  actorAppearanceGroup,
  embodimentGroup,
  editGroup,
  grid,
  floorY = 0,
  pickables = [],
  actorNodes = [],
  selectedNode = null,
  toastTimer,
  pointerGesture = null,
  lastFrame = performance.now(),
  suppressTransform = false,
  dragActorPosition = null,
  dragActorWaypoint = null,
  pointerShiftKey = false,
  dragWholePath = false,
  dragStartSnapshot = null,
  dragCancelled = false,
  appearanceGeneration = 0,
  appearanceController = null,
  appearancePromise = null,
  sparkRenderer = null,
  appearanceDecode = Promise.resolve();
let actorModels = null, actorInstancesKey = null, actorInstancesPromise = null, actorInstancesController = null;
let embodimentModel = null, embodimentNode = null;
let gaussianCutaway = null;
let moveNavigation = null;
const materialVariants = new WeakMap();
let actorPreviewRenderer = null, actorPreviewRendererPromise = null;
const pendingPreviews = new Map();
const previewPerformance = {submitted: 0, reused: 0, polls: 0, pollsByOperation: {preview: 0}};
const actorLibraryCache = new Map(), actorPreviewQueue = [];
let actorGalleryObserver = null, actorPreviewLoads = 0, actorMetadataActive = 0, actorMetadataPeak = 0, actorSearchTimer;
const canvasHost = $('viewport');
const navigationKeys = new Set();
const navigationCodes = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE']);
const navigationForward = new THREE.Vector3(), navigationRight = new THREE.Vector3(), navigationStep = new THREE.Vector3();
const travelArrowDirection = new THREE.Vector3(), worldUp = new THREE.Vector3(0, 1, 0);
let navigationFast = false;
function clearNavigation() {
  navigationKeys.clear();
  navigationFast = false;
  moveNavigation?.cancelLook();
}
function canNavigate() {
  return state.project && !state.fileSwitching && !transform?.dragging &&
    document.hasFocus() && !document.hidden && canvasHost.contains(document.activeElement) &&
    !document.querySelector('dialog[open]');
}
function navigateViewport(dt) {
  if (!canNavigate()) { clearNavigation(); return; }
  if (!navigationKeys.size) return;
  camera.getWorldDirection(navigationForward);
  navigationRight.set(1, 0, 0).applyQuaternion(camera.quaternion);
  navigationStep.fromArray(navigationDelta({keys: navigationKeys, forward: navigationForward.toArray(),
    right: navigationRight.toArray(), dt, fast: navigationFast}));
  if (navigationStep.lengthSq() === 0) return;
  camera.position.add(navigationStep);
  orbit.target.add(navigationStep);
  if (pointerGesture?.owner === 'click') pointerGesture.owner = 'camera';
}
const sceneDraft = () => state.project?.scenes.find(s => s.id === state.sceneId);
const profile = () => sceneDraft()?.difficulty_profiles[state.difficulty];
const getActor = (kind, index) => profile()?.[kind === 'human' ? 'humans' : 'distractors']?.[index];
function el(tag, props = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'class') n.className = v;else if (k === 'text') n.textContent = v;else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);else if (k === 'checked') n.checked = v;else if (k === 'value') n.value = v;else if (k === 'disabled') n.disabled = v;else n.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c != null) n.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return n;
}
function toast(message, error = false) {
  const n = $('toast');
  n.textContent = message;
  n.classList.toggle('error', error);
  n.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => n.hidden = true, error ? 10000 : 4500);
}
async function api(path, payload, options = {}) {
  const response = await fetch(path, payload === undefined ? options : {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify(payload),
    ...options
  });
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error(`Server returned ${response.status} without JSON`);
  }
  if (!response.ok) throw new Error(data.error || data.message || `HTTP ${response.status}`);
  return data;
}
function recordHistory() {
  const serialized = JSON.stringify(state.project), history = state.history;
  if (history.snapshot !== null && history.snapshot !== serialized) {
    history.undo.push(history.snapshot);
    if (history.undo.length > 60) history.undo.shift();
    history.redo = [];
  }
  history.snapshot = serialized;
  updateHistoryButtons();
}
function updateHistoryButtons() {
  $('undo-edit').disabled = !state.history.undo.length || state.fileSwitching;
  $('redo-edit').disabled = !state.history.redo.length || state.fileSwitching;
}
function resetHistory() {
  const serialized = JSON.stringify(state.project);
  state.history = {undo: [], redo: [], snapshot: serialized, saved: serialized, grouping: false};
  updateHistoryButtons();
}
function undoEdit(redo = false) {
  const history = state.history, from = redo ? history.redo : history.undo, to = redo ? history.undo : history.redo;
  if (!from.length || state.fileSwitching || transform?.dragging) return;
  pausePlayback();
  to.push(JSON.stringify(state.project));
  state.project = JSON.parse(from.pop());
  history.snapshot = JSON.stringify(state.project);
  state.dirty = history.snapshot !== history.saved;
  state.revision++;
  state.selection = null;
  state.placing = null;
  if (!sceneDraft()) state.sceneId = state.project.scenes[0]?.id;
  $('project-name').value = state.project.name;
  $('budget').value = state.project.budget_seconds;
  $('seed').value = state.project.seed;
  $('trajectory-seed').value = state.project.trajectory_seed;
  $('methods').value = state.project.methods.join('\n');
  renderScenes(); updateSummary(); renderInspector(); redrawScene(); setTime(state.time);
  renderDocumentState(); updateHistoryButtons();
}
function pausePlayback() {
  state.playing = false;
  $('play-time').textContent = '▶';
  $('play-time').setAttribute('aria-label', 'Play trajectory preview');
}
function changed(redraw = true) {
  pausePlayback();
  if (!state.history.grouping) recordHistory();
  state.dirty = true;
  state.revision++;
  renderDocumentState();
  updateSummary();
  if (redraw) redrawScene();
  else updateEvaluationUI();
  setTime(state.time);
  updateMotionStatus();

  document.querySelectorAll('[data-measurement-revision]').forEach(node => {
    if (Number(node.dataset.measurementRevision) !== state.revision) {
      node.classList.add('error');
      const label = node.querySelector('[data-stale-label]');
      if (label) {
        label.hidden = false;
      }
    }
  });
}
function saved() {
  state.history.saved = JSON.stringify(state.project);
  if (state.history.snapshot === null) state.history.snapshot = state.history.saved;
  state.dirty = false;
  renderDocumentState();
}
function initializeHumanHeadings() {
  const {project, aligned} = alignMissingHumanHeadings(state.project, actorPresetValues('human'));
  if (!aligned.length) return 0;
  state.project = project;
  changed();
  renderInspector();
  toast(`Aligned ${aligned.length} missing human facing offset(s). Save to keep this correction; Undo restores the original headings.`);
  return aligned.length;
}
function renderDocumentState() {
  const imported = state.document?.writable === false;
  const path = state.document?.path || state.document?.source_path || 'Local workspace';
  $('document-path').textContent = `${imported ? 'Imported · ' : ''}${path}`;
  $('document-path').title = state.document?.source_path && state.document.source_path !== path ? `Source: ${state.document.source_path}\nWorking file: ${path}` : path;
  $('save-state').textContent = state.dirty ? 'Unsaved edits' : imported ? 'Imported copy' : 'Saved locally';
  $('save-state').classList.toggle('unsaved', state.dirty);
  $('save-project').title = imported ? 'Save an editable copy to a new configuration' : 'Update the current configuration (Ctrl+S)';
  for (const id of ['open-project', 'reload-project', 'save-project', 'save-project-as', 'confirm-file']) $(id).disabled = state.fileBusy;
  // Opening replaces the whole document. Keep the form stable until it finishes;
  // ordinary saves still allow new edits while their snapshot is being written.
  document.querySelector('.studio').inert = state.fileSwitching;
  $('project-name').disabled = state.fileSwitching;
  updateHistoryButtons();
}
function replaceProject(response) {
  clearNavigation();
  actorInstancesController?.abort();
  actorInstancesKey = null;
  actorInstancesPromise = null;
  actorModels?.clear();
  const project = response.project;
  if (!project?.scenes?.length) throw new Error('The configuration contains no editable scenes.');
  state.project = project;
  state.document = response.document || state.document;
  state.documentGeneration++;
  state.actorClipboard = null;
  closeActorAssetPicker();
  state.actorAssetPreviewStatus.clear();
  state.revision++;
  state.sceneId = null;
  state.selection = null;
  state.expandedActor = null;
  state.placing = null;
  state.startHeight = undefined;
  state.time = 0;
  state.playing = false;
  state.geometry.clear();
  state.motion.clear();
  state.motionErrors.clear();
  state.motionKeys.clear();
  state.geometryJobs.clear();
  state.gaussianViews.clear();
  state.lastResults.clear();
  state.framePreview = null;
  state.previewRendering = null;
  state.previewError = null;
  $('paired-preview-dialog').close();
  state.previewRequest++;
  resetHistory();
  for (const job of state.jobs) job.apply = null;
  clearGroup(geometryGroup);
  resetAppearance();
  for (const id of ['rgb-preview', 'clean-preview', 'mask-preview']) {
    $(id).hidden = true;
    $(id).removeAttribute('src');
  }
  updatePairedPreviewCaption();
  $('mask-caption').textContent = 'Occlusion mask';
  $('scene-filter').value = '';
  bindProject();
  saved();
  const aligned = initializeHumanHeadings();
  renderJobs();
  return aligned;
}
function setActivity(title, detail = '', level = '') {
  $('activity-title').textContent = title;
  $('activity-detail').textContent = detail;
  $('activity-led').className = `dot ${level}`;
}
function button(text, fn, className = '') {
  return el('button', {
    text,
    class: className,
    onclick: fn
  });
}
function actionButton(text, action, fn, className = '') {
  const node = button(text, fn, className);
  node.dataset.action = action;
  return node;
}
function notice(text, kind = 'info') {
  return el('div', {
    class: `notice ${kind}`,
    text
  });
}
function paragraph(text, className = 'form-hint') {
  return el('p', {
    class: className,
    text
  });
}
function section(title, subtitle = '') {
  return el('section', {
    class: 'panel-section'
  }, el('div', {
    class: 'section-title'
  }, el('h3', {
    text: title
  }), el('span', {
    text: subtitle
  })));
}
function numField(title, value, write, opts = {}) {
  const input = el('input', {
    type: 'number',
    value: value ?? 0,
    step: opts.step ?? .05,
    ...(opts.min != null ? {
      min: opts.min
    } : {}),
    ...(opts.max != null ? {
      max: opts.max
    } : {}),
    'aria-label': title
  });
  input.addEventListener('change', () => {
    const n = Number(input.value);
    if (!Number.isFinite(n) || opts.min != null && n < opts.min || opts.max != null && n > opts.max) {
      input.value = String(value ?? 0);
      toast(`${title}: enter a valid value`, true);
      return;
    }
    write(n);
    changed();
  });
  return el('label', {
    text: title
  }, input);
}
function textField(title, value, write) {
  return el('label', {
    text: title
  }, el('input', {
    value: value ?? '',
    onchange: e => {
      write(e.target.value);
      changed(false);
    }
  }));
}
function selectField(title, value, options, write) {
  const select = el('select', {
    'aria-label': title
  }, options.map(o => {
    const [v, t] = Array.isArray(o) ? o : [o, o];
    return el('option', {
      value: v,
      text: t
    });
  }));
  select.value = String(value);
  select.addEventListener('change', () => {
    write(select.value);
    changed();
    renderInspector();
  });
  return el('label', {
    text: title
  }, select);
}
function xyzFields(point, write, title = 'Position (m)') {
  const wrap = el('div', {}, el('div', {
    class: 'small muted',
    text: title
  }));
  const row = el('div', {
    class: 'three-columns'
  });
  ['X', 'Y', 'Z'].forEach((label, i) => row.append(numField(label, point[i], n => {
    point[i] = n;
    write?.(point);
  }, {
    step: .05
  })));
  wrap.append(row);
  return wrap;
}
function checkedField(title, checked, write) {
  return el('label', {
    class: 'check-label'
  }, el('input', {
    type: 'checkbox',
    checked,
    onchange: e => {
      write(e.target.checked);
      changed();
    }
  }), title);
}
function currentCameraPose() {
  const s = sceneDraft(),
    sel = state.selection;
  if (sel?.type === 'regional') {
    const v = s.evaluation.regional.views[sel.index];
    return [...v.position, v.yaw ?? 0, v.pitch ?? 0];
  }
  if (sel?.type === 'uniform') {
    const p = s.evaluation.uniform.points[sel.index];
    const faces = [[0, 0], [Math.PI / 2, 0], [Math.PI, 0], [3 * Math.PI / 2, 0], [0, Math.PI / 2], [0, -Math.PI / 2]];
    return [...p, ...faces[state.cubeFace]];
  }
  return [...s.start_pose];
}
function pairedFrameIsCurrent(metadata) {
  if (!metadata) return false;
  let samePose = false;
  try { samePose = stableJSON(metadata.pose) === stableJSON(currentCameraPose()); } catch { /* A removed camera cannot match its old preview. */ }
  return !(metadata.documentGeneration !== state.documentGeneration || metadata.revision !== state.revision ||
    metadata.sceneId !== state.sceneId || metadata.difficulty !== state.difficulty ||
    Math.abs(metadata.time_s - state.time) > .001 || Boolean(metadata.uniform_cube) !== (state.selection?.type === 'uniform') || !samePose);
}
function pairedFrameCaption(metadata) {
  if (!metadata) return '';
  return `${metadata.sceneLabel || metadata.sceneId} · ${metadata.difficulty.toUpperCase()} · t=${metadata.time_s.toFixed(1)} s · rendered snapshot${pairedFrameIsCurrent(metadata) ? '' : ' · earlier scene, camera, time or project revision'}`;
}
function updatePairedPreviewCaption() {
  const rendering = !!state.previewRendering, hasFrame = !!state.framePreview;
  const detail = pairedFrameCaption(state.framePreview);
  const message = rendering ? 'Rendering paired simulator frame…' : state.previewError ? `Render failed: ${state.previewError}` : '';
  $('paired-preview-caption').textContent = [message, detail].filter(Boolean).join(' · ') ||
    'Render the selected evaluation camera, or the embodiment start, at the current scene time.';
  $('paired-preview-caption').classList.toggle('error', !!state.previewError);
  $('simulator-preview-empty').hidden = hasFrame;
  $('simulator-preview-empty').textContent = message || 'The simulator frame will appear here.';
  $('render-preview').disabled = rendering || !state.project || state.fileSwitching;
  $('render-preview').textContent = rendering ? 'Rendering…' : 'Render paired frame';
  $('open-simulator-preview').setAttribute('aria-busy', String(rendering));
}
function setPairedPreviewScale(mode) {
  state.framePreviewScale = mode === 'native' ? 'native' : 'fit';
  const native = state.framePreviewScale === 'native';
  $('preview-lightbox-images').classList.toggle('native-size', native);
  for (const [id, active] of [['preview-lightbox-fit', !native], ['preview-lightbox-native', native]]) {
    $(id).classList.toggle('active', active);
    $(id).setAttribute('aria-pressed', String(active));
  }
  const scroll = $('preview-lightbox-scroll');
  scroll.scrollTop = 0; scroll.scrollLeft = 0;
}
function openSimulatorPreview() {
  if (!state.project || state.fileSwitching) return false;
  pausePlayback();
  clearNavigation();
  setPairedPreviewScale('fit');
  if (!$('paired-preview-dialog').open) $('paired-preview-dialog').showModal();
  updatePairedPreviewCaption();
  $('close-paired-preview').focus();
  if (!pairedFrameIsCurrent(state.framePreview) && !state.previewRendering) renderSimulatorPreview();
  return true;
}
async function renderSimulatorPreview() {
  if (!state.project || state.fileSwitching || state.previewRendering) return null;
  pausePlayback();
  const rendering = {documentGeneration: state.documentGeneration};
  state.previewRendering = rendering;
  state.previewError = null;
  updatePairedPreviewCaption();
  try {
    const job = await runJob('preview');
    if (state.previewRendering === rendering) {
      if (['failed', 'error'].includes(job.status)) state.previewError = job.error || 'Simulator rendering failed.';
      else if (job.status === 'cancelled') state.previewError = 'Rendering cancelled. Retry to render the current view.';
      else if (!pairedFrameIsCurrent(state.framePreview)) state.previewError = 'The view changed during rendering. Render the current view again.';
    }
    return job;
  } catch (error) {
    if (state.previewRendering === rendering) state.previewError = error.message;
    return null;
  } finally {
    if (state.previewRendering === rendering) { state.previewRendering = null; updatePairedPreviewCaption(); }
  }
}
function renderScenes() {
  const term = $('scene-filter').value.toLowerCase();
  const list = $('scene-list');
  list.replaceChildren();
  for (const s of state.project.scenes) {
    if (!`${s.label} ${s.id}`.toLowerCase().includes(term)) continue;
    const check = el('input', {
      type: 'checkbox',
      checked: s.enabled,
      'aria-label': `Include ${s.label || s.id}`,
      onclick: e => e.stopPropagation(),
      onchange: e => {
        s.enabled = e.target.checked;
        changed(false);
      }
    });
    const row = el('div', {
      class: `scene-row ${s.id === state.sceneId ? 'active' : ''}`,
      role: 'option',
      'aria-selected': s.id === state.sceneId,
      'data-scene-id': s.id,
      tabindex: 0,
      onclick: () => selectScene(s.id),
      onkeydown: e => {
        if (e.key === 'Enter') selectScene(s.id);
      }
    }, check, el('span', {
      class: 'scene-icon',
      text: '▱'
    }), el('span', {
      class: 'scene-copy'
    }, el('strong', {
      text: s.label || s.id
    }), el('small', {
      text: s.config?.habitat?.scene_path?.endsWith('.ply') ? 'GAUSSIAN SCENE' : 'SCENE · FOUR CONDITIONS'
    })));
    list.append(row);
  }
  $('scene-count').textContent = String(state.project.scenes.length);
}
function updateSummary() {
  if (!state.project) return;
  const n = state.project.scenes.filter(s => s.enabled).length;
  $('matrix-summary').textContent = `${n} scenes × 4 conditions × ${state.project.methods.length} methods = ${n * 4 * state.project.methods.length} cells`;
  $('time-slider').max = String(state.project.budget_seconds);
  $('time-number').max = String(state.project.budget_seconds);
  if (state.time > state.project.budget_seconds) setTime(state.project.budget_seconds);
}
function bindProject() {
  const p = state.project;
  $('project-name').value = p.name;
  $('budget').value = p.budget_seconds;
  $('seed').value = p.seed;
  $('trajectory-seed').value = p.trajectory_seed;
  $('methods').value = p.methods.join('\n');
  renderScenes();
  updateSummary();
  selectScene(state.sceneId && p.scenes.some(s => s.id === state.sceneId) ? state.sceneId : p.scenes[0]?.id);
}
function selectScene(id) {
  if (!id) return;
  closeActorAssetPicker();
  state.sceneId = id;
  state.selection = null;
  state.expandedActor = null;
  pausePlayback();
  state.placing = null;
  setMode('edit');
  renderScenes();
  const s = sceneDraft();
  $('scene-title').textContent = s.label || s.id;
  $('scene-type').textContent = s.id;
  const geo = state.geometry.get(id);
  if (geo) applyGeometry(geo);else {
    clearGroup(geometryGroup);
    $('viewport-notice').hidden = true;
    floorY = s.start_pose[1] - 1.3;
    grid.position.y = floorY;
  }
  setTime(state.time);

  renderDifficulty();
  renderInspector();
  redrawScene();
  if (appearanceKey() !== state.appearance.key) {
    startView();
    loadAppearance();
  }
  updateViewMode();
}
function renderDifficulty() {
  document.querySelectorAll('[data-difficulty]').forEach(n => n.classList.toggle('active', n.dataset.difficulty === state.difficulty));
}
function selectDifficulty(value) {
  closeActorAssetPicker();
  pausePlayback();
  state.difficulty = value;
  state.selection = null;
  state.expandedActor = null;
  state.placing = null;
  setMode('edit');
  renderDifficulty();
  renderInspector();
  redrawScene();
  setTime(state.time);

}
function select(value) {
  pausePlayback();
  if (['uniform', 'regional'].includes(value?.type)) {
    $('show-evaluation').checked = true;
    $(`show-${value.type}`).checked = true;
    if (value.type === 'regional') $('show-' + regionalViewInfo(state.project, sceneDraft(), value.index, state.difficulty).kind).checked = true;
  }
  state.selection = value;
  if (value?.kind && ['actor', 'waypoint'].includes(value.type)) state.expandedActor = `${state.sceneId}:${state.difficulty}:${value.kind}:${value.index}`;
  renderInspector();
  redrawScene();

  updatePairedPreviewCaption();
}
function renderInspector() {
  const box = $('inspector-content');
  box.replaceChildren();
  if (!sceneDraft()) {
    box.append(notice('No scenes found. Start the editor with one or more scene configurations.'));
    return;
  }
  document.querySelectorAll('[data-tab]').forEach(n => n.classList.toggle('active', n.dataset.tab === state.tab));
  if (state.tab === 'actors') renderActors(box);else if (state.tab === 'start') renderStart(box);else renderEvaluation(box);
}
function resultCard(result, title) {
  const status = result.safe ?? result.passed ?? result.valid;
  const node = el('div', {
    class: `result-card ${status === false ? 'error' : status === true ? 'success' : ''}`
  }, el('strong', {
    text: title
  }));
  if (result.measurement) {
    const stale = stableJSON(result.measurement.source) !== stableJSON(regionalSource(state.project, sceneDraft()));
    node.dataset.regionalResult = 'true';
    node._regionalSource = result.measurement.source;
    const warning = notice('Stale measurement — scene, paths or views changed. Recompute before using these labels.', '');
    warning.dataset.staleLabel = 'true';
    warning.hidden = !stale;
    node.append(warning);
    if (stale) node.classList.add('error');
  } else if (result._measurement_revision != null) {
    node.dataset.measurementRevision = String(result._measurement_revision);
    const stale = result._measurement_revision !== state.revision;
    const warning = notice('Stale measurement — scene, paths or views changed. Recompute before using these labels.', '');
    warning.dataset.staleLabel = 'true';
    warning.hidden = !stale;
    node.append(warning);
    if (stale) node.classList.add('error');
  }
  if (result.rigid_path_scope) node.append(paragraph((result.valid ? 'Startup clearance passed. ' : 'Startup clearance is not certified. ') + 'Rigid / static route intersections are not certified. Animated human mesh collision is outside the floor-root check.'));
  if (result.counts && typeof result.counts === 'object') {
    const table = el('table', {
      class: 'measurement-table'
    }, el('thead', {}, el('tr', {}, el('th', {
      text: 'Profile'
    }), el('th', {
      text: 'Severe'
    }), el('th', {
      text: 'Clean'
    }), el('th', {
      text: 'Other'
    }))));
    const body = el('tbody');
    for (const [d, v] of Object.entries(result.counts)) {
      if (v && typeof v === 'object') body.append(el('tr', {}, el('td', {
        text: d.toUpperCase()
      }), el('td', {
        text: v.severe ?? 0
      }), el('td', {
        text: v.clean ?? 0
      }), el('td', {
        text: v.moderate ?? v.mixed ?? v.other ?? v.intermediate ?? 0
      })));
    }
    table.append(body);
    node.append(table);
  }
  if (result.selected != null) node.append(paragraph(`Selected ${result.selected}${result.requested != null ? ' / ' + result.requested : ''} centers`));
  if (result.shortfalls?.length) node.append(notice(result.shortfalls.join(' · '), ''));
  node.append(el('details', {}, el('summary', {
    text: 'Measurement details'
  }), el('pre', {
    text: JSON.stringify(result, null, 2)
  })));
  return node;
}
function renderActors(box) {
  const p = profile();
  const lead = section('Dynamic occluders', state.difficulty.toUpperCase());
  lead.append(paragraph('Condition names describe your intended difficulty. Recompute regional exposure to measure occlusion; actor counts do not certify severity.'));
  if (state.difficulty === 'd0') {
    lead.append(notice('Static condition: no humans or objects. The same embodiment start and evaluation cameras are used.'));
    box.append(lead);
    return;
  }
  const top = el('div', {
    class: 'two-columns'
  }, button('Copy previous condition', () => copyProfile()), button('Clear this condition', () => {
    if (!confirm('Remove all occluders from this condition?')) return;
    p.humans = [];
    p.distractors = [];
    state.selection = null;
    changed();
    renderInspector();
  }, 'danger'));
  lead.append(top);
  const list = el('div', {
    class: 'actor-list'
  });
  let count = 0;
  for (const kind of ['object', 'human']) {
    const actors = p[kind === 'human' ? 'humans' : 'distractors'] || [];
    actors.forEach((a, i) => {
      count++;
      const selected = state.selection?.kind === kind && state.selection?.index === i && ['actor', 'waypoint'].includes(state.selection.type);
      const actorKey = `${state.sceneId}:${state.difficulty}:${kind}:${i}`;
      const entry = el('details', {class: 'actor-entry'});
      entry.open = state.expandedActor === actorKey;
      const summary = el('summary', {
        class: `actor-row ${kind} ${selected ? 'active' : ''}`,
        'data-actor-kind': kind,
        'data-actor-index': i,
        onclick: event => {
          event.preventDefault();
          if (entry.open) { entry.open = false; state.expandedActor = null; }
          else select({type: 'actor', kind, index: i});
        }
      }, el('span', {
        class: 'actor-dot'
      }), el('span', {
        class: 'row-label',
        text: a.name
      }), el('small', {
        text: a.trajectory?.type === 'recorded_crowd' ? 'recorded' : `${a.trajectory?.waypoints?.length || 0} points`
      }));
      entry.append(summary);
      if (entry.open) renderActorDetails(entry, a, selected ? state.selection : {type: 'actor', kind, index: i});
      list.append(entry);
    });
  }
  if (!count) list.append(el('div', {
    class: 'empty-state',
    text: 'No occluders yet. Add an object or person, then draw its route.'
  }));
  lead.append(el('div', {class: 'button-row actor-add-actions'},
    el('button', {id: 'add-object', text: '+ Add object', onclick: () => openActorAssetPicker('object')}),
    el('button', {id: 'add-human', text: '+ Add person', onclick: () => openActorAssetPicker('human')})));
  const clipboard = state.actorClipboard;
  const canPaste = clipboard && clipboard.documentGeneration === state.documentGeneration &&
    clipboard.sceneId === state.sceneId && clipboard.sceneIdentity === actorClipboardSceneIdentity();
  const paste = actionButton(clipboard ? `Paste ${clipboard.kind === 'human' ? 'person' : 'object'}` : 'Paste actor', 'paste-actor', pasteCopiedActor);
  paste.disabled = !canPaste;
  lead.append(el('div', {class: 'button-row actor-paste-actions'}, paste));
  if (clipboard) lead.append(paragraph(canPaste ? `Copied: ${clipboard.actor.name} · ${clipboard.difficulty.toUpperCase()}` : 'Switch to the copied actor’s scene to paste it.', 'form-hint'));
  lead.append(list);
  box.append(lead);
  const last = state.lastResults.get(`${state.sceneId}:${state.difficulty}:validate`);
  if (last) box.append(resultCard(last, 'Last start and path validation'));
  box.append(button('Validate start & actor sweeps', () => runJob('validate')));
}
function actorPresetValues(kind) {
  const presets = state.catalog?.presets || {};
  return Array.isArray(presets) ? presets.filter(value => value.kind === kind) :
    presets[kind === 'human' ? 'humans' : 'objects'] || presets[kind === 'human' ? 'humans' : 'distractors'] || [];
}
function actorNativeKey(preset) {
  return stableJSON(Object.fromEntries(Object.entries(preset?.spec || preset || {}).filter(([key]) => !['name', 'trajectory', 'label', 'kind', 'id'].includes(key))));
}
function actorLibraryGroups(kind) {
  const raw = actorPresetValues(kind), library = state.catalog?.actor_library?.[kind === 'human' ? 'humans' : 'objects'];
  const cached = actorLibraryCache.get(kind);
  if (cached?.raw === raw && cached?.library === library) return cached.groups;
  let groups;
  if (Array.isArray(library) && library.length) {
    groups = library.map(group => {
      const variants = (group.variants || []).filter(variant => Number.isInteger(variant.preset_index) && raw[variant.preset_index]).map(variant => ({
        ...variant, preset_indices: [...new Set([variant.preset_index, ...(variant.preset_indices || [])])].filter(index => raw[index])
      }));
      return {...group, kind, variants, preset_indices: [...new Set([...(group.preset_indices || []), ...variants.flatMap(variant => variant.preset_indices)])],
        representative_index: raw[group.representative_index] ? group.representative_index : variants[0]?.preset_index};
    }).filter(group => group.variants.length);
  } else {
    const byAsset = new Map();
    raw.forEach((preset, index) => {
      const spec = preset.spec || preset, path = kind === 'human' ? spec.asset : spec.object_template;
      const key = String(path || `imported-${index}`), filename = key.split(/[\\/]/).pop();
      if (!byAsset.has(key)) byAsset.set(key, {id: `legacy-${kind}-${index}`, kind,
        label: spec.appearance || filename?.replace(/\.(object_config\.json|urdf|glb|gltf)$/i, '') || `Imported ${kind}`,
        model_basename: filename || '', source: {name: 'Imported preset'}, material: {textured: null, label: 'Material not indexed'},
        representative_index: index, variants: [], preset_indices: []});
      const group = byAsset.get(key), nativeKey = actorNativeKey(preset);
      let variant = group.variants.find(value => value._nativeKey === nativeKey);
      if (!variant) {
        variant = {id: `${group.id}-${group.variants.length}`, preset_index: index, preset_indices: [], _nativeKey: nativeKey,
          label: spec.scale == null ? 'Original settings' : `Scale ${spec.scale}`, summary: spec.scale == null ? 'Original imported native settings' : `Native scale override: ${spec.scale}`};
        group.variants.push(variant);
      }
      variant.preset_indices.push(index); group.preset_indices.push(index);
    });
    groups = [...byAsset.values()];
  }
  // Older libraries may provide only representative indices. Associate equivalent
  // native specs without changing the raw index used by an existing selector.
  const nativeGroups = new Map();
  for (const group of groups) for (const variant of group.variants) nativeGroups.set(actorNativeKey(raw[variant.preset_index]), {group, variant});
  raw.forEach((preset, index) => {
    if (groups.some(group => group.preset_indices.includes(index))) return;
    const match = nativeGroups.get(actorNativeKey(preset));
    if (match) { match.group.preset_indices.push(index); match.variant.preset_indices.push(index); }
  });
  actorLibraryCache.set(kind, {raw, library, groups});
  return groups;
}
function actorGroupForPreset(kind, index) {
  return actorLibraryGroups(kind).find(group => group.preset_indices.includes(index)) || null;
}
function actorVariantOptions(group, selectedIndex) {
  return group.variants.map(variant => {
    const index = variant.preset_indices.includes(selectedIndex) ? selectedIndex : variant.preset_index;
    return [String(index), variant.summary || variant.label || 'Original settings'];
  });
}
function actorMaterialBadge(group) {
  const untextured = group.material?.textured === false;
  return el('span', {class: `actor-material-badge ${untextured ? 'untextured' : group.material?.textured ? 'textured' : 'unknown'}`,
    text: group.material?.label || (untextured ? 'Untextured material' : group.material?.textured ? 'Textured' : 'Original materials')});
}
function actorSourceBadge(group) {
  const source = group.source || {};
  return source.url ? el('a', {class: 'actor-source-badge', text: source.name || 'Asset source', href: source.url, target: '_blank', rel: 'noopener noreferrer'}) :
    el('span', {class: 'actor-source-badge', text: source.name || 'Imported asset'});
}
function actorAssetContext() {
  return {documentGeneration: state.documentGeneration, sceneId: state.sceneId, difficulty: state.difficulty};
}
function actorAssetContextCurrent(context) {
  return context && context.documentGeneration === state.documentGeneration && context.sceneId === state.sceneId && context.difficulty === state.difficulty;
}
function actorReplacementCurrent() {
  const picker = state.actorAssetPicker, target = picker.replacement;
  return !target || actorAssetContextCurrent(picker.context) && ['object', 'human'].includes(target.kind) &&
    getActor(target.kind, target.index) === target.actor && stableJSON(target.actor) === target.fingerprint;
}
function closeActorAssetPicker() {
  releaseActorGallery();
  state.actorAssetPicker.generation++;
  state.actorAssetPicker.context = null;
  state.actorAssetPicker.replacement = null;
  state.actorAssetPicker.busy = false;
  $('actor-assets-dialog')?.close();
}
async function getActorPreviewRenderer() {
  if (!actorPreviewRendererPromise) actorPreviewRendererPromise = import('./actor_previews.js').then(module => {
    actorPreviewRenderer = new module.ActorPreviewRenderer({size: 256, maxEntries: 48});
    return actorPreviewRenderer;
  }).catch(error => { actorPreviewRendererPromise = null; throw error; });
  return actorPreviewRendererPromise;
}
function drainActorPreviewQueue() {
  for (let index = actorPreviewQueue.length - 1; index >= 0; index--) if (!actorPreviewQueue[index].current()) actorPreviewQueue.splice(index, 1);
  actorPreviewQueue.sort((a, b) => a.priority - b.priority);
  while (actorPreviewLoads < 4 && actorPreviewQueue.length) {
    const task = actorPreviewQueue.shift();
    if (!task.current()) continue;
    actorPreviewLoads++;
    task.run().finally(() => { actorPreviewLoads--; drainActorPreviewQueue(); }).catch(() => {});
  }
}
function releaseActorGallery() {
  clearTimeout(actorSearchTimer);
  actorGalleryObserver?.disconnect(); actorGalleryObserver = null;
  document.querySelectorAll('#actor-assets-grid .actor-asset-preview').forEach(node => node._releaseActorPreview?.());
  drainActorPreviewQueue();
}
function actorAssetPreview(kind, index, context, {gallery = false, group = actorGroupForPreset(kind, index)} = {}) {
  const preset = actorPresetValues(kind)[index], label = group?.label || preset?.appearance || preset?.label || `${kind} asset`;
  const galleryGeneration = state.actorAssetPicker.generation;
  const image = el('img', {alt: `${label}: original model materials${kind === 'human' ? ', rest pose' : ''}`, hidden: true});
  const status = el('span', {class: 'actor-asset-preview-status', text: gallery ? 'Preview loads when visible' : 'Loading original model…', role: 'status'});
  const basename = el('span', {class: 'actor-asset-model-name', text: group?.model_basename || 'Resolving render asset…'});
  const retry = el('button', {class: 'actor-asset-retry', text: 'Retry preview', hidden: true});
  const node = el('div', {class: `actor-asset-preview${gallery ? ' gallery-preview' : ''}`, 'data-preview-kind': kind, 'data-preview-index': index, 'data-preview-status': gallery ? 'deferred' : 'loading'}, image, status, basename, retry);
  node._actorPreviewVisible = !gallery;
  if (!gallery) {
    image.setAttribute('role', 'button'); image.tabIndex = 0;
    image.setAttribute('aria-label', `Browse ${kind} asset appearances`);
    image.addEventListener('click', () => { if (actorAssetContextCurrent(context)) openActorAssetPicker(kind); });
    image.addEventListener('keydown', event => {
      if (['Enter', ' '].includes(event.key)) { event.preventDefault(); if (actorAssetContextCurrent(context)) openActorAssetPicker(kind); }
    });
  }
  const load = () => {
    if (node._actorPreviewTask?.current()) return;
    const generation = (node._actorAssetGeneration || 0) + 1;
    node._actorAssetGeneration = generation;
    const current = () => node.isConnected && actorAssetContextCurrent(context) && node._actorAssetGeneration === generation &&
      (!gallery || node._actorPreviewVisible && state.actorAssetPicker.generation === galleryGeneration && $('actor-assets-dialog').open);
    if (!current() || !preset) return;
    image.hidden = true; retry.hidden = true;
    node.dataset.previewStatus = 'queued';
    status.textContent = 'Preview queued…';
    node.classList.remove('error');
    const task = {current, priority: gallery ? 1 : 0, controller: null, phase: 'queued', run: async () => {
      if (!current()) return;
      const controller = task.controller = new AbortController();
      node.dataset.previewStatus = 'loading'; status.textContent = 'Loading original model…';
      state.actorAssetPreviewRequests++;
      try {
        task.phase = 'metadata'; actorMetadataActive++; actorMetadataPeak = Math.max(actorMetadataPeak, actorMetadataActive);
        let metadata;
        try {
          metadata = await api('/api/actor-assets', {project: clone(state.project), scene_id: context.sceneId, kind, preset_index: index}, {signal: controller.signal});
        } finally { actorMetadataActive--; }
        if (!current()) return;
        if (!metadata.appearance_key || !metadata.model_url) throw new Error('The asset has no supported render model.');
        const name = metadata.model_basename || metadata.model_name || metadata.source?.render_asset || metadata.source?.asset || metadata.model_url;
        basename.textContent = String(name).split(/[\\/]/).pop();
        basename.title = typeof metadata.source === 'object' ? JSON.stringify(metadata.source) : String(metadata.source || name);
        node.dataset.appearanceKey = metadata.appearance_key;
        task.phase = 'render';
        const renderer = await getActorPreviewRenderer();
        if (!current()) return;
        const preview = await renderer.preview(metadata);
        if (!current()) return;
        image.src = preview.url; image.hidden = false;
        status.textContent = kind === 'human' ? 'Original materials · rest pose' : 'Original materials';
        const diagnostics = [metadata.diagnostics, preview.diagnostics].flatMap(value => Array.isArray(value) ? value : value ? [JSON.stringify(value)] : []);
        if (diagnostics.length) status.title = diagnostics.join(' · ');
        node.dataset.previewStatus = 'ready';
        state.actorAssetPreviewStatus.set(`${kind}:${index}`, {status: 'ready', group_id: group?.id, appearance_key: metadata.appearance_key, model_basename: basename.textContent, preview});
      } catch (error) {
        if (!current() || error.name === 'AbortError') return;
        state.actorAssetPreviewErrors++;
        node.classList.add('error'); node.dataset.previewStatus = 'error';
        status.textContent = `Preview unavailable: ${error.message}`;
        retry.hidden = false;
        state.actorAssetPreviewStatus.set(`${kind}:${index}`, {status: 'error', error: error.message});
      } finally {
        task.phase = 'done';
        if (node._actorPreviewTask === task) node._actorPreviewTask = null;
      }
    }};
    node._actorPreviewTask = task;
    actorPreviewQueue.push(task); drainActorPreviewQueue();
  };
  node._loadActorPreview = load;
  node._releaseActorPreview = () => {
    node._actorPreviewVisible = false;
    node._actorAssetGeneration = (node._actorAssetGeneration || 0) + 1;
    if (node._actorPreviewTask?.phase === 'metadata') node._actorPreviewTask.controller?.abort();
    node._actorPreviewTask = null;
    image.removeAttribute('src'); image.hidden = true;
    retry.hidden = true; node.classList.remove('error');
    node.dataset.previewStatus = 'deferred'; status.textContent = 'Preview loads when visible';
  };
  retry.addEventListener('click', event => { event.stopPropagation(); load(); });
  if (!gallery) queueMicrotask(load);
  return node;
}
function openActorAssetPicker(kind = 'object', replacementIndex = null) {
  if (!sceneDraft() || state.difficulty === 'd0') return;
  pausePlayback();
  const picker = state.actorAssetPicker;
  const actor = replacementIndex === null ? null : getActor(kind, replacementIndex);
  if (replacementIndex !== null && (!['object', 'human'].includes(kind) || !Number.isInteger(replacementIndex) || !actor)) {
    toast('Select an existing actor to choose its model.', true); return;
  }
  picker.kind = kind; picker.context = actorAssetContext(); picker.generation++;
  picker.busy = false;
  picker.replacement = actor ? {kind, index: replacementIndex, actor, fingerprint: stableJSON(actor),
    selection: state.selection?.kind === kind && state.selection.index === replacementIndex ? clone(state.selection) : {type: 'actor', kind, index: replacementIndex}} : null;
  picker.selection = {...state.selectedActorPresets};
  if (actor) {
    const current = actorPresetValues(kind).findIndex(value => {
      const spec = value.spec || value;
      return kind === 'object' ? spec.object_template === actor.object_template && (spec.scale ?? null) === (actor.scale ?? null) : spec.asset === actor.asset && (spec.uniform_scale ?? 1) === (actor.uniform_scale ?? 1);
    });
    if (current >= 0) picker.selection[kind] = current;
  }
  renderActorAssetGallery();
  if (!$('actor-assets-dialog').open) $('actor-assets-dialog').showModal();
}
function renderActorAssetGallery() {
  const picker = state.actorAssetPicker;
  if (!actorAssetContextCurrent(picker.context)) { closeActorAssetPicker(); return; }
  releaseActorGallery(); picker.generation++;
  const kind = picker.kind, groups = actorLibraryGroups(kind), query = picker.query[kind].trim().toLowerCase();
  const replacement = picker.replacement;
  const visible = groups.filter(group => (state.actorShowUntextured[kind] || group.material?.textured !== false) &&
    (!query || `${group.label} ${group.model_basename} ${group.source?.name || ''}`.toLowerCase().includes(query)));
  $('actor-assets-title').textContent = replacement ? `Choose model for ${replacement.actor.name}` : kind === 'human' ? 'Add person' : 'Add object';
  $('actor-assets-description').textContent = `${sceneDraft().label || state.sceneId} · ${state.difficulty.toUpperCase()} · ${visible.length} / ${groups.length} models. ${replacement ? 'The horizontal path and timing stay unchanged. Objects are lifted only when needed to clear the floor.' : 'Choose a model, then add it to this condition.'} ${kind === 'human' ? 'Human thumbnails show the rest pose.' : ''}`;
  $('actor-assets-search').value = picker.query[kind];
  $('actor-assets-show-untextured').checked = state.actorShowUntextured[kind];
  for (const tab of document.querySelectorAll('[data-asset-gallery-kind]')) {
    const active = tab.dataset.assetGalleryKind === kind;
    tab.classList.toggle('active', active); tab.setAttribute('aria-selected', String(active));
    tab.disabled = Boolean(replacement && tab.dataset.assetGalleryKind !== replacement.kind);
  }
  const grid = $('actor-assets-grid'); grid.replaceChildren();
  if ('IntersectionObserver' in window) actorGalleryObserver = new IntersectionObserver(entries => {
    for (const entry of entries) {
      const node = entry.target;
      if (entry.isIntersecting) {
        node._actorPreviewVisible = true;
        if (!['ready', 'loading', 'queued', 'error'].includes(node.dataset.previewStatus)) node._loadActorPreview?.();
      } else node._releaseActorPreview?.();
    }
    drainActorPreviewQueue();
  }, {root: grid, rootMargin: '250px 0px', threshold: 0});
  visible.forEach(group => {
    const index = group.representative_index;
    const preview = actorAssetPreview(kind, index, picker.context, {gallery: true, group});
    const card = el('article', {class: 'actor-asset-card', role: 'option', tabindex: 0, 'data-asset-kind': kind,
      'data-preset-index': index, 'data-group-id': group.id,
      'aria-label': group.label, 'aria-selected': group.preset_indices.includes(picker.selection[kind])},
      preview, el('strong', {text: group.label}),
      el('div', {class: 'actor-asset-badges'}, actorMaterialBadge(group), actorSourceBadge(group)),
      el('small', {class: 'actor-variant-count', text: group.variants.length > 1 ? `${group.variants.length} native variants` : 'One native configuration'}));
    const choose = () => {
      if (!actorAssetContextCurrent(picker.context) || picker.kind !== kind) return;
      if (!group.preset_indices.includes(picker.selection[kind])) picker.selection[kind] = index;
      updateActorAssetSelection();
    };
    card.addEventListener('click', event => { if (!event.target.closest('button, a, input, select')) choose(); });
    card.addEventListener('keydown', event => {
      if (['Enter', ' '].includes(event.key) && !event.target.closest('button, a, input, select')) { event.preventDefault(); choose(); }
    });
    grid.append(card);
    actorGalleryObserver?.observe(preview);
  });
  if (!visible.length) grid.append(notice('No models match. Change the search or enable Show untextured.'));
  if (!actorGalleryObserver) {
    // Older browsers receive a bounded first page rather than eager rendering
    // of the entire library. A scroll loads the currently visible cards.
    const loadVisible = () => {
      const bounds = grid.getBoundingClientRect();
      for (const node of grid.querySelectorAll('.actor-asset-preview')) {
        const rect = node.getBoundingClientRect(), near = rect.bottom >= bounds.top - 250 && rect.top <= bounds.bottom + 250;
        if (near) { node._actorPreviewVisible = true; if (node.dataset.previewStatus === 'deferred') node._loadActorPreview?.(); }
        else node._releaseActorPreview?.();
      }
    };
    grid.onscroll = loadVisible; requestAnimationFrame(loadVisible);
  } else grid.onscroll = null;
  updateActorAssetSelection();
}
function updateActorAssetSelection() {
  const picker = state.actorAssetPicker, index = picker.selection[picker.kind], group = actorGroupForPreset(picker.kind, index);
  document.querySelectorAll('.actor-asset-card').forEach(card => {
    const selected = card.dataset.assetKind === picker.kind && card.dataset.groupId === group?.id;
    card.classList.toggle('selected', selected); card.setAttribute('aria-selected', String(selected));
  });
  const variant = group?.variants.find(value => value.preset_indices.includes(index));
  const outsideFilter = group && !document.querySelector('.actor-asset-card.selected');
  $('actor-assets-selection').textContent = !actorReplacementCurrent() ? 'The selected actor changed. Close and reopen the model picker.' : picker.busy ? picker.replacement?.kind === 'object' ? 'Checking floor clearance…' : 'Applying model…' : group ? `Selected: ${group.label} · ${group.model_basename}${variant?.summary ? ' · ' + variant.summary : ''}${outsideFilter ? ' · outside the current filter; selection retained' : ''}.` : 'Choose a model.';
  const variantSelect = $('actor-assets-variant');
  variantSelect.replaceChildren(...(group ? actorVariantOptions(group, index).map(([value, text]) => el('option', {value, text})) : []));
  variantSelect.value = String(index);
  $('actor-assets-variant-control').hidden = !group || group.variants.length <= 1;
  $('use-actor-asset').textContent = picker.busy ? picker.replacement ? 'Updating…' : 'Adding…' : picker.replacement ? 'Use model' : picker.kind === 'human' ? 'Add person' : 'Add object';
  $('use-actor-asset').disabled = picker.busy || !group || !actorAssetContextCurrent(picker.context) || !actorReplacementCurrent();
}
async function useSelectedActorAsset() {
  const picker = state.actorAssetPicker;
  if (picker.busy) return;
  if (!actorAssetContextCurrent(picker.context) || state.difficulty === 'd0') { closeActorAssetPicker(); return; }
  const kind = picker.kind, index = picker.selection[kind];
  if (!actorPresetValues(kind)[index]) return;
  const context = picker.context, generation = picker.generation;
  const current = () => picker.context === context && picker.generation === generation && picker.selection[kind] === index && actorAssetContextCurrent(context);
  picker.busy = true;
  updateActorAssetSelection();
  try {
  if (picker.replacement) {
    const target = picker.replacement;
    if (kind !== target.kind || !actorReplacementCurrent()) {
      toast('The selected actor changed. Reopen its model picker.', true);
      closeActorAssetPicker(); return;
    }
    const applied = await changeActorModel(kind, target.index, index, () => current() && actorReplacementCurrent());
    if (applied && current()) { state.selectedActorPresets[kind] = index; closeActorAssetPicker(); }
    return;
  }
  const added = await addActor(kind, actorPresetValues(kind)[index], index, current);
  if (added && current()) { state.selectedActorPresets[kind] = index; closeActorAssetPicker(); }
  } catch (error) { if (current()) toast(error.message, true); }
  finally { if (picker.context === context) { picker.busy = false; updateActorAssetSelection(); } }
}
function copyProfile() {
  const index = Number(state.difficulty[1]);
  const from = `d${Math.max(1, index - 1)}`;
  if (from === state.difficulty) {
    toast('Choose condition 02 or 03 to copy its previous dynamic condition.');
    return;
  }
  const p = profile();
  if ((p.humans.length || p.distractors.length) && !confirm(`Replace ${state.difficulty} occluders with a copy of ${from}?`)) return;
  sceneDraft().difficulty_profiles[state.difficulty] = clone(sceneDraft().difficulty_profiles[from]);
  state.selection = null;
  changed();
  renderInspector();
}
function actorClipboardSceneIdentity() {
  const habitat = sceneDraft()?.config?.habitat || {};
  return stableJSON({scene_path: habitat.scene_path, scene_dataset_config_file: habitat.scene_dataset_config_file});
}
function copySelectedActor(kind = state.selection?.kind, index = state.selection?.index) {
  const actor = getActor(kind, index);
  if (!actor || !['object', 'human'].includes(kind) || state.fileSwitching || transform?.dragging) return false;
  try {
    state.actorClipboard = copyActor({actor, kind, sceneId: state.sceneId, sceneIdentity: actorClipboardSceneIdentity(),
      documentGeneration: state.documentGeneration, difficulty: state.difficulty, actorIndex: index,
      trajectorySeed: state.project.trajectory_seed ?? state.project.seed ?? 0});
    pausePlayback();
    renderInspector();
    toast(`Copied ${actor.name} and its path. Switch difficulty, then paste.`);
    return true;
  } catch (error) { toast(error.message, true); return false; }
}
function pasteCopiedActor() {
  const clipboard = state.actorClipboard;
  if (!clipboard || state.fileSwitching || transform?.dragging) return false;
  try {
    const kind = clipboard.kind, list = profile()?.[kind === 'human' ? 'humans' : 'distractors'];
    const actor = pasteActor(clipboard, {sceneId: state.sceneId, sceneIdentity: actorClipboardSceneIdentity(),
      documentGeneration: state.documentGeneration, difficulty: state.difficulty,
      actors: [...(profile()?.humans || []), ...(profile()?.distractors || [])]});
    list.push(actor);
    state.selection = {type: 'actor', kind, index: list.length - 1};
    state.expandedActor = `${state.sceneId}:${state.difficulty}:${kind}:${list.length - 1}`;
    state.previewRequest++;
    changed(); renderInspector();
    toast(`Pasted ${actor.name} and its path into ${state.difficulty.toUpperCase()}.`);
    return true;
  } catch (error) { toast(error.message, true); return false; }
}
async function changeActorModel(kind, actorIndex, presetIndex, isCurrent = () => true) {
  const actor = getActor(kind, actorIndex), preset = actorPresetValues(kind)[presetIndex];
  if (!actor || !preset || !['object', 'human'].includes(kind)) return false;
  const context = actorAssetContext(), revision = state.revision, fingerprint = stableJSON(actor);
  const key = `${context.documentGeneration}:${context.sceneId}:${context.difficulty}:${kind}:${actorIndex}`;
  const ticket = ++state.actorModelRequest;
  state.actorModelRequests.set(key, ticket);
  const current = () => isCurrent() && actorAssetContextCurrent(context) && state.revision === revision &&
    getActor(kind, actorIndex) === actor && stableJSON(actor) === fingerprint && state.actorModelRequests.get(key) === ticket;
  try {
    let replacement = kind === 'human' ? replaceHumanAsset(actor, preset) : replaceObjectAsset(actor, preset);
    if (kind === 'human') replacement = alignMissingHumanHeading(replacement, actorPresetValues('human')).actor;
    if (stableJSON(replacement) === fingerprint) return true;
    if (kind === 'object') {
      const placement = await api('/api/actor-placement', {project: clone(state.project), scene_id: context.sceneId,
        difficulty: context.difficulty, kind, actor_index: actorIndex, preset_index: presetIndex});
      if (!current()) return false;
      if (placement.success !== true || !Number.isFinite(placement.lift_m) || placement.lift_m < 0) throw new Error('Floor placement did not return a valid upward correction.');
      replacement = liftActorPath(replacement, placement.lift_m);
      replacement.editor_provenance.asset_replacement.floor_check = placement;
      replacement.editor_provenance.asset_replacement.grounding_status = 'checked_against_declared_floor_proxy';
    }
    if (!current()) return false;
    profile()[kind === 'human' ? 'humans' : 'distractors'][actorIndex] = replacement;
    state.previewRequest++;
    changed();
    renderInspector();
    const lift = replacement.editor_provenance?.asset_replacement?.floor_check?.lift_m || 0;
    toast(lift > 0 ? `Model changed · raised ${(lift * 100).toFixed(1)} cm to clear the floor.` : 'Model changed. Path and timing retained.');
    return true;
  } catch (error) {
    if (current()) { toast(error.message, true); renderInspector(); }
    return false;
  } finally { if (state.actorModelRequests.get(key) === ticket) state.actorModelRequests.delete(key); }
}
function actorModelControl(kind, actor, index) {
  const groups = actorLibraryGroups(kind), raw = actorPresetValues(kind);
  const selectedIndex = raw.findIndex(value => {
    const spec = value.spec || value;
    return kind === 'object' ? spec.object_template === actor.object_template && (spec.scale ?? null) === (actor.scale ?? null) :
      spec.asset === actor.asset && (spec.uniform_scale ?? 1) === (actor.uniform_scale ?? 1);
  });
  const selectedGroup = actorGroupForPreset(kind, selectedIndex);
  const chooser = el('select', {'aria-label': `${kind} model`, 'data-actor-model': kind,
    onchange: event => {
      const group = groups.find(value => value.id === event.target.value);
      if (group) void changeActorModel(kind, index, group.representative_index);
    }}, groups.map(group => el('option', {value: group.id, text: group.label})));
  if (!selectedGroup) chooser.prepend(el('option', {value: '', text: 'Current imported model'}));
  chooser.value = selectedGroup?.id || '';
  const control = el('div', {class: 'actor-model-control'}, el('label', {}, 'Model', chooser),
    actionButton('Browse models…', 'choose-actor-model', () => openActorAssetPicker(kind, index)));
  if (selectedGroup?.variants.length > 1) {
    const variants = el('select', {'aria-label': `${kind} model size`,
      onchange: event => void changeActorModel(kind, index, Number(event.target.value))},
      actorVariantOptions(selectedGroup, selectedIndex).map(([value, text]) => el('option', {value, text})));
    variants.value = String(selectedIndex);
    control.append(el('label', {}, 'Size / settings', variants));
  }
  return control;
}
async function addActor(kind, preset, presetIndex = null, isCurrent = () => true) {
  if (!preset) {
    toast('Choose an available real asset preset first.', true);
    return false;
  }
  const p = profile();
  if (state.difficulty === 'd0') return false;
  const a = clone(preset.spec || preset);
  delete a.label;
  delete a.kind;
  delete a.id;
  delete a.editor_provenance;
  const list = p[kind === 'human' ? 'humans' : 'distractors'];
  let number = list.length + 1;
  while (list.some(item => item.name === `${kind}_${number}`)) number++;
  a.name = `${kind}_${number}`;
  const origin = sceneDraft().start_pose.slice(0, 3);
  origin[0] += 2;
  origin[1] = kind === 'human' ? floorY : floorY + .8;
  if (kind === 'object' && Number.isFinite(a.object_diag_m) && a.object_diag_m > 0) {
    // Initial authoring position stays above the editor's ground plane even
    // for a large newly selected model. Existing trajectories are never lowered.
    origin[1] = floorY + Math.max(.8, a.object_diag_m * (a.scale ?? 1) / 2);
  }
  const end = [origin[0] + 1.5, origin[1], origin[2] + 1];
  a.trajectory = {
    type: 'waypoint_patrol',
    waypoints: [origin, end],
    speed: .35,
    mode: 'pingpong',
    phase: 0,
    face_motion: true
  };
  // Habitat's native walking clip faces +Z at root yaw=0, while the
  // authored human path heading uses +X. Keep that conversion explicit.
  if (kind === 'human') a.trajectory.heading_offset_rad = Math.PI / 2;
  list.push(a);
  state.selection = {
    type: 'actor',
    kind,
    index: list.length - 1
  };
  state.expandedActor = `${state.sceneId}:${state.difficulty}:${kind}:${list.length - 1}`;
  changed();
  renderInspector();
  toast(`${kind === 'human' ? 'Human' : 'Object'} added. Select a waypoint to move it, or add points on the scene.`);
  return true;
}
function renderActorDetails(box, a, sel) {
  const details = section(a.name, sel.kind === 'human' ? 'HUMAN' : 'OBJECT');
  details.append(textField('Name', a.name, v => a.name = v));
  details.append(actionButton('Copy actor & path', 'copy-actor', () => copySelectedActor(sel.kind, sel.index)));
  details.append(actorModelControl(sel.kind, a, sel.index));
  if (sel.kind === 'human') {
    details.append(paragraph(`Asset: ${a.appearance || a.asset?.split('/').pop() || 'imported humanoid'}`));
    details.append(el('div', {
      class: 'two-columns'
    }, numField('Root height (m)', a.root_height ?? .9, v => a.root_height = v, {
      min: .01
    }), numField('Body radius (m)', a.body_radius ?? .3, v => a.body_radius = v, {
      min: .01
    })));
    details.append(el('div', {
      class: 'two-columns'
    }, numField('Body height (m)', a.body_height ?? 1.8, v => a.body_height = v, {
      min: .01
    }), numField('Gait phase', a.gait_phase ?? 0, v => a.gait_phase = v)));
  } else {
    details.append(paragraph(`Template: ${a.object_template?.split('/').pop() || 'not selected'}`));
    const lift = a.editor_provenance?.asset_replacement?.floor_check?.lift_m;
    if (lift > 0) details.append(paragraph(`Raised ${(lift * 100).toFixed(1)} cm to clear the floor.`));
    details.append(numField('Object scale', a.scale ?? 1, v => a.scale = v, {
      min: .001
    }));
  }
  const t = a.trajectory || {};
  const movable = ['waypoint_patrol', 'circle'].includes(t.type);
  const [nowPosition, , unavailable] = actorPose(a, sel.kind, sel.index, state.time);
  details.append(paragraph(unavailable ? 'Motion unavailable. Refresh motion to resolve this trajectory.' : `At t=${state.time.toFixed(2)} s: ${nowPosition.map(v => Number(v).toFixed(2)).join(' · ')} m`, 'form-hint actor-position-readout'));
  if (t.type === 'waypoint_patrol') details.append(actionButton('Move current path point', 'move-actor', () => {
    select({type: 'actor', kind: sel.kind, index: sel.index});
    setMode('edit');
  }));
  if (t.type === 'circle') {
    details.append(xyzFields(t.center, () => {}, 'Circle center (m)'));
    details.append(el('div', {class: 'two-columns'}, numField('Radius (m)', t.radius, v => t.radius = v, {min: .001}), numField('Angular speed (rad/s)', t.angular_speed ?? .5, v => t.angular_speed = v)));
    details.append(numField('Phase (rad)', t.phase ?? 0, v => t.phase = v));
    details.append(checkedField('Face direction of motion', t.face_motion !== false, v => t.face_motion = v));
    details.append(paragraph('Edit the circle center above, or convert it to a waypoint path to move individual points.'));
    if (sel.kind === 'object') details.append(button('Convert circle to editable path', () => runJob('editable_path', {
      actor_kind: sel.kind, actor_index: sel.index
    })));
  }
  if (t.type === 'recorded_crowd') {
    details.append(notice('This human uses its original recorded crowd path. Converting samples the original route into editable waypoints and preserves recording provenance.'));
    details.append(button('Convert recorded route to editable path', () => runJob('editable_path', {
      actor_kind: sel.kind,
      actor_index: sel.index
    })));
  } else if (!['waypoint_patrol', 'circle'].includes(t.type)) {
    details.append(notice(`Imported trajectory: ${t.type}. Convert it explicitly before editing route points.`));
    details.append(button('Convert trajectory to waypoints', () => runJob('editable_path', {
      actor_kind: sel.kind,
      actor_index: sel.index
    })));
  } else if (t.type === 'waypoint_patrol') {
    details.append(el('div', {
      class: 'two-columns'
    }, numField('Path speed (m/s)', t.speed ?? .5, v => t.speed = v, {
      min: .001
    }), numField('Phase offset (s)', t.phase ?? 0, v => t.phase = v)));
    details.append(selectField('Path traversal', t.mode || 'loop', [['loop', 'Closed loop'], ['pingpong', 'Back and forth']], v => t.mode = v));
    details.append(checkedField('Face direction of motion', t.face_motion !== false, v => {
      t.face_motion = v;
      if (sel.kind === 'human') {
        const aligned = alignMissingHumanHeading(a, actorPresetValues('human'));
        if (aligned.aligned) { profile().humans[sel.index] = aligned.actor; renderInspector(); }
      }
    }));
    if (sel.kind === 'human') {
      details.append(numField('Gait facing offset (deg)', (t.heading_offset_rad ?? 0) * DEG,
        v => t.heading_offset_rad = v / DEG, {step: 1}));
      details.append(paragraph('Travel arrows follow the path. Native walking models use a 90° facing offset; explicit offsets are preserved.'));
    }
    details.append(el('div', {
      class: 'section-title'
    }, el('strong', {
      text: 'Waypoints'
    }), el('span', {
      text: 'X · Y · Z (m)'
    })));
    const list = el('div', {
      class: 'compact-list'
    });
    t.waypoints.forEach((point, i) => {
      const row = el('div', {
        class: `waypoint-row ${sel.type === 'waypoint' && sel.pointIndex === i ? 'active' : ''}`
      });
      row.append(el('span', {
        class: 'index',
        text: String(i + 1),
        title: 'Select this waypoint',
        onclick: () => select({
          type: 'waypoint',
          kind: sel.kind,
          index: sel.index,
          pointIndex: i
        })
      }));
      point.forEach((v, axis) => row.append(el('input', {
        type: 'number',
        value: v,
        step: .05,
        'aria-label': `Waypoint ${i + 1} ${'XYZ'[axis]}`,
        onchange: e => {
          const n = Number(e.target.value);
          if (!Number.isFinite(n)) return;
          point[axis] = n;
          changed();
        }
      })));
      for (const [label, offset, title] of [['↑', -1, 'Move waypoint earlier'], ['↓', 1, 'Move waypoint later']]) {
        const reorder = button(label, () => {
          const next = i + offset;
          [t.waypoints[i], t.waypoints[next]] = [t.waypoints[next], t.waypoints[i]];
          state.selection = {type: 'waypoint', kind: sel.kind, index: sel.index, pointIndex: next};
          changed(); renderInspector();
        });
        reorder.title = title;
        reorder.disabled = i + offset < 0 || i + offset >= t.waypoints.length;
        row.append(reorder);
      }
      row.append(button('×', () => {
        if (t.waypoints.length <= 2) {
          toast('A route needs at least two points.', true);
          return;
        }
        t.waypoints.splice(i, 1);
        state.selection = {
          type: 'actor',
          kind: sel.kind,
          index: sel.index
        };
        changed();
        renderInspector();
      }, 'danger'));
      list.append(row);
    });
    details.append(list);
    details.append(el('div', {
      class: 'button-row'
    }, actionButton('+ Place waypoint', 'add-waypoint', () => {
      state.placing = {
        type: 'waypoint',
        kind: sel.kind,
        index: sel.index
      };
      setMode('place');
    }), button('Reverse route', () => {
      t.waypoints.reverse();
      changed();
      renderInspector();
    })));
    details.append(paragraph('Drag a body or waypoint to move one point. Hold Shift before dragging to move the whole path. Between waypoints, a normal body drag inserts one point. Speed and phase stay fixed. Use Y or the move gizmo to edit height.'));
  }
  details.append(actionButton('Duplicate occluder', 'duplicate-actor', () => {
    const list = profile()[sel.kind === 'human' ? 'humans' : 'distractors'], copy = clone(a);
    let suffix = 2;
    while (list.some(item => item.name === `${a.name}_${suffix}`)) suffix++;
    copy.name = `${a.name}_${suffix}`;
    if (movable) translateActor(copy, [.4, 0, .4]);
    list.push(copy);
    state.selection = {type: 'actor', kind: sel.kind, index: list.length - 1};
    state.expandedActor = `${state.sceneId}:${state.difficulty}:${sel.kind}:${list.length - 1}`;
    changed(); renderInspector();
  }));
  details.append(button('Remove occluder', () => {
    if (!confirm(`Remove ${a.name}?`)) return;
    profile()[sel.kind === 'human' ? 'humans' : 'distractors'].splice(sel.index, 1);
    state.selection = null;
    state.expandedActor = null;
    changed();
    renderInspector();
  }, 'danger'));
  box.append(details);
}
function renderStart(box) {
  const s = sceneDraft(),
    c = s.constraints;
  const pos = section('Embodiment start', 'SHARED ACROSS CONDITIONS');
  pos.append(paragraph('Drone size follows Body radius below. Drone bounds shows the collision sphere, including Contact margin. The shared start is the camera/body center; pitch adjusts the camera frustum.'));
  pos.append(xyzFields(s.start_pose, () => {}, 'Camera center / sphere center (m)'));
  pos.append(el('div', {
    class: 'two-columns'
  }, numField('Heading (°)', s.start_pose[3] * DEG, v => s.start_pose[3] = v / DEG, {
    step: 5
  }), numField('Pitch (°)', s.start_pose[4] * DEG, v => s.start_pose[4] = v / DEG, {
    step: 5,
    min: -90,
    max: 90
  })));
  pos.append(el('div', {
    class: 'button-row'
  }, button('Select start gizmo', () => {
    select({
      type: 'start'
    });
    setMode('edit');
  }), button('Place start on scene', () => {
    state.selection = {
      type: 'start'
    };
    state.placing = {
      type: 'start'
    };
    setMode('place');
  })));
  pos.append(numField('Placement height above floor (m)', state.startHeight ?? 1.3, v => state.startHeight = v, {
    min: 0
  }));
  box.append(pos);
  const limits = section('Physical constraints');
  limits.append(el('label', {class: 'check-label'}, el('input', {
    type: 'checkbox', checked: $('show-drone-bounds').checked, 'data-drone-bounds-toggle': '',
    onchange: event => setDroneBoundsVisible(event.target.checked)
  }), 'Show drone collision bounds'));
  limits.append(el('p', {class: 'form-hint', 'data-drone-size-readout': '', text: embodimentDimensionText(c)}));
  limits.append(el('div', {
    class: 'two-columns'
  }, numField('Body radius (m)', c.body_radius_m, v => c.body_radius_m = v, {
    min: .001
  }), numField('Contact margin (m)', c.contact_margin_m, v => c.contact_margin_m = v, {
    min: 0
  })));
  limits.append(numField('Maximum speed (m/s)', c.max_speed_m_s, v => c.max_speed_m_s = v, {
    min: .001
  }));
  limits.append(el('div', {
    class: 'two-columns'
  }, numField('Maximum yaw rate (°/s)', c.max_yaw_rate_deg_s, v => c.max_yaw_rate_deg_s = v, {
    min: .001,
    step: 5
  }), numField('Maximum pitch rate (°/s)', c.max_pitch_rate_deg_s, v => c.max_pitch_rate_deg_s = v, {
    min: .001,
    step: 5
  })));
  // Camera pitch range (positive looks up). Declared to methods; not enforced.
  // Default: conservative SIYI A8 mini nose-mode gimbal range.
  const pitchDeclared = c.min_pitch_deg != null;
  limits.append(el('label', {class: 'check-label'}, el('input', {
    type: 'checkbox', checked: pitchDeclared,
    onchange: event => {
      if (event.target.checked) Object.assign(c, {min_pitch_deg: -90, max_pitch_deg: 25});
      else { delete c.min_pitch_deg; delete c.max_pitch_deg; }
      changed(false);
      renderInspector();
    }
  }), 'Declare camera pitch range'));
  if (pitchDeclared) limits.append(el('div', {
    class: 'two-columns'
  }, numField('Minimum pitch (°, down < 0)', c.min_pitch_deg, v => c.min_pitch_deg = v, {
    min: -90, max: 90, step: 5
  }), numField('Maximum pitch (°)', c.max_pitch_deg, v => c.max_pitch_deg = v, {
    min: -90, max: 90, step: 5
  })));
  limits.append(numField('Startup protection interval (s)', c.startup_clearance_window_s, v => c.startup_clearance_window_s = v, {
    min: 0,
    step: 1
  }));
  // Declared embodiment dynamics (motion.dynamics, jerk_limited_bspline_v2; all nine or none). The platform executes
  // every command within them (blended corners, jerk-limited starts and stops, control delay) and sends them to
  // methods as optional embodiment fields.
  const dynamicsKeys = ['max_acceleration_m_s2', 'max_jerk_m_s3', 'control_delay_s', 'max_yaw_acceleration_deg_s2',
    'max_pitch_acceleration_deg_s2', 'corner_max_deviation_m', 'corner_max_cut_distance_m', 'corner_max_deflection_deg',
    'corner_geometric_budget_fraction'];
  const dynamicsDefaults = {max_acceleration_m_s2: 5, max_jerk_m_s3: 10, control_delay_s: .1,
    max_yaw_acceleration_deg_s2: 30, max_pitch_acceleration_deg_s2: 30, corner_max_deviation_m: .03,
    corner_max_cut_distance_m: .5, corner_max_deflection_deg: 60, corner_geometric_budget_fraction: .5};
  const dynamicsDeclared = c.max_acceleration_m_s2 != null;
  limits.append(el('label', {class: 'check-label'}, el('input', {
    type: 'checkbox', checked: dynamicsDeclared,
    onchange: event => {
      if (event.target.checked) Object.assign(c, dynamicsDefaults);
      else for (const key of dynamicsKeys) delete c[key];
      changed(false);
      renderInspector();
    }
  }), 'Declare motion dynamics (acceleration, jerk, control delay, corner blending)'));
  if (dynamicsDeclared) {
    limits.append(el('div', {
      class: 'two-columns'
    }, numField('Maximum acceleration (m/s²)', c.max_acceleration_m_s2, v => c.max_acceleration_m_s2 = v, {
      min: .5, max: 20, step: .5
    }), numField('Maximum jerk (m/s³)', c.max_jerk_m_s3, v => c.max_jerk_m_s3 = v, {
      min: .5, max: 1000, step: 1
    })));
    limits.append(numField('Control delay (s)', c.control_delay_s, v => c.control_delay_s = v, {
      min: 0, max: .5, step: .01
    }));
    limits.append(el('div', {
      class: 'two-columns'
    }, numField('Maximum yaw acceleration (°/s²)', c.max_yaw_acceleration_deg_s2, v => c.max_yaw_acceleration_deg_s2 = v, {
      min: .001, step: 5
    }), numField('Maximum pitch acceleration (°/s²)', c.max_pitch_acceleration_deg_s2, v => c.max_pitch_acceleration_deg_s2 = v, {
      min: .001, step: 5
    })));
    limits.append(el('div', {
      class: 'two-columns'
    }, numField('Corner deviation (m)', c.corner_max_deviation_m, v => c.corner_max_deviation_m = v, {
      min: .001, max: .2, step: .01
    }), numField('Corner cut distance (m)', c.corner_max_cut_distance_m, v => c.corner_max_cut_distance_m = v, {
      min: .01, max: 5, step: .05
    })));
    limits.append(el('div', {
      class: 'two-columns'
    }, numField('Maximum blended deflection (°)', c.corner_max_deflection_deg, v => c.corner_max_deflection_deg = v, {
      min: 0, max: 120, step: 5
    }), numField('Corner budget fraction', c.corner_geometric_budget_fraction, v => c.corner_geometric_budget_fraction = v, {
      min: .05, max: .95, step: .05
    })));
  }
  limits.append(notice('Changing radius or contact margin requires a matching collision resource. Prepare it, then validate. Configured limits do not prove every method consumes them.'));
  limits.append(el('div', {
    class: 'button-row'
  }, button('Prepare collision resource', () => runJob('prepare_collision')), button('Validate start & sweeps', () => runJob('validate'))));
  box.append(limits);
  for (const op of ['prepare_collision', 'validate']) {
    const value = state.lastResults.get(`${state.sceneId}:${state.difficulty}:${op}`);
    if (value) box.append(resultCard(value, op === 'validate' ? 'Start and path validation' : 'Collision preparation'));
  }
}
function renderEvaluation(box) {
  const s = sceneDraft(),
    ev = s.evaluation;
  const visibility = el('label', {class: 'check-label evaluation-panel-toggle'}, el('input', {
    type: 'checkbox', checked: $('show-evaluation').checked,
    onchange: event => setEvaluationVisible(event.target.checked)
  }), 'Show evaluation views in 3D');
  box.append(visibility);
  box.append(el('div', {
    class: 'metric-choice'
  }, button('Uniform · six faces', () => {
    state.evaluationTab = 'uniform';
    renderInspector();
  }, state.evaluationTab === 'uniform' ? 'active' : ''), button('Severe / clean', () => {
    state.evaluationTab = 'regional';
    renderInspector();
  }, state.evaluationTab === 'regional' ? 'active' : '')));
  if (state.evaluationTab === 'uniform') {
    const u = ev.uniform;
    const sec = section('Uniform cube views', `${u.points.length} centers · ${u.points.length * 6} faces`);
    sec.append(paragraph('Spread camera centers over valid free space. Every center renders the six canonical 90° faces; points receive equal weight. Edit centers directly in 3D or below.'));
    sec.append(el('div', {
      class: 'two-columns'
    }, numField('Requested centers (N)', u.count, v => u.count = v, {
      min: 1,
      step: 1
    }), numField('Sampling seed', u.seed, v => u.seed = v, {
      min: 0,
      step: 1
    })));
    sec.append(el('div', {
      class: 'two-columns'
    }, numField('Face resolution (px)', u.resolution, v => u.resolution = v, {
      min: 16,
      step: 16
    }), numField('Minimum valid fraction', u.min_valid_fraction, v => u.min_valid_fraction = v, {
      min: .001,
      max: 1,
      step: .05
    })));
    sec.append(button('Sample uniform centers', () => runJob('sample_uniform'), 'primary'));
    sec.append(el('div', {
      class: 'button-row'
    }, button('+ Place center', () => {
      state.placing = {
        type: 'uniform'
      };
      setMode('place');
    }), actionButton('Use start as center', 'uniform-from-start', () => {
      u.points.push(s.start_pose.slice(0, 3));
      u.count = u.points.length;
      select({
        type: 'uniform',
        index: u.points.length - 1
      });
      changed();
    })));
    sec.append(pointList(u.points, 'uniform'));
    box.append(sec);
    if (state.selection?.type === 'uniform') {
      const i = state.selection.index,
        p = u.points[i];
      if (p) {
        const edit = section(`Center ${i + 1}`, 'SIX FIXED FACE ORIENTATIONS');
        edit.append(xyzFields(p));
        edit.append(selectField('Preview face', state.cubeFace, [['0', 'Front (−Z)'], ['1', 'Right (−X)'], ['2', 'Back (+Z)'], ['3', 'Left (+X)'], ['4', 'Up (+Y)'], ['5', 'Down (−Y)']], v => state.cubeFace = Number(v)));
        edit.append(el('div', {
          class: 'button-row'
        }, button('Move in 3D', () => setMode('edit')), button('Remove center', () => {
          u.points.splice(i, 1);
          u.count = Math.max(1, u.points.length);
          state.selection = null;
          changed();
          renderInspector();
        }, 'danger')));
        box.append(edit);
      }
    }
  } else {
    const r = ev.regional;
    const sec = section('Severe / clean views', `${r.views.length} shared cameras`);
    sec.append(paragraph(`After finalizing trajectories, generate cameras once for ${s.label || s.id}. Paired dynamic / clean renders measure D1, D2 and D3 separately; all conditions share these fixed camera poses. D0 is static and has no dynamic severity label.`));
    sec.append(el('div', {class: 'regional-measurement-summary'}));
    sec.append(el('div', {
      class: 'two-columns'
    }, numField('Severe targets', r.severe_count, v => r.severe_count = v, {
      min: 1,
      step: 1
    }), numField('Clean targets', r.clean_count, v => r.clean_count = v, {
      min: 1,
      step: 1
    })));
    sec.append(el('div', {
      class: 'two-columns'
    }, numField('Candidate cameras', r.candidate_count, v => r.candidate_count = v, {
      min: 1,
      step: 1
    }), numField('Sampling seed', r.seed, v => r.seed = v, {
      min: 0,
      step: 1
    })));
    sec.append(el('div', {
      class: 'two-columns'
    }, numField('Reference interval (s)', r.reference_interval_s, v => r.reference_interval_s = v, {
      min: .001
    }), numField('Clearance step (s)', r.clearance_dt_s, v => r.clearance_dt_s = v, {
      min: .001
    })));
    sec.append(el('div', {
      class: 'two-columns'
    }, numField('Clean margin (m)', r.clean_margin_m, v => r.clean_margin_m = v, {
      min: 0
    }), numField('Severe threshold', r.severe_threshold, v => r.severe_threshold = v, {
      min: .001,
      max: 1,
      step: .05
    })));
    const renderEstimate = r.candidate_count * (Math.floor(state.project.budget_seconds / r.reference_interval_s) + 1) * 3;
    sec.append(notice(`Estimated dynamic reference renders: ${renderEstimate.toLocaleString()} (${r.candidate_count} candidates × ${Math.floor(state.project.budget_seconds / r.reference_interval_s) + 1} times × 3 profiles), plus clean targets and clearance checks. Large settings can take hours. You can cancel from Activity.`, ''));
    sec.append(actionButton('Generate severe / clean from trajectories', 'generate-regional', generateRegional, 'primary'));
    if (r.views.length) sec.append(actionButton('Remeasure current fixed cameras', 'measure-regional', () => runJob('measure_regional')));
    sec.append(el('div', {
      class: 'button-row'
    }, button('+ Place camera', () => {
      state.placing = {
        type: 'regional'
      };
      setMode('place');
    }), actionButton('Use embodiment start', 'regional-from-start', () => {
      r.views.push({
        position: s.start_pose.slice(0, 3),
        yaw: s.start_pose[3],
        pitch: s.start_pose[4],
        stratum: 'level'
      });
      state.selection = {
        type: 'regional',
        index: r.views.length - 1
      };
      changed();
      renderInspector();
    })));
    sec.append(regionalPointList(r.views));
    box.append(sec);
    if (state.selection?.type === 'regional') {
      const i = state.selection.index,
        v = r.views[i];
      if (v) {
        const edit = section(`Regional camera ${i + 1}`, 'SHARED FIXED POSE');
        edit.append(el('div', {class: 'regional-camera-measurement', 'data-regional-index': i}));
        edit.append(xyzFields(v.position));
        edit.append(el('div', {
          class: 'two-columns'
        }, numField('Heading (°)', v.yaw * DEG, n => v.yaw = n / DEG, {
          step: 5
        }), numField('Pitch (°)', v.pitch * DEG, n => v.pitch = n / DEG, {
          step: 5,
          min: -90,
          max: 90
        })));
        edit.append(selectField('Sampling stratum', v.stratum || 'level', [['level', 'Level'], ['up', 'Upward'], ['down', 'Downward']], n => v.stratum = n));
        edit.append(el('div', {
          class: 'button-row'
        }, button('Move in 3D', () => setMode('edit')), button('Edit heading', () => setMode('heading')), button('Remove camera', () => {
          r.views.splice(i, 1);
          state.selection = null;
          changed();
          renderInspector();
        }, 'danger')));
        box.append(edit);
      }
    }
  }
  const op = state.evaluationTab === 'uniform' ? 'sample_uniform' : 'sample_regional';
  const last = state.lastResults.get(`${state.sceneId}:${state.difficulty}:${op}`) || state.lastResults.get(`${state.sceneId}:all:${op}`);
  if (last) box.append(resultCard(last, 'Last sampling measurement'));
  const refs = section('Reference assets');
  refs.append(paragraph('Prepare immutable RGB-D targets for the edited fixed poses. This renders references only; it does not train a reconstruction or run methods.'));
  refs.append(button('Prepare both reference catalogs', () => runJob('prepare_references')));
  box.append(refs);
  updateEvaluationUI();
}

function regionalPointList(views) {
  const list = el('div', {class: 'item-list compact-list regional-view-list'});
  views.forEach((view, index) => list.append(el('div', {
    class: `item-row ${state.selection?.type === 'regional' && state.selection?.index === index ? 'active' : ''}`,
    'data-regional-index': index,
    onclick: () => { setEvaluationVisible(true); select({type: 'regional', index}); }
  }, el('span', {class: 'row-label', text: `Camera ${String(index + 1).padStart(2, '0')}`}),
  el('span', {class: 'regional-class-label'}), el('small', {text: view.position.map(value => Number(value).toFixed(2)).join(', ')}))));
  if (!views.length) list.append(notice('Severe / clean cameras have not been generated. Finalize the dynamic paths, then click Generate severe / clean from trajectories. Existing uniform centers are preserved.'));
  return list;
}

function setEvaluationVisible(visible) {
  $('show-evaluation').checked = visible;
  if (!visible && ['uniform', 'regional'].includes(state.selection?.type)) {
    transform?.detach();
    state.selection = null;
    renderInspector();
  }
  redrawScene();
}

function regionalRenderEstimate(scene = sceneDraft()) {
  const r = scene.evaluation.regional;
  return r.candidate_count * (Math.floor(state.project.budget_seconds / r.reference_interval_s) + 1) * 3;
}

function regionalJobRunning(sceneId = state.sceneId) {
  return state.jobs.some(job => job.sceneId === sceneId && job.documentGeneration === state.documentGeneration &&
    ['sample_regional', 'measure_regional'].includes(job.operation) && ['submitting', 'queued', 'running', 'cancelling'].includes(job.status));
}

function generateRegional() {
  if (!sceneDraft() || regionalJobRunning()) return;
  pausePlayback();
  state.tab = 'evaluation';
  state.evaluationTab = 'regional';
  renderInspector();
  toast(`Generating for ${sceneDraft().label || state.sceneId}: D1, D2 and D3, about ${regionalRenderEstimate().toLocaleString()} dynamic renders. Cancel from Activity.`);
  return runJob('sample_regional');
}

function exposureText(metric) {
  if (!metric || !Number.isFinite(metric.frac)) return 'No exposure measurement';
  return `${(metric.frac * 100).toFixed(1)}% union exposure · ${(Number(metric.frac_persistent || 0) * 100).toFixed(1)}% persistent · swept clearance ${metric.certified_clean ? 'passed' : 'not certified'}`;
}

function measurementSummary(scene = sceneDraft()) {
  const status = regionalStatus(state.project, scene), views = scene.evaluation.regional.views;
  const box = el('div');
  if (!views.length) box.append(notice(status.measurement ? 'Generation found no valid cameras. Review the sampling diagnostics and adjust the scene or candidate settings.' : 'Not generated yet. Define the D1–D3 trajectories, then generate severe / clean cameras.'));
  else if (!status.measurement) box.append(notice(`${views.length} cameras have no exposure measurements. Generate from trajectories or remeasure the current fixed cameras.`));
  else if (!status.current) box.append(notice('Stale measurement: trajectories, settings or cameras changed. Markers stay gray until generation or remeasurement finishes.', 'error'));
  else box.append(paragraph('Measured against the current scene and trajectories. Color follows the selected dynamic condition.'));
  if (state.difficulty === 'd0') box.append(paragraph('D0 is static. Shared camera positions remain visible in gray; severe / clean classes apply only to D1–D3.'));
  if (status.current) {
    const table = el('table', {class: 'measurement-table'}, el('thead', {}, el('tr', {},
      ...['Profile', 'Severe', 'Clean', 'Other'].map(text => el('th', {text}))))), body = el('tbody');
    for (const difficulty of DYNAMIC_PROFILES) {
      const counts = regionalCounts(state.project, scene, difficulty);
      body.append(el('tr', {class: difficulty === state.difficulty ? 'selected-measurement-profile' : ''},
        ...[difficulty.toUpperCase(), counts.severe, counts.clean, counts.other].map(text => el('td', {text}))));
    }
    table.append(body); box.append(table);
    if (status.measurement.shortfalls?.length) box.append(notice(status.measurement.shortfalls.join(' · '), ''));
  }
  return box;
}

function updateEvaluationUI() {
  const scene = sceneDraft();
  if (!scene) return;
  const shown = $('show-evaluation').checked, counts = regionalCounts(state.project, scene, state.difficulty), status = regionalStatus(state.project, scene);
  $('evaluation-filters').hidden = !shown;
  document.querySelectorAll('.evaluation-panel-toggle input').forEach(input => input.checked = shown);
  $('evaluation-view-status').textContent = !shown ? 'Evaluation views hidden.' :
    `${scene.evaluation.uniform.points.length} uniform centers · ${state.difficulty.toUpperCase()}: ${counts.severe} severe / ${counts.clean} clean / ${counts.other} ${state.difficulty === 'd0' ? 'static' : status.current ? 'other' : 'unmeasured'}${status.reason === 'stale' ? ' · stale measurement' : ''}`;
  $('generate-regional').disabled = regionalJobRunning();
  $('generate-regional').textContent = regionalJobRunning() ? 'Generating / measuring…' : 'Generate severe / clean';
  $('generate-regional').title = `${scene.label || scene.id} · all dynamic profiles D1, D2, D3 · about ${regionalRenderEstimate(scene).toLocaleString()} dynamic renders, plus clean targets and clearance checks. Cancel from Activity.`;
  document.querySelectorAll('[data-action="generate-regional"], [data-action="measure-regional"]').forEach(node => node.disabled = regionalJobRunning());
  document.querySelectorAll('.regional-measurement-summary').forEach(node => node.replaceChildren(measurementSummary(scene)));
  document.querySelectorAll('[data-regional-result]').forEach(node => {
    const stale = stableJSON(node._regionalSource) !== stableJSON(regionalSource(state.project, scene));
    node.classList.toggle('error', stale);
    node.querySelector('[data-stale-label]').hidden = !stale;
  });
  document.querySelectorAll('.regional-view-list [data-regional-index]').forEach(row => {
    const info = regionalViewInfo(state.project, scene, Number(row.dataset.regionalIndex), state.difficulty);
    const label = row.querySelector('.regional-class-label');
    label.textContent = info.label;
    label.className = `regional-class-label ${info.kind}`;
    row.title = info.current && state.difficulty !== 'd0' ? exposureText(info.metric) : state.difficulty === 'd0' ? 'Static condition; labels are measured for D1–D3.' : 'Generate or remeasure before using severe / clean labels.';
  });
  document.querySelectorAll('.regional-camera-measurement').forEach(node => {
    const index = Number(node.dataset.regionalIndex);
    node.replaceChildren();
    if (!status.current) node.append(notice(status.measurement ? 'These earlier measurements are stale.' : 'This camera has not been measured.'));
    for (const difficulty of DYNAMIC_PROFILES) {
      const info = regionalViewInfo(state.project, scene, index, difficulty);
      node.append(el('div', {class: `camera-exposure-row ${difficulty === state.difficulty ? 'active' : ''}`},
        el('strong', {class: `regional-class-label ${info.kind}`, text: `${difficulty.toUpperCase()} · ${info.label}`}),
        paragraph(`${status.current ? '' : 'Earlier: '}${exposureText(info.metric)}`)));
    }
    if (state.difficulty === 'd0') node.prepend(paragraph('D0: static scene. No dynamic severity class.'));
  });
  // Translation updates the document while keeping the active gizmo alive.
  // Recolor existing frusta immediately instead of showing a clean certificate
  // until pointer-up rebuilds the scene.
  if (transform?.dragging) for (const group of editGroup?.children || []) {
    const selection = group.userData.selection;
    if (selection?.type !== 'regional') continue;
    const info = regionalViewInfo(state.project, scene, selection.index, state.difficulty);
    group.userData.evaluationClass = info.kind;
    group.userData.measurementCurrent = info.current;
    group.userData.evaluationFiltered = !shown || !$('show-regional').checked || !$(`show-${info.kind}`).checked;
    group.traverse(node => {
      if (node.material?.color) node.material.color.setHex(node === group.children[0] && isSelected(selection) ? C.selected : C[info.kind]);
    });
  }
}
function pointList(points, type) {
  const list = el('div', {
    class: 'item-list compact-list'
  });
  points.forEach((p, i) => list.append(el('div', {
    class: `item-row ${state.selection?.type === type && state.selection?.index === i ? 'active' : ''}`,
    onclick: () => select({
      type,
      index: i
    })
  }, el('span', {
    class: 'row-label',
    text: `${type === 'uniform' ? 'Center' : 'Camera'} ${String(i + 1).padStart(2, '0')}`
  }), el('small', {
    text: p.map(v => Number(v).toFixed(2)).join(', ')
  }))));
  if (!points.length) list.append(el('div', {
    class: 'empty-state',
    text: 'No fixed views yet. Sample or place them in the scene.'
  }));
  return list;
}

// Every simulator operation gets an immutable project snapshot.
function runJob(operation, extra = {}) {
  if (!state.project) return Promise.resolve();
  const snapshot = clone(state.project),
    sceneId = state.sceneId,
    difficulty = state.difficulty,
    revision = state.revision;
  const request = {
    operation,
    project: snapshot,
    scene_id: sceneId,
    difficulty,
    time_s: state.time,
    pose: clone(currentCameraPose()),
    uniform_cube: state.selection?.type === 'uniform',
    ...clone(extra)
  };
  const preview = operation === 'preview';
  const key = preview ? stableJSON({documentGeneration: state.documentGeneration, request}) : null;
  const pending = key && pendingPreviews.get(key);
  if (pending) {
    previewPerformance.reused++;
    // A repeated click is the latest preview intent, reusing the exact immutable
    // request rather than rebasing an older request onto new camera inputs.
    pending.job.previewSequence = ++state.previewRequest;
    return pending.promise;
  }
  const entry = {job: null, promise: null};
  entry.promise = executeJob({operation, extra, snapshot, request, sceneId, difficulty, revision,
    documentGeneration: state.documentGeneration, preview}, entry);
  if (key) {
    pendingPreviews.set(key, entry);
    const remove = () => { if (pendingPreviews.get(key) === entry) pendingPreviews.delete(key); };
    entry.promise.then(remove, remove);
  }
  return entry.promise;
}
async function executeJob(context, entry) {
  const {operation, extra, snapshot, request, sceneId, difficulty, revision, documentGeneration, preview} = context;
  const job = {
    operation,
    sceneId,
    sceneLabel: snapshot.scenes.find(scene => scene.id === sceneId)?.label || sceneId,
    difficulty,
    time_s: request.time_s,
    status: 'submitting',
    created: Date.now(),
    revision,
    documentGeneration,
    regionalRequestSource: ['sample_regional', 'measure_regional'].includes(operation) ? regionalSource(snapshot, snapshot.scenes.find(scene => scene.id === sceneId)) : null,
    previewSequence: preview ? ++state.previewRequest : null,
    request_pose: clone(request.pose),
    uniform_cube: Boolean(request.uniform_cube),
    clientPolls: 0
  };
  entry.job = job;
  state.jobs.push(job);
  renderJobs();
  setActivity(operation.replaceAll('_', ' '), 'Submitting isolated simulator job', 'busy');
  try {
    if (!preview) job.motionFingerprint = motionFingerprint(snapshot.scenes.find(scene => scene.id === sceneId), snapshot);
    if (preview) previewPerformance.submitted++;
    const response = await api('/api/jobs', request);
    job.id = response.id;
    job.status = 'queued';
    if (operation === 'geometry' && job.documentGeneration === state.documentGeneration) state.geometryJobs.set(sceneId, job.id);
    renderJobs();
    for (;;) {
      const elapsed = Date.now() - job.created;
      const interval = preview ? elapsed < 3000 ? 150 : elapsed < 15000 ? 300 : 850 : 850;
      await new Promise(resolve => setTimeout(resolve, interval));
      let status;
      try {
        job.clientPolls++;
        if (preview) { previewPerformance.polls++; previewPerformance.pollsByOperation[operation]++; }
        status = await api(`/api/jobs/${encodeURIComponent(job.id)}`);
      } catch (error) {
        job.progress = `Connection interrupted; retrying the same job: ${error.message}`;
        renderJobs();
        continue;
      }
      Object.assign(job, status);
      renderJobs();
      if (['complete', 'completed', 'succeeded', 'done', 'success'].includes(job.status)) {
        if (job.error) throw new Error(typeof job.error === 'string' ? job.error : JSON.stringify(job.error));
        await applyJob(job, extra);
        break;
      }
      if (job.status === 'cancelled') {
        toast('Simulator operation cancelled. Partial diagnostics remain in Activity.');
        break;
      }
      if (['failed', 'error'].includes(job.status)) throw new Error(typeof job.error === 'string' ? job.error : JSON.stringify(job.error || 'Simulator job failed'));
    }
  } catch (error) {
    job.status = 'failed';
    job.error = error.message;
    toast(`${operation.replaceAll('_', ' ')}: ${error.message}`, true);
  } finally {
    job.clientElapsedMs = Date.now() - job.created;
    if (operation === 'geometry' && state.geometryJobs.get(sceneId) === job.id) state.geometryJobs.delete(sceneId);
    renderJobs();
    const live = state.jobs.filter(j => !['complete', 'completed', 'succeeded', 'done', 'success', 'failed', 'error', 'cancelled'].includes(j.status));
    setActivity(live.length ? 'Simulator work queued' : job.status === 'failed' ? 'Operation failed' : 'Ready', live.length ? `${live.length} operation(s) in the serial queue` : job.error || `${operation.replaceAll('_', ' ')} finished`, live.length ? 'busy' : job.status === 'failed' ? 'error' : '');
  }
  return job;
}
async function applyJob(job, extra) {
  const r = job.result;
  if (!r) throw new Error('Job finished without a result');
  if (job.documentGeneration !== state.documentGeneration) {
    job.result_applied = false;
    job.apply = null;
    job.progress = 'Result belongs to a previously opened configuration; retained in Activity.';
    return;
  }
  const s = state.project.scenes.find(s => s.id === job.sceneId);
  const key = `${job.sceneId}:${job.difficulty}:${job.operation}`;
  r._measurement_revision = job.revision;
  state.lastResults.set(key, r);
  if (job.operation === 'geometry') {
    state.geometry.set(job.sceneId, r);
    state.motion.set(job.sceneId, {actor_profiles: r.actor_profiles, fingerprint: job.motionFingerprint, revision: job.revision});
    if (state.sceneId === job.sceneId) {
      applyGeometry(r);
      redrawScene();
      if (state.viewMode === 'navigation') fitView();
    }
  } else if (job.operation === 'motion') {
    if (job.revision !== state.revision || job.motionFingerprint !== motionFingerprint(s)) {
      job.result_applied = false;
      job.progress = 'Paths changed while motion was loading. Refresh motion again; earlier samples remain in Activity.';
      return;
    }
    state.motion.set(job.sceneId, {actor_profiles: r.actor_profiles, fingerprint: job.motionFingerprint, revision: job.revision});
    if (state.sceneId === job.sceneId) { redrawScene(); setTime(state.time); renderInspector(); }
  } else if (job.operation === 'preview') {
    if (state.sceneId !== job.sceneId || state.difficulty !== job.difficulty || job.previewSequence != null && job.previewSequence !== state.previewRequest) return;
    if (!r.rgb_url || !r.clean_url) throw new Error('Simulator preview returned an incomplete RGB/clean pair.');
    for (const [id, key] of [['rgb-preview', 'rgb_url'], ['clean-preview', 'clean_url'], ['mask-preview', 'mask_url']]) {
      const img = $(id);
      img.hidden = !r[key];
      if (r[key]) img.src = r[key];
    }
    state.framePreview = {sceneId: job.sceneId, sceneLabel: job.sceneLabel || s.label || s.id, difficulty: job.difficulty,
      time_s: Number(r.time_s ?? job.time_s), revision: job.revision,
      documentGeneration: job.documentGeneration, pose: clone(job.request_pose || currentCameraPose()), uniform_cube: Boolean(job.uniform_cube)};
    updatePairedPreviewCaption();
    $('mask-caption').textContent = `Occlusion ${Number.isFinite(r.occlusion_fraction) ? (r.occlusion_fraction * 100).toFixed(1) + '%' : 'not measured'}`;
  } else if (['sample_uniform', 'sample_regional', 'measure_regional', 'editable_path'].includes(job.operation)) {
    const regional = ['sample_regional', 'measure_regional'].includes(job.operation);
    const requestUnchanged = job.regionalRequestSource ? stableJSON(job.regionalRequestSource) === stableJSON(regionalSource(state.project, s)) : state.revision === job.revision;
    const current = regional && r.measurement ? requestUnchanged && stableJSON(r.measurement.source) === stableJSON(regionalSource(state.project, s, r.views)) : state.revision === job.revision;
    if (!current) {
      job.result_applied = false;
      job.apply = () => {
        if (job.documentGeneration !== state.documentGeneration) return;
        applySampling(s, job, extra);
        job.result_applied = true;
        job.apply = null;
        changed();
        // The original source/receipt and revision remain unchanged. Applying
        // old camera poses cannot certify them against newer trajectories.
        renderInspector();
        renderJobs();
        if (regional) toast(regionalStatus(state.project, s).current ?
          'Earlier camera snapshot restored. Its measurement matches these exact scene and trajectory inputs.' :
          'Earlier cameras applied. Their measurement is stale for the edited trajectories or settings; remeasure to classify.');
      };
      toast('Sampling finished after edits. Review Activity to apply its earlier-revision result.');
    } else {
      applySampling(s, job, extra);
      job.result_applied = true;
      changed();
      r._measurement_revision = state.revision;
      if (state.sceneId === job.sceneId) renderInspector();
    }
  } else if (job.operation === 'prepare_collision') {
    if (r.config_updates) {
      Object.assign(s.config, r.config_updates);
      changed();
    }
    if (r.collision) {
      s.config.collision = r.collision;
      changed();
    }
    if (state.sceneId === job.sceneId) renderInspector();
  } else if (state.sceneId === job.sceneId) renderInspector();
}
function applySampling(s, job, extra) {
  const r = job.result;
  if (job.operation === 'sample_uniform') {
    if (!Array.isArray(r.points)) throw new Error('Uniform sampler did not return points');
    s.evaluation.uniform.points = clone(r.points);
  } else if (['sample_regional', 'measure_regional'].includes(job.operation)) {
    if (!Array.isArray(r.views)) throw new Error('Regional sampler did not return explicit views');
    s.evaluation.regional.views = clone(r.views);
    if (r.measurement) s.evaluation.regional.measurement = clone(r.measurement);
    else delete s.evaluation.regional.measurement;
    if (state.sceneId === job.sceneId) {
      $('show-evaluation').checked = true;
      for (const kind of ['regional', 'severe', 'clean', 'other']) $(`show-${kind}`).checked = true;
      state.tab = 'evaluation';
      state.evaluationTab = 'regional';
    }
  } else {
    const a = s.difficulty_profiles[job.difficulty][extra.actor_kind === 'human' ? 'humans' : 'distractors'][extra.actor_index];
    if (!a) throw new Error('Selected actor was removed during conversion');
    a.editor_provenance = r.provenance;
    a.trajectory = clone(r.trajectory);
    if (extra.actor_kind === 'human') {
      s.difficulty_profiles[job.difficulty].humans[extra.actor_index] = alignMissingHumanHeading(a, actorPresetValues('human')).actor;
    }
  }
  state.selection = null;
}
function renderJobs() {
  updateEvaluationUI();
  const waiting = state.jobs.filter(j => ['submitting', 'queued'].includes(j.status)).length;
  $('job-count').textContent = `${state.jobs.length} · ${waiting} waiting`;
  if (!$('jobs-dialog').open) return;
  const list = $('job-list');
  list.replaceChildren();
  for (const j of [...state.jobs].reverse()) {
    const done = ['complete', 'completed', 'succeeded', 'done', 'success'].includes(j.status);
    const card = el('div', {
      class: `result-card ${j.status === 'failed' ? 'error' : done ? 'success' : ''}`
    }, el('strong', {
      text: `${j.operation.replaceAll('_', ' ')} · ${j.status}`
    }), paragraph(`${j.sceneId} / ${j.difficulty.toUpperCase()}${j.progress ? ' · ' + (typeof j.progress === 'string' ? j.progress : JSON.stringify(j.progress)) : ''}`));
    if (j.documentGeneration !== state.documentGeneration) card.append(paragraph('Earlier configuration · results are retained without changing the current document.'));
    if (['queued', 'running', 'cancelling'].includes(j.status) && j.id) {
      const cancel = button(j.status === 'cancelling' ? 'Cancelling…' : 'Cancel operation', async () => {
        cancel.disabled = true;
        try {
          const reply = await api(`/api/jobs/${encodeURIComponent(j.id)}/cancel`, {});
          Object.assign(j, reply);
          renderJobs();
        } catch (error) {
          toast(`Cancellation failed: ${error.message}`, true);
          cancel.disabled = false;
        }
      });
      cancel.disabled = j.status === 'cancelling';
      card.append(cancel);
    }
    if (j.error) card.append(el('p', {
      text: typeof j.error === 'string' ? j.error : JSON.stringify(j.error)
    }));
    if (j.result) {
      card.append(el('details', {}, el('summary', {
        text: 'Result & diagnostics'
      }), el('pre', {
        text: JSON.stringify(j.result, (k, v) => ['vertices', 'triangles'].includes(k) ? `[${v.length} entries]` : v, 2)
      })));
      if (j.apply) card.append(button(['sample_regional', 'measure_regional'].includes(j.operation) ? 'Apply earlier camera snapshot' : 'Apply earlier-revision result', j.apply));
    }
    list.append(card);
  }
  if (!state.jobs.length) list.append(el('div', {
    class: 'empty-state',
    text: 'No jobs yet. Load geometry, render a preview or sample evaluation views.'
  }));
}

// Models share the main renderer. Editing volumes remain an optional overlay;
// paired images are rendered separately by the actual simulator.
function init3D() {
  scene3D = new THREE.Scene();
  scene3D.background = new THREE.Color('#e9efeb');
  camera = new THREE.PerspectiveCamera(48, 1, .02, 1500);
  camera.position.set(6, 9, 10);
  renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: false
  });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  canvasHost.append(renderer.domElement);
  orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;
  orbit.dampingFactor = .12;
  orbit.maxPolarAngle = Math.PI;
  scene3D.add(new THREE.HemisphereLight(0xffffff, 0x7e9482, 2.2));
  const sun = new THREE.DirectionalLight(0xffffff, 2);
  sun.position.set(4, 12, 6);
  scene3D.add(sun);
  grid = new THREE.GridHelper(100, 100, 0x9db6a7, 0xcddbd1);
  grid.material.transparent = true;
  grid.material.opacity = .5;
  grid.visible = false;
  scene3D.add(grid);
  geometryGroup = new THREE.Group();
  appearanceGroup = new THREE.Group();
  actorAppearanceGroup = new THREE.Group();
  embodimentGroup = new THREE.Group();
  editGroup = new THREE.Group();
  scene3D.add(geometryGroup, appearanceGroup, actorAppearanceGroup, embodimentGroup, editGroup);
  actorModels = new ActorViewportModels({
    group: actorAppearanceGroup, renderer, resolveMetadata: resolveActorInstances,
    onStatus: () => { updateActorModelVisibility(); updateActorModelStatus(); }
  });
  embodimentModel = new EmbodimentModel({group: embodimentGroup, onStatus: updateEmbodimentModel});
  embodimentModel.load().catch(() => updateEmbodimentModel());
  transform = new TransformControls(camera, renderer.domElement);
  transform.setSize(.8);
  scene3D.add(transform.getHelper());
  // Capture before either controller: TransformControls finishes its drag before
  // our pointerup listener, so ownership must survive its redraw/reattachment.
  renderer.domElement.addEventListener('pointerdown', event => {
    pointerShiftKey = event.shiftKey;
    canvasHost.focus({preventScroll: true});
    if (transform.dragging) return;
    if (event.button === 0 || event.button === 1) flushOrbitMotion(camera, orbit);
    pointerGesture = event.isPrimary !== false ? {
      pointerId: event.pointerId, pointerType: event.pointerType,
      button: event.button, x: event.clientX, y: event.clientY, mode: state.mode,
      owner: event.button === 0 ? 'click' : 'camera'
    } : null;
  }, {capture: true});
  renderer.domElement.addEventListener('pointermove', event => {
    if (pointerGesture?.pointerId === event.pointerId && pointerGesture.owner === 'click' &&
        Math.hypot(event.clientX - pointerGesture.x, event.clientY - pointerGesture.y) > 5) {
      pointerGesture.owner = 'camera';
    }
  }, {capture: true});
  transform.addEventListener('dragging-changed', e => {
    clearNavigation();
    orbit.enabled = !e.value;
    if (e.value) {
      if (pointerGesture) pointerGesture.owner = 'gizmo';
      flushOrbitMotion(camera, orbit);
      pausePlayback();
      dragStartSnapshot = {project: clone(state.project), selection: clone(state.selection)};
      dragCancelled = false;
      state.history.grouping = true;
      dragActorPosition = selectedNode?.position.toArray() || null;
      dragActorWaypoint = null;
      dragWholePath = pointerShiftKey && transform.mode === 'translate' && ['actor', 'waypoint'].includes(selectedNode?.userData.selection?.type);
    } else {
      if (!dragCancelled && dragActorWaypoint) state.selection = {type: 'waypoint', ...dragActorWaypoint};
      state.history.grouping = false;
      if (!dragCancelled) recordHistory();
      dragStartSnapshot = null;
      dragCancelled = false;
      dragActorPosition = null;
      dragActorWaypoint = null;
      dragWholePath = false;
      pointerShiftKey = false;
      redrawScene();
      renderInspector();
    }
  });
  transform.addEventListener('objectChange', () => {
    if (suppressTransform || !selectedNode) return;
    const target = selectedNode.userData.selection;
    if (!target) return;
    const s = sceneDraft();
    if (transform.mode === 'rotate') {
      if (target.type === 'start') s.start_pose[3] = selectedNode.rotation.y;else if (target.type === 'regional') s.evaluation.regional.views[target.index].yaw = selectedNode.rotation.y;
    } else {
      const p = selectedNode.position.toArray();
      if (dragWholePath && ['actor', 'waypoint'].includes(target.type)) {
        const actor = getActor(target.kind, target.index);
        const previous = dragActorPosition || (target.type === 'waypoint' ? actor.trajectory.waypoints[target.pointIndex] : actorPose(actor, target.kind, target.index, state.time)[0]);
        const delta = p.map((value, axis) => value - previous[axis]);
        if (Math.hypot(...delta) <= 1e-10) return;
        translateActor(actor, delta);
        dragActorPosition = p;
        refreshActorRoute(target.kind, target.index);
        changed(false);
        return;
      }
      if (target.type === 'start') s.start_pose.splice(0, 3, ...p);
      if (target.type === 'uniform') s.evaluation.uniform.points[target.index] = p;
      if (target.type === 'regional') s.evaluation.regional.views[target.index].position = p;
      if (target.type === 'waypoint') {
        getActor(target.kind, target.index).trajectory.waypoints[target.pointIndex] = p;
        refreshActorRoute(target.kind, target.index);
      }
      if (target.type === 'actor') {
        const actor = getActor(target.kind, target.index);
        const previous = dragActorPosition || actorPose(actor, target.kind, target.index, state.time)[0];
        if (!dragActorWaypoint && Math.hypot(...p.map((v, axis) => v - previous[axis])) <= 1e-10) return;
        const edit = moveActorWaypoint(actor, state.time, p, dragActorWaypoint?.pointIndex ?? null);
        if (!edit.changed) return;
        if (edit.inserted) shiftWaypointHandles(target.kind, target.index, edit.pointIndex);
        dragActorWaypoint = {kind: target.kind, index: target.index, pointIndex: edit.pointIndex};
        dragActorPosition = p;
        refreshActorRoute(target.kind, target.index);
      }
    }
    changed(false);
  });
  const observer = new ResizeObserver(() => {
    const {
      width,
      height
    } = canvasHost.getBoundingClientRect();
    if (width && height) {
      renderer.setSize(width, height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    }
  });
  observer.observe(canvasHost);
  renderer.domElement.addEventListener('pointerup', pointerUp);
  renderer.domElement.addEventListener('pointercancel', event => {
    if (pointerGesture?.pointerId === event.pointerId) cancelViewportGesture();
  });
  moveNavigation = new MoveNavigation({camera, orbit, element: renderer.domElement,
    canLook: () => state.project && !state.fileSwitching && !transform?.dragging &&
      document.hasFocus() && !document.hidden && !document.querySelector('dialog[open]'),
    canRestoreOrbit: () => !transform?.dragging,
    onInteraction: () => {
      // Right-look owns its pointer capture. Keep an existing orbit gesture's
      // identity through wheel/keyboard navigation so Escape can still end it.
      if (pointerGesture?.button === 2) pointerGesture = null;
      else if (pointerGesture?.owner === 'click') pointerGesture.owner = 'camera';
      canvasHost.focus({preventScroll: true});
    }
  });
  animate();
}
function disposeObject(item, disposed = new Set()) {
  item.traverse(node => {
    // SplatMesh owns packed GPU/worker resources beyond its Three.js geometry.
    if (node.userData?.sceneSplats) { node.dispose?.(); return; }
    if (node.geometry && !disposed.has(node.geometry)) {
      disposed.add(node.geometry);
      node.geometry.dispose();
    }
    const active = !node.material ? [] : Array.isArray(node.material) ? node.material : [node.material];
    const materials = active.flatMap(material => { const pair = materialVariants.get(material); return pair ? [pair.texture, pair.lit] : [material]; });
    for (const material of materials) {
      if (disposed.has(material)) continue;
      disposed.add(material);
      for (const value of Object.values(material)) if (value?.isTexture && !disposed.has(value)) {
        disposed.add(value);
        value.dispose();
      }
      material.dispose();
    }
  });
}
function clearGroup(group) {
  if (!group) return;
  const disposed = new Set();
  while (group.children.length) {
    const item = group.children[0];
    group.remove(item);
    disposeObject(item, disposed);
  }
}
function applyGeometry(data) {
  clearGroup(geometryGroup);
  if (Array.isArray(data.vertices) && data.vertices.length) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(data.vertices.flat(), 3));
    if (data.triangles?.length) geo.setIndex(data.triangles.flat());
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      color: 0xa4beb0,
      side: THREE.DoubleSide,
      roughness: 1,
      transparent: true,
      opacity: .22,
      depthWrite: false
    }));
    mesh.userData.navmesh = true;
    geometryGroup.add(mesh);
    const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo, 18), new THREE.LineBasicMaterial({
      color: 0x7e9c8c,
      transparent: true,
      opacity: .32
    }));
    geometryGroup.add(edges);
  }
  const bounds = normalizeBounds(data.bounds);
  if (bounds) {
    floorY = bounds.min.y;
    grid.position.y = floorY - .015;
  }
  if (data.navmesh_available === false) toast('Navigation mesh unavailable. Scene appearance and ground-plane editing remain available.');
  updateViewMode();
}
function normalizeBounds(bounds) {
  if (!bounds) return null;
  if (Array.isArray(bounds) && bounds.length === 2) return new THREE.Box3(new THREE.Vector3(...bounds[0]), new THREE.Vector3(...bounds[1]));
  if (bounds.min && bounds.max) return new THREE.Box3(new THREE.Vector3(...bounds.min), new THREE.Vector3(...bounds.max));
  return null;
}
function fitView() {
  clearNavigation();
  flushOrbitMotion(camera, orbit);
  const d = state.geometry.get(state.sceneId);
  const interior = gaussianView();
  let bounds = interior?.enabled ? new THREE.Box3(
    new THREE.Vector3(interior.boundsXZ[0][0], interior.floorY - .15, interior.boundsXZ[0][1]),
    new THREE.Vector3(interior.boundsXZ[1][0], interior.floorY + interior.roofHeight, interior.boundsXZ[1][1])) :
    state.appearance.bounds?.clone() || normalizeBounds(d?.bounds);
  if (!bounds || bounds.isEmpty()) {
    const s = sceneDraft();
    if (!s) return;
    const p = new THREE.Vector3(...s.start_pose.slice(0, 3));
    bounds = new THREE.Box3(p.clone().addScalar(-4), p.clone().addScalar(4));
  }
  const center = bounds.getCenter(new THREE.Vector3()),
    size = bounds.getSize(new THREE.Vector3());
  const distance = Math.max(size.x, size.y, size.z, 3) * 1.1;
  orbit.target.copy(center);
  camera.position.copy(center).add(new THREE.Vector3(distance * .7, distance * .9, distance * .9));
  camera.near = .02;
  camera.far = Math.max(1500, distance * 10);
  camera.updateProjectionMatrix();
  orbit.update();
}
function material(color, transparent = false) {
  return new THREE.MeshStandardMaterial({
    color,
    roughness: .8,
    transparent,
    opacity: transparent ? .2 : 1,
    depthWrite: !transparent
  });
}
function handle(position, color, radius, selection) {
  const g = new THREE.Group();
  g.position.fromArray(position);
  g.userData.selection = selection;
  if (['start', 'uniform', 'regional'].includes(selection.type)) g.userData.hideNearDistance = Math.max(radius + .1, selection.type === 'regional' ? .65 : .3);
  const active = isSelected(selection), related = selection.type === 'waypoint' && actorIsSelected(selection.kind, selection.index);
  const dimmed = selection.type === 'waypoint' && selectedActor() && !related;
  const size = radius * (active ? 1.45 : related ? 1.15 : 1);
  // Spark is transparent. These handles must join the transparent queue too:
  // renderOrder alone cannot put an opaque mesh after transparent splats.
  const dot = new THREE.Mesh(new THREE.SphereGeometry(size, 12, 8), new THREE.MeshBasicMaterial({
    color: active ? 0xfff2c4 : related ? C.selected : color,
    transparent: true, opacity: dimmed ? .5 : 1,
    depthTest: false, depthWrite: false, toneMapped: false
  }));
  dot.renderOrder = active ? 1040 : related ? 1030 : 1000;
  dot.userData.selection = selection;
  g.add(dot);
  if (selection.type === 'waypoint') {
    const rim = new THREE.Mesh(new THREE.SphereGeometry(size * 1.2, 12, 8), new THREE.MeshBasicMaterial({
      color: 0x263c35, transparent: true, opacity: dimmed ? .4 : .85,
      depthTest: false, depthWrite: false, toneMapped: false
    }));
    rim.renderOrder = dot.renderOrder - 1;
    g.add(rim);
  }
  g.userData.editorHandle = true;
  g.userData.actorSelected = !!related;
  editGroup.add(g);
  pickables.push(dot);
  if (isSelected(selection)) selectedNode = g;
  return g;
}
function selectedActor() {
  return ['actor', 'waypoint'].includes(state.selection?.type) ? state.selection : null;
}
function actorIsSelected(kind, index) {
  const selection = selectedActor();
  return selection?.kind === kind && selection.index === index;
}
function isSelected(a) {
  return a && JSON.stringify(a) === JSON.stringify(state.selection);
}
function line(points, color, opacity = 1) {
  const geo = new THREE.BufferGeometry().setFromPoints(points.map(p => Array.isArray(p) ? new THREE.Vector3(...p) : p));
  const mat = new THREE.LineBasicMaterial({
    color,
    transparent: opacity < 1,
    opacity
  });
  return new THREE.Line(geo, mat);
}
function addActorRoute(path, kind, index) {
  if (path.length < 2) return;
  const selected = actorIsSelected(kind, index);
  const add = (color, opacity, width, order, layer) => {
    const route = selected ? new Line2(new LineGeometry().setPositions(path.flat()), new LineMaterial({
      color, linewidth: width, worldUnits: false, transparent: true, opacity,
      depthTest: false, depthWrite: false, toneMapped: false
    })) : line(path, color, opacity);
    route.material.transparent = true;
    route.material.depthTest = false;
    route.material.depthWrite = false;
    route.material.toneMapped = false;
    route.renderOrder = order;
    route.userData.route = {kind, index, selected, layer};
    editGroup.add(route);
  };
  if (selected) {
    add(0x263c35, .8, 6, 910, 'halo');
    add(C.selected, 1, 3, 911, 'path');
  } else add(C[kind], selectedActor() ? .28 : .75, 1, 900, 'path');
}
function forward(yaw, pitch = 0) {
  return new THREE.Vector3(-Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch));
}
function cameraFrame(group, yaw, pitch, color, length = .48, hfov = sceneDraft()?.config?.habitat?.hfov ?? 75, aspect = (sceneDraft()?.config?.habitat?.width ?? 640) / (sceneDraft()?.config?.habitat?.height ?? 480)) {
  const f = forward(yaw, pitch);
  const right = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));
  const up = new THREE.Vector3().crossVectors(right, f).normalize();
  const w = Math.tan(hfov * Math.PI / 360) * length,
    h = w / aspect;
  const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([x, y]) => f.clone().multiplyScalar(length).addScaledVector(right, w * x).addScaledVector(up, h * y));
  for (const c of corners) group.add(line([new THREE.Vector3(), c], color, .8));
  group.add(line([...corners, corners[0]], color, .8));
}
function redrawScene() {
  if (!editGroup || !sceneDraft() || transform?.dragging) return;
  transform.detach();
  selectedNode = null;
  clearGroup(editGroup);
  pickables = [];
  actorNodes = [];
  for (const key of state.motionErrors.keys()) if (key.startsWith(`${state.sceneId}:${state.difficulty}:`)) state.motionErrors.delete(key);
  const s = sceneDraft(),
    c = s.constraints;
  const start = handle(s.start_pose.slice(0, 3), C.start, Math.max(c.body_radius_m, .045), {
    type: 'start'
  });
  embodimentNode = start;
  start.rotation.y = s.start_pose[3];
  const bounds = new THREE.Group();
  bounds.name = 'Drone collision bounds';
  const shell = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), new THREE.MeshBasicMaterial({
    color: C.start, transparent: true, opacity: .04, depthWrite: false
  }));
  bounds.add(shell);
  for (let plane = 0; plane < 3; plane++) {
    const points = Array.from({length: 96}, (_, index) => {
      const angle = index / 96 * 2 * Math.PI, x = Math.cos(angle), y = Math.sin(angle);
      return new THREE.Vector3(...(plane === 0 ? [x, 0, y] : plane === 1 ? [x, y, 0] : [0, x, y]));
    });
    bounds.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points),
      new THREE.LineBasicMaterial({color: C.start, transparent: true, opacity: .3, depthWrite: false})));
  }
  start.add(bounds);
  const startFrame = new THREE.Group();
  cameraFrame(startFrame, 0, s.start_pose[4], C.start, .65);
  start.add(startFrame);
  start.userData.droneProxies = [start.children[0]];
  start.userData.droneBounds = bounds;
  if ($('show-paths').checked) {
    const p = profile();
    for (const kind of ['object', 'human']) {
      const actors = p?.[kind === 'human' ? 'humans' : 'distractors'] || [];
      actors.forEach((a, index) => drawActor(a, kind, index));
    }
  }
  if ($('show-evaluation').checked && $('show-uniform').checked) {
    s.evaluation.uniform.points.forEach((p, index) => {
      const g = handle(p, C.uniform, .065, {
        type: 'uniform',
        index
      });
      const axes = [[0, 0], [Math.PI / 2, 0], [Math.PI, 0], [3 * Math.PI / 2, 0], [0, Math.PI / 2], [0, -Math.PI / 2]];
      axes.forEach(([yaw, pitch]) => cameraFrame(g, yaw, pitch, C.uniform, isSelected({
        type: 'uniform',
        index
      }) ? .36 : .18, 90, 1));
    });
  }
  if ($('show-evaluation').checked && $('show-regional').checked) {
    s.evaluation.regional.views.forEach((v, index) => {
      const info = regionalViewInfo(state.project, s, index, state.difficulty);
      if (!$(`show-${info.kind}`).checked) return;
      const color = C[info.kind];
      const g = handle(v.position, color, .065, {
        type: 'regional',
        index
      });
      g.userData.evaluationClass = info.kind;
      g.userData.measurementCurrent = info.current;
      g.rotation.y = v.yaw;
      cameraFrame(g, 0, v.pitch, color, isSelected({
        type: 'regional',
        index
      }) ? .65 : .34);
    });
  }
  attachTransform();
  $('selected-view').hidden = !selectedNode || !['uniform', 'regional'].includes(state.selection?.type);
  updateEvaluationUI();
  updateMotionStatus();
  syncActorModels();
  updateEmbodimentModel();
}
function setDroneBoundsVisible(visible) {
  $('show-drone-bounds').checked = !!visible;
  document.querySelectorAll('[data-drone-bounds-toggle]').forEach(input => { input.checked = !!visible; });
  updateEmbodimentModel();
}
function embodimentDimensionText(constraints) {
  return `Drone fit radius: ${constraints.body_radius_m.toFixed(3)} m · Collision radius: ${(constraints.body_radius_m + constraints.contact_margin_m).toFixed(3)} m (body + margin)`;
}
function updateEmbodimentModel() {
  if (!embodimentModel || !sceneDraft() || !embodimentNode || !camera) return;
  const showDrone = $('show-drone-model').checked, showBounds = $('show-drone-bounds').checked;
  const constraints = sceneDraft().constraints, radius = constraints.body_radius_m;
  const collisionRadius = radius + constraints.contact_margin_m;
  const cameraInside = camera.position.distanceTo(embodimentNode.position) < Math.max(.3, radius + .1);
  embodimentModel.update({node: embodimentNode, radius, pitch: sceneDraft().start_pose[4],
    modelsVisible: showDrone, volumesVisible: showBounds, cameraInside});
  for (const proxy of embodimentNode.userData.droneProxies || []) {
    proxy.visible = !cameraInside && (!showDrone || !embodimentModel.ready);
  }
  const bounds = embodimentNode.userData.droneBounds;
  bounds.visible = showBounds && !cameraInside;
  bounds.scale.setScalar(collisionRadius);
  bounds.userData.radiusM = collisionRadius;
  const readout = document.querySelector('[data-drone-size-readout]');
  const dimensions = embodimentDimensionText(constraints);
  if (readout && readout.textContent !== dimensions) readout.textContent = dimensions;
  const label = $('embodiment-model-status'), stats = embodimentModel.stats;
  label.classList.toggle('error', !!stats.error);
  const message = stats.error ? `Drone model unavailable: ${stats.error}. Collision sphere remains available.` : '';
  if (label.textContent !== message) label.textContent = message;
  label.hidden = !message;
}
function actorInstanceAppearanceKey() {
  const scene = sceneDraft(), current = profile();
  const fields = ['object_template', 'scale', 'asset', 'motion', 'uniform_scale', 'root_height', 'grounding'];
  const appearance = actor => Object.fromEntries(fields.filter(key => actor[key] !== undefined).map(key => [key, actor[key]]));
  return stableJSON({document: state.documentGeneration, scene: state.sceneId, difficulty: state.difficulty,
    habitat: scene?.config?.habitat,
    objects: (current?.distractors || []).map(appearance), humans: (current?.humans || []).map(appearance)});
}
function resolveActorInstances() {
  const key = actorInstanceAppearanceKey();
  if (actorInstancesKey === key && actorInstancesPromise) return actorInstancesPromise;
  actorInstancesController?.abort();
  const controller = new AbortController();
  actorInstancesController = controller;
  actorInstancesKey = key;
  actorInstancesPromise = api('/api/actor-instances', {project: clone(state.project), scene_id: state.sceneId,
    difficulty: state.difficulty}, {signal: controller.signal}).catch(error => {
      if (actorInstancesKey === key) { actorInstancesKey = null; actorInstancesPromise = null; }
      throw error;
    });
  return actorInstancesPromise;
}
function syncActorModels() {
  if (!actorModels || !sceneDraft()) return;
  actorModels.setSelected(selectedActor());
  const appearanceKey = actorInstanceAppearanceKey();
  actorModels.sync(actorNodes, {
    contextKey: `${state.documentGeneration}:${state.sceneId}:${state.difficulty}`,
    appearanceKey,
    visible: $('show-actor-models').checked && $('show-paths').checked
  }).then(() => { updateActorModelVisibility(); updateActorModelStatus(); }).catch(error => {
    if (appearanceKey !== actorInstanceAppearanceKey()) return;
    $('actor-model-status').textContent = `Actor models unavailable: ${error.message}. Editing volumes remain available.`;
    $('actor-model-status').classList.add('error');
    updateActorModelVisibility();
  });
  updateActorModelVisibility();
  updateActorModelStatus();
}
function updateActorModelVisibility() {
  const models = $('show-actor-models').checked && $('show-paths').checked;
  if (actorAppearanceGroup) actorAppearanceGroup.visible = models;
  for (const item of actorNodes) for (const proxy of item.node.userData.proxyMeshes || []) {
    proxy.visible = $('show-actor-volumes').checked || !models || !item.node.userData.modelReady;
  }
}
function updateActorModelStatus() {
  const label = $('actor-model-status');
  if (!label || !actorModels) return;
  const stats = actorModels.stats;
  const issues = (stats.entries || []).filter(entry => entry.error);
  label.classList.toggle('error', issues.length > 0);
  if (!$('show-paths').checked || !actorNodes.length) { label.textContent = ''; return; }
  if (!$('show-actor-models').checked) { label.textContent = 'Editing volumes · Models hidden'; return; }
  label.textContent = issues.length ? issues.map(entry => `${entry.name}: ${entry.error}`).join(' · ') :
    stats.ready < actorNodes.length ? `Loading original actor models · ${stats.ready} / ${actorNodes.length}` :
    `Original actor models · ${stats.ready} ready · Native dimensions${(stats.entries || []).some(entry => entry.gait) ? ' · Walking animation' : ''}`;
}
function motionFingerprint(scene = sceneDraft(), project = state.project) {
  const cached = project === state.project && state.motionKeys.get(scene?.id);
  if (cached && cached.revision === state.revision) return cached.value;
  const value = JSON.stringify({seed: project?.trajectory_seed ?? project?.seed, budget: project?.budget_seconds, config: scene?.config, profiles: scene?.difficulty_profiles});
  if (project === state.project) state.motionKeys.set(scene?.id, {revision: state.revision, value});
  return value;
}
function geometryActors() {
  const cached = state.motion.get(state.sceneId);
  if (!cached || cached.fingerprint !== motionFingerprint()) return [];
  return cached.actor_profiles?.[state.difficulty] || [];
}
function updateMotionStatus() {
  const errors = [...state.motionErrors.entries()].filter(([key]) => key.startsWith(`${state.sceneId}:${state.difficulty}:`));
  const actors = [...(profile()?.humans || []), ...(profile()?.distractors || [])];
  const needsRecorded = actors.some(actor => !['waypoint_patrol', 'circle'].includes(actor.trajectory?.type));
  const stale = state.motion.get(state.sceneId)?.fingerprint !== motionFingerprint();
  $('motion-status').textContent = errors.length || stale && needsRecorded ? `Motion unavailable for ${errors.length || 'recorded / seeded'} actor(s). Refresh motion to resolve original recorded or seeded paths.` : stale && profile()?.humans.some(actor => actor.trajectory?.type === 'waypoint_patrol') ? 'Editable paths update immediately. Refresh motion for exported human turn interpolation.' : needsRecorded ? 'Original recorded / seeded motion loaded.' : 'Live trajectory preview · authored positions and facing direction.';
  $('motion-status').classList.toggle('error', !!errors.length);
}
function drawActor(a, kind, index) {
  const color = C[kind],
    t = a.trajectory || {},
    selection = {
      type: 'actor',
      kind,
      index
    };
  let points = t.waypoints;
  if (t.type === 'circle') points = Array.from({length: 65}, (_, i) => [t.center[0] + Math.cos(i / 64 * Math.PI * 2) * t.radius, t.center[1], t.center[2] + Math.sin(i / 64 * Math.PI * 2) * t.radius]);
  if (!points) {
    const imported = geometryActors()?.find(v => v.kind === kind && v.index === index);
    points = imported?.waypoints;
  }
  if (points?.length) {
    const path = t.type === 'waypoint_patrol' && (t.mode ?? 'loop') === 'loop' ? [...points, points[0]] : points;
    addActorRoute(path, kind, index);
    if (t.type === 'waypoint_patrol') points.forEach((p, pointIndex) => {
      const g = handle(p, color, .07, {
        type: 'waypoint',
        kind,
        index,
        pointIndex
      });
    });
  }
  const [position, yaw, unavailable] = actorPose(a, kind, index, state.time);
  const g = new THREE.Group();
  g.position.fromArray(position);
  g.rotation.y = yaw;
  g.visible = !unavailable;
  g.userData.selection = selection;
  const visualFloorOffset = kind === 'human' ? humanVisualFloorOffset(a) : 0;
  const proxyMeshes = [];
  let body;
  if (kind === 'human') {
    const h = a.body_height ?? 1.8,
      r = Math.min(a.body_radius ?? .3, h * .4);
    body = new THREE.Mesh(new THREE.CapsuleGeometry(r, Math.max(.01, h - 2 * r), 5, 10), material(color, true));
    body.position.y = h / 2 + visualFloorOffset;
    const head = new THREE.Mesh(new THREE.SphereGeometry(Math.min(.16, r), 10, 8), material(color));
    head.position.y = h * .88 + visualFloorOffset;
    g.add(head);
    proxyMeshes.push(head);
  } else {
    const side = (a.object_diag_m ?? .6) * (a.scale ?? 1) / Math.sqrt(3);
    body = new THREE.Mesh(new THREE.BoxGeometry(side, side, side), material(color, true));
    body.userData.actorVolume = true;
    body.material.opacity = state.viewMode === 'scene' ? .18 : .5;
  }
  body.userData.selection = selection;
  if (actorIsSelected(kind, index)) body.material.color.set(C.selected);
  if (isSelected(selection)) {
    selectedNode = g;
  }
  g.add(body);
  proxyMeshes.push(body);
  g.userData.proxyMeshes = proxyMeshes;
  const arrow = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, kind === 'human' ? .1 + visualFloorOffset : 0, 0), Math.max(.65, (a.body_radius ?? .3) * 2), actorIsSelected(kind, index) ? C.selected : color, .18, .1);
  arrow.traverse(node => {
    if (!node.material) return;
    node.material.transparent = true;
    node.material.depthTest = false;
    node.material.depthWrite = false;
    node.material.toneMapped = false;
    node.renderOrder = actorIsSelected(kind, index) ? 950 : 920;
  });
  arrow.userData.actorTravelArrow = true;
  g.userData.travelArrow = arrow;
  g.add(arrow);
  if (!unavailable) pickables.push(body);
  editGroup.add(g);
  const item = {
    node: g,
    a,
    kind,
    index
  };
  actorNodes.push(item);
  updateActorTravelArrow(item);
}
function updateActorTravelArrow(item) {
  const arrow = item.node.userData.travelArrow;
  if (!arrow) return;
  const record = geometryActors()?.find(v => v.kind === item.kind && v.index === item.index);
  try {
    const direction = actorTravelDirection(item.a, item.kind, state.time, record);
    arrow.visible = !!direction;
    if (direction) {
      // The editing/model group owns native root yaw. Undo that parent yaw
      // for this child so its final world direction is the actual path tangent.
      arrow.setDirection(travelArrowDirection.fromArray(direction).applyAxisAngle(worldUp, -item.node.rotation.y));
    }
    delete arrow.userData.motionError;
  } catch (error) {
    arrow.visible = false;
    arrow.userData.motionError = error.message;
  }
}
function actorPose(a, kind, index, time) {
  const key = `${state.sceneId}:${state.difficulty}:${kind}:${index}`;
  const record = geometryActors()?.find(v => v.kind === kind && v.index === index);
  try {
    const result = motionActorPose(a, kind, time, record);
    state.motionErrors.delete(key);
    return result;
  } catch (error) {
    state.motionErrors.set(key, error.message);
    // Hidden proxy only: an unresolved recording is never presented as a
    // stationary actor or as a faithful motion preview.
    return [sceneDraft()?.start_pose.slice(0, 3) || [0, 0, 0], 0, true];
  }
}
function refreshActorRoute(kind, index) {
  const actor = getActor(kind, index), t = actor?.trajectory;
  const points = t?.type === 'circle' ? Array.from({length: 65}, (_, i) => [t.center[0] + Math.cos(i / 64 * Math.PI * 2) * t.radius, t.center[1], t.center[2] + Math.sin(i / 64 * Math.PI * 2) * t.radius]) : t?.waypoints;
  if (!points) return;
  const path = t.type === 'waypoint_patrol' && (t.mode ?? 'loop') === 'loop' ? [...points, points[0]] : points;
  for (const node of editGroup.children) {
    const route = node.userData.route, selection = node.userData.selection;
    if (route?.kind === kind && route.index === index) {
      node.geometry.dispose();
      node.geometry = node.isLine2 ? new LineGeometry().setPositions(path.flat()) :
        new THREE.BufferGeometry().setFromPoints(path.map(point => new THREE.Vector3(...point)));
    }
    if (selection?.type === 'waypoint' && selection.kind === kind && selection.index === index) node.position.fromArray(points[selection.pointIndex]);
  }
}
function shiftWaypointHandles(kind, index, insertedIndex) {
  for (const node of editGroup.children) {
    const selection = node.userData.selection;
    if (selection?.type === 'waypoint' && selection.kind === kind && selection.index === index && selection.pointIndex >= insertedIndex) selection.pointIndex++;
  }
}
function attachTransform() {
  if (!selectedNode || !['edit', 'heading'].includes(state.mode)) return;
  const kind = state.selection?.type;
  if (state.mode === 'heading' && !['start', 'regional'].includes(kind)) return;
  if (state.mode === 'edit' && kind === 'actor' && getActor(state.selection.kind, state.selection.index)?.trajectory?.type !== 'waypoint_patrol') return;
  suppressTransform = true;
  transform.setMode(state.mode === 'heading' ? 'rotate' : 'translate');
  transform.showX = state.mode !== 'heading';
  transform.showY = true;
  transform.showZ = state.mode !== 'heading';
  transform.setSpace('world');
  transform.attach(selectedNode);
  suppressTransform = false;
  dragActorPosition = null;
  dragActorWaypoint = null;
  dragWholePath = false;
}
function setMode(mode) {
  // Keep old automation entry points compatible with the unified tool.
  if (mode === 'select' || mode === 'move') mode = 'edit';
  if (!['edit', 'heading', 'place'].includes(mode)) return;
  clearNavigation();
  pausePlayback();
  state.mode = mode;
  moveNavigation?.setEnabled(true);
  if (orbit) {
    flushOrbitMotion(camera, orbit);
    orbit.mouseButtons.MIDDLE = THREE.MOUSE.PAN;
    orbit.enableZoom = false;
  }
  if (mode === 'edit' && state.selection?.type === 'actor' && getActor(state.selection.kind, state.selection.index)?.trajectory?.type !== 'waypoint_patrol') toast('Convert this route to editable waypoints before moving a path point.');
  for (const m of ['edit', 'heading', 'place']) $(`tool-${m}`).classList.toggle('active', mode === m);
  if (mode !== 'place') state.placing = null;
  const toolHint = mode === 'place' ? 'Click scene: place · Esc: Edit' : mode === 'heading' ? 'Click: select · Green ring: heading · Esc: Edit' : 'Click: select · Handle: move point · Shift+drag: whole path · Empty drag: orbit';
  $('mode-hint').textContent = `${toolHint} · WASD: move · Q/E: down/up · Right drag: look · Middle drag: pan · Wheel: fly · Shift: faster`;
  redrawScene();
  if (!document.querySelector('dialog[open]') && !document.activeElement?.closest('input, textarea, select, [contenteditable]:not([contenteditable=false])')) canvasHost.focus({preventScroll: true});
}
function cancelViewportGesture() {
  const gesture = pointerGesture, snapshot = dragStartSnapshot;
  const active = !!gesture || !!snapshot || !!moveNavigation?.looking;
  clearNavigation();
  if (snapshot) {
    // reset() only moves the Three.js handle. Restore authored structure too,
    // including a waypoint inserted while dragging the actor between keyframes.
    dragCancelled = true;
    state.project = snapshot.project;
    state.selection = snapshot.selection;
    state.dirty = JSON.stringify(state.project) !== state.history.saved;
    state.revision++;
    suppressTransform = true;
    try { transform.reset(); } finally { suppressTransform = false; }
  }
  if (gesture) {
    gesture.owner = 'cancelled';
    // Finish both controllers through their normal pointer-release handlers so
    // the still-held physical button cannot resume this cancelled gesture.
    try {
      renderer.domElement.dispatchEvent(new PointerEvent('pointerup', {
        pointerId: gesture.pointerId, pointerType: gesture.pointerType,
        button: gesture.button, buttons: 0, clientX: gesture.x, clientY: gesture.y
      }));
    } finally {
      if (snapshot && transform.dragging) transform.dragging = false;
      pointerGesture = null;
    }
  }
  if (snapshot && transform.dragging) transform.dragging = false;
  pointerGesture = null;
  if (snapshot) {
    renderDocumentState(); updateSummary(); renderInspector(); redrawScene();
    setTime(state.time); updateMotionStatus();
  }
  return active;
}
function pointerUp(event) {
  const gesture = pointerGesture;
  if (!gesture || gesture.pointerId !== event.pointerId || gesture.button !== event.button) return;
  pointerGesture = null;
  if (event.button !== 0 || gesture.owner !== 'click' || gesture.mode !== state.mode ||
      Math.hypot(event.clientX - gesture.x, event.clientY - gesture.y) > 5 || transform.dragging) return;
  const rect = renderer.domElement.getBoundingClientRect(),
    mouse = new THREE.Vector2((event.clientX - rect.left) / rect.width * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
  const ray = new THREE.Raycaster();
  ray.setFromCamera(mouse, camera);
  if (state.mode === 'place') {
    const surfaces = state.appearance.data?.scene_kind === 'mesh' ? appearanceGroup.children : geometryGroup.children;
    const hits = ray.intersectObjects(surfaces, true);
    let point = hits.find(h => h.object.isMesh)?.point;
    if (!point) {
      const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -floorY);
      point = ray.ray.intersectPlane(plane, new THREE.Vector3());
    }
    if (point) placeAt(point.toArray());
    return;
  }
  if (transform.axis) return;
  const hits = ray.intersectObjects([...pickables, ...(actorModels?.meshes || []), ...(embodimentModel?.meshes || [])], false).filter(hit => {
    for (let node = hit.object; node; node = node.parent) if (!node.visible) return false;
    return true;
  });
  // Selected-path nodes are drawn above other actors. Match that visual order
  // when overlapping handles are clicked, while leaving other actors selectable.
  const hit = hits.find(hit => {
    const s = hit.object.userData.selection;
    return s?.type === 'waypoint' && actorIsSelected(s.kind, s.index);
  }) || hits[0];
  if (hit) {
    const selection = hit.object.userData.selection;
    state.tab = selection.type === 'start' ? 'start' : ['regional', 'uniform'].includes(selection.type) ? 'evaluation' : 'actors';
    if (['uniform', 'regional'].includes(selection.type)) state.evaluationTab = selection.type === 'uniform' ? 'uniform' : 'regional';
    select(selection);
    if (selection.type === 'actor' && getActor(selection.kind, selection.index)?.trajectory?.type !== 'waypoint_patrol') toast('Convert the recorded route explicitly before moving the actor.');
  } else select(null);
}
function placeAt(point) {
  const s = sceneDraft();
  const target = state.placing || state.selection;
  if (!target) {
    toast('Select a start, waypoint or evaluation camera before placing.', true);
    return;
  }
  if (target.type === 'waypoint') {
    const a = getActor(target.kind, target.index);
    if (!a?.trajectory?.waypoints) {
      toast('Convert this trajectory to editable waypoints first.', true);
      return;
    }
    if (target.kind === 'object') point[1] = (state.placing ? a.trajectory.waypoints.at(-1) : a.trajectory.waypoints[target.pointIndex])[1];
    if (state.placing) {
      a.trajectory.waypoints.push(point);
      state.selection = {
        ...target,
        pointIndex: a.trajectory.waypoints.length - 1
      };
    } else {
      a.trajectory.waypoints[target.pointIndex] = point;
    }
  } else if (target.type === 'actor') {
    const actor = getActor(target.kind, target.index);
    if (actor?.trajectory?.type !== 'waypoint_patrol') {
      toast('Convert this route to editable waypoints before moving a path point.', true); return;
    }
    const [position] = actorPose(actor, target.kind, target.index, state.time);
    point[1] = position[1];
    const edit = moveActorWaypoint(actor, state.time, point);
    if (!edit.changed) return;
    state.selection = {type: 'waypoint', kind: target.kind, index: target.index, pointIndex: edit.pointIndex};
  } else if (target.type === 'start') {
    point[1] += state.startHeight ?? 1.3;
    s.start_pose.splice(0, 3, ...point);
    state.selection = {
      type: 'start'
    };
    setMode('edit');
  } else if (target.type === 'uniform') {
    point[1] += state.startHeight ?? 1.3;
    if (state.placing) {
      s.evaluation.uniform.points.push(point);
      s.evaluation.uniform.count = s.evaluation.uniform.points.length;
      state.selection = {
        type: 'uniform',
        index: s.evaluation.uniform.points.length - 1
      };
    } else s.evaluation.uniform.points[target.index] = point;
  } else if (target.type === 'regional') {
    point[1] += state.startHeight ?? 1.3;
    if (state.placing) {
      s.evaluation.regional.views.push({
        position: point,
        yaw: s.start_pose[3],
        pitch: 0,
        stratum: 'level'
      });
      state.selection = {
        type: 'regional',
        index: s.evaluation.regional.views.length - 1
      };
    } else s.evaluation.regional.views[target.index].position = point;
  } else {
    toast('Select a route waypoint before placing it.', true);
    return;
  }
  changed();
  renderInspector();
}
function setTime(value) {
  if (transform?.dragging) value = state.time;
  state.time = Math.max(0, Math.min(Number(value) || 0, state.project?.budget_seconds ?? 300));
  $('time-slider').value = String(state.time);
  $('time-number').value = state.time.toFixed(2);
  for (const item of actorNodes) {
    const [p, yaw, unavailable] = actorPose(item.a, item.kind, item.index, state.time);
    item.node.visible = !unavailable;
    if (!(transform?.dragging && item.node === selectedNode)) item.node.position.fromArray(p);
    item.node.rotation.y = yaw;
    updateActorTravelArrow(item);
  }
  const selection = state.selection, readout = document.querySelector('.actor-position-readout');
  if (readout && selection?.kind) {
    const actor = getActor(selection.kind, selection.index);
    if (actor) {
      const [position, , unavailable] = actorPose(actor, selection.kind, selection.index, state.time);
      readout.textContent = unavailable ? 'Motion unavailable. Refresh motion to resolve this trajectory.' : `At t=${state.time.toFixed(2)} s: ${position.map(value => Number(value).toFixed(2)).join(' · ')} m`;
    }
  }
  updateMotionStatus();
  $('play-time').textContent = state.playing ? 'Ⅱ' : '▶';
  $('play-time').setAttribute('aria-label', state.playing ? 'Pause trajectory preview' : 'Play trajectory preview');

  updatePairedPreviewCaption();
}
function previewStep(direction) {
  pausePlayback();
  setTime(state.time + direction / 30);
}
function startPlayback() {
  if (transform?.dragging) return;
  if (state.time >= state.project.budget_seconds) setTime(0);
  state.playing = true;
  lastFrame = performance.now();
  setTime(state.time);
}
function animate(now = performance.now()) {
  requestAnimationFrame(animate);
  const dt = Math.min((now - lastFrame) / 1000, .1);
  lastFrame = now;
  if (state.playing && state.project) {
    const start = 0, end = state.project.budget_seconds;
    let next = state.time + dt * state.playbackSpeed;
    if (next >= end) {
      if (state.loop) next = start + (next - start) % (end - start);
      else { next = end; pausePlayback(); }
    }
    setTime(next);
  }
  if (!moveNavigation?.looking && !transform?.dragging) orbit?.update();
  navigateViewport(dt);
  updateGaussianCutaway();
  updateCameraGlyphs();
  updateEmbodimentModel();
  actorModels?.update(state.time, item => geometryActors()?.find(record => record.kind === item.kind && record.index === item.index));
  if (renderer) renderer.render(scene3D, camera);
}
function updateCameraGlyphs() {
  if (!editGroup || !camera) return;
  for (const node of editGroup.children) if (node.userData.hideNearDistance) {
    node.visible = !node.userData.evaluationFiltered && camera.position.distanceTo(node.position) >= node.userData.hideNearDistance;
  }
  if (transform?.object) transform.getHelper().visible = transform.object.visible;
}
function setMeshShading(mode = state.meshShading) {
  state.meshShading = mode;
  appearanceGroup.traverse(node => {
    if (!node.isMesh || node.userData.sceneSplats || !node.material) return;
    const originals = Array.isArray(node.material) ? node.material : [node.material];
    const selected = originals.map(material => {
      let pair = materialVariants.get(material);
      if (!pair) {
        // Scanned scene textures contain baked illumination. Texture view keeps
        // their source color/map without adding a fictitious studio light or
        // the glTF default metallic response. Lit view retains source PBR.
        const texture = new THREE.MeshBasicMaterial({name: `${material.name || 'scene'} · texture view`, color: material.color?.clone() || 0xffffff, map: material.map, alphaMap: material.alphaMap, alphaTest: material.alphaTest, opacity: material.opacity, transparent: material.transparent, side: material.side, vertexColors: material.vertexColors, depthTest: material.depthTest, depthWrite: material.depthWrite});
        pair = {texture, lit: material};
        materialVariants.set(texture, pair);
        materialVariants.set(material, pair);
      }
      return mode === 'lit' ? pair.lit : pair.texture;
    });
    node.material = Array.isArray(node.material) ? selected : selected[0];
  });
}
function appearanceKey() {
  const draft = sceneDraft();
  return draft ? `${state.documentGeneration}:${draft.id}:${JSON.stringify(draft.config?.habitat || {})}` : null;
}
function gaussianView() {
  if (state.appearance.key !== appearanceKey() || state.appearance.data?.scene_kind !== 'gaussian') return null;
  const key = appearanceKey();
  if (!state.gaussianViews.has(key)) {
    const frame = state.appearance.data.editing_frame;
    const qualified = frame?.status === 'ready';
    const start = sceneDraft().start_pose;
    state.gaussianViews.set(key, {enabled: false, roofHeight: 1.9,
      floorY: qualified ? frame.floor_y : floorY,
      boundsXZ: qualified ? clone(frame.bounds_xz) : [[start[0] - 6, start[2] - 6], [start[0] + 6, start[2] + 6]],
      cropEnabled: true, sideEnabled: false, sideFace: 'auto', sideDepth: .8,
      frameSource: qualified ? 'Measured floor and navigation bounds' : 'Manual floor and view bounds; adjust below',
      frameError: qualified ? null : frame?.error});
  }
  return state.gaussianViews.get(key);
}
function gaussianSideDepthLimit(view) {
  return Math.max(.01, Math.min(view.boundsXZ[1][0] - view.boundsXZ[0][0], view.boundsXZ[1][1] - view.boundsXZ[0][1]) - .01);
}
function syncGaussianInteriorUI() {
  const view = gaussianView(), button = $('interior-view');
  button.hidden = !view;
  button.disabled = !view || state.appearance.status !== 'ready' || !gaussianCutaway;
  button.classList.toggle('active', !!view?.enabled);
  $('interior-controls').hidden = !view?.enabled;
  if (!view) return;
  view.sideDepth = Math.min(view.sideDepth, gaussianSideDepthLimit(view));
  for (const id of ['interior-cut-height', 'interior-cut-height-number']) $(id).value = view.roofHeight;
  $('interior-side').checked = view.sideEnabled;
  $('interior-depth').value = view.sideDepth;
  $('interior-depth').max = gaussianSideDepthLimit(view);
  $('interior-face').value = view.sideFace;
  $('interior-crop').checked = view.cropEnabled;
  $('interior-floor').value = view.floorY;
  for (const [id, row, axis] of [['interior-xmin', 0, 0], ['interior-xmax', 1, 0], ['interior-zmin', 0, 1], ['interior-zmax', 1, 1]]) {
    $(id).value = view.boundsXZ[row][axis];
  }
  $('interior-frame-status').textContent = `${view.frameSource}. Scene background only; actors and paths stay visible. Simulator previews use the full scene.`;
  $('interior-frame-status').title = view.frameError || '';
}
function setGaussianInterior(enabled, {fit = false} = {}) {
  const view = gaussianView();
  if (!view) return false;
  view.enabled = !!enabled;
  if (view.enabled) state.viewMode = 'scene';
  syncGaussianInteriorUI();
  updateGaussianCutaway();
  updateViewMode();
  if (fit && view.enabled) fitView();
  return true;
}
function updateGaussianCutaway() {
  const view = gaussianView();
  if (!gaussianCutaway || !view) return;
  gaussianCutaway.update({enabled: view.enabled, floorY: view.floorY, roofY: view.floorY + view.roofHeight,
    boundsXZ: view.boundsXZ, cropEnabled: view.cropEnabled,
    sideEnabled: view.sideEnabled, sideFace: view.sideFace, sideDepth: view.sideDepth,
    cameraPosition: camera.position.toArray(), target: orbit.target.toArray()});
}
function editGaussianView(write) {
  const view = gaussianView();
  if (!view) return;
  const previous = clone(view);
  try {
    write(view);
    const bounds = view.boundsXZ;
    if (![view.roofHeight, view.floorY, view.sideDepth, ...bounds.flat()].every(Number.isFinite) ||
        view.roofHeight < .2 || view.roofHeight > 10 || view.sideDepth <= 0 ||
        bounds[1][0] - bounds[0][0] < .05 || bounds[1][1] - bounds[0][1] < .05) {
      throw new Error('Choose finite view bounds, a 0.2–10 m cut height, and a positive section depth.');
    }
    view.sideDepth = Math.min(view.sideDepth, gaussianSideDepthLimit(view));
    updateGaussianCutaway();
  } catch (error) {
    Object.assign(view, previous);
    toast(error.message, true);
  }
  syncGaussianInteriorUI();
}
function resetAppearance() {
  appearanceGeneration++;
  appearanceController?.abort();
  appearanceController = null;
  appearancePromise = null;
  gaussianCutaway?.dispose();
  gaussianCutaway = null;
  clearGroup(appearanceGroup);
  state.appearance = {key: null, status: 'idle', data: null, error: null, bounds: null, loaded: 0, total: 0};
  if (sparkRenderer) sparkRenderer.visible = false;
  updateAppearanceStatus();
}
function formatBytes(bytes) {
  return bytes > 1024 * 1024 ? `${(bytes / (1024 * 1024)).toFixed(1)} MB` : `${(bytes / 1024).toFixed(0)} KB`;
}
function updateAppearanceStatus() {
  const a = state.appearance, label = $('appearance-status');
  label.dataset.status = a.status;
  const kind = a.data?.scene_kind === 'gaussian' ? '3DGS' : 'Mesh';
  $('mesh-shading-control').hidden = a.data?.scene_kind !== 'mesh';
  const progress = a.loaded ? ` · ${formatBytes(a.loaded)}${a.total ? ` / ${formatBytes(a.total)}` : ''}` : a.data?.bytes ? ` · ${formatBytes(a.data.bytes)}` : '';
  label.classList.toggle('partial', a.data?.assembly_complete === false);
  label.textContent = a.status === 'ready' ? `${kind} · Original scene${a.data?.instances?.length ? ` · ${a.data.instances.length} objects` : ''}${a.data?.assembly_complete === false ? ' · Partial assembly (details)' : ''}` : a.status === 'loading' ? `Loading ${a.data ? kind : 'original scene'}${progress}…` : a.status === 'error' ? 'Scene unavailable · Click Scene to retry' : 'Original scene';
  label.title = a.status === 'error' ? a.error : [a.data?.path || a.data?.source?.resolved_path || '', ...(a.data?.diagnostics || [])].join('\n');
  if (a.status === 'error') {
    $('viewport-notice').hidden = false;
    $('viewport-notice').textContent = `Could not load the original scene: ${a.error}. Editing handles remain available. Click Scene to retry.`;
  } else $('viewport-notice').hidden = true;
  syncGaussianInteriorUI();
}
function updateViewMode() {
  const navigation = state.viewMode === 'navigation';
  $('load-visual').classList.toggle('active', !navigation && !gaussianView()?.enabled);
  $('navigation-view').classList.toggle('active', navigation);
  $('show-geometry').checked = navigation;
  geometryGroup.visible = navigation;
  grid.visible = navigation;
  appearanceGroup.visible = true;
  editGroup.traverse(node => { if (node.userData.actorVolume) node.material.opacity = navigation ? .5 : .18; });
}
function setViewMode(mode) {
  state.viewMode = mode;
  updateViewMode();
  if (mode === 'scene' && state.appearance.status !== 'ready') loadAppearance();
}
function startView() {
  setGaussianInterior(false);
  viewFromPose(sceneDraft()?.start_pose);
}
function viewFromPose(pose) {
  clearNavigation();
  if (!pose) return;
  flushOrbitMotion(camera, orbit);
  camera.position.fromArray(pose.slice(0, 3));
  const direction = forward(pose[3], pose[4]);
  orbit.target.copy(camera.position).addScaledVector(direction, 2);
  camera.near = .02;
  const habitat = sceneDraft().config?.habitat || {};
  camera.fov = 2 * Math.atan(Math.tan((habitat.hfov || 75) * Math.PI / 360) / camera.aspect) * DEG;
  camera.updateProjectionMatrix();
  orbit.update();
}
function applyAssetTransform(object, transform, worldMatrix) {
  if (worldMatrix) {
    object.matrix.fromArray(worldMatrix.flat()).transpose();
    object.matrixAutoUpdate = false;
    object.updateMatrixWorld(true);
    return;
  }
  if (!transform) return;
  if (transform.position) object.position.fromArray(transform.position);
  if (transform.quaternion_xyzw) object.quaternion.fromArray(transform.quaternion_xyzw);
  if (transform.scale) object.scale.fromArray(transform.scale);
  object.updateMatrixWorld(true);
}
async function fetchAppearanceBytes(url, signal, onProgress) {
  const response = await fetch(url, {signal});
  if (!response.ok) throw new Error(`Scene asset returned HTTP ${response.status}`);
  const total = Number(response.headers.get('Content-Length')) || 0;
  if (!response.body) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader(), chunks = [];
  // Known local asset lengths avoid retaining another full array of chunks for
  // 350–400 MB Gaussian files. Unknown lengths retain the ordinary fallback.
  let bytes = total ? new Uint8Array(total) : null;
  let loaded = 0, lastProgress = 0;
  for (;;) {
    const {done, value} = await reader.read();
    if (done) break;
    if (bytes && loaded + value.byteLength <= bytes.length) bytes.set(value, loaded);
    else {
      if (bytes) { chunks.push(bytes.subarray(0, loaded)); bytes = null; }
      chunks.push(value);
    }
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastProgress > 100) { onProgress?.(loaded, total); lastProgress = now; }
  }
  onProgress?.(loaded, total);
  if (bytes) return loaded === bytes.length ? bytes : bytes.subarray(0, loaded);
  bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.byteLength; }
  return bytes;
}
function gltfResourceManager(metadata) {
  const manager = new THREE.LoadingManager();
  const resources = metadata.resource_assets || {};
  manager.setURLModifier(url => {
    for (const [uri, key] of Object.entries(resources)) if (url === uri || url.endsWith(`/${uri}`)) return metadata[key];
    return url;
  });
  return manager;
}
async function loadAppearance({force = false} = {}) {
  const key = appearanceKey();
  if (!key) return;
  if (!force && key === state.appearance.key && state.appearance.status === 'ready') return;
  if (!force && key === state.appearance.key && appearancePromise) return appearancePromise;
  resetAppearance();
  const generation = appearanceGeneration;
  const controller = appearanceController = new AbortController();
  const current = () => generation === appearanceGeneration && key === appearanceKey();
  state.appearance.key = key;
  state.appearance.status = 'loading';
  updateAppearanceStatus();
  appearancePromise = (async () => {
    let pendingRoot = new THREE.Group();
    try {
      const metadata = await api('/api/scene-assets', {project: state.project, scene_id: state.sceneId});
      if (!current()) return;
      state.appearance.data = metadata;
      updateAppearanceStatus();
      const progress = (loaded, total) => {
        if (!current()) return;
        state.appearance.loaded = loaded;
        state.appearance.total = total;
        updateAppearanceStatus();
      };
      const cache = new Map();
      const loadMesh = async (url, fileType, resourceAssets = metadata.resource_assets || {}) => {
        if (cache.has(url)) return (await cache.get(url)).clone(true);
        const promise = (async () => {
          const bytes = await fetchAppearanceBytes(url, controller.signal, progress);
          if (!current()) throw new DOMException('Scene changed', 'AbortError');
          if (fileType === 'ply') {
            const geometry = new PLYLoader().parse(bytes.buffer);
            geometry.computeVertexNormals();
            return new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({color: geometry.hasAttribute('color') ? 0xffffff : 0xb8c5bf, vertexColors: geometry.hasAttribute('color'), roughness: 1, side: THREE.DoubleSide}));
          }
          const gltf = await createGLTFLoader(gltfResourceManager({...metadata, resource_assets: resourceAssets})).parseAsync(bytes.buffer, new URL('.', new URL(url, location.href)).href);
          return gltf.scene;
        })();
        cache.set(url, promise);
        return promise;
      };
      const stage = new THREE.Group();
      pendingRoot.add(stage);
      applyAssetTransform(stage, metadata.transform, metadata.world_from_asset);
      if (metadata.scene_kind === 'gaussian') {
        const [{SplatMesh, SparkRenderer, dyno}, {GaussianCutaway}] = await Promise.all([
          import('@sparkjsdev/spark'), import('./gaussian_cutaway.js')
        ]);
        if (!current()) return;
        if (!sparkRenderer) {
          sparkRenderer = new SparkRenderer({renderer, maxStdDev: 2.5});
          scene3D.add(sparkRenderer);
        }
        sparkRenderer.visible = true;
        // An in-flight Spark decode cannot be interrupted safely. Wait for it
        // before admitting another large asset, while old downloads abort.
        await appearanceDecode;
        if (!current()) return;
        const bytes = await fetchAppearanceBytes(metadata.scene_url, controller.signal, progress);
        if (!current()) return;
        gaussianCutaway = new GaussianCutaway({dyno});
        const splats = new SplatMesh({fileBytes: bytes, fileType: metadata.file_type || 'ply',
          covSplats: false, worldModifier: gaussianCutaway.modifier});
        gaussianCutaway.attach(splats);
        splats.userData.sceneSplats = true;
        stage.add(splats);
        appearanceDecode = splats.initialized.catch(() => {});
        await splats.initialized;
        if (!current()) return;
        pendingRoot.updateMatrixWorld(true);
        state.appearance.bounds = splats.getBoundingBox().clone().applyMatrix4(splats.matrixWorld);
        updateGaussianCutaway();
      } else {
        stage.add(await loadMesh(metadata.scene_url, metadata.file_type));
        for (const instance of metadata.instances || []) {
          if (!current()) return;
          const group = new THREE.Group();
          pendingRoot.add(group);
          applyAssetTransform(group, instance.transform, instance.world_from_asset);
          const content = new THREE.Group();
          group.add(content);
          applyAssetTransform(content, instance.content_transform);
          content.add(await loadMesh(metadata[instance.asset_key], instance.file_type, instance.resource_assets || {}));
        }
        pendingRoot.updateMatrixWorld(true);
        state.appearance.bounds = new THREE.Box3().setFromObject(pendingRoot);
      }
      if (!current()) return;
      appearanceGroup.add(pendingRoot);
      if (metadata.scene_kind === 'mesh') setMeshShading();
      pendingRoot = null;
      state.appearance.status = 'ready';
      updateAppearanceStatus();
      updateViewMode();
    } catch (error) {
      if (!current() || error.name === 'AbortError') return;
      state.appearance.status = 'error';
      state.appearance.error = error.message;
      if (sparkRenderer) sparkRenderer.visible = false;
      updateAppearanceStatus();
    } finally {
      if (pendingRoot) disposeObject(pendingRoot);
      if (current()) { appearancePromise = null; appearanceController = null; }
    }
  })();
  return appearancePromise;
}
const basename = path => String(path || '').replace(/\/+$/, '').split('/').pop() || '';
const parentPath = path => String(path || '').replace(/\/+$/, '').replace(/\/[^/]*$/, '') || '/';
const joinPath = (directory, name) => `${directory.replace(/\/+$/, '')}/${name}`;
function fileError(message = '') {
  $('file-error').textContent = message;
  $('file-error').hidden = !message;
}
async function browseFiles(path) {
  const request = ++state.fileDialog.request;
  fileError();
  $('file-list-note').textContent = 'Loading folder…';
  try {
    const listing = await api(`/api/files${path ? `?path=${encodeURIComponent(path)}` : ''}`);
    if (request !== state.fileDialog.request) return;
    state.fileDialog.directory = listing.path;
    state.fileDialog.parent = listing.parent;
    state.fileDialog.roots = listing.roots || [];
    $('file-folder').value = listing.path;
    $('file-parent').disabled = !listing.parent || listing.parent === listing.path;
    if (state.fileDialog.mode === 'save-as') $('file-target').value = joinPath(listing.path, basename($('file-target').value) || 'project.yaml');
    $('file-list').replaceChildren();
    const roots = $('file-roots');
    roots.replaceChildren();
    for (const root of listing.roots || []) roots.append(button(root.name, () => browseFiles(root.path)));
    for (const entry of listing.entries || []) {
      const item = el('button', {
        class: 'file-entry',
        role: 'listitem',
        'data-path': entry.path,
        'data-directory': String(entry.directory),
        onclick: () => {
          if (entry.directory) {
            const filename = basename($('file-target').value);
            $('file-target').value = state.fileDialog.mode === 'save-as' ? joinPath(entry.path, filename || 'project.yaml') : entry.path;
            browseFiles(entry.path);
          } else {
            $('file-target').value = entry.path;
            document.querySelectorAll('.file-entry').forEach(node => node.classList.toggle('active', node === item));
            fileError();
          }
        },
        ondblclick: () => {
          if (!entry.directory && state.fileDialog.mode === 'open') submitFileDialog();
        }
      }, el('span', {class: 'file-entry-kind', text: entry.directory ? 'Folder' : 'Config'}), el('span', {text: entry.name}));
      $('file-list').append(item);
    }
    if (!listing.entries?.length) $('file-list').append(el('p', {class: 'empty-state', text: 'No folders or configuration files here.'}));
    $('file-list-note').textContent = listing.truncated ? 'Showing the first 500 entries. Enter a full path to open another file.' : 'YAML and JSON configurations · folders open with one click';
    return listing;
  } catch (error) {
    if (request !== state.fileDialog.request) return;
    $('file-list-note').textContent = '';
    fileError(error.message);
  }
}
async function openFileDialog(mode = 'open') {
  if (state.fileBusy || !state.project) return;
  state.fileDialog.mode = mode;
  fileError();
  const saveAs = mode === 'save-as';
  const current = state.document?.path || state.document?.source_path;
  const imported = state.document?.writable === false;
  const workspaceRoot = state.fileDialog.roots.find(root => root.name === 'Workspace')?.path;
  const filename = current && state.document?.writable !== false ? `${basename(current).replace(/\.(yaml|yml|json)$/i, '')}-copy.yaml` : `${String(state.project.name || 'project').replace(/[^A-Za-z0-9_.-]/g, '_')}.yaml`;
  $('file-dialog-title').textContent = saveAs ? 'Save configuration as' : 'Open configuration';
  $('file-dialog-description').textContent = saveAs ? 'Create an editable project file and continue editing it. Choose a new filename; existing files are preserved.' : 'Open an editor project, campaign bundle or simulator configuration. Imported campaign and simulator files become editable copies.';
  $('confirm-file').textContent = saveAs ? 'Save as' : 'Open';
  $('file-target').value = saveAs ? current && !imported ? joinPath(parentPath(current), filename) : filename : '';
  $('file-dialog').showModal();
  let listing = await browseFiles(saveAs && imported ? workspaceRoot : current ? parentPath(current) : undefined);
  if (saveAs && imported && listing) {
    const root = listing.roots?.find(root => root.name === 'Workspace')?.path;
    if (root && listing.path !== root) listing = await browseFiles(root);
  }
  if (saveAs && listing && !$('file-target').value.startsWith('/')) $('file-target').value = joinPath(listing.path, filename);
  $('file-target').focus();
}
function discardAllowed(action) {
  return !state.dirty || confirm(`Discard unsaved edits and ${action}?`);
}
async function openProject(path) {
  if (state.fileBusy || !path?.trim() || !discardAllowed('open another configuration')) return false;
  state.fileBusy = true;
  state.fileSwitching = true;
  renderDocumentState();
  fileError();
  try {
    const result = await api('/api/project/open', {path: path.trim()});
    const aligned = replaceProject(result);
    $('file-dialog').close();
    toast(aligned ? `Configuration opened; aligned ${aligned} missing human facing offset(s). Save to keep, or Undo to restore.` :
      state.document?.writable === false ? 'Configuration imported. Use Save as to keep an editable project.' : 'Configuration opened. Save updates this file.');
    setActivity('Configuration opened', state.document?.source_path || state.document?.path || path);
    return true;
  } catch (error) {
    fileError(`Open failed: ${error.message}`);
    toast(`Open failed: ${error.message}`, true);
    return false;
  } finally {
    state.fileBusy = false;
    state.fileSwitching = false;
    renderDocumentState();
  }
}
async function saveDocument(path) {
  if (state.fileBusy || !state.project) return false;
  const snapshot = clone(state.project), revision = state.revision, generation = state.documentGeneration;
  state.fileBusy = true;
  renderDocumentState();
  fileError();
  try {
    const result = await api(path ? '/api/project/save-as' : '/api/project', {
      project: snapshot,
      ...(path ? {path: path.trim()} : {revision: state.document?.revision})
    });
    if (generation !== state.documentGeneration) return false;
    state.document = result.document || state.document;
    state.history.saved = JSON.stringify(snapshot);
    state.dirty = JSON.stringify(state.project) !== state.history.saved;
    if (state.revision === revision) saved();else renderDocumentState();
    $('file-dialog').close();
    toast(state.revision === revision ? path ? 'Configuration saved as a new file.' : 'Configuration saved.' : 'Snapshot saved. Newer edits still need saving.');
    return true;
  } catch (error) {
    fileError(`Save failed: ${error.message}`);
    toast(`Save failed: ${error.message}`, true);
    return false;
  } finally {
    state.fileBusy = false;
    renderDocumentState();
  }
}
async function saveProject() {
  if (state.document?.writable === false) return openFileDialog('save-as');
  return saveDocument();
}
async function saveProjectAs(path) {
  if (!path?.trim()) return openFileDialog('save-as');
  return saveDocument(path);
}
async function reloadProject() {
  if (state.fileBusy || !discardAllowed('reload this configuration')) return false;
  const revision = state.revision;
  state.fileBusy = true;
  state.fileSwitching = true;
  renderDocumentState();
  try {
    const result = await api('/api/project');
    if (state.revision !== revision && !discardAllowed('reload this configuration')) return false;
    const aligned = replaceProject(result);
    toast(aligned ? `Configuration reloaded; aligned ${aligned} missing human facing offset(s). Save to keep, or Undo to restore.` : 'Configuration reloaded.');
    return true;
  } catch (error) {
    toast(`Reload failed: ${error.message}`, true);
    return false;
  } finally {
    state.fileBusy = false;
    state.fileSwitching = false;
    renderDocumentState();
  }
}
async function submitFileDialog() {
  const path = $('file-target').value.trim();
  if (!path) {
    fileError('Enter a configuration path or choose a file.');
    $('file-target').focus();
    return;
  }
  if (state.fileDialog.mode === 'save-as') return saveProjectAs(path);
  return openProject(path);
}
async function exportProject(exportName) {
  const name = typeof exportName === 'string' ? exportName : state.project.name;
  const button = $('export-project');
  button.disabled = true;
  try {
    const result = await api('/api/export', {
      project: state.project,
      name
    });
    $('export-options-dialog').close();
    $('export-path').textContent = result.path;
    $('export-details').textContent = typeof result.manifest === 'object' ? `${state.project.scenes.filter(s => s.enabled).length} selected scenes · 4 conditions · ${state.project.methods.length} methods. See the bundle manifest for hashes and paths.` : String(result.manifest || '');
    $('export-dialog').showModal();
    setActivity('Campaign exported', result.path);
  } catch (error) {
    toast(`Export failed: ${error.message}`, true);
    setActivity('Export failed', error.message, 'error');
  } finally {
    button.disabled = false;
  }
}
function bindEvents() {
  $('scene-filter').addEventListener('input', renderScenes);
  $('project-name').addEventListener('change', e => {
    state.project.name = e.target.value;
    changed(false);
  });
  for (const [id, key] of [['budget', 'budget_seconds'], ['seed', 'seed'], ['trajectory-seed', 'trajectory_seed']]) $(id).addEventListener('change', e => {
    const n = Number(e.target.value);
    if (!Number.isFinite(n) || n < 0 || key === 'budget_seconds' && n === 0) {
      toast('Enter a valid nonnegative number.', true);
      return;
    }
    state.project[key] = n;
    changed(false);
  });
  $('methods').addEventListener('change', e => {
    state.project.methods = e.target.value.split(/[\n,]+/).map(v => v.trim()).filter(Boolean);
    changed(false);
  });
  document.querySelectorAll('[data-difficulty]').forEach(n => n.addEventListener('click', () => selectDifficulty(n.dataset.difficulty)));
  document.querySelectorAll('[data-tab]').forEach(n => n.addEventListener('click', () => {
    state.tab = n.dataset.tab;
    renderInspector();
  }));
  $('save-project').addEventListener('click', saveProject);
  $('open-project').addEventListener('click', () => openFileDialog('open'));
  $('save-project-as').addEventListener('click', () => openFileDialog('save-as'));
  $('file-go').addEventListener('click', () => browseFiles($('file-folder').value.trim()));
  $('file-parent').addEventListener('click', () => browseFiles(state.fileDialog.parent));
  $('file-folder').addEventListener('keydown', event => {
    if (event.key === 'Enter') {
      event.preventDefault();
      browseFiles($('file-folder').value.trim());
    }
  });
  $('file-target').addEventListener('keydown', event => {
    if (event.key === 'Enter') {
      event.preventDefault();
      submitFileDialog();
    }
  });
  $('file-target').addEventListener('input', () => fileError());
  $('confirm-file').addEventListener('click', submitFileDialog);
  $('file-dialog').addEventListener('cancel', event => {
    if (state.fileBusy) event.preventDefault();
  });
  $('export-project').addEventListener('click', () => {
    $('export-name').value = state.project.name;
    $('export-options-dialog').showModal();
  });
  $('confirm-export').addEventListener('click', () => exportProject($('export-name').value));
  $('reload-project').addEventListener('click', reloadProject);
  $('load-geometry').addEventListener('click', () => {
    if (state.geometryJobs.has(state.sceneId)) {
      toast('Geometry is already in the serial job queue.');
      return;
    }
    runJob('geometry');
  });
  $('refresh-motion').addEventListener('click', () => { pausePlayback(); runJob('motion'); });
  $('load-visual').addEventListener('click', () => { setGaussianInterior(false); setViewMode('scene'); });
  $('interior-view').addEventListener('click', () => setGaussianInterior(!gaussianView()?.enabled, {fit: true}));
  for (const id of ['interior-cut-height', 'interior-cut-height-number']) {
    $(id).addEventListener(id === 'interior-cut-height' ? 'input' : 'change', event => {
      editGaussianView(view => { view.roofHeight = Number(event.target.value); });
    });
  }
  $('interior-side').addEventListener('change', event => editGaussianView(view => { view.sideEnabled = event.target.checked; }));
  $('interior-depth').addEventListener('change', event => editGaussianView(view => { view.sideDepth = Number(event.target.value); }));
  $('interior-face').addEventListener('change', event => editGaussianView(view => { view.sideFace = event.target.value; }));
  $('interior-crop').addEventListener('change', event => editGaussianView(view => { view.cropEnabled = event.target.checked; }));
  $('interior-floor').addEventListener('change', event => editGaussianView(view => { view.floorY = Number(event.target.value); }));
  for (const [id, row, axis] of [['interior-xmin', 0, 0], ['interior-xmax', 1, 0], ['interior-zmin', 0, 1], ['interior-zmax', 1, 1]]) {
    $(id).addEventListener('change', event => editGaussianView(view => { view.boundsXZ[row][axis] = Number(event.target.value); }));
  }
  $('interior-reset').addEventListener('click', () => {
    const enabled = gaussianView()?.enabled;
    state.gaussianViews.delete(appearanceKey());
    setGaussianInterior(enabled, {fit: true});
  });
  $('navigation-view').addEventListener('click', () => setViewMode('navigation'));
  $('mesh-shading').addEventListener('change', event => setMeshShading(event.target.value));
  $('start-view').addEventListener('click', startView);
  $('selected-view').addEventListener('click', () => viewFromPose(currentCameraPose()));
  $('fit-view').addEventListener('click', fitView);
  $('top-view').addEventListener('click', () => {
    clearNavigation();
    flushOrbitMotion(camera, orbit);
    const distance = Math.max(camera.position.distanceTo(orbit.target), 5);
    camera.position.copy(orbit.target).add(new THREE.Vector3(0, distance, .0001));
    orbit.update();
  });
  for (const m of ['edit', 'heading', 'place']) $(`tool-${m}`).addEventListener('click', () => setMode(m));
  $('show-evaluation').addEventListener('change', event => setEvaluationVisible(event.target.checked));
  $('show-actor-models').addEventListener('change', () => {
    if ($('show-actor-models').checked && actorModels?.stats.errors) {
      actorInstancesKey = null; actorInstancesPromise = null;
      actorModels.clear();
    }
    syncActorModels();
  });
  $('show-actor-volumes').addEventListener('change', updateActorModelVisibility);
  $('show-drone-bounds').addEventListener('change', event => setDroneBoundsVisible(event.target.checked));
  $('show-drone-model').addEventListener('change', () => {
    if ($('show-drone-model').checked && !embodimentModel?.ready) embodimentModel?.load().catch(() => updateEmbodimentModel());
    updateEmbodimentModel();
  });
  $('generate-regional').addEventListener('click', generateRegional);
  for (const id of ['show-geometry', 'show-paths', 'show-uniform', 'show-regional', 'show-severe', 'show-clean', 'show-other']) $(id).addEventListener('change', () => {
    if (id === 'show-geometry') setViewMode($('show-geometry').checked ? 'navigation' : 'scene');
    redrawScene();
  });
  $('time-slider').addEventListener('input', e => { pausePlayback(); setTime(e.target.value); });
  $('time-number').addEventListener('change', e => { pausePlayback(); setTime(e.target.value); });
  $('play-time').addEventListener('click', () => state.playing ? pausePlayback() : startPlayback());
  $('restart-time').addEventListener('click', () => { pausePlayback(); setTime(0); });
  $('step-back-time').addEventListener('click', () => previewStep(-1));
  $('step-forward-time').addEventListener('click', () => previewStep(1));
  $('playback-speed').addEventListener('change', e => state.playbackSpeed = Number(e.target.value));
  $('loop-time').addEventListener('change', e => state.loop = e.target.checked);
  $('undo-edit').addEventListener('click', () => undoEdit());
  $('redo-edit').addEventListener('click', () => undoEdit(true));
  $('open-simulator-preview').addEventListener('click', openSimulatorPreview);
  $('render-preview').addEventListener('click', renderSimulatorPreview);
  for (const id of ['rgb-preview', 'clean-preview', 'mask-preview']) {
    const toggleScale = () => setPairedPreviewScale(state.framePreviewScale === 'fit' ? 'native' : 'fit');
    $(id).title = 'Click to switch Fit / 100%';
    $(id).addEventListener('click', toggleScale);
    $(id).addEventListener('keydown', event => {
      if (['Enter', ' '].includes(event.key)) { event.preventDefault(); toggleScale(); }
    });
  }
  $('preview-lightbox-fit').addEventListener('click', () => setPairedPreviewScale('fit'));
  $('preview-lightbox-native').addEventListener('click', () => setPairedPreviewScale('native'));
  $('paired-preview-dialog').addEventListener('click', event => {
    const dialog = event.currentTarget, rect = dialog.getBoundingClientRect();
    if (event.target === dialog && (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom)) dialog.close();
  });
  for (const tab of document.querySelectorAll('[data-asset-gallery-kind]')) tab.addEventListener('click', () => {
    if (!actorAssetContextCurrent(state.actorAssetPicker.context)) { closeActorAssetPicker(); return; }
    if (state.actorAssetPicker.replacement && tab.dataset.assetGalleryKind !== state.actorAssetPicker.replacement.kind) return;
    state.actorAssetPicker.kind = tab.dataset.assetGalleryKind;
    state.actorAssetPicker.generation++;
    renderActorAssetGallery();
  });
  $('actor-assets-search').addEventListener('input', event => {
    state.actorAssetPicker.query[state.actorAssetPicker.kind] = event.target.value;
    clearTimeout(actorSearchTimer);
    actorSearchTimer = setTimeout(() => { if ($('actor-assets-dialog').open) renderActorAssetGallery(); }, 120);
  });
  $('actor-assets-show-untextured').addEventListener('change', event => {
    state.actorShowUntextured[state.actorAssetPicker.kind] = event.target.checked;
    renderActorAssetGallery();
  });
  $('actor-assets-variant').addEventListener('change', event => {
    const picker = state.actorAssetPicker;
    if (!actorAssetContextCurrent(picker.context)) return;
    const index = Number(event.target.value), group = actorGroupForPreset(picker.kind, picker.selection[picker.kind]);
    if (!group?.preset_indices.includes(index)) return;
    picker.selection[picker.kind] = index; updateActorAssetSelection();
  });
  $('use-actor-asset').addEventListener('click', useSelectedActorAsset);
  $('actor-assets-dialog').addEventListener('close', () => {
    if (!$('actor-assets-dialog').open) { releaseActorGallery(); state.actorAssetPicker.generation++; state.actorAssetPicker.context = null; state.actorAssetPicker.replacement = null; }
  });
  $('show-jobs').addEventListener('click', () => {
    $('jobs-dialog').showModal();
    renderJobs();
  });
  document.querySelectorAll('[data-close-dialog]').forEach(n => n.addEventListener('click', () => {
    const dialog = n.closest('dialog');
    if (dialog.id !== 'file-dialog' || !state.fileBusy) dialog.close();
  }));
  window.addEventListener('keydown', e => {
    if (e.ctrlKey || e.metaKey || e.altKey || e.isComposing) clearNavigation();
    else if (canNavigate() && !e.defaultPrevented) {
      navigationFast = e.shiftKey;
      if (navigationCodes.has(e.code)) {
        // A key held across a focus/mode change needs a fresh press to resume.
        if (e.repeat && !navigationKeys.has(e.code)) return;
        navigationKeys.add(e.code);
        e.preventDefault();
        return;
      }
    }
    if (e.key === 'Escape') {
      if (document.querySelector('dialog[open]')) return;
      e.preventDefault();
      const cancelled = cancelViewportGesture();
      if (!cancelled && state.mode === 'edit') select(null);
      setMode('edit');
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
      e.preventDefault();
      if (e.shiftKey) openFileDialog('save-as');else saveProject();
    }
    if ((e.ctrlKey || e.metaKey) && ['z', 'y'].includes(e.key.toLowerCase()) && !e.target?.closest?.('input, textarea, [contenteditable=true]')) {
      e.preventDefault(); undoEdit(e.shiftKey || e.key.toLowerCase() === 'y');
    }
    if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && !e.repeat && ['c', 'v'].includes(e.key.toLowerCase()) &&
        state.tab === 'actors' && !document.querySelector('dialog[open]') &&
        !e.target?.closest?.('input, textarea, select, [contenteditable]') && !window.getSelection()?.toString()) {
      const handled = e.key.toLowerCase() === 'c' ?
        ['actor', 'waypoint'].includes(state.selection?.type) && copySelectedActor() : pasteCopiedActor();
      if (handled) { e.preventDefault(); return; }
    }
    if (e.code === 'Space' && !e.target?.closest?.('input, textarea, select, button, [contenteditable=true]') && !document.querySelector('dialog[open]')) {
      e.preventDefault(); state.playing ? pausePlayback() : startPlayback();
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'o') {
      e.preventDefault();
      openFileDialog('open');
    }
  });
  window.addEventListener('keyup', e => {
    navigationKeys.delete(e.code);
    navigationFast = e.shiftKey;
  });
  window.addEventListener('blur', cancelViewportGesture);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) cancelViewportGesture();else clearNavigation();
  });
  canvasHost.addEventListener('focusout', clearNavigation);
  window.addEventListener('pagehide', () => {
    moveNavigation?.dispose();
    actorInstancesController?.abort(); actorModels?.dispose();
    embodimentModel?.dispose();
    resetAppearance(); sparkRenderer?.dispose?.(); actorPreviewRenderer?.dispose();
  });
  window.addEventListener('beforeunload', e => {
    if (state.dirty) {
      e.preventDefault();
      e.returnValue = '';
    }
  });
}
async function boot() {
  init3D();
  bindEvents();
  initLayout();
  try {
    const catalog = await api('/api/catalog');
    state.catalog = catalog;
    state.project = catalog.project || (await api('/api/project')).project;
    state.document = catalog.document || null;
    if (!state.project?.scenes) throw new Error('No project found in catalog');
    resetHistory();
    bindProject();
    saved();
    const alignedHeadings = initializeHumanHeadings();
    setActivity('Ready', 'Open a configuration, or edit this project. Save updates the current file; Save as creates another.');
    if (alignedHeadings) setActivity('Human facing corrected', `${alignedHeadings} missing native gait offset(s) aligned in this document. Save to keep, or Undo to restore the original. Scene clearance needs validation.`);
    if (catalog.document_warning) {
      toast(catalog.document_warning, true);
      setActivity('Previous configuration unavailable', catalog.document_warning, 'error');
    }
    window.__editorDebug = {
      state,
      loadAppearance,
      startView,
      viewFromPose,
      fitView,
      setViewMode,
      setMeshShading,
      updateCameraGlyphs,
      applyGeometry,
      resetAppearance,
      get appearanceGroup() { return appearanceGroup; },
      get actorAppearanceGroup() { return actorAppearanceGroup; },
      get actorModels() { return actorModels; },
      get actorModelStats() { return actorModels?.stats || {}; },
      get embodimentModel() { return embodimentModel; },
      get embodimentNode() { return embodimentNode; },
      get embodimentGroup() { return embodimentGroup; },
      get renderer() { return renderer; },
      get camera() { return camera; },
      get scene3D() { return scene3D; },
      get transform() { return transform; },
      get editGroup() { return editGroup; },
      get sparkRenderer() { return sparkRenderer; },
      get gaussianCutaway() { return gaussianCutaway; },
      get gaussianView() { return gaussianView(); },
      get orbit() { return orbit; },
      get navigationController() { return moveNavigation; },
      get navigationState() { return {keys: [...navigationKeys], fast: navigationFast, ...moveNavigation?.stats}; },
      setGaussianInterior,
      updateGaussianCutaway,
      editGaussianView,
      get geometryGroup() { return geometryGroup; },
      get appearanceStatus() { return state.appearance; },
      selectScene,
      selectDifficulty,
      select,
      selectTab: tab => {
        state.tab = tab;
        renderInspector();
      },
      selectEvaluation: tab => {
        state.tab = 'evaluation';
        state.evaluationTab = tab;
        renderInspector();
      },
      setMode,
      setTime,
      pausePlayback,
      startPlayback,
      previewStep,
      undoEdit,
      openSimulatorPreview,
      renderSimulatorPreview,
      setPairedPreviewScale,
      updatePairedPreviewCaption,
      actorPose,
      motionFingerprint,
      get actorNodes() { return actorNodes; },
      placeAt,
      addActor,
      copySelectedActor,
      pasteCopiedActor,
      changeActorModel,
      openActorAssetPicker,
      closeActorAssetPicker,
      useSelectedActorAsset,
      renderActorAssetGallery,
      actorPresetValues,
      actorLibraryGroups,
      actorGroupForPreset,
      get actorLibraryState() { return {kind: state.actorAssetPicker.kind, showUntextured: {...state.actorShowUntextured},
        selected: {...state.selectedActorPresets}, gallerySelected: {...state.actorAssetPicker.selection},
        groups: Object.fromEntries(['object', 'human'].map(kind => [kind, {total: actorLibraryGroups(kind).length,
          textured: actorLibraryGroups(kind).filter(group => group.material?.textured === true).length,
          untextured: actorLibraryGroups(kind).filter(group => group.material?.textured === false).length}])),
        cards: [...document.querySelectorAll('#actor-assets-grid .actor-asset-card')].map(card => ({groupId: card.dataset.groupId,
          presetIndex: Number(card.dataset.presetIndex), status: card.querySelector('.actor-asset-preview')?.dataset.previewStatus}))}; },
      get actorAssetPreviewStats() { return {...(actorPreviewRenderer?.stats || {rendererCount: 0}),
        metadataRequests: state.actorAssetPreviewRequests, metadataErrors: state.actorAssetPreviewErrors,
        activeMetadata: actorMetadataActive, peakMetadata: actorMetadataPeak, activeLoads: actorPreviewLoads,
        queuedLoads: actorPreviewQueue.filter(task => task.current()).length}; },
      get actorAssetPreviewResults() { return actorPreviewRenderer?.results || []; },
      runJob,
      get previewPerformance() { return {...previewPerformance, pollsByOperation: {...previewPerformance.pollsByOperation}, pending: pendingPreviews.size}; },
      applyJob,
      generateRegional,
      setEvaluationVisible,
      regionalSource: () => regionalSource(state.project, sceneDraft()),
      regionalStatus: () => regionalStatus(state.project, sceneDraft()),
      regionalViewInfo: index => regionalViewInfo(state.project, sceneDraft(), index, state.difficulty),
      regionalCounts: () => regionalCounts(state.project, sceneDraft(), state.difficulty),
      get evaluationNodes() { return editGroup?.children.filter(node => ['uniform', 'regional'].includes(node.userData.selection?.type)) || []; },
      saveProject,
      saveProjectAs,
      openFileDialog,
      browseFiles,
      openProject,
      reloadProject,
      replaceProject,
      changed,
      exportProject,
      renderInspector,
      redrawScene,
      getCameraPose: currentCameraPose,
      cameraForward: (yaw, pitch) => forward(yaw, pitch).toArray(),
      frustumRays: (yaw, pitch, hfov=90, aspect=1) => {
        const group=new THREE.Group();
        cameraFrame(group,yaw,pitch,C.uniform,1,hfov,aspect);
        const rays=group.children.slice(0,4).map(node=>Array.from(node.geometry.attributes.position.array).slice(3));
        clearGroup(group);
        return rays;
      },
      projectPoint: p => {
        const v = new THREE.Vector3(...p).project(camera),
          r = renderer.domElement.getBoundingClientRect();
        return {
          x: r.left + (v.x + 1) * r.width / 2,
          y: r.top + (-v.y + 1) * r.height / 2
        };
      },
      get renderer() {
        return renderer;
      },
      get camera() {
        return camera;
      },
      get orbitTarget() { return orbit.target.toArray(); },
      get transform() {
        return transform;
      },
      get selectedNode() {
        return selectedNode;
      }
    };
  } catch (error) {
    $('viewport-notice').hidden = false;
    $('viewport-notice').textContent = `Could not open the editor: ${error.message}`;
    setActivity('Editor unavailable', error.message, 'error');
    toast(error.message, true);
  }
}
boot();
