/** Real actor meshes owned independently of the disposable editing handles.
 * Positions are metres. Source node, material and skeleton transforms are kept;
 * only the declared Habitat asset transform and native gait are applied.
 */
import * as THREE from 'three';
import { createGLTFLoader } from './gltf_compat.js';
import { clone as cloneSkeleton } from 'three/addons/utils/SkeletonUtils.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const MAX_ENTRIES = 12;
const MAX_SOURCE_BYTES = 128 * 1024 * 1024;
const SELECTION_AMBER = 0xffb74d;
const SELECTION_STRENGTH = .06;
// Avoid adding a cycle to an already positive remainder: that can round an
// exact gait knot upward and change native searchsorted's selected frame.
const mod = (value, period) => { const remainder = value % period; return remainder < 0 ? remainder + period : remainder; };
const ordered = value => value && typeof value === 'object' ? Array.isArray(value) ?
  value.map(ordered) : Object.fromEntries(Object.keys(value).sort().map(key => [key, ordered(value[key])])) : value;
const sameTrajectory = (a, b) => JSON.stringify(ordered(a)) === JSON.stringify(ordered(b));
const lowerBound = (values, value) => {
  let lo = 0, hi = values.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (values[mid] < value) lo = mid + 1; else hi = mid;
  }
  return lo;
};

/** Native AnimatedHuman selects the first displacement at or after the cursor. */
export function gaitFrame(gait, distance, phase = 0) {
  const cycle = gait?.displacement?.at(-1);
  if (!(cycle > 0) || !Number.isFinite(cycle) || !Number.isFinite(distance) || !Number.isFinite(phase)) {
    throw new Error('Native gait requires finite distance, phase and a positive cycle');
  }
  return Math.min(lowerBound(gait.displacement, mod(distance + phase * cycle, cycle)), gait.joints.length - 1);
}

/** Route phase changes the initial location; gait distance begins at t=0. */
export function actorWalkedDistance(item, time, record) {
  if (!Number.isFinite(time) || time < 0) throw new Error('Gait time must be finite and nonnegative');
  const actor = item.a, trajectory = actor.trajectory || {};
  const motion = record?.motion;
  const matching = motion?.type === 'recorded' && (!record.name || record.name === actor.name) &&
    (!record.source_trajectory || sameTrajectory(record.source_trajectory, trajectory));
  if (trajectory.type === 'waypoint_patrol' && !(matching && Array.isArray(motion.distances))) {
    const speed = trajectory.speed ?? .5;
    if (!Number.isFinite(speed) || speed < 0) throw new Error('Human speed must be finite and nonnegative');
    return time * speed;
  }
  if (!matching) {
    throw new Error('Refresh motion to resolve the current human walked distance');
  }
  const times = motion.times, distances = motion.distances;
  if (!Array.isArray(times) || times.length < 2 || !Array.isArray(distances) || distances.length !== times.length ||
      time < times[0] - 1e-7 || time > times.at(-1) + 1e-7) {
    throw new Error('Current recorded motion has no matching walked-distance track');
  }
  const t = Math.max(times[0], Math.min(time, times.at(-1)));
  const index = Math.max(0, Math.min(lowerBound(times, t) - 1, times.length - 2));
  const span = times[index + 1] - times[index];
  const a = distances[index], b = distances[index + 1];
  if (!(span > 0) || !Number.isFinite(a) || !Number.isFinite(b) || b < a) {
    throw new Error('Recorded walked-distance knots must be finite and monotonic');
  }
  return a + (b - a) * Math.max(0, Math.min(1, (t - times[index]) / span));
}

const decode = value => { try { return decodeURIComponent(value); } catch { return value; } };
const basename = value => decode(value.split(/[?#]/, 1)[0]).split('/').pop();
function localURL(value) {
  const url = new URL(value, location.href);
  if (url.origin !== location.origin || !['http:', 'https:'].includes(url.protocol)) {
    throw new Error('Actor models require declared same-origin asset URLs');
  }
  return url.href;
}
function resourceManager(metadata, modelURL) {
  const manager = new THREE.LoadingManager(), exact = new Map(), names = new Map();
  const allowed = new Set([modelURL]), base = new URL('.', modelURL).href;
  const add = (map, key, target) => {
    if (!map.has(key)) map.set(key, new Set());
    map.get(key).add(target);
  };
  for (const [uri, key] of Object.entries(metadata.resource_assets || {})) {
    if (typeof metadata[key] !== 'string') throw new Error(`Missing actor resource: ${key}`);
    const target = localURL(metadata[key]);
    allowed.add(target);
    for (const candidate of [uri, decode(uri), new URL(uri, base).href, new URL(decode(uri), base).href]) add(exact, candidate, target);
    add(names, basename(uri), target);
  }
  manager.setURLModifier(value => {
    if (/^(data:|blob:)/i.test(value)) return value;
    const resolved = new URL(value, base).href;
    for (const candidate of [value, decode(value), resolved, decode(resolved)]) {
      const targets = exact.get(candidate);
      if (targets?.size > 1) throw new Error(`Ambiguous actor resource: ${value}`);
      if (targets?.size === 1) return targets.values().next().value;
    }
    if (allowed.has(resolved)) return resolved;
    const targets = names.get(basename(value));
    if (targets?.size === 1) return targets.values().next().value;
    throw new Error(`Undeclared or ambiguous actor resource: ${value}`);
  });
  return manager;
}
function matrixValues(value, label) {
  const values = value?.flat?.();
  if (!Array.isArray(values) || values.length !== 16 || !values.every(Number.isFinite)) throw new Error(`Invalid ${label}`);
  return values;
}
function sourceBytes(metadata) {
  const sizes = [metadata.bytes || 0, ...Object.values(metadata.source?.resource_sources || {}).map(value => value.bytes || 0)];
  if (!sizes.every(value => Number.isFinite(value) && value >= 0)) throw new Error('Invalid actor source size');
  return sizes.reduce((sum, value) => sum + value, 0);
}
function disposeRoots(roots, excludedTextures = new Set()) {
  const geometries = new Set(), materials = new Set(), textures = new Set(), skeletons = new Set(), images = new Set();
  for (const root of roots) root?.traverse(object => {
    if (object.geometry) geometries.add(object.geometry);
    if (object.skeleton) skeletons.add(object.skeleton);
    for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
      if (!material) continue;
      materials.add(material);
      for (const value of Object.values(material)) if (value?.isTexture && !excludedTextures.has(value)) textures.add(value);
      for (const uniform of Object.values(material.uniforms || {})) {
        if (uniform?.value?.isTexture && !excludedTextures.has(uniform.value)) textures.add(uniform.value);
      }
    }
  });
  for (const skeleton of skeletons) skeleton.dispose();
  for (const geometry of geometries) geometry.dispose();
  for (const material of materials) material.dispose();
  for (const texture of textures) {
    for (const image of Array.isArray(texture.image) ? texture.image : [texture.image]) if (image) images.add(image);
    texture.dispose();
  }
  for (const image of images) image.close?.();
}
function describe(root) {
  const geometries = new Set(), materials = new Set(), textures = new Set();
  let meshes = 0, triangles = 0, vertices = 0, skinnedMeshes = 0;
  root.traverse(object => {
    if (object.isMesh) {
      meshes++;
      if (object.isSkinnedMesh) skinnedMeshes++;
      if (object.geometry && !geometries.has(object.geometry)) {
        const geometry = object.geometry;
        geometries.add(geometry);
        vertices += geometry.attributes?.position?.count || 0;
        triangles += (geometry.index?.count || geometry.attributes?.position?.count || 0) / 3;
      }
    }
    for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
      if (!material) continue;
      materials.add(material);
      for (const value of Object.values(material)) if (value?.isTexture) textures.add(value);
    }
  });
  return {meshes, triangles, vertices, skinnedMeshes, geometries: geometries.size, materials: materials.size, textures: textures.size};
}
function prepareGait(model, gait) {
  const count = gait?.displacement?.length;
  if (!Number.isInteger(count) || count < 2 || gait.joints?.length !== count || gait.roots?.length !== count ||
      !gait.displacement.every((value, i) => Number.isFinite(value) && (!i || value >= gait.displacement[i - 1])) ||
      !(gait.displacement.at(-1) > 0) || !Array.isArray(gait.bone_names) || !gait.bone_names.length ||
      gait.bone_positions?.length !== gait.bone_names.length) throw new Error('Invalid native gait metadata');
  const root = model.getObjectByName(gait.root_bone);
  const bones = gait.bone_names.map(name => model.getObjectByName(name));
  if (!root || bones.some(bone => !bone?.isBone)) throw new Error('The real human model does not contain the declared native skeleton');
  const matrices = gait.roots.map((value, index) => matrixValues(value, `native gait root ${index}`));
  for (const frame of gait.joints) {
    if (frame.length !== bones.length || !frame.every(value => Array.isArray(value) && value.length === 4 && value.every(Number.isFinite))) {
      throw new Error('Invalid native joint quaternion frames');
    }
  }
  for (const position of gait.bone_positions) {
    if (!Array.isArray(position) || position.length !== 3 || !position.every(Number.isFinite)) throw new Error('Invalid native joint offsets');
  }
  root.position.set(0, 0, 0);
  root.quaternion.identity();
  bones.forEach((bone, index) => bone.position.fromArray(gait.bone_positions[index]));
  model.matrixAutoUpdate = false;
  return {gait, matrices, bones, frame: -1};
}

function restoreSelectionMaterials(binding) {
  if (!binding.highlight) return;
  for (const {mesh, original} of binding.highlight.assignments) mesh.material = original;
  // A selected instance owns material variants only. Source textures,
  // geometry and cached materials stay shared and keep their existing leases.
  for (const material of binding.highlight.materials) material.dispose();
  binding.highlight = null;
}

function applySelectionMaterials(binding) {
  if (binding.highlight || !binding.root || !binding.meshes?.length) return;
  const variants = new Map(), materials = new Set(), assignments = [];
  const amber = new THREE.Color(SELECTION_AMBER);
  const variant = original => {
    if (!original || original.isShaderMaterial || original.isRawShaderMaterial ||
        typeof original.clone !== 'function') return original;
    const emissive = original.emissive?.isColor;
    const basic = original.isMeshBasicMaterial && original.color?.isColor;
    if (!emissive && !basic) return original;
    if (variants.has(original)) return variants.get(original);
    const material = original.clone();
    materials.add(material);
    if (emissive) {
      // Preserve the original emitted-light contribution even when its
      // intensity is zero or greater than one, then add a small linear tint.
      material.emissive.copy(original.emissive).multiplyScalar(original.emissiveIntensity ?? 1);
      material.emissive.add(amber.clone().multiplyScalar(SELECTION_STRENGTH));
      material.emissiveIntensity = 1;
    } else material.color.lerp(amber, SELECTION_STRENGTH);
    variants.set(original, material);
    return material;
  };
  try {
    for (const mesh of binding.meshes) {
      const original = mesh.material;
      const replacement = Array.isArray(original) ? original.map(variant) : variant(original);
      const changed = Array.isArray(original) ? replacement.some((value, index) => value !== original[index]) : replacement !== original;
      if (changed) assignments.push({mesh, original, replacement});
    }
  } catch (error) {
    for (const material of materials) material.dispose();
    throw error;
  }
  if (!assignments.length) return;
  for (const {mesh, replacement} of assignments) mesh.material = replacement;
  binding.highlight = {assignments, materials};
}

/** A bounded, shared GPU-asset cache; clones own their skeletons, never geometry. */
export class ActorViewportModels {
  constructor({group, renderer, resolveMetadata, onStatus = () => {}}) {
    if (!group?.add || typeof resolveMetadata !== 'function') throw new Error('Actor model group and metadata resolver are required');
    this.group = group;
    this.renderer = renderer;
    this.resolveMetadata = resolveMetadata;
    this.onStatus = onStatus;
    this._cache = new Map();
    this._pending = new Map();
    this._bindings = new Map();
    this._tail = Promise.resolve();
    this._sync = 0;
    this._appearanceKey = null;
    this._contextKey = null;
    this._metadata = null;
    this._metadataPromise = null;
    this._visible = true;
    this._selectedKey = null;
    this._disposed = false;
    this._environment = null;
    this._lastStatus = null;
    this._counts = {metadataRequests: 0, downloads: 0, decodes: 0, hits: 0, deduplicated: 0, evictions: 0, failures: 0};
  }

  get stats() {
    const entries = [...this._bindings.values()].map(binding => ({kind: binding.item.kind, index: binding.item.index,
      name: binding.item.a.name, status: binding.status, error: binding.error || null,
      appearance_key: binding.entry?.key || null, gait: !!binding.human, gait_frame: binding.human?.frame ?? null,
      selected: `${binding.item.kind}:${binding.item.index}` === this._selectedKey,
      highlightMaterials: binding.highlight?.materials.size || 0,
      meshes: binding.entry?.description.meshes || 0, triangles: binding.entry?.description.triangles || 0}));
    const cached = [...this._cache.values()];
    return {...this._counts, visible: this._visible, disposed: this._disposed, bindings: entries.length,
      ready: entries.filter(entry => ['ready', 'rest', 'gait-error'].includes(entry.status)).length,
      errors: entries.filter(entry => entry.error).length, entries, cacheEntries: cached.length,
      sourceBytes: cached.reduce((sum, entry) => sum + entry.bytes, 0), pending: this._pending.size,
      cacheLimit: MAX_ENTRIES, sourceByteLimit: MAX_SOURCE_BYTES,
      geometries: cached.reduce((sum, entry) => sum + entry.description.geometries, 0),
      meshes: entries.reduce((sum, entry) => sum + entry.meshes, 0),
      triangles: entries.reduce((sum, entry) => sum + entry.triangles, 0)};
  }

  get meshes() {
    return [...this._bindings.values()].flatMap(binding => binding.meshes || []);
  }

  _notify() {
    if (this._disposed) return;
    const stats = this.stats, signature = JSON.stringify(stats);
    if (signature !== this._lastStatus) {
      this._lastStatus = signature;
      this.onStatus(stats);
    }
  }

  setVisible(visible) {
    this._visible = !!visible;
    this.group.visible = this._visible;
    this._notify();
  }

  setSelected(selection = null) {
    if (this._disposed) return;
    if (selection !== null && (!['object', 'human'].includes(selection?.kind) ||
        !Number.isInteger(selection.index) || selection.index < 0)) {
      throw new Error('Actor selection requires an object/human kind and nonnegative integer index');
    }
    const key = selection === null ? null : `${selection.kind}:${selection.index}`;
    if (key === this._selectedKey) return;
    this._selectedKey = key;
    for (const binding of this._bindings.values()) {
      if (`${binding.item.kind}:${binding.item.index}` === key) applySelectionMaterials(binding);
      else restoreSelectionMaterials(binding);
    }
    this._notify();
  }

  async sync(actorNodes, {contextKey, appearanceKey, visible = true} = {}) {
    if (this._disposed) return;
    this.setVisible(visible);
    const token = ++this._sync;
    this._contextKey = contextKey;
    if (appearanceKey !== this._appearanceKey) {
      this._releaseBindings();
      this._appearanceKey = appearanceKey;
      this._metadata = null;
      this._metadataPromise = null;
    }
    const keys = new Set();
    for (const item of actorNodes) {
      const key = `${item.kind}:${item.index}`;
      keys.add(key);
      let binding = this._bindings.get(key);
      if (binding) {
        if (binding.item.node !== item.node) binding.item.node.userData.modelReady = false;
        binding.item = item;
        item.node.userData.modelReady = !!binding.root;
        for (const mesh of binding.meshes || []) mesh.userData.selection = item.node.userData.selection || {type: 'actor', kind: item.kind, index: item.index};
      } else {
        item.node.userData.modelReady = false;
        binding = {key, item, status: 'loading', error: null, root: null, entry: null, meshes: []};
        this._bindings.set(key, binding);
      }
    }
    for (const [key, binding] of this._bindings) if (!keys.has(key)) {
      this._releaseBinding(binding);
      this._bindings.delete(key);
    }
    this._notify();
    if (!actorNodes.length) return;
    const current = () => !this._disposed && token === this._sync && contextKey === this._contextKey && appearanceKey === this._appearanceKey;
    try {
      if (!this._metadataPromise) {
        this._counts.metadataRequests++;
        const promise = Promise.resolve(this.resolveMetadata());
        this._metadataPromise = promise;
        promise.catch(() => {});
      }
      const batch = this._metadata || await this._metadataPromise;
      if (!current()) return;
      this._metadata = batch;
      if (!Array.isArray(batch?.actors)) throw new Error('Actor model resolver returned no actor instances');
      const metadata = new Map(batch.actors.map(value => [`${value.kind}:${value.index}`, value]));
      await Promise.all([...this._bindings.values()].map(async binding => {
        if (binding.root) return;
        const value = metadata.get(binding.key);
        let entry;
        try {
          if (!value || value.error) throw new Error(value?.error || 'The current actor has no model metadata');
          entry = await this._acquire(value.appearance);
          if (!current() || this._bindings.get(binding.key) !== binding) return;
          this._instantiate(binding, entry, value);
          entry = null; // Binding owns this lease until release.
        } catch (error) {
          if (current() && this._bindings.get(binding.key) === binding) {
            binding.status = 'error';
            binding.error = error.message;
            binding.item.node.userData.modelReady = false;
            this._counts.failures++;
          }
        } finally {
          if (entry) this._releaseEntry(entry);
          if (current()) this._notify();
        }
      }));
    } catch (error) {
      if (current()) {
        for (const binding of this._bindings.values()) if (!binding.root) {
          binding.status = 'error';
          binding.error = error.message;
        }
        this._counts.failures++;
        this._metadataPromise = null; // A subsequent redraw may retry resolution.
        this._notify();
      }
    }
  }

  _acquire(metadata) {
    if (!metadata?.appearance_key) return Promise.reject(new Error('Actor appearance key is required'));
    const key = String(metadata.appearance_key);
    if (this._cache.has(key)) {
      const entry = this._cache.get(key);
      entry.refs++;
      this._cache.delete(key);
      this._cache.set(key, entry);
      this._counts.hits++;
      return Promise.resolve(entry);
    }
    if (this._pending.has(key)) {
      const pending = this._pending.get(key);
      pending.consumers++;
      this._counts.deduplicated++;
      return pending.promise;
    }
    const pending = {consumers: 1, controller: new AbortController(), promise: null};
    const task = this._tail.then(() => this._decode(metadata, key, pending));
    pending.promise = task.finally(() => this._pending.delete(key));
    this._pending.set(key, pending);
    this._tail = pending.promise.catch(() => {});
    return pending.promise;
  }

  _makeRoom(bytes) {
    const total = () => [...this._cache.values()].reduce((sum, entry) => sum + entry.bytes, 0);
    for (const [key, entry] of this._cache) {
      if (this._cache.size < MAX_ENTRIES && total() + bytes <= MAX_SOURCE_BYTES) break;
      if (entry.refs) continue;
      this._cache.delete(key);
      this._disposeEntry(entry);
      this._counts.evictions++;
    }
    if (this._cache.size >= MAX_ENTRIES || total() + bytes > MAX_SOURCE_BYTES) {
      throw new Error('Actor model cache limit reached; fewer simultaneous models or smaller assets are required');
    }
  }

  async _decode(metadata, key, pending) {
    if (this._disposed) throw new Error('Actor model renderer was disposed');
    if (!['glb', 'gltf'].includes(String(metadata.file_type).toLowerCase())) throw new Error('Actor model requires a real glTF or GLB asset');
    let bytesCount = sourceBytes(metadata);
    this._makeRoom(bytesCount);
    const url = localURL(metadata.model_url);
    const response = await fetch(url, {signal: pending.controller.signal, credentials: 'same-origin', redirect: 'error'});
    if (!response.ok) throw new Error(`Actor model HTTP ${response.status}`);
    const declared = Number(response.headers.get('content-length'));
    if (Number.isFinite(declared) && declared > MAX_SOURCE_BYTES) throw new Error('Actor model exceeds the source-byte cache limit');
    const bytes = await response.arrayBuffer();
    bytesCount = Math.max(bytesCount, bytes.byteLength);
    this._makeRoom(bytesCount);
    this._counts.downloads++;
    let gltf;
    try {
      if (this._disposed) throw new Error('Actor model renderer was disposed');
      gltf = await createGLTFLoader(resourceManager(metadata, url)).parseAsync(bytes, new URL('.', url).href);
      if (this._disposed) throw new Error('Actor model renderer was disposed');
      const description = describe(gltf.scene);
      if (!description.meshes || !description.vertices) throw new Error('Actor model has no renderable mesh');
      this._applyEnvironment(gltf.scene);
      const entry = {key, model: gltf.scene, roots: gltf.scenes || [gltf.scene],
        bytes: bytesCount, refs: pending.consumers, description, disposed: false};
      this._cache.set(key, entry);
      this._counts.decodes++;
      return entry;
    } catch (error) {
      if (gltf) disposeRoots(gltf.scenes || [gltf.scene], new Set([this._environment?.texture]));
      throw error;
    }
  }

  _applyEnvironment(root) {
    if (!this.renderer) return;
    let needsEnvironment = false;
    root.traverse(object => {
      for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
        if (material?.metalness > 0 && !material.envMap) needsEnvironment = true;
      }
    });
    if (!needsEnvironment) return;
    if (!this._environment) {
      const room = new RoomEnvironment(), generator = new THREE.PMREMGenerator(this.renderer);
      try { this._environment = generator.fromScene(room, .04); }
      finally { room.dispose(); generator.dispose(); }
    }
    root.traverse(object => {
      for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
        if (material?.metalness > 0 && !material.envMap) {
          material.envMap = this._environment.texture;
          material.needsUpdate = true;
        }
      }
    });
  }

  _instantiate(binding, entry, metadata) {
    const root = new THREE.Group(), transform = new THREE.Group();
    const model = cloneSkeleton(entry.model);
    root.add(transform);
    transform.add(model);
    let human = null, error = null;
    try {
      if (binding.item.kind === 'human' && metadata.gait) human = prepareGait(model, metadata.gait);
      else if (binding.item.kind === 'human') error = metadata.gait_error || 'Native gait unavailable; showing the source rest pose';
      if (!human) {
        transform.matrix.set(...matrixValues(metadata.appearance.world_from_asset, 'actor asset transform'));
        transform.matrixAutoUpdate = false;
        if (binding.item.kind === 'human') {
          const actor = binding.item.a, scale = actor.uniform_scale ?? 1;
          // Explicit native reference-root adjustment; never fit or center bounds.
          const reference = actor.grounding?.reference_root_height_m ?? .9;
          transform.matrix.elements[13] += (actor.root_height ?? .9) - reference * scale;
        }
      }
      const meshes = [];
      model.traverse(object => {
        if (!object.isMesh) return;
        object.userData.selection = binding.item.node.userData.selection || {type: 'actor', kind: binding.item.kind, index: binding.item.index};
        meshes.push(object);
      });
      const prepared = {...binding, root, entry, model, human, meshes, error,
        status: human || binding.item.kind !== 'human' ? 'ready' : 'rest'};
      this._copyPlacement(prepared);
      if (human) this._poseGait(prepared, 0);
      if (`${prepared.item.kind}:${prepared.item.index}` === this._selectedKey) applySelectionMaterials(prepared);
      Object.assign(binding, prepared);
      binding.item.node.userData.modelReady = true;
      this.group.add(root);
    } catch (error) {
      const skeletons = new Set();
      model.traverse(object => { if (object.skeleton) skeletons.add(object.skeleton); });
      for (const skeleton of skeletons) skeleton.dispose();
      throw error;
    }
  }

  _copyPlacement(binding) {
    binding.root.position.copy(binding.item.node.position);
    binding.root.quaternion.copy(binding.item.node.quaternion);
    binding.root.scale.copy(binding.item.node.scale);
    binding.root.visible = binding.item.node.visible;
  }

  _poseGait(binding, distance) {
    const human = binding.human;
    const frame = gaitFrame(human.gait, distance, binding.item.a.gait_phase ?? 0);
    if (frame === human.frame) return;
    binding.model.matrix.set(...human.matrices[frame]);
    binding.model.matrixWorldNeedsUpdate = true;
    human.bones.forEach((bone, index) => bone.quaternion.fromArray(human.gait.joints[frame][index]));
    human.frame = frame;
  }

  update(time = 0, getMotionRecord = () => null) {
    if (this._disposed || !this._visible) return;
    let statusChanged = false;
    for (const binding of this._bindings.values()) {
      if (!binding.root) continue;
      this._copyPlacement(binding);
      if (!binding.human || !binding.root.visible) continue;
      try {
        this._poseGait(binding, actorWalkedDistance(binding.item, time, getMotionRecord(binding.item)));
        if (binding.status === 'gait-error') {
          binding.status = 'ready'; binding.error = null; statusChanged = true;
        }
      } catch (error) {
        if (binding.error !== error.message || binding.status !== 'gait-error') {
          binding.status = 'gait-error'; binding.error = error.message; statusChanged = true;
        }
      }
    }
    if (statusChanged) this._notify();
  }

  _releaseBinding(binding) {
    restoreSelectionMaterials(binding);
    binding.item.node.userData.modelReady = false;
    binding.root?.removeFromParent();
    const skeletons = new Set();
    binding.model?.traverse(object => { if (object.skeleton) skeletons.add(object.skeleton); });
    for (const skeleton of skeletons) skeleton.dispose();
    if (binding.entry) this._releaseEntry(binding.entry);
    binding.root = null;
    binding.model = null;
    binding.entry = null;
    binding.meshes = [];
  }

  _releaseEntry(entry) {
    entry.refs--;
    if (entry.refs < 0) throw new Error('Actor model cache lease underflow');
    if (this._disposed && !entry.refs) {
      this._cache.delete(entry.key);
      this._disposeEntry(entry);
    }
  }

  _disposeEntry(entry) {
    if (entry.disposed) return;
    entry.disposed = true;
    disposeRoots(entry.roots, new Set([this._environment?.texture]));
  }

  _releaseBindings() {
    for (const binding of this._bindings.values()) this._releaseBinding(binding);
    this._bindings.clear();
  }

  clear() {
    ++this._sync;
    this._releaseBindings();
    this._selectedKey = null;
    this._metadata = null;
    this._metadataPromise = null;
    this._appearanceKey = null;
    this._contextKey = null;
    this._notify();
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._selectedKey = null;
    ++this._sync;
    for (const pending of this._pending.values()) pending.controller.abort();
    this._releaseBindings();
    for (const [key, entry] of this._cache) if (!entry.refs) {
      this._cache.delete(key);
      this._disposeEntry(entry);
    }
    this._environment?.dispose();
    this._environment = null;
  }
}
