/** A single bundled drone, owned separately from disposable editing handles.
 * The mesh is a visual embodiment fitted inside the declared collision sphere;
 * it does not change the simulator's collision geometry or vehicle dynamics.
 */
import * as THREE from 'three';
import { createGLTFLoader } from './gltf_compat.js';

const DEFAULT_METADATA_URL = '/assets/drone/model.json';
const SCHEMA = 'campaign_editor_embodiment_model_v1';
const MAX_SOURCE_BYTES = 32 * 1024 * 1024;
const vector = (value, label) => {
  if (!Array.isArray(value) || value.length !== 3 || !value.every(Number.isFinite) || value.some(v => Math.abs(v) > 1e6)) {
    throw new Error(`${label} must be finite XYZ`);
  }
  return [...value];
};

/** Explicit source-centering and one uniform display fit, in source metres.
 * sourceYaw maps the declared source front to the editor camera's -Z at yaw=0.
 * Model child transforms remain untouched; offset precedes scale/rotation.
 */
export function embodimentDisplayTransform(metadata, radius) {
  if (metadata?.schema !== SCHEMA || metadata.source_up !== 'y') throw new Error('Unsupported drone model frame');
  if (!Number.isFinite(radius) || radius <= 0 || radius > 1e3) throw new Error('Drone body radius must be finite and positive');
  const center = vector(metadata.center_m, 'Drone source center');
  const front = vector(metadata.source_forward, 'Drone source forward');
  if (Math.abs(front[1]) > 1e-8 || Math.hypot(front[0], front[2]) < 1e-8) {
    throw new Error('Drone source forward must be a horizontal direction');
  }
  const bound = metadata.bounding_radius_m;
  if (!Number.isFinite(bound) || bound <= 0 || bound > 1e6) throw new Error('Drone source radius must be finite and positive');
  const scale = radius / bound;
  if (!Number.isFinite(scale) || scale > 1e9) throw new Error('Drone display scale must be finite and bounded');
  return {scale, sourceYaw: Math.atan2(front[0], -front[2]), offset: center.map(value => -value), radius};
}

/** Extract horizontal heading while keeping the displayed body level. */
export function embodimentHeading(quaternion) {
  if (!Array.isArray(quaternion) || quaternion.length !== 4 || !quaternion.every(Number.isFinite)) {
    throw new Error('Drone heading requires a finite XYZW quaternion');
  }
  const norm = Math.hypot(...quaternion);
  if (!(norm > 1e-12)) throw new Error('Drone heading quaternion has zero length');
  const [x, y, z, w] = quaternion.map(value => value / norm);
  const fx = -2 * (x * z + w * y), fz = -(1 - 2 * (x * x + y * y));
  if (Math.hypot(fx, fz) < 1e-8) throw new Error('Drone body heading must have a horizontal direction');
  return Math.atan2(-fx, -fz);
}

function localURL(value, base = location.href) {
  if (typeof value !== 'string' || !value.trim()) throw new Error('Drone model requires a local asset URL');
  const url = new URL(value, base);
  if (url.origin !== location.origin || !['http:', 'https:'].includes(url.protocol)) {
    throw new Error('Drone models require same-origin asset URLs');
  }
  return url.href;
}

function disposeRoots(roots) {
  const geometries = new Set(), materials = new Set(), textures = new Set(), skeletons = new Set(), images = new Set();
  for (const root of roots) root?.traverse(object => {
    if (object.geometry) geometries.add(object.geometry);
    if (object.skeleton) skeletons.add(object.skeleton);
    for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
      if (!material) continue;
      materials.add(material);
      for (const value of Object.values(material)) if (value?.isTexture) textures.add(value);
      for (const uniform of Object.values(material.uniforms || {})) if (uniform?.value?.isTexture) textures.add(uniform.value);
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

export class EmbodimentModel {
  constructor({group, onStatus = () => {}}) {
    if (!group?.add || typeof onStatus !== 'function') throw new Error('Drone model group and status callback are required');
    this.group = group;
    this.onStatus = onStatus;
    this.metadata = null;
    this.root = null;
    this.model = null;
    this._fit = null;
    this._offset = null;
    this._asset = null;
    this._meshes = [];
    this._placement = null;
    this._loadPromise = null;
    this._controller = null;
    this._disposed = false;
    this._status = 'idle';
    this._error = null;
    this._counts = {loads: 0, downloads: 0, decodes: 0, sourceBytes: 0, triangles: 0};
    this._lastStatus = null;
    this._displayRadius = null;
    this._scale = null;
  }

  get ready() { return !this._disposed && this._status === 'ready' && !!this.root; }
  get meshes() { return this._meshes; }
  get stats() {
    return {...this._counts, status: this._status, ready: this.ready, error: this._error,
      disposed: this._disposed, meshes: this._meshes.length, visible: !!this.root?.visible,
      displayRadiusM: this._displayRadius, scale: this._scale};
  }

  _notify() {
    if (this._disposed) return;
    const stats = this.stats, signature = JSON.stringify(stats);
    if (signature !== this._lastStatus) { this._lastStatus = signature; this.onStatus(stats); }
  }

  /** Load once across redraws; a failed request can be retried explicitly. */
  load(metadataURL = DEFAULT_METADATA_URL) {
    if (this._disposed) return Promise.reject(new Error('Drone model has been disposed'));
    if (this.ready) return Promise.resolve(this.stats);
    if (this._loadPromise) return this._loadPromise;
    const controller = new AbortController();
    this._controller = controller;
    this._status = 'loading'; this._error = null; this._counts.loads++;
    this._notify();
    const task = Promise.resolve().then(async () => {
      let gltf;
      try {
        const url = localURL(metadataURL);
        const response = await fetch(url, {signal: controller.signal, credentials: 'same-origin', redirect: 'error'});
        if (!response.ok) throw new Error(`Drone metadata HTTP ${response.status}`);
        const text = await response.text();
        if (text.length > 64 * 1024) throw new Error('Drone model metadata exceeds 64 KiB');
        const metadata = JSON.parse(text);
        embodimentDisplayTransform(metadata, .15);
        const modelURL = localURL(metadata.model_url, url);
        if (!new URL(modelURL).pathname.toLowerCase().endsWith('.glb')) throw new Error('Bundled drone requires a self-contained GLB');
        gltf = await this._readModel(modelURL, controller.signal);
        if (this._disposed || controller.signal.aborted) throw new Error('Drone model loading was cancelled');
        this._install(gltf, metadata);
        gltf = null; // The installed model owns these resources.
        this._status = 'ready';
        if (this._placement) this.update(this._placement);
        this._notify();
        return this.stats;
      } catch (error) {
        if (!this._disposed) { this._status = 'error'; this._error = error.message; this._notify(); }
        throw error;
      } finally {
        if (gltf) disposeRoots(gltf.scenes || [gltf.scene]);
        if (this._controller === controller) this._controller = null;
        this._loadPromise = null;
      }
    });
    this._loadPromise = task;
    return task;
  }

  async _readModel(url, signal) {
    const response = await fetch(url, {signal, credentials: 'same-origin', redirect: 'error'});
    if (!response.ok) throw new Error(`Drone model HTTP ${response.status}`);
    const declared = Number(response.headers.get('content-length'));
    if (Number.isFinite(declared) && declared > MAX_SOURCE_BYTES) throw new Error('Drone model exceeds the 32 MiB source limit');
    const bytes = await response.arrayBuffer();
    if (bytes.byteLength > MAX_SOURCE_BYTES) throw new Error('Drone model exceeds the 32 MiB source limit');
    this._counts.downloads++; this._counts.sourceBytes = bytes.byteLength;
    const manager = new THREE.LoadingManager();
    manager.setURLModifier(value => {
      // GLTFLoader uses blob URLs for images embedded in this curated GLB.
      if (/^(blob:|data:)/i.test(value)) return value;
      if (localURL(value, url) === url) return url;
      throw new Error('Bundled drone contains an undeclared external resource');
    });
    const gltf = await createGLTFLoader(manager).parseAsync(bytes, new URL('.', url).href);
    this._counts.decodes++;
    return gltf;
  }

  _install(gltf, metadata) {
    const meshes = [], geometries = new Set();
    let triangles = 0;
    gltf.scene.traverse(object => {
      if (!object.isMesh) return;
      object.userData.selection = {type: 'start'};
      meshes.push(object);
      if (object.geometry && !geometries.has(object.geometry)) {
        geometries.add(object.geometry);
        triangles += (object.geometry.index?.count || object.geometry.attributes?.position?.count || 0) / 3;
      }
    });
    if (!meshes.length || !(triangles > 0)) throw new Error('Drone model has no renderable geometry');
    const root = new THREE.Group(), fit = new THREE.Group(), offset = new THREE.Group();
    root.name = 'Embodiment drone'; root.visible = false;
    root.add(fit); fit.add(offset); offset.add(gltf.scene);
    this.metadata = metadata; this.model = gltf.scene; this.root = root;
    this._fit = fit; this._offset = offset; this._asset = gltf; this._meshes = meshes;
    this._counts.triangles = triangles;
    this.group.add(root);
  }

  /** Follow the live editing handle. Camera pitch does not tilt the drone body. */
  update({node, radius, pitch = 0, modelsVisible = true, volumesVisible = false, cameraInside = false} = {}) {
    this._placement = {node, radius, pitch, modelsVisible, volumesVisible, cameraInside};
    if (!this.ready) return;
    if (!node) { this.root.visible = false; return; }
    const fit = embodimentDisplayTransform(this.metadata, radius);
    const position = node.position.toArray(), quaternion = node.quaternion.toArray();
    vector(position, 'Drone start position');
    this.root.position.fromArray(position);
    this.root.rotation.set(0, embodimentHeading(quaternion), 0);
    this._fit.rotation.set(0, fit.sourceYaw, 0);
    this._fit.scale.setScalar(fit.scale);
    this._offset.position.fromArray(fit.offset);
    this.root.visible = node.visible !== false && !!modelsVisible && !cameraInside;
    const radiusChanged = this._displayRadius !== radius;
    this._displayRadius = radius; this._scale = fit.scale;
    if (radiusChanged) this._notify();
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true; this._status = 'disposed'; this._controller?.abort();
    this.root?.removeFromParent();
    if (this._asset) disposeRoots(this._asset.scenes || [this._asset.scene]);
    this._asset = null; this.root = null; this.model = null; this.metadata = null;
    this._fit = null; this._offset = null; this._meshes = []; this._placement = null;
  }
}
