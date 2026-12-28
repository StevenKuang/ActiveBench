import * as THREE from 'three';
import { createGLTFLoader } from './gltf_compat.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

const decode = value => {
  try { return decodeURIComponent(value); } catch { return value; }
};
const basename = value => decode(value.split(/[?#]/, 1)[0]).split('/').pop();

function localURL(value) {
  const url = new URL(value, location.href);
  if (url.origin !== location.origin || !['http:', 'https:'].includes(url.protocol)) {
    throw new Error('Actor previews require same-origin asset URLs');
  }
  return url.href;
}

function resourceManager(metadata, modelURL, diagnostics) {
  const manager = new THREE.LoadingManager();
  const exact = new Map();
  const names = new Map();
  const allowed = new Set([modelURL]);
  const add = (index, key, target) => {
    if (!index.has(key)) index.set(key, new Set());
    index.get(key).add(target);
  };
  const base = new URL('.', modelURL).href;
  for (const [uri, responseKey] of Object.entries(metadata.resource_assets || {})) {
    if (typeof metadata[responseKey] !== 'string') {
      throw new Error(`Missing actor resource URL: ${responseKey}`);
    }
    const target = localURL(metadata[responseKey]);
    allowed.add(target);
    for (const candidate of [uri, decode(uri), new URL(uri, base).href, new URL(decode(uri), base).href]) {
      add(exact, candidate, target);
    }
    add(names, basename(uri), target);
  }
  manager.setURLModifier(value => {
    // GLTFLoader creates blob URLs for embedded GLB images; data URIs are inline.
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
    diagnostics.blockedResources.push(value);
    throw new Error(`Undeclared or ambiguous actor resource: ${value}`);
  });
  return manager;
}

function disposeRoots(roots) {
  const geometries = new Set();
  const materials = new Set();
  const textures = new Set();
  const images = new Set();
  const skeletons = new Set();
  for (const root of roots) root?.traverse(object => {
    if (object.geometry) geometries.add(object.geometry);
    if (object.skeleton) skeletons.add(object.skeleton);
    for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
      if (!material) continue;
      materials.add(material);
      for (const value of Object.values(material)) if (value?.isTexture) textures.add(value);
      for (const uniform of Object.values(material.uniforms || {})) {
        if (uniform?.value?.isTexture) textures.add(uniform.value);
      }
    }
  });
  for (const skeleton of skeletons) skeleton.dispose();
  for (const geometry of geometries) geometry.dispose();
  for (const material of materials) material.dispose();
  for (const texture of textures) {
    for (const image of Array.isArray(texture.image) ? texture.image : [texture.image]) {
      if (image) images.add(image);
    }
    texture.dispose();
  }
  for (const image of images) image.close?.();
}

/** One serial WebGL renderer with an appearance-keyed blob URL LRU.
 * Cached URLs belong to this instance and expire on eviction or dispose().
 */
export class ActorPreviewRenderer {
  constructor({size = 256, maxEntries = 48} = {}) {
    this.size = Math.max(64, Math.min(512, Math.round(size) || 256));
    this.maxEntries = Math.max(1, Math.min(48, Math.round(maxEntries) || 48));
    this._cache = new Map();
    this._pending = new Map();
    this._tail = Promise.resolve();
    this._disposed = false;
    this._renderer = null;
    this._environment = null;
    this._controller = null;
    this._counts = {requests: 0, hits: 0, deduplicated: 0, renders: 0, failures: 0, evictions: 0};
  }

  get stats() {
    const info = this._renderer?.info;
    return {...this._counts, cacheEntries: this._cache.size, pending: this._pending.size,
      rendererCount: this._renderer ? 1 : 0, disposed: this._disposed,
      geometries: info?.memory.geometries || 0, textures: info?.memory.textures || 0,
      programs: info?.programs?.length || 0};
  }

  // Bounded metadata-only evidence: never retains loaded scene graphs.
  get results() {
    return [...this._cache.values()].map(({key, width, height, diagnostics}) => ({
      key, appearance_key: key, width, height, ...structuredClone(diagnostics)
    }));
  }

  preview(metadata) {
    if (this._disposed) return Promise.reject(new Error('ActorPreviewRenderer is disposed'));
    if (!metadata?.appearance_key) return Promise.reject(new Error('Actor appearance_key is required'));
    const key = String(metadata.appearance_key);
    this._counts.requests++;
    if (this._cache.has(key)) {
      const result = this._cache.get(key);
      this._cache.delete(key);
      this._cache.set(key, result);
      this._counts.hits++;
      return Promise.resolve(result);
    }
    if (this._pending.has(key)) {
      this._counts.deduplicated++;
      return this._pending.get(key);
    }
    const task = this._tail.then(() => this._render(metadata, key)).catch(error => {
      this._counts.failures++;
      throw error;
    }).finally(() => this._pending.delete(key));
    this._pending.set(key, task);
    // A failed model must not poison the rest of the serial queue.
    this._tail = task.catch(() => {});
    return task;
  }

  _initialize() {
    if (this._renderer) return;
    const renderer = new THREE.WebGLRenderer({antialias: true, alpha: false});
    this._renderer = renderer;
    renderer.setPixelRatio(1);
    renderer.setSize(this.size, this.size, false);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.0;
    const room = new RoomEnvironment();
    const pmrem = new THREE.PMREMGenerator(renderer);
    try {
      this._environment = pmrem.fromScene(room, 0.04);
    } finally {
      room.dispose();
      pmrem.dispose();
    }
  }

  async _render(metadata, key) {
    if (this._disposed) throw new Error('ActorPreviewRenderer is disposed');
    const fileType = String(metadata.file_type || '').toLowerCase();
    if (!['glb', 'gltf'].includes(fileType)) throw new Error(`Unsupported actor format: ${fileType}`);
    if (typeof metadata.model_url !== 'string' || !metadata.model_url) throw new Error('Actor model_url is required');
    const modelURL = localURL(metadata.model_url);
    const diagnostics = {fileType, meshCount: 0, materialCount: 0, textureCount: 0,
      texturedMaterialCount: 0, skinnedMeshes: 0, vertices: 0, metallicMaterialCount: 0,
      blockedResources: [], sourceTransformsPreserved: true, studioEnvironment: true};
    const manager = resourceManager(metadata, modelURL, diagnostics);
    const controller = new AbortController();
    this._controller = controller;
    let gltf;
    let scene;
    let objectURL;
    try {
      const response = await fetch(modelURL, {signal: controller.signal, credentials: 'same-origin', redirect: 'error'});
      if (!response.ok) throw new Error(`Actor asset HTTP ${response.status}`);
      const bytes = await response.arrayBuffer();
      if (this._disposed) throw new Error('ActorPreviewRenderer is disposed');
      gltf = await createGLTFLoader(manager).parseAsync(bytes, new URL('.', modelURL).href);
      if (this._disposed) throw new Error('ActorPreviewRenderer is disposed');
      this._initialize();
      scene = new THREE.Scene();
      // A mid-gray studio keeps white source materials readable without
      // recoloring them; the environment still supplies metallic reflections.
      scene.background = new THREE.Color(0xaeb2b6);
      scene.environment = this._environment.texture;
      scene.add(new THREE.HemisphereLight(0xffffff, 0x8a9098, 1.1));
      const light = new THREE.DirectionalLight(0xffffff, 2.0);
      light.position.set(3, 6, 4);
      scene.add(light);
      const wrapper = new THREE.Group();
      if (metadata.world_from_asset != null) {
        const values = metadata.world_from_asset.flat();
        if (values.length !== 16 || !values.every(Number.isFinite)) throw new Error('Invalid world_from_asset matrix');
        wrapper.matrix.set(...values);
        wrapper.matrixAutoUpdate = false;
      }
      wrapper.add(gltf.scene);
      scene.add(wrapper);
      scene.updateMatrixWorld(true);
      const materials = new Set();
      const textures = new Set();
      gltf.scene.traverse(object => {
        if (object.isMesh) {
          diagnostics.meshCount++;
          diagnostics.vertices += object.geometry?.attributes.position?.count || 0;
          if (object.isSkinnedMesh) diagnostics.skinnedMeshes++;
        }
        for (const material of Array.isArray(object.material) ? object.material : [object.material]) {
          if (!material) continue;
          materials.add(material);
          for (const value of Object.values(material)) if (value?.isTexture) textures.add(value);
        }
      });
      diagnostics.materialCount = materials.size;
      diagnostics.texturedMaterialCount = [...materials].filter(material => Object.values(material).some(value => value?.isTexture)).length;
      diagnostics.metallicMaterialCount = [...materials].filter(material => material.metalness > 0).length;
      diagnostics.textureCount = textures.size;
      const box = new THREE.Box3().setFromObject(wrapper, true);
      if (box.isEmpty()) throw new Error('Actor asset has no renderable bounds');
      const center = box.getCenter(new THREE.Vector3());
      const radius = box.getSize(new THREE.Vector3()).length() / 2;
      if (!Number.isFinite(radius) || radius <= 0 || !center.toArray().every(Number.isFinite)) {
        throw new Error('Actor asset has invalid bounds');
      }
      // Fit the camera only: source scale, pose, skeleton and internal axes remain intact.
      const camera = new THREE.PerspectiveCamera(35, 1, radius / 1000, radius * 30);
      const distance = radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.12;
      camera.position.copy(center).addScaledVector(new THREE.Vector3(1, 0.65, 1.4).normalize(), distance);
      camera.lookAt(center);
      camera.updateProjectionMatrix();
      this._renderer.render(scene, camera);
      const blob = await new Promise((resolve, reject) => this._renderer.domElement.toBlob(
        result => result ? resolve(result) : reject(new Error('Could not encode actor thumbnail')), 'image/png'));
      if (this._disposed) throw new Error('ActorPreviewRenderer is disposed');
      objectURL = URL.createObjectURL(blob);
      const result = {url: objectURL, width: this.size, height: this.size, key, diagnostics,
        materialCount: diagnostics.materialCount, texturedMaterialCount: diagnostics.texturedMaterialCount,
        skinnedMeshes: diagnostics.skinnedMeshes, vertices: diagnostics.vertices};
      this._cache.set(key, result);
      objectURL = null;
      while (this._cache.size > this.maxEntries) {
        const oldest = this._cache.keys().next().value;
        URL.revokeObjectURL(this._cache.get(oldest).url);
        this._cache.delete(oldest);
        this._counts.evictions++;
      }
      this._counts.renders++;
      return result;
    } finally {
      if (objectURL) URL.revokeObjectURL(objectURL);
      if (gltf) disposeRoots(gltf.scenes || [gltf.scene]);
      scene?.clear();
      this._renderer?.renderLists.dispose();
      if (this._controller === controller) this._controller = null;
    }
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._controller?.abort();
    for (const result of this._cache.values()) URL.revokeObjectURL(result.url);
    this._cache.clear();
    this._environment?.dispose();
    this._environment = null;
    this._renderer?.dispose();
    this._renderer?.forceContextLoss();
    this._renderer = null;
  }
}
