/** Isolated top-down original-scene renderer; does not modify the editor view. */
import * as THREE from 'three';
import { createGLTFLoader } from './gltf_compat.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';

function transform(object, authored, world) {
  if (world) {
    object.matrix.fromArray(world.flat()).transpose();
    object.matrixAutoUpdate = false;
  } else if (authored) {
    if (authored.position) object.position.fromArray(authored.position);
    if (authored.quaternion_xyzw) object.quaternion.fromArray(authored.quaternion_xyzw);
    if (authored.scale) object.scale.fromArray(authored.scale);
  }
  object.updateMatrixWorld(true);
}

function disposeRoot(root) {
  const disposed = new Set();
  root.traverse(node => {
    if (node.userData.overviewSplats) { node.dispose(); return; }
    for (const resource of [node.geometry, ...(Array.isArray(node.material) ? node.material : [node.material])]) {
      if (!resource || disposed.has(resource)) continue;
      disposed.add(resource);
      for (const value of Object.values(resource)) {
        if (value?.isTexture && !disposed.has(value)) { disposed.add(value); value.dispose(); }
      }
      resource.dispose?.();
    }
  });
  root.removeFromParent();
}

function resourceManager(metadata, resources) {
  const manager = new THREE.LoadingManager();
  manager.setURLModifier(url => {
    for (const [uri, key] of Object.entries(resources || {})) {
      if (url === uri || url.endsWith(`/${uri}`)) {
        if (!metadata[key]) throw new Error(`Missing original scene resource ${key}`);
        return metadata[key];
      }
    }
    return url;
  });
  return manager;
}

export class OverviewSceneRenderer {
  constructor({canvas, width = 1000, height = 1000}) {
    if (!canvas) throw new Error('OverviewSceneRenderer requires a canvas');
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: false, preserveDrawingBuffer: true});
    this.renderer.setPixelRatio(1);
    this.renderer.localClippingEnabled = true;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1;
    this.renderer.setClearColor(0xf4f5f7, 1);
    const gl = this.renderer.getContext();
    const debug = gl.getExtension('WEBGL_debug_renderer_info');
    this.graphicsInfo = {vendor: gl.getParameter(debug ? debug.UNMASKED_VENDOR_WEBGL : gl.VENDOR),
      renderer: gl.getParameter(debug ? debug.UNMASKED_RENDERER_WEBGL : gl.RENDERER),
      version: gl.getParameter(gl.VERSION)};
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xf4f5f7);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xd5d5df, 2));
    const sun = new THREE.DirectionalLight(0xffffff, 3);
    sun.position.set(10, 30, 15);
    this.scene.add(sun);
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, .01, 10000);
    this.camera.up.set(0, 0, -1);
    this.root = null;
    this.spark = null;
    this.splats = null;
    this.cutUniform = null;
    this.pixelStats = null;
    this._disposed = false;
    this._loaded = false;
    this._loadPromise = null;
    this._resize(width, height);
  }

  _resize(width, height) {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
      throw new Error('Overview dimensions must be positive integer pixels');
    }
    this.width = width;
    this.height = height;
    this.renderer.setSize(width, height, false);
  }

  _frame({bounds_xz, floor_y, cut_y, width = this.width, height = this.height}) {
    if (!Array.isArray(bounds_xz) || bounds_xz.length !== 2 || bounds_xz.some(p => !Array.isArray(p) || p.length !== 2) ||
        !bounds_xz.flat().every(Number.isFinite) || !Number.isFinite(floor_y) || !Number.isFinite(cut_y) || cut_y <= floor_y) {
      throw new Error('Finite XZ bounds and floor_y < cut_y are required');
    }
    const [[xmin, zmin], [xmax, zmax]] = bounds_xz;
    if (xmax <= xmin || zmax <= zmin) throw new Error('Overview bounds must have positive width and depth');
    this._resize(width, height);
    const aspect = width / height;
    const spanX = Math.max(xmax - xmin, (zmax - zmin) * aspect);
    const spanZ = spanX / aspect;
    Object.assign(this.camera, {left: -spanX / 2, right: spanX / 2, top: spanZ / 2, bottom: -spanZ / 2});
    this.camera.position.set((xmin + xmax) / 2, Math.max(floor_y, cut_y) + 100, (zmin + zmax) / 2);
    this.camera.lookAt((xmin + xmax) / 2, floor_y, (zmin + zmax) / 2);
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld(true);
    this.floorY = floor_y;
    this.cutY = cut_y;
    this.clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), cut_y);
  }

  async _bytes(url, signal) {
    if (!url) throw new Error('Original scene asset URL is missing');
    const response = await fetch(url, {signal});
    if (!response.ok) throw new Error(`Original scene asset returned HTTP ${response.status}`);
    return new Uint8Array(await response.arrayBuffer());
  }

  async load(metadata, framing) {
    if (this._disposed) throw new Error('Overview renderer is disposed');
    if (this._loadPromise) throw new Error('An overview asset load is already running');
    this._loaded = false;
    this._frame(framing);
    if (this.root) disposeRoot(this.root);
    this.root = null;
    if (this.spark) { this.spark.removeFromParent(); this.spark.dispose?.(); this.spark = null; }
    this.splats = null;
    this.cutUniform = null;
    this.pixelStats = null;
    this._controller = new AbortController();
    this._loadPromise = this._load(metadata, this._controller.signal);
    try { await this._loadPromise; }
    finally { this._loadPromise = null; }
    return this;
  }

  async _load(metadata, signal) {
    const root = new THREE.Group();
    try {
      const stage = new THREE.Group();
      root.add(stage);
      transform(stage, metadata.transform, metadata.world_from_asset);
      if (metadata.scene_kind === 'gaussian') {
        await this._loadGaussian(stage, metadata, signal);
      } else if (metadata.scene_kind === 'mesh') {
        const cache = new Map();
        const loadMesh = async (url, fileType, resources = metadata.resource_assets || {}) => {
          const key = JSON.stringify([url, fileType, resources]);
          if (cache.has(key)) return (await cache.get(key)).clone(true);
          const pending = (async () => {
            const bytes = await this._bytes(url, signal);
            if (fileType === 'ply') {
              const geometry = new PLYLoader().parse(bytes.buffer);
              geometry.computeVertexNormals();
              return new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
                color: geometry.hasAttribute('color') ? 0xffffff : 0xb8c5bf,
                vertexColors: geometry.hasAttribute('color'), roughness: 1, side: THREE.DoubleSide
              }));
            }
            const loader = createGLTFLoader(resourceManager(metadata, resources));
            const gltf = await loader.parseAsync(bytes.buffer, new URL('.', new URL(url, location.href)).href);
            return gltf.scene;
          })();
          cache.set(key, pending);
          return pending;
        };
        stage.add(await loadMesh(metadata.scene_url, metadata.file_type));
        for (const instance of metadata.instances || []) {
          const group = new THREE.Group();
          root.add(group);
          transform(group, instance.transform, instance.world_from_asset);
          const content = new THREE.Group();
          group.add(content);
          transform(content, instance.content_transform);
          content.add(await loadMesh(metadata[instance.asset_key], instance.file_type, instance.resource_assets || {}));
        }
        // Match the editor's texture view: scanned colour maps already contain
        // illumination. The glTF default metallic response without an IBL
        // environment makes some valid source floors almost black.
        const textures = new Map();
        const textureView = original => {
          if (!original) return original;
          if (textures.has(original)) return textures.get(original);
          const material = new THREE.MeshBasicMaterial({
            name: `${original.name || 'scene'} · source texture`,
            color: original.color?.clone() || 0xffffff, map: original.map,
            alphaMap: original.alphaMap, alphaTest: original.alphaTest,
            opacity: original.opacity, transparent: original.transparent,
            side: THREE.DoubleSide, vertexColors: original.vertexColors,
            depthTest: original.depthTest, depthWrite: original.depthWrite,
            toneMapped: false, clippingPlanes: [this.clipPlane]
          });
          textures.set(original, material);
          original.dispose(); // Referenced textures now belong to textureView.
          return material;
        };
        root.traverse(node => {
          if (!node.isMesh || !node.material) return;
          node.material = Array.isArray(node.material) ? node.material.map(textureView) : textureView(node.material);
        });
        this.meshShading = 'source_texture_unlit_v1';
      } else {
        throw new Error(`Unsupported original scene kind: ${metadata.scene_kind}`);
      }
      if (this._disposed) throw new Error('Overview renderer was disposed during asset loading');
      root.updateMatrixWorld(true);
      this.scene.add(root);
      this.root = root;
      await this.renderer.compileAsync(this.scene, this.camera);
      this._loaded = true;
    } catch (error) {
      disposeRoot(root);
      throw error;
    }
  }

  async _loadGaussian(stage, metadata, signal) {
    // API pinned by official @sparkjsdev/spark v2.1.0 source: worldModifier
    // receives already transformed world-space GSplat centers.
    const {SplatMesh, SparkRenderer, dyno} = await import('@sparkjsdev/spark');
    const ceiling = this.cutUniform = new dyno.DynoFloat({value: this.cutY});
    const clip = new dyno.Dyno({
      inTypes: {gsplat: dyno.Gsplat, cutY: 'float'},
      outTypes: {gsplat: dyno.Gsplat},
      inputs: {cutY: ceiling},
      statements: ({inputs: i, outputs: o}) => [
        `${o.gsplat} = ${i.gsplat};`,
        `if (${i.gsplat}.center.y > ${i.cutY}) { ${o.gsplat}.rgba = vec4(0.0); ${o.gsplat}.scales = vec3(0.0); ${o.gsplat}.flags = 0u; }`
      ]
    });
    this.spark = new SparkRenderer({renderer: this.renderer, autoUpdate: false,
      minSortIntervalMs: 0, enableLod: false, sortRadial: false, maxStdDev: 2.5});
    this.scene.add(this.spark);
    const bytes = await this._bytes(metadata.scene_url, signal);
    const splats = new SplatMesh({fileBytes: bytes, fileType: metadata.file_type || 'ply',
      covSplats: false, worldModifier: clip});
    splats.userData.overviewSplats = true;
    stage.add(splats);
    this.splats = splats;
    await splats.initialized;
    splats.updateGenerator();
  }

  async _prepareSplats() {
    // No animation loop or competing automatic update: awaiting this explicit
    // update includes initial GPU readback/sort before the final framebuffer.
    this.camera.updateMatrixWorld(true);
    this.renderer.getDrawingBufferSize(this.spark.renderSize);
    await this.spark.update({scene: this.scene, camera: this.camera});
    if (!(this.spark.activeSplats > 0)) throw new Error('Spark overview has no active original-scene splats');
  }

  setCutHeight(cutY) {
    if (this._disposed) throw new Error('Overview renderer is disposed');
    if (!Number.isFinite(cutY) || !Number.isFinite(this.floorY) || cutY <= this.floorY) {
      throw new Error('Cut height must be finite and greater than the loaded floor_y');
    }
    this.cutY = cutY;
    this.clipPlane.constant = cutY;
    if (this.cutUniform) {
      // DynoUniform.update reads .value; updateGenerator marks the next manual
      // Spark update dirty, so a new sorted framebuffer uses the changed cut.
      this.cutUniform.value = cutY;
      this.splats?.updateGenerator();
    }
    this.pixelStats = null;
    return this;
  }

  worldToPixel(xyz) {
    if (!Array.isArray(xyz) || xyz.length !== 3 || !xyz.every(Number.isFinite)) throw new Error('worldToPixel requires finite XYZ');
    const p = new THREE.Vector3(...xyz).project(this.camera);
    return [(p.x + 1) * this.width / 2, (1 - p.y) * this.height / 2];
  }

  async render() {
    if (this._loadPromise) await this._loadPromise;
    if (this._disposed || !this._loaded) throw new Error('Load an original scene before rendering the overview');
    this.scene.updateMatrixWorld(true);
    if (this.spark) await this._prepareSplats();
    this.renderer.setRenderTarget(null);
    this.renderer.render(this.scene, this.camera);
    this._assertNonblank();
    return this.canvas;
  }

  _assertNonblank() {
    const gl = this.renderer.getContext();
    if (gl.isContextLost()) throw new Error('Overview WebGL context was lost');
    const pixels = new Uint8Array(this.width * this.height * 4);
    gl.readPixels(0, 0, this.width, this.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    // Compare actual pixel channels rather than assuming a tone-mapped clear
    // RGB. Statistics remain scalar; no pixel buffers are retained or exported.
    const min = [255, 255, 255], max = [0, 0, 0];
    let different = 0;
    for (let i = 0; i < pixels.length; i += 4) {
      for (let channel = 0; channel < 3; channel++) {
        min[channel] = Math.min(min[channel], pixels[i + channel]);
        max[channel] = Math.max(max[channel], pixels[i + channel]);
      }
      if (pixels[i] !== pixels[0] || pixels[i + 1] !== pixels[1] || pixels[i + 2] !== pixels[2]) different++;
    }
    this.pixelStats = {min, max, uniform: different === 0, pixel_count: this.width * this.height,
      distinct_from_first_pixel_fraction: different / (this.width * this.height),
      scope: 'RGB channels in [0,255]; reference is the first framebuffer pixel, not a claimed background mask.'};
    if (this.pixelStats.uniform) throw new Error('Original-scene overview rendered a blank uniform framebuffer');
  }

  dispose() {
    this._disposed = true;
    this._loaded = false;
    this._controller?.abort();
    if (this.root) disposeRoot(this.root);
    this.root = null;
    this.splats = null;
    this.cutUniform = null;
    this.pixelStats = null;
    if (this.spark) { this.spark.removeFromParent(); this.spark.dispose?.(); this.spark = null; }
    this.renderer.dispose();
  }
}
