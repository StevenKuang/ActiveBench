/** Reversible, world-space Gaussian cuts for the editor's source scene only.
 * This clips splat centers. It is a presentation aid, not a surface/normal
 * classification or an exact clipping of each anisotropic Gaussian's support.
 */
import * as THREE from 'three';

const FACES = new Set(['auto', 'x+', 'x-', 'z+', 'z-']);
const FLOOR_SIDE_BAND = .1;

function finite(value, label) {
  if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error(`${label} must be finite`);
  return value;
}
function vector(value, label) {
  if (!Array.isArray(value) || value.length !== 3) throw new Error(`${label} must be finite XYZ`);
  return value.map(component => finite(component, label));
}
function boolean(value, label, fallback = false) {
  if (value === undefined) return fallback;
  if (typeof value !== 'boolean') throw new Error(`${label} must be boolean`);
  return value;
}

/** Normalize one view state without inferring room bounds from raw splat tails.
 * Camera movement within an automatic face does not change the cut plane.
 */
export function cutawayParameters(params) {
  if (!params || typeof params !== 'object' || Array.isArray(params)) throw new Error('Cutaway parameters are required');
  const enabled = boolean(params.enabled, 'Cutaway enabled');
  const cropEnabled = boolean(params.cropEnabled, 'Cutaway crop');
  const sideEnabled = boolean(params.sideEnabled, 'Cutaway side');
  const floorY = finite(params.floorY, 'Cutaway floor');
  const roofY = finite(params.roofY, 'Cutaway roof');
  if (!(roofY > floorY + FLOOR_SIDE_BAND)) throw new Error('Cutaway roof must be above the preserved floor band');
  const bounds = params.boundsXZ;
  if (!Array.isArray(bounds) || bounds.length !== 2 || bounds.some(point => !Array.isArray(point) || point.length !== 2)) {
    throw new Error('Cutaway bounds must be [[xmin,zmin],[xmax,zmax]]');
  }
  const boundsXZ = bounds.map(point => point.map(value => finite(value, 'Cutaway bounds')));
  const [[xmin, zmin], [xmax, zmax]] = boundsXZ;
  if (!(xmax > xmin && zmax > zmin)) throw new Error('Cutaway bounds must have positive X and Z spans');
  const sideFace = params.sideFace ?? 'auto';
  if (!FACES.has(sideFace)) throw new Error('Unknown cutaway side face');
  const sideDepth = finite(params.sideDepth ?? .8, 'Cutaway side depth');
  if (!(sideDepth > 0)) throw new Error('Cutaway side depth must be positive');
  const cameraPosition = vector(params.cameraPosition, 'Cutaway camera');
  const target = vector(params.target, 'Cutaway target');
  let face = sideFace;
  if (sideFace === 'auto') {
    const dx = cameraPosition[0] - target[0], dy = cameraPosition[1] - target[1], dz = cameraPosition[2] - target[2];
    const horizontal = Math.hypot(dx, dz);
    if (horizontal < 1e-4 || Math.abs(dy) > 2 * horizontal) face = null;
    else if (Math.abs(dx) >= Math.abs(dz)) face = dx >= 0 ? 'x+' : 'x-';
    else face = dz >= 0 ? 'z+' : 'z-';
  }
  const effectiveSideEnabled = enabled && sideEnabled && face !== null;
  const span = face?.startsWith('x') ? xmax - xmin : zmax - zmin;
  if (effectiveSideEnabled && !(sideDepth < span)) throw new Error('Cutaway side depth must be smaller than the selected scene span');
  let sideNormal = [0, 0, 0], sideThreshold = 0;
  if (face === 'x+') { sideNormal = [1, 0, 0]; sideThreshold = xmax - sideDepth; }
  if (face === 'x-') { sideNormal = [-1, 0, 0]; sideThreshold = -xmin - sideDepth; }
  if (face === 'z+') { sideNormal = [0, 0, 1]; sideThreshold = zmax - sideDepth; }
  if (face === 'z-') { sideNormal = [0, 0, -1]; sideThreshold = -zmin - sideDepth; }
  return {enabled, floorY, roofY, cropEnabled, boundsXZ, sideEnabled, sideFace,
    sideDepth, cameraPosition, target, face, effectiveSideEnabled,
    sideNormal, sideThreshold, floorBandY: floorY + FLOOR_SIDE_BAND};
}

/** CPU reference for cut-plane edge checks; preserves the side-slice floor band. */
export function pointVisibleInCutaway(point, params) {
  const p = vector(point, 'Cutaway point'), cut = cutawayParameters(params);
  if (!cut.enabled) return true;
  if (p[1] > cut.roofY) return false;
  const [[xmin, zmin], [xmax, zmax]] = cut.boundsXZ;
  if (cut.cropEnabled && (p[0] < xmin || p[0] > xmax || p[2] < zmin || p[2] > zmax)) return false;
  if (cut.effectiveSideEnabled && p[1] > cut.floorBandY &&
      cut.sideNormal[0] * p[0] + cut.sideNormal[2] * p[2] > cut.sideThreshold) return false;
  return true;
}

function gpuParameters(cut) {
  if (!cut?.enabled) return {enabled: 0, roofY: 0, cropEnabled: 0,
    cropMin: [0, 0, 0], cropMax: [0, 0, 0], sideEnabled: 0,
    sideNormal: [0, 0, 0], sideThreshold: 0, floorBandY: 0};
  const [[xmin, zmin], [xmax, zmax]] = cut.boundsXZ;
  return {enabled: 1, roofY: cut.roofY, cropEnabled: cut.cropEnabled ? 1 : 0,
    cropMin: cut.cropEnabled ? [xmin, 0, zmin] : [0, 0, 0],
    cropMax: cut.cropEnabled ? [xmax, 0, zmax] : [0, 0, 0],
    sideEnabled: cut.effectiveSideEnabled ? 1 : 0,
    sideNormal: cut.effectiveSideEnabled ? cut.sideNormal : [0, 0, 0],
    sideThreshold: cut.effectiveSideEnabled ? cut.sideThreshold : 0,
    floorBandY: cut.effectiveSideEnabled ? cut.floorBandY : 0};
}

/** Fixed Spark 2.1 dyno graph. Only changed uniform values regenerate splats.
 * The owner passes .modifier as SplatMesh.worldModifier on construction and
 * retains ownership of that mesh and its source buffers throughout this class.
 */
export class GaussianCutaway {
  constructor({dyno}) {
    if (!dyno?.Dyno || !dyno.DynoFloat || !dyno.DynoVec3 || !dyno.Gsplat) throw new Error('Spark dyno support is required');
    this._mesh = null;
    this._params = null;
    this._disposed = false;
    this._versionUpdates = 0;
    this._uniformUpdates = 0;
    this._gpu = gpuParameters(null);
    this._signature = JSON.stringify(this._gpu);
    this._uniforms = Object.fromEntries(Object.entries(this._gpu).map(([key, value]) => [key,
      Array.isArray(value) ? new dyno.DynoVec3({value: new THREE.Vector3(...value)}) : new dyno.DynoFloat({value})]));
    this.modifier = new dyno.Dyno({
      inTypes: {gsplat: dyno.Gsplat, enabled: 'float', roofY: 'float', cropEnabled: 'float',
        cropMin: 'vec3', cropMax: 'vec3', sideEnabled: 'float', sideNormal: 'vec3', sideThreshold: 'float', floorBandY: 'float'},
      outTypes: {gsplat: dyno.Gsplat}, inputs: this._uniforms,
      statements: ({inputs: i, outputs: o}) => {
        if (!i.gsplat || !o.gsplat) return [];
        return [
          `${o.gsplat} = ${i.gsplat};`,
          `if (${i.enabled} > 0.5) {`,
          `  vec3 cutCenter = ${i.gsplat}.center;`,
          `  bool cutHidden = cutCenter.y > ${i.roofY};`,
          `  if (${i.cropEnabled} > 0.5) {`,
          `    cutHidden = cutHidden || cutCenter.x < ${i.cropMin}.x || cutCenter.x > ${i.cropMax}.x || cutCenter.z < ${i.cropMin}.z || cutCenter.z > ${i.cropMax}.z;`,
          `  }`,
          `  if (${i.sideEnabled} > 0.5 && cutCenter.y > ${i.floorBandY}) {`,
          `    cutHidden = cutHidden || dot(${i.sideNormal}, cutCenter) > ${i.sideThreshold};`,
          `  }`,
          `  if (cutHidden) { ${o.gsplat}.flags = 0u; ${o.gsplat}.rgba = vec4(0.0); ${o.gsplat}.scales = vec3(0.0); }`,
          `}`
        ];
      }
    });
  }

  get stats() {
    return {attached: !!this._mesh, disposed: this._disposed,
      versionUpdates: this._versionUpdates, uniformUpdates: this._uniformUpdates,
      enabled: this._params?.enabled ?? false, face: this._params?.face ?? null,
      effectiveSideEnabled: this._params?.effectiveSideEnabled ?? false,
      params: this._params ? structuredClone(this._params) : null};
  }

  _apply(cut) {
    const values = gpuParameters(cut), signature = JSON.stringify(values);
    if (signature === this._signature) return false;
    for (const [key, value] of Object.entries(values)) {
      if (Array.isArray(value)) this._uniforms[key].value.set(...value);
      else this._uniforms[key].value = value;
    }
    this._gpu = values;
    this._signature = signature;
    this._uniformUpdates++;
    return true;
  }

  _markVersion() {
    if (!this._mesh) return;
    this._mesh.updateVersion();
    this._versionUpdates++;
  }

  attach(splats) {
    if (this._disposed) throw new Error('Gaussian cutaway has been disposed');
    if (typeof splats?.updateVersion !== 'function') throw new Error('Gaussian cutaway requires a Spark SplatMesh');
    if (splats === this._mesh) return this.stats;
    this.detach();
    this._mesh = splats;
    this._apply(this._params);
    this._markVersion();
    return this.stats;
  }

  update(params) {
    if (this._disposed) throw new Error('Gaussian cutaway has been disposed');
    const cut = cutawayParameters(params);
    this._params = cut;
    if (this._apply(cut)) this._markVersion();
    return this.stats;
  }

  detach() {
    // Restore the source appearance if a live mesh outlives its view controller.
    if (this._apply(null)) this._markVersion();
    this._mesh = null;
    return this.stats;
  }

  dispose() {
    if (this._disposed) return;
    this.detach();
    this._disposed = true;
  }
}
