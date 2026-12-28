/** Narrow compatibility for legacy glTF material declarations.
 * The parser owns this decoded JSON. Original GLB/JSON bytes and binary chunks
 * remain untouched; the official loader still implements every material.
 */
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const UNLIT = 'KHR_materials_unlit';
const isObject = value => value !== null && typeof value === 'object' && !Array.isArray(value);

/** Add a missing declaration on parser-owned JSON, never move extension data. */
export function repairUnlitMaterialDeclaration(json) {
  if (!isObject(json)) throw new TypeError('glTF descriptor must be an object');
  const used = json.extensionsUsed;
  if (used !== undefined && (!Array.isArray(used) || !used.every(name => typeof name === 'string'))) {
    throw new TypeError('glTF extensionsUsed must be an array of extension names');
  }
  if (used?.includes(UNLIT)) return false;
  const unlit = Array.isArray(json.materials) && json.materials.some(material =>
    isObject(material) && isObject(material.extensions) &&
    Object.prototype.hasOwnProperty.call(material.extensions, UNLIT) &&
    isObject(material.extensions[UNLIT]));
  if (!unlit) return false;
  // Preserve existing declarations and their order without changing a shared
  // input array. Required/unknown extensions and all payloads remain intact.
  json.extensionsUsed = [...(used || []), UNLIT];
  return true;
}

export function createGLTFLoader(manager) {
  return new GLTFLoader(manager).register(parser => {
    // Three r180 invokes plugin factories before installing the built-in
    // handlers from extensionsUsed. beforeRoot would run too late for this.
    repairUnlitMaterialDeclaration(parser.json);
    return {name: 'CAMPAIGN_EDITOR_material_declaration_repair'};
  });
}
