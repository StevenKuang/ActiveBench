"""CPU contracts for legacy unlit declarations and loader registration order."""
import base64
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest


FAKE_LOADER = r"""
const UNLIT_NAME = 'KHR_materials_unlit';
class GLTFLoader {
  constructor(manager) { this.manager = manager; this.pluginCallbacks = []; }
  register(callback) { this.pluginCallbacks.push(callback); return this; }
  async parseAsync(bytes, path) {
    this.input = bytes; this.path = path;
    const view = new DataView(bytes);
    // Decode the JSON chunk only. Like Three r180, material handlers are
    // installed after synchronous plugin factories have seen parser.json.
    const json = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, view.getUint32(12, true))));
    const parser = this.parser = {json};
    const plugins = this.plugins = [];
    for (const callback of this.pluginCallbacks) plugins.push(callback(parser));
    const handlers = this.handlers = {};
    for (const name of json.extensionsUsed || []) {
      if (name === UNLIT_NAME) handlers[name] = {getMaterialType: () => 'MeshBasicMaterial'};
    }
    const types = (json.materials || []).map(material => material.extensions?.[UNLIT_NAME] ?
      handlers[UNLIT_NAME].getMaterialType() : 'MeshStandardMaterial');
    return {types, parser};
  }
}
"""


def node_check(program):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for glTF compatibility contracts')
    source = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/gltf_compat.js'
    body = re.sub(r'^import .+;\n', '', source.read_text(), flags=re.MULTILINE)
    module = 'data:text/javascript;base64,' + base64.b64encode((FAKE_LOADER + body).encode()).decode()
    code = r"""
import assert from 'node:assert/strict';
const {createGLTFLoader,repairUnlitMaterialDeclaration} = await import(process.argv[1]);
const U='KHR_materials_unlit';
function glb(json) {
  const encoded=new TextEncoder().encode(JSON.stringify(json)), size=Math.ceil(encoded.length/4)*4;
  const binary=new Uint8Array([1,2,3,4,255,254,253,252]);
  const bytes=new ArrayBuffer(12+8+size+8+binary.length), view=new DataView(bytes);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,bytes.byteLength,true);
  view.setUint32(12,size,true);view.setUint32(16,0x4e4f534a,true);
  new Uint8Array(bytes,20,size).fill(32);new Uint8Array(bytes,20,encoded.length).set(encoded);
  view.setUint32(20+size,binary.length,true);view.setUint32(24+size,0x004e4942,true);
  new Uint8Array(bytes,28+size,binary.length).set(binary);
  return bytes;
}
""" + program
    result = subprocess.run([node, '--input-type=module', '-e', code, module],
                            text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout) if result.stdout else None


def test_missing_declaration_reaches_official_handler_before_material_load():
    node_check(r"""
const json={asset:{version:'2.0'},materials:[{pbrMetallicRoughness:{baseColorFactor:[.2,.3,.4,.5]},extensions:{[U]:{}}}]};
const bytes=glb(json), before=new Uint8Array(bytes).slice(), manager={name:'same-origin allowlist'};
const loader=createGLTFLoader(manager), baseline=createGLTFLoader(manager);
baseline.pluginCallbacks=[];
await assert.rejects(baseline.parseAsync(bytes,'/original/'),/getMaterialType/);
const result=await loader.parseAsync(bytes,'/original/');
assert.deepEqual(result.types,['MeshBasicMaterial']);
assert.equal(loader.manager,manager);assert.equal(loader.input,bytes);assert.equal(loader.path,'/original/');
assert.deepEqual(new Uint8Array(bytes),before);
assert.deepEqual(result.parser.json,{...json,extensionsUsed:[U]});
assert.equal(json.extensionsUsed,undefined);
assert.equal(loader.plugins[0].name,'CAMPAIGN_EDITOR_material_declaration_repair');
""")


def test_materials_payload_binary_references_and_unknown_extensions_are_preserved():
    node_check(r"""
const used=['VENDOR_material','KHR_texture_transform'];
const required=['VENDOR_required'];
const json={asset:{version:'2.0'},extensionsUsed:used,extensionsRequired:required,
 extensions:{VENDOR_material:{source:'keep'}},buffers:[{byteLength:8}],bufferViews:[{buffer:0,byteOffset:4,byteLength:4}],
 images:[{bufferView:0,mimeType:'image/png'}],nodes:[{translation:[1,2,3],extras:{keep:true}}],
 materials:[{name:'unlit',extensions:{[U]:{},VENDOR_material:{keep:42}},alphaMode:'BLEND',doubleSided:true,
  pbrMetallicRoughness:{baseColorFactor:[.1,.2,.3,.4],baseColorTexture:{index:0,texCoord:1}}}]};
const before=structuredClone(json), materials=json.materials, buffers=json.buffers;
assert.equal(repairUnlitMaterialDeclaration(json),true);
assert.deepEqual(json.extensionsUsed,[...used,U]);assert.deepEqual(used,before.extensionsUsed);
assert.notEqual(json.extensionsUsed,used);assert.equal(json.extensionsRequired,required);
assert.equal(json.materials,materials);assert.equal(json.buffers,buffers);
assert.deepEqual({...json,extensionsUsed:used},before);
const repaired=json.extensionsUsed;
assert.equal(repairUnlitMaterialDeclaration(json),false);assert.equal(json.extensionsUsed,repaired);
""")


@pytest.mark.parametrize('used', [None, False, 1, 'KHR_materials_unlit', {}, ['KHR_materials_unlit', 1]])
def test_malformed_extension_list_is_explicit_without_partial_mutation(used):
    node_check(r"""
const json={extensionsUsed:USED,materials:[{extensions:{[U]:{}}}]}, before=structuredClone(json);
assert.throws(()=>repairUnlitMaterialDeclaration(json),/extensionsUsed must be an array/);
assert.deepEqual(json,before);
""".replace('USED', json.dumps(used)))


def test_valid_and_unrelated_materials_are_noops_and_wrongly_nested_unlit_is_not_moved():
    node_check(r"""
for(const json of [
 {},{materials:[]},{materials:[{pbrMetallicRoughness:{metallicFactor:.7}}]},
 {extensionsUsed:[],materials:[{extensions:{VENDOR_material:{keep:true}}}]},
 {extensionsRequired:[U],materials:[{}]},
 {materials:[{pbrMetallicRoughness:{extensions:{[U]:{}}}}]},
 {materials:[null,{extensions:{[U]:null}},{extensions:{[U]:[]}}]},
 {extensionsUsed:[U,'VENDOR_unknown'],materials:[{extensions:{[U]:{}}}]}
]) {
 const before=structuredClone(json), original=json.extensionsUsed;
 assert.equal(repairUnlitMaterialDeclaration(json),false);
 assert.deepEqual(json,before);assert.equal(json.extensionsUsed,original);
}
const json={extensionsUsed:[U],materials:[{extensions:{[U]:{}}},{pbrMetallicRoughness:{metallicFactor:.7}}]};
const result=await createGLTFLoader().parseAsync(glb(json),'/');
assert.deepEqual(result.types,['MeshBasicMaterial','MeshStandardMaterial']);
assert.deepEqual(result.parser.json,json);
""")


def test_repeated_registration_and_parser_instances_do_not_duplicate_declaration():
    node_check(r"""
const loader=createGLTFLoader(), callback=loader.pluginCallbacks[0];
loader.register(callback);
const descriptor={materials:[{extensions:{[U]:{}}}]};
const bytes=glb(descriptor);
for(let i=0;i<3;i++) {
 const result=await loader.parseAsync(bytes,'/');
 assert.deepEqual(result.parser.json.extensionsUsed,[U]);
 assert.deepEqual(result.types,['MeshBasicMaterial']);
}
assert.equal(descriptor.extensionsUsed,undefined);
assert.equal(callback({json:{materials:[]}}).name,'CAMPAIGN_EDITOR_material_declaration_repair');
""")
