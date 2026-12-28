"""Selection owns material variants while source assets and leases stay shared."""
import pytest

from test_editor_actor_models import node_check


# Small object/material fixtures exercise the real viewport owner's methods.
# They allocate no renderer, network connection, native model or sensor data.
FIXTURE = r'''
const counters={clones:0,variantsDisposed:0,sourceDisposed:0,texturesDisposed:0,geometryDisposed:0,fetches:0};
class Color {
 constructor(value=0) {
  this.isColor=true;
  const linear=v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4;
  this.r=linear((value>>16&255)/255);this.g=linear((value>>8&255)/255);this.b=linear((value&255)/255);
 }
 copy(other){this.r=other.r;this.g=other.g;this.b=other.b;return this;}
 clone(){return new Color().copy(this);}
 multiplyScalar(value){this.r*=value;this.g*=value;this.b*=value;return this;}
 add(other){this.r+=other.r;this.g+=other.g;this.b+=other.b;return this;}
 lerp(other,t){this.r+=(other.r-this.r)*t;this.g+=(other.g-this.g)*t;this.b+=(other.b-this.b)*t;return this;}
 toArray(){return [this.r,this.g,this.b];}
}
class Vector {copy(other){Object.assign(this,other);return this;}}
class Matrix {constructor(){this.elements=Array(16).fill(0);}set(...values){this.values=values;return this;}}
class Group {
 constructor(){this.children=[];this.userData={};this.position=new Vector();this.quaternion=new Vector();this.scale=new Vector();this.matrix=new Matrix();this.visible=true;}
 add(child){this.children.push(child);child.parent=this;return this;}
 traverse(callback){callback(this);for(const child of this.children)child.traverse?child.traverse(callback):callback(child);}
 removeFromParent(){if(this.parent)this.parent.children=this.parent.children.filter(child=>child!==this);this.parent=null;}
}
globalThis.THREE={Color,Group};
globalThis.fetch=()=>{counters.fetches++;throw Error('selection triggered a download');};
globalThis.cloneSkeleton=source=>source.cloneModel();
const texture={isTexture:true,dispose(){counters.texturesDisposed++;}};
const geometry={attributes:{position:{count:3}},dispose(){counters.geometryDisposed++;}};
function material({basic=false,shader=false,intensity=.4}={}){
 const value={isMeshBasicMaterial:basic,isShaderMaterial:shader,color:new Color(0x5b86a0),map:texture,
  emissiveMap:texture,opacity:.73,transparent:true,depthTest:true,depthWrite:false,
  dispose(){counters.sourceDisposed++;},
  clone(){
   counters.clones++;
   return {...this,color:this.color.clone(),...(this.emissive?{emissive:this.emissive.clone()}:{}),
    dispose(){counters.variantsDisposed++;}};
  }};
 if(!basic){value.emissive=new Color(0x112233);value.emissiveIntensity=intensity;}
 return value;
}
function sourceModel(materials){
 const root=new Group();
 for(const value of materials)root.add({isMesh:true,geometry,material:value,userData:{}});
 root.cloneModel=()=>{
  const clone=new Group();
  for(const mesh of root.children)clone.add({...mesh,userData:{}});
  return clone;
 };
 return root;
}
const identity=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
function owner(){return new ActorViewportModels({group:new Group(),resolveMetadata:async()=>({actors:[]})});}
function entry(models,source,key='shared',refs=1){
 const result={key,refs,bytes:10,roots:[source],model:source,
  description:{meshes:source.children.length,triangles:source.children.length,geometries:1}};
 models._cache.set(key,result);return result;
}
function item(index=0,kind='object',node=new Group()){
 node.userData.selection={type:'actor',kind,index};
 return {kind,index,node,a:{name:`${kind}-${index}`}};
}
function instantiate(models,current,asset){
 const binding={key:`${current.kind}:${current.index}`,item:current,status:'loading',root:null,entry:null,meshes:[]};
 models._bindings.set(binding.key,binding);
 models._instantiate(binding,asset,{appearance:{world_from_asset:identity}});
 return binding;
}
function almost(actual,expected){assert.ok(Math.abs(actual-expected)<1e-12,`${actual} != ${expected}`);}
'''


def test_shared_actor_source_and_sibling_are_unchanged_and_restore_exactly():
    node_check(FIXTURE + r'''
const models=owner(),original=material(),before=original.emissive.toArray();
const source=sourceModel([original]),asset=entry(models,source,'same',2);
const first=instantiate(models,item(0),asset),second=instantiate(models,item(1),asset);
models.setSelected({kind:'object',index:0});
const selected=first.meshes[0].material;
assert.notEqual(selected,original);assert.equal(second.meshes[0].material,original);
assert.equal(source.children[0].material,original);assert.deepEqual(original.emissive.toArray(),before);
for(const key of ['map','emissiveMap','opacity','transparent','depthTest','depthWrite'])assert.equal(selected[key],original[key]);
assert.equal(models.stats.entries[0].selected,true);assert.equal(models.stats.entries[0].highlightMaterials,1);
assert.equal(models.stats.entries[1].selected,false);assert.equal(models.stats.entries[1].highlightMaterials,0);
models.setSelected({kind:'object',index:1});
assert.equal(first.meshes[0].material,original);assert.notEqual(second.meshes[0].material,original);
assert.equal(counters.variantsDisposed,1);assert.equal(counters.sourceDisposed,0);
models.setSelected(null);
assert.equal(second.meshes[0].material,original);assert.equal(counters.variantsDisposed,2);
assert.equal(counters.texturesDisposed,0);assert.equal(counters.geometryDisposed,0);
models.dispose();assert.equal(counters.sourceDisposed,1);assert.equal(counters.texturesDisposed,1);
assert.equal(counters.geometryDisposed,1);assert.equal(counters.variantsDisposed,2);
''')


def test_material_arrays_and_repeated_materials_restore_original_array_identity():
    node_check(FIXTURE + r'''
const models=owner(),standard=material(),basic=material({basic:true}),shader=material({shader:true});
shader.clone=()=>{throw Error('unsupported shader was cloned');};
const original=[standard,basic,standard,shader];
const binding=instantiate(models,item(0),entry(models,sourceModel([original,standard,basic])));
models.setSelected({kind:'object',index:0});
const selected=binding.meshes[0].material;
assert.notEqual(selected,original);assert.equal(selected[0],selected[2]);assert.equal(selected[3],shader);
assert.equal(selected[0],binding.meshes[1].material);assert.equal(selected[1],binding.meshes[2].material);
assert.equal(models.stats.entries[0].highlightMaterials,2);assert.equal(counters.clones,2);
assert.equal(original[0],standard);assert.equal(original[1],basic);
models.setSelected(null);
assert.equal(binding.meshes[0].material,original);assert.equal(binding.meshes[1].material,standard);
assert.equal(binding.meshes[2].material,basic);assert.equal(counters.variantsDisposed,2);
models.dispose();
''')


@pytest.mark.parametrize('intensity', [0, .4, 2.5])
def test_subtle_emissive_adds_to_original_light_and_preserves_source_intensity(intensity):
    node_check(FIXTURE + r'''
const models=owner(),original=material({intensity:INTENSITY}),source=original.emissive.toArray();
const binding=instantiate(models,item(),entry(models,sourceModel([original])));
models.setSelected({kind:'object',index:0});
const selected=binding.meshes[0].material,amber=new Color(0xffb74d).toArray();
selected.emissive.toArray().forEach((value,i)=>almost(value,source[i]*INTENSITY+amber[i]*.06));
assert.equal(selected.emissiveIntensity,1);assert.equal(original.emissiveIntensity,INTENSITY);
models.setSelected(null);assert.equal(binding.meshes[0].material,original);
assert.deepEqual(original.emissive.toArray(),source);models.dispose();
'''.replace('INTENSITY', str(intensity)))


def test_basic_tint_is_small_and_unsupported_shaders_remain_original():
    node_check(FIXTURE + r'''
const models=owner(),basic=material({basic:true}),shader=material({shader:true});
const before=basic.color.clone(),binding=instantiate(models,item(),entry(models,sourceModel([basic,shader])));
models.setSelected({kind:'object',index:0});
const expected=before.clone().lerp(new Color(0xffb74d),.06);
assert.deepEqual(binding.meshes[0].material.color.toArray(),expected.toArray());
assert.equal(binding.meshes[1].material,shader);assert.equal(counters.clones,1);
assert.deepEqual(basic.color.toArray(),before.toArray());
models.setSelected(null);assert.equal(binding.meshes[0].material,basic);models.dispose();
''')


def test_repeated_selection_and_frame_updates_do_not_clone_download_or_decode():
    node_check(FIXTURE + r'''
const models=owner(),original=material(),binding=instantiate(models,item(),entry(models,sourceModel([original])));
models.setSelected({kind:'object',index:0});const selected=binding.meshes[0].material;
for(let n=0;n<100;n++){
 models.setSelected({kind:'object',index:0});models.update(n);
 assert.equal(binding.meshes[0].material,selected);
}
models.setVisible(false);models.setVisible(true);
assert.equal(counters.clones,1);assert.equal(counters.fetches,0);
assert.equal(models.stats.metadataRequests,0);assert.equal(models.stats.downloads,0);assert.equal(models.stats.decodes,0);
models.setSelected(null);models.setSelected(null);assert.equal(counters.variantsDisposed,1);
models.dispose();models.dispose();assert.equal(counters.variantsDisposed,1);
''')


def test_invalid_selection_keeps_current_material_and_owned_variants():
    node_check(FIXTURE + r'''
const models=owner(),binding=instantiate(models,item(),entry(models,sourceModel([material()])));
models.setSelected({kind:'object',index:0});const selected=binding.meshes[0].material;
for(const bad of [{kind:'bad',index:0},{kind:'human',index:-1},{kind:'object',index:.5},{kind:'object',index:'0'},{}]){
 assert.throws(()=>models.setSelected(bad),/selection/);
 assert.equal(binding.meshes[0].material,selected);assert.equal(models._selectedKey,'object:0');
}
assert.equal(counters.clones,1);assert.equal(counters.variantsDisposed,0);models.dispose();
''')


def test_human_and_object_with_same_index_have_independent_selection_identity():
    node_check(FIXTURE + r'''
const models=owner(),original=material(),asset=entry(models,sourceModel([original]),'same',2);
const object=instantiate(models,item(0,'object'),asset),human=instantiate(models,item(0,'human'),asset);
models.setSelected({kind:'human',index:0});
assert.equal(object.meshes[0].material,original);assert.notEqual(human.meshes[0].material,original);
assert.equal(models.stats.entries[0].selected,false);assert.equal(models.stats.entries[1].selected,true);
models.setSelected({kind:'object',index:0});
assert.notEqual(object.meshes[0].material,original);assert.equal(human.meshes[0].material,original);
models.dispose();assert.equal(counters.variantsDisposed,2);
''')


def test_selection_before_async_asset_load_and_handle_redraw_stays_on_same_instance():
    node_check(FIXTURE + r'''
const models=owner(),original=material(),asset=entry(models,sourceModel([original]));
let finish,requests=0;
models.resolveMetadata=()=>{requests++;return new Promise(resolve=>finish=resolve);};
models._acquire=async()=>asset;
const first=item(),loading=models.sync([first],{contextKey:'room:d1',appearanceKey:'same'});
models.setSelected({kind:'object',index:0});
assert.equal(models.stats.entries[0].selected,true);assert.equal(models.stats.entries[0].highlightMaterials,0);
finish({actors:[{kind:'object',index:0,appearance:{world_from_asset:identity}}]});
await loading;
const binding=models._bindings.get('object:0'),selected=binding.meshes[0].material;
assert.notEqual(selected,original);assert.equal(counters.clones,1);
const next=item();await models.sync([next],{contextKey:'room:d1',appearanceKey:'same'});
assert.equal(binding.item,next);assert.equal(binding.meshes[0].material,selected);
assert.equal(first.node.userData.modelReady,false);assert.equal(next.node.userData.modelReady,true);
assert.equal(counters.clones,1);assert.equal(requests,1);models.dispose();
assert.equal(counters.variantsDisposed,1);
''')


def test_appearance_replacement_restores_old_instance_and_selects_new_model():
    node_check(FIXTURE + r'''
const models=owner(),original=material(),oldAsset=entry(models,sourceModel([original]),'old');
models._appearanceKey='old-appearance';models._metadata={actors:[]};
const old=instantiate(models,item(),oldAsset),oldMesh=old.meshes[0];
models.setSelected({kind:'object',index:0});
const nextMaterial=material(),nextAsset=entry(models,sourceModel([nextMaterial]),'new');
models.resolveMetadata=async()=>({actors:[{kind:'object',index:0,appearance:{world_from_asset:identity}}]});
models._acquire=async()=>nextAsset;
await models.sync([item()],{contextKey:'room:d1',appearanceKey:'new-appearance'});
assert.equal(oldMesh.material,original);assert.equal(counters.variantsDisposed,1);assert.equal(oldAsset.refs,0);
const current=models._bindings.get('object:0');
assert.notEqual(current.meshes[0].material,nextMaterial);assert.equal(models._selectedKey,'object:0');
assert.equal(models.stats.entries[0].selected,true);assert.equal(models.stats.entries[0].highlightMaterials,1);
models.clear();assert.equal(counters.variantsDisposed,2);assert.equal(models._selectedKey,null);
assert.equal(nextAsset.refs,0);assert.equal(models.stats.bindings,0);models.dispose();
''')


def test_changed_selection_while_assets_load_only_highlights_latest_actor():
    node_check(FIXTURE + r'''
const models=owner(),original=material(),asset=entry(models,sourceModel([original]),'same',2);
let finish;models.resolveMetadata=()=>new Promise(resolve=>finish=resolve);models._acquire=async()=>asset;
const pending=models.sync([item(0),item(1)],{contextKey:'room:d1',appearanceKey:'same'});
models.setSelected({kind:'object',index:0});models.setSelected({kind:'object',index:1});
finish({actors:[0,1].map(index=>({kind:'object',index,appearance:{world_from_asset:identity}}))});
await pending;
assert.equal(models._bindings.get('object:0').meshes[0].material,original);
assert.notEqual(models._bindings.get('object:1').meshes[0].material,original);
assert.equal(counters.clones,1);models.dispose();assert.equal(counters.variantsDisposed,1);
''')


def test_clear_and_dispose_during_pending_load_cannot_restore_stale_selection():
    node_check(FIXTURE + r'''
for(const action of ['clear','dispose']){
 const models=owner();let finish;
 models.resolveMetadata=()=>new Promise(resolve=>finish=resolve);
 const pending=models.sync([item()],{contextKey:'old',appearanceKey:'old'});
 models.setSelected({kind:'object',index:0});models[action]();
 finish({actors:[{kind:'object',index:0,appearance:{appearance_key:'late'}}]});
 await pending;
 assert.equal(models.stats.bindings,0);assert.equal(models._selectedKey,null);
 assert.equal(models.stats.decodes,0);models.dispose();
}
assert.equal(counters.clones,0);assert.equal(counters.fetches,0);
''')
