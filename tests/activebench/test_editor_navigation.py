"""View-only camera motion, pole handling and pointer ownership contracts."""
import base64
from pathlib import Path
import re
import shutil
import subprocess

import pytest


def node_check(program):
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for viewport navigation contracts')
    source = Path(__file__).resolve().parents[2] / 'src/campaign_editor/static/viewport_navigation.js'
    body = re.sub(r'^import .+;\n', '', source.read_text(), flags=re.MULTILINE)
    module = 'data:text/javascript;base64,' + base64.b64encode(body.encode()).decode()
    code = "import assert from 'node:assert/strict';\nconst equalXYZ=(actual,expected)=>assert.ok(actual.length===expected.length&&actual.every((v,i)=>Number.isFinite(v)&&Math.abs(v-expected[i])<1e-12),String(actual)+' != '+expected);\nconst {navigationDelta,wheelNavigationDelta,anglesFromDirection,mouseLookAngles,flushOrbitMotion,MoveNavigation}=await import(process.argv[1]);\n" + program
    result = subprocess.run([node, '--input-type=module', '-e', code, module],
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, (result.stdout + result.stderr).replace(module, '<viewport_navigation.js>')


MOCKS = r'''
class V {
 constructor(x=0,y=0,z=0){Object.assign(this,{x,y,z});}
 clone(){return new V(this.x,this.y,this.z);}
 copy(v){Object.assign(this,{x:v.x,y:v.y,z:v.z});return this;}
 add(v){this.x+=v.x;this.y+=v.y;this.z+=v.z;return this;}
 addScaledVector(v,s){this.x+=v.x*s;this.y+=v.y*s;this.z+=v.z*s;return this;}
 toArray(){return[this.x,this.y,this.z];}
 normalize(){const n=Math.hypot(this.x,this.y,this.z);if(n){this.x/=n;this.y/=n;this.z/=n;}return this;}
 applyQuaternion(q){const{x,y,z}=this,tx=2*(q.y*z-q.z*y),ty=2*(q.z*x-q.x*z),tz=2*(q.x*y-q.y*x);this.x=x+q.w*tx+q.y*tz-q.z*ty;this.y=y+q.w*ty+q.z*tx-q.x*tz;this.z=z+q.w*tz+q.x*ty-q.y*tx;return this;}
}
class Q {
 constructor(x=0,y=0,z=0,w=1){Object.assign(this,{x,y,z,w});}
 clone(){return new Q(this.x,this.y,this.z,this.w);}
 copy(q){Object.assign(this,{x:q.x,y:q.y,z:q.z,w:q.w});return this;}
 toArray(){return[this.x,this.y,this.z,this.w];}
}
class Target {
 constructor(){this.listeners=[];this.captures=new Set();this.clientHeight=500;}
 addEventListener(type,callback,options){this.listeners.push({type,callback,options});}
 removeEventListener(type,callback){this.listeners=this.listeners.filter(l=>l.type!==type||l.callback!==callback);}
 dispatch(type,props={}){const e={button:0,buttons:0,pointerId:1,isPrimary:true,clientX:100,clientY:100,
  prevented:false,stopped:false,preventDefault(){this.prevented=true;},stopImmediatePropagation(){this.stopped=true;},...props};
  const capture=l=>l.options===true||l.options?.capture;
  for(const l of this.listeners.filter(l=>l.type===type).sort((a,b)=>Number(capture(b))-Number(capture(a)))){l.callback(e);if(e.stopped)break;}
  return e;
 }
 setPointerCapture(id){this.captures.add(id);}
 hasPointerCapture(id){return this.captures.has(id);}
 releasePointerCapture(id){this.captures.delete(id);this.dispatch('lostpointercapture',{pointerId:id});}
}
globalThis.THREE={Vector3:V};
function fixture(){
 const window=new Target(),document=new Target();document.defaultView=window;document.hidden=false;
 const element=new Target();element.ownerDocument=document;
 const camera={position:new V(2,3,4),quaternion:new Q(),zoom:1,updateProjectionMatrix(){},updateMatrixWorld(){}};
 camera.rotation={set(pitch,yaw,roll,order){assert.equal(roll,0);assert.equal(order,'YXZ');camera.quaternion=new Q(Math.sin(pitch/2)*Math.cos(yaw/2),Math.cos(pitch/2)*Math.sin(yaw/2),-Math.sin(pitch/2)*Math.sin(yaw/2),Math.cos(pitch/2)*Math.cos(yaw/2));}};
 const orbit={target:new V(2,3,-10000),enabled:true,enableDamping:true,autoRotate:false,updates:[],pending:new V(),pendingZoom:0,
  update(){this.updates.push({damping:this.enableDamping,autoRotate:this.autoRotate});camera.position.add(this.pending);this.target.add(this.pending);camera.zoom+=this.pendingZoom;
   if(!this.enableDamping){this.pending=new V();this.pendingZoom=0;}}
 };
 let context=true,restore=true;const interactions=[];
 const control=new MoveNavigation({camera,orbit,element,canLook:()=>context,canRestoreOrbit:()=>restore,onInteraction:e=>interactions.push(e.type)});
 return{window,document,element,camera,orbit,control,interactions,setContext:v=>context=v,setRestore:v=>restore=v};
}
const near=(a,b,tolerance=1e-10)=>assert.ok(a.every((value,i)=>Math.abs(value-b[i])<tolerance),`${a} != ${b}`);
const begin=f=>f.element.dispatch('pointerdown',{button:2,buttons:2,pointerId:7});
const move=(f,x=150,y=120)=>f.element.dispatch('pointermove',{buttons:2,pointerId:7,clientX:x,clientY:y});
'''


def test_keyboard_vertical_world_axes_and_horizontal_heading():
    node_check('''
const p={forward:[0,.9,-.1],right:[1,0,0],dt:.1};
equalXYZ(navigationDelta({...p,keys:['KeyE']}),[0,.2,0]);
equalXYZ(navigationDelta({...p,keys:['KeyQ']}),[0,-.2,0]);
equalXYZ(navigationDelta({...p,keys:['KeyW']}),[0,0,-.2]);
equalXYZ(navigationDelta({...p,keys:['KeyD']}),[.2,0,0]);
equalXYZ(navigationDelta({...p,keys:['KeyE','KeyQ','KeyA','KeyD']}),[0,0,0]);
const turned=navigationDelta({...p,forward:[1,.2,0],keys:['KeyW','KeyE']});
assert.ok(turned[0]>0&&turned[1]>0&&turned[2]===0);
assert.ok(Math.abs(Math.hypot(...turned)-.2)<1e-12);
''')


def test_diagonal_and_fast_speed_are_frame_rate_independent_and_gap_bounded():
    node_check('''
for(const keys of [['KeyW'],['KeyW','KeyD'],['KeyW','KeyD','KeyE']])for(const fast of [false,true]){
 let total=[0,0,0];
 for(let i=0;i<100;i++){const d=navigationDelta({keys:new Set(keys),forward:[0,0,-1],dt:.01,fast});total=total.map((v,j)=>v+d[j]);}
 assert.ok(Math.abs(Math.hypot(...total)-(fast?6:2))<1e-10);
}
assert.ok(Math.abs(Math.hypot(...navigationDelta({keys:['KeyW'],forward:[0,0,-1],dt:100}))-.2)<1e-12);
equalXYZ(navigationDelta({keys:['KeyW'],forward:[0,0,-1],dt:-1}),[0,0,0]);
''')


def test_top_and_bottom_camera_headings_have_stable_wasd_basis():
    node_check('''
for(const sign of [-1,1]){
 const p={forward:[0,sign,0],right:[0,0,-1],dt:.1};
 equalXYZ(navigationDelta({...p,keys:['KeyW']}),[-.2,0,0]);
 equalXYZ(navigationDelta({...p,keys:['KeyD']}),[0,0,-.2]);
 const a=anglesFromDirection(p.forward,p.right);
 assert.ok(Math.abs(a.yaw-Math.PI/2)<1e-12);
 assert.ok(Math.abs(a.pitch)<Math.PI/2);
}
''')


def test_mouse_look_clamps_poles_and_wraps_yaw_without_roll():
    node_check('''
const initial=anglesFromDirection([0,0,-1]);assert.ok(initial.yaw===0&&initial.pitch===0);
const right=mouseLookAngles({...initial,deltaX:100,deltaY:0});assert.ok(right.yaw<0);
const up=mouseLookAngles({...initial,deltaX:0,deltaY:-100});assert.ok(up.pitch>0);
let angle=initial;
for(let i=0;i<1000;i++)angle=mouseLookAngles({...angle,deltaX:900,deltaY:-900});
assert.ok(Math.abs(angle.yaw)<=Math.PI&&angle.pitch<Math.PI/2&&angle.pitch>1.5);
angle=mouseLookAngles({...angle,deltaX:0,deltaY:100000});assert.ok(angle.pitch>-Math.PI/2&&angle.pitch< -1.5);
''')


def test_wheel_units_speed_and_bounds_translate_instead_of_dolly():
    node_check('''
const p={forward:[0,0,-1]};
equalXYZ(wheelNavigationDelta({...p,deltaY:-100}),[0,0,-.5]);
equalXYZ(wheelNavigationDelta({...p,deltaY:100}),[0,0,.5]);
equalXYZ(wheelNavigationDelta({...p,deltaY:-100,fast:true}),[0,0,-1.5]);
equalXYZ(wheelNavigationDelta({...p,deltaY:-1,deltaMode:1}),[0,0,-.08]);
equalXYZ(wheelNavigationDelta({...p,deltaY:-1,deltaMode:2,pageHeight:100}),[0,0,-.5]);
equalXYZ(wheelNavigationDelta({...p,deltaY:-100000,fast:true}),[0,0,-2]);
equalXYZ(wheelNavigationDelta({forward:[0,1,0],deltaY:-100}),[0,.5,0]);
''')


@pytest.mark.parametrize('bad', ['NaN', 'Infinity', "'1'"])
def test_invalid_navigation_numbers_fail_explicitly(bad):
    node_check('''
assert.throws(()=>navigationDelta({keys:['KeyW'],forward:[0,0,-1],dt:BAD}),/finite/);
assert.throws(()=>wheelNavigationDelta({forward:[0,0,-1],deltaY:BAD}),/finite/);
assert.throws(()=>mouseLookAngles({yaw:0,pitch:0,deltaX:BAD,deltaY:0}),/finite/);
'''.replace('BAD', bad))


def test_public_orbit_flush_discards_pending_motion_without_changing_camera():
    node_check(MOCKS + '''
const f=fixture(),position=f.camera.position.toArray(),target=f.orbit.target.toArray(),q=f.camera.quaternion.toArray();
f.orbit.pending=new V(5,8,-19);f.orbit.pendingZoom=2;f.orbit.autoRotate=true;
flushOrbitMotion(f.camera,f.orbit);
near(f.camera.position.toArray(),position);near(f.orbit.target.toArray(),target);near(f.camera.quaternion.toArray(),q);
assert.equal(f.camera.zoom,1);assert.equal(f.orbit.enableDamping,true);assert.equal(f.orbit.autoRotate,true);
near(f.orbit.pending.toArray(),[0,0,0]);assert.equal(f.orbit.pendingZoom,0);
assert.deepEqual(f.orbit.updates,[{damping:false,autoRotate:false},{damping:false,autoRotate:false}]);
''')


def test_mode_entry_reanchors_far_pivot_and_capture_blocks_legacy_right_pan():
    node_check(MOCKS + '''
const f=fixture(),position=f.camera.position.toArray();let legacy=0;
f.element.addEventListener('pointerdown',()=>legacy++);
f.orbit.pending=new V(100,0,0);f.control.setEnabled(true);
near(f.camera.position.toArray(),position);near(f.orbit.target.toArray(),[2,3,2]);
const down=begin(f);assert.equal(down.prevented,true);assert.equal(f.control.looking,true);assert.equal(f.orbit.enabled,false);assert.equal(legacy,0);
move(f,300,90);near(f.camera.position.toArray(),position);assert.notDeepEqual(f.camera.quaternion.toArray(),[0,0,0,1]);
assert.equal(f.control.stats.lookDistance,2);assert.equal(f.element.hasPointerCapture(7),true);
f.element.dispatch('pointerup',{button:2,pointerId:7});assert.equal(f.control.looking,false);assert.equal(f.orbit.enabled,true);
assert.equal(f.element.hasPointerCapture(7),false);assert.equal(f.interactions.includes('look-end'),false);
''')


def test_look_uses_live_position_when_keyboard_and_wheel_move_mid_gesture():
    node_check(MOCKS + '''
const f=fixture();f.control.setEnabled(true);begin(f);move(f,150,120);
f.camera.position.add(new V(1,2,3));f.orbit.target.add(new V(1,2,3));const keyboardPosition=f.camera.position.toArray();
move(f,180,160);near(f.camera.position.toArray(),keyboardPosition);
const q=f.camera.quaternion.toArray(),distance=Math.hypot(...f.orbit.target.toArray().map((v,i)=>v-f.camera.position.toArray()[i]));
const wheel=f.element.dispatch('wheel',{deltaY:-100,deltaMode:0});assert.equal(wheel.prevented,true);
assert.notDeepEqual(f.camera.position.toArray(),keyboardPosition);near(f.camera.quaternion.toArray(),q);
assert.ok(Math.abs(Math.hypot(...f.orbit.target.toArray().map((v,i)=>v-f.camera.position.toArray()[i]))-distance)<1e-10);
const wheelPosition=f.camera.position.toArray();move(f,200,180);near(f.camera.position.toArray(),wheelPosition);
f.control.cancelLook();near(f.camera.position.toArray(),wheelPosition);
''')


def test_left_gizmo_events_select_mode_contextmenu_and_modified_wheel_pass_through():
    node_check(MOCKS + '''
const f=fixture();assert.equal(begin(f).prevented,false);assert.equal(f.control.looking,false);
assert.equal(f.element.dispatch('contextmenu').prevented,false);
f.control.setEnabled(true);
assert.equal(f.element.dispatch('pointerdown',{button:0,buttons:1}).prevented,false);
assert.equal(f.element.dispatch('pointermove',{buttons:1}).prevented,false);
assert.equal(f.element.dispatch('pointerup',{button:0}).prevented,false);
for(const key of ['ctrlKey','metaKey','altKey'])assert.equal(f.element.dispatch('wheel',{deltaY:100,[key]:true}).prevented,false);
assert.equal(f.element.dispatch('contextmenu').prevented,true);
begin(f);f.control.setEnabled(false);assert.equal(f.control.looking,false);assert.equal(f.orbit.enabled,true);
assert.equal(f.element.dispatch('contextmenu').prevented,false);
''')


def test_cancel_lifecycle_releases_capture_and_never_enables_an_active_gizmo():
    node_check(MOCKS + '''
for(const kind of ['pointercancel','lostpointercapture','blur','hidden','context','mode','dispose']){
 const f=fixture();f.control.setEnabled(true);begin(f);assert.equal(f.control.looking,true);
 if(kind==='blur')f.window.dispatch('blur');
 else if(kind==='hidden'){f.document.hidden=true;f.document.dispatch('visibilitychange');}
 else if(kind==='context'){f.setContext(false);move(f);}
 else if(kind==='mode')f.control.setEnabled(false);
 else if(kind==='dispose')f.control.dispose();
 else f.element.dispatch(kind,{pointerId:7});
 assert.equal(f.control.looking,false,kind);assert.equal(f.element.hasPointerCapture(7),false,kind);assert.equal(f.orbit.enabled,true,kind);
}
const f=fixture();f.control.setEnabled(true);begin(f);f.setRestore(false);f.control.cancelLook();assert.equal(f.orbit.enabled,false);
assert.equal(f.control.cancelLook(),false);f.control.dispose();f.control.dispose();
assert.equal(f.element.listeners.length,0);assert.equal(f.window.listeners.length,0);assert.equal(f.document.listeners.length,0);
assert.equal(f.control.stats.disposed,true);
''')


def test_shift_right_look_keeps_position_and_blocked_context_does_not_consume():
    node_check(MOCKS + '''
const f=fixture();f.control.setEnabled(true);f.setContext(false);
assert.equal(begin(f).prevented,false);assert.equal(f.element.dispatch('wheel',{deltaY:100}).prevented,false);
f.setContext(true);const p=f.camera.position.toArray();
f.element.dispatch('pointerdown',{button:2,buttons:2,pointerId:7,shiftKey:true});move(f,200,50);
assert.equal(f.control.looking,true);near(f.camera.position.toArray(),p);
f.element.dispatch('pointermove',{buttons:0,pointerId:7});assert.equal(f.control.looking,false);
''')
