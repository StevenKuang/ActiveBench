/** Display-only free navigation. Editor tools use a local camera heading rather
 * than a distant scene orbit pivot. No authored actor or camera pose is edited.
 */
import * as THREE from 'three';

const PITCH_LIMIT = Math.PI / 2 - Math.PI / 360;
const finite = (value, label) => {
  if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error(`${label} must be finite`);
  return value;
};
const vector = (value, label) => {
  if (!Array.isArray(value) || value.length !== 3) throw new Error(`${label} must be finite XYZ`);
  return value.map(component => finite(component, label));
};
const clamp = (value, lower, upper) => Math.max(lower, Math.min(upper, value));
const wrappedYaw = value => Math.atan2(Math.sin(value), Math.cos(value));

/** WASD follows horizontal camera heading, Q/E follow world down/up.
 * A combined diagonal retains the same world speed. Long frame gaps are capped.
 */
export function navigationDelta({keys, forward, right = [1, 0, 0], dt, fast = false}) {
  const pressed = keys instanceof Set ? keys : new Set(keys || []);
  const ahead = Number(pressed.has('KeyW')) - Number(pressed.has('KeyS'));
  const across = Number(pressed.has('KeyD')) - Number(pressed.has('KeyA'));
  const rise = Number(pressed.has('KeyE')) - Number(pressed.has('KeyQ'));
  const elapsed = Math.min(.1, Math.max(0, finite(dt, 'Navigation frame time')));
  if (!ahead && !across && !rise) return [0, 0, 0];
  let [fx, , fz] = vector(forward, 'Navigation forward');
  let length = Math.hypot(fx, fz);
  if (length < 1e-6) {
    const [rx, , rz] = vector(right, 'Navigation camera right');
    const span = Math.hypot(rx, rz);
    fx = span > 1e-8 ? rz / span : 0;
    fz = span > 1e-8 ? -rx / span : -1;
    length = 1;
  }
  fx /= length; fz /= length;
  const dx = fx * ahead - fz * across;
  const dz = fz * ahead + fx * across;
  const magnitude = Math.hypot(dx, rise, dz);
  const distance = (fast ? 6 : 2) * elapsed / magnitude;
  return [dx * distance, rise * distance, dz * distance];
}

/** A wheel event is translation, not a dolly towards/crossing an orbit pivot. */
export function wheelNavigationDelta({deltaY, deltaMode = 0, pageHeight = 600, forward, fast = false}) {
  finite(deltaY, 'Navigation wheel delta');
  finite(pageHeight, 'Navigation page height');
  if (![0, 1, 2].includes(deltaMode) || pageHeight <= 0) throw new Error('Unsupported navigation wheel units');
  const direction = vector(forward, 'Navigation wheel forward');
  const norm = Math.hypot(...direction);
  if (!(norm > 1e-8)) throw new Error('Navigation wheel forward has zero length');
  const units = deltaMode === 1 ? 16 : deltaMode === 2 ? pageHeight : 1;
  const amount = clamp(-deltaY * units * .005 * (fast ? 3 : 1), -2, 2);
  return direction.map(value => value * amount / norm);
}

/** Stable heading at top/bottom views uses the camera's screen-right azimuth. */
export function anglesFromDirection(forward, right = [1, 0, 0]) {
  const direction = vector(forward, 'Look direction'), norm = Math.hypot(...direction);
  if (!(norm > 1e-8)) throw new Error('Look direction has zero length');
  const [x, y, z] = direction.map(value => value / norm);
  const [rx, , rz] = vector(right, 'Look camera right');
  const yaw = Math.hypot(x, z) > 1e-6 ? Math.atan2(-x, -z) : Math.atan2(-rz, rx);
  return {yaw: wrappedYaw(yaw), pitch: clamp(Math.asin(clamp(y, -1, 1)), -PITCH_LIMIT, PITCH_LIMIT)};
}

/** Mouse-right looks in place: positive mouse X turns right; no roll/pole flip. */
export function mouseLookAngles({yaw, pitch, deltaX, deltaY, sensitivity = .003}) {
  for (const [label, value] of Object.entries({yaw, pitch, deltaX, deltaY, sensitivity})) finite(value, label);
  if (!(sensitivity > 0 && sensitivity <= .1)) throw new Error('Look sensitivity must be positive and bounded');
  return {yaw: wrappedYaw(yaw - deltaX * sensitivity), pitch: clamp(pitch - deltaY * sensitivity, -PITCH_LIMIT, PITCH_LIMIT)};
}

/** Clear OrbitControls inertia through its public API, preserving the view.
 * update() with damping off consumes/clears pending rotation, pan and dolly.
 * A second update synchronizes its public pose after the original view returns.
 */
export function flushOrbitMotion(camera, orbit) {
  const position = camera.position.clone(), quaternion = camera.quaternion.clone();
  const target = orbit.target.clone(), zoom = camera.zoom;
  const damping = orbit.enableDamping, autoRotate = orbit.autoRotate;
  try {
    orbit.enableDamping = false;
    orbit.autoRotate = false;
    orbit.update();
    camera.position.copy(position); camera.quaternion.copy(quaternion); camera.zoom = zoom;
    orbit.target.copy(target); camera.updateProjectionMatrix?.();
    orbit.update();
  } finally {
    camera.position.copy(position); camera.quaternion.copy(quaternion); camera.zoom = zoom;
    orbit.target.copy(target); camera.updateProjectionMatrix?.(); camera.updateMatrixWorld?.(true);
    orbit.enableDamping = damping; orbit.autoRotate = autoRotate;
  }
}

/** Shared viewport navigation; left-button editing stays with the active tool. */
export class MoveNavigation {
  constructor({camera, orbit, element, canLook = () => true, canRestoreOrbit = () => true, onInteraction = () => {}}) {
    if (!camera?.position || !orbit?.target || !element?.addEventListener || typeof canLook !== 'function' ||
        typeof canRestoreOrbit !== 'function' || typeof onInteraction !== 'function') throw new Error('Move navigation requires camera, orbit and canvas callbacks');
    this.camera = camera; this.orbit = orbit; this.element = element;
    this.canLook = canLook; this.canRestoreOrbit = canRestoreOrbit; this.onInteraction = onInteraction;
    this._enabled = false; this._disposed = false; this._pointerId = null;
    this._last = null; this._angles = null; this._orbitEnabled = null; this._autoRotate = null;
    this._lookDistance = 2;
    this._counts = {lookStarts: 0, lookMoves: 0, wheelMoves: 0};
    this._listeners = [];
    const listen = (target, type, callback, options = true) => {
      target?.addEventListener?.(type, callback, options);
      this._listeners.push([target, type, callback, options]);
    };
    listen(element, 'pointerdown', event => this._pointerDown(event));
    listen(element, 'pointermove', event => this._pointerMove(event));
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) listen(element, type, event => this._pointerEnd(event));
    listen(element, 'wheel', event => this._wheel(event), {capture: true, passive: false});
    listen(element, 'contextmenu', event => {
      if (this._enabled && !this._disposed && this.canLook()) this._consume(event);
    });
    const owner = element.ownerDocument;
    listen(owner?.defaultView, 'blur', () => this.cancelLook());
    listen(owner, 'visibilitychange', () => { if (owner.hidden) this.cancelLook(); });
  }

  get looking() { return this._pointerId !== null; }
  get stats() { return {...this._counts, enabled: this._enabled, looking: this.looking, disposed: this._disposed, lookDistance: this._lookDistance}; }

  _consume(event) { event.preventDefault?.(); event.stopImmediatePropagation?.(); }

  _direction() { return new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion).normalize(); }

  _reanchor() {
    const direction = this._direction();
    this.orbit.target.copy(this.camera.position).addScaledVector(direction, this._lookDistance);
  }

  setEnabled(enabled) {
    enabled = !!enabled && !this._disposed;
    if (enabled === this._enabled) return;
    this._enabled = enabled;
    if (!enabled) {
      this.cancelLook();
      flushOrbitMotion(this.camera, this.orbit);
      return;
    }
    flushOrbitMotion(this.camera, this.orbit);
    this._reanchor();
  }

  _pointerDown(event) {
    if (this._disposed || !this._enabled || this.looking || event.button !== 2 || event.isPrimary === false ||
        (event.buttons & 5) || !this.canLook()) return;
    this._consume(event);
    this.onInteraction({type: 'look-start'});
    flushOrbitMotion(this.camera, this.orbit);
    const forward = this._direction().toArray(), right = new THREE.Vector3(1, 0, 0).applyQuaternion(this.camera.quaternion).toArray();
    this._angles = anglesFromDirection(forward, right);
    this._last = [event.clientX, event.clientY];
    this._orbitEnabled = this.orbit.enabled; this._autoRotate = this.orbit.autoRotate;
    this.orbit.enabled = false; this.orbit.autoRotate = false;
    this._pointerId = event.pointerId;
    this._reanchor();
    try { this.element.setPointerCapture(event.pointerId); } catch { /* Detachment is handled by cancel/dispose. */ }
    this._counts.lookStarts++;
  }

  _pointerMove(event) {
    if (event.pointerId !== this._pointerId || !this.looking) return;
    this._consume(event);
    if (!this._enabled || !this.canLook() || !(event.buttons & 2)) { this.cancelLook(); return; }
    const deltaX = event.clientX - this._last[0], deltaY = event.clientY - this._last[1];
    this._last = [event.clientX, event.clientY];
    this._angles = mouseLookAngles({...this._angles, deltaX, deltaY});
    this.camera.rotation.set(this._angles.pitch, this._angles.yaw, 0, 'YXZ');
    // Use the live position: WASD/QE and wheel may have moved it mid-gesture.
    this._reanchor();
    this.camera.updateMatrixWorld?.(true);
    this._counts.lookMoves++;
    this.onInteraction({type: 'look'});
  }

  _pointerEnd(event) {
    if (event.pointerId !== this._pointerId || !this.looking) return;
    this._consume(event);
    this.cancelLook();
  }

  _wheel(event) {
    if (this._disposed || !this._enabled || !this.canLook() || event.ctrlKey || event.metaKey || event.altKey || !event.deltaY) return;
    this._consume(event);
    this.onInteraction({type: 'wheel'});
    if (!this.looking) flushOrbitMotion(this.camera, this.orbit);
    const delta = wheelNavigationDelta({deltaY: event.deltaY, deltaMode: event.deltaMode ?? 0,
      pageHeight: this.element.clientHeight || 600, forward: this._direction().toArray(), fast: !!event.shiftKey});
    const translation = new THREE.Vector3(...delta);
    this.camera.position.add(translation); this.orbit.target.add(translation);
    this.camera.updateMatrixWorld?.(true);
    this._counts.wheelMoves++;
  }

  cancelLook() {
    if (!this.looking) return false;
    const pointer = this._pointerId, enabled = this._orbitEnabled, autoRotate = this._autoRotate;
    this._pointerId = null; this._last = null; this._angles = null;
    try { if (this.element.hasPointerCapture?.(pointer)) this.element.releasePointerCapture(pointer); } catch { /* Removed canvas. */ }
    this.orbit.autoRotate = false;
    flushOrbitMotion(this.camera, this.orbit);
    this.orbit.autoRotate = autoRotate;
    this.orbit.enabled = !!enabled && this.canRestoreOrbit();
    return true;
  }

  dispose() {
    if (this._disposed) return;
    this.cancelLook(); this._enabled = false; this._disposed = true;
    for (const [target, type, callback, options] of this._listeners) target?.removeEventListener?.(type, callback, options);
    this._listeners.length = 0;
  }
}
