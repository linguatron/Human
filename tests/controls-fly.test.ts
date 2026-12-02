/**
 * FlyControls wiring (pointer lock, keys, wheel, mouse, state, camera, teleport) against a
 * minimal fake DOM in Node.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import * as THREE from 'three';
import { FlyControls } from '../src/controls/FlyControls';
import { AppState, MIN_SCALE } from '../src/app/state';
import type { AnatomyRuntime } from '../src/anatomy/runtime';

class FakeDoc extends EventTarget {
  pointerLockElement: EventTarget | null = null;
  hidden = false;
  activeElement: unknown = null;
  body: unknown = null;
  exitPointerLock(): void {
    this.pointerLockElement = null;
    this.dispatchEvent(new Event('pointerlockchange'));
  }
}
let doc: FakeDoc;
let win: EventTarget;

class FakeCanvas extends EventTarget {
  tagName = 'CANVAS';
  requestPointerLock(): Promise<void> {
    doc.pointerLockElement = this;
    doc.dispatchEvent(new Event('pointerlockchange'));
    return Promise.resolve();
  }
}

/** Free space everywhere except a solid half-space z < −1 (a "floor" in front of the camera). */
const runtime = (free: (x: number, y: number, z: number) => number) => ({ free }) as unknown as AnatomyRuntime;

function ev<T extends object>(type: string, props: T): Event & T {
  return Object.assign(new Event(type, { cancelable: true }), props);
}
const keydown = (code: string, o: object = {}) => ev('keydown', { code, repeat: false, ctrlKey: false, metaKey: false, altKey: false, ...o });
const keyup = (code: string) => ev('keyup', { code });

function setup(free = (_x: number, _y: number, z: number) => z + 1) {
  const camera = new THREE.PerspectiveCamera(70, 1, 0.001, 50);
  const canvas = new FakeCanvas();
  const state = new AppState();
  const c = new FlyControls(camera, canvas as unknown as HTMLElement, runtime(free), state);
  c.setPose({ pos: [0, 1, 0], look: [0, 1, -1], scale: 0.1 });
  return { camera, canvas, state, c };
}
const frames = (c: FlyControls, seconds: number) => { for (let i = 0; i < Math.round(seconds * 60); i++) c.update(1 / 60); };

beforeEach(() => {
  doc = new FakeDoc();
  win = new EventTarget();
  vi.stubGlobal('document', doc);
  vi.stubGlobal('window', win);
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe('FlyControls', () => {
  it('setPose / getPose round trip and camera orientation (no roll)', () => {
    const { c, camera, state } = setup();
    c.setPose({ pos: [0.2, 1.5, 0.3], look: [0.2 + 1, 1.5 + 1, 0.3], scale: 0.05 });
    expect(camera.position.toArray()).toEqual([0.2, 1.5, 0.3]);
    const d = camera.getWorldDirection(new THREE.Vector3());
    expect(d.x).toBeCloseTo(Math.SQRT1_2, 9);
    expect(d.y).toBeCloseTo(Math.SQRT1_2, 9);
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
    expect(up.z).toBeCloseTo(0, 9); // camera "up" stays in the vertical plane of the view
    expect(state.userScale).toBe(0.05);
    expect(state.effectiveScale).toBe(0.05);
    const p = c.getPose();
    expect(p.pos).toEqual([0.2, 1.5, 0.3]);
    expect(p.look[0] - p.pos[0]).toBeCloseTo(Math.SQRT1_2, 9);
    expect(p.scale).toBe(0.05);
  });

  it('a recorded pose carries the layers / x-ray of its view (back() restores them)', () => {
    const { c, state } = setup();
    state.setLayer('body', false);
    state.set('xray', true);
    const p = c.getPose();
    expect(p.layers?.body).toBe(false);
    expect(p.xray).toBe(true);
    state.setLayer('body', true);
    state.set('xray', false);
    c.setPose(p);
    expect(state.layers.body).toBe(false);
    expect(state.layers.skeleton).toBe(true);
    expect(state.xray).toBe(true);
    // a plain pose (teleport target) leaves the view settings alone
    c.setPose({ pos: [0, 1, 0], look: [0, 1, -1], scale: 0.1 });
    expect(state.layers.body).toBe(false);
    expect(state.xray).toBe(true);
  });

  it('keys move the camera only while the pointer is locked', () => {
    const { c, camera, state } = setup();
    win.dispatchEvent(keydown('KeyW'));
    frames(c, 0.5);
    expect(camera.position.z).toBe(0);
    c.lock();
    expect(c.locked).toBe(true);
    const e = keydown('KeyW');
    win.dispatchEvent(e);
    expect(e.defaultPrevented).toBe(true);
    frames(c, 0.5);
    expect(camera.position.z).toBeLessThan(-0.1);
    expect(state.speed).toBeCloseTo(0.4, 2);
    // App's keys are untouched
    const t = keydown('KeyT');
    win.dispatchEvent(t);
    expect(t.defaultPrevented).toBe(false);
  });

  it('Space is prevented (no page scroll / button activation), Shift flies down', () => {
    const { c, camera } = setup(() => 10);
    c.lock();
    const sp = keydown('Space');
    win.dispatchEvent(sp);
    expect(sp.defaultPrevented).toBe(true);
    frames(c, 0.3);
    expect(camera.position.y).toBeGreaterThan(1.05);
    win.dispatchEvent(keyup('Space'));
    win.dispatchEvent(keydown('ShiftLeft'));
    frames(c, 1);
    expect(camera.position.y).toBeLessThan(1);
  });

  it('unlocking or losing focus releases keys', () => {
    const { c, camera, state } = setup(() => 10);
    c.lock();
    win.dispatchEvent(keydown('KeyW'));
    frames(c, 0.2);
    c.unlock();
    frames(c, 0.5);
    expect(state.speed).toBe(0);
    const z = camera.position.z;
    c.lock();
    frames(c, 0.2);
    expect(camera.position.z).toBe(z); // W is not "stuck"
    win.dispatchEvent(keydown('KeyD'));
    win.dispatchEvent(new Event('blur'));
    frames(c, 0.5);
    expect(state.speed).toBe(0);
  });

  it('mouse look turns the view; pitch clamps at ±89°', () => {
    const { c, camera } = setup(() => 10);
    c.lock();
    doc.dispatchEvent(ev('mousemove', { movementX: 0, movementY: 0 }));
    vi.spyOn(performance, 'now').mockReturnValue(performance.now() + 1000);
    doc.dispatchEvent(ev('mousemove', { movementX: 100, movementY: 0 }));
    c.update(1 / 60);
    const d = camera.getWorldDirection(new THREE.Vector3());
    expect(Math.atan2(d.x, -d.z)).toBeCloseTo(100 * c.sensitivity, 6); // turned right
    for (let i = 0; i < 50; i++) doc.dispatchEvent(ev('mousemove', { movementX: 0, movementY: -50 }));
    c.update(1 / 60);
    expect(camera.rotation.x).toBeCloseTo((89 * Math.PI) / 180, 6);
    expect(camera.rotation.z).toBe(0);
  });

  it('Q/E and the wheel change the user scale ×1.25 within limits, only while locked', () => {
    const { c, state, canvas } = setup(() => 10);
    win.dispatchEvent(keydown('KeyQ'));
    expect(state.userScale).toBe(0.1);
    c.lock();
    win.dispatchEvent(keydown('KeyQ'));
    expect(state.userScale).toBeCloseTo(0.08, 12);
    win.dispatchEvent(keyup('KeyQ'));
    win.dispatchEvent(keydown('KeyE'));
    win.dispatchEvent(keyup('KeyE'));
    expect(state.userScale).toBeCloseTo(0.1, 12);
    const w = ev('wheel', { deltaY: 100, deltaMode: 0 });
    canvas.dispatchEvent(w);
    expect(w.defaultPrevented).toBe(true);
    expect(state.userScale).toBeCloseTo(0.125, 12);
    for (let i = 0; i < 200; i++) c.stepScale(-1);
    expect(state.userScale).toBe(MIN_SCALE);
  });

  it('"smaller" acts on the visible size when auto-scale has shrunk the observer', () => {
    // 4 mm tube along z: auto-scale makes the observer ≈ 3.2 mm although userScale = 0.25
    const { c, state } = setup((x, y) => 0.004 - Math.hypot(x, y - 1));
    c.setPose({ pos: [0, 1, 0], look: [0, 1, -1], scale: 0.25 });
    expect(state.effectiveScale).toBeCloseTo(0.0032, 9);
    c.lock();
    win.dispatchEvent(keydown('KeyQ'));
    win.dispatchEvent(keyup('KeyQ'));
    expect(state.userScale).toBeCloseTo(0.0032 / 1.25, 9);
    frames(c, 1);
    expect(state.effectiveScale).toBeCloseTo(0.0032 / 1.25, 6);
  });

  it('collision keeps the camera out of solids', () => {
    const { c, camera, state } = setup(); // solid for z < −1
    state.set('autoScale', false);
    c.lock();
    win.dispatchEvent(keydown('ControlLeft'));
    win.dispatchEvent(keydown('KeyW'));
    frames(c, 5);
    expect(camera.position.z).toBeGreaterThan(-1);
    state.set('collision', false);
    frames(c, 1);
    expect(camera.position.z).toBeLessThan(-1.3);
  });

  it('teleport fades, jumps and back() returns (rAF-driven)', async () => {
    let t = 0;
    const q: (() => void)[] = [];
    vi.stubGlobal('requestAnimationFrame', (cb: () => void) => { q.push(cb); return q.length; });
    vi.spyOn(performance, 'now').mockImplementation(() => t);
    const flush = async () => { for (let i = 0; i < 10; i++) await Promise.resolve(); };
    const runFrames = async () => {
      for (let n = 0; n < 200 && q.length; n++) { t += 16; const cbs = q.splice(0); for (const cb of cbs) cb(); await flush(); }
    };
    const { c, camera, state } = setup(() => 10);
    const alphas: number[] = [];
    const p = c.teleport({ pos: [1, 1.6, 0.5], look: [0, 1.6, 0.5], scale: 0.02 }, (a) => alphas.push(a));
    expect(camera.position.x).toBe(0); // not yet: fading out
    await runFrames();
    await p;
    expect(camera.position.toArray()).toEqual([1, 1.6, 0.5]);
    expect(state.userScale).toBe(0.02);
    expect(Math.max(...alphas)).toBe(1);
    expect(alphas[alphas.length - 1]).toBe(0);
    expect(c.canGoBack).toBe(true);
    const b = c.back(() => {});
    await runFrames();
    await b;
    expect(camera.position.toArray()).toEqual([0, 1, 0]);
    expect(state.userScale).toBe(0.1);
    expect(c.canGoBack).toBe(false);
  });

  it('adopts external camera moves and stops listening after dispose', () => {
    const { c, camera } = setup(() => 10);
    camera.position.set(0.5, 0.5, 0.5);
    camera.lookAt(1.5, 0.5, 0.5);
    c.update(1 / 60);
    expect(camera.position.toArray()).toEqual([0.5, 0.5, 0.5]);
    expect(c.getPose().look[0]).toBeCloseTo(1.5, 9);
    c.lock();
    c.dispose();
    expect(c.locked).toBe(false);
    doc.pointerLockElement = c.dom; // even if something re-locked, events are no longer handled
    win.dispatchEvent(keydown('KeyW'));
    frames(c, 0.5);
    expect(camera.position.x).toBeCloseTo(0.5, 12);
  });

  it('falls back to drag-to-look when the environment refuses pointer lock', () => {
    const { c, camera, canvas } = setup(() => 10);
    // this canvas refuses: the browser fires pointerlockerror
    (canvas as unknown as { requestPointerLock: () => Promise<void> }).requestPointerLock = () => {
      doc.dispatchEvent(new Event('pointerlockerror'));
      return Promise.reject(new Error('refused'));
    };
    let changes = 0;
    doc.addEventListener('pointerlockchange', () => changes++);
    c.lock();
    expect(c.locked).toBe(true);
    expect(c.dragLook).toBe(true);
    expect(changes).toBe(1); // App learns about it through the usual event
    // keys fly
    win.dispatchEvent(keydown('KeyW'));
    frames(c, 0.5);
    expect(camera.position.z).toBeLessThan(-0.1);
    win.dispatchEvent(keyup('KeyW'));
    // the mouse only turns the view while the button is held
    const yaw0 = c.model.yaw;
    vi.spyOn(performance, 'now').mockReturnValue(performance.now() + 1000);
    doc.dispatchEvent(ev('mousemove', { movementX: 50, movementY: 0, buttons: 0 }));
    expect(c.model.yaw).toBe(yaw0);
    canvas.dispatchEvent(ev('mousedown', { button: 0 }));
    doc.dispatchEvent(ev('mousemove', { movementX: 50, movementY: 0, buttons: 1 }));
    expect(c.model.yaw).toBeCloseTo(yaw0 - 50 * c.sensitivity, 12);
    win.dispatchEvent(ev('mouseup', { button: 0 }));
    // Esc leaves
    win.dispatchEvent(keydown('Escape'));
    expect(c.locked).toBe(false);
    expect(changes).toBe(2);
    c.unlock();
    expect(c.locked).toBe(false);
  });

  it('a promise rejection without pointerlockerror also falls back; real lock is retried on each click', async () => {
    const { c, canvas } = setup(() => 10);
    let refuse = true;
    const real = canvas.requestPointerLock.bind(canvas);
    (canvas as unknown as { requestPointerLock: () => Promise<void> }).requestPointerLock = () =>
      refuse ? Promise.reject(new Error('WrongDocumentError')) : real();
    vi.spyOn(performance, 'now').mockReturnValue(performance.now() + 10_000);
    c.lock();
    await Promise.resolve(); await Promise.resolve();
    expect(c.dragLook).toBe(true);
    c.unlock();
    refuse = false;
    vi.spyOn(performance, 'now').mockReturnValue(performance.now() + 20_000);
    c.lock();
    expect(c.locked).toBe(true);
    expect(c.dragLook).toBe(false); // got the real pointer lock this time
  });

  it('a refusal right after Esc (browser cooldown) does not switch to the fallback', () => {
    const { c, canvas } = setup(() => 10);
    c.lock();
    c.unlock(); // user pressed Esc
    (canvas as unknown as { requestPointerLock: () => Promise<void> }).requestPointerLock = () => {
      doc.dispatchEvent(new Event('pointerlockerror'));
      return Promise.reject(new Error('too soon'));
    };
    c.lock();
    expect(c.locked).toBe(false);
    expect(c.dragLook).toBe(false);
  });

  it('beforeunload asks for confirmation only right after Ctrl while flying (Ctrl+W guard)', () => {
    const { c } = setup(() => 10);
    c.lock();
    // (no returnValue assignment here: Node's legacy setter would cancel the event itself)
    const plain = ev('beforeunload', {});
    win.dispatchEvent(plain);
    expect(plain.defaultPrevented).toBe(false);
    win.dispatchEvent(keydown('ControlLeft'));
    const guarded = ev('beforeunload', {});
    win.dispatchEvent(guarded);
    expect(guarded.defaultPrevented).toBe(true);
  });
});
