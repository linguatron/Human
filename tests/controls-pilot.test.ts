/**
 * FlyControls with an autopilot (src/tours): the pilot drives the flight model (auto-scale on, size
 * cap written to the state), and movement keys / mouse look / wheel hand control back.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import * as THREE from 'three';
import { FlyControls, type Pilot, type TakeOverKind } from '../src/controls/FlyControls';
import { AppState } from '../src/app/state';
import type { AnatomyRuntime } from '../src/anatomy/runtime';
import { isTakeOverKey } from '../src/controls/InputState';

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
  requests = 0;
  requestPointerLock(): Promise<void> {
    this.requests++;
    doc.pointerLockElement = this;
    doc.dispatchEvent(new Event('pointerlockchange'));
    return Promise.resolve();
  }
}

const runtime = (free: (x: number, y: number, z: number) => number) => ({ free }) as unknown as AnatomyRuntime;
function ev<T extends object>(type: string, props: T): Event & T {
  return Object.assign(new Event(type, { cancelable: true }), props);
}
const keydown = (code: string, o: { target?: object; [k: string]: unknown } = {}) => {
  const { target, ...rest } = o;
  const e = ev('keydown', { code, repeat: false, ctrlKey: false, metaKey: false, altKey: false, ...rest });
  // Event.target is a getter: shadow it with an own property (the focused element)
  if (target) Object.defineProperty(e, 'target', { value: target });
  return e;
};

/** Open space except a floor at z < −1. */
function setup() {
  const camera = new THREE.PerspectiveCamera(70, 1, 0.001, 50);
  const canvas = new FakeCanvas();
  const state = new AppState();
  const c = new FlyControls(camera, canvas as unknown as HTMLElement, runtime((_x, _y, z) => z + 1), state);
  c.setPose({ pos: [0, 1, 0], look: [0, 1, -1], scale: 0.1 });
  return { camera, canvas, state, c };
}

/** A pilot flying +X at 2 sizes/s with a fixed size cap. */
function xPilot(cap = 0.02): Pilot & { calls: number } {
  const p = {
    calls: 0,
    drive(_dt: number, model: { setDirection(x: number, y: number, z: number): void }, input: { world?: [number, number, number] | null }) {
      p.calls++;
      model.setDirection(1, 0, 0);
      input.world = [2, 0, 0];
      return cap;
    },
  };
  return p as Pilot & { calls: number };
}

beforeEach(() => {
  doc = new FakeDoc();
  win = new EventTarget();
  vi.stubGlobal('document', doc);
  vi.stubGlobal('window', win);
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe('FlyControls: autopilot', () => {
  it('the pilot drives the flight model without pointer lock; auto-scale on, size cap in the state', () => {
    const { c, camera, state } = setup();
    state.set('autoScale', false);
    c.pilot = xPilot(0.02);
    for (let i = 0; i < 60; i++) c.update(1 / 60);
    expect(camera.position.x).toBeGreaterThan(0.02); // ≈ 2 sizes/s × 0.02 m
    expect(camera.position.x).toBeLessThan(0.05);
    expect(camera.position.z).toBeCloseTo(0, 6);
    expect(state.effectiveScale).toBeCloseTo(0.02, 3); // shrank to the cap (auto-scale forced on)
    expect(state.userScale).toBeCloseTo(0.02, 9);
    const d = camera.getWorldDirection(new THREE.Vector3());
    expect(d.x).toBeCloseTo(1, 6);
    // the pilot is removed: the observer coasts to a stop
    c.pilot = null;
    for (let i = 0; i < 60; i++) c.update(1 / 60);
    const x = camera.position.x;
    for (let i = 0; i < 30; i++) c.update(1 / 60);
    expect(camera.position.x).toBe(x);
  });

  it('movement keys take over (and start flying); Ctrl alone, typing and Space on a button do not', () => {
    const { c, canvas } = setup();
    const kinds: TakeOverKind[] = [];
    c.pilot = xPilot();
    c.onTakeOver = (k) => { kinds.push(k); c.pilot = null; };
    win.dispatchEvent(keydown('ControlLeft'));
    win.dispatchEvent(keydown('KeyW', { target: { tagName: 'INPUT' } }));
    win.dispatchEvent(keydown('Space', { target: { tagName: 'BUTTON' } }));
    win.dispatchEvent(keydown('KeyW', { repeat: true }));
    win.dispatchEvent(keydown('KeyW', { metaKey: true }));
    expect(kinds).toEqual([]);
    expect(c.locked).toBe(false);
    const e = keydown('KeyW', { target: { tagName: 'BUTTON' } }); // W on a focused button still flies
    win.dispatchEvent(e);
    expect(kinds).toEqual(['key']);
    expect(e.defaultPrevented).toBe(true);
    expect(canvas.requests).toBe(1);
    expect(c.locked).toBe(true);
    // the key that took over is held: the observer flies forward (−Z) right away
    for (let i = 0; i < 30; i++) c.update(1 / 60);
    expect(c.camera.position.z).toBeLessThan(-0.05);
    for (const k of ['KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'KeyQ', 'KeyE']) expect(isTakeOverKey(k)).toBe(true);
    for (const k of ['ControlLeft', 'KeyP', 'ArrowRight', 'Escape', 'KeyG']) expect(isTakeOverKey(k)).toBe(false);
  });

  it('mouse look and the wheel take over while flying; nothing happens without a pilot', () => {
    const { c, canvas } = setup();
    const kinds: TakeOverKind[] = [];
    c.onTakeOver = (k) => kinds.push(k);
    c.lock();
    expect(c.locked).toBe(true);
    // first motion after locking is filtered (settle window) — move a bit later
    const now = performance.now();
    vi.spyOn(performance, 'now').mockReturnValue(now + 500);
    doc.dispatchEvent(ev('mousemove', { movementX: 5, movementY: 0, buttons: 0 }));
    canvas.dispatchEvent(ev('wheel', { deltaY: 100, deltaMode: 0 }));
    expect(kinds).toEqual([]); // no pilot
    c.pilot = xPilot();
    doc.dispatchEvent(ev('mousemove', { movementX: 0, movementY: 0, buttons: 0 }));
    expect(kinds).toEqual([]); // no actual motion
    doc.dispatchEvent(ev('mousemove', { movementX: 4, movementY: -2, buttons: 0 }));
    canvas.dispatchEvent(ev('wheel', { deltaY: 100, deltaMode: 0 }));
    expect(kinds).toEqual(['look', 'wheel']);
  });

  it('nudge() places the observer without a fade and keeps the size', () => {
    const { c, camera, state } = setup();
    state.userScale = 0.004;
    c.nudge([0.3, 1.2, 0.1], [0.3, 1.2, -1]);
    expect(camera.position.toArray()).toEqual([0.3, 1.2, 0.1]);
    expect(state.effectiveScale).toBeCloseTo(0.004, 9);
    expect(c.teleporter.history.length).toBe(0);
  });
});
