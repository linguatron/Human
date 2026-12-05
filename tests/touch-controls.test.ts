/**
 * Touch on the scene through FlyControls (src/controls/touchInput.ts + FlyControls) against a fake
 * DOM in Node: touch flight without pointer lock, stick / buttons / look / pinch, the input mode,
 * cancel paths, the autopilot take-over and the desktop paths left as they were.
 */
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import * as THREE from 'three';
import { FlyControls, PINCH_GAIN, type Pilot, type TakeOverKind } from '../src/controls/FlyControls';
import { AppState } from '../src/app/state';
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
let win: EventTarget & { innerWidth?: number; innerHeight?: number; matchMedia?: (q: string) => { matches: boolean } };

class FakeCanvas extends EventTarget {
  tagName = 'CANVAS';
  style: Record<string, string> & { setProperty?: (k: string, v: string) => void } = {};
  captured = new Set<number>();
  requests = 0;
  getBoundingClientRect() { return { left: 0, top: 0, width: 375, height: 812 }; }
  setPointerCapture(id: number) { this.captured.add(id); }
  requestPointerLock(): Promise<void> {
    this.requests++;
    doc.pointerLockElement = this;
    doc.dispatchEvent(new Event('pointerlockchange'));
    return Promise.resolve();
  }
}

const runtime = (free: (x: number, y: number, z: number) => number) => ({ free }) as unknown as AnatomyRuntime;

/** A PointerEvent stand-in (Node has none): Event + the fields TouchInput reads. */
function pev(type: string, id: number, x: number, y: number, t: number, pointerType = 'touch'): Event {
  const e = Object.assign(new Event(type, { cancelable: true }), { pointerId: id, pointerType, clientX: x, clientY: y, button: 0 });
  Object.defineProperty(e, 'timeStamp', { value: t });
  return e;
}

function setup(opts: { coarse?: boolean; fine?: boolean; open?: boolean } = {}) {
  win.innerWidth = 375;
  win.innerHeight = 812;
  win.matchMedia = (q: string) => ({ matches: q.includes('coarse') ? !!opts.coarse : q.includes('fine') ? !!opts.fine : false });
  const camera = new THREE.PerspectiveCamera(70, 1, 0.001, 50);
  const canvas = new FakeCanvas();
  const state = new AppState();
  const c = new FlyControls(camera, canvas as unknown as HTMLElement, runtime(opts.open ? () => 1 : (_x, _y, z) => z + 1), state);
  c.setPose({ pos: [0, 1, 0], look: [0, 1, -1], scale: 0.1 });
  let locks = 0;
  doc.addEventListener('pointerlockchange', () => { locks++; state.set('flying', c.locked); });
  return { camera, canvas, state, c, locks: () => locks };
}
const frames = (c: FlyControls, n: number) => { for (let i = 0; i < n; i++) c.update(1 / 60); };
const dir = (camera: THREE.PerspectiveCamera) => camera.getWorldDirection(new THREE.Vector3());

beforeEach(() => {
  doc = new FakeDoc();
  win = new EventTarget();
  vi.stubGlobal('document', doc);
  vi.stubGlobal('window', win);
});
afterEach(() => { vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe('touch controls', () => {
  it('a phone starts in touch mode; the canvas takes no page gestures', () => {
    const { c, canvas } = setup({ coarse: true });
    expect(c.touch.mode).toBe('touch');
    expect(c.touch.touchOnly).toBe(true);
    expect(canvas.style.touchAction).toBe('none');
    const desk = setup({ fine: true });
    expect(desk.c.touch.mode).toBe('mouse');
    expect(desk.c.touch.touchOnly).toBe(false);
  });

  it('a finger on the scene starts touch flight without pointer lock; the stick flies horizontally', () => {
    const { c, canvas, camera, state } = setup({ coarse: true });
    expect(c.locked).toBe(false);
    const down = pev('pointerdown', 1, 60, 700, 0);
    canvas.dispatchEvent(down);
    expect(down.defaultPrevented).toBe(true); // no emulated mouse events / scrolling
    expect(c.locked).toBe(true);
    expect(state.flying).toBe(true);
    expect(canvas.requests).toBe(0);
    expect(canvas.captured.has(1)).toBe(true);
    canvas.dispatchEvent(pev('pointermove', 1, 60, 640, 16));
    const p0 = camera.position.clone();
    frames(c, 60);
    const d = camera.position.clone().sub(p0);
    expect(d.z).toBeLessThan(-0.05); // forward = −z here
    expect(Math.abs(d.y)).toBeLessThan(1e-9); // horizontal
    expect(c.steering).toBe(true);
    canvas.dispatchEvent(pev('pointerup', 1, 60, 640, 1000));
    expect(c.steering).toBe(false);
    // lock() in touch mode (e.g. «Продолжить» in a dialog) is touch flight too
    c.unlock();
    expect(c.locked).toBe(false);
    c.lock();
    expect(c.locked).toBe(true);
    expect(canvas.requests).toBe(0);
  });

  it('▲ / ▼ buttons fly up / down, the sprint switch speeds up', () => {
    const { c, camera } = setup({ coarse: true });
    c.touch.setButton('up', true, 5);
    expect(c.locked).toBe(true);
    const y0 = camera.position.y;
    frames(c, 30);
    expect(camera.position.y).toBeGreaterThan(y0 + 0.01);
    c.touch.setButton('up', false, 5);
    frames(c, 60);
    const y1 = camera.position.y;
    c.touch.setButton('down', true, 6);
    frames(c, 30);
    expect(camera.position.y).toBeLessThan(y1);
    c.touch.setButton('down', false, 6);
    // sprint: same stick, ≈ 2.5× the distance
    const run = (sprint: boolean) => {
      const s = setup({ coarse: true, open: true });
      if (sprint) s.c.touch.setButton('sprint', true);
      s.canvas.dispatchEvent(pev('pointerdown', 1, 60, 700, 0));
      s.canvas.dispatchEvent(pev('pointermove', 1, 60, 650, 16)); // inside the rim: no push-sprint
      const z0 = s.camera.position.z;
      frames(s.c, 180);
      return z0 - s.camera.position.z;
    };
    expect(run(true) / run(false)).toBeGreaterThan(2); // ×2.5 at cruise (the start accelerates)
    // pushing the stick well past its rim sprints too
    const s = setup({ coarse: true });
    s.canvas.dispatchEvent(pev('pointerdown', 1, 60, 700, 0));
    s.canvas.dispatchEvent(pev('pointermove', 1, 60, 600, 16));
    expect(s.c.touch.gestures.axes().sprint).toBe(true);
  });

  it('drag-to-look turns the view (right drag → turn right, down drag → look down); taps do not', () => {
    const { c, canvas, camera } = setup({ coarse: true });
    const f0 = dir(camera);
    canvas.dispatchEvent(pev('pointerdown', 2, 250, 400, 0));
    canvas.dispatchEvent(pev('pointermove', 2, 253, 401, 16));
    frames(c, 1);
    expect(dir(camera).angleTo(f0)).toBeLessThan(1e-9);
    canvas.dispatchEvent(pev('pointermove', 2, 330, 400, 600));
    frames(c, 1);
    const f1 = dir(camera);
    expect(f1.x).toBeGreaterThan(0.2); // looking −z, a drag to the right turns towards +x
    canvas.dispatchEvent(pev('pointermove', 2, 330, 480, 1200));
    frames(c, 1);
    expect(dir(camera).y).toBeLessThan(-0.2);
    // the look speed setting scales it
    canvas.dispatchEvent(pev('pointerup', 2, 330, 480, 1300));
    const a = setup({ coarse: true }), b = setup({ coarse: true });
    b.c.touch.lookSpeed = 1.6;
    for (const s of [a, b]) {
      s.canvas.dispatchEvent(pev('pointerdown', 2, 250, 400, 0));
      s.canvas.dispatchEvent(pev('pointermove', 2, 290, 400, 1000));
      frames(s.c, 1);
    }
    const ang = (s: typeof a) => dir(s.camera).angleTo(new THREE.Vector3(0, 0, -1));
    expect(ang(b) / ang(a)).toBeCloseTo(1.6, 2);
  });

  it('pinch: spreading two fingers to twice the distance makes the observer 4× smaller', () => {
    const { c, canvas, state } = setup({ coarse: true });
    const u0 = state.userScale;
    canvas.dispatchEvent(pev('pointerdown', 1, 150, 300, 0));
    canvas.dispatchEvent(pev('pointerdown', 2, 250, 300, 10));
    expect(c.touch.gestures.role(1)).toBe('pinch');
    // 100 → 216 px: the first 8 px are the slop, then ×2 (108 → 216)
    canvas.dispatchEvent(pev('pointermove', 2, 366, 300, 30));
    frames(c, 1);
    expect(state.userScale / u0).toBeCloseTo(Math.pow(0.5, PINCH_GAIN), 6);
    // pinching back in grows it again; no look, no flight from a pinch
    canvas.dispatchEvent(pev('pointermove', 2, 250, 300, 60));
    frames(c, 1);
    expect(state.userScale).toBeGreaterThan(u0 * 0.3);
    expect(c.touch.gestures.takeLook()).toEqual([0, 0]);
  });

  it('pointercancel, losing focus, a hidden page and unlock() drop the fingers', () => {
    const { c, canvas } = setup({ coarse: true });
    const hold = () => {
      canvas.dispatchEvent(pev('pointerdown', 1, 60, 700, 0));
      canvas.dispatchEvent(pev('pointermove', 1, 60, 640, 16));
      c.touch.setButton('up', true, 9);
      expect(c.steering).toBe(true);
    };
    hold();
    canvas.dispatchEvent(pev('pointercancel', 1, 60, 640, 20));
    c.touch.setButton('up', false, 9);
    expect(c.steering).toBe(false);
    hold();
    win.dispatchEvent(new Event('blur'));
    expect(c.steering).toBe(false);
    hold();
    doc.hidden = true;
    doc.dispatchEvent(new Event('visibilitychange'));
    expect(c.steering).toBe(false);
    doc.hidden = false;
    hold();
    win.dispatchEvent(new Event('orientationchange'));
    expect(c.steering).toBe(false);
    hold();
    c.unlock(); // a dialog opened
    expect(c.steering).toBe(false);
    expect(c.locked).toBe(false);
    // moves / ups of a finger the scene does not own are ignored
    canvas.dispatchEvent(pev('pointermove', 1, 60, 500, 40));
    canvas.dispatchEvent(pev('pointerup', 1, 60, 500, 50));
    expect(c.touch.gestures.count).toBe(0);
  });

  it('hybrid laptop: the mouse switches to the mouse layout, a touch back; mouse buttons never reach the stick', () => {
    const { c, canvas } = setup({ coarse: false, fine: true });
    const modes: string[] = [];
    c.touch.onMode = (m) => modes.push(m);
    canvas.dispatchEvent(pev('pointerdown', 1, 60, 700, 0, 'mouse'));
    expect(c.touch.gestures.count).toBe(0);
    win.dispatchEvent(pev('pointerdown', 3, 300, 300, 0, 'touch'));
    expect(c.touch.mode).toBe('touch');
    win.dispatchEvent(pev('pointerdown', 4, 300, 300, 0, 'mouse'));
    expect(c.touch.mode).toBe('mouse');
    expect(modes).toEqual(['touch', 'mouse']);
    // in mouse mode lock() asks for real pointer lock again
    c.lock();
    expect(canvas.requests).toBe(1);
    expect(doc.pointerLockElement).toBe(canvas);
    // a phone never leaves touch mode (emulated mouse events)
    const phone = setup({ coarse: true });
    win.dispatchEvent(pev('pointerdown', 4, 300, 300, 0, 'mouse'));
    expect(phone.c.touch.mode).toBe('touch');
  });

  it('hybrid: a mouse click on the scene during touch flight captures the mouse without an unlock in between', () => {
    const { c, canvas, state } = setup({ coarse: false, fine: true });
    win.dispatchEvent(pev('pointerdown', 3, 300, 300, 0, 'touch'));
    canvas.dispatchEvent(pev('pointerdown', 3, 300, 300, 0, 'touch'));
    expect(c.locked).toBe(true);
    expect(state.flying).toBe(true);
    const seen: boolean[] = [];
    doc.addEventListener('pointerlockchange', () => seen.push(c.locked));
    win.dispatchEvent(pev('pointerdown', 4, 300, 300, 0, 'mouse'));
    expect(c.touch.mode).toBe('mouse');
    c.lock(); // App: click on the canvas
    expect(canvas.requests).toBe(1);
    expect(seen).toEqual([true]); // never "unlocked" (a running tour would take that for Esc)
    expect(state.flying).toBe(true);
    expect(c.touch.gestures.count).toBe(0); // the touch finger was dropped
    // touch mode: lock() while flying is a no-op
    win.dispatchEvent(pev('pointerdown', 5, 300, 300, 0, 'touch'));
    c.lock();
    expect(canvas.requests).toBe(1);
  });

  it('touch flight: a moving mouse does not turn the view (only pointer lock or the drag fallback do)', () => {
    const { c, canvas, camera } = setup({ coarse: true, fine: true });
    canvas.dispatchEvent(pev('pointerdown', 1, 300, 300, 0));
    canvas.dispatchEvent(pev('pointerup', 1, 300, 300, 10));
    expect(c.locked).toBe(true);
    const f0 = dir(camera);
    doc.dispatchEvent(Object.assign(new Event('mousemove'), { movementX: 200, movementY: 0, buttons: 0 }));
    frames(c, 1);
    expect(dir(camera).angleTo(f0)).toBeLessThan(1e-9);
  });

  it('autopilot: the stick or ▲ / ▼ takes over like a key, a drag like the mouse, a pinch like the wheel; tilting the device does not', () => {
    const kinds: TakeOverKind[] = [];
    const pilot: Pilot = { drive: (_dt, model, input) => { model.setDirection(1, 0, 0); input.world = [0.2, 0, 0]; return 0.05; } };
    const { c, canvas } = setup({ coarse: true });
    c.onTakeOver = (k) => { kinds.push(k); c.pilot = null; };
    const arm = () => { c.pilot = pilot; frames(c, 2); };

    arm();
    canvas.dispatchEvent(pev('pointerdown', 1, 60, 700, 0));
    frames(c, 2);
    expect(kinds).toEqual([]); // a finger resting on the stick is not steering yet
    canvas.dispatchEvent(pev('pointermove', 1, 60, 640, 16));
    frames(c, 1);
    expect(kinds).toEqual(['key']);
    canvas.dispatchEvent(pev('pointerup', 1, 60, 640, 20));

    arm();
    canvas.dispatchEvent(pev('pointerdown', 2, 250, 400, 100));
    canvas.dispatchEvent(pev('pointermove', 2, 300, 400, 200));
    frames(c, 1);
    expect(kinds).toEqual(['key', 'look']);
    canvas.dispatchEvent(pev('pointerup', 2, 300, 400, 220));

    arm();
    canvas.dispatchEvent(pev('pointerdown', 3, 150, 300, 300));
    canvas.dispatchEvent(pev('pointerdown', 4, 250, 300, 310));
    canvas.dispatchEvent(pev('pointermove', 4, 330, 300, 330));
    frames(c, 1);
    expect(kinds).toEqual(['key', 'look', 'wheel']);
    canvas.dispatchEvent(pev('pointerup', 3, 150, 300, 340));
    canvas.dispatchEvent(pev('pointerup', 4, 330, 300, 340));

    arm();
    c.touch.setButton('down', true, 8);
    frames(c, 1);
    expect(kinds).toEqual(['key', 'look', 'wheel', 'key']);
    c.touch.setButton('down', false, 8);

    // device orientation under the autopilot: ignored, never a take-over
    arm();
    c.touch.gyro.look.sample(0, 90, 0);
    c.touch.gyro.look.sample(10, 90, 0);
    frames(c, 1);
    expect(kinds).toHaveLength(4);
    expect(c.pilot).toBe(pilot);
  });

  it('device orientation turns the view while the user flies', () => {
    const { c, camera } = setup({ coarse: true });
    const f0 = dir(camera);
    c.touch.gyro.look.sample(0, 90, 0);
    c.touch.gyro.look.sample(0, 100, 0); // tilt the top back 10°: look up 10°
    frames(c, 1);
    const f1 = dir(camera);
    expect(Math.asin(f1.y) * 180 / Math.PI).toBeCloseTo(10, 3);
    c.touch.gyro.look.sample(15, 100, 0); // turn left 15°
    frames(c, 1);
    const h0 = new THREE.Vector2(f0.x, f0.z), h1 = new THREE.Vector2(dir(camera).x, dir(camera).z);
    // −z → turned left (towards −x) by 15°
    expect(dir(camera).x).toBeLessThan(0);
    expect(Math.acos(h0.normalize().dot(h1.normalize())) * 180 / Math.PI).toBeCloseTo(15, 3);
  });
});
