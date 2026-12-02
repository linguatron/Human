import { describe, it, expect } from 'vitest';
import { InputState } from '../src/controls/InputState';

const key = (code: string, o: { repeat?: boolean; ctrlKey?: boolean; metaKey?: boolean; altKey?: boolean } = {}) => ({ code, ...o });

describe('input: keys', () => {
  it('maps WASD / Space / Shift to a movement intent', () => {
    const k = new InputState();
    k.keyDown(key('KeyW'), 0);
    k.keyDown(key('KeyD'), 0);
    k.keyDown(key('Space'), 0);
    expect(k.move()).toEqual({ forward: 1, right: 1, up: 1, sprint: false });
    k.keyDown(key('KeyS'), 0);
    k.keyDown(key('KeyA'), 0);
    k.keyDown(key('ShiftLeft'), 0);
    expect(k.move()).toEqual({ forward: 0, right: 0, up: 0, sprint: false });
    k.keyUp('KeyW');
    k.keyUp('KeyD');
    k.keyUp('Space');
    expect(k.move()).toEqual({ forward: -1, right: -1, up: -1, sprint: false });
  });

  it('leaves non-flight keys and Meta/Alt combos to App / the browser', () => {
    const k = new InputState();
    expect(k.keyDown(key('KeyT'), 0).handled).toBe(false);
    expect(k.keyDown(key('Digit1'), 0).handled).toBe(false);
    expect(k.keyDown(key('KeyW', { metaKey: true }), 0).handled).toBe(false);
    expect(k.keyDown(key('KeyD', { altKey: true }), 0).handled).toBe(false);
    expect(k.move().forward).toBe(0);
    // Ctrl alone is sprint, and Ctrl+S (sprint back) is ours (caller blocks the save dialog)
    expect(k.keyDown(key('ControlLeft', { ctrlKey: true }), 0).handled).toBe(true);
    expect(k.keyDown(key('KeyS', { ctrlKey: true }), 10).handled).toBe(true);
    expect(k.move()).toEqual({ forward: -1, right: 0, up: 0, sprint: true });
  });

  it('pressing ⌘ releases everything (macOS drops keyups while ⌘ is held)', () => {
    const k = new InputState();
    k.keyDown(key('KeyW'), 0);
    k.keyDown(key('MetaLeft', { metaKey: true }), 5);
    expect(k.move().forward).toBe(0);
  });

  it('double-tap W within 300 ms sprints until W is released', () => {
    const k = new InputState();
    k.keyDown(key('KeyW'), 0);
    k.keyUp('KeyW', 80);
    k.keyDown(key('KeyW'), 200);
    expect(k.sprint).toBe(true);
    k.keyDown(key('KeyW', { repeat: true }), 700); // auto-repeat does not matter
    expect(k.sprint).toBe(true);
    k.keyUp('KeyW', 900);
    expect(k.sprint).toBe(false);
    // slow double tap: no sprint
    k.keyDown(key('KeyW'), 2000);
    k.keyUp('KeyW', 2100);
    k.keyDown(key('KeyW'), 2400);
    expect(k.sprint).toBe(false);
  });

  it('Ctrl sprints while held; Ctrl tapped during W keeps sprinting until W is released', () => {
    const k = new InputState();
    k.keyDown(key('ControlLeft'), 0);
    expect(k.sprint).toBe(true);
    k.keyUp('ControlLeft', 100);
    expect(k.sprint).toBe(false);
    expect(k.ctrlRecently(300)).toBe(true);
    expect(k.ctrlRecently(1000)).toBe(false);
    k.keyDown(key('KeyW'), 2000);
    k.keyDown(key('ControlRight'), 2100);
    k.keyUp('ControlRight', 2150);
    expect(k.sprint).toBe(true);
    k.keyUp('KeyW', 3000);
    expect(k.sprint).toBe(false);
  });

  it('releaseAll clears keys and sprint', () => {
    const k = new InputState();
    k.keyDown(key('KeyW'), 0);
    k.keyDown(key('KeyW'), 100);
    k.keyDown(key('ShiftLeft'), 100);
    k.releaseAll();
    expect(k.move()).toEqual({ forward: 0, right: 0, up: 0, sprint: false });
  });

  it('Q/E step once per press and repeat (accelerating) while held', () => {
    const k = new InputState();
    expect(k.keyDown(key('KeyQ'), 0).scale).toBe(-1);
    expect(k.keyDown(key('KeyQ', { repeat: true }), 30).scale).toBe(0); // OS repeat ignored
    expect(k.tick(0.3)).toBe(0); // within the initial delay
    let steps = 0;
    for (let i = 0; i < 60; i++) steps += k.tick(1 / 60); // one more second held
    expect(steps).toBeLessThan(-3);
    expect(steps).toBeGreaterThan(-16);
    k.keyUp('KeyQ');
    expect(k.tick(1)).toBe(0);
    expect(k.keyDown(key('KeyE'), 0).scale).toBe(1);
  });
});

describe('input: wheel', () => {
  it('one step per mouse-wheel notch (≈100 px each)', () => {
    const k = new InputState();
    const steps: number[] = [];
    // slow notches (separate gestures)
    for (let i = 0; i < 3; i++) steps.push(k.wheel(-100, i * 300));
    expect(steps).toEqual([-1, -1, -1]);
    // fast spin: 6 notches 40 ms apart → every notch counts
    let n = 0;
    for (let i = 0; i < 6; i++) n += k.wheel(100, 2000 + i * 40);
    expect(n).toBe(6);
    // a free-spinning wheel (notches 10 ms apart) is rate-limited
    n = 0;
    for (let i = 0; i < 30; i++) n += k.wheel(100, 5000 + i * 10);
    expect(n).toBeLessThanOrEqual(10);
  });

  it('Firefox line mode and tiny mac deltas still react to a single notch', () => {
    const k = new InputState();
    expect(k.wheel(3 * 40, 0)).toBe(1);
    expect(k.wheel(-4, 1000)).toBe(-1);
  });

  it('a long trackpad swipe gives a bounded number of steps; jitter gives none', () => {
    const k = new InputState();
    let n = 0;
    for (let i = 0; i < 60; i++) n += k.wheel(8, i * 16); // ~1 s, 480 px
    expect(n).toBeGreaterThan(1);
    expect(n).toBeLessThanOrEqual(6);
    const j = new InputState();
    let m = 0;
    for (let i = 0; i < 20; i++) m += Math.abs(j.wheel(i % 2 ? 1 : -1, i * 16));
    expect(m).toBe(0);
  });
});

describe('input: mouse look filter', () => {
  it('accepts normal and ramped fast motion, drops isolated spikes and post-lock jumps', () => {
    const k = new InputState();
    k.onLock(0);
    expect(k.acceptLook(400, 0, 10)).toBe(false); // jump right after locking
    expect(k.acceptLook(5, -3, 120)).toBe(true);
    expect(k.acceptLook(900, 20, 140)).toBe(false); // isolated spike
    // a fast flick ramps up
    let ok = true;
    let t = 1000;
    for (const d of [20, 60, 120, 220, 320, 380, 300, 150]) { ok &&= k.acceptLook(d, 0, (t += 16)); }
    expect(ok).toBe(true);
    expect(k.acceptLook(5000, 0, 2000)).toBe(false);
    expect(k.acceptLook(NaN, 0, 2100)).toBe(false);
  });
});
