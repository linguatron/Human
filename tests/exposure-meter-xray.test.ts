/**
 * The endoscope lamp and the X-ray: the dark see-through X-ray view pushes the image meter's correction
 * (src/render/exposureMeter.ts) and the reach (src/render/lighting.ts) up; fading back out, both must return to
 * the plain view's with the fade — not stay up and wash the opaque wall out until they adapt (the flash after the
 * left atrium in «Путь пищи»).
 */
import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { ExposureMeter, METER } from '../src/render/exposureMeter';
import { Lighting } from '../src/render/lighting';

describe('exposure meter: X-ray fade-out', () => {
  it('brings the correction back to the plain view with the fade, monotonically', () => {
    const m = new ExposureMeter(null);
    const dt = 1 / 60;
    // the plain view, metered at ×0.68
    m.correction = m.goal = 0.68;
    m.update(dt, true, false, 0);
    const plain = m.correction;
    // the X-ray fades in, the meter pushes the lamp to its maximum
    for (const x of [0.25, 0.5, 0.75, 1]) m.update(dt, true, false, x);
    m.correction = m.goal = 3;
    // fading out over 0.35 s
    const seen: number[] = [];
    for (let x = 1 - dt / 0.35; x > 0; x -= dt / 0.35) seen.push(m.update(dt, true, false, x));
    seen.push(m.update(dt, true, false, 0));
    for (let i = 1; i < seen.length; i++) expect(seen[i]).toBeLessThanOrEqual(seen[i - 1] + 1e-9);
    expect(seen[0]).toBeGreaterThan(2.5);
    expect(seen.at(-1)).toBeCloseTo(plain, 6);
    // halfway through the fade the lamp is mostly back: (½)^xrayFadePow of the way in log
    const mid = seen[Math.floor(seen.length / 2)];
    const want = Math.exp(Math.log(plain) + Math.log(3 / plain) * Math.pow(0.5, METER.xrayFadePow));
    expect(mid / want).toBeGreaterThan(0.9);
    expect(mid / want).toBeLessThan(1.1);
    expect(mid).toBeLessThan(Math.sqrt(3 * plain));
  });

  it('follows the darker see-through view at once while the X-ray fades in', () => {
    // a meter with a fake WebGL2 context whose readback returns the frame brightness the scene asks for
    let level = 88;
    const gl = {
      PIXEL_PACK_BUFFER: 1, STREAM_READ: 2, RGBA: 3, UNSIGNED_BYTE: 4, SYNC_GPU_COMMANDS_COMPLETE: 5, SYNC_STATUS: 6, SIGNALED: 7,
      drawingBufferWidth: 8, drawingBufferHeight: 8,
      isContextLost: () => false, isBuffer: () => true, createBuffer: () => ({}), deleteBuffer: () => {}, bindBuffer: () => {},
      bufferData: () => {}, readPixels: () => {}, fenceSync: () => ({}), deleteSync: () => {}, getSyncParameter: () => 7,
      getBufferSubData: (_t: number, _o: number, dst: Uint8Array) => { for (let i = 0; i < dst.length; i += 4) { dst[i] = dst[i + 1] = dst[i + 2] = Math.min(255, Math.round(level)); dst[i + 3] = 255; } },
    } as unknown as WebGL2RenderingContext;
    const m = new ExposureMeter(gl);
    const dt = 1 / 30;
    // the esophagus wall right in front of the lamp: metered down to ≈ ×0.3 (the left atrium stop, the test take)
    const wall = 88 / 0.3;
    for (let i = 0; i < 300; i++) { level = wall * m.correction; m.update(dt, true, false, 0); m.capture(); }
    expect(m.correction).toBeCloseTo(0.3, 1);
    // the X-ray fades in over 0.5 s: the see-through view behind the wall is ≈ 6× darker (mean 22 of 255 at ×0.29)
    const lows: number[] = [];
    let reached = -1;
    for (let i = 0; i < 60; i++) {
      const x = Math.min(1, (i + 1) * dt / 0.5);
      const base = wall * Math.exp(Math.log(1 / 6) * x);
      level = base * m.correction;
      lows.push(level);
      if (reached < 0 && x >= 1 && level > 0.75 * 88) reached = (i + 1) * dt;
      m.update(dt, true, false, x); m.capture();
    }
    // no dark dip below ≈ half the target, back near the target ≈ 0.3 s after the fade (was ≈ 1 s)
    expect(Math.min(...lows)).toBeGreaterThan(40);
    expect(reached).toBeGreaterThan(0);
    expect(reached).toBeLessThan(0.85);
    m.dispose();
  });

  it('leaves the correction alone without an X-ray', () => {
    const m = new ExposureMeter(null);
    m.correction = m.goal = 1;
    for (let i = 0; i < 10; i++) expect(m.update(1 / 60, true, false, 0)).toBeCloseTo(1, 9);
  });
});

describe('exposure: a teleport nearby', () => {
  it('snaps when told, although the jump is short (aortic bulb → coronary ostium, 2 cm at 3.7 mm)', () => {
    const L = new Lighting(new THREE.Scene());
    const r = L as unknown as { detectJump(p: THREE.Vector3, s: number): boolean };
    const a = new THREE.Vector3(-0.0119, 1.2587, 0.0409), b = new THREE.Vector3(-0.0021, 1.2402, 0.0405);
    r.detectJump(a, 0.0037);
    expect(r.detectJump(b, 0.0038)).toBe(false); // too near to be recognised by itself
    r.detectJump(a, 0.0037);
    L.viewJumped();
    expect(r.detectJump(b, 0.0038)).toBe(true);
    expect(r.detectJump(b, 0.0038)).toBe(false); // once
    L.dispose();
  });
});

describe('lamp reach: X-ray fade-out', () => {
  type Reach = { xrayReach(d0: number, jumped: boolean, xray: number): void };
  const d0 = 1e-3;

  it('brings the reach back to the plain view with the fade', () => {
    const L = new Lighting(new THREE.Scene());
    const r = L as unknown as Reach;
    L.reachFar = 0.01; L.reachStrength = 0;
    r.xrayReach(d0, false, 0);
    for (const x of [0.25, 0.5, 0.75, 1]) r.xrayReach(d0, false, x);
    // the X-ray: the depth meter sees far, the meter pushes the strength up
    L.reachFar = 0.03; L.reachStrength = 0.6;
    r.xrayReach(d0, false, 1);
    const top = L.reach;
    const seen: number[] = [];
    for (let x = 0.95; x > 0; x -= 0.05) { r.xrayReach(d0, false, x); seen.push(L.reach); }
    r.xrayReach(d0, false, 0);
    seen.push(L.reach);
    expect(seen[0]).toBeLessThan(top);
    for (let i = 1; i < seen.length; i++) expect(seen[i]).toBeLessThanOrEqual(seen[i - 1] + 1e-12);
    expect(L.reachStrength).toBe(0);
    expect(L.reachFar).toBeCloseTo(0.01, 12);
    expect(L.reach).toBeCloseTo(d0, 12);
    L.dispose();
  });

  it('keeps the reach after a jump in the X-ray (the plain view there is unknown)', () => {
    const L = new Lighting(new THREE.Scene());
    const r = L as unknown as Reach;
    L.reachFar = 0.01; L.reachStrength = 0;
    r.xrayReach(d0, false, 0);
    r.xrayReach(d0, false, 1);
    r.xrayReach(d0, true, 1);
    L.reachFar = 0.03; L.reachStrength = 0.6;
    r.xrayReach(d0, false, 0.5);
    r.xrayReach(d0, false, 0);
    expect(L.reachStrength).toBe(0.6);
    expect(L.reachFar).toBe(0.03);
    L.dispose();
  });
});
