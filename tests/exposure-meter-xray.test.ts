/**
 * The endoscope lamp and the X-ray: the dark see-through X-ray view pushes the image meter's correction
 * (src/render/exposureMeter.ts) and the reach (src/render/lighting.ts) up; fading back out, both must return to
 * the plain view's with the fade — not stay up and wash the opaque wall out until they adapt (the flash after the
 * left atrium in «Путь пищи»).
 */
import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { ExposureMeter, meterAim, meterPush, meterStats, meterTarget, METER } from '../src/render/exposureMeter';
import { LIGHT, Lighting } from '../src/render/lighting';
import { openAhead } from '../src/render/openAhead';
import { LIGHT_OPEN, LIGHT_REACH, LIGHT_SOFT } from '../src/render/shaderUtil';
import { AppState } from '../src/app/state';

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

describe('lamp: a larger cavity ahead', () => {
  const S = 1e-3;
  /** A tube of radius r0 along −z with a cavity of radius r1 behind a narrowing (0.5 r0) at z = −zn. */
  const tube = (r0: number, r1: number, zn: number) => (x: number, y: number, z: number) => {
    const r = Math.hypot(x, y), d = -z - zn;
    const R = d < 0 ? r0 - 0.5 * r0 * Math.exp(-(d * d) / (r0 * r0)) : 0.5 * r0 + (r1 - 0.5 * r0) * Math.min(1, d / r1);
    return R - r;
  };

  it('openAhead: tells the cavity behind a narrowing from a plain tube, a bend and a tiny observer', () => {
    const ahead = [0, 0, -1];
    const o = openAhead(tube(2 * S, 10 * S, 8 * S), [0, 0, 0], ahead, S);
    expect(o.ratio).toBeGreaterThan(5);
    expect(Math.abs(o.at - 8 * S)).toBeLessThan(1.5 * S); // where the narrowing is
    // a narrowing with nothing larger behind it, and none at all
    expect(openAhead(tube(2 * S, 2 * S, 8 * S), [0, 0, 0], ahead, S).ratio).toBeLessThan(2.5);
    expect(openAhead(() => 1.25 * S, [0, 0, 0], ahead, S).ratio).toBeCloseTo(1, 9);
    // a wall across the axis ends the search
    expect(openAhead((_x, _y, z) => (z > -4 * S ? S : z > -5 * S ? 0 : 20 * S), [0, 0, 0], ahead, S).ratio).toBeCloseTo(1, 9);
    expect(openAhead(() => 500 * S, [0, 0, 0], ahead, S).ratio).toBeCloseTo(1, 9);
    // …also one thinner than the observer, wherever it stands between the steps
    for (const thick of [0.5, 0.8]) for (let z = 3; z < 5; z += 0.1) {
      const wall = (_x: number, _y: number, q: number) => {
        const a = -q / S - z; // sizes past the front of the wall
        return S * (a < 0 ? Math.min(1, -a) : a < thick ? -Math.min(a, thick - a) : Math.min(20, a - thick));
      };
      expect(openAhead(wall, [0, 0, 0], ahead, S).ratio, `${thick} at ${z.toFixed(1)}`).toBeCloseTo(1, 9);
    }
  });

  it('openAhead: in a long uneven tube the distance is that of its end, not of whichever place is narrowest', () => {
    const at: number[] = [];
    for (let p = 0; p < 5; p += 0.05) {
      const free = (x: number, y: number, z: number) => {
        const d = -z / S;
        return (d < 14 ? 1.5 + 0.045 * Math.sin(5.3 * d) : Math.min(1.5 + (d - 14), 14)) * S - Math.hypot(x, y);
      };
      const o = openAhead(free, [0, 0, -p * S], [0, 0, -1], S);
      if (o.ratio > 4) at.push(p + o.at / S);
    }
    expect(at.length).toBeGreaterThan(50);
    for (const a of at) { expect(a).toBeGreaterThan(12); expect(a).toBeLessThan(15.5); }
  });

  it('lights the cavity before the passage, keeps the light of every wall before the narrowing, and gives it back afterwards', () => {
    const camera = new THREE.PerspectiveCamera(70, 1.5, 1e-5, 50), L = new Lighting(new THREE.Scene()), state = new AppState();
    state.insideness = 1; state.effectiveScale = S; state.wallDist = 1.5 * S;
    const meter = { depth: { p10: 1.5 * S, p50: 4 * S, far: 40 * S, open: 0 }, push: -1, update: () => 1, dispose() {} };
    (L as unknown as { meter: unknown }).meter = meter;
    const run = (n: number) => { for (let i = 0; i < n; i++) { meter.depth = { ...meter.depth }; L.update(camera, state, 1 / 60); } };
    /** Irradiance of a wall at distance d with the reach compensation (the shader's tsReachGain). */
    const lit = (d: number) => {
      const u = LIGHT_REACH.value, o = LIGHT_OPEN.value, full = Math.pow(Math.max(d / u.x, 1), u.y);
      const g0 = u.z > 1 ? Math.min(full, u.z) : 1;
      const g = g0 * Math.pow(Math.max(Math.min(full, o.z) / g0, 1), o.y * THREE.MathUtils.smoothstep(d, o.x, 1.5 * o.x + 1e-9));
      return (L.lamp.intensity / (d * d + LIGHT_SOFT.value)) * g;
    };
    run(60);
    const near = [1.5, 3, 5].map((k) => lit(k * S)), far = lit(20 * S);
    expect(L.opening).toBe(0);
    state.openAhead = { ratio: 6, at: 5 * S };
    run(24); // 0.4 s
    expect(L.opening).toBeGreaterThan(0.85);
    [1.5, 3, 5].forEach((k, i) => expect(lit(k * S) / near[i]).toBeCloseTo(1, 2));
    expect(lit(20 * S) / far).toBeGreaterThan(20);
    // the cavity lost before the passage (one query, a view turned aside): the walls in front never flash
    const flash = () => Math.max(...[1.5, 3, 5].map((k, i) => lit(k * S) / near[i]));
    state.openAhead = { ratio: 3.4, at: 2 * S };
    for (let i = 0; i < 6; i++) { run(1); expect(flash()).toBeLessThan(1.15); }
    expect(L.opening).toBeGreaterThan(0.85);
    state.openAhead = { ratio: 6, at: 5 * S }; run(24);
    state.openAhead = { ratio: 1, at: 0 }; run(6);
    expect(L.opening).toBeGreaterThan(0.85);
    for (let i = 0; i < 120; i++) { run(1); expect(flash()).toBeLessThan(1.02); }
    expect(L.opening).toBeLessThan(0.05);
    // the X-ray closes it as well, at once and without a flash, and it does not open there
    state.openAhead = { ratio: 6, at: 5 * S }; run(30);
    expect(L.opening).toBeGreaterThan(0.85);
    for (let i = 0; i < 90; i++) { L.update(camera, state, 1 / 60, Math.min(1, (i + 1) / 30)); expect(flash()).toBeLessThan(1.02); }
    expect(L.opening).toBeLessThan(0.05);
    // flown through: closes over seconds, never within a frame
    run(30);
    expect(L.opening).toBeGreaterThan(0.85);
    for (let i = 0; i < 40; i++) { camera.position.z -= 0.1 * S; camera.updateMatrixWorld(); state.openAhead = { ratio: 6, at: (5 - 0.1 * i) * S }; run(1); }
    state.openAhead = { ratio: 1, at: 0 };
    let last = lit(20 * S), step = 1;
    for (let i = 0; i < 540; i++) { run(1); const v = lit(20 * S); step = Math.min(step, v / last); last = v; }
    expect(step).toBeGreaterThan(0.9);
    expect(L.opening).toBeLessThan(0.01);
    /** Through a narrowing 5 sizes ahead, then n frames on. */
    const pass = (n: number) => {
      state.openAhead = { ratio: 6, at: 5 * S }; run(30);
      for (let i = 0; i < 40; i++) { camera.position.z -= 0.1 * S; camera.updateMatrixWorld(); state.openAhead = { ratio: 6, at: (5 - 0.1 * i) * S }; run(1); }
      state.openAhead = { ratio: 1, at: 0 }; run(n);
    };
    // a moderately larger space seen just behind the passage is not the cavity again: the light goes on closing
    pass(16);
    const start = L.opening, before = lit(4 * S);
    state.openAhead = { ratio: 3.3, at: 9 * S };
    for (let i = 0, o = start; i < 60; i++) { run(1); expect(L.opening).toBeLessThanOrEqual(o); o = L.opening; }
    expect(lit(4 * S)).toBeGreaterThan(0.5 * before);
    // another narrowing while the light of the last one still closes: the walls in front of it do not flash
    for (const wait of [60, 240, 480]) for (const at of [8, 14]) {
      L.viewJumped(); state.openAhead = { ratio: 1, at: 0 }; run(60);
      const base = lit(0.8 * at * S);
      pass(wait);
      const from = Math.max(lit(0.8 * at * S) / base, 1);
      state.openAhead = { ratio: 6, at: at * S };
      let peak = 0;
      for (let i = 0; i < 90; i++) { run(1); peak = Math.max(peak, lit(0.8 * at * S) / base); }
      expect(peak / from, `${wait} frames after, ${at} sizes ahead`).toBeLessThan(1.6);
      expect(L.opening).toBeGreaterThan(0.85);
    }
    // none after a jump: what was ahead there is not ahead here
    state.openAhead = { ratio: 6, at: 5 * S }; run(30);
    L.viewJumped(); run(3);
    expect(L.opening).toBe(0);
    L.dispose();
  });
});

describe('exposure of pale and dark tissue', () => {
  const frame = (c: number[], k = 1) => meterStats(new Uint8Array(Array.from({ length: 64 }, () => [...c.map((v) => Math.round(v * k)), 255]).flat()));

  it('pale tissue stays paler, dark and saturated tissue and grey do not; without a step', () => {
    expect(meterAim(1)).toBe(METER.target);
    expect(meterAim(METER.max)).toBeLessThan(METER.target);
    // the lining of the appendix, of an artery and a vein, a grey frame
    expect(meterAim(1, frame([119, 78, 65]).white)).toBeGreaterThan(1.15 * METER.target);
    expect(meterAim(1, frame([136, 46, 48]).white)).toBe(METER.target);
    expect(meterAim(1, frame([112, 50, 53]).white)).toBe(METER.target);
    expect(meterAim(1, frame([90, 90, 90]).white)).toBe(METER.target);
    // … nor a pale one with its highlights at their limit
    expect(meterAim(1, frame([119, 78, 65]).white, METER.highTarget)).toBe(METER.target);
    let last = meterAim(1, 0);
    for (let w = 0; w <= 1; w += 0.005) {
      const a = meterAim(1, w);
      expect(Math.abs(a / last - 1)).toBeLessThan(0.02);
      expect(a).toBeLessThanOrEqual(METER.target * (1 + METER.paleLift) + 1e-9);
      last = a;
    }
  });

  it('asks the same of a pale wall whatever correction it is seen at', () => {
    const ask = (c: number) => meterTarget(frame([119, 78, 65], 1.05), c) / c;
    expect(ask(0.38)).toBeCloseTo(ask(1.05), 9);
    expect(ask(2.1)).toBeCloseTo(ask(1.05), 9);
    expect(ask(0.38)).toBeGreaterThan(1.1);
    // brightened to its aim it stays there
    const aim = frame([119, 78, 65], 1.24);
    expect(Math.abs(Math.log(meterTarget(aim, 1)))).toBeLessThan(0.05);
    expect(meterPush(aim, 1)).toBe(0);
  });
});
