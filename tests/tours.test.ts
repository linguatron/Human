/**
 * Guided tours: path spline (arc length, sampling, projection), autopilot through the real flight
 * model (speed ∝ size, size cap ahead of narrowings, stops, pause, damped view, recovery), the
 * route resolver against the real anatomy (every tour of src/data/tours.ts) and the tour player.
 */
import { describe, it, expect, beforeAll } from 'vitest';
import type { V3 } from '../src/sdf/types';
import { PathSpline, catmullRom } from '../src/tours/spline';
import { Autopilot, DEFAULT_PILOT, type PilotLeg } from '../src/tours/autopilot';
import { FlightModel, type FlightSettings, type MoveInput } from '../src/controls/FlightModel';
import { RouteResolver, JOIN_DISTANCE, dwellTime, type RouteContext } from '../src/tours/route';
import { TourPlayer, type TourHost, type TourView } from '../src/tours/player';
import { TOURS, type TourDef } from '../src/data/tours';
import { AppState } from '../src/app/state';
import type { FlyControls } from '../src/controls/FlyControls';
import { MODULES } from '../src/anatomy/modules';
import { buildAnatomy, type Anatomy } from '../src/anatomy/registry';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import { LAYERS, type LabelDef, type PathDef, type Poi } from '../src/anatomy/types';
import { assignHotkeys, BUILTIN_POIS } from '../src/data/pois';
import { Narrator } from '../src/tours/narrator';

const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// ───────────── fake fields: tubes around a polyline (positive = free space) ─────────────

/** Distance from p to segment ab. */
function segDist(p: V3, a: V3, b: V3): number {
  const ex = b[0] - a[0], ey = b[1] - a[1], ez = b[2] - a[2];
  const ee = ex * ex + ey * ey + ez * ez;
  let u = ee > 0 ? ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey + (p[2] - a[2]) * ez) / ee : 0;
  u = Math.max(0, Math.min(1, u));
  return Math.hypot(a[0] + ex * u - p[0], a[1] + ey * u - p[1], a[2] + ez * u - p[2]);
}
/** Free space inside a tube around the polyline pts, radius r(i) along segment i (solid elsewhere). */
function tubeField(pts: V3[], r: (i: number) => number) {
  const f = {
    calls: 0,
    free: (x: number, y: number, z: number) => {
      f.calls++;
      let best = -Infinity;
      for (let i = 0; i < pts.length - 1; i++) best = Math.max(best, r(i) - segDist([x, y, z], pts[i], pts[i + 1]));
      return best;
    },
  };
  return f;
}

const L_PATH: V3[] = [[0, 0, 0], [0.05, 0, 0], [0.1, 0, 0], [0.1, 0, -0.05], [0.1, 0, -0.1]];

function fly(model: FlightModel, ap: Autopilot, seconds: number, each?: (t: number) => void, set: Partial<FlightSettings> = {}) {
  const world: V3 = [0, 0, 0];
  const inp: MoveInput = { forward: 0, right: 0, up: 0, sprint: false, world };
  const s: FlightSettings = { collision: true, autoScale: true, userScale: 0.25, ...set };
  const dt = 1 / 60;
  for (let t = 0; t < seconds; t += dt) {
    s.userScale = ap.drive(dt, model, world);
    model.update(dt, inp, s);
    each?.(t);
  }
}

function start(field: { free(x: number, y: number, z: number): number }, sp: PathSpline, s = 0): FlightModel {
  const m = new FlightModel(field);
  const p = sp.pointAt(s), q = sp.pointAt(s + 0.002);
  m.place(p, q, 0.8 * field.free(...p), { collision: true, autoScale: true, userScale: 0.8 * field.free(...p) });
  return m;
}

describe('tours: path spline', () => {
  it('passes through the control points; arc length of a straight line is exact', () => {
    const sp = new PathSpline([[0, 0, 0], [0.1, 0, 0], [0.3, 0, 0]]);
    expect(sp.length).toBeCloseTo(0.3, 9);
    expect(sp.sAtPoint(1)).toBeCloseTo(0.1, 9);
    for (const s of [0, 0.05, 0.1, 0.2, 0.3]) expect(sp.pointAt(s)[0]).toBeCloseTo(s, 6);
    expect(sp.tangentAt(0.15)).toEqual([1, 0, 0].map((v) => expect.closeTo(v, 9)));
    // clamped outside the range
    expect(sp.pointAt(-1)[0]).toBe(0);
    expect(sp.pointAt(5)[0]).toBeCloseTo(0.3, 12);
  });

  it('centripetal: no overshoot or loops with very uneven point spacing', () => {
    const pts: V3[] = [[0, 0, 0], [0.07, 0, 0], [0.0705, 0.0005, 0], [0.071, 0.06, 0], [0.071, 0.0605, 0.0005]];
    const sp = new PathSpline(pts);
    for (let i = 0; i < pts.length; i++) expect(dist(sp.pointAt(sp.sAtPoint(i)), pts[i])).toBeLessThan(1e-9);
    // every sample stays near the polyline (a uniform Catmull-Rom would swing out by centimetres here)
    let worst = 0;
    for (let s = 0; s <= sp.length; s += 0.0005) {
      const p = sp.pointAt(s);
      let d = Infinity;
      for (let i = 0; i < pts.length - 1; i++) d = Math.min(d, segDist(p, pts[i], pts[i + 1]));
      worst = Math.max(worst, d);
    }
    expect(worst).toBeLessThan(0.0015);
    // uniform parameterisation overshoots on the same points (sanity check of the claim above)
    const o: V3 = [0, 0, 0];
    catmullRom(pts[0], pts[1], pts[2], pts[3], 0.5, 0, o);
    expect(Math.abs(o[0] - 0.0705)).toBeGreaterThan(0.002);
  });

  it('arc length matches a fine resampling; duplicates are dropped; degenerate input throws', () => {
    const pts: V3[] = [[0, 0, 0], [0, 0, 0], [0.02, 0.01, 0], [0.04, 0, 0.01], [0.04, 0, 0.01], [0.06, -0.02, 0.01]];
    const sp = new PathSpline(pts);
    let L = 0, prev = sp.pointAt(0);
    for (let k = 1; k <= 20000; k++) { const p = sp.pointAt((sp.length * k) / 20000); L += dist(p, prev); prev = p; }
    expect(L).toBeCloseTo(sp.length, 6);
    expect(sp.sAtPoint(1)).toBe(0); // the duplicate maps to the first point
    expect(sp.sAtPoint(4)).toBe(sp.sAtPoint(3));
    expect(() => new PathSpline([[0, 0, 0], [0, 0, 0]])).toThrow();
    expect(() => new PathSpline([[0, 0, 0], [Number.NaN, 0, 0]])).toThrow();
  });

  it('projection finds the nearest point, restricted to a window', () => {
    // a hairpin: two parallel legs 4 mm apart
    const sp = new PathSpline([[0, 0, 0], [0.05, 0, 0], [0.052, 0.002, 0], [0.05, 0.004, 0], [0, 0.004, 0]]);
    const p: V3 = [0.02, 0.0015, 0];
    // brute force over a fine resampling
    const brute = (a: number, b: number) => {
      let bd = Infinity, bs = 0;
      for (let k = 0; k <= 40000; k++) { const s = a + ((b - a) * k) / 40000; const d = dist(sp.pointAt(s), p); if (d < bd) { bd = d; bs = s; } }
      return { s: bs, d: bd };
    };
    const all = sp.project(p), ref = brute(0, sp.length);
    expect(all.d).toBeCloseTo(ref.d, 6);
    expect(all.s).toBeCloseTo(ref.s, 4);
    expect(all.s).toBeLessThan(0.05);
    // searched only on the return leg it answers from there (the autopilot's window keeps it on its turn)
    const back = sp.project(p, sp.length - 0.04, sp.length), refBack = brute(sp.length - 0.04, sp.length);
    expect(back.s).toBeGreaterThan(sp.length - 0.04);
    expect(back.d).toBeCloseTo(refBack.d, 6);
    expect(back.d).toBeGreaterThan(all.d);
  });
});

describe('tours: autopilot through the flight model', () => {
  it('flies an L-shaped tube end to end without touching the wall, speed ∝ size', () => {
    const field = tubeField(L_PATH, () => 0.008);
    const sp = new PathSpline(L_PATH);
    // the cruise law itself (the long-stretch boost off; see the next test and tours-boost.test.ts)
    const ap = new Autopilot({ spline: sp, s0: 0, s1: sp.length, stops: [] }, field.free, { boostMax: 1 });
    const m = start(field, sp);
    let minRel = Infinity, ended = -1, maxRate = 0;
    let prev = m.direction();
    const speeds: number[] = [];
    fly(m, ap, 30, (t) => {
      minRel = Math.min(minRel, field.free(...m.pos) / m.radius);
      const d = m.direction();
      maxRate = Math.max(maxRate, Math.acos(Math.min(1, d[0] * prev[0] + d[1] * prev[1] + d[2] * prev[2])) * 60);
      prev = d;
      if (t > 1 && t < 3) speeds.push(m.speed / m.scale);
      if (ap.events.some((e) => e.type === 'end') && ended < 0) ended = t;
    });
    expect(ended).toBeGreaterThan(0);
    expect(dist(m.pos, L_PATH[4])).toBeLessThan(0.6 * m.scale);
    expect(minRel).toBeGreaterThan(1.5); // the collision sphere never reached the wall
    // cruise ≈ 2.5 observer sizes per second (bends slow it down a little)
    const v = speeds.reduce((a, b) => a + b, 0) / speeds.length;
    expect(v).toBeGreaterThan(1.6);
    expect(v).toBeLessThan(2.6);
    // auto-scale fills ≈ 0.8 of the free space
    expect(m.scale).toBeGreaterThan(0.8 * 0.008 * 0.6);
    expect(m.scale).toBeLessThanOrEqual(0.8 * 0.008 + 1e-9);
    // the view turns smoothly at the 90° bend
    expect(maxRate).toBeLessThanOrEqual(DEFAULT_PILOT.maxTurnRate * 1.02);
  });

  it('a long stretch flies faster (up to the boost cap), still clear of the wall and smooth', () => {
    const field = tubeField(L_PATH, () => 0.008);
    const sp = new PathSpline(L_PATH);
    const ap = new Autopilot({ spline: sp, s0: 0, s1: sp.length, stops: [] }, field.free);
    const m = start(field, sp);
    let minRel = Infinity, ended = -1, maxRate = 0, vMax = 0;
    let prev = m.direction();
    fly(m, ap, 30, (t) => {
      minRel = Math.min(minRel, field.free(...m.pos) / m.radius);
      const d = m.direction();
      maxRate = Math.max(maxRate, Math.acos(Math.min(1, d[0] * prev[0] + d[1] * prev[1] + d[2] * prev[2])) * 60);
      prev = d;
      vMax = Math.max(vMax, m.speed / m.scale);
      if (ap.events.some((e) => e.type === 'end') && ended < 0) ended = t;
    });
    expect(ended).toBeGreaterThan(0);
    expect(minRel).toBeGreaterThan(1.5);
    expect(maxRate).toBeLessThanOrEqual(DEFAULT_PILOT.maxTurnRate * 1.02);
    expect(vMax).toBeGreaterThan(DEFAULT_PILOT.cruise * 1.2);
    expect(vMax).toBeLessThanOrEqual(DEFAULT_PILOT.boostCap * 1.05);
  });

  it('the user speed factor scales the cruise speed', () => {
    const straight: V3[] = [[0, 0, 0], [0.4, 0, 0]];
    const field = tubeField(straight, () => 0.005);
    const sp = new PathSpline(straight);
    const v = (k: number) => {
      const ap = new Autopilot({ spline: sp, s0: 0, s1: sp.length, stops: [] }, field.free, { boostMax: 1 });
      ap.speedFactor = k;
      const m = start(field, sp);
      fly(m, ap, 2);
      return m.speed / m.scale;
    };
    expect(v(1)).toBeCloseTo(2.5, 1);
    expect(v(2) / v(1)).toBeCloseTo(2, 1);
    expect(v(0.5) / v(1)).toBeCloseTo(0.5, 1);
  });

  it('shrinks before a narrowing (size cap from the free space ahead)', () => {
    // 10 mm tube, then 2 mm from x = 0.1
    const pts: V3[] = [[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]];
    const field = tubeField(pts, (i) => (i < 1 ? 0.01 : 0.002));
    const sp = new PathSpline(pts);
    const ap = new Autopilot({ spline: sp, s0: 0, s1: sp.length, stops: [] }, field.free);
    const m = start(field, sp);
    let atEntry = Infinity, minRel = Infinity;
    fly(m, ap, 45, () => {
      // the 10 mm capsule ends in a hemisphere: on the centre line the free space is down to 2 mm at x = 0.108
      if (m.pos[0] > 0.108 && atEntry === Infinity) atEntry = m.scale;
      minRel = Math.min(minRel, field.free(...m.pos) / m.radius);
    });
    expect(m.pos[0]).toBeGreaterThan(0.19);
    expect(atEntry).toBeLessThan(0.8 * 0.002 * 1.25); // already small when entering the narrow part
    expect(minRel).toBeGreaterThan(1.2);
  });

  it('halts at every stop in order, holds while paused, flies on after go()', () => {
    const straight: V3[] = [[0, 0, 0], [0.2, 0, 0]];
    const field = tubeField(straight, () => 0.005);
    const sp = new PathSpline(straight);
    const stops = [0, 0.05, 0.12];
    const ap = new Autopilot({ spline: sp, s0: 0, s1: sp.length, stops }, field.free);
    const m = start(field, sp);
    const seen: string[] = [];
    let t = 0;
    const world: V3 = [0, 0, 0];
    const inp: MoveInput = { forward: 0, right: 0, up: 0, sprint: false, world };
    const s: FlightSettings = { collision: true, autoScale: true, userScale: 0.004 };
    const step = (n: number) => {
      for (let i = 0; i < n; i++) {
        s.userScale = ap.drive(1 / 60, m, world);
        m.update(1 / 60, inp, s);
        t += 1 / 60;
        for (const e of ap.events.splice(0)) {
          seen.push(e.type === 'stop' ? `stop${e.index}` : e.type);
          if (e.type === 'stop') {
            // halted on the stop
            expect(Math.abs(m.pos[0] - stops[e.index])).toBeLessThan(0.6 * m.scale);
          }
        }
      }
    };
    step(2);
    expect(seen).toEqual(['stop0']); // a stop at the start is reached immediately
    step(120);
    expect(m.pos[0]).toBeLessThan(0.001); // holding
    ap.go();
    step(600);
    expect(seen).toEqual(['stop0', 'stop1']);
    expect(m.relSpeed).toBeLessThan(0.05);
    // pause in flight: the observer brakes and stays
    ap.go();
    step(30);
    ap.paused = true;
    step(30);
    const x = m.pos[0];
    step(120);
    expect(Math.abs(m.pos[0] - x)).toBeLessThan(1e-4);
    ap.paused = false;
    step(900);
    expect(seen).toEqual(['stop0', 'stop1', 'stop2']);
    ap.go();
    step(900);
    expect(seen.at(-1)).toBe('end');
    expect(ap.phase).toBe('done');
  });

  it('resetAt() skips the stops behind the new position', () => {
    const sp = new PathSpline([[0, 0, 0], [0.2, 0, 0]]);
    const ap = new Autopilot({ spline: sp, s0: 0, s1: 0.2, stops: [0.02, 0.05, 0.1] }, () => 0.01);
    ap.resetAt(0.07);
    expect(ap.next).toBe(2);
    expect(ap.goal).toBeCloseTo(0.1, 9);
    ap.resetAt(0.1);
    expect(ap.next).toBe(2); // a stop exactly here is still due (arrival right away)
  });

  it('a blocked path ends in a rescue event instead of a stuck observer', () => {
    const straight: V3[] = [[0, 0, 0], [0.2, 0, 0]];
    const tube = tubeField(straight, () => 0.005);
    // a solid plug across the tube at x ∈ [0.05, 0.06]
    const field = { free: (x: number, y: number, z: number) => Math.min(tube.free(x, y, z), Math.max(0.05 - x, x - 0.06)) };
    const sp = new PathSpline(straight);
    const ap = new Autopilot({ spline: sp, s0: 0, s1: sp.length, stops: [] }, field.free);
    const m = start(field, sp);
    let rescue: V3 | null = null;
    fly(m, ap, 40, () => {
      for (const e of ap.events.splice(0)) if (e.type === 'rescue' && !rescue) { rescue = e.pos; m.place(e.pos, e.look, m.scale, { collision: true, autoScale: true, userScale: m.scale }); }
      expect(field.free(...m.pos)).toBeGreaterThan(0); // never inside the plug
    });
    expect(rescue).not.toBeNull();
    expect(ap.rescues).toBeGreaterThan(0);
  });
});

// ───────────── real anatomy ─────────────

let A: Anatomy;
let ctx: RouteContext;
let free: (x: number, y: number, z: number) => number;

beforeAll(() => {
  A = buildAnatomy(MODULES);
  const solid = LAYERS.filter((l) => A.layers[l].solid && A.layers[l].root).map((l) => (A.layers[l].geo ?? A.layers[l].root)!);
  free = (x, y, z) => { let b = Infinity; for (const g of solid) b = Math.min(b, evalD(g, x, y, z)); return b; };
  const info = { d: 0, tid: 0, lid: 0 };
  ctx = {
    paths: A.paths, pois: assignHotkeys([...BUILTIN_POIS, ...A.pois]), labels: A.labels, free,
    lumenLabel: (p) => { evalInfo(A.lumens!, p[0], p[1], p[2], info, true); return info.d < 0 ? A.labels[info.lid]?.key ?? null : null; },
  };
}, 120_000);

describe('tours: definitions resolved against the anatomy', () => {
  it('every tour resolves: anchors found, stops in order, cards exist, ≥ 7 tours', () => {
    const R = new RouteResolver(ctx);
    expect(TOURS.length).toBeGreaterThanOrEqual(7);
    expect(new Set(TOURS.map((t) => t.id)).size).toBe(TOURS.length);
    for (const def of TOURS) {
      const r = R.resolve(def);
      expect(r.stops.length, def.id).toBeGreaterThanOrEqual(4);
      let n = 0;
      for (const leg of r.legs) {
        for (const st of leg.stops) {
          expect(st.n).toBe(n++);
          expect(st.label?.key, `${def.id}: ${st.key}`).toBe(st.key);
          expect(st.text.length).toBeGreaterThan(40);
          expect(st.text.length).toBeLessThan(400);
        }
        if (leg.kind === 'path') {
          expect(leg.s1).toBeGreaterThan(leg.s0);
          for (let i = 1; i < leg.stops.length; i++) expect(leg.stops[i].s).toBeGreaterThanOrEqual(leg.stops[i - 1].s);
          for (const st of leg.stops) { expect(st.s).toBeGreaterThanOrEqual(leg.s0); expect(st.s).toBeLessThanOrEqual(leg.s1); }
        }
      }
      const est = R.estimate(r);
      expect(est, def.id).toBeGreaterThan(30);
      expect(est, def.id).toBeLessThan(600);
    }
  }, 120_000);

  it('label-anchored stops sit inside their cavity (positive offsets) and joins are continuous', () => {
    const R = new RouteResolver(ctx);
    for (const def of TOURS) {
      const r = R.resolve(def);
      let prevEnd: V3 | null = null;
      for (let li = 0; li < r.legs.length; li++) {
        const leg = r.legs[li];
        const seg = def.segments[li];
        if (leg.kind !== 'path' || seg.kind !== 'path') { prevEnd = leg.kind === 'view' ? leg.poi.pos : prevEnd; continue; }
        seg.stops.forEach((st, i) => {
          const at = st.at;
          if (at && typeof at === 'object' && 'label' in at && (at.offset ?? 0) >= 0) {
            const p = leg.spline.pointAt(leg.stops[i].s);
            expect(ctx.lumenLabel(p), `${def.id}: ${st.label}`).toBe(at.label);
          }
        });
        if (leg.continuous) expect(dist(leg.spline.pointAt(leg.s0), prevEnd!)).toBeLessThanOrEqual(JOIN_DISTANCE);
        prevEnd = leg.spline.pointAt(leg.s1);
      }
    }
  }, 120_000);

  it('the flown curves stay in free space (validated paths, smoothed)', () => {
    const R = new RouteResolver(ctx);
    const seen = new Set<string>();
    for (const def of TOURS) {
      for (const leg of R.resolve(def).legs) {
        if (leg.kind !== 'path' || seen.has(`${leg.pathId}|${leg.s0}|${leg.s1}`)) continue;
        seen.add(`${leg.pathId}|${leg.s0}|${leg.s1}`);
        let worst = Infinity;
        for (let s = leg.s0; s <= leg.s1; s += 0.002) worst = Math.min(worst, free(...leg.spline.pointAt(s)));
        expect(worst, leg.pathId).toBeGreaterThan(0.0004);
      }
    }
  }, 120_000);

  it('a missing path / label / point is reported, not thrown at flight time', () => {
    const R = new RouteResolver(ctx);
    const bad = (segments: TourDef['segments']): TourDef => ({ id: 'x', title: 'x', short: '', intro: '', system: 'general', segments });
    expect(() => R.resolve(bad([{ kind: 'path', path: 'nope', stops: [{ label: 'resp_trachea', text: 't' }] }]))).toThrow(/нет маршрута/);
    expect(() => R.resolve(bad([{ kind: 'path', path: 'eye_cornea_to_retina', stops: [{ at: { label: 'resp_trachea' }, label: 'resp_trachea', text: 't' }] }]))).toThrow(/не проходит/);
    expect(() => R.resolve(bad([{ kind: 'view', poi: 'nope' }]))).toThrow(/нет точки/);
    expect(() => R.resolve(bad([{ kind: 'path', path: 'eye_cornea_to_retina', stops: [{ label: 'no_such_label', text: 't' }] }]))).toThrow(/нет описания/);
  }, 120_000);
});

// ───────────── the player with a minimal host ─────────────

interface FakeControls {
  pilot: { drive(dt: number, m: FlightModel, i: MoveInput): number } | null;
  model: FlightModel;
  teleporter: { busy: boolean };
  nudge(pos: V3, look: V3): void;
}

function makeHost(field: { free(x: number, y: number, z: number): number }, paths: PathDef[], pois: Poi[], labels: LabelDef[], lumen: (p: V3) => string | null) {
  const state = new AppState();
  const model = new FlightModel(field);
  let busyFrames = 0;
  const controls: FakeControls = {
    pilot: null, model, teleporter: { get busy() { return busyFrames > 0; } } as { busy: boolean },
    nudge: (pos, look) => model.place(pos, look, state.userScale, { collision: true, autoScale: true, userScale: state.userScale }),
  };
  const views: (TourView | null)[] = [];
  const toasts: string[] = [];
  const teleports: V3[] = [];
  const host: TourHost = {
    controls: controls as unknown as FlyControls,
    state,
    resolver: new RouteResolver({ paths, pois, labels: [null as unknown as LabelDef, ...labels], lumenLabel: lumen, free: field.free }),
    free: field.free,
    teleport: (t) => {
      teleports.push(t.pos);
      busyFrames = 12;
      model.place(t.pos, t.look, t.scale, { collision: state.collision, autoScale: true, userScale: t.scale });
      state.userScale = t.scale;
    },
    modalOpen: () => false,
    toast: (m) => toasts.push(m),
    onChange: (v) => views.push(v),
  };
  const narrator = { available: false, hasRussianVoice: false, speaking: false, speak: (_t: string, end?: () => void) => end?.(), cancel: () => {} } as unknown as Narrator;
  const player = new TourPlayer(host, narrator);
  const world: V3 = [0, 0, 0];
  const inp: MoveInput = { forward: 0, right: 0, up: 0, sprint: false, world };
  const frame = (n = 1) => {
    for (let i = 0; i < n; i++) {
      const dt = 1 / 60;
      if (busyFrames > 0) busyFrames--;
      const s: FlightSettings = { collision: state.collision, autoScale: true, userScale: state.userScale };
      if (controls.pilot) s.userScale = controls.pilot.drive(dt, model, inp);
      model.update(dt, controls.pilot ? inp : { forward: 0, right: 0, up: 0, sprint: false }, s);
      player.update(dt);
    }
  };
  return { player, controls, model, state, views, toasts, teleports, frame };
}

describe('tours: player', () => {
  const path: V3[] = [[0, 0, 0], [0.06, 0, 0], [0.12, 0, 0]];
  const field = tubeField(path, () => 0.005);
  const paths: PathDef[] = [{ id: 'p', name: 'Труба', points: path }];
  const pois: Poi[] = [{ id: 'v', name: 'Вид', group: 'outside', pos: [0.03, 0, 0], look: [0.05, 0, 0], scale: 0.002 }];
  const L = (key: string): LabelDef => ({ key, name: key.toUpperCase(), system: 'general', desc: 'd' });
  const labels = [L('a'), L('b'), L('c')];
  const lumen = (p: V3) => (p[0] < 0.07 ? 'a' : 'b');
  const def: TourDef = {
    id: 't', title: 'Тест', short: '', intro: '', system: 'general',
    segments: [
      { kind: 'view', poi: 'v', stop: { label: 'c', text: 'Вид на трубу.' } },
      {
        kind: 'path', path: 'p', stops: [
          { at: { label: 'a', offset: 0.01 }, label: 'a', text: 'Первая остановка.' },
          { at: { label: 'b', offset: 0.005 }, label: 'b', text: 'Вторая остановка.' },
          { at: 'end', label: 'b', text: 'Конец.' },
        ],
      },
    ],
  };

  it('runs a tour: teleports, flies, halts at each stop, auto-continues, finishes', () => {
    const h = makeHost(field, paths, pois, labels, lumen);
    h.state.set('collision', false);
    expect(h.player.start(def)).toBe(true);
    expect(h.state.collision).toBe(true); // forced on for the tour
    expect(h.toasts[0]).toMatch(/столкновения/);
    h.player.dwellScale = 0.05;
    const stops: string[] = [];
    for (let i = 0; i < 60 * 60 && h.player.view()?.phase !== 'done'; i++) {
      h.frame();
      const v = h.player.view();
      if (v?.phase === 'stop' && v.stop && stops.at(-1) !== v.stop.key + v.stop.n) stops.push(v.stop.key + v.stop.n);
    }
    expect(stops).toEqual(['c0', 'a1', 'b2', 'b3']);
    expect(h.player.view()?.phase).toBe('done');
    expect(h.player.view()?.progress).toBe(1);
    expect(h.controls.pilot).toBeNull(); // control is back with the user
    expect(h.player.stats.rescues).toBe(0);
    expect(h.player.stats.contactFrames).toBe(0);
    expect(h.teleports.length).toBe(2); // the view, then the start of the path
    h.player.stopTour();
    expect(h.player.active).toBe(false);
    expect(h.views.at(-1)).toBeNull();
  });

  it('pause holds the dwell and the flight; next() leaves a stop or jumps to the next one', () => {
    const h = makeHost(field, paths, pois, labels, lumen);
    h.player.start(def);
    h.frame(30);
    expect(h.player.view()?.phase).toBe('stop'); // the view stop
    h.player.togglePause();
    h.frame(60 * 30);
    expect(h.player.view()?.phase).toBe('stop'); // reading time frozen
    expect(h.player.view()?.paused).toBe(true);
    h.player.togglePause();
    h.player.next(); // leave the view stop now
    h.frame(30);
    expect(h.player.view()?.phase).not.toBe('stop');
    for (let i = 0; i < 600 && h.player.view()?.stop?.key !== 'a'; i++) h.frame();
    expect(h.player.view()?.stop?.key).toBe('a');
    h.player.next(); // fly on
    h.frame(10);
    expect(h.player.view()?.phase).toBe('fly');
    const x0 = h.model.pos[0];
    h.player.next(); // jump to stop «b»
    h.frame(30);
    const v = h.player.view();
    expect(v?.phase).toBe('stop');
    expect(v?.stop?.key).toBe('b');
    expect(h.model.pos[0]).toBeGreaterThan(x0 + 0.01);
    // pause in flight
    h.player.next();
    h.frame(5);
    h.player.togglePause();
    h.frame(40);
    const x1 = h.model.pos[0];
    h.frame(120);
    expect(Math.abs(h.model.pos[0] - x1)).toBeLessThan(1e-4);
  });

  it('speed factor and voice preference; stopTour gives control back', () => {
    const h = makeHost(field, paths, pois, labels, lumen);
    h.player.start(def);
    h.player.setSpeed(2);
    expect(h.player.view()?.speed).toBe(2);
    h.player.stepSpeed(1);
    expect(h.player.speed).toBe(4);
    h.player.stepSpeed(1);
    expect(h.player.speed).toBe(4);
    h.player.stepSpeed(-1);
    expect(h.player.speed).toBe(2);
    h.player.setSpeed(Number.NaN);
    expect(h.player.speed).toBe(2);
    h.player.setVoice(true);
    expect(h.player.voice).toBe(false); // no speech synthesis here
    h.frame(60 * 4);
    h.player.stopTour('stop');
    expect(h.controls.pilot).toBeNull();
    expect(h.toasts.at(-1)).toBe('stop');
  });

  it('dwell time grows with the text and is bounded', () => {
    expect(dwellTime('коротко')).toBe(6);
    expect(dwellTime('x'.repeat(2000))).toBe(18);
    expect(dwellTime('x'.repeat(150))).toBeGreaterThan(9);
  });
});
