/**
 * The video camera (src/tours/cinema.ts): one continuous move over a whole tour, planned against the real
 * anatomy — every link in free space, no jumps of position, speed or view, the stops reached in order.
 */
import { describe, it, expect, beforeAll } from 'vitest';
import type { V3 } from '../src/sdf/types';
import { CinemaPilot, DEFAULT_CINEMA, planCinema, slerp, type CinemaPose } from '../src/tours/cinema';
import { RouteResolver, type RouteContext } from '../src/tours/route';
import { TOURS } from '../src/data/tours';
import { MODULES } from '../src/anatomy/modules';
import { buildAnatomy, type Anatomy } from '../src/anatomy/registry';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import { LAYERS } from '../src/anatomy/types';
import { assignHotkeys, BUILTIN_POIS } from '../src/data/pois';
import RECORDED from '../tools/video/tours.json';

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

const dir = (p: CinemaPose): V3 => { const c = Math.cos(p.pitch); return [-Math.sin(p.yaw) * c, Math.sin(p.pitch), -Math.cos(p.yaw) * c]; };
/** Camera right vector of a pose (three.js 'YXZ': yaw, pitch, then roll about the view). */
const right = (p: CinemaPose): V3 => {
  const sy = Math.sin(p.yaw), cy = Math.cos(p.yaw), sp = Math.sin(p.pitch), cp = Math.cos(p.pitch), sr = Math.sin(p.roll), cr = Math.cos(p.roll);
  const r0: V3 = [cy, 0, -sy], u0: V3 = [sp * sy, cp, sp * cy];
  return [r0[0] * cr + u0[0] * sr, r0[1] * cr + u0[1] * sr, r0[2] * cr + u0[2] * sr];
};
/** Twist of the picture about the view between two poses (rad): the right vector against its parallel transport. */
const twist = (a: CinemaPose, b: CinemaPose): number => {
  const da = dir(a), db = dir(b), ra = right(a), rb = right(b);
  // rotate ra by the minimal rotation da → db (Rodrigues)
  const ax: V3 = [da[1] * db[2] - da[2] * db[1], da[2] * db[0] - da[0] * db[2], da[0] * db[1] - da[1] * db[0]];
  const s = Math.hypot(...ax), c = da[0] * db[0] + da[1] * db[1] + da[2] * db[2];
  let t: V3 = ra;
  if (s > 1e-12) {
    const k: V3 = [ax[0] / s, ax[1] / s, ax[2] / s], kr = k[0] * ra[0] + k[1] * ra[1] + k[2] * ra[2];
    const kx: V3 = [k[1] * ra[2] - k[2] * ra[1], k[2] * ra[0] - k[0] * ra[2], k[0] * ra[1] - k[1] * ra[0]];
    t = [ra[0] * c + kx[0] * s + k[0] * kr * (1 - c), ra[1] * c + kx[1] * s + k[1] * kr * (1 - c), ra[2] * c + kx[2] * s + k[2] * kr * (1 - c)];
  }
  return Math.acos(Math.max(-1, Math.min(1, t[0] * rb[0] + t[1] * rb[1] + t[2] * rb[2])));
};

describe('cinema: slerp', () => {
  it('interpolates unit vectors, opposite ones through a perpendicular', () => {
    const v = slerp([1, 0, 0], [0, 1, 0], 0.5);
    expect(v[0]).toBeCloseTo(Math.SQRT1_2, 6); expect(v[1]).toBeCloseTo(Math.SQRT1_2, 6);
    const o = slerp([1, 0, 0], [-1, 0, 0], 0.5);
    expect(Math.hypot(...o)).toBeCloseTo(1, 6); expect(Math.abs(o[0])).toBeLessThan(1e-6);
  });
});

// every tour filmed as one move (tools/video/tours.json), with the speed it is filmed at
const FILMED = (RECORDED as { id: string; rec: { cinema?: boolean; speed?: number } }[]).filter((r) => r.rec.cinema)
  .map((r) => [r.id, TOURS.find((t) => t.id === r.id)!, r.rec.speed ?? 1] as const);

describe.each(FILMED)('cinema: «%s» as one move', (id, def, speed) => {
  it('plans a free track from the opening shot through every stop and flies it without jumps', () => {
    const route = new RouteResolver(ctx).resolve(def);
    const opening = ctx.pois.find((p) => p.id === def.opening) ?? null;
    if (def.opening) expect(opening, 'opening point').not.toBeNull();
    const track = planCinema(route, free, opening);
    // the collision sphere fits at every sample; the stops are all on the track, in order
    expect(track.minFit).toBeGreaterThan(1);
    const stops = track.marks.filter((m) => m.stop).map((m) => m.stop!.n);
    expect(stops).toEqual(route.stops.map((s) => s.n));
    for (let k = 1; k < track.marks.length; k++) expect(track.marks[k].i).toBeGreaterThanOrEqual(track.marks[k - 1].i);
    // no gap between samples larger than one size
    let gap = 0;
    for (let i = 1; i < track.count; i++) {
      const d = Math.hypot(track.pos[3 * i] - track.pos[3 * i - 3], track.pos[3 * i + 1] - track.pos[3 * i - 2], track.pos[3 * i + 2] - track.pos[3 * i - 1]);
      gap = Math.max(gap, d / Math.min(track.scale[i], track.scale[i - 1]));
    }
    expect(gap).toBeLessThan(1.01);

    // fly it at 60 fps, holding 2 s at every stop
    const ap = new CinemaPilot(track, free);
    const dt = 1 / 60;
    let prev: CinemaPose | null = null, prevV = 0, hold = -1, t = 0, reached: number[] = [], ended = false;
    let maxAcc = 0, maxTurn = 0, maxRollRate = 0, minFree = Infinity, frames = 0, flyT = 0;
    // the picture's rotation during each hold (rad): the camera arrives level and holds still
    let holdTwist = 0, maxHoldTwist = 0;
    ap.go();
    while (!ended && t < 900) {
      const p = ap.update(dt);
      frames++; t += dt;
      for (const e of ap.events.splice(0)) {
        if (e.type === 'stop') { reached.push(e.stop.n); hold = 2; } else ended = true;
      }
      if (hold > 0) { hold -= dt; if (hold <= 0) ap.go(); } else flyT += dt;
      expect(Number.isFinite(p.pos[0] + p.pos[1] + p.pos[2] + p.yaw + p.pitch + p.roll + p.scale)).toBe(true);
      minFree = Math.min(minFree, free(...p.pos) / (DEFAULT_CINEMA.radius * p.scale));
      if (prev) {
        const v = Math.hypot(p.pos[0] - prev.pos[0], p.pos[1] - prev.pos[1], p.pos[2] - prev.pos[2]) / Math.sqrt(p.scale * prev.scale) / dt;
        if (frames > 2) maxAcc = Math.max(maxAcc, Math.abs(v - prevV) / dt);
        prevV = v;
        const a = dir(prev), b = dir(p);
        maxTurn = Math.max(maxTurn, Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))) / dt);
        maxRollRate = Math.max(maxRollRate, twist(prev, p) / dt);
        if (hold > 0) { holdTwist += twist(prev, p); maxHoldTwist = Math.max(maxHoldTwist, holdTwist); } else holdTwist = 0;
      }
      prev = p;
    }
    console.log(`cinema ${id}: ${track.count} samples, ${route.stops.length} stops, flight ${flyT.toFixed(1)} s, `
      + `max accel ${maxAcc.toFixed(2)} sizes/s², max turn ${maxTurn.toFixed(2)} rad/s, max twist ${maxRollRate.toFixed(2)} rad/s, `
      + `min free ${minFree.toFixed(2)} × radius·size, min fit ${track.minFit.toFixed(2)}, hold twist ${maxHoldTwist.toFixed(3)} rad`);
    expect(ended).toBe(true);
    expect(reached).toEqual(route.stops.map((s) => s.n));
    expect(minFree).toBeGreaterThan(1);
    // cinema-calm: speed changes, pans and the levelling of the horizon all gentle
    expect(maxAcc).toBeLessThan(5);
    expect(maxTurn).toBeLessThan(0.9);
    expect(maxRollRate).toBeLessThan(0.6);
    expect(maxHoldTwist).toBeLessThan(0.05);
  }, 300_000);

  it('the picture has stopped turning about the view when the camera arrives at a stop', () => {
    const route = new RouteResolver(ctx).resolve(def);
    const track = planCinema(route, free, ctx.pois.find((p) => p.id === def.opening) ?? null);
    const ap = new CinemaPilot(track, free), dt = 1 / 60;
    ap.speedFactor = speed;
    // the rate (rad/s) of the last two frames of the flight, of the first of the hold, and the largest change of it
    // from one frame to the next anywhere (a turn cut off or started within a frame shows as a jerk)
    const arrive: number[] = [];
    let prev: CinemaPose | null = null, r1 = 0, r2 = 0, hold = 0, ended = false, maxStep = 0, at = 0;
    ap.go();
    for (let i = 0; i < 60 * 600 && !ended; i++) {
      const p = ap.update(dt), r = prev ? twist(prev, p) / dt : 0;
      for (const e of ap.events.splice(0)) {
        if (e.type === 'stop') { arrive.push(Math.max(r1, r2, r)); hold = 1.5; } else ended = true;
      }
      if (i > 2 && Math.abs(r - r1) > maxStep) { maxStep = Math.abs(r - r1); at = arrive.length; }
      if (hold > 0 && (hold -= dt) <= 0) ap.go();
      r2 = r1; r1 = r; prev = p;
    }
    console.log(`cinema ${id} ×${speed}: twist on arrival ${arrive.map((x) => x.toFixed(3)).join(' ')} rad/s, largest step ${maxStep.toFixed(3)} rad/s (after stop ${at})`);
    expect(arrive.length).toBe(route.stops.length);
    expect(Math.max(...arrive)).toBeLessThan(0.03);
    expect(maxStep).toBeLessThan(0.05);
  }, 300_000);
});

describe('cinema: smoothSizes (scan mode)', () => {
  /** Largest change of the zoom rate d(log size)/dt between frames (1/s²) over the first move, and the move's frames. */
  const zoomJerk = (track: ReturnType<typeof planCinema>) => {
    const ap = new CinemaPilot(track, free), dt = 1 / 60;
    ap.go();
    let prev = 0, rate = NaN, jerk = 0;
    for (let i = 0; i < 60 * 120 && ap.moving; i++) {
      const s = ap.update(dt).scale;
      if (prev > 0) {
        const r = Math.log(s / prev) / dt;
        if (Number.isFinite(rate)) jerk = Math.max(jerk, Math.abs(r - rate) / dt);
        rate = r;
      }
      prev = s;
    }
    return jerk;
  };

  it('keeps the fit and the stops\' sizes, and the zoom of the opening dive no rougher', () => {
    const def = TOURS.find((t) => t.id === 'breath')!;
    const route = new RouteResolver(ctx).resolve(def);
    const opening = ctx.pois.find((p) => p.id === def.opening) ?? null;
    const raw = planCinema(route, free, opening, { smoothSizes: 0 });
    const smooth = planCinema(route, free, opening, { smoothSizes: 3 });
    expect(smooth.minFit).toBeGreaterThan(1);
    const stopSizes = (t: typeof raw) => t.marks.filter((m) => m.stop).map((m) => t.scale[m.i]);
    const a = stopSizes(raw), b = stopSizes(smooth);
    expect(b.length).toBe(a.length);
    b.forEach((s, k) => expect(s / a[k]).toBeCloseTo(1, 9));
    const jr = zoomJerk(raw), js = zoomJerk(smooth);
    console.log(`cinema smoothSizes: zoom jerk of the opening dive ${jr.toFixed(2)} → ${js.toFixed(2)} 1/s²`);
    expect(js).toBeLessThanOrEqual(jr + 1e-6);
  }, 300_000);
});
