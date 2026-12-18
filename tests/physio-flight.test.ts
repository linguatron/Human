/**
 * Physiology animation against the real anatomy: collision in a beating left ventricle and a
 * breathing trachea (FlightModel through AnatomyRuntime.free() with the deformation), and the
 * validator's flight paths through the heart, the airway and the oesophagus at peak deformation.
 */
import { beforeAll, describe, expect, it } from 'vitest';
import { MODULES } from '../src/anatomy/modules';
import { buildAnatomy, type Anatomy } from '../src/anatomy/registry';
import { AnatomyRuntime } from '../src/anatomy/runtime';
import { AppState } from '../src/app/state';
import { FlightModel, type FlightSettings, type MoveInput } from '../src/controls/FlightModel';
import { Physio } from '../src/physio';
import { ESO_AMP, ZERO_DRIVE, type Drive } from '../src/physio/cycle';
import { displace, ESO_LEN, STO_LEN } from '../src/physio/field';
import type { V3 } from '../src/sdf/types';
import { Autopilot } from '../src/tours/autopilot';
import { PathSpline } from '../src/tours/spline';
import { SCAN_LB } from './lib/scan';

let A: Anatomy;
let rt: AnatomyRuntime;
let P: Physio;

beforeAll(() => {
  A = buildAnatomy(MODULES);
  const state = new AppState();
  rt = new AnatomyRuntime(A, state);
  P = new Physio();
  rt.deform = P;
}, 180_000);

const SET: FlightSettings = { collision: true, autoScale: true, userScale: 0.01 };

interface FlightLog { swallowed: number; minRestFree: number; travelled: number; contacts: number; minScale: number; maxScale: number; frames: number }

/**
 * Fly for `seconds` at 60 fps with the animation running (speed ×1); `input(t, model)` gives the
 * intent. Every frame: the observer's rest point must lie in free rest space (the drawn deformation
 * is a bijection: then the drawn observer is not inside a drawn wall).
 */
function fly(poiId: string, seconds: number, input: (t: number, m: FlightModel) => MoveInput, settings = SET): FlightLog {
  const poi = A.pois.find((p) => p.id === poiId)!;
  expect(poi, poiId).toBeTruthy();
  P.setEnabled(true);
  P.setSpeed(1);
  P.setPhase(0, 0, 0, 0, 1);
  const m = new FlightModel(rt);
  m.place(poi.pos, poi.look, poi.scale, { ...settings, userScale: poi.scale });
  const dt = 1 / 60, X = new Float64Array(3);
  const log: FlightLog = { swallowed: 0, minRestFree: Infinity, travelled: 0, contacts: 0, minScale: Infinity, maxScale: 0, frames: 0 };
  for (let t = 0; t < seconds; t += dt) {
    P.update(dt);
    const before: V3 = [m.pos[0], m.pos[1], m.pos[2]];
    m.update(dt, input(t, m), { ...settings, userScale: poi.scale });
    log.travelled += Math.hypot(m.pos[0] - before[0], m.pos[1] - before[1], m.pos[2] - before[2]);
    P.rest(m.pos[0], m.pos[1], m.pos[2], X);
    const f = rt.freeRest(X[0], X[1], X[2]);
    log.minRestFree = Math.min(log.minRestFree, f);
    if (f < 0) log.swallowed++;
    if (m.contact) log.contacts++;
    log.minScale = Math.min(log.minScale, m.scale);
    log.maxScale = Math.max(log.maxScale, m.scale);
    log.frames++;
  }
  P.setEnabled(false);
  P.setPhase(0, 0, 0, 0, 0);
  return log;
}

const still: MoveInput = { forward: 0, right: 0, up: 0, sprint: false };

describe('physio: flights through the moving anatomy', () => {
  it('beating left ventricle, 30 s: never swallowed by the walls, never stuck (auto-scale on and off)', () => {
    // hover 6 s, push forward into the wall 6 s, strafe 6 s, back 6 s, up/down 6 s
    const pattern = (t: number): MoveInput => {
      const k = Math.floor(t / 6);
      if (k === 0) return still;
      if (k === 1) return { forward: 1, right: 0, up: 0, sprint: false };
      if (k === 2) return { forward: 0, right: Math.sin(t * 2) > 0 ? 1 : -1, up: 0, sprint: false };
      if (k === 3) return { forward: -1, right: 0, up: 0, sprint: false };
      return { forward: 0, right: 0, up: Math.sin(t * 3) > 0 ? 1 : -1, sprint: false };
    };
    const a = fly('heart_lv', 30, pattern);
    expect(a.frames).toBeGreaterThan(1790);
    expect(a.swallowed).toBe(0);
    expect(a.minRestFree).toBeGreaterThan(0);
    expect(a.travelled).toBeGreaterThan(0.01); // moved ≥ 1 cm in total: not stuck
    const b = fly('heart_lv', 30, pattern, { collision: true, autoScale: false, userScale: 0.0025 });
    expect(b.swallowed).toBe(0);
    expect(b.travelled).toBeGreaterThan(0.01);
    console.info('[physio] LV flight', JSON.stringify({ auto: a, fixed: b }));
  }, 240_000);

  it('breathing trachea, 30 s: down towards the carina and back, never inside the wall', () => {
    const pattern = (t: number, m: FlightModel): MoveInput => {
      // look down the trachea and drift; then hover; then glide sideways into the wall
      if (t < 1) m.setDirection(0, -1, -0.15);
      const k = Math.floor(t / 7.5);
      if (k === 0) return { forward: 0.6, right: 0, up: -0.5, sprint: false };
      if (k === 1) return still;
      if (k === 2) return { forward: 0, right: 1, up: 0, sprint: false };
      return { forward: 0, right: 0, up: 0.6, sprint: false };
    };
    const a = fly('trachea', 30, pattern);
    expect(a.swallowed).toBe(0);
    expect(a.minRestFree).toBeGreaterThan(0);
    expect(a.travelled).toBeGreaterThan(0.01);
    console.info('[physio] trachea flight', JSON.stringify(a));
  }, 240_000);

  it('tour autopilot along the airway path while breathing: steering the rest-space body arrives without rescues', () => {
    // the autopilot follows REST-space paths: it must see the observer's rest point (model.restBody);
    // steering the drawn position towards the rest centreline would push into the breathing walls
    const path = A.paths.find((p) => p.id === 'resp_trachea_to_left_upper')!;
    const sp = new PathSpline(path.points);
    P.setEnabled(true); P.setSpeed(1); P.setPhase(0, 0, 0, 0, 1);
    const m = new FlightModel(rt);
    const p0 = sp.pointAt(0), p1 = sp.pointAt(0.003);
    const set: FlightSettings = { collision: true, autoScale: true, userScale: Math.min(0.03, 0.8 * rt.freeRest(...p0)) };
    m.place(p0, p1, set.userScale, set);
    const ap = new Autopilot({ spline: sp, s0: 0, s1: sp.length, stops: [0.5 * sp.length] }, (x, y, z) => rt.freeRest(x, y, z));
    const world: V3 = [0, 0, 0];
    const inp = { forward: 0, right: 0, up: 0, sprint: false, world };
    const dt = 1 / 60, X = new Float64Array(3);
    let t = 0, ended = false, swallowed = 0, contacts = 0;
    while (t < 180 && !ended) {
      P.update(dt);
      set.userScale = ap.drive(dt, m.restBody, world);
      m.update(dt, inp, set);
      t += dt;
      P.rest(m.pos[0], m.pos[1], m.pos[2], X);
      if (rt.freeRest(X[0], X[1], X[2]) < 0) swallowed++;
      if (m.contact) contacts++;
      for (const e of ap.events.splice(0)) {
        if (e.type === 'stop') ap.go();
        if (e.type === 'end') ended = true;
        if (e.type === 'rescue') m.place(e.pos, e.look, set.userScale, set);
      }
    }
    const end = sp.pointAt(sp.length), r = m.restPos();
    P.setEnabled(false); P.setPhase(0, 0, 0, 0, 0);
    console.info('[physio] autopilot (rest body)', JSON.stringify({ t: +t.toFixed(1), rescues: ap.rescues, contacts, swallowed }));
    expect(ended).toBe(true);
    expect(ap.rescues).toBe(0);
    expect(swallowed).toBe(0);
    expect(Math.hypot(r[0] - end[0], r[1] - end[1], r[2] - end[2])).toBeLessThan(0.002);
  }, 300_000);
});

describe('physio: validator paths at peak deformation', () => {
  /** Peak instants: ventricular systole + full inspiration (+ valves), atrial systole + inspiration. */
  const PEAKS: Drive[] = [
    { ...ZERO_DRIVE, cv: 1, bd: 1, avc: 1, ao: 1, br: 1, m: 1 },
    { ...ZERO_DRIVE, ca: 1, bd: -0.12, avc: 0.35, br: 1, m: 1 },
  ];
  const sample = (pts: V3[], step: number): V3[] => {
    const out: V3[] = [];
    for (let i = 0; i + 1 < pts.length; i++) {
      const a = pts[i], b = pts[i + 1], n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / step));
      for (let k = 0; k < n; k++) out.push([a[0] + (b[0] - a[0]) * (k / n), a[1] + (b[1] - a[1]) * (k / n), a[2] + (b[2] - a[2]) * (k / n)]);
    }
    out.push(pts[pts.length - 1]);
    return out;
  };
  /**
   * The path moves with the tissue (rest sample X is drawn at X + d(X)); its drawn clearance is at
   * least the rest clearance × the distortion factor the queries use there.
   */
  function drawnClearance(D: Drive, X: V3): number {
    const d = displace(D, X[0], X[1], X[2], new Float64Array(3));
    P.setPhase(0, 0, 0, 0, 1);
    Object.assign(P.drive, D);
    P.epoch++;
    const k = P.toRest(X[0] + d[0], X[1] + d[1], X[2] + d[2], new Float64Array(3));
    return rt.freeRest(X[0], X[1], X[2]) * k;
  }

  it('heart, airway and oesophagus paths keep their clearance at the peaks', () => {
    const ids = ['cardio_right_heart', 'cardio_pulmonary_left', 'cardio_pulmonary_veins', 'cardio_coronary', 'resp_trachea_to_left_upper', 'resp_nose_to_alveoli'];
    const report: Record<string, { min: number; rest: number; need: number; samples: number }> = {};
    const restMin = (pts: V3[]) => pts.reduce((m, X) => Math.min(m, rt.freeRest(X[0], X[1], X[2])), Infinity);
    for (const id of ids) {
      const path = A.paths.find((p) => p.id === id)!;
      expect(path, id).toBeTruthy();
      const need = path.clearance ?? 0.0008;
      const pts = sample(path.points, 0.001);
      let min = Infinity;
      for (const D of PEAKS) for (const X of pts) min = Math.min(min, drawnClearance(D, X));
      report[id] = { min, rest: restMin(pts), need, samples: pts.length };
    }
    // the systemic route through the left heart and the oesophagus with peristaltic waves swept along it
    const sys = A.paths.find((p) => p.id === 'cardio_systemic')!;
    const sysPts = sample(sys.points, 0.001).filter((p) => p[1] > 1.18); // heart and arch
    let smin = Infinity;
    for (const D of PEAKS) for (const X of sysPts) smin = Math.min(smin, drawnClearance(D, X));
    report.cardio_systemic = { min: smin, rest: restMin(sysPts), need: sys.clearance ?? 0.0008, samples: sysPts.length };
    const eso = A.paths.find((p) => p.id === 'dig_esophagus_stomach')!;
    const esoPts = sample(eso.points, 0.002);
    let emin = Infinity;
    for (let w = 0; w <= 8; w++) {
      const D: Drive = { ...ZERO_DRIVE, br: 1, ew: (w / 8) * ESO_LEN, ea: ESO_AMP, sw: (w / 8) * STO_LEN, sa: 0.5, m: 1 };
      for (const X of esoPts) emin = Math.min(emin, drawnClearance(D, X));
    }
    report.dig_esophagus_stomach = { min: emin, rest: restMin(esoPts), need: eso.clearance ?? 0.0008, samples: esoPts.length };
    console.info('[physio] path clearance at peak deformation (mm)', JSON.stringify(Object.fromEntries(
      Object.entries(report).map(([k, v]) => [k, { peak: +(v.min * 1000).toFixed(2), rest: +(v.rest * 1000).toFixed(2), need: v.need * 1000, n: v.samples }]))));
    // flyable: at the peaks every path keeps ≥ 90 % of its required clearance (and of its rest clearance)
    // (scan mode: the required clearance is an atlas distance, read through the field's lower bound: SCAN_LB)
    for (const [id, r] of Object.entries(report)) expect(r.min, id).toBeGreaterThanOrEqual(0.9 * Math.min(r.need * SCAN_LB, r.rest));
  }, 300_000);
});
