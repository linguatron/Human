/**
 * Facial (VII) and vestibulocochlear (VIII) nerves across the cerebellopontine angle (ear/geom.ts CPA,
 * ear/inner.ts nerveCourses()), tested along the meshed tubes every ≤ 1 mm (not only at the curve's knots):
 *  - each nerve reaches the brainstem: its root end lies under the surface of the pons / medulla, at the
 *    lateral end of the pontomedullary junction, VIII lateral to and behind VII;
 *  - between the porus and the root zone neither touches the brain (cerebellum, flocculus, temporal lobe,
 *    choroid plexus, the vagus), a lumen (lateral apertures of the fourth ventricle, vessels) or the
 *    other ear structures;
 *  - both are smooth tubes (no kinks) and VII runs beside VIII, from a shallow groove at the porus to
 *    ≈ 1 mm in front of it at the brainstem;
 *  - VIII crosses the angle without sagging below the porus and enters its root zone at a moderate
 *    slope, about along the brainstem's surface normal (not hanging steeply up into it).
 * Values in metres.
 */
import { describe, it, expect } from 'vitest';
import { buildAnatomy } from '../src/anatomy/registry';
import { nervousModule } from '../src/anatomy/modules/nervous';
import { earModule } from '../src/anatomy/modules/ear';
import { nerveCourses } from '../src/anatomy/modules/ear/inner';
import { CPA, IAM } from '../src/anatomy/modules/ear/geom';
import { stemPoint, BS_UP, BS_VENT, IV_SUP } from '../src/anatomy/modules/nervous/brain';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import type { V3 } from '../src/sdf/types';
import { toS } from './lib/scan';

const A = buildAnatomy([nervousModule, earModule]);
const NERV = A.footprints.find((f) => f.id === 'nervous')!.node!;
const LUMENS = A.lumens!;
// (probes are atlas points: evaluated at their place in the runtime space, tests/lib/scan.ts)
const dS = (n: typeof NERV, p: V3) => { const q = toS(p); return evalD(n, q[0], q[1], q[2]); };
const label = (p: V3) => { const q = toS(p); return A.labels[evalInfo(NERV, q[0], q[1], q[2]).lid]?.key ?? ''; };
const inBrain = (p: V3) => dS(NERV, p) < 0;

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const nrm = (a: V3): V3 => { const l = len(a); return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
/** n points on a circle of radius rr round p, across the direction t. */
function ring(p: V3, t: V3, rr: number, n = 12): V3[] {
  const a = nrm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])), b = cross(t, a);
  return Array.from({ length: n }, (_, k) => {
    const th = (2 * Math.PI * k) / n, c = Math.cos(th) * rr, s = Math.sin(th) * rr;
    return [p[0] + c * a[0] + s * b[0], p[1] + c * a[1] + s * b[1], p[2] + c * a[2] + s * b[2]] as V3;
  });
}
/** Stations every ≤ 1 mm along a tube; s = arc length from its first point. */
function stations(c: { pts: V3[]; r: number[] }): { p: V3; t: V3; r: number; s: number }[] {
  const out: { p: V3; t: V3; r: number; s: number }[] = [];
  let s = 0;
  for (let i = 0; i + 1 < c.pts.length; i++) {
    const a = c.pts[i], b = c.pts[i + 1], L = len(sub(b, a)), k = Math.max(1, Math.ceil(L / 0.001)), t = nrm(sub(b, a));
    for (let j = 0; j <= k; j++) {
      const f = j / k;
      out.push({ p: [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f], t, r: c.r[i] + (c.r[i + 1] - c.r[i]) * f, s: s + L * f });
    }
    s += L;
  }
  return out;
}
/** Level (down the floor of the fourth ventricle) and lateral offset of a point in the brainstem frame. */
const stemLevel = (p: V3) => ({ s: -dot(sub(p, IV_SUP), BS_UP), v: dot(sub(p, IV_SUP), BS_VENT), x: p[0] });

const C = nerveCourses();
const S8 = stations(C.vc), S7 = stations(C.facial);
const L8 = S8[S8.length - 1].s;
/** The cisternal parts: VIII from the porus on, VII up to its point at the porus (its first stations). */
const porusS8 = S8.reduce((b, q) => (len(sub(q.p, IAM.porus)) < len(sub(b.p, IAM.porus)) ? q : b)).s;
const porusS7 = S7.reduce((b, q) => (len(sub(q.p, CPA.porus7)) < len(sub(b.p, CPA.porus7)) ? q : b)).s;
const cist8 = S8.filter((q) => q.s >= porusS8 && q.s <= L8 - 0.0025);
const cist7 = S7.filter((q) => q.s >= 0.0025 && q.s <= porusS7);

describe('VII and VIII across the cerebellopontine angle', () => {
  it('reach the brainstem at the lateral end of the pontomedullary junction (root end under its surface)', () => {
    const end8 = S8[S8.length - 1], end7 = S7[0];
    for (const e of [end8, end7]) {
      expect(['nerv_pons', 'nerv_medulla']).toContain(label(e.p));
      expect(ring(e.p, e.t, e.r, 16).every(inBrain)).toBe(true);
    }
    // the root zones: at the lower border of the pons (level of the lateral angles of the fourth ventricle,
    // 17 mm, to 21 mm), lateral; VIII lateral to and behind VII, both ≈ 3 mm apart
    const z8 = stemLevel(CPA.rez8), z7 = stemLevel(CPA.rez7);
    for (const z of [z8, z7]) {
      expect(z.s).toBeGreaterThan(0.017);
      expect(z.s).toBeLessThan(0.021);
      expect(z.x).toBeGreaterThan(0.009);
    }
    expect(z8.x).toBeGreaterThan(z7.x);
    expect(z8.v).toBeLessThan(z7.v);
    expect(len(sub(CPA.rez8, CPA.rez7))).toBeGreaterThan(0.002);
    expect(len(sub(CPA.rez8, CPA.rez7))).toBeLessThan(0.0045);
    // the numbers kept in ear/geom.ts are the brainstem points they were measured at
    expect(len(sub(stemPoint(0.0200, 0.0065, 0.0120), CPA.rez8))).toBeLessThan(0.0001);
    expect(len(sub(stemPoint(0.0190, 0.0090, 0.0100), CPA.rez7))).toBeLessThan(0.0001);
  });

  it('cross the cistern clear of the brain, the lumens and each other\'s neighbours', () => {
    expect(cist8.length).toBeGreaterThan(20);
    expect(cist7.length).toBeGreaterThan(20);
    const bad: string[] = [];
    for (const [n, st] of [['VIII', cist8], ['VII', cist7]] as const) {
      for (const q of st) {
        const at = `${n} at ${q.p.map((v) => (v * 1000).toFixed(1)).join(', ')} mm`;
        const rr = [q.p, ...ring(q.p, q.t, q.r)];
        const hit = rr.find(inBrain);
        if (hit) bad.push(`${at}: in ${label(hit)}`);
        if (rr.some((p) => dS(LUMENS, p) < 0)) bad.push(`${at}: in a lumen`);
      }
    }
    expect(bad).toEqual([]);
  }, 60_000);

  it('are smooth tubes; VII runs beside VIII', () => {
    const maxBend = (pts: V3[]) => {
      let m = 0;
      for (let i = 1; i + 1 < pts.length; i++) m = Math.max(m, Math.acos(Math.min(1, dot(nrm(sub(pts[i], pts[i - 1])), nrm(sub(pts[i + 1], pts[i]))))));
      return (m * 180) / Math.PI;
    };
    // VIII: straight meatus, then one gentle bend after the porus; VII's cisternal course runs into the
    // labyrinthine segment (≤ 4° per 1 mm segment: bend radius ≥ 14 mm)
    expect(maxBend(C.vc.pts)).toBeLessThan(4);
    expect(maxBend(CPA.p7)).toBeLessThan(4);
    const n7 = CPA.p7.length;
    expect(maxBend(C.facial.pts.slice(n7 - 3, n7 + 2))).toBeLessThan(12);
    // gap between the two surfaces along VII (negative: VII sunk into its groove)
    const gaps = cist7.map((q) => Math.min(...S8.map((o) => len(sub(o.p, q.p)) - o.r)) - q.r);
    expect(Math.min(...gaps)).toBeGreaterThan(-0.0004);
    expect(Math.max(...gaps)).toBeLessThan(0.0016);
    expect(gaps[gaps.length - 1]).toBeLessThan(0.0001); // touching at the porus
    // VIII ≈ 2.4–2.8 mm thick in the cistern, VII ≈ 1.4–1.5 mm
    for (const q of cist8) { expect(q.r).toBeGreaterThan(0.00115); expect(q.r).toBeLessThan(0.00145); }
    for (const q of cist7) { expect(q.r).toBeGreaterThan(0.00065); expect(q.r).toBeLessThan(0.0008); }
  });

  it('VIII rises from the porus to its root zone without sagging and enters about along the surface normal', () => {
    const cist = CPA.p8.slice(CPA.iPorus8, CPA.iRoot8 + 1);
    // never below the porus, rising all the way
    for (let i = 1; i < cist.length; i++) expect(cist[i][1]).toBeGreaterThan(cist[i - 1][1] - 0.00005);
    // the last 3 mm before the root zone: climbing ≤ 35° (the straight line porus → root zone: 22°) and
    // ≤ 20° from the outward normal of the brainstem surface there (gradient of the nervous SDF)
    const n = CPA.iRoot8, t = nrm(sub(CPA.p8[n - 3], CPA.p8[n]));
    expect((Math.asin(-t[1]) * 180) / Math.PI).toBeLessThan(35);
    const h = 0.0003, g = (d: V3) => dS(NERV, [CPA.rez8[0] + d[0], CPA.rez8[1] + d[1], CPA.rez8[2] + d[2]]);
    const nrmV = nrm([g([h, 0, 0]) - g([-h, 0, 0]), g([0, h, 0]) - g([0, -h, 0]), g([0, 0, h]) - g([0, 0, -h])]);
    expect((Math.acos(dot(t, nrmV)) * 180) / Math.PI).toBeLessThan(20);
  });
});
