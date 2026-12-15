/**
 * Valves and nearby details of the heart (cardio/heart.ts), measured on the build-time fields:
 *  - tricuspid: a round open orifice (free edge 9.5–12 mm from the axis outside the commissures), three
 *    rounded commissural notches reaching about half-way up (≥ 2 mm above the free edges 24° to either
 *    side), shallow scallop clefts (≥ 1 mm) in the cusps, the anterior cusp hanging deepest and the
 *    posterior shallowest;
 *  - aortic and pulmonary cusps: watertight when closed (every ray along the axis within 0.9 R meets
 *    the membrane), nothing rising more than 0.5 mm above the commissures (no fins);
 *  - proximal right coronary artery: bedded in the groove fat, not hanging free (s = 9–38 mm: ≥ 30 % of
 *    the ring of its outer wall inside the heart body), sampled every 1 mm along the meshed tube;
 *  - LV inflow: no fold within 6 mm below the mitral annulus (a second cavity behind a thin wall), except
 *    towards the aortic valve, where the thin wall between the mitral funnel and the outflow tract is the
 *    aortomitral curtain.
 * Values in metres.
 */
import { describe, it, expect } from 'vitest';
import { buildHeart, TV, nTV, RVc, AV, AVn, PV, PVn, MV, nMV } from '../src/anatomy/modules/cardio/heart';
import { field } from '../src/anatomy/modules/cardio/sdfq';
import { perp, rot, basis, vesselSamples } from '../src/anatomy/modules/cardio/geom';
import { add, mul, norm, sub, cross, len } from '../src/sdf/math';
import type { V3 } from '../src/sdf/types';

const H = buildHeart();
const deg = Math.PI / 180;
const membrane = (l: string) => H.membranes.find((m) => (m as { l?: string }).l === l) ?? null;

describe('tricuspid valve', () => {
  const node = membrane('cardio_valve_tricuspid') ?? H.membranes[H.membranes.length - 1];
  const f = field(node);
  const ref = norm(perp(sub(RVc, TV), nTV)) as V3;
  const b2 = cross(nTV, ref) as V3;
  // per azimuth (every 2°): depth of the lowest membrane point below the annulus and its distance from the axis
  const prof = new Map<number, { z: number; r: number }>();
  for (let a = 0; a < 360; a += 2) {
    const d = add(mul(ref, Math.cos(a * deg)), mul(b2, Math.sin(a * deg))) as V3;
    let zE = -1, rE = 0;
    for (let z = 0.003; z <= 0.016; z += 0.0001) {
      let s = 0, n = 0;
      for (let r = 0.006; r <= 0.02; r += 0.0002) if (f.d(add(add(TV, mul(nTV, z)), mul(d, r)) as V3) < 0) { s += r; n++; }
      if (n) { zE = z; rE = s / n; }
    }
    prof.set(a, { z: zE, r: rE });
  }
  const at = (a: number) => prof.get(((Math.round(a / 2) * 2) % 360 + 360) % 360)!;
  const COMM = [28, 182, 266];
  const nearComm = (a: number) => COMM.some((c) => Math.abs(((a - c + 540) % 360) - 180) <= 12);

  it('has a round free edge outside the commissures', () => {
    for (const [a, q] of prof) {
      if (nearComm(a)) continue;
      expect(q.r, `az ${a}`).toBeGreaterThan(0.0095);
      expect(q.r, `az ${a}`).toBeLessThan(0.0120);
    }
  });

  it('has rounded commissural notches about half-way up the cusps', () => {
    for (const c of COMM) {
      const zc = Math.min(at(c - 2).z, at(c).z, at(c + 2).z);
      expect(zc, `commissure ${c}`).toBeLessThan(0.0072);
      expect(zc, `commissure ${c}`).toBeGreaterThan(0.0045);
      expect(at(c - 24).z - zc, `commissure ${c}, −24°`).toBeGreaterThan(0.002);
      expect(at(c + 24).z - zc, `commissure ${c}, +24°`).toBeGreaterThan(0.002);
    }
  });

  it('has scalloped free edges (shallow clefts) and unequal cusps', () => {
    for (const c of [78, 134, 224, 322]) {
      const zc = Math.min(at(c - 2).z, at(c).z, at(c + 2).z);
      const around = Math.max(...[-14, -12, -10, 10, 12, 14].map((k) => at(c + k).z));
      expect(around - zc, `cleft ${c}`).toBeGreaterThan(0.001);
    }
    const deepest = (a0: number, a1: number) => Math.max(...[...prof].filter(([a]) => a > a0 && a < a1).map(([, q]) => q.z));
    const ant = deepest(28, 182), post = deepest(182, 266), sept = Math.max(deepest(266, 360), deepest(-1, 28));
    expect(ant).toBeGreaterThan(sept);
    expect(sept).toBeGreaterThan(post);
  });
});

describe('semilunar valves', () => {
  for (const [name, V, u, R, toward] of [
    ['aortic', AV, AVn, 0.0104, PV], ['pulmonary', PV, PVn, 0.0103, AV],
  ] as const) {
    it(`${name} cusps close watertight and have no fins`, () => {
      const node = membrane(`cardio_valve_${name}`);
      expect(node).not.toBeNull();
      const f = field(node!);
      const [U, e1] = basis(u, sub(toward, V)) as [V3, V3, V3];
      const P = (h: number, a: number, r: number) => add(add(V, mul(U, h)), mul(rot(e1, U, a * deg), r)) as V3;
      let leaks = 0;
      for (let r = 0; r < R * 0.9; r += 0.0006) {
        for (let a = 0; a < 360; a += r < 0.001 ? 120 : 5) {
          let hit = false;
          for (let h = -0.003; h <= 0.009 && !hit; h += 0.00005) hit = f.d(P(h, a, r)) < 0;
          if (!hit) leaks++;
        }
      }
      expect(leaks).toBe(0);
      let top = -1;
      for (let a = 0; a < 360; a += 3) for (let r = 0; r < R * 1.3; r += 0.0004) for (let h = 0.005; h <= 0.012; h += 0.0001) if (h > top && f.d(P(h, a, r)) < 0) top = h;
      expect(top).toBeLessThan(R * 0.62 + 0.0005);
    });
  }
});

describe('proximal right coronary artery', () => {
  it('lies in the groove fat, not hanging free', () => {
    const v = H.coronaries.find((q) => q.id === 'cor_rca')!;
    const s = vesselSamples(v);
    const body = H.outer;
    let acc = 0, checked = 0;
    for (let i = 0; i < s.p.length - 1 && acc < 0.038; i++) {
      const a = s.p[i], b = s.p[i + 1], seg = len(sub(b, a)), t = norm(sub(b, a)) as V3;
      const k = Math.max(1, Math.ceil(seg / 0.001));
      const e = norm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])) as V3, e2 = cross(t, e) as V3;
      for (let j = 0; j < k; j++, acc += seg / k) {
        if (acc < 0.009) continue;
        const p = add(a, mul(sub(b, a), j / k)) as V3, rr = s.r[i] + (s.r[i + 1] - s.r[i]) * (j / k) + 0.0011;
        let inBody = 0;
        for (let m = 0; m < 16; m++) {
          const th = (2 * Math.PI * m) / 16;
          if (body.d(add(p, add(mul(e, Math.cos(th) * rr), mul(e2, Math.sin(th) * rr))) as V3) < 0) inBody++;
        }
        checked++;
        expect(inBody / 16, `s ${(acc * 1000).toFixed(0)} mm`).toBeGreaterThanOrEqual(0.3);
      }
    }
    expect(checked).toBeGreaterThan(25);
  });
});

describe('left ventricular inflow', () => {
  it('has no fold within 6 mm below the mitral annulus (away from the outflow tract)', () => {
    const fLV = field(H.parts.find((p) => p.id === 'LV')!.node);
    const ref = norm(perp(sub(AV, MV), nMV)) as V3;
    const folds: string[] = [];
    for (let a = 45; a <= 315; a += 15) {
      const d = rot(ref, nMV, a * deg) as V3;
      for (let z = 0.001; z <= 0.006; z += 0.0005) {
        const o = add(MV, mul(nMV, z)) as V3;
        let prev = fLV.d(add(o, mul(d, 0.0005)) as V3) < 0;
        const cr: number[] = [];
        for (let t = 0.001; t < 0.03; t += 0.0002) {
          const ins = fLV.d(add(o, mul(d, t)) as V3) < 0;
          if (ins !== prev) cr.push(t);
          prev = ins;
        }
        if (cr.length >= 2 && cr[1] - cr[0] < 0.004) folds.push(`az ${a} z ${(z * 1000).toFixed(1)}`);
      }
    }
    expect(folds).toEqual([]);
  });
});
