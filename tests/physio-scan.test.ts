/**
 * The physiology field in the scan space (physio/restTable.ts; plan R2: the field is defined in P, drawn in S
 * through the fitted rest map M = W⁻¹). Reference: the exact conjugated motion of a drawn point y,
 * W(M(y) + d_P(M(y))) − y (M and the Newton forward map of sdf/restMap.ts in double precision), sampled inside
 * the scanned hull wherever the field moves. Against it:
 *  - the table's push-forward (field.ts displace in the scan space, the CPU twin of glsl.ts PHYSIO_MAP) is
 *    within 1 mm (p99 0.1 mm); the former single translation over the thorax (REST_SHIFT, the mean of
 *    M(y) − y over a few thorax points; thoraxShift below) was off by more than 5 mm, and d_P(M(y)) without the push-forward by more than 2 mm;
 *  - nothing moves while off, off the table or where the field is zero (at rest the map changes nothing);
 *  - the drawn map y → y + D(y) is continuous and never folds; Newton inverts it (restPoint);
 *  - maxDisplacementIn(S box) bounds |D| over the box; the culling residual bounds |D(p) − D(c)|.
 * Runs in both test modes when the dev assets exist (public/skin-dev, not in git; HUMAN_SKIN_MAP / _GRID).
 */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { loadRestMapFile } from '../tools/restmap/node';
import { loadGridFile } from '../tools/grid/node';
import { getRestMap, hasRestMap, restForward, type RestMap } from '../src/sdf/restMap';
import { getGrid, gridComposite, hasGrid } from '../src/sdf/grid';
import { SCAN_GRID_ID, SCAN_MAP_ID } from '../src/app/scanSpace';
import { driveAt, ESO_AMP, ZERO_DRIVE, type Drive } from '../src/physio/cycle';
import {
  COMPONENTS, displace, displaceChordae, ESO_LEN, inverseWork, jacobian, maxDisplacementIn, restMapOf, restPoint,
  restTable, setRestMap, sigmaMin, STO_LEN, SUPPORT, SUPPORT_ALL, CHORDAE_BOX,
} from '../src/physio/field';
import { physioResidual } from '../src/physio';
import { physioVertPars, PHYSIO_MAP_DEFINE, PHYSIO_VERT_BEGIN, PHYSIO_VERT_INSTANCED, PHYSIO_VERT_PARS } from '../src/physio/glsl';
import { onTable, tableSBox, tableU, type RestTable } from '../src/physio/restTable';
import type { Box, V3 } from '../src/sdf/types';

/** The former approximation (REST_SHIFT): one translation S → P, the mean of M(y) − y over thorax samples (S, m). */
function thoraxShift(map: RestMap): [number, number, number] {
  const pts: [number, number, number][] = [
    [0.018, 1.277, 0.043], [0.0, 1.25, 0.06], [0.077, 1.30, -0.011], [-0.08, 1.30, -0.011],
    [0.06, 1.19, 0.0], [-0.06, 1.20, 0.0], [0.012, 1.345, 0.02], [0.0, 1.27, -0.03],
  ];
  const s: [number, number, number] = [0, 0, 0], q = [0, 0, 0];
  for (const p of pts) {
    map.apply(p[0], p[1], p[2], q, 0);
    for (let i = 0; i < 3; i++) s[i] += (q[i] - p[i]) / pts.length;
  }
  return s;
}

const ROOT = resolve(__dirname, '..');
const MAP_FILE = process.env.HUMAN_SKIN_MAP ?? resolve(ROOT, 'public/skin/restmap.bin');
const GRID_FILE = process.env.HUMAN_SKIN_GRID ?? resolve(ROOT, 'public/skin/scan_hull.bin');
const HAS = hasRestMap(SCAN_MAP_ID) || (existsSync(MAP_FILE) && existsSync(GRID_FILE));

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
const D0: Drive = { ...ZERO_DRIVE, m: 1 };
/** Everything at once (systole + inspiration + both waves + open cusps). */
const ALL: Drive = { cv: 1, ca: 1, bd: 1, ao: 1, br: 1, avc: 1, so: 1, ew: 0.3, ea: ESO_AMP, sw: 0.06, sa: 0.5, m: 1 };
/** The real cycle: 12 cardiac phases × 3 breath phases, peristalsis running. */
const CYCLE: Drive[] = [];
for (let k = 0; k < 12; k++) for (const psi of [0, 0.2, 0.4]) CYCLE.push(driveAt(k / 12, psi, 3 + k, 5 + k, 1, ESO_LEN, STO_LEN, { ...ZERO_DRIVE }));
const sample = (b: ArrayLike<number>, r: () => number): V3 => [
  b[0] + (b[3] - b[0]) * r(), b[1] + (b[4] - b[1]) * r(), b[2] + (b[5] - b[2]) * r(),
];
const q = (a: number[], p: number) => [...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(a.length * p))];

describe.skipIf(!HAS)('physio in the scan space: the field pushed forward through the rest map', { timeout: 120_000 }, () => {
  let map: RestMap;
  let T: RestTable;
  let prev: RestMap | null = null;
  /** Inside the scanned hull (S). */
  let inside: (p: V3) => boolean;

  beforeAll(() => {
    prev = restMapOf();
    map = hasRestMap(SCAN_MAP_ID) ? getRestMap(SCAN_MAP_ID) : loadRestMapFile(SCAN_MAP_ID, MAP_FILE);
    const g = hasGrid(SCAN_GRID_ID) ? getGrid(SCAN_GRID_ID) : loadGridFile(GRID_FILE, SCAN_GRID_ID);
    inside = (p) => gridComposite(g, p[0], p[1], p[2]) < 0;
    setRestMap(map);
    T = restTable()!;
  }, 120_000);
  afterAll(() => setRestMap(prev));

  /** displace() with the field queried in P (the atlas). */
  const inP = (D: Drive, p: ArrayLike<number>, out: Float64Array, glass: boolean): Float64Array => {
    setRestMap(null);
    try { displace(D, p[0], p[1], p[2], out, glass); } finally { setRestMap(map); }
    return out;
  };

  it('the table covers the supports\' image; the GLSL twin is compiled in with the define', () => {
    expect(T.n.every((v) => v >= 2)).toBe(true);
    // every component is drawn inside the table, away from its edge
    for (const c of COMPONENTS) {
      const b = tableSBox(T, SUPPORT[c])!;
      expect(b, c).not.toBeNull();
      for (let a = 0; a < 3; a++) {
        expect(b[a], c).toBeGreaterThan(T.box[a]);
        expect(b[a + 3], c).toBeLessThan(T.box[a + 3]);
      }
    }
    // the table's ũ is M within the trilinear error (≤ 1 mm anywhere on it; half-float storage)
    const r = rng(1), u = new Float64Array(3), m = new Float64Array(3);
    let worst = 0;
    for (let i = 0; i < 5000; i++) {
      const p = sample(T.box, r);
      tableU(T, p[0], p[1], p[2], u);
      map.apply(p[0], p[1], p[2], m, 0);
      worst = Math.max(worst, Math.hypot(m[0] - p[0] - u[0], m[1] - p[1] - u[1], m[2] - p[2] - u[2]));
    }
    expect(worst).toBeLessThan(0.001);
    expect(physioVertPars()).toBe(PHYSIO_MAP_DEFINE + PHYSIO_VERT_PARS);
    for (const fn of ['phMapU', 'phSolve', 'phPush', 'physioDispS', 'physioChordaeS']) expect(PHYSIO_VERT_PARS).toContain(`${fn}(`);
    expect(PHYSIO_VERT_BEGIN).toContain('#ifdef PHYSIO_MAP');
    expect(PHYSIO_VERT_INSTANCED).toContain('physioDispS(');
    setRestMap(null);
    expect(physioVertPars()).toBe(PHYSIO_VERT_PARS);
    setRestMap(map);
  });

  it('matches the exact push-forward W(M(y) + d_P(M(y))) − y within 1 mm (the former translation: > 5 mm)', () => {
    const r = rng(5);
    const sh = thoraxShift(map);
    const P = new Float64Array(3), dP = new Float64Array(3), dS = new Float64Array(3), dT = new Float64Array(3), dQ = new Float64Array(3);
    const w = [0, 0, 0];
    const err = { table: [] as number[], shift: [] as number[], plain: [] as number[] };
    let maxRef = 0;
    for (let i = 0; err.table.length < 8000 && i < 200_000; i++) {
      const y = sample(T.box, r);
      if (!inside(y)) continue;
      const D = CYCLE[i % CYCLE.length], glass = (i & 3) === 1;
      map.apply(y[0], y[1], y[2], P, 0);
      inP(D, P, dP, glass);
      const m = Math.hypot(dP[0], dP[1], dP[2]);
      if (m < 1e-5) continue;
      restForward(map, [P[0] + dP[0], P[1] + dP[1], P[2] + dP[2]], w, { seed: y });
      const ref = [w[0] - y[0], w[1] - y[1], w[2] - y[2]];
      maxRef = Math.max(maxRef, Math.hypot(ref[0], ref[1], ref[2]));
      displace(D, y[0], y[1], y[2], dT, glass);
      // the former approximation: the field translated by the thorax mean of M(y) − y
      inP(D, [y[0] + sh[0], y[1] + sh[1], y[2] + sh[2]], dS, glass);
      dQ.set(dP);
      const e = (v: ArrayLike<number>) => Math.hypot(v[0] - ref[0], v[1] - ref[1], v[2] - ref[2]);
      err.table.push(e(dT)); err.shift.push(e(dS)); err.plain.push(e(dQ));
    }
    const mm = (v: number) => +(v * 1000).toFixed(3);
    const rep = Object.fromEntries(Object.entries(err).map(([k, v]) => [k, { p50: mm(q(v, 0.5)), p99: mm(q(v, 0.99)), max: mm(Math.max(...v)) }]));
    console.info('[physio-scan] error against W(M(y) + d_P(M(y))) − y (mm), n =', err.table.length, ', max |D| =', mm(maxRef), rep);
    expect(err.table.length).toBeGreaterThan(4000);
    expect(maxRef).toBeGreaterThan(0.015);
    expect(Math.max(...err.table)).toBeLessThan(0.001);
    expect(q(err.table, 0.99)).toBeLessThan(0.0002);
    expect(Math.max(...err.shift)).toBeGreaterThan(0.005);
    expect(Math.max(...err.plain)).toBeGreaterThan(0.002);
  });

  it('nothing moves while off, off the table, or where the field is zero', () => {
    const r = rng(7), out = new Float64Array(3), u = new Float64Array(3), dP = new Float64Array(3);
    for (let i = 0; i < 2000; i++) {
      const p = sample(T.box, r);
      displace({ ...ALL, m: 0 }, p[0], p[1], p[2], out, true);
      expect(Math.hypot(...out)).toBe(0);
      displaceChordae({ ...ALL, m: 0 }, p[0], p[1], p[2], out);
      expect(Math.hypot(...out)).toBe(0);
    }
    const B = T.box, pad = 0.2;
    let off = 0, still = 0;
    for (let i = 0; i < 4000; i++) {
      const p = sample([B[0] - pad, B[1] - pad, B[2] - pad, B[3] + pad, B[4] + pad, B[5] + pad], r);
      displace(ALL, p[0], p[1], p[2], out, true);
      if (!onTable(T, p[0], p[1], p[2])) { expect(Math.hypot(...out)).toBe(0); off++; continue; }
      // where the field is zero at the rest point, the drawn point stays exactly
      tableU(T, p[0], p[1], p[2], u);
      inP(ALL, [p[0] + u[0], p[1] + u[1], p[2] + u[2]], dP, true);
      if (dP[0] === 0 && dP[1] === 0 && dP[2] === 0) { expect(Math.hypot(...out)).toBe(0); still++; }
    }
    expect(off).toBeGreaterThan(500);
    expect(still).toBeGreaterThan(100);
  });

  it('is continuous and never folds (σmin(I + ∇D) > 0.05); Newton inverts it to < 1e-9 m', () => {
    const r = rng(11), J = new Float64Array(9), a = new Float64Array(3), b = new Float64Array(3);
    let minS = Infinity, maxLip = 0;
    for (const c of COMPONENTS) {
      if (c === 'valves') continue; // glass only (physio.test.ts: the cusps swing)
      const box = tableSBox(T, SUPPORT[c])!;
      for (const D of [ALL, ...CYCLE.slice(0, 6)]) {
        for (let i = 0; i < 400; i++) {
          const p = sample(box, r);
          jacobian(D, p[0], p[1], p[2], J, 1e-6);
          minS = Math.min(minS, sigmaMin(J));
          const h = 5e-5, dir = [r() - 0.5, r() - 0.5, r() - 0.5], l = Math.hypot(...dir);
          displace(D, p[0], p[1], p[2], a);
          displace(D, p[0] + (dir[0] / l) * h, p[1] + (dir[1] / l) * h, p[2] + (dir[2] / l) * h, b);
          maxLip = Math.max(maxLip, Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / h);
        }
      }
    }
    expect(minS).toBeGreaterThan(0.05);
    expect(maxLip).toBeLessThan(8);
    const W = inverseWork(), out = new Float64Array(3), d = new Float64Array(3);
    const all = tableSBox(T, SUPPORT_ALL)!;
    let worst = 0, n = 0, evals = 0;
    for (const D of [ALL, ...CYCLE.slice(0, 12)]) {
      for (let i = 0; i < 150; i++) {
        const p = sample(all, r);
        restPoint(D, p[0], p[1], p[2], out, W, 1);
        displace(D, out[0], out[1], out[2], d);
        worst = Math.max(worst, Math.hypot(out[0] + d[0] - p[0], out[1] + d[1] - p[1], out[2] + d[2] - p[2]));
        evals += W.evals; n++;
      }
    }
    expect(worst).toBeLessThan(1e-9);
    expect(evals / n).toBeLessThan(20);
  });

  it('maxDisplacementIn(S box) bounds |D| over the box; the culling residual bounds |D(p) − D(c)|', () => {
    const r = rng(13), out = new Float64Array(3), oc = new Float64Array(3);
    const all = tableSBox(T, SUPPORT_ALL)!;
    let ratio = 0;
    for (let k = 0; k < 200; k++) {
      const c = sample(all, r), s = 0.002 + 0.05 * r();
      const box: Box = [c[0] - s, c[1] - s, c[2] - s, c[0] + s, c[1] + s, c[2] + s];
      const D = k % 3 === 0 ? ALL : CYCLE[k % CYCLE.length];
      const bound = maxDisplacementIn(box, D), full = maxDisplacementIn(box);
      let worst = 0;
      for (let i = 0; i < 60; i++) {
        const p = sample(box, r);
        displace(D, p[0], p[1], p[2], out, true);
        worst = Math.max(worst, Math.hypot(...out));
      }
      expect(worst).toBeLessThanOrEqual(bound + 1e-12);
      expect(bound).toBeLessThanOrEqual(full + 1e-12);
      if (bound > 0) ratio = Math.max(ratio, worst / bound);
      expect(maxDisplacementIn(box, { ...D, m: 0 })).toBe(0);
    }
    // (the bound is a sum over the components, scaled by the push-forward's factor: never tight, but not idle)
    expect(ratio).toBeGreaterThan(0.1);
    // the culling residual (index.ts physioResidual): through the cardiac cycle and the breath, chunk-sized boxes
    const chordae = tableSBox(T, CHORDAE_BOX)!;
    for (let k = 0; k < 40; k++) {
      const c = sample(k % 4 === 0 ? chordae : all, r), s = 0.003 + 0.012 * r();
      const box: Box = [c[0] - s, c[1] - s, c[2] - s, c[0] + s, c[1] + s, c[2] + s];
      const glass = k % 2 === 0;
      const res = physioResidual(box, glass);
      for (const D of CYCLE.slice(0, 12)) {
        const cd = displace(D, c[0], c[1], c[2], oc, glass);
        for (let i = 0; i < 20; i++) {
          const p = sample(box, r);
          if (glass) displace(D, p[0], p[1], p[2], out, true);
          else displaceChordae(D, p[0], p[1], p[2], out);
          expect(Math.hypot(out[0] - cd[0], out[1] - cd[1], out[2] - cd[2])).toBeLessThanOrEqual(res + 1e-12);
        }
      }
    }
  });
});
