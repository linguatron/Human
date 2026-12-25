/**
 * The physiology field follows the current valve and vessel geometry (src/physio/field.ts):
 *  - mitral / tricuspid: at full closure the leaflets (glass) cover the orifice — the leaflet surface,
 *    found as the membrane of the BUILT valve (cardio/heart.ts) on the field's own leaflet body, deformed
 *    and projected along the valve axis; the part every layer shares (chordae) leaves the inflow walls
 *    next to the leaflets nearly where they are;
 *  - aortic / pulmonary: the opening turns the whole cusps (up to their tops) back into the sinuses —
 *    no cusp point goes through the root wall at any phase, also in the real cycle where the contracting
 *    ventricle moves the root walls (the glass motion is composed with the every-layer field), the
 *    orifice opens, the cusps keep a thickness (no fold); closed = rest (they meet);
 *  - the glass layer's own share of the motion stays within BOUND.valves through the cycle (the culling
 *    residual of glass chunks relies on it);
 *  - the chordae (their tendon vertices, displaceChordae) close with the leaflets they hold: the
 *    insertions stay on the closing leaflets in every phase, the moving chordae cross neither the
 *    leaflets nor the walls, the septum or the papillary muscles, the shader's tendon test picks only
 *    them, and their own share stays within BOUND_CHORDAE (the space field is not changed by them);
 *  - the inverse map (Newton) still finds the rest point where the closure bends the map strongly;
 *  - the arterial pulse runs along the aorta's built centreline (not its control polygon);
 * and the copies the anatomy keeps of its neighbours stay current:
 *  - MEDIASTINAL_THIN (respiratory/neighbors.ts) runs inside the live vagus nerves and is the live
 *    ligamentum arteriosum;
 *  - the micro_cilia point (data/pois.ts) is in the lumen of the right main bronchus, next to its mucosa.
 * Points are sampled every ≤ 0.5 mm and judged by the SIGN of the neighbour's SDF. Values in metres.
 */
import { describe, expect, it } from 'vitest';
import {
  AV, AVn, buildHeart, MV, nMV, nTV, PT_PTS, PT_RADII, PV, PVn, RVc, TV, TV_LOBE,
} from '../src/anatomy/modules/cardio/heart';
import { AORTA_LINE, buildVessels } from '../src/anatomy/modules/cardio/vessels';
import { ligamentumArteriosum } from '../src/anatomy/modules/cardio';
import { field } from '../src/anatomy/modules/cardio/sdfq';
import { basis, ell, perp } from '../src/anatomy/modules/cardio/geom';
import { MEDIASTINAL_THIN } from '../src/anatomy/modules/respiratory/neighbors';
import { respiratoryModule } from '../src/anatomy/modules/respiratory';
import { nervousModule } from '../src/anatomy/modules/nervous';
import { buildAnatomy } from '../src/anatomy/registry';
import { BUILTIN_POIS } from '../src/data/pois';
import { VESSELS } from '../src/anatomy/landmarks';
import {
  A, ANCHORS, avClosure, BOUND, BOUND_CHORDAE, CHORDAE_BOX, chordClosure, displace, displaceChordae, ESO_LEN, F, inverseWork,
  maxDisplacementIn, restPoint, STO_LEN, SUPPORT,
} from '../src/physio/field';
import { CHORDAE_MAT, CHORDAE_TOL, PHYSIO_VERT_BEGIN, PHYSIO_VERT_PARS } from '../src/physio/glsl';
import { physioResidual } from '../src/physio';
import { MODULES } from '../src/anatomy/modules';
import { ChunkMesher } from '../src/meshing/chunkMesher';
import { driveAt, ZERO_DRIVE, type Drive } from '../src/physio/cycle';
import * as S from '../src/sdf/build';
import { add, cross, dot, mul, norm, sub } from '../src/sdf/math';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import { geometryOnly } from '../src/sdf/geometry';
import type { V3 } from '../src/sdf/types';
import { useProcedural } from './lib/scan';
import { defaultScanSpace } from '../src/anatomy/registry';

/** The process's scan space (scan mode), taken before useProcedural() turns it off for this file. */
const SCAN_SPACE = defaultScanSpace();

// The physiology field is authored and evaluated in the atlas space P: these are checks of that model
// against the atlas heart, the same in every mode. (Scan mode draws it in S through the rest map:
// physio/restTable.ts, tests/physio-scan.test.ts; not what is tested here.)
useProcedural();

const H = buildHeart();
const membrane = (l: string) => field(H.membranes.find((m) => (m as { l?: string }).l === l)!);
const part = (id: string) => H.parts.find((p) => p.id === id)!.node;
const drive = (p: Partial<Drive>): Drive => ({ ...ZERO_DRIVE, m: 1, ...p });
const O = new Float64Array(3);
const disp = (D: Drive, p: V3, glass: boolean): V3 => { displace(D, p[0], p[1], p[2], O, glass); return [O[0], O[1], O[2]]; };
/** The real cycle at phase phi (cardiac) and psi (breath), peristalsis off. */
const cycle = (phi: number, psi: number): Drive => {
  const D = driveAt(phi, psi, 0, 0, 1, ESO_LEN, STO_LEN, { ...ZERO_DRIVE });
  D.ea = 0; D.sa = 0;
  return D;
};
/** det(I + ∇d) of the glass field at p (central differences). */
const detAt = (D: Drive, p: V3): number => {
  const e = 2e-6, J: number[] = [];
  for (let j = 0; j < 3; j++) {
    const pp = [...p] as V3, pm = [...p] as V3; pp[j] += e; pm[j] -= e;
    const a = disp(D, pp, true), b = disp(D, pm, true);
    for (let i = 0; i < 3; i++) J[3 * i + j] = (a[i] - b[i]) / (2 * e) + (i === j ? 1 : 0);
  }
  return J[0] * (J[4] * J[8] - J[5] * J[7]) - J[1] * (J[3] * J[8] - J[5] * J[6]) + J[2] * (J[3] * J[7] - J[4] * J[6]);
};

describe('physio: mitral / tricuspid closure', { timeout: 60_000 }, () => {
  // the field's leaflet body (F.mv / F.tv, the tricuspid lobe), built from SDF primitives
  const valves = [
    { name: 'tricuspid', A: TV, U: nTV, V: F.tv, l: 'cardio_valve_tricuspid', cav: 'RV', ref: norm(perp(sub(RVc, TV), nTV)),
      body: field(S.smooth(F.tvLobe.k, S.cone(TV, add(TV, mul(nTV, F.tv.depth)), F.tv.Ra, F.tv.Rf), ell(add(TV, F.tvLobe.o), F.tvLobe.ax, F.tvLobe.r))) },
    { name: 'mitral', A: MV, U: nMV, V: F.mv, l: 'cardio_valve_mitral', cav: 'LV', ref: norm(perp(sub(AV, MV), nMV)),
      body: field(S.cone(MV, add(MV, mul(nMV, F.mv.depth)), F.mv.Ra, F.mv.Rf)) },
  ];

  it('the tricuspid model is the built oval annulus (TV_LOBE)', () => {
    expect(F.tvLobe.o).toEqual(mul(TV_LOBE.v, TV_LOBE.d));
    expect(F.tvLobe.r[0]).toBe(TV_LOBE.r);
    expect(F.tvLobe.k).toBe(TV_LOBE.k);
  });

  for (const v of valves) {
    it(`${v.name}: the closed leaflets cover the orifice`, () => {
      const f = membrane(v.l);
      const b2 = cross(v.U, v.ref);
      // leaflet surface: per azimuth (0.5°) and depth (0.1 mm) the body's surface point, where the membrane is
      const NA = 720, z0 = -0.003, dz = 0.0001, NZ = Math.round((0.0145 - z0) / dz) + 1;
      const P: V3[] = new Array(NA * NZ), mem = new Uint8Array(NA * NZ);
      for (let i = 0; i < NA; i++) {
        const a = ((i + 0.37) / NA) * 2 * Math.PI, d = add(mul(v.ref, Math.cos(a)), mul(b2, Math.sin(a)));
        for (let j = 0; j < NZ; j++) {
          const o = add(v.A, mul(v.U, z0 + j * dz));
          let lo = 0, hi = 0.03;
          if (v.body.d(o) > 0) hi = 0;
          else for (let k = 0; k < 26; k++) { const m = (lo + hi) / 2; if (v.body.d(add(o, mul(d, m))) <= 0) lo = m; else hi = m; }
          const p = add(o, mul(d, lo));
          P[i * NZ + j] = p;
          mem[i * NZ + j] = lo > 0.003 && f.d(p) < 0 ? 1 : 0;
        }
      }
      // the leaflets are there (the model sits on them): ≥ 80 % of the annulus' azimuths carry membrane
      let carried = 0;
      for (let i = 0; i < NA; i++) { for (let j = 0; j < NZ; j++) if (mem[i * NZ + j]) { carried++; break; } }
      expect(carried / NA).toBeGreaterThan(0.8);
      // raster of the deformed leaflets projected along U (0.1 mm px) vs the orifice (fan of the hinge line)
      const px = 0.0001, N = 500, half = N / 2;
      const cover = (D: Drive) => {
        const cov = new Uint8Array(N * N), inside = new Uint8Array(N * N), Q = new Float64Array(P.length * 2);
        // (projected about where the centre of the annulus is drawn: the heart moves in the cycle)
        const C0 = add(v.A, disp(D, v.A, false));
        for (let k = 0; k < P.length; k++) {
          if (!mem[k]) continue;
          const q = sub(add(P[k], disp(D, P[k], true)), C0);
          Q[2 * k] = dot(q, v.ref) / px + half; Q[2 * k + 1] = dot(q, b2) / px + half;
        }
        const tri = (ax: number, ay: number, bx: number, by: number, cx: number, cy: number, buf: Uint8Array) => {
          const den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
          if (Math.abs(den) < 1e-12) return;
          for (let y = Math.max(0, Math.floor(Math.min(ay, by, cy))); y <= Math.min(N - 1, Math.ceil(Math.max(ay, by, cy))); y++) {
            for (let x = Math.max(0, Math.floor(Math.min(ax, bx, cx))); x <= Math.min(N - 1, Math.ceil(Math.max(ax, bx, cx))); x++) {
              const l1 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / den, l2 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / den;
              if (l1 >= -0.02 && l2 >= -0.02 && 1 - l1 - l2 >= -0.02) buf[y * N + x] = 1;
            }
          }
        };
        const hinge: number[] = [];
        for (let i = 0; i < NA; i++) {
          const i2 = (i + 1) % NA;
          for (let j = 0; j < NZ - 1; j++) {
            const a = i * NZ + j, b = i2 * NZ + j, c = i2 * NZ + j + 1, d = i * NZ + j + 1;
            if (mem[a] && mem[b] && mem[c]) tri(Q[2 * a], Q[2 * a + 1], Q[2 * b], Q[2 * b + 1], Q[2 * c], Q[2 * c + 1], cov);
            if (mem[a] && mem[c] && mem[d]) tri(Q[2 * a], Q[2 * a + 1], Q[2 * c], Q[2 * c + 1], Q[2 * d], Q[2 * d + 1], cov);
          }
          let jj = -1;
          for (let j = 0; j < NZ; j++) if (mem[i * NZ + j]) { jj = j; break; }
          hinge.push(jj);
        }
        for (let i = 0; i < NA; i++) {
          const i2 = (i + 1) % NA, a = i * NZ + hinge[i], b = i2 * NZ + hinge[i2];
          if (hinge[i] >= 0 && hinge[i2] >= 0) tri(half, half, Q[2 * a], Q[2 * a + 1], Q[2 * b], Q[2 * b + 1], inside);
        }
        // (the orifice eroded by 3 px: the rim of the hinge polygon is a rasterisation sliver)
        const er = new Uint8Array(inside);
        for (let it = 0; it < 3; it++) {
          const prev = new Uint8Array(er);
          for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) { const k = y * N + x; if (prev[k] && !(prev[k - 1] && prev[k + 1] && prev[k - N] && prev[k + N])) er[k] = 0; }
        }
        let orifice = 0, holes = 0;
        const hole = new Uint8Array(N * N);
        for (let k = 0; k < N * N; k++) if (inside[k]) { orifice++; if (er[k] && !cov[k]) { hole[k] = 1; holes++; } }
        // widest gap: chamfer distance inside the holes
        const Dt = new Float64Array(N * N);
        for (let k = 0; k < N * N; k++) Dt[k] = hole[k] ? 1e9 : 0;
        for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) { const k = y * N + x; if (hole[k]) Dt[k] = Math.min(Dt[k], Dt[k - 1] + 1, Dt[k - N] + 1, Dt[k - N - 1] + Math.SQRT2, Dt[k - N + 1] + Math.SQRT2); }
        let r = 0;
        for (let y = N - 2; y > 0; y--) for (let x = N - 2; x > 0; x--) { const k = y * N + x; if (hole[k]) { Dt[k] = Math.min(Dt[k], Dt[k + 1] + 1, Dt[k + N] + 1, Dt[k + N + 1] + Math.SQRT2, Dt[k + N - 1] + Math.SQRT2); r = Math.max(r, Dt[k]); } }
        return { frac: holes / orifice, r: r * px };
      };
      const open = cover(drive({}));
      const closed = cover(drive({ avc: 1 }));
      // open: the orifice is free (rest geometry); closed: a pinhole at most (the old round funnel left
      // 28 % / 15 % open, a 6.7 / 3.4 mm gap)
      expect(open.frac).toBeGreaterThan(0.2);
      expect(closed.frac).toBeLessThan(0.005);
      expect(closed.r).toBeLessThan(0.0006);
      // and in late systole at full inspiration (the closure added at the rest point, not composed with
      // the moving heart, left 1.3 % / 0.3 % open there, a 0.8 / 0.5 mm gap)
      const systole = cover(cycle(0.47, 0.4));
      expect(systole.frac).toBeLessThan(0.005);
      expect(systole.r).toBeLessThan(0.0006);
    });

    it(`${v.name}: the chordae and papillary tips follow, the inflow walls stay (< 2.5 mm), no fold`, () => {
      const cav = field(part(v.cav)), f = membrane(v.l);
      const [, b1, b2] = basis(v.U, [1, 0, 0]);
      const D = drive({ avc: 1 });
      let wall = 0, folds = 0;
      const st = 0.0005;
      for (let h = -0.004; h <= 0.026; h += st) for (let x = -0.024; x <= 0.024; x += st) for (let y = -0.024; y <= 0.024; y += st) {
        const p: V3 = add(add(add(v.A, mul(v.U, h)), mul(b1, x)), mul(b2, y));
        const d0 = disp(D, p, false);
        const m = Math.hypot(...d0);
        if (m === 0) continue;
        // the map p → p + d stays one-to-one (finite differences, every layer, with systole)
        const e = 2e-6, J: number[] = [];
        for (let j = 0; j < 3; j++) {
          const pp = [...p] as V3, pm = [...p] as V3; pp[j] += e; pm[j] -= e;
          const a = disp(drive({ avc: 1, cv: 1, bd: 1 }), pp, false), b = disp(drive({ avc: 1, cv: 1, bd: 1 }), pm, false);
          for (let i = 0; i < 3; i++) J[3 * i + j] = (a[i] - b[i]) / (2 * e) + (i === j ? 1 : 0);
        }
        const det = J[0] * (J[4] * J[8] - J[5] * J[7]) - J[1] * (J[3] * J[8] - J[5] * J[6]) + J[2] * (J[3] * J[7] - J[4] * J[6]);
        if (det <= 0.01) folds++;
        // the inflow wall: cavity surface outside the leaflet funnel (inside it: the papillary tips under
        // the free edge), not the leaflet, not a chord (tissue thicker than 1.2 mm behind it)
        if (Math.abs(cav.d(p)) > 0.00025 || f.d(p) < 0.0005 || v.body.d(p) < 0.0006) continue;
        const g = cav.grad(p);
        let thin = false;
        for (let t = 0.0003; t <= 0.0012; t += 0.0001) if (cav.d(add(p, mul(g, t))) < 0) { thin = true; break; }
        if (!thin) wall = Math.max(wall, m);
      }
      expect(folds).toBe(0);
      expect(wall).toBeLessThan(0.0025);
    });
  }
});

describe('physio: the inverse map near the closing AV valves', () => {
  it('Newton finds the rest point (< 1 µm) around both valves, systole and closure at full amplitude', () => {
    // (plain Newton cycled or shot off where the closure bends the map: 3.5–7 % of these points failed, by up to 6 mm)
    const W = inverseWork(), X = new Float64Array(3);
    let s = 7;
    const r = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
    for (const D of [drive({ avc: 1 }), drive({ avc: 0.35, ca: 1, bd: -0.12 }), drive({ avc: 1, cv: 1, bd: 1 })]) {
      let worst = 0;
      for (const [c, U] of [[TV, nTV], [MV, nMV]] as const) {
        for (let i = 0; i < 3000; i++) {
          const h = -0.004 + 0.03 * r();
          const p: V3 = [0, 1, 2].map((k) => c[k] + U[k] * h + (r() - 0.5) * 0.04) as V3;
          const q = add(p, disp(D, p, false));
          worst = Math.max(worst, restPoint(D, q[0], q[1], q[2], X, W, 1));
        }
      }
      expect(worst, JSON.stringify(D)).toBeLessThan(1e-6);
    }
  });
});

describe('physio: semilunar cusps open into their sinuses', { timeout: 60_000 }, () => {
  const ptRoot = S.tube([add(PV, mul(PVn, -0.0025)), ...PT_PTS], PT_RADII);
  const valves = [
    { name: 'aortic', V: AV, u: AVn, R: F.avR, toward: PV, l: 'cardio_valve_aortic', lum: field(S.union(H.aorticRoot, part('LV'))) },
    { name: 'pulmonary', V: PV, u: PVn, R: F.pvR, toward: AV, l: 'cardio_valve_pulmonary', lum: field(S.union(ptRoot, part('RV'))) },
  ];
  for (const c of valves) {
    it(`${c.name}: through no wall at any phase; open ≥ 85 % of the annulus; closed = rest`, () => {
      const f = membrane(c.l);
      const [U, e1] = basis(c.u, sub(c.toward, c.V)) as [V3, V3, V3];
      const e2 = cross(U, e1);
      const pts: V3[] = [], rest: number[] = [];
      const st = 0.00025;
      for (let h = -0.003; h <= 0.009; h += st) for (let x = -0.016; x <= 0.016; x += st) for (let y = -0.016; y <= 0.016; y += st) {
        if (x * x + y * y > 0.016 * 0.016) continue;
        const p = add(add(add(c.V, mul(U, h)), mul(e1, x)), mul(e2, y));
        if (f.d(p) < 0) { pts.push(p); rest.push(c.lum.d(p)); }
      }
      expect(pts.length).toBeGreaterThan(5000);
      const openFrac = (so: number) => {
        const px = 0.0002, N = 200, half = N / 2, cov = new Uint8Array(N * N);
        let through = 0, topH = -Infinity;
        for (let i = 0; i < pts.length; i++) {
          const q = add(pts[i], disp(drive({ so }), pts[i], true));
          // newly outside the lumen (into or through the root wall) by more than 0.2 mm
          const l = c.lum.d(q);
          if (l > 0.0002 && l > rest[i] + 0.0002) through++;
          const r = sub(q, c.V);
          topH = Math.max(topH, dot(r, U));
          const ix = Math.round(dot(r, e1) / px + half), iy = Math.round(dot(r, e2) / px + half);
          for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const X = ix + a, Y = iy + b; if (X >= 0 && Y >= 0 && X < N && Y < N) cov[Y * N + X] = 1; }
        }
        let disc = 0, open = 0;
        for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
          const rx = (x - half) * px, ry = (y - half) * px;
          if (rx * rx + ry * ry > c.R * c.R) continue;
          disc++; if (!cov[y * N + x]) open++;
        }
        return { through, open: open / disc, topH };
      };
      // closed: nothing moves, the cusps meet over the whole annulus
      for (const p of pts.filter((_, i) => i % 50 === 0)) expect(Math.hypot(...disp(drive({ so: 0 }), p, true))).toBe(0);
      expect(openFrac(0).open).toBeLessThan(0.01);
      for (const so of [0.25, 0.5, 0.75]) expect(openFrac(so).through, `so ${so}`).toBe(0);
      const full = openFrac(1);
      expect(full.through).toBe(0);
      // (the old swing turned the cusps up to 0.42 R only: 65 % open)
      expect(full.open).toBeGreaterThan(0.85);
      // the open cusps keep a thickness and do not fold over (turned all the way to one angle, with the
      // commissures held near the wall, 61–65 % of the cusp had det < 0.05 and a fifth of it det < 0)
      let fold = 0, flat = 0, n = 0;
      for (let i = 0; i < pts.length; i += 4) {
        const det = detAt(drive({ so: 1 }), pts[i]);
        n++; if (det < -0.02) fold++; if (det < 0.05) flat++;
      }
      expect(fold / n).toBeLessThan(0.005);
      expect(flat / n).toBeLessThan(0.1);
      // the real cycle: ejection (so 1 with the contracting ventricles, the descending base, the pulse)
      // at rest and in inspiration — each drawn cusp point's rest point under the every-layer map (where
      // the walls drawn there came from) is in the lumen (added at the rest point instead of composed,
      // the open pulmonary cusps went up to 7.5 mm through the trunk wall)
      const W = inverseWork(), X = new Float64Array(3);
      let through = 0, sawOpen = 0, missed = 0;
      for (const [phi, psi] of [[0.26, 0], [0.3, 0.4], [0.38, 0], [0.46, 0], [0.46, 0.4]]) {
        const D = cycle(phi, psi);
        if (D.so > 0.99 && D.cv > 0.9) sawOpen++;
        for (let i = 0; i < pts.length; i += 2) {
          const q = add(pts[i], disp(D, pts[i], true));
          if (restPoint(D, q[0], q[1], q[2], X, W, 1) > 1e-7) { missed++; continue; }
          const l = c.lum.d([X[0], X[1], X[2]]);
          if (l > 0.0002 && l > rest[i] + 0.0002) through++;
        }
      }
      expect(sawOpen).toBeGreaterThan(1);
      expect(missed).toBe(0);
      expect(through).toBe(0);
    });
  }
});

describe('physio: the glass layer\'s own motion', () => {
  it('d_glass − d ≤ BOUND.valves through the cycle (glass culling residual: 2 × BOUND.valves)', () => {
    let s = 9;
    const r = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
    const B = SUPPORT.valves, drives: Drive[] = [drive({ so: 1 }), drive({ avc: 1 })];
    for (let k = 0; k < 25; k++) for (const psi of [0, 0.4]) drives.push(cycle(k / 25, psi));
    const a = new Float64Array(3), b = new Float64Array(3);
    let worst = 0;
    for (let i = 0; i < 60000; i++) {
      const p = [B[0] + (B[3] - B[0]) * r(), B[1] + (B[4] - B[1]) * r(), B[2] + (B[5] - B[2]) * r()];
      const D = drives[i % drives.length];
      displace(D, p[0], p[1], p[2], a, true); displace(D, p[0], p[1], p[2], b, false);
      worst = Math.max(worst, Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
    }
    expect(worst).toBeLessThan(BOUND.valves);
    expect(worst).toBeGreaterThan(0.01);
  });
});

/** The chord cones of the built heart (cardio/heart.ts chordFan, tissue tendon, label cardio_chordae). */
interface Chord { a: V3; b: V3; ra: number; rb: number }
function chordCones(n: unknown, out: Chord[] = [], seen = new Set<object>()): Chord[] {
  if (!n || typeof n !== 'object' || seen.has(n)) return out;
  seen.add(n);
  const o = n as Record<string, unknown>;
  if (o.k === 'cone' && o.l === 'cardio_chordae') out.push({ a: o.a as V3, b: o.b as V3, ra: o.ra as number, rb: o.rb as number });
  for (const v of Object.values(o)) {
    if (Array.isArray(v)) { for (const c of v) chordCones(c, out, seen); }
    else if (v && typeof v === 'object' && !ArrayBuffer.isView(v)) chordCones(v, out, seen);
  }
  return out;
}
const coneD = (p: V3, c: Chord): number => {
  const ab = sub(c.b, c.a), t = Math.max(0, Math.min(1, dot(sub(p, c.a), ab) / dot(ab, ab)));
  const q = add(c.a, mul(ab, t));
  return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) - (c.ra + (c.rb - c.ra) * t);
};
const chordsD = (cs: Chord[], p: V3) => cs.reduce((m, c) => Math.min(m, coneD(p, c)), Infinity);
/** Points of a chord: its axis and 8 round it 0.03 mm inside the surface, every `st` along. */
const chordPoints = (c: Chord, st: number): V3[] => {
  const ax = sub(c.b, c.a), L = Math.hypot(...ax), u = mul(ax, 1 / L), [, e1, e2] = basis(u, perp([1, 0, 0], u));
  const out: V3[] = [], n = Math.ceil(L / st);
  for (let i = 0; i <= n; i++) {
    const t = i / n, r = c.ra + (c.rb - c.ra) * t - 0.00003, o = add(c.a, mul(ax, t));
    out.push(o);
    for (let k = 0; k < 8; k++) { const a = (Math.PI * k) / 4; out.push(add(o, add(mul(e1, r * Math.cos(a)), mul(e2, r * Math.sin(a))))); }
  }
  return out;
};

describe('physio: the chordae follow the leaflets they hold', { timeout: 60_000 }, () => {
  const valves = [
    { name: 'tricuspid', j: 1, A: TV, U: nTV, V: F.tv, l: 'cardio_valve_tricuspid', cav: 'RV' },
    { name: 'mitral', j: 0, A: MV, U: nMV, V: F.mv, l: 'cardio_valve_mitral', cav: 'LV' },
  ];
  // the cycle every 0.05 of the cardiac phase, at rest and at 0.4 of the breath
  const phases: Drive[] = [];
  for (const psi of [0, 0.4]) for (let k = 0; k < 20; k++) phases.push(cycle(k * 0.05, psi));
  const Oc = new Float64Array(3);
  const drawnChord = (D: Drive, p: V3): V3 => { displaceChordae(D, p[0], p[1], p[2], Oc); return [p[0] + Oc[0], p[1] + Oc[1], p[2] + Oc[2]]; };
  const drawn = (D: Drive, p: V3, glass: boolean): V3 => add(p, disp(D, p, glass));

  for (const v of valves) {
    const chords = chordCones(part(v.cav));
    const f = membrane(v.l);

    it(`${v.name}: the insertions stay on the closing leaflets in every phase (the space field left them 3–9 mm behind)`, () => {
      expect(chords.length).toBe(24);
      // chord points next to the lower leaflet (below half its depth, 0.05–0.6 mm off the membrane, outside
      // it) and the nearest leaflet point; the gap they open when drawn, beyond their rest distance
      const pairs: [V3, V3][] = [];
      for (const c of chords) for (const p of chordPoints(c, 0.0001)) {
        if (dot(sub(p, v.A), v.U) <= 0.5 * v.V.depth) continue;
        const d = f.d(p);
        if (d < 0.00005 || d > 0.0006) continue;
        const l = sub(p, mul(f.grad(p), d + 0.00005));
        if (f.d(l) < 0) pairs.push([p, l]);
      }
      expect(pairs.length).toBeGreaterThan(200);
      const gaps = (D: Drive, chordae: boolean) => pairs.map(([p, l]) => {
        const a = chordae ? drawnChord(D, p) : drawn(D, p, false), b = drawn(D, l, true);
        return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) - Math.hypot(p[0] - l[0], p[1] - l[1], p[2] - l[2]);
      }).sort((x, y) => x - y);
      const q = (g: number[], t: number) => g[Math.floor(t * (g.length - 1))];
      let p90 = 0, max = 0;
      for (const D of phases) {
        const g = gaps(D, true);
        p90 = Math.max(p90, q(g, 0.9)); max = Math.max(max, g[g.length - 1]);
      }
      expect(p90).toBeLessThan(0.0005);
      expect(max).toBeLessThan(0.001);
      // (as every layer, the closed valve left them behind: p50 2.6–3.7 mm in late systole)
      expect(q(gaps(cycle(0.3, 0), false), 0.5)).toBeGreaterThan(0.002);
    });

    it(`${v.name}: the moving chordae cross neither the closing leaflets nor the walls, septum or papillary muscles`, () => {
      // Every layer is drawn through the same one-to-one map after its own rest-space motion (leaflets
      // p + v, chordae p + w, the rest p), so two things meet when drawn iff they meet there. v and w are
      // radial about the valve axis and linear in avc: the order of a chord point and a leaflet face on a
      // ray can only change between avc 0 and 1 if it differs at avc 1.
      const cav = field(part(v.cav));
      const ray = (p: V3) => { const e = sub(p, v.A), h = dot(e, v.U), r = sub(e, mul(v.U, h)), rho = Math.hypot(...r); return { h, rho, n: mul(r, 1 / rho) }; };
      const at = (h: number, rho: number, n: V3): V3 => add(add(v.A, mul(v.U, h)), mul(n, rho));
      // radius on the ray whose point moves to rq under the radial map 1 − k (k non-increasing in rho)
      const preimage = (h: number, n: V3, rq: number, k: (x: V3) => number) => {
        let lo = 0, hi = 0.03;
        if (hi * (1 - k(at(h, hi, n))) <= rq) return -1;
        for (let it = 0; it < 40; it++) { const m = (lo + hi) / 2; if (m * (1 - k(at(h, m, n))) < rq) lo = m; else hi = m; }
        return (lo + hi) / 2;
      };
      let moving = 0, intoTissue = 0, intoLeaflet = 0;
      for (const c of chords) for (const p of chordPoints(c, 0.00025)) {
        const k = chordClosure(v.j, p[0], p[1], p[2]);
        if (!(k > 0)) continue;
        moving++;
        const { h, rho, n } = ray(p);
        // the path to the closed position, every 0.05 of the way (≤ 0.6 mm): blood or a chord, never tissue
        for (let s = 0.05; s <= 1.0001; s += 0.05) {
          const x = at(h, rho * (1 - s * k), n);
          if (cav.d(x) > 0.00005 && chordsD(chords, x) > 0.00005) { intoTissue++; break; }
        }
        // a leaflet point that closes onto the chord point's closed position: it was there at rest (insertions)
        if (f.d(p) >= 0) {
          const r = preimage(h, n, rho * (1 - k), (x) => avClosure(v.j, x[0], x[1], x[2], true));
          if (r > 0 && f.d(at(h, r, n)) < -0.00005) intoLeaflet++;
        }
      }
      expect(moving).toBeGreaterThan(5000);
      expect(intoTissue).toBe(0);
      expect(intoLeaflet).toBe(0);
      // and the other way: leaflet points round the chordae (0.2 mm grid) do not close into a chord
      let near = 0, intoChord = 0;
      const st = 0.0002, seen = new Set<string>();
      for (const c of chords) {
        const lo = [0, 1, 2].map((i) => Math.min(c.a[i], c.b[i]) - 0.002), hi = [0, 1, 2].map((i) => Math.max(c.a[i], c.b[i]) + 0.002);
        for (let x = lo[0]; x <= hi[0]; x += st) for (let y = lo[1]; y <= hi[1]; y += st) for (let z = lo[2]; z <= hi[2]; z += st) {
          const p: V3 = [Math.round(x / st) * st, Math.round(y / st) * st, Math.round(z / st) * st];
          const key = p.join(',');
          if (seen.has(key)) continue;
          seen.add(key);
          if (coneD(p, c) > 0.002 || f.d(p) >= 0 || chordsD(chords, p) <= 0) continue;
          const cf = avClosure(v.j, p[0], p[1], p[2], true);
          if (!(cf > 0)) continue;
          near++;
          const { h, rho, n } = ray(p);
          const r = preimage(h, n, rho * (1 - cf), (q) => chordClosure(v.j, q[0], q[1], q[2]));
          if (r > 0 && chordsD(chords, at(h, r, n)) < -0.00005) intoChord++;
        }
      }
      expect(near).toBeGreaterThan(2000);
      expect(intoChord).toBe(0);
    });
  }

  it('the shader moves only the chordae so: tendon alone has the signature, in the heart only the chordae are tendon, and no other tendon vertex is drawn where they move', () => {
    // the GLSL twin and the per-vertex choice
    expect(PHYSIO_VERT_PARS).toContain('vec3 physioChordae( vec3 p )');
    expect(PHYSIO_VERT_PARS).toContain('vec3 phMitralCh(');
    expect(PHYSIO_VERT_PARS).toContain('vec3 phTricuspidCh(');
    expect(PHYSIO_VERT_BEGIN).toContain('physioChordae( tsPhP )');
    expect(PHYSIO_VERT_BEGIN).toContain('physioDisp( tsPhP, false )');
    // the heart: tendon only on the chordae
    const tagged: string[] = [];
    const walk = (n: unknown, seen = new Set<object>()) => {
      if (!n || typeof n !== 'object' || seen.has(n)) return;
      seen.add(n);
      const o = n as Record<string, unknown>;
      if (o.t === 'tendon') tagged.push(String(o.l));
      for (const x of Object.values(o)) {
        if (Array.isArray(x)) { for (const c of x) walk(c, seen); }
        else if (x && typeof x === 'object' && !ArrayBuffer.isView(x)) walk(x, seen);
      }
    };
    walk(H);
    expect(tagged.length).toBe(48);
    expect(new Set(tagged)).toEqual(new Set(['cardio_chordae']));
    // every tissue (with the modules' own): only tendon has the signature (rough, wet, bump, pattern)
    const An = buildAnatomy(MODULES, { only: ['cardio', 'respiratory'] });
    const CHN = An.tissueChannels.length / An.tissues.length;
    const sig = (m: ArrayLike<number>, o: number) => [0, 1, 2, 3].every((i) => Math.abs(m[o + i] - CHORDAE_MAT[i]) < CHORDAE_TOL[i]);
    const tendons = An.tissues.filter((_, i) => sig([An.tissueChannels[i * CHN + 3], An.tissueChannels[i * CHN + 4], An.tissueChannels[i * CHN + 5], An.tissuePatterns[i]], 0));
    expect(tendons.map((t) => t.key)).toEqual(['tendon']);
    // the drawn organs (1 mm cells; the diaphragm's central tendon is tendon too) where the chordae move:
    // every tendon vertex there is on a chord (within a cell's diagonal: thin solids are inflated at this level, and
    // between two cords leaving one fork a few vertices span the gap)
    const chords = [...chordCones(part('LV')), ...chordCones(part('RV'))];
    let wall = 0.004;
    for (const sy of An.lumenSystems) if (sy.wall > 0) wall = Math.min(wall, sy.wall);
    const mesher = new ChunkMesher(An.tissueChannels, An.tissuePatterns, Math.max(0.0005, wall), An.hull, 1, [], false);
    const B = CHORDAE_BOX, size = 0.048;
    let tendon = 0, off = 0;
    for (let x = B[0]; x < B[3]; x += size) for (let y = B[1]; y < B[4]; y += size) for (let z = B[2]; z < B[5]; z += size) {
      const m = mesher.meshLayer(An.layers.organs.root, [x, y, z], size, 48, undefined, 0.005).mesh;
      if (!m) continue;
      for (let i = 0; i < m.vertexCount; i++) {
        if (!sig(m.mat, 4 * i)) continue;
        const p: V3 = [x + m.position[3 * i], y + m.position[3 * i + 1], z + m.position[3 * i + 2]];
        if (!(chordClosure(0, p[0], p[1], p[2]) > 0 || chordClosure(1, p[0], p[1], p[2]) > 0)) continue;
        tendon++;
        if (chordsD(chords, p) > 0.00174) off++;
      }
    }
    expect(tendon).toBeGreaterThan(300);
    expect(off).toBe(0);
  });

  it('their own share stays within BOUND_CHORDAE, the space field is not changed by them, the culling residual covers them', () => {
    let s = 11;
    const r = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
    const B = CHORDAE_BOX, drives: Drive[] = [drive({ avc: 1 }), drive({ avc: 1, cv: 1, bd: 1 }), drive({ avc: 1, br: 1, ao: 1 }), ...phases];
    const a = new Float64Array(3), b = new Float64Array(3);
    let worst = 0, still = 0, over = 0;
    for (let i = 0; i < 60000; i++) {
      const p = [B[0] + (B[3] - B[0]) * r(), B[1] + (B[4] - B[1]) * r(), B[2] + (B[5] - B[2]) * r()] as V3;
      const D = drives[i % drives.length];
      displaceChordae(D, p[0], p[1], p[2], a); displace(D, p[0], p[1], p[2], b, false);
      const e = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
      worst = Math.max(worst, e);
      if (!(chordClosure(0, ...p) > 0) && !(chordClosure(1, ...p) > 0)) { still++; expect(e).toBe(0); }
      const box = [p[0] - 0.001, p[1] - 0.001, p[2] - 0.001, p[0] + 0.001, p[1] + 0.001, p[2] + 0.001];
      if (Math.hypot(a[0], a[1], a[2]) > maxDisplacementIn(box, D)) over++;
    }
    expect(worst).toBeLessThan(BOUND_CHORDAE);
    expect(worst).toBeGreaterThan(0.01);
    expect(still).toBeGreaterThan(1000);
    expect(over).toBe(0);
    // the culling contract of a solid chunk: its tendon vertices within the residual of the centre's motion
    const chords = [...chordCones(part('LV')), ...chordCones(part('RV'))];
    let missed = 0;
    for (let i = 0; i < 40; i++) {
      const c = chords[i % chords.length], t = r(), m = add(c.a, mul(sub(c.b, c.a), t)), hw = 0.001 + 0.004 * r();
      const box = [m[0] - hw, m[1] - hw, m[2] - hw, m[0] + hw, m[1] + hw, m[2] + hw];
      const res = physioResidual(box, false);
      for (const D of phases) {
        displace(D, m[0], m[1], m[2], b, false);
        for (const p of chordPoints(c, 0.0005)) {
          if (p.some((x, k) => x < box[k] || x > box[k + 3])) continue;
          displaceChordae(D, p[0], p[1], p[2], a);
          if (Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) > res) missed++;
        }
      }
    }
    expect(missed).toBe(0);
  });
});

describe('physio: the arterial pulse follows the built aorta', () => {
  it('pulse line = AORTA_LINE from the valve to VESSELS.aorta[6] within 0.6 mm', () => {
    const line = ANCHORS.slice(A.aorta, A.aorta + F.aoN);
    expect(line[0]).toEqual(AV);
    const end = AORTA_LINE.findIndex((p) => Math.hypot(...sub(p, VESSELS.aorta[6])) < 1e-9);
    expect(end).toBeGreaterThan(0);
    const truth = AORTA_LINE.slice(0, end + 1);
    const segD = (p: V3, a: V3, b: V3) => {
      const ab = sub(b, a), t = Math.max(0, Math.min(1, dot(sub(p, a), ab) / dot(ab, ab)));
      return Math.hypot(...sub(p, add(a, mul(ab, t))));
    };
    const polyD = (p: V3, Q: V3[]) => Math.min(...Q.slice(1).map((b, i) => segD(p, Q[i], b)));
    const dense = (Q: V3[]) => Q.slice(1).flatMap((b, i) => Array.from({ length: 10 }, (_, k) => add(Q[i], mul(sub(b, Q[i]), k / 10))));
    let worst = 0;
    for (const p of dense(truth)) worst = Math.max(worst, polyD(p, line));
    for (const p of dense(line.slice(1))) worst = Math.max(worst, polyD(p, truth));
    expect(worst).toBeLessThan(0.0006);
  });
});

describe('respiratory neighbours and the micro_cilia point are current', { timeout: 60_000 }, () => {
  it('MEDIASTINAL_THIN: the vagi run inside the live nerves; the ligament is the live one', () => {
    const N = buildAnatomy([nervousModule]);
    const nerves = geometryOnly(N.footprints.find((f) => f.id === 'nervous')!.node!)!;
    const vb = buildVessels();
    const lig = ligamentumArteriosum(new Map(vb.vessels.map((v) => [v.id, v])));
    const [right, left, ligament] = MEDIASTINAL_THIN;
    expect(ligament.pts).toEqual([lig.a, lig.b]);
    expect(ligament.r).toBe(lig.r);
    for (const vagus of [right, left]) {
      let worst = -Infinity, at: V3 = [0, 0, 0];
      for (let i = 1; i < vagus.pts.length; i++) {
        const a = vagus.pts[i - 1], b = vagus.pts[i], n = Math.ceil(Math.hypot(...sub(b, a)) / 0.0005);
        for (let k = 0; k <= n; k++) {
          const p = add(a, mul(sub(b, a), k / n));
          const d = evalD(nerves, p[0], p[1], p[2]);
          if (d > worst) { worst = d; at = p; }
        }
      }
      // the axis ≥ 0.7 mm inside the 1.5 mm nerve (the old left copy ran 5–6 mm off over the arch)
      expect(worst, `at ${at.map((v) => v.toFixed(4))}`).toBeLessThan(-0.0007);
    }
  });

  it('micro_cilia sits in the right main bronchus, 20–100 µm off its mucosa, looking at it', () => {
    // (BUILTIN_POIS are the app's: mapped to S in scan mode; checked against the anatomy of that mode)
    const R = buildAnatomy([respiratoryModule], SCAN_SPACE ? { scan: SCAN_SPACE } : {});
    const airway = R.lumenSystems.find((s) => s.id === 'airway')!;
    const poi = BUILTIN_POIS.find((p) => p.id === 'micro_cilia')!;
    const pos = poi.pos as V3, look = poi.look as V3;
    const d = evalD(airway.root, pos[0], pos[1], pos[2]);
    expect(d).toBeLessThan(-0.00002);
    expect(d).toBeGreaterThan(-0.0001);
    const lid = evalInfo(airway.root, pos[0], pos[1], pos[2], { d: 0, tid: 0, lid: 0 }).lid;
    expect(R.labels[lid].key).toBe('resp_bronchus_main_r');
    // the view goes towards the wall
    expect(evalD(airway.root, look[0], look[1], look[2])).toBeGreaterThan(d);
  });
});
