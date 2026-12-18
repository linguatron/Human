/**
 * The warp node (src/sdf/restMap.ts, types.ts WarpNode): warp(ch, map)(x) = σ·ch(M(x)) for a rest map
 * M: S → P registered by id, σ = 1 / (certified sup ‖J_M‖). Checks:
 *  (1) the rest maps: Jacobian vs finite differences, certified bounds per box (‖J‖, σ_min, ‖J − I‖,
 *      displacement), toP / toS containment, M = id exactly outside the support, Newton W = M⁻¹
 *      (plain and seeded) round trips within 1e-9 m;
 *  (2) the identity map: bit for bit the unwarped tree (scalar walk and twin, info, below, bounds,
 *      batch dist / mat, the mesher's evaluator, prune / cull, meshes);
 *  (3) the synthetic map: a lower bound of the S distance (sign constant along lines sampled every
 *      ≤ 1 mm within |value|, and |value| ≤ the distance to W(surface samples));
 *  (4) the zero set is W(child's zero set) (Newton);
 *  (5) scalar == batch (BatchEvaluator, DistEvaluator: bit-identical) and walk == twin;
 *  (6) prune (sdf + tools) and cull keep values and signs (no false EMPTY / FULL), static bounds;
 *  (7) labels, tissues and fibres come from the child at M(x);
 * plus the store and worker transport, compile errors, mapNode, the mesher and the mesh transforms.
 */
import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile, type Resolver } from '../src/sdf/compile';
import { evalD, evalInfo, evalBelow } from '../src/sdf/evalScalar';
import { BatchEvaluator, CH } from '../src/sdf/evalBatch';
import { lowerBound, atLeast, cullBound } from '../src/sdf/bounds';
import { prune as prunePlain } from '../src/sdf/prune';
import { prune as pruneTools } from '../tools/lib/prune';
import { cull, EMPTY, FULL } from '../src/meshing/cull';
import { DistEvaluator } from '../src/meshing/evalDist';
import { ChunkMesher } from '../src/meshing/chunkMesher';
import { thickenTree } from '../src/meshing/thicken';
import { inflateThin } from '../src/meshing/inflate';
import { geometryOnly, materialTree } from '../src/sdf/geometry';
import { fiberAt } from '../src/sdf/fiber';
import { m3singular } from '../src/sdf/math';
import { labelIds } from '../src/quiz/survey';
import type { Box, CFiber, CNode, M3, SdfNode, V3 } from '../src/sdf/types';
import { isCPrim } from '../src/sdf/types';
import {
  IDENTITY_MAP, SYNTHETIC_HEAD, SeedTable, getRestMap, hasRestMap, makeWarp, registerRestMap, registerRestMapSpecs,
  restForward, restMapIdsOf, restMapSpecs, unregisterRestMap, warpFiberAt, warpMapOf, type RestMap, type RestMapSpec,
  type SyntheticParams,
} from '../src/sdf/restMap';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

const LABELS = ['', 'ball', 'slab', 'rod', 'cap', 'tube'];
const TISSUES = ['', 'muscle', 'bone'];
const res: Resolver = {
  tissue: (k) => Math.max(0, TISSUES.indexOf(k ?? '')),
  label: (k) => Math.max(0, LABELS.indexOf(k ?? '')),
};
const C = (n: SdfNode): CNode => compile(n, res);

// ── maps ──
/** A strong local deformation over the test scene: 5 mm shift, 7° turn, a shear bump of strain 0.12. */
const SYN: SyntheticParams = {
  c: [0.01, 0.005, 0], r0: 0.02, r1: 0.09, t: [0.004, -0.003, 0.002], axis: [0.3, 1, 0.2], angle: 0.12,
  shear: { c: [-0.04, -0.03, 0.01], r: 0.045, e: [0, 1, 0], d: [1, 0, 0], g: 0.12 },
};
/** A second, gentler map (nested warps). */
const SYN2: SyntheticParams = {
  c: [-0.02, 0.01, 0.01], r0: 0.01, r1: 0.06, t: [-0.002, 0.002, 0], axis: [1, 0, 0.5], angle: -0.06, shear: null, n: 16,
};
const specOf = (id: string, p: SyntheticParams): RestMapSpec => ({ id, type: 'synthetic', params: p as unknown as Record<string, unknown> });
registerRestMap(specOf('test-syn', SYN));
registerRestMap(specOf('test-syn2', SYN2));
registerRestMap(specOf('test-head', SYNTHETIC_HEAD));
const map = getRestMap('test-syn');
const ident = getRestMap(IDENTITY_MAP);

const Mx = (m: RestMap, p: readonly number[]): V3 => { const o = [0, 0, 0]; m.apply(p[0], p[1], p[2], o, 0); return o as V3; };
const Wp = (m: RestMap, p: readonly number[]): V3 => { const o = [0, 0, 0]; restForward(m, p, o); return o as V3; };
const dist3 = (a: readonly number[], b: readonly number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const inBox = (b: Box, p: readonly number[]) => p[0] >= b[0] && p[0] <= b[3] && p[1] >= b[1] && p[1] <= b[4] && p[2] >= b[2] && p[2] <= b[5];
const jac = (m: RestMap, p: readonly number[]): number[] => { const J = [0, 0, 0, 0, 0, 0, 0, 0, 0]; m.jacobian(p[0], p[1], p[2], [0, 0, 0], J); return J; };

// ── scenes (in P) ──
/** Primitives and hard operators only (the batch evaluators' bit-identity contract). */
const sceneHard: SdfNode = S.union(
  S.sphere([0, 0, 0], 0.03, { t: 'muscle', l: 'ball' }),
  S.box([0.035, 0.005, 0], [0.02, 0.01, 0.015], { t: 'bone', l: 'slab' }),
  S.capsule([-0.05, -0.035, 0], [-0.015, -0.045, 0.02], 0.007, { t: 'muscle', l: 'rod' }),
  S.subtract(S.sphere([-0.01, 0.035, -0.005], 0.022, { t: 'bone', l: 'cap' }), S.sphere([-0.01, 0.052, -0.005], 0.012)),
  S.inter(S.sphere([0.03, -0.04, 0.01], 0.02, { t: 'bone', l: 'cap' }), S.plane([0, 1, 0], -0.035)),
);
/** With smooth unions, an ellipsoid, an offset and a shell (scalar paths, bounds, culling). */
const sceneSoft: SdfNode = S.union(
  S.smooth(0.008,
    S.sphere([0, 0, 0], 0.03, { t: 'muscle', l: 'ball' }),
    S.box([0.035, 0.005, 0], [0.02, 0.01, 0.015], { round: 0.002, t: 'bone', l: 'slab' })),
  S.ellipsoid([-0.03, -0.035, 0.01], [0.025, 0.008, 0.012], { t: 'muscle', l: 'rod' }),
  S.offset(S.capsule([0.02, 0.04, -0.01], [0.05, 0.05, 0.01], 0.004, { t: 'bone', l: 'tube' }), 0.002),
  S.shell(S.sphere([-0.03, 0.03, 0], 0.015, { t: 'bone', l: 'cap' }), 0.002),
);
const child = C(sceneHard);
const childSoft = C(sceneSoft);
const W = C(S.warp(sceneHard, 'test-syn'));
const Wsoft = C(S.warp(sceneSoft, 'test-syn'));
/** A warp among S-space siblings, and nested warps. */
const mixed = C(S.union(
  S.warp(sceneHard, 'test-syn'),
  S.sphere([0.09, 0.06, 0], 0.012, { t: 'bone', l: 'tube' }),
  S.subtract(S.box([-0.09, 0.05, 0], [0.012, 0.012, 0.012], { t: 'muscle', l: 'slab' }), S.warp(S.sphere([-0.09, 0.06, 0], 0.008), 'test-syn2')),
));
const nested = C(S.warp(S.union(S.warp(sceneHard, 'test-syn2'), S.capsule([0.06, 0.06, 0], [0.08, 0.02, 0], 0.006, { l: 'tube' })), 'test-syn'));

/** Points on a surface (Newton steps on f from random points of a box). */
function surfacePoints(f: (x: number, y: number, z: number) => number, box: Box, n: number, seed: number): V3[] {
  const r = rng(seed);
  const out: V3[] = [];
  let tries = 0;
  while (out.length < n && tries++ < 50 * n) {
    let x = box[0] + r() * (box[3] - box[0]), y = box[1] + r() * (box[4] - box[1]), z = box[2] + r() * (box[5] - box[2]);
    let ok = false;
    for (let it = 0; it < 40; it++) {
      const d = f(x, y, z), e = 1e-6;
      if (Math.abs(d) < 1e-12) { ok = true; break; }
      const gx = (f(x + e, y, z) - f(x - e, y, z)) / (2 * e), gy = (f(x, y + e, z) - f(x, y - e, z)) / (2 * e), gz = (f(x, y, z + e) - f(x, y, z - e)) / (2 * e);
      const g2 = gx * gx + gy * gy + gz * gz;
      if (!(g2 > 1e-12)) break;
      x -= (d * gx) / g2; y -= (d * gy) / g2; z -= (d * gz) / g2;
    }
    if (ok) out.push([x, y, z]);
  }
  return out;
}

const SCENE_BOX: Box = [-0.08, -0.08, -0.06, 0.08, 0.08, 0.06];
const childD = (x: number, y: number, z: number) => evalD(child, x, y, z);
/** P surface points of the hard scene and their S images W(p). */
const surfP = surfacePoints(childD, SCENE_BOX, 4000, 1);
const surfS = surfP.map((p) => Wp(map, p));

describe('rest maps', () => {
  it('(1) Jacobian, certified bounds per box, toP / toS containment, identity outside the support', () => {
    for (const m of [map, getRestMap('test-syn2'), getRestMap('test-head')]) {
      const sup = m.support!;
      const r = rng(2);
      const pick = (b: Box): V3 => [b[0] + r() * (b[3] - b[0]), b[1] + r() * (b[4] - b[1]), b[2] + r() * (b[5] - b[2])];
      // Jacobian vs central differences
      let jerr = 0;
      for (let i = 0; i < 500; i++) {
        const x = pick(sup), J = jac(m, x), e = 1e-6;
        for (let j = 0; j < 3; j++) {
          const a = [...x], b = [...x];
          a[j] += e; b[j] -= e;
          const pa = Mx(m, a), pb = Mx(m, b);
          for (let k = 0; k < 3; k++) jerr = Math.max(jerr, Math.abs((pa[k] - pb[k]) / (2 * e) - J[3 * k + j]));
        }
      }
      expect(jerr).toBeLessThan(1e-7);
      // global bounds; exactly the identity outside the support
      const G: Box = [sup[0] - 0.02, sup[1] - 0.02, sup[2] - 0.02, sup[3] + 0.02, sup[4] + 0.02, sup[5] + 0.02];
      let Ls = 0, ss = Infinity, ds = 0, us = 0, outside = 0, notId = 0;
      for (let i = 0; i < 20000; i++) {
        const x = pick(G), J = jac(m, x), P = Mx(m, x);
        const [s0, s1] = m3singular(J as unknown as M3);
        const D = [...J]; D[0] -= 1; D[4] -= 1; D[8] -= 1;
        Ls = Math.max(Ls, s1); ss = Math.min(ss, s0); ds = Math.max(ds, m3singular(D as unknown as M3)[1]);
        us = Math.max(us, dist3(P, x));
        if (!inBox(sup, x)) { outside++; if (!(P[0] === x[0] && P[1] === x[1] && P[2] === x[2])) notId++; }
      }
      expect(outside).toBeGreaterThan(1000);
      expect(notId).toBe(0);
      expect(Ls).toBeLessThanOrEqual(m.L);
      expect(ss).toBeGreaterThanOrEqual(1 / m.Linv);
      expect(ds).toBeLessThanOrEqual(m.du);
      expect(us).toBeLessThanOrEqual(m.maxDisp);
      // the certificate is useful: σ within 20 % of the sampled one
      expect(m.L).toBeLessThan(1.2 * Ls);
      // per box: bounds, toP ⊇ M(q), toS ⊇ W(b)
      let bad = 0;
      for (let t = 0; t < 300; t++) {
        const h = 0.0005 + 0.03 * r() ** 2, c = pick(sup);
        const q: Box = [c[0] - h, c[1] - h, c[2] - h, c[0] + h, c[1] + h, c[2] + h];
        const b = m.boxBounds(q), tp = m.toP(q), ts = m.toS(q);
        for (let i = 0; i < 30; i++) {
          const x: V3 = i < 8 ? [q[(i & 1) * 3], q[1 + ((i >> 1) & 1) * 3], q[2 + ((i >> 2) & 1) * 3]] : pick(q);
          const J = jac(m, x), [s0, s1] = m3singular(J as unknown as M3);
          const D = [...J]; D[0] -= 1; D[4] -= 1; D[8] -= 1;
          if (s1 > b.L || s0 < b.smin || m3singular(D as unknown as M3)[1] > b.du) bad++;
          if (!inBox(tp, Mx(m, x))) bad++;
          if (!inBox(ts, Wp(m, x))) bad++;
        }
        // mapped boxes stay tight: the box widened by ‖J_u‖·(half diagonal), ‖J_v‖ ≤ du / smin for W
        if (tp[3] - tp[0] > 2 * h * (1 + Math.sqrt(3) * m.du) + 1e-9) bad++;
        if (ts[3] - ts[0] > 2 * h * (1 + Math.sqrt(3) * m.du * m.Linv) + 1e-9) bad++;
      }
      expect(bad).toBe(0);
      // Lipschitz both ways
      for (let i = 0; i < 5000; i++) {
        const a = pick(sup), d = 0.03 * r();
        const b: V3 = [a[0] + d * (r() - 0.5), a[1] + d * (r() - 0.5), a[2] + d * (r() - 0.5)];
        const l = dist3(a, b), pl = dist3(Mx(m, a), Mx(m, b));
        if (pl > m.L * l * (1 + 1e-12) || pl < (l / m.Linv) * (1 - 1e-12)) bad++;
      }
      expect(bad).toBe(0);
    }
    // the identity: no support, exact copies
    expect(ident.identity).toBe(true);
    expect(ident.support).toBeNull();
    const q: Box = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    expect(ident.toP(q)).toBe(q);
    expect(ident.toS(q)).toBe(q);
    expect([ident.L, ident.Linv, ident.du, ident.maxDisp]).toEqual([1, 1, 0, 0]);
  });

  it('(1) Newton inversion: round trips within 1e-9 m (plain and seeded), the identity off the support', () => {
    for (const m of [map, getRestMap('test-head')]) {
      const sup = m.support!, r = rng(3), tab = new SeedTable(m, 8);
      let worst = 0, worstSeed = 0, res = 0, fails = 0, maxIt = 0;
      for (let i = 0; i < 5000; i++) {
        const x: V3 = [sup[0] + r() * (sup[3] - sup[0]), sup[1] + r() * (sup[4] - sup[1]), sup[2] + r() * (sup[5] - sup[2])];
        const p = Mx(m, x), w = [0, 0, 0], w2 = [0, 0, 0];
        const f = restForward(m, p, w), f2 = restForward(m, p, w2, { seed: tab });
        if (!f.ok || !f2.ok) fails++;
        worst = Math.max(worst, dist3(w, x));
        worstSeed = Math.max(worstSeed, dist3(w2, x));
        res = Math.max(res, f.res, f2.res);
        maxIt = Math.max(maxIt, f.it, f2.it);
      }
      expect(fails).toBe(0);
      expect(worst).toBeLessThan(1e-9);
      expect(worstSeed).toBeLessThan(1e-9);
      expect(res).toBeLessThanOrEqual(1e-13);
      expect(maxIt).toBeLessThanOrEqual(8);
      // a guess works too; off the support W = id exactly, no iterations
      const x: V3 = [(sup[0] + sup[3]) / 2, (sup[1] + sup[4]) / 2, (sup[2] + sup[5]) / 2];
      const g = [0, 0, 0];
      expect(restForward(m, Mx(m, x), g, { seed: Mx(m, x) }).ok).toBe(true);
      expect(dist3(g, x)).toBeLessThan(1e-9);
      const far = [sup[3] + 0.01, sup[4], sup[5]], o = [0, 0, 0];
      expect(restForward(m, far, o)).toEqual({ ok: true, res: 0, it: 0 });
      expect(o).toEqual(far);
    }
  });
});

describe('warp node: identity map', () => {
  it('(2) is bit for bit the unwarped tree: scalar, info, below, bounds, batch, mesher evaluator, prune / cull, meshes', () => {
    const r = rng(4);
    const be = new BatchEvaluator(new Float32Array(3 * CH).map((_, i) => (i % 7) / 7));
    const de = new DistEvaluator();
    for (const scene of [sceneHard, sceneSoft]) {
      const plain = C(scene);
      const iw = C(S.warp(scene, IDENTITY_MAP));
      const iu = C(S.union(S.warp(scene, IDENTITY_MAP), S.sphere([0.09, 0, 0], 0.01)));
      const pu = C(S.union(scene, S.sphere([0.09, 0, 0], 0.01)));
      expect(iw.bb).toEqual(plain.bb);
      expect(Array.from(cullBound(iw))).toEqual(Array.from(cullBound(plain)));
      let bad = 0;
      // scalar: twice (walk, then the twin)
      for (let pass = 0; pass < 2; pass++) {
        for (let i = 0; i < 1500; i++) {
          const x = (r() - 0.5) * 0.2, y = (r() - 0.5) * 0.2, z = (r() - 0.5) * 0.15;
          for (const [a, b] of [[iw, plain], [iu, pu]] as [CNode, CNode][]) {
            if (!Object.is(evalD(a, x, y, z), evalD(b, x, y, z))) bad++;
            const ia = evalInfo(a, x, y, z), ib = evalInfo(b, x, y, z);
            if (!Object.is(ia.d, ib.d) || ia.tid !== ib.tid || ia.lid !== ib.lid) bad++;
            const cap = evalD(b, x, y, z) + (r() - 0.3) * 0.02;
            if (!Object.is(evalBelow(a, x, y, z, cap), evalBelow(b, x, y, z, cap))) bad++;
            if (!Object.is(lowerBound(a, x, y, z), lowerBound(b, x, y, z))) bad++;
            const T = (r() - 0.3) * 0.05;
            if (atLeast(a, x, y, z, T) !== atLeast(b, x, y, z, T)) bad++;
          }
        }
      }
      expect(bad).toBe(0);
      // batch: dist, mat (channels, tissue, fibres), the mesher's evaluator
      const N = 512;
      const X = new Float32Array(N), Y = new Float32Array(N), Z = new Float32Array(N);
      for (let i = 0; i < N; i++) { X[i] = (r() - 0.5) * 0.2; Y[i] = (r() - 0.5) * 0.2; Z[i] = (r() - 0.5) * 0.15; }
      const out = () => [new Float32Array(N), new Float32Array(N * CH), new Float32Array(N), new Float32Array(3 * N)] as const;
      const [Da, Ca, Ta, Fa] = out(), [Db, Cb, Tb, Fb] = out();
      be.mat(iu, X, Y, Z, N, Da, Ca, Ta, Fa);
      be.mat(pu, X, Y, Z, N, Db, Cb, Tb, Fb);
      expect([Da, Ca, Ta, Fa]).toEqual([Db, Cb, Tb, Fb]);
      be.dist(iu, X, Y, Z, N, Da); be.dist(pu, X, Y, Z, N, Db);
      expect(Da).toEqual(Db);
      de.dist(iu, X, Y, Z, N, Da); de.dist(pu, X, Y, Z, N, Db);
      expect(Da).toEqual(Db);
      // prune / cull: the same decisions and values (the warp at the root: below a union, compile
      // flattens the plain scene's hard union into its parent — another structure, other reductions)
      for (const reduce of [cull, prunePlain, pruneTools]) {
        for (let t = 0; t < 300; t++) {
          const h = 0.001 + 0.03 * r() ** 2, c = [(r() - 0.5) * 0.2, (r() - 0.5) * 0.2, (r() - 0.5) * 0.15];
          const q: Box = [c[0] - h, c[1] - h, c[2] - h, c[0] + h, c[1] + h, c[2] + h], m = 0.0005 + 0.01 * r();
          const a = reduce(iw, q, m), b = reduce(plain, q, m);
          if ((a === EMPTY) !== (b === EMPTY) || (a === FULL) !== (b === FULL)) { bad++; continue; }
          if (a === EMPTY || a === FULL) continue;
          for (let i = 0; i < 32; i++) { X[i] = q[0] + r() * 2 * h; Y[i] = q[1] + r() * 2 * h; Z[i] = q[2] + r() * 2 * h; }
          de.dist(a as CNode, X, Y, Z, 32, Da); de.dist(b as CNode, X, Y, Z, 32, Db);
          for (let i = 0; i < 32; i++) if (!Object.is(Da[i], Db[i])) bad++;
        }
      }
      expect(bad).toBe(0);
    }
    // the same mesh
    const ch = new Float32Array(3 * CH).fill(0.5);
    const ma = new ChunkMesher(ch, new Uint8Array(3)).meshLayer(C(S.warp(sceneSoft, IDENTITY_MAP)), [-0.08, -0.08, -0.08], 0.16, 32);
    const mb = new ChunkMesher(ch, new Uint8Array(3)).meshLayer(C(sceneSoft), [-0.08, -0.08, -0.08], 0.16, 32);
    expect(ma.mesh!.vertexCount).toBeGreaterThan(1000);
    expect(ma.mesh!.vertexCount).toBe(mb.mesh!.vertexCount);
    expect(ma.mesh!.position).toEqual(mb.mesh!.position);
    expect(ma.mesh!.normal).toEqual(mb.mesh!.normal);
  });
});

describe('warp node: synthetic map', () => {
  it('compiles to σ = 1 / L, Lip(W), and an S box holding the warped solid', () => {
    const o = W as Extract<CNode, { op: 'warp' }>;
    expect(o.op).toBe('warp');
    expect(o.map).toBe('test-syn');
    expect(o.s).toBe(1 / map.L);
    expect(o.Li).toBe(map.Linv);
    expect(o.ch).toEqual(child);
    for (const s of surfS) expect(inBox(o.bb, s)).toBe(true);
    // the cached map is not enumerable (structured clone, spreads)
    expect(Object.keys(o)).not.toContain('wm');
    expect(warpMapOf(o)).toBe(map);
    expect(restMapIdsOf(mixed)).toEqual(new Set(['test-syn', 'test-syn2']));
    expect(restMapIdsOf(nested)).toEqual(new Set(['test-syn', 'test-syn2']));
    expect(restMapIdsOf(child)).toEqual(new Set());
  });

  it('(3) is a lower bound of the S distance: sign constant within |value| (lines sampled every ≤ 1 mm), ≤ distance to W(surface)', () => {
    const r = rng(5);
    const dirs: V3[] = [];
    for (const a of [-1, 0, 1]) for (const b of [-1, 0, 1]) for (const c of [-1, 0, 1]) if (a || b || c) { const l = Math.hypot(a, b, c); dirs.push([a / l, b / l, c / l]); }
    let bad = 0, lines = 0, samples = 0, tight = 0, near = 0;
    for (let i = 0; i < 1500; i++) {
      // near the warped surface (within 3 cm), half of them within 5 mm
      const s = surfS[Math.floor(r() * surfS.length)], rad = i % 2 ? 0.005 : 0.03;
      const x: V3 = [s[0] + (r() - 0.5) * 2 * rad, s[1] + (r() - 0.5) * 2 * rad, s[2] + (r() - 0.5) * 2 * rad];
      const v = evalD(W, ...x), a = Math.abs(v);
      if (a < 1e-9) continue;
      // |v| ≤ the distance to every sampled S surface point
      let dmin = Infinity;
      for (const q of surfS) dmin = Math.min(dmin, dist3(q, x));
      if (a > dmin + 1e-12) bad++;
      if (a > 0.6 * dmin) tight++;
      if (dmin < 0.005) near++;
      // no zero crossing within |v|: along 26 + 6 random directions, steps ≤ 1 mm
      const rnd: V3[] = Array.from({ length: 6 }, () => { const d = [r() - 0.5, r() - 0.5, r() - 0.5]; const l = Math.hypot(...d); return [d[0] / l, d[1] / l, d[2] / l] as V3; });
      for (const d of [...dirs, ...rnd]) {
        lines++;
        const R = a * (1 - 1e-9), n = Math.max(1, Math.ceil(R / 0.001));
        for (let k = 1; k <= n; k++) {
          const t = (R * k) / n;
          const y = evalD(W, x[0] + t * d[0], x[1] + t * d[1], x[2] + t * d[2]);
          samples++;
          if (y !== 0 && (y < 0) !== (v < 0)) bad++;
        }
      }
    }
    expect(bad).toBe(0);
    expect(lines).toBeGreaterThan(40000);
    expect(samples).toBeGreaterThan(200000);
    expect(near).toBeGreaterThan(500);
    // not uselessly loose: most values exceed 60 % of the distance to the samples
    expect(tight).toBeGreaterThan(1000);
    // ... and σ matters: the unscaled child∘M is NOT a lower bound everywhere
    let over = 0;
    for (let i = 0; i < 3000; i++) {
      const s = surfS[Math.floor(r() * surfS.length)];
      const x: V3 = [s[0] + (r() - 0.5) * 0.04, s[1] + (r() - 0.5) * 0.04, s[2] + (r() - 0.5) * 0.04];
      const u = Math.abs(evalD(child, ...Mx(map, x)));
      let dmin = Infinity;
      for (const q of surfS) dmin = Math.min(dmin, dist3(q, x));
      if (u > dmin + 1e-6) over++;
    }
    expect(over).toBeGreaterThan(0);
  });

  it('(4) the zero set is W(child\'s zero set): Newton both ways, signs agree everywhere', () => {
    let worst = 0;
    for (let i = 0; i < surfP.length; i += 4) worst = Math.max(worst, Math.abs(evalD(W, ...surfS[i])));
    expect(worst).toBeLessThan(1e-12);
    // S surface points of the warped field map onto the child's zero set
    const sS = surfacePoints((x, y, z) => evalD(W, x, y, z), SCENE_BOX, 1000, 6);
    expect(sS.length).toBe(1000);
    let worstP = 0, rt = 0;
    for (const s of sS) {
      const p = Mx(map, s);
      worstP = Math.max(worstP, Math.abs(evalD(child, ...p)));
      rt = Math.max(rt, dist3(Wp(map, p), s));
    }
    expect(worstP).toBeLessThan(1e-11);
    expect(rt).toBeLessThan(1e-9);
    const r = rng(7);
    let signs = 0;
    for (let i = 0; i < 20000; i++) {
      const x: V3 = [(r() - 0.5) * 0.2, (r() - 0.5) * 0.2, (r() - 0.5) * 0.15];
      if (Math.sign(evalD(W, ...x)) !== Math.sign(evalD(child, ...Mx(map, x)))) signs++;
    }
    expect(signs).toBe(0);
  });

  it('(5) scalar == batch (BatchEvaluator, DistEvaluator: bit-identical); walk == twin', () => {
    const r = rng(8);
    const N = 384;
    const X = new Float32Array(N), Y = new Float32Array(N), Z = new Float32Array(N);
    const O = new Float32Array(N), O2 = new Float32Array(N), OD = new Float32Array(N), OC = new Float32Array(N * CH), OT = new Float32Array(N), OF = new Float32Array(3 * N);
    const be = new BatchEvaluator(new Float32Array(3 * CH)), de = new DistEvaluator();
    let bad = 0, checked = 0;
    for (const tree of [W, mixed, nested]) {
      for (let rep = 0; rep < 6; rep++) {
        const sp = [0.03, 0.1, 0.3][rep % 3];
        for (let i = 0; i < N; i++) {
          const s = surfS[Math.floor(r() * surfS.length)];
          X[i] = s[0] + (r() - 0.5) * sp; Y[i] = s[1] + (r() - 0.5) * sp; Z[i] = s[2] + (r() - 0.5) * sp;
        }
        be.dist(tree, X, Y, Z, N, O);
        de.dist(tree, X, Y, Z, N, O2);
        be.mat(tree, X, Y, Z, N, OD, OC, OT, OF);
        for (let i = 0; i < N; i++) {
          const v = Math.fround(evalD(tree, X[i], Y[i], Z[i]));
          if (!Object.is(O[i], v)) bad++;
          if (!Object.is(O2[i], v)) bad++;
          if (!Object.is(OD[i], v)) bad++;
          checked++;
        }
      }
    }
    expect(bad).toBe(0);
    expect(checked).toBe(3 * 6 * N);
    // walk (the first queries of a root) and twin (later ones) agree: distances, labels, tissues
    for (const tree of [C(S.warp(sceneHard, 'test-syn')), C(S.warp(sceneSoft, 'test-syn'))]) {
      const pts = surfS.slice(0, 400).map((p, i) => [p[0] + (i % 3) * 0.001, p[1] - 0.0005, p[2]] as V3);
      const first = pts.map((p) => { const f = evalInfo(tree, ...p); return [evalD(tree, ...p), f.d, f.tid, f.lid]; });
      const again = pts.map((p) => { const f = evalInfo(tree, ...p); return [evalD(tree, ...p), f.d, f.tid, f.lid]; });
      expect(again).toEqual(first);
      for (const f of first) expect(f[1]).toBe(f[0]);
    }
  });

  it('(6) prune, tools prune and cull keep values and signs; static bounds are lower bounds', () => {
    const de = new DistEvaluator();
    const reducers: [string, (n: CNode, q: Box, m: number) => CNode | 'EMPTY' | 'FULL'][] = [
      ['cull', cull], ['prune', prunePlain], ['tools prune', pruneTools],
    ];
    const r = rng(11);
    const n = 48;
    const X = new Float32Array(n), Y = new Float32Array(n), Z = new Float32Array(n), F = new Float32Array(n), V = new Float32Array(n);
    for (const tree of [mixed, nested, Wsoft]) {
      for (const [name, reduce] of reducers) {
        let bad = 0, compared = 0, empties = 0, fulls = 0;
        for (let t = 0; t < 1200; t++) {
          const h = 0.001 + 0.03 * r() ** 2;
          const c = [(r() * 2 - 1) * 0.11, (r() * 2 - 1) * 0.1, (r() * 2 - 1) * 0.06];
          const box: Box = [c[0] - h, c[1] - h, c[2] - h, c[0] + h, c[1] + h, c[2] + h];
          const m = 0.0005 + 0.01 * r();
          const p = reduce(tree, box, m);
          for (let i = 0; i < n; i++) { X[i] = box[0] + r() * 2 * h; Y[i] = box[1] + r() * 2 * h; Z[i] = box[2] + r() * 2 * h; }
          de.dist(tree, X, Y, Z, n, F);
          const empty = p === EMPTY, full = p === FULL;
          if (empty) empties++;
          if (full) fulls++;
          if (!empty && !full) de.dist(p as CNode, X, Y, Z, n, V);
          for (let i = 0; i < n; i++) {
            const f = F[i], v = empty ? Infinity : full ? -Infinity : V[i];
            if (Math.abs(f) < 1e-7) continue;
            if ((v < 0) !== (f < 0)) bad++;
            if (Math.abs(f) < 0.75 * m) {
              compared++;
              if (Math.abs(v - f) > 1e-6 + 1e-5 * Math.abs(f)) bad++;
            }
          }
        }
        expect({ name, bad }).toEqual({ name, bad: 0 });
        expect(compared).toBeGreaterThan(1000);
        expect(empties).toBeGreaterThan(150);
        if (tree !== nested) expect(fulls + empties).toBeGreaterThan(200);
      }
    }
    // static bounds, atLeast and evalBelow
    let bad = 0, bounded = 0;
    for (const tree of [W, Wsoft, mixed, nested]) {
      for (let i = 0; i < 4000; i++) {
        const x = (r() - 0.5) * 0.4, y = (r() - 0.5) * 0.4, z = (r() - 0.5) * 0.3;
        const v = evalD(tree, x, y, z), lb = lowerBound(tree, x, y, z);
        // (the bounds and the primitives round differently: an S-space box's term can exceed its own
        // value by an ulp — also without any warp — so allow rounding, not more)
        if (lb > v + 1e-15 + 1e-12 * Math.abs(v)) bad++;
        if (lb > -Infinity) bounded++;
        const T = v + (r() - 0.5) * 0.02;
        if (atLeast(tree, x, y, z, T) && !(v >= T)) bad++;
        const cap = v + (r() - 0.3) * 0.01, b = evalBelow(tree, x, y, z, cap);
        if (v < cap ? !Object.is(b, v) : !(b >= cap - 1e-9)) bad++;
      }
    }
    expect(bad).toBe(0);
    expect(bounded).toBeGreaterThan(4000);
  });

  it('(7) labels, tissues and fibres come from the child at M(x)', () => {
    const r = rng(12);
    let bad = 0;
    for (let i = 0; i < 4000; i++) {
      const s = surfS[Math.floor(r() * surfS.length)];
      const x: V3 = [s[0] + (r() - 0.5) * 0.01, s[1] + (r() - 0.5) * 0.01, s[2] + (r() - 0.5) * 0.01];
      for (const [tree, ch] of [[W, child], [Wsoft, childSoft]] as const) {
        const a = evalInfo(tree, ...x), b = evalInfo(ch, ...Mx(map, x));
        if (a.lid !== b.lid || a.tid !== b.tid || a.d !== (tree as { s: number }).s * b.d) bad++;
      }
    }
    expect(bad).toBe(0);
    expect(labelIds(W)).toEqual(labelIds(child));
    expect(labelIds(mixed)).toEqual(new Set([1, 2, 3, 4, 5]));
    // batch materials: the child's at the (double precision) P points
    const fib = S.union(
      S.fiber(S.capsule([-0.03, -0.01, 0], [0.03, 0.01, 0.005], 0.012, { t: 'muscle', l: 'rod' }), 'axis'),
      S.fiber(S.sphere([0.0, 0.03, 0.0], 0.015, { t: 'bone', l: 'ball' }), [0, 0, 1]),
    );
    // (the warp's own child: every compile registers its own fibre records)
    const fw = C(S.warp(fib, 'test-syn')), fc = (fw as { ch: CNode }).ch;
    const N = 256, chs = new Float32Array(3 * CH).map((_, i) => (i * 37 % 11) / 11);
    const X = new Float32Array(N), Y = new Float32Array(N), Z = new Float32Array(N);
    const PX = new Float64Array(N), PY = new Float64Array(N), PZ = new Float64Array(N);
    for (let i = 0; i < N; i++) { X[i] = (r() - 0.5) * 0.08; Y[i] = (r() - 0.5) * 0.06; Z[i] = (r() - 0.5) * 0.04; }
    map.applyBatch(X, Y, Z, N, PX, PY, PZ);
    const D1 = new Float32Array(N), C1 = new Float32Array(N * CH), T1 = new Float32Array(N), F1 = new Float32Array(3 * N);
    const D2 = new Float64Array(N), C2 = new Float32Array(N * CH), T2 = new Float32Array(N), F2 = new Float32Array(3 * N);
    new BatchEvaluator(chs).mat(fw, X, Y, Z, N, D1, C1, T1, F1);
    new BatchEvaluator(chs, true).mat(fc, PX, PY, PZ, N, D2, C2, T2, F2);
    const s = (fw as { s: number }).s;
    expect(C1).toEqual(C2);
    expect(T1).toEqual(T2);
    expect(F1.subarray(0, 2 * N)).toEqual(F2.subarray(0, 2 * N));
    let gaps = 0;
    for (let i = 0; i < N; i++) {
      expect(D1[i]).toBe(Math.fround(s * D2[i]));
      const g = F2[2 * N + i];
      if (g !== 1e9) { gaps++; expect(F1[2 * N + i]).toBe(Math.fround(s * g)); }
    }
    expect(gaps).toBeGreaterThan(10);
    // both records win somewhere
    const ids = (fc as { ch: CNode[] }).ch.map((c) => (c.fs as CFiber)[1]);
    expect(new Set(Array.from(F1.subarray(0, N)))).toEqual(new Set(ids));
    // directions: d_S ∝ J⁻¹·d_P (the push-forward by W), identity = fiberAt
    const rec = (fc as { ch: CNode[] }).ch[0].fs as CFiber;
    const out = [0, 0, 0], ref = [0, 0, 0];
    for (let i = 0; i < 500; i++) {
      const x: V3 = [(r() - 0.5) * 0.06, (r() - 0.5) * 0.04, (r() - 0.5) * 0.02];
      const nx = r() - 0.5, ny = r() - 0.5, nz = r() - 0.5;
      expect(warpFiberAt(ident, rec, ...x, nx, ny, nz, out)).toBe(fiberAt(rec, ...x, nx, ny, nz, ref));
      expect(out).toEqual(ref);
      expect(warpFiberAt(map, rec, ...x, nx, ny, nz, out)).toBe(true);
      const J = jac(map, x), p = Mx(map, x);
      fiberAt(rec, ...p, 0, 0, 0, ref);
      const Jd = [0, 1, 2].map((k) => J[3 * k] * out[0] + J[3 * k + 1] * out[1] + J[3 * k + 2] * out[2]);
      const l = Math.hypot(Jd[0], Jd[1], Jd[2]);
      expect(Math.hypot(out[0], out[1], out[2])).toBeCloseTo(1, 12);
      expect((Jd[0] * ref[0] + Jd[1] * ref[1] + Jd[2] * ref[2]) / l).toBeGreaterThan(1 - 1e-12);
    }
  });
});

describe('warp node: store, transport, meshing', () => {
  it('maps travel to workers as specs once; trees resolve them by id; errors name the map', () => {
    // (the scan test mode registers its own map 'scan' too)
    const specs = restMapSpecs().filter((s) => s.id.startsWith('test-'));
    expect(specs.map((s) => s.id).sort()).toEqual(['test-head', 'test-syn', 'test-syn2']);
    expect(restMapSpecs(['test-syn'])).toEqual([map.spec]);
    // idempotent registration (a worker that shares the store), the same instance back
    const cloned = structuredClone(specs);
    registerRestMapSpecs(cloned);
    expect(getRestMap('test-syn')).toBe(map);
    expect(registerRestMap(structuredClone(map.spec))).toBe(map);
    expect(() => registerRestMap(specOf('test-syn', { ...SYN, angle: 0.1 }))).toThrow(/different definition/);
    expect(() => registerRestMap({ id: 'x', type: 'fitted-v9' })).toThrow(/unknown type/);
    expect(() => getRestMap('nope')).toThrow(/not registered/);
    expect(() => C(S.warp(sceneHard, 'nope'))).toThrow(/'nope'/);
    expect(() => registerRestMap(specOf('bad', { ...SYN, r0: 0.1, r1: 0.05 }))).toThrow(/r0 < r1/);
    // a structured-cloned tree (no cached map) evaluates the same; so does one after re-registration
    const tree = structuredClone(mixed);
    const r = rng(13);
    const pts = Array.from({ length: 300 }, () => [(r() - 0.5) * 0.2, (r() - 0.5) * 0.2, (r() - 0.5) * 0.1] as V3);
    const vals = pts.map((p) => evalD(mixed, ...p));
    expect(pts.map((p) => evalD(tree, ...p))).toEqual(vals);
    unregisterRestMap('test-syn2');
    expect(hasRestMap('test-syn2')).toBe(false);
    expect(() => evalD(structuredClone(mixed), -0.09, 0.06, 0)).toThrow(/test-syn2/);
    registerRestMapSpecs(cloned);
    expect(pts.map((p) => evalD(structuredClone(mixed), ...p))).toEqual(vals);
    expect(unregisterRestMap(IDENTITY_MAP)).toBe(false);
    // authoring: placement transforms cannot see through a warp
    expect(() => S.mapNode(S.warp(sceneHard, 'test-syn'), (p) => p, (m) => m)).toThrow(/warp/);
    expect(() => S.mirrorX(S.union(S.sphere([0, 0, 0], 1), S.warp(sceneHard, 'test-syn')))).toThrow(/warp/);
    // makeWarp builds the same node as compile
    const mw = makeWarp(child, map);
    expect(mw).toEqual(W);
  });

  it('meshes a warped tree on the warped surface; thicken / inflate / geometry passes see through the warp', () => {
    const ch = new Float32Array(3 * CH).fill(0.5);
    const mesher = new ChunkMesher(ch, new Uint8Array(3));
    const res = 40, size = 0.16, cell = size / res;
    const m = mesher.meshLayer(Wsoft, [-0.08, -0.08, -0.08], size, res);
    expect(m.mesh).not.toBeNull();
    const mesh = m.mesh!;
    expect(mesh.vertexCount).toBeGreaterThan(1000);
    let worst = 0, off = 0;
    for (let v = 0; v < mesh.vertexCount; v++) {
      const p = [0, 1, 2].map((a) => -0.08 + mesh.position[3 * v + a]);
      const e = Math.abs(evalD(Wsoft, p[0], p[1], p[2]));
      worst = Math.max(worst, e);
      if (e > 0.1 * cell) off++;
    }
    expect(worst).toBeLessThan(0.6 * cell);
    expect(off / mesh.vertexCount).toBeLessThan(0.05);
    // far from the surface: empty without evaluating the child everywhere
    expect(mesher.meshLayer(Wsoft, [0.3, 0.3, 0.3], 0.05, 16).empty).toBe(true);
    // the geometry / material passes keep the warp (and its map)
    const g = geometryOnly(Wsoft)!, mt = materialTree(Wsoft)!;
    expect((g as { op: string }).op).toBe('warp');
    expect((mt as { op: string }).op).toBe('warp');
    // thicken / inflate below a warp: the same length in P (topology aids only; R/σ drew thin vessels and
    // walls of the fitted scan map up to three cells thick — inflate.ts)
    const thin = C(S.warp(S.union(S.capsule([-0.02, 0, 0], [0.02, 0, 0], 0.0005), S.sphere([0.04, 0, 0], 0.01)), 'test-syn'));
    const inf = inflateThin(thin, 0.002) as Extract<CNode, { op: 'warp' }>;
    expect(inf.op).toBe('warp');
    expect(inf).not.toBe(thin);
    const cap = (inf.ch as { ch: CNode[] }).ch.find((c) => isCPrim(c) && c.k === 'capsule') as { r: number };
    expect(cap.r).toBeCloseTo(0.002, 12);
    for (const p of [[0, 0, 0], [0.01, 0.001, 0]] as V3[]) expect(evalD(inf, ...p)).toBeLessThanOrEqual(evalD(thin, ...p));
    const hollow = C(S.warp(S.subtract(S.sphere([0, 0, 0], 0.03), S.sphere([0, 0, 0], 0.0295)), 'test-syn'));
    const th = thickenTree(hollow, 0.002) as Extract<CNode, { op: 'warp' }>;
    expect(th.op).toBe('warp');
    expect((th.ch as { T?: number }).T).toBeCloseTo(0.002, 12);
    expect(thickenTree(hollow, 0)).toBe(hollow);
  });

  it('changes nothing without warps: only the built-in identity map, no map ids in plain trees', () => {
    expect(hasRestMap(IDENTITY_MAP)).toBe(true);
    expect(restMapSpecs().some((s) => s.id === IDENTITY_MAP)).toBe(false);
    const plain = C(sceneSoft);
    expect(restMapIdsOf(plain).size).toBe(0);
    expect(JSON.stringify(plain)).not.toContain('warp');
  });
});
