/**
 * Muscle-fibre directions (sdf/fiber.ts, build.ts fiber()): authoring → compiled leaf records →
 * mesher attribute (aFiber = record id of the winning leaf) → renderer table (render/fiberTable.ts)
 * and fibre coordinates (fiberCoords: the shader's reference).
 */
import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import { prune } from '../src/sdf/prune';
import { geometryOnly, materialTree } from '../src/sdf/geometry';
import { BatchEvaluator, CH } from '../src/sdf/evalBatch';
import { cull } from '../src/meshing/cull';
import { ChunkMesher, FIBER_BLEND, FIBER_PATTERN, encodeFiberPair, newTiming, type ChunkMeshData } from '../src/meshing/chunkMesher';
import { PATTERNS, TISSUES } from '../src/anatomy/tissues';
import { ChunkMesh } from '../src/meshing/chunkMesh';
import { transferables, type MeshResponse } from '../src/meshing/protocol';
import { fiberAt, fiberCoords, fiberRegistry, FIBER_LEN, leafAxisFiber } from '../src/sdf/fiber';
import { TISSUE_FIBERS } from '../src/sdf/tissueFibers';
import { fiberTableData, nativeProvokingVertex } from '../src/render/fiberTable';
import { TissueMaterials } from '../src/render/materials';
import type { Anatomy } from '../src/anatomy/registry';
import { FIB_TABLE_W, FIB_STRETCH, TISSUE_FRAG_PARS, TISSUE_FRAG_NORMAL, TISSUE_VERT_PARS, TISSUE_VERT_MAIN } from '../src/render/tissueShader';
import type { CFiber, CNode, CPrim, SdfNode, V3 } from '../src/sdf/types';
import { FIBER_DIR, FIBER_FAN, FIBER_RING, isCPrim } from '../src/sdf/types';

const TIS = ['default', 'muscle', 'bone', 'myocardium', 'diaphragm'];
const resolver = { tissue: (k?: string) => Math.max(0, TIS.indexOf(k ?? 'default')), label: () => 0 };
const C = (n: SdfNode, defaults?: Record<string, never>): CNode => compile(n, resolver, defaults ? { fiberDefaults: defaults } : {});

function leaves(n: CNode, out: CPrim[] = []): CPrim[] {
  if (isCPrim(n)) { out.push(n); return out; }
  const o = n as { ch?: CNode | CNode[]; a?: CNode; b?: CNode };
  if (o.ch) for (const c of Array.isArray(o.ch) ? o.ch : [o.ch]) leaves(c, out);
  if (o.a) leaves(o.a, out);
  if (o.b) leaves(o.b, out);
  return out;
}
const unitv = (v: number[]): V3 => { const l = Math.hypot(v[0], v[1], v[2]); return [v[0] / l, v[1] / l, v[2] / l]; };
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
/** Record ids of a vertex: [lo, hi, weight of hi] (aFiber, encodeFiberPair). */
const fibOf = (m: ChunkMeshData, v: number): [number, number, number] => {
  const lo = m.fiber[v * 4] + 256 * m.fiber[v * 4 + 1];
  return [lo, lo + m.fiber[v * 4 + 2], m.fiber[v * 4 + 3] / 255];
};
/** The dominant record of a vertex. */
const domOf = (m: ChunkMeshData, v: number): number => { const [lo, hi, w] = fibOf(m, v); return w > 0.5 ? hi : lo; };
const dirOf = (f: CFiber, p: number[], n: number[] = [0, 0, 0]): V3 => {
  const o = [0, 0, 0];
  expect(fiberAt(f, p[0], p[1], p[2], n[0], n[1], n[2], o)).toBe(true);
  return o as V3;
};

describe('authoring and compile', () => {
  it('fiber() is metadata: same shape, tissue and label; every leaf below gets the shared record', () => {
    const body = S.smooth(0.004, S.capsule([0, 0, 0], [0, 0.1, 0.05], 0.01), S.sphere([0, 0.1, 0.05], 0.015), S.ellipsoid([0.02, 0.05, 0.02], [0.01, 0.02, 0.01]));
    const plain = C(S.tag(body, 'muscle'));
    const tagged = C(S.fiber(S.tag(body, 'muscle'), 'axis'));
    const lp = leaves(plain), lt = leaves(tagged);
    expect(lt.length).toBe(lp.length);
    for (let i = 0; i < lt.length; i++) {
      const { fb, ...rest } = lt[i];
      expect(rest).toEqual(lp[i]);
      expect(fb).toBe(lt[0].fb); // one record object for the subtree
    }
    // 'axis' = the first leaf's axis (the capsule): direction a → b, origin its midpoint
    const f = lt[0].fb!;
    expect(f.length).toBe(FIBER_LEN);
    expect(f[0]).toBe(FIBER_DIR);
    const d = unitv([0, 0.1, 0.05]);
    for (let i = 0; i < 3; i++) expect(f[5 + i]).toBeCloseTo(d[i], 12);
    expect([f[2], f[3], f[4]]).toEqual([0, 0.05, 0.025]);
    // registered under its id
    expect(fiberRegistry()[f[1] - 1]).toBe(f);
  });

  it('innermost fiber() wins; untagged leaves have none; "each" gives every leaf its own axis', () => {
    const a = S.capsule([0, 0, 0], [0.1, 0, 0], 0.01), b = S.capsule([0, 0, 0], [0, 0.1, 0], 0.01), c = S.sphere([0, 0, 0], 0.02);
    const t = C(S.union(S.fiber(S.union(a, S.fiber(b, [0, 0, 1])), [1, 1, 0]), c));
    const [la, lb, lc] = leaves(t);
    expect([la.fb![5], la.fb![6], la.fb![7]].map((x) => +x.toFixed(6))).toEqual([0.707107, 0.707107, 0]);
    expect([lb.fb![5], lb.fb![6], lb.fb![7]]).toEqual([0, 0, 1]);
    expect(lc.fb).toBeUndefined();
    // crossing leaves fit no common field: every leaf its own axis
    const ax = S.capsule([-0.05, 0, 0], [0.05, 0, 0], 0.01), by = S.capsule([0, -0.05, 0], [0, 0.05, 0], 0.01);
    const e = leaves(C(S.fiber(S.union(ax, by, c), 'each')));
    expect(e[0].fb![5]).toBeCloseTo(1, 12);
    expect(e[1].fb![6]).toBeCloseTo(1, 12);
    expect(e[0].fb).not.toBe(e[1].fb);
    expect(e[2].fb).toBeUndefined(); // a sphere has no axis
    // 'axis' without any axis leaf keeps the enclosing direction
    const k = leaves(C(S.fiber(S.union(S.fiber(c, 'axis'), a), [0, 1, 0])));
    expect(k[0].fb![6]).toBe(1);
  });

  it('"each" over the rays of a sheet fits one field: a fan where they converge, a direction where parallel', () => {
    // rays from an origin line converging on an insertion point (a fan-shaped sheet)
    const ins: V3 = [0.2, 1.4, 0.05];
    const rays = [0, 1, 2, 3, 4].map((i) => {
      const o: V3 = [0.05, 1.25 + i * 0.04, 0.08];
      const e: V3 = [o[0] + (ins[0] - o[0]) * 0.8, o[1] + (ins[1] - o[1]) * 0.8, o[2] + (ins[2] - o[2]) * 0.8];
      return S.tube([o, [(o[0] + e[0]) / 2, (o[1] + e[1]) / 2 + 0.002, (o[2] + e[2]) / 2], e], 0.01);
    });
    const ls = leaves(C(S.fiber(S.smooth(0.01, ...rays), 'each')));
    const f = ls[0].fb!;
    for (const l of ls) expect(l.fb).toBe(f);
    expect(f[0]).toBe(FIBER_FAN);
    expect(Math.hypot(f[2] - ins[0], f[3] - ins[1], f[4] - ins[2])).toBeLessThan(0.01);
    // near-parallel straps → one direction
    const par = leaves(C(S.fiber(S.union(...[0, 1, 2].map((i) => S.capsule([i * 0.02, 0, 0], [i * 0.022, 0.1, 0.004 * i], 0.008))), 'each')));
    expect(par[0].fb![0]).toBe(FIBER_DIR);
    expect(par[1].fb).toBe(par[0].fb);
  });

  it('primitive axes: ellipsoid / box longest axis (rotated frames), torus and arc rings, tube arc or chord', () => {
    const m = S.box([0, 0, 0], [0.01, 0.03, 0.005], { m: [0, 1, 0, -1, 0, 0, 0, 0, 1] }); // local y = world −x
    const f = leafAxisFiber(m)!;
    expect(Math.abs(f[5])).toBeCloseTo(1, 12);
    expect(leafAxisFiber(S.ellipsoid([0, 0, 0], [0.01, 0.01, 0.01]))).toBeNull();
    const e = leafAxisFiber(S.ellipsoid([0, 0, 0], [0.01, 0.01, 0.04]))!;
    expect(e[7]).toBeCloseTo(1, 12);
    const t = leafAxisFiber(S.torus([0.1, 0, 0], 0.02, 0.003, { axis: [0, 0, 1] }))!;
    expect(t[0]).toBe(FIBER_RING);
    expect(Math.abs(t[7])).toBeCloseTo(1, 12);
    expect(t[8]).toBe(0.02);
    // a tube along a quarter circle → the ring of that circle; a straight tube → its chord
    const R = 0.05, arcPts: V3[] = [];
    for (let i = 0; i <= 12; i++) { const a = (i / 12) * Math.PI / 2; arcPts.push([R * Math.cos(a), R * Math.sin(a), 0.01]); }
    const q = leafAxisFiber(S.tube(arcPts, 0.004))!;
    expect(q[0]).toBe(FIBER_RING);
    expect(q[2]).toBeCloseTo(0, 6); expect(q[3]).toBeCloseTo(0, 6); expect(q[4]).toBeCloseTo(0.01, 6);
    expect(q[8]).toBeCloseTo(R, 6);
    expect(Math.abs(q[7])).toBeCloseTo(1, 9);
    const s = leafAxisFiber(S.tube([[0, 0, 0], [0.01, 0.02, 0], [0.02, 0.04, 0]], 0.003))!;
    expect(s[0]).toBe(FIBER_DIR);
    // an S-curve → chord
    const sc = leafAxisFiber(S.tube([[0, 0, 0], [0.02, 0.02, 0], [0.04, 0, 0], [0.06, -0.02, 0], [0.08, 0, 0]], 0.003))!;
    expect(sc[0]).toBe(FIBER_DIR);
    expect(sc[5]).toBeCloseTo(1, 9);
  });

  it('fans and rings take what they leave open from the subtree bounds', () => {
    const sheet = S.box([0.1, 0, 0], [0.04, 0.03, 0.004]);
    const fan = leaves(C(S.fiber(sheet, S.fan([0, 0, 0]))))[0].fb!;
    expect(fan[0]).toBe(FIBER_FAN);
    expect([fan[5], fan[6], fan[7]]).toEqual([1, 0, 0]); // pole towards the box centre
    expect(fan[8]).toBeCloseTo(0.1, 12); // r0 = distance to it
    expect(dot([fan[5], fan[6], fan[7]], [fan[9], fan[10], fan[11]])).toBeCloseTo(0, 12);
    const fixed = leaves(C(S.fiber(sheet, S.fan([0, 0, 0], { axis: [0, 2, 0], radius: 0.3 }))))[0].fb!;
    expect([fixed[5], fixed[6], fixed[7], fixed[8]]).toEqual([0, 1, 0, 0.3]);
    const ring = leaves(C(S.fiber(S.box([0, 0, 0], [0.03, 0.02, 0.005]), S.ring([0, 0, 0], [0, 0, 1]))))[0].fb!;
    expect(ring[8]).toBeCloseTo(0.7 * Math.hypot(0.03, 0.02), 12);
  });

  it('tissue defaults (myocardium helix, papillary muscles along their axis, diaphragm fan); {} disables', () => {
    const heart = leaves(C(S.union(S.sphere([0.02, 1.24, 0.05], 0.03, { t: 'myocardium' }),
      S.cone([0.03, 1.22, 0.06], [0.035, 1.23, 0.065], 0.004, 0.003, { t: 'myocardium', l: 'cardio_papillary' }),
      S.sphere([0, 1.2, 0.04], 0.05, { t: 'diaphragm' }), S.sphere([0, 0, 0], 0.01, { t: 'muscle' }))));
    expect(heart[0].fb![0]).toBe(FIBER_RING);
    expect(heart[0].fb![10]).toBeCloseTo(-Math.sin(Math.PI / 3), 9); // tilt −60° (subepicardial)
    expect(heart[0].fb![12]).toBeCloseTo(Math.sin(Math.PI / 3), 9); // +60° inside
    expect(heart[1].fb![0]).toBe(FIBER_DIR);
    expect(heart[2].fb![0]).toBe(FIBER_FAN);
    expect(heart[3].fb).toBeUndefined();
    expect(typeof TISSUE_FIBERS.myocardium).toBe('function');
    for (const l of leaves(C(S.sphere([0, 0, 0], 0.01, { t: 'myocardium' }), {}))) expect(l.fb).toBeUndefined();
    // one record per spec per compile, shared by its leaves
    const two = leaves(C(S.union(S.sphere([0, 0, 0], 0.01, { t: 'diaphragm' }), S.sphere([0.1, 0, 0], 0.01, { t: 'diaphragm' }))));
    expect(two[0].fb).toBe(two[1].fb);
  });

  it('mirrorX / bilateral / translate transform the spec (a mirrored helix flips its tilt)', () => {
    const a = S.capsule([0.05, 0, 0], [0.1, 0.05, 0], 0.01);
    const L = S.union(S.fiber(a, [1, 1, 0]), S.fiber(S.translate(a, [0, 0, 0.2]), S.fan([0.05, 0, 0])),
      S.fiber(S.sphere([0.1, 0, 0], 0.01), S.ring([0.1, 0, 0], [0, 0, 1], { tilt: 0.4, tiltIn: -0.2 })));
    const both = leaves(C(S.bilateral(L)));
    const [d, fa, r, dm, fm, rm] = both.map((l) => l.fb!);
    expect([dm[5], dm[6], dm[7]].map((x) => +x.toFixed(9))).toEqual([-d[5], d[6], d[7]].map((x) => +x.toFixed(9)));
    expect([fm[2], fm[3], fm[4]]).toEqual([-fa[2], fa[3], fa[4]]);
    expect(rm[2]).toBe(-0.1);
    expect(rm[10]).toBeCloseTo(-r[10], 12);
    expect(rm[12]).toBeCloseTo(-r[12], 12);
    // translate moves points, keeps directions
    const tr = leaves(C(S.translate(S.fiber(a, S.fan([0, 0, 0])), [0, 1, 0])))[0].fb!;
    expect([tr[2], tr[3], tr[4]]).toEqual([0, 1, 0]);
  });
});

describe('metadata survives every tree rewrite', () => {
  const sheet = S.fiber(S.tag(S.smooth(0.003, ...Array.from({ length: 9 }, (_, i) => S.capsule([i * 0.01, 0, 0], [i * 0.01 + 0.02, 0.03, 0], 0.004))), 'muscle'), [1, 1.5, 0]);
  const clip = S.plane([0, 0, 1], 0.002, { t: 'default' });
  const tree = C(S.union(S.inter(sheet, clip), S.labelOnly(S.tag(S.offset(S.capsule([0, 0, 0], [0.02, 0.03, 0], 0.004), 5e-5), undefined, 'region')),
    S.sphere([0.2, 0, 0], 0.01)));
  const rec = leaves(tree).find((l) => l.fb)!.fb!;
  const fibs = (n: CNode | string): Set<CFiber | undefined> => new Set(typeof n === 'string' ? [] : leaves(n).map((l) => l.fb));

  it('prune, cull, geometryOnly, materialTree, structured clone', () => {
    const box: [number, number, number, number, number, number] = [0.02, 0, -0.01, 0.05, 0.03, 0.01];
    for (const t of [prune(tree, box, 0.002), cull(tree, box, 0.002), geometryOnly(tree)!, materialTree(tree)!]) {
      expect(typeof t).not.toBe('string');
      const s = fibs(t as CNode);
      expect(s.has(rec)).toBe(true);
    }
    const cl = structuredClone(tree);
    const lf = leaves(cl).filter((l) => l.fb);
    expect(lf.length).toBe(leaves(tree).filter((l) => l.fb).length);
    expect(lf[0].fb).toEqual(rec);
  });
});

describe('material pass: id of the winning leaf (BatchEvaluator.mat)', () => {
  const channels = new Float32Array(TIS.length * CH).fill(0.5);
  const muscleA = S.fiber(S.capsule([-0.03, 0, 0], [0.03, 0, 0], 0.01, { t: 'muscle' }), [1, 0, 0]);
  const muscleB = S.fiber(S.capsule([0.02, -0.03, 0], [0.02, 0.03, 0], 0.01, { t: 'muscle' }), [0, 1, 0]);
  const pts: V3[] = [[-0.03, 0.011, 0], [0.025, 0.031, 0], [0, 0, 0.0095], [0.02, 0.025, 0], [-0.02, 0, 0.012]];
  const run = (n: CNode, withF = true) => {
    const k = pts.length, X = new Float32Array(k), Y = new Float32Array(k), Z = new Float32Array(k);
    pts.forEach((p, i) => { X[i] = p[0]; Y[i] = p[1]; Z[i] = p[2]; });
    const D = new Float32Array(k), Cc = new Float32Array(k * CH), T = new Float32Array(k), F = new Float32Array(3 * k);
    const be = new BatchEvaluator(channels);
    be.mat(n, X, Y, Z, k, D, Cc, T, withF ? F : undefined);
    return { F: Array.from(F.subarray(0, k)), F2: Array.from(F.subarray(k, 2 * k)), G: Array.from(F.subarray(2 * k)), D: Array.from(D), evals: be.primEvals };
  };

  it('union: the nearer muscle wins; no extra evaluations, same distances', () => {
    const t = C(S.smooth(0.004, muscleA, muscleB));
    const [la, lb] = leaves(t);
    const r = run(t);
    expect(r.F).toEqual([la.fb![1], lb.fb![1], la.fb![1], lb.fb![1], la.fb![1]]);
    const r0 = run(t, false);
    expect(r.evals).toBe(r0.evals);
    expect(r.D).toEqual(r0.D);
  });

  it('a clipping surface without fibres shows those of what it clips (intersection, subtraction)', () => {
    // the plane z < 0.005 clips muscle A; the surface at z = 0.005 belongs to the plane
    const t = C(S.inter(muscleA, S.plane([0, 0, 1], 0.005, { t: 'muscle' })));
    expect(run(t).F[2]).toBe(leaves(t)[0].fb![1]);
    const s = C(S.subtract(muscleA, S.sphere([0, 0, 0.02], 0.0105, { t: 'bone' })));
    expect(run(s).F[2]).toBe(leaves(s)[0].fb![1]);
    // a clip with fibres of its own keeps them
    const k = C(S.inter(muscleA, S.fiber(S.plane([0, 0, 1], 0.005, { t: 'muscle' }), [0, 0, 1])));
    expect(run(k).F[2]).toBe(leaves(k)[1].fb![1]);
    // a union never borrows: a fibreless solid winning a union has none
    const u = C(S.union(S.sphere([-0.02, 0, 0.012], 0.004, { t: 'bone' }), muscleA));
    expect(run(u).F[4]).toBe(0);
    expect(run(u).F[0]).toBe(leaves(u)[1].fb![1]);
  });
});

describe('mesher: aFiber attribute', () => {
  // red channel = tissue index / 10 (tells muscle from bone at the vertices)
  const channels = new Float32Array(TIS.length * CH).fill(0.5);
  TIS.forEach((_, i) => { channels[i * CH] = i / 10; });
  const patterns = new Uint8Array(TIS.length).fill(4);
  patterns[TIS.indexOf('bone')] = 3;
  const muscle = S.fiber(S.tag(S.smooth(0.003, S.capsule([-0.03, 0, 0], [0.03, 0.01, 0], 0.012), S.ellipsoid([0, -0.01, 0], [0.02, 0.01, 0.01])), 'muscle'), S.fan([0.06, 0.02, 0]));
  const bone = S.capsule([0, -0.03, 0], [0, 0.03, 0.03], 0.006, { t: 'bone' });

  it('carries the record id of the winning leaf per vertex (0 elsewhere), at no extra evaluation', () => {
    const tagged = C(S.union(muscle, bone));
    const plain = C(S.union(S.tag(S.smooth(0.003, S.capsule([-0.03, 0, 0], [0.03, 0.01, 0], 0.012), S.ellipsoid([0, -0.01, 0], [0.02, 0.01, 0.01])), 'muscle'), bone));
    const id = leaves(tagged)[0].fb![1];
    const min: V3 = [-0.05, -0.05, -0.05];
    const t1 = newTiming(), t0 = newTiming();
    const m = new ChunkMesher(channels, patterns).meshLayer(tagged, min, 0.1, 32, t1).mesh!;
    const m0 = new ChunkMesher(channels, patterns).meshLayer(plain, min, 0.1, 32, t0).mesh!;
    expect(m.fiber).toBeInstanceOf(Uint8Array);
    expect(m.fiber.length).toBe(4 * m.vertexCount);
    expect(Array.from(m.position)).toEqual(Array.from(m0.position));
    expect(Array.from(m.color)).toEqual(Array.from(m0.color));
    expect(t1.evals + t1.evalsMat).toBe(t0.evals + t0.evalsMat);
    // the fibre follows the tissue (union: the winner's)
    let nm = 0, nb = 0;
    const muscleRed = Math.fround(TIS.indexOf('muscle') / 10);
    for (let v = 0; v < m.vertexCount; v++) {
      if (m.color[v * 3] === muscleRed) { expect(fibOf(m, v)[0]).toBe(id); nm++; }
      else if (fibOf(m, v)[0] === 0) nb++;
    }
    expect(nm).toBeGreaterThan(100);
    expect(nb).toBeGreaterThan(20);
    for (let v = 0; v < m0.vertexCount; v++) expect(fibOf(m0, v)[0]).toBe(0);
  });

  it('a shared fibreless clip deep inside a muscle (pruned FULL) still shows the muscle\'s fibres', () => {
    // a group of two thick muscles clipped by one plane (the skin region of a group): chunks near the
    // clip surface deep inside muscle A see only the plane after culling
    const A = S.fiber(S.capsule([-0.1, 0, 0], [0.1, 0, 0], 0.05, { t: 'muscle' }), [1, 0, 0]);
    const B = S.fiber(S.capsule([0, -0.1, 0], [0, 0.1, 0], 0.02, { t: 'muscle' }), [0, 1, 0]);
    const tree = C(S.tag(S.inter(S.union(A, B), S.plane([0, 0, 1], 0.01)), 'muscle'));
    const [la, lb] = leaves(tree);
    const mesher = new ChunkMesher(channels, patterns);
    const t = newTiming();
    const m = mesher.meshLayer(tree, [-0.06, -0.03, -0.01], 0.03, 16, t).mesh!;
    expect(m.vertexCount).toBeGreaterThan(50);
    for (let v = 0; v < m.vertexCount; v++) expect(domOf(m, v)).toBe(la.fb![1]);
    // near B both muscles are candidates: the one containing the vertex most deeply wins
    const m2 = mesher.meshLayer(tree, [-0.012, 0.045, -0.002], 0.024, 16).mesh!;
    const ids = new Set(Array.from({ length: m2.vertexCount }, (_, v) => domOf(m2, v)));
    expect(ids.has(lb.fb![1])).toBe(true);
    for (const id of ids) expect([la.fb![1], lb.fb![1]]).toContain(id);
    // a fibreless tissue never gets one
    const bone = C(S.inter(S.union(A, B), S.plane([0, 0, 1], 0.01, { t: 'bone' })));
    const m3 = new ChunkMesher(channels, patterns).meshLayer(bone, [-0.06, -0.03, -0.01], 0.03, 16).mesh!;
    for (let v = 0; v < m3.vertexCount; v++) expect(fibOf(m3, v)[0]).toBe(0);
  });

  it('per-leaf "each" records are sources of their own for the clip fallback', () => {
    // crossing bellies: no common field, every leaf its own record (and source)
    const ax = S.capsule([-0.1, 0, 0], [0.1, 0, 0], 0.05, { t: 'muscle' }), by = S.capsule([0, -0.1, 0.06], [0, 0.1, 0.06], 0.02, { t: 'muscle' });
    const tree = C(S.tag(S.inter(S.fiber(S.union(ax, by), 'each'), S.plane([0, 0, 1], 0.01)), 'muscle'));
    const [la, lb] = leaves(tree);
    expect(la.fs).toBe(la.fb);
    expect(lb.fs).toBe(lb.fb);
    expect(la.fb).not.toBe(lb.fb);
    const m = new ChunkMesher(channels, patterns).meshLayer(tree, [-0.06, -0.03, -0.01], 0.03, 16).mesh!;
    expect(m.vertexCount).toBeGreaterThan(50);
    for (let v = 0; v < m.vertexCount; v++) expect(domOf(m, v)).toBe(la.fb![1]);
  });

  it('clip leaves are marked at compile time; an untagged muscle next to a tagged one keeps none', () => {
    const A = S.fiber(S.capsule([-0.1, 0, 0], [0.1, 0, 0], 0.02, { t: 'muscle' }), [1, 0, 0]);
    const U = S.capsule([-0.1, 0.035, 0], [0.1, 0.035, 0], 0.02, { t: 'muscle' }); // overlaps A by 5 mm
    const clipped = C(S.inter(S.union(A, U), S.plane([0, 0, 1], 0.01)));
    const ls = leaves(clipped);
    expect(ls.map((l) => !!l.fc)).toEqual([false, false, true]); // only the plane clips
    const cut = leaves(C(S.subtract(A, S.sphere([0, 0, 0.02], 0.01))));
    expect(cut[1].fc).toBe(1);
    expect(leaves(C(S.union(A, U))).some((l) => l.fc)).toBe(false);
    const tree = C(S.union(A, U));
    const id = leaves(tree)[0].fb![1];
    const m = new ChunkMesher(channels, patterns).meshLayer(tree, [-0.03, -0.03, -0.03], 0.06, 24).mesh!;
    let a = 0, u = 0;
    for (let v = 0; v < m.vertexCount; v++) {
      const y = -0.03 + m.position[v * 3 + 1];
      if (y > 0.03) { expect(fibOf(m, v)[0]).toBe(0); u++; }
      if (y < 0.005) { expect(domOf(m, v)).toBe(id); a++; }
    }
    expect(a).toBeGreaterThan(50); expect(u).toBeGreaterThan(50);
  });

  it('record pairs: two muscles crossfade over FIBER_BLEND at their boundary, the winner dominates', () => {
    const out = new Uint8Array(4);
    encodeFiberPair(300, 0, 1e9, FIBER_BLEND, out, 0);
    expect(Array.from(out)).toEqual([300 & 255, 1, 0, 0]);
    encodeFiberPair(300, 310, 0, FIBER_BLEND, out, 0); // on the boundary: ½ each
    expect(Array.from(out)).toEqual([44, 1, 10, 128]);
    encodeFiberPair(310, 300, 0.5 * FIBER_BLEND, FIBER_BLEND, out, 0); // winner 310 (hi) dominates
    expect(out[0] + 256 * out[1]).toBe(300);
    expect(out[2]).toBe(10);
    expect(out[3] / 255).toBeCloseTo(1 - 0.125, 2);
    encodeFiberPair(300, 900, 0, FIBER_BLEND, out, 0); // too far apart: the winner alone
    expect(Array.from(out)).toEqual([44, 1, 0, 0]);
    encodeFiberPair(-1, 5, 0, FIBER_BLEND, out, 0);
    expect(Array.from(out)).toEqual([0, 0, 0, 0]);
    // two touching muscles with different fields, meshed: the vertices near the contact blend
    const A = S.fiber(S.capsule([-0.05, 0, 0], [0.05, 0, 0], 0.012, { t: 'muscle' }), [1, 0, 0]);
    const B = S.fiber(S.capsule([-0.05, 0.022, 0], [0.05, 0.022, 0], 0.012, { t: 'muscle' }), [1, 0.3, 0]);
    const tree = C(S.smooth(0.004, A, B));
    const [la, lb] = leaves(tree);
    const m = new ChunkMesher(channels, patterns).meshLayer(tree, [-0.03, -0.02, -0.02], 0.06, 48).mesh!;
    let blended = 0;
    for (let v = 0; v < m.vertexCount; v++) {
      const [lo, hi, w] = fibOf(m, v);
      const y = -0.02 + m.position[v * 3 + 1];
      expect([la.fb![1], lb.fb![1]]).toContain(lo);
      if (hi !== lo) { blended++; expect(Math.abs(y - 0.011)).toBeLessThan(0.008); expect(w).toBeGreaterThan(0); }
      if (y < 0.0) expect(domOf(m, v)).toBe(la.fb![1]);
      if (y > 0.022) expect(domOf(m, v)).toBe(lb.fb![1]);
    }
    expect(blended).toBeGreaterThan(20);
  });

  it('the fibre pattern id matches the tissue table', () => {
    expect(FIBER_PATTERN).toBe(PATTERNS.fibers);
  });

  it('is a 4-byte attribute, transferred and counted in the bytes', () => {
    const tagged = C(S.union(muscle, bone));
    const min: V3 = [-0.05, -0.05, -0.05];
    const data = new ChunkMesher(channels, patterns).meshLayer(tagged, min, 0.1, 24).mesh!;
    const msg: MeshResponse = { type: 'result', id: 1, res: 24, results: [{ layer: 'muscles', empty: false, mesh: data }], ms: 0 };
    expect(transferables(msg)).toContain(data.fiber.buffer);
    const c = new ChunkMesh(data, min, 24, 'muscles', new THREE.MeshBasicMaterial());
    const a = c.geometry.getAttribute('aFiber') as THREE.BufferAttribute;
    expect(a.itemSize).toBe(4);
    expect(a.normalized).toBe(false);
    expect(a.array).toBe(data.fiber);
    const sum = data.position.byteLength + data.normal.byteLength + data.color.byteLength + data.mat.byteLength + data.fiber.byteLength +
      data.depth.byteLength + data.open.byteLength + data.index.byteLength;
    expect(c.bytes).toBeGreaterThanOrEqual(sum);
    expect(data.fiber.byteLength / data.vertexCount).toBe(4);
    expect(data.fibers).toBe(true);
  });

  it('only chunks with records get aFiber and draw with the layer material\'s fibre twin', () => {
    const min: V3 = [-0.05, -0.05, -0.05];
    const mesher = new ChunkMesher(channels, patterns);
    const layerMat = new THREE.MeshBasicMaterial();
    const twin = new THREE.MeshBasicMaterial();
    layerMat.userData.fiberTwin = twin;
    // a chunk of bone only: no records, no attribute, the layer material itself
    const plain = mesher.meshLayer(C(bone), min, 0.1, 24).mesh!;
    expect(plain.fibers).toBe(false);
    const c0 = new ChunkMesh(plain, min, 24, 'muscles', layerMat);
    expect(c0.geometry.getAttribute('aFiber')).toBeUndefined();
    expect(c0.mesh.material).toBe(layerMat);
    // a chunk with muscle: the twin, kept in sync with the layer material's render state
    const tagged = mesher.meshLayer(C(S.union(muscle, bone)), min, 0.1, 24).mesh!;
    const c1 = new ChunkMesh(tagged, min, 24, 'muscles', layerMat);
    expect(c1.geometry.getAttribute('aFiber')).toBeDefined();
    expect(c1.mesh.material).toBe(twin);
    layerMat.side = THREE.FrontSide;
    layerMat.transparent = true;
    const v = twin.version;
    expect(c1.mesh.material).toBe(twin);
    expect([twin.side, twin.transparent, twin.version > v]).toEqual([THREE.FrontSide, true, true]);
    // (LodManager assigns the layer material every frame: the twin follows the assigned one)
    const other = new THREE.MeshBasicMaterial();
    c1.mesh.material = other;
    expect(c1.mesh.material).toBe(other);
    c1.mesh.material = layerMat;
    expect(c1.mesh.material).toBe(twin);
    // older producers without the flag: scanned
    const { fibers: _f, ...noFlag } = tagged;
    expect(new ChunkMesh(noFlag as ChunkMeshData, min, 24, 'muscles', layerMat).geometry.getAttribute('aFiber')).toBeDefined();
  });
});

describe('fibre coordinates (the shader reference)', () => {
  const rnd = (() => { let s = 7; return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296); })();
  const recs: [string, CFiber, number[]][] = [];
  {
    const mk = (spec: Parameters<typeof S.fiber>[1], box: SdfNode) => leaves(C(S.fiber(box, spec)))[0].fb!;
    const box = S.box([0.12, 1.3, 0.05], [0.04, 0.05, 0.01]);
    recs.push(['dir', mk([0.6, -0.7, 0.3], box), [0.12, 1.3, 0.05]]);
    recs.push(['fan', mk(S.fan([0.2, 1.35, 0.06]), box), [0.12, 1.3, 0.05]]);
    recs.push(['ring', mk(S.ring([0, 1.55, 0.09], [0, 0.1, 1], { radius: 0.025 }), box), [0.02, 1.54, 0.09]]);
    recs.push(['helix', mk(S.ring([0.02, 1.24, 0.05], [0.06, -0.03, 0.04], { tilt: -1, tiltIn: 1, radius: 0.035 }), box), [0.05, 1.25, 0.07]]);
  }

  it('moving along fiberAt changes only the along-fibre coordinate', () => {
    for (const [name, f, c0] of recs) {
      for (let k = 0; k < 40; k++) {
        const p = [c0[0] + (rnd() - 0.5) * 0.04, c0[1] + (rnd() - 0.5) * 0.04, c0[2] + (rnd() - 0.5) * 0.04];
        const n = unitv([rnd() - 0.5, rnd() - 0.5, rnd() - 0.5]);
        const d = dirOf(f, p, n), h = 1e-5;
        // central differences (second-order terms of curved fibres cancel)
        const a = fiberCoords(f, [p[0] - d[0] * h, p[1] - d[1] * h, p[2] - d[2] * h], n)!;
        const b = fiberCoords(f, [p[0] + d[0] * h, p[1] + d[1] * h, p[2] + d[2] * h], n)!;
        const da = [(b[0] - a[0]) / (2 * h), (b[1] - a[1]) / (2 * h), (b[2] - a[2]) / (2 * h)];
        expect(Math.abs(da[0]), name).toBeLessThan(1e-4);
        expect(Math.abs(da[1]), name).toBeLessThan(1e-4);
        expect(Math.abs(da[2]), name).toBeGreaterThan(0.2);
        // across the fibres the cross coordinates change at a sane rate (not degenerate)
        const e = unitv([d[1] * n[2] - d[2] * n[1], d[2] * n[0] - d[0] * n[2], d[0] * n[1] - d[1] * n[0]]);
        const c = fiberCoords(f, [p[0] + e[0] * h, p[1] + e[1] * h, p[2] + e[2] * h], n)!, cp = fiberCoords(f, p, n)!;
        const rate = Math.hypot(c[0] - cp[0], c[1] - cp[1]) / h;
        if (Math.abs(dot(e, d)) < 0.9) expect(rate, name).toBeGreaterThan(0.1);
        expect(rate, name).toBeLessThan(6);
      }
    }
  });

  it('fan: rays from the apex; ring: circles (tilt 0) / helices; charts agree across the fibres', () => {
    const fan = recs[1][1];
    const p = [0.13, 1.31, 0.05];
    expect(dirOf(fan, p).map((x) => +x.toFixed(9))).toEqual(unitv([p[0] - 0.2, p[1] - 1.35, p[2] - 0.06]).map((x) => +x.toFixed(9)));
    const ring = recs[2][1];
    const q = [0.02, 1.55, 0.09], d = dirOf(ring, q);
    expect(Math.abs(dot(d, unitv([0, 0.1, 1])))).toBeLessThan(1e-12);
    expect(Math.abs(dot(d, [q[0] - 0, q[1] - 1.55, q[2] - 0.09]))).toBeLessThan(1e-12);
    // the two ring charts differ only along the fibre (tilt 0): the cross coordinates are equal
    for (let k = 0; k < 20; k++) {
      const r = [rnd() * 0.06 - 0.03, 1.55 + rnd() * 0.06 - 0.03, 0.09 + rnd() * 0.01];
      const a = fiberCoords(ring, r, [0, 0, 1], 0)!, b = fiberCoords(ring, r, [0, 0, 1], 1)!;
      expect(a[0]).toBe(b[0]); expect(a[1]).toBeCloseTo(b[1], 12);
      const th = Math.abs(a[2] - b[2]);
      expect(th < 1e-12 || Math.abs(th - 2 * Math.PI * ring[8]) < 1e-9).toBe(true);
    }
    // the inner surface of a helix (normal towards the axis) uses tiltIn
    const hx = recs[3][1], c = [0.05, 1.25, 0.07];
    const u = unitv([0.06, -0.03, 0.04]), rel = [c[0] - 0.02, c[1] - 1.24, c[2] - 0.05];
    const z = dot(rel, u), rad = unitv([rel[0] - z * u[0], rel[1] - z * u[1], rel[2] - z * u[2]]);
    const out = dirOf(hx, c, rad), inn = dirOf(hx, c, rad.map((x) => -x));
    expect(dot(out, u)).toBeCloseTo(-dot(inn, u), 9);
    expect(dot(out, u)).toBeLessThan(-0.5);
  });

  it('coordinates are relative to the record origin (small magnitudes: float32-safe in the shader)', () => {
    for (const [name, f, c0] of recs) {
      const a = fiberCoords(f, c0)!;
      expect(Math.max(...a.map(Math.abs)), name).toBeLessThan(0.4);
    }
  });
});

describe('renderer fibre table and shader', () => {
  it('fiberTableData lays the records out as three RGBA texels at (id mod W, 3·⌊id / W⌋)', () => {
    const fake: CFiber[] = [];
    for (let i = 1; i <= FIB_TABLE_W + 3; i++) fake.push([FIBER_RING, i, i, 2, 3, 0, 0, 1, 0.02, 1, 0, 0.5, 0.8]);
    const { data, width, height } = fiberTableData(fake);
    expect(width).toBe(FIB_TABLE_W);
    expect(height).toBe(6);
    const at = (id: number, row: number) => { const o = ((3 * Math.floor(id / width) + row) * width + (id % width)) * 4; return Array.from(data.subarray(o, o + 4)); };
    expect(at(5, 0)).toEqual([FIBER_RING, 5, 2, 3]);
    expect(at(FIB_TABLE_W + 2, 1)).toEqual([0, 0, 1, Math.fround(0.02)]);
    expect(at(FIB_TABLE_W + 2, 2)).toEqual([1, 0, 0.5, Math.fround(0.8)]);
    expect(at(0, 0)).toEqual([0, 0, 0, 0]);
  });

  it('shader: flat id per triangle, analytic field from the table, untagged fibres keep world Y', () => {
    expect(TISSUE_VERT_PARS).toContain('attribute vec4 aFiber;');
    // one flat id varying (lo + 65536 delta); the crossfade weight rides in vTsMat.w (unused otherwise)
    expect(TISSUE_VERT_PARS).toContain('flat varying float vTsFibId;');
    expect(TISSUE_VERT_PARS).not.toContain('vTsFibW');
    expect(TISSUE_VERT_MAIN).toContain('vTsFibId = aFiber.x + 256.0 * aFiber.y + 65536.0 * aFiber.z;');
    expect(TISSUE_VERT_MAIN).toContain('vTsMat = vec4( aMat.xyz, aFiber.w * ( 1.0 / 255.0 ) );');
    expect(TISSUE_FRAG_NORMAL).not.toContain('vTsMat.w');
    expect(TISSUE_FRAG_PARS).toContain('uniform highp sampler2D uTsFib;');
    expect(TISSUE_FRAG_PARS).toContain(`ivec2 t = ivec2( id & ${FIB_TABLE_W - 1}, ( id >> ${Math.log2(FIB_TABLE_W)} ) * 3 );`);
    for (const k of ['kind == 1', 'kind == 2', 'kind == 3']) expect(TISSUE_FRAG_PARS).toContain(k);
    expect(TISSUE_FRAG_PARS).toContain(`ivec3( 0, 0, - ${Math.log2(FIB_STRETCH)} )`);
    // the fallback (no record) is the unchanged world-Y striation (the baseline's line)
    expect(TISSUE_FRAG_NORMAL).toContain('if ( wFib > 1e-3 && ! tsFib ) {');
    expect(TISSUE_FRAG_NORMAL).toContain('vec4 tsN = tsBand( tsLvl, ivec3( 0, - 3, 0 ), tsLocal, tsTw, tsLod ) * 1.5;');
    expect(TISSUE_FRAG_NORMAL).toContain('bool tsFib = vTsFibId > 0.5;');
    // the field's relief has its own band loop after the other patterns' (registers not live together)
    const n = TISSUE_FRAG_NORMAL;
    expect(n.indexOf('tsFibreRelief( tsLf, tsLfr, tsPx, tsLmax, wFib,')).toBeGreaterThan(n.lastIndexOf('tsG += tsW * tsF * tsN.yzw;'));
    expect(n.indexOf('tsFibreRelief(')).toBeLessThan(n.indexOf('vec3 tsGv = mat3( viewMatrix ) * tsG;'));
    expect(TISSUE_FRAG_PARS).toContain('for ( int b = 0; b < TS_BANDS; b ++ )');
    // two records crossfaded with variance-preserving weights
    expect(TISSUE_FRAG_PARS).toContain('float wb = dl > 0.5 ? clamp( vTsMat.w, 0.0, 1.0 ) : 0.0;');
    expect(TISSUE_FRAG_PARS).toContain('rw *= inversesqrt( max( dot( rw, rw ), 1e-12 ) );');
  });

  it('fibre twins: every non-glass layer material has one compiled with TS_FIBERS; defines follow', () => {
    const tm = new TissueMaterials({ tissues: TISSUES } as unknown as Anatomy);
    for (const [id, m] of Object.entries(tm.layers)) {
      const t = m.userData.fiberTwin as THREE.MeshPhysicalMaterial | undefined;
      if (id === 'glass') { expect(t).toBeUndefined(); continue; }
      expect(t).toBeInstanceOf(THREE.MeshPhysicalMaterial);
      expect(t!.defines!.TS_FIBERS).toBe('');
      expect((m as THREE.MeshPhysicalMaterial).defines!.TS_FIBERS).toBeUndefined();
      expect(t!.defines!.TISSUE_XRAY).toBe((m as THREE.MeshPhysicalMaterial).defines!.TISSUE_XRAY);
    }
    // a quality change (bands) reaches the twins too
    (tm as unknown as { setDefine(k: string, v: number): void }).setDefine('TS_BANDS', 2);
    expect((tm.layers.muscles.userData.fiberTwin as THREE.MeshPhysicalMaterial).defines!.TS_BANDS).toBe(2);
    // the fibre code only in the twins' programs: everything fibre-related is under TS_FIBERS
    const strip = (code: string) => code.replace(/#ifdef TS_FIBERS[\s\S]*?#(else|endif)/g, '');
    for (const code of [TISSUE_VERT_PARS, TISSUE_VERT_MAIN, TISSUE_FRAG_NORMAL]) {
      expect(strip(code)).not.toMatch(/aFiber|vTsFibId|tsFib\b|tsFibreRelief/);
    }
    expect(TISSUE_VERT_MAIN).toContain('#else\nvTsMat = aMat;\n#endif');
    tm.dispose();
  });

  it('the context uses the native (first) provoking vertex: no flat-varying emulation', () => {
    const calls: number[] = [];
    const listeners: string[] = [];
    const ext = { FIRST_VERTEX_CONVENTION_WEBGL: 0x8e4d, provokingVertexWEBGL: (m: number) => calls.push(m) };
    const canvas = { addEventListener: (t: string) => listeners.push(t) };
    const gl = { canvas, getExtension: (n: string) => (n === 'WEBGL_provoking_vertex' ? ext : null) };
    const r = { getContext: () => gl } as unknown as THREE.WebGLRenderer;
    expect(nativeProvokingVertex(r)).toBe(true);
    expect(nativeProvokingVertex(r)).toBe(true);
    expect(calls).toEqual([0x8e4d, 0x8e4d]);
    expect(listeners).toEqual(['webglcontextrestored']); // once per context
    const bare = { getContext: () => ({ canvas: {}, getExtension: () => null }) } as unknown as THREE.WebGLRenderer;
    expect(nativeProvokingVertex(bare)).toBe(false);
    expect(nativeProvokingVertex(null)).toBe(false);
  });
});
