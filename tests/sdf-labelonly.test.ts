import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile, countLeaves } from '../src/sdf/compile';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import { CH } from '../src/sdf/evalBatch';
import { geometryOnly, materialTree, hasLabelOnly } from '../src/sdf/geometry';
import { prune } from '../src/sdf/prune';
import { cull } from '../src/meshing/cull';
import { ChunkMesher, newTiming, type ChunkMeshData } from '../src/meshing/chunkMesher';
import { buildAnatomy } from '../src/anatomy/registry';
import { isCPrim, type Box, type CNode, type COp, type SdfNode, type V3 } from '../src/sdf/types';
import type { AnatomyModule } from '../src/anatomy/types';
import { PROCEDURAL } from './lib/scan';

const TIS: Record<string, number> = { base: 1, cap: 2, other: 3 };
const LAB: Record<string, number> = { base: 1, right: 2, top: 3, other: 4 };
const res = { tissue: (k?: string) => TIS[k ?? ''] ?? 0, label: (k?: string) => LAB[k ?? ''] ?? 0 };
const C = (n: SdfNode): CNode => compile(n, res);
const EPS = 5e-5;

// a lumpy "cortex" with a carved groove, as a fresh authoring tree per call (like brain.ts carvedBase())
const base = (): SdfNode => S.subtract(
  S.smooth(0.01, S.ellipsoid([0, 0, 0], [0.05, 0.04, 0.045]), S.sphere([0.03, 0.02, 0], 0.025)),
  S.capsule([-0.06, 0.035, 0], [0.06, 0.035, 0], 0.004), 0.002,
);
const other = (): SdfNode => S.tag(S.sphere([0, -0.07, 0], 0.012), 'other', 'other');
// region copies: the right half (x > 0) names 'right' with the same tissue; the top (y > 0.01) names
// 'top' and changes the tissue to 'cap' (a scalp-like region)
const right = (): SdfNode => S.labelOnly(S.tag(S.inter(S.plane([-1, 0, 0], 0), S.offset(base(), EPS)), 'base', 'right'));
const top = (): SdfNode => S.labelOnly(S.tag(S.inter(S.plane([0, -1, 0], -0.01), S.offset(base(), 2 * EPS)), 'cap', 'top'), { tissue: true });

const FULL_T = C(S.union(S.tag(base(), 'base', 'base'), right(), top(), other()));
const BASE_T = C(S.union(S.tag(base(), 'base', 'base'), other()));
const LABEL_T = C(S.union(S.tag(base(), 'base', 'base'), right(), other()));

let seed = 12345;
const rnd = () => ((seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) / 2 ** 32);
const randomPoints = (n: number): V3[] =>
  Array.from({ length: n }, () => [-0.07 + 0.14 * rnd(), -0.09 + 0.16 * rnd(), -0.06 + 0.12 * rnd()] as V3);

/** Points on the base surface (radial bisection from inside). */
function surfacePoints(n: number): V3[] {
  const out: V3[] = [];
  while (out.length < n) {
    const d = [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5];
    const l = Math.hypot(d[0], d[1], d[2]);
    if (l < 0.1) continue;
    let lo = 0, hi = 0.1;
    const at = (t: number): V3 => [d[0] / l * t, d[1] / l * t, d[2] / l * t];
    for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; const p = at(m); if (evalD(BASE_T, p[0], p[1], p[2]) < 0) lo = m; else hi = m; }
    out.push(at(lo));
  }
  return out;
}

function leafLids(n: CNode, out = new Set<number>()): Set<number> {
  if (isCPrim(n)) { out.add(n.lid); return out; }
  const o = n as COp;
  if (o.op === 'union' || o.op === 'inter') for (const c of o.ch) leafLids(c, out);
  else if (o.op === 'sub') { leafLids(o.a, out); leafLids(o.b, out); }
  else leafLids(o.ch, out);
  return out;
}

describe('label-only subtrees: geometry-only tree', () => {
  it('drops the label copies: the distance is exactly the base distance', () => {
    const geo = geometryOnly(FULL_T)!;
    expect(hasLabelOnly(FULL_T)).toBe(true);
    expect(countLeaves(geo)).toBe(countLeaves(BASE_T));
    expect(countLeaves(FULL_T)).toBeGreaterThan(2 * countLeaves(BASE_T));
    expect([...leafLids(geo)].sort()).toEqual([LAB.base, LAB.other]);
    let maxD = 0;
    for (const p of randomPoints(3000)) {
      const g = evalD(geo, p[0], p[1], p[2]);
      expect(g).toBe(evalD(BASE_T, p[0], p[1], p[2]));
      // the copies only lower the full field, by at most their inflation
      const f = evalD(FULL_T, p[0], p[1], p[2]);
      expect(f).toBeLessThanOrEqual(g + 1e-15);
      maxD = Math.max(maxD, g - f);
    }
    expect(maxD).toBeLessThanOrEqual(2 * EPS + 1e-12);
    expect(maxD).toBeGreaterThan(EPS * 0.5); // the copies do cover some of the sampled points
  });

  it('leaves the labels and tissues to the full tree (evalInfo keeps the copies)', () => {
    const seen = new Set<number>();
    for (const p of surfacePoints(600)) {
      const f = evalInfo(FULL_T, p[0], p[1], p[2]);
      const g = evalInfo(geometryOnly(FULL_T)!, p[0], p[1], p[2]);
      const wantL = p[1] > 0.0101 ? LAB.top : p[0] > 1e-4 && p[1] < 0.0099 ? LAB.right : p[0] < -1e-4 && p[1] < 0.0099 ? LAB.base : -1;
      if (wantL < 0) continue;
      expect(f.lid).toBe(wantL);
      expect(f.tid).toBe(wantL === LAB.top ? TIS.cap : TIS.base);
      expect(g.lid).toBe(LAB.base);
      expect(g.tid).toBe(TIS.base);
      seen.add(f.lid);
    }
    expect(seen.size).toBe(3);
  });

  it('materialTree keeps only the tissue-changing copies', () => {
    const mat = materialTree(FULL_T)!;
    expect([...leafLids(mat)].sort()).toEqual([LAB.base, LAB.top, LAB.other]);
    for (const p of surfacePoints(300)) {
      const f = evalInfo(FULL_T, p[0], p[1], p[2]);
      const m = evalInfo(mat, p[0], p[1], p[2]);
      expect(m.tid).toBe(f.tid);
      expect(evalD(mat, p[0], p[1], p[2])).toBeLessThanOrEqual(evalD(BASE_T, p[0], p[1], p[2]));
    }
    // without tissue copies the material tree is the geometry tree itself
    expect(materialTree(LABEL_T)).toBe(geometryOnly(LABEL_T));
  });

  it('shares unchanged subtrees and returns marker-free trees as they are', () => {
    expect(geometryOnly(BASE_T)).toBe(BASE_T);
    expect(materialTree(BASE_T)).toBe(BASE_T);
    expect(hasLabelOnly(BASE_T)).toBe(false);
    const geo = geometryOnly(FULL_T) as COp & { op: 'union' };
    const o = (FULL_T as COp & { op: 'union' }).ch.find((c) => leafLids(c).has(LAB.other))!;
    expect(geo.ch).toContain(o);
    expect(geometryOnly(FULL_T)).toBe(geo); // memoised
  });

  it('applies the removal rules of an empty solid through every operator', () => {
    const a = (): SdfNode => S.sphere([0, 0, 0], 0.02, { t: 'base', l: 'base' });
    const lo = (): SdfNode => S.labelOnly(S.tag(S.sphere([0.5, 0, 0], 0.03), 'base', 'right'));
    // a union of label-only parts only: nothing left
    expect(geometryOnly(C(S.union(lo(), lo())))).toBeNull();
    // an intersection with a label-only part is empty, a union drops it
    const i = C(S.union(S.inter(a(), lo()), S.tag(S.sphere([0.1, 0, 0], 0.01), 'other', 'other')));
    const gi = geometryOnly(i)!;
    expect(isCPrim(gi) && gi.lid).toBe(LAB.other);
    // subtracting a label-only part subtracts nothing (the kept part is shared)
    const s = C(S.subtract(a(), lo())) as COp & { op: 'sub' };
    expect(geometryOnly(s)).toBe(s.a);
    // offset / shell / displacement of a removed subtree are removed; of a reduced one are rebuilt
    expect(geometryOnly(C(S.union(a(), S.offset(lo(), 0.001))))).not.toBeNull();
    const d = C(S.disp(S.union(a(), lo()), 'ridged', -0.001, 80, { seed: 3 })) as COp & { op: 'disp' };
    const gd = geometryOnly(d) as COp & { op: 'disp' };
    expect(gd.op).toBe('disp');
    expect(countLeaves(gd)).toBe(1);
    expect(gd.bb[3]).toBeLessThan(d.bb[3]); // the far copy no longer widens the bounds
    for (const p of randomPoints(200)) expect(evalD(gd, p[0], p[1], p[2])).toBe(evalD(C(S.disp(a(), 'ridged', -0.001, 80, { seed: 3 })), p[0], p[1], p[2]));
    // a complement of a label-only part would fill the whole space
    expect(() => geometryOnly(C(S.union(a(), S.neg(lo()))))).toThrow();
    // a label-only union flattened into its parent union marks each of its children
    const f = C(S.union(a(), S.labelOnly(S.union(S.sphere([0.2, 0, 0], 0.01), S.sphere([0.3, 0, 0], 0.01))), S.sphere([-0.2, 0, 0], 0.01)));
    expect(countLeaves(f)).toBe(4);
    expect(countLeaves(geometryOnly(f)!)).toBe(2);
    // 'tissue' wins over 'label' when nested
    const t = C(S.labelOnly(S.labelOnly(S.sphere([0, 0, 0], 0.01)), { tissue: true }));
    expect(t.lo).toBe('tissue');
  });

  it('prune() and cull() keep the marker of a reduced label-only subtree', () => {
    // the label-only union collapses to one child inside the query box
    const n = C(S.union(
      S.sphere([0, 0, 0], 0.02, { t: 'base', l: 'base' }),
      S.labelOnly(S.tag(S.smooth(0.001, S.sphere([0.0, 0.0, 0.0], 0.02005), S.sphere([0.5, 0, 0], 0.01)), 'base', 'right')),
    ));
    const q: Box = [-0.03, -0.03, -0.03, 0.03, 0.03, 0.03];
    for (const r of [prune(n, q, 0.005), cull(n, q, 0.005)]) {
      expect(typeof r).not.toBe('string');
      const t = r as CNode;
      expect(leafLids(t).has(LAB.right)).toBe(true);
      expect([...leafLids(geometryOnly(t)!)]).toEqual([LAB.base]);
    }
  });

  it('survives a structured clone (worker init messages)', () => {
    const c = structuredClone(FULL_T);
    expect(countLeaves(geometryOnly(c)!)).toBe(countLeaves(BASE_T));
    expect([...leafLids(materialTree(c)!)].sort()).toEqual([LAB.base, LAB.top, LAB.other]);
  });
});

describe('label-only subtrees in the mesher', () => {
  // distinct colours per tissue (r = tid / 4)
  const channels = new Float32Array(CH * 4);
  for (let t = 0; t < 4; t++) channels.set([t / 4, 0.5, 0.5, 0.5, 0.5, 0.5], t * CH);
  const patterns = new Uint8Array(4);
  const min: V3 = [-0.06, -0.05, -0.055], size = 0.12, res = 32;
  const mesh = (root: CNode, hull: CNode | null = null) => {
    const t = newTiming();
    const m = new ChunkMesher(channels, patterns, 0, hull).meshLayer(root, min, size, res, t).mesh!;
    return { m, t };
  };
  const same = (a: ChunkMeshData, b: ChunkMeshData) => {
    expect(a.vertexCount).toBe(b.vertexCount);
    expect(Array.from(a.position)).toEqual(Array.from(b.position));
    expect(Array.from(a.normal)).toEqual(Array.from(b.normal));
    expect(Array.from(a.index)).toEqual(Array.from(b.index));
  };

  it('distance passes skip the copies: the mesh equals the base mesh and costs the same', () => {
    const f = mesh(FULL_T), b = mesh(BASE_T), l = mesh(LABEL_T);
    same(f.m, b.m);
    same(l.m, b.m);
    expect(f.t.evals).toBe(b.t.evals);
    expect(l.t.evals).toBe(b.t.evals);
    // label copies are not evaluated by the material pass either: identical colours
    expect(l.t.evalsMat).toBe(b.t.evalsMat);
    expect(Array.from(l.m.color)).toEqual(Array.from(b.m.color));
    // tissue copies are: the top region gets the cap tissue
    expect(f.t.evalsMat).toBeGreaterThan(b.t.evalsMat);
    let nTop = 0;
    for (let v = 0; v < f.m.vertexCount; v++) {
      const y = min[1] + f.m.position[v * 3 + 1];
      const r = f.m.color[v * 3];
      if (y > 0.0105) { expect(r).toBeCloseTo(TIS.cap / 4, 5); nTop++; }
      else if (y < 0.0095) expect(r).toBeCloseTo(TIS.base / 4, 5);
    }
    expect(nTop).toBeGreaterThan(50);
  });

  it('the hull is used through its geometry-only tree (depth / aOpen unchanged, no copies evaluated)', () => {
    const hullF = C(S.union(S.sphere([0, 0, 0], 0.08), S.labelOnly(S.tag(S.inter(S.plane([-1, 0, 0], 0), S.sphere([0, 0, 0], 0.0801)), 'cap', 'right'), { tissue: true })));
    const hullB = C(S.sphere([0, 0, 0], 0.08));
    const f = mesh(BASE_T, hullF), b = mesh(BASE_T, hullB);
    expect(Array.from(f.m.depth)).toEqual(Array.from(b.m.depth));
    expect(Array.from(f.m.open)).toEqual(Array.from(b.m.open));
    expect(f.t.evalsDepth).toBe(b.t.evalsDepth);
  });
});

describe('registry: compiled layers carry their geometry-only trees', () => {
  const mod: AnatomyModule = {
    id: 'lotest',
    name: 'label-only test',
    build: () => ({
      hull: [S.union(S.tag(S.sphere([0, 1, 0], 0.2), 'skin', 'lo_skin'),
        S.labelOnly(S.tag(S.inter(S.plane([0, -1, 0], -1.1), S.offset(S.sphere([0, 1, 0], 0.2), 4e-5)), 'scalp', 'lo_scalp'), { tissue: true }))],
      solids: [{
        layer: 'organs',
        node: S.union(S.tag(base(), 'skin', 'lo_base'), S.labelOnly(S.tag(S.inter(S.plane([-1, 0, 0], 0), S.offset(base(), EPS)), 'skin', 'lo_right'))),
      }],
      labels: ['lo_skin', 'lo_scalp', 'lo_base', 'lo_right'].map((key) => ({ key, name: key, system: 'general' as const, desc: '' })),
    }),
  };
  // (a synthetic anatomy: the procedural space also in the scan test mode)
  const A = buildAnatomy([mod], PROCEDURAL);

  it('geo / geoLeaves / hullGeo', () => {
    const L = A.layers.organs;
    expect(L.geo).toBeTruthy();
    expect(L.geo).not.toBe(L.root);
    expect(L.geoLeaves).toBe(countLeaves(L.geo!));
    expect(L.geoLeaves!).toBeLessThan(L.leaves);
    expect(A.layers.skeleton.geo ?? null).toBe(A.layers.skeleton.root);
    expect(A.hullGeo).toBeTruthy();
    expect(countLeaves(A.hullGeo!)).toBeLessThan(countLeaves(A.hull!));
    const lid = (k: string) => A.labels.findIndex((l) => l?.key === k);
    // labels from the full trees, distances from the geometry trees
    expect(evalInfo(A.layers.organs.root!, 0.04, 0, 0).lid).toBe(lid('lo_right'));
    expect(evalInfo(A.layers.organs.geo!, 0.04, 0, 0).lid).toBe(lid('lo_base'));
    expect(evalInfo(A.hull!, 0, 1.2, 0).lid).toBe(lid('lo_scalp'));
    for (const p of randomPoints(300)) {
      expect(Math.abs(evalD(A.layers.organs.geo!, p[0], p[1], p[2]) - evalD(A.layers.organs.root!, p[0], p[1], p[2]))).toBeLessThanOrEqual(EPS + 1e-12);
    }
  });
});
