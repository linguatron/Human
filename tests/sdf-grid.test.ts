/**
 * The sampled SDF grid primitive (src/sdf/grid.ts, baker tools/grid/bake.ts): a small analytic scene
 * (smooth union, a rounded box, a capsule, a sphere cut by a plane: smooth parts, concave and convex
 * kinks, labels) baked into a multi-level grid, plus a level-0-only grid and a "steep" grid
 * (Lipschitz 2 outside) for the certified Lipschitz bound. Checks:
 *  (1) lower bound of the baked distance (≤ the declared slack) inside, near and far;
 *  (2) zero-set error within each level's declared tolerance;
 *  (3) primBatch / BatchEvaluator / the scalar twin bit-identical to the scalar walk;
 *  (4) prune (sdf + tools) and cull exact with the declared L: no false EMPTY / FULL;
 *  (5) point-dependent labels from the palette (evalInfo, labelIds, relabelling by mirrorX);
 *  (6) the levels cross-fade continuously (the certificate holds along lines through the fades);
 *  (7) the far field: continuous across ∂D, ≥ the distance to the surface box, a lower bound;
 * plus encoding, loaders (fs + gzip, DecompressionStream, fetch), worker transport, rigid
 * placement (translate / mirrorX / rotation; non-rigid throws) and the mesher.
 */
import { describe, it, expect } from 'vitest';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';
import * as S from '../src/sdf/build';
import { compile, type Resolver } from '../src/sdf/compile';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import { BatchEvaluator, primBatch, CH } from '../src/sdf/evalBatch';
import { primDist } from '../src/sdf/prims';
import { prune as prunePlain } from '../src/sdf/prune';
import { prune as pruneTools } from '../tools/lib/prune';
import { cull, EMPTY, FULL } from '../src/meshing/cull';
import { DistEvaluator } from '../src/meshing/evalDist';
import { ChunkMesher, EMPTY_FACTOR, emptyFactor, marginCells } from '../src/meshing/chunkMesher';
import { euler } from '../src/sdf/math';
import type { Box, CNode, CPrim, M3, SdfNode, V3 } from '../src/sdf/types';
import { isCPrim } from '../src/sdf/types';
import { labelIds } from '../src/quiz/survey';
import {
  BS3, decodeGrid, encodeGrid, getGrid, gridBuffers, gridDist, gridIdsOf, gridLeafLip, gridProbe, gridValueLocal, hasGrid,
  packGrid, registerGrid, registerGridBuffers, setLocalGridLip, treeGridLipschitz, treeGridLipschitzIn, unregisterGrid,
  type CGrid, type GridData,
} from '../src/sdf/grid';
import { computeGridLip } from '../src/sdf/gridLip';
import { IDENTITY_MAP } from '../src/sdf/restMap';
import { registerGridBytes, loadGridUrl } from '../src/sdf/gridLoad';
import { bakeGrid, type BakeResult } from '../tools/grid/bake';
import { loadGridFile, saveGridFile } from '../tools/grid/node';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

const LABELS = ['', 'ball', 'slab', 'rod', 'cap', 'ball_l'];
const res: Resolver = { tissue: () => 0, label: (k) => Math.max(0, LABELS.indexOf(k ?? '')) };
const C = (n: SdfNode): CNode => compile(n, res);

const scene = S.union(
  S.smooth(0.008,
    S.sphere([0, 0, 0], 0.035, { l: 'ball' }),
    S.box([0.035, 0.005, 0], [0.025, 0.01, 0.015], { round: 0.002, l: 'slab' })),
  S.capsule([-0.045, -0.03, 0], [-0.01, -0.04, 0.02], 0.007, { l: 'rod' }),
  S.inter(S.sphere([-0.01, 0.035, -0.005], 0.022, { l: 'cap' }), S.plane([0, 1, 0], 0.045, { l: 'cap' })),
);
const src = C(scene);
const srcD = (x: number, y: number, z: number) => evalD(src, x, y, z);
const srcLabel = (x: number, y: number, z: number) => LABELS[evalInfo(src, x, y, z).lid] || null;

/** Level 2 only in this box (the right half: ball and slab). */
const REGION: Box = [0.0, -0.03, -0.03, 0.07, 0.03, 0.03];

const t0 = performance.now();
const A: BakeResult = bakeGrid({
  id: 'test-a', field: src, label: srcLabel, box: src.bb, h0: 0.008,
  levels: [{ ratio: 3, band: 0.006 }, { ratio: 2, band: 0.003, regions: [REGION] }],
  info: { scene: 'tests/sdf-grid.test.ts' },
});
const B: BakeResult = bakeGrid({ id: 'test-b', field: src, box: src.bb, h0: 0.004, levels: [] });
// exact inside, twice the distance outside: Lipschitz 2 (and still ≥ the distance to its box outside)
const steep = (x: number, y: number, z: number) => { const d = Math.hypot(x, y, z) - 0.03; return d > 0 ? 2 * d : d; };
const Cg: BakeResult = bakeGrid({
  id: 'test-steep', field: steep, box: [-0.03, -0.03, -0.03, 0.03, 0.03, 0.03], h0: 0.006, levels: [{ ratio: 2, band: 0.004 }],
});
const bakeMs = performance.now() - t0;
registerGrid(A.bytes);
registerGrid(B.bytes);
registerGrid(Cg.bytes);
const gA = getGrid('test-a'), gB = getGrid('test-b'), gC = getGrid('test-steep');

const leafOf = (n: CNode): CGrid => {
  if (isCPrim(n) && n.k === 'grid') return n;
  throw new Error('not a grid leaf');
};
const rootA = C(S.grid('test-a', { l: 'ball' }));
const rootB = C(S.grid('test-b'));
const rootC = C(S.grid('test-steep'));

/** Points on the source surface (Newton steps on the source field from random points of its box). */
function surfacePoints(n: number, seed: number, f = srcD, box: Box = src.bb): V3[] {
  const r = rng(seed);
  const out: V3[] = [];
  while (out.length < n) {
    let x = box[0] + r() * (box[3] - box[0]), y = box[1] + r() * (box[4] - box[1]), z = box[2] + r() * (box[5] - box[2]);
    let ok = false;
    for (let it = 0; it < 30; it++) {
      const d = f(x, y, z), e = 1e-6;
      if (Math.abs(d) < 1e-10) { ok = true; break; }
      const gx = (f(x + e, y, z) - f(x - e, y, z)) / (2 * e), gy = (f(x, y + e, z) - f(x, y - e, z)) / (2 * e), gz = (f(x, y, z + e) - f(x, y, z - e)) / (2 * e);
      const g2 = gx * gx + gy * gy + gz * gz;
      if (!(g2 > 1e-12)) break;
      x -= (d * gx) / g2; y -= (d * gy) / g2; z -= (d * gz) / g2;
    }
    if (ok) out.push([x, y, z]);
  }
  return out;
}

/** The finest level at full weight at a local point (−1: a finer level is fading in there). */
function finestFull(g: GridData, p: V3): number {
  const pr = gridProbe(g, p[0], p[1], p[2]);
  for (let l = pr.length - 1; l >= 1; l--) if (pr[l].present && pr[l].w >= 1) return l;
  for (let l = pr.length - 1; l >= 1; l--) if (pr[l].present && pr[l].w > 0) return -1;
  return 0;
}

describe('SDF grid: baking, format, store', () => {
  it('bakes the scene into a sparse multi-level grid quickly and declares its numbers', () => {
    const s = A.stats;
    expect(bakeMs).toBeLessThan(60000);
    expect(s.levels.length).toBe(3);
    expect(s.levels[1].bricks).toBeGreaterThan(20);
    expect(s.levels[2].bricks).toBeGreaterThan(10);
    // sparse: level 2 covers far fewer bricks than its dense lattice would
    const cells = (gA.header.hi[0] - gA.header.lo[0]) / s.levels[2].h;
    expect(s.levels[2].bricks).toBeLessThan((cells / 8) ** 3 / 4);
    // (a cell's gradient reaches √3 at the medial kinks of the distance, a little more where ε varies)
    expect(s.L).toBeGreaterThanOrEqual(1);
    expect(s.L).toBeLessThan(2.5);
    expect(gA.header.slack).toBeGreaterThan(0);
    expect(gA.header.slack).toBeLessThan(0.05 * s.levels[2].h);
    for (const l of [1, 2]) expect(gA.header.levels[l].tol).not.toBeNull();
    // finer levels: smaller zero-set error
    expect(gA.header.levels[2].tol!).toBeLessThan(gA.header.levels[1].tol!);
    expect(gA.header.levels[1].tol!).toBeLessThan(gB.header.levels[0].tol!);
    // (a lower bound costs up to ~h where medial kinks come near the surface: the rod, the slab's edges)
    expect(gA.header.levels[2].tol!).toBeLessThan(s.levels[2].h);
    expect(gA.header.levels[1].tol!).toBeLessThan(s.levels[1].h);
    expect(gA.palette).toEqual(expect.arrayContaining(['', 'ball', 'slab', 'rod', 'cap']));
    expect(gA.palette.length).toBeLessThanOrEqual(256);
    // the steep grid's certificate sees its slope 2
    expect(gC.L).toBeGreaterThan(1.95);
    expect(gC.L).toBeLessThan(2.5);
  });

  it('encodes, decodes, registers idempotently and refuses different data under one id', () => {
    const d = decodeGrid(A.bytes);
    expect(d.header.hash).toBe(gA.hash);
    expect(d.levels.map((l) => l.val.length)).toEqual(gA.levels.map((l) => l.val.length));
    // re-encoding the decoded arrays gives the same bytes
    const arrays = d.levels.map((l, i) => i === 0
      ? { val: l.val, ...(l.lab ? { lab: l.lab } : {}) }
      : { val: l.val, idx: l.idx, wix: l.wix, wt: l.wt, ...(l.lix ? { lix: l.lix, lab: l.lab! } : {}) });
    const { hash: _h, levels, ...rest } = d.header;
    const specLevels = levels.map(({ val: _v, idx: _i, wix: _w, wt: _t, occ: _o, res: _r, lix: _x, lab: _l, ...lv }) => lv);
    const reBytes = encodeGrid({ ...rest, levels: specLevels }, arrays);
    const re = decodeGrid(reBytes);
    expect(re.header).toEqual(d.header);
    expect(reBytes.subarray(-1000)).toEqual(A.bytes.subarray(-1000));
    // unaligned copies decode too
    const shifted = new Uint8Array(A.bytes.length + 3);
    shifted.set(A.bytes, 3);
    expect(decodeGrid(shifted.subarray(3)).hash).toBe(gA.hash);
    expect(registerGrid(A.bytes)).toBe(gA);
    expect(() => registerGrid(B.bytes, 'test-a')).toThrow(/different data/);
    expect(() => decodeGrid(gzipSync(A.bytes))).toThrow(/gzip/);
    const bad = A.bytes.slice();
    bad[0] ^= 1;
    expect(() => decodeGrid(bad)).toThrow(/magic/);
    expect(() => C(S.grid('no-such-grid'))).toThrow(/not registered/);
    expect(gridIdsOf(rootA, C(S.union(S.grid('test-b'), S.sphere([0, 0, 0], 1))))).toEqual(new Set(['test-a', 'test-b']));
  });

  it('loads from files (gzipped by default), gzip bytes and URLs into the same store', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'sdf-grid-'));
    try {
      const f = join(dir, 'a.bin');
      const n = saveGridFile(f, A.bytes);
      expect(n).toBeLessThan(A.bytes.length);
      const g = loadGridFile(f, 'test-a-file');
      expect(g.hash).toBe(gA.hash);
      expect(loadGridFile(f, 'test-a-file')).toBe(g);
      saveGridFile(join(dir, 'b.bin'), B.bytes, false);
      expect(loadGridFile(join(dir, 'b.bin'), 'test-b-file').hash).toBe(gB.hash);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
    const z = gzipSync(B.bytes);
    expect((await registerGridBytes(z, 'test-b-gz')).hash).toBe(gB.hash);
    const url = 'data:application/octet-stream;base64,' + Buffer.from(z).toString('base64');
    expect((await loadGridUrl(url, { id: 'test-b-url' })).hash).toBe(gB.hash);
    const p: V3 = [0.012, -0.02, 0.031];
    expect(evalD(C(S.grid('test-b-url')), ...p)).toBe(evalD(rootB, ...p));
  });

  it('travels to workers as decoded packs once (structured clone, or shared) and re-registers without decoding', () => {
    // the store holds packs: views of one buffer, the residuals decoded once
    expect(gA.packed).toBe(true);
    expect(gA.lip().max).toBeGreaterThanOrEqual(1);
    const list = structuredClone(gridBuffers(['test-a', 'test-b']));
    expect(list.map((g) => g.id)).toEqual(['test-a', 'test-b']);
    expect(list[0].lip).toBeInstanceOf(Float32Array);
    const pts: V3[] = surfacePoints(50, 4);
    const before = pts.map((p) => evalD(rootA, ...p));
    // a fresh "worker" store
    unregisterGrid('test-a');
    expect(hasGrid('test-a')).toBe(false);
    registerGridBuffers(list);
    registerGridBuffers(list);
    const g = getGrid('test-a');
    expect(g.packed).toBe(true);
    expect(g.buf).toBe(list[0].buf);
    // the shipped Lipschitz map, not a recomputed one
    expect(g.lipReady!.map).toBe(list[0].lip);
    const fresh = C(S.grid('test-a', { l: 'ball' }));
    expect(pts.map((p) => evalD(fresh, ...p))).toEqual(before);
    // registering the same data again decodes nothing: the asset bytes give back the registered pack
    expect(registerGrid(A.bytes, 'test-a')).toBe(g);
    // trees hold ids only: a compiled tree clones without the data
    const json = JSON.stringify(fresh);
    expect(json.length).toBeLessThan(400);
    expect(json).not.toContain('gd');
    // a pack in a SharedArrayBuffer (cross-origin isolated pages): shared, not copied, by a structured clone
    const sh = packGrid(gB, { shared: true, lip: true });
    expect(sh.buf).toBeInstanceOf(SharedArrayBuffer);
    const cl = structuredClone({ buf: sh.buf });
    expect(cl.buf).toBeInstanceOf(SharedArrayBuffer);
    const back = decodeGrid(cl.buf, 'test-b-shared');
    expect(back.lipReady!.max).toBe(gB.lip().max);
    for (const p of pts) expect(gridValueLocal(back, ...p)).toBe(gridValueLocal(gB, ...p));
  });
});

describe('SDF grid: field', () => {
  it('(1) is a lower bound of the baked distance up to the declared slack, inside, near and far', () => {
    const r = rng(1);
    let worst = -Infinity, n = 0;
    const H = gA.header;
    for (let t = 0; t < 30000; t++) {
      const k = t % 3;
      // in D, near the surface, and up to 0.5 m away
      const sp = k === 0 ? 1 : k === 1 ? 0.2 : 8;
      const c: V3 = [(H.lo[0] + H.hi[0]) / 2, (H.lo[1] + H.hi[1]) / 2, (H.lo[2] + H.hi[2]) / 2];
      const p: V3 = [c[0] + (r() - 0.5) * sp * (H.hi[0] - H.lo[0]), c[1] + (r() - 0.5) * sp * (H.hi[1] - H.lo[1]), c[2] + (r() - 0.5) * sp * (H.hi[2] - H.lo[2])];
      const over = evalD(rootA, ...p) - srcD(...p);
      if (over > worst) worst = over;
      n++;
    }
    for (const p of surfacePoints(3000, 2)) {
      const j: V3 = [p[0] + (r() - 0.5) * 0.004, p[1] + (r() - 0.5) * 0.004, p[2] + (r() - 0.5) * 0.004];
      worst = Math.max(worst, evalD(rootA, ...j) - srcD(...j), evalD(rootB, ...j) - srcD(...j));
    }
    expect(n).toBe(30000);
    expect(worst).toBeLessThanOrEqual(Math.max(gA.header.slack, gB.header.slack));
    // the steep grid bounds its own field
    let ws = -Infinity;
    for (let t = 0; t < 20000; t++) {
      const p: V3 = [(r() - 0.5) * 0.15, (r() - 0.5) * 0.15, (r() - 0.5) * 0.15];
      ws = Math.max(ws, evalD(rootC, ...p) - steep(...p));
    }
    expect(ws).toBeLessThanOrEqual(gC.header.slack);
  });

  it('(2) the zero set lies within each level\'s declared tolerance', () => {
    const err = [0, 0, 0], cnt = [0, 0, 0];
    for (const p of surfacePoints(6000, 3)) {
      const l = finestFull(gA, p);
      if (l < 0) continue;
      err[l] = Math.max(err[l], Math.abs(evalD(rootA, ...p)));
      cnt[l]++;
    }
    expect(cnt[1]).toBeGreaterThan(1000);
    expect(cnt[2]).toBeGreaterThan(1000);
    expect(cnt[0]).toBe(0); // level 1 covers the whole surface
    for (const l of [1, 2]) expect(err[l]).toBeLessThanOrEqual(gA.header.levels[l].tol!);
    let e0 = 0;
    for (const p of surfacePoints(3000, 5)) e0 = Math.max(e0, Math.abs(evalD(rootB, ...p)));
    expect(e0).toBeLessThanOrEqual(gB.header.levels[0].tol!);
    // errors shrink with the spacing
    expect(err[2]).toBeLessThan(err[1]);
    expect(err[1]).toBeLessThan(e0);
  });

  it('(3) primBatch, BatchEvaluator and the scalar twin are bit-identical to the scalar walk', () => {
    const r = rng(7);
    const N = 256;
    const X = new Float32Array(N), Y = new Float32Array(N), Z = new Float32Array(N), O = new Float32Array(N), O2 = new Float32Array(N);
    const placed = C(S.union(
      S.grid('test-a', { at: [0.3, 1.2, -0.1], m: euler(0.3, -0.7, 1.1) }),
      S.sphere([0.36, 1.25, -0.08], 0.02),
    ));
    const pl = (placed as { ch: CNode[] }).ch.find((c) => isCPrim(c) && c.k === 'grid') as CPrim;
    const be = new BatchEvaluator(new Float32Array(CH));
    let bad = 0;
    for (const [root, leaf, c] of [[rootA, leafOf(rootA), [0, 0, 0]], [placed, pl, [0.3, 1.2, -0.1]]] as [CNode, CPrim, V3][]) {
      for (let rep = 0; rep < 8; rep++) {
        const sp = [0.05, 0.12, 0.6][rep % 3];
        for (let i = 0; i < N; i++) { X[i] = c[0] + (r() - 0.5) * sp; Y[i] = c[1] + (r() - 0.5) * sp; Z[i] = c[2] + (r() - 0.5) * sp; }
        primBatch(leaf, X, Y, Z, N, O);
        be.dist(root, X, Y, Z, N, O2);
        for (let i = 0; i < N; i++) {
          const s = primDist(leaf, X[i], Y[i], Z[i]);
          if (s !== gridDist(leaf as CGrid, X[i], Y[i], Z[i])) bad++;
          if (!Object.is(O[i], Math.fround(s))) bad++;
          if (!Object.is(O2[i], Math.fround(evalD(root, X[i], Y[i], Z[i])))) bad++;
        }
      }
    }
    expect(bad).toBe(0);
    // walk (the first queries of a root) and twin (later ones) agree, distances and labels
    const pts = surfacePoints(300, 8).map((p) => [p[0] + 0.001, p[1] - 0.0005, p[2]] as V3);
    const tree = C(S.union(S.grid('test-a', { l: 'ball' }), S.sphere([0.2, 0, 0], 0.01)));
    const first = pts.map((p) => [evalD(tree, ...p), evalInfo(tree, ...p).lid]);
    const again = pts.map((p) => [evalD(tree, ...p), evalInfo(tree, ...p).lid]);
    expect(again).toEqual(first);
  });

  it('(4) prune, tools prune and cull keep values and signs with the declared Lipschitz bound', () => {
    const de = new DistEvaluator();
    const tree = C(S.union(
      S.grid('test-a', { at: [0.02, 0, 0], m: euler(0.4, 0.2, -0.3) }),
      S.grid('test-steep', { at: [-0.07, 0.05, 0] }),
      S.capsule([0.05, -0.06, 0], [0.09, -0.05, 0.02], 0.006),
    ));
    expect(treeGridLipschitz(tree)).toBe(Math.max(gA.L, gC.L));
    const reducers: [string, (n: CNode, q: Box, m: number) => CNode | 'EMPTY' | 'FULL'][] = [
      ['cull', cull], ['prune', prunePlain], ['tools prune', pruneTools],
    ];
    const r = rng(11);
    const n = 48;
    const X = new Float32Array(n), Y = new Float32Array(n), Z = new Float32Array(n), F = new Float32Array(n), V = new Float32Array(n);
    for (const [name, reduce] of reducers) {
      let bad = 0, compared = 0, empties = 0;
      for (let t = 0; t < 1500; t++) {
        const h = 0.001 + 0.03 * r() ** 2;
        const c = [(r() * 2 - 1) * 0.12, (r() * 2 - 1) * 0.1, (r() * 2 - 1) * 0.06];
        const box: Box = [c[0] - h, c[1] - h, c[2] - h, c[0] + h, c[1] + h, c[2] + h];
        const m = 0.0005 + 0.01 * r();
        const p = reduce(tree, box, m);
        for (let i = 0; i < n; i++) { X[i] = box[0] + r() * 2 * h; Y[i] = box[1] + r() * 2 * h; Z[i] = box[2] + r() * 2 * h; }
        de.dist(tree, X, Y, Z, n, F);
        const empty = p === EMPTY, full = p === FULL;
        if (empty) empties++;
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
      expect(empties).toBeGreaterThan(200);
    }
  });

  it('(5) labels come from the palette: point-dependent, harvested, overridable, relabelled by mirrorX', () => {
    const leaf = leafOf(rootA);
    expect(leaf.lids).toBeDefined();
    expect(labelIds(rootA)).toEqual(new Set([1, 2, 3, 4]));
    let exact = 0, agree = 0, total = 0;
    for (const p of surfacePoints(3000, 9)) {
      const lid = evalInfo(rootA, ...p).lid;
      // the stored sample: nearest sample of the finest level present with labels
      const pr = gridProbe(gA, ...p);
      let l = pr.length - 1;
      while (l > 0 && !pr[l].present) l--;
      const h = gA.levels[l].h, lo = gA.header.lo;
      const q = [0, 1, 2].map((a) => lo[a] + Math.round((p[a] - lo[a]) / h) * h) as V3;
      if (lid !== Math.max(1, LABELS.indexOf(srcLabel(...q) ?? 'ball'))) exact++;
      if (lid === evalInfo(src, ...p).lid) agree++;
      total++;
    }
    expect(exact).toBe(0);
    expect(agree / total).toBeGreaterThan(0.9);
    // an enclosing label overrides the palette
    const over = C(S.tag(S.grid('test-a'), undefined, 'slab'));
    expect(leafOf(over).lids).toBeUndefined();
    expect(evalInfo(over, -0.035, 0, 0).lid).toBe(2);
    // mirrored with a label map: the palette is relabelled, the field mirrored
    const mir = C(S.mirrorX(S.grid('test-a', { l: 'ball' }), { ball: 'ball_l' }));
    expect(labelIds(mir)).toEqual(new Set([5, 2, 3, 4]));
    for (const p of surfacePoints(200, 10)) {
      const a = evalInfo(rootA, ...p), b = evalInfo(mir, -p[0], p[1], p[2]);
      expect(b.d).toBeCloseTo(a.d, 12);
      expect(b.lid).toBe(a.lid === 1 ? 5 : a.lid);
    }
  });

  it('(6) levels cross-fade continuously: the certified bound holds through the fades', () => {
    const L = gA.L * (1 + 1e-9);
    let steps = 0, fades = 0, worst = 0;
    const r = rng(12);
    // radial lines from the surface out through level 1's band edge, and lines across level 2's
    // region boundary (x = 0) along the surface
    const lines: [V3, V3][] = [];
    for (const p of surfacePoints(150, 13)) {
      const e = 1e-6;
      const g: V3 = [srcD(p[0] + e, p[1], p[2]) - srcD(p[0] - e, p[1], p[2]), srcD(p[0], p[1] + e, p[2]) - srcD(p[0], p[1] - e, p[2]), srcD(p[0], p[1], p[2] + e) - srcD(p[0], p[1], p[2] - e)];
      const gl = Math.hypot(...g);
      lines.push([[p[0] - 0.002 * g[0] / gl, p[1] - 0.002 * g[1] / gl, p[2] - 0.002 * g[2] / gl], [p[0] + 0.03 * g[0] / gl, p[1] + 0.03 * g[1] / gl, p[2] + 0.03 * g[2] / gl]]);
    }
    for (let t = 0; t < 150; t++) {
      // along the ball's surface near x = 0, inside the region's y / z range (diagonal directions)
      const th = Math.PI / 4 + Math.floor(r() * 4) * (Math.PI / 2) + (r() - 0.5) * 0.1;
      const y = 0.035 * Math.cos(th), z = 0.035 * Math.sin(th);
      lines.push([[-0.012, y, z], [0.012, y, z]]);
      lines.push([[REGION[3] - 0.004, 0.005 + (r() - 0.5) * 0.004, (r() - 0.5) * 0.01], [REGION[3] + 0.006, 0.005, 0]]);
    }
    for (const [a, b] of lines) {
      const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      const k = Math.ceil(len / 5e-5);
      let prev = evalD(rootA, ...a);
      let sawFade = false;
      for (let i = 1; i <= k; i++) {
        const s = i / k;
        const p: V3 = [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s];
        const v = evalD(rootA, ...p);
        const ratio = Math.abs(v - prev) / (len / k);
        worst = Math.max(worst, ratio);
        if (Math.abs(v - prev) > L * (len / k) + 1e-12) steps++;
        prev = v;
        if (!sawFade && gridProbe(gA, ...p).some((q) => q.present && q.w > 0 && q.w < 1)) sawFade = true;
      }
      if (sawFade) fades++;
    }
    expect(steps).toBe(0);
    expect(fades).toBeGreaterThan(150);
    expect(worst).toBeLessThanOrEqual(L);
    // random close pairs anywhere (inside D, near, beyond)
    let bad = 0;
    for (let t = 0; t < 40000; t++) {
      const p: V3 = [(r() - 0.5) * 0.25, (r() - 0.5) * 0.25, (r() - 0.5) * 0.25];
      const d = 0.003 * r();
      const u = [r() - 0.5, r() - 0.5, r() - 0.5], ul = Math.hypot(...u) || 1;
      const q: V3 = [p[0] + (d * u[0]) / ul, p[1] + (d * u[1]) / ul, p[2] + (d * u[2]) / ul];
      for (const [g, root] of [[gA, rootA], [gC, rootC]] as [GridData, CNode][]) {
        if (Math.abs(evalD(root, ...p) - evalD(root, ...q)) > g.L * (1 + 1e-9) * Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) + 1e-12) bad++;
      }
    }
    expect(bad).toBe(0);
  });

  it('(7) far field: continuous across the domain boundary, ≥ the distance to the surface box', () => {
    const H = gA.header, L = gA.L * (1 + 1e-9);
    const r = rng(14);
    let bad = 0, crossed = 0;
    for (let t = 0; t < 300; t++) {
      // from inside D out across its boundary, 30 cm far
      const a: V3 = [(r() - 0.5) * 0.06, (r() - 0.5) * 0.06, (r() - 0.5) * 0.06];
      const u = [r() - 0.5, r() - 0.5, r() - 0.5], ul = Math.hypot(...u);
      const b: V3 = [a[0] + (0.3 * u[0]) / ul, a[1] + (0.3 * u[1]) / ul, a[2] + (0.3 * u[2]) / ul];
      const k = 4000;
      let prev = evalD(rootA, ...a), inside = true;
      for (let i = 1; i <= k; i++) {
        const s = i / k;
        const p: V3 = [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s];
        const v = evalD(rootA, ...p);
        if (Math.abs(v - prev) > L * (0.3 / k) + 1e-12) bad++;
        prev = v;
        const inD = p.every((c, j) => c >= H.lo[j] && c <= H.hi[j]);
        if (inside && !inD) { crossed++; inside = false; }
        // outside the surface box: at least the distance to it
        const bb = H.bb;
        const gx = Math.max(bb[0] - p[0], p[0] - bb[3], 0), gy = Math.max(bb[1] - p[1], p[1] - bb[4], 0), gz = Math.max(bb[2] - p[2], p[2] - bb[5], 0);
        const bd = Math.hypot(gx, gy, gz);
        if (bd > 0 && v < bd - 1e-15) bad++;
      }
    }
    expect(crossed).toBe(300);
    expect(bad).toBe(0);
    // far away the field still bounds the distance from below, and grows like it
    for (const p of [[2, 0, 0], [0, -3, 1], [0.5, 0.5, 0.5]] as V3[]) {
      const v = evalD(rootA, ...p), d = srcD(...p);
      expect(v).toBeLessThanOrEqual(d + gA.header.slack);
      expect(v).toBeGreaterThan(d - 0.1);
    }
    // gridValueLocal is the same field (no placement)
    expect(gridValueLocal(gA, 0.3, 0.1, -0.2)).toBe(evalD(rootA, 0.3, 0.1, -0.2));
  });
});

describe('SDF grid: placement, mesher, defaults', () => {
  it('rigid placement only: translate, mirrorX and rotations map the field; scaling and shear throw', () => {
    const g = S.grid('test-a', { l: 'ball' });
    const d: V3 = [0.1, -0.2, 0.3];
    const t = C(S.translate(g, d));
    const R: M3 = euler(0.5, -0.2, 0.9);
    const rot = (p: V3): V3 => [R[0] * p[0] + R[1] * p[1] + R[2] * p[2], R[3] * p[0] + R[4] * p[1] + R[5] * p[2], R[6] * p[0] + R[7] * p[1] + R[8] * p[2]];
    // m ↦ m·Rᵀ: local = m·Rᵀ·(R p − R at)
    const mulT = (m: M3): M3 => {
      const o = new Array(9).fill(0) as number[];
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[3 * i + j] += m[3 * i + k] * R[3 * j + k];
      return o as unknown as M3;
    };
    const rotated = C(S.mapNode(S.translate(g, d), rot, (m) => mulT(m ?? [1, 0, 0, 0, 1, 0, 0, 0, 1])));
    const mir = C(S.mirrorX(S.translate(g, d)));
    for (const p of surfacePoints(100, 15)) {
      const v = evalD(rootA, ...p);
      const q: V3 = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
      expect(evalD(t, ...q)).toBeCloseTo(v, 12);
      expect(evalD(rotated, ...rot(q))).toBeCloseTo(v, 12);
      expect(evalD(mir, -q[0], q[1], q[2])).toBeCloseTo(v, 12);
    }
    // boxes follow the placement
    const bb = (rotated as CPrim).bb;
    for (const p of surfacePoints(100, 16)) {
      const w = rot([p[0] + d[0], p[1] + d[1], p[2] + d[2]]);
      expect(w[0] >= bb[0] && w[0] <= bb[3] && w[1] >= bb[1] && w[1] <= bb[4] && w[2] >= bb[2] && w[2] <= bb[5]).toBe(true);
    }
    expect(() => S.mapNode(g, (p) => [2 * p[0], 2 * p[1], 2 * p[2]], (m) => m, undefined, (s) => 2 * s)).toThrow(/rigid/);
    expect(() => S.mapNode(g, (p) => [p[0] + 0.3 * p[1], p[1], p[2]], (m) => m)).toThrow(/rigid/);
    expect(() => S.grid('test-a', { m: [2, 0, 0, 0, 1, 0, 0, 0, 1] })).toThrow(/orthonormal/);
  });

  it('meshes a grid leaf: vertices on the baked surface (Lipschitz 1 and 2 grids)', () => {
    const channels = new Float32Array(CH);
    channels.set([0.5, 0.5, 0.5, 0.6, 0.1, 0.2], 0);
    const m = new ChunkMesher(channels, new Uint8Array([0]));
    const cell = 0.128 / 32;
    const r = m.meshLayer(rootA, [-0.064, -0.064, -0.064], 0.128, 32);
    expect(r.mesh).not.toBeNull();
    const mesh = r.mesh!;
    expect(mesh.vertexCount).toBeGreaterThan(500);
    // (surface nets: a few vertices on the creases of the cut sphere lie farther off)
    let worst = 0, off = 0;
    for (let v = 0; v < mesh.vertexCount; v++) {
      const p: V3 = [-0.064 + mesh.position[3 * v], -0.064 + mesh.position[3 * v + 1], -0.064 + mesh.position[3 * v + 2]];
      const e = Math.abs(srcD(...p));
      worst = Math.max(worst, e);
      if (e > 0.1 * cell) off++;
    }
    expect(worst).toBeLessThan(0.5 * cell);
    expect(off / mesh.vertexCount).toBeLessThan(0.05);
    const rc = m.meshLayer(rootC, [-0.04, -0.04, -0.04], 0.08, 32);
    expect(rc.mesh).not.toBeNull();
    let wc = 0;
    for (let v = 0; v < rc.mesh!.vertexCount; v++) {
      const p = [0, 1, 2].map((a) => -0.04 + rc.mesh!.position[3 * v + a]);
      wc = Math.max(wc, Math.abs(Math.hypot(p[0], p[1], p[2]) - 0.03));
    }
    expect(rc.mesh!.vertexCount).toBeGreaterThan(500);
    expect(wc).toBeLessThan(0.1 * 0.08 / 32);
  });

  it('changes nothing without grids: Lipschitz 1, the mesher\'s constants, inflate / fibres', () => {
    const plain = C(S.union(S.sphere([0, 0, 0], 0.1), S.box([0.1, 0, 0], [0.02, 0.02, 0.02])));
    expect(treeGridLipschitz(plain)).toBe(1);
    expect(emptyFactor(1)).toBe(EMPTY_FACTOR);
    expect(emptyFactor(1.5)).toBe(EMPTY_FACTOR);
    expect(marginCells(1)).toBe(1.5);
    expect(marginCells(2)).toBeGreaterThan(emptyFactor(2));
    expect(gridIdsOf(plain).size).toBe(0);
    // the sample layout constant (format doc)
    expect(BS3).toBe(729);
  });
});

describe('SDF grid: local Lipschitz map (sdf/gridLip.ts)', () => {
  it('bounds |F(p) − F(q)| / |p − q| over every box, at most the global bound, tighter away from the steep parts', () => {
    const r = rng(31);
    let bad = 0, tighter = 0, n = 0;
    for (const [g, root] of [[gA, rootA], [gC, rootC]] as [GridData, CNode][]) {
      const lip = g.lip();
      // (float32 entries rounded up)
      expect(lip.max).toBeLessThanOrEqual(g.L * (1 + 1e-5));
      // the same certificate as the baker's (fewer cells): its largest entry is the global bound's order
      expect(lip.max).toBeGreaterThan(0.8 * g.L);
      expect(computeGridLip(g).max).toBe(lip.max);
      const leaf = leafOf(root);
      for (let t = 0; t < 3000; t++) {
        // a box of 1 mm … 6 cm anywhere around the grid (inside D, across ∂D, beyond), two points in it
        const c: V3 = [(r() - 0.5) * 0.16, (r() - 0.5) * 0.16, (r() - 0.5) * 0.16], e = 0.0005 + 0.03 * r() ** 2;
        const box: Box = [c[0] - e, c[1] - e, c[2] - e, c[0] + e, c[1] + e, c[2] + e];
        const Lb = gridLeafLip(leaf, ...box);
        expect(Lb).toBeLessThanOrEqual(g.L);
        expect(Lb).toBeGreaterThanOrEqual(1);
        if (Lb < g.L * 0.9) tighter++;
        for (let k = 0; k < 10; k++) {
          const p: V3 = [box[0] + 2 * e * r(), box[1] + 2 * e * r(), box[2] + 2 * e * r()];
          const q: V3 = [box[0] + 2 * e * r(), box[1] + 2 * e * r(), box[2] + 2 * e * r()];
          const d = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
          n++;
          if (Math.abs(evalD(root, ...p) - evalD(root, ...q)) > Lb * (1 + 1e-9) * d + 1e-12) bad++;
        }
      }
    }
    expect(n).toBe(60000);
    expect(bad).toBe(0);
    expect(tighter).toBeGreaterThan(1000);
    // fine segments through the fades of the multi-level grid, against the bound of each segment's box
    let segBad = 0;
    for (const p of surfacePoints(200, 32)) {
      const u = [r() - 0.5, r() - 0.5, r() - 0.5], ul = Math.hypot(...u);
      const b: V3 = [p[0] + (0.01 * u[0]) / ul, p[1] + (0.01 * u[1]) / ul, p[2] + (0.01 * u[2]) / ul];
      const box: Box = [Math.min(p[0], b[0]), Math.min(p[1], b[1]), Math.min(p[2], b[2]), Math.max(p[0], b[0]), Math.max(p[1], b[1]), Math.max(p[2], b[2])];
      const Lb = gridLeafLip(leafOf(rootA), ...box) * (1 + 1e-9);
      const k = 400;
      let prev = evalD(rootA, ...p);
      for (let i = 1; i <= k; i++) {
        const s = i / k;
        const v = evalD(rootA, p[0] + (b[0] - p[0]) * s, p[1] + (b[1] - p[1]) * s, p[2] + (b[2] - p[2]) * s);
        if (Math.abs(v - prev) > Lb * (0.01 / k) + 1e-12) segBad++;
        prev = v;
      }
    }
    expect(segBad).toBe(0);
  });

  it('places with the leaf (translate, rotation) and counts leaves under warps at their global bound', () => {
    const R: M3 = euler(0.4, 0.3, -0.7);
    const d: V3 = [0.2, -0.1, 0.05];
    const placed = leafOf(C(S.grid('test-steep', { at: d, m: R })));
    const r = rng(33);
    for (let t = 0; t < 500; t++) {
      const c: V3 = [d[0] + (r() - 0.5) * 0.1, d[1] + (r() - 0.5) * 0.1, d[2] + (r() - 0.5) * 0.1], e = 0.001 + 0.01 * r();
      const box: Box = [c[0] - e, c[1] - e, c[2] - e, c[0] + e, c[1] + e, c[2] + e];
      const Lb = gridLeafLip(placed, ...box);
      for (let k = 0; k < 5; k++) {
        const p: V3 = [box[0] + 2 * e * r(), box[1] + 2 * e * r(), box[2] + 2 * e * r()];
        const q: V3 = [box[0] + 2 * e * r(), box[1] + 2 * e * r(), box[2] + 2 * e * r()];
        expect(Math.abs(gridDist(placed, ...p) - gridDist(placed, ...q))).toBeLessThanOrEqual(Lb * (1 + 1e-9) * Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) + 1e-12);
      }
    }
    // the steep grid: 2 outside its sphere, 1 inside it (away from the centre's kink)
    expect(gridLeafLip(leafOf(rootC), 0.008, -0.003, -0.003, 0.016, 0.003, 0.003)).toBeLessThan(1.5);
    expect(gridLeafLip(leafOf(rootC), 0.035, -0.002, -0.002, 0.04, 0.002, 0.002)).toBeGreaterThan(1.9);
    // trees: the largest over their grid leaves in the box; off: the global bounds
    const tree = C(S.union(S.grid('test-steep'), S.translate(S.grid('test-a'), [0.5, 0, 0])));
    const box: Box = [0.008, -0.003, -0.003, 0.016, 0.003, 0.003];
    const leaves = [leafOf(C(S.grid('test-steep'))), leafOf(C(S.translate(S.grid('test-a'), [0.5, 0, 0])))];
    expect(treeGridLipschitzIn(tree, box)).toBe(Math.max(...leaves.map((l) => gridLeafLip(l, ...box))));
    expect(treeGridLipschitzIn(tree, box)).toBeLessThan(Math.max(gA.L, gC.L));
    expect(treeGridLipschitz(tree)).toBe(Math.max(gA.L, gC.L));
    // under a warp the leaf is evaluated in the warp's space: the S box says nothing, its global bound counts
    expect(treeGridLipschitzIn(C(S.warp(S.grid('test-steep'), IDENTITY_MAP)), box)).toBe(gC.L);
    setLocalGridLip(false);
    try {
      expect(treeGridLipschitzIn(tree, box)).toBe(Math.max(gA.L, gC.L));
    } finally {
      setLocalGridLip(true);
    }
  });

  it('the mesher meshes the same with the local bounds as with the global ones', () => {
    const channels = new Float32Array(CH);
    channels.set([0.5, 0.5, 0.5, 0.6, 0.1, 0.2], 0);
    const mesh = (local: boolean) => {
      setLocalGridLip(local);
      try {
        const m = new ChunkMesher(channels, new Uint8Array([0]));
        const out: (number[] | null)[] = [];
        // (the empty flag may differ: a node the local bound proves empty, the global one meshes to nothing)
        for (const [root, o, size] of [[rootA, -0.064, 0.128], [rootA, -0.02, 0.02], [rootA, 0.01, 0.03], [rootC, -0.04, 0.08], [rootC, 0.02, 0.016]] as [CNode, number, number][]) {
          const res = m.meshLayer(root, [o, o, o], size, 24);
          out.push(res.mesh ? Array.from(res.mesh.position) : null);
        }
        return out;
      } finally {
        setLocalGridLip(true);
      }
    };
    const a = mesh(true), b = mesh(false);
    expect(a.filter((x) => x).length).toBeGreaterThan(2);
    expect(a).toEqual(b);
  });
});

describe('SDF grid: baker input checks', () => {
  it('rejects a box that does not contain the solid (the surface-box term would break the lower bound)', () => {
    const f = (x: number, y: number, z: number) => Math.hypot(x, y, z) - 0.03;
    expect(() => bakeGrid({ id: 'test-badbox', field: f, box: [-0.03, -0.03, -0.02, 0.03, 0.03, 0.02], h0: 0.004, levels: [] }))
      .toThrow(/box must contain the solid/);
  });
});
