import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import { evalD } from '../src/sdf/evalScalar';
import { CH } from '../src/sdf/evalBatch';
import type { CNode, SdfNode, V3 } from '../src/sdf/types';
import { ChunkMesher, DEPTH_CAP, EXPOSE_CELLS, EXPOSE_MIN, FACE_CLASSES, INDEX_CLASSES, INTERIOR, OCC_CAP, OPEN_EPS, OPEN_NONE, OPEN_SURFACE, newTiming, type ChunkMeshData } from '../src/meshing/chunkMesher';
import { ChunkMesh } from '../src/meshing/chunkMesh';
import { transferables, type MeshResponse } from '../src/meshing/protocol';

const resolver = { tissue: () => 0, label: () => 0 };
const C = (n: SdfNode): CNode => compile(n, resolver);
const channels = new Float32Array(CH).fill(0.5);
const patterns = new Uint8Array([0]);

/** World position of vertex v. */
const wpos = (m: ChunkMeshData, min: V3, v: number): V3 =>
  [min[0] + m.position[v * 3], min[1] + m.position[v * 3 + 1], min[2] + m.position[v * 3 + 2]];

const clampCap = (d: number): number => Math.max(-DEPTH_CAP, Math.min(DEPTH_CAP, d));

describe('hull depth per vertex (aDepth)', () => {
  // a lumpy "body": blended spheres, so the hull tree has several leaves and culls per block
  const hull = C(S.smooth(0.02, S.sphere([0, 0, 0], 0.1), S.sphere([0.09, 0.03, 0], 0.05), S.sphere([-0.05, -0.08, 0.02], 0.04)));
  // a solid rod from deep inside the body to well outside it
  const rod = C(S.capsule([-0.02, 0.0, 0.0], [0.22, 0.01, 0.0], 0.012));

  it('equals the clamped signed hull distance at every vertex (inside, across the skin, outside)', () => {
    const m = new ChunkMesher(channels, patterns, 0, hull);
    for (const [min, size, res] of [[[-0.04, -0.06, -0.06], 0.3, 32], [[0.08, -0.02, -0.02], 0.04, 24], [[0.0, -0.01, -0.01], 0.02, 16]] as [V3, number, number][]) {
      const r = m.meshLayer(rod, min, size, res).mesh!;
      expect(r.depth).toBeInstanceOf(Float32Array);
      expect(r.depth.length).toBe(r.vertexCount);
      let lo = Infinity, hi = -Infinity;
      for (let v = 0; v < r.vertexCount; v++) {
        const p = wpos(r, min, v);
        const want = clampCap(evalD(hull, p[0], p[1], p[2]));
        expect(Math.abs(r.depth[v] - want)).toBeLessThan(2e-6);
        lo = Math.min(lo, r.depth[v]);
        hi = Math.max(hi, r.depth[v]);
      }
      if (size === 0.3) {
        // the big chunk spans the whole range: clamped deep inside and far outside, exact across the skin
        expect(lo).toBe(Math.fround(-DEPTH_CAP));
        expect(hi).toBe(Math.fround(DEPTH_CAP));
      }
    }
  });

  it('chunks provably beyond the cap get ±DEPTH_CAP without evaluation; no hull → +DEPTH_CAP', () => {
    const m = new ChunkMesher(channels, patterns, 0, hull);
    const far = C(S.sphere([0.4, 0, 0], 0.01));
    const deep = C(S.sphere([-0.02, 0.01, 0], 0.006));
    const t = newTiming();
    const a = m.meshLayer(far, [0.38, -0.02, -0.02], 0.04, 16, t).mesh!;
    const b = m.meshLayer(deep, [-0.03, 0, -0.01], 0.02, 16, t).mesh!;
    expect(t.evalsDepth).toBe(0);
    expect(Array.from(new Set(a.depth))).toEqual([Math.fround(DEPTH_CAP)]);
    expect(Array.from(new Set(b.depth))).toEqual([Math.fround(-DEPTH_CAP)]);
    const c = new ChunkMesher(channels, patterns).meshLayer(rod, [0.08, -0.02, -0.02], 0.04, 16).mesh!;
    expect(Array.from(new Set(c.depth))).toEqual([Math.fround(DEPTH_CAP)]);
  });

  it('the occlusion hull maximum taken from the depths matches the generic evaluation', () => {
    const lumen = C(S.capsule([0.05, -0.1, 0], [0.05, 0.1, 0], 0.004));
    for (const [min, size, res] of [[[0.08, -0.02, -0.02], 0.04, 24], [[-0.03, 0, -0.01], 0.02, 16], [[0.02, -0.02, -0.02], 0.04, 16]] as [V3, number, number][]) {
      const withHull = new ChunkMesher(channels, patterns, 0, hull, 0, [hull, lumen]).meshLayer(rod, min, size, res).mesh!;
      const generic = new ChunkMesher(channels, patterns, 0, null, 0, [hull, lumen]).meshLayer(rod, min, size, res).mesh!;
      const cell = size / res, M = OCC_CAP * cell;
      let hmax = -Infinity;
      for (let v = 0; v < withHull.vertexCount; v++) {
        const p = wpos(withHull, min, v);
        hmax = Math.max(hmax, evalD(hull, p[0], p[1], p[2]));
      }
      expect(withHull.occ![0]).toBeCloseTo(Math.max(-M, Math.min(M, hmax)), 6);
      // the generic path stops once the maximum is within OCC_NEAR cells of the skin
      if (hmax < -0.25 * cell) expect(generic.occ![0]).toBeCloseTo(withHull.occ![0], 6);
      else expect(generic.occ![0]).toBeGreaterThanOrEqual(-0.25 * cell - 1e-9);
      expect(withHull.occ![1]).toBeCloseTo(generic.occ![1], 6);
    }
  });

  it('becomes the aDepth attribute of the chunk mesh, is transferred and counted in its bytes', () => {
    const min: V3 = [0.08, -0.02, -0.02];
    const data = new ChunkMesher(channels, patterns, 0, hull).meshLayer(rod, min, 0.04, 16).mesh!;
    const msg: MeshResponse = { type: 'result', id: 1, res: 16, results: [{ layer: 'organs', empty: false, mesh: data }], ms: 0 };
    expect(transferables(msg)).toContain(data.depth.buffer);
    const c = new ChunkMesh(data, min, 16, 'organs', new THREE.MeshBasicMaterial());
    const a = c.geometry.getAttribute('aDepth') as THREE.BufferAttribute;
    expect(a.itemSize).toBe(1);
    expect(a.count).toBe(data.vertexCount);
    expect(a.array).toBe(data.depth);
    const sum = data.position.byteLength + data.normal.byteLength + data.color.byteLength + data.mat.byteLength + data.depth.byteLength;
    expect(c.bytes).toBeGreaterThan(sum + data.index.byteLength);
  });
});

describe('exposure: interior faces (deep below the hull, away from every lumen)', () => {
  const hull = C(S.sphere([0, 0, 0], 0.1));
  const lumen = C(S.capsule([0.05, -0.1, 0], [0.05, 0.1, 0], 0.004));
  // a thick wall around the lumen: inner surface exposed (in the lumen), outer surface interior
  const wall = C(S.subtract(S.capsule([0.05, -0.1, 0], [0.05, 0.1, 0], 0.012), S.capsule([0.05, -0.1, 0], [0.05, 0.1, 0], 0.004)));
  const deep = C(S.sphere([-0.03, 0, 0], 0.01));
  const nearSkin = C(S.sphere([-0.03, 0.085, 0], 0.01));
  const mesher = new ChunkMesher(channels, patterns, 0, hull, 0, [hull, lumen], true);
  const counts = (m: ChunkMeshData) => {
    const cs = m.classStart;
    return { exposed: cs[FACE_CLASSES], interior: cs[INDEX_CLASSES] - cs[FACE_CLASSES] };
  };

  it('a surface deep in the body far from the lumens is all interior; one near the skin is exposed', () => {
    const a = mesher.meshLayer(deep, [-0.05, -0.02, -0.02], 0.04, 16).mesh!;
    expect(counts(a).exposed).toBe(0);
    expect(counts(a).interior).toBe(a.index.length);
    const b = mesher.meshLayer(nearSkin, [-0.05, 0.065, -0.02], 0.04, 16).mesh!;
    expect(counts(b).exposed).toBeGreaterThan(0);
  });

  it('a skin surface a few tenths of a millimetre below the hull stays exposed at fine cells', () => {
    // 0.3 mm below the hull, meshed at 0.17 mm cells (1.5 cells = 0.25 mm): it must not vanish
    const skin = C(S.sphere([0, 0, 0], 0.0997));
    const m = mesher.meshLayer(skin, [0.096, -0.002, -0.002], 0.004, 24).mesh!;
    expect(m.index.length).toBeGreaterThan(0);
    expect(counts(m).interior).toBe(0);
    expect(EXPOSE_MIN).toBeLessThan(0.004); // the inner side of the 4 mm skin shell stays interior
  });

  it('classifies each face by its vertices: interior only when all are beyond EXPOSE_CELLS cells', () => {
    const min: V3 = [0.03, -0.02, -0.02], size = 0.04, res = 24, E = Math.max((EXPOSE_CELLS * size) / res, EXPOSE_MIN);
    const m = mesher.meshLayer(wall, min, size, res).mesh!;
    const { exposed, interior } = counts(m);
    expect(exposed).toBeGreaterThan(0);
    expect(interior).toBeGreaterThan(0);
    const isInterior = (v: number) => {
      const p = wpos(m, min, v);
      return evalD(hull, p[0], p[1], p[2]) < -E && evalD(lumen, p[0], p[1], p[2]) > E;
    };
    // allow float rounding at the threshold: a vertex within 1e-6 of E may go either way
    const margin = (v: number) => {
      const p = wpos(m, min, v);
      return Math.abs(evalD(lumen, p[0], p[1], p[2]) - E) < 1e-6;
    };
    for (let i = 0; i < m.index.length; i += 3) {
      const tri = [m.index[i], m.index[i + 1], m.index[i + 2]];
      if (tri.some(margin)) continue;
      const inInterior = i >= m.classStart[FACE_CLASSES];
      // a triangle is half a quad: interior quads have all four vertices interior
      if (inInterior) expect(tri.every(isInterior)).toBe(true);
    }
    // the inner (lumen) surface is exposed, the outer surface interior
    for (let i = 0; i < m.classStart[1]; i += 3) {
      const p = wpos(m, min, m.index[i]);
      expect(evalD(lumen, p[0], p[1], p[2])).toBeLessThan(0.006);
    }
  });

  it('ChunkMesh draws interior faces only on request; without exposure every face is exposed', () => {
    const min: V3 = [0.03, -0.02, -0.02];
    const data = mesher.meshLayer(wall, min, 0.04, 24).mesh!;
    const c = new ChunkMesh(data, min, 24, 'organs', new THREE.MeshBasicMaterial());
    const all = data.classStart[1] + data.classStart[INTERIOR + 1] - data.classStart[INTERIOR];
    expect(c.triangles).toBe(all / 3);
    expect(c.coreTriangles(true)).toBe(all / 3);
    expect(c.coreTriangles(false)).toBe(data.classStart[1] / 3);
    c.setClasses(0, false);
    expect(c.triangles).toBe(data.classStart[1] / 3);
    c.setClasses(0xfe, true);
    expect(c.triangles).toBe(data.index.length / 3);
    c.setClasses(0xfe, false);
    expect(c.triangles).toBe(data.classStart[FACE_CLASSES] / 3);
    const plain = new ChunkMesher(channels, patterns, 0, hull, 0, [hull, lumen]).meshLayer(wall, min, 0.04, 24).mesh!;
    expect(plain.classStart[INDEX_CLASSES]).toBe(plain.classStart[FACE_CLASSES]);
    expect(plain.index.length).toBe(data.index.length);
  });
});

describe('opening attribute per vertex (aOpen = 2 + n · ĝ)', () => {
  // a spherical "body" with a hollow: the outer skin faces out (3), the inner wall into the body (1)
  const hull = C(S.sphere([0, 0, 0], 0.04));
  const shell = C(S.subtract(S.sphere([0, 0, 0], 0.035), S.sphere([0, 0, 0], 0.025)));
  // a nostril-like pit in the skin: its floor faces outwards again, its side walls sideways
  const pitted = C(S.subtract(S.sphere([0, 0, 0], 0.04), S.capsule([0, 0, 0.05], [0, 0, 0.034], 0.004)));

  it('equals 2 + clamp(n · ĝ, −1, 1) with the analytic hull gradient of a sphere', () => {
    const min: V3 = [-0.045, -0.045, -0.045];
    const m = new ChunkMesher(channels, patterns, 0, hull).meshLayer(shell, min, 0.09, 40).mesh!;
    expect(m.open).toBeInstanceOf(Float32Array);
    expect(m.open.length).toBe(m.vertexCount);
    let outer = 0, inner = 0, worst = 0;
    for (let v = 0; v < m.vertexCount; v++) {
      const p = wpos(m, min, v), r = Math.hypot(p[0], p[1], p[2]);
      const c = (m.normal[v * 3] * p[0] + m.normal[v * 3 + 1] * p[1] + m.normal[v * 3 + 2] * p[2]) / r;
      const want = 2 + Math.max(-1, Math.min(1, c));
      worst = Math.max(worst, Math.abs(m.open[v] - want));
      if (r > 0.03) { outer++; expect(m.open[v]).toBeGreaterThan(2.99); } else { inner++; expect(m.open[v]).toBeLessThan(1.01); }
    }
    expect(worst).toBeLessThan(2e-3);
    expect(outer).toBeGreaterThan(100);
    expect(inner).toBeGreaterThan(100);
  });

  it('tells the inside of an opening from the skin around it', () => {
    const min: V3 = [-0.01, -0.01, 0.03];
    const t = newTiming();
    const m = new ChunkMesher(channels, patterns, 0, hull).meshLayer(pitted, min, 0.02, 32, t).mesh!;
    expect(t.evalsOpen).toBeGreaterThan(0);
    let walls = 0, skin = 0, floor = 0, onHull = 0;
    for (let v = 0; v < m.vertexCount; v++) {
      const p = wpos(m, min, v), rr = Math.hypot(p[0], p[1]);
      // the skin itself (on the hull, where the renderer fades the orientation term out): no taps
      if (m.depth[v] > -OPEN_SURFACE) { onHull++; expect(m.open[v]).toBe(OPEN_NONE); continue; }
      if (rr > 0.0045 && Math.hypot(p[0], p[1], p[2]) > 0.0399) { skin++; expect(m.open[v]).toBeGreaterThan(2.95); }
      else if (rr > 0.0038 && rr < 0.0042 && p[2] > 0.035 && p[2] < 0.038) { walls++; expect(Math.abs(m.open[v] - 2)).toBeLessThan(0.25); }
      else if (rr < 0.001 && p[2] < 0.0305) { floor++; expect(m.open[v]).toBeGreaterThan(2.9); }
      // everywhere: the analytic gradient of the spherical hull (one-sided taps OPEN_EPS away: the
      // direction errs by up to ≈ OPEN_EPS / radius, which shows on surfaces seen edge-on)
      const r = Math.hypot(p[0], p[1], p[2]);
      const c = (m.normal[v * 3] * p[0] + m.normal[v * 3 + 1] * p[1] + m.normal[v * 3 + 2] * p[2]) / r;
      expect(Math.abs(m.open[v] - (2 + c))).toBeLessThan(OPEN_EPS / r);
    }
    // (the skin around the pit lies on the hull: every vertex there skips the taps)
    expect(onHull).toBeGreaterThan(50);
    expect(skin).toBe(0);
    expect(walls).toBeGreaterThan(10);
    expect(floor).toBeGreaterThan(3);
  });

  it('is computed only for vertices of exposed faces below the skin (2 elsewhere), with the same values', () => {
    // a lumen wall deep in a spherical body: its inner surface faces the lumen (exposed), its outer
    // surface lies deep in the body away from the lumen (interior faces only)
    const body = C(S.sphere([0, 0, 0], 0.1));
    const lumen = C(S.sphere([0.07, 0, 0], 0.012));
    const wallT = C(S.subtract(S.sphere([0.07, 0, 0], 0.016), S.sphere([0.07, 0, 0], 0.012)));
    const min: V3 = [0.05, -0.02, -0.02];
    const t = newTiming(), t0 = newTiming();
    const m = new ChunkMesher(channels, patterns, 0, body, 0, [body, lumen], true).meshLayer(wallT, min, 0.04, 24, t).mesh!;
    // the same without exposure: every face exposed, every vertex gets the taps
    const all = new ChunkMesher(channels, patterns, 0, body, 0, [body, lumen], false).meshLayer(wallT, min, 0.04, 24, t0).mesh!;
    expect(all.vertexCount).toBe(m.vertexCount);
    const used = new Uint8Array(m.vertexCount);
    for (let f = 0; f < m.classStart[FACE_CLASSES]; f++) used[m.index[f]] = 1;
    let exposed = 0, skipped = 0;
    for (let v = 0; v < m.vertexCount; v++) {
      expect(all.open[v]).not.toBe(OPEN_NONE);
      if (used[v]) { exposed++; expect(m.open[v]).toBe(all.open[v]); }
      else { skipped++; expect(m.open[v]).toBe(OPEN_NONE); }
    }
    expect(exposed).toBeGreaterThan(100);
    expect(skipped).toBeGreaterThan(100);
    expect(t.evalsOpen).toBeLessThan(0.75 * t0.evalsOpen);
  });

  it('is exactly 2 where the depth is at the cap (FULL / EMPTY chunks and vertices), without a hull', () => {
    const big = C(S.smooth(0.02, S.sphere([0, 0, 0], 0.1), S.sphere([0.09, 0.03, 0], 0.05), S.sphere([-0.05, -0.08, 0.02], 0.04)));
    const m = new ChunkMesher(channels, patterns, 0, big);
    const t = newTiming();
    const far = m.meshLayer(C(S.sphere([0.4, 0, 0], 0.01)), [0.38, -0.02, -0.02], 0.04, 16, t).mesh!;
    const deep = m.meshLayer(C(S.sphere([-0.02, 0.01, 0], 0.006)), [-0.03, 0, -0.01], 0.02, 16, t).mesh!;
    expect(t.evalsDepth).toBe(0);
    expect(t.evalsOpen).toBe(0);
    expect(Array.from(new Set(far.open))).toEqual([OPEN_NONE]);
    expect(Array.from(new Set(deep.open))).toEqual([OPEN_NONE]);
    // a chunk spanning deep inside to far outside: capped vertices get 2, the others a direction
    const rod = C(S.capsule([-0.02, 0.0, 0.0], [0.22, 0.01, 0.0], 0.012));
    const r = m.meshLayer(rod, [-0.04, -0.06, -0.06], 0.3, 32).mesh!;
    let capped = 0, free = 0;
    for (let v = 0; v < r.vertexCount; v++) {
      if (Math.abs(r.depth[v]) >= Math.fround(DEPTH_CAP)) { capped++; expect(r.open[v]).toBe(OPEN_NONE); }
      else { free++; expect(r.open[v]).toBeGreaterThanOrEqual(1); expect(r.open[v]).toBeLessThanOrEqual(3); }
    }
    expect(capped).toBeGreaterThan(0);
    expect(free).toBeGreaterThan(0);
    const none = new ChunkMesher(channels, patterns).meshLayer(rod, [0.08, -0.02, -0.02], 0.04, 16).mesh!;
    expect(Array.from(new Set(none.open))).toEqual([OPEN_NONE]);
  });

  it('becomes the aOpen attribute (itemSize 1), is transferred and counted in the bytes', () => {
    const min: V3 = [-0.045, -0.045, -0.045];
    const data = new ChunkMesher(channels, patterns, 0, hull).meshLayer(shell, min, 0.09, 24).mesh!;
    const msg: MeshResponse = { type: 'result', id: 1, res: 24, results: [{ layer: 'organs', empty: false, mesh: data }], ms: 0 };
    expect(transferables(msg)).toContain(data.open.buffer);
    const c = new ChunkMesh(data, min, 24, 'organs', new THREE.MeshBasicMaterial());
    const a = c.geometry.getAttribute('aOpen') as THREE.BufferAttribute;
    expect(a.itemSize).toBe(1);
    expect(a.count).toBe(data.vertexCount);
    expect(a.array).toBe(data.open);
    const sum = data.position.byteLength + data.normal.byteLength + data.color.byteLength + data.mat.byteLength +
      data.depth.byteLength + data.open.byteLength + data.index.byteLength;
    expect(c.bytes).toBeGreaterThanOrEqual(sum);
  });
});
