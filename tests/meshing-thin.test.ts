import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import { evalD } from '../src/sdf/evalScalar';
import { primDist } from '../src/sdf/prims';
import { CH } from '../src/sdf/evalBatch';
import type { CNode, CPrim, COp, SdfNode, V3 } from '../src/sdf/types';
import { isCPrim } from '../src/sdf/types';
import { ChunkMesher, OCC_CAP, type ChunkMeshData } from '../src/meshing/chunkMesher';
import { inflatePrim, inflateThin, primThickness } from '../src/meshing/inflate';
import { rng } from '../src/meshing/testScenes';

const resolver = { tissue: (k?: string) => (k === 'a' ? 1 : 0), label: () => 0 };
const C = (n: SdfNode): CNode => compile(n, resolver);
const channels = new Float32Array(2 * CH);
channels.set([0.5, 0.5, 0.5, 0.6, 0.1, 0.2], 0);
channels.set([1, 0, 0, 0.3, 0.9, 0.5], CH);
const patterns = new Uint8Array([0, 2]);

/** Connected components of a mesh (vertices joined by triangles; positions welded per 1e-6 m). */
function components(m: ChunkMeshData): number[] {
  const n = m.vertexCount, parent = new Int32Array(n).map((_, i) => i);
  const find = (i: number): number => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
  const join = (a: number, b: number) => { parent[find(a)] = find(b); };
  for (let i = 0; i < m.index.length; i += 3) { join(m.index[i], m.index[i + 1]); join(m.index[i], m.index[i + 2]); }
  const size = new Map<number, number>();
  for (let v = 0; v < n; v++) size.set(find(v), (size.get(find(v)) ?? 0) + 1);
  return [...size.values()].sort((a, b) => b - a);
}

describe('thin solids: primitive inflation', () => {
  const prims: SdfNode[] = [
    S.sphere([0.01, 0.02, 0.03], 0.001),
    S.ellipsoid([0, 0, 0], [0.02, 0.0008, 0.015]),
    S.capsule([0, 0, 0], [0.03, 0.01, 0], 0.0005),
    S.cone([0, 0, 0], [0.04, 0, 0.01], 0.003, 0.0004),
    S.box([0, 0, 0], [0.02, 0.0006, 0.01]),
    S.torus([0, 0, 0], 0.02, 0.0007),
    S.arc([0, 0, 0], 0.03, 0.0009, 1.2),
    S.cylinder([0, 0, 0], [0, 0.0008, 0], 0.01),
    S.tube([[0, 0, 0], [0.01, 0.002, 0], [0.02, 0, 0.003]], [0.001, 0.0006, 0.0012]),
  ];
  const R = 0.002;

  it('raises every radius / half-extent to R, only grows the shape, recomputes the bounds', () => {
    const rnd = rng(7);
    for (const n of prims) {
      const p = C(n) as CPrim;
      expect(isCPrim(p)).toBe(true);
      expect(primThickness(p)).toBeLessThan(R);
      const q = inflatePrim(p, R)!;
      expect(q).not.toBeNull();
      expect(q.k).toBe(p.k);
      expect(primThickness(q)).toBeGreaterThanOrEqual(R - 1e-12);
      expect(q.tid).toBe(p.tid);
      for (let i = 0; i < 300; i++) {
        const x = (rnd() - 0.5) * 0.12, y = (rnd() - 0.5) * 0.12, z = (rnd() - 0.5) * 0.12;
        // grows: inside p ⇒ inside q; exact distances never increase (the ellipsoid's is approximate)
        if (primDist(p, x, y, z) < 0) expect(primDist(q, x, y, z)).toBeLessThan(0);
        if (p.k !== 'ellipsoid') expect(primDist(q, x, y, z)).toBeLessThanOrEqual(primDist(p, x, y, z) + 1e-9);
        // bounds contain the inflated shape
        if (primDist(q, x, y, z) < 0) {
          expect(x).toBeGreaterThanOrEqual(q.bb[0] - 1e-9);
          expect(y).toBeLessThanOrEqual(q.bb[4] + 1e-9);
        }
      }
    }
    // thick enough: unchanged
    expect(inflatePrim(C(S.sphere([0, 0, 0], 0.01)) as CPrim, R)).toBeNull();
  });

  it('inflates only growing positions: the kept part of a subtraction, through offsets; never the carved part', () => {
    const thin = S.capsule([0, 0, 0], [0.05, 0, 0], 0.0005);
    const carve = S.capsule([0, 0.01, 0], [0.05, 0.01, 0], 0.0005);
    const root = C(S.subtract(S.union(S.sphere([0, 0, 0.05], 0.02), S.offset(thin, 0.0005)), carve));
    const out = inflateThin(root, R) as Extract<COp, { op: 'sub' }>;
    expect(out).not.toBe(root);
    const src = root as Extract<COp, { op: 'sub' }>;
    expect(out.b).toBe(src.b); // carved part untouched
    // the offset wall around the thin capsule is R thick in total (capsule raised to R − offset)
    expect(evalD(out, 0.025, 0.0019, 0)).toBeLessThan(0);
    expect(evalD(out, 0.025, 0.0021, 0)).toBeGreaterThan(0);
    // bounds grew with it
    expect(out.bb[4]).toBeGreaterThanOrEqual(0.002 - 1e-9);
    // nothing thin: the very same tree
    expect(inflateThin(root, 0.0004)).toBe(root);
    expect(inflateThin(root, 0)).toBe(root);
  });
});

describe('strands left free in a cavity (carved twice)', () => {
  // the tendinous cords of the heart: wall − (cavity − cord), cords thinner than a cell
  const a: V3 = [-0.0115, -0.0051, 0.0026], b: V3 = [0.0108, 0.0066, -0.0038];
  const heart = (strand: SdfNode) => S.subtract(S.sphere([0, 0, 0], 0.016), S.subtract(S.sphere([0, 0, 0], 0.012), strand));

  it('inflates slender cones, not the ridges and grooves of the walls', () => {
    const cord = S.cone(a, b, 0.00021, 0.00027), R = 0.00065;
    const root = C(heart(cord)) as Extract<COp, { op: 'sub' }>, out = inflateThin(root, R) as Extract<COp, { op: 'sub' }>;
    const off: V3 = [0, 0, 0.0005]; // beside the cord: free before, inside the raised cord after
    const m: V3 = [(a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], (a[2] + b[2]) / 2 + off[2]];
    expect(evalD(root, ...m)).toBeGreaterThan(0);
    expect(evalD(out, ...m)).toBeLessThan(0);
    expect(out.a).toBe(root.a);
    expect(out.bb).toEqual(root.bb);
    for (const wall of [S.capsule(a, b, 0.00025), S.tube([a, [0, 0, 0], b], 0.00025), S.cone(a, [-0.0095, -0.0044, 0.0022], 0.00021, 0.00027)]) {
      const r = C(heart(wall));
      expect(inflateThin(r, R)).toBe(r);
    }
  });

  it('raises the cords of a fan only as far as their neighbours leave room', () => {
    // three cords from one fork, 2.2 mm apart at their ends: raised to 0.65 mm in full, they met half-way along
    const ends = [-0.0022, 0, 0.0022].map((z): V3 => [b[0], b[1], z]), fork: V3 = [a[0], a[1], 0], R = 0.00065;
    const fan = (room?: [number, number]) => C(heart(S.union(...ends.map((e) => ({ ...S.cone(fork, e, 0.00021, 0.00027), ...(room ? { room } : {}) })))));
    const between = (t: number): V3 => [fork[0] + t * (b[0] - fork[0]), fork[1] + t * (b[1] - fork[1]), t * 0.0011];
    const full = inflateThin(fan(), R), room = inflateThin(fan([0.00021, 0.35 * 0.0022]), R);
    expect(evalD(full, ...between(0.5))).toBeLessThan(0);
    for (const t of [0.5, 0.6, 0.8, 0.95]) expect(evalD(room, ...between(t))).toBeGreaterThan(0);
    // still thicker than the cord itself away from the fork
    const beside = (t: number): V3 => [fork[0] + t * (b[0] - fork[0]), fork[1] + t * (b[1] - fork[1]), 0.0004];
    expect(evalD(fan(), ...beside(0.8))).toBeGreaterThan(0);
    expect(evalD(room, ...beside(0.8))).toBeLessThan(0);
  });

  it('a cord thinner than a cell is meshed in one piece', () => {
    const root = C(heart(S.cone(a, b, 0.00021, 0.00027)));
    const res = 56, size = 0.0364, mesher = (cells: number) => new ChunkMesher(channels, patterns, 0, null, cells);
    const pieces = (cells: number) => {
      const r = mesher(cells).meshLayer(root, [-size / 2, -size / 2, -size / 2], size, res);
      return components(r.mesh!).filter((c) => c > 0).length;
    };
    // the outside of the wall, and the cavity with the cord across it
    expect(pieces(0)).toBeGreaterThan(5);
    expect(pieces(1)).toBe(2);
  });
});

describe('thin solids: meshing', () => {
  // a 1.2 mm thick "nerve" crossing a 25 cm chunk diagonally at 10.4 mm cells
  const a: V3 = [-0.11, -0.07, -0.09], b: V3 = [0.115, 0.08, 0.1];
  const nerve = C(S.capsule(a, b, 0.0006, { t: 'a' }));
  const min: V3 = [-0.125, -0.125, -0.125], size = 0.25, res = 24, cell = size / res;
  const along = (p: V3) => {
    const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], L = Math.hypot(d[0], d[1], d[2]);
    return ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1] + (p[2] - a[2]) * d[2]) / L / L;
  };

  it('without inflation the sub-cell solid breaks up or vanishes', () => {
    const r = new ChunkMesher(channels, patterns).meshLayer(nerve, min, size, res);
    // nothing, or flecks around the few samples that happen to fall inside: never the whole length
    let lo = Infinity, hi = -Infinity;
    const m = r.mesh;
    if (m) for (let v = 0; v < m.vertexCount; v++) {
      const t = along([min[0] + m.position[v * 3], min[1] + m.position[v * 3 + 1], min[2] + m.position[v * 3 + 2]]);
      lo = Math.min(lo, t); hi = Math.max(hi, t);
    }
    expect(m === null || hi - lo < 0.5 || components(m).length > 1).toBe(true);
  });

  it('with inflation: one continuous piece along the whole length, vertices on the real surface', () => {
    const r = new ChunkMesher(channels, patterns, 0, null, 1).meshLayer(nerve, min, size, res);
    expect(r.empty).toBe(false);
    const m = r.mesh!;
    const comps = components(m);
    expect(comps.length).toBe(1);
    let lo = Infinity, hi = -Infinity;
    const ds: number[] = [];
    for (let v = 0; v < m.vertexCount; v++) {
      const p: V3 = [min[0] + m.position[v * 3], min[1] + m.position[v * 3 + 1], min[2] + m.position[v * 3 + 2]];
      const t = along(p);
      lo = Math.min(lo, t); hi = Math.max(hi, t);
      ds.push(Math.abs(evalD(nerve, p[0], p[1], p[2])));
      // materials from the real tree
      expect(m.color[v * 3]).toBeCloseTo(1, 5);
    }
    // spans the chunk (the capsule enters and leaves it)
    expect(lo).toBeLessThan(0.08);
    expect(hi).toBeGreaterThan(0.92);
    // refined onto the un-inflated surface: a thin tube, not a 1-cell sausage
    ds.sort((x, y) => x - y);
    expect(ds[Math.floor(ds.length / 2)]).toBeLessThan(0.15 * cell);
    expect(ds[Math.floor(ds.length * 0.9)]).toBeLessThan(0.5 * cell);
  });

  it('is a no-op once the cells are finer than the solid', () => {
    const fmin: V3 = [-0.004, -0.004, -0.004];
    const a1 = new ChunkMesher(channels, patterns, 0, null, 1).meshLayer(nerve, fmin, 0.008, 24).mesh!;
    const b1 = new ChunkMesher(channels, patterns).meshLayer(nerve, fmin, 0.008, 24).mesh!;
    expect(Array.from(a1.position)).toEqual(Array.from(b1.position));
  });
});

describe('occlusion statistics of a chunk', () => {
  it('report the hull maximum and the lumen minimum over the vertices (clamped, near side resolved)', () => {
    const hull = C(S.sphere([0, 0, 0], 0.1));
    const deep = C(S.sphere([0.01, 0, 0], 0.012));
    const lumenNear = C(S.capsule([0.02, -0.05, 0], [0.02, 0.05, 0], 0.002));
    const lumenFar = C(S.sphere([0, 0, -0.08], 0.005));
    const m = new ChunkMesher(channels, patterns, 0, null, 0, [hull, lumenNear, lumenFar]);
    const min: V3 = [-0.016, -0.016, -0.016], size = 0.032, res = 16, cell = size / res;
    const r = m.meshLayer(deep, min, size, res).mesh!;
    expect(r.occ).toBeDefined();
    const occ = r.occ!;
    // brute force over the vertices
    let hmax = -Infinity, lmin = Infinity;
    for (let v = 0; v < r.vertexCount; v++) {
      const x = min[0] + r.position[v * 3], y = min[1] + r.position[v * 3 + 1], z = min[2] + r.position[v * 3 + 2];
      hmax = Math.max(hmax, evalD(hull, x, y, z));
      lmin = Math.min(lmin, evalD(lumenNear, x, y, z));
    }
    const M = OCC_CAP * cell;
    // deep below the hull by more than the cap: clamped
    expect(hmax).toBeLessThan(-M);
    expect(occ[0]).toBeCloseTo(-M, 6);
    // the near lumen: exact (within the cap, beyond the near-side resolution)
    expect(lmin).toBeLessThan(M);
    expect(lmin).toBeGreaterThan(0.25 * cell);
    expect(occ[1]).toBeCloseTo(lmin, 6);
    // the far lumen: clamped
    expect(occ[2]).toBeCloseTo(M, 6);
  });

  it('vertex blocks beyond the cap still decide the extremes (membrane deep inside a cavity)', () => {
    // one solid deep inside the lumen (like a valve or the eardrum), one far outside the body: the
    // chunk's box straddles both fields, so the per-block culling decides each block as FULL / EMPTY
    const hull = C(S.sphere([0, 0, 0], 0.05));
    const lumen = C(S.sphere([0, 0, 0], 0.03));
    const solid = C(S.union(S.sphere([0, 0, 0], 0.008), S.sphere([0.08, 0, 0], 0.008)));
    const m = new ChunkMesher(channels, patterns, 0, null, 0, [hull, lumen]);
    const min: V3 = [-0.02, -0.06, -0.06], size = 0.12, res = 32, cell = size / res;
    const r = m.meshLayer(solid, min, size, res).mesh!;
    let hmax = -Infinity, lmin = Infinity;
    for (let v = 0; v < r.vertexCount; v++) {
      const x = min[0] + r.position[v * 3], y = min[1] + r.position[v * 3 + 1], z = min[2] + r.position[v * 3 + 2];
      hmax = Math.max(hmax, evalD(hull, x, y, z));
      lmin = Math.min(lmin, evalD(lumen, x, y, z));
    }
    const M = OCC_CAP * cell;
    expect(hmax).toBeGreaterThan(M);
    expect(lmin).toBeLessThan(-M);
    // a surface outside the skin is not "deep below the hull"; one inside the cavity is not "far from it"
    expect(r.occ![0]).toBeCloseTo(M, 6);
    expect(r.occ![1]).toBeCloseTo(-M, 6);
  });
});
