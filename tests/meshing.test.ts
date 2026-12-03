import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import { evalD, gradient } from '../src/sdf/evalScalar';
import { CH } from '../src/sdf/evalBatch';
import type { CNode, SdfNode, V3 } from '../src/sdf/types';
import { ChunkMesher, FACE_CLASSES, INDEX_CLASSES, newTiming, thickenTree, type ChunkMeshData } from '../src/meshing/chunkMesher';
import { benchScene, rng } from '../src/meshing/testScenes';

// tissue 0 = default, 1 = 'a', 2 = 'b'
const resolver = { tissue: (k?: string) => (k === 'b' ? 2 : k === 'a' ? 1 : 0), label: () => 0 };
const C = (n: SdfNode): CNode => compile(n, resolver);
const channels = new Float32Array(3 * CH);
channels.set([0.5, 0.5, 0.5, 0.6, 0.1, 0.2], 0);
channels.set([1, 0, 0, 0.3, 0.9, 0.5], CH);
channels.set([0, 0, 1, 0.8, 0.0, 0.1], 2 * CH);
const patterns = new Uint8Array([0, 2, 5]);

function mesher() {
  return new ChunkMesher(channels, patterns);
}

/** World position of vertex v. */
function wpos(m: ChunkMeshData, min: V3, v: number): V3 {
  return [min[0] + m.position[v * 3], min[1] + m.position[v * 3 + 1], min[2] + m.position[v * 3 + 2]];
}

/** Triangles of the given face classes as index triples. */
function tris(m: ChunkMeshData, classes: number[] = [0, 1, 2, 3, 4, 5, 6, 7]): number[][] {
  const out: number[][] = [];
  for (const k of classes)
    for (let i = m.classStart[k]; i < m.classStart[k + 1]; i += 3) out.push([m.index[i], m.index[i + 1], m.index[i + 2]]);
  return out;
}

/**
 * Vertices on the zero set, unit normals along the SDF gradient, outward winding.
 * `creaseFrac` = fraction of vertices allowed to miss the 0.1-cell / normal tolerances (sharp CSG
 * creases cannot be represented by one vertex per cell); those must still be within 0.5 cell.
 */
function checkSurface(root: CNode, m: ChunkMeshData, min: V3, cell: number, creaseFrac = 0) {
  let worstD = 0, worstN = 1, badD = 0, badN = 0;
  for (let v = 0; v < m.vertexCount; v++) {
    const p = wpos(m, min, v);
    const d = Math.abs(evalD(root, p[0], p[1], p[2]));
    worstD = Math.max(worstD, d);
    if (d >= 0.1 * cell) badD++;
    const g = gradient(root, p[0], p[1], p[2], cell * 1e-3);
    const n = [m.normal[v * 3], m.normal[v * 3 + 1], m.normal[v * 3 + 2]];
    const dot = n[0] * g[0] + n[1] * g[1] + n[2] * g[2];
    worstN = Math.min(worstN, dot);
    if (dot <= 0.98) badN++;
    expect(Math.abs(Math.hypot(n[0], n[1], n[2]) - 1)).toBeLessThan(1e-4);
  }
  if (creaseFrac === 0) {
    expect(worstD).toBeLessThan(0.1 * cell);
    expect(worstN).toBeGreaterThan(0.98);
  } else {
    expect(worstD).toBeLessThan(0.5 * cell);
    expect(badD / m.vertexCount).toBeLessThan(creaseFrac);
    expect(badN / m.vertexCount).toBeLessThan(creaseFrac);
  }
  // winding: geometric triangle normals agree with the (outward) vertex normals
  let agree = 0, total = 0;
  for (const [a, b, c] of tris(m)) {
    const pa = wpos(m, min, a), pb = wpos(m, min, b), pc = wpos(m, min, c);
    const u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]], w = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
    const fn = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    const vn = [0, 0, 0];
    for (const v of [a, b, c]) for (let k = 0; k < 3; k++) vn[k] += m.normal[v * 3 + k];
    if (Math.hypot(fn[0], fn[1], fn[2]) < 1e-12 * cell * cell) continue;
    total++;
    if (fn[0] * vn[0] + fn[1] * vn[1] + fn[2] * vn[2] > 0) agree++;
  }
  expect(total).toBeGreaterThan(0);
  expect(agree / total).toBeGreaterThan(creaseFrac ? 1 - creaseFrac : 0.999);
}

/** Spatial-hash welding of world-space points with a tolerance; returns canonical ids. */
function welder(tol: number) {
  const map = new Map<string, { p: V3; id: number }[]>();
  let next = 0;
  const key = (x: number, y: number, z: number) => `${x},${y},${z}`;
  return (p: V3): number => {
    const ix = Math.floor(p[0] / tol), iy = Math.floor(p[1] / tol), iz = Math.floor(p[2] / tol);
    for (let dx = -1; dx <= 1; dx++)
      for (let dy = -1; dy <= 1; dy++)
        for (let dz = -1; dz <= 1; dz++) {
          const l = map.get(key(ix + dx, iy + dy, iz + dz));
          if (!l) continue;
          for (const e of l) if (Math.hypot(e.p[0] - p[0], e.p[1] - p[1], e.p[2] - p[2]) <= tol) return e.id;
        }
    const k = key(ix, iy, iz);
    const e = { p, id: next++ };
    const l = map.get(k);
    if (l) l.push(e); else map.set(k, [e]);
    return e.id;
  };
}

describe('chunk mesher: single surfaces', () => {
  it('sphere: vertices on the surface, normals = gradient, outward winding', () => {
    const root = C(S.sphere([0.013, 0.021, -0.007], 0.3, { t: 'a' }));
    const min: V3 = [-0.4, -0.4, -0.4], size = 0.8, res = 32;
    const r = mesher().meshLayer(root, min, size, res);
    expect(r.empty).toBe(false);
    expect(r.mesh).not.toBeNull();
    const m = r.mesh!;
    expect(m.vertexCount).toBeGreaterThan(500);
    checkSurface(root, m, min, size / res);
    // tissue attributes
    for (let v = 0; v < m.vertexCount; v++) {
      expect(m.color[v * 3]).toBeCloseTo(1, 5);
      expect(m.color[v * 3 + 2]).toBeCloseTo(0, 5);
      expect(m.mat[v * 4]).toBeCloseTo(0.3, 5);
      expect(m.mat[v * 4 + 1]).toBeCloseTo(0.9, 5);
      expect(m.mat[v * 4 + 2]).toBeCloseTo(0.5, 5);
      expect(m.mat[v * 4 + 3]).toBe(2);
    }
    // bounding sphere contains all vertices
    const [cx, cy, cz, rad] = m.sphere;
    for (let v = 0; v < m.vertexCount; v++) {
      const d = Math.hypot(m.position[v * 3] - cx, m.position[v * 3 + 1] - cy, m.position[v * 3 + 2] - cz);
      expect(d).toBeLessThanOrEqual(rad);
    }
  });

  it('capsule cut by the chunk boundary, at micrometre scale far from the origin', () => {
    // a 40 µm capsule near the head (float32 precision stress: world coords ~1.6 m)
    const a: V3 = [0.0213, 1.6012, 0.0507], b: V3 = [0.0213 + 0.00012, 1.6012 + 0.00003, 0.0507 - 0.00002];
    const root = C(S.capsule(a, b, 0.00004, { t: 'b' }));
    const size = 0.25 / 512, res = 24;
    const min: V3 = [a[0] - size * 0.5, a[1] - size * 0.5, a[2] - size * 0.5];
    const r = mesher().meshLayer(root, min, size, res);
    expect(r.empty).toBe(false);
    checkSurface(root, r.mesh!, min, size / res);
  });

  it('smooth union / subtraction with mixed tissues', () => {
    const root = C(S.subtract(
      S.smooth(0.02, S.sphere([0, 0, 0], 0.2, { t: 'a' }), S.capsule([0.1, 0, 0], [0.3, 0.1, 0], 0.08, { t: 'b' })),
      S.sphere([0, 0.05, 0.12], 0.08),
    ));
    const min: V3 = [-0.3, -0.3, -0.3], size = 0.7, res = 40;
    const r = mesher().meshLayer(root, min, size, res);
    // the subtraction leaves a sharp circular crease: allow a few crease vertices
    checkSurface(root, r.mesh!, min, size / res, 0.05);
    // both tissues are present; the carved cavity takes the default tissue (grey)
    const reds = Array.from({ length: r.mesh!.vertexCount }, (_, v) => r.mesh!.color[v * 3]);
    expect(reds.some((x) => x > 0.99)).toBe(true);
    expect(reds.some((x) => x < 0.01)).toBe(true);
    expect(reds.some((x) => Math.abs(x - 0.5) < 1e-6)).toBe(true);
  });
});

describe('chunk mesher: emptiness', () => {
  const root = C(S.sphere([0, 0, 0], 0.5));
  const m = mesher();
  it('far box is empty', () => {
    expect(m.meshLayer(root, [2, 2, 2], 0.25, 16)).toEqual({ empty: true, mesh: null });
    expect(m.meshLayer(null, [0, 0, 0], 0.25, 16)).toEqual({ empty: true, mesh: null });
  });
  it('deep-inside box is empty', () => {
    expect(m.meshLayer(root, [-0.1, -0.1, -0.1], 0.2, 16).empty).toBe(true);
  });
  it('box just outside the surface (closer than prune can tell) is empty by the grid test', () => {
    // cell = 0.1/8 = 0.0125; the apron sample row sits at 0.5225 → 1.8 cells from the sphere,
    // while prune's padded box still overlaps the surface
    const r = m.meshLayer(root, [0.535, -0.05, -0.05], 0.1, 8);
    expect(r.empty).toBe(true);
    // one cell closer: the apron row is within the 1.3-cell threshold → not provably empty
    expect(m.meshLayer(root, [0.52, -0.05, -0.05], 0.1, 8).empty).toBe(false);
  });
  it('box touching the surface is not empty', () => {
    const r = m.meshLayer(root, [0.45, -0.05, -0.05], 0.1, 8);
    expect(r.empty).toBe(false);
    expect(r.mesh).not.toBeNull();
  });
  it('thin feature between samples is not declared empty', () => {
    // 1 mm capsule inside a coarse 0.25 m chunk with 16 cells (cell 15.6 mm): may produce no faces,
    // but must not be declared empty (children would resolve it)
    const thin = C(S.capsule([0.1031, 0.1017, 0.0], [0.1031, 0.1017, 0.25], 0.001));
    const r = m.meshLayer(thin, [0, 0, 0], 0.25, 16);
    expect(r.empty).toBe(false);
  });
});

describe('chunk mesher: seams', () => {
  const root = C(S.ellipsoid([0.011, -0.017, 0.006], [0.55, 0.45, 0.5], { t: 'a' }));
  const res = 16, size = 0.75, cell = size / res;
  const ms = mesher();
  const chunks: { min: V3; m: ChunkMeshData }[] = [];
  for (let k = 0; k < 2; k++)
    for (let j = 0; j < 2; j++)
      for (let i = 0; i < 2; i++) {
        const min: V3 = [-size + i * size, -size + j * size, -size + k * size];
        const r = ms.meshLayer(root, min, size, res);
        expect(r.mesh).not.toBeNull();
        chunks.push({ min, m: r.mesh! });
      }

  it('core faces of adjacent same-LOD chunks form one closed, consistently wound surface', () => {
    const weld = welder(cell * 1e-4);
    const edges = new Map<string, number>();
    let triCount = 0;
    for (const { min, m } of chunks) {
      const id = new Int32Array(m.vertexCount);
      for (let v = 0; v < m.vertexCount; v++) id[v] = weld(wpos(m, min, v));
      for (const t of tris(m, [0])) {
        triCount++;
        for (let e = 0; e < 3; e++) {
          const a = id[t[e]], b = id[t[(e + 1) % 3]];
          if (a === b) continue;
          // directed edge a→b must be matched by exactly one b→a from the neighbouring triangle
          const k = `${a}>${b}`;
          edges.set(k, (edges.get(k) ?? 0) + 1);
        }
      }
    }
    expect(triCount).toBeGreaterThan(1000);
    let open = 0, dup = 0;
    for (const [k, n] of edges) {
      const [a, b] = k.split('>');
      if (n > 1) dup++;
      if (!edges.has(`${b}>${a}`)) open++;
    }
    expect(dup).toBe(0);
    expect(open).toBe(0);
  });

  it('skirts extend one ring past the +x/+y/+z faces, core stays within the node', () => {
    chunks.forEach(({ m }, ci) => {
      const lo = [Infinity, Infinity, Infinity], coreHi = [-Infinity, -Infinity, -Infinity], allHi = [-Infinity, -Infinity, -Infinity];
      for (let k = 0; k < FACE_CLASSES; k++)
        for (const t of tris(m, [k]))
          for (const v of t)
            for (let a = 0; a < 3; a++) {
              const x = m.position[v * 3 + a];
              if (k === 0) { coreHi[a] = Math.max(coreHi[a], x); lo[a] = Math.min(lo[a], x); }
              allHi[a] = Math.max(allHi[a], x);
            }
      for (let a = 0; a < 3; a++) {
        // core: vertices of cells −1 … res−1 → [−cell, size]
        expect(coreHi[a]).toBeLessThanOrEqual(size + 1e-9);
        expect(lo[a]).toBeGreaterThanOrEqual(-cell - 1e-9);
        // skirt: one more cell ring on the + side, only where the surface crosses that face
        expect(allHi[a]).toBeLessThanOrEqual(size + cell * (1 + 0.5) + 1e-9);
        const lowerHalf = ((ci >> a) & 1) === 0; // its +a face is the plane through the ellipsoid centre
        if (lowerHalf) expect(allHi[a]).toBeGreaterThan(size);
      }
    });
  });

  it('classStart partitions the index buffer (no exposure: every face is exposed)', () => {
    for (const { m } of chunks) {
      expect(m.classStart.length).toBe(INDEX_CLASSES + 1);
      expect(m.classStart[0]).toBe(0);
      expect(m.classStart[FACE_CLASSES]).toBe(m.index.length);
      expect(m.classStart[INDEX_CLASSES]).toBe(m.index.length);
      for (let k = 0; k < INDEX_CLASSES; k++) expect(m.classStart[k + 1] % 3).toBe(0);
    }
  });

  it('a fine chunk next to a coarse one overlaps it (no crack across the shared face)', () => {
    // coarse node C = [-0.75,0]³ (res 16); fine node F = [0, 0.375]×[-0.375,0]×[-0.375,0] (res 16, half size)
    const coarse = chunks[0], fineMin: V3 = [0, -0.375, -0.375];
    const fine = ms.meshLayer(root, fineMin, 0.375, res).mesh!;
    // max x reached by the coarse mesh incl. +x skirt vs min x reached by the fine core
    let cMax = -Infinity, fMin = Infinity;
    for (const t of tris(coarse.m)) for (const v of t) cMax = Math.max(cMax, wpos(coarse.m, coarse.min, v)[0]);
    for (const t of tris(fine, [0])) for (const v of t) fMin = Math.min(fMin, wpos(fine, fineMin, v)[0]);
    expect(cMax).toBeGreaterThan(0);
    expect(fMin).toBeLessThan(0);
  });
});

/** Directed-edge balance of a triangle soup in world space: number of unmatched edges. */
function openEdges(parts: { min: V3; m: ChunkMeshData; classes?: number[] }[], tol: number): number {
  const weld = welder(tol);
  const edges = new Map<string, number>();
  for (const { min, m, classes } of parts) {
    const id = new Int32Array(m.vertexCount);
    for (let v = 0; v < m.vertexCount; v++) id[v] = weld(wpos(m, min, v));
    for (const t of tris(m, classes))
      for (let e = 0; e < 3; e++) {
        const a = id[t[e]], b = id[t[(e + 1) % 3]];
        if (a !== b) edges.set(`${a}>${b}`, (edges.get(`${a}>${b}`) ?? 0) + 1);
      }
  }
  let open = 0;
  for (const k of edges.keys()) {
    const [a, b] = k.split('>');
    if (!edges.has(`${b}>${a}`)) open++;
  }
  return open;
}

/** Fraction of rays from `o` (random directions) that do not hit any triangle of the mesh. */
function missRate(m: ChunkMeshData, min: V3, o: V3, rays: number): number {
  const T = tris(m).map((t) => t.map((v) => wpos(m, min, v)));
  const r = rng(5);
  let miss = 0;
  for (let i = 0; i < rays; i++) {
    const z = r() * 2 - 1, phi = r() * Math.PI * 2, s = Math.sqrt(1 - z * z);
    const d: V3 = [s * Math.cos(phi), s * Math.sin(phi), z];
    let hit = false;
    for (const [a, b, c] of T) {
      // Möller–Trumbore
      const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
      const p = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
      const det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
      if (Math.abs(det) < 1e-18) continue;
      const inv = 1 / det;
      const tv = [o[0] - a[0], o[1] - a[1], o[2] - a[2]];
      const u = (tv[0] * p[0] + tv[1] * p[1] + tv[2] * p[2]) * inv;
      if (u < 0 || u > 1) continue;
      const q = [tv[1] * e1[2] - tv[2] * e1[1], tv[2] * e1[0] - tv[0] * e1[2], tv[0] * e1[1] - tv[1] * e1[0]];
      const w = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
      if (w < 0 || u + w > 1) continue;
      if ((e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv > 0) { hit = true; break; }
    }
    if (!hit) miss++;
  }
  return miss / rays;
}

describe('chunk mesher: thin walls', () => {
  // 4 mm skin-like shell (hull − inset with its own lining tissue), meshed with ~10 mm cells
  const hull = S.ellipsoid([0.003, -0.002, 0.001], [0.1, 0.09, 0.08], { t: 'a' });
  const shellRoot = C(S.subtract(hull, S.tag(S.offset(hull, -0.004), 'b')));
  const hullRoot = C(hull);
  const min: V3 = [-0.125, -0.125, -0.125], size = 0.25, res = 24, cell = size / res;

  const centre: V3 = [0.003, -0.002, 0.001];

  it('without thickening the sub-cell shell is full of holes', () => {
    const r = new ChunkMesher(channels, patterns, 0).meshLayer(shellRoot, min, size, res);
    expect(r.empty).toBe(false);
    expect(r.mesh ? missRate(r.mesh, min, centre, 400) : 1).toBeGreaterThan(0.05);
  });

  it('with thickening: two closed sheets, exact outer surface, lining tissue inside', () => {
    const r = new ChunkMesher(channels, patterns, 0.004).meshLayer(shellRoot, min, size, res);
    expect(r.mesh).not.toBeNull();
    const m = r.mesh!;
    // no see-through holes: every ray from the centre crosses the shell
    expect(missRate(m, min, centre, 400)).toBe(0);
    expect(openEdges([{ min, m }], cell * 1e-4)).toBe(0);
    let outer = 0, inner = 0, off = 0;
    for (let v = 0; v < m.vertexCount; v++) {
      const p = wpos(m, min, v);
      const d = evalD(hullRoot, p[0], p[1], p[2]);
      if (m.color[v * 3] > 0.99) {
        // outer sheet (skin tissue 'a'): on the original hull surface
        outer++;
        expect(Math.abs(d)).toBeLessThan(0.5 * cell);
        if (Math.abs(d) > 0.1 * cell) off++;
      } else {
        // inner sheet keeps the lining tissue 'b' and lies below the skin
        inner++;
        expect(m.color[v * 3 + 2]).toBeCloseTo(1, 5);
        expect(d).toBeLessThan(-0.002);
      }
    }
    expect(outer).toBeGreaterThan(300);
    expect(inner).toBeGreaterThan(200);
    expect(off / outer).toBeLessThan(0.01);
  });

  it('is a no-op once cells are finer than the thinnest wall', () => {
    expect(thickenTree(shellRoot, 0)).toBe(shellRoot);
    const fine = new ChunkMesher(channels, patterns, 0.004);
    const exact = new ChunkMesher(channels, patterns, 0);
    const fmin: V3 = [0.09, -0.01, -0.01];
    const a = fine.meshLayer(shellRoot, fmin, 0.03, 16).mesh!, b = exact.meshLayer(shellRoot, fmin, 0.03, 16).mesh!;
    expect(Array.from(a.position)).toEqual(Array.from(b.position));
  });
});

describe('chunk mesher: benchmark', () => {
  it('meshes 32³ chunks of a ~200-leaf scene fast', () => {
    const { root, leaves } = benchScene(C);
    expect(leaves).toBeGreaterThan(150);
    const m = new ChunkMesher(channels, patterns);
    const size = 0.0625, res = 32;
    const timing = newTiming();
    // all depth-2 chunks of the torso region that contain surface
    const jobs: V3[] = [];
    for (let x = -0.25; x < 0.25; x += size)
      for (let y = 0.9; y < 1.55; y += size)
        for (let z = -0.15; z < 0.15; z += size) jobs.push([x, y, z]);
    // warm-up (JIT)
    for (let i = 0; i < 6; i++) m.meshLayer(root, jobs[(i * 37) % jobs.length], size, res);
    let meshed = 0, empty = 0, ms = 0, worst = 0, tris = 0;
    for (const j of jobs) {
      const t0 = performance.now();
      const r = m.meshLayer(root, j, size, res, timing);
      const dt = performance.now() - t0;
      if (r.empty) { empty++; continue; }
      meshed++;
      ms += dt;
      worst = Math.max(worst, dt);
      tris += r.mesh ? r.mesh.index.length / 3 : 0;
    }
    const top = performance.now();
    const rt = m.meshLayer(root, [-0.25, 1.0, -0.125], 0.25, res);
    const topMs = performance.now() - top;
    const avg = ms / Math.max(1, meshed);
    console.log(
      `[bench] ${leaves} leaves, ${jobs.length} chunks (${meshed} with surface, ${empty} empty): ` +
      `${avg.toFixed(1)} ms/chunk avg, worst ${worst.toFixed(1)} ms, ${(tris / Math.max(1, meshed)).toFixed(0)} tris/chunk; ` +
      `top-level 0.25 m chunk ${topMs.toFixed(1)} ms (${rt.mesh ? rt.mesh.index.length / 3 : 0} tris)\n` +
      `[bench] phases (ms total): prune ${timing.prune.toFixed(0)}, grid ${timing.grid.toFixed(0)}, nets ${timing.nets.toFixed(0)}, ` +
      `refine ${timing.refine.toFixed(0)}, build ${timing.build.toFixed(0)}; blocks ${timing.blocks}`,
    );
    expect(meshed).toBeGreaterThan(10);
    // target is < 30 ms on a desktop core; generous bound so parallel CI load does not flake
    expect(avg).toBeLessThan(90);
  }, 60000);
});

// keep the vertex-normal check honest: gradient() helper is normalised
describe('helpers', () => {
  it('gradient is unit length', () => {
    const g = gradient(C(S.sphere([0, 0, 0], 1)), 0.3, 0.4, 0.5);
    expect(Math.hypot(g[0], g[1], g[2])).toBeCloseTo(1, 6);
  });
});
