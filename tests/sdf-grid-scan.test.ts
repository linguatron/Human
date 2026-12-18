/**
 * Scan hull baker (tools/grid/bakeScan.ts, meshSdf.ts, scanLabels.ts) on a small synthetic closed mesh with an
 * opening: a 32 mm voxel block with a blind 8 mm square well drilled 20 mm into its top (the shape of the scan's
 * rolled-in nostril / ear-canal tubes), rotated off the lattice axes. Checks the exact signed distance (sign
 * against the analytic occupancy, ray parity), and the baked grid: lower bound, sign, the well is air, labels.
 */
import { describe, it, expect } from 'vitest';
import { MeshSdf } from '../tools/grid/meshSdf';
import { bakeScanGrid } from '../tools/grid/bakeScan';
import { scanFaceLabels } from '../tools/grid/scanLabels';
import { gridValueLocal, gridLabelLocal } from '../src/sdf/grid';

const S = 0.004; // voxel edge
const N = 8;
/** Occupied voxel: the block minus the well (x, z ∈ {3, 4}, y ≥ 3). */
const solid = (i: number, j: number, k: number): boolean =>
  i >= 0 && j >= 0 && k >= 0 && i < N && j < N && k < N && !(i >= 3 && i <= 4 && k >= 3 && k <= 4 && j >= 3);
const isWell = (i: number, j: number, k: number): boolean => i >= 3 && i <= 4 && k >= 3 && k <= 4 && j >= 3 && j < N;

// a rotation off the axes (unit quaternion → matrix) and an offset
const q = [0.9, 0.25, -0.3, 0.2];
const ql = Math.hypot(...q);
const [w, x, y, z] = q.map((v) => v / ql);
const Rm = [
  1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
  2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
  2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
];
const OFF = [0.1, 1.2, -0.05];
const C = (N * S) / 2;
const toWorld = (p: number[]): number[] => {
  const a = p[0] - C, b = p[1] - C, c = p[2] - C;
  return [Rm[0] * a + Rm[1] * b + Rm[2] * c + OFF[0], Rm[3] * a + Rm[4] * b + Rm[5] * c + OFF[1], Rm[6] * a + Rm[7] * b + Rm[8] * c + OFF[2]];
};
const toLocal = (p: number[]): number[] => {
  const a = p[0] - OFF[0], b = p[1] - OFF[1], c = p[2] - OFF[2];
  return [Rm[0] * a + Rm[3] * b + Rm[6] * c + C, Rm[1] * a + Rm[4] * b + Rm[7] * c + C, Rm[2] * a + Rm[5] * b + Rm[8] * c + C];
};

/** Boundary quads of the voxel set (outward, CCW), two triangles each; per face: 1 if it bounds the well. */
function voxelMesh(): { V: Float64Array; F: Int32Array; well: Int8Array } {
  const verts: number[] = [], faces: number[] = [], well: number[] = [];
  const vid = new Map<string, number>();
  const vert = (i: number, j: number, k: number): number => {
    const key = `${i},${j},${k}`;
    let v = vid.get(key);
    if (v === undefined) { v = verts.length / 3; vid.set(key, v); verts.push(...toWorld([i * S, j * S, k * S])); }
    return v;
  };
  for (let k = 0; k < N; k++) for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    if (!solid(i, j, k)) continue;
    for (let a = 0; a < 3; a++) for (const s of [1, -1]) {
      const n = [0, 0, 0];
      n[a] = s;
      if (solid(i + n[0], j + n[1], k + n[2])) continue;
      const u = (a + 1) % 3, v = (a + 2) % 3;
      const p0 = [i, j, k];
      if (s > 0) p0[a]++;
      const c = (du: number, dv: number) => { const p = p0.slice(); p[u] += du; p[v] += dv; return vert(p[0], p[1], p[2]); };
      const quad = s > 0 ? [c(0, 0), c(1, 0), c(1, 1), c(0, 1)] : [c(0, 0), c(0, 1), c(1, 1), c(1, 0)];
      faces.push(quad[0], quad[1], quad[2], quad[0], quad[2], quad[3]);
      const wl = isWell(i + n[0], j + n[1], k + n[2]) ? 1 : 0;
      well.push(wl, wl);
    }
  }
  return { V: new Float64Array(verts), F: new Int32Array(faces), well: new Int8Array(well) };
}

/** Exact signed distance to the voxel set (local frame): boxes' union / complement, by brute force. */
function exactLocal(p: number[]): number {
  const box = (i: number, j: number, k: number) => {
    // signed distance to voxel (i, j, k)
    const d = [p[0] - (i + 0.5) * S, p[1] - (j + 0.5) * S, p[2] - (k + 0.5) * S].map((t) => Math.abs(t) - S / 2);
    const o = Math.hypot(Math.max(d[0], 0), Math.max(d[1], 0), Math.max(d[2], 0));
    return o + Math.min(Math.max(d[0], d[1], d[2]), 0);
  };
  let toSolid = Infinity, toEmpty = Infinity, inSolid = false;
  for (let k = -1; k <= N; k++) for (let j = -1; j <= N; j++) for (let i = -1; i <= N; i++) {
    const b = box(i, j, k);
    if (solid(i, j, k)) { toSolid = Math.min(toSolid, Math.max(b, 0)); if (b < 0) inSolid = true; }
    else toEmpty = Math.min(toEmpty, Math.max(b, 0));
  }
  // (the empty voxels one layer around the block reach every point of the block's boundary)
  return inSolid ? -toEmpty : toSolid;
}

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

describe('scan hull baker (synthetic mesh with an opening)', () => {
  const M = voxelMesh();
  const mesh = new MeshSdf(M.V, M.F);

  it('builds a closed mesh and an exact signed distance', () => {
    expect(mesh.stats.open).toBe(0);
    const r = rng(11);
    let worst = 0;
    for (let t = 0; t < 1500; t++) {
      const p = [(r() * 1.5 - 0.25) * N * S, (r() * 1.5 - 0.25) * N * S, (r() * 1.5 - 0.25) * N * S];
      const wp = toWorld(p);
      const d = mesh.signed(wp[0], wp[1], wp[2]);
      const e = exactLocal(p);
      worst = Math.max(worst, Math.abs(d - e));
      if (Math.abs(e) > 1e-5) expect(Math.sign(d)).toBe(Math.sign(e));
      if (t < 200 && Math.abs(e) > 1e-4) expect(mesh.insideByRays(wp[0], wp[1], wp[2])).toBe(e < 0);
    }
    expect(worst).toBeLessThan(1e-9);
  });

  it('bakes a grid that is a lower bound, keeps the sign and leaves the opening open', async () => {
    const info = { cls: new Int8Array(mesh.nf), opening: new Int8Array(mesh.nf), part: new Int8Array(mesh.nf) };
    for (let f = 0; f < mesh.nf; f++) if (M.well[f]) { info.opening[f] = 5; info.part[f] = 1; }
    const labels = scanFaceLabels(mesh, info, () => 'body_cheek');
    expect(labels.keys).toContain('ear_canal');
    const res = await bakeScanGrid({
      mesh, id: 'scan-test', h0: 0.004, levels: [{ ratio: 2, band: 0.002 }, { ratio: 2, band: 0.001 }], labels, workers: 0, checks: 1500,
    });
    const g = res.grid;
    expect(res.stats.L).toBeGreaterThanOrEqual(1);
    expect(res.stats.L).toBeLessThan(3); // sharp voxel edges: kinks + ε steps (the smooth scan: ~1.5)
    expect(res.stats.slack).toBeLessThan(1e-4);
    const r = rng(5);
    let over = -Infinity;
    for (let t = 0; t < 3000; t++) {
      const p = [(r() * 1.6 - 0.3) * N * S, (r() * 1.6 - 0.3) * N * S, (r() * 1.6 - 0.3) * N * S];
      const wp = toWorld(p);
      const e = exactLocal(p);
      const F = gridValueLocal(g, wp[0], wp[1], wp[2]);
      over = Math.max(over, F - e);
      // sign away from the surface (the zero-set tolerance of the finest level is < 1 mm here)
      if (Math.abs(e) > 0.001) expect(Math.sign(F)).toBe(Math.sign(e));
    }
    expect(over).toBeLessThanOrEqual(res.stats.slack);
    // the well: air along its axis down to its floor (at 3 voxels), solid below the floor
    for (const depth of [0, 4, 8, 12, 16, 19]) {
      const p = [4 * S, N * S - depth / 1000, 4 * S];
      const wp = toWorld(p);
      const F = gridValueLocal(g, wp[0], wp[1], wp[2]);
      expect(exactLocal(p)).toBeGreaterThan(0);
      expect(F).toBeGreaterThan(0.0005);
      // the well wall's label (below the rim)
      if (depth >= 4) expect(g.palette[gridLabelLocal(g, wp[0], wp[1], wp[2])]).toBe('ear_canal');
    }
    for (const depth of [22, 26]) {
      const wp = toWorld([4 * S, N * S - depth / 1000, 4 * S]);
      expect(gridValueLocal(g, wp[0], wp[1], wp[2])).toBeLessThan(0);
    }
    // the outer faces keep the atlas label
    const wp = toWorld([4 * S, -0.0005, 1 * S]);
    expect(g.palette[gridLabelLocal(g, wp[0], wp[1], wp[2])]).toBe('body_cheek');
  }, 60000);
});
