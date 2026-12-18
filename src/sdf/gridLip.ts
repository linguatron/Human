/**
 * Local Lipschitz certificate of a sampled SDF grid (sdf/grid.ts): a bound of |∇F| per level-0 cell of D,
 * so the mesher's emptiness test and the culling margins widen only where the grid is steep (the global
 * header.L is the largest of these: one steep fade near a fingertip widened every chunk of the body).
 *
 * ── Per cell ──
 * The same certificate as the baker's (tools/grid/bake.ts step 5), on the decoded samples and weights:
 *  - a trilinear cell: |∇| is largest at a corner (|∇|² is convex along each axis — each gradient component
 *    is affine along the other two axes), where it is the hypot of the corner's three edges / h;
 *  - a cell of level l ≥ 1 in a fade (some corner weight < 1): G_l = G_{l−1} + w·(f_l − G_{l−1}), so
 *        |∇G_l| ≤ (1 − w)|∇G_{l−1}| + w|∇f_l| + |∇w|·|f_l − G_{l−1}| ≤ max(P, bf) + bw·dmax
 *    with P the bound of the cell of the nearest coarser level present there (G_{l−1} is that level's
 *    composite on it), bf the cell's own trilinear bound, bw the trilinear bound of w, and dmax a bound of
 *    |f_l − G_{l−1}| over the cell: G_{l−1} is a convex combination of the trilinear values f_k of the levels
 *    it folds there, so dmax = max_k max over the cell's corners |f_l − f_k| (each difference is trilinear on
 *    the cell). Where G_{l−1} is one trilinear function (the baker's "single parent") this is the baker's
 *    value; deeper chains, where the baker samples every h/4 and adds a slack, cost 8 corners per level;
 *  - all corner weights 0: G_l = G_{l−1}, bound P.
 *
 * ── Which cells count ──
 * At a point p of D the composite is G_{l*}(p), l* the finest level with a brick at p (a weight-0 point of
 * it equals G_{l*−1}: the same expression). So |∇F(p)| ≤ the bound of the level-l* cell holding p, and a
 * cell matters only if some point of it has no finer brick: a cell lying wholly inside the bricks of one finer
 * level is skipped (its bound still serves as a fade parent P). The map holds, per level-0 cell, the largest
 * bound of the cells that count within it (finer cells nest in level-0 cells: shared origin, integer ratios).
 *
 * ── Over a box (inBox) ──
 * F is continuous, so for p, q in a convex box Q, |F(p) − F(q)| ≤ sup_{[p,q]} |∇F|·|p − q| ≤ L(Q)·|p − q|:
 *  - inside D: the largest map entry over the level-0 cells meeting Q;
 *  - beyond D (u outside D, c = clamp(u, D)): F's inner part is G(c) − |u − c|, whose gradient is the
 *    gradient of G along the unclamped axes plus a unit vector along the clamped ones (orthogonal), so
 *    |∇| ≤ √(|∇G(c)|² + 1), c ∈ clamp(Q): √(L_map(clamp Q)² + 1);
 *  - the surface-box term sbox is 1-Lipschitz and F = max(sbox, ·): at least 1.
 * Queries go through a max-pyramid of the map (each level halves the lattice, a cell the max of its 2³
 * children): the level where Q spans at most two cells per axis, at most 8 reads.
 *
 * Cost: one pass over every cell of every level (≈ 15 M for the scan hull) — done once where the grid is
 * decoded (sdf/gridLoad.ts: a worker in the browser) and shipped with it (grid.ts packGrid); lazily under
 * Node (GridData.lip).
 */
import type { V3 } from './types';
import { BS3, type GridData } from './grid';

/** Upward rounding of a float64 bound stored as float32 (and of the arithmetic before it). */
const UP = 1 + 1e-6;

function tri(v: ArrayLike<number>, fx: number, fy: number, fz: number): number {
  const x0 = v[0] + (v[1] - v[0]) * fx, x1 = v[2] + (v[3] - v[2]) * fx, x2 = v[4] + (v[5] - v[4]) * fx, x3 = v[6] + (v[7] - v[6]) * fx;
  const y0 = x0 + (x1 - x0) * fy, y1 = x2 + (x3 - x2) * fy;
  return y0 + (y1 - y0) * fz;
}

/** Largest gradient (per unit spacing) of a trilinear cell: at a corner, the hypot of its three edges. */
function cornerGrad(v: ArrayLike<number>): number {
  let m = 0;
  for (let n = 0; n < 8; n++) {
    const x = v[n ^ 1] - v[n], y = v[n ^ 2] - v[n], z = v[n ^ 4] - v[n];
    const g = x * x + y * y + z * z;
    if (g > m) m = g;
  }
  return Math.sqrt(m);
}

/** cornerGrad of the cell at flat index c of a lattice with strides 1, sy, sz (the 12 edges once). */
function gradAt(V: Int16Array, c: number, sy: number, sz: number): number {
  const v0 = V[c], v1 = V[c + 1], v2 = V[c + sy], v3 = V[c + sy + 1];
  const v4 = V[c + sz], v5 = V[c + sz + 1], v6 = V[c + sz + sy], v7 = V[c + sz + sy + 1];
  let x0 = v1 - v0, x1 = v3 - v2, x2 = v5 - v4, x3 = v7 - v6;
  let y0 = v2 - v0, y1 = v3 - v1, y2 = v6 - v4, y3 = v7 - v5;
  let z0 = v4 - v0, z1 = v5 - v1, z2 = v6 - v2, z3 = v7 - v3;
  x0 *= x0; x1 *= x1; x2 *= x2; x3 *= x3; y0 *= y0; y1 *= y1; y2 *= y2; y3 *= y3; z0 *= z0; z1 *= z1; z2 *= z2; z3 *= z3;
  // corner n = a + 2b + 4c: its x edge, y edge, z edge
  let m = x0 + y0 + z0, t: number;
  if ((t = x0 + y1 + z1) > m) m = t;
  if ((t = x1 + y0 + z2) > m) m = t;
  if ((t = x1 + y1 + z3) > m) m = t;
  if ((t = x2 + y2 + z0) > m) m = t;
  if ((t = x2 + y3 + z1) > m) m = t;
  if ((t = x3 + y2 + z2) > m) m = t;
  if ((t = x3 + y3 + z3) > m) m = t;
  return Math.sqrt(m);
}

/**
 * The per-level-0-cell bound map of a grid (cells (n0 − 1) per axis, x fastest), float32 rounded up, and its
 * largest entry (≤ header.L up to rounding: the same certificate on fewer cells, see the module doc).
 */
export function computeGridLip(g: GridData): { map: Float32Array; max: number } {
  const lv = g.levels, L0 = lv[0];
  const R = g.header.levels.map((l) => l.r);
  const n0x = L0.nx, n0y = L0.ny;
  const c0x = L0.nx - 1, c0y = L0.ny - 1, c0z = L0.nz - 1;
  const map = new Float32Array(c0x * c0y * c0z);
  // cell bounds of every level (fade parents): level 0 per cell, brick levels 512 per slot
  const cb: Float32Array[] = lv.map((L, l) => new Float32Array(l === 0 ? map.length : (L.val.length / BS3) * 512));
  const up = (v: number): number => {
    const f = Math.fround(v * UP);
    return f >= v ? f : Math.fround(v * (1 + 1e-5));
  };
  /**
   * A level-l cell (I, J, K) lies wholly inside the bricks of one finer level (of `from`…: the levels that
   * may cover it). Checking fewer levels only keeps more cells: still sound.
   */
  const covered = (l: number, I: number, J: number, K: number, levels: readonly number[]): boolean => {
    for (const m of levels) {
      const M = lv[m], r = R[m] / R[l];
      const x0 = (I * r) >> 3, x1 = (I * r + r - 1) >> 3, y0 = (J * r) >> 3, y1 = (J * r + r - 1) >> 3, z0 = (K * r) >> 3, z1 = (K * r + r - 1) >> 3;
      let all = true;
      for (let z = z0; z <= z1 && all; z++) for (let y = y0; y <= y1 && all; y++) for (let x = x0; x <= x1 && all; x++) {
        if (M.brick(x, y, z) < 0) all = false;
      }
      if (all) return true;
    }
    return false;
  };
  /**
   * The finer levels that may cover cells of the level-l block of cells [I0, I0 + n)³ (some of their bricks
   * overlap it); `all` when one of them has every overlapping brick (the whole block is covered).
   */
  const coverers = (l: number, I0: number, J0: number, K0: number, n: number): { all: boolean; levels: number[] } => {
    const levels: number[] = [];
    for (let m = l + 1; m < lv.length; m++) {
      const M = lv[m], r = R[m] / R[l];
      const x0 = (I0 * r) >> 3, x1 = ((I0 + n) * r - 1) >> 3, y0 = (J0 * r) >> 3, y1 = ((J0 + n) * r - 1) >> 3, z0 = (K0 * r) >> 3, z1 = ((K0 + n) * r - 1) >> 3;
      // (outside the level's index box: none)
      if (x1 < M.bx0 || y1 < M.by0 || z1 < M.bz0 || x0 >= M.bx0 + M.nbx || y0 >= M.by0 + M.nby || z0 >= M.bz0 + M.nbz) continue;
      let present = 0, total = 0;
      for (let z = z0; z <= z1; z++) for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        total++;
        if (M.brick(x, y, z) >= 0) present++;
      }
      if (present === total) return { all: true, levels };
      if (present > 0) levels.push(m);
    }
    return { all: false, levels };
  };

  // level 0: every cell (the finer levels that may cover them, per block of 8³ cells)
  {
    const V = L0.val, sc = L0.scale / L0.h, sy = n0x, sz = n0x * n0y;
    for (let K0 = 0; K0 < c0z; K0 += 8) for (let J0 = 0; J0 < c0y; J0 += 8) for (let I0 = 0; I0 < c0x; I0 += 8) {
      const cov = coverers(0, I0, J0, K0, 8);
      for (let k = K0; k < Math.min(K0 + 8, c0z); k++) for (let j = J0; j < Math.min(J0 + 8, c0y); j++) for (let i = I0; i < Math.min(I0 + 8, c0x); i++) {
        const ci = i + c0x * (j + c0y * k), c = i + sy * j + sz * k;
        const b = up(gradAt(V, c, sy, sz) * sc);
        cb[0][ci] = b;
        if (!cov.all && !(cov.levels.length && covered(0, i, j, k, cov.levels))) map[ci] = b;
      }
    }
  }

  /**
   * A fade cell of level l (corner values fl, metres): P, the bound of the cell of the nearest coarser level
   * present, and dmax ≥ |f_l − G_{l−1}| over the cell. G_{l−1} is a convex combination of the values f_k of
   * the levels k it folds (from the nearest present one down to the first at full weight over its cell, or
   * level 0: G_k = G_{k'} + w_k·(f_k − G_{k'}), w_k ∈ [0, 1]), so |f_l − G_{l−1}| ≤ max_k |f_l − f_k|; each
   * f_l − f_k is trilinear on the level-l cell (nested lattices), so largest at its corners.
   */
  let P = 0, dmax = 0;
  const fl = new Float64Array(8), fk = new Float64Array(8);
  const chain = (l: number, I: number, J: number, K: number): void => {
    P = -1; dmax = 0;
    for (let m = l - 1; m >= 0; m--) {
      const r = R[l] / R[m];
      const Im = Math.floor(I / r), Jm = Math.floor(J / r), Km = Math.floor(K / r);
      const M = lv[m];
      let base: number, sy: number, sz: number, full = true;
      if (m === 0) {
        const i = Math.min(Im, c0x - 1), j = Math.min(Jm, c0y - 1), k = Math.min(Km, c0z - 1);
        if (P < 0) P = cb[0][i + c0x * (j + c0y * k)];
        base = i + n0x * (j + n0y * k); sy = n0x; sz = n0x * n0y;
      } else {
        const s = M.brick(Im >> 3, Jm >> 3, Km >> 3);
        if (s < 0) continue;
        const o = (Im & 7) + 9 * ((Jm & 7) + 9 * (Km & 7));
        if (P < 0) P = cb[m][s * 512 + (Im & 7) + 8 * ((Jm & 7) + 8 * (Km & 7))];
        const w = M.wix[s];
        if (w >= 0) {
          const W = M.wt, q = w * BS3 + o;
          full = (W[q] & W[q + 1] & W[q + 9] & W[q + 10] & W[q + 81] & W[q + 82] & W[q + 90] & W[q + 91]) === 255;
        }
        base = s * BS3 + o; sy = 9; sz = 81;
      }
      const V = M.val, sc = M.scale;
      fk[0] = V[base]; fk[1] = V[base + 1]; fk[2] = V[base + sy]; fk[3] = V[base + sy + 1];
      fk[4] = V[base + sz]; fk[5] = V[base + sz + 1]; fk[6] = V[base + sz + sy]; fk[7] = V[base + sz + sy + 1];
      // the level-l cell's corners in the level-m cell (fractions (I + a − Im·r) / r ∈ [0, 1])
      const ax = (I - Im * r) / r, ay = (J - Jm * r) / r, az = (K - Km * r) / r, e = 1 / r;
      for (let n = 0; n < 8; n++) {
        const v = tri(fk, ax + (n & 1 ? e : 0), ay + (n & 2 ? e : 0), az + (n & 4 ? e : 0)) * sc;
        const d = Math.abs(fl[n] - v);
        if (d > dmax) dmax = d;
      }
      if (full) return;
    }
  };

  const wv = new Float64Array(8);
  for (let l = 1; l < lv.length; l++) {
    const G = lv[l], h = G.h, sc = G.scale / h;
    const ncx = c0x * R[l], ncy = c0y * R[l], ncz = c0z * R[l];
    const V = G.val, cbl = cb[l];
    for (let z = 0, ii = 0; z < G.nbz; z++) for (let y = 0; y < G.nby; y++) for (let x = 0; x < G.nbx; x++, ii++) {
      const s = G.idx[ii];
      if (s < 0) continue;
      const bi = (x + G.bx0) * 8, bj = (y + G.by0) * 8, bk = (z + G.bz0) * 8;
      const w = G.wix[s];
      const cov = coverers(l, bi, bj, bk, 8);
      for (let c = 0; c < 8; c++) for (let b = 0; b < 8; b++) for (let a = 0; a < 8; a++) {
        const I = bi + a, J = bj + b, K = bk + c;
        // (cells beyond D: never evaluated, points are clamped to D)
        if (I >= ncx || J >= ncy || K >= ncz) continue;
        const q = s * BS3 + a + 9 * (b + 9 * c);
        const bf = gradAt(V, q, 9, 81) * sc;
        let bound = bf;
        if (w >= 0) {
          const W = G.wt, qw = w * BS3 + a + 9 * (b + 9 * c);
          wv[0] = W[qw]; wv[1] = W[qw + 1]; wv[2] = W[qw + 9]; wv[3] = W[qw + 10];
          wv[4] = W[qw + 81]; wv[5] = W[qw + 82]; wv[6] = W[qw + 90]; wv[7] = W[qw + 91];
          const all = wv[0] + wv[1] + wv[2] + wv[3] + wv[4] + wv[5] + wv[6] + wv[7];
          if (all !== 8 * 255) {
            const fs = G.scale;
            fl[0] = V[q] * fs; fl[1] = V[q + 1] * fs; fl[2] = V[q + 9] * fs; fl[3] = V[q + 10] * fs;
            fl[4] = V[q + 81] * fs; fl[5] = V[q + 82] * fs; fl[6] = V[q + 90] * fs; fl[7] = V[q + 91] * fs;
            chain(l, I, J, K);
            // ∇G_l = (1 − w)∇G_{l−1} + w∇f_l + (f_l − G_{l−1})∇w
            bound = all === 0 ? P : Math.max(P, bf) + (cornerGrad(wv) / (255 * h)) * dmax;
          }
        }
        const sb = up(bound);
        cbl[s * 512 + a + 8 * (b + 8 * c)] = sb;
        if (cov.all || (cov.levels.length && covered(l, I, J, K, cov.levels))) continue;
        const r = R[l];
        const i0 = Math.min(Math.floor(I / r), c0x - 1), j0 = Math.min(Math.floor(J / r), c0y - 1), k0 = Math.min(Math.floor(K / r), c0z - 1);
        const mi = i0 + c0x * (j0 + c0y * k0);
        if (sb > map[mi]) map[mi] = sb;
      }
    }
  }
  let max = 0;
  for (let i = 0; i < map.length; i++) if (map[i] > max) max = map[i];
  return { map, max };
}

/** A max-pyramid over the per-cell map, queried by boxes (local coordinates). */
export class GridLipMap {
  private readonly lv: Float32Array[] = [];
  private readonly dims: V3[] = [];
  /** The largest entry (the whole D). */
  readonly max: number;
  constructor(
    readonly map: Float32Array,
    /** Level-0 cells per axis. */
    readonly nc: V3,
    readonly lo: V3,
    readonly h0: number,
  ) {
    if (map.length !== nc[0] * nc[1] * nc[2]) throw new Error('GridLipMap: map size');
    let cur = map, d: V3 = [nc[0], nc[1], nc[2]];
    this.lv.push(cur);
    this.dims.push(d);
    let max = 0;
    for (let i = 0; i < map.length; i++) if (map[i] > max) max = map[i];
    this.max = max;
    while (d[0] > 1 || d[1] > 1 || d[2] > 1) {
      const e: V3 = [(d[0] + 1) >> 1, (d[1] + 1) >> 1, (d[2] + 1) >> 1];
      const nx = new Float32Array(e[0] * e[1] * e[2]);
      for (let k = 0; k < d[2]; k++) for (let j = 0; j < d[1]; j++) for (let i = 0; i < d[0]; i++) {
        const v = cur[i + d[0] * (j + d[1] * k)], o = (i >> 1) + e[0] * ((j >> 1) + e[1] * (k >> 1));
        if (v > nx[o]) nx[o] = v;
      }
      cur = nx; d = e;
      this.lv.push(cur);
      this.dims.push(d);
    }
  }

  /**
   * Lipschitz bound of the grid field F over a box (local coordinates; see the module doc): the map over
   * the box clamped to D, √(· ² + 1) when the box reaches beyond D, at least 1.
   */
  inBox(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): number {
    const nc = this.nc, ih = 1 / this.h0;
    const fx0 = (x0 - this.lo[0]) * ih, fy0 = (y0 - this.lo[1]) * ih, fz0 = (z0 - this.lo[2]) * ih;
    const fx1 = (x1 - this.lo[0]) * ih, fy1 = (y1 - this.lo[1]) * ih, fz1 = (z1 - this.lo[2]) * ih;
    // (NaN boxes: the whole map)
    if (!(fx0 <= fx1 && fy0 <= fy1 && fz0 <= fz1)) return Math.sqrt(this.max * this.max + 1);
    const outside = fx0 < 0 || fy0 < 0 || fz0 < 0 || fx1 > nc[0] || fy1 > nc[1] || fz1 > nc[2];
    const cl = (v: number, n: number): number => (v < 0 ? 0 : v > n - 1 ? n - 1 : Math.floor(v));
    let i0 = cl(fx0, nc[0]), j0 = cl(fy0, nc[1]), k0 = cl(fz0, nc[2]);
    let i1 = cl(fx1, nc[0]), j1 = cl(fy1, nc[1]), k1 = cl(fz1, nc[2]);
    let lev = 0;
    while (i1 - i0 > 1 || j1 - j0 > 1 || k1 - k0 > 1) {
      i0 >>= 1; j0 >>= 1; k0 >>= 1; i1 >>= 1; j1 >>= 1; k1 >>= 1;
      lev++;
    }
    const A = this.lv[lev], d = this.dims[lev];
    let m = 0;
    for (let k = k0; k <= k1; k++) for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const v = A[i + d[0] * (j + d[1] * k)];
      if (v > m) m = v;
    }
    if (outside) m = Math.sqrt(m * m + 1) * (1 + 1e-12);
    return m > 1 ? m : 1;
  }
}
