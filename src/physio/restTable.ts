/**
 * The physiology field in the scan space (scan mode, plan R2: out/tripo/design/plan.md).
 *
 * The field d_P (field.ts) is authored in the atlas space P; everything drawn and queried lives in the scan
 * space S, related by the fitted rest map M = W⁻¹: S → P (sdf/restMap.ts). A vertex drawn at y has its rest
 * point M(y) in P; the tissue there moves to M(y) + d_P(M(y)), which is drawn at W(M(y) + d_P(M(y))). So the
 * drawn displacement of y is the field pushed forward through the map:
 *
 *     D(y) = y* − y,   M(y*) = M(y) + d_P(M(y))      (≈ J_M(y)⁻¹·d_P(M(y)) to first order).
 *
 * (A single translation of the field, the former REST_SHIFT, was off by up to ≈ 14 mm in the trunk; the plan's
 * shortcut y + d_P(M(y)) leaves out J_M − I, which the fitted map makes large: ‖J_M − I‖ reaches 0.4–1.8 in the
 * trunk, the drawn motion up to 1.7 × d_P.)
 *
 * One discrete M̃ is used by every consumer, the GPU (glsl.ts PHYSIO_MAP) and the CPU (field.ts): this table of
 * u = M − id sampled every TABLE_H over the S image of SUPPORT_ALL (+ a margin), interpolated trilinearly
 * (clamped onto the table outside it), stored as half floats relative to a constant c (the GPU texture holds
 * exactly the values the CPU reads). M̃(y) = y + ũ(y), J̃ = I + ∇ũ (the trilinear gradient). y* solves
 * y* + ũ(y*) = y + ũ(y) + d: the linear step D₀ = J̃(y)⁻¹·d, then one Newton step
 *
 *     D = D₀ − J̃(y + D₀)⁻¹·(D₀ + ũ(y + D₀) − ũ(y) − d),
 *
 * exactly 0 where d is 0 (at rest the map changes nothing). Outside the table D = 0 (M(y) is outside every
 * support there). The bounds (maxDisplacementIn, the culling residual) scale the field's by k ≈ 1 / σ_min(J̃)
 * over the region (`blockK`: per block of cells, from σ_min at the cell centres with a margin; 1.65–2.15 in the
 * supports, the map's true σ_min there is ≥ 0.59). Error against the exact W(M(y) + d_P(M(y))) − y and the
 * bounds: tests/physio-scan.test.ts.
 */
import type { Box } from '../sdf/types';
import type { RestMap } from '../sdf/restMap';

/** Node spacing of the table (m): trilinear error of M ≤ 0.05 mm at the valves, ≤ 0.5 mm at the trunk's edges. */
export const TABLE_H = 0.006;
/** Spacing of the pre-pass that finds the S image of the supports (m). */
const COARSE = 0.01;
/** Cells per side of the bound blocks (pBox, blockK). */
const BLOCK = 8;
/** Floor of σ_min(J̃) in the bounds (the fitted map certifies inf σ_min(J_M) ≥ 0.08). */
const SMIN_FLOOR = 0.05;
/**
 * Margin of the bound factor over 1 / σ_min(J̃) at the cell centres (σ_min varies within a cell and D is not
 * exactly J̃⁻¹·d): tests/physio-scan.test.ts checks |D| ≤ maxDisplacementIn on samples.
 */
const K_MARGIN = 1.25;
/** Below this |det J̃| a step falls back to the identity (never in the fitted map; the GPU does the same). */
export const DET_MIN = 1e-3;

export interface RestTable {
  /** The rest map it samples. */
  readonly map: RestMap;
  /** S position of node (0, 0, 0) (m), node spacing (m), node counts per axis (≥ 2). */
  readonly o: readonly [number, number, number];
  readonly h: number;
  readonly n: readonly [number, number, number];
  /** S box of the nodes: D = 0 outside it. */
  readonly box: Box;
  /** The constant part of u (m, a float32 value): ũ = c + the interpolated node values. */
  readonly c: readonly [number, number, number];
  /** Node values − c (decoded half floats, 3 per node, x fastest). */
  readonly u: Float32Array;
  /** The same as RGBA half floats (GPU texture; alpha 0). */
  readonly half: Uint16Array;
  /** Blocks of BLOCK³ cells per axis; per block min and max of ũ − c over its nodes (3 each). */
  readonly bn: readonly [number, number, number];
  readonly bmin: Float32Array;
  readonly bmax: Float32Array;
  /** Per block: K_MARGIN / (the smallest σ_min(J̃) at its cell centres, ≥ SMIN_FLOOR). */
  readonly bk: Float32Array;
  /** The largest bk (any box). */
  readonly k: number;
}

// ───────────────────────── half floats ─────────────────────────

/** Nearest half float (bits) of v (|v| < 65504). */
export function toHalf(v: number): number {
  const s = v < 0 || Object.is(v, -0) ? 0x8000 : 0;
  const a = Math.abs(v);
  if (!(a >= 2 ** -14)) return s | Math.round(a / 2 ** -24); // subnormal (1024: the smallest normal)
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e--;
  else if (2 ** (e + 1) <= a) e++;
  let m = Math.round((a / 2 ** e - 1) * 1024);
  if (m === 1024) { m = 0; e++; }
  if (e > 15) return s | 0x7bff;
  return s | ((e + 15) << 10) | m;
}

/** The value of half-float bits. */
export function fromHalf(b: number): number {
  const s = b & 0x8000 ? -1 : 1, e = (b >> 10) & 0x1f, m = b & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + m / 1024);
}

// ───────────────────────── 3 × 3 helpers ─────────────────────────

/** Smallest singular value of the row-major 3 × 3 matrix a (eigenvalues of aᵀa, trigonometric method). */
function sigmaMin3(a: ArrayLike<number>): number {
  const m00 = a[0] * a[0] + a[3] * a[3] + a[6] * a[6];
  const m11 = a[1] * a[1] + a[4] * a[4] + a[7] * a[7];
  const m22 = a[2] * a[2] + a[5] * a[5] + a[8] * a[8];
  const m01 = a[0] * a[1] + a[3] * a[4] + a[6] * a[7];
  const m02 = a[0] * a[2] + a[3] * a[5] + a[6] * a[8];
  const m12 = a[1] * a[2] + a[4] * a[5] + a[7] * a[8];
  const p1 = m01 * m01 + m02 * m02 + m12 * m12;
  const q = (m00 + m11 + m22) / 3;
  if (p1 < 1e-30) return Math.sqrt(Math.max(0, Math.min(m00, m11, m22)));
  const p = Math.sqrt(((m00 - q) ** 2 + (m11 - q) ** 2 + (m22 - q) ** 2 + 2 * p1) / 6);
  const b00 = (m00 - q) / p, b11 = (m11 - q) / p, b22 = (m22 - q) / p, b01 = m01 / p, b02 = m02 / p, b12 = m12 / p;
  const det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
  const phi = Math.acos(Math.max(-1, Math.min(1, det / 2))) / 3;
  return Math.sqrt(Math.max(0, q + 2 * p * Math.cos(phi + (2 * Math.PI) / 3)));
}

/**
 * b ← (I + G)⁻¹·b, G row-major (G[3i + a] = ∂ũ_i/∂x_a); |det| < DET_MIN: b unchanged (glsl.ts phSolve).
 */
function solveIG(G: ArrayLike<number>, b: Float64Array | number[]): void {
  const a0 = 1 + G[0], a1 = G[1], a2 = G[2], a3 = G[3], a4 = 1 + G[4], a5 = G[5], a6 = G[6], a7 = G[7], a8 = 1 + G[8];
  const c0 = a4 * a8 - a5 * a7, c1 = a5 * a6 - a3 * a8, c2 = a3 * a7 - a4 * a6;
  const det = a0 * c0 + a1 * c1 + a2 * c2;
  if (!(Math.abs(det) >= DET_MIN)) return;
  const k = 1 / det, x = b[0], y = b[1], z = b[2];
  b[0] = (c0 * x + (a2 * a7 - a1 * a8) * y + (a1 * a5 - a2 * a4) * z) * k;
  b[1] = (c1 * x + (a0 * a8 - a2 * a6) * y + (a2 * a3 - a0 * a5) * z) * k;
  b[2] = (c2 * x + (a1 * a6 - a0 * a7) * y + (a0 * a4 - a1 * a3) * z) * k;
}

// ───────────────────────── build ─────────────────────────

/**
 * An S box containing W(b) (b a P box), padded by `pad`: the nodes of a COARSE grid over the map's crude image
 * box whose M lies within L·(√3/2)·COARSE of b (L = sup ‖J_M‖ there: every point of W(b) is within half a cell
 * diagonal of such a node), their bounding box + COARSE.
 */
function imageBox(map: RestMap, b: Box, pad: number): Box {
  const crude = map.toS(b);
  const L = map.boxBounds(crude).L;
  const m = L * (Math.sqrt(3) / 2) * COARSE * (1 + 1e-9);
  const out: Box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  const n = [0, 1, 2].map((a) => Math.ceil((crude[a + 3] - crude[a]) / COARSE) + 1);
  const q = new Float64Array(3);
  for (let k = 0; k < n[2]; k++) {
    const z = crude[2] + k * COARSE;
    for (let j = 0; j < n[1]; j++) {
      const y = crude[1] + j * COARSE;
      for (let i = 0; i < n[0]; i++) {
        const x = crude[0] + i * COARSE;
        map.apply(x, y, z, q, 0);
        if (q[0] < b[0] - m || q[1] < b[1] - m || q[2] < b[2] - m || q[0] > b[3] + m || q[1] > b[4] + m || q[2] > b[5] + m) continue;
        out[0] = Math.min(out[0], x); out[1] = Math.min(out[1], y); out[2] = Math.min(out[2], z);
        out[3] = Math.max(out[3], x); out[4] = Math.max(out[4], y); out[5] = Math.max(out[5], z);
      }
    }
  }
  if (!(out[0] <= out[3])) return [...crude] as Box;
  const e = COARSE + pad;
  return [out[0] - e, out[1] - e, out[2] - e, out[3] + e, out[4] + e, out[5] + e];
}

/**
 * Sample the rest map over the S image of the P box `support` (SUPPORT_ALL; + `pad`, where the Newton iterates
 * of points near the supports land): nodes every h, ũ − c in half floats, the block bounds. ≈ 0.75 M nodes at
 * h = 6 mm (≈ 1 s; built once, lazily, when the field is first queried in the scan space).
 */
export function buildRestTable(map: RestMap, support: Box, h = TABLE_H, pad = 0.01): RestTable {
  const ib = imageBox(map, support, pad);
  const o: [number, number, number] = [ib[0], ib[1], ib[2]];
  const n = [0, 1, 2].map((a) => Math.max(2, Math.ceil((ib[a + 3] - o[a]) / h) + 1)) as [number, number, number];
  const [nx, ny, nz] = n, N = nx * ny * nz;
  const raw = new Float64Array(3 * N), q = new Float64Array(3);
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let k = 0, i3 = 0; k < nz; k++) {
    const z = o[2] + k * h;
    for (let j = 0; j < ny; j++) {
      const y = o[1] + j * h;
      for (let i = 0; i < nx; i++, i3 += 3) {
        const x = o[0] + i * h;
        map.apply(x, y, z, q, 0);
        raw[i3] = q[0] - x; raw[i3 + 1] = q[1] - y; raw[i3 + 2] = q[2] - z;
        for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], raw[i3 + a]); hi[a] = Math.max(hi[a], raw[i3 + a]); }
      }
    }
  }
  // c: the middle of the range (the smallest half-float magnitudes), a float32 value (the GPU's uniform)
  const c = [0, 1, 2].map((a) => Math.fround((lo[a] + hi[a]) / 2)) as [number, number, number];
  const u = new Float32Array(3 * N), half = new Uint16Array(4 * N);
  for (let p = 0; p < N; p++) {
    for (let a = 0; a < 3; a++) {
      const b = toHalf(raw[3 * p + a] - c[a]);
      half[4 * p + a] = b;
      u[3 * p + a] = fromHalf(b);
    }
  }
  // blocks: block b holds the cells b·BLOCK … b·BLOCK + BLOCK − 1 (the nodes b·BLOCK … (b + 1)·BLOCK)
  const bn = [0, 1, 2].map((a) => Math.ceil((n[a] - 1) / BLOCK)) as [number, number, number];
  const NB = bn[0] * bn[1] * bn[2];
  const bmin = new Float32Array(3 * NB).fill(Infinity), bmax = new Float32Array(3 * NB).fill(-Infinity);
  const bs = new Float64Array(NB).fill(Infinity);
  const at = (i: number, j: number, k: number) => 3 * (i + nx * (j + ny * k));
  const A = new Float64Array(9);
  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const p = at(i, j, k);
        // the node belongs to the blocks of the cells around it
        for (let dk = 0; dk < 2; dk++) {
          const ck = k - dk; if (ck < 0 || ck > nz - 2) continue;
          for (let dj = 0; dj < 2; dj++) {
            const cj = j - dj; if (cj < 0 || cj > ny - 2) continue;
            for (let di = 0; di < 2; di++) {
              const ci = i - di; if (ci < 0 || ci > nx - 2) continue;
              const b = 3 * (Math.floor(ci / BLOCK) + bn[0] * (Math.floor(cj / BLOCK) + bn[1] * Math.floor(ck / BLOCK)));
              for (let a = 0; a < 3; a++) {
                if (u[p + a] < bmin[b + a]) bmin[b + a] = u[p + a];
                if (u[p + a] > bmax[b + a]) bmax[b + a] = u[p + a];
              }
            }
          }
        }
        if (i > nx - 2 || j > ny - 2 || k > nz - 2) continue;
        // cell (i, j, k): σ_min(I + ∇ũ) at its centre (column a of ∇ũ: the mean of the cell's 4 a-edges / h)
        for (let a = 0; a < 3; a++) {
          const s = a === 0 ? 3 : a === 1 ? 3 * nx : 3 * nx * ny;
          const o1 = a === 0 ? 3 * nx : 3, o2 = a === 2 ? 3 * nx : 3 * nx * ny;
          for (let r = 0; r < 3; r++) {
            const q0 = p + r, q1 = q0 + o1, q2 = q0 + o2, q3 = q1 + o2;
            const e = u[q0 + s] - u[q0] + u[q1 + s] - u[q1] + u[q2 + s] - u[q2] + u[q3 + s] - u[q3];
            A[3 * r + a] = (r === a ? 1 : 0) + e / (4 * h);
          }
        }
        const sm = sigmaMin3(A);
        const b = Math.floor(i / BLOCK) + bn[0] * (Math.floor(j / BLOCK) + bn[1] * Math.floor(k / BLOCK));
        if (sm < bs[b]) bs[b] = sm;
      }
    }
  }
  const bk = new Float32Array(NB);
  let kmax = 1;
  for (let b = 0; b < NB; b++) {
    bk[b] = Math.fround(K_MARGIN / Math.max(SMIN_FLOOR, Math.min(1, bs[b])));
    kmax = Math.max(kmax, bk[b]);
  }
  const box: Box = [o[0], o[1], o[2], o[0] + (nx - 1) * h, o[1] + (ny - 1) * h, o[2] + (nz - 1) * h];
  return { map, o, h, n, box, c, u, half, bn, bmin, bmax, bk, k: kmax };
}

// ───────────────────────── evaluation ─────────────────────────

/** The S point is on the table (D = 0 elsewhere). Same test as glsl.ts phMapIn. */
export function onTable(T: RestTable, x: number, y: number, z: number): boolean {
  const b = T.box;
  return x >= b[0] && y >= b[1] && z >= b[2] && x <= b[3] && y <= b[4] && z <= b[5];
}

/**
 * ũ(x) → out (m) and, given G, its gradient (row-major: G[3i + a] = ∂ũ_i/∂x_a; 0 along an axis where x is
 * clamped onto the table): trilinear in the node values, c added. The same operations as glsl.ts phMapU.
 */
export function tableU(T: RestTable, x: number, y: number, z: number, out: Float64Array | number[], G?: Float64Array | number[]): void {
  const { o, h, n, u } = T;
  const rx = (x - o[0]) / h, ry = (y - o[1]) / h, rz = (z - o[2]) / h;
  const fx = rx < 0 ? 0 : rx > n[0] - 1 ? n[0] - 1 : rx;
  const fy = ry < 0 ? 0 : ry > n[1] - 1 ? n[1] - 1 : ry;
  const fz = rz < 0 ? 0 : rz > n[2] - 1 ? n[2] - 1 : rz;
  const i = Math.min(Math.floor(fx), n[0] - 2), j = Math.min(Math.floor(fy), n[1] - 2), k = Math.min(Math.floor(fz), n[2] - 2);
  const tx = fx - i, ty = fy - j, tz = fz - k;
  const sx = 3, sy = 3 * n[0], sz = 3 * n[0] * n[1];
  const p = 3 * (i + n[0] * (j + n[1] * k));
  const gx = fx === rx ? 1 / h : 0, gy = fy === ry ? 1 / h : 0, gz = fz === rz ? 1 / h : 0;
  for (let a = 0; a < 3; a++) {
    const q = p + a;
    const v000 = u[q], v100 = u[q + sx], v010 = u[q + sy], v110 = u[q + sy + sx];
    const v001 = u[q + sz], v101 = u[q + sz + sx], v011 = u[q + sz + sy], v111 = u[q + sz + sy + sx];
    const c00 = v000 + (v100 - v000) * tx, c10 = v010 + (v110 - v010) * tx;
    const c01 = v001 + (v101 - v001) * tx, c11 = v011 + (v111 - v011) * tx;
    const c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
    out[a] = c0 + (c1 - c0) * tz + T.c[a];
    if (G) {
      // ∂/∂x: the x-differences blended in y, z; likewise y and z
      const ex0 = (v100 - v000) + ((v110 - v010) - (v100 - v000)) * ty;
      const ex1 = (v101 - v001) + ((v111 - v011) - (v101 - v001)) * ty;
      G[3 * a] = (ex0 + (ex1 - ex0) * tz) * gx;
      G[3 * a + 1] = (c10 - c00 + ((c11 - c01) - (c10 - c00)) * tz) * gy;
      G[3 * a + 2] = (c1 - c0) * gz;
    }
  }
}

const UA = new Float64Array(3), GA = new Float64Array(9), R = new Float64Array(3);

/**
 * The push-forward: given ũ(y) = u0, ∇ũ(y) = G0 and the P displacement d (in `d`, overwritten), D = y* − y with
 * y* + ũ(y*) = y + u0 + d: the linear step and one Newton step (module comment). d = 0 stays exactly 0.
 */
export function pushForward(T: RestTable, x: number, y: number, z: number, u0: ArrayLike<number>, G0: ArrayLike<number>, d: Float64Array | number[]): void {
  const dx = d[0], dy = d[1], dz = d[2];
  if (dx === 0 && dy === 0 && dz === 0) return;
  solveIG(G0, d);
  tableU(T, x + d[0], y + d[1], z + d[2], UA, GA);
  R[0] = d[0] + (UA[0] - u0[0]) - dx; R[1] = d[1] + (UA[1] - u0[1]) - dy; R[2] = d[2] + (UA[2] - u0[2]) - dz;
  solveIG(GA, R);
  d[0] -= R[0]; d[1] -= R[1]; d[2] -= R[2];
}

/** Block index ranges [lo, hi] per axis of the cells meeting the S box (lo, hi) (clamped onto the table). */
function blockRange(T: RestTable, lo: ArrayLike<number>, hi: ArrayLike<number>, r0: number[], r1: number[]): void {
  for (let a = 0; a < 3; a++) {
    const cl = (v: number) => Math.min(T.n[a] - 2, Math.max(0, Math.floor((v - T.o[a]) / T.h)));
    r0[a] = Math.floor(cl(lo[a]) / BLOCK); r1[a] = Math.floor(cl(hi[a]) / BLOCK);
  }
}

const B0 = [0, 0, 0], B1 = [0, 0, 0];

/**
 * A P box containing M̃(y) for every y of the S box q on the table (null: q misses the table, D = 0 there):
 * q ∩ table shifted by the range of ũ over the blocks it meets.
 */
export function tablePBox(T: RestTable, q: ArrayLike<number>): Box | null {
  const b = T.box;
  const lo = [Math.max(q[0], b[0]), Math.max(q[1], b[1]), Math.max(q[2], b[2])];
  const hi = [Math.min(q[3], b[3]), Math.min(q[4], b[4]), Math.min(q[5], b[5])];
  if (!(lo[0] <= hi[0] && lo[1] <= hi[1] && lo[2] <= hi[2])) return null;
  blockRange(T, lo, hi, B0, B1);
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  const [bx, by] = T.bn;
  for (let k = B0[2]; k <= B1[2]; k++) {
    for (let j = B0[1]; j <= B1[1]; j++) {
      for (let i = B0[0]; i <= B1[0]; i++) {
        const p = 3 * (i + bx * (j + by * k));
        for (let a = 0; a < 3; a++) { mn[a] = Math.min(mn[a], T.bmin[p + a]); mx[a] = Math.max(mx[a], T.bmax[p + a]); }
      }
    }
  }
  // (+ 1 µm: the float32 rounding of the trilinear sums)
  const e = 1e-6;
  return [
    lo[0] + mn[0] + T.c[0] - e, lo[1] + mn[1] + T.c[1] - e, lo[2] + mn[2] + T.c[2] - e,
    hi[0] + mx[0] + T.c[0] + e, hi[1] + mx[1] + T.c[1] + e, hi[2] + mx[2] + T.c[2] + e,
  ];
}

/** The reach of the drawn displacement in the bounds (m): |D| stays below it (≈ 1.7 × the field's 35 mm). */
export const REACH = 0.06;

/**
 * Bound factor of the push-forward over the S box q grown by `reach` (where the points of q and their drawn
 * positions lie): the largest 1 / σ_min(J̃) of the blocks met (D ≈ J̃⁻¹·d along the way; 1 off the table).
 */
export function blockK(T: RestTable, q: ArrayLike<number>, reach: number): number {
  const b = T.box;
  const lo = [Math.max(q[0] - reach, b[0]), Math.max(q[1] - reach, b[1]), Math.max(q[2] - reach, b[2])];
  const hi = [Math.min(q[3] + reach, b[3]), Math.min(q[4] + reach, b[4]), Math.min(q[5] + reach, b[5])];
  if (!(lo[0] <= hi[0] && lo[1] <= hi[1] && lo[2] <= hi[2])) return 1;
  blockRange(T, lo, hi, B0, B1);
  const [bx, by] = T.bn;
  let k = 1;
  for (let z = B0[2]; z <= B1[2]; z++) {
    for (let y = B0[1]; y <= B1[1]; y++) {
      for (let x = B0[0]; x <= B1[0]; x++) k = Math.max(k, T.bk[x + bx * (y + by * z)]);
    }
  }
  return k;
}

/**
 * The S box of the table's nodes whose rest point lies in the P box b (padded by one node spacing): where
 * a P region is drawn (sample boxes of the parity check and the tests).
 */
export function tableSBox(T: RestTable, b: Box): Box | null {
  const { o, h, n, u, c } = T;
  const out: Box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (let k = 0, p = 0; k < n[2]; k++) {
    for (let j = 0; j < n[1]; j++) {
      for (let i = 0; i < n[0]; i++, p += 3) {
        const x = o[0] + i * h, y = o[1] + j * h, z = o[2] + k * h;
        const px = x + u[p] + c[0], py = y + u[p + 1] + c[1], pz = z + u[p + 2] + c[2];
        if (px < b[0] || py < b[1] || pz < b[2] || px > b[3] || py > b[4] || pz > b[5]) continue;
        out[0] = Math.min(out[0], x); out[1] = Math.min(out[1], y); out[2] = Math.min(out[2], z);
        out[3] = Math.max(out[3], x); out[4] = Math.max(out[4], y); out[5] = Math.max(out[5], z);
      }
    }
  }
  if (!(out[0] <= out[3])) return null;
  return [out[0] - h, out[1] - h, out[2] - h, out[3] + h, out[4] + h, out[5] + h];
}
