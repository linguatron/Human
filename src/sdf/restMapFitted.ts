/**
 * The fitted rest map M: S → P of the scanned body (rest-map type 'fitted', class FittedMap in
 * restMap.ts, which imports this module so that every thread that knows rest maps knows this type).
 *
 *     M(x) = x + Σ_l u_l(x),   u_l(x) = q_l · Σ_ijk Q_l[ijk] · B((x − o_l)/h_l − (i, j, k))
 *
 * B is the tensor-product uniform cubic B-spline (C2), Q_l the int16 coefficients of level l (q_l its step, m),
 * coefficient (i, j, k) sits at o_l + h_l·(i, j, k); coefficients outside a level's array are zero, so the level is
 * exactly zero outside (o_l − 2h_l, o_l + (n_l + 1)h_l) and M = id exactly outside the map's support — the whole map
 * is C2 everywhere. Levels are coarse to fine (the body map v2: 32 → 8 → 4 mm, read from the header); every level is
 * stored as sparse 8³ bricks.
 *
 * The asset (format "HRM1", written by the offline fit, see tools/restmap/node.ts for Node and
 * restMapLoad.ts for the browser) is self-describing:
 *   "HRM1" | u32 header length | JSON header (padded so the data starts 8-aligned) | data blocks (8-aligned offsets)
 *   per level: table int32[nb_x·nb_y·nb_z] (brick slot or −1, index bx + nb_x·(by + nb_y·bz)) and the brick
 *   coefficients int16, slot-major, then component, then li + 8·(lj + 8·lk), stored as deltas along li (li = 0
 *   absolute) split into a low-byte plane followed by a high-byte plane (both compress well);
 *   bounds: float32 planes du, L, smin over n³ cells of the inner box (the body, header bounds.box; cell
 *   i + n·(j + n·k)): certified sup ‖J_M − I‖₂, sup ‖J_M‖₂ and inf σ_min(J_M) per cell, rounded outward, plus one
 *   triple (bounds.outer) for the rest of the support. They come from fine cells (the kmin level-0 cells): per cell
 *   the Bernstein hull of J_u (convex-hull property of each level's cell polynomial, summed over the levels)
 *   intersected with J_u(centre) ± Σ_e max|∂²u/∂x_d∂x_e|·half extent_e — the BoundPyramid of RestMap is built on them;
 *   kmin levels: uint8 node values v/255 of a continuous field kmin_k(x) (trilinear over a node grid of spacing g_k,
 *   constant `out` outside, equal to `out` on the grid's boundary nodes) with
 *       kmin_k(x) ≤ 1 / σ_max(J_M(y))   for every y with |y − x| ≤ r_k.
 *
 * Evaluation is double precision; the offline Python reference (the fit's asset.py / bsmap.py) evaluates the same
 * coefficients the same way (tests: parity ≤ 1e-6 m, in practice ~1e-15).
 */
import type { Box, V3 } from './types';

export const FITTED_MAGIC = 'HRM1';

export interface FittedLevel {
  readonly name: string;
  readonly h: number;
  readonly inv: number;
  readonly o: V3;
  readonly n: V3;
  readonly q: number;
  readonly nb: V3;
  /** Brick slots (−1: zero brick). */
  readonly table: Int32Array;
  /** Decoded int16 coefficients (absolute values). */
  readonly coef: Int16Array;
  /** Open support box (o − 2h, o + (n + 1)h): the level is zero outside. */
  readonly lo: V3;
  readonly hi: V3;
}

export interface KminLevel {
  /** Node spacing (m), neighbourhood radius (m), node grid origin and node counts. */
  readonly g: number;
  readonly r: number;
  readonly o: V3;
  readonly n: V3;
  /** Node values ×255. */
  readonly v: Uint8Array;
  /** Value outside the node grid (= every boundary node's value). */
  readonly out: number;
}

export interface FittedHeader {
  format: string;
  version: number;
  brick: number;
  encoding: string;
  support: Box;
  levels: { name: string; h: number; o: V3; n: V3; q: number; nb: V3; bricks: number; table: number; coef: number }[];
  blocks: Record<string, { off: number; dtype: string; len: number }>;
  bounds: { n: number; block: string; box: Box; outer: { du: number; L: number; smin: number } };
  kmin: { g: number; r: number; o: V3; n: V3; block: string; out: number }[];
  global: { L: number; Linv: number; du: number; smin: number; maxDisp: number };
  meta?: Record<string, unknown>;
}

export interface FittedData {
  readonly header: FittedHeader;
  readonly support: Box;
  readonly levels: readonly FittedLevel[];
  /** Pyramid cells per axis of the baked bounds (over boundsBox) and the planes du, L, smin. */
  readonly boundsN: number;
  readonly boundsBox: Box;
  /** Bounds over the support outside boundsBox. */
  readonly outer: { readonly du: number; readonly L: number; readonly smin: number };
  readonly bDu: Float32Array;
  readonly bL: Float32Array;
  readonly bSmin: Float32Array;
  readonly kmin: readonly KminLevel[];
  readonly maxDisp: number;
}

const BR = 8, BR3 = 512;

/** Whether bytes start with the fitted-map magic. */
export function isFittedBytes(b: Uint8Array): boolean {
  return b.length >= 8 && b[0] === 0x48 && b[1] === 0x52 && b[2] === 0x4d && b[3] === 0x31;
}

/** Decode an (uncompressed) asset. Throws on a malformed buffer. */
export function decodeFitted(buf: ArrayBuffer | Uint8Array): FittedData {
  const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  if (!isFittedBytes(bytes)) throw new Error('fitted rest map: bad magic (expected HRM1; gzipped bytes must be inflated first)');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hl = dv.getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + hl))) as FittedHeader;
  if (header.format !== 'human-restmap' || header.version !== 1 || header.brick !== BR || header.encoding !== 'delta-li-planes') {
    throw new Error(`fitted rest map: unsupported asset (${header.format} v${header.version}, brick ${header.brick}, ${header.encoding})`);
  }
  // copies: the views must be aligned whatever the buffer's offset, and the map must not alias the spec's buffer
  const i32 = (off: number, len: number): Int32Array => {
    const o = new Int32Array(len);
    for (let i = 0; i < len; i++) o[i] = dv.getInt32(off + 4 * i, true);
    return o;
  };
  const f32 = (off: number, len: number): Float32Array => {
    const o = new Float32Array(len);
    for (let i = 0; i < len; i++) o[i] = dv.getFloat32(off + 4 * i, true);
    return o;
  };
  const levels: FittedLevel[] = header.levels.map((lv) => {
    const nbt = lv.nb[0] * lv.nb[1] * lv.nb[2];
    const table = i32(lv.table, nbt);
    const cnt = lv.bricks * 3 * BR3;
    const lo8 = bytes.subarray(lv.coef, lv.coef + cnt), hi8 = bytes.subarray(lv.coef + cnt, lv.coef + 2 * cnt);
    const coef = new Int16Array(cnt);
    // undo the planes and the deltas along li (int16 wrap-around, as written)
    for (let r = 0; r < cnt; r += BR) {
      let acc = 0;
      for (let li = 0; li < BR; li++) {
        const d = ((hi8[r + li] << 8) | lo8[r + li]) << 16 >> 16;
        acc = (acc + d) << 16 >> 16;
        coef[r + li] = acc;
      }
    }
    for (let s = 0; s < nbt; s++) if (table[s] < -1 || table[s] >= lv.bricks) throw new Error(`fitted rest map: bad brick slot in level ${lv.name}`);
    const h = lv.h;
    return {
      name: lv.name, h, inv: 1 / h, o: lv.o, n: lv.n, q: lv.q, nb: lv.nb, table, coef,
      lo: [lv.o[0] - 2 * h, lv.o[1] - 2 * h, lv.o[2] - 2 * h],
      hi: [lv.o[0] + (lv.n[0] + 1) * h, lv.o[1] + (lv.n[1] + 1) * h, lv.o[2] + (lv.n[2] + 1) * h],
    };
  });
  const bn = header.bounds.n, n3 = bn * bn * bn;
  const bb = header.blocks[header.bounds.block];
  if (!bb || bb.len !== 3 * n3) throw new Error('fitted rest map: bad bounds block');
  const all = f32(bb.off, 3 * n3);
  const kmin: KminLevel[] = header.kmin.map((k) => {
    const b = header.blocks[k.block];
    if (!b || b.len !== k.n[0] * k.n[1] * k.n[2]) throw new Error('fitted rest map: bad kmin block');
    return { g: k.g, r: k.r, o: k.o, n: k.n, v: bytes.slice(b.off, b.off + b.len), out: k.out };
  });
  return {
    header, support: header.support, levels, boundsN: bn, boundsBox: header.bounds.box, outer: header.bounds.outer,
    bDu: all.subarray(0, n3), bL: all.subarray(n3, 2 * n3), bSmin: all.subarray(2 * n3, 3 * n3),
    kmin, maxDisp: header.global.maxDisp,
  };
}

// cubic B-spline weights and their t-derivatives (scratch)
const WX = new Float64Array(4), WY = new Float64Array(4), WZ = new Float64Array(4);
const DX = new Float64Array(4), DY = new Float64Array(4), DZ = new Float64Array(4);

function basis(t: number, w: Float64Array, d: Float64Array | null): void {
  const t2 = t * t, t3 = t2 * t, s = 1 - t;
  w[0] = (s * s * s) / 6;
  w[1] = (3 * t3 - 6 * t2 + 4) / 6;
  w[2] = (-3 * t3 + 3 * t2 + 3 * t + 1) / 6;
  w[3] = t3 / 6;
  if (d) {
    d[0] = (-s * s) / 2;
    d[1] = (3 * t2 - 4 * t) / 2;
    d[2] = (-3 * t2 + 2 * t + 1) / 2;
    d[3] = t2 / 2;
  }
}

/**
 * u_l(x) added to acc[0..2] and, with jac, J_ul(x) to acc[3..11] (row-major ∂u_i/∂x_j).
 */
function addLevel(L: FittedLevel, x: number, y: number, z: number, acc: Float64Array, jac: boolean): void {
  if (!(x > L.lo[0] && x < L.hi[0] && y > L.lo[1] && y < L.hi[1] && z > L.lo[2] && z < L.hi[2])) return;
  const fx = (x - L.o[0]) / L.h, fy = (y - L.o[1]) / L.h, fz = (z - L.o[2]) / L.h;
  const ix = Math.floor(fx), iy = Math.floor(fy), iz = Math.floor(fz);
  basis(fx - ix, WX, jac ? DX : null);
  basis(fy - iy, WY, jac ? DY : null);
  basis(fz - iz, WZ, jac ? DZ : null);
  const nx = L.n[0], ny = L.n[1], nz = L.n[2], nbx = L.nb[0], nby = L.nb[1];
  const table = L.table, coef = L.coef;
  let ux = 0, uy = 0, uz = 0;
  let j00 = 0, j01 = 0, j02 = 0, j10 = 0, j11 = 0, j12 = 0, j20 = 0, j21 = 0, j22 = 0;
  for (let c = 0; c < 4; c++) {
    const k = iz - 1 + c;
    if (k < 0 || k >= nz) continue;
    const bk = k >> 3, lk = k & 7;
    for (let b = 0; b < 4; b++) {
      const j = iy - 1 + b;
      if (j < 0 || j >= ny) continue;
      const bj = j >> 3, lj = j & 7;
      const wyz = WY[b] * WZ[c];
      const rowT = nbx * (bj + nby * bk);
      const rowL = 8 * (lj + 8 * lk);
      for (let a = 0; a < 4; a++) {
        const i = ix - 1 + a;
        if (i < 0 || i >= nx) continue;
        const slot = table[(i >> 3) + rowT];
        if (slot < 0) continue;
        const base = slot * 1536 + (i & 7) + rowL;
        const cx = coef[base], cy = coef[base + BR3], cz = coef[base + 2 * BR3];
        const w = WX[a] * wyz;
        ux += w * cx; uy += w * cy; uz += w * cz;
        if (jac) {
          const gx = DX[a] * wyz, gy = WX[a] * DY[b] * WZ[c], gz = WX[a] * WY[b] * DZ[c];
          j00 += gx * cx; j01 += gy * cx; j02 += gz * cx;
          j10 += gx * cy; j11 += gy * cy; j12 += gz * cy;
          j20 += gx * cz; j21 += gy * cz; j22 += gz * cz;
        }
      }
    }
  }
  const q = L.q;
  acc[0] += q * ux; acc[1] += q * uy; acc[2] += q * uz;
  if (jac) {
    const s = q / L.h;
    acc[3] += s * j00; acc[4] += s * j01; acc[5] += s * j02;
    acc[6] += s * j10; acc[7] += s * j11; acc[8] += s * j12;
    acc[9] += s * j20; acc[10] += s * j21; acc[11] += s * j22;
  }
}

const ACC = new Float64Array(12);

function inSupport(d: FittedData, x: number, y: number, z: number): boolean {
  const s = d.support;
  return x > s[0] && x < s[3] && y > s[1] && y < s[4] && z > s[2] && z < s[5];
}

/** M(x) → out[o..o+2]. */
export function fittedApply(d: FittedData, x: number, y: number, z: number, out: Float64Array | number[], o = 0): void {
  if (!inSupport(d, x, y, z)) { out[o] = x; out[o + 1] = y; out[o + 2] = z; return; }
  const a = ACC;
  a[0] = 0; a[1] = 0; a[2] = 0;
  for (const L of d.levels) addLevel(L, x, y, z, a, false);
  out[o] = x + a[0]; out[o + 1] = y + a[1]; out[o + 2] = z + a[2];
}

/** M(x) → P, J_M(x) → J (row-major). */
export function fittedJacobian(d: FittedData, x: number, y: number, z: number, P: Float64Array | number[], J: Float64Array | number[]): void {
  const a = ACC;
  a.fill(0);
  if (inSupport(d, x, y, z)) for (const L of d.levels) addLevel(L, x, y, z, a, true);
  P[0] = x + a[0]; P[1] = y + a[1]; P[2] = z + a[2];
  for (let i = 0; i < 9; i++) J[i] = a[3 + i] + (i % 4 === 0 ? 1 : 0);
}

/** u of the coarsest level only (the Newton seed of W). */
export function fittedCoarse(d: FittedData, x: number, y: number, z: number, out: Float64Array | number[]): void {
  const a = ACC;
  a[0] = 0; a[1] = 0; a[2] = 0;
  if (d.levels.length && inSupport(d, x, y, z)) addLevel(d.levels[0], x, y, z, a, false);
  out[0] = a[0]; out[1] = a[1]; out[2] = a[2];
}

/**
 * Continuous lower bound of 1 / σ_max(J_M) over the ball of radius r around x: the finest kmin level whose radius is
 * ≥ r (trilinear over its node grid, its `out` value outside); 1 / L (the global bound) when r exceeds every level.
 */
export function fittedKmin(d: FittedData, x: number, y: number, z: number, r: number, globalL: number): number {
  let K: KminLevel | null = null;
  for (const k of d.kmin) if (k.r >= r) { K = k; break; }
  if (!K) return 1 / globalL;
  const fx = (x - K.o[0]) / K.g, fy = (y - K.o[1]) / K.g, fz = (z - K.o[2]) / K.g;
  const nx = K.n[0], ny = K.n[1], nz = K.n[2];
  if (!(fx >= 0 && fy >= 0 && fz >= 0 && fx <= nx - 1 && fy <= ny - 1 && fz <= nz - 1)) return K.out;
  const i = Math.min(nx - 2, Math.floor(fx)), j = Math.min(ny - 2, Math.floor(fy)), k = Math.min(nz - 2, Math.floor(fz));
  const tx = fx - i, ty = fy - j, tz = fz - k;
  const v = K.v, sy = nx, sz = nx * ny;
  const b = i + sy * j + sz * k;
  const c00 = v[b] + (v[b + 1] - v[b]) * tx, c10 = v[b + sy] + (v[b + sy + 1] - v[b + sy]) * tx;
  const c01 = v[b + sz] + (v[b + sz + 1] - v[b + sz]) * tx, c11 = v[b + sz + sy] + (v[b + sz + sy + 1] - v[b + sz + sy]) * tx;
  const c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
  return (c0 + (c1 - c0) * tz) / 255;
}

/** Index of the baked bounds cell holding the point (clamped to the bounds box). */
export function boundsCell(d: FittedData, x: number, y: number, z: number): number {
  const s = d.boundsBox, n = d.boundsN;
  const f = (v: number, a: number): number => Math.min(n - 1, Math.max(0, Math.floor(((v - s[a]) / (s[a + 3] - s[a])) * n)));
  return f(x, 0) + n * (f(y, 1) + n * f(z, 2));
}
