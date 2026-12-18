/**
 * Offline baker of sampled SDF grids (src/sdf/grid.ts) from any signed field — a compiled SDF tree
 * (tests, the procedural hull) or a function (the scan hull: tools/grid/bakeScan.ts).
 *
 * Steps (all in the grid's local coordinates):
 *  1. level 0: the dense lattice over D = box + pad (spacing h0);
 *  2. finer levels (spacing h0 / R_l, nested lattices), coarse to fine: candidate 8³-cell bricks wherever
 *     the field comes within band + (fade + 2) cells of zero (inside the level's regions, if any);
 *     with `adaptive`, only the candidates where the coarser levels (as baked so far) miss the allowed
 *     error are kept, plus the bricks that keep those places at full weight (see AdaptiveOptions); fade
 *     weights 0 … 1 over `fade` cells from the boundary of the level's coverage and from ∂D
 *     (grid.ts brickWeights: derived from the brick set, not stored in version 2);
 *  3. ε per sample: the largest trilinear overestimate (interpolated exact samples − field) measured at
 *     sub³ points of every cell around it, × safety; cells fully covered by a finer level at full weight
 *     are skipped (their values never reach the field), and samples all of whose cells are covered are
 *     "don't care" (any value: the coder gives them its prediction);
 *  4. samples: integers of a quantum q per level (default h / 1024), chosen ≤ (exact − ε) / q — a lower bound —
 *     and within q of it; in coding order (grid.ts codeBricks / codeDense) the prediction itself is kept
 *     whenever it is such a value, so most residuals are 0 and the asset compresses (version 2);
 *  5. the Lipschitz certificate from the stored samples (see src/sdf/grid.ts): per cell of every level,
 *     max(parent, own trilinear bound) + |∇w|·max|f_l − G_{l−1}| in fade cells; the far field
 *     √(Lb² + 1) with Lb the tangential bound of the cells on ∂D; at least 1 (the surface box term);
 *  6. validation on random points: the declared slack (largest F − field seen, × 1.5, at least `slack`)
 *     and per-level zero-set tolerances (largest |F − field| within tolBand of the surface — default 2
 *     cells of the level — where the level is the finest at full weight, × 1.5 + q).
 *
 * bakeSteps is a generator: before it evaluates the field on a set of bricks it yields a BakeRequest, so a
 * caller can compute those values in parallel first (tools/grid/scanField.ts); bakeGrid runs it as is.
 * tools/grid/bakeHull.ts bakes the procedural body hull with it (a CLI); tools/grid/node.ts writes
 * and reads the assets under Node.
 *
 * The lower bound costs accuracy where medial kinks of the distance come near the surface (thin
 * parts of radius < ~3 cells, sharp edges): every cell around a kink is lowered by its trilinear
 * overestimate (up to ~h/2). Use a finer level (regions, adaptive) there; tol reports it per level.
 */
import type { Box, CNode, V3 } from '../../src/sdf/types';
import { evalD } from '../../src/sdf/evalScalar';
import {
  encodeGrid, decodeGrid, gridComposite, gridValueLocal, gridProbe, brickWeights, codeBricks, codeDense, BS3, MAX_LEVELS,
  GRID_VERSION, type GridData, type GridHeaderSpec, type GridLevelArrays, type GridLevelSpec,
} from '../../src/sdf/grid';

export interface BakeLevel {
  /** Spacing ratio to the previous level (an integer ≥ 2). */
  ratio: number;
  /** Half-width (m) of the band around the surface the level may cover at full weight (all of it without `adaptive`). */
  band: number;
  /** Only inside these boxes (local coordinates; the level fades out at their borders). Default: everywhere. */
  regions?: Box[];
  /** Cross-fade width in cells of this level (2…8, default 2). */
  fade?: number;
  /** Sample quantum (m; default h / 1024 of the level). */
  quantum?: number;
}

/**
 * Adaptive refinement: a finer level keeps a candidate brick only where it is needed, judged at the
 * level's lattice points p (exact field d) against the field F of the coarser levels as baked so far:
 *  - zero-set band (|d| ≤ near): |F − d| > margin·tolerance(p);
 *  - inner band (−inner ≤ d < −near): |F − d| > margin·innerTolerance;
 *  - anywhere: F ≤ 0 < d − margin·tolerance(p) (a false surface);
 *  - anywhere: |F − d| > fadeLip·fade·h / √3 (a fade there would add more than fadeLip to the certified
 *    Lipschitz bound: |∇w| ≤ √3 / (fade·h));
 * and those places are kept at full weight: every candidate brick within `fade` cells of their cells.
 */
export interface AdaptiveOptions {
  /** Allowed |F − field| in the zero-set band at a point (m). */
  tolerance: (x: number, y: number, z: number) => number;
  /** Half-width of the zero-set band (m, default 1 mm). */
  near?: number;
  /** Depth of the inner band (m, default 0: none). */
  inner?: number;
  /** Allowed error in the inner band (m, default Infinity). */
  innerTolerance?: number;
  /** Largest Lipschitz increase per fade (default 0.35; Infinity: off). */
  fadeLip?: number;
  /** Factor on the tolerances for the decisions (default 0.8). */
  margin?: number;
}

export interface BakeOptions {
  id: string;
  /** Signed field in local coordinates (negative inside), or a compiled tree (evalD). */
  field: CNode | ((x: number, y: number, z: number) => number);
  /** Label key at a point (the palette; at most 255 keys). */
  label?: (x: number, y: number, z: number) => string | null | undefined;
  /** A box containing the solid (field ≤ 0), local coordinates. */
  box: Box;
  /** Level 0 spacing (m, default 0.012). */
  h0?: number;
  /** Level 0 sample quantum (m, default h0 / 1024). */
  quantum0?: number;
  /** Domain padding around the box (m, default 3·h0; at least the surface-box margin). */
  pad?: number;
  /** Finer levels (default: one level of ratio 3, band 8 mm). */
  levels?: BakeLevel[];
  /** Keep only the needed bricks of the finer levels (default: every candidate). */
  adaptive?: AdaptiveOptions;
  /** Sub-samples per cell axis measuring the overestimate (default 3). */
  sub?: number;
  /** Safety factor on the measured overestimate (default 1.25). */
  safety?: number;
  /** Lipschitz bound of the source field, for brick screening (default 1.5). */
  srcL?: number;
  /** Margin of the stored surface box around `box` (m, default the finest spacing). */
  bbMargin?: number;
  /** Validation points per level (default 4000). */
  checks?: number;
  /** Band |field| ≤ tolBand of the declared zero-set tolerances (m; default 2 cells of each level). */
  tolBand?: number;
  /** Floor of the declared slack (m, default 1e-6). */
  slack?: number;
  /** Asset version (default grid.ts GRID_VERSION). */
  version?: number;
  /** Provenance stored in the header. */
  info?: Record<string, unknown>;
  log?: (s: string) => void;
}

/** Values the generator is about to read (the caller may compute them first): per brick (bi, bj, bk) of `level`. */
export interface BakeRequest {
  /** centres: the brick centre; lattice: its 9³ samples; sub: the sub³ points of its 8³ cells (fractions a / (sub + 1)). */
  kind: 'centres' | 'lattice' | 'sub';
  level: number;
  lo: V3;
  h: number;
  bricks: Int32Array;
}

export interface BakeLevelStats {
  h: number;
  q: number;
  bricks: number;
  /** Bricks within the band (before the adaptive choice). */
  candidates: number;
  /** Adaptive: bricks the tolerances alone would keep (without the fadeLip rule). */
  tolBricks: number;
  weightBlocks: number;
  labelBlocks: number;
  samples: number;
  /** Lattice points coded (shared ones once), those that are don't-care, and those coded with residual 0. */
  points: number;
  dontCare: number;
  zero: number;
  eps: number;
  tol: number | null;
  /** Largest certified cell bound of the level (where it reaches the field), and where. */
  lip: number;
  lipAt: { bound: number; fade: boolean; p: V3 }[];
}

export interface BakeStats {
  levels: BakeLevelStats[];
  L: number;
  Lin: number;
  Lb: number;
  slack: number;
  /** Largest overestimate F − field seen in validation (m; ≤ 0 is a strict lower bound). */
  overMax: number;
  bytes: number;
  evals: number;
  ms: number;
}

export interface BakeResult {
  /** The asset (uncompressed; tools/grid/node.ts saveGridFile gzips it). */
  bytes: Uint8Array;
  /** The decoded grid (not registered). */
  grid: GridData;
  stats: BakeStats;
}

/** Deterministic PRNG (validation points). */
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

const SQ3 = Math.sqrt(3);

/** Trilinear interpolation (the same corner order as src/sdf/grid.ts). */
function tri(v: ArrayLike<number>, fx: number, fy: number, fz: number): number {
  const x0 = v[0] + (v[1] - v[0]) * fx, x1 = v[2] + (v[3] - v[2]) * fx, x2 = v[4] + (v[5] - v[4]) * fx, x3 = v[6] + (v[7] - v[6]) * fx;
  const y0 = x0 + (x1 - x0) * fy, y1 = x2 + (x3 - x2) * fy;
  return y0 + (y1 - y0) * fz;
}

/**
 * Largest gradient (per unit spacing) of a trilinear cell with corners v (order as tri(): corner n =
 * a + 2b + 4c): at a corner, the hypot of its three incident edges.
 */
function cornerGrad(v: ArrayLike<number>): number {
  let m = 0;
  for (let n = 0; n < 8; n++) {
    const x = v[n ^ 1] - v[n], y = v[n ^ 2] - v[n], z = v[n ^ 4] - v[n];
    const g = x * x + y * y + z * z;
    if (g > m) m = g;
  }
  return Math.sqrt(m);
}

/** The same for a bilinear face (v00, v10, v01, v11). */
function faceGrad(a: number, b: number, c: number, d: number): number {
  return Math.sqrt(Math.max(
    (b - a) ** 2 + (c - a) ** 2, (b - a) ** 2 + (d - b) ** 2, (d - c) ** 2 + (c - a) ** 2, (d - c) ** 2 + (d - b) ** 2));
}

/** Corner offsets (a, b, c) in tri() order. */
const CORNERS: V3[] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
const COFF = CORNERS.map((c) => c[0] + 9 * c[1] + 81 * c[2]);

interface LevelBuild {
  R: number;
  h: number;
  fade: number;
  q: number;
  /** Cells per axis over D. */
  nc: V3;
  // level 0
  n: V3;
  // brick levels
  count: number;
  coords: Int32Array;
  b0: V3;
  bn: V3;
  idx: Int32Array;
  wix: Int32Array;
  wt: Uint8Array;
  candidates: number;
  tolBricks: number;
  /** Exact values / ε / labels per stored sample (dense: per sample; bricks: 729 per slot). */
  d: Float64Array;
  eps: Float64Array;
  lab: Uint8Array | null;
  /** Largest overestimate per cell (dense: (n − 1)³ cells; bricks: 512 per slot; NaN: outside D). */
  over: Float32Array;
  val: Int16Array;
  scale: number;
  epsMax: number;
}

/** Brick key (absolute brick coordinates < 2^16). */
const bkey = (bi: number, bj: number, bk: number): number => bi + 65536 * (bj + 65536 * bk);

export function bakeGrid(o: BakeOptions): BakeResult {
  const it = bakeSteps(o);
  for (;;) {
    const r = it.next();
    if (r.done) return r.value;
  }
}

export function* bakeSteps(o: BakeOptions): Generator<BakeRequest, BakeResult, void> {
  const t0 = performance.now();
  const log = o.log ?? (() => {});
  const tree = typeof o.field === 'function' ? null : o.field;
  let evals = 0;
  const src = tree
    ? (x: number, y: number, z: number) => { evals++; return evalD(tree, x, y, z); }
    : (() => { const f = o.field as (x: number, y: number, z: number) => number; return (x: number, y: number, z: number) => { evals++; return f(x, y, z); }; })();
  const h0 = o.h0 ?? 0.012;
  const specs = o.levels ?? [{ ratio: 3, band: 0.008 }];
  if (specs.length + 1 > MAX_LEVELS) throw new Error(`bakeGrid: at most ${MAX_LEVELS - 1} finer levels`);
  const Rs = [1];
  for (const s of specs) {
    if (!(Number.isInteger(s.ratio) && s.ratio >= 2)) throw new Error('bakeGrid: level ratios must be integers ≥ 2');
    const f = s.fade ?? 2;
    if (!(Number.isInteger(f) && f >= 2 && f <= 8)) throw new Error('bakeGrid: fade must be 2…8 cells');
    Rs.push(Rs[Rs.length - 1] * s.ratio);
  }
  const version = o.version ?? GRID_VERSION;
  const hFine = h0 / Rs[Rs.length - 1];
  const bbMargin = o.bbMargin ?? hFine;
  const pad = Math.max(o.pad ?? 3 * h0, bbMargin + h0);
  const sub = Math.max(1, Math.floor(o.sub ?? 3));
  const safety = o.safety ?? 1.25;
  const srcL = o.srcL ?? 1.5;
  const B = o.box;
  const lo: V3 = [B[0] - pad, B[1] - pad, B[2] - pad];
  const cells0: V3 = [0, 1, 2].map((a) => Math.max(1, Math.ceil((B[a + 3] + pad - lo[a]) / h0 - 1e-9))) as V3;
  const hi: V3 = [lo[0] + cells0[0] * h0, lo[1] + cells0[1] * h0, lo[2] + cells0[2] * h0];
  const bb: Box = [B[0] - bbMargin, B[1] - bbMargin, B[2] - bbMargin, B[3] + bbMargin, B[4] + bbMargin, B[5] + bbMargin];
  const ad = o.adaptive;

  // palette
  const palette: string[] = [''];
  const palIndex = new Map<string, number>();
  const labelAt = o.label
    ? (x: number, y: number, z: number): number => {
      const k = o.label!(x, y, z);
      if (!k) return 0;
      let i = palIndex.get(k);
      if (i === undefined) {
        i = palette.length;
        if (i > 255) throw new Error('bakeGrid: more than 255 labels');
        palIndex.set(k, i);
        palette.push(k);
      }
      return i;
    }
    : null;

  const subs: number[] = [];
  for (let a = 1; a <= sub; a++) subs.push(a / (sub + 1));
  const corner = new Float64Array(8);
  /** Largest (interpolated − field) inside a cell with corner values `corner` at (x0, y0, z0). */
  const overOf = (x0: number, y0: number, z0: number, h: number): number => {
    let m = 0;
    for (const fz of subs) for (const fy of subs) for (const fx of subs) {
      const v = tri(corner, fx, fy, fz) - src(x0 + fx * h, y0 + fy * h, z0 + fz * h);
      if (v > m) m = v;
    }
    return m;
  };
  const brickList = (c: Int32Array | number[]): Int32Array => Int32Array.from(c);

  // ── 1. level 0 ──
  const n0: V3 = [cells0[0] + 1, cells0[1] + 1, cells0[2] + 1];
  const N0 = n0[0] * n0[1] * n0[2];
  const NC0 = cells0[0] * cells0[1] * cells0[2];
  {
    // (requests in 8³-cell bricks of the dense lattice)
    const nb = cells0.map((c) => Math.ceil(c / 8));
    const list: number[] = [];
    for (let k = 0; k < nb[2]; k++) for (let j = 0; j < nb[1]; j++) for (let i = 0; i < nb[0]; i++) list.push(i, j, k);
    yield { kind: 'lattice', level: 0, lo, h: h0, bricks: brickList(list) };
    yield { kind: 'sub', level: 0, lo, h: h0, bricks: brickList(list) };
  }
  const L0: LevelBuild = {
    R: 1, h: h0, fade: 0, q: o.quantum0 ?? h0 / 1024, nc: cells0, n: n0, count: 0, coords: new Int32Array(0), b0: [0, 0, 0], bn: [0, 0, 0],
    idx: new Int32Array(0), wix: new Int32Array(0), wt: new Uint8Array(0), candidates: 0, tolBricks: 0,
    d: new Float64Array(N0), eps: new Float64Array(N0), lab: labelAt ? new Uint8Array(N0) : null,
    over: new Float32Array(NC0), val: new Int16Array(N0), scale: 1, epsMax: 0,
  };
  for (let k = 0, s = 0; k < n0[2]; k++) for (let j = 0; j < n0[1]; j++) for (let i = 0; i < n0[0]; i++, s++) {
    const x = lo[0] + i * h0, y = lo[1] + j * h0, z = lo[2] + k * h0;
    L0.d[s] = src(x, y, z);
    if (L0.lab) L0.lab[s] = labelAt!(x, y, z);
  }
  // the field's surface-box term (src/sdf/grid.ts: F ≥ the signed distance to bb) is a lower bound
  // only if bb contains the solid: a level-0 sample outside bb that is inside the solid means `box`
  // is wrong (the declared slack would silently absorb errors up to the size of the miss)
  for (let k = 0, s = 0; k < n0[2]; k++) for (let j = 0; j < n0[1]; j++) for (let i = 0; i < n0[0]; i++, s++) {
    if (!(L0.d[s] <= 0)) continue;
    const x = lo[0] + i * h0, y = lo[1] + j * h0, z = lo[2] + k * h0;
    if (x < bb[0] || x > bb[3] || y < bb[1] || y > bb[4] || z < bb[2] || z > bb[5]) {
      throw new Error(`bakeGrid: the field is inside the solid at (${x.toFixed(4)}, ${y.toFixed(4)}, ${z.toFixed(4)}), outside the box (+ margin): the box must contain the solid`);
    }
  }
  {
    const [nx, ny] = n0;
    for (let k = 0, c = 0; k < cells0[2]; k++) for (let j = 0; j < cells0[1]; j++) for (let i = 0; i < cells0[0]; i++, c++) {
      for (let n = 0; n < 8; n++) corner[n] = L0.d[i + CORNERS[n][0] + nx * (j + CORNERS[n][1] + ny * (k + CORNERS[n][2]))];
      L0.over[c] = overOf(lo[0] + i * h0, lo[1] + j * h0, lo[2] + k * h0, h0);
    }
  }
  const levels: LevelBuild[] = [L0];
  log(`level 0: ${n0.join('×')} samples, h ${(h0 * 1000).toFixed(2)} mm`);

  // helpers over the built levels
  const slot = (L: LevelBuild, bi: number, bj: number, bk: number): number => {
    const x = bi - L.b0[0], y = bj - L.b0[1], z = bk - L.b0[2];
    if (x < 0 || y < 0 || z < 0 || x >= L.bn[0] || y >= L.bn[1] || z >= L.bn[2]) return -1;
    return L.idx[x + L.bn[0] * (y + L.bn[1] * z)];
  };
  /** Cell index of level-l cell (I, J, K) in `over` (−1: no such cell: no brick, or outside D). */
  const cellIndex = (L: LevelBuild, I: number, J: number, K: number): number => {
    if (I < 0 || J < 0 || K < 0 || I >= L.nc[0] || J >= L.nc[1] || K >= L.nc[2]) return -1;
    if (L.R === 1) return I + L.nc[0] * (J + L.nc[1] * K);
    const s = slot(L, I >> 3, J >> 3, K >> 3);
    return s < 0 ? -1 : s * 512 + (I & 7) + 8 * ((J & 7) + 8 * (K & 7));
  };
  /** ε per sample: safety × the largest overestimate of the cells around it (skipping cells where skip(cell)). */
  const sampleEps = (L: LevelBuild, skip: Uint8Array | null): void => {
    const visit = (I: number, J: number, K: number): number => {
      let m = 0;
      for (let dz = -1; dz <= 0; dz++) for (let dy = -1; dy <= 0; dy++) for (let dx = -1; dx <= 0; dx++) {
        const c = cellIndex(L, I + dx, J + dy, K + dz);
        if (c < 0 || (skip && skip[c])) continue;
        const v = L.over[c];
        if (v > m) m = v;
      }
      return m * safety;
    };
    if (L.R === 1) {
      for (let k = 0, s = 0; k < L.n[2]; k++) for (let j = 0; j < L.n[1]; j++) for (let i = 0; i < L.n[0]; i++, s++) L.eps[s] = visit(i, j, k);
      return;
    }
    for (let s = 0; s < L.count; s++) {
      const bi = L.coords[3 * s] * 8, bj = L.coords[3 * s + 1] * 8, bk = L.coords[3 * s + 2] * 8;
      for (let c = 0, q = s * BS3; c < 9; c++) for (let b = 0; b < 9; b++) for (let a = 0; a < 9; a++, q++) L.eps[q] = visit(bi + a, bj + b, bk + c);
    }
  };
  /** Level-m cell (I, J, K) present with every corner weight 1. */
  const subFull = (L: LevelBuild, I: number, J: number, K: number): boolean => {
    const s = slot(L, I >> 3, J >> 3, K >> 3);
    if (s < 0) return false;
    const w = L.wix[s];
    if (w < 0) return true;
    const o = w * BS3 + (I & 7) + 9 * ((J & 7) + 9 * (K & 7));
    const W = L.wt;
    return (W[o] & W[o + 1] & W[o + 9] & W[o + 10] & W[o + 81] & W[o + 82] & W[o + 90] & W[o + 91]) === 255;
  };
  /** Cell (I, J, K) of level l lies wholly where some finer level is at full weight. */
  const covered = (l: number, I: number, J: number, K: number): boolean => {
    for (let m = l + 1; m < levels.length; m++) {
      const r = levels[m].R / levels[l].R;
      let full = true;
      for (let c = 0; c < r && full; c++) for (let b = 0; b < r && full; b++) for (let a = 0; a < r && full; a++) {
        if (!subFull(levels[m], I * r + a, J * r + b, K * r + c)) full = false;
      }
      if (full) return true;
    }
    return false;
  };
  /** v1 arrays of the levels so far (finely quantised exact − ε; temporary grids for the adaptive choice). */
  const tempGrid = (n: number): GridData => {
    const arrays: GridLevelArrays[] = [];
    const specL: GridLevelSpec[] = [];
    for (let l = 0; l < n; l++) {
      const L = levels[l];
      let m = 0;
      for (let s = 0; s < L.d.length; s++) m = Math.max(m, Math.abs(L.d[s] - L.eps[s]));
      const scale = Math.max(m, 1e-6) / 32000;
      const val = new Int16Array(L.d.length);
      for (let s = 0; s < L.d.length; s++) val[s] = Math.floor((L.d[s] - L.eps[s]) / scale);
      arrays.push(l === 0 ? { val } : { val, idx: L.idx, wix: L.wix, wt: L.wt });
      specL.push(l === 0 ? { r: 1, h: L.h, scale, tol: null, eps: 0, n: L.n } : { r: L.R, h: L.h, scale, tol: null, eps: 0, b0: L.b0, bn: L.bn, count: L.count });
    }
    return decodeGrid(encodeGrid({ id: o.id, lo, hi, h0, bb, L: 1, Lin: 1, slack: 0, palette: [''], levels: specL }, arrays, 1));
  };
  sampleEps(L0, null);

  // ── 2. finer levels, coarse to fine ──
  for (let li = 0; li < specs.length; li++) {
    const S = specs[li], R = Rs[li + 1], h = h0 / R, fade = S.fade ?? 2;
    const nc: V3 = [cells0[0] * R, cells0[1] * R, cells0[2] * R];
    const nb: V3 = [Math.ceil(nc[0] / 8), Math.ceil(nc[1] / 8), Math.ceil(nc[2] / 8)];
    const thr = S.band + (fade + 2) * h;
    const screen = thr + 4 * SQ3 * h * srcL + 0.5 * SQ3 * h * srcL;
    const e = 8 * h;
    // candidates: bricks meeting the regions (scan limited to their brick ranges), then their centres
    const Rg = S.regions;
    const range = (a: number): [number, number] => {
      if (!Rg) return [0, nb[a] - 1];
      let mn = Infinity, mx = -Infinity;
      for (const r of Rg) { mn = Math.min(mn, Math.floor((r[a] - lo[a]) / e) - 1); mx = Math.max(mx, Math.ceil((r[a + 3] - lo[a]) / e) + 1); }
      return [Math.max(0, mn), Math.min(nb[a] - 1, mx)];
    };
    const [i0, i1] = range(0), [j0, j1] = range(1), [k0, k1] = range(2);
    const cand: number[] = [];
    for (let bk = k0; bk <= k1; bk++) for (let bj = j0; bj <= j1; bj++) for (let bi = i0; bi <= i1; bi++) {
      const bx0 = lo[0] + bi * e, by0 = lo[1] + bj * e, bz0 = lo[2] + bk * e;
      if (Rg && !Rg.some((r) => !(r[0] > bx0 + e || r[3] < bx0 || r[1] > by0 + e || r[4] < by0 || r[2] > bz0 + e || r[5] < bz0))) continue;
      cand.push(bi, bj, bk);
    }
    yield { kind: 'centres', level: li + 1, lo, h, bricks: brickList(cand) };
    const screened: number[] = [];
    for (let c = 0; c < cand.length; c += 3) {
      const bi = cand[c], bj = cand[c + 1], bk = cand[c + 2];
      if (Math.abs(src(lo[0] + bi * e + 4 * h, lo[1] + bj * e + 4 * h, lo[2] + bk * e + 4 * h)) <= screen) screened.push(bi, bj, bk);
    }
    yield { kind: 'lattice', level: li + 1, lo, h, bricks: brickList(screened) };
    let kept: number[] = [];
    let keptVals: Float64Array[] = [];
    for (let c = 0; c < screened.length; c += 3) {
      const bi = screened[c], bj = screened[c + 1], bk = screened[c + 2];
      const v = new Float64Array(BS3);
      let mn = Infinity;
      for (let cz = 0, s = 0; cz < 9; cz++) for (let b = 0; b < 9; b++) for (let a = 0; a < 9; a++, s++) {
        v[s] = src(lo[0] + (bi * 8 + a) * h, lo[1] + (bj * 8 + b) * h, lo[2] + (bk * 8 + cz) * h);
        mn = Math.min(mn, Math.abs(v[s]));
      }
      if (mn - 0.5 * SQ3 * h * srcL > thr) continue;
      kept.push(bi, bj, bk);
      keptVals.push(v);
    }
    if (!kept.length) throw new Error(`bakeGrid: level ${li + 1} has no bricks (band / regions)`);
    const candidates = kept.length / 3;
    let tolBricks = candidates;
    if (ad) {
      // where the coarser levels miss: those places at full weight (bricks within `fade` cells of their cells)
      const temp = tempGrid(levels.length);
      const near = ad.near ?? 0.001, inner = ad.inner ?? 0, innerTol = ad.innerTolerance ?? Infinity;
      const margin = ad.margin ?? 0.8, dmax = (ad.fadeLip ?? 0.35) * fade * h / SQ3;
      // the final coarser samples may lie up to their quanta below the temporary ones: the quanta of the
      // levels that reach the field at a point (down to the first one at full weight)
      const qcAt = (x: number, y: number, z: number): number => {
        let qc = 0;
        for (let m = levels.length - 1; m >= 1; m--) {
          const L = levels[m], u = (x - lo[0]) / L.h, v = (y - lo[1]) / L.h, w = (z - lo[2]) / L.h;
          const I = Math.floor(u), J = Math.floor(v), K = Math.floor(w);
          if (slot(L, I >> 3, J >> 3, K >> 3) < 0) continue;
          qc = Math.max(qc, L.q);
          if (subFull(L, I, J, K)) return qc;
        }
        return Math.max(qc, levels[0].q);
      };
      const keptSet = new Set<number>();
      for (let c = 0; c < kept.length; c += 3) keptSet.add(bkey(kept[c], kept[c + 1], kept[c + 2]));
      const need = new Set<number>(), needTol = new Set<number>();
      const mark = (I: number, J: number, K: number, tolToo: boolean): void => {
        // corners of the cells around (I, J, K) span [I − 1, I + 1]; a brick within `fade` cells of them must exist
        const r0 = (x: number) => Math.floor((x - 1 - fade) / 8), r1 = (x: number) => Math.floor((x + 1 + fade - 1e-9) / 8);
        for (let bk = r0(K); bk <= r1(K); bk++) for (let bj = r0(J); bj <= r1(J); bj++) for (let bi = r0(I); bi <= r1(I); bi++) {
          const k = bkey(bi, bj, bk);
          if (keptSet.has(k)) { need.add(k); if (tolToo) needTol.add(k); }
        }
      };
      for (let c = 0, s = 0; c < kept.length; c += 3, s++) {
        const bi = kept[c], bj = kept[c + 1], bk = kept[c + 2], v = keptVals[s];
        for (let cz = 0, q = 0; cz < 9; cz++) for (let b = 0; b < 9; b++) for (let a = 0; a < 9; a++, q++) {
          const I = bi * 8 + a, J = bj * 8 + b, K = bk * 8 + cz;
          if (I > nc[0] || J > nc[1] || K > nc[2]) continue;
          const x = lo[0] + I * h, y = lo[1] + J * h, z = lo[2] + K * h;
          const d = v[q], F = gridValueLocal(temp, x, y, z), qc = qcAt(x, y, z), err = Math.abs(d - F) + qc;
          const T = margin * ad.tolerance(x, y, z);
          let bad = false;
          if (d >= -near && d <= near) bad = err > T;
          else if (d < -near && d >= -inner) bad = err > margin * innerTol;
          if (!bad && d > T && F - qc <= 0) bad = true;
          if (bad || err > dmax) mark(I, J, K, bad);
        }
      }
      const k2: number[] = [], v2: Float64Array[] = [];
      for (let c = 0, s = 0; c < kept.length; c += 3, s++) {
        if (!need.has(bkey(kept[c], kept[c + 1], kept[c + 2]))) continue;
        k2.push(kept[c], kept[c + 1], kept[c + 2]);
        v2.push(keptVals[s]);
      }
      kept = k2;
      keptVals = v2;
      tolBricks = needTol.size;
      if (!kept.length) throw new Error(`bakeGrid: level ${li + 1}: no brick is needed (adaptive)`);
    }
    // (kept is in raster order: z, y, x — the slot order of the format)
    const count = kept.length / 3;
    const coords = Int32Array.from(kept);
    const b0: V3 = [Infinity, Infinity, Infinity], b1: V3 = [-Infinity, -Infinity, -Infinity];
    for (let s = 0; s < count; s++) for (let a = 0; a < 3; a++) { b0[a] = Math.min(b0[a], coords[3 * s + a]); b1[a] = Math.max(b1[a], coords[3 * s + a]); }
    const bn: V3 = [b1[0] - b0[0] + 1, b1[1] - b0[1] + 1, b1[2] - b0[2] + 1];
    const idx = new Int32Array(bn[0] * bn[1] * bn[2]).fill(-1);
    for (let s = 0; s < count; s++) idx[coords[3 * s] - b0[0] + bn[0] * (coords[3 * s + 1] - b0[1] + bn[1] * (coords[3 * s + 2] - b0[2]))] = s;
    const { wix, wt } = brickWeights(coords, null, b0, bn, idx, nc, fade);
    const d = new Float64Array(count * BS3);
    keptVals.forEach((v, s) => d.set(v, s * BS3));
    let lab: Uint8Array | null = null;
    if (labelAt) {
      lab = new Uint8Array(count * BS3);
      for (let s = 0; s < count; s++) {
        const bi = coords[3 * s], bj = coords[3 * s + 1], bk = coords[3 * s + 2];
        for (let c = 0, q = 0; c < 9; c++) for (let b = 0; b < 9; b++) for (let a = 0; a < 9; a++, q++) {
          lab[s * BS3 + q] = labelAt(lo[0] + (bi * 8 + a) * h, lo[1] + (bj * 8 + b) * h, lo[2] + (bk * 8 + c) * h);
        }
      }
    }
    const L: LevelBuild = {
      R, h, fade, q: S.quantum ?? h / 1024, nc, n: [0, 0, 0], count, coords, b0, bn, idx, wix, wt, candidates, tolBricks,
      d, eps: new Float64Array(count * BS3), lab, over: new Float32Array(count * 512).fill(NaN),
      val: new Int16Array(count * BS3), scale: 1, epsMax: 0,
    };
    // ε: the overestimate of every cell (inside D)
    yield { kind: 'sub', level: li + 1, lo, h, bricks: coords };
    for (let s = 0; s < count; s++) {
      const bi = coords[3 * s], bj = coords[3 * s + 1], bk = coords[3 * s + 2];
      for (let c = 0; c < 8; c++) for (let b = 0; b < 8; b++) for (let a = 0; a < 8; a++) {
        const I = bi * 8 + a, J = bj * 8 + b, K = bk * 8 + c;
        if (I >= nc[0] || J >= nc[1] || K >= nc[2]) continue;
        const q = s * BS3 + a + 9 * (b + 9 * c);
        for (let n = 0; n < 8; n++) corner[n] = d[q + COFF[n]];
        L.over[s * 512 + a + 8 * (b + 8 * c)] = overOf(lo[0] + I * h, lo[1] + J * h, lo[2] + K * h, h);
      }
    }
    sampleEps(L, null);
    levels.push(L);
    log(`level ${li + 1}: h ${(h * 1000).toFixed(3)} mm, ${cand.length / 3} candidates, ${screened.length / 3} screened, ${candidates} in the band, ` +
      `${count} kept${ad ? ` (${tolBricks} for the tolerances alone)` : ''} (${wt.length / BS3} weight blocks)`);
  }

  // ── 3. final ε (covered cells skipped) and don't-care samples ──
  const cov: Uint8Array[] = levels.map((L, l) => {
    const c = new Uint8Array(L.over.length);
    if (l === levels.length - 1) return c;
    if (L.R === 1) {
      for (let k = 0, i = 0; k < cells0[2]; k++) for (let j = 0; j < cells0[1]; j++) for (let x = 0; x < cells0[0]; x++, i++) c[i] = covered(0, x, j, k) ? 1 : 0;
    } else {
      for (let s = 0; s < L.count; s++) {
        const bi = L.coords[3 * s] * 8, bj = L.coords[3 * s + 1] * 8, bk = L.coords[3 * s + 2] * 8;
        for (let z = 0, i = s * 512; z < 8; z++) for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++, i++) c[i] = covered(l, bi + x, bj + y, bk + z) ? 1 : 0;
      }
    }
    return c;
  });
  const dcOf = (L: LevelBuild, l: number): Uint8Array => {
    const dc = new Uint8Array(L.d.length);
    const isDc = (I: number, J: number, K: number): number => {
      for (let dz = -1; dz <= 0; dz++) for (let dy = -1; dy <= 0; dy++) for (let dx = -1; dx <= 0; dx++) {
        const c = cellIndex(L, I + dx, J + dy, K + dz);
        if (c >= 0 && !cov[l][c]) return 0;
      }
      return 1;
    };
    if (L.R === 1) {
      for (let k = 0, s = 0; k < L.n[2]; k++) for (let j = 0; j < L.n[1]; j++) for (let i = 0; i < L.n[0]; i++, s++) dc[s] = isDc(i, j, k);
    } else {
      for (let s = 0; s < L.count; s++) {
        const bi = L.coords[3 * s] * 8, bj = L.coords[3 * s + 1] * 8, bk = L.coords[3 * s + 2] * 8;
        for (let c = 0, q = s * BS3; c < 9; c++) for (let b = 0; b < 9; b++) for (let a = 0; a < 9; a++, q++) dc[q] = isDc(bi + a, bj + b, bk + c);
      }
    }
    return dc;
  };

  // ── 4. samples (deadzone choice in coding order) ──
  const coded = levels.map((L, l) => {
    sampleEps(L, cov[l]);
    const dc = dcOf(L, l);
    let m = 0, em = 0;
    for (let s = 0; s < L.d.length; s++) {
      if (!dc[s]) m = Math.max(m, Math.abs(L.d[s] - L.eps[s]));
      em = Math.max(em, L.eps[s]);
    }
    const q = Math.max(L.q, m / 32000, 1e-9);
    L.scale = q;
    L.epsMax = em;
    let points = 0, dcN = 0, zero = 0;
    const choose = (i: number, pred: number): number => {
      points++;
      if (dc[i]) { dcN++; zero++; return pred; }
      const t = (L.d[i] - L.eps[i]) / q;
      if (pred <= t && pred >= t - 1) { zero++; return pred; }
      let v = Math.floor(t);
      if (v * q > L.d[i] - L.eps[i]) v--;
      if (v < -32768) throw new Error(`bakeGrid: level ${l}: sample below the int16 range`);
      return Math.min(v, 32767);
    };
    if (L.R === 1) codeDense(L.n, L.val, choose);
    else codeBricks(L.coords, L.b0, L.bn, L.idx, L.val, choose);
    return { points, dc: dcN, zero };
  });

  // label blocks (bricks: a constant where uniform)
  const lix: (Int32Array | null)[] = levels.map(() => null), labOut: (Uint8Array | null)[] = levels.map(() => null);
  if (labelAt) {
    labOut[0] = L0.lab;
    for (let l = 1; l < levels.length; l++) {
      const L = levels[l], ix = new Int32Array(L.count), blocks: Uint8Array[] = [];
      for (let s = 0; s < L.count; s++) {
        const blk = L.lab!.subarray(s * BS3, (s + 1) * BS3);
        if (blk.every((v) => v === blk[0])) ix[s] = -(blk[0] + 1);
        else { ix[s] = blocks.length; blocks.push(blk); }
      }
      const out = new Uint8Array(blocks.length * BS3);
      blocks.forEach((b, i) => out.set(b, i * BS3));
      lix[l] = ix;
      labOut[l] = out;
    }
  }

  const arrays: GridLevelArrays[] = levels.map((L, l) => l === 0
    ? { val: L.val, ...(labOut[0] ? { lab: labOut[0] } : {}) }
    : {
      val: L.val, idx: L.idx, wix: L.wix, wt: L.wt,
      ...(lix[l] ? { lix: lix[l]!, lab: labOut[l]! } : {}),
    });
  const levelSpec = (L: LevelBuild, l: number, tol: number | null): GridLevelSpec => l === 0
    ? { r: 1, h: L.h, scale: L.scale, tol, eps: L.epsMax, n: L.n }
    : { r: L.R, h: L.h, scale: L.scale, tol, eps: L.epsMax, b0: L.b0, bn: L.bn, count: L.count, fade: L.fade };
  const spec = (L: number, Lin: number, slack: number, tols: (number | null)[]): GridHeaderSpec => ({
    id: o.id, lo, hi, h0, bb, L, Lin, slack, palette, levels: levels.map((lv, l) => levelSpec(lv, l, tols[l])),
    info: { ...(o.info ?? {}), baker: 'tools/grid/bake.ts', sub, safety, ...(ad ? { adaptive: { near: ad.near ?? 0.001, inner: ad.inner ?? 0, fadeLip: ad.fadeLip ?? 0.35, margin: ad.margin ?? 0.8 } } : {}) },
  });
  // a first encoding to evaluate the stored field (the header numbers below do not change the data)
  const g = decodeGrid(encodeGrid(spec(1, 1, 0, levels.map(() => null)), arrays, version));

  // ── 5. Lipschitz certificate (on the decoded samples and weights: what the evaluator reads) ──
  // |∇| of a trilinear cell is largest at a corner (|∇|² is convex along each axis: the gradient
  // components are affine along the other axes), where it is the hypot of the 3 incident edges
  const cb: Float64Array[] = levels.map((L, l) => new Float64Array(l === 0 ? NC0 : L.count * 512));
  const lipLevel = levels.map(() => 0);
  const lipAt: { bound: number; fade: boolean; p: V3 }[][] = levels.map(() => []);
  const noteLip = (l: number, bound: number, fade: boolean, p: V3): void => {
    const a = lipAt[l];
    if (a.length >= 5 && bound <= a[a.length - 1].bound) return;
    a.push({ bound, fade, p });
    a.sort((x, y) => y.bound - x.bound);
    if (a.length > 5) a.pop();
  };
  let Lin = 1, Lb = 0;
  {
    const [nx, ny, nz] = n0, G0 = g.levels[0], sc = G0.scale / h0, V = G0.val;
    const at = (i: number, j: number, k: number) => V[i + nx * (j + ny * k)];
    for (let k = 0, ci = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++, ci++) {
      for (let c = 0; c < 8; c++) corner[c] = at(i + CORNERS[c][0], j + CORNERS[c][1], k + CORNERS[c][2]);
      const bnd = cornerGrad(corner) * sc;
      cb[0][ci] = bnd;
      if (cov[0][ci]) continue;
      if (bnd > lipLevel[0]) lipLevel[0] = bnd;
      noteLip(0, bnd, false, [lo[0] + i * h0, lo[1] + j * h0, lo[2] + k * h0]);
      // on ∂D: the tangential bound of each face the cell lies on (a bilinear face: its corners)
      if (i === 0) Lb = Math.max(Lb, faceGrad(at(0, j, k), at(0, j + 1, k), at(0, j, k + 1), at(0, j + 1, k + 1)) * sc);
      if (i === nx - 2) Lb = Math.max(Lb, faceGrad(at(nx - 1, j, k), at(nx - 1, j + 1, k), at(nx - 1, j, k + 1), at(nx - 1, j + 1, k + 1)) * sc);
      if (j === 0) Lb = Math.max(Lb, faceGrad(at(i, 0, k), at(i + 1, 0, k), at(i, 0, k + 1), at(i + 1, 0, k + 1)) * sc);
      if (j === ny - 2) Lb = Math.max(Lb, faceGrad(at(i, ny - 1, k), at(i + 1, ny - 1, k), at(i, ny - 1, k + 1), at(i + 1, ny - 1, k + 1)) * sc);
      if (k === 0) Lb = Math.max(Lb, faceGrad(at(i, j, 0), at(i + 1, j, 0), at(i, j + 1, 0), at(i + 1, j + 1, 0)) * sc);
      if (k === nz - 2) Lb = Math.max(Lb, faceGrad(at(i, j, nz - 1), at(i + 1, j, nz - 1), at(i, j + 1, nz - 1), at(i + 1, j + 1, nz - 1)) * sc);
    }
  }
  /**
   * The composite of the levels below l on the level-l cell (I, J, K): its certified gradient bound,
   * and whether it is one trilinear function there (a coarser level at full weight over its whole
   * cell, or level 0), so that |f_l − G_{l−1}| is largest at the cell's corners.
   */
  let parentP = 0, parentSingle = true;
  const parentOf = (l: number, I: number, J: number, K: number): void => {
    for (let m = l - 1; m >= 1; m--) {
      const L = levels[m], r = levels[l].R / L.R;
      const a = Math.floor(I / r), b = Math.floor(J / r), c = Math.floor(K / r);
      const s = slot(L, a >> 3, b >> 3, c >> 3);
      if (s < 0) continue;
      parentP = cb[m][s * 512 + (a & 7) + 8 * ((b & 7) + 8 * (c & 7))];
      parentSingle = subFull(L, a, b, c);
      return;
    }
    const r = levels[l].R;
    const i = Math.min(Math.floor(I / r), n0[0] - 2), j = Math.min(Math.floor(J / r), n0[1] - 2), k = Math.min(Math.floor(K / r), n0[2] - 2);
    parentP = cb[0][i + (n0[0] - 1) * (j + (n0[1] - 1) * k)];
    parentSingle = true;
  };
  const wv = new Float64Array(8);
  const DS = 4;
  for (let l = 1; l < levels.length; l++) {
    const L = levels[l], G = g.levels[l], h = L.h, sc = G.scale / h, below = g.withLevels(l);
    /** f_l − G_{l−1} at a point (local; inside D). */
    const diff = (x: number, y: number, z: number, fl: number): number => Math.abs(fl - gridComposite(below, x, y, z));
    for (let s = 0; s < L.count; s++) {
      const bi = L.coords[3 * s], bj = L.coords[3 * s + 1], bk = L.coords[3 * s + 2];
      const w = G.wix[s];
      for (let c = 0; c < 8; c++) for (let b = 0; b < 8; b++) for (let a = 0; a < 8; a++) {
        const I = bi * 8 + a, J = bj * 8 + b, K = bk * 8 + c;
        // (cells beyond D: never evaluated, points are clamped to D)
        if (I >= L.nc[0] || J >= L.nc[1] || K >= L.nc[2]) continue;
        const ci = s * 512 + a + 8 * (b + 8 * c);
        const q = s * BS3 + a + 9 * (b + 9 * c);
        for (let n = 0; n < 8; n++) corner[n] = G.val[q + COFF[n]];
        const bf = cornerGrad(corner) * sc;
        let bound = bf, isFade = false;
        if (w >= 0) {
          const qw = w * BS3 + a + 9 * (b + 9 * c);
          let all = 255, any = 0;
          for (let n = 0; n < 8; n++) {
            wv[n] = G.wt[qw + COFF[n]];
            all &= wv[n]; any |= wv[n];
          }
          if (all !== 255) {
            isFade = true;
            parentOf(l, I, J, K);
            const P = parentP;
            if (any === 0) bound = P;
            else {
              // ∇G = (1 − w)∇G_{l−1} + w∇f_l + (f_l − G_{l−1})∇w
              const bw = cornerGrad(wv) / (255 * h);
              const x0 = lo[0] + I * h, y0 = lo[1] + J * h, z0 = lo[2] + K * h;
              let dmax = 0;
              if (parentSingle) {
                // f_l − G_{l−1} is trilinear on the cell: largest at a corner
                for (let n = 0; n < 8; n++) {
                  dmax = Math.max(dmax, diff(x0 + CORNERS[n][0] * h, y0 + CORNERS[n][1] * h, z0 + CORNERS[n][2] * h, corner[n] * G.scale));
                }
              } else {
                // samples every h/DS, plus the Lipschitz slack of the difference between them
                for (let kz = 0; kz <= DS; kz++) for (let ky = 0; ky <= DS; ky++) for (let kx = 0; kx <= DS; kx++) {
                  const fx = kx / DS, fy = ky / DS, fz = kz / DS;
                  dmax = Math.max(dmax, diff(x0 + fx * h, y0 + fy * h, z0 + fz * h, tri(corner, fx, fy, fz) * G.scale));
                }
                dmax += (bf + P) * 0.5 * SQ3 * (h / DS);
              }
              bound = Math.max(P, bf) + bw * dmax;
            }
          }
        }
        cb[l][ci] = bound;
        if (cov[l][ci]) continue;
        if (bound > lipLevel[l]) lipLevel[l] = bound;
        noteLip(l, bound, isFade, [lo[0] + I * h, lo[1] + J * h, lo[2] + K * h]);
        // a finer level's cell on ∂D: its whole bound for the far field
        if (I === 0 || J === 0 || K === 0 || I + 1 === L.nc[0] || J + 1 === L.nc[1] || K + 1 === L.nc[2]) Lb = Math.max(Lb, bound);
      }
    }
  }
  for (const v of lipLevel) Lin = Math.max(Lin, v);
  const L = Math.max(Lin, Math.sqrt(Lb * Lb + 1)) * (1 + 1e-9) + 1e-12;

  // ── 6. validation: slack and zero-set tolerances ──
  const r = rng(0x5eed);
  const checks = o.checks ?? 4000;
  let overMax = -Infinity;
  const tolMax: number[] = levels.map(() => -1);
  /** The finest level present at full weight at a local point (−1: none). */
  const finestFull = (x: number, y: number, z: number): number => {
    const pr = gridProbe(g, x, y, z);
    for (let l = pr.length - 1; l >= 1; l--) if (pr[l].present && pr[l].w >= 1) return l;
    for (let l = pr.length - 1; l >= 1; l--) if (pr[l].present && pr[l].w > 0) return -1;
    return 0;
  };
  const check = (x: number, y: number, z: number): void => {
    const f = gridValueLocal(g, x, y, z), d = src(x, y, z);
    if (f - d > overMax) overMax = f - d;
    const inside = x >= g.lox && x <= g.hix && y >= g.loy && y <= g.hiy && z >= g.loz && z <= g.hiz;
    if (!inside) return;
    const l = finestFull(x, y, z);
    if (l >= 0 && Math.abs(d) <= (o.tolBand ?? 2 * levels[l].h)) tolMax[l] = Math.max(tolMax[l], Math.abs(f - d));
  };
  // points in each level's coverage (bricks), and in the whole domain and beyond (far field)
  for (let l = 0; l < levels.length; l++) {
    const Lv = levels[l];
    for (let t = 0; t < checks; t++) {
      let x: number, y: number, z: number;
      if (l === 0) {
        x = lo[0] + (r() * 1.2 - 0.1) * (hi[0] - lo[0]); y = lo[1] + (r() * 1.2 - 0.1) * (hi[1] - lo[1]); z = lo[2] + (r() * 1.2 - 0.1) * (hi[2] - lo[2]);
      } else {
        const s = Math.floor(r() * Lv.count);
        x = lo[0] + (Lv.coords[3 * s] + r()) * 8 * Lv.h; y = lo[1] + (Lv.coords[3 * s + 1] + r()) * 8 * Lv.h; z = lo[2] + (Lv.coords[3 * s + 2] + r()) * 8 * Lv.h;
      }
      check(x, y, z);
    }
  }
  // points near the surface: random points pulled onto the zero set by a few Newton steps of the field
  for (let t = 0; t < checks; t++) {
    let x = B[0] + r() * (B[3] - B[0]), y = B[1] + r() * (B[4] - B[1]), z = B[2] + r() * (B[5] - B[2]);
    for (let it = 0; it < 6; it++) {
      const d = src(x, y, z), e = 1e-5;
      const gx = src(x + e, y, z) - src(x - e, y, z), gy = src(x, y + e, z) - src(x, y - e, z), gz = src(x, y, z + e) - src(x, y, z - e);
      const gl = Math.hypot(gx, gy, gz) / (2 * e);
      if (!(gl > 1e-9)) break;
      const st = d / gl / gl / (2 * e);
      x -= gx * st; y -= gy * st; z -= gz * st;
    }
    check(x + (r() - 0.5) * hFine, y + (r() - 0.5) * hFine, z + (r() - 0.5) * hFine);
  }
  const slack = Math.max(o.slack ?? 1e-6, overMax * 1.5);
  const tols = tolMax.map((v, l) => (v < 0 ? null : v * 1.5 + levels[l].scale));

  const bytes = encodeGrid(spec(L, Lin, slack, tols), arrays, version);
  const grid = decodeGrid(bytes);
  const stats: BakeStats = {
    levels: levels.map((Lv, l) => ({
      h: Lv.h, q: Lv.scale, bricks: Lv.count, candidates: l ? Lv.candidates : 0, tolBricks: l ? Lv.tolBricks : 0, weightBlocks: Lv.wt.length / BS3,
      labelBlocks: l > 0 && labOut[l] ? labOut[l]!.length / BS3 : 0,
      samples: Lv.val.length, points: coded[l].points, dontCare: coded[l].dc, zero: coded[l].zero,
      eps: Lv.epsMax, tol: tols[l], lip: lipLevel[l], lipAt: lipAt[l],
    })),
    L, Lin, Lb, slack, overMax, bytes: bytes.length, evals, ms: performance.now() - t0,
  };
  log(`L ${L.toFixed(4)} (inside ${Lin.toFixed(4)}, boundary ${Lb.toFixed(4)}; per level ${lipLevel.map((v) => v.toFixed(3)).join(' / ')}), slack ${(slack * 1e6).toFixed(2)} µm, ` +
    `tol ${tols.map((t) => (t === null ? '-' : (t * 1e3).toFixed(4))).join(' / ')} mm, ${(bytes.length / 1e6).toFixed(2)} MB, ` +
    `${evals} evaluations, ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  return { bytes, grid, stats };
}
