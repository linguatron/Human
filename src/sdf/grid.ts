/**
 * Sparse multi-level SDF grid primitive: leaves { k: 'grid', id } (build.ts S.grid) whose field is a
 * baked signed distance (a scanned body hull, or any SDF tree baked by tools/grid/bake.ts).
 *
 * Trees only reference a grid by id. The data lives in the per-thread grid store (registerGrid; the
 * loaders: src/sdf/gridLoad.ts in the browser, tools/grid/node.ts under Node) and reaches every worker
 * ONCE at init as raw ArrayBuffers (gridBuffers() → the init message → registerGridBuffers()), never
 * as part of a tree. A compiled leaf resolves its id lazily and caches the data as a non-enumerable
 * property (CGridExtra.gd), so structured clones of trees never carry it.
 *
 * ── Field ──
 * In local coordinates u = m·(p − at) (the leaf's isometry):
 *
 *     F(u) = max( sbox(u, bb),  G(c) − |u − c| ),   c = clamp(u, D)
 *
 *  - D = [lo, hi]: the lattice domain of level 0 (the surface box padded by a few cells);
 *  - G: the composite of the levels. Level 0 is dense (spacing h0); every finer level l (spacing
 *    h0 / r_l, r_l an integer multiple of the previous level's: the lattices are nested and share the
 *    origin lo) is a set of 8³-cell bricks (9³ samples each: the samples of a shared face are stored
 *    in both bricks, so a lookup never leaves its brick) found through a dense brick index. Each level
 *    has a trilinear value f_l and a trilinear fade weight w_l (a uint8 per sample: 0 on the boundary
 *    of the level's coverage, 1 two or more cells inside — or all 1 for a brick without a weight
 *    block). Folded from coarse to fine where the level's bricks are present:
 *        G_0 = f_0,   G_l = w_l ≥ 1 ? f_l : G_{l−1} + w_l·(f_l − G_{l−1})
 *    so no step appears where a finer level ends (it fades out over ≥ 2 of its cells). Evaluated from
 *    the finest level down to the first one at full weight;
 *  - sbox: the signed distance to the surface box bb (which contains the solid): a lower bound of
 *    the true distance everywhere, so F ≥ dist(p, bb) outside bb (sdf/bounds.ts: slope 1, exact
 *    culling) and the far field is max(box distance, G(clamp) − |u − clamp|), continuous at ∂D.
 *
 * Samples store "exact distance − ε", rounded DOWN to the int16 step: ε ≥ the trilinear overestimate
 * of the cells around the sample (measured at bake time), so F is a LOWER bound of the baked distance
 * — up to header.slack, the declared (measured) residual — and sphere tracing never steps through the
 * surface. header.levels[l].tol: the zero-set error (|F − distance| near the surface) where level l is
 * the finest at full weight.
 *
 * Lipschitz: header.L, certified at bake time from the stored samples (per-cell gradient bounds of the
 * trilinear pieces, the fade terms |∇w|·|f_l − G_{l−1}|, the far field √(Lb² + 1) with Lb the
 * tangential bound on ∂D, and 1 for sbox). It may exceed 1 (≤ √3 at kinks of the distance function);
 * prune.ts, tools/lib/prune.ts and meshing/cull.ts use the leaf's bound over their query box (gridLeafLip:
 * the per-cell map of gridLip.ts, at most L) and the mesher's emptiness test widens with it
 * (treeGridLipschitzIn).
 *
 * Labels: a per-sample uint8 palette index (nearest sample of the finest level present with labels;
 * level 0 per sample, finer levels per brick: one constant or a 9³ block); palette[i] = registry
 * label key, index 0 = none (the leaf's own label). evalInfo returns them as point-dependent label
 * ids (the tissue is the leaf's, constant).
 *
 * ── Asset format (versions 1 and 2, little endian) ──
 * The whole file may be gzipped (loaders detect the 1f 8b magic: GitHub Pages does not
 * Content-Encode .bin files, so assets are self-gzipped and inflated by the loader).
 *
 *   offset 0   u32  magic 0x47464453 ('SDFG')
 *          4   u32  version (1 or 2; writers default to 2)
 *          8   u32  J = byte length of the JSON header
 *         12   u32  0 (reserved)
 *         16   J bytes UTF-8 JSON (GridHeader), then zero padding to a multiple of 8
 *          S   data block: the sections, each starting at a multiple of 8 bytes from S
 *
 * GridHeader: { id, lo, hi, h0, bb, L, Lin, slack, palette, hash, levels[], info? }
 *   lo, hi: domain D (local coordinates, metres; hi = lo + cells·h0); bb: surface box (contains the
 *   solid); L: certified Lipschitz bound (whole space), Lin: inside D; slack: declared max
 *   overestimate of the baked distance; palette: label keys ('' at index 0); hash: FNV-1a (32-bit) of
 *   the data block; info: free-form provenance.
 * Level: { r, h, scale, tol, eps, n? (dense: samples per axis), b0?, bn? (brick index box: first
 *   brick, bricks per axis), count? (bricks), and sections [byte offset from S, element count]:
 *     val  int16  samples × scale = metres (dense: x fastest, then y, z; bricks: 729 per brick,
 *                 x fastest within a brick, in brick slot order)
 *     idx  int32  brick slot per index-box cell (x fastest), −1 = no brick
 *     wix  int32  per brick: weight block (≥ 0) or −1 (every weight 1)
 *     wt   uint8  weight blocks, 729 each (weight × 255)
 *     lix  int32  per brick: label block (≥ 0) or −(palette index + 1) for a constant label
 *     lab  uint8  label blocks, 729 each (dense level 0: one palette index per sample)
 *   }
 *
 * Version 2 (compact: the same decoded arrays, built by decodeGrid) changes the level sections:
 *   - no val / idx / wix / wt; brick levels carry `fade` (cells) in their header and:
 *     occ  uint8  occupancy bitmap of the index box (bit i of byte i>>3 for index-box cell i, x fastest);
 *                 slots are the occupied cells in that order (idx rebuilt from it);
 *     res  uint8  the int16 samples as residuals of a hierarchical prediction (zigzag varints), each
 *                 lattice point once (a sample shared by several bricks belongs to the lowest slot):
 *                 passes of stride 8, 4, 2, 1 (level 0: over its dense lattice; brick levels: over the
 *                 bricks in slot order, within each 9³ brick); a point of stride s whose coordinates are
 *                 not all multiples of 2s is predicted by floor(mean) of its 2, 4 or 8 parents at ±s along
 *                 those axes (those inside the lattice), a stride-8 point by the previous stride-8 value
 *                 (0 first). Baking chooses the samples so that most residuals are 0 (tools/grid/bake.ts);
 *   - fade weights are derived from the brick set (brickWeights: min(1, dm / fade), dm the distance in
 *     cells to absent neighbour bricks and to the outside of D) — the same function the baker uses;
 *   - lix / lab (labels) and level 0's lab as in version 1.
 * Writers: tools/grid/bake.ts (from SDF trees or functions, via encodeGrid), tools/grid/bakeScan.ts
 * (a triangle mesh with ray-parity sign).
 */
import type { Box, CNode, CPrim, GridPrim, M3, V3 } from './types';
import { isCPrim } from './types';
import { GridLipMap, computeGridLip } from './gridLip';

export const GRID_MAGIC = 0x47464453;
/** The version encodeGrid writes by default (decodeGrid reads 1 and 2). */
export const GRID_VERSION = 2;
/** Cells per brick edge. */
export const BRICK = 8;
/** Samples per brick edge and per brick. */
export const BS = 9;
export const BS3 = 729;
/** Most levels a grid may have. */
export const MAX_LEVELS = 8;

export type Section = [offset: number, count: number];

export interface GridLevelHeader {
  /** Ratio h0 / h (an integer; 1 for level 0; each level's a multiple of the previous one's). */
  r: number;
  /** Sample spacing (m). */
  h: number;
  /** Metres per stored int16 unit. */
  scale: number;
  /** Declared zero-set tolerance (m) where this level is the finest at full weight (null: not measured). */
  tol: number | null;
  /** Largest ε subtracted from the level's samples (m; information). */
  eps: number;
  /** Level 0: samples per axis. */
  n?: V3;
  /** Brick levels: first brick of the index box, bricks per axis, allocated bricks. */
  b0?: V3;
  bn?: V3;
  count?: number;
  /** Brick levels, version 2: cross-fade width in cells (the weights are derived from the brick set). */
  fade?: number;
  /** Version 1 sections. */
  val?: Section;
  idx?: Section;
  wix?: Section;
  wt?: Section;
  /** Version 2 sections (occ: brick levels). */
  occ?: Section;
  res?: Section;
  lix?: Section;
  lab?: Section;
}

export interface GridHeader {
  id: string;
  lo: V3;
  hi: V3;
  h0: number;
  bb: Box;
  L: number;
  Lin: number;
  slack: number;
  palette: string[];
  hash: number;
  levels: GridLevelHeader[];
  info?: Record<string, unknown>;
}

/** The arrays of one level (encodeGrid input / decodeGrid output). */
export interface GridLevelArrays {
  val: Int16Array;
  idx?: Int32Array;
  wix?: Int32Array;
  wt?: Uint8Array;
  lix?: Int32Array;
  lab?: Uint8Array;
}

/** Level description for encodeGrid (sections are filled in). */
export type GridLevelSpec = Omit<GridLevelHeader, 'val' | 'idx' | 'wix' | 'wt' | 'occ' | 'res' | 'lix' | 'lab'>;
export type GridHeaderSpec = Omit<GridHeader, 'hash' | 'levels'> & { levels: GridLevelSpec[] };

const NO_I32 = new Int32Array(0);
const NO_U8 = new Uint8Array(0);

/** One level at runtime (one object shape for dense and brick levels). */
export class GridLevel {
  readonly ih: number;
  constructor(
    readonly h: number,
    readonly scale: number,
    readonly dense: boolean,
    readonly val: Int16Array,
    /** Dense: samples per axis. */
    readonly nx: number, readonly ny: number, readonly nz: number,
    /** Bricks: index box (first brick, bricks per axis). */
    readonly bx0: number, readonly by0: number, readonly bz0: number,
    readonly nbx: number, readonly nby: number, readonly nbz: number,
    readonly idx: Int32Array,
    readonly wix: Int32Array,
    readonly wt: Uint8Array,
    /** Labels: per brick (null: none) / dense per sample. */
    readonly lix: Int32Array | null,
    readonly lab: Uint8Array | null,
  ) {
    this.ih = 1 / h;
  }

  /** Brick slot of brick (bi, bj, bk) (absolute brick coordinates), −1 if none. */
  brick(bi: number, bj: number, bk: number): number {
    const x = bi - this.bx0, y = bj - this.by0, z = bk - this.bz0;
    if (x < 0 || y < 0 || z < 0 || x >= this.nbx || y >= this.nby || z >= this.nbz) return -1;
    return this.idx[x + this.nbx * (y + this.nby * z)];
  }
}

/** Buffers a grid may live in (SharedArrayBuffer: shared with workers where cross-origin isolation allows). */
export type GridBuf = ArrayBuffer | SharedArrayBuffer;

/** A decoded grid (immutable once registered: compiled trees and evaluator twins cache it). */
export class GridData {
  readonly lox: number; readonly loy: number; readonly loz: number;
  readonly hix: number; readonly hiy: number; readonly hiz: number;
  readonly bb0: number; readonly bb1: number; readonly bb2: number;
  readonly bb3: number; readonly bb4: number; readonly bb5: number;
  readonly L: number;
  readonly hash: number;
  readonly palette: readonly string[];
  /** Some level has labels and the palette names something. */
  readonly labelled: boolean;
  private lipM: GridLipMap | null;
  constructor(
    readonly id: string,
    readonly header: GridHeader,
    /**
     * The bytes behind the arrays: the uncompressed asset (decodeGrid of an asset), or the decoded pack
     * (packGrid: what the store holds and workers are sent — views, no decoding on arrival).
     */
    readonly buf: GridBuf,
    readonly levels: readonly GridLevel[],
    /** buf is a pack (packGrid). */
    readonly packed = false,
    lip: GridLipMap | null = null,
  ) {
    const H = header;
    this.lox = H.lo[0]; this.loy = H.lo[1]; this.loz = H.lo[2];
    this.hix = H.hi[0]; this.hiy = H.hi[1]; this.hiz = H.hi[2];
    this.bb0 = H.bb[0]; this.bb1 = H.bb[1]; this.bb2 = H.bb[2];
    this.bb3 = H.bb[3]; this.bb4 = H.bb[4]; this.bb5 = H.bb[5];
    this.L = H.L;
    this.hash = H.hash;
    this.palette = H.palette;
    this.labelled = H.palette.length > 1 && levels.some((l) => l.lab !== null);
    this.lipM = lip;
  }

  /** The same grid with only its first n levels (bake-time certificates; not for registration). */
  withLevels(n: number): GridData {
    return new GridData(this.id, this.header, this.buf, this.levels.slice(0, n));
  }

  /** The local Lipschitz map (sdf/gridLip.ts) if this grid has one already (brought by its pack or loader, or computed). */
  get lipReady(): GridLipMap | null {
    return this.lipM;
  }

  /** The local Lipschitz map (sdf/gridLip.ts), computed now when the grid did not bring one. */
  lip(): GridLipMap {
    return (this.lipM ??= lipMapOf(this, computeGridLip(this).map));
  }

  /** Attach a local Lipschitz map computed elsewhere (computeGridLip of this grid's data: the loader's worker). */
  attachLip(map: Float32Array): void {
    const L0 = this.levels[0];
    if (map.length !== (L0.nx - 1) * (L0.ny - 1) * (L0.nz - 1)) throw new Error(`grid '${this.id}': Lipschitz map size`);
    this.lipM ??= lipMapOf(this, map);
  }
}

function lipMapOf(g: GridData, map: Float32Array): GridLipMap {
  const L0 = g.levels[0];
  return new GridLipMap(map, [L0.nx - 1, L0.ny - 1, L0.nz - 1], g.header.lo, g.header.h0);
}

// ───────────────────────── encoding ─────────────────────────

const align8 = (n: number): number => (n + 7) & ~7;

/** FNV-1a (32-bit) of a byte range. */
export function fnv1a(b: Uint8Array): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < b.length; i++) h = Math.imul(h ^ b[i], 0x01000193);
  return h >>> 0;
}

/** Brick coordinates (absolute; 3 per slot) of an index box (first brick b0, bricks per axis bn). */
export function brickCoords(b0: V3, bn: V3, idx: Int32Array, count: number): Int32Array {
  const c = new Int32Array(3 * count);
  for (let z = 0, i = 0; z < bn[2]; z++) for (let y = 0; y < bn[1]; y++) for (let x = 0; x < bn[0]; x++, i++) {
    const s = idx[i];
    if (s >= 0) { c[3 * s] = x + b0[0]; c[3 * s + 1] = y + b0[1]; c[3 * s + 2] = z + b0[2]; }
  }
  return c;
}

/** Slots of the 27 bricks around each brick (−1: absent), (dx + 1) + 3(dy + 1) + 9(dz + 1). */
function brickNeighbours(coords: Int32Array, b0: V3, bn: V3, idx: Int32Array): Int32Array {
  const n = coords.length / 3, out = new Int32Array(27 * n);
  for (let s = 0; s < n; s++) {
    const x0 = coords[3 * s] - b0[0], y0 = coords[3 * s + 1] - b0[1], z0 = coords[3 * s + 2] - b0[2];
    for (let dz = -1, q = 27 * s; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++, q++) {
      const x = x0 + dx, y = y0 + dy, z = z0 + dz;
      out[q] = x < 0 || y < 0 || z < 0 || x >= bn[0] || y >= bn[1] || z >= bn[2] ? -1 : idx[x + bn[0] * (y + bn[1] * z)];
    }
  }
  return out;
}

/**
 * Fade weights of a brick level (uint8, 255 = 1): a sample's weight is min(1, dm / fade), dm its distance
 * in cells to the uncovered space — the absent bricks of its brick's 26-neighbourhood and the outside of D
 * (nc cells per axis). Bricks with the same neighbourhood share one block (wix: block per brick, −1 when
 * every weight is 1). The baker and the version-2 decoder both use it: the weights are part of the format.
 */
export function brickWeights(coords: Int32Array, nbr: Int32Array | null, b0: V3, bn: V3, idx: Int32Array, nc: V3, fade: number): { wix: Int32Array; wt: Uint8Array } {
  if (!(fade >= 1 && fade <= 8)) throw new Error('brickWeights: fade must be 1…8 cells');
  const count = coords.length / 3;
  const nb = nbr ?? brickNeighbours(coords, b0, bn, idx);
  const wix = new Int32Array(count).fill(-1);
  const blocks: Uint8Array[] = [];
  const byMask = new Map<number, number>();
  const open: number[] = [];
  for (let s = 0; s < count; s++) {
    const bi = coords[3 * s], bj = coords[3 * s + 1], bk = coords[3 * s + 2];
    let mask = 0;
    open.length = 0;
    for (let q = 0; q < 27; q++) {
      if (q === 13 || nb[27 * s + q] >= 0) continue;
      mask |= 1 << (q > 13 ? q - 1 : q);
      open.push(q);
    }
    const nearD = bi * 8 < fade || bj * 8 < fade || bk * 8 < fade || bi * 8 + 8 > nc[0] - fade || bj * 8 + 8 > nc[1] - fade || bk * 8 + 8 > nc[2] - fade;
    if (!mask && !nearD) continue;
    if (!nearD) {
      const b = byMask.get(mask);
      if (b !== undefined) { wix[s] = b; continue; }
    }
    const wb = new Uint8Array(BS3);
    let all = true;
    for (let c = 0, q = 0; c < 9; c++) for (let b = 0; b < 9; b++) for (let a = 0; a < 9; a++, q++) {
      let dm = Infinity;
      if (nearD) {
        const I = bi * 8 + a, J = bj * 8 + b, K = bk * 8 + c;
        dm = Math.max(0, Math.min(I, nc[0] - I, J, nc[1] - J, K, nc[2] - K));
      }
      for (const n of open) {
        const dx = (n % 3) - 1, dy = (((n / 3) | 0) % 3) - 1, dz = ((n / 9) | 0) - 1;
        const gx = Math.max(dx * 8 - a, a - dx * 8 - 8, 0);
        const gy = Math.max(dy * 8 - b, b - dy * 8 - 8, 0);
        const gz = Math.max(dz * 8 - c, c - dz * 8 - 8, 0);
        dm = Math.min(dm, Math.sqrt(gx * gx + gy * gy + gz * gz));
      }
      const w = Math.round(Math.min(1, dm / fade) * 255);
      wb[q] = w;
      if (w !== 255) all = false;
    }
    if (all) continue;
    wix[s] = blocks.length;
    if (!nearD) byMask.set(mask, blocks.length);
    blocks.push(wb);
  }
  const wt = new Uint8Array(blocks.length * BS3);
  blocks.forEach((b, i) => wt.set(b, i * BS3));
  return { wix, wt };
}

// ── version 2: hierarchical residual coding of the samples ──

/** One stride pass over a 9³ brick: points (a + 9b + 81c), their parents, their other owners. */
interface BrickPass {
  st: number;
  off: Int16Array;
  /** Parents: npar[i] entries from par[8i]. */
  npar: Uint8Array;
  par: Int16Array;
  /** Other bricks holding the point: nown[i] entries from 7i of ownN (neighbour 0…26) / ownO (offset there). */
  nown: Uint8Array;
  ownN: Uint8Array;
  ownO: Int16Array;
}

let PASSES: BrickPass[] | null = null;
function brickPasses(): BrickPass[] {
  if (PASSES) return PASSES;
  PASSES = [8, 4, 2, 1].map((st) => {
    const pts: number[][] = [];
    for (let c = 0; c <= 8; c += st) for (let b = 0; b <= 8; b += st) for (let a = 0; a <= 8; a += st) {
      if (st < 8 && a % (2 * st) === 0 && b % (2 * st) === 0 && c % (2 * st) === 0) continue;
      pts.push([a, b, c]);
    }
    const n = pts.length;
    const P: BrickPass = {
      st, off: new Int16Array(n), npar: new Uint8Array(n), par: new Int16Array(8 * n),
      nown: new Uint8Array(n), ownN: new Uint8Array(7 * n), ownO: new Int16Array(7 * n),
    };
    pts.forEach(([a, b, c], i) => {
      P.off[i] = a + 9 * b + 81 * c;
      if (st < 8) {
        const ax = a % (2 * st) ? [-st, st] : [0], ay = b % (2 * st) ? [-st, st] : [0], az = c % (2 * st) ? [-st, st] : [0];
        let k = 0;
        for (const dz of az) for (const dy of ay) for (const dx of ax) P.par[8 * i + k++] = a + dx + 9 * (b + dy) + 81 * (c + dz);
        P.npar[i] = k;
      }
      const xs = a === 0 ? [-1, 0] : a === 8 ? [0, 1] : [0];
      const ys = b === 0 ? [-1, 0] : b === 8 ? [0, 1] : [0];
      const zs = c === 0 ? [-1, 0] : c === 8 ? [0, 1] : [0];
      let k = 0;
      for (const dz of zs) for (const dy of ys) for (const dx of xs) {
        if (!dx && !dy && !dz) continue;
        P.ownN[7 * i + k] = dx + 1 + 3 * (dy + 1) + 9 * (dz + 1);
        P.ownO[7 * i + k] = a - 8 * dx + 9 * (b - 8 * dy) + 81 * (c - 8 * dz);
        k++;
      }
      P.nown[i] = k;
    });
    return P;
  });
  return PASSES;
}

/** Chooses the sample at flat index i given its prediction (encoder: the stored value; decoder: pred + residual). */
export type SampleChooser = (i: number, pred: number) => number;

/**
 * Walk the samples of a brick level in coding order (see the module doc): every lattice point once, at its
 * owner (the lowest slot holding it); the copies in other bricks are filled from the owner (`check`: throw
 * when a copy already differs — encoder input must agree on shared samples).
 */
export function codeBricks(coords: Int32Array, b0: V3, bn: V3, idx: Int32Array, val: Int16Array, choose: SampleChooser, check = false): void {
  const count = coords.length / 3;
  const nbr = brickNeighbours(coords, b0, bn, idx);
  let prev = 0;
  for (const P of brickPasses()) {
    const n = P.off.length;
    for (let s = 0; s < count; s++) {
      const base = s * BS3, nb = 27 * s;
      for (let i = 0; i < n; i++) {
        const o = P.off[i];
        let own = s, oo = o;
        for (let k = 0, m = P.nown[i]; k < m; k++) {
          const t = nbr[nb + P.ownN[7 * i + k]];
          if (t >= 0 && t < own) { own = t; oo = P.ownO[7 * i + k]; }
        }
        if (own !== s) {
          const v = val[own * BS3 + oo];
          if (check && val[base + o] !== v) throw new Error(`codeBricks: brick ${s} disagrees with brick ${own} on a shared sample`);
          val[base + o] = v;
          continue;
        }
        let pred: number;
        if (P.st === 8) pred = prev;
        else {
          let sum = 0;
          const m = P.npar[i];
          for (let k = 0; k < m; k++) sum += val[base + P.par[8 * i + k]];
          pred = Math.floor(sum / m);
        }
        const v = choose(base + o, pred);
        val[base + o] = v;
        if (P.st === 8) prev = v;
      }
    }
  }
}

/** The same for a dense level (n samples per axis, x fastest). */
export function codeDense(n: V3, val: Int16Array, choose: SampleChooser): void {
  const [nx, ny, nz] = n, sy = nx, sz = nx * ny;
  let prev = 0;
  for (const st of [8, 4, 2, 1]) {
    for (let k = 0; k < nz; k += st) for (let j = 0; j < ny; j += st) for (let i = 0; i < nx; i += st) {
      const ox = i % (2 * st) !== 0, oy = j % (2 * st) !== 0, oz = k % (2 * st) !== 0;
      if (st < 8 && !ox && !oy && !oz) continue;
      const c = i + sy * j + sz * k;
      let pred: number;
      if (st === 8) pred = prev;
      else {
        let sum = 0, m = 0;
        for (const dz of oz ? [-st, st] : [0]) {
          if (k + dz >= nz) continue;
          for (const dy of oy ? [-st, st] : [0]) {
            if (j + dy >= ny) continue;
            for (const dx of ox ? [-st, st] : [0]) {
              if (i + dx >= nx) continue;
              sum += val[c + dx + sy * dy + sz * dz];
              m++;
            }
          }
        }
        pred = Math.floor(sum / m);
      }
      const v = choose(c, pred);
      val[c] = v;
      if (st === 8) prev = v;
    }
  }
}

/** Zigzag varint byte writer. */
class ByteWriter {
  b = new Uint8Array(1 << 16);
  n = 0;
  put(r: number): void {
    let z = r >= 0 ? 2 * r : -2 * r - 1;
    if (this.n + 5 > this.b.length) { const nb = new Uint8Array(this.b.length * 2); nb.set(this.b); this.b = nb; }
    while (z >= 128) { this.b[this.n++] = (z & 127) | 128; z >>>= 7; }
    this.b[this.n++] = z;
  }
  bytes(): Uint8Array { return this.b.slice(0, this.n); }
}

/** Residual stream of a level (version 2) from its int16 samples. */
function encodeResiduals(l: GridLevelSpec, a: GridLevelArrays, level: number): { res: Uint8Array; occ?: Uint8Array } {
  const w = new ByteWriter();
  const val = a.val.slice();
  const enc: SampleChooser = (i, pred) => { const v = val[i]; w.put(v - pred); return v; };
  if (level === 0) {
    if (!l.n || a.val.length !== l.n[0] * l.n[1] * l.n[2]) throw new Error('encodeGrid: level 0 must be dense');
    codeDense(l.n, val, enc);
    return { res: w.bytes() };
  }
  const b0 = l.b0, bn = l.bn, count = l.count ?? 0, idx = a.idx;
  if (!b0 || !bn || !idx || idx.length !== bn[0] * bn[1] * bn[2] || a.val.length !== count * BS3) throw new Error(`encodeGrid: level ${level} index box / bricks`);
  if (!(l.fade !== undefined && l.fade >= 1 && l.fade <= 8)) throw new Error(`encodeGrid: version 2 brick level ${level} needs fade (1…8 cells)`);
  // slots must follow the index box order (the decoder numbers occupied cells in that order)
  const occ = new Uint8Array((idx.length + 7) >> 3);
  let next = 0;
  for (let i = 0; i < idx.length; i++) {
    if (idx[i] < 0) continue;
    if (idx[i] !== next++) throw new Error(`encodeGrid: level ${level} brick slots are not in index-box order`);
    occ[i >> 3] |= 1 << (i & 7);
  }
  if (next !== count) throw new Error(`encodeGrid: level ${level} brick count`);
  codeBricks(brickCoords(b0, bn, idx, count), b0, bn, idx, val, enc, true);
  return { res: w.bytes(), occ };
}

/** Encode a grid asset (uncompressed; gzip it for shipping), version 2 by default. */
export function encodeGrid(spec: GridHeaderSpec, arrays: readonly GridLevelArrays[], version = GRID_VERSION): Uint8Array {
  if (spec.levels.length !== arrays.length) throw new Error('encodeGrid: one array set per level');
  if (!spec.levels.length || spec.levels.length > MAX_LEVELS) throw new Error(`encodeGrid: 1…${MAX_LEVELS} levels`);
  if (version !== 1 && version !== 2) throw new Error(`encodeGrid: unknown version ${version}`);
  type Arr = Int16Array | Int32Array | Uint8Array;
  const KEYS = version === 1 ? (['val', 'idx', 'wix', 'wt', 'lix', 'lab'] as const) : (['occ', 'res', 'lix', 'lab'] as const);
  const per: Partial<Record<(typeof KEYS)[number], Arr>>[] = spec.levels.map((l, i) => {
    const a = arrays[i];
    if (version === 1) return { val: a.val, idx: a.idx, wix: a.wix, wt: a.wt, lix: a.lix, lab: a.lab };
    const { res, occ } = encodeResiduals(l, a, i);
    return { occ, res, lix: a.lix, lab: a.lab };
  });
  let size = 0;
  const levels: GridLevelHeader[] = spec.levels.map((l, i) => {
    const out: GridLevelHeader = { ...l };
    if (version === 1) delete out.fade;
    for (const k of KEYS) {
      const arr = per[i][k];
      if (!arr) continue;
      out[k] = [size, arr.length];
      size = align8(size + arr.byteLength);
    }
    return out;
  });
  const data = new Uint8Array(size);
  levels.forEach((l, i) => {
    for (const k of KEYS) {
      const arr = per[i][k], s = l[k];
      if (arr && s) data.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength), s[0]);
    }
  });
  const header: GridHeader = { ...spec, levels, hash: fnv1a(data) };
  const json = new TextEncoder().encode(JSON.stringify(header));
  const S = align8(16 + json.length);
  const out = new Uint8Array(S + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, GRID_MAGIC, true);
  dv.setUint32(4, version, true);
  dv.setUint32(8, json.length, true);
  dv.setUint32(12, 0, true);
  out.set(json, 16);
  out.set(data, S);
  return out;
}

/** True for gzip data (1f 8b). */
export function isGzip(b: Uint8Array): boolean {
  return b.length >= 2 && b[0] === 0x1f && b[1] === 0x8b;
}

const isSab = (b: unknown): b is SharedArrayBuffer => typeof SharedArrayBuffer !== 'undefined' && b instanceof SharedArrayBuffer;

/** An 8-aligned buffer holding exactly these bytes (the buffer itself when it is exactly that, else a copy). */
function ownBuffer(bytes: GridBuf | Uint8Array): GridBuf {
  if (bytes instanceof ArrayBuffer || isSab(bytes)) return bytes;
  const b = bytes.buffer;
  if (bytes.byteOffset === 0 && bytes.byteLength === b.byteLength && (b instanceof ArrayBuffer || isSab(b))) return b;
  const c = new Uint8Array(bytes.byteLength);
  c.set(bytes);
  return c.buffer;
}

/** Decoder of a residual stream (zigzag varints). */
function residualReader(b: Uint8Array, what: string): SampleChooser & { end(): void } {
  let p = 0;
  const f = ((_i: number, pred: number): number => {
    let z = 0, sh = 0, c: number;
    do {
      if (p >= b.length) throw new Error(`decodeGrid: ${what}: residual stream too short`);
      c = b[p++];
      z += (c & 127) * 2 ** sh;
      sh += 7;
    } while (c & 128);
    const v = pred + (z & 1 ? -(z + 1) / 2 : z / 2);
    if (v < -32768 || v > 32767) throw new Error(`decodeGrid: ${what}: sample out of range`);
    return v;
  }) as SampleChooser & { end(): void };
  f.end = () => { if (p !== b.length) throw new Error(`decodeGrid: ${what}: trailing residuals`); };
  return f;
}

/**
 * Decode an (uncompressed) grid asset (version 1 or 2), or a pack (packGrid: views, nothing decoded); `id`
 * overrides the header's. Not registered.
 */
export function decodeGrid(bytes: GridBuf | Uint8Array, id?: string): GridData {
  const buf = ownBuffer(bytes);
  const u8 = new Uint8Array(buf);
  if (isGzip(u8)) throw new Error('decodeGrid: gzipped data (inflate it first: the loaders do)');
  if (u8.length < 16) throw new Error('decodeGrid: too short');
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) === PACK_MAGIC) return unpackGrid(buf, id);
  if (dv.getUint32(0, true) !== GRID_MAGIC) throw new Error('decodeGrid: not an SDF grid asset (bad magic)');
  const ver = dv.getUint32(4, true);
  if (ver !== 1 && ver !== 2) throw new Error(`decodeGrid: unsupported version ${ver}`);
  const J = dv.getUint32(8, true);
  if (16 + J > u8.length) throw new Error('decodeGrid: truncated header');
  const header = JSON.parse(new TextDecoder().decode(u8.subarray(16, 16 + J))) as GridHeader;
  const S = align8(16 + J);
  const view = <T>(s: Section | undefined, C: { new(b: GridBuf, o: number, n: number): T; BYTES_PER_ELEMENT: number }): T | null => {
    if (!s) return null;
    const [off, n] = s;
    if (off % 8 !== 0 || S + off + n * C.BYTES_PER_ELEMENT > buf.byteLength) throw new Error('decodeGrid: section out of range');
    return new C(buf, S + off, n);
  };
  const cells0 = [0, 1, 2].map((a) => Math.round((header.hi[a] - header.lo[a]) / header.h0)) as V3;
  const levels = header.levels.map((l, i) => {
    if (i === 0) {
      const n = l.n;
      if (!n || n[0] < 2 || n[1] < 2 || n[2] < 2) throw new Error('decodeGrid: level 0 must be dense with ≥ 2 samples per axis');
      let val: Int16Array;
      if (ver === 1) {
        val = view(l.val, Int16Array)!;
        if (!val || val.length !== n[0] * n[1] * n[2]) throw new Error('decodeGrid: level 0 must be dense');
      } else {
        const res = view(l.res, Uint8Array);
        if (!res) throw new Error('decodeGrid: level 0 has no samples');
        val = new Int16Array(n[0] * n[1] * n[2]);
        const rd = residualReader(res, 'level 0');
        codeDense(n, val, rd);
        rd.end();
      }
      const lab = view(l.lab, Uint8Array);
      if (lab && lab.length !== val.length) throw new Error('decodeGrid: level 0 labels');
      return new GridLevel(l.h, l.scale, true, val, n[0], n[1], n[2], 0, 0, 0, 0, 0, 0, NO_I32, NO_I32, NO_U8, null, lab);
    }
    const b0 = l.b0, bn = l.bn, count = l.count ?? 0;
    if (!b0 || !bn) throw new Error('decodeGrid: brick level without an index box');
    let val: Int16Array, idx: Int32Array, wix: Int32Array, wt: Uint8Array;
    if (ver === 1) {
      val = view(l.val, Int16Array)!;
      idx = view(l.idx, Int32Array)!;
      wix = view(l.wix, Int32Array) ?? new Int32Array(count).fill(-1);
      if (!val || !idx || idx.length !== bn[0] * bn[1] * bn[2] || wix.length !== count || val.length !== count * BS3) {
        throw new Error(`decodeGrid: level ${i} sections do not match its index box / brick count`);
      }
      wt = view(l.wt, Uint8Array) ?? NO_U8;
      for (let j = 0; j < idx.length; j++) if (idx[j] >= count) throw new Error(`decodeGrid: level ${i} brick slot out of range`);
    } else {
      const occ = view(l.occ, Uint8Array), res = view(l.res, Uint8Array);
      const nIdx = bn[0] * bn[1] * bn[2];
      if (!occ || !res || occ.length !== (nIdx + 7) >> 3) throw new Error(`decodeGrid: level ${i} sections do not match its index box`);
      idx = new Int32Array(nIdx);
      let s = 0;
      for (let j = 0; j < nIdx; j++) idx[j] = occ[j >> 3] & (1 << (j & 7)) ? s++ : -1;
      if (s !== count) throw new Error(`decodeGrid: level ${i} occupancy does not match its brick count`);
      if (!(l.fade !== undefined && l.fade >= 1 && l.fade <= 8)) throw new Error(`decodeGrid: level ${i} has no fade width`);
      const coords = brickCoords(b0, bn, idx, count);
      val = new Int16Array(count * BS3);
      const rd = residualReader(res, `level ${i}`);
      codeBricks(coords, b0, bn, idx, val, rd);
      rd.end();
      const nc: V3 = [cells0[0] * l.r, cells0[1] * l.r, cells0[2] * l.r];
      ({ wix, wt } = brickWeights(coords, null, b0, bn, idx, nc, l.fade));
    }
    const lix = view(l.lix, Int32Array), lab = view(l.lab, Uint8Array);
    if (lix && lix.length !== count) throw new Error(`decodeGrid: level ${i} label index`);
    for (let b = 0; b < count; b++) {
      if (wix[b] >= 0 && (wix[b] + 1) * BS3 > wt.length) throw new Error(`decodeGrid: level ${i} weight block out of range`);
      if (lix && lix[b] >= 0 && (!lab || (lix[b] + 1) * BS3 > lab.length)) throw new Error(`decodeGrid: level ${i} label block out of range`);
    }
    return new GridLevel(l.h, l.scale, false, val, 0, 0, 0, b0[0], b0[1], b0[2], bn[0], bn[1], bn[2], idx, wix, wt, lix, lab);
  });
  return new GridData(id ?? header.id, header, buf, levels);
}

// ───────────────────────── packs (decoded grids for workers) ─────────────────────────

/**
 * A pack: a decoded grid in one buffer, so a worker gets it ready to evaluate (typed-array views, no
 * residual decoding, no weight derivation) and the decoder can run once, off the main thread
 * (sdf/gridLoad.ts). Layout (little endian; not an asset format: produced and read by the same build):
 *
 *   offset 0   u32  magic 0x44464453 ('SDFD')
 *          4   u32  1 (version)
 *          8   u32  J = byte length of the JSON meta
 *         12   u32  0
 *         16   J bytes UTF-8 JSON { id, header, lv: per level { val, idx?, wix?, wt?, lix?, lab? }, lip? },
 *              then zero padding to a multiple of 8
 *          S   the arrays, each at a multiple of 8 bytes from S ([offset from S, element count] in the meta):
 *              val int16, idx / wix / lix int32, wt / lab uint8, lip float32 (gridLip.ts: per level-0 cell)
 */
const PACK_MAGIC = 0x44464453;

interface PackMeta {
  id: string;
  header: GridHeader;
  lv: { val: Section; idx?: Section; wix?: Section; wt?: Section; lix?: Section; lab?: Section }[];
  lip?: Section;
}

/**
 * The pack of a grid (see above), with its local Lipschitz map when `lip` (computed here if the grid has
 * none yet). `shared`: in a SharedArrayBuffer (posting it to a worker then shares the memory; needs
 * cross-origin isolation in browsers). Returns the grid backed by the pack.
 */
export function packGrid(g: GridData, opts: { lip?: boolean; shared?: boolean } = {}): GridData {
  type Arr = Int16Array | Int32Array | Uint8Array | Float32Array;
  const lip = opts.lip ? g.lip() : g.lipReady;
  const parts: Arr[] = [];
  let size = 0;
  const sec = (a: Arr | null | undefined): Section | undefined => {
    if (!a) return undefined;
    const s: Section = [size, a.length];
    parts.push(a);
    size = align8(size + a.byteLength);
    return s;
  };
  const lv = g.levels.map((L) => {
    const e: PackMeta['lv'][number] = { val: sec(L.val)! };
    if (!L.dense) { e.idx = sec(L.idx); e.wix = sec(L.wix); e.wt = sec(L.wt); }
    if (L.lix) e.lix = sec(L.lix);
    if (L.lab) e.lab = sec(L.lab);
    return e;
  });
  const meta: PackMeta = { id: g.id, header: g.header, lv };
  if (lip) meta.lip = sec(lip.map);
  const json = new TextEncoder().encode(JSON.stringify(meta));
  const S = align8(16 + json.length);
  const buf: GridBuf = opts.shared && typeof SharedArrayBuffer !== 'undefined' ? new SharedArrayBuffer(S + size) : new ArrayBuffer(S + size);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  dv.setUint32(0, PACK_MAGIC, true);
  dv.setUint32(4, 1, true);
  dv.setUint32(8, json.length, true);
  u8.set(json, 16);
  let off = 0;
  for (const a of parts) {
    u8.set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), S + off);
    off = align8(off + a.byteLength);
  }
  return unpackGrid(buf);
}

function packMeta(buf: GridBuf): { meta: PackMeta; S: number } {
  const dv = new DataView(buf);
  if (dv.getUint32(4, true) !== 1) throw new Error(`decodeGrid: unsupported pack version ${dv.getUint32(4, true)}`);
  const J = dv.getUint32(8, true);
  if (16 + J > buf.byteLength) throw new Error('decodeGrid: truncated pack');
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 16, J).slice())) as PackMeta;
  return { meta, S: align8(16 + J) };
}

/** The grid of a pack (views into it). */
function unpackGrid(buf: GridBuf, id?: string): GridData {
  const { meta, S } = packMeta(buf);
  const view = <T>(s: Section | undefined, C: { new(b: GridBuf, o: number, n: number): T; BYTES_PER_ELEMENT: number }): T | null => {
    if (!s) return null;
    if (s[0] % 8 !== 0 || S + s[0] + s[1] * C.BYTES_PER_ELEMENT > buf.byteLength) throw new Error('decodeGrid: pack section out of range');
    return new C(buf, S + s[0], s[1]);
  };
  const H = meta.header;
  const levels = H.levels.map((l, i) => {
    const e = meta.lv[i];
    const val = view(e.val, Int16Array)!, lix = view(e.lix, Int32Array), lab = view(e.lab, Uint8Array);
    if (i === 0) {
      const n = l.n!;
      return new GridLevel(l.h, l.scale, true, val, n[0], n[1], n[2], 0, 0, 0, 0, 0, 0, NO_I32, NO_I32, NO_U8, null, lab);
    }
    const b0 = l.b0!, bn = l.bn!;
    return new GridLevel(l.h, l.scale, false, val, 0, 0, 0, b0[0], b0[1], b0[2], bn[0], bn[1], bn[2],
      view(e.idx, Int32Array)!, view(e.wix, Int32Array)!, view(e.wt, Uint8Array) ?? NO_U8, lix, lab);
  });
  const g = new GridData(id ?? meta.id, H, buf, levels, true);
  const lip = view(meta.lip, Float32Array);
  return lip ? new GridData(g.id, H, buf, levels, true, lipMapOf(g, lip)) : g;
}

/** Id and data hash of asset or pack bytes, without decoding them (null: not a grid). */
function peekGrid(bytes: GridBuf | Uint8Array): { id: string; hash: number } | null {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (u8.length < 16 || isGzip(u8)) return null;
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const magic = dv.getUint32(0, true), J = dv.getUint32(8, true);
  if ((magic !== GRID_MAGIC && magic !== PACK_MAGIC) || 16 + J > u8.length) return null;
  try {
    const o = JSON.parse(new TextDecoder().decode(u8.slice(16, 16 + J))) as GridHeader | PackMeta;
    if (magic === PACK_MAGIC) { const m = o as PackMeta; return { id: m.id, hash: m.header.hash }; }
    const h = o as GridHeader;
    return { id: h.id, hash: h.hash };
  } catch {
    return null;
  }
}

// ───────────────────────── the grid store ─────────────────────────

const store = new Map<string, GridData>();

/**
 * Register a grid asset (uncompressed bytes) or pack under `id` (default: the header's) in this thread's
 * store; the store holds packs (an asset is decoded and packed). Registering the same data again is a
 * no-op (nothing is decoded); different data under a registered id throws (compiled trees cache the data
 * they resolved: ids must name one asset).
 */
export function registerGrid(bytes: GridBuf | Uint8Array, id?: string): GridData {
  const peek = peekGrid(bytes);
  const known = peek ? store.get(id ?? peek.id) : undefined;
  if (known && known.hash === peek!.hash) return known;
  let g = decodeGrid(bytes, id);
  const old = store.get(g.id);
  if (old) {
    if (old.hash === g.hash) return old;
    throw new Error(`grid '${g.id}' is already registered with different data`);
  }
  if (!g.packed) g = packGrid(g);
  store.set(g.id, g);
  return g;
}

/** The registered grid `id` (throws when this thread has not got it). */
export function getGrid(id: string): GridData {
  const g = store.get(id);
  if (!g) {
    throw new Error(`SDF grid '${id}' is not registered in this thread: load it first (sdf/gridLoad.ts loadGridUrl, tools/grid/node.ts loadGridFile) or pass gridBuffers() to the worker`);
  }
  return g;
}

export function hasGrid(id: string): boolean {
  return store.has(id);
}

/** Forget a grid (tests). Trees compiled against it keep their cached data. */
export function unregisterGrid(id: string): boolean {
  return store.delete(id);
}

/** Ids of the registered grids. */
export function gridIds(): string[] {
  return [...store.keys()];
}

/** A grid as posted to a worker: its id, pack (packGrid) and local Lipschitz map if it has one (gridLip.ts). */
export interface GridBuffer { id: string; buf: GridBuf; lip?: Float32Array }

/**
 * The registered grids (all, or those named) as worker init payload: their packs, cloned once per
 * message (one copy per worker; shared, not copied, when they live in a SharedArrayBuffer); the worker
 * registers views of them (nothing decoded), trees then reference them by id.
 */
export function gridBuffers(ids?: Iterable<string>): GridBuffer[] {
  const out: GridBuffer[] = [];
  for (const id of ids ?? store.keys()) {
    const g = getGrid(id), lip = g.lipReady;
    out.push(lip ? { id, buf: g.buf, lip: lip.map } : { id, buf: g.buf });
  }
  return out;
}

/** Register the grids of a worker init message (idempotent: the in-thread fallbacks reuse the store). */
export function registerGridBuffers(list: readonly GridBuffer[] | null | undefined): void {
  if (list) for (const b of list) {
    const g = registerGrid(b.buf, b.id);
    if (b.lip && !g.lipReady) g.attachLip(b.lip);
  }
}

/** Ids of the grid leaves of compiled trees (shared subtrees visited once; thickened `h` fields too). */
export function gridIdsOf(...roots: (CNode | null | undefined)[]): Set<string> {
  const out = new Set<string>();
  const seen = new Set<object>();
  const stack: object[] = roots.filter((r): r is CNode => !!r);
  while (stack.length) {
    const n = stack.pop()!;
    if (seen.has(n)) continue;
    seen.add(n);
    const o = n as Record<string, unknown>;
    if (o.k === 'grid' && typeof o.id === 'string') { out.add(o.id); continue; }
    for (const k of ['ch', 'a', 'b', 'h']) {
      const c = o[k];
      if (Array.isArray(c)) { for (const x of c) if (x && typeof x === 'object') stack.push(x); }
      else if (c && typeof c === 'object') stack.push(c);
    }
  }
  return out;
}

// ───────────────────────── evaluation ─────────────────────────

/** Trilinear interpolation: a = v000, b = v100, c = v010, d = v110, e = v001, f = v101, g = v011, h = v111. */
function tri(a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, fx: number, fy: number, fz: number): number {
  const x0 = a + (b - a) * fx, x1 = c + (d - c) * fx, x2 = e + (f - e) * fx, x3 = g + (h - g) * fx;
  const y0 = x0 + (x1 - x0) * fy, y1 = x2 + (x3 - x2) * fy;
  return y0 + (y1 - y0) * fz;
}

/** Level 0 (dense) at a point of D. */
function denseValue(L: GridLevel, g: GridData, x: number, y: number, z: number): number {
  const nx = L.nx, ny = L.ny, nz = L.nz;
  const u = (x - g.lox) * L.ih, v = (y - g.loy) * L.ih, w = (z - g.loz) * L.ih;
  let i = Math.floor(u), j = Math.floor(v), k = Math.floor(w);
  // (points are clamped to D: only rounding can put them on the last sample or beyond)
  if (i > nx - 2) i = nx - 2; else if (i < 0) i = 0;
  if (j > ny - 2) j = ny - 2; else if (j < 0) j = 0;
  if (k > nz - 2) k = nz - 2; else if (k < 0) k = 0;
  const fx = u - i, fy = v - j, fz = w - k;
  const sy = nx, sz = nx * ny, c = i + nx * (j + ny * k), V = L.val;
  return tri(V[c], V[c + 1], V[c + sy], V[c + sy + 1], V[c + sz], V[c + sz + 1], V[c + sz + sy], V[c + sz + sy + 1], fx, fy, fz) * L.scale;
}

// the brick levels found at a point, finest first (values, weights)
const FS = new Float64Array(MAX_LEVELS);
const WS = new Float64Array(MAX_LEVELS);

/**
 * The composite G of the levels at a point of D (local coordinates; see the module doc). Finest
 * level first, down to the first one at full weight; then folded back up. Not re-entrant (scratch).
 */
export function gridComposite(g: GridData, x: number, y: number, z: number): number {
  const lv = g.levels;
  let n = 0;
  for (let l = lv.length - 1; l >= 1; l--) {
    const L = lv[l];
    const u = (x - g.lox) * L.ih, v = (y - g.loy) * L.ih, w = (z - g.loz) * L.ih;
    const i = Math.floor(u), j = Math.floor(v), k = Math.floor(w);
    const bi = (i >> 3) - L.bx0, bj = (j >> 3) - L.by0, bk = (k >> 3) - L.bz0;
    if (bi < 0 || bj < 0 || bk < 0 || bi >= L.nbx || bj >= L.nby || bk >= L.nbz) continue;
    const b = L.idx[bi + L.nbx * (bj + L.nby * bk)];
    if (b < 0) continue;
    const o = (i & 7) + 9 * ((j & 7) + 9 * (k & 7));
    const fx = u - i, fy = v - j, fz = w - k;
    let wgt = 1;
    const wb = L.wix[b];
    if (wb >= 0) {
      const W = L.wt, c = wb * BS3 + o;
      const a0 = W[c], a1 = W[c + 1], a2 = W[c + 9], a3 = W[c + 10], a4 = W[c + 81], a5 = W[c + 82], a6 = W[c + 90], a7 = W[c + 91];
      if ((a0 & a1 & a2 & a3 & a4 & a5 & a6 & a7) !== 255) {
        wgt = tri(a0, a1, a2, a3, a4, a5, a6, a7, fx, fy, fz) / 255;
        if (!(wgt > 0)) continue;
      }
    }
    const V = L.val, c = b * BS3 + o;
    FS[n] = tri(V[c], V[c + 1], V[c + 9], V[c + 10], V[c + 81], V[c + 82], V[c + 90], V[c + 91], fx, fy, fz) * L.scale;
    WS[n++] = wgt;
    if (wgt >= 1) break;
  }
  let f: number;
  if (n > 0 && WS[n - 1] >= 1) f = FS[--n];
  else f = denseValue(lv[0], g, x, y, z);
  while (n > 0) {
    n--;
    f = f + WS[n] * (FS[n] - f);
  }
  return f;
}

/** The grid field F at a point in the grid's local coordinates (see the module doc). */
export function gridValueLocal(g: GridData, x: number, y: number, z: number): number {
  const cx = x < g.lox ? g.lox : x > g.hix ? g.hix : x;
  const cy = y < g.loy ? g.loy : y > g.hiy ? g.hiy : y;
  const cz = z < g.loz ? g.loz : z > g.hiz ? g.hiz : z;
  let f = gridComposite(g, cx, cy, cz);
  const dx = x - cx, dy = y - cy, dz = z - cz;
  if (dx !== 0 || dy !== 0 || dz !== 0) f -= Math.sqrt(dx * dx + dy * dy + dz * dz);
  // signed distance to the surface box
  const qx = Math.max(g.bb0 - x, x - g.bb3), qy = Math.max(g.bb1 - y, y - g.bb4), qz = Math.max(g.bb2 - z, z - g.bb5);
  const ox = qx > 0 ? qx : 0, oy = qy > 0 ? qy : 0, oz = qz > 0 ? qz : 0;
  const sb = Math.sqrt(ox * ox + oy * oy + oz * oz) + Math.min(Math.max(qx, qy, qz), 0);
  return f > sb ? f : sb;
}

/** Palette index at a local point (0 = none): nearest sample of the finest level present with labels. */
export function gridLabelLocal(g: GridData, x: number, y: number, z: number): number {
  if (!g.labelled) return 0;
  const cx = x < g.lox ? g.lox : x > g.hix ? g.hix : x;
  const cy = y < g.loy ? g.loy : y > g.hiy ? g.hiy : y;
  const cz = z < g.loz ? g.loz : z > g.hiz ? g.hiz : z;
  const lv = g.levels;
  for (let l = lv.length - 1; l >= 1; l--) {
    const L = lv[l], lix = L.lix;
    if (!lix) continue;
    const u = (cx - g.lox) * L.ih, v = (cy - g.loy) * L.ih, w = (cz - g.loz) * L.ih;
    const i = Math.floor(u), j = Math.floor(v), k = Math.floor(w);
    const b = L.brick(i >> 3, j >> 3, k >> 3);
    if (b < 0) continue;
    const lb = lix[b];
    if (lb < 0) return -lb - 1;
    const li = (i & 7) + (u - i >= 0.5 ? 1 : 0), lj = (j & 7) + (v - j >= 0.5 ? 1 : 0), lk = (k & 7) + (w - k >= 0.5 ? 1 : 0);
    return L.lab![lb * BS3 + li + 9 * (lj + 9 * lk)];
  }
  const L = lv[0];
  if (!L.lab) return 0;
  const nx = L.nx, ny = L.ny, nz = L.nz;
  let i = Math.round((cx - g.lox) * L.ih), j = Math.round((cy - g.loy) * L.ih), k = Math.round((cz - g.loz) * L.ih);
  i = i < 0 ? 0 : i >= nx ? nx - 1 : i;
  j = j < 0 ? 0 : j >= ny ? ny - 1 : j;
  k = k < 0 ? 0 : k >= nz ? nz - 1 : k;
  return L.lab[i + nx * (j + ny * k)];
}

/** Per-level state at a local point of D (tests, bake-time measurements): present, value, weight. */
export interface GridProbeLevel { present: boolean; f: number; w: number }
export function gridProbe(g: GridData, x: number, y: number, z: number): GridProbeLevel[] {
  const out: GridProbeLevel[] = [{ present: true, f: denseValue(g.levels[0], g, x, y, z), w: 1 }];
  for (let l = 1; l < g.levels.length; l++) {
    const L = g.levels[l];
    const u = (x - g.lox) * L.ih, v = (y - g.loy) * L.ih, w = (z - g.loz) * L.ih;
    const i = Math.floor(u), j = Math.floor(v), k = Math.floor(w);
    const b = L.brick(i >> 3, j >> 3, k >> 3);
    if (b < 0) { out.push({ present: false, f: NaN, w: 0 }); continue; }
    const o = (i & 7) + 9 * ((j & 7) + 9 * (k & 7)), fx = u - i, fy = v - j, fz = w - k;
    const V = L.val, c = b * BS3 + o;
    const f = tri(V[c], V[c + 1], V[c + 9], V[c + 10], V[c + 81], V[c + 82], V[c + 90], V[c + 91], fx, fy, fz) * L.scale;
    let wgt = 1;
    if (L.wix[b] >= 0) {
      const W = L.wt, d = L.wix[b] * BS3 + o;
      wgt = tri(W[d], W[d + 1], W[d + 9], W[d + 10], W[d + 81], W[d + 82], W[d + 90], W[d + 91], fx, fy, fz) / 255;
    }
    out.push({ present: true, f, w: wgt });
  }
  return out;
}

// ───────────────────────── leaves ─────────────────────────

export type CGrid = Extract<CPrim, { k: 'grid' }>;

/** The grid data of a compiled leaf (resolved by id once, then cached non-enumerably on the leaf). */
export function gridOf(p: CGrid): GridData {
  const c = p.gd as GridData | undefined;
  if (c) return c;
  const g = getGrid(p.id);
  Object.defineProperty(p, 'gd', { value: g, writable: true, configurable: true, enumerable: false });
  return g;
}

/** Distance of a compiled grid leaf (prims.ts primDist, evalBatch primBatch: the same expression). */
export function gridDist(p: CGrid, x: number, y: number, z: number): number {
  const g = (p.gd as GridData | undefined) ?? gridOf(p);
  let dx = x, dy = y, dz = z;
  const a = p.at;
  if (a) { dx = x - a[0]; dy = y - a[1]; dz = z - a[2]; }
  const m = p.m;
  if (m) {
    const lx = m[0] * dx + m[1] * dy + m[2] * dz;
    const ly = m[3] * dx + m[4] * dy + m[5] * dz;
    const lz = m[6] * dx + m[7] * dy + m[8] * dz;
    dx = lx; dy = ly; dz = lz;
  }
  return gridValueLocal(g, dx, dy, dz);
}

/** Label id of a compiled grid leaf at a point (its palette; the leaf's own label where it names none). */
export function gridLid(p: CGrid, x: number, y: number, z: number): number {
  const lids = p.lids;
  if (!lids) return p.lid;
  const g = (p.gd as GridData | undefined) ?? gridOf(p);
  let dx = x, dy = y, dz = z;
  const a = p.at;
  if (a) { dx = x - a[0]; dy = y - a[1]; dz = z - a[2]; }
  const m = p.m;
  if (m) {
    const lx = m[0] * dx + m[1] * dy + m[2] * dz;
    const ly = m[3] * dx + m[4] * dy + m[5] * dz;
    const lz = m[6] * dx + m[7] * dy + m[8] * dz;
    dx = lx; dy = ly; dz = lz;
  }
  const i = gridLabelLocal(g, dx, dy, dz);
  return i > 0 && i < lids.length ? lids[i] : p.lid;
}

/** World AABB of a local box placed by (at, m) (m orthonormal world→local: local→world is mᵀ). */
export function placedBox(b: Box, at: V3 | undefined, m: M3 | undefined): Box {
  const cx = (b[0] + b[3]) / 2, cy = (b[1] + b[4]) / 2, cz = (b[2] + b[5]) / 2;
  const ex = (b[3] - b[0]) / 2, ey = (b[4] - b[1]) / 2, ez = (b[5] - b[2]) / 2;
  let wx = cx, wy = cy, wz = cz, hx = ex, hy = ey, hz = ez;
  if (m) {
    // world = mᵀ·local: (mᵀ)_ij = m[j*3 + i]
    wx = m[0] * cx + m[3] * cy + m[6] * cz;
    wy = m[1] * cx + m[4] * cy + m[7] * cz;
    wz = m[2] * cx + m[5] * cy + m[8] * cz;
    hx = Math.abs(m[0]) * ex + Math.abs(m[3]) * ey + Math.abs(m[6]) * ez;
    hy = Math.abs(m[1]) * ex + Math.abs(m[4]) * ey + Math.abs(m[7]) * ez;
    hz = Math.abs(m[2]) * ex + Math.abs(m[5]) * ey + Math.abs(m[8]) * ez;
  }
  if (at) { wx += at[0]; wy += at[1]; wz += at[2]; }
  // (a hair wider than the rounding of the placement)
  const e = 1e-12 + 1e-12 * Math.max(Math.abs(wx), Math.abs(wy), Math.abs(wz));
  return [wx - hx - e, wy - hy - e, wz - hz - e, wx + hx + e, wy + hy + e, wz + hz + e];
}

/** World bounding box of a grid leaf (authoring or compiled; null when its grid is not registered here). */
export function gridLeafBox(p: Pick<GridPrim, 'id' | 'at' | 'm'>): Box | null {
  const g = store.get(p.id);
  return g ? placedBox(g.header.bb, p.at, p.m) : null;
}

/**
 * Largest Lipschitz constant of the grid leaves of a compiled tree (1 without grids): their certified
 * global bound (header.L). Cached. treeGridLipschitzIn: the same over a box, from the local maps.
 */
const LIP = new WeakMap<object, number>();
export function treeGridLipschitz(root: CNode): number {
  let r = LIP.get(root);
  if (r !== undefined) return r;
  r = 1;
  const { direct, warped } = gridLeavesOf(root);
  for (const p of direct) if (p.L > r) r = p.L;
  if (warped > r) r = warped;
  LIP.set(root, r);
  return r;
}

/** Local Lipschitz bounds on (default) or off (every grid leaf at its global L: benchmarks, tests). */
let localLip = true;
export function setLocalGridLip(on: boolean): void {
  localLip = on;
}

/**
 * Compute a grid's local map on first use when it brought none (≈ 1 s for the scan hull): under Node (tests,
 * tools); not in browsers, where the loader's worker computes it once (gridLoad.ts) and a thread without it
 * uses the global bound rather than stall.
 */
const LAZY_LIP = typeof window === 'undefined' && typeof (globalThis as { WorkerGlobalScope?: unknown }).WorkerGlobalScope === 'undefined';

/**
 * Lipschitz bound of a grid leaf over a world box (sdf/gridLip.ts GridLipMap.inBox on the box's local
 * AABB; never above the leaf's global L; the global L without a local map, see LAZY_LIP).
 */
export function gridLeafLip(p: CGrid, x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): number {
  if (!localLip) return p.L;
  const g = (p.gd as GridData | undefined) ?? gridOf(p);
  const map = g.lipReady ?? (LAZY_LIP ? g.lip() : null);
  if (!map) return p.L;
  let cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cz = (z0 + z1) / 2, ex = (x1 - x0) / 2, ey = (y1 - y0) / 2, ez = (z1 - z0) / 2;
  const a = p.at;
  if (a) { cx -= a[0]; cy -= a[1]; cz -= a[2]; }
  const m = p.m;
  if (m) {
    const lx = m[0] * cx + m[1] * cy + m[2] * cz, ly = m[3] * cx + m[4] * cy + m[5] * cz, lz = m[6] * cx + m[7] * cy + m[8] * cz;
    const hx = Math.abs(m[0]) * ex + Math.abs(m[1]) * ey + Math.abs(m[2]) * ez;
    const hy = Math.abs(m[3]) * ex + Math.abs(m[4]) * ey + Math.abs(m[5]) * ez;
    const hz = Math.abs(m[6]) * ex + Math.abs(m[7]) * ey + Math.abs(m[8]) * ez;
    cx = lx; cy = ly; cz = lz; ex = hx; ey = hy; ez = hz;
  }
  // (a hair wider than the rounding of the placement)
  const e = 1e-12 + 1e-12 * Math.max(Math.abs(cx), Math.abs(cy), Math.abs(cz));
  const L = map.inBox(cx - ex - e, cy - ey - e, cz - ez - e, cx + ex + e, cy + ey + e, cz + ez + e);
  return L < p.L ? L : p.L;
}

/**
 * Largest Lipschitz bound of the grid leaves of a compiled tree over a world box (1 without grids): the
 * mesher's emptiness test and culling margin widen with it. Leaves under a warp node (evaluated in the
 * warp's own space) count with their global L.
 */
export function treeGridLipschitzIn(root: CNode, box: ArrayLike<number>): number {
  const { direct, warped } = gridLeavesOf(root);
  let r = warped > 1 ? warped : 1;
  for (const p of direct) {
    if (p.L <= r) continue;
    const L = gridLeafLip(p, box[0], box[1], box[2], box[3], box[4], box[5]);
    if (L > r) r = L;
  }
  return r;
}

/**
 * The finest sample spacing (m) of the grid leaves a tree evaluates in its own space (0: none, or a grid
 * not registered in this thread). The composite is trilinear per cell: its gradient jumps across cell
 * faces, so normals taken from taps much closer than this show the cells as flat facets.
 */
export function treeGridFinestCell(root: CNode): number {
  let h = 0;
  for (const p of gridLeavesOf(root).direct) {
    let g: GridData;
    try { g = gridOf(p); } catch { continue; }
    for (const l of g.levels) if (l.h > 0 && (h === 0 || l.h < h)) h = l.h;
  }
  return h;
}

/** The grid leaves of a tree (shared subtrees once; thickened `h` fields too): in its own space, and the largest L of those under warps. */
const LEAVES = new WeakMap<object, { direct: CGrid[]; warped: number }>();
function gridLeavesOf(root: CNode): { direct: CGrid[]; warped: number } {
  let r = LEAVES.get(root);
  if (r) return r;
  const direct: CGrid[] = [];
  let warped = 0;
  // (a subtree may be reached both in the tree's space and under a warp)
  const seen = [new Set<object>(), new Set<object>()];
  const stack: [CNode, boolean][] = [[root, false]];
  while (stack.length) {
    const [n, w] = stack.pop()!;
    const sn = seen[w ? 1 : 0];
    if (sn.has(n)) continue;
    sn.add(n);
    if (isCPrim(n)) {
      if (n.k === 'grid') { if (w) warped = Math.max(warped, n.L); else direct.push(n); }
      continue;
    }
    const o = n as unknown as Record<string, unknown>;
    const ww = w || o.op === 'warp';
    for (const k of ['ch', 'a', 'b', 'h']) {
      const c = o[k];
      if (Array.isArray(c)) { for (const x of c) if (x && typeof x === 'object') stack.push([x as CNode, ww]); }
      else if (c && typeof c === 'object') stack.push([c as CNode, ww]);
    }
  }
  r = { direct, warped };
  LEAVES.set(root, r);
  return r;
}
