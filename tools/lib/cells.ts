/**
 * Cell-pruned evaluation of compiled SDF trees for dense point queries (CPU tools: tools/render.ts,
 * the probe kit tools/lib/probe.ts).
 *
 * A dense query (a 1 mm grid, rings along a tube, the steps of a ray march) evaluates the whole tree
 * at every point, although near any point only a few leaves matter. Like the mesher, space is cut into
 * cubic cells (default 8 mm) and the tree is pruned once per cell (memoised) with tools/lib/prune.ts
 * (sdf/prune.ts with value-exact box tests next to flat ellipsoids): the pruned tree has the SAME SIGN
 * as the full tree everywhere in the cell, and the same value wherever |value| ≤ margin (beyond it the
 * pruned value is only known to be beyond ±margin, on the same side). EMPTY / FULL cells (no surface
 * within the margin) answer without evaluating anything.
 *
 * "Same value" is exact up to floating-point rounding: a smooth union / intersection child that is far
 * from the point (more than the blend radius k beyond the running value) changes the polynomial smooth
 * min / max by at most an ulp (b + (a − b) is not always bitwise a), and the pruned tree no longer
 * evaluates such children. The difference is at most a few 1e-17 m (2.8e-17 m measured on 2 M samples
 * of the full anatomy), never a sign change except for points within that distance of the surface.
 */
import type { Box, CNode } from '../../src/sdf/types';
import { prune, EMPTY, FULL, type Pruned } from './prune';
import { evalD } from '../../src/sdf/evalScalar';
import { lowerBound } from '../../src/sdf/bounds';

export { EMPTY, FULL, type Pruned };

/** Integer cell coordinates → one exact double key (|i|, |j|, |k| < 32768). */
const OFF = 32768, SPAN = 65536;
export const cellKey = (i: number, j: number, k: number) => ((i + OFF) * SPAN + (j + OFF)) * SPAN + (k + OFF);

export interface CellOptions {
  /** Cell edge (m), default 0.008 (the mesher's chunk scale). */
  cell?: number;
  /** Prune margin (m): values with |v| ≤ margin are exact. Default 1e-4 (signs only). */
  margin?: number;
  /**
   * Coarser levels pruned first, each `coarse` times larger (default 1 level of ×4): a cell prunes
   * its parent's (smaller) tree, and a parent that is EMPTY / FULL settles all its cells at once.
   */
  levels?: number;
  coarse?: number;
  /**
   * Memory bound: the memo keeps the cells of the current and the previous generation of this many
   * cells each (older ones are pruned again if revisited; a revisited previous-generation cell moves to
   * the current one). Default 40 000 (~100–300 MB per tree set on the full anatomy).
   */
  maxCells?: number;
}

/**
 * Several trees pruned together per cell (one memo lookup per point for all of them):
 * `at(x, y, z)` returns the pruned trees of the point's cell, in the order given.
 */
export class CellTrees {
  readonly trees: readonly (CNode | null)[];
  readonly cell: number;
  readonly margin: number;
  private readonly maxCells: number;
  private readonly parent: CellTrees | null;
  private readonly factor: number;
  private memo = new Map<number, Pruned[]>();
  private prev = new Map<number, Pruned[]>();
  /** Statistics: cells pruned, lookups. */
  pruned = 0;
  lookups = 0;

  constructor(trees: readonly (CNode | null)[], opts: CellOptions = {}) {
    this.trees = trees;
    this.cell = opts.cell ?? 0.008;
    this.margin = opts.margin ?? 1e-4;
    this.maxCells = opts.maxCells ?? 40_000;
    this.factor = opts.coarse ?? 4;
    const levels = opts.levels ?? 1;
    this.parent = levels > 0
      ? new CellTrees(trees, { ...opts, cell: this.cell * this.factor, levels: levels - 1, maxCells: this.maxCells })
      : null;
  }

  /** Pruned trees for the cell containing (x, y, z); a null tree stays EMPTY. */
  at(x: number, y: number, z: number): Pruned[] {
    const c = this.cell;
    this.lookups++;
    const i = Math.floor(x / c), j = Math.floor(y / c), k = Math.floor(z / c);
    // consecutive queries usually stay in one cell
    if (i === this.li && j === this.lj && k === this.lk && this.lp) return this.lp;
    this.li = i; this.lj = j; this.lk = k;
    return (this.lp = this.cellAt(i, j, k));
  }
  private li = NaN;
  private lj = NaN;
  private lk = NaN;
  private lp: Pruned[] | null = null;

  /** Pruned trees of cell (i, j, k): [i·cell, (i + 1)·cell] × … */
  cellAt(i: number, j: number, k: number): Pruned[] {
    const key = cellKey(i, j, k);
    let p = this.memo.get(key);
    if (p === undefined) {
      p = this.prev.get(key);
      if (p === undefined) {
        const c = this.cell;
        const q: Box = [i * c, j * c, k * c, (i + 1) * c, (j + 1) * c, (k + 1) * c];
        // the parent cell contains this one (its corners are multiples of the same cell size)
        const f = this.factor;
        const up = this.parent ? this.parent.cellAt(Math.floor(i / f), Math.floor(j / f), Math.floor(k / f)) : null;
        p = this.trees.map((t, n) => {
          const src = up ? up[n] : t;
          if (src === EMPTY || src === FULL) return src;
          return src ? prune(src, q, this.margin) : EMPTY;
        });
        this.pruned++;
      }
      // a new generation when the current one is full: the previous one is dropped (memory bound)
      if (this.memo.size >= this.maxCells) { this.prev = this.memo; this.memo = new Map(); }
      this.memo.set(key, p);
    }
    return p;
  }
}

/**
 * Rounding guard (m): the pruned value differs from the full tree's by ~1e-17 at most, so comparisons
 * of a pruned value with a threshold are decided on the full tree only within GUARD of it.
 */
export const GUARD = 1e-12;

/** Value of a pruned tree at a point: ±Infinity for EMPTY / FULL (beyond ±margin). */
export function prunedValue(p: Pruned, x: number, y: number, z: number): number {
  return p === EMPTY ? Infinity : p === FULL ? -Infinity : evalD(p, x, y, z);
}

/**
 * One tree, cell-pruned: exact-sign `inside(x, y, z)` and `value(x, y, z)` (exact when |value| ≤
 * margin; ±Infinity or a value beyond ±margin on the right side otherwise).
 */
export class CellTree {
  private readonly cells: CellTrees;
  readonly tree: CNode;
  constructor(tree: CNode, opts: CellOptions = {}) {
    this.tree = tree;
    this.cells = new CellTrees([tree], opts);
  }
  get margin(): number { return this.cells.margin; }
  get stats() { return { cells: this.cells.pruned, lookups: this.cells.lookups }; }
  /** Pruned value (see class doc). */
  value(x: number, y: number, z: number): number {
    // far from the tree: its static culling bound (sdf/bounds.ts) is beyond the margin
    if (lowerBound(this.tree, x, y, z) > this.cells.margin) return Infinity;
    return prunedValue(this.cells.at(x, y, z)[0], x, y, z);
  }
  /** Exact sign test (as evalD(tree, p) < 0; the full tree within GUARD of the surface). */
  inside(x: number, y: number, z: number): boolean {
    const v = this.value(x, y, z);
    return v > -GUARD && v < GUARD ? evalD(this.tree, x, y, z) < 0 : v < 0;
  }
  /**
   * A value that compares with every threshold t of T exactly as the full tree's value does (<, ≤, >,
   * ≥): the pruned value, or the full tree's when the pruned one is within GUARD of a threshold. Use
   * it in place of evalD where the value is only compared, never printed. Every |t| must be below
   * margin − GUARD (beyond the margin the pruned value is only "farther than the margin", e.g.
   * +Infinity, and would compare wrongly with a larger threshold): otherwise it throws.
   */
  settle(x: number, y: number, z: number, T: readonly number[]): number {
    const v = this.value(x, y, z), lim = this.cells.margin - GUARD;
    for (let i = 0; i < T.length; i++) {
      const t = T[i];
      if (!(t < lim && -t < lim))
        throw new Error(`settle(): threshold ${t} m is not inside the margin ${this.cells.margin} m (use a larger margin)`);
      if (v - t < GUARD && t - v < GUARD) return evalD(this.tree, x, y, z);
    }
    return v;
  }
  /** Exact value (the full tree when beyond the margin). */
  exact(x: number, y: number, z: number): number {
    const v = this.value(x, y, z), m = this.cells.margin;
    return v >= -m && v <= m ? v : evalD(this.tree, x, y, z);
  }
}
