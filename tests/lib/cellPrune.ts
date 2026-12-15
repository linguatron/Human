/**
 * Dense point queries on a compiled tree, each evaluated on the tree pruned to the 8 mm cell of the
 * point (sdf/prune.ts, as the mesher evaluates its chunks) instead of the whole composed tree. The
 * pruned trees are memoised per cell, so a dense sampling pays for each cell once.
 *
 * What stays the same (prune's contract): the sign everywhere (also as float32); the value wherever the
 * full tree's |d| ≤ margin, up to rounding (the pruned tree sums and folds fewer terms: ≈ 1e-13
 * relative, not bit for bit). Beyond the margin the value keeps its side and its magnitude stays
 * > margin (±Infinity in a cell that has no surface at all). Use `inside` for sign tests; where a test
 * compares values, evaluate those on the full tree (or give `dist` a margin and accept the rounding).
 * A pruned value within NEAR (1 nm) of zero, where that rounding could decide the sign, is replaced by
 * the whole tree's value, so the answers never hang on the rounding (in today's tests 110 points lie
 * that close to a surface, some exactly on it).
 *
 * Memory: a field keeps at most MAX_CELLS (16 384) pruned cells, ≈ 2–20 KB each, and starts over when
 * that many are cached (memoisation only: a cell visited again is pruned again, the answers are the
 * same). Unbounded, a sweep over a large region kept every cell (the lungs over the whole thorax: 144k
 * cells, 1.1 GB). The tests stay far below the cap (at most 3,344 cells in one field, in airway).
 * CELL_PRUNE_MAX_CELLS=<n> sets another cap, e.g. a tiny one to exercise the start-over.
 *
 * Proof mode: CELL_PRUNE_CHECK=1 npx vitest run tests/<file> records every query with its answer (the
 * tests get the same answers as in a normal run). After the file's tests an afterAll hook
 * without a timeout (the proof does not count against the tests' own timeouts) evaluates each query on
 * the full tree as well and compares: the sign (also as float32) everywhere; the value within the
 * margin to 1e-9 relative + 1e-15 m; side and magnitude beyond it. Mismatches are counted, the first
 * few listed with their test, and any mismatch fails the file. The summary line goes to stderr, or is
 * appended to the file named by CELL_PRUNE_CHECK when it is not "1".
 *
 * Also usable from tsx measurement scripts (ESM, e.g. a .mts file): import { cellField } and call
 * field.inside / field.dist instead of evalD on a whole module's tree (proof mode needs vitest).
 */
import { appendFileSync } from 'node:fs';
import { afterAll, beforeEach, expect } from 'vitest';
import { evalD } from '../../src/sdf/evalScalar';
import { prune, EMPTY, FULL, type Pruned } from '../../src/sdf/prune';
import type { CNode } from '../../src/sdf/types';

export const CELL = 0.008;
/** Pruned cells a field keeps before it starts over (bounds the memory; see above). */
export const MAX_CELLS = Math.max(1, Math.floor(Number(process.env.CELL_PRUNE_MAX_CELLS)) || 16384);
/** |pruned value| up to which the whole tree decides: far above the rounding, far below any geometry. */
export const NEAR = 1e-9;

export interface CellField {
  /** evalD(tree, p) < 0, decided on the cell-pruned tree. */
  inside(x: number, y: number, z: number): boolean;
  /** evalD(tree, p) where |d| ≤ margin; beyond it the same side with |value| > margin. */
  dist(x: number, y: number, z: number): number;
  readonly tree: CNode;
  readonly margin: number;
}

const CHECK = process.env.CELL_PRUNE_CHECK ?? '';
const stats = {
  file: '', queries: 0, signs: 0, values: 0, bitExact: 0, maxValueDiff: 0, near: 0,
  cells: 0, maxCells: 0, startOvers: 0, mismatches: 0, first: [] as string[],
};
/** Proof mode: every query of a field with its answer (x, y, z, answer, 1 for dist), by test. */
interface Log { tree: CNode; margin: number; n: number; chunks: Float64Array[]; tests: [number, string][] }
const CHUNK = 1 << 16;
const logs: Log[] = [];
let currentTest = '';
const record = (log: Log, x: number, y: number, z: number, v: number, dist: number) => {
  const c = log.n & (CHUNK - 1);
  if (!c) log.chunks.push(new Float64Array(CHUNK * 5));
  const t = log.tests;
  if (!t.length || t[t.length - 1][1] !== currentTest) t.push([log.n, currentTest]);
  const a = log.chunks[log.chunks.length - 1], o = c * 5;
  a[o] = x; a[o + 1] = y; a[o + 2] = z; a[o + 3] = v; a[o + 4] = dist;
  log.n++;
};
const verify = () => {
  for (const log of logs) {
    let t = 0;
    for (let i = 0; i < log.n; i++) {
      while (t + 1 < log.tests.length && log.tests[t + 1][0] <= i) t++;
      const a = log.chunks[Math.floor(i / CHUNK)], o = (i & (CHUNK - 1)) * 5;
      const x = a[o], y = a[o + 1], z = a[o + 2], v = a[o + 3];
      const want = evalD(log.tree, x, y, z);
      stats.queries++; stats.signs++;
      let bad = '';
      if ((v < 0) !== (want < 0) || (Math.fround(v) < 0) !== (Math.fround(want) < 0)) bad = 'sign';
      else if (a[o + 4] === 1) {
        if (Math.abs(want) <= log.margin) {
          stats.values++;
          if (Object.is(v, want)) stats.bitExact++;
          const e = Math.abs(v - want);
          if (e > stats.maxValueDiff) stats.maxValueDiff = e;
          if (!(e <= 1e-9 * Math.abs(want) + 1e-15)) bad = 'value';
        } else if (!(Math.abs(v) > log.margin)) bad = 'magnitude';
      }
      if (bad) {
        stats.mismatches++;
        if (stats.first.length < 5) stats.first.push(`${bad} at ${x}, ${y}, ${z} in «${log.tests[t]?.[1] ?? ''}»: pruned ${v}, full ${want} (margin ${log.margin})`);
      }
    }
    log.chunks.length = 0;
  }
  logs.length = 0;
};
if (CHECK) {
  // (registered while the test file that imports this module is collected)
  beforeEach((ctx) => { currentTest = `${ctx.task.suite?.name ?? ''} > ${ctx.task.name}`; });
  afterAll(() => {
    verify();
    const line = `[cell-prune check] ${JSON.stringify(stats)}\n`;
    if (CHECK === '1') process.stderr.write(line);
    else appendFileSync(CHECK, line);
    if (stats.mismatches) throw new Error(`[cell-prune check] ${stats.mismatches} answers differ from the full tree: ${stats.first.join('; ')}`);
  }, 0);
}

const FIELDS = new WeakMap<CNode, Map<string, CellField>>();

/** Cell-pruned field of `tree` (memoised per tree, margin and cell size). */
export function cellField(tree: CNode, margin = 1e-4, cell = CELL): CellField {
  if (CHECK && !stats.file) stats.file = (expect.getState().testPath ?? '').split('/').pop() ?? '';
  let byOpt = FIELDS.get(tree);
  if (!byOpt) FIELDS.set(tree, (byOpt = new Map()));
  const optKey = `${margin}/${cell}`;
  const known = byOpt.get(optKey);
  if (known) return known;

  const cells = new Map<number, Pruned>();
  const OFF = 512, SPAN = 1024;
  const at = (x: number, y: number, z: number): Pruned => {
    const i = Math.floor(x / cell), j = Math.floor(y / cell), k = Math.floor(z / cell);
    // (outside ±4 m: the full tree, exact)
    if (!(Math.abs(i) < OFF && Math.abs(j) < OFF && Math.abs(k) < OFF)) return tree;
    const key = ((i + OFF) * SPAN + (j + OFF)) * SPAN + (k + OFF);
    let p = cells.get(key);
    if (p === undefined) {
      p = prune(tree, [i * cell, j * cell, k * cell, (i + 1) * cell, (j + 1) * cell, (k + 1) * cell], margin);
      if (cells.size >= MAX_CELLS) {
        cells.clear();
        if (CHECK) stats.startOvers++;
      }
      cells.set(key, p);
      if (CHECK) { stats.cells++; stats.maxCells = Math.max(stats.maxCells, cells.size); }
    }
    return p;
  };
  /** The value: on the cell-pruned tree, or on the whole tree within NEAR of zero. */
  const value = (x: number, y: number, z: number): number => {
    const p = at(x, y, z);
    if (p === FULL) return -Infinity;
    if (p === EMPTY) return Infinity;
    const v = evalD(p, x, y, z);
    return v > NEAR || v < -NEAR ? v : evalD(tree, x, y, z);
  };
  let field: CellField;
  if (!CHECK) {
    field = {
      tree, margin,
      inside: (x, y, z) => {
        const p = at(x, y, z);
        if (p === FULL) return true;
        if (p === EMPTY) return false;
        const v = evalD(p, x, y, z);
        return v < -NEAR ? true : v > NEAR ? false : evalD(tree, x, y, z) < 0;
      },
      dist: value,
    };
  } else {
    const log: Log = { tree, margin, n: 0, chunks: [], tests: [] };
    logs.push(log);
    const counted = (x: number, y: number, z: number): number => {
      const p = at(x, y, z);
      if (p === FULL || p === EMPTY) return p === FULL ? -Infinity : Infinity;
      const v = evalD(p, x, y, z);
      if (v > NEAR || v < -NEAR) return v;
      stats.near++;
      return evalD(tree, x, y, z);
    };
    field = {
      tree, margin,
      inside: (x, y, z) => { const v = counted(x, y, z); record(log, x, y, z, v, 0); return v < 0; },
      dist: (x, y, z) => { const v = counted(x, y, z); record(log, x, y, z, v, 1); return v; },
    };
  }
  byOpt.set(optKey, field);
  return field;
}
