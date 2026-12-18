/**
 * Helpers of the scan-space test mode (the default; HUMAN_SKIN=procedural turns it off; tests/lib/scanSetup.ts; plan R2). In the procedural mode
 * every helper is the identity, so that suite runs exactly as before the scan.
 *
 *  - SCAN: the mode is on;
 *  - toS(p): an atlas (P) point in the runtime space — W(p) = M⁻¹(p) in scan mode (the same Newton as the
 *    anatomy's own POIs and paths), p otherwise. Tests that probe hard-coded atlas points probe toS(points);
 *  - toP(x), boxToS(b): the other direction (M) and atlas boxes in S; SCAN_LB: the tolerance of distance
 *    thresholds checked on warped field values;
 *  - PROCEDURAL: build options of synthetic-anatomy tests (their own hull and modules, no rest map): the
 *    procedural space also in scan mode (buildAnatomy([mod], PROCEDURAL));
 *  - procedural(fn): run fn with the process defaults of the procedural atlas (no default scan space, the
 *    physiology field queried in P): tests of the field's own definition (support boxes);
 *  - itP / describeP: a test (block) that only makes sense in the procedural atlas, skipped in scan mode
 *    with the reason in its title.
 */
import { afterAll, beforeAll, describe, it } from 'vitest';
import type { Box, V3 } from '../../src/sdf/types';
import { defaultScanSpace, pointToScan, setDefaultScanSpace, type BuildOptions } from '../../src/anatomy/registry';
import { getRestMap } from '../../src/sdf/restMap';
import { restMapOf, setRestMap } from '../../src/physio/field';

export const SCAN = process.env.HUMAN_SKIN !== 'procedural';

/** An atlas (P) point in the runtime space (S in scan mode). */
export function toS(p: readonly number[]): V3 {
  const s = defaultScanSpace();
  return s ? pointToScan(getRestMap(s.map), p) : [p[0], p[1], p[2]];
}

/** A runtime-space point in the atlas (P): M(x) in scan mode, x otherwise. */
export function toP(x: readonly number[]): V3 {
  const s = defaultScanSpace();
  if (!s) return [x[0], x[1], x[2]];
  const o: V3 = [0, 0, 0];
  getRestMap(s.map).apply(x[0], x[1], x[2], o, 0);
  return o;
}

/** An S box containing the atlas box b (scan mode; b otherwise): prune / cull boxes of atlas regions. */
export function boxToS(b: Box): Box {
  const s = defaultScanSpace();
  return s ? getRestMap(s.map).toS(b) : b;
}

/**
 * Scan-mode tolerance of distance thresholds checked on field VALUES (not on signs or labels): through the
 * warp a value is a certified lower bound of the S distance (sdf/restMap.ts FittedMap.scale: the local σ of the
 * rest map: ≈ 0.75 of the true scale within a few mm of a surface, ≈ 0.55–0.6 a centimetre or more away where
 * only the coarser kmin levels reach; J_M itself is within ≈ ±15 % of a rotation). A lower bound min_free > T in
 * the atlas reads as > SCAN_LB·T in S. 1 in the default mode.
 */
export const SCAN_LB = SCAN ? 0.55 : 1;

/**
 * A landmark table with its points in the runtime space: every 3-number array is a point (toS), except the
 * keys named in `dirs` (directions stay as authored); scalars and other values are kept.
 */
export function landmarksS<T extends object>(t: T, dirs: readonly string[] = []): T {
  if (!defaultScanSpace()) return t;
  const o: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(t)) {
    o[k] = Array.isArray(v) && v.length === 3 && v.every((x) => typeof x === 'number') && !dirs.includes(k) ? toS(v) : v;
  }
  return o as T;
}

/** toS over a list. */
export function toSAll(ps: readonly (readonly number[])[]): V3[] {
  return ps.map(toS);
}

/** Build options of a synthetic anatomy: the procedural space even in scan mode. */
export const PROCEDURAL: BuildOptions = { scan: null };

/** Run fn with the procedural process defaults (no scan space, the physiology field queried in P). */
export function procedural<T>(fn: () => T): T {
  const space = defaultScanSpace();
  const map = restMapOf();
  setDefaultScanSpace(null);
  setRestMap(null);
  try {
    return fn();
  } finally {
    setDefaultScanSpace(space);
    setRestMap(map);
  }
}

/** procedural() for every test of the enclosing describe block (beforeAll / afterAll). */
export function useProcedural(): void {
  let space: ReturnType<typeof defaultScanSpace> = null;
  let map: ReturnType<typeof restMapOf> = null;
  beforeAll(() => {
    space = defaultScanSpace(); map = restMapOf();
    setDefaultScanSpace(null); setRestMap(null);
  });
  afterAll(() => {
    setDefaultScanSpace(space); setRestMap(map);
  });
}

/** A test that only applies to the procedural atlas (skipped in scan mode; `why` names the reason). */
export function itP(name: string, why: string, fn: () => unknown, timeout?: number): void {
  if (SCAN) it.skip(`${name} [scan mode: ${why}]`, fn, timeout);
  else it(name, fn, timeout);
}

/** A block that only applies to the procedural atlas (skipped in scan mode; `why` names the reason). */
export function describeP(name: string, why: string, fn: () => void): void {
  if (SCAN) describe.skip(`${name} [scan mode: ${why}]`, fn);
  else describe(name, fn);
}
