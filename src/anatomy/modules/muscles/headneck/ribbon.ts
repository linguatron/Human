/**
 * Swept ribbons: the smooth bellies of the sheet and strap muscles of the head and neck (shared by the module,
 * ./util.ts, and the generator, ./gen.ts, which fits them to the anatomy and bakes them into ./plates.ts).
 *
 * A ribbon is a run of stations along the muscle's centre line, each row
 *   [cx, cy, cz,  nx, ny, nz,  a,  t,  rb]
 * — the centre of the mid-surface, its outward unit normal (towards the skin), the half width across the fibres,
 * the thickness and the radius of curvature of the sheet across the fibres (≥ a; large = nearly flat). The solid is
 *   tube(C, a)  ∩  tube(D, rb + t/2)  −  tube(D, rb − t/2),      D = C − rb·n
 * — a round sweep of radius a around the centre line (the outline: width, rounded ends) cut by a curved shell of
 * thickness t around the line D that runs rb behind the sheet (the sheet: parallel faces that follow the skin
 * along the line exactly and across it as an arc of radius rb). Every part is a smooth sweep, so the faces and the
 * edges of the muscle are smooth at any distance (no beads); width, thickness, depth and curvature vary along it.
 * The edges are rounded by the smooth intersection (radius ≈ t/3). A closed run (ring muscle) repeats its first
 * row at the end.
 * Fibres (`fibres: true`): every sweep is the union of its pieces of RIB_CHUNK segments (exactly the same solid: a
 * tube is the minimum over its segments; the compiler splits tubes into pieces of this size anyway, so the leaf
 * count is unchanged), each piece with the fibres along its own stretch of the centre line (S.along: the arc
 * through its ends and middle). The fibres so follow the centre line closely along any curve — around the
 * elliptical ring of the orbicularis oris too — and the mesher crossfades them between the pieces.
 */
import type { FiberSpec, SdfNode, V3 } from '../../../../sdf/types';
import * as S from '../../../../sdf/build';

/** Numbers per station row. */
export const RIB = 9;

/** Segments per piece of a sweep with fibres (= the compiler's tube chunk, sdf/compile.ts TUBE_CHUNK). */
export const RIB_CHUNK = 6;

type Tags = { t?: string; l?: string };

/**
 * A sweep through `pts` with radii `rs`; with `line` (the centre line of the stations, same length) the union of
 * its pieces, each with the fibres along its stretch of `line`.
 */
function sweep(pts: V3[], rs: number[], tags: Tags, line?: V3[]): SdfNode {
  if (!line) return S.tube(pts, rs, tags);
  const parts: SdfNode[] = [];
  for (let i = 0; i < pts.length - 1; i += RIB_CHUNK) {
    const e = Math.min(pts.length - 1, i + RIB_CHUNK);
    parts.push(S.fiber(S.tube(pts.slice(i, e + 1), rs.slice(i, e + 1), tags), S.along(line.slice(i, e + 1))));
  }
  return parts.length === 1 ? parts[0] : S.union(...parts);
}

/** Edge rounding of a ribbon (smooth-intersection radius, metres). */
export function ribbonK(rows: number[][]): number {
  let t = Infinity;
  for (const r of rows) t = Math.min(t, r[7]);
  return Math.max(0.0002, Math.min(0.0005, t / 3));
}

/**
 * The ribbon solid of one run of stations (tissue `t`, label `l` on every leaf); `fibres`: along the centre line,
 * piece by piece (see the header).
 */
export function ribbonNode(rows: number[][], o?: { t?: string; l?: string; fibres?: boolean }): SdfNode {
  const tags = { t: o?.t, l: o?.l };
  const C: V3[] = rows.map((r) => [r[0], r[1], r[2]]);
  const D: V3[] = rows.map((r) => [r[0] - r[3] * r[8], r[1] - r[4] * r[8], r[2] - r[5] * r[8]]);
  const k = ribbonK(rows);
  const line = o?.fibres ? C : undefined;
  const W = sweep(C, rows.map((r) => r[6]), tags, line);
  const O = sweep(D, rows.map((r) => r[8] + r[7] / 2), tags, line);
  const I = sweep(D, rows.map((r) => r[8] - r[7] / 2), tags, line);
  return S.subtract(S.smoothInter(k, W, O), I, k);
}

/**
 * A skin band cut by the outline of a run: the sheet between `d0` and `d1` under the skin surface (the level-set
 * band of the body-hull field `hull`, follows the skin exactly) inside the round sweep tube(C, a) of the stations.
 * Used where the soft tissue over the bone is thin and the sheet must follow the skin to the tenth of a millimetre
 * (the orbicularis oculi over the orbital margin).
 */
export function bandNode(rows: number[][], hull: SdfNode, d0: number, d1: number, o?: Tags): SdfNode {
  const tags = { t: o?.t, l: o?.l };
  const W = S.tube(rows.map((r) => [r[0], r[1], r[2]] as V3), rows.map((r) => r[6]), tags);
  const band = S.shell(S.offset(hull, -(d0 + d1) / 2), (d1 - d0) / 2);
  return S.smoothInter(Math.max(0.0002, Math.min(0.0005, (d1 - d0) / 3)), W, S.tag(band, o?.t, o?.l));
}

/** Box of a run's outline (± its half widths and `pad`). */
export function runBox(rows: number[][], pad: number): number[] {
  const b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (const r of rows) for (let i = 0; i < 3; i++) { b[i] = Math.min(b[i], r[i] - r[6] - pad); b[i + 3] = Math.max(b[i + 3], r[i] + r[6] + pad); }
  return b;
}

/**
 * Circular fibres fitted to the stations of a ring muscle (all its runs): around the normal of their best-fit
 * plane (the eigenvector of the smallest eigenvalue of their scatter), through their centroid, the normal
 * oriented along `front`.
 */
export function ringFibres(runs: number[][][], front: V3): FiberSpec {
  const P = runs.flat();
  const c: V3 = [0, 0, 0];
  for (const r of P) for (let i = 0; i < 3; i++) c[i] += r[i] / P.length;
  const M = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (const r of P) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) M[i * 3 + j] += (r[i] - c[i]) * (r[j] - c[j]);
  // smallest eigenvector: power iteration on (tr·I − M)
  const tr = M[0] + M[4] + M[8];
  let v = [front[0], front[1], front[2]];
  for (let k = 0; k < 200; k++) {
    const w = [0, 1, 2].map((i) => tr * v[i] - (M[i * 3] * v[0] + M[i * 3 + 1] * v[1] + M[i * 3 + 2] * v[2]));
    const l = Math.hypot(w[0], w[1], w[2]) || 1;
    v = w.map((x) => x / l);
  }
  if (v[0] * front[0] + v[1] * front[1] + v[2] * front[2] < 0) v = v.map((x) => -x);
  return S.ring(c, v as V3);
}
