/**
 * Small authoring helpers shared by the body-hull sub-builders.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, norm, cross, dot, lerp, len, frameY, euler } from '../../../sdf/math';

export { add, sub, mul, norm, cross, dot, lerp, len };

export interface Tg { t?: string; l?: string }

/** Half-space solid on the side OPPOSITE to `n`, bounded by the plane through `p0`. */
export function half(n: V3, p0: V3, o?: Tg): SdfNode {
  const nn = norm(n);
  return S.plane(nn, dot(nn, p0), o);
}

/** Ellipsoid whose local Y axis follows `dir`; r = [x, along, z]; `xHint` chooses the roll. */
export function ellAlong(c: V3, r: V3, dir: V3, o: Tg = {}, xHint: V3 = [1, 0, 0]): SdfNode {
  return S.ellipsoid(c, r, { ...o, m: frameY(dir, xHint) });
}

/** Ellipsoid rotated by Euler angles (radians, X then Y then Z). */
export function ellRot(c: V3, r: V3, rx: number, ry: number, rz: number, o: Tg = {}): SdfNode {
  return S.ellipsoid(c, r, { ...o, m: euler(rx, ry, rz) });
}

/** Component of v orthogonal to unit vector u, normalised. */
export function ortho(v: V3, u: V3): V3 {
  return norm(sub(v, mul(u, dot(v, u))));
}

/**
 * "Cap" trick for region-based tissue/label tagging without breaking the interior distance field:
 * the part of `n` inflated by `eps` that lies in the half-space(s) wins the nearest-surface test there
 * (so it carries its own tissue/label), while the field stays within `eps` of the original. The
 * smooth intersection (radius k) fades the cap out at its border so no step is visible.
 */
export function cap(n: SdfNode, eps: number, k: number, t: string, l: string, ...halves: SdfNode[]): SdfNode {
  // label-only (sdf/build.ts labelOnly): the drawn surface and collisions skip the copy; tissue: true
  // keeps it in the mesher's material pass (it may cover parts of `n` that have other tissues)
  return S.labelOnly(S.tag(S.smoothInter(k, S.offset(n, eps), ...halves), t, l), { tissue: true });
}

/**
 * Cubic (Catmull-Rom, non-uniform) interpolation of a value tabulated at descending keys `ys`.
 * Outside the table the end values are held.
 */
export function interpDesc(ys: number[], vs: number[], y: number): number {
  const n = ys.length;
  if (y >= ys[0]) return vs[0];
  if (y <= ys[n - 1]) return vs[n - 1];
  let i = 0;
  while (i < n - 2 && y < ys[i + 1]) i++;
  const y0 = ys[i], y1 = ys[i + 1];
  const h = y1 - y0; // negative
  const t = (y - y0) / h;
  const tan = (k: number) => {
    if (k <= 0) return (vs[1] - vs[0]) / (ys[1] - ys[0]);
    if (k >= n - 1) return (vs[n - 1] - vs[n - 2]) / (ys[n - 1] - ys[n - 2]);
    return (vs[k + 1] - vs[k - 1]) / (ys[k + 1] - ys[k - 1]);
  };
  const m0 = tan(i) * h, m1 = tan(i + 1) * h;
  const t2 = t * t, t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * vs[i] + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * vs[i + 1] + (t3 - t2) * m1;
}

/**
 * Give every primitive without an explicit tissue the tissue `t` (in place on a fresh tree).
 * Unlike S.tag() this does not override tissues set deeper in the tree (scalp, lip, nail…).
 */
export function defaultTissue(n: SdfNode, t: string): SdfNode {
  const r = n as SdfNode & { t?: string; op?: string };
  if (!('op' in r) || r.op === undefined) {
    if (!r.t) r.t = t;
    return n;
  }
  const o = n as unknown as { ch?: SdfNode | SdfNode[]; a?: SdfNode; b?: SdfNode };
  if (Array.isArray(o.ch)) o.ch.forEach((c) => defaultTissue(c, t));
  else if (o.ch) defaultTissue(o.ch, t);
  if (o.a) defaultTissue(o.a, t);
  if (o.b) defaultTissue(o.b, t);
  return n;
}
