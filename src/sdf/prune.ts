/**
 * Prune a compiled tree for a query box: removes everything that cannot influence the surface
 * inside the box (within `margin`). Returns EMPTY (no surface, value > margin everywhere),
 * FULL (no surface, value < -margin everywhere) or a smaller tree. Warp nodes (sdf/restMap.ts) prune
 * their P-space child for the P box containing M(q), with the margin divided by σ.
 */
import type { Box, CNode, COp, CPrim, M3 } from './types';
import { isCPrim } from './types';
import { boxGap, boxCenter, boxHalfDiag, m3orthoError, m3singular } from './math';
import { primDist } from './prims';
import { cullBound, TERM } from './bounds';
import { marked } from './geometry';
import { warpMapOf } from './restMap';
import { gridLeafLip } from './grid';

/** Lipschitz factor of a primitive's local frame (1 for rotations), cached per primitive. */
const STRETCH = new WeakMap<object, number>();
function stretch(p: CPrim): number {
  const m = (p as { m?: M3 }).m;
  if (!m) return 1;
  let s = STRETCH.get(p);
  if (s === undefined) {
    s = m3orthoError(m) > 1e-9 ? Math.max(1, m3singular(m)[1]) : 1;
    STRETCH.set(p, s);
  }
  return s;
}

/**
 * Lower bound of n's value over the box q from its static culling terms (sdf/bounds.ts): −∞ when q
 * touches a term box. Every point of q is outside all term boxes otherwise, and its distance to each
 * is at least the box gap.
 */
function boxLowerBound(n: CNode, q: Box): number {
  const t = cullBound(n);
  let lb = Infinity;
  for (let i = 0; i < t.length; i += TERM) {
    const s = t[i + 6];
    if (!(s > 0)) return -Infinity;
    const g = boxGap([t[i], t[i + 1], t[i + 2], t[i + 3], t[i + 4], t[i + 5]], q);
    if (!(g > 0)) return -Infinity;
    const v = s * g - t[i + 7];
    if (v < lb) lb = v;
  }
  return lb;
}

export const EMPTY = 'EMPTY' as const;
export const FULL = 'FULL' as const;
export type Pruned = CNode | typeof EMPTY | typeof FULL;

export function prune(n: CNode, q: Box, margin: number): Pruned {
  const qc = boxCenter(q), qr = boxHalfDiag(q);
  return rec(n, margin);

  function rec(n: CNode, m: number): Pruned {
    if (isCPrim(n)) {
      const gap = boxGap(n.bb, q);
      if (gap > 0 && gap > m) return EMPTY;
      if (n.k === 'plane') {
        const d = primDist(n, qc[0], qc[1], qc[2]);
        if (d - qr > m) return EMPTY;
        if (d + qr < -m) return FULL;
        return n;
      }
      // Lipschitz test at the box centre (conservative for ellipsoids); tubes with ring
      // modulation are slightly non-Lipschitz, widen by 25%; grids have their own certified
      // Lipschitz bound over the query box (sdf/grid.ts gridLeafLip: the per-cell map of
      // sdf/gridLip.ts, never above the leaf's global L; the segment from the centre stays in the
      // box), as meshing/cull.ts; frames that are not rotations stretch local distances by up to σmax(m).
      const d = primDist(n, qc[0], qc[1], qc[2], true);
      const L = n.k === 'tube' ? 1.25 : n.k === 'grid' ? Math.max(1, gridLeafLip(n, q[0], q[1], q[2], q[3], q[4], q[5])) : 1.0;
      const R = qr * L * stretch(n);
      if (d - R > m) return EMPTY;
      if (d + R < -m) return FULL;
      return n;
    }
    const o = n as COp;
    // a reduced label-only subtree keeps its marker (sdf/geometry.ts)
    if (o.lo) {
      const r = recOp(o, m);
      return typeof r === 'string' ? r : marked(r, o.lo);
    }
    return recOp(o, m);
  }

  function recOp(o: COp, m: number): Pruned {
    switch (o.op) {
      case 'union': {
        const k = o.k;
        const gap = boxGap(o.bb, q);
        if (gap > 0 && gap > m + k) return EMPTY;
        // A smooth union folds its children (v_i = smin(v_{i−1}, c_i)): a child pruned at margin
        // R + k changes the running value only above R, but every later child blending with it can
        // carry the change down by another k. Margins by position (as meshing/cull.ts recUnion), from
        // the last child back: R = m, child i gets R + k, and R grows by k unless child i provably
        // stays ≥ R + k over the box (pruned to EMPTY, or its static bounds, sdf/bounds.ts). Hard
        // unions: m for every child.
        const n = o.ch.length;
        const res: Pruned[] = new Array(n);
        let R = m;
        for (let j = n - 1; j >= 0; j--) {
          const c = o.ch[j];
          const r = rec(c, R + k);
          if (r === FULL) return FULL;
          res[j] = r;
          if (k > 0 && r !== EMPTY && !(boxLowerBound(c, q) >= R + k)) R += k;
        }
        const kids: CNode[] = [];
        for (const r of res) if (r !== EMPTY) kids.push(r as CNode);
        if (!kids.length) return EMPTY;
        if (kids.length === 1) return kids[0];
        return { ...o, ch: kids };
      }
      case 'inter': {
        // mirror of the union: a smooth intersection's change is carried UP by k per later child,
        // unless that child is provably ≤ −(R + k) over the box (pruned to FULL)
        const k = o.k;
        const n = o.ch.length;
        const res: Pruned[] = new Array(n);
        let R = m;
        for (let j = n - 1; j >= 0; j--) {
          const r = rec(o.ch[j], R + k);
          if (r === EMPTY) return EMPTY;
          res[j] = r;
          if (k > 0 && r !== FULL) R += k;
        }
        const kids: CNode[] = [];
        for (const r of res) if (r !== FULL) kids.push(r as CNode);
        if (!kids.length) return FULL;
        if (kids.length === 1) return kids[0];
        return { ...o, ch: kids };
      }
      case 'sub': {
        const a = rec(o.a, m + o.k);
        if (a === EMPTY) return EMPTY;
        const b = rec(o.b, m + o.k);
        if (b === FULL) return EMPTY;
        if (b === EMPTY) return a;
        if (a === FULL) return { op: 'neg', ch: b, bb: o.bb };
        return { ...o, a, b };
      }
      case 'shell': {
        const r = rec(o.ch, m + o.t);
        if (r === EMPTY || r === FULL) return EMPTY;
        return { ...o, ch: r };
      }
      case 'offset': {
        const r = rec(o.ch, m + Math.abs(o.r));
        if (r === EMPTY || r === FULL) return r;
        return { ...o, ch: r };
      }
      case 'neg': {
        const r = rec(o.ch, m);
        if (r === EMPTY) return FULL;
        if (r === FULL) return EMPTY;
        return { ...o, ch: r };
      }
      case 'disp': {
        const r = rec(o.ch, m + Math.abs(o.amp));
        if (r === EMPTY || r === FULL) return r;
        return { ...o, ch: r };
      }
      case 'warp': {
        // the child lives in P: prune it for a P box containing M(q), margin m / σ (σ·child within
        // ±m ⟺ child within ±m/σ) — sdf/restMap.ts toP
        const map = warpMapOf(o);
        const r = map.identity ? rec(o.ch, m) : prune(o.ch, map.toP(q), m / o.s);
        if (r === EMPTY || r === FULL) return r;
        return { ...o, ch: r };
      }
    }
  }
}
