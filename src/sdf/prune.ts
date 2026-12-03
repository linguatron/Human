/**
 * Prune a compiled tree for a query box: removes everything that cannot influence the surface
 * inside the box (within `margin`). Returns EMPTY (no surface, value > margin everywhere),
 * FULL (no surface, value < -margin everywhere) or a smaller tree.
 */
import type { Box, CNode, COp, CPrim, M3 } from './types';
import { isCPrim } from './types';
import { boxGap, boxCenter, boxHalfDiag, m3orthoError, m3singular } from './math';
import { primDist } from './prims';
import { marked } from './geometry';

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
      // modulation are slightly non-Lipschitz, widen by 25%; frames that are not rotations
      // stretch local distances by up to σmax(m).
      const d = primDist(n, qc[0], qc[1], qc[2], true);
      const R = qr * (n.k === 'tube' ? 1.25 : 1.0) * stretch(n);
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
        const gap = boxGap(o.bb, q);
        if (gap > 0 && gap > m + o.k) return EMPTY;
        const kids: CNode[] = [];
        for (const c of o.ch) {
          const r = rec(c, m + o.k);
          if (r === FULL) return FULL;
          if (r === EMPTY) continue;
          kids.push(r);
        }
        if (!kids.length) return EMPTY;
        if (kids.length === 1) return kids[0];
        return { ...o, ch: kids };
      }
      case 'inter': {
        const kids: CNode[] = [];
        for (const c of o.ch) {
          const r = rec(c, m + o.k);
          if (r === EMPTY) return EMPTY;
          if (r === FULL) continue;
          kids.push(r);
        }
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
    }
  }
}
