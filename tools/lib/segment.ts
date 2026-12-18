/**
 * Conservative "the segment stays clear of the solid" test for compiled SDF trees, from the static
 * culling bounds the scalar evaluator itself relies on (sdf/bounds.ts: value ≥ s·gap(p, box) − e per
 * term). segClear(n, seg, T) === true PROVES evalD(n, p) > T at every point p of the segment; false
 * means "not proven" (the segment may or may not come that close).
 *
 * The CPU renderer uses it to skip the ray march of rays that provably hit nothing (the pixel is the
 * background whatever the march does), the probe kit for segment sign marches.
 */
import type { CNode, COp } from '../../src/sdf/types';
import { isCPrim } from '../../src/sdf/types';
import { cullBound, chainDrop, TERM } from '../../src/sdf/bounds';

/** Segment p(t) = o + d·t, t ∈ [t0, t1] (d need not be unit length). */
export interface Seg { o: readonly number[]; d: readonly number[]; t0: number; t1: number }

/** True if the segment misses the box [b0..b5] grown by g on every side (slab test). */
function segMissesBox(s: Seg, b: ArrayLike<number>, off: number, g: number): boolean {
  let lo = s.t0, hi = s.t1;
  for (let a = 0; a < 3; a++) {
    const mn = b[off + a] - g, mx = b[off + a + 3] + g;
    const o = s.o[a], d = s.d[a];
    if (d === 0) {
      if (o < mn || o > mx) return true;
      continue;
    }
    let ta = (mn - o) / d, tb = (mx - o) / d;
    if (ta > tb) { const t = ta; ta = tb; tb = t; }
    if (ta > lo) lo = ta;
    if (tb < hi) hi = tb;
    if (lo > hi) return true;
  }
  return false;
}

/**
 * Every term (box, slope s, offset e) proves value > T along the segment: the segment stays farther
 * than (T + e) / s from the term's box (and outside it: inside a term box there is no bound).
 */
function termsClear(t: Float64Array, s: Seg, T: number): boolean {
  for (let i = 0; i < t.length; i += TERM) {
    const sl = t[i + 6];
    if (!(sl > 0)) return false;
    const g = Math.max(0, (T + t[i + 7]) / sl);
    // a relative and an absolute guard band against rounding in the slab test
    if (!segMissesBox(s, t, i, g * (1 + 1e-9) + 1e-12)) return false;
  }
  return true;
}

/** True only if evalD(n, p) > T for every point p of the segment (see the module doc). */
export function segClear(n: CNode, s: Seg, T: number): boolean {
  if (termsClear(cullBound(n), s, T)) return true;
  if (isCPrim(n)) return false;
  const o = n as COp;
  switch (o.op) {
    case 'union': {
      // a chain of smooth mins drops at most chainDrop(n)·k below its smallest child
      const t = o.k > 0 ? T + chainDrop(o.ch.length) * o.k : T;
      for (const c of o.ch) if (!segClear(c, s, t)) return false;
      return true;
    }
    case 'inter': // (smooth) max ≥ every child
      for (const c of o.ch) if (segClear(c, s, T)) return true;
      return false;
    case 'sub': return segClear(o.a, s, T); // (smooth) max(a, −b) ≥ a
    case 'offset': return segClear(o.ch, s, T + o.r);
    case 'shell': return segClear(o.ch, s, T + o.t); // child > T + t > 0 ⇒ |child| − t > T
    case 'disp': return segClear(o.ch, s, Math.max(T, Math.abs(o.amp) * 4 + 1e-9)); // undisplaced there
    case 'neg': return false;
    // the segment is a curve in the child's space (P): only the warp's own terms (above) can prove it
    case 'warp': return false;
  }
}
