/**
 * evalD (sdf/evalScalar.ts) for points FAR from the surface: the same operations in the same order
 * (same primitives, smooth min / max, subtraction test, displacement rule), only the culling bounds
 * are tighter far away.
 *
 * evalD skips a union child when its static lower bound (sdf/bounds.ts: slope · box gap − e) proves
 * it cannot change the result. Those slopes are small for elongated ellipsoids (≈ 0.2–0.6), so 2–4 m
 * from the body (the first steps of every ray of a CPU render) the bounds are a fraction of the true
 * distances and the branch and bound opens nearly every leaf (~200 µs per layer of the full anatomy).
 * Here every node also carries a bounding SPHERE bound of slope 1:
 *
 *    value ≥ s · (|p − c| − R) − e      for p outside the sphere (c, R)
 *
 * (primitives: exact distances ≥ the distance to their box's circumsphere; ellipsoids: primDist()
 * returns ≥ |p − c| − rmax outside; frames that are not rotations: s = σmin as in bounds.ts; unions:
 * the sphere around the children's, e + the smooth chain drop; intersections: the tightest child's;
 * subtractions: the minuend's; offset / shell / displacement: e + r / t / |amp|; complements: none;
 * warps: from their own static terms, whose boxes lie in their S box).
 * A child is skipped when max(static bound, sphere bound) proves it irrelevant — exactly evalD's rule.
 *
 * Results equal evalD's up to rounding, not bitwise: hard unions are bitwise the same (a minimum does
 * not depend on which provably larger children were evaluated), smooth unions differ in the last bits
 * when evalD evaluates a child evalFar skips (smin(a, b, k) with b ≥ a + k returns b + (a − b), within
 * an ulp of a). Measured on the full anatomy: 254 of 17 675 values differ (relative ≤ 3.9e-14), 224
 * of 2 525 minFar minima (≤ 1.1e-16 m). tools/render.ts --verify counts every difference.
 */
import type { CNode, COp, CPrim } from '../../src/sdf/types';
import { isCPrim } from '../../src/sdf/types';
import { primDist, dispValue } from '../../src/sdf/prims';
import { lowerBound, atLeast, cullBound, chainDrop, TERM } from '../../src/sdf/bounds';
import { warpMapOf } from '../../src/sdf/restMap';
import { smin, smax, BELOW_SLACK } from '../../src/sdf/evalScalar';

/** Sphere bound of a node: [cx, cy, cz, R, s, e] (R = Infinity: none). */
type SB = Float64Array;
const NONE_SB: SB = Float64Array.of(0, 0, 0, Infinity, 0, 0);
const SBS = new WeakMap<object, SB>();

function sb(n: CNode): SB {
  let r = SBS.get(n);
  if (r) return r;
  r = compute(n);
  SBS.set(n, r);
  return r;
}

function boxSphere(b: ArrayLike<number>, s: number): SB {
  if (!(b[3] - b[0] < 1e6 && b[4] - b[1] < 1e6 && b[5] - b[2] < 1e6) || !(s > 0)) return NONE_SB;
  const cx = (b[0] + b[3]) / 2, cy = (b[1] + b[4]) / 2, cz = (b[2] + b[5]) / 2;
  const R = 0.5 * Math.hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]);
  return Float64Array.of(cx, cy, cz, R * (1 + 1e-9) + 1e-12, s, 0);
}

function compute(n: CNode): SB {
  if (isCPrim(n)) {
    const p = n as CPrim;
    if (p.k === 'plane') return NONE_SB;
    if (p.k === 'ellipsoid') {
      // primDist returns max(iq, |p − c| − rmax) outside the ellipsoid (compile() makes m a rotation)
      const rmax = Math.max(p.r[0], p.r[1], p.r[2]);
      return Float64Array.of(p.c[0], p.c[1], p.c[2], rmax * (1 + 1e-9) + 1e-12, 1, 0);
    }
    // exact distances (× σmin of a frame that is not a rotation: bounds.ts's slope) ≥ the distance to
    // the circumsphere of the primitive's box; sampled grids (src/sdf/grid.ts) are ≥ the distance to
    // their box by construction, so the same sphere bound holds for them
    const t = cullBound(p);
    return boxSphere(p.bb, t[6]);
  }
  const o = n as COp;
  switch (o.op) {
    case 'union': {
      const S = o.ch.map(sb);
      let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      let s = 1, e = -Infinity;
      for (const c of S) {
        if (!(c[3] < Infinity)) return NONE_SB;
        for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], c[a] - c[3]); hi[a] = Math.max(hi[a], c[a] + c[3]); }
        s = Math.min(s, c[4]); e = Math.max(e, c[5]);
      }
      if (!(s > 0)) return NONE_SB;
      const cx = (lo[0] + hi[0]) / 2, cy = (lo[1] + hi[1]) / 2, cz = (lo[2] + hi[2]) / 2;
      let R = 0;
      for (const c of S) R = Math.max(R, Math.hypot(c[0] - cx, c[1] - cy, c[2] - cz) + c[3]);
      const drop = o.k > 0 ? chainDrop(o.ch.length) * o.k : 0;
      return Float64Array.of(cx, cy, cz, R * (1 + 1e-9) + 1e-12, s, e + drop);
    }
    case 'inter': {
      // (smooth) max ≥ every child: the tightest child's bound
      let best = NONE_SB;
      for (const c of o.ch) { const b = sb(c); if (b[3] < best[3]) best = b; }
      return best;
    }
    case 'sub': return sb(o.a);
    case 'offset': return shiftE(sb(o.ch), o.r);
    case 'shell': return shiftE(sb(o.ch), o.t);
    case 'disp': return shiftE(sb(o.ch), Math.abs(o.amp)); // |f| ≤ 1 for every displacement function
    case 'neg': return NONE_SB;
    case 'warp': {
      // the child's sphere is in P: use the warp's own static terms (src/sdf/bounds.ts) — outside the
      // box U around their boxes B_i, value ≥ min s_i·dist(p, B_i) − e_i ≥ (min s)·dist(p, U) − (max e)
      const t = cullBound(o);
      let s = Infinity, e = -Infinity;
      const U = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
      for (let i = 0; i < t.length; i += TERM) {
        s = Math.min(s, t[i + 6]); e = Math.max(e, t[i + 7]);
        for (let a = 0; a < 3; a++) { U[a] = Math.min(U[a], t[i + a]); U[a + 3] = Math.max(U[a + 3], t[i + a + 3]); }
      }
      const b = boxSphere(U, s);
      return b[3] < Infinity && Number.isFinite(e) ? shiftE(b, e) : NONE_SB;
    }
  }
}

function shiftE(b: SB, de: number): SB {
  if (!(b[3] < Infinity)) return NONE_SB;
  return Float64Array.of(b[0], b[1], b[2], b[3], b[4], b[5] + de);
}

/** Lower bound of n's value at (x, y, z): the better of the static (bounds.ts) and sphere bounds. */
export function lowerBoundFar(n: CNode, x: number, y: number, z: number): number {
  const lb = lowerBound(n, x, y, z);
  const b = sb(n);
  const R = b[3];
  if (!(R < Infinity)) return lb;
  const dx = x - b[0], dy = y - b[1], dz = z - b[2];
  const d = Math.sqrt(dx * dx + dy * dy + dz * dz) - R;
  if (!(d > 0)) return lb;
  const v = b[4] * d - b[5];
  return v > lb ? v : lb;
}

const MAX_FAN = 16;
const lbPool: Float64Array[] = [];
let lbTop = 0;

/** evalD with the tighter far-field culling (see the module doc). */
export function evalFar(n: CNode, x: number, y: number, z: number): number {
  if (isCPrim(n)) return primDist(n, x, y, z);
  switch (n.op) {
    case 'union': {
      const k = n.k, ch = n.ch;
      if (k === 0 && ch.length > 2 && ch.length <= MAX_FAN) return hardUnion(ch, x, y, z);
      let best = evalFar(ch[0], x, y, z);
      for (let i = 1; i < ch.length; i++) {
        const c = ch[i];
        if (lowerBoundFar(c, x, y, z) - best >= k) continue;
        const d = evalFar(c, x, y, z);
        if (k > 0) best = smin(best, d, k);
        else if (d < best) best = d;
      }
      return best;
    }
    case 'inter': {
      const k = n.k, ch = n.ch;
      let best = evalFar(ch[0], x, y, z);
      for (let i = 1; i < ch.length; i++) {
        const d = evalFar(ch[i], x, y, z);
        if (k > 0) best = smax(best, d, k);
        else if (d > best) best = d;
      }
      return best;
    }
    case 'sub': {
      const a = evalFar(n.a, x, y, z);
      const b0 = n.b;
      if (atLeast(b0, x, y, z, n.k - a)) return a;
      const b = -evalFar(b0, x, y, z);
      return n.k > 0 ? smax(a, b, n.k) : Math.max(a, b);
    }
    case 'shell': return Math.abs(evalFar(n.ch, x, y, z)) - n.t;
    case 'offset': return evalFar(n.ch, x, y, z) - n.r;
    case 'neg': return -evalFar(n.ch, x, y, z);
    case 'disp': {
      const d = evalFar(n.ch, x, y, z);
      if (Math.abs(d) > Math.abs(n.amp) * 4 + 1e-9) return d;
      return d - n.amp * dispValue(n.fn, x, y, z, n.freq, n.axis[0], n.axis[1], n.axis[2], n.seed, d, n.amp);
    }
    case 'warp': {
      // σ·child(M(x)), as evalD (src/sdf/restMap.ts)
      const m = warpMapOf(n);
      m.apply(x, y, z, WP, 0);
      const px = WP[0], py = WP[1], pz = WP[2];
      return m.scale(x, y, z, evalFar(n.ch, px, py, pz), n.s);
    }
  }
}

/** Scratch for M(x). */
const WP = new Float64Array(3);

/** Hard union: children nearest-first by their bound, stop when the next bound cannot beat the minimum. */
function hardUnion(ch: CNode[], x: number, y: number, z: number): number {
  const n = ch.length;
  const lb = lbPool[lbTop] ?? (lbPool[lbTop] = new Float64Array(MAX_FAN));
  lbTop++;
  for (let i = 0; i < n; i++) lb[i] = lowerBoundFar(ch[i], x, y, z);
  let best = Infinity;
  for (;;) {
    let j = -1, m = Infinity;
    for (let i = 0; i < n; i++) if (lb[i] < m) { m = lb[i]; j = i; }
    if (j < 0 || m >= best) break;
    lb[j] = Infinity;
    const d = evalFar(ch[j], x, y, z);
    if (d < best) best = d;
  }
  lbTop--;
  return best;
}

/**
 * evalBelow (sdf/evalScalar.ts) with the far-field bounds: evalFar(n) where it is below `cap`, and
 * otherwise some value ≥ cap. The same structure as evalBelow (callers pass cap = v + BELOW_SLACK).
 */
export function evalFarBelow(n: CNode, x: number, y: number, z: number, cap: number): number {
  if (!(cap < Infinity)) return evalFar(n, x, y, z);
  const lb = lowerBoundFar(n, x, y, z);
  if (lb >= cap) return lb;
  if (isCPrim(n)) return primDist(n, x, y, z);
  switch (n.op) {
    case 'union': {
      const k = n.k, ch = n.ch;
      if (k > 0) return evalFar(n, x, y, z);
      if (ch.length <= MAX_FAN) return hardUnionBelow(ch, x, y, z, cap);
      let best = cap;
      for (let i = 0; i < ch.length; i++) {
        const c = ch[i];
        if (lowerBoundFar(c, x, y, z) >= best) continue;
        const d = evalFarBelow(c, x, y, z, best + BELOW_SLACK);
        if (d < best) best = d;
      }
      return best;
    }
    case 'inter': {
      const k = n.k, ch = n.ch;
      let best = evalFarBelow(ch[0], x, y, z, cap);
      if (best >= cap) return best;
      for (let i = 1; i < ch.length; i++) {
        const d = evalFarBelow(ch[i], x, y, z, cap);
        if (d >= cap) return d;
        if (k > 0) best = smax(best, d, k);
        else if (d > best) best = d;
      }
      return best;
    }
    case 'sub': {
      const a = evalFarBelow(n.a, x, y, z, cap);
      if (a >= cap) return a;
      const b0 = n.b;
      if (atLeast(b0, x, y, z, n.k - a)) return a;
      const b = -evalFar(b0, x, y, z);
      return n.k > 0 ? smax(a, b, n.k) : Math.max(a, b);
    }
    default: return evalFar(n, x, y, z);
  }
}

function hardUnionBelow(ch: CNode[], x: number, y: number, z: number, cap: number): number {
  const n = ch.length;
  const lb = lbPool[lbTop] ?? (lbPool[lbTop] = new Float64Array(MAX_FAN));
  lbTop++;
  for (let i = 0; i < n; i++) lb[i] = lowerBoundFar(ch[i], x, y, z);
  let best = cap;
  for (;;) {
    let j = -1, m = Infinity;
    for (let i = 0; i < n; i++) if (lb[i] < m) { m = lb[i]; j = i; }
    if (j < 0 || m >= best) break;
    lb[j] = Infinity;
    const d = evalFarBelow(ch[j], x, y, z, best + BELOW_SLACK);
    if (d < best) best = d;
  }
  lbTop--;
  return best;
}

/**
 * min over the trees of evalD(tree, p), as the renderer's scene distance computes it: the first tree
 * exactly, the others only below the running minimum (evalFarBelow).
 */
export function minFar(trees: readonly CNode[], x: number, y: number, z: number): number {
  let best = Infinity;
  for (const t of trees) {
    const v = best === Infinity ? evalFar(t, x, y, z) : evalFarBelow(t, x, y, z, best + BELOW_SLACK);
    if (v < best) best = v;
  }
  return best;
}
