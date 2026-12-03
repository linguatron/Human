/**
 * Interval culling of a compiled SDF tree for a query box — the mesher's replacement for
 * sdf/prune.ts. Same contract (EMPTY / FULL / smaller tree; values with |d| < margin unchanged,
 * signs unchanged everywhere in the box), but far more aggressive on real anatomy:
 *
 *  1. Every subtree gets a value interval [lo, hi] over the box: leaves from their Lipschitz bound
 *     around the box centre (plus the bounding-box gap), operators by monotone interval arithmetic
 *     (smooth min / max are non-decreasing in both arguments, so they map interval ends exactly).
 *  2. Dominance (exact everywhere in the box): a union child that is ≥ the running union + k over the
 *     whole box contributes nothing (the polynomial smooth min returns the running value exactly),
 *     one that is ≤ running − k replaces everything before it; dually for intersections and
 *     subtractions. Unlike margin pruning this does not accumulate blend radii down the tree — nested
 *     smooth unions (the body hull nests 8 levels with k up to 24 mm, i.e. ~10 cm of margin) no
 *     longer keep every leaf within 10 cm of the box.
 *  3. Margin pruning as in prune(): subtrees provably beyond ±margin (accumulating k / t / r / amp)
 *     become EMPTY / FULL. In an n-ary smooth union the margin also grows by k per later child that
 *     may blend near the box (the fold is a chain of nested binary unions, see recUnion).
 *
 * It also understands the thin-wall `sub` extension used by the mesher (see evalDist.ts): T, the
 * optional skin field `h`, and `bFull` (the carved field is −∞ over the box).
 *
 * Ellipsoids are approximate distances: f = k0(k0−1)/k1 with k0 = |p/r|. Since k0/k1 ∈ [rmin, rmax],
 * f lies between (k0−1)·rmin and (k0−1)·rmax, and k0 is (1/rmin)-Lipschitz — that gives their
 * interval. Outside its bounding box f ≥ gap·rmin/rmax. Other primitives are exact distances
 * (Lipschitz 1, f ≥ gap); ring-modulated / tapered tubes get their own Lipschitz bound.
 */
import type { Box, CNode, COp, CPrim } from '../sdf/types';
import { isCPrim } from '../sdf/types';
import { primDist } from '../sdf/prims';
import { EMPTY, FULL, type Pruned } from '../sdf/prune';
import { marked } from '../sdf/geometry';

export { EMPTY, FULL, type Pruned };

/** `sub` node as used by the mesher's thickened trees (fields ignored by sdf/* evaluators). */
export type XSub = Extract<CNode, { op: 'sub' }> & {
  /** Minimum wall thickness (see evalDist.ts for the exact formula). */
  T?: number;
  /** Skin field (body hull): outward growth is clipped by it (see evalDist.ts). */
  h?: CNode;
  /** Outward growth only (partly open hollowings): the cavity b is kept exact everywhere. */
  out?: boolean;
  /** h is −∞ over the box (deep inside the body; `out` mode only). */
  hFull?: boolean;
  /** Outward growth stays this far below h's surface (inner layers must not reach the skin). */
  hc?: number;
  /** b is below −margin everywhere in the box (treated as −∞, not evaluated). */
  bFull?: boolean;
};

/**
 * Static bound per node: outside its bounding box, value ≥ lam · gap − e (lam = 0: no bound).
 * Lets far BVH groups be rejected without visiting their leaves.
 */
interface Info {
  lam: number;
  e: number;
  /** Primitives: Lipschitz constant of the evaluated distance (ellipsoids: unused). */
  L: number;
}

const INFO = new WeakMap<object, Info>();

function tubeLipschitz(p: Extract<CPrim, { k: 'tube' }>): number {
  const amp = Math.abs(p.ringAmp ?? 0), per = p.ringPeriod ?? 1;
  let slope = 0, rmax = 0;
  for (let i = 0; i < p.pts.length - 1; i++) {
    const a = p.pts[i], b = p.pts[i + 1];
    const l = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    if (l > 1e-12) slope = Math.max(slope, Math.abs(p.r[i + 1] - p.r[i]) / l);
    rmax = Math.max(rmax, p.r[i], p.r[i + 1]);
  }
  // d = |q| − r(h)·(1 + amp·ring(s/per)): |∇|q|| ≤ 1, |∇r| ≤ slope, |∇s| ≤ 1, |ring'| ≤ π
  return 1 + slope * (1 + amp) + (amp > 0 ? (rmax * amp * Math.PI) / per : 0);
}

function info(n: CNode): Info {
  let f = INFO.get(n);
  if (f) return f;
  if (isCPrim(n)) {
    if (n.k === 'ellipsoid') f = { lam: Math.min(n.r[0], n.r[1], n.r[2]) / Math.max(n.r[0], n.r[1], n.r[2]), e: 0, L: 1 };
    else if (n.k === 'tube') f = { lam: 1, e: 0, L: tubeLipschitz(n) };
    else f = { lam: 1, e: 0, L: 1 };
  } else {
    const o = n as COp;
    switch (o.op) {
      case 'union': {
        let lam = 1, e = 0;
        for (const c of o.ch) {
          const ci = info(c);
          lam = Math.min(lam, ci.lam);
          e = Math.max(e, ci.e);
        }
        f = { lam, e: e + (1 - lam) * o.k * 0.25, L: 1 };
        break;
      }
      case 'sub': {
        // thickened subtractions that grow outwards reach up to T beyond a (see evalDist.ts)
        const x = o as XSub, ai = info(o.a);
        f = x.T && (x.h || x.out) ? { lam: ai.lam, e: ai.e + x.T, L: 1 } : ai;
        break;
      }
      case 'offset': {
        const ci = info(o.ch);
        f = { lam: ci.lam, e: ci.e + (1 - ci.lam) * Math.max(o.r, 0), L: 1 };
        break;
      }
      case 'shell': {
        const ci = info(o.ch);
        f = { lam: ci.lam, e: ci.e + (1 - ci.lam) * o.t, L: 1 };
        break;
      }
      case 'disp': {
        const ci = info(o.ch);
        f = { lam: ci.lam, e: ci.e + (1 - ci.lam) * Math.abs(o.amp), L: 1 };
        break;
      }
      default: f = { lam: 0, e: 0, L: 1 }; // inter, neg: no bounding-box bound
    }
  }
  INFO.set(n, f);
  return f;
}

/** Polynomial smooth min / max exactly as the evaluators compute them (k > 0). */
function smin(a: number, b: number, k: number): number {
  let h = 0.5 + (0.5 * (b - a)) / k;
  h = h < 0 ? 0 : h > 1 ? 1 : h;
  return b + (a - b) * h - k * h * (1 - h);
}
function smax(a: number, b: number, k: number): number {
  let h = 0.5 - (0.5 * (b - a)) / k;
  h = h < 0 ? 0 : h > 1 ? 1 : h;
  return b + (a - b) * h + k * h * (1 - h);
}
const umin = (a: number, b: number, k: number): number => (k > 0 ? smin(a, b, k) : a < b ? a : b);
const umax = (a: number, b: number, k: number): number => (k > 0 ? smax(a, b, k) : a > b ? a : b);

// ── query state (module-level to avoid closures / allocations in the hot recursion) ──
let qx0 = 0, qy0 = 0, qz0 = 0, qx1 = 0, qy1 = 0, qz1 = 0;
let cx = 0, cy = 0, cz = 0, qr = 0;
/** Interval of the last rec() result. */
let LO = 0, HI = 0;

// scratch stacks for union / inter children (one set per recursion depth, reused)
const kidStack: CNode[][] = [];
const loStack: number[][] = [];
const hiStack: number[][] = [];

function ensureDepth(depth: number): void {
  while (kidStack.length <= depth) {
    kidStack.push([]);
    loStack.push([]);
    hiStack.push([]);
  }
}

function gapTo(bb: Box): number {
  const dx = Math.max(bb[0] - qx1, qx0 - bb[3], 0);
  const dy = Math.max(bb[1] - qy1, qy0 - bb[4], 0);
  const dz = Math.max(bb[2] - qz1, qz0 - bb[5], 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/**
 * Cheap lower bound of a node's value over the box from its bounding box alone (−∞ when unknown):
 * lets far children be skipped without evaluating anything.
 */
function quickLo(n: CNode): number {
  const g = gapTo(n.bb);
  if (!(g > 0)) return -Infinity;
  if (isCPrim(n)) {
    if (n.k !== 'ellipsoid') return g;
    const r = n.r;
    return (g * Math.min(r[0], r[1], r[2])) / Math.max(r[0], r[1], r[2]);
  }
  const f = info(n);
  return f.lam > 0 ? f.lam * g - f.e : -Infinity;
}

/** Value interval of a primitive over the box (`g` = gap to its bounding box). */
function primBounds(p: CPrim, g: number): void {
  if (p.k === 'ellipsoid') {
    let dx = cx - p.c[0], dy = cy - p.c[1], dz = cz - p.c[2];
    const m = p.m;
    if (m) {
      const lx = m[0] * dx + m[1] * dy + m[2] * dz;
      const ly = m[3] * dx + m[4] * dy + m[5] * dz;
      const lz = m[6] * dx + m[7] * dy + m[8] * dz;
      dx = lx; dy = ly; dz = lz;
    }
    const rx = p.r[0], ry = p.r[1], rz = p.r[2];
    const rmin = Math.min(rx, ry, rz), rmax = Math.max(rx, ry, rz);
    const ax = dx / rx, ay = dy / ry, az = dz / rz;
    const k0 = Math.sqrt(ax * ax + ay * ay + az * az);
    const dk = qr / rmin;
    const klo = Math.max(0, k0 - dk), khi = k0 + dk;
    let lo = klo >= 1 ? (klo - 1) * rmin : (klo - 1) * rmax;
    HI = khi >= 1 ? (khi - 1) * rmax : (khi - 1) * rmin;
    if (g > 0) lo = Math.max(lo, (g * rmin) / rmax);
    LO = lo;
    return;
  }
  const d = primDist(p, cx, cy, cz);
  if (p.k === 'plane') {
    LO = d - qr;
    HI = d + qr;
    return;
  }
  const R = p.k === 'tube' ? qr * info(p).L : qr;
  // a positive bounding-box gap is a lower bound of an exact distance; 0 (overlap) says nothing
  LO = g > 0 && g > d - R ? g : d - R;
  HI = d + R;
}

function rec(n: CNode, M: number, depth: number): Pruned {
  if (isCPrim(n)) {
    const g = gapTo(n.bb);
    if (g > M && n.k !== 'ellipsoid') {
      LO = g;
      HI = Infinity;
      return EMPTY;
    }
    primBounds(n, g);
    if (LO > M) return EMPTY;
    if (HI < -M) return FULL;
    return n;
  }
  const o = n as COp;
  if (o.lo) {
    // a reduced label-only subtree keeps its marker (sdf/geometry.ts); the mesher culls trees that
    // were stripped before (geometryOnly / materialTree), so this only serves other callers
    const r = recOp(o, M, depth);
    return typeof r === 'string' ? r : marked(r, o.lo);
  }
  return recOp(o, M, depth);
}

function recOp(o: COp, M: number, depth: number): Pruned {
  switch (o.op) {
    case 'union': return recUnion(o, M, depth);
    case 'inter': return recInter(o, M, depth);
    case 'sub': return recSub(o as XSub, M, depth);
    case 'shell': {
      const r = rec(o.ch, M + o.t, depth + 1);
      if (r === EMPTY || r === FULL) {
        LO = M;
        HI = Infinity;
        return EMPTY;
      }
      const lo = LO, hi = HI;
      if (lo >= 0) { LO = lo - o.t; HI = hi - o.t; }
      else if (hi <= 0) { LO = -hi - o.t; HI = -lo - o.t; }
      else { LO = -o.t; HI = Math.max(-lo, hi) - o.t; }
      if (LO > M) return EMPTY;
      if (HI < -M) return FULL;
      return r === o.ch ? o : { ...o, ch: r };
    }
    case 'offset': {
      const r = rec(o.ch, M + Math.abs(o.r), depth + 1);
      LO -= o.r;
      HI -= o.r;
      if (r === EMPTY || r === FULL) return r;
      if (LO > M) return EMPTY;
      if (HI < -M) return FULL;
      return r === o.ch ? o : { ...o, ch: r };
    }
    case 'neg': {
      const r = rec(o.ch, M, depth + 1);
      const lo = LO;
      LO = -HI;
      HI = -lo;
      if (r === EMPTY) return FULL;
      if (r === FULL) return EMPTY;
      return r === o.ch ? o : { ...o, ch: r };
    }
    case 'disp': {
      const amp = Math.abs(o.amp);
      const r = rec(o.ch, M + amp, depth + 1);
      LO -= amp;
      HI += amp;
      if (r === EMPTY || r === FULL) return r;
      if (LO > M) return EMPTY;
      if (HI < -M) return FULL;
      return r === o.ch ? o : { ...o, ch: r };
    }
  }
}

function sameKids(a: CNode[], b: CNode[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function recUnion(o: Extract<COp, { op: 'union' }>, M: number, depth: number): Pruned {
  const k = o.k;
  const g = gapTo(o.bb);
  if (g > 0) {
    const f = info(o);
    if (f.lam > 0) {
      const lb = f.lam * g - f.e;
      if (lb > M) {
        LO = lb;
        HI = Infinity;
        return EMPTY;
      }
    }
  }
  if (depth >= kidStack.length) ensureDepth(depth);
  const kids = kidStack[depth], los = loStack[depth], his = hiStack[depth];
  kids.length = 0; los.length = 0; his.length = 0;
  const Mc = M + k;
  let rlo = 0, rhi = 0, emptyLo = Infinity;
  if (k > 0) {
    // smooth union: sequential fold v_i = smin(v_{i−1}, c_i), exact identities when a child is
    // ≥ running + k (no effect) or ≤ running − k (replaces the running value).
    //
    // Margins by position. A child culled or dropped at margin m changes the running value only
    // where that value is ≥ m − k, but every LATER child that blends with such a value
    // (|v − c_j| < k) can carry the change down by up to k: the fold is a chain of nested binary
    // unions. So R_i = the level below which the running value after child i must be exact
    // (R_last = M), and R_{i−1} = R_i + k unless child i provably stays ≥ R_i + k over the box
    // (then smin(v, c_i) ≥ R_i wherever v ≥ R_i: the change stays above R_i). Child i gets margin
    // R_i + k — M + k for the last child and for children followed only by far ones, as for a
    // binary union. (The same M + k for every child let a far first child of the head's
    // k ≈ 2 cm unions move the surface by up to 0.4 mm: stair seams on the cheek and eyelid.)
    const ch = o.ch, n = ch.length;
    // scratch per depth: los = quick lower bound, his = margin of each child
    let R = M;
    for (let j = n - 1; j >= 0; j--) {
      const ql = quickLo(ch[j]);
      los[j] = ql;
      his[j] = R + k;
      if (!(ql >= R + k)) R += k;
    }
    for (let i = 0; i < n; i++) {
      const c = ch[i];
      const ql = los[i], Mi = his[i];
      if (ql > Mi || (kids.length && ql >= rhi + k)) continue;
      const r = rec(c, Mi, depth + 1);
      if (r === FULL) { LO = -Infinity; HI = -M; return FULL; }
      if (r === EMPTY) { if (LO < emptyLo) emptyLo = LO; continue; }
      if (!kids.length) { kids.push(r); rlo = LO; rhi = HI; continue; }
      if (LO >= rhi + k) continue;
      if (HI <= rlo - k) { kids.length = 0; kids.push(r); rlo = LO; rhi = HI; continue; }
      kids.push(r);
      rlo = smin(rlo, LO, k);
      rhi = smin(rhi, HI, k);
    }
  } else {
    // hard union: min is associative — drop every child that is ≥ the best upper bound
    let best = -1, bestHi = Infinity;
    for (const c of o.ch) {
      const ql = quickLo(c);
      if (ql > Mc || ql >= bestHi) continue;
      const r = rec(c, Mc, depth + 1);
      if (r === FULL) { LO = -Infinity; HI = -M; return FULL; }
      if (r === EMPTY) { if (LO < emptyLo) emptyLo = LO; continue; }
      if (LO >= bestHi) continue;
      kids.push(r); los.push(LO); his.push(HI);
      if (HI < bestHi) { bestHi = HI; best = kids.length - 1; }
    }
    if (kids.length > 1) {
      let w = 0;
      rlo = Infinity;
      for (let i = 0; i < kids.length; i++) {
        if (i !== best && los[i] >= bestHi) continue;
        if (los[i] < rlo) rlo = los[i];
        kids[w++] = kids[i];
      }
      kids.length = w;
    } else if (kids.length === 1) {
      rlo = los[0];
    }
    rhi = bestHi;
  }
  if (!kids.length) {
    LO = emptyLo;
    HI = Infinity;
    return EMPTY;
  }
  LO = rlo;
  HI = rhi;
  if (rlo > M) return EMPTY;
  if (rhi < -M) return FULL;
  if (kids.length === 1) return kids[0];
  if (sameKids(kids, o.ch)) return o;
  return { ...o, ch: kids.slice() };
}

function recInter(o: Extract<COp, { op: 'inter' }>, M: number, depth: number): Pruned {
  const k = o.k;
  if (depth >= kidStack.length) ensureDepth(depth);
  const kids = kidStack[depth], los = loStack[depth], his = hiStack[depth];
  kids.length = 0; los.length = 0; his.length = 0;
  const Mc = M + k;
  let rlo = 0, rhi = 0;
  if (k > 0) {
    for (const c of o.ch) {
      const r = rec(c, Mc, depth + 1);
      if (r === EMPTY) { HI = Infinity; return EMPTY; }
      if (r === FULL) continue;
      if (!kids.length) { kids.push(r); rlo = LO; rhi = HI; continue; }
      if (HI <= rlo - k) continue;
      if (LO >= rhi + k) { kids.length = 0; kids.push(r); rlo = LO; rhi = HI; continue; }
      kids.push(r);
      rlo = smax(rlo, LO, k);
      rhi = smax(rhi, HI, k);
    }
  } else {
    let best = -1, bestLo = -Infinity;
    for (const c of o.ch) {
      const r = rec(c, Mc, depth + 1);
      if (r === EMPTY) { HI = Infinity; return EMPTY; }
      if (r === FULL) continue;
      if (HI <= bestLo) continue;
      kids.push(r); los.push(LO); his.push(HI);
      if (LO > bestLo) { bestLo = LO; best = kids.length - 1; }
    }
    if (kids.length > 1) {
      let w = 0;
      rhi = -Infinity;
      for (let i = 0; i < kids.length; i++) {
        if (i !== best && his[i] <= bestLo) continue;
        if (his[i] > rhi) rhi = his[i];
        kids[w++] = kids[i];
      }
      kids.length = w;
    } else if (kids.length === 1) {
      rhi = his[0];
    }
    rlo = bestLo;
  }
  if (!kids.length) {
    LO = -Infinity;
    HI = -M;
    return FULL;
  }
  LO = rlo;
  HI = rhi;
  if (rlo > M) return EMPTY;
  if (rhi < -M) return FULL;
  if (kids.length === 1) return kids[0];
  if (sameKids(kids, o.ch)) return o;
  return { ...o, ch: kids.slice() };
}

function recSub(o: XSub, M: number, depth: number): Pruned {
  const k = o.k;
  const T = o.T ?? 0;
  const Mc = M + k;
  // a feeds −a − T inside thickened subtractions: keep it exact T deeper
  const ra = rec(o.a, Mc + T, depth + 1);
  const alo = LO, ahi = HI;
  if (ra === EMPTY) return EMPTY;
  if (T > 0) return o.out ? recThickOut(o, ra, alo, ahi, M, depth) : recThickSub(o, ra, alo, ahi, M, depth);
  const rb = o.bFull ? FULL : rec(o.b, Mc, depth + 1);
  if (rb === FULL) {
    LO = M;
    HI = Infinity;
    return EMPTY;
  }
  if (rb === EMPTY) {
    LO = alo;
    HI = ahi;
    return ra;
  }
  const blo = LO, bhi = HI;
  if (ra === FULL) {
    LO = -bhi;
    HI = -blo;
    return { op: 'neg', ch: rb, bb: o.bb };
  }
  // dominance: −b ≤ a − k everywhere ⇒ result = a; a ≤ −b − k everywhere ⇒ result = −b
  if (alo + blo >= k) {
    LO = alo;
    HI = ahi;
    return ra;
  }
  if (ahi + bhi <= -k) {
    LO = -bhi;
    HI = -blo;
    return { op: 'neg', ch: rb, bb: o.bb };
  }
  LO = umax(alo, -bhi, k);
  HI = umax(ahi, -blo, k);
  if (LO > M) return EMPTY;
  if (HI < -M) return FULL;
  if (ra === o.a && rb === o.b) return o;
  return { ...o, a: ra, b: rb };
}

/**
 * Thickened subtraction (see evalDist.ts): d = max(A, −B) (smooth k), B = max(b, X),
 * without h: A = a, X = a + T; with h: X = min(a + T, −h − T), A = min(a, G),
 * G = max(b − T, a − T, h, −h − T).
 */
function recThickSub(o: XSub, ra: CNode | typeof FULL, alo: number, ahi: number, M: number, depth: number): Pruned {
  const k = o.k, T = o.T!, Mc = M + k;
  if (ra === FULL) {
    // a < −(M + k + T): X < −(M + k) and A ≤ a, so wherever the result is within the margin it is −b
    if (o.bFull) {
      LO = M; HI = Infinity;
      return EMPTY;
    }
    const rb = rec(o.b, Mc, depth + 1);
    if (rb === FULL) { LO = M; HI = Infinity; return EMPTY; }
    if (rb === EMPTY) { LO = -Infinity; HI = -M; return FULL; }
    const blo = LO, bhi = HI;
    LO = -bhi;
    HI = -blo;
    return { op: 'neg', ch: rb, bb: o.bb };
  }
  // h: EMPTY (far outside the hull) ⇒ X < −(M + k) and G > M + k: a plain subtraction;
  //    FULL (deep inside) ⇒ X = a + T and G > M + k: inward growth only
  const hc = o.hc ?? 0;
  let rh: CNode | null = null, hlo = 0, hhi = 0;
  let plain = false;
  if (o.h) {
    const r = rec(o.h, Mc + T + hc, depth + 1);
    if (r === EMPTY) plain = true;
    else if (r !== FULL) { rh = r; hlo = LO; hhi = HI; }
  }
  // b (growth needs it exact T further out)
  let rb: Pruned = FULL;
  let blo = -Infinity, bhi = -Mc - T;
  if (!o.bFull) {
    rb = rec(o.b, rh ? Mc + T : Mc, depth + 1);
    if (rb === EMPTY) {
      // nothing carved and no lumen within reach of growth: result = a
      LO = alo; HI = ahi;
      return ra;
    }
    if (rb !== FULL) { blo = LO; bhi = HI; }
  }
  // X bounds
  let xlo = alo + T, xhi = ahi + T;
  if (rh) {
    xlo = Math.min(xlo, -hhi - T);
    xhi = Math.min(xhi, -hlo - T);
  }
  if (plain || (!rh && rb !== FULL && xhi <= blo)) {
    // B = b where it matters and no growth: the plain subtraction a − b
    if (rb === FULL) { LO = M; HI = Infinity; return EMPTY; }
    if (alo + blo >= k) { LO = alo; HI = ahi; return ra; }
    LO = umax(alo, -bhi, k);
    HI = umax(ahi, -blo, k);
    if (LO > M) return EMPTY;
    if (HI < -M) return FULL;
    return { op: 'sub', a: ra, b: rb, k, bb: o.bb };
  }
  const Blo = Math.max(blo, xlo), Bhi = Math.max(bhi, xhi);
  // A bounds (outward growth only with h)
  let Alo = alo, Ahi = ahi;
  if (rh) {
    const glo = Math.max(blo - T, alo - T, hlo + hc, -hhi - T), ghi = Math.max(bhi - T, ahi - T, hhi + hc, -hlo - T);
    Alo = Math.min(alo, glo);
    Ahi = Math.min(ahi, ghi);
    if (glo >= ahi && Blo >= -alo + k) {
      // no growth anywhere in the box and nothing carved: result = a
      LO = alo; HI = ahi;
      return ra;
    }
  } else if (alo + Blo >= k) {
    LO = alo; HI = ahi;
    return ra;
  }
  LO = umax(Alo, -Bhi, k);
  HI = umax(Ahi, -Blo, k);
  if (LO > M) return EMPTY;
  if (HI < -M) return FULL;
  const out: XSub = { op: 'sub', a: ra, b: rb === FULL ? o.b : rb, k, bb: o.bb, T };
  if (rb === FULL) out.bFull = true;
  if (rh) {
    out.h = rh;
    if (hc) out.hc = hc;
  }
  return out;
}

/**
 * Outward-only thickened subtraction (see evalDist.ts): d = max(A, −b) (smooth k),
 * A = min(a, G), G = max(b − T, a − T, h)  (h = −∞ when hFull).
 */
function recThickOut(o: XSub, ra: CNode | typeof FULL, alo: number, ahi: number, M: number, depth: number): Pruned {
  const k = o.k, T = o.T!, Mc = M + k;
  if (o.bFull) {
    LO = M; HI = Infinity;
    return EMPTY;
  }
  if (ra === FULL) {
    // A ≤ a < −(M + k + T): wherever the result is within the margin it is −b
    const rb = rec(o.b, Mc, depth + 1);
    if (rb === FULL) { LO = M; HI = Infinity; return EMPTY; }
    if (rb === EMPTY) { LO = -Infinity; HI = -M; return FULL; }
    const blo = LO, bhi = HI;
    LO = -bhi;
    HI = -blo;
    return { op: 'neg', ch: rb, bb: o.bb };
  }
  // h: EMPTY ⇒ G > M + k (no growth); FULL ⇒ the h term never decides G where it matters
  const hc = o.hc ?? 0;
  let rh: CNode | null = null, hFull = !!o.hFull, hlo = -Infinity, hhi = -Infinity;
  let grow = true;
  if (!hFull) {
    if (!o.h) grow = false;
    else {
      const r = rec(o.h, Mc + T + hc, depth + 1);
      if (r === EMPTY) grow = false;
      else if (r === FULL) hFull = true;
      else { rh = r; hlo = LO; hhi = HI; }
    }
  }
  const rb = rec(o.b, grow ? Mc + T : Mc, depth + 1);
  if (rb === EMPTY) { LO = alo; HI = ahi; return ra; }
  if (rb === FULL) { LO = M; HI = Infinity; return EMPTY; }
  const blo = LO, bhi = HI;
  let Alo = alo, Ahi = ahi;
  if (grow) {
    const glo = Math.max(blo - T, alo - T, hlo + hc), ghi = Math.max(bhi - T, ahi - T, hhi + hc);
    if (glo >= ahi) grow = false;
    else {
      Alo = Math.min(alo, glo);
      Ahi = Math.min(ahi, ghi);
    }
  }
  if (!grow) {
    if (alo + blo >= k) { LO = alo; HI = ahi; return ra; }
    LO = umax(alo, -bhi, k);
    HI = umax(ahi, -blo, k);
    if (LO > M) return EMPTY;
    if (HI < -M) return FULL;
    return { op: 'sub', a: ra, b: rb, k, bb: o.bb };
  }
  LO = umax(Alo, -bhi, k);
  HI = umax(Ahi, -blo, k);
  if (LO > M) return EMPTY;
  if (HI < -M) return FULL;
  const out: XSub = { op: 'sub', a: ra, b: rb, k, bb: o.bb, T, out: true };
  if (rh) {
    out.h = rh;
    if (hc) out.hc = hc;
  } else out.hFull = true;
  return out;
}

/**
 * Cull `n` for the box `q`: values with |d| < margin and all signs inside the box are preserved.
 * Returns EMPTY (> margin everywhere), FULL (< −margin everywhere) or the reduced tree.
 */
export function cull(n: CNode, q: Box, margin: number): Pruned {
  qx0 = q[0]; qy0 = q[1]; qz0 = q[2]; qx1 = q[3]; qy1 = q[4]; qz1 = q[5];
  cx = (qx0 + qx1) / 2; cy = (qy0 + qy1) / 2; cz = (qz0 + qz1) / 2;
  qr = 0.5 * Math.hypot(qx1 - qx0, qy1 - qy0, qz1 - qz0);
  return rec(n, margin, 0);
}

/** Interval of the last cull() result over its box (lower, upper bound of the distance). */
export function lastBounds(): [number, number] {
  return [LO, HI];
}
