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
 *     become EMPTY / FULL. In an n-ary smooth union or intersection the margin also grows by k per
 *     later child that may blend near the box (the fold is a chain of nested binary operations, see
 *     recUnion / recInter).
 *
 * It also understands the thin-wall `sub` extension used by the mesher (see evalDist.ts): T, the
 * optional skin field `h`, and `bFull` (the carved field is −∞ over the box).
 *
 * Ellipsoids are approximate distances: f = k0(k0−1)/k1 with k0 = |p/r|. Since k0/k1 ∈ [rmin, rmax],
 * f lies between (k0−1)·rmin and (k0−1)·rmax, and k0 is (1/rmin)-Lipschitz — that gives their
 * interval. Outside its bounding box f ≥ gap·rmin/rmax. Other primitives are exact distances
 * (Lipschitz 1, f ≥ gap); ring-modulated / tapered tubes get their own Lipschitz bound, sampled
 * grids (sdf/grid.ts) their certified one over the query box (gridLeafLip: sdf/gridLip.ts, at most CGridExtra.L;
 * f ≥ gap outside their box by construction).
 *
 * Warp nodes (sdf/restMap.ts) cull their P-space child for a P box containing M(box) (the rest map's
 * toP) with the margin divided by σ, and scale the child's interval by σ. Their static bound: outside
 * their S box (⊇ W(child box)) the child's gap in P is ≥ the S gap / Lip(W), so lam = σ·lam_c / Lip(W),
 * e = σ·e_c.
 */
import type { Box, CNode, COp, CPrim } from '../sdf/types';
import { isCPrim } from '../sdf/types';
import { primDist } from '../sdf/prims';
import { EMPTY, FULL, type Pruned } from '../sdf/prune';
import { marked } from '../sdf/geometry';
import { warpInterval, warpMapOf } from '../sdf/restMap';
import { gridLeafLip } from '../sdf/grid';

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
  /**
   * Root mode: inward growth stops this much short of T inside the cavity (X ≤ b + T − g): the bones stay
   * under the airway's mucosa (another layer's 2 mm lumen wall, itself thickened by T − 2 mm) — see
   * thicken.ts SKELETON_LUMEN_INSET.
   */
  g?: number;
  /**
   * Root mode over warps (thicken.ts): where the growth is active, the growth terms (X, G; not a and b
   * themselves) also take a and b in the stretch mode (restMap.ts withWarpStretch) — the walls measured with
   * the warps' values divided by the stretch at the point instead of the certified ones (up to 3× short) —
   * scaled by rs, the smallest product of warp factors σ on a path to the warps (see evalDist.ts).
   */
  rs?: number;
  /** With rs: the ids of the rest maps of the warps below. */
  rm?: string[];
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

/**
 * Info cache: a NON-enumerable property on the node (like sdf/bounds.ts): faster than a WeakMap
 * lookup, skipped by object spread (a reduced copy derives its own, tighter info) and by structured
 * clone.
 */
type WithInfo = { ci?: Info };
function setInfo(n: CNode, f: Info): void {
  Object.defineProperty(n, 'ci', { value: f, writable: true, configurable: true, enumerable: false });
}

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
  let f = (n as WithInfo).ci;
  if (f) return f;
  if (isCPrim(n)) {
    if (n.k === 'ellipsoid') f = { lam: Math.min(n.r[0], n.r[1], n.r[2]) / Math.max(n.r[0], n.r[1], n.r[2]), e: 0, L: 1 };
    else if (n.k === 'tube') f = { lam: 1, e: 0, L: tubeLipschitz(n) };
    else if (n.k === 'grid') f = { lam: 1, e: 0, L: Math.max(1, n.L) };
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
      case 'warp': {
        const ci = info(o.ch);
        // (a local σ field: the value lies between σ·c and c, so the offset stays unscaled)
        f = { lam: (o.s * ci.lam) / o.Li, e: warpMapOf(o).local ? ci.e : o.s * ci.e, L: 1 };
        break;
      }
      default: f = { lam: 0, e: 0, L: 1 }; // inter, neg: no bounding-box bound
    }
  }
  setInfo(n, f);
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
/**
 * Inside a and b of a root over warps (XSub.rs): the intervals must also hold for the stretch-mode values
 * (evalDist.ts evaluates the pruned a and b both ways; restMap.ts withWarpStretch: between the certified value
 * and the P one), so warp nodes take the union of their certified and P intervals — every dominance and margin
 * decision above them then holds for either (a local map's certified interval is that union already).
 */
let RAWCTX = false;
/** cullNear(): margins are S distances at the warps, not warp values. */
let NEAR = false;
const NBOX: Box = [0, 0, 0, 0, 0, 0];
/** Gap of the node of the last quickLo() call. */
let QG = 0;

// Scratch frames for union / inter children, one per recursion depth (reused). Counters instead of
// array lengths: truncating a JS array (length = 0) and pushing again reallocates its backing store,
// which was the single hottest spot of the culling.
interface Frame {
  kids: CNode[];
  /** Child lower bounds (quick bound in the smooth fold's first pass, then interval ends). */
  los: Float64Array;
  /** Child margins (smooth fold) or interval upper ends (hard union / intersection). */
  his: Float64Array;
  /** Gaps from the query box to the children's bounding boxes (smooth fold). */
  gaps: Float64Array;
}
const frames: Frame[] = [];

function frame(depth: number, n: number): Frame {
  while (frames.length <= depth) frames.push({ kids: [], los: new Float64Array(16), his: new Float64Array(16), gaps: new Float64Array(16) });
  const f = frames[depth];
  if (f.los.length < n) {
    const c = Math.max(n, 2 * f.los.length);
    f.los = new Float64Array(c);
    f.his = new Float64Array(c);
    f.gaps = new Float64Array(c);
  }
  return f;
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
  const g = (QG = gapTo(n.bb));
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
  // (grids: their bound over the query box, sdf/gridLip.ts — the segment from the centre stays in it)
  const R = p.k === 'tube' ? qr * info(p).L : p.k === 'grid' ? qr * Math.max(1, gridLeafLip(p, qx0, qy0, qz0, qx1, qy1, qz1)) : qr;
  // a positive bounding-box gap is a lower bound of an exact distance; 0 (overlap) says nothing
  LO = g > 0 && g > d - R ? g : d - R;
  HI = d + R;
}

function rec(n: CNode, M: number, depth: number): Pruned {
  return recG(n, M, depth, -1);
}

/** rec() with the gap to the node's bounding box already known (g ≥ 0) or not (g < 0). */
function recG(n: CNode, M: number, depth: number, g: number): Pruned {
  if (isCPrim(n)) {
    if (g < 0) g = gapTo(n.bb);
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
    const r = recOp(o, M, depth, g);
    return typeof r === 'string' ? r : marked(r, o.lo);
  }
  return recOp(o, M, depth, g);
}

function recOp(o: COp, M: number, depth: number, g: number): Pruned {
  switch (o.op) {
    case 'union': return recUnion(o, M, depth, g < 0 ? gapTo(o.bb) : g);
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
    case 'warp': return recWarp(o, M, depth);
  }
}

/**
 * A warp: the child culled for the P box containing M(query box) with margin M / σ (the query state is
 * switched to that box and restored), its interval scaled by σ.
 */
function recWarp(o: Extract<COp, { op: 'warp' }>, M: number, depth: number): Pruned {
  const map = warpMapOf(o);
  if (map.identity) return wrapWarp(o, rec(o.ch, M, depth + 1));
  const s0x = qx0, s0y = qy0, s0z = qz0, s1x = qx1, s1y = qy1, s1z = qz1, scx = cx, scy = cy, scz = cz, sr = qr;
  const s = o.s, q: Box = [qx0, qy0, qz0, qx1, qy1, qz1];
  const stretch = NEAR ? map.near(q, M, NBOX) : 0;
  setQuery(stretch > 0 ? NBOX : map.toP(q));
  const r = rec(o.ch, stretch > 0 ? M * Math.min(stretch, 1 / s) : M / s, depth + 1);
  qx0 = s0x; qy0 = s0y; qz0 = s0z; qx1 = s1x; qy1 = s1y; qz1 = s1z; cx = scx; cy = scy; cz = scz; qr = sr;
  const [lo, hi] = warpInterval(map, LO, HI, s);
  if (RAWCTX) {
    // the child's interval is the P one
    LO = Math.min(lo, LO);
    HI = Math.max(hi, HI);
  } else {
    LO = lo;
    HI = hi;
  }
  if (r === EMPTY || r === FULL) return r;
  if (LO > M) return EMPTY;
  if (HI < -M) return FULL;
  return wrapWarp(o, r);
}

function wrapWarp(o: Extract<COp, { op: 'warp' }>, r: Pruned): Pruned {
  if (r === EMPTY || r === FULL) return r;
  return r === o.ch ? o : { ...o, ch: r };
}

/** The first n entries of kids equal ch (same objects, same order). */
function sameKids(kids: CNode[], n: number, ch: CNode[]): boolean {
  if (n !== ch.length) return false;
  for (let i = 0; i < n; i++) if (kids[i] !== ch[i]) return false;
  return true;
}

function recUnion(o: Extract<COp, { op: 'union' }>, M: number, depth: number, g: number): Pruned {
  const k = o.k;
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
  const ch = o.ch, n = ch.length;
  const fr = frame(depth, n);
  const kids = fr.kids, los = fr.los, his = fr.his;
  let nk = 0;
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
    // scratch: los = quick lower bound, his = margin of each child, gaps = box gap
    const gaps = fr.gaps;
    let R = M;
    for (let j = n - 1; j >= 0; j--) {
      const ql = quickLo(ch[j]);
      los[j] = ql;
      gaps[j] = QG;
      his[j] = R + k;
      if (!(ql >= R + k)) R += k;
    }
    for (let i = 0; i < n; i++) {
      const ql = los[i], Mi = his[i];
      if (ql > Mi || (nk > 0 && ql >= rhi + k)) continue;
      const r = recG(ch[i], Mi, depth + 1, gaps[i]);
      if (r === FULL) { LO = -Infinity; HI = -M; return FULL; }
      if (r === EMPTY) { if (LO < emptyLo) emptyLo = LO; continue; }
      if (nk === 0) { kids[nk++] = r; rlo = LO; rhi = HI; continue; }
      if (LO >= rhi + k) continue;
      if (HI <= rlo - k) { nk = 0; kids[nk++] = r; rlo = LO; rhi = HI; continue; }
      kids[nk++] = r;
      rlo = smin(rlo, LO, k);
      rhi = smin(rhi, HI, k);
    }
  } else {
    // hard union: min is associative — drop every child that is ≥ the best upper bound
    let best = -1, bestHi = Infinity;
    for (let i = 0; i < n; i++) {
      const c = ch[i];
      const ql = quickLo(c);
      if (ql > Mc || ql >= bestHi) continue;
      const r = recG(c, Mc, depth + 1, QG);
      if (r === FULL) { LO = -Infinity; HI = -M; return FULL; }
      if (r === EMPTY) { if (LO < emptyLo) emptyLo = LO; continue; }
      if (LO >= bestHi) continue;
      los[nk] = LO; his[nk] = HI; kids[nk++] = r;
      if (HI < bestHi) { bestHi = HI; best = nk - 1; }
    }
    if (nk > 1) {
      let w = 0;
      rlo = Infinity;
      for (let i = 0; i < nk; i++) {
        if (i !== best && los[i] >= bestHi) continue;
        if (los[i] < rlo) rlo = los[i];
        kids[w++] = kids[i];
      }
      nk = w;
    } else if (nk === 1) {
      rlo = los[0];
    }
    rhi = bestHi;
  }
  if (nk === 0) {
    LO = emptyLo;
    HI = Infinity;
    return EMPTY;
  }
  LO = rlo;
  HI = rhi;
  if (rlo > M) return EMPTY;
  if (rhi < -M) return FULL;
  if (nk === 1) return kids[0];
  if (sameKids(kids, nk, ch)) return o;
  return reduced(o, kids, nk);
}

/**
 * Copy of a union / intersection with the first n of kids as children (an explicit literal: object
 * spread of the many node shapes was a hot spot). Union / intersection nodes carry op, ch, k, bb and
 * the label-only marker lo (see sdf/types.ts COp).
 */
function reduced<T extends Extract<COp, { op: 'union' | 'inter' }>>(o: T, kids: CNode[], n: number): T {
  const ch = kids.slice(0, n);
  return (o.lo ? { op: o.op, ch, k: o.k, bb: o.bb, lo: o.lo } : { op: o.op, ch, k: o.k, bb: o.bb }) as T;
}

function recInter(o: Extract<COp, { op: 'inter' }>, M: number, depth: number): Pruned {
  const k = o.k;
  const ch = o.ch, n = ch.length;
  const fr = frame(depth, n);
  const kids = fr.kids, los = fr.los, his = fr.his;
  let nk = 0;
  const Mc = M + k;
  let rlo = 0, rhi = 0;
  if (k > 0) {
    // smooth intersection: the fold v_i = smax(v_{i−1}, c_i) mirrors the smooth union (see
    // recUnion). A child culled at margin m changes the running value only where it is ≤ −m + k,
    // and every later child that blends with it can carry the change UP by another k. Margins by
    // position, from the last child back: R_last = M, child i gets R_i + k, and R_{i−1} = R_i + k
    // unless child i is provably ≤ −(R_i + k) over the box (its interval from rec(), so the children
    // are culled last to first). A child above its margin makes the whole fold EMPTY (smax ≥ each
    // child), wherever it stands.
    const res = kids as Pruned[];
    let R = M;
    for (let j = n - 1; j >= 0; j--) {
      const r = rec(ch[j], R + k, depth + 1);
      if (r === EMPTY) { HI = Infinity; return EMPTY; }
      res[j] = r; los[j] = LO; his[j] = HI;
      if (!(HI <= -(R + k))) R += k;
    }
    for (let i = 0; i < n; i++) {
      const r = res[i];
      if (r === FULL) continue;
      const lo = los[i], hi = his[i];
      if (nk === 0) { kids[nk++] = r as CNode; rlo = lo; rhi = hi; continue; }
      if (hi <= rlo - k) continue;
      if (lo >= rhi + k) { nk = 0; kids[nk++] = r as CNode; rlo = lo; rhi = hi; continue; }
      kids[nk++] = r as CNode;
      rlo = smax(rlo, lo, k);
      rhi = smax(rhi, hi, k);
    }
  } else {
    let best = -1, bestLo = -Infinity;
    for (let i = 0; i < n; i++) {
      const r = rec(ch[i], Mc, depth + 1);
      if (r === EMPTY) { HI = Infinity; return EMPTY; }
      if (r === FULL) continue;
      if (HI <= bestLo) continue;
      los[nk] = LO; his[nk] = HI; kids[nk++] = r;
      if (LO > bestLo) { bestLo = LO; best = nk - 1; }
    }
    if (nk > 1) {
      let w = 0;
      rhi = -Infinity;
      for (let i = 0; i < nk; i++) {
        if (i !== best && his[i] <= bestLo) continue;
        if (his[i] > rhi) rhi = his[i];
        kids[w++] = kids[i];
      }
      nk = w;
    } else if (nk === 1) {
      rhi = his[0];
    }
    rlo = bestLo;
  }
  if (nk === 0) {
    LO = -Infinity;
    HI = -M;
    return FULL;
  }
  LO = rlo;
  HI = rhi;
  if (rlo > M) return EMPTY;
  if (rhi < -M) return FULL;
  if (nk === 1) return kids[0];
  if (sameKids(kids, nk, ch)) return o;
  return reduced(o, kids, nk);
}

function recSub(o: XSub, M: number, depth: number): Pruned {
  const k = o.k;
  const T = o.T ?? 0;
  const Mc = M + k;
  // a feeds −a − T inside thickened subtractions: keep it exact T deeper
  const raw0 = RAWCTX;
  if (o.rs !== undefined) RAWCTX = true;
  const ra = rec(o.a, Mc + T, depth + 1);
  RAWCTX = raw0;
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
 * without h: A = a, X = min(a, b − g) + T; with h: X = min(a + T, b + T − g, −h − T), A = min(a, G),
 * G = max(b − T, a − T, h, −h − T). With rs (stretch-mode growth over warps) the value lies between that and a − b.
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
  //    FULL (deep inside) ⇒ X = min(a, b) + T and G > M + k: inward growth only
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
  const raw = o.rs !== undefined;
  if (!o.bFull) {
    const raw0 = RAWCTX;
    if (raw) RAWCTX = true;
    rb = rec(o.b, rh ? Mc + T : Mc, depth + 1);
    RAWCTX = raw0;
    if (rb === EMPTY) {
      // nothing carved and no lumen within reach of growth: result = a
      LO = alo; HI = ahi;
      return ra;
    }
    if (rb !== FULL) { blo = LO; bhi = HI; }
  }
  // X bounds (X ≤ b + T − g: growth stops T − g from the cavity's wall)
  const g = o.g ?? 0;
  let xlo = Math.min(alo, blo - g) + T, xhi = Math.min(ahi, bhi - g) + T;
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
    // (the stretch-mode growth may stop short of X: only b itself then bounds B from below)
    if (glo >= ahi && (raw ? blo : Blo) >= -alo + k) {
      // no growth anywhere in the box and nothing carved: result = a
      LO = alo; HI = ahi;
      return ra;
    }
  } else if (alo + (raw ? blo : Blo) >= k) {
    LO = alo; HI = ahi;
    return ra;
  }
  // the stretch-mode growth lies between none and the certified growth: the value between this one and a − b
  LO = umax(Alo, -Bhi, k);
  HI = raw ? umax(ahi, -blo, k) : umax(Ahi, -Blo, k);
  if (LO > M) return EMPTY;
  if (HI < -M) return FULL;
  const out: XSub = { op: 'sub', a: ra, b: rb === FULL ? o.b : rb, k, bb: o.bb, T };
  if (rb === FULL) out.bFull = true;
  if (g) out.g = g;
  if (raw) { out.rs = o.rs; out.rm = o.rm; }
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
  setQuery(q);
  return rec(n, margin, 0);
}

/**
 * cull() for meshing: what lies within `margin` of the box in S is kept, by the tight local bounds of the rest map
 * (restMap.ts near). A warp's value understates the distance, up to 3× (σ, its local field), so its values are exact
 * only at points within `margin` of the surface below it, not wherever |d| < margin: beyond, the reduced tree
 * may give another value (never one of a point nearer than the margin). Trees without warps: as cull().
 */
export function cullNear(n: CNode, q: Box, margin: number): Pruned {
  NEAR = true;
  try {
    return cull(n, q, margin);
  } finally {
    NEAR = false;
  }
}

function setQuery(q: Box): void {
  qx0 = q[0]; qy0 = q[1]; qz0 = q[2]; qx1 = q[3]; qy1 = q[4]; qz1 = q[5];
  cx = (qx0 + qx1) / 2; cy = (qy0 + qy1) / 2; cz = (qz0 + qz1) / 2;
  qr = 0.5 * Math.hypot(qx1 - qx0, qy1 - qy0, qz1 - qz0);
}

/** Interval of the last cull() result over its box (lower, upper bound of the distance). */
export function lastBounds(): [number, number] {
  return [LO, HI];
}
