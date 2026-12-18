/**
 * Static culling bounds for compiled SDF nodes (see CullBound in types.ts).
 *
 * Every node gets a short list of "terms" (box B, slope s, offset e) with the guarantee
 *     value(p) ≥ min over terms of (s · dist(p, B) − e)      whenever p is outside ALL term boxes
 * (inside any term box there is no bound). The scalar evaluator skips a union child only when this
 * bound proves the child cannot change the running result — the culling is then exact (bit-identical
 * to evaluating everything), so scalar queries, CPU renders and the meshes agree.
 *
 * Why the plain "value ≥ box distance" assumption is wrong:
 *  - ellipsoids use iq's approximate distance f = k0(k0−1)/k1 (k0 = |p/r|, k1 = |p/r²|), which
 *    underestimates away from the surface. With d_true ≤ (k0−1)|p|/k0 (radial projection) we get
 *    f/d_true ≥ |p/r|²/(|p/r²|·|p|) ≥ 2·rmin·rmax/(rmin²+rmax²) (Kantorovich inequality), and
 *    d_true ≥ boxDist because the box is the exact AABB of the ellipsoid. A 10:1 ellipsoid has
 *    slope 0.2: its field reaches into a smooth union 5× farther than its box suggests.
 *  - an intersection is ≥ max(children): outside the intersection box only the children owning its
 *    faces are known to be far, each at least boxDist/√m away (m = number of distinct owners ≤ 3).
 *  - a chain of n polynomial smooth mins with radius k drops up to δ_n·k below the minimum of its
 *    arguments (δ_2 = 1/4, δ_n → 1).
 *  - offset / shell / disp lower the value by up to r / t / |amp|.
 *  - a frame m that is not a rotation measures local distances (≥ σmin(m) × world distance);
 *    compile() re-expresses such ellipsoids by their principal axes, boxes / tori / arcs keep it.
 *
 * Several terms per node (bucketed by slope) keep one eccentric ellipsoid in a BVH group from
 * weakening the bound of its exact siblings: the ellipsoids keep their own (small) box.
 *
 * Composition (terms of the children, then merged per slope bucket: box union, min s, max e):
 *  union : all children's terms, e += δ_n·k
 *  inter : one face owner → its terms; else one term (∩ boxes, min s over owners / √m, max e)
 *  sub   : terms of a                       (smax(a, −b, k) ≥ a)
 *  offset: e += r      shell: e += t      disp: e += |amp|
 *  neg   : no bound
 *  warp  : each child term (P box B, s, e) → (S box ⊇ W(B), σ·s / Lip(W), σ·e)   (sdf/restMap.ts): outside
 *          that S box M(x) is outside B and dist(M(x), B) ≥ dist(x, W-box) / Lip(W); a map with a local σ
 *          field keeps e (its value lies between σ·c and c)
 */
import type { Box, CNode, COp, CPrim, M3 } from './types';
import { isCPrim, INF_BOX } from './types';
import { primDist } from './prims';
import { m3orthoError, m3singular } from './math';
import { warpAtLeast, warpMapOf } from './restMap';

/** Floats per term: box (6), slope, offset. */
export const TERM = 8;

/** Slope buckets: terms with s ≥ SLOPE_BUCKETS[i] (first match) are merged together. */
const SLOPE_BUCKETS = [0.95, 0.6, 0.3, 0];

/** δ_n: maximal drop (in units of k) of a chain of n polynomial smooth mins below their minimum. */
const CHAIN: number[] = [0, 0];
export function chainDrop(n: number): number {
  while (CHAIN.length <= n) {
    const d = CHAIN[CHAIN.length - 1];
    CHAIN.push(d + ((1 - d) * (1 - d)) / 4);
  }
  return CHAIN[n];
}

/** Slope of the ellipsoid bound: f ≥ slope · d_true outside the ellipsoid. */
export function ellipsoidSlope(r: readonly number[]): number {
  const lo = Math.min(r[0], r[1], r[2]), hi = Math.max(r[0], r[1], r[2]);
  if (!(lo > 0)) return 0;
  return (2 * lo * hi) / (lo * lo + hi * hi);
}

/** "No bound": one term over the infinite box (every point is inside it). */
const NONE = term(INF_BOX, 0, 0);

function term(b: Box, s: number, e: number): Float64Array {
  const t = new Float64Array(TERM);
  t[0] = b[0]; t[1] = b[1]; t[2] = b[2]; t[3] = b[3]; t[4] = b[4]; t[5] = b[5]; t[6] = s; t[7] = e;
  return t;
}

function isNone(t: Float64Array): boolean {
  for (let i = 0; i < t.length; i += TERM) {
    if (!(t[i + 6] > 0) || !Number.isFinite(t[i + 7]) || t[i + 3] - t[i] >= 1e8) return true;
  }
  return false;
}

function bucketOf(s: number): number {
  for (let i = 0; i < SLOPE_BUCKETS.length; i++) if (s >= SLOPE_BUCKETS[i]) return i;
  return SLOPE_BUCKETS.length - 1;
}

/** Merge term lists (each child's e raised by `de`) into at most one term per slope bucket. */
function merge(lists: Float64Array[], de: number): Float64Array {
  const nb = SLOPE_BUCKETS.length;
  const acc: (Float64Array | null)[] = new Array(nb).fill(null);
  for (const t of lists) {
    if (isNone(t)) return NONE;
    for (let i = 0; i < t.length; i += TERM) {
      const s = t[i + 6], e = t[i + 7] + de;
      const b = bucketOf(s);
      const a = acc[b];
      if (!a) { const n = t.slice(i, i + TERM); n[7] = e; acc[b] = n; continue; }
      a[0] = Math.min(a[0], t[i]); a[1] = Math.min(a[1], t[i + 1]); a[2] = Math.min(a[2], t[i + 2]);
      a[3] = Math.max(a[3], t[i + 3]); a[4] = Math.max(a[4], t[i + 4]); a[5] = Math.max(a[5], t[i + 5]);
      a[6] = Math.min(a[6], s); a[7] = Math.max(a[7], e);
    }
  }
  const used = acc.filter((a): a is Float64Array => a !== null);
  if (!used.length) return NONE;
  const out = new Float64Array(used.length * TERM);
  used.forEach((a, i) => out.set(a, i * TERM));
  return out;
}

/** Same terms with every offset raised by `de`. */
function shift(t: Float64Array, de: number): Float64Array {
  if (isNone(t)) return NONE;
  if (de === 0) return t;
  const o = t.slice();
  for (let i = 0; i < o.length; i += TERM) o[i + 7] += de;
  return o;
}

/** Slope of a primitive's bound (0 = none): f ≥ slope · dist(p, bb) outside its box. */
function primSlope(p: CPrim): number {
  // all other primitives are exact distances (tubes: |q| − r(h)·ring ≥ distance to the hull of
  // their end spheres, which their box contains; planes are unbounded). Grids are not exact, but
  // their field is max(signed distance to their surface box, …) (sdf/grid.ts), so ≥ dist(p, bb)
  // outside it by construction: slope 1 (their own Lipschitz bound only matters to prune / cull)
  if (p.k === 'plane' || !(p.bb[3] - p.bb[0] < 1e8)) return 0;
  let s = p.k === 'ellipsoid' ? ellipsoidSlope(p.r) : 1;
  // a frame that is not a rotation (compile() fixes ellipsoids; boxes / tori / arcs keep theirs)
  // measures local distances: local ≥ σmin(m) · world
  const m = (p as { m?: M3 }).m;
  if (m && m3orthoError(m) > 1e-9) s *= m3singular(m)[0];
  return s > 0 ? s : 0;
}

/** Cached slope of a primitive (non-enumerable, see cache()); lowerBound() of a primitive uses it. */
export function slopeOf(p: CPrim): number {
  let s = p.cs;
  if (s === undefined) { s = primSlope(p); cache(p, 'cs', s); }
  return s;
}

/**
 * Cache a derived value on a node as a NON-enumerable property: structured clone (worker init
 * messages) and object spread (prune() copies) skip it, so workers never receive the bounds and a
 * pruned copy derives its own (tighter) bound.
 */
function cache(n: object, key: 'cb' | 'cs', v: unknown): void {
  Object.defineProperty(n, key, { value: v, writable: true, configurable: true, enumerable: false });
}

/** Terms of any node (primitives: a fresh one-term list, used while composing bounds). */
function termsOf(n: CNode): Float64Array {
  if (!isCPrim(n)) return cullBound(n);
  const s = slopeOf(n);
  return s > 0 ? term(n.bb, s, 0) : NONE;
}

function interTerms(o: Extract<COp, { op: 'inter' }>): Float64Array {
  const ch = o.ch;
  // children owning the faces of the intersection of their boxes
  const owners = new Set<number>();
  for (let f = 0; f < 6; f++) {
    let bi = 0;
    for (let i = 1; i < ch.length; i++) {
      const b = ch[i].bb[f], B = ch[bi].bb[f];
      if (f < 3 ? b > B : b < B) bi = i;
    }
    owners.add(bi);
  }
  if (owners.size === 1) return termsOf(ch[owners.values().next().value!]);
  // owner i: value_i ≥ (min slope of its terms)·dist(p, box_i) − (max e of its terms), since all its
  // term boxes lie inside its box
  let s = Infinity, e = -Infinity;
  for (const i of owners) {
    const t = termsOf(ch[i]);
    if (isNone(t)) return NONE;
    for (let j = 0; j < t.length; j += TERM) { s = Math.min(s, t[j + 6]); e = Math.max(e, t[j + 7]); }
  }
  let bb = ch[0].bb;
  for (let i = 1; i < ch.length; i++) {
    const b = ch[i].bb;
    bb = [Math.max(bb[0], b[0]), Math.max(bb[1], b[1]), Math.max(bb[2], b[2]), Math.min(bb[3], b[3]), Math.min(bb[4], b[4]), Math.min(bb[5], b[5])];
  }
  if (bb[0] > bb[3] || bb[1] > bb[4] || bb[2] > bb[5]) {
    // disjoint boxes (an empty intersection): value ≥ value of any single child — use the
    // smallest owner's own terms
    let best = -1, vol = Infinity;
    for (const i of owners) {
      const b = ch[i].bb, v = (b[3] - b[0]) * (b[4] - b[1]) * (b[5] - b[2]);
      if (v < vol) { vol = v; best = i; }
    }
    return termsOf(ch[best]);
  }
  return term(bb, s / Math.sqrt(Math.min(3, owners.size)), e);
}

/** Terms of a warp node: its child's P terms mapped to S (see the module doc). */
function warpTerms(o: Extract<COp, { op: 'warp' }>): Float64Array {
  const c = termsOf(o.ch);
  if (isNone(c)) return NONE;
  const map = warpMapOf(o);
  if (map.identity) return c;
  // a local σ field (value ≥ min(σ·c, c)): child ≥ s·d − e gives value ≥ σ·s·d − e, so e stays unscaled
  const s = map.local ? 1 : o.s, k = o.s / o.Li;
  const out = new Float64Array(c.length);
  for (let i = 0; i < c.length; i += TERM) {
    const b = map.toS([c[i], c[i + 1], c[i + 2], c[i + 3], c[i + 4], c[i + 5]]);
    out[i] = b[0]; out[i + 1] = b[1]; out[i + 2] = b[2]; out[i + 3] = b[3]; out[i + 4] = b[4]; out[i + 5] = b[5];
    out[i + 6] = c[i + 6] * k;
    out[i + 7] = c[i + 7] * s;
  }
  return out;
}

/** Terms of an operator node (computed once and cached on the node, see cache()). */
export function cullBound(n: CNode): Float64Array {
  if (isCPrim(n)) return termsOf(n);
  if (n.cb !== undefined) return n.cb;
  let t: Float64Array;
  const o = n as COp;
  switch (o.op) {
    case 'union':
      t = merge(o.ch.map(termsOf), o.k > 0 ? chainDrop(o.ch.length) * o.k : 0);
      break;
    case 'inter': t = interTerms(o); break;
    case 'sub': t = termsOf(o.a); break;
    case 'offset': t = shift(termsOf(o.ch), o.r); break;
    case 'shell': t = shift(termsOf(o.ch), o.t); break;
    case 'disp': t = shift(termsOf(o.ch), Math.abs(o.amp)); break;
    case 'neg': t = NONE; break;
    case 'warp': t = warpTerms(o); break;
  }
  cache(n, 'cb', t);
  return t;
}

/**
 * Lower bound of n's value at (x, y, z) from its terms; −Infinity when no bound applies (the point
 * is inside a term box).
 */
export function lowerBound(n: CNode, x: number, y: number, z: number): number {
  if (isCPrim(n)) {
    const b = n.bb;
    const dx = Math.max(b[0] - x, x - b[3], 0);
    const dy = Math.max(b[1] - y, y - b[4], 0);
    const dz = Math.max(b[2] - z, z - b[5], 0);
    const g2 = dx * dx + dy * dy + dz * dz;
    if (g2 === 0) return -Infinity;
    const s = n.cs ?? slopeOf(n);
    return s > 0 ? s * Math.sqrt(g2) : -Infinity;
  }
  const t = n.cb ?? cullBound(n);
  let lb = Infinity;
  for (let i = 0; i < t.length; i += TERM) {
    const dx = Math.max(t[i] - x, x - t[i + 3], 0);
    const dy = Math.max(t[i + 1] - y, y - t[i + 4], 0);
    const dz = Math.max(t[i + 2] - z, z - t[i + 5], 0);
    const g2 = dx * dx + dy * dy + dz * dz;
    if (g2 === 0) return -Infinity;
    const v = t[i + 6] * Math.sqrt(g2) - t[i + 7];
    if (v < lb) lb = v;
  }
  return lb;
}

/**
 * True only if n's value at (x, y, z) is provably ≥ T. Descends the tree where the static terms are
 * not enough (cheap compared with evaluating: union children far from the point are settled by their
 * terms, only the few whose boxes contain the point are opened). Used to skip big subtracted trees
 * (all lumens) that cannot cut into the solid near the point.
 */
export function atLeast(n: CNode, x: number, y: number, z: number, T: number): boolean {
  if (lowerBound(n, x, y, z) >= T) return true;
  if (isCPrim(n)) return primDist(n, x, y, z) >= T;
  const o = n as COp;
  switch (o.op) {
    case 'union': {
      const t = o.k > 0 ? T + chainDrop(o.ch.length) * o.k : T;
      for (const c of o.ch) if (!atLeast(c, x, y, z, t)) return false;
      return true;
    }
    case 'inter': {
      for (const c of o.ch) if (atLeast(c, x, y, z, T)) return true;
      return false;
    }
    case 'sub': return atLeast(o.a, x, y, z, T);
    case 'offset': return atLeast(o.ch, x, y, z, T + o.r);
    case 'shell': return atLeast(o.ch, x, y, z, T + o.t);
    case 'disp': return atLeast(o.ch, x, y, z, T + Math.abs(o.amp));
    case 'neg': return false;
    case 'warp': {
      const m = warpMapOf(o);
      m.apply(x, y, z, WP, 0);
      const px = WP[0], py = WP[1], pz = WP[2];
      return atLeast(o.ch, px, py, pz, warpAtLeast(m, T, o.s));
    }
  }
}

/** Scratch for M(x). */
const WP = new Float64Array(3);
