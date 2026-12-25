/**
 * Scalar (single point) evaluation of compiled SDF trees with bounding-box culling.
 * Used on the main thread (collision, region lookup, micro-detail placement) and by CPU tools.
 */
import type { CNode, COp, CPrim, V3 } from './types';
import { isCPrim } from './types';
import { primDist, dispValue, ringShape } from './prims';
import { gridDist, gridLid, type CGrid } from './grid';
import { warpAtLeast, warpMapOf, type RestMap } from './restMap';
import { lowerBound, atLeast, cullBound, chainDrop, slopeOf, TERM } from './bounds';

/*
 * Bounding-box culling is exact (results are identical to evaluating every node, see
 * tests/sdf-cull.test.ts): a union child is skipped only when its static lower bound (sdf/bounds.ts)
 * proves smin(best, child, k) === best; a subtracted tree (all lumens) only when atLeast() proves it
 * cannot cut into a; hard unions are visited nearest-first (min is order-independent). Displacement
 * is applied where |d| ≤ 4|amp| — the same rule as the batch evaluators (sdf/evalBatch,
 * meshing/evalDist), so scalar queries, CPU renders and meshes agree.
 *
 * Two evaluation forms, bit-identical (the same expressions in the same order, the same culling
 * decisions, the same cached culling terms):
 *  - the object walk (walkD, walkBelow, walkInfo) recurses over the compiled nodes themselves. They
 *    come in dozens of object shapes (one per primitive kind and optional field, plus the cached
 *    bounds), so every property read is a megamorphic lookup — most of the time of a query on a
 *    whole layer;
 *  - the twin (ev, below, info): a mirror of ONE shape per node (class Ev: an integer opcode, its
 *    children's twins, its operator parameter, and a primitive's box, culling slope, parameters and
 *    the constants of its distance function in a Float64Array), built lazily on the first visit. It
 *    computes exactly the expressions of prims.ts primDist and bounds.ts lowerBound / atLeast (the
 *    per-primitive constants such as b − a or |b − a|² are the same expressions, evaluated once):
 *    ≈ 1.5–1.7× faster on a whole layer in a fresh process, ≈ 1.8× once warm.
 *
 * The form is chosen per ROOT (the node passed to the exported functions), so that twins cost no
 * memory or time where they do not pay off: one-off pruned copies (tests/lib/cellPrune.ts makes one
 * per 8 mm cell, and prune() gives each fresh operator nodes) are often queried only a few times
 * each, and twins kept with them doubled the memory and GC time of a cell sweep.
 *  - Roots are counted in a small clock cache of the last ROOTS (256) roots queried. It holds STRONG
 *    references to them (and their private twins), but only for a while: a root is dropped when 256
 *    newer roots are queried, when AGE (32768) queries pass without it, and at the end of the
 *    synchronous job (a microtask), so the cache does not keep a dead tree alive after its burst of
 *    queries (module builds query hundreds of temporary fields). Nothing is stored on the nodes; a
 *    dropped root's count (once it reached HOT) is remembered in a WeakMap.
 *  - A root is walked for its first HOT (64) queries in the cache, then gets a PRIVATE twin of its
 *    operators, held by its cache entry and dropped with it. While the roots dropped from the cache had
 *    LONG (16) or more queries on average DURING THEIR STAY (a dense sweep, a test probing each cell
 *    many times), a root entering the cache gets its private twin at its first query instead; sparse
 *    sweeps (a few queries per root), and roots queried in turns too short to pay for a new twin (more
 *    roots in rotation than the cache holds), only walk, as before.
 *  - A root queried KEEP (65536) times in all is long-lived (a layer, a field of a module
 *    build): its twins are then KEPT with the nodes (a WeakMap, freed with the tree) and shared by
 *    every tree containing them (geometryOnly() copies, subtrees queried as roots, private twins).
 *  - Primitive twins are always kept with their primitive (one per primitive, at most the source
 *    trees' primitives): pruned copies share the source tree's primitives, so every copy reuses them.
 *
 * Like the cached culling bounds (bounds.ts cb / cs), the twins assume that a compiled tree is NOT
 * MODIFIED once it has been evaluated: a twin copies its node's parameters, child list, box, slope
 * and tissue / label ids, so a later change would give STALE DISTANCES, not only weaker culling.
 * Change a tree only before its first query (as registry.ts simplifyIntersections does), or build new
 * nodes (compile(), prune(), thicken / inflate do).
 *
 * Grid leaves (sdf/grid.ts) have point-dependent labels: walkInfo / info ask gridLid() for their label
 * id instead of the leaf's constant one (the tissue stays constant). Their distance is gridDist() in
 * both forms (the GRID twin calls it directly).
 *
 * Warp nodes (sdf/restMap.ts) evaluate their P-space child at M(x) (double precision) and scale it by
 * σ (o.s): σ·child(M(x)); tissue and label are the child's at M(x). evalBelow / atLeast pass the
 * child the threshold t with fl(σ·t) ≥ cap (restMap.ts warpThreshold). The identity map gives the
 * child's value bit for bit (M(x) = x, σ = 1, t = cap).
 */

// ───────────────────────── object walk ─────────────────────────

function walkD(n: CNode, x: number, y: number, z: number): number {
  if (isCPrim(n)) return primDist(n, x, y, z);
  switch (n.op) {
    case 'union': {
      const k = n.k, ch = n.ch;
      if (k === 0 && ch.length > 2 && ch.length <= MAX_FAN) return walkHard(ch, x, y, z);
      let best = walkD(ch[0], x, y, z);
      for (let i = 1; i < ch.length; i++) {
        const c = ch[i];
        if (lowerBound(c, x, y, z) - best >= k) continue;
        const d = walkD(c, x, y, z);
        if (k > 0) best = smin(best, d, k);
        else if (d < best) best = d;
      }
      return best;
    }
    case 'inter': {
      const k = n.k, ch = n.ch;
      let best = walkD(ch[0], x, y, z);
      for (let i = 1; i < ch.length; i++) {
        const d = walkD(ch[i], x, y, z);
        if (k > 0) best = smax(best, d, k);
        else if (d > best) best = d;
      }
      return best;
    }
    case 'sub': {
      const a = walkD(n.a, x, y, z);
      const b0 = n.b;
      // smax(a, −b, k) === a whenever b ≥ k − a
      if (atLeast(b0, x, y, z, n.k - a)) return a;
      const b = -walkD(b0, x, y, z);
      return n.k > 0 ? smax(a, b, n.k) : Math.max(a, b);
    }
    case 'shell': return Math.abs(walkD(n.ch, x, y, z)) - n.t;
    case 'offset': return walkD(n.ch, x, y, z) - n.r;
    case 'neg': return -walkD(n.ch, x, y, z);
    case 'disp': {
      const d = walkD(n.ch, x, y, z);
      // far from the surface the displacement is irrelevant (same cut-off as the batch evaluators)
      if (Math.abs(d) > Math.abs(n.amp) * 4 + 1e-9) return d;
      return d - n.amp * dispValue(n.fn, x, y, z, n.freq, n.axis[0], n.axis[1], n.axis[2], n.seed, d, n.amp);
    }
    case 'warp': {
      const m = warpMapOf(n);
      m.apply(x, y, z, WP, 0);
      const px = WP[0], py = WP[1], pz = WP[2];
      return m.scale(x, y, z, walkD(n.ch, px, py, pz), n.s);
    }
  }
}

/** Scratch for M(x) (read into locals before recursing). */
const WP = new Float64Array(3);

/*
 * Hard unions (min is exactly order-independent): visit children nearest-first by their lower bound
 * and stop as soon as the next bound cannot beat the running minimum (branch and bound). Smooth
 * unions must keep the authored order (a chain of smooth mins is not associative).
 */
const MAX_FAN = 16;
const lbPool: Float64Array[] = [];
let lbTop = 0;

function walkHard(ch: CNode[], x: number, y: number, z: number): number {
  const n = ch.length;
  const lb = lbPool[lbTop] ?? (lbPool[lbTop] = new Float64Array(MAX_FAN));
  lbTop++;
  for (let i = 0; i < n; i++) lb[i] = lowerBound(ch[i], x, y, z);
  let best = Infinity;
  for (;;) {
    let j = -1, m = Infinity;
    for (let i = 0; i < n; i++) if (lb[i] < m) { m = lb[i]; j = i; }
    if (j < 0 || m >= best) break;
    lb[j] = Infinity;
    const d = walkD(ch[j], x, y, z);
    if (d < best) best = d;
  }
  lbTop--;
  return best;
}

function walkBelow(n: CNode, x: number, y: number, z: number, cap: number): number {
  if (!(cap < Infinity)) return walkD(n, x, y, z);
  const lb = lowerBound(n, x, y, z);
  if (lb >= cap) return lb;
  if (isCPrim(n)) return primDist(n, x, y, z);
  switch (n.op) {
    case 'union': {
      const k = n.k, ch = n.ch;
      if (k > 0) return walkD(n, x, y, z);
      if (ch.length <= MAX_FAN) return walkHardBelow(ch, x, y, z, cap);
      // min over the children: each against the running minimum (exact below it; + slack: a child
      // reported "not below" must be provably ≥ best, see BELOW_SLACK)
      let best = cap;
      for (let i = 0; i < ch.length; i++) {
        const c = ch[i];
        if (lowerBound(c, x, y, z) >= best) continue;
        const d = walkBelow(c, x, y, z, best + BELOW_SLACK);
        if (d < best) best = d;
      }
      return best;
    }
    case 'inter': {
      // smax / max ≥ every child: one child not below the cap settles it; otherwise all are exact
      const k = n.k, ch = n.ch;
      let best = walkBelow(ch[0], x, y, z, cap);
      if (best >= cap) return best;
      for (let i = 1; i < ch.length; i++) {
        const d = walkBelow(ch[i], x, y, z, cap);
        if (d >= cap) return d;
        if (k > 0) best = smax(best, d, k);
        else if (d > best) best = d;
      }
      return best;
    }
    case 'sub': {
      const a = walkBelow(n.a, x, y, z, cap);
      if (a >= cap) return a; // smax(a, −b, k) ≥ a
      const b0 = n.b;
      if (atLeast(b0, x, y, z, n.k - a)) return a;
      const b = -walkD(b0, x, y, z);
      return n.k > 0 ? smax(a, b, n.k) : Math.max(a, b);
    }
    case 'warp': {
      // value < cap needs child < warpAtLeast(cap); a child "not below" that gives a value ≥ cap
      const m = warpMapOf(n);
      m.apply(x, y, z, WP, 0);
      const px = WP[0], py = WP[1], pz = WP[2];
      return m.scale(x, y, z, walkBelow(n.ch, px, py, pz, warpAtLeast(m, cap, n.s)), n.s);
    }
    default: return walkD(n, x, y, z);
  }
}

/** walkHard() starting from cap: exact when the minimum is below cap, otherwise cap. */
function walkHardBelow(ch: CNode[], x: number, y: number, z: number, cap: number): number {
  const n = ch.length;
  const lb = lbPool[lbTop] ?? (lbPool[lbTop] = new Float64Array(MAX_FAN));
  lbTop++;
  for (let i = 0; i < n; i++) lb[i] = lowerBound(ch[i], x, y, z);
  let best = cap;
  for (;;) {
    let j = -1, m = Infinity;
    for (let i = 0; i < n; i++) if (lb[i] < m) { m = lb[i]; j = i; }
    if (j < 0 || m >= best) break;
    lb[j] = Infinity;
    const d = walkBelow(ch[j], x, y, z, best + BELOW_SLACK);
    if (d < best) best = d;
  }
  lbTop--;
  return best;
}

function walkInfo(n: CNode, x: number, y: number, z: number, out: Info, keepInside: boolean): Info {
  if (isCPrim(n)) {
    out.d = primDist(n, x, y, z);
    out.tid = (n as CPrim).tid;
    out.lid = n.k === 'grid' ? gridLid(n, x, y, z) : (n as CPrim).lid;
    return out;
  }
  switch (n.op) {
    case 'union': {
      const k = n.k, ch = n.ch;
      walkInfo(ch[0], x, y, z, out, keepInside);
      if (ch.length === 1) return out;
      let best = out.d, tid = out.tid, lid = out.lid;
      const tmp = scratch();
      for (let i = 1; i < ch.length; i++) {
        const c = ch[i];
        if (lowerBound(c, x, y, z) - best >= k) continue;
        walkInfo(c, x, y, z, tmp, keepInside);
        if (tmp.d < best) { tid = tmp.tid; lid = tmp.lid; }
        best = k > 0 ? smin(best, tmp.d, k) : Math.min(best, tmp.d);
      }
      release();
      out.d = best; out.tid = tid; out.lid = lid;
      return out;
    }
    case 'inter': {
      const k = n.k, ch = n.ch;
      walkInfo(ch[0], x, y, z, out, keepInside);
      if (ch.length === 1) return out;
      let best = out.d, tid = out.tid, lid = out.lid;
      const tmp = scratch();
      for (let i = 1; i < ch.length; i++) {
        walkInfo(ch[i], x, y, z, tmp, keepInside);
        if (tmp.d > best) { tid = tmp.tid; lid = tmp.lid; }
        best = k > 0 ? smax(best, tmp.d, k) : Math.max(best, tmp.d);
      }
      release();
      out.d = best; out.tid = tid; out.lid = lid;
      return out;
    }
    case 'sub': {
      walkInfo(n.a, x, y, z, out, keepInside);
      const b0 = n.b;
      if (atLeast(b0, x, y, z, n.k - out.d)) return out;
      const a = out.d, ta = out.tid, la = out.lid;
      const tmp = walkInfo(b0, x, y, z, scratch(), keepInside);
      const b = -tmp.d;
      const d = n.k > 0 ? smax(a, b, n.k) : Math.max(a, b);
      if (b > a && !(keepInside && d < 0)) { out.tid = tmp.tid; out.lid = tmp.lid; } else { out.tid = ta; out.lid = la; }
      release();
      out.d = d;
      return out;
    }
    case 'shell': walkInfo(n.ch, x, y, z, out, keepInside); out.d = Math.abs(out.d) - n.t; return out;
    case 'offset': walkInfo(n.ch, x, y, z, out, keepInside); out.d -= n.r; return out;
    case 'neg': walkInfo(n.ch, x, y, z, out, keepInside); out.d = -out.d; return out;
    case 'disp': {
      walkInfo(n.ch, x, y, z, out, keepInside);
      if (Math.abs(out.d) > Math.abs(n.amp) * 4 + 1e-9) return out;
      out.d -= n.amp * dispValue(n.fn, x, y, z, n.freq, n.axis[0], n.axis[1], n.axis[2], n.seed, out.d, n.amp);
      return out;
    }
    case 'warp': {
      const m = warpMapOf(n);
      m.apply(x, y, z, WP, 0);
      const px = WP[0], py = WP[1], pz = WP[2];
      walkInfo(n.ch, px, py, pz, out, keepInside);
      out.d = m.scale(x, y, z, out.d, n.s);
      return out;
    }
  }
}

// ───────────────────────── twins ─────────────────────────

const SPHERE = 0, ELLIPSOID = 1, ELLIPSOID_M = 2, CAPSULE = 3, CONE = 4, BOX = 5, BOX_M = 6, TUBE = 7, PLANE = 8;
/** Sampled grids (sdf/grid.ts gridDist; point-dependent labels: gridLid). */
const GRID = 9;
/** Other primitives (torus, arc, cylinder, unknown or unusual data): prims.ts primDist. */
const PRIM_OTHER = 10;
const UNION = 11, INTER = 12, SUB = 13, SHELL = 14, OFFSET = 15, NEG = 16, DISP = 17, WARP = 18, OP_OTHER = 19;
/** First parameter slot of a primitive's numbers (0…5: its box, 6: its culling slope). */
const P = 7;
/** Numbers per tube segment: a (3), b − a (3), |b − a|², r0, r1 − r0, s0 + len0, len1 − len0. */
const SEG = 11;

const NO_EV: (Ev | null)[] = [];
const NO_F = new Float64Array(0);

class Ev {
  readonly src: CNode;
  readonly op: number;
  readonly prim: boolean;
  /** Primitives: box, slope, parameters and constants (see buildPrim); operators: NO_F. */
  readonly f: Float64Array;
  /** Operator parameter: k (union, inter, sub), t (shell), r (offset), the displacement cut-off (disp), σ (warp). */
  readonly k: number;
  /** Union: the smooth chain's drop chainDrop(n)·k (atLeast); disp: |amp|. */
  readonly k2: number;
  /** Number of children. */
  readonly n: number;
  /** Union evaluated nearest-first (hardUnion). */
  readonly hard: boolean;
  readonly tid: number;
  readonly lid: number;
  /** Kept with its node (EV); its children's twins are kept too. Else private to a cached root. */
  readonly keep: boolean;
  /** Children's twins, built on first use (see kid()). */
  readonly ch: (Ev | null)[];
  /** Static culling terms of an operator (bounds.ts cullBound, cached on the node too), on first use. */
  cb: Float64Array | null;
  /** Warp: its rest map (sdf/restMap.ts). */
  wm: RestMap | null;
  constructor(
    src: CNode, op: number, f: Float64Array, k: number, k2: number, n: number,
    hard: boolean, tid: number, lid: number, keep: boolean,
  ) {
    this.src = src;
    this.op = op;
    this.prim = op <= PRIM_OTHER;
    this.f = f;
    this.k = k;
    this.k2 = k2;
    this.n = n;
    this.hard = hard;
    this.tid = tid;
    this.lid = lid;
    this.keep = keep;
    this.ch = n ? new Array<Ev | null>(n).fill(null) : NO_EV;
    this.cb = null;
    this.wm = null;
  }
}

/** Kept twins (of long-lived trees). */
const EV = new WeakMap<CNode, Ev>();

/** Child i of e: its kept twin if there is one, else a new twin of e's kind. */
function kid(e: Ev, i: number): Ev {
  const s = e.src as unknown as { ch: CNode | CNode[]; a: CNode; b: CNode };
  const c = e.op === SUB ? (i === 0 ? s.a : s.b) : e.op === UNION || e.op === INTER ? (s.ch as CNode[])[i] : (s.ch as CNode);
  return (e.ch[i] = EV.get(c) ?? build(c, e.keep));
}

/**
 * A new twin of n. A primitive's twin is always kept: prune() copies share the leaves, so the cells of
 * a sweep share their primitives' twins (memory bounded by the source tree's primitives).
 */
function build(n: CNode, keep: boolean): Ev {
  if (isCPrim(n)) {
    const p = buildPrim(n);
    EV.set(n, p);
    return p;
  }
  const e = buildOp(n as COp, keep);
  if (keep) EV.set(n, e);
  return e;
}

function buildOp(o: COp, keep: boolean): Ev {
  switch (o.op) {
    case 'union': {
      const n = o.ch.length, k = o.k;
      // atLeast(): the smooth chain's drop below the minimum (bounds.ts)
      return new Ev(o, UNION, NO_F, k, k > 0 ? chainDrop(n) * k : 0, n, k === 0 && n > 2 && n <= MAX_FAN, 0, 0, keep);
    }
    case 'inter': return new Ev(o, INTER, NO_F, o.k, 0, o.ch.length, false, 0, 0, keep);
    case 'sub': return new Ev(o, SUB, NO_F, o.k, 0, 2, false, 0, 0, keep);
    case 'shell': return new Ev(o, SHELL, NO_F, o.t, 0, 1, false, 0, 0, keep);
    case 'offset': return new Ev(o, OFFSET, NO_F, o.r, 0, 1, false, 0, 0, keep);
    case 'neg': return new Ev(o, NEG, NO_F, 0, 0, 1, false, 0, 0, keep);
    // the displacement cut-off (evalD) and the bound's |amp| (atLeast)
    case 'disp': return new Ev(o, DISP, NO_F, Math.abs(o.amp) * 4 + 1e-9, Math.abs(o.amp), 1, false, 0, 0, keep);
    // σ and the rest map
    case 'warp': {
      const e = new Ev(o, WARP, NO_F, o.s, 0, 1, false, 0, 0, keep);
      e.wm = warpMapOf(o);
      return e;
    }
    default: return new Ev(o, OP_OTHER, NO_F, 0, 0, 0, false, 0, 0, keep);
  }
}

/** A primitive's numbers: its box and culling slope, then `n` parameter slots. */
function primNumbers(p: CPrim, n: number): Float64Array {
  const f = new Float64Array(P + n), bb = p.bb;
  f[0] = bb[0]; f[1] = bb[1]; f[2] = bb[2]; f[3] = bb[3]; f[4] = bb[4]; f[5] = bb[5];
  f[6] = p.cs ?? slopeOf(p);
  return f;
}

function buildPrim(p: CPrim): Ev {
  let op = PRIM_OTHER, f: Float64Array = NO_F;
  switch (p.k) {
    case 'sphere':
      op = SPHERE;
      f = primNumbers(p, 4);
      f[P] = p.c[0]; f[P + 1] = p.c[1]; f[P + 2] = p.c[2]; f[P + 3] = p.r;
      break;
    case 'ellipsoid': {
      const rx = p.r[0], ry = p.r[1], rz = p.r[2], m = p.m;
      op = m ? ELLIPSOID_M : ELLIPSOID;
      f = primNumbers(p, m ? 20 : 11);
      f[P] = p.c[0]; f[P + 1] = p.c[1]; f[P + 2] = p.c[2];
      f[P + 3] = rx; f[P + 4] = ry; f[P + 5] = rz;
      f[P + 6] = rx * rx; f[P + 7] = ry * ry; f[P + 8] = rz * rz;
      f[P + 9] = Math.min(rx, ry, rz); f[P + 10] = Math.max(rx, ry, rz);
      if (m) for (let i = 0; i < 9; i++) f[P + 11 + i] = m[i];
      break;
    }
    case 'capsule': {
      const ax = p.a[0], ay = p.a[1], az = p.a[2];
      const bax = p.b[0] - ax, bay = p.b[1] - ay, baz = p.b[2] - az;
      op = CAPSULE;
      f = primNumbers(p, 8);
      f[P] = ax; f[P + 1] = ay; f[P + 2] = az; f[P + 3] = bax; f[P + 4] = bay; f[P + 5] = baz;
      f[P + 6] = bax * bax + bay * bay + baz * baz; f[P + 7] = p.r;
      break;
    }
    case 'cone': {
      // prims.ts roundCone with the per-cone constants
      const ax = p.a[0], ay = p.a[1], az = p.a[2], bx = p.b[0], by = p.b[1], bz = p.b[2], r1 = p.ra, r2 = p.rb;
      const bax = bx - ax, bay = by - ay, baz = bz - az;
      const l2 = bax * bax + bay * bay + baz * baz;
      const rr = r1 - r2;
      const a2 = l2 - rr * rr;
      if (l2 < 1e-14 || a2 <= 0) {
        // degenerate: one sphere contains the other (the sphere expression)
        const big = r1 >= r2;
        op = SPHERE;
        f = primNumbers(p, 4);
        f[P] = big ? ax : bx; f[P + 1] = big ? ay : by; f[P + 2] = big ? az : bz; f[P + 3] = big ? r1 : r2;
      } else {
        op = CONE;
        f = primNumbers(p, 13);
        f[P] = ax; f[P + 1] = ay; f[P + 2] = az; f[P + 3] = bax; f[P + 4] = bay; f[P + 5] = baz;
        f[P + 6] = l2; f[P + 7] = rr; f[P + 8] = a2; f[P + 9] = 1 / l2; f[P + 10] = Math.sign(rr) * rr * rr;
        f[P + 11] = r1; f[P + 12] = r2;
      }
      break;
    }
    case 'box': {
      const m = p.m;
      op = m ? BOX_M : BOX;
      f = primNumbers(p, m ? 16 : 7);
      f[P] = p.c[0]; f[P + 1] = p.c[1]; f[P + 2] = p.c[2]; f[P + 3] = p.h[0]; f[P + 4] = p.h[1]; f[P + 5] = p.h[2];
      f[P + 6] = p.round ?? 0;
      if (m) for (let i = 0; i < 9; i++) f[P + 7 + i] = m[i];
      break;
    }
    case 'tube': {
      const pts = p.pts, rs = p.r, len = p.len;
      const amp = p.ringAmp ?? 0, per = p.ringPeriod ?? 1, s0 = p.s0 ?? 0;
      if (amp !== 0 && !len) break; // (primDist's own behaviour)
      const ns = pts.length - 1;
      op = TUBE;
      f = primNumbers(p, 4 + SEG * Math.max(ns, 0));
      // amp, period, segments, the cosine-free bound factor (see ev())
      f[P] = amp; f[P + 1] = per; f[P + 2] = ns; f[P + 3] = amp > 0 ? 1 + amp : 1;
      for (let i = 0, o = P + 4; i < ns; i++, o += SEG) {
        const a = pts[i], b = pts[i + 1];
        const bax = b[0] - a[0], bay = b[1] - a[1], baz = b[2] - a[2];
        f[o] = a[0]; f[o + 1] = a[1]; f[o + 2] = a[2]; f[o + 3] = bax; f[o + 4] = bay; f[o + 5] = baz;
        f[o + 6] = bax * bax + bay * bay + baz * baz;
        f[o + 7] = rs[i]; f[o + 8] = rs[i + 1] - rs[i];
        f[o + 9] = len ? s0 + len[i] : 0; f[o + 10] = len ? len[i + 1] - len[i] : 0;
      }
      break;
    }
    case 'plane':
      op = PLANE;
      f = primNumbers(p, 4);
      f[P] = p.n[0]; f[P + 1] = p.n[1]; f[P + 2] = p.n[2]; f[P + 3] = p.o;
      break;
    case 'grid':
      op = GRID;
      f = primNumbers(p, 0);
      break;
  }
  if (op === PRIM_OTHER) f = primNumbers(p, 0);
  return new Ev(p, op, f, 0, 0, 0, false, p.tid, p.lid, true);
}

// ── bounds (bounds.ts lowerBound / atLeast, the same expressions) ──
function lowerBoundE(e: Ev, x: number, y: number, z: number): number {
  if (e.prim) {
    const f = e.f;
    const dx = Math.max(f[0] - x, x - f[3], 0);
    const dy = Math.max(f[1] - y, y - f[4], 0);
    const dz = Math.max(f[2] - z, z - f[5], 0);
    const g2 = dx * dx + dy * dy + dz * dz;
    if (g2 === 0) return -Infinity;
    const s = f[6];
    return s > 0 ? s * Math.sqrt(g2) : -Infinity;
  }
  const t = e.cb ?? (e.cb = cullBound(e.src));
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

function atLeastE(e: Ev, x: number, y: number, z: number, T: number): boolean {
  if (lowerBoundE(e, x, y, z) >= T) return true;
  if (e.prim) return ev(e, x, y, z) >= T;
  const ch = e.ch, n = e.n;
  switch (e.op) {
    case UNION: {
      const t = e.k > 0 ? T + e.k2 : T;
      for (let i = 0; i < n; i++) if (!atLeastE(ch[i] ?? kid(e, i), x, y, z, t)) return false;
      return true;
    }
    case INTER: {
      for (let i = 0; i < n; i++) if (atLeastE(ch[i] ?? kid(e, i), x, y, z, T)) return true;
      return false;
    }
    case SUB: return atLeastE(ch[0] ?? kid(e, 0), x, y, z, T);
    case OFFSET: case SHELL: return atLeastE(ch[0] ?? kid(e, 0), x, y, z, T + e.k);
    case DISP: return atLeastE(ch[0] ?? kid(e, 0), x, y, z, T + e.k2);
    case WARP: {
      // value ≥ T wherever child ≥ warpAtLeast(T) (rounding included)
      e.wm!.apply(x, y, z, WP, 0);
      const px = WP[0], py = WP[1], pz = WP[2];
      return atLeastE(ch[0] ?? kid(e, 0), px, py, pz, warpAtLeast(e.wm!, T, e.k));
    }
    default: return false; // neg: no bound
  }
}

// ── distance ──
function ev(e: Ev, x: number, y: number, z: number): number {
  const f = e.f, ch = e.ch;
  switch (e.op) {
    // ── primitives: prims.ts primDist, the same expressions ──
    case SPHERE: {
      const dx = x - f[7], dy = y - f[8], dz = z - f[9];
      return Math.sqrt(dx * dx + dy * dy + dz * dz) - f[10];
    }
    case ELLIPSOID: case ELLIPSOID_M: {
      let dx = x - f[7], dy = y - f[8], dz = z - f[9];
      if (e.op === ELLIPSOID_M) {
        const lx = f[18] * dx + f[19] * dy + f[20] * dz;
        const ly = f[21] * dx + f[22] * dy + f[23] * dz;
        const lz = f[24] * dx + f[25] * dy + f[26] * dz;
        dx = lx; dy = ly; dz = lz;
      }
      const ax = dx / f[10], ay = dy / f[11], az = dz / f[12];
      const k0 = Math.sqrt(ax * ax + ay * ay + az * az);
      const bx = dx / f[13], by = dy / f[14], bz = dz / f[15];
      const k1 = Math.sqrt(bx * bx + by * by + bz * bz);
      if (k1 < 1e-12) return -f[16];
      const v = (k0 * (k0 - 1)) / k1;
      if (k0 > 1) { const sph = Math.sqrt(dx * dx + dy * dy + dz * dz) - f[17]; if (sph > v) return sph; }
      return v;
    }
    case CAPSULE: {
      const bax = f[10], bay = f[11], baz = f[12], bb = f[13];
      const pax = x - f[7], pay = y - f[8], paz = z - f[9];
      let h = bb > 0 ? (pax * bax + pay * bay + paz * baz) / bb : 0;
      h = h < 0 ? 0 : h > 1 ? 1 : h;
      const qx = pax - bax * h, qy = pay - bay * h, qz = paz - baz * h;
      return Math.sqrt(qx * qx + qy * qy + qz * qz) - f[14];
    }
    case CONE: {
      const bax = f[10], bay = f[11], baz = f[12], l2 = f[13], rr = f[14], a2 = f[15], il2 = f[16];
      const pax = x - f[7], pay = y - f[8], paz = z - f[9];
      const Y = pax * bax + pay * bay + paz * baz;
      const Z = Y - l2;
      const qx = pax * l2 - bax * Y, qy = pay * l2 - bay * Y, qz = paz * l2 - baz * Y;
      const x2 = qx * qx + qy * qy + qz * qz;
      const y2 = Y * Y * l2;
      const z2 = Z * Z * l2;
      const k = f[17] * x2;
      if (Math.sign(Z) * a2 * z2 > k) return Math.sqrt(x2 + z2) * il2 - f[19];
      if (Math.sign(Y) * a2 * y2 < k) return Math.sqrt(x2 + y2) * il2 - f[18];
      return (Math.sqrt(x2 * a2 * il2) + Y * rr) * il2 - f[18];
    }
    case BOX: case BOX_M: {
      let dx = x - f[7], dy = y - f[8], dz = z - f[9];
      if (e.op === BOX_M) {
        const lx = f[14] * dx + f[15] * dy + f[16] * dz;
        const ly = f[17] * dx + f[18] * dy + f[19] * dz;
        const lz = f[20] * dx + f[21] * dy + f[22] * dz;
        dx = lx; dy = ly; dz = lz;
      }
      const rr = f[13];
      const qx = Math.abs(dx) - f[10] + rr, qy = Math.abs(dy) - f[11] + rr, qz = Math.abs(dz) - f[12] + rr;
      const ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
      return Math.sqrt(ox * ox + oy * oy + oz * oz) + Math.min(Math.max(qx, qy, qz), 0) - rr;
    }
    case TUBE: {
      const amp = f[7], per = f[8], ns = f[9], ringMax = f[10];
      let best = Infinity;
      for (let s = 0, o = 11; s < ns; s++, o += SEG) {
        const bax = f[o + 3], bay = f[o + 4], baz = f[o + 5], bb = f[o + 6];
        const pax = x - f[o], pay = y - f[o + 1], paz = z - f[o + 2];
        let h = bb > 0 ? (pax * bax + pay * bay + paz * baz) / bb : 0;
        h = h < 0 ? 0 : h > 1 ? 1 : h;
        const qx = pax - bax * h, qy = pay - bay * h, qz = paz - baz * h;
        let r = f[o + 7] + f[o + 8] * h;
        const q = Math.sqrt(qx * qx + qy * qy + qz * qz);
        if (amp !== 0) {
          // the ring factor 1 + amp·ring (ring ∈ [0, 1]) is at most ringMax and rounding is monotonic:
          // with r ≥ 0, d ≥ q − r·ringMax, so a segment that cannot beat `best` skips the cosine
          if (r >= 0 && q - r * ringMax >= best) continue;
          r *= 1 + amp * ringShape((f[o + 9] + f[o + 10] * h) / per);
        }
        const d = q - r;
        if (d < best) best = d;
      }
      return best;
    }
    case PLANE: return x * f[7] + y * f[8] + z * f[9] - f[10];
    case GRID: return gridDist(e.src as CGrid, x, y, z);
    case PRIM_OTHER: return primDist(e.src as CPrim, x, y, z);
    // ── operators ──
    case UNION: {
      if (e.hard) return hardUnion(e, x, y, z);
      const k = e.k, n = e.n;
      let best = ev(ch[0] ?? kid(e, 0), x, y, z);
      for (let i = 1; i < n; i++) {
        const c = ch[i] ?? kid(e, i);
        if (lowerBoundE(c, x, y, z) - best >= k) continue;
        const d = ev(c, x, y, z);
        if (k > 0) {
          // smin(best, d, k), inlined (the hottest operator)
          let h = 0.5 + (0.5 * (d - best)) / k;
          h = h < 0 ? 0 : h > 1 ? 1 : h;
          best = d + (best - d) * h - k * h * (1 - h);
        } else if (d < best) best = d;
      }
      return best;
    }
    case INTER: {
      const k = e.k, n = e.n;
      let best = ev(ch[0] ?? kid(e, 0), x, y, z);
      for (let i = 1; i < n; i++) {
        const d = ev(ch[i] ?? kid(e, i), x, y, z);
        if (k > 0) {
          // smax(best, d, k), inlined
          let h = 0.5 - (0.5 * (d - best)) / k;
          h = h < 0 ? 0 : h > 1 ? 1 : h;
          best = d + (best - d) * h + k * h * (1 - h);
        } else if (d > best) best = d;
      }
      return best;
    }
    case SUB: {
      const k = e.k;
      const a = ev(ch[0] ?? kid(e, 0), x, y, z);
      const b0 = ch[1] ?? kid(e, 1);
      // smax(a, −b, k) === a whenever b ≥ k − a
      if (atLeastE(b0, x, y, z, k - a)) return a;
      const b = -ev(b0, x, y, z);
      return k > 0 ? smax(a, b, k) : Math.max(a, b);
    }
    case SHELL: return Math.abs(ev(ch[0] ?? kid(e, 0), x, y, z)) - e.k;
    case OFFSET: return ev(ch[0] ?? kid(e, 0), x, y, z) - e.k;
    case NEG: return -ev(ch[0] ?? kid(e, 0), x, y, z);
    case DISP: {
      const d = ev(ch[0] ?? kid(e, 0), x, y, z);
      // far from the surface the displacement is irrelevant (same cut-off as the batch evaluators)
      if (Math.abs(d) > e.k) return d;
      const s = e.src as Extract<COp, { op: 'disp' }>;
      return d - s.amp * dispValue(s.fn, x, y, z, s.freq, s.axis[0], s.axis[1], s.axis[2], s.seed, d, s.amp);
    }
    case WARP: {
      e.wm!.apply(x, y, z, WP, 0);
      const px = WP[0], py = WP[1], pz = WP[2];
      return e.wm!.scale(x, y, z, ev(ch[0] ?? kid(e, 0), px, py, pz), e.k);
    }
    default: return undefined as unknown as number; // unknown operator
  }
}

function hardUnion(e: Ev, x: number, y: number, z: number): number {
  const n = e.n, ch = e.ch;
  const lb = lbPool[lbTop] ?? (lbPool[lbTop] = new Float64Array(MAX_FAN));
  lbTop++;
  for (let i = 0; i < n; i++) lb[i] = lowerBoundE(ch[i] ?? kid(e, i), x, y, z);
  let best = Infinity;
  for (;;) {
    let j = -1, m = Infinity;
    for (let i = 0; i < n; i++) if (lb[i] < m) { m = lb[i]; j = i; }
    if (j < 0 || m >= best) break;
    lb[j] = Infinity;
    const d = ev(ch[j]!, x, y, z);
    if (d < best) best = d;
  }
  lbTop--;
  return best;
}

function below(e: Ev, x: number, y: number, z: number, cap: number): number {
  if (!(cap < Infinity)) return ev(e, x, y, z);
  const lb = lowerBoundE(e, x, y, z);
  if (lb >= cap) return lb;
  if (e.prim) return ev(e, x, y, z);
  const ch = e.ch, n = e.n;
  switch (e.op) {
    case UNION: {
      if (e.k > 0) return ev(e, x, y, z);
      if (n <= MAX_FAN) return hardUnionBelow(e, x, y, z, cap);
      // min over the children: each against the running minimum (exact below it; + slack: a child
      // reported "not below" must be provably ≥ best, see BELOW_SLACK)
      let best = cap;
      for (let i = 0; i < n; i++) {
        const c = ch[i] ?? kid(e, i);
        if (lowerBoundE(c, x, y, z) >= best) continue;
        const d = below(c, x, y, z, best + BELOW_SLACK);
        if (d < best) best = d;
      }
      return best;
    }
    case INTER: {
      // smax / max ≥ every child: one child not below the cap settles it; otherwise all are exact
      const k = e.k;
      let best = below(ch[0] ?? kid(e, 0), x, y, z, cap);
      if (best >= cap) return best;
      for (let i = 1; i < n; i++) {
        const d = below(ch[i] ?? kid(e, i), x, y, z, cap);
        if (d >= cap) return d;
        if (k > 0) best = smax(best, d, k);
        else if (d > best) best = d;
      }
      return best;
    }
    case SUB: {
      const k = e.k;
      const a = below(ch[0] ?? kid(e, 0), x, y, z, cap);
      if (a >= cap) return a; // smax(a, −b, k) ≥ a
      const b0 = ch[1] ?? kid(e, 1);
      if (atLeastE(b0, x, y, z, k - a)) return a;
      const b = -ev(b0, x, y, z);
      return k > 0 ? smax(a, b, k) : Math.max(a, b);
    }
    case WARP: {
      e.wm!.apply(x, y, z, WP, 0);
      const px = WP[0], py = WP[1], pz = WP[2];
      return e.wm!.scale(x, y, z, below(ch[0] ?? kid(e, 0), px, py, pz, warpAtLeast(e.wm!, cap, e.k)), e.k);
    }
    default: return ev(e, x, y, z);
  }
}

/** hardUnion() starting from cap: exact when the minimum is below cap, otherwise cap. */
function hardUnionBelow(e: Ev, x: number, y: number, z: number, cap: number): number {
  const n = e.n, ch = e.ch;
  const lb = lbPool[lbTop] ?? (lbPool[lbTop] = new Float64Array(MAX_FAN));
  lbTop++;
  for (let i = 0; i < n; i++) lb[i] = lowerBoundE(ch[i] ?? kid(e, i), x, y, z);
  let best = cap;
  for (;;) {
    let j = -1, m = Infinity;
    for (let i = 0; i < n; i++) if (lb[i] < m) { m = lb[i]; j = i; }
    if (j < 0 || m >= best) break;
    lb[j] = Infinity;
    const d = below(ch[j]!, x, y, z, best + BELOW_SLACK);
    if (d < best) best = d;
  }
  lbTop--;
  return best;
}

function info(e: Ev, x: number, y: number, z: number, out: Info, keepInside: boolean): Info {
  if (e.prim) {
    out.d = ev(e, x, y, z);
    out.tid = e.tid;
    out.lid = e.op === GRID ? gridLid(e.src as CGrid, x, y, z) : e.lid;
    return out;
  }
  const ch = e.ch, n = e.n;
  switch (e.op) {
    case UNION: {
      const k = e.k;
      info(ch[0] ?? kid(e, 0), x, y, z, out, keepInside);
      if (n === 1) return out;
      let best = out.d, tid = out.tid, lid = out.lid;
      const tmp = scratch();
      for (let i = 1; i < n; i++) {
        const c = ch[i] ?? kid(e, i);
        if (lowerBoundE(c, x, y, z) - best >= k) continue;
        info(c, x, y, z, tmp, keepInside);
        if (tmp.d < best) { tid = tmp.tid; lid = tmp.lid; }
        best = k > 0 ? smin(best, tmp.d, k) : Math.min(best, tmp.d);
      }
      release();
      out.d = best; out.tid = tid; out.lid = lid;
      return out;
    }
    case INTER: {
      const k = e.k;
      info(ch[0] ?? kid(e, 0), x, y, z, out, keepInside);
      if (n === 1) return out;
      let best = out.d, tid = out.tid, lid = out.lid;
      const tmp = scratch();
      for (let i = 1; i < n; i++) {
        info(ch[i] ?? kid(e, i), x, y, z, tmp, keepInside);
        if (tmp.d > best) { tid = tmp.tid; lid = tmp.lid; }
        best = k > 0 ? smax(best, tmp.d, k) : Math.max(best, tmp.d);
      }
      release();
      out.d = best; out.tid = tid; out.lid = lid;
      return out;
    }
    case SUB: {
      const k = e.k;
      info(ch[0] ?? kid(e, 0), x, y, z, out, keepInside);
      const b0 = ch[1] ?? kid(e, 1);
      if (atLeastE(b0, x, y, z, k - out.d)) return out;
      const a = out.d, ta = out.tid, la = out.lid;
      const tmp = info(b0, x, y, z, scratch(), keepInside);
      const b = -tmp.d;
      const d = k > 0 ? smax(a, b, k) : Math.max(a, b);
      if (b > a && !(keepInside && d < 0)) { out.tid = tmp.tid; out.lid = tmp.lid; } else { out.tid = ta; out.lid = la; }
      release();
      out.d = d;
      return out;
    }
    case SHELL: info(ch[0] ?? kid(e, 0), x, y, z, out, keepInside); out.d = Math.abs(out.d) - e.k; return out;
    case OFFSET: info(ch[0] ?? kid(e, 0), x, y, z, out, keepInside); out.d -= e.k; return out;
    case NEG: info(ch[0] ?? kid(e, 0), x, y, z, out, keepInside); out.d = -out.d; return out;
    case DISP: {
      info(ch[0] ?? kid(e, 0), x, y, z, out, keepInside);
      if (Math.abs(out.d) > e.k) return out;
      const s = e.src as Extract<COp, { op: 'disp' }>;
      out.d -= s.amp * dispValue(s.fn, x, y, z, s.freq, s.axis[0], s.axis[1], s.axis[2], s.seed, out.d, s.amp);
      return out;
    }
    case WARP: {
      e.wm!.apply(x, y, z, WP, 0);
      const px = WP[0], py = WP[1], pz = WP[2];
      info(ch[0] ?? kid(e, 0), px, py, pz, out, keepInside);
      out.d = e.wm!.scale(x, y, z, out.d, e.k);
      return out;
    }
    default: return undefined as unknown as Info; // unknown operator
  }
}

// ───────────────────────── which form: per root ─────────────────────────

/** Queries on a cached root before it gets a (private) twin (while roots are short-lived, see LONG). */
const HOT = 64;
/**
 * While the roots dropped from the cache had LONG or more queries on average during their stay in it
 * (a running mean), a root entering the cache gets its twin at its first query: the build (≈ the cost
 * of a few walked queries) is then paid back many times over. Below that (a sparse sweep over pruned
 * copies: 1–8 queries each; more roots queried in turn than the cache holds) roots are walked until
 * HOT, like the old core. The mean counts the queries of a STAY, not a root's total: a root that was
 * hot once but now comes back for a query or two must not get a new twin every time it comes back.
 */
const LONG = 16;
/** Queries on a root after which its twins are kept with its nodes. */
const KEEP = 1 << 16;
/** Roots counted at a time (a clock cache). */
const ROOTS = 256;
/** Queries between two ageing passes: a root not queried since the previous pass is dropped. */
const AGE = 1 << 15;

const slotOf = new Map<CNode, number>();
const rNode: (CNode | null)[] = new Array<CNode | null>(ROOTS).fill(null);
const rEv: (Ev | null)[] = new Array<Ev | null>(ROOTS).fill(null);
/** Queries on the root (KEEP: its twin is kept). */
const rCount = new Int32Array(ROOTS);
/** The count at which the slot's root gets a twin (set when it is claimed). */
const rHot = new Int32Array(ROOTS);
/** The root's count when it was claimed (its queries during this stay: rCount − rBase). */
const rBase = new Int32Array(ROOTS);
/** Clock reference bits. */
const rUsed = new Uint8Array(ROOTS);
/** Queried since the last ageing pass. */
const rAge = new Uint8Array(ROOTS);
/** Counts (HOT or more) of roots dropped from the cache, so a root queried again goes on counting to KEEP. */
const past = new WeakMap<CNode, number>();
/** Running mean (weight 1/16) of the queries of the roots dropped from the cache during their stay, each capped at 1024. */
let life = 0;
let rFill = 0, rHand = 0, tick = 0, armed = false;
/** The root of the last query and its slot. */
let curN: CNode | null = null, curS = 0;

/** The twin to evaluate root n with (null: the object walk); counts the query. */
function pick(n: CNode): Ev | null {
  if (n !== curN) {
    const s = slotOf.get(n);
    curS = s === undefined ? claim(n) : s;
    curN = n;
    rUsed[curS] = 1;
    rAge[curS] = 1;
  }
  if (++tick === AGE) age();
  const s = curS, c = rCount[s] + 1;
  if (c > KEEP) return rEv[s];
  rCount[s] = c;
  if (c < rHot[s]) return null;
  if (c < KEEP) return rEv[s] ?? (rEv[s] = build(n, false));
  // long-lived: twins kept with the nodes (shared with other trees; the private one is dropped)
  return (rEv[s] = EV.get(n) ?? build(n, true));
}

/** A cache slot for root n (evicts the least recently used root by the clock). */
function claim(n: CNode): number {
  if (!armed && typeof queueMicrotask === 'function') { armed = true; queueMicrotask(endJob); }
  let s: number;
  if (rFill < ROOTS) s = rFill++;
  else {
    while (rUsed[rHand]) { rUsed[rHand] = 0; rHand = rHand + 1 === ROOTS ? 0 : rHand + 1; }
    s = rHand;
    rHand = rHand + 1 === ROOTS ? 0 : rHand + 1;
    if (rNode[s] !== null) drop(s);
  }
  slotOf.set(n, s);
  rNode[s] = n;
  const e = EV.get(n);
  rEv[s] = e ?? null;
  const c = e ? KEEP : past.get(n) ?? 0;
  rCount[s] = c;
  rBase[s] = c;
  rHot[s] = c + (life >= LONG ? 1 : HOT);
  return s;
}

/** Empties slot s: the cache no longer holds its root or the root's private twin. */
function drop(s: number): void {
  const n = rNode[s]!, c = rCount[s], b = rBase[s];
  slotOf.delete(n);
  if (c >= HOT && c < KEEP) past.set(n, c);
  // (a root kept when it was claimed is not counted: its queries are not, see pick())
  if (b < KEEP) { const q = c - b; life += ((q < 1024 ? q : 1024) - life) / 16; }
  rNode[s] = null;
  rEv[s] = null;
  rCount[s] = 0;
  rUsed[s] = 0;
  rAge[s] = 0;
}

/** Every AGE queries: drops the roots not queried since the previous pass (but the current one). */
function age(): void {
  tick = 0;
  for (let s = 0; s < rFill; s++) {
    if (rAge[s] || s === curS) rAge[s] = 0;
    else if (rNode[s] !== null) drop(s);
  }
}

/** At the end of the synchronous job that claimed a root (a microtask): empties the cache. */
function endJob(): void {
  armed = false;
  for (let s = 0; s < rFill; s++) if (rNode[s] !== null) drop(s);
  rFill = 0;
  rHand = 0;
  curN = null;
}

// ───────────────────────── public API ─────────────────────────

export function evalD(n: CNode, x: number, y: number, z: number): number {
  const e = pick(n);
  return e === null ? walkD(n, x, y, z) : ev(e, x, y, z);
}

/**
 * evalD(n) where it is below `cap` — bit-identical — and otherwise SOME value ≥ cap (a lower bound,
 * a partial result): the caller only learns that the value is not below cap. Branch and bound for
 * the nearest of several trees (AnatomyRuntime.free / region: the best value so far is the cap of
 * the next tree): nodes whose static lower bound reaches the cap are not evaluated, hard unions
 * evaluate their children against the running minimum, a subtraction (or an intersection) whose
 * minuend (a child) is not below the cap is not below it either (smax ≥ max), so the lumens are not
 * evaluated for a layer that is farther than the cap anyway. Smooth unions, offsets etc. evaluate
 * exactly (evalD). The ≥-cap results may exceed the true value by rounding (an ulp of smax), so a
 * caller comparing them with a value v passes cap = v + a small slack (see BELOW_SLACK) — as the
 * hard unions here do with their running minimum.
 */
export function evalBelow(n: CNode, x: number, y: number, z: number, cap: number): number {
  const e = pick(n);
  return e === null ? walkBelow(n, x, y, z, cap) : below(e, x, y, z, cap);
}

/**
 * Slack for evalBelow caps (m): a result reported as "not below cap" may exceed the true value by a
 * few ulps (smax(a, −b) rounds to within an ulp of a), so min-queries pass cap = best + BELOW_SLACK —
 * the values below `best` are then exact, and the rest provably ≥ best.
 */
export const BELOW_SLACK = 1e-9;

export function smin(a: number, b: number, k: number): number {
  let h = 0.5 + (0.5 * (b - a)) / k;
  h = h < 0 ? 0 : h > 1 ? 1 : h;
  return b + (a - b) * h - k * h * (1 - h);
}
export function smax(a: number, b: number, k: number): number {
  let h = 0.5 - (0.5 * (b - a)) / k;
  h = h < 0 ? 0 : h > 1 ? 1 : h;
  return b + (a - b) * h + k * h * (1 - h);
}

/** Result of an info query: distance + dominant tissue id + dominant label id. */
export interface Info { d: number; tid: number; lid: number }

// Scratch Info records for evalInfo's recursion (one per nesting level, reused: no per-call garbage).
const infoStack: Info[] = [];
let infoTop = 0;
function scratch(): Info {
  let s = infoStack[infoTop];
  if (!s) infoStack[infoTop] = s = { d: 0, tid: 0, lid: 0 };
  infoTop++;
  return s;
}
function release(): void { infoTop--; }

/**
 * Distance + dominant tissue/label. With `keepInside`, a subtraction whose result is inside the
 * solid keeps the minuend's tissue/label even where the subtracted part is nearer — use it for
 * REGION names ("which cavity am I in"), not for surface materials.
 */
export function evalInfo(
  n: CNode, x: number, y: number, z: number, out: Info = { d: 0, tid: 0, lid: 0 }, keepInside = false,
): Info {
  const e = pick(n);
  return e === null ? walkInfo(n, x, y, z, out, keepInside) : info(e, x, y, z, out, keepInside);
}

/** Gradient (unnormalised direction of increasing distance) via tetrahedral differences. */
export function gradient(n: CNode, x: number, y: number, z: number, eps = 1e-4): V3 {
  const a = evalD(n, x + eps, y - eps, z - eps);
  const b = evalD(n, x - eps, y - eps, z + eps);
  const c = evalD(n, x - eps, y + eps, z - eps);
  const d = evalD(n, x + eps, y + eps, z + eps);
  const gx = a - b - c + d, gy = -a - b + c + d, gz = -a + b - c + d;
  const l = Math.hypot(gx, gy, gz) || 1;
  return [gx / l, gy / l, gz / l];
}

/** Sphere-trace a ray; returns hit distance t or -1. */
export function raymarch(
  n: CNode, o: V3, dir: V3, tMax: number, eps: number, maxSteps = 256,
): number {
  let t = 0;
  for (let i = 0; i < maxSteps && t < tMax; i++) {
    const d = evalD(n, o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t);
    if (d < eps * Math.max(1, t * 0.002 / eps)) return t;
    t += Math.max(d * 0.9, eps * 0.5);
  }
  return -1;
}
