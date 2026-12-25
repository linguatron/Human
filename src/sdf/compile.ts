/**
 * Compile an authoring SdfNode tree into the evaluation form (CNode):
 *  - resolve tissue/label keys to numeric ids (outermost `tag` wins, otherwise leaf's own, otherwise default)
 *  - drop `tag` nodes (a label-only tag leaves its marker `lo` on the top of the compiled subtree;
 *    sdf/geometry.ts derives the geometry-only / material trees from it)
 *  - split long tubes into short leaves (better culling)
 *  - flatten nested unions with identical k and group large unions into a BVH
 *  - attach conservative bounding boxes to every node
 *  - re-express ellipsoids whose matrix is not a rotation (sheared / scaled frames) by their
 *    principal axes: the same solid, but a proper rotation, so bounds and distance estimates hold
 *  - grid leaves: resolve the palette of label keys to label ids (lids) and copy the asset's certified
 *    Lipschitz bound (L); the grid must be registered (sdf/grid.ts) before compiling
 *  - warp nodes: σ and the Lipschitz bound of W from the registered rest map (sdf/restMap.ts), the S box
 *    of the compiled (P-space) subtree
 */
import type { SdfNode, CNode, CPrim, COp, Box, V3, Tube, M3, LabelOnly, CFiber, Prim, GridPrim } from './types';
import { isPrim, isCPrim, INF_BOX } from './types';
import { boxUnion, boxInter, boxExpand, dist, m3orthoError, m3inverse, m3transpose, symEigen3 } from './math';
import { compileFiber, finishFiber, leafAxisFiber, EACH_LEAF } from './fiber';
import { TISSUE_FIBERS, type TissueFiber } from './tissueFibers';
import { getGrid, placedBox } from './grid';
import { getRestMap, makeWarp } from './restMap';

export interface Resolver {
  tissue(key: string | undefined): number;
  label(key: string | undefined): number;
}

export interface CompileOptions {
  /** Default tissue key when nothing specifies one. */
  defaultTissue?: string;
  /** Max segments per tube leaf. */
  tubeChunk?: number;
  /** Max children per union group before BVH grouping. */
  maxUnionFanout?: number;
  /**
   * Fibre direction of leaves outside every fiber() subtree, by tissue key (see FiberSpec; a function
   * may decide per leaf). Default: TISSUE_FIBERS (sdf/tissueFibers.ts: myocardium, diaphragm);
   * {} for none.
   */
  fiberDefaults?: Record<string, TissueFiber>;
}

const TUBE_CHUNK = 6;
const FANOUT = 6;

export function compile(root: SdfNode, res: Resolver, opts: CompileOptions = {}): CNode {
  const tubeChunk = opts.tubeChunk ?? TUBE_CHUNK;
  const fanout = opts.maxUnionFanout ?? FANOUT;
  const fiberDefaults = opts.fiberDefaults ?? TISSUE_FIBERS;
  // compiled tissue defaults: one record per spec object, shared by all its leaves
  const defCache = new Map<object, CFiber | null>();

  /** Fibre of a leaf outside every fiber() subtree: its tissue's default. */
  function defaultFiber(p: Prim, t: string | undefined, l: string | undefined): CFiber | null {
    if (!t) return null;
    const d = fiberDefaults[t];
    const s = typeof d === 'function' ? d(p, l) : d;
    if (s === undefined) return null;
    if (s === 'axis' || s === 'each') return leafAxisFiber(p);
    let c = defCache.get(s);
    if (c === undefined) {
      c = compileFiber(s, p);
      if (c) finishFiber(c, primBox({ ...p, tid: 0, lid: 0, bb: INF_BOX } as CPrim));
      defCache.set(s, c);
    }
    return c;
  }

  // fb: fibre of the innermost enclosing fiber() (EACH_LEAF: per leaf axis; undefined: none)
  function rec(
    n: SdfNode, ovT: string | undefined, ovL: string | undefined, defT: string | undefined, defL: string | undefined,
    fb?: CFiber,
  ): CNode {
    if (isPrim(n)) {
      const tk = ovT ?? n.t ?? defT;
      const tid = res.tissue(tk);
      const lid = res.label(ovL ?? n.l ?? defL);
      const each = fb === EACH_LEAF;
      const f = each ? leafAxisFiber(n) : fb ?? defaultFiber(n, tk, ovL ?? n.l ?? defL);
      // (a leaf with its own record under 'each' is a fibre source of its own: FiberMark.fs)
      if (n.k === 'tube') return compileTube(n, tid, lid, tubeChunk, f, each);
      if (n.k === 'grid') return compileGrid(n, tid, lid, ovL !== undefined, res, f, each);
      const { t: _t, l: _l, ...rest } = n as typeof n & { t?: string; l?: string };
      const p = { ...rest, tid, lid, bb: [0, 0, 0, 0, 0, 0] as Box } as CPrim;
      if (f) { p.fb = f; if (each) p.fs = f; }
      if (p.k === 'ellipsoid' && p.m) orthonormalizeEllipsoid(p);
      p.bb = primBox(p);
      return p;
    }
    switch (n.op) {
      case 'tag': {
        // fibres: the innermost fiber() wins ('axis' without an axis leaf keeps the enclosing one)
        const own = n.fb !== undefined ? compileFiber(n.fb, n.ch) : null;
        const f = own ?? fb;
        // outermost override wins: only set if no override yet
        const c = rec(n.ch, ovT ?? n.t, ovL ?? n.l, defT, defL, f);
        // what the spec left open comes from the subtree's bounds (origin, fan pole, ring radius);
        // the subtree is a fibre source (see FiberMark.fs)
        if (own && own !== EACH_LEAF) {
          // (records live in the space of their leaves: below a warp that is P, the child's box)
          finishFiber(own, !isCPrim(c) && c.op === 'warp' ? c.ch.bb : c.bb);
          c.fs = own;
        }
        // label-only: the compiled top of the subtree carries the marker ('tissue' wins over 'label'
        // when nested: the stronger contract of the two). Compiled nodes are fresh objects, so
        // marking does not leak into other subtrees.
        if (n.lo) markLabelOnly(c, n.lo);
        return c;
      }
      case 'union': {
        const k = n.k ?? 0;
        const kids: CNode[] = [];
        for (const c of n.ch) {
          const cc = rec(c, ovT, ovL, defT, defL, fb);
          // flatten nested unions with the same blend radius (a label-only union passes its marker
          // to its children: dropping them one by one equals dropping the union; a fibre source
          // stays a node of its own)
          if (!isCPrim(cc) && cc.op === 'union' && cc.k === k && !cc.fs) {
            if (cc.lo) for (const g of cc.ch) markLabelOnly(g, cc.lo);
            kids.push(...cc.ch);
          } else kids.push(cc);
        }
        return makeUnion(kids, k, fanout);
      }
      case 'inter': {
        const k = n.k ?? 0;
        const ch = n.ch.map((c) => rec(c, ovT, ovL, defT, defL, fb));
        // fibreless operands clip fibre-bearing ones: their surfaces show the clipped fibres
        if (ch.some(hasFiber)) for (const c of ch) if (!hasFiber(c)) markClip(c);
        let bb = ch[0].bb;
        for (let i = 1; i < ch.length; i++) bb = boxInter(bb, ch[i].bb);
        return { op: 'inter', ch, k, bb: boxExpand(bb, k * 0.25) };
      }
      case 'sub': {
        const k = n.k ?? 0;
        const a = rec(n.a, ovT, ovL, defT, defL, fb);
        const b = rec(n.b, ovT, ovL, defT, defL, fb);
        // a fibreless cutter's walls show the fibres of what it cuts
        if (hasFiber(a) && !hasFiber(b)) markClip(b);
        return { op: 'sub', a, b, k, bb: boxExpand(a.bb, k * 0.25) };
      }
      case 'shell': {
        const ch = rec(n.ch, ovT, ovL, defT, defL, fb);
        return { op: 'shell', ch, t: n.t, bb: boxExpand(ch.bb, n.t) };
      }
      case 'offset': {
        const ch = rec(n.ch, ovT, ovL, defT, defL, fb);
        return { op: 'offset', ch, r: n.r, bb: boxExpand(ch.bb, Math.max(n.r, 0)) };
      }
      case 'neg': {
        const ch = rec(n.ch, ovT, ovL, defT, defL, fb);
        return { op: 'neg', ch, bb: INF_BOX };
      }
      case 'disp': {
        const ch = rec(n.ch, ovT, ovL, defT, defL, fb);
        return {
          op: 'disp', ch, fn: n.fn, amp: n.amp, freq: n.freq,
          axis: n.axis ?? [0, 1, 0], seed: n.seed ?? 0, ...(n.sink ? { sid: res.tissue(n.sink) } : {}), bb: boxExpand(ch.bb, Math.abs(n.amp)),
        };
      }
      case 'warp': {
        // the subtree compiles in P as usual (tags, labels and fibre records pass through); the node
        // carries σ, the Lipschitz bound of W and its S box (sdf/restMap.ts)
        const ch = rec(n.ch, ovT, ovL, defT, defL, fb);
        return makeWarp(ch, getRestMap(n.map)) as CNode;
      }
    }
  }
  return rec(root, undefined, undefined, opts.defaultTissue, undefined);
}

/** Whether a compiled subtree has a leaf with a fibre record (memoised per node). */
const HAS_FIBER = new WeakMap<object, boolean>();
function hasFiber(n: CNode): boolean {
  if (isCPrim(n)) return !!n.fb;
  let r = HAS_FIBER.get(n);
  if (r === undefined) {
    const o = n as COp;
    switch (o.op) {
      case 'union': case 'inter': r = o.ch.some(hasFiber); break;
      case 'sub': r = hasFiber(o.a) || hasFiber(o.b); break;
      default: r = hasFiber(o.ch);
    }
    HAS_FIBER.set(n, r);
  }
  return r;
}

/** Mark the leaves of a fibreless clipping subtree (FiberMark.fc). Compiled leaves are fresh objects. */
function markClip(n: CNode): void {
  if (isCPrim(n)) { if (!n.fb) n.fc = 1; return; }
  const o = n as COp;
  switch (o.op) {
    case 'union': case 'inter': for (const c of o.ch) markClip(c); break;
    case 'sub': markClip(o.a); markClip(o.b); break;
    default: markClip(o.ch);
  }
}

/** Set the label-only marker of a compiled node ('tissue' is kept over 'label'). */
function markLabelOnly(n: CNode, lo: LabelOnly): void {
  if (n.lo !== 'tissue') n.lo = lo;
}

function makeUnion(kids: CNode[], k: number, fanout: number): CNode {
  if (kids.length === 1) return kids[0];
  if (kids.length <= fanout) {
    let bb = kids[0].bb;
    for (let i = 1; i < kids.length; i++) bb = boxUnion(bb, kids[i].bb);
    return { op: 'union', ch: kids, k, bb: boxExpand(bb, k * 0.25) };
  }
  // BVH grouping: split along the longest axis of centroid bounds at the median.
  // Unbounded children (planes, complements) stay at the top level.
  const bounded = kids.filter((c) => c.bb[3] - c.bb[0] < 1e8);
  const unbounded = kids.filter((c) => c.bb[3] - c.bb[0] >= 1e8);
  const groups = splitGroups(bounded, fanout);
  const ch: CNode[] = groups.map((g) => makeUnion(g, k, fanout));
  ch.push(...unbounded);
  let bb = ch[0].bb;
  for (let i = 1; i < ch.length; i++) bb = boxUnion(bb, ch[i].bb);
  return { op: 'union', ch, k, bb: boxExpand(bb, k * 0.25) };
}

function splitGroups(items: CNode[], fanout: number): CNode[][] {
  if (items.length <= fanout) return items.map((i) => [i]);
  // recursive binary split until we have ≤ fanout groups, each group then recursed by makeUnion
  let groups: CNode[][] = [items];
  while (groups.length < fanout) {
    // split the largest group
    let gi = 0;
    for (let i = 1; i < groups.length; i++) if (groups[i].length > groups[gi].length) gi = i;
    const g = groups[gi];
    if (g.length <= 1) break;
    const cen = g.map((c) => [(c.bb[0] + c.bb[3]) / 2, (c.bb[1] + c.bb[4]) / 2, (c.bb[2] + c.bb[5]) / 2] as V3);
    let axis = 0, best = -1;
    for (let a = 0; a < 3; a++) {
      let lo = Infinity, hi = -Infinity;
      for (const c of cen) { lo = Math.min(lo, c[a]); hi = Math.max(hi, c[a]); }
      if (hi - lo > best) { best = hi - lo; axis = a; }
    }
    const idx = g.map((_, i) => i).sort((i, j) => cen[i][axis] - cen[j][axis]);
    const half = Math.floor(idx.length / 2);
    const A = idx.slice(0, half).map((i) => g[i]);
    const B = idx.slice(half).map((i) => g[i]);
    groups.splice(gi, 1, A, B);
  }
  return groups;
}

function compileTube(n: Tube, tid: number, lid: number, chunk: number, fb: CFiber | null, source = false): CNode {
  const pts = n.pts, r = n.r;
  // cumulative arc length
  const len: number[] = [0];
  for (let i = 1; i < pts.length; i++) len.push(len[i - 1] + dist(pts[i - 1], pts[i]));
  const s0 = n.s0 ?? 0;
  const leaves: CNode[] = [];
  if (pts.length === 1) {
    const p: CPrim = { k: 'sphere', c: pts[0], r: r[0], tid, lid, bb: [0, 0, 0, 0, 0, 0] } as CPrim;
    if (fb) { p.fb = fb; if (source) p.fs = fb; }
    p.bb = primBox(p);
    return p;
  }
  for (let i = 0; i < pts.length - 1; i += chunk) {
    const j = Math.min(i + chunk, pts.length - 1);
    const sp = pts.slice(i, j + 1), sr = r.slice(i, j + 1), sl = len.slice(i, j + 1);
    const leaf = {
      k: 'tube', pts: sp, r: sr, len: sl.map((x) => x - sl[0]), s0: s0 + sl[0],
      ringAmp: n.ringAmp ?? 0, ringPeriod: n.ringPeriod ?? 1, tid, lid, ...(n.fine ? { fine: n.fine } : {}), bb: [0, 0, 0, 0, 0, 0] as Box,
    } as CPrim;
    if (fb) { leaf.fb = fb; if (source) leaf.fs = fb; }
    leaf.bb = primBox(leaf);
    leaves.push(leaf);
  }
  return makeUnion(leaves, 0, FANOUT);
}

/**
 * A grid leaf: the palette resolved to label ids (slot 0 and empty keys: the leaf's own label; an
 * enclosing tag's label overrides the whole palette), the asset's Lipschitz bound, its box.
 */
function compileGrid(
  n: GridPrim, tid: number, lid: number, labelOverride: boolean, res: Resolver, fb: CFiber | null, source: boolean,
): CNode {
  const g = getGrid(n.id);
  if (n.m && !(m3orthoError(n.m) < 1e-9)) throw new Error(`grid '${n.id}': m must be orthonormal`);
  const p = { k: 'grid', id: n.id, tid, lid, bb: [0, 0, 0, 0, 0, 0] as Box, L: g.L } as Extract<CPrim, { k: 'grid' }>;
  if (n.at) p.at = n.at;
  if (n.m) p.m = n.m;
  const keys = n.pal ?? g.palette;
  if (!labelOverride && keys.length > 1 && keys.some((k, i) => i > 0 && !!k)) {
    p.lids = keys.map((k, i) => (i === 0 || !k ? lid : res.label(k)));
  }
  if (fb) { p.fb = fb; if (source) p.fs = fb; }
  p.bb = primBox(p);
  return p;
}

// ───────── primitive frames ─────────
/** Tolerance for treating a world→local matrix as a rotation. */
const ORTHO_EPS = 1e-9;

/**
 * An ellipsoid {p : |m(p − c) / r| ≤ 1} with a general (non-rotation) m is still an ellipsoid:
 * c + A·u, |u| ≤ 1, A = m⁻¹·diag(r). Replace m, r by its principal frame (A·Aᵀ = U·diag(r'²)·Uᵀ,
 * m' = Uᵀ): exactly the same solid, and the distance estimate / bounds assume a rotation.
 */
function orthonormalizeEllipsoid(p: Extract<CPrim, { k: 'ellipsoid' }>): void {
  const m = p.m!;
  if (m3orthoError(m) < ORTHO_EPS) return;
  const inv = m3inverse(m);
  if (!inv) return; // degenerate frame: leave it (bounds treat it as unbounded)
  const r = p.r;
  const A: M3 = [
    inv[0] * r[0], inv[1] * r[1], inv[2] * r[2],
    inv[3] * r[0], inv[4] * r[1], inv[5] * r[2],
    inv[6] * r[0], inv[7] * r[1], inv[8] * r[2],
  ];
  const AAt = [0, 0, 0, 0, 0, 0, 0, 0, 0] as M3;
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      AAt[i * 3 + j] = A[i * 3] * A[j * 3] + A[i * 3 + 1] * A[j * 3 + 1] + A[i * 3 + 2] * A[j * 3 + 2];
  const { val, vec } = symEigen3(AAt);
  const rr: V3 = [Math.sqrt(Math.max(val[0], 0)), Math.sqrt(Math.max(val[1], 0)), Math.sqrt(Math.max(val[2], 0))];
  if (!(rr[0] > 0 && rr[1] > 0 && rr[2] > 0)) return;
  p.r = rr;
  p.m = vec;
}

/** Local→world linear map of a frame: mᵀ for rotations, m⁻¹ otherwise (null = degenerate). */
function localToWorld(m: M3): M3 | null {
  return m3orthoError(m) < ORTHO_EPS ? m3transpose(m) : m3inverse(m);
}

// ───────── primitive bounds ─────────
const HUGE: V3 = [1e9, 1e9, 1e9];

function rotExtent(m: M3 | undefined, h: V3): V3 {
  // world half-extent of a local box with half sizes h: e_i = Σ_j |R_ij| h_j, R = local→world
  if (!m) return h;
  const R = localToWorld(m);
  if (!R) return HUGE;
  return [
    Math.abs(R[0]) * h[0] + Math.abs(R[1]) * h[1] + Math.abs(R[2]) * h[2],
    Math.abs(R[3]) * h[0] + Math.abs(R[4]) * h[1] + Math.abs(R[5]) * h[2],
    Math.abs(R[6]) * h[0] + Math.abs(R[7]) * h[1] + Math.abs(R[8]) * h[2],
  ];
}

function around(c: V3, e: V3): Box {
  return [c[0] - e[0], c[1] - e[1], c[2] - e[2], c[0] + e[0], c[1] + e[1], c[2] + e[2]];
}

export function primBox(p: CPrim): Box {
  switch (p.k) {
    case 'sphere': return around(p.c, [p.r, p.r, p.r]);
    case 'ellipsoid': {
      if (!p.m) return around(p.c, p.r);
      const R = localToWorld(p.m), r = p.r;
      if (!R) return around(p.c, HUGE);
      // exact AABB of the ellipsoid c + R·diag(r)·u, |u| ≤ 1: e_i = sqrt(Σ_j (R_ij r_j)^2)
      const e: V3 = [0, 0, 0];
      for (let i = 0; i < 3; i++) {
        let s = 0;
        for (let j = 0; j < 3; j++) { const v = R[i * 3 + j] * r[j]; s += v * v; }
        e[i] = Math.sqrt(s);
      }
      return around(p.c, e);
    }
    case 'capsule': case 'cylinder': {
      const r = p.r;
      return [
        Math.min(p.a[0], p.b[0]) - r, Math.min(p.a[1], p.b[1]) - r, Math.min(p.a[2], p.b[2]) - r,
        Math.max(p.a[0], p.b[0]) + r, Math.max(p.a[1], p.b[1]) + r, Math.max(p.a[2], p.b[2]) + r,
      ];
    }
    case 'cone': return [
      Math.min(p.a[0] - p.ra, p.b[0] - p.rb), Math.min(p.a[1] - p.ra, p.b[1] - p.rb), Math.min(p.a[2] - p.ra, p.b[2] - p.rb),
      Math.max(p.a[0] + p.ra, p.b[0] + p.rb), Math.max(p.a[1] + p.ra, p.b[1] + p.rb), Math.max(p.a[2] + p.ra, p.b[2] + p.rb),
    ];
    case 'box': {
      return around(p.c, rotExtent(p.m, p.h));
    }
    case 'torus': {
      const e = rotExtent(p.m, [p.R + p.r, p.r, p.R + p.r]);
      return around(p.c, e);
    }
    case 'arc': {
      const e = rotExtent(p.m, [p.R + p.r, p.R + p.r, p.r]);
      return around(p.c, e);
    }
    case 'tube': {
      const amp = Math.max(0, p.ringAmp ?? 0);
      let bb: Box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
      for (let i = 0; i < p.pts.length; i++) {
        const q = p.pts[i], r = p.r[i] * (1 + amp);
        bb = [
          Math.min(bb[0], q[0] - r), Math.min(bb[1], q[1] - r), Math.min(bb[2], q[2] - r),
          Math.max(bb[3], q[0] + r), Math.max(bb[4], q[1] + r), Math.max(bb[5], q[2] + r),
        ];
      }
      return bb;
    }
    case 'plane': return INF_BOX;
    // the grid's surface box (its field is ≥ the distance to it outside: sdf/grid.ts), placed
    case 'grid': return placedBox(getGrid(p.id).header.bb, p.at, p.m);
  }
}

/** Count compiled leaves. */
export function countLeaves(n: CNode): number {
  if (isCPrim(n)) return 1;
  const o = n as COp;
  switch (o.op) {
    case 'union': case 'inter': return o.ch.reduce((s, c) => s + countLeaves(c), 0);
    case 'sub': return countLeaves(o.a) + countLeaves(o.b);
    default: return countLeaves(o.ch);
  }
}
