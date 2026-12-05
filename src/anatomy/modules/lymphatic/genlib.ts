/**
 * Fitting helpers of the lymphatic / endocrine generators (dev tools, not part of the app bundle).
 *
 * The anatomy is built WITHOUT the lymphatic and endocrine modules; `room(p)` is the free distance at p
 * (metres): to every solid layer (the drawn, geometry-only trees, glass included), to every lumen volume,
 * to the reserved corridors (their surface: the validator's rule) and to the skin (points outside the
 * body or in the 4 mm skin shell have no room), and to extra obstacles of the caller (parts already
 * placed). A structure whose every surface point has room ≥ CLEARANCE keeps the rule of the atlas.
 */
import { buildAnatomy, type Anatomy } from '../../registry';
import { loadModules } from '../../../../tools/lib/loadModules';
import { evalD, evalInfo } from '../../../sdf/evalScalar';
import { prune, EMPTY, FULL } from '../../../sdf/prune';
import { CORRIDORS, CLEARANCE } from '../../landmarks';
import { LAYERS } from '../../types';
import type { Box, CNode, COp, V3 } from '../../../sdf/types';
import { isCPrim } from '../../../sdf/types';

export { CLEARANCE };

export interface World {
  A: Anatomy;
  layers: { id: string; root: CNode; geo: CNode }[];
  lumens: CNode | null;
  hull: CNode | null;
}

export async function buildWorld(exclude: string[] = ['lymphatic', 'endocrine']): Promise<World> {
  let mods = (await loadModules()).filter((m) => !exclude.includes(m.id));
  // MUSCLES_FROM=<path of a muscles.ts>: fit against another version of the muscles (e.g. while the
  // muscles of the working tree are being rebuilt)
  const mf = process.env.MUSCLES_FROM;
  if (mf) {
    const m = await import(mf) as Record<string, unknown>;
    const mm = Object.values(m).find((v) => !!v && typeof v === 'object' && (v as { id?: string }).id === 'muscles') as typeof mods[number] | undefined;
    if (mm) mods = [...mods.filter((x) => x.id !== 'muscles'), mm];
  }
  const A = buildAnatomy(mods);
  const layers = LAYERS.filter((l) => A.layers[l].root)
    .map((l) => ({ id: l as string, root: A.layers[l].root as CNode, geo: (A.layers[l].geo ?? A.layers[l].root) as CNode }));
  return { A, layers, lumens: A.lumens, hull: (A.hullGeo ?? A.hull) as CNode | null };
}

// ───────────────────────────── vectors ─────────────────────────────
export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const len = (a: V3): number => Math.hypot(a[0], a[1], a[2]);
export const norm = (a: V3): V3 => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
export const lerp = (a: V3, b: V3, t: number): V3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
export const dist = (a: V3, b: V3): number => len(sub(a, b));
export const mx = (p: V3): V3 => [-p[0], p[1], p[2]];
export const r4 = (v: number): number => Math.round(v * 1e5) / 1e5;
export const fmt = (p: V3): string => `[${p.map((v) => r4(v)).join(', ')}]`;

/** A vector perpendicular to `d` (unit). */
export function perpOf(d: V3, hint: V3 = [0, 1, 0]): V3 {
  let p = sub(hint, mul(d, dot(hint, d)));
  if (len(p) < 1e-6) p = sub([1, 0, 0], mul(d, d[0]));
  return norm(p);
}

export function segDist(p: V3, a: V3, b: V3): number {
  const ab = sub(b, a), ap = sub(p, a);
  const t = Math.max(0, Math.min(1, dot(ap, ab) / (dot(ab, ab) || 1)));
  return len(sub(ap, mul(ab, t)));
}
/** Distance to a polyline. */
export function lineDist(p: V3, pts: V3[]): number {
  let d = Infinity;
  for (let i = 1; i < pts.length; i++) d = Math.min(d, segDist(p, pts[i - 1], pts[i]));
  return d;
}

// ───────────────────────────── room ─────────────────────────────
export type Obstacle = (p: V3) => number;

/** A tree pruned to a box: a CNode, or a constant far outside (+1) / deep inside (−1). */
type Focused = CNode | number;
const focusTree = (n: CNode | null, q: Box, m: number): Focused => {
  if (!n) return 1;
  const p = prune(n, q, m);
  return p === EMPTY ? 1 : p === FULL ? -1 : p;
};
const ev = (n: Focused, p: V3): number => (typeof n === 'number' ? n : evalD(n, p[0], p[1], p[2]));

export class Room {
  /** Extra obstacles (distance functions; ≤ 0 inside). */
  readonly extra: Obstacle[] = [];
  evals = 0;
  private geo: Focused[];
  private lum: Focused;
  private hull: Focused;
  private box: Box | null = null;
  constructor(readonly W: World) {
    this.geo = W.layers.map((L) => L.geo);
    this.lum = W.lumens ?? 1;
    this.hull = W.hull ?? 1;
  }
  /**
   * Evaluate pruned copies of the trees inside `box` (exact within `margin` of every surface: room
   * values above the margin are lower bounds). Points outside the box fall back to the full trees.
   */
  focus(box: Box, margin = 0.02): this {
    this.box = box;
    this.geo = this.W.layers.map((L) => focusTree(L.geo, box, margin));
    this.lum = focusTree(this.W.lumens, box, margin);
    this.hull = focusTree(this.W.hull, box, margin);
    return this;
  }

  corridor(p: V3): number {
    let d = Infinity;
    for (const c of CORRIDORS) for (let i = 1; i < c.pts.length; i++) d = Math.min(d, segDist(p, c.pts[i - 1], c.pts[i]) - c.r);
    return d;
  }
  /** Free distance at p (see the file comment); `skip` leaves out extra obstacles from that index on. */
  at(p: V3, o: { noExtra?: boolean; noCorridors?: boolean } = {}): number {
    this.evals++;
    let d = Infinity;
    const b = this.box;
    const inBox = !b || (p[0] >= b[0] && p[1] >= b[1] && p[2] >= b[2] && p[0] <= b[3] && p[1] <= b[4] && p[2] <= b[5]);
    if (inBox) {
      for (const g of this.geo) { const x = ev(g, p); if (x < d) d = x; }
      d = Math.min(d, ev(this.lum, p));
      d = Math.min(d, -ev(this.hull, p) - 0.004);
    } else {
      for (const L of this.W.layers) { const x = evalD(L.geo, p[0], p[1], p[2]); if (x < d) d = x; }
      if (this.W.lumens) d = Math.min(d, evalD(this.W.lumens, p[0], p[1], p[2]));
      if (this.W.hull) d = Math.min(d, -evalD(this.W.hull, p[0], p[1], p[2]) - 0.004);
    }
    if (!o.noCorridors) d = Math.min(d, this.corridor(p));
    if (!o.noExtra) for (const e of this.extra) d = Math.min(d, e(p));
    return d;
  }
  grad(p: V3, h = 0.0003): V3 {
    const g: V3 = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const a = [...p] as V3, b = [...p] as V3;
      a[k] += h; b[k] -= h;
      g[k] = (this.at(a) - this.at(b)) / (2 * h);
    }
    return g;
  }
  /** Name of the nearest structure (label of the nearest solid layer / lumen). */
  near(p: V3): string {
    const info = { d: 0, tid: 0, lid: 0 };
    let best = Infinity, lid = 0, which = '';
    for (const L of this.W.layers) {
      // the drawn surface decides; the label comes from the full tree (label-only copies)
      const d = evalD(L.geo, p[0], p[1], p[2]);
      if (d < best) { best = d; evalInfo(L.root, p[0], p[1], p[2], info); lid = info.lid; which = L.id; }
    }
    if (this.W.lumens) { evalInfo(this.W.lumens, p[0], p[1], p[2], info); if (info.d < best) { best = info.d; lid = info.lid; which = 'lumen'; } }
    if (this.W.hull) { const h = -evalD(this.W.hull, p[0], p[1], p[2]) - 0.004; if (h < best) { best = h; which = 'skin'; lid = 0; } }
    return `${which}:${this.W.A.labels[lid]?.name ?? '?'} (${(best * 1000).toFixed(1)} mm)`;
  }

  /** Climb the room from a seed, staying within maxMove of it (and within `keep` of a constraint). */
  ascend(seed: V3, maxMove: number, iters = 60, constrain?: (p: V3) => V3): { p: V3; r: number } {
    let p: V3 = constrain ? constrain([...seed] as V3) : [...seed] as V3;
    let r = this.at(p);
    let step = 0.0008;
    for (let i = 0; i < iters; i++) {
      const g = this.grad(p);
      const n = len(g) || 1;
      let q = add(p, mul(g, step / n));
      const dm = dist(q, seed);
      if (dm > maxMove) q = add(seed, mul(sub(q, seed), maxMove / dm));
      if (constrain) q = constrain(q);
      const rq = this.at(q);
      if (rq > r + 1e-7) { p = q; r = rq; step = Math.min(step * 1.4, 0.003); } else { step *= 0.5; if (step < 0.00004) break; }
    }
    return { p, r };
  }
}

// ───────────────────────────── polylines ─────────────────────────────
export function resample(pts: V3[], step: number): V3[] {
  const L: number[] = [0];
  for (let i = 1; i < pts.length; i++) L.push(L[i - 1] + dist(pts[i], pts[i - 1]));
  const total = L[L.length - 1];
  const n = Math.max(1, Math.round(total / step));
  const out: V3[] = [pts[0]];
  let j = 1;
  for (let k = 1; k <= n; k++) {
    const s = (total * k) / n;
    while (j < pts.length - 1 && L[j] < s) j++;
    const t = (s - L[j - 1]) / (L[j] - L[j - 1] || 1);
    out.push(lerp(pts[j - 1], pts[j], Math.min(1, Math.max(0, t))));
  }
  return out;
}
export function polyLength(pts: V3[]): number {
  let s = 0;
  for (let i = 1; i < pts.length; i++) s += dist(pts[i], pts[i - 1]);
  return s;
}
/** Catmull–Rom through the points, `n` samples per segment. */
export function spline(pts: V3[], n: number): V3[] {
  if (pts.length < 3) return resample(pts, polyLength(pts) / Math.max(1, n * (pts.length - 1)));
  const out: V3[] = [];
  const P = [pts[0], ...pts, pts[pts.length - 1]];
  for (let i = 1; i < P.length - 2; i++) {
    for (let k = 0; k < n; k++) {
      const t = k / n, t2 = t * t, t3 = t2 * t;
      const c = (a: number, b: number, cc: number, d: number) => 0.5 * (2 * b + (-a + cc) * t + (2 * a - 5 * b + 4 * cc - d) * t2 + (-a + 3 * b - 3 * cc + d) * t3);
      out.push([0, 1, 2].map((q) => c(P[i - 1][q], P[i][q], P[i + 1][q], P[i + 2][q])) as V3);
    }
  }
  out.push(pts[pts.length - 1]);
  return out;
}

/**
 * Snake: interior points climb the room perpendicular to the line (≤ `alpha` per iteration) while a
 * Laplacian term keeps the line smooth; indices in `fixed` (and both ends) stay put.
 */
export function snake(R: Room, init: V3[], step: number, iters = 60, alpha = 0.0004, beta = 0.25, fixed: (i: number, P: V3[]) => boolean = () => false): V3[] {
  let P = resample(init, step);
  for (let it = 0; it < iters; it++) {
    const Q = P.map((p) => [...p] as V3);
    for (let i = 1; i < P.length - 1; i++) {
      if (fixed(i, P)) continue;
      const t = norm(sub(P[i + 1], P[i - 1]));
      const g = R.grad(P[i]);
      const gp = sub(g, mul(t, dot(g, t)));
      const gn = len(gp);
      if (gn > 1e-9) for (let k = 0; k < 3; k++) Q[i][k] += (gp[k] / gn) * Math.min(alpha, gn * alpha);
      for (let k = 0; k < 3; k++) Q[i][k] += beta * ((P[i - 1][k] + P[i + 1][k]) / 2 - P[i][k]);
    }
    P = Q;
    if (it % 15 === 14) P = resample(P, step);
  }
  return P;
}

// ───────────────────────────── ellipsoids ─────────────────────────────
export interface Ell {
  c: V3;
  /** Semi-axes along a (long), b, c (thin). */
  r: V3;
  a: V3;
  b: V3;
}
export const ellC = (e: Ell): V3 => cross(e.a, e.b);
/** Approximate signed distance to an ellipsoid (exact on the surface, a lower bound scaled by the smallest radius). */
export function ellDist(e: Ell, p: V3): number {
  const q = sub(p, e.c);
  const cc = ellC(e);
  const u = dot(q, e.a) / e.r[0], v = dot(q, e.b) / e.r[1], w = dot(q, cc) / e.r[2];
  const k = Math.hypot(u, v, w);
  return (k - 1) * Math.min(e.r[0], e.r[1], e.r[2]);
}
/** Points on the ellipsoid surface (latitude-longitude grid). */
export function ellSurface(e: Ell, nu = 10, nv = 6): V3[] {
  const out: V3[] = [];
  const cc = ellC(e);
  for (let i = 0; i <= nv; i++) {
    const th = (Math.PI * i) / nv;
    const ring = i === 0 || i === nv ? 1 : nu;
    for (let j = 0; j < ring; j++) {
      const ph = (2 * Math.PI * j) / ring;
      const x = Math.cos(th), y = Math.sin(th) * Math.cos(ph), z = Math.sin(th) * Math.sin(ph);
      out.push(add(e.c, add(add(mul(e.a, x * e.r[0]), mul(e.b, y * e.r[1])), mul(cc, z * e.r[2]))));
    }
  }
  return out;
}

/** Worst room over the surface of an ellipsoid. */
export function ellRoom(R: Room, e: Ell): number {
  let w = Infinity;
  for (const s of ellSurface(e)) w = Math.min(w, R.at(s));
  return w;
}

export interface NodeFit { e: Ell; room: number; scale: number }

/**
 * Place a bean-shaped node near `seed`: climb the room (≤ maxMove), orient the thin axis along the room
 * gradient and the long one along `axis` (projected), then shrink from `want` until every surface point
 * keeps `clr` of room. Null when even `minScale` of the size does not fit.
 */
export function fitNode(R: Room, seed: V3, want: V3, axis: V3, maxMove: number, clr = CLEARANCE, minScale = 0.45, thinFirst = false): NodeFit | null {
  const { p } = R.ascend(seed, maxMove);
  let g = R.grad(p);
  if (len(g) < 1e-6) g = [0, 0, 1];
  // the thin axis faces the nearest obstacle; the long axis along `axis` across it
  const cAx = norm(g);
  let aAx = sub(axis, mul(cAx, dot(axis, cAx)));
  if (len(aAx) < 1e-3) aAx = perpOf(cAx);
  aAx = norm(aAx);
  const bAx = cross(cAx, aAx);
  // thinFirst: a sheet (the thymus) thins down to 1/3 before it shrinks in its plane
  const thin = thinFirst ? [1, 0.8, 0.65, 0.5, 0.38] : [1];
  for (let s = 1; s >= minScale - 1e-9; s -= 0.05) {
    for (const t of thin) {
      const e: Ell = { c: p, r: [Math.max(0.0011, want[0] * s), Math.max(0.0009, want[1] * s), Math.max(0.0008, want[2] * (thinFirst ? t : s))], a: aAx, b: bAx };
      const w = ellRoom(R, e);
      if (w >= clr) return { e, room: w, scale: s };
    }
  }
  return null;
}

/** Ellipsoid obstacle that keeps others `gap` from its surface (as seen by Room: ≥ CLEARANCE ⇔ ≥ gap). */
export function ellObstacle(e: Ell, gap: number): Obstacle {
  const reach = Math.max(e.r[0], e.r[1], e.r[2]) + 0.01;
  return (p: V3) => (dist(p, e.c) > reach ? 1 : ellDist(e, p) - gap + CLEARANCE);
}
/** Tube obstacle (capsule chain) keeping others `gap` from its surface. */
export function tubeObstacle(pts: V3[], r: number[], gap: number): Obstacle {
  let lo: V3 = [Infinity, Infinity, Infinity], hi: V3 = [-Infinity, -Infinity, -Infinity];
  for (const p of pts) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
  const m = Math.max(...r) + 0.012;
  lo = sub(lo, [m, m, m]); hi = add(hi, [m, m, m]);
  return (p: V3) => {
    if (p[0] < lo[0] || p[1] < lo[1] || p[2] < lo[2] || p[0] > hi[0] || p[1] > hi[1] || p[2] > hi[2]) return 1;
    let d = Infinity;
    for (let i = 1; i < pts.length; i++) d = Math.min(d, segDist(p, pts[i - 1], pts[i]) - (r[i - 1] + r[i]) / 2);
    return d - gap + CLEARANCE;
  };
}

/** Surface samples of a tube (rings every `step` along the line). */
export function tubeSurface(pts: V3[], r: number[], step = 0.0015, ring = 8): { p: V3; i: number }[] {
  const out: { p: V3; i: number }[] = [];
  for (let i = 0; i < pts.length; i++) {
    const t = norm(sub(pts[Math.min(pts.length - 1, i + 1)], pts[Math.max(0, i - 1)]));
    const u = perpOf(t), v = cross(t, u);
    for (let k = 0; k < ring; k++) {
      const a = (2 * Math.PI * k) / ring;
      out.push({ p: add(pts[i], add(mul(u, Math.cos(a) * r[i]), mul(v, Math.sin(a) * r[i]))), i });
    }
  }
  void step;
  return out;
}

/**
 * Route a thin tube from a to b through free room: the snake pulls the line into the room, then the
 * radius follows the room (≤ rMax, ≥ rMin) except within `attachA` / `attachB` of the ends (the tube
 * joins a node, the duct or a vein there). Returns the points, radii and the worst clearance.
 */
export function routeTube(R: Room, via: V3[], rMax: number, rMin: number, opt: { attachA?: number; attachB?: number; step?: number; iters?: number } = {}) {
  const step = opt.step ?? 0.003;
  const A = via[0], B = via[via.length - 1];
  const aA = opt.attachA ?? 0.003, aB = opt.attachB ?? 0.003;
  const fixed = (i: number, P: V3[]) => dist(P[i], A) < aA * 0.7 || dist(P[i], B) < aB * 0.7;
  let P = snake(R, via, step, opt.iters ?? 50, 0.0004, 0.3, fixed);
  P = resample(P, Math.min(step, 0.002));
  const r = P.map((p) => {
    if (dist(p, A) < aA || dist(p, B) < aB) return rMax;
    return Math.max(rMin, Math.min(rMax, R.at(p) - CLEARANCE));
  });
  // smooth the radii
  const rs = r.map((_, i) => (r[Math.max(0, i - 1)] + 2 * r[i] + r[Math.min(r.length - 1, i + 1)]) / 4).map((x, i) => Math.min(x, r[i]));
  let worst = Infinity, at = -1;
  for (let i = 0; i < P.length; i++) {
    if (dist(P[i], A) < aA || dist(P[i], B) < aB) continue;
    const w = R.at(P[i]) - rs[i];
    if (w < worst) { worst = w; at = i; }
  }
  return { pts: P, r: rs, worst, at };
}

/** Whether every leaf of a compiled subtree carries one of the labels. */
function allLabelled(n: CNode, lids: Set<number>): boolean {
  if (isCPrim(n)) return lids.has(n.lid);
  const o = n as COp;
  if (o.op === 'sub') return allLabelled(o.a, lids);
  if (o.op === 'union' || o.op === 'inter') return o.ch.every((c) => allLabelled(c, lids));
  return allLabelled((o as { ch: CNode }).ch, lids);
}
/** A copy of a compiled tree without the union members made only of the given labels (null: nothing left). */
export function withoutLabels(n: CNode, lids: Set<number>): CNode | null {
  if (allLabelled(n, lids)) return null;
  if (isCPrim(n)) return n;
  const o = n as COp;
  if (o.op === 'union') {
    const ch = o.ch.map((c) => withoutLabels(c, lids)).filter((c): c is CNode => !!c);
    return ch.length === 1 ? ch[0] : { ...o, ch } as CNode;
  }
  if (o.op === 'sub') { const a = withoutLabels(o.a, lids); return a ? { ...o, a } as CNode : null; }
  if (o.op === 'inter') return n;
  const ch = withoutLabels((o as { ch: CNode }).ch, lids);
  return ch ? { ...o, ch } as CNode : null;
}
/** The world without the structures of the given labels (e.g. the thyroid for the parathyroids). */
export function worldWithout(W: World, keys: string[]): World {
  const lids = new Set(keys.map((k) => W.A.labels.findIndex((l) => l.key === k)).filter((i) => i > 0));
  const layers = W.layers.map((L) => ({ ...L, geo: withoutLabels(L.geo, lids) ?? L.geo }))
  return { ...W, layers };
}

/** Grid search for the point of most room in a box, ≥ `sep` from the given points. */
export function bestIn(R: Room, box: Box, step: number, avoid: V3[] = [], sep = 0.006): { p: V3; r: number } | null {
  let best: { p: V3; r: number } | null = null;
  for (let x = box[0]; x <= box[3] + 1e-9; x += step) for (let y = box[1]; y <= box[4] + 1e-9; y += step) for (let z = box[2]; z <= box[5] + 1e-9; z += step) {
    const p: V3 = [x, y, z];
    if (avoid.some((a) => dist(a, p) < sep)) continue;
    const r = R.at(p);
    if (!best || r > best.r) best = { p, r };
  }
  return best;
}
