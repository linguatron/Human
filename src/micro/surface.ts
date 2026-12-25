/**
 * Surface sampling for micro structures: a cheap SDF probe over the visible solid layers, a local
 * quadric fit of the surface around a projected point ("patch"), and deterministic, world-anchored
 * placement of instances on that patch.
 *
 * Placement: the prototype's world lattice (spacing sp) is grouped into patch cells of 8sp. For a patch
 * cell, the surface is found by projecting the cell centre onto the nearest surface (≈ 25 SDF
 * evaluations), fitted by a quadric (6 more), and then every lattice column along the dominant
 * axis of the normal gets one instance (+1 with probability 1/|n_k| − 1, so the density per surface
 * area is uniform) where the quadric crosses the column inside this patch cell. Every random number
 * is hashed from integer lattice coordinates → the same surface always yields the same instances,
 * independent of the camera and of the observer size (no popping when zooming or moving).
 */
import type { Box, CNode, V3 } from '../sdf/types';
import { evalD, evalInfo, type Info } from '../sdf/evalScalar';
import { cull, EMPTY, FULL } from '../meshing/cull';
import { materialTree } from '../sdf/geometry';
import type { Anatomy } from '../anatomy/registry';
import type { LayerId } from '../anatomy/types';
import { LAYERS } from '../anatomy/types';
import type { ProtoDef } from './catalog';
import { hash4, Rng } from './random';

export interface ProbeHit {
  p: V3;
  n: V3;
  tid: number;
  /** Index into SurfaceProbe.roots. */
  layer: number;
}

/** A pruned layer: a small tree, or no surface in the region (EMPTY: outside / FULL: inside). */
type Work = CNode | typeof EMPTY | typeof FULL;

/** Signed-distance queries against all lumens (for blood). */
export interface LumenQuery {
  /** Distance + lining tissue of the nearest lumen (negative inside). */
  lumenInfo(x: number, y: number, z: number, out: Info): Info;
  lumenD(x: number, y: number, z: number): number;
}

/**
 * Main-thread SDF queries restricted to the visible solid layers.
 *
 * All queries go through trees pruned to a "focus region" around the observer (meshing/cull, the same
 * mechanism the meshing workers use per chunk): near the face the full body layer costs ~40 µs per
 * evaluation, the pruned one a few µs, and layers without surface nearby cost nothing. The region
 * is re-pruned (< 1 ms per layer) only when the observer leaves its inner zone or the scale changes.
 * Values are exact within the region for |d| ≤ margin.
 */
export class SurfaceProbe implements LumenQuery {
  roots: CNode[] = [];
  rootIds: LayerId[] = [];
  /** Number of single-layer SDF evaluations performed (profiling / tests). */
  evals = 0;
  /** Number of region re-prunes (profiling / tests). */
  prunes = 0;
  private key = '';
  private readonly info: Info = { d: 0, tid: 0, lid: 0 };
  private work: Work[] = [];
  private lumWork: Work | null = null;
  private lumFullTid = 0;
  private center: V3 = [Infinity, Infinity, Infinity];
  private reach = 0;
  /** Accurate-distance margin of the current region (m). */
  margin = Infinity;
  private box: Box | null = null;

  constructor(readonly anatomy: Anatomy, private readonly layers: () => Record<LayerId, boolean>) {
    this.sync();
  }

  /** Re-read layer visibility; returns true if the set of solid roots changed. */
  sync(): boolean {
    const vis = this.layers();
    let key = '';
    for (const id of LAYERS) {
      const L = this.anatomy.layers[id];
      if (L.solid && L.root && vis[id]) key += id[0] + id[1];
    }
    if (key === this.key) return false;
    this.key = key;
    this.roots = [];
    this.rootIds = [];
    for (const id of LAYERS) {
      const L = this.anatomy.layers[id];
      // tissues and the surface without the label-only region copies (the brain's gyri: ≈5× cheaper
      // probes there); 'tissue' copies stay (memoised per tree, sdf/geometry.ts)
      if (L.solid && L.root && vis[id]) { this.roots.push(materialTree(L.root) ?? L.root); this.rootIds.push(id); }
    }
    this.work = this.roots.slice();
    this.lumWork = this.anatomy.lumens;
    this.box = null;
    this.margin = Infinity;
    this.center = [Infinity, Infinity, Infinity];
    return true;
  }

  /**
   * Make sure queries within `reach` of `c` (and distances up to `reach`) are served by pruned
   * trees. Re-prunes when c left the inner zone of the region or the reach changed a lot.
   * Returns true if it re-pruned.
   */
  focus(c: V3, reach: number): boolean {
    const off = Math.max(Math.abs(c[0] - this.center[0]), Math.abs(c[1] - this.center[1]), Math.abs(c[2] - this.center[2]));
    if (this.box && off < 0.3 * this.reach && reach <= this.reach && reach > this.reach * 0.4) return false;
    const R = reach * 1.25;
    const H = 1.35 * R; // queries at ≤ reach from c stay inside while c moves ≤ 0.3 R
    const box: Box = [c[0] - H, c[1] - H, c[2] - H, c[0] + H, c[1] + H, c[2] + H];
    const M = R;
    this.work = this.roots.map((r) => cull(r, box, M));
    const L = this.anatomy.lumens;
    this.lumWork = L ? cull(L, box, M) : null;
    if (L && this.lumWork === FULL) this.lumFullTid = evalInfo(L, c[0], c[1], c[2], this.info).tid;
    this.center = [c[0], c[1], c[2]];
    this.reach = R;
    this.margin = M;
    this.box = box;
    this.prunes++;
    return true;
  }

  /** Nearest visible solid surface: signed distance, root index and tissue id. */
  nearest(x: number, y: number, z: number, out: { d: number; layer: number; tid: number }): typeof out {
    out.d = Infinity; out.layer = -1; out.tid = 0;
    for (let i = 0; i < this.work.length; i++) {
      const w = this.work[i];
      if (w === EMPTY) continue;
      if (w === FULL) {
        // the whole region is inside this solid (noclip)
        if (-this.margin < out.d) { out.d = -this.margin; out.layer = i; out.tid = 0; }
        continue;
      }
      evalInfo(w, x, y, z, this.info);
      this.evals++;
      if (this.info.d < out.d) { out.d = this.info.d; out.layer = i; out.tid = this.info.tid; }
    }
    return out;
  }

  dist(layer: number, x: number, y: number, z: number): number {
    const w = this.work[layer];
    if (w === EMPTY) return this.margin;
    if (w === FULL) return -this.margin;
    this.evals++;
    return evalD(w, x, y, z);
  }

  /**
   * dist() of one layer for queries inside a small box (one patch cell and the reach of its instance
   * checks): the probe's tree culled to the box with margin `m` (≤ the probe's margin). Inside the box
   * it is exact where |d| < m and keeps its sign (|d| ≥ m) elsewhere. An alveolar patch asks ≈ 1600
   * distances; on the region tree they cost ≈ 30 ms, a frame-long hitch (surface.ts placeOnPatch).
   */
  localDist(layer: number, box: Box, m: number): (x: number, y: number, z: number) => number {
    const w = this.work[layer];
    const M = Math.min(m, this.margin);
    if (w === EMPTY) return () => this.margin;
    if (w === FULL) return () => -this.margin;
    const c = cull(w, box, M);
    if (c === EMPTY) return () => M;
    if (c === FULL) return () => -M;
    return (x, y, z) => { this.evals++; return evalD(c, x, y, z); };
  }

  tissueAt(layer: number, x: number, y: number, z: number): number {
    const w = this.work[layer];
    if (w === EMPTY || w === FULL) return 0;
    this.evals++;
    return evalInfo(w, x, y, z, this.info).tid;
  }

  lumenInfo(x: number, y: number, z: number, out: Info): Info {
    const w = this.lumWork;
    if (w === null || w === EMPTY) { out.d = this.margin; out.tid = 0; out.lid = 0; return out; }
    if (w === FULL) { out.d = -this.margin; out.tid = this.lumFullTid; out.lid = 0; return out; }
    this.evals++;
    return evalInfo(w, x, y, z, out);
  }

  lumenD(x: number, y: number, z: number): number {
    const w = this.lumWork;
    if (w === null || w === EMPTY) return this.margin;
    if (w === FULL) return -this.margin;
    this.evals++;
    return evalD(w, x, y, z);
  }

  private readonly near = { d: 0, layer: -1, tid: 0 };
  private readonly g: V3 = [0, 0, 0];

  /**
   * Tetrahedral samples around x: normalised gradient into `out`, returns the value at x
   * (average of the 4 samples; exact up to O(eps² · curvature)).
   */
  private sample(layer: number, x: number, y: number, z: number, eps: number, out: V3): number {
    const a = this.dist(layer, x + eps, y - eps, z - eps);
    const b = this.dist(layer, x - eps, y - eps, z + eps);
    const c = this.dist(layer, x - eps, y + eps, z - eps);
    const d = this.dist(layer, x + eps, y + eps, z + eps);
    const gx = a - b - c + d, gy = -a - b + c + d, gz = -a + b - c + d;
    const l = Math.hypot(gx, gy, gz);
    if (!(l > 0)) { out[0] = 0; out[1] = 1; out[2] = 0; }
    else { out[0] = gx / l; out[1] = gy / l; out[2] = gz / l; }
    return (a + b + c + d) * 0.25;
  }

  /**
   * Project p onto the nearest visible solid surface (Newton steps on that layer only, 4 SDF
   * evaluations per step). `feature` ≈ size of the structures that will be placed: it sets the
   * tolerance (0.5 %) and the normal's finite-difference step (5 %). `start` may pass a
   * nearest() result for p to save its evaluation. Returns null if no surface within maxDist.
   */
  project(x: number, y: number, z: number, maxDist: number, feature: number, start?: { d: number; layer: number }): ProbeHit | null {
    if (!this.roots.length) return null;
    maxDist = Math.min(maxDist, this.margin);
    const near = start ?? this.nearest(x, y, z, this.near);
    if (!(Math.abs(near.d) <= maxDist) || near.layer < 0) return null;
    const L = near.layer;
    const w = this.work[L];
    if (w === EMPTY || w === FULL) return null;
    let d = near.d;
    const tol = Math.max(feature * 5e-3, 1e-10);
    const epsN = Math.max(feature * 0.05, 1e-10);
    const n: V3 = [0, 1, 0];
    let ok = false;
    for (let it = 0; it < 6; it++) {
      // large steps far from the surface, feature-scale differences (smooth normal) near it
      const eps = Math.max(Math.min(Math.abs(d) * 0.25, feature * 0.5), epsN);
      d = this.sample(L, x, y, z, eps, n);
      if (Math.abs(d) < tol && eps <= epsN) { ok = true; break; }
      x -= n[0] * d; y -= n[1] * d; z -= n[2] * d;
    }
    if (!ok) {
      d = this.sample(L, x, y, z, epsN, n);
      if (!(Math.abs(d) < Math.max(tol * 20, maxDist * 0.02))) return null;
    }
    const tid = this.tissueAt(L, x - n[0] * tol, y - n[1] * tol, z - n[2] * tol);
    return { p: [x, y, z], n, tid, layer: L };
  }

  /** Cheap surface estimate from a nearest() result: one gradient (4 evaluations), no iteration. */
  roughFoot(x: number, y: number, z: number, near: { d: number; layer: number }, feature: number): V3 {
    const g = this.g;
    this.sample(near.layer, x, y, z, Math.max(feature * 0.1, Math.abs(near.d) * 0.1, 1e-10), g);
    return [x - g[0] * near.d, y - g[1] * near.d, z - g[2] * near.d];
  }
}

// ───────────────────────────── patches ─────────────────────────────

/** Local quadric surface around p0: points p0 + u·t1 + v·t2 + h(u,v)·n, h = a u² + b uv + c v² + gu u + gv v. */
export interface Patch {
  p0: V3;
  n: V3;
  t1: V3;
  t2: V3;
  a: number; b: number; c: number; gu: number; gv: number;
  /** Fit unreliable (strong curvature / another surface nearby): snap each instance with the SDF. */
  complex: boolean;
  layer: number;
  tid: number;
  /** Preferred fibre direction (unit, tangent) for tangent-oriented prototypes. */
  fibre: V3;
}

export function tangentFrame(n: V3): [V3, V3] {
  // reference axis least aligned with n
  const ref: V3 = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let t1: V3 = [ref[1] * n[2] - ref[2] * n[1], ref[2] * n[0] - ref[0] * n[2], ref[0] * n[1] - ref[1] * n[0]];
  const l = Math.hypot(t1[0], t1[1], t1[2]) || 1;
  t1 = [t1[0] / l, t1[1] / l, t1[2] / l];
  const t2: V3 = [n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]];
  return [t1, t2];
}

/** Fit a quadric patch around a hit using 6 SDF samples on a ring of radius r in the tangent plane. */
export function fitPatch(probe: Pick<SurfaceProbe, 'dist'>, hit: ProbeHit, r: number): Patch {
  const [t1, t2] = tangentFrame(hit.n);
  const h: number[] = [];
  let maxAbs = 0;
  for (let k = 0; k < 6; k++) {
    const th = (k * Math.PI) / 3;
    const cu = Math.cos(th) * r, cv = Math.sin(th) * r;
    const x = hit.p[0] + cu * t1[0] + cv * t2[0];
    const y = hit.p[1] + cu * t1[1] + cv * t2[1];
    const z = hit.p[2] + cu * t1[2] + cv * t2[2];
    const d = probe.dist(hit.layer, x, y, z);
    h.push(-d);
    maxAbs = Math.max(maxAbs, Math.abs(d));
  }
  // symmetric (quadratic) and antisymmetric (linear) parts along 0°, 60°, 120°
  const m0 = (h[0] + h[3]) / 2, m60 = (h[1] + h[4]) / 2, m120 = (h[2] + h[5]) / 2;
  const l0 = (h[0] - h[3]) / 2, l60 = (h[1] - h[4]) / 2, l120 = (h[2] - h[5]) / 2;
  const r2 = r * r, s3 = Math.sqrt(3) / 2;
  const a = m0 / r2;
  const b = (m60 - m120) / (r2 * s3);
  const c = (((m60 + m120) / r2) - a / 2) * (2 / 3);
  const gu = l0 / r;
  const gv = (l60 / r - gu / 2) / s3;
  const resid = Math.abs(l120 - r * (-gu / 2 + gv * s3));
  const finite = [a, b, c, gu, gv].every(Number.isFinite);
  const complex = !finite || maxAbs > 0.4 * r || resid > 0.04 * r || Math.hypot(gu, gv) > 0.35;
  const p: Patch = {
    p0: hit.p, n: hit.n, t1, t2,
    a: finite ? a : 0, b: finite ? b : 0, c: finite ? c : 0, gu: finite ? gu : 0, gv: finite ? gv : 0,
    complex, layer: hit.layer, tid: hit.tid, fibre: t1,
  };
  p.fibre = fibreDirection(p, r);
  return p;
}

/**
 * Fibre direction: along the axis of least curvature when the patch is clearly cylindrical
 * (nerves, vessels, muscles, cochlear duct), otherwise world +Y (or +X) projected on the tangent plane.
 */
export function fibreDirection(p: Patch, r: number): V3 {
  const { a, b, c, n, t1, t2 } = p;
  const tr = (a + c) / 2, disc = Math.sqrt(((a - c) / 2) ** 2 + (b / 2) ** 2);
  const l1 = tr + disc, l2 = tr - disc;
  const big = Math.max(Math.abs(l1), Math.abs(l2));
  let dir: V3;
  if (big * r * r > 0.003 * r && Math.abs(l1 - l2) > 0.3 * big) {
    const lmin = Math.abs(l1) < Math.abs(l2) ? l1 : l2;
    // eigenvector of [[a, b/2],[b/2, c]] for lmin
    let eu = b / 2, ev = lmin - a;
    if (Math.abs(eu) + Math.abs(ev) < 1e-12) { eu = lmin - c; ev = b / 2; }
    if (Math.abs(eu) + Math.abs(ev) < 1e-12) { eu = 1; ev = 0; }
    dir = [eu * t1[0] + ev * t2[0], eu * t1[1] + ev * t2[1], eu * t1[2] + ev * t2[2]];
  } else {
    const ref: V3 = Math.abs(n[1]) < 0.95 ? [0, 1, 0] : [1, 0, 0];
    const k = ref[0] * n[0] + ref[1] * n[1] + ref[2] * n[2];
    dir = [ref[0] - k * n[0], ref[1] - k * n[1], ref[2] - k * n[2]];
  }
  let l = Math.hypot(dir[0], dir[1], dir[2]);
  if (!(l > 1e-12)) { dir = [...t1]; l = 1; }
  dir = [dir[0] / l, dir[1] / l, dir[2] / l];
  // consistent sign (prefer +Y, then +X)
  const sgn = Math.abs(dir[1]) > 0.2 ? Math.sign(dir[1]) : Math.sign(dir[0] || 1);
  return [dir[0] * sgn, dir[1] * sgn, dir[2] * sgn];
}

// ───────────────────────────── instances ─────────────────────────────

/** Instance data of one patch cell (world positions in double precision). */
export interface InstanceSet {
  n: number;
  pos: Float64Array;   // 3n, world
  rot: Float32Array;   // 9n, columns X, Y, Z (unit)
  scl: Float32Array;   // 3n, metres (size × jitter)
  col: Float32Array;   // 3n, tint multipliers
  phase: Float32Array; // n
  /** Mosaics: how the wall curves around the instance (MicroSystem.linkMosaic), height = x·lx² + y·lx·lz + z·lz² (units of size). */
  bend?: Float32Array; // 3n
  /** Fibres (ProtoDef.lane): place of the instance along its fibre, units of size, modulo LANE_WRAP. */
  along?: Float32Array; // n
  /** Shared-wall prototypes (MicroSystem.linkMosaic): dropped instances, planes to the neighbours. */
  off?: Uint8Array;    // n
  nb?: Float32Array;   // 16n
}

function newSet(cap: number): InstanceSet {
  return { n: 0, pos: new Float64Array(cap * 3), rot: new Float32Array(cap * 9), scl: new Float32Array(cap * 3), col: new Float32Array(cap * 3), phase: new Float32Array(cap) };
}

function trim(s: InstanceSet): InstanceSet {
  const n = s.n;
  return { n, pos: s.pos.slice(0, n * 3), rot: s.rot.slice(0, n * 9), scl: s.scl.slice(0, n * 3), col: s.col.slice(0, n * 3), phase: s.phase.slice(0, n), ...(s.along ? { along: s.along.slice(0, n) } : {}) };
}

/**
 * Extent of a prototype's geometry around its origin, in geometry units (= def.size): how far it
 * reaches below the origin (`below`, ≥ 0) and sideways (`reach`, radius in the XZ plane).
 */
export interface ProtoExtent {
  below: number;
  reach: number;
}

/** Instances whose foot lies farther than this (× size) from the true surface are snapped onto it. */
export const FOOT_TOL = 0.04;
/** … and dropped if they are still farther than this after the snap. */
export const FOOT_REJECT = 0.12;
/**
 * Open shapes: the surface dropping below the instance's tangent plane by more than EDGE_DROP × size
 * at EDGE_RADII × size (8 directions) is a convex edge nearby (a lip, a rim).
 */
export const EDGE_DROP = 0.35;
export const EDGE_RADII: readonly number[] = [1.5, 2.25];

/** Period of InstanceSet.along (units of size): the shader's patterns along a fibre repeat after it. */
export const LANE_WRAP = 64;

/**
 * Fibres of `def.lane` on a patch: parallel lanes, each a chain of overlapping segments. The lanes are
 * the lines where the surface meets a family of parallel planes fixed in the world, so they run on from
 * patch to patch without a break; the direction of the planes is the fibre direction of the patch
 * rounded to a coarse set (≈ 20° apart), the same for whole regions. The random numbers belong to the
 * lane, not to the segment: overlapping segments of one fibre look the same.
 */
function placeLanes(
  def: ProtoDef, protoIndex: number, patch: Patch, L0: [number, number, number], cells: number,
  dist?: (x: number, y: number, z: number) => number, ext: ProtoExtent = { below: 0.1, reach: 0 },
): InstanceSet {
  const sp = def.spacing, size = def.size, { p0, n, t1, t2, a, b, c, gu, gv } = patch;
  const dot = (p: V3, q: V3) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
  const cross = (p: V3, q: V3): V3 => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
  const unit = (v: V3): V3 => { const l = Math.hypot(...v) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
  const coarse = (v: V3, k: number): V3 => unit([Math.round(v[0] * k), Math.round(v[1] * k), Math.round(v[2] * k)]);
  let F = coarse(patch.fibre, 3), B = cross(coarse(n, 2), F);
  if (Math.hypot(...B) < 0.5 || Math.abs(dot(F, n)) > 0.6) { F = patch.fibre; B = cross(n, F); }
  B = unit(B);
  const w = def.lane!.pitch * size, st = def.lane!.step * size;
  const Fu = dot(F, t1), Fv = dot(F, t2), Fn = dot(F, n), Bu = dot(B, t1), Bv = dot(B, t2), Bn = dot(B, n);
  const det = Fu * Bv - Fv * Bu;
  // (the planes cut a tilted surface wider apart: the fibres get as much wider)
  const wide = 1 / Math.max(Math.hypot(Bu, Bv), 0.6);
  const a0 = dot(p0, F), b0 = dot(p0, B), h = 0.9 * cells * sp;
  const k0 = Math.ceil((b0 - h) / w), k1 = Math.floor((b0 + h) / w);
  const j0 = Math.floor((a0 - h) / st) - 1, j1 = Math.ceil((a0 + h) / st) + 1;
  const out = newSet(Math.max(16, (k1 - k0 + 1) * (j1 - j0 + 1)));
  out.along = new Float32Array(out.phase.length);
  const seed = protoIndex * 7919 + 29;
  for (let k = k0; k <= k1; k++) {
    const rng = new Rng(hash4(k, 0, 0, seed)), lane = rng.next(), shift = rng.next();
    for (let j = j0; j <= j1; j++) {
      const A = (j + shift + 0.12 * (hash4(k, j, 1, seed) / 4294967296 - 0.5)) * st;
      let u = 0, v = 0, q = 0;
      for (let it = 0; it < 4; it++) {
        const al = A - a0 - q * Fn, be = k * w - b0 - q * Bn;
        u = (al * Bv - be * Fv) / det; v = (be * Fu - al * Bu) / det;
        q = a * u * u + b * u * v + c * v * v + gu * u + gv * v;
      }
      if (!(Math.hypot(u, v) < h)) continue;
      const x: V3 = [0, 0, 0];
      for (let i = 0; i < 3; i++) x[i] = p0[i] + u * t1[i] + v * t2[i] + q * n[i];
      if (x.some((c_, i) => !(c_ >= L0[i] * sp && c_ < (L0[i] + cells) * sp))) continue;
      const hu = 2 * a * u + b * v + gu, hv = b * u + 2 * c * v + gv;
      let N: V3 = [0, 0, 0];
      for (let i = 0; i < 3; i++) N[i] = n[i] - hu * t1[i] - hv * t2[i];
      N = unit(N);
      if (dist && !settle(def, x, N, size, dist, ext)) continue;
      const i = out.n;
      emit(out, def, x, N, cross(B, N), [0, 0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, lane]);
      if (out.n > i) { out.along[i] = A / size - Math.floor(A / size / LANE_WRAP) * LANE_WRAP; out.scl[i * 3 + 2] *= wide; }
    }
  }
  return trim(out);
}

/**
 * Snap a foot onto the true surface (`x`, `n` are corrected in place) and check that the structure's
 * underside stays inside the tissue. False: drop the instance.
 */
function settle(def: ProtoDef, x: V3, n: V3, size: number, dist: (x: number, y: number, z: number) => number, ext: ProtoExtent): boolean {
  let sd = dist(x[0], x[1], x[2]);
  if (!(Math.abs(sd) < def.spacing * 2)) return false;
  if (Math.abs(sd) > FOOT_TOL * size) {
    // two Newton steps along the normal, then the normal again
    for (let it = 0; it < 2 && Math.abs(sd) > FOOT_TOL * size * 0.25; it++) {
      x[0] -= sd * n[0]; x[1] -= sd * n[1]; x[2] -= sd * n[2];
      sd = dist(x[0], x[1], x[2]);
    }
    if (!(Math.abs(sd) < FOOT_REJECT * size)) return false;
    const e = 0.1 * size;
    const a = dist(x[0] + e, x[1] - e, x[2] - e), b = dist(x[0] - e, x[1] - e, x[2] + e);
    const c = dist(x[0] - e, x[1] + e, x[2] - e), d = dist(x[0] + e, x[1] + e, x[2] + e);
    const gx = a - b - c + d, gy = -a - b + c + d, gz = -a + b - c + d;
    const gl = Math.hypot(gx, gy, gz);
    if (!(gl > 0)) return false;
    n[0] = gx / gl; n[1] = gy / gl; n[2] = gz / gl;
  }
  // the structure's underside stays inside the tissue (thin walls, rims)
  const D = Math.max(def.embed + ext.below, 2.5 * FOOT_TOL) * size;
  return !(dist(x[0] - n[0] * D, x[1] - n[1] * D, x[2] - n[2] * D) > 0);
}

/**
 * Generate instances of `def` on a patch inside the patch cell whose lattice origin is `L0`
 * (integer lattice coordinates, cell = PATCH lattice cells per edge).
 *
 * `dist(x,y,z)` (optional): the SDF of the patch's layer, to validate every instance against the
 * true surface. The quadric is fitted over a whole patch cell (8 spacings: 3.7 mm for alveoli) and
 * strays from strongly curved surfaces (an alveolar sac, the rim where a bronchiole opens into it):
 * instances hovered in the air or poked out through the other side of a thin wall. With `dist`,
 *  - a foot farther than FOOT_TOL × size from the surface is snapped onto it along the quadric
 *    normal (its normal re-estimated from the SDF) and dropped if still off by FOOT_REJECT × size;
 *  - the part of the structure under the surface must stay inside the tissue: the point below the
 *    foot at the structure's depth (embed + `ext.below`) and, for open shapes (cups seen from
 *    behind), three points at ⅔ of its lateral reach and half that depth must not lie in free
 *    space — otherwise the instance would show through a thin wall or overhang a rim; nor may the
 *    surface fall away (EDGE_DROP) within EDGE_RADII sizes: a lip seen from the airway is a convex
 *    edge the coarser mesh levels round off, and cups on the true surface right behind it showed
 *    under the rendered lip (resp_bronchiole).
 */
export function placeOnPatch(
  def: ProtoDef, protoIndex: number, patch: Patch, L0: [number, number, number], cells: number,
  dist?: (x: number, y: number, z: number) => number, ext: ProtoExtent = { below: 0.1, reach: 0 },
): InstanceSet {
  if (def.lane) return placeLanes(def, protoIndex, patch, L0, cells, dist, ext);
  const sp = def.spacing;
  const { p0, n, t1, t2, a, b, c, gu, gv } = patch;
  // dominant axis of the normal → columns along it
  const ax = [Math.abs(n[0]), Math.abs(n[1]), Math.abs(n[2])];
  const k = ax[0] >= ax[1] && ax[0] >= ax[2] ? 0 : ax[1] >= ax[2] ? 1 : 2;
  const o1 = (k + 1) % 3, o2 = (k + 2) % 3;
  const nk = n[k];
  const extraP = Math.min(1, 1 / Math.abs(nk) - 1);
  const kMin = L0[k] * sp, kMax = (L0[k] + cells) * sp;
  const out = newSet(Math.ceil(cells * cells * 2));
  const x: V3 = [0, 0, 0];
  const quad = (u: number, v: number) => a * u * u + b * u * v + c * v * v + gu * u + gv * v;
  const seed = protoIndex * 7919 + 17;

  for (let i = 0; i < cells; i++) {
    for (let j = 0; j < cells; j++) {
      const gi = L0[o1] + i, gj = L0[o2] + j;
      // lattice key independent of the patch: (axis, i, j) plus the column's k-range of this patch cell
      const li: V3 = [0, 0, 0];
      li[o1] = gi; li[o2] = gj; li[k] = L0[k];
      const rng = new Rng(hash4(li[0], li[1], li[2], seed + k * 101));
      const count = 1 + (rng.next() < extraP ? 1 : 0);
      for (let e = 0; e < count; e++) {
        // two instances in one column are stratified (one per half) so they never overlap
        const jit = def.jitter;
        const r1 = count === 1 ? rng.range(0.5 - jit, 0.5 + jit) : rng.range(0.25 - 0.45 * jit, 0.25 + 0.45 * jit) + 0.5 * e;
        const r2 = rng.range(0.5 - jit, 0.5 + jit);
        x[o1] = (gi + r1) * sp;
        x[o2] = (gj + r2) * sp;
        // solve for x[k] on the quadric (fixed-point iterations)
        const d1 = x[o1] - p0[o1], d2 = x[o2] - p0[o2];
        const nFix = n[o1] * d1 + n[o2] * d2;
        const u0 = t1[o1] * d1 + t1[o2] * d2, v0 = t2[o1] * d1 + t2[o2] * d2;
        let dk = -nFix / nk;
        for (let it = 0; it < 3; it++) {
          const u = u0 + t1[k] * dk, v = v0 + t2[k] * dk;
          dk = (quad(u, v) - nFix) / nk;
        }
        x[k] = p0[k] + dk;
        // consume the per-instance random numbers before rejecting (keeps the sequence stable)
        const rr = [rng.next(), rng.next(), rng.next(), rng.next(), rng.next(), rng.next(), rng.next(), rng.next(), rng.next(), rng.next()];
        if (!(x[k] >= kMin && x[k] < kMax)) continue;
        const du = x[0] - p0[0], dv = x[1] - p0[1], dw = x[2] - p0[2];
        const u = t1[0] * du + t1[1] * dv + t1[2] * dw;
        const v = t2[0] * du + t2[1] * dv + t2[2] * dw;
        // surface normal of the quadric
        const hu = 2 * a * u + b * v + gu, hv = b * u + 2 * c * v + gv;
        let nx = n[0] - hu * t1[0] - hv * t2[0], ny = n[1] - hu * t1[1] - hv * t2[1], nz = n[2] - hu * t1[2] - hv * t2[2];
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;
        if (dist) {
          const size = def.size * (def.scale[0] + (def.scale[1] - def.scale[0]) * rr[3]);
          const N: V3 = [nx, ny, nz];
          if (!settle(def, x, N, size, dist, ext)) continue;
          [nx, ny, nz] = N;
          if (def.open && ext.reach > 0) {
            const [b1, b2] = tangentFrame([nx, ny, nz]);
            // (1) the underside at ⅔ of the reach stays in the tissue; (2) no convex edge (a rim, a lip)
            // within 2.5 reaches: the meshed surface rounds such edges off at a distance, and cups on
            // the true surface behind them showed under the rendered lip
            const R = ext.reach * size * (2 / 3), h = Math.max(def.embed + ext.below, 2.5 * FOOT_TOL) * size * 0.5;
            let bad = false;
            for (let q = 0; q < 8 && !bad; q++) {
              const th = q * (Math.PI / 4) + rr[1] * 2 * Math.PI;
              const tu = Math.cos(th), tv = Math.sin(th);
              const t0 = tu * b1[0] + tv * b2[0], t1 = tu * b1[1] + tv * b2[1], t2 = tu * b1[2] + tv * b2[2];
              if (q % 3 === 0) bad = dist(x[0] + t0 * R - nx * h, x[1] + t1 * R - ny * h, x[2] + t2 * R - nz * h) > 0;
              for (let e = 0; e < EDGE_RADII.length && !bad; e++) {
                const Re = EDGE_RADII[e] * size;
                bad = dist(x[0] + t0 * Re, x[1] + t1 * Re, x[2] + t2 * Re) > EDGE_DROP * size;
              }
            }
            if (bad) continue;
          }
        }
        emit(out, def, x, [nx, ny, nz], patch.fibre, rr);
      }
    }
  }
  return trim(out);
}

/** Append one instance: orientation from normal (+ fibre), random tilt/twist, scale and tint jitter. */
function emit(out: InstanceSet, def: ProtoDef, x: V3, nrm: V3, fibre: V3, r: number[]): void {
  const i = out.n;
  if (i * 3 + 3 > out.pos.length) return;
  // tilt the up axis
  const tilt = def.tilt * Math.sqrt(r[0]);
  const ta = r[1] * Math.PI * 2;
  const [b1, b2] = tangentFrame(nrm);
  const st = Math.sin(tilt), ct = Math.cos(tilt);
  const dx = Math.cos(ta) * st, dy = Math.sin(ta) * st;
  let Y: V3 = [
    nrm[0] * ct + b1[0] * dx + b2[0] * dy,
    nrm[1] * ct + b1[1] * dx + b2[1] * dy,
    nrm[2] * ct + b1[2] * dx + b2[2] * dy,
  ];
  let l = Math.hypot(Y[0], Y[1], Y[2]) || 1;
  Y = [Y[0] / l, Y[1] / l, Y[2] / l];
  // X: fibre direction (tangent prototypes) or a random twist
  let X: V3;
  if (def.orient === 'tangent') {
    const tw = (r[2] * 2 - 1) * def.twist;
    const k = fibre[0] * Y[0] + fibre[1] * Y[1] + fibre[2] * Y[2];
    let fx = fibre[0] - k * Y[0], fy = fibre[1] - k * Y[1], fz = fibre[2] - k * Y[2];
    l = Math.hypot(fx, fy, fz);
    if (!(l > 1e-9)) { const [q] = tangentFrame(Y); fx = q[0]; fy = q[1]; fz = q[2]; l = 1; }
    fx /= l; fy /= l; fz /= l;
    // rotate about Y by tw:  X = f cos + (Y × f) sin
    const cx = Y[1] * fz - Y[2] * fy, cy = Y[2] * fx - Y[0] * fz, cz = Y[0] * fy - Y[1] * fx;
    const c = Math.cos(tw), s = Math.sin(tw);
    X = [fx * c + cx * s, fy * c + cy * s, fz * c + cz * s];
  } else {
    const [q1, q2] = tangentFrame(Y);
    const tw = r[2] * Math.PI * 2;
    const c = Math.cos(tw), s = Math.sin(tw);
    X = [q1[0] * c + q2[0] * s, q1[1] * c + q2[1] * s, q1[2] * c + q2[2] * s];
  }
  // Z = X × Y (right-handed basis X, Y, Z)
  const Z: V3 = [X[1] * Y[2] - X[2] * Y[1], X[2] * Y[0] - X[0] * Y[2], X[0] * Y[1] - X[1] * Y[0]];

  const u = def.scale[0] + (def.scale[1] - def.scale[0]) * r[3];
  const sx = def.size * u * (1 + def.aniso[0] * (r[4] * 2 - 1));
  const sy = def.size * u * (1 + def.aniso[1] * (r[5] * 2 - 1));
  const sz = def.size * u * (1 + def.aniso[2] * (r[6] * 2 - 1));
  // sink along the (tilted) up axis so the structure looks rooted
  const sink = def.embed * sy;
  out.pos[i * 3] = x[0] - Y[0] * sink;
  out.pos[i * 3 + 1] = x[1] - Y[1] * sink;
  out.pos[i * 3 + 2] = x[2] - Y[2] * sink;
  out.rot.set(X, i * 9); out.rot.set(Y, i * 9 + 3); out.rot.set(Z, i * 9 + 6);
  out.scl[i * 3] = sx; out.scl[i * 3 + 1] = sy; out.scl[i * 3 + 2] = sz;
  const br = 1 + def.tint * (r[7] * 2 - 1);
  const hue = def.tint * 0.5 * (r[8] * 2 - 1);
  out.col[i * 3] = br * (1 + hue); out.col[i * 3 + 1] = br; out.col[i * 3 + 2] = br * (1 - hue);
  out.phase[i] = r[9];
  out.n++;
}
