/**
 * Main-thread spatial queries against the compiled anatomy: collision distance, region lookup,
 * surface projection, the structure under the crosshair. Cheap enough to call a few dozen times per
 * frame. Distances go through the geometry-only trees (CompiledLayer.geo / Anatomy.hullGeo: the
 * label-only copies such as the brain's gyri removed — the surface the mesher draws); labels and
 * tissues are read from the full trees.
 */
import type { Box, CNode, V3 } from '../sdf/types';
import { evalD, evalInfo, evalBelow, BELOW_SLACK, type Info } from '../sdf/evalScalar';
import type { Anatomy } from './registry';
import type { LabelDef, LayerId } from './types';
import { LAYERS, layerShown } from './types';
import type { AppState, Region } from '../app/state';

export interface FreeInfo { d: number; layer: LayerId | null; lid: number; tid: number }

/**
 * A deformation of the drawn anatomy (physiology animation, src/physio): the meshes are the rest
 * anatomy moved by a displacement field. free() answers for the DRAWN space through it.
 */
export interface Deform {
  /** The field is drawn (otherwise the queries are plain). */
  readonly active: boolean;
  /** Changes whenever the field changed (clearance caches key on it). */
  readonly epoch: number;
  /**
   * Rest point of drawn point (x,y,z) into out; returns the factor (0…1] by which a rest-space
   * distance near it is scaled to a lower bound of the drawn distance.
   */
  toRest(x: number, y: number, z: number, out: Float64Array | number[]): number;
  /** Motion of the drawn point (x,y,z) since the previous frame into out; false = none (FlightModel carry). */
  carry?(x: number, y: number, z: number, out: Float64Array | number[]): boolean;
  /** Where rest point (x,y,z) is drawn now: X + d(X). */
  toDrawn?(x: number, y: number, z: number, out: Float64Array | number[]): void;
  /** Bound of how far any drawn wall within r of (x,y,z) moves between two moments (FlightModel cache). */
  drift?(x: number, y: number, z: number, r: number): number;
}

/** Surface hit by the view ray (the structure under the crosshair). */
export interface AimHit {
  /** Distance along the ray (m). */
  t: number;
  lid: number;
  label: LabelDef | null;
  layer: LayerId;
  /** Hit point (on the surface; for an opening: where the ray enters it). */
  p: V3;
  /**
   * The ray entered a cavity through an opening in the skin (nostril, mouth, ear canal) and its
   * walls deep inside are too dark to see from outside: the label names that cavity.
   */
  opening?: boolean;
}

/** Fields that name a cavity the view ray looks into from outside (see AimHit.opening). */
export interface AimOpenings {
  /** Outer body shape (geometry-only). */
  hull: CNode;
  lumens: CNode;
}

/** A layer as the queries see it: full tree (labels, tissues) + geometry-only tree (distances). */
export interface LayerRoot {
  id: LayerId;
  root: CNode;
  /** `root` without its label-only subtrees (=== root when it has none). */
  geo: CNode;
}

/**
 * Incremental sphere trace of one view ray against several layer roots (the structure under the
 * crosshair). Each root keeps its own Lipschitz lower bound along the ray (d·κ − (t − t_eval)) and
 * its bounding-box interval, so a step re-evaluates only the root that currently limits it — about
 * one SDF evaluation per step instead of one per layer. The hit tolerance widens with distance like
 * a cone a fraction of a pixel wide. `run(budgetMs)` advances until done or until the time budget
 * is spent, so the trace can also be spread over frames.
 */
export class AimTrace {
  /** Finished (hit or miss). */
  done = false;
  hit: AimHit | null = null;
  /** SDF evaluations so far (profiling / tests). */
  evals = 0;
  private t: number;
  private readonly tEnd: number;
  private readonly roots: { id: LayerId; root: CNode; geo: CNode; lo: number; hi: number; d: number; te: number }[] = [];
  private steps = 0;

  constructor(
    private readonly labels: readonly LabelDef[],
    targets: readonly LayerRoot[],
    private readonly o: V3,
    private readonly dir: V3,
    tMax: number,
    /** Hit tolerance at the origin (m); it grows with distance (AIM_CONE·t). */
    private readonly eps: number,
    /** Origin outside the body with the skin opaque: name cavities looked into (AimHit.opening). */
    private readonly openings: AimOpenings | null = null,
  ) {
    let t0 = Infinity, t1 = 0;
    for (const L of targets) {
      const [lo, hi] = rayBox(o, dir, L.geo.bb);
      if (!(hi >= lo) || hi < 0 || lo > tMax) continue;
      this.roots.push({ id: L.id, root: L.root, geo: L.geo, lo: Math.max(0, lo), hi: Math.min(hi, tMax), d: 0, te: NaN });
      t0 = Math.min(t0, Math.max(0, lo));
      t1 = Math.max(t1, Math.min(hi, tMax));
    }
    this.t = t0;
    this.tEnd = t1;
    if (!this.roots.length) this.done = true;
  }

  /** Lower bound of root r's distance at ray parameter t. */
  private lb(r: AimTrace['roots'][number], t: number): number {
    if (t < r.lo) return r.lo - t; // the surface lies inside the root's box
    if (t > r.hi) return Infinity; // the ray has left the box for good
    return Number.isNaN(r.te) ? -Infinity : r.d * (r.d > 0 ? KAPPA : 1) - (t - r.te);
  }

  private tol(t: number): number {
    return Math.max(this.eps, t * AIM_CONE);
  }

  /** Advance the trace; returns true when finished. `budgetMs` ≤ 0: run to the end. */
  run(budgetMs = 0): boolean {
    if (this.done) return true;
    const start = budgetMs > 0 ? performance.now() : 0;
    const { o, dir, roots } = this;
    for (;;) {
      if (++this.steps > MAX_AIM_STEPS || this.t > this.tEnd) { this.done = true; return true; }
      // root with the smallest lower bound; make its bound exact
      let best = Infinity, bi = -1;
      for (let i = 0; i < roots.length; i++) {
        const v = this.lb(roots[i], this.t);
        if (v < best) { best = v; bi = i; }
      }
      if (bi < 0) { this.done = true; return true; }
      const r = roots[bi];
      if (r.te !== this.t && this.t >= r.lo) {
        const t = this.t;
        r.d = evalD(r.geo, o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t);
        r.te = t;
        this.evals++;
        if (budgetMs > 0 && performance.now() - start > budgetMs) return false;
        continue; // re-pick: another root may now limit the step
      }
      const tol = this.tol(this.t);
      if (r.te === this.t && r.d < tol) { this.finish(r); return true; }
      this.t += Math.max(best, tol * 0.5);
    }
  }

  private finish(r: AimTrace['roots'][number]): void {
    const { o, dir } = this;
    const at = (t: number): V3 => [o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t];
    const t = this.t;
    // label just inside the visible surface (non-keepInside: a cavity cut through a solid answers
    // with the cavity's lining, like the material on screen)
    const pi = at(t + Math.max(r.d, 0) + this.tol(t));
    const lid = evalInfo(r.root, pi[0], pi[1], pi[2], { d: 0, tid: 0, lid: 0 }).lid;
    this.hit = { t, lid, label: this.label(lid), layer: r.id, p: at(t) };
    this.done = true;
    const op = this.openings;
    if (!op) return;
    // looked into an opening of the skin: deep walls are dark from outside (render/cavity.ts) — name
    // the cavity at the entrance instead. Trace the hull backwards from the hit to the entrance.
    const p = this.hit.p;
    let h = evalD(op.hull, p[0], p[1], p[2]);
    if (!(h < -OPENING_DEPTH)) return;
    let tc = t;
    for (let i = 0; i < 40 && h < 0 && tc > 0; i++) {
      tc -= Math.max(-h * KAPPA, this.tol(tc) * 0.5);
      const q = at(tc);
      h = evalD(op.hull, q[0], q[1], q[2]);
    }
    if (h < 0) return;
    // a little inside the entrance (but not past the hit)
    const ti = Math.min(t, tc + Math.max(OPENING_PROBE, this.tol(tc)));
    const q = at(ti);
    const info = evalInfo(op.lumens, q[0], q[1], q[2], { d: 0, tid: 0, lid: 0 }, true);
    if (!(info.d < 0) || !(info.lid > 0)) return;
    this.hit = { t: tc, lid: info.lid, label: this.label(info.lid), layer: r.id, p: at(tc), opening: true };
  }

  private label(lid: number): LabelDef | null {
    return lid > 0 ? this.labels[lid] ?? null : null;
  }
}

/** Safety factor of sphere-tracing steps (ellipsoid distances and displacement are approximate). */
const KAPPA = 0.9;
const MAX_AIM_STEPS = 600;
/** Hit tolerance per metre of ray (rad): ≈ 0.6 px at a 70° field of view and 768 px height. */
export const AIM_CONE = 1e-3;
/**
 * A hit this deep under the skin, seen from outside through an opening, is too dark to see (the
 * cavity shading of render/cavity.ts leaves ≈ 30 % of the light at 8 mm).
 */
const OPENING_DEPTH = 0.008;
/** Probe depth behind the skin when naming the cavity of an opening (m). */
const OPENING_PROBE = 0.002;
/** Farthest structure the crosshair names (m): the whole body seen from the overview points. */
export const AIM_MAX_DIST = 4;

/** Ray (o + t·d) ∩ axis-aligned box → [tNear, tFar] (tNear > tFar: no hit). */
function rayBox(o: V3, d: V3, b: Box): [number, number] {
  let lo = -Infinity, hi = Infinity;
  for (let i = 0; i < 3; i++) {
    const inv = 1 / d[i];
    let a = (b[i] - o[i]) * inv, c = (b[i + 3] - o[i]) * inv;
    if (a > c) { const s = a; a = c; c = s; }
    if (Number.isNaN(a) || Number.isNaN(c)) {
      // parallel to the slab: inside or never
      if (o[i] < b[i] || o[i] > b[i + 3]) return [1, 0];
      continue;
    }
    if (a > lo) lo = a;
    if (c < hi) hi = c;
  }
  return [lo, hi];
}

export class AnatomyRuntime {
  private info: Info = { d: 0, tid: 0, lid: 0 };
  private solidCache: LayerRoot[] = [];
  private solidKey: Record<LayerId, boolean> | null = null;
  private solidXray = false;

  constructor(public readonly anatomy: Anatomy, private readonly state: AppState) {}

  /**
   * Solid layers that currently collide (shown solid layers: visible and not hidden by X-ray, see
   * types.ts layerShown). Cached until state.layers or state.xray changes.
   */
  private solidRoots(): LayerRoot[] {
    // AppState.setLayer replaces the layers object, so identity is a valid cache key
    if (this.solidKey === this.state.layers && this.solidXray === this.state.xray) return this.solidCache;
    const out: LayerRoot[] = [];
    for (const id of LAYERS) {
      const L = this.anatomy.layers[id];
      if (L.solid && L.root && layerShown(this.state, id)) out.push({ id, root: L.root, geo: L.geo ?? L.root });
    }
    this.solidCache = out;
    this.solidKey = this.state.layers;
    this.solidXray = this.state.xray;
    return out;
  }

  /** Index (in solidRoots()) of the layer that was nearest at the last free() query. */
  private freeFirst = 0;

  /**
   * Distance to the nearest visible solid surface (positive = free space). The layers are a min-query:
   * the last nearest layer first (queries come in nearby bursts: collision, gradients), then the
   * others only below the best value so far (evalBelow: exact there, so the minimum is bit-identical
   * to evaluating every layer).
   */
  free(x: number, y: number, z: number): number {
    const D = this.deform;
    if (D && D.active) {
      // physiology animation: the static SDF at the inverse-deformed point, scaled by the local
      // distortion bound (what is drawn moves; the observer must neither enter nor stick to it)
      const r = this.restP, k = D.toRest(x, y, z, r);
      return this.freeRest(r[0], r[1], r[2]) * k;
    }
    return this.freeRest(x, y, z);
  }

  /**
   * Deformation of the drawn anatomy (physiology animation; set by App). Only free() (collision,
   * auto-scale, autopilot) answers in the drawn space; every other query takes REST-space points
   * (App maps the observer with physio.rest()).
   */
  deform: Deform | null = null;
  private readonly restP = new Float64Array(3);

  /** Where rest point (x,y,z) is drawn now (FlightModel.place: poses are rest-space points). */
  toDrawn(x: number, y: number, z: number, out: V3): void {
    const D = this.deform;
    if (D && D.active && D.toDrawn) D.toDrawn(x, y, z, out);
    else { out[0] = x; out[1] = y; out[2] = z; }
  }

  /** Rest point of a drawn point (FlightModel.restPos). */
  toRestPoint(x: number, y: number, z: number, out: V3): void {
    const D = this.deform;
    if (D && D.active) D.toRest(x, y, z, out);
    else { out[0] = x; out[1] = y; out[2] = z; }
  }

  /** Motion of the drawn space at (x,y,z) since the previous frame (FlightModel: moving walls carry the observer). */
  carry(x: number, y: number, z: number, out: V3): boolean {
    const D = this.deform;
    return !!(D && D.active && D.carry && D.carry(x, y, z, out));
  }

  /** FreeField.drift: how much free() within r of (x,y,z) can change between two moments (0: still). */
  drift(x: number, y: number, z: number, r: number): number {
    const D = this.deform;
    if (!D || !D.active) return 0;
    return D.drift ? D.drift(x, y, z, r) : Infinity;
  }

  /** Changes whenever free() may answer differently at the same point (FlightModel cache key). */
  get epoch(): number {
    const D = this.deform;
    return D && D.active ? D.epoch : 0;
  }

  /** free() of the rest (static) anatomy. */
  freeRest(x: number, y: number, z: number): number {
    const roots = this.solidRoots(), n = roots.length;
    if (!n) return Infinity;
    const f = this.freeFirst < n ? this.freeFirst : 0;
    let best = evalD(roots[f].geo, x, y, z), win = f;
    for (let i = 0; i < n; i++) {
      if (i === f) continue;
      const d = evalBelow(roots[i].geo, x, y, z, best + BELOW_SLACK);
      if (d < best) { best = d; win = i; }
    }
    this.freeFirst = win;
    return best;
  }

  freeInfo(x: number, y: number, z: number): FreeInfo {
    const r: FreeInfo = { d: Infinity, layer: null, lid: 0, tid: 0 };
    for (const L of this.solidRoots()) {
      evalInfo(L.root, x, y, z, this.info);
      if (this.info.d < r.d) { r.d = this.info.d; r.layer = L.id; r.lid = this.info.lid; r.tid = this.info.tid; }
    }
    return r;
  }

  /**
   * Normalised gradient of free() (points away from the nearest surface). Central differences:
   * the tetrahedral stencil invents a sideways component along creases of min()/max().
   */
  freeGradient(x: number, y: number, z: number, eps: number, rest = false): V3 {
    const f = (a: number, b: number, c: number) => (rest ? this.freeRest(a, b, c) : this.free(a, b, c));
    const gx = f(x + eps, y, z) - f(x - eps, y, z);
    const gy = f(x, y + eps, z) - f(x, y - eps, z);
    const gz = f(x, y, z + eps) - f(x, y, z - eps);
    const l = Math.hypot(gx, gy, gz) || 1;
    return [gx / l, gy / l, gz / l];
  }

  /** Signed distance to the outer body shape (negative inside the body). */
  hullD(x: number, y: number, z: number): number {
    const h = this.anatomy.hullGeo ?? this.anatomy.hull;
    return h ? evalD(h, x, y, z) : 1;
  }

  /** Signed distance to the glass layer (membranes: cornea, lens, eardrum, valve cusps; negative inside), 1 without it. */
  glassD(x: number, y: number, z: number): number {
    const g = this.anatomy.layers.glass;
    const n = g?.geo ?? g?.root;
    return n ? evalD(n, x, y, z) : 1;
  }

  /** Signed distance to all cavities (negative inside a lumen). */
  lumenD(x: number, y: number, z: number): number {
    return this.anatomy.lumens ? evalD(this.anatomy.lumens, x, y, z) : 1;
  }

  /** Whether a point lies in the hollow of the stomach or the bowels (the lumens walled by the gut layer). */
  inGut(x: number, y: number, z: number): boolean {
    return this.anatomy.lumenSystems.some((s) => s.wallLayer === 'gut' && evalBelow(s.root, x, y, z, BELOW_SLACK) < 0);
  }

  /** Distance + tissue + label of a specific layer at a point. */
  layerInfo(layer: LayerId, x: number, y: number, z: number): Info | null {
    const root = this.anatomy.layers[layer].root;
    if (!root) return null;
    return evalInfo(root, x, y, z, { d: 0, tid: 0, lid: 0 });
  }

  /** What structure is the observer in / near. */
  region(x: number, y: number, z: number): Region {
    const A = this.anatomy;
    const lab = (lid: number) => (lid > 0 ? A.labels[lid] ?? null : null);
    // inside a solid (noclip)? keepInside: name the solid, not a cavity carved next to it
    for (const id of LAYERS) {
      const L = A.layers[id];
      if (!L.solid || !L.root || !layerShown(this.state, id)) continue;
      // inside the drawn surface (geometry-only: cheap); then the label from the full tree
      if (!(evalBelow(L.geo ?? L.root, x, y, z, BELOW_SLACK) < 0)) continue;
      evalInfo(L.root, x, y, z, this.info, true);
      return { lid: this.info.lid, label: lab(this.info.lid), where: 'solid', layer: id };
    }
    // inside a cavity: name the cavity itself, not the nearest structure protruding into it
    if (A.lumens) {
      evalInfo(A.lumens, x, y, z, this.info, true);
      if (this.info.d < 0) return { lid: this.info.lid, label: lab(this.info.lid), where: 'lumen' };
    }
    // otherwise: the nearest visible surface — read its label ON the surface (far from a surface the
    // dominant leaf of an approximate field is not necessarily the nearest one)
    let best = Infinity, bestRoot: CNode | null = null, bestGeo: CNode | null = null;
    const consider = (root: CNode | null | undefined, geo: CNode | null | undefined) => {
      if (!root) return;
      const g = geo ?? root;
      const d = evalBelow(g, x, y, z, best + BELOW_SLACK);
      if (d < best) { best = d; bestRoot = root; bestGeo = g; }
    };
    const inside = this.hullD(x, y, z) < 0;
    if (!inside && A.hull && this.state.layers.body) consider(A.hull, A.hullGeo);
    // (outside with the skin hidden the muscles are the outermost layer: they are named first; in the
    // body cavity they form its wall around the organs)
    else for (const id of (inside ? ['organs', 'gut', 'vessels', 'nervous', 'skeleton', 'muscles'] : ['muscles', 'organs', 'gut', 'skeleton', 'vessels', 'nervous']) as LayerId[]) {
      if (layerShown(this.state, id)) consider(A.layers[id].root, A.layers[id].geo);
    }
    if (!bestRoot || !bestGeo) return { lid: 0, label: null, where: inside ? 'cavity' : 'outside' };
    const lid = this.surfaceLid(bestRoot, bestGeo, x, y, z, best);
    return { lid, label: lab(lid), where: inside ? 'cavity' : 'outside', dist: best };
  }

  private aimCache: LayerRoot[] = [];
  private aimKey: [Record<LayerId, boolean> | null, boolean] = [null, false];

  /**
   * Layers the view ray stops at: the visible solid layers and the transparent membranes (cornea,
   * lens, eardrum — visible surfaces too); with x-ray the skin layer ('body': skin and the walls
   * drawn with it) is see-through, as on screen.
   */
  aimTargets(): LayerRoot[] {
    const s = this.state;
    if (this.aimKey[0] === s.layers && this.aimKey[1] === s.xray) return this.aimCache;
    const out = this.solidRoots().filter((L) => !(s.xray && L.id === 'body'));
    const glass = this.anatomy.layers.glass;
    if (glass?.root && s.layers.glass) out.push({ id: 'glass', root: glass.root, geo: glass.geo ?? glass.root });
    this.aimCache = out;
    this.aimKey = [s.layers, s.xray];
    return out;
  }

  /**
   * Start an incremental trace of the view ray o + t·dir (dir normalised) for the structure under
   * the crosshair; `scale` is the observer size (hit tolerance). Advance it with `run(budgetMs)`.
   */
  beginAim(o: V3, dir: V3, scale: number, tMax = AIM_MAX_DIST): AimTrace {
    const A = this.anatomy, s = this.state;
    const openings = A.hull && A.lumens && s.layers.body && !s.xray && this.hullD(o[0], o[1], o[2]) > 0
      ? { hull: A.hullGeo ?? A.hull, lumens: A.lumens } : null;
    return new AimTrace(A.labels, this.aimTargets(), o, dir, tMax, Math.max(scale * 0.01, 2e-7), openings);
  }

  /** Structure under the crosshair (synchronous). */
  aim(x: number, y: number, z: number, dx: number, dy: number, dz: number, scale: number, tMax = AIM_MAX_DIST): AimHit | null {
    const tr = this.beginAim([x, y, z], [dx, dy, dz], scale, tMax);
    tr.run(0);
    return tr.hit;
  }

  /**
   * Label of the surface point of `root` nearest to (x,y,z): a few Newton steps on its geometry-only
   * tree `geo` (d0: distance to it), then evalInfo of the full tree.
   */
  private surfaceLid(root: CNode, geo: CNode, x: number, y: number, z: number, d0: number): number {
    let d = d0;
    for (let i = 0; i < 5 && Math.abs(d) > 2e-5; i++) {
      const e = Math.max(Math.abs(d) * 0.01, 1e-6);
      const gx = evalD(geo, x + e, y, z) - evalD(geo, x - e, y, z);
      const gy = evalD(geo, x, y + e, z) - evalD(geo, x, y - e, z);
      const gz = evalD(geo, x, y, z + e) - evalD(geo, x, y, z - e);
      const l = Math.hypot(gx, gy, gz) / (2 * e);
      if (!(l > 1e-6)) break;
      const s = d / (l * l * 2 * e);
      x -= gx * s; y -= gy * s; z -= gz * s;
      d = evalD(geo, x, y, z);
    }
    // read the label just inside the surface so the owning structure (not empty space) answers
    evalInfo(root, x, y, z, this.info, true);
    return this.info.lid;
  }

  /**
   * Project a point onto the nearest visible solid surface (few Newton steps).
   * Returns null if no surface within maxDist.
   */
  projectToSurface(p: V3, maxDist: number): { p: V3; n: V3; tid: number; layer: LayerId } | null {
    // (rest space, like every query but free())
    let x = p[0], y = p[1], z = p[2];
    for (let i = 0; i < 6; i++) {
      const d = this.freeRest(x, y, z);
      if (Math.abs(d) > maxDist) return null;
      const g = this.freeGradient(x, y, z, Math.max(Math.abs(d) * 0.05, 1e-7), true);
      x -= g[0] * d; y -= g[1] * d; z -= g[2] * d;
      if (Math.abs(d) < maxDist * 1e-3) break;
    }
    const fi = this.freeInfo(x, y, z);
    if (!fi.layer || Math.abs(fi.d) > maxDist * 0.05) return null;
    const n = this.freeGradient(x, y, z, maxDist * 0.01 + 1e-7, true);
    return { p: [x, y, z], n, tid: fi.tid, layer: fi.layer };
  }
}
