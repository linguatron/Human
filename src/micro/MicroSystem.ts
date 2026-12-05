/**
 * Cell-scale micro structures (villi, cilia, alveoli, red blood cells, ...) instanced around the camera.
 * OWNER: render agent (docs/ARCHITECTURE.md §5.5).
 *
 * Active while state.effectiveScale < 2 mm. Each frame (≤ ~2 ms CPU):
 *  1. Survey: a few surface projections around the observer discover nearby tissues
 *     (TissueDef.micro → prototype) and seed patch cells.
 *  2. Collect: best-first flood fill over the prototype's patch cells (8×8 lattice columns) from the
 *     seeds, nearest first; unknown cells are evaluated (projection + quadric fit + deterministic
 *     placement, see surface.ts) within a time budget and cached, so the set fills in over a few
 *     frames and stays stable while flying.
 *  3. Assemble: nearest cells first until the instance budget (4000 × quality.microDensity) is met;
 *     per-instance scale fades in with cell age, out towards the edge of the filled region and near
 *     the ends of the prototype's scale range [size/50, size×3]. Matrices are written relative to
 *     an anchor at the camera (mesh.position) so float32 stays precise at micrometre scale.
 *  4. Blood: red cells drift and tumble inside blood-filled lumens (blood.ts).
 */
import * as THREE from 'three';
import type { AnatomyRuntime } from '../anatomy/runtime';
import type { Physio } from '../physio';
import type { AppState } from '../app/state';
import type { V3 } from '../sdf/types';
import {
  MICRO_MAX_SCALE, PATCH_CELLS, PROTO_INDEX, PROTOS, scaleVisibility, surfaceProtoFor, type ProtoDef,
} from './catalog';
import { fitPatch, placeOnPatch, SurfaceProbe, type InstanceSet, type ProbeHit, type ProtoExtent } from './surface';
import { BloodField } from './blood';
import { buildMicroGeometry } from './geometries';
import { createMicroMaterial } from './microMaterials';
import { Rng, unitVector } from './random';

/** Region radius = REGION_K × observer size. */
export const REGION_K = 40;
/** Instance budget at microDensity = 1. */
export const BASE_BUDGET = 4000;
/** Max red cells at microDensity = 1 (part of the budget). */
export const RBC_MAX = 1500;
/** CPU time (ms) per frame for SDF work: cell evaluation / blood validation. */
export const EVAL_BUDGET_MS = 1.0;
export const BLOOD_BUDGET_MS = 1.4;

const RBC = PROTO_INDEX.get('rbc')!;

interface CellRec {
  proto: number;
  ix: number; iy: number; iz: number;
  cx: number; cy: number; cz: number;
  /** 0 empty, 1 instances, 2 surface of another prototype's tissue */
  state: 0 | 1 | 2;
  inst: InstanceSet | null;
  foreign: number;
  fp: V3 | null;
  born: number;
  shown: number;
  used: number;
  /** Hull depth of the cell's surface (m, clamped ±HULL_DEPTH_CAP; NaN until needed): cavity occlusion. */
  depth: number;
}

/** Clamp of the per-instance hull depth (same as the chunk attribute). */
export const HULL_DEPTH_CAP = 0.05;

interface Seed { proto: number; ix: number; iy: number; iz: number; t: number }

interface ProtoRt {
  def: ProtoDef;
  vis: number;
  mesh: THREE.InstancedMesh | null;
  cap: number;
  count: number;
}

interface HeapNode { d: number; proto: number; ix: number; iy: number; iz: number }

/** Minimal binary min-heap on `d`. */
class Heap {
  private a: HeapNode[] = [];
  get size(): number { return this.a.length; }
  clear(): void { this.a.length = 0; }
  push(n: HeapNode): void {
    const a = this.a;
    a.push(n);
    let i = a.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (a[p].d <= n.d) break;
      a[i] = a[p]; i = p;
    }
    a[i] = n;
  }
  pop(): HeapNode {
    const a = this.a;
    const top = a[0];
    const last = a.pop()!;
    if (a.length) {
      let i = 0;
      for (;;) {
        const l = i * 2 + 1, r = l + 1;
        let m = i;
        let md = last.d;
        if (l < a.length && a[l].d < md) { m = l; md = a[l].d; }
        if (r < a.length && a[r].d < md) { m = r; }
        if (m === i) break;
        a[i] = a[m]; i = m;
      }
      a[i] = last;
    }
    return top;
  }
}

/** k-th smallest of a[0..n) (0-based), in place (quickselect). */
export function kth(a: Float32Array, n: number, k: number): number {
  let lo = 0, hi = n - 1;
  while (lo < hi) {
    const pivot = a[(lo + hi) >> 1];
    let i = lo, j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else return a[k];
  }
  return a[k];
}

const key = (p: number, x: number, y: number, z: number) => `${p}:${x}:${y}:${z}`;
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export interface MicroStats {
  active: boolean;
  instances: number;
  rbc: number;
  cells: number;
  listCells: number;
  seeds: number;
  sdfEvals: number;
  prunes: number;
  perProto: Record<string, number>;
  frameMs: number;
}

export class MicroSystem {
  /** Observer position used for the last frame (world). */
  private readonly cam: V3 = [0, 0, 0];
  private readonly camV = new THREE.Vector3();
  private readonly probe: SurfaceProbe;
  private readonly blood: BloodField;
  private readonly protos: ProtoRt[];
  private readonly matClosed = createMicroMaterial(false);
  private readonly matOpen = createMicroMaterial(true);
  private readonly geoms = new Map<number, THREE.BufferGeometry>();
  private readonly extents = new Map<number, ProtoExtent>();
  private readonly cells = new Map<string, CellRec>();
  private readonly seeds = new Map<string, Seed>();
  private readonly heap = new Heap();
  private readonly visited = new Set<string>();
  private list: CellRec[] = [];
  private dists = new Float32Array(0);
  private sel = new Float32Array(0);
  private dirty = true;
  private lastCollectCam: V3 = [Infinity, 0, 0];
  private lastCollectT = -1;
  private lastSurveyCam: V3 = [Infinity, 0, 0];
  private surveyTimer = 0;
  private visKey = '';
  private time = 0;
  private rEdge = 0;
  private lastScale = 0;
  private lastCam: V3 = [Infinity, 0, 0];
  private wasActive = false;
  private inactiveFor = 0;
  private failed = false;
  private readonly rng = new Rng(12345);
  private readonly dir: number[] = [0, 0, 0];
  private stat: MicroStats = { active: false, instances: 0, rbc: 0, cells: 0, listCells: 0, seeds: 0, sdfEvals: 0, prunes: 0, perProto: {}, frameMs: 0 };
  /** Physiology animation (set by App): rest-space placement, pulsatile blood flow. */
  physio: Pick<Physio, 'active' | 'rest' | 'bloodFlow'> | null = null;

  constructor(
    readonly scene: THREE.Scene,
    readonly runtime: AnatomyRuntime,
    readonly state: AppState,
  ) {
    const A = runtime.anatomy;
    this.probe = new SurfaceProbe(A, () => this.state.layers);
    this.blood = new BloodField(A.lumens ? this.probe : null, A.tissues);
    this.blood.flowOf = (tid, lid) => this.physio ? this.physio.bloodFlow(A.tissues[tid]?.key, A.labels[lid]?.key) : 1;
    this.protos = PROTOS.map((def) => ({ def, vis: 0, mesh: null, cap: 0, count: 0 }));
  }

  /** Per frame. Only active when state.effectiveScale is small enough for the nearby tissue. */
  update(camera: THREE.PerspectiveCamera, dt: number): void {
    const t0 = performance.now();
    dt = Math.min(Math.max(dt, 0), 0.1);
    this.time += dt;
    try {
      this.step(camera, dt, t0);
      this.failed = false;
    } catch (e) {
      if (!this.failed) console.error('[micro]', e);
      this.failed = true;
      this.hideAll();
    }
    this.stat.frameMs = performance.now() - t0;
  }

  /** Diagnostics (instances per prototype, cache sizes, SDF evaluations, frame time). */
  stats(): MicroStats {
    return this.stat;
  }

  private step(camera: THREE.PerspectiveCamera, dt: number, t0: number): void {
    const s = this.state.effectiveScale;
    if (!(s < MICRO_MAX_SCALE) || !this.probe.roots.length && !this.runtime.anatomy.lumens) {
      if (this.wasActive) this.hideAll();
      this.wasActive = false;
      if (this.stat.active || this.stat.instances) {
        this.stat = { ...this.stat, active: false, instances: 0, rbc: 0, listCells: 0, sdfEvals: 0, perProto: {} };
      }
      this.inactiveFor += dt;
      if (this.inactiveFor > 10 && this.cells.size) this.clearCaches();
      return;
    }
    this.inactiveFor = 0;
    this.stat.active = true;
    camera.getWorldPosition(this.camV);
    const cam = this.cam;
    cam[0] = this.camV.x; cam[1] = this.camV.y; cam[2] = this.camV.z;
    // physiology animation: place on the REST anatomy around the camera's rest point; the instances
    // are drawn moved by d (microMaterials.ts), the anchor (mesh.position = cam) with them
    if (this.physio?.active) this.physio.rest(cam[0], cam[1], cam[2], cam);
    if (this.probe.sync()) this.clearCaches();
    const evals0 = this.probe.evals;

    const R = REGION_K * s;
    const budget = Math.max(0, Math.round(BASE_BUDGET * this.state.quality.microDensity));

    let vk = '';
    for (let i = 0; i < this.protos.length; i++) {
      const rt = this.protos[i];
      rt.vis = scaleVisibility(rt.def, s);
      if (rt.vis > 0) vk += i + ',';
    }
    if (vk !== this.visKey) { this.visKey = vk; this.dirty = true; }
    const jump = Math.hypot(cam[0] - this.lastCam[0], cam[1] - this.lastCam[1], cam[2] - this.lastCam[2]);
    if (!this.wasActive || jump > R || Math.abs(Math.log(s / Math.max(this.lastScale, 1e-12))) > 0.7) this.rEdge = 0;
    this.lastScale = s;
    this.lastCam = [cam[0], cam[1], cam[2]];
    this.wasActive = true;

    // prune the SDF to a region around the observer that covers the region and the patch cells
    let cmax = 0;
    for (const sd of this.seeds.values()) cmax = Math.max(cmax, this.protos[sd.proto].def.spacing * PATCH_CELLS);
    this.probe.focus(cam, R + 2.5 * cmax);

    // blood first (decides how much of the budget red cells get)
    this.blood.step(cam, s, dt);
    const rbcVis = this.protos[RBC].vis;
    const rbcBudget = this.blood.presence > 0 && rbcVis > 0
      ? Math.min(Math.round(RBC_MAX * this.state.quality.microDensity), Math.round(budget * 0.45)) : 0;
    const surfBudget = budget - rbcBudget;

    this.survey(cam, R, s, dt, t0 + EVAL_BUDGET_MS);
    this.collect(cam, R, surfBudget, t0 + EVAL_BUDGET_MS);

    for (const rt of this.protos) rt.count = 0;
    const nSurf = this.assemble(cam, R, surfBudget, dt);
    let nRbc = 0;
    if (rbcBudget > 0) {
      const rt = this.protos[RBC];
      if (this.ensureMesh(RBC, rbcBudget)) {
        const m = rt.mesh!;
        const mat = m.instanceMatrix.array as Float32Array;
        const col = m.instanceColor!.array as Float32Array;
        const dep = m.geometry.getAttribute('aDepth').array as Float32Array;
        nRbc = this.blood.collect(cam, R, rt.def.spacing, rt.def.size, rbcBudget, this.time, dt, t0 + BLOOD_BUDGET_MS, rbcVis,
          (x, y, z, rot, sc, tint, f) => {
            const i = rt.count;
            if (i >= rt.cap) return false;
            const o = i * 16, k = sc * f;
            mat[o] = rot[0] * k; mat[o + 1] = rot[1] * k; mat[o + 2] = rot[2] * k; mat[o + 3] = 0;
            mat[o + 4] = rot[3] * k; mat[o + 5] = rot[4] * k; mat[o + 6] = rot[5] * k; mat[o + 7] = 0;
            mat[o + 8] = rot[6] * k; mat[o + 9] = rot[7] * k; mat[o + 10] = rot[8] * k; mat[o + 11] = 0;
            mat[o + 12] = x - cam[0]; mat[o + 13] = y - cam[1]; mat[o + 14] = z - cam[2]; mat[o + 15] = 1;
            col[i * 3] = tint; col[i * 3 + 1] = tint; col[i * 3 + 2] = tint;
            dep[i] = 0; // blood inside vessels: never seen through an opening
            rt.count++;
            return true;
          });
      }
    }
    this.commit(cam);

    // cache housekeeping
    if (this.cells.size > 6000) {
      for (const [k, c] of this.cells) if (this.time - c.used > 2) this.cells.delete(k);
    }

    const per: Record<string, number> = {};
    for (const rt of this.protos) if (rt.count) per[rt.def.key] = rt.count;
    this.stat = {
      ...this.stat,
      instances: nSurf + nRbc, rbc: nRbc, cells: this.cells.size, listCells: this.list.length, seeds: this.seeds.size,
      sdfEvals: this.probe.evals - evals0, prunes: this.probe.prunes, perProto: per,
    };
  }

  // ───────────────────────────── discovery ─────────────────────────────

  private readonly nearTmp = { d: 0, layer: -1, tid: 0 };

  /** Survey sample: cheap tissue pre-check at p, full projection only for visible prototypes. */
  private probeAt(x: number, y: number, z: number, maxDist: number): void {
    const near = this.probe.nearest(x, y, z, this.nearTmp);
    if (near.layer < 0 || !(Math.abs(near.d) <= Math.min(maxDist, this.probe.margin))) return;
    const p = surfaceProtoFor(this.runtime.anatomy.tissues[near.tid]?.micro);
    if (p < 0 || !(this.protos[p].vis > 0)) return;
    this.register(this.probe.project(x, y, z, maxDist, this.protos[p].def.spacing, near));
  }

  private register(hit: ProbeHit | null): void {
    if (!hit) return;
    const p = surfaceProtoFor(this.runtime.anatomy.tissues[hit.tid]?.micro);
    if (p < 0) return;
    this.seed(p, hit.p);
  }

  private seed(p: number, pt: V3): void {
    if (!(this.protos[p].vis > 0)) return;
    const C = this.protos[p].def.spacing * PATCH_CELLS;
    const ix = Math.floor(pt[0] / C), iy = Math.floor(pt[1] / C), iz = Math.floor(pt[2] / C);
    const k = key(p, ix, iy, iz);
    const old = this.seeds.get(k);
    if (old) { old.t = this.time; return; }
    this.seeds.set(k, { proto: p, ix, iy, iz, t: this.time });
    this.dirty = true;
  }

  /** A few projections per frame around the observer to find nearby tissues. */
  private survey(cam: V3, R: number, s: number, dt: number, deadline: number): void {
    // prune seeds that are far away, old or of invisible prototypes
    for (const [k, sd] of this.seeds) {
      const C = this.protos[sd.proto].def.spacing * PATCH_CELLS;
      const d = Math.hypot((sd.ix + 0.5) * C - cam[0], (sd.iy + 0.5) * C - cam[1], (sd.iz + 0.5) * C - cam[2]);
      if (d > R + C || this.time - sd.t > 8 || !(this.protos[sd.proto].vis > 0)) this.seeds.delete(k);
    }
    if (!this.probe.roots.length) return;
    this.surveyTimer -= dt;
    const moved = Math.hypot(cam[0] - this.lastSurveyCam[0], cam[1] - this.lastSurveyCam[1], cam[2] - this.lastSurveyCam[2]);
    if (this.surveyTimer <= 0 || moved > s * 0.5) {
      this.surveyTimer = 0.25;
      this.lastSurveyCam = [...cam];
      this.probeAt(cam[0], cam[1], cam[2], R);
    }
    const n = this.seeds.size === 0 ? 4 : 1;
    for (let i = 0; i < n && performance.now() < deadline; i++) {
      unitVector(this.rng.next(), this.rng.next(), this.dir);
      const r = R * 0.9 * Math.cbrt(this.rng.next());
      this.probeAt(cam[0] + this.dir[0] * r, cam[1] + this.dir[1] * r, cam[2] + this.dir[2] * r, R * 0.5);
    }
    if (this.seeds.size > 64) {
      const all = [...this.seeds.entries()].sort((a, b) => a[1].t - b[1].t);
      for (let i = 0; i < all.length - 64; i++) this.seeds.delete(all[i][0]);
    }
  }

  // ───────────────────────────── cells ─────────────────────────────

  private collect(cam: V3, R: number, budget: number, deadline: number): void {
    const moved = Math.hypot(cam[0] - this.lastCollectCam[0], cam[1] - this.lastCollectCam[1], cam[2] - this.lastCollectCam[2]);
    if (!this.dirty && moved < R * 0.05 && this.time - this.lastCollectT < 0.5) return;
    this.lastCollectCam = [...cam];
    this.lastCollectT = this.time;
    const heap = this.heap, visited = this.visited;
    heap.clear();
    visited.clear();
    const push = (p: number, ix: number, iy: number, iz: number) => {
      const k = key(p, ix, iy, iz);
      if (visited.has(k)) return;
      visited.add(k);
      const C = this.protos[p].def.spacing * PATCH_CELLS;
      const d = Math.hypot((ix + 0.5) * C - cam[0], (iy + 0.5) * C - cam[1], (iz + 0.5) * C - cam[2]) - 0.866 * C;
      if (d > R) return;
      heap.push({ d: Math.max(d, 0), proto: p, ix, iy, iz });
    };
    for (const sd of this.seeds.values()) if (this.protos[sd.proto].vis > 0) push(sd.proto, sd.ix, sd.iy, sd.iz);

    const out: CellRec[] = [];
    let total = 0, evaluated = 0, pending = false;
    while (heap.size) {
      const nd = heap.pop();
      const k = key(nd.proto, nd.ix, nd.iy, nd.iz);
      let rec = this.cells.get(k);
      if (!rec) {
        if (performance.now() > deadline) { pending = true; continue; }
        rec = this.evaluate(nd.proto, nd.ix, nd.iy, nd.iz);
        this.cells.set(k, rec);
        evaluated++;
      }
      rec.used = this.time;
      if (rec.state === 1) {
        out.push(rec);
        total += rec.inst!.n;
        if (total > budget * 1.25) break;
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
          if (dx || dy || dz) push(nd.proto, nd.ix + dx, nd.iy + dy, nd.iz + dz);
        }
      } else if (rec.state === 2 && rec.fp) {
        this.seed(rec.foreign, rec.fp);
      }
    }
    this.list = out;
    this.dirty = pending || evaluated > 0;
  }

  private evaluate(p: number, ix: number, iy: number, iz: number): CellRec {
    const def = this.protos[p].def;
    const C = def.spacing * PATCH_CELLS;
    const cx = (ix + 0.5) * C, cy = (iy + 0.5) * C, cz = (iz + 0.5) * C;
    const rec: CellRec = { proto: p, ix, iy, iz, cx, cy, cz, state: 0, inst: null, foreign: -1, fp: null, born: -1, shown: -1, used: this.time, depth: NaN };
    const near = this.probe.nearest(cx, cy, cz, this.nearTmp);
    if (near.layer < 0 || !(Math.abs(near.d) <= 0.9 * C)) return rec;
    // tissue of the nearest surface decides the prototype; foreign tissue → seed its prototype (cheap)
    const q0 = surfaceProtoFor(this.runtime.anatomy.tissues[near.tid]?.micro);
    if (q0 !== p) {
      if (q0 >= 0 && this.protos[q0].vis > 0) { rec.state = 2; rec.foreign = q0; rec.fp = this.probe.roughFoot(cx, cy, cz, near, def.spacing); }
      return rec;
    }
    const hit = this.probe.project(cx, cy, cz, 0.9 * C, def.spacing, near);
    if (!hit) return rec;
    if (Math.max(Math.abs(hit.p[0] - cx), Math.abs(hit.p[1] - cy), Math.abs(hit.p[2] - cz)) > C) return rec;
    const q = surfaceProtoFor(this.runtime.anatomy.tissues[hit.tid]?.micro);
    if (q !== p) {
      if (q >= 0) { rec.state = 2; rec.foreign = q; rec.fp = hit.p; }
      return rec;
    }
    const patch = fitPatch(this.probe, hit, 0.6 * C);
    const layer = hit.layer;
    // every instance is checked against the true surface (surface.ts placeOnPatch), on the layer's tree
    // culled to this cell grown by the reach of the checks: the snap (< 2 spacings), the underside, the
    // lateral points and the edge test (2.25 sizes); exact up to the snap window and the edge drop
    const ext = this.extent(p);
    const sMax = def.size * Math.max(def.scale[0], def.scale[1]);
    const pad = 2 * def.spacing + (2.5 + def.embed + ext.below + ext.reach) * sMax;
    const h = C / 2 + pad;
    const dist = this.probe.localDist(layer, [cx - h, cy - h, cz - h, cx + h, cy + h, cz + h], 1.25 * Math.max(2 * def.spacing, 0.5 * sMax));
    const inst = placeOnPatch(def, p, patch, [ix * PATCH_CELLS, iy * PATCH_CELLS, iz * PATCH_CELLS], PATCH_CELLS, dist, ext);
    if (inst.n > 0) { rec.state = 1; rec.inst = inst; }
    return rec;
  }

  // ───────────────────────────── instances ─────────────────────────────

  /** Geometry of a prototype (built once). */
  private geometry(p: number): THREE.BufferGeometry {
    let geo = this.geoms.get(p);
    if (!geo) {
      geo = buildMicroGeometry(this.protos[p].def.key);
      this.geoms.set(p, geo);
    }
    return geo;
  }

  /** Extent of a prototype's geometry below and around its origin (units of size; cached). */
  private extent(p: number): ProtoExtent {
    let e = this.extents.get(p);
    if (!e) {
      const g = this.geometry(p);
      if (!g.boundingBox) g.computeBoundingBox();
      const b = g.boundingBox!;
      e = { below: Math.max(0, -b.min.y), reach: Math.max(-b.min.x, b.max.x, -b.min.z, b.max.z, 0) };
      this.extents.set(p, e);
    }
    return e;
  }

  private ensureMesh(p: number, need: number): boolean {
    const rt = this.protos[p];
    if (rt.mesh && rt.cap >= need) return true;
    const cap = Math.max(need, 64);
    const geo = this.geometry(p);
    if (rt.mesh) {
      this.scene.remove(rt.mesh);
      rt.mesh.dispose();
    }
    const m = new THREE.InstancedMesh(geo, rt.def.open ? this.matOpen : this.matClosed, cap);
    m.name = `micro:${rt.def.key}`;
    m.frustumCulled = false;
    m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(cap * 3).fill(1), 3);
    m.instanceColor.setUsage(THREE.DynamicDrawUsage);
    // per-instance hull depth (cavity occlusion seen from outside; 0 = none)
    const dep = new THREE.InstancedBufferAttribute(new Float32Array(cap), 1);
    dep.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('aDepth', dep);
    m.count = 0;
    m.visible = false;
    m.raycast = () => {};
    this.scene.add(m);
    rt.mesh = m;
    rt.cap = cap;
    return true;
  }

  private assemble(cam: V3, R: number, budget: number, dt: number): number {
    const list = this.list;
    // pass 1: distances of all candidate instances → radius holding `budget` instances
    let n = 0;
    for (const rec of list) if (this.protos[rec.proto].vis > 0) n += rec.inst!.n;
    if (this.dists.length < n) { this.dists = new Float32Array(n * 2); this.sel = new Float32Array(n * 2); }
    const dists = this.dists;
    let k = 0, near = Infinity;
    for (const rec of list) {
      if (!(this.protos[rec.proto].vis > 0)) continue;
      const P = rec.inst!.pos;
      for (let i = 0; i < rec.inst!.n; i++) {
        const d = Math.hypot(P[i * 3] - cam[0], P[i * 3 + 1] - cam[1], P[i * 3 + 2] - cam[2]);
        dists[k++] = d;
        if (d < near) near = d;
      }
    }
    if (!Number.isFinite(near)) near = 0;
    let rFill = R;
    if (k > budget && budget > 0) {
      this.sel.set(dists.subarray(0, k));
      rFill = kth(this.sel, k, budget - 1);
    }
    const target = Math.min(R, rFill);
    if (this.rEdge <= 0) this.rEdge = target;
    else this.rEdge += (target - this.rEdge) * (1 - Math.exp(-dt * 3));
    const rEdge = Math.min(this.rEdge, R);
    // the edge fade spans the outer third of [nearest, fill radius]
    const e0 = near + (Math.max(rEdge, near) - near) * 0.65;
    let di = 0;

    let total = 0;
    const t = this.time;
    outer: for (const rec of list) {
      const rt = this.protos[rec.proto];
      if (!(rt.vis > 0)) continue;
      if (rec.born < 0 || t - rec.shown > 0.75) rec.born = t;
      rec.shown = t;
      const fb = smooth(0, 0.6, t - rec.born);
      const I = rec.inst!;
      if (!this.ensureMesh(rec.proto, budget)) { di += I.n; continue; }
      const mesh = rt.mesh!;
      const mat = mesh.instanceMatrix.array as Float32Array;
      const col = mesh.instanceColor!.array as Float32Array;
      const dep = mesh.geometry.getAttribute('aDepth').array as Float32Array;
      if (rec.depth !== rec.depth) {
        // hull depth at the first instance (on the surface); the cell is small against the
        // millimetre scale of the occlusion falloff
        const h = this.runtime.hullD(I.pos[0], I.pos[1], I.pos[2]);
        rec.depth = Number.isFinite(h) ? Math.max(-HULL_DEPTH_CAP, Math.min(HULL_DEPTH_CAP, h)) : 0;
      }
      const wave = !!rt.def.wave;
      const d0 = di;
      di += I.n;
      for (let i = 0; i < I.n; i++) {
        const dist = dists[d0 + i];
        if (dist > rEdge) continue;
        const px = I.pos[i * 3], py = I.pos[i * 3 + 1], pz = I.pos[i * 3 + 2];
        const dx = px - cam[0], dy = py - cam[1], dz = pz - cam[2];
        const f = rt.vis * fb * (1 - smooth(e0, rEdge, dist));
        if (f < 0.02) continue;
        if (total >= budget) break outer;
        if (rt.count >= rt.cap) continue;
        const r = I.rot, b = i * 9;
        let Xx = r[b], Xy = r[b + 1], Xz = r[b + 2];
        let Yx = r[b + 3], Yy = r[b + 4], Yz = r[b + 5];
        const Zx = r[b + 6], Zy = r[b + 7], Zz = r[b + 8];
        if (wave) {
          // metachronal beating: tilt about local Z, phase travelling over the surface
          const ph = (px + py * 0.7 + pz * 0.4) / (rt.def.size * 12) + I.phase[i] * 0.6;
          const a = 0.28 * Math.sin(t * 6 - ph * Math.PI * 2);
          const c = Math.cos(a), s = Math.sin(a);
          const nYx = Yx * c + Xx * s, nYy = Yy * c + Xy * s, nYz = Yz * c + Xz * s;
          Xx = Xx * c - Yx * s; Xy = Xy * c - Yy * s; Xz = Xz * c - Yz * s;
          Yx = nYx; Yy = nYy; Yz = nYz;
        }
        const sx = I.scl[i * 3] * f, sy = I.scl[i * 3 + 1] * f, sz = I.scl[i * 3 + 2] * f;
        const o = rt.count * 16;
        mat[o] = Xx * sx; mat[o + 1] = Xy * sx; mat[o + 2] = Xz * sx; mat[o + 3] = 0;
        mat[o + 4] = Yx * sy; mat[o + 5] = Yy * sy; mat[o + 6] = Yz * sy; mat[o + 7] = 0;
        mat[o + 8] = Zx * sz; mat[o + 9] = Zy * sz; mat[o + 10] = Zz * sz; mat[o + 11] = 0;
        mat[o + 12] = dx; mat[o + 13] = dy; mat[o + 14] = dz; mat[o + 15] = 1;
        const co = rt.count * 3;
        col[co] = I.col[i * 3]; col[co + 1] = I.col[i * 3 + 1]; col[co + 2] = I.col[i * 3 + 2];
        dep[rt.count] = rec.depth;
        rt.count++;
        total++;
      }
    }
    return total;
  }

  /** Upload the written ranges; meshes are anchored at the camera. */
  private commit(cam: V3): void {
    for (const rt of this.protos) {
      const m = rt.mesh;
      if (!m) continue;
      m.count = rt.count;
      m.visible = rt.count > 0;
      if (!rt.count) continue;
      m.position.set(cam[0], cam[1], cam[2]);
      m.instanceMatrix.clearUpdateRanges();
      m.instanceMatrix.addUpdateRange(0, rt.count * 16);
      m.instanceMatrix.needsUpdate = true;
      const c = m.instanceColor!;
      c.clearUpdateRanges();
      c.addUpdateRange(0, rt.count * 3);
      c.needsUpdate = true;
      const d = m.geometry.getAttribute('aDepth') as THREE.InstancedBufferAttribute;
      d.clearUpdateRanges();
      d.addUpdateRange(0, rt.count);
      d.needsUpdate = true;
    }
  }

  private hideAll(): void {
    for (const rt of this.protos) {
      rt.count = 0;
      if (rt.mesh) { rt.mesh.count = 0; rt.mesh.visible = false; }
    }
  }

  private clearCaches(): void {
    this.cells.clear();
    this.seeds.clear();
    this.list = [];
    this.dirty = true;
    this.blood.reset();
  }

  dispose(): void {
    for (const rt of this.protos) {
      if (rt.mesh) {
        this.scene.remove(rt.mesh);
        rt.mesh.dispose();
        rt.mesh = null;
      }
    }
    for (const g of this.geoms.values()) g.dispose();
    this.geoms.clear();
    this.matClosed.dispose();
    this.matOpen.dispose();
    this.cells.clear();
    this.seeds.clear();
  }
}
