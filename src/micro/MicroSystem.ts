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
 *     the ends of the prototype's scale range (catalog.ts far): the instance keeps its footprint, sinks
 *     into the wall and takes its colour. Matrices are written relative to
 *     an anchor at the camera (mesh.position) so float32 stays precise at micrometre scale.
 *     Each instance goes to the mesh of its level of detail (distance in units of its size) and
 *     variant (goblet cells among the ciliated ones). A prototype's `cost` is its share of the budget.
 *  4. Blood: red cells, platelets and white cells drift and tumble inside blood-filled lumens
 *     (blood.ts), in glowing plasma with the far cells out of focus (plasma.ts).
 */
import * as THREE from 'three';
import type { AnatomyRuntime } from '../anatomy/runtime';
import type { Physio } from '../physio';
import type { AppState } from '../app/state';
import type { CNode, V3 } from '../sdf/types';
import {
  MICRO_MAX_SCALE, PATCH_CELLS, PROTO_INDEX, PROTOS, scaleVisibility, surfaceProtoFor, type ProtoDef,
} from './catalog';
import { fitPatch, LANE_WRAP, placeOnPatch, SurfaceProbe, type InstanceSet, type ProbeHit, type ProtoExtent } from './surface';
import { BLOOD_KIND, BloodField } from './blood';
import { buildMicroGeometry, microLods } from './geometries';
import { createMicroMaterial, MICRO_UNIFORMS, type MicroMaterialUniforms } from './microMaterials';
import { PlasmaField } from './plasma';
import { LOOK } from '../render/post';
import { evalD, evalInfo, type Info } from '../sdf/evalScalar';
import { getActiveOutput, getActiveRenderer } from '../render/renderer';
import { Rng, unitVector } from './random';

/** Region radius = REGION_K × observer size. */
export const REGION_K = 40;
/** Instance budget at microDensity = 1. */
export const BASE_BUDGET = 4000;
/** Max blood cells at microDensity = 1 (part of the budget). */
export const RBC_MAX = 2200;
/** CPU time (ms) per frame for SDF work: cell evaluation / blood validation. */
export const EVAL_BUDGET_MS = 1.0;
export const BLOOD_BUDGET_MS = 1.4;
/** Common borders of neighbouring cells (linkMosaic): time per frame (ms); the rest goes on in the next one. */
export const LINK_BUDGET_MS = 1.5;
/** … and a cell whose surroundings go on changing is computed again at most this often (s). */
const LINK_AGAIN = 0.4;

/** Observer sizes (m) between which the plasma and the haze of far cells give way to the plain lumen. */
const PLASMA_FADE: readonly [number, number] = [7e-4, 1.8e-3];

/** The vessel around the observer is measured this often (s), at any size of the observer. */
const VESSEL_PERIOD = 0.25;

const RBC = PROTO_INDEX.get('rbc')!;
/** Prototype of each blood.ts BLOOD_KIND. */
const BLOOD_PROTO: readonly number[] = [];
(BLOOD_PROTO as number[])[BLOOD_KIND.RBC] = RBC;
(BLOOD_PROTO as number[])[BLOOD_KIND.PLATELET] = PROTO_INDEX.get('platelet')!;
(BLOOD_PROTO as number[])[BLOOD_KIND.LEUKOCYTE] = PROTO_INDEX.get('leukocyte')!;
/** Neighbours of a shared-wall cell known to its shader. */
const MOSAIC_NB = 8;
/** Directions in which the borders of such a cell are looked for. */
const MOSAIC_DIRS = 40;
/** Largest number of instances drawn at the full / middle level of detail. */
const LOD_CAP: readonly number[] = [700, 1600];
/** Triangles in view aimed at (microDensity = 1): above it the levels of detail move nearer. */
export const TRI_BUDGET = 2_000_000;

interface CellRec {
  proto: number;
  ix: number; iy: number; iz: number;
  cx: number; cy: number; cz: number;
  /** 0 empty, 1 instances, 2 surface of another prototype's tissue */
  state: 0 | 1 | 2;
  inst: InstanceSet | null;
  foreign: number;
  fp: V3 | null;
  /** Tissue of the wall. */
  tid: number;
  born: number;
  shown: number;
  used: number;
  /** Common borders (linkMosaic): identity, version of the thinned set, surroundings last computed. */
  linkId: number; linkVer: number; linkSig: [number, number]; linkT: number;
  /** Hull depth of the cell's surface (m, clamped ±HULL_DEPTH_CAP; NaN until needed): cavity occlusion. */
  depth: number;
}

/** Clamp of the per-instance hull depth (same as the chunk attribute). */
export const HULL_DEPTH_CAP = 0.05;

interface Seed { proto: number; ix: number; iy: number; iz: number; t: number }

/** One instanced mesh: a level of detail of a variant of a prototype. */
interface Slot { mesh: THREE.InstancedMesh; cap: number; count: number; mat: Float32Array; col: Float32Array; dep: Float32Array; seed: Float32Array; nb: Float32Array | null; bend: Float32Array | null }

interface ProtoRt {
  def: ProtoDef;
  vis: number;
  lods: number;
  /** [variant × lods + level of detail] */
  slots: (Slot | null)[];
  count: number;
  /** Its nearest cell of this frame was already met (assemble). */
  seen: boolean;
  /** Tissue whose colour the material has (−1: none yet). */
  wall: number;
  /** Radius of the geometry around its origin, units of size (0: not known yet). */
  bound: number;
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

/** aSeed.w: how far the instance is there (steps of 1/63) and a phase 0…1 in one number. */
const pack = (f: number, phase: number) => Math.round(Math.min(f, 1) * 63) + Math.min(phase, 0.9999);

const key = (p: number, x: number, y: number, z: number) => `${p}:${x}:${y}:${z}`;
/**
 * Least squares for y = A x² + B xz + C z²; sum = Σw·(x⁴, x³z, x²z², xz³, z⁴, x²y, xzy, z²y). A slight pull
 * towards a flat wall keeps cells with neighbours on one side only from flying up.
 */
function solveBend(m: readonly number[], out: Float32Array, o: number): void {
  const e = 0.03 * (m[0] + m[4]) + 1e-9;
  const a = m[0] + e, b = m[1], c = m[2], d = m[2] + e, f = m[3], g = m[4] + e;
  const A = d * g - f * f, B = c * f - b * g, C = b * f - c * d;
  const det = a * A + b * B + c * C;
  if (!(Math.abs(det) > 1e-30)) return;
  const x = (A * m[5] + B * m[6] + C * m[7]) / det;
  const y = (B * m[5] + (a * g - c * c) * m[6] + (b * c - a * f) * m[7]) / det;
  const z = (C * m[5] + (b * c - a * f) * m[6] + (a * d - b * b) * m[7]) / det;
  const lim = 0.45;
  out[o] = Math.max(-lim, Math.min(lim, x)); out[o + 1] = Math.max(-lim, Math.min(lim, y)); out[o + 2] = Math.max(-lim, Math.min(lim, z));
}

/**
 * A villus standing where the lens is leans out of its way: the up axis of the matrix at `o` is sheared
 * away from the camera, which is at −d from the foot. The axis of the finger bends as in the shader
 * (microGlsl.ts VILLUS_BEND).
 */
function leanAside(mat: Float32Array, o: number, r: Float32Array, b: number, dx: number, dy: number, dz: number, size: number, ph: number, s2: number, room: number): void {
  const X = -(dx * r[b] + dy * r[b + 1] + dz * r[b + 2]) / size, h = -(dx * r[b + 3] + dy * r[b + 4] + dz * r[b + 5]) / size;
  const Z = -(dx * r[b + 6] + dy * r[b + 7] + dz * r[b + 8]) / size;
  if (h < 0 || h > 1.4) return;
  const y = Math.max(h - 0.12, 0), g = (0.05 + 0.2 * ph) * y * y;
  let x = g * Math.cos(s2 * 40) - X, z = g * Math.sin(s2 * 40) - Z;
  const l = Math.hypot(x, z);
  if (l >= room) return;
  if (l < 1e-3) { x = 1; z = 0; } else { x /= l; z /= l; }
  const k = (room - l) * (1 - smooth(1.05, 1.4, h)) / Math.max(h, 0.3) * size;
  for (let i = 0; i < 3; i++) mat[o + 4 + i] += (r[b + i] * x + r[b + 6 + i] * z) * k;
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** Lines through a point: the axes and the diagonals of a cube. */
const LINES: readonly V3[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.577, 0.577, 0.577], [0.577, 0.577, -0.577], [0.577, -0.577, 0.577], [-0.577, 0.577, 0.577]];

/** Radius (m) of the tube around p, a point of the lumens L at the distance -d from the wall. */
function boreAt(L: CNode, p: V3, d: number): number {
  const wall = (x: number, y: number, z: number) => {
    let t = -d;
    for (let i = 0; i < 10 && t < 0.05; i++) {
      const q = -evalD(L, p[0] + x * t, p[1] + y * t, p[2] + z * t);
      t += Math.max(q, 0);
      if (q < -0.05 * d) break;
    }
    return t;
  };
  const e = -0.1 * d, gx = evalD(L, p[0] + e, p[1], p[2]) - d, gy = evalD(L, p[0], p[1] + e, p[2]) - d, gz = evalD(L, p[0], p[1], p[2] + e) - d;
  const g = Math.hypot(gx, gy, gz);
  // half the way from the nearest wall to the one across; far from the walls (the field ends some millimetres
  // off them) the narrowest line through p
  if (g > 0.3 * e) return (wall(-gx / g, -gy / g, -gz / g) - d) / 2;
  return Math.min(...LINES.map(([x, y, z]) => (wall(x, y, z) + wall(-x, -y, -z)) / 2));
}

export interface MicroStats {
  active: boolean;
  /** Placed around the observer (perProto: the same, by kind); only those in view are drawn. */
  instances: number;
  /** Triangles drawn. */
  triangles: number;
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
  private readonly plasma: PlasmaField;
  private readonly mats = new Map<number, THREE.Material>();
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
  /** Side planes of the view in camera-relative coordinates (x, y, z normal, inwards). */
  private readonly view = new Float32Array(12);
  private readonly viewMat = new THREE.Matrix4();
  private readonly viewFru = new THREE.Frustum();
  /** Scale of the distances where the level of detail changes (≤ 1, follows TRI_BUDGET). */
  private lodK = 1;
  private lastCollectCam: V3 = [Infinity, 0, 0];
  private lastCollectT = -1;
  private lastSurveyCam: V3 = [Infinity, 0, 0];
  private surveyTimer = 0;
  private visKey = '';
  private time = 0;
  private lamp = 1;
  /** Shared walls (def.mosaic) must be recomputed: the set of instances changed. */
  private linkDirty = false;
  /** Materials whose programs are linked (warm). */
  private readonly linked = new Set<THREE.Material>();
  private readonly linking = new Set<THREE.Material>();
  private linkIds = 0;
  private readonly linkIndex = new Map<string, CellRec>();
  private readonly linkBox = new Float64Array(6);
  private rEdge = 0;
  /** Distance up to which every patch cell is in the list (Infinity: all there are). */
  private rFull = Infinity;
  private lastScale = 0;
  private camera: THREE.PerspectiveCamera | null = null;
  private lastCam: V3 = [Infinity, 0, 0];
  private wasActive = false;
  private inactiveFor = 0;
  private failed = false;
  private readonly rng = new Rng(12345);
  private readonly dir: number[] = [0, 0, 0];
  /** The vessel around the observer as last measured (vesselLight). */
  private readonly vessel = { timer: 0, at: new THREE.Vector3(NaN, NaN, NaN), blood: 0, tube: 0, bore: 0, info: { d: 0, tid: 0, lid: 0 } as Info };
  private stat: MicroStats = { active: false, instances: 0, triangles: 0, rbc: 0, cells: 0, listCells: 0, seeds: 0, sdfEvals: 0, prunes: 0, perProto: {}, frameMs: 0 };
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
    this.protos = PROTOS.map((def) => ({ def, vis: 0, lods: microLods(def.key), slots: [], count: 0, seen: false, wall: -1, bound: 0 }));
    this.plasma = new PlasmaField(scene);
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

  /**
   * The blood around the observer, for the light (post.ts LOOK.blood, vessel, bore): the walls of a vessel sink into
   * the glow of its blood a few radii ahead, those of the lymph's a little farther.
   * In vessels too wide for the micro structures as well, hence apart from step.
   */
  private vesselLight(camera: THREE.PerspectiveCamera, dt: number): void {
    const v = this.vessel, L = this.runtime.anatomy.lumens, s = this.state.effectiveScale;
    if (!L) return;
    camera.getWorldPosition(this.camV);
    const jump = !(this.camV.distanceTo(v.at) < 0.02);
    v.at.copy(this.camV);
    v.timer -= dt;
    if (v.timer <= 0 || jump) {
      v.timer = VESSEL_PERIOD;
      const p: V3 = [this.camV.x, this.camV.y, this.camV.z];
      if (this.physio?.active) this.physio.rest(p[0], p[1], p[2], p);
      const { d, tid } = evalInfo(L, p[0], p[1], p[2], v.info), t = this.runtime.anatomy.tissues[tid];
      const tube = /^((artery|vein)_lumen|lymph_lining)$/.test(t?.key ?? '');
      // (where the wall is hidden there is no vessel to see: the camera flies through its place)
      const there = d < 0 && this.state.layers[tube ? 'vessels' : 'organs'];
      v.blood = there && t?.micro === 'rbc' ? 1 : 0;
      // (chambers of the heart keep the plain fog)
      v.tube = there && tube ? 1 : 0;
      if (v.tube) {
        const bore = boreAt(L, p, d);
        v.bore = v.bore > 0 && !jump && LOOK.vessel > 0.01 ? v.bore * Math.pow(bore / v.bore, 0.5) : bore;
        // (an observer much larger than the vessel only passes through it)
        v.tube = 1 - smooth(1, 2, s / v.bore);
      }
    }
    const k = jump ? 1 : 1 - Math.exp(-dt * 3);
    // (among single cells the plasma has its own light, plasma.ts)
    LOOK.blood += (v.blood * smooth(Math.log(4e-5), Math.log(4e-4), Math.log(s)) - LOOK.blood) * k;
    LOOK.vessel += (v.tube - LOOK.vessel) * k;
    LOOK.bore = v.bore > 0 ? LOOK.bore > 0 && !jump ? LOOK.bore * Math.pow(v.bore / LOOK.bore, k) : v.bore : 0;
  }

  private step(camera: THREE.PerspectiveCamera, dt: number, t0: number): void {
    const s = this.state.effectiveScale;
    this.vesselLight(camera, dt);
    if (!(s < MICRO_MAX_SCALE) || !this.probe.roots.length && !this.runtime.anatomy.lumens) {
      if (this.wasActive) this.hideAll();
      this.wasActive = false;
      if (this.stat.active || this.stat.instances) {
        this.stat = { ...this.stat, active: false, instances: 0, triangles: 0, rbc: 0, listCells: 0, sdfEvals: 0, perProto: {} };
      }
      this.inactiveFor += dt;
      if (this.inactiveFor > 10 && this.cells.size) this.clearCaches();
      return;
    }
    this.inactiveFor = 0;
    this.stat.active = true;
    this.camera = camera;
    if (!this.wasActive) for (const m of this.plasma.meshes) this.warm(m);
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

    // blood first (decides how much of the budget its cells get: most of it away from the walls)
    this.blood.step(cam, s, dt);
    const rbc = this.protos[RBC];
    const rbcVis = rbc.vis;
    const rbcBudget = this.blood.presence > 0 && rbcVis > 0
      ? Math.min(Math.round(RBC_MAX * this.state.quality.microDensity), Math.round(budget * (this.list.length ? 0.5 : 0.9))) : 0;
    const surfBudget = budget - rbcBudget;

    this.survey(cam, R, s, dt, t0 + EVAL_BUDGET_MS);
    this.collect(cam, R, surfBudget, t0 + EVAL_BUDGET_MS);
    if (this.linkDirty && this.linkMosaic(performance.now() + LINK_BUDGET_MS)) this.linkDirty = false;

    // shader clock, flow and light of the plasma
    const U = MICRO_UNIFORMS;
    U.uMcTime.value = this.time % 3600;
    // (the dither of the glow moves from frame to frame only where the temporal anti-aliasing averages it: noise without)
    U.uMcFrame.value = getActiveOutput()?.mode === 'taa' ? (U.uMcFrame.value + 1) % 8 : 0;
    this.lamp += ((this.state.headlamp === false ? 0.2 : 1) - this.lamp) * (1 - Math.exp(-dt * 8));
    U.uMcLamp.value = this.lamp;
    U.uMcAxis.value.set(this.blood.axis[0], this.blood.axis[1], this.blood.axis[2]);
    U.uMcPix.value = 0.5 * (camera.userData.viewportHeight ?? 1080) * camera.projectionMatrix.elements[5];
    const cloud = Math.min(R, BloodField.radius(rbc.def.spacing, Math.max(rbcBudget, Math.round(RBC_MAX * this.state.quality.microDensity * 0.5), 1)));
    // (the larger the observer, the nearer the modelled cells dissolve into the haze of far ones)
    U.uMcHaze.value = cloud * (0.35 + 0.65 * rbcVis);

    for (const rt of this.protos) { rt.count = 0; for (const sl of rt.slots) if (sl) sl.count = 0; }
    this.setView(camera);
    const nSurf = this.assemble(cam, R, surfBudget, dt);
    let nRbc = 0;
    if (rbcBudget > 0) {
      const clear = Math.min(0.75 * s, 3.5 * rbc.def.size) + 0.55 * rbc.def.size;
      nRbc = this.blood.collect(cam, R, rbc.def.spacing, rbc.def.size, clear, rbcBudget, this.time, dt, t0 + BLOOD_BUDGET_MS, rbcVis,
        (kind, x, y, z, dist, rot, rel, tint, f, r1, r2, r3) => {
          const rt = this.protos[BLOOD_PROTO[kind]];
          if (!this.inView(BLOOD_PROTO[kind], x - cam[0], y - cam[1], z - cam[2], rel * rt.def.size)) { rt.count++; return true; }
          const sl = this.slot(BLOOD_PROTO[kind], 0, dist, rbcBudget);
          if (!sl) return false;
          const k = rel * rt.def.size, i = sl.count++, o = i * 16, mat = sl.mat;
          mat[o] = rot[0] * k; mat[o + 1] = rot[1] * k; mat[o + 2] = rot[2] * k; mat[o + 3] = 0;
          mat[o + 4] = rot[3] * k; mat[o + 5] = rot[4] * k; mat[o + 6] = rot[5] * k; mat[o + 7] = 0;
          mat[o + 8] = rot[6] * k; mat[o + 9] = rot[7] * k; mat[o + 10] = rot[8] * k; mat[o + 11] = 0;
          mat[o + 12] = x - cam[0]; mat[o + 13] = y - cam[1]; mat[o + 14] = z - cam[2]; mat[o + 15] = 1;
          sl.col[i * 3] = tint; sl.col[i * 3 + 1] = tint; sl.col[i * 3 + 2] = tint;
          sl.dep[i] = 0; // blood inside vessels: never seen through an opening
          // (the shader dissolves a cell that comes or goes instead of shrinking it)
          sl.seed[i * 4] = r1; sl.seed[i * 4 + 1] = r2; sl.seed[i * 4 + 2] = r3; sl.seed[i * 4 + 3] = pack(f, 0);
          rt.count++;
          return true;
        });
    }
    this.plasma.update(cam, s, this.blood.offset, cloud, this.blood.presence * (1 - smooth(Math.log(PLASMA_FADE[0]), Math.log(PLASMA_FADE[1]), Math.log(s))));
    const triangles = this.balance(dt);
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
      triangles, sdfEvals: this.probe.evals - evals0, prunes: this.probe.prunes, perProto: per,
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
    this.rFull = Infinity;
    while (heap.size) {
      const nd = heap.pop();
      const k = key(nd.proto, nd.ix, nd.iy, nd.iz);
      let rec = this.cells.get(k);
      if (!rec) {
        // (at least one a frame: on a busy machine the survey alone may have used the time up)
        if (evaluated && performance.now() > deadline) { pending = true; continue; }
        rec = this.evaluate(nd.proto, nd.ix, nd.iy, nd.iz);
        this.cells.set(k, rec);
        evaluated++;
      }
      rec.used = this.time;
      if (rec.state === 1) {
        out.push(rec);
        total += rec.inst!.n * this.protos[rec.proto].def.cost;
        // (the field ends in a circle, not along the patch cells: a margin of cells beyond the budget)
        if (total > budget * 1.7) { this.rFull = nd.d; break; }
        for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
          if (dx || dy || dz) push(nd.proto, nd.ix + dx, nd.iy + dy, nd.iz + dz);
        }
      } else if (rec.state === 2 && rec.fp) {
        this.seed(rec.foreign, rec.fp);
      }
    }
    if (out.length !== this.list.length || out.some((r, i) => r !== this.list[i])) this.linkDirty = true;
    this.list = out;
    this.dirty = pending || evaluated > 0;
  }

  private evaluate(p: number, ix: number, iy: number, iz: number): CellRec {
    const def = this.protos[p].def;
    const C = def.spacing * PATCH_CELLS;
    const cx = (ix + 0.5) * C, cy = (iy + 0.5) * C, cz = (iz + 0.5) * C;
    const rec: CellRec = { proto: p, ix, iy, iz, cx, cy, cz, state: 0, inst: null, foreign: -1, fp: null, tid: 0, born: -1, shown: -1, used: this.time, linkId: ++this.linkIds, linkVer: 0, linkSig: [NaN, NaN], linkT: -1, depth: NaN };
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
    if (inst.n > 0) { rec.state = 1; rec.inst = inst; rec.tid = hit.tid; }
    return rec;
  }

  // ───────────────────────────── instances ─────────────────────────────

  /** Geometry of a prototype (built once per level of detail and variant). */
  private geometry(p: number, lod = 0, variant = 0): THREE.BufferGeometry {
    const k = p * 16 + variant * 4 + lod;
    let geo = this.geoms.get(k);
    if (!geo) {
      geo = buildMicroGeometry(this.protos[p].def.key, lod, variant);
      this.geoms.set(k, geo);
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

  private material(p: number): THREE.Material {
    let m = this.mats.get(p);
    if (!m) { m = createMicroMaterial(this.protos[p].def.open, this.protos[p].def); this.mats.set(p, m); }
    return m;
  }

  /**
   * The mesh an instance at distance `dist` goes to (null: full). `need`: instances the farthest
   * level may have to hold.
   */
  private slot(p: number, variant: number, dist: number, need: number): Slot | null {
    const rt = this.protos[p], size = rt.def.size;
    const far = dist / this.lodK;
    // (the nearest few are always the full version, whatever the triangle budget says)
    let lod = rt.lods === 1 || dist < rt.def.lod[0] * size * Math.max(this.lodK, 0.5) ? 0 : far < rt.def.lod[1] * size ? 1 : 2;
    for (; lod < rt.lods; lod++) {
      const i = variant * rt.lods + lod;
      let sl = rt.slots[i] ?? null;
      const cap = Math.max(lod === rt.lods - 1 ? need : Math.min(need, LOD_CAP[lod]), 64);
      if (!sl || (sl.cap < cap && sl.count === 0)) sl = rt.slots[i] = this.createSlot(p, lod, variant, cap, sl);
      if (sl.count < sl.cap) return sl;
    }
    return null;
  }

  private createSlot(p: number, lod: number, variant: number, cap: number, old: Slot | null): Slot {
    const rt = this.protos[p];
    const geo = this.geometry(p, lod, variant);
    if (old) {
      this.scene.remove(old.mesh);
      old.mesh.dispose();
    }
    const m = new THREE.InstancedMesh(geo, this.material(p), cap);
    m.name = `micro:${rt.def.key}`;
    m.frustumCulled = false;
    m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(cap * 3).fill(1), 3);
    m.instanceColor.setUsage(THREE.DynamicDrawUsage);
    const attr = (name: string, n: number) => {
      const a = new THREE.InstancedBufferAttribute(new Float32Array(cap * n), n);
      a.setUsage(THREE.DynamicDrawUsage);
      geo.setAttribute(name, a);
      return a.array as Float32Array;
    };
    // per-instance hull depth (cavity occlusion seen from outside; 0 = none), random numbers of the shader
    const dep = attr('aDepth', 1), seed = attr('aSeed', 4);
    let nb: Float32Array | null = null, bend: Float32Array | null = null;
    if (rt.def.mosaic) {
      bend = attr('aBend', 3);
      // four attributes read from one buffer
      nb = new Float32Array(cap * MOSAIC_NB * 2);
      const buf = new THREE.InstancedInterleavedBuffer(nb, MOSAIC_NB * 2);
      buf.setUsage(THREE.DynamicDrawUsage);
      for (let k = 0; k < MOSAIC_NB / 2; k++) geo.setAttribute(`aNb${k}`, new THREE.InterleavedBufferAttribute(buf, 4, k * 4));
    }
    m.count = 0;
    m.visible = false;
    m.raycast = () => {};
    this.scene.add(m);
    return { mesh: m, cap, count: 0, mat: m.instanceMatrix.array as Float32Array, col: m.instanceColor.array as Float32Array, dep, seed, nb, bend };
  }

  /**
   * Common borders: for every instance of a `mosaic` prototype the planes halfway to its neighbours,
   * in its own frame at the height where the borders meet — m with m·x ≤ 1 inside (mosaicGlsl.ts
   * mcWall). Both neighbours compute the same plane (the metric of stretched cells is the mean of
   * the two), so the borders close up. An instance crowding a neighbour with a higher random number
   * is dropped (`off`): the same set whatever the camera. Only patch cells whose surroundings
   * changed are computed again. The work stops at `until` (performance.now()) and goes on in the next
   * frame: true when all is done. Cells without borders are not drawn, so on a slow machine they come first.
   */
  private linkMosaic(until: number): boolean {
    const at = this.linkIndex;
    at.clear();
    const recs = this.list.filter((r) => this.protos[r.proto].def.mosaic && this.protos[r.proto].vis > 0);
    for (const r of recs) at.set(key(r.proto, r.ix, r.iy, r.iz), r);
    const near = new Map<CellRec, CellRec[]>();
    const around = (r: CellRec): CellRec[] => {
      let l = near.get(r);
      if (l) return l;
      l = [r];
      for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) {
        const o = x || y || z ? at.get(key(r.proto, r.ix + x, r.iy + y, r.iz + z)) : undefined;
        if (o) l.push(o);
      }
      near.set(r, l);
      return l;
    };
    // new cells first, then those whose surroundings have changed; the nearest first (the order of the list),
    // each after the thinning of the cells around it
    let all = true;
    for (const again of [false, true]) for (const r of recs) {
      if (!!r.inst!.nb !== again) continue;
      if (again && this.time - r.linkT < LINK_AGAIN) { all = false; continue; }
      for (const o of around(r)) this.linkCell(o, around(o), 0);
      if (!this.linkCell(r, around(r), 1)) continue;
      r.linkT = this.time;
      if (performance.now() > until) return false;
    }
    return all;
  }

  /** linkMosaic for one cell: pass 0 thins its instances out, pass 1 finds their borders. False: nothing changed. */
  private linkCell(r: CellRec, around: readonly CellRec[], pass: 0 | 1): boolean {
    const box = this.linkBox;
    {
      {
        const I = r.inst!, M = this.protos[r.proto].def, mo = M.mosaic!;
        let sig = 17;
        for (const o of around) sig = (Math.imul(sig, 31) + (pass ? o.linkId * 65537 + o.linkVer : o.linkId)) | 0;
        if (r.linkSig[pass] === sig) return false;
        r.linkSig[pass] = sig;
        const [ax, az] = mo.stretch ?? [1, 1];
        const reach = 2 * mo.cap * M.size, wide = reach * Math.max(ax, az), crowd = (mo.crowd ?? 0.5) * M.spacing;
        const al = 1 / (ax * ax) - 1, be = 1 / (az * az) - 1;
        // instances of the surrounding cells near this one
        box[0] = box[1] = box[2] = Infinity; box[3] = box[4] = box[5] = -Infinity;
        for (let i = 0; i < I.n * 3; i++) { const v = I.pos[i], k = i % 3; if (v < box[k]) box[k] = v; if (v > box[k + 3]) box[k + 3] = v; }
        const cand: [InstanceSet, number][] = [];
        for (const o of around) {
          const J = o.inst!, P = J.pos;
          for (let j = 0; j < J.n; j++) {
            if (pass && J.off![j]) continue;
            const x = P[j * 3], y = P[j * 3 + 1], z = P[j * 3 + 2];
            if (x > box[0] - wide && y > box[1] - wide && z > box[2] - wide && x < box[3] + wide && y < box[4] + wide && z < box[5] + wide) cand.push([J, j]);
          }
        }
        if (!pass) { I.off = new Uint8Array(I.n); r.linkVer++; } else { I.nb = new Float32Array(I.n * MOSAIC_NB * 2); I.bend = new Float32Array(I.n * 3); }
        for (let i = 0; i < I.n; i++) {
          if (pass && I.off![i]) continue;
          const b = i * 9, R = I.rot, px = I.pos[i * 3], py = I.pos[i * 3 + 1], pz = I.pos[i * 3 + 2];
          const m: [number, number, number][] = [];
          // normal equations of the curved wall through the feet of the neighbours (aBend)
          const sum = [0, 0, 0, 0, 0, 0, 0, 0];
          for (const [J, j] of cand) {
            if (J === I && j === i) continue;
            const dx = J.pos[j * 3] - px, dy = J.pos[j * 3 + 1] - py, dz = J.pos[j * 3 + 2] - pz;
            if (Math.abs(dx) > wide || Math.abs(dy) > wide || Math.abs(dz) > wide) continue;
            let nx = dx, ny = dy, nz = dz;
            if (al || be) {
              for (const [S, o] of [[R, b], [J.rot, j * 9]] as const) {
                const u = 0.5 * al * (dx * S[o] + dy * S[o + 1] + dz * S[o + 2]), w = 0.5 * be * (dx * S[o + 6] + dy * S[o + 7] + dz * S[o + 8]);
                nx += u * S[o] + w * S[o + 6]; ny += u * S[o + 1] + w * S[o + 7]; nz += u * S[o + 2] + w * S[o + 8];
              }
            }
            const d2 = dx * nx + dy * ny + dz * nz;
            if (!pass) {
              if (d2 < crowd * crowd && (J.phase[j] > I.phase[i] || (J.phase[j] === I.phase[i] && dx > 0))) { I.off![i] = 1; break; }
              continue;
            }
            if (d2 > reach * reach) continue;
            const lx = (dx * R[b] + dy * R[b + 1] + dz * R[b + 2]) / M.size, ly = (dx * R[b + 3] + dy * R[b + 4] + dz * R[b + 5]) / M.size, lz = (dx * R[b + 6] + dy * R[b + 7] + dz * R[b + 8]) / M.size;
            const l2 = lx * lx + lz * lz;
            if (Math.abs(ly) < 0.6 * Math.sqrt(l2)) {
              const w = 1 / (l2 * l2 * l2 + 1e-6), xx = lx * lx, xz = lx * lz, zz = lz * lz;
              sum[0] += w * xx * xx; sum[1] += w * xx * xz; sum[2] += w * xx * zz; sum[3] += w * xz * zz; sum[4] += w * zz * zz;
              sum[5] += w * xx * ly; sum[6] += w * xz * ly; sum[7] += w * zz * ly;
            }
            const h = mo.crest * I.scl[i * 3 + 1] * (nx * R[b + 3] + ny * R[b + 4] + nz * R[b + 5]);
            const k = 1 / Math.max(0.5 * d2 - h, 0.1 * d2);
            const mx = (nx * R[b] + ny * R[b + 1] + nz * R[b + 2]) * I.scl[i * 3] * k, mz = (nx * R[b + 6] + ny * R[b + 7] + nz * R[b + 8]) * I.scl[i * 3 + 2] * k;
            m.push([mx, mz, (mx * ax) ** 2 + (mz * az) ** 2]);
          }
          if (!pass) continue;
          solveBend(sum, I.bend!, i * 3);
          // the neighbours that really bound the cell (met first in some direction), the nearest 8 of them:
          // the 8 nearest of all sometimes left a side open, and the crest ran out in a spike
          const met = new Set<[number, number, number]>();
          for (let q = 0; q < MOSAIC_DIRS && m.length; q++) {
            const th = (q / MOSAIC_DIRS) * Math.PI * 2, c = Math.cos(th), s = Math.sin(th);
            let best = 0, at_: [number, number, number] | null = null;
            for (const p of m) { const v = p[0] * c + p[1] * s; if (v > best) { best = v; at_ = p; } }
            if (at_) met.add(at_);
          }
          const side = [...met].sort((u, v) => v[2] - u[2]);
          for (let k = 0; k < Math.min(side.length, MOSAIC_NB); k++) { I.nb![(i * MOSAIC_NB + k) * 2] = side[k][0]; I.nb![(i * MOSAIC_NB + k) * 2 + 1] = side[k][1]; }
        }
      }
    }
    return true;
  }

  private assemble(cam: V3, R: number, budget: number, dt: number): number {
    const list = this.list;
    // pass 1: distances of all candidate instances → radius holding `budget` instances
    let n = 0, cost = 0;
    for (const rec of list) if (this.protos[rec.proto].vis > 0) { n += rec.inst!.n; cost += rec.inst!.n * this.protos[rec.proto].def.cost; }
    if (n) budget = Math.floor(budget * n / cost);
    for (const rt of this.protos) rt.seen = false;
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
    const target = Math.min(R, rFill, Math.max(this.rFull, near * 1.5));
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
      if (rec.depth !== rec.depth) {
        // hull depth at the first instance (on the surface); the cell is small against the
        // millimetre scale of the occlusion falloff
        const h = this.runtime.hullD(I.pos[0], I.pos[1], I.pos[2]);
        rec.depth = Number.isFinite(h) ? Math.max(-HULL_DEPTH_CAP, Math.min(HULL_DEPTH_CAP, h)) : 0;
      }
      if (!rt.seen) {
        // the nearest patch of the kind gives the colour the structures fade to
        rt.seen = true;
        const U = this.material(rec.proto).userData.micro as MicroMaterialUniforms, z = rt.def.size;
        if (rt.wall !== rec.tid) { rt.wall = rec.tid; U.uMcWall.value.set(this.runtime.anatomy.tissues[rec.tid].color); }
        U.uMcOrg.value.set(cam[0] / z - Math.floor(cam[0] / z / 64) * 64, cam[1] / z - Math.floor(cam[1] / z / 64) * 64, cam[2] / z - Math.floor(cam[2] / z / 64) * 64);
      }
      const wave = !!rt.def.wave, share = rt.def.variant ?? 0, flat = !!rt.def.mosaic;
      if (flat && !I.nb) { di += I.n; continue; }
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
        if (flat && I.off![i]) continue;
        // out of view: counts as placed (the region does not depend on where the player looks), not drawn
        if (!this.inView(rec.proto, dx, dy, dz, Math.max(I.scl[i * 3], I.scl[i * 3 + 1], I.scl[i * 3 + 2]))) { rt.count++; total++; continue; }
        const ph = I.phase[i], s2 = (ph * 91.7) % 1, s3 = (ph * 313.7) % 1;
        const sl = this.slot(rec.proto, share > 0 && s2 < share ? 1 : 0, dist, budget);
        if (!sl) continue;
        const r = I.rot, b = i * 9, mat = sl.mat, at = sl.count++;
        // an instance that comes or goes keeps its outline and rises out of the wall: a carpet that
        // shrank cell by cell looked like scattered cups
        const sx = I.scl[i * 3], sy = I.scl[i * 3 + 1] * f, sz = I.scl[i * 3 + 2];
        const o = at * 16;
        mat[o] = r[b] * sx; mat[o + 1] = r[b + 1] * sx; mat[o + 2] = r[b + 2] * sx; mat[o + 3] = 0;
        mat[o + 4] = r[b + 3] * sy; mat[o + 5] = r[b + 4] * sy; mat[o + 6] = r[b + 5] * sy; mat[o + 7] = 0;
        if (rt.def.part && dist < 2 * sx) leanAside(mat, o, r, b, dx, dy, dz, sx, ph, s2, rt.def.part);
        mat[o + 8] = r[b + 6] * sz; mat[o + 9] = r[b + 7] * sz; mat[o + 10] = r[b + 8] * sz; mat[o + 11] = 0;
        mat[o + 12] = dx; mat[o + 13] = dy; mat[o + 14] = dz; mat[o + 15] = 1;
        sl.col[at * 3] = I.col[i * 3]; sl.col[at * 3 + 1] = I.col[i * 3 + 1]; sl.col[at * 3 + 2] = I.col[i * 3 + 2];
        sl.dep[at] = rec.depth;
        sl.seed[at * 4] = ph; sl.seed[at * 4 + 1] = s2; sl.seed[at * 4 + 2] = s3;
        if (wave) {
          // metachronal wave: phase travelling over the surface (fraction of a period, in double precision)
          const w = (px + py * 0.7 + pz * 0.4) / (rt.def.size * 14) + ph * 0.09;
          sl.seed[at * 4 + 3] = pack(f, w - Math.floor(w));
        } else sl.seed[at * 4 + 3] = pack(f, I.along ? I.along[i] / LANE_WRAP : 0);
        if (flat) sl.bend!.set(I.bend!.subarray(i * 3, i * 3 + 3), at * 3);
        if (flat) sl.nb!.set(I.nb!.subarray(i * MOSAIC_NB * 2, (i + 1) * MOSAIC_NB * 2), at * MOSAIC_NB * 2);
        rt.count++;
        total++;
      }
    }
    return total;
  }

  /** Side planes of the camera's view (with its zoom and shift), through the camera itself. */
  private setView(camera: THREE.PerspectiveCamera): void {
    const m = this.viewMat.copy(camera.matrixWorld).setPosition(0, 0, 0).invert();
    this.viewFru.setFromProjectionMatrix(m.premultiply(camera.projectionMatrix), camera.coordinateSystem);
    for (let i = 0; i < 4; i++) this.viewFru.planes[i].normal.toArray(this.view, i * 3);
  }

  /** Whether an instance of scale `size` at the camera-relative place can show in the picture. */
  private inView(p: number, dx: number, dy: number, dz: number, size: number): boolean {
    const rt = this.protos[p];
    if (!rt.bound) {
      const g = this.geometry(p), b = (g.boundingBox ?? (g.computeBoundingBox(), g.boundingBox!));
      // (a margin for what the shaders add: beating, bending, relief)
      rt.bound = 0.4 + 1.15 * Math.hypot(Math.max(-b.min.x, b.max.x), Math.max(-b.min.y, b.max.y), Math.max(-b.min.z, b.max.z));
    }
    const r = -rt.bound * size, V = this.view;
    return V[0] * dx + V[1] * dy + V[2] * dz > r && V[3] * dx + V[4] * dy + V[5] * dz > r
      && V[6] * dx + V[7] * dy + V[8] * dz > r && V[9] * dx + V[10] * dy + V[11] * dz > r;
  }

  /** Triangles about to be drawn → where the levels of detail change from the next frame on. */
  private balance(dt: number): number {
    let tri = 0;
    for (const rt of this.protos) for (const sl of rt.slots) if (sl?.count) tri += sl.count * sl.mesh.geometry.index!.count / 3;
    const aim = TRI_BUDGET * this.state.quality.microDensity;
    if (tri > aim) this.lodK = Math.max(this.lodK * Math.exp(-2.5 * dt), 0.2);
    else if (tri < 0.8 * aim) this.lodK = Math.min(this.lodK * Math.exp(0.6 * dt), 1);
    return tri;
  }

  /** Upload the written ranges; meshes are anchored at the camera. */
  /**
   * Whether the material of `m` can be drawn without holding up the frame: every kind of tissue has a program of its
   * own, and compiled on its first draw it stopped the flight for a moment. It is linked in the background instead.
   */
  private warm(m: THREE.Mesh): boolean {
    const mat = m.material as THREE.Material;
    if (this.linked.has(mat)) return true;
    const r = getActiveRenderer(), cam = this.camera;
    if (!r?.compileAsync || !cam) return true;
    if (!this.linking.has(mat)) {
      this.linking.add(mat);
      const done = () => { this.linking.delete(mat); this.linked.add(mat); };
      r.compileAsync(m, cam, this.scene as THREE.Scene).then(done, done);
    }
    return false;
  }

  private commit(cam: V3): void {
    const upload = (a: { clearUpdateRanges(): void; addUpdateRange(start: number, count: number): void; needsUpdate: boolean }, n: number) => {
      a.clearUpdateRanges();
      a.addUpdateRange(0, n);
      a.needsUpdate = true;
    };
    for (const rt of this.protos) for (const sl of rt.slots) {
      if (!sl) continue;
      const m = sl.mesh, n = sl.count;
      m.count = n;
      m.visible = n > 0 && this.warm(m);
      if (!m.visible) continue;
      m.position.set(cam[0], cam[1], cam[2]);
      upload(m.instanceMatrix, n * 16);
      upload(m.instanceColor!, n * 3);
      upload(m.geometry.getAttribute('aDepth') as THREE.InstancedBufferAttribute, n);
      upload(m.geometry.getAttribute('aSeed') as THREE.InstancedBufferAttribute, n * 4);
      if (sl.bend) upload(m.geometry.getAttribute('aBend') as THREE.InstancedBufferAttribute, n * 3);
      if (sl.nb) upload((m.geometry.getAttribute('aNb0') as THREE.InterleavedBufferAttribute).data as THREE.InstancedInterleavedBuffer, n * MOSAIC_NB * 2);
    }
  }

  private hideAll(): void {
    for (const rt of this.protos) {
      rt.count = 0;
      for (const sl of rt.slots) if (sl) { sl.count = 0; sl.mesh.count = 0; sl.mesh.visible = false; }
    }
    this.plasma.update(this.cam, 1, this.blood.offset, 1, 0);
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
      for (const sl of rt.slots) if (sl) {
        this.scene.remove(sl.mesh);
        sl.mesh.dispose();
      }
      rt.slots = [];
    }
    for (const g of this.geoms.values()) g.dispose();
    this.geoms.clear();
    for (const m of this.mats.values()) m.dispose();
    this.mats.clear();
    this.plasma.dispose();
    this.cells.clear();
    this.seeds.clear();
  }
}
