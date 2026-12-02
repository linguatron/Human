/**
 * Chunked octree LOD over the SDF anatomy, meshed in Web Workers (docs/ARCHITECTURE.md §5.1).
 *
 *  - Top level: a grid of 0.25 m cubes covering the union of the layer bounds (clamped to the body
 *    region).
 *  - Screen-space error: a node's error is the projected size of its cells in CSS pixels,
 *        err = (size / res) · K / max(dist, eps),   K = viewportHeight / (2·tan(fov / 2)),
 *    dist = camera distance to the node box, eps = EPS_SCALE · effectiveScale (the observer never
 *    gets closer to a surface than its collision radius). Nodes well outside the view count
 *    OUT_VIEW_ERR of that; nodes where every visible layer is hidden (see "Occlusion") or empty
 *    count nothing. A leaf splits into 8 when its error exceeds the threshold θ, depth < maxDepth and
 *    some visible, not hidden layer has surface in it; a node merges back when its error drops below
 *    θ / MERGE_HYST (or its layers turn out empty).
 *  - Triangle budget: θ is quality.pixelError, raised just enough that the predicted triangle count
 *    of the octree adapted to θ (budgetThreshold: ×4 triangles per further split, ÷4 per merge) fits
 *    quality.triBudget. Split candidates are taken by decreasing error and never push the estimated
 *    count (results, or the parent's share while meshing) over the budget: near, visible nodes are
 *    refined first; far, out-of-view and hidden ones give way (they merge as θ rises).
 *  - Occlusion (x-ray off, every solid layer visible): the anatomy is opaque but for its lumens
 *    (occlusion.ts). Seen from outside, the skin hides everything except what shows through the
 *    lumens open to the outside; seen from inside a lumen, its walls hide everything except the
 *    lumens in the line of sight through portals and, through an opening in sight, the outside.
 *    The workers report per mesh the hull maximum and the distance to every lumen system over its
 *    vertices; a layer chunk whose vertices all lie OCC_CELLS cells below the hull (when the outside
 *    is visible) and away from every visible lumen is hidden: it is not drawn, and the layer is
 *    "held" in the subtree (not meshed, not refined). It reappears the frame the view changes.
 *  - Every node holds one result per layer (mesh / "no faces" / "empty"). A node stays displayed for a
 *    layer until ALL its children have a result for that layer (no holes), then the children replace
 *    it. Ancestor meshes are kept, so merging back is instant; removed subtrees go to an LRU cache.
 *  - Requests (node, res, layers) are prioritised: holes first, then refinement, then re-meshing of
 *    stale-resolution chunks after a quality change; in view and larger screen error first, hidden
 *    last. In-flight requests are capped (2 per worker); stale ones are cancelled; new meshes enter
 *    the scene under a per-frame time/byte budget.
 *  - Seams: each chunk draws its core faces; the +x/+y/+z skirt classes are added only where the
 *    neighbour across that side is shown at another LOD/resolution (overlap → no cracks), and never
 *    for transparent materials (no double blending).
 */
import * as THREE from 'three';
import { SKIN_T, type Anatomy } from '../anatomy/registry';
import { LUMEN_CONNECTIONS } from '../anatomy/landmarks';
import type { LayerId } from '../anatomy/types';
import { LAYERS } from '../anatomy/types';
import type { AppState, QualityPreset } from '../app/state';
import type { TissueMaterials } from '../render/materials';
import { evalD } from '../sdf/evalScalar';
import type { Box, CNode, V3 } from '../sdf/types';
import { ChunkMesh, CLASSES_FOR_DIFF } from './chunkMesh';
import { MeshCache, type CachedResult } from './meshCache';
import type { InitMsg, MeshRequest, MeshResponse } from './protocol';
import { WorkerPool, defaultWorkerCount } from './workerPool';
import { Cavities } from './occlusion';

export interface LodStats {
  nodes: number;
  meshes: number;
  pending: number;
  triangles: number;
}

export interface LodOptions {
  scene: THREE.Scene;
  anatomy: Anatomy;
  materials: TissueMaterials;
  quality: QualityPreset;
  workers?: number;
}

/** Edge of the top-level nodes (m). */
const TOP_SIZE = 0.25;
/** The top-level grid never extends beyond this box. */
const CLAMP_BOX: Box = [-0.6, -0.05, -0.4, 0.6, 1.95, 0.4];
/** Distance clamp for the screen-space error, in units of the observer size. */
const EPS_SCALE = 0.3;
/** A node merges when its error drops below θ / MERGE_HYST. */
const MERGE_HYST = 1.6;
/** The budget never relaxes the error target by more than this factor (the hard cap still holds). */
const MAX_RELAX = 16;
/**
 * Error weight of nodes well outside the view (box grown by half its size misses the frustum):
 * behind the camera the octree stays coarser until it is looked at (in-view requests are served
 * first, merged meshes come back from the cache, so turning around refines within a few frames).
 */
const OUT_VIEW_ERR = 0.2;
/**
 * The face carries most of the small, recognisable detail seen from outside (eyes, nostrils, lips,
 * ears): nodes overlapping this box count their error ×FACE_ERR, so the default overview does not
 * show the face at the coarsest level. The triangle budget still bounds the total.
 */
const FACE_BOX = [-0.095, 1.49, -0.03, 0.095, 1.73, 0.135];
const FACE_ERR = 2;
/**
 * A layer chunk is hidden when all its vertices are this many cells below the hull and away from
 * every visible cavity: a triangle lies within ~1.2 cells of one of its vertices.
 */
const OCC_CELLS = 1.5;
/** Per-frame time slice for the search of lumen openings / portals until they are known (ms). */
const PREPARE_MS = 2.5;
/** Layers that must all be visible for the occlusion heuristics (walls of any of them may hide). */
const OCCLUDERS: LayerId[] = ['body', 'skeleton', 'organs', 'vessels', 'nervous'];
/** Thin solids are inflated to this many cells in the workers' sign grid (chunkMesher.ts). */
const INFLATE_CELLS = 1;
/** Per-frame budget for turning worker results into meshes. */
const UPLOAD_MS = 3.5;
const UPLOAD_BYTES = 6 * 1024 * 1024;
/** Memory cap of the LRU cache of meshes of merged-away nodes. */
const CACHE_BYTES = 128 * 1024 * 1024;
/** Lower bound for the wall thickness used by thin-wall thickening (m). */
const MIN_WALL_FLOOR = 0.0005;
/** Node key packing: ((depth·K + ix)·K + iy)·K + iz (exact in a double for depth < 512). */
const K = 16384;
const NL = LAYERS.length;
const LAYER_INDEX = Object.fromEntries(LAYERS.map((l, i) => [l, i])) as Record<LayerId, number>;

interface Slot {
  /** Proven to contain no surface (valid at any resolution). */
  empty: boolean;
  /** Resolution of the current result (0 = none yet). */
  res: number;
  chunk: ChunkMesh | null;
  /** Triangle estimate while there is no result yet (from the parent). */
  est: number;
  /** Request id in flight for this layer (0 = none) and its resolution. */
  pending: number;
  pendingRes: number;
  /** Frame stamp: selected for display this frame. */
  sel: number;
  /** Frame stamp: held this frame — the surface of this layer is hidden at an ancestor. */
  held: number;
  /** Frame stamp: the surface of this layer here is hidden this frame (not drawn, not refined). */
  hid: number;
  /** Memo of covered(): frame stamp + value. */
  covFrame: number;
  covVal: boolean;
}

class LodNode {
  children: LodNode[] | null = null;
  alive = true;
  /** Camera distance to the node box (this frame). */
  dist = 0;
  /** Screen-space error of the node's cells (px, view / occlusion weighted) this frame. */
  err = 0;
  /** The node box (grown by half its size) intersects the view frustum this frame. */
  inView = true;
  /** Nothing in this node needs refinement for the current camera (all hidden / held / empty). */
  hiddenNow = false;
  /** Layer bit masks this frame: held by an ancestor / held from this node down. */
  held = 0;
  childHeld = 0;
  readonly slots: Slot[] = [];
  readonly box: THREE.Box3;

  constructor(
    readonly key: number,
    readonly depth: number,
    readonly ix: number,
    readonly iy: number,
    readonly iz: number,
    readonly min: V3,
    readonly size: number,
  ) {
    for (let i = 0; i < NL; i++)
      this.slots.push({ empty: false, res: 0, chunk: null, est: 0, pending: 0, pendingRes: 0, sel: -1, held: -1, hid: -1, covFrame: -1, covVal: false });
    this.box = new THREE.Box3(
      new THREE.Vector3(min[0], min[1], min[2]),
      new THREE.Vector3(min[0] + size, min[1] + size, min[2] + size),
    );
  }
}

interface RequestRec {
  node: LodNode;
  res: number;
  layers: number[];
}

interface Need {
  node: LodNode;
  layers: number[];
  score: number;
}

/** What the camera can see (see "Occlusion"). */
interface OccSet {
  /** Lumen systems it may see into (field 1 + i of the workers' occlusion statistics). */
  systems: number[];
  /** The outside may be visible: surfaces near the hull count as visible. */
  hull: boolean;
}

const hasResult = (s: Slot): boolean => s.empty || s.res > 0;
const cacheKey = (key: number, layer: number): string => `${key}:${layer}`;

/** Screen-space LOD parameters of a frame (exported for tests and tools). */
export interface LodView {
  /** viewportHeight / (2·tan(fov / 2)): pixels per unit of size / distance. */
  pxPerRad: number;
  /** Distance clamp (m). */
  eps: number;
}

/** Projected size (px) of a cell of `cell` metres at distance `dist` (clamped to eps). */
export function screenError(cell: number, dist: number, v: LodView): number {
  return (cell * v.pxPerRad) / Math.max(dist, v.eps);
}

/**
 * Smallest threshold θ ≥ target (px) such that the octree adapted to θ is predicted to fit `budget`
 * triangles: a leaf whose error exceeds θ splits k = ⌈log2(err / θ)⌉ more times (×4 triangles and
 * ½ error each, capped at maxDepth); one whose parent would merge (parent error ≈ 2·err < θ /
 * mergeHyst) loses a factor 4 per merged level. `err`, `tris`, `depth` describe the current leaves
 * (err 0 = hidden: kept as is). θ never exceeds target · MAX_RELAX.
 */
export function budgetThreshold(
  err: ArrayLike<number>, tris: ArrayLike<number>, depth: ArrayLike<number>, count: number,
  target: number, budget: number, maxDepth: number, mergeHyst = MERGE_HYST,
): number {
  const total = (theta: number): number => {
    let t = 0;
    const m = theta / mergeHyst;
    for (let i = 0; i < count; i++) {
      const e = err[i];
      if (e > theta) {
        const k = Math.min(Math.ceil(Math.log2(e / theta) - 1e-9), Math.max(0, maxDepth - depth[i]));
        t += tris[i] * 4 ** k;
      } else if (e > 0 && 2 * e < m) {
        const j = Math.min(Math.floor(Math.log2(m / e)), depth[i]);
        t += tris[i] / 4 ** j;
      } else {
        t += tris[i];
      }
    }
    return t;
  };
  if (total(target) <= budget) return target;
  const lo0 = Math.log2(target), hiMax = lo0 + Math.log2(MAX_RELAX);
  if (total(2 ** hiMax) > budget) return 2 ** hiMax;
  let lo = lo0, hi = hiMax;
  for (let it = 0; it < 16; it++) {
    const mid = (lo + hi) / 2;
    if (total(2 ** mid) > budget) lo = mid;
    else hi = mid;
  }
  return 2 ** hi;
}

export class LodManager {
  /** Resolves when the coarse top level of every visible layer is meshed (first image). */
  readonly ready: Promise<void>;

  private readonly scene: THREE.Scene;
  private readonly materials: TissueMaterials;
  private readonly anatomy: Anatomy;
  private readonly group = new THREE.Group();
  private readonly pool: WorkerPool | null = null;
  private readonly cache = new MeshCache(CACHE_BYTES);
  private quality: QualityPreset;
  private res: number;

  private readonly origin: V3 = [0, 0, 0];
  private readonly dims: [number, number, number] = [0, 0, 0];
  private readonly tops: LodNode[] = [];
  private readonly nodes = new Map<number, LodNode>();

  private readonly visible: boolean[] = LAYERS.map(() => true);
  private visibleIdx: number[] = LAYERS.map((_, i) => i);

  private readonly requests = new Map<number, RequestRec>();
  private readonly results: MeshResponse[] = [];
  private readonly needs: Need[] = [];
  /** Prioritised needs of the last frame not yet dispatched (consumed when a worker frees up). */
  private backlog: Need[] = [];
  private backlogPos = 0;
  private nextId = 1;

  // screen-space error / budget
  private readonly view: LodView = { pxPerRad: 1, eps: 1e-6 };
  /** Current split threshold (px). */
  private theta = 1;
  /** Estimated triangles of the leaves (target state) after this frame's decisions. */
  private estTris = 0;
  private candidates: LodNode[] = [];
  private leafN = 0;
  private leafErr: Float64Array = new Float64Array(1024);
  private leafTris: Float64Array = new Float64Array(1024);
  private leafDepth: Float64Array = new Float64Array(1024);

  // occlusion
  private occ: OccSet | null = null;
  private occFrame = -100;
  private readonly occCam = new THREE.Vector3(Infinity, 0, 0);
  private cav: Cavities | null = null;

  private frame = 0;
  private shown: ChunkMesh[] = [];
  private shownNodes: LodNode[] = [];
  private shownLayers: number[] = [];
  private selHash = 0;
  private lastSelHash = NaN;
  private skirtsDirty = true;
  private readonly transparent: boolean[] = LAYERS.map(() => false);

  private readyDone = false;
  private resolveReady: () => void = () => {};
  private errorsLogged = 0;
  private disposed = false;

  // scratch
  private readonly cam = new THREE.Vector3();
  private readonly frustum = new THREE.Frustum();
  private readonly projScreen = new THREE.Matrix4();
  private readonly viewBox = new THREE.Box3();

  constructor(opts: LodOptions) {
    this.scene = opts.scene;
    this.materials = opts.materials;
    this.anatomy = opts.anatomy;
    this.quality = opts.quality;
    this.res = opts.quality.chunkRes;
    this.theta = opts.quality.pixelError;
    this.ready = new Promise<void>((r) => { this.resolveReady = r; });
    this.group.name = 'lod-chunks';
    this.group.matrixAutoUpdate = false;
    this.scene.add(this.group);

    // ── layer roots and bounds ──
    const roots: Partial<Record<LayerId, CNode | null>> = {};
    let bb: Box | null = null;
    for (const id of LAYERS) {
      const root = opts.anatomy.layers[id]?.root ?? null;
      roots[id] = root;
      if (!root) continue;
      const b = root.bb;
      bb = bb ? [
        Math.min(bb[0], b[0]), Math.min(bb[1], b[1]), Math.min(bb[2], b[2]),
        Math.max(bb[3], b[3]), Math.max(bb[4], b[4]), Math.max(bb[5], b[5]),
      ] : [b[0], b[1], b[2], b[3], b[4], b[5]];
    }

    if (bb) {
      const lo: V3 = [0, 0, 0], hi: V3 = [0, 0, 0];
      for (let a = 0; a < 3; a++) {
        lo[a] = Math.max(bb[a], CLAMP_BOX[a]);
        hi[a] = Math.min(bb[a + 3], CLAMP_BOX[a + 3]);
      }
      if (hi[0] > lo[0] && hi[1] > lo[1] && hi[2] > lo[2]) {
        for (let a = 0; a < 3; a++) {
          const n = Math.max(1, Math.ceil((hi[a] - lo[a]) / TOP_SIZE - 1e-6));
          this.dims[a] = n;
          // centred in x/z (the midline falls on a node boundary), anchored at the bottom in y
          this.origin[a] = a === 1 ? lo[a] : (lo[a] + hi[a]) / 2 - (n * TOP_SIZE) / 2;
        }
        for (let k = 0; k < this.dims[2]; k++)
          for (let j = 0; j < this.dims[1]; j++)
            for (let i = 0; i < this.dims[0]; i++) this.tops.push(this.makeNode(0, i, j, k));
      }
    }

    if (!this.tops.length) {
      this.readyDone = true;
      this.resolveReady();
      return;
    }

    // lumen systems → connected components (systems of a module connect; LUMEN_CONNECTIONS join modules)
    const mods = [...new Set(opts.anatomy.lumenSystems.map((s) => s.module))];
    const parent = mods.map((_, i) => i);
    const find = (i: number): number => (parent[i] === i ? i : (parent[i] = find(parent[i])));
    for (const [a, b] of LUMEN_CONNECTIONS) {
      const ia = mods.indexOf(a), ib = mods.indexOf(b);
      if (ia >= 0 && ib >= 0) parent[find(ia)] = find(ib);
    }
    const compIds = new Map<number, number>();
    const systemComp = opts.anatomy.lumenSystems.map((s) => {
      const r = find(mods.indexOf(s.module));
      if (!compIds.has(r)) compIds.set(r, compIds.size);
      return compIds.get(r)!;
    });
    const systemRoots = opts.anatomy.lumenSystems.map((s) => s.root);
    if (opts.anatomy.hull && systemRoots.length) this.cav = new Cavities(opts.anatomy.hull, systemRoots, systemComp, CLAMP_BOX);

    // thinnest wall built by the registry: the skin shell and the lumen walls
    let minThickness = SKIN_T;
    for (const s of opts.anatomy.lumenSystems) if (s.wall > 0) minThickness = Math.min(minThickness, s.wall);
    const init: InitMsg = {
      type: 'init',
      layers: roots,
      tissueChannels: opts.anatomy.tissueChannels,
      tissuePatterns: opts.anatomy.tissuePatterns,
      minThickness: Math.max(MIN_WALL_FLOOR, minThickness),
      hull: opts.anatomy.hull,
      inflateCells: INFLATE_CELLS,
      // per-mesh occlusion statistics: the hull, then every lumen system
      occFields: this.cav ? [opts.anatomy.hull!, ...systemRoots] : [],
    };
    this.pool = new WorkerPool(opts.workers ?? defaultWorkerCount(), init, (r) => {
      this.results.push(r);
      // keep the workers busy between frames (slow frames / background tab)
      this.pump();
    });
  }

  setQuality(q: QualityPreset): void {
    // Existing meshes stay on screen until their replacement at the new resolution arrives;
    // nodes deeper than the new maxDepth merge on the next update (ancestors still hold meshes).
    this.quality = q;
    this.res = q.chunkRes;
    this.theta = q.pixelError;
    this.skirtsDirty = true;
  }

  setLayerVisible(layer: LayerId, on: boolean): void {
    const i = LAYER_INDEX[layer];
    if (i === undefined || this.visible[i] === on) return;
    this.visible[i] = on;
    this.visibleIdx = LAYERS.map((_, k) => k).filter((k) => this.visible[k]);
    this.skirtsDirty = true;
    this.checkReady();
  }

  /** Per frame: choose nodes to show for this camera, schedule meshing, swap finished meshes. */
  update(camera: THREE.PerspectiveCamera, state: AppState): void {
    if (this.disposed || !this.tops.length) return;
    this.frame++;
    this.processResults();

    camera.updateMatrixWorld();
    this.cam.setFromMatrixPosition(camera.matrixWorld);
    this.projScreen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.projScreen);
    const vh = Number(camera.userData.viewportHeight) ||
      (typeof window !== 'undefined' && window.innerHeight ? window.innerHeight : 720);
    this.view.pxPerRad = vh / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) / Math.max(camera.zoom, 1e-6));
    this.view.eps = Math.max(1e-7, EPS_SCALE * (state.effectiveScale > 0 ? state.effectiveScale : 0.25));

    this.updateOcclusion(state);
    this.estTris = 0;
    this.leafN = 0;
    this.candidates.length = 0;
    for (const t of this.tops) this.visit(t, 0);
    // θ for this frame's leaves first, so a jump into a dense region does not over-split
    this.updateTheta();
    this.refine();
    this.select();
    this.updateSkirts();
    this.schedule();
    this.checkReady();
  }

  stats(): LodStats {
    let triangles = 0;
    for (const c of this.shown) if (c.inScene) triangles += c.triangles;
    return {
      nodes: this.nodes.size,
      meshes: this.shown.length,
      pending: this.requests.size + (this.backlog.length - this.backlogPos) + this.results.length,
      triangles,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.pool?.dispose();
    for (const n of this.nodes.values())
      for (const s of n.slots) {
        s.chunk?.dispose();
        s.chunk = null;
      }
    this.nodes.clear();
    this.cache.clear();
    this.results.length = 0;
    this.requests.clear();
    this.shown = [];
    this.group.removeFromParent();
    if (!this.readyDone) {
      this.readyDone = true;
      this.resolveReady();
    }
  }

  // ───────────────────────── tree ─────────────────────────

  private makeNode(depth: number, ix: number, iy: number, iz: number): LodNode {
    const size = TOP_SIZE / 2 ** depth;
    const o = this.origin;
    const n = new LodNode(
      ((depth * K + ix) * K + iy) * K + iz, depth, ix, iy, iz,
      [o[0] + ix * size, o[1] + iy * size, o[2] + iz * size], size,
    );
    this.nodes.set(n.key, n);
    return n;
  }

  private visit(n: LodNode, held: number): void {
    const c = this.cam, m = n.min, s = n.size;
    const dx = Math.max(m[0] - c.x, 0, c.x - m[0] - s);
    const dy = Math.max(m[1] - c.y, 0, c.y - m[1] - s);
    const dz = Math.max(m[2] - c.z, 0, c.z - m[2] - s);
    n.dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
    n.inView = this.nearView(n);
    let err = screenError(s / this.res, n.dist, this.view);
    if (!n.inView) err *= OUT_VIEW_ERR;
    else if (m[0] < FACE_BOX[3] && m[0] + s > FACE_BOX[0] && m[1] < FACE_BOX[4] && m[1] + s > FACE_BOX[1]
      && m[2] < FACE_BOX[5] && m[2] + s > FACE_BOX[2]) err *= FACE_ERR;
    // per-layer occlusion: a layer whose surface here is provably hidden is shown by this node
    // (held in the whole subtree); layers held by an ancestor are not needed here at all
    const f = this.frame;
    let childHeld = held, live = false, liveSurface = false;
    for (const L of this.visibleIdx) {
      const sl = n.slots[L];
      if (held & (1 << L)) { sl.held = f; continue; }
      if (sl.empty) continue;
      if (this.occ && this.layerHidden(n, sl)) { childHeld |= 1 << L; sl.hid = f; continue; }
      live = true;
      if (sl.res > 0) liveSurface = true;
    }
    n.held = held;
    n.childHeld = childHeld;
    n.hiddenNow = !live;
    if (n.hiddenNow) err = 0;
    n.err = err;
    const deepEnough = n.depth >= this.quality.maxDepth;
    if (n.children) {
      // merge when the error is well below the threshold (hysteresis) or nothing visible is in it
      if (deepEnough || err < this.theta / MERGE_HYST || this.allEmpty(n)) this.collapse(n);
    } else if (!deepEnough && err > this.theta && liveSurface) {
      this.candidates.push(n);
    }
    this.collectNeeds(n, held);
    if (n.children) {
      for (const ch of n.children) this.visit(ch, childHeld);
    } else {
      const t = this.tris(n, held);
      this.estTris += t;
      this.pushLeaf(err, t, n.depth);
    }
  }

  /** The surface of this layer chunk lies deep below the hull and far from every visible cavity. */
  private layerHidden(n: LodNode, s: Slot): boolean {
    const ch = s.chunk;
    if (!ch || !ch.occ) return false;
    const st = ch.occ, m = OCC_CELLS * (n.size / ch.res), occ = this.occ!;
    if (occ.hull && !(st[0] < -m)) return false;
    for (const i of occ.systems) if (!(st[1 + i] > m)) return false;
    return true;
  }

  private pushLeaf(err: number, tris: number, depth: number): void {
    if (this.leafN === this.leafErr.length) {
      const grow = (a: Float64Array): Float64Array => { const b = new Float64Array(a.length * 2); b.set(a); return b; };
      this.leafErr = grow(this.leafErr);
      this.leafTris = grow(this.leafTris);
      this.leafDepth = grow(this.leafDepth);
    }
    const i = this.leafN++;
    this.leafErr[i] = err;
    this.leafTris[i] = tris;
    this.leafDepth[i] = depth;
  }

  /** Split candidates by decreasing error while the estimated triangle count stays within budget. */
  private refine(): void {
    const cand = this.candidates;
    if (!cand.length) return;
    cand.sort((a, b) => b.err - a.err);
    const budget = this.quality.triBudget;
    for (const n of cand) {
      if (n.err <= this.theta) break;
      const t = this.tris(n, n.held);
      // children ≈ 4× the parent's triangles; a node with no estimate yet is always allowed
      if (this.estTris + 3 * t > budget && t > 0) continue;
      this.estTris += 3 * t;
      this.split(n);
      for (const ch of n.children!) {
        // provisional priority until the next visit
        ch.err = n.err / 2;
        ch.inView = n.inView;
        this.collectNeeds(ch, n.childHeld);
      }
    }
  }

  /** Raise θ when the octree refined to the target error would not fit the triangle budget. */
  private updateTheta(): void {
    const q = this.quality;
    const want = budgetThreshold(this.leafErr, this.leafTris, this.leafDepth, this.leafN, q.pixelError, q.triBudget, q.maxDepth);
    // rise at once (respect the budget), fall gently (no oscillation after a merge wave)
    this.theta = want >= this.theta ? want : Math.max(want, this.theta * 0.93);
  }

  /** Triangles of a node over the visible, not held layers (estimate while results are missing). */
  private tris(n: LodNode, held: number): number {
    let t = 0;
    for (const L of this.visibleIdx) {
      const s = n.slots[L];
      if (s.empty || held & (1 << L) || s.hid === this.frame) continue;
      if (s.chunk) t += this.chunkTris(s.chunk);
      else if (s.res === 0) t += s.est;
    }
    return t;
  }

  /** Core triangles of a chunk at the current resolution (scaled for a stale-resolution chunk). */
  private chunkTris(c: ChunkMesh): number {
    const r = this.res / c.res;
    return c.coreTriangles * r * r;
  }

  /** The node box, grown by half its size, intersects the view frustum. */
  private nearView(n: LodNode): boolean {
    const b = this.viewBox, s = n.size * 0.5, m = n.min;
    b.min.set(m[0] - s, m[1] - s, m[2] - s);
    b.max.set(m[0] + n.size + s, m[1] + n.size + s, m[2] + n.size + s);
    return this.frustum.intersectsBox(b);
  }

  /** Every visible layer is known to be empty here (unknown counts as non-empty). */
  private allEmpty(n: LodNode): boolean {
    for (const L of this.visibleIdx) if (!n.slots[L].empty) return false;
    return true;
  }

  private split(n: LodNode): void {
    const kids: LodNode[] = [];
    for (let oz = 0; oz < 2; oz++)
      for (let oy = 0; oy < 2; oy++)
        for (let ox = 0; ox < 2; ox++) {
          const c = this.makeNode(n.depth + 1, n.ix * 2 + ox, n.iy * 2 + oy, n.iz * 2 + oz);
          for (let L = 0; L < NL; L++) {
            const ps = n.slots[L];
            if (ps.empty) {
              c.slots[L].empty = true;
              c.slots[L].res = ps.res;
            } else {
              // a surface split in 8 at twice the resolution: ≈ 4× the triangles in all, ½ per child
              c.slots[L].est = (ps.chunk ? this.chunkTris(ps.chunk) : ps.est) / 2;
              this.adoptCached(c, L, true);
            }
          }
          kids.push(c);
        }
    n.children = kids;
  }

  private collapse(n: LodNode): void {
    if (!n.children) return;
    const cancel: number[] = [];
    for (const c of n.children) this.release(c, cancel);
    n.children = null;
    if (cancel.length && this.pool) this.pool.cancel([...new Set(cancel)]);
  }

  /** Remove a subtree; its results go to the LRU cache, its requests get cancelled. */
  private release(n: LodNode, cancel: number[]): void {
    if (n.children) for (const c of n.children) this.release(c, cancel);
    n.children = null;
    n.alive = false;
    this.nodes.delete(n.key);
    for (let L = 0; L < NL; L++) {
      const s = n.slots[L];
      if (s.pending) {
        cancel.push(s.pending);
        s.pending = 0;
      }
      if (s.chunk || s.res > 0) this.cache.put(cacheKey(n.key, L), { res: s.res, empty: s.empty, chunk: s.chunk });
      s.chunk = null;
    }
  }

  /**
   * Take a cached result for (node, layer) when it is at the current resolution, or when the slot
   * has nothing at all (a stale-resolution mesh is better than a hole; it gets re-meshed).
   */
  private adoptCached(n: LodNode, L: number, anyRes: boolean): boolean {
    const key = cacheKey(n.key, L);
    const e: CachedResult | undefined = this.cache.peek(key);
    if (!e) return false;
    const s = n.slots[L];
    if (!(e.empty || e.res === this.res || (anyRes && !hasResult(s)))) return false;
    this.cache.take(key);
    this.assign(n, L, e.res, e.empty, e.chunk);
    return true;
  }

  private assign(n: LodNode, L: number, res: number, empty: boolean, chunk: ChunkMesh | null): void {
    const s = n.slots[L];
    if (empty) {
      chunk?.dispose();
      this.setEmpty(n, L, res);
      return;
    }
    if (res !== this.res && s.res === this.res && !s.empty) {
      // an old-resolution result arriving after the current one: keep it for a quality switch-back
      if (chunk) this.cache.put(cacheKey(n.key, L), { res, empty: false, chunk });
      return;
    }
    const old = s.chunk;
    s.chunk = chunk;
    s.res = res;
    s.empty = false;
    if (old && old !== chunk) {
      if (old.res !== res) this.cache.put(cacheKey(n.key, L), { res: old.res, empty: false, chunk: old });
      else old.dispose();
    }
  }

  /** Mark (node, layer) and its whole subtree empty. */
  private setEmpty(n: LodNode, L: number, res: number): void {
    const s = n.slots[L];
    if (s.chunk) {
      s.chunk.dispose();
      s.chunk = null;
    }
    s.empty = true;
    s.res = res;
    if (n.children) for (const c of n.children) if (!c.slots[L].empty) this.setEmpty(c, L, res);
  }

  // ───────────────────────── occlusion ─────────────────────────

  /** Choose the lumen systems the camera can see into (null: no occlusion culling this frame). */
  private updateOcclusion(state: AppState): void {
    const A = this.anatomy, cav = this.cav;
    const visKey = OCCLUDERS.map((l) => (this.visible[LAYER_INDEX[l]] ? 1 : 0)).join('');
    if (!cav || !A.hull || state.xray || visKey !== '11111') {
      this.occ = null;
      this.occFrame = -100;
      return;
    }
    if (!cav.ready) {
      // openings / portals are searched in small slices; no culling until they are known
      cav.prepare(performance.now() + PREPARE_MS);
      this.occ = null;
      if (!cav.ready) return;
      this.occFrame = -100;
    }
    // the camera's view of the cavities changes slowly: re-evaluate after a move of half the
    // observer size, or twice a second
    const eff = this.view.eps / EPS_SCALE;
    const moved = this.cam.distanceTo(this.occCam) > Math.max(0.5 * eff, 1e-6);
    if (!moved && this.frame - this.occFrame < 30) return;
    this.occFrame = this.frame;
    this.occCam.copy(this.cam);
    const c: V3 = [this.cam.x, this.cam.y, this.cam.z];
    if (evalD(A.hull, c[0], c[1], c[2]) > 0) {
      this.occ = { systems: cav.openSystems(), hull: true };
      return;
    }
    const own: number[] = [];
    A.lumenSystems.forEach((s, i) => { if (evalD(s.root, c[0], c[1], c[2]) < 0) own.push(i); });
    if (!own.length) {
      // in the body cavity between organs, or inside a solid: everything may be visible
      this.occ = null;
      return;
    }
    const v = cav.fromLumen(c, own, Math.min(Math.max(0.25 * eff, 2e-5), 4e-4), Math.max(4 * eff, 0.01));
    const systems = v.outside ? [...new Set([...v.systems, ...cav.openSystems()])] : v.systems;
    this.occ = { systems, hull: v.outside };
  }

  // ───────────────────────── display ─────────────────────────

  /** All children (recursively) can stand in for this node in layer L. */
  private covered(n: LodNode, L: number): boolean {
    const s = n.slots[L];
    if (s.covFrame === this.frame) return s.covVal;
    let ok = !!n.children;
    if (n.children)
      for (const c of n.children) {
        if (c.slots[L].held === this.frame) { ok = false; break; }
        if (hasResult(c.slots[L])) continue;
        if (c.children && this.covered(c, L)) continue;
        ok = false;
        break;
      }
    s.covFrame = this.frame;
    s.covVal = ok;
    return ok;
  }

  private selectRec(n: LodNode, L: number, out: ChunkMesh[]): void {
    if (n.children && this.covered(n, L)) {
      for (const c of n.children) this.selectRec(c, L, out);
      return;
    }
    const s = n.slots[L];
    // a hidden surface is not drawn at all (it is behind the skin / the walls of the camera's cavity)
    if (!hasResult(s) || s.hid === this.frame) return;
    s.sel = this.frame;
    this.selHash = (Math.imul(this.selHash, 31) + ((n.key % 1000000007) | 0) + L * 7 + s.res) | 0;
    if (s.chunk) {
      out.push(s.chunk);
      this.shownNodes.push(n);
      this.shownLayers.push(L);
    }
  }

  private select(): void {
    const out: ChunkMesh[] = [];
    this.shownNodes = [];
    this.shownLayers = [];
    this.selHash = 17;
    for (const L of this.visibleIdx) for (const t of this.tops) this.selectRec(t, L, out);
    const f = this.frame;
    for (let i = 0; i < out.length; i++) {
      const c = out[i];
      c.shownFrame = f;
      const mat = this.materials.layers[c.layer];
      if (c.mesh.material !== mat) c.mesh.material = mat;
      if (!c.inScene) {
        this.group.add(c.mesh);
        c.inScene = true;
      }
    }
    for (const c of this.shown)
      if (c.shownFrame !== f && c.inScene) {
        this.group.remove(c.mesh);
        c.inScene = false;
      }
    this.shown = out;
    if (this.selHash !== this.lastSelHash) {
      this.lastSelHash = this.selHash;
      this.skirtsDirty = true;
    }
  }

  /**
   * Same-LOD test for skirts: true when the region across +offset (dx,dy,dz) in layer L is shown by
   * a node of the same depth and resolution, or has no surface at all.
   */
  private seamless(n: LodNode, dx: number, dy: number, dz: number, L: number): boolean {
    let d = n.depth, x = n.ix + dx, y = n.iy + dy, z = n.iz + dz;
    if (x >= this.dims[0] << d || y >= this.dims[1] << d || z >= this.dims[2] << d) return true;
    let m = this.nodes.get(((d * K + x) * K + y) * K + z);
    if (m) {
      const s = m.slots[L];
      return s.empty || (s.sel === this.frame && s.res === n.slots[L].res);
    }
    while (d > 0) {
      d--; x >>= 1; y >>= 1; z >>= 1;
      m = this.nodes.get(((d * K + x) * K + y) * K + z);
      if (m) return m.slots[L].empty;
    }
    return true;
  }

  private updateSkirts(): void {
    for (let L = 0; L < NL; L++) {
      const t = !!this.materials.layers[LAYERS[L]]?.transparent;
      if (t !== this.transparent[L]) {
        this.transparent[L] = t;
        this.skirtsDirty = true;
      }
    }
    if (!this.skirtsDirty) return;
    this.skirtsDirty = false;
    for (let i = 0; i < this.shown.length; i++) {
      const n = this.shownNodes[i], L = this.shownLayers[i];
      let mask = 0;
      if (!this.transparent[L]) {
        let diff = 0;
        for (let o = 1; o < 8; o++) if (!this.seamless(n, o & 1, (o >> 1) & 1, (o >> 2) & 1, L)) diff |= 1 << o;
        mask = CLASSES_FOR_DIFF[diff];
      }
      this.shown[i].setClasses(mask);
    }
  }

  // ───────────────────────── requests ─────────────────────────

  private collectNeeds(n: LodNode, held: number): void {
    let layers: number[] | null = null;
    let missing = false;
    for (const L of this.visibleIdx) {
      const s = n.slots[L];
      if (s.empty || s.res === this.res || held & (1 << L)) continue;
      if (s.pending && s.pendingRes === this.res) continue;
      if (this.adoptCached(n, L, false)) continue;
      (layers ??= []).push(L);
      if (s.res === 0) missing = true;
    }
    if (!layers) return;
    // holes (nothing on screen) < refinement < stale resolution; in view and large error first
    const base = missing ? (n.depth === 0 ? 0 : 1000) : 3000;
    const e = Math.max(n.err, 1e-3);
    const score = base + (n.inView ? 0 : 500) + (n.hiddenNow ? 300 : 0) +
      Math.min(Math.max(200 - 25 * Math.log2(e), 0), 400) + n.depth * 0.5;
    this.needs.push({ node: n, layers, score });
  }

  private schedule(): void {
    const needs = this.needs;
    needs.sort((a, b) => a.score - b.score);
    this.backlog = needs.slice();
    this.backlogPos = 0;
    needs.length = 0;
    this.pump();
  }

  /** Dispatch backlog entries that are still valid while workers have free slots. */
  private pump(): void {
    const pool = this.pool;
    if (!pool || this.disposed) return;
    const bl = this.backlog;
    while (this.backlogPos < bl.length && pool.free > 0) {
      const nd = bl[this.backlogPos++];
      const n = nd.node;
      if (!n.alive) continue;
      // drop layers that got a result / a request since the backlog was built
      const layers = nd.layers.filter((L) => {
        const s = n.slots[L];
        return this.visible[L] && !s.empty && s.res !== this.res && !(s.pending && s.pendingRes === this.res);
      });
      if (!layers.length) continue;
      nd.layers = layers;
      this.dispatch(nd, pool);
    }
  }

  private dispatch(nd: Need, pool: WorkerPool): void {
    const n = nd.node, id = this.nextId++;
    const req: MeshRequest = {
      type: 'mesh', id, min: n.min, size: n.size, res: this.res, layers: nd.layers.map((L) => LAYERS[L]),
    };
    if (!pool.submit(req)) return;
    this.requests.set(id, { node: n, res: this.res, layers: nd.layers });
    for (const L of nd.layers) {
      n.slots[L].pending = id;
      n.slots[L].pendingRes = this.res;
    }
  }

  private processResults(): void {
    const t0 = performance.now();
    let bytes = 0, i = 0;
    const q = this.results;
    for (; i < q.length; i++) {
      if (bytes > UPLOAD_BYTES || performance.now() - t0 > UPLOAD_MS) break;
      const r = q[i];
      const req = this.requests.get(r.id);
      if (!req) continue;
      this.requests.delete(r.id);
      const n = req.node;
      for (const L of req.layers) {
        const s = n.slots[L];
        if (s.pending === r.id) {
          s.pending = 0;
          s.pendingRes = 0;
        }
      }
      if (r.canceled) continue;
      if (r.error) {
        if (this.errorsLogged++ < 5) console.error(`[lod] meshing failed for node ${n.key}:`, r.error);
        // deterministic failure: stop asking for this node (treated as empty)
        if (n.alive) for (const L of req.layers) this.setEmpty(n, L, req.res);
        continue;
      }
      for (const lr of r.results) {
        const L = LAYER_INDEX[lr.layer];
        let chunk: ChunkMesh | null = null;
        if (lr.mesh && lr.mesh.index.length) {
          chunk = new ChunkMesh(lr.mesh, n.min, r.res, lr.layer, this.materials.layers[lr.layer]);
          bytes += chunk.bytes;
        }
        if (n.alive) this.assign(n, L, r.res, lr.empty, chunk);
        else if (chunk || lr.empty || r.res > 0) this.cache.put(cacheKey(n.key, L), { res: r.res, empty: lr.empty, chunk });
      }
    }
    if (i) q.splice(0, i);
  }

  private checkReady(): void {
    if (this.readyDone) return;
    for (const t of this.tops) for (const L of this.visibleIdx) if (!hasResult(t.slots[L])) return;
    this.readyDone = true;
    this.resolveReady();
  }
}
