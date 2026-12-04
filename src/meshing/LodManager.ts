/**
 * Chunked octree LOD over the SDF anatomy, meshed in Web Workers (docs/ARCHITECTURE.md §5.1).
 *
 *  - Top level: a grid of 0.25 m cubes covering the union of the layer bounds (clamped to the body
 *    region).
 *  - Screen-space error: a node's error is the projected size of its cells in CSS pixels,
 *        err = (size / res) · K / max(dist, eps),   K = viewportHeight / (2·tan(fov / 2)),
 *    dist = camera distance to the node box, eps = EPS_SCALE · effectiveScale (the observer never
 *    gets closer to a surface than its collision radius). Nodes well outside the view count
 *    OUT_VIEW_ERR of that (OUT_VIEW_INSIDE inside the body while the budget allows), nodes out of
 *    sight (see "Line of sight") LOS_ERR; nodes where every
 *    visible layer is hidden (see "Occlusion") or empty count nothing; face nodes (FACE_BOX) count
 *    up to FACE_ERR (faded in with distance). A leaf splits into 8 when its error exceeds θ, depth < maxDepth and
 *    some visible, not hidden layer has surface in it; a node merges back when its error drops below
 *    θ / MERGE_HYST (or its layers turn out empty).
 *  - Triangle budget: θ is the target error (quality.pixelError; more inside the body, see below),
 *    raised just enough that the predicted triangle count
 *    of the octree adapted to θ (budgetThreshold: ×4 triangles per further split, ÷4 per merge) fits
 *    quality.triBudget. Split candidates are taken by decreasing error and never push the estimated
 *    count (results, or the parent's share while meshing) over the budget: near, visible nodes are
 *    refined first; far, out-of-view and hidden ones give way (they merge as θ rises). Leaves outside
 *    the view or out of sight weigh HIDDEN_TRI_W in the budget (they are frustum-culled / depth-
 *    rejected); the plain count stays within HARD_BUDGET × the budget.
 *  - Inside the body the target error is INSIDE_RELAX × pixelError (3.5 → 5.7 px on "medium"): the
 *    walls around the camera fill the screen, so the frame costs one tissue-shader pass over every
 *    pixel (≈ 85 % of the GPU time inside, measured), and the GPU shades whole 2×2 pixel quads —
 *    small triangles at grazing angles shade many pixels twice or more. Larger cells there cut the
 *    triangles by ~40 % and the GPU time by 5–20 %; out of the body the detail is unchanged.
 *  - Back faces (backfaces.ts): while the camera is outside every visible solid by CULL_MARGIN
 *    observer sizes, the opaque layers cull back faces (closed surfaces: each back face lies behind
 *    a front face) — about half of the rasterised triangles; inside a solid they are drawn again.
 *  - Hardware occlusion queries (occlusionQuery.ts): chunks in the view whose dilated boxes were
 *    hidden behind the drawn depth in the last two query batches are not drawn (kept, not freed).
 *  - Occlusion (x-ray off, every solid layer visible): the anatomy is opaque but for its lumens
 *    (occlusion.ts). Seen from outside, the skin hides everything except what shows through the
 *    lumens open to the outside; seen from inside a lumen, its walls hide everything except the
 *    lumens in the line of sight through portals and, through an opening in sight, the outside.
 *    The workers report per mesh the hull maximum and the distance to every lumen system over its
 *    vertices; a layer chunk whose vertices all lie OCC_CELLS cells below the hull (when the outside
 *    is visible) and away from every visible lumen is hidden: it is not drawn, and the layer is
 *    "held" in the subtree (not meshed, not refined). It reappears the frame the view changes.
 *    The workers also sort the faces of every chunk into exposed / interior ones (chunkMesher.ts:
 *    interior = deep below the hull and away from every lumen, seen only from the body cavity
 *    between the organs); interior faces are drawn only while the occlusion model is off.
 *    The searches of lumen openings / portals (≈0.3–1 s CPU) run in the occlusion worker
 *    (occlusionService.ts) at startup; occlusion starts when they arrive.
 *  - Line of sight (camera inside a lumen, or outside the body): the occlusion worker casts a
 *    panorama of free distances from the camera through its cavity (sight.ts) after every move of
 *    LOS_MOVE observer sizes. A node that no straight free line from the camera reaches (the rest of
 *    the bronchial tree seen from the trachea, intestinal loops behind the next fold) is still drawn
 *    but refined as if LOS_ERR × its error (no holes, no hiding: the panorama is approximate and
 *    lags the camera; nodes within the distance moved since the panorama count as in sight).
 *  - Every node holds one result per layer (mesh / "no faces" / "empty"). A node stays displayed for a
 *    layer until ALL its children have a result for that layer (no holes), then the children replace
 *    it. Ancestor meshes are kept, so merging back is instant; removed subtrees go to an LRU cache.
 *  - Requests (node, res, layers) are prioritised: holes first, then refinement, then re-meshing of
 *    stale-resolution chunks after a quality change; in view and larger screen error first, hidden
 *    last. In-flight requests are capped (2 per worker); stale ones are cancelled; new meshes enter
 *    the scene under a per-frame time/byte budget.
 *  - Seams: each chunk draws its core faces; the +x/+y/+z skirt classes are added only where the
 *    neighbour across that side is shown at another LOD/resolution (overlap → no cracks), also for
 *    the glass layer (its renderer keeps the nearest surface per pixel), but not for other
 *    transparent materials (X-ray skin: no double blending; see noSkirts).
 *  - Arrival (teleports, Teleporter "arrival" hooks): prefetch(target) at the start of the fade-out
 *    makes the target pose the LOD camera ("lead") until the camera gets there: splits, requests,
 *    occlusion, the sight panorama and the error target follow the target, nothing merges, and the
 *    display ignores the lead's occlusion (the old view fades out unchanged). After the jump the fade
 *    waits for arrivalProgress() = 1 (the walls in view at most READY_ERR × θ coarse, but for
 *    READY_SHARE of them), at most Teleporter.holdMax. Speculative splits (SPEC_SPLIT) request every
 *    level near the camera at once; missing children are as urgent as their most urgent sibling (the
 *    family replaces the parent at once). Measured on a loaded 12-core machine, cold teleport into
 *    the stomach: the first visible frame differed from the settled view in 2–12 % of the pixels
 *    (before: 47–49 %, and ~14 % for 3–4 s).
 *  - Thin layers in X-ray (THIN_LAYERS: vessels, nerves) are meshed with cells ≤ THIN_CELL (res ×2 /
 *    ×4 at the coarse levels; per-layer resolution, requests split by resolution).
 *  - Budget accounting: chunks the occlusion queries culled weigh HIDDEN_TRI_W as well; a tree left
 *    in the merge hysteresis band over the budget is trimmed (trim). The budget prediction follows
 *    the leaves needing ≥ 2 splits child by child (budgetThreshold with leaf boxes).
 */
import * as THREE from 'three';
import { SKIN_T, type Anatomy } from '../anatomy/registry';
import { LUMEN_CONNECTIONS } from '../anatomy/landmarks';
import type { LayerId } from '../anatomy/types';
import { LAYERS } from '../anatomy/types';
import type { AppState, QualityPreset } from '../app/state';
import type { TissueMaterials } from '../render/materials';
import { evalD, gradient } from '../sdf/evalScalar';
import type { Box, CNode, V3 } from '../sdf/types';
import { ChunkMesh, CLASSES_FOR_DIFF } from './chunkMesh';
import { MeshCache, type CachedResult } from './meshCache';
import type { InitMsg, MeshRequest, MeshResponse } from './protocol';
import { WorkerPool, defaultWorkerCount } from './workerPool';
import { Cavities } from './occlusion';
import { OcclusionService } from './occlusionService';
import type { OccPanoResult } from './occlusionCore';
import { SightMap } from './sight';
import { CULLABLE, CULL_MARGIN, setBackfaceCulling } from './backfaces';
import { QueryCuller } from './occlusionQuery';
import { probeCracks, type CrackOptions, type CrackReport } from './crackProbe';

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
/** trim() merges once the estimate exceeds the budget by this factor (refine() stops at 1). */
const TRIM_OVER = 1.05;
/** The budget never relaxes the error target by more than this factor (the hard cap still holds). */
const MAX_RELAX = 16;
/**
 * Error weight of nodes well outside the view (box grown by half its size misses the frustum):
 * behind the camera the octree stays coarser until it is looked at (in-view requests are served
 * first, merged meshes come back from the cache, so turning around refines within a few frames).
 */
const OUT_VIEW_ERR = 0.2;
/**
 * …inside the body, while the triangle budget does not bind, the nodes outside the view count more
 * (one octree level finer): turning around in a lumen refines in < 1 s instead of 1–3 s (measured
 * at trachea / stomach / small intestine, 180° turns). They are frustum-culled (no GPU cost), and
 * once the budget binds the weight drops back to OUT_VIEW_ERR until the camera has moved
 * OUT_VIEW_LATCH observer sizes (no oscillation between the two).
 */
const OUT_VIEW_INSIDE = 0.4;
const OUT_VIEW_LATCH = 30;
/**
 * The face carries most of the small, recognisable detail seen from outside (eyes, nostrils, lips,
 * ears): nodes overlapping this box count their error ×FACE_ERR, so the default overview does not
 * show the face at the coarsest level. The triangle budget still bounds the total.
 */
const FACE_BOX = [-0.095, 1.49, -0.03, 0.095, 1.73, 0.135];
const FACE_ERR = 2;
/**
 * …faded in with the node distance between FACE_NEAR and FACE_NEAR + FACE_FADE (m): close up (at the
 * nostrils, in the ear canal) every face node is near anyway. err ∝ factor(d) / d stays decreasing in d
 * (the fade slope (FACE_ERR − 1) / FACE_FADE is below factor / d), so approaching never coarsens.
 */
const FACE_NEAR = 0.05;
const FACE_FADE = 0.15;
/**
 * A layer chunk is hidden when all its vertices are this many cells below the hull and away from
 * every visible cavity: a triangle lies within ~1.2 cells of one of its vertices.
 */
const OCC_CELLS = 1.5;
/** Per-frame time slice for the search of lumen openings / portals without the worker (ms). */
const PREPARE_MS = 2.5;
/**
 * Line of sight (camera inside a lumen): error weight of a node no straight free line from the camera
 * reaches through its cavity (held coarse: drawn, but refined as if this much farther away).
 */
const LOS_ERR = 0.25;
/** Panorama resolution (rays per cube face edge) in the worker / in-thread. */
const LOS_RES = 24;
const LOS_RES_INLINE = 12;
/** A new panorama is cast after the camera moved this many observer sizes from the last one. */
const LOS_MOVE = 0.5;
/** A panorama is used while the camera stays within this many observer sizes of its origin. */
const LOS_VALID = 8;
/** Nodes are reached when a ray gets within this many of their cells of the box (skirts, rounding). */
const LOS_GROW = 1.5;
/** Rays travel at most this far (m; they also stop where they leave CLAMP_BOX). */
const LOS_MAX_T = 5;
/**
 * Layers that must all be visible for the occlusion heuristics (walls of any of them may hide). The
 * muscles are not needed: they lie under the skin and form no lumen wall, so hiding them reveals
 * nothing the model hides (see UNDER_SKIN).
 */
const OCCLUDERS: LayerId[] = ['body', 'skeleton', 'organs', 'vessels', 'nervous'];
/**
 * Layers wholly under the skin (≥ 5.8 mm, muscles/util.ts INSET) and outside every lumen (≥ CLEARANCE
 * from the walls): while the camera is outside the opaque skin or in a lumen, with every layer of
 * OCCLUDERS shown and no X-ray, nothing of them can be seen, so they are neither meshed nor drawn
 * (syncUnderSkin; the per-chunk test of layerHidden() would keep them at coarse cells, where 1.5 cells
 * of depth exceed the 5.8 mm). In the body cavity, with a layer of OCCLUDERS hidden or in X-ray they
 * are a layer like any other.
 */
const UNDER_SKIN = (['muscles'] as LayerId[]).map((l) => LAYERS.indexOf(l)).filter((i) => i >= 0);
/**
 * Triangle budget weight of hidden leaves: outside the view (frustum-culled, they cost memory only)
 * or out of sight (behind the walls of the camera's cavity: rejected by the depth test), so the
 * triangles in sight get most of quality.triBudget. The plain count of all leaves (GPU memory) stays
 * within HARD_BUDGET × quality.triBudget.
 */
const HIDDEN_TRI_W = 0.35;
const HARD_BUDGET = 1.5;
/** Target error inside the body, × quality.pixelError (see the header). */
const INSIDE_RELAX = 1.62;
/** The camera counts as inside when the body hull is this many observer sizes around it (and as
 *  outside again only this far out: no switching back and forth at the skin / a nostril). */
const INSIDE_HYST = 0.5;

/**
 * Run-time copy of the hidden-node tunables (diagnostics and A/B measurements in the browser console:
 * `app.lod.tuning`); defaults are the constants above.
 */
export interface LodTuning {
  /** Error weight of nodes outside the view (OUT_VIEW_ERR; inside the body OUT_VIEW_INSIDE). */
  outViewErr: number;
  outViewInside: number;
  /** Line-of-sight test on (camera inside a lumen) and the error weight of nodes out of sight. */
  los: boolean;
  losErr: number;
  /** Budget weight of hidden leaves and the plain-count cap (× triBudget). */
  hiddenTriW: number;
  hardBudget: number;
  /** Target error inside the body (× pixelError; 1 = as outside). */
  insideRelax: number;
  /** Back-face culling of the opaque layers while the camera is in free space (backfaces.ts). */
  cullBack: boolean;
  /** Hardware occlusion queries: chunks hidden behind the drawn depth are not drawn (occlusionQuery.ts). */
  queries: boolean;
}
/**
 * Speculative splits: a leaf whose error exceeds SPEC_SPLIT × θ (two or more levels too coarse) splits
 * before its own mesh arrives, and its children that are still that coarse split in the same frame:
 * after a teleport (or a fast approach) every level around the camera is requested at once instead
 * of one worker round trip per level. The nearest ancestor with a mesh stays on screen until the
 * children cover it; a node merges back only once it has its own mesh (no holes).
 */
const SPEC_SPLIT = 4;
/** Teleport arrival: the LOD follows the target at most this long (ms) if the camera never gets there. */
const PREFETCH_MS = 1500;
/**
 * Arrival is complete when the walls the camera sees (its panorama; without one, every shown chunk in
 * view and in sight) are shown at most READY_ERR × θ coarse, but for READY_SHARE of the view.
 */
const READY_ERR = 3;
const READY_SHARE = 0.02;
/** Without a panorama, shown chunks count for the arrival when their node is ≥ READY_PX across. */
const READY_PX = 48;
/** Requests that complete a cover seen by panorama rays score RAY_SCORE − rays (before the other holes). */
const RAY_SCORE = 600;
/** Nodes up to this depth are meshed one request per layer: the heavy coarse chunks of several layers
 *  (0.5–1.3 s of worker time each in the abdomen) go to several workers in parallel. */
const SPLIT_LAYERS_DEPTH = 2;
/** The display balance stays off this long (ms) after a teleport's prefetch at most (see arriving()):
 *  PREFETCH_MS and the Teleporter's hold cap. */
const ARRIVE_MS = 3200;
const now = (): number => (typeof performance !== 'undefined' ? performance.now() : Date.now());
/** The 26 neighbour offsets of an octree node (dx, dy, dz), in the order of o = 0…26 without 13. */
const DIRS = new Int8Array(78);
for (let o = 0, k = 0; o < 27; o++) {
  if (o === 13) continue;
  DIRS[k++] = (o % 3) - 1; DIRS[k++] = (((o / 3) | 0) % 3) - 1; DIRS[k++] = ((o / 9) | 0) - 1;
}
/**
 * X-ray: the thin layers (vessels, nerves) show through the skin, and solids thinner than a cell are
 * inflated to one cell (chunkMesher.ts): at the overview's coarse nodes (5.2 mm cells) the arm
 * vessels and nerves became lumps ≈ 1 cm across that interpenetrate. In X-ray these layers are meshed
 * with cells of at most THIN_CELL (res × 2 or × 4 at the coarse levels; meshing a thin layer costs by
 * its surface, so ×2 costs ~1.0–1.4× the time and ×4 its triangles), deeper nodes as usual.
 */
const THIN_LAYERS: readonly LayerId[] = ['vessels', 'nervous'];
const THIN_CELL = 0.0027;
const THIN_MAX = 4;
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
  /** Frame stamp: the display walk reached this node in this layer (its region is shown at this
   *  node's depth or finer; see balancedDown). */
  rch: number;
  /** Frame stamp: the display walk went past this node to its children in this layer. */
  dn: number;
  /** Memo of layerHidden(): valid for this occlusion set and chunk (both fixed between changes). */
  hidOcc: OccSet | null;
  hidChunk: ChunkMesh | null;
  hidVal: boolean;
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
  /** Line of sight: panorama version of the cached answer, and the answer (see "Line of sight"). */
  losVer = -1;
  losVal = true;
  /** Reached by a line of sight from the camera this frame (true when not tested). */
  los = true;
  /** Parent (null at the top level). */
  up: LodNode | null = null;
  /** Largest error among the children this frame (the urgency of completing them, see schedule). */
  kidErr = 0;
  /** Panorama rays in view that end in this node while it is shown with children (incomplete
   *  cover) this frame: rayFrame = frame stamp (see rayPass). */
  rays = 0;
  rayFrame = -1;
  /** The display balance waits for this node's children (a neighbour of theirs is shown finer):
   *  frame stamp and the panorama rays of the nodes it holds back (see balancedDown, schedule). */
  blkFrame = -1;
  blkRays = 0;
  /** Memo of LodManager.neighbours(): the 26 neighbour regions, valid for octree version nbTopo. */
  nb: (LodNode | null)[] | null = null;
  nbTopo = -1;
  /** Per (lumen system, layer): 0 = not tested, 1 = the layer may have an unresolved wall of the
   *  system in the node, 2 = not (static, see LodManager.lumenWallIn). */
  lumenNear: Uint8Array | null = null;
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
      this.slots.push({
        empty: false, res: 0, chunk: null, est: 0, pending: 0, pendingRes: 0, sel: -1, held: -1, hid: -1, covFrame: -1, covVal: false,
        rch: -1, dn: -1, hidOcc: null, hidChunk: null, hidVal: false,
      });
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

/** Distance from point c to the cube [min, min + size]³. */
function boxDist(c: ArrayLike<number>, x: number, y: number, z: number, s: number): number {
  const dx = Math.max(x - c[0], 0, c[0] - x - s);
  const dy = Math.max(y - c[1], 0, c[1] - y - s);
  const dz = Math.max(z - c[2], 0, c[2] - z - s);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/**
 * Leaf boxes for the budget prediction (budgetThreshold): leaf i is the cube min[3i..3i+2] + [0,
 * size[i]]³; its error is `factor`·screenError(size / res, distance from `cam`) — the factor carries
 * the view / sight / face weights of the leaf, assumed to hold for its descendants too.
 */
export interface BudgetGeometry {
  min: ArrayLike<number>;
  size: ArrayLike<number>;
  cam: ArrayLike<number>;
  view: LodView;
  res: number;
}
/** Work cap (descendant boxes visited) of one recursive leaf prediction; beyond it, the closed form. */
const PREDICT_WORK = 4096;
/** Precision of LodManager's θ search (octaves). */
const THETA_TOL = 1e-3;

/**
 * Smallest threshold θ ≥ target (px) such that the octree adapted to θ is predicted to fit `budget`
 * triangles: a leaf whose error exceeds θ splits k = ⌈log2(err / θ)⌉ more times (×4 triangles and
 * ½ error each, capped at maxDepth); one whose parent would merge (parent error ≈ 2·err < θ /
 * mergeHyst) loses a factor 4 per merged level. `err`, `tris`, `depth` describe the current leaves
 * (err 0 = hidden: kept as is). θ never exceeds target · MAX_RELAX.
 * With `weight` (per leaf), the budget bounds the weighted count Σ weight·triangles and `hardBudget`
 * the plain count (LodManager: hidden leaves — outside the view or out of sight — weigh less).
 * With `geo` (leaf boxes), a leaf that needs two or more splits is predicted child by child: the
 * error of a descendant falls with its own distance, so only the ones near the camera keep
 * splitting (the closed form assumes all 8^k do; right after a teleport into a coarse region that
 * overestimated the count ~100× and held θ at its maximum for a second).
 */
export function budgetThreshold(
  err: ArrayLike<number>, tris: ArrayLike<number>, depth: ArrayLike<number>, count: number,
  target: number, budget: number, maxDepth: number, mergeHyst = MERGE_HYST,
  weight?: ArrayLike<number>, hardBudget = Infinity, geo?: BudgetGeometry,
): number {
  const fits = budgetFits(err, tris, depth, count, budget, maxDepth, mergeHyst, weight, hardBudget, geo);
  if (fits(target)) return target;
  const lo0 = Math.log2(target), hiMax = lo0 + Math.log2(MAX_RELAX);
  if (!fits(2 ** hiMax)) return 2 ** hiMax;
  let lo = lo0, hi = hiMax;
  for (let it = 0; it < 16; it++) {
    const mid = (lo + hi) / 2;
    if (!fits(2 ** mid)) lo = mid;
    else hi = mid;
  }
  return 2 ** hi;
}

/**
 * The budget test of budgetThreshold for one θ: does the octree adapted to θ fit (see there)?
 * Shared by budgetThreshold and the warm-started search of LodManager.updateTheta.
 */
export function budgetFits(
  err: ArrayLike<number>, tris: ArrayLike<number>, depth: ArrayLike<number>, count: number,
  budget: number, maxDepth: number, mergeHyst = MERGE_HYST,
  weight?: ArrayLike<number>, hardBudget = Infinity, geo?: BudgetGeometry,
): (theta: number) => boolean {
  const stack: number[] = [];
  // predicted triangles of leaf i refined to θ, descendant by descendant (k ≥ 2 splits)
  const grow = (i: number, theta: number): number => {
    const g = geo!, c = g.cam;
    const s0 = g.size[i], x0 = g.min[3 * i], y0 = g.min[3 * i + 1], z0 = g.min[3 * i + 2];
    const raw = screenError(s0 / g.res, boxDist(c, x0, y0, z0, s0), g.view);
    const f = raw > 0 ? err[i] / raw : 0;
    let total = 0, work = 0;
    stack.length = 0;
    stack.push(x0, y0, z0, s0, depth[i], tris[i]);
    while (stack.length) {
      const t = stack.pop()!, d = stack.pop()!, s = stack.pop()!, z = stack.pop()!, y = stack.pop()!, x = stack.pop()!;
      const e = f * screenError(s / g.res, boxDist(c, x, y, z, s), g.view);
      if (!(e > theta) || d >= maxDepth) { total += t; continue; }
      if (++work > PREDICT_WORK) {
        // closed form for the rest (an upper bound: errors at least halve per level)
        total += t * 4 ** Math.min(Math.ceil(Math.log2(e / theta) - 1e-9), maxDepth - d);
        continue;
      }
      const h = s / 2;
      for (let o = 0; o < 8; o++) stack.push(x + (o & 1) * h, y + ((o >> 1) & 1) * h, z + ((o >> 2) & 1) * h, h, d + 1, t / 2);
    }
    return total;
  };
  return (theta: number): boolean => {
    let t = 0, raw = 0;
    const m = theta / mergeHyst;
    for (let i = 0; i < count; i++) {
      const e = err[i];
      let x: number;
      if (e > theta) {
        const k = Math.min(Math.ceil(Math.log2(e / theta) - 1e-9), Math.max(0, maxDepth - depth[i]));
        x = k >= 2 && geo ? grow(i, theta) : tris[i] * 4 ** k;
      } else if (e > 0 && 2 * e < m) {
        const j = Math.min(Math.floor(Math.log2(m / e)), depth[i]);
        x = tris[i] / 4 ** j;
      } else {
        x = tris[i];
      }
      t += weight ? x * weight[i] : x;
      raw += x;
      // (over already: the rest only adds)
      if (t > budget || raw > hardBudget) return false;
    }
    return t <= budget && raw <= hardBudget;
  };
}

/**
 * Seams of transparent layers: skirts overlap the neighbouring chunk by up to a cell, which blends
 * twice where both are drawn; without them, LOD seams crack open (light lines through a membrane).
 * The glass layer's renderer resolves overlaps (a depth prepass keeps only the nearest glass surface
 * per pixel, render/materials.ts), so it is drawn with skirts — watertight like the opaque layers;
 * any other transparent material (the X-ray skin) only when it declares `userData.seamOverlap`.
 */
export function noSkirts(layer: LayerId, material: THREE.Material | undefined): boolean {
  if (!material?.transparent || layer === 'glass') return false;
  return material.userData.seamOverlap !== true;
}

export class LodManager {
  /** Resolves when the coarse top level of every visible layer is meshed (first image). */
  readonly ready: Promise<void>;
  /** Hidden-node tunables (see LodTuning). */
  readonly tuning: LodTuning = {
    outViewErr: OUT_VIEW_ERR, outViewInside: OUT_VIEW_INSIDE, los: true, losErr: LOS_ERR, hiddenTriW: HIDDEN_TRI_W, hardBudget: HARD_BUDGET,
    insideRelax: INSIDE_RELAX, cullBack: true, queries: true,
  };

  private readonly scene: THREE.Scene;
  private readonly materials: TissueMaterials;
  private readonly anatomy: Anatomy;
  private readonly group = new THREE.Group();
  private readonly pool: WorkerPool | null = null;
  private readonly cache = new MeshCache(CACHE_BYTES);
  private quality: QualityPreset;
  private res: number;

  /** X-ray this frame (finer thin layers, see THIN_CELL) and the thin layers. */
  private xray = false;
  private readonly thin: boolean[] = LAYERS.map((l) => THIN_LAYERS.includes(l));
  private readonly origin: V3 = [0, 0, 0];
  private readonly dims: [number, number, number] = [0, 0, 0];
  private readonly tops: LodNode[] = [];
  private readonly nodes = new Map<number, LodNode>();

  private readonly visible: boolean[] = LAYERS.map(() => true);
  /** Layer visibility as the app asked for it (visible[] also hides UNDER_SKIN layers, see syncUnderSkin). */
  private readonly wanted: boolean[] = LAYERS.map(() => true);
  /** syncUnderSkin(): camera position, layer / X-ray key and frame of the last test, and its answer. */
  private readonly usPos: V3 = [NaN, NaN, NaN];
  private usKey = '';
  private usFrame = -100;
  private usHide = false;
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
  /** Estimated triangles of the leaves (target state) after this frame's decisions: weighted (see
   *  HIDDEN_TRI_W) and plain. */
  private estTris = 0;
  private estRaw = 0;
  private candidates: LodNode[] = [];
  /** Split nodes whose children are all leaves, in the merge hysteresis band (see trim). */
  private trimCand: LodNode[] = [];
  private leafN = 0;
  private leafErr: Float64Array = new Float64Array(1024);
  private leafTris: Float64Array = new Float64Array(1024);
  private leafDepth: Float64Array = new Float64Array(1024);
  private leafW: Float64Array = new Float64Array(1024);
  private leafMin: Float64Array = new Float64Array(3 * 1024);
  private leafSize: Float64Array = new Float64Array(1024);
  private readonly camArr: V3 = [0, 0, 0];
  /** The camera is inside the body (with hysteresis, see INSIDE_HYST) and this frame's target error. */
  private inside = false;
  private target = 1;
  /** Error weight of out-of-view nodes this frame; the budget bound inside near `outViewLatch`. */
  private outView = OUT_VIEW_ERR;
  private outViewLow = false;
  private readonly outViewLatch = new THREE.Vector3();

  // camera probe: inside the body hull / distance to the visible solids (cached: SDFs are ~1-Lipschitz)
  private readonly probeCam = new THREE.Vector3(Infinity, 0, 0);
  private probeHull = 1;
  private probeSolid = 1;
  private probeFrame = -1000;
  private probeVis = '';
  /** Per layer: distance of the last evaluation and where it was taken. */
  private readonly probeD: number[] = LAYERS.map(() => NaN);
  private readonly probeAt: THREE.Vector3[] = LAYERS.map(() => new THREE.Vector3());
  /** SDF evaluations of the camera probe, families merged by trim() (diagnostics). */
  probeEvals = 0;
  trimmed = 0;
  /** Splits forced by the 2:1 balance (diagnostics). */
  balanced = 0;
  /** Visible layer set as a string (cache key). */
  private visKey = LAYERS.map((_, i) => i).join(',');

  // arrival (see "Arrival"): the teleport target the LOD follows before the camera gets there
  private lead: { pos: THREE.Vector3; look: THREE.Vector3; scale: number; t0: number } | null = null;
  /** End of the current teleport arrival (ms, see arriving()); 0 once it reported complete. */
  private arriveUntil = 0;
  /** Splits made during an arrival without the 2:1 balance (see rebalance). */
  private unbalanced = false;
  private readonly leadCam = new THREE.PerspectiveCamera();
  private leadHull = 1;
  /** The LOD follows `lead` this frame (no merges; the display ignores the lead's occlusion). */
  private prefetching = false;
  /** Shown chunks in view and in sight coarser than READY_ERR × θ (this frame), and their peak since
   *  the last jump (arrival progress). */
  private coarse = 0;
  private coarsePeak = 0;
  /** coarseShare() memo (frame, value) and its peak since the last jump. */
  private shareFrame = -1;
  private share = -1;
  private sharePeak = 0;
  private readonly hitP: number[] = [0, 0, 0];
  private readonly hitV = new THREE.Vector3();
  /** The real camera (the LOD camera `cam` is the lead while prefetching) and its last position. */
  private readonly eye = new THREE.Vector3();
  private readonly prevEye = new THREE.Vector3(Infinity, 0, 0);
  private readonly eyeFrustum = new THREE.Frustum();
  /** Back-face culling applied to the layer materials (backfaces.ts). */
  private culling = false;
  /** Hardware occlusion culling of the drawn chunks (occlusionQuery.ts). */
  private readonly culler = new QueryCuller();
  private lastXray = false;

  // occlusion
  private occ: OccSet | null = null;
  private occFrame = -100;
  private readonly occCam = new THREE.Vector3(Infinity, 0, 0);
  private cav: Cavities | null = null;
  /** Lumen component of each lumen system. */
  private cavComp: number[] = [];
  private occSvc: OcclusionService | null = null;
  // line of sight
  private sight: SightMap | null = null;
  private sightVer = 0;
  /** The cavity the current panorama looks through (components, outside), for validity checks. */
  private sightKey = '';
  /** Last requested panorama: origin and cavity key. */
  private readonly losReqCam = new THREE.Vector3(Infinity, 0, 0);
  private losReqKey = '';
  private losReqId = 0;
  /** Nodes this close to the camera (m) are always in sight (the camera moved since the panorama). */
  private losNear = 0;
  /** Nodes with a smaller error are not tested (their split / merge does not depend on it). */
  private losMin = 0;
  /** Statistics of the last frame: nodes tested / not reached. */
  private losTested = 0;
  private losHeld = 0;
  /** Worker time of the last panorama (ms). */
  private losPanoMs = 0;

  /** LOD frame stamp (advances on full updates only, see stillFrame) and the frame counter. */
  private frame = 0;
  private tick = 0;
  /** Still frames: the last full update changed nothing; its inputs; tree / result changes. */
  private quiet = false;
  private readonly stillSig = new Float64Array(40);
  private mutations = 0;
  /** Octree topology version (splits and merges; see neighbours). */
  private topo = 0;
  private shown: ChunkMesh[] = [];
  private shownSpare: ChunkMesh[] = [];
  private readonly shownNodes: LodNode[] = [];
  private readonly shownLayers: number[] = [];
  private selHash = 0;
  private lastSelHash = NaN;
  private skirtsDirty = true;
  /** Layers drawn without skirts (see noSkirts). */
  private readonly noSkirts: boolean[] = LAYERS.map(() => false);
  /** Interior faces are drawn (no occlusion model this frame: x-ray, a hidden layer, the camera in
   *  the body cavity or inside a solid). */
  private drawInterior = true;

  private readyDone = false;
  private resolveReady: () => void = () => {};
  private errorsLogged = 0;
  private disposed = false;

  // scratch
  private readonly cam = new THREE.Vector3();
  private readonly frustum = new THREE.Frustum();
  private readonly projScreen = new THREE.Matrix4();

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
    this.group.add(this.culler.hook);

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
    this.cavComp = systemComp;
    if (opts.anatomy.hull && systemRoots.length) {
      // distance-only queries: the hull without its label-only region copies (sdf/geometry.ts)
      const hullGeo = opts.anatomy.hullGeo ?? opts.anatomy.hull;
      this.cav = new Cavities(hullGeo, systemRoots, systemComp, CLAMP_BOX);
      // the opening / portal searches and the line-of-sight panoramas run in the occlusion worker
      this.occSvc = new OcclusionService(this.cav, {
        hull: hullGeo, systems: systemRoots, comp: systemComp, clamp: CLAMP_BOX,
        // sight passes through the transparent membranes (eardrum, cornea, lens, valves)
        clear: opts.anatomy.layers.glass?.root ?? null,
      }, (r) => this.onPano(r));
    }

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
      // faces hidden from every lumen and from outside are sorted out (drawn only without occlusion)
      exposure: !!this.cav,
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
    this.culler.forget();
  }

  setLayerVisible(layer: LayerId, on: boolean): void {
    const i = LAYER_INDEX[layer];
    if (i === undefined) return;
    this.wanted[i] = on;
    this.applyVisible(i, on && !(this.usHide && UNDER_SKIN.includes(i)));
  }

  /**
   * UNDER_SKIN layers are hidden while the camera is outside the opaque skin or in a lumen (every layer
   * of OCCLUDERS shown, no X-ray). Re-tested after a move of half the observer size (as the occlusion
   * model), a change of layers or X-ray, or every 30 frames.
   */
  private syncUnderSkin(state: AppState): void {
    if (!UNDER_SKIN.length) return;
    const A = this.anatomy, c = this.cam;
    const key = OCCLUDERS.map((l) => (this.visible[LAYER_INDEX[l]] ? 1 : 0)).join('') + (state.xray ? 'x' : '');
    const eff = this.view.eps / EPS_SCALE;
    const moved = Math.hypot(c.x - this.usPos[0], c.y - this.usPos[1], c.z - this.usPos[2]) > Math.max(0.5 * eff, 1e-6);
    if (key === this.usKey && !moved && this.frame - this.usFrame < 30) return;
    this.usKey = key;
    this.usFrame = this.frame;
    this.usPos[0] = c.x; this.usPos[1] = c.y; this.usPos[2] = c.z;
    let hide = false;
    if (A.hull && !state.xray && key === '11111') {
      hide = evalD(A.hullGeo ?? A.hull, c.x, c.y, c.z) > 0 || A.lumenSystems.some((s) => evalD(s.root, c.x, c.y, c.z) < 0);
    }
    this.usHide = hide;
    for (const i of UNDER_SKIN) this.applyVisible(i, this.wanted[i] && !hide);
  }

  private applyVisible(i: number, on: boolean): void {
    if (this.visible[i] === on) return;
    this.visible[i] = on;
    this.visibleIdx = LAYERS.map((_, k) => k).filter((k) => this.visible[k]);
    this.visKey = this.visibleIdx.join(',');
    this.skirtsDirty = true;
    // a hidden layer no longer occludes: everything it hid must be drawn at once
    this.culler.forget();
    this.checkReady();
  }

  /**
   * Teleport arrival, step 1 (at the start of the fade-out): refine around the pose the camera is
   * about to jump to. Until the camera gets there (or PREFETCH_MS passed), splits and requests
   * follow that pose; nothing merges and the display stays as it is (see "Arrival").
   */
  prefetch(pos: ArrayLike<number>, look: ArrayLike<number>, scale: number): void {
    if (this.disposed || !this.tops.length) return;
    if (![pos[0], pos[1], pos[2], look[0], look[1], look[2]].every(Number.isFinite)) return;
    const s = Number.isFinite(scale) && scale > 0 ? scale : 0.25;
    this.lead = { pos: new THREE.Vector3(pos[0], pos[1], pos[2]), look: new THREE.Vector3(look[0], look[1], look[2]), scale: s, t0: now() };
    this.arriveUntil = this.lead.t0 + ARRIVE_MS;
    const A = this.anatomy, hull = A.hullGeo ?? A.hull;
    this.leadHull = hull ? evalD(hull, pos[0], pos[1], pos[2]) : 1;
    // the old view's requests waiting in the workers' queues give way to the destination's (the one
    // each worker is meshing finishes; its result is kept); what is still needed is asked again
    if (this.pool && this.requests.size) this.pool.cancel([...this.requests.keys()]);
    this.backlog = [];
    this.backlogPos = 0;
  }

  /**
   * Teleport arrival, step 2 (after the jump): how complete the view at `camPos` is, in [0, 1]. 1 when
   * at most READY_SHARE of the walls the camera sees (its line-of-sight panorama; without one, every
   * shown chunk in view and in sight) are shown more than READY_ERR × θ coarser than wanted; 0 while
   * prefetching and until an update ran with the camera at camPos.
   */
  arrivalProgress(camPos?: { x: number; y: number; z: number }): number {
    if (this.disposed || !this.tops.length) return 1;
    if (!this.readyDone || this.lead) return 0;
    if (camPos && Math.hypot(camPos.x - this.eye.x, camPos.y - this.eye.y, camPos.z - this.eye.z) > 1e-7 + 1e-6 * this.eff()) return 0;
    // what the camera sees (the panorama of the walls around it), or else every shown chunk
    const share = this.coarseShare();
    let p: number;
    if (share >= 0) p = share <= READY_SHARE ? 1 : Math.max(0, Math.min(0.95, 1 - share / Math.max(this.sharePeak, share)));
    else p = this.coarse === 0 ? 1 : Math.max(0, Math.min(0.95, 1 - this.coarse / Math.max(this.coarsePeak, 1)));
    // (the view fades in now: the display balance holds back refinements again)
    if (p >= 1) this.arriveUntil = 0;
    return p;
  }

  /**
   * Share of the view (panorama rays from the camera in the view frustum that end on a wall) whose
   * wall is shown much coarser than wanted (see arrivalProgress); −1 without a current panorama.
   */
  private coarseShare(readyErr = READY_ERR): number {
    if (readyErr !== READY_ERR) return this.rayPass(readyErr, false);
    if (this.shareFrame !== this.frame) this.rayPass(READY_ERR, true);
    return this.share;
  }

  /**
   * One pass over the panorama rays in the view (≈ 800 of 3456 at 70°): for each, the node that shows
   * the wall it ends on. Returns the share of them shown coarser than readyErr × θ (−1 without a
   * current panorama); with `mark`, memoises it and counts the rays per node shown with children —
   * whose cover is incomplete: their missing children are the requests that change the most pixels
   * (schedule).
   */
  private rayPass(readyErr: number, mark: boolean): number {
    if (mark) {
      this.shareFrame = this.frame;
      this.share = -1;
    }
    const sm = this.sight;
    if (!sm || !this.occ) return -1;
    // (while prefetching: the panorama and the view of the teleport target — the requests that
    // complete the destination's walls come first already during the fade-out)
    const e = this.prefetching ? this.cam : this.eye, c = sm.c;
    if (Math.hypot(c[0] - e.x, c[1] - e.y, c[2] - e.z) > 2 * this.eff()) return -1;
    const fr = this.prefetching ? this.frustum : this.eyeFrustum;
    const p = this.hitP, v = this.hitV, lim = readyErr * this.theta, maxDepth = this.quality.maxDepth, f = this.frame;
    let seen = 0, bad = 0;
    for (let t = 0, n = sm.texels; t < n; t++) {
      if (!Number.isFinite(sm.hit(t, p))) continue;
      if (!fr.containsPoint(v.set(p[0], p[1], p[2]))) continue;
      seen++;
      const nd = this.shownAt(p);
      if (!nd) continue;
      if (nd.err > lim && nd.depth < maxDepth && (!nd.children || nd.kidErr > this.theta)) bad++;
      // (a family completes the view only where its parent is too coarse — not one split for the
      // 2:1 balance or speculatively whose parent already is fine enough here)
      if (mark && nd.children && nd.err > this.theta) {
        if (nd.rayFrame !== f) { nd.rayFrame = f; nd.rays = 0; }
        nd.rays++;
      }
    }
    const share = seen ? bad / seen : 0;
    if (mark) {
      this.share = share;
      this.sharePeak = Math.max(this.sharePeak, share);
    }
    return share;
  }

  /** The chunk shown at the camera is far too coarse to resolve the free space around it. */
  private coarseAroundEye(effEye: number): boolean {
    const e = this.eye, p = this.hitP;
    p[0] = e.x; p[1] = e.y; p[2] = e.z;
    const nd = this.shownAt(p);
    if (!nd || nd.depth >= this.quality.maxDepth || !(nd.err > READY_ERR * this.theta)) return false;
    return 2 * (nd.size / this.res) > Math.max(this.probeSolid, CULL_MARGIN * effEye);
  }

  /**
   * The node that shows the surface at p this frame: of the chunks shown on the path from the top
   * node down to p whose geometry box (grown by a cell) contains p, the coarsest — p lies next to the
   * surface a ray sees, and a finer chunk of another layer there (bone under a coarse skin) does not
   * make the wall fine. Without such a chunk, the deepest node showing any layer; null outside.
   */
  private shownAt(p: ArrayLike<number>): LodNode | null {
    const o = this.origin;
    const ix = Math.floor((p[0] - o[0]) / TOP_SIZE), iy = Math.floor((p[1] - o[1]) / TOP_SIZE), iz = Math.floor((p[2] - o[2]) / TOP_SIZE);
    if (ix < 0 || iy < 0 || iz < 0 || ix >= this.dims[0] || iy >= this.dims[1] || iz >= this.dims[2]) return null;
    let n: LodNode | undefined = this.nodes.get((ix * K + iy) * K + iz);
    let deepest: LodNode | null = null;
    const f = this.frame;
    while (n) {
      const m = n.min;
      for (const L of this.visibleIdx) {
        const s = n.slots[L];
        if (s.sel !== f) continue;
        deepest = n;
        const bb = s.chunk?.geometry.boundingBox;
        if (!bb) continue;
        const g = n.size / s.chunk!.res, x = p[0] - m[0], y = p[1] - m[1], z = p[2] - m[2];
        if (x >= bb.min.x - g && x <= bb.max.x + g && y >= bb.min.y - g && y <= bb.max.y + g && z >= bb.min.z - g && z <= bb.max.z + g) return n;
      }
      if (!n.children) break;
      const h = n.size / 2;
      n = n.children[(p[0] >= m[0] + h ? 1 : 0) | (p[1] >= m[1] + h ? 2 : 0) | (p[2] >= m[2] + h ? 4 : 0)];
    }
    return deepest;
  }


  /** Per frame: choose nodes to show for this camera, schedule meshing, swap finished meshes. */
  update(camera: THREE.PerspectiveCamera, state: AppState): void {
    if (this.disposed || !this.tops.length) return;
    this.tick++;
    if (state.xray !== this.xray) {
      // the thin layers change resolution: their meshes stay until the new ones arrive
      this.xray = state.xray;
      this.skirtsDirty = true;
    }
    const applied = this.processResults();

    camera.updateMatrixWorld();
    this.eye.setFromMatrixPosition(camera.matrixWorld);
    this.projScreen.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.eyeFrustum.setFromProjectionMatrix(this.projScreen);
    const vh = Number(camera.userData.viewportHeight) ||
      (typeof window !== 'undefined' && window.innerHeight ? window.innerHeight : 720);
    this.view.pxPerRad = vh / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) / Math.max(camera.zoom, 1e-6));
    const effEye = state.effectiveScale > 0 ? state.effectiveScale : 0.25;
    // arrival: the LOD camera is the teleport target until the camera gets there
    const lead = this.lead;
    if (lead && (this.eye.distanceTo(lead.pos) <= 1e-6 * lead.scale || now() - lead.t0 > PREFETCH_MS)) {
      this.lead = null;
      this.coarsePeak = this.sharePeak = 0;
    }
    const jumped = this.eye.distanceTo(this.prevEye) > 8 * effEye;
    if (jumped) this.coarsePeak = this.sharePeak = 0;
    this.prefetching = !!this.lead;
    if (this.lead) {
      const lc = this.leadCam, L = this.lead;
      lc.fov = camera.fov; lc.aspect = camera.aspect; lc.near = camera.near; lc.far = camera.far; lc.zoom = camera.zoom;
      lc.position.copy(L.pos);
      lc.lookAt(L.look);
      lc.updateProjectionMatrix();
      lc.updateMatrixWorld();
      this.cam.copy(L.pos);
      this.projScreen.multiplyMatrices(lc.projectionMatrix, lc.matrixWorldInverse);
      this.frustum.setFromProjectionMatrix(this.projScreen);
      this.view.eps = Math.max(1e-7, EPS_SCALE * L.scale);
    } else {
      this.cam.copy(this.eye);
      this.frustum.copy(this.eyeFrustum);
      this.view.eps = Math.max(1e-7, EPS_SCALE * effEye);
    }

    // a still frame (see "Still frames"): the walk would decide exactly as last time
    const still = this.stillFrame(applied, effEye);
    if (still) {
      this.quickFrame(effEye);
      return;
    }
    this.frame++;
    const theta0 = this.theta, mut0 = this.mutations, sel0 = this.lastSelHash, occ0 = this.occ, cull0 = this.culling;

    this.updateOcclusion(state);
    this.syncUnderSkin(state);
    // (the display of the old view stays as it was while prefetching)
    if (!this.prefetching && this.drawInterior !== !this.occ) {
      this.drawInterior = !this.occ;
      this.skirtsDirty = true;
    }
    this.probeCamera(state, effEye);
    const cullFree = this.tuning.cullBack && this.probeSolid > CULL_MARGIN * effEye;
    // the X-ray skin stops (or starts) writing depth: forget what it hid
    if (state.xray !== this.lastXray) {
      this.lastXray = state.xray;
      this.culler.forget();
    }
    this.culler.enabled = this.tuning.queries;
    // nearest possible occluder: the visible solids are at least this far (lower bound, see probeCamera)
    const wall = Math.max(this.probeSolid, 0.05 * effEye);
    this.culler.beginFrame(this.tick, this.eye, effEye, wall);
    const q = this.quality;
    const hyst = INSIDE_HYST * this.eff() * (this.inside ? 1 : -1);
    this.inside = (this.lead ? this.leadHull : this.probeHull) < hyst;
    this.target = q.pixelError * (this.inside ? Math.max(1, this.tuning.insideRelax) : 1);
    if (this.outViewLow && this.cam.distanceTo(this.outViewLatch) > OUT_VIEW_LATCH * this.eff()) this.outViewLow = false;
    // (last frame's estimate of the leaves: binds once refined, not while a teleport refines)
    const full = this.estTris > 0.97 * q.triBudget || this.estRaw > 0.97 * this.tuning.hardBudget * q.triBudget;
    if (!this.outViewLow && this.inside && full) {
      this.outViewLow = true;
      this.outViewLatch.copy(this.cam);
    }
    this.outView = this.inside && !this.outViewLow
      ? Math.max(this.tuning.outViewErr, this.tuning.outViewInside) : this.tuning.outViewErr;
    this.estTris = 0;
    this.estRaw = 0;
    this.leafN = 0;
    this.candidates.length = 0;
    this.trimCand.length = 0;
    this.losMin = this.target / MERGE_HYST;
    this.losTested = this.losHeld = 0;
    for (const t of this.tops) this.visit(t, 0, true);
    // θ for this frame's leaves first, so a jump into a dense region does not over-split
    this.updateTheta();
    this.refine();
    this.trim();
    this.select();
    // back faces: culled in free space — unless the chunk shown around the camera is still far
    // coarser than wanted and its cells are as large as the free space around the camera (right
    // after a teleport into a narrow lumen: its coarse, thickened walls may enclose the camera; the
    // inside of the wall is better than black)
    const cull = cullFree && !this.coarseAroundEye(effEye);
    this.culling = cull;
    setBackfaceCulling(this.materials.layers, cull);
    this.updateSkirts();
    this.schedule();
    this.checkReady();
    // nothing moved in the tree and its display: the next frame with the same inputs may be still
    this.quiet = !jumped && this.theta === theta0 && this.mutations === mut0 && this.lastSelHash === sel0 &&
      this.occ === occ0 && this.culling === cull0 && !this.skirtsDirty;
  }

  /**
   * Still frames: when the LOD inputs are exactly those of the last full update — the camera (pose,
   * projection, viewport, observer size), the visible layers, X-ray, quality and tunables, the line-
   * of-sight panorama and the openings search — no result arrived, nothing is being prefetched, and
   * that update changed nothing (θ, the tree, the selection, the occlusion set), the walk over the tree
   * would take every decision as before: the frame only runs the per-frame part of the display (the
   * hardware occlusion queries of the shown chunks). The LOD frame stamp does not advance, so every
   * per-frame memo of the last update stays valid. (A camera that stands still at a point of
   * interest: −60…−80 % of the LOD's main-thread time.)
   */
  private stillFrame(applied: number, effEye: number): boolean {
    const g = this.stillSig, t = this.tuning, e = this.projScreen.elements;
    // (not while the openings search runs in time slices of the updates: no occlusion worker)
    let same = this.quiet && applied === 0 && !this.lead && !this.prefetching && !this.skirtsDirty && !(this.cav && !this.cav.ready) &&
      !(this.unbalanced && !this.arriving());
    let k = 0;
    const put = (v: number): void => {
      if (g[k] !== v) { g[k] = v; same = false; }
      k++;
    };
    for (let i = 0; i < 16; i++) put(e[i]);
    put(this.eye.x); put(this.eye.y); put(this.eye.z);
    put(this.view.pxPerRad); put(effEye); put(this.sightVer); put(this.cav?.ready ? 1 : 0); put(this.visibleIdx.length);
    put(t.outViewErr); put(t.outViewInside); put(t.los ? 1 : 0); put(t.losErr); put(t.hiddenTriW); put(t.hardBudget);
    put(t.insideRelax); put(t.cullBack ? 1 : 0); put(t.queries ? 1 : 0); put(this.quality.pixelError); put(this.res);
    return same;
  }

  /** The per-frame part of the display on a still frame: the occlusion queries of the shown chunks. */
  private quickFrame(effEye: number): void {
    this.culler.enabled = this.tuning.queries;
    this.culler.beginFrame(this.tick, this.eye, effEye, Math.max(this.probeSolid, 0.05 * effEye));
    for (let i = 0; i < this.shown.length; i++) {
      const c = this.shown[i], n = this.shownNodes[i];
      const mat = this.materials.layers[c.layer];
      if (c.mesh.material !== mat) c.mesh.material = mat;
      c.mesh.visible = !n.inView ? this.culler.outside(c) : this.culler.test(c, this.eyeFrustum, n.size / c.res);
    }
    this.culler.endFrame();
    setBackfaceCulling(this.materials.layers, this.culling);
    this.updateSkirts();
    this.checkReady();
  }

  /** Observer size (m) of this frame. */
  private eff(): number {
    return this.view.eps / EPS_SCALE;
  }

  /** Mesh resolution of layer L at depth d (see THIN_CELL). */
  private resOf(L: number, d: number): number {
    if (!this.xray || !this.thin[L]) return this.res;
    let r = this.res;
    const size = TOP_SIZE / 2 ** d;
    while (size / r > THIN_CELL && r < this.res * THIN_MAX) r *= 2;
    return r;
  }

  /**
   * The camera (eye) against the body hull (signed distance, for the inside test) and against the
   * visible solid layers (`probeSolid`: a lower bound of the distance to the nearest one — exact
   * when it matters, negative = inside a solid — for back-face culling and the occlusion queries).
   * Cheap while flying: SDFs are ~1-Lipschitz (bound |d| − 1.5·moved since the evaluation), so
   *  - the flight model's clearance query of this frame (state.wallDist: the same field, measured at
   *    the start of the frame, at most this frame's step away) bounds the solids from below — gliding
   *    along a wall (clearance ≥ the collision radius, 3 × CULL_MARGIN) evaluates nothing;
   *  - otherwise each solid layer is evaluated only when its own bound comes within 2·CULL_MARGIN
   *    observer sizes (one tree near a wall, not all five);
   *  - the hull only near the inside / outside hysteresis band.
   * Everything is re-evaluated when the visible layers change and every 60 frames.
   */
  private probeCamera(state: AppState, effEye: number): void {
    const A = this.anatomy, c = this.eye;
    const step = c.distanceTo(this.prevEye);
    this.prevEye.copy(c);
    const full = this.visKey !== this.probeVis || this.frame - this.probeFrame >= 60;
    if (full) {
      this.probeVis = this.visKey;
      this.probeFrame = this.frame;
    }
    // hull
    const hull = A.hullGeo ?? A.hull;
    if (full || Math.abs(this.probeHull) - 1.5 * c.distanceTo(this.probeCam) < 2 * INSIDE_HYST * effEye) {
      this.probeCam.copy(c);
      this.probeHull = hull ? evalD(hull, c.x, c.y, c.z) : 1;
      this.probeEvals++;
    }
    // solids
    const need = 2 * CULL_MARGIN * effEye;
    const w = state.wallDist;
    const hint = w > 0 && w < 10 ? w - 1.5 * step : -Infinity;
    let lb = Infinity, exact = Infinity;
    for (const L of this.visibleIdx) {
      const id = LAYERS[L];
      if (!CULLABLE.includes(id)) continue;
      const layer = A.layers[id];
      const root = layer?.geo ?? layer?.root;
      if (!root) continue;
      const p = this.probeAt[L];
      let b = this.probeD[L] - 1.5 * c.distanceTo(p);
      if (full || (b < need && hint < need) || !Number.isFinite(b)) {
        b = this.probeD[L] = evalD(root, c.x, c.y, c.z);
        p.copy(c);
        this.probeEvals++;
        exact = Math.min(exact, b);
      }
      lb = Math.min(lb, b);
    }
    // the clearance query bounds all visible solids at once (unless an exact value contradicts it:
    // the camera was moved behind the flight model's back)
    if (hint > lb && hint <= exact) lb = hint;
    this.probeSolid = Number.isFinite(lb) ? lb : 1;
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

  /**
   * Diagnostics: LOD cracks in the current frame (crackProbe.ts), e.g. with MSAA output (the
   * temporal output would blend the two clear colours):
   * `app.lod.cracks(app.renderer, app.camera, (x, y, z) => app.runtime.free(x, y, z), { hide: [backdrop] })`.
   */
  cracks(
    renderer: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera, free: (x: number, y: number, z: number) => number, opts?: CrackOptions,
  ): CrackReport {
    return probeCracks(renderer, this.scene, camera, free, opts);
  }

  /** Diagnostics for A/B measurements in the console (`app.lod.debug()`). */
  debug(): Record<string, number | boolean> {
    return {
      theta: this.theta, target: this.target, inside: this.inside, outView: this.outView, estTris: this.estTris, estRaw: this.estRaw,
      culling: this.culling,
      hullD: this.probeHull, solidD: this.probeSolid, losTested: this.losTested, losHeld: this.losHeld,
      qActive: this.culler.active, qCandidates: this.culler.stats.candidates, qCulled: this.culler.stats.culled,
      qCulledTris: this.culler.stats.culledTris, qIssued: this.culler.stats.issued, qPending: this.culler.stats.pending,
      prefetching: this.prefetching, coarse: this.coarse, coarseShare: this.share, probeEvals: this.probeEvals, trimmed: this.trimmed,
      balanced: this.balanced,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.pool?.dispose();
    this.occSvc?.dispose();
    this.culler.dispose();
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

  /** Distance, view test and view-weighted screen error of a node (before line of sight / occlusion). */
  private viewError(n: LodNode): number {
    const c = this.cam, m = n.min, s = n.size;
    const dx = Math.max(m[0] - c.x, 0, c.x - m[0] - s);
    const dy = Math.max(m[1] - c.y, 0, c.y - m[1] - s);
    const dz = Math.max(m[2] - c.z, 0, c.z - m[2] - s);
    n.dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
    n.inView = this.nearView(n);
    let err = screenError(s / this.res, n.dist, this.view);
    if (!n.inView) err *= this.outView;
    else if (n.dist > FACE_NEAR && m[0] < FACE_BOX[3] && m[0] + s > FACE_BOX[0] && m[1] < FACE_BOX[4] && m[1] + s > FACE_BOX[1]
      && m[2] < FACE_BOX[5] && m[2] + s > FACE_BOX[2]) err *= 1 + (FACE_ERR - 1) * Math.min(1, (n.dist - FACE_NEAR) / FACE_FADE);
    return err;
  }

  /** Some visible layer of the node is not known to be empty and not held (unknown counts as live). */
  private liveLayer(n: LodNode, held: number): boolean {
    for (const L of this.visibleIdx) if (!(held & (1 << L)) && !n.slots[L].empty) return true;
    return false;
  }

  /**
   * Split without waiting for the node's own mesh (see SPEC_SPLIT): far too coarse, and in the line of
   * sight of a current panorama — without one (or out of sight), the node's own mesh first tells
   * which of its layers are empty or hidden, which keeps the speculation to the visible walls.
   */
  private speculate(n: LodNode, err: number): boolean {
    return err > SPEC_SPLIT * this.theta && n.los && !!this.sight && !!this.occ && this.tuning.los;
  }

  private visit(n: LodNode, held: number, losParent: boolean): void {
    let err = this.viewError(n);
    // line of sight: a node not reached by any straight free line from the camera is held coarse
    // (children of such a node are not reached either); only tested where it can change a decision
    let los = losParent;
    if (los && this.sight && this.occ && this.tuning.los && err > this.losMin) los = this.lineOfSight(n);
    n.los = los;
    if (!los) err *= this.tuning.losErr;
    // per-layer occlusion: a layer whose surface here is provably hidden is shown by this node
    // (held in the whole subtree); layers held by an ancestor are not needed here at all
    const f = this.frame;
    let childHeld = held, live = false, liveSurface = false;
    for (const L of this.visibleIdx) {
      const sl = n.slots[L];
      if (held & (1 << L)) { sl.held = f; continue; }
      if (sl.empty) continue;
      if (this.occ && this.layerHidden(n, sl, L)) { childHeld |= 1 << L; sl.hid = f; continue; }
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
      // merge when the error is well below the threshold (hysteresis) or nothing visible is in it —
      // not while prefetching a teleport (the old view stays as it is until the jump). (A node of a
      // speculative split may merge before its own mesh arrived: the nearest ancestor with a mesh
      // shows instead, see covered().)
      if (!this.prefetching && (this.allEmpty(n) || ((deepEnough || err < this.theta / MERGE_HYST) && this.canCollapse(n)))) this.collapse(n);
    } else if (!deepEnough && err > this.theta && (liveSurface || (live && this.speculate(n, err)))) {
      this.candidates.push(n);
    }
    this.collectNeeds(n, held);
    if (n.children) {
      let k = 0, leaves = true;
      for (const ch of n.children) {
        this.visit(ch, childHeld, los);
        if (ch.err > k) k = ch.err;
        if (ch.children) leaves = false;
      }
      n.kidErr = k;
      if (leaves && n.children && err <= this.theta) this.trimCand.push(n);
    } else {
      let t = this.tris(n, held);
      const w = this.triWeight(n, held);
      // prefetching: the old view's leaves that the target merges away count as merged
      const mt = this.theta / MERGE_HYST;
      if (this.prefetching && err > 0 && 2 * err < mt) t /= 4 ** Math.min(Math.floor(Math.log2(mt / err)), n.depth);
      this.estTris += t * w;
      this.estRaw += t;
      this.pushLeaf(n, err, t, w);
    }
  }

  /** Some straight free line from the camera reaches the node box (cached per panorama). */
  private lineOfSight(n: LodNode): boolean {
    // around the camera (and everything it moved past since the panorama was cast) always in sight
    if (n.dist <= this.losNear) return true;
    if (n.losVer !== this.sightVer) {
      const s = n.size;
      n.losVal = this.sight!.reaches(n.min, [n.min[0] + s, n.min[1] + s, n.min[2] + s], (LOS_GROW * s) / this.res);
      n.losVer = this.sightVer;
      this.losTested++;
    }
    if (!n.losVal) this.losHeld++;
    return n.losVal;
  }

  /** The surface of this layer chunk lies deep below the hull and far from every visible cavity. */
  private layerHidden(n: LodNode, s: Slot, L: number): boolean {
    const ch = s.chunk;
    if (!ch || !ch.occ) return false;
    // (memo: the answer depends on the chunk and the occlusion set only — a new set is a new object)
    const occ = this.occ!;
    if (s.hidOcc === occ && s.hidChunk === ch) return s.hidVal;
    s.hidOcc = occ;
    s.hidChunk = ch;
    return (s.hidVal = this.layerHiddenNow(n, ch, L, occ));
  }

  private layerHiddenNow(n: LodNode, ch: ChunkMesh, L: number, occ: OccSet): boolean {
    const st = ch.occ!, m = OCC_CELLS * (n.size / ch.res);
    if (occ.hull && !(st[0] < -m)) return false;
    for (const i of occ.systems) if (!(st[1 + i] > m)) return false;
    // the vertex distances cannot see a cavity the chunk's cells do not resolve (a narrow lumen deep
    // inside a coarse chunk, e.g. the anterior horn of a lateral ventricle in a 12.5 cm node: its
    // walls have no vertices there, the layer would be held coarse and the horn never appear)
    for (const i of occ.systems) if (this.lumenWallIn(n, L, i, m)) return false;
    return true;
  }

  /**
   * Layer L may have a wall of lumen system i in the node box that the chunk does not resolve: the
   * box centre, projected onto the lumen surface (Newton steps), lands in the box (grown by m) where
   * the layer's surface is within m. Static per node, layer and system (evaluated once; the vertex
   * test above decides whenever the lumen is resolved, this only adds the unresolved case).
   */
  private lumenWallIn(n: LodNode, L: number, i: number, m: number): boolean {
    const A = this.anatomy, sys = A.lumenSystems;
    const r = (n.lumenNear ??= new Uint8Array(sys.length * NL));
    const k = i * NL + L;
    if (!r[k]) {
      r[k] = 2;
      const s = n.size, h = s / 2, lumen = sys[i].root;
      let x = n.min[0] + h, y = n.min[1] + h, z = n.min[2] + h;
      let d = evalD(lumen, x, y, z);
      // (a quarter of the box as slack for the approximate ellipsoid distances)
      if (d < 0.8660254 * s + m + 0.25 * s) {
        const eps = Math.max(1e-5, 0.05 * m);
        for (let it = 0; it < 6 && Math.abs(d) > eps; it++) {
          const g = gradient(lumen, x, y, z, Math.min(1e-4, eps));
          x -= d * g[0]; y -= d * g[1]; z -= d * g[2];
          d = evalD(lumen, x, y, z);
        }
        const g = m + eps;
        const inBox = x > n.min[0] - g && x < n.min[0] + s + g && y > n.min[1] - g && y < n.min[1] + s + g && z > n.min[2] - g && z < n.min[2] + s + g;
        const layer = A.layers[LAYERS[L]];
        const root = layer?.geo ?? layer?.root;
        if (inBox && root && evalD(root, x, y, z) < m) r[k] = 1;
      }
    }
    return r[k] === 1;
  }

  /**
   * Budget weight of a node's triangles: hidden ones (outside the view / out of sight) weigh less; so
   * do the chunks the occlusion queries culled last frame (behind the drawn depth: they cost memory,
   * not fill — e.g. the bronchial walls inside the opaque lungs in X-ray, the far wall behind the
   * papillary muscles), which leaves the budget to what is seen. Only the budget: the split / merge
   * errors do not depend on it (no oscillation between a coarse chunk that shows and fine ones that
   * do not).
   */
  private triWeight(n: LodNode, held: number): number {
    const h = this.tuning.hiddenTriW;
    if (!(n.inView && n.los)) return h;
    let t = 0, tw = 0;
    const prev = this.frame - 1;
    for (const L of this.visibleIdx) {
      const s = n.slots[L];
      if (s.empty || held & (1 << L) || s.hid === this.frame || !s.chunk) continue;
      const x = s.chunk.triangles;
      t += x;
      tw += s.sel === prev && !s.chunk.mesh.visible ? h * x : x;
    }
    return t > 0 ? tw / t : 1;
  }

  private pushLeaf(n: LodNode, err: number, tris: number, w: number): void {
    if (this.leafN === this.leafErr.length) {
      const grow = (a: Float64Array): Float64Array => { const b = new Float64Array(a.length * 2); b.set(a); return b; };
      this.leafErr = grow(this.leafErr);
      this.leafTris = grow(this.leafTris);
      this.leafDepth = grow(this.leafDepth);
      this.leafW = grow(this.leafW);
      this.leafMin = grow(this.leafMin);
      this.leafSize = grow(this.leafSize);
    }
    const i = this.leafN++;
    this.leafErr[i] = err;
    this.leafTris[i] = tris;
    this.leafDepth[i] = n.depth;
    this.leafW[i] = w;
    this.leafMin[3 * i] = n.min[0];
    this.leafMin[3 * i + 1] = n.min[1];
    this.leafMin[3 * i + 2] = n.min[2];
    this.leafSize[i] = n.size;
  }

  /** Split candidates by decreasing error while the estimated triangle count stays within budget. */
  private refine(): void {
    // the balance deferred during a teleport arrival (see balance) catches up once the view is shown
    const arriving = this.arriving();
    if (this.unbalanced && !arriving) {
      this.unbalanced = false;
      this.rebalance();
    }
    const cand = this.candidates;
    if (!cand.length) return;
    cand.sort((a, b) => b.err - a.err);
    const budget = this.quality.triBudget, maxDepth = this.quality.maxDepth;
    for (let i = 0; i < cand.length; i++) {
      const n = cand[i];
      if (n.err <= this.theta) break;
      const t = this.tris(n, n.held), w = this.triWeight(n, n.held);
      // children ≈ 4× the parent's triangles; a node with no estimate yet is always allowed
      if ((this.estTris + 3 * t * w > budget || this.estRaw + 3 * t > this.tuning.hardBudget * budget) && t > 0) continue;
      if (!n.alive || n.children) continue; // (split already by a neighbour's balance)
      this.estTris += 3 * t * w;
      this.estRaw += 3 * t;
      if (arriving) this.unbalanced = true;
      else this.balance(n);
      this.splitNow(n);
      for (const ch of n.children!) {
        // still far too coarse: split now as well (speculative, see SPEC_SPLIT); children are never
        // coarser than their parent, so the list stays sorted after i
        if (ch.depth < maxDepth && this.speculate(ch, ch.err) && this.liveLayer(ch, n.childHeld)) {
          let k = cand.length;
          cand.push(ch);
          while (k > i + 1 && cand[k - 1].err < ch.err) { cand[k] = cand[k - 1]; k--; }
          cand[k] = ch;
        }
      }
    }
  }

  /** Split a leaf and give its children their provisional error, view, sight and requests. */
  private splitNow(n: LodNode): void {
    this.split(n);
    n.kidErr = 0;
    for (const ch of n.children!) {
      // provisional error, view and sight until the next visit
      const e = this.viewError(ch);
      ch.los = n.los && (!this.sight || !this.occ || !this.tuning.los || e <= this.losMin || this.lineOfSight(ch));
      ch.err = ch.los ? e : e * this.tuning.losErr;
      if (ch.err > n.kidErr) n.kidErr = ch.err;
      ch.held = ch.childHeld = n.childHeld;
      this.collectNeeds(ch, n.childHeld);
    }
  }

  // ───────────────────────── 2:1 balance ─────────────────────────
  //
  // Neighbouring nodes differ by at most one level, in the octree and in what is shown: a seam between
  // a chunk and one two or more levels coarser opened into a crack during fast flight (the coarse
  // chunk's surface — thickened walls, smoothed folds — lies off the fine one by up to two of its
  // cells, more than the skirts' one-cell overlap covers). The tree is kept balanced (a split first
  // splits the coarser neighbours, a merge waits while a neighbour has children of its children next
  // to the node), and the display follows (balancedDown): a node's children replace it only where
  // every visible neighbour is shown at least at its depth — while a neighbour's meshes are still
  // missing, the finer side waits one level coarser (no pop: it only delays a refinement; the missing
  // neighbour families are requested first). Behind the black screen of a teleport arrival neither
  // waits: the splits of the arrival are balanced once the view is shown (rebalance) and the display
  // keeps what it shows (the view is complete as soon as without the balance; the neighbours follow
  // right after).

  /** The node at n's depth across offset (dx, dy, dz), or the deepest existing node containing that
   *  position; null outside the grid. */
  private across(n: LodNode, dx: number, dy: number, dz: number): LodNode | null {
    let d = n.depth, x = n.ix + dx, y = n.iy + dy, z = n.iz + dz;
    if (x < 0 || y < 0 || z < 0 || x >= this.dims[0] << d || y >= this.dims[1] << d || z >= this.dims[2] << d) return null;
    for (;;) {
      const m = this.nodes.get(((d * K + x) * K + y) * K + z);
      if (m) return m;
      if (d === 0) return null;
      d--; x >>= 1; y >>= 1; z >>= 1;
    }
  }

  /** Before n splits: every neighbour region exists at n's depth (coarser leaves are split first). */
  private balance(n: LodNode): void {
    const maxDepth = this.quality.maxDepth;
    for (let o = 0; o < 27; o++) {
      if (o === 13) continue;
      const dx = (o % 3) - 1, dy = (((o / 3) | 0) % 3) - 1, dz = ((o / 9) | 0) - 1;
      for (let m = this.across(n, dx, dy, dz); m && m.depth < n.depth && !m.children && m.depth < maxDepth; m = this.across(n, dx, dy, dz)) {
        this.balance(m);
        const t = this.tris(m, m.held), w = this.triWeight(m, m.held);
        this.estTris += 3 * t * w;
        this.estRaw += 3 * t;
        this.splitNow(m);
        this.balanced++;
      }
    }
  }

  /**
   * After a teleport arrival: every split node gets the neighbours a balanced split gives it (the
   * arrival refines the target's view only — balancing it on the way meshed the neighbour families
   * too, heavy coarse chunks in the abdomen, and held the view black up to the 1.5 s cap).
   */
  private rebalance(): void {
    const inner: LodNode[] = [];
    for (const n of this.nodes.values()) if (n.children && n.alive) inner.push(n);
    // coarse first: a balance split of a coarse node makes the finer ones' neighbours exist
    inner.sort((a, b) => a.depth - b.depth);
    for (const n of inner) if (n.alive && n.children) this.balance(n);
  }

  /** n may merge: no neighbour has grandchildren next to it (they would sit two levels finer). */
  private canCollapse(n: LodNode): boolean {
    const d = n.depth;
    for (let o = 0; o < 27; o++) {
      if (o === 13) continue;
      const dx = (o % 3) - 1, dy = (((o / 3) | 0) % 3) - 1, dz = ((o / 9) | 0) - 1;
      const x = n.ix + dx, y = n.iy + dy, z = n.iz + dz;
      if (x < 0 || y < 0 || z < 0) continue;
      const m = this.nodes.get(((d * K + x) * K + y) * K + z);
      if (!m?.children) continue;
      for (let c = 0; c < 8; c++) {
        // children of m facing n: on the side of n along every axis it is offset on
        const cx = c & 1, cy = (c >> 1) & 1, cz = (c >> 2) & 1;
        if ((dx > 0 && cx) || (dx < 0 && !cx) || (dy > 0 && cy) || (dy < 0 && !cy) || (dz > 0 && cz) || (dz < 0 && !cz)) continue;
        if (m.children[c].children) return false;
      }
    }
    return true;
  }

  /**
   * Display balance: may n's children show layer L instead of n? Yes unless a neighbour region in
   * view and in sight that shows L is shown coarser than n (not reached by the display walk this
   * frame or the last — the walk visits the octree depth-first, so some neighbours are decided
   * later). Without a result of its own n cannot stay (no holes): its children show.
   * The node that shows the neighbour's region instead (its nearest ancestor reached by the walk) is
   * marked: completing its children's cover releases n, so schedule() requests them first — with the
   * urgency of n's own rays.
   * Two exceptions keep the children: n showed them last frame already (the balance only holds back
   * refinements, it never takes one back: no popping; its blockers are marked all the same, so the
   * neighbours follow first), and a teleport arrival behind the black screen (see arriving(): the
   * neighbour families of the deep target are heavy coarse chunks — waiting for them held the view
   * black up to the 1.5 s cap; they come after the view, see rayPass).
   */
  private balancedDown(n: LodNode, L: number): boolean {
    if (!n.inView || !n.los || !hasResult(n.slots[L]) || this.arriving()) return true;
    const f = this.frame, d = n.depth;
    const free = n.slots[L].dn >= f - 1;
    const nb = this.neighbours(n);
    for (let k = 0; k < 26; k++) {
      const m = nb[k];
      if (!m || !m.inView || !m.los) continue;
      const s = m.slots[L];
      if (s.empty || s.hid === f || s.held === f) continue;
      if (m.depth < d) {
        if (!free) return false;
        continue;
      }
      if (s.rch < f - 1) {
        let a = m.up;
        while (a && a.slots[L].rch < f - 1) a = a.up;
        if (a) {
          const r = n.rayFrame >= f - 1 ? n.rays : 0;
          if (a.blkFrame !== f) { a.blkFrame = f; a.blkRays = r; } else if (r > a.blkRays) a.blkRays = r;
        }
        if (!free) return false;
      }
    }
    return true;
  }

  /** The 26 neighbour regions of n (see across), memoised until the octree changes: one lookup per
   *  node for all layers and frames. */
  private neighbours(n: LodNode): (LodNode | null)[] {
    if (n.nbTopo === this.topo && n.nb) return n.nb;
    const nb = (n.nb ??= new Array<LodNode | null>(26));
    for (let k = 0; k < 26; k++) nb[k] = this.across(n, DIRS[3 * k], DIRS[3 * k + 1], DIRS[3 * k + 2]);
    n.nbTopo = this.topo;
    return nb;
  }

  /** A teleport arrival is under way: from prefetch() until arrivalProgress() reports 1 (bounded). */
  private arriving(): boolean {
    return this.lead !== null || now() < this.arriveUntil;
  }

  /**
   * Over budget although θ fits it: the budget prediction assumes that a leaf merges once its error
   * is below θ / MERGE_HYST / 2, but the parent (nearer the camera than its children) often has an
   * error above θ / MERGE_HYST — the tree stays in the hysteresis band (after a teleport out of a
   * close-up the finer tree stayed, 25 % over the budget). Merge the families with the smallest
   * errors (≤ θ: they do not split again) until the estimate fits; refine() never splits past the
   * budget, so the two do not alternate.
   */
  private trim(): void {
    const q = this.quality, budget = TRIM_OVER * q.triBudget, hard = TRIM_OVER * this.tuning.hardBudget * q.triBudget;
    if (this.prefetching || (this.estTris <= budget && this.estRaw <= hard) || !this.trimCand.length) return;
    const cand = this.trimCand.sort((a, b) => a.err - b.err);
    for (const n of cand) {
      if (this.estTris <= q.triBudget && this.estRaw <= this.tuning.hardBudget * q.triBudget) break;
      if (!n.children || !n.alive || !this.canCollapse(n)) continue;
      let t = 0, tw = 0;
      for (const ch of n.children) {
        const x = this.tris(ch, n.childHeld);
        t += x;
        tw += x * this.triWeight(ch, n.childHeld);
      }
      const own = this.tris(n, n.held), ownW = own * this.triWeight(n, n.held);
      if (tw <= ownW) continue;
      this.collapse(n);
      this.estTris += ownW - tw;
      this.estRaw += own - t;
      this.trimmed++;
    }
  }

  /**
   * Raise θ when the octree refined to the target error would not fit the triangle budget: the
   * smallest fitting θ (budgetThreshold's answer, to THETA_TOL octaves), searched from last frame's θ —
   * it rises at once (respect the budget) and falls gently (≤ 7 % per frame: no oscillation after a
   * merge wave), so the search only needs the bracket around it (≈ 10 budget passes instead of 18).
   */
  private updateTheta(): void {
    const q = this.quality;
    const c = this.camArr;
    c[0] = this.cam.x; c[1] = this.cam.y; c[2] = this.cam.z;
    const fits = budgetFits(this.leafErr, this.leafTris, this.leafDepth, this.leafN, q.triBudget, q.maxDepth,
      MERGE_HYST, this.leafW, this.tuning.hardBudget * q.triBudget,
      { min: this.leafMin, size: this.leafSize, cam: c, view: this.view, res: this.res });
    const target = this.target, prev = this.theta, max = target * MAX_RELAX, fall = prev * 0.93;
    let want: number;
    if (fits(target)) want = target;
    else if (fall > target && fall < max && fits(fall)) want = fall; // (the answer is ≤ fall: fall gently)
    else {
      // bracket [lo, hi] in octaves: lo does not fit, hi fits (or is the cap)
      let lo = Math.log2(Math.max(target, fall < max ? fall : target)), hi = Math.log2(max);
      if (prev > 2 ** lo && prev < max) {
        if (fits(prev)) hi = Math.log2(prev);
        else lo = Math.log2(prev);
      }
      if (hi === Math.log2(max) && !fits(max)) want = max;
      else {
        while (hi - lo > THETA_TOL) {
          const mid = (lo + hi) / 2;
          if (fits(2 ** mid)) hi = mid;
          else lo = mid;
        }
        want = 2 ** hi;
      }
    }
    this.theta = want >= prev ? want : Math.max(want, fall);
  }

  /** Triangles of a node over the visible, not held layers (estimate while results are missing). */
  private tris(n: LodNode, held: number): number {
    let t = 0;
    for (const L of this.visibleIdx) {
      const s = n.slots[L];
      if (s.empty || held & (1 << L) || s.hid === this.frame) continue;
      if (s.chunk) t += this.chunkTris(s.chunk, L, n.depth);
      else if (s.res === 0) t += s.est;
    }
    return t;
  }

  /** Core triangles of a chunk at the current resolution (scaled for a stale-resolution chunk). */
  private chunkTris(c: ChunkMesh, L: number, d: number): number {
    const r = this.resOf(L, d) / c.res;
    return c.coreTriangles(this.drawInterior) * r * r;
  }

  /** The node box, grown by half its size, intersects the view frustum. */
  private nearView(n: LodNode): boolean {
    // (Frustum.intersectsBox inlined: per plane the box corner farthest along its normal)
    const g = n.size * 0.5, m = n.min, e = n.size + g, P = this.frustum.planes;
    const x0 = m[0] - g, y0 = m[1] - g, z0 = m[2] - g, x1 = m[0] + e, y1 = m[1] + e, z1 = m[2] + e;
    for (let i = 0; i < 6; i++) {
      const p = P[i], q = p.normal;
      if (q.x * (q.x > 0 ? x1 : x0) + q.y * (q.y > 0 ? y1 : y0) + q.z * (q.z > 0 ? z1 : z0) + p.constant < 0) return false;
    }
    return true;
  }

  /** Every visible layer is known to be empty here (unknown counts as non-empty). */
  private allEmpty(n: LodNode): boolean {
    for (const L of this.visibleIdx) if (!n.slots[L].empty) return false;
    return true;
  }

  private split(n: LodNode): void {
    this.mutations++;
    this.topo++;
    const kids: LodNode[] = [];
    for (let oz = 0; oz < 2; oz++)
      for (let oy = 0; oy < 2; oy++)
        for (let ox = 0; ox < 2; ox++) {
          const c = this.makeNode(n.depth + 1, n.ix * 2 + ox, n.iy * 2 + oy, n.iz * 2 + oz);
          c.up = n;
          for (let L = 0; L < NL; L++) {
            const ps = n.slots[L];
            if (ps.empty) {
              c.slots[L].empty = true;
              c.slots[L].res = ps.res;
            } else {
              // a surface split in 8 at twice the resolution: ≈ 4× the triangles in all, ½ per child
              c.slots[L].est = (ps.chunk ? this.chunkTris(ps.chunk, L, n.depth) : ps.est) / 2;
              this.adoptCached(c, L, true);
            }
          }
          kids.push(c);
        }
    n.children = kids;
  }

  private collapse(n: LodNode): void {
    if (!n.children) return;
    this.mutations++;
    this.topo++;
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
    n.nb = null; // (no chains of dead nodes through the neighbour memos)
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
    if (!(e.empty || e.res === this.resOf(L, n.depth) || (anyRes && !hasResult(s)))) return false;
    this.cache.take(key);
    this.assign(n, L, e.res, e.empty, e.chunk);
    return true;
  }

  private assign(n: LodNode, L: number, res: number, empty: boolean, chunk: ChunkMesh | null): void {
    this.mutations++;
    const s = n.slots[L];
    if (empty) {
      chunk?.dispose();
      this.setEmpty(n, L, res);
      return;
    }
    const want = this.resOf(L, n.depth);
    if (res !== want && s.res === want && !s.empty) {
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
    this.mutations++;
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
      this.sight = null;
      this.occFrame = -100;
      return;
    }
    if (!cav.ready) {
      // openings / portals are searched in the occlusion worker (in small slices here without one);
      // no culling until they are known
      if (!this.occSvc || this.occSvc.inline) cav.prepare(performance.now() + PREPARE_MS);
      this.occ = null;
      this.sight = null;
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
    const step = Math.min(Math.max(0.25 * eff, 2e-5), 4e-4);
    if (evalD(A.hullGeo ?? A.hull, c[0], c[1], c[2]) > 0) {
      const open = cav.openSystems();
      this.occ = { systems: open, hull: true };
      // outside: lines of sight through the air and into the lumens open to it
      this.updateSight(c, open, true, eff, step);
      return;
    }
    const own: number[] = [];
    A.lumenSystems.forEach((s, i) => { if (evalD(s.root, c[0], c[1], c[2]) < 0) own.push(i); });
    if (!own.length) {
      // in the body cavity between organs, or inside a solid: everything may be visible
      this.occ = null;
      this.sight = null;
      return;
    }
    const v = cav.fromLumen(c, own, step, Math.max(4 * eff, 0.01));
    const systems = v.outside ? [...new Set([...v.systems, ...cav.openSystems()])] : v.systems;
    this.occ = { systems, hull: v.outside };
    this.updateSight(c, own, v.outside, eff, step);
  }

  /**
   * Line of sight inside a lumen: keep the panorama of the camera's cavity current (cast in the
   * occlusion worker after a move of LOS_MOVE observer sizes; the newest answer is used while the
   * camera stays within LOS_VALID sizes of its origin, and nodes within the distance moved since are
   * always in sight).
   */
  private updateSight(c: V3, own: number[], outside: boolean, eff: number, step: number): void {
    const comps = [...new Set(own.map((i) => this.cavComp[i]))].sort((a, b) => a - b);
    const key = `${comps.join(',')}${outside ? '+out' : ''}`;
    const svc = this.occSvc;
    if (svc && (key !== this.losReqKey || this.cam.distanceTo(this.losReqCam) > LOS_MOVE * eff)) {
      this.losReqKey = key;
      this.losReqCam.copy(this.cam);
      svc.requestPano({
        id: ++this.losReqId, c, comps, outside, R: svc.inline ? LOS_RES_INLINE : LOS_RES, step, tol: 0.75 * step, maxT: LOS_MAX_T,
      });
    }
    const sm = this.sight;
    if (!sm) return;
    const moved = Math.hypot(c[0] - sm.c[0], c[1] - sm.c[1], c[2] - sm.c[2]);
    if (this.sightKey !== key || moved > LOS_VALID * eff) {
      this.sight = null;
      return;
    }
    this.losNear = 2 * moved + 2 * eff;
  }

  private onPano(r: OccPanoResult): void {
    if (this.disposed) return;
    const eff = this.view.eps / EPS_SCALE;
    const step = Math.min(Math.max(0.25 * eff, 2e-5), 4e-4);
    this.losPanoMs = r.ms;
    this.sight = new SightMap(r.c, r.R, r.hits, 2 * step);
    this.sightKey = `${r.comps.join(',')}${r.outside ? '+out' : ''}`;
    this.sightVer++;
    const moved = this.cam.distanceTo(new THREE.Vector3(r.c[0], r.c[1], r.c[2]));
    this.losNear = 2 * moved + 2 * eff;
    // the next update() re-evaluates validity against the current camera
    this.occFrame = -100;
  }

  // ───────────────────────── display ─────────────────────────

  /** All children (recursively) can stand in for this node in layer L. */
  private covered(n: LodNode, L: number): boolean {
    const s = n.slots[L];
    if (s.covFrame === this.frame) return s.covVal;
    let ok = !!n.children;
    if (n.children)
      for (const c of n.children) {
        // (while prefetching, the display ignores the lead's occlusion: see prefetch)
        if (c.slots[L].held === this.frame && !this.prefetching) { ok = false; break; }
        if (hasResult(c.slots[L])) continue;
        if (c.children && this.covered(c, L)) continue;
        ok = false;
        break;
      }
    s.covFrame = this.frame;
    s.covVal = ok;
    return ok;
  }

  /**
   * Choose what shows each layer in `mask` (bit L = layer L) in the subtree of n: the layers whose
   * children cover n go down, the others are shown here. One walk for all layers.
   */
  private selectRec(n: LodNode, mask: number, out: ChunkMesh[]): void {
    let down = 0;
    const f = this.frame, ch = n.children;
    for (let L = 0; L < NL; L++) {
      const b = 1 << L;
      if (!(mask & b)) continue;
      const s = n.slots[L];
      s.rch = f;
      if (ch && this.covered(n, L) && this.balancedDown(n, L)) { down |= b; s.dn = f; continue; }
      // a hidden surface is not drawn at all (it is behind the skin / the walls of the camera's cavity;
      // while prefetching, hidden from the lead pose, not from the camera: drawn)
      if (!hasResult(s) || (s.hid === f && !this.prefetching)) continue;
      s.sel = f;
      this.selHash = (Math.imul(this.selHash, 31) + ((n.key % 1000000007) | 0) + L * 7 + s.res) | 0;
      if (s.chunk) {
        out.push(s.chunk);
        this.shownNodes.push(n);
        this.shownLayers.push(L);
      }
    }
    if (down) for (const c of ch!) this.selectRec(c, down, out);
  }

  private select(): void {
    // (two lists alternate: the previous frame's is needed below to take what left the scene out)
    const out = this.shownSpare;
    out.length = 0;
    this.shownNodes.length = 0;
    this.shownLayers.length = 0;
    this.selHash = 17;
    let mask = 0;
    for (const L of this.visibleIdx) mask |= 1 << L;
    for (const t of this.tops) this.selectRec(t, mask, out);
    const f = this.frame;
    // arrival: shown chunks in view and in sight that are much coarser than wanted
    const lim = READY_ERR * this.theta, maxDepth = this.quality.maxDepth;
    let coarse = 0;
    for (let i = 0; i < out.length; i++) {
      const c = out[i], n = this.shownNodes[i];
      // (a split node whose children are out of sight — reached only within the margin of its own
      // box — is not waiting for anything visible)
      // (and only nodes that cover a noticeable part of the screen: ≥ READY_PX across)
      if (n.inView && n.los && n.err > lim && n.depth < maxDepth && (!n.children || n.kidErr > this.theta) &&
        screenError(n.size, n.dist, this.view) >= READY_PX) coarse++;
      c.shownFrame = f;
      const mat = this.materials.layers[c.layer];
      if (c.mesh.material !== mat) c.mesh.material = mat;
      if (!c.inScene) {
        this.group.add(c.mesh);
        c.inScene = true;
      }
      // hidden behind the depth drawn last frames (hardware occlusion queries): kept, not drawn.
      // A node well outside the view (its box grown by half its size misses the frustum) holds no
      // chunk in it: frustum-culled by three.js, no query (the LOD frustum is the camera's unless
      // prefetching)
      c.mesh.visible = !this.prefetching && !n.inView ? this.culler.outside(c) : this.culler.test(c, this.eyeFrustum, n.size / c.res);
    }
    this.coarse = coarse;
    this.coarsePeak = Math.max(this.coarsePeak, coarse);
    this.culler.endFrame();
    // chunks no longer shown leave the scene (many at once: one pass over the group's children)
    let gone = 0;
    for (const c of this.shown) if (c.shownFrame !== f && c.inScene) gone++;
    if (gone > 8) {
      const rm = new Set<THREE.Object3D>();
      for (const c of this.shown)
        if (c.shownFrame !== f && c.inScene) {
          rm.add(c.mesh);
          c.inScene = false;
        }
      const kids = this.group.children;
      let w = 0;
      for (let i = 0; i < kids.length; i++) {
        const o = kids[i];
        if (rm.has(o)) { o.parent = null; continue; }
        kids[w++] = o;
      }
      kids.length = w;
    } else if (gone) {
      for (const c of this.shown)
        if (c.shownFrame !== f && c.inScene) {
          this.group.remove(c.mesh);
          c.inScene = false;
        }
    }
    this.shownSpare = this.shown;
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
      const t = noSkirts(LAYERS[L], this.materials.layers[LAYERS[L]]);
      if (t !== this.noSkirts[L]) {
        this.noSkirts[L] = t;
        this.skirtsDirty = true;
      }
    }
    if (!this.skirtsDirty) return;
    this.skirtsDirty = false;
    for (let i = 0; i < this.shown.length; i++) {
      const n = this.shownNodes[i], L = this.shownLayers[i];
      let mask = 0;
      if (!this.noSkirts[L]) {
        let diff = 0;
        for (let o = 1; o < 8; o++) if (!this.seamless(n, o & 1, (o >> 1) & 1, (o >> 2) & 1, L)) diff |= 1 << o;
        mask = CLASSES_FOR_DIFF[diff];
      }
      this.shown[i].setClasses(mask, this.drawInterior);
    }
  }

  // ───────────────────────── requests ─────────────────────────

  private collectNeeds(n: LodNode, held: number): void {
    let layers: number[] | null = null;
    let missing = false;
    for (const L of this.visibleIdx) {
      const s = n.slots[L];
      const r = this.resOf(L, n.depth);
      if (s.empty || s.res === r || held & (1 << L)) continue;
      if (s.pending && s.pendingRes === r) continue;
      if (this.adoptCached(n, L, false)) continue;
      (layers ??= []).push(L);
      if (s.res === 0) missing = true;
    }
    if (!layers) return;
    // holes (nothing on screen) < refinement < stale resolution; in view and large error first. An
    // inner node of a speculative split whose children already have results is needed only to merge
    // back later: after the refinement.
    let base = missing ? (n.depth === 0 ? 0 : 1000) : 3000;
    if (missing && n.depth > 0 && n.children && this.childrenHaveResults(n, layers)) base = 2500;
    // a missing node completes its parent's cover: it is as urgent as the most urgent sibling (the
    // whole family replaces the parent at once; last frame's errors)
    const up = missing ? n.up : null;
    const sib = up && up.kidErr > n.err && !n.hiddenNow;
    const e = Math.max(sib ? up!.kidErr : n.err, 1e-3);
    const score = base + (n.inView || sib ? 0 : 500) + (n.hiddenNow ? 300 : 0) +
      Math.min(Math.max(200 - 25 * Math.log2(e), 0), 400) + n.depth * 0.5;
    this.needs.push({ node: n, layers, score });
  }

  /** Every child has a result (or children of its own) in each of `layers`. */
  private childrenHaveResults(n: LodNode, layers: number[]): boolean {
    for (const c of n.children!) {
      if (c.children) continue;
      for (const L of layers) if (!hasResult(c.slots[L])) return false;
    }
    return true;
  }

  private schedule(): void {
    const needs = this.needs;
    // the walls in view: the missing children of a node that shows them coarse while split come
    // first, by the rays they cover (the family replaces its parent on screen as soon as it is done;
    // nothing to order without needs — arrivalProgress runs the pass itself when asked)
    if (needs.length && this.shareFrame !== this.frame) this.rayPass(READY_ERR, true);
    const f = this.frame;
    for (const nd of needs) {
      const up = nd.node.up;
      if (!up || (up.rayFrame !== f && up.blkFrame !== f)) continue;
      if (!nd.node.slots.some((s, L) => this.visible[L] && s.res === 0 && !s.empty)) continue;
      // (a family the display balance waits for: as urgent as the rays it holds back)
      const rays = Math.max(up.rayFrame === f ? up.rays : 0, up.blkFrame === f ? up.blkRays : 0);
      nd.score = Math.min(nd.score, RAY_SCORE - Math.min(rays, RAY_SCORE - 1));
    }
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
        const s = n.slots[L], r = this.resOf(L, n.depth);
        return this.visible[L] && !s.empty && s.res !== r && !(s.pending && s.pendingRes === r);
      });
      if (!layers.length) continue;
      nd.layers = layers;
      // heavy coarse chunk: one request per layer, on as many workers as are free; otherwise one
      // request per resolution (thin layers in X-ray). Layers not dispatched stay in the backlog.
      let groups: number[][] | null = null;
      if (layers.length > 1 && n.depth <= SPLIT_LAYERS_DEPTH) groups = layers.map((L) => [L]);
      else if (layers.some((L) => this.resOf(L, n.depth) !== this.resOf(layers[0], n.depth))) {
        const by = new Map<number, number[]>();
        for (const L of layers) {
          const r = this.resOf(L, n.depth);
          const g = by.get(r);
          if (g) g.push(L); else by.set(r, [L]);
        }
        groups = [...by.values()];
      }
      if (groups) {
        for (const g of groups) {
          if (pool.free <= 0) { this.backlogPos--; break; }
          this.dispatch({ node: n, layers: g, score: nd.score }, pool);
        }
        continue;
      }
      this.dispatch(nd, pool);
    }
  }

  private dispatch(nd: Need, pool: WorkerPool): void {
    const n = nd.node, id = this.nextId++;
    // (all layers of a request have one resolution: pump splits the others)
    const res = this.resOf(nd.layers[0], n.depth);
    const req: MeshRequest = {
      type: 'mesh', id, min: n.min, size: n.size, res, layers: nd.layers.map((L) => LAYERS[L]),
    };
    if (!pool.submit(req)) return;
    this.requests.set(id, { node: n, res, layers: nd.layers });
    for (const L of nd.layers) {
      n.slots[L].pending = id;
      n.slots[L].pendingRes = res;
    }
  }

  /** Turn worker results into meshes (per-frame budget); returns how many requests were answered. */
  private processResults(): number {
    const t0 = performance.now();
    let bytes = 0, i = 0, answered = 0;
    const q = this.results;
    for (; i < q.length; i++) {
      if (bytes > UPLOAD_BYTES || performance.now() - t0 > UPLOAD_MS) break;
      const r = q[i];
      const req = this.requests.get(r.id);
      if (!req) continue;
      this.requests.delete(r.id);
      answered++;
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
    return answered + (q.length ? 1 : 0);
  }

  private checkReady(): void {
    if (this.readyDone) return;
    for (const t of this.tops) for (const L of this.visibleIdx) if (!hasResult(t.slots[L])) return;
    this.readyDone = true;
    this.resolveReady();
  }
}
