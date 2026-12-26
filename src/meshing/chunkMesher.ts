/**
 * Chunk mesher: compiled SDF layer + cubic node box → triangle mesh with tissue attributes.
 * Pure TypeScript (no DOM / three.js): runs in the mesher Web Workers and in Node tests.
 *
 * Pipeline per layer (docs/ARCHITECTURE.md §5.1):
 *  1. Cull the layer tree for the node box + apron (cull.ts: interval bounds + exact dominance +
 *     margin pruning — the mesher's stronger version of sdf/prune) → EMPTY / FULL ⇒ empty chunk.
 *  2. Distance grid of (res+3)³ samples (1-cell apron on every side), evaluated in adaptively culled
 *     sub-blocks: every block gets its own reduced tree, so a sample only pays for the primitives
 *     near it. Blocks that cull to EMPTY / FULL are filled with ±margin (provably beyond it).
 *  3. Emptiness: min |d| over the grid > 0.87·cell·1.5 ⇒ no surface in the box (children not needed).
 *  4. Naive Surface Nets (surfaceNets.ts) on the sign of the grid.
 *  5. Vertex refinement: one Newton step towards the zero set, with d and ∇d from the plane fitted
 *     through 4 tetrahedral taps (eps = 0.3·cell; exact for linear fields even when float32 rounding
 *     perturbs the tap positions). Vertices are processed in groups of VGROUP³ cells whose trees are
 *     culled from 8³-cell super-group trees, culled in turn from the chunk tree.
 *  6. Normal = that normalised SDF gradient (the gradient of a distance field is constant along the
 *     normal ray, so it equals the gradient at the refined vertex).
 *  7. BatchEvaluator.mat at the final vertices → colour + roughness/wetness/bump + pattern id, and the
 *     muscle-fibre record of the winning leaf (aFiber; sdf/fiber.ts, from the same pass). Where a fleshy and a
 *     tendinous tissue meet, colour and material fade into each other over SOFT_WIDTH (softBorders()).
 *  8. Hull depth per vertex (`depth`, the aDepth attribute): signed distance to the body hull, exact
 *     within ±DEPTH_CAP — the hull culled with that margin per chunk, then per vertex block (a block
 *     that culls to EMPTY / FULL gets ±DEPTH_CAP without evaluation). Then the opening attribute
 *     (`open`, aOpen): 2 + clamp(n · ĝ, −1, 1), ĝ = the unit hull gradient (outwards) from three
 *     extra taps OPEN_EPS away (plane fit with the depth sample), n = the vertex normal — only for
 *     the vertices the renderer can use it on (within the cap, below the skin, of exposed faces; see
 *     OPEN_SURFACE); exactly 2 elsewhere or where the gradient is degenerate.
 *  9. Optional occlusion statistics (`occFields`): the hull maximum (taken from the depths when
 *     field 0 is the hull) and the minimum distance to each lumen system over the vertices, for the
 *     LOD manager's per-layer occlusion test.
 * 10. Optional exposure (`exposure`): a vertex is INTERIOR when it lies more than EXPOSE_CELLS cells
 *     (at least EXPOSE_MIN) below the hull and farther than that from every lumen (occFields 1…); a face whose vertices are
 *     all interior can only be seen from the body cavity between the organs (never from a lumen or
 *     from outside — the anatomy is opaque but for its lumens), so the faces are sorted into exposed /
 *     interior classes and the LOD manager skips interior faces while its occlusion model applies
 *     (outer surfaces of lumen walls and organs, the inner side of the skin shell).
 *
 * Thin walls: a wall thinner than ~2 cells falls between the samples and shatters into holes (the
 * 4 mm skin shell at 1 cm cells, 1–3 mm lumen walls, the 1 mm sclera). With `minThickness` set and
 * cells coarser than T = THICK_CELLS·cell > minThickness, the tree is rewritten by thicken.ts so that
 * walls are at least T thick (lumen walls and hollowings grow into the cavity, or outwards within
 * the skin band so openings stay open; carved features stay exact). At cells finer than the
 * thinnest wall the tree is untouched — geometry near the camera is exact. Materials always come
 * from the untouched tree, so a thickened inner wall keeps its lining tissue.
 *
 * Thin solids: a solid thinner than about one cell (nerves, small vessels, ribs and phalanges at
 * 1 cm cells, the iris, eyelid margins) breaks into flecks. With `inflateCells` set, inflate.ts raises
 * every primitive thinner than R = inflateCells·cell to R in the tree that decides the SIGN grid
 * (topology, emptiness) — every point of such a primitive has an inside sample within reach, so it
 * stays continuous — while vertices are refined onto the un-inflated surface (≤ R away, within one
 * Newton step), so it keeps its real width. Cells finer than every feature change nothing.
 *
 * Seams: faces are generated for the node's own edges (the "core", an exact partition between
 * same-size neighbours, which share vertices bit-for-bit up to float rounding) plus one extra ring
 * on the +x/+y/+z sides (the "skirts"). Skirts are sorted into 7 classes (bit a = +axis a) so the
 * renderer can draw them only where the neighbour across that side has a different LOD — then the
 * two meshes overlap by about a cell and no crack can open.
 *
 * Positions are LOCAL to the node min corner (mesh.position = node min) — keeps float32 precision
 * at micrometre scales.
 *
 * Label-only subtrees (sdf/geometry.ts): every distance pass (sign grid, vertex refinement, normals,
 * hull depth / aOpen, occlusion statistics, exposure, the thickening's hull) uses the geometry-only
 * trees; the material pass uses materialTree() (only tissue-changing label copies kept). Meshes carry
 * no labels, so pure label copies (the brain's gyri and lobes) cost nothing here.
 */
import type { Box, CFiber, CNode, COp } from '../sdf/types';
import { FIBER_RING, isCPrim } from '../sdf/types';
import { BatchEvaluator, CH, NO_GAP, VARY } from '../sdf/evalBatch';
import { vnoise } from '../sdf/prims';
import { evalD } from '../sdf/evalScalar';
import { cull, cullNear, EMPTY, FULL, type XSub } from './cull';
import { DistEvaluator } from './evalDist';
import { thickenTree } from './thicken';
import { inflateThin } from './inflate';
import { coarseFolds } from './coarseFolds';
import { geometryOnly, materialTree } from '../sdf/geometry';
import { treeGridFinestCell, treeGridLipschitzIn } from '../sdf/grid';
import { makeWarp, treeWarpLipschitz, warpMapOf, type RestMap } from '../sdf/restMap';
import { fiberCoords } from '../sdf/fiber';

export { thickenTree, inflateThin };
import { IntList, QuadList, extractQuads, massPoints, resetCellVerts } from './surfaceNets';

/** Number of face classes: 0 = core, 1..7 = skirt combinations (bit0 +x, bit1 +y, bit2 +z). */
export const FACE_CLASSES = 8;
/** Index classes: face class k of exposed faces, INTERIOR + k of interior faces (see header, 10). */
export const INTERIOR = FACE_CLASSES;
export const INDEX_CLASSES = 2 * FACE_CLASSES;

/** Mesh of one layer of one chunk. All arrays are freshly allocated (transferable). */
export interface ChunkMeshData {
  vertexCount: number;
  /** vec3, LOCAL to the node min corner. */
  position: Float32Array;
  /** vec3, unit length, pointing outwards (direction of increasing distance). */
  normal: Float32Array;
  /** vec3, linear RGB. */
  color: Float32Array;
  /** vec4: roughness, wetness, bump, patternId. */
  mat: Float32Array;
  /**
   * Per vertex (aFiber), 4 bytes: [lo & 255, lo >> 8, delta, w·255] — the muscle-fibre records of the
   * vertex (sdf/fiber.ts, global ids CFiber[1]): `lo` and, near the boundary with another record
   * (BatchEvaluator.mat runner-up within FIBER_BLEND), `hi = lo + delta` with weight w of hi (the
   * crossfade; delta 0 = one record). The winning record alone has the larger weight. lo = 0: none
   * (fibre relief along world Y). The renderer reads the ids flat (per triangle) and the weight
   * interpolated, and evaluates the records' fibre coordinates per fragment. See encodeFiberPair.
   */
  fiber: Uint8Array;
  /**
   * Whether any vertex has a fibre record (`fiber`): the renderer draws such chunks with the fibre twin
   * of the layer material and uploads aFiber only for them (render/fiberTable.ts useFiberTwin).
   * Absent (older producers): ChunkMesh scans `fiber`.
   */
  fibers?: boolean;
  /**
   * Per vertex: signed distance to the body hull (m; negative inside), exact within ±DEPTH_CAP and
   * clamped to it. +DEPTH_CAP everywhere when the mesher has no hull.
   */
  depth: Float32Array;
  /**
   * Per vertex (aOpen): 2 + clamp(n · ĝ, −1, 1), n = the vertex normal, ĝ = the unit gradient of the
   * body hull at the vertex (outwards, away from the body): 3 = facing out like the skin, 1 = facing
   * into the body (the far wall of an opening seen from outside), 2 = sideways — and exactly 2 where
   * the depth is at ±DEPTH_CAP (hull culled away), without a hull, where the gradient is degenerate,
   * on and outside the hull (depth > −OPEN_SURFACE) and on vertices used only by interior faces.
   * The +2 offset tells a present attribute from WebGL's default 0.
   */
  open: Float32Array;
  /** Triangles sorted by face class. */
  index: Uint16Array | Uint32Array;
  /**
   * Index offsets of the index classes: class c = index[classStart[c] .. classStart[c+1]); length
   * INDEX_CLASSES + 1. c = k (exposed faces) or INTERIOR + k (interior faces), k = face class.
   */
  classStart: Uint32Array;
  /** Local AABB [minX, minY, minZ, maxX, maxY, maxZ]. */
  bbox: Float32Array;
  /** Local bounding sphere [cx, cy, cz, r]. */
  sphere: Float32Array;
  /**
   * Occlusion statistics over the vertices (see ChunkMesher occlusion fields): [max hull value,
   * min distance to occlusion field 0, 1, …], each clamped to ±OCC_CAP cells. Absent when the mesher
   * has no fields.
   */
  occ?: Float32Array;
}

export interface LayerMeshResult {
  /** No surface inside the node box: the node needs no mesh and no children for this layer. */
  empty: boolean;
  /** Null when empty, or when the surface produced no faces at this resolution. */
  mesh: ChunkMeshData | null;
}

/** Trees a layer is meshed with at one cell size (see ChunkMesher.treesFor). */
export interface MeshTrees {
  /** Decides the sign grid: thin walls thickened, thin solids inflated. */
  sign: CNode;
  /** Vertex refinement: thin walls thickened only. */
  geo: CNode;
}

/** Profiling counters (milliseconds / counts), accumulated over calls. */
export interface MeshTiming {
  prune: number;
  grid: number;
  nets: number;
  refine: number;
  build: number;
  total: number;
  samples: number;
  blocks: number;
  vertices: number;
  triangles: number;
  /** Primitive evaluations for distances (points × leaves): a load-independent work measure. */
  evals: number;
  /** …of which spent on vertex refinement. */
  evalsRefine: number;
  /** Hull depth (and aOpen) of the vertices: time (ms) and primitive evaluations. */
  depth: number;
  evalsDepth: number;
  /** …of which spent on the aOpen gradient taps. */
  evalsOpen: number;
  /** Primitive evaluations of the material pass (BatchEvaluator.mat). */
  evalsMat: number;
}

export function newTiming(): MeshTiming {
  return {
    prune: 0, grid: 0, nets: 0, refine: 0, build: 0, total: 0, samples: 0, blocks: 0, vertices: 0, triangles: 0,
    evals: 0, evalsRefine: 0, depth: 0, evalsDepth: 0, evalsOpen: 0, evalsMat: 0,
  };
}

// ── tunables (in cells) ──
/** Values within ±MARGIN cells of the surface are exact after culling. Must exceed EMPTY_FACTOR. */
const MARGIN = 1.5;
/** Walls are thickened to at least this many cells at coarse levels (see header); ≥ the cell diagonal
 *  √3, so no cell straddles both sides of a thickened wall (that would fold the mesh). */
const THICK_CELLS = 2;
/**
 * Vertex-group cull boxes are padded so the gradient taps (±TAP_EPS per axis around a vertex inside
 * its cell) and the material lookups (refined vertex, ±CLAMP around its cell) stay covered.
 */
const VPAD = 0.55;
/** Vertex group edge (cells). */
const VGROUP = 4;
/** Pattern id of the fibre relief (anatomy/tissues.ts PATTERNS.fibers): tissues that show fibres. */
export const FIBER_PATTERN = 4;
/**
 * Width of the crossfade between two fibre records (m): a runner-up record whose surface is this much
 * farther than the winner's gets no weight; at equal distances both get ½ (see encodeFiberPair).
 */
export const FIBER_BLEND = 0.003;

/**
 * aFiber of a vertex (ChunkMeshData.fiber) from the material pass: record r (≤ 0: none), runner-up r2
 * at gap g (difference of the two surfaces' distances). Within `blend` of the boundary both records,
 * the runner-up weighted ½·(1 − g / blend)² … ½ (smooth), ordered (lo, hi) with the weight of hi;
 * ids above 65535 or more than 255 apart: the winner alone.
 */
export function encodeFiberPair(r: number, r2: number, g: number, blend: number, out: Uint8Array, o: number): void {
  if (!(r > 0) || r > 65535) { out[o] = out[o + 1] = out[o + 2] = out[o + 3] = 0; return; }
  let lo = r, delta = 0, w = 0;
  if (r2 > 0 && r2 !== r && g < blend && Math.abs(r2 - r) <= 255 && r2 <= 65535) {
    const t = 1 - g / blend, w2 = 0.5 * t * t;
    // (a runner-up whose weight rounds to nothing: the winner alone)
    if (Math.round(w2 * 255) > 0) {
      if (r2 < r) { lo = r2; delta = r - r2; w = 1 - w2; } else { delta = r2 - r; w = w2; }
    }
  }
  out[o] = lo & 255; out[o + 1] = lo >> 8; out[o + 2] = delta; out[o + 3] = Math.round(w * 255);
}

/** A fibre source (FiberMark.fs) of a material tree: its node, record, nesting depth, size. */
interface FiberSource { node: CNode; id: number; tid: number; depth: number; leaves: number }

/**
 * Fibre sources per (material) tree (depth first; nested sources have a larger depth). A source below
 * warp nodes (sdf/restMap.ts) is a P-space subtree: it is wrapped in the same warps (innermost first),
 * so its node is evaluated and bounded in S like the vertices.
 */
const FIBER_SOURCES = new WeakMap<CNode, FiberSource[]>();
function fiberSources(root: CNode): FiberSource[] {
  let r = FIBER_SOURCES.get(root);
  if (!r) {
    const out: FiberSource[] = [];
    const warps: Extract<COp, { op: 'warp' }>[] = [];
    const inS = (n: CNode): CNode => {
      let w = n;
      for (let i = warps.length - 1; i >= 0; i--) w = makeWarp(w, warpMapOf(warps[i])) as CNode;
      return w;
    };
    const walk = (n: CNode, depth: number): void => {
      if (n.fs) {
        // the tissue of the source: that of its first leaf with this record
        let tid = -1;
        const find = (m: CNode): void => {
          if (tid >= 0) return;
          if (isCPrim(m)) { if (m.fb === n.fs) tid = m.tid; return; }
          const o = m as COp;
          switch (o.op) {
            case 'union': case 'inter': for (const c of o.ch) find(c); break;
            case 'sub': find(o.a); break;
            default: find(o.ch);
          }
        };
        find(n);
        // (an unbounded source — a complement, a half-space operand of an intersection — cannot tell
        // where its muscle is)
        const node = warps.length ? inS(n) : n;
        const b = node.bb, bounded = b[3] - b[0] < 2 && b[4] - b[1] < 2 && b[5] - b[2] < 2;
        if (tid >= 0 && bounded) out.push({ node, id: n.fs[1], tid, depth, leaves: countLeavesCapped(n, 1 << 20) });
        depth++;
      }
      if (isCPrim(n)) return;
      const o = n as COp;
      switch (o.op) {
        case 'union': case 'inter': for (const c of o.ch) walk(c, depth); break;
        case 'sub': walk(o.a, depth); walk(o.b, depth); break;
        case 'warp': warps.push(o); walk(o.ch, depth); warps.pop(); break;
        default: walk(o.ch, depth);
      }
    };
    walk(root, 0);
    FIBER_SOURCES.set(root, (r = out));
  }
  return r;
}
/** Fibre sources of the tree whose bounds overlap the box (see ChunkMesher.fiberFallback). */
function fiberCandidates(root: CNode, box: Box): FiberSource[] {
  const all = fiberSources(root);
  if (!all.length) return all;
  return all.filter((c) => {
    const b = c.node.bb;
    return !(b[0] > box[3] || b[3] < box[0] || b[1] > box[4] || b[4] < box[1] || b[2] > box[5] || b[5] < box[2]);
  });
}

/** The fibre records of a tree by id, with the rest maps above them (outermost first). */
interface FiberRecord { f: CFiber; maps: RestMap[] }
const FIBER_RECORDS = new WeakMap<CNode, Map<number, FiberRecord>>();
function fiberRecords(root: CNode): Map<number, FiberRecord> {
  let r = FIBER_RECORDS.get(root);
  if (!r) {
    const out = new Map<number, FiberRecord>(), maps: RestMap[] = [];
    const walk = (n: CNode): void => {
      if (isCPrim(n)) { if (n.fb && !out.has(n.fb[1])) out.set(n.fb[1], { f: n.fb, maps: maps.filter((m) => !m.identity) }); return; }
      const o = n as COp;
      switch (o.op) {
        case 'union': case 'inter': for (const c of o.ch) walk(c); break;
        case 'sub': walk(o.a); walk(o.b); break;
        case 'warp': maps.push(warpMapOf(o)); walk(o.ch); maps.pop(); break;
        default: walk(o.ch);
      }
    };
    walk(root);
    FIBER_RECORDS.set(root, (r = out));
  }
  return r;
}
/** The colour variation of a fibrous tissue runs along the fibres: scale along them / across them; share of the plain blotches in it. */
const VARY_ALONG = 0.14, VARY_ACROSS = 1.9, VARY_PLAIN = 0.4;
const FPOS = new Float64Array(3);
const streaks = (c: readonly number[], f: number): number => vnoise(c[0] * f * VARY_ACROSS, c[1] * f * VARY_ACROSS, c[2] * f * VARY_ALONG, 5);
/** Noise (−1 … 1) stretched along the fibres of a record at a point; f: 1 / size of the blotches. */
function fiberNoise(r: FiberRecord, x: number, y: number, z: number, f: number): number {
  FPOS[0] = x; FPOS[1] = y; FPOS[2] = z;
  for (const m of r.maps) m.apply(FPOS[0], FPOS[1], FPOS[2], FPOS);
  const p = [FPOS[0], FPOS[1], FPOS[2]], c = fiberCoords(r.f, p);
  if (!c) return 0;
  const v = streaks(c, f);
  if (r.f[0] !== FIBER_RING) return v;
  // rings: two charts, blended away from the seam of each
  const th = Math.abs(r.f[9] * c[2] - r.f[10] * c[1]) / (Math.PI * r.f[8]);
  if (!(th > 0.5)) return v;
  const w = Math.min(1, (th - 0.5) * 2.5), c1 = fiberCoords(r.f, p, undefined, 1)!;
  return v + (streaks(c1, f) - v) * w * w * (3 - 2 * w);
}
/**
 * Soft borders between two fibrous tissues (muscle, diaphragm, tendon, aponeurosis: FIBER_PATTERN). The hard
 * unions of the anatomy switch the tissue at the vertex nearest to the border, a staircase along the cells.
 * Vertices near such a border take the mean of the material at the points SOFT_RING round them on the tangent
 * plane, within max(SOFT_WIDTH, SOFT_CELLS cells) — the tissue on top at each point, so a tendon close
 * UNDER a muscle never tints it. The points are moved across the border by a noise stretched along the
 * fibres (± SOFT_STRAND): strands of the tendon run into the flesh. The strands fade at cells that cannot
 * draw them. Every value depends on the vertex and the cell size only: no seams between chunks.
 */
const SOFT_WIDTH = 0.001, SOFT_CELLS = 1.2, SOFT_STRAND = 0.0016, SOFT_ACROSS = 0.0035, SOFT_ALONG = 0.017;
/** The points round a vertex (x, y on the tangent plane in widths, weight), itself first; the points that look for a border. */
const SOFT_RING: readonly (readonly number[])[] = [[0, 0, 1], ...Array.from({ length: 8 }, (_, k) => {
  const a = (k * Math.PI) / 4, r = k & 1 ? 1 : 0.5;
  return [r * Math.cos(a), r * Math.sin(a), k & 1 ? 0.4 : 0.8];
})];
const SOFT_PROBE: readonly (readonly number[])[] = [[1, 0], [0, 1], [-1, 0], [0, -1]];
/** Whether a (culled) tree holds two different fibrous tissues (`pat`: pattern per tissue). */
function mixedFibers(n: CNode, pat: Uint8Array): boolean {
  let first = -1;
  const walk = (m: CNode): boolean => {
    if (isCPrim(m)) {
      if (pat[m.tid] !== FIBER_PATTERN || m.tid === first) return false;
      if (first >= 0) return true;
      first = m.tid;
      return false;
    }
    const o = m as COp;
    switch (o.op) {
      case 'union': case 'inter': return o.ch.some(walk);
      case 'sub': return walk(o.a) || walk(o.b);
      default: return walk(o.ch);
    }
  };
  return walk(n);
}
const grown = (b: Box, r: number): Box => [b[0] - r, b[1] - r, b[2] - r, b[3] + r, b[4] + r, b[5] + r];
/** Strands of the soft borders (−1 … 1) at a point: a noise SOFT_ACROSS across the fibres of a record, SOFT_ALONG along them. */
function strand(r: FiberRecord, x: number, y: number, z: number): number {
  FPOS[0] = x; FPOS[1] = y; FPOS[2] = z;
  for (const m of r.maps) m.apply(FPOS[0], FPOS[1], FPOS[2], FPOS);
  const c = fiberCoords(r.f, [FPOS[0], FPOS[1], FPOS[2]]);
  return c ? clamp(1.4 * vnoise(c[0] / SOFT_ACROSS, c[1] / SOFT_ACROSS, c[2] / SOFT_ALONG, 6), -1, 1) : 0;
}
/** Vertex super-group edge (cells, multiple of VGROUP): their trees are culled from the chunk tree. */
const SGROUP = 8;
/** Super-group trees with at most this many leaves are not culled further per group. */
const SMALL_TREE = 8;
/** Emptiness threshold factor: 0.87 ≈ √3/2 (half cell diagonal) × 1.5 safety for non-Lipschitz SDFs. */
export const EMPTY_FACTOR = 0.87 * 1.5;
/**
 * Emptiness factor and culling margin (cells) of a tree whose grid leaves have Lipschitz bound L over the
 * node's sample box (sdf/grid.ts treeGridLipschitzIn; 1 without grids): up to L = 1.5 the constants above; beyond it the
 * half cell diagonal × L, and a margin 10 % above it (values within the margin are exact after
 * culling, so a sample grid with no |d| below the factor has no surface). Warp nodes (sdf/restMap.ts)
 * count with their map's warpLip: σ·child∘M is exactly as Lipschitz as the child, the local σ field of
 * a fitted map adds its own slope (≈ 1.12, within the 1.5 safety); cull() maps the chunk box into the
 * child's space itself.
 */
export function emptyFactor(L: number): number {
  return L > 1.5 ? 0.87 * L : EMPTY_FACTOR;
}
export function marginCells(L: number): number {
  return L > 1.5 ? Math.max(MARGIN, 0.87 * L * 1.1) : MARGIN;
}
/** Largest evaluation block edge (samples). */
const MAX_BLOCK = 8;
/**
 * Blocks with more leaves than this are split further, down to MIN_BLOCK samples. Not below 4³: the
 * eight culls of a 4³ block's octants cost more than evaluating its 64 samples with its own tree
 * (meshing CPU −15 %; the grid differs only beyond the culling margin, see evalRange).
 */
const LEAF_SPLIT = 6;
const MIN_BLOCK = 4;
/** Tetrahedral tap distance for the gradient (Newton step direction and normal). */
const TAP_EPS = 0.3;
/**
 * Normal taps near sampled grids (scan mode's hull): at least this many grid cells apart. The grid is
 * trilinear per cell (its gradient jumps across cell faces), and taps 0.3 mesh cell apart in close-ups
 * (mesh cells far below the grid's) shade every grid cell as a flat facet: a checkerboard on the
 * nostril walls. One grid cell averages the jump out. Trees without grid leaves: unchanged.
 */
const GRID_NORMAL_CELLS = 1;
/** How far a refined vertex may leave its cell. */
const CLAMP = 0.5;
/** Batch capacity (points per evaluator call). */
const CAP = 4096;
/** Occlusion statistics are exact within this many cells (values beyond are clamped). */
export const OCC_CAP = 2;
/** Hull depth (aDepth) is exact within ±DEPTH_CAP metres and clamped to it. */
export const DEPTH_CAP = 0.05;
/**
 * Hull gradient tap distance for aOpen (m): fixed in world units, so every LOD level computes the same
 * value at a point (no seams in the shading), small against the hull's curvature (≥ ~2 mm at the ear
 * folds: < 3° of error) and far above float32 position rounding (~1e-7 m; the plane fit uses the
 * rounded tap positions anyway).
 */
export const OPEN_EPS = 0.0002;
/** aOpen value without a direction (no hull, depth at the cap, degenerate gradient, not needed). */
export const OPEN_NONE = 2;
/**
 * aOpen is computed only where the renderer can use it (render/cavity.ts: the orientation term is
 * faded in with the depth BELOW the hull, smoothstep over 0…0.8 mm, and the whole hull term is on
 * only while the camera is outside the body with the skin visible and the occlusion model on):
 *  - vertices deeper than OPEN_SURFACE below the hull (the skin itself and everything outside the
 *    hull — the eyeball front, the cornea — get OPEN_NONE: the term there is < 1e-4 of the light);
 *  - vertices of exposed faces (a vertex used only by interior faces gets OPEN_NONE: those faces are
 *    drawn only without the occlusion model — then they lie behind the opaque skin, or the skin is
 *    hidden / in X-ray and the hull term is off).
 * That skips the three gradient taps for 25–90 % of the vertices within the cap on face chunks.
 */
export const OPEN_SURFACE = 2e-6;
/** Vertices farther than this many cells below the hull and from every lumen are interior. */
export const EXPOSE_CELLS = 1.5;
/**
 * …but never closer than this (m) to the hull: the outer skin surface is not exactly the hull (smooth
 * blends, relief, thickening differ by a few tenths of a millimetre), and at fine cells 1.5 cells is
 * only ~0.2 mm — the skin in front of the tragus was sorted as interior and vanished (a hole in the
 * cheek). Half the 4 mm skin shell: its inner side stays interior.
 */
export const EXPOSE_MIN = 0.002;
/**
 * …and only decided down to this many cells on the visible side: the hull maximum stops once a vertex
 * is within it of the skin (it cannot be hidden), a lumen minimum once one is that close to a cavity.
 */
const OCC_NEAR = 0.25;
/** Occlusion statistics batch (points per evaluator call) and vertex block edge (cells). */
const OCC_BATCH = 512;
const OCC_GROUP = 6;

// tetrahedral tap directions
const TX = [1, -1, -1, 1], TY = [-1, -1, 1, 1], TZ = [-1, 1, -1, 1];

function countLeavesCapped(n: CNode, cap: number): number {
  if (isCPrim(n)) return 1;
  const o = n as COp;
  switch (o.op) {
    case 'union': case 'inter': {
      let s = 0;
      for (const c of o.ch) {
        s += countLeavesCapped(c, cap - s);
        if (s >= cap) return s;
      }
      return s;
    }
    case 'sub': {
      const x = o as XSub;
      let s = countLeavesCapped(o.a, cap);
      if (s < cap && !x.bFull) s += countLeavesCapped(o.b, cap - s);
      if (s < cap && x.h) s += countLeavesCapped(x.h, cap - s);
      return s;
    }
    default: return countLeavesCapped(o.ch, cap);
  }
}

const now = (): number => performance.now();

export class ChunkMesher {
  private readonly be: BatchEvaluator;
  private readonly de = new DistEvaluator();
  // grid scratch (sized for the current N)
  private N = 0;
  private grid = new Float32Array(0);
  private cellVert = new Int32Array(0);
  // batch scratch
  private readonly X = new Float32Array(CAP);
  private readonly Y = new Float32Array(CAP);
  private readonly Z = new Float32Array(CAP);
  private readonly D = new Float32Array(CAP);
  private readonly C = new Float32Array(CAP * CH);
  private readonly T = new Float32Array(CAP);
  /** Fibre channel of the material pass (records, runner-ups, gaps: BatchEvaluator.mat). */
  private readonly F = new Float32Array(3 * CAP);
  /** Fibre sources of the material tree near the current chunk (see fiberFallback). */
  private fcand: FiberSource[] = [];
  private frec: Map<number, FiberRecord> = new Map();
  private readonly gcand: FiberSource[] = [];
  private gval = new Float64Array(4096);
  /** Soft borders (SOFT_WIDTH): the material tree of the chunk grown by `softR` (null: no such border near), scratch. */
  private softTop: CNode | null = null;
  private softR = 0;
  private softAmp = 0;
  /** Tissue and fibre record of every vertex of the mesh (kept only for the soft borders). */
  private vt = new Int32Array(0);
  private vf = new Float32Array(0);
  private readonly softV: number[] = [];
  private readonly softD: number[] = [];
  /** Colour factor of a vertex (varyAt). */
  private readonly kv = [1, 1, 1];
  /** Vertex indices of a batch. */
  private readonly VI = new Int32Array(CAP);
  /** aOpen: float32 sample positions / depths of a batch's vertices within the cap. */
  private readonly CX = new Float32Array(OCC_BATCH);
  private readonly CY = new Float32Array(OCC_BATCH);
  private readonly CZ = new Float32Array(OCC_BATCH);
  private readonly CD = new Float32Array(OCC_BATCH);
  /** aOpen: one vertex's 4 taps (x, y, z, d — 4 each) for linearFit(). */
  private readonly F4 = new Float32Array(16);
  private readonly FX = this.F4.subarray(0, 4);
  private readonly FY = this.F4.subarray(4, 8);
  private readonly FZ = this.F4.subarray(8, 12);
  private readonly FD = this.F4.subarray(12, 16);
  // surface nets scratch
  private readonly vertCells = new IntList(4096);
  private readonly quads = new QuadList(8192);
  private P = new Float64Array(3 * 4096);
  // per-call parameters
  private blocks = 0;
  private mx = 0;
  private my = 0;
  private mz = 0;
  private cell = 1;
  private fill = 1;
  private margin = 1;
  /** Finest sample spacing of the grid leaves of the current chunk's tree (0: none; treeGridFinestCell). */
  private gridCell = 0;
  private readonly fit = { d: 0, gx: 0, gy: 0, gz: 0 };
  /** Vertex blocks of the current mesh (occGroups), shared by hullDepth and occStats. */
  private groups: [Int32Array, Int32Array, Float64Array] | null = null;
  /** hullDepth → hullOpen: the hull tree of each vertex block (null: none needed). */
  private groupHull: (CNode | null)[] = [];
  /** Union of the lumen systems (occFields 1…) for the exposure classification; null = off. */
  private readonly lumenAll: CNode | null;
  /** Geometry-only body hull (thickening, depth, aOpen, occlusion field 0). */
  private readonly hull: CNode | null;
  /** Geometry-only occlusion fields. */
  private readonly occFields: readonly CNode[];

  /** Trees that hold two fibrous tissues anywhere (mixedFibers of the material roots). */
  private readonly mixed = new WeakMap<CNode, boolean>();
  /** Colour variation per tissue (Anatomy.tissueVary); null: plain colours. */
  vary: Float32Array | null = null;

  /** Rewritten trees per (root, cell size). */
  private readonly trees = new WeakMap<CNode, Map<number, MeshTrees>>();
  /** Material trees per (root, cell size): the leaves of the cerebellum fade with the geometry (coarseFolds.ts). */
  private readonly mats = new WeakMap<CNode, Map<number, CNode>>();

  /**
   * @param minThickness thinnest wall of the content (m); 0 disables thin-wall thickening
   *                     (exact geometry at every resolution).
   * @param hull         outer body surface: lumens keep cutting through within the thickening depth
   *                     below it (openings stay open at coarse levels). Optional.
   * @param inflateCells thin solids are inflated to this many cells in the sign grid (0 = off; see
   *                     "Thin solids").
   * @param occFields    fields whose extremes over the vertices are reported in `mesh.occ` (the
   *                     LOD manager's occlusion test: the hull, then the lumen components). Optional.
   * @param exposure     sort faces into exposed / interior classes (needs the hull and occFields 1…).
   * The hull and the fields are used for distances only: their label-only subtrees are dropped.
   */
  constructor(
    private readonly channels: Float32Array,
    private readonly tissuePatterns: Uint8Array,
    private readonly minThickness = 0,
    hull: CNode | null = null,
    private readonly inflateCells = 0,
    occFields: readonly CNode[] = [],
    exposure = false,
  ) {
    this.be = new BatchEvaluator(channels);
    this.hull = hull ? geometryOnly(hull) : null;
    // a field reduced to nothing is +∞ everywhere: a far-away point keeps every extreme at its cap
    const FAR: CNode = { k: 'sphere', c: [1e6, 1e6, 1e6], r: 1, tid: 0, lid: 0, bb: [1e6 - 1, 1e6 - 1, 1e6 - 1, 1e6 + 1, 1e6 + 1, 1e6 + 1] };
    occFields = occFields.map((f) => (f === hull ? this.hull : geometryOnly(f)) ?? FAR);
    this.occFields = occFields;
    const lum = occFields.slice(1);
    this.lumenAll = !exposure || !hull || !lum.length ? null : lum.length === 1 ? lum[0] : {
      op: 'union', ch: lum, k: 0,
      bb: [
        Math.min(...lum.map((l) => l.bb[0])), Math.min(...lum.map((l) => l.bb[1])), Math.min(...lum.map((l) => l.bb[2])),
        Math.max(...lum.map((l) => l.bb[3])), Math.max(...lum.map((l) => l.bb[4])), Math.max(...lum.map((l) => l.bb[5])),
      ],
    };
  }

  /**
   * The trees to mesh at this cell size: `sign` decides the topology (walls thinner than THICK_CELLS
   * cells thickened, solids thinner than inflateCells cells inflated), `geo` the vertex positions
   * (walls thickened only). Both are `root` when nothing is thin at this cell size.
   */
  treesFor(root: CNode, cell: number, growClip: number, inset = 0): MeshTrees {
    let m = this.trees.get(root);
    if (!m) this.trees.set(root, (m = new Map()));
    // growClip and inset are fixed per root (see meshLayer), so the cell size alone identifies the rewrite
    const key = Math.fround(cell);
    let t = m.get(key);
    if (!t) {
      const T = THICK_CELLS * cell;
      const thick = this.minThickness > 0 && T > this.minThickness ? thickenTree(root, T, this.hull, growClip, inset) : root;
      const geo = coarseFolds(thick, cell);
      const sign = this.inflateCells > 0 ? inflateThin(geo, this.inflateCells * cell) : geo;
      t = { sign, geo };
      if (m.size > 64) m.clear();
      m.set(key, t);
    }
    return t;
  }

  /** The material tree at this cell size. */
  private matFor(root: CNode, cell: number): CNode {
    let m = this.mats.get(root);
    if (!m) this.mats.set(root, (m = new Map()));
    const key = Math.fround(cell);
    let t = m.get(key);
    if (!t) { if (m.size > 64) m.clear(); m.set(key, (t = coarseFolds(root, cell, true))); }
    return t;
  }

  /**
   * Mesh one layer for the cubic node [min, min + size]³ with `res` cells per edge.
   * `timing` (optional) accumulates profiling counters. `growClip`: see thicken.ts (0 for the skin
   * layer, INNER_GROW_CLIP for layers under the skin); `inset`: thicken.ts thickenTree (SKELETON_LUMEN_INSET
   * for the skeleton); both must be the same for every call with a root.
   */
  meshLayer(
    root: CNode | null, min: ArrayLike<number>, size: number, res: number, timing?: MeshTiming, growClip = 0, inset = 0,
  ): LayerMeshResult {
    const t0 = now();
    // distances from the geometry-only tree, materials from the material tree (sdf/geometry.ts)
    const geoRoot = root ? geometryOnly(root) : null;
    if (!root || !geoRoot) return { empty: true, mesh: null };
    const e0 = this.de.primEvals, m0 = this.be.primEvals;
    try {
      return this.meshLayerImpl(geoRoot, materialTree(root) ?? geoRoot, min, size, res, t0, timing, growClip, inset);
    } finally {
      if (timing) {
        timing.evals += this.de.primEvals - e0;
        timing.evalsMat += this.be.primEvals - m0;
      }
    }
  }

  private meshLayerImpl(
    root: CNode, matRoot: CNode, min: ArrayLike<number>, size: number, res: number, t0: number, timing: MeshTiming | undefined,
    growClip: number, inset: number,
  ): LayerMeshResult {
    res = Math.max(2, Math.floor(res));
    const N = res + 3;
    const cell = size / res;
    this.mx = min[0]; this.my = min[1]; this.mz = min[2];
    this.cell = cell;
    this.ensureGrid(N);
    matRoot = this.matFor(matRoot, cell);

    // 1. chunk-level cull over the whole sample grid (+ vertex padding)
    const box = this.rangeBox(0, 0, 0, N, N, N, VPAD);
    const { sign, geo } = this.treesFor(root, cell, growClip, inset);
    // sampled grids may be Lipschitz > 1 (sdf/grid.ts): the margin and emptiness widen with them, by their
    // bound over this node's sample box (sdf/gridLip.ts: steep only near a few fades), not the global one
    const lip = Math.max(treeGridLipschitzIn(sign, box), treeGridLipschitzIn(geo, box), treeWarpLipschitz(sign), treeWarpLipschitz(geo));
    this.margin = marginCells(lip) * cell;
    this.fill = this.margin;
    const top = cullNear(sign, box, this.margin);
    // (the culled tree: a grid far from this chunk — the hull around deep anatomy — is pruned away)
    this.gridCell = top === EMPTY || top === FULL ? 0 : treeGridFinestCell(top as CNode);
    const t1 = now();
    if (timing) timing.prune += t1 - t0;
    if (top === EMPTY || top === FULL) {
      if (timing) timing.total += now() - t0;
      return { empty: true, mesh: null };
    }

    // 2. distance grid
    this.blocks = 0;
    this.evalRange(top, 0, 0, 0, N, N, N);
    const grid = this.grid;
    const total = N * N * N;
    let minAbs = Infinity;
    for (let i = 0; i < total; i++) {
      const a = Math.abs(grid[i]);
      if (a < minAbs) minAbs = a;
    }
    const t2 = now();
    if (timing) { timing.grid += t2 - t1; timing.samples += total; timing.blocks += this.blocks; }

    // 3. emptiness
    if (minAbs > emptyFactor(lip) * cell) {
      if (timing) timing.total += now() - t0;
      return { empty: true, mesh: null };
    }

    // 4. surface nets
    const vertCells = this.vertCells, quads = this.quads;
    vertCells.length = 0;
    quads.count = 0;
    extractQuads(grid, N, 1, N - 2, this.cellVert, vertCells, quads);
    resetCellVerts(this.cellVert, vertCells);
    const nv = vertCells.length;
    if (quads.count === 0) {
      if (timing) { timing.nets += now() - t2; timing.total += now() - t0; }
      return { empty: false, mesh: null };
    }
    if (this.P.length < nv * 3) this.P = new Float64Array(Math.max(nv * 3, this.P.length * 2));
    const P = this.P;
    massPoints(grid, N, vertCells, P);
    // sample coordinates → world
    for (let v = 0; v < nv; v++) {
      const o = v * 3;
      P[o] = this.mx + (P[o] - 1) * cell;
      P[o + 1] = this.my + (P[o + 1] - 1) * cell;
      P[o + 2] = this.mz + (P[o + 2] - 1) * cell;
    }
    const t3 = now();
    if (timing) timing.nets += t3 - t2;

    // 5–7. refinement, normals, materials
    const position = new Float32Array(nv * 3);
    const normal = new Float32Array(nv * 3);
    const color = new Float32Array(nv * 3);
    const mat = new Float32Array(nv * 4);
    const fiber = new Uint8Array(nv * 4);
    // vertices are refined onto the un-inflated surface (thin solids keep their width)
    let geoTop: CNode = top;
    if (geo !== sign) {
      const p = cullNear(geo, box, this.margin);
      if (p !== EMPTY && p !== FULL) geoTop = p;
    }
    // materials come from the untouched tree: a thickened inner wall keeps its lining tissue (and
    // tissue-changing label copies, which the geometry trees do not have, apply)
    let matTop: CNode = geoTop;
    if (geo !== matRoot) {
      const p = cullNear(matRoot, box, this.margin);
      if (p !== EMPTY && p !== FULL) matTop = p;
    }
    this.softTop = null;
    // (whole-tree test once per tree; then the tree near this chunk)
    let mixed = this.mixed.get(matRoot);
    if (mixed === undefined) this.mixed.set(matRoot, (mixed = mixedFibers(matRoot, this.tissuePatterns)));
    if (mixed) {
      this.softAmp = SOFT_STRAND * clamp(1.6 - cell / 0.0018, 0, 1);
      this.softR = Math.max(SOFT_WIDTH, SOFT_CELLS * cell) + this.softAmp;
      this.softTop = this.softTree(matRoot, box);
      if (this.vt.length < nv) { this.vt = new Int32Array(nv * 2); this.vf = new Float32Array(nv * 2); }
    }
    this.fcand = fiberCandidates(matRoot, box);
    this.frec = fiberRecords(matRoot);
    if (this.gval.length < this.fcand.length) this.gval = new Float64Array(this.fcand.length * 2);
    const e0 = this.de.primEvals;
    this.refine(geoTop, matTop, nv, position, normal, color, mat, fiber);
    if (timing) timing.evalsRefine += this.de.primEvals - e0;
    const t4 = now();
    if (timing) timing.refine += t4 - t3;

    // 8. bounds, hull depth and exposure of the vertices
    const [bbox, sphere] = bounds(nv, position);
    const t5 = now();
    this.groups = null;
    const depth = new Float32Array(nv);
    const open = new Float32Array(nv);
    const e1 = this.de.primEvals;
    this.hullDepth(nv, bbox, depth);
    const interior = this.lumenAll ? this.interiorVertices(nv, bbox, depth) : null;
    this.hullOpen(nv, normal, depth, open, interior, timing);
    if (timing) timing.evalsDepth += this.de.primEvals - e1;
    const t6 = now();
    // 9. index buffer (sorted by index class), occlusion statistics
    const mesh = this.build(nv, position, normal, color, mat, fiber, depth, open, bbox, sphere, interior);
    if (this.occFields.length) mesh.occ = this.occStats(nv, bbox, depth);
    const t7 = now();
    if (timing) {
      timing.build += t5 - t4 + (t7 - t6);
      timing.depth += t6 - t5;
      timing.total += t7 - t0;
      timing.vertices += nv;
      timing.triangles += mesh.index.length / 3;
    }
    return { empty: false, mesh };
  }

  // ───────────────────────── grid ─────────────────────────

  private ensureGrid(N: number): void {
    if (this.N === N) return;
    this.N = N;
    this.grid = new Float32Array(N * N * N);
    const M = N - 1;
    this.cellVert = new Int32Array(M * M * M).fill(-1);
  }

  /** World box covering samples [x0,x1)×[y0,y1)×[z0,z1), padded by `pad` cells. */
  private rangeBox(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, pad: number): Box {
    const c = this.cell;
    return [
      this.mx + (x0 - 1 - pad) * c, this.my + (y0 - 1 - pad) * c, this.mz + (z0 - 1 - pad) * c,
      this.mx + (x1 - 2 + pad) * c, this.my + (y1 - 2 + pad) * c, this.mz + (z1 - 2 + pad) * c,
    ];
  }

  /**
   * Distances of the samples [x0,x1)×[y0,y1)×[z0,z1) into the grid: the block's tree culled from its
   * parent's, split further while big (see LEAF_SPLIT). Values within ±margin are exact whatever the
   * decomposition; beyond it they keep their sign and |d| ≥ margin but depend on the blocks. They reach
   * the mesh only through mass points on sign-changing edges with an end beyond the margin — a field
   * changing by more than 1.5 cells over one cell (ellipsoid estimates, displacement): ≈ 0.05 % of the
   * edges, a few 1e-7 m after the Newton step.
   */
  private evalRange(tree: CNode, x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): void {
    const p = cullNear(tree, this.rangeBox(x0, y0, z0, x1, y1, z1, 0), this.margin);
    if (p === EMPTY || p === FULL) {
      this.fillRange(x0, y0, z0, x1, y1, z1, p === EMPTY ? this.fill : -this.fill);
      return;
    }
    const t = p;
    const ex = x1 - x0, ey = y1 - y0, ez = z1 - z0;
    const ext = Math.max(ex, ey, ez);
    const forced = ext > MAX_BLOCK;
    if (forced || (ext > MIN_BLOCK && countLeavesCapped(t, LEAF_SPLIT + 1) > LEAF_SPLIT)) {
      // split: forced splits only cut the oversize axes (aligned to MAX_BLOCK), adaptive splits halve all
      const cut = (e: number): number =>
        forced ? (e > MAX_BLOCK ? MAX_BLOCK * Math.ceil(e / (2 * MAX_BLOCK)) : e) : e >= 2 ? (e + 1) >> 1 : e;
      const cx = cut(ex), cy = cut(ey), cz = cut(ez);
      const xs = cx < ex ? [x0, x0 + cx, x1] : [x0, x1];
      const ys = cy < ey ? [y0, y0 + cy, y1] : [y0, y1];
      const zs = cz < ez ? [z0, z0 + cz, z1] : [z0, z1];
      for (let k = 0; k < zs.length - 1; k++)
        for (let j = 0; j < ys.length - 1; j++)
          for (let i = 0; i < xs.length - 1; i++)
            this.evalRange(t, xs[i], ys[j], zs[k], xs[i + 1], ys[j + 1], zs[k + 1]);
      return;
    }
    // leaf block: evaluate every sample with the block's pruned tree
    this.blocks++;
    const { X, Y, Z, D, grid } = this;
    const N = this.N, c = this.cell, mx = this.mx, my = this.my, mz = this.mz;
    let i = 0;
    for (let z = z0; z < z1; z++) {
      const wz = mz + (z - 1) * c;
      for (let y = y0; y < y1; y++) {
        const wy = my + (y - 1) * c;
        for (let x = x0; x < x1; x++) {
          X[i] = mx + (x - 1) * c; Y[i] = wy; Z[i] = wz;
          i++;
        }
      }
    }
    this.de.dist(t, X, Y, Z, i, D);
    i = 0;
    for (let z = z0; z < z1; z++)
      for (let y = y0; y < y1; y++) {
        let g = (z * N + y) * N + x0;
        for (let x = x0; x < x1; x++, g++, i++) grid[g] = D[i];
      }
  }

  private fillRange(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, v: number): void {
    const N = this.N, grid = this.grid;
    for (let z = z0; z < z1; z++)
      for (let y = y0; y < y1; y++) {
        const g = (z * N + y) * N;
        grid.fill(v, g + x0, g + x1);
      }
  }

  // ───────────────────────── vertices ─────────────────────────

  private refine(
    top: CNode, matTop: CNode, nv: number, position: Float32Array, normal: Float32Array, color: Float32Array, mat: Float32Array,
    fiber: Uint8Array,
  ): void {
    const N = this.N, M = N - 1, M2 = M * M;
    const cells = this.vertCells.data;
    // vertices bucketed by group (VGROUP³ cells), groups ordered by super-group (SGROUP³ cells)
    const GS = SGROUP / VGROUP, GS3 = GS * GS * GS;
    const S = Math.ceil(M / SGROUP);
    const nb = S * S * S * GS3;
    const vb = new Int32Array(nv);
    const count = new Int32Array(nb + 1);
    for (let v = 0; v < nv; v++) {
      const c = cells[v];
      const cz = (c / M2) | 0, rem = c - cz * M2, cy = (rem / M) | 0, cx = rem - cy * M;
      const sg = (((cz / SGROUP) | 0) * S + ((cy / SGROUP) | 0)) * S + ((cx / SGROUP) | 0);
      const lg = ((((cz % SGROUP) / VGROUP) | 0) * GS + (((cy % SGROUP) / VGROUP) | 0)) * GS + (((cx % SGROUP) / VGROUP) | 0);
      const b = sg * GS3 + lg;
      vb[v] = b;
      count[b + 1]++;
    }
    for (let b = 0; b < nb; b++) count[b + 1] += count[b];
    const order = new Int32Array(nv);
    const cursor = count.slice(0, nb);
    for (let v = 0; v < nv; v++) order[cursor[vb[v]]++] = v;

    const sep = matTop !== top;
    for (let sg = 0; sg < S * S * S; sg++) {
      const b0 = sg * GS3;
      if (count[b0] === count[b0 + GS3]) continue;
      const sx = (sg % S) * SGROUP, sy = (((sg / S) | 0) % S) * SGROUP, sz = ((sg / (S * S)) | 0) * SGROUP;
      const sbox = this.rangeBox(sx, sy, sz, sx + SGROUP + 1, sy + SGROUP + 1, sz + SGROUP + 1, VPAD);
      const sTree = this.cullOr(top, sbox);
      const sMat = sep ? this.cullOr(matTop, sbox) : sTree;
      // a small super-group tree is cheaper to evaluate as is than to cull per group
      const small = countLeavesCapped(sTree, SMALL_TREE + 1) <= SMALL_TREE;
      for (let lg = 0; lg < GS3; lg++) {
        const start = count[b0 + lg], end = count[b0 + lg + 1];
        if (start === end) continue;
        // cells of this group: [g, g + VGROUP) per axis; their samples reach one further
        const gx = sx + (lg % GS) * VGROUP, gy = sy + (((lg / GS) | 0) % GS) * VGROUP, gz = sz + ((lg / (GS * GS)) | 0) * VGROUP;
        const gbox = this.rangeBox(gx, gy, gz, gx + VGROUP + 1, gy + VGROUP + 1, gz + VGROUP + 1, VPAD);
        const tree = small ? sTree : this.cullOr(sTree, gbox);
        const matTree = small ? sMat : sep ? this.cullOr(sMat, gbox) : tree;
        this.refineGroup(tree, matTree, order, start, end, position, normal, color, mat, fiber, gbox);
      }
    }
    if (this.softTop) this.softGroups(this.softTop, S, count, order, normal, color, mat);
  }

  /**
   * The soft borders (softBorders()) of the vertices that can lie on one: with a vertex of another fibrous
   * tissue near, or closer than softR to a face of the chunk (the border may lie beyond it).
   */
  private softGroups(top: CNode, S: number, count: Int32Array, order: Int32Array, normal: Float32Array, color: Float32Array, mat: Float32Array): void {
    const GS = SGROUP / VGROUP, GS3 = GS * GS * GS, pat = this.tissuePatterns, { vt, P, softR, cell } = this, nv = order.length;
    // the fibrous tissue in each box of a lattice of step softR over the chunk: −1 none, −2 several
    const L = Math.ceil(((this.N + 1) * cell) / softR) + 2, tis = new Int32Array(L * L * L).fill(-1);
    const at = (v: number): number => {
      const x = Math.floor((P[v * 3] - this.mx + 2 * cell) / softR), y = Math.floor((P[v * 3 + 1] - this.my + 2 * cell) / softR), z = Math.floor((P[v * 3 + 2] - this.mz + 2 * cell) / softR);
      return (clamp(z, 0, L - 1) * L + clamp(y, 0, L - 1)) * L + clamp(x, 0, L - 1);
    };
    let several = false, first = -1;
    for (let v = 0; v < nv; v++) {
      const t = vt[v];
      if (pat[t] !== FIBER_PATTERN) continue;
      const g = at(v);
      if (tis[g] === -1) tis[g] = t; else if (tis[g] !== t) tis[g] = -2;
      if (first < 0) first = t; else if (t !== first) several = true;
    }
    const hi = (this.N - 3) * cell - softR;
    const wanted = (v: number): boolean => {
      const t = vt[v];
      if (pat[t] !== FIBER_PATTERN) return false;
      const x = P[v * 3] - this.mx, y = P[v * 3 + 1] - this.my, z = P[v * 3 + 2] - this.mz;
      if (!(x > softR && y > softR && z > softR && x < hi && y < hi && z < hi)) return true;
      if (!several) return false;
      const g = at(v);
      for (let k = -1; k <= 1; k++) for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        const u = tis[g + (k * L + j) * L + i];
        if (u !== undefined && u !== -1 && u !== t) return true;
      }
      return false;
    };
    const cand: number[] = [];
    for (let sg = 0; sg < S * S * S; sg++) {
      const sx = (sg % S) * SGROUP, sy = (Math.floor(sg / S) % S) * SGROUP, sz = Math.floor(sg / (S * S)) * SGROUP;
      // (the tree of the super-group, on demand)
      let st: CNode | null | undefined;
      for (let lg = 0; lg < GS3 && st !== null; lg++) {
        const b = sg * GS3 + lg;
        cand.length = 0;
        for (let i = count[b]; i < count[b + 1]; i++) if (wanted(order[i])) cand.push(order[i]);
        if (!cand.length) continue;
        if (st === undefined) st = this.softTree(top, this.rangeBox(sx, sy, sz, sx + SGROUP + 1, sy + SGROUP + 1, sz + SGROUP + 1, VPAD));
        if (!st) continue;
        const gx = sx + (lg % GS) * VGROUP, gy = sy + (Math.floor(lg / GS) % GS) * VGROUP, gz = sz + Math.floor(lg / (GS * GS)) * VGROUP;
        const tree = this.softTree(st, this.rangeBox(gx, gy, gz, gx + VGROUP + 1, gy + VGROUP + 1, gz + VGROUP + 1, VPAD));
        if (tree) this.softBorders(tree, cand, normal, color, mat);
      }
    }
  }

  /** Cull, falling back to the parent tree when the box is provably surface-free (cannot happen
   *  for boxes around surface vertices unless bounds and samples disagree by rounding). */
  private cullOr(tree: CNode, box: Box): CNode {
    const p = cullNear(tree, box, this.margin);
    return p === EMPTY || p === FULL ? tree : p;
  }

  /**
   * The tree for the soft borders of the vertices in a box (null: no two fibrous tissues within softR of it).
   * (Its margin: how far the points on the tangent plane lie off a surface curved as much as softR allows.)
   */
  private softTree(tree: CNode, box: Box): CNode | null {
    const p = cullNear(tree, grown(box, this.softR), 0.6 * this.softR);
    return p !== EMPTY && p !== FULL && mixedFibers(p, this.tissuePatterns) ? p : null;
  }

  /** Newton step + normal + material for the vertices order[start..end). */
  private refineGroup(
    tree: CNode, matTree: CNode, order: Int32Array, start: number, end: number,
    position: Float32Array, normal: Float32Array, color: Float32Array, mat: Float32Array, fiber: Uint8Array,
    gbox: Box,
  ): void {
    const { X, Y, Z, D, C, T, F, P, be, de } = this;
    const N = this.N, M = N - 1, M2 = M * M;
    const cell = this.cell, mx = this.mx, my = this.my, mz = this.mz;
    const cells = this.vertCells.data;
    const eG = TAP_EPS * cell;
    // separate normal taps where the tree samples a grid finer than the taps resolve (GRID_NORMAL_CELLS)
    const eN = this.gridCell > 0 ? Math.max(eG, GRID_NORMAL_CELLS * this.gridCell) : eG;
    const sepN = eN > eG * 1.0001;
    const maxStep = cell;
    const pat = this.tissuePatterns;
    const fit = this.fit;
    const fblend = Math.max(FIBER_BLEND, 1.5 * cell);
    const B = (CAP / 4) | 0;
    for (let s = start; s < end; s += B) {
      const n = Math.min(B, end - s);

      // ── 4 tetrahedral taps per vertex (eps = 0.3 cell) ──
      for (let j = 0; j < n; j++) {
        const o = order[s + j] * 3;
        const px = P[o], py = P[o + 1], pz = P[o + 2];
        const q = j * 4;
        for (let k = 0; k < 4; k++) {
          X[q + k] = px + TX[k] * eG; Y[q + k] = py + TY[k] * eG; Z[q + k] = pz + TZ[k] * eG;
        }
      }
      de.dist(tree, X, Y, Z, n * 4, D);

      // ── Newton step along the gradient of the plane fitted through the taps (value at p and
      //    gradient; exact for linear fields, O(eps²·curvature) otherwise); the normal is that
      //    gradient (an SDF gradient is constant along the normal ray, so it is also the gradient
      //    at the refined vertex) ──
      for (let j = 0; j < n; j++) {
        const v = order[s + j], o = v * 3, q = j * 4;
        const px = P[o], py = P[o + 1], pz = P[o + 2];
        let nx = 0, ny = 0, nz = 0, gxv = 0, gyv = 0, gzv = 0;
        if (linearFit(X, Y, Z, D, q, px, py, pz, fit)) {
          gxv = fit.gx; gyv = fit.gy; gzv = fit.gz;
          const g2 = gxv * gxv + gyv * gyv + gzv * gzv;
          if (g2 > 1e-12) {
            let k = -fit.d / g2;
            const len = Math.abs(k) * Math.sqrt(g2);
            if (len > maxStep) k *= maxStep / len;
            nx = gxv * k; ny = gyv * k; nz = gzv * k;
          }
        }
        let l = Math.sqrt(gxv * gxv + gyv * gyv + gzv * gzv);
        if (!(l > 1e-12)) { gxv = 0; gyv = 1; gzv = 0; l = 1; }
        normal[o] = gxv / l; normal[o + 1] = gyv / l; normal[o + 2] = gzv / l;
        // clamp into the vertex's cell (± CLAMP cells)
        const c = cells[v];
        const cz = (c / M2) | 0, rem = c - cz * M2, cy = (rem / M) | 0, cx = rem - cy * M;
        const lx = mx + (cx - 1 - CLAMP) * cell, ly = my + (cy - 1 - CLAMP) * cell, lz = mz + (cz - 1 - CLAMP) * cell;
        const span = (1 + 2 * CLAMP) * cell;
        P[o] = clamp(px + nx, lx, lx + span);
        P[o + 1] = clamp(py + ny, ly, ly + span);
        P[o + 2] = clamp(pz + nz, lz, lz + span);
      }

      // ── normals from wider taps at the refined positions (grid trees, GRID_NORMAL_CELLS) ──
      if (sepN) {
        for (let j = 0; j < n; j++) {
          const o = order[s + j] * 3, q = j * 4;
          for (let k = 0; k < 4; k++) {
            X[q + k] = P[o] + TX[k] * eN; Y[q + k] = P[o + 1] + TY[k] * eN; Z[q + k] = P[o + 2] + TZ[k] * eN;
          }
        }
        de.dist(tree, X, Y, Z, n * 4, D);
        for (let j = 0; j < n; j++) {
          const o = order[s + j] * 3, q = j * 4;
          if (!linearFit(X, Y, Z, D, q, P[o], P[o + 1], P[o + 2], fit)) continue;
          const l = Math.sqrt(fit.gx * fit.gx + fit.gy * fit.gy + fit.gz * fit.gz);
          if (!(l > 1e-12)) continue;
          normal[o] = fit.gx / l; normal[o + 1] = fit.gy / l; normal[o + 2] = fit.gz / l;
        }
      }

      // ── materials at the final positions ──
      for (let j = 0; j < n; j++) {
        const o = order[s + j] * 3;
        X[j] = P[o]; Y[j] = P[o + 1]; Z[j] = P[o + 2];
      }
      be.mat(matTree, X, Y, Z, n, D, C, T, F);
      if (this.fcand.length) this.fiberFallback(n, gbox);
      for (let j = 0; j < n; j++) {
        const v = order[s + j], o = v * 3, q = j * CH;
        const [kr, kg, kb] = this.varyAt(T[j] | 0, F[j], F[CAP + j], F[2 * CAP + j], fblend, X[j], Y[j], Z[j]);
        color[o] = C[q] * kr; color[o + 1] = C[q + 1] * kg; color[o + 2] = C[q + 2] * kb;
        const m4 = v * 4;
        mat[m4] = C[q + 3]; mat[m4 + 1] = C[q + 4]; mat[m4 + 2] = C[q + 5];
        mat[m4 + 3] = pat[T[j] | 0] ?? 0;
        // muscle-fibre records (same pass: no extra SDF evaluation; −1: an unresolved clip, none)
        encodeFiberPair(F[j], F[CAP + j], F[2 * CAP + j], fblend, fiber, m4);
        position[o] = P[o] - mx; position[o + 1] = P[o + 1] - my; position[o + 2] = P[o + 2] - mz;
      }
      if (this.softTop) for (let j = 0; j < n; j++) { const v = order[s + j]; this.vt[v] = T[j]; this.vf[v] = F[j]; }
    }
  }

  /**
   * Colour factor of a point of tissue `tid` (tissueVary; fibre record `f1`, runner-up `f2` at `gap`): blotches
   * with soft edges, two octaves; in a tissue with fibres streaks along them. The array is reused.
   */
  private varyAt(tid: number, f1: number, f2: number, gap: number, fblend: number, x: number, y: number, z: number): number[] {
    const vary = this.vary, k = this.kv;
    k[0] = k[1] = k[2] = 1;
    if (!vary) return k;
    const o = tid * VARY, amount = vary[o + 4];
    if (!(amount > 0)) return k;
    const f = vary[o + 3], x0 = x * f, y0 = y * f, z0 = z * f;
    let b = 0.67 * vnoise(x0, y0, z0, 3) + 0.33 * vnoise(x0 * 2.7 + 5.2, y0 * 2.7, z0 * 2.7, 4);
    const r1 = f1 > 0 ? this.frec.get(f1) : undefined;
    if (r1) {
      let e = fiberNoise(r1, x, y, z, f);
      // (across the border of two records as their fibres: encodeFiberPair)
      const r2 = f2 > 0 && f2 !== f1 && gap < fblend ? this.frec.get(f2) : undefined;
      if (r2) { const h = 1 - gap / fblend; e += (fiberNoise(r2, x, y, z, f) - e) * 0.5 * h * h; }
      b = VARY_PLAIN * b + (1 - VARY_PLAIN) * e;
    }
    let t = 0.35 + 0.95 * b;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    t *= t * (3 - 2 * t) * amount;
    k[0] += (vary[o] - 1) * t; k[1] += (vary[o + 1] - 1) * t; k[2] += (vary[o + 2] - 1) * t;
    return k;
  }

  /**
   * Soft borders (SOFT_WIDTH) of the vertices `cand` of a group: colour, roughness, wetness and bump
   * where another fibrous tissue lies on top within softR. `tree`: exact on the points round them.
   */
  private softBorders(tree: CNode, cand: readonly number[], normal: Float32Array, color: Float32Array, mat: Float32Array): void {
    const { X, Y, Z, D, C, T, F, P, be, softV: V, softD: B, vt, vf } = this, pat = this.tissuePatterns;
    // the points of vertex v (moved by m) on the tangent plane, a little over the surface (where it is
    // hollow the plane dips into it, to what lies underneath), from index i on
    const lift = 0.25 * this.softR;
    const place = (v: number, ring: readonly (readonly number[])[], r1: number, i: number, mx: number, my: number, mz: number): void => {
      const o = v * 3, nx = normal[o], ny = normal[o + 1], nz = normal[o + 2];
      // (a frame that is continuous in the normal on either half of the sphere)
      const g = nz < 0 ? -1 : 1, h = -1 / (g + nz), xy = nx * ny * h;
      const ux = 1 + g * nx * nx * h, uy = g * xy, uz = -g * nx, vx = xy, vy = g + ny * ny * h, vz = -ny;
      const px = P[o] + nx * lift + mx, py = P[o + 1] + ny * lift + my, pz = P[o + 2] + nz * lift + mz;
      for (const q of ring) {
        const c = q[0] * r1, d = q[1] * r1;
        X[i] = px + ux * c + vx * d; Y[i] = py + uy * c + vy * d; Z[i++] = pz + uz * c + vz * d;
      }
    };
    // 1. the vertices with another tissue within softR, and the way across the border there
    V.length = B.length = 0;
    const K = SOFT_PROBE.length, N1 = Math.floor(CAP / K), green = this.channels;
    for (let from = 0; from < cand.length; from += N1) {
      const to = Math.min(cand.length, from + N1);
      for (let a = from; a < to; a++) place(cand[a], SOFT_PROBE, this.softR, (a - from) * K, 0, 0, 0);
      be.mat(tree, X, Y, Z, (to - from) * K, D, C, T, F);
      for (let a = from; a < to; a++) {
        const e = (a - from) * K, v = cand[a], o = v * 3, tc = vt[v];
        let near = false, rec = 0, bx = 0, by = 0, bz = 0;
        for (let k = 0; k < K; k++) {
          const t = T[e + k] | 0;
          if (t === tc || pat[t] !== FIBER_PATTERN) continue;
          near = true;
          // (towards the paler tissue; the strands follow the fibres of the flesh)
          const pale = green[t * CH + 1] > green[tc * CH + 1] ? 1 : -1;
          if (pale < 0 && !rec) rec = F[e + k];
          bx += pale * (X[e + k] - P[o] - normal[o] * lift); by += pale * (Y[e + k] - P[o + 1] - normal[o + 1] * lift); bz += pale * (Z[e + k] - P[o + 2] - normal[o + 2] * lift);
        }
        if (!near) continue;
        if (!rec) rec = vf[v];
        const l = Math.hypot(bx, by, bz), r = rec > 0 && this.softAmp > 0 && l > 1e-9 ? this.frec.get(rec) : undefined;
        const m = r ? (this.softAmp * strand(r, P[o], P[o + 1], P[o + 2])) / Math.max(l, this.softR) : 0;
        V.push(v);
        B.push(bx * m, by * m, bz * m);
      }
    }
    // 2. their material: the mean round the moved point
    const K2 = SOFT_RING.length, N2 = Math.floor(CAP / K2), W = this.softR - this.softAmp;
    for (let from = 0; from < V.length; from += N2) {
      const to = Math.min(V.length, from + N2);
      for (let a = from; a < to; a++) place(V[a], SOFT_RING, W, (a - from) * K2, B[a * 3], B[a * 3 + 1], B[a * 3 + 2]);
      be.mat(tree, X, Y, Z, (to - from) * K2, D, C, T, F);
      for (let a = from; a < to; a++) {
        const e = (a - from) * K2, v = V[a];
        let w = 0, R = 0, G = 0, Bl = 0, ro = 0, we = 0, bu = 0;
        for (let k = 0; k < K2; k++) {
          const i = e + k, tid = T[i] | 0;
          // (a tissue of another kind — bone at an insertion — keeps its own crisp border)
          if (pat[tid] !== FIBER_PATTERN) continue;
          const q = i * CH, wk = SOFT_RING[k][2], kv = this.varyAt(tid, F[i], 0, NO_GAP, 1, X[i], Y[i], Z[i]);
          w += wk;
          R += wk * C[q] * kv[0]; G += wk * C[q + 1] * kv[1]; Bl += wk * C[q + 2] * kv[2];
          ro += wk * C[q + 3]; we += wk * C[q + 4]; bu += wk * C[q + 5];
        }
        if (!w) continue;
        const o = v * 3, m4 = v * 4;
        color[o] = R / w; color[o + 1] = G / w; color[o + 2] = Bl / w;
        mat[m4] = ro / w; mat[m4 + 1] = we / w; mat[m4 + 2] = bu / w;
      }
    }
  }

  /**
   * Fibres of clipping surfaces whose clipped muscle the chunk's cull removed. A muscle clipped by a
   * shared fibreless clip (e.g. the skin region of a whole group, `(∪ muscles) ∩ clip`) shows its own
   * fibres there (BatchEvaluator.mat) — unless the chunk lies deep inside the muscle: cull() then
   * prunes the union as FULL and only the clip is left, without fibres. Vertices of a fibre-pattern
   * tissue won by such a clip (F = −1, FiberMark.fc) take the record of the fibre SOURCE
   * (FiberMark.fs: the volume of a fiber() subtree in the full material tree) of the same tissue
   * that contains them (within one cell; the innermost of nested sources, else the deepest) — other
   * tissues and untagged muscles keep theirs. Sources are pre-selected per chunk (bounds) and per
   * vertex group (one evaluation at the group centre, Lipschitz bound); a source containing the whole
   * group decides without per-vertex evaluation (the usual case). Counted in primEvals (leaves of the
   * source per evaluation).
   */
  private fiberFallback(n: number, gbox: Box): void {
    const { X, Y, Z, F, T } = this, pat = this.tissuePatterns, be = this.be;
    let need = false;
    for (let j = 0; j < n; j++) if (F[j] < 0 && pat[T[j] | 0] === FIBER_PATTERN) { need = true; break; }
    if (!need) return;
    const g = this.gcand, gv = this.gval;
    g.length = 0;
    const cx = (gbox[0] + gbox[3]) / 2, cy = (gbox[1] + gbox[4]) / 2, cz = (gbox[2] + gbox[5]) / 2;
    // (1.5 × the half diagonal: ellipsoid estimates and stretched frames are not exactly 1-Lipschitz)
    const R = 0.75 * Math.hypot(gbox[3] - gbox[0], gbox[4] - gbox[1], gbox[5] - gbox[2]);
    const tol = this.cell;
    for (const c of this.fcand) {
      const b = c.node.bb;
      if (pat[c.tid] !== FIBER_PATTERN) continue;
      if (b[0] > gbox[3] + tol || b[3] < gbox[0] - tol || b[1] > gbox[4] + tol || b[4] < gbox[1] - tol || b[2] > gbox[5] + tol || b[5] < gbox[2] - tol) continue;
      be.primEvals += c.leaves;
      const d = evalD(c.node, cx, cy, cz);
      if (d - R < tol) { gv[g.length] = d; g.push(c); }
    }
    if (!g.length) return;
    for (let j = 0; j < n; j++) {
      if (F[j] >= 0 || pat[T[j] | 0] !== FIBER_PATTERN) continue;
      const tid = T[j];
      // a source of this tissue containing the whole group decides without evaluating the vertex
      let id = 0, depth = -1, best = Infinity;
      for (let k = 0; k < g.length; k++) {
        const c = g[k];
        if (c.tid !== tid || !(gv[k] + R < 0)) continue;
        if (c.depth > depth || (c.depth === depth && gv[k] < best)) { depth = c.depth; best = gv[k]; id = c.id; }
      }
      if (!id) {
        const x = X[j], y = Y[j], z = Z[j];
        best = tol;
        for (const c of g) {
          if (c.tid !== tid) continue;
          const b = c.node.bb;
          if (x < b[0] || x > b[3] || y < b[1] || y > b[4] || z < b[2] || z > b[5]) continue;
          be.primEvals += c.leaves;
          const d = evalD(c.node, x, y, z);
          if (d < tol && (c.depth > depth || (c.depth === depth && d < best))) { depth = c.depth; best = d; id = c.id; }
        }
      }
      F[j] = id;
    }
  }

  // ───────────────────────── hull depth / occlusion statistics ─────────────────────────

  /**
   * Signed distance of every final vertex (this.P) to the hull, exact within ±DEPTH_CAP and clamped
   * to it: the hull culled with that margin for the vertex bounds (+ OPEN_EPS for hullOpen's gradient
   * taps), then per OCC_GROUP³-cell vertex block (blocks provably beyond the cap get ±DEPTH_CAP
   * without evaluation; the block trees are kept for hullOpen).
   */
  private hullDepth(nv: number, lbox: Float32Array, out: Float32Array): void {
    const cap = DEPTH_CAP, h = this.hull, e = OPEN_EPS;
    const gh = this.groupHull;
    gh.length = 0;
    if (!h) { out.fill(cap); return; }
    const mx = this.mx, my = this.my, mz = this.mz;
    const t = cull(h, [mx + lbox[0] - e, my + lbox[1] - e, mz + lbox[2] - e, mx + lbox[3] + e, my + lbox[4] + e, mz + lbox[5] + e], cap);
    if (t === EMPTY || t === FULL) { out.fill(t === EMPTY ? cap : -cap); return; }
    const [order, start, gb] = (this.groups ??= this.occGroups(nv));
    const { X, Y, Z, D, P, de } = this;
    const ng = start.length - 1;
    for (let g = 0; g < ng; g++) {
      gh.push(null);
      const s0 = start[g], s1 = start[g + 1];
      if (s0 === s1) continue;
      const o6 = g * 6;
      const gt = cull(t, [gb[o6] - e, gb[o6 + 1] - e, gb[o6 + 2] - e, gb[o6 + 3] + e, gb[o6 + 4] + e, gb[o6 + 5] + e], cap);
      if (gt === EMPTY || gt === FULL) {
        const v = gt === EMPTY ? cap : -cap;
        for (let s = s0; s < s1; s++) out[order[s]] = v;
        continue;
      }
      gh[g] = gt;
      for (let s = s0; s < s1; s += OCC_BATCH) {
        const n = Math.min(OCC_BATCH, s1 - s);
        for (let j = 0; j < n; j++) {
          const o = order[s + j] * 3;
          X[j] = P[o]; Y[j] = P[o + 1]; Z[j] = P[o + 2];
        }
        de.dist(gt, X, Y, Z, n, D);
        for (let j = 0; j < n; j++) {
          const d = D[j];
          out[order[s + j]] = d >= cap || d <= -cap ? (d > 0 ? cap : -cap) : d;
        }
      }
    }
  }

  /**
   * The opening attribute (ChunkMeshData.open) of the vertices that need it (see OPEN_SURFACE: deeper
   * than that below the hull, within the cap, used by an exposed face): the hull gradient from three
   * taps (+OPEN_EPS along x, y, z) and the depth sample — the plane through the four, at the float32
   * positions actually evaluated, with the block trees of hullDepth. OPEN_NONE elsewhere.
   */
  private hullOpen(
    nv: number, normal: Float32Array, depth: Float32Array, open: Float32Array, interior: Uint8Array | null, timing?: MeshTiming,
  ): void {
    open.fill(OPEN_NONE);
    const gh = this.groupHull;
    if (!gh.length) return;
    const cap = DEPTH_CAP, e = OPEN_EPS;
    // vertices of exposed faces (a quad is interior when all four of its vertices are)
    let need: Uint8Array | null = null;
    if (interior) {
      need = new Uint8Array(nv);
      const q = this.quads, qv = q.v;
      for (let i = 0, nq = q.count; i < nq; i++) {
        const o = i * 4, a = qv[o], b = qv[o + 1], c = qv[o + 2], d = qv[o + 3];
        if (!(interior[a] && interior[b] && interior[c] && interior[d])) need[a] = need[b] = need[c] = need[d] = 1;
      }
    }
    const [order, start] = this.groups!;
    const { X, Y, Z, D, P, de, VI, fit } = this;
    const CX = this.CX, CY = this.CY, CZ = this.CZ, CD = this.CD, F4 = this.F4;
    const e0 = de.primEvals;
    const ng = start.length - 1;
    for (let g = 0; g < ng; g++) {
      const gt = gh[g];
      if (!gt) continue;
      const s0 = start[g], s1 = start[g + 1];
      let s = s0;
      while (s < s1) {
        // the next batch of vertices that need the attribute
        let m = 0;
        for (; s < s1 && m < OCC_BATCH; s++) {
          const v = order[s], d = depth[v];
          if (!(d < -OPEN_SURFACE && d > -cap) || (need && !need[v])) continue;
          const o = v * 3;
          VI[m] = v; CX[m] = P[o]; CY[m] = P[o + 1]; CZ[m] = P[o + 2]; CD[m] = d;
          m++;
        }
        if (!m) continue;
        for (let i = 0; i < m; i++) {
          const q = i * 3, x = CX[i], y = CY[i], z = CZ[i];
          X[q] = x + e; Y[q] = y; Z[q] = z;
          X[q + 1] = x; Y[q + 1] = y + e; Z[q + 1] = z;
          X[q + 2] = x; Y[q + 2] = y; Z[q + 2] = z + e;
        }
        de.dist(gt, X, Y, Z, m * 3, D);
        for (let i = 0; i < m; i++) {
          const q = i * 3, v = VI[i];
          F4[0] = CX[i]; F4[4] = CY[i]; F4[8] = CZ[i]; F4[12] = CD[i];
          for (let k = 0; k < 3; k++) {
            F4[1 + k] = X[q + k]; F4[5 + k] = Y[q + k]; F4[9 + k] = Z[q + k]; F4[13 + k] = D[q + k];
          }
          let val = OPEN_NONE;
          if (linearFit(this.FX, this.FY, this.FZ, this.FD, 0, CX[i], CY[i], CZ[i], fit)) {
            const gl = Math.sqrt(fit.gx * fit.gx + fit.gy * fit.gy + fit.gz * fit.gz);
            if (gl > 1e-6) {
              const o = v * 3;
              let c = (normal[o] * fit.gx + normal[o + 1] * fit.gy + normal[o + 2] * fit.gz) / gl;
              c = c > 1 ? 1 : c < -1 ? -1 : c;
              val = OPEN_NONE + c;
            }
          }
          open[v] = val;
        }
      }
    }
    if (timing) timing.evalsOpen += de.primEvals - e0;
  }

  /**
   * Interior vertices (1): more than EXPOSE_CELLS cells (at least EXPOSE_MIN) below the hull (from
   * `depth`) and farther than that from every lumen. Null when every vertex is exposed.
   */
  private interiorVertices(nv: number, lbox: Float32Array, depth: Float32Array): Uint8Array | null {
    const E = Math.max(EXPOSE_CELLS * this.cell, EXPOSE_MIN);
    if (E >= DEPTH_CAP) return null;
    const out = new Uint8Array(nv);
    let cand = 0;
    for (let v = 0; v < nv; v++) if (depth[v] < -E) { out[v] = 1; cand++; }
    if (!cand) return null;
    const mx = this.mx, my = this.my, mz = this.mz;
    const t = cull(this.lumenAll!, [mx + lbox[0], my + lbox[1], mz + lbox[2], mx + lbox[3], my + lbox[4], mz + lbox[5]], E);
    if (t === EMPTY) return out;
    if (t === FULL) return null;
    const [order, start, gb] = (this.groups ??= this.occGroups(nv));
    const { X, Y, Z, D, P, de } = this;
    const ng = start.length - 1;
    for (let g = 0; g < ng; g++) {
      const s0 = start[g], s1 = start[g + 1];
      if (s0 === s1) continue;
      const o6 = g * 6;
      const gt = cull(t, [gb[o6], gb[o6 + 1], gb[o6 + 2], gb[o6 + 3], gb[o6 + 4], gb[o6 + 5]], E);
      if (gt === EMPTY) continue;
      if (gt === FULL) {
        for (let s = s0; s < s1; s++) out[order[s]] = 0;
        continue;
      }
      // only the candidates of the block are evaluated (vertices near the skin are exposed anyway)
      let n = 0;
      const flush = (): void => {
        de.dist(gt, X, Y, Z, n, D);
        for (let j = 0; j < n; j++) if (!(D[j] > E)) out[this.VI[j]] = 0;
        n = 0;
      };
      for (let s = s0; s < s1; s++) {
        const v = order[s];
        if (!out[v]) continue;
        const o = v * 3;
        X[n] = P[o]; Y[n] = P[o + 1]; Z[n] = P[o + 2]; this.VI[n] = v;
        if (++n === OCC_BATCH) flush();
      }
      if (n) flush();
    }
    return out;
  }

  /**
   * [max of field 0, min of fields 1…] over the final vertex positions, clamped to ±OCC_CAP cells
   * (exact inside: cull() keeps values within its margin exact and bounds the rest beyond it), and
   * only resolved down to −OCC_NEAR cells (max) / +OCC_NEAR cells (min). Field 0 is the body hull (a
   * surface deep below the skin), the others are lumen systems (a surface far from a cavity). When
   * field 0 is the mesher's hull, its maximum comes from the vertex depths (exact within DEPTH_CAP,
   * which exceeds OCC_CAP cells at every chunk resolution ≥ 16).
   */
  private occStats(nv: number, lbox: Float32Array, depth: Float32Array): Float32Array {
    const F = this.occFields, M = OCC_CAP * this.cell, near = OCC_NEAR * this.cell;
    const out = new Float32Array(F.length);
    const mx = this.mx, my = this.my, mz = this.mz;
    const box: Box = [mx + lbox[0], my + lbox[1], mz + lbox[2], mx + lbox[3], my + lbox[4], mz + lbox[5]];
    const { X, Y, Z, D, P, de } = this;
    for (let f = 0; f < F.length; f++) {
      const wantMax = f === 0;
      if (f === 0 && F[0] === this.hull && M <= DEPTH_CAP) {
        let best = -Infinity;
        for (let v = 0; v < nv; v++) if (depth[v] > best) best = depth[v];
        out[0] = Math.max(-M, Math.min(M, best));
        continue;
      }
      const t = cull(F[f], box, M);
      if (t === EMPTY || t === FULL) {
        out[f] = t === EMPTY ? M : -M;
        continue;
      }
      // vertices bucketed by OCC_GROUP³-cell blocks: most fields are decided per block by culling
      const [order, start, gb] = (this.groups ??= this.occGroups(nv));
      let best = wantMax ? -M : M;
      const ng = start.length - 1;
      for (let g = 0; g < ng && !(wantMax ? best >= -near : best <= near); g++) {
        const s0 = start[g], s1 = start[g + 1];
        if (s0 === s1) continue;
        const o6 = g * 6;
        const gt = cull(t, [gb[o6], gb[o6 + 1], gb[o6 + 2], gb[o6 + 3], gb[o6 + 4], gb[o6 + 5]], M);
        // a block beyond ±M decides the extreme at the cap: EMPTY (field ≥ M everywhere) raises the
        // max to M, FULL (≤ −M, e.g. a membrane deep inside a cavity) lowers the min to −M
        if (gt === EMPTY) { if (wantMax) best = M; continue; }
        if (gt === FULL) { if (!wantMax) best = -M; continue; }
        for (let s = s0; s < s1; s += OCC_BATCH) {
          const n = Math.min(OCC_BATCH, s1 - s);
          for (let j = 0; j < n; j++) {
            const o = order[s + j] * 3;
            X[j] = P[o]; Y[j] = P[o + 1]; Z[j] = P[o + 2];
          }
          de.dist(gt, X, Y, Z, n, D);
          if (wantMax) { for (let j = 0; j < n; j++) if (D[j] > best) best = D[j]; }
          else for (let j = 0; j < n; j++) if (D[j] < best) best = D[j];
        }
      }
      out[f] = Math.max(-M, Math.min(M, best));
    }
    return out;
  }

  /** Vertices sorted by OCC_GROUP³-cell block: order, block starts, block vertex bounds (world). */
  private occGroups(nv: number): [Int32Array, Int32Array, Float64Array] {
    const P = this.P, gs = OCC_GROUP * this.cell, mx = this.mx - this.cell, my = this.my - this.cell, mz = this.mz - this.cell;
    const G = Math.ceil((this.N + 1) / OCC_GROUP) + 1, G3 = G * G * G;
    const gid = new Int32Array(nv), start = new Int32Array(G3 + 1);
    const clampG = (v: number): number => (v < 0 ? 0 : v >= G ? G - 1 : v);
    for (let v = 0; v < nv; v++) {
      const o = v * 3;
      const g = (clampG(Math.floor((P[o + 2] - mz) / gs)) * G + clampG(Math.floor((P[o + 1] - my) / gs))) * G + clampG(Math.floor((P[o] - mx) / gs));
      gid[v] = g;
      start[g + 1]++;
    }
    for (let g = 0; g < G3; g++) start[g + 1] += start[g];
    const order = new Int32Array(nv), cur = start.slice(0, G3);
    const gb = new Float64Array(G3 * 6);
    for (let g = 0; g < G3; g++) { gb[g * 6] = gb[g * 6 + 1] = gb[g * 6 + 2] = Infinity; gb[g * 6 + 3] = gb[g * 6 + 4] = gb[g * 6 + 5] = -Infinity; }
    for (let v = 0; v < nv; v++) {
      const g = gid[v], o = v * 3, b = g * 6;
      order[cur[g]++] = v;
      for (let a = 0; a < 3; a++) {
        if (P[o + a] < gb[b + a]) gb[b + a] = P[o + a];
        if (P[o + a] > gb[b + 3 + a]) gb[b + 3 + a] = P[o + a];
      }
    }
    return [order, start, gb];
  }

  // ───────────────────────── index buffer ─────────────────────────

  private build(
    nv: number, position: Float32Array, normal: Float32Array, color: Float32Array, mat: Float32Array, fiber: Uint8Array,
    depth: Float32Array, open: Float32Array, bbox: Float32Array, sphere: Float32Array, interior: Uint8Array | null,
  ): ChunkMeshData {
    const q = this.quads, P = this.P;
    const nq = q.count, qv = q.v, qc = q.cls;
    // index class of each quad: its face class, + INTERIOR when all four vertices are interior
    if (interior)
      for (let i = 0; i < nq; i++) {
        const o = i * 4;
        if (interior[qv[o]] && interior[qv[o + 1]] && interior[qv[o + 2]] && interior[qv[o + 3]]) qc[i] += INTERIOR;
      }
    const classStart = new Uint32Array(INDEX_CLASSES + 1);
    for (let i = 0; i < nq; i++) classStart[qc[i] + 1] += 6;
    for (let k = 0; k < INDEX_CLASSES; k++) classStart[k + 1] += classStart[k];
    const index = nv <= 65535 ? new Uint16Array(nq * 6) : new Uint32Array(nq * 6);
    const cur = classStart.slice(0, INDEX_CLASSES);
    for (let i = 0; i < nq; i++) {
      const o = i * 4;
      const a = qv[o], b = qv[o + 1], c = qv[o + 2], d = qv[o + 3];
      // Split along the shorter diagonal (better triangles) unless that folds a triangle against
      // the SDF normals while the other diagonal does not (twisted quads at creases / thin walls).
      let useAC = dist2(P, a, c) <= dist2(P, b, d);
      const sAC = Math.min(facing(P, normal, a, b, c), facing(P, normal, a, c, d));
      const sBD = Math.min(facing(P, normal, a, b, d), facing(P, normal, b, c, d));
      if (useAC ? sAC < 0 && sBD > sAC : sBD < 0 && sAC > sBD) useAC = !useAC;
      let w = cur[qc[i]];
      if (useAC) {
        index[w++] = a; index[w++] = b; index[w++] = c;
        index[w++] = a; index[w++] = c; index[w++] = d;
      } else {
        index[w++] = a; index[w++] = b; index[w++] = d;
        index[w++] = b; index[w++] = c; index[w++] = d;
      }
      cur[qc[i]] = w;
    }
    let fibers = false;
    for (let v = 0; v < nv && !fibers; v++) fibers = (fiber[4 * v] | fiber[4 * v + 1]) !== 0;
    return { vertexCount: nv, position, normal, color, mat, fiber, fibers, depth, open, index, classStart, bbox, sphere };
  }
}

/** Local AABB [min xyz, max xyz] and bounding sphere [centre, r] of the vertices. */
function bounds(nv: number, position: Float32Array): [Float32Array, Float32Array] {
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let v = 0; v < nv; v++) {
    const o = v * 3, x = position[o], y = position[o + 1], z = position[o + 2];
    if (x < x0) x0 = x; if (x > x1) x1 = x;
    if (y < y0) y0 = y; if (y > y1) y1 = y;
    if (z < z0) z0 = z; if (z > z1) z1 = z;
  }
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, cz = (z0 + z1) / 2;
  let r2 = 0;
  for (let v = 0; v < nv; v++) {
    const o = v * 3;
    const dx = position[o] - cx, dy = position[o + 1] - cy, dz = position[o + 2] - cz;
    const d = dx * dx + dy * dy + dz * dz;
    if (d > r2) r2 = d;
  }
  return [new Float32Array([x0, y0, z0, x1, y1, z1]), new Float32Array([cx, cy, cz, Math.sqrt(r2) * 1.0001 + 1e-9])];
}

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/**
 * Cosine between the geometric normal of triangle (a, b, c) and the summed SDF normals of its
 * vertices: < 0 means the triangle is folded (faces inwards). Degenerate triangles return 0.
 */
function facing(P: Float64Array, N: Float32Array, a: number, b: number, c: number): number {
  const i = a * 3, j = b * 3, k = c * 3;
  const ux = P[j] - P[i], uy = P[j + 1] - P[i + 1], uz = P[j + 2] - P[i + 2];
  const vx = P[k] - P[i], vy = P[k + 1] - P[i + 1], vz = P[k + 2] - P[i + 2];
  const fx = uy * vz - uz * vy, fy = uz * vx - ux * vz, fz = ux * vy - uy * vx;
  const nx = N[i] + N[j] + N[k], ny = N[i + 1] + N[j + 1] + N[k + 1], nz = N[i + 2] + N[j + 2] + N[k + 2];
  const l = Math.sqrt((fx * fx + fy * fy + fz * fz) * (nx * nx + ny * ny + nz * nz));
  return l > 0 ? (fx * nx + fy * ny + fz * nz) / l : 0;
}

function dist2(P: Float64Array, a: number, b: number): number {
  const i = a * 3, j = b * 3;
  const dx = P[i] - P[j], dy = P[i + 1] - P[j + 1], dz = P[i + 2] - P[j + 2];
  return dx * dx + dy * dy + dz * dz;
}

/**
 * Fit d(q) ≈ d0 + g·(q − p) through the 4 taps at X/Y/Z[o..o+3] (the float32 positions that were
 * actually evaluated). Returns false for a degenerate tap set.
 */
function linearFit(
  X: Float32Array, Y: Float32Array, Z: Float32Array, D: Float32Array, o: number,
  px: number, py: number, pz: number, out: { d: number; gx: number; gy: number; gz: number },
): boolean {
  const ox = X[o] - px, oy = Y[o] - py, oz = Z[o] - pz, d0 = D[o];
  const a1x = X[o + 1] - X[o], a1y = Y[o + 1] - Y[o], a1z = Z[o + 1] - Z[o];
  const a2x = X[o + 2] - X[o], a2y = Y[o + 2] - Y[o], a2z = Z[o + 2] - Z[o];
  const a3x = X[o + 3] - X[o], a3y = Y[o + 3] - Y[o], a3z = Z[o + 3] - Z[o];
  const r1 = D[o + 1] - d0, r2 = D[o + 2] - d0, r3 = D[o + 3] - d0;
  // rows a1..a3; g = (r1 (a2×a3) + r2 (a3×a1) + r3 (a1×a2)) / det
  const c23x = a2y * a3z - a2z * a3y, c23y = a2z * a3x - a2x * a3z, c23z = a2x * a3y - a2y * a3x;
  const c31x = a3y * a1z - a3z * a1y, c31y = a3z * a1x - a3x * a1z, c31z = a3x * a1y - a3y * a1x;
  const c12x = a1y * a2z - a1z * a2y, c12y = a1z * a2x - a1x * a2z, c12z = a1x * a2y - a1y * a2x;
  const det = a1x * c23x + a1y * c23y + a1z * c23z;
  if (!(Math.abs(det) > 0) || !Number.isFinite(det)) return false;
  const id = 1 / det;
  const gx = (r1 * c23x + r2 * c31x + r3 * c12x) * id;
  const gy = (r1 * c23y + r2 * c31y + r3 * c12y) * id;
  const gz = (r1 * c23z + r2 * c31z + r3 * c12z) * id;
  if (!Number.isFinite(gx + gy + gz)) return false;
  out.gx = gx; out.gy = gy; out.gz = gz;
  out.d = d0 - (ox * gx + oy * gy + oz * gz);
  return true;
}
