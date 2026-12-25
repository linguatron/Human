/**
 * SDF scene description types.
 *
 * The whole anatomy is described as a tree of plain JSON-serialisable objects
 * (so it can be sent to Web Workers via structured clone). Units: metres.
 * Sampled 'grid' leaves only reference their data by id (sdf/grid.ts: the grid store, posted to
 * every worker once at init), so trees stay small and JSON-serialisable.
 * Coordinate system: +Y up, +Z forward (face direction), +X = body's LEFT side.
 */

export type V3 = [number, number, number];
/** Row-major 3x3 rotation matrix mapping WORLD offsets into the primitive's LOCAL frame. */
export type M3 = [number, number, number, number, number, number, number, number, number];

/** Axis-aligned bounding box: [minX, minY, minZ, maxX, maxY, maxZ]. */
export type Box = [number, number, number, number, number, number];

// ───────────────────────────── primitives (leaves) ─────────────────────────────

export interface PrimBase {
  /** Tissue key (see anatomy/tissues.ts). Resolved to a numeric id at compile time. */
  t?: string;
  /** Label key (anatomical structure, see LabelDef). Resolved to numeric id at compile time. */
  l?: string;
}

export interface Sphere extends PrimBase { k: 'sphere'; c: V3; r: number }
/** Ellipsoid with radii r along LOCAL axes; m rotates world→local. */
export interface Ellipsoid extends PrimBase { k: 'ellipsoid'; c: V3; r: V3; m?: M3 }
export interface Capsule extends PrimBase { k: 'capsule'; a: V3; b: V3; r: number }
/** Round cone: sphere ra at a, sphere rb at b, tangent cone between. */
export interface Cone extends PrimBase {
  k: 'cone'; a: V3; b: V3; ra: number; rb: number;
  /** Radii (m) up to which coarse meshes may raise the ends of a strand (meshing/inflate.ts): below the gaps to its neighbours. */
  room?: [number, number];
}
/** Box with half-extents h (LOCAL), optional edge rounding. */
export interface BoxPrim extends PrimBase { k: 'box'; c: V3; h: V3; m?: M3; round?: number }
/** Torus lying in LOCAL XZ plane (axis = local +Y). */
export interface Torus extends PrimBase { k: 'torus'; c: V3; R: number; r: number; m?: M3 }
/**
 * Capped torus (arc) in LOCAL XY plane, symmetric around local +Y.
 * `ang` = half opening angle in radians (π = full ring). Arc centre point is at local (0, R, 0).
 */
export interface Arc extends PrimBase { k: 'arc'; c: V3; R: number; r: number; ang: number; m?: M3 }
/** Capped cylinder between a and b with radius r. */
export interface Cylinder extends PrimBase { k: 'cylinder'; a: V3; b: V3; r: number; round?: number }
/**
 * Tube along a polyline. r[i] = radius at pts[i] (linearly interpolated).
 * Optional ring modulation along arc length: radius *= 1 + ringAmp * ringShape(s / ringPeriod)
 * (used for tracheal rings, colon haustra, intestinal folds). s0 = arc-length offset of pts[0].
 * Long tubes are automatically split into short leaves by the compiler.
 */
export interface Tube extends PrimBase {
  k: 'tube'; pts: V3[]; r: number[];
  ringAmp?: number; ringPeriod?: number; s0?: number;
  /** Coarsest cell (m) that still shows the tube: larger cells leave it out instead of swelling it (meshing/inflate.ts). */
  fine?: number;
}
/** Half-space: d = dot(p, n) - o  (solid where dot(p,n) < o). n must be unit length. */
export interface Plane extends PrimBase { k: 'plane'; n: V3; o: number }
/**
 * Sampled signed-distance grid (sdf/grid.ts): the field of the grid asset `id` registered in the
 * grid store, placed by an isometry: local = m·(p − at) (m orthonormal world→local, default identity;
 * at default origin). Its field is a LOWER bound of the baked distance, Lipschitz ≤ the asset's
 * certified L, ≥ the distance to its bounding box outside it. Labels are point-dependent (a per-voxel
 * palette, index 0 = the leaf's own label); `pal` replaces the asset's palette keys (e.g. after a
 * mirror with a label map). mapNode() supports rigid transforms only.
 */
export interface GridPrim extends PrimBase { k: 'grid'; id: string; at?: V3; m?: M3; pal?: (string | null)[] }

export type Prim = Sphere | Ellipsoid | Capsule | Cone | BoxPrim | Torus | Arc | Cylinder | Tube | Plane | GridPrim;
export type PrimKind = Prim['k'];

// ───────────────────────────── operators ─────────────────────────────

/** Union of children. k > 0 → polynomial smooth union with blend radius k (metres). */
export interface UnionNode { op: 'union'; ch: SdfNode[]; k?: number }
/** Intersection of children (optionally smooth). */
export interface InterNode { op: 'inter'; ch: SdfNode[]; k?: number }
/** a minus b (optionally smooth). Surfaces created by b take b's tissue/label. */
export interface SubNode { op: 'sub'; a: SdfNode; b: SdfNode; k?: number }
/** Hollow shell: |d| - t (wall of total thickness 2t centred on the surface). */
export interface ShellNode { op: 'shell'; ch: SdfNode; t: number }
/** Offset / inflate: d - r  (r > 0 grows the shape, r < 0 shrinks it). */
export interface OffsetNode { op: 'offset'; ch: SdfNode; r: number }
/** Complement: -d. */
export interface NegNode { op: 'neg'; ch: SdfNode }
/**
 * Surface displacement d - amp * f(p * freq). Breaks exact distance; keep amp small.
 *  - 'noise'  : smooth value noise in [-1,1]
 *  - 'ridged' : 1 - 2|noise|  (brain gyri / sulci look)
 *  - 'bumps'  : max(0, noise)  (warts, papillae, glandular bumps)
 *  - 'waves'  : sin along `axis` (folds / rugae); axis required
 *  - 'gyri'   : the folding of a cerebral hemisphere (sdf/gyri.ts; seed 0 left, 1 right): sulci up to amp deep
 *  - 'folia'  : the folia of the cerebellum (sdf/gyri.ts), up to amp deep
 * `sink`: tissue the surface blends into with the depth it is displaced inwards, fully at 1 / freq
 * metres (the floor of a groove; for 'gyri' and 'folia', which use freq for nothing else).
 */
export interface DispNode {
  op: 'disp'; ch: SdfNode; fn: 'noise' | 'ridged' | 'bumps' | 'waves' | 'gyri' | 'folia';
  amp: number; freq: number; axis?: V3; seed?: number; sink?: string;
}
/**
 * Override tissue and/or label for EVERYTHING below this node (outermost tag wins).
 * Used e.g. to give a wall's outer surface a different tissue than the lumen lining.
 * `lo` marks the subtree as label-only (see LabelOnly, build.ts labelOnly()).
 * `fb` gives the subtree a muscle-fibre direction (see FiberSpec, build.ts fiber(); innermost wins).
 */
export interface TagNode { op: 'tag'; ch: SdfNode; t?: string; l?: string; lo?: LabelOnly; fb?: FiberSpec }

// ───────────────────────────── muscle-fibre directions ─────────────────────────────

/**
 * Muscle-fibre direction of a subtree (authoring form; build.ts fiber()). Fibres are axial: d and −d
 * are the same direction. The renderer's fibre relief ('fibres' pattern tissues: muscle, tendon,
 * myocardium, diaphragm, …) runs along it, projected onto the surface; without one it runs along
 * world Y.
 *  - V3                 constant direction (any length; normalised at compile time);
 *  - 'axis'             the subtree's own axis, from its FIRST leaf that has one (depth first, children
 *                       in authoring order: put the belly first) — capsule / cone / cylinder: a → b;
 *                       ellipsoid: its largest radius; box: its longest half-extent; tube: along its
 *                       polyline (as `path`); torus / arc: around the ring (as `ring`). Spheres and
 *                       planes have no axis and are skipped;
 *  - 'each'             the leaves' own axes (as 'axis'): one DIR / FAN fitted to them all when they
 *                       are near-parallel or converge on a point (within 20°: the rays of a sheet),
 *                       else every leaf its own (leaves without one: none);
 *  - { fan: apex }      straight fibres through a point (fan-shaped muscles converging on a tendon:
 *                       pectoralis major, deltoid, trapezius, temporalis): direction p − apex.
 *                       Optional `axis`: the fan's mean direction from the apex (default: towards the
 *                       centre of the subtree's bounds; fibres up to ≈ 150° from it render well),
 *                       `radius`: typical fibre length from the apex (default: distance to that centre);
 *  - { ring, axis }     circular fibres around the line through `ring` along `axis` (sphincters, the
 *                       orbicular muscles): direction axis × (p − ring). `tilt` (radians) inclines
 *                       them towards the axis (a helix, e.g. the myocardium); `tiltIn`, if given, is
 *                       used instead on surfaces that face the axis (inner walls); `radius`: typical
 *                       ring radius (default from the subtree's bounds);
 *  - { path: pts }      along a polyline: the circular arc through its ends and middle (a ring), or
 *                       its chord when it is nearly straight or S-shaped.
 */
export type FiberSpec =
  | V3
  | 'axis'
  | 'each'
  | { fan: V3; axis?: V3; radius?: number }
  | { ring: V3; axis: V3; tilt?: number; tiltIn?: number; radius?: number }
  | { path: V3[] };

/**
 * Compiled fibre field (CPrim.fb): a flat record `[kind, id, …]` (sdf/fiber.ts FIBER_LEN layout) of
 * kind FIBER_DIR (parallel), FIBER_FAN (through an apex) or FIBER_RING (around an axis; polylines
 * become an arc or a chord). `id` is its global index in the compiling thread's registry
 * (sdf/fiber.ts fiberRegistry(): the renderer's fibre table, aFiber). Leaves under one fiber() share
 * the record. Evaluated by sdf/fiber.ts fiberCoords() / fiberAt() and by the tissue shader.
 */
export type CFiber = number[];
export const FIBER_DIR = 1;
export const FIBER_FAN = 2;
export const FIBER_RING = 3;

/**
 * Fibre metadata of compiled nodes (ordinary enumerable fields: survive structured clone; prune(),
 * cull(), geometryOnly() and materialTree() keep primitives as they are):
 *  - fb (primitives): the leaf's fibre record (its innermost fiber(), else its tissue's default,
 *    CompileOptions.fiberDefaults; absent = none). BatchEvaluator.mat reports the winning leaf's; a
 *    clipping surface without fibres (intersection, subtraction) shows the fibres of what it clips;
 *  - fs (any node): the node is the top of a fiber() subtree — its volume is a fibre SOURCE;
 *  - fc (primitives): the leaf belongs to a fibreless subtree that clips fibre-bearing ones (an
 *    operand of an intersection, the cutter of a subtraction). Where a chunk's cull removed the
 *    clipped muscle (deep inside it) and only the clip is left, the mesher gives the clip's vertices
 *    the record of the source containing them (meshing/chunkMesher.ts fiberFallback; the full
 *    material tree keeps the marks). Untagged muscles (no fc) keep world-Y fibres.
 */
export interface FiberMark { fb?: CFiber; fs?: CFiber; fc?: 1 }

/**
 * Label-only subtree (a region-naming copy, e.g. a gyrus: the cortex inflated by 50 µm and clipped
 * to the gyrus' cones, so that it wins the label there). Contract: removing it changes the surface by
 * at most a tiny epsilon (its inflation), so it is skipped wherever only the SURFACE matters — the
 * geometry-only tree (sdf/geometry.ts geometryOnly(): meshing distance passes, collisions, culling and
 * bounds of those passes) — while label queries (evalInfo: HUD region, cards, tools) keep it.
 *  - 'label':  names a region only; the tissue under it is the same as without it, so the mesher's
 *              material pass skips it too (materialTree()).
 *  - 'tissue': may also change the tissue (e.g. the scalp over the cranium): kept by the material pass
 *              (BatchEvaluator.mat), skipped by the distance passes.
 * The plain evaluators ignore the marker (full semantics); the compiled node at the top of such a
 * subtree carries it (CNode.lo, enumerable: survives structured clone, prune() and cull()).
 */
export type LabelOnly = 'label' | 'tissue';

/**
 * Warp (sdf/restMap.ts): the subtree `ch` is authored in another space P (the atlas' rest space) and
 * evaluated through the registered rest map `map` (M: S → P, by id; posted to workers once, like
 * grids): value(x) = σ · ch(M(x)), σ = 1 / (certified sup ‖J_M‖₂ over all space), so the value stays a
 * LOWER bound of the distance in S (and as Lipschitz as `ch`). Tissue, label and fibre record come from
 * `ch` at M(x); fibre records stay in P (sdf/restMap.ts warpFiberAt maps directions by J_M⁻¹).
 * mapNode() cannot transform a warp (it throws).
 */
export interface WarpNode { op: 'warp'; ch: SdfNode; map: string }

export type OpNode = UnionNode | InterNode | SubNode | ShellNode | OffsetNode | NegNode | DispNode | TagNode | WarpNode;

/** Authoring-time node: either a primitive leaf or an operator. */
export type SdfNode = Prim | OpNode;

export function isPrim(n: SdfNode): n is Prim {
  return (n as OpNode).op === undefined;
}

// ───────────────────────────── compiled form ─────────────────────────────
// After compile(): tissue/label strings resolved to numbers, tags removed,
// long tubes split, large unions turned into BVH groups, bounds attached.

/**
 * Static lower bounds used for exact bounding-box culling (see sdf/bounds.ts), cached lazily by the
 * scalar evaluator as NON-enumerable properties (never sent to workers, not copied by prune()):
 *  - cb (operators): packed terms (box[6], slope, offset) such that outside all term boxes
 *    value ≥ min(slope·dist(p, box) − offset);
 *  - cs (primitives): value ≥ cs·dist(p, bb) outside bb.
 */
export interface CullBound { cb?: Float64Array; cs?: number }

/** Label-only marker of a compiled subtree (see LabelOnly); absent on ordinary nodes. */
export interface LabelMark { lo?: LabelOnly }

export interface CPrimBase extends CullBound, LabelMark, FiberMark { tid: number; lid: number; bb: Box }
/**
 * Compiled grid leaf: `L` = the asset's certified Lipschitz bound (prune / cull / mesher emptiness),
 * `lids` = its palette resolved to label ids (absent: one label, `lid`; an enclosing tag's label
 * overrides the palette). `gd`: the resolved grid data, cached lazily as a NON-enumerable property
 * (never cloned to workers: each thread resolves the id in its own grid store).
 */
export interface CGridExtra { L: number; lids?: number[]; gd?: unknown }
export type CPrim =
  | (Omit<Sphere, 't' | 'l'> & CPrimBase)
  | (Omit<Ellipsoid, 't' | 'l'> & CPrimBase)
  | (Omit<Capsule, 't' | 'l'> & CPrimBase)
  | (Omit<Cone, 't' | 'l'> & CPrimBase)
  | (Omit<BoxPrim, 't' | 'l'> & CPrimBase)
  | (Omit<Torus, 't' | 'l'> & CPrimBase)
  | (Omit<Arc, 't' | 'l'> & CPrimBase)
  | (Omit<Cylinder, 't' | 'l'> & CPrimBase)
  | (Omit<Tube, 't' | 'l'> & CPrimBase & { len: number[] })
  | (Omit<Plane, 't' | 'l'> & CPrimBase)
  | (Omit<GridPrim, 't' | 'l' | 'pal'> & CPrimBase & CGridExtra);

export type COp = CullBound & LabelMark & Pick<FiberMark, 'fs'> & (
  | { op: 'union'; ch: CNode[]; k: number; bb: Box }
  | { op: 'inter'; ch: CNode[]; k: number; bb: Box }
  | { op: 'sub'; a: CNode; b: CNode; k: number; bb: Box }
  | { op: 'shell'; ch: CNode; t: number; bb: Box }
  | { op: 'offset'; ch: CNode; r: number; bb: Box }
  | { op: 'neg'; ch: CNode; bb: Box }
  | { op: 'disp'; ch: CNode; fn: DispNode['fn']; amp: number; freq: number; axis: V3; seed: number; sid?: number; bb: Box }
  | CWarpFields);

/**
 * Compiled warp (see WarpNode): `ch` in P-space (its boxes are P boxes), `bb` the S box containing
 * W(ch.bb) (W = M⁻¹), `s` = σ = 1 / sup ‖J_M‖₂, `Li` = sup ‖J_M⁻¹‖₂ (the Lipschitz bound of W: culling
 * slopes). `wm`: the resolved rest map, cached lazily as a NON-enumerable property (never cloned to
 * workers: each thread resolves the id in its own rest-map store).
 */
export interface CWarpFields { op: 'warp'; ch: CNode; map: string; s: number; Li: number; bb: Box; wm?: unknown }

export type CNode = CPrim | COp;

export function isCPrim(n: CNode): n is CPrim {
  return (n as COp).op === undefined;
}

/** Infinite box used by unbounded primitives (planes, complements). */
export const INF_BOX: Box = [-1e9, -1e9, -1e9, 1e9, 1e9, 1e9];
