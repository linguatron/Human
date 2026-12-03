/**
 * SDF scene description types.
 *
 * The whole anatomy is described as a tree of plain JSON-serialisable objects
 * (so it can be sent to Web Workers via structured clone). Units: metres.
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
export interface Cone extends PrimBase { k: 'cone'; a: V3; b: V3; ra: number; rb: number }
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
}
/** Half-space: d = dot(p, n) - o  (solid where dot(p,n) < o). n must be unit length. */
export interface Plane extends PrimBase { k: 'plane'; n: V3; o: number }

export type Prim = Sphere | Ellipsoid | Capsule | Cone | BoxPrim | Torus | Arc | Cylinder | Tube | Plane;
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
 */
export interface DispNode {
  op: 'disp'; ch: SdfNode; fn: 'noise' | 'ridged' | 'bumps' | 'waves';
  amp: number; freq: number; axis?: V3; seed?: number;
}
/**
 * Override tissue and/or label for EVERYTHING below this node (outermost tag wins).
 * Used e.g. to give a wall's outer surface a different tissue than the lumen lining.
 * `lo` marks the subtree as label-only (see LabelOnly, build.ts labelOnly()).
 */
export interface TagNode { op: 'tag'; ch: SdfNode; t?: string; l?: string; lo?: LabelOnly }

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

export type OpNode = UnionNode | InterNode | SubNode | ShellNode | OffsetNode | NegNode | DispNode | TagNode;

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

export interface CPrimBase extends CullBound, LabelMark { tid: number; lid: number; bb: Box }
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
  | (Omit<Plane, 't' | 'l'> & CPrimBase);

export type COp = CullBound & LabelMark & (
  | { op: 'union'; ch: CNode[]; k: number; bb: Box }
  | { op: 'inter'; ch: CNode[]; k: number; bb: Box }
  | { op: 'sub'; a: CNode; b: CNode; k: number; bb: Box }
  | { op: 'shell'; ch: CNode; t: number; bb: Box }
  | { op: 'offset'; ch: CNode; r: number; bb: Box }
  | { op: 'neg'; ch: CNode; bb: Box }
  | { op: 'disp'; ch: CNode; fn: DispNode['fn']; amp: number; freq: number; axis: V3; seed: number; bb: Box });

export type CNode = CPrim | COp;

export function isCPrim(n: CNode): n is CPrim {
  return (n as COp).op === undefined;
}

/** Infinite box used by unbounded primitives (planes, complements). */
export const INF_BOX: Box = [-1e9, -1e9, -1e9, 1e9, 1e9, 1e9];
