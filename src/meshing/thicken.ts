/**
 * Thin-wall thickening for coarse chunks (see chunkMesher.ts, "Thin walls").
 *
 * A wall thinner than ~2 cells falls between the grid samples and shatters into holes (the 4 mm skin
 * shell at 1 cm cells, 1–3 mm lumen walls, the 1 mm sclera). Every subtraction that makes such
 * walls is rewritten into an XSub (cull.ts / evalDist.ts) that keeps walls at least T thick:
 *
 *  - the layer root  a − allLumens  ("root" mode): deeper than T below the body hull the cavity
 *    shrinks (walls grow inwards, the outer surface stays exact); within T below the hull the
 *    walls grow outwards instead, clipped by the hull — lumen openings (nostrils, mouth, ear canals,
 *    the cornea) stay open, nothing sticks out of the skin and the cavity stays exact;
 *  - closed hollowings (the carved part b lies inside a: skin shell hull − inset(hull), cornea):
 *    walls grow inwards (nothing can be seen inside, nothing gets lidded);
 *  - partly open hollowings (a few % of b's surface outside a: the sclera with its corneal
 *    opening, the inner-ear vestibule): walls grow outwards, clipped by the hull, so the opening
 *    stays open and nothing sticks out of the skin;
 *  - carvings (b mostly outside a: eyelid slits, foramina, notches) stay exact — thickening would
 *    fill or rim them; so do the lumen trees themselves (subtractions inside a cavity);
 *  - thin carvings whose surface lies almost entirely inside a (the brain's sulci, the chiasmatic
 *    cistern, the median groove of the tongue, the axilla) are carvings too: the solid around them is
 *    bulk, not a wall. What tells them from a hollowing is the shape of b's buried surface: a
 *    hollowing's cavity is concentric with a (moving out of b through the wall leads out of a, so
 *    ∇a·∇b ≈ +1 on b's surface inside a), while a groove's walls stand across a's surface and its
 *    floor faces into a (∇a·∇b ≤ 0). The 'open' rule would grow the base outwards by T around every
 *    mouth (raised rims, +30 % vertices along the sulci at 1.3 mm cells), the 'closed' one would
 *    make the carving shallower by T and leave a buried void;
 *  - shells are widened to T.
 *
 * Classification samples a coarse grid over a's and b's common bounding box once per subtraction
 * node (cached), so it runs once per worker per layer; hollowing verdicts are then checked on b's
 * surface (grid samples projected onto it by Newton steps, see concentric()).
 */
import type { Box, CNode, COp } from '../sdf/types';
import { isCPrim } from '../sdf/types';
import { cull, EMPTY, FULL, type XSub } from './cull';
import { DistEvaluator } from './evalDist';
import { restMapIdsOf, warpMapOf } from '../sdf/restMap';

export type SubKind = 'closed' | 'open' | 'carve';

/**
 * Outward growth of layers under the skin stops this far below the hull (m): beyond the 4 mm skin
 * shell, so bones or the sclera never grow into the skin surface (they would show through it).
 */
export const INNER_GROW_CLIP = 0.005;

/**
 * The skeleton's growth into the lumens stops this much short of T (XSub.g). The airway walls belong to the
 * body layer (2 mm mucosa, thickened into the lumen by T − 2 mm), while the bones the airways pass through
 * reach up to the lumen itself: thickened by the full T, a bone plate with a hole (the bony choana) stood
 * 2 mm proud of the mucosa all round the hole at coarse levels — a pale bony frame inside the choana that
 * vanished as the camera came closer (the «Дыхание» video). 0.5 mm deeper than the mucosa: no shared surface.
 * The bony walls of the ear's own lumens (1–1.5 mm) are thickened by T − 2.5 mm, ≥ 1 cell beyond them.
 */
export const SKELETON_LUMEN_INSET = 0.0025;

/** b-surface fraction outside a below which a subtraction counts as a closed hollowing. */
const CLOSED_FRAC = 0.005;
/** …and below which as a partly open one. */
const OPEN_FRAC = 0.25;
/** Classification grid (samples per axis). */
const GRID = 10;
/**
 * Concentricity test of hollowing verdicts (see concentric()): a hollowing needs at least
 * ALIGN_MIN_PTS projected points of b's surface inside a and within ALIGN_NEAR grid steps of a's
 * surface, and ∇a·∇b > ALIGN_COS at a fraction ALIGN_FRAC of them.
 */
const ALIGN_COS = 0.5;
const ALIGN_FRAC = 0.5;
const ALIGN_MIN_PTS = 8;
/** Grid samples within this many steps of b's surface are projected onto it (≥ √3/2: every surface
 *  point of b has one within reach). */
const ALIGN_BAND = 0.9;
/** Newton steps of the projection; tap distance (grid steps); on-surface tolerance (grid steps). */
const ALIGN_STEPS = 3;
const ALIGN_EPS = 0.05;
const ALIGN_TOL = 0.02;
/** Only points of b's surface within this many grid steps below a's surface count. */
const ALIGN_NEAR = 1.5;

const KIND = new WeakMap<object, SubKind>();
/** The same subtraction compiled into several layers: share the verdict by structure. */
const KIND_BY_SHAPE = new Map<string, SubKind>();
const de = new DistEvaluator();

/**
 * How much of the carved surface of a − b lies outside a: samples of the common bounding box near
 * b's surface (|b| < 0.6 grid steps) are tested against a (outside by more than that band).
 */
export function classifySub(o: Extract<COp, { op: 'sub' }>): SubKind {
  const cached = KIND.get(o);
  if (cached) return cached;
  // a − inset(x): the classic hollowing (the skin shell hull − inset(hull, 4 mm)) — closed by construction
  if (!isCPrim(o.b) && o.b.op === 'offset' && o.b.r < 0) {
    KIND.set(o, 'closed');
    return 'closed';
  }
  const shape = `${o.k}|${o.a.bb.join(',')}|${o.b.bb.join(',')}`;
  const shared = KIND_BY_SHAPE.get(shape);
  if (shared) {
    KIND.set(o, shared);
    return shared;
  }
  // b's box within reach of a (a's box grown by 15 %, so b's surface just outside a is sampled)
  const a = o.a.bb, b = o.b.bb;
  const g = 0.15 * Math.max(a[3] - a[0], a[4] - a[1], a[5] - a[2]);
  const box: Box = [
    Math.max(a[0] - g, b[0]), Math.max(a[1] - g, b[1]), Math.max(a[2] - g, b[2]),
    Math.min(a[3] + g, b[3]), Math.min(a[4] + g, b[4]), Math.min(a[5] + g, b[5]),
  ];
  let kind: SubKind = 'carve';
  if (box[0] < box[3] && box[1] < box[4] && box[2] < box[5]) {
    const n = GRID, cnt = n * n * n;
    const hx = (box[3] - box[0]) / (n - 1), hy = (box[4] - box[1]) / (n - 1), hz = (box[5] - box[2]) / (n - 1);
    const h = Math.max(hx, hy, hz);
    // exact within the band we test, and cheap: cull both operands to the box first
    const ta = cull(o.a, box, 2 * h), tb = cull(o.b, box, 2 * h);
    if (ta !== EMPTY && tb !== EMPTY && tb !== FULL) {
      const X = new Float32Array(cnt), Y = new Float32Array(cnt), Z = new Float32Array(cnt);
      const DA = new Float32Array(cnt), DB = new Float32Array(cnt);
      let i = 0;
      for (let z = 0; z < n; z++)
        for (let y = 0; y < n; y++)
          for (let x = 0; x < n; x++, i++) {
            X[i] = box[0] + x * hx; Y[i] = box[1] + y * hy; Z[i] = box[2] + z * hz;
          }
      de.dist(tb, X, Y, Z, cnt, DB);
      if (ta === FULL) DA.fill(-1);
      else de.dist(ta, X, Y, Z, cnt, DA);
      // samples within ±0.6 grid steps of b's surface; "outside" = clearly outside a (by more
      // than that band, so a thin closed wall sampled coarsely does not count)
      let near = 0, out = 0;
      for (let q = 0; q < cnt; q++) {
        if (Math.abs(DB[q]) >= 0.6 * h) continue;
        near++;
        if (DA[q] > 0.6 * h) out++;
      }
      if (near > 0) {
        const f = out / near;
        kind = f < CLOSED_FRAC ? 'closed' : f < OPEN_FRAC ? 'open' : 'carve';
      }
      // a hollowing must be concentric with a (thin carvings buried in bulk are carvings)
      // (no say without enough of b's surface near a's: a void buried deep in a keeps its verdict)
      if (kind !== 'carve' && ta !== FULL && concentric(ta, tb, X, Y, Z, DB, cnt, h) === false) kind = 'carve';
    }
  }
  KIND.set(o, kind);
  KIND_BY_SHAPE.set(shape, kind);
  return kind;
}

// tetrahedral tap directions (plane fit: value and gradient from 4 taps)
const TX = [1, -1, -1, 1], TY = [-1, -1, 1, 1], TZ = [-1, 1, -1, 1];

/**
 * Value and gradient of `t` at m points (4 tetrahedral taps at ±e): v[i], g[3i..3i+2].
 * Exact for linear fields; t is a culled tree, exact within its margin (2 grid steps) of the surface.
 */
function fit4(t: CNode, PX: Float64Array, PY: Float64Array, PZ: Float64Array, m: number, e: number, v: Float64Array, g: Float64Array): void {
  const n = 4 * m;
  const X = new Float32Array(n), Y = new Float32Array(n), Z = new Float32Array(n), D = new Float32Array(n);
  for (let i = 0; i < m; i++)
    for (let k = 0; k < 4; k++) {
      X[4 * i + k] = PX[i] + TX[k] * e; Y[4 * i + k] = PY[i] + TY[k] * e; Z[4 * i + k] = PZ[i] + TZ[k] * e;
    }
  de.dist(t, X, Y, Z, n, D);
  const s = 1 / (4 * e);
  for (let i = 0; i < m; i++) {
    const a = D[4 * i], b = D[4 * i + 1], c = D[4 * i + 2], d = D[4 * i + 3];
    v[i] = (a + b + c + d) / 4;
    g[3 * i] = (a - b - c + d) * s;
    g[3 * i + 1] = (-a - b + c + d) * s;
    g[3 * i + 2] = (-a + b - c + d) * s;
  }
}

/**
 * Is the carved surface concentric with a, as in a hollowing? Grid samples near b's surface are
 * projected onto it (Newton steps); at the projected points inside a and within ALIGN_NEAR grid
 * steps of a's surface (where a thin wall can stand), the unit gradients of a and b point the same
 * way (∇a·∇b > ALIGN_COS) at ≥ ALIGN_FRAC of them. A groove's walls stand across a's surface (≈ 0)
 * and its floor faces into a (≈ −1); a cavity's wall faces out of a (≈ +1). Null (no verdict) with
 * fewer than ALIGN_MIN_PTS such points — a void buried deep in a, b's surface outside a.
 */
function concentric(
  ta: CNode, tb: CNode, X: Float32Array, Y: Float32Array, Z: Float32Array, DB: Float32Array, cnt: number, h: number,
): boolean | null {
  let m = 0;
  for (let q = 0; q < cnt; q++) if (Math.abs(DB[q]) < ALIGN_BAND * h) m++;
  if (m < ALIGN_MIN_PTS) return null;
  const PX = new Float64Array(m), PY = new Float64Array(m), PZ = new Float64Array(m);
  for (let q = 0, j = 0; q < cnt; q++) if (Math.abs(DB[q]) < ALIGN_BAND * h) { PX[j] = X[q]; PY[j] = Y[q]; PZ[j] = Z[q]; j++; }
  const e = ALIGN_EPS * h;
  const vb = new Float64Array(m), gb = new Float64Array(3 * m), va = new Float64Array(m), ga = new Float64Array(3 * m);
  for (let it = 0; it < ALIGN_STEPS; it++) {
    fit4(tb, PX, PY, PZ, m, e, vb, gb);
    for (let j = 0; j < m; j++) {
      const gx = gb[3 * j], gy = gb[3 * j + 1], gz = gb[3 * j + 2], l2 = gx * gx + gy * gy + gz * gz;
      if (!(l2 > 1e-6)) continue;
      const s = vb[j] / l2;
      PX[j] -= s * gx; PY[j] -= s * gy; PZ[j] -= s * gz;
    }
  }
  fit4(tb, PX, PY, PZ, m, e, vb, gb);
  fit4(ta, PX, PY, PZ, m, e, va, ga);
  let inside = 0, aligned = 0;
  for (let j = 0; j < m; j++) {
    // on b's surface, inside (or on) a
    // (only where a thin wall can stand between b and a's surface: within ALIGN_NEAR steps of it —
    // the deep floor of a cavity open at one side faces anywhere, its rim decides)
    if (!(Math.abs(vb[j]) <= ALIGN_TOL * h) || va[j] > ALIGN_TOL * h || va[j] < -ALIGN_NEAR * h) continue;
    const bx = gb[3 * j], by = gb[3 * j + 1], bz = gb[3 * j + 2];
    const ax = ga[3 * j], ay = ga[3 * j + 1], az = ga[3 * j + 2];
    const lb = Math.hypot(bx, by, bz), la = Math.hypot(ax, ay, az);
    if (!(lb > 1e-3 && la > 1e-3)) continue;
    inside++;
    if (bx * ax + by * ay + bz * az > ALIGN_COS * lb * la) aligned++;
  }
  return inside < ALIGN_MIN_PTS ? null : aligned >= ALIGN_FRAC * inside;
}

const grow = (b: Box, e: number): Box => [b[0] - e, b[1] - e, b[2] - e, b[3] + e, b[4] + e, b[5] + e];

/**
 * The warp factor of a thickened root subtraction (cull.ts XSub.rs): the smallest product of warp factors σ on a
 * path from its operands a and b to a warp node (1 without warps). rs·c / stretch is as Lipschitz as a
 * certified value for a child value c (σ·‖J_M‖ ≤ 1 and stretch ≥ ‖J_M‖ at the point), so the growth terms of
 * the stretch mode (evalDist.ts) keep the field's Lipschitz bound.
 */
export function rawScale(x: XSub): number {
  return Math.min(rawOf(x.a), x.bFull ? 1 : rawOf(x.b));
}

const RAW = new WeakMap<object, number>();
/** rawScale of a subtree (1: no warp below it). */
function rawOf(n: CNode): number {
  if (isCPrim(n)) return 1;
  const memo = RAW.get(n);
  if (memo !== undefined) return memo;
  const o = n as COp;
  let r = 1;
  switch (o.op) {
    case 'warp': r = o.s * rawOf(o.ch); break;
    case 'union': case 'inter': for (const c of o.ch) r = Math.min(r, rawOf(c)); break;
    case 'sub': {
      const x = o as XSub;
      r = Math.min(rawOf(o.a), x.bFull ? 1 : rawOf(o.b));
      if (x.h) r = Math.min(r, rawOf(x.h));
      break;
    }
    default: r = rawOf(o.ch);
  }
  RAW.set(n, r);
  return r;
}

/**
 * Rewrite a layer tree so that walls are at least T thick (see the header). Unchanged subtrees are
 * shared with the input; T ≤ 0 returns the input. `hull` (the body surface) enables the root and
 * open-hollowing modes; without it those subtractions grow inwards / stay exact. `growClip`: how far
 * below the hull outward growth must stop (0 for the skin layer itself, INNER_GROW_CLIP for the
 * layers underneath). `inset`: the layer root's inward growth into the lumens stops this much short of T
 * (XSub.g; SKELETON_LUMEN_INSET for the skeleton, 0 otherwise).
 */
export function thickenTree(root: CNode, T: number, hull: CNode | null = null, growClip = 0, inset = 0): CNode {
  return T > 0 ? thick(root, true, T, hull, growClip, inset) : root;
}

/** thickenTree's recursion (`top`: n is the layer's root). */
function thick(n: CNode, top: boolean, T: number, hull: CNode | null, growClip: number, inset = 0): CNode {
  if (isCPrim(n)) return n;
  const o = n as COp;
  switch (o.op) {
    case 'union': case 'inter': {
      let changed = false;
      // a layer root clipped by an intersection (the scan's trims, anatomy/registry.ts ScanSpace.trims) keeps
      // its root mode: inter(warp(root), clip) is thickened as the warp alone, the clip (no subtractions) as is.
      // inter(root, clip) too, growing inwards only (as below a warp): the clip ends it at the skin, and grown
      // outwards in the skin band the loops of the bowel melted into one sheet at coarse levels
      const ch = o.ch.map((c) => {
        const op = top && o.op === 'inter' ? (c as COp).op : null;
        const t = op === 'warp' ? thick(c, true, T, hull, growClip, inset) : op === 'sub' ? thick(c, true, T, null, 0, inset) : thick(c, false, T, hull, growClip);
        if (t !== c) changed = true;
        return t;
      });
      return changed ? { ...o, ch } : o;
    }
    case 'sub': {
      if (top) {
        // the lumens (b) are cavities: their own subtractions (chordae, conchae, ossicles carved
        // out of a lumen) must not be thickened — that would grow the cavity
        const r: XSub = { ...o, a: thick(o.a, false, T, hull, growClip), T };
        if (inset > 0) r.g = inset;
        // outward growth within the skin band reaches up to T beyond a's box
        if (hull) { r.h = hull; r.bb = grow(o.bb, T); }
        if (hull && growClip) r.hc = growClip;
        // a root over warps (the body layer of the scan: (skin shell ∪ warp(solids)) − warp(lumens)) measures its
        // walls with the warps' values divided by the stretch at the point (restMap.ts withWarpStretch): the
        // certified ones are up to 1 / σ ≈ 3× short (the stomach's 2.8 mm wall read as 1.5 mm and grew 1 mm into
        // the lumen at 1 mm cells, past the one-cell skirt of the finer neighbour: the colon showed through)
        const rs = rawScale(r);
        if (rs < 1) {
          r.rs = rs;
          r.rm = [...restMapIdsOf(r.a, o.b)];
        }
        return r;
      }
      const a = thick(o.a, false, T, hull, growClip), b = thick(o.b, false, T, hull, growClip);
      const kind = classifySub(o);
      if (kind === 'closed') return { ...o, a, b, T } as XSub;
      if (kind === 'open' && hull) {
        const r: XSub = { ...o, a, b, T, h: hull, out: true, bb: grow(o.bb, T) };
        if (growClip) r.hc = growClip;
        return r;
      }
      return a === o.a && b === o.b ? o : { ...o, a, b };
    }
    case 'shell': {
      const ch = thick(o.ch, false, T, hull, growClip);
      const t = Math.max(o.t, T / 2), e = t - o.t;
      if (ch === o.ch && e === 0) return o;
      return { ...o, ch, t, bb: [o.bb[0] - e, o.bb[1] - e, o.bb[2] - e, o.bb[3] + e, o.bb[4] + e, o.bb[5] + e] };
    }
    case 'offset':
      // lumen walls are offset(lumen tree): the lumen's own carvings stay exact (as in the lumens)
      return o;
    case 'neg': case 'disp': {
      const ch = thick(o.ch, false, T, hull, growClip);
      return ch === o.ch ? o : ({ ...o, ch } as CNode);
    }
    case 'warp': {
      // the child lives in P: walls of P thickness T/σ are ≥ T thick in S (W shrinks lengths by at
      // most σ). The hull is an S field, so below a warp its modes are off (a root subtraction grows
      // inwards only, open hollowings stay exact).
      // (the same P length: the refined vertices follow the thickened walls, and T/σ — σ ≈ 1/3 for the
      // fitted scan map — drew every vessel wall three times as thick; see inflate.ts)
      const ch = thick(o.ch, top, T, null, 0, inset);
      return ch === o.ch ? o : ({ ...o, ch, bb: warpMapOf(o).toS(ch.bb) } as CNode);
    }
  }
}
