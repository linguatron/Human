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
 *  - shells are widened to T.
 *
 * Classification samples a coarse grid over a's and b's common bounding box once per subtraction
 * node (cached), so it runs once per worker per layer.
 */
import type { Box, CNode, COp } from '../sdf/types';
import { isCPrim } from '../sdf/types';
import { cull, EMPTY, FULL, type XSub } from './cull';
import { DistEvaluator } from './evalDist';

export type SubKind = 'closed' | 'open' | 'carve';

/**
 * Outward growth of layers under the skin stops this far below the hull (m): beyond the 4 mm skin
 * shell, so bones or the sclera never grow into the skin surface (they would show through it).
 */
export const INNER_GROW_CLIP = 0.005;

/** b-surface fraction outside a below which a subtraction counts as a closed hollowing. */
const CLOSED_FRAC = 0.005;
/** …and below which as a partly open one. */
const OPEN_FRAC = 0.25;
/** Classification grid (samples per axis). */
const GRID = 10;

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
    }
  }
  KIND.set(o, kind);
  KIND_BY_SHAPE.set(shape, kind);
  return kind;
}

const grow = (b: Box, e: number): Box => [b[0] - e, b[1] - e, b[2] - e, b[3] + e, b[4] + e, b[5] + e];

/**
 * Rewrite a layer tree so that walls are at least T thick (see the header). Unchanged subtrees are
 * shared with the input; T ≤ 0 returns the input. `hull` (the body surface) enables the root and
 * open-hollowing modes; without it those subtractions grow inwards / stay exact. `growClip`: how far
 * below the hull outward growth must stop (0 for the skin layer itself, INNER_GROW_CLIP for the
 * layers underneath).
 */
export function thickenTree(root: CNode, T: number, hull: CNode | null = null, growClip = 0): CNode {
  if (!(T > 0)) return root;
  const rec = (n: CNode, top: boolean): CNode => {
    if (isCPrim(n)) return n;
    const o = n as COp;
    switch (o.op) {
      case 'union': case 'inter': {
        let changed = false;
        const ch = o.ch.map((c) => {
          const t = rec(c, false);
          if (t !== c) changed = true;
          return t;
        });
        return changed ? { ...o, ch } : o;
      }
      case 'sub': {
        if (top) {
          // the lumens (b) are cavities: their own subtractions (chordae, conchae, ossicles carved
          // out of a lumen) must not be thickened — that would grow the cavity
          const r: XSub = { ...o, a: rec(o.a, false), T };
          // outward growth within the skin band reaches up to T beyond a's box
          if (hull) { r.h = hull; r.bb = grow(o.bb, T); }
          if (hull && growClip) r.hc = growClip;
          return r;
        }
        const a = rec(o.a, false), b = rec(o.b, false);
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
        const ch = rec(o.ch, false);
        const t = Math.max(o.t, T / 2), e = t - o.t;
        if (ch === o.ch && e === 0) return o;
        return { ...o, ch, t, bb: [o.bb[0] - e, o.bb[1] - e, o.bb[2] - e, o.bb[3] + e, o.bb[4] + e, o.bb[5] + e] };
      }
      case 'offset':
        // lumen walls are offset(lumen tree): the lumen's own carvings stay exact (as in the lumens)
        return o;
      case 'neg': case 'disp': {
        const ch = rec(o.ch, false);
        return ch === o.ch ? o : ({ ...o, ch } as CNode);
      }
    }
  };
  return rec(root, true);
}
