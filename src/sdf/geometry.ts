/**
 * Geometry-only and material trees of a compiled SDF tree (label-only subtrees, see LabelOnly in
 * types.ts).
 *
 * A label-only subtree is a region-naming copy that changes the surface by at most a tiny epsilon
 * (the brain's gyri: the cortex inflated by 50 µm and clipped to each gyrus' cones). Evaluating it
 * only matters for labels, yet in the full tree it costs as much as the geometry it copies. This
 * module derives, once per tree (memoised per node), the trees without them:
 *
 *   geometryOnly(n)  every label-only subtree removed — for everything that only needs the surface:
 *                    the mesher's distance grid, vertex refinement, normals, hull depth, culling and
 *                    bounds of those passes, collisions, ray marching.
 *   materialTree(n)  only the 'label' kind removed ('tissue' copies may change the tissue, the
 *                    mesher's material pass keeps them; meshes carry no labels).
 *
 * Removing a subtree means replacing it by an empty solid (+∞): a union drops the child (exact, also
 * for smooth unions: smin(a, +∞, k) = a), an intersection or the kept part of a subtraction becomes
 * empty, a subtracted part disappears (a − ∅ = a), offset / shell / displacement / warp of ∅ are ∅. Under
 * a complement it would be the whole space, which no real tree needs (an error).
 *
 * Unchanged subtrees are shared with the input (same objects: per-node caches such as the static
 * culling bounds, cull.ts infos or thicken.ts verdicts stay valid); changed nodes are fresh copies
 * with recomputed bounding boxes. When nothing is removed the input itself is returned. Markers of
 * the kept kind ('tissue' in materialTree) stay on their subtrees.
 */
import type { Box, CNode, COp, LabelOnly } from './types';
import { isCPrim, INF_BOX } from './types';
import { boxExpand, boxInter, boxUnion } from './math';
import { warpMapOf } from './restMap';

type Drop = (lo: LabelOnly) => boolean;

const GEO = new WeakMap<object, CNode | null>();
const MAT = new WeakMap<object, CNode | null>();
const dropAll: Drop = () => true;
const dropLabel: Drop = (lo) => lo === 'label';

/** The tree without its label-only subtrees (null: the whole tree is label-only). */
export function geometryOnly(n: CNode): CNode | null {
  return strip(n, GEO, dropAll);
}

/**
 * The tree without its 'label' subtrees (the mesher's material pass; null: nothing left). Without
 * 'tissue' subtrees this is geometryOnly(n) itself (the same object).
 */
export function materialTree(n: CNode): CNode | null {
  return hasTissueMark(n) ? strip(n, MAT, dropLabel) : geometryOnly(n);
}

const TMARK = new WeakMap<object, boolean>();
function hasTissueMark(n: CNode): boolean {
  if (n.lo === 'tissue') return true;
  if (isCPrim(n)) return false;
  let r = TMARK.get(n);
  if (r === undefined) {
    const o = n as COp;
    switch (o.op) {
      case 'union': case 'inter': r = o.ch.some(hasTissueMark); break;
      case 'sub': r = hasTissueMark(o.a) || hasTissueMark(o.b); break;
      default: r = hasTissueMark(o.ch);
    }
    TMARK.set(n, r);
  }
  return r;
}

/** True if the tree contains a label-only subtree (of any kind). */
export function hasLabelOnly(n: CNode): boolean {
  return geometryOnly(n) !== n;
}

/**
 * `n` carrying the marker `lo` (a copy when it does not carry it yet): a reduced label-only subtree
 * (a union collapsed to one child by stripping, prune() or cull()) keeps the subtree's contract.
 */
export function marked(n: CNode, lo: LabelOnly | undefined): CNode {
  if (!lo || n.lo === lo || n.lo === 'tissue') return n;
  return { ...n, lo } as CNode;
}

function strip(n: CNode, cache: WeakMap<object, CNode | null>, drop: Drop): CNode | null {
  if (n.lo && drop(n.lo)) return null;
  if (isCPrim(n)) return n;
  const hit = cache.get(n);
  if (hit !== undefined) return hit;
  const o = n as COp;
  let r: CNode | null;
  switch (o.op) {
    case 'union': case 'inter': {
      const kids: CNode[] = [];
      let same = true;
      for (const c of o.ch) {
        const s = strip(c, cache, drop);
        if (s !== c) same = false;
        if (s) kids.push(s);
        else if (o.op === 'inter') { kids.length = 0; break; }
      }
      if (same) r = o;
      else if (!kids.length) r = null;
      else if (kids.length === 1) r = marked(kids[0], o.lo);
      else {
        let bb = kids[0].bb;
        for (let i = 1; i < kids.length; i++) bb = o.op === 'union' ? boxUnion(bb, kids[i].bb) : boxInter(bb, kids[i].bb);
        r = { ...o, ch: kids, bb: boxExpand(bb, o.k * 0.25) } as CNode;
      }
      break;
    }
    case 'sub': {
      const a = strip(o.a, cache, drop);
      if (!a) { r = null; break; }
      const b = strip(o.b, cache, drop);
      if (a === o.a && b === o.b) r = o;
      else if (!b) r = marked(a, o.lo);
      else r = { ...o, a, b, bb: boxExpand(a.bb, o.k * 0.25) };
      break;
    }
    case 'neg': {
      const c = strip(o.ch, cache, drop);
      if (!c) throw new Error('label-only subtree under a complement (neg): it would fill the whole space');
      r = c === o.ch ? o : { ...o, ch: c, bb: INF_BOX };
      break;
    }
    case 'shell': case 'offset': case 'disp': {
      const c = strip(o.ch, cache, drop);
      if (!c) r = null;
      else if (c === o.ch) r = o;
      else {
        const grow: number = o.op === 'shell' ? o.t : o.op === 'offset' ? Math.max(o.r, 0) : Math.abs(o.amp);
        r = { ...o, ch: c, bb: boxExpand(c.bb, grow) as Box } as CNode;
      }
      break;
    }
    case 'warp': {
      // an empty solid stays empty through the map; a reduced child gets its own S box
      const c = strip(o.ch, cache, drop);
      if (!c) r = null;
      else if (c === o.ch) r = o;
      else r = { ...o, ch: c, bb: warpMapOf(o).toS(c.bb) } as CNode;
      break;
    }
  }
  cache.set(n, r);
  return r;
}
