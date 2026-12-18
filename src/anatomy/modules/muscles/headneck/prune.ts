/**
 * Build-time pruning of an SdfNode to a box (used to cut a local piece of the body hull for the platysma, which
 * follows the skin of the neck exactly: a band of the hull field).
 *
 * pruneTo(n, q, lvl) returns a subtree whose value equals n's wherever n ≤ lvl inside the box q (a union member
 * whose value certainly exceeds lvl + its blend radius on q cannot change the union there; smooth members matter
 * up to lvl + k/4). Label-only copies (tag with `lo`) are dropped. Null: nothing of n reaches q at level lvl.
 */
import type { GridPrim, SdfNode, V3 } from '../../../../sdf/types';
import { gridLeafBox } from '../../../../sdf/grid';

type Box6 = [number, number, number, number, number, number];
/** Slack for approximate primitive distances (ellipsoids) in the pruning test. */
const SLACK = 0.003;

const ptsBox = (pts: V3[], r: number): Box6 => {
  const b: Box6 = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (const p of pts) for (let i = 0; i < 3; i++) { b[i] = Math.min(b[i], p[i] - r); b[i + 3] = Math.max(b[i + 3], p[i] + r); }
  return b;
};

/** Conservative axis-aligned box of a primitive (null: unbounded or unknown). */
function primBox(n: SdfNode): Box6 | null {
  const p = n as unknown as Record<string, unknown> & { k: string };
  switch (p.k) {
    case 'sphere': return ptsBox([p.c as V3], p.r as number);
    case 'capsule': return ptsBox([p.a as V3, p.b as V3], p.r as number);
    case 'cylinder': return ptsBox([p.a as V3, p.b as V3], (p.r as number) + ((p.round as number) ?? 0));
    case 'cone': return ptsBox([p.a as V3, p.b as V3], Math.max(p.ra as number, p.rb as number));
    case 'tube': return ptsBox(p.pts as V3[], Math.max(...(p.r as number[])) * (1 + Math.abs((p.ringAmp as number) ?? 0)));
    case 'torus': case 'arc': return ptsBox([p.c as V3], (p.R as number) + (p.r as number));
    case 'ellipsoid': case 'box': {
      const c = p.c as V3, r = (p.k === 'box' ? p.h : p.r) as V3, m = p.m as number[] | undefined;
      const h = [0, 0, 0];
      for (let i = 0; i < 3; i++) {
        if (!m) h[i] = r[i];
        else if (p.k === 'box') h[i] = Math.abs(r[0] * m[i]) + Math.abs(r[1] * m[3 + i]) + Math.abs(r[2] * m[6 + i]);
        else h[i] = Math.hypot(r[0] * m[i], r[1] * m[3 + i], r[2] * m[6 + i]);
        h[i] += (p.round as number | undefined) ?? 0;
      }
      return [c[0] - h[0], c[1] - h[1], c[2] - h[2], c[0] + h[0], c[1] + h[1], c[2] + h[2]];
    }
    // a sampled grid: its surface box (its field is ≥ the distance to it), placed; null if unregistered
    case 'grid': return gridLeafBox(n as GridPrim);
    default: return null;
  }
}

function gap(a: Box6, b: number[]): number {
  let g = 0;
  for (let i = 0; i < 3; i++) g = Math.max(g, a[i] - b[i + 3], b[i] - a[i + 3]);
  return g;
}

export function pruneTo(n: SdfNode, q: number[], lvl = 0, kParent = 0): SdfNode | null {
  if (!('op' in n)) {
    const b = primBox(n);
    return b && gap(b, q) > Math.max(lvl, 0) + kParent + SLACK ? null : n;
  }
  const o = n as unknown as { op: string; ch: SdfNode | SdfNode[]; a: SdfNode; b: SdfNode; k?: number; r?: number; lo?: string };
  switch (o.op) {
    case 'union': {
      const k = o.k ?? 0;
      const ch = (o.ch as SdfNode[]).map((c) => pruneTo(c, q, lvl + k / 4, k)).filter((c): c is SdfNode => !!c);
      if (!ch.length) return null;
      return ch.length === 1 ? ch[0] : ({ ...(n as object), ch } as SdfNode);
    }
    case 'inter': {
      const ch: SdfNode[] = [];
      for (const c of o.ch as SdfNode[]) { const pc = pruneTo(c, q, lvl, kParent); if (!pc) return null; ch.push(pc); }
      return { ...(n as object), ch } as SdfNode;
    }
    case 'sub': {
      const a = pruneTo(o.a, q, lvl, kParent);
      return a ? ({ ...(n as object), a } as SdfNode) : null;
    }
    case 'offset': {
      const c = pruneTo(o.ch as SdfNode, q, lvl + (o.r ?? 0), kParent);
      return c ? ({ ...(n as object), ch: c } as SdfNode) : null;
    }
    case 'tag': {
      if (o.lo) return null;
      const c = pruneTo(o.ch as SdfNode, q, lvl, kParent);
      return c ? ({ ...(n as object), ch: c } as SdfNode) : null;
    }
    // a warp's subtree lives in another space (sdf/restMap.ts): kept whole
    case 'warp': return n;
    default: return n;
  }
}
