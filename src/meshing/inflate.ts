/**
 * Thin-solid inflation for coarse chunks (see chunkMesher.ts, "Thin solids").
 *
 * A solid thinner than about one cell (nerves, small vessels, ribs and phalanges at 1 cm cells, the
 * iris, eyelid margins, ear cartilage at a few mm) falls between the grid samples and breaks into
 * disconnected flecks. Wall thickening (thicken.ts) only handles walls made by subtractions; this
 * pass raises every radius / half-extent of a primitive that is thinner than R (≈ one cell) to R, so
 * that the nearest grid sample of every point of the primitive's core is inside it and the sign grid
 * stays connected.
 *
 * Only primitives in a "growing" position are touched: below unions / intersections / the kept part
 * a of a subtraction (and through offsets and displacements, whose amount counts towards the
 * thickness). The carved part b of a subtraction, complements and shells are left exact — inflating
 * them would carve more or move both faces of a shell (shells are widened by thicken.ts).
 *
 * The mesher uses the inflated tree only for the SIGN grid (topology, emptiness); vertices are refined
 * onto the un-inflated surface, so a thin structure keeps its real width wherever it is within reach
 * of the vertex (≤ 1 cell — always the case, since inflation adds at most R). Materials come from the
 * untouched tree. With cells finer than every feature the input is returned unchanged.
 */
import type { Box, CNode, COp, CPrim } from '../sdf/types';
import { isCPrim } from '../sdf/types';
import { primBox } from '../sdf/compile';
import type { XSub } from './cull';
import { warpMapOf } from '../sdf/restMap';

/** Smallest radius / half-extent of a primitive (Infinity: unbounded or not applicable). */
export function primThickness(p: CPrim): number {
  switch (p.k) {
    case 'sphere': case 'capsule': return p.r;
    case 'ellipsoid': return Math.min(p.r[0], p.r[1], p.r[2]);
    case 'cone': return Math.min(p.ra, p.rb);
    case 'box': return Math.min(p.h[0], p.h[1], p.h[2]);
    case 'torus': case 'arc': return p.r;
    case 'cylinder': {
      const L = Math.hypot(p.b[0] - p.a[0], p.b[1] - p.a[1], p.b[2] - p.a[2]);
      return Math.min(p.r, L / 2);
    }
    case 'tube': {
      const f = 1 + Math.min(0, p.ringAmp ?? 0);
      let m = Infinity;
      for (const r of p.r) m = Math.min(m, r * f);
      return m;
    }
    case 'plane': return Infinity;
    // a sampled grid cannot be inflated (its thin parts are as the bake resolved them)
    case 'grid': return Infinity;
  }
}

/** Copy of a compiled primitive with every radius / half-extent below R raised to R (null: unchanged). */
export function inflatePrim(p: CPrim, R: number): CPrim | null {
  if (!(R > 0) || !(primThickness(p) < R)) return null;
  // drop static cull bounds of the source (they describe the thinner shape)
  const { cl: _cl, ce: _ce, ...base } = p as CPrim & { cl?: number; ce?: number };
  void _cl; void _ce;
  let q: CPrim;
  switch (p.k) {
    case 'sphere': case 'capsule': case 'torus': case 'arc':
      q = { ...base, r: Math.max(p.r, R) } as CPrim;
      break;
    case 'ellipsoid':
      q = { ...base, r: [Math.max(p.r[0], R), Math.max(p.r[1], R), Math.max(p.r[2], R)] } as CPrim;
      break;
    case 'cone':
      q = { ...base, ra: Math.max(p.ra, R), rb: Math.max(p.rb, R) } as CPrim;
      break;
    case 'box':
      q = { ...base, h: [Math.max(p.h[0], R), Math.max(p.h[1], R), Math.max(p.h[2], R)] } as CPrim;
      break;
    case 'cylinder': {
      const ax = p.b[0] - p.a[0], ay = p.b[1] - p.a[1], az = p.b[2] - p.a[2];
      const L = Math.hypot(ax, ay, az);
      let a = p.a, b = p.b;
      if (L / 2 < R && L > 1e-12) {
        // lengthen symmetrically to 2R
        const e = (R - L / 2) / L;
        a = [p.a[0] - ax * e, p.a[1] - ay * e, p.a[2] - az * e];
        b = [p.b[0] + ax * e, p.b[1] + ay * e, p.b[2] + az * e];
      }
      q = { ...base, a, b, r: Math.max(p.r, R) } as CPrim;
      break;
    }
    case 'tube': {
      const f = 1 + Math.min(0, p.ringAmp ?? 0);
      const rmin = R / Math.max(f, 0.05);
      q = { ...base, r: p.r.map((r) => Math.max(r, rmin)) } as CPrim;
      break;
    }
    case 'plane': case 'grid': return null;
  }
  q.bb = primBox(q);
  return q;
}

const boxUnion = (a: Box, b: Box): Box => [
  Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.min(a[2], b[2]),
  Math.max(a[3], b[3]), Math.max(a[4], b[4]), Math.max(a[5], b[5]),
];
const boxGrow = (a: Box, e: number): Box => [a[0] - e, a[1] - e, a[2] - e, a[3] + e, a[4] + e, a[5] + e];

/** Strip the static cull bounds (cl / ce) of a copied operator: they described the thinner subtree. */
function opCopy<T extends COp>(o: T, patch: Partial<T>): T {
  const { cl: _cl, ce: _ce, ...rest } = o as T & { cl?: number; ce?: number };
  void _cl; void _ce;
  return { ...rest, ...patch } as T;
}

/**
 * Raise every primitive thinner than R (in a growing position, see the header) to R. Unchanged
 * subtrees are shared with the input; R ≤ 0 returns the input.
 */
export function inflateThin(root: CNode, R: number): CNode {
  if (!(R > 0)) return root;
  // acc: sum of the offsets above (an offset wall of a thin lumen tube is r + wall thick)
  const rec = (n: CNode, acc: number): CNode => {
    if (isCPrim(n)) return inflatePrim(n, R - acc) ?? n;
    const o = n as COp;
    switch (o.op) {
      case 'union': case 'inter': {
        let changed = false;
        const ch = o.ch.map((c) => {
          const t = rec(c, acc);
          if (t !== c) changed = true;
          return t;
        });
        if (!changed) return o;
        let bb = o.bb;
        if (o.op === 'union') for (const c of ch) bb = boxUnion(bb, boxGrow(c.bb, o.k * 0.25));
        else {
          // an intersection grows at most as much as its largest child grew
          let g = 0;
          for (let i = 0; i < ch.length; i++)
            for (let a = 0; a < 3; a++)
              g = Math.max(g, o.ch[i].bb[a] - ch[i].bb[a], ch[i].bb[a + 3] - o.ch[i].bb[a + 3]);
          bb = boxGrow(o.bb, g);
        }
        return opCopy(o, { ch, bb } as Partial<typeof o>);
      }
      case 'sub': {
        const a = rec(o.a, acc);
        if (a === o.a) return o;
        const x = o as XSub;
        const grow = x.T && (x.h || x.out) ? x.T : 0;
        return opCopy(x, { a, bb: boxUnion(o.bb, boxGrow(a.bb, o.k * 0.25 + grow)) } as Partial<XSub>);
      }
      case 'offset': {
        const ch = rec(o.ch, acc + o.r);
        return ch === o.ch ? o : opCopy(o, { ch, bb: boxUnion(o.bb, boxGrow(ch.bb, Math.max(o.r, 0))) } as Partial<typeof o>);
      }
      case 'disp': {
        const ch = rec(o.ch, acc);
        return ch === o.ch ? o : opCopy(o, { ch, bb: boxUnion(o.bb, boxGrow(ch.bb, Math.abs(o.amp))) } as Partial<typeof o>);
      }
      case 'shell': case 'neg':
        return o;
      case 'warp': {
        // the child lives in P and is inflated by the same length. Inflation only keeps the sign grid
        // connected (vertices are refined onto the un-inflated surface, within ±CLAMP of their cell):
        // a P radius R is ≥ R/L in S (L = sup ‖J_M‖, ≈ 1–1.3 over most of the body for the fitted scan
        // map). R/σ (σ = 1/L global, ≈ 1/3) — or even the local L — inflated thin vessels beyond the
        // vertex clamp, and the coarse chunks of every superficial vessel were drawn 2–3 cells thick.
        const ch = inflateThin(o.ch, R - acc);
        return ch === o.ch ? o : opCopy(o, { ch, bb: boxUnion(o.bb, warpMapOf(o).toS(ch.bb)) } as Partial<typeof o>);
      }
    }
  };
  return rec(root, 0);
}
