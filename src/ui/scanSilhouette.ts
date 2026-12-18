/**
 * Mini-map silhouettes of the scanned body (scan mode; plan R2): the front and side outlines of
 * the scanned hull grid (sdf/grid.ts, S-space), so the map shows the body the camera actually flies around
 * (the procedural outline of ui/silhouette.ts is the atlas' 1.75 m body in P), and the organ outlines moved
 * into S with the rest map.
 *
 *  - occupancy: per map pixel of `step` metres, a ray along the view's depth axis through the hull's surface
 *    box, sphere-traced on the grid field F (a lower bound of the distance: the steps never skip the solid),
 *    occupied where F < `eps` (≈ 64 ms for both views at 3 mm);
 *  - outlines: marching squares on the occupancy (edge midpoints; inside on the left, so outer loops run
 *    counter-clockwise and holes clockwise), one pass of neighbour averaging, then Douglas–Peucker. Drawn as
 *    one even-odd path per view (MapShape loops);
 *  - organs (silhouette.ts organShapes, authored in P): polylines point by point, outlines (ellipses, boxes)
 *    moved by the displacement of their centroid, through `toS` (W = M⁻¹) at an assumed depth (the
 *    mid-sagittal plane in the side view, the trunk's mid-coronal plane in the front view: the map has no
 *    depth); points W does not map stay where they are.
 * No DOM here (unit-tested in node).
 */
import { getGrid, gridValueLocal, type GridData } from '../sdf/grid';
import { getRestMap } from '../sdf/restMap';
import { pointToScan, type ScanSpace } from '../anatomy/registry';
import type { V3 } from '../sdf/types';
import { MAP_VIEWS, organShapes, type Bounds, type MapShape, type MapView, type OrganShape, type Vec2 } from './silhouette';

export interface MapSpace {
  /** Body silhouette per view (closed loops, drawn even-odd). */
  body: Record<MapView, MapShape[]>;
  /** The body's extent per view (window fitting). */
  bounds: Record<MapView, Bounds>;
  /** Organ outlines in this space (null: the atlas' own). */
  organs: ((view: MapView) => OrganShape[]) | null;
}

/** Front / side occupancy of the grid's solid (F < eps) on a lattice of `step` metres over its surface box. */
function occupancy(g: GridData, view: MapView, step: number, eps: number): { occ: Uint8Array; nu: number; nv: number; u0: number; v0: number } {
  const front = view === 'front';
  // map u: x (front) / z (side); depth: z (front) / x (side); v: y. One empty pixel of padding all round.
  const u0 = (front ? g.bb0 : g.bb2) - step, u1 = (front ? g.bb3 : g.bb5) + step;
  const d0 = front ? g.bb2 : g.bb0, d1 = front ? g.bb5 : g.bb3;
  const v0 = g.bb1 - step, v1 = g.bb4 + step;
  const nu = Math.ceil((u1 - u0) / step) + 1, nv = Math.ceil((v1 - v0) / step) + 1;
  const occ = new Uint8Array(nu * nv);
  for (let j = 1; j < nv - 1; j++) {
    const v = v0 + j * step;
    for (let i = 1; i < nu - 1; i++) {
      const u = u0 + i * step;
      for (let d = d0, n = 0; d <= d1 && n < 4000; n++) {
        const f = front ? gridValueLocal(g, u, v, d) : gridValueLocal(g, d, v, u);
        if (f < eps) { occ[i + nu * j] = 1; break; }
        d += f;
      }
    }
  }
  return { occ, nu, nv, u0, v0 };
}

/**
 * Closed outlines of a binary image (pixel centres at u0 + i·step, v0 + j·step; the border pixels empty):
 * marching squares, each crossing at its edge's midpoint, inside on the left.
 */
export function traceOutlines(occ: Uint8Array, nu: number, nv: number, u0: number, v0: number, step: number): Vec2[][] {
  // edge ids: 2·(i + nu·j) the edge (i, j)–(i + 1, j), + 1 the edge (i, j)–(i, j + 1)
  const next = new Map<number, number>();
  const at = (i: number, j: number) => occ[i + nu * j];
  for (let j = 0; j < nv - 1; j++) for (let i = 0; i < nu - 1; i++) {
    // corners counter-clockwise from the bottom left: a (i, j), b (i + 1, j), c (i + 1, j + 1), d (i, j + 1)
    const a = at(i, j), b = at(i + 1, j), c = at(i + 1, j + 1), d = at(i, j + 1);
    if (a === b && b === c && c === d) continue;
    // the cell's edges in the same order: bottom a→b, right b→c, top c→d, left d→a
    const vals = [a, b, c, d];
    const edges = [2 * (i + nu * j), 2 * (i + 1 + nu * j) + 1, 2 * (i + nu * (j + 1)), 2 * (i + nu * j) + 1];
    // an outline piece runs from an inside→outside crossing to the next outside→inside one (counter-clockwise):
    // the inside stays on its left, and a saddle keeps its two inside corners apart
    for (let e = 0; e < 4; e++) {
      if (!(vals[e] && !vals[(e + 1) & 3])) continue;
      for (let k = 1; k < 4; k++) {
        const f = (e + k) & 3;
        if (!vals[f] && vals[(f + 1) & 3]) { next.set(edges[e], edges[f]); break; }
      }
    }
  }
  const point = (id: number): Vec2 => {
    const c = id >> 1, i = c % nu, j = (c - i) / nu;
    return id & 1 ? [u0 + i * step, v0 + (j + 0.5) * step] : [u0 + (i + 0.5) * step, v0 + j * step];
  };
  const loops: Vec2[][] = [];
  const total = next.size;
  for (const start of next.keys()) {
    if (!next.has(start)) continue;
    const loop: Vec2[] = [];
    let e = start;
    for (let n = 0; n <= total; n++) {
      const f = next.get(e);
      if (f === undefined) break;
      next.delete(e);
      loop.push(point(e));
      e = f;
      if (e === start) break;
    }
    if (loop.length >= 3) loops.push(loop);
  }
  return loops;
}

/** One pass of neighbour averaging of a closed loop (rounds the pixel stairs). */
function smooth(loop: Vec2[]): Vec2[] {
  const n = loop.length;
  return loop.map((p, i) => {
    const a = loop[(i + n - 1) % n], b = loop[(i + 1) % n];
    return [(a[0] + 2 * p[0] + b[0]) / 4, (a[1] + 2 * p[1] + b[1]) / 4];
  });
}

/** Douglas–Peucker simplification of a closed loop (tolerance tol). */
export function simplifyLoop(loop: Vec2[], tol: number): Vec2[] {
  const n = loop.length;
  if (n < 8) return loop;
  // split at the point farthest from the first
  let far = 0, fd = -1;
  for (let i = 1; i < n; i++) {
    const d = Math.hypot(loop[i][0] - loop[0][0], loop[i][1] - loop[0][1]);
    if (d > fd) { fd = d; far = i; }
  }
  const keep = new Uint8Array(n);
  keep[0] = keep[far] = 1;
  const dp = (a: number, b: number): void => {
    // the chain a → b (indices mod n, b after a)
    const P = loop[a % n], Q = loop[b % n];
    const dx = Q[0] - P[0], dy = Q[1] - P[1], L = Math.hypot(dx, dy) || 1e-12;
    let best = -1, bd = tol;
    for (let k = a + 1; k < b; k++) {
      const R = loop[k % n];
      const d = Math.abs((R[0] - P[0]) * dy - (R[1] - P[1]) * dx) / L;
      if (d > bd) { bd = d; best = k; }
    }
    if (best < 0) return;
    keep[best % n] = 1;
    dp(a, best);
    dp(best, b);
  };
  dp(0, far);
  dp(far, n);
  return loop.filter((_, i) => keep[i]);
}

/** The silhouettes of a grid's solid (the grid's local frame = the map's world: the scan hull is placed at the identity). */
export function gridSilhouettes(g: GridData, step = 0.003, eps = 0.0005): Pick<MapSpace, 'body' | 'bounds'> {
  const body = {} as Record<MapView, MapShape[]>;
  const bounds = {} as Record<MapView, Bounds>;
  for (const view of MAP_VIEWS) {
    const { occ, nu, nv, u0, v0 } = occupancy(g, view, step, eps);
    const loops = traceOutlines(occ, nu, nv, u0, v0, step)
      .map((l) => simplifyLoop(smooth(l), step * 0.3))
      .filter((l) => l.length >= 3);
    body[view] = loops.map((pts) => ({ pts, closed: true }));
    const B: Bounds = { u0: Infinity, u1: -Infinity, v0: Infinity, v1: -Infinity };
    for (const l of loops) for (const [u, v] of l) {
      B.u0 = Math.min(B.u0, u); B.u1 = Math.max(B.u1, u); B.v0 = Math.min(B.v0, v); B.v1 = Math.max(B.v1, v);
    }
    // (the floor line stays at y = 0: the bounds reach it)
    bounds[view] = { u0: B.u0 - 0.005, u1: B.u1 + 0.005, v0: Math.min(-0.01, B.v0 - 0.005), v1: B.v1 + 0.005 };
  }
  return { body, bounds };
}

/**
 * Organ outlines moved into another space by `toS` (see the module doc): `depth` is the assumed coordinate
 * along the view's depth axis (front: z, side: x).
 */
export function mapOrgans(shapes: readonly OrganShape[], view: MapView, toS: (p: V3) => V3, depth: number): OrganShape[] {
  const lift = (p: Vec2): V3 => (view === 'front' ? [p[0], p[1], depth] : [depth, p[1], p[0]]);
  const drop = (p: V3): Vec2 => (view === 'front' ? [p[0], p[1]] : [p[2], p[1]]);
  const map = (p: Vec2): Vec2 | null => {
    try {
      const q = drop(toS(lift(p)));
      return Number.isFinite(q[0]) && Number.isFinite(q[1]) ? q : null;
    } catch {
      return null;
    }
  };
  return shapes.map((s) => {
    if (!s.closed) return { ...s, pts: s.pts.map((p) => map(p) ?? p) };
    const c: Vec2 = [0, 0];
    for (const p of s.pts) { c[0] += p[0] / s.pts.length; c[1] += p[1] / s.pts.length; }
    const m = map(c);
    if (!m) return s;
    const dx = m[0] - c[0], dy = m[1] - c[1];
    return { ...s, pts: s.pts.map((p) => [p[0] + dx, p[1] + dy] as Vec2) };
  });
}

/**
 * Assumed depth of the organ outlines (P, m): the front view's organs lie around the trunk's mid-coronal
 * plane (heart, lungs, liver centres z ≈ −0.01 … 0.04), the side view's around the mid-sagittal plane.
 */
const ORGAN_DEPTH: Record<MapView, number> = { front: 0.02, side: 0 };

/** The mini-map of a scan space: the hull grid's silhouettes, the organs through W. */
export function scanMapSpace(space: ScanSpace): MapSpace {
  const { body, bounds } = gridSilhouettes(getGrid(space.grid));
  const map = getRestMap(space.map);
  const cache = {} as Record<MapView, OrganShape[]>;
  return {
    body, bounds,
    organs: (v) => (cache[v] ??= mapOrgans(organShapes(v), v, (p) => pointToScan(map, p), ORGAN_DEPTH[v])),
  };
}
