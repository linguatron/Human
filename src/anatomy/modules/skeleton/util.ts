/**
 * Small geometry helpers shared by the skeleton and nervous modules.
 * Everything here is pure (no randomness) and returns plain SDF nodes / vectors.
 */
import type { M3, SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, cross, dot, frame, frameY, len, lerp, mul, norm, sub } from '../../../sdf/math';
import { TORSO, type Corridor } from '../../landmarks';

export const BONE = 'bone';
export const CART = 'cartilage';
export const DISC = 'disc';

/** Point a + u·ex + v·ey + w·ez. */
export const at = (o: V3, ex: V3, ey: V3, ez: V3, u: number, v: number, w: number): V3 =>
  add(add(add(o, mul(ex, u)), mul(ey, v)), mul(ez, w));

/** Mirror helper for left-side authored points. */
export const mxp = (p: V3): V3 => [-p[0], p[1], p[2]];

/**
 * Orthonormal frame (rows ex, ey, ez) with ey along `axis`, ex as close as possible to `xHint`.
 * Returned together with the world→local matrix.
 */
export function axes(axis: V3, xHint: V3 = [1, 0, 0]) {
  const m = frameY(axis, xHint);
  const ex: V3 = [m[0], m[1], m[2]];
  const ey: V3 = [m[3], m[4], m[5]];
  const ez: V3 = [m[6], m[7], m[8]];
  return { m, ex, ey, ez };
}

/** World→local matrix from three (not necessarily orthogonal) hints: y axis exact, x orthogonalised. */
export function frameFrom(ey: V3, exHint: V3): M3 {
  return frameY(ey, exHint);
}

/** Matrix whose local axes are given exactly (must be orthonormal). */
export function rows(ex: V3, ey: V3, ez: V3): M3 {
  return frame(ex, ey, ez);
}

/**
 * Elliptic cylinder ("slab") of half-height h along `axis`, half-widths rx (along the
 * orthogonalised xHint) and rz, with rounded rims. Used for vertebral bodies and discs.
 */
export function ellipticSlab(
  c: V3, axis: V3, xHint: V3, rx: number, rz: number, h: number, round: number, o?: S.Tags,
): SdfNode {
  const m = frameY(axis, xHint);
  return S.smoothInter(
    round,
    S.ellipsoid(c, [rx, h * 4.5, rz], { m, ...o }),
    S.box(c, [rx * 1.3, h, rz * 1.3], { m, ...o }),
  );
}

/** Flat plate: ellipsoid whose thinnest axis is `normal`; `along` gives the long (ry) axis. */
export function plate(c: V3, normal: V3, along: V3, rLong: number, rWide: number, thick: number, o?: S.Tags): SdfNode {
  // local y = along, local z = normal (orthogonalised), local x = remaining
  const ey = norm(along);
  let ez = sub(normal, mul(ey, dot(normal, ey)));
  ez = norm(ez);
  const ex = cross(ey, ez);
  return S.ellipsoid(c, [rWide, rLong, thick], { m: frame(ex, ey, ez), ...o });
}

/** Thin oriented box plate (rounded). */
export function slabBox(c: V3, normal: V3, along: V3, hLong: number, hWide: number, hThick: number, round: number, o?: S.Tags): SdfNode {
  const ey = norm(along);
  let ez = sub(normal, mul(ey, dot(normal, ey)));
  ez = norm(ez);
  const ex = cross(ey, ez);
  return S.box(c, [hWide, hLong, hThick], { m: frame(ex, ey, ez), round, ...o });
}

/**
 * A surface of grid points (rows × columns) resampled to (n + 1) × (m + 1) points on the Catmull–Rom surface
 * through them (parameters evenly over the grid's own indices): the plates between the points turn by so
 * little from one to the next that the joints of a loft do not show.
 */
export function resampleGrid(g: V3[][], n: number, m: number): V3[][] {
  const line = (p: V3[], t: number): V3 => {
    const k = p.length - 1, i = Math.min(k - 1, Math.floor(t * k)), u = t * k - i;
    const a = p[i], b = p[i + 1];
    // (the ends continue straight)
    const z = i > 0 ? p[i - 1] : sub(mul(a, 2), b), c = i < k - 1 ? p[i + 2] : sub(mul(b, 2), a);
    const w = [((2 - u) * u - 1) * u / 2, ((3 * u - 5) * u * u + 2) / 2, ((4 - 3 * u) * u + 1) * u / 2, (u - 1) * u * u / 2];
    return [0, 1, 2].map((q) => z[q] * w[0] + a[q] * w[1] + b[q] * w[2] + c[q] * w[3]) as V3;
  };
  const cols = Array.from({ length: m + 1 }, (_, j) => g.map((r) => line(r, j / m)));
  return Array.from({ length: n + 1 }, (_, i) => cols.map((c) => line(c, i / n)));
}

/**
 * The flat plate of a loft over the four points a, b (one row) and c, d (the next), half a millimetre over its
 * neighbours (on the convex side of the sheet each overlap stands out by its length times the turn between the plates).
 */
export function loftPlate(a: V3, b: V3, c: V3, d: V3, hThick: number, o?: S.Tags): SdfNode {
  const u = norm(sub(add(b, d), add(a, c)));
  const vr = sub(add(c, d), add(a, b));
  const v = norm(sub(vr, mul(u, dot(vr, u))));
  const hu = 0.25 * (len(sub(b, a)) + len(sub(d, c))) + 0.0005, hv = 0.25 * (len(sub(c, a)) + len(sub(d, b))) + 0.0005;
  return slabBox(mul(add(add(a, b), add(c, d)), 0.25), cross(u, v), v, hv, hu, hThick, 0.0002, o);
}

/** Half-space bounded by a big box (finite bounds so pruning works): solid on the side of `n` from point p. */
export function halfBox(p: V3, n: V3, size = 0.25): SdfNode {
  const nn = norm(n);
  const m = frameY(nn);
  return S.box(add(p, mul(nn, size)), [size, size, size], { m });
}

/** Sample a polyline at parameter t∈[0,1] by arc length. */
export function polyAt(pts: V3[], t: number): V3 {
  const L: number[] = [0];
  for (let i = 1; i < pts.length; i++) L.push(L[i - 1] + len(sub(pts[i], pts[i - 1])));
  const s = t * L[L.length - 1];
  for (let i = 1; i < pts.length; i++) {
    if (s <= L[i] || i === pts.length - 1) {
      const seg = L[i] - L[i - 1] || 1;
      return lerp(pts[i - 1], pts[i], Math.min(1, Math.max(0, (s - L[i - 1]) / seg)));
    }
  }
  return pts[pts.length - 1];
}

/** Tangent direction of a polyline at parameter t. */
export function polyDir(pts: V3[], t: number): V3 {
  const e = 0.01;
  return norm(sub(polyAt(pts, Math.min(1, t + e)), polyAt(pts, Math.max(0, t - e))));
}

/** Linear interpolation through a table of [x, y] pairs (x ascending). */
export function table(tab: [number, number][], x: number): number {
  if (x <= tab[0][0]) return tab[0][1];
  for (let i = 1; i < tab.length; i++) {
    if (x <= tab[i][0]) {
      const t = (x - tab[i - 1][0]) / (tab[i][0] - tab[i - 1][0]);
      return tab[i - 1][1] + (tab[i][1] - tab[i - 1][1]) * t;
    }
  }
  return tab[tab.length - 1][1];
}

/** Skin cross-section of the torso at height y (interpolated TORSO.sections). */
export function torsoSection(y: number) {
  const s = [...TORSO.sections].sort((a, b) => a.y - b.y);
  const f = (k: 'hw' | 'front' | 'back') => table(s.map((q) => [q.y, q[k]] as [number, number]), y);
  return { hw: f('hw'), front: f('front'), back: f('back') };
}

/**
 * Keep-out volume for corridors owned by other modules: each corridor capsule chain
 * inflated by `extra`. Subtract it from bone groups that come close to a corridor.
 */
export function corridorKeepout(cs: Corridor[], extra: number): SdfNode {
  const parts: SdfNode[] = [];
  for (const c of cs) {
    for (let i = 1; i < c.pts.length; i++) parts.push(S.capsule(c.pts[i - 1], c.pts[i], c.r + extra));
    if (c.pts.length === 1) parts.push(S.sphere(c.pts[0], c.r + extra));
  }
  return parts.length === 1 ? parts[0] : S.union(...parts);
}

/** Deterministic PRNG (mulberry32). */
export function prng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export { add, sub, mul, norm, cross, dot, len, lerp };
