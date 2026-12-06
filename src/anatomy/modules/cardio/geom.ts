/**
 * Small geometry helpers for the cardiovascular module (vessel definitions, frames, curves).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, norm, dot, cross, len, catmullRom, catmullRomRadii, frame } from '../../../sdf/math';

export type LumenSys = 'heart' | 'aorta' | 'arteries' | 'arteries_small' | 'veins' | 'pulm_art' | 'pulm_veins';

/** One named vessel segment: a tube through control points (Catmull-Rom smoothed). */
export interface Vessel {
  /** Unique id (used for connectivity checks and paths). */
  id: string;
  /** Label key shown in the HUD. */
  l: string;
  /** Lining tissue (inner surface). */
  t: string;
  sys: LumenSys;
  pts: V3[];
  r: number[];
  /** Catmull-Rom samples per control segment (0 = polyline). */
  smooth?: number;
  /** Ids of vessels / chambers this one is allowed to open into. */
  conn: string[];
  /**
   * Build as a chain of exact round cones instead of a tube: for strongly tapering parts (the arms
   * of a fork), where the tube's per-segment radius leaves a ring at every sample.
   */
  cones?: boolean;
}

export const v = (x: number, y: number, z: number): V3 => [x, y, z];

/** Perpendicular part of a vector relative to a unit axis. */
export function perp(a: V3, axis: V3): V3 {
  return sub(a, mul(axis, dot(a, axis)));
}

/** Orthonormal basis (u, e1, e2) with u given; e1 chosen near `hint`. */
export function basis(u: V3, hint: V3): [V3, V3, V3] {
  const U = norm(u);
  let e1 = perp(hint, U);
  if (len(e1) < 1e-6) e1 = perp([1, 0, 0], U);
  e1 = norm(e1);
  const e2 = cross(U, e1);
  return [U, e1, e2];
}

/** Oriented ellipsoid with local axes a0,a1,a2 (orthonormal, world coords) and radii r. */
export function ell(c: V3, axes: [V3, V3, V3], r: V3, o?: { t?: string; l?: string }): SdfNode {
  return S.ellipsoid(c, r, { ...o, m: frame(axes[0], axes[1], axes[2]) });
}

/** Densely sampled centreline of a vessel (same sampling as S.tube with `smooth`). */
export function vesselSamples(ves: Pick<Vessel, 'pts' | 'r' | 'smooth'>): { p: V3[]; r: number[] } {
  if (ves.smooth && ves.pts.length >= 3) {
    return { p: catmullRom(ves.pts, ves.smooth), r: catmullRomRadii(ves.r, ves.smooth) };
  }
  return { p: ves.pts.slice(), r: ves.r.slice() };
}

export function vesselNode(ves: Vessel): SdfNode {
  if (ves.cones) {
    const s = vesselSamples(ves);
    return S.union(...s.p.slice(1).map((b, i) => S.cone(s.p[i], b, s.r[i], s.r[i + 1], { t: ves.t, l: ves.l })));
  }
  return S.tube(ves.pts, ves.r, { smooth: ves.smooth, t: ves.t, l: ves.l });
}

/** One daughter of a vessel division: side (any vector, made ⊥ to the parent axis), angle to the parent axis at the spur, radius there. */
export interface ForkArm { u: V3; theta: number; r: number }

/**
 * Division of a vessel without a blind end dome (aortic and popliteal bifurcations). Both daughter
 * lumens start at the split point s on the parent axis `a` with the parent radius `rS` and part along
 * parabolic centrelines tangent to the parent axis (offset tanθ·h²/2H at the height h past s),
 * narrowing smoothly to their own radii: their union first flattens the end of the parent into an
 * oval, then divides it into two round ostia with a sharp spur (carina) between them, where daughter k
 * leaves at θ_k to the parent axis. H is chosen so that the lumens part at h ≈ H (each axis r_k/cosθ_k
 * from the spur); the spur lies at `e` (carina level on the parent axis), s = e − a·H. Returns s, H and
 * per arm the control points s … carina level, the radii and the direction there.
 */
export function forkArms(e: V3, a: V3, rS: number, arms: [ForkArm, ForkArm], n = 4): {
  s: V3; H: number; arms: { pts: V3[]; r: number[]; dir: V3 }[];
} {
  const A = norm(a);
  const us = arms.map((k) => norm(perp(k.u, A)));
  const sep = len(sub(mul(us[0], Math.tan(arms[0].theta)), mul(us[1], Math.tan(arms[1].theta))));
  const H = (2 * (arms[0].r / Math.cos(arms[0].theta) + arms[1].r / Math.cos(arms[1].theta))) / sep;
  const s = sub(e, mul(A, H));
  return {
    s, H,
    arms: arms.map((k, j) => {
      const c = Math.tan(k.theta) / (2 * H);
      const pts: V3[] = [], r: number[] = [];
      for (let i = 0; i <= n; i++) {
        const h = (H * i) / n, t = i / n;
        pts.push(add(add(s, mul(A, h)), mul(us[j], c * h * h)));
        // smoothstep: no kink where the parent ends or where the daughter goes on
        r.push(rS + (k.r - rS) * t * t * (3 - 2 * t));
      }
      return { pts, r, dir: norm(add(A, mul(us[j], Math.tan(k.theta)))) };
    }),
  };
}

/** Radii array linearly interpolated from r0 to r1 over n points. */
export function taper(n: number, r0: number, r1: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(r0 + ((r1 - r0) * i) / Math.max(1, n - 1));
  return out;
}

/** Point along a polyline at fraction t of its length. */
export function alongPolyline(pts: V3[], t: number): V3 {
  let L = 0;
  const seg: number[] = [];
  for (let i = 1; i < pts.length; i++) { const d = len(sub(pts[i], pts[i - 1])); seg.push(d); L += d; }
  let s = t * L;
  for (let i = 0; i < seg.length; i++) {
    if (s <= seg[i] || i === seg.length - 1) {
      const f = seg[i] > 0 ? Math.min(1, s / seg[i]) : 0;
      return add(pts[i], mul(sub(pts[i + 1], pts[i]), f));
    }
    s -= seg[i];
  }
  return pts[pts.length - 1];
}

/** Closest point on a sampled polyline to q; returns index and point. */
export function closestOnPolyline(pts: V3[], q: V3): { i: number; p: V3; d: number } {
  let best = { i: 0, p: pts[0], d: Infinity };
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1];
    const ab = sub(b, a);
    const l2 = dot(ab, ab);
    const h = l2 > 0 ? Math.max(0, Math.min(1, dot(sub(q, a), ab) / l2)) : 0;
    const p = add(a, mul(ab, h));
    const d = len(sub(q, p));
    if (d < best.d) best = { i, p, d };
  }
  return best;
}

/** Tangent of a sampled polyline at index i. */
export function tangentAt(pts: V3[], i: number): V3 {
  const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)];
  return norm(sub(b, a));
}

/** Deterministic PRNG (mulberry32). */
export function prng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Rotate vector a around unit axis k by angle th (Rodrigues). */
export function rot(a: V3, k: V3, th: number): V3 {
  const c = Math.cos(th), s = Math.sin(th);
  const kxa = cross(k, a);
  const kd = dot(k, a);
  return [
    a[0] * c + kxa[0] * s + k[0] * kd * (1 - c),
    a[1] * c + kxa[1] * s + k[1] * kd * (1 - c),
    a[2] * c + kxa[2] * s + k[2] * kd * (1 - c),
  ];
}

/** Map points p_i = base_i + off(i) for limb vessels following a joint line. */
export function offsetLine(a: V3, b: V3, ts: number[], offs: V3[]): V3[] {
  return ts.map((t, i) => add(add(a, mul(sub(b, a), t)), offs[i]));
}
