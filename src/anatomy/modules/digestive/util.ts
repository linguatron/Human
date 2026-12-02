/**
 * Geometry helpers for the digestive / urinary module: polyline sampling, parallel-transport
 * frames, oriented primitives, a seeded PRNG and a conservative torso-interior model.
 */
import type { SdfNode, V3, M3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, dot, cross, norm, len, lerp, frame } from '../../../sdf/math';
import { TORSO } from '../../landmarks';

export type Tags = { t?: string; l?: string };

/** Deterministic PRNG (mulberry32) in [0, 1). */
export function prng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Cumulative arc lengths of a polyline. */
export function arcLengths(pts: V3[]): number[] {
  const out = [0];
  for (let i = 1; i < pts.length; i++) out.push(out[i - 1] + len(sub(pts[i], pts[i - 1])));
  return out;
}

/** Point on a polyline at arc length s (clamped). */
export function pointAt(pts: V3[], cum: number[], s: number): V3 {
  if (s <= 0) return pts[0];
  const L = cum[cum.length - 1];
  if (s >= L) return pts[pts.length - 1];
  let lo = 0, hi = cum.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (cum[mid] <= s) lo = mid; else hi = mid;
  }
  const seg = cum[hi] - cum[lo] || 1;
  return lerp(pts[lo], pts[hi], (s - cum[lo]) / seg);
}

/** Unit tangent of a polyline at arc length s (central difference). */
export function tangentAt(pts: V3[], cum: number[], s: number, h = 0.002): V3 {
  return norm(sub(pointAt(pts, cum, s + h), pointAt(pts, cum, s - h)));
}

/** Resample a polyline at (approximately) uniform spacing; keeps both end points. */
export function resample(pts: V3[], step: number): V3[] {
  const cum = arcLengths(pts);
  const L = cum[cum.length - 1];
  const n = Math.max(1, Math.round(L / step));
  const out: V3[] = [];
  for (let i = 0; i <= n; i++) out.push(pointAt(pts, cum, (L * i) / n));
  return out;
}

/** Linear interpolation of a per-control-point profile along normalised arc length u ∈ [0,1]. */
export function profile(us: number[], vs: number[], u: number): number {
  if (u <= us[0]) return vs[0];
  for (let i = 1; i < us.length; i++) {
    if (u <= us[i]) {
      const t = (u - us[i - 1]) / (us[i] - us[i - 1] || 1);
      const k = t * t * (3 - 2 * t);
      return vs[i - 1] + (vs[i] - vs[i - 1]) * k;
    }
  }
  return vs[vs.length - 1];
}

/**
 * Rotation-minimising (parallel transport) frames along a polyline.
 * Returns per-point tangent t, normal n and binormal b (n, b ⟂ t).
 */
export function transportFrames(pts: V3[], nHint: V3): { t: V3[]; n: V3[]; b: V3[] } {
  const T: V3[] = pts.map((_, i) => norm(sub(pts[Math.min(i + 1, pts.length - 1)], pts[Math.max(i - 1, 0)])));
  const N: V3[] = [];
  const B: V3[] = [];
  let n = sub(nHint, mul(T[0], dot(nHint, T[0])));
  if (len(n) < 1e-6) n = Math.abs(T[0][1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  n = norm(sub(n, mul(T[0], dot(n, T[0]))));
  for (let i = 0; i < pts.length; i++) {
    if (i > 0) {
      // rotate previous normal by the rotation taking T[i-1] to T[i]
      const a = T[i - 1], c = T[i];
      const ax = cross(a, c);
      const s = len(ax), co = dot(a, c);
      if (s > 1e-9) {
        const k = mul(ax, 1 / s);
        const ang = Math.atan2(s, co);
        n = rotate(n, k, ang);
      }
      n = norm(sub(n, mul(c, dot(n, c))));
    }
    N.push(n);
    B.push(norm(cross(T[i], n)));
  }
  return { t: T, n: N, b: B };
}

/** Rodrigues rotation of v around unit axis k by angle a. */
export function rotate(v: V3, k: V3, a: number): V3 {
  const c = Math.cos(a), s = Math.sin(a);
  return add(add(mul(v, c), mul(cross(k, v), s)), mul(k, dot(k, v) * (1 - c)));
}

/** World→local matrix from three (not necessarily orthogonal) axis hints: x is kept, y is orthogonalised. */
export function basis(x: V3, yHint: V3): M3 {
  const ex = norm(x);
  const ey = norm(sub(yHint, mul(ex, dot(yHint, ex))));
  const ez = cross(ex, ey);
  return frame(ex, ey, ez);
}

/** Map local coordinates (in the frame of `m`, rows = local axes in world) to world. */
export function toWorld(c: V3, m: M3, l: V3): V3 {
  return [
    c[0] + m[0] * l[0] + m[3] * l[1] + m[6] * l[2],
    c[1] + m[1] * l[0] + m[4] * l[1] + m[7] * l[2],
    c[2] + m[2] * l[0] + m[5] * l[1] + m[8] * l[2],
  ];
}

/** Half-space through point p with OUTWARD normal n (solid on the side opposite to n). */
export function halfSpace(n: V3, p: V3, o?: Tags): SdfNode {
  const nn = norm(n);
  return S.plane(nn, dot(nn, p), o);
}

/** Tube through points (no smoothing) with optional tags; convenience. */
export function tubeOf(pts: V3[], r: number | number[], o?: Tags & { smooth?: number; ringAmp?: number; ringPeriod?: number }): SdfNode {
  return S.tube(pts, r, o);
}

/** Midpoint of two points. */
export const mid = (a: V3, b: V3): V3 => lerp(a, b, 0.5);

// ───────────────────────────── torso interior ─────────────────────────────

/** Skin cross-section (half-width, front z, back z) at height y from TORSO.sections. */
export function torsoSection(y: number): { hw: number; front: number; back: number } {
  const s = TORSO.sections; // descending y
  if (y >= s[0].y) return s[0];
  if (y <= s[s.length - 1].y) return s[s.length - 1];
  for (let i = 1; i < s.length; i++) {
    if (y >= s[i].y) {
      const t = (y - s[i].y) / (s[i - 1].y - s[i].y);
      return {
        hw: s[i].hw + (s[i - 1].hw - s[i].hw) * t,
        front: s[i].front + (s[i - 1].front - s[i].front) * t,
        back: s[i].back + (s[i - 1].back - s[i].back) * t,
      };
    }
  }
  return s[s.length - 1];
}

/**
 * Conservative inside-margin of a point w.r.t. an elliptic model of the torso skin section:
 * returns (approximately) how far the point lies inside the outline (negative = outside).
 */
export function torsoMargin(p: V3): number {
  const s = torsoSection(p[1]);
  const a = s.hw, b = (s.front - s.back) / 2, zc = (s.front + s.back) / 2;
  const x = p[0], z = p[2] - zc;
  const k = Math.hypot(x / a, z / b);
  // distance estimate for an ellipse (exact on the axes, conservative elsewhere)
  const g = Math.hypot(x / (a * a), z / (b * b));
  if (g < 1e-12) return Math.min(a, b);
  return -(k * (k - 1)) / g;
}

/**
 * Solid approximating the torso interior shrunk by `margin` between y0 and y1 (a loft of
 * ellipsoid slices). Used to trim organs so they keep their distance from the skin / ribs.
 */
export function torsoInterior(y0: number, y1: number, margin: number): SdfNode {
  // elliptic slabs (ellipsoids flattened in y) blended smoothly, so the trimmed organ surfaces
  // stay smooth instead of showing a terrace at every slice
  const parts: SdfNode[] = [];
  const n = Math.max(2, Math.ceil((y1 - y0) / 0.045));
  for (let i = 0; i <= n; i++) {
    const y = y0 + ((y1 - y0) * i) / n;
    const s = torsoSection(y);
    const zc = (s.front + s.back) / 2, hd = (s.front - s.back) / 2;
    parts.push(S.ellipsoid([0, y, zc], [s.hw - margin, 0.055, hd - margin]));
  }
  return S.smooth(0.02, ...parts);
}
