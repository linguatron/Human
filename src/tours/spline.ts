/**
 * Smooth flight line through the points of a validated path (PathDef): centripetal Catmull-Rom
 * (α = 0.5 — no cusps or self-intersections even with very uneven point spacing), resampled into a
 * dense polyline with an arc-length table. Pure (no DOM / three.js) — unit-tested.
 *
 * The dense samples lie ON the curve; between them the line is linear (sagitta < 0.02 mm at the
 * sample spacing used), so position, tangent and projection queries are cheap and exact enough for
 * the autopilot (src/tours/autopilot.ts).
 */
import type { V3 } from '../sdf/types';

/** Target spacing of the dense samples (m) and the per-segment subdivision limits. */
const SAMPLE_STEP = 0.0005;
const MIN_SUB = 2;
const MAX_SUB = 96;

export class PathSpline {
  /** Dense samples on the curve (x,y,z interleaved). */
  readonly pts: Float64Array;
  /** Arc length at each dense sample (m), from 0 to `length`. */
  readonly cum: Float64Array;
  /** Dense sample index of every control point (after duplicates were dropped). */
  readonly ctrlIndex: number[];
  readonly length: number;
  readonly count: number;

  /**
   * @param points control points (≥ 2 distinct ones; consecutive duplicates are dropped)
   * @param alpha Catmull-Rom parameterisation: 0.5 centripetal (default), 0 uniform, 1 chordal
   */
  constructor(points: readonly V3[], readonly alpha = 0.5) {
    const P: V3[] = [];
    // map from the caller's point index to the deduplicated one
    const map: number[] = [];
    for (const p of points) {
      if (!(Number.isFinite(p[0]) && Number.isFinite(p[1]) && Number.isFinite(p[2]))) throw new Error('PathSpline: non-finite point');
      const q = P[P.length - 1];
      if (!q || Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) > 1e-7) P.push([p[0], p[1], p[2]]);
      map.push(P.length - 1);
    }
    if (P.length < 2) throw new Error('PathSpline: needs two distinct points');
    const n = P.length;
    // ghost end points continue the first / last segment straight on
    const at = (i: number): V3 => {
      if (i < 0) return [2 * P[0][0] - P[1][0], 2 * P[0][1] - P[1][1], 2 * P[0][2] - P[1][2]];
      if (i >= n) return [2 * P[n - 1][0] - P[n - 2][0], 2 * P[n - 1][1] - P[n - 2][1], 2 * P[n - 1][2] - P[n - 2][2]];
      return P[i];
    };
    const out: number[] = [];
    const ctrl: number[] = [];
    const tmp: V3 = [0, 0, 0];
    for (let i = 0; i < n - 1; i++) {
      const p0 = at(i - 1), p1 = P[i], p2 = P[i + 1], p3 = at(i + 2);
      const chord = dist(p1, p2);
      const sub = Math.max(MIN_SUB, Math.min(MAX_SUB, Math.ceil(chord / SAMPLE_STEP)));
      ctrl.push(out.length / 3);
      for (let k = 0; k < sub; k++) {
        catmullRom(p0, p1, p2, p3, k / sub, alpha, tmp);
        out.push(tmp[0], tmp[1], tmp[2]);
      }
    }
    ctrl.push(out.length / 3);
    out.push(P[n - 1][0], P[n - 1][1], P[n - 1][2]);
    this.pts = Float64Array.from(out);
    this.count = out.length / 3;
    this.cum = new Float64Array(this.count);
    let s = 0;
    for (let i = 1; i < this.count; i++) {
      const j = i * 3, k = j - 3;
      s += Math.hypot(this.pts[j] - this.pts[k], this.pts[j + 1] - this.pts[k + 1], this.pts[j + 2] - this.pts[k + 2]);
      this.cum[i] = s;
    }
    this.length = s;
    this.ctrlIndex = map.map((m) => ctrl[m]);
  }

  /** Arc length (m) at the caller's control point `i` (clamped to the valid range). */
  sAtPoint(i: number): number {
    const k = this.ctrlIndex[Math.max(0, Math.min(this.ctrlIndex.length - 1, Math.round(i)))];
    return this.cum[k];
  }

  /** Dense sample index whose segment [i, i+1] contains arc length s. */
  segmentAt(s: number): number {
    const c = this.cum;
    if (!(s > 0)) return 0;
    if (s >= this.length) return this.count - 2;
    let lo = 0, hi = this.count - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (c[mid] <= s) lo = mid; else hi = mid;
    }
    return lo;
  }

  /** Point at arc length s (clamped to [0, length]). */
  pointAt(s: number, out: V3 = [0, 0, 0]): V3 {
    const i = this.segmentAt(s);
    const c = this.cum, p = this.pts;
    const span = c[i + 1] - c[i];
    const u = span > 0 ? Math.min(1, Math.max(0, (s - c[i]) / span)) : 0;
    const a = i * 3, b = a + 3;
    out[0] = p[a] + (p[b] - p[a]) * u;
    out[1] = p[a + 1] + (p[b + 1] - p[a + 1]) * u;
    out[2] = p[a + 2] + (p[b + 2] - p[a + 2]) * u;
    return out;
  }

  /**
   * Unit tangent at arc length s, averaged over ±h (smooths the polyline's kinks). Near the ends the
   * window is shifted inside the curve.
   */
  tangentAt(s: number, h = 0.001, out: V3 = [0, 0, 0]): V3 {
    const L = this.length;
    let a = s - h, b = s + h;
    if (a < 0) { b = Math.min(L, b - a); a = 0; }
    if (b > L) { a = Math.max(0, a - (b - L)); b = L; }
    const pa = this.pointAt(a), pb = this.pointAt(b);
    let dx = pb[0] - pa[0], dy = pb[1] - pa[1], dz = pb[2] - pa[2];
    let l = Math.hypot(dx, dy, dz);
    if (!(l > 1e-12)) {
      // degenerate window: the segment direction
      const i = this.segmentAt(s) * 3, p = this.pts;
      dx = p[i + 3] - p[i]; dy = p[i + 4] - p[i + 1]; dz = p[i + 5] - p[i + 2];
      l = Math.hypot(dx, dy, dz) || 1;
    }
    out[0] = dx / l; out[1] = dy / l; out[2] = dz / l;
    return out;
  }

  /**
   * Arc length of the point of the curve nearest to p, searched within [sMin, sMax] (the whole curve
   * by default). Also returns the distance. Linear in the number of samples in the window — keep
   * the window small during flight.
   */
  project(p: V3, sMin = 0, sMax = this.length): { s: number; d: number } {
    const c = this.cum, q = this.pts;
    let i0 = this.segmentAt(Math.max(0, sMin));
    const i1 = Math.min(this.count - 2, this.segmentAt(Math.min(this.length, sMax)) + 1);
    let best = Infinity, bs = 0;
    for (; i0 <= i1; i0++) {
      const a = i0 * 3;
      const ax = q[a], ay = q[a + 1], az = q[a + 2];
      const ex = q[a + 3] - ax, ey = q[a + 4] - ay, ez = q[a + 5] - az;
      const ee = ex * ex + ey * ey + ez * ez;
      let u = ee > 0 ? ((p[0] - ax) * ex + (p[1] - ay) * ey + (p[2] - az) * ez) / ee : 0;
      u = u < 0 ? 0 : u > 1 ? 1 : u;
      const dx = ax + ex * u - p[0], dy = ay + ey * u - p[1], dz = az + ez * u - p[2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best) { best = d2; bs = c[i0] + (c[i0 + 1] - c[i0]) * u; }
    }
    return { s: Math.min(Math.max(bs, sMin), sMax), d: Math.sqrt(best) };
  }

  /** Dense samples between two arc lengths (inclusive ends), for drawing the route. */
  polyline(s0 = 0, s1 = this.length, step = 0.002): V3[] {
    const out: V3[] = [];
    const a = Math.max(0, Math.min(s0, s1)), b = Math.min(this.length, Math.max(s0, s1));
    const n = Math.max(1, Math.ceil((b - a) / step));
    for (let k = 0; k <= n; k++) out.push(this.pointAt(a + ((b - a) * k) / n));
    return out;
  }
}

function dist(a: V3, b: V3): number {
  return Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
}

/**
 * Catmull-Rom point between p1 (u = 0) and p2 (u = 1) with knot spacing |Δp|^alpha
 * (Barry–Goldman pyramid).
 */
export function catmullRom(p0: V3, p1: V3, p2: V3, p3: V3, u: number, alpha: number, out: V3): V3 {
  const t0 = 0;
  const t1 = t0 + Math.max(Math.pow(dist(p0, p1), alpha), 1e-9);
  const t2 = t1 + Math.max(Math.pow(dist(p1, p2), alpha), 1e-9);
  const t3 = t2 + Math.max(Math.pow(dist(p2, p3), alpha), 1e-9);
  const t = t1 + (t2 - t1) * u;
  for (let k = 0; k < 3; k++) {
    const a1 = ((t1 - t) * p0[k] + (t - t0) * p1[k]) / (t1 - t0);
    const a2 = ((t2 - t) * p1[k] + (t - t1) * p2[k]) / (t2 - t1);
    const a3 = ((t3 - t) * p2[k] + (t - t2) * p3[k]) / (t3 - t2);
    const b1 = ((t2 - t) * a1 + (t - t0) * a2) / (t2 - t0);
    const b2 = ((t3 - t) * a2 + (t - t1) * a3) / (t3 - t1);
    out[k] = ((t2 - t) * b1 + (t - t1) * b2) / (t2 - t1);
  }
  return out;
}
