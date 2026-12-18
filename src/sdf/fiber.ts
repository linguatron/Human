/**
 * Muscle-fibre directions (see FiberSpec / CFiber in types.ts, build.ts fiber()).
 *
 *   authoring   S.fiber(node, spec)           a tag carrying the spec (innermost wins)
 *   compile     compileFiber / finishFiber    spec → CFiber record on every leaf below, registered
 *               (main thread)                 under a global id (fiberRegistry(): the renderer's table)
 *   meshing     BatchEvaluator.mat            id of the winning leaf's record per vertex (aFiber)
 *   rendering   render/tissueShader.ts        exact fibre coordinates of the record at the fragment
 *                                             (fiberCoords is the reference) → stretched noise
 *
 * Every record is one of three analytic fields with fibre-aligned coordinates (c0, c1 across the
 * fibres, c2 along them; metres):
 *   DIR   straight parallel fibres along T through the origin o: (B1·r, B2·r, T·r), r = p − o
 *   FAN   straight fibres through an apex a: c2 = |p − a|, (c0, c1) = azimuthal-equidistant chart of
 *         the direction û around the pole m, scaled to the radius r0 (seamless up to 180° from m)
 *   RING  circles around the axis u through c (helix with tilt t): ρ, cos t·z − sin t·s,
 *         sin t·z + cos t·s with z = u·r, s = θ·ρ0 (θ = azimuth; the shader blends two charts with
 *         the seam at θ = π and θ = 0, so a full ring has no seam)
 * Polylines are fitted by a circular arc (a RING) or, nearly straight, by their chord (a DIR).
 *
 * Pure TypeScript (no DOM / three.js): runs in the mesher workers and in Node tests.
 */
import type { Box, CFiber, FiberSpec, M3, Prim, SdfNode, V3 } from './types';
import { FIBER_DIR, FIBER_FAN, FIBER_RING, isPrim } from './types';
import { m3inverse } from './math';

/**
 * Record layout (FIBER_LEN numbers): [kind, id, p.xyz, a.xyz, s, e0..e3]
 *   DIR   p = origin, a = T (unit), s = 0, e = B1 (unit, ⟂ T), 0
 *   FAN   p = apex, a = pole m (unit), s = r0, e = B1 (unit, ⟂ m), 0
 *   RING  p = centre, a = axis u (unit), s = ρ0, e = cos t, sin t, cos tIn, sin tIn
 * The renderer's table holds it as three RGBA texels: (kind, p), (a, s), (e).
 */
export const FIBER_LEN = 13;

const REG: CFiber[] = [];

/** Give a new record its global id (1-based, in the record: f[1]) and add it to the registry. */
function register(f: CFiber): CFiber {
  REG.push(f);
  f[1] = REG.length;
  return f;
}

/** All records compiled so far in this thread (index = id − 1): the renderer's fibre table. */
export function fiberRegistry(): readonly CFiber[] {
  return REG;
}

/** Local axis i of a world→local frame, in world coordinates (column i of m⁻¹; null = degenerate). */
function frameAxis(m: M3 | undefined, i: number): V3 | null {
  if (!m) return [i === 0 ? 1 : 0, i === 1 ? 1 : 0, i === 2 ? 1 : 0];
  const inv = m3inverse(m);
  if (!inv) return null;
  return [inv[i], inv[3 + i], inv[6 + i]];
}

function unit(x: number, y: number, z: number): V3 | null {
  const l = Math.hypot(x, y, z);
  return l > 1e-12 && Number.isFinite(l) ? [x / l, y / l, z / l] : null;
}

/** The unit perpendicular of a unit vector used everywhere (also by the shader for rings). */
export function perpOf(v: readonly number[]): V3 {
  const h = Math.abs(v[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  return unit(v[1] * h[2] - v[2] * h[1], v[2] * h[0] - v[0] * h[2], v[0] * h[1] - v[1] * h[0])!;
}

const argMax = (v: readonly number[]): number => (v[0] >= v[1] ? (v[0] >= v[2] ? 0 : 2) : v[1] >= v[2] ? 1 : 2);

/** DIR record (origin NaN: set by finishFiber from the subtree's bounds). */
function dirFiber(d: V3 | null, o: V3 = [NaN, NaN, NaN]): CFiber | null {
  if (!d) return null;
  const b = perpOf(d);
  return register([FIBER_DIR, 0, o[0], o[1], o[2], d[0], d[1], d[2], 0, b[0], b[1], b[2], 0]);
}

function ringFiber(c: V3, axis: V3, tilt = 0, tiltIn = tilt, radius = NaN): CFiber | null {
  const u = unit(axis[0], axis[1], axis[2]);
  if (!u) return null;
  return register([FIBER_RING, 0, c[0], c[1], c[2], u[0], u[1], u[2], radius,
    Math.cos(tilt), Math.sin(tilt), Math.cos(tiltIn), Math.sin(tiltIn)]);
}

function fanFiber(apex: V3, axis?: V3, radius = NaN): CFiber {
  const m = axis ? unit(axis[0], axis[1], axis[2]) : null;
  const b = m ? perpOf(m) : [NaN, NaN, NaN];
  return register([FIBER_FAN, 0, apex[0], apex[1], apex[2], m ? m[0] : NaN, m ? m[1] : NaN, m ? m[2] : NaN, radius, b[0], b[1], b[2], 0]);
}

/**
 * A polyline's fibre field: the circle through three of its points (by arc length: its ends and
 * middle; a closed or nearly closed loop: 0, ⅓ and ⅔ of the way) when that fits the polyline (every
 * point within 12 % of its length from the circle), else (nearly straight, or S-shaped) its chord.
 */
function pathFiber(pts: readonly V3[]): CFiber | null {
  if (pts.length < 2) return null;
  const cum: number[] = [0];
  for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]));
  const L = cum[cum.length - 1];
  if (!(L > 1e-9)) return null;
  // point at arc length l
  const at = (l: number): V3 => {
    let k = 1;
    while (k < pts.length - 1 && cum[k] < l) k++;
    const t = Math.min(1, Math.max(0, (l - cum[k - 1]) / Math.max(cum[k] - cum[k - 1], 1e-12)));
    return [0, 1, 2].map((i) => pts[k - 1][i] + (pts[k][i] - pts[k - 1][i]) * t) as V3;
  };
  const a0 = pts[0], b0 = pts[pts.length - 1];
  const closed = Math.hypot(b0[0] - a0[0], b0[1] - a0[1], b0[2] - a0[2]) < 0.25 * L;
  const a = a0, m = at(closed ? L / 3 : L / 2), b = closed ? at((2 * L) / 3) : b0;
  const chord = unit(b0[0] - a0[0], b0[1] - a0[1], b0[2] - a0[2]);
  const mid: V3 = [(a0[0] + b0[0]) / 2, (a0[1] + b0[1]) / 2, (a0[2] + b0[2]) / 2];
  // circumcircle of a, m, b
  const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], am = [m[0] - a[0], m[1] - a[1], m[2] - a[2]];
  const n = [ab[1] * am[2] - ab[2] * am[1], ab[2] * am[0] - ab[0] * am[2], ab[0] * am[1] - ab[1] * am[0]];
  const nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
  if (nn > 1e-24) {
    // circumcentre = a + (n × (|am|² ab − |ab|² am)) / (2 |n|²), n = ab × am
    const ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2], am2 = am[0] * am[0] + am[1] * am[1] + am[2] * am[2];
    const w = [am2 * ab[0] - ab2 * am[0], am2 * ab[1] - ab2 * am[1], am2 * ab[2] - ab2 * am[2]];
    const cx = (n[1] * w[2] - n[2] * w[1]) / (2 * nn), cy = (n[2] * w[0] - n[0] * w[2]) / (2 * nn), cz = (n[0] * w[1] - n[1] * w[0]) / (2 * nn);
    const c: V3 = [a[0] + cx, a[1] + cy, a[2] + cz];
    const R = Math.hypot(cx, cy, cz);
    if (R < 20 * L) {
      // fit: every vertex within 12 % of L of the circle
      const u = unit(n[0], n[1], n[2])!;
      let dev = 0;
      for (const p of pts) {
        const r = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
        const z = r[0] * u[0] + r[1] * u[1] + r[2] * u[2];
        const rho = Math.hypot(r[0] - z * u[0], r[1] - z * u[1], r[2] - z * u[2]);
        dev = Math.max(dev, Math.hypot(rho - R, z));
      }
      if (dev <= 0.12 * L) return ringFiber(c, u, 0, 0, R);
    }
  }
  return dirFiber(chord, mid);
}

/**
 * The primitive's own fibre axis ('axis' / 'each', see FiberSpec): capsule / cone / cylinder a → b,
 * ellipsoid largest radius, box longest half-extent, tube its polyline (arc or chord, see
 * pathFiber), torus / arc around the ring. Null for spheres, planes and shapes without a dominant axis.
 */
export function leafAxisFiber(p: Prim): CFiber | null {
  switch (p.k) {
    case 'capsule': case 'cone': case 'cylinder':
      return dirFiber(unit(p.b[0] - p.a[0], p.b[1] - p.a[1], p.b[2] - p.a[2]),
        [(p.a[0] + p.b[0]) / 2, (p.a[1] + p.b[1]) / 2, (p.a[2] + p.b[2]) / 2]);
    case 'ellipsoid': case 'box': {
      const r = p.k === 'ellipsoid' ? p.r : p.h;
      const i = argMax(r);
      const second = Math.max(r[(i + 1) % 3], r[(i + 2) % 3]);
      if (!(r[i] > second * 1.02)) return null;
      const a = frameAxis(p.m, i);
      return a ? dirFiber(unit(a[0], a[1], a[2]), p.c) : null;
    }
    case 'tube':
      return pathFiber(p.pts);
    case 'torus': {
      const a = frameAxis(p.m, 1);
      return a ? ringFiber(p.c, a, 0, 0, p.R) : null;
    }
    case 'arc': {
      const a = frameAxis(p.m, 2);
      return a ? ringFiber(p.c, a, 0, 0, p.R) : null;
    }
    // sampled grids (a scanned hull) have no axis of their own
    case 'grid':
    default:
      return null;
  }
}

/** First leaf (depth first, authoring order) of a subtree that has an axis; null if none. */
export function subtreeAxisFiber(n: SdfNode): CFiber | null {
  if (isPrim(n)) return leafAxisFiber(n);
  switch (n.op) {
    case 'union': case 'inter':
      for (const c of n.ch) { const f = subtreeAxisFiber(c); if (f) return f; }
      return null;
    case 'sub': return subtreeAxisFiber(n.a);
    default: return subtreeAxisFiber(n.ch);
  }
}

/** A leaf's axis as a line segment (midpoint, unit direction, length); null without one. */
function leafLine(p: Prim): { m: V3; d: V3; w: number } | null {
  const seg = (a: readonly number[], b: readonly number[]) => {
    const d = unit(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    return d ? { m: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2] as V3, d, w: Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) } : null;
  };
  switch (p.k) {
    case 'capsule': case 'cone': case 'cylinder': return seg(p.a, p.b);
    case 'tube': return p.pts.length >= 2 ? seg(p.pts[0], p.pts[p.pts.length - 1]) : null;
    case 'ellipsoid': case 'box': {
      const r = p.k === 'ellipsoid' ? p.r : p.h;
      const i = argMax(r);
      if (!(r[i] > Math.max(r[(i + 1) % 3], r[(i + 2) % 3]) * 1.02)) return null;
      const a = frameAxis(p.m, i);
      const d = a ? unit(a[0], a[1], a[2]) : null;
      return d ? { m: p.c, d, w: 2 * r[i] } : null;
    }
    case 'grid': default: return null;
  }
}

/** Largest angle (degrees) between the fitted direction and a leaf's own axis for 'each' fits. */
export const EACH_FIT_DEG = 20;

/**
 * 'each' over several axis leaves (the rays of a sheet, the bellies of a fan-shaped muscle): when
 * their axes are near-parallel, or converge on one point (lines meeting outside their middle), one
 * field fitted to them all — a DIR along the mean axis or a FAN from the meeting point — so the
 * fibres continue across the leaves instead of meeting along seams. Null when the axes fit neither
 * within EACH_FIT_DEG (then every leaf keeps its own axis).
 */
function fitLeafAxes(n: SdfNode): CFiber | null {
  const lines: { m: V3; d: V3; w: number }[] = [];
  const walk = (x: SdfNode): void => {
    if (isPrim(x)) { const l = leafLine(x); if (l) lines.push(l); return; }
    switch (x.op) {
      case 'union': case 'inter': for (const c of x.ch) walk(c); break;
      case 'sub': walk(x.a); break;
      case 'tag': if (x.fb === undefined) walk(x.ch); break; // (a nested fiber() decides its own leaves)
      default: walk(x.ch);
    }
  };
  walk(n);
  if (lines.length < 2) return null;
  const cosTol = Math.cos((EACH_FIT_DEG * Math.PI) / 180);
  let W = 0;
  const cen = [0, 0, 0];
  for (const l of lines) { W += l.w; for (let i = 0; i < 3; i++) cen[i] += l.m[i] * l.w; }
  for (let i = 0; i < 3; i++) cen[i] /= W;
  // parallel: mean direction (signs aligned with the first)
  const md = [0, 0, 0];
  for (const l of lines) { const s = dot3(l.d, lines[0].d) < 0 ? -1 : 1; for (let i = 0; i < 3; i++) md[i] += s * l.d[i] * l.w; }
  const mean = unit(md[0], md[1], md[2]);
  if (mean && lines.every((l) => Math.abs(dot3(l.d, mean)) >= cosTol)) return dirFiber(mean, cen as V3);
  // converging: the point nearest to all axis lines (weighted least squares)
  const A = [0, 0, 0, 0, 0, 0, 0, 0, 0], B = [0, 0, 0];
  for (const l of lines) {
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        const pij = (i === j ? 1 : 0) - l.d[i] * l.d[j];
        A[i * 3 + j] += l.w * pij;
        B[i] += l.w * pij * l.m[j];
      }
  }
  const inv = m3inverse(A as M3);
  if (!inv) return null;
  const apex: V3 = [0, 1, 2].map((i) => inv[i * 3] * B[0] + inv[i * 3 + 1] * B[1] + inv[i * 3 + 2] * B[2]) as V3;
  if (!apex.every(Number.isFinite)) return null;
  let R = 0;
  for (const l of lines) {
    const v = [l.m[0] - apex[0], l.m[1] - apex[1], l.m[2] - apex[2]];
    const r = Math.hypot(v[0], v[1], v[2]);
    // the apex must lie beyond the middle of every leaf (a fan, not a ring or a crossing)
    if (!(r > 0.35 * l.w) || Math.abs(dot3(v, l.d)) / r < cosTol) return null;
    R += r * l.w;
  }
  R /= W;
  // too far away (beyond ~10 sheet lengths) it is a parallel sheet the mean test missed: no fit
  const ext = Math.max(...lines.map((l) => Math.hypot(l.m[0] - cen[0], l.m[1] - cen[1], l.m[2] - cen[2]) + l.w / 2));
  if (R > 10 * Math.max(ext, 1e-3)) return null;
  const pole = unit(cen[0] - apex[0], cen[1] - apex[1], cen[2] - apex[2]);
  return pole ? fanFiber(apex, pole, R) : null;
}

const dot3 = (a: readonly number[], b: readonly number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** Marker of a per-leaf axis ('each') while compiling. */
export const EACH_LEAF: CFiber = [];

/**
 * Compile a fibre spec for the subtree `n` it applies to: a registered record shared by all its
 * leaves (finish it with finishFiber once the subtree's bounds are known), EACH_LEAF for 'each', null
 * when the spec yields no direction ('axis' without an axis leaf, zero vector, …).
 */
export function compileFiber(spec: FiberSpec, n: SdfNode): CFiber | null {
  if (spec === 'each') return fitLeafAxes(n) ?? EACH_LEAF;
  if (spec === 'axis') return subtreeAxisFiber(n);
  if (Array.isArray(spec)) return dirFiber(unit(spec[0], spec[1], spec[2]));
  if ('fan' in spec) return fanFiber(spec.fan, spec.axis, spec.radius);
  if ('ring' in spec) return ringFiber(spec.ring, spec.axis, spec.tilt ?? 0, spec.tiltIn ?? spec.tilt ?? 0, spec.radius);
  if ('path' in spec) return pathFiber(spec.path);
  return null;
}

/**
 * Fill in what a record takes from the bounds of the subtree it applies to (only where the spec left
 * it open): DIR origin = box centre; FAN pole = direction from the apex to the box centre, r0 = that
 * distance; RING ρ0 = 0.7 × the box's half-extent across the axis. Unbounded boxes: defaults.
 */
export function finishFiber(f: CFiber, bb: Box): void {
  const finite = bb.every((v) => Math.abs(v) < 1e8);
  const c: V3 = finite ? [(bb[0] + bb[3]) / 2, (bb[1] + bb[4]) / 2, (bb[2] + bb[5]) / 2] : [f[2], f[3], f[4]];
  switch (f[0]) {
    case FIBER_DIR:
      if (Number.isNaN(f[2])) { const o = finite ? c : [0, 0, 0]; f[2] = o[0]; f[3] = o[1]; f[4] = o[2]; }
      return;
    case FIBER_FAN: {
      const d = [c[0] - f[2], c[1] - f[3], c[2] - f[4]];
      if (Number.isNaN(f[5])) {
        const m = unit(d[0], d[1], d[2]) ?? [0, 1, 0];
        const b = perpOf(m);
        f[5] = m[0]; f[6] = m[1]; f[7] = m[2]; f[9] = b[0]; f[10] = b[1]; f[11] = b[2];
      }
      if (Number.isNaN(f[8])) { const r = Math.hypot(d[0], d[1], d[2]); f[8] = r > 1e-4 ? r : 0.05; }
      return;
    }
    case FIBER_RING: {
      if (!Number.isNaN(f[8])) return;
      let rho = 0;
      if (finite) {
        // half-extent of the box across the axis: the largest distance of a corner from the axis line
        // through the box centre, projected
        const u = [f[5], f[6], f[7]], h = [(bb[3] - bb[0]) / 2, (bb[4] - bb[1]) / 2, (bb[5] - bb[2]) / 2];
        for (let i = 0; i < 3; i++) rho += h[i] * h[i] * (1 - u[i] * u[i]);
        rho = 0.7 * Math.sqrt(rho);
      }
      f[8] = rho > 1e-4 ? rho : 0.02;
      return;
    }
  }
}

/**
 * Transform a spec with a point map (build.ts mapNode: mirror, translate). `det` < 0 for
 * orientation-reversing maps (mirrors): a helix changes handedness, so ring tilts flip their sign.
 */
export function mapFiberSpec(spec: FiberSpec, fp: (p: V3) => V3, det: number): FiberSpec {
  if (spec === 'axis' || spec === 'each') return spec;
  const o = fp([0, 0, 0]);
  const vec = (d: V3): V3 => { const q = fp(d); return [q[0] - o[0], q[1] - o[1], q[2] - o[2]]; };
  if (Array.isArray(spec)) return vec(spec);
  if ('fan' in spec) {
    const r: { fan: V3; axis?: V3; radius?: number } = { fan: fp(spec.fan) };
    if (spec.axis) r.axis = vec(spec.axis);
    if (spec.radius !== undefined) r.radius = spec.radius;
    return r;
  }
  if ('ring' in spec) {
    const r: { ring: V3; axis: V3; tilt?: number; tiltIn?: number; radius?: number } = { ring: fp(spec.ring), axis: vec(spec.axis) };
    const s = det < 0 ? -1 : 1;
    if (spec.tilt !== undefined) r.tilt = s * spec.tilt;
    if (spec.tiltIn !== undefined) r.tiltIn = s * spec.tiltIn;
    if (spec.radius !== undefined) r.radius = spec.radius;
    return r;
  }
  return { path: spec.path.map(fp) };
}

/** Determinant of the linear part of an affine point map. */
export function mapDet(fp: (p: V3) => V3): number {
  const o = fp([0, 0, 0]), x = fp([1, 0, 0]), y = fp([0, 1, 0]), z = fp([0, 0, 1]);
  const a = [x[0] - o[0], x[1] - o[1], x[2] - o[2]];
  const b = [y[0] - o[0], y[1] - o[1], y[2] - o[2]];
  const c = [z[0] - o[0], z[1] - o[1], z[2] - o[2]];
  return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
}

/** Tilt (cos, sin) of a ring record at a point with radial direction (rx, ry, rz) and normal n. */
function ringTilt(f: CFiber, rx: number, ry: number, rz: number, nx: number, ny: number, nz: number): [number, number] {
  return nx * rx + ny * ry + nz * rz < 0 ? [f[11], f[12]] : [f[9], f[10]];
}

/**
 * Fibre-aligned coordinates of record `f` at p with surface normal n (the renderer's reference:
 * render/tissueShader.ts computes the same): [c0, c1 across the fibres, c2 along them] in metres, or
 * null where the field is undefined (a fan's apex, a ring's axis). `chart` (rings): 0 = azimuth in
 * (−π, π], 1 = in [0, 2π).
 */
export function fiberCoords(f: CFiber, p: readonly number[], n: readonly number[] = [0, 0, 0], chart = 0): V3 | null {
  const rx = p[0] - f[2], ry = p[1] - f[3], rz = p[2] - f[4];
  switch (f[0]) {
    case FIBER_DIR: {
      const b2 = [f[6] * f[11] - f[7] * f[10], f[7] * f[9] - f[5] * f[11], f[5] * f[10] - f[6] * f[9]];
      return [rx * f[9] + ry * f[10] + rz * f[11], rx * b2[0] + ry * b2[1] + rz * b2[2], rx * f[5] + ry * f[6] + rz * f[7]];
    }
    case FIBER_FAN: {
      const r = Math.hypot(rx, ry, rz);
      if (!(r > 1e-9)) return null;
      const ux = rx / r, uy = ry / r, uz = rz / r;
      const cp = Math.max(-1, Math.min(1, ux * f[5] + uy * f[6] + uz * f[7]));
      const phi = Math.acos(cp), sp = Math.sqrt(Math.max(0, 1 - cp * cp));
      const k = f[8] * (sp > 1e-4 ? phi / sp : 1);
      const b2 = [f[6] * f[11] - f[7] * f[10], f[7] * f[9] - f[5] * f[11], f[5] * f[10] - f[6] * f[9]];
      return [k * (ux * f[9] + uy * f[10] + uz * f[11]), k * (ux * b2[0] + uy * b2[1] + uz * b2[2]), r];
    }
    case FIBER_RING: {
      const u = [f[5], f[6], f[7]];
      const z = rx * u[0] + ry * u[1] + rz * u[2];
      const qx = rx - z * u[0], qy = ry - z * u[1], qz = rz - z * u[2];
      const rho = Math.hypot(qx, qy, qz);
      if (!(rho > 1e-9)) return null;
      const e1 = perpOf(u);
      const e2 = [u[1] * e1[2] - u[2] * e1[1], u[2] * e1[0] - u[0] * e1[2], u[0] * e1[1] - u[1] * e1[0]];
      let th = Math.atan2(qx * e2[0] + qy * e2[1] + qz * e2[2], qx * e1[0] + qy * e1[1] + qz * e1[2]);
      if (chart === 1 && th < 0) th += 2 * Math.PI;
      const s = th * f[8];
      const [ct, st] = ringTilt(f, qx, qy, qz, n[0], n[1], n[2]);
      return [rho, ct * z - st * s, st * z + ct * s];
    }
    default:
      return null;
  }
}

/**
 * Fibre direction of record `f` at (x, y, z) with surface normal (nx, ny, nz) (rings: inner / outer
 * tilt; may be zero) → out[0..2], unit: the direction in which only the along-fibre coordinate of
 * fiberCoords changes. Returns false where it is undefined (a fan's apex, a ring's axis).
 */
export function fiberAt(f: CFiber, x: number, y: number, z: number, nx: number, ny: number, nz: number, out: Float64Array | number[]): boolean {
  const rx = x - f[2], ry = y - f[3], rz = z - f[4];
  switch (f[0]) {
    case FIBER_DIR:
      out[0] = f[5]; out[1] = f[6]; out[2] = f[7];
      return true;
    case FIBER_FAN: {
      const l = Math.sqrt(rx * rx + ry * ry + rz * rz);
      if (!(l > 1e-9)) return false;
      out[0] = rx / l; out[1] = ry / l; out[2] = rz / l;
      return true;
    }
    case FIBER_RING: {
      const ux = f[5], uy = f[6], uz = f[7];
      const a = rx * ux + ry * uy + rz * uz;
      const qx = rx - a * ux, qy = ry - a * uy, qz = rz - a * uz;
      const rho = Math.sqrt(qx * qx + qy * qy + qz * qz);
      if (!(rho > 1e-9)) return false;
      // unit circumferential direction ŝ = u × ρ̂; s = θ·ρ0 changes at g = ρ0 / ρ per metre along it.
      // The direction keeping ρ and the cross coordinate cos t·z − sin t·s fixed: cos t·ŝ + g sin t·u
      const cx = (uy * qz - uz * qy) / rho, cy = (uz * qx - ux * qz) / rho, cz = (ux * qy - uy * qx) / rho;
      const [c, s] = ringTilt(f, qx, qy, qz, nx, ny, nz);
      const g = f[8] / rho;
      const dx = c * cx + g * s * ux, dy = c * cy + g * s * uy, dz = c * cz + g * s * uz;
      const l = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (!(l > 1e-12)) return false;
      out[0] = dx / l; out[1] = dy / l; out[2] = dz / l;
      return true;
    }
    default:
      return false;
  }
}
