import type { M3, V3, Box } from './types';

// ───────── vectors ─────────
export const v3 = (x: number, y: number, z: number): V3 => [x, y, z];
export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
export const mulv = (a: V3, b: V3): V3 => [a[0] * b[0], a[1] * b[1], a[2] * b[2]];
export const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const len = (a: V3): number => Math.hypot(a[0], a[1], a[2]);
export const dist = (a: V3, b: V3): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
export const norm = (a: V3): V3 => {
  const l = len(a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
export const lerp = (a: V3, b: V3, t: number): V3 => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];
export const mirrorXv = (a: V3): V3 => [-a[0], a[1], a[2]];
export const clamp = (x: number, lo: number, hi: number) => (x < lo ? lo : x > hi ? hi : x);
export const mix = (a: number, b: number, t: number) => a + (b - a) * t;
export const smoothstep = (e0: number, e1: number, x: number) => {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};

// ───────── 3x3 matrices (row-major, world→local) ─────────
export const IDENTITY: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

export function m3mul(a: M3, b: M3): M3 {
  const r = new Array(9) as unknown as M3;
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      r[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
  return r;
}
export function m3transpose(a: M3): M3 {
  return [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]];
}
/** Apply world→local matrix to a vector. */
export function m3apply(m: M3, v: V3): V3 {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

/**
 * Build a world→local matrix from the LOCAL axes expressed in world coordinates.
 * Rows of the result are the local X, Y, Z axes.
 */
export function frame(ex: V3, ey: V3, ez: V3): M3 {
  return [ex[0], ex[1], ex[2], ey[0], ey[1], ey[2], ez[0], ez[1], ez[2]];
}

/**
 * Orthonormal frame whose local +Y axis points along `yDir` (world).
 * `xHint` (world) chooses the roll; it is orthogonalised against yDir.
 */
export function frameY(yDir: V3, xHint: V3 = [1, 0, 0]): M3 {
  const ey = norm(yDir);
  let ex = sub(xHint, mul(ey, dot(xHint, ey)));
  if (len(ex) < 1e-6) {
    const alt: V3 = Math.abs(ey[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
    ex = sub(alt, mul(ey, dot(alt, ey)));
  }
  ex = norm(ex);
  const ez = cross(ex, ey);
  return frame(ex, ey, ez);
}

/** Frame whose local +Z axis points along zDir; yHint chooses roll. */
export function frameZ(zDir: V3, yHint: V3 = [0, 1, 0]): M3 {
  const ez = norm(zDir);
  let ey = sub(yHint, mul(ez, dot(yHint, ez)));
  if (len(ey) < 1e-6) {
    const alt: V3 = Math.abs(ez[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    ey = sub(alt, mul(ez, dot(alt, ez)));
  }
  ey = norm(ey);
  const ex = cross(ey, ez);
  return frame(ex, ey, ez);
}

/** Frame whose local +X axis points along xDir; yHint chooses roll. */
export function frameX(xDir: V3, yHint: V3 = [0, 1, 0]): M3 {
  const ex = norm(xDir);
  let ey = sub(yHint, mul(ex, dot(yHint, ex)));
  if (len(ey) < 1e-6) {
    const alt: V3 = Math.abs(ex[1]) < 0.9 ? [0, 1, 0] : [0, 0, 1];
    ey = sub(alt, mul(ex, dot(alt, ex)));
  }
  ey = norm(ey);
  const ez = cross(ex, ey);
  return frame(ex, ey, ez);
}

/**
 * World→local matrix for an object rotated by Euler angles (radians, applied X then Y then Z,
 * i.e. object rotation R = Rz·Ry·Rx). Returns Rᵀ.
 */
export function euler(rx: number, ry: number, rz: number): M3 {
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  const Rx: M3 = [1, 0, 0, 0, cx, -sx, 0, sx, cx];
  const Ry: M3 = [cy, 0, sy, 0, 1, 0, -sy, 0, cy];
  const Rz: M3 = [cz, -sz, 0, sz, cz, 0, 0, 0, 1];
  return m3transpose(m3mul(Rz, m3mul(Ry, Rx)));
}

/** Largest |M·Mᵀ − I| entry: 0 for a rotation (or reflection). */
export function m3orthoError(m: M3): number {
  let dev = 0;
  for (let i = 0; i < 3; i++)
    for (let j = i; j < 3; j++) {
      const s = m[i * 3] * m[j * 3] + m[i * 3 + 1] * m[j * 3 + 1] + m[i * 3 + 2] * m[j * 3 + 2];
      dev = Math.max(dev, Math.abs(s - (i === j ? 1 : 0)));
    }
  return dev;
}

export function m3det(m: M3): number {
  return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

/** Inverse of a 3x3 matrix (null if singular). */
export function m3inverse(m: M3): M3 | null {
  const d = m3det(m);
  if (!(Math.abs(d) > 1e-300) || !Number.isFinite(d)) return null;
  const k = 1 / d;
  return [
    (m[4] * m[8] - m[5] * m[7]) * k, (m[2] * m[7] - m[1] * m[8]) * k, (m[1] * m[5] - m[2] * m[4]) * k,
    (m[5] * m[6] - m[3] * m[8]) * k, (m[0] * m[8] - m[2] * m[6]) * k, (m[2] * m[3] - m[0] * m[5]) * k,
    (m[3] * m[7] - m[4] * m[6]) * k, (m[1] * m[6] - m[0] * m[7]) * k, (m[0] * m[4] - m[1] * m[3]) * k,
  ];
}

/**
 * Eigen-decomposition of a symmetric 3x3 matrix (cyclic Jacobi). Returns eigenvalues and the
 * eigenvectors as the ROWS of `vec` (orthonormal).
 */
export function symEigen3(a: M3): { val: V3; vec: M3 } {
  const A = a.slice() as M3;
  const V: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1]; // columns = eigenvectors while iterating
  for (let sweep = 0; sweep < 50; sweep++) {
    const off = A[1] * A[1] + A[2] * A[2] + A[5] * A[5];
    if (!(off > 1e-30 * (A[0] * A[0] + A[4] * A[4] + A[8] * A[8]))) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]] as const) {
      const apq = A[p * 3 + q];
      if (apq === 0) continue;
      const app = A[p * 3 + p], aqq = A[q * 3 + q];
      const theta = (aqq - app) / (2 * apq);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < 3; k++) { // A ← Jᵀ A J
        const akp = A[k * 3 + p], akq = A[k * 3 + q];
        A[k * 3 + p] = c * akp - s * akq; A[k * 3 + q] = s * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const apk = A[p * 3 + k], aqk = A[q * 3 + k];
        A[p * 3 + k] = c * apk - s * aqk; A[q * 3 + k] = s * apk + c * aqk;
      }
      for (let k = 0; k < 3; k++) {
        const vkp = V[k * 3 + p], vkq = V[k * 3 + q];
        V[k * 3 + p] = c * vkp - s * vkq; V[k * 3 + q] = s * vkp + c * vkq;
      }
    }
  }
  return { val: [A[0], A[4], A[8]], vec: [V[0], V[3], V[6], V[1], V[4], V[7], V[2], V[5], V[8]] };
}

/** Smallest / largest singular values of a 3x3 matrix. */
export function m3singular(m: M3): [number, number] {
  const mmT: M3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      mmT[i * 3 + j] = m[i * 3] * m[j * 3] + m[i * 3 + 1] * m[j * 3 + 1] + m[i * 3 + 2] * m[j * 3 + 2];
  const { val } = symEigen3(mmT);
  return [Math.sqrt(Math.max(0, Math.min(val[0], val[1], val[2]))), Math.sqrt(Math.max(0, val[0], val[1], val[2]))];
}

/** Mirror a world→local matrix for an object reflected across the X=0 plane. */
export function mirrorM3(m: M3): M3 {
  // M' = M · S, S = diag(-1, 1, 1) → negate first column.
  return [-m[0], m[1], m[2], -m[3], m[4], m[5], -m[6], m[7], m[8]];
}

// ───────── boxes ─────────
export function boxUnion(a: Box, b: Box): Box {
  return [
    Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.min(a[2], b[2]),
    Math.max(a[3], b[3]), Math.max(a[4], b[4]), Math.max(a[5], b[5]),
  ];
}
export function boxInter(a: Box, b: Box): Box {
  return [
    Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.max(a[2], b[2]),
    Math.min(a[3], b[3]), Math.min(a[4], b[4]), Math.min(a[5], b[5]),
  ];
}
export function boxExpand(a: Box, e: number): Box {
  return [a[0] - e, a[1] - e, a[2] - e, a[3] + e, a[4] + e, a[5] + e];
}
/** Euclidean gap between two boxes (0 if they overlap). */
export function boxGap(a: Box, b: Box): number {
  const dx = Math.max(a[0] - b[3], b[0] - a[3], 0);
  const dy = Math.max(a[1] - b[4], b[1] - a[4], 0);
  const dz = Math.max(a[2] - b[5], b[2] - a[5], 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}
/** Euclidean distance from point to box (0 inside). */
export function boxPointDist(b: Box, x: number, y: number, z: number): number {
  const dx = Math.max(b[0] - x, x - b[3], 0);
  const dy = Math.max(b[1] - y, y - b[4], 0);
  const dz = Math.max(b[2] - z, z - b[5], 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}
export function boxCenter(b: Box): V3 {
  return [(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2];
}
export function boxHalfDiag(b: Box): number {
  return 0.5 * Math.hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]);
}
export function boxEmpty(b: Box): boolean {
  return b[0] > b[3] || b[1] > b[4] || b[2] > b[5];
}

// ───────── curves ─────────
/** Centripetal-ish Catmull-Rom through control points, `perSeg` samples per segment. */
export function catmullRom(ctrl: V3[], perSeg = 6): V3[] {
  if (ctrl.length < 3) return ctrl.slice();
  const out: V3[] = [];
  const n = ctrl.length;
  for (let i = 0; i < n - 1; i++) {
    const p0 = ctrl[Math.max(i - 1, 0)], p1 = ctrl[i], p2 = ctrl[i + 1], p3 = ctrl[Math.min(i + 2, n - 1)];
    for (let s = 0; s < perSeg; s++) {
      const t = s / perSeg, t2 = t * t, t3 = t2 * t;
      const q: V3 = [0, 0, 0];
      for (let k = 0; k < 3; k++) {
        q[k] = 0.5 * (2 * p1[k] + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 +
          (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3);
      }
      out.push(q);
    }
  }
  out.push(ctrl[n - 1]);
  return out;
}

/** Interpolate per-control-point radii onto a catmullRom() sampling (same perSeg). */
export function catmullRomRadii(r: number[], perSeg = 6): number[] {
  if (r.length < 3) return r.slice();
  const out: number[] = [];
  for (let i = 0; i < r.length - 1; i++)
    for (let s = 0; s < perSeg; s++) {
      const t = s / perSeg;
      const u = t * t * (3 - 2 * t);
      out.push(r[i] + (r[i + 1] - r[i]) * u);
    }
  out.push(r[r.length - 1]);
  return out;
}

/** Polyline length. */
export function polyLength(pts: V3[]): number {
  let L = 0;
  for (let i = 1; i < pts.length; i++) L += dist(pts[i - 1], pts[i]);
  return L;
}
