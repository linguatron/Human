/**
 * Scalar distance functions for compiled primitives + noise used by displacement.
 * Shared by the main-thread evaluator, the worker batch evaluator and the CPU tools.
 */
import type { CPrim } from './types';
import { gridDist } from './grid';
import { foliaCarve, gyriCarve } from './gyri';

// ───────── noise ─────────
function hash3(ix: number, iy: number, iz: number, seed: number): number {
  let h = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(iz, 1274126177) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h = h ^ (h >>> 16);
  return (h & 0xffff) / 32767.5 - 1;
}
const fade = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);

/** Smooth value noise in [-1, 1]. */
export function vnoise(x: number, y: number, z: number, seed = 0): number {
  const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
  const fx = x - ix, fy = y - iy, fz = z - iz;
  const u = fade(fx), v = fade(fy), w = fade(fz);
  const a = hash3(ix, iy, iz, seed), b = hash3(ix + 1, iy, iz, seed);
  const c = hash3(ix, iy + 1, iz, seed), d = hash3(ix + 1, iy + 1, iz, seed);
  const e = hash3(ix, iy, iz + 1, seed), f = hash3(ix + 1, iy, iz + 1, seed);
  const g = hash3(ix, iy + 1, iz + 1, seed), h = hash3(ix + 1, iy + 1, iz + 1, seed);
  const x1 = a + (b - a) * u, x2 = c + (d - c) * u, x3 = e + (f - e) * u, x4 = g + (h - g) * u;
  const y1 = x1 + (x2 - x1) * v, y2 = x3 + (x4 - x3) * v;
  return y1 + (y2 - y1) * w;
}

/** Two-octave fractal noise in ≈[-1, 1]. */
export function fbm2(x: number, y: number, z: number, seed = 0): number {
  return 0.67 * vnoise(x, y, z, seed) + 0.33 * vnoise(x * 2.03 + 17.1, y * 2.03 - 3.7, z * 2.03 + 9.2, seed + 1);
}

/** Displacement value f(p) for a disp node (before multiplying by amp); d = the child's value there ('gyri', 'folia'). */
export function dispValue(fn: string, x: number, y: number, z: number, freq: number, ax: number, ay: number, az: number, seed: number, d: number, amp: number): number {
  switch (fn) {
    case 'noise': return fbm2(x * freq, y * freq, z * freq, seed);
    case 'ridged': return 1 - 2 * Math.abs(fbm2(x * freq, y * freq, z * freq, seed));
    case 'bumps': return Math.max(0, fbm2(x * freq, y * freq, z * freq, seed));
    case 'waves': return Math.sin((x * ax + y * ay + z * az) * freq + seed);
    case 'gyri': return -gyriCarve(seed, x, y, z, d, amp, ax) / amp;
    case 'folia': return -foliaCarve(x, y, z, d, amp, ax) / amp;
    default: return 0;
  }
}

// ───────── primitives ─────────
export const ringShape = (s: number): number => 0.5 + 0.5 * Math.cos(6.283185307179586 * s);

/**
 * Distance from point to compiled primitive.
 * `conservative` = true returns a value that is a true lower bound outside / upper bound inside
 * (only differs for ellipsoids) — used for pruning decisions. Grids (sdf/grid.ts) are lower bounds
 * of their baked distance everywhere; pruning uses their certified Lipschitz bound (CGridExtra.L).
 */
export function primDist(p: CPrim, x: number, y: number, z: number, conservative = false): number {
  switch (p.k) {
    case 'sphere': {
      const dx = x - p.c[0], dy = y - p.c[1], dz = z - p.c[2];
      return Math.sqrt(dx * dx + dy * dy + dz * dz) - p.r;
    }
    case 'ellipsoid': {
      let dx = x - p.c[0], dy = y - p.c[1], dz = z - p.c[2];
      const m = p.m;
      if (m) {
        const lx = m[0] * dx + m[1] * dy + m[2] * dz;
        const ly = m[3] * dx + m[4] * dy + m[5] * dz;
        const lz = m[6] * dx + m[7] * dy + m[8] * dz;
        dx = lx; dy = ly; dz = lz;
      }
      const rx = p.r[0], ry = p.r[1], rz = p.r[2];
      const ax = dx / rx, ay = dy / ry, az = dz / rz;
      const k0 = Math.sqrt(ax * ax + ay * ay + az * az);
      if (conservative) return (k0 - 1) * Math.min(rx, ry, rz);
      const bx = dx / (rx * rx), by = dy / (ry * ry), bz = dz / (rz * rz);
      const k1 = Math.sqrt(bx * bx + by * by + bz * bz);
      if (k1 < 1e-12) return -Math.min(rx, ry, rz);
      const f = (k0 * (k0 - 1)) / k1;
      // iq's approximation badly underestimates far from flat ellipsoids (≈ d·|cos θ| near their
      // plane), so a thin nail or palate plate would "win" min()/labels from far away. Outside,
      // |p| − rmax is a true lower bound of the distance: take the larger (surface/sign unchanged;
      // compile() guarantees m is a rotation, so |local| = |world|).
      if (k0 > 1) { const sph = Math.sqrt(dx * dx + dy * dy + dz * dz) - Math.max(rx, ry, rz); if (sph > f) return sph; }
      return f;
    }
    case 'capsule': {
      const ax = p.a[0], ay = p.a[1], az = p.a[2];
      const bax = p.b[0] - ax, bay = p.b[1] - ay, baz = p.b[2] - az;
      const pax = x - ax, pay = y - ay, paz = z - az;
      const bb = bax * bax + bay * bay + baz * baz;
      let h = bb > 0 ? (pax * bax + pay * bay + paz * baz) / bb : 0;
      h = h < 0 ? 0 : h > 1 ? 1 : h;
      const qx = pax - bax * h, qy = pay - bay * h, qz = paz - baz * h;
      return Math.sqrt(qx * qx + qy * qy + qz * qz) - p.r;
    }
    case 'cone': return roundCone(x, y, z, p.a[0], p.a[1], p.a[2], p.b[0], p.b[1], p.b[2], p.ra, p.rb);
    case 'box': {
      let dx = x - p.c[0], dy = y - p.c[1], dz = z - p.c[2];
      const m = p.m;
      if (m) {
        const lx = m[0] * dx + m[1] * dy + m[2] * dz;
        const ly = m[3] * dx + m[4] * dy + m[5] * dz;
        const lz = m[6] * dx + m[7] * dy + m[8] * dz;
        dx = lx; dy = ly; dz = lz;
      }
      const rr = p.round ?? 0;
      const qx = Math.abs(dx) - p.h[0] + rr, qy = Math.abs(dy) - p.h[1] + rr, qz = Math.abs(dz) - p.h[2] + rr;
      const ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
      return Math.sqrt(ox * ox + oy * oy + oz * oz) + Math.min(Math.max(qx, qy, qz), 0) - rr;
    }
    case 'torus': {
      let dx = x - p.c[0], dy = y - p.c[1], dz = z - p.c[2];
      const m = p.m;
      if (m) {
        const lx = m[0] * dx + m[1] * dy + m[2] * dz;
        const ly = m[3] * dx + m[4] * dy + m[5] * dz;
        const lz = m[6] * dx + m[7] * dy + m[8] * dz;
        dx = lx; dy = ly; dz = lz;
      }
      const qx = Math.sqrt(dx * dx + dz * dz) - p.R;
      return Math.sqrt(qx * qx + dy * dy) - p.r;
    }
    case 'arc': {
      let dx = x - p.c[0], dy = y - p.c[1], dz = z - p.c[2];
      const m = p.m;
      if (m) {
        const lx = m[0] * dx + m[1] * dy + m[2] * dz;
        const ly = m[3] * dx + m[4] * dy + m[5] * dz;
        const lz = m[6] * dx + m[7] * dy + m[8] * dz;
        dx = lx; dy = ly; dz = lz;
      }
      dx = Math.abs(dx);
      const sx = Math.sin(p.ang), sy = Math.cos(p.ang);
      const k = sy * dx > sx * dy ? dx * sx + dy * sy : Math.sqrt(dx * dx + dy * dy);
      const v = dx * dx + dy * dy + dz * dz + p.R * p.R - 2 * p.R * k;
      return Math.sqrt(Math.max(v, 0)) - p.r;
    }
    case 'cylinder': {
      const rr = p.round ?? 0;
      const bax = p.b[0] - p.a[0], bay = p.b[1] - p.a[1], baz = p.b[2] - p.a[2];
      const pax = x - p.a[0], pay = y - p.a[1], paz = z - p.a[2];
      const baba = bax * bax + bay * bay + baz * baz;
      const paba = pax * bax + pay * bay + paz * baz;
      const cx = pax * baba - bax * paba, cy = pay * baba - bay * paba, cz = paz * baba - baz * paba;
      const X = Math.sqrt(cx * cx + cy * cy + cz * cz) - (p.r - rr) * baba;
      const Y = Math.abs(paba - baba * 0.5) - baba * 0.5;
      const x2 = X * X, y2 = Y * Y * baba;
      const d = Math.max(X, Y) < 0 ? -Math.min(x2, y2) : (X > 0 ? x2 : 0) + (Y > 0 ? y2 : 0);
      return (Math.sign(d) * Math.sqrt(Math.abs(d))) / baba - rr;
    }
    case 'tube': {
      const pts = p.pts, rs = p.r, len = p.len;
      const amp = p.ringAmp ?? 0, per = p.ringPeriod ?? 1, s0 = p.s0 ?? 0;
      let best = Infinity;
      for (let i = 0; i < pts.length - 1; i++) {
        const a = pts[i], b = pts[i + 1];
        const bax = b[0] - a[0], bay = b[1] - a[1], baz = b[2] - a[2];
        const pax = x - a[0], pay = y - a[1], paz = z - a[2];
        const bb = bax * bax + bay * bay + baz * baz;
        let h = bb > 0 ? (pax * bax + pay * bay + paz * baz) / bb : 0;
        h = h < 0 ? 0 : h > 1 ? 1 : h;
        const qx = pax - bax * h, qy = pay - bay * h, qz = paz - baz * h;
        let r = rs[i] + (rs[i + 1] - rs[i]) * h;
        if (amp !== 0) r *= 1 + amp * ringShape((s0 + len[i] + (len[i + 1] - len[i]) * h) / per);
        const d = Math.sqrt(qx * qx + qy * qy + qz * qz) - r;
        if (d < best) best = d;
      }
      return best;
    }
    case 'plane': return x * p.n[0] + y * p.n[1] + z * p.n[2] - p.o;
    case 'grid': return gridDist(p, x, y, z);
  }
}

/** iq's exact round cone. */
export function roundCone(
  x: number, y: number, z: number,
  ax: number, ay: number, az: number, bx: number, by: number, bz: number, r1: number, r2: number,
): number {
  const bax = bx - ax, bay = by - ay, baz = bz - az;
  const l2 = bax * bax + bay * bay + baz * baz;
  const rr = r1 - r2;
  const a2 = l2 - rr * rr;
  if (l2 < 1e-14 || a2 <= 0) {
    // degenerate: one sphere contains the other
    const big = r1 >= r2;
    const cx = big ? ax : bx, cy = big ? ay : by, cz = big ? az : bz;
    const dx = x - cx, dy = y - cy, dz = z - cz;
    return Math.sqrt(dx * dx + dy * dy + dz * dz) - (big ? r1 : r2);
  }
  const il2 = 1 / l2;
  const pax = x - ax, pay = y - ay, paz = z - az;
  const Y = pax * bax + pay * bay + paz * baz;
  const Z = Y - l2;
  const qx = pax * l2 - bax * Y, qy = pay * l2 - bay * Y, qz = paz * l2 - baz * Y;
  const x2 = qx * qx + qy * qy + qz * qz;
  const y2 = Y * Y * l2;
  const z2 = Z * Z * l2;
  const k = Math.sign(rr) * rr * rr * x2;
  if (Math.sign(Z) * a2 * z2 > k) return Math.sqrt(x2 + z2) * il2 - r2;
  if (Math.sign(Y) * a2 * y2 < k) return Math.sqrt(x2 + y2) * il2 - r1;
  return (Math.sqrt(x2 * a2 * il2) + Y * rr) * il2 - r1;
}
