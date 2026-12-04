/**
 * Precision helpers for world-anchored procedural detail at every scale (2 m … 5 µm).
 *
 * The fragment shader needs world-space noise at frequencies up to ~10⁷ cycles/m while world
 * coordinates are ~1 m: float32 (≈ 0.1 µm resolution at 1.6 m) is not enough. We therefore
 *  - give the shader the camera-relative position (from the view-space position, which three.js
 *    computes from double-precision matrices → precise near the camera), and
 *  - split the camera position into `hi` (snapped to a 2^-12 m grid, exactly representable in
 *    float32) and `lo` (the small remainder).
 * For a power-of-two frequency f, hi·f is an exact float, so lattice cells are computed as
 * floor(hi·f) + floor(frac(hi·f) + (lo + rel)·f) without catastrophic cancellation.
 *
 * This file also contains a JS reference of the GLSL band noise (used by unit tests to verify
 * derivatives, world anchoring and float32 robustness).
 */

/** Snap grid of the high part of the camera position (metres). Must be a power of two. */
export const CAM_HI_GRID = 1 / 4096;

/** Split a coordinate into float32-exact hi and small lo parts (hi + lo == x in double). */
export function splitCoord(x: number): [number, number] {
  const hi = Math.round(x / CAM_HI_GRID) * CAM_HI_GRID;
  return [hi, x - hi];
}

/** Hann window weights for 3 octave bands at fractional level `fr` ∈ [0,1); they sum to 1. */
export function bandWeights3(fr: number): [number, number, number] {
  const w = (t: number) => (0.5 - 0.5 * Math.cos((2 * Math.PI / 3) * (t + 2))) / 1.5;
  return [w(-1 - fr), w(-fr), w(1 - fr)];
}

/**
 * Band skipping (GPU cost): a window weight below BAND_SKIP[0] is dropped (the band is not
 * evaluated), between [0] and [1] it is faded in with a smoothstep — continuous, so no contour lines
 * appear where a band starts to be skipped. With 3 bands ~40 % of the fragments evaluate one band
 * less; the total weight dips by < 8 % in a narrow range of distances (invisible in a random relief).
 */
export const BAND_SKIP: readonly [number, number] = [0.03, 0.08];

/** Window weight after band skipping (see BAND_SKIP; the shader applies the same smoothstep). */
export function skipWeight(w: number): number {
  const t = Math.min(1, Math.max(0, (w - BAND_SKIP[0]) / (BAND_SKIP[1] - BAND_SKIP[0])));
  return w * t * t * (3 - 2 * t);
}

/** Triangle window for 2 bands; sums to 1. */
export function bandWeights2(fr: number): [number, number] {
  return [1 - fr, fr];
}

/** Base detail level (log2 of cycles per metre) for a fragment at distance d (see the shader). */
export function detailLevel(distance: number, detail = 40): number {
  return Math.log2(detail / Math.max(distance, 1e-9)) + 0.5;
}

// ───────────────────────── JS reference of the GLSL noise ─────────────────────────

type F = (x: number) => number;
const id: F = (x) => x;

/** PCG3D hash (Jarzynski & Olano): fills the gradient table (gradientTable). */
export function pcg3d(x: number, y: number, z: number): [number, number, number] {
  let a = (Math.imul(x >>> 0, 1664525) + 1013904223) >>> 0;
  let b = (Math.imul(y >>> 0, 1664525) + 1013904223) >>> 0;
  let c = (Math.imul(z >>> 0, 1664525) + 1013904223) >>> 0;
  a = (a + Math.imul(b, c)) >>> 0; b = (b + Math.imul(c, a)) >>> 0; c = (c + Math.imul(a, b)) >>> 0;
  a = (a ^ (a >>> 16)) >>> 0; b = (b ^ (b >>> 16)) >>> 0; c = (c ^ (c >>> 16)) >>> 0;
  a = (a + Math.imul(b, c)) >>> 0; b = (b + Math.imul(c, a)) >>> 0; c = (c + Math.imul(a, b)) >>> 0;
  return [a, b, c];
}

/**
 * Lattice gradients of the relief noise: a periodic table (GRAD_N³ lattice points, RGBA8: x, y, z
 * as unorm8 of (g + 1) / 2, alpha unused) of PCG3D gradients quantised to 8 bits. The noise built
 * on it (noised) is what the shader's baked slice holds (bakeNoiseSlice); the pattern repeats every
 * GRAD_N cells of a band, i.e. every ≈ 1.6 screen heights of its coarsest visible band, so no
 * tiling is visible.
 */
export const GRAD_N = 64;
const GRAD_MASK = GRAD_N - 1;

let gradTable: Uint8Array | null = null;

/** The gradient table (GRAD_N³ RGBA8 texels, x fastest), built once. */
export function gradientTable(): Uint8Array {
  if (gradTable) return gradTable;
  const t = new Uint8Array(GRAD_N * GRAD_N * GRAD_N * 4);
  const k = 2 / 16777215;
  for (let z = 0; z < GRAD_N; z++)
    for (let y = 0; y < GRAD_N; y++)
      for (let x = 0; x < GRAD_N; x++) {
        const h = pcg3d(x, y, z);
        const o = ((z * GRAD_N + y) * GRAD_N + x) * 4;
        for (let i = 0; i < 3; i++) t[o + i] = Math.round((((h[i] >>> 8) * k - 1) + 1) * 127.5);
        t[o + 3] = 255;
      }
  gradTable = t;
  return t;
}

/** Gradient of lattice point (ix, iy, iz) as the shader reads it: table texel × 2 − 1. */
function grad(ix: number, iy: number, iz: number): [number, number, number] {
  const t = gradientTable();
  const o = ((((iz & GRAD_MASK) * GRAD_N) + (iy & GRAD_MASK)) * GRAD_N + (ix & GRAD_MASK)) * 4;
  return [t[o] / 127.5 - 1, t[o + 1] / 127.5 - 1, t[o + 2] / 127.5 - 1];
}

/** Gradient noise with analytic derivatives: [value, d/dx, d/dy, d/dz] (lattice units). */
export function noised(ix: number, iy: number, iz: number, fx: number, fy: number, fz: number): [number, number, number, number] {
  const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10), uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10), uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
  const dux = 30 * fx * fx * (fx * (fx - 2) + 1), duy = 30 * fy * fy * (fy * (fy - 2) + 1), duz = 30 * fz * fz * (fz * (fz - 2) + 1);
  const ga = grad(ix, iy, iz), gb = grad(ix + 1, iy, iz), gc = grad(ix, iy + 1, iz), gd = grad(ix + 1, iy + 1, iz);
  const ge = grad(ix, iy, iz + 1), gf = grad(ix + 1, iy, iz + 1), gg = grad(ix, iy + 1, iz + 1), gh = grad(ix + 1, iy + 1, iz + 1);
  const dot = (g: number[], x: number, y: number, z: number) => g[0] * x + g[1] * y + g[2] * z;
  const va = dot(ga, fx, fy, fz), vb = dot(gb, fx - 1, fy, fz), vc = dot(gc, fx, fy - 1, fz), vd = dot(gd, fx - 1, fy - 1, fz);
  const ve = dot(ge, fx, fy, fz - 1), vf = dot(gf, fx - 1, fy, fz - 1), vg = dot(gg, fx, fy - 1, fz - 1), vh = dot(gh, fx - 1, fy - 1, fz - 1);
  const k1 = vb - va, k2 = vc - va, k3 = ve - va;
  const k4 = va - vb - vc + vd, k5 = va - vc - ve + vg, k6 = va - vb - ve + vf;
  const k7 = -va + vb + vc - vd + ve - vf - vg + vh;
  const v = va + ux * k1 + uy * k2 + uz * k3 + ux * uy * k4 + uy * uz * k5 + uz * ux * k6 + ux * uy * uz * k7;
  const d = [0, 1, 2].map((i) =>
    ga[i] + ux * (gb[i] - ga[i]) + uy * (gc[i] - ga[i]) + uz * (ge[i] - ga[i])
    + ux * uy * (ga[i] - gb[i] - gc[i] + gd[i]) + uy * uz * (ga[i] - gc[i] - ge[i] + gg[i]) + uz * ux * (ga[i] - gb[i] - ge[i] + gf[i])
    + ux * uy * uz * (-ga[i] + gb[i] + gc[i] - gd[i] + ge[i] - gf[i] - gg[i] + gh[i]));
  // du * (k123 + u.yzx*k456 + u.zxy*k645 + u.yzx*u.zxy*k7)
  d[0] += dux * (k1 + uy * k4 + uz * k6 + uy * uz * k7);
  d[1] += duy * (k2 + uz * k5 + ux * k4 + uz * ux * k7);
  d[2] += duz * (k3 + ux * k6 + uy * k5 + ux * uy * k7);
  return [v, d[0], d[1], d[2]];
}

/**
 * Reference of `tsBand` in the shader: noise of integer level `lvl` (frequency 2^lvl per axis,
 * times 2^ax[i]) at world point camHi + local, where local = camLo + rel.
 * `f32 = true` emulates float32 arithmetic (Math.fround after every operation) like the GPU.
 */
export function bandNoise(
  lvl: number, ax: [number, number, number], camHi: number[], local: number[], f32 = false,
): [number, number, number, number] {
  const r: F = f32 ? Math.fround : id;
  const cell = [0, 0, 0], frac = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const f = Math.pow(2, lvl + ax[i]);
    const A = r(r(camHi[i]) * f);
    const Ai = Math.floor(A);
    const q = r(r(A - Ai) + r(r(local[i]) * f));
    const qi = Math.floor(q);
    cell[i] = Ai + qi;
    frac[i] = r(q - qi);
  }
  return noised(cell[0], cell[1], cell[2], frac[0], frac[1], frac[2]);
}

// ───────────────────────── baked relief noise (what the shader samples) ─────────────────────────

/**
 * Baked relief noise. Evaluating the analytic band noise per fragment (8 gradient fetches + ~180
 * ALU per noise, up to 3 noises per band for the skin, 2–3 bands) was ≈ 65–85 % of the GPU time
 * inside the body. The shader instead samples a baked, tileable 2D slice of the SAME noise
 * (noised(), period NOISE_P = GRAD_N cells, NOISE_R texels per cell, RGBA8 with mipmaps) in three
 * axis-aligned projections blended by the surface normal (triplanar, variance-preserving weights):
 * 1–3 filtered fetches per noise. The slice is taken at the depth fraction NOISE_Z, where its
 * statistics match the 3D noise (rms 0.190 vs 0.191, gradient rms 0.500 vs 0.498, share above the
 * pore threshold 1.7 % vs 1.7 %). Anisotropic variants (furrows, fibres) scale the projected axes as
 * before; the lattice stays exact at every scale (integer cell index & mask + fraction).
 * Bilinear reconstruction at 8 texels per cell: ≈ 3 % rms value error, 5 % gradient error.
 */
export const NOISE_P = GRAD_N;
/** Texels per lattice cell of the baked slice. */
export const NOISE_R = 8;
/** Side of the baked slice texture (texels). */
export const NOISE_SIZE = NOISE_P * NOISE_R;
/** Lattice depth (fraction of a cell) of the baked slice: statistics match the 3D noise there. */
export const NOISE_Z = 0.26;
/** Gradient encoding range of the baked slice: byte = (g / NOISE_G · 0.5 + 0.5) · 255. */
export const NOISE_G = 3;

let noiseSlice: Uint8Array | null = null;

/**
 * The baked slice (NOISE_SIZE² RGBA8, x fastest): R = value·0.5+0.5, G/B = d/dx, d/dy encoded with
 * NOISE_G; texel (i, j) holds the noise at lattice point ((i + ½) / NOISE_R, (j + ½) / NOISE_R,
 * NOISE_Z), so a REPEAT-wrapped bilinear lookup at uv = lattice / NOISE_P reconstructs it. Built
 * once (≈ 20–40 ms).
 */
export function bakeNoiseSlice(): Uint8Array {
  if (noiseSlice) return noiseSlice;
  const N = NOISE_SIZE, R = NOISE_R;
  // gradients of the two lattice layers z = 0 and z = 1 as floats (the gradient table's values,
  // quantised the same way)
  const G = new Float32Array(GRAD_N * GRAD_N * 2 * 3);
  const k = 2 / 16777215;
  for (let z = 0; z < 2; z++)
    for (let y = 0; y < GRAD_N; y++)
      for (let x = 0; x < GRAD_N; x++) {
        const h = pcg3d(x, y, z), d = ((z * GRAD_N + y) * GRAD_N + x) * 3;
        for (let i = 0; i < 3; i++) G[d + i] = Math.round((((h[i] >>> 8) * k - 1) + 1) * 127.5) / 127.5 - 1;
      }
  const fz = NOISE_Z;
  const uz = fz * fz * fz * (fz * (fz * 6 - 15) + 10);
  const out = new Uint8Array(N * N * 4);
  const enc = (v: number, s: number) => Math.max(0, Math.min(255, Math.round((v / s * 0.5 + 0.5) * 255)));
  for (let j = 0; j < N; j++) {
    const py = (j + 0.5) / R, iy = Math.floor(py), fy = py - iy;
    const uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10), duy = 30 * fy * fy * (fy * (fy - 2) + 1);
    const y0 = iy & GRAD_MASK, y1 = (iy + 1) & GRAD_MASK;
    for (let i = 0; i < N; i++) {
      const px = (i + 0.5) / R, ix = Math.floor(px), fx = px - ix;
      const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10), dux = 30 * fx * fx * (fx * (fx - 2) + 1);
      const x0 = ix & GRAD_MASK, x1 = (ix + 1) & GRAD_MASK;
      // corner values dot(g, f - c) and gradient blend, layer z = 0 (c.z = 0) and z = 1 (c.z = 1)
      let v = 0, gx = 0, gy = 0;
      for (let cz = 0; cz < 2; cz++) {
        const wz = cz ? uz : 1 - uz, rz = fz - cz;
        for (let cy = 0; cy < 2; cy++) {
          const yy = cy ? y1 : y0, ry = fy - cy, wy = cy ? uy : 1 - uy, dwy = cy ? duy : -duy;
          for (let cx = 0; cx < 2; cx++) {
            const xx = cx ? x1 : x0, rx = fx - cx, wx = cx ? ux : 1 - ux, dwx = cx ? dux : -dux;
            const d = ((cz * GRAD_N + yy) * GRAD_N + xx) * 3;
            const c = G[d] * rx + G[d + 1] * ry + G[d + 2] * rz;
            v += wx * wy * wz * c;
            gx += wz * (dwx * wy * c + wx * wy * G[d]);
            gy += wz * (wx * dwy * c + wx * wy * G[d + 1]);
          }
        }
      }
      const o = (j * N + i) * 4;
      out[o] = enc(v, 1);
      out[o + 1] = enc(gx, NOISE_G);
      out[o + 2] = enc(gy, NOISE_G);
      out[o + 3] = 255;
    }
  }
  noiseSlice = out;
  return out;
}

/** Triplanar weights of the baked noise for a unit normal (|n|⁴, small ones dropped, Σw² = 1). */
export function triplanarWeights(n: readonly number[]): [number, number, number] {
  let w = n.map((c) => c * c * c * c);
  const s = w[0] + w[1] + w[2];
  w = w.map((c) => Math.max(c / s - TRI_DROP, 0));
  const l = Math.hypot(w[0], w[1], w[2]);
  return [w[0] / l, w[1] / l, w[2] / l];
}
/** Triplanar weights below this share are dropped (the projection is not sampled). */
export const TRI_DROP = 0.02;

/** Uv offsets of the three projections (decorrelate them), as in the shader. */
export const TRI_OFFSETS: readonly (readonly [number, number])[] = [[0, 0], [0.37, 0.61], [0.73, 0.19]];

/** Bilinear REPEAT lookup of the baked slice at uv (decoded: value, d/du, d/dv). */
export function sampleSlice(u: number, v: number): [number, number, number] {
  const t = bakeNoiseSlice(), N = NOISE_SIZE;
  const x = u * N - 0.5, y = v * N - 0.5;
  const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
  const r = [0, 0, 0];
  for (let c = 0; c < 4; c++) {
    const xx = ((x0 + (c & 1)) % N + N) % N, yy = ((y0 + (c >> 1)) % N + N) % N;
    const w = (c & 1 ? fx : 1 - fx) * (c >> 1 ? fy : 1 - fy);
    const o = (yy * N + xx) * 4;
    r[0] += w * (t[o] / 255 * 2 - 1);
    r[1] += w * (t[o + 1] / 255 * 2 - 1) * NOISE_G;
    r[2] += w * (t[o + 2] / 255 * 2 - 1) * NOISE_G;
  }
  return [r[0], r[1], r[2]];
}

/**
 * Reference of the shader's `tsBand` (baked, triplanar): noise of integer level `lvl` (frequency
 * 2^lvl per axis, times 2^ax[i]) at world point camHi + local with triplanar weights `w`
 * (triplanarWeights of the world normal). Returns [value, gradient in units of 2^lvl].
 * `f32 = true` emulates float32 arithmetic of the lattice computation like the GPU.
 */
export function bandNoiseBaked(
  lvl: number, ax: [number, number, number], camHi: number[], local: number[], w: readonly number[], f32 = false,
): [number, number, number, number] {
  const r: F = f32 ? Math.fround : id;
  const p = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const f = Math.pow(2, lvl + ax[i]);
    const A = r(r(camHi[i]) * f);
    const Ai = Math.floor(A);
    const q = r(r(A - Ai) + r(r(local[i]) * f));
    const qi = Math.floor(q);
    // (cell & mask) in two's complement, like the GLSL
    const cell = ((Ai + qi) % NOISE_P + NOISE_P) % NOISE_P;
    p[i] = (cell + r(q - qi)) / NOISE_P;
  }
  const sc = ax.map((a) => Math.pow(2, a));
  const out: [number, number, number, number] = [0, 0, 0, 0];
  const add = (k: number, s: [number, number, number], ia: number, ib: number) => {
    out[0] += w[k] * s[0];
    out[1 + ia] += w[k] * s[1] * sc[ia];
    out[1 + ib] += w[k] * s[2] * sc[ib];
  };
  // X-facing projection: (y, z); Y-facing: (z, x); Z-facing: (x, y)
  if (w[0] > 0) add(0, sampleSlice(p[1] + TRI_OFFSETS[0][0], p[2] + TRI_OFFSETS[0][1]), 1, 2);
  if (w[1] > 0) add(1, sampleSlice(p[2] + TRI_OFFSETS[1][0], p[0] + TRI_OFFSETS[1][1]), 2, 0);
  if (w[2] > 0) add(2, sampleSlice(p[0] + TRI_OFFSETS[2][0], p[1] + TRI_OFFSETS[2][1]), 0, 1);
  return out;
}
