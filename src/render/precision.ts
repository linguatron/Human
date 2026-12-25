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
    }
  }
  const vessels = bakeVessels();
  for (let i = 0; i < vessels.length; i++) out[i * 4 + 3] = vessels[i];
  noiseSlice = out;
  return out;
}

/** Trees of the vessel tile (bakeVessels) and the points of tissue they have to reach, stage by stage. */
const VESSEL_ROOTS = 6, VESSEL_POINTS = [9 * 9, 21 * 21, 46 * 46];

/**
 * Vessels under a mucosa: branching trees on a torus (NOISE_SIZE², one byte per texel: how much blood shows),
 * the alpha channel of the baked slice. Space colonisation (Runions et al. 2005, "Modeling and visualization of
 * leaf venation patterns"): points of tissue pull the nearest vessel until it reaches them, sparse points first
 * (branches), then denser ones (twigs); the calibres then add up from the twigs to the trunk (Murray). A trunk lies
 * deeper: broad, soft and paler, and it surfaces gradually at its root. (A contour line of a noise is always a closed
 * loop: that reads as a map, not as vessels.)
 */
export function bakeVessels(): Uint8Array {
  const N = NOISE_SIZE, H = N / 2, STEP = 4, REACHED = 6;
  let seed = 0;
  const rnd = () => pcg3d(seed++, 77, 13)[0] / 4294967296;
  const mod = (a: number) => ((a % N) + N) % N;
  const wrap = (d: number) => (d > H ? d - N : d < -H ? d + N : d);
  // vessel nodes (coordinates unwrapped along each tree)
  const x: number[] = [], y: number[] = [], up: number[] = [];
  // the points of the stage, one per cell of a jittered G × G grid (even, but not regular)
  let G = 0, ax = new Float32Array(0), ay = ax, dist = ax, near = new Int32Array(0);
  // a new node is the nearest one for some of the points within three cells
  const pullBy = (n: number) => {
    const mx = mod(x[n]), my = mod(y[n]), ci = Math.floor(mx * G / N), cj = Math.floor(my * G / N);
    for (let j = cj - 3; j <= cj + 3; j++)
      for (let i = ci - 3; i <= ci + 3; i++) {
        const a = ((j + G) % G) * G + (i + G) % G;
        const dx = wrap(ax[a] - mx), dy = wrap(ay[a] - my), d = dx * dx + dy * dy;
        if (d < dist[a]) { dist[a] = d; near[a] = n; }
      }
  };
  const add = (px: number, py: number, parent: number) => { x.push(px); y.push(py); up.push(parent); if (G) pullBy(x.length - 1); };
  // each tree begins as a winding trunk (from a bare point the branches would radiate like a star); the roots are
  // spread by the plastic ratio, the directions by the golden one
  for (let i = 0; i < VESSEL_ROOTS; i++) {
    let px = ((i * 0.7548777 + 0.1) % 1) * N, py = ((i * 0.5698403 + 0.2) % 1) * N, turn = 0;
    add(px, py, -1);
    for (let k = 0, m = 24 + 26 * rnd(); k < m; k++) {
      turn = 0.93 * turn + 0.55 * (rnd() - 0.5);
      const an = i * 2.4 + 0.4 + turn;
      px += Math.cos(an) * STEP; py += Math.sin(an) * STEP;
      add(px, py, x.length - 1);
    }
  }
  for (const points of VESSEL_POINTS) {
    G = Math.round(Math.sqrt(points));
    const cell = N / G;
    ax = new Float32Array(G * G); ay = new Float32Array(G * G);
    for (let a = 0; a < G * G; a++) { ax[a] = (a % G + rnd()) * cell; ay[a] = (Math.floor(a / G) + rnd()) * cell; }
    near = new Int32Array(G * G).fill(-1); dist = new Float32Array(G * G).fill(1e9);
    for (let i = 0; i < x.length; i++) pullBy(i);
    // (a point that already lies beside a vessel needs no branch of its own)
    let alive = Array.from(ax.keys()).filter((a) => dist[a] > (0.45 * cell) ** 2);
    for (let it = 0; it < 90 && alive.length; it++) {
      const pull = new Map<number, [number, number]>();
      for (const a of alive) {
        if (near[a] < 0) continue;
        const n = near[a], l = Math.sqrt(dist[a]) || 1, p = pull.get(n) ?? [0, 0];
        p[0] += wrap(ax[a] - mod(x[n])) / l; p[1] += wrap(ay[a] - mod(y[n])) / l;
        pull.set(n, p);
      }
      for (const [n, [dx, dy]] of pull) {
        const an = Math.atan2(dy, dx) + (rnd() - 0.5) * 1.7;
        add(x[n] + Math.cos(an) * STEP, y[n] + Math.sin(an) * STEP, n);
      }
      alive = alive.filter((a) => dist[a] > REACHED * REACHED);
    }
  }
  // calibre: cubes add up (Murray's law; a little less steep, so trunks stand out); children come after parents
  const n = x.length, flow = new Float32Array(n), first = new Int32Array(n).fill(-1), len = new Float32Array(n);
  for (let i = n - 1; i >= 0; i--) {
    flow[i] = Math.max(flow[i], 1);
    const p = up[i];
    if (p < 0) continue;
    flow[p] += flow[i];
    if (first[p] < 0 || flow[i] > flow[first[p]]) first[p] = i;
  }
  // the zigzag of the growth steps, smoothed along each vessel
  for (let k = 0; k < 9; k++)
    for (let i = 0; i < n; i++) {
      const p = up[i], c = first[i];
      if (p < 0 || c < 0) continue;
      x[i] = 0.5 * x[i] + 0.25 * (x[p] + x[c]); y[i] = 0.5 * y[i] + 0.25 * (y[p] + y[c]);
    }
  // vessels wind: a swaying offset, the same for neighbours (sines of the tile, so its edges still meet)
  for (let i = 0; i < n; i++) {
    const a = (x[i] * 2 * Math.PI) / N, b = (y[i] * 2 * Math.PI) / N;
    x[i] += 5 * Math.sin(5 * b + 2 * a + 1) + 3 * Math.sin(11 * b - 4 * a);
    y[i] += 5 * Math.sin(6 * a - b + 2) + 3 * Math.sin(12 * a + 5 * b + 4);
  }
  const out = new Float32Array(N * N);
  for (let i = 0; i < n; i++) {
    const p = up[i];
    if (p < 0) continue;
    len[i] = len[p] + STEP;
    const r = 0.36 * Math.pow(flow[i], 0.36), soft = 0.7 + 0.5 * r;
    const ink = Math.min(1, 0.35 + 0.1 * flow[i]) * (1 - 0.5 * Math.min(1, r / 3.5)) * Math.min(1, len[i] / 70);
    const R = r + soft, x0 = x[p], y0 = y[p], ex = x[i] - x0, ey = y[i] - y0, e2 = Math.max(ex * ex + ey * ey, 1e-6);
    for (let v = Math.floor(Math.min(y0, y[i]) - R); v <= Math.max(y0, y[i]) + R; v++)
      for (let u = Math.floor(Math.min(x0, x[i]) - R); u <= Math.max(x0, x[i]) + R; u++) {
        const t = Math.max(0, Math.min(1, ((u + 0.5 - x0) * ex + (v + 0.5 - y0) * ey) / e2));
        const d = Math.hypot(u + 0.5 - x0 - t * ex, v + 0.5 - y0 - t * ey);
        let a = Math.max(0, Math.min(1, (R - d) / (2 * soft)));
        a = a * a * (3 - 2 * a) * ink * 1.35;
        const o = (((v % N) + N) % N) * N + (((u % N) + N) % N);
        if (a > out[o]) out[o] = a;
      }
  }
  return Uint8Array.from(out, (a) => Math.round(255 * Math.min(1, a)));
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
