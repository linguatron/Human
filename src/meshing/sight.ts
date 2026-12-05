/**
 * Line of sight from the camera through its cavity (LodManager "Line of sight").
 *
 * Inside a lumen most of the surfaces near the camera are walls of the same lumen system that are
 * NOT in sight: the rest of the bronchial tree seen from the trachea, the far loops of the small
 * intestine. A panorama of free distances answers "can a straight free line from the camera reach
 * this node box?" for every node of the octree:
 *
 *  - castPanorama (in the occlusion worker): a cube map of R×R texels per face around the camera c;
 *    each texel's CONE (half-angle coneAngle(R), covering the texel) is marched through the free
 *    field (inside a lumen: the camera's lumen component, plus the outside of the body when an
 *    opening is in sight; outside: the outside of the body and the lumens open to it) until the
 *    whole cone cross-section lies in solid (field > cone radius: every line of the cone is blocked
 *    there), or it travels maxT / leaves the clamp box (→ ∞). A tube far away and narrower than a
 *    texel is therefore still seen down its length.
 *  - SightMap (main thread): the cone distances (padded by the marching tolerance), grouped into
 *    tiles with bounding cones. reaches(box) tests the central rays of the texels whose cones may
 *    cross the box, against the box grown by the cone radius at its far side: the box is reached
 *    when one of them gets to it before its cone is blocked.
 *
 * The test errs towards "reached" (cone marching, padding, bounding-sphere culling; a thin wall
 * across a wide cone may let it through), and the LOD manager only coarsens nodes that are not
 * reached (it never hides them), so an error costs triangles, never detail in sight or a hole.
 */
import type { Box, CNode, V3 } from '../sdf/types';
import { evalD } from '../sdf/evalScalar';

/** Steps per cone (beyond: the cone counts as free, → ∞). */
const MAX_STEPS = 256;
/** Tile edge in texels (tiles are culled by their bounding cone before testing texels). */
const TILE = 4;

/** Unit direction of the centre (or any point, u/v in [−1, 1]) of cube face f. */
export function cubeDir(f: number, u: number, v: number, out: number[] = [0, 0, 0]): number[] {
  const a = f >> 1, s = f & 1 ? -1 : 1;
  out[a] = s;
  out[(a + 1) % 3] = u;
  out[(a + 2) % 3] = v;
  const l = Math.hypot(out[0], out[1], out[2]);
  out[0] /= l; out[1] /= l; out[2] /= l;
  return out;
}

/** Texel index (f·R + j)·R + i of a direction (not necessarily unit). */
export function cubeTexel(x: number, y: number, z: number, R: number): number {
  const ax = Math.abs(x), ay = Math.abs(y), az = Math.abs(z);
  const a = ax >= ay && ax >= az ? 0 : ay >= az ? 1 : 2;
  const d = [x, y, z];
  const m = Math.abs(d[a]);
  const f = a * 2 + (d[a] < 0 ? 1 : 0);
  const u = d[(a + 1) % 3] / m, v = d[(a + 2) % 3] / m;
  const i = Math.min(R - 1, Math.max(0, Math.floor(((u + 1) / 2) * R)));
  const j = Math.min(R - 1, Math.max(0, Math.floor(((v + 1) / 2) * R)));
  return (f * R + j) * R + i;
}

/** Half-angle of the cones of an R×R-per-face cube map: covers the largest texel (at a face centre). */
export function coneAngle(R: number): number {
  return Math.atan(Math.SQRT2 / R) * 1.05;
}

/**
 * Cone distance of each of the 6·R² cube-map texels from c: the distance at which the whole texel
 * cone is blocked (field > cone radius + tol), or Infinity when it travels maxT (or leaves `clamp`)
 * before. Cone marching: field − cone radius is (1 + tan ρ)-Lipschitz along the axis, so a step of
 * (radius + tol − field) / (1 + tan ρ) cannot skip the blocking point; at least `step`. The field
 * must be negative in the free region.
 */
export function castPanorama(field: CNode, c: V3, R: number, step: number, tol: number, maxT: number, clamp?: Box): Float32Array {
  const out = new Float32Array(6 * R * R);
  castTexels(field, c, R, step, tol, maxT, clamp, out, 0, out.length);
  return out;
}

/**
 * The texels [t0, t1) of castPanorama into `out` (the occlusion worker casts a panorama in slices, so
 * that a cavity view request is answered between them).
 */
export function castTexels(
  field: CNode, c: V3, R: number, step: number, tol: number, maxT: number, clamp: Box | undefined,
  out: Float32Array, t0: number, t1: number,
): void {
  const d = [0, 0, 0];
  const k = Math.tan(coneAngle(R)), lip = 1 + k;
  for (let tx = t0; tx < t1; tx++) {
    const i = tx % R, j = ((tx / R) | 0) % R, f = (tx / (R * R)) | 0;
    cubeDir(f, ((i + 0.5) / R) * 2 - 1, ((j + 0.5) / R) * 2 - 1, d);
    const dx = d[0], dy = d[1], dz = d[2];
    // the part of the ray inside the clamp box (beyond it everything counts as free)
    let t = 0, tMax = maxT;
    if (clamp) {
      for (let a = 0; a < 3; a++) {
        const da = d[a];
        if (Math.abs(da) < 1e-12) {
          if (c[a] < clamp[a] || c[a] > clamp[a + 3]) tMax = -1;
          continue;
        }
        let lo = (clamp[a] - c[a]) / da, hi = (clamp[a + 3] - c[a]) / da;
        if (lo > hi) { const x = lo; lo = hi; hi = x; }
        if (lo > t) t = lo;
        if (hi < tMax) tMax = hi;
      }
    }
    let hit = Infinity;
    if (t < tMax)
      for (let s = 0; s < MAX_STEPS; s++) {
        const q = evalD(field, c[0] + dx * t, c[1] + dy * t, c[2] + dz * t) - k * t - tol;
        if (q > 0) { hit = t; break; }
        t += Math.max(-q / lip, step);
        if (t >= tMax) break;
      }
    out[tx] = hit;
  }
}

interface Layout {
  /** Texel centre directions (xyz per texel). */
  dir: Float32Array;
  /** Tiles: centre direction (xyz), angular radius; texel lists. */
  tileDir: Float32Array;
  tileRad: Float32Array;
  tileTexels: Int32Array[];
  /** Upper bound of the angular half-width of a texel cone (rad). */
  rho: number;
}

const LAYOUTS = new Map<number, Layout>();

function layout(R: number): Layout {
  let L = LAYOUTS.get(R);
  if (L) return L;
  const n = 6 * R * R;
  const dir = new Float32Array(n * 3);
  const d = [0, 0, 0];
  for (let f = 0; f < 6; f++)
    for (let j = 0; j < R; j++)
      for (let i = 0; i < R; i++) {
        const t = (f * R + j) * R + i;
        cubeDir(f, ((i + 0.5) / R) * 2 - 1, ((j + 0.5) / R) * 2 - 1, d);
        dir.set(d, t * 3);
      }
  const T = Math.max(1, Math.min(TILE, R)), nt = Math.ceil(R / T);
  const tileDir: number[] = [], tileRad: number[] = [], tileTexels: Int32Array[] = [];
  for (let f = 0; f < 6; f++)
    for (let tj = 0; tj < nt; tj++)
      for (let ti = 0; ti < nt; ti++) {
        const i0 = ti * T, j0 = tj * T, i1 = Math.min(R, i0 + T), j1 = Math.min(R, j0 + T);
        const uc = ((i0 + i1) / 2 / R) * 2 - 1, vc = ((j0 + j1) / 2 / R) * 2 - 1;
        const cd = cubeDir(f, uc, vc, [0, 0, 0]);
        let rad = 0;
        for (const [ii, jj] of [[i0, j0], [i1, j0], [i0, j1], [i1, j1]]) {
          cubeDir(f, (ii / R) * 2 - 1, (jj / R) * 2 - 1, d);
          rad = Math.max(rad, Math.acos(Math.min(1, cd[0] * d[0] + cd[1] * d[1] + cd[2] * d[2])));
        }
        const tex: number[] = [];
        for (let j = j0; j < j1; j++) for (let i = i0; i < i1; i++) tex.push((f * R + j) * R + i);
        tileDir.push(cd[0], cd[1], cd[2]);
        tileRad.push(rad);
        tileTexels.push(Int32Array.from(tex));
      }
  L = { dir, rho: coneAngle(R), tileDir: Float32Array.from(tileDir), tileRad: Float32Array.from(tileRad), tileTexels };
  LAYOUTS.set(R, L);
  return L;
}

/** A panorama of free distances from a camera position, with the node box query. */
export class SightMap {
  /** Cone distance per texel (m, + pad). */
  private readonly far: Float32Array;
  private readonly tileFar: Float32Array;
  private readonly L: Layout;
  /** Box queries answered (statistics). */
  queries = 0;

  /**
   * @param c    the camera position the rays start from
   * @param R    texels per cube face edge
   * @param hits castPanorama output
   * @param pad  added to every cone distance (marching tolerance)
   */
  constructor(readonly c: V3, readonly R: number, hits: Float32Array, readonly pad: number) {
    const L = (this.L = layout(R));
    const n = 6 * R * R;
    const far = (this.far = new Float32Array(n));
    for (let t = 0; t < n; t++) far[t] = hits[t] + pad;
    this.tileFar = new Float32Array(L.tileTexels.length);
    L.tileTexels.forEach((tex, i) => {
      let m = 0;
      for (const t of tex) if (far[t] > m) m = far[t];
      this.tileFar[i] = m;
    });
  }

  /** Number of texels (6·R²). */
  get texels(): number {
    return this.far.length;
  }

  /**
   * Where the central ray of texel t meets the walls (approximately: where its cone gets blocked,
   * a cone radius or so past the surface the camera sees): writes the point to `out` and returns the
   * distance, Infinity for a free ray (`out` untouched).
   */
  hit(t: number, out: number[]): number {
    const d = this.far[t] - this.pad;
    if (!Number.isFinite(d)) return Infinity;
    const dir = this.L.dir, c = this.c;
    out[0] = c[0] + dir[t * 3] * d;
    out[1] = c[1] + dir[t * 3 + 1] * d;
    out[2] = c[2] + dir[t * 3 + 2] * d;
    return d;
  }

  /** Cone distance (padded) in the direction of p. */
  freeToward(p: V3): number {
    return this.far[cubeTexel(p[0] - this.c[0], p[1] - this.c[1], p[2] - this.c[2], this.R)];
  }

  /** Some ray from c gets into the box [lo, hi] (grown by g) before leaving the free region. */
  reaches(lo: ArrayLike<number>, hi: ArrayLike<number>, g: number): boolean {
    this.queries++;
    const c = this.c;
    const x0 = lo[0] - g, y0 = lo[1] - g, z0 = lo[2] - g, x1 = hi[0] + g, y1 = hi[1] + g, z1 = hi[2] + g;
    if (c[0] >= x0 && c[0] <= x1 && c[1] >= y0 && c[1] <= y1 && c[2] >= z0 && c[2] <= z1) return true;
    const ox = (x0 + x1) / 2 - c[0], oy = (y0 + y1) / 2 - c[1], oz = (z0 + z1) / 2 - c[2];
    const r = 0.5 * Math.hypot(x1 - x0, y1 - y0, z1 - z0);
    const D = Math.hypot(ox, oy, oz);
    if (D <= r) return true;
    const near = D - r;
    const L = this.L, rho = L.rho;
    const beta = Math.asin(r / D);
    const ux = ox / D, uy = oy / D, uz = oz / D;
    // texel cones are padded by rho: grow the box by the cone width at the far side of the box
    const e = Math.tan(rho) * (D + r);
    const bx0 = x0 - e, by0 = y0 - e, bz0 = z0 - e, bx1 = x1 + e, by1 = y1 + e, bz1 = z1 + e;
    const td = L.tileDir, tr = L.tileRad, dir = L.dir, far = this.far;
    for (let k = 0; k < tr.length; k++) {
      if (this.tileFar[k] < near) continue;
      const lim = beta + tr[k] + rho;
      if (lim < Math.PI && ux * td[k * 3] + uy * td[k * 3 + 1] + uz * td[k * 3 + 2] < Math.cos(lim)) continue;
      const tex = L.tileTexels[k];
      for (let q = 0; q < tex.length; q++) {
        const t = tex[q], f = far[t];
        if (f < near) continue;
        // slab test of the central ray against the grown box
        const dx = dir[t * 3], dy = dir[t * 3 + 1], dz = dir[t * 3 + 2];
        let t0 = 0, t1 = f;
        if (Math.abs(dx) < 1e-12) { if (c[0] < bx0 || c[0] > bx1) continue; }
        else {
          let a = (bx0 - c[0]) / dx, b = (bx1 - c[0]) / dx;
          if (a > b) { const s = a; a = b; b = s; }
          if (a > t0) t0 = a; if (b < t1) t1 = b;
          if (t0 > t1) continue;
        }
        if (Math.abs(dy) < 1e-12) { if (c[1] < by0 || c[1] > by1) continue; }
        else {
          let a = (by0 - c[1]) / dy, b = (by1 - c[1]) / dy;
          if (a > b) { const s = a; a = b; b = s; }
          if (a > t0) t0 = a; if (b < t1) t1 = b;
          if (t0 > t1) continue;
        }
        if (Math.abs(dz) < 1e-12) { if (c[2] < bz0 || c[2] > bz1) continue; }
        else {
          let a = (bz0 - c[2]) / dz, b = (bz1 - c[2]) / dz;
          if (a > b) { const s = a; a = b; b = s; }
          if (a > t0) t0 = a; if (b < t1) t1 = b;
          if (t0 > t1) continue;
        }
        return true;
      }
    }
    return false;
  }
}
