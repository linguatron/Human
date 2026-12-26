/**
 * Rest maps M: S → P for 'warp' nodes (types.ts WarpNode, build.ts S.warp).
 *
 * The runtime lives in ONE space S (the scan's: camera, octree, chunks, the scanned hull grid). The
 * atlas anatomy is authored in P (its rest space) and evaluated through a warp node:
 *
 *     warp(ch)(x) = σ · ch(M(x)),     σ = 1 / L,   L = certified sup ‖J_M‖₂ over all space
 *
 * Lower bound: for x and its nearest surface point y in S, M(y) lies on ch's surface in P, so
 * |ch(M(x))| ≤ d_P(M(x)) ≤ |M(x) − M(y)| ≤ L·|x − y| = L·d_S(x): σ·|ch(M(x))| ≤ d_S(x) — sphere tracing
 * and every culling bound stay valid. Lipschitz: ‖∇(σ·ch∘M)‖ ≤ σ·Lip(ch)·L = Lip(ch). Signs are exact
 * (W = M⁻¹ maps P's solid onto S's).
 *
 * ── Interface (class RestMap) ──
 *  - apply / jacobian: M(x) and J_M(x) (row-major, J[3i + j] = ∂M_i/∂x_j), double precision;
 *  - support: the S box outside which M(x) = x EXACTLY (M then maps the support onto itself, so W is
 *    the identity outside it too); null for the identity map;
 *  - certified bounds per box (MapBounds: sup ‖J_M − I‖₂, sup ‖J_M‖₂, inf σ_min(J_M)) from a max / min
 *    pyramid over the support whose finest cells an implementation bounds analytically (cellBounds);
 *    global L, Linv = 1 / inf σ_min (the Lipschitz bound of W) and maxDisp = sup |M(x) − x|;
 *  - toP(q): a P box containing M(q) (prune / cull map their S query box through it):
 *        M(x) = x + u(c) + (u(x) − u(c)),  |u(x) − u(c)| ≤ sup_q ‖J_u‖ · |x − c|      (u = M − id)
 *  - toS(b): an S box containing W(b) (compile: the warp's bb; bounds.ts: culling terms):
 *        W(p) = p + v(c) + (v(p) − v(c)), ‖J_v‖ = ‖J_M⁻¹(I − J_M)‖ ≤ du / smin over W(b) ⊂ b ⊕ maxDisp,
 *    v(c) by Newton; intersected with the crude b ⊕ maxDisp;
 *  - forward(p): W(p) = M⁻¹(p) by damped Newton in double precision (seeded by an optional coarse
 *    SeedTable, else by the fixed-point iteration x ← p − u(x), a contraction since ‖J_u‖ < 1),
 *    residual |M(x) − p| ≲ 1e-15 m: one discrete M everywhere (forward is exactly consistent with it).
 *
 * Three implementations: IdentityMap (exact pass-through; the built-in map 'identity' exists in
 * every thread), SyntheticMap (a head-like rigid motion blended out by a C2 radial falloff plus a
 * C2 shear bump, the identity far away; analytic certified cell bounds) and FittedMap (type 'fitted':
 * the fitted body map of the scan, sparse multi-level cubic B-splines decoded from a binary asset, see
 * restMapFitted.ts; its certified cell bounds and the local σ field kmin are baked into the asset).
 * All three types are built in (this module imports them), so every thread that imports restMap.ts
 * can rebuild any of them from its spec; registerRestMapType adds further types (tests).
 *
 * ── Store and workers ──
 * Trees reference maps by id. Maps are registered per thread (registerRestMap(spec)) and reach every
 * worker ONCE at init as their specs (restMapSpecs() → init message → registerRestMapSpecs()), like
 * the grids (sdf/grid.ts). Compiled warp nodes cache the resolved map non-enumerably (CWarpFields.wm).
 *
 * ── Fibres ──
 * Fibre records stay in P. A fibre direction at an S point is d_S ∝ J_M(x)⁻¹ · d_P(M(x)) with the P
 * normal n_P ∝ J_M(x)⁻ᵀ · n_S (warpFiberAt). The renderer evaluates fibre coordinates at a vertex's rest
 * position M(y) (the physio rest attribute of plan R2), where the record is valid: the noise pattern is
 * then carried by the vertices, which IS the push-forward by J_M⁻¹ — no per-fragment mapping needed.
 */
import type { Box, CFiber, CNode, CWarpFields, M3, V3 } from './types';
import { fiberAt } from './fiber';
import { symEigen3 } from './math';
import { boundsCell, decodeFitted, fittedApply, fittedCoarse, fittedJacobian, fittedKmin, type FittedData, type FittedLevel, type KminLevel } from './restMapFitted';

// ───────────────────────── bounds and specs ─────────────────────────

/** Certified bounds of a map over an S box. */
export interface MapBounds {
  /** sup ‖J_M − I‖₂ (the Lipschitz constant of the displacement u = M − id). */
  du: number;
  /** sup ‖J_M‖₂ (≥ 1 where the box leaves the support). */
  L: number;
  /** inf σ_min(J_M) (> 0: M is a local diffeomorphism). */
  smin: number;
}

/** A rest map as stored and posted to workers: plain data (structured-clone safe). */
export interface RestMapSpec {
  id: string;
  type: string;
  params?: Record<string, unknown>;
  /** Binary payload (fitted maps). */
  buf?: ArrayBuffer;
}

/** Smallest certified inf σ_min(J_M) a map may have (below it the map is rejected as not invertible). */
export const MIN_SMIN = 0.05;

const IDENT_BOUNDS: Readonly<MapBounds> = { du: 0, L: 1, smin: 1 };

const overlaps = (a: Box, b: Box): boolean =>
  !(a[0] > b[3] || a[3] < b[0] || a[1] > b[4] || a[4] < b[1] || a[2] > b[5] || a[5] < b[2]);
const finiteBox = (b: Box): boolean => b[3] - b[0] < 1e8 && b[4] - b[1] < 1e8 && b[5] - b[2] < 1e8;

/** Distance from point c to box b (0 inside) and the largest distance from c to a point of b. */
function distRange(b: Box, cx: number, cy: number, cz: number): [number, number] {
  const dx = Math.max(b[0] - cx, cx - b[3], 0), dy = Math.max(b[1] - cy, cy - b[4], 0), dz = Math.max(b[2] - cz, cz - b[5], 0);
  const fx = Math.max(Math.abs(b[0] - cx), Math.abs(b[3] - cx));
  const fy = Math.max(Math.abs(b[1] - cy), Math.abs(b[4] - cy));
  const fz = Math.max(Math.abs(b[2] - cz), Math.abs(b[5] - cz));
  return [Math.sqrt(dx * dx + dy * dy + dz * dz), Math.sqrt(fx * fx + fy * fy + fz * fz)];
}

/** Inverse of a row-major 3×3 matrix into out (false: singular). */
export function inv3(m: ArrayLike<number>, out: Float64Array | number[]): boolean {
  const a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5], g = m[6], h = m[7], i = m[8];
  const A = e * i - f * h, B = f * g - d * i, C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (!(Math.abs(det) > 1e-300) || !Number.isFinite(det)) return false;
  const k = 1 / det;
  out[0] = A * k; out[1] = (c * h - b * i) * k; out[2] = (b * f - c * e) * k;
  out[3] = B * k; out[4] = (a * i - c * g) * k; out[5] = (c * d - a * f) * k;
  out[6] = C * k; out[7] = (b * g - a * h) * k; out[8] = (a * e - b * d) * k;
  return true;
}

// ───────────────────────── the bound pyramid ─────────────────────────

/**
 * Max / min pyramid of certified cell bounds over a box: level 0 has n³ cells (n a power of two),
 * every coarser level halves n (its cells: max du, max L, min smin of their 8 children). A query uses
 * the finest level whose cells are at least half the query's extent (≤ 3 cells per axis).
 */
export class BoundPyramid {
  readonly levels: { n: number; h: V3; du: Float64Array; L: Float64Array; sm: Float64Array }[] = [];
  constructor(readonly box: Box, n: number, cell: (b: Box) => MapBounds) {
    if (!(n >= 1 && (n & (n - 1)) === 0)) throw new Error('BoundPyramid: n must be a power of two');
    const ext: V3 = [box[3] - box[0], box[4] - box[1], box[5] - box[2]];
    const n3 = n * n * n;
    const du = new Float64Array(n3), L = new Float64Array(n3), sm = new Float64Array(n3);
    const h: V3 = [ext[0] / n, ext[1] / n, ext[2] / n];
    for (let k = 0, q = 0; k < n; k++)
      for (let j = 0; j < n; j++)
        for (let i = 0; i < n; i++, q++) {
          const b: Box = [
            box[0] + i * h[0], box[1] + j * h[1], box[2] + k * h[2],
            i + 1 === n ? box[3] : box[0] + (i + 1) * h[0], j + 1 === n ? box[4] : box[1] + (j + 1) * h[1], k + 1 === n ? box[5] : box[2] + (k + 1) * h[2],
          ];
          const c = cell(b);
          du[q] = c.du; L[q] = c.L; sm[q] = c.smin;
        }
    this.levels.push({ n, h, du, L, sm });
    while (n > 1) {
      const p = this.levels[this.levels.length - 1];
      const m = n >> 1, m3 = m * m * m;
      const d2 = new Float64Array(m3), L2 = new Float64Array(m3), s2 = new Float64Array(m3);
      for (let k = 0, q = 0; k < m; k++)
        for (let j = 0; j < m; j++)
          for (let i = 0; i < m; i++, q++) {
            let a = 0, l = 0, s = Infinity;
            for (let c = 0; c < 8; c++) {
              const r = (2 * i + (c & 1)) + n * ((2 * j + ((c >> 1) & 1)) + n * (2 * k + (c >> 2)));
              if (p.du[r] > a) a = p.du[r];
              if (p.L[r] > l) l = p.L[r];
              if (p.sm[r] < s) s = p.sm[r];
            }
            d2[q] = a; L2[q] = l; s2[q] = s;
          }
      n = m;
      this.levels.push({ n, h: [ext[0] / n, ext[1] / n, ext[2] / n], du: d2, L: L2, sm: s2 });
    }
  }

  /** Bounds over the part of q inside the pyramid's box (null: q misses it). */
  query(q: Box, out: MapBounds): MapBounds | null {
    const B = this.box;
    if (!overlaps(q, B)) return null;
    const x0 = Math.max(q[0], B[0]), y0 = Math.max(q[1], B[1]), z0 = Math.max(q[2], B[2]);
    const x1 = Math.min(q[3], B[3]), y1 = Math.min(q[4], B[4]), z1 = Math.min(q[5], B[5]);
    let l = 0;
    while (l < this.levels.length - 1) {
      const h = this.levels[l].h;
      if (h[0] * 2 >= x1 - x0 && h[1] * 2 >= y1 - y0 && h[2] * 2 >= z1 - z0) break;
      l++;
    }
    const L = this.levels[l], n = L.n;
    const idx = (v: number, o: number, h: number): number => Math.min(n - 1, Math.max(0, Math.floor((v - o) / h)));
    const i0 = idx(x0, B[0], L.h[0]), i1 = idx(x1, B[0], L.h[0]);
    const j0 = idx(y0, B[1], L.h[1]), j1 = idx(y1, B[1], L.h[1]);
    const k0 = idx(z0, B[2], L.h[2]), k1 = idx(z1, B[2], L.h[2]);
    let du = 0, Lm = 0, sm = Infinity;
    for (let k = k0; k <= k1; k++)
      for (let j = j0; j <= j1; j++)
        for (let i = i0; i <= i1; i++) {
          const r = i + n * (j + n * k);
          if (L.du[r] > du) du = L.du[r];
          if (L.L[r] > Lm) Lm = L.L[r];
          if (L.sm[r] < sm) sm = L.sm[r];
        }
    out.du = du; out.L = Lm; out.smin = sm;
    return out;
  }

  /** Bounds over the whole box (the top cell). */
  top(): MapBounds {
    const t = this.levels[this.levels.length - 1];
    return { du: t.du[0], L: t.L[0], smin: t.sm[0] };
  }
}

// ───────────────────────── rest maps ─────────────────────────

/** Rounding guard added to every mapped box (m). */
const PAD = 1e-12;

export abstract class RestMap {
  /** M is exactly the identity everywhere (evaluators may pass through). */
  readonly identity: boolean = false;
  /** S box outside which M(x) = x exactly (null: the identity map). */
  abstract readonly support: Box | null;
  /** Certified sup ‖J_M‖₂ over all space (≥ 1): σ = 1 / L. */
  L = 1;
  /** Certified sup ‖J_M⁻¹‖₂ = 1 / inf σ_min(J_M) (the Lipschitz bound of W). */
  Linv = 1;
  /** Certified sup ‖J_M − I‖₂ over all space (< 1). */
  du = 0;
  /** Certified sup |M(x) − x|. */
  maxDisp = 0;
  /**
   * The warp value uses a local σ field (scale() is not σ·c): then σ·c ≤ value ≤ c for c ≥ 0 and
   * c ≤ value ≤ σ·c for c < 0, and the thresholds / intervals of the evaluators use that two-sided form
   * (warpAtLeast, warpInterval).
   */
  readonly local: boolean = false;
  /**
   * Lipschitz bound of the warp value in S for a 1-Lipschitz child: 1 for σ·child∘M; the local σ field adds
   * its own slope (FittedMap.scale). The mesher widens its emptiness test and margin with it.
   */
  warpLip = 1;
  protected pyr: BoundPyramid | null = null;

  constructor(readonly id: string, readonly spec: RestMapSpec) {}

  /** M(x) → out[o..o+2] (double precision; exactly x outside the support). */
  abstract apply(x: number, y: number, z: number, out: Float64Array | number[], o?: number): void;
  /** M(x) → P, J_M(x) → J (row-major: J[3i + j] = ∂M_i/∂x_j). */
  abstract jacobian(x: number, y: number, z: number, P: Float64Array | number[], J: Float64Array | number[]): void;
  /** Certified bounds over one (closed) box of the support (the pyramid's finest cells). */
  protected abstract cellBounds(b: Box): MapBounds;

  /**
   * Build the bound pyramid over the support (n cells per axis) and the global bounds; throws when M is not
   * invertible. contraction: also require sup ‖J_M − I‖ < 1 (the fixed-point seed of restForward is then a
   * contraction); a map that does not meet it supplies its own Newton seed (seedForward).
   */
  protected finish(n: number, maxDisp: number, contraction = true): void {
    const sup = this.support;
    if (!sup) return;
    this.pyr = new BoundPyramid(sup, n, (b) => this.cellBounds(b));
    const t = this.pyr.top();
    if (!(t.smin >= MIN_SMIN) || (contraction && !(t.du < 1))) {
      throw new Error(`rest map '${this.id}': not certifiably invertible (inf σ_min ≥ ${t.smin}, sup ‖J − I‖ ≤ ${t.du})`);
    }
    this.L = Math.max(1, t.L);
    this.Linv = 1 / Math.min(1, t.smin);
    this.du = t.du;
    this.maxDisp = maxDisp;
  }

  /**
   * Initial guess of W(p) for restForward when the caller gives none (null: the default, three fixed-point
   * steps x ← p − u(x)).
   */
  seedForward(_px: number, _py: number, _pz: number, _out: Float64Array | number[]): boolean {
    return false;
  }

  /** M over many points: Float64 outputs (the warp's batch path keeps P coordinates in double). */
  applyBatch(
    X: ArrayLike<number>, Y: ArrayLike<number>, Z: ArrayLike<number>, cnt: number,
    PX: Float64Array, PY: Float64Array, PZ: Float64Array,
  ): void {
    const t = TMP;
    for (let i = 0; i < cnt; i++) {
      this.apply(X[i], Y[i], Z[i], t, 0);
      PX[i] = t[0]; PY[i] = t[1]; PZ[i] = t[2];
    }
  }

  /**
   * The warp's value at the S point x for the child value c at M(x) (σ = the node's global factor 1 / L):
   * σ·c here; a map with a local σ field returns a larger magnitude where it may (FittedMap.scale). Always a
   * lower bound of the S distance when |c| is one of the P distance, odd and non-decreasing in c.
   */
  scale(x: number, y: number, z: number, c: number, s: number): number {
    return WARP_STRETCH ? c / this.stretchSmooth(x, y, z) : s * c;
  }

  /** scale() over many points: out[i] = value for the child value D[i] at the S point (X, Y, Z)[i]. */
  scaleBatch(
    X: ArrayLike<number>, Y: ArrayLike<number>, Z: ArrayLike<number>, cnt: number,
    D: ArrayLike<number>, out: { [i: number]: number }, s: number,
  ): void {
    if (WARP_STRETCH) { stretchBatch(this, X, Y, Z, cnt, D, out); return; }
    for (let i = 0; i < cnt; i++) out[i] = s * D[i];
  }

  /** max(1, σ_max(J_M(x))) — the stretch of M at x alone (memoised for the last point: one per tree query). */
  stretchAt(x: number, y: number, z: number): number {
    const m = this.stretchMemo;
    if (m[0] === x && m[1] === y && m[2] === z) return m[3];
    const J = STRETCH_J;
    this.jacobian(x, y, z, STRETCH_P, J);
    // σ_max² = the largest eigenvalue of JᵀJ
    const g: M3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) g[3 * i + j] = J[i] * J[j] + J[3 + i] * J[3 + j] + J[6 + i] * J[6 + j];
    const ev = symEigen3(g).val;
    const s = Math.max(1, Math.sqrt(Math.max(ev[0], ev[1], ev[2])));
    m[0] = x; m[1] = y; m[2] = z; m[3] = s;
    return s;
  }
  protected readonly stretchMemo = [NaN, NaN, NaN, 1];

  /** Lattice spacing of stretchSmooth (0: stretchAt itself; a fitted map: its finest spline spacing). */
  protected stretchCell = 0;
  private stretchCache: Map<number, number> | null = null;

  /**
   * stretchAt trilinearly interpolated from a lattice of spacing stretchCell (the nodes cached): continuous,
   * in [1, L], about 3× cheaper than a Jacobian per point where the lattice is warm (the stretch mode's batches).
   */
  stretchSmooth(x: number, y: number, z: number): number {
    const h = this.stretchCell;
    if (!(h > 0)) return this.stretchAt(x, y, z);
    const fx = x / h, fy = y / h, fz = z / h;
    const i = Math.floor(fx), j = Math.floor(fy), k = Math.floor(fz);
    const tx = fx - i, ty = fy - j, tz = fz - k;
    let v = 0;
    for (let c = 0; c < 8; c++) {
      const di = c & 1, dj = (c >> 1) & 1, dk = c >> 2;
      const w = (di ? tx : 1 - tx) * (dj ? ty : 1 - ty) * (dk ? tz : 1 - tz);
      if (w > 0) v += w * this.stretchNode(i + di, j + dj, k + dk, h);
    }
    return v;
  }

  private stretchNode(i: number, j: number, k: number, h: number): number {
    const key = i + 4096 + 8192 * (j + 4096 + 8192 * (k + 4096));
    const c = (this.stretchCache ??= new Map());
    let v = c.get(key);
    if (v === undefined) {
      if (c.size >= STRETCH_CACHE_MAX) c.clear();
      v = this.stretchAt(i * h, j * h, k * h);
      c.set(key, v);
    }
    return v;
  }

  /** Certified bounds over an S box (identity bounds away from the support). */
  boxBounds(q: Box, out: MapBounds = { du: 0, L: 1, smin: 1 }): MapBounds {
    if (!this.pyr || !this.pyr.query(q, out)) { out.du = 0; out.L = 1; out.smin = 1; }
    return out;
  }

  /**
   * Tight bounds for culling by S distance (meshing/cull.ts cullNear): a P box containing M(q) into `out`, and as
   * the result the largest stretch σ_max(J_M) over q grown by M (≥ 1) — a P point farther than that · M from a
   * surface is farther than M from it in S. 0: the map has no such bounds (the caller keeps toP and σ).
   */
  near(_q: Box, _M: number, _out: Box): number { return 0; }

  /** A P box containing M(q) (q an S box). */
  toP(q: Box): Box {
    const sup = this.support;
    if (!sup || !finiteBox(q) || !overlaps(q, sup)) return q;
    const cx = (q[0] + q[3]) / 2, cy = (q[1] + q[4]) / 2, cz = (q[2] + q[5]) / 2;
    const r = 0.5 * Math.hypot(q[3] - q[0], q[4] - q[1], q[5] - q[2]);
    const t = TMP;
    this.apply(cx, cy, cz, t, 0);
    const b = this.boxBounds(q, BTMP);
    const e = b.du * r * (1 + 1e-12) + PAD * (1 + Math.abs(cx) + Math.abs(cy) + Math.abs(cz));
    const ux = t[0] - cx, uy = t[1] - cy, uz = t[2] - cz;
    return [q[0] + ux - e, q[1] + uy - e, q[2] + uz - e, q[3] + ux + e, q[4] + uy + e, q[5] + uz + e];
  }

  /** An S box containing W(b) = M⁻¹(b) (b a P box). */
  toS(b: Box): Box {
    const sup = this.support;
    // W is the identity outside the support (M maps the support onto itself)
    if (!sup || !finiteBox(b) || !overlaps(b, sup)) return b;
    const g = this.maxDisp * (1 + 1e-12) + PAD;
    const crude: Box = [b[0] - g, b[1] - g, b[2] - g, b[3] + g, b[4] + g, b[5] + g];
    const cx = (b[0] + b[3]) / 2, cy = (b[1] + b[4]) / 2, cz = (b[2] + b[5]) / 2;
    const w = [0, 0, 0];
    const f = restForward(this, [cx, cy, cz], w);
    if (!f.ok) return crude;
    const B = this.boxBounds(crude, BTMP);
    const r = 0.5 * Math.hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]);
    const e = (B.du / B.smin) * r * (1 + 1e-12) + PAD * (1 + Math.abs(cx) + Math.abs(cy) + Math.abs(cz)) + this.Linv * f.res;
    const vx = w[0] - cx, vy = w[1] - cy, vz = w[2] - cz;
    return [
      Math.max(crude[0], b[0] + vx - e), Math.max(crude[1], b[1] + vy - e), Math.max(crude[2], b[2] + vz - e),
      Math.min(crude[3], b[3] + vx + e), Math.min(crude[4], b[4] + vy + e), Math.min(crude[5], b[5] + vz + e),
    ];
  }
}

const TMP = new Float64Array(3);
const BTMP: MapBounds = { du: 0, L: 1, smin: 1 };

/** M = identity (exact pass-through everywhere: warp(identity, t) evaluates bit for bit as t). */
export class IdentityMap extends RestMap {
  override readonly identity = true;
  readonly support = null;
  constructor(id = IDENTITY_MAP) { super(id, { id, type: 'identity' }); }
  apply(x: number, y: number, z: number, out: Float64Array | number[], o = 0): void {
    out[o] = x; out[o + 1] = y; out[o + 2] = z;
  }
  jacobian(x: number, y: number, z: number, P: Float64Array | number[], J: Float64Array | number[]): void {
    P[0] = x; P[1] = y; P[2] = z;
    J[0] = 1; J[1] = 0; J[2] = 0; J[3] = 0; J[4] = 1; J[5] = 0; J[6] = 0; J[7] = 0; J[8] = 1;
  }
  protected cellBounds(): MapBounds { return { ...IDENT_BOUNDS }; }
}

/** Parameters of the synthetic test map (see SyntheticMap). */
export interface SyntheticParams {
  /** Centre of the rigid block (rotation centre), its rigid radius and the end of its falloff (m). */
  c: V3; r0: number; r1: number;
  /** Translation (m) and rotation (unit axis, radians) of the rigid motion A(x) = R(x − c) + c + t. */
  t: V3; axis: V3; angle: number;
  /** Shear bump: centre, radius, gradient direction e, displacement direction d (⟂ e), strain g. */
  shear?: { c: V3; r: number; e: V3; d: V3; g: number } | null;
  /** Pyramid cells per axis (power of two; default 32: ≈ 30 ms to build, σ within ~15 % of the sampled sup). */
  n?: number;
}

/** A head-like default: the head block moved by ≈ 1.9 cm and nodded by 4°, a shear bump over the chest. */
export const SYNTHETIC_HEAD: SyntheticParams = {
  c: [0, 1.62, 0.02], r0: 0.09, r1: 0.3, t: [0.004, -0.015, -0.01], axis: [1, 0, 0], angle: (4 * Math.PI) / 180,
  shear: { c: [0, 1.3, 0.08], r: 0.12, e: [0, 1, 0], d: [0, 0, 1], g: 0.06 },
};

/** Quintic smoothstep S(s) = s³(10 − 15s + 6s²) and S'(s) = 30 s²(1 − s)² on [0, 1]. */
const step5 = (s: number): number => s * s * s * (10 + s * (-15 + 6 * s));
const dstep5 = (s: number): number => 30 * s * s * (1 - s) * (1 - s);
const ddstep5 = (s: number): number => 60 * s * (1 - s) * (1 - 2 * s);

/**
 * Synthetic rest map (tests, a head-like default):
 *
 *     M(x) = x + w(x)·a(x) + f(x)·d,   a(x) = (R − I)(x − c) + t,   w = 1 − S((|x − c| − r0) / (r1 − r0)),
 *     f(x) = g·ψ(|x − c₂|² / ρ²)·((x − c₂)·e),   ψ(q) = (1 − q)³ (q < 1)
 *
 * a rigid motion inside r0 faded out by a C2 quintic step until r1, plus a C2 shear bump; M(x) = x
 * exactly outside both balls. J_M = I + w(R − I) + a ⊗ ∇w + d ⊗ ∇f. Certified cell bounds, the better
 * of two (both by Weyl's inequality):
 *  - structural: with G = sup|∇w|·sup|a| + sup|∇f| over the cell, ‖(1 − w)I + wR‖ = 1 and
 *    σ_min((1 − w)I + wR) = √(1 − 2w(1 − w)(1 − cos θ)) (a normal matrix), so ‖J_M‖ ≤ 1 + G,
 *    σ_min ≥ that − G, ‖J_M − I‖ ≤ w·2 sin(θ/2) + G;
 *  - local: the singular values of J_M at the cell centre ± K·(half diagonal), K = a bound of the
 *    directional derivatives of J_M over the cell (from |∇w|, ‖∇²w‖, |a|, ‖∇²f‖).
 */
export class SyntheticMap extends RestMap {
  readonly support: Box;
  private readonly R: Float64Array;
  private readonly p: Required<Omit<SyntheticParams, 'shear' | 'n'>> & { shear: SyntheticParams['shear'] };
  private readonly rmi: number; // ‖R − I‖₂ = 2 sin(θ/2)
  private readonly tl: number;
  constructor(id: string, params: SyntheticParams) {
    super(id, { id, type: 'synthetic', params: JSON.parse(JSON.stringify(params)) as Record<string, unknown> });
    const P = params;
    if (!(P.r1 > P.r0 && P.r0 >= 0)) throw new Error(`rest map '${id}': need 0 ≤ r0 < r1`);
    const al = Math.hypot(P.axis[0], P.axis[1], P.axis[2]);
    if (!(al > 0)) throw new Error(`rest map '${id}': zero rotation axis`);
    const ax = P.axis[0] / al, ay = P.axis[1] / al, az = P.axis[2] / al;
    const co = Math.cos(P.angle), si = Math.sin(P.angle), C = 1 - co;
    // Rodrigues (row-major)
    this.R = Float64Array.of(
      co + ax * ax * C, ax * ay * C - az * si, ax * az * C + ay * si,
      ay * ax * C + az * si, co + ay * ay * C, ay * az * C - ax * si,
      az * ax * C - ay * si, az * ay * C + ax * si, co + az * az * C,
    );
    let shear = P.shear ?? null;
    if (shear) {
      const el = Math.hypot(...shear.e), dl = Math.hypot(...shear.d);
      if (!(el > 0 && dl > 0 && shear.r > 0)) throw new Error(`rest map '${id}': bad shear bump`);
      const e: V3 = [shear.e[0] / el, shear.e[1] / el, shear.e[2] / el], d: V3 = [shear.d[0] / dl, shear.d[1] / dl, shear.d[2] / dl];
      shear = { ...shear, e, d };
    }
    this.p = { c: P.c, r0: P.r0, r1: P.r1, t: P.t, axis: [ax, ay, az], angle: P.angle, shear };
    this.rmi = 2 * Math.abs(Math.sin(P.angle / 2));
    this.tl = Math.hypot(P.t[0], P.t[1], P.t[2]);
    const c = P.c, r1 = P.r1;
    let sup: Box = [c[0] - r1, c[1] - r1, c[2] - r1, c[0] + r1, c[1] + r1, c[2] + r1];
    if (shear) {
      const s = shear.c, r = shear.r;
      sup = [
        Math.min(sup[0], s[0] - r), Math.min(sup[1], s[1] - r), Math.min(sup[2], s[2] - r),
        Math.max(sup[3], s[0] + r), Math.max(sup[4], s[1] + r), Math.max(sup[5], s[2] + r),
      ];
    }
    this.support = sup;
    // sup |u|: the rigid part ≤ ‖R − I‖·r1 + |t|, the bump ≤ g·ρ·max q(1 − q²)³ (q = 1/√7: 0.23802…)
    const maxDisp = this.rmi * r1 + this.tl + (shear ? Math.abs(shear.g) * shear.r * 0.23803 : 0);
    this.finish(P.n ?? 32, maxDisp * (1 + 1e-9));
  }

  apply(x: number, y: number, z: number, out: Float64Array | number[], o = 0): void {
    const P = this.p, c = P.c;
    let X = x, Y = y, Z = z;
    const dx = x - c[0], dy = y - c[1], dz = z - c[2];
    const r2 = dx * dx + dy * dy + dz * dz;
    if (r2 < P.r1 * P.r1) {
      const r = Math.sqrt(r2);
      const w = r <= P.r0 ? 1 : 1 - step5((r - P.r0) / (P.r1 - P.r0));
      const R = this.R, t = P.t;
      X += w * (R[0] * dx + R[1] * dy + R[2] * dz - dx + t[0]);
      Y += w * (R[3] * dx + R[4] * dy + R[5] * dz - dy + t[1]);
      Z += w * (R[6] * dx + R[7] * dy + R[8] * dz - dz + t[2]);
    }
    const S = P.shear;
    if (S) {
      const ex = x - S.c[0], ey = y - S.c[1], ez = z - S.c[2];
      const q = (ex * ex + ey * ey + ez * ez) / (S.r * S.r);
      if (q < 1) {
        const m = 1 - q;
        const f = S.g * m * m * m * (ex * S.e[0] + ey * S.e[1] + ez * S.e[2]);
        X += f * S.d[0]; Y += f * S.d[1]; Z += f * S.d[2];
      }
    }
    out[o] = X; out[o + 1] = Y; out[o + 2] = Z;
  }

  jacobian(x: number, y: number, z: number, Pout: Float64Array | number[], J: Float64Array | number[]): void {
    const P = this.p, c = P.c;
    this.apply(x, y, z, Pout, 0);
    J[0] = 1; J[1] = 0; J[2] = 0; J[3] = 0; J[4] = 1; J[5] = 0; J[6] = 0; J[7] = 0; J[8] = 1;
    const dx = x - c[0], dy = y - c[1], dz = z - c[2];
    const r2 = dx * dx + dy * dy + dz * dz;
    if (r2 < P.r1 * P.r1) {
      const r = Math.sqrt(r2), R = this.R, t = P.t;
      const w = r <= P.r0 ? 1 : 1 - step5((r - P.r0) / (P.r1 - P.r0));
      // w(R − I)
      for (let i = 0; i < 9; i++) J[i] += w * (R[i] - (i % 4 === 0 ? 1 : 0));
      if (r > P.r0) {
        // a ⊗ ∇w, ∇w = Φ'(r)·(x − c)/r
        const dw = -dstep5((r - P.r0) / (P.r1 - P.r0)) / (P.r1 - P.r0) / r;
        const gx = dw * dx, gy = dw * dy, gz = dw * dz;
        const ax = R[0] * dx + R[1] * dy + R[2] * dz - dx + t[0];
        const ay = R[3] * dx + R[4] * dy + R[5] * dz - dy + t[1];
        const az = R[6] * dx + R[7] * dy + R[8] * dz - dz + t[2];
        J[0] += ax * gx; J[1] += ax * gy; J[2] += ax * gz;
        J[3] += ay * gx; J[4] += ay * gy; J[5] += ay * gz;
        J[6] += az * gx; J[7] += az * gy; J[8] += az * gz;
      }
    }
    const S = P.shear;
    if (S) {
      const ex = x - S.c[0], ey = y - S.c[1], ez = z - S.c[2];
      const q = (ex * ex + ey * ey + ez * ez) / (S.r * S.r);
      if (q < 1) {
        const m = 1 - q, h = ex * S.e[0] + ey * S.e[1] + ez * S.e[2];
        // ∇f = g·(−6 (1 − q)² h (x − c₂)/ρ² + (1 − q)³ e)
        const k = (-6 * m * m * h) / (S.r * S.r), m3 = m * m * m;
        const fx = S.g * (k * ex + m3 * S.e[0]), fy = S.g * (k * ey + m3 * S.e[1]), fz = S.g * (k * ez + m3 * S.e[2]);
        const d = S.d;
        J[0] += d[0] * fx; J[1] += d[0] * fy; J[2] += d[0] * fz;
        J[3] += d[1] * fx; J[4] += d[1] * fy; J[5] += d[1] * fz;
        J[6] += d[2] * fx; J[7] += d[2] * fy; J[8] += d[2] * fz;
      }
    }
  }

  protected cellBounds(b: Box): MapBounds {
    const P = this.p, c = P.c;
    // (1) structural bounds: G = sup|∇w|·sup|a| + sup|∇f|
    let G = 0, wlo = 0, whi = 0;
    // (2) the Jacobian's variation: K ≥ sup ‖D_v J‖ (|v| = 1) = 2‖R − I‖·|∇w| + |a|·‖∇²w‖ + ‖∇²f‖
    let K = 0;
    const [rlo, rhi] = distRange(b, c[0], c[1], c[2]);
    if (rlo < P.r1) {
      const W = P.r1 - P.r0;
      const phi = (r: number): number => (r <= P.r0 ? 1 : r >= P.r1 ? 0 : 1 - step5((r - P.r0) / W));
      whi = phi(rlo);
      wlo = phi(rhi);
      // sup |Φ'| over the falloff part of [rlo, rhi]: S' is unimodal on [0, 1] (peak at 1/2)
      const slo = Math.max(0, (rlo - P.r0) / W), shi = Math.min(1, (rhi - P.r0) / W);
      if (shi > 0 && slo < 1) {
        const dphi = dstep5(Math.min(shi, Math.max(slo, 0.5))) / W;
        const amax = this.rmi * Math.min(rhi, P.r1) + this.tl;
        G += dphi * amax;
        // ‖∇²w‖ = max(|Φ''|, |Φ'|/r) (a radial function); |S''| = |60 s(1 − s)(1 − 2s)| peaks at (3 ± √3)/6
        let d2 = Math.max(Math.abs(ddstep5(slo)), Math.abs(ddstep5(shi)));
        for (const q of S2CRIT) if (q > slo && q < shi) d2 = Math.max(d2, Math.abs(ddstep5(q)));
        const hw = Math.max(d2 / (W * W), dphi / Math.max(rlo, P.r0));
        K += 2 * this.rmi * dphi + amax * hw;
      }
    }
    const S = P.shear;
    if (S) {
      const [dlo, dhi] = distRange(b, S.c[0], S.c[1], S.c[2]);
      if (dlo < S.r) {
        // with Q = |x − c₂|²/ρ² ∈ [Qlo, Qhi]: |∇f| ≤ g·(6Q(1 − Q)² + (1 − Q)³) (the first unimodal, peak
        // Q = 1/3; the second decreasing); ‖∇²f‖ ≤ (g/ρ)·(24(1 − Q)Q^1.5 + 18(1 − Q)²√Q) (peaks 0.6, 0.2)
        const Qlo = (dlo / S.r) ** 2, Qhi = Math.min(1, (dhi / S.r) ** 2), g = Math.abs(S.g);
        const at = (q: number): number => Math.min(Qhi, Math.max(Qlo, q));
        const q1 = at(1 / 3), m1 = 1 - q1, ml = 1 - Qlo;
        G += g * (6 * q1 * m1 * m1 + ml * ml * ml);
        const q2 = at(0.6), q3 = at(0.2);
        K += (g / S.r) * (24 * (1 - q2) * q2 * Math.sqrt(q2) + 18 * (1 - q3) * (1 - q3) * Math.sqrt(q3));
      }
    }
    const ws = Math.min(whi, Math.max(wlo, 0.5));
    const mid = Math.sqrt(Math.max(0, 1 - 2 * ws * (1 - ws) * (1 - Math.cos(P.angle))));
    const g = G * (1 + 1e-12) + 1e-15;
    let du = whi * this.rmi + g, L = 1 + g, smin = mid - g;
    if (K > 0) {
      // the exact Jacobian at the cell centre ± K·(half diagonal) (Weyl); the better of the two bounds
      const cx = (b[0] + b[3]) / 2, cy = (b[1] + b[4]) / 2, cz = (b[2] + b[5]) / 2;
      const r = 0.5 * Math.hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]);
      const J = CJ, P3 = CP;
      this.jacobian(cx, cy, cz, P3, J);
      const [s0, s1] = svBounds(J);
      J[0] -= 1; J[4] -= 1; J[8] -= 1;
      const e = K * r * (1 + 1e-9) + 1e-12;
      const d1 = svBounds(J)[1];
      L = Math.min(L, s1 + e);
      smin = Math.max(smin, s0 - e);
      du = Math.min(du, d1 + e);
    }
    return { du, L: Math.max(1, L), smin: Math.min(1, smin) };
  }
}

const CJ = new Float64Array(9), CP = new Float64Array(3);

/**
 * Certified [lower bound of σ_min, upper bound of σ_max] of a 3×3 matrix: the eigenvalues of J·Jᵀ by
 * Jacobi (math.ts symEigen3: backward stable, it stops at off-diagonal ≤ 1e-15·‖diag‖) widened by
 * 1e-13·(1 + ‖J·Jᵀ‖_F) — far above their rounding — before the square roots.
 */
function svBounds(J: ArrayLike<number>): [number, number] {
  const A = [0, 0, 0, 0, 0, 0, 0, 0, 0] as M3;
  let F = 0;
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) {
      const v = J[i * 3] * J[j * 3] + J[i * 3 + 1] * J[j * 3 + 1] + J[i * 3 + 2] * J[j * 3 + 2];
      A[i * 3 + j] = v;
      F += v * v;
    }
  const { val } = symEigen3(A);
  const d = 1e-13 * (1 + Math.sqrt(F));
  const lo = Math.min(val[0], val[1], val[2]) - d, hi = Math.max(val[0], val[1], val[2]) + d;
  return [Math.sqrt(Math.max(0, lo)), Math.sqrt(Math.max(0, hi))];
}
/** Critical points of |S''| inside (0, 1). */
const S2CRIT = [(3 - Math.sqrt(3)) / 6, 0.5, (3 + Math.sqrt(3)) / 6];


// ───────────────────────── the fitted map ─────────────────────────

/**
 * The fitted body map (type 'fitted'; spec.buf = the uncompressed "HRM1" asset, see restMapFitted.ts): sparse
 * multi-level cubic B-splines (C2), double-precision evaluation, certified cell bounds baked in the asset (the
 * BoundPyramid uses them as its finest cells), a continuous local σ field (kmin). W = M⁻¹ is Newton on this same
 * M (restForward), seeded by the fixed point of the coarsest level alone.
 */
/**
 * Estimate mode of the warp value (0: off — the certified value). Not a bound: the sphere tracing, the culling
 * and the collisions keep the certified one. Inside the body the global σ = 1 / L (L ≈ 3: the hands, the face)
 * makes far walls look 2.6× nearer than they are (the stomach: 8.4 mm for 21.7 mm), and a size taken from the
 * free space (the video camera, tours/session.ts tourFreeView) shrinks with them; the local σ field only reaches
 * as far as its radii and the lower envelope over their balls. Measured along «Путь пищи» inside the body: the
 * child distance divided by k · ‖J_M(x)‖ with k = 1.1 stays at 0.62–0.97 of the ray-cast free distance.
 */
let WARP_ESTIMATE = 0;
const STRETCH_J = new Float64Array(9);
const STRETCH_P = new Float64Array(3);

/**
 * Run f with the warp values of the fitted maps estimated (see WARP_ESTIMATE): each also offers |c| / (k ·
 * max(1, ‖J_M(x)‖₂)) where that is larger than the certified value — never more than |c| (the two-sided form of
 * the evaluators' thresholds holds). Scalar queries only (evalD, evalBelow, evalInfo on this thread).
 */
export function withWarpEstimate<T>(k: number, f: () => T): T {
  const prev = WARP_ESTIMATE;
  WARP_ESTIMATE = k >= 1 ? k : 0;
  try {
    return f();
  } finally {
    WARP_ESTIMATE = prev;
  }
}

/**
 * Stretch mode of the warp value (withWarpStretch): the child's P value divided by the stretch of M at x alone,
 * c / max(1, σ_max(J_M(x))) (RestMap.stretchSmooth: interpolated over the finest spline spacing) — the
 * first-order S distance where the nearest surface lies along the most stretched direction, so at most the S
 * distance near the surface (curvature of M aside), and between σ·c and c (stretch ≤ L = 1 / σ).
 * Not a bound: the mesher's thickened roots over warps measure their walls with it (meshing/evalDist.ts,
 * XSub.rs), clamped by the certified growth.
 */
let WARP_STRETCH: { X: ArrayLike<number>; E: Map<string, ArrayLike<number>> } | null = null;
/** Lattice nodes cached per map by stretchSmooth (then the cache starts over): ~10 MB. */
const STRETCH_CACHE_MAX = 1 << 18;

/** WARP_STRETCH's batch path: the caller's stretches E[id][i] when X is its point array, else per point. */
function stretchBatch(
  m: RestMap, X: ArrayLike<number>, Y: ArrayLike<number>, Z: ArrayLike<number>, cnt: number,
  D: ArrayLike<number>, out: { [i: number]: number },
): void {
  const E = WARP_STRETCH!.X === X ? WARP_STRETCH!.E.get(m.id) : undefined;
  if (E) for (let i = 0; i < cnt; i++) out[i] = D[i] / E[i];
  else for (let i = 0; i < cnt; i++) out[i] = D[i] / m.stretchSmooth(X[i], Y[i], Z[i]);
}

/**
 * Run f with every warp value in the stretch mode (see WARP_STRETCH). E: per rest map id, the stretches
 * (RestMap.stretchAt) at the points of the array X, which batch queries on X itself then reuse.
 */
export function withWarpStretch<T>(X: ArrayLike<number>, E: Map<string, ArrayLike<number>>, f: () => T): T {
  const prev = WARP_STRETCH;
  WARP_STRETCH = { X, E };
  try {
    return f();
  } finally {
    WARP_STRETCH = prev;
  }
}

export class FittedMap extends RestMap {
  override readonly local: boolean = false;
  readonly support: Box;
  readonly data: FittedData;
  constructor(id: string, spec: RestMapSpec) {
    super(id, spec);
    if (!spec.buf) throw new Error(`rest map '${id}': type 'fitted' needs the asset bytes (spec.buf)`);
    const d = (this.data = decodeFitted(spec.buf));
    this.support = [...d.support] as Box;
    const n = d.boundsN;
    if (!(n >= 1 && (n & (n - 1)) === 0)) throw new Error(`rest map '${id}': bounds grid ${n} is not a power of two`);
    // the pyramid covers the inner (body) box; the rest of the support has one baked triple (boxBounds)
    this.pyr = new BoundPyramid(d.boundsBox, n, (b) => this.cellBounds(b));
    const t = this.pyr.top(), o = d.outer;
    const smin = Math.min(t.smin, o.smin);
    if (!(smin >= MIN_SMIN)) throw new Error(`rest map '${id}': not certifiably invertible (inf σ_min ≥ ${smin})`);
    this.L = Math.max(1, t.L, o.L);
    this.Linv = 1 / Math.min(1, smin);
    this.du = Math.max(t.du, o.du);
    this.maxDisp = d.maxDisp;
    if (d.levels.length) this.stretchCell = d.levels[d.levels.length - 1].h;
    if (FittedMap.localSigma && d.kmin.length) {
      this.ks = d.kmin.map((k) => slopeLimitedKmin(k, KS_DELTA));
      // slope of a term min(k·|c|, r): k·‖J_M‖·Lip(child) ≤ 1 plus |∇k|·|c| with |c| ≤ r / k (see KS_DELTA)
      let e = 0;
      for (const k of this.ks) e = Math.max(e, ksSlope(KS_DELTA) * (k.r / k.g));
      this.warpLip = 1 + e;
      this.local = true;
      this.hb = d.levels.map(hessianBricks);
    }
  }

  /**
   * The local σ field of the warp (plan R2, «distances 3× too small under a global σ»). For a level of the
   * asset's kmin pyramid (radius r: k_r(x) ≤ 1 / ‖J_M(y)‖ for every |y − x| ≤ r; here its slope-limited
   * lower envelope, slopeLimitedKmin) and x with S distance d to the warped surface:
   *   d ≤ r  ⇒  |c| ≤ d_P(M(x)) ≤ |M(x) − M(y*)| ≤ d / k_r(x)   (the segment to the nearest point stays in the ball)
   *   d > r  ⇒  r < d,
   * so min(k_r(x)·|c|, r) ≤ d either way; the value is the largest of these terms and σ·|c| (always valid), with
   * the sign of c. Lipschitz: per term k·‖J_M‖ ≤ 1 (x is in its own ball) plus |∇k|·|c| where the term is
   * below r (|c| < r / k): ≤ ksSlope(δ)·r / g, so warpLip = 1 + that (≈ 1.12).
   */
  override scale(x: number, y: number, z: number, c: number, s: number): number {
    if (WARP_STRETCH) return c / this.stretchSmooth(x, y, z);
    const ks = this.ks;
    const a = Math.abs(c);
    let best = s * a;
    if (ks) {
      for (let i = 0; i < ks.length; i++) {
        const K = ks[i];
        // a term is ≤ min(kmax·a, r): skip the lookup when it cannot win (exactly the same maximum)
        if (best >= K.r || best >= K.kmax * a) continue;
        const v = Math.min(ksAt(K, x, y, z) * a, K.r);
        if (v > best) best = v;
      }
    }
    // the estimate mode (withWarpEstimate): |c| shrunk by the stretch at x alone (≤ |c|: the two-sided form holds)
    if (WARP_ESTIMATE > 0 && best < a) {
      const v = a / (WARP_ESTIMATE * this.stretchAt(x, y, z));
      if (v > best) best = Math.min(v, a);
    }
    return c < 0 ? -best : best;
  }

  override scaleBatch(
    X: ArrayLike<number>, Y: ArrayLike<number>, Z: ArrayLike<number>, cnt: number,
    D: ArrayLike<number>, out: { [i: number]: number }, s: number,
  ): void {
    if (WARP_STRETCH) { stretchBatch(this, X, Y, Z, cnt, D, out); return; }
    for (let i = 0; i < cnt; i++) out[i] = this.scale(X[i], Y[i], Z[i], D[i], s);
  }

  /**
   * Per level: a bound of the Frobenius norm of the Hessian of u_l (∂J_ia/∂x_b) over every point whose spline
   * support lies in a brick or its 26 neighbours, by brick (nb grid; see hessianBricks).
   */
  hb: Float32Array[] | null = null;

  /** Bound of the Hessian (Frobenius over i, a, b of ∂²M_i/∂x_a∂x_b) over the ball of radius ≤ h_finest around x. */
  hessAt(x: number, y: number, z: number): number {
    const hb = this.hb!;
    let H = 0;
    const lv = this.data.levels;
    for (let l = 0; l < lv.length; l++) {
      const L = lv[l];
      const bi = (v: number, a: number): number => Math.min(L.nb[a] - 1, Math.max(0, Math.floor((v - L.o[a]) / L.h) >> 3)) | 0;
      H += hb[l][bi(x, 0) + L.nb[0] * (bi(y, 1) + L.nb[1] * bi(z, 2))];
    }
    return H;
  }

  /**
   * The bounds of RestMap.near: M on a box of radius r round c lies within |J(c)|·half + ½·H·r² of M(c), and
   * σ_max(J) changes by at most H per metre. A larger box is cut into parts of NEAR_PART first. H (the second
   * derivatives) and the stretch are MEASURED on a lattice of NEAR_CELL, filled on demand, with some to
   * spare: hessAt, the certified bound, is 10–100× the real curvature (median 4 / m, 99.9 % below 70 / m), and toP
   * and σ, certified over whole regions, make a 31 mm box 102 mm wide in the chest (32–41 mm in truth) and
   * ask for three times the margin — ten times the primitives.
   */
  override near(q: Box, M: number, out: Box): number {
    const sup = this.support;
    if (!this.local || !finiteBox(q)) return 0;
    const m = this.nearMemo;
    if (!(m[0] === q[0] && m[1] === q[1] && m[2] === q[2] && m[3] === q[3] && m[4] === q[4] && m[5] === q[5])) {
      for (let a = 0; a < 6; a++) m[a] = q[a];
      m[13] = -1;
      if (!overlaps(q, sup)) for (let a = 0; a < 6; a++) m[6 + a] = q[a];
      else this.nearBox(q, m);
    }
    for (let a = 0; a < 6; a++) out[a] = m[6 + a];
    if (m[13] !== M) { m[12] = this.nearStretch(q, M); m[13] = M; }
    return m[12];
  }

  /** The last box of near(): q, the P box, the stretch and its margin. */
  private readonly nearMemo = new Float64Array(14).fill(NaN);
  /** The lattice of near() in bricks of 8³ cells: per cell the largest stretch at its corners and the curvature between them. */
  private readonly nearBricks = new Map<number, { k: Float32Array; H: Float32Array }>();
  private nearLast: { key: number; b: { k: Float32Array; H: Float32Array } } | null = null;

  private nearBrick(bi: number, bj: number, bk: number): { k: Float32Array; H: Float32Array } {
    const key = bi + 1024 * (bj + 1024 * bk);
    if (this.nearLast?.key === key) return this.nearLast.b;
    let b = this.nearBricks.get(key);
    if (!b) {
      // J and the stretch at the 9³ corners
      const s = this.support, J = new Float32Array(9 * 729), st = new Float32Array(729), h = NEAR_CELL;
      for (let c = 0; c < 729; c++) {
        // (stretchAt leaves J_M of a new point in STRETCH_J)
        this.stretchMemo[0] = NaN;
        st[c] = this.stretchAt(s[0] + (bi * 8 + (c % 9)) * h, s[1] + (bj * 8 + (Math.floor(c / 9) % 9)) * h, s[2] + (bk * 8 + Math.floor(c / 81)) * h);
        J.set(STRETCH_J, 9 * c);
      }
      b = { k: new Float32Array(512), H: new Float32Array(512) };
      const diff = (c: number, d: number): number => { let v = 0; for (let a = 0; a < 9; a++) v += (J[9 * d + a] - J[9 * c + a]) ** 2; return v; };
      for (let e = 0; e < 512; e++) {
        const c = (e & 7) + 9 * (((e >> 3) & 7) + 9 * (e >> 6));
        let k = 0, h2 = 0;
        for (let v = 0; v < 8; v++) {
          const d = c + (v & 1) + 9 * ((v >> 1) & 1) + 81 * (v >> 2);
          if (st[d] > k) k = st[d];
        }
        // (the edges of the cell, the steepest per axis)
        for (let a = 0, step = 1; a < 3; a++, step *= 9) {
          let m = 0;
          for (let v = 0; v < 4; v++) {
            const d = c + (a === 0 ? 9 * (v & 1) + 81 * (v >> 1) : a === 1 ? (v & 1) + 81 * (v >> 1) : (v & 1) + 9 * (v >> 1));
            m = Math.max(m, diff(d, d + step));
          }
          h2 += m;
        }
        b.H[e] = (NEAR_SAFE * Math.sqrt(h2)) / h;
        b.k[e] = Math.min(this.L, NEAR_STRETCH * k);
      }
      this.nearBricks.set(key, b);
    }
    this.nearLast = { key, b };
    return b;
  }

  private nearBox(q: Box, m: Float64Array): void {
    const part = Math.max(NEAR_PART, Math.max(q[3] - q[0], q[4] - q[1], q[5] - q[2]) / NEAR_PARTS);
    const cut = (a: number): number => Math.max(1, Math.ceil((q[a + 3] - q[a]) / part - 1e-9));
    const nx = cut(0), ny = cut(1), nz = cut(2), c = this.toP(q);
    const hx = (q[3] - q[0]) / (2 * nx), hy = (q[4] - q[1]) / (2 * ny), hz = (q[5] - q[2]) / (2 * nz), r2 = hx * hx + hy * hy + hz * hz;
    const P = STRETCH_P, J = STRETCH_J, sup = this.support;
    const cell = (v: number, a: number): number => Math.max(0, Math.floor((Math.min(v, sup[a + 3]) - sup[a]) / NEAR_CELL));
    m[6] = m[7] = m[8] = Infinity; m[9] = m[10] = m[11] = -Infinity;
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const x = q[0] + (2 * i + 1) * hx, y = q[1] + (2 * j + 1) * hy, z = q[2] + (2 * k + 1) * hz;
      const ci = cell(x, 0), cj = cell(y, 1), ck = cell(z, 2);
      const e = 0.5 * this.nearBrick(ci >> 3, cj >> 3, ck >> 3).H[(ci & 7) + 8 * ((cj & 7) + 8 * (ck & 7))] * r2 + 1e-9;
      this.jacobian(x, y, z, P, J);
      for (let a = 0; a < 3; a++) {
        const w = Math.abs(J[3 * a]) * hx + Math.abs(J[3 * a + 1]) * hy + Math.abs(J[3 * a + 2]) * hz + e;
        if (P[a] - w < m[6 + a]) m[6 + a] = P[a] - w;
        if (P[a] + w > m[9 + a]) m[9 + a] = P[a] + w;
      }
    }
    // (the certified box holds M(q) too)
    for (let a = 0; a < 3; a++) { m[6 + a] = Math.max(m[6 + a], c[a]); m[9 + a] = Math.min(m[9 + a], c[a + 3]); }
  }

  private nearStretch(q: Box, M: number): number {
    const s = this.support, h = NEAR_CELL;
    // a region this large needs no lattice of its own (its blocks fill what they touch)
    if (Math.max(q[3] - q[0], q[4] - q[1], q[5] - q[2]) + 2 * M > NEAR_REACH) return this.L;
    // the cells of q ⊕ M (outside the support M is the identity: 1)
    const lo = (a: number): number => Math.floor((Math.max(q[a] - M, s[a]) - s[a]) / h);
    const hi = (a: number): number => Math.floor((Math.min(q[a + 3] + M, s[a + 3]) - s[a]) / h);
    const i0 = lo(0), i1 = hi(0), j0 = lo(1), j1 = hi(1), k0 = lo(2), k1 = hi(2);
    let best = 1;
    for (let bk = k0 >> 3; bk <= k1 >> 3; bk++) for (let bj = j0 >> 3; bj <= j1 >> 3; bj++) for (let bi = i0 >> 3; bi <= i1 >> 3; bi++) {
      const v = this.nearBrick(bi, bj, bk).k;
      const x0 = Math.max(i0, bi * 8), x1 = Math.min(i1, bi * 8 + 7);
      for (let k = Math.max(k0, bk * 8); k <= Math.min(k1, bk * 8 + 7); k++) for (let j = Math.max(j0, bj * 8); j <= Math.min(j1, bj * 8 + 7); j++) {
        const row = 8 * ((j & 7) + 8 * (k & 7));
        for (let i = x0; i <= x1; i++) { const w = v[row + (i & 7)]; if (w > best) best = w; }
      }
    }
    return best;
  }

  /** Slope-limited kmin levels of the local σ field (null: σ only). */
  ks: KsLevel[] | null = null;
  /** Use the local σ field (tests may switch it off before registering a map to compare). */
  static localSigma = true;

  override boxBounds(q: Box, out: MapBounds = { du: 0, L: 1, smin: 1 }): MapBounds {
    const sup = this.support, ib = this.data.boundsBox;
    out.du = 0; out.L = 1; out.smin = 1;
    if (!overlaps(q, sup)) return out;
    if (overlaps(q, ib)) this.pyr!.query(q, out);
    // a part of q outside the inner box (inside the support): the outer triple
    if (q[0] < ib[0] || q[1] < ib[1] || q[2] < ib[2] || q[3] > ib[3] || q[4] > ib[4] || q[5] > ib[5]) {
      const o = this.data.outer;
      out.du = Math.max(out.du, o.du); out.L = Math.max(out.L, o.L); out.smin = Math.min(out.smin, o.smin);
    }
    out.L = Math.max(1, out.L); out.smin = Math.min(1, out.smin);
    return out;
  }

  apply(x: number, y: number, z: number, out: Float64Array | number[], o = 0): void {
    fittedApply(this.data, x, y, z, out, o);
  }

  jacobian(x: number, y: number, z: number, P: Float64Array | number[], J: Float64Array | number[]): void {
    fittedJacobian(this.data, x, y, z, P, J);
  }

  protected cellBounds(b: Box): MapBounds {
    const d = this.data;
    const c = boundsCell(d, (b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2);
    return { du: d.bDu[c], L: Math.max(1, d.bL[c]), smin: Math.min(1, d.bSmin[c]) };
  }

  /**
   * Continuous lower bound of 1 / σ_max(J_M) over the ball of radius r around x (the asset's kmin pyramid; 1 / L
   * beyond its largest radius): a local σ for the warp's lower bound where the nearest surface lies within r.
   */
  kmin(x: number, y: number, z: number, r = 0): number {
    return Math.min(1, fittedKmin(this.data, x, y, z, r, this.L));
  }

  override seedForward(px: number, py: number, pz: number, out: Float64Array | number[]): boolean {
    const s = this.support!;
    if (px < s[0] || px > s[3] || py < s[1] || py > s[4] || pz < s[2] || pz > s[5]) return false;
    // fixed point of the coarse level: x ← p − u0(x) (a contraction: the 32 mm level is gentle)
    let x = px, y = py, z = pz;
    const u = SEED;
    for (let k = 0; k < 8; k++) {
      fittedCoarse(this.data, x, y, z, u);
      x = px - u[0]; y = py - u[1]; z = pz - u[2];
    }
    out[0] = x; out[1] = y; out[2] = z;
    return true;
  }
}

/** near(): edge of the parts a box is cut into (m) and their largest number per axis, the spacing of the lattice, the factors on the measured curvature and stretch, the widest region whose stretch is looked up. */
const NEAR_PART = 0.008, NEAR_PARTS = 8, NEAR_CELL = 0.012, NEAR_SAFE = 1.5, NEAR_STRETCH = 1.1, NEAR_REACH = 0.24;

const SEED = new Float64Array(3);

// ───────────────────────── the local σ field ─────────────────────────

/** A kmin level of the warp's local σ field: node values k ∈ (0, 1] (trilinear; clamped onto the grid outside). */
export interface KsLevel {
  readonly g: number;
  readonly r: number;
  readonly o: V3;
  readonly n: V3;
  readonly v: Float32Array;
  /** Largest node value. */
  readonly kmax: number;
}

/**
 * Largest log step between neighbouring nodes of the slope-limited kmin (ratio e^δ). The trilinear field then
 * has |∇k| / k ≤ √3·(e^δ − 1)·e^{2δ} / g (an edge's two ends differ by ≤ e^δ, every corner of the cell is within
 * e^{2δ} of the cell's smallest one along an edge path, and k ≥ that smallest corner), so a term min(k·|c|, r)
 * gains ≤ that · r of slope: δ = 0.06 → +0.121.
 */
const KS_DELTA = 0.06;
function ksSlope(delta: number): number {
  return Math.sqrt(3) * Math.expm1(delta) * Math.exp(2 * delta);
}

/**
 * The lower envelope of a kmin level with neighbouring nodes within a ratio of e^δ (an exact 6-neighbour chamfer in
 * log space, which only lowers values: still a valid lower bound). Outside the node grid the field is extended by
 * clamping the point onto the grid (ksAt): continuous, no steeper, and ≤ the asset's `out` there because every
 * boundary node is ≤ `out` (the asset's boundary nodes equal it; the envelope only lowers them).
 */
export function slopeLimitedKmin(K: KminLevel, delta: number): KsLevel {
  const [nx, ny, nz] = K.n, sy = nx, sz = nx * ny, N = nx * ny * nz;
  const L = new Float64Array(N);
  const lout = Math.log(Math.max(K.out, 1 / 255));
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const p = i + sy * j + sz * k;
    let v = Math.log(Math.max(K.v[p], 1) / 255);
    if (i === 0 || j === 0 || k === 0 || i === nx - 1 || j === ny - 1 || k === nz - 1) v = Math.min(v, lout);
    L[p] = v;
  }
  // forward and backward raster passes: the exact envelope for the axis-step metric (one round suffices; the
  // second only confirms)
  for (let round = 0; round < 2; round++) {
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const p = i + sy * j + sz * k;
      let v = L[p];
      if (i > 0) v = Math.min(v, L[p - 1] + delta);
      if (j > 0) v = Math.min(v, L[p - sy] + delta);
      if (k > 0) v = Math.min(v, L[p - sz] + delta);
      L[p] = v;
    }
    for (let k = nz - 1; k >= 0; k--) for (let j = ny - 1; j >= 0; j--) for (let i = nx - 1; i >= 0; i--) {
      const p = i + sy * j + sz * k;
      let v = L[p];
      if (i < nx - 1) v = Math.min(v, L[p + 1] + delta);
      if (j < ny - 1) v = Math.min(v, L[p + sy] + delta);
      if (k < nz - 1) v = Math.min(v, L[p + sz] + delta);
      L[p] = v;
    }
  }
  const v = new Float32Array(N);
  let kmax = 0;
  // float32 rounded downwards (the values stay lower bounds)
  for (let i = 0; i < N; i++) {
    const e = Math.min(1, Math.exp(L[i]));
    let f = Math.fround(e);
    if (f > e) f = Math.fround(e * (1 - 2 ** -23));
    v[i] = f;
    if (f > kmax) kmax = f;
  }
  return { g: K.g, r: K.r, o: K.o, n: K.n, v, kmax };
}

/**
 * Hessian bound of one spline level by brick: u'' is a spline of second differences of the coefficients with
 * non-negative weights summing to 1 (cubic → linear / quadratic B-splines), so |∂²u_i/∂x_a∂x_b| ≤ (q/h²)·max|Δ_aΔ_b Q_i|
 * over the stencils near the point. Each stored brick takes the stencils centred within one coefficient of it
 * (stencils centred in an empty brick touch stored coefficients only there); the result is dilated over the 26
 * neighbouring bricks, which covers every stencil a point's support (± a ball of radius ≤ h) reaches.
 * Value: √(Σ_iab H_iab²) (≥ the Lipschitz constant of J_u in the Frobenius norm).
 */
function hessianBricks(L: FittedLevel): Float32Array {
  const [nx, ny, nz] = L.n, [bx, by, bz] = L.nb, coef = L.coef, table = L.table;
  const raw = new Float32Array(bx * by * bz);
  const Q = (i: number, j: number, k: number, c: number): number => {
    if (i < 0 || j < 0 || k < 0 || i >= nx || j >= ny || k >= nz) return 0;
    const slot = table[(i >> 3) + bx * ((j >> 3) + by * (k >> 3))];
    return slot < 0 ? 0 : coef[slot * 1536 + c * 512 + (i & 7) + 8 * ((j & 7) + 8 * (k & 7))];
  };
  const H = new Float64Array(27);
  const sc = L.q / (L.h * L.h);
  for (let b = 0; b < table.length; b++) {
    if (table[b] < 0) continue;
    const ib = b % bx, jb = Math.floor(b / bx) % by, kb = Math.floor(b / (bx * by));
    H.fill(0);
    for (let k = kb * 8 - 1; k <= kb * 8 + 8; k++) for (let j = jb * 8 - 1; j <= jb * 8 + 8; j++) for (let i = ib * 8 - 1; i <= ib * 8 + 8; i++) {
      for (let c = 0; c < 3; c++) {
        const q0 = Q(i, j, k, c);
        const qx = Q(i + 1, j, k, c), qy = Q(i, j + 1, k, c), qz = Q(i, j, k + 1, c);
        const xx = Math.abs(qx - 2 * q0 + Q(i - 1, j, k, c));
        const yy = Math.abs(qy - 2 * q0 + Q(i, j - 1, k, c));
        const zz = Math.abs(qz - 2 * q0 + Q(i, j, k - 1, c));
        const xy = Math.abs(Q(i + 1, j + 1, k, c) - qx - qy + q0);
        const xz = Math.abs(Q(i + 1, j, k + 1, c) - qx - qz + q0);
        const yz = Math.abs(Q(i, j + 1, k + 1, c) - qy - qz + q0);
        const o = 9 * c;
        if (xx > H[o]) H[o] = xx;
        if (yy > H[o + 4]) H[o + 4] = yy;
        if (zz > H[o + 8]) H[o + 8] = zz;
        if (xy > H[o + 1]) H[o + 1] = H[o + 3] = xy;
        if (xz > H[o + 2]) H[o + 2] = H[o + 6] = xz;
        if (yz > H[o + 5]) H[o + 5] = H[o + 7] = yz;
      }
    }
    let f = 0;
    for (let t = 0; t < 27; t++) f += H[t] * H[t];
    raw[b] = Math.sqrt(f) * sc * (1 + 1e-6);
  }
  const out = new Float32Array(raw.length);
  for (let kb = 0; kb < bz; kb++) for (let jb = 0; jb < by; jb++) for (let ib = 0; ib < bx; ib++) {
    let m = 0;
    for (let c = -1; c <= 1; c++) for (let b2 = -1; b2 <= 1; b2++) for (let a = -1; a <= 1; a++) {
      const i = ib + a, j = jb + b2, k = kb + c;
      if (i < 0 || j < 0 || k < 0 || i >= bx || j >= by || k >= bz) continue;
      m = Math.max(m, raw[i + bx * (j + by * k)]);
    }
    out[ib + bx * (jb + by * kb)] = m;
  }
  return out;
}

/** The slope-limited field at x (trilinear over the nodes, clamped onto the node grid outside it). */
function ksAt(K: KsLevel, x: number, y: number, z: number): number {
  const nx = K.n[0], ny = K.n[1], nz = K.n[2];
  // clamped onto the node grid (NaN-safe: a NaN coordinate gives the grid's corner)
  const fx = Math.min(nx - 1, Math.max(0, (x - K.o[0]) / K.g) || 0);
  const fy = Math.min(ny - 1, Math.max(0, (y - K.o[1]) / K.g) || 0);
  const fz = Math.min(nz - 1, Math.max(0, (z - K.o[2]) / K.g) || 0);
  const i = Math.min(nx - 2, Math.floor(fx)), j = Math.min(ny - 2, Math.floor(fy)), k = Math.min(nz - 2, Math.floor(fz));
  const tx = fx - i, ty = fy - j, tz = fz - k;
  const v = K.v, sy = nx, sz = nx * ny;
  const b = i + sy * j + sz * k;
  const c00 = v[b] + (v[b + 1] - v[b]) * tx, c10 = v[b + sy] + (v[b + sy + 1] - v[b + sy]) * tx;
  const c01 = v[b + sz] + (v[b + sz + 1] - v[b + sz]) * tx, c11 = v[b + sz + sy] + (v[b + sz + sy + 1] - v[b + sz + sy]) * tx;
  const c0 = c00 + (c10 - c00) * ty, c1 = c01 + (c11 - c01) * ty;
  return c0 + (c1 - c0) * tz;
}

// ───────────────────────── inversion ─────────────────────────

export interface ForwardResult {
  /** Converged: |M(x) − p| ≤ tol. */
  ok: boolean;
  /** Final residual |M(x) − p| (m). */
  res: number;
  /** Newton iterations. */
  it: number;
}

export interface ForwardOptions {
  /** Initial guess, or a coarse table of W. */
  seed?: ArrayLike<number> | SeedTable;
  /** Residual tolerance (m, default 1e-13; iterations go on while they still improve). */
  tol?: number;
  maxIter?: number;
}

/**
 * W(p) = M⁻¹(p) by damped Newton in double precision → out. Outside the support W(p) = p exactly.
 * Seed: the table / guess given, else three fixed-point steps x ← p − u(x).
 */
export function restForward(map: RestMap, p: ArrayLike<number>, out: Float64Array | number[] = [0, 0, 0], opts: ForwardOptions = {}): ForwardResult {
  const px = p[0], py = p[1], pz = p[2];
  const sup = map.support;
  if (map.identity || !sup || px < sup[0] || px > sup[3] || py < sup[1] || py > sup[4] || pz < sup[2] || pz > sup[5]) {
    out[0] = px; out[1] = py; out[2] = pz;
    return { ok: true, res: 0, it: 0 };
  }
  const tol = opts.tol ?? 1e-13, maxIter = opts.maxIter ?? 60;
  const M = new Float64Array(3), J = new Float64Array(9), Ji = new Float64Array(9);
  let x = px, y = py, z = pz;
  const s = opts.seed;
  if (s instanceof SeedTable) {
    s.seed(px, py, pz, M);
    x = M[0]; y = M[1]; z = M[2];
  } else if (s) {
    x = s[0]; y = s[1]; z = s[2];
  } else if (map.seedForward(px, py, pz, M)) {
    x = M[0]; y = M[1]; z = M[2];
  } else {
    for (let k = 0; k < 3; k++) {
      map.apply(x, y, z, M, 0);
      x = px - (M[0] - x); y = py - (M[1] - y); z = pz - (M[2] - z);
    }
  }
  map.apply(x, y, z, M, 0);
  let res = Math.hypot(M[0] - px, M[1] - py, M[2] - pz);
  let rx = M[0] - px, ry = M[1] - py, rz = M[2] - pz;
  // Newton with backtracking (the step is halved until the residual decreases); once within tol, up
  // to two more steps polish the last bits; no decrease at all: converged to rounding (or stuck)
  let it = 0, polish = 0;
  while (it < maxIter && res > 0) {
    if (res <= tol) { if (polish >= 2) break; polish++; }
    map.jacobian(x, y, z, M, J);
    if (!inv3(J, Ji)) break;
    const sx = Ji[0] * rx + Ji[1] * ry + Ji[2] * rz;
    const sy = Ji[3] * rx + Ji[4] * ry + Ji[5] * rz;
    const sz = Ji[6] * rx + Ji[7] * ry + Ji[8] * rz;
    let lam = 1, accepted = false;
    for (let b = 0; b < 30; b++) {
      const nx = x - lam * sx, ny = y - lam * sy, nz = z - lam * sz;
      map.apply(nx, ny, nz, M, 0);
      const nres = Math.hypot(M[0] - px, M[1] - py, M[2] - pz);
      if (nres < res) {
        x = nx; y = ny; z = nz; res = nres;
        rx = M[0] - px; ry = M[1] - py; rz = M[2] - pz;
        accepted = true;
        break;
      }
      lam *= 0.5;
    }
    it++;
    if (!accepted) break;
  }
  out[0] = x; out[1] = y; out[2] = z;
  return { ok: res <= tol, res, it };
}

/**
 * Coarse table of W over a map's support (n + 1 nodes per axis; the displacement W(p) − p stored and
 * interpolated trilinearly): a Newton seed within a fraction of the node spacing.
 */
export class SeedTable {
  readonly n: number;
  private readonly box: Box;
  private readonly v: Float64Array;
  constructor(readonly map: RestMap, n = 16) {
    this.n = n;
    const B = map.support ?? [0, 0, 0, 0, 0, 0];
    this.box = B;
    const m = n + 1;
    this.v = new Float64Array(3 * m * m * m);
    const w = [0, 0, 0];
    for (let k = 0, q = 0; k < m; k++)
      for (let j = 0; j < m; j++)
        for (let i = 0; i < m; i++, q += 3) {
          const p = [B[0] + ((B[3] - B[0]) * i) / n, B[1] + ((B[4] - B[1]) * j) / n, B[2] + ((B[5] - B[2]) * k) / n];
          restForward(map, p, w);
          this.v[q] = w[0] - p[0]; this.v[q + 1] = w[1] - p[1]; this.v[q + 2] = w[2] - p[2];
        }
  }

  /** Seed for W(p) → out. */
  seed(x: number, y: number, z: number, out: Float64Array | number[]): void {
    const B = this.box, n = this.n, m = n + 1;
    const f = (v: number, a: number): [number, number] => {
      const u = Math.min(n, Math.max(0, ((v - B[a]) / (B[a + 3] - B[a])) * n));
      const i = Math.min(n - 1, Math.floor(u));
      return [i, u - i];
    };
    const [i, fx] = f(x, 0), [j, fy] = f(y, 1), [k, fz] = f(z, 2);
    for (let a = 0; a < 3; a++) {
      const at = (di: number, dj: number, dk: number): number => this.v[3 * ((i + di) + m * ((j + dj) + m * (k + dk))) + a];
      const x0 = at(0, 0, 0) + (at(1, 0, 0) - at(0, 0, 0)) * fx, x1 = at(0, 1, 0) + (at(1, 1, 0) - at(0, 1, 0)) * fx;
      const x2 = at(0, 0, 1) + (at(1, 0, 1) - at(0, 0, 1)) * fx, x3 = at(0, 1, 1) + (at(1, 1, 1) - at(0, 1, 1)) * fx;
      const y0 = x0 + (x1 - x0) * fy, y1 = x2 + (x3 - x2) * fy;
      out[a] = (a === 0 ? x : a === 1 ? y : z) + y0 + (y1 - y0) * fz;
    }
  }
}

// ───────────────────────── the store ─────────────────────────

/** Id of the built-in identity map (registered in every thread). */
export const IDENTITY_MAP = 'identity';

type Factory = (spec: RestMapSpec) => RestMap;
const types = new Map<string, Factory>([
  ['identity', (s) => new IdentityMap(s.id)],
  ['synthetic', (s) => new SyntheticMap(s.id, s.params as unknown as SyntheticParams)],
  ['fitted', (s) => new FittedMap(s.id, s)],
]);

/** Register a rest-map implementation (e.g. the P0 fitted map) under its spec type. */
export function registerRestMapType(type: string, factory: Factory): void {
  types.set(type, factory);
}

const store = new Map<string, RestMap>([[IDENTITY_MAP, new IdentityMap()]]);

function sameSpec(a: RestMapSpec, b: RestMapSpec): boolean {
  if (a.type !== b.type || JSON.stringify(a.params ?? null) !== JSON.stringify(b.params ?? null)) return false;
  if (!a.buf !== !b.buf) return false;
  if (a.buf && b.buf) {
    if (a.buf.byteLength !== b.buf.byteLength) return false;
    const x = new Uint8Array(a.buf), y = new Uint8Array(b.buf);
    for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) return false;
  }
  return true;
}

/**
 * Register a rest map in this thread's store (from its spec, or an instance). The same spec again is
 * a no-op; a different one under a registered id throws (compiled trees cache the map they resolved).
 */
export function registerRestMap(m: RestMapSpec | RestMap): RestMap {
  const spec = m instanceof RestMap ? m.spec : m;
  const old = store.get(spec.id);
  if (old) {
    if (sameSpec(old.spec, spec)) return old;
    throw new Error(`rest map '${spec.id}' is already registered with a different definition`);
  }
  let r: RestMap;
  if (m instanceof RestMap) r = m;
  else {
    const f = types.get(spec.type);
    if (!f) throw new Error(`rest map '${spec.id}': unknown type '${spec.type}'`);
    r = f(spec);
  }
  store.set(spec.id, r);
  return r;
}

/** The registered rest map `id` (throws when this thread has not got it). */
export function getRestMap(id: string): RestMap {
  const m = store.get(id);
  if (!m) throw new Error(`rest map '${id}' is not registered in this thread: register it first (sdf/restMap.ts registerRestMap) or pass restMapSpecs() to the worker`);
  return m;
}

export function hasRestMap(id: string): boolean {
  return store.has(id);
}

/** Forget a rest map (tests; the built-in identity stays). Trees compiled against it keep their cached map. */
export function unregisterRestMap(id: string): boolean {
  return id !== IDENTITY_MAP && store.delete(id);
}

/** The registered rest maps (all but the built-in identity, or those named) as worker init payload. */
export function restMapSpecs(ids?: Iterable<string>): RestMapSpec[] {
  const out: RestMapSpec[] = [];
  for (const id of ids ?? store.keys()) if (id !== IDENTITY_MAP) out.push(getRestMap(id).spec);
  return out;
}

/** Register the rest maps of a worker init message (idempotent: in-thread fallbacks reuse the store). */
export function registerRestMapSpecs(list: readonly RestMapSpec[] | null | undefined): void {
  if (list) for (const s of list) registerRestMap(s);
}

// ───────────────────────── compiled warp nodes ─────────────────────────

/** The rest map of a compiled warp node (resolved by id once, then cached non-enumerably). */
export function warpMapOf(o: CWarpFields): RestMap {
  const c = o.wm as RestMap | undefined;
  if (c) return c;
  const m = getRestMap(o.map);
  Object.defineProperty(o, 'wm', { value: m, writable: true, configurable: true, enumerable: false });
  return m;
}

/** A compiled warp node of map `m` around the compiled P-space subtree `ch`. */
export function makeWarp(ch: CNode, m: RestMap): CWarpFields {
  const o: CWarpFields = { op: 'warp', ch, map: m.id, s: 1 / m.L, Li: m.Linv, bb: m.toS(ch.bb) };
  Object.defineProperty(o, 'wm', { value: m, writable: true, configurable: true, enumerable: false });
  return o;
}

/**
 * Child threshold for "σ·child ≥ T" (atLeast): the smallest t with fl(σ·t) ≥ T for t ≥ that — child
 * values ≥ t then give warp values ≥ T after rounding (σ = 1: t = T exactly).
 */
export function warpThreshold(T: number, s: number): number {
  if (s === 1 || !Number.isFinite(T)) return T;
  let t = T / s;
  for (let i = 0; i < 4 && s * t < T; i++) t += Math.abs(t) * 2.3e-16 + 5e-324;
  return t;
}

/**
 * Child threshold for "warp value ≥ T" of map m (σ the node's factor): warpThreshold for T > 0; a map with a
 * local σ field (value ∈ [c, σ·c] for c < 0) needs child ≥ T for T ≤ 0.
 */
export function warpAtLeast(m: RestMap, T: number, s: number): number {
  return m.local && T <= 0 ? T : warpThreshold(T, s);
}

/** Interval of the warp value from an interval [lo, hi] of its child (σ the node's factor). */
export function warpInterval(m: RestMap, lo: number, hi: number, s: number): [number, number] {
  if (!m.local) return [s * lo, s * hi];
  return [lo >= 0 ? s * lo : lo, hi <= 0 ? s * hi : hi];
}

/** Largest warpLip of the rest maps a compiled tree's warp nodes use (1 without warps). */
export function treeWarpLipschitz(root: CNode): number {
  let r = WLIP.get(root);
  if (r !== undefined) return r;
  r = 1;
  for (const id of restMapIdsOf(root)) if (hasRestMap(id)) r = Math.max(r, getRestMap(id).warpLip);
  WLIP.set(root, r);
  return r;
}
const WLIP = new WeakMap<object, number>();

/** Ids of the rest maps the warp nodes of compiled trees use (shared subtrees visited once). */
export function restMapIdsOf(...roots: (CNode | null | undefined)[]): Set<string> {
  const out = new Set<string>();
  const seen = new Set<object>();
  const stack: object[] = roots.filter((r): r is CNode => !!r);
  while (stack.length) {
    const n = stack.pop()!;
    if (seen.has(n)) continue;
    seen.add(n);
    const o = n as Record<string, unknown>;
    if (o.op === 'warp' && typeof o.map === 'string') out.add(o.map);
    for (const k of ['ch', 'a', 'b', 'h']) {
      const c = o[k];
      if (Array.isArray(c)) { for (const x of c) if (x && typeof x === 'object') stack.push(x); }
      else if (c && typeof c === 'object') stack.push(c);
    }
  }
  return out;
}

// ───────────────────────── fibres ─────────────────────────

const FJ = new Float64Array(9), FJi = new Float64Array(9), FP = new Float64Array(3), FD = new Float64Array(3);

/**
 * Fibre direction of the P-space record `f` at the S point x with S normal n, through the map:
 * p = M(x), n_P ∝ J_M⁻ᵀ·n, d_P = fiberAt(f, p, n_P), d_S ∝ J_M⁻¹·d_P (unit) → out. False where the
 * record is undefined (a fan's apex, a ring's axis) or J_M is singular.
 */
export function warpFiberAt(
  map: RestMap, f: CFiber, x: number, y: number, z: number, nx: number, ny: number, nz: number, out: Float64Array | number[],
): boolean {
  if (map.identity) return fiberAt(f, x, y, z, nx, ny, nz, out);
  map.jacobian(x, y, z, FP, FJ);
  if (!inv3(FJ, FJi)) return false;
  const Ji = FJi;
  // n_P = J⁻ᵀ n (the gradient of ch∘M is Jᵀ∇ch)
  let qx = Ji[0] * nx + Ji[3] * ny + Ji[6] * nz, qy = Ji[1] * nx + Ji[4] * ny + Ji[7] * nz, qz = Ji[2] * nx + Ji[5] * ny + Ji[8] * nz;
  const ql = Math.hypot(qx, qy, qz);
  if (ql > 0) { qx /= ql; qy /= ql; qz /= ql; }
  if (!fiberAt(f, FP[0], FP[1], FP[2], qx, qy, qz, FD)) return false;
  const dx = Ji[0] * FD[0] + Ji[1] * FD[1] + Ji[2] * FD[2];
  const dy = Ji[3] * FD[0] + Ji[4] * FD[1] + Ji[5] * FD[2];
  const dz = Ji[6] * FD[0] + Ji[7] * FD[1] + Ji[8] * FD[2];
  const l = Math.hypot(dx, dy, dz);
  if (!(l > 1e-12)) return false;
  out[0] = dx / l; out[1] = dy / l; out[2] = dz / l;
  return true;
}
