/**
 * Nostril fillets of the scan hull's field (tools/grid/bakeScan.ts --fillet).
 *
 * At run time (scan mode) the body layer is the scanned hull minus the warped atlas lumens (anatomy/registry.ts
 * layerNodeS: a hard subtraction). The atlas nasal vestibule, carried into S by the rest map, does not follow the
 * scan's own naris tube: it leaves the hull through the tube wall and through the underside of the ala, so the
 * hull and the lumen meet in sharp creases there. The chunk mesher (surface nets) draws such a crease as a
 * serrated edge — the jagged collar against the ala seen from the «Вход в нос» stop.
 *
 * The bake rounds those creases: near the nostrils the baked field is
 *
 *   F = smax(d, −ℓ′, k),   ℓ′ = max(ℓ, |x − c| − R, −(d + δ))
 *
 * with d the hull's exact distance, ℓ the warped airway lumen (the run-time tree, the same rest map), c the naris
 * centres and smax the evaluator's polynomial smooth maximum (sdf/evalScalar.ts): a fillet of radius ≈ 0.6·k
 * where the lumen leaves the hull, and exactly max(d, −ℓ) ≥ the run-time cut elsewhere in the balls, so the
 * run-time subtraction finds nothing left to cut there (no crease). ℓ′ keeps the carve within δ of the hull's
 * surface and within the balls (R): deeper in the nose the lumen is carved at run time only, as before.
 *
 * The blend exposes the scan's own naris walls, whose triangles (≈ 1–2 mm, faceted) show through d as facets on
 * the fillet. Within the blend (|d + ℓ′| < b) d is therefore replaced by its mean d̄ over a 19-point stencil of
 * radius r (≈ a box blur of r), faded in as w = smoothstep(1 − |d + ℓ′| / b): d̂ = d + w (d̄ − d), F = smax(d̂, −ℓ′, k).
 * Outside that band F is still exactly max(d, −ℓ′) or d. F ≥ d up to the blur's own change (d̄ − d, a fraction of
 * a millimetre on the walls; the report gives its minimum), and the run-time cut by the lumen is unchanged, so
 * the openings stay at least as wide as the lumen.
 */
import type { CNode } from '../../src/sdf/types';
import { evalD, smax } from '../../src/sdf/evalScalar';
import { treeWarpLipschitz } from '../../src/sdf/restMap';
import type { ScanFaceInfo } from './scanLabels';

export interface FilletSpec {
  /** Ball centres (x, y, z…) and radius R (m). */
  centres: number[];
  radius: number;
  /** Smooth-max radius k (m). */
  k: number;
  /** Depth below the hull surface the carve may reach (m). */
  depth: number;
  /** Blur of the hull distance within the blend: stencil radius r and band b (m), and the distance d(x). */
  blur?: { radius: number; band: number; dist: (x: number, y: number, z: number) => number };
}

/** Rim points of the given openings: vertices shared by a surface face (part 0) and a collar face (part 1) of them. */
export function openingRims(F: Int32Array, V: Float64Array, info: ScanFaceInfo, opening: number): number[] {
  const nv = V.length / 3;
  const surf = new Uint8Array(nv), coll = new Uint8Array(nv);
  for (let f = 0; f < info.part.length; f++) {
    const p = info.part[f];
    const m = p === 0 ? surf : p === 1 && info.opening[f] === opening ? coll : null;
    if (!m) continue;
    m[F[3 * f]] = 1; m[F[3 * f + 1]] = 1; m[F[3 * f + 2]] = 1;
  }
  const out: number[] = [];
  for (let v = 0; v < nv; v++) if (surf[v] && coll[v]) out.push(V[3 * v], V[3 * v + 1], V[3 * v + 2]);
  return out;
}

/** The naris centres of the hull (centroids of the rims of openings 3, 4: nostrilL, nostrilR). */
export function nostrilCentres(F: Int32Array, V: Float64Array, info: ScanFaceInfo): number[] {
  const out: number[] = [];
  for (const o of [3, 4]) {
    const r = openingRims(F, V, info, o);
    if (!r.length) throw new Error(`scanRound: the hull has no rim of opening ${o}`);
    const n = r.length / 3;
    let x = 0, y = 0, z = 0;
    for (let i = 0; i < r.length; i += 3) { x += r[i]; y += r[i + 1]; z += r[i + 2]; }
    out.push(x / n, y / n, z / n);
  }
  return out;
}

/** The fillet field: wraps the hull distance d(x) with the warped lumen tree (S-space). */
export class NostrilFillet {
  /** Points whose value the fillet changed / evaluated the lumen at (diagnostics). */
  changed = 0;
  evaluated = 0;
  /** Points blurred, and the lowest F − d seen (m; < 0 where the blur adds material). */
  blurred = 0;
  minDelta = 0;
  private readonly stencil: number[] = [];

  constructor(private readonly lumen: CNode, readonly spec: FilletSpec) {
    const r = spec.blur?.radius ?? 0, q = r / Math.SQRT2;
    this.stencil.push(r, 0, 0, -r, 0, 0, 0, r, 0, 0, -r, 0, 0, 0, r, 0, 0, -r);
    for (const [i, j] of [[0, 1], [0, 2], [1, 2]]) for (const si of [-1, 1]) for (const sj of [-1, 1]) {
      const v = [0, 0, 0]; v[i] = si * q; v[j] = sj * q; this.stencil.push(...v);
    }
  }

  /**
   * Lipschitz bound of the filleted field: smax and max of the hull distance, the ball and the warped lumen; the
   * blur adds |d̄ − d|·|∇w| ≤ r · 1.5 (1 + L_ℓ) / b.
   */
  get lumenLip(): number {
    const Ll = Math.max(1, treeWarpLipschitz(this.lumen)), b = this.spec.blur;
    return b ? Math.max(Ll, 1 + (b.radius * 1.5 * (1 + Ll)) / b.band) : Ll;
  }

  /** The filleted value at (x, y, z) of a hull distance d there. */
  apply(x: number, y: number, z: number, d: number): number {
    const s = this.spec, C = s.centres;
    let ball = Infinity;
    for (let i = 0; i < C.length; i += 3) ball = Math.min(ball, Math.hypot(x - C[i], y - C[i + 1], z - C[i + 2]) - s.radius);
    // −ℓ′ ≤ −ball ≤ d − max(k, b): smax(d, −ℓ′, k) = d and w = 0
    if (-ball <= d - Math.max(s.k, s.blur?.band ?? 0)) return d;
    this.evaluated++;
    const l = Math.max(evalD(this.lumen, x, y, z), ball, -(d + s.depth));
    let dh = d;
    const w0 = s.blur ? 1 - Math.abs(d + l) / s.blur.band : 0;
    if (w0 > 0) {
      const S = this.stencil, D = s.blur!.dist;
      let m = d;
      for (let i = 0; i < S.length; i += 3) m += D(x + S[i], y + S[i + 1], z + S[i + 2]);
      dh = d + w0 * w0 * (3 - 2 * w0) * (m / 19 - d);
      this.blurred++;
    }
    const f = smax(dh, -l, s.k);
    if (f !== d) { this.changed++; if (f - d < this.minDelta) this.minDelta = f - d; }
    return f;
  }
}
