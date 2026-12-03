/**
 * Jejunum + ileum (≈ 3 m, as in vivo): a coiled tube filling the infracolic space and the pelvis
 * (centreline generated offline by dev/growSI.ts — constrained differential growth inside the free
 * space left by the colon frame, duodenum, bladder, vessels, bones and nerves — and stored in
 * siPath.ts): the jejunum (first 2/5) in the upper left, the ileum in the lower right and in the
 * pelvis above the bladder, the terminal ileum rising to the cecum. The lumen narrows gradually from
 * the jejunum (r 9.5 mm, outer diameter 25 mm) to the ileum (r 7 mm, outer diameter 20 mm); circular
 * folds via ring modulation (tall and dense in the jejunum, low and sparse in the ileum); the
 * terminal ileum narrows into the ileocecal valve.
 *
 * Packing rule (`siSeparation()`): the walls of neighbouring loops may touch and fuse, the lumens
 * never do. Any two centreline points that are not neighbours along the tube (arc distance beyond a
 * tight U-turn, π·D/2) must be at least D = r(a) + r(b) + SI.gap apart.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { arcLengths, resample } from './util';
import { ILEOCECAL_VALVE } from './layout';
import { SI_CENTRELINE } from './siPath';

export const SI = {
  /**
   * Lumen radius of the proximal jejunum and of the distal ileum (blended along the tube): outer
   * diameters (lumen + wall) 25 mm → 20 mm, the slender end of the normal range (jejunum 2.5–3 cm,
   * ileum 2–2.5 cm) — so that the ≈ 3 m of the living gut fit the modelled infracolic space.
   */
  rJejunum: 0.0095,
  rIleum: 0.0070,
  /**
   * Wall thickness of the small-intestine lumen system (duodenum included) — must equal the `wall`
   * of the 'dig_small_intestine' lumen system in ../digestive.ts (outer clearance to neighbours).
   */
  wall: 0.003,
  /** Minimum distance between the lumens of two neighbouring loops (their walls fuse). */
  gap: 0.0020,
  /** Fraction of the length that is jejunum (≈ 2/5; the rest is ileum). */
  jejunumFrac: 0.4,
  /** The lumen narrows from rJejunum to rIleum between these normalised arc positions (smoothstep). */
  taper: [0.05, 0.85] as [number, number],
};

const smoothstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/** Nominal lumen radius at normalised arc position u ∈ [0,1] (before the terminal narrowing). */
export function siRadius(u: number): number {
  return SI.rJejunum + (SI.rIleum - SI.rJejunum) * smoothstep(SI.taper[0], SI.taper[1], u);
}

export interface SepResult {
  ok: boolean;
  /** Smallest (distance − required separation) over all non-adjacent pairs, metres. */
  worst: number;
  /** Arc positions of the worst pair. */
  at: [number, number];
  length: number;
}

/** Non-adjacent self-separation check of a centreline polyline (radius from siRadius). */
export function siSeparation(pts: V3[], gap = SI.gap, step = 0.003): SepResult {
  const P = resample(pts, step);
  const cum = arcLengths(P);
  const L = cum[cum.length - 1];
  const rad = cum.map((s) => siRadius(s / L));
  let worst = Infinity, at: [number, number] = [0, 0];
  for (let i = 0; i < P.length; i++) {
    const a = P[i];
    for (let j = i + 1; j < P.length; j++) {
      const need = rad[i] + rad[j] + gap;
      if (cum[j] - cum[i] < (Math.PI * need) / 2 * 1.04) continue;
      const b = P[j];
      const m = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) - need;
      if (m < worst) { worst = m; at = [cum[i], cum[j]]; }
    }
  }
  return { ok: worst >= -1e-4, worst, at, length: L };
}

export interface SmallIntestine {
  lumen: SdfNode;
  centre: V3[];
  /** arc length where the jejunum ends and the ileum begins */
  jejunumEnd: number;
  length: number;
  sep: SepResult;
}

export function smallIntestine(): SmallIntestine {
  const centre = resample(SI_CENTRELINE, 0.003);
  const cum = arcLengths(centre);
  const L = cum[cum.length - 1];
  const jEnd = L * SI.jejunumFrac;
  const iJ = cum.findIndex((s) => s >= jEnd);
  // terminal ileum narrows into the ileocecal valve over the last 14 mm
  const radius = (i: number) => {
    const base = siRadius(cum[i] / L);
    const toEnd = L - cum[i];
    if (toEnd > 0.014) return base;
    const t = toEnd / 0.014;
    return 0.0055 + (base - 0.0055) * t * t * (3 - 2 * t);
  };
  const jej = centre.slice(0, iJ + 1);
  const ile = centre.slice(iJ);
  const iV = ile.length - 1 - Math.max(1, Math.round(0.010 / 0.003));
  const ileMain = ile.slice(0, iV + 1);
  const valve = ile.slice(iV);
  const lumen = S.union(
    S.tube(jej, jej.map((_, k) => radius(k)), { t: 'intestine_mucosa', l: 'dig_jejunum', ringAmp: -0.12, ringPeriod: 0.0060 }),
    S.tube(ileMain, ileMain.map((_, k) => radius(iJ + k)), { t: 'intestine_mucosa', l: 'dig_ileum', ringAmp: -0.055, ringPeriod: 0.0085, s0: jEnd }),
    S.tube(valve, valve.map((_, k) => radius(iJ + iV + k)), { t: 'intestine_mucosa', l: 'dig_ileocecal_valve' }),
    // valve lips: the papilla projecting into the cecum
    S.ellipsoid(ILEOCECAL_VALVE, [0.0050, 0.0040, 0.0050], { t: 'colon_mucosa', l: 'dig_ileocecal_valve' }),
  );
  let sep: SepResult | null = null;
  return {
    lumen, centre, jejunumEnd: jEnd, length: L,
    get sep() { return (sep ??= siSeparation(centre)); },
  };
}
