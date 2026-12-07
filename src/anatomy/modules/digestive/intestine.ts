/**
 * Jejunum + ileum (≈ 3 m, as in vivo): a coiled tube filling the infracolic space and the pelvis
 * (centreline generated offline by dev/growSI.ts — constrained differential growth inside the free
 * space left by the colon frame, duodenum, bladder, vessels, bones and nerves — and stored in
 * siPath.ts): the jejunum (first 2/5) in the upper left, the ileum in the lower right and in the
 * pelvis above the bladder, the terminal ileum rising to the cecum. The lumen narrows gradually from
 * the jejunum (r 9.5 mm, outer diameter 25 mm) to the ileum (r 7 mm, outer diameter 20 mm); circular
 * folds via ring modulation (tall and dense in the jejunum, low and sparse in the ileum); the
 * terminal ileum narrows into the ileocecal valve and opens into the cecum through a transverse slit
 * between the two lips of the ileal papilla (the lips are carved from the cecum in gut.ts). Peyer's
 * patches — pale, raised, cobbled plaques — lie on the antimesenteric wall of the ileum (PEYER).
 *
 * Packing rule (`siSeparation()`): the walls of neighbouring loops may touch and fuse, the lumens
 * never do. Any two centreline points that are not neighbours along the tube (arc distance beyond a
 * tight U-turn, π·D/2) must be at least D = r(a) + r(b) + SI.gap apart.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, dot, norm, len, cross, frame } from '../../../sdf/math';
import { arcLengths, pointAt, resample } from './util';
import { ILEAL_PAPILLA, COLON, CECUM_POUCH, MESENTERY_ROOT } from './layout';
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

/** Number of centreline points kept before the papilla: those ≥ 7 mm from ILEAL_PAPILLA.base. */
function routeEnd(pts: V3[]): number {
  let n = pts.length;
  while (n > 2 && len(sub(pts[n - 1], ILEAL_PAPILLA.base)) < 0.007) n--;
  return n;
}

/**
 * Route through the jejunum and ileum: the generated centreline up to 7 mm before the ileal papilla,
 * then along the papilla's axis into the slit (the lumen of smallIntestine() follows the same line).
 */
export function siRoute(): V3[] {
  const W = ILEAL_PAPILLA.base, ap = ILEAL_PAPILLA.axis;
  return [...SI_CENTRELINE.slice(0, routeEnd(SI_CENTRELINE)), add(W, mul(ap, -0.004)), W];
}

/** Circular folds of the ileum: low and sparse (ring modulation of the lumen radius, see S.tube). */
const ILEUM_RING = { amp: -0.055, period: 0.0085 };

/**
 * Peyer's patches (aggregated lymphoid follicles) in the mucosa and submucosa of the ileum, always on
 * the antimesenteric wall: oval plaques with the long axis along the gut, 1.6–3.4 cm × 0.8–1.1 cm,
 * more numerous and longer distally (≈ 20–30 in an adult; the model has 14, the first one in view of
 * the intestine tour's ileum stop). Each plaque is a plateau just above the crests of the circular
 * folds (the folds fade out under it) with a rounded rim, cobbled by the domes of the follicles
 * (≈ 1.5 mm noise bumps, up to ≈ 0.3 mm high); its own tissue is paler and matte, without villi (micro
 * level: the follicle-associated epithelium). Measured on the SDF: 14–37 mm × 9–12 mm, the surface
 * 0.55–0.70 mm (median) above the troughs between the folds, ≈ 0.35–0.45 mm above the mean level of
 * the surrounding mucosa. The antimesenteric side is the side facing away from the root of the
 * mesentery (layout.ts MESENTERY_ROOT); a centre may slide to where that side does not twist.
 */
export const PEYER = {
  n: 14,
  /** Centre of the first patch: arc length beyond the jejunum/ileum boundary. */
  first: 0.103,
  /** The last patch ends this far before the end of the centreline (clear of the ileocecal funnel). */
  endGap: 0.060,
  /** Length along the gut and width of the first (proximal) and of the last (distal) patch. */
  length: [0.016, 0.034] as [number, number],
  width: [0.008, 0.011] as [number, number],
  /**
   * Plateau height above the crests of the circular folds of the ileum (ILEUM_RING: 0.055·r, 0.39–0.46
   * mm), so that no fold shows through the plaque.
   */
  h: 0.0001,
  /** Follicle domes: amplitude and frequency (cycles/m: ≈ 1.5 mm) of the bumps. */
  dome: { amp: 0.0005, freq: 650 },
  /** Smooth radius of the rim. */
  rim: 0.0008,
  /** A patch centre may move this fraction of the spacing to its neighbours to a straighter stretch. */
  slack: 0.3,
};

export interface PeyerPatch {
  /** Arc length of the centre along the centreline (`smallIntestine().centre`). */
  s: number;
  length: number;
  width: number;
  /** Centre of the plaque on the wall (base of the mucosa). */
  at: V3;
  /** Antimesenteric direction at the centre (unit, ⟂ the gut). */
  dir: V3;
}

/** Nearest point of the root of the mesentery (layout.ts MESENTERY_ROOT). */
function nearestOnRoot(p: V3): V3 {
  let best = MESENTERY_ROOT[0], bd = Infinity;
  for (let i = 0; i + 1 < MESENTERY_ROOT.length; i++) {
    const a = MESENTERY_ROOT[i], ab = sub(MESENTERY_ROOT[i + 1], a);
    const t = Math.min(1, Math.max(0, dot(sub(p, a), ab) / dot(ab, ab)));
    const q = add(a, mul(ab, t));
    const d = len(sub(q, p));
    if (d < bd) { bd = d; best = q; }
  }
  return best;
}

/**
 * Antimesenteric direction of the gut at centreline point p with unit tangent t: away from the root
 * of the mesentery, perpendicular to the gut. `w` = how well it is defined (1: the root lies square
 * to the gut, 0: straight ahead or behind).
 */
export function antimesenteric(p: V3, t: V3): { dir: V3; w: number } {
  const m = sub(nearestOnRoot(p), p);
  const perp = sub(m, mul(t, dot(m, t)));
  return { dir: mul(norm(perp), -1), w: len(perp) / (len(m) || 1) };
}

/** Patch layout along the ileum (centres, sizes, directions); see PEYER. */
export function peyerPatches(centre: V3[], cum: number[], jEnd: number): PeyerPatch[] {
  const L = cum[cum.length - 1];
  const tan = (s: number) => norm(sub(pointAt(centre, cum, s + 0.003), pointAt(centre, cum, s - 0.003)));
  const amAt = (s: number) => antimesenteric(pointAt(centre, cum, s), tan(s));
  /** Badness of a patch centred at s: twist of the antimesenteric line, an ill-defined direction, a crease. */
  const cost = (s: number, half: number) => {
    const c = amAt(s);
    let turn = 0, weak = 0, crease = 0;
    for (let ds = -half; ds <= half + 1e-9; ds += 0.003) {
      const q = amAt(s + ds);
      turn = Math.max(turn, Math.acos(Math.min(1, dot(q.dir, c.dir))));
      weak = Math.max(weak, 0.6 - q.w);
      const a = pointAt(centre, cum, s + ds - 0.006), b = pointAt(centre, cum, s + ds), e = pointAt(centre, cum, s + ds + 0.006);
      const k = sub(add(a, e), mul(b, 2));
      // the inner side of a tight bend (radius of curvature towards the antimesenteric side < 12 mm)
      crease = Math.max(crease, (dot(k, q.dir) / (0.006 * 0.006)) * 0.012 - 1);
    }
    return turn + Math.max(0, weak) * 2 + Math.max(0, crease) * 2;
  };
  const s0 = jEnd + PEYER.first, s1 = L - PEYER.endGap - PEYER.length[1] / 2;
  const nominal = Array.from({ length: PEYER.n }, (_, k) => s0 + (s1 - s0) * Math.sqrt(k / (PEYER.n - 1)));
  const out: PeyerPatch[] = [];
  nominal.forEach((sn, k) => {
    const v = (sn - s0) / (s1 - s0);
    const length = PEYER.length[0] + (PEYER.length[1] - PEYER.length[0]) * v;
    const width = PEYER.width[0] + (PEYER.width[1] - PEYER.width[0]) * v;
    // the first patch stays where the tour stop sees it; the others may slide to a straighter stretch
    const gap = Math.min(k > 0 ? sn - nominal[k - 1] : Infinity, k + 1 < nominal.length ? nominal[k + 1] - sn : Infinity);
    const reach = k === 0 ? 0 : Math.min(PEYER.slack * gap, s1 - sn);
    // ≥ 15 mm of plain mucosa between neighbouring plaques
    const prev = out[out.length - 1];
    const lo = prev ? prev.s + (prev.length + length) / 2 + 0.015 : -Infinity;
    let s = Math.max(sn, lo), best = Infinity;
    for (let ds = -reach; ds <= reach + 1e-9; ds += 0.003) {
      if (sn + ds < lo) continue;
      const c = cost(sn + ds, length / 2);
      if (c < best - 1e-9) { best = c; s = sn + ds; }
    }
    const p = pointAt(centre, cum, s);
    const dir = amAt(s).dir;
    out.push({ s, length, width, at: add(p, mul(dir, siRadius(s / L))), dir });
  });
  return out;
}

/**
 * One plaque, to be subtracted from the lumen: the band of the lumen between the plateau (r − h) and
 * just beyond the wall (r + 0.3 mm, never as far as a neighbouring loop, whose lumen is ≥ SI.gap
 * away) inside an oval footprint — a tube along the antimesenteric line of the wall whose radius
 * follows the outline of the plaque — plus the domes.
 */
function peyerPatch(centre: V3[], cum: number[], P: PeyerPatch): SdfNode {
  const L = cum[cum.length - 1];
  const tan = (s: number) => norm(sub(pointAt(centre, cum, s + 0.003), pointAt(centre, cum, s - 0.003)));
  const span = (a: number, b: number, step: number) => {
    const n = Math.max(2, Math.ceil((b - a) / step));
    return Array.from({ length: n + 1 }, (_, i) => a + ((b - a) * i) / n);
  };
  const half = P.length / 2;
  // the band between the plateau and just beyond the wall, at the resolution of the centreline (3 mm)
  const sb = span(P.s - half - 0.003, P.s + half + 0.003, 0.003);
  const C = sb.map((s) => pointAt(centre, cum, s));
  const R = sb.map((s) => siRadius(s / L));
  const plateau = S.tube(C, R.map((r) => r * (1 + ILEUM_RING.amp) - PEYER.h));
  const outer = S.tube(C, R.map((r) => r + 0.0003));
  // footprint along the antimesenteric line of the wall, smoothed over ±4.5 mm so the plaque does not
  // twist with the coil; its radius follows the oval outline
  const sr = span(P.s - half, P.s + half, 0.002);
  const rail = S.tube(
    sr.map((s) => {
      const t = tan(s);
      let a: V3 = [0, 0, 0];
      for (let j = -3; j <= 3; j++) a = add(a, antimesenteric(pointAt(centre, cum, s + j * 0.0015), tan(s + j * 0.0015)).dir);
      return add(pointAt(centre, cum, s), mul(norm(sub(a, mul(t, dot(a, t)))), siRadius(s / L)));
    }),
    sr.map((s) => Math.max(0.0006, (P.width / 2) * Math.sqrt(Math.max(0, 1 - ((s - P.s) / half) ** 2)))),
  );
  // follicle domes: bumps only (max(0, noise)) — amp·freq ≈ 0.33 keeps their flanks meshable
  const { amp, freq } = PEYER.dome;
  return S.disp(S.inter(rail, S.neg(plateau), outer), 'bumps', amp, freq, { seed: 7 });
}

export interface SmallIntestine {
  lumen: SdfNode;
  centre: V3[];
  /** arc length where the jejunum ends and the ileum begins */
  jejunumEnd: number;
  length: number;
  /** Peyer's patches on the antimesenteric wall of the ileum (subtracted from the lumen). */
  patches: PeyerPatch[];
  sep: SepResult;
}

export function smallIntestine(): SmallIntestine {
  const centre = resample(SI_CENTRELINE, 0.003);
  const cum = arcLengths(centre);
  const L = cum[cum.length - 1];
  const jEnd = L * SI.jejunumFrac;
  const iJ = cum.findIndex((s) => s >= jEnd);
  // The terminal ileum narrows over its last 16 mm and ends in a funnel along the papilla's axis at the
  // cecal wall (ILEAL_PAPILLA.base, siRoute), continued as a transverse slit between the lips of the
  // papilla (carved from the cecum in gut.ts). It runs along the cecal wall at a shallow angle, so over its
  // last 45 mm it is cut back to ≈ 2 mm from the cecum: the two lumens share a thin fused wall and
  // connect only through the slit.
  const W = ILEAL_PAPILLA.base, ap = ILEAL_PAPILLA.axis;
  const nKeep = routeEnd(centre);
  const radius = (i: number) => {
    const base = siRadius(cum[i] / L);
    const toEnd = L - cum[i];
    if (toEnd > 0.016) return base;
    const t = toEnd / 0.016;
    return 0.0045 + (base - 0.0045) * t * t * (3 - 2 * t);
  };
  const jej = centre.slice(0, iJ + 1);
  const iB = cum.findIndex((x) => x >= L - 0.045);
  const iV = cum.findIndex((x) => x >= L - 0.012);
  const ileA = centre.slice(iJ, iB + 1);
  const ileB = centre.slice(iB, iV + 1);
  const valve = [...centre.slice(iV, nKeep), add(W, mul(ap, -0.004)), W];
  const vR = [...centre.slice(iV, nKeep).map((_, k) => radius(iV + k)), 0.0032, 0.0024];
  const IV = { t: 'intestine_mucosa', l: 'dig_ileocecal_valve' };
  const IL = { t: 'intestine_mucosa', l: 'dig_ileum', ringAmp: ILEUM_RING.amp, ringPeriod: ILEUM_RING.period };
  const up = norm(sub([0, 1, 0], mul(ap, ap[1])));
  const slit = S.ellipsoid(add(W, mul(ap, 0.0010)), [0.0046, 0.0016, 0.0082], { m: frame(cross(up, ap), up, ap), ...IV });
  // keep-out: the cecum and the start of the ascending colon (as in gut.ts), grown by 2.5 mm (1.7 mm
  // for the funnel, which has to reach the slit)
  const cecum = S.union(
    S.ellipsoid(CECUM_POUCH.c, CECUM_POUCH.r),
    ...[1, 2, 3, 4].map((i) => S.cone(COLON[i - 1].p, COLON[i].p, COLON[i - 1].r, COLON[i].r)),
  );
  // Peyer's patches: plaques carved from the lumen of the ileum (all of them end before ileB)
  const patches = peyerPatches(centre, cum, jEnd);
  const PP = { t: 'peyer_patch', l: 'dig_peyer_patch' };
  const plaques = S.tag(S.union(...patches.map((P) => peyerPatch(centre, cum, P))), PP.t, PP.l);
  const lumen = S.union(
    S.tube(jej, jej.map((_, k) => radius(k)), { t: 'intestine_mucosa', l: 'dig_jejunum', ringAmp: -0.12, ringPeriod: 0.0060 }),
    S.subtract(S.tube(ileA, ileA.map((_, k) => radius(iJ + k)), { ...IL, s0: jEnd }), plaques, PEYER.rim),
    S.smooth(0.0015,
      S.subtract(S.tube(ileB, ileB.map((_, k) => radius(iB + k)), { ...IL, s0: cum[iB] }), S.tag(S.offset(cecum, 0.0025), IL.t, IL.l), 0.0015),
      S.subtract(S.tube(valve, vR, IV), S.tag(S.offset(cecum, 0.0017), IV.t, IV.l), 0.0008),
      slit),
  );
  let sep: SepResult | null = null;
  return {
    lumen, centre, jejunumEnd: jEnd, length: L, patches,
    get sep() { return (sep ??= siSeparation(centre)); },
  };
}
