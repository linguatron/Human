/**
 * Trachea (ringed lumen with a flat posterior membranous wall), C-shaped tracheal cartilages and
 * the thyroid gland (two lobes + isthmus) lying on the upper trachea.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { frameZ, norm } from '../../../sdf/math';
import { AIRWAY, VESSELS, CLEARANCE } from '../../landmarks';
import { add, mul, sub, len, dot } from './util';

const R = AIRWAY.tracheaRadius;
/** Unit axis from the top of the trachea down to the carina. */
export const TRACHEA_DIR: V3 = norm(sub(AIRWAY.carina, AIRWAY.tracheaTop));
/** Forward (anterior) unit vector perpendicular to the axis. */
export const TRACHEA_FWD: V3 = norm([0, TRACHEA_DIR[2], -TRACHEA_DIR[1]]);

export const TRACHEA = {
  /** Lumen tube starts slightly above tracheaTop to merge with the infraglottic cavity. */
  top: add(AIRWAY.tracheaTop, mul(TRACHEA_DIR, -0.0025)) as V3,
  /** Lumen tube ends above the carina so that the two main bronchi form the carinal ridge. */
  end: add(AIRWAY.carina, mul(TRACHEA_DIR, -0.0115)) as V3,
  /** Common origin of the main bronchi (inside the trachea above the carina). */
  bifurcation: add(AIRWAY.carina, mul(TRACHEA_DIR, -0.0075)) as V3,
  ringPeriod: 0.0045,
  ringAmp: -0.08,
  /** Ring phase: ridges where (s0 + s) / ringPeriod is an integer → s = 1 mm, 5.5 mm, 10 mm, … */
  s0: 0.0035,
};

/** Trachea lumen (ringed). */
export function tracheaLumen(): SdfNode {
  const T = { t: 'airway_mucosa', l: 'resp_trachea' };
  const C = { t: 'airway_mucosa', l: 'resp_carina' };
  // the last 14 mm above the bifurcation carry the "carina" label (same geometry, continuous rings)
  const L = len(sub(TRACHEA.end, TRACHEA.top));
  const split = add(TRACHEA.top, mul(TRACHEA_DIR, L - 0.014));
  const ring = { ringAmp: TRACHEA.ringAmp, ringPeriod: TRACHEA.ringPeriod };
  // posterior membranous wall (trachealis): no cartilage there, so behind the ends of the C-shaped
  // cartilages (MEMBRANE.ringEnd·R behind the axis, the ≈ 100° gap of trachealCartilages) the wall is
  // smooth, without ridges, and the lumen is cut flat MEMBRANE.flat·R behind the
  // axis: a D-shaped lumen with a flat posterior wall on which the oesophagus lies.
  // (The cutting planes carry the part's tags: inside an intersection the label comes from the child
  // nearest to its surface, which near the axis is the flat posterior plane.)
  const o = dot(TRACHEA_FWD, TRACHEA.top);
  const back = mul(TRACHEA_FWD, -1);
  const part = (a: V3, b: V3, s0: number, tags: { t: string; l: string }, flat: boolean): SdfNode => {
    // the ringed tube lies inside the smooth one, so the half-space behind the ring ends only takes the ridges
    // away: between them the wall is the smooth tube itself, whole across the ends. (A smooth union of the two
    // halves widened the lumen by k/4 all along the joint: two thin dark grooves down to the bifurcation.)
    const cs = S.inter(
      S.tube([a, b], [R, R], tags),
      S.smooth(MEMBRANE.blend, S.tube([a, b], [R, R], { ...tags, ...ring, s0 }), S.plane(TRACHEA_FWD, o - MEMBRANE.ringEnd * R, tags)),
    );
    if (flat) return S.inter(cs, S.plane(back, -(o - MEMBRANE.flat * R), tags));
    // towards the carina the flat wall recedes until the lumen is round where the main bronchi begin:
    // dot(p − a, back) < flat·R + slope·dot(p − a, DIR)
    const slope = ((MEMBRANE.round - MEMBRANE.flat) * R) / len(sub(b, a));
    const n = sub(back, mul(TRACHEA_DIR, slope));
    return S.inter(cs, S.plane(mul(n, 1 / len(n)), (dot(n, a) + MEMBRANE.flat * R) / len(n), tags));
  };
  // over the last 14 mm above the carina the flat wall gives way to the round backs of the main
  // bronchi (a flat cut down to the carina left two posterior horns where the bronchi bulge behind it)
  const lumen = S.smooth(MEMBRANE.join,
    part(TRACHEA.top, split, TRACHEA.s0, T, true),
    part(split, TRACHEA.end, TRACHEA.s0 + L - 0.014, C, false),
  );
  // aortic impression: the arch passes just left of the trachea; keep the wall ≥ CLEARANCE outside
  // the aorta corridor (corridor r + clearance + wall)
  return S.subtract(lumen, S.tag(aortaKeepOut(AORTA_KEEP + 0.002), 'airway_mucosa', 'resp_trachea'), 0.002);
}

/**
 * Posterior membranous wall of the trachea: the ringed lumen ends ringEnd·R behind the axis (the ends
 * of the C-shaped cartilages), the flat posterior wall lies flat·R behind it (D-shaped lumen); over
 * the last 14 mm it recedes to round·R (no cut) at the carina. The ridges run out over the last ≈ `blend` before their ends.
 */
export const MEMBRANE = { ringEnd: 0.63, flat: 0.85, round: 1.05, blend: 0.0035, join: 0.004 };

/** Aorta corridor radius + clearance (+ small margin). */
const AORTA_KEEP = VESSELS.aortaRadius + 0.002 + CLEARANCE + 0.0003;

/** Capsule chain along the aortic arch (only the part near the trachea). */
function aortaKeepOut(r: number): SdfNode {
  const pts = VESSELS.aorta.slice(2, 7);
  return S.union(...pts.slice(1).map((p, i) => S.capsule(pts[i], p, r)));
}

/** C-shaped cartilage rings (open posteriorly), one per ring ridge of the lumen. */
export function trachealCartilages(): SdfNode {
  const out: SdfNode[] = [];
  const L = len(sub(TRACHEA.end, TRACHEA.top));
  const P = TRACHEA.ringPeriod;
  const s0 = TRACHEA.s0;
  const m = frameZ(TRACHEA_DIR, TRACHEA_FWD);
  // ridges where (s0 + s) / P is an integer
  for (let k = Math.ceil(s0 / P); ; k++) {
    const s = k * P - s0;
    if (s < 0.006) continue;
    if (s > L - 0.006) break;
    const c = add(TRACHEA.top, mul(TRACHEA_DIR, s));
    out.push(S.arc(c, R + 0.0016, 0.00125, 2.25, { m, t: 'cartilage', l: 'resp_tracheal_cartilage' }));
  }
  return S.subtract(S.union(...out), S.tag(aortaKeepOut(AORTA_KEEP), 'cartilage', 'resp_tracheal_cartilage'));
}

/** Thyroid gland: two lobes on both sides of the upper trachea joined by an isthmus over rings 2–4. */
export function thyroidGland(): SdfNode {
  const T = { t: 'thyroid', l: 'resp_thyroid_gland' };
  const lobeL = S.ellipsoid([0.0142, 1.4525, 0.0305], [0.0050, 0.0200, 0.0068], {
    ...T,
    // upper pole converges medially and forwards
    m: frameZ([0, 0, 1], norm([-0.12, 1, 0.08])),
  });
  return S.smooth(0.004,
    lobeL, S.mirrorX(lobeL),
    S.ellipsoid([0, 1.4462, 0.0372], [0.0110, 0.0052, 0.0030], T),
  );
}
