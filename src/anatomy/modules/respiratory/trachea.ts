/**
 * Trachea (ringed lumen with a flat posterior membranous wall), C-shaped tracheal cartilages and
 * the thyroid gland (two lobes + isthmus) lying on the upper trachea.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { frameZ, norm } from '../../../sdf/math';
import { AIRWAY, VESSELS, CLEARANCE } from '../../landmarks';
import { add, mul, sub, len } from './util';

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
  const ringed = S.union(
    S.tube([TRACHEA.top, split], [R, R], { ...T, ...ring, s0: TRACHEA.s0 }),
    S.tube([split, TRACHEA.end], [R, R], { ...C, ...ring, s0: TRACHEA.s0 + L - 0.014 }),
  );
  // posterior membranous wall (trachealis): a smooth tube shifted backwards hides the ridges there
  const back = mul(TRACHEA_FWD, -0.04 * R);
  const smoothBack = S.union(
    S.tube([add(TRACHEA.top, back), add(split, back)], [0.96 * R, 0.96 * R], T),
    S.tube([add(split, back), add(TRACHEA.end, back)], [0.96 * R, 0.96 * R], C),
  );
  // aortic impression: the arch passes just left of the trachea; keep the wall ≥ CLEARANCE outside
  // the aorta corridor (corridor r + clearance + wall)
  return S.subtract(S.union(ringed, smoothBack), S.tag(aortaKeepOut(AORTA_KEEP + 0.002), 'airway_mucosa', 'resp_trachea'), 0.002);
}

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
