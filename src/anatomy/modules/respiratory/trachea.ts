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
  /** Ring phase: ridges where (s0 + s) / ringPeriod is an integer → s = 1 mm, 5.5 mm, 10 mm, … */
  s0: 0.0035,
};

/**
 * Relief of the rings in the lumen: bands `width` wide and `height` high round the front and the sides, with
 * grooves between them; from `full` to `end` degrees from the front they sink into the wall (the ends of
 * the C-shaped cartilages, trachealCartilages()).
 */
const RING = { width: 0.0030, height: 0.0005, full: 98, end: 126, blend: 0.0005 };

/** A fixed irregularity of ring k (−1 … 1; `c`: which). */
const vary = (k: number, c: number): number => { const x = Math.sin(k * 12.9898 + c * 78.233) * 43758.5453; return 2 * (x - Math.floor(x)) - 1; };

/** Trachea lumen (ringed). */
export function tracheaLumen(): SdfNode {
  const L = len(sub(TRACHEA.end, TRACHEA.top)), at = (s: number): V3 => add(TRACHEA.top, mul(TRACHEA_DIR, s));
  const T = { t: 'airway_mucosa' }, B = { t: 'airway_ring' };
  const back = mul(TRACHEA_FWD, -1), o = dot(TRACHEA_FWD, TRACHEA.top);
  // the inner faces of the bands: a tube RING.height inside the wall and one set back, which leaves it at
  // `full` and meets the wall at `end` (a cut across the bands ended them in tongues)
  const cf = Math.cos((RING.full * Math.PI) / 180), ce = Math.cos((RING.end * Math.PI) / 180);
  const e = RING.height / (cf - ce), Rb = R + e * ce;
  // posterior membranous wall (trachealis): the lumen is cut flat MEMBRANE.flat·R behind the axis: a
  // D-shaped lumen with a flat posterior wall on which the oesophagus lies, with faint lengthwise folds
  const wall = -(o - MEMBRANE.flat * R);
  const P = TRACHEA.ringPeriod, gap = P - RING.width;
  // the last 14 mm above the bifurcation carry the "carina" label (same geometry, continuous rings)
  const split = L - 0.014;
  const part = (s0: number, s1: number, l: string, flat: boolean): SdfNode => {
    const a = at(s0), b = at(s1), tube = (r: number, d: number, t: { t: string }) => {
      const q = mul(back, d);
      return S.tube([add(a, q), add(b, q)], [r, r], t);
    };
    // the grooves: discs between the bands (which lie where (TRACHEA.s0 + s) / P is an integer)
    const discs: SdfNode[] = [];
    for (let k = Math.floor((TRACHEA.s0 + s0 - 0.010) / P); ; k++) {
      const s = (k + 0.5) * P - TRACHEA.s0;
      if (s > s1 + 0.010) break;
      if (s < s0 - 0.010) continue;
      // (no two rings alike: a little off in width, place and tilt — even ones looked turned on a lathe)
      const w = (gap / 2) * (1 + 0.28 * vary(k, 0)), m = s + 0.0003 * vary(k, 1);
      const tilt: V3 = [w * 0.055 * vary(k, 2), 0, 0], lean = mul(back, w * 0.055 * vary(k, 3)), q = add(tilt, lean);
      discs.push(S.cylinder(sub(at(m - w), q), add(at(m + w), q), R + 0.0014, T));
    }
    const cs = S.smoothInter(RING.blend, tube(R, 0, T),
      S.smooth(RING.blend, tube(R - RING.height, 0, B), tube(Rb, e, B), S.union(...discs)));
    // (over the last 14 mm the flat wall recedes until the lumen is round where the main bronchi begin —
    // a flat cut down to the carina left two posterior horns where the bronchi bulge behind it:
    // dot(p − a, back) < flat·R + slope·dot(p − a, DIR))
    const slope = flat ? 0 : ((MEMBRANE.round - MEMBRANE.flat) * R) / (s1 - s0);
    const n = sub(back, mul(TRACHEA_DIR, slope));
    let w: SdfNode = S.smoothInter(0.0025, cs, S.plane(mul(n, 1 / len(n)), flat ? wall : (dot(n, a) + MEMBRANE.flat * R) / len(n), T));
    if (flat) w = S.subtract(w, S.union(...[-0.62, -0.30, 0.04, 0.33, 0.60].map((x, i) => {
      const c = add([x * MEMBRANE.flat * 0.7 * R, 0, 0], mul(back, MEMBRANE.flat * R + 0.0006));
      return S.capsule(add(at(s0 - 0.004), c), add(at(s1 - 0.002), c), 0.0007 + 0.00008 * (i % 3), T);
    })), 0.0018);
    return S.tag(w, undefined, l);
  };
  const lumen = S.union(part(0, split, 'resp_trachea', true), part(split, L, 'resp_carina', false));
  // aortic impression: the arch passes just left of the trachea; keep the wall ≥ CLEARANCE outside
  // the aorta corridor (corridor r + clearance + wall)
  return S.subtract(lumen, S.tag(aortaKeepOut(AORTA_KEEP + 0.002), 'airway_mucosa', 'resp_trachea'), 0.002);
}

/**
 * Posterior membranous wall of the trachea: the flat posterior wall lies flat·R behind the axis (D-shaped
 * lumen); over the last 14 mm it recedes to round·R (no cut) at the carina.
 */
export const MEMBRANE = { flat: 0.85, round: 1.05 };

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
