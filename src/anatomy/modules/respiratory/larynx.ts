/**
 * Larynx: laryngeal inlet → vestibule → vestibular (false) folds → ventricle → vocal folds
 * (rima glottidis) → infraglottic cavity; cartilage framework: epiglottis, thyroid, cricoid,
 * arytenoids (skeleton layer). The epiglottis shape is shared with the pharynx lumen cut.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { frame, frameZ, norm } from '../../../sdf/math';
import { AIRWAY } from '../../landmarks';
import { cross, mul, add, sub } from './util';

/** Epiglottis: from the petiole (inside the thyroid angle) up and back to the free tip. */
const EPI_BASE: V3 = [0, 1.4970, 0.0368];
const EPI_TIP: V3 = AIRWAY.epiglottisTip; // [0, 1.530, 0.021]

export const LARYNX = {
  vocalFoldY: AIRWAY.vocalFoldsY,
  /** Rima glottidis: anterior commissure and the vocal processes (left). */
  commissure: [0.0006, AIRWAY.vocalFoldsY - 0.0005, 0.0385] as V3,
  vocalProcess: [0.0042, AIRWAY.vocalFoldsY - 0.0005, 0.0195] as V3,
  vestibule: { c: [0, 1.4990, 0.0285] as V3, r: [0.0062, 0.0110, 0.0100] as V3 },
};

/**
 * Leaf-shaped epiglottis. `ht` = half thickness; `shrink` reduces width/length (for the cartilage
 * core inside the mucosa-covered lumen cut).
 */
export function epiglottisShape(ht: number, tissue: string, shrink = 0): SdfNode {
  const ax = norm(sub(EPI_TIP, EPI_BASE));
  const m = frameZ(ax, [0, 0, 1]); // local z = long axis, local y ≈ antero-posterior (thickness)
  const L = Math.hypot(EPI_TIP[1] - EPI_BASE[1], EPI_TIP[2] - EPI_BASE[2]);
  const T = { t: tissue, l: 'resp_epiglottis', m };
  return S.smooth(0.004,
    // broad free upper part
    S.ellipsoid(add(EPI_BASE, mul(ax, L * 0.68)), [0.0088 - shrink, ht, L * 0.34 - shrink], T),
    // narrow stalk (petiole) attached inside the thyroid angle
    S.ellipsoid(add(EPI_BASE, mul(ax, L * 0.30)), [0.0042 - shrink * 0.5, ht, L * 0.31 - shrink], T),
  );
}

/** A fold (vocal / vestibular) as an ellipsoid whose medial edge runs from `front` to `back`. */
function fold(front: V3, back: V3, rx: number, ry: number, rz: number, t: string, l: string): SdfNode {
  const dir = norm(sub(back, front));
  let nl = norm(cross([0, 1, 0], dir)); // horizontal, perpendicular to the edge
  if (nl[0] < 0) nl = mul(nl, -1) as V3; // lateral (towards +x for the left fold)
  const mid: V3 = mul(add(front, back), 0.5) as V3;
  const c = add(mid, mul(nl, rx));
  return S.ellipsoid(c, [rx, ry, rz], { m: frame(nl, [0, 1, 0], dir), t, l });
}

/** Left vocal and vestibular folds (shared by the lumen cut and the muscular filling). */
function foldsL(): { vocal: SdfNode; vest: SdfNode } {
  const y = LARYNX.vocalFoldY;
  return {
    vocal: fold(LARYNX.commissure, LARYNX.vocalProcess, 0.0075, 0.0030, 0.018, 'resp_vocal_fold', 'resp_vocal_folds'),
    vest: fold([0.0030, y + 0.0085, 0.0375], [0.0050, y + 0.0085, 0.0205], 0.0060, 0.0028, 0.016, 'airway_mucosa', 'resp_vestibular_folds'),
  };
}

/**
 * Muscular bodies of the vocal (thyroarytenoid muscle) and vestibular folds (body layer), so the
 * folds are not hollow in cut-away views. Kept medial to the thyroid laminae and in front of the
 * arytenoids.
 */
export function foldFill(): SdfNode {
  const { vocal, vest } = foldsL();
  // inside the thyroid laminae (outward normals in the xz plane, 1.9 mm inside the plates' midlines)
  const lam = (ax: number, az: number, bx: number, bz: number): SdfNode => {
    const dx = bx - ax, dz = bz - az, l = Math.hypot(dx, dz);
    let n: V3 = [dz / l, 0, -dx / l];
    // point the normal away from the airway axis (x 0, z 0.028)
    if (n[0] * ax + n[2] * (az - 0.028) < 0) n = [-n[0], 0, -n[2]];
    return S.plane(n, n[0] * ax + n[2] * az - 0.0019);
  };
  const inside = S.inter(
    lam(0.0, 0.0478, 0.0132, 0.0345),
    lam(0.0132, 0.0345, 0.0178, 0.0150),
    S.plane([0, 0, -1], -0.0165),
  );
  const left = S.inter(S.union(S.tag(vocal, 'muscle'), S.tag(vest, 'muscle')), inside);
  return S.union(left, S.mirrorX(left));
}

export function larynxLumen(): SdfNode {
  const A = { t: 'airway_mucosa' };
  const V = LARYNX.vestibule;
  const inletDir = norm([0, 0.55, -0.835]);
  const lumen = S.smooth(0.003,
    // laryngeal inlet (aditus): opens up and back into the laryngopharynx between the aryepiglottic folds
    S.ellipsoid([0, 1.5088, 0.0172], [0.0042, 0.0040, 0.0085], { ...A, l: 'resp_larynx_inlet', m: frameZ(inletDir, [0, 1, 0]) }),
    // vestibule (supraglottic space)
    S.ellipsoid(V.c, V.r, { ...A, l: 'resp_larynx_vestibule' }),
    // glottic column: the folds below cut the rima glottidis out of it
    S.box([0, 1.4835, 0.0287], [0.0062, 0.0055, 0.0105], { ...A, l: 'resp_larynx_vestibule', round: 0.003 }),
    // ventricle band between the vestibular and vocal folds (lateral recesses)
    S.ellipsoid([0, 1.4878, 0.0287], [0.0088, 0.0032, 0.0105], { ...A, l: 'resp_larynx_ventricle' }),
    // infraglottic cavity widening into the trachea
    S.ellipsoid([0, 1.4762, 0.0272], [0.0080, 0.0090, 0.0096], { ...A, l: 'resp_subglottis' }),
  );
  const { vocal: vocalL, vest: vestL } = foldsL();
  const folds = S.union(vocalL, S.mirrorX(vocalL), vestL, S.mirrorX(vestL), epiglottisShape(0.0015, 'pharynx_mucosa'));
  return S.subtract(lumen, folds, 0.0012);
}

/** Laryngeal cartilages (skeleton layer). */
export function larynxCartilages(): SdfNode {
  const C = { t: 'cartilage' };
  // the upper border stays below the hyoid bone (skeleton module, body at y ≈ 1.505)
  const yb = 1.4740, yt = 1.4992;
  const yc = (yb + yt) / 2, yh = (yt - yb) / 2;
  const plate = (a: [number, number], b: [number, number], l: string): SdfNode => {
    // vertical plate between (x,z) points a and b
    const dx = b[0] - a[0], dz = b[1] - a[1];
    const len = Math.hypot(dx, dz);
    const ex: V3 = [dx / len, 0, dz / len];
    const ez: V3 = [-ex[2], 0, ex[0]];
    return S.box([(a[0] + b[0]) / 2, yc, (a[1] + b[1]) / 2], [len / 2 + 0.0008, yh, 0.00115], { m: frame(ex, [0, 1, 0], ez), round: 0.0009, t: 'cartilage', l });
  };
  // thyroid cartilage: two laminae meeting at the laryngeal prominence (Adam's apple)
  const laminaL = S.smooth(0.003,
    plate([0.0, 0.0478], [0.0132, 0.0345], 'resp_thyroid_cartilage'),
    plate([0.0132, 0.0345], [0.0178, 0.0150], 'resp_thyroid_cartilage'),
    // superior and inferior horns (kept medial to the common carotid arteries)
    S.capsule([0.0178, yt - 0.001, 0.0152], [0.0172, 1.5080, 0.0125], 0.0014, { ...C, l: 'resp_thyroid_cartilage' }),
    S.capsule([0.0178, yb + 0.001, 0.0152], [0.0166, 1.4690, 0.0158], 0.0014, { ...C, l: 'resp_thyroid_cartilage' }),
  );
  const thyroid = S.subtract(
    S.union(laminaL, S.mirrorX(laminaL)),
    // superior thyroid notch
    S.ellipsoid([0, yt + 0.0039, 0.0478], [0.0050, 0.0075, 0.0060], { ...C, l: 'resp_thyroid_cartilage' }),
    0.0015,
  );
  // cricoid: anterior arch (ring) + tall posterior lamina ("signet ring")
  const cricoid = S.smooth(0.003,
    S.torus([0, 1.4712, 0.0268], 0.0113, 0.0019, { ...C, l: 'resp_cricoid', axis: norm([0, 0.97, 0.24]) }),
    S.box([0, 1.4815, 0.0124], [0.0092, 0.0105, 0.0020], { ...C, l: 'resp_cricoid', round: 0.0015 }),
  );
  // arytenoids on the upper border of the lamina, vocal processes forward into the vocal folds
  const aryL = S.smooth(0.0015,
    S.ellipsoid([0.0060, 1.4965, 0.0160], [0.0028, 0.0050, 0.0026], { ...C, l: 'resp_arytenoid' }),
    S.cone([0.0060, 1.4985, 0.0158], [0.0056, 1.5045, 0.0146], 0.0020, 0.0010, { ...C, l: 'resp_arytenoid' }),
    S.capsule([0.0058, 1.4925, 0.0175], add(LARYNX.vocalProcess, [0.0012, 0, 0.0004]), 0.0010, { ...C, l: 'resp_arytenoid' }),
  );
  return S.union(
    thyroid,
    cricoid,
    aryL, S.mirrorX(aryL),
    epiglottisShape(0.0007, 'cartilage', 0.0012),
  );
}
