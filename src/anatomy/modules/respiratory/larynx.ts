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

/**
 * Epiglottis: from the petiole (inside the thyroid angle) up and back to the free tip, which stands
 * ≈ 6 mm above the shared landmark AIRWAY.epiglottisTip and 2 mm further back: the leaf rises free
 * behind the tongue root (valleculae in front of it), above the laryngeal inlet.
 */
const EPI_BASE: V3 = [0, 1.4970, 0.0368];
export const EPI_TIP: V3 = [0, AIRWAY.epiglottisTip[1] + 0.0060, AIRWAY.epiglottisTip[2] - 0.0020]; // [0, 1.536, 0.019]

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

/**
 * Left vocal and vestibular folds (shared by the lumen cut and the muscular filling). The body of the
 * vocal fold is pink mucosa; only a band along its free edge (the vocal ligament under the mucosa) is
 * pearly white. The vestibular fold stands a little wider than the vocal fold and bulges into the lumen,
 * with the ventricle as a dark slit between the two.
 */
function foldsL(): { vocal: SdfNode; vest: SdfNode; edge: SdfNode } {
  const y = LARYNX.vocalFoldY;
  // the white band: a flat wedge with a straight free edge, 0.3–0.4 mm medial of the body's (it sets the width
  // of the rima glottidis), whose upper face runs into that of the body ≈ 2 mm beside the edge; on into the
  // front wall, where both folds meet at the commissure, and back into the arytenoid
  const a = add(LARYNX.commissure, [0.0004, 0, -0.0010]), b = add(LARYNX.vocalProcess, [0.0005, 0, 0]);
  const dir = norm(sub(b, a));
  let nl = norm(cross([0, 1, 0], dir));
  if (nl[0] < 0) nl = mul(nl, -1) as V3;
  const m = frame(nl, [0, 1, 0], dir), T = { t: 'resp_vocal_fold', l: 'resp_vocal_folds', m };
  const free = add(mul(add(a, b), 0.5), mul(nl, -EDGE_IN));
  const edge = S.smoothInter(0.0006,
    S.ellipsoid(add(free, mul(nl, 0.0034)), [0.0034, 0.0021, 0.060], T),
    S.box(add(add(free, mul(nl, 0.0006)), mul(dir, -0.0009)), [0.0015, 0.0030, 0.0118], T));
  return {
    vocal: fold(LARYNX.commissure, LARYNX.vocalProcess, 0.0075, 0.0030, 0.018, 'airway_mucosa', 'resp_vocal_folds'),
    edge,
    vest: fold([0.0018, y + 0.0085, 0.0375], [0.0037, y + 0.0085, 0.0205], 0.0060, 0.0035, 0.016, 'airway_mucosa', 'resp_vestibular_folds'),
  };
}
/** The free edge of the vocal fold: this far medial of the line commissure → vocal process moved into the fold (foldsL()). */
const EDGE_IN = 0.0008;

/**
 * Laryngeal inlet (aditus): a large oblique oval facing up and back into the laryngopharynx, from the
 * free edge of the epiglottis in front down to the interarytenoid notch behind (≈ 2 cm long, ≈ 1.3 cm
 * wide). `dir` = its long axis (front-top → back-bottom reversed: up and forwards).
 */
export const ADITUS = {
  front: [0, 1.5225, 0.0255] as V3,
  back: [0, 1.5035, 0.0125] as V3,
  halfWidth: 0.0065,
  /** half-depth of the inlet ellipsoid across the opening; it reaches `sink` into the vestibule */
  depth: 0.0060,
  sink: 0.0015,
};

/**
 * Aryepiglottic folds (left; mirrored): mucosal ridges from the lateral edge of the epiglottis down and
 * back to the apex of the arytenoid, with the corniculate tubercle at their back end — they bound the
 * inlet at the sides and separate it from the piriform recesses. Subtracted from the pharynx and the
 * larynx lumens alike (solid ridges standing in the airway).
 */
export function aryepiglotticFoldL(): SdfNode {
  const T = { t: 'pharynx_mucosa', l: 'resp_aryepiglottic_fold' };
  return S.smooth(0.0015,
    S.tube([[0.0082, 1.5200, 0.0262], [0.0078, 1.5130, 0.0205], [0.0066, 1.5070, 0.0158]], [0.0016, 0.0019, 0.0021], { ...T, smooth: 3 }),
    // corniculate (and cuneiform) tubercle over the apex of the arytenoid
    S.ellipsoid([0.0052, 1.5055, 0.0138], [0.0024, 0.0028, 0.0024], T),
  );
}

/**
 * Muscular bodies of the vocal (thyroarytenoid muscle) and vestibular folds (body layer), so the
 * folds are not hollow in cut-away views. Kept medial to the thyroid laminae and in front of the
 * arytenoids.
 */
export function foldFill(): SdfNode {
  const { vocal, vest } = foldsL();
  // inside the thyroid lamina (1.9 mm inside its mid-surface)
  const inside = S.inter(
    S.cylinder([LAMINA.cx, 1.45, LAMINA.cz], [LAMINA.cx, 1.53, LAMINA.cz], LAMINA.r - 0.0019),
    S.plane([0, 0, -1], -0.0165),
  );
  const left = S.inter(S.union(S.tag(vocal, 'muscle'), S.tag(vest, 'muscle')), inside);
  return S.union(left, S.mirrorX(left));
}

export function larynxLumen(): SdfNode {
  const A = { t: 'airway_mucosa' };
  const V = LARYNX.vestibule;
  const D = ADITUS;
  const ax = norm(sub(D.front, D.back));
  // centre: midway along the opening, sunk a little into the larynx (forwards-down across the opening)
  const across = norm(cross(ax, [1, 0, 0]));
  const mid = add(mul(add(D.front, D.back), 0.5), mul(across[1] < 0 ? across : mul(across, -1), D.sink)) as V3;
  const half = Math.hypot(D.front[1] - D.back[1], D.front[2] - D.back[2]) / 2;
  const lumen = S.smooth(0.003,
    // laryngeal inlet (aditus): the oblique oval behind the epiglottis, open up and back into the
    // laryngopharynx between the aryepiglottic folds
    S.ellipsoid(mid, [D.halfWidth, D.depth, half + 0.0015], { ...A, l: 'resp_larynx_inlet', m: frameZ(ax, [0, 1, 0]) }),
    // vestibule (supraglottic space)
    S.ellipsoid(V.c, V.r, { ...A, l: 'resp_larynx_vestibule' }),
    // glottic column: the folds below cut the rima glottidis out of it
    S.box([0, 1.4835, 0.0287], [0.0062, 0.0055, 0.0105], { ...A, l: 'resp_larynx_vestibule', round: 0.003 }),
    // ventricle between the vestibular and vocal folds: a lateral recess on each side, deep enough to
    // show as a dark slit between the two pairs of folds
    S.ellipsoid([0, 1.4878, 0.0287], [0.0110, 0.0032, 0.0105], { ...A, l: 'resp_larynx_ventricle' }),
    // infraglottic cavity widening into the trachea
    S.ellipsoid([0, 1.4762, 0.0272], [0.0080, 0.0090, 0.0096], { ...A, l: 'resp_subglottis' }),
  );
  const { vocal, vest: vestL, edge } = foldsL();
  // the white band fades into the pink body where their upper faces meet: a hard union switched the colour
  // per mesh vertex, a saw-tooth along the grid
  const vocalL = S.smooth(0.0009, vocal, edge);
  const ae = aryepiglotticFoldL();
  const folds = S.union(
    vocalL, S.mirrorX(vocalL), vestL, S.mirrorX(vestL),
    ae, S.mirrorX(ae), epiglottisShape(0.0015, 'pharynx_mucosa'),
  );
  return S.subtract(lumen, folds, 0.0012);
}

/**
 * Left lamina of the thyroid cartilage in plan: the arc of a circle about (cx, cz) from the laryngeal
 * prominence (0, 0.0478) through (0.0132, 0.0345) to the posterior border (0.0178, 0.0150).
 */
const LAMINA = { cx: -0.01785, cz: 0.01688, r: 0.0357 };

/** Laryngeal cartilages (skeleton layer). */
export function larynxCartilages(): SdfNode {
  const C = { t: 'cartilage' };
  const T = { ...C, l: 'resp_thyroid_cartilage' };
  // thyroid cartilage: two curved laminae meeting at the laryngeal prominence (Adam's apple). The upper
  // border (below the hyoid bone, skeleton module, body at y ≈ 1.505) dips to the notch in front, arches
  // and falls to the superior horn; the lower border is a shallow arch.
  const yb = 1.4752, yt = 1.4996, zm = 0.0300, H = 0.00115;
  const across = (y: number, r: number) => S.cylinder([-0.03, y, zm], [0.05, y, zm], r, T);
  const at = (deg: number, y: number, d: number): V3 => {
    const a = (deg * Math.PI) / 180;
    return [LAMINA.cx + (LAMINA.r + d) * Math.cos(a), y, LAMINA.cz + (LAMINA.r + d) * Math.sin(a)];
  };
  const plate = S.smoothInter(0.0014,
    S.shell(S.cylinder([LAMINA.cx, 1.44, LAMINA.cz], [LAMINA.cx, 1.54, LAMINA.cz], LAMINA.r, T), H),
    across(yt - 0.055, 0.055), S.neg(across(yb - 0.075, 0.075)), S.plane([0, 0, -1], -0.0140, T),
  );
  const laminaL = S.smooth(0.0025,
    S.inter(plate, S.plane([-1, 0, 0], 0.0012, T)),
    // oblique line: a low ridge from the root of the superior horn down and forward
    S.tube([at(3, 1.4960, H), at(12, 1.4905, H), at(21, 1.4845, H), at(29, 1.4790, H)], [0.0006, 0.0010, 0.0010, 0.0005], T),
    // superior and inferior horns (kept medial to the common carotid arteries)
    S.cone([0.0174, yt - 0.0030, 0.0154], [0.0172, 1.5080, 0.0125], 0.0021, 0.0013, T),
    S.cone([0.0174, yb + 0.0005, 0.0156], [0.0166, 1.4690, 0.0158], 0.0020, 0.0013, T),
  );
  const thyroid = S.subtract(
    S.smooth(0.0020, laminaL, S.mirrorX(laminaL),
      S.ellipsoid([0, 1.4895, 0.0478], [0.0018, 0.0052, 0.0022], T)),
    // superior thyroid notch
    S.ellipsoid([0, yt + 0.0032, 0.0478], [0.0062, 0.0105, 0.0100], T),
    0.0020,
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
