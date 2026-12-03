/**
 * DEV TOOL (not imported by the app): the peritoneal space the jejunum/ileum CENTRELINE may occupy,
 * on top of field.ts (which keeps the tube clear of every modelled organ, vessel, bone and nerve).
 * The model has no muscles and no mesenteries, so these bounds stand in for them:
 *
 *  - posterior parietal peritoneum: the loops lie in front of the great vessels and the root of the
 *    mesentery (centreline z ≥ −4 mm near the midline); in the right and left infracolic spaces,
 *    lateral to the vessels, they reach back to the posterior abdominal wall — psoas with the ureter
 *    on it and the lower poles of the kidneys (z ≥ −32 mm; the field keeps them clear of the ureters
 *    and kidneys) — but never behind the ascending / descending colon (paracolic gutters, flanks);
 *  - transverse mesocolon: below it (y ≤ 1.008) in front; behind the transverse colon, below the
 *    left kidney and lateral to the duodenojejunal flexure, the left infracolic space rises to
 *    y ≈ 1.052, ≈ 1 cm under the root of the mesocolon at the lower border of the pancreas (first
 *    jejunal loops);
 *  - lateral: medial to the colon frame (|x| ≤ 88 mm), a little further out in front of the ascending
 *    and descending colon (|x| ≤ 98 mm at z ≥ 35 mm: loops overlapping the colon from the front);
 *    below the pelvic brim (an oblique band: the inlet is lower in front) the true pelvis narrows
 *    (|x| ≤ 55 mm): the loops stay medial to the external iliac vessels and never reach the
 *    iliopsoas / thigh region.
 *
 * `margin(p, free)` > 0 inside; `clamp(p, free)` projects a point back (small violations only);
 * `free` = beyond the pinned exit from the duodenojejunal flexure (the top bound applies only there).
 */
import type { V3 } from '../../../../sdf/types';

const sstep = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export const SI_CAVITY = {
  /** Posterior bound of the centreline near the midline and in the infracolic spaces. */
  zMid: -0.004,
  zLat: -0.032,
  /** Lateral bound above the pelvic brim and in the true pelvis. */
  xMax: 0.088,
  xPelvis: 0.055,
  /** In front of the ascending / descending colon (z ≥ zFront) the loops may reach further out. */
  xFront: 0.098,
  zFront: [0.015, 0.035] as [number, number],
  /** Pelvic brim: y at z = 0 and its slope (the inlet plane tilts forwards: lower in front). */
  brimY: 0.925,
  brimSlope: -0.4,
  brimBand: 0.02,
  /** Transverse mesocolon (y) in front, and the top of the left infracolic recess. */
  yTop: 1.008,
  yRecess: 1.052,
};

/** Posterior bound z(x) of the centreline. */
export function zBack(x: number): number {
  const C = SI_CAVITY;
  const ax = Math.abs(x);
  // lateral to the great vessels (|x| > 20–35 mm) down to the posterior wall; back out in front of
  // the colon (|x| 70–85 mm)
  const w = sstep(0.020, 0.035, ax) * (1 - sstep(0.068, 0.084, ax));
  return C.zMid + (C.zLat - C.zMid) * w;
}

/** Lateral bound |x| ≤ xLim(y, z). */
export function xLim(y: number, z: number): number {
  const C = SI_CAVITY;
  const yb = C.brimY + C.brimSlope * z;
  const above = sstep(yb - C.brimBand, yb + C.brimBand, y);
  const front = sstep(C.zFront[0], C.zFront[1], z) * sstep(yb + C.brimBand, yb + 2 * C.brimBand, y);
  return C.xPelvis + (C.xMax - C.xPelvis) * above + (C.xFront - C.xMax) * front;
}

/** Top bound y(x, z): the left infracolic recess behind the transverse colon, else the mesocolon. */
export function yTop(x: number, z: number): number {
  const C = SI_CAVITY;
  const w = sstep(0.036, 0.050, x) * (1 - sstep(0.012, 0.030, z));
  return C.yTop + (C.yRecess - C.yTop) * w;
}

/** Signed margin of a centreline point inside the bounds (negative = outside). */
export function margin(p: V3, free: boolean): number {
  let m = Math.min(p[2] - zBack(p[0]), xLim(p[1], p[2]) - Math.abs(p[0]));
  if (free) m = Math.min(m, yTop(p[0], p[2]) - p[1]);
  return m;
}

/** Project a point back inside the bounds (axis by axis; exact for small violations). */
export function clamp(p: V3, free: boolean): void {
  const zb = zBack(p[0]);
  if (p[2] < zb) p[2] = zb;
  const xl = xLim(p[1], p[2]);
  if (p[0] > xl) p[0] = xl;
  if (p[0] < -xl) p[0] = -xl;
  if (free) {
    const yt = yTop(p[0], p[2]);
    if (p[1] > yt) p[1] = yt;
  }
}

/** Unit direction pointing back inside the nearest violated bound (soft push), scaled by depth. */
export function push(p: V3, free: boolean, band: number, out: V3): void {
  out[0] = out[1] = out[2] = 0;
  const dz = p[2] - zBack(p[0]);
  if (dz < band) out[2] += band - dz;
  const dx = xLim(p[1], p[2]) - Math.abs(p[0]);
  if (dx < band) out[0] -= Math.sign(p[0]) * (band - dx);
  if (free) {
    const dy = yTop(p[0], p[2]) - p[1];
    if (dy < band) out[1] -= band - dy;
  }
}
