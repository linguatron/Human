/**
 * External nose openings → nasal vestibule → nasal cavity (two halves separated by the septum)
 * with inferior / middle / superior conchae protruding from the lateral wall.
 *
 * Everything is authored for the LEFT half (x > 0) and mirrored. The cavity of each half is a
 * rounded box clipped by tilted planes (roof under the skull base / cribriform plate, nasal
 * dorsum in front, lateral wall converging upwards); conchae are subtracted from it.
 *
 * Constraints (see landmarks): the roof must stay ≥ ~10 mm below the brain envelope so the skull
 * base is not carved (brain floor ≈ 1.6225 at z 0…0.04, 1.628 at z 0.05, 1.6345 at 0.06, 1.647 at 0.07).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { frameZ, frame, norm } from '../../../sdf/math';
import { HEAD, AIRWAY } from '../../landmarks';
import { add, mul, cross } from './util';

/** Exported geometry parameters (used by POIs / paths). */
export const NOSE = {
  /** Inward direction through the nostril (opposite of HEAD.nostrilDir). */
  inward: mul(HEAD.nostrilDir, -1) as V3,
  /** Start of the left nostril lumen, ~4.5 mm outside the skin. */
  startL: add(HEAD.nostrilL, mul(HEAD.nostrilDir, 0.0045)) as V3,
  /** Septum half thickness. */
  septumHalf: 0.0012,
  /** Nasal floor (upper surface of the hard palate): level with the alar base / nostrils. */
  floorY: AIRWAY.nasalCavity.yMin + 0.0025,
  /** Lumen roof of the box (the roof planes clip it further). */
  topY: 1.6411,
  backZ: 0.031,
  /** Internal nasal valve (limen nasi) between the vestibule and the cavity proper (left). */
  valve: [0.0072, 1.6005, 0.0955] as V3,
  /** Inferior concha (left): centre / radii. Meatuses under the conchae ≈ 3.5–4 mm high. */
  conchaInf: { c: [0.0112, 1.6005, 0.0615] as V3, r: [0.0065, 0.0042, 0.0285] as V3 },
  conchaMid: { c: [0.0110, 1.6125, 0.0625] as V3, r: [0.0063, 0.0042, 0.0225] as V3, tilt: 0.21 },
  conchaSup: { c: [0.0092, 1.6245, 0.0640] as V3, r: [0.0045, 0.0030, 0.0125] as V3, tilt: 0.3 },
};

/** Half-space solid where dot(p, n) < o, built from a point on the plane and the OUTWARD normal. */
function halfSpace(n: V3, p: V3, tags?: { t?: string; l?: string }): SdfNode {
  const nn = norm(n);
  return S.plane(nn, nn[0] * p[0] + nn[1] * p[1] + nn[2] * p[2], tags);
}

/** Left nasal cavity half (lumen, before the septum cut). */
function cavityHalfL(): SdfNode {
  const T = { t: 'nasal_mucosa', l: 'resp_nasal_cavity' };
  // bounding rounded box: x 0.0003…0.0150, y floor…1.641, z 0.026…0.097 (overlaps the nasopharynx)
  const yc = (NOSE.floorY + NOSE.topY) / 2, yh = (NOSE.topY - NOSE.floorY) / 2;
  const bx = S.box([0.00765, yc, 0.0615], [0.00735, yh, 0.0355], { ...T, round: 0.003 });
  // roof: flat under the sphenoid (y < 1.6095) OR sloped up towards the cribriform plate
  const roofFlat = halfSpace([0, 1, 0], [0, 1.6095, 0], { t: 'nasal_mucosa', l: 'resp_olfactory' });
  // sloped plane through (z 0.045, y 1.6095) and (z 0.075, y 1.637): outward normal (0, 1, -0.917)
  const roofSlope = halfSpace([0, 1, -0.917], [0, 1.6095, 0.045], { t: 'nasal_mucosa', l: 'resp_olfactory' });
  const roof = S.union(roofFlat, roofSlope);
  // nasal dorsum (front-top): through (z 0.079, y 1.640) and (z 0.093, y 1.612) — stays behind the
  // narrow bony bridge of the nose (nasal bones ≈ 1.646 → 1.629)
  const dorsum = halfSpace([0, 1, 2.0], [0, 1.640, 0.079], T);
  // front of the floor: keeps the cavity behind the skin of the upper lip / columella base
  const frontFloor = halfSpace([0, -0.45, 1], [0, NOSE.floorY + 0.0035, 0.0915], T);
  // lateral wall converging upwards above y 1.612: x + 0.25 (y - 1.612) < 0.0148
  const lateral = halfSpace([1, 0.25, 0], [0.0148, 1.612, 0], T);
  // front: the cavity narrows towards the piriform aperture / nasal valve: x + 0.6 (z - 0.082) < 0.0148
  const aperture = halfSpace([1, 0, 0.6], [0.0148, 0, 0.082], T);
  return S.smoothInter(0.0025, bx, roof, dorsum, frontFloor, lateral, aperture);
}

function concha(c: V3, r: V3, tilt: number, label: string, t = 'nasal_mucosa', shrink = 0): SdfNode {
  // long axis along z, rising anteriorly by `tilt` (dy/dz)
  const ez = norm([0, tilt, 1]);
  const ey = norm(cross(ez, [1, 0, 0]));
  const ex = cross(ey, ez);
  return S.ellipsoid(c, [r[0] - shrink, r[1] - shrink, r[2] - shrink], { m: frame(ex, ey, ez), t, l: label });
}

/**
 * Bony cores of the conchae (skeleton layer). The airway wall only covers 2 mm around the lumen,
 * so thicker conchae would otherwise be hollow in cut-away views.
 */
export function conchaeBones(): SdfNode {
  const C = NOSE;
  const sh = 0.0009;
  const left = S.union(
    concha(C.conchaInf.c, C.conchaInf.r, 0.03, 'resp_concha_inf', 'bone', sh),
    concha(C.conchaMid.c, C.conchaMid.r, C.conchaMid.tilt, 'resp_concha_mid', 'bone', sh),
    concha(C.conchaSup.c, C.conchaSup.r, C.conchaSup.tilt, 'resp_concha_sup', 'bone', sh),
  );
  return S.union(left, S.mirrorX(left));
}

/** Left nostril + vestibule + internal nasal valve. */
function vestibuleL(): SdfNode {
  const N = HEAD.nostrilL;
  const u = NOSE.inward; // up (& slightly back): normal of the nostril plane
  const w: V3 = norm(cross([1, 0, 0], u)); // in the nostril plane, pointing towards the nose tip
  const T = { t: 'skin', l: 'resp_nasal_vestibule' };
  const m = frameZ(u, w);
  // the vestibule itself turns from the naris up and back towards the internal valve (its axis is
  // steeper than the nose base; along the nostril normal its dome would reach the skin of the lobule)
  const V = NOSE.valve;
  const uv: V3 = norm([V[0] - N[0], V[1] - N[1], V[2] - N[2]]);
  const mv = frameZ(uv, norm(cross([1, 0, 0], uv)));
  return S.smooth(0.003,
    // naris: elongated towards the tip, starts ~4.5 mm outside the skin
    S.ellipsoid(add(N, mul(u, 0.0010)), [0.0033, 0.0049, 0.0066], { ...T, m }),
    // vestibule widens slightly inside the ala
    S.ellipsoid(add(N, mul(uv, 0.0068)), [0.0042, 0.0058, 0.0050], { ...T, m: mv }),
    // internal nasal valve (limen nasi): tall narrow slit into the cavity
    S.ellipsoid(NOSE.valve, [0.0034, 0.0075, 0.0045], { t: 'nasal_mucosa', l: 'resp_nasal_cavity' }),
  );
}

/** Both nasal cavity halves with the septum, as one lumen subtree. */
export function noseLumen(): SdfNode {
  const C = NOSE;
  const cav = S.subtract(cavityHalfL(), S.union(
    concha(C.conchaInf.c, C.conchaInf.r, 0.03, 'resp_concha_inf'),
    concha(C.conchaMid.c, C.conchaMid.r, C.conchaMid.tilt, 'resp_concha_mid'),
    concha(C.conchaSup.c, C.conchaSup.r, C.conchaSup.tilt, 'resp_concha_sup'),
  ), 0.0018);
  const half = S.smooth(0.003, cav, vestibuleL());
  const both = S.union(half, S.mirrorX(half));
  // nasal septum: a 2.4 mm midline plate from the columella back to the choanae (vomer edge)
  const septum = S.box([0, 1.611, 0.0655], [C.septumHalf, 0.034, 0.0345], { t: 'nasal_mucosa', l: 'resp_nasal_septum' });
  return S.subtract(both, septum);
}
