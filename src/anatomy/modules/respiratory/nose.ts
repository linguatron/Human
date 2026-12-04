/**
 * External nose openings → nasal vestibule → nasal cavity (two halves separated by the septum)
 * with inferior / middle / superior conchae protruding from the lateral wall.
 *
 * Everything is authored for the LEFT half (x > 0) and mirrored. The cavity of each half is a
 * rounded box clipped by tilted planes (roof under the skull base / cribriform plate, nasal
 * dorsum in front, lateral wall converging upwards); conchae are subtracted from it.
 *
 * Constraints: the cavity stays under the skull-base keep-out of the skeleton module (orbital plates,
 * cribriform plate, sphenoid). Only the olfactory cleft (OLFACTORY_CLEFT) reaches up to the
 * cribriform plate: 1.5 mm of bone + the mucosa under its cranial surface (skull.ts CRIBRIFORM_Y).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { frameZ, frame, norm } from '../../../sdf/math';
import { HEAD, AIRWAY } from '../../landmarks';
import { add, mul, cross } from './util';
import { frontonasalFunnelL } from './frontalSinus';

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

/**
 * Olfactory cleft (left half): the narrow top of the cavity between the septum and the superior
 * concha / the medial wall of the ethmoid labyrinth. Its lateral wall passes through `x` at `baseY`
 * (the top of the superior concha) and leans medially by `taper` (dx/dy): a slit beside the septum
 * (NOSE.septumHalf) 3 mm wide at its base, 2.4 mm under the roof. The roof `roofY` lies 1.5 mm
 * under the bony cribriform plate (skeleton/skull.ts carves the bony cleft 1.5 mm wider and higher;
 * the plate's cranial surface CRIBRIFORM_Y = 1.6415 carries the olfactory bulbs) and is lined by the
 * olfactory mucosa (the 2 mm airway wall). Behind, the roof slopes down to the face of the sphenoid along
 * y = backY + backSlope · (z − backZ); in front the cleft opens into the upper cavity behind the
 * nasal bones (roofSlope).
 */
export const OLFACTORY_CLEFT = { x: 0.0042, baseY: 1.627, taper: 0.05, roofY: 1.6385, backZ: 0.035, backY: 1.6095, backSlope: 1.9 };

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
  // olfactory cleft: a slit beside the septum rising from the roof to just under the cribriform
  // plate (rounded top, its lateral wall blended into the roof)
  const C = OLFACTORY_CLEFT, O = { t: 'nasal_mucosa', l: 'resp_olfactory' };
  const cleft = S.smoothInter(0.0010,
    halfSpace([1, C.taper, 0], [C.x, C.baseY, 0], O),
    halfSpace([0, 1, 0], [0, C.roofY, 0], O),
    halfSpace([0, 1, -C.backSlope], [0, C.backY, C.backZ], O),
  );
  const roof = S.smooth(0.0015, S.union(roofFlat, roofSlope), cleft);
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

/**
 * Naris shape (left): half axes across (x) / along (towards the tip) / along the inward normal, and
 * the turn of its long axis about the normal: the front end points medially (the nostrils converge
 * towards the tip in the basal view), which leaves the lateral alar rim ≥ 2 mm thick.
 */
const NARIS = { r: [0.0031, 0.0049, 0.0066] as V3, turn: 0.33 };
/**
 * Rounded nostril margin. The naris ends NARIS_OUT outside the nose base plane (it used to reach
 * 4.5 mm out) and is smooth-unioned (radius RIM.k) with a flat lens of free space just outside the
 * base: its apex lies RIM.gap below the base plane, RIM.ahead in front of the naris centre, and it
 * curves away from the base faster than the skin around the opening leaves it (alar base, tip lobule),
 * so it cuts the skin only within ≈ 1 mm of the margin (a hard slab there left creases and steps).
 * The blend carves a fillet into the corner where the base meets the naris wall: the alar rim, the
 * soft triangle and the columella footplate end in a round margin, ≥ 2.3 mm thick, instead of a knife
 * edge (0.3 mm at the alar rim before; it meshed as a jagged, thickened line up close). Behind the
 * naris the skin rises into the nasolabial corner; there the blend truncates the sill ridge (a 25–40°
 * wedge before). The lens does not reach that far back: it would notch the corner. The body hull is
 * not carved: the vestibule keeps its depth below the skin, which darkens the nostrils seen from
 * outside (render/cavity.ts hull depth).
 */
const NARIS_OUT = 0.0008;
const RIM = { k: 0.0026, gap: 0.0003, lens: [0.0065, 0.0075, 0.0030] as V3, ahead: 0.0015 };

/** Left naris frame: centre on the skin, inward normal u, long axis w (towards the tip, turned medially). */
function narisFrame(): { N: V3; u: V3; w: V3; m: ReturnType<typeof frameZ> } {
  const N = HEAD.nostrilL;
  const u = NOSE.inward; // up (& slightly back): normal of the nostril plane
  const w0: V3 = norm(cross([1, 0, 0], u)); // in the nostril plane, pointing towards the nose tip
  const c = Math.cos(NARIS.turn), s = Math.sin(NARIS.turn);
  const w: V3 = norm([-s, c * w0[1], c * w0[2]]); // front end turned medially (−x for the left side)
  return { N, u, w, m: frameZ(u, w) };
}

/** Left nostril + vestibule + internal nasal valve. */
function vestibuleL(): SdfNode {
  const T = { t: 'skin', l: 'resp_nasal_vestibule' };
  const { N, u, w, m } = narisFrame();
  const out = HEAD.nostrilDir;
  const naris = S.smooth(RIM.k,
    // naris: teardrop-ish ellipse elongated towards the tip, centred 1 mm above the base plane
    S.smoothInter(0.0008,
      S.ellipsoid(add(N, mul(u, 0.0010)), NARIS.r, { ...T, m }),
      halfSpace(out, add(N, mul(out, NARIS_OUT)), T),
    ),
    // free space just outside the base around the opening (its blend rounds the margin)
    S.ellipsoid(add(add(N, mul(out, RIM.gap + RIM.lens[2])), mul(w, RIM.ahead)), RIM.lens, { ...T, m }),
  );
  // the vestibule itself turns from the naris up and back towards the internal valve (its axis is
  // steeper than the nose base; along the nostril normal its dome would reach the skin of the lobule)
  const V = NOSE.valve;
  const uv: V3 = norm([V[0] - N[0], V[1] - N[1], V[2] - N[2]]);
  const mv = frameZ(uv, norm(cross([1, 0, 0], uv)));
  return S.smooth(0.003,
    naris,
    // vestibule widens slightly inside the ala
    S.ellipsoid(add(N, mul(uv, 0.0068)), [0.0042, 0.0058, 0.0050], { ...T, m: mv }),
    // internal nasal valve (limen nasi): tall narrow slit into the cavity
    S.ellipsoid(NOSE.valve, [0.0034, 0.0075, 0.0045], { t: 'nasal_mucosa', l: 'resp_nasal_cavity' }),
  );
}

/** Both nasal cavity halves with the septum, as one lumen subtree. */
export function noseLumen(): SdfNode {
  const C = NOSE;
  const cav = S.smooth(0.0015,
    S.subtract(cavityHalfL(), S.union(
      concha(C.conchaInf.c, C.conchaInf.r, 0.03, 'resp_concha_inf'),
      concha(C.conchaMid.c, C.conchaMid.r, C.conchaMid.tilt, 'resp_concha_mid'),
      concha(C.conchaSup.c, C.conchaSup.r, C.conchaSup.tilt, 'resp_concha_sup'),
    ), 0.0018),
    // the frontonasal duct opens into the front of the middle meatus through a smooth funnel
    frontonasalFunnelL(),
  );
  const half = S.smooth(0.003, cav, vestibuleL());
  const both = S.union(half, S.mirrorX(half));
  // nasal septum: a 2.4 mm midline plate from the columella back to the choanae (vomer edge)
  const septum = S.box([0, 1.611, 0.0655], [C.septumHalf, 0.034, 0.0345], { t: 'nasal_mucosa', l: 'resp_nasal_septum' });
  return S.subtract(both, septum);
}
