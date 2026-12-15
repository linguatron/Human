/**
 * External nose openings → nasal vestibule → nasal cavity (two halves separated by the septum)
 * with inferior / middle / superior conchae protruding from the lateral wall.
 *
 * Everything is authored for the LEFT half (x > 0) and mirrored. The cavity of each half is a
 * rounded box clipped by tilted planes (roof under the skull base / cribriform plate, nasal
 * dorsum in front, lateral wall converging upwards) with a transversely concave floor that lies lower
 * than the nasal sill of the vestibule; the conchae
 * (curled plates hanging from the lateral wall, see Concha) are subtracted from it, so each meatus is
 * a rounded channel overhung by its concha. The septum is a smooth plate meeting floor and roof in
 * rounded grooves.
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
  /** Conchae (left), see Concha. */
  conchaInf: {
    c: [0.0097, 1.6020, 0.0600], len: 0.0265, tilt: 0.03, body: [0.0042, 0.0046],
    lam: { d: [0.0055, 0.0040], r: [0.0062, 0.0026] }, meatus: { d: [0.0057, -0.0018], r: [0.0047, 0.0031] },
  } as Concha,
  conchaMid: {
    c: [0.0092, 1.6135, 0.0605], len: 0.0225, tilt: 0.21, body: [0.0038, 0.0042],
    lam: { d: [0.0045, 0.0036], r: [0.0050, 0.0024] }, meatus: { d: [0.0050, -0.0016], r: [0.0040, 0.0026] },
  } as Concha,
  conchaSup: {
    c: [0.0080, 1.6245, 0.0610], len: 0.0115, tilt: 0.30, body: [0.0030, 0.0030],
    lam: { d: [0.0035, 0.0026], r: [0.0040, 0.0018] }, meatus: { d: [0.0038, -0.0012], r: [0.0030, 0.0020] },
  } as Concha,
  /** Lateral recess of the inferior meatus (the medial wall of the maxilla bulges out under the concha). */
  meatusInfRecess: { c: [0.0135, 1.5985, 0.0590] as V3, r: [0.0032, 0.0040, 0.0230] as V3 },
  /** Transverse curvature of the nasal floor: radius of the floor's cylinder, lowest at x = floorX
   *  (≈ 1.8 mm higher at the septum, ≈ 2.6 mm where it curves up into the lateral wall). */
  floorR: 0.012,
  floorX: 0.0075,
  /** The floor of the cavity proper lies lower than the nasal sill: behind the sill it drops by ≈ 2 mm
   *  (`depth` + the rounding of the floor) from z0 back to the choanae (z1), with rounded ends (k). A
   *  level flight over the sill (nose_entry, W) then glides through the inferior meatus between the
   *  floor and the concha instead of skimming the floor at a fraction of a millimetre. */
  floorDip: { depth: 0.0014, z0: 0.0885, z1: 0.030, k: 0.006 },
};

/**
 * A nasal concha (left) as a curled, scroll-like plate hanging from the lateral wall, in a local frame
 * whose long axis rises anteriorly by `tilt` (dy/dz); offsets/radii are [lateral, up] in that frame:
 * - `body`: the thick convex medial part (radii across / height), half-length `len`;
 * - `lam`: the attachment lamina, a flat lens from the top of the body into the lateral wall;
 * - `meatus`: the vault of the meatus under the concha, hollowed out of the lateral underside of the
 *   body and lamina — what remains of the body hangs down medially as a free border curled laterally
 *   (≈ 1 mm lip), so the meatus is a rounded channel overhung by the concha, open medially below the
 *   free border into the common meatus.
 */
export interface Concha {
  c: V3; len: number; tilt: number; body: [number, number];
  lam: { d: [number, number]; r: [number, number] };
  meatus: { d: [number, number]; r: [number, number] };
}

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

/**
 * Choana (left): the posterior opening of the nasal cavity half into the nasopharynx, a vertical oval
 * ≈ 13 × 24 mm, from the nasal floor (the posterior edge of the hard palate) up to the body of the
 * sphenoid, as high as the posterior cavity in front of it (POSTERIOR_ROOF). The cavity half ends at
 * the plane z = `cavityEnd` (where the septum, i.e. the vomer, ends); the nasopharynx ends at `frontZ`
 * (pharynx.ts), whose vault rises behind the choanae to their upper border. In the ≈ 3.5 mm thick frame
 * between them — the body of the sphenoid above, the medial pterygoid plate laterally, the posterior
 * edge of the hard palate below (flush with the nasal floor), the free posterior edge of the vomer
 * medially (≈ 2 mm thick) — only the oval passage is open: an ellipsoid elongated along z through the
 * frame, its rims rounded by the blends on both sides.
 */
export const CHOANA = { c: [0.0078, 1.6024, 0.0293] as V3, r: [0.0064, 0.0122, 0.0085] as V3, cavityEnd: 0.031, frontZ: 0.0275, k: 0.0022 };
/**
 * Roof of the posterior nasal cavity, under the body of the sphenoid: flat at `y` from the choanae
 * forward to `z0` (≈ 25 mm above the floor of the inferior meatus), then rising forward by `rise`
 * (dy/dz) over the posterior end of the middle concha — the superior meatus and the sphenoethmoidal
 * recess above it stay ≥ 2.5 mm high instead of a slit — until the slope up to the cribriform plate
 * takes over (z ≈ 61 mm). The bony cavity (skeleton/skull.ts) keeps its roof 2.5 mm higher.
 */
export const POSTERIOR_ROOF = { y: 1.6160, z0: 0.038, rise: 0.35 };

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
  // roof: flat under the sphenoid (POSTERIOR_ROOF; respiratory mucosa, not olfactory), rising gently over
  // the posterior end of the middle concha, OR sloped up towards the cribriform plate
  const PR = POSTERIOR_ROOF;
  const roofFlat = S.union(
    halfSpace([0, 1, 0], [0, PR.y, 0], T),
    halfSpace([0, 1, -PR.rise], [0, PR.y, PR.z0], T),
  );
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
  // front of the floor: keeps the cavity behind the skin of the upper lip / columella base; the floor
  // meets the ramp of the nasal sill (SILL) in a low crest
  const frontFloor = halfSpace([0, -0.45, 1], [0, NOSE.floorY + 0.0025, 0.0918], T);
  // lateral wall converging upwards above y 1.612: x + 0.25 (y - 1.612) < 0.0148
  const lateral = halfSpace([1, 0.25, 0], [0.0148, 1.612, 0], T);
  // front: the cavity narrows towards the piriform aperture / nasal valve: x + 0.6 (z - 0.082) < 0.0148
  const aperture = halfSpace([1, 0, 0.6], [0.0148, 0, 0.082], T);
  // floor: gently concave across (a long cylinder along z, lowest at floorX); flat above its axis
  const fy = NOSE.floorY + NOSE.floorR;
  const floor = S.union(
    S.cylinder([NOSE.floorX, fy, 0.0], [NOSE.floorX, fy, 0.12], NOSE.floorR, T),
    halfSpace([0, -1, 0], [0, fy, 0], T),
  );
  const env = S.smoothInter(0.0025, bx, roof, dorsum, frontFloor, lateral, aperture, floor);
  // behind the nasal sill the floor drops (floorDip): the same rounded floor, lowered, between z1 and z0
  const D = NOSE.floorDip, down: V3 = [0, -D.depth, 0];
  const dip = S.smoothInter(D.k,
    S.translate(S.inter(bx, floor), down),
    halfSpace([0, 0, 1], [0, 0, D.z0], T), halfSpace([0, 0, -1], [0, 0, D.z1], T),
    halfSpace([0, 1, 0], [0, NOSE.floorY + 0.004, 0], T),
    frontFloor, aperture,
  );
  // the inferior meatus bulges into the maxilla under the inferior concha (rounded lateral wall)
  const R = NOSE.meatusInfRecess;
  const recess = S.smoothInter(0.002,
    S.ellipsoid(R.c, R.r, { t: 'nasal_mucosa', l: 'resp_nasal_cavity' }),
    floor, aperture,
  );
  // the half ends at the choanal frame; the oval choana passes through it into the nasopharynx
  const CH = CHOANA;
  const cav = S.smoothInter(CH.k, S.smooth(0.0025, env, recess, dip), halfSpace([0, 0, -1], [0, 0, CH.cavityEnd], T));
  return S.smooth(CH.k, cav, S.ellipsoid(CH.c, CH.r, T));
}

/** Local frame of a concha: x lateral, y up (tilted with the long axis), z along the long axis. */
function conchaFrame(C: Concha): { ex: V3; ey: V3; ez: V3 } {
  const ez = norm([0, C.tilt, 1]);
  const ey = norm(cross(ez, [1, 0, 0]));
  return { ex: cross(ey, ez), ey, ez };
}

/**
 * Solid of a concha (subtracted from the cavity; see Concha). `shrink` > 0 gives its bony core: the
 * body and lamina shrunk, the meatal vault widened by the same amount.
 */
function concha(C: Concha, label: string, t = 'nasal_mucosa', shrink = 0): SdfNode {
  const { ex, ey, ez } = conchaFrame(C);
  const m = frame(ex, ey, ez);
  const at = (d: [number, number]): V3 => add(add(C.c, mul(ex, d[0])), mul(ey, d[1]));
  const body = S.ellipsoid(C.c, [C.body[0] - shrink, C.body[1] - shrink, C.len - shrink], { m, t, l: label });
  const lam = S.ellipsoid(at(C.lam.d), [C.lam.r[0], C.lam.r[1] - shrink, C.len * 0.92 - shrink], { m, t, l: label });
  const vault = S.ellipsoid(at(C.meatus.d), [C.meatus.r[0] + shrink, C.meatus.r[1] + shrink, C.len * 1.1], { m, t, l: label });
  return S.subtract(S.smooth(0.0025, body, lam), vault, 0.0012);
}

/**
 * Bony cores of the conchae (skeleton layer). The airway wall only covers 2 mm around the lumen,
 * so thicker conchae would otherwise be hollow in cut-away views.
 */
export function conchaeBones(): SdfNode {
  const C = NOSE;
  const sh = 0.0009;
  const left = S.union(
    concha(C.conchaInf, 'resp_concha_inf', 'bone', sh),
    concha(C.conchaMid, 'resp_concha_mid', 'bone', sh),
    concha(C.conchaSup, 'resp_concha_sup', 'bone', sh),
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
/**
 * Nasal sill (left): the floor of the vestibule rises from the naris up and back as an even ≈ 30° ramp
 * (a capsule of radius r along from → to: its lower side is the ramp) to a low crest at the front edge
 * of the nasal floor (cavityHalfL frontFloor), ≈ 2.5 mm above the floor of the cavity proper behind it
 * (NOSE.floorDip). A level flight through the naris (Minecraft-style W, view pitched ≥ 16° up) glides
 * up the ramp and on through the inferior meatus; a steeper back wall with a corner at its foot wedged
 * the observer (it shrank to the minimum size).
 */
const SILL = { from: [0.0084, 1.5903, 0.0997] as V3, to: [0.0077, 1.5952, 0.0912] as V3, r: 0.0016 };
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
    // back wall of the vestibule: an even ramp from inside the naris up to the nasal sill (SILL)
    S.capsule(SILL.from, SILL.to, SILL.r, T),
  );
}

/** Both nasal cavity halves with the septum, as one lumen subtree. */
export function noseLumen(): SdfNode {
  const C = NOSE;
  const cav = S.smooth(0.0015,
    S.subtract(cavityHalfL(), S.union(
      concha(C.conchaInf, 'resp_concha_inf'),
      concha(C.conchaMid, 'resp_concha_mid'),
      concha(C.conchaSup, 'resp_concha_sup'),
    ), 0.0015),
    // the frontonasal duct opens into the front of the middle meatus through a smooth funnel
    frontonasalFunnelL(),
  );
  const half = S.smooth(0.003, cav, vestibuleL());
  const both = S.union(half, S.mirrorX(half));
  // nasal septum: a 2.4 mm midline plate from the columella back to the choanae (vomer edge)
  const septum = S.box([0, 1.611, 0.0655], [C.septumHalf, 0.034, 0.0345], { t: 'nasal_mucosa', l: 'resp_nasal_septum' });
  // a smooth plate meeting the floor and the roof in rounded grooves (a hard cut left sharp creases)
  return S.subtract(both, septum, 0.0015);
}
