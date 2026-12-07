/**
 * Ventricular system of the brain as a lumen ("csf"): C-shaped lateral ventricles (anterior horn,
 * body, atrium, posterior and inferior horns), interventricular foramina (Monro), third ventricle,
 * cerebral aqueduct and fourth ventricle with lateral recesses. Explorable from inside. The parts
 * are joined by a smooth union, so the mouths of the foramina and of the aqueduct have rounded rims.
 *
 * Lateral ventricle (after Сапин, Привес): the anterior horn and the body are triangular in a coronal
 * section — a flat roof under the corpus callosum (LV_ROOF), a vertical medial wall (septum
 * pellucidum, |x| < SEPTUM_X), and the head and body of the caudate nucleus bulging into the lateral
 * wall and floor; the body of the fornix forms the lower edge of the medial wall, the thalamus the
 * medial part of the floor of the body. The hippocampus bulges into the floor and medial wall of the
 * inferior horn, its anterior end (pes) with transverse digitations; the tail of the caudate nucleus
 * runs in the roof of the inferior horn. These structures are carved OUT of the lumen (the brain
 * stays there) and their surfaces carry their own labels and tissues, while a point inside the
 * cavity is still named «Боковой желудочек» (region names keep the minuend of a subtraction).
 *
 * Choroid plexus: a lumpy red strand lying on the floor of the body between the fornix and the
 * thalamus, from the interventricular foramen back to a glomus in the atrium, then in the medial roof
 * of the inferior horn down to its anterior end; through the foramen it continues into two strands
 * in the roof of the third ventricle. Two more strands lie in the lower roof of the fourth ventricle
 * and turn out into its lateral recesses. The strands are draped onto the walls (drape()).
 *
 * Third ventricle: a narrow midline slit (THIRD_HALF_W → ≈ 4,8 mm wide) whose lateral walls are the
 * thalamus above and the (paler) hypothalamus below the hypothalamic sulcus — a shallow groove from
 * the interventricular foramen to the aqueduct (HYPOTHALAMIC_SULCUS). Its midsagittal outline
 * (THIRD_OUTLINE) runs from the interventricular foramina (anterior-superior corner) down the lamina
 * terminalis behind the anterior commissure to the optic recess above the chiasm, back over the
 * infundibular recess (into the pituitary stalk), the tuber cinereum and the mammillary bodies, up to
 * the opening of the cerebral aqueduct (posterior-inferior corner); the posterior wall carries the
 * posterior commissure with the pineal recess above it and the suprapineal recess under the roof.
 * The interthalamic adhesion crosses the slit in its upper anterior part — a bridge of gray matter
 * the observer can fly around. The adhesion and both commissures are carved out of the lumen.
 *
 * Cerebral aqueduct ≈ 15 mm (centreline from its opening under the posterior commissure to the
 * superior angle of the fourth ventricle), lumen Ø ≈ 1.9 mm in its middle: it runs through the midbrain
 * with the tectum (colliculi) behind it (nervous/brain.ts brainstem frame). Fourth ventricle (IV_*:
 * the frame of nervous/brain.ts) — a tent over the rhomboid fossa, 31 mm from the superior angle to
 * the obex, ≈ 20 mm wide between the lateral angles. The floor is the dorsal surface of the pons
 * (upper triangle: the superior angle at the upper border of the pons, the facial colliculi beside
 * the median sulcus) and of the upper medulla (lower triangle: hypoglossal and vagal trigones), the
 * striae medullares run out to the lateral angles at the pontomedullary junction, the obex lies at
 * mid-medulla. The roof rises from the superior and inferior angles to the fastigium ≈ 12 mm behind
 * the floor, ≈ 2 mm into the vermis (the thin vela in front of the cerebellum); the lateral recesses
 * curve round the brainstem at the pontomedullary junction and open at the cerebellopontine angles
 * (foramina of Luschka, under the flocculi), the median aperture (Magendie) opens from the lower roof
 * into the cisterna magna. The
 * apertures pierce the ventricle's wall: they are a second, wall-less lumen system (apertureLumen()).
 */
import * as S from '../../../sdf/build';
import type { CNode, SdfNode, V3 } from '../../../sdf/types';
import type { LumenSystem, PathDef } from '../../types';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { add, cross, dot, frame, len, mul, norm, sub } from '../../../sdf/math';
import { mxp } from '../skeleton/util';
import { AC_ZY, PC_ZY, IV_LATERAL_T, IV_OBEX, IV_SUP, fornixTube } from './brain';

const LINE = 'brain_white', GRAY = 'brain_gray', PALE = 'brain_gray_pale', PLEXUS = 'choroid_plexus';
const DUMMY = { tissue: () => 0, label: () => 0 };

// ───────────────────────────── lateral ventricle ─────────────────────────────

/** Left lateral ventricle centreline pieces (under the corpus callosum, nervous/brain.ts CC) and their radii (before shaping). */
export const LV = {
  anterior: [[0.0058, 1.6762, 0.0318], [0.0060, 1.6790, 0.0200], [0.0066, 1.6805, 0.0090]] as V3[],
  body: [[0.0066, 1.6805, 0.0090], [0.0078, 1.6818, -0.0050], [0.0108, 1.6812, -0.0185], [0.0170, 1.6775, -0.0305]] as V3[],
  posterior: [[0.0170, 1.6775, -0.0305], [0.0180, 1.6735, -0.0440], [0.0160, 1.6705, -0.0560]] as V3[],
  inferior: [[0.0170, 1.6775, -0.0305], [0.0250, 1.6690, -0.0330], [0.0315, 1.6600, -0.0240], [0.0350, 1.6565, -0.0090], [0.0360, 1.6560, 0.0060]] as V3[],
};
const LV_R = {
  anterior: [0.0036, 0.0058, 0.0060],
  body: [0.0060, 0.0060, 0.0056, 0.0052],
  posterior: [0.0050, 0.0038, 0.0024],
  inferior: [0.0050, 0.0042, 0.0042, 0.0040, 0.0030],
};
/**
 * Flat roof of the anterior horn and the body (under the corpus callosum, ≥ 2 mm below its lower
 * surface): [z, y] — a concave profile, so the space under it is convex (intersection of half-planes).
 */
export const LV_ROOF: [number, number][] = [[0.046, 1.6765], [0.030, 1.6815], [0.012, 1.6850], [-0.008, 1.6858], [-0.022, 1.6845], [-0.038, 1.6795]];
/** Medial walls of the anterior horns and bodies (septum pellucidum between them): |x| = SEPTUM_X. */
export const SEPTUM_X = 0.0020;
/** Interventricular foramen (Monro): inferomedial corner of the lateral ventricle (behind the fornix column) → top of the third ventricle. */
export const MONRO: V3[] = [[0.0048, 1.6752, 0.0078], [0.0024, 1.6718, 0.0076], [0.0000, 1.6690, 0.0076]];

/** Half-space solid on the side of `inside` of the line a–b in the midsagittal plane ([z, y] points), extruded along x. */
function halfZY(a: [number, number], b: [number, number], inside: [number, number], o?: S.Tags): SdfNode {
  let nz = -(b[1] - a[1]), ny = b[0] - a[0];
  const l = Math.hypot(nz, ny);
  nz /= l; ny /= l;
  if ((inside[0] - a[0]) * nz + (inside[1] - a[1]) * ny > 0) { nz = -nz; ny = -ny; }
  return S.plane([0, ny, nz], ny * a[1] + nz * a[0], o);
}

/** Axis-aligned box from its min / max corners. */
const boxMM = (lo: V3, hi: V3, o?: S.Tags): SdfNode =>
  S.box(mul(add(lo, hi), 0.5), mul(sub(hi, lo), 0.5), o);

/** Left lateral ventricle (round tubes; shaped by lateralShapers()). */
function lateralVentricle(): SdfNode {
  const t = (pts: V3[], r: number[]) => S.tube(pts, r, { smooth: 4, t: LINE });
  return S.tag(S.smooth(0.0025,
    t(LV.anterior, LV_R.anterior),
    t(LV.body, LV_R.body),
    t(LV.posterior, LV_R.posterior),
    t(LV.inferior, LV_R.inferior),
  ), LINE, 'nerv_lateral_ventricle');
}

/**
 * What shapes the left lateral ventricle (carved out of the lumen): the flat roof (corpus callosum),
 * the head, body and tail of the caudate nucleus, the thalamus in the floor of the body, the body and
 * the upper column of the fornix, the hippocampus with its digitated anterior end (pes).
 */
function lateralShapers(): SdfNode {
  // roof: above the concave profile LV_ROOF (union of half-spaces), only over the anterior horn and the body
  const roofHalves = LV_ROOF.slice(0, -1).map((a, i) => halfZY(a, LV_ROOF[i + 1], [a[0], 1.75]));
  const roof = S.tag(S.inter(boxMM([0, 1.6765, -0.040], [0.030, 1.700, 0.048]), S.union(...roofHalves)), LINE, 'nerv_corpus_callosum');
  // caudate nucleus: the head bulging into the lateral wall and floor of the anterior horn, the body
  // along the lateral floor of the body, the tail in the roof of the inferior horn
  const caudate = S.tag(S.smooth(0.003,
    S.ellipsoid([0.0135, 1.6735, 0.0190], [0.0080, 0.0085, 0.0135]),
    S.tube([
      // (round the lateral wall of the atrium, above the way into the inferior horn)
      [0.0135, 1.6735, 0.0100], [0.0140, 1.6755, -0.0040], [0.0162, 1.6752, -0.0180], [0.0224, 1.6795, -0.0300],
      [0.0282, 1.6748, -0.0345], [0.0335, 1.6662, -0.0265], [0.0366, 1.6608, -0.0130], [0.0376, 1.6602, -0.0010],
    ], [0.0068, 0.0050, 0.0038, 0.0018, 0.0018, 0.0016, 0.0013, 0.0010], { smooth: 3 }),
  ), GRAY, 'nerv_caudate');
  // thalamus: the medial part of the floor of the body (behind the interventricular foramen)
  const thalamus = S.tag(S.ellipsoid([0.0082, 1.6722, -0.0080], [0.0055, 0.0052, 0.0150]), GRAY, 'nerv_thalamus');
  // fornix: body along the lower edge of the medial wall, column in front of the foramen (only above
  // the third ventricle: lower down the column lies in its wall)
  const fornix = S.tag(S.inter(fornixTube(1, LINE), S.plane([0, -1, 0], -1.6665)), LINE, 'nerv_fornix');
  // hippocampus: floor and medial wall of the inferior horn; pes with transverse digitations in front
  const hippocampus = S.tag(S.smooth(0.002,
    S.tube([[0.0205, 1.6670, -0.0330], [0.0265, 1.6580, -0.0255], [0.0302, 1.6527, -0.0130], [0.0313, 1.6518, -0.0030]],
      [0.0024, 0.0034, 0.0038, 0.0040], { smooth: 3 }),
    S.tube([[0.0313, 1.6518, -0.0045], [0.0316, 1.6516, 0.0025], [0.0316, 1.6522, 0.0068]], [0.0040, 0.0040, 0.0030],
      { smooth: 3, ringAmp: 0.14, ringPeriod: 0.0026 }),
  ), GRAY, 'nerv_hippocampus');
  return S.union(roof, caudate, thalamus, fornix, hippocampus);
}

/** Septum pellucidum between the anterior horns and bodies (both sides): down to the fornix behind, to the septal area in front. */
function septum(): SdfNode {
  return S.tag(S.union(
    boxMM([-SEPTUM_X, 1.6705, 0.012], [SEPTUM_X, 1.700, 0.040]),
    boxMM([-SEPTUM_X, 1.6765, -0.016], [SEPTUM_X, 1.700, 0.012]),
  ), LINE, 'nerv_septum');
}

// ───────────────────────────── third ventricle ─────────────────────────────

/**
 * Midsagittal outline of the third ventricle: [z, y] (anterior = +z), convex; edges rounded by
 * THIRD_ROUND. ≈ 27 mm long (lamina terminalis → posterior wall; AC–PC ≈ 24 mm) and ≈ 22 mm tall
 * (tuber cinereum → roof), with the recesses ≈ 26 mm. Anterior-superior corner at the interventricular
 * foramina, the anterior commissure bulging into the anterior wall (lamina terminalis), floor ≥ 1,5 mm
 * above the mammillary bodies and the chiasm, posterior-inferior corner at the aqueduct; the roof lies
 * under the fornix (nervous/brain.ts AC_ZY, PC_ZY, MAMMILLARY_L).
 */
export const THIRD_OUTLINE: [number, number][] = [
  [0.0090, 1.6725], // interventricular foramina (the roof rises to them under the body of the fornix)
  [0.0172, 1.6455], // lamina terminalis → optic recess
  [0.0120, 1.6432], // infundibular recess
  [0.0040, 1.6475], // tuber cinereum, mammillary bodies
  [-0.0020, 1.6500], // posterior perforated substance
  [-0.0085, 1.6535], // opening of the aqueduct (right under the posterior commissure)
  [-0.0110, 1.6588], // posterior commissure, pineal recess
  [-0.0110, 1.6645], // habenular commissure, suprapineal recess
  [-0.0060, 1.6684], // roof (tela choroidea)
  [0.0030, 1.6712],
];
/** Half width of the third ventricle (m) and the rounding of its edges. */
export const THIRD_HALF_W = 0.0024;
const THIRD_ROUND = 0.0010;
/** Hypothalamic sulcus on the lateral wall: interventricular foramen → opening of the aqueduct ([z, y]); thalamus above, hypothalamus below. */
export const HYPOTHALAMIC_SULCUS: [number, number][] = [[0.0088, 1.6672], [0.0020, 1.6590], [-0.0078, 1.6550]];
/** Interthalamic adhesion: a gray-matter bridge across the slit in its upper anterior part (centre, radii x/y/z). */
export const ADHESION: { c: V3; r: V3 } = { c: [0, 1.6615, 0.0010], r: [0.0045, 0.0026, 0.0040] };
/** Posterior commissure: a bundle across the posterior wall above the aqueduct opening. */
export const POST_COMMISSURE: { c: V3; r: number } = { c: [0, PC_ZY[1], PC_ZY[0]], r: 0.0010 };
/** Recesses: [base (in the slit), tip, base radius, tip radius]. */
export const RECESS: Record<'optic' | 'infundibular' | 'pineal' | 'suprapineal', [V3, V3, number, number]> = {
  optic: [[0, 1.6475, 0.0160], [0, 1.6440, 0.0203], 0.0018, 0.0009],
  infundibular: [[0, 1.6455, 0.0122], [0, 1.6413, 0.0135], 0.0017, 0.0008],
  pineal: [[0, 1.6603, -0.0100], [0, 1.6594, -0.0142], 0.0013, 0.0008],
  suprapineal: [[0, 1.6643, -0.0100], [0, 1.6650, -0.0158], 0.0015, 0.0009],
};
/**
 * Teleport view inside the third ventricle: low behind the lamina terminalis, looking back along the
 * slit with the interthalamic adhesion in the upper part of the view and the posterior wall
 * (suprapineal and pineal recesses, posterior commissure, opening of the aqueduct) behind it.
 */
export const THIRD_VIEW: { pos: V3; look: V3 } = { pos: [0, 1.6525, 0.0120], look: [0, 1.6605, -0.0090] };

/**
 * A convex polygon in the midsagittal plane ([z, y] vertices) extruded to |x| < w, with rounded
 * edges: smooth intersection of the edge half-spaces and a slab (the box also bounds the node).
 */
function sagittalSlit(outline: [number, number][], w: number, k: number, t: string): SdfNode {
  let area = 0;
  for (let i = 0; i < outline.length; i++) {
    const [z0, y0] = outline[i], [z1, y1] = outline[(i + 1) % outline.length];
    area += z0 * y1 - z1 * y0;
  }
  const sgn = area > 0 ? 1 : -1;
  const planes = outline.map(([z0, y0], i) => {
    const [z1, y1] = outline[(i + 1) % outline.length];
    // outward normal of the edge in the (z, y) plane
    const nz = sgn * (y1 - y0), ny = -sgn * (z1 - z0), l = Math.hypot(nz, ny);
    return S.plane([0, ny / l, nz / l], (ny * y0 + nz * z0) / l, { t });
  });
  const zs = outline.map((p) => p[0]), ys = outline.map((p) => p[1]);
  const zc = (Math.min(...zs) + Math.max(...zs)) / 2, yc = (Math.min(...ys) + Math.max(...ys)) / 2;
  const slab = S.box([0, yc, zc], [w, (Math.max(...ys) - Math.min(...ys)) / 2 + k, (Math.max(...zs) - Math.min(...zs)) / 2 + k], { t });
  return S.smoothInter(k, slab, ...planes);
}

/**
 * Lateral wall of the third ventricle (left; carved out of the slit): thalamus above the hypothalamic
 * sulcus, hypothalamus below it, the sulcus a shallow groove between them.
 */
function thirdWallL(): SdfNode {
  const w = THIRD_HALF_W, P = HYPOTHALAMIC_SULCUS;
  // (0.2 mm inside the slit's own wall, so these bodies form the wall surface)
  const box = boxMM([w - 0.0002, 1.6400, -0.0135], [w + 0.005, 1.6740, 0.0200]);
  // the sulcus line is convex as y(z): above it = above both segments' lines, below it = below either
  const above = P.slice(0, -1).map((a, i) => halfZY(a, P[i + 1], [a[0], 1.70]));
  const below = P.slice(0, -1).map((a, i) => halfZY(a, P[i + 1], [a[0], 1.60]));
  const groove = S.tube(P.map(([z, y]) => [w, y, z] as V3), [0.0005, 0.0005, 0.0005]);
  return S.subtract(S.union(
    S.tag(S.smoothInter(0.0003, box, ...above), GRAY, 'nerv_thalamus'),
    S.tag(S.inter(box, S.union(...below)), PALE, 'nerv_hypothalamus'),
  ), S.tag(groove, PALE, 'nerv_hypothalamus'), 0.0002);
}

/** Third ventricle: slit + recesses − interthalamic adhesion − posterior commissure − lateral walls. */
function thirdVentricle(): SdfNode {
  const recess = (key: keyof typeof RECESS, label: string) => {
    const [a, b, ra, rb] = RECESS[key];
    return S.tag(S.cone(a, b, ra, rb, { t: LINE }), LINE, label);
  };
  const cavity = S.smooth(0.0012,
    S.tag(sagittalSlit(THIRD_OUTLINE, THIRD_HALF_W, THIRD_ROUND, LINE), LINE, 'nerv_third_ventricle'),
    recess('optic', 'nerv_optic_recess'),
    recess('infundibular', 'nerv_infundibular_recess'),
    recess('pineal', 'nerv_pineal_recess'),
    recess('suprapineal', 'nerv_suprapineal_recess'),
  );
  const pc = POST_COMMISSURE;
  const bridges = S.union(
    S.tag(S.ellipsoid(ADHESION.c, ADHESION.r, { t: 'brain_gray' }), 'brain_gray', 'nerv_interthalamic_adhesion'),
    S.tag(S.capsule([-0.004, pc.c[1], pc.c[2]], [0.004, pc.c[1], pc.c[2]], pc.r, { t: LINE }), LINE, 'nerv_posterior_commissure'),
    S.tag(S.capsule([-0.004, AC_ZY[1], AC_ZY[0]], [0.004, AC_ZY[1], AC_ZY[0]], 0.0016, { t: LINE }), LINE, 'nerv_anterior_commissure'),
  );
  const wall = thirdWallL();
  return S.subtract(S.subtract(cavity, bridges, 0.0012), S.union(wall, S.mirrorX(wall)), 0.0006);
}

// ───────────────────────────── aqueduct, fourth ventricle ─────────────────────────────

/** Fourth ventricle frame: superior angle (end of the aqueduct) and obex in the midsagittal plane (nervous/brain.ts). */
export { IV_SUP, IV_OBEX };
const IV_LEN = len(sub(IV_OBEX, IV_SUP));
/** Along the floor (superior angle → obex) and dorsal (from the floor towards the cerebellum). */
const IV_U = norm(sub(IV_OBEX, IV_SUP));
const IV_N: V3 = [0, -IV_U[2], IV_U[1]];
/** Point at fraction t of the floor's length, h above the floor, x to the left. */
export function ivPoint(t: number, h: number, x = 0): V3 {
  return add(add(IV_SUP, mul(IV_U, t * IV_LEN)), [x, IV_N[1] * h, IV_N[2] * h]);
}
/** Fastigium (apex of the roof, in the cerebellum) and the lateral angles of the rhomboid fossa (left). */
export const IV_FASTIGIUM = ivPoint(0.42, 0.0125);
const TL = IV_LATERAL_T;
const IV_LATERAL = ivPoint(TL, 0, 0.0100);
/** Lateral recess (left): lateral angle → round the brainstem → foramen of Luschka at the cerebellopontine angle. */
const IV_RECESS: V3[] = [ivPoint(TL - 0.005, 0.0010, 0.0080), ivPoint(TL + 0.045, -0.0010, 0.0125), ivPoint(TL + 0.062, -0.0030, 0.0146), ivPoint(TL + 0.070, -0.0048, 0.0156)];
/** Lateral aperture (left): from the end of the recess out into the cerebellopontine angle, under the flocculus. */
const IV_LUSCHKA: [V3, V3] = [ivPoint(TL + 0.066, -0.0040, 0.0150), ivPoint(TL + 0.074, -0.0054, 0.0174)];
/**
 * Cerebral aqueduct: posterior-inferior corner of the third ventricle → superior angle of the fourth
 * (≈ 15 mm, gently curved). AQUEDUCT_END: its channel runs on into the narrow top of the ventricle,
 * over the floor (part of the ventricle).
 */
export const AQUEDUCT: V3[] = [[0, 1.6542, -0.0078], [0, 1.6510, -0.0120], [0, 1.6474, -0.0156], ivPoint(0, 0.0008)];
const AQUEDUCT_END: V3[] = [ivPoint(-0.03, 0.0007), ivPoint(0.14, 0.0013)];

/** Plane through a, b, c; solid on the side of `inside`. */
function plane3(a: V3, b: V3, c: V3, inside: V3, o?: S.Tags): SdfNode {
  let n = norm(cross(sub(b, a), sub(c, a)));
  if (dot(sub(inside, a), n) > 0) n = mul(n, -1);
  return S.plane(n, dot(a, n), o);
}

/** Box in the fourth ventricle's frame: x lateral, y dorsal (h), z along the floor (t·length). */
function ivBox(t0: number, t1: number, h0: number, h1: number, hx: number, o?: S.Tags): SdfNode {
  const c = ivPoint((t0 + t1) / 2, (h0 + h1) / 2);
  return S.box(c, [hx, (h1 - h0) / 2, ((t1 - t0) * IV_LEN) / 2], { m: frame([1, 0, 0], IV_N, IV_U), ...o });
}

/** Fourth ventricle: tent over the rhomboid fossa (floor carved with its own label) + lateral recesses. */
function fourthVentricle(): SdfNode {
  const F = IV_FASTIGIUM, Lp = IV_LATERAL, Lm = mxp(IV_LATERAL), Sa = IV_SUP, O = IV_OBEX;
  const inside = ivPoint(0.5, 0.003);
  const tent = S.tag(S.smoothInter(0.0012,
    ivBox(-0.02, 1.02, -0.0012, 0.0135, 0.0115),
    plane3(Sa, Lp, F, inside), plane3(Sa, Lm, F, inside), plane3(O, Lp, F, inside), plane3(O, Lm, F, inside),
  ), LINE, 'nerv_fourth_ventricle');
  // rhomboid fossa: the floor (dorsal surface of the pons and the medulla) with the median sulcus; in
  // the upper (pontine) triangle the facial colliculi on both sides of it, at the lateral angles the
  // white striae medullares running out towards the lateral recesses, in the lower (medullary)
  // triangle the hypoglossal trigone beside the sulcus and the grey vagal trigone lateral to it,
  // both narrowing down towards the obex
  const fm = frame([1, 0, 0], IV_N, IV_U);
  const colliculus = (s: number) => S.ellipsoid(ivPoint(TL - 0.12, -0.0004, s * 0.0022), [0.0014, 0.0010, 0.0026], { m: fm });
  // a low ridge on the floor from (t0, x0) to (t1, x1): raised by `raise`, `halfW` its half width
  const ridge = (t0: number, x0: number, t1: number, x1: number, halfW: number, raise: number, t: string) => {
    const a = ivPoint(t0, 0, x0), b = ivPoint(t1, 0, x1), ex = norm(sub(b, a)), hr = 0.0006;
    return S.ellipsoid(add(mul(add(a, b), 0.5), mul(IV_N, raise - hr)), [len(sub(b, a)) / 2, hr, halfW],
      { m: frame(ex, IV_N, cross(ex, IV_N)), t });
  };
  const trigones = (s: number) => [
    ridge(TL + 0.07, s * 0.0019, 0.93, s * 0.0008, 0.0011, 0.00035, PALE), // hypoglossal
    ridge(TL + 0.10, s * 0.0043, 0.88, s * 0.0024, 0.0011, 0.00035, GRAY), // vagal
  ];
  const striae = (s: number) => S.union(
    ridge(TL - 0.030, s * 0.0010, TL - 0.010, s * 0.0090, 0.00045, 0.00028, LINE),
    ridge(TL - 0.006, s * 0.0010, TL + 0.004, s * 0.0084, 0.00045, 0.00028, LINE),
  );
  const floor = S.tag(S.subtract(
    S.union(
      S.tag(S.inter(ivBox(-0.03, 1.03, -0.0080, 0.0001, 0.0125), S.plane(IV_N, dot(IV_SUP, IV_N))), GRAY),
      S.tag(S.union(colliculus(1), colliculus(-1)), GRAY),
      ...trigones(1), ...trigones(-1), striae(1), striae(-1),
    ),
    S.capsule(ivPoint(0.10, 0, 0), ivPoint(0.95, 0, 0), 0.0006, { t: GRAY }),
    0.0003,
  ), undefined, 'nerv_rhomboid_fossa');
  const recess = S.tube(IV_RECESS, [0.0016, 0.0016, 0.0014, 0.0013], { smooth: 3, t: LINE });
  return S.smooth(0.0010,
    S.subtract(tent, floor, 0.0004),
    S.tag(S.union(recess, S.mirrorX(recess)), LINE, 'nerv_fourth_ventricle'),
  );
}

/**
 * Apertures of the fourth ventricle into the subarachnoid space: a wall-less lumen system, so they
 * pierce the wall of the ventricle — the median aperture (Magendie) in the lower roof, into the
 * cisterna magna between the cerebellum and the medulla, and the lateral apertures (Luschka) at the
 * ends of the lateral recesses, at the cerebellopontine angles.
 */
function apertures(): SdfNode {
  const luschka = S.tag(S.capsule(IV_LUSCHKA[0], IV_LUSCHKA[1], 0.0012, { t: LINE }), LINE, 'nerv_lateral_aperture');
  return S.union(
    S.tag(S.capsule(ivPoint(0.84, 0.0022), ivPoint(0.895, 0.0068), 0.0013, { t: LINE }), LINE, 'nerv_median_aperture'),
    luschka, S.mirrorX(luschka),
  );
}

// ───────────────────────────── choroid plexus ─────────────────────────────

/**
 * Lay a strand of radius r on the wall: march from `from` (inside the lumen) along `dir` to the wall
 * and put the centre 0.4·r inside the lumen from there (the strand rests on the wall, partly sunk).
 */
function drape(lumen: CNode, from: V3, dir: V3, r: number): V3 {
  const d = norm(dir);
  if (evalD(lumen, from[0], from[1], from[2]) >= 0) return from;
  let t = 0;
  while (t < 0.012 && evalD(lumen, from[0] + d[0] * t, from[1] + d[1] * t, from[2] + d[2] * t) < 0) t += 0.00005;
  return add(from, mul(d, t - 0.4 * r));
}

/** Lumpy red strand along pts (radii r). */
function plexusStrand(pts: V3[], r: number[], seed: number): SdfNode {
  return S.disp(S.tube(pts, r, { smooth: 3, t: PLEXUS }), 'noise', 0.00030, 1100, { seed });
}

/** Choroid plexus of the left lateral ventricle and of the roof of the third ventricle (draped onto `lumen`). */
function choroidPlexus(lumen: CNode): SdfNode {
  const down: V3 = [0, -1, 0], up: V3 = [0, 1, 0], medialRoof: V3 = [-0.6, 0.8, 0];
  // floor of the body (between the fornix and the thalamus) → glomus in the atrium → medial roof of the inferior horn
  // (start points inside the cavity: the strand is laid on the wall it meets in that direction)
  const body: [V3, V3, number][] = [
    [[0.0056, 1.6800, 0.0020], down, 0.0009],
    [[0.0062, 1.6800, -0.0080], down, 0.0011],
    [[0.0068, 1.6800, -0.0180], down, 0.0012],
    [[0.0105, 1.6790, -0.0270], down, 0.0013],
  ];
  const horn: [V3, V3, number][] = [
    [[0.0210, 1.6722, -0.0338], down, 0.0012],
    [[0.0300, 1.6618, -0.0255], medialRoof, 0.0011],
    [[0.0340, 1.6575, -0.0130], medialRoof, 0.0010],
    [[0.0352, 1.6563, -0.0020], medialRoof, 0.0008],
  ];
  const glomusC = drape(lumen, [0.0140, 1.6780, -0.0322], down, 0.0026);
  const lay = (l: [V3, V3, number][]) => l.map(([p, d, r]) => drape(lumen, p, d, r));
  const lv = plexusStrand(
    [
      // from the roof of the third ventricle through the posterior margin of the foramen
      [0.0012, 1.6692, 0.0056], [0.0026, 1.6722, 0.0054], [0.0042, 1.6748, 0.0052],
      ...lay(body), glomusC, ...lay(horn),
    ],
    [0.0005, 0.0005, 0.0006, ...body.map((b) => b[2]), 0.0016, ...horn.map((b) => b[2])],
    3,
  );
  const glomus = S.disp(S.sphere(glomusC, 0.0026, { t: PLEXUS }), 'noise', 0.00035, 1000, { seed: 5 });
  // two strands in the roof of the third ventricle, from the foramina back to the suprapineal recess
  const roofPts = (s: number): V3[] => [0.0056, 0.0030, 0.0000, -0.0030, -0.0060, -0.0088]
    .map((z) => drape(lumen, [s * 0.0009, 1.6655, z], up, 0.0006));
  const third = S.union(plexusStrand(roofPts(1), [0.0005, 0.0006, 0.0006, 0.0006, 0.0006, 0.0005], 7),
    plexusStrand(roofPts(-1), [0.0005, 0.0006, 0.0006, 0.0006, 0.0006, 0.0005], 8));
  // fourth ventricle: paramedian strands in the lower roof (beside the median aperture), turning out
  // into the lateral recesses towards the foramina of Luschka
  const sx = (p: V3, s: number): V3 => [s * p[0], p[1], p[2]];
  const fourth = (s: number) => plexusStrand([
    ivPoint(0.86, 0.0010, s * 0.0013), ivPoint(0.74, 0.0015, s * 0.0013), ivPoint(0.63, 0.0015, s * 0.0020),
    ivPoint(TL + 0.025, 0.0012, s * 0.0055), sx(IV_RECESS[0], s), sx(IV_RECESS[1], s), sx(IV_RECESS[2], s),
  ].map((p) => drape(lumen, p, IV_N, 0.0005)), [0.0005, 0.0006, 0.0006, 0.0005, 0.0005, 0.00045, 0.0004], 10 + s);
  const left = S.smooth(0.0008, lv, glomus);
  return S.tag(S.union(left, S.mirrorX(left), third, fourth(1), fourth(-1)), PLEXUS, 'nerv_choroid_plexus');
}

// ───────────────────────────── assembly ─────────────────────────────

function cavities(): SdfNode {
  const lv = lateralVentricle();
  const monro = S.tag(S.tube(MONRO, [0.0019, 0.0018, 0.0019], { t: LINE }), LINE, 'nerv_monro');
  const aq = S.union(
    S.tag(S.tube(AQUEDUCT, [0.0013, 0.00095, 0.00095, 0.0010], { smooth: 3, t: LINE }), LINE, 'nerv_aqueduct'),
    S.tag(S.tube(AQUEDUCT_END, [0.0010, 0.0011], { t: LINE }), LINE, 'nerv_fourth_ventricle'),
  );
  // smooth joins: rounded rims of the foramina and of both ends of the aqueduct
  const parts = S.smooth(0.0010, lv, S.mirrorX(lv), monro, S.mirrorX(monro), thirdVentricle(), aq, fourthVentricle());
  const shapers = lateralShapers();
  return S.subtract(parts, S.union(shapers, S.mirrorX(shapers), septum()), 0.0008);
}

let LUMEN: SdfNode | null = null;
function lumenNode(): SdfNode {
  if (LUMEN) return LUMEN;
  const base = cavities();
  const plexus = choroidPlexus(compile(base, DUMMY));
  LUMEN = S.subtract(base, plexus, 0.0003);
  return LUMEN;
}

export function ventricleLumen(): LumenSystem {
  return {
    id: 'csf',
    name: 'Желудочки головного мозга',
    node: lumenNode(),
    wall: 0.001,
    wallLayer: 'nervous',
    wallTissue: 'brain_white',
  };
}

/** Apertures of the fourth ventricle: no wall of their own, they open the ventricle's wall. */
export function apertureLumen(): LumenSystem {
  return {
    id: 'csf_apertures',
    name: 'Отверстия IV желудочка',
    node: apertures(),
    wall: 0,
    wallLayer: 'nervous',
    wallTissue: 'brain_white',
  };
}

/**
 * Teleport view in the fourth ventricle: under the fastigium, facing the rhomboid fossa (it faces
 * back, so it stands before the observer like a wall): median sulcus, facial colliculi, both lateral
 * angles opening into the lateral recesses, the inferior angle towards the obex below.
 */
export const IV_VIEW: { pos: V3; look: V3 } = { pos: ivPoint(0.44, 0.0085), look: ivPoint(0.54, 0, 0) };

export function ventriclePaths(): PathDef[] {
  return [
    {
      id: 'nerv_csf_route',
      name: 'Путь ликвора: боковой желудочек → III желудочек → водопровод → IV желудочек',
      points: [
        // anterior horn (between the septum and the head of the caudate nucleus), then into the
        // foramen along its axis (medially down behind the column of the fornix)
        [0.0047, 1.6800, 0.0280], [0.0048, 1.6795, 0.0200], [0.0060, 1.6788, 0.0110], [0.0068, 1.6778, 0.0081], ...MONRO,
        // down in front of the interthalamic adhesion, over the floor to the aqueduct
        [0, 1.6655, 0.0072], [0, 1.6585, 0.0068], [0, 1.6525, 0.0035], [0, 1.6537, -0.0015], [0, 1.6555, -0.0048], ...AQUEDUCT, AQUEDUCT_END[1],
        // into the fourth ventricle over the upper rhomboid fossa, up under the fastigium (the whole
        // fossa in view: IV_VIEW)
        ivPoint(0.20, 0.0019), ivPoint(0.31, 0.0040), ivPoint(0.39, 0.0068), ivPoint(0.43, 0.0080),
      ],
      clearance: 0.0008,
    },
    {
      id: 'nerv_third_ventricle_loop',
      name: 'III желудочек: вокруг межталамического сращения и к углублениям',
      points: [
        // from the foramen over the adhesion, behind and under it, back up in front of it
        MONRO[2], [0, 1.6665, 0.0035], [0, 1.6665, -0.0035], [0, 1.6618, -0.0062], [0, 1.6565, -0.0020],
        [0, 1.6565, 0.0040], [0, 1.6625, 0.0068],
        // down the lamina terminalis to the optic recess, back to the infundibular recess
        [0, 1.6545, 0.0118], [0, 1.6480, 0.0152], [0, 1.6462, 0.0122], [0, 1.6488, 0.0065],
        // along the floor to the aqueduct opening and up the posterior wall to the pineal recess
        [0, 1.6510, 0.0000], [0, 1.6545, -0.0050], [0, 1.6585, -0.0055], [0, 1.6615, -0.0075], [0, 1.6630, -0.0092],
      ],
      clearance: 0.0008,
    },
    {
      id: 'nerv_lateral_ventricle_c',
      name: 'Боковой желудочек: от переднего рога до нижнего (височного) рога',
      points: [
        // anterior horn and body under the flat roof, clear of the caudate nucleus and the fornix
        [0.0050, 1.6785, 0.0300], [0.0047, 1.6800, 0.0200], [0.0060, 1.6815, 0.0090], [0.0080, 1.6825, -0.0050],
        [0.0110, 1.6815, -0.0185], [0.0170, 1.6780, -0.0305],
        // down the inferior horn above the hippocampus
        [0.0252, 1.6698, -0.0330], [0.0322, 1.6608, -0.0240], [0.0360, 1.6575, -0.0090],
      ],
      clearance: 0.0008,
    },
  ];
}

export { mxp };
