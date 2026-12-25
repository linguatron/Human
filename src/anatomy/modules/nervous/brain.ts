/**
 * Brain: cerebral hemispheres with anatomically placed sulci and labelled gyri, corpus callosum and
 * the midline (septum, fornix, thalami, pineal), cerebellum with folia, brainstem, hypothalamus,
 * pituitary, olfactory bulbs and the optic pathway (optic nerves → chiasm → tracts).
 *
 * Cortex construction (left hemisphere; the right one mirrors the outlines, with sulci of its own course):
 *  - base: the cerebral part of brainEnvelope() shrunk by 1.5 mm and cut at x = GAP (longitudinal
 *    fissure) with a rounded superior margin, minus the clearances for the skull base (orbit roofs,
 *    cribriform plate, petrous ridges), the cerebellum (tentorium), the brainstem and the
 *    infratentorial space beside the pons and the medulla (cerebellopontine angles);
 *  - gyri: the surface is partitioned into polyhedral cones with a common apex inside the hemisphere
 *    (APEX). A cone is the intersection of half-spaces whose planes pass through the apex and two
 *    vertices of the gyrus outline (split into convex pieces), so neighbouring gyri share their
 *    boundary planes exactly. Per label, the union of its cones clips a copy of the base inflated by
 *    LABEL_EPS, which wins the label there while the geometry stays the base itself (the copies are
 *    S.labelOnly: meshing and collisions skip them, only label queries evaluate them); the base and the
 *    lobe regions (lobes()) are the fallback labels. Outlines that the cone partition cannot separate
 *    (temporal pole under the orbital surface) are split further by half-spaces;
 *  - sulci: folds carved into the smooth base ('gyri' displacement, sdf/gyri.ts) from a baked map of their axes
 *    (tools/brain/bakeGyri.ts), up to 5 mm deep, with crowns rounded like sausages. The named ones run along chains
 *    of the SAME outline edges, projected radially from the apex onto the surface: every named sulcus lies exactly
 *    on the boundary between the gyri it separates; the secondary ones are grown between them, every hemisphere
 *    with its own pattern. Low on the banks the named sulci win the label (sulcusWalls()). Only the stem of the
 *    lateral sulcus (stemLine()) and the callosal sulcus are clefts of their own (stemClefts(), groove()).
 *
 * The brain stays inside offset(brainEnvelope(), −1.5 mm) and ≥ 3 mm clear of the bone that the
 * skeleton module places inside the envelope (orbit roofs, cribriform plate, petrous ridges).
 */
import * as S from '../../../sdf/build';
import type { Box, CNode, SdfNode, V3 } from '../../../sdf/types';
import { compile } from '../../../sdf/compile';
import { evalD, gradient } from '../../../sdf/evalScalar';
import { add, cross, dot, frame, len, lerp, mul, norm, sub } from '../../../sdf/math';
import { VERMIS } from '../../../sdf/gyri';
import { FORAMEN_MAGNUM, FRONTAL_BASE } from '../../landmarks';
import { halfBox, mxp } from '../skeleton/util';
import { anteriorFossaKeepout, petrousKeepout, ORBIT_APEX_L, CHIASM, SELLA, CRIBRIFORM_Y } from '../skeleton/skull';
import type { TissueDef } from '../../types';
import { PATTERNS } from '../../tissues';

const GRAY = 'brain_gray', WHITE = 'brain_white', NERVE = 'nerve';
/** Cortex on the walls of the sulci (slits): darker than the free surface, so a sulcus reads as a groove. */
const SULCUS_T = 'brain_sulcus', FOLIA_T = 'cerebellum_sulcus';
export const BRAIN_TISSUES: TissueDef[] = [
  // the walls of a sulcus face each other across ≈ 1 mm under the arachnoid and its vessels: they
  // look darker than the crowns of the gyri and do not glisten (a matte, dry surface: the long walls
  // of the stem of the lateral sulcus seen edge-on from below would otherwise flash white)
  { key: SULCUS_T, name: 'Серое вещество (кора в глубине борозды)', color: '#8f5148', rough: 0.9, wet: 0.05, bump: 0.3, pattern: PATTERNS.brain, micro: 'neurons' },
  // the grooves between the folia of the cerebellum
  { key: FOLIA_T, name: 'Кора мозжечка (в глубине борозды)', color: '#7d4c44', rough: 0.7, wet: 0.15, bump: 0.3, pattern: PATTERNS.brain, micro: 'neurons' },
  // the hypothalamic wall of the third ventricle below the hypothalamic sulcus: paler than the
  // thalamus above it (brain_gray), so the two parts of the wall read apart
  { key: 'brain_gray_pale', name: 'Серое вещество (гипоталамус)', color: '#e6d2c0', rough: 0.4, wet: 0.6, bump: 0.3, pattern: PATTERNS.brain, micro: 'neurons' },
];

/** Half width of the longitudinal fissure: the medial surfaces of the hemispheres lie at x = ±GAP. */
export const GAP = 0.0016;
/** Common apex of the gyral cones (left hemisphere). */
const APEX: V3 = [0.024, 1.674, -0.010];
/**
 * Secondary and tertiary sulci (sdf/gyri.ts 'gyri'): greatest depth, and the depth at which the cortex
 * has taken the colour of the floor of a sulcus. FOLIA_*: the same for the leaves of the cerebellum.
 */
const FOLD_DEPTH = 0.0056, FOLD_SINK = 0.0040;
const FOLIA_MAX = 0.0045, FOLIA_SINK = 0.0026;
/**
 * Stem of the lateral sulcus (between the orbital surface and the temporal pole): the cleft runs from
 * the basal surface along STEM_DIR (up and back towards the limen insulae); STEM_FRONT is its plane,
 * normal towards the frontal lobe.
 */
const STEM_DIR: V3 = norm([0, 0.62, -0.78]);
const STEM_FRONT: { n: V3; p: V3 } = { n: norm([0, 0.78, 0.62]), p: [0.040, 1.649, 0.026] };
const STEM_DEPTH = 0.0105;
/**
 * Sulcal grooves (see groove()), per unit groove radius `r`: radius of the channel at the surface
 * (CHANNEL·r ≈ 0.9–1.5 mm) and half width of the slit hanging from its floor (SLIT·r ≈ 0.5–0.7 mm); of the folds
 * the tests probe the same channel and slit. SULCUS_K rounds the channel
 * rims into the crowns of the gyri (smooth subtraction), LIP_K the slit lips into the channel floor
 * (smooth union); MOUTH: the slit's top edge lies MOUTH half widths above the channel floor.
 */
const CHANNEL = 1.05, SLIT = 0.5, SULCUS_K = 0.0014, LIP_K = 0.0006, MOUTH = 1.2;

/** Brainstem axis of the first layout (from the envelope's capsule): the clearance of the hemispheres around the midbrain. */
const BS_TOP: V3 = [0, 1.656, -0.0165];
/** Lower end of the medulla: it joins the spinal cord at the foramen magnum. */
const BS_BOT: V3 = [FORAMEN_MAGNUM[0], FORAMEN_MAGNUM[1] + 0.001, FORAMEN_MAGNUM[2] + 0.0005];

/**
 * Brainstem frame (midsagittal plane; anterior = +z). The stem leans forward at the top: its long
 * axis BS_UP (23° from the vertical) runs parallel to the floor of the fourth ventricle, BS_VENT
 * points forward (ventral), ⊥ to it. Levels of the stem are planes ⊥ BS_UP, so a level lies ≈ 4 mm
 * higher on the dorsal surface than 10 mm in front of it. The dorsal (ependymal) line: the cerebral
 * aqueduct opens from the third ventricle under the posterior commissure and runs ≈ 15 mm through the
 * midbrain (the tectum behind it) to the superior angle of the fourth ventricle IV_SUP at the upper
 * border of the pons; the floor (rhomboid fossa) is the dorsal surface of the pons and of the upper
 * medulla, with the lateral angles at the pontomedullary junction (IV_LATERAL_T of its length); the
 * obex IV_OBEX, IV_LEN ≈ 31 mm below the superior angle, lies at mid-medulla, and the medulla joins
 * the spinal cord at the foramen magnum (≈ 20 mm lower).
 */
export const BS_UP: V3 = norm([0, 0.9205, 0.3907]);
export const BS_VENT: V3 = [0, -BS_UP[2], BS_UP[1]];
export const IV_SUP: V3 = [0, 1.6440, -0.0188];
export const IV_LEN = 0.031;
export const IV_LATERAL_T = 0.55;
/** Point s metres down the floor line from the superior angle of the fourth ventricle, v metres ventral to it, x to the left. */
export function stemPoint(s: number, v: number, x = 0): V3 {
  return [x, IV_SUP[1] - BS_UP[1] * s + BS_VENT[1] * v, IV_SUP[2] - BS_UP[2] * s + BS_VENT[2] * v];
}
export const IV_OBEX: V3 = stemPoint(IV_LEN, 0);
/** Frame of the stem for oriented primitives: x lateral, y ventral, z up the stem. */
const STEM_M = frame([1, 0, 0], BS_VENT, BS_UP);
/**
 * Brainstem bodies: the midbrain (tegmentum and tectum round the aqueduct: its axis ≈ 3 mm in front of
 * the aqueduct, the dorsal surface ≈ 6 mm behind it), the pons (its dorsal surface = the upper part of
 * the floor, from the superior angle to the lateral angles; the ventral bulge ≈ 21 mm in front of the
 * floor and longer than the dorsal surface) and the medulla (its dorsal surface = the lower part of the
 * floor, then the closed part below the obex down to the foramen magnum).
 */
const MID: { a: V3; ra: number; b: V3; rb: number } = { a: [0, 1.6535, -0.0108], ra: 0.0082, b: stemPoint(-0.0025, 0.0045), rb: 0.0060 };
const PONS: { c: V3; r: V3 } = { c: stemPoint(0.0088, 0.0092), r: [0.0140, 0.0115, 0.0122] };
const MEDULLA: { a: V3; ra: number; rb: number } = { a: stemPoint(0.0190, 0.0068), ra: 0.0074, rb: 0.0062 };
/**
 * Dorsal plate of the pons and the medulla under the rhomboid fossa: flat and widest (≈ 26 mm) at the
 * lateral angles, where the cerebellar peduncles border the floor; split at the pontomedullary level.
 */
const FLOOR_BODY: { c: V3; r: V3 } = { c: stemPoint(IV_LATERAL_T * IV_LEN, 0.0030), r: [0.0150, 0.0060, 0.0150] };
function floorBody(part: 'pons' | 'medulla', o?: S.Tags): SdfNode {
  const e = S.ellipsoid(FLOOR_BODY.c, FLOOR_BODY.r, { m: STEM_M, ...o });
  const s = IV_LATERAL_T * IV_LEN + (part === 'pons' ? 0.0005 : -0.0005);
  // keep the part above (pons) or below (medulla) the level plane ⊥ BS_UP through s
  const n: V3 = part === 'pons' ? mul(BS_UP, -1) : BS_UP;
  return S.inter(e, S.plane(n, dot(n, stemPoint(s, 0)), o));
}

/** Infratentorial space in front of the cerebellum, beside the pons and the medulla (kept clear of the hemispheres). */
const POST_FOSSA = (): SdfNode => S.ellipsoid([0, 1.6200, -0.0200], [0.0280, 0.0140, 0.0160]);

/** The brainstem's main bodies (geometry only): the clearances of the hemispheres and of the cerebellum follow it. */
function stemCore(): SdfNode {
  return S.smooth(0.003,
    S.cone(MID.a, MID.b, MID.ra, MID.rb),
    S.ellipsoid(PONS.c, PONS.r, { m: STEM_M }),
    S.ellipsoid(FLOOR_BODY.c, FLOOR_BODY.r, { m: STEM_M }),
    S.cone(MEDULLA.a, BS_BOT, MEDULLA.ra, MEDULLA.rb),
  );
}

/** Cerebellum envelope (shrunk): the room the hemispheres of the brain leave free. */
export function cerebellumBase(): SdfNode {
  return S.offset(S.ellipsoid([0, 1.624, -0.058], [0.050, 0.025, 0.032]), -0.0015);
}
/**
 * The cerebellum inside its envelope, without folia: two full, blunt hemispheres with the posterior notch and
 * the vallecula between them, and in it the vermis, a band ≈ 13 mm wide between two grooves.
 */
function cerebellumBody(): SdfNode {
  const hemi = (s: number): SdfNode => S.ellipsoid([s * 0.0222, 1.6232, -0.0565], [0.0262, 0.0216, 0.0285]);
  return S.smoothInter(0.0050, S.smooth(0.0016,
    S.union(hemi(1), hemi(-1)),
    S.ellipsoid([0, 1.6262, -0.0548], [0.0078, 0.0206, 0.0268]),
    // the solid core around the peduncles
    S.ellipsoid([0, 1.6240, -0.0500], [0.0280, 0.0150, 0.0200]),
  ), cerebellumBase());
}

// ───────────────────────────── hemisphere base ─────────────────────────────

/** Cerebral part of brainEnvelope({ base: true }) for the left side, shrunk by 1.5 mm. */
function envelopeL(): SdfNode {
  return S.offset(S.smooth(0.010, S.smooth(0.012,
    S.ellipsoid([0, 1.680, -0.010], [0.066, 0.058, 0.084]),
    S.ellipsoid([0, 1.668, 0.030], [0.055, 0.045, 0.045]),
    S.ellipsoid([0.048, 1.660, 0.006], [0.019, 0.019, 0.033]),
  ), FRONTAL_BASE()), -0.0015);
}

/** Left hemisphere before any clearance: cut at the fissure with a rounded superior margin. */
function hemiBase(): SdfNode {
  return S.smoothInter(0.005, envelopeL(), S.plane([-1, 0, 0], -GAP));
}

/** Blend of the orbital roofs, the cribriform plate and the inner table of the frontal sinuses under the frontal lobes. */
const FOSSA_K = 0.010;
/** Basal (chiasmatic) cistern around the chiasm and the pituitary stalk. */
const basalCistern = (): SdfNode => S.ellipsoid([0, 1.6290, 0.0190], [0.0125, 0.0105, 0.0125]);
interface Carve { node: SdfNode; k: number; bb: Box }
const DUMMY = { tissue: () => 0, label: () => 0 };
let CARVES: Carve[] | null = null;
/** Clearances cut out of the hemisphere (in this order): cerebellum, brainstem, cerebellopontine angles, petrous ridge, orbit roof. */
function carves(): Carve[] {
  if (CARVES) return CARVES;
  const list: [SdfNode, number][] = [
    [S.offset(cerebellumBase(), 0.0022), 0.0050],
    [S.union(S.capsule(BS_TOP, [0, 1.630, -0.026], 0.0115), S.offset(stemCore(), 0.0025)), 0.0030],
    // the infratentorial space beside the pons and the medulla (cerebellopontine angles: the lateral
    // apertures of the fourth ventricle and the flocculi lie there, under the tentorium)
    [POST_FOSSA(), 0.0040],
    [S.offset(petrousKeepout(), 0.003), 0.0050],
    // orbital surface of the frontal lobe resting on the orbital roof and the cribriform plate (the
    // base envelope ends level with the frontal pole, so there is no "lip" in front of the orbit)
    [S.offset(anteriorFossaKeepout(FOSSA_K), 0.003), 0.0090],
    // the basal cistern (brain()): cut out here too, with a wide rounding, so that no blades are left of the uncus
    [S.offset(basalCistern(), 0.0002), 0.0060],
  ];
  CARVES = list.map(([node, k]) => ({ node, k, bb: compile(node, DUMMY).bb }));
  return CARVES;
}

/** The hemisphere base minus the clearances whose bounds reach `box` (all of them without a box). */
function carvedBase(box?: Box): SdfNode {
  let n = hemiBase();
  for (const c of carves()) {
    const m = c.k + 0.002;
    if (box && (c.bb[0] > box[3] + m || c.bb[3] < box[0] - m || c.bb[1] > box[4] + m || c.bb[4] < box[1] - m || c.bb[2] > box[5] + m || c.bb[5] < box[2] - m)) continue;
    n = S.subtract(n, c.node, c.k);
  }
  return n;
}

// ───────────────────────────── surface charts ─────────────────────────────

let HC: CNode | null = null;
const hc = (): CNode => (HC ??= compile(carvedBase(), DUMMY));

/** From `o` (inside the hemisphere) along unit `d` to the first exit from the carved base. */
function march(o: V3, d: V3, tMax = 0.15): V3 {
  const f = hc();
  const at = (t: number): V3 => [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
  let v = evalD(f, o[0], o[1], o[2]);
  if (v >= 0) return o;
  let t0 = 0, t = 0;
  while (t < tMax) {
    t0 = t;
    t += Math.max(-v * 0.85, 0.00025);
    const p = at(t);
    v = evalD(f, p[0], p[1], p[2]);
    if (v >= 0) break;
  }
  for (let i = 0; i < 9; i++) {
    const tm = (t0 + t) / 2, p = at(tm);
    if (evalD(f, p[0], p[1], p[2]) < 0) t0 = tm; else t = tm;
  }
  return at((t0 + t) / 2);
}
/** From `o` (outside) along unit `d` to the first entry into the carved base (falls back to `o`). */
function hit(o: V3, d: V3, tMax = 0.2): V3 {
  const f = hc();
  const at = (t: number): V3 => [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
  let t0 = 0, t = 0;
  let v = evalD(f, o[0], o[1], o[2]);
  while (v > 0 && t < tMax) {
    t0 = t;
    t += Math.max(v * 0.85, 0.00025);
    const p = at(t);
    v = evalD(f, p[0], p[1], p[2]);
  }
  if (v > 0) return o;
  for (let i = 0; i < 9; i++) {
    const tm = (t0 + t) / 2, p = at(tm);
    if (evalD(f, p[0], p[1], p[2]) > 0) t0 = tm; else t = tm;
  }
  return at((t0 + t) / 2);
}
const deg = Math.PI / 180;
/** Lateral convexity: seen from the axis (x 8 mm, y 1.672, z) at angle th from the vertical (90° = lateral). */
const lat = (z: number, th: number): V3 => {
  const d: V3 = [Math.sin(th * deg), Math.cos(th * deg), 0];
  return hit([0.008 + d[0] * 0.1, 1.672 + d[1] * 0.1, z], [-d[0], -d[1], 0]);
};
/** Lateral surface seen from the side (along −x) at height y, depth z. */
const side = (y: number, z: number): V3 => hit([0.1, y, z], [-1, 0, 0]);
/** Basal surface seen from below. */
const bas = (x: number, z: number): V3 => hit([x, 1.56, z], [0, 1, 0]);
/** Seen from the front (+z) / back (−z). */
const front = (x: number, y: number): V3 => hit([x, y, 0.15], [0, 0, -1]);
/** Medial surface (only the direction from the apex matters). */
const med = (y: number, z: number): V3 => [GAP, y, z];
/** Outline of the medial surface seen from the midline: from (y0, z0) at angle phi (0 = up, 90° = forward). */
const outline = (phi: number, y0 = 1.680, z0 = -0.008): V3 => {
  const p = march([GAP + 0.0015, y0, z0], [0, Math.cos(phi * deg), Math.sin(phi * deg)]);
  return [GAP, p[1] - 0.0008 * Math.cos(phi * deg), p[2] - 0.0008 * Math.sin(phi * deg)];
};
/** Superior margin above z. */
const margin = (z: number): V3 => { const p = march([GAP + 0.0015, 1.70, z], [0, 1, 0]); return [GAP, p[1] - 0.0008, z]; };
/** Point of the surface hit from the apex in the direction of p (p itself need not be on the surface). */
const project = (p: V3): V3 => march(APEX, norm(sub(p, APEX)));
/** Surface charts (for tools / tests that place probes on the cortex). */
export const brainCharts = { lat, side, bas, front, outline, margin, project };

// ───────────────────────────── midline ─────────────────────────────

/**
 * Diencephalon frame (midsagittal plane, [z, y]): anterior and posterior commissures, both bulging
 * into the walls of the third ventricle (carved out of its lumen). AC–PC ≈ 24 mm (adult norm 23–28 mm); the third ventricle (ventricles.ts THIRD_OUTLINE) lies between them, its
 * roof ≈ 13 mm above the AC under the fornix, its floor (tuber cinereum, mammillary bodies) ≈ 9 mm
 * below it, the optic chiasm ≈ 16 mm below and 4 mm in front of it.
 */
export const AC_ZY: [number, number] = [0.0145, 1.6555];
export const PC_ZY: [number, number] = [-0.0092, 1.6575];
/** Mammillary bodies (left; mirrored). */
export const MAMMILLARY_L: V3 = [0.0028, 1.6420, 0.0065];

/** Corpus callosum centreline in the midsagittal plane: [z, y, half-thickness]. Rostrum → genu → body → splenium (≈ 78 mm long). */
const CC: [number, number, number][] = [
  [0.0190, 1.6560, 0.0014], [0.0276, 1.6575, 0.0022], [0.0366, 1.6650, 0.0036], [0.0404, 1.6755, 0.0048],
  [0.0361, 1.6850, 0.0044], [0.0238, 1.6895, 0.0032], [0.0048, 1.6915, 0.0030], [-0.0143, 1.6910, 0.0030],
  [-0.0266, 1.6880, 0.0033], [-0.0356, 1.6820, 0.0050], [-0.0390, 1.6745, 0.0042],
];
/**
 * Fornix (left; s = −1 mirrors it): crura under the splenium → body under the corpus callosum →
 * columns in front of the interventricular foramina, behind the anterior commissure, down to the
 * mammillary bodies. Shared with the ventricles (nervous/ventricles.ts): its body and columns bulge
 * into the lower medial wall of the lateral ventricle and bound the interventricular foramen in front.
 */
export const FORNIX_L: { pts: V3[]; r: number[] } = {
  pts: [
    [0.0060, 1.6735, -0.0315], [0.0030, 1.6790, -0.0190], [0.0024, 1.6800, -0.0020], [0.0024, 1.6775, 0.0085],
    [0.0026, 1.6720, 0.0130], [0.0028, 1.6640, 0.0136], [0.0029, 1.6560, 0.0122], [0.0029, 1.6485, 0.0090],
    [MAMMILLARY_L[0], MAMMILLARY_L[1] + 0.0025, MAMMILLARY_L[2] + 0.0003],
  ],
  r: [0.0020, 0.0018, 0.0017, 0.0016, 0.0015, 0.0014, 0.0013, 0.0013, 0.0013],
};
export function fornixTube(s: 1 | -1, t = WHITE): SdfNode {
  return S.tube(FORNIX_L.pts.map(([x, y, z]) => [s * x, y, z] as V3), FORNIX_L.r, { smooth: 3, t });
}

/** Point at `off` metres outside the callosal surface next to CC[i] (in the midsagittal plane), on the medial surface. */
function ccOut(i: number, off: number): V3 {
  const a = CC[Math.max(0, i - 1)], b = CC[Math.min(CC.length - 1, i + 1)];
  const tz = b[0] - a[0], ty = b[1] - a[1], l = Math.hypot(tz, ty) || 1;
  // outward normal of the arch (to the left of the rostrum → splenium direction)
  const nz = ty / l, ny = -tz / l;
  const c = CC[i];
  return [GAP, c[1] + ny * (c[2] + off), c[0] + nz * (c[2] + off)];
}

function midline(): SdfNode {
  const W = { t: WHITE };
  const cc = S.tag(S.tube(CC.map(([z, y]) => [0, y, z] as V3), CC.map(([, , r]) => r + 0.0004), { smooth: 4, t: WHITE }), WHITE, 'nerv_corpus_callosum');
  // septum pellucidum: thin plate between the anterior horns, filling the space under the body and
  // inside the genu of the corpus callosum down to the fornix (the plane follows the fornix)
  // (in front of the fornix columns it reaches down to the anterior commissure: septal area)
  const sn = norm([0, 0.025, 0.019]), sp: V3 = [0, 1.6810, -0.0080];
  const septum = S.tag(S.inter(
    S.ellipsoid([0, 1.6760, 0.0140], [0.0030, 0.0125, 0.0225], W),
    S.plane(mul(sn, -1), -dot(sn, sp)),
  ), WHITE, 'nerv_septum');
  const fornix = S.tag(S.union(fornixTube(1), fornixTube(-1)), WHITE, 'nerv_fornix');
  // thalami (≈ 30 mm long, 19 mm tall) on both sides of the third ventricle: anterior tubercles behind
  // the interventricular foramina, pulvinars over the midbrain; the midline part fills the
  // longitudinal fissure between them up to the fornix (velum interpositum, epithalamus)
  const thal = S.tag(S.smooth(0.004,
    S.ellipsoid([0.0095, 1.6610, -0.0040], [0.0095, 0.0095, 0.0150]),
    S.ellipsoid([-0.0095, 1.6610, -0.0040], [0.0095, 0.0095, 0.0150]),
    S.ellipsoid([0, 1.6650, -0.0060], [0.0050, 0.0150, 0.0175]),
  ), GRAY, 'nerv_thalamus');
  const hypo = S.tag(S.union(
    // lamina terminalis: anterior wall from the anterior commissure down to the chiasm (≥ 1.5 mm in
    // front of the optic recess; it rests on the upper surface of the chiasm), and the wall between
    // the fornix columns up to the foramina
    S.ellipsoid([0, 1.6505, 0.0185], [0.0045, 0.0100, 0.0070]),
    S.ellipsoid([0, 1.6590, 0.0150], [0.0040, 0.0130, 0.0045]),
    // tuber cinereum around the infundibular recess
    S.ellipsoid([0, 1.6440, 0.0110], [0.0060, 0.0030, 0.0055]),
    // hypothalamus: walls and floor of the third ventricle below the hypothalamic sulcus
    S.ellipsoid([0, 1.6500, 0.0070], [0.0080, 0.0070, 0.0110]),
    // subthalamus: between the thalami and the cerebral peduncles, around the opening of the aqueduct
    S.ellipsoid([0, 1.6520, -0.0060], [0.0085, 0.0080, 0.0110]),
  ), GRAY, 'nerv_hypothalamus');
  // pineal body above the superior colliculi, attached by its stalk to the posterior wall
  const pineal = S.tag(S.ellipsoid([0, 1.6580, -0.0195], [0.0028, 0.0025, 0.0040]), GRAY, 'nerv_pineal');
  // anterior commissure crossing in front of the fornix columns
  const ac = S.tag(S.capsule([-0.0045, AC_ZY[1], AC_ZY[0]], [0.0045, AC_ZY[1], AC_ZY[0]], 0.0016, W), WHITE, 'nerv_anterior_commissure');
  return S.union(cc, septum, fornix, thal, hypo, pineal, ac);
}

// ───────────────────────────── gyral map (left hemisphere) ─────────────────────────────

/** Half-space dot(n, x − p) > 0. */
interface Half { n: V3; p: V3 }
/** A gyrus outline; `half` keeps only the part inside all the given half-spaces. */
interface CellDef { l: string; v: string[]; half?: Half[] }
interface SulcusDef { l: string; v: string[]; r: number; depth: number; ends?: [boolean, boolean]; /** Share of the meander (1). */ calm?: number }

/** Named outline vertices (surface points or directions from the apex). */
function vertices(): Record<string, V3> {
  const V: Record<string, V3> = {};
  // superior margin
  for (const [k, z] of [['m60', 0.060], ['m42', 0.042], ['m24', 0.024], ['m08', 0.008], ['mCS', -0.011], ['m30', -0.030], ['m46', -0.046], ['m62', -0.062], ['m76', -0.076]] as [string, number][]) V[k] = margin(z);
  // frontal and occipital poles on the medial outline
  V.mFP = outline(82); V.mFB = outline(112); V.mOP = outline(-96); V.mOB = outline(-110);
  // central sulcus: from a notch on the medial surface down and forward, S-shaped (posterior bulge
  // at the hand area), ending ~1.5 cm above the lateral sulcus
  V.CS0 = med(1.727, -0.013);
  V.CS1 = lat(-0.009, 14); V.CS2 = lat(-0.004, 30); V.CS3 = side(1.7120, -0.011); V.CS4 = side(1.6980, -0.003); V.CS5 = side(1.6840, 0.006);
  // precentral sulcus (joined by the superior and inferior frontal sulci)
  V.PR1 = lat(0.010, 13); V.PR2 = lat(0.013, 26); V.PR3 = side(1.7120, 0.016); V.PR4 = side(1.6930, 0.018); V.PR5 = side(1.6770, 0.021);
  // postcentral sulcus (continued backwards by the intraparietal sulcus)
  V.PO1 = lat(-0.030, 12); V.PO2 = lat(-0.027, 28); V.PO3 = side(1.7110, -0.027); V.PO4 = side(1.6970, -0.021); V.PO5 = side(1.6845, -0.014);
  // superior and inferior frontal sulci
  V.SF1 = lat(0.036, 25); V.SF2 = lat(0.056, 28);
  V.IFa = side(1.6910, 0.031); V.IF1 = side(1.6890, 0.043); V.IF2 = side(1.6860, 0.054);
  // frontal pole
  V.FP = front(0.022, 1.672);
  // lateral sulcus: stem at the temporal pole, anterior horizontal (LH) and ascending (LA) rami,
  // posterior ramus rising backwards and turning up at its end
  V.LS0 = side(1.6590, 0.029); V.LS1 = side(1.6625, 0.025); V.LSo = side(1.6655, 0.018); V.LS2 = side(1.6690, 0.006);
  V.LS3 = side(1.6740, -0.014); V.LS4 = side(1.6790, -0.026); V.LS5 = side(1.6860, -0.035); V.LS6 = side(1.6960, -0.039);
  V.LH = side(1.6640, 0.039); V.LA = side(1.6790, 0.029);
  // intraparietal sulcus
  V.IP1 = lat(-0.044, 42); V.IP2 = lat(-0.062, 39); V.IP3 = lat(-0.076, 36);
  // superior and inferior temporal sulci (the superior one ascends at its end into the angular gyrus)
  V.ST0 = side(1.6510, 0.022); V.ST1 = side(1.6555, 0.008); V.ST2 = side(1.6600, -0.012); V.ST3 = side(1.6650, -0.029);
  V.ST4 = side(1.6720, -0.042); V.ST5 = side(1.6830, -0.051); V.ST6 = side(1.6935, -0.055);
  V.IT0 = side(1.6425, 0.016); V.IT1 = side(1.6440, 0.000); V.IT2 = side(1.6475, -0.022); V.IT3 = side(1.6525, -0.044); V.IT4 = side(1.6580, -0.063);
  // supramarginal / angular boundary, parieto-occipital line on the lateral surface, preoccipital notch
  V.SA = side(1.6890, -0.046); V.OB3 = side(1.6770, -0.066);
  // temporal pole and uncus
  V.TP = front(0.045, 1.648); V.UN = bas(0.019, 0.018);
  // basal surface: occipitotemporal and collateral sulci, orbital surface (olfactory sulcus), orbital margin
  V.OT0 = bas(0.044, 0.016); V.OT1 = bas(0.045, -0.004); V.OT2 = bas(0.044, -0.028); V.OT3 = bas(0.040, -0.052); V.OT4 = bas(0.034, -0.072);
  V.CO0 = bas(0.027, 0.012); V.CO1 = bas(0.028, -0.006); V.CO2 = bas(0.027, -0.030); V.CO3 = bas(0.023, -0.054); V.CO4 = bas(0.016, -0.076);
  V.OL0 = bas(0.0075, 0.066); V.OL1 = bas(0.0080, 0.050); V.OL2 = bas(0.0085, 0.034);
  V.OR0 = bas(0.040, 0.060); V.OR1 = bas(0.050, 0.040); V.ORp = bas(0.030, 0.030); V.RP = bas(0.004, 0.028);
  // preoccipital notch on the inferolateral margin, between the ends of the inferior temporal and
  // occipitotemporal sulci
  V.PON = project(lerp(V.IT4, V.OT4, 0.5));
  // medial surface: callosal sulcus (ca) and cingulate sulcus (cg) follow the corpus callosum
  for (let i = 1; i < CC.length; i++) { V['ca' + i] = ccOut(i, 0.0010); V['cg' + i] = ccOut(i, 0.0105); }
  V.MRb = med(1.7165, -0.025);
  // parieto-occipital and calcarine sulci, isthmus, subcallosal area, hidden medial edge of the parahippocampal gyrus
  // (the corpus callosum sits ≈ 47 mm below the vertex: the isthmus, the anterior end of the
  // calcarine sulcus and the subcallosal area follow the splenium and the rostrum)
  V.PS1 = med(1.7080, -0.058); V.PS2 = med(1.6850, -0.0540);
  V.CA1 = med(1.6730, -0.072); V.CA2 = med(1.6720, -0.055); V.CA3 = med(1.6660, -0.0445);
  V.IS = med(1.6580, -0.0400); V.SC = med(1.6500, 0.0215);
  V.PH1 = med(1.6560, 0.012); V.PH2 = med(1.6560, -0.030);
  return V;
}

/** Gyri / lobules as outlines of vertices (split into convex cones automatically; several outlines may share a label). */
const STEM_BACK: Half = { n: mul(STEM_FRONT.n, -1), p: STEM_FRONT.p };
/** The temporal pole lies lateral to the medial end of the stem. */
const STEM_LATERAL: Half = { n: [1, 0, 0], p: [0.0245, 0, 0] };
const STEM_MEDIAL: Half = { n: [-1, 0, 0], p: STEM_LATERAL.p };
const POLE_OUTLINE = ['ORp', 'LS0', 'TP', 'OT0', 'CO0', 'UN', 'SC', 'RP', 'OL2'];

const CELLS: CellDef[] = [
  // ── frontal lobe
  { l: 'nerv_precentral_gyrus', v: ['m08', 'mCS', 'CS1', 'CS2', 'CS3', 'CS4', 'CS5', 'LS2', 'LSo', 'PR5', 'PR4', 'PR3', 'PR2', 'PR1'] },
  { l: 'nerv_superior_frontal_gyrus', v: ['m08', 'PR1', 'PR2', 'SF1', 'SF2', 'FP', 'mFP', 'm60', 'm42', 'm24'] },
  { l: 'nerv_middle_frontal_gyrus', v: ['PR2', 'PR3', 'PR4', 'IFa', 'IF1', 'IF2', 'FP', 'SF2', 'SF1'] },
  { l: 'nerv_ifg_opercular', v: ['PR4', 'PR5', 'LSo', 'LS1', 'LA', 'IFa'] },
  { l: 'nerv_ifg_triangular', v: ['IFa', 'LA', 'LS1', 'LH', 'IF1'] },
  { l: 'nerv_ifg_orbital', v: ['IF1', 'LH', 'LS1', 'LS0', 'OR1', 'OR0', 'FP', 'IF2'] },
  { l: 'nerv_frontal_pole', v: ['FP', 'OL0', 'mFB', 'mFP'] },
  // posterior orbital surface and the temporal pole face each other across the stem of the lateral
  // sulcus: one outline, split by the plane of the stem cleft
  // sulcus: one outline, split by the plane of the stem cleft; medial to the stem (behind the gyrus
  // rectus, in front of the optic tract) lies the anterior perforated substance
  { l: 'nerv_orbital_gyri', v: POLE_OUTLINE, half: [STEM_FRONT] },
  { l: 'nerv_temporal_pole', v: POLE_OUTLINE, half: [STEM_BACK, STEM_LATERAL] },
  { l: 'nerv_anterior_perforated', v: POLE_OUTLINE, half: [STEM_BACK, STEM_MEDIAL, { n: [0, 1, 0], p: [0, 1.637, 0] }] },
  // … and below it the uncus, the hooked front end of the parahippocampal gyrus
  { l: 'nerv_parahippocampal_gyrus', v: POLE_OUTLINE, half: [STEM_BACK, STEM_MEDIAL, { n: [0, -1, 0], p: [0, 1.637, 0] }] },
  { l: 'nerv_orbital_gyri', v: ['FP', 'OR0', 'OR1', 'LS0', 'ORp', 'OL2', 'OL1', 'OL0'] },
  { l: 'nerv_gyrus_rectus', v: ['OL0', 'OL1', 'OL2', 'RP', 'mFB'] },
  // ── parietal lobe
  { l: 'nerv_postcentral_gyrus', v: ['mCS', 'm30', 'PO1', 'PO2', 'PO3', 'PO4', 'PO5', 'LS3', 'LS2', 'CS5', 'CS4', 'CS3', 'CS2', 'CS1'] },
  { l: 'nerv_superior_parietal_lobule', v: ['m30', 'm46', 'm62', 'IP2', 'IP1', 'PO3', 'PO2', 'PO1'] },
  { l: 'nerv_supramarginal_gyrus', v: ['PO3', 'IP1', 'SA', 'LS6', 'LS5', 'LS4', 'LS3', 'PO5', 'PO4'] },
  { l: 'nerv_angular_gyrus', v: ['IP1', 'IP2', 'OB3', 'ST6', 'ST5', 'SA'] },
  // ── temporal lobe
  { l: 'nerv_superior_temporal_gyrus', v: ['TP', 'LS0', 'LS1', 'LSo', 'LS2', 'LS3', 'LS4', 'LS5', 'LS6', 'SA', 'ST5', 'ST4', 'ST3', 'ST2', 'ST1', 'ST0'] },
  { l: 'nerv_middle_temporal_gyrus', v: ['TP', 'ST0', 'ST1', 'ST2', 'ST3', 'ST4', 'ST5', 'ST6', 'OB3', 'IT4', 'IT3', 'IT2', 'IT1', 'IT0'] },
  { l: 'nerv_inferior_temporal_gyrus', v: ['TP', 'IT0', 'IT1', 'IT2', 'IT3', 'IT4', 'PON', 'OT4', 'OT3', 'OT2', 'OT1', 'OT0'] },
  { l: 'nerv_fusiform_gyrus', v: ['OT0', 'OT1', 'OT2', 'OT3', 'OT4', 'CO4', 'CO3', 'CO2', 'CO1', 'CO0'] },
  { l: 'nerv_parahippocampal_gyrus', v: ['UN', 'CO0', 'CO1', 'CO2', 'CO3', 'CA3', 'IS', 'PH2', 'PH1', 'SC'] },
  // ── occipital lobe
  { l: 'nerv_occipital_lobe', v: ['m62', 'm76', 'mOP', 'mOB', 'CO4', 'OT4', 'PON', 'IT4', 'OB3', 'IP2'] },
  { l: 'nerv_lingual_gyrus', v: ['mOP', 'CA1', 'CA2', 'CA3', 'CO3', 'CO4', 'mOB'] },
  { l: 'nerv_cuneus', v: ['m62', 'PS1', 'PS2', 'CA2', 'CA1', 'mOP', 'm76'] },
  // ── medial surface
  { l: 'nerv_paracentral_lobule', v: ['m08', 'cg6', 'cg7', 'MRb', 'm30', 'mCS'] },
  { l: 'nerv_precuneus', v: ['m30', 'MRb', 'cg8', 'cg9', 'PS2', 'PS1', 'm62', 'm46'] },
  { l: 'nerv_superior_frontal_gyrus', v: ['m08', 'm24', 'm42', 'm60', 'mFP', 'cg3', 'cg4', 'cg5', 'cg6'] },
  { l: 'nerv_superior_frontal_gyrus', v: ['mFP', 'mFB', 'cg2', 'cg3'] },
  { l: 'nerv_subcallosal_area', v: ['mFB', 'RP', 'SC', 'ca1', 'cg1', 'cg2'] },
  { l: 'nerv_cingulate_gyrus', v: ['ca1', 'cg1', 'cg2', 'cg3', 'cg4', 'ca4', 'ca3', 'ca2'] },
  { l: 'nerv_cingulate_gyrus', v: ['ca4', 'cg4', 'cg5', 'cg6', 'cg7', 'ca7', 'ca6', 'ca5'] },
  { l: 'nerv_cingulate_gyrus', v: ['ca7', 'cg7', 'MRb', 'cg8', 'cg9', 'PS2', 'CA2', 'CA3', 'IS', 'ca10', 'ca9', 'ca8'] },
];

/** Named sulci: chains of outline vertices. r = groove radius (slit half width SLIT·r), depth = slit depth. */
const SULCI: SulcusDef[] = [
  { l: 'nerv_central_sulcus', v: ['CS0', 'mCS', 'CS1', 'CS2', 'CS3', 'CS4', 'CS5'], r: 0.0012, depth: 0.0050 },
  { l: 'nerv_lateral_sulcus', v: ['LS0', 'LS1', 'LSo', 'LS2', 'LS3', 'LS4', 'LS5', 'LS6'], r: 0.0014, depth: 0.0055, ends: [false, true] },
  { l: 'nerv_lateral_sulcus', v: ['LS1', 'LH'], r: 0.0010, depth: 0.0030, ends: [false, true] },
  { l: 'nerv_lateral_sulcus', v: ['LS1', 'LA'], r: 0.0010, depth: 0.0030, ends: [false, true] },
  { l: 'nerv_precentral_sulcus', v: ['PR1', 'PR2', 'PR3', 'PR4', 'PR5'], r: 0.0011, depth: 0.0040 },
  { l: 'nerv_postcentral_sulcus', v: ['PO1', 'PO2', 'PO3', 'PO4', 'PO5'], r: 0.0011, depth: 0.0040 },
  { l: 'nerv_superior_frontal_sulcus', v: ['PR2', 'SF1', 'SF2'], r: 0.0010, depth: 0.0035, ends: [false, true] },
  { l: 'nerv_inferior_frontal_sulcus', v: ['PR4', 'IFa', 'IF1', 'IF2'], r: 0.0010, depth: 0.0035, ends: [false, true] },
  { l: 'nerv_intraparietal_sulcus', v: ['PO3', 'IP1', 'IP2', 'IP3'], r: 0.0011, depth: 0.0040, ends: [false, true] },
  { l: 'nerv_superior_temporal_sulcus', v: ['ST0', 'ST1', 'ST2', 'ST3', 'ST4', 'ST5', 'ST6'], r: 0.0011, depth: 0.0040 },
  { l: 'nerv_inferior_temporal_sulcus', v: ['IT0', 'IT1', 'IT2', 'IT3', 'IT4'], r: 0.0010, depth: 0.0030, calm: 1.7 },
  { l: 'nerv_parieto_occipital_sulcus', v: ['m62', 'PS1', 'PS2', 'CA2'], r: 0.0012, depth: 0.0045, ends: [true, false] },
  { l: 'nerv_calcarine_sulcus', v: ['mOP', 'CA1', 'CA2', 'CA3'], r: 0.0012, depth: 0.0045 },
  { l: 'nerv_cingulate_sulcus', v: ['cg1', 'cg2', 'cg3', 'cg4', 'cg5', 'cg6', 'cg7', 'MRb', 'm30'], r: 0.0011, depth: 0.0040 },
  { l: 'nerv_cingulate_sulcus', v: ['cg6', 'm08'], r: 0.0009, depth: 0.0025, ends: [false, true] },
  { l: 'nerv_cingulate_sulcus', v: ['MRb', 'cg8', 'cg9'], r: 0.0009, depth: 0.0025, ends: [false, true] },
  { l: 'nerv_callosal_sulcus', v: ['ca1', 'ca2', 'ca3', 'ca4', 'ca5', 'ca6', 'ca7', 'ca8', 'ca9', 'ca10'], r: 0.0010, depth: 0.0020 },
  { l: 'nerv_collateral_sulcus', v: ['CO0', 'CO1', 'CO2', 'CO3', 'CO4'], r: 0.0011, depth: 0.0040, calm: 0.2 },
  { l: 'nerv_occipitotemporal_sulcus', v: ['OT0', 'OT1', 'OT2', 'OT3', 'OT4'], r: 0.0009, depth: 0.0025, calm: 1.6 },
  { l: 'nerv_olfactory_sulcus', v: ['OL0', 'OL1', 'OL2'], r: 0.0010, depth: 0.0035 },
];

interface Cell { l: string; pieces: Piece[]; half?: Half[] }
interface Layout { V: Record<string, V3>; cells: Cell[] }
let LAYOUT: Layout | null = null;

type P2 = [number, number];
/** Layout problems found while building (reported by tools/tests). */
const WARNINGS: string[] = [];
/** Turn below −sin(1.1°) counts as reflex (smaller kinks leave negligible slivers). */
const REFLEX = -0.02;

/**
 * Split an outline (directions from the apex) into convex pieces. Planes through the apex are straight
 * lines in the gnomonic projection around the outline's mean direction, so this is a 2D problem:
 * cut at reflex vertices along interior diagonals until every piece is convex.
 */
function convexPieces(d: V3[], name: string): number[][] {
  const g = norm(d.reduce((a, b) => add(a, b), [0, 0, 0] as V3));
  const e1 = norm(cross(g, Math.abs(g[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]));
  const e2 = cross(g, e1);
  const P: P2[] = d.map((v) => {
    const c = dot(v, g);
    if (c < 0.17) WARNINGS.push(`brain: outline ${name} spans more than 80° from its centre`);
    return [dot(v, e1) / c, dot(v, e2) / c];
  });
  let idx = d.map((_, i) => i);
  let area = 0;
  for (let i = 0; i < P.length; i++) { const a = P[i], b = P[(i + 1) % P.length]; area += a[0] * b[1] - b[0] * a[1]; }
  if (area < 0) idx = idx.reverse();
  const turn = (poly: number[], i: number) => {
    const a = P[poly[(i + poly.length - 1) % poly.length]], b = P[poly[i]], c = P[poly[(i + 1) % poly.length]];
    const ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - b[0], vy = c[1] - b[1];
    return (ux * vy - uy * vx) / ((Math.hypot(ux, uy) * Math.hypot(vx, vy)) || 1);
  };
  const reflexCount = (poly: number[]) => poly.reduce((s, _, i) => s + (turn(poly, i) < REFLEX ? 1 : 0), 0);
  const segX = (a: P2, b: P2, c: P2, e: P2) => {
    const o = (p: P2, q: P2, r: P2) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    return o(a, b, c) * o(a, b, e) < 0 && o(c, e, a) * o(c, e, b) < 0;
  };
  const inside = (poly: number[], p: P2) => {
    let s = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const a = P[poly[i]], b = P[poly[j]];
      if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < ((b[0] - a[0]) * (p[1] - a[1])) / (b[1] - a[1]) + a[0]) s = !s;
    }
    return s;
  };
  const split = (poly: number[]): number[][] => {
    if (poly.length <= 3 || reflexCount(poly) === 0) return [poly];
    let best: [number[], number[]] | null = null, bestScore = Infinity;
    for (let i = 0; i < poly.length; i++) {
      if (turn(poly, i) >= REFLEX) continue;
      for (let j = 0; j < poly.length; j++) {
        if (Math.abs(i - j) <= 1 || Math.abs(i - j) === poly.length - 1) continue;
        const a = P[poly[i]], b = P[poly[j]];
        let ok = inside(poly, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]);
        for (let k = 0; ok && k < poly.length; k++) {
          const k2 = (k + 1) % poly.length;
          if (k === i || k2 === i || k === j || k2 === j) continue;
          if (segX(a, b, P[poly[k]], P[poly[k2]])) ok = false;
        }
        if (!ok) continue;
        const lo = Math.min(i, j), hi = Math.max(i, j);
        const A = poly.slice(lo, hi + 1), B = [...poly.slice(hi), ...poly.slice(0, lo + 1)];
        const score = reflexCount(A) + reflexCount(B) + 0.01 * Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (score < bestScore) { bestScore = score; best = [A, B]; }
      }
    }
    if (!best) { WARNINGS.push(`brain: outline ${name} is not simple`); return [poly]; }
    return [...split(best[0]), ...split(best[1])];
  };
  return split(idx);
}

/** Inward normals (planes through the apex) of a convex piece. */
function piecePlanes(d: V3[]): V3[] {
  const g = norm(d.reduce((a, b) => add(a, b), [0, 0, 0] as V3));
  return d.map((v, i) => {
    const m = norm(cross(v, d[(i + 1) % d.length]));
    return dot(m, g) < 0 ? mul(m, -1) : m;
  });
}

/** Surface point hit from the apex along unit direction d (memoised: neighbouring pieces share vertices and edges). */
const RAY = new Map<string, V3>();
function ray(d: V3): V3 {
  const k = `${d[0].toFixed(5)},${d[1].toFixed(5)},${d[2].toFixed(5)}`;
  let p = RAY.get(k);
  if (!p) { p = march(APEX, d); RAY.set(k, p); }
  return p;
}

/** Bounding box of a convex piece's surface patch (+ 10 mm inwards, + 3.5 mm margins). */
function pieceBox(d: V3[]): Box {
  const g = norm(d.reduce((a, b) => add(a, b), [0, 0, 0] as V3));
  const b: Box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  const addDir = (dir: V3) => {
    const s = ray(dir), t = sub(s, mul(dir, 0.010));
    for (let k = 0; k < 3; k++) { b[k] = Math.min(b[k], s[k], t[k]); b[k + 3] = Math.max(b[k + 3], s[k], t[k]); }
  };
  addDir(g);
  d.forEach((a, i) => { addDir(a); addDir(norm(add(a, d[(i + 1) % d.length]))); });
  const m = 0.0035;
  return [b[0] - m, b[1] - m, b[2] - m, b[3] + m, b[4] + m, b[5] + m];
}

/**
 * A convex piece: inward plane normals through the apex, and per plane the outward shift (0 on the
 * gyrus outline; INNER_SHIFT on diagonals inside the gyrus and on edges shared with another outline
 * of the same label, so that pieces of one gyrus overlap there and the union of their cones stays
 * deep inside — otherwise the lobe fallback would show through along those lines).
 */
interface Piece { planes: V3[]; shift: number[]; box: Box }
const INNER_SHIFT = 0.004;
function layout(): Layout {
  if (LAYOUT) return LAYOUT;
  const V = vertices();
  // undirected outline edges → labels of the outlines using them
  const edgeKey = (a: string, b: string) => (a < b ? `${a}|${b}` : `${b}|${a}`);
  const edgeLabels = new Map<string, string[]>();
  for (const c of CELLS) c.v.forEach((a, i) => { const k = edgeKey(a, c.v[(i + 1) % c.v.length]); edgeLabels.set(k, [...(edgeLabels.get(k) ?? []), c.l]); });
  // outlines shared by several cells (split by half-spaces) are decomposed once
  const memo = new Map<string, { ix: number[]; planes: V3[]; box: Box }[]>();
  const cells = CELLS.map((c) => {
    const key = c.v.join(',');
    let raw = memo.get(key);
    if (!raw) {
      const d = c.v.map((k) => { const p = V[k]; if (!p) throw new Error(`brain: unknown vertex ${k}`); return norm(sub(p, APEX)); });
      raw = convexPieces(d, `${c.l}[${key}]`).map((ix) => { const pd = ix.map((i) => d[i]); return { ix, planes: piecePlanes(pd), box: pieceBox(pd) }; });
      memo.set(key, raw);
    }
    const n = c.v.length;
    const pieces: Piece[] = raw.map(({ ix, planes, box }) => ({
      planes, box,
      shift: ix.map((a, i) => {
        const b = ix[(i + 1) % ix.length];
        if ((a + 1) % n !== b && (b + 1) % n !== a) return INNER_SHIFT; // diagonal
        const users = edgeLabels.get(edgeKey(c.v[a], c.v[b])) ?? [];
        return !c.half && users.length > 1 && users.every((l) => l === c.l) ? INNER_SHIFT : 0;
      }),
    }));
    return { l: c.l, pieces, half: c.half };
  });
  LAYOUT = { V, cells };
  return LAYOUT;
}

/** The surfaces cut out of the hemisphere (tools/brain/bakeGyri.ts): how shallow the folds are there and how far around them it reaches. */
export function brainCuts(): { node: CNode; shallow: number; reach: number }[] {
  // cerebellum (tentorium), brainstem, cerebellopontine angle, petrous ridge, orbit roof
  const S0 = [0.0010, 0.0012, 0.0012, 0.0010, 0.0009, 0.0013], R0 = [0.0045, 0.0040, 0.0040, 0.0045, 0.0040, 0.0060];
  return carves().map((c, i) => ({ node: compile(c.node, DUMMY), shallow: S0[i], reach: R0[i] }));
}

/** The smooth left hemisphere (tools): its field, and whether a direction from the apex points at labelled cortex. */
export const brainBase = (): CNode => hc();

/** Outline vertices, cells (convex pieces: inward plane normals through the apex + bounds) and sulci of the left hemisphere. */
export function brainLayout() {
  const L = layout();
  return { apex: APEX, warnings: WARNINGS, vertices: L.V, cells: CELLS.map((c, i) => ({ ...c, pieces: L.cells[i].pieces })), sulci: SULCI };
}

/** Frontal / parietal boundary (the central sulcus lies close to it) and parieto-occipital boundary. */
const CENTRAL_PLANE = { p: [0, 1.736, -0.004] as V3, n: [0, 0.30, 0.954] as V3 };
const PO_PLANE = { p: [0, 1.712, -0.066] as V3, n: [0, -0.33, -0.944] as V3 };

/**
 * Lobe labels as the fallback wherever no gyrus cone reaches (depths of the sulci, the interior):
 * the base is 'parietal'; the frontal and occipital regions (+ LABEL_EPS/2) and the temporal region
 * below the lateral sulcus (+ 3/4 LABEL_EPS, wins where they overlap) take their labels from it.
 */
function lobes(): SdfNode[] {
  const temporal = S.inter(halfBox([0, 1.6606, 0], [0, -1, -0.353], 0.2), S.box([0.126, 1.60, -0.044], [0.1, 0.1, 0.086]));
  return [
    S.tag(carvedBase(), GRAY, 'nerv_parietal_lobe'),
    S.labelOnly(S.tag(S.inter(halfBox(CENTRAL_PLANE.p, CENTRAL_PLANE.n, 0.2), S.offset(carvedBase([0, 1.6, -0.02, 0.07, 1.75, 0.09]), LABEL_EPS / 2)), GRAY, 'nerv_frontal_lobe')),
    S.labelOnly(S.tag(S.inter(halfBox(PO_PLANE.p, PO_PLANE.n, 0.2), S.offset(carvedBase([0, 1.6, -0.11, 0.07, 1.75, -0.04]), LABEL_EPS / 2)), GRAY, 'nerv_occipital_lobe')),
    S.labelOnly(S.tag(S.inter(temporal, S.offset(carvedBase([0.026, 1.58, -0.09, 0.07, 1.70, 0.042]), LABEL_EPS * 0.75)), GRAY, 'nerv_temporal_lobe')),
  ];
}

/**
 * Left cortex: the lobes plus, per gyrus label, the base inflated by LABEL_EPS and clipped to the union
 * of its cones (convex pieces) within its bounds: inside its cones a gyrus wins the label, while
 * the geometry stays the base itself (no seams along the cone planes). One base copy per label keeps
 * evaluation cheap.
 */
const LABEL_EPS = 0.00005;
const boxNode = (b: Box) => S.box([(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2], [(b[3] - b[0]) / 2, (b[4] - b[1]) / 2, (b[5] - b[2]) / 2]);
function cortexL(): SdfNode {
  const L = layout();
  const out: SdfNode[] = lobes();
  const byLabel = new Map<string, Cell[]>();
  for (const c of L.cells) byLabel.set(c.l, [...(byLabel.get(c.l) ?? []), c]);
  for (const [label, cells] of byLabel) {
    const cones: SdfNode[] = [];
    let bb: Box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
    for (const c of cells) {
      const extra = (c.half ?? []).map((h) => S.plane(mul(h.n, -1), -dot(h.n, h.p)));
      for (const pc of c.pieces) {
        for (let k = 0; k < 3; k++) { bb[k] = Math.min(bb[k], pc.box[k]); bb[k + 3] = Math.max(bb[k + 3], pc.box[k + 3]); }
        cones.push(S.inter(...pc.planes.map((m, i) => S.plane(mul(m, -1), -dot(m, APEX) + pc.shift[i])), ...extra));
      }
    }
    out.push(S.labelOnly(S.tag(S.inter(boxNode(bb), cones.length > 1 ? S.union(...cones) : cones[0], S.offset(carvedBase(bb), LABEL_EPS)), GRAY, label)));
  }
  return S.union(...out);
}
/** A folded hemisphere: the smooth one (left, or its mirror image) with the secondary sulci of its side. */
const folded = (cortex: SdfNode, side: 0 | 1): SdfNode => S.disp(cortex, 'gyri', FOLD_DEPTH, 1 / FOLD_SINK, { seed: side, sink: SULCUS_T });


// ───────────────────────────── sulci ─────────────────────────────

/**
 * Sulcus lines: the outline edges projected radially from the apex, sampled every STEP, with the
 * corners at the outline vertices rounded (ROUND passes of a [¼ ½ ¼] filter) and a natural meander
 * (≤ ≈ 1 mm sideways) on top. A line stays exactly on its end points and on the vertices where another
 * sulcus starts (junctions), and within ≈ 1.5 mm of the gyral boundary everywhere. The polyline is then
 * thinned to TOL (it follows the surface: no deeper middles and no dams at the joints), with segments of
 * at most SEG. Grooves taper over END towards their free ends.
 */
const STEP = 0.0015, ROUND = 14, SEG = 0.011, TOL = 0.00034, END = 0.008;
/** Outline vertices at which some sulcus starts or ends. */
let JUNCTIONS: Set<string> | null = null;
/** Surface polyline of a sulcus (see STEP), in the left hemisphere; `phase` selects the meander. */
function sulcusLine(V: Record<string, V3>, keys: string[], phase: number, calm = 1): V3[] {
  JUNCTIONS ??= new Set(SULCI.flatMap((sd) => [sd.v[0], sd.v[sd.v.length - 1]]));
  let P: V3[] = [project(V[keys[0]])];
  const pin: boolean[] = [true];
  for (let i = 0; i + 1 < keys.length; i++) {
    const a = V[keys[i]], b = V[keys[i + 1]], n = Math.max(2, Math.ceil(len(sub(project(b), P[P.length - 1])) / STEP));
    for (let j = 1; j <= n; j++) { P.push(project(lerp(a, b, j / n))); pin.push(j === n && (i + 2 === keys.length || JUNCTIONS.has(keys[i + 1]))); }
  }
  const n = P.length;
  for (let it = 0; it < ROUND; it++) P = P.map((p, i) => (pin[i] ? p : add(mul(p, 0.5), mul(add(P[i - 1], P[i + 1]), 0.25))));
  // arc length to the nearest pinned point: the meander starts from nothing there
  const s: number[] = [0], near: number[] = pin.map((x) => (x ? 0 : Infinity));
  for (let i = 1; i < n; i++) { const l = len(sub(P[i], P[i - 1])); s.push(s[i - 1] + l); near[i] = Math.min(near[i], near[i - 1] + l); }
  for (let i = n - 2; i >= 0; i--) near[i] = Math.min(near[i], near[i + 1] + s[i + 1] - s[i]);
  const f = hc();
  P = P.map((p, i) => {
    const t = norm(sub(P[Math.min(n - 1, i + 1)], P[Math.max(0, i - 1)])), w = Math.min(1, near[i] / 0.007);
    const q = calm * (0.00075 * Math.sin(phase + s[i] / 0.0037) + 0.00045 * Math.sin(1.7 * phase + 1 + s[i] / 0.0021));
    return pin[i] ? p : project(add(p, mul(norm(cross(norm(gradient(f, p[0], p[1], p[2])), t)), w * w * (3 - 2 * w) * q)));
  });
  // thin out (Douglas–Peucker)
  const out: V3[] = [P[0]];
  const thin = (i0: number, i1: number): void => {
    const a = P[i0], ab = sub(P[i1], a), l2 = dot(ab, ab) || 1;
    let far = 0, k = -1;
    for (let i = i0 + 1; i < i1; i++) {
      const q = sub(P[i], a), h = Math.max(0, Math.min(1, dot(q, ab) / l2)), d = len(sub(q, mul(ab, h)));
      if (d > far) { far = d; k = i; }
    }
    if (k < 0 || (far <= TOL && Math.sqrt(l2) <= SEG)) { out.push(P[i1]); return; }
    if (far <= TOL) k = (i0 + i1) >> 1;
    thin(i0, k); thin(k, i1);
  };
  thin(0, n - 1);
  return out;
}
/** Meander phase of sulcus i in the left / right hemisphere (natural asymmetry). */
const PHASE = (i: number, right: boolean): number => i * 1.7 + (right ? 2.1 : 0);

/**
 * Groove along a surface line of the LEFT hemisphere (inwards along −∇ of the base, or along `dir`),
 * per segment of the line:
 *  - the channel: a capsule (round cone where the groove tapers) of radius CHANNEL·r centred on the
 *    surface — a rounded channel ≈ 2–3 mm wide; the folds ('gyri') carve wider and deeper around it, so
 *    from a distance a sulcus reads as a soft groove; neighbouring capsules share their end spheres, so the
 *    channel is continuous along the bends;
 *  - the slit: a rounded slab (half width SLIT·r) hanging from its mouth line on the channel floor
 *    down to `depth`. The mouth points (surface point + MOUTH half widths above the floor along the
 *    inward direction) are shared by neighbouring slabs, so where the inward direction turns the slit
 *    stays continuous at its mouth (the slabs only diverge deep inside it). Its walls are the dark
 *    sulcal cortex (SULCUS_T): the dark line along the groove floor; up close a real slit;
 *  - LIP_K rounds the slit lips into the channel floor (and blends their tissues: the floor darkens
 *    towards the slit even where coarse cells miss the slit itself).
 * Towards free ends the groove tapers (W: radius, slit width and depth). `mirror` builds the
 * right-hemisphere copy (same inward directions, mirrored).
 *
 * (Iteration 3 built a lip tube plus a slit of 3–4 stacked tubes — 1.8× the brain's meshing cost of
 * iteration 1; iteration 4 one bare slab per ≤ 22 mm: the 1–1.5 mm slits were not resolved by coarse
 * cells and read as thin cuts or strips.)
 */
function groove(line: V3[], r: number, depth: number, ends: [boolean, boolean], phase: number | null, mirror = false, dir?: V3): SdfNode {
  const { P, IN, W } = grooveFrame(line, ends, phase, mirror, dir);
  const parts: SdfNode[] = [];
  for (let i = 0; i + 1 < P.length; i++) {
    const a = P[i], b = P[i + 1];
    if (len(sub(b, a)) < 1e-6) continue;
    const ra = CHANNEL * r * W[i], rb = CHANNEL * r * W[i + 1];
    const chan = Math.abs(ra - rb) < 1e-7 ? S.capsule(a, b, ra, { t: GRAY }) : S.cone(a, b, ra, rb, { t: GRAY });
    const hw = SLIT * r * (0.4 + 0.6 * Math.min(W[i], W[i + 1]));
    const ha = Math.max(0, ra - MOUTH * hw), hb = Math.max(0, rb - MOUTH * hw);
    const ma = add(a, mul(IN[i], ha)), mb = add(b, mul(IN[i + 1], hb));
    const l = len(sub(mb, ma));
    const t = mul(sub(mb, ma), 1 / l);
    let d = add(IN[i], IN[i + 1]);
    d = norm(sub(d, mul(t, dot(d, t))));
    const h = Math.max(depth * (W[i] + W[i + 1]) / 2 - (ha + hb) / 2, 2 * hw);
    const slit = S.box(add(mul(add(ma, mb), 0.5), mul(d, h / 2)), [l / 2 + hw, h / 2, hw], { m: frame(t, d, cross(t, d)), round: hw * 0.999, t: SULCUS_T });
    parts.push(S.smooth(LIP_K, chan, slit));
  }
  return S.union(...parts);
}

/**
 * Points of a groove (surface line + a gentle sideways wiggle of the given phase, if any), inward
 * directions and the taper towards free ends (1 → 0.35 over END).
 */
function grooveFrame(line: V3[], ends: [boolean, boolean], phase: number | null, mirror = false, dir?: V3): { P: V3[]; IN: V3[]; W: number[] } {
  const f = hc();
  const n = line.length;
  // arc length for the end taper and the gentle wiggle
  const s: number[] = [0];
  for (let i = 1; i < n; i++) s.push(s[i - 1] + len(sub(line[i], line[i - 1])));
  const L = s[n - 1] || 1;
  const P: V3[] = [], IN: V3[] = [], W: number[] = [];
  for (let i = 0; i < n; i++) {
    const g = norm(gradient(f, line[i][0], line[i][1], line[i][2]));
    const t = norm(sub(line[Math.min(n - 1, i + 1)], line[Math.max(0, i - 1)]));
    const side = norm(cross(g, t));
    const wig = phase === null ? 0 : 0.0005 * Math.sin(phase + s[i] / 0.007) * Math.min(1, s[i] / 0.006, (L - s[i]) / 0.006);
    const p = add(line[i], mul(side, wig)), d = dir ?? mul(g, -1);
    P.push(mirror ? mxp(p) : p);
    IN.push(mirror ? [-d[0], d[1], d[2]] : d);
    const e0 = ends[0] ? Math.min(1, s[i] / END) : 1, e1 = ends[1] ? Math.min(1, (L - s[i]) / END) : 1;
    W.push(0.35 + 0.65 * Math.sqrt(Math.min(e0, e1)));
  }
  return { P, IN, W };
}

/**
 * Stem of the lateral sulcus: the cleft between the orbital surface of the frontal lobe and the
 * temporal pole, from the basal surface up and back towards the limen insulae. Its line is where the
 * plane STEM_FRONT meets the surface (from the lateral surface to 2.6 cm from the midline).
 */
function stemLine(): V3[] {
  const out: V3[] = [];
  const { p } = STEM_FRONT;
  for (let x = 0.0585; x >= 0.0255; x -= 0.003) {
    const o: V3 = [x, p[1] - STEM_DIR[1] * 0.03, p[2] - STEM_DIR[2] * 0.03];
    const q = hit(o, STEM_DIR, 0.06);
    if (q !== o) out.push(q);
  }
  return out;
}

/**
 * Grooves of the named sulci of the LEFT hemisphere (`right`: of the right one, mirrored to the left) as built (tools / tests): label, groove radius r
 * (channel radius CHANNEL·r·w, slit half width ≤ SLIT·r), depth, and per line point the position,
 * inward direction and taper w.
 */
export function brainSulci(right = false): { l: string; r: number; depth: number; P: V3[]; IN: V3[]; W: number[] }[] {
  const { V } = layout();
  return SULCI.map((sd, i) => ({ l: sd.l, r: sd.r, depth: sd.depth, ...grooveFrame(sulcusLine(V, sd.v, PHASE(i, right), sd.calm), sd.ends ?? [true, true], null) }));
}
/** Line of the stem of the lateral sulcus on the surface, continued to the lateral sulcus (tools/brain/bakeGyri.ts). */
export const brainStem = (): V3[] => { const { V } = layout(); return [project(V.LS1), project(V.LS0), ...stemLine()]; };
/** Groove dimensions per unit r (tools / tests). */
export const SULCUS_PROFILE = { channel: CHANNEL, slit: SLIT, mouth: MOUTH };

/**
 * The sulci built as clefts of their own, on both sides (the others are folds of the cortex, 'gyri'): the stem of
 * the lateral sulcus and the callosal sulcus, which also has to part the cortex from the corpus callosum.
 */
function stemClefts(): SdfNode {
  const stem = stemLine().filter((_, i, all) => i % 3 === 0 || i === all.length - 1);
  const { V } = layout(), i = SULCI.findIndex((s) => s.l === 'nerv_callosal_sulcus'), cs = SULCI[i];
  const callosal = [false, true].map((right) => groove(sulcusLine(V, cs.v, PHASE(i, right), cs.calm), cs.r, cs.depth, cs.ends ?? [true, true], null, right));
  return S.union(
    S.tag(S.union(groove(stem, 0.0013, STEM_DEPTH, [false, true], 0.4, false, STEM_DIR), groove(stem, 0.0013, STEM_DEPTH, [false, true], 2.5, true, STEM_DIR)), undefined, 'nerv_lateral_sulcus'),
    S.tag(S.union(...callosal), undefined, cs.l),
  );
}

/**
 * Names of the sulci on the walls of the folds: below WALL_TOP the banks of a named groove answer with the
 * sulcus, the crowns above with their gyri (label-only copies of the folded base along each line).
 */
const WALL_TOP = 0.0010, WALL_R = 0.0026;
function sulcusWalls(): SdfNode[] {
  return [false, true].flatMap((right) => brainSulci(right).map((s) => {
    const pts = s.P.map((p, i) => add(p, mul(s.IN[i], WALL_TOP + WALL_R))), rs = s.W.map((w) => WALL_R * w);
    const bb = [0, 1, 2].map((k) => Math.min(...pts.map((p) => p[k])) - 0.012).concat([0, 1, 2].map((k) => Math.max(...pts.map((p) => p[k])) + 0.012)) as Box;
    const m = (n: SdfNode): SdfNode => (right ? S.mirrorX(n) : n);
    return S.labelOnly(S.tag(S.inter(m(S.tube(pts, rs)), S.offset(folded(m(carvedBase(bb)), right ? 1 : 0), 2 * LABEL_EPS)), SULCUS_T, s.l));
  }));
}

/** The folded surface of a hemisphere, in place (the courses of the pial vessels are laid on it). */
export function foldedHemisphere(right: boolean): CNode {
  return compile(right ? folded(S.mirrorX(carvedBase()), 1) : folded(carvedBase(), 0), DUMMY);
}

// ───────────────────────────── cerebellum, brainstem, base ─────────────────────────────

/**
 * Cerebellum: two full hemispheres and the vermis between them (cerebellumBody()) with folia, clear of the brainstem (≥ 1.5 mm: cisterns) and of a capsule
 * along the floor of the fourth ventricle whose surface lies ≈ 9 mm behind the floor at the fastigium
 * (the apex of the ventricle's roof reaches ≈ 2 mm into the vermis; its thin vela lie in front of the
 * cerebellum) and ≈ 10 mm behind it at the obex (cisterna magna, into which the median aperture opens).
 * The middle cerebellar peduncles join it to the pons; the flocculi lie at the lateral apertures.
 */
function cerebellum(): SdfNode {
  const cb = S.disp(cerebellumBody(), 'folia', FOLIA_MAX, 1 / FOLIA_SINK, { sink: FOLIA_T });
  const carved = S.subtract(cb, S.union(
    S.offset(stemCore(), 0.0015),
    S.capsule(stemPoint(-0.004, 0.0060), stemPoint(0.050, 0.0005), 0.0125),
  ), 0.0015);
  const vermisBox = S.box([0, 1.624, -0.058], [VERMIS, 0.03, 0.04]);
  // flocculus: a small lobule on the front of the cerebellum, over the lateral aperture of the fourth
  // ventricle at the cerebellopontine angle (on its stalk from the hemisphere above)
  const fl = stemPoint(0.0193, -0.0010, 0.0180);
  const flocculus = S.disp(S.smooth(0.0012,
    S.ellipsoid(fl, [0.0026, 0.0018, 0.0022], { m: STEM_M }),
    S.capsule(fl, stemPoint(0.0170, -0.0055, 0.0175), 0.0014),
  ), 'waves', 0.0002, 1795, { axis: [0, 1, -0.38], seed: 3 });
  return S.union(
    // (the vermis is a label on the same surface: cut out as a solid of its own it showed two seams)
    S.labelOnly(S.tag(S.inter(vermisBox, S.offset(carved, LABEL_EPS)), 'cerebellum', 'nerv_vermis')),
    S.tag(S.union(carved, flocculus, S.mirrorX(flocculus)), 'cerebellum', 'nerv_cerebellum'),
  );
}

function brainstem(): SdfNode {
  const W = { t: WHITE };
  const mid = S.smooth(0.003,
    S.cone(MID.a, MID.b, MID.ra, MID.rb, W),
    // cerebral peduncles diverging up and forward from the upper border of the pons
    S.capsule([0.0045, 1.6400, -0.0110], [0.0130, 1.6530, -0.0030], 0.0052, W),
    S.capsule([-0.0045, 1.6400, -0.0110], [-0.0130, 1.6530, -0.0030], 0.0052, W),
    // colliculi (tectum) behind the aqueduct: the superior pair under the pineal body, the inferior
    // pair above the superior angle of the fourth ventricle
    ...[1, -1].flatMap((s) => [S.sphere([s * 0.0043, 1.6528, -0.0195], 0.0030, W), S.sphere([s * 0.0040, 1.6475, -0.0205], 0.0026, W)]),
  );
  const pons = S.smooth(0.004,
    S.ellipsoid(PONS.c, PONS.r, { m: STEM_M, ...W }),
    floorBody('pons', W),
    // middle cerebellar peduncles: back and out into the cerebellar hemispheres, above the lateral recesses
    S.capsule(stemPoint(0.0090, 0.0040, 0.0080), [0.0220, 1.6330, -0.0350], 0.0050, W),
    S.capsule(stemPoint(0.0090, 0.0040, -0.0080), [-0.0220, 1.6330, -0.0350], 0.0050, W),
  );
  const medulla = S.smooth(0.003,
    S.cone(MEDULLA.a, BS_BOT, MEDULLA.ra, MEDULLA.rb, W),
    floorBody('medulla', W),
    S.ellipsoid([0.0065, 1.6130, -0.0225], [0.0024, 0.0055, 0.0026], W), // olives
    S.ellipsoid([-0.0065, 1.6130, -0.0225], [0.0024, 0.0055, 0.0026], W),
  );
  return S.union(
    S.tag(mid, WHITE, 'nerv_midbrain'),
    S.tag(pons, WHITE, 'nerv_pons'),
    S.tag(medulla, WHITE, 'nerv_medulla'),
  );
}

/** Optic nerves (chiasm → orbit apex, where the eye module's optic nerve begins), chiasm and tracts. */
function opticPathway(): SdfNode {
  const half = S.union(
    // intracranial part through the optic canal (skeleton/skull.ts carve) to 1.5 mm past the orbit apex
    // from the chiasm forwards, slightly down and out to the optic canal (≈ 10 mm in the skull)
    S.tag(S.tube([add(CHIASM, [0.0040, -0.0003, 0.0030]), [0.0085, 1.6372, 0.0335], ORBIT_APEX_L, add(ORBIT_APEX_L, [0.0015, 0.0003, 0.0015])], 0.0019, { t: NERVE }), NERVE, 'nerv_optic_nerve'),
    // tracts: back and out around the cerebral peduncles to the lateral geniculate bodies under the pulvinars
    S.tag(S.tube([add(CHIASM, [0.0045, 0.0005, -0.0030]), [0.0110, 1.6430, 0.0085], [0.0165, 1.6470, -0.0020], [0.0200, 1.6505, -0.0110]], [0.0017, 0.0016, 0.0016, 0.0015], { smooth: 3, t: WHITE }), WHITE, 'nerv_optic_tract'),
  );
  return S.union(
    half, S.mirrorX(half),
    S.tag(S.ellipsoid(CHIASM, [0.0072, 0.0021, 0.0046]), NERVE, 'nerv_optic_chiasm'),
  );
}

function baseStructures(): SdfNode {
  return S.union(
    // pituitary gland in the sella turcica + infundibulum: a funnel from the tuber cinereum (behind
    // the chiasm; the infundibular recess reaches into it) down to the gland
    S.tag(S.smooth(0.0015,
      S.ellipsoid([SELLA[0], SELLA[1] - 0.0002, SELLA[2]], [0.0055, 0.0038, 0.0045]),
      S.cone([0, 1.6290, 0.0185], [0, 1.6418, 0.0135], 0.0012, 0.0026),
    ), 'brain_gray', 'nerv_pituitary'),
    // mammillary bodies (hypothalamus)
    S.tag(S.union(S.sphere(MAMMILLARY_L, 0.0024), S.sphere(mxp(MAMMILLARY_L), 0.0024)), WHITE, 'nerv_hypothalamus'),
    // olfactory bulbs and tracts lying in the olfactory sulci on the cribriform plate
    S.tag(S.union(...[1, -1].map((s) => S.smooth(0.001,
      S.ellipsoid([s * 0.0055, CRIBRIFORM_Y + 0.0015, 0.0620], [0.0020, 0.0012, 0.0062]),
      S.tube([[s * 0.0055, CRIBRIFORM_Y + 0.0018, 0.0560], [s * 0.0075, CRIBRIFORM_Y + 0.0025, 0.0450], [s * 0.0095, CRIBRIFORM_Y + 0.0040, 0.0360]], 0.0009),
    ))), 'brain_white', 'nerv_olfactory'),
  );
}

/** Whole brain (solid, nervous layer). Ventricles are carved by the csf lumen automatically. */
export function brain(): SdfNode {
  const left = cortexL();
  // the sulci are an exact carving at every level of detail: the mesher's wall thickening tells a
  // groove buried in the cortex from a hollowing (meshing/thicken.ts classifySub) and leaves it exact
  const cerebrum = S.subtract(S.union(folded(left, 0), folded(S.mirrorX(left), 1), midline(), ...sulcusWalls()), stemClefts(), SULCUS_K);
  // basal (chiasmatic) cistern around the chiasm / pituitary stalk, open to the base of the brain:
  // exposes the optic pathway from below; its roof (tuber cinereum, lamina terminalis) stays ≥ 1.5 mm
  // thick under the recesses of the third ventricle
  const cistern = basalCistern();
  const hind = S.subtract(S.union(cerebellum(), brainstem()), S.tag(S.offset(petrousKeepout(), 0.003), 'cerebellum', 'nerv_cerebellum'), 0.0010);
  const parts = S.subtract(S.union(cerebrum, hind), S.tag(cistern, GRAY, 'nerv_hypothalamus'), 0.0010);
  return S.union(parts, opticPathway(), baseStructures());
}

/** Exported for POIs / paths. */
export const BRAIN_CENTER: V3 = [0, 1.680, -0.010];
export { mxp };
