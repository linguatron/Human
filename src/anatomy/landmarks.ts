/**
 * SHARED ANATOMICAL LANDMARKS — the single source of truth for where things are.
 *
 * Units: metres. +Y up, +Z forward (face direction), +X = the body's LEFT side.
 * Origin: floor, midway between the feet. Adult, 1.75 m, A-pose (arms ~15° from the torso).
 *
 * Every content module must place its structures relative to these landmarks so independently
 * written modules fit together. "R" = body's right side (negative X), "L" = left (positive X).
 * Helpers `R(p)` / `Lf(p)` produce mirrored points.
 *
 * CORRIDORS are capsule chains reserved for a structure (lumen + wall). Other modules must keep
 * their structures at least `CLEARANCE` away from corridors they do not own.
 */
import type { SdfNode, V3 } from '../sdf/types';
import * as S from '../sdf/build';
import { add, mul, norm, sub as vsub, lerp } from '../sdf/math';

export const CLEARANCE = 0.0015;

/**
 * Pairs of modules whose lumens are ALLOWED to connect (shared cavities).
 * Any other lumen-lumen contact is a bug (e.g. an artery opening into the oesophagus).
 */
export const LUMEN_CONNECTIONS: [string, string][] = [
  ['respiratory', 'digestive'], // pharynx is shared by the airway and the food passage
  ['respiratory', 'ear'],       // Eustachian tube opens into the nasopharynx
  // the thoracic duct opens into the left venous angle (lymphatic/gen.ts keeps it ≥ 1.5 mm from every
  // other lumen elsewhere: only this pair is unchecked by the validator)
  ['lymphatic', 'cardio'],
];

/** Mirror a left-side point to the right side (and vice versa). */
export const mx = (p: V3): V3 => [-p[0], p[1], p[2]];

// ───────────────────────────── HEAD ─────────────────────────────
export const HEAD = {
  vertex: [0, 1.75, -0.012] as V3,
  /** Centre of the skull vault. */
  center: [0, 1.668, -0.010] as V3,
  /** Soft-tissue glabella (≈ 11 mm above the nasion; facial thirds trichion–glabella ≈ glabella–
   *  subnasale ≈ subnasale–menton ≈ 64–70 mm) and nasion (deepest point between the forehead and the
   *  nose, ≈ 11 mm above the eye centres, level with the upper lid crease). */
  glabella: [0, 1.655, 0.0897] as V3,
  nasion: [0, 1.644, 0.0866] as V3,
  /** Eyeball centres (≈ half-way between the vertex and the menton); radius EYE_R. Cornea apex ≈ centre + (0,0,EYE_R+0.0025). */
  eyeL: [0.032, 1.633, 0.066] as V3,
  eyeR: [-0.032, 1.633, 0.066] as V3,
  eyeRadius: 0.012,
  noseTip: [0, 1.596, 0.1165] as V3,
  /** Subnasale ≈ level with the anterior nasal spine: nasion → subnasale ≈ 55 mm, upper lip (subnasale → stomion) ≈ 22 mm. */
  subnasale: [0, 1.5855, 0.0990] as V3,
  /** Nostril (naris) opening centres on the skin; openings face down (slightly forward) along nostrilDir:
   *  the nose base rises ≈ 20° towards the tip (columella–lip angle ≈ 105°).
   *  The alar base lies about level with the nasal floor (AIRWAY.nasalCavity). */
  nostrilL: [0.0085, 1.5880, 0.1045] as V3,
  nostrilR: [-0.0085, 1.5880, 0.1045] as V3,
  nostrilDir: norm([0, -0.94, 0.34]) as V3,
  /** Mouth (stomion): slightly open (landmark gap 8 mm, lips ≈ 5.4 mm apart) so the observer can fly in. */
  mouthCenter: [0, 1.564, 0.094] as V3,
  mouthCornerL: [0.025, 1.565, 0.083] as V3,
  mouthCornerR: [-0.025, 1.565, 0.083] as V3,
  upperLipY: 1.568,
  lowerLipY: 1.560,
  /** Soft-tissue pogonion (≈ 4 mm behind the lower lip, in front of the mentolabial sulcus; ≈ 11 mm in
   *  front of the bony chin); soft-tissue menton ≈ 49 mm below the stomion. */
  chin: [0, 1.5325, 0.0928] as V3,
  /** Ear canal entrance (porus acusticus externus) on the skin, ≈ 18 mm below the eye centres (the
   *  porion lies about level with the orbitale: Frankfurt horizontal). */
  earCanalEntryL: [0.071, 1.615, -0.008] as V3,
  earCanalEntryR: [-0.071, 1.615, -0.008] as V3,
  /** Auricle (pinna) centre — the auricle is built by the ear module. */
  auricleL: [0.076, 1.618, -0.016] as V3,
  auricleR: [-0.076, 1.618, -0.016] as V3,
};

/** Ear internal landmarks (left side; use mx() for right). */
export const EAR = {
  canalEntry: HEAD.earCanalEntryL,
  /** Eardrum centre; disc radius ≈ 4.5 mm, tilted. */
  eardrum: [0.050, 1.616, -0.005] as V3,
  /** Tympanic (middle ear) cavity centre; ≈ 15 mm tall, 6 mm wide (x), 12 mm deep (z). */
  tympanic: [0.045, 1.617, -0.004] as V3,
  /** Cochlea centre (base diameter ≈ 9 mm, 2.75 turns); axis points forward-lateral-down. */
  cochlea: [0.036, 1.612, 0.004] as V3,
  vestibule: [0.039, 1.619, -0.006] as V3,
  /** Centre of the semicircular canal cluster (posterior-superior to the vestibule). */
  semicircular: [0.041, 1.624, -0.013] as V3,
  /** Eustachian tube: middle ear → nasopharynx lateral wall opening. */
  eustachianTympanic: [0.043, 1.614, 0.004] as V3,
  eustachianPharyngeal: [0.013, 1.600, 0.012] as V3,
};

/**
 * Brain envelope (shared by skull, brain and scalp). The brain fills it (minus ~1–2 mm);
 * the skull vault is roughly offset(envelope, +0.0085) minus offset(envelope, +0.002);
 * the scalp/head skin is ≈ offset(envelope, +0.0145) over the vault.
 * `{ base: true }` adds FRONTAL_BASE (the orbital surfaces of the frontal lobes): the cranial cavity
 * (skull) and the brain use it, the scalp (body/head.ts) uses the plain envelope.
 */
export function brainEnvelope(opts: { base?: boolean } = {}): SdfNode {
  const env = S.smooth(0.012,
    // cerebrum
    S.ellipsoid([0, 1.680, -0.010], [0.066, 0.058, 0.084]),
    // frontal pole slightly lower
    S.ellipsoid([0, 1.668, 0.030], [0.055, 0.045, 0.045]),
    // temporal lobes (sit ABOVE the ear structures)
    S.ellipsoid([0.048, 1.660, 0.006], [0.019, 0.019, 0.033]),
    S.ellipsoid([-0.048, 1.660, 0.006], [0.019, 0.019, 0.033]),
    // cerebellum
    S.ellipsoid([0, 1.624, -0.058], [0.050, 0.025, 0.032]),
    // brainstem down to the foramen magnum
    S.capsule([0, 1.648, -0.022], [0, 1.598, -0.034], 0.012),
  );
  if (!opts.base) return env;
  return S.smooth(0.010, env, FRONTAL_BASE());
}
/**
 * Orbital surfaces of the frontal lobes (part of `brainEnvelope({ base: true })`): they rest on the
 * orbital roofs and the cribriform plate, which lie as low as the eyes (HEAD.eyeL; ≈ 1–2 mm of bone
 * + 3 mm to the brain). Tucked under the frontal poles (front ≈ level with them). The scalp keeps the
 * plain envelope: this part lies deep under the brows, and its 14.5 mm offset would reach the upper lids.
 */
export const FRONTAL_BASE = (): SdfNode => S.ellipsoid([0, 1.6570, 0.0520], [0.0460, 0.0130, 0.0220]);
export const FORAMEN_MAGNUM: V3 = [0, 1.597, -0.035];

/**
 * Frontal sinus (left half; the right one is its mirror image): an air cavity in the frontal bone
 * behind the glabella and the superciliary arch, above the medial orbital roof, separated from its
 * partner by a bony septum at the midline. It drains through the frontonasal duct into the front of
 * the middle nasal meatus (respiratory/frontalSinus.ts). The skull keeps ≥ 2 mm of bone between it and
 * the anterior cranial fossa (skeleton/skull.ts anteriorFossaKeepout).
 */
export const FRONTAL_SINUS = {
  /** Vertical part behind the glabella: centre, radii (x, y, z) and the forward lean of its long axis
   *  (dz/dy: it follows the forehead, whose bone surface leans forward from the nasion upwards). */
  vertical: { c: [0.0085, 1.6590, 0.0771] as V3, r: [0.0062, 0.0125, 0.0040] as V3, lean: 0.16 },
  /** Lower lateral part over the medial orbital roof (supraorbital recess). */
  lateral: { c: [0.0135, 1.6530, 0.0762] as V3, r: [0.0070, 0.0040, 0.0030] as V3 },
  /** Floor part: the deepest, lowest part of the sinus over the anterior ethmoid and the medial orbital
   *  roof; it reaches back where the bone is thickest (glabella / brow ridge: 11–13 mm), pushing the
   *  inner table towards the anterior cranial fossa (≈ 11 mm of lumen front to back). */
  floor: { c: [0.0115, 1.6512, 0.0726] as V3, r: [0.0060, 0.0040, 0.0055] as V3 },
  /** Frontonasal duct: from the posteromedial sinus floor down through the anterior ethmoid, lateral to
   *  the attachment of the middle concha (between the nasal cavity and the medial orbital wall), to its
   *  opening on the lateral wall of the front of the middle meatus, under the concha (semilunar hiatus). */
  duct: [[0.0100, 1.6495, 0.0750], [0.0122, 1.6400, 0.0768], [0.0132, 1.6320, 0.0772], [0.0146, 1.6240, 0.0770], [0.0152, 1.6180, 0.0765], [0.0132, 1.6115, 0.0755]] as V3[],
  ductRadius: 0.0012,
};

// ───────────────────────────── NECK / AIRWAY ─────────────────────────────
export const AIRWAY = {
  /** Nasal cavity bounds (two halves separated by a midline septum ~2 mm thick).
   *  yMin = nasal floor (level with the alar base), yMax ≈ cribriform plate (≈ 7 mm above the eye centres). */
  nasalCavity: { xHalf: 0.016, yMin: 1.590, yMax: 1.640, zFront: 0.098, zBack: 0.030 },
  choanae: [0, 1.601, 0.028] as V3,
  nasopharynx: [0, 1.598, 0.011] as V3,
  oropharynx: [0, 1.556, 0.008] as V3,
  laryngopharynx: [0, 1.512, 0.005] as V3,
  epiglottisTip: [0, 1.530, 0.021] as V3,
  larynxInlet: [0, 1.506, 0.022] as V3,
  larynx: [0, 1.489, 0.030] as V3,
  vocalFoldsY: 1.484,
  /** Start of the trachea at the lower border of the cricoid cartilage (C6–C7). */
  tracheaTop: [0, 1.468, 0.026] as V3,
  /**
   * Carina (the ridge between the openings of the main bronchi) at the T4–T5 disc: the trachea is
   * ≈ 10.7 cm long, running down and back (≈ 9° from the vertical) in front of the oesophagus; its
   * lower end is pushed ≈ 4 mm to the right by the arch of the aorta (on its left, in front).
   * (≈ 1.6 cm below the sternal angle, 6.8 cm below the jugular notch.)
   */
  carina: [-0.004, 1.362, 0.010] as V3,
  /**
   * Proximal bronchi (centrelines from the bifurcation 7.5 mm above the carina, respiratory/bronchi.ts):
   * the right main bronchus (≈ 2.3 cm from the carina, 25° from the tracheal axis) ends where the upper
   * lobe bronchus leaves it, the bronchus intermedius (≈ 2.1 cm) where it divides into the middle and
   * lower lobe bronchi; the left main bronchus (≈ 4.9 cm, 43°) passes under the arch of the aorta, in
   * front of the oesophagus and the descending aorta, and divides under the arching left pulmonary artery.
   */
  rightMainEnd: [-0.0174, 1.3430, 0.0071] as V3,
  intermediusEnd: [-0.0250, 1.3260, -0.0030] as V3,
  leftMainEnd: [0.0310, 1.3300, -0.0010] as V3,
  /** Lung hila (roots: the bronchi and pulmonary vessels enter the lungs here, ≈ T5–T7). */
  hilumR: [-0.040, 1.322, 0.004] as V3,
  hilumL: [0.046, 1.324, -0.002] as V3,
  tracheaRadius: 0.0085,
  tracheaWall: 0.002,
};

/** Lung envelopes (bounding ellipsoid-ish regions inside the rib cage). */
export const LUNGS = {
  right: { center: [-0.068, 1.290, -0.005] as V3, radii: [0.058, 0.125, 0.085] as V3 },
  left: { center: [0.072, 1.285, -0.010] as V3, radii: [0.055, 0.125, 0.080] as V3 },
  /**
   * Diaphragm (upper surface of its abdominal-side body; the sheet is ±1.5 mm around it): right dome
   * top (≈ 6th rib in front, just below the nipple line), left dome top (≈ 1.5 cm lower), central
   * tendon under the heart (≈ xiphisternal level, 1–3 cm below the domes) — the heart's whole
   * diaphragmatic surface (ventricles, coronary sinus, IVC entry) rests on it.
   */
  domeRightY: 1.230,
  domeLeftY: 1.215,
  centralTendonY: 1.203,
};

// ───────────────────────────── DIGESTIVE ─────────────────────────────
export const DIGESTIVE = {
  oralCavity: { center: [0, 1.564, 0.060] as V3, half: [0.024, 0.012, 0.032] as V3 },
  /** Faucial isthmus: between the soft palate and the back of the tongue, opening into the oropharynx. */
  fauces: [0, 1.557, 0.027] as V3,
  esophagusTop: [0, 1.478, -0.006] as V3,
  /** Canonical esophagus centreline (lumen r ≈ 7 mm, wall 3 mm). */
  esophagus: [
    [0, 1.478, -0.006], [0, 1.43, -0.008], [0.0, 1.38, -0.012], [0.002, 1.32, -0.021],
    [0.006, 1.26, -0.024], [0.010, 1.20, -0.018], [0.016, 1.155, -0.012], [0.028, 1.128, -0.010],
  ] as V3[],
  cardia: [0.038, 1.118, -0.008] as V3,
  fundus: [0.066, 1.143, -0.010] as V3,
  stomachBody: [0.072, 1.085, 0.028] as V3,
  greaterCurvatureLow: [0.052, 1.038, 0.055] as V3,
  antrum: [0.015, 1.042, 0.060] as V3,
  pylorus: [-0.014, 1.050, 0.050] as V3,
  liver: { center: [-0.050, 1.100, 0.022] as V3, radii: [0.095, 0.062, 0.072] as V3 },
  gallbladder: [-0.045, 1.052, 0.074] as V3,
  spleen: [0.105, 1.110, -0.055] as V3,
  pancreasHead: [-0.024, 1.038, 0.012] as V3,
  pancreasTail: [0.090, 1.085, -0.035] as V3,
  /** Duodenum C-loop control points (lumen r ≈ 10.5–12 mm; as built by digestive/layout.ts). */
  duodenum: [
    [-0.015, 1.050, 0.050], [-0.037, 1.056, 0.036], [-0.056, 1.034, 0.020], [-0.032, 1.014, 0.019],
    [0.000, 1.014, 0.021], [0.021, 1.017, 0.019], [0.033, 1.027, 0.017],
  ] as V3[],
  duodenojejunalFlexure: [0.033, 1.027, 0.017] as V3,
  /**
   * Bounding box of the small-intestine lumen (≈ 3 m of jejunum + ileum, digestive/siPath.ts): the
   * first jejunal loops reach up behind the transverse colon on the left, the ileum down into the pelvis.
   */
  smallIntestineBox: { min: [-0.104, 0.886, -0.039] as V3, max: [0.107, 1.059, 0.089] as V3 },
  ileocecal: [-0.0625, 0.9745, 0.0085] as V3,
  /** Colon frame (lumen r ≈ 18–22.5 mm; refined to the neighbouring modules in digestive/layout.ts). */
  colon: [
    [-0.081, 0.967, 0.015], // cecum
    [-0.094, 0.992, -0.017], [-0.097, 1.010, -0.022], // ascending
    [-0.092, 1.032, 0.006], // hepatic flexure
    [-0.046, 1.026, 0.059], [0.025, 1.024, 0.062], [0.058, 1.024, 0.052], // transverse
    [0.102, 1.042, 0.008], // splenic flexure
    [0.103, 1.015, -0.026], [0.097, 0.993, -0.023], // descending
    [0.050, 0.962, 0.009], [-0.003, 0.924, -0.001], // sigmoid
    [-0.001, 0.895, -0.026], [0.000, 0.868, -0.046], // rectum
    [0.000, 0.838, -0.062], // anal canal
  ] as V3[],
  /** Anus opening on the skin (between the buttocks), canal points up-forward from here. */
  anus: [0, 0.818, -0.070] as V3,
  appendixBase: [-0.082, 0.902, 0.040] as V3,
};

/**
 * Kidneys (retroperitoneal, on the posterior abdominal wall): the left one ≈ T11/T12 – L2 (hilum ≈ L1),
 * the right one 1.5 cm lower, ≈ T12 – L3 (hilum ≈ L1/L2), under the liver. Bladder: the empty
 * bladder behind the pubic symphysis (centre and mean radius of the modelled organ).
 */
export const URINARY = {
  kidneyR: { center: [-0.068, 1.100, -0.060] as V3, radii: [0.026, 0.054, 0.019] as V3 },
  kidneyL: { center: [0.068, 1.115, -0.060] as V3, radii: [0.026, 0.054, 0.019] as V3 },
  bladder: { center: [0, 0.882, 0.038] as V3, radius: 0.023 },
};

// ───────────────────────────── HEART & GREAT VESSELS ─────────────────────────────
/**
 * Heart in its pose (cardio/heart.ts POSE): the long axis (base → apex) runs ≈ 51° to the left of the
 * sagittal plane and ≈ 27° below the horizontal; the diaphragmatic surface (ventricles back to the
 * coronary sinus) lies on the central tendon, the left atrium in front of the oesophagus.
 */
export const HEART = {
  center: [0.0186, 1.2385, 0.0459] as V3,
  /** Apex points down-left-forward. */
  apex: [0.0790, 1.2129, 0.0852] as V3,
  /** Approximate chamber centres. */
  RA: [-0.0209, 1.2444, 0.0397] as V3,
  RV: [0.0180, 1.2319, 0.0740] as V3,
  LA: [0.0130, 1.2705, 0.0084] as V3,
  LV: [0.0457, 1.2286, 0.0526] as V3,
};

export const VESSELS = {
  /**
   * Canonical aorta centreline: root → ascending → arch → descending → abdominal → bifurcation. lumen r ≈ 11.5 mm, wall 2 mm.
   * The first point is 9 mm above the aortic valve (cardio/heart.ts AV + 9 mm · AVn).
   * The arch (from [3], the sternal-angle level) rises up, back and to the left in front of and then to
   * the left of the trachea (its top, [4]–[5], ≈ 2.5 cm below the jugular notch: mid-manubrium) over the
   * left main bronchus and the left pulmonary artery, and ends at the left side of the T4–T5 disc ([6]),
   * where the descending aorta begins against the left anterolateral surface of the vertebral bodies
   * (wall ≈ 6–9 mm off the bone, room for the posterior intercostal arteries); it descends on the left of
   * T5–T11 and turns towards the midline in front of T12 (aortic hiatus).
   * Indices are shared: [0]–[1] root (heart.ts), [3]/[5]/[6] arch and descending (cardio/vessels.ts,
   * physio, the trachea's and the lungs' keep-outs), [6] on the descending aorta (diaphragm openings).
   */
  aorta: [
    [-0.0015, 1.2625, 0.0445], [-0.0065, 1.2985, 0.0485], [-0.006, 1.335, 0.048], [0.010, 1.360, 0.040],
    [0.032, 1.376, 0.006], [0.032, 1.375, -0.017], [0.025, 1.356, -0.042], [0.024, 1.280, -0.048],
    [0.026, 1.180, -0.042], [0.018, 1.130, -0.036], [0.012, 1.060, -0.023], [0.006, 1.000, -0.017],
  ] as V3[],
  aortaRadius: 0.0115,
  /** Inferior vena cava: from iliac confluence up through the liver to the right atrium. lumen r ≈ 11 mm. */
  ivc: [
    [-0.024, 0.975, -0.018], [-0.026, 1.040, -0.019], [-0.025, 1.100, -0.016], [-0.022, 1.160, -0.002],
    [-0.0205, 1.1960, 0.0210],
  ] as V3[],
  /** Superior vena cava down into the right atrium. lumen r ≈ 9 mm. */
  svc: [[-0.034, 1.375, 0.036], [-0.032, 1.330, 0.038], [-0.031, 1.278, 0.0385]] as V3[],
  /**
   * Pulmonary trunk from the pulmonary valve (cardio/heart.ts PV) up, back and to the left to the
   * bifurcation in the concavity of the aortic arch (wall ≈ 1.5 cm below its underside; lumen r ≈ 11 mm,
   * ≥ 3 mm behind the sternum).
   */
  pulmonaryTrunk: [[0.0218, 1.2732, 0.0641], [0.0275, 1.2890, 0.0630], [0.0330, 1.3040, 0.0585], [0.0370, 1.3175, 0.0505], [0.0390, 1.3285, 0.0410]] as V3[],
  carotidL: [[0.022, 1.365, 0.014], [0.024, 1.45, 0.014], [0.024, 1.52, 0.010], [0.020, 1.585, -0.008]] as V3[],
  jugularL: [[0.036, 1.38, 0.008], [0.037, 1.46, 0.006], [0.036, 1.54, 0.000], [0.032, 1.595, -0.016]] as V3[],
};

// ───────────────────────────── SPINE ─────────────────────────────
/**
 * Vertebral body centres from C1 (index 0) to L5 (index 23).
 * `rx`,`rz` = body half-width / half-depth; `h` = body half-height.
 * Spinal canal centre = body centre + (0, 0, -(rz + 0.011)).
 */
export const VERTEBRAE: { name: string; c: V3; rx: number; rz: number; h: number }[] = [
  { name: 'C1', c: [0, 1.586, -0.024], rx: 0.010, rz: 0.006, h: 0.005 },
  { name: 'C2', c: [0, 1.568, -0.022], rx: 0.010, rz: 0.008, h: 0.008 },
  { name: 'C3', c: [0, 1.548, -0.021], rx: 0.011, rz: 0.008, h: 0.006 },
  { name: 'C4', c: [0, 1.530, -0.022], rx: 0.011, rz: 0.008, h: 0.006 },
  { name: 'C5', c: [0, 1.512, -0.024], rx: 0.012, rz: 0.008, h: 0.006 },
  { name: 'C6', c: [0, 1.494, -0.028], rx: 0.012, rz: 0.008, h: 0.006 },
  { name: 'C7', c: [0, 1.474, -0.034], rx: 0.013, rz: 0.009, h: 0.007 },
  { name: 'T1', c: [0, 1.452, -0.044], rx: 0.013, rz: 0.010, h: 0.008 },
  { name: 'T2', c: [0, 1.428, -0.052], rx: 0.013, rz: 0.011, h: 0.009 },
  { name: 'T3', c: [0, 1.403, -0.058], rx: 0.014, rz: 0.012, h: 0.009 },
  { name: 'T4', c: [0, 1.377, -0.063], rx: 0.014, rz: 0.012, h: 0.010 },
  { name: 'T5', c: [0, 1.351, -0.067], rx: 0.015, rz: 0.013, h: 0.010 },
  { name: 'T6', c: [0, 1.324, -0.070], rx: 0.015, rz: 0.013, h: 0.010 },
  { name: 'T7', c: [0, 1.297, -0.072], rx: 0.016, rz: 0.014, h: 0.011 },
  { name: 'T8', c: [0, 1.269, -0.073], rx: 0.016, rz: 0.014, h: 0.011 },
  { name: 'T9', c: [0, 1.240, -0.073], rx: 0.017, rz: 0.015, h: 0.011 },
  { name: 'T10', c: [0, 1.210, -0.072], rx: 0.017, rz: 0.015, h: 0.012 },
  { name: 'T11', c: [0, 1.179, -0.070], rx: 0.018, rz: 0.015, h: 0.012 },
  { name: 'T12', c: [0, 1.147, -0.067], rx: 0.019, rz: 0.016, h: 0.012 },
  { name: 'L1', c: [0, 1.113, -0.063], rx: 0.021, rz: 0.016, h: 0.013 },
  { name: 'L2', c: [0, 1.078, -0.057], rx: 0.022, rz: 0.017, h: 0.013 },
  { name: 'L3', c: [0, 1.043, -0.051], rx: 0.023, rz: 0.017, h: 0.013 },
  { name: 'L4', c: [0, 1.008, -0.049], rx: 0.024, rz: 0.017, h: 0.013 },
  { name: 'L5', c: [0, 0.973, -0.052], rx: 0.024, rz: 0.017, h: 0.012 },
];
/** Sacrum: from S1 top to coccyx tip. */
export const SACRUM = { top: [0, 0.950, -0.060] as V3, tip: [0, 0.852, -0.088] as V3 };
export const spinalCanal = (i: number): V3 => {
  const v = VERTEBRAE[i];
  return [v.c[0], v.c[1], v.c[2] - (v.rz + 0.011)];
};
/** Spinal cord centreline: foramen magnum → conus at L1. Cord r ≈ 5 mm, dural sac r ≈ 8 mm. */
export function spinalCordPath(): V3[] {
  const pts: V3[] = [FORAMEN_MAGNUM];
  for (let i = 0; i <= 19; i++) pts.push(spinalCanal(i));
  return pts;
}

// ───────────────────────────── TORSO ─────────────────────────────
export const TORSO = {
  /** Jugular (suprasternal) notch: midline of the superior border of the manubrium, at the T2/T3 disc. */
  sternalNotch: [0, 1.4155, 0.059] as V3,
  /**
   * Sternum from manubrium top to xiphoid tip (front surface ≈ 8 mm under skin). The top is the superior
   * border beside the jugular notch (the notch dips ≈ 4.5 mm into it); skeleton/thorax.ts puts the sternal
   * angle at the T4/T5 disc and the xiphisternal joint at T9.
   */
  sternumTop: [0, 1.4205, 0.0726] as V3,
  sternumBottom: [0, 1.205, 0.100] as V3,
  nippleL: [0.095, 1.272, 0.112] as V3,
  nippleR: [-0.095, 1.272, 0.112] as V3,
  navel: [0, 1.030, 0.100] as V3,
  pubicSymphysis: [0, 0.875, 0.072] as V3,
  /** Approximate skin cross-sections (half-width x, front z, back z) at given heights. */
  sections: [
    { y: 1.44, hw: 0.175, front: 0.065, back: -0.085 }, // shoulder line (without deltoids)
    { y: 1.38, hw: 0.160, front: 0.095, back: -0.120 },
    { y: 1.27, hw: 0.160, front: 0.115, back: -0.135 }, // nipples
    { y: 1.17, hw: 0.148, front: 0.108, back: -0.125 },
    { y: 1.06, hw: 0.138, front: 0.098, back: -0.112 }, // waist
    { y: 0.98, hw: 0.155, front: 0.100, back: -0.112 },
    { y: 0.92, hw: 0.172, front: 0.092, back: -0.130 }, // hips / buttocks
    { y: 0.85, hw: 0.168, front: 0.080, back: -0.120 },
  ],
};

// ───────────────────────────── LIMBS ─────────────────────────────
/** Left-side joints (use mx() for right). Arms in A-pose, palms facing the thighs. */
export const LIMBS = {
  shoulder: [0.180, 1.420, -0.015] as V3,
  elbow: [0.255, 1.130, -0.035] as V3,
  wrist: [0.310, 0.875, -0.005] as V3,
  hip: [0.088, 0.905, -0.005] as V3,
  knee: [0.095, 0.490, 0.005] as V3,
  ankle: [0.100, 0.075, -0.025] as V3,
  heel: [0.100, 0.022, -0.062] as V3,
  /** Approximate soft-tissue radii along limbs (skin). */
  upperArmR: [0.046, 0.038] as [number, number],
  forearmR: [0.040, 0.026] as [number, number],
  thighR: [0.085, 0.055] as [number, number],
  calfR: [0.050, 0.034] as [number, number],
};

export interface Digit { name: string; joints: V3[]; radius: number }

/**
 * Hand layout for the LEFT hand (mx() every point for the right hand).
 * Hand hangs down along the forearm direction, palm facing the thigh (−X for the left hand),
 * thumb pointing forward (+Z). Returns wrist centre, palm frame and five digits; each digit's
 * `joints` = [base(CMC/MCP), next joints..., tip]. Skin radius per digit in `radius`.
 */
export function handLayout() {
  const wrist = LIMBS.wrist;
  const down = norm(vsub(wrist, LIMBS.elbow)); // forearm direction
  const fwd: V3 = [0, 0, 1];
  const palmN: V3 = [-1, 0, 0]; // palm faces medially for the left hand
  const at = (along: number, across: number, out = 0): V3 =>
    add(add(add(wrist, mul(down, along)), mul(fwd, across)), mul(palmN, out));
  const finger = (name: string, across: number, mcp: number, lens: number[], r: number): Digit => {
    const joints: V3[] = [at(mcp, across)];
    let s = mcp;
    // fingers curl very slightly towards the palm
    for (let i = 0; i < lens.length; i++) {
      s += lens[i];
      joints.push(at(s, across * (1 - 0.06 * (i + 1)), 0.004 * (i + 1)));
    }
    return { name, joints, radius: r };
  };
  const thumbBase = at(0.022, 0.024, 0.008);
  const thumbDir = norm(add(mul(down, 0.75), add(mul(fwd, 0.55), mul(palmN, 0.35))));
  const thumb: Digit = {
    name: 'thumb',
    joints: [thumbBase, add(thumbBase, mul(thumbDir, 0.045)), add(thumbBase, mul(thumbDir, 0.078)), add(thumbBase, mul(thumbDir, 0.103))],
    radius: 0.0105,
  };
  return {
    wrist,
    down,
    palmNormal: palmN,
    forward: fwd,
    palmCenter: at(0.05, 0.003),
    palmHalf: { length: 0.05, width: 0.042, thickness: 0.014 },
    digits: [
      thumb,
      finger('index', 0.029, 0.094, [0.045, 0.026, 0.020], 0.0088),
      finger('middle', 0.009, 0.098, [0.049, 0.030, 0.022], 0.0090),
      finger('ring', -0.011, 0.094, [0.046, 0.028, 0.021], 0.0085),
      finger('little', -0.029, 0.086, [0.036, 0.021, 0.019], 0.0075),
    ] as Digit[],
  };
}

/**
 * Foot layout for the LEFT foot (mx() for right). Sole on the floor (y≈0), toes forward (+Z).
 */
export function footLayout() {
  const ankle = LIMBS.ankle;
  const heel = LIMBS.heel;
  const toe = (name: string, x: number, zBase: number, lens: number[], r: number): Digit => {
    const joints: V3[] = [[x, 0.022, zBase]];
    let z = zBase;
    for (let i = 0; i < lens.length; i++) {
      z += lens[i];
      joints.push([x + (name === 'hallux' ? -0.002 : 0.002) * (i + 1), 0.016 - 0.002 * i, z]);
    }
    return { name, joints, radius: r };
  };
  return {
    ankle,
    heel,
    /** Ball of the foot (metatarsal heads) line. */
    ballZ: 0.135,
    soleY: 0.0,
    toes: [
      toe('hallux', 0.078, 0.140, [0.030, 0.026], 0.0125),
      toe('second', 0.098, 0.138, [0.026, 0.016, 0.012], 0.0080),
      toe('third', 0.114, 0.132, [0.022, 0.014, 0.011], 0.0075),
      toe('fourth', 0.128, 0.124, [0.019, 0.012, 0.010], 0.0072),
      toe('little', 0.140, 0.113, [0.016, 0.010, 0.009], 0.0068),
    ] as Digit[],
  };
}

// ───────────────────────────── CORRIDORS ─────────────────────────────
export interface Corridor {
  /** Module id that owns (builds) the structure. */
  owner: string;
  name: string;
  pts: V3[];
  r: number;
  /** Other modules allowed inside the corridor (e.g. the spinal cord inside the spinal canal). */
  allow?: string[];
}

/** Reserved capsule chains (lumen + wall). Keep other structures ≥ CLEARANCE outside. */
export const CORRIDORS: Corridor[] = [
  { owner: 'respiratory', name: 'trachea', pts: [AIRWAY.tracheaTop, AIRWAY.carina], r: AIRWAY.tracheaRadius + AIRWAY.tracheaWall },
  // main bronchi (lumen + 2 mm wall) along their centrelines: the right one with the bronchus
  // intermedius down to the middle / lower lobe division, the left one to the upper / lower lobe division
  { owner: 'respiratory', name: 'bronchusR', pts: [AIRWAY.carina, AIRWAY.rightMainEnd, AIRWAY.intermediusEnd], r: 0.009 },
  { owner: 'respiratory', name: 'bronchusL', pts: [AIRWAY.carina, AIRWAY.leftMainEnd], r: 0.0076 },
  { owner: 'respiratory', name: 'larynx', pts: [AIRWAY.larynxInlet, AIRWAY.tracheaTop], r: 0.013 },
  { owner: 'respiratory', name: 'pharynx', pts: [AIRWAY.nasopharynx, AIRWAY.oropharynx, AIRWAY.laryngopharynx], r: 0.015, allow: ['digestive', 'ear'] },
  { owner: 'digestive', name: 'esophagus', pts: DIGESTIVE.esophagus, r: 0.010, allow: ['respiratory'] },
  { owner: 'cardio', name: 'aorta', pts: VESSELS.aorta, r: VESSELS.aortaRadius + 0.002 },
  { owner: 'cardio', name: 'ivc', pts: VESSELS.ivc, r: 0.0125 },
  { owner: 'cardio', name: 'svc', pts: VESSELS.svc, r: 0.0105 },
  { owner: 'skeleton', name: 'spinal_canal', pts: spinalCordPath(), r: 0.009, allow: ['nervous'] },
];

/** Utility: points sampled along a polyline every `step` metres (for validation / tours). */
export function samplePolyline(pts: V3[], step: number): V3[] {
  const out: V3[] = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1], b = pts[i];
    const d = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    const n = Math.max(1, Math.ceil(d / step));
    for (let j = 1; j <= n; j++) out.push(lerp(a, b, j / n));
  }
  return out;
}
