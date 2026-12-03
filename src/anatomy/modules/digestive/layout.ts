/**
 * Digestive / urinary layout: the module's own refined landmarks.
 *
 * Everything starts from DIGESTIVE / URINARY in landmarks.ts. Where the shared landmark had to be
 * refined to keep organs inside the torso outline, out of other modules' corridors or apart from
 * each other, the refined value lives here (and the change is documented in the module report).
 *
 * Coordinates: metres, +Y up, +Z forward, +X = body's LEFT.
 */
import type { V3 } from '../../../sdf/types';
import { norm } from '../../../sdf/math';
import { DIGESTIVE, HEAD } from '../../landmarks';

// ───────────────────────────── mouth ─────────────────────────────

/**
 * Upper dental arch = centre line of the maxillary alveolar process (left half from the midline).
 * Kept identical to the skeleton module's alveolar tube so the teeth sit in their sockets.
 */
export const UPPER_ARCH: V3[] = [
  [0.000, 1.5695, 0.0850], [0.010, 1.5695, 0.0828], [0.017, 1.5695, 0.0775], [0.0215, 1.5697, 0.0678],
  [0.0245, 1.5700, 0.0560], [0.0263, 1.5702, 0.0440], [0.0268, 1.5705, 0.0330], [0.0250, 1.5712, 0.0250],
];
/** Skeleton's alveolar tube radius; our gum ridge covers it with ≥ 1 mm to spare. */
export const UPPER_ALVEOLAR_R = 0.0062;

/** Lower dental arch = mandibular alveolar crest of the skeleton module (left half). */
export const LOWER_ARCH: V3[] = [
  [0, 1.5380, 0.0788], [0.0095, 1.5382, 0.0766], [0.0165, 1.5387, 0.0710], [0.0205, 1.5392, 0.0613],
  [0.0228, 1.5398, 0.0503], [0.0250, 1.5406, 0.0388], [0.0290, 1.5420, 0.0290], [0.0360, 1.5480, 0.0270],
];
export const LOWER_CREST_R = 0.0045;

export const MOUTH = {
  center: HEAD.mouthCenter,
  /** Incisal edges: 6.4 mm apart so the observer can fly between the teeth. */
  upperIncisalY: 1.5560,
  lowerIncisalY: 1.5496,
  /** Molar cusp tips (jaw opens around the TMJ, so the molars are closer together). */
  upperMolarY: 1.5549,
  lowerMolarY: 1.5515,
  /** Main cavity (palatal vault above, floor/tongue below). */
  vault: { c: [0, 1.5555, 0.0560] as V3, r: [0.0240, 0.0130, 0.0310] as V3 },
  floor: { c: [0, 1.5470, 0.0540] as V3, r: [0.0270, 0.0105, 0.0285] as V3 },
  /** Faucial isthmus and the short passage that overlaps the respiratory oropharynx. */
  fauces: { c: [0, 1.5505, 0.0285] as V3, r: [0.0150, 0.0108, 0.0135] as V3 },
  faucesLink: { c: [0, 1.5500, 0.0168] as V3, r: [0.0125, 0.0088, 0.0060] as V3 },
};

/**
 * Copies of the respiratory module's soft palate / uvula / pharynx volumes (see
 * respiratory/pharynx.ts). They are only used as keep-outs so our oral lumen and tongue never
 * carve into the pharynx structures.
 */
export const PHARYNX_PROXY = {
  softPalate: { c: [0, 1.5683, 0.0200] as V3, dir: norm([0, -0.013, -0.023]) as V3, r: [0.0165, 0.0044, 0.0130] as V3 },
  uvula: { a: [0, 1.5630, 0.0118] as V3, b: [0, 1.5545, 0.0122] as V3, r: 0.0027 },
  oropharynx: { c: [0, 1.5480, 0.0085] as V3, h: [0.0128, 0.0160, 0.0145] as V3, round: 0.006 },
  vallecula: { c: [0, 1.5292, 0.0252] as V3, r: [0.0085, 0.0078, 0.0050] as V3 },
  laryngopharynx: { c: [0, 1.5150, 0.0030] as V3, h: [0.0128, 0.0170, 0.0100] as V3, round: 0.006 },
};

// ───────────────────────────── oesophagus & stomach ─────────────────────────────

/**
 * Cardia (oesophagogastric junction): ≈ T11, 2.5–3 cm left of the midline, just below the left
 * part of the diaphragm. Refined from DIGESTIVE.cardia, which sits ≈ 5 cm lower: the diaphragm
 * now supports the heart (central tendon ≈ LUNGS.centralTendonY), so the hiatus and the cardia rise.
 */
export const CARDIA: V3 = [0.0285, 1.1660, -0.0070];

/**
 * Oesophagus centreline: a short overlap into the laryngopharynx, the canonical corridor down to
 * the oesophageal hiatus (≈ 1.18–1.19, in the right crus in front of the aorta), then the short
 * abdominal part (≈ 1.5–2 cm) curving forwards and to the left into the cardia.
 */
export const ESOPHAGUS: V3[] = [
  [0, 1.4900, -0.0035],
  ...DIGESTIVE.esophagus.slice(0, 6), // down to [0.010, 1.20, -0.018] above the hiatus
  [0.0165, 1.1785, -0.0125],
  CARDIA,
];
export const ESOPHAGUS_R = 0.0068;

/**
 * Stomach: centreline from the cardia along the greater/lesser curvature to the pylorus with
 * lumen radii; the fundus is a separate dome filling the space under the left dome of the
 * diaphragm (gut.ts trims its top to the dome, FUNDUS_GAP: the wall stays ≈ 2 mm below the muscle
 * sheet). The antrum and the pylorus keep the shared landmarks' positions; the cardia, fundus and
 * upper body follow the raised diaphragm.
 */
export const STOMACH = {
  path: [
    CARDIA, [0.0480, 1.1570, 0.0015], [0.0690, 1.1420, 0.0140], [0.0750, 1.1170, 0.0270], [0.0720, 1.0940, 0.0380],
    [0.0600, 1.0780, 0.0485], [0.0400, 1.0695, 0.0555], [0.0180, 1.0650, 0.0590], [0.0010, 1.0600, 0.0565],
    [-0.0095, 1.0545, 0.0530], [-0.0145, 1.0505, 0.0500],
  ] as V3[],
  radii: [0.0090, 0.0195, 0.0275, 0.0300, 0.0280, 0.0240, 0.0195, 0.0155, 0.0115, 0.0075, 0.0046],
  fundus: { c: [0.0720, 1.1760, -0.0110] as V3, r: [0.0350, 0.0330, 0.0350] as V3 },
  pylorus: [-0.0145, 1.0505, 0.0500] as V3,
  wall: 0.003,
};
/** The fundus lumen stays this far inside the diaphragm's dome body (sheet half 1.5 + wall 3 + gap 2 mm). */
export const FUNDUS_GAP = 0.0065;

// ───────────────────────────── duodenum ─────────────────────────────

/** Duodenal C-loop around the pancreatic head (raised ~1 cm vs. the shared landmark). */
export const DUODENUM: { p: V3; r: number }[] = [
  { p: [-0.0145, 1.0505, 0.0500], r: 0.0046 },
  { p: [-0.0215, 1.0525, 0.0455], r: 0.0105 },
  { p: [-0.0375, 1.0555, 0.0360], r: 0.0115 },
  { p: [-0.0505, 1.0490, 0.0250], r: 0.0115 },
  { p: [-0.0560, 1.0340, 0.0200], r: 0.0105 },
  { p: [-0.0525, 1.0220, 0.0185], r: 0.0105 },
  { p: [-0.0320, 1.0140, 0.0190], r: 0.0112 },
  { p: [0.0000, 1.0135, 0.0205], r: 0.0112 },
  { p: [0.0215, 1.0170, 0.0195], r: 0.0112 },
  { p: [0.0330, 1.0270, 0.0170], r: 0.0112 },
];
export const DJ_FLEXURE: V3 = [0.0330, 1.0270, 0.0170];
/** Major duodenal papilla on the medial wall of the descending part. */
export const PAPILLA: V3 = [-0.0455, 1.0330, 0.0180];

// ───────────────────────────── colon ─────────────────────────────

/**
 * Large intestine frame (lumen centreline + radius). Refined from DIGESTIVE.colon: the ascending
 * and descending parts sit further back in the paracolic gutters, the cecum higher in the iliac
 * fossa, the transverse colon behind the abdominal wall and the sigmoid above the bladder, so the
 * small-intestine coils get the whole infracolic space. The hepatic and splenic flexures keep their
 * walls clear of the duodenum and the stomach (lumen gaps ≥ 7 mm, walls 2.5 + 3 mm).
 */
export const COLON: { p: V3; r: number; l: string }[] = [
  { p: [-0.0805, 0.9670, 0.0147], r: 0.0225, l: 'dig_cecum' },
  { p: [-0.0878, 0.9792, -0.0032], r: 0.0225, l: 'dig_cecum' },
  { p: [-0.0938, 0.9919, -0.0172], r: 0.0210, l: 'dig_ascending_colon' },
  { p: [-0.0970, 1.0096, -0.0218], r: 0.0200, l: 'dig_ascending_colon' },
  { p: [-0.0952, 1.0256, -0.0127], r: 0.0200, l: 'dig_ascending_colon' },
  { p: [-0.0918, 1.0317, 0.0058], r: 0.0180, l: 'dig_transverse_colon' },
  { p: [-0.0850, 1.0254, 0.0419], r: 0.0180, l: 'dig_transverse_colon' },
  { p: [-0.0461, 1.0263, 0.0588], r: 0.0185, l: 'dig_transverse_colon' },
  { p: [-0.0104, 1.0218, 0.0654], r: 0.0185, l: 'dig_transverse_colon' },
  { p: [0.0247, 1.0238, 0.0620], r: 0.0185, l: 'dig_transverse_colon' },
  { p: [0.0581, 1.0237, 0.0523], r: 0.0185, l: 'dig_transverse_colon' },
  { p: [0.0867, 1.0302, 0.0335], r: 0.0185, l: 'dig_transverse_colon' },
  { p: [0.1022, 1.0421, 0.0081], r: 0.0180, l: 'dig_descending_colon' },
  { p: [0.1065, 1.0355, -0.0151], r: 0.0185, l: 'dig_descending_colon' },
  { p: [0.1034, 1.0149, -0.0260], r: 0.0185, l: 'dig_descending_colon' },
  { p: [0.0973, 0.9929, -0.0228], r: 0.0180, l: 'dig_descending_colon' },
  { p: [0.0874, 0.9777, -0.0153], r: 0.0180, l: 'dig_descending_colon' },
  { p: [0.0734, 0.9697, 0.0014], r: 0.0180, l: 'dig_sigmoid' },
  { p: [0.0501, 0.9616, 0.0092], r: 0.0180, l: 'dig_sigmoid' },
  { p: [0.0265, 0.9516, 0.0082], r: 0.0180, l: 'dig_sigmoid' },
  { p: [0.0092, 0.9395, 0.0032], r: 0.0180, l: 'dig_sigmoid' },
  { p: [-0.0030, 0.9245, -0.0014], r: 0.0180, l: 'dig_sigmoid' },
  { p: [-0.0057, 0.9071, -0.0131], r: 0.0180, l: 'dig_sigmoid' },
  { p: [-0.0009, 0.8951, -0.0260], r: 0.0175, l: 'dig_rectum' },
  { p: [-0.0001, 0.8805, -0.0373], r: 0.0185, l: 'dig_rectum' },
  { p: [-0.0000, 0.8676, -0.0463], r: 0.0175, l: 'dig_rectum' },
  { p: [0.0000, 0.8490, -0.0570], r: 0.0130, l: 'dig_rectum' },
];
/** Anal canal: from the anorectal junction out through the anus (starts ~4 mm outside the skin). */
export const ANAL_CANAL: V3[] = (() => {
  const a = DIGESTIVE.anus;
  const dir = norm([0, 0.8, 0.6]); // canal points up-forward from the anus
  return [
    COLON[COLON.length - 1].p,
    [0, 0.8380, -0.0620],
    [a[0] + dir[0] * 0.008, a[1] + dir[1] * 0.008, a[2] + dir[2] * 0.008],
    a,
    [a[0] - dir[0] * 0.0045, a[1] - dir[1] * 0.0045, a[2] - dir[2] * 0.0045],
  ];
})();
/** Blind pouch of the cecum below the ileocecal junction. */
export const CECUM_POUCH = { c: [-0.0800, 0.9660, 0.0180] as V3, r: [0.0215, 0.0195, 0.0210] as V3 };
/** Ileocecal valve (papilla) on the medial wall of the cecum; the terminal ileum enters from medially. */
export const ILEOCECAL_VALVE: V3 = [-0.0625, 0.9745, 0.0085];
export const APPENDIX: V3[] = [
  [-0.0740, 0.9500, 0.0200], [-0.0700, 0.9400, 0.0300], [-0.0620, 0.9320, 0.0380], [-0.0540, 0.9260, 0.0440], [-0.0460, 0.9220, 0.0480],
];
export const APPENDIX_R = 0.0035;

// ───────────────────────────── solid organs ─────────────────────────────

export const GALLBLADDER = {
  fundus: [-0.0480, 1.0620, 0.0620] as V3,
  body: [-0.0425, 1.0700, 0.0470] as V3,
  neck: [-0.0355, 1.0780, 0.0330] as V3,
};
/** Porta hepatis (where the bile ducts leave the liver). */
export const PORTA: V3 = [-0.0300, 1.0800, 0.0200];

/** Spleen under the posterior part of the left dome (its diaphragmatic surface is trimmed to it). */
export const SPLEEN = {
  c: [0.1000, 1.1480, -0.0520] as V3,
  /** long axis (along the 10th rib), thickness axis (diaphragmatic surface normal). */
  long: norm([0.30, -0.55, 0.78]) as V3,
  thick: norm([0.85, 0.15, -0.50]) as V3,
  r: [0.0480, 0.0290, 0.0145] as V3, // [long, width, thickness]
};

export const PANCREAS: { p: V3; r: number }[] = [
  { p: [-0.0290, 1.0300, 0.0110], r: 0.0090 },  // uncinate / lower head
  { p: [-0.0290, 1.0400, 0.0140], r: 0.0115 },  // head
  { p: [-0.0100, 1.0510, 0.0200], r: 0.0092 },  // neck
  { p: [0.0200, 1.0610, 0.0120], r: 0.0092 },   // body (in front of the aorta)
  { p: [0.0500, 1.0710, -0.0100], r: 0.0086 },  // body
  { p: [0.0800, 1.0920, -0.0330], r: 0.0070 },  // tail → splenic hilum
];

// ───────────────────────────── urinary ─────────────────────────────

export const KIDNEY = {
  /**
   * Left kidney (URINARY.kidneyL: poles ≈ T11/T12 and L2, hilum ≈ L1); mirror for the right one,
   * which sits 15 mm lower (poles ≈ T12 and L3, hilum ≈ L1/L2). The upper poles lie against the
   * posterior part of the diaphragm (trimmed to its dome body), the adrenals on top of them.
   */
  c: [0.0680, 1.1150, -0.0600] as V3,
  r: [0.0255, 0.0520, 0.0170] as V3, // [lateral, long, antero-posterior]
  /** Long axis (lower → upper pole): upper pole more medial and posterior. */
  axis: norm([-0.24, 1, -0.22]) as V3,
  rightDrop: 0.0150,
};

export const BLADDER = { c: [0, 0.8820, 0.0380] as V3, r: [0.0265, 0.0185, 0.0215] as V3 };

// ───────────────────────────── neighbours (keep-outs) ─────────────────────────────

/**
 * The diaphragm is NOT copied here any more: abdominal organs are trimmed to
 * offset(domeBody, −DIAPHRAGM_GAP), where domeBody() is imported from the respiratory module
 * (respiratory/thorax.ts — the solid region BELOW the upper surface of the muscle sheet, the sheet
 * being ±1.5 mm around it), so the organs always hug the current domes and the central tendon.
 */
/** Sheet half-thickness (1.5 mm) + 2.5 mm gap. */
export const DIAPHRAGM_GAP = 0.004;
