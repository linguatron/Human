/**
 * Pharynx: nasopharynx (behind the choanae, with the Eustachian tube openings in its lateral
 * recesses and the adenoid on the roof), oropharynx (behind the fauces; soft palate + uvula above,
 * palatine tonsils on the side walls, vallecula in front of the epiglottis) and laryngopharynx
 * (behind the larynx: piriform recesses, post-cricoid funnel into the oesophagus).
 *
 * The digestive module's oral cavity joins at DIGESTIVE.fauces, its oesophagus continues from
 * DIGESTIVE.esophagusTop; the ear module's Eustachian tube opens at EAR.eustachianPharyngeal.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { frameZ, norm } from '../../../sdf/math';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { DIGESTIVE } from '../../landmarks';
import { epiglottisShape, aryepiglotticFoldL } from './larynx';
import { CHOANA } from './nose';

export const PHARYNX = {
  /**
   * Soft palate: centre, slope direction (front-top → back-bottom), radii [x, thickness, along].
   * It hangs from the posterior edge of the hard palate (≈ AIRWAY.nasalCavity floor, z ≈ 0.030)
   * back and down at ≈ 50° to the uvula above the oropharynx (≈ 31 mm + 8.5 mm uvula).
   */
  softPalate: { c: [0, 1.5743, 0.0203] as V3, dir: norm([0, -0.0240, -0.0200]) as V3, r: [0.0165, 0.0044, 0.0156] as V3 },
  /** A cone a little curved backwards, down to a blunt tip. */
  uvula: {
    pts: [[0, 1.5655, 0.0128], [0, 1.5605, 0.0113], [0, 1.5568, 0.0112], [0, 1.5536, 0.0118]] as V3[],
    r: [0.0036, 0.0030, 0.0024, 0.0016],
  },
  /**
   * Fauces part of the oropharynx: reaches forward under the soft palate to meet the oral cavity and
   * dips ≈ 1 mm below the floor of the faucial isthmus (digestive mouth.ts) in front of the tongue
   * root. Exported so the oral lumen can blend its isthmus floor into this trough.
   */
  fauces: { c: [0, 1.5535, 0.0215] as V3, r: [0.0105, 0.0078, 0.0062] as V3 },
};

export function pharynxLumen(): SdfNode {
  const NP = { t: 'pharynx_mucosa', l: 'resp_nasopharynx' };
  const OP = { t: 'pharynx_mucosa', l: 'resp_oropharynx' };
  const LP = { t: 'pharynx_mucosa', l: 'resp_laryngopharynx' };
  const eTop = DIGESTIVE.esophagusTop;

  // No straight edges: the nasopharynx is a dome (ellipsoid) under the skull base; the isthmus, the
  // oro- and the laryngopharynx are flattened tubes — rounded boxes rounded by ≥ 2/3 of their
  // smallest half-size (oval cross-sections, rounded ends; the oropharynx keeps fuller front corners
  // where the fauces join it) — overlapping by more than the blend radius, so the posterior wall runs
  // down in one curve.
  // the nasopharynx ends in front at the choanal frame (nose.ts CHOANA): only the two oval choanae of
  // the nasal cavity pass through it
  const front = S.plane([0, 0, 1], CHOANA.frontZ, NP);
  const parts: SdfNode[] = [
    // nasopharynx, clipped as one piece by the choanal frame (clipped piece by piece, the blends between
    // the pieces bulged ≈ 2 mm through the frame and opened it between the choanae):
    S.smoothInter(0.003, S.smooth(0.006,
      // a dome behind the choanae, its vault under the sphenoid / basiocciput
      S.ellipsoid([0, 1.5965, 0.0140], [0.0135, 0.0140, 0.0215], NP),
      // the front of the vault, common to both choanae just behind their frame: as high as their upper
      // border (≈ 24 mm above the nasal floor, nose.ts CHOANA), sloping back and down into the dome
      // under the sella; its back end stays in front of the tubal tori
      S.ellipsoid([0, 1.6010, 0.0250], [0.0140, 0.0135, 0.0095], NP),
      // its lower part narrowing towards the isthmus (the old box's lower half, fully rounded)
      S.box([0, 1.5905, 0.0130], [0.0125, 0.0080, 0.0150], { ...NP, round: 0.0080 }),
    ), front),
    // lateral recesses with the pharyngeal openings of the Eustachian tubes; the tubal torus
    // (tubalTorusL, cut out below) arches over each opening inside the recess
    ...[1, -1].map((s) => S.ellipsoid([s * 0.0112, 1.6010, 0.0108], [0.0052, 0.0058, 0.0068], { t: 'pharynx_mucosa', l: 'resp_tubal_orifice' })),
    ...[1, -1].map((s) => S.ellipsoid([s * 0.0108, 1.6050, 0.0085], [0.0048, 0.0062, 0.0080], { t: 'pharynx_mucosa', l: 'resp_tubal_orifice' })),
    // pharyngeal recesses (of Rosenmüller): deep slits behind the tubal tori
    ...[1, -1].map((s) => S.ellipsoid([s * 0.0122, 1.6010, 0.0020], [0.0034, 0.0070, 0.0030], { t: 'pharynx_mucosa', l: 'resp_pharyngeal_recess' })),
    // pharyngeal isthmus behind the soft palate (nasopharynx → oropharynx)
    S.box([0, 1.5720, 0.0035], [0.0122, 0.0140, 0.0090], { ...NP, round: 0.0065 }),
    // oropharynx. It overlaps the laryngopharynx by 16 mm (y 1.524–1.540): inside a union of SDFs the
    // depth is exact only where one part is deep, so two parts meeting face to face read ≈ 1 mm of depth
    // on their common face — an invisible "membrane" that collisions and the validator saw as a 2 mm
    // waist at the epiglottis level although the cavity was open. The label boundary (equal depth)
    // stays at y ≈ 1.532, a little below the tip of the epiglottis.
    S.box([0, 1.5440, 0.0085], [0.0128, 0.0200, 0.0145], { ...OP, round: 0.0090 }),
    // fauces: reaches forward to meet the oral cavity
    S.ellipsoid(PHARYNX.fauces.c, PHARYNX.fauces.r, OP),
    // vallecula: between the tongue root and the epiglottis (in front of the raised, free leaf)
    S.ellipsoid([0, 1.5300, 0.0275], [0.0085, 0.0075, 0.0050], { t: 'pharynx_mucosa', l: 'resp_vallecula' }),
    // laryngopharynx behind the epiglottis / laryngeal inlet
    S.box([0, 1.5190, 0.0030], [0.0128, 0.0210, 0.0100], { ...LP, round: 0.0100 }),
    // the laryngeal surface of the epiglottis stands free: the laryngopharynx opens forwards behind it,
    // down to the inlet (the aditus, larynx.ts) between the aryepiglottic folds
    S.ellipsoid([0, 1.5240, 0.0150], [0.0125, 0.0110, 0.0085], LP),
    // post-cricoid funnel down to the pharyngo-oesophageal junction (≈ C6): it ends 3 mm above the
    // top of the oesophagus lumen (whose upper end starts 12 mm higher), so below the junction the
    // oesophagus is the deeper cavity and names the space
    S.cone([0, 1.5020, 0.0005], [eTop[0], eTop[1] + 0.0030, eTop[2] + 0.0010], 0.0090, 0.0058, LP),
  ];
  const lumen = S.smooth(0.004,
    S.smooth(0.006, ...parts),
    // piriform recesses: narrow grooves lateral to the aryepiglottic folds, between them and the
    // thyroid laminae, sloping down beside the inlet (a smaller blend keeps their mouths narrow)
    ...[1, -1].map((s) => S.ellipsoid([s * 0.0118, 1.5030, 0.0155], [0.0028, 0.0150, 0.0050], { t: 'pharynx_mucosa', l: 'resp_piriform' })),
  );

  const ae = aryepiglotticFoldL();
  const cuts = S.union(
    // soft palate + uvula (separate the nasopharynx from the oral cavity)
    softPalateBody({ t: 'oral_mucosa', l: 'resp_soft_palate' }),
    // palatine tonsils on the lateral walls of the oropharynx
    S.ellipsoid([0.0145, 1.5490, 0.0150], [0.0050, 0.0072, 0.0050], { t: 'pharynx_mucosa', l: 'resp_tonsil' }),
    S.ellipsoid([-0.0145, 1.5490, 0.0150], [0.0050, 0.0072, 0.0050], { t: 'pharynx_mucosa', l: 'resp_tonsil' }),
    // adenoid (pharyngeal tonsil) on the roof / posterior wall of the nasopharynx (centred on the
    // dome's wall, so it bulges ≈ 4 mm into the vault)
    S.ellipsoid([0, 1.6050, -0.0025], [0.0090, 0.0050, 0.0045], { t: 'pharynx_mucosa', l: 'resp_adenoid' }),
    epiglottisShape(0.0015, 'pharynx_mucosa'),
    // aryepiglottic folds between the inlet and the piriform recesses
    ae, S.mirrorX(ae),
    // median glossoepiglottic fold: from the tongue root to the front of the epiglottis, it divides
    // the vallecula into a right and a left pit
    S.ellipsoid([0, 1.5300, 0.0290], [0.0008, 0.0060, 0.0040], { t: 'pharynx_mucosa', l: 'resp_vallecula' }),
  );
  // tubal tori: the cartilage of the Eustachian tube raises an arch of mucosa over the opening, above
  // and behind it, continuing down as the salpingopharyngeal fold (blended broadly into the wall)
  const tori = S.union(tubalTorusL(), S.mirrorX(tubalTorusL()));
  const walled = S.subtract(lumen, cuts, 0.0015);
  // posterior palatine arches behind the tonsils (traced on this wall; a smaller blend keeps them folds)
  const arch = palatopharyngealArchL(walled);
  const withTori = S.subtract(walled, tori, 0.0030);
  return arch ? S.subtract(withTori, S.union(arch, S.mirrorX(arch)), 0.0008) : withTori;
}

/**
 * Posterior palatine (palatopharyngeal) arch, left: a fold of mucosa over the palatopharyngeus from
 * the lateral part of the soft palate's free margin, beside the uvula, arching out and down the lateral
 * wall of the oropharynx behind the palatine tonsil, fading out at the level of the epiglottis. The
 * tonsil sits in the fossa between it and the anterior (palatoglossal) arch of the digestive module
 * (mouth.ts), which bounds the faucial isthmus in front. Traced on the lateral wall of `lumen`: rays
 * from beside the uvula along `y, z` of the arch's course; the tube's centre lies 0.3 mm in front of
 * the wall (r up to 1.6 mm: the fold stands ≈ 1.5 mm high after the blend) and both ends thin out
 * into it.
 */
const PP_ARCH: [number, number][] = [
  // [y, z] of the course: from the palate (beside the uvula root, ≈ AIRWAY uvula a) down and back
  [1.5655, 0.0126], [1.5615, 0.0114], [1.5570, 0.0104], [1.5520, 0.0096], [1.5470, 0.0090],
  [1.5420, 0.0085], [1.5370, 0.0080], [1.5320, 0.0075],
];
function palatopharyngealArchL(lumen: SdfNode): SdfNode | null {
  const L = compile(lumen, { tissue: () => 0, label: () => 0 });
  const pts: V3[] = [];
  for (const [y, z] of PP_ARCH) {
    // march out from beside the uvula to the lateral wall (0.25 mm steps, then bisection); where the
    // course is still inside the soft palate (its top end) the fold starts in the palate's margin
    const f = (x: number) => evalD(L, x, y, z);
    let x0 = 0.0035;
    while (x0 < 0.012 && f(x0) >= 0) x0 += 0.00025;
    if (f(x0) >= 0) { pts.push([0.0105, y, z]); continue; }
    let lo = x0, hi = -1;
    for (let x = x0 + 0.00025; x <= 0.025; x += 0.00025) { if (f(x) >= 0) { hi = x; break; } lo = x; }
    if (hi < 0) return null;
    for (let i = 0; i < 14; i++) { const m = (lo + hi) / 2; if (f(m) < 0) lo = m; else hi = m; }
    pts.push([hi, y, z]);
  }
  const m = pts.length - 1;
  const e = (i: number) => Math.min(1, (i / m) * 4, ((m - i) / m) * 3);
  return S.tube(
    pts.map((p, i) => [p[0] - 0.0003 * e(i) + 0.0012 * (1 - e(i)), p[1], p[2]] as V3),
    pts.map((_, i) => 0.0006 + 0.0010 * e(i)),
    { t: 'pharynx_mucosa', l: 'resp_palatopharyngeal_arch', smooth: 3 },
  );
}

/**
 * Tubal torus (left): an arch of mucosa over the cartilage of the Eustachian tube, curving over the
 * pharyngeal opening (EAR.eustachianPharyngeal) from in front of it, over its top and down behind it,
 * where it fades into the salpingopharyngeal fold; the pharyngeal recess lies behind it.
 */
export function tubalTorusL(): SdfNode {
  const T = { t: 'pharynx_mucosa', l: 'resp_tubal_torus' };
  // an arch ≈ 5 mm from the centre of the opening (EAR.eustachianPharyngeal ≈ [0.013, 1.600, 0.012]),
  // bulging from the lateral wall of the recess towards the midline
  return S.tube(
    [[0.0128, 1.6050, 0.0155], [0.0124, 1.6062, 0.0115], [0.0124, 1.6045, 0.0072], [0.0128, 1.5998, 0.0055], [0.0132, 1.5950, 0.0060], [0.0128, 1.5900, 0.0070]],
    [0.0016, 0.0022, 0.0024, 0.0023, 0.0019, 0.0012],
    { ...T, smooth: 3 },
  );
}

/** The soft palate running out into the uvula. */
export function softPalateBody(tags: { t?: string; l?: string } = {}): SdfNode {
  const sp = PHARYNX.softPalate, uv = PHARYNX.uvula;
  return S.smooth(0.004,
    S.ellipsoid(sp.c, sp.r, { m: frameZ(sp.dir, [0, 1, 0]), ...tags }),
    S.tube(uv.pts, uv.r, { smooth: 8, ...tags }));
}

/**
 * Muscular body of the soft palate and uvula (body layer, like the airway walls). The lumens only
 * leave a 2 mm wall around themselves, so without this filling the palate would look hollow in
 * cut-away views. Clipped to the width of the pharynx.
 */
export function softPalateFill(): SdfNode {
  const sp = PHARYNX.softPalate;
  return S.inter(
    softPalateBody({ t: 'muscle', l: 'resp_soft_palate' }),
    S.box([0, sp.c[1], sp.c[2]], [0.0140, 0.020, 0.025]),
  );
}
