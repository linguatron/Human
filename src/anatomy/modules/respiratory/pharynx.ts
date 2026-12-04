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
import { DIGESTIVE } from '../../landmarks';
import { epiglottisShape } from './larynx';

export const PHARYNX = {
  /**
   * Soft palate: centre, slope direction (front-top → back-bottom), radii [x, thickness, along].
   * It hangs from the posterior edge of the hard palate (≈ AIRWAY.nasalCavity floor, z ≈ 0.030)
   * back and down at ≈ 50° to the uvula above the oropharynx (≈ 31 mm + 8.5 mm uvula).
   */
  softPalate: { c: [0, 1.5743, 0.0203] as V3, dir: norm([0, -0.0240, -0.0200]) as V3, r: [0.0165, 0.0044, 0.0156] as V3 },
  uvula: { a: [0, 1.5630, 0.0118] as V3, b: [0, 1.5545, 0.0122] as V3, r: 0.0027 },
};

export function pharynxLumen(): SdfNode {
  const NP = { t: 'pharynx_mucosa', l: 'resp_nasopharynx' };
  const OP = { t: 'pharynx_mucosa', l: 'resp_oropharynx' };
  const LP = { t: 'pharynx_mucosa', l: 'resp_laryngopharynx' };
  const eTop = DIGESTIVE.esophagusTop;

  const parts: SdfNode[] = [
    // nasopharynx: behind the choanae, roof under the skull base
    S.box([0, 1.5960, 0.0150], [0.0128, 0.0135, 0.0190], { ...NP, round: 0.006 }),
    // lateral recesses with the pharyngeal openings of the Eustachian tubes
    S.ellipsoid([0.0112, 1.6010, 0.0108], [0.0052, 0.0058, 0.0068], { t: 'pharynx_mucosa', l: 'resp_tubal_orifice' }),
    S.ellipsoid([-0.0112, 1.6010, 0.0108], [0.0052, 0.0058, 0.0068], { t: 'pharynx_mucosa', l: 'resp_tubal_orifice' }),
    // pharyngeal isthmus behind the soft palate (nasopharynx → oropharynx)
    S.box([0, 1.5720, 0.0035], [0.0122, 0.0140, 0.0090], { ...NP, round: 0.005 }),
    // oropharynx. It overlaps the laryngopharynx by 16 mm (y 1.524–1.540): inside a union of SDFs the
    // depth is exact only where one part is deep, so two boxes meeting face to face read ≈ 1 mm of depth
    // on their common face — an invisible "membrane" that collisions and the validator saw as a 2 mm
    // waist at the epiglottis level although the cavity was open. The label boundary (equal depth)
    // stays at y ≈ 1.532, level with the tip of the epiglottis.
    S.box([0, 1.5440, 0.0085], [0.0128, 0.0200, 0.0145], { ...OP, round: 0.008 }),
    // fauces: reaches forward to meet the oral cavity
    S.ellipsoid([0, 1.5535, 0.0215], [0.0105, 0.0078, 0.0062], OP),
    // vallecula: between the tongue root and the epiglottis
    S.ellipsoid([0, 1.5292, 0.0252], [0.0085, 0.0078, 0.0050], { t: 'pharynx_mucosa', l: 'resp_vallecula' }),
    // laryngopharynx behind the epiglottis / laryngeal inlet
    S.box([0, 1.5190, 0.0030], [0.0128, 0.0210, 0.0100], { ...LP, round: 0.007 }),
    // piriform recesses on both sides of the laryngeal inlet
    S.ellipsoid([0.0122, 1.5030, 0.0105], [0.0036, 0.0115, 0.0070], { t: 'pharynx_mucosa', l: 'resp_piriform' }),
    S.ellipsoid([-0.0122, 1.5030, 0.0105], [0.0036, 0.0115, 0.0070], { t: 'pharynx_mucosa', l: 'resp_piriform' }),
    // post-cricoid funnel down to the pharyngo-oesophageal junction (≈ C6): it ends 3 mm above the
    // top of the oesophagus lumen (whose upper end starts 12 mm higher), so below the junction the
    // oesophagus is the deeper cavity and names the space
    S.cone([0, 1.5020, 0.0005], [eTop[0], eTop[1] + 0.0030, eTop[2] + 0.0010], 0.0090, 0.0058, LP),
  ];
  const lumen = S.smooth(0.004, ...parts);

  const sp = PHARYNX.softPalate;
  const cuts = S.union(
    // soft palate + uvula (separate the nasopharynx from the oral cavity)
    S.ellipsoid(sp.c, sp.r, { m: frameZ(sp.dir, [0, 1, 0]), t: 'oral_mucosa', l: 'resp_soft_palate' }),
    S.capsule(PHARYNX.uvula.a, PHARYNX.uvula.b, PHARYNX.uvula.r, { t: 'oral_mucosa', l: 'resp_soft_palate' }),
    // palatine tonsils on the lateral walls of the oropharynx
    S.ellipsoid([0.0145, 1.5490, 0.0150], [0.0050, 0.0072, 0.0050], { t: 'pharynx_mucosa', l: 'resp_tonsil' }),
    S.ellipsoid([-0.0145, 1.5490, 0.0150], [0.0050, 0.0072, 0.0050], { t: 'pharynx_mucosa', l: 'resp_tonsil' }),
    // adenoid (pharyngeal tonsil) on the roof / posterior wall of the nasopharynx
    S.ellipsoid([0, 1.6080, -0.0030], [0.0090, 0.0050, 0.0045], { t: 'pharynx_mucosa', l: 'resp_adenoid' }),
    epiglottisShape(0.0015, 'pharynx_mucosa'),
    // median glossoepiglottic fold: from the tongue root to the front of the epiglottis, it divides
    // the vallecula into a right and a left pit
    S.ellipsoid([0, 1.5290, 0.0268], [0.0008, 0.0060, 0.0042], { t: 'pharynx_mucosa', l: 'resp_vallecula' }),
  );
  return S.subtract(lumen, cuts, 0.0015);
}

/**
 * Muscular body of the soft palate and uvula (body layer, like the airway walls). The lumens only
 * leave a 2 mm wall around themselves, so without this filling the palate would look hollow in
 * cut-away views. Clipped to the width of the pharynx.
 */
export function softPalateFill(): SdfNode {
  const sp = PHARYNX.softPalate;
  const T = { t: 'muscle', l: 'resp_soft_palate' };
  return S.inter(
    S.union(
      S.ellipsoid(sp.c, sp.r, { ...T, m: frameZ(sp.dir, [0, 1, 0]) }),
      S.capsule(PHARYNX.uvula.a, PHARYNX.uvula.b, PHARYNX.uvula.r, T),
    ),
    S.box([0, sp.c[1], sp.c[2]], [0.0140, 0.020, 0.025]),
  );
}
