/**
 * Approximate routing of the cardio module's vessels that border respiratory structures
 * (copied from cardio's current design — cardio/vessels.ts; these are NOT shared landmarks, see the
 * module report). The bronchial tree prefers cardio's live export (hilum.ts); these copies shape
 * the mediastinal surface of the lungs and serve as a fallback.
 * Used to keep the lungs out of the mediastinum / neck base and to steer the bronchial tree
 * around the hilar vessels.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { frame, norm, cross, dot, sub, add, mul } from '../../../sdf/math';
import { mx } from '../../landmarks';
import { L as HL, SD, TD, LVc, RVc, RAc, LAc, RA_AX, APEX, PV, AV, AVn, MV, TV, nMV, nTV } from '../cardio/heart';

export interface VesselPath { pts: V3[]; r: number }

const PT_BIF: V3 = [0.0390, 1.3285, 0.0410];

/** Pulmonary arteries and veins in the mediastinum, up to the hila. */
export const PULM_MEDIASTINAL: VesselPath[] = [
  // right pulmonary artery (under the arch, in front of the carina)
  { pts: [PT_BIF, [0.0240, 1.3180, 0.0330], [0.0060, 1.3060, 0.0255], [-0.0120, 1.3000, 0.0210], [-0.0300, 1.2990, 0.0195], [-0.0450, 1.3030, 0.0200]], r: 0.0072 },
  // left pulmonary artery (arches over the left main bronchus just below the aortic arch, then descends behind it)
  { pts: [PT_BIF, [0.0450, 1.3390, 0.0295], [0.0495, 1.3450, 0.0150], [0.0545, 1.3365, 0.0010], [0.0570, 1.3270, -0.0085], [0.0585, 1.3175, -0.0160]], r: 0.0085 },
  // pulmonary veins into the left atrium
  { pts: [[-0.0450, 1.2810, 0.0110], [-0.0250, 1.2830, 0.0085], [0.0002, 1.2839, 0.0070]], r: 0.0058 },
  { pts: [[-0.0400, 1.2660, 0.0020], [-0.0220, 1.2700, 0.0030], [0.0023, 1.2731, 0.0053]], r: 0.0058 },
  { pts: [[0.0500, 1.2840, 0.0100], [0.0358, 1.2882, 0.0041]], r: 0.0058 },
  { pts: [[0.0480, 1.2725, -0.0020], [0.0360, 1.2771, 0.0026]], r: 0.0058 },
];

/** Pulmonary vessels at and beyond the hila (inside the lungs). */
export const PULM_HILAR: VesselPath[] = [
  { pts: [[-0.0450, 1.3030, 0.0200], [-0.0560, 1.3070, 0.0180]], r: 0.0067 },
  { pts: [[-0.0560, 1.3070, 0.0180], [-0.0660, 1.3270, 0.0230], [-0.0740, 1.3450, 0.0250]], r: 0.0042 },
  { pts: [[-0.0560, 1.3070, 0.0180], [-0.0700, 1.2980, 0.0170], [-0.0770, 1.2750, 0.0120], [-0.0820, 1.2520, 0.0060]], r: 0.0050 },
  { pts: [[0.0545, 1.3365, 0.0010], [0.0585, 1.3440, 0.0050], [0.0615, 1.3500, 0.0065]], r: 0.0045 },
  { pts: [[0.0585, 1.3175, -0.0160], [0.0610, 1.3060, -0.0270], [0.0640, 1.2880, -0.0330]], r: 0.0058 },
  { pts: [[-0.0600, 1.2800, 0.0120], [-0.0450, 1.2810, 0.0110]], r: 0.0058 },
  { pts: [[-0.0580, 1.2640, 0.0000], [-0.0400, 1.2660, 0.0020]], r: 0.0058 },
  { pts: [[0.0640, 1.2840, 0.0100], [0.0500, 1.2840, 0.0100]], r: 0.0058 },
  { pts: [[0.0620, 1.2670, -0.0060], [0.0480, 1.2725, -0.0020]], r: 0.0058 },
];

const scaTail: V3[] = [[0.0750, 1.4470, -0.0030], [0.1000, 1.4380, -0.0040], [0.1250, 1.4180, -0.0070]];
const angleL: V3 = [0.0400, 1.4100, 0.0160];
const svcTop: V3 = [-0.0340, 1.3770, 0.0375];

/** Vessels at the root of the neck around the lung apices (subclavian / jugular / brachiocephalic). */
export const NECK_BASE: VesselPath[] = [
  { pts: [[0.034, 1.370, -0.004], [0.0380, 1.3950, -0.0080], [0.0440, 1.4250, -0.0080], [0.0560, 1.4430, -0.0060], ...scaTail], r: 0.0047 },
  { pts: [[-0.016, 1.412, 0.030], [-0.0220, 1.4240, 0.0120], [-0.0280, 1.4300, -0.0040], [-0.0400, 1.4380, -0.0100], [-0.0580, 1.4450, -0.0080], ...scaTail.map(mx)], r: 0.0046 },
  { pts: [[0.0370, 1.4600, 0.0060], [0.0380, 1.4300, 0.0090], angleL], r: 0.0060 },
  { pts: [mx([0.0370, 1.4600, 0.0060]), mx([0.0380, 1.4300, 0.0090]), mx(angleL)], r: 0.0060 },
  { pts: [angleL, [0.0550, 1.4180, 0.0180], [0.0720, 1.4220, 0.0200], [0.0920, 1.4240, 0.0200]], r: 0.0055 },
  { pts: [mx(angleL), mx([0.0550, 1.4180, 0.0180]), mx([0.0720, 1.4220, 0.0200]), mx([0.0920, 1.4240, 0.0200])], r: 0.0055 },
  { pts: [angleL, [0.0300, 1.4080, 0.0300], [0.0150, 1.4040, 0.0460], [-0.0050, 1.3980, 0.0520], [-0.0220, 1.3900, 0.0480], svcTop], r: 0.0065 },
  { pts: [mx(angleL), [-0.0390, 1.3950, 0.0260], svcTop], r: 0.0075 },
  // brachiocephalic trunk
  { pts: [[0.008, 1.362, 0.040], [-0.0030, 1.3830, 0.0375], [-0.0135, 1.4030, 0.0335], [-0.016, 1.412, 0.030]], r: 0.0060 },
];

/** Atrial appendages (auricles) protruding from the heart. */
export const AURICLES: SdfNode[] = [
  S.ellipsoid([-0.0200, 1.2720, 0.0560], [0.0160, 0.0120, 0.0140]),
  S.ellipsoid([0.0440, 1.2880, 0.0300], [0.0170, 0.0090, 0.0150]),
];

/** Capsule chains along vessel paths, each inflated by `extra`. */
export function vesselCaps(paths: VesselPath[], extra: number): SdfNode {
  const out: SdfNode[] = [];
  for (const v of paths) for (let i = 1; i < v.pts.length; i++) out.push(S.capsule(v.pts[i - 1], v.pts[i], v.r + extra));
  return S.union(...out);
}

/**
 * Thoracic courses of the vagus nerves (nervous module, nervous/nerves.ts) and the ligamentum
 * arteriosum (cardio module): the mediastinal surface of the lungs keeps clear of them.
 */
export const MEDIASTINAL_THIN: VesselPath[] = [
  // right vagus: behind the right main bronchus onto the oesophagus
  { pts: [[-0.0280, 1.4400, -0.0120], [-0.0260, 1.4320, -0.0160], [-0.0220, 1.4000, -0.0160], [-0.0180, 1.3300, -0.0260],
    [-0.0120, 1.2800, -0.0340], [-0.0060, 1.2200, -0.0320], [0.0050, 1.1990, -0.0315], [0.0095, 1.1880, -0.0300]], r: 0.0015 },
  // left vagus: over the aortic arch, behind the left lung root onto the front of the oesophagus
  { pts: [[0.0290, 1.4300, -0.0040], [0.0300, 1.3920, 0.0040], [0.0440, 1.3880, 0.0040], [0.0520, 1.3740, 0.0020], [0.0520, 1.3580, -0.0060],
    [0.0420, 1.3300, -0.0160], [0.0280, 1.3000, -0.0220], [0.0185, 1.2700, -0.0290], [0.0225, 1.2300, -0.0250], [0.0240, 1.2120, -0.0145],
    [0.0225, 1.1980, -0.0060], [0.0250, 1.1860, -0.0025]], r: 0.0015 },
  // ligamentum arteriosum (top of the left pulmonary artery → underside of the aortic arch, ≈ 1 cm)
  { pts: [[0.0463, 1.3503, 0.0073], [0.0406, 1.3586, 0.0022]], r: 0.0018 },
];

/** Orthonormal basis with the first axis along u and the second axis close to `hint`. */
function basis(u: V3, hint: V3): [V3, V3, V3] {
  const U = norm(u);
  const e1 = norm(sub(hint, mul(U, dot(hint, U))));
  return [U, e1, cross(U, e1)];
}
const ell = (c: V3, ax: [V3, V3, V3], r: V3): SdfNode => S.ellipsoid(c, r, { m: frame(ax[0], ax[1], ax[2]) });

/**
 * Simplified outer surface of the heart (myocardium without the epicardial fat and coronaries),
 * replicating cardio/heart.ts: chamber centres and the cardiac frame are imported from the cardio
 * module, the cavity radii and wall thicknesses are copied from it. Used to shape the cardiac
 * impressions of the lungs (with a margin for the pericardium, fat and coronary vessels).
 */
export function heartReplica(): SdfNode {
  const F: [V3, V3, V3] = [HL, SD, TD];
  const lv = S.offset(S.smooth(0.008,
    ell(add(LVc, mul(HL, -0.006)), F, [0.030, 0.0165, 0.0175]),
    S.cone(LVc, add(APEX, mul(HL, -0.0125)), 0.0150, 0.0035),
  ), 0.0095);
  // left ventricular outflow tract and the mitral inflow
  const lvot = S.offset(S.union(
    S.tube([add(LVc, add(mul(HL, -0.0165), mul(SD, -0.004))), [0.0215, 1.2540, 0.0418], add(AV, mul(AVn, -0.003)), add(AV, mul(AVn, 0.0015))],
      [0.0115, 0.0108, 0.0104, 0.0104]),
    S.tube([MV, add(MV, mul(nMV, 0.012))], [0.0122, 0.0130]),
  ), 0.0055);
  const rv = S.offset(S.union(
    ell(RVc, F, [0.031, 0.0178, 0.0300]),
    S.tube([TV, add(TV, mul(nTV, 0.012))], [0.0125, 0.0130]),
  ), 0.0042);
  // right ventricular outflow tract up to the pulmonary valve
  const rvot = S.tube([add(add(RVc, mul(HL, -0.010)), mul(TD, -0.012)), [0.0215, 1.2575, 0.0700], PV], [0.0160, 0.0154, 0.0147]);
  const ra = S.offset(S.smooth(0.006, ell(RAc, RA_AX, [0.0225, 0.0165, 0.0160]), S.sphere([-0.0135, 1.2620, 0.0215], 0.0120)), 0.0026);
  const la = S.offset(ell(LAc, basis([1, 0.12, -0.08], [0, 1, 0]), [0.0255, 0.0125, 0.0135]), 0.0028);
  return S.smooth(0.0075, lv, lvot, rv, rvot, ra, la);
}
