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
import { mx, VESSELS } from '../../landmarks';
import { buildVessels, PULM } from '../cardio/vessels';
import { ligamentumArteriosum } from '../cardio';
import { catmullRom } from '../../../sdf/math';
import { heartShape, hp, PV_IN } from '../cardio/heart';

export interface VesselPath { pts: V3[]; r: number }

const PT_BIF: V3 = VESSELS.pulmonaryTrunk[VESSELS.pulmonaryTrunk.length - 1];
const P = PULM;

/** Pulmonary arteries and veins in the mediastinum, up to the hila (cardio/vessels.ts PULM). */
export const PULM_MEDIASTINAL: VesselPath[] = [
  // right pulmonary artery (under the carina, behind the ascending aorta and the SVC)
  { pts: [PT_BIF, ...P.rpa.slice(0, -1)], r: 0.0072 },
  // left pulmonary artery (arches over the left main / upper lobe bronchus, then descends behind it)
  { pts: [PT_BIF, ...P.lpa, P.lpaTop], r: 0.0078 },
  // pulmonary veins into the left atrium (their mediastinal parts)
  { pts: [...P.pvRs.slice(2), PV_IN.rs], r: 0.0058 },
  { pts: [...P.pvRi.slice(2), PV_IN.ri], r: 0.0058 },
  { pts: [...P.pvLs.slice(2), PV_IN.ls], r: 0.0058 },
  { pts: [...P.pvLi.slice(2), PV_IN.li], r: 0.0058 },
];

/** Pulmonary vessels at and beyond the hila (inside the lungs). */
export const PULM_HILAR: VesselPath[] = [
  { pts: [P.rpa[P.rpa.length - 1], P.rpaEnd], r: 0.0067 },
  { pts: [P.rpaEnd, ...P.rpaUp], r: 0.0042 },
  { pts: [P.rpaEnd, ...P.rpaLow], r: 0.0052 },
  { pts: [P.lpaTop, ...P.lpaDesc, P.lpaEnd], r: 0.0072 },
  { pts: [P.lpaDesc[0], ...P.lpaUp], r: 0.0040 },
  { pts: [P.lpaEnd, ...P.lpaLow], r: 0.0058 },
  { pts: P.pvRs.slice(0, 2), r: 0.0058 },
  { pts: P.pvRi.slice(0, 2), r: 0.0058 },
  { pts: P.pvLs.slice(0, 2), r: 0.0058 },
  { pts: P.pvLi.slice(0, 2), r: 0.0058 },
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
  S.ellipsoid(hp([-0.0200, 1.2720, 0.0560]), [0.0160, 0.0120, 0.0140]),
  S.ellipsoid(hp([0.0440, 1.2880, 0.0300]), [0.0170, 0.0090, 0.0150]),
];

/** Capsule chains along vessel paths, each inflated by `extra`. */
export function vesselCaps(paths: VesselPath[], extra: number): SdfNode {
  const out: SdfNode[] = [];
  for (const v of paths) for (let i = 1; i < v.pts.length; i++) out.push(S.capsule(v.pts[i - 1], v.pts[i], v.r + extra));
  return S.union(...out);
}

/**
 * Thoracic courses of the vagus nerves (nervous module, nervous/nerves.ts vagi(): its knots from the last
 * neck knot on, through the same Catmull-Rom spline as the nerve, 3 samples per segment: ≤ 0.4 mm off)
 * and the ligamentum arteriosum (cardio module, cardio.ts ligamentumArteriosum(): the live capsule): the
 * mediastinal surface of the lungs keeps clear of them.
 */
export const MEDIASTINAL_THIN: VesselPath[] = (() => {
  const spline = (knots: V3[]): V3[] => catmullRom(knots, 3).slice(3);
  // right vagus: behind the right main bronchus onto the oesophagus
  const right = spline([[-0.0310, 1.4600, -0.0060], [-0.0280, 1.4400, -0.0120], [-0.0260, 1.4320, -0.0160], [-0.0220, 1.4000, -0.0160],
    [-0.0180, 1.3300, -0.0260], [-0.0120, 1.2800, -0.0340], [-0.0060, 1.2200, -0.0320], [0.0050, 1.1990, -0.0315], [0.0095, 1.1880, -0.0300]]);
  // left vagus: over the aortic arch, behind the left lung root onto the front of the oesophagus
  const left = spline([[0.0310, 1.4600, -0.0060], [0.0290, 1.4300, -0.0040], [0.0304, 1.4014, 0.0017], [0.0402, 1.3927, 0.0057],
    [0.0500, 1.3794, 0.0023], [0.0498, 1.3557, -0.0069], [0.0420, 1.3300, -0.0160], [0.0280, 1.3000, -0.0220], [0.0185, 1.2700, -0.0290],
    [0.0225, 1.2300, -0.0250], [0.0240, 1.2120, -0.0145], [0.0225, 1.1980, -0.0060], [0.0250, 1.1860, -0.0025]]);
  // ligamentum arteriosum (top of the left pulmonary artery → underside of the aortic isthmus)
  const lig = ligamentumArteriosum(new Map(buildVessels().vessels.map((v) => [v.id, v])));
  return [{ pts: right, r: 0.0015 }, { pts: left, r: 0.0015 }, { pts: [lig.a, lig.b], r: lig.r }];
})();

/**
 * Outer surface of the heart (myocardium without the epicardial fat and coronaries) — the cardio
 * module's own shape (cardio/heart.ts heartShape()), so the cardiac impressions of the lungs and the
 * cradle of the central tendon always follow the heart. Consumers add the margin for the pericardium,
 * fat and coronary vessels.
 */
export function heartReplica(): SdfNode {
  return heartShape();
}
