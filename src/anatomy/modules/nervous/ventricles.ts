/**
 * Ventricular system of the brain as a lumen ("csf"): C-shaped lateral ventricles (anterior horn,
 * body, atrium, posterior and inferior horns), interventricular foramina (Monro), third ventricle,
 * cerebral aqueduct and fourth ventricle with lateral recesses. Explorable from inside.
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import type { LumenSystem, PathDef } from '../../types';
import { mxp } from '../skeleton/util';

const LINE = 'brain_white';

/** Left lateral ventricle centreline pieces. */
export const LV = {
  anterior: [[0.0068, 1.6880, 0.0330], [0.0070, 1.6900, 0.0200], [0.0080, 1.6930, 0.0080]] as V3[],
  body: [[0.0080, 1.6930, 0.0080], [0.0100, 1.6955, -0.0060], [0.0125, 1.6950, -0.0200], [0.0175, 1.6905, -0.0330]] as V3[],
  posterior: [[0.0175, 1.6905, -0.0330], [0.0185, 1.6860, -0.0470], [0.0160, 1.6830, -0.0590]] as V3[],
  inferior: [[0.0175, 1.6905, -0.0330], [0.0255, 1.6800, -0.0350], [0.0320, 1.6670, -0.0250], [0.0350, 1.6585, -0.0090], [0.0355, 1.6555, 0.0060]] as V3[],
};
/** Interventricular foramen (Monro): anterior horn/body junction → top of the third ventricle. */
export const MONRO: V3[] = [[0.0072, 1.6915, 0.0130], [0.0035, 1.6865, 0.0110], [0.0000, 1.6810, 0.0095]];
export const THIRD: { c: V3; h: V3 } = { c: [0, 1.6715, 0.0010], h: [0.0019, 0.0100, 0.0118] };
export const AQUEDUCT: V3[] = [[0, 1.6640, -0.0100], [0, 1.6560, -0.0190], [0, 1.6455, -0.0262], [0, 1.6340, -0.0325], [0, 1.6265, -0.0352], [0, 1.6215, -0.0362]];
export const FOURTH: V3 = [0, 1.6190, -0.0365];

function lateralVentricle(): SdfNode {
  const t = (pts: V3[], r: number | number[]) => S.tube(pts, r, { smooth: 4, t: LINE });
  return S.tag(S.smooth(0.0025,
    t(LV.anterior, [0.0034, 0.0040, 0.0044]),
    t(LV.body, [0.0044, 0.0046, 0.0046, 0.0050]),
    t(LV.posterior, [0.0046, 0.0036, 0.0022]),
    t(LV.inferior, [0.0046, 0.0036, 0.0030, 0.0028, 0.0022]),
  ), LINE, 'nerv_lateral_ventricle');
}

export function ventricleLumen(): LumenSystem {
  const lv = lateralVentricle();
  const monro = S.tag(S.tube(MONRO, [0.0019, 0.0017, 0.0018], { t: LINE }), LINE, 'nerv_monro');
  const third = S.tag(S.smooth(0.0015,
    S.box(THIRD.c, THIRD.h, { round: 0.0016, t: LINE }),
    // optic and infundibular recesses dipping towards the chiasm / pituitary stalk
    S.capsule([0, 1.6640, 0.0110], [0, 1.6545, 0.0160], 0.0014, { t: LINE }),
  ), LINE, 'nerv_third_ventricle');
  const aq = S.tag(S.tube(AQUEDUCT, [0.0013, 0.0012, 0.0012, 0.0012, 0.0013, 0.0016], { smooth: 3, t: LINE }), LINE, 'nerv_aqueduct');
  const fourth = S.tag(S.smooth(0.002,
    S.ellipsoid(FOURTH, [0.0075, 0.0078, 0.0030], { t: LINE }),
    S.capsule([0.0040, 1.6175, -0.0360], [0.0115, 1.6185, -0.0345], 0.0016, { t: LINE }), // lateral recesses
    S.capsule([-0.0040, 1.6175, -0.0360], [-0.0115, 1.6185, -0.0345], 0.0016, { t: LINE }),
  ), LINE, 'nerv_fourth_ventricle');
  return {
    id: 'csf',
    name: 'Желудочки головного мозга',
    node: S.union(lv, S.mirrorX(lv), monro, S.mirrorX(monro), third, aq, fourth),
    wall: 0.001,
    wallLayer: 'nervous',
    wallTissue: 'brain_white',
  };
}

export function ventriclePaths(): PathDef[] {
  return [
    {
      id: 'nerv_csf_route',
      name: 'Путь ликвора: боковой желудочек → III желудочек → водопровод → IV желудочек',
      points: [
        [0.0070, 1.6895, 0.0290], [0.0072, 1.6905, 0.0200], ...MONRO,
        [0, 1.6760, 0.0060], [0, 1.6700, 0.0000], [0, 1.6655, -0.0070], ...AQUEDUCT.slice(0, 5), FOURTH,
      ],
      clearance: 0.0008,
    },
    {
      id: 'nerv_lateral_ventricle_c',
      name: 'Боковой желудочек: от переднего рога до нижнего (височного) рога',
      points: [...LV.anterior, ...LV.body.slice(1), ...LV.inferior.slice(1, 4)],
      clearance: 0.0008,
    },
  ];
}

export { mxp };
