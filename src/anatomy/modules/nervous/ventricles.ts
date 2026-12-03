/**
 * Ventricular system of the brain as a lumen ("csf"): C-shaped lateral ventricles (anterior horn,
 * body, atrium, posterior and inferior horns), interventricular foramina (Monro), third ventricle,
 * cerebral aqueduct and fourth ventricle with lateral recesses. Explorable from inside.
 *
 * Third ventricle (after Сапин, Привес): a narrow midline slit (THIRD_HALF_W → ≈ 4,8 mm wide)
 * between the thalami above and the hypothalamus below. Its midsagittal outline (THIRD_OUTLINE) runs
 * from the interventricular foramina (anterior-superior corner) down the lamina terminalis behind the
 * anterior commissure to the optic recess above the chiasm, back over the infundibular recess (into
 * the pituitary stalk), the tuber cinereum and the mammillary bodies, up to the opening of the
 * cerebral aqueduct (posterior-inferior corner); the posterior wall carries the posterior commissure
 * with the pineal recess above it (into the stalk of the pineal body) and the suprapineal recess under
 * the roof. The interthalamic adhesion crosses the slit in its upper anterior part — a bridge of gray
 * matter the observer can fly around. The adhesion and the posterior commissure are carved OUT of the
 * lumen, so the brain tissue stays there and their surfaces carry their own labels.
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
/**
 * Midsagittal outline of the third ventricle: [z, y] (anterior = +z), convex; edges rounded by
 * THIRD_ROUND. Anterior-superior corner at the interventricular foramina, anterior wall (lamina
 * terminalis) ≥ 1,5 mm behind the anterior commissure and the fornix columns, floor ≥ 2,5 mm above the
 * mammillary bodies and the chiasm, posterior-inferior corner at the aqueduct.
 */
export const THIRD_OUTLINE: [number, number][] = [
  [0.0105, 1.6830], // interventricular foramina
  [0.0215, 1.6475], // lamina terminalis → optic recess
  [0.0140, 1.6440], // infundibular recess
  [0.0030, 1.6470], // tuber cinereum, mammillary bodies
  [-0.0060, 1.6525], // posterior perforated substance
  [-0.0135, 1.6595], // opening of the aqueduct
  [-0.0190, 1.6665], // posterior commissure, pineal recess
  [-0.0190, 1.6745], // habenular commissure, suprapineal recess
  [-0.0120, 1.6830], // roof (tela choroidea)
  [0.0000, 1.6860],
];
/** Half width of the third ventricle (m) and the rounding of its edges. */
export const THIRD_HALF_W = 0.0024;
const THIRD_ROUND = 0.0018;
/** Interthalamic adhesion: a gray-matter bridge across the slit (centre, radii x/y/z). */
export const ADHESION: { c: V3; r: V3 } = { c: [0, 1.6765, -0.0010], r: [0.0045, 0.0030, 0.0050] };
/** Posterior commissure: a bundle across the posterior wall above the aqueduct opening. */
export const POST_COMMISSURE: { c: V3; r: number } = { c: [0, 1.6633, -0.0172], r: 0.0011 };
/** Recesses: [base (in the slit), tip, base radius, tip radius]. */
export const RECESS: Record<'optic' | 'infundibular' | 'pineal' | 'suprapineal', [V3, V3, number, number]> = {
  optic: [[0, 1.6490, 0.0190], [0, 1.6418, 0.0250], 0.0020, 0.0009],
  infundibular: [[0, 1.6475, 0.0145], [0, 1.6405, 0.0155], 0.0018, 0.0008],
  pineal: [[0, 1.6668, -0.0175], [0, 1.6620, -0.0262], 0.0016, 0.0008],
  suprapineal: [[0, 1.6728, -0.0178], [0, 1.6690, -0.0285], 0.0017, 0.0009],
};
/**
 * Teleport view inside the third ventricle: behind the lamina terminalis, looking back along the slit
 * with the interthalamic adhesion in the upper part of the view and the posterior wall (suprapineal and
 * pineal recesses, opening of the aqueduct) behind it.
 */
export const THIRD_VIEW: { pos: V3; look: V3 } = { pos: [0, 1.6680, 0.0115], look: [0, 1.6735, -0.0120] };
export const AQUEDUCT: V3[] = [[0, 1.6605, -0.0122], [0, 1.6545, -0.0195], [0, 1.6455, -0.0262], [0, 1.6340, -0.0325], [0, 1.6265, -0.0352], [0, 1.6215, -0.0362]];
export const FOURTH: V3 = [0, 1.6190, -0.0365];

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

/** Third ventricle: slit + recesses − interthalamic adhesion − posterior commissure. */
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
  );
  return S.subtract(cavity, bridges, 0.0012);
}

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
  const third = thirdVentricle();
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
        // down in front of the interthalamic adhesion, over the floor to the aqueduct
        [0, 1.6745, 0.0075], [0, 1.6665, 0.0040], [0, 1.6600, -0.0040], ...AQUEDUCT.slice(0, 5), FOURTH,
      ],
      clearance: 0.0008,
    },
    {
      id: 'nerv_third_ventricle_loop',
      name: 'III желудочек: вокруг межталамического сращения и к углублениям',
      points: [
        // from the foramen over the adhesion, behind and under it, back up in front of it
        MONRO[2], [0, 1.6820, 0.0030], [0, 1.6820, -0.0060], [0, 1.6765, -0.0095], [0, 1.6705, -0.0050],
        [0, 1.6705, 0.0045], [0, 1.6780, 0.0065],
        // down the lamina terminalis to the optic recess, back to the infundibular recess
        [0, 1.6600, 0.0120], [0, 1.6510, 0.0180], [0, 1.6490, 0.0150], [0, 1.6505, 0.0080],
        // along the floor to the aqueduct opening and up the posterior wall to the pineal recess
        [0, 1.6545, -0.0020], [0, 1.6600, -0.0110], [0, 1.6690, -0.0150], [0, 1.6740, -0.0150],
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
