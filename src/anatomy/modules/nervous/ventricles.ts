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
 * cerebral aqueduct (posterior-inferior corner); the anterior commissure bulges into the anterior wall
 * above the lamina terminalis; the posterior wall carries the posterior commissure
 * with the pineal recess above it (into the stalk of the pineal body) and the suprapineal recess under
 * the roof. The interthalamic adhesion crosses the slit in its upper anterior part — a bridge of gray
 * matter the observer can fly around. The adhesion and both commissures are carved OUT of the lumen,
 * so the brain tissue stays there and their surfaces carry their own labels.
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import type { LumenSystem, PathDef } from '../../types';
import { mxp } from '../skeleton/util';
import { AC_ZY, PC_ZY } from './brain';

const LINE = 'brain_white';

/** Left lateral ventricle centreline pieces (under the corpus callosum, nervous/brain.ts CC). */
export const LV = {
  anterior: [[0.0068, 1.6745, 0.0320], [0.0070, 1.6770, 0.0200], [0.0080, 1.6795, 0.0090]] as V3[],
  body: [[0.0080, 1.6795, 0.0090], [0.0100, 1.6820, -0.0050], [0.0125, 1.6815, -0.0185], [0.0170, 1.6775, -0.0305]] as V3[],
  posterior: [[0.0170, 1.6775, -0.0305], [0.0180, 1.6735, -0.0440], [0.0160, 1.6705, -0.0560]] as V3[],
  inferior: [[0.0170, 1.6775, -0.0305], [0.0250, 1.6690, -0.0330], [0.0315, 1.6600, -0.0240], [0.0345, 1.6560, -0.0090], [0.0355, 1.6555, 0.0060]] as V3[],
};
/** Interventricular foramen (Monro): anterior horn/body junction → top of the third ventricle (between the fornix column and the anterior thalamus). */
export const MONRO: V3[] = [[0.0072, 1.6782, 0.0118], [0.0036, 1.6732, 0.0106], [0.0000, 1.6675, 0.0090]];
/**
 * Midsagittal outline of the third ventricle: [z, y] (anterior = +z), convex; edges rounded by
 * THIRD_ROUND. ≈ 27 mm long (lamina terminalis → posterior wall; AC–PC ≈ 24 mm) and ≈ 22 mm tall
 * (tuber cinereum → roof), with the recesses ≈ 26 mm. Anterior-superior corner at the interventricular
 * foramina, the anterior commissure bulging into the anterior wall (lamina terminalis), floor ≥ 1,5 mm
 * above the mammillary bodies and the chiasm, posterior-inferior corner at the aqueduct; the roof lies
 * under the fornix (nervous/brain.ts AC_ZY, PC_ZY, MAMMILLARY_L).
 */
export const THIRD_OUTLINE: [number, number][] = [
  [0.0095, 1.6690], // interventricular foramina
  [0.0172, 1.6455], // lamina terminalis → optic recess
  [0.0120, 1.6432], // infundibular recess
  [0.0040, 1.6475], // tuber cinereum, mammillary bodies
  [-0.0020, 1.6500], // posterior perforated substance
  [-0.0065, 1.6530], // opening of the aqueduct
  [-0.0110, 1.6588], // posterior commissure, pineal recess
  [-0.0110, 1.6645], // habenular commissure, suprapineal recess
  [-0.0060, 1.6682], // roof (tela choroidea)
  [0.0030, 1.6695],
];
/** Half width of the third ventricle (m) and the rounding of its edges. */
export const THIRD_HALF_W = 0.0024;
const THIRD_ROUND = 0.0010;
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
export const AQUEDUCT: V3[] = [[0, 1.6540, -0.0060], [0, 1.6488, -0.0135], [0, 1.6425, -0.0210], [0, 1.6380, -0.0268], [0, 1.6330, -0.0322], [0, 1.6265, -0.0352], [0, 1.6215, -0.0362]];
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
    S.tag(S.capsule([-0.004, AC_ZY[1], AC_ZY[0]], [0.004, AC_ZY[1], AC_ZY[0]], 0.0016, { t: LINE }), LINE, 'nerv_anterior_commissure'),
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
  const aq = S.tag(S.tube(AQUEDUCT, [0.0013, 0.0012, 0.0012, 0.0012, 0.0012, 0.0013, 0.0016], { smooth: 3, t: LINE }), LINE, 'nerv_aqueduct');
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
        [0.0070, 1.6760, 0.0280], [0.0072, 1.6772, 0.0200], ...MONRO,
        // down in front of the interthalamic adhesion, over the floor to the aqueduct
        [0, 1.6655, 0.0072], [0, 1.6585, 0.0068], [0, 1.6525, 0.0035], [0, 1.6535, -0.0015], [0, 1.6550, -0.0045], ...AQUEDUCT.slice(0, -1), FOURTH,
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
      points: [...LV.anterior, ...LV.body.slice(1), ...LV.inferior.slice(1, 4)],
      clearance: 0.0008,
    },
  ];
}

export { mxp };
