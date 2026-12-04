/**
 * Frontal sinuses: paired air cavities in the frontal bone behind the glabella and the superciliary
 * arches, above the medial orbital roofs, separated by a bony septum at the midline (landmarks
 * FRONTAL_SINUS). Each drains through its frontonasal duct, which descends through the anterior
 * ethmoid lateral to the middle concha and opens into the front of the middle nasal meatus — so the
 * sinus is flyable from the nasal cavity.
 *
 * A lumen system of its own (thin mucosal lining); it joins the airway lumen of the same module in
 * the middle meatus. The skull keeps ≥ 2 mm of bone around the sinus (skeleton/skull.ts
 * anteriorFossaKeepout): the inner table separates it from the anterior cranial fossa.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import type { LabelDef, LumenSystem, PathDef, Poi } from '../../types';
import * as S from '../../../sdf/build';
import { FRONTAL_SINUS } from '../../landmarks';
import { frameY, norm, catmullRom } from '../../../sdf/math';

const T = 'nasal_mucosa';

/** Left sinus cavity (without the duct). */
export function frontalSinusShapeL(): SdfNode {
  const { vertical: v, lateral: l, floor: f } = FRONTAL_SINUS;
  return S.smooth(0.003,
    S.ellipsoid(v.c, v.r, { t: T, m: frameY(norm([0, 1, v.lean])) }),
    S.ellipsoid(l.c, l.r, { t: T }),
    S.ellipsoid(f.c, f.r, { t: T }),
  );
}

/** Both sinuses (without the ducts): the skull keeps its bone around them. */
export function frontalSinusShape(): SdfNode {
  const L = frontalSinusShapeL();
  return S.union(L, S.mirrorX(L));
}

/** Catmull-Rom samples per control segment of the duct's centreline (the duct tube and its funnel). */
const DUCT_SMOOTH = 3;
/**
 * Mouth of the duct: from the centreline sample `from` (y ≈ 1.624, 10 mm above the opening, in the
 * lateral nasal wall ≥ 1.5 mm from the nasal cavity) down to the opening the funnel widens from the
 * duct radius to `r` (quadratically: most of the widening is in the last few millimetres).
 */
const FUNNEL = { from: 9, r: 0.0018 };

/**
 * The opening of the left frontonasal duct as part of the AIRWAY lumen: a tube along the lower part
 * of the duct's own centreline (the same spline samples as the duct tube), widening towards the
 * middle meatus. Where it starts it coincides with the duct (same axis, same radius), so the two
 * lumen systems join without a seam; nose.ts blends it into the nasal cavity with a smooth union, so
 * the duct opens into the front of the middle meatus as a smooth funnel. (The bare duct tube, hard-
 * unioned with the airway, cut through the lateral part of the middle concha and the thin lamella
 * beside it with flat faces and sharp step edges.)
 */
export function frontonasalFunnelL(): SdfNode {
  const P = catmullRom(FRONTAL_SINUS.duct, DUCT_SMOOTH).slice(FUNNEL.from);
  const r0 = FRONTAL_SINUS.ductRadius, n = P.length - 1;
  const R = P.map((_, i) => r0 + (FUNNEL.r - r0) * (i / n) ** 2);
  return S.tube(P, R, { t: T, l: 'resp_frontonasal_duct' });
}

export function frontalSinusLumen(): LumenSystem {
  const L = S.smooth(0.0015,
    S.tag(frontalSinusShapeL(), T, 'resp_frontal_sinus'),
    S.tag(S.tube(FRONTAL_SINUS.duct, FRONTAL_SINUS.ductRadius, { smooth: DUCT_SMOOTH, t: T }), T, 'resp_frontonasal_duct'),
  );
  return {
    id: 'frontal_sinus', name: 'Лобные пазухи', node: S.union(L, S.mirrorX(L)),
    wall: 0.001, wallLayer: 'body', wallTissue: 'airway_wall',
  };
}

const R = 'respiratory' as const;

export const FRONTAL_SINUS_LABELS: LabelDef[] = [
  {
    key: 'resp_frontal_sinus', name: 'Лобная пазуха', system: R,
    desc: 'Парная воздухоносная полость в лобной кости позади надбровной дуги и глабеллы, над медиальной частью крыши глазницы. Правую и левую пазухи разделяет тонкая костная перегородка, задняя стенка отделяет пазуху от передней черепной ямки и лобных долей мозга. Пазуха выстлана слизистой оболочкой и по лобно-носовому каналу открывается в средний носовой ход.',
    facts: [
      'Лобные пазухи начинают развиваться в раннем детстве и достигают окончательных размеров лишь после полового созревания.',
      'Размеры и форма лобных пазух у разных людей сильно различаются, а у части людей одна или обе пазухи не развиваются.',
      'Воспаление слизистой лобной пазухи называют фронтитом.',
    ],
  },
  {
    key: 'resp_frontonasal_duct', name: 'Лобно-носовой канал', system: R,
    desc: 'Узкий канал, по которому слизь и воздух переходят из лобной пазухи в полость носа. Он спускается от дна пазухи через передние ячейки решётчатой кости и открывается в передней части среднего носового хода, под средней носовой раковиной.',
    facts: [
      'При отёке слизистой (насморк, аллергия) канал легко перекрывается, и отток из пазухи нарушается.',
    ],
  },
];

const D = FRONTAL_SINUS.duct;

export function frontalSinusPaths(): PathDef[] {
  return [{
    id: 'resp_frontal_sinus_route',
    name: 'Средний носовой ход → лобно-носовой канал → лобная пазуха',
    // from the front of the middle meatus (under the middle concha) up the duct into the floor of the
    // sinus, then up its vertical part
    points: [[0.0108, 1.6100, 0.0690], ...[...D].reverse(), [0.0094, 1.6560, 0.0768], [0.0086, 1.6650, 0.0784]] as V3[],
    clearance: 0.0008,
  }];
}

export function frontalSinusPois(): Poi[] {
  return [{
    id: 'resp_frontal_sinus', name: 'Лобная пазуха', group: 'respiratory',
    pos: [0.0086, 1.6650, 0.0786], look: [0.0102, 1.6500, 0.0740], scale: 0.0010,
    desc: 'Левая лобная пазуха — воздухоносная полость в лобной кости над глазницей. Внизу — устье лобно-носового канала: по нему можно спуститься в средний носовой ход носовой полости. За медиальной стенкой — костная перегородка и правая пазуха, за задней — передняя черепная ямка с лобными долями мозга.',
  }];
}
