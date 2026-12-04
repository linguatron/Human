/**
 * Teleport points of the muscles of the trunk and limbs (group 'muscles'): the skin is hidden and the
 * muscles shown, so these points look at the muscles themselves (the rule of data/pois.ts that hides the
 * muscles together with the skin applies only to points that do not mention them).
 */
import type { Poi } from '../../types';

/** Skin hidden, muscles shown; the rest as everywhere (bones, vessels and nerves show in the gaps). */
const MUSCLES_VIEW = { body: false, muscles: true } as const;

export const MUSCLE_POIS: Poi[] = [
  {
    id: 'mus_overview', name: 'Мышцы тела', group: 'muscles',
    pos: [0.52, 1.16, 1.42], look: [0, 0.93, 0], scale: 0.15, layers: { ...MUSCLES_VIEW },
    desc: 'Около 600 скелетных мышц составляют почти 40 % массы тела. Каждая начинается на одной кости и прикрепляется к другой, перекидываясь через сустав; сокращаясь, мышца сближает точки прикрепления.',
  },
  {
    id: 'mus_trunk_front', name: 'Мышцы груди и живота', group: 'muscles',
    pos: [0.36, 1.24, 0.66], look: [0.03, 1.15, 0.06], scale: 0.05, layers: { ...MUSCLES_VIEW },
    desc: 'Большая грудная мышца приводит и поворачивает плечо внутрь. Прямая, косые и поперечная мышцы живота образуют брюшную стенку, сгибают туловище и создают брюшной пресс; посередине их апоневрозы сходятся в белую линию.',
  },
  {
    id: 'mus_back', name: 'Мышцы спины', group: 'muscles',
    pos: [0.40, 1.30, -0.78], look: [0.02, 1.20, -0.08], scale: 0.05, layers: { ...MUSCLES_VIEW },
    desc: 'Поверхностные мышцы спины — трапециевидная и широчайшая — двигают лопатку и плечо. Глубже лежат ромбовидные мышцы и мышца, поднимающая лопатку, а вдоль позвоночника — мышца, выпрямляющая позвоночник.',
  },
  {
    id: 'mus_shoulder_arm', name: 'Мышцы плеча', group: 'muscles',
    pos: [0.60, 1.34, 0.24], look: [0.24, 1.28, -0.02], scale: 0.03, layers: { ...MUSCLES_VIEW },
    desc: 'Дельтовидная мышца отводит руку. Спереди на плече лежат двуглавая и плечевая мышцы — сгибатели локтя, сзади — трёхглавая мышца, его разгибатель.',
  },
  {
    id: 'mus_forearm_hand', name: 'Мышцы предплечья и кисти', group: 'muscles',
    // (the crosshair on the extensor digitorum, 2° off the radius it used to name)
    pos: [0.60, 1.02, 0.15], look: [0.3097, 0.9722, -0.0228], scale: 0.025, layers: { ...MUSCLES_VIEW },
    desc: 'На предплечье около двадцати мышц: спереди и изнутри — сгибатели кисти и пальцев и пронаторы, сзади и снаружи — разгибатели и супинатор. Их длинные сухожилия проходят через запястье к пальцам.',
  },
  {
    id: 'mus_thigh', name: 'Мышцы бедра', group: 'muscles',
    pos: [0.36, 0.78, 0.50], look: [0.10, 0.70, 0.03], scale: 0.04, layers: { ...MUSCLES_VIEW },
    desc: 'Спереди — четырёхглавая мышца, разгибатель колена, и портняжная мышца, самая длинная в теле. Изнутри лежат приводящие мышцы, сзади — двуглавая, полусухожильная и полуперепончатая мышцы, сгибатели колена.',
  },
  {
    id: 'mus_leg', name: 'Мышцы голени', group: 'muscles',
    pos: [0.36, 0.34, -0.40], look: [0.10, 0.28, -0.03], scale: 0.03, layers: { ...MUSCLES_VIEW },
    desc: 'Икроножная и камбаловидная мышцы сзади сходятся в пяточное (ахиллово) сухожилие и поднимают пятку при ходьбе. Спереди лежат передняя большеберцовая мышца и длинные разгибатели пальцев, снаружи — малоберцовые мышцы.',
  },
];
