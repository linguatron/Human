/**
 * Teleport points of the head and neck muscles (group 'muscles'): the skin is hidden, the muscles shown; the
 * skull, the eyes and the teeth stay visible for orientation.
 */
import type { Poi } from '../../../types';

const MUSCLES_ONLY = { body: false, muscles: true } as const;

export const HEADNECK_POIS: Poi[] = [
  {
    id: 'muscles_face', name: 'Мимические мышцы', group: 'muscles',
    // (the crosshair on the levator of the upper lip: straight ahead it passed the nose into the neck)
    pos: [0.078, 1.632, 0.232], look: [0.0200, 1.6090, 0.0880], scale: 0.02, layers: { ...MUSCLES_ONLY },
    desc: 'Лицо без кожи, вид спереди и слева: круговые мышцы глаза и рта, скуловые мышцы, мышцы, поднимающие и опускающие губы и угол рта, лобное брюшко надчерепной мышцы. Мимические мышцы начинаются на костях черепа и вплетаются в кожу, поэтому, сокращаясь, двигают её.',
  },
  {
    id: 'muscles_jaw', name: 'Жевательные мышцы', group: 'muscles',
    pos: [0.215, 1.602, 0.068], look: [0.050, 1.588, 0.020], scale: 0.02, layers: { ...MUSCLES_ONLY },
    desc: 'Голова слева без кожи: жевательная мышца на ветви нижней челюсти и веер височной мышцы над скуловой дугой. Обе поднимают нижнюю челюсть и сжимают зубы; глубже, в подвисочной ямке, лежат крыловидные мышцы.',
  },
  {
    id: 'muscles_neck', name: 'Мышцы шеи', group: 'muscles',
    pos: [0.170, 1.535, 0.205], look: [0.016, 1.502, 0.020], scale: 0.02, layers: { ...MUSCLES_ONLY },
    desc: 'Шея без кожи, вид спереди и слева: подкожная мышца шеи, грудино-ключично-сосцевидная мышца, подъязычные мышцы перед гортанью, глубже — лестничные мышцы. Грудино-ключично-сосцевидная мышца делит шею на передний и боковой треугольники.',
  },
];
