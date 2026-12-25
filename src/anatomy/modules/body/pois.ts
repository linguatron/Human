/**
 * Outside teleport points contributed by the body module (group 'outside').
 * All positions are in free space outside the skin (checked by tools/validate.ts and body/check.ts).
 */
import type { Poi } from '../../types';
import { HEAD, LIMBS } from '../../landmarks';

const E = HEAD.eyeL;
const W = LIMBS.wrist;

export const BODY_POIS: Poi[] = [
  {
    id: 'body_eye_closeup', name: 'Глаз и веки крупным планом', group: 'outside',
    // from the temple's side, the nose out of the lens's way
    pos: [E[0] + 0.0248, E[1] + 0.0007, E[2] + 0.0616], look: [E[0] + 0.0038, E[1] + 0.0018, E[2] + 0.0168], scale: 0.006,
    desc: 'Левый глаз вблизи: веки, глазная щель, роговица и радужка. Отсюда видно, как веки охватывают глазное яблоко.',
  },
  {
    id: 'body_head_profile', name: 'Голова в профиль', group: 'outside',
    pos: [0.46, 1.625, 0.085], look: [0.0015, 1.6154, 0.0278], scale: 0.03,
    desc: 'Вид на голову слева: лоб, нос, губы, подбородок, височная область и место, где ухо соединяется с головой.',
  },
  {
    id: 'body_head_back', name: 'Затылок', group: 'outside',
    pos: [0.12, 1.70, -0.45], look: [0, 1.62, -0.06], scale: 0.03,
    desc: 'Вид на голову и шею сзади: затылок, задняя поверхность шеи, надплечья.',
  },
  {
    id: 'body_top_view', name: 'Вид сверху', group: 'outside',
    pos: [0.0, 2.55, 0.32], look: [0, 1.1, 0.0], scale: 0.15,
    desc: 'Тело с высоты: макушка, плечевой пояс, A-образная поза рук и стопы на полу.',
  },
  {
    id: 'body_hand_closeup', name: 'Кисть руки', group: 'outside',
    pos: [W[0] + 0.1715, W[1] - 0.0612, W[2] - 0.0024], look: [W[0] + 0.0025, W[1] - 0.0818, W[2] + 0.0249], scale: 0.015,
    desc: 'Левая кисть с тыльной стороны: запястье, костяшки, пять пальцев и ногти.',
  },
  {
    id: 'body_palm', name: 'Ладонь', group: 'outside',
    pos: [W[0] - 0.085, W[1] - 0.03, W[2] + 0.17], look: [W[0] + 0.0012, W[1] - 0.06, W[2] + 0.005], scale: 0.01,
    desc: 'Ладонь левой руки, повёрнутая к бедру: возвышения большого пальца и мизинца, подушечки пальцев.',
  },
  {
    id: 'body_foot_closeup', name: 'Стопа', group: 'outside',
    pos: [0.359, 0.14, 0.2], look: [0.0871, 0.0442, 0.0711], scale: 0.025,
    desc: 'Левая стопа: лодыжки, пятка, тыльная сторона стопы и пальцы с ногтями.',
  },
];
