/**
 * Teleport points and paths of the lymphatic module (group 'lymphatic'). Views from outside hide the
 * skin and the muscles (and the bones where they would cover the structure); the duct is flown from
 * the cisterna to the venous angle (its centre line, ./placed.ts).
 */
import type { PathDef, Poi } from '../../types';
import type { V3 } from '../../../sdf/types';
import { CISTERNA, DUCT, NODES, THYMUS } from './placed';

/** Centre of the placed node of a group nearest to a point (the crosshair of the view lands on it). */
function nodeNear(l: string, p: V3): V3 {
  let best: V3 = p, bd = Infinity;
  for (const n of NODES) {
    if (n.l !== l) continue;
    const d = Math.hypot(n.c[0] - p[0], n.c[1] - p[1], n.c[2] - p[2]);
    if (d < bd) { bd = d; best = n.c; }
  }
  return best;
}
/** Centre of the thymus part nearest to a point. */
function thymusNear(p: V3): V3 {
  let best: V3 = p, bd = Infinity;
  for (const e of THYMUS) { const d = Math.hypot(e.c[0] - p[0], e.c[1] - p[1], e.c[2] - p[2]); if (d < bd) { bd = d; best = e.c; } }
  return best;
}

/** Skin and muscles hidden (the muscles stated explicitly: data/pois.ts would hide them anyway). */
const OPEN = { body: false, muscles: false } as const;
const OPEN_BONES = { body: false, muscles: false, skeleton: false } as const;

function ductPois(): Poi[] {
  if (DUCT.pts.length < 10 || CISTERNA.pts.length < 3) return [];
  const n = DUCT.pts.length;
  return [
    {
      id: 'lym_duct', name: 'Грудной проток изнутри', group: 'lymphatic',
      pos: CISTERNA.pts[2], look: DUCT.pts[Math.min(n - 1, 8)], scale: 0.0004,
      desc: 'Внутри цистерны грудного протока: сюда сливаются поясничные и кишечный стволы. Дальше проток поднимается через аортальное отверстие диафрагмы в заднее средостение. Летите вперёд (W) — путь ведёт вверх по протоку мимо его клапанов до впадения в левый венозный угол.',
    },
  ];
}

export const LYMPH_POIS: Poi[] = [
  {
    id: 'lym_overview', name: 'Лимфатическая система', group: 'lymphatic',
    pos: [0.34, 1.24, 0.80], look: [0, 1.16, 0], scale: 0.1, layers: { ...OPEN_BONES },
    desc: 'Лимфатическая система возвращает в кровь жидкость, вышедшую из капилляров в ткани (2–4 л в сутки), и очищает её в лимфатических узлах. Узлы собраны в группы: на шее, в подмышечных ямках, у бифуркации трахеи, вдоль аорты, в брыжейке, в тазу и в паху. Лимфа течёт по сосудам и стволам к грудному и правому лимфатическому протокам и вливается в венозные углы. К органам иммунной системы относятся также тимус, селезёнка и миндалины глотки.',
  },
  ...ductPois(),
  {
    id: 'lym_mediastinum', name: 'Грудной проток в средостении', group: 'lymphatic',
    pos: [0.0, 1.27, -0.21], look: [0.0, 1.27, -0.045], scale: 0.015, layers: { ...OPEN_BONES, nervous: false },
    desc: 'Вид сзади, позвоночник убран. Грудной проток поднимается по передней поверхности тел позвонков между лёгкими, правее грудной части аорты (в теле человека — между аортой и непарной веной), позади пищевода. На уровне IV–V грудных позвонков он уходит влево и выходит на шею.',
  },
  {
    id: 'lym_venous_angle', name: 'Впадение грудного протока', group: 'lymphatic',
    pos: [0.105, 1.485, 0.085], look: [0.046, 1.438, 0.004], scale: 0.006, layers: { ...OPEN_BONES },
    desc: 'Дуга грудного протока над куполом плевры: проток огибает подключичную артерию спереди и впадает в левый венозный угол — слияние внутренней яремной и подключичной вен. Рядом впадают яремный и подключичный стволы, у шейных узлов видна цепочка глубоких шейных лимфатических узлов.',
  },
  {
    id: 'lym_neck', name: 'Лимфатические узлы шеи', group: 'lymphatic',
    pos: [0.15, 1.53, 0.10], look: nodeNear('lym_nodes_cervical', [0.042, 1.511, -0.012]), scale: 0.01, layers: { ...OPEN },
    desc: 'Глубокие шейные узлы тянутся цепочкой вдоль внутренней яремной вены от основания черепа до ключицы; крупный яремно-двубрюшный узел лежит у угла нижней челюсти. Через них проходит лимфа почти от всей головы и шеи, в том числе от нёбных миндалин и языка, — поэтому при ангине шейные узлы увеличиваются.',
  },
  {
    id: 'lym_axilla', name: 'Подмышечные узлы', group: 'lymphatic',
    pos: [0.215, 1.335, 0.065], look: nodeNear('lym_nodes_axillary', [0.147, 1.369, -0.009]), scale: 0.006, layers: { ...OPEN },
    desc: 'Подмышечные узлы лежат в жировой клетчатке подмышечной ямки вокруг подмышечных сосудов. Они принимают лимфу от руки (по поверхностным сосудам вдоль подкожных вен), от стенок груди и от молочной железы; от верхушечных узлов начинается подключичный ствол.',
  },
  {
    id: 'lym_thymus', name: 'Тимус', group: 'lymphatic',
    pos: [0.05, 1.41, 0.20], look: thymusNear([0.027, 1.398, 0.058]), scale: 0.01, layers: { ...OPEN_BONES },
    desc: 'Вилочковая железа лежит в переднем верхнем средостении позади рукоятки грудины (здесь грудина убрана), впереди плечеголовных вен и дуги аорты. Её две доли у взрослого уменьшены и в основном замещены жировой тканью; верхние концы долей поднимаются к шее.',
  },
  {
    id: 'lym_mesentery', name: 'Брыжеечные узлы', group: 'lymphatic',
    pos: [0.04, 1.03, 0.12], look: nodeNear('lym_nodes_mesenteric', [0.006, 1.045, 0.028]), scale: 0.006, layers: { ...OPEN, gut: false },
    desc: 'Кишечник здесь скрыт вместе с кожей. В брыжейке тонкой кишки вдоль верхней брыжеечной артерии лежат сотни брыжеечных узлов — самая многочисленная группа в теле. Через них идёт лимфа с всосавшимися в кишке жирами; у корня брыжейки она собирается в кишечный ствол, впадающий в цистерну грудного протока.',
  },
  {
    id: 'lym_inguinal', name: 'Паховые узлы', group: 'lymphatic',
    pos: [0.14, 0.83, 0.15], look: nodeNear('lym_nodes_inguinal', [0.069, 0.834, 0.060]), scale: 0.008, layers: { ...OPEN },
    desc: 'Поверхностные паховые узлы лежат под кожей ниже паховой связки, вокруг впадения большой подкожной вены, глубокие — у бедренной вены. Сюда по поверхностным сосудам ноги оттекает лимфа от стопы, голени и бедра, а также от ягодицы, низа живота и промежности.',
  },
];

/** Inside the thoracic duct: the cisterna → the duct → its arch → the venous angle. */
export const LYMPH_PATHS: PathDef[] = DUCT.pts.length
  ? [{
    id: 'lym_thoracic_duct', name: 'Грудной проток: от цистерны до венозного угла', clearance: 0.0006, throughMembranes: true,
    points: [CISTERNA.pts[1], ...CISTERNA.pts.slice(2, -1), ...DUCT.pts.filter((_, i) => i % 2 === 0 || i === DUCT.pts.length - 1)],
  }]
  : [];
