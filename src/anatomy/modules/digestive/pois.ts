/**
 * Teleport points and guided routes of the digestive / urinary module. Everything is derived from
 * the layout (and the generated small-intestine centreline), so the points stay inside the lumens
 * when the layout is refined.
 */
import type { Poi, PathDef } from '../../types';
import type { V3 } from '../../../sdf/types';
import { catmullRom, lerp, add, sub, mul, norm } from '../../../sdf/math';
import { arcLengths, pointAt, resample } from './util';
import {
  MOUTH, ESOPHAGUS, STOMACH, DUODENUM, PAPILLA, COLON, ANAL_CANAL, APPENDIX, CECUM_POUCH, ILEOCECAL_VALVE,
  ILEAL_PAPILLA, KIDNEY,
} from './layout';
import { SI_CENTRELINE } from './siPath';
import { ORAL_LIFT } from './mouth';
import { siRoute } from './intestine';
import { AIRWAY, HEART } from '../../landmarks';

/** Point at fraction u ∈ [0,1] of the arc length of a polyline. */
function along(pts: V3[], u: number): V3 {
  const cum = arcLengths(pts);
  return pointAt(pts, cum, u * cum[cum.length - 1]);
}

const DIG = 'digestive' as const;

/**
 * View down the proximal jejunum: the straightest 36 mm stretch of the centreline between 0.12 and
 * 0.40 m from the duodenojejunal flexure (camera at its start, looking along it).
 */
function jejunumView(): { pos: V3; look: V3 } {
  const pts = resample(SI_CENTRELINE, 0.003);
  const cum = arcLengths(pts);
  const ahead = 0.036;
  let best = -1, bs = 0.15;
  for (let s = 0.12; s <= Math.min(0.40, cum[cum.length - 1] - ahead); s += 0.003) {
    const a = pointAt(pts, cum, s), b = pointAt(pts, cum, s + ahead);
    const straight = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / ahead;
    if (straight > best + 1e-3) { best = straight; bs = s; }
  }
  return { pos: pointAt(pts, cum, bs), look: pointAt(pts, cum, bs + ahead) };
}

export function digestivePois(): Poi[] {
  const colon = catmullRom(COLON.map((c) => c.p), 6);
  const stomachPath = catmullRom(STOMACH.path, 6);
  const eso = catmullRom(ESOPHAGUS, 6);
  const duo = catmullRom(DUODENUM.map((d) => d.p), 6);
  const rect = COLON.filter((c) => c.l === 'dig_rectum').map((c) => c.p);
  const transverse = COLON.filter((c) => c.l === 'dig_transverse_colon').map((c) => c.p);
  const midT = transverse[Math.floor(transverse.length / 2)];
  const cecumC = lerp(CECUM_POUCH.c, COLON[1].p, 0.35);
  void colon;
  return [
    {
      id: 'dig_mouth', name: 'Рот снаружи', group: DIG,
      pos: [0, 1.5560 + ORAL_LIFT, 0.1650], look: [0, 1.5530 + ORAL_LIFT, 0.0900], scale: 0.010,
      desc: 'Губы и приоткрытая ротовая щель — вход в пищеварительный тракт. Влетите между зубами.',
    },
    {
      id: 'dig_oral_cavity', name: 'Полость рта', group: DIG,
      pos: [0, MOUTH.vault.c[1] + ORAL_LIFT + 0.0010, 0.0700], look: [0, 1.5550, 0.0250], scale: 0.003, // headlamp ∝ scale²: smaller is too dark here
      desc: 'Внутри рта: сверху — сводчатое твёрдое нёбо, снизу — спинка языка, по бокам — коренные зубы. Прямо перед вами — мягкое нёбо с язычком и зев, ведущий в глотку.',
    },
    {
      // on the swallowing route (dig_mouth_esophagus) just below the faucial isthmus, looking down (a
      // little backwards, so the picture stays upright in a tour): the pharynx running down behind and,
      // in front at the root of the tongue, the free edge of the epiglottis with the valleculae
      // (also the view target of the «Путь пищи» stop «Ротоглотка»)
      id: 'dig_tour_oropharynx', name: 'Ротоглотка: надгортанник', group: DIG,
      pos: [0, 1.5549, 0.0211], look: add(AIRWAY.epiglottisTip, [0, 0, -0.0018]), scale: 0.0045,
      desc: 'Ротоглотка, вид вниз: глотка уходит вниз, к гортаноглотке и пищеводу, а впереди, у корня языка, — край надгортанника и ямки-валлекулы перед ним.',
    },
    {
      // top of the laryngopharynx on the swallowing route, looking down and forward at the laryngeal
      // inlet (also the view target of the «Путь пищи» stop «Гортаноглотка»)
      id: 'dig_tour_laryngopharynx', name: 'Гортаноглотка: вход в гортань', group: DIG,
      pos: [0, 1.5311, 0.0027], look: lerp(AIRWAY.laryngopharynx, AIRWAY.larynxInlet, 0.65), scale: 0.0070,
      desc: 'Гортаноглотка позади гортани: впереди — вход в гортань (внутри видны голосовые складки), по бокам от него — грушевидные карманы, позади — воронка, ведущая в пищевод.',
    },
    {
      // thoracic oesophagus level with the centre of the left atrium, in the back of the lumen, looking
      // forward through the X-ray (translucent) wall at the atrium and its pulmonary veins
      // (the «Путь пищи» view stop «Левое предсердие»)
      id: 'dig_tour_esophagus_la', name: 'Пищевод и левое предсердие', group: DIG,
      pos: add(eso.reduce((b, p) => (Math.abs(p[1] - HEART.LA[1]) < Math.abs(b[1] - HEART.LA[1]) ? p : b)), [0, 0, -0.0025]),
      look: HEART.LA, scale: 0.0020, xray: true,
      desc: 'Грудной отдел пищевода, стенка показана полупрозрачной: прямо впереди, за ней, лежит левое предсердие с впадающими в него лёгочными венами.',
    },
    {
      id: 'dig_esophagus', name: 'Пищевод', group: DIG,
      pos: along(eso, 0.33), look: along(eso, 0.62), scale: 0.0011,
      desc: 'Мышечная трубка с продольными складками слизистой ведёт вниз, через диафрагму, к желудку.',
    },
    {
      id: 'stomach', name: 'Желудок изнутри', group: DIG,
      pos: along(stomachPath, 0.42), look: along(stomachPath, 0.93), scale: 0.0035,
      desc: 'Тело желудка: извилистые складки слизистой сходятся к привратнику, через который пища уходит в двенадцатиперстную кишку.',
    },
    {
      id: 'dig_pylorus', name: 'Привратник', group: DIG,
      pos: along(stomachPath, 0.70), look: STOMACH.pylorus, scale: 0.0022,
      desc: 'Пилорическая часть желудка сужается к привратнику — мышечному сфинктеру, который порциями пропускает пищу в кишку.',
    },
    {
      id: 'dig_duodenum', name: 'Двенадцатиперстная кишка', group: DIG,
      pos: along(duo, 0.30), look: PAPILLA, scale: 0.0018,
      desc: 'Нисходящая часть двенадцатиперстной кишки: на её стенке — большой сосочек, через который поступают жёлчь и сок поджелудочной железы.',
    },
    {
      id: 'small_intestine', name: 'Тонкая кишка (тощая)', group: DIG,
      ...jejunumView(), scale: 0.0018,
      desc: 'Внутри тощей кишки: круговые складки слизистой покрыты ворсинками, через которые всасываются питательные вещества.',
    },
    {
      id: 'dig_appendix', name: 'Слепая кишка и аппендикс', group: DIG,
      pos: cecumC, look: lerp(APPENDIX[0], ILEOCECAL_VALVE, 0.4), scale: 0.0030,
      desc: 'Слепая кишка — начало толстой кишки. Сбоку видна подвздошно-слепокишечная (илеоцекальная) заслонка, ниже — устье червеобразного отростка.',
    },
    {
      id: 'dig_colon', name: 'Поперечная ободочная кишка', group: DIG,
      pos: midT, look: transverse[transverse.length - 2], scale: 0.0030,
      desc: 'Просвет толстой кишки разделён полулунными складками на гаустры — мешкообразные выпячивания стенки.',
    },
    {
      id: 'dig_rectum', name: 'Прямая кишка', group: DIG,
      pos: rect[1], look: ANAL_CANAL[2], scale: 0.0028,
      desc: 'Ампула прямой кишки с поперечными складками; ниже — анальный канал, ведущий наружу.',
    },
  ];
}

/**
 * Body-cavity views. Their positions must lie in free space between the organs; they were chosen
 * with a free-space search over the assembled anatomy (see the module report).
 */
export function cavityPois(): Poi[] {
  const kL = KIDNEY.c;
  return [
    {
      id: 'dig_liver', name: 'Печень и жёлчный пузырь', group: DIG,
      pos: [-0.0220, 1.0640, 0.0820], look: [-0.0550, 1.0950, 0.0300], scale: 0.0030,
      desc: 'Вид из брюшной полости на нижнюю поверхность печени: правая доля, жёлчный пузырь в своей ямке у её нижнего края и рядом с ним — квадратная доля.',
    },
    {
      id: 'dig_kidneys', name: 'Почки', group: 'urinary',
      pos: add(kL, [-0.0180, -0.0150, 0.0500]), look: add(kL, [0.0020, -0.0020, -0.0020]), scale: 0.0030,
      desc: 'Левая почка за брюшиной, от XI–XII грудного до II поясничного позвонка (правая — на 1–2 см ниже): бобовидный орган, ворота которого обращены к позвоночнику; в них входят почечные вена (спереди) и артерия, ниже и сзади выходит лоханка, переходящая в мочеточник. Ворота ведут в почечную пазуху, заполненную жировой клетчаткой, в которой большие чашки сливаются в лоханку. На верхнем полюсе лежит надпочечник, сзади верхний полюс прилежит к диафрагме.',
    },
  ];
}

/** Guided routes through the lumens (also regression checks for the validator). */
export function digestivePaths(): PathDef[] {
  // oral part lifted with the oral complex (mouth.ts ORAL_LIFT); over the back of the tongue the
  // route descends through the middle of the faucial isthmus to the unchanged oropharynx
  const L = ORAL_LIFT;
  // (between the lips, under the upper incisal edges and over the lower ones: the jaw rests ≈ 3 mm open)
  const mouth: V3[] = [
    [0, 1.5521 + L, 0.1000], [0, 1.5517 + L, 0.0920], [0, 1.5511 + L, 0.0855], [0, 1.5516 + L, 0.0800],
    [0, 1.5540 + L, 0.0740], [0, 1.5560 + L, 0.0620], [0, 1.5560 + L, 0.0480], [0, 1.5560 + 0.75 * L, 0.0340],
    [0, 1.5530, 0.0240],
  ];
  const eso = catmullRom(ESOPHAGUS, 4);
  // swallowing route: over the back of the tongue through the upper part of the faucial isthmus (the
  // widest, ≥ 5 mm), in front of and under the uvula down the oropharynx, behind the epiglottis and
  // the larynx (the post-cricoid part of the laryngopharynx, between the piriform recesses) to the
  // pharyngo-oesophageal junction at ≈ C6, then 2 cm into the oesophagus (≥ 5 mm of free space)
  const swallow: V3[] = [
    ...mouth.slice(0, 7),
    [0, 1.5660, 0.0330], [0, 1.5600, 0.0235], [0, 1.5535, 0.0205], [0, 1.5470, 0.0160], [0, 1.5400, 0.0075],
    [0, 1.5260, 0.0010], [0, 1.5100, -0.0010], [0, 1.4960, -0.0028],
    ...eso.filter((p) => p[1] < ESOPHAGUS[0][1] - 0.002 && p[1] > 1.465),
  ];
  const stomachPath = catmullRom(STOMACH.path, 4);
  // out of the pylorus straight along the pyloric canal (through the middle of the pyloric ring), then
  // into the bulb, which turns ≈ 50° away from the canal
  const duoC = catmullRom(DUODENUM.map((d) => d.p), 4);
  const pdir = norm(sub(STOMACH.path[STOMACH.path.length - 1], STOMACH.path[STOMACH.path.length - 2]));
  const duo: V3[] = [duoC[0], add(duoC[0], mul(pdir, 0.0025)), ...duoC.slice(3)];
  const colon = catmullRom(COLON.map((c) => c.p), 4);
  // ileum → through the slit between the lips of the valve (along the papilla's axis, past the lip
  // tips) → cecum, then the colon frame from the cecum upwards
  const pastLips = add(ILEAL_PAPILLA.base, mul(ILEAL_PAPILLA.axis, 0.011));
  const cecumEntry: V3[] = [pastLips, lerp(pastLips, COLON[1].p, 0.5), COLON[1].p];
  const anus = ANAL_CANAL;
  const outside = add(anus[anus.length - 1], mul(norm(sub(anus[anus.length - 1], anus[anus.length - 2])), 0.004));
  return [
    { id: 'dig_mouth_fauces', name: 'Рот → зев', points: mouth, clearance: 0.0008 },
    { id: 'dig_mouth_esophagus', name: 'Рот → зев → глотка → пищевод', points: swallow, clearance: 0.0008 },
    { id: 'dig_esophagus_stomach', name: 'Пищевод → желудок → привратник', points: [...eso.slice(1), ...stomachPath.slice(1)], clearance: 0.0008 },
    { id: 'dig_duodenum_ileum', name: 'Двенадцатиперстная → тощая → подвздошная кишка', points: [...duo, ...siRoute(), ...cecumEntry], clearance: 0.0008 },
    { id: 'dig_colon_anus', name: 'Слепая кишка → ободочная → прямая → анус', points: [...colon.slice(4), ...anus.slice(1), outside], clearance: 0.0008 },
  ];
}
