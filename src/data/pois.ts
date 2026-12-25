/**
 * Built-in teleport points (outside views) + quick-key assignment.
 * Anatomy modules contribute the rest of the points (ModuleOutput.pois).
 */
import type { Poi } from '../anatomy/types';

export const BUILTIN_POIS: Poi[] = [
  {
    id: 'overview', name: 'Обзор: всё тело', group: 'outside',
    // the figure fills ~80 % of the picture's height (70° lens)
    pos: [0.66, 1.02, 1.52], look: [0.0015, 0.8673, 0.0121], scale: 0.25,
    desc: 'Вид на человека целиком со стороны. Отсюда удобно выбрать, куда отправиться.',
  },
  {
    id: 'outside_back', name: 'Вид сзади', group: 'outside',
    pos: [-0.6, 1.1, -1.47], look: [0.0013, 0.8717, -0.0081], scale: 0.25,
    desc: 'Человек со спины: затылок, спина, поясница и задняя поверхность ног.',
  },
  {
    id: 'outside_face', name: 'Лицо крупным планом', group: 'outside',
    // (three-quarter portrait at eye level; nearer than ~0.4 m the 70° lens swells the nose)
    pos: [0.17, 1.625, 0.46], look: [0.0063, 1.6052, 0.0325], scale: 0.03,
    desc: 'Лицо вблизи. Через ноздри можно влететь в носовую полость и дальше в дыхательные пути, через ротовую щель — в пищеварительный тракт.',
  },
  {
    id: 'outside_xray', name: 'Рентген: органы сквозь кожу', group: 'outside',
    pos: [0.35, 1.25, 1.1], look: [0, 1.15, 0], scale: 0.1, xray: true,
    desc: 'В режиме «рентгена» (клавиша X) кожа становится полупрозрачной, и сквозь неё видны рёбра, сердце, лёгкие и органы живота.',
  },
  // ── Микромир: the observer is cell-sized, the micro level (src/micro) is on screen ──
  // Positions are a fixed distance off the anatomy's walls (checked by tools/validate.ts).
  {
    id: 'micro_villi', name: 'Ворсинки тонкой кишки', group: 'micro',
    pos: [0.085913, 0.954876, 0.059832], look: [0.085512, 0.958782, 0.060921], scale: 0.0003,
    desc: 'Стенка тощей кишки при сильном увеличении: её покрывают тысячи пальцевидных ворсинок высотой 0,5–1 мм. Ворсинки во много раз увеличивают площадь всасывания; внутри каждой — сеть капилляров и лимфатический капилляр.',
  },
  {
    id: 'micro_cilia', name: 'Реснички бронха', group: 'micro',
    pos: [-0.016504, 1.359341, 0.008813], look: [-0.016681, 1.359251, 0.008786], scale: 0.00001,
    desc: 'Слизистая правого главного бронха глазами наблюдателя размером с клетку. Каждая клетка мерцательного эпителия несёт около 200 ресничек длиной 6–7 мкм; согласованно биясь, они гонят слизь с осевшей пылью вверх, к глотке.',
  },
  {
    id: 'micro_rbc', name: 'Эритроциты в аорте', group: 'micro',
    pos: [0.013926, 1.083333, -0.027074], look: [0.013907, 1.083136, -0.02705], scale: 0.000012,
    desc: 'Вы размером с клетку внутри брюшной аорты. Вокруг плывут эритроциты — двояковогнутые диски диаметром около 7,5 мкм, переносящие кислород. В одном микролитре крови их около 5 миллионов.',
  },
  {
    id: 'micro_alveoli', name: 'Альвеолы', group: 'micro',
    pos: [-0.046539, 1.271947, -0.032656], look: [-0.045623, 1.272638, -0.033008], scale: 0.00012,
    desc: 'Конец воздухоносного пути — ацинус. Его стенки покрыты альвеолами — пузырьками диаметром 0,2–0,3 мм, оплетёнными капиллярами: через их тончайшую стенку кислород переходит в кровь. В лёгких взрослого 300–500 миллионов альвеол.',
  },
];

/** Preferred order for keys 1–9 (ids that do not exist are skipped). */
export const HOTKEY_ORDER = [
  'overview', 'outside_face', 'nose_entry', 'ear_canal', 'trachea', 'heart_lv', 'stomach', 'brain_outside', 'small_intestine',
];

/** Layers of a point that does not ask for others: everything visible. */
const DEFAULT_LAYERS: Required<NonNullable<Poi['layers']>> = {
  body: true, skeleton: true, organs: true, vessels: true, nervous: true, glass: true, muscles: true, gut: true,
};

/**
 * The muscles lie between the skin and everything inside: a point that hides the skin to show organs,
 * bones, vessels or nerves (and does not mention the muscles) hides the muscles as well.
 */
function musclesFollowSkin(layers: Poi['layers']): Poi['layers'] {
  if (!layers || layers.body !== false || layers.muscles !== undefined) return layers;
  return { ...layers, muscles: false };
}

/** The stomach and the bowels are organs: a point that says nothing of them shows or hides them with the organs. */
function gutFollowsOrgans(layers: Poi['layers']): Poi['layers'] {
  if (!layers || layers.organs === undefined || layers.gut !== undefined) return layers;
  return { ...layers, gut: layers.organs };
}

/**
 * Final teleport list: keys 1–9 assigned, and every point carries its complete recommended view —
 * all layers (its own overrides on top of everything visible) and an explicit x-ray flag. Otherwise
 * the layers hidden by one point (e.g. «Головной мозг» hides the skin and the airway walls with it)
 * would stay hidden after teleporting on to a point that does not mention them (key 8 → key 5 left
 * the trachea without walls, and without collisions).
 */
export function assignHotkeys(pois: Poi[]): Poi[] {
  const out = pois.map((p) => ({
    ...p,
    layers: { ...DEFAULT_LAYERS, ...gutFollowsOrgans(musclesFollowSkin(p.layers)) },
    xray: p.xray ?? false,
    hotkey: undefined as number | undefined,
  }));
  let k = 1;
  for (const id of HOTKEY_ORDER) {
    const p = out.find((x) => x.id === id);
    if (p && k <= 9) p.hotkey = k++;
  }
  return out;
}
