/**
 * UI playground (dev only): mounts the overlay over a fake scene with mock state / anatomy /
 * actions so the UI can be inspected without WebGL or meshing.
 * Open http://localhost:5173/src/ui/dev/playground.html with `npx vite`.
 * Not part of the production build (vite builds index.html only).
 *
 * Query params: ?region=lumen|cavity|solid|outside  ?aim=1  ?flying=1  ?open=teleport|settings|help|info
 *               ?loading=1 (keep the loading screen)  ?fresh=1 (forget localStorage flags)
 */
import '../styles.css';
import type { Anatomy } from '../../anatomy/registry';
import type { LabelDef, Poi } from '../../anatomy/types';
import { AppState, QUALITY, type Region } from '../../app/state';
import { assignHotkeys, BUILTIN_POIS } from '../../data/pois';
import { UI, type UIActions } from '../UI';

const q = new URLSearchParams(location.search);
if (q.get('fresh')) {
  try { for (const k of ['hv-help-seen', 'hv-minimap', 'hv-minimap-mode']) localStorage.removeItem(k); } catch { /* ignore */ }
} else {
  try { if (!q.get('help')) localStorage.setItem('hv-help-seen', '1'); } catch { /* ignore */ }
}

const LABELS: LabelDef[] = [
  { key: 'skin_head', name: 'Голова', system: 'integumentary', desc: 'Кожа головы и лица: здесь расположены органы чувств — глаза, нос, уши и рот.' },
  { key: 'nasal_cavity', name: 'Носовая полость', system: 'respiratory', desc: 'Носовая полость согревает, увлажняет и очищает вдыхаемый воздух. Три носовые раковины с каждой стороны закручивают поток воздуха и увеличивают площадь слизистой.', facts: ['За сутки через нос проходит более 10 000 литров воздуха.', 'Слизистая носа выделяет около литра слизи в день.'] },
  { key: 'trachea', name: 'Трахея', system: 'respiratory', desc: 'Трахея — трубка длиной 10–12 см из 16–20 хрящевых полуколец. Изнутри она выстлана мерцательным эпителием, реснички которого выметают пыль вверх, к глотке.', facts: ['Реснички бьются около 1000 раз в минуту.'] },
  { key: 'liver', name: 'Печень', system: 'digestive', desc: 'Самая крупная железа тела. Обезвреживает вещества, вырабатывает жёлчь и запасает гликоген.', facts: ['Печень способна восстановиться после удаления до 70% её массы.', 'Масса печени взрослого — около 1,5 кг.', 'Через печень проходит почти 1,5 литра крови в минуту.'] },
  { key: 'femur', name: 'Бедренная кость', system: 'skeletal', desc: 'Самая длинная и прочная кость человеческого тела.' },
];

const anatomy = { labels: [null, ...LABELS], pois: [], warnings: [] } as unknown as Anatomy;

const MODULE_POIS: Poi[] = [
  { id: 'nose_entry', name: 'Нос: вход в ноздрю', group: 'head', pos: [0.009, 1.585, 0.112], look: [0.008, 1.6, 0.09], scale: 0.002, desc: 'Перед левой ноздрёй. Лети вперёд и вверх — в носовую полость.' },
  { id: 'ear_canal', name: 'Наружный слуховой проход', group: 'head', pos: [0.075, 1.625, -0.008], look: [0.05, 1.626, -0.005], scale: 0.0015, desc: 'Изогнутый канал длиной 2,5 см ведёт к барабанной перепонке.' },
  { id: 'eye_inside', name: 'Внутри глазного яблока', group: 'head', pos: [0.032, 1.645, 0.066], look: [0.032, 1.645, 0.05], scale: 0.002, xray: false },
  { id: 'trachea', name: 'Трахея', group: 'respiratory', pos: [0, 1.44, 0.024], look: [0, 1.3, 0.008], scale: 0.0015, desc: 'Хрящевые кольца трахеи и мерцательный эпителий.' },
  { id: 'bronchi', name: 'Бронхиальное дерево', group: 'respiratory', pos: [0, 1.32, 0.006], look: [-0.05, 1.29, 0], scale: 0.001, layers: { body: false, skeleton: false } },
  { id: 'stomach', name: 'Желудок', group: 'digestive', pos: [0.06, 1.09, 0.03], look: [0.02, 1.05, 0.05], scale: 0.004, desc: 'Складки слизистой желудка.' },
  { id: 'small_intestine', name: 'Тонкая кишка: ворсинки', group: 'digestive', pos: [0, 0.93, 0.04], look: [0.01, 0.93, 0.04], scale: 0.0008 },
  { id: 'heart_lv', name: 'Сердце: левый желудочек', group: 'cardio', pos: [0.045, 1.23, 0.05], look: [0.07, 1.21, 0.075], scale: 0.003, desc: 'Самая мощная камера сердца — выталкивает кровь в аорту.' },
  { id: 'aorta', name: 'Дуга аорты', group: 'cardio', pos: [0.01, 1.36, 0.04], look: [0.03, 1.37, 0.01], scale: 0.002 },
  { id: 'brain_outside', name: 'Головной мозг снаружи', group: 'nervous', pos: [0.15, 1.72, 0.1], look: [0, 1.68, -0.01], scale: 0.02, layers: { body: false, skeleton: false } },
  { id: 'spine', name: 'Позвоночник', group: 'skeleton', pos: [0.1, 1.2, -0.2], look: [0, 1.2, -0.07], scale: 0.02, layers: { body: false } },
  { id: 'kidney', name: 'Почка', group: 'urinary', pos: [0.1, 1.04, -0.02], look: [0.068, 1.035, -0.06], scale: 0.01, xray: true },
  { id: 'rbc', name: 'Эритроциты в аорте', group: 'micro', pos: [0.03, 1.26, -0.046], look: [0.03, 1.25, -0.046], scale: 0.00001, desc: 'Эритроциты диаметром 7,5 мкм несут кислород.' },
];

const state = new AppState();
const pois = assignHotkeys([...BUILTIN_POIS, ...MODULE_POIS]);

const root = document.getElementById('app')!;
const scene = document.createElement('div');
scene.id = 'scene';
scene.className = 'pg-scene';
root.appendChild(scene);
const uiRoot = document.createElement('div');
uiRoot.id = 'ui';
root.appendChild(uiRoot);

let pos: [number, number, number] = [0.9, 1.25, 2.3];
let forward: [number, number, number] = [-0.35, -0.1, -0.93];

const log = (...a: unknown[]) => console.info('[playground]', ...a);
const actions: UIActions = {
  getPois: () => pois,
  teleport: (poi) => {
    log('teleport', poi.id);
    ui.setFade(1);
    setTimeout(() => {
      pos = [...poi.pos];
      const d = [poi.look[0] - poi.pos[0], poi.look[1] - poi.pos[1], poi.look[2] - poi.pos[2]];
      const l = Math.hypot(d[0], d[1], d[2]) || 1;
      forward = [d[0] / l, d[1] / l, d[2] / l];
      state.set('userScale', poi.scale);
      state.set('effectiveScale', poi.scale);
      if (poi.layers) for (const [k, v] of Object.entries(poi.layers)) state.setLayer(k as never, !!v);
      if (poi.xray !== undefined) state.set('xray', poi.xray);
      ui.setFade(0);
      ui.toast(poi.name);
    }, 200);
  },
  back: () => { log('back'); ui.toast('Назад'); },
  canGoBack: () => true,
  mainMenu: () => log('mainMenu'),
  setQuality: (id) => { state.set('quality', QUALITY.find((x) => x.id === id)!); ui.toast(`Детализация: ${state.quality.name}`); },
  setLayer: (l, on) => state.setLayer(l, on),
  setXray: (on) => state.set('xray', on),
  setCollision: (on) => state.set('collision', on),
  setAutoScale: (on) => state.set('autoScale', on),
  setHeadlamp: (on) => state.set('headlamp', on),
  setNarration: (on) => state.set('narration', on),
  narrationAvailable: () => typeof speechSynthesis !== 'undefined',
  resume: () => { log('resume'); state.set('flying', true); },
  // tours / bookmarks are not simulated in the UI playground
  getTours: () => [],
  warmTours: () => {},
  startTour: (id) => log('startTour', id),
  stopTour: () => log('stopTour'),
  pauseTour: () => log('pauseTour'),
  nextStop: () => log('nextStop'),
  setTourSpeed: (k) => log('setTourSpeed', k),
  setTourVoice: (on) => log('setTourVoice', on),
  activeTourId: () => null,
  getBookmarks: () => [],
  saveBookmark: () => null,
  goBookmark: (b) => log('goBookmark', b.id),
  renameBookmark: () => {},
  deleteBookmark: () => {},
  viewLink: () => location.href,
  // quizzes / narration are not simulated either
  quizTopics: () => [],
  quizPreparing: () => false,
  quizPrepare: () => {},
  quizRoundSize: () => null,
  startQuiz: (t, m) => log('startQuiz', t, m),
  quizRunning: () => null,
  quizChoose: (i) => log('quizChoose', i),
  quizHint: () => {},
  quizShow: () => {},
  quizSkip: () => {},
  quizNext: () => {},
  quizReturn: () => {},
  quizStop: () => {},
  quizGo: () => {},
  cardShown: () => {},
};

const ui = new UI(uiRoot, state, anatomy, actions);
(window as unknown as Record<string, unknown>).ui = ui;
(window as unknown as Record<string, unknown>).hvState = state;

const regions: Record<string, Region> = {
  outside: { lid: 1, label: LABELS[0], where: 'outside' },
  lumen: { lid: 2, label: LABELS[1], where: 'lumen' },
  trachea: { lid: 3, label: LABELS[2], where: 'lumen' },
  cavity: { lid: 4, label: LABELS[3], where: 'cavity' },
  solid: { lid: 5, label: LABELS[4], where: 'solid', layer: 'skeleton' },
  none: { lid: 0, label: null, where: 'outside' },
};
const r = q.get('region');
if (r && regions[r]) {
  state.set('region', regions[r]);
  if (r === 'lumen') { pos = [0.008, 1.61, 0.07]; forward = [0, -0.2, -0.98]; state.set('userScale', 0.01); state.set('effectiveScale', 0.0021); }
  if (r === 'cavity') { pos = [-0.02, 1.12, 0.06]; state.set('effectiveScale', 0.004); state.set('userScale', 0.004); }
} else {
  state.set('region', regions.outside);
}
// «в прицеле»: the HUD names the structure under the crosshair (outside / cavity only)
if (q.get('aim')) state.set('aim', { lid: 4, label: LABELS[3], layer: 'organs', dist: 0.05 });
if (q.get('flying')) state.set('flying', true);
document.addEventListener('keydown', (e) => {
  // minimal stand-ins for App hotkeys
  if ((e.target as HTMLElement)?.tagName === 'INPUT') return;
  if (e.code === 'KeyT' || e.code === 'Tab') { e.preventDefault(); state.set('flying', false); ui.toggleTeleport(); }
  if (e.code === 'KeyI') ui.toggleInfo();
  if (e.code === 'KeyO') { state.set('flying', false); ui.toggleSettings(); }
  if (e.code === 'KeyH') { state.set('flying', false); ui.toggleHelp(); }
  if (e.code === 'KeyX') { state.set('xray', !state.xray); ui.toast(state.xray ? 'Рентген: вкл' : 'Рентген: выкл'); }
});
scene.addEventListener('click', () => { if (!ui.modalOpen) state.set('flying', true); });

// loading sequence
ui.setLoading(0.1, 'Построение анатомии…');
if (!q.get('loading')) {
  setTimeout(() => ui.setLoading(0.6, 'Построение сетки…'), 250);
  setTimeout(() => ui.setLoading(1), 600);
}

const open = q.get('open');
if (open) {
  setTimeout(() => {
    if (open === 'teleport') ui.toggleTeleport();
    if (open === 'settings') ui.toggleSettings();
    if (open === 'help') ui.toggleHelp();
    if (open === 'info') ui.toggleInfo();
  }, 700);
}

// fake 10 Hz telemetry
let t = 0;
setInterval(() => {
  t += 0.1;
  const fly = state.flying;
  if (fly) {
    const sp = state.effectiveScale * 4;
    pos = [pos[0] + forward[0] * sp * 0.1, pos[1] + forward[1] * sp * 0.1, pos[2] + forward[2] * sp * 0.1];
    state.set('speed', sp);
  } else {
    state.set('speed', 0);
  }
  ui.update({
    fps: 58 + Math.sin(t) * 3,
    position: pos,
    forward,
    lod: { nodes: 412, meshes: 287, pending: Math.max(0, Math.round(Math.sin(t * 0.7) * 6)), triangles: 1_240_000 },
  });
}, 100);
