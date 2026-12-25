/**
 * Anatomy module: Дыхательная система (respiratory system).
 * OWNER: respiratory (docs/ARCHITECTURE.md §6).
 *
 * Airway lumen: nostrils → nasal vestibule → nasal cavity (septum, 3 conchae per side) → choanae →
 * nasopharynx (Eustachian tube openings) → oropharynx (fauces, soft palate, tonsils) →
 * laryngopharynx (piriform recesses, entrance of the oesophagus) → larynx (epiglottis, vestibular
 * and vocal folds) → trachea (rings) → carina → main / lobar / segmental bronchi → volume-filling
 * bronchial tree (≥ 8 generations) ending in alveolar sacs.
 * Solids: laryngeal + tracheal cartilages (skeleton), lungs (5 lobes), diaphragm, thyroid (organs).
 *
 * Sub-files live in ./respiratory/.
 */
import type { AnatomyModule, ModuleOutput, PathDef, Poi } from '../types';
import type { SdfNode, V3 } from '../../sdf/types';
import * as S from '../../sdf/build';
import { HEAD, AIRWAY } from '../landmarks';
import { noseLumen, conchaeBones, NOSE } from './respiratory/nose';
import { pharynxLumen, softPalateFill } from './respiratory/pharynx';
import { larynxLumen, larynxCartilages, foldFill } from './respiratory/larynx';
import { tracheaLumen, trachealCartilages, thyroidGland, TRACHEA, TRACHEA_DIR } from './respiratory/trachea';
import { lungLobes, diaphragm } from './respiratory/thorax';
import { buildTree, branchNode, routeTo, sacCentre, type Branch } from './respiratory/bronchi';
import { RESP_LABELS, RESP_TISSUES } from './respiratory/labels';
import { frontalSinusLumen, frontalSinusPaths, frontalSinusPois, FRONTAL_SINUS_LABELS } from './respiratory/frontalSinus';
import { add, mul, sub, dot, norm, at } from './respiratory/util';

/** Pick the child leading to the deepest terminal (ties → more tips). */
function deepest(kids: Branch[]): Branch {
  const depth = (b: Branch): number => (b.kids.length ? 1 + Math.max(...b.kids.map(depth)) : 0);
  let best = kids[0], bd = -1;
  for (const k of kids) {
    const d = depth(k);
    if (d > bd || (d === bd && k.tips > best.tips)) { best = k; bd = d; }
  }
  return best;
}

/** Centreline points of the upper airway (left nostril → subglottis). */
function upperAirwayPath(): V3[] {
  const N = HEAD.nostrilL;
  return [
    NOSE.startL,
    N,
    add(N, mul(NOSE.inward, 0.007)),
    [NOSE.valve[0], NOSE.valve[1] - 0.0015, 0.0950], // internal nasal valve
    [0.0068, NOSE.floorY + 0.0040, 0.0890], // front of the cavity (atrium)
    [0.0075, NOSE.floorY + 0.0030, 0.0790], // inferior meatus (nasal floor = level of the alar base)
    [0.0075, NOSE.floorY + 0.0030, 0.0420],
    [0.0068, NOSE.floorY + 0.0050, 0.0310], // choana (oval, nose.ts CHOANA)
    [0.0040, 1.5900, 0.0180],          // nasopharynx
    [0.0, 1.5800, 0.0040],
    [0.0, 1.5650, 0.0010],             // pharyngeal isthmus behind the soft palate
    [0.0, 1.5450, 0.0050],             // oropharynx
    [0.0, 1.5250, 0.0060],             // laryngopharynx behind the epiglottis
    [0.0, 1.5140, 0.0110],
    [0.0, 1.5085, 0.0175],             // laryngeal inlet
    [0.0, 1.5000, 0.0255],             // vestibule
    [0.0, 1.4925, 0.0250],             // between the vestibular folds
    [0.0, AIRWAY.vocalFoldsY - 0.0005, 0.0230], // rima glottidis
    [0.0, 1.4760, 0.0265],             // infraglottic cavity
  ];
}

/** What lies under the mucosa in another layer (the bone of the nose, the windpipe) keeps this far behind it: on one surface it came through in patches (m). */
const LINING_GAP = 0.0003;

/**
 * The trachea and the main bronchi as an organ of their own: with the skin hidden, the wall of the airway (body
 * layer) is hidden with it and the cartilages stood in the neck as loose arcs. A tube inside that wall:
 * 0.3 mm behind the mucosa (and lined like it: where coarse meshes of the two cross, nothing shows), 0.1 mm
 * short of the outer face (thinner, its lining came through in dots). Its upper end is cut square inside the
 * cricoid: the wider lumen of the larynx wore it to a ragged edge there.
 */
function windpipe(right: Branch, left: Branch): SdfNode {
  const stem = (b: Branch) => branchNode({ ...b, kids: [], terminal: false });
  const lumen = () => S.smooth(0.0018, tracheaLumen(), stem(right), stem(left));
  const top = S.plane(mul(TRACHEA_DIR, -1), -(dot(TRACHEA.top, TRACHEA_DIR) + 0.002), { t: 'airway_wall', l: 'resp_trachea' });
  return S.inter(S.subtract(S.tag(S.offset(lumen(), 0.0019), 'airway_wall'), S.tag(S.offset(lumen(), LINING_GAP), 'airway_mucosa')), top);
}

export const respiratoryModule: AnatomyModule = {
  id: 'respiratory',
  name: 'Дыхательная система',
  build(): ModuleOutput {
    const tree = buildTree();
    const lower = S.smooth(0.0018, tracheaLumen(), branchNode(tree.right), branchNode(tree.left));
    const nose = noseLumen();
    const airway = S.smooth(0.003, nose, pharynxLumen(), larynxLumen(), lower);
    // the bare skull shows bone in the nasal cavity, not the lining
    const boneNode = S.smooth(0.003, S.tag(S.offset(nose, LINING_GAP), 'bone'), pharynxLumen(), larynxLumen(), lower);

    const lobes = lungLobes();

    // ── routes through the bronchial tree ──
    const routeR = routeTo(tree.right, (kids) => {
      // right main → intermedius → lower lobe → deepest
      const bi = kids.find((k) => k.label === 'resp_bronchus_intermedius');
      if (bi) return bi;
      const rl = kids.find((k) => k.lobe === 'rl' && k.label === 'resp_bronchus_lobar');
      return rl ?? deepest(kids);
    });
    const routeL = routeTo(tree.left, (kids) => kids.find((k) => k.lobe === 'lu' && k.label === 'resp_bronchus_lobar') ?? deepest(kids));
    const treePts = (route: Branch[]): V3[] => {
      const pts: V3[] = [];
      for (const b of route) pts.push(b.a);
      const tip = route[route.length - 1];
      pts.push(tip.b, sacCentre(tip));
      return pts;
    };
    const tracheaPts: V3[] = [TRACHEA.top, at(TRACHEA.top, TRACHEA.end, 0.5), TRACHEA.end];

    const paths: PathDef[] = [
      {
        id: 'resp_nose_to_alveoli',
        name: 'Ноздря → носовая полость → глотка → гортань → трахея → правый нижнедолевой бронх → альвеолы',
        points: [...upperAirwayPath(), ...tracheaPts, ...treePts(routeR)],
        clearance: 0.0008,
      },
      {
        id: 'resp_trachea_to_left_upper',
        name: 'Трахея → левый главный бронх → верхнедолевой бронх → альвеолы',
        points: [...tracheaPts, ...treePts(routeL)],
        clearance: 0.0008,
      },
    ];

    // ── teleport points ──
    const termR = routeR[routeR.length - 1];
    const tDir = norm(sub(termR.b, termR.a));
    const pois: Poi[] = [
      {
        id: 'nose_entry', name: 'Вход в нос (левая ноздря)', group: 'respiratory',
        // level with the naris, 17 mm in front of it, looking ≈ 20° up into it: W (a level flight)
        // enters the naris, glides up the back wall of the vestibule over the nasal sill and on through
        // the inferior meatus above the lower floor of the cavity (nose.ts floorDip) to the nasopharynx.
        // (Looking down at that wall instead, W zooms into it: FlightModel gliding rule.)
        pos: [HEAD.nostrilL[0], HEAD.nostrilL[1] + 0.0006, HEAD.nostrilL[2] + 0.0170],
        look: [HEAD.nostrilL[0] - 0.0002, HEAD.nostrilL[1] + 0.0086, HEAD.nostrilL[2] - 0.0055], scale: 0.002,
        desc: 'Перед левой ноздрёй, на её уровне. Смотрите в ноздрю и летите вперёд (W): через преддверие носа и порог носа — в носовую полость и дальше над её дном, под нижней носовой раковиной, к хоанам и носоглотке.',
      },
      {
        id: 'resp_nasal_cavity', name: 'Носовая полость', group: 'respiratory',
        // in the common meatus beside the septum, in front of the conchae: the middle and inferior conchae
        // with the meatuses under them on the right, the septum on the left, the choanae far ahead
        pos: [0.0050, 1.6075, 0.0905], look: [0.0095, 1.6030, 0.0400], scale: 0.0012, // ≥ ~1/4 of the free space: the headlamp scales with the observer
        desc: 'Левая половина носовой полости, вид назад, к хоанам. Слева — гладкая носовая перегородка, справа — носовые раковины и носовые ходы под ними.',
      },
      {
        id: 'resp_nasopharynx', name: 'Носоглотка', group: 'respiratory',
        pos: [-0.002, 1.5970, 0.0200], look: [0.0135, 1.6005, 0.0110], scale: 0.0012,
        desc: 'Позади хоан. Сбоку видно устье слуховой трубы, ведущей в среднее ухо; ниже — мягкое нёбо и ротоглотка.',
      },
      {
        id: 'resp_tour_oropharynx', name: 'Ротоглотка: вид на зев', group: 'respiratory',
        // on the airway path behind the soft palate, looking forward through the fauces (DIGESTIVE.fauces,
        // 4 mm lower) into the mouth: the uvula, the palatine tonsils, the tongue and the teeth
        pos: [0, 1.5522, 0.0035], look: [0, 1.5530, 0.0270], scale: 0.003,
        desc: 'Ротоглотка, вид вперёд, в сторону рта: сверху свисает язычок мягкого нёба, по бокам — нёбные миндалины, за зевом — полость рта. Здесь пересекаются пути воздуха и пищи.',
      },
      {
        id: 'resp_tour_epiglottis', name: 'Надгортанник и вход в гортань', group: 'respiratory',
        // in the oropharynx near its back wall, 11 mm above the free tip of the epiglottis (larynx.ts
        // EPI_TIP ≈ [0, 1.536, 0.019]), looking down and forward past it: the free leaf in the upper
        // half with both valleculae beyond its edge (the median glossoepiglottic fold between them),
        // the laryngeal inlet below it between the aryepiglottic folds with the vocal folds deep inside,
        // the piriform recesses at the sides and the entrance of the oesophagus at the bottom
        pos: [0, 1.5470, -0.0020], look: [0, 1.5215, 0.0205], scale: 0.004,
        desc: 'Ротоглотка над гортанью, вид сверху и сзади. Вверху — свободный край надгортанника, а за ним, у корня языка, две ямки-валлекулы, разделённые срединной складкой. Ниже — вход в гортань между черпалонадгортанными складками, в его глубине видны голосовые складки; по бокам — грушевидные карманы, внизу — начало пищевода.',
      },
      {
        id: 'resp_larynx', name: 'Гортань: голосовые складки', group: 'respiratory',
        pos: [0, 1.5010, 0.0262], look: [0, AIRWAY.vocalFoldsY - 0.001, 0.0285], scale: 0.0008,
        desc: 'Преддверие гортани. Внизу — вестибулярные складки, под ними голосовые складки и голосовая щель.',
      },
      {
        id: 'trachea', name: 'Трахея', group: 'respiratory',
        pos: add(TRACHEA.top, mul(TRACHEA_DIR, 0.016)), look: AIRWAY.carina, scale: 0.0016,
        desc: 'Под гортанью. Видны хрящевые кольца; вдали — развилка трахеи на два главных бронха.',
      },
      {
        id: 'resp_carina', name: 'Бифуркация трахеи', group: 'respiratory',
        pos: add(AIRWAY.carina, mul(TRACHEA_DIR, -0.024)), look: AIRWAY.carina, scale: 0.0012,
        desc: 'Киль трахеи — гребень между устьями главных бронхов. Слева на экране — правый главный бронх: он шире и отходит круче, почти продолжая трахею; справа — более узкий левый.',
      },
      {
        id: 'resp_bronchiole', name: 'Терминальная бронхиола', group: 'respiratory',
        pos: add(termR.a, mul(tDir, 0.45 * Math.hypot(...(sub(termR.b, termR.a) as [number, number, number])))),
        look: sacCentre(termR), scale: 0.00015,
        desc: 'Конец воздухоносного дерева в нижней доле правого лёгкого. Впереди — альвеолярный мешочек, где кислород переходит в кровь.',
      },
      {
        id: 'resp_lungs', name: 'Лёгкие и сердце в грудной полости', group: 'respiratory',
        // the heart rests on the diaphragm: there is no free space under it any more, so this is an
        // overview with semi-transparent skin and hidden bones
        pos: [0.10, 1.30, 0.36], look: [-0.0075, 1.285, 0.015], scale: 0.02,
        layers: { body: true, skeleton: false }, xray: true,
        desc: 'Органы грудной полости при полупрозрачной коже (кости скрыты). Сердце лежит в средостении между лёгкими и опирается на сухожильный центр диафрагмы. Правое лёгкое косой и горизонтальной щелями разделено на три доли, левое — косой щелью на две; у сердца на переднем крае левого лёгкого — сердечная вырезка. На рёберной поверхности лёгких видны неглубокие вдавления от рёбер. Под правым куполом диафрагмы — печень.',
      },
    ];

    return {
      lumens: [{
        id: 'airway', name: 'Дыхательные пути', node: airway,
        wall: 0.002, wallLayer: 'body', wallTissue: 'airway_wall', clipToHull: true, boneNode,
      }, frontalSinusLumen()],
      solids: [
        { layer: 'skeleton', node: S.union(larynxCartilages(), trachealCartilages(), conchaeBones()) },
        // soft-tissue bodies of the soft palate and the laryngeal folds (part of the airway walls)
        { layer: 'body', node: S.union(softPalateFill(), foldFill()) },
        { layer: 'organs', node: S.union(...lobes.map((l) => l.node)) },
        { layer: 'organs', node: diaphragm() },
        { layer: 'organs', node: thyroidGland() },
        { layer: 'organs', node: windpipe(tree.right, tree.left) },
      ],
      labels: [...RESP_LABELS, ...FRONTAL_SINUS_LABELS],
      tissues: RESP_TISSUES,
      pois: [...pois, ...frontalSinusPois()],
      paths: [...paths, ...frontalSinusPaths()],
    };
  },
};
