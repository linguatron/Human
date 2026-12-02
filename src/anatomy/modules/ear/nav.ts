/** Teleport points and guided paths for the ear (left side). */
import type { Poi, PathDef } from '../../types';
import type { V3 } from '../../../sdf/types';
import { add, mul, norm, sub, catmullRom } from '../../../sdf/math';
import { EAR } from '../../landmarks';
import { DRUM, CANAL, COCH, VEST, TYMP, OSS, RW, mm, off, rel, lerp3 } from './geom';
import { AP } from './auricle';
import { HOOK, semicircularGeometry } from './inner';
import { TUBE } from './middle';

/** Point inside the cochlear canal at fraction f, shifted 0.2·r towards the outer wall (clear of the spiral lamina). */
function cochleaPathPoint(f: number): V3 {
  const k = f > 0.86 ? 0 : f > 0.6 ? 0.2 * (0.86 - f) / 0.26 : 0.2;
  return add(COCH.at(f), mul(COCH.radial(f), COCH.rAt(f) * k));
}

export function earNavigation(): { pois: Poi[]; paths: PathDef[] } {
  const { n } = DRUM;
  // canal → eardrum (lower half, below the umbo, clear of the malleus handle)
  const drumPt = DRUM.surf(2.0, -1.5); // antero-inferior quadrant (the otoscopic 'light reflex' area)
  const canalSide = off(drumPt, [n, 1.3], [DRUM.ant, -0.6], [DRUM.up, 0.5]);
  const cavSide = off(drumPt, [n, -1.4], [DRUM.up, -0.3], [DRUM.ant, 0.6]);
  const meso = rel(TYMP.meso, -0.2, -2.0, 1.6);
  const promontoryFront = rel(TYMP.meso, -1.0, -2.0, 0.6);
  const rwNicheOut = add(HOOK.rwMem, mul(RW.dir, mm(2.2)));
  const rwNicheIn = add(HOOK.rwMem, mul(RW.dir, mm(0.9)));
  const intoHook = add(HOOK.start, mul(HOOK.back, mm(0.6)));
  const spiral: V3[] = [];
  for (let i = 1; i <= 60; i++) spiral.push(cochleaPathPoint(0.01 + (0.97 * i) / 60));

  const canalPts: V3[] = [CANAL.pts[0], CANAL.pts[1], CANAL.pts[2], CANAL.pts[3], CANAL.pts[4], canalSide];

  const paths: PathDef[] = [
    {
      id: 'ear_canal_to_cochlea',
      name: 'Ухо: слуховой проход → барабанная перепонка → барабанная полость → круглое окно → улитка',
      points: [...canalPts, drumPt, cavSide, meso, promontoryFront, rwNicheOut, rwNicheIn, HOOK.rwMem, intoHook, ...spiral],
      clearance: 0.0005,
      throughMembranes: true,
    },
    {
      id: 'ear_canal_flyable',
      name: 'Ухо: широкий маршрут через слуховой проход к барабанной перепонке (радиус ≥ 1,2 мм)',
      points: [...catmullRom(canalPts, 3), drumPt, cavSide],
      clearance: 0.0012,
      throughMembranes: true,
    },
    {
      id: 'ear_middle_flyable',
      name: 'Барабанная полость: от перепонки к мысу (радиус ≥ 1,5 мм)',
      points: [cavSide, meso, promontoryFront],
      clearance: 0.0015,
    },
    {
      id: 'ear_eustachian',
      name: 'Слуховая труба: барабанная полость → носоглотка',
      points: [meso, rel(TYMP.meso, -0.4, -0.8, 2.6), TYMP.proto, ...TUBE.bony.slice(2), TUBE.isthmus, ...TUBE.cart.slice(1, 4)],
      clearance: 0.0008,
    },
  ];

  // vestibule → lateral semicircular canal loop → vestibule
  const scc = semicircularGeometry();
  const loop = catmullRom(scc.l.pts, 3);
  paths.push({
    id: 'ear_lateral_canal',
    name: 'Преддверие → латеральный полукружный канал',
    points: [VEST.c, ...loop.slice(1, loop.length - 2)],
    clearance: 0.0004,
  });

  const lookDrum = DRUM.umbo;
  const pois: Poi[] = [
    {
      id: 'ear_outside', name: 'Ушная раковина', group: 'head',
      pos: AP(5, 1, 52), look: AP(-1, 1, 1), scale: 0.006,
      desc: 'Ушная раковина крупным планом: завиток, противозавиток, козелок, мочка и чаша раковины, в глубине которой начинается слуховой проход.',
    },
    {
      id: 'ear_canal', name: 'Наружный слуховой проход', group: 'head',
      pos: lerp3(CANAL.pts[1], CANAL.pts[2], 0.4), look: lerp3(CANAL.pts[4], DRUM.c, 0.6), scale: 0.0015,
      desc: 'Внутри слухового прохода. Впереди, в конце изогнутого канала, — барабанная перепонка. Летите вперёд, чтобы её рассмотреть.',
    },
    {
      id: 'ear_eardrum', name: 'Барабанная перепонка', group: 'head',
      pos: off(DRUM.c, [n, 3.4], [DRUM.up, -0.4]), look: lookDrum, scale: 0.0006,
      desc: 'Перед барабанной перепонкой. Сквозь неё просвечивает рукоятка молоточка, втягивающая центр перепонки (пупок). Перепонку можно пересечь — за ней барабанная полость.',
    },
    {
      id: 'ear_middle', name: 'Барабанная полость и слуховые косточки', group: 'head',
      pos: rel(TYMP.meso, 0.4, -2.6, 2.6), look: lerp3(OSS.lenticular, OSS.incBody, 0.35), scale: 0.0004,
      desc: 'Среднее ухо: молоточек, наковальня и стремя передают колебания барабанной перепонки на овальное окно внутреннего уха.',
    },
    {
      id: 'ear_cochlea', name: 'Внутри улитки', group: 'head',
      pos: cochleaPathPoint(0.06), look: cochleaPathPoint(0.11), scale: 0.00015,
      desc: 'Основной завиток улитки. Вдоль внутренней стенки тянется спиральная пластинка с базилярной мембраной — на ней сидят волосковые клетки кортиева органа.',
    },
    {
      id: 'ear_semicircular', name: 'Преддверие и полукружные каналы', group: 'head',
      pos: add(VEST.c, [mm(0.2), mm(0.4), mm(0.3)]), look: scc.l.pts[2], scale: 0.00015,
      desc: 'Преддверие внутреннего уха. Отсюда начинаются три полукружных канала с ампулами — органы чувства вращения.',
    },
    {
      id: 'ear_eustachian', name: 'Слуховая труба', group: 'head',
      pos: TUBE.bony[2], look: TUBE.bony[4], scale: 0.0003,
      desc: 'Слуховая (евстахиева) труба соединяет барабанную полость с носоглоткой и выравнивает давление по обе стороны перепонки.',
    },
  ];
  void sub; void norm; void EAR;
  return { pois, paths };
}
