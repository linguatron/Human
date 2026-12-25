/** Teleport points and guided paths for the ear (left side). */
import type { Poi, PathDef } from '../../types';
import type { V3 } from '../../../sdf/types';
import { add, mul, norm, sub, catmullRom } from '../../../sdf/math';
import { EAR } from '../../landmarks';
import { DRUM, CANAL, COCH, VEST, TYMP, OSS, RW, IAM, CPA, mm, off, rel, lerp3 } from './geom';
import { AP } from './auricle';
import { HOOK, PART, canalPoint, semicircularGeometry } from './inner';
import { TUBE } from './middle';

/**
 * Point inside the cochlear canal at fraction f: in the scala tympani (the round window opens into
 * it), in the lower half of the canal below the basilar membrane, where the free space between the
 * wall, the lamina and the organ of Corti is largest (≈ 0.49 mm in the basal turn, 0.38 mm near the
 * apex); past the end of the partition it rises to the centre of the canal (helicotrema).
 */
function cochleaPathPoint(f: number): V3 {
  const r = COCH.rAt(f);
  const st = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const s = st(PART.f0, PART.f1, f);
  const h = 1 - st(PART.f1, PART.f1 + 0.05, f);
  const u = (-0.05 + 0.28 * st(0.2, 0.8, s)) * r, v = (-0.45 + 0.2 * st(0.3, 1, s)) * r;
  return canalPoint(f, u * h, v * h);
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
  // entrance of the scala tympani behind the round window, already below the level of the partition
  const intoHook = add(canalPoint(0, 0, mm(-0.25)), mul(HOOK.back, mm(0.6)));
  const spiral: V3[] = [];
  for (let i = 1; i <= 60; i++) spiral.push(cochleaPathPoint(0.01 + (0.97 * i) / 60));

  const canalPts: V3[] = [CANAL.pts[0], CANAL.pts[1], CANAL.pts[2], CANAL.pts[3], CANAL.pts[4], canalSide];

  const paths: PathDef[] = [
    {
      id: 'ear_canal_to_cochlea',
      name: 'Ухо: слуховой проход → барабанная перепонка → барабанная полость → круглое окно → улитка',
      points: [...canalPts, drumPt, cavSide, meso, promontoryFront, rwNicheOut, rwNicheIn, HOOK.rwMem, intoHook, ...spiral],
      // the scala tympani under the cochlear duct is narrower than the open canal (see cochleaPathPoint)
      clearance: 0.00035,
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
      pos: lerp3(CANAL.pts[1], CANAL.pts[2], 0.95), look: lerp3(CANAL.pts[4], DRUM.c, 0.6), scale: 0.0015,
      desc: 'Внутри слухового прохода. Впереди, в конце изогнутого канала, — барабанная перепонка. Летите вперёд, чтобы её рассмотреть.',
    },
    {
      id: 'ear_eardrum', name: 'Барабанная перепонка', group: 'head',
      pos: off(DRUM.c, [n, 3.4], [DRUM.up, -0.4]), look: lookDrum, scale: 0.001,
      desc: 'Перед барабанной перепонкой. Сквозь неё просвечивает рукоятка молоточка, втягивающая центр перепонки (пупок). Перепонку можно пересечь — за ней барабанная полость.',
    },
    {
      id: 'ear_middle', name: 'Барабанная полость и слуховые косточки', group: 'head',
      // (from the promontory: at the drum itself its bright inner face filled a third of the frame)
      pos: promontoryFront, look: rel(OSS.lenticular, 0.6, 1.0, 0.2), scale: 0.0012,
      desc: 'Среднее ухо: молоточек, наковальня и стремя передают колебания барабанной перепонки на овальное окно внутреннего уха.',
    },
    {
      id: 'ear_cochlea', name: 'Внутри улитки', group: 'head',
      pos: cochleaPathPoint(0.06), look: cochleaPathPoint(0.11), scale: 0.00015,
      desc: 'Барабанная лестница основного завитка улитки. Над ней от внутренней стенки отходит костная спиральная пластинка, её продолжает базилярная мембрана; сквозь мембрану видна полоска кортиева органа с волосковыми клетками.',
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
    {
      // tour «Слух» (look target of the tympanic-cavity stop): from the path in front of the promontory up and
      // back along the chain — stapes in the oval window niche, incudostapedial joint, malleus handle on the drum
      id: 'ear_tour_ossicles', name: 'Цепь слуховых косточек', group: 'head',
      pos: promontoryFront, look: rel(OSS.lenticular, -0.1, 1.3, 0.6), scale: 0.0012,
      desc: 'Барабанная полость: стремя стоит в овальном окне, его головка сочленяется с длинным отростком наковальни, рукоятка молоточка вплетена в барабанную перепонку. Между ними проходит барабанная струна.',
    },
    {
      // tour «Слух»: the whole vestibulocochlear nerve, from the cochlea (left: the spiral of its membranes)
      // through the meatus and across the cerebellopontine angle to its root at the lateral end of the
      // pontomedullary junction (right, under the lateral aperture of the fourth ventricle), the facial nerve
      // leaving it at the fundus up to the geniculate ganglion; the cerebellum behind. Seen from below,
      // behind and lateral to the angle (≈ 10 mm under the porus), with the bones, the skin, the muscles, the
      // vessels and the organs hidden (the skull base would hide the meatus and the cistern; the organs
      // layer would show a cervical lymph node floating in the frame). Out of the frame: the chorda tympani
      // and the descending facial nerve with its stylomastoid end (left of and behind the camera), the vagus
      // (right); the lateral aperture shows small and oblique over the root.
      id: 'ear_tour_nerve', name: 'Преддверно-улитковый нерв у внутреннего слухового прохода', group: 'head',
      pos: rel(CPA.rez8, 26.0, -19.1, 0.6), look: rel(IAM.porus, -4.0, 2.2, 1.0), scale: 0.002,
      layers: { body: false, skeleton: false, muscles: false, vessels: false, organs: false },
      desc: 'Задняя черепная ямка. Преддверно-улитковый нерв уходит во внутренний слуховой проход височной кости — к улитке и преддверию.',
    },
  ];
  void sub; void norm; void EAR;
  return { pois, paths };
}
