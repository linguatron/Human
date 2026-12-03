/** Teleport points and guided paths for the eye (left side). */
import type { Poi, PathDef } from '../../types';
import type { V3 } from '../../../sdf/types';
import { E, G, P, onGlobe, fundusDir, FUNDUS, irisFrontZ } from './geom';
import { DISC_DIR, FOVEA_DIR } from './globe';

/** `look` turned toward the globe wall: direction = unit(look − pos) + t · outward unit normal at pos. */
function towardWall(pos: V3, look: V3, t: number): V3 {
  const d = [look[0] - pos[0], look[1] - pos[1], look[2] - pos[2]];
  const n = [pos[0] - E[0], pos[1] - E[1], pos[2] - E[2]];
  const dl = Math.hypot(d[0], d[1], d[2]), nl = Math.hypot(n[0], n[1], n[2]);
  const v = [d[0] / dl + (t * n[0]) / nl, d[1] / dl + (t * n[1]) / nl, d[2] / dl + (t * n[2]) / nl];
  const vl = Math.hypot(v[0], v[1], v[2]);
  return [pos[0] + (v[0] / vl) * dl, pos[1] + (v[1] / vl) * dl, pos[2] + (v[2] / vl) * dl];
}

export function eyeNavigation(): { pois: Poi[]; paths: PathDef[] } {
  const disc = onGlobe(DISC_DIR, G.Ri);
  const fovea = onGlobe(FOVEA_DIR, G.Ri);
  // a point on the macula slope, between the fovea and the upper temporal arcade (no vessels there)
  const parafovea = fundusDir(FUNDUS.fovea[0] + 3.0, FUNDUS.fovea[1] + 4.0);

  const paths: PathDef[] = [
    {
      id: 'eye_cornea_to_retina',
      name: 'Глаз: роговица → передняя камера → зрачок → хрусталик → стекловидное тело → диск зрительного нерва',
      points: [
        P(0.3, 0.6, 24), P(0, 0.3, 16), P(0, 0, G.apex - 0.2), P(0, 0, 11.6), P(0, 0, irisFrontZ(0) - 0.4),
        P(0, 0, G.lensFront - 1.5), P(0, 0, G.lensBack + 0.5), P(0, 0, 3), P(-1.0, 0.2, -4), P(-2.6, 0.3, -7.5),
      ],
      throughMembranes: true,
    },
  ];

  const pois: Poi[] = [
    {
      id: 'eye_outside', name: 'Глазное яблоко снаружи', group: 'head',
      pos: P(6, 2.5, 30), look: P(0, 0, 11.5), scale: 0.002,
      desc: 'Левый глаз вблизи: прозрачная роговица, за ней радужка с чёрным зрачком, по сторонам — белая склера в глазной щели между веками.',
    },
    {
      id: 'eye_anterior_chamber', name: 'Передняя камера глаза', group: 'head',
      pos: P(-2.8, -2.2, 11.8), look: P(0.8, 0.6, 10.3), scale: 0.0002,
      desc: 'Внутри передней камеры между роговицей и радужкой. Впереди — зрачок, сквозь который виден хрусталик; по краю камеры — угол, где оттекает водянистая влага.',
    },
    {
      id: 'eye_inside', name: 'Внутри глаза: дно глаза', group: 'head',
      pos: P(0.5, 0.6, -2.5), look: onGlobe(fundusDir(-9, 0.5), G.Ri), scale: 0.0015,
      desc: 'Стекловидное тело. Впереди — сетчатка: светлый диск зрительного нерва, от которого расходятся сосуды, и более тёмное жёлтое пятно с центральной ямкой.',
    },
    {
      id: 'eye_retina', name: 'Сетчатка вблизи', group: 'head',
      // looking along the macula slope toward the fovea, tilted toward the wall so the lamp-lit retina
      // fills most of the view (straight along it, half the frame was unlit vitreous)
      pos: onGlobe(parafovea, G.Ri - 0.15),
      look: towardWall(onGlobe(parafovea, G.Ri - 0.15), onGlobe(fundusDir(FUNDUS.fovea[0] + 1.6, FUNDUS.fovea[1] + 2.0), G.Ri), 0.5),
      scale: 0.0001,
      desc: 'В 0,15 мм от сетчатки на склоне центральной ямки жёлтого пятна. При таком масштабе видны фоторецепторы — палочки и колбочки.',
    },
  ];
  void disc; void fovea;
  return { pois, paths };
}
