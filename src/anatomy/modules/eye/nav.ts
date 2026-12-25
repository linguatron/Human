/** Teleport points and guided paths for the eye (left side). */
import type { Poi, PathDef } from '../../types';
import { G, P, onGlobe, fundusDir, FUNDUS, irisFrontZ } from './geom';
import { DISC_DIR, FOVEA_DIR } from './globe';

export function eyeNavigation(): { pois: Poi[]; paths: PathDef[] } {
  const disc = onGlobe(DISC_DIR, G.Ri);
  const fovea = onGlobe(FOVEA_DIR, G.Ri);
  // a point on the macula between the fovea and the optic disc (papillomacular bundle, no vessels)
  const macula = fundusDir(FUNDUS.fovea[0] - 8.5, FUNDUS.fovea[1] - 0.5);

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
      pos: P(10.4, 0.6, 44), look: P(3, 0.9, 16.8), scale: 0.002,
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
      // 0.28 mm above the macula, looking ≈ 35° down onto it and upwards: the wall lies like a floor
      // (the view's up is world up), the nerve fibres cross the view towards the disc (to the left),
      // the photoreceptors stand between them at the wall
      pos: onGlobe(macula, G.Ri - 0.28),
      look: onGlobe(fundusDir(FUNDUS.fovea[0] - 8.5, FUNDUS.fovea[1] + 1.6), G.Ri),
      scale: 0.00012,
      desc: 'В 0,3 мм от сетчатки, на жёлтом пятне между центральной ямкой и диском зрительного нерва. Сверху — пучки нервных волокон, идущих к диску, под ними нервные клетки, а глубже всего, у пигментного слоя, — палочки и колбочки: свет проходит сквозь всю толщу сетчатки, прежде чем дойти до них.',
    },
    // ── tour «Глаз: путь луча света» (src/data/tours.ts, id 'eye') ──
    {
      // ≈ 50° to the temple, a little from above: the transparent corneal dome shows at the nasal
      // edge of the iris, against the shadow under the upper eyelid
      id: 'eye_tour_outside', name: 'Глаз снаружи, с височной стороны', group: 'head',
      pos: P(12.5, 3.2, 21.5), look: P(0.5, -0.3, 11.5), scale: 0.002,
      desc: 'Левый глаз в глазной щели, вид чуть сбоку: радужка с чёрным зрачком, над ними прозрачный купол роговицы, по сторонам — белая склера.',
    },
    {
      // nearly in profile from the lateral canthus: the corneal dome against the dark nasal side,
      // the clear anterior chamber between it and the iris
      id: 'eye_tour_cornea', name: 'Роговица в профиль', group: 'head',
      pos: P(11, -0.5, 14.8), look: P(-0.5, -1.2, 12.0), scale: 0.0007,
      desc: 'Роговица сбоку: прозрачный купол, выгнутый над радужкой, как часовое стекло; у края он переходит в белую склеру.',
    },
    {
      // in the upper part of the anterior chamber, looking down across it (view a hair toward the
      // cornea, so the iris stays the floor of the picture): the iris with the pupil, the chamber
      // angle where iris and cornea meet, the eyelid seen through the transparent cornea above
      id: 'eye_tour_chamber', name: 'Передняя камера: вид вдоль радужки', group: 'head',
      pos: P(0, 3.6, 11.3), look: P(0, -4.0, 11.45), scale: 0.0003,
      desc: 'Узкое пространство передней камеры: внизу радужка со зрачком, сверху прозрачная роговица, вдали — угол камеры, где они сходятся.',
    },
    {
      // anterior vitreous below the axis, looking forward at the back of the lens: its posterior
      // surface and equator inside the closed ring of ciliary processes, the zonule fibres at the top
      // (above the caption)
      id: 'eye_tour_lens', name: 'Хрусталик сзади', group: 'head',
      pos: P(0, -3.5, 1.0), look: P(0, -1.0, 7.8), scale: 0.0015,
      desc: 'Хрусталик со стороны стекловидного тела: прозрачная линза в венце ресничных отростков, к её краю-экватору тянутся волокна ресничного пояска; сквозь линзу видна радужка со зрачком.',
    },
  ];
  void disc; void fovea;
  return { pois, paths };
}
