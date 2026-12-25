/**
 * Anatomy module: Скелет (skeleton layer).
 * Parts are authored in ./skeleton/*:
 *   skull.ts    cranium, facial skeleton, mandible, hyoid (+ shared skull-base keep-outs for the brain)
 *   spine.ts    vertebrae C1–L5, discs, sacrum, coccyx
 *   thorax.ts   ribs, costal cartilages, sternum
 *   shoulder.ts clavicles, scapulae
 *   limbs.ts    arm, hand, leg and foot bones, menisci
 *   pelvis.ts   hip bones, pubic symphysis
 * See docs/ARCHITECTURE.md §3 for the module contract.
 */
import type { AnatomyModule, ModuleOutput, Poi } from '../types';
import { skull, mandible, hyoid } from './skeleton/skull';
import { spine } from './skeleton/spine';
import { thorax } from './skeleton/thorax';
import { shoulderGirdle } from './skeleton/shoulder';
import { limbs } from './skeleton/limbs';
import { pelvis } from './skeleton/pelvis';
import { skeletonLabels } from './skeleton/labels';

// (glass: the cornea and the lens would hang in the empty sockets)
const BONES_ONLY = { body: false, organs: false, vessels: false, nervous: false, glass: false } as const;

function pois(): Poi[] {
  return [
    {
      id: 'skel_full', name: 'Скелет целиком', group: 'skeleton',
      pos: [0.85, 1.25, 1.85], look: [0, 0.92, 0], scale: 0.2, layers: { ...BONES_ONLY },
      desc: 'У взрослого человека около 206 костей: осевой скелет (череп, позвоночник, грудная клетка) и скелет конечностей вместе с их поясами.',
    },
    {
      id: 'skel_skull', name: 'Череп', group: 'skeleton',
      pos: [0.148, 1.692, 0.278], look: [0, 1.638, 0.046], scale: 0.025, layers: { ...BONES_ONLY },
      desc: 'Мозговой череп защищает головной мозг, лицевой — образует глазницы, носовую полость и челюсти.',
    },
    {
      id: 'skel_skull_base', name: 'Основание черепа снизу', group: 'skeleton',
      pos: [0.10, 1.40, 0.16], look: [-0.0225, 1.589, 0.0012], scale: 0.02, layers: { ...BONES_ONLY },
      desc: 'Снизу видны большое затылочное отверстие, мыщелки, сосцевидные отростки и костное нёбо.',
    },
    {
      id: 'skel_spine', name: 'Позвоночник', group: 'skeleton',
      pos: [0.42, 1.28, -0.62], look: [-0.014, 1.18, -0.06], scale: 0.05, layers: { ...BONES_ONLY },
      desc: '24 подвижных позвонка (7 шейных, 12 грудных, 5 поясничных), крестец и копчик; изгибы позвоночника работают как пружина.',
    },
    {
      id: 'skel_ribcage', name: 'Грудная клетка', group: 'skeleton',
      pos: [0.32, 1.36, 0.72], look: [0, 1.286, 0.016], scale: 0.05, layers: { body: false },
      desc: '12 пар рёбер, грудина и грудной отдел позвоночника защищают сердце и лёгкие и участвуют в дыхании.',
    },
    {
      id: 'skel_hand', name: 'Кости кисти', group: 'skeleton',
      pos: [0.47, 0.85, 0.13], look: [0.31, 0.80, 0.0], scale: 0.012, layers: { body: false, vessels: false, nervous: false },
      desc: '27 костей: 8 костей запястья, 5 пястных и 14 фаланг.',
    },
    {
      id: 'skel_pelvis', name: 'Таз', group: 'skeleton',
      pos: [0.26, 1.06, 0.55], look: [0, 0.92, 0.0], scale: 0.035, layers: { ...BONES_ONLY },
      desc: 'Две тазовые кости и крестец образуют кольцо, которое передаёт вес туловища на ноги и защищает органы малого таза.',
    },
    {
      id: 'skel_knee', name: 'Коленный сустав', group: 'skeleton',
      pos: [0.27, 0.56, 0.24], look: [0.095, 0.49, 0.01], scale: 0.015, layers: { body: false, vessels: false, nervous: false },
      desc: 'Самый крупный сустав тела: бедренная и большеберцовая кости, надколенник спереди, а между мыщелками костей — мениски.',
    },
    {
      id: 'skel_foot', name: 'Кости стопы', group: 'skeleton',
      pos: [0.30, 0.20, 0.32], look: [0.10, 0.04, 0.03], scale: 0.015, layers: { body: false, vessels: false, nervous: false },
      desc: '26 костей стопы образуют продольный и поперечный своды.',
    },
  ];
}

export const skeletonModule: AnatomyModule = {
  id: 'skeleton',
  name: 'Скелет',
  build(): ModuleOutput {
    return {
      solids: [
        { layer: 'skeleton', node: skull() },
        { layer: 'skeleton', node: mandible() },
        { layer: 'skeleton', node: hyoid() },
        { layer: 'skeleton', node: spine() },
        { layer: 'skeleton', node: thorax() },
        { layer: 'skeleton', node: shoulderGirdle() },
        { layer: 'skeleton', node: limbs() },
        { layer: 'skeleton', node: pelvis() },
      ],
      labels: skeletonLabels(),
      pois: pois(),
    };
  },
};
