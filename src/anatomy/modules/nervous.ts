/**
 * Anatomy module: Нервная система (nervous layer).
 * Parts are authored in ./nervous/*:
 *   brain.ts       hemispheres with named gyri and sulci (lobe labels as fallback), corpus callosum and
 *                  midline, cerebellum, brainstem, optic pathway, pituitary, olfactory bulbs
 *   pia.ts         arteries and veins on the convexity of the hemispheres (vessels layer)
 *   ventricles.ts  ventricular system as a flyable lumen ('csf') + routes through it
 *   cord.ts        spinal cord, conus, cauda equina, filum terminale, spinal nerve roots, sympathetic trunks
 *   nerves.ts      brachial & lumbosacral plexuses, limb nerves, vagus and intercostal nerves
 *   labels.ts      Russian educational labels
 */
import type { AnatomyModule, ModuleOutput } from '../types';
import { brain, BRAIN_TISSUES } from './nervous/brain';
import { apertureLumen, ventricleLumen, ventriclePaths } from './nervous/ventricles';
import { nervousLabels } from './nervous/labels';
import { nervousPois } from './nervous/pois';
import { pialVessels } from './nervous/pia';
import { spinalCord } from './nervous/cord';
import { peripheralNerves } from './nervous/nerves';

export const nervousModule: AnatomyModule = {
  id: 'nervous',
  name: 'Нервная система',
  build(): ModuleOutput {
    return {
      solids: [
        { layer: 'nervous', node: brain() },
        { layer: 'nervous', node: spinalCord() },
        { layer: 'nervous', node: peripheralNerves() },
        { layer: 'vessels', node: pialVessels(false) },
        { layer: 'vessels', node: pialVessels(true) },
      ],
      lumens: [ventricleLumen(), apertureLumen()],
      labels: nervousLabels(),
      tissues: BRAIN_TISSUES,
      pois: nervousPois(),
      paths: ventriclePaths(),
    };
  },
};
