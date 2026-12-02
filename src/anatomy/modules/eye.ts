/**
 * Anatomy module: Глаз (eyeballs, extraocular muscles, orbital optic nerves, lacrimal glands).
 *
 * Everything is built for the LEFT eye in ./eye/* (eye-local frame, see eye/geom.ts) and mirrored
 * to the right with S.mirrorX.
 *   lumens    : eye — anterior chamber, pupil, lens region, posterior chamber, vitreous with the
 *               retina / macula / optic-disc linings (organs layer, sclera wall, clipped to the hull:
 *               the front of the eye sits in the body's eyeball pocket, outside the hull)
 *   membranes : cornea, lens, zonule (glass: transparent, pass-through)
 *   solids    : organs  — sclera, iris, ciliary body, retinal vessels, extraocular muscles + trochlea,
 *                         lacrimal gland
 *               nervous — orbital part of the optic nerve (continued to the chiasm by the nervous module)
 */
import type { AnatomyModule, ModuleOutput } from '../types';
import type { SdfNode } from '../../sdf/types';
import * as S from '../../sdf/build';
import { sclera, cornea, lens, zonule, innerSolids, eyeLumen } from './eye/globe';
import { extraocularMuscles, opticNerve, lacrimalGland } from './eye/orbit';
import { EYE_LABELS, EYE_TISSUES } from './eye/labels';
import { eyeNavigation } from './eye/nav';

const both = (n: SdfNode): SdfNode => S.union(n, S.mirrorX(n));

export const eyeModule: AnatomyModule = {
  id: 'eye',
  name: 'Глаз',
  build(): ModuleOutput {
    const nav = eyeNavigation();
    return {
      lumens: [
        { id: 'eye', name: 'Глаз', node: both(eyeLumen()), wall: 0.001, wallLayer: 'organs', wallTissue: 'sclera', clipToHull: true },
      ],
      solids: [
        { layer: 'organs', node: both(S.union(sclera(), innerSolids(), extraocularMuscles(), lacrimalGland())) },
        { layer: 'nervous', node: both(opticNerve()) },
      ],
      membranes: [both(S.union(cornea(), lens(), zonule()))],
      labels: EYE_LABELS,
      tissues: EYE_TISSUES,
      pois: nav.pois,
      paths: nav.paths,
    };
  },
};
