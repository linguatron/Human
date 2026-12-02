/**
 * Anatomy module: Ухо (outer, middle and inner ear, both sides).
 *
 * Everything is built for the LEFT ear (+X) in ./ear/* and mirrored to the right with S.mirrorX.
 *   hull      : auricle (skin)
 *   lumens    : ear_outer  — external acoustic canal (body layer, skin wall, clipped to the hull)
 *               ear_middle — tympanic cavity + attic/antrum + bony auditory tube (bone wall)
 *               ear_eustachian — cartilaginous auditory tube → nasopharynx (cartilage wall)
 *               ear_inner  — bony labyrinth: vestibule, semicircular canals, cochlea (bone wall)
 *   membranes : eardrum, round-window membrane
 *   solids    : ossicles (skeleton), vestibulocochlear/facial nerves + chorda tympani (nervous)
 */
import type { AnatomyModule, ModuleOutput } from '../types';
import type { SdfNode } from '../../sdf/types';
import * as S from '../../sdf/build';
import { buildAuricle } from './ear/auricle';
import { canalLumen, eardrum } from './ear/outer';
import { middleEarLumen, eustachianCartLumen, middleEarSolids, cavityInclusions } from './ear/middle';
import { labyrinth, nerves, roundWindowMembrane } from './ear/inner';
import { EAR_LABELS } from './ear/labels';
import { earNavigation } from './ear/nav';

const both = (n: SdfNode): SdfNode => S.union(n, S.mirrorX(n));

export const earModule: AnatomyModule = {
  id: 'ear',
  name: 'Ухо',
  build(): ModuleOutput {
    const auricle = buildAuricle();
    const solids = middleEarSolids();
    const nav = earNavigation();
    return {
      hull: [auricle, S.mirrorX(auricle)],
      lumens: [
        { id: 'ear_outer', name: 'Наружный слуховой проход', node: both(S.subtract(canalLumen(), cavityInclusions())), wall: 0.002, wallLayer: 'body', wallTissue: 'skin', clipToHull: true },
        { id: 'ear_middle', name: 'Среднее ухо', node: both(middleEarLumen()), wall: 0.0015, wallLayer: 'skeleton', wallTissue: 'bone' },
        { id: 'ear_eustachian', name: 'Слуховая труба', node: both(eustachianCartLumen()), wall: 0.0015, wallLayer: 'skeleton', wallTissue: 'cartilage' },
        { id: 'ear_inner', name: 'Внутреннее ухо', node: both(labyrinth().lumen), wall: 0.001, wallLayer: 'skeleton', wallTissue: 'bone' },
      ],
      solids: [
        { layer: 'skeleton', node: both(solids.skeleton) },
        { layer: 'nervous', node: both(S.union(nerves(), solids.nervous)) },
      ],
      membranes: [both(eardrum()), both(roundWindowMembrane())],
      labels: EAR_LABELS,
      pois: nav.pois,
      paths: nav.paths,
    };
  },
};
