/**
 * Anatomy module: Ухо (outer, middle and inner ear, both sides).
 *
 * Everything is built for the LEFT ear (+X) in ./ear/* and mirrored to the right with S.mirrorX.
 *   hull      : auricle (skin)
 *   lumens    : ear_outer  — external acoustic canal (body layer, skin wall, clipped to the hull)
 *               ear_middle — tympanic cavity + attic/antrum + bony auditory tube (bone wall)
 *               ear_eustachian — cartilaginous auditory tube → nasopharynx (cartilage wall)
 *               ear_inner  — bony labyrinth: vestibule, semicircular canals, cochlea (bone wall)
 *   membranes : eardrum, round-window membrane, basilar + vestibular (Reissner's) membranes
 *   solids    : ossicles (skeleton), vestibulocochlear/facial nerves + chorda tympani (nervous)
 */
import type { AnatomyModule, ModuleOutput } from '../types';
import type { SdfNode } from '../../sdf/types';
import * as S from '../../sdf/build';
import { buildAuricle } from './ear/auricle';
import { canalLumen, eardrum } from './ear/outer';
import { OSSICLE, middleEarLumen, eustachianCartLumen, middleEarSolids, cavityInclusions, footplate } from './ear/middle';
import { labyrinth, nerves, roundWindowMembrane, cochlearMembranes, COCH_WALL, CORTI } from './ear/inner';
import { EAR_LABELS } from './ear/labels';
import { earNavigation } from './ear/nav';

const both = (n: SdfNode): SdfNode => S.union(n, S.mirrorX(n));

/**
 * The external canal is carved this much wider from the bone it passes through than from its skin wall
 * (LumenSystem.solidNode): the bone lies behind the skin, not on the same surface (m).
 */
export const CANAL_BONE_INSET = 0.0003;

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
        {
          id: 'ear_outer', name: 'Наружный слуховой проход', node: both(S.subtract(canalLumen(), cavityInclusions())),
          solidNode: both(S.subtract(S.offset(canalLumen(), CANAL_BONE_INSET), cavityInclusions())),
          wall: 0.002, wallLayer: 'body', wallTissue: 'skin', clipToHull: true,
        },
        { id: 'ear_middle', name: 'Среднее ухо', node: both(middleEarLumen()), wall: 0.0015, wallLayer: 'skeleton', wallTissue: 'bone' },
        { id: 'ear_eustachian', name: 'Слуховая труба', node: both(eustachianCartLumen()), wall: 0.0015, wallLayer: 'skeleton', wallTissue: 'cartilage' },
        // the oval-window channel reaches past the stapes footplate: keep the footplate (it closes the window)
        { id: 'ear_inner', name: 'Внутреннее ухо', node: both(S.subtract(labyrinth().lumen, footplate())), wall: 0.001, wallLayer: 'skeleton', wallTissue: 'bone' },
      ],
      solids: [
        { layer: 'skeleton', node: both(solids.skeleton) },
        { layer: 'nervous', node: both(S.union(nerves(), solids.nervous)) },
      ],
      membranes: [both(eardrum()), both(roundWindowMembrane()), both(cochlearMembranes())],
      labels: EAR_LABELS,
      tissues: [
        { key: OSSICLE, name: 'Кость', color: '#e6dabf', rough: 0.4, wet: 0.5, bump: 0.2, pattern: 0 },
        // walls of the cochlear scalae and the spiral lamina: like the labyrinth lining, without hair cells
        { key: COCH_WALL, name: 'Выстилка улиткового канала', color: '#efd6c6', rough: 0.3, wet: 0.7, bump: 0.3, pattern: 0 },
        { key: CORTI, name: 'Кортиев орган', color: '#eaa27c', rough: 0.35, wet: 0.6, bump: 0.25, pattern: 0, micro: 'hair_cells' },
      ],
      pois: nav.pois,
      paths: nav.paths,
    };
  },
};
