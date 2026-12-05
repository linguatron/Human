/**
 * Anatomy module: Мышцы (layer 'muscles').
 * Parts are authored in ./muscles/*:
 *   util.ts      shared helpers: limb frames and sectors, spindles, tendons, flesh() assembly
 *   skin.ts      skin regions the muscles are clipped with (INSET under the skin)
 *   channels.ts  neurovascular corridors kept free (limb vessels and nerves, intercostal nerves)
 *   trunk.ts     muscles of the chest, abdomen and back
 *   upperLimb.ts shoulder, arm, forearm and hand (left, mirrored here)
 *   lowerLimb.ts hip, thigh, leg and foot (left, mirrored here)
 *   headneck.ts  muscles of the head and neck (separate owner: headNeckMuscles())
 *   labels.ts, pois.ts
 * The muscles lie between the skin and the bones: the outer surface follows the skin INSET (5.5 mm)
 * under its outer surface; the body cavity and its organs are left free. See docs/ARCHITECTURE.md §3.
 */
import type { AnatomyModule, ModuleOutput, SolidPart } from '../types';
import type { SdfNode } from '../../sdf/types';
import * as S from '../../sdf/build';
import { skinRegions } from './muscles/skin';
import { corridors } from './muscles/channels';
import { nodeBox, sharedClips } from './muscles/util';
import { upperLimbL } from './muscles/upperLimb';
import { lowerLimbL } from './muscles/lowerLimb';
import { trunkL, midlineTrunk } from './muscles/trunk';
import { MUSCLE_LABELS, MUSCLE_TISSUES } from './muscles/labels';
import { MUSCLE_POIS } from './muscles/pois';
import { headNeckMuscles } from './muscles/headneck';

/**
 * Front half of the abdominal cavity (left side): the groups whose box meets it (the anterolateral
 * abdominal wall) lie within millimetres of the loops of the gut and are carved by the lumens.
 */
const ABDOMEN_PELVIS = [0, 0.97, 0.035, 0.135, 1.20, 0.105];

function boxesMeet(a: number[], b: number[]): boolean {
  for (let i = 0; i < 3; i++) if (a[i] > b[i + 3] || b[i] > a[i + 3]) return false;
  return true;
}

export const musclesModule: AnatomyModule = {
  id: 'muscles',
  name: 'Мышцы',
  build(): ModuleOutput {
    const sk = skinRegions();
    const cor = corridors();
    const left = [
      ...trunkL(sk, cor),
      ...upperLimbL(sk, cor.arm, cor.chest),
      ...lowerLimbL(sk, cor.leg),
    ];
    const hn = headNeckMuscles();
    // The limb, back and chest muscles keep CLEARANCE from every lumen (corridors.ts, keepouts.ts; checked
    // by tools/validate.ts and the fit checks), so the registry does not carve the lumens from them,
    // which spares their meshing the evaluation of the blood vessels along the limbs. The anterolateral
    // abdominal wall lies within millimetres of the loops of the gut: the lumens are carved from it.
    const near: SdfNode[] = [], free: SdfNode[] = [];
    for (const n of left) {
      const b = nodeBox(n);
      (!b || boxesMeet(b, ABDOMEN_PELVIS) ? near : free).push(n);
    }
    // (the groups that share a skin clip are clipped once: util.ts sharedClips())
    const solids: SolidPart[] = [
      { layer: 'muscles', node: sharedClips(free, true), outsideLumens: true },
      { layer: 'muscles', node: sharedClips(near, true) },
      { layer: 'muscles', node: sharedClips(midlineTrunk(sk), false) },
      ...hn.solids.map((node) => ({ layer: 'muscles' as const, node })),
    ];
    return {
      solids,
      labels: [...MUSCLE_LABELS, ...hn.labels],
      pois: [...MUSCLE_POIS, ...hn.pois],
      paths: [...(hn.paths ?? [])],
      tissues: MUSCLE_TISSUES,
    };
  },
};
