/**
 * Muscles of mastication: masseter (baked sheet, strips.ts), temporalis (a fan on the side of the vault — a
 * band of the brain-envelope level set like the epicranius — continued by a thick anterior belly through the
 * anterior temporal fossa, deep to the zygomatic arch, to the coronoid process), lateral and medial
 * pterygoids in the infratemporal fossa (baked deep tubes; seen with the mandible and the skin hidden).
 */
import type { SdfNode, V3 } from '../../../../sdf/types';
import * as S from '../../../../sdf/build';
import { envSheet, slab, strip, tube, MUSCLE } from './util';
import { EPI0, EPI1, temporalRegion } from './face';

const T = { t: MUSCLE };

/** Coronoid process tip of the mandible (skeleton/skull.ts K) — insertion of the temporalis. */
const CORONOID: V3 = [0.0458, 1.5910, 0.0305];

function temporalisL(): SdfNode {
  const fan = envSheet(EPI0, EPI1, temporalRegion(), MUSCLE, 'mus_temporalis');
  // the thick lower part of the fan filling the temporal fossa above the arch, and the tendinous belly that passes
  // medial to the zygomatic arch onto the coronoid process
  const fossa = slab([0.0580, 1.6310, 0.0210], [0, 1, 0.15], [1, 0, 0], [0.0190, 0.0120, 0.0034], MUSCLE, 'mus_temporalis');
  const belly = S.tube([[0.0545, 1.6260, 0.0290], [0.0505, 1.6120, 0.0320], [0.0480, 1.6020, 0.0320], CORONOID],
    [0.0040, 0.0045, 0.0040, 0.0028], { ...T, l: 'mus_temporalis', smooth: 3 });
  // fibres converge from the fan on the side of the vault to the coronoid process
  return S.fiber(S.smooth(0.003, fan, fossa, belly), S.fan(CORONOID));
}

export function masticatoryMuscles(): SdfNode[] {
  return ([
    strip('masseter'),
    S.bilateral(temporalisL()),
    tube('pterygoid_lat'), tube('pterygoid_med'),
  ] as (SdfNode | null)[]).filter((n): n is SdfNode => !!n);
}
