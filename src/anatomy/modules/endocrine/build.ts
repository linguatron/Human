/**
 * Anatomy module: Эндокринные железы (endocrine glands).
 * Builds the four parathyroid glands (on the back of the thyroid lobes, ./placed.ts baked by
 * ../lymphatic/gen.ts stage 'para') and the teleport points that present the glands of internal
 * secretion as one set; the other glands belong to the modules that build them (see ./labels.ts).
 */
import * as S from '../../../sdf/build';
import { frame } from '../../../sdf/math';
import type { V3 } from '../../../sdf/types';
import type { AnatomyModule, ModuleOutput, TissueDef } from '../../types';
import { PATTERNS } from '../../tissues';
import { ENDOCRINE_LABELS } from './labels';
import { ENDOCRINE_POIS } from './pois';
import { PARATHYROIDS } from './placed';

export const ENDOCRINE_TISSUES: TissueDef[] = [
  { key: 'parathyroid', name: 'Околощитовидная железа', color: '#c98a48', rough: 0.4, wet: 0.6, bump: 0.45, pattern: PATTERNS.glandular },
];

const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export function buildEndocrine(): ModuleOutput {
  const glands = PARATHYROIDS.map((g) => S.ellipsoid(g.c, g.r, { m: frame(g.a, g.b, cross(g.a, g.b)), t: 'parathyroid', l: 'endo_parathyroid' }));
  return {
    // attached to the thyroid capsule, ≥ 1.5 mm from every lumen (carved by them like every organ: see
    // ../lymphatic/build.ts on SolidPart.outsideLumens)
    solids: glands.length ? [{ layer: 'organs', node: S.union(...glands) }] : [],
    labels: ENDOCRINE_LABELS,
    tissues: ENDOCRINE_TISSUES,
    pois: ENDOCRINE_POIS,
  };
}

export const endocrineModule: AnatomyModule = {
  id: 'endocrine',
  name: 'Эндокринные железы',
  build: buildEndocrine,
};
