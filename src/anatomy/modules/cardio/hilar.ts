/**
 * Shared export for neighbouring modules (respiratory): the current centrelines of the pulmonary
 * arteries and veins (lumen radius per sample + wall thickness), so a generated bronchial tree can
 * keep out of them without copying coordinates. Always in sync with cardio/vessels.ts.
 */
import type { V3 } from '../../../sdf/types';
import { buildVessels } from './vessels';
import { vesselSamples } from './geom';

export interface HilarVessel { id: string; pts: V3[]; r: number[]; wall: number }

let cache: HilarVessel[] | null = null;

/** Pulmonary trunk, pulmonary arteries with lobar branches and the four pulmonary veins. */
export function pulmonaryVessels(): HilarVessel[] {
  if (cache) return cache;
  cache = buildVessels().vessels
    .filter((v) => v.sys === 'pulm_art' || v.sys === 'pulm_veins')
    .map((v) => {
      const s = vesselSamples(v);
      return { id: v.id, pts: s.p, r: s.r, wall: v.sys === 'pulm_art' ? 0.0015 : 0.0011 };
    });
  return cache;
}
