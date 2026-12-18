/**
 * Anatomy module: body hull — skin of the whole body (head & face, neck, trunk, arms with hands,
 * legs with feet). Adult, 1.75 m, A-pose, mannequin-smooth (no nipple / genital detail).
 *
 * Sub-builders live in ./body/*. The hull is one SDF node; the registry turns it into a 4 mm skin
 * shell. Openings: palpebral fissures and the mouth slit are carved here; nostrils, ear canals and
 * the anus are carved by the respiratory / ear / digestive lumens on surfaces prepared here.
 * Self-check: `npx tsx src/anatomy/modules/body/check.ts` (landmarks, openings, internal margins, POIs);
 * cross-module skin-depth scan: `npx tsx src/anatomy/modules/body/bones.ts <region>`.
 */
import type { AnatomyModule, ModuleOutput } from '../types';
import type { SdfNode } from '../../sdf/types';
import * as S from '../../sdf/build';
import { buildHead, headCarves } from './body/head';
import { buildTrunk } from './body/torso';
import { buildArmL } from './body/arm';
import { buildLegL } from './body/leg';
import { BODY_LABELS } from './body/labels';
import { BODY_POIS } from './body/pois';
import { defaultTissue } from './body/util';

/** Build the complete hull node (exported for the self-check tool). */
export function buildBodyHull(): SdfNode {
  const arm = buildArmL();
  const leg = buildLegL();
  // arms blend into the trunk with a larger radius (axillary folds, deltoid → chest transition)
  // interior shoulder cores keep the field deep above the armpit (no thick skin wedge inside)
  const shoulderCore = S.ellipsoid([0.160, 1.382, -0.015], [0.034, 0.045, 0.040], { l: 'body_deltoid' });
  const blended = S.smooth(0.020, buildTrunk(), arm, S.mirrorX(arm), S.bilateral(shoulderCore));
  // axillary hollow between the anterior (pectoral) and posterior (latissimus) folds
  const axilla = S.ellipsoid([0.163, 1.312, -0.016], [0.0105, 0.030, 0.021], { l: 'body_axilla' });
  const upper = S.subtract(blended, S.bilateral(axilla), 0.007);
  return S.smooth(0.012, buildHead(), upper, leg, S.mirrorX(leg));
}

export const bodyModule: AnatomyModule = {
  id: 'body',
  name: 'Тело (кожа, лицо, конечности)',
  build(): ModuleOutput {
    return {
      hull: [defaultTissue(buildBodyHull(), 'skin')],
      // (already carved into the hull above; the scanned hull of scan mode gets them through the rest map)
      hullCarves: [defaultTissue(headCarves(), 'skin')],
      labels: BODY_LABELS,
      pois: BODY_POIS,
    };
  },
};
