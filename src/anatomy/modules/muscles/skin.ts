/**
 * Skin regions for clipping the muscles (left side; mirrored with the muscles).
 *
 * The body hull (body.ts buildBodyHull) is a smooth union of the trunk, the arms, the legs and the
 * head, minus the axillary hollows. A single part of that union, minus the same hollow, is always
 * INSIDE the hull — so clipping a muscle with offset(part, −INSET) keeps it at least INSET under the
 * real skin, and the part is far cheaper than the whole hull (46 / 45 / 198 primitives instead of
 * ≈ 500; the registry prunes each clip further to the muscle's box).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { buildArmL } from '../body/arm';
import { buildLegL } from '../body/leg';
import { buildTrunk } from '../body/torso';
import { buildBodyHull } from '../body';
import { markSymmetric } from './util';

/** Axillary hollow carved from the arm/trunk blend (as in body.ts buildBodyHull). */
const axillaL = (): SdfNode => S.ellipsoid([0.163, 1.312, -0.016], [0.0105, 0.030, 0.021]);

export interface SkinRegions {
  /** Left arm with the hand, minus the left axilla. */
  arm: SdfNode;
  /** Left leg with the foot. */
  leg: SdfNode;
  /** Trunk with the neck, minus both axillae. */
  trunk: SdfNode;
  /** The whole hull (shoulder and hip blends: deltoid, gluteal muscles). */
  full: SdfNode;
}

export function skinRegions(): SkinRegions {
  const ax = axillaL();
  return {
    arm: S.subtract(buildArmL(), ax, 0.007),
    leg: buildLegL(),
    // (the trunk is exactly symmetric about x = 0: util.ts sharedClips() clips both halves of the
    // muscles with one copy of its clips; the whole hull is not — its two sides differ by up to 0.4 mm)
    trunk: markSymmetric(S.subtract(buildTrunk(), S.bilateral(ax), 0.007)),
    full: buildBodyHull(),
  };
}

/**
 * Projector onto the skin: moves a point along the gradient of a skin region to `depth` metres under
 * its surface (Newton steps on the compiled region; used at build time to lay trunk fascicles along
 * the body surface). `normal(p)` is the outward unit normal there.
 */
export function skinProjector(region: SdfNode): { P: (p: V3, depth: number) => V3; normal: (p: V3) => V3 } {
  const c = compile(region, { tissue: () => 0, label: () => 0 });
  const e = 2e-4;
  const grad = (q: V3, d0: number): V3 => {
    const gx = evalD(c, q[0] + e, q[1], q[2]) - d0;
    const gy = evalD(c, q[0], q[1] + e, q[2]) - d0;
    const gz = evalD(c, q[0], q[1], q[2] + e) - d0;
    const l = Math.hypot(gx, gy, gz) || 1;
    return [gx / l, gy / l, gz / l];
  };
  const P = (p: V3, depth: number): V3 => {
    let q: V3 = [p[0], p[1], p[2]];
    for (let i = 0; i < 6; i++) {
      const d0 = evalD(c, q[0], q[1], q[2]);
      const d = d0 + depth;
      if (Math.abs(d) < 5e-5) break;
      const g = grad(q, d0);
      const step = Math.max(-0.02, Math.min(0.02, d));
      q = [q[0] - g[0] * step, q[1] - g[1] * step, q[2] - g[2] * step];
    }
    return q;
  };
  return { P, normal: (p) => grad(p, evalD(c, p[0], p[1], p[2])) };
}
