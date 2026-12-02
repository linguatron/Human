/**
 * Left arm of the body hull (shoulder cap → upper arm → elbow → forearm → wrist → hand).
 * The right arm is produced with S.mirrorX(). The hand is built on handLayout(): palm with thenar /
 * hypothenar pads, knuckles, five digits following the joint chain, nails on the dorsal side.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { frame } from '../../../sdf/math';
import { LIMBS, handLayout } from '../../landmarks';
import { add, sub, mul, norm, cross, lerp, dot, ellAlong, ortho } from './util';

/** Per-joint skin radius factors (relative to Digit.radius) from base to tip. */
const FINGER_R = [1.02, 0.96, 0.90, 0.84];
const THUMB_R = [1.22, 1.04, 1.00, 0.90];

function nail(base: V3, tip: V3, rTip: number, dorsalHint: V3): SdfNode {
  const dir = norm(sub(tip, base));
  const dz = ortho(dorsalHint, dir);
  const dx = cross(dir, dz);
  const L = Math.hypot(tip[0] - base[0], tip[1] - base[1], tip[2] - base[2]);
  const c = add(lerp(base, tip, 0.52), mul(dz, rTip * 1.02 - 0.0010));
  return S.ellipsoid(c, [rTip * 0.70, L * 0.46, 0.0013], { t: 'nail', l: 'body_nails', m: frame(dx, dir, dz) });
}

/**
 * A digit as a chain of round cones through its joints (the last joint is the very tip),
 * with dorsal knuckle bumps and a nail on the distal phalanx. `tipExtra` lengthens the pulp beyond
 * the layout tip so the distal phalanx (built up to ~the tip by the skeleton) stays covered.
 */
export function digit(joints: V3[], radius: number, prof: number[], dorsalHint: V3, label: string, knuckles = true,
  tipExtra = 0): SdfNode {
  const n = joints.length;
  const rad = joints.map((_, i) => radius * prof[Math.min(i, prof.length - 1)]);
  const tipDir = norm(sub(joints[n - 1], joints[n - 2]));
  const tip = add(joints[n - 1], mul(tipDir, tipExtra));
  const pts = joints.slice();
  pts[n - 1] = sub(tip, mul(tipDir, rad[n - 1]));
  const segs: SdfNode[] = [];
  for (let i = 0; i < n - 1; i++) segs.push(S.cone(pts[i], pts[i + 1], rad[i], rad[i + 1], { l: label }));
  if (knuckles) {
    for (let i = 1; i < n - 1; i++) {
      const d = norm(sub(pts[i + 1], pts[i - 1]));
      const dors = ortho(dorsalHint, d);
      segs.push(S.sphere(add(pts[i], mul(dors, rad[i] * 0.08)), rad[i] * 0.88, { l: label }));
    }
  }
  // consecutive round cones share their joint spheres, so a plain union is already smooth (a smooth
  // union would inflate every joint into a bead)
  const body = knuckles ? S.smooth(0.0025, ...segs) : S.union(...segs);
  return S.union(body, nail(pts[n - 2], tip, rad[n - 1], dorsalHint));
}

function handL(): SdfNode {
  const H = handLayout();
  const dn = H.down;
  const ex = ortho(H.forward, dn);       // across the palm, towards the thumb
  const ez = cross(ex, dn);              // dorsal direction (back of the hand)
  const M = frame(ex, dn, ez);
  const P = (a: number, c: number, n: number): V3 => add(H.wrist, add(mul(dn, a), add(mul(ex, c), mul(ez, n))));
  const across = (p: V3) => dot(sub(p, H.wrist), ex);
  const th = H.digits[0];
  const thumbDir = norm(sub(th.joints[1], th.joints[0]));

  const palm = S.smooth(0.006,
    // palm body (rounded slab)
    S.box(P(0.052, 0.001, -0.0012), [0.0365, 0.040, 0.0095], { m: M, round: 0.0085, l: 'body_palm' }),
    // gently convex back of the hand
    S.ellipsoid(P(0.056, 0.000, 0.0032), [0.0385, 0.046, 0.0085], { m: M, l: 'body_hand' }),
    // thenar eminence along the first metacarpal
    ellAlong(add(lerp(th.joints[0], th.joints[1], 0.42), mul(ez, -0.0045)), [0.0135, 0.027, 0.0125], thumbDir, { l: 'body_palm' }),
    // hypothenar eminence along the little-finger edge
    S.ellipsoid(P(0.052, -0.0295, -0.0035), [0.0105, 0.036, 0.0095], { m: M, l: 'body_palm' }),
    // distal palmar pad under the finger bases
    S.ellipsoid(P(0.085, 0.0, -0.005), [0.036, 0.012, 0.007], { m: M, l: 'body_palm' }),
    // metacarpals (interior cores from the carpus to the knuckles)
    ...H.digits.slice(1).map((d) => S.cone(P(0.018, 0.45 * across(d.joints[0]), 0), d.joints[0], 0.010, d.radius * 0.95, { l: 'body_hand' })),
    // knuckles (metacarpal heads)
    ...H.digits.slice(1).map((d) => S.sphere(add(d.joints[0], mul(ez, 0.0022)), d.radius * 1.03, { l: 'body_hand' })),
  );

  const thumbHint = norm(add(mul(ex, 0.72), mul(ez, 0.70)));
  const digits: SdfNode[] = [digit(th.joints, th.radius, THUMB_R, thumbHint, 'body_thumb', false, 0.0022)];
  for (const d of H.digits.slice(1)) digits.push(digit(d.joints, d.radius, FINGER_R, ez, 'body_fingers', false, 0.0018));
  // wrist → palm transition (carpus), wide across, thin dorsal-palmar
  const carpus = S.ellipsoid(P(0.012, 0.002, 0.0), [0.027, 0.020, 0.0175], { m: M, l: 'body_wrist' });
  return S.smooth(0.0045, S.smooth(0.008, palm, carpus), S.union(...digits));
}

export function buildArmL(): SdfNode {
  const sh = LIMBS.shoulder, el = LIMBS.elbow, wr = LIMBS.wrist;
  const dUA = norm(sub(el, sh)), dFA = norm(sub(wr, el));
  // lateral direction perpendicular to the arm in the coronal plane
  const lat = ortho([1, 0, 0], dUA);

  const upper = S.smooth(0.012,
    // deltoid cap over the shoulder joint
    ellAlong(add(sh, add(mul(lat, 0.015), [0, -0.024, 0.0])), [0.041, 0.068, 0.047], dUA, { l: 'body_deltoid' }),
    S.cone(add(sh, [0.004, -0.02, 0]), el, 0.043, 0.035, { l: 'body_arm' }),
    // biceps (front) and triceps (back)
    ellAlong(add(lerp(sh, el, 0.52), [0.0, 0, 0.0175]), [0.031, 0.088, 0.027], dUA, { l: 'body_biceps' }),
    ellAlong(add(lerp(sh, el, 0.42), [0.004, 0, -0.020]), [0.034, 0.098, 0.029], dUA, { l: 'body_triceps' }),
  );
  const elbow = S.smooth(0.008,
    S.sphere(add(el, [0.001, 0.006, -0.025]), 0.0135, { l: 'body_elbow' }),   // olecranon
    S.sphere(add(el, [-0.028, 0.006, -0.006]), 0.0108, { l: 'body_elbow' }),  // medial epicondyle
    S.sphere(add(el, [0.027, 0.000, -0.004]), 0.0095, { l: 'body_elbow' }),   // lateral epicondyle
  );
  const fore = S.smooth(0.012,
    S.cone(el, add(wr, mul(dFA, -0.012)), 0.0355, 0.0225, { l: 'body_forearm' }),
    // flexor / extensor bellies near the elbow
    ellAlong(lerp(el, wr, 0.28), [0.041, 0.095, 0.037], dFA, { l: 'body_forearm' }),
    // brachioradialis on the radial (thumb, +Z) side
    ellAlong(add(lerp(el, wr, 0.30), [0.004, 0, 0.0165]), [0.020, 0.080, 0.020], dFA, { l: 'body_forearm' }),
    // wrist: flattened, wide along the radio-ulnar axis (Z in the neutral position)
    ellAlong(lerp(el, wr, 0.955), [0.0218, 0.030, 0.0290], dFA, { l: 'body_wrist' }),
    ellAlong(wr, [0.0212, 0.022, 0.0285], dFA, { l: 'body_wrist' }),
  );
  return S.smooth(0.010, upper, elbow, fore, handL());
}
