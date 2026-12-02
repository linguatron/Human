/**
 * Left leg of the body hull (thigh → knee → calf → ankle → foot). Right leg = S.mirrorX().
 * The foot is built on footLayout(): heel, longitudinal arch, ball, five toes with nails;
 * the sole is cut flat at y = 0 (the cut surface carries the "sole" label).
 */
import type { SdfNode } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { LIMBS, footLayout } from '../../landmarks';
import { add, sub, norm, lerp, ellAlong, half } from './util';
import { digit } from './arm';

const TOE_R = [1.06, 1.02, 0.97, 0.92];

function footL(): SdfNode {
  const F = footLayout();
  const hx = F.heel[0];
  const body = S.smooth(0.012,
    // heel pad around the calcaneus
    S.ellipsoid([hx, 0.028, F.heel[2] + 0.014], [0.0275, 0.033, 0.031], { l: 'body_heel' }),
    // hindfoot core under the ankle (calcaneus / talus)
    S.ellipsoid([hx, 0.045, -0.038], [0.027, 0.034, 0.040], { l: 'body_heel' }),
    // midfoot (dorsum rises towards the ankle; covers the lateral border)
    S.ellipsoid([hx + 0.007, 0.032, 0.036], [0.042, 0.032, 0.082], { l: 'body_foot' }),
    // instep under the ankle
    S.ellipsoid([hx - 0.002, 0.054, 0.008], [0.033, 0.030, 0.050], { l: 'body_foot' }),
    // ball of the foot (metatarsal heads)
    S.ellipsoid([hx + 0.010, 0.019, F.ballZ - 0.010], [0.044, 0.0225, 0.025], { l: 'body_foot' }),
    // first ray (medial border over the 1st metatarsal)
    S.cone([F.toes[0].joints[0][0] + 0.004, 0.040, 0.020], [F.toes[0].joints[0][0] + 0.002, 0.0205, F.ballZ - 0.008], 0.0165, 0.0185, { l: 'body_foot' }),
    // fifth ray (lateral border over the 5th metatarsal)
    S.cone([F.toes[4].joints[0][0] - 0.007, 0.024, 0.015], [F.toes[4].joints[0][0] - 0.001, 0.019, F.toes[4].joints[0][2] - 0.006], 0.0145, 0.0130, { l: 'body_foot' }),
  );
  // medial longitudinal arch: lift the inner sole between heel and ball
  const arch = S.ellipsoid([hx - 0.033, -0.006, 0.048], [0.020, 0.0145, 0.050], { l: 'body_sole' });
  const shaped = S.subtract(body, arch, 0.008);
  const toes = F.toes.map((t) => digit(t.joints, t.radius, TOE_R, [0, 1, 0], 'body_toes', false, 0.0025));
  const all = S.smooth(0.0045, shaped, S.union(...toes));
  return S.smoothInter(0.003, all, half([0, -1, 0], [0, 0, 0], { l: 'body_sole' }));
}

export function buildLegL(): SdfNode {
  const hip = LIMBS.hip, kn = LIMBS.knee, an = LIMBS.ankle;
  const dT = norm(sub(kn, hip)), dC = norm(sub(an, kn));
  const thigh = S.smooth(0.016,
    S.cone(add(hip, [0.003, -0.020, 0]), add(kn, [0, 0.012, 0]), 0.082, 0.049, { l: 'body_thigh' }),
    // quadriceps (front / lateral bulk)
    ellAlong(add(lerp(hip, kn, 0.45), [0.012, 0, 0.023]), [0.056, 0.175, 0.047], dT, { l: 'body_thigh' }),
    // vastus medialis "teardrop" above the knee
    S.ellipsoid(add(kn, [-0.021, 0.078, 0.017]), [0.026, 0.050, 0.030], { l: 'body_thigh' }),
    // hamstrings
    ellAlong(add(lerp(hip, kn, 0.45), [0.002, 0, -0.031]), [0.053, 0.175, 0.045], dT, { l: 'body_thigh' }),
    // adductors (inner upper thigh)
    ellAlong(add(lerp(hip, kn, 0.24), [-0.033, 0, -0.004]), [0.040, 0.110, 0.054], dT, { l: 'body_thigh' }),
  );
  const knee = S.smooth(0.014,
    S.ellipsoid(add(kn, [0.002, 0.016, 0.039]), [0.0205, 0.029, 0.0115], { l: 'body_knee' }), // patella
    S.ellipsoid(add(kn, [0, -0.002, 0.0]), [0.0475, 0.048, 0.044], { l: 'body_knee' }),       // condyles
    S.capsule(add(kn, [0, -0.020, 0.034]), add(kn, [-0.002, -0.062, 0.029]), 0.0075, { l: 'body_knee' }), // patellar ligament
  );
  const shank = S.smooth(0.016,
    S.cone(add(kn, [0, -0.020, 0]), add(an, [0, 0.012, 0.001]), 0.047, 0.0322, { l: 'body_shin' }),
    // ankle joint region (talus under the tibia)
    S.ellipsoid(add(an, [0, -0.002, -0.002]), [0.030, 0.032, 0.030], { l: 'body_ankle' }),
    // gastrocnemius heads (medial larger and lower)
    S.ellipsoid(add(kn, [-0.016, -0.125, -0.030]), [0.038, 0.098, 0.039], { l: 'body_calf' }),
    S.ellipsoid(add(kn, [0.019, -0.110, -0.028]), [0.034, 0.088, 0.035], { l: 'body_calf' }),
    // soleus / lower calf
    ellAlong(add(lerp(kn, an, 0.56), [0, 0, -0.020]), [0.034, 0.115, 0.024], dC, { l: 'body_calf' }),
    // tibialis anterior lateral to the shin
    ellAlong(add(lerp(kn, an, 0.30), [0.012, 0, 0.021]), [0.019, 0.115, 0.018], dC, { l: 'body_shin' }),
    // Achilles tendon (emerges from the calf)
    S.cone(add(an, [0, 0.200, -0.026]), add(an, [0, -0.012, -0.035]), 0.0120, 0.0115, { l: 'body_achilles' }),
    // malleoli (medial higher and more anterior)
    S.sphere(add(an, [-0.0215, 0.006, 0.004]), 0.0125, { l: 'body_ankle' }),
    S.sphere(add(an, [0.0215, -0.008, -0.006]), 0.0135, { l: 'body_ankle' }),
  );
  return S.smooth(0.014, thigh, knee, shank, footL());
}
