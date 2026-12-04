/**
 * Cheap keep-out volumes for the body cavities next to the muscles (left side; symmetric shapes are
 * mirrored with the muscles). The muscles subtract them (grown by CLEARANCE) where they come close.
 */
import type { SdfNode } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { URINARY, CLEARANCE, spinalCordPath } from '../../landmarks';
import { segsAlong, type Seg } from './util';

/**
 * Lesser pelvis: the space inside the pelvic ring (bladder, ureters, rectum, internal iliac vessels,
 * sacral plexus) that the adductors, gracilis, obturator region and iliopsoas must not enter.
 */
export function pelvisKeepout(): SdfNode {
  const b = URINARY.bladder;
  // pelvic part of the ureter (digestive/urinary.ts ureterPath, lower course to the bladder)
  const ur: [number, number, number][] = [[0.0470, 0.9320, -0.0480], [0.0540, 0.9060, -0.0440], [0.0500, 0.8850, -0.0240], [0.0320, 0.8740, 0.0000], [0.0190, 0.8690, 0.0140]];
  const ureter = ur.slice(1).map((p, i) => S.capsule(ur[i], p, 0.0025 + CLEARANCE + 0.0015));
  return S.union(
    S.ellipsoid([0, 0.920, -0.008], [0.056, 0.080, 0.080]),
    // the pelvic inlet above the superior pubic rami, where loops of the ileum lie (pectineus, adductors;
    // digestive/layout.ts: the lowest loop reaches y ≈ 0.905 beside the iliopsoas)
    S.ellipsoid([0, 0.940, 0.040], [0.070, 0.045, 0.045]),
    S.ellipsoid([0.052, 0.924, 0.050], [0.034, 0.024, 0.030]),
    S.sphere(b.center, b.radius + 0.0025 + CLEARANCE),
    ...ureter,
  );
}

/**
 * The diaphragm where it lies against the posterior and lateral thoracic wall (respiratory/thorax.ts
 * chestWall(): the sheet's mid-surface follows this wall from its costal origin up) grown by half the
 * sheet, the clearance and a margin; only from y = 1.04 up (below it the abdominal wall begins).
 */
export function diaphragmKeepout(): SdfNode {
  const grow = 0.0025 + CLEARANCE + 0.0015;
  const wall = S.smoothInter(0.015,
    S.box([0, 1.15, -0.105], [0.122 + grow, 0.25, 0.1915 + grow], { round: 0.085 }),
    S.ellipsoid([0, 1.13, 0.0], [0.137 + grow, 0.30 + grow, 0.110 + grow]));
  return S.inter(wall, S.plane([0, -1, 0], -1.040), S.plane([0, 1, 0], 1.300));
}

/**
 * diaphragmKeepout() for the muscles of the back: only in front of the most posterior point of the
 * diaphragm (z ≈ −0.101 beside the spine at y ≈ 1.13; respiratory/thorax.ts) grown by the clearance
 * and a margin. The wall above reaches the skin of the back at the lumbar level (its ellipsoid is
 * 0.11 deep), so the whole keep-out would carve away the erector spinae and the thoracolumbar fascia
 * there (a window onto the lumbar vertebrae).
 */
export function backDiaphragmKeepout(): SdfNode {
  // (inside where z > −(0.1010 + clearance + 1 mm))
  return S.inter(diaphragmKeepout(), S.plane([0, 0, -1], 0.1010 + CLEARANCE + 0.0010));
}

/**
 * The spinal canal corridor (landmarks.ts CORRIDORS 'spinal_canal': the cord path, r = 9 mm) grown by
 * the clearance, as corridor segments: the back muscles at the base of the neck come within 2 cm of
 * the canal under the thin skin there.
 */
export function spinalCanalSegs(): Seg[] {
  return segsAlong(spinalCordPath(), 0.009 + CLEARANCE + 0.0005, 0.002);
}
