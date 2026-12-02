/**
 * Urinary organs: kidneys (bean-shaped, hilum facing antero-medially, upper poles tilted medially
 * and backwards, right kidney 15 mm lower), renal pelvis, adrenal glands, ureters, bladder.
 * Only the left side is authored; the right side is mirrored (and lowered for the kidney).
 */
import type { SdfNode, V3, M3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, dot, norm, cross, frame, catmullRom, lerp } from '../../../sdf/math';
import { toWorld } from './util';
import { KIDNEY, BLADDER } from './layout';

interface KidneyFrame { c: V3; m: M3; lat: V3; ax: V3; fwd: V3 }

/** Frame of the LEFT kidney: local x = lateral (rotated so the hilum faces antero-medially), y = long axis. */
function leftFrame(): KidneyFrame {
  const ax = KIDNEY.axis;
  const latHint = norm([1, 0, -0.55]);
  const lat = norm(sub(latHint, mul(ax, dot(latHint, ax))));
  const fwd = cross(lat, ax);
  return { c: KIDNEY.c, m: frame(lat, ax, fwd), lat, ax, fwd: fwd[2] < 0 ? mul(fwd, -1) : fwd };
}

const RIGHT_SHIFT: V3 = [0, -KIDNEY.rightDrop, 0];
const mirrorDrop = (n: SdfNode, map?: Record<string, string>) => S.translate(S.mirrorX(n, map), RIGHT_SHIFT);

/** Left kidney + renal pelvis (no labels on the proxy). */
function kidneyShape(f: KidneyFrame): SdfNode {
  const W = (l: V3) => toWorld(f.c, f.m, l);
  const r = KIDNEY.r;
  const body = S.ellipsoid(f.c, r, { m: f.m });
  // slightly fuller upper pole and lateral border (bean)
  const lateral = S.ellipsoid(W([0.004, 0.006, 0]), [r[0] * 0.9, r[1] * 0.85, r[2] * 0.95], { m: f.m });
  // hilum notch on the medial border
  const notch = S.ellipsoid(W([-r[0] - 0.003, -0.002, 0.002]), [0.0115, 0.0175, 0.0105], { m: f.m });
  return S.subtract(S.smooth(0.006, body, lateral), notch, 0.004);
}

/** Inflated proxy of BOTH kidneys (for impressions of neighbouring organs). */
export function kidneyProxy(extra: number): SdfNode {
  const f = leftFrame();
  const r = KIDNEY.r;
  const k = S.ellipsoid(f.c, [r[0] + extra, r[1] + extra, r[2] + extra], { m: f.m });
  const adr = adrenalShape(f, extra);
  return S.union(k, adr, S.translate(S.mirrorX(S.union(k, adr)), RIGHT_SHIFT));
}

function adrenalShape(f: KidneyFrame, extra = 0): SdfNode {
  const W = (l: V3) => toWorld(f.c, f.m, l);
  const r = KIDNEY.r;
  // crescent cap on the upper-medial pole
  const c = W([-0.006, r[1] - 0.002, -0.001]);
  const m = frame(norm(sub(W([1, 0, 0]), f.c)), norm(add(f.ax, mul(f.lat, -0.5))), f.fwd);
  return S.smooth(0.003,
    S.ellipsoid(add(c, mul(f.ax, 0.006)), [0.0120 + extra, 0.0090 + extra, 0.0042 + extra], { m }),
    S.ellipsoid(add(c, add(mul(f.ax, 0.002), mul(f.lat, -0.008))), [0.0070 + extra, 0.0110 + extra, 0.0038 + extra], { m }),
  );
}

/** Left ureter centreline from the renal pelvis to the bladder (right one is derived). */
function ureterPath(f: KidneyFrame, right: boolean): V3[] {
  const W = (l: V3) => toWorld(f.c, f.m, l);
  const r = KIDNEY.r;
  const exit = W([-r[0] - 0.006, -0.012, 0.004]);
  const upper: V3[] = [exit, [0.0440, 1.0050, -0.0470], [0.0420, 0.9800, -0.0450], [0.0420, 0.9550, -0.0440]];
  const lower: V3[] = [
    [0.0470, 0.9320, -0.0480], [0.0540, 0.9060, -0.0440], [0.0500, 0.8850, -0.0240],
    [0.0320, 0.8740, 0.0000], [0.0190, 0.8690, 0.0140], [0.0120, 0.8690, 0.0220],
  ];
  if (!right) return [...upper, ...lower];
  // right side: mirror; upper part follows the lower right kidney, blending out by the brim
  const up = upper.map((p, i) => {
    const drop = KIDNEY.rightDrop * (1 - i / upper.length);
    return [-p[0], p[1] - drop, p[2]] as V3;
  });
  return [...up, ...lower.map((p) => [-p[0], p[1], p[2]] as V3)];
}

export interface UrinaryOut {
  kidneys: SdfNode;
  pelvis: SdfNode;
  adrenals: SdfNode;
  ureters: SdfNode;
  bladder: SdfNode;
  /** renal hilum points (left, right) for POIs */
  hilumL: V3;
  hilumR: V3;
}

export function urinary(): UrinaryOut {
  const f = leftFrame();
  const W = (l: V3) => toWorld(f.c, f.m, l);
  const r = KIDNEY.r;

  const kL = S.tag(kidneyShape(f), 'kidney', 'dig_kidney_left');
  const kidneys = S.union(kL, mirrorDrop(kL, { dig_kidney_left: 'dig_kidney_right' }));

  // renal pelvis: funnel from inside the sinus out through the hilum, continuing as the ureter
  const pIn = W([-r[0] * 0.35, 0.004, 0.001]);
  const pOut = W([-r[0] - 0.006, -0.012, 0.004]);
  const calyxU = W([-r[0] * 0.25, 0.022, 0.0]);
  const calyxL = W([-r[0] * 0.25, -0.020, 0.0]);
  const pelvisL = S.tag(S.smooth(0.003,
    S.cone(pIn, pOut, 0.0075, 0.0030),
    S.cone(pIn, calyxU, 0.0050, 0.0030),
    S.cone(pIn, calyxL, 0.0050, 0.0030),
  ), 'ureter', 'dig_renal_pelvis');
  const pelvis = S.union(pelvisL, mirrorDrop(pelvisL));

  const adrL = S.tag(adrenalShape(f), 'adrenal', 'dig_adrenal');
  const adrenals = S.union(adrL, mirrorDrop(adrL));

  const ureterL = S.tube(catmullRom(ureterPath(f, false), 4), 0.0025, { t: 'ureter', l: 'dig_ureter' });
  const ureterR = S.tube(catmullRom(ureterPath(f, true), 4), 0.0025, { t: 'ureter', l: 'dig_ureter' });
  const ureters = S.union(ureterL, ureterR);

  // bladder: rounded, slightly flattened on top (empty-ish), trigone + neck below
  const B = BLADDER;
  const bladder = S.tag(S.smooth(0.006,
    S.ellipsoid(B.c, B.r),
    S.cone([0, B.c[1] - B.r[1] * 0.6, B.c[2] - 0.004], [0, B.c[1] - B.r[1] - 0.006, B.c[2] + 0.002], 0.010, 0.0045),
  ), 'bladder', 'dig_bladder');

  return {
    kidneys, pelvis, adrenals, ureters, bladder,
    hilumL: pOut,
    hilumR: add([-pOut[0], pOut[1], pOut[2]], RIGHT_SHIFT),
  };
}

void lerp;
