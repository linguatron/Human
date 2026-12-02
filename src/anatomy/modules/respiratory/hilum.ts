/**
 * Keep-out zones for the bronchial tree around the lung hila: the pulmonary trunk, arteries and
 * veins built by the cardio module. Their centrelines come from cardio's shared export
 * (cardio/hilar.ts → pulmonaryVessels(), always in sync with cardio's routing); if that is not
 * available, a local copy of the routing is used (neighbors.ts). Branches of the airway tree keep
 * their LUMEN outside these capsules (vessel lumen r + CLEARANCE + margin); the walls of bronchi
 * and vessels may merge, as in a real bronchovascular bundle.
 */
import type { V3 } from '../../../sdf/types';
import { CLEARANCE } from '../../landmarks';
import { pulmonaryVessels } from '../cardio/hilar';
import { PULM_MEDIASTINAL, PULM_HILAR } from './neighbors';

interface Cap { a: V3; b: V3; r: number }

/** Extra margin: smoothing of the vessels deviates slightly from the sampled polyline. */
const MARGIN = 0.0005;

function buildCaps(): Cap[] {
  const caps: Cap[] = [];
  try {
    for (const v of pulmonaryVessels()) {
      for (let i = 1; i < v.pts.length; i++) {
        caps.push({ a: v.pts[i - 1], b: v.pts[i], r: Math.max(v.r[i - 1], v.r[i]) + CLEARANCE + MARGIN });
      }
    }
    if (caps.length) return caps;
  } catch {
    // cardio module unavailable or mid-edit: fall back to the local copy below
  }
  for (const v of [...PULM_MEDIASTINAL, ...PULM_HILAR]) {
    const R = v.r + CLEARANCE + MARGIN + 0.0002;
    for (let i = 1; i < v.pts.length; i++) caps.push({ a: v.pts[i - 1], b: v.pts[i], r: R });
  }
  return caps;
}

let CAPS: Cap[] | null = null;
/** Bounding box of all caps (fast reject). */
let BB: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];

function caps(): Cap[] {
  if (CAPS) return CAPS;
  CAPS = buildCaps();
  const b: [number, number, number, number, number, number] = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (const c of CAPS) {
    for (const p of [c.a, c.b]) {
      for (let k = 0; k < 3; k++) {
        b[k] = Math.min(b[k], p[k] - c.r);
        b[k + 3] = Math.max(b[k + 3], p[k] + c.r);
      }
    }
  }
  BB = b;
  return CAPS;
}

function capDist(c: Cap, p: V3): number {
  const bax = c.b[0] - c.a[0], bay = c.b[1] - c.a[1], baz = c.b[2] - c.a[2];
  const pax = p[0] - c.a[0], pay = p[1] - c.a[1], paz = p[2] - c.a[2];
  const bb = bax * bax + bay * bay + baz * baz;
  let h = bb > 0 ? (pax * bax + pay * bay + paz * baz) / bb : 0;
  h = h < 0 ? 0 : h > 1 ? 1 : h;
  return Math.hypot(pax - bax * h, pay - bay * h, paz - baz * h) - c.r;
}

/** Signed distance to the hilar keep-out zone (negative inside). */
export function hilarKeepOut(p: V3): number {
  const cs = caps();
  // outside the bounding box: a lower bound of the distance is enough for every caller
  const dx = Math.max(BB[0] - p[0], 0, p[0] - BB[3]);
  const dy = Math.max(BB[1] - p[1], 0, p[1] - BB[4]);
  const dz = Math.max(BB[2] - p[2], 0, p[2] - BB[5]);
  const outside = Math.hypot(dx, dy, dz);
  if (outside > 0.01) return outside;
  let d = Infinity;
  for (const c of cs) { const v = capDist(c, p); if (v < d) d = v; }
  return d;
}

/** Minimum keep-out distance along a segment (sampled), minus the airway radius there. */
export function segmentClear(a: V3, b: V3, r: number, samples = 6): number {
  let worst = Infinity;
  for (let i = 0; i <= samples; i++) {
    const t = i / samples;
    const p: V3 = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    const v = hilarKeepOut(p) - r;
    if (v < worst) worst = v;
  }
  return worst;
}
