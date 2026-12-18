/**
 * Posterior intercostal arteries (cardio/vessels.ts intercostals()) against their neighbours, tested along
 * the meshed tube every 1 mm (not only at the spline knots, which lie 5–10 mm apart):
 *  - the lumen never enters a lung, a bone (the vertebrae, the ribs) or a nerve (the sympathetic trunks,
 *    the intercostal nerves): the arteries run between the pleura and the chest wall;
 *  - the wall (lumen + 1.1 mm) may rest on the pleura but never sinks into a lung deeper than 0.3 mm;
 *  - none of the left lung lies medial to the descending aorta (respiratory/thorax.ts mediastinum()), from
 *    the end of the arch at the T4–T5 disc (landmarks.ts VESSELS.aorta[6]) down.
 * Values in metres; the anatomy is built once from the three modules involved.
 */
import { describe, it, expect } from 'vitest';
import { buildAnatomy } from '../src/anatomy/registry';
import { respiratoryModule } from '../src/anatomy/modules/respiratory';
import { skeletonModule } from '../src/anatomy/modules/skeleton';
import { nervousModule } from '../src/anatomy/modules/nervous';
import { buildVessels } from '../src/anatomy/modules/cardio/vessels';
import { vesselSamples } from '../src/anatomy/modules/cardio/geom';
import { geometryOnly } from '../src/sdf/geometry';
import type { V3 } from '../src/sdf/types';
import { cellField, type CellField } from './lib/cellPrune';
import { toS } from './lib/scan';

const A = buildAnatomy([respiratoryModule, skeletonModule, nervousModule]);
const geo = (id: string) => geometryOnly(A.footprints.find((f) => f.id === id)!.node!)!;
const LUNG = geo('respiratory'), BONE = geo('skeleton'), NERVE = geo('nervous');
/** Sign tests (evalD < 0) on the trees pruned to the 8 mm cell of each point (tests/lib/cellPrune.ts:
 *  the same sign as the whole module's tree, far smaller trees). */
const [IN_LUNG, IN_BONE, IN_NERVE] = [LUNG, BONE, NERVE].map((n) => cellField(n));
// (atlas points: probed at their place in the runtime space, tests/lib/scan.ts)
const inside = (f: CellField, p: V3) => { const q = toS(p); return f.inside(q[0], q[1], q[2]); };
/** Wall of the 'arteries_small' lumens (cardio.ts SYSTEMS). */
const WALL = 0.0011;

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const nrm = (a: V3): V3 => { const l = len(a); return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
/** n points on a circle of radius rr round p, across the direction t. */
function ring(p: V3, t: V3, rr: number, n = 16): V3[] {
  const a = nrm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])), b = cross(t, a);
  return Array.from({ length: n }, (_, k) => {
    const th = (2 * Math.PI * k) / n, c = Math.cos(th) * rr, s = Math.sin(th) * rr;
    return [p[0] + c * a[0] + s * b[0], p[1] + c * a[1] + s * b[1], p[2] + c * a[2] + s * b[2]] as V3;
  });
}

const vb = buildVessels();
const AORTA = vb.aortaLine;
const IC = vb.vessels.filter((v) => /^ic\d+_[lr]$/.test(v.id));
/** Stations every ≤ 1 mm along the meshed tube, outside the aortic wall (the ostium lies in it). */
function stations(v: (typeof IC)[number]): { p: V3; t: V3; r: number }[] {
  const S = vesselSamples(v), out: { p: V3; t: V3; r: number }[] = [];
  for (let i = 0; i < S.p.length - 1; i++) {
    const a = S.p[i], b = S.p[i + 1], k = Math.max(1, Math.ceil(len(sub(b, a)) / 0.001)), t = nrm(sub(b, a));
    for (let j = 0; j < k; j++) {
      const f = j / k, p: V3 = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
      const r = S.r[i] + (S.r[i + 1] - S.r[i]) * f;
      if (Math.min(...AORTA.map((q) => len(sub(p, q)))) < 0.0135 + r) continue;
      out.push({ p, t, r });
    }
  }
  return out;
}

describe('posterior intercostal arteries', () => {
  it('III–XI on both sides', () => {
    expect(IC.map((v) => v.id).sort()).toEqual([3, 4, 5, 6, 7, 8, 9, 10, 11].flatMap((n) => [`ic${n}_l`, `ic${n}_r`]).sort());
  });

  it('the lumen stays out of the lungs, the bones and the nerves; the wall only rests on the pleura', () => {
    const bad: string[] = [];
    for (const v of IC) {
      for (const { p, t, r } of stations(v)) {
        const at = `${v.id} at ${p.map((x) => (x * 1000).toFixed(1)).join(', ')} mm`;
        if (ring(p, t, r).some((q) => inside(IN_LUNG, q))) bad.push(`${at}: lumen in a lung`);
        else if (ring(p, t, r + WALL - 0.0003).some((q) => inside(IN_LUNG, q))) bad.push(`${at}: wall > 0.3 mm into a lung`);
        if (ring(p, t, r, 8).some((q) => inside(IN_BONE, q))) bad.push(`${at}: lumen in bone`);
        if (ring(p, t, r, 8).some((q) => inside(IN_NERVE, q))) bad.push(`${at}: lumen in a nerve`);
      }
    }
    expect(bad).toEqual([]);
  }, 60_000);

  it('no left lung between the oesophagus, the descending aorta and the vertebral bodies', () => {
    const inLung: string[] = [];
    // up to 1.36: the descending aorta begins at the T4–T5 disc (it began at T6 before the arch was raised)
    for (let y = 1.19; y <= 1.36 + 1e-9; y += 0.005) {
      for (let x = 0.004; x <= 0.016; x += 0.002) {
        for (let z = -0.050; z <= -0.036; z += 0.002) if (inside(IN_LUNG, [x, y, z])) inLung.push(`${[x, y, z].map((c) => (c * 1000).toFixed(0)).join(', ')} mm`);
      }
    }
    expect(inLung).toEqual([]);
  });

  it('the left lung lies on the descending aorta (aortic impression): 1.5–6 mm off its wall, T5–T11', () => {
    // horizontal rays from the axis of ao_desc, posterolateral to lateral (45°–90° from straight back
    // towards the left), first lung point beyond the outer wall (lumen + 2 mm); a doubled keep-out once
    // held the lung ≈ 7.5 mm off the aorta all the way down
    const desc = vb.vessels.find((v) => v.id === 'ao_desc')!;
    const bad: string[] = [];
    for (let y = 1.345; y >= 1.205 - 1e-9; y -= 0.010) {
      const i = desc.pts.findIndex((p, k) => k > 0 && desc.pts[k - 1][1] >= y && p[1] < y);
      if (i < 1) continue;
      const a = desc.pts[i - 1], b = desc.pts[i], f = (a[1] - y) / (a[1] - b[1]);
      const c: V3 = [a[0] + (b[0] - a[0]) * f, y, a[2] + (b[2] - a[2]) * f];
      const ro = desc.r[i - 1] + (desc.r[i] - desc.r[i - 1]) * f + 0.002;
      let mn = Infinity;
      for (let deg = 45; deg <= 90; deg += 15) {
        const t = (deg * Math.PI) / 180, dir = [Math.sin(t), 0, -Math.cos(t)];
        for (let g = 0; g <= 0.010 + 1e-9; g += 0.0002) {
          if (inside(IN_LUNG, [c[0] + dir[0] * (ro + g), y, c[2] + dir[2] * (ro + g)])) { mn = Math.min(mn, g); break; }
        }
      }
      if (!(mn >= 0.0015 && mn <= 0.006)) bad.push(`y ${(y * 1000).toFixed(0)} mm: lung ${(mn * 1000).toFixed(1)} mm off the wall`);
    }
    expect(bad).toEqual([]);
  });
});
