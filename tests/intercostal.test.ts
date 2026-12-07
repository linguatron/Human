/**
 * Posterior intercostal arteries (cardio/vessels.ts intercostals()) against their neighbours, tested along
 * the meshed tube every 1 mm (not only at the spline knots, which lie 5–10 mm apart):
 *  - the lumen never enters a lung, a bone (the vertebrae, the ribs) or a nerve (the sympathetic trunks,
 *    the intercostal nerves): the arteries run between the pleura and the chest wall;
 *  - the wall (lumen + 1.1 mm) may rest on the pleura but never sinks into a lung deeper than 0.3 mm;
 *  - none of the left lung lies medial to the descending aorta (respiratory/thorax.ts mediastinum()).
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
import { evalD } from '../src/sdf/evalScalar';
import type { V3 } from '../src/sdf/types';

const A = buildAnatomy([respiratoryModule, skeletonModule, nervousModule]);
const geo = (id: string) => geometryOnly(A.footprints.find((f) => f.id === id)!.node!)!;
const LUNG = geo('respiratory'), BONE = geo('skeleton'), NERVE = geo('nervous');
const d = (n: ReturnType<typeof geo>, p: V3) => evalD(n, p[0], p[1], p[2]);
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
        if (ring(p, t, r).some((q) => d(LUNG, q) < 0)) bad.push(`${at}: lumen in a lung`);
        else if (ring(p, t, r + WALL - 0.0003).some((q) => d(LUNG, q) < 0)) bad.push(`${at}: wall > 0.3 mm into a lung`);
        if (ring(p, t, r, 8).some((q) => d(BONE, q) < 0)) bad.push(`${at}: lumen in bone`);
        if (ring(p, t, r, 8).some((q) => d(NERVE, q) < 0)) bad.push(`${at}: lumen in a nerve`);
      }
    }
    expect(bad).toEqual([]);
  }, 60_000);

  it('no left lung between the oesophagus, the descending aorta and the vertebral bodies', () => {
    const inLung: string[] = [];
    for (let y = 1.19; y <= 1.345; y += 0.005) {
      for (let x = 0.004; x <= 0.016; x += 0.002) {
        for (let z = -0.050; z <= -0.036; z += 0.002) if (d(LUNG, [x, y, z]) < 0) inLung.push(`${[x, y, z].map((c) => (c * 1000).toFixed(0)).join(', ')} mm`);
      }
    }
    expect(inLung).toEqual([]);
  });
});
