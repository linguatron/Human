/**
 * Ligamentum arteriosum (cardio.ts ligamentumArteriosum()): it joins the top of the proximal left pulmonary
 * artery to the underside of the aortic arch at the isthmus, just distal to the origin of the left
 * subclavian artery — not under the left common carotid (the shortest link to the whole arch landed there
 * once the arch had been raised to its textbook height). Adult length ≈ 1.5 cm (0.6–2.7 cm). It lies in
 * the aortopulmonary window: no lung and no nerve touches it (sampled every 0.5 mm).
 * Values in metres.
 */
import { describe, it, expect } from 'vitest';
import { buildAnatomy } from '../src/anatomy/registry';
import { respiratoryModule } from '../src/anatomy/modules/respiratory';
import { nervousModule } from '../src/anatomy/modules/nervous';
import { buildVessels } from '../src/anatomy/modules/cardio/vessels';
import { closestOnPolyline } from '../src/anatomy/modules/cardio/geom';
import { ligamentumArteriosum } from '../src/anatomy/modules/cardio';
import { geometryOnly } from '../src/sdf/geometry';
import { evalD } from '../src/sdf/evalScalar';
import type { V3 } from '../src/sdf/types';
import { toS } from './lib/scan';

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);

const vb = buildVessels();
const byId = new Map(vb.vessels.map((v) => [v.id, v]));
const L = ligamentumArteriosum(byId);
const arch = byId.get('ao_arch')!.pts;
/** Arc length along the arch axis of the foot of q. */
function arcAt(q: V3): number {
  const c = closestOnPolyline(arch, q);
  let s = 0;
  for (let i = 0; i < c.i; i++) s += len(sub(arch[i + 1], arch[i]));
  return s + len(sub(c.p, arch[c.i]));
}

describe('ligamentum arteriosum', () => {
  it('reaches the underside of the isthmus, distal to the left subclavian origin', () => {
    const dS = arcAt(L.arch) - arcAt(byId.get('sca_l')!.pts[0]);
    expect(dS).toBeGreaterThanOrEqual(0.003);
    expect(dS).toBeLessThanOrEqual(0.020);
    // well beyond the left common carotid origin
    expect(arcAt(L.arch) - arcAt(byId.get('cca_l')!.pts[0])).toBeGreaterThan(0.015);
    // attached below the arch axis, the pulmonary end lower still
    expect(L.b[1]).toBeLessThan(L.arch[1] - 0.005);
    expect(L.a[1]).toBeLessThan(L.b[1]);
    // free length between the outer walls (aorta 2 mm, pulmonary artery 1.5 mm; the capsule ends are sunk
    // 0.8 / 0.7 mm into them)
    const free = len(sub(L.b, L.a)) - 0.0015;
    expect(free).toBeGreaterThan(0.006);
    expect(free).toBeLessThan(0.027);
  });

  it('lies free in the aortopulmonary window (no lung, no nerve)', () => {
    const A = buildAnatomy([respiratoryModule, nervousModule]);
    const geo = (id: string) => geometryOnly(A.footprints.find((f) => f.id === id)!.node!)!;
    const nodes = [geo('respiratory'), geo('nervous')];
    const d = sub(L.b, L.a), l = len(d), t: V3 = [d[0] / l, d[1] / l, d[2] / l];
    const u0 = Math.abs(t[1]) < 0.9 ? ([0, 1, 0] as V3) : ([1, 0, 0] as V3);
    const a: V3 = [t[1] * u0[2] - t[2] * u0[1], t[2] * u0[0] - t[0] * u0[2], t[0] * u0[1] - t[1] * u0[0]];
    const al = len(a), e1: V3 = [a[0] / al, a[1] / al, a[2] / al];
    const e2: V3 = [t[1] * e1[2] - t[2] * e1[1], t[2] * e1[0] - t[0] * e1[2], t[0] * e1[1] - t[1] * e1[0]];
    let hits = 0;
    for (let s = 0; s <= l + 1e-9; s += 0.0005) {
      for (let k = 0; k < 16; k++) {
        const th = (2 * Math.PI * k) / 16, rr = L.r + 0.0005;
        // (an atlas point: probed at its place in the runtime space, tests/lib/scan.ts)
        const p = toS([0, 1, 2].map((c) => L.a[c] + t[c] * s + (e1[c] * Math.cos(th) + e2[c] * Math.sin(th)) * rr));
        for (const n of nodes) if (evalD(n, p[0], p[1], p[2]) < 0) hits++;
      }
    }
    expect(hits).toBe(0);
  });
});
