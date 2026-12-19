/**
 * Lower face and nostrils (body / skeleton / digestive / respiratory geometry):
 *  - nostril margins: no knife edge at the alar rim, columella or soft triangle (≥ 2 mm of tissue
 *    just above the nose base all around the naris) and no cut into the skin beyond the margin's
 *    fillet (a cut there meshes as a crease or a step);
 *  - the nostrils stay open: free space through the naris into the vestibule;
 *  - teeth at rest: the upper incisors show ≈ 2–3 mm below the upper lip, ≈ 3 mm between the
 *    incisal edges (the jaw rests slightly open), the lower incisors behind the upper ones;
 *  - mandibular symphysis (alveolar crest → menton) ≈ 30–34 mm, soft tissue under the menton
 *    ≥ 6 mm and in front of the bony chin ≈ 9–13 mm.
 * Values in metres; the anatomy is built once from the four modules involved.
 */
import { describe, it, expect } from 'vitest';
import { buildAnatomy } from '../src/anatomy/registry';
import { bodyModule } from '../src/anatomy/modules/body';
import { respiratoryModule } from '../src/anatomy/modules/respiratory';
import { skeletonModule } from '../src/anatomy/modules/skeleton';
import { digestiveModule } from '../src/anatomy/modules/digestive';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import { prune } from '../src/sdf/prune';
import { HEAD } from '../src/anatomy/landmarks';
import type { Box, CNode, V3 } from '../src/sdf/types';
import { cellField } from './lib/cellPrune';
import { toS, boxToS, itP } from './lib/scan';

const A = buildAnatomy([bodyModule, respiratoryModule, skeletonModule, digestiveModule]);
const local = (n: CNode | null, b: Box): CNode => {
  const p = prune(n!, b, 0.004);
  if (typeof p === 'string') throw new Error(`pruned to ${p}`);
  return p;
};
const N = HEAD.nostrilL, out = HEAD.nostrilDir;
const NB: Box = boxToS([N[0] - 0.02, N[1] - 0.02, N[2] - 0.02, N[0] + 0.02, N[1] + 0.02, N[2] + 0.02]);
const hull = local(A.hullGeo ?? A.hull, NB);
const body = local(A.layers.body.geo ?? A.layers.body.root, NB);
const lumens = local(A.lumens, NB);
const u: V3 = [-out[0], -out[1], -out[2]]; // into the nose, normal of the nose base plane
const w0: V3 = [0, -u[2], u[1]]; // in the base plane, towards the tip
const at = (o: V3, d: V3, t: number): V3 => [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
// (probes are atlas points: evaluated at their place in the runtime space, tests/lib/scan.ts)
const D = (n: CNode, p: V3) => { const q = toS(p); return evalD(n, q[0], q[1], q[2]); };
/** D(n, p) < 0, decided on n pruned to the 8 mm cell of p (tests/lib/cellPrune.ts: the same sign). */
const inside = (n: CNode, p: V3) => { const q = toS(p); return cellField(n).inside(q[0], q[1], q[2]); };
/** First crossing into the solid along o + d·t (t ≤ max), refined to 0.01 mm; NaN if none. */
const firstHit = (n: CNode, o: V3, d: V3, max: number): number => {
  let t = 0;
  for (; t < max; t += 0.0001) if (inside(n, at(o, d, t))) break;
  if (t >= max) return NaN;
  let lo = Math.max(0, t - 0.0001), hi = t;
  for (let i = 0; i < 4; i++) { const m = (lo + hi) / 2; if (inside(n, at(o, d, m))) hi = m; else lo = m; }
  return hi;
};

describe('nostrils', () => {
  itP('have no knife edge: ≥ 2 mm of tissue beside the naris just above the nose base, all around', 'the alae are the scan\'s own (thinner laterally than the procedural nose)', () => {
    for (let a = 0; a < 360; a += 30) {
      const r: V3 = [Math.cos((a * Math.PI) / 180), Math.sin((a * Math.PI) / 180) * w0[1], Math.sin((a * Math.PI) / 180) * w0[2]];
      const o = at(N, u, 0.0003);
      let t = 0;
      while (t < 0.012 && D(lumens, at(o, r, t)) < 0) t += 0.00005;
      const t0 = t;
      while (t < 0.02 && D(body, at(o, r, t)) < 0) t += 0.00005;
      expect(t0, `naris radius at ${a}°`).toBeGreaterThan(0.0025);
      expect(t - t0, `tissue beside the naris at ${a}° (0 = lateral, 90 = towards the tip)`).toBeGreaterThan(0.002);
    }
  });

  itP('cut the skin only at the margin (no creases or steps around the opening)', 'the nose is the scan\'s own; the procedural nose base this checks is not drawn', () => {
    // rays into the nose on a 1 mm grid around the left naris: body-layer surface vs hull surface
    const cells: { a: number; x: number; open: boolean; cut: number }[] = [];
    for (let a = -10; a <= 10; a += 1) for (let x = -7; x <= 9; x += 1) {
      const o: V3 = [N[0] + out[0] * 0.012 + x / 1000, N[1] + out[1] * 0.012 + (w0[1] * a) / 1000, N[2] + out[2] * 0.012 + (w0[2] * a) / 1000];
      const th = firstHit(hull, o, u, 0.03);
      if (Number.isNaN(th)) continue;
      const tb = firstHit(body, o, u, 0.03);
      const open = inside(lumens, at(o, u, th + 0.0001)) && (Number.isNaN(tb) || tb - th > 0.0015);
      cells.push({ a, x, open, cut: Number.isNaN(tb) ? Infinity : tb - th });
    }
    const opens = cells.filter((c) => c.open);
    expect(opens.length * 1e-6, 'naris area').toBeGreaterThan(35e-6);
    for (const c of cells) {
      if (c.open) continue;
      const dOpen = Math.min(...opens.map((o) => Math.hypot(o.a - c.a, o.x - c.x)));
      if (dOpen >= 2) expect(c.cut, `skin cut at a=${c.a} x=${c.x} mm (${dOpen.toFixed(1)} mm from the opening)`).toBeLessThan(0.00002);
    }
  }, 30_000); // a few seconds of ray marching: slow when the whole suite runs in parallel

  it('stay open into the vestibule', () => {
    for (let t = -0.004; t <= 0.008; t += 0.0005) expect(D(lumens, at(N, u, t)), `lumen at ${(t * 1000).toFixed(1)} mm`).toBeLessThan(0);
  });
});

describe('teeth and mandible (midline)', () => {
  const S = local(A.layers.skeleton.root, boxToS([-0.002, 1.49, 0.045, 0.005, 1.60, 0.105]));
  const info = { d: 0, tid: 0, lid: 0 };
  const lab = (p: V3) => { const q = toS(p); evalInfo(S, q[0], q[1], q[2], info); return info.d < 0 ? (A.labels[info.lid]?.key ?? '?') : ''; };
  // solid samples of the midline column (x = 0.3 mm), 0.25 mm grid
  const pts: { y: number; z: number; l: string }[] = [];
  for (let y = 1.495; y <= 1.59; y += 0.00025) for (let z = 0.05; z <= 0.10; z += 0.00025) {
    const l = lab([0.0003, y, z]);
    if (l) pts.push({ y, z, l });
  }
  const mand = pts.filter((p) => p.l === 'skel_mandible');
  const incisor = pts.filter((p) => p.l === 'dig_incisor');

  it('upper incisors show ≈ 2–3 mm below the upper lip, ≈ 3 mm above the lower ones', () => {
    // the incisal gap: the largest empty height range of the incisors near the lip line
    const ys = [...new Set(incisor.map((p) => Math.round(p.y / 0.00025)))].sort((a, b) => a - b);
    let gap = 0, upEdge = 0, loEdge = 0;
    for (let i = 1; i < ys.length; i++) if (ys[i] - ys[i - 1] > gap) { gap = ys[i] - ys[i - 1]; upEdge = ys[i] * 0.00025; loEdge = ys[i - 1] * 0.00025; }
    const upperLipEdge = HEAD.upperLipY - 0.0011; // body/head.ts UPPER_LIP_Y (the lips are apart at the midline)
    expect(upperLipEdge - upEdge, 'incisor show').toBeGreaterThan(0.0015);
    expect(upperLipEdge - upEdge, 'incisor show').toBeLessThan(0.0035);
    expect(upEdge - loEdge, 'interincisal gap at rest').toBeGreaterThan(0.002);
    expect(upEdge - loEdge, 'interincisal gap at rest').toBeLessThan(0.0045);
    // the lower incisal edge lies behind the upper one (overjet)
    const front = (lo: boolean, y: number) => Math.max(...incisor.filter((p) => Math.abs(p.y - y) < 0.0002 && (lo ? p.y < upEdge - 0.0005 : p.y > loEdge + 0.0005)).map((p) => p.z));
    expect(front(false, upEdge + 0.0003) - front(true, loEdge - 0.0003), 'overjet at rest').toBeGreaterThan(0.002);
  });

  it('are not meshed a second time by the body layer: its copy lies inside the enamel facing the mouth', () => {
    // The oral lumen's wall is the body layer, and the lumen cut by the teeth gave the body their surface, meshed
    // beside the skeleton's own: the two fought in the depth buffer (dark flecks across the upper incisors).
    // The body is carved 0.3 mm into the teeth (LumenSystem.bodyNode, mouth.ts BODY_CARVE_INSET).
    const box = boxToS([-0.004, 1.50, 0.06, 0.004, 1.59, 0.11]);
    const B = local(A.layers.body.root, box), L = local(A.lumens, box), T = local(A.layers.skeleton.root, box);
    let n = 0;
    for (let y = 1.535; y <= 1.575; y += 0.001) {
      // the labial face of the upper / lower incisor at this height: the first tooth crossing from the front
      let z = 0.11;
      while (z > 0.06 && D(T, [0.0003, y, z]) > 0) z -= 0.00005;
      if (z <= 0.06) continue;
      let hi = z + 0.00005, lo = z;
      for (let i = 0; i < 6; i++) { const m = (hi + lo) / 2; if (D(T, [0.0003, y, m]) > 0) hi = m; else lo = m; }
      if (!(D(L, [0.0003, y, hi + 0.0002]) < 0)) continue; // a face the oral lumen meets (not the bare slit)
      n++;
      expect(D(B, [0.0003, y, lo - 0.0001]), `body 0.1 mm inside the enamel at y ${y.toFixed(3)}`).toBeGreaterThan(0);
    }
    expect(n, 'probed faces').toBeGreaterThan(5);
  });

  it('has a symphysis of an adult height with soft tissue over the chin', () => {
    const infradentale = Math.max(...mand.filter((p) => p.z > 0.065).map((p) => p.y));
    const menton = mand.reduce((a, b) => (b.y < a.y ? b : a));
    const pog = mand.filter((p) => p.y < infradentale - 0.010).reduce((a, b) => (b.z > a.z ? b : a));
    expect(infradentale - menton.y, 'symphysis height').toBeGreaterThan(0.030);
    expect(infradentale - menton.y, 'symphysis height').toBeLessThan(0.035);
    const H = local(A.hullGeo ?? A.hull, boxToS([-0.01, 1.48, 0.04, 0.01, 1.58, 0.12]));
    let y = menton.y; while (D(H, [0, y, menton.z]) < 0 && y > 1.45) y -= 0.0001;
    expect(menton.y - y, 'soft tissue under the menton').toBeGreaterThan(0.006);
    let z = pog.z; while (D(H, [0, pog.y, z]) < 0 && z < 0.2) z += 0.0001;
    expect(z - pog.z, 'soft tissue in front of the bony chin').toBeGreaterThan(0.009);
    expect(z - pog.z, 'soft tissue in front of the bony chin').toBeLessThan(0.013);
  });
});
