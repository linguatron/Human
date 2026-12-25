/**
 * Sulci of the brain (anatomy/modules/nervous/brain.ts): every named groove is a continuous channel
 * with a slit below its floor (no membranes or dams at the joints of its segments), the mesher's
 * wall thickening leaves the grooves exact (no rims along the mouths at coarse levels of detail), and
 * the gyral crowns keep their labels.
 */
import { describe, it, expect } from 'vitest';
import { buildAnatomy } from '../src/anatomy/registry';
import { nervousModule } from '../src/anatomy/modules/nervous';
import { brainSulci, brainCharts, SULCUS_PROFILE } from '../src/anatomy/modules/nervous/brain';
import { evalD, evalInfo, gradient } from '../src/sdf/evalScalar';
import { geometryOnly } from '../src/sdf/geometry';
import { thickenTree } from '../src/meshing/thicken';
import { DistEvaluator } from '../src/meshing/evalDist';
import { compile } from '../src/sdf/compile';
import * as S from '../src/sdf/build';
import type { CNode, V3 } from '../src/sdf/types';
import { toS } from './lib/scan';

const A = buildAnatomy([nervousModule], { only: ['nervous'] });
const root = A.layers.nervous.root as CNode;
const geo = geometryOnly(root) as CNode;
const SULCI = brainSulci();
const { channel: CHANNEL, slit: SLIT } = SULCUS_PROFILE;

const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const lerp = (a: V3, b: V3, t: number): V3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const norm = (a: V3): V3 => mul(a, 1 / Math.hypot(a[0], a[1], a[2]));
// (probes are atlas points: evaluated at their place in the runtime space, tests/lib/scan.ts)
const d = (p: V3) => { const q = toS(p); return evalD(geo, q[0], q[1], q[2]); };

/** Probes along every groove: on the axis of its channel and just below the channel floor (in the slit). */
function probes(): { l: string; channel: V3; slit: V3; side: V3[] }[] {
  const out: { l: string; channel: V3; slit: V3; side: V3[] }[] = [];
  for (const s of SULCI) {
    for (let i = 0; i + 1 < s.P.length; i++) {
      for (const f of [0, 0.25, 0.5, 0.75]) {
        const p = lerp(s.P[i], s.P[i + 1], f), n = norm(lerp(s.IN[i], s.IN[i + 1], f)), w = s.W[i] + (s.W[i + 1] - s.W[i]) * f;
        if (w < 0.999) continue; // tapered ends
        const rc = CHANNEL * s.r * w, hw = SLIT * s.r;
        // just below the floor of the channel (the slit's mouth is MOUTH half widths above it)
        const slitDepth = Math.min(rc + 0.5 * hw, s.depth - hw);
        // beside the mouth, 0.3 mm outside the cortex: where thickening would grow a rim
        const t = norm(s.P[Math.min(i + 1, s.P.length - 1)].map((v, k) => v - s.P[i][k]) as V3);
        const sideDir = norm([n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]]);
        const side = [1, -1].map((sg) => add(add(p, mul(sideDir, sg * (rc + 0.0006))), mul(n, -0.0003)));
        out.push({ l: s.l, channel: add(p, mul(n, 0.5 * rc)), slit: add(p, mul(n, slitDepth)), side });
      }
    }
  }
  return out;
}
const PROBES = probes();

describe('brain sulci', () => {
  it('builds every named groove on the left hemisphere with fine segments', () => {
    expect(SULCI.length).toBeGreaterThanOrEqual(19);
    for (const s of SULCI) {
      expect(s.P.length).toBeGreaterThanOrEqual(2);
      for (let i = 1; i < s.P.length; i++) {
        const l = Math.hypot(...(s.P[i].map((v, k) => v - s.P[i - 1][k]) as V3));
        expect(l).toBeLessThan(0.0225);
      }
    }
    expect(PROBES.length).toBeGreaterThan(300);
  });

  it('keeps every groove open along its whole length: channel and slit, across the segment joints', () => {
    const shut: string[] = [];
    let below = 0;
    for (const q of PROBES) {
      // the probe lies under the undisturbed cortex (radially from the gyral apex)
      if (d(q.channel) <= 0) shut.push(`${q.l} channel ${q.channel.map((v) => v.toFixed(4)).join(',')}`);
      if (d(q.slit) <= 0) shut.push(`${q.l} slit ${q.slit.map((v) => v.toFixed(4)).join(',')}`);
      const s = brainCharts.project(q.slit), apex: V3 = [0.024, 1.674, -0.010];
      if (Math.hypot(...(q.slit.map((v, k) => v - apex[k]) as V3)) < Math.hypot(...(s.map((v, k) => v - apex[k]) as V3)) - 0.001) below++;
    }
    expect(shut.slice(0, 8)).toEqual([]);
    // the slit probes really are inside the hemisphere (the groove is cut into it, not floating above)
    expect(below / PROBES.length).toBeGreaterThan(0.9);
  });

  it('stays exact under the mesher wall thickening (no rims along the mouths at coarse cells)', () => {
    // a body hull far around the head: outward growth is allowed everywhere near the brain
    const hull = compile(S.sphere(toS([0, 1.67, -0.01]), 0.2), { tissue: () => 0, label: () => 0 });
    const de = new DistEvaluator();
    for (const T of [0.0013, 0.0026]) {
      const thick = thickenTree(geo, T, hull, 0.005);
      const pts = PROBES.flatMap((q) => [q.channel, ...q.side]).map(toS);
      const X = new Float32Array(pts.length), Y = new Float32Array(pts.length), Z = new Float32Array(pts.length), out = new Float32Array(pts.length);
      pts.forEach((p, i) => { X[i] = p[0]; Y[i] = p[1]; Z[i] = p[2]; });
      de.dist(thick, X, Y, Z, pts.length, out);
      let grown = 0;
      pts.forEach((p, i) => { if (Math.abs(out[i] - evalD(geo, X[i], Y[i], Z[i])) > 2e-6) grown++; });
      expect(grown).toBe(0);
    }
  });

  it('keeps the gyral labels on the crowns and names the sulcus on its walls', () => {
    const lab = (lid: number) => A.labels[lid]?.key;
    const C = brainCharts;
    const crowns: [V3, string][] = [
      [C.side(1.700, 0.008), 'nerv_precentral_gyrus'], [C.side(1.705, -0.018), 'nerv_postcentral_gyrus'],
      [C.lat(0.04, 15), 'nerv_superior_frontal_gyrus'], [C.side(1.700, 0.040), 'nerv_middle_frontal_gyrus'],
      [C.side(1.650, -0.020), 'nerv_middle_temporal_gyrus'], [C.lat(-0.05, 20), 'nerv_superior_parietal_lobule'],
      [C.bas(0.035, -0.02), 'nerv_fusiform_gyrus'],
    ];
    const c: V3 = [0.024, 1.674, -0.010];
    for (const [p0, want] of crowns) {
      // the actual surface radially from the gyral apex, then just inside it (as the HUD reads it)
      const u = norm(p0.map((v, k) => v - c[k]) as V3);
      let t = Math.hypot(...(p0.map((v, k) => v - c[k]) as V3)) + 0.01;
      let p = add(c, mul(u, t));
      for (let i = 0; i < 200 && Math.abs(d(p)) > 1e-6; i++) { t -= d(p) * 0.9; p = add(c, mul(u, t)); }
      const pS = toS(p), g = norm(gradient(geo, pS[0], pS[1], pS[2]) as V3);
      const q = add(pS, mul(g, -2e-5));
      expect(lab(evalInfo(root, q[0], q[1], q[2], { d: 0, tid: 0, lid: 0 }, true).lid)).toBe(want);
      expect(lab(evalInfo(root, q[0], q[1], q[2], { d: 0, tid: 0, lid: 0 }).lid)).toBe(want);
    }
    // groove walls: low between the banks of the central sulcus (below the rounded crowns, which belong
    // to the gyri; the folds of the cortex are wider and deeper than the channel), the wall answers with
    // the sulcus
    const cs = SULCI.find((s) => s.l === 'nerv_central_sulcus')!;
    const i = Math.floor(cs.P.length / 2);
    const p = cs.P[i], n = cs.IN[i];
    const tt = norm(cs.P[i + 1].map((v, k) => v - p[k]) as V3);
    const sd = norm([n[1] * tt[2] - n[2] * tt[1], n[2] * tt[0] - n[0] * tt[2], n[0] * tt[1] - n[1] * tt[0]]);
    // from the channel axis sideways to its wall
    let x = 0;
    const at = (s: number) => add(add(p, mul(n, 1.8 * CHANNEL * cs.r)), mul(sd, s));
    while (d(at(x)) > 1e-6 && x < 0.004) x += Math.max(d(at(x)) * 0.9, 1e-6);
    const q = toS(at(x + 2e-5));
    expect(lab(evalInfo(root, q[0], q[1], q[2], { d: 0, tid: 0, lid: 0 }).lid)).toBe('nerv_central_sulcus');
  });
});
