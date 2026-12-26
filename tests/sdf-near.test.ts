/**
 * The tight local bounds of the rest map (RestMap.near) and the mesher's culling with them (cullNear).
 * They rest on a measured curvature of the map, not on its certified one: checked here on the map of the body.
 *  - near(q, M): the P box holds M(q), the stretch bounds ‖J_M‖ over q ⊕ M; both far tighter than the certified ones;
 *  - cullNear keeps every value within the margin of a surface exact, and the sign everywhere in the box.
 */
import { describe, it, expect } from 'vitest';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as S from '../src/sdf/build';
import { compile, type Resolver } from '../src/sdf/compile';
import { evalD } from '../src/sdf/evalScalar';
import { cull, cullNear } from '../src/meshing/cull';
import type { FittedMap } from '../src/sdf/restMap';
import type { Box, CNode, SdfNode, V3 } from '../src/sdf/types';
import { loadRestMapFile } from '../tools/restmap/node';

const map = loadRestMapFile('test-near-body', join(dirname(fileURLToPath(import.meta.url)), '../public/skin/restmap.bin')) as FittedMap;

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

/** Boxes of 1…125 mm all over the support, a third of them round the head (its map bends most). */
function boxes(n: number, seed: number): Box[] {
  const r = rng(seed), s = map.support, out: Box[] = [];
  for (let i = 0; i < n; i++) {
    const w = 0.001 * 125 ** r(), head = i % 3 === 0;
    const at = (a: number): number => {
      const lo = head ? [-0.12, 1.45, -0.13][a] : s[a], hi = head ? [0.12, 1.8, 0.16][a] : s[a + 3];
      return lo + (hi - lo) * r();
    };
    const c = [at(0), at(1), at(2)];
    out.push([c[0] - w / 2, c[1] - w / 2, c[2] - w / 2, c[0] + w / 2, c[1] + w / 2, c[2] + w / 2]);
  }
  return out;
}

describe('RestMap.near', () => {
  it('holds M(q) and the stretch round it, much tighter than the certified bounds', () => {
    const r = rng(7), P = [0, 0, 0], J = new Array<number>(9).fill(0), box: Box = [0, 0, 0, 0, 0, 0];
    let outside = 0, steeper = 0, worstOut = 0, worstK = 0, n = 0;
    const vol: number[] = [], ks: number[] = [];
    for (const q of boxes(1500, 3)) {
      const w = q[3] - q[0], M = w * 0.5 * r(), k = map.near(q, M, box);
      expect(k).toBeGreaterThanOrEqual(1);
      for (let i = 0; i < 40; i++) {
        // (corners and faces more often than the inside)
        const f = (): number => { const u = 1.4 * r() - 0.2; return Math.max(0, Math.min(1, u)); };
        const x = q[0] + w * f(), y = q[1] + w * f(), z = q[2] + w * f();
        map.jacobian(x, y, z, P, J);
        n++;
        for (let a = 0; a < 3; a++) {
          const e = Math.max(box[a] - P[a], P[a] - box[a + 3]);
          if (e > 1e-9) { outside++; worstOut = Math.max(worstOut, e / w); }
        }
        const g = (): number => 2 * r() - 1;
        const s = map.stretchAt(x + M * g() * 0.577, y + M * g() * 0.577, z + M * g() * 0.577);
        if (s > k + 1e-9) { steeper++; worstK = Math.max(worstK, s / k); }
      }
      const c = map.toP(q);
      if (w < 0.06) vol.push(((box[3] - box[0]) * (box[4] - box[1]) * (box[5] - box[2])) / ((c[3] - c[0]) * (c[4] - c[1]) * (c[5] - c[2])));
      if (w < 0.06) ks.push(k);
    }
    const med = (a: number[]): number => a.sort((x, y) => x - y)[a.length >> 1];
    console.info(`[near] ${n} samples: ${outside} outside (worst ${worstOut.toExponential(1)} of the box), ${steeper} steeper (worst ${worstK.toFixed(3)}); median volume ${med(vol).toFixed(2)} of the certified, stretch ${med(ks).toFixed(2)} (L = ${map.L.toFixed(2)})`);
    expect(outside).toBe(0);
    expect(steeper).toBe(0);
    expect(med(vol)).toBeLessThan(0.7);
    expect(med(ks)).toBeLessThan(0.6 * map.L);
  }, 60000);
});

describe('cullNear', () => {
  it('keeps the values near a surface and the sign everywhere', () => {
    const r = rng(11), res: Resolver = { tissue: () => 0, label: () => 0 };
    const s = map.support, balls: SdfNode[] = [];
    for (let i = 0; i < 2500; i++) {
      const c = [0, 1, 2].map((a) => s[a] + (s[a + 3] - s[a]) * (i % 2 ? r() : [0.35, 0.75, 0.3][a] + 0.3 * r())) as V3;
      balls.push(S.sphere(c, 0.002 + 0.02 * r()));
    }
    const tree = compile(S.warp(S.union(...balls), 'test-near-body'), res);
    const leaves = (n: CNode | string): number => typeof n === 'string' ? 0 : 'ch' in n ? (Array.isArray(n.ch) ? n.ch : [n.ch]).reduce((t, c) => t + leaves(c as CNode), 0) : 1;
    let signs = 0, values = 0, near = 0, a = 0, b = 0;
    for (const q of boxes(3000, 5)) {
      const w = Math.min(q[3] - q[0], 0.03), m = w * 0.4;
      for (let i = 0; i < 3; i++) q[i + 3] = q[i] + w;
      const t = cullNear(tree, q, m);
      a += leaves(cull(tree, q, m) as CNode);
      b += leaves(t as CNode);
      for (let i = 0; i < 60; i++) {
        const x = q[0] + w * r(), y = q[1] + w * r(), z = q[2] + w * r();
        const d = evalD(tree, x, y, z), e = t === 'EMPTY' ? 1 : t === 'FULL' ? -1 : evalD(t, x, y, z);
        if (d > 0 !== e > 0) signs++;
        // a point of the other sign within the margin: so is the surface
        const u = [r() - 0.5, r() - 0.5, r() - 0.5], h = (m * r()) / Math.hypot(u[0], u[1], u[2]);
        if (evalD(tree, x + u[0] * h, y + u[1] * h, z + u[2] * h) > 0 === d > 0) continue;
        near++;
        if (Math.abs(d - e) > 1e-9) values++;
      }
    }
    console.info(`[near] culled trees: ${a} → ${b} leaves; ${near} points near a surface`);
    expect(near).toBeGreaterThan(1000);
    expect(signs).toBe(0);
    expect(values).toBe(0);
    expect(b).toBeLessThan(0.7 * a);
  }, 60000);
});
