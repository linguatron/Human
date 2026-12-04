/**
 * The batch primitive loops (sdf/evalBatch primBatch: the mesher's hot path) must give exactly the
 * float32-rounded scalar distance (sdf/prims primDist) for every primitive kind — the meshes, the
 * scalar queries (collision, aim) and the CPU renders agree bit for bit. Covers the specialised
 * loops: axis-aligned ellipsoids, boxes (rotated, rounded), ringed tubes (the cosine skipped for
 * segments that cannot win).
 */
import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import { primBatch } from '../src/sdf/evalBatch';
import { primDist } from '../src/sdf/prims';
import { euler, frameY } from '../src/sdf/math';
import type { CNode, CPrim, SdfNode, V3 } from '../src/sdf/types';
import { isCPrim } from '../src/sdf/types';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}
const C = (n: SdfNode) => compile(n, { tissue: () => 0, label: () => 0 });

function leaves(n: CNode, out: CPrim[] = []): CPrim[] {
  if (isCPrim(n)) { out.push(n); return out; }
  const o = n as { ch?: CNode | CNode[]; a?: CNode; b?: CNode };
  if (o.ch) for (const c of Array.isArray(o.ch) ? o.ch : [o.ch]) leaves(c, out);
  if (o.a) leaves(o.a, out);
  if (o.b) leaves(o.b, out);
  return out;
}

describe('primBatch is bit-identical to the scalar primDist (float32)', () => {
  it('every primitive kind, with and without frames, rings and rounding', () => {
    const r = rng(11);
    const R = (a: number, b: number) => a + (b - a) * r();
    const N = 128;
    const X = new Float32Array(N), Y = new Float32Array(N), Z = new Float32Array(N), O = new Float32Array(N);
    const kinds = new Map<string, number>();
    let mismatches = 0;
    for (let t = 0; t < 120; t++) {
      const c: V3 = [R(-0.1, 0.1), R(-0.1, 0.1), R(-0.1, 0.1)];
      const nodes: SdfNode[] = [
        S.ellipsoid(c, [R(0.003, 0.05), R(0.003, 0.05), R(0.003, 0.05)]),
        S.ellipsoid(c, [R(0.003, 0.05), R(0.003, 0.05), R(0.003, 0.05)], { m: euler(R(0, 3), R(0, 3), R(0, 3)) }),
        S.box(c, [R(0.003, 0.04), R(0.003, 0.04), R(0.003, 0.04)], { round: t % 2 ? 0 : 0.002 }),
        S.box(c, [R(0.003, 0.04), R(0.003, 0.04), R(0.003, 0.04)], { m: euler(R(0, 3), R(0, 3), R(0, 3)), round: 0.001 }),
        S.tube([c, [c[0] + 0.03, c[1] + 0.02, c[2]], [c[0] + 0.06, c[1] + 0.01, c[2] + 0.03], [c[0] + 0.1, c[1], c[2] + 0.02]],
          [0.01, 0.012, 0.008, 0.006], { ringAmp: [0, 0.1, -0.15][t % 3], ringPeriod: 0.006 }),
        S.capsule(c, [c[0] + 0.05, c[1], c[2]], 0.01),
        S.sphere(c, 0.02),
        S.cone(c, [c[0], c[1] + 0.05, c[2]], 0.02, 0.005),
        S.torus(c, 0.03, 0.006, { axis: [0, 1, 0] }),
        S.arc(c, 0.03, 0.005, 1.5, { m: frameY([R(-1, 1), 1, R(-1, 1)]) }),
        S.cylinder(c, [c[0], c[1] + 0.05, c[2]], 0.01, { round: 0.002 }),
      ];
      for (const nd of nodes) for (const p of leaves(C(nd))) {
        // points near and far (a quarter three times farther out), the centre exactly once
        for (let i = 0; i < N; i++) {
          const f = i % 4 ? 1 : 3;
          X[i] = c[0] + R(-0.15, 0.15) * f; Y[i] = c[1] + R(-0.15, 0.15); Z[i] = c[2] + R(-0.15, 0.15);
        }
        X[0] = c[0]; Y[0] = c[1]; Z[0] = c[2];
        primBatch(p, X, Y, Z, N, O);
        const key = p.k + ('m' in p && p.m ? '+m' : '') + (p.k === 'tube' && p.ringAmp ? '+ring' : '');
        kinds.set(key, (kinds.get(key) ?? 0) + N);
        for (let i = 0; i < N; i++) if (!Object.is(O[i], Math.fround(primDist(p, X[i], Y[i], Z[i])))) mismatches++;
      }
    }
    expect(mismatches).toBe(0);
    for (const k of ['ellipsoid', 'ellipsoid+m', 'box', 'box+m', 'tube', 'tube+ring', 'capsule', 'sphere', 'cone', 'torus+m', 'arc+m', 'cylinder']) {
      expect(kinds.get(k) ?? 0).toBeGreaterThan(1000);
    }
  });
});
