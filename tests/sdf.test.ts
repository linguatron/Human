import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import { evalD, evalInfo, gradient } from '../src/sdf/evalScalar';
import { BatchEvaluator, CH } from '../src/sdf/evalBatch';
import { prune, EMPTY, FULL } from '../src/sdf/prune';
import type { Box, CNode, SdfNode } from '../src/sdf/types';
import { frameY } from '../src/sdf/math';

const res = { tissue: (k?: string) => (k === 'b' ? 2 : k === 'a' ? 1 : 0), label: (k?: string) => (k === 'L' ? 5 : 0) };
const C = (n: SdfNode) => compile(n, res);

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

const scene: SdfNode = S.subtract(
  S.smooth(0.01,
    S.sphere([0, 0, 0], 0.1, { t: 'a' }),
    S.capsule([0.05, 0, 0], [0.2, 0.05, 0], 0.03, { t: 'b' }),
    S.ellipsoid([0, 0.1, 0], [0.05, 0.02, 0.03], { m: frameY([1, 1, 0]) }),
    S.tube([[0, -0.1, 0], [0.05, -0.15, 0.02], [0.1, -0.2, 0], [0.12, -0.25, 0.01], [0.15, -0.3, 0], [0.16, -0.32, 0], [0.18, -0.35, 0], [0.2, -0.38, 0]], 0.02, { ringAmp: -0.1, ringPeriod: 0.01 }),
    S.torus([0, 0, 0.1], 0.05, 0.01, { axis: [0, 0, 1] }),
    S.arc([0, 0.1, 0.1], 0.04, 0.008, 1.2),
    S.box([0, -0.05, -0.1], [0.03, 0.02, 0.01], { round: 0.005 }),
    S.cylinder([0, 0, -0.1], [0, 0.1, -0.15], 0.01),
    S.cone([-0.1, 0, 0], [-0.2, 0.05, 0], 0.03, 0.01),
  ),
  S.shell(S.sphere([0.0, 0, 0.0], 0.06, { t: 'b', l: 'L' }), 0.005),
  0.002,
);

describe('primitives', () => {
  it('sphere / capsule distances', () => {
    const n = C(S.sphere([0, 0, 0], 1));
    expect(evalD(n, 2, 0, 0)).toBeCloseTo(1);
    expect(evalD(n, 0, 0, 0)).toBeCloseTo(-1);
    const c = C(S.capsule([0, 0, 0], [0, 1, 0], 0.5));
    expect(evalD(c, 1, 0.5, 0)).toBeCloseTo(0.5);
    expect(evalD(c, 0, 2, 0)).toBeCloseTo(0.5);
  });
  it('mirrorX mirrors geometry', () => {
    const n = C(S.mirrorX(S.ellipsoid([0.1, 0.2, 0.3], [0.05, 0.02, 0.03], { m: frameY([1, 1, 0.3]) })));
    const m = C(S.ellipsoid([0.1, 0.2, 0.3], [0.05, 0.02, 0.03], { m: frameY([1, 1, 0.3]) }));
    const r = rng(1);
    for (let i = 0; i < 200; i++) {
      const x = r() * 0.4 - 0.2, y = r() * 0.4, z = r() * 0.6;
      expect(evalD(n, -x, y, z)).toBeCloseTo(evalD(m, x, y, z), 6);
    }
  });
  it('gradient points outward', () => {
    const n = C(S.sphere([0, 0, 0], 1));
    const g = gradient(n, 2, 0, 0);
    expect(g[0]).toBeCloseTo(1, 3);
  });
});

describe('compiled scene', () => {
  const n = C(scene);
  it('bounds contain all negative samples', () => {
    const r = rng(7);
    for (let i = 0; i < 4000; i++) {
      const x = r() * 0.8 - 0.4, y = r() * 0.9 - 0.5, z = r() * 0.6 - 0.3;
      if (evalD(n, x, y, z) < 0) {
        expect(x >= n.bb[0] && x <= n.bb[3] && y >= n.bb[1] && y <= n.bb[4] && z >= n.bb[2] && z <= n.bb[5]).toBe(true);
      }
    }
  });
  it('carved surface takes subtracted tissue/label', () => {
    const info = evalInfo(n, 0.064, 0, 0);
    expect(info.lid).toBe(5);
    expect(info.tid).toBe(2);
  });
  it('batch evaluation matches scalar', () => {
    const r = rng(3);
    const N = 2000;
    const X = new Float32Array(N), Y = new Float32Array(N), Z = new Float32Array(N);
    for (let i = 0; i < N; i++) { X[i] = r() * 0.6 - 0.3; Y[i] = r() * 0.8 - 0.45; Z[i] = r() * 0.4 - 0.2; }
    const be = new BatchEvaluator(new Float32Array(3 * CH).fill(0.5));
    const D = new Float32Array(N);
    be.dist(n, X, Y, Z, N, D);
    const D2 = new Float32Array(N), Cc = new Float32Array(N * CH), T = new Float32Array(N);
    be.mat(n, X, Y, Z, N, D2, Cc, T);
    for (let i = 0; i < N; i++) {
      const s = evalD(n, X[i], Y[i], Z[i]);
      // scalar eval culls by bounding boxes; far from surfaces approximate primitives
      // (ellipsoids) may differ slightly — only the near-surface band must match exactly
      expect(Math.sign(D[i])).toBe(Math.sign(s));
      if (Math.abs(s) < 0.02) {
        expect(Math.abs(D[i] - s)).toBeLessThan(1e-4);
        expect(Math.abs(D2[i] - s)).toBeLessThan(1e-4);
      }
    }
  });
  it('pruning preserves values near the surface and sign everywhere', () => {
    const r = rng(11);
    for (let b = 0; b < 60; b++) {
      const cx = r() * 0.5 - 0.25, cy = r() * 0.7 - 0.4, cz = r() * 0.3 - 0.15, h = 0.005 + r() * 0.05;
      const box: Box = [cx - h, cy - h, cz - h, cx + h, cy + h, cz + h];
      const margin = h * 0.2;
      const p = prune(n, box, margin);
      for (let i = 0; i < 200; i++) {
        const x = cx + (r() * 2 - 1) * h, y = cy + (r() * 2 - 1) * h, z = cz + (r() * 2 - 1) * h;
        const full = evalD(n, x, y, z);
        if (p === EMPTY) { expect(full).toBeGreaterThan(0); continue; }
        if (p === FULL) { expect(full).toBeLessThan(0); continue; }
        const pv = evalD(p as CNode, x, y, z);
        expect(Math.sign(pv) === Math.sign(full) || Math.abs(full) < 1e-6).toBe(true);
        if (Math.abs(full) < margin * 0.5) expect(Math.abs(pv - full)).toBeLessThan(1e-5);
      }
    }
  });
});
