import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import { BatchEvaluator, CH } from '../src/sdf/evalBatch';
import { primDist } from '../src/sdf/prims';
import type { CPrim } from '../src/sdf/types';

const res = {
  tissue: (k?: string) => (k === 'a' ? 1 : k === 'b' ? 2 : 0),
  label: (k?: string) => (k === 'cavity' ? 7 : k === 'bump' ? 8 : 0),
};

describe('evalInfo keepInside', () => {
  // a cavity with a structure protruding into it (like ossicles in the tympanic cavity)
  const n = compile(S.subtract(
    S.sphere([0, 0, 0], 0.05, { t: 'a', l: 'cavity' }),
    S.sphere([0.04, 0, 0], 0.012, { t: 'b', l: 'bump' }),
  ), res);

  it('reports the nearer subtracted structure by default (surface materials)', () => {
    const i = evalInfo(n, 0.025, 0, 0);
    expect(i.d).toBeLessThan(0);
    expect(i.lid).toBe(8);
  });

  it('keeps the cavity label inside with keepInside (region names)', () => {
    const i = evalInfo(n, 0.025, 0, 0, { d: 0, tid: 0, lid: 0 }, true);
    expect(i.d).toBeLessThan(0);
    expect(i.lid).toBe(7);
    // distance itself is unchanged
    expect(i.d).toBeCloseTo(evalD(n, 0.025, 0, 0), 12);
  });

  it('still reports the subtracted structure outside the result', () => {
    const i = evalInfo(n, 0.04, 0, 0, { d: 0, tid: 0, lid: 0 }, true);
    expect(i.d).toBeGreaterThan(0);
    expect(i.lid).toBe(8);
  });
});

describe('ellipsoid far field', () => {
  // a thin plate (like a nail or the palate): iq's approximation underestimates far from it
  const plate = compile(S.ellipsoid([0, 0, 0], [0.008, 0.006, 0.0006]), res) as CPrim;

  it('is never below |p| − rmax outside, and unchanged on/inside the surface', () => {
    for (const p of [[0.5, 0.001, 0.0002], [0.2, 0.15, 0.001], [0.03, 0, 0.0001], [0, 0, 0.3]]) {
      const d = primDist(plate, p[0], p[1], p[2]);
      expect(d).toBeGreaterThanOrEqual(Math.hypot(p[0], p[1], p[2]) - 0.008 - 1e-12);
    }
    expect(Math.abs(primDist(plate, 0.008, 0, 0))).toBeLessThan(1e-9);
    expect(primDist(plate, 0, 0, 0)).toBeLessThan(0);
  });

  it('scalar and batch evaluators agree', () => {
    const ch = new Float32Array(3 * CH);
    const be = new BatchEvaluator(ch);
    const N = 64;
    const X = new Float32Array(N), Y = new Float32Array(N), Z = new Float32Array(N), out = new Float32Array(N);
    for (let i = 0; i < N; i++) { X[i] = (i - 32) * 0.004; Y[i] = 0.0007 * (i % 5); Z[i] = 0.0003 * (i % 3); }
    be.dist(plate, X, Y, Z, N, out);
    for (let i = 0; i < N; i++) expect(out[i]).toBeCloseTo(evalD(plate, X[i], Y[i], Z[i]), 5);
  });
});
