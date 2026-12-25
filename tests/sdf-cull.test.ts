/**
 * Bounding-box culling in the scalar evaluator must be EXACT: skipping a child is only allowed when
 * evaluating it could not change the result. Approximate distances (ellipsoids), intersections and
 * long smooth-union chains can be smaller than the distance to their bounding box, so the culling
 * bound must account for that (regression: hair-thin field jumps on the body hull).
 */
import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import { evalD, evalInfo, evalBelow, BELOW_SLACK, smin, smax } from '../src/sdf/evalScalar';
import { primDist, dispValue } from '../src/sdf/prims';
import { prune } from '../src/sdf/prune';
import { warpMapOf } from '../src/sdf/restMap';
import { frameY, frameZ } from '../src/sdf/math';
import type { Box, CNode, SdfNode, V3 } from '../src/sdf/types';
import { isCPrim } from '../src/sdf/types';

const res = { tissue: (k?: string) => (k === 'b' ? 2 : k === 'a' ? 1 : 0), label: () => 0 };
const C = (n: SdfNode) => compile(n, res);

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

/** Reference: the same field without any culling (displacement where |d| <= 4|amp|, as the batch evaluators). */
function ref(n: CNode, x: number, y: number, z: number): number {
  if (isCPrim(n)) return primDist(n, x, y, z);
  switch (n.op) {
    case 'union': {
      let b = ref(n.ch[0], x, y, z);
      for (let i = 1; i < n.ch.length; i++) { const d = ref(n.ch[i], x, y, z); b = n.k > 0 ? smin(b, d, n.k) : Math.min(b, d); }
      return b;
    }
    case 'inter': {
      let b = ref(n.ch[0], x, y, z);
      for (let i = 1; i < n.ch.length; i++) { const d = ref(n.ch[i], x, y, z); b = n.k > 0 ? smax(b, d, n.k) : Math.max(b, d); }
      return b;
    }
    case 'sub': { const a = ref(n.a, x, y, z), b = -ref(n.b, x, y, z); return n.k > 0 ? smax(a, b, n.k) : Math.max(a, b); }
    case 'shell': return Math.abs(ref(n.ch, x, y, z)) - n.t;
    case 'offset': return ref(n.ch, x, y, z) - n.r;
    case 'neg': return -ref(n.ch, x, y, z);
    case 'disp': {
      const d = ref(n.ch, x, y, z);
      if (Math.abs(d) > Math.abs(n.amp) * 4 + 1e-9) return d;
      return d - n.amp * dispValue(n.fn, x, y, z, n.freq, n.axis[0], n.axis[1], n.axis[2], n.seed, d, n.amp);
    }
    case 'warp': {
      const p = [0, 0, 0];
      const m = warpMapOf(n);
      m.apply(x, y, z, p, 0);
      return m.scale(x, y, z, ref(n.ch, p[0], p[1], p[2]), n.s);
    }
  }
}

function randomEllipsoids(r: () => number, n: number, spread: number, tissue?: string): SdfNode[] {
  const out: SdfNode[] = [];
  for (let i = 0; i < n; i++) {
    const c: V3 = [(r() - 0.5) * spread, (r() - 0.5) * spread, (r() - 0.5) * spread];
    // strongly eccentric, arbitrarily rotated
    const rr: V3 = [0.002 + r() * 0.04, 0.001 + r() * 0.006, 0.002 + r() * 0.03];
    out.push(S.ellipsoid(c, rr, { m: frameY([r() - 0.5, r() - 0.5, r() - 0.5], [r() - 0.5, 0.3, r() - 0.5]), t: tissue }));
  }
  return out;
}

function check(n: CNode, r: () => number, box: Box, samples: number, nearOnly = 0): number {
  let worst = 0;
  const info = { d: 0, tid: 0, lid: 0 };
  for (let i = 0; i < samples; i++) {
    const x = box[0] + r() * (box[3] - box[0]), y = box[1] + r() * (box[4] - box[1]), z = box[2] + r() * (box[5] - box[2]);
    const want = ref(n, x, y, z);
    if (nearOnly && Math.abs(want) > nearOnly) continue;
    const got = evalD(n, x, y, z);
    worst = Math.max(worst, Math.abs(got - want));
    evalInfo(n, x, y, z, info);
    worst = Math.max(worst, Math.abs(info.d - want));
  }
  return worst;
}

describe('scalar evaluator culling is exact', () => {
  it('smooth unions of eccentric rotated ellipsoids (BVH groups)', () => {
    const r = rng(5);
    const n = C(S.smooth(0.009, S.sphere([0, 0, 0], 0.03), ...randomEllipsoids(r, 60, 0.3)));
    expect(check(n, r, [-0.25, -0.25, -0.25, 0.25, 0.25, 0.25], 20000)).toBeLessThan(1e-12);
  });

  it('hard union of a near surface and a far eccentric ellipsoid inside a smooth union', () => {
    // the regression pattern from the hull: smooth(k, near, union(ellipsoid, ellipsoid))
    const r = rng(9);
    const ell = (c: V3, rr: V3, dir: V3) => S.ellipsoid(c, rr, { m: frameZ(dir) });
    const n = C(S.smooth(0.009,
      S.sphere([0, 0, 0], 0.05),
      S.union(ell([0.075, 0.02, 0], [0.004, 0.03, 0.012], [1, 1, 0]), ell([0.08, -0.02, 0.01], [0.002, 0.025, 0.01], [1, -1, 0.3])),
      ...randomEllipsoids(r, 12, 0.25),
    ));
    expect(check(n, r, [-0.15, -0.15, -0.15, 0.15, 0.15, 0.15], 30000)).toBeLessThan(1e-12);
  });

  it('long smooth-union chains (blend deeper than k/4)', () => {
    const r = rng(13);
    // many nearly coincident children: the chained smooth min drops up to ~k below their minimum
    const kids: SdfNode[] = [];
    for (let i = 0; i < 40; i++) kids.push(S.sphere([(r() - 0.5) * 0.004, (r() - 0.5) * 0.004, (r() - 0.5) * 0.004], 0.01));
    const n = C(S.smooth(0.002, S.sphere([0.03, 0, 0], 0.012), S.smooth(0.02, ...kids), S.sphere([-0.03, 0, 0], 0.012)));
    expect(check(n, r, [-0.08, -0.08, -0.08, 0.08, 0.08, 0.08], 20000)).toBeLessThan(1e-12);
  });

  it('intersections and subtractions of eccentric shapes', () => {
    const r = rng(17);
    const n = C(S.smooth(0.006,
      S.sphere([0, 0, 0], 0.02),
      S.inter(S.box([0.05, 0, 0], [0.04, 0.004, 0.04]), S.box([0, 0.05, 0], [0.004, 0.04, 0.04])),
      S.subtract(S.sphere([0, -0.05, 0], 0.03), S.union(...randomEllipsoids(r, 8, 0.12)), 0.004),
      S.subtract(S.box([0.06, 0.06, 0], [0.02, 0.02, 0.02]), S.ellipsoid([0.06, 0.06, 0.02], [0.03, 0.002, 0.012], { m: frameY([1, 1, 1]) })),
      S.shell(S.union(...randomEllipsoids(r, 6, 0.15)), 0.002),
      S.offset(S.union(...randomEllipsoids(r, 6, 0.15)), 0.003),
      S.disp(S.union(...randomEllipsoids(r, 6, 0.15)), 'noise', 0.001, 300),
    ));
    expect(check(n, r, [-0.12, -0.12, -0.12, 0.12, 0.12, 0.12], 30000)).toBeLessThan(1e-12);
  });

  it('pruned trees stay consistent with their bounds near the surface', () => {
    const r = rng(23);
    const n = C(S.smooth(0.006,
      S.sphere([0, 0, 0], 0.02),
      S.inter(S.union(...randomEllipsoids(r, 10, 0.1)), S.sphere([0, 0, 0], 0.06), S.box([0, 0, 0], [0.05, 0.05, 0.05])),
      ...randomEllipsoids(r, 10, 0.12),
    ));
    for (let b = 0; b < 30; b++) {
      const c: V3 = [(r() - 0.5) * 0.1, (r() - 0.5) * 0.1, (r() - 0.5) * 0.1];
      const h = 0.005 + r() * 0.02, m = h * 0.3;
      const q: Box = [c[0] - h, c[1] - h, c[2] - h, c[0] + h, c[1] + h, c[2] + h];
      const p = prune(n, q, m);
      if (typeof p === 'string') continue;
      // culling inside the pruned tree must agree with the pruned tree's own exhaustive value
      expect(check(p, r, q, 400)).toBeLessThan(1e-12);
    }
  });
});

describe('evalBelow: branch and bound for min-queries over several trees', () => {
  // layer-like trees: (hard union of parts) − shared lumens, smooth parts inside, intersections
  function layers(r: () => number): CNode[] {
    const lumens = S.union(
      S.tube([[-0.1, -0.05, 0], [0, 0, 0.01], [0.1, 0.04, 0]], [0.012, 0.01, 0.014]),
      S.capsule([0, -0.1, -0.05], [0, 0.1, -0.04], 0.008),
    );
    const out: CNode[] = [];
    for (let l = 0; l < 4; l++) {
      const parts: SdfNode[] = [
        S.smooth(0.004 + 0.01 * r(), ...randomEllipsoids(r, 6, 0.2)),
        S.inter(S.union(...randomEllipsoids(r, 5, 0.2)), S.sphere([(r() - 0.5) * 0.1, 0, 0], 0.08), S.box([0, 0, 0], [0.1, 0.06, 0.1])),
        S.subtract(S.sphere([(r() - 0.5) * 0.2, (r() - 0.5) * 0.2, 0], 0.03), S.ellipsoid([0, 0, 0], [0.01, 0.03, 0.02]), 0.003),
        ...randomEllipsoids(r, 20, 0.25),
        S.offset(S.capsule([(r() - 0.5) * 0.2, -0.1, 0], [(r() - 0.5) * 0.2, 0.1, 0.02], 0.004), 0.002),
      ];
      out.push(C(S.subtract(S.union(...parts), S.offset(lumens, l === 0 ? 0.002 : 0))));
    }
    return out;
  }

  it('exact below the cap, ≥ the threshold otherwise; min over trees bit-identical to evalD', () => {
    const r = rng(41);
    const roots = layers(r);
    let checked = 0;
    for (let i = 0; i < 6000; i++) {
      const x = (r() - 0.5) * 0.3, y = (r() - 0.5) * 0.3, z = (r() - 0.5) * 0.3;
      // min-query in a varying order (AnatomyRuntime.free starts with the last winner)
      const o = i % roots.length;
      let want = Infinity;
      for (const n of roots) want = Math.min(want, evalD(n, x, y, z));
      let best = evalD(roots[o], x, y, z);
      for (let j = 0; j < roots.length; j++) {
        if (j === o) continue;
        const d = evalBelow(roots[j], x, y, z, best + BELOW_SLACK);
        if (d < best) best = d;
      }
      expect(Object.is(best, want)).toBe(true);
      // single tree against thresholds right at / around its value
      const n = roots[i % roots.length], e = evalD(n, x, y, z);
      for (const c of [e, e + 1e-15, e - 1e-15, e + 1e-4, e - 1e-4, e + 0.02 * r(), e - 0.02 * r()]) {
        const v = evalBelow(n, x, y, z, c + BELOW_SLACK);
        if (e < c) expect(Object.is(v, e)).toBe(true);
        else expect(v).toBeGreaterThanOrEqual(c);
        checked++;
      }
    }
    expect(checked).toBe(42000);
  });
});

describe('cached bounds', () => {
  it('are invisible to structured clone (worker messages) and to prune() copies', () => {
    const r = rng(47);
    const n = C(S.smooth(0.004, S.sphere([0, 0, 0], 0.02), ...randomEllipsoids(r, 30, 0.2)));
    for (let i = 0; i < 200; i++) evalD(n, (r() - 0.5) * 0.3, (r() - 0.5) * 0.3, (r() - 0.5) * 0.3);
    const json = JSON.stringify(structuredClone(n));
    expect(json.includes('"cb"')).toBe(false);
    expect(json.includes('"cs"')).toBe(false);
    expect(JSON.stringify(n)).toBe(json);
    const p = prune(n, [-0.02, -0.02, -0.02, 0.02, 0.02, 0.02], 0.004);
    if (typeof p !== 'string') expect(Object.keys(p)).not.toContain('cb');
  });
});

describe('frames that are not rotations', () => {
  // a module built an ellipsoid frame from non-orthogonal axes (rows not orthonormal): the solid
  // is still an ellipsoid, but its box and distance bounds assumed a rotation (field jumps of 9 cm)
  const sheared = [0.8, 0.3, -0.5, 0.6, 0.8, 0.04, -0.46, 0.29, 0.84] as unknown as import('../src/sdf/types').M3;

  it('ellipsoids are re-expressed by their principal axes (same solid, rotation frame)', () => {
    const c: V3 = [0.01, -0.02, 0.03], rr: V3 = [0.012, 0.009, 0.0042];
    const n = C(S.ellipsoid(c, rr, { m: sheared }));
    if (!isCPrim(n) || n.k !== 'ellipsoid') throw new Error('expected an ellipsoid leaf');
    const m = n.m!;
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        const d = m[i * 3] * m[j * 3] + m[i * 3 + 1] * m[j * 3 + 1] + m[i * 3 + 2] * m[j * 3 + 2];
        expect(d).toBeCloseTo(i === j ? 1 : 0, 9);
      }
    const r = rng(41);
    let checked = 0;
    for (let i = 0; i < 20000; i++) {
      const x = c[0] + (r() - 0.5) * 0.06, y = c[1] + (r() - 0.5) * 0.06, z = c[2] + (r() - 0.5) * 0.06;
      const dx = x - c[0], dy = y - c[1], dz = z - c[2];
      const lx = (sheared[0] * dx + sheared[1] * dy + sheared[2] * dz) / rr[0];
      const ly = (sheared[3] * dx + sheared[4] * dy + sheared[5] * dz) / rr[1];
      const lz = (sheared[6] * dx + sheared[7] * dy + sheared[8] * dz) / rr[2];
      const k0 = Math.hypot(lx, ly, lz);
      if (Math.abs(k0 - 1) < 1e-6) continue;
      const d = evalD(n, x, y, z);
      expect(d < 0).toBe(k0 < 1);
      if (d < 0) {
        checked++;
        expect(x >= n.bb[0] && x <= n.bb[3] && y >= n.bb[1] && y <= n.bb[4] && z >= n.bb[2] && z <= n.bb[5]).toBe(true);
      }
    }
    expect(checked).toBeGreaterThan(100);
  });

  it('sheared boxes / tori / arcs get correct boxes and exact culling', () => {
    const r = rng(43);
    const kids: SdfNode[] = [S.sphere([0, 0, 0], 0.02)];
    for (let i = 0; i < 12; i++) {
      const c: V3 = [(r() - 0.5) * 0.15, (r() - 0.5) * 0.15, (r() - 0.5) * 0.15];
      const m = sheared.map((v) => v * (0.7 + r() * 0.6)) as unknown as import('../src/sdf/types').M3;
      kids.push(i % 3 === 0 ? S.box(c, [0.01, 0.004, 0.008], { m }) : i % 3 === 1 ? S.torus(c, 0.01, 0.002, { m }) : S.arc(c, 0.012, 0.002, 1.2, { m }));
      kids.push(S.ellipsoid(c, [0.002 + r() * 0.01, 0.001 + r() * 0.004, 0.003], { m }));
    }
    const n = C(S.smooth(0.006, ...kids));
    expect(check(n, r, [-0.15, -0.15, -0.15, 0.15, 0.15, 0.15], 20000)).toBeLessThan(1e-12);
    const h = C(S.union(...kids));
    for (let i = 0; i < 20000; i++) {
      const x = (r() - 0.5) * 0.3, y = (r() - 0.5) * 0.3, z = (r() - 0.5) * 0.3;
      if (ref(h, x, y, z) < 0) expect(x >= h.bb[0] && x <= h.bb[3] && y >= h.bb[1] && y <= h.bb[4] && z >= h.bb[2] && z <= h.bb[5]).toBe(true);
    }
  });
});

describe('scalar evaluator culling on the real anatomy', () => {
  it('matches the exhaustive field near the hull (incl. the hair-line spot at x=0.0556, z=0.067)', async () => {
    const { MODULES } = await import('../src/anatomy/modules/index');
    const { buildAnatomy } = await import('../src/anatomy/registry');
    const { BatchEvaluator, CH } = await import('../src/sdf/evalBatch');
    const A = buildAnatomy(MODULES);
    const roots: CNode[] = [];
    if (A.hull) roots.push(A.hull);
    if (A.lumens) roots.push(A.lumens);
    for (const L of Object.values(A.layers)) if (L.root) roots.push(L.root);
    const r = rng(31);
    const P: number[] = [];
    for (let i = 0; i <= 60; i++) P.push(0.0556, 1.665 + (0.003 * i) / 60, 0.067);
    for (let i = 0; i < 60; i++) P.push(0.05 + r() * 0.012, 1.66 + r() * 0.012, 0.06 + r() * 0.014);
    // random points within 2 cm of the skin
    for (let tries = 0; P.length < 3 * 400 && tries < 20000; tries++) {
      const x = (r() - 0.5) * 0.8, y = r() * 1.9, z = (r() - 0.5) * 0.5;
      if (A.hull && Math.abs(ref(A.hull, x, y, z)) < 0.02) P.push(x, y, z);
    }
    const info = { d: 0, tid: 0, lid: 0 };
    let worst = 0;
    for (const root of roots) {
      for (let i = 0; i < P.length; i += 3) {
        const want = ref(root, P[i], P[i + 1], P[i + 2]);
        worst = Math.max(worst, Math.abs(evalD(root, P[i], P[i + 1], P[i + 2]) - want));
        evalInfo(root, P[i], P[i + 1], P[i + 2], info);
        worst = Math.max(worst, Math.abs(info.d - want));
      }
    }
    expect(worst).toBeLessThan(1e-12);
    // the meshing evaluator (no culling, float32 coordinates) agrees with the scalar one
    const n = P.length / 3;
    const X = new Float32Array(n), Y = new Float32Array(n), Z = new Float32Array(n), D = new Float32Array(n);
    for (let i = 0; i < n; i++) { X[i] = P[3 * i]; Y[i] = P[3 * i + 1]; Z[i] = P[3 * i + 2]; }
    const be = new BatchEvaluator(new Float32Array(A.tissues.length * CH));
    let bw = 0;
    for (const root of roots.slice(0, 3)) {
      be.dist(root, X, Y, Z, n, D);
      for (let i = 0; i < n; i++) {
        const d = evalD(root, X[i], Y[i], Z[i]);
        if (Math.abs(d) < 0.01) bw = Math.max(bw, Math.abs(D[i] - d));
      }
    }
    expect(bw).toBeLessThan(2e-6);
  }, 60000);
});
