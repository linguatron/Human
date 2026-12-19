/**
 * The fitted rest map type (src/sdf/restMapFitted.ts, class FittedMap in src/sdf/restMap.ts):
 *  - parity with the offline Python reference (asset.py / bsmap.py of the fit) on random points: M ≤ 1e-6 m
 *    (in practice ~1e-16), J_M, kmin;
 *  - C2: J_M and its one-sided second derivatives agree across the cell faces of every B-spline level;
 *  - kmin(x, r) is continuous and a lower bound of 1 / σ_max(J_M(y)) for every |y − x| ≤ r;
 *  - the certified bounds (BoundPyramid on the baked cells) hold the sampled ‖J‖, σ_min, ‖J − I‖;
 *  - W = M⁻¹ by double-precision Newton (restForward) round trips to ≤ 1e-12 m;
 *  - transport: a worker_threads thread that imports only the SDF modules rebuilds the map from its spec (the type
 *    is built into restMap.ts), and compiled trees carry only the map id (structured-clone payload);
 *  - loaders: Node (fs + zlib) and the browser path (DecompressionStream) give the same registered map.
 * Fixtures: tests/fixtures/restmap/restmap-mini.* (a small synthetic map written by the fit's asset writer, with its
 * Python reference values). The real body map (≈ MB, not in the repo) is checked too when HUMAN_RESTMAP_DIR (default:
 * the fit's scratch output) holds restmap.bin and restmap.ref.json/.f64.
 */
import { describe, it, expect, afterAll } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { serialize } from 'node:v8';
import { Worker } from 'node:worker_threads';
import * as S from '../src/sdf/build';
import { compile, type Resolver } from '../src/sdf/compile';
import { evalD } from '../src/sdf/evalScalar';
import { symEigen3 } from '../src/sdf/math';
import type { Box, CNode, M3, V3 } from '../src/sdf/types';
import {
  FittedMap, getRestMap, registerRestMap, restForward, restMapSpecs, unregisterRestMap, withWarpEstimate, type RestMap,
} from '../src/sdf/restMap';
import { decodeFitted, type FittedData } from '../src/sdf/restMapFitted';
import { registerFittedBytes } from '../src/sdf/restMapLoad';
import { loadRestMapFile, readRestMapFile, restMapSpecFile } from '../tools/restmap/node';

const HERE = dirname(fileURLToPath(import.meta.url));
const FIX = join(HERE, 'fixtures/restmap');
const BODY_DIR = process.env.HUMAN_RESTMAP_DIR ?? '/private/tmp/claude-501/-Users-agent-p-Human/70cf1a38-486b-42c7-ac52-65e56f9f2307/scratchpad/fit2/asset';
const HAS_BODY = existsSync(join(BODY_DIR, 'restmap.bin')) && existsSync(join(BODY_DIR, 'restmap.ref.json'));

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

interface Ref { n: number; radii: number[]; rows: Float64Array; cols: number }
function readRef(dir: string, name: string): Ref {
  const meta = JSON.parse(readFileSync(join(dir, `${name}.ref.json`), 'utf8')) as { n: number; radii: number[] };
  const b = readFileSync(join(dir, `${name}.ref.f64`));
  const rows = new Float64Array(new Uint8Array(b).buffer);
  const cols = 15 + meta.radii.length;
  expect(rows.length).toBe(meta.n * cols);
  return { n: meta.n, radii: meta.radii, rows, cols };
}

const mini = loadRestMapFile('test-fitted-mini', join(FIX, 'restmap-mini.bin')) as FittedMap;
const miniRef = readRef(FIX, 'restmap-mini');
const body = HAS_BODY ? (loadRestMapFile('test-fitted-body', join(BODY_DIR, 'restmap.bin')) as FittedMap) : null;
const bodyRef = HAS_BODY ? readRef(BODY_DIR, 'restmap') : null;
const CASES: [string, FittedMap, Ref][] = [['mini', mini, miniRef]];
if (body && bodyRef) CASES.push(['body', body, bodyRef]);

afterAll(() => {
  unregisterRestMap('test-fitted-mini');
  unregisterRestMap('test-fitted-body');
});

const jac = (m: RestMap, x: number, y: number, z: number): number[] => {
  const J = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  m.jacobian(x, y, z, [0, 0, 0], J);
  return J;
};
/** Singular values (descending) of a row-major 3×3 matrix. */
function svd3(J: ArrayLike<number>): [number, number, number] {
  const A = [0, 0, 0, 0, 0, 0, 0, 0, 0] as M3;
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) A[i * 3 + j] = J[i * 3] * J[j * 3] + J[i * 3 + 1] * J[j * 3 + 1] + J[i * 3 + 2] * J[j * 3 + 2];
  const v = [...symEigen3(A).val].map((e) => Math.sqrt(Math.max(0, e))).sort((a, b) => b - a);
  return [v[0], v[1], v[2]];
}
const inBox = (b: Box, p: readonly number[]) => p[0] >= b[0] && p[0] <= b[3] && p[1] >= b[1] && p[1] <= b[4] && p[2] >= b[2] && p[2] <= b[5];

describe('fitted rest map: the asset and the Python reference', () => {
  it.each(CASES)('%s: M, J_M and kmin equal the Python reference (M ≤ 1e-6 m)', (_n, map, ref) => {
    let eM = 0, eJ = 0, eK = 0;
    const o = [0, 0, 0];
    for (let i = 0; i < ref.n; i++) {
      const r = ref.rows.subarray(i * ref.cols, (i + 1) * ref.cols);
      map.apply(r[0], r[1], r[2], o, 0);
      eM = Math.max(eM, Math.hypot(o[0] - r[3], o[1] - r[4], o[2] - r[5]));
      const J = jac(map, r[0], r[1], r[2]);
      for (let k = 0; k < 9; k++) eJ = Math.max(eJ, Math.abs(J[k] - r[6 + k]));
      ref.radii.forEach((rad, q) => { eK = Math.max(eK, Math.abs(map.kmin(r[0], r[1], r[2], rad) - r[15 + q])); });
    }
    expect(eM).toBeLessThanOrEqual(1e-6);
    expect(eM).toBeLessThan(1e-13); // the same coefficients, the same double arithmetic
    expect(eJ).toBeLessThan(1e-9);
    expect(eK).toBeLessThan(1e-12);
  });

  it('decodes the header; rejects foreign or gzipped bytes; identity outside the support', () => {
    const d = mini.data;
    expect(d.levels.length).toBe(2);
    expect(d.header.format).toBe('human-restmap');
    expect(mini.support).toEqual(d.support);
    expect(() => decodeFitted(new Uint8Array(64))).toThrow(/magic/);
    expect(() => decodeFitted(new Uint8Array(readFileSync(join(FIX, 'restmap-mini.bin'))))).toThrow(/magic/); // still gzipped
    expect(() => registerRestMap({ id: 'no-buf', type: 'fitted' })).toThrow(/asset bytes/);
    const s = d.support, o = [0, 0, 0];
    for (const p of [[s[0] - 1e-3, 0, 0], [0, s[4] + 0.2, 0], [1, 2, 3]] as V3[]) {
      mini.apply(p[0], p[1], p[2], o, 0);
      expect(o).toEqual(p);
      expect(jac(mini, p[0], p[1], p[2])).toEqual([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    }
  });
});

describe('fitted rest map: smoothness', () => {
  it.each(CASES)('%s: C2 — J_M and its one-sided second derivatives agree across the cell faces of every level', (_n, map) => {
    const d: FittedData = map.data;
    const r = rng(7);
    let jumpJ = 0, jumpH = 0, scaleH = 0;
    const e = 1e-6;
    for (const L of d.levels) {
      for (let s = 0; s < 150; s++) {
        // a random point of the level's own region, snapped onto a cell face along axis a
        const a = s % 3;
        const p = [0, 1, 2].map((k) => L.o[k] + (1 + r() * (L.n[k] - 3)) * L.h);
        p[a] = L.o[a] + Math.round((p[a] - L.o[a]) / L.h) * L.h;
        const at = (t: number) => { const q = [...p]; q[a] += t; return jac(map, q[0], q[1], q[2]); };
        const J0m = at(-1e-12), J0p = at(1e-12);
        // the Jacobian is quadratic along a inside a cell: the one-sided 3-point formulas are exact
        const Jp1 = at(e), Jp2 = at(2 * e), Jm1 = at(-e), Jm2 = at(-2 * e);
        for (let k = 0; k < 9; k++) {
          jumpJ = Math.max(jumpJ, Math.abs(J0p[k] - J0m[k]));
          const Hp = (-3 * J0p[k] + 4 * Jp1[k] - Jp2[k]) / (2 * e), Hm = (3 * J0m[k] - 4 * Jm1[k] + Jm2[k]) / (2 * e);
          jumpH = Math.max(jumpH, Math.abs(Hp - Hm));
          scaleH = Math.max(scaleH, Math.abs(Hp));
        }
      }
    }
    expect(jumpJ).toBeLessThan(1e-9); // C1
    // C2: second derivatives agree to rounding (a trilinear map jumps by O(scaleH) here)
    expect(jumpH).toBeLessThan(1e-3 * Math.max(1, scaleH));
    expect(scaleH).toBeGreaterThan(0.01);
  });
});

describe('fitted rest map: bounds and the local σ field', () => {
  it.each(CASES)('%s: kmin(x, r) ≤ 1 / σ_max(J_M(y)) for every |y − x| ≤ r, and kmin is continuous', (_n, map) => {
    const d = map.data, r = rng(19);
    const K0 = d.kmin[0];
    const box: Box = [K0.o[0], K0.o[1], K0.o[2], K0.o[0] + K0.g * (K0.n[0] - 1), K0.o[1] + K0.g * (K0.n[1] - 1), K0.o[2] + K0.g * (K0.n[2] - 1)];
    let tight = Infinity, checked = 0;
    const N = map === mini ? 400 : 150;
    for (let s = 0; s < N; s++) {
      const x = [0, 1, 2].map((k) => box[k] - 0.02 + r() * (box[k + 3] - box[k] + 0.04));
      for (const K of d.kmin) {
        const k = map.kmin(x[0], x[1], x[2], K.r);
        expect(k).toBeGreaterThan(0);
        expect(k).toBeLessThanOrEqual(1);
        // k is also the value for any smaller radius than this level's
        expect(map.kmin(x[0], x[1], x[2], K.r * 0.99)).toBeGreaterThanOrEqual(k - (K === d.kmin[0] ? 0 : 1));
        let worst = Infinity;
        for (let t = 0; t < 24; t++) {
          let v = [r() - 0.5, r() - 0.5, r() - 0.5];
          const l = Math.hypot(v[0], v[1], v[2]) || 1, rad = K.r * (t < 8 ? 1 : Math.cbrt(r()));
          v = v.map((c) => (c / l) * rad);
          const J = jac(map, x[0] + v[0], x[1] + v[1], x[2] + v[2]);
          worst = Math.min(worst, 1 / svd3(J)[0]);
          checked++;
        }
        expect(k).toBeLessThanOrEqual(worst * (1 + 1e-12));
        tight = Math.min(tight, worst - k);
      }
    }
    expect(checked).toBeGreaterThan(1000);
    // continuity: along random segments the field changes by at most |Δx|₁ / g per step (trilinear in [0, 1])
    for (const K of d.kmin) {
      for (let s = 0; s < 20; s++) {
        const a = [0, 1, 2].map((k) => box[k] - 0.03 + r() * (box[k + 3] - box[k] + 0.06));
        const b = [0, 1, 2].map((k) => box[k] - 0.03 + r() * (box[k + 3] - box[k] + 0.06));
        const steps = 2000;
        let prev = map.kmin(a[0], a[1], a[2], K.r);
        const dl = (Math.abs(b[0] - a[0]) + Math.abs(b[1] - a[1]) + Math.abs(b[2] - a[2])) / steps;
        for (let i = 1; i <= steps; i++) {
          const t = i / steps;
          const v = map.kmin(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, K.r);
          expect(Math.abs(v - prev)).toBeLessThanOrEqual(dl / K.g + 1e-12);
          prev = v;
        }
      }
    }
  });

  it.each(CASES)('%s: the certified pyramid bounds hold the sampled ‖J_M‖, σ_min and ‖J_M − I‖', (_n, map) => {
    const r = rng(23), sup = map.support;
    const ext = [sup[3] - sup[0], sup[4] - sup[1], sup[5] - sup[2]];
    expect(map.L).toBeGreaterThanOrEqual(1);
    expect(map.Linv).toBeGreaterThanOrEqual(1);
    for (let s = 0; s < 120; s++) {
      const c = [0, 1, 2].map((k) => sup[k] + r() * ext[k]);
      const h = [0, 1, 2].map((k) => ext[k] * (0.002 + 0.1 * r() * r()));
      const q: Box = [c[0] - h[0], c[1] - h[1], c[2] - h[2], c[0] + h[0], c[1] + h[1], c[2] + h[2]];
      const B = map.boxBounds(q);
      for (let t = 0; t < 30; t++) {
        const p = [0, 1, 2].map((k) => q[k] + r() * (q[k + 3] - q[k]));
        const J = jac(map, p[0], p[1], p[2]);
        const sv = svd3(J);
        expect(sv[0]).toBeLessThanOrEqual(B.L * (1 + 1e-9));
        expect(sv[0]).toBeLessThanOrEqual(map.L * (1 + 1e-9));
        expect(sv[2]).toBeGreaterThanOrEqual(B.smin * (1 - 1e-9));
        J[0] -= 1; J[4] -= 1; J[8] -= 1;
        expect(svd3(J)[0]).toBeLessThanOrEqual(B.du * (1 + 1e-9) + 1e-12);
      }
    }
  });
});

describe('fitted rest map: W = M⁻¹ by Newton', () => {
  it.each(CASES)('%s: restForward round trips to ≤ 1e-12 m (own seed, double precision); toS / toP hold the images', (_n, map) => {
    const r = rng(29), sup = map.support;
    const box: Box = map === mini ? sup : [-0.36, -0.02, -0.16, 0.36, 1.78, 0.19];
    const o = [0, 0, 0], w = [0, 0, 0];
    let worst = 0, iters = 0;
    for (let s = 0; s < 400; s++) {
      const p = [0, 1, 2].map((k) => box[k] + r() * (box[k + 3] - box[k]));
      const f = restForward(map, p, w);
      expect(f.ok).toBe(true);
      map.apply(w[0], w[1], w[2], o, 0);
      worst = Math.max(worst, Math.hypot(o[0] - p[0], o[1] - p[1], o[2] - p[2]));
      iters = Math.max(iters, f.it);
    }
    expect(worst).toBeLessThanOrEqual(1e-12);
    expect(iters).toBeLessThan(30);
    // boxes: toP(q) holds M(q), toS(b) holds W(b)
    for (let s = 0; s < 40; s++) {
      const c = [0, 1, 2].map((k) => box[k] + r() * (box[k + 3] - box[k]));
      const h = 0.002 + 0.02 * r();
      const q: Box = [c[0] - h, c[1] - h, c[2] - h, c[0] + h, c[1] + h, c[2] + h];
      const P = map.toP(q), Sb = map.toS(q);
      for (let t = 0; t < 20; t++) {
        const p = [0, 1, 2].map((k) => q[k] + r() * 2 * h);
        map.apply(p[0], p[1], p[2], o, 0);
        expect(inBox(P, o)).toBe(true);
        restForward(map, p, w);
        expect(inBox(Sb, w)).toBe(true);
      }
    }
  });
});

describe('fitted rest map: transport and loaders', () => {
  const LABELS = ['', 'ball', 'slab'];
  const res: Resolver = { tissue: () => 0, label: (k) => Math.max(0, LABELS.indexOf(k ?? '')) };
  const scene = S.union(S.sphere([0.01, 0.005, 0], 0.03, { l: 'ball' }), S.box([-0.03, -0.02, 0.01], [0.02, 0.01, 0.015], { l: 'slab' }));

  it('compiled trees carry the map id only: the structured-clone payload does not grow with the asset', () => {
    const tree = compile(S.warp(scene, 'test-fitted-mini'), res);
    const plain = compile(scene, res);
    const nT = serialize(tree).length, nP = serialize(plain).length;
    expect(nT - nP).toBeLessThan(400);
    const spec = mini.spec;
    expect(spec.buf!.byteLength).toBeGreaterThan(100_000);
    expect(serialize(spec).length).toBeGreaterThanOrEqual(spec.buf!.byteLength);
    // a clone evaluates the same (the map is resolved by id in the receiving thread)
    const c = structuredClone(tree);
    expect(Object.keys(c)).not.toContain('wm');
    const r = rng(3);
    for (let s = 0; s < 200; s++) {
      const p = [r() * 0.16 - 0.08, r() * 0.16 - 0.08, r() * 0.16 - 0.08];
      expect(evalD(c, p[0], p[1], p[2])).toBe(evalD(tree, p[0], p[1], p[2]));
    }
    if (body) {
      const tb = compile(S.warp(scene, 'test-fitted-body'), res);
      expect(serialize(tb).length - nP).toBeLessThan(400);
    }
  });

  it('a worker thread that imports only restMap.ts rebuilds the fitted type from its spec (sent once), bit for bit', async () => {
    const tree = compile(S.warp(scene, 'test-fitted-mini'), res);
    const r = rng(5);
    const pts: number[] = [];
    for (let s = 0; s < 300; s++) pts.push(r() * 0.2 - 0.1, r() * 0.2 - 0.1, r() * 0.2 - 0.1);
    const M: number[] = [], d: number[] = [], W: number[] = [];
    const o = [0, 0, 0], f = [0, 0, 0];
    for (let i = 0; i < pts.length; i += 3) {
      mini.apply(pts[i], pts[i + 1], pts[i + 2], o, 0); M.push(...o);
      d.push(evalD(tree, pts[i], pts[i + 1], pts[i + 2]));
      restForward(mini, [pts[i], pts[i + 1], pts[i + 2]], f); W.push(...f);
    }
    const w = new Worker(join(HERE, 'lib/restMapWorker.ts'), { execArgv: ['--import', 'tsx'] });
    const ask = (msg: unknown) => new Promise<Record<string, unknown>>((resolve, reject) => {
      w.once('message', resolve); w.once('error', reject);
      w.postMessage(msg);
    });
    try {
      const specs = restMapSpecs(['test-fitted-mini']);
      expect(specs[0].type).toBe('fitted');
      const a = await ask({ maps: specs, id: 'test-fitted-mini', tree, pts });
      expect(a.error).toBeUndefined();
      expect(a.type).toBe('FittedMap');
      expect(a.M).toEqual(M);
      expect(a.d).toEqual(d);
      expect(a.W).toEqual(W);
      expect(a.L).toBe(mini.L);
      // later jobs name the map only (it was registered once)
      const b = await ask({ id: 'test-fitted-mini', tree, pts: pts.slice(0, 30) });
      expect(b.M).toEqual(M.slice(0, 30));
      // an unknown id fails with a clear message
      const c = await ask({ id: 'nope', pts: [0, 0, 0] });
      expect(String(c.error)).toMatch(/not registered/);
    } finally {
      await w.terminate();
    }
  }, 60_000);

  it('Node and browser loaders register the same map (same spec: the same instance)', async () => {
    const gz = new Uint8Array(readFileSync(join(FIX, 'restmap-mini.bin')));
    const viaBrowser = await registerFittedBytes('test-fitted-mini', gz);
    expect(viaBrowser).toBe(mini);
    const raw = new Uint8Array(readRestMapFile(join(FIX, 'restmap-mini.bin')));
    expect(await registerFittedBytes('test-fitted-mini', raw)).toBe(mini);
    expect(getRestMap('test-fitted-mini')).toBe(mini);
    expect(restMapSpecFile('x', join(FIX, 'restmap-mini.bin')).buf!.byteLength).toBe(raw.byteLength);
    // a different asset under the same id is refused
    const other = raw.slice();
    other[other.length - 1] ^= 1;
    expect(() => registerRestMap({ id: 'test-fitted-mini', type: 'fitted', buf: other.buffer })).toThrow(/different definition/);
  });
});

describe('fitted rest map: the estimate mode (withWarpEstimate)', () => {
  const res: Resolver = { tissue: () => 0, label: () => 0 };
  const scene = S.union(S.sphere([0.01, 0.005, 0], 0.03), S.box([-0.03, -0.02, 0.01], [0.02, 0.01, 0.015]));

  it('takes the larger of the certified value and |c| / (k · max(1, σ_max(J_M(x)))), never above |c|; off again after', () => {
    const tree = compile(S.warp(scene, 'test-fitted-mini'), res);
    const child = compile(scene, res);
    const r = rng(31), sup = mini.support!, K = 1.1, P = [0, 0, 0];
    let wins = 0;
    for (let s = 0; s < 400; s++) {
      const x = [0, 1, 2].map((k) => sup[k] + r() * (sup[k + 3] - sup[k]));
      const cert = evalD(tree, x[0], x[1], x[2]);
      const est = withWarpEstimate(K, () => evalD(tree, x[0], x[1], x[2]));
      mini.apply(x[0], x[1], x[2], P, 0);
      const c = evalD(child, P[0], P[1], P[2]);
      const want = Math.abs(c) / (K * Math.max(1, svd3(jac(mini, x[0], x[1], x[2]))[0]));
      expect(Math.sign(est)).toBe(Math.sign(c));
      expect(Math.abs(est)).toBeGreaterThanOrEqual(Math.abs(cert));
      expect(Math.abs(est)).toBeLessThanOrEqual(Math.abs(c));
      expect(Math.abs(est)).toBeCloseTo(Math.max(Math.abs(cert), want), 12);
      if (want > Math.abs(cert) * (1 + 1e-9)) wins++;
      // the mode is scoped to the call
      expect(evalD(tree, x[0], x[1], x[2])).toBe(cert);
    }
    expect(wins).toBeGreaterThan(40);
    // k < 1 switches it off (an estimate never above the child's own distance)
    const x = [sup[0] + 0.4 * (sup[3] - sup[0]), sup[1] + 0.5 * (sup[4] - sup[1]), sup[2] + 0.6 * (sup[5] - sup[2])];
    expect(withWarpEstimate(0.5, () => evalD(tree, x[0], x[1], x[2]))).toBe(evalD(tree, x[0], x[1], x[2]));
  });
});
