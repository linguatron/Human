/**
 * Grid asset format version 2 (src/sdf/grid.ts) and the adaptive, compact bakes (tools/grid/bake.ts):
 *  - the same bake written as version 1 and 2 decodes to the same samples, weights and field (bit-identical);
 *    version 1 assets still decode;
 *  - derived fade weights (brickWeights) and the hierarchical residual coding (codeBricks / codeDense): round
 *    trips, every lattice point coded once, shared samples must agree, corrupt sections are refused;
 *  - coarse sample quanta: still a lower bound, most residuals 0, far smaller gzipped;
 *  - adaptive refinement: fewer bricks, the zero set within the requested tolerance, the certified Lipschitz
 *    bound holds (random close pairs and lines through the fades).
 */
import { describe, it, expect } from 'vitest';
import { gzipSync } from 'node:zlib';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import { evalD } from '../src/sdf/evalScalar';
import type { Box, CNode, V3 } from '../src/sdf/types';
import {
  BS3, GRID_VERSION, brickCoords, brickWeights, codeBricks, decodeGrid, encodeGrid, gridProbe, gridValueLocal, type GridData,
} from '../src/sdf/grid';
import { bakeGrid, type BakeLevel } from '../tools/grid/bake';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

const res = { tissue: () => 0, label: () => 0 };
const src: CNode = compile(S.union(
  S.smooth(0.006, S.sphere([0, 0, 0], 0.03), S.box([0.03, 0.004, 0], [0.02, 0.008, 0.012], { round: 0.002 })),
  // a thin rod (radius 3.5 mm: its medial kink lies within ~1 level-1 cell of the surface)
  S.capsule([-0.05, -0.025, 0], [-0.015, -0.035, 0.018], 0.0035),
), res);
const f = (x: number, y: number, z: number) => evalD(src, x, y, z);
/** The rod's surroundings: a tighter tolerance there. */
const TIGHT: Box = [-0.06, -0.045, -0.012, -0.008, -0.015, 0.03];
const inBox = (b: Box, x: number, y: number, z: number) => x >= b[0] && x <= b[3] && y >= b[1] && y <= b[4] && z >= b[2] && z <= b[5];
const tolerance = (x: number, y: number, z: number) => (inBox(TIGHT, x, y, z) ? 0.0003 : 0.0006);

const LV = (q: boolean): BakeLevel[] => [
  { ratio: 3, band: 0.004, ...(q ? { quantum: 0.008 / 3 / 32 } : {}) },
  { ratio: 2, band: 0.003, ...(q ? { quantum: 0.008 / 6 / 32 } : {}) },
];
const base = { field: src, box: src.bb, h0: 0.008, checks: 3000 };
const V2 = bakeGrid({ id: 'v2', ...base, levels: LV(false) });
const V1 = bakeGrid({ id: 'v2', ...base, levels: LV(false), version: 1 });
const Q = bakeGrid({ id: 'q', ...base, levels: LV(true), quantum0: 0.008 / 64 });
const A = bakeGrid({
  id: 'ad', ...base, levels: LV(true), quantum0: 0.008 / 64, tolBand: 0.001,
  adaptive: { tolerance, near: 0.001, inner: 0.003, innerTolerance: 0.0006 },
});

/** Points on the source surface (Newton steps). */
function surfacePoints(n: number, seed: number): V3[] {
  const r = rng(seed), b = src.bb, out: V3[] = [];
  while (out.length < n) {
    let x = b[0] + r() * (b[3] - b[0]), y = b[1] + r() * (b[4] - b[1]), z = b[2] + r() * (b[5] - b[2]);
    for (let it = 0; it < 30; it++) {
      const d = f(x, y, z), e = 1e-6;
      if (Math.abs(d) < 1e-10) { out.push([x, y, z]); break; }
      const gx = (f(x + e, y, z) - f(x - e, y, z)) / (2 * e), gy = (f(x, y + e, z) - f(x, y - e, z)) / (2 * e), gz = (f(x, y, z + e) - f(x, y, z - e)) / (2 * e);
      const g2 = gx * gx + gy * gy + gz * gz;
      if (!(g2 > 1e-12)) break;
      x -= (d * gx) / g2; y -= (d * gy) / g2; z -= (d * gz) / g2;
    }
  }
  return out;
}

/** Rewrite an asset's JSON header (the data block unchanged). */
function withHeader(bytes: Uint8Array, edit: (h: Record<string, any>) => void): Uint8Array {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const J = dv.getUint32(8, true), S0 = (16 + J + 7) & ~7;
  const h = JSON.parse(new TextDecoder().decode(bytes.subarray(16, 16 + J)));
  edit(h);
  const json = new TextEncoder().encode(JSON.stringify(h)), S1 = (16 + json.length + 7) & ~7;
  const out = new Uint8Array(S1 + bytes.length - S0);
  out.set(bytes.subarray(0, 16));
  new DataView(out.buffer).setUint32(8, json.length, true);
  out.set(json, 16);
  out.set(bytes.subarray(S0), S1);
  return out;
}

const version = (b: Uint8Array) => new DataView(b.buffer, b.byteOffset).getUint32(4, true);

describe('SDF grid format version 2', () => {
  it('is the default; version 1 of the same bake decodes to the same samples, weights and field', () => {
    expect(GRID_VERSION).toBe(2);
    expect(version(V2.bytes)).toBe(2);
    expect(version(V1.bytes)).toBe(1);
    const a = V2.grid, b = V1.grid;
    expect(a.levels.length).toBe(3);
    for (let l = 0; l < a.levels.length; l++) {
      expect(a.levels[l].val).toEqual(b.levels[l].val);
      if (l > 0) {
        expect(a.levels[l].idx).toEqual(b.levels[l].idx);
        // weights: derived (v2, shared blocks) = stored (v1), sample by sample
        const La = a.levels[l], Lb = b.levels[l];
        for (let s = 0; s < La.wix.length; s++) {
          for (const q of [0, 4, 40, 364, 728]) {
            const wa = La.wix[s] < 0 ? 255 : La.wt[La.wix[s] * BS3 + q], wb = Lb.wix[s] < 0 ? 255 : Lb.wt[Lb.wix[s] * BS3 + q];
            expect(wa).toBe(wb);
          }
        }
        // (bricks with the same neighbourhood share one block)
        expect(La.wt.length / BS3).toBeLessThanOrEqual([...La.wix].filter((w) => w >= 0).length);
      }
    }
    const r = rng(3);
    for (let t = 0; t < 3000; t++) {
      const p: V3 = [(r() - 0.5) * 0.16, (r() - 0.5) * 0.12, (r() - 0.5) * 0.1];
      expect(gridValueLocal(a, ...p)).toBe(gridValueLocal(b, ...p));
    }
    expect(a.L).toBe(b.L);
    expect(a.header.slack).toBe(b.header.slack);
  });

  it('round-trips: re-encoding the decoded arrays gives the same bytes, in either version', () => {
    for (const R of [V2, V1, A]) {
      const d = R.grid, ver = version(R.bytes);
      const arrays = d.levels.map((l, i) => i === 0
        ? { val: l.val, ...(l.lab ? { lab: l.lab } : {}) }
        : { val: l.val, idx: l.idx, wix: l.wix, wt: l.wt, ...(l.lix ? { lix: l.lix, lab: l.lab! } : {}) });
      const { hash: _h, levels, ...rest } = d.header;
      const spec = levels.map(({ val: _v, idx: _i, wix: _w, wt: _t, occ: _o, res: _r, lix: _x, lab: _l, ...lv }) => lv);
      if (ver === 1) for (const l of spec) delete l.fade;
      const re = encodeGrid({ ...rest, levels: spec }, arrays, ver);
      expect(decodeGrid(re).header).toEqual(d.header);
      // (the same data block; the JSON keys may come in another order)
      const dataLen = R.bytes.length - ((16 + new DataView(R.bytes.buffer, R.bytes.byteOffset).getUint32(8, true) + 7) & ~7);
      expect(re.length).toBe(R.bytes.length);
      expect(re.subarray(-dataLen)).toEqual(R.bytes.subarray(-dataLen));
    }
  });

  it('codes every lattice point once and refuses inconsistent or corrupt data', () => {
    const g = Q.grid, L = g.levels[2], H = g.header.levels[2];
    const coords = brickCoords(H.b0!, H.bn!, L.idx, H.count!);
    // a brick level's samples: every lattice point coded once (shared faces copied from their owner)
    let coded = 0;
    const val = new Int16Array(L.val.length);
    const keys = new Set<number>();
    codeBricks(coords, H.b0!, H.bn!, L.idx, val, (i) => {
      coded++;
      const s = Math.floor(i / BS3), q = i % BS3;
      const I = coords[3 * s] * 8 + (q % 9), J = coords[3 * s + 1] * 8 + (Math.floor(q / 9) % 9), K = coords[3 * s + 2] * 8 + Math.floor(q / 81);
      keys.add(I + 4096 * (J + 4096 * K));
      return L.val[i];
    });
    expect(val).toEqual(L.val);
    expect(coded).toBe(keys.size);
    expect(coded).toBeLessThan(0.8 * L.val.length);
    // the encoder refuses bricks that disagree on a shared sample
    let s0 = -1;
    for (let s = 0; s < H.count! && s0 < 0; s++) {
      const x = coords[3 * s] + 1 - H.b0![0], y = coords[3 * s + 1] - H.b0![1], z = coords[3 * s + 2] - H.b0![2];
      if (x < H.bn![0] && L.idx[x + H.bn![0] * (y + H.bn![1] * z)] >= 0) s0 = s;
    }
    expect(s0).toBeGreaterThanOrEqual(0);
    const bad = Q.grid.levels.map((l, i) => i === 0 ? { val: l.val } : { val: l.val.slice(), idx: l.idx });
    bad[2].val[s0 * BS3 + 8 + 9 * 4 + 81 * 4] += 1;
    const { hash: _h, levels, ...rest } = Q.grid.header;
    const spec = levels.map(({ val: _v, idx: _i, wix: _w, wt: _t, occ: _o, res: _r, lix: _x, lab: _l, ...lv }) => lv);
    expect(() => encodeGrid({ ...rest, levels: spec }, bad)).toThrow(/disagrees/);
    // corrupt sections
    const cut = withHeader(Q.bytes, (h) => { h.levels[1].res[1] -= 1; });
    expect(() => decodeGrid(cut)).toThrow(/residual|trailing|out of range/);
    const long = withHeader(Q.bytes, (h) => { h.levels[2].count += 1; });
    expect(() => decodeGrid(long)).toThrow(/occupancy/);
    const noFade = withHeader(Q.bytes, (h) => { delete h.levels[1].fade; });
    expect(() => decodeGrid(noFade)).toThrow(/fade/);
    expect(() => decodeGrid(withHeader(Q.bytes, () => {}))).not.toThrow();
  });

  it('derives fade weights from the brick set (shared per neighbourhood, ∂D included)', () => {
    // one lonely brick deep inside D: weight 0 on its faces, min(1, distance / fade) inside
    const one = brickWeights(Int32Array.from([5, 5, 5]), null, [5, 5, 5], [1, 1, 1], Int32Array.from([0]), [100, 100, 100], 2);
    expect(one.wix[0]).toBe(0);
    const w = (a: number, b: number, c: number) => one.wt[a + 9 * b + 81 * c];
    expect(w(0, 4, 4)).toBe(0);
    expect(w(1, 4, 4)).toBe(128);
    expect(w(4, 4, 4)).toBe(255);
    // a full 3×3×3 block of bricks: the centre one is all 1 (no block); bricks touching ∂D fade towards it
    const c: number[] = [], idx = new Int32Array(27);
    for (let z = 0, s = 0; z < 3; z++) for (let y = 0; y < 3; y++) for (let x = 0; x < 3; x++, s++) { c.push(x, y, z); idx[s] = s; }
    const blk = brickWeights(Int32Array.from(c), null, [0, 0, 0], [3, 3, 3], idx, [24, 24, 24], 2);
    expect(blk.wix[13]).toBe(-1);
    expect(blk.wix[0]).toBeGreaterThanOrEqual(0);
    expect(blk.wt[blk.wix[0] * BS3 + 1 + 9 * 4 + 81 * 4]).toBe(128);
  });
});

describe('SDF grid: compact bakes (coarse quanta, adaptive levels)', () => {
  const surf = surfacePoints(4000, 5);

  it('coarse quanta: still a lower bound, mostly zero residuals, several times smaller gzipped', () => {
    const z1 = gzipSync(V1.bytes).length, zq = gzipSync(Q.bytes).length;
    expect(zq).toBeLessThan(z1 / 3);
    for (const l of [1, 2]) expect(Q.stats.levels[l].zero).toBeGreaterThan(0.35 * Q.stats.levels[l].points);
    const r = rng(9);
    let over = -Infinity;
    for (let t = 0; t < 20000; t++) {
      const p: V3 = t % 2 ? surf[t % surf.length].map((v) => v + (r() - 0.5) * 0.006) as V3 : [(r() - 0.5) * 0.2, (r() - 0.5) * 0.15, (r() - 0.5) * 0.12];
      over = Math.max(over, gridValueLocal(Q.grid, ...p) - f(...p));
    }
    expect(over).toBeLessThanOrEqual(Q.grid.header.slack);
    // the quantum costs at most itself on the zero set (vs the fine-quantum bake)
    let e2 = 0, eq = 0;
    for (const p of surf) { e2 = Math.max(e2, Math.abs(gridValueLocal(V2.grid, ...p))); eq = Math.max(eq, Math.abs(gridValueLocal(Q.grid, ...p))); }
    expect(eq).toBeLessThanOrEqual(e2 + Q.stats.levels[1].q + 1e-9);
  });

  it('adaptive: fewer bricks, the zero set within the tolerance, a lower bound', () => {
    const fa = A.stats.levels, fq = Q.stats.levels;
    expect(fa[2].bricks).toBeLessThan(fq[2].bricks);
    expect(fa[1].bricks).toBeLessThanOrEqual(fq[1].bricks);
    expect(fa[2].candidates).toBe(fq[2].bricks);
    expect(gzipSync(A.bytes).length).toBeLessThan(gzipSync(Q.bytes).length);
    let worst = 0, tight = 0;
    for (const p of surf) {
      const e = Math.abs(gridValueLocal(A.grid, ...p));
      expect(e).toBeLessThanOrEqual(tolerance(...p));
      worst = Math.max(worst, e / tolerance(...p));
      if (tolerance(...p) < 0.0005) tight++;
    }
    expect(tight).toBeGreaterThan(100);
    // near the surface (|d| ≤ 1 mm) and in the inner band (to 3 mm deep)
    const r = rng(17);
    let over = -Infinity;
    for (let t = 0; t < 20000; t++) {
      const p = surf[t % surf.length].map((v) => v + (r() - 0.5) * 0.008) as V3;
      const d = f(...p), F = gridValueLocal(A.grid, ...p);
      over = Math.max(over, F - d);
      // (within the tolerance, or as good as the full finest level where that misses it)
      const eQ = Math.abs(gridValueLocal(Q.grid, ...p) - d) + Q.stats.levels[1].q;
      if (Math.abs(d) <= 0.001) expect(Math.abs(F - d)).toBeLessThanOrEqual(Math.max(tolerance(...p), eQ));
      else if (d < 0 && d >= -0.003) expect(Math.abs(F - d)).toBeLessThanOrEqual(Math.max(0.0006, eQ));
      else if (d > tolerance(...p)) expect(F).toBeGreaterThan(0);
    }
    expect(over).toBeLessThanOrEqual(A.grid.header.slack);
    // where the coarser levels suffice the finest level is absent
    let l1only = 0;
    for (const p of surf) {
      const pr = gridProbe(A.grid, ...p);
      if (!pr[2].present && pr[1].present && pr[1].w >= 1) l1only++;
    }
    expect(l1only).toBeGreaterThan(100);
  });

  it('adaptive: the certified Lipschitz bound holds through the fades', () => {
    const g: GridData = A.grid, L = g.L * (1 + 1e-9);
    // (the ball's centre: a medial point inside the finest level's band, where it fades into level 1)
    expect(L).toBeLessThan(3);
    expect(A.stats.L).toBeLessThanOrEqual(Q.stats.L * (1 + 1e-9));
    const r = rng(21);
    let bad = 0, fades = 0;
    for (let t = 0; t < 300; t++) {
      const a = surf[(t * 7) % surf.length];
      const u = [r() - 0.5, r() - 0.5, r() - 0.5], ul = Math.hypot(...u);
      const b: V3 = [a[0] + (0.02 * u[0]) / ul, a[1] + (0.02 * u[1]) / ul, a[2] + (0.02 * u[2]) / ul];
      const k = 800;
      let prev = gridValueLocal(g, ...a), saw = false;
      for (let i = 1; i <= k; i++) {
        const s = i / k;
        const p: V3 = [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s];
        const v = gridValueLocal(g, ...p);
        if (Math.abs(v - prev) > L * (0.02 / k) + 1e-12) bad++;
        prev = v;
        if (!saw && gridProbe(g, ...p).some((q) => q.present && q.w > 0 && q.w < 1)) saw = true;
      }
      if (saw) fades++;
    }
    expect(bad).toBe(0);
    expect(fades).toBeGreaterThan(100);
  });
});
