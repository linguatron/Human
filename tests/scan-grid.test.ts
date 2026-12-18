/**
 * The scanned hull grid at run time (scan mode only; sdf/grid.ts, sdf/gridLip.ts, ui/scanSilhouette.ts):
 *  - its local Lipschitz map bounds the field's slope over boxes at the skin (and is far below the global
 *    certificate there: the mesher's emptiness test widens only near a few fades);
 *  - it travels to workers as a pack with the map (no decoding there);
 *  - the mini-map's silhouettes are the scan's (its height and width, the trunk inside, the gap between the
 *    legs outside), the organs moved into S.
 */
import { describe, it, expect } from 'vitest';
import { defaultScanSpace, pointToScan } from '../src/anatomy/registry';
import { getGrid, gridBuffers, gridLeafLip, gridValueLocal, type CGrid } from '../src/sdf/grid';
import { getRestMap } from '../src/sdf/restMap';
import { HEART } from '../src/anatomy/landmarks';
import { organShapes, type MapShape, type Vec2 } from '../src/ui/silhouette';
import { scanMapSpace } from '../src/ui/scanSilhouette';
import { SCAN } from './lib/scan';

function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

/** Even-odd inside test of a point against closed loops. */
function insideLoops(loops: readonly MapShape[], p: Vec2): boolean {
  let c = false;
  for (const { pts } of loops) {
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const a = pts[i], b = pts[j];
      if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < ((b[0] - a[0]) * (p[1] - a[1])) / (b[1] - a[1]) + a[0]) c = !c;
    }
  }
  return c;
}

describe.skipIf(!SCAN)('scan hull grid: local Lipschitz map, packs, mini-map', () => {
  it('the local map bounds the slope over boxes at the skin, mostly ≤ 1.5 there', () => {
    const space = defaultScanSpace()!;
    const g = getGrid(space.grid);
    const leaf = { k: 'grid', id: space.grid, L: g.L, gd: g } as unknown as CGrid;
    const lip = g.lip();
    expect(lip.max).toBeLessThanOrEqual(g.L * (1 + 1e-5));
    const r = rng(41);
    let n = 0, low = 0, bad = 0;
    // boxes of 2 … 16 mm around points of the skin (random points pulled onto the zero set)
    const B = g.header.bb;
    while (n < 600) {
      let x = B[0] + r() * (B[3] - B[0]), y = B[1] + r() * (B[4] - B[1]), z = B[2] + r() * (B[5] - B[2]);
      for (let it = 0; it < 12; it++) {
        const f = gridValueLocal(g, x, y, z), e = 1e-4;
        const gx = gridValueLocal(g, x + e, y, z) - gridValueLocal(g, x - e, y, z);
        const gy = gridValueLocal(g, x, y + e, z) - gridValueLocal(g, x, y - e, z);
        const gz = gridValueLocal(g, x, y, z + e) - gridValueLocal(g, x, y, z - e);
        const gl = Math.hypot(gx, gy, gz) / (2 * e);
        if (!(gl > 1e-6)) break;
        x -= (f * gx) / (2 * e) / gl / gl; y -= (f * gy) / (2 * e) / gl / gl; z -= (f * gz) / (2 * e) / gl / gl;
      }
      if (Math.abs(gridValueLocal(g, x, y, z)) > 0.001) continue;
      n++;
      const h = 0.001 + 0.007 * r();
      const box = [x - h, y - h, z - h, x + h, y + h, z + h] as const;
      const L = gridLeafLip(leaf, ...box);
      if (L <= 1.5) low++;
      // a fine walk along a random chord of the box
      const p = [box[0] + 2 * h * r(), box[1] + 2 * h * r(), box[2] + 2 * h * r()];
      const q = [box[0] + 2 * h * r(), box[1] + 2 * h * r(), box[2] + 2 * h * r()];
      const len = Math.hypot(q[0] - p[0], q[1] - p[1], q[2] - p[2]), k = 200;
      let prev = gridValueLocal(g, p[0], p[1], p[2]);
      for (let i = 1; i <= k; i++) {
        const s = i / k;
        const v = gridValueLocal(g, p[0] + (q[0] - p[0]) * s, p[1] + (q[1] - p[1]) * s, p[2] + (q[2] - p[2]) * s);
        if (Math.abs(v - prev) > L * (1 + 1e-9) * (len / k) + 1e-12) bad++;
        prev = v;
      }
    }
    expect(bad).toBe(0);
    // (the global certificate is ≈ 6: every box would widen by 4×)
    expect(low / n).toBeGreaterThan(0.6);
  }, 120_000);

  it('travels to workers as a pack with its local map', () => {
    const space = defaultScanSpace()!;
    const g = getGrid(space.grid);
    g.lip();
    const [b] = gridBuffers([space.grid]);
    expect(g.packed).toBe(true);
    expect(b.buf).toBe(g.buf);
    expect(b.lip).toBe(g.lipReady!.map);
  });

  it('the mini-map shows the scan: its outline, bounds and the organs in S', () => {
    const space = defaultScanSpace()!;
    const t0 = performance.now();
    const m = scanMapSpace(space);
    const ms = performance.now() - t0;
    expect(ms).toBeLessThan(2000);
    const { front, side } = m.bounds;
    // the scanned person: ≈ 1.75 m tall, arms out in the front view
    expect(front.v1 - Math.max(front.v0, 0)).toBeGreaterThan(1.6);
    expect(front.v1).toBeLessThan(1.85);
    expect(front.u1 - front.u0).toBeGreaterThan(0.5);
    expect(side.u1 - side.u0).toBeLessThan(0.45);
    // the trunk and the head inside, the gap between the feet and the space beside the head outside
    expect(insideLoops(m.body.front, [0, 1.3])).toBe(true);
    expect(insideLoops(m.body.front, [0, 1.6])).toBe(true);
    expect(insideLoops(m.body.side, [0.0, 1.3])).toBe(true);
    expect(insideLoops(m.body.front, [0, 0.05])).toBe(false);
    expect(insideLoops(m.body.front, [0.2, 1.6])).toBe(false);
    // organs: the heart's outline moved by W
    const map = getRestMap(space.map);
    const hS = pointToScan(map, [HEART.center[0], HEART.center[1], 0.02]);
    const heart = (shapes: ReturnType<typeof organShapes>) => shapes.find((o) => o.name === 'Сердце')!;
    const centroid = (pts: Vec2[]) => pts.reduce((a, p) => [a[0] + p[0] / pts.length, a[1] + p[1] / pts.length], [0, 0]);
    const c = centroid(heart(m.organs!('front')).pts), c0 = centroid(heart(organShapes('front')).pts);
    expect(Math.hypot(c[0] - hS[0], c[1] - hS[1])).toBeLessThan(Math.hypot(c0[0] - hS[0], c0[1] - hS[1]) + 1e-9);
    expect(insideLoops(m.body.front, c)).toBe(true);
  }, 120_000);
});
