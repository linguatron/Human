import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import type { V3 } from '../src/sdf/types';
import { AppState, QUALITY } from '../src/app/state';
import { LodManager, budgetThreshold, screenError } from '../src/meshing/LodManager';
import { anatomy, materials, settle, type Internals } from './lib/lodScene';

// LodManager with the in-thread mesher: screen-space error, triangle budget, occlusion. The describe blocks of this suite are split over
// tests/meshing-lod*.test.ts so that they run in parallel (each waits mostly on the in-thread mesher's
// timers); the scene and the settle loop are in tests/lib/lodScene.ts.

describe('LodManager: screen-space error, triangle budget, occlusion', () => {
  const low = QUALITY.find((q) => q.id === 'low')!;
  const camAt = (p: V3, look: V3 = [0, 1, 0], vh = 600) => {
    const cam = new THREE.PerspectiveCamera(70, 4 / 3, 0.001, 50);
    cam.position.set(p[0], p[1], p[2]);
    cam.lookAt(look[0], look[1], look[2]);
    cam.userData.viewportHeight = vh;
    cam.updateMatrixWorld();
    return cam;
  };

  it('screenError: projected cell size, clamped near the camera', () => {
    const v = { pxPerRad: 600 / (2 * Math.tan((70 * Math.PI) / 360)), eps: 0.001 };
    expect(screenError(0.01, 1, v)).toBeCloseTo(0.01 * v.pxPerRad, 9);
    expect(screenError(0.01, 2, v)).toBeCloseTo(screenError(0.01, 1, v) / 2, 9);
    // inside / at the node: the distance clamp keeps the error finite
    expect(screenError(0.01, 0, v)).toBeCloseTo(screenError(0.01, 0.001, v), 9);
    expect(Number.isFinite(screenError(0.01, 0, v))).toBe(true);
  });

  it('budgetThreshold: target when it fits, otherwise the smallest θ whose predicted count fits', () => {
    // 3 leaves: one needs 2 splits at θ = 4 (err 16 → 8 → 4), one 0, one is hidden (err 0)
    const err = [16, 3, 0], tris = [1000, 1000, 5000], depth = [2, 2, 2];
    const predict = (theta: number) => {
      let t = 0;
      for (let i = 0; i < 3; i++) {
        const k = err[i] > theta ? Math.ceil(Math.log2(err[i] / theta)) : 0;
        t += tris[i] * 4 ** Math.min(k, 7 - depth[i]);
      }
      return t;
    };
    expect(budgetThreshold(err, tris, depth, 3, 4, 1e9, 7)).toBe(4);
    expect(predict(4)).toBe(16000 + 1000 + 5000);
    const theta = budgetThreshold(err, tris, depth, 3, 4, 12000, 7);
    expect(theta).toBeGreaterThan(4);
    expect(theta).toBeLessThanOrEqual(16.01);
    // just enough: one split of the 16 px leaf (4000 + 1000 + 5000 ≤ 12000), not two
    expect(theta).toBeGreaterThanOrEqual(8);
    // more budget never raises θ; maxDepth caps the predicted splits
    expect(budgetThreshold(err, tris, depth, 3, 4, 20000, 7)).toBeLessThanOrEqual(theta);
    expect(budgetThreshold(err, tris, [7, 7, 7], 3, 4, 7000, 7)).toBe(4);
  });

  it('budgetThreshold: layers held at fine cells do not grow when their coarse node splits', () => {
    // a leaf of 10.4 mm cells, 90 of its 100 triangles in vessels meshed at 2.6 mm (X-ray): two splits
    // away its other layers grow 16×, the vessels not at all
    const view = { pxPerRad: 850, eps: 1e-3 };
    const size = 0.0104 * 24, geo = { min: [0, 0, 0], size: [size], cam: [0, 0, 5], view, res: 24 };
    const at = (budget: number, fine?: number[]) => budgetThreshold([15], [100], [0], 1, 4, budget, 7, 1.6, undefined, Infinity, { ...geo, fine });
    expect(at(255, [90])).toBe(4);
    expect(at(245, [90])).toBeGreaterThan(4);
    expect(at(255)).toBeGreaterThan(4);
    expect(at(1605)).toBe(4);
  });

  it('refines by projected cell size: a larger viewport or a finer target refines deeper', async () => {
    const state = new AppState();
    state.xray = true;
    state.effectiveScale = 0.05;
    const run = async (q: typeof low, vh: number) => {
      const lod = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: q, workers: 1 });
      const cam = camAt([0, 1, 0.6], [0, 1, 0], vh);
      await settle(lod, cam, state);
      const I = lod as unknown as Internals;
      const depths = [...I.nodes.values()].map((n) => n.depth);
      const out = { nodes: I.nodes.size, maxDepth: Math.max(...depths), tris: lod.stats().triangles };
      lod.dispose();
      return out;
    };
    const small = await run(low, 300), big = await run(low, 1200);
    expect(big.maxDepth).toBeGreaterThan(small.maxDepth);
    expect(big.tris).toBeGreaterThan(small.tris * 1.5);
    const fine = await run({ ...low, pixelError: low.pixelError / 4 }, 300);
    expect(fine.maxDepth).toBeGreaterThan(small.maxDepth);
    // the projected cells of the deepest nodes are close to the target: 0.45 m away, 300 px viewport
    const pxPerRad = 300 / (2 * Math.tan((70 * Math.PI) / 360));
    const cell = 0.25 / 2 ** small.maxDepth / low.chunkRes;
    expect((cell * pxPerRad) / 0.45).toBeLessThan(low.pixelError * 2.5);
  }, 120000);

  it('inside the body: a larger error target (with hysteresis at the hull), more detail out of view until the budget binds', async () => {
    const state = new AppState();
    state.effectiveScale = 0.01;
    const lod = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: low, workers: 1 });
    const T = lod.tuning;
    const at = (p: V3, look: V3, frames = 3) => {
      const cam = camAt(p, look);
      for (let i = 0; i < frames; i++) lod.update(cam, state);
      return lod.debug();
    };
    // outside the skin capsule (radius 0.15 around the y axis)
    let d = at([0, 1, 0.6], [0, 1, 0]);
    expect(d.inside).toBe(false);
    expect(d.target).toBe(low.pixelError);
    expect(d.outView).toBe(T.outViewErr);
    // 2 mm under the skin (0.2 observer sizes): not yet inside
    d = at([0.148, 1, 0], [0, 1, 0]);
    expect(d.inside).toBe(false);
    // well inside
    d = at([0, 1, 0.002], [0, 1.2, 0.02]);
    expect(d.inside).toBe(true);
    expect(d.target).toBeCloseTo(low.pixelError * T.insideRelax, 9);
    expect(d.outView).toBe(T.outViewInside);
    // 3 mm outside the skin (0.3 observer sizes): still inside; 8 mm: outside
    expect(at([0.153, 1, 0], [0, 1, 0]).inside).toBe(true);
    expect(at([0.158, 1, 0], [0, 1, 0]).inside).toBe(false);
    lod.dispose();
    // a budget that binds inside: out-of-view nodes fall back to the outside weight and stay there
    const tight = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: { ...low, triBudget: 3000 }, workers: 1 });
    const cam = camAt([0, 1, 0.002], [0, 1.2, 0.02]);
    await settle(tight, cam, state);
    expect(tight.debug().inside).toBe(true);
    expect(tight.debug().outView).toBe(tight.tuning.outViewErr);
    tight.dispose();
  }, 120000);

  it('keeps the shown triangles within the budget, the nearest nodes finest', async () => {
    const state = new AppState();
    state.xray = true;
    state.effectiveScale = 0.01;
    const q = { ...low, pixelError: 1, triBudget: 40000 };
    const lod = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: q, workers: 1 });
    const I = lod as unknown as Internals;
    const cam = camAt([0, 1, 0.16]);
    // the budget bounds the weighted count (hidden nodes — outside the view — weigh less), the plain
    // count stays within hardBudget × the budget
    const T = lod.tuning;
    let maxW = 0, maxRaw = 0, outView = 0;
    const count = () => {
      let w = 0, raw = 0;
      I.shown.forEach((c, i) => {
        const n = I.shownNodes[i];
        w += c.triangles * (n.inView && n.los ? 1 : T.hiddenTriW);
        raw += c.triangles;
        if (!n.inView) outView += c.triangles;
      });
      maxW = Math.max(maxW, w);
      maxRaw = Math.max(maxRaw, raw);
    };
    await settle(lod, cam, state, count);
    // estimates are refined as results arrive: allow the skirts and a little slack
    expect(maxW).toBeLessThan(q.triBudget * 1.35);
    expect(maxRaw).toBeLessThan(q.triBudget * T.hardBudget * 1.35);
    expect(outView).toBeGreaterThan(0);
    expect(I.theta).toBeGreaterThan(q.pixelError);
    // the deepest nodes are the ones closest to the camera
    const nodes = [...I.nodes.values()];
    const deepest = Math.max(...nodes.map((n) => n.depth));
    const nearDeep = Math.min(...nodes.filter((n) => n.depth === deepest).map((n) => n.dist));
    const farShallow = Math.max(...nodes.filter((n) => !n.children && n.depth <= 1).map((n) => n.dist));
    expect(nearDeep).toBeLessThan(farShallow);
    lod.dispose();
  }, 120000);

  it('occlusion: a surface hidden under the skin is neither drawn nor refined; x-ray shows it', async () => {
    const state = new AppState();
    state.effectiveScale = 0.02;
    const lod = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: low, workers: 1 });
    const I = lod as unknown as Internals;
    const cam = camAt([0.06, 1, 0.3], [0.06, 1, 0]);
    // the openings of the airway are searched in slices: wait until they are known
    for (let i = 0; i < 400 && !I.cav?.ready; i++) lod.update(cam, state);
    expect(I.cav?.ready).toBe(true);
    await settle(lod, cam, state);
    expect(I.occ).not.toBeNull();
    expect(I.occ!.hull).toBe(true);
    // the bone (2 cm from the airway, 7 cm under the skin) is not drawn from outside
    expect(I.shown.some((c) => c.layer === 'skeleton')).toBe(false);
    expect(I.shown.some((c) => c.layer === 'body')).toBe(true);
    const hiddenTris = lod.stats().triangles;
    // x-ray: no occlusion, the bone appears (and gets refined)
    state.xray = true;
    await settle(lod, cam, state);
    expect(I.occ).toBeNull();
    expect(I.shown.some((c) => c.layer === 'skeleton')).toBe(true);
    expect(lod.stats().triangles).toBeGreaterThan(hiddenTris);
    // inside the (straight, open) airway: its opening is in sight, the bone stays hidden
    state.xray = false;
    const inside = camAt([0, 0.9, 0.002], [0, 1.2, 0.02]);
    await settle(lod, inside, state);
    expect(I.occ).not.toBeNull();
    expect(I.occ!.systems).toEqual([0]);
    expect(I.occ!.hull).toBe(true);
    expect(I.shown.some((c) => c.layer === 'skeleton')).toBe(false);
    expect(I.shown.some((c) => c.layer === 'body')).toBe(true);
    lod.dispose();
  }, 120000);
});
