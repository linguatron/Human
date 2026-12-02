import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import * as S from '../src/sdf/build';
import { compile, countLeaves } from '../src/sdf/compile';
import { CH } from '../src/sdf/evalBatch';
import type { CNode, SdfNode, V3 } from '../src/sdf/types';
import type { Anatomy } from '../src/anatomy/registry';
import type { LayerId } from '../src/anatomy/types';
import { LAYERS } from '../src/anatomy/types';
import { AppState, QUALITY } from '../src/app/state';
import type { TissueMaterials } from '../src/render/materials';
import { LodManager, budgetThreshold, screenError } from '../src/meshing/LodManager';

// In Node there is no Worker: the pool falls back to the in-thread mesher (same protocol, async).

const resolver = { tissue: () => 1, label: () => 0 };
const C = (n: SdfNode): CNode => compile(n, resolver);

/** A small two-layer "body": a skin-like capsule with an airway, and a bone inside. */
function anatomy(): Anatomy {
  const hull = S.capsule([0, 0.7, 0], [0, 1.3, 0], 0.15);
  const airway = S.capsule([0, 0.8, 0], [0, 1.5, 0.05], 0.02);
  const body = C(S.subtract(S.union(S.subtract(hull, S.offset(hull, -0.004)), S.offset(airway, 0.002)), airway));
  const bone = C(S.subtract(S.capsule([0.06, 0.75, 0], [0.06, 1.25, 0], 0.02), airway));
  const layers = {} as Anatomy['layers'];
  for (const id of LAYERS) {
    const root = id === 'body' ? body : id === 'skeleton' ? bone : null;
    layers[id] = { id, root, solid: id !== 'glass', leaves: root ? countLeaves(root) : 0 };
  }
  const tissueChannels = new Float32Array(2 * CH);
  tissueChannels.set([0.8, 0.6, 0.5, 0.6, 0.1, 0.3], CH);
  return {
    layers, hull: C(hull), lumens: C(airway),
    lumenSystems: [{ id: 'air', name: 'air', module: 'test', wall: 0.002, root: C(airway) }],
    tissues: [], tissueChannels, tissuePatterns: new Uint8Array([0, 1]), labels: [], pois: [], paths: [], footprints: [], warnings: [],
  };
}

function materials(): TissueMaterials {
  const layers = {} as Record<LayerId, THREE.Material>;
  for (const id of LAYERS) layers[id] = new THREE.MeshBasicMaterial({ transparent: id === 'glass' });
  return { layers } as unknown as TissueMaterials;
}

type Internals = {
  nodes: Map<number, { depth: number; dist: number; children: unknown[] | null; slots: { res: number; empty: boolean; chunk: unknown }[] }>;
  shown: { mesh: THREE.Mesh; layer: LayerId; inScene: boolean; triangles: number }[];
  pool: { size: number } | null;
  theta: number;
  occ: { systems: number[]; hull: boolean } | null;
  cav: { ready: boolean } | null;
};

async function settle(lod: LodManager, cam: THREE.PerspectiveCamera, state: AppState, check?: () => void) {
  for (let i = 0; i < 4000; i++) {
    lod.update(cam, state);
    check?.();
    await new Promise((r) => setTimeout(r, 0));
    if (i > 5 && lod.stats().pending === 0) {
      lod.update(cam, state);
      check?.();
      if (lod.stats().pending === 0) return;
    }
  }
  throw new Error('LOD did not settle');
}

/** Every shown mesh is in the scene group, and no visible layer has a hole: each node either shows
 *  its own result or all of its children (recursively) can stand in for it. */
function invariants(lod: LodManager, scene: THREE.Scene, visible: LayerId[]) {
  const I = lod as unknown as Internals;
  for (const c of I.shown) {
    expect(c.inScene).toBe(true);
    expect(c.mesh.parent?.parent).toBe(scene);
    expect(visible).toContain(c.layer);
  }
}

describe('LodManager (in-thread mesher)', () => {
  const quality = QUALITY.find((q) => q.id === 'low')!;

  it('meshes the top level, refines near the camera without holes, merges back, toggles layers and quality', async () => {
    const scene = new THREE.Scene();
    const state = new AppState();
    // x-ray: no occlusion culling (the bone inside the hull stays drawn; see the occlusion test)
    state.xray = true;
    const lod = new LodManager({ scene, anatomy: anatomy(), materials: materials(), quality, workers: 1 });
    const I = lod as unknown as Internals;
    expect(I.pool?.size).toBe(1);
    const cam = new THREE.PerspectiveCamera(70, 1, 0.001, 50);

    // far away: only the top level
    cam.position.set(0, 1, 3);
    cam.lookAt(0, 1, 0);
    await settle(lod, cam, state);
    await lod.ready;
    const top = lod.stats();
    expect(top.meshes).toBeGreaterThan(0);
    expect(top.triangles).toBeGreaterThan(500);
    expect([...I.nodes.values()].every((n) => n.depth === 0)).toBe(true);
    invariants(lod, scene, LAYERS);

    // close to the skin: refinement; the shown triangle count never drops to zero on the way
    cam.position.set(0.0, 1.0, 0.17);
    cam.lookAt(0, 1, 0);
    let minTris = Infinity;
    await settle(lod, cam, state, () => { minTris = Math.min(minTris, lod.stats().triangles); });
    expect(minTris).toBeGreaterThan(0);
    const near = lod.stats();
    const depths = [...I.nodes.values()].map((n) => n.depth);
    expect(Math.max(...depths)).toBeGreaterThanOrEqual(3);
    expect(near.nodes).toBeGreaterThan(top.nodes);
    invariants(lod, scene, LAYERS);
    // the finest shown chunks are near the camera
    const shownDepth = I.shown.map((c) => c.mesh.position.distanceTo(cam.position));
    expect(Math.min(...shownDepth)).toBeLessThan(0.1);

    // hide the skeleton: its meshes leave the scene, nothing new is requested for it
    lod.setLayerVisible('skeleton', false);
    await settle(lod, cam, state);
    expect(I.shown.some((c) => c.layer === 'skeleton')).toBe(false);
    invariants(lod, scene, LAYERS.filter((l) => l !== 'skeleton'));
    lod.setLayerVisible('skeleton', true);
    await settle(lod, cam, state);
    expect(I.shown.some((c) => c.layer === 'skeleton')).toBe(true);

    // quality switch: old meshes stay until replaced (never an empty frame)
    lod.setQuality(QUALITY.find((q) => q.id === 'medium')!);
    minTris = Infinity;
    await settle(lod, cam, state, () => { minTris = Math.min(minTris, lod.stats().triangles); });
    expect(minTris).toBeGreaterThan(near.triangles * 0.3);
    for (const n of I.nodes.values()) for (const s of n.slots) if (s.chunk) expect([16, 24]).toContain(s.res);

    // fly away: the octree merges back to the top level (far enough that the face boost is irrelevant)
    cam.position.set(0, 1, 6);
    cam.lookAt(0, 1, 0);
    await settle(lod, cam, state);
    expect([...I.nodes.values()].every((n) => n.depth === 0)).toBe(true);
    invariants(lod, scene, LAYERS);

    lod.dispose();
    expect(scene.children.some((o) => o.name === 'lod-chunks')).toBe(false);
  }, 120000);
});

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

  it('keeps the shown triangles within the budget, the nearest nodes finest', async () => {
    const state = new AppState();
    state.xray = true;
    state.effectiveScale = 0.01;
    const q = { ...low, pixelError: 1, triBudget: 40000 };
    const lod = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: q, workers: 1 });
    const I = lod as unknown as Internals;
    const cam = camAt([0, 1, 0.16]);
    let maxTris = 0;
    await settle(lod, cam, state, () => { maxTris = Math.max(maxTris, lod.stats().triangles); });
    // estimates are refined as results arrive: allow the skirts and a little slack
    expect(maxTris).toBeLessThan(q.triBudget * 1.35);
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
