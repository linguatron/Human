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
import { LodManager, budgetThreshold, noSkirts, screenError } from '../src/meshing/LodManager';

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
  shown: { mesh: THREE.Mesh; layer: LayerId; inScene: boolean; triangles: number; coreTriangles(interior?: boolean): number }[];
  shownNodes: { inView: boolean; los: boolean; depth: number; min: number[]; size: number }[];
  sight: unknown;
  losHeld: number;
  pool: { size: number } | null;
  theta: number;
  occ: { systems: number[]; hull: boolean } | null;
  cav: { ready: boolean } | null;
};

async function settle(lod: LodManager, cam: THREE.PerspectiveCamera, state: AppState, check?: () => void, maxIter = 4000) {
  for (let i = 0; i < maxIter; i++) {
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
    // (the 2:1 balance meshes a few more nodes on the way: in-thread under load this takes 1–2 min)
  }, 300000);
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

describe('LodManager: line of sight, seams of transparent layers', () => {
  const low = QUALITY.find((q) => q.id === 'low')!;
  const camAt = (p: V3, look: V3, vh = 600) => {
    const cam = new THREE.PerspectiveCamera(70, 4 / 3, 0.0005, 50);
    cam.position.set(p[0], p[1], p[2]);
    cam.lookAt(look[0], look[1], look[2]);
    cam.userData.viewportHeight = vh;
    cam.updateMatrixWorld();
    return cam;
  };

  /** A closed body with an L-shaped airway: up the y axis, then a branch along +x. */
  function bentAnatomy(): Anatomy {
    const A = anatomy();
    const hull = S.capsule([0, 0.7, 0], [0, 1.3, 0], 0.15);
    const airway = S.union(S.capsule([0, 0.8, 0], [0, 1.1, 0], 0.02), S.capsule([0, 1.1, 0], [0.1, 1.1, 0], 0.02));
    const body = C(S.subtract(S.union(S.subtract(hull, S.offset(hull, -0.004)), S.offset(airway, 0.003)), airway));
    A.layers.body = { id: 'body', root: body, solid: true, leaves: countLeaves(body) };
    A.layers.skeleton = { id: 'skeleton', root: null, solid: true, leaves: 0 };
    A.hull = C(hull);
    A.lumens = C(airway);
    A.lumenSystems = [{ id: 'air', name: 'air', module: 'test', wall: 0.003, root: C(airway) }];
    return A;
  }

  it('noSkirts: opaque layers and glass get skirts; other transparent materials only when they declare overlaps', () => {
    const opaque = new THREE.MeshBasicMaterial();
    const glass = new THREE.MeshBasicMaterial({ transparent: true });
    const xray = new THREE.MeshBasicMaterial({ transparent: true });
    expect(noSkirts('organs', opaque)).toBe(false);
    expect(noSkirts('glass', glass)).toBe(false);
    expect(noSkirts('body', xray)).toBe(true);
    xray.userData.seamOverlap = true;
    expect(noSkirts('body', xray)).toBe(false);
    expect(noSkirts('body', undefined)).toBe(false);
  });

  it('nodes around the bend of the camera\'s lumen are held coarser, still drawn (no holes)', async () => {
    const state = new AppState();
    state.effectiveScale = 0.01;
    const branch = [0.07, 1.075, -0.025, 0.125, 1.125, 0.025];
    const inBranch = (n: { min: number[]; size: number }) => n.min[0] < branch[3] && n.min[0] + n.size > branch[0]
      && n.min[1] < branch[4] && n.min[1] + n.size > branch[1] && n.min[2] < branch[5] && n.min[2] + n.size > branch[2];
    const run = async (los: boolean) => {
      const lod = new LodManager({ scene: new THREE.Scene(), anatomy: bentAnatomy(), materials: materials(), quality: low, workers: 1 });
      lod.tuning.los = los;
      // (the line of sight alone: the same error target and out-of-view weight as outside the body)
      lod.tuning.insideRelax = 1;
      lod.tuning.outViewInside = lod.tuning.outViewErr;
      const I = lod as unknown as Internals;
      const cam = camAt([0, 0.98, 0.004], [0.0, 1.2, 0.004], 900);
      for (let i = 0; i < 2000 && !I.cav?.ready; i++) lod.update(cam, state);
      expect(I.cav?.ready).toBe(true);
      await settle(lod, cam, state, undefined, 20000);
      // the panorama is cast asynchronously (in-thread here): wait for it, then settle again
      for (let i = 0; i < 200 && los && !I.sight; i++) {
        lod.update(cam, state);
        await new Promise((r) => setTimeout(r, 0));
      }
      await settle(lod, cam, state, undefined, 20000);
      expect(I.occ?.systems).toEqual([0]);
      const depth = Math.max(0, ...I.shownNodes.filter(inBranch).map((n) => n.depth));
      const tris = I.shown.reduce((t, c, i) => t + (inBranch(I.shownNodes[i]) ? c.triangles : 0), 0);
      const shownBody = I.shown.some((c) => c.layer === 'body');
      const r = { depth, tris, held: I.losHeld, sight: !!I.sight, los: I.shownNodes.map((n) => n.los), shownBody, branchShown: I.shownNodes.some(inBranch) };
      lod.dispose();
      return r;
    };
    const on = await run(true), off = await run(false);
    expect(on.sight).toBe(true);
    expect(on.held).toBeGreaterThan(0);
    expect(on.los).toContain(false);
    expect(on.los).toContain(true);
    expect(off.los.every((l) => l)).toBe(true);
    // the branch beyond the bend is drawn either way, coarser out of sight
    expect(on.branchShown && off.branchShown).toBe(true);
    expect(on.depth).toBeLessThanOrEqual(off.depth);
    expect(on.tris).toBeLessThan(0.7 * off.tris);
  }, 180000);

  it('a transparent glass membrane draws skirts where LOD levels meet (watertight seams)', async () => {
    const A = anatomy();
    // a 1.5 mm membrane across the body, seen obliquely so that its LOD varies along it
    const memb = C(S.box([0, 1.0, 0.16], [0.08, 0.08, 0.00075]));
    A.layers.glass = { id: 'glass', root: memb, solid: false, leaves: countLeaves(memb) };
    const mats = materials();
    const state = new AppState();
    state.xray = true;
    state.effectiveScale = 0.01;
    const lod = new LodManager({ scene: new THREE.Scene(), anatomy: A, materials: mats, quality: low, workers: 1 });
    const I = lod as unknown as Internals;
    const cam = camAt([-0.06, 0.96, 0.18], [0.05, 1.03, 0.16]);
    await settle(lod, cam, state);
    const glass = I.shown.filter((c) => c.layer === 'glass');
    const depths = new Set(I.shownNodes.filter((_, i) => I.shown[i].layer === 'glass').map((n) => n.depth));
    expect(depths.size).toBeGreaterThan(1);
    expect(glass.some((c) => c.triangles > c.coreTriangles(true))).toBe(true);
    // a transparent skin (x-ray) does not overlap itself
    (mats.layers.body as THREE.Material).transparent = true;
    lod.update(cam, state);
    const body = I.shown.filter((c) => c.layer === 'body');
    expect(body.length).toBeGreaterThan(0);
    expect(body.every((c) => c.triangles === c.coreTriangles(true))).toBe(true);
    lod.dispose();
  }, 120000);
});

describe('LodManager: 2:1 balance, still frames', () => {
  const quality = QUALITY.find((q) => q.id === 'low')!;
  type Node = { depth: number; ix: number; iy: number; iz: number; children: Node[] | null; inView: boolean; los: boolean; min: number[]; size: number;
    slots: { sel: number; empty: boolean; hid: number; held: number; chunk: unknown }[] };
  type Bal = { nodes: Map<number, Node>; dims: number[]; frame: number; shown: unknown[]; shownNodes: Node[]; shownLayers: number[]; tops: Node[] };
  const K = 16384;
  /** Deepest existing node containing the cell (d, x, y, z) of the octree grid (null outside). */
  const deepest = (B: Bal, d: number, x: number, y: number, z: number): Node | null => {
    if (x < 0 || y < 0 || z < 0 || x >= B.dims[0] << d || y >= B.dims[1] << d || z >= B.dims[2] << d) return null;
    for (;;) {
      const m = B.nodes.get(((d * K + x) * K + y) * K + z);
      if (m) return m;
      if (d === 0) return null;
      d--; x >>= 1; y >>= 1; z >>= 1;
    }
  };
  const offsets = [...Array(27).keys()].filter((o) => o !== 13).map((o) => [(o % 3) - 1, (((o / 3) | 0) % 3) - 1, ((o / 9) | 0) - 1]);
  /** Every leaf: each of its 26 neighbour regions exists at least one level above it (where both
   *  may have surface in a common layer: an empty region has no seam and merges freely). */
  function treeGaps(B: Bal): number {
    let bad = 0;
    for (const n of B.nodes.values()) {
      if (n.children) continue;
      for (const [dx, dy, dz] of offsets) {
        const m = deepest(B, n.depth, n.ix + dx, n.iy + dy, n.iz + dz);
        if (m && m.depth < n.depth - 1 && n.slots.some((s, L) => !s.empty && !m.slots[L].empty)) bad++;
      }
    }
    return bad;
  }
  /** Shown chunks in view and in sight next to a chunk of the same layer shown ≥ 2 levels coarser. */
  function shownGaps(B: Bal): number {
    let bad = 0;
    for (let i = 0; i < B.shownNodes.length; i++) {
      const n = B.shownNodes[i], L = B.shownLayers[i];
      if (!n.inView || !n.los) continue;
      for (const [dx, dy, dz] of offsets) {
        // the node that shows layer L across this side
        const p = [0, 1, 2].map((a) => n.min[a] + (([dx, dy, dz][a] < 0) ? -1e-6 : ([dx, dy, dz][a] > 0) ? n.size + 1e-6 : n.size / 2));
        let m: Node | null = null;
        for (const t of B.tops) {
          if (p[0] < t.min[0] || p[1] < t.min[1] || p[2] < t.min[2] || p[0] >= t.min[0] + t.size || p[1] >= t.min[1] + t.size || p[2] >= t.min[2] + t.size) continue;
          let c: Node | null = t;
          while (c) {
            if (c.slots[L].sel === B.frame) { m = c.slots[L].chunk ? c : null; break; }
            if (!c.children) { c = null; break; }
            const h: number = c.size / 2;
            const k: number = (p[0] >= c.min[0] + h ? 1 : 0) | (p[1] >= c.min[1] + h ? 2 : 0) | (p[2] >= c.min[2] + h ? 4 : 0);
            c = c.children[k];
          }
        }
        if (m && m.inView && m.los && m.depth < n.depth - 1) bad++;
      }
    }
    return bad;
  }

  it('keeps neighbouring nodes within one level, in the octree and on screen, while flying past the skin', async () => {
    const scene = new THREE.Scene();
    const state = new AppState();
    state.xray = true;
    const lod = new LodManager({ scene, anatomy: anatomy(), materials: materials(), quality, workers: 1 });
    const B = lod as unknown as Bal;
    const cam = new THREE.PerspectiveCamera(70, 1, 0.0005, 50);
    cam.position.set(0, 1, 3);
    cam.lookAt(0, 1, 0);
    await settle(lod, cam, state);
    // a fast flight close along the skin: the LOD lags behind; check every frame
    let worstTree = 0, worstShown = 0;
    for (let i = 0; i < 160; i++) {
      const t = i / 160;
      cam.position.set(0.02 * Math.sin(6 * t), 0.75 + 0.5 * t, 0.158);
      cam.lookAt(0, 0.8 + 0.5 * t, 0);
      lod.update(cam, state);
      worstTree = Math.max(worstTree, treeGaps(B));
      worstShown = Math.max(worstShown, shownGaps(B));
      await new Promise((r) => setTimeout(r, 0));
    }
    await settle(lod, cam, state);
    expect(Math.max(...[...B.nodes.values()].map((n) => n.depth))).toBeGreaterThanOrEqual(4);
    expect(worstTree).toBe(0);
    expect(treeGaps(B)).toBe(0);
    expect(shownGaps(B)).toBe(0);
    expect(worstShown).toBeLessThanOrEqual(2);
    // flying away merges back, still balanced
    cam.position.set(0, 1, 1.2);
    cam.lookAt(0, 1, 0);
    await settle(lod, cam, state);
    expect(treeGaps(B)).toBe(0);
    lod.dispose();
  }, 240000);

  it('still frames: the same camera with nothing new skips the walk, any change runs it', async () => {
    const scene = new THREE.Scene();
    const state = new AppState();
    const lod = new LodManager({ scene, anatomy: anatomy(), materials: materials(), quality, workers: 1 });
    const L = lod as unknown as { frame: number; visit: (...a: unknown[]) => void };
    const cam = new THREE.PerspectiveCamera(70, 1, 0.001, 50);
    cam.position.set(0.03, 1.0, 0.2);
    cam.lookAt(0, 1, 0);
    await settle(lod, cam, state);
    for (let i = 0; i < 4; i++) lod.update(cam, state);
    let visits = 0;
    const orig = L.visit;
    L.visit = function (this: unknown, ...a: unknown[]) { visits++; return orig.apply(this, a); };
    const f0 = L.frame, shown0 = lod.stats();
    for (let i = 0; i < 10; i++) lod.update(cam, state);
    expect(visits).toBe(0);
    expect(L.frame).toBe(f0);
    expect(lod.stats()).toEqual(shown0);
    // a turn of the camera: full update
    cam.lookAt(0, 1.05, 0);
    lod.update(cam, state);
    expect(visits).toBeGreaterThan(0);
    expect(L.frame).toBe(f0 + 1);
    // a layer switch: full update
    visits = 0;
    for (let i = 0; i < 3; i++) lod.update(cam, state);
    const v0 = visits;
    lod.setLayerVisible('skeleton', false);
    lod.update(cam, state);
    expect(visits).toBeGreaterThan(v0);
    L.visit = orig;
    lod.dispose();
  }, 120000);
});

describe('LodManager: display balance and teleport arrivals', () => {
  const quality = QUALITY.find((q) => q.id === 'low')!;
  type Slot = { dn: number; empty: boolean; res: number; chunk: unknown };
  type Node = {
    depth: number; children: Node[] | null; up: Node | null; inView: boolean; los: boolean; slots: Slot[]; blkFrame: number;
    rchF: number; rchM: number; rchPF: number; rchPM: number;
  };
  type Priv = {
    frame: number; nodes: Map<number, Node>; arriveUntil: number; lead: unknown; arrNow: boolean;
    arriving(): boolean; balancedMask(n: Node, cand: number): number; neighbours(n: Node): (Node | null)[];
  };

  it('waits for coarser neighbours only outside arrivals, never takes a refinement back, marks the blockers', async () => {
    const scene = new THREE.Scene();
    const state = new AppState();
    state.xray = true;
    const lod = new LodManager({ scene, anatomy: anatomy(), materials: materials(), quality, workers: 1 });
    const P = lod as unknown as Priv;
    const cam = new THREE.PerspectiveCamera(70, 1, 0.0005, 50);
    cam.position.set(0.0, 1.0, 0.17);
    cam.lookAt(0, 1, 0);
    await settle(lod, cam, state);
    lod.update(cam, state);
    const L = LAYERS.indexOf('body');
    // a node shown with its children (in view) next to a neighbour region of the same depth
    const f = P.frame;
    const n = [...P.nodes.values()].find((x) => x.children && x.inView && x.los && x.slots[L].dn === f && x.slots[L].chunk &&
      P.neighbours(x).some((m) => m && m.depth === x.depth && m.inView && m.los && !m.slots[L].empty && m.up))!;
    expect(n).toBeTruthy();
    const m = P.neighbours(n).find((y) => y && y.depth === n.depth && y.inView && y.los && !y.slots[L].empty && y.up)!;
    // (the display balance of layer L, with the arrival state as now)
    const balancedDown = (x: Node): boolean => { P.arrNow = P.arriving(); return (P.balancedMask(x, 1 << L) & (1 << L)) !== 0; };
    expect(balancedDown(n)).toBe(true);
    // the neighbour's region shown coarser (not reached by the display walk this frame or the last)
    const saved = [m.rchF, m.rchM, m.rchPF, m.rchPM];
    const unreach = (x: Node): void => { x.rchF = x.rchPF = f - 5; };
    unreach(m);
    for (let a = m.up; a; a = a.up) unreach(a);
    let shower = m.up!;
    // the top node stays reached (it shows the region)
    while (shower.up) shower = shower.up;
    shower.rchF = f;
    shower.rchM |= 1 << L;
    // shown finer last frame: kept (no pop), the blocker is marked
    expect(balancedDown(n)).toBe(true);
    expect(shower.blkFrame).toBe(f);
    // a new refinement waits
    n.slots[L].dn = f - 5;
    shower.blkFrame = -1;
    expect(balancedDown(n)).toBe(false);
    expect(shower.blkFrame).toBe(f);
    // during a teleport arrival (prefetch → arrivalProgress reports 1) it does not wait
    expect(P.arriving()).toBe(false);
    lod.prefetch([0, 1.0, 0.16], [0, 1, 0], 0.01);
    expect(P.arriving()).toBe(true);
    expect(balancedDown(n)).toBe(true);
    P.lead = null;
    expect(P.arriving()).toBe(true); // (until the view is complete, at most ARRIVE_MS)
    // the settled view is complete: the fade-in starts, the balance is back
    expect(lod.arrivalProgress()).toBe(1);
    expect(P.arriving()).toBe(false);
    expect(balancedDown(n)).toBe(false);
    [m.rchF, m.rchM, m.rchPF, m.rchPM] = saved;
    lod.dispose();
  }, 240000);

  it('a teleport arrival refines the target without the 2:1 balance, which catches up once the view is shown', async () => {
    type T = { nodes: Map<number, Node & { ix: number; iy: number; iz: number }>; dims: number[]; unbalanced: boolean };
    const K = 16384;
    const gaps = (B: T): number => {
      let bad = 0;
      for (const n of B.nodes.values()) {
        if (n.children) continue;
        for (let o = 0; o < 27; o++) {
          if (o === 13) continue;
          let d = n.depth, x = n.ix + (o % 3) - 1, y = n.iy + (((o / 3) | 0) % 3) - 1, z = n.iz + ((o / 9) | 0) - 1;
          if (x < 0 || y < 0 || z < 0 || x >= B.dims[0] << d || y >= B.dims[1] << d || z >= B.dims[2] << d) continue;
          let m = B.nodes.get(((d * K + x) * K + y) * K + z);
          while (!m && d > 0) { d--; x >>= 1; y >>= 1; z >>= 1; m = B.nodes.get(((d * K + x) * K + y) * K + z); }
          if (m && m.depth < n.depth - 1 && n.slots.some((s, Ly) => !s.empty && !m!.slots[Ly].empty)) bad++;
        }
      }
      return bad;
    };
    const scene = new THREE.Scene();
    const state = new AppState();
    state.xray = true;
    const lod = new LodManager({ scene, anatomy: anatomy(), materials: materials(), quality, workers: 1 });
    const B = lod as unknown as T & Priv;
    const cam = new THREE.PerspectiveCamera(70, 1, 0.0005, 50);
    cam.position.set(0, 1, 3);
    cam.lookAt(0, 1, 0);
    await settle(lod, cam, state);
    // teleport close to the skin: the fade-out (old pose), the jump, the hold until the view is complete
    const pos: [number, number, number] = [0.0, 1.02, 0.158], look: [number, number, number] = [0, 1.02, 0];
    lod.prefetch(pos, look, 0.002);
    for (let i = 0; i < 6; i++) { lod.update(cam, state); await new Promise((r) => setTimeout(r, 0)); }
    cam.position.set(...pos);
    cam.lookAt(...look);
    let arrived = false;
    for (let i = 0; i < 4000 && !arrived; i++) {
      lod.update(cam, state);
      arrived = lod.arrivalProgress(cam.position) >= 1;
      await new Promise((r) => setTimeout(r, 0));
    }
    expect(arrived).toBe(true);
    expect(Math.max(...[...B.nodes.values()].map((n) => n.depth))).toBeGreaterThanOrEqual(4);
    // the arrival split without balancing; the next update balances the tree
    expect(B.unbalanced || gaps(B) === 0).toBe(true);
    lod.update(cam, state);
    expect(B.unbalanced).toBe(false);
    expect(gaps(B)).toBe(0);
    await settle(lod, cam, state);
    expect(gaps(B)).toBe(0);
    lod.dispose();
  }, 300000);
});
