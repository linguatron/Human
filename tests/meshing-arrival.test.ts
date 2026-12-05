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
import { CHUNK_RENDER_ORDER } from '../src/meshing/chunkMesh';
import { QUERY_RENDER_ORDER } from '../src/meshing/occlusionQuery';

// LOD behaviour of iteration 4: teleport arrival (prefetch, readiness), thin layers in X-ray, the
// camera probe, the budget prediction / trim. In Node the pool meshes in-thread (same protocol).

const resolver = { tissue: () => 1, label: () => 0 };
const C = (n: SdfNode): CNode => compile(n, resolver);

/** Skin capsule with an airway, a bone, and a thin vessel (1.2 mm radius) along the bone. */
function anatomy(): Anatomy {
  const hull = S.capsule([0, 0.7, 0], [0, 1.3, 0], 0.15);
  const airway = S.capsule([0, 0.8, 0], [0, 1.5, 0.05], 0.02);
  const body = C(S.subtract(S.union(S.subtract(hull, S.offset(hull, -0.004)), S.offset(airway, 0.002)), airway));
  const bone = C(S.subtract(S.capsule([0.06, 0.75, 0], [0.06, 1.25, 0], 0.02), airway));
  const vessel = C(S.capsule([0.1, 0.75, 0.02], [0.1, 1.25, 0.02], 0.0012));
  const layers = {} as Anatomy['layers'];
  for (const id of LAYERS) {
    const root = id === 'body' ? body : id === 'skeleton' ? bone : id === 'vessels' ? vessel : null;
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

type Node = { depth: number; min: number[]; size: number; children: Node[] | null; slots: { res: number; empty: boolean; chunk: { res: number } | null }[] };
type Internals = {
  nodes: Map<number, Node>;
  shown: { mesh: THREE.Mesh; layer: LayerId; res: number; triangles: number }[];
  shownNodes: Node[];
  theta: number;
  estTris: number;
  probeEvals: number;
  trimmed: number;
};

const low = QUALITY.find((q) => q.id === 'low')!;
const camAt = (p: V3, look: V3 = [0, 1, 0], vh = 600) => {
  const cam = new THREE.PerspectiveCamera(70, 4 / 3, 0.001, 50);
  cam.position.set(p[0], p[1], p[2]);
  cam.lookAt(look[0], look[1], look[2]);
  cam.userData.viewportHeight = vh;
  cam.updateMatrixWorld();
  return cam;
};
const tick = () => new Promise((r) => setTimeout(r, 0));

async function settle(lod: LodManager, cam: THREE.PerspectiveCamera, state: AppState, maxIter = 4000) {
  for (let i = 0; i < maxIter; i++) {
    lod.update(cam, state);
    await tick();
    if (i > 5 && lod.stats().pending === 0) {
      lod.update(cam, state);
      if (lod.stats().pending === 0) return;
    }
  }
  throw new Error('LOD did not settle');
}

/** Deepest node containing p. */
function depthAt(I: Internals, p: V3): number {
  let d = -1;
  for (const n of I.nodes.values()) {
    const m = n.min, s = n.size;
    if (p[0] >= m[0] && p[0] <= m[0] + s && p[1] >= m[1] && p[1] <= m[1] + s && p[2] >= m[2] && p[2] <= m[2] + s) d = Math.max(d, n.depth);
  }
  return d;
}

describe('budget prediction with leaf boxes', () => {
  it('predicts a leaf far too coarse child by child: no θ overshoot after a teleport', () => {
    const view = { pxPerRad: 548, eps: 0.003 };
    // a top-level leaf (0.25 m, 24 cells) with the camera inside it: 1900 px cells
    const err = [screenError(0.25 / 24, 0, view)];
    expect(err[0]).toBeGreaterThan(1000);
    const tris = [100], depth = [0];
    const closed = budgetThreshold(err, tris, depth, 1, 5.67, 1.6e6, 7);
    const geo = budgetThreshold(err, tris, depth, 1, 5.67, 1.6e6, 7, 1.6, undefined, Infinity,
      { min: [0, 0, 0], size: [0.25], cam: [0.1, 0.1, 0.1], view, res: 24 });
    // the closed form assumes all 8^7 descendants split (×4^7 triangles): θ rises (it used to hit
    // its maximum, 16 × the target, for a second after a teleport); child by child it fits
    expect(closed).toBeGreaterThan(5.67 * 2);
    expect(geo).toBe(5.67);
    // a far leaf (one split) predicts the same either way
    const e2 = [12], g2 = { min: [0, 0, 0], size: [0.25], cam: [3, 3, 3], view, res: 24 };
    expect(budgetThreshold(e2, [1e6], [0], 1, 5.67, 2e6, 7, 1.6, undefined, Infinity, g2))
      .toBeCloseTo(budgetThreshold(e2, [1e6], [0], 1, 5.67, 2e6, 7), 6);
  });
});

describe('teleport arrival: prefetch and readiness', () => {
  it('refines around the target before the jump without merging the old view, then reports readiness there', async () => {
    const state = new AppState();
    state.effectiveScale = 0.05;
    state.xray = true; // (no occlusion model: every layer counts)
    const lod = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: low, workers: 1 });
    const I = lod as unknown as Internals;
    const camA = camAt([0, 1, 0.6], [0, 1, 0]);
    await settle(lod, camA, state);
    const target: V3 = [0.06, 0.8, 0.03];
    const before = new Set(I.nodes.keys());
    const d0 = depthAt(I, target);
    // the teleport starts: the camera is still at A for the fade-out
    lod.prefetch(target, [0.06, 0.9, 0.03], 0.01);
    // (until the target region is finer: under load the in-thread mesher delivers fewer results per
    // update; the prefetch itself lasts PREFETCH_MS)
    for (let i = 0; i < 300 && (i < 60 || depthAt(I, target) <= d0 + 1); i++) {
      lod.update(camA, state);
      await tick();
    }
    // nothing of the old view merged; the target region got finer
    for (const k of before) expect(I.nodes.has(k)).toBe(true);
    expect(depthAt(I, target)).toBeGreaterThan(d0 + 1);
    // readiness is about the camera's own position: 0 for another one
    expect(lod.arrivalProgress({ x: 1, y: 1, z: 1 })).toBe(0);
    // the jump
    const camB = camAt(target, [0.06, 0.9, 0.03]);
    state.effectiveScale = 0.01;
    lod.update(camB, state);
    const p0 = lod.arrivalProgress(camB.position);
    await settle(lod, camB, state);
    expect(p0).toBeLessThan(1);
    expect(lod.arrivalProgress(camB.position)).toBe(1);
    lod.dispose();
  }, 120000);

  it('the prefetch expires when the camera never gets there', async () => {
    const state = new AppState();
    state.effectiveScale = 0.05;
    state.xray = true;
    const lod = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: low, workers: 1 });
    const camA = camAt([0, 1, 0.6], [0, 1, 0]);
    await settle(lod, camA, state);
    lod.prefetch([0.06, 0.8, 0.03], [0.06, 0.9, 0.03], 0.01);
    lod.update(camA, state);
    expect(lod.arrivalProgress(camA.position)).toBe(0);
    await new Promise((r) => setTimeout(r, 1600));
    await settle(lod, camA, state);
    expect(lod.arrivalProgress(camA.position)).toBe(1);
    lod.dispose();
  }, 120000);
});

describe('thin layers in X-ray', () => {
  it('vessels are meshed with cells of at most 2.7 mm in X-ray, at the base resolution otherwise', async () => {
    const state = new AppState();
    state.effectiveScale = 0.1;
    const lod = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: low, workers: 1 });
    const I = lod as unknown as Internals;
    const cam = camAt([0.1, 1, 1.5], [0.1, 1, 0]);
    const vesselCells = () => I.shown.map((c, i) => ({ c, n: I.shownNodes[i] })).filter(({ c }) => c.layer === 'vessels')
      .map(({ c, n }) => n.size / c.res);
    state.xray = true;
    await settle(lod, cam, state);
    const xr = vesselCells();
    expect(xr.length).toBeGreaterThan(0);
    // (at most 4× the base resolution: 0.25 m / 64 at the top level of "low")
    for (const cell of xr) expect(cell).toBeLessThanOrEqual(Math.max(0.0027, 0.25 / (4 * low.chunkRes)) * 1.0001);
    expect(I.shown.filter((c) => c.layer === 'vessels').every((c) => c.res > low.chunkRes)).toBe(true);
    // other layers keep the base resolution
    for (let i = 0; i < I.shown.length; i++) if (I.shown[i].layer !== 'vessels') expect(I.shown[i].res).toBe(low.chunkRes);
    // (without the skin: no occlusion model hiding the vessel)
    state.xray = false;
    lod.setLayerVisible('body', false);
    await settle(lod, cam, state);
    const plain = vesselCells();
    expect(plain.length).toBeGreaterThan(0);
    for (let i = 0; i < I.shown.length; i++) expect(I.shown[i].res).toBe(low.chunkRes);
    expect(Math.max(...plain)).toBeGreaterThan(0.0027);
    lod.dispose();
  }, 120000);
});

describe('camera probe', () => {
  it('gliding along a wall with the flight model\'s clearance evaluates no solid layer', async () => {
    const run = async (wallDist: number) => {
      const state = new AppState();
      state.effectiveScale = 0.02;
      const lod = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: low, workers: 1 });
      const I = lod as unknown as Internals;
      // in the airway (radius 2 cm) 1.5 cm from its wall, moving 1 mm per frame along it
      state.wallDist = wallDist;
      lod.update(camAt([0.005, 1.0, 0.0], [0.005, 1.2, 0]), state);
      const e0 = I.probeEvals;
      for (let i = 1; i <= 40; i++) lod.update(camAt([0.005, 1.0 + i * 0.001, 0.0], [0.005, 1.2, 0]), state);
      const evals = I.probeEvals - e0;
      const culling = lod.debug().culling;
      lod.dispose();
      return { evals, culling };
    };
    const hint = await run(0.015), none = await run(10);
    // without a clearance (collisions and auto-scale off) the layers near the camera are evaluated as
    // their bounds run out; with it, nothing (the hull is far: not evaluated either)
    expect(hint.evals).toBe(0);
    expect(none.evals).toBeGreaterThan(5);
    expect(hint.culling).toBe(true);
    expect(none.culling).toBe(true);
  });
});

describe('triangle budget: trim of the hysteresis band', () => {
  it('a tree left over from a close-up merges down to the budget', async () => {
    const state = new AppState();
    state.xray = true;
    state.effectiveScale = 0.01;
    const q = { ...low, pixelError: 4 };
    const lod = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: q, workers: 1 });
    const I = lod as unknown as Internals;
    await settle(lod, camAt([0, 1, 0.2], [0, 1, 0]), state);
    const tris = I.estTris;
    // the same view with a third of the budget: θ rises, and the families in the band merge
    const tight = { ...q, triBudget: Math.round(tris / 3) };
    lod.setQuality(tight);
    // (the merges are spread over frames within the heavy-work budget: a few frames under load)
    for (let i = 0; i < 60 && !(i >= 3 && I.estTris <= tight.triBudget * 1.06); i++) lod.update(camAt([0, 1, 0.2], [0, 1, 0]), state);
    expect(I.estTris).toBeLessThanOrEqual(tight.triBudget * 1.06);
    lod.dispose();
  }, 600000);
});

describe('draw order', () => {
  it('occlusion queries run after the anatomy chunks and before every other object', () => {
    expect(CHUNK_RENDER_ORDER).toBeLessThan(QUERY_RENDER_ORDER);
    expect(QUERY_RENDER_ORDER).toBeLessThan(0);
  });
});
