import { describe, it, expect, vi, afterEach } from 'vitest';
import * as THREE from 'three';
import * as S from '../src/sdf/build';
import { compile, countLeaves } from '../src/sdf/compile';
import { CH } from '../src/sdf/evalBatch';
import type { CNode, SdfNode } from '../src/sdf/types';
import type { Anatomy } from '../src/anatomy/registry';
import type { LayerId } from '../src/anatomy/types';
import { LAYERS } from '../src/anatomy/types';
import { AppState, QUALITY } from '../src/app/state';
import type { TissueMaterials } from '../src/render/materials';
import { LodManager } from '../src/meshing/LodManager';
import { CLASSES_FOR_DIFF } from '../src/meshing/chunkMesh';
import { createMesherCore } from '../src/meshing/mesherCore';
import type { InitMsg, MeshRequest, MeshResponse } from '../src/meshing/protocol';

// Incremental walk (LodManager.visit): replaying unchanged subtrees gives exactly the walk of the
// whole octree. Two managers on the same anatomy, one incremental, one walking everything, are fed
// the same camera path and the same mesh results (a synchronous in-thread mesher, a frozen clock:
// no time budget cuts a frame short), so their trees, θ, budgets and displays must agree frame by
// frame.

const resolver = { tissue: () => 1, label: () => 0 };
const C = (n: SdfNode): CNode => compile(n, resolver);

/** A small "body": a skin-like capsule with an airway (open at the top), a bone and an organ. */
function anatomy(): Anatomy {
  const hull = S.capsule([0, 0.7, 0], [0, 1.3, 0], 0.15);
  const airway = S.capsule([0, 0.8, 0], [0, 1.5, 0.05], 0.02);
  const body = C(S.subtract(S.union(S.subtract(hull, S.offset(hull, -0.004)), S.offset(airway, 0.002)), airway));
  const bone = C(S.subtract(S.capsule([0.06, 0.75, 0], [0.06, 1.25, 0], 0.02), airway));
  const organ = C(S.subtract(S.sphere([-0.07, 0.95, 0.02], 0.045), S.offset(airway, 0.004)));
  const layers = {} as Anatomy['layers'];
  for (const id of LAYERS) {
    const root = id === 'body' ? body : id === 'skeleton' ? bone : id === 'organs' ? organ : null;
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

type Node = {
  key: number; depth: number; alive: boolean; children: Node[] | null; up: Node | null;
  stHeld: number; hidMask: number; slots: { res: number; empty: boolean; sel: number; chunk: unknown }[];
};
type Internals = {
  nodes: Map<number, Node>;
  tops: Node[];
  shown: { res: number }[];
  shownNodes: Node[];
  shownLayers: number[];
  theta: number;
  estTris: number;
  estRaw: number;
  leafN: number;
  frame: number;
  visibleIdx: number[];
  walked: number;
  replayed: number;
  heavyMs: number;
  results: MeshResponse[];
  pool: { dispose(): void; init?: InitMsg } | null;
};

/** Replace the manager's worker pool by a synchronous in-thread mesher (results in dispatch order). */
function syncPool(lod: LodManager): void {
  const I = lod as unknown as Internals & { pool: unknown };
  const old = I.pool as { dispose(): void; init: InitMsg };
  const init = old.init;
  old.dispose();
  const handle = createMesherCore((msg) => I.results.push(msg as MeshResponse), (task) => task());
  handle(init);
  I.pool = {
    size: 1, perWorker: 1000, free: 1000, inflight: 0,
    submit(req: MeshRequest) { handle(req); return true; },
    takes: () => true,
    cancel() {},
    dispose() {},
  } as unknown as Internals['pool'];
}

/** What a frame decided: the octree, θ, the budget estimate and the display. */
function snapshot(lod: LodManager) {
  const I = lod as unknown as Internals;
  return {
    nodes: [...I.nodes.keys()].sort((a, b) => a - b).join(','),
    theta: I.theta,
    leaves: I.leafN,
    est: I.estTris,
    raw: I.estRaw,
    shown: I.shownNodes.map((n, i) => `${n.key}:${I.shownLayers[i]}:${I.shown[i].res}`).join(' '),
  };
}

/** The skirt classes drawn by every shown chunk are those its seams need now (incremental skirt
 *  updates = recomputing every chunk). */
function skirtsCurrent(lod: LodManager): void {
  const I = lod as unknown as Internals & { seamless(n: Node, dx: number, dy: number, dz: number, L: number): boolean; noSkirts: boolean[] };
  I.shown.forEach((c, i) => {
    const n = I.shownNodes[i], L = I.shownLayers[i];
    let mask = 0;
    if (!I.noSkirts[L]) {
      let diff = 0;
      for (let o = 1; o < 8; o++) if (!I.seamless(n, o & 1, (o >> 1) & 1, (o >> 2) & 1, L)) diff |= 1 << o;
      mask = CLASSES_FOR_DIFF[diff];
    }
    expect((c as unknown as { classMask: number }).classMask).toBe(mask & 0xfe);
  });
}

/** No holes: every leaf region shows each visible layer at some node on its path from the top (or
 *  the layer is empty / hidden / held there). */
function noHoles(lod: LodManager): void {
  const I = lod as unknown as Internals;
  const f = I.frame;
  for (const top of I.tops)
    for (const L of I.visibleIdx) {
      const rec = (n: Node, shownAbove: boolean): void => {
        const s = n.slots[L];
        const here = shownAbove || s.empty || s.sel === f || !!((n.hidMask | n.stHeld) & (1 << L));
        if (n.children) for (const c of n.children) rec(c, here);
        // a region without any result for the layer yet (startup) cannot show it
        else if (!here && (s.res > 0 || hasAncestorResult(n, L))) throw new Error(`hole: node ${n.key} layer ${L}`);
      };
      rec(top, false);
    }
}
function hasAncestorResult(n: Node, L: number): boolean {
  for (let a: Node | null = n; a; a = a.up) if (a.slots[L].res > 0 && !a.slots[L].empty) return true;
  return false;
}

/** Deterministic pseudo-random numbers (mulberry32). */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

afterEach(() => vi.restoreAllMocks());

describe('LodManager: incremental walk', () => {
  it('replaying unchanged subtrees gives exactly the full walk on randomized camera paths (no holes)', async () => {
    // a frozen clock: no time budget (uploads, heavy work, panorama slices) depends on the load
    const t0 = performance.now();
    vi.spyOn(performance, 'now').mockReturnValue(t0);
    const quality = QUALITY.find((q) => q.id === 'low')!;
    const make = (incremental: boolean) => {
      const scene = new THREE.Scene();
      const lod = new LodManager({ scene, anatomy: anatomy(), materials: materials(), quality, workers: 1 });
      lod.tuning.incremental = incremental;
      syncPool(lod);
      return lod;
    };
    const A = make(true), B = make(false);
    const state = new AppState();
    state.xray = false;
    const cam = new THREE.PerspectiveCamera(70, 1.3, 0.001, 50);
    cam.userData.viewportHeight = 720;
    // (LOD_SEED: another path for local runs)
    const rnd = rng(Number(process.env.LOD_SEED) || 7);
    // poses: outside the body, close to the skin, in the airway; each held for a while and turned
    const spots: [number, number, number][] = [[0, 1, 0.6], [0.12, 1.05, 0.2], [0, 1.2, 0.17], [0, 1.1, 0.012], [0.01, 1.35, 0.03], [-0.25, 0.9, 0.1]];
    let frames = 0, replayed = 0, walked = 0;
    for (let leg = 0; leg < 14; leg++) {
      const p = spots[Math.floor(rnd() * spots.length)];
      const pos = new THREE.Vector3(p[0] + (rnd() - 0.5) * 0.01, p[1] + (rnd() - 0.5) * 0.01, p[2] + (rnd() - 0.5) * 0.005);
      const inAir = p[2] < 0.05;
      state.effectiveScale = inAir ? 0.004 : 0.05 + rnd() * 0.2;
      let yaw = rnd() * Math.PI * 2, pitch = (rnd() - 0.5) * 0.6;
      const kind = rnd();
      for (let i = 0; i < 24; i++) {
        // turning in place (most legs), small moves (some), standing (the rest)
        if (kind < 0.6) yaw += 0.03 + rnd() * 0.05;
        else if (kind < 0.85) pos.x += (rnd() - 0.5) * 0.002;
        if (i % 7 === 3) pitch += (rnd() - 0.5) * 0.1;
        cam.position.copy(pos);
        cam.lookAt(pos.x + Math.cos(yaw) * Math.cos(pitch), pos.y + Math.sin(pitch), pos.z + Math.sin(yaw) * Math.cos(pitch));
        A.update(cam, state);
        B.update(cam, state);
        const a = snapshot(A), b = snapshot(B);
        // (the budget sums add subtree sums on replay: equal up to rounding)
        expect(Math.abs(a.est - b.est)).toBeLessThanOrEqual(1e-9 * b.est + 1e-6);
        expect(Math.abs(a.raw - b.raw)).toBeLessThanOrEqual(1e-9 * b.raw + 1e-6);
        expect({ ...a, est: 0, raw: 0 }).toEqual({ ...b, est: 0, raw: 0 });
        noHoles(A);
        skirtsCurrent(A);
        const IA = A as unknown as Internals;
        replayed += IA.replayed;
        walked += IA.walked;
        frames++;
        // (panoramas of the in-thread occlusion core arrive in a later task, the same for both)
        if (i % 5 === 4) await new Promise((r) => setTimeout(r, 0));
      }
    }
    // the incremental walk did replay a good part of the tree
    expect(frames).toBeGreaterThan(300);
    expect(replayed).toBeGreaterThan(0.2 * (walked + replayed));
    A.dispose();
    B.dispose();
  }, 600000);

  it('heavy work is spread over frames within the time budget', async () => {
    // a clock that advances 1 ms per call: lumenWallIn first evaluations and the rebalance must stop
    // once the frame's budget is used up, and still finish over the following frames
    let t = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => (t += 0.25));
    const quality = QUALITY.find((q) => q.id === 'low')!;
    const scene = new THREE.Scene();
    const lod = new LodManager({ scene, anatomy: anatomy(), materials: materials(), quality, workers: 1 });
    syncPool(lod);
    const state = new AppState();
    state.xray = false;
    state.effectiveScale = 0.004;
    const cam = new THREE.PerspectiveCamera(70, 1.3, 0.001, 50);
    cam.userData.viewportHeight = 720;
    cam.position.set(0, 1.1, 0.012);
    cam.lookAt(0, 1.3, 0.03);
    const I = lod as unknown as Internals;
    let maxHeavy = 0, frames = 0;
    for (let i = 0; i < 3000; i++) {
      lod.update(cam, state);
      maxHeavy = Math.max(maxHeavy, I.heavyMs);
      frames++;
      if (i % 10 === 9) await new Promise((r) => setTimeout(r, 0));
      if (i > 20 && lod.stats().pending === 0) break;
    }
    // (an evaluation that starts just under the budget finishes: a few clock ticks here)
    expect(maxHeavy).toBeGreaterThan(0);
    expect(maxHeavy).toBeLessThanOrEqual(6 + 3);
    expect(lod.stats().pending).toBe(0);
    noHoles(lod);
    lod.dispose();
  }, 600000);

  it('animated anatomy: shown chunks\' bounding spheres grow by the displacement bound while it is set', () => {
    const quality = QUALITY.find((q) => q.id === 'low')!;
    const scene = new THREE.Scene();
    const lod = new LodManager({ scene, anatomy: anatomy(), materials: materials(), quality, workers: 1 });
    syncPool(lod);
    const state = new AppState();
    state.xray = true;
    state.effectiveScale = 0.2;
    const cam = new THREE.PerspectiveCamera(70, 1.3, 0.001, 50);
    cam.userData.viewportHeight = 720;
    cam.position.set(0, 1, 0.6);
    cam.lookAt(0, 1, 0);
    for (let i = 0; i < 40; i++) lod.update(cam, state);
    const I = lod as unknown as { shown: { geometry: THREE.BufferGeometry; mesh: THREE.Mesh }[] };
    expect(I.shown.length).toBeGreaterThan(0);
    const r0 = I.shown.map((c) => c.geometry.boundingSphere!.radius);
    const boxes: number[][] = [];
    lod.setDisplacement((b) => { boxes.push([...b]); return b[4] > 1 ? 0.003 : 0; });
    lod.update(cam, state);
    I.shown.forEach((c, i) => {
      const bb = c.geometry.boundingBox!, y1 = bb.max.y + c.mesh.position.y;
      expect(c.geometry.boundingSphere!.radius).toBeCloseTo(r0[i] + (y1 > 1 ? 0.003 : 0), 9);
    });
    // asked for the chunks' world boxes
    expect(boxes.length).toBeGreaterThanOrEqual(I.shown.length);
    expect(boxes.every((b) => b[3] >= b[0] && b[4] >= b[1] && b[5] >= b[2])).toBe(true);
    // off: the spheres are as meshed again, and nothing is asked any more
    lod.setDisplacement(null);
    const n = boxes.length;
    lod.update(cam, state);
    I.shown.forEach((c, i) => expect(c.geometry.boundingSphere!.radius).toBeCloseTo(r0[i], 12));
    expect(boxes.length).toBe(n);
    lod.dispose();
  }, 600000);
});
