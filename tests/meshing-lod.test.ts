import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { LAYERS } from '../src/anatomy/types';
import { AppState, QUALITY } from '../src/app/state';
import { LodManager } from '../src/meshing/LodManager';
import { anatomy, materials, settle, invariants, type Internals } from './lib/lodScene';

// LodManager with the in-thread mesher: top level, refinement, merges, layers and quality; the teleport
// arrival. The describe blocks of this suite are split over tests/meshing-lod*.test.ts so that they run
// in parallel (each waits mostly on the in-thread mesher's timers); the scene and the settle loop are in
// tests/lib/lodScene.ts. The teleport arrival stays here, after the long refinement test, as it ran in
// the original single file: its rebalance must fit one frame's 2 ms heavy-work budget, which it does
// with a warm JIT (≈ 0.7 ms) and late in the run, but not reliably first thing in a fresh process
// under the load of the whole suite (≈ 1.4–2 ms).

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
    // the arrival split without balancing; the next updates balance the tree (one on a free computer, a few on a
    // busy one: the work is limited to a few milliseconds per frame)
    expect(B.unbalanced || gaps(B) === 0).toBe(true);
    for (let i = 0; i === 0 || (B.unbalanced && i < 60); i++) lod.update(cam, state);
    expect(B.unbalanced).toBe(false);
    expect(gaps(B)).toBe(0);
    await settle(lod, cam, state);
    expect(gaps(B)).toBe(0);
    lod.dispose();
  }, 300000);
});
