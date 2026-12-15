import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { AppState, QUALITY } from '../src/app/state';
import { LodManager } from '../src/meshing/LodManager';
import { anatomy, materials, settle } from './lib/lodScene';

// LodManager with the in-thread mesher: 2:1 balance, still frames. The describe blocks of this suite are split over
// tests/meshing-lod*.test.ts so that they run in parallel (each waits mostly on the in-thread mesher's
// timers); the scene and the settle loop are in tests/lib/lodScene.ts.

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

});
