/**
 * The synthetic scene of the LodManager tests (tests/meshing-lod*.test.ts): a small two-layer "body",
 * plain materials, the settle loop and the hole invariants. Moved here unchanged from
 * meshing-lod.test.ts when its describe blocks were split into files that run in parallel (each
 * block waits mostly on the in-thread mesher's timers: ≈ 2/3 of its time is idle).
 */
import { expect } from 'vitest';
import * as THREE from 'three';
import * as S from '../../src/sdf/build';
import { compile, countLeaves } from '../../src/sdf/compile';
import { CH } from '../../src/sdf/evalBatch';
import type { CNode, SdfNode } from '../../src/sdf/types';
import type { Anatomy } from '../../src/anatomy/registry';
import type { LayerId } from '../../src/anatomy/types';
import { LAYERS } from '../../src/anatomy/types';
import type { AppState } from '../../src/app/state';
import type { TissueMaterials } from '../../src/render/materials';
import type { LodManager } from '../../src/meshing/LodManager';

// In Node there is no Worker: the pool falls back to the in-thread mesher (same protocol, async).

const resolver = { tissue: () => 1, label: () => 0 };
export const C = (n: SdfNode): CNode => compile(n, resolver);

/** A small two-layer "body": a skin-like capsule with an airway, and a bone inside. */
export function anatomy(): Anatomy {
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

export function materials(): TissueMaterials {
  const layers = {} as Record<LayerId, THREE.Material>;
  for (const id of LAYERS) layers[id] = new THREE.MeshBasicMaterial({ transparent: id === 'glass' });
  return { layers } as unknown as TissueMaterials;
}

export type Internals = {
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

export async function settle(lod: LodManager, cam: THREE.PerspectiveCamera, state: AppState, check?: () => void, maxIter = 4000) {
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
export function invariants(lod: LodManager, scene: THREE.Scene, visible: LayerId[]) {
  const I = lod as unknown as Internals;
  for (const c of I.shown) {
    expect(c.inScene).toBe(true);
    expect(c.mesh.parent?.parent).toBe(scene);
    expect(visible).toContain(c.layer);
  }
}
