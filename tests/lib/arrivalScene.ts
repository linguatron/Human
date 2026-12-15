/**
 * The synthetic scene of the LOD arrival tests (tests/meshing-arrival*.test.ts): skin, airway, bone and
 * a thin vessel, plain materials, the camera helper and the settle loop. Moved here unchanged from
 * meshing-arrival.test.ts when the slow trim test went to a file of its own (the two run in parallel).
 */
import * as THREE from 'three';
import * as S from '../../src/sdf/build';
import { compile, countLeaves } from '../../src/sdf/compile';
import { CH } from '../../src/sdf/evalBatch';
import type { CNode, SdfNode, V3 } from '../../src/sdf/types';
import type { Anatomy } from '../../src/anatomy/registry';
import type { LayerId } from '../../src/anatomy/types';
import { LAYERS } from '../../src/anatomy/types';
import { QUALITY, type AppState } from '../../src/app/state';
import type { TissueMaterials } from '../../src/render/materials';
import type { LodManager } from '../../src/meshing/LodManager';

const resolver = { tissue: () => 1, label: () => 0 };
const C = (n: SdfNode): CNode => compile(n, resolver);

/** Skin capsule with an airway, a bone, and a thin vessel (1.2 mm radius) along the bone. */
export function anatomy(): Anatomy {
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

export function materials(): TissueMaterials {
  const layers = {} as Record<LayerId, THREE.Material>;
  for (const id of LAYERS) layers[id] = new THREE.MeshBasicMaterial({ transparent: id === 'glass' });
  return { layers } as unknown as TissueMaterials;
}

export type Node = { depth: number; min: number[]; size: number; children: Node[] | null; slots: { res: number; empty: boolean; chunk: { res: number } | null }[] };
export type Internals = {
  nodes: Map<number, Node>;
  shown: { mesh: THREE.Mesh; layer: LayerId; res: number; triangles: number }[];
  shownNodes: Node[];
  theta: number;
  estTris: number;
  probeEvals: number;
  trimmed: number;
};

export const low = QUALITY.find((q) => q.id === 'low')!;
export const camAt = (p: V3, look: V3 = [0, 1, 0], vh = 600) => {
  const cam = new THREE.PerspectiveCamera(70, 4 / 3, 0.001, 50);
  cam.position.set(p[0], p[1], p[2]);
  cam.lookAt(look[0], look[1], look[2]);
  cam.userData.viewportHeight = vh;
  cam.updateMatrixWorld();
  return cam;
};
export const tick = () => new Promise((r) => setTimeout(r, 0));

export async function settle(lod: LodManager, cam: THREE.PerspectiveCamera, state: AppState, maxIter = 4000) {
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
export function depthAt(I: Internals, p: V3): number {
  let d = -1;
  for (const n of I.nodes.values()) {
    const m = n.min, s = n.size;
    if (p[0] >= m[0] && p[0] <= m[0] + s && p[1] >= m[1] && p[1] <= m[1] + s && p[2] >= m[2] && p[2] <= m[2] + s) d = Math.max(d, n.depth);
  }
  return d;
}
