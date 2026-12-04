import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import * as S from '../src/sdf/build';
import { compile, countLeaves } from '../src/sdf/compile';
import { CH } from '../src/sdf/evalBatch';
import type { CNode, SdfNode } from '../src/sdf/types';
import type { Anatomy } from '../src/anatomy/registry';
import type { LayerId } from '../src/anatomy/types';
import { LAYERS } from '../src/anatomy/types';
import { QUALITY } from '../src/app/state';
import type { TissueMaterials } from '../src/render/materials';
import { LodManager } from '../src/meshing/LodManager';

// Occlusion model, unresolved lumens: a layer chunk whose vertices all lie far from the visible
// lumens is hidden and held coarse — but a narrow lumen inside a coarse chunk has no vertices of
// its walls there (the anterior horn of a lateral ventricle in a 12.5 cm node). LodManager.lumenWallIn
// keeps such a layer when the lumen runs through the node inside that layer's solid.

const resolver = { tissue: () => 1, label: () => 0 };
const C = (n: SdfNode): CNode => compile(n, resolver);

/** A "brain" ball with a 3 mm canal (the lumen system) and a vessel 4 cm beside the canal. */
function anatomy(): Anatomy {
  const canal = S.capsule([0.02, 1.0, 0.02], [0.02, 1.0, 0.08], 0.003);
  const brain = C(S.subtract(S.sphere([0.05, 1.0, 0.05], 0.045), canal));
  const vessel = C(S.capsule([0.06, 0.96, 0.02], [0.06, 0.96, 0.08], 0.002));
  const layers = {} as Anatomy['layers'];
  for (const id of LAYERS) {
    const root = id === 'nervous' ? brain : id === 'vessels' ? vessel : null;
    layers[id] = { id, root, solid: id !== 'glass', leaves: root ? countLeaves(root) : 0 };
  }
  const tissueChannels = new Float32Array(2 * CH);
  return {
    layers, hull: C(S.sphere([0.05, 1.0, 0.05], 0.2)), lumens: C(canal),
    lumenSystems: [{ id: 'csf', name: 'csf', module: 'test', wall: 0.001, root: C(canal) }],
    tissues: [], tissueChannels, tissuePatterns: new Uint8Array([0, 1]), labels: [], pois: [], paths: [], footprints: [], warnings: [],
  };
}

function materials(): TissueMaterials {
  const layers = {} as Record<LayerId, THREE.Material>;
  for (const id of LAYERS) layers[id] = new THREE.MeshBasicMaterial({ transparent: id === 'glass' });
  return { layers } as unknown as TissueMaterials;
}

type Probe = { lumenWallIn(n: object, L: number, i: number, m: number): boolean };
const node = (min: number[], size: number) => ({ min, size, lumenNear: null });

describe('occlusion model: lumens the coarse chunk does not resolve', () => {
  it('keeps the layer whose solid the lumen runs through, not the other layers or far nodes', () => {
    const lod = new LodManager({ scene: new THREE.Scene(), anatomy: anatomy(), materials: materials(), quality: QUALITY[0], workers: 0 });
    const I = lod as unknown as Probe;
    const nervous = LAYERS.indexOf('nervous'), vessels = LAYERS.indexOf('vessels');
    // a 12.5 cm node (cells ≈ 5 mm at res 24: the 6 mm canal is not resolved), m = 1.5 cells
    const big = node([0, 0.9375, 0], 0.125), m = 1.5 * (0.125 / 24);
    expect(I.lumenWallIn(big, nervous, 0, m)).toBe(true);
    expect(I.lumenWallIn(big, vessels, 0, m)).toBe(false);
    // static per node: answered from the cache
    expect(I.lumenWallIn(big, nervous, 0, m)).toBe(true);
    // a node the canal does not reach
    expect(I.lumenWallIn(node([0.125, 0.9375, 0.125], 0.125), nervous, 0, m)).toBe(false);
    lod.dispose();
  });
});
