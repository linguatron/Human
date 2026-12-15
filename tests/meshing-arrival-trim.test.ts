import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { AppState } from '../src/app/state';
import { LodManager } from '../src/meshing/LodManager';
import { anatomy, materials, low, camAt, settle, type Internals } from './lib/arrivalScene';

// LOD behaviour of iteration 4, the trim of the hysteresis band (split from tests/meshing-arrival.test.ts
// so that the two run in parallel; the scene is in tests/lib/arrivalScene.ts). In Node the pool meshes
// in-thread (same protocol).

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
