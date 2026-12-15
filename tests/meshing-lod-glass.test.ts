import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import * as S from '../src/sdf/build';
import { countLeaves } from '../src/sdf/compile';
import type { V3 } from '../src/sdf/types';
import { AppState, QUALITY } from '../src/app/state';
import { LodManager } from '../src/meshing/LodManager';
import { C, anatomy, materials, settle, type Internals } from './lib/lodScene';

// LodManager with the in-thread mesher: seams of transparent layers. The describe blocks of this suite are
// split over tests/meshing-lod*.test.ts so that they run in parallel (each waits mostly on the in-thread
// mesher's timers); the scene and the settle loop are in tests/lib/lodScene.ts.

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
