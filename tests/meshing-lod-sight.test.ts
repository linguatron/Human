import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import * as S from '../src/sdf/build';
import { countLeaves } from '../src/sdf/compile';
import type { V3 } from '../src/sdf/types';
import type { Anatomy } from '../src/anatomy/registry';
import { AppState, QUALITY } from '../src/app/state';
import { LodManager, noSkirts } from '../src/meshing/LodManager';
import { C, anatomy, materials, settle, type Internals } from './lib/lodScene';

// LodManager with the in-thread mesher: line of sight, seams of transparent layers. The describe blocks of this suite are split over
// tests/meshing-lod*.test.ts so that they run in parallel (each waits mostly on the in-thread mesher's
// timers); the scene and the settle loop are in tests/lib/lodScene.ts.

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

});
