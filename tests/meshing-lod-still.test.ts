import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { AppState, QUALITY } from '../src/app/state';
import { LodManager } from '../src/meshing/LodManager';
import { anatomy, materials, settle } from './lib/lodScene';

// LodManager with the in-thread mesher: still frames. The describe blocks of this suite are split over
// tests/meshing-lod*.test.ts so that they run in parallel (each waits mostly on the in-thread mesher's
// timers); the scene and the settle loop are in tests/lib/lodScene.ts.

describe('LodManager: 2:1 balance, still frames', () => {
  const quality = QUALITY.find((q) => q.id === 'low')!;

  it('still frames: the same camera with nothing new skips the walk, any change runs it', async () => {
    const scene = new THREE.Scene();
    const state = new AppState();
    const lod = new LodManager({ scene, anatomy: anatomy(), materials: materials(), quality, workers: 1 });
    const L = lod as unknown as { frame: number; visit: (...a: unknown[]) => void };
    const cam = new THREE.PerspectiveCamera(70, 1, 0.001, 50);
    cam.position.set(0.03, 1.0, 0.2);
    cam.lookAt(0, 1, 0);
    await settle(lod, cam, state);
    for (let i = 0; i < 4; i++) lod.update(cam, state);
    let visits = 0;
    const orig = L.visit;
    L.visit = function (this: unknown, ...a: unknown[]) { visits++; return orig.apply(this, a); };
    const f0 = L.frame, shown0 = lod.stats();
    for (let i = 0; i < 10; i++) lod.update(cam, state);
    expect(visits).toBe(0);
    expect(L.frame).toBe(f0);
    expect(lod.stats()).toEqual(shown0);
    // a turn of the camera: full update
    cam.lookAt(0, 1.05, 0);
    lod.update(cam, state);
    expect(visits).toBeGreaterThan(0);
    expect(L.frame).toBe(f0 + 1);
    // a layer switch: full update
    visits = 0;
    for (let i = 0; i < 3; i++) lod.update(cam, state);
    const v0 = visits;
    lod.setLayerVisible('skeleton', false);
    lod.update(cam, state);
    expect(visits).toBeGreaterThan(v0);
    L.visit = orig;
    lod.dispose();
  }, 120000);
});
