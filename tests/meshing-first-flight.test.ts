import { describe, it, expect, afterEach } from 'vitest';
import * as THREE from 'three';
import * as S from '../src/sdf/build';
import { countLeaves } from '../src/sdf/compile';
import type { V3 } from '../src/sdf/types';
import type { Anatomy } from '../src/anatomy/registry';
import { AppState, QUALITY } from '../src/app/state';
import { LodManager } from '../src/meshing/LodManager';
import { WorkerPool } from '../src/meshing/workerPool';
import type { InitMsg, MeshRequest } from '../src/meshing/protocol';
import { C, anatomy, materials, settle, type Internals } from './lib/lodScene';

// The first flight into the body right after the page opened: the view opens as soon as what the camera sees is
// built, not the whole body; what is out of its sight follows on a part of the workers.

describe('first flight: arrival before the whole body is built', () => {
  const low = QUALITY.find((q) => q.id === 'low')!;
  const camAt = (p: V3, look: V3) => {
    const cam = new THREE.PerspectiveCamera(70, 4 / 3, 0.0005, 50);
    cam.position.set(p[0], p[1], p[2]);
    cam.lookAt(look[0], look[1], look[2]);
    cam.userData.viewportHeight = 600;
    cam.updateMatrixWorld();
    return cam;
  };

  /** A closed body with an L-shaped airway in its upper half and bones all along it. */
  function scene(): Anatomy {
    const A = anatomy();
    const hull = S.capsule([0, 0.2, 0], [0, 1.6, 0], 0.15);
    const airway = S.union(S.capsule([0, 1.2, 0], [0, 1.45, 0], 0.02), S.capsule([0, 1.45, 0], [0.1, 1.45, 0], 0.02));
    const body = C(S.subtract(S.union(S.subtract(hull, S.offset(hull, -0.004)), S.offset(airway, 0.003)), airway));
    const bone = C(S.union(S.capsule([-0.08, 0.2, 0], [-0.08, 1.6, 0], 0.015), S.capsule([0.08, 0.2, 0], [0.08, 1.3, 0], 0.015)));
    A.layers.body = { id: 'body', root: body, solid: true, leaves: countLeaves(body) };
    A.layers.skeleton = { id: 'skeleton', root: bone, solid: true, leaves: countLeaves(bone) };
    A.hull = C(hull);
    A.lumens = C(airway);
    A.lumenSystems = [{ id: 'air', name: 'air', module: 'test', wall: 0.003, root: C(airway) }];
    return A;
  }
  type Inner = Internals & { readyDone: boolean; blind(): boolean; rayPass(e: number, mark: boolean): number };
  const shown = (I: Internals): string[] => I.shownNodes.map((n, i) => `${I.shown[i].layer} ${n.depth} ${n.min.map((v) => v.toFixed(4)).join(' ')}`).sort();

  it('opens the view while the rest of the body is still missing, and ends with the same picture', async () => {
    const at: V3 = [0, 1.3, 0.004], look: V3 = [0, 1.5, 0.004];
    const run = async (early: boolean) => {
      const state = new AppState();
      const lod = new LodManager({ scene: new THREE.Scene(), anatomy: scene(), materials: materials(), quality: low, workers: 1 });
      const I = lod as unknown as Inner;
      const out = camAt([0, 1, 2], [0, 1, 0]), cam = camAt(at, look);
      state.effectiveScale = 0.25;
      if (early) lod.update(out, state); else await settle(lod, out, state, undefined, 20000);
      lod.prefetch(at, look, 0.01);
      for (let i = 0; i < 20; i++) { lod.update(out, state); await new Promise((r) => setTimeout(r, 0)); }
      state.effectiveScale = 0.01;
      let p = 0;
      for (let i = 0; i < 20000 && p < 1; i++) {
        lod.update(cam, state);
        p = lod.arrivalProgress(cam.position);
        await new Promise((r) => setTimeout(r, 0));
      }
      expect(p).toBe(1);
      expect(I.blind()).toBe(true);
      const ready = I.readyDone, share = I.rayPass(3, false);
      await settle(lod, cam, state, undefined, 20000);
      const r = { ready, share, after: I.readyDone, shown: shown(I) };
      lod.dispose();
      return r;
    };
    const e = await run(true), l = await run(false);
    expect(l.ready).toBe(true);
    expect(e.ready).toBe(false); // (the legs of this body, far below the airway, were not waited for)
    expect(e.share).toBeLessThanOrEqual(0.02); // (every wall in view is there, none much too coarse)
    expect(e.after).toBe(true);
    expect(e.shown.filter((s) => s.startsWith('body'))).toEqual(l.shown.filter((s) => s.startsWith('body')));
  }, 180000);
});

describe('worker pool: background lanes', () => {
  const g = globalThis as { Worker?: unknown };
  const old = g.Worker;
  afterEach(() => { g.Worker = old; });

  it('background requests take only their lanes, urgent ones never queue behind them', () => {
    class Fake {
      static all: Fake[] = [];
      onmessage: ((e: { data: unknown }) => void) | null = null;
      ids: number[] = [];
      constructor() { Fake.all.push(this); }
      postMessage(m: { type: string; id: number }) { if (m.type === 'mesh') this.ids.push(m.id); }
      terminate() {}
      done() { this.onmessage!({ data: { type: 'result', id: this.ids.shift(), res: 1, results: [], ms: 0 } }); }
    }
    g.Worker = Fake;
    const pool = new WorkerPool(8, { type: 'init' } as unknown as InitMsg, () => {});
    let id = 1;
    const req = (): MeshRequest => ({ type: 'mesh', id: id++, min: [0, 0, 0], size: 1, res: 8, layers: ['body'] });
    let back = 0;
    while (pool.takes(2)) { expect(pool.submit(req(), 2)).toBe(true); back++; }
    expect(back).toBe(4); // (two workers, two requests each)
    expect(pool.submit(req(), 2)).toBe(false);
    expect(Fake.all.map((w) => w.ids.length)).toEqual([0, 0, 0, 0, 0, 0, 2, 2]);
    let urgent = 0;
    while (pool.takes(0)) { pool.submit(req(), 0); urgent++; }
    expect(urgent).toBe(12);
    expect(Fake.all.map((w) => w.ids.length)).toEqual([2, 2, 2, 2, 2, 2, 2, 2]);
    expect(pool.free).toBe(0);
    // a worker done with its background work takes urgent requests again
    Fake.all[7].done();
    expect(pool.takes(0)).toBe(false);
    Fake.all[7].done();
    expect(pool.takes(0)).toBe(true);
    pool.dispose();
    expect(pool.takes()).toBe(false);
  });
});
