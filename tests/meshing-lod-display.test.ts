import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { LAYERS } from '../src/anatomy/types';
import { AppState, QUALITY } from '../src/app/state';
import { LodManager } from '../src/meshing/LodManager';
import { anatomy, materials, settle } from './lib/lodScene';

// LodManager with the in-thread mesher: display balance (the teleport arrival of this block is in
// tests/meshing-lod.test.ts). The describe blocks of this suite are split over
// tests/meshing-lod*.test.ts so that they run in parallel (each waits mostly on the in-thread mesher's
// timers); the scene and the settle loop are in tests/lib/lodScene.ts.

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

  it('waits for coarser neighbours only outside arrivals, never takes a refinement back, marks the blockers', async () => {
    const scene = new THREE.Scene();
    const state = new AppState();
    state.xray = true;
    const lod = new LodManager({ scene, anatomy: anatomy(), materials: materials(), quality, workers: 1 });
    const P = lod as unknown as Priv;
    const cam = new THREE.PerspectiveCamera(70, 1, 0.0005, 50);
    cam.position.set(0.0, 1.0, 0.17);
    cam.lookAt(0, 1, 0);
    await settle(lod, cam, state);
    lod.update(cam, state);
    const L = LAYERS.indexOf('body');
    // a node shown with its children (in view) next to a neighbour region of the same depth
    const f = P.frame;
    const n = [...P.nodes.values()].find((x) => x.children && x.inView && x.los && x.slots[L].dn === f && x.slots[L].chunk &&
      P.neighbours(x).some((m) => m && m.depth === x.depth && m.inView && m.los && !m.slots[L].empty && m.up))!;
    expect(n).toBeTruthy();
    const m = P.neighbours(n).find((y) => y && y.depth === n.depth && y.inView && y.los && !y.slots[L].empty && y.up)!;
    // (the display balance of layer L, with the arrival state as now)
    const balancedDown = (x: Node): boolean => { P.arrNow = P.arriving(); return (P.balancedMask(x, 1 << L) & (1 << L)) !== 0; };
    expect(balancedDown(n)).toBe(true);
    // the neighbour's region shown coarser (not reached by the display walk this frame or the last)
    const saved = [m.rchF, m.rchM, m.rchPF, m.rchPM];
    const unreach = (x: Node): void => { x.rchF = x.rchPF = f - 5; };
    unreach(m);
    for (let a = m.up; a; a = a.up) unreach(a);
    let shower = m.up!;
    // the top node stays reached (it shows the region)
    while (shower.up) shower = shower.up;
    shower.rchF = f;
    shower.rchM |= 1 << L;
    // shown finer last frame: kept (no pop), the blocker is marked
    expect(balancedDown(n)).toBe(true);
    expect(shower.blkFrame).toBe(f);
    // a new refinement waits
    n.slots[L].dn = f - 5;
    shower.blkFrame = -1;
    expect(balancedDown(n)).toBe(false);
    expect(shower.blkFrame).toBe(f);
    // during a teleport arrival (prefetch → arrivalProgress reports 1) it does not wait
    expect(P.arriving()).toBe(false);
    lod.prefetch([0, 1.0, 0.16], [0, 1, 0], 0.01);
    expect(P.arriving()).toBe(true);
    expect(balancedDown(n)).toBe(true);
    P.lead = null;
    expect(P.arriving()).toBe(true); // (until the view is complete, at most ARRIVE_MS)
    // the settled view is complete: the fade-in starts, the balance is back
    expect(lod.arrivalProgress()).toBe(1);
    expect(P.arriving()).toBe(false);
    expect(balancedDown(n)).toBe(false);
    [m.rchF, m.rchM, m.rchPF, m.rchPM] = saved;
    lod.dispose();
  }, 240000);

});
