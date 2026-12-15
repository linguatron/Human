/**
 * A tour leg that starts right after a view stop hiding layers starts as it would with every layer shown.
 *
 * Hearing stop 7 (ear_tour_nerve) hides the skin, bones, muscles, vessels and organs; stop 8 is the start of
 * the Eustachian tube leg. The leg-start teleport is computed while stop 7 is on screen: the player must size
 * it with the tour's walls (host.freeAll), and the teleport must apply the pose's layers before it places the
 * observer (FlyControls.teleport → setPose). It used to start 2.3× too large, looking 20° off, and shrink
 * during the fade-in.
 *
 * Real anatomy, AnatomyRuntime, FlyControls, Teleporter and TourPlayer; App.teleport is mirrored (the pose
 * carries the point's layers / x-ray), the DOM is faked as in controls-fly.test.ts.
 */
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import * as THREE from 'three';
import { MODULES } from '../src/anatomy/modules';
import { buildAnatomy, type Anatomy } from '../src/anatomy/registry';
import { AnatomyRuntime } from '../src/anatomy/runtime';
import { LAYERS, layerShown, type LayerId, type Poi } from '../src/anatomy/types';
import { AppState } from '../src/app/state';
import { FlyControls, type Pose } from '../src/controls/FlyControls';
import type { FrameScheduler } from '../src/controls/Teleporter';
import { assignHotkeys, BUILTIN_POIS } from '../src/data/pois';
import { TOURS, type TourDef } from '../src/data/tours';
import { evalInfo } from '../src/sdf/evalScalar';
import type { V3 } from '../src/sdf/types';
import type { Narrator } from '../src/tours/narrator';
import { TourPlayer, type TourHost, type TourTeleport } from '../src/tours/player';
import { RouteResolver } from '../src/tours/route';
import { tourFree } from '../src/tours/session';

class FakeDoc extends EventTarget {
  pointerLockElement: EventTarget | null = null;
  hidden = false;
  activeElement: unknown = null;
  body: unknown = null;
  exitPointerLock(): void { this.pointerLockElement = null; }
}
class FakeCanvas extends EventTarget {
  tagName = 'CANVAS';
  requestPointerLock(): Promise<void> { return Promise.resolve(); }
}

let A: Anatomy;
let pois: Poi[];

beforeAll(() => {
  vi.stubGlobal('document', new FakeDoc());
  vi.stubGlobal('window', new EventTarget());
  A = buildAnatomy(MODULES);
  pois = assignHotkeys([...BUILTIN_POIS, ...A.pois]);
}, 120_000);
afterAll(() => { vi.unstubAllGlobals(); });

/** What the observer is at the moment of a jump (right after setPose). */
interface Jump {
  sent: TourTeleport;
  /** Layers hidden while the teleport was computed (the view before). */
  hiddenBefore: LayerId[];
  /** Free space at the target under those layers, and with every layer shown (m). */
  freeBefore: number;
  freeAll: number;
  hiddenAtPlace: LayerId[];
  scale: number;
  lastFree: number;
  dir: V3;
  /** Observer size / free space on the frames after the jump (the fade-in). */
  scales: number[];
  frees: number[];
}

/** Run a tour through the player until `until` jumps happened and the last fade-in is over. */
async function run(def: TourDef, until: number, leaveStops: boolean): Promise<Jump[]> {
  const state = new AppState();
  const runtime = new AnatomyRuntime(A, state);
  const camera = new THREE.PerspectiveCamera(70, 16 / 9, 0.001, 50);
  const controls = new FlyControls(camera, new FakeCanvas() as unknown as HTMLElement, runtime, state);
  let now = 0;
  const queue: (() => void)[] = [];
  (controls.teleporter as unknown as { sched: FrameScheduler }).sched = { raf: (cb) => queue.push(cb), now: () => now };
  const info = { d: 0, tid: 0, lid: 0 };
  const freeAll = tourFree(A);
  const resolver = new RouteResolver({
    paths: A.paths, pois, labels: A.labels,
    lumenLabel: (p) => { evalInfo(A.lumens!, p[0], p[1], p[2], info, true); return info.d < 0 ? A.labels[info.lid]?.key ?? null : null; },
    free: freeAll,
  });
  const jumps: Jump[] = [];
  const pending: Omit<Jump, 'hiddenAtPlace' | 'scale' | 'lastFree' | 'dir' | 'scales' | 'frees'>[] = [];
  const hidden = () => LAYERS.filter((l) => !layerShown(state, l));
  const host: TourHost = {
    controls, state, resolver,
    free: (x, y, z) => runtime.freeRest(x, y, z),
    freeAll,
    teleport: (t) => {
      pending.push({ sent: t, hiddenBefore: hidden(), freeBefore: runtime.freeRest(...t.pos), freeAll: freeAll(...t.pos) });
      // App.teleport: the pose carries the point's layers / x-ray
      const pose: Pose = { pos: t.pos, look: t.look, scale: t.scale, layers: t.layers, xray: t.xray };
      void controls.teleport(pose, () => {}, () => {});
    },
    modalOpen: () => false,
    toast: () => {},
    onChange: () => {},
  };
  const narrator = { available: false, hasRussianVoice: false, speaking: false, speak: (_t: string, end?: () => void) => end?.(), cancel: () => {} } as unknown as Narrator;
  const player = new TourPlayer(host, narrator);
  const setPose = controls.setPose.bind(controls);
  controls.setPose = (p: Pose) => {
    setPose(p);
    const m = controls.model;
    const sent = pending.shift()!;
    jumps.push({ ...sent, hiddenAtPlace: hidden(), scale: m.scale, lastFree: m.lastFree, dir: m.direction(), scales: [], frees: [] });
  };
  const flush = async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); };
  expect(player.start(def)).toBe(true);
  for (let i = 0; i < 600; i++) {
    now += 1000 / 60;
    for (const f of queue.splice(0)) f();
    await flush();
    controls.update(1 / 60);
    player.update(1 / 60);
    const j = jumps.at(-1);
    if (j && j.scales.length < 15) { j.scales.push(controls.model.scale); j.frees.push(controls.model.lastFree); }
    const v = player.view();
    if (leaveStops && v?.phase === 'stop') player.next();
    if (jumps.length >= until && v?.phase === 'fly' && !controls.teleporter.busy) break;
  }
  player.stopTour();
  return jumps;
}

describe('tours: a leg start after a view stop that hides layers', () => {
  it('gets the same pose, observer size and view as with every layer shown (hearing stop 7 → 8)', async () => {
    const hearing = TOURS.find((t) => t.id === 'hearing')!;
    const iView = hearing.segments.findIndex((s) => s.kind === 'view' && s.poi === 'ear_tour_nerve');
    expect(iView).toBeGreaterThanOrEqual(0);
    expect(hearing.segments[iView + 1]?.kind).toBe('path');
    // the view stop, then the leg; and the same leg as the first one of a tour (all layers on screen)
    const [view, leg] = await run({ ...hearing, segments: hearing.segments.slice(iView) }, 2, true);
    const [ref] = await run({ ...hearing, segments: hearing.segments.slice(iView + 1) }, 1, false);

    // the view stop is placed under its own layers (the field it is then shown with): nothing settles
    expect(view.hiddenAtPlace.length, 'the view stop was placed without its layers').toBeGreaterThan(0);
    for (const f of view.frees) expect(f).toBe(view.lastFree);
    for (const s of view.scales) expect(s).toBeCloseTo(view.scale, 9);

    // the scenario: the view hides layers, and with them on the leg start has much more room
    expect(leg.hiddenBefore.length, 'no layers hidden before the leg start: pick another view stop').toBeGreaterThan(0);
    expect(leg.freeBefore, 'the hidden layers no longer bound the leg start').toBeGreaterThan(1.2 * leg.freeAll);
    expect(ref.hiddenBefore).toEqual([]);

    // the teleport: computed under the view's layers, identical to the all-layer one
    expect(leg.sent.pos).toEqual(ref.sent.pos);
    expect(leg.sent.look).toEqual(ref.sent.look);
    expect(leg.sent.scale).toBe(ref.sent.scale);
    expect(leg.sent.scale).toBeCloseTo(Math.min(0.03, 0.8 * leg.freeAll), 12);

    // placed with every layer shown: the same observer at once, nothing to settle in the fade-in
    expect(leg.hiddenAtPlace).toEqual([]);
    expect(leg.lastFree).toBe(leg.freeAll);
    expect(leg.scale).toBe(ref.scale);
    expect(leg.scale).toBeCloseTo(leg.sent.scale, 12);
    for (let k = 0; k < 3; k++) expect(leg.dir[k]).toBeCloseTo(ref.dir[k], 12);
    expect(leg.scales.length).toBe(15);
    for (const s of leg.scales) expect(s).toBeCloseTo(leg.scale, 9);
  }, 120_000);
});
