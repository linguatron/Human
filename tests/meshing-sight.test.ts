import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import type { Box, CNode, SdfNode, V3 } from '../src/sdf/types';
import { Cavities } from '../src/meshing/occlusion';
import { SightMap, castPanorama, coneAngle, cubeDir, cubeTexel } from '../src/meshing/sight';
import { evalD } from '../src/sdf/evalScalar';
import {
  createOcclusionCore, type FromOcc, type OccContactsMsg, type OccPanoResult, type OccViewResult, type OccWarmResult,
} from '../src/meshing/occlusionCore';
import { OcclusionService } from '../src/meshing/occlusionService';

const C = (n: SdfNode): CNode => compile(n, { tissue: () => 0, label: () => 0 });
const CLAMP: Box = [-1, -1, -1, 1, 1, 1];

/**
 * Body: a 10 cm ball. Lumen A: an L-shaped tube (up the y axis, then along +x) whose horizontal leg
 * leaves the ball (an opening). B: a small chamber at the corner of the L. C: a closed cavity.
 * (Same scene as meshing-occlusion.test.ts.)
 */
function parts() {
  const hull = C(S.sphere([0, 0, 0], 0.1));
  const A = C(S.union(
    S.capsule([0, -0.06, 0], [0, 0.05, 0], 0.006),
    S.capsule([0, 0.05, 0], [0.12, 0.05, 0], 0.006),
  ));
  const B = C(S.sphere([-0.012, 0.05, 0], 0.009));
  const Cc = C(S.sphere([0, -0.05, 0.05], 0.01));
  return { hull, systems: [A, B, Cc], comp: [0, 0, 1] };
}

function cavities() {
  const p = parts();
  const cav = new Cavities(p.hull, p.systems, p.comp, CLAMP);
  cav.prepare(Infinity);
  return { cav, ...p };
}

/** Free distance along the ray c + t·d (sphere tracing; the field is negative in the free region). */
function rayFree(field: CNode, c: V3, d: number[], maxT = 2): number {
  let t = 0;
  for (let s = 0; s < 10000 && t < maxT; s++) {
    const q = evalD(field, c[0] + d[0] * t, c[1] + d[1] * t, c[2] + d[2] * t);
    if (q > 0) return t;
    t += Math.max(-q, 1e-5);
  }
  return Infinity;
}

/** Box of half size h around p. */
const box = (p: V3, h: number): [V3, V3] => [[p[0] - h, p[1] - h, p[2] - h], [p[0] + h, p[1] + h, p[2] + h]];

describe('line of sight: cube-map panorama of free distances', () => {
  it('cubeTexel inverts cubeDir for every texel centre', () => {
    for (const R of [1, 5, 8]) {
      for (let f = 0; f < 6; f++)
        for (let j = 0; j < R; j++)
          for (let i = 0; i < R; i++) {
            const d = cubeDir(f, ((i + 0.5) / R) * 2 - 1, ((j + 0.5) / R) * 2 - 1);
            expect(Math.hypot(d[0], d[1], d[2])).toBeCloseTo(1, 6);
            expect(cubeTexel(d[0], d[1], d[2], R)).toBe((f * R + j) * R + i);
          }
    }
  });

  const { cav } = cavities();
  const cam: V3 = [0, -0.04, 0];
  const field = cav.freeField([0], false);
  const R = 15, step = 0.0002;
  const hits = castPanorama(field, cam, R, step, 0.75 * step, 5, CLAMP);
  const sm = new SightMap(cam, R, hits, 2 * step);

  it('cones stop where the whole cone is in the walls of the camera cavity', () => {
    // a plane wall w away blocks the axis cone (half-angle ρ) at t = w / (1 − tan ρ)
    const k = Math.tan(coneAngle(R));
    const at = (w: number) => w / (1 - k);
    // up the vertical leg: the ceiling of the horizontal leg (y = 0.056) is 0.096 away
    expect(hits[cubeTexel(0, 1, 0, R)]).toBeGreaterThanOrEqual(at(0.096) - 1e-4);
    expect(hits[cubeTexel(0, 1, 0, R)]).toBeLessThan(at(0.096) + 2 * step);
    // sideways: the tube wall 6 mm away (curved: a little later than a plane)
    for (const d of [[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]] as V3[]) {
      const h = hits[cubeTexel(d[0], d[1], d[2], R)];
      expect(h).toBeGreaterThanOrEqual(at(0.006) - 1e-4);
      expect(h).toBeLessThan(0.0085);
    }
    // down: the bottom cap of the tube at y = −0.066
    expect(hits[cubeTexel(0, -1, 0, R)]).toBeGreaterThanOrEqual(at(0.026) - 1e-4);
    expect(hits[cubeTexel(0, -1, 0, R)]).toBeLessThan(at(0.026) + 2 * step);
  });

  it('a narrow tube far away is seen down its length even between texel centres', () => {
    // even R: no texel centre looks straight up the 6 mm tube; its far end (9 cm, ≈ 4° wide) is
    // still reached (cone marching), while the walls beside it are blocked
    const R2 = 16, h2 = castPanorama(field, cam, R2, step, 0.75 * step, 5, CLAMP);
    const m2 = new SightMap(cam, R2, h2, 2 * step);
    expect(m2.reaches(...box([0, 0.05, 0], 0.003), 0)).toBe(true);
    expect(m2.reaches(...box([0.03, 0.03, 0], 0.003), 0)).toBe(false);
  });

  it('reaches boxes in the straight line of sight, not those around the bend or behind the wall', () => {
    // around the camera, up the leg, at the corner: in sight
    expect(sm.reaches(...box(cam, 0.001), 0)).toBe(true);
    expect(sm.reaches(...box([0, 0.02, 0], 0.002), 0)).toBe(true);
    expect(sm.reaches(...box([0, 0.05, 0], 0.003), 0)).toBe(true);
    // far along the horizontal leg (around the bend), and the outside beyond the opening: not
    expect(sm.reaches(...box([0.08, 0.05, 0], 0.003), 0)).toBe(false);
    expect(sm.reaches(...box([0.115, 0.05, 0], 0.004), 0)).toBe(false);
    // behind the tube wall (solid between), and the closed cavity of the other component
    expect(sm.reaches(...box([0.03, -0.02, 0], 0.004), 0)).toBe(false);
    expect(sm.reaches(...box([0, -0.05, 0.05], 0.008), 0)).toBe(false);
    // a box overlapping the wall surface is reached (its surface is in sight)
    expect(sm.reaches(...box([0.008, 0.0, 0], 0.003), 0)).toBe(true);
    // growing a box by g reaches what is within g of it
    expect(sm.reaches(...box([0.03, 0.0, 0], 0.004), 0)).toBe(false);
    expect(sm.reaches(...box([0.03, 0.0, 0], 0.004), 0.025)).toBe(true);
  });

  it('errs towards "reached": every box entered by a free ray is reached', () => {
    // brute force: march many rays exactly; any box such a ray enters before the wall must be
    // reported as reached
    const fine = 40, fh = new Float32Array(6 * fine * fine);
    for (let t = 0; t < fh.length; t++) {
      const f = Math.floor(t / (fine * fine)), j = Math.floor((t % (fine * fine)) / fine), i = t % fine;
      fh[t] = rayFree(field, cam, cubeDir(f, ((i + 0.37) / fine) * 2 - 1, ((j + 0.61) / fine) * 2 - 1));
    }
    const boxes: [V3, V3][] = [];
    for (let y = -0.06; y <= 0.07; y += 0.01) for (const x of [-0.006, 0, 0.006, 0.012]) boxes.push(box([x, y, 0.0], 0.0015));
    let checked = 0;
    for (let t = 0; t < fh.length; t++) {
      const f = Math.floor(t / (fine * fine)), j = Math.floor((t % (fine * fine)) / fine), i = t % fine;
      const d = cubeDir(f, ((i + 0.37) / fine) * 2 - 1, ((j + 0.61) / fine) * 2 - 1);
      for (const [lo, hi] of boxes) {
        // the ray enters the box before its free distance
        let t0 = 0, t1 = fh[t];
        for (let a = 0; a < 3 && t0 <= t1; a++) {
          if (Math.abs(d[a]) < 1e-12) { if (cam[a] < lo[a] || cam[a] > hi[a]) t1 = -1; continue; }
          let u = (lo[a] - cam[a]) / d[a], v = (hi[a] - cam[a]) / d[a];
          if (u > v) [u, v] = [v, u];
          t0 = Math.max(t0, u);
          t1 = Math.min(t1, v);
        }
        if (t0 <= t1) {
          checked++;
          expect(sm.reaches(lo, hi, 0)).toBe(true);
        }
      }
    }
    expect(checked).toBeGreaterThan(50);
  });

  it('sight passes through transparent solids (the glass layer) given as clear', () => {
    // a 2 mm transparent membrane across the vertical leg, 1 cm above the camera
    const { hull, systems, comp } = parts();
    const memb = C(S.box([0, -0.03, 0], [0.01, 0.001, 0.01]));
    const A = C(S.subtract(S.union(
      S.capsule([0, -0.06, 0], [0, 0.05, 0], 0.006),
      S.capsule([0, 0.05, 0], [0.12, 0.05, 0], 0.006),
    ), S.box([0, -0.03, 0], [0.01, 0.001, 0.01])));
    const cav2 = new Cavities(hull, [A, systems[1], systems[2]], comp, CLAMP);
    const R2 = 40, far: [V3, V3] = box([0, 0.02, 0], 0.002);
    const blocked = new SightMap(cam, R2, castPanorama(cav2.freeField([0], false), cam, R2, step, 0.75 * step, 5, CLAMP), 2 * step);
    expect(blocked.reaches(...far, 0)).toBe(false);
    const seen = new SightMap(cam, R2, castPanorama(cav2.freeField([0], false, memb), cam, R2, step, 0.75 * step, 5, CLAMP), 2 * step);
    expect(seen.reaches(...far, 0)).toBe(true);
    // the walls still block
    expect(seen.reaches(...box([0.03, 0.0, 0], 0.004), 0)).toBe(false);
  });

  it('through an opening the outside is in sight; the free field joins lumens and the outside', () => {
    const c2: V3 = [0.06, 0.05, 0];
    const f2 = cav.freeField([0], true);
    expect((f2 as { op?: string }).op).toBe('union');
    const h2 = castPanorama(f2, c2, 16, step, 0.75 * step, 5, CLAMP);
    const m2 = new SightMap(c2, 16, h2, 2 * step);
    // the +x ray leaves the body through the opening and travels to the clamp box (free → ∞)
    expect(h2[cubeTexel(1, 0, 0, 16)]).toBe(Infinity);
    expect(m2.reaches(...box([0.3, 0.05, 0], 0.01), 0)).toBe(true);
    expect(m2.reaches(...box([0, -0.03, 0], 0.003), 0)).toBe(false);
  });
});

describe('occlusion worker core and service', () => {
  it('the worker searches give the same contacts as the in-thread searches; importing makes a Cavities ready', () => {
    const { cav, hull, systems, comp } = cavities();
    const msgs: FromOcc[] = [];
    const core = createOcclusionCore((m) => msgs.push(m));
    core({ type: 'init', hull, systems, comp, clamp: CLAMP, search: true });
    const contacts = msgs.find((m): m is OccContactsMsg => m.type === 'contacts')!;
    expect(contacts).toBeTruthy();
    expect(contacts.ms).toBeGreaterThanOrEqual(0);
    const ref = cav.exportContacts();
    expect(contacts.openings).toEqual(ref.openings);
    expect(contacts.portals).toEqual(ref.portals);

    const fresh = new Cavities(hull, systems, comp, CLAMP);
    expect(fresh.ready).toBe(false);
    // survives structured cloning (postMessage)
    fresh.importContacts(structuredClone({ openings: contacts.openings, portals: contacts.portals }));
    expect(fresh.ready).toBe(true);
    expect(fresh.openSystems()).toEqual(cav.openSystems());
    for (const c of [[0, -0.05, 0], [0.06, 0.05, 0], [-0.012, 0.05, 0]] as V3[])
      expect(fresh.fromLumen(c, [0], 0.0004, 0.001)).toEqual(cav.fromLumen(c, [0], 0.0004, 0.001));

    // panoramas: same hits as castPanorama on the free field, buffer transferred
    const transfers: Transferable[][] = [];
    // (synchronous yields: the core's slices run back to back)
    const core2 = createOcclusionCore((m, t) => { msgs.push(m); transfers.push(t); }, (t) => t());
    core2({ type: 'init', hull, systems, comp, clamp: CLAMP, search: false });
    core2({ type: 'pano', id: 7, c: [0, -0.04, 0], comps: [0], outside: false, R: 8, step: 0.0002, tol: 0.00015, maxT: 5 });
    const pano = msgs.find((m): m is OccPanoResult => m.type === 'pano')!;
    expect(pano.id).toBe(7);
    expect(Array.from(pano.hits)).toEqual(Array.from(castPanorama(cav.freeField([0], false), [0, -0.04, 0], 8, 0.0002, 0.00015, 5, CLAMP)));
    expect(transfers.at(-1)).toContain(pano.hits.buffer);
  });

  it('views and warmed destinations: as Cavities.fromLumen in-thread; a view with slack holds near its origin; views go before panoramas', () => {
    const { cav, hull, systems, comp } = cavities();
    const msgs: FromOcc[] = [];
    const tasks: (() => void)[] = [];
    const core = createOcclusionCore((m) => msgs.push(m), (t) => tasks.push(t));
    core({ type: 'init', hull, systems, comp, clamp: CLAMP, search: true });
    const run = () => { while (tasks.length) tasks.shift()!(); };
    // a panorama, then a view: the view is answered first (between the panorama's slices)
    core({ type: 'pano', id: 1, c: [0, -0.04, 0], comps: [0], outside: false, R: 16, step: 0.0002, tol: 0.00015, maxT: 5 });
    const c: V3 = [0.06, 0.05, 0];
    core({ type: 'view', id: 2, c, own: [0], step: 0.0004, near: 0.001, slack: 0 });
    run();
    const kinds = msgs.filter((m) => m.type !== 'contacts').map((m) => m.type);
    expect(kinds).toEqual(['view', 'pano']);
    const v = msgs.find((m): m is OccViewResult => m.type === 'view')!;
    const ref = cav.fromLumen(c, [0], 0.0004, 0.001);
    expect({ systems: v.systems, outside: v.outside }).toEqual(ref);
    // slack: never shows less than the exact view of any camera within the slack
    const slack = 0.004;
    const loose = cav.fromLumen(c, [0], 0.0004, 0.001 + slack, slack);
    for (const d of [[slack, 0, 0], [0, -slack, 0], [0, 0, slack * 0.7]] as V3[]) {
      const c2: V3 = [c[0] + d[0], c[1] + d[1], c[2] + d[2]];
      const own = cav.ownAt(c2);
      if (!own.length) continue;
      const x = cav.fromLumen(c2, own, 0.0004, 0.001);
      for (const s of x.systems) expect(loose.systems).toContain(s);
      if (x.outside) expect(loose.outside).toBe(true);
    }
    // a queue of plain view requests: only the newest is answered (the older ones are superseded);
    // a request with a panorama (a teleport destination) is kept
    msgs.length = 0;
    core({ type: 'view', id: 10, c, own: [0], step: 0.0004, near: 0.001, slack: 0 });
    core({ type: 'view', id: 11, c, own: [0], step: 0.0004, near: 0.001, slack: 0, pano: { id: 12, R: 8, step: 0.0004, tol: 0.0003, maxT: 5 } });
    core({ type: 'view', id: 13, c, own: [0], step: 0.0004, near: 0.001, slack: 0 });
    core({ type: 'view', id: 14, c, own: [0], step: 0.0004, near: 0.001, slack: 0 });
    run();
    expect(msgs.filter((m): m is OccViewResult => m.type === 'view').map((m) => m.id)).toEqual([11, 14]);
    // warm-up: a destination's view and panorama as asked for separately
    msgs.length = 0;
    core({ type: 'warm', items: [{ key: 'k', c, near: 0.001, R: 8, step: 0.0004, tol: 0.0003, maxT: 5 }] });
    run();
    const w = msgs.find((m): m is OccWarmResult => m.type === 'warm')!;
    expect(w.key).toBe('k');
    expect(w.where).toBe('lumen');
    expect({ systems: w.systems, outside: w.outside }).toEqual(ref);
    expect(Array.from(w.hits!)).toEqual(Array.from(castPanorama(cav.freeField(w.comps, w.outside), c, 8, 0.0004, 0.0003, 5, CLAMP)));
  });

  it('without workers the service runs in-thread: the caller searches, panoramas answer asynchronously, newest request wins', async () => {
    const { hull, systems, comp } = parts();
    const cav = new Cavities(hull, systems, comp, CLAMP);
    const got: number[] = [];
    const svc = new OcclusionService(cav, { hull, systems, comp, clamp: CLAMP }, (r) => got.push(r.id));
    expect(svc.inline).toBe(true);
    // the contact searches stay with the caller (Cavities.prepare time slices)
    expect(cav.ready).toBe(false);
    const req = (id: number) => svc.requestPano({ id, c: [0, -0.04, 0], comps: [0], outside: false, R: 4, step: 0.0005, tol: 0.0004, maxT: 1 });
    req(1);
    expect(svc.busy).toBe(true);
    req(2);
    req(3); // replaces the queued 2
    expect(got).toEqual([]);
    for (let i = 0; i < 50 && got.length < 2; i++) await new Promise((r) => setTimeout(r, 0));
    expect(got).toEqual([1, 3]);
    expect(svc.busy).toBe(false);
    svc.dispose();
    req(4);
    await new Promise((r) => setTimeout(r, 5));
    expect(got).toEqual([1, 3]);
  });
});
