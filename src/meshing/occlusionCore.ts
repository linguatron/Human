/**
 * Occlusion worker protocol and message handler (shared by occlusion.worker.ts and the in-thread
 * fallback of OcclusionService): the startup searches of lumen openings / portals (occlusion.ts),
 * cavity views from inside a lumen (Cavities.fromLumen) and line-of-sight panoramas (sight.ts), off
 * the main thread.
 *
 * Work is done in slices (SLICE_MS) with a yield between them, so that a message arriving meanwhile
 * is handled within a slice: a cavity view request is answered between the texel slices of a
 * panorama (a panorama takes 0.1–0.5 s, a view 1–30 ms). Priority: views, then the panorama, then the
 * warm-up of teleport destinations (views and panoramas of the points of interest, precomputed while
 * the worker is otherwise idle: a teleport to one of them starts with its panorama — the speculative
 * refinement and the arrival measure need it — instead of waiting 0.1–0.5 s for it).
 */
import type { Box, CNode, V3 } from '../sdf/types';
import { evalD } from '../sdf/evalScalar';
import { registerGridBuffers, type GridBuffer } from '../sdf/grid';
import { registerRestMapSpecs, type RestMapSpec } from '../sdf/restMap';
import { Cavities, type ContactResults } from './occlusion';
import { castTexels } from './sight';

export interface OccInitMsg {
  type: 'init';
  hull: CNode;
  systems: CNode[];
  comp: number[];
  clamp: Box;
  /** Transparent solids sight passes through (the glass layer; see Cavities.freeField). */
  clear?: CNode | null;
  /** Run the contact searches right away and answer with a 'contacts' message. */
  search: boolean;
  /** Sampled SDF grids the trees reference by id (sdf/grid.ts), registered before anything else. */
  grids?: GridBuffer[];
  /** Rest maps of the trees' warp nodes (sdf/restMap.ts), registered with the grids. */
  maps?: RestMapSpec[];
}

/** Panorama parameters (see sight.ts castPanorama). */
export interface PanoParams {
  R: number;
  step: number;
  tol: number;
  maxT: number;
}

/** Cast a panorama of free distances from c (see sight.ts castPanorama). */
export interface OccPanoMsg extends PanoParams {
  type: 'pano';
  id: number;
  c: V3;
  comps: number[];
  outside: boolean;
}

/**
 * What can a camera within `slack` of c, inside the lumen systems `own`, see (Cavities.fromLumen)?
 * With `pano`, a panorama from c through the camera's cavity follows (id `pano.id`; its outside flag
 * from the view); `preempt` drops a panorama being cast (a teleport: the old view's panorama is of no
 * use any more; it is answered as canceled).
 */
export interface OccViewMsg {
  type: 'view';
  id: number;
  c: V3;
  own: number[];
  step: number;
  near: number;
  slack: number;
  pano?: PanoParams & { id: number };
  preempt?: boolean;
}

/** One teleport destination to precompute (see OccWarmMsg). */
export interface WarmItem extends PanoParams {
  key: string;
  c: V3;
  near: number;
}

/** Precompute the cavity view and panorama of each destination while idle (lowest priority). */
export interface OccWarmMsg {
  type: 'warm';
  items: WarmItem[];
}

export type ToOcc = OccInitMsg | OccPanoMsg | OccViewMsg | OccWarmMsg;

export interface OccContactsMsg extends ContactResults {
  type: 'contacts';
  ms: number;
}

export interface OccPanoResult {
  type: 'pano';
  id: number;
  c: V3;
  comps: number[];
  outside: boolean;
  R: number;
  hits: Float32Array;
  ms: number;
  /** Dropped for a newer request (OccViewMsg.preempt): no hits. */
  canceled?: boolean;
}

export interface OccViewResult {
  type: 'view';
  id: number;
  c: V3;
  own: number[];
  systems: number[];
  outside: boolean;
  slack: number;
  ms: number;
}

/** A warmed destination: where the camera is (in a lumen / outside / in the body cavity), its view
 *  and panorama (none in the body cavity). */
export interface OccWarmResult extends PanoParams {
  type: 'warm';
  key: string;
  c: V3;
  where: 'lumen' | 'outside' | 'cavity';
  own: number[];
  systems: number[];
  outside: boolean;
  comps: number[];
  hits: Float32Array | null;
  ms: number;
}

export type FromOcc = OccContactsMsg | OccPanoResult | OccViewResult | OccWarmResult;

/** Work slice between yields (ms). */
const SLICE_MS = 6;

interface PanoJob {
  id: number;
  c: V3;
  comps: number[];
  outside: boolean;
  p: PanoParams;
  field: CNode;
  out: Float32Array;
  next: number;
  ms: number;
  /** A warm-up item's panorama (posted as part of its OccWarmResult). */
  warm: OccWarmResult | null;
}

export function createOcclusionCore(
  post: (m: FromOcc, transfer: Transferable[]) => void,
  /** Run a task after the pending messages (a yield). */
  defer: (task: () => void) => void = (t) => setTimeout(t, 0),
): (m: ToOcc) => void {
  let cav: Cavities | null = null;
  let hull: CNode | null = null;
  let clamp: Box | undefined;
  let clear: CNode | null = null;
  const views: OccViewMsg[] = [];
  const panos: PanoJob[] = [];
  let warm: WarmItem[] = [];
  let warmJob: PanoJob | null = null;
  let scheduled = false;

  const kick = (): void => {
    if (scheduled) return;
    scheduled = true;
    defer(loop);
  };

  const panoJob = (id: number, c: V3, comps: number[], outside: boolean, p: PanoParams, w: OccWarmResult | null): PanoJob => ({
    id, c, comps, outside, p, field: cav!.freeField(comps, outside, clear), out: new Float32Array(6 * p.R * p.R), next: 0, ms: 0, warm: w,
  });

  /** Cast texels of job j until the deadline; true when the panorama is complete. */
  const cast = (j: PanoJob, deadline: number): boolean => {
    const n = j.out.length, t0 = performance.now();
    while (j.next < n) {
      const b = Math.min(n, j.next + 16);
      castTexels(j.field, j.c, j.p.R, j.p.step, j.p.tol, j.p.maxT, clamp, j.out, j.next, b);
      j.next = b;
      if (performance.now() > deadline) break;
    }
    j.ms += performance.now() - t0;
    return j.next >= n;
  };

  const doView = (m: OccViewMsg): void => {
    const t0 = performance.now();
    const v = cav!.fromLumen(m.c, m.own, m.step, m.near, m.slack);
    post({ type: 'view', id: m.id, c: m.c, own: m.own, systems: v.systems, outside: v.outside, slack: m.slack, ms: performance.now() - t0 }, []);
    if (m.pano) {
      if (m.preempt)
        for (const j of panos.splice(0))
          post({ type: 'pano', id: j.id, c: j.c, comps: j.comps, outside: j.outside, R: j.p.R, hits: new Float32Array(0), ms: j.ms, canceled: true }, []);
      const p = m.pano;
      panos.push(panoJob(p.id, m.c, cav!.compsOf(m.own), v.outside, { R: p.R, step: p.step, tol: p.tol, maxT: p.maxT }, null));
    }
  };

  /** Start warming item w: its view now (cheap), its panorama in slices. */
  const startWarm = (w: WarmItem): void => {
    const t0 = performance.now();
    const c = w.c;
    const p: PanoParams = { R: w.R, step: w.step, tol: w.tol, maxT: w.maxT };
    const res: OccWarmResult = {
      type: 'warm', key: w.key, c, where: 'cavity', own: [], systems: [], outside: false, comps: [], hits: null, ms: 0, ...p,
    };
    if (hull && evalD(hull, c[0], c[1], c[2]) > 0) {
      res.where = 'outside';
      res.systems = cav!.openSystems();
      res.outside = true;
      res.comps = cav!.compsOf(res.systems);
    } else {
      const own = cav!.ownAt(c);
      if (own.length) {
        const v = cav!.fromLumen(c, own, p.step, w.near);
        res.where = 'lumen';
        res.own = own;
        res.systems = v.systems;
        res.outside = v.outside;
        res.comps = cav!.compsOf(own);
      }
    }
    res.ms = performance.now() - t0;
    if (res.where === 'cavity') {
      post(res, []);
      return;
    }
    warmJob = panoJob(0, c, res.comps, res.outside, p, res);
    warmJob.ms = res.ms;
  };

  const loop = (): void => {
    scheduled = false;
    if (!cav) return;
    const deadline = performance.now() + SLICE_MS;
    while (performance.now() < deadline) {
      if (views.length) { doView(views.shift()!); continue; }
      const j = panos[0];
      if (j) {
        if (cast(j, deadline)) {
          panos.shift();
          post({ type: 'pano', id: j.id, c: j.c, comps: j.comps, outside: j.outside, R: j.p.R, hits: j.out, ms: j.ms }, [j.out.buffer]);
        }
        continue;
      }
      if (warmJob) {
        if (cast(warmJob, deadline)) {
          const w = warmJob.warm!;
          w.hits = warmJob.out;
          w.ms = warmJob.ms;
          warmJob = null;
          post(w, [w.hits.buffer]);
        }
        continue;
      }
      if (warm.length) { startWarm(warm.shift()!); continue; }
      return;
    }
    kick();
  };

  return (m: ToOcc): void => {
    if (m.type === 'init') {
      registerGridBuffers(m.grids);
      registerRestMapSpecs(m.maps);
      cav = new Cavities(m.hull, m.systems, m.comp, m.clamp);
      hull = m.hull;
      clamp = m.clamp;
      clear = m.clear ?? null;
      if (m.search) {
        const t0 = performance.now();
        cav.prepare(Infinity);
        post({ type: 'contacts', ...cav.exportContacts(), ms: performance.now() - t0 }, []);
      }
      return;
    }
    if (!cav) return;
    if (m.type === 'pano') {
      panos.push(panoJob(m.id, m.c, m.comps, m.outside, { R: m.R, step: m.step, tol: m.tol, maxT: m.maxT }, null));
    } else if (m.type === 'view') {
      // only where the camera is now matters: a newer request supersedes the queued plain ones (a
      // camera flying through the stomach asked every frame for views taking 10–30 ms each — the
      // queue grew, every answer came 8–17 requests late, out of its slack, and the occlusion set
      // fell back to the whole lumen component and back again: LOD seams flickered). Requests with
      // a panorama (teleport destinations) stay.
      for (let i = views.length - 1; i >= 0; i--) if (!views[i].pano) views.splice(i, 1);
      views.push(m);
    } else {
      warm = warm.concat(m.items);
    }
    kick();
  };
}
