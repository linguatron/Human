/**
 * Occlusion worker protocol and message handler (shared by occlusion.worker.ts and the in-thread
 * fallback of OcclusionService): the startup searches of lumen openings / portals (occlusion.ts)
 * and line-of-sight panoramas (sight.ts), off the main thread.
 */
import type { Box, CNode, V3 } from '../sdf/types';
import { Cavities, type ContactResults } from './occlusion';
import { castPanorama } from './sight';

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
}

/** Cast a panorama of free distances from c (see sight.ts castPanorama). */
export interface OccPanoMsg {
  type: 'pano';
  id: number;
  c: V3;
  comps: number[];
  outside: boolean;
  R: number;
  step: number;
  tol: number;
  maxT: number;
}

export type ToOcc = OccInitMsg | OccPanoMsg;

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
}

export type FromOcc = OccContactsMsg | OccPanoResult;

export function createOcclusionCore(post: (m: FromOcc, transfer: Transferable[]) => void): (m: ToOcc) => void {
  let cav: Cavities | null = null;
  let clamp: Box | undefined;
  let clear: CNode | null = null;
  return (m: ToOcc): void => {
    if (m.type === 'init') {
      cav = new Cavities(m.hull, m.systems, m.comp, m.clamp);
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
    const t0 = performance.now();
    const hits = castPanorama(cav.freeField(m.comps, m.outside, clear), m.c, m.R, m.step, m.tol, m.maxT, clamp);
    post({ type: 'pano', id: m.id, c: m.c, comps: m.comps, outside: m.outside, R: m.R, hits, ms: performance.now() - t0 }, [hits.buffer]);
  };
}
