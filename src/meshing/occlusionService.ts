/**
 * Main-thread client of the occlusion worker: runs the startup contact searches of Cavities and the
 * line-of-sight panoramas off the main thread (one request in flight; a newer request replaces the
 * queued one). Without module workers (Node tests, old browsers) panoramas are cast in-thread in a
 * later task and the contact searches stay with the caller (Cavities.prepare time slices).
 */
import type { Box, CNode } from '../sdf/types';
import type { Cavities } from './occlusion';
import { createOcclusionCore, type FromOcc, type OccPanoMsg, type OccPanoResult, type ToOcc } from './occlusionCore';

export interface OcclusionInit {
  hull: CNode;
  systems: CNode[];
  comp: number[];
  clamp: Box;
  /** Transparent solids sight passes through (the glass layer). */
  clear?: CNode | null;
}

export class OcclusionService {
  /** No worker: the caller time-slices Cavities.prepare; panoramas are cast in-thread. */
  inline = false;
  /** Worker time of the contact searches (ms; 0 until known). */
  contactsMs = 0;
  private worker: Worker | null = null;
  private local: ((m: ToOcc) => void) | null = null;
  private inflight = false;
  private queued: OccPanoMsg | null = null;
  private disposed = false;

  constructor(
    private readonly cav: Cavities,
    private readonly init: OcclusionInit,
    private readonly onPano: (r: OccPanoResult) => void,
  ) {
    if (typeof Worker !== 'undefined') {
      try {
        const w = new Worker(new URL('./occlusion.worker.ts', import.meta.url), { type: 'module', name: 'occlusion' });
        w.onmessage = (e: MessageEvent<FromOcc>) => this.receive(e.data);
        w.onerror = (e: ErrorEvent) => {
          e.preventDefault?.();
          this.fallback(e.message || 'worker error');
        };
        w.postMessage({ type: 'init', ...init, search: true } satisfies ToOcc);
        this.worker = w;
        return;
      } catch (e) {
        console.warn('[lod] occlusion worker unavailable, searching on the main thread', e);
      }
    }
    this.startInline();
  }

  /** Cast a panorama (replaces a queued, not yet started request). */
  requestPano(m: Omit<OccPanoMsg, 'type'>): void {
    if (this.disposed) return;
    const msg: OccPanoMsg = { type: 'pano', ...m };
    if (this.inflight) {
      this.queued = msg;
      return;
    }
    this.send(msg);
  }

  get busy(): boolean {
    return this.inflight;
  }

  dispose(): void {
    this.disposed = true;
    this.worker?.terminate();
    this.worker = null;
    this.local = null;
  }

  private send(msg: OccPanoMsg): void {
    this.inflight = true;
    if (this.worker) this.worker.postMessage(msg);
    else {
      const local = this.local;
      setTimeout(() => { if (!this.disposed) local?.(msg); }, 0);
    }
  }

  private receive(m: FromOcc): void {
    if (this.disposed) return;
    if (m.type === 'contacts') {
      this.contactsMs = m.ms;
      if (!this.cav.ready) this.cav.importContacts(m);
      return;
    }
    this.inflight = false;
    const q = this.queued;
    this.queued = null;
    if (q) this.send(q);
    this.onPano(m);
  }

  private startInline(): void {
    this.inline = true;
    this.local = createOcclusionCore((m) => this.receive(m));
    this.local({ type: 'init', ...this.init, search: false });
  }

  /** The worker failed: continue in-thread (the caller resumes the searches if not imported yet). */
  private fallback(why: string): void {
    if (this.disposed || this.inline) return;
    console.error(`[lod] occlusion worker failed (${why}); continuing on the main thread`);
    this.worker?.terminate();
    this.worker = null;
    // a request in flight died with the worker: the caller asks again when the camera moves
    this.inflight = false;
    this.startInline();
    const q = this.queued;
    this.queued = null;
    if (q) this.send(q);
  }
}
