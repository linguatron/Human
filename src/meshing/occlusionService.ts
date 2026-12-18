/**
 * Main-thread client of the occlusion worker: runs the startup contact searches of Cavities, the
 * cavity views from inside a lumen and the line-of-sight panoramas off the main thread (one panorama
 * and one view in flight; a newer request replaces the queued one), and warms teleport destinations
 * while idle. Without module workers (Node tests, old browsers) panoramas are cast in-thread in later
 * tasks, the contact searches stay with the caller (Cavities.prepare time slices) and so do the views
 * (the in-thread core has no contacts: `views` is false).
 */
import type { Box, CNode } from '../sdf/types';
import type { Cavities } from './occlusion';
import {
  createOcclusionCore, type FromOcc, type OccPanoMsg, type OccPanoResult, type OccViewMsg, type OccViewResult, type OccWarmResult, type ToOcc,
  type WarmItem,
} from './occlusionCore';
import { gridBuffers } from '../sdf/grid';
import { restMapSpecs } from '../sdf/restMap';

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
  /** Panoramas in flight (a view request may carry one) and the queued request. */
  private inflight = 0;
  private queued: OccPanoMsg | null = null;
  private viewInflight = false;
  private viewQueued: OccViewMsg | null = null;
  private disposed = false;
  /** Cavity view answers (worker only). */
  onView: ((r: OccViewResult) => void) | null = null;
  /** Warmed teleport destinations (worker only). */
  onWarm: ((r: OccWarmResult) => void) | null = null;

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
        // the sampled SDF grids and rest maps go along once (the trees reference them by id)
        w.postMessage({ type: 'init', ...init, search: true, grids: gridBuffers(), maps: restMapSpecs() } satisfies ToOcc);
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

  /** Cavity views are answered by the worker (not in-thread: its searches are the caller's). */
  get views(): boolean {
    return !!this.worker && !this.disposed;
  }

  /**
   * Ask for a cavity view (replaces a queued, not yet started request). A view carrying a panorama
   * (`pano`) with `preempt` (a teleport) goes out at once, ahead of everything queued: the queued
   * panorama is dropped, one being cast is canceled by the worker.
   */
  requestView(m: Omit<OccViewMsg, 'type'>): void {
    if (!this.views) return;
    const msg: OccViewMsg = { type: 'view', ...m };
    if (msg.pano && msg.preempt) {
      this.queued = null;
      this.inflight++;
      this.viewInflight = true;
      this.worker!.postMessage(msg);
      return;
    }
    if (this.viewInflight) {
      this.viewQueued = msg;
      return;
    }
    this.viewInflight = true;
    if (msg.pano) this.inflight++;
    this.worker!.postMessage(msg);
  }

  /** Precompute these teleport destinations while the worker is idle. */
  warm(items: WarmItem[]): void {
    if (!this.views || !items.length) return;
    this.worker!.postMessage({ type: 'warm', items } satisfies ToOcc);
  }

  get busy(): boolean {
    return this.inflight > 0;
  }

  /** A cavity view is being computed. */
  get viewBusy(): boolean {
    return this.viewInflight;
  }

  dispose(): void {
    this.disposed = true;
    this.worker?.terminate();
    this.worker = null;
    this.local = null;
  }

  private send(msg: OccPanoMsg): void {
    this.inflight++;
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
    if (m.type === 'view') {
      this.viewInflight = false;
      const q = this.viewQueued;
      this.viewQueued = null;
      if (q) this.requestView(q);
      this.onView?.(m);
      return;
    }
    if (m.type === 'warm') {
      this.onWarm?.(m);
      return;
    }
    this.inflight = Math.max(0, this.inflight - 1);
    if (!this.inflight) {
      const q = this.queued;
      this.queued = null;
      if (q) this.send(q);
    }
    if (!m.canceled) this.onPano(m);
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
    this.inflight = 0;
    this.viewInflight = false;
    this.viewQueued = null;
    this.startInline();
    const q = this.queued;
    this.queued = null;
    if (q) this.send(q);
  }
}
