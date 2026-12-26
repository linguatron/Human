/**
 * Pool of mesher Web Workers with a bounded number of in-flight requests per worker.
 * Falls back to meshing on the main thread (time-sliced via setTimeout) when module workers are
 * unavailable or a worker fails to start.
 */
import { createMesherCore } from './mesherCore';
import type { FromWorker, InitMsg, MeshRequest, MeshResponse, ToWorker } from './protocol';

interface Endpoint {
  post(msg: ToWorker, transfer?: Transferable[]): void;
  terminate(): void;
  readonly inline: boolean;
}

interface Slot {
  ep: Endpoint;
  inflight: Map<number, MeshRequest>;
  /** Of these, background ones (submit). */
  back: number;
}

export class WorkerPool {
  private readonly slots: Slot[] = [];
  private readonly owner = new Map<number, Slot>();
  private readonly backIds = new Set<number>();
  private disposed = false;

  constructor(
    count: number,
    private readonly init: InitMsg,
    private readonly onResult: (r: MeshResponse) => void,
    /** Requests queued per worker (2 keeps a worker busy while its last result travels back). */
    readonly perWorker = 2,
  ) {
    for (let i = 0; i < Math.max(1, count); i++) {
      const slot: Slot = { ep: null as unknown as Endpoint, inflight: new Map(), back: 0 };
      slot.ep = this.spawn(slot);
      slot.ep.post(this.init);
      this.slots.push(slot);
      if (slot.ep.inline) break; // one main-thread mesher is enough
    }
  }

  get size(): number {
    return this.slots.length;
  }

  /** Total number of requests that can be submitted right now. */
  get free(): number {
    let n = 0;
    for (const s of this.slots) n += Math.max(0, this.perWorker - s.inflight.size);
    return n;
  }

  get inflight(): number {
    return this.owner.size;
  }

  /** The worker for one more request: the least busy one (background work: of the last `lanes`; other work: of those without). */
  private pick(lanes: number): Slot | null {
    let best: Slot | null = null;
    const n = this.slots.length, from = lanes > 0 ? Math.max(0, n - lanes) : 0;
    for (let i = from; i < n; i++) {
      const s = this.slots[i];
      if (s.inflight.size >= this.perWorker || (lanes === 0 && s.back > 0 && n > 1)) continue;
      if (!best || s.inflight.size < best.inflight.size) best = s;
    }
    return best;
  }

  /** A request with these lanes (see submit) would be taken now. */
  takes(lanes = -1): boolean {
    return !this.disposed && this.pick(lanes) !== null;
  }

  /**
   * Send a request to the least busy worker; false when every worker is saturated. `lanes` keeps a long queue
   * of slow background requests out of the way of the urgent ones: > 0 marks a background request, which only
   * that many workers take; 0 an urgent one, which never waits behind a background request; −1: no difference.
   */
  submit(req: MeshRequest, lanes = -1): boolean {
    const best = this.disposed ? null : this.pick(lanes);
    if (!best) return false;
    best.inflight.set(req.id, req);
    if (lanes > 0) { best.back++; this.backIds.add(req.id); }
    this.owner.set(req.id, best);
    best.ep.post(req);
    return true;
  }

  /** Best-effort cancellation; the response (canceled or not) still arrives through onResult. */
  cancel(ids: number[]): void {
    const by = new Map<Slot, number[]>();
    for (const id of ids) {
      const s = this.owner.get(id);
      if (!s) continue;
      let l = by.get(s);
      if (!l) by.set(s, (l = []));
      l.push(id);
    }
    for (const [s, l] of by) s.ep.post({ type: 'cancel', ids: l });
  }

  dispose(): void {
    this.disposed = true;
    for (const s of this.slots) s.ep.terminate();
    this.slots.length = 0;
    this.owner.clear();
  }

  private receive(slot: Slot, msg: FromWorker): void {
    if (this.disposed || msg.type !== 'result') return;
    if (!slot.inflight.delete(msg.id)) return;
    this.owner.delete(msg.id);
    if (this.backIds.delete(msg.id)) slot.back--;
    this.onResult(msg);
  }

  private spawn(slot: Slot): Endpoint {
    if (typeof Worker !== 'undefined') {
      try {
        const w = new Worker(new URL('./mesher.worker.ts', import.meta.url), { type: 'module', name: 'mesher' });
        w.onmessage = (e: MessageEvent<FromWorker>) => this.receive(slot, e.data);
        w.onerror = (e: ErrorEvent) => {
          e.preventDefault?.();
          this.fail(slot, e.message || 'worker error');
        };
        w.onmessageerror = () => this.fail(slot, 'message deserialisation failed');
        return {
          inline: false,
          post: (m, t) => w.postMessage(m, t ?? []),
          terminate: () => w.terminate(),
        };
      } catch (e) {
        console.warn('[lod] module workers unavailable, meshing on the main thread', e);
      }
    }
    return this.inlineEndpoint(slot);
  }

  /** Main-thread mesher with the same protocol (results delivered asynchronously). */
  private inlineEndpoint(slot: Slot): Endpoint {
    let dead = false;
    const handle = createMesherCore(
      (msg) => setTimeout(() => { if (!dead) this.receive(slot, msg); }, 0),
      (task) => setTimeout(() => { if (!dead) task(); }, 0),
    );
    return {
      inline: true,
      post: (m) => { if (!dead) handle(m); },
      terminate: () => { dead = true; },
    };
  }

  /** A worker died (failed to load / crashed): replace it with a main-thread mesher and resubmit. */
  private fail(slot: Slot, why: string): void {
    if (this.disposed || slot.ep.inline) return;
    console.error(`[lod] mesher worker failed (${why}); falling back to main-thread meshing`);
    slot.ep.terminate();
    slot.ep = this.inlineEndpoint(slot);
    slot.ep.post(this.init);
    for (const req of slot.inflight.values()) slot.ep.post(req);
  }
}

/** Default worker count: hardwareConcurrency − 2, clamped to [2, 8]. */
export function defaultWorkerCount(): number {
  const hc = typeof navigator !== 'undefined' && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 4;
  return Math.max(2, Math.min(8, hc - 2));
}
