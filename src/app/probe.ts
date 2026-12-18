/**
 * «Где я» + «в прицеле» probe: the region of the observer (runtime.region) and the structure under
 * the crosshair (a sphere trace of the view ray, runtime.beginAim) for the HUD and the info card.
 *
 * Both run in a dedicated worker (probe.worker.ts; it gets the compiled trees once), so the main
 * thread only posts a query every ~0.15 s: a region lookup costs up to several ms and an aim trace
 * up to ~20 ms near the face. Until the worker is ready, or without workers (Node tests, old
 * browsers), the same task runs on the main thread in time slices (`pump(budgetMs)` every frame;
 * a single SDF evaluation is the smallest slice).
 */
import type { V3 } from '../sdf/types';
import type { LayerId } from '../anatomy/types';
import type { Anatomy } from '../anatomy/registry';
import type { AnatomyRuntime } from '../anatomy/runtime';
import type { Region } from './state';
import { gridBuffers, type GridBuffer } from '../sdf/grid';
import { restMapSpecs, type RestMapSpec } from '../sdf/restMap';

export interface ProbeQuery {
  p: V3;
  /** Unit view direction. */
  dir: V3;
  /** Observer size (m). */
  scale: number;
  layers: Record<LayerId, boolean>;
  xray: boolean;
}

/** Structure under the crosshair. */
export interface ProbeAim {
  lid: number;
  layer: LayerId;
  /** Distance along the ray (m). */
  t: number;
  /** Named after the cavity the ray enters through an opening of the skin. */
  opening?: boolean;
  /** The central ray missed: found by a ray within a few degrees of the crosshair. */
  ring?: boolean;
}

export interface ProbeRegion { lid: number; where: Region['where']; layer?: LayerId; dist?: number }

export interface ProbeAnswer {
  region: ProbeRegion;
  aim: ProbeAim | null;
  /** Time spent (ms; worker or main thread). */
  ms: number;
}

/**
 * Directions tried when the central ray misses everything (crosshair over a gap): rings of 8 rays,
 * nearest ring first (radians from the view direction).
 */
export const AIM_RINGS = [0.026, 0.052, 0.087];
const RING_RAYS = 8;

/** Mutable time budget of a running task (ms per resume; ≤ 0: run to the end). */
export interface ProbeBudget { ms: number }

/**
 * The probe as a resumable task: yields whenever the budget of the current slice is spent.
 * `rt` must already reflect q.layers / q.xray (its AppState).
 */
export function* probeTask(rt: AnatomyRuntime, q: ProbeQuery, budget: ProbeBudget): Generator<void, ProbeAnswer> {
  let ms = 0;
  let t0 = performance.now();
  const lap = () => { const t = performance.now(); ms += t - t0; t0 = t; };
  const [x, y, z] = q.p;
  const r = rt.region(x, y, z);
  const region: ProbeRegion = { lid: r.lid, where: r.where, layer: r.layer, dist: r.dist };
  if (r.where !== 'outside' && r.where !== 'cavity') { lap(); return { region, aim: null, ms }; }
  if (budget.ms > 0) { lap(); yield; t0 = performance.now(); }
  const run = function* (dir: V3): Generator<void, ProbeAim | null> {
    const tr = rt.beginAim(q.p, dir, q.scale);
    while (!tr.run(budget.ms)) { lap(); yield; t0 = performance.now(); }
    const h = tr.hit;
    return h && h.lid > 0 ? { lid: h.lid, layer: h.layer, t: h.t, opening: h.opening } : null;
  };
  let aim = yield* run(q.dir);
  if (!aim) {
    const [u, v] = basis(q.dir);
    for (const a of AIM_RINGS) {
      const ca = Math.cos(a), sa = Math.sin(a);
      for (let i = 0; i < RING_RAYS; i++) {
        const ph = (i / RING_RAYS) * Math.PI * 2, cu = Math.cos(ph) * sa, cv = Math.sin(ph) * sa;
        const d: V3 = [
          q.dir[0] * ca + u[0] * cu + v[0] * cv,
          q.dir[1] * ca + u[1] * cu + v[1] * cv,
          q.dir[2] * ca + u[2] * cu + v[2] * cv,
        ];
        const h = yield* run(d);
        if (h && (!aim || h.t < aim.t)) aim = { ...h, ring: true };
      }
      if (aim) break;
    }
  }
  lap();
  return { region, aim, ms };
}

/** Run a probe task to the end (worker, tests). */
export function probeNow(rt: AnatomyRuntime, q: ProbeQuery): ProbeAnswer {
  const it = probeTask(rt, q, { ms: 0 });
  for (;;) {
    const s = it.next();
    if (s.done) return s.value;
  }
}

/** Two unit vectors perpendicular to d (and to each other). */
function basis(d: V3): [V3, V3] {
  const a: V3 = Math.abs(d[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let u: V3 = [d[1] * a[2] - d[2] * a[1], d[2] * a[0] - d[0] * a[2], d[0] * a[1] - d[1] * a[0]];
  const l = Math.hypot(u[0], u[1], u[2]) || 1;
  u = [u[0] / l, u[1] / l, u[2] / l];
  const v: V3 = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]];
  return [u, v];
}

// ───────────────────────────── worker protocol ─────────────────────────────

export type ToProbe =
  /**
   * grids / maps: the sampled SDF grids and the rest maps of warp nodes the trees reference by id
   * (sdf/grid.ts, sdf/restMap.ts), registered first.
   */
  | { type: 'init'; anatomy: ProbeAnatomy; labelKeys: string[]; grids?: GridBuffer[]; maps?: RestMapSpec[] }
  | { type: 'q'; id: number; q: ProbeQuery };
export type FromProbe =
  | { type: 'ready'; ms: number }
  | { type: 'a'; id: number; a: ProbeAnswer }
  | { type: 'error'; id?: number; message: string };

/** The parts of the compiled anatomy that AnatomyRuntime queries (sent to the worker once). */
export interface ProbeAnatomy {
  layers: Anatomy['layers'];
  hull: Anatomy['hull'];
  hullGeo: Anatomy['hullGeo'];
  lumens: Anatomy['lumens'];
}

/**
 * Main-thread client: one query in flight; a newer query replaces the queued one. Answers arrive
 * through `onAnswer` (from the worker's message handler, or from `pump` on the main thread).
 */
export class Probe {
  /** Answers come from the worker (false: main-thread time slices). */
  get remote(): boolean { return this.workerReady; }
  /** Last answer's cost (ms; worker or main thread) — profiling (window.app.probe). */
  lastMs = 0;
  /** Main-thread time of the last pump (ms) — profiling. */
  lastPumpMs = 0;
  private worker: Worker | null = null;
  private workerReady = false;
  private nextId = 1;
  private inflight = 0;
  private inflightQ: ProbeQuery | null = null;
  private queued: ProbeQuery | null = null;
  private task: { it: Generator<void, ProbeAnswer>; q: ProbeQuery } | null = null;
  private readonly budget: ProbeBudget = { ms: 0.3 };
  private disposed = false;

  constructor(
    private readonly rt: AnatomyRuntime,
    private readonly onAnswer: (a: ProbeAnswer, q: ProbeQuery) => void,
  ) {}

  /**
   * Move the probe off the main thread: the worker gets the compiled trees once (a structured
   * clone, ≈ 15 ms of main-thread time — call it while loading). No-op without workers.
   */
  startWorker(): void {
    if (this.disposed || this.worker || typeof Worker === 'undefined') return;
    try {
      const w = new Worker(new URL('./probe.worker.ts', import.meta.url), { type: 'module', name: 'probe' });
      w.onmessage = (e: MessageEvent<FromProbe>) => this.receive(e.data);
      w.onerror = (e: ErrorEvent) => { e.preventDefault?.(); this.dropWorker(e.message || 'worker error'); };
      const A = this.rt.anatomy;
      // geometry-only trees share their unchanged subtrees with the full ones (one structured clone
      // keeps that sharing), so they add little to the message
      const layers = Object.fromEntries(Object.entries(A.layers).map(([k, L]) =>
        [k, { id: L.id, root: L.root, geo: L.geo, solid: L.solid, leaves: L.leaves }])) as Anatomy['layers'];
      w.postMessage({
        type: 'init', anatomy: { layers, hull: A.hull, hullGeo: A.hullGeo, lumens: A.lumens },
        labelKeys: A.labels.map((l) => l?.key ?? ''),
        grids: gridBuffers(),
        maps: restMapSpecs(),
      } satisfies ToProbe);
      this.worker = w;
    } catch (e) {
      console.warn('[probe] worker unavailable, probing on the main thread', e);
    }
  }

  /** Ask for a new answer (replaces a queued, not yet started query). */
  request(q: ProbeQuery): void {
    if (this.disposed) return;
    this.queued = q;
    this.flush();
  }

  /** Main-thread mode: advance the running task by at most ~budgetMs (call once per frame). */
  pump(budgetMs: number): void {
    this.lastPumpMs = 0;
    if (this.disposed || this.workerReady) return;
    if (!this.task) {
      const q = this.queued;
      if (!q) return;
      this.queued = null;
      this.task = { it: probeTask(this.rt, q, this.budget), q };
    }
    const t0 = performance.now();
    this.budget.ms = Math.max(0.05, budgetMs);
    const { it, q } = this.task;
    const s = it.next();
    this.lastPumpMs = performance.now() - t0;
    if (!s.done) return;
    this.task = null;
    this.lastMs = s.value.ms;
    this.onAnswer(s.value, q);
  }

  /** A query is waiting or running. */
  get busy(): boolean {
    return !!this.queued || !!this.task || this.inflight !== 0;
  }

  dispose(): void {
    this.disposed = true;
    this.worker?.terminate();
    this.worker = null;
    this.task = null;
    this.queued = null;
  }

  private receive(m: FromProbe): void {
    if (this.disposed) return;
    if (m.type === 'ready') {
      this.workerReady = true;
      // the worker takes over; a main-thread task in progress is re-asked there
      if (this.task && !this.queued) this.queued = this.task.q;
      this.task = null;
      console.info(`[probe] worker ready in ${m.ms.toFixed(0)} ms`);
    } else if (m.type === 'a') {
      const q = m.id === this.inflight ? this.inflightQ : null;
      if (m.id === this.inflight) { this.inflight = 0; this.inflightQ = null; }
      this.lastMs = m.a.ms;
      if (q) this.onAnswer(m.a, q);
    } else {
      if (m.id === this.inflight) { this.inflight = 0; this.inflightQ = null; }
      console.warn('[probe] worker error:', m.message);
    }
    this.flush();
  }

  private flush(): void {
    if (!this.workerReady || !this.worker || this.inflight || !this.queued) return;
    const q = this.queued;
    this.queued = null;
    const id = this.nextId++;
    this.inflight = id;
    this.inflightQ = q;
    this.worker.postMessage({ type: 'q', id, q } satisfies ToProbe);
  }

  private dropWorker(why: string): void {
    console.warn(`[probe] worker disabled (${why}); probing on the main thread`);
    this.worker?.terminate();
    this.worker = null;
    // a lost in-flight query is asked again on the main thread
    if (this.inflightQ && !this.queued) this.queued = this.inflightQ;
    this.workerReady = false;
    this.inflight = 0;
    this.inflightQ = null;
  }
}
