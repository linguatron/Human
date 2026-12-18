/**
 * Parallel evaluation of the exact mesh distance for tools/grid/bake.ts (used by tools/grid/bakeScan.ts).
 *
 * bakeSteps evaluates its field point by point on one thread; on a 5M-triangle scan that is ~10⁸–10⁹ distance
 * queries. Before it reads a set of bricks it yields a BakeRequest (brick centres, 9³ lattices, or the sub³
 * points of every cell used for the overestimate ε); fetch() computes those on worker threads, stores the values
 * (float32 rounded DOWN, so the baked field stays a lower bound) per brick, and value() then serves them: a point
 * that was not requested (validation points) falls back to the exact query on the main thread, so the bake's
 * result does not depend on the prefetch.
 */
import { Worker } from 'node:worker_threads';
import type { V3 } from '../../src/sdf/types';
import type { MeshSdf } from './meshSdf';
import type { BakeRequest } from './bake';
import { BRICK_SUB, SUBS, SUB3, type FieldJob } from './scanFieldShared';

interface Store {
  kind: BakeRequest['kind'];
  lo: V3;
  h: number;
  /** Quarter spacing (lattice and sub-points lie on its lattice). */
  t: number;
  /** Brick → slot. */
  map: Map<number, number>;
  v: Float32Array;
  /** Closest face per lattice sample. */
  f: Int32Array | null;
}

const key = (bi: number, bj: number, bk: number): number => bi + 8192 * (bj + 8192 * bk);

export class ScanField {
  readonly mesh: MeshSdf;
  private stores: Store[] = [];
  private workers: Worker[] = [];
  hits = 0;
  misses = 0;
  /** Worker time (ms) per request kind. */
  ms: Record<string, number> = {};
  log: (s: string) => void;

  constructor(mesh: MeshSdf, log: (s: string) => void = () => {}) {
    this.mesh = mesh;
    this.log = log;
  }

  private async run(jobs: FieldJob[], nWorkers: number): Promise<void> {
    if (!jobs.length) return;
    while (this.workers.length < nWorkers) {
      this.workers.push(new Worker(new URL('./meshSdfWorker.ts', import.meta.url), { workerData: { mesh: this.mesh.arrays() } }));
    }
    let next = 0, done = 0;
    await new Promise<void>((resolve, reject) => {
      const feed = (w: Worker): void => {
        if (next < jobs.length) w.postMessage(jobs[next++]);
      };
      for (const w of this.workers) {
        w.removeAllListeners('message');
        w.removeAllListeners('error');
        w.on('message', () => { done++; if (done === jobs.length) resolve(); else feed(w); });
        w.on('error', reject);
        feed(w);
      }
    });
  }

  async close(): Promise<void> {
    await Promise.all(this.workers.map((w) => w.terminate()));
    this.workers = [];
  }

  /** Compute the values a bake request is about to read, on `nWorkers` threads. */
  async fetch(req: BakeRequest, nWorkers: number): Promise<void> {
    const t0 = performance.now();
    const { lo, h, bricks } = req;
    const n = bricks.length / 3;
    if (!n) return;
    const per = req.kind === 'sub' ? BRICK_SUB : req.kind === 'lattice' ? 729 : 1;
    const st: Store = {
      kind: req.kind, lo, h, t: h / (SUBS.length + 1), map: new Map(),
      v: new Float32Array(new SharedArrayBuffer(n * per * 4)),
      f: req.kind === 'lattice' ? new Int32Array(new SharedArrayBuffer(n * per * 4)) : null,
    };
    for (let s = 0; s < n; s++) st.map.set(key(bricks[3 * s], bricks[3 * s + 1], bricks[3 * s + 2]), s);
    const jobs: FieldJob[] = [];
    let jid = 0;
    if (req.kind === 'centres') {
      const pts = new Float64Array(new SharedArrayBuffer(n * 24));
      for (let s = 0; s < n; s++) for (let a = 0; a < 3; a++) pts[3 * s + a] = lo[a] + bricks[3 * s + a] * 8 * h + 4 * h;
      for (let s = 0; s < n; s += 2048) {
        jobs.push({ id: jid++, kind: 'points', lo, h, out: st.v.buffer as SharedArrayBuffer, off: 0, pts: pts.buffer as SharedArrayBuffer, p0: s, p1: Math.min(n, s + 2048) });
      }
    } else {
      const step = req.kind === 'lattice' ? 8 : 1;
      for (let s = 0; s < n; s += step) {
        const e = Math.min(n, s + step);
        jobs.push({
          id: jid++, kind: req.kind, lo, h, bricks: bricks.slice(3 * s, 3 * e), out: st.v.buffer as SharedArrayBuffer, off: s * per,
          ...(st.f ? { faces: st.f.buffer as SharedArrayBuffer } : {}),
        });
      }
    }
    await this.run(jobs, nWorkers);
    this.stores.push(st);
    const ms = performance.now() - t0;
    this.ms[req.kind] = (this.ms[req.kind] ?? 0) + ms;
    this.log(`  field: level ${req.level} ${req.kind} of ${n} bricks, ${(ms / 1000).toFixed(1)} s`);
  }

  /** Locate (x, y, z) in a lattice / sub store: 2·index (+1 for a sub-point), or −1. */
  private find(st: Store, x: number, y: number, z: number): number {
    const t = st.t, lo = st.lo;
    const qx = (x - lo[0]) / t, qy = (y - lo[1]) / t, qz = (z - lo[2]) / t;
    const Qx = Math.round(qx), Qy = Math.round(qy), Qz = Math.round(qz);
    if (Math.abs(qx - Qx) > 1e-6 || Math.abs(qy - Qy) > 1e-6 || Math.abs(qz - Qz) > 1e-6 || Qx < 0 || Qy < 0 || Qz < 0) return -1;
    const ax = Qx & 3, ay = Qy & 3, az = Qz & 3;
    const Ix = Qx >> 2, Iy = Qy >> 2, Iz = Qz >> 2;
    if (st.kind === 'lattice') {
      if (ax || ay || az) return -1;
      // any brick containing the sample
      const bx = Ix >> 3, by = Iy >> 3, bz = Iz >> 3;
      for (let dz = 0; dz <= ((Iz & 7) === 0 && bz > 0 ? 1 : 0); dz++) {
        for (let dy = 0; dy <= ((Iy & 7) === 0 && by > 0 ? 1 : 0); dy++) {
          for (let dx = 0; dx <= ((Ix & 7) === 0 && bx > 0 ? 1 : 0); dx++) {
            const s = st.map.get(key(bx - dx, by - dy, bz - dz));
            if (s === undefined) continue;
            return 2 * (s * 729 + (Ix - (bx - dx) * 8) + 9 * ((Iy - (by - dy) * 8) + 9 * (Iz - (bz - dz) * 8)));
          }
        }
      }
      return -1;
    }
    if (ax === 0 || ay === 0 || az === 0) return -1;
    const s = st.map.get(key(Ix >> 3, Iy >> 3, Iz >> 3));
    if (s === undefined) return -1;
    const cell = (Ix & 7) + 8 * ((Iy & 7) + 8 * (Iz & 7));
    return 2 * (s * BRICK_SUB + cell * SUB3 + (az - 1) * 9 + (ay - 1) * 3 + (ax - 1)) + 1;
  }

  /** The signed distance (prefetched, or computed now). */
  value(x: number, y: number, z: number): number {
    for (let l = this.stores.length - 1; l >= 0; l--) {
      const st = this.stores[l];
      if (st.kind === 'centres') {
        const t = 8 * st.h;
        const qx = (x - st.lo[0]) / t - 0.5, qy = (y - st.lo[1]) / t - 0.5, qz = (z - st.lo[2]) / t - 0.5;
        const Qx = Math.round(qx), Qy = Math.round(qy), Qz = Math.round(qz);
        if (Math.abs(qx - Qx) > 1e-6 || Math.abs(qy - Qy) > 1e-6 || Math.abs(qz - Qz) > 1e-6 || Qx < 0 || Qy < 0 || Qz < 0) continue;
        const s = st.map.get(key(Qx, Qy, Qz));
        if (s !== undefined) { this.hits++; return st.v[s]; }
        continue;
      }
      const f = this.find(st, x, y, z);
      if (f < 0) continue;
      this.hits++;
      return st.v[f >> 1];
    }
    this.misses++;
    return this.mesh.signed(x, y, z);
  }

  /** The closest face (prefetched for lattice samples, or computed now). */
  faceAt(x: number, y: number, z: number): number {
    for (let l = this.stores.length - 1; l >= 0; l--) {
      const st = this.stores[l];
      if (st.kind !== 'lattice') continue;
      const f = this.find(st, x, y, z);
      if (f >= 0) return st.f![f >> 1];
    }
    const m = this.mesh;
    if (!(m.qx === x && m.qy === y && m.qz === z)) m.unsigned(x, y, z);
    return m.face;
  }

  /** Drop the stores (memory) of requests no longer read. */
  forget(keep: (kind: BakeRequest['kind'], h: number) => boolean): void {
    this.stores = this.stores.filter((s) => keep(s.kind, s.h));
  }
}
