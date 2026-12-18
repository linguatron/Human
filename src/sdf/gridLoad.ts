/**
 * Browser loader of sampled SDF grids (sdf/grid.ts): fetch → (gunzip) → decode → the grid store.
 *
 * Assets are self-gzipped .bin files: GitHub Pages serves .bin without Content-Encoding, so the bytes
 * arrive gzipped and are inflated here with DecompressionStream; a server that did Content-Encode
 * them hands fetch() the inflated bytes, which are taken as they are (the gzip magic decides).
 * Load every grid a module references before building the anatomy (module builds are synchronous);
 * workers then get them with their init message (gridBuffers: the decoded packs, nothing to decode).
 *
 * Where module workers exist, one decoder worker (gridLoad.worker.ts) does the work off the main thread:
 * it returns the pack (transferred; shared when the page is cross-origin isolated — GitHub Pages is not,
 * so every worker gets its own copy of the decoded arrays, a memcpy instead of a decode), and then the
 * grid's local Lipschitz map (sdf/gridLip.ts), which is attached to the registered grid when it arrives.
 * Start the threads that should mesh with it after gridLipsReady().
 *
 * Under Node / vitest use tools/grid/node.ts (fs + zlib); both feed the same store.
 */
import { isGzip, registerGrid, type GridData } from './grid';
import { gunzipBytes } from './gunzip';
import type { GridLoadReply, GridLoadRequest } from './gridLoad.worker';

export { gunzipBytes };

/** Register grid bytes that may be gzipped (inflated first). */
export async function registerGridBytes(bytes: Uint8Array, id?: string): Promise<GridData> {
  return registerGrid(isGzip(bytes) ? await gunzipBytes(bytes) : bytes, id);
}

/** Local Lipschitz maps still being computed by decoder workers. */
const pendingLips = new Set<Promise<void>>();

/** Resolves when every grid loaded so far has its local Lipschitz map (or its decoder gave up). */
export async function gridLipsReady(): Promise<void> {
  while (pendingLips.size) await Promise.all([...pendingLips]);
}

/**
 * Fetch a grid asset (self-gzipped or plain) and register it under `id` (default: the asset's own).
 * Already registered with the same data: returns that grid.
 */
export async function loadGridUrl(url: string | URL, opts: { id?: string; signal?: AbortSignal } = {}): Promise<GridData> {
  if (typeof Worker !== 'undefined' && typeof location !== 'undefined') {
    try {
      return await loadInWorker(new URL(String(url), location.href).href, opts);
    } catch (e) {
      if (opts.signal?.aborted) throw e;
      console.warn('[grid] decoder worker failed, decoding on the main thread:', e);
    }
  }
  const res = await fetch(url, { signal: opts.signal });
  if (!res.ok) throw new Error(`grid ${String(url)}: HTTP ${res.status}`);
  return registerGridBytes(new Uint8Array(await res.arrayBuffer()), opts.id);
}

function loadInWorker(url: string, opts: { id?: string; signal?: AbortSignal }): Promise<GridData> {
  const w = new Worker(new URL('./gridLoad.worker.ts', import.meta.url), { type: 'module', name: 'grid-load' });
  let lipDone: () => void = () => {};
  const lip = new Promise<void>((r) => { lipDone = r; });
  pendingLips.add(lip);
  void lip.then(() => pendingLips.delete(lip));
  return new Promise<GridData>((resolve, reject) => {
    let grid: GridData | null = null;
    const t0 = performance.now();
    const finish = (): void => { w.terminate(); lipDone(); };
    const fail = (e: unknown): void => { finish(); reject(e); };
    w.onmessage = (e: MessageEvent<GridLoadReply>) => {
      const m = e.data;
      if (m.type === 'grid') {
        try {
          grid = registerGrid(m.buf, opts.id);
        } catch (err) {
          fail(err);
          return;
        }
        const f = (v: number) => v.toFixed(0);
        console.info(`[grid] ${grid.id}: decoded in a worker (fetch ${f(m.ms.fetch)}, gunzip ${f(m.ms.gunzip)}, decode ${f(m.ms.decode)}, ` +
          `pack ${f(m.ms.pack)} ms), ${(grid.buf.byteLength / 1e6).toFixed(1)} MB${grid.buf instanceof ArrayBuffer ? '' : ' shared'}, ` +
          `on the main thread after ${f(performance.now() - t0)} ms`);
        resolve(grid);
      } else if (m.type === 'lip') {
        if (grid) {
          grid.attachLip(m.map);
          console.info(`[grid] ${grid.id}: local Lipschitz map in ${m.ms.toFixed(0)} ms (largest ${grid.lipReady!.max.toFixed(3)}, global ${grid.L.toFixed(3)})`);
        }
        finish();
      } else {
        fail(new Error(m.message));
      }
    };
    w.onerror = (e: ErrorEvent) => { e.preventDefault?.(); fail(new Error(e.message || 'grid decoder worker error')); };
    opts.signal?.addEventListener('abort', () => fail(opts.signal!.reason ?? new DOMException('aborted', 'AbortError')), { once: true });
    const crossOriginIsolated = (globalThis as { crossOriginIsolated?: boolean }).crossOriginIsolated === true;
    w.postMessage({ url, id: opts.id, shared: crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined' } satisfies GridLoadRequest);
  });
}
