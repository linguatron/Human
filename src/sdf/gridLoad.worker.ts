/**
 * Grid decoder worker (sdf/gridLoad.ts loadGridUrl in browsers): fetch → gunzip → decode → pack, off the
 * main thread and once for every thread. Posts the pack first (transferred, or shared when it lives in a
 * SharedArrayBuffer), then the local Lipschitz map (sdf/gridLip.ts, ≈ 1 s for the scan hull) computed
 * on the same decoded arrays; the main thread attaches it to the registered grid and ships it to the
 * workers it starts after that.
 *
 *   in:  { url (absolute), id?, shared }
 *   out: { type: 'grid', buf, ms } then { type: 'lip', map, ms } — or { type: 'error', message }
 */
import { decodeGrid, isGzip, packGrid } from './grid';
import { computeGridLip } from './gridLip';
import { gunzipBytes } from './gunzip';

export interface GridLoadRequest { url: string; id?: string; shared: boolean }
export type GridLoadReply =
  | { type: 'grid'; buf: ArrayBuffer | SharedArrayBuffer; ms: { fetch: number; gunzip: number; decode: number; pack: number } }
  | { type: 'lip'; map: Float32Array; ms: number }
  | { type: 'error'; message: string };

const post = (m: GridLoadReply, transfer: Transferable[] = []): void => (self as unknown as Worker).postMessage(m, transfer);

self.onmessage = async (e: MessageEvent<GridLoadRequest>) => {
  const { url, id, shared } = e.data;
  try {
    const t0 = performance.now();
    const res = await fetch(url);
    if (!res.ok) throw new Error(`grid ${url}: HTTP ${res.status}`);
    let bytes: Uint8Array = new Uint8Array(await res.arrayBuffer());
    const t1 = performance.now();
    if (isGzip(bytes)) bytes = await gunzipBytes(bytes);
    const t2 = performance.now();
    const g = decodeGrid(bytes, id);
    const t3 = performance.now();
    const p = packGrid(g, { shared });
    const t4 = performance.now();
    post({ type: 'grid', buf: p.buf, ms: { fetch: t1 - t0, gunzip: t2 - t1, decode: t3 - t2, pack: t4 - t3 } }, p.buf instanceof ArrayBuffer ? [p.buf] : []);
    // (the decoded arrays of g are still here: the pack was a copy)
    const { map } = computeGridLip(g);
    post({ type: 'lip', map, ms: performance.now() - t4 }, [map.buffer]);
  } catch (err) {
    post({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};
