/**
 * Browser loader of the fitted rest map asset (type 'fitted', sdf/restMapFitted.ts): fetch → (gunzip) →
 * registerRestMap. Like the grids (sdf/gridLoad.ts): the .bin is self-gzipped (GitHub Pages does not
 * Content-Encode it) and inflated here with DecompressionStream; inflated bytes are taken as they are.
 * Load the map before building trees that warp through it; workers then get it ONCE with their init message
 * (restMapSpecs() → registerRestMapSpecs(), the spec carries the inflated bytes; compiled trees only name the id).
 *
 * Under Node / vitest use tools/restmap/node.ts (fs + zlib); both feed the same store.
 */
import { isGzip } from './grid';
import { gunzipBytes } from './gridLoad';
import { registerRestMap, type RestMap } from './restMap';

/** Register fitted-map bytes (gzipped or plain) under `id`. */
export async function registerFittedBytes(id: string, bytes: Uint8Array): Promise<RestMap> {
  const raw = isGzip(bytes) ? await gunzipBytes(bytes) : bytes;
  // an own ArrayBuffer holding exactly the asset (it is posted to workers as the spec's payload)
  const buf = raw.byteOffset === 0 && raw.byteLength === raw.buffer.byteLength ? (raw.buffer as ArrayBuffer) : raw.slice().buffer;
  return registerRestMap({ id, type: 'fitted', buf });
}

/** Fetch a fitted-map asset and register it under `id` (the same bytes again: the registered map). */
export async function loadRestMapUrl(id: string, url: string | URL, opts: { signal?: AbortSignal } = {}): Promise<RestMap> {
  const res = await fetch(url, { signal: opts.signal });
  if (!res.ok) throw new Error(`rest map ${String(url)}: HTTP ${res.status}`);
  return registerFittedBytes(id, new Uint8Array(await res.arrayBuffer()));
}
