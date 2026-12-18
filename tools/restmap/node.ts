/**
 * Node / vitest loader of the fitted rest map asset (type 'fitted', src/sdf/restMapFitted.ts): fs + zlib →
 * registerRestMap (the same store the browser loader src/sdf/restMapLoad.ts feeds).
 */
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { isGzip } from '../../src/sdf/grid';
import { registerRestMap, type RestMap, type RestMapSpec } from '../../src/sdf/restMap';

/** Read an asset file (gzipped or plain) as an own ArrayBuffer of the uncompressed bytes. */
export function readRestMapFile(path: string): ArrayBuffer {
  const raw = readFileSync(path);
  const bytes = isGzip(raw) ? gunzipSync(raw) : raw;
  return new Uint8Array(bytes).buffer;
}

/** The spec of an asset file (not registered). */
export function restMapSpecFile(id: string, path: string): RestMapSpec {
  return { id, type: 'fitted', buf: readRestMapFile(path) };
}

/** Load an asset file and register it under `id`. */
export function loadRestMapFile(id: string, path: string): RestMap {
  return registerRestMap(restMapSpecFile(id, path));
}
