/**
 * Node / vitest loader of sampled SDF grids (src/sdf/grid.ts): fs + zlib → the grid store (the same
 * store the browser loader src/sdf/gridLoad.ts feeds). Also writes assets (self-gzipped by default:
 * GitHub Pages does not Content-Encode .bin files, the browser loader inflates them itself).
 */
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { gunzipSync, gzipSync } from 'node:zlib';
import { isGzip, registerGrid, decodeGrid, type GridData } from '../../src/sdf/grid';

/** Read an asset file (gzipped or plain) as uncompressed bytes. */
export function readGridFile(path: string): Uint8Array {
  const raw = readFileSync(path);
  const bytes = isGzip(raw) ? gunzipSync(raw) : raw;
  // an own, aligned copy (Node buffers may be slices of a shared pool)
  return new Uint8Array(bytes);
}

/** Load an asset file and register it under `id` (default: the asset's own). */
export function loadGridFile(path: string, id?: string): GridData {
  return registerGrid(readGridFile(path), id);
}

/** Decode an asset file without registering it. */
export function peekGridFile(path: string): GridData {
  return decodeGrid(readGridFile(path));
}

/** Write an encoded asset (gzipped unless `gzip` is false). Returns the number of bytes written. */
export function saveGridFile(path: string, bytes: Uint8Array, gzip = true): number {
  mkdirSync(dirname(path), { recursive: true });
  const out = gzip ? gzipSync(bytes, { level: 9 }) : bytes;
  writeFileSync(path, out);
  return out.length;
}
