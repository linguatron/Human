/**
 * Per-face label keys of the scan hull (tools/grid/bakeScan.ts): the atlas body-surface regions (registry label
 * keys of the procedural hull's leaves: body_cheek, body_thigh, ear_helix, …) where the scan is skin, and the
 * scan's own classes / openings where they say more:
 *
 *   opening collars and caps: eye fissure → body_conjunctiva, nostril → body_nose, ear canal → ear_canal,
 *                             mouth → body_lips
 *   face classes:             lips → body_lips, nails → body_nails, eye (rolled-in lid rim) → body_conjunctiva,
 *                             brows → body_brow; skin / hair / briefs → the atlas region
 *   atlas regions the scan contradicts: body_lips / body_nails / body_conjunctiva on a face of another class
 *                             → body_face or body_chin / body_fingers or body_toes / body_eyelids
 *
 * The atlas region of a face: `atlas(x, y, z)` at its centroid (S-space; the caller maps S → P with the rest map
 * and evaluates the procedural hull's label there), cached on a 3 mm voxel grid.
 */
import type { MeshSdf } from './meshSdf';

export interface ScanFaceInfo {
  /** 0 skin, 1 lips, 2 hair, 3 briefs, 4 nails, 5 eye, 6 brows. */
  cls: Int8Array;
  /** 0 none, 1 eyeL, 2 eyeR, 3 nostrilL, 4 nostrilR, 5 earL, 6 earR, 7 mouth. */
  opening: Int8Array;
  /** 0 scan surface, 1 collar, 2 cap. */
  part: Int8Array;
}

export interface FaceLabels {
  /** Palette of keys ('' = none). */
  keys: string[];
  /** Palette index per face. */
  face: Uint8Array;
  /** Faces per key. */
  counts: Record<string, number>;
  /** Atlas evaluations (voxels). */
  atlasEvals: number;
}

const OPENING_KEY = ['', 'body_conjunctiva', 'body_conjunctiva', 'body_nose', 'body_nose', 'ear_canal', 'ear_canal', 'body_lips'];
const CLASS_KEY: (string | null)[] = [null, 'body_lips', null, null, 'body_nails', 'body_conjunctiva', 'body_brow'];

export function scanFaceLabels(
  mesh: MeshSdf, info: ScanFaceInfo, atlas: ((x: number, y: number, z: number) => string | null) | null,
  opts: { voxel?: number; mouthY?: number; log?: (s: string) => void } = {},
): FaceLabels {
  const V = mesh.V, F = mesh.F, nf = mesh.nf;
  const vox = opts.voxel ?? 0.003;
  const mouthY = opts.mouthY ?? 1.545;
  const keys: string[] = [''];
  const index = new Map<string, number>([['', 0]]);
  const idx = (k: string | null | undefined): number => {
    const s = k ?? '';
    let i = index.get(s);
    if (i === undefined) {
      i = keys.length;
      if (i > 255) throw new Error('scanFaceLabels: more than 255 labels');
      index.set(s, i);
      keys.push(s);
    }
    return i;
  };
  const cache = new Map<number, string | null>();
  let atlasEvals = 0;
  const out = new Uint8Array(nf);
  const t0 = performance.now();
  for (let f = 0; f < nf; f++) {
    const op = info.opening[f], part = info.part[f], cls = info.cls[f];
    if (part > 0 && op > 0) { out[f] = idx(OPENING_KEY[op]); continue; }
    const ck = CLASS_KEY[cls];
    if (ck) { out[f] = idx(ck); continue; }
    if (!atlas) { out[f] = 0; continue; }
    const a = 3 * F[3 * f], b = 3 * F[3 * f + 1], c = 3 * F[3 * f + 2];
    const x = (V[a] + V[b] + V[c]) / 3, y = (V[a + 1] + V[b + 1] + V[c + 1]) / 3, z = (V[a + 2] + V[b + 2] + V[c + 2]) / 3;
    const kx = Math.floor(x / vox) + 4096, ky = Math.floor(y / vox) + 4096, kz = Math.floor(z / vox) + 4096;
    const vk = kx + 8192 * (ky + 8192 * kz);
    let k = cache.get(vk);
    if (k === undefined) {
      k = atlas(x, y, z) ?? null;
      if (k === 'none') k = null;
      cache.set(vk, k);
      atlasEvals++;
    }
    // atlas regions the scan's classes contradict
    if (k === 'body_lips') k = y >= mouthY ? 'body_face' : 'body_chin';
    else if (k === 'body_nails') k = y > 0.3 ? 'body_fingers' : 'body_toes';
    else if (k === 'body_conjunctiva') k = 'body_eyelids';
    out[f] = idx(k);
  }
  const counts: Record<string, number> = {};
  const cnt = new Int32Array(keys.length);
  for (let f = 0; f < nf; f++) cnt[out[f]]++;
  keys.forEach((k, i) => { counts[k || '(none)'] = cnt[i]; });
  opts.log?.(`face labels: ${keys.length - 1} keys, ${atlasEvals} atlas evaluations, ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  return { keys, face: out, counts, atlasEvals };
}
