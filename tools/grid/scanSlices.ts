/**
 * Sign-map slices of a baked scan hull grid (tools/grid/bakeScan.ts) through the openings, against the exact mesh
 * distance: one PNG tile per plane plus a sheet spec (JSON) for the owner-sheet compositor.
 *
 *   npx tsx tools/grid/scanSlices.ts --grid scan_hull.bin --hull hull.npz --openings openings.json --dir OUT
 *
 * Tile colours: grid F < 0 (inside, skin) light tan, F > 0 (air) dark slate; pixels where the grid's sign differs
 * from the exact sign red; the exact surface (sign change of the mesh distance) a black line; the grid's zero
 * set a thin white line where it is visible next to it; a 5 mm scale bar.
 */
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { deflateSync } from 'node:zlib';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import type { V3 } from '../../src/sdf/types';
import { gridValueLocal, type GridData } from '../../src/sdf/grid';
import { peekGridFile } from './node';
import { MeshSdf } from './meshSdf';
import { loadScanHull } from './bakeScan';

// ── PNG (RGB8) ──
const CRC = new Int32Array(256).map((_, n) => { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; return c; });
function crc32(b: Uint8Array): number { let c = -1; for (const x of b) c = CRC[(c ^ x) & 255] ^ (c >>> 8); return (c ^ -1) >>> 0; }
export function encodePng(w: number, h: number, rgb: Uint8Array): Uint8Array {
  const raw = new Uint8Array(h * (3 * w + 1));
  for (let y = 0; y < h; y++) { raw[y * (3 * w + 1)] = 0; raw.set(rgb.subarray(y * 3 * w, (y + 1) * 3 * w), y * (3 * w + 1) + 1); }
  const chunk = (type: string, data: Uint8Array) => {
    const out = new Uint8Array(12 + data.length), dv = new DataView(out.buffer);
    dv.setUint32(0, data.length);
    for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
    out.set(data, 8);
    dv.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)));
    return out;
  };
  const ih = new Uint8Array(13), dv = new DataView(ih.buffer);
  dv.setUint32(0, w); dv.setUint32(4, h); ih[8] = 8; ih[9] = 2;
  const parts = [new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ih), chunk('IDAT', new Uint8Array(deflateSync(raw))), chunk('IEND', new Uint8Array(0))];
  const out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

export interface SlicePlane { name: string; c: V3; e1: V3; e2: V3; half: number }

export interface SliceStats { name: string; pixels: number; signMismatch: number; mismatchFar: number }

/** Render one plane: e1 → right, e2 → up, ±half metres around c. */
export function renderSlice(g: GridData, mesh: MeshSdf, P: SlicePlane, px: number): { rgb: Uint8Array; stats: SliceStats } {
  const n = px, step = (2 * P.half) / n;
  const G = new Float64Array(n * n), E = new Float64Array(n * n);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const u = -P.half + (i + 0.5) * step, v = P.half - (j + 0.5) * step;
    const x = P.c[0] + u * P.e1[0] + v * P.e2[0], y = P.c[1] + u * P.e1[1] + v * P.e2[1], z = P.c[2] + u * P.e1[2] + v * P.e2[2];
    G[j * n + i] = gridValueLocal(g, x, y, z);
    E[j * n + i] = mesh.signed(x, y, z);
  }
  const rgb = new Uint8Array(n * n * 3);
  let mis = 0, far = 0;
  const set = (k: number, c: number[]) => { rgb[3 * k] = c[0]; rgb[3 * k + 1] = c[1]; rgb[3 * k + 2] = c[2]; };
  for (let k = 0; k < n * n; k++) {
    const gs = G[k] < 0, es = E[k] < 0;
    set(k, gs ? [226, 190, 165] : [52, 62, 82]);
    if (gs !== es) { set(k, [230, 30, 30]); mis++; if (Math.abs(E[k]) > 0.0003) far++; }
  }
  // contours: exact surface black, grid zero set white
  for (let j = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++) {
    const k = j * n + i;
    if ((G[k] < 0) !== (G[k + 1] < 0) || (G[k] < 0) !== (G[k + n] < 0)) set(k, [255, 255, 255]);
  }
  for (let j = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++) {
    const k = j * n + i;
    if ((E[k] < 0) !== (E[k + 1] < 0) || (E[k] < 0) !== (E[k + n] < 0)) set(k, [0, 0, 0]);
  }
  // 5 mm scale bar (bottom left)
  const bar = Math.round(0.005 / step);
  for (let j = n - 14; j < n - 10; j++) for (let i = 10; i < 10 + bar; i++) set(j * n + i, [255, 255, 255]);
  return { rgb, stats: { name: P.name, pixels: n * n, signMismatch: mis, mismatchFar: far } };
}

const norm = (v: V3): V3 => { const l = Math.hypot(...v); return [v[0] / l, v[1] / l, v[2] / l]; };

/** The planes: each opening's axis in the picture (nostrils, ear canals: axis D and V; mouth, eyes: sagittal). */
export function scanPlanes(openingsJson: string): SlicePlane[] {
  const J = JSON.parse(readFileSync(openingsJson, 'utf8')) as { openings: Record<string, { c: V3; D: V3; V: V3 }>; eye_globe?: Record<string, { centre: V3 }> };
  const O = J.openings;
  const planes: SlicePlane[] = [];
  const axisPlane = (name: string, k: string, half: number) => {
    const o = O[k];
    if (!o) return;
    // e1 = inward axis to the right, e2 = the frame's V made orthogonal to it
    const e1 = norm([-o.D[0], -o.D[1], -o.D[2]]);
    const d = o.V[0] * e1[0] + o.V[1] * e1[1] + o.V[2] * e1[2];
    const e2 = norm([o.V[0] - d * e1[0], o.V[1] - d * e1[1], o.V[2] - d * e1[2]]);
    planes.push({ name, c: [o.c[0] + e1[0] * 0.004, o.c[1] + e1[1] * 0.004, o.c[2] + e1[2] * 0.004], e1, e2, half });
  };
  axisPlane('nostrilL', 'nostrilL', 0.014);
  axisPlane('nostrilR', 'nostrilR', 0.014);
  planes.push({ name: 'mouth', c: [0, 1.545, 0.113], e1: [0, 0, 1], e2: [0, 1, 0], half: 0.016 });
  axisPlane('earL', 'earL', 0.014);
  axisPlane('earR', 'earR', 0.014);
  const eyeL = O.eyeL?.c ?? J.eye_globe?.L.centre;
  if (eyeL) planes.push({ name: 'eyeL', c: [eyeL[0], eyeL[1], eyeL[2] + 0.008], e1: [0, 0, 1], e2: [0, 1, 0], half: 0.014 });
  return planes;
}

async function main(): Promise<void> {
  const a: Record<string, string> = {};
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) if (argv[i].startsWith('--')) a[argv[i].slice(2)] = argv[++i];
  const g = peekGridFile(a.grid);
  const hull = loadScanHull(a.hull);
  const mesh = new MeshSdf(hull.V, hull.F);
  mkdirSync(a.dir, { recursive: true });
  const px = Number(a.px ?? 560);
  const stats: SliceStats[] = [];
  for (const P of scanPlanes(a.openings)) {
    const { rgb, stats: s } = renderSlice(g, mesh, P, px);
    writeFileSync(join(a.dir, `${P.name}.png`), encodePng(px, px, rgb));
    stats.push(s);
    console.log(JSON.stringify(s));
  }
  writeFileSync(join(a.dir, 'slices.json'), JSON.stringify({ px, stats }, null, 1));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((e) => { console.error(e); process.exit(1); });
}
