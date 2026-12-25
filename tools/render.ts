/**
 * CPU preview renderer for the SDF anatomy → PNG. Uses all CPU cores (worker_threads).
 *
 * Examples:
 *   npx tsx tools/render.ts --view front --target 0,1.62,0.05 --span 0.25 --out out/face.png
 *   npx tsx tools/render.ts --modules respiratory --layers body,organs --view left --span 0.6 --target 0,1.35,0
 *   npx tsx tools/render.ts --view front --clip "z>0.0" --span 0.4 --target 0,1.3,0   (cut-away)
 *   npx tsx tools/render.ts --slice x=0 --target 0,1.55,0 --span 0.3                  (cross-section)
 *   npx tsx tools/render.ts --eye 0,1.585,0.11 --target 0,1.60,0.06 --fov 70           (inside view)
 *   npx tsx tools/render.ts --view front --mark "0.0085,1.5925,0.1045;-0.0085,1.5925,0.1045" --grid 0.01
 *
 * Options:
 *   --modules a,b      build only these module ids (default: all)
 *   --layers a,b       layers to draw (default: body,skeleton,organs,gut,vessels,nervous; add glass explicitly)
 *   --view NAME        front|back|left|right|top|bottom|iso|iso2  (orthographic unless --fov given)
 *   --target x,y,z     look-at point (default 0,0.9,0)
 *   --span S           world height covered by the image (ortho) (default 2.0)
 *   --eye x,y,z        perspective camera position (implies perspective)
 *   --fov DEG          perspective vertical field of view (default 60 with --eye)
 *   --clip "z>0.02"    remove the half-space where the condition holds (repeatable via ';')
 *   --slice x=0        2D cross-section through a plane (x=, y= or z=)
 *   --res N            image size in pixels (default 360)   --w/--h for non-square
 *   --mark "x,y,z;..." draw red markers at world points
 *   --grid G           (ortho/slice) draw grid lines every G metres
 *   --out FILE         output PNG (default out/render.png)
 *   --workers N        worker threads (default: cores − 1, at most 12; fewer use less memory)
 *   --full             evaluate the whole trees at every point (the old, slow path; same image)
 *   --verify           compare every fast value with the whole trees (slow; prints mismatches)
 *
 * Speed: the anatomy is built once (main thread) and sent to the workers; tiles of 16×16 pixels are
 * handed out on demand (no idle cores on uneven images); rays that provably miss are not marched;
 * distances come from the trees pruned to the cell of each point, exact within the prune margin
 * (tools/lib/renderCore.ts). Same image as --full, 2–10× faster. Use --modules for the modules you
 * need: the build dominates small images.
 * Memory: about as much as the original renderer or less (whole body with 11 workers: 2.6 GB peak,
 * the original 2.4 GB; other views below the original, see tools/PROBE.md); --workers N lowers it.
 */
import { Worker } from 'node:worker_threads';
import { cpus } from 'node:os';
import { serialize } from 'node:v8';
import { fileURLToPath } from 'node:url';
import { join, dirname } from 'node:path';
import { loadModules } from './lib/loadModules';
import { buildAnatomy } from '../src/anatomy/registry';
import type { CNode, V3 } from '../src/sdf/types';
import type { LayerId } from '../src/anatomy/types';
import { writePNG } from './lib/png';
import { gridBuffers } from '../src/sdf/grid';
import { restMapSpecs } from '../src/sdf/restMap';
import { camera, type Opts, type SceneData, type VerifyStats } from './lib/renderCore';

function parseArgs(argv: string[]): Opts {
  const a: Record<string, string> = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith('--')) {
      const k = argv[i].slice(2);
      const v = argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[++i] : 'true';
      a[k] = v;
    }
  }
  const v3 = (s: string): V3 => s.split(',').map(Number) as V3;
  const axisOf = (c: string) => ({ x: 0, y: 1, z: 2 } as Record<string, number>)[c];
  const res = Number(a.res ?? 360);
  const o: Opts = {
    modules: a.modules ? a.modules.split(',') : undefined,
    layers: (a.layers ?? 'body,skeleton,organs,gut,vessels,nervous').split(',') as LayerId[],
    view: a.view ?? 'front',
    target: a.target ? v3(a.target) : [0, 0.9, 0],
    span: Number(a.span ?? 2.0),
    eye: a.eye ? v3(a.eye) : undefined,
    fov: a.fov ? Number(a.fov) : a.eye ? 60 : undefined,
    clips: [],
    w: Number(a.w ?? res),
    h: Number(a.h ?? res),
    marks: a.mark ? a.mark.split(';').filter(Boolean).map(v3) : [],
    grid: a.grid ? Number(a.grid) : undefined,
    out: a.out ?? 'out/render.png',
    workers: a.workers !== undefined ? Number(a.workers) : undefined,
    verify: a.verify === 'true',
    full: a.full === 'true',
  };
  if (o.workers !== undefined && !(Number.isInteger(o.workers) && o.workers >= 1)) throw new Error(`bad --workers ${a.workers} (a whole number ≥ 1)`);
  if (a.clip) for (const c of a.clip.split(';')) {
    const m = c.trim().match(/^([xyz])\s*([<>])\s*(-?[\d.]+)$/);
    if (!m) throw new Error(`bad --clip ${c}`);
    o.clips.push({ axis: axisOf(m[1]), gt: m[2] === '>', v: Number(m[3]) });
  }
  if (a.slice) {
    const m = a.slice.match(/^([xyz])\s*=\s*(-?[\d.]+)$/);
    if (!m) throw new Error(`bad --slice ${a.slice}`);
    o.slice = { axis: axisOf(m[1]), v: Number(m[2]) };
  }
  return o;
}

function drawMarks(o: Opts, rgb: Uint8Array) {
  const cam = camera(o);
  for (const m of o.marks) {
    const d: V3 = [m[0] - cam.eye[0], m[1] - cam.eye[1], m[2] - cam.eye[2]];
    let u: number, v: number;
    if (o.fov) {
      const z = d[0] * cam.fwd[0] + d[1] * cam.fwd[1] + d[2] * cam.fwd[2];
      if (z <= 0) continue;
      const th = Math.tan((o.fov * Math.PI) / 360);
      u = (d[0] * cam.right[0] + d[1] * cam.right[1] + d[2] * cam.right[2]) / (z * 2 * th);
      v = (d[0] * cam.up[0] + d[1] * cam.up[1] + d[2] * cam.up[2]) / (z * 2 * th);
    } else {
      u = (d[0] * cam.right[0] + d[1] * cam.right[1] + d[2] * cam.right[2]) / o.span;
      v = (d[0] * cam.up[0] + d[1] * cam.up[1] + d[2] * cam.up[2]) / o.span;
    }
    const px = Math.round((u / (o.w / o.h) + 0.5) * o.w), py = Math.round((0.5 - v) * o.h);
    for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
      if (Math.abs(dx) !== Math.abs(dy) && dx !== 0 && dy !== 0) continue;
      const X = px + dx, Y = py + dy;
      if (X < 0 || Y < 0 || X >= o.w || Y >= o.h) continue;
      const j = (Y * o.w + X) * 3;
      rgb[j] = 255; rgb[j + 1] = 30; rgb[j + 2] = 60;
    }
  }
}

const TILE = 16;
/** Young-generation cap of each worker (MB), see below. */
const YOUNG_MB = 16;

const o = parseArgs(process.argv.slice(2));
const t0 = Date.now();
// tiles (row-major), handed out on demand (see give())
const tiles: [number, number, number, number][] = [];
for (let y = 0; y < o.h; y += TILE) for (let x = 0; x < o.w; x += TILE) tiles.push([x, y, Math.min(o.w, x + TILE), Math.min(o.h, y + TILE)]);
const nW = Math.max(1, Math.min(o.workers ?? Math.min(cpus().length - 1, 12), tiles.length));
// start the workers first: their module loading overlaps the anatomy build
const workerFile = join(dirname(fileURLToPath(import.meta.url)), 'lib/renderWorker.ts');
// a small young generation: the workers allocate fast (pixels, pruned cells) and V8 would otherwise
// grow each one's to ~64 MB (+0.5 GB on 11 workers); measured CPU cost within the noise
const workers = Array.from({ length: nW }, () => new Worker(workerFile, {
  workerData: { o }, execArgv: process.execArgv, resourceLimits: { maxYoungGenerationSizeMb: YOUNG_MB },
}));
const rgb = new Uint8Array(o.w * o.h * 3);
let left = tiles.length;
const stats: VerifyStats = { calls: 0, fast: 0, mismatch: 0, maxDiff: 0, signFlips: 0 };
let statsLeft = nW;
let finish: () => void, fail: (e: unknown) => void;
const done = new Promise<void>((res, rej) => { finish = res; fail = rej; });
// Each worker renders its own contiguous range of tiles (a band of the image): its cell memo then
// holds the cells of one region, not of the whole image (less memory). A worker whose range is done
// takes the second half of the largest range left (no idle cores at the end). Every pixel is the same
// whichever worker renders it.
const lo = new Int32Array(nW), hi = new Int32Array(nW);
for (let k = 0; k < nW; k++) { lo[k] = Math.floor((k * tiles.length) / nW); hi[k] = Math.floor(((k + 1) * tiles.length) / nW); }
const give = (w: Worker) => {
  const k = workers.indexOf(w);
  if (lo[k] >= hi[k]) {
    let v = -1, most = 0;
    for (let u = 0; u < nW; u++) if (hi[u] - lo[u] > most) { most = hi[u] - lo[u]; v = u; }
    if (v < 0) return; // nothing left
    const mid = lo[v] + (most >> 1);
    lo[k] = mid; hi[k] = hi[v]; hi[v] = mid;
  }
  w.postMessage({ tile: tiles[lo[k]++] });
};
type Msg = { ready?: boolean; tile?: [number, number, number, number]; data?: Uint8Array; stats?: VerifyStats | null };
for (const w of workers) {
  w.on('error', (e) => fail(e));
  w.on('message', (msg: Msg) => {
    if (msg.ready) { give(w); give(w); return; } // two in flight: no idle gap between tiles
    if (msg.tile && msg.data) {
      const [x0, y0, x1] = msg.tile, TW = x1 - x0;
      for (let r = 0; r * TW * 3 < msg.data.length; r++)
        rgb.set(msg.data.subarray(r * TW * 3, (r + 1) * TW * 3), ((y0 + r) * o.w + x0) * 3);
      give(w);
      if (--left === 0) {
        if (!o.verify) finish();
        else for (const v of workers) v.postMessage({ done: true });
      }
      return;
    }
    if ('stats' in msg) {
      const s = msg.stats;
      if (s) { stats.calls += s.calls; stats.mismatch += s.mismatch; stats.signFlips += s.signFlips; stats.maxDiff = Math.max(stats.maxDiff, s.maxDiff); }
      if (--statsLeft === 0) finish();
    }
  });
}

const A = buildAnatomy(await loadModules(o.modules));
for (const w of A.warnings) console.warn('warning:', w);
const scene: SceneData = {
  layers: o.layers
    .map((id) => ({ id, root: A.layers[id]?.root as CNode, geo: (A.layers[id]?.geo ?? A.layers[id]?.root) as CNode }))
    .filter((l) => l.root && l.geo),
  hullGeo: o.slice ? (A.hullGeo ?? A.hull) : null,
  lumens: o.slice ? A.lumens : null,
  colors: A.tissues.map((t) => t.color),
  // sampled SDF grids (none unless a module uses one): their bytes travel once with the scene
  grids: gridBuffers(),
  maps: restMapSpecs(),
};
// one serialisation, shared by every worker
const ser = serialize(scene);
const sab = new SharedArrayBuffer(ser.length);
new Uint8Array(sab).set(ser);
for (const w of workers) w.postMessage({ scene: sab });
await done;
if (o.verify) console.log(`verify: ${stats.calls} values checked, ${stats.mismatch} differ from the full trees (max |Δ| ${stats.maxDiff.toExponential(2)} m, ${stats.signFlips} sign / edge / tissue changes)`);
for (const w of workers) void w.terminate();
drawMarks(o, rgb);
writePNG(o.out, o.w, o.h, rgb);
const layerInfo = o.layers.map((l) => `${l}:${A.layers[l]?.leaves ?? 0}`).join(' ');
console.log(`wrote ${o.out} (${o.w}x${o.h}) in ${((Date.now() - t0) / 1000).toFixed(1)}s  leaves[${layerInfo}]`);
