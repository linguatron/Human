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
 *   --layers a,b       layers to draw (default: body,skeleton,organs,vessels,nervous; add glass explicitly)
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
 */
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { cpus } from 'node:os';
import { fileURLToPath } from 'node:url';
import { loadModules } from './lib/loadModules';
import { buildAnatomy, type Anatomy } from '../src/anatomy/registry';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import type { CNode, V3 } from '../src/sdf/types';
import type { LayerId } from '../src/anatomy/types';
import { writePNG } from './lib/png';

interface Opts {
  modules?: string[];
  layers: LayerId[];
  view: string;
  target: V3;
  span: number;
  eye?: V3;
  fov?: number;
  clips: { axis: number; gt: boolean; v: number }[];
  slice?: { axis: number; v: number };
  w: number;
  h: number;
  marks: V3[];
  grid?: number;
  out: string;
}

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
    layers: (a.layers ?? 'body,skeleton,organs,vessels,nervous').split(',') as LayerId[],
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
  };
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

const VIEWS: Record<string, { dir: V3; up: V3 }> = {
  front: { dir: [0, 0, 1], up: [0, 1, 0] },
  back: { dir: [0, 0, -1], up: [0, 1, 0] },
  left: { dir: [1, 0, 0], up: [0, 1, 0] },
  right: { dir: [-1, 0, 0], up: [0, 1, 0] },
  top: { dir: [0, 1, 0], up: [0, 0, -1] },
  bottom: { dir: [0, -1, 0], up: [0, 0, 1] },
  iso: { dir: [0.55, 0.35, 0.76], up: [0, 1, 0] },
  iso2: { dir: [-0.55, 0.35, 0.76], up: [0, 1, 0] },
};

const nrm = (v: V3): V3 => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
const crs = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

function camera(o: Opts) {
  let fwd: V3, up: V3, eye: V3;
  if (o.eye) {
    eye = o.eye;
    fwd = nrm([o.target[0] - eye[0], o.target[1] - eye[1], o.target[2] - eye[2]]);
    up = Math.abs(fwd[1]) > 0.95 ? [0, 0, -1] : [0, 1, 0];
  } else if (o.slice) {
    const ax = o.slice.axis;
    fwd = ax === 0 ? [-1, 0, 0] : ax === 1 ? [0, -1, 0] : [0, 0, -1];
    up = ax === 1 ? [0, 0, -1] : [0, 1, 0];
    eye = [...o.target] as V3;
    eye[ax] = o.slice.v;
  } else {
    const v = VIEWS[o.view] ?? VIEWS.front;
    fwd = nrm([-v.dir[0], -v.dir[1], -v.dir[2]]);
    up = v.up;
    eye = [o.target[0] + v.dir[0] * 4, o.target[1] + v.dir[1] * 4, o.target[2] + v.dir[2] * 4];
  }
  const right = nrm(crs(fwd, up));
  const up2 = crs(right, fwd);
  return { eye, fwd, right, up: up2 };
}

function hexRGB(hex: string): V3 {
  const v = parseInt(hex.replace('#', ''), 16);
  return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
}

function renderRows(o: Opts, A: Anatomy, y0: number, y1: number): Uint8Array {
  const cam = camera(o);
  // ray marching / normals / AO through the geometry-only trees (label-only copies skipped), tissues
  // and labels from the full trees
  const layers: { id: LayerId; root: CNode; geo: CNode }[] = o.layers
    .map((id) => ({ id, root: A.layers[id]?.root as CNode, geo: (A.layers[id]?.geo ?? A.layers[id]?.root) as CNode }))
    .filter((l) => l.root && l.geo);
  const hullGeo = A.hullGeo ?? A.hull;
  const tcol = A.tissues.map((t) => hexRGB(t.color));
  const W = o.w, H = o.h;
  const out = new Uint8Array(W * (y1 - y0) * 3);
  const aspect = W / H;
  const pix = o.span / H;

  const clipD = (x: number, y: number, z: number) => {
    let d = -Infinity;
    for (const c of o.clips) {
      const v = c.axis === 0 ? x : c.axis === 1 ? y : z;
      d = Math.max(d, c.gt ? v - c.v : c.v - v); // remove where (v > c) → keep v <= c
    }
    return d;
  };
  const scene = (x: number, y: number, z: number) => {
    let d = Infinity;
    for (const l of layers) { const v = evalD(l.geo, x, y, z); if (v < d) d = v; }
    if (o.clips.length) d = Math.max(d, clipD(x, y, z));
    return d;
  };

  const info = { d: 0, tid: 0, lid: 0 };
  for (let py = y0; py < y1; py++) {
    for (let px = 0; px < W; px++) {
      const u = ((px + 0.5) / W - 0.5) * aspect, v = 0.5 - (py + 0.5) / H;
      let col: V3 = [0.09 + 0.05 * (1 - (py / H)), 0.1 + 0.05 * (1 - py / H), 0.12 + 0.06 * (1 - py / H)];
      if (o.slice) {
        const p: V3 = [
          cam.eye[0] + cam.right[0] * u * o.span + cam.up[0] * v * o.span,
          cam.eye[1] + cam.right[1] * u * o.span + cam.up[1] * v * o.span,
          cam.eye[2] + cam.right[2] * u * o.span + cam.up[2] * v * o.span,
        ];
        let best = Infinity, bt = -1, edge = false;
        for (const l of layers) {
          evalInfo(l.root, p[0], p[1], p[2], info);
          if (Math.abs(info.d) < pix * 0.7) edge = true;
          if (info.d < 0 && info.d < best) { best = info.d; bt = info.tid; }
        }
        if (bt >= 0) col = tcol[bt];
        else if (A.lumens && evalD(A.lumens, p[0], p[1], p[2]) < 0) col = [0.16, 0.22, 0.38];
        else if (hullGeo && evalD(hullGeo, p[0], p[1], p[2]) < 0) col = [0.2, 0.17, 0.16];
        else col = [0.04, 0.04, 0.05];
        if (edge) col = [col[0] * 0.35, col[1] * 0.35, col[2] * 0.35];
      } else {
        let ro: V3, rd: V3, tMax: number;
        if (o.fov) {
          const th = Math.tan((o.fov * Math.PI) / 360);
          rd = nrm([
            cam.fwd[0] + cam.right[0] * u * 2 * th + cam.up[0] * v * 2 * th,
            cam.fwd[1] + cam.right[1] * u * 2 * th + cam.up[1] * v * 2 * th,
            cam.fwd[2] + cam.right[2] * u * 2 * th + cam.up[2] * v * 2 * th,
          ]);
          ro = cam.eye;
          tMax = 4;
        } else {
          ro = [
            cam.eye[0] + cam.right[0] * u * o.span + cam.up[0] * v * o.span,
            cam.eye[1] + cam.right[1] * u * o.span + cam.up[1] * v * o.span,
            cam.eye[2] + cam.right[2] * u * o.span + cam.up[2] * v * o.span,
          ];
          rd = cam.fwd;
          tMax = 8;
        }
        const pixAng = o.fov ? (2 * Math.tan((o.fov * Math.PI) / 360)) / H : 0;
        let t = 0, hit = false;
        for (let i = 0; i < 400 && t < tMax; i++) {
          const x = ro[0] + rd[0] * t, y = ro[1] + rd[1] * t, z = ro[2] + rd[2] * t;
          const d = scene(x, y, z);
          const eps = o.fov ? Math.max(t * pixAng * 0.5, 2e-6) : pix * 0.5;
          if (d < eps) { hit = true; break; }
          t += Math.max(d * 0.85, eps * 0.5);
        }
        if (hit) {
          const x = ro[0] + rd[0] * t, y = ro[1] + rd[1] * t, z = ro[2] + rd[2] * t;
          const e = o.fov ? Math.max(t * pixAng, 2e-6) : pix * 0.5;
          const nx = scene(x + e, y, z) - scene(x - e, y, z);
          const ny = scene(x, y + e, z) - scene(x, y - e, z);
          const nz = scene(x, y, z + e) - scene(x, y, z - e);
          const n = nrm([nx, ny, nz]);
          // which layer / tissue
          let best = Infinity, tid = 0;
          for (const l of layers) {
            evalInfo(l.root, x, y, z, info);
            if (Math.abs(info.d) < best) { best = Math.abs(info.d); tid = info.tid; }
          }
          const cut = o.clips.length > 0 && Math.abs(clipD(x, y, z)) < e * 2;
          const base = tcol[tid];
          const L1 = nrm([-0.4, 0.7, 0.6]);
          const L2: V3 = [-rd[0], -rd[1], -rd[2]];
          const dif = Math.max(0, n[0] * L1[0] + n[1] * L1[1] + n[2] * L1[2]) * 0.6 +
            Math.max(0, n[0] * L2[0] + n[1] * L2[1] + n[2] * L2[2]) * 0.45;
          // cheap AO
          let ao = 0;
          const aoStep = o.fov ? Math.max(t * 0.02, 1e-5) : o.span * 0.006;
          for (let k = 1; k <= 4; k++) {
            const s = aoStep * k;
            ao += Math.max(0, s - scene(x + n[0] * s, y + n[1] * s, z + n[2] * s)) / s;
          }
          const occ = Math.max(0.35, 1 - ao * 0.22);
          const amb = 0.18;
          const k = (amb + dif) * occ * (cut ? 0.8 : 1);
          col = [base[0] * k, base[1] * k, base[2] * k];
          if (cut) col = [col[0] * 0.9 + 0.05, col[1] * 0.9 + 0.05, col[2] * 0.9 + 0.08];
          if (o.fov) { // depth fog for inside views
            const f = Math.exp(-t / 0.25);
            col = [col[0] * f + 0.02 * (1 - f), col[1] * f, col[2] * f];
          }
        }
      }
      // grid
      if (o.grid && !o.fov) {
        const p: V3 = [
          cam.eye[0] + cam.right[0] * u * o.span + cam.up[0] * v * o.span,
          cam.eye[1] + cam.right[1] * u * o.span + cam.up[1] * v * o.span,
          cam.eye[2] + cam.right[2] * u * o.span + cam.up[2] * v * o.span,
        ];
        const ga = (val: number) => Math.abs(val / o.grid! - Math.round(val / o.grid!)) * o.grid! < pix * 0.5;
        let g = false;
        for (let k = 0; k < 3; k++) if (Math.abs(cam.fwd[k]) < 0.5 && ga(p[k])) g = true;
        if (g) col = [col[0] * 0.6 + 0.12, col[1] * 0.6 + 0.14, col[2] * 0.6 + 0.16];
      }
      const j = ((py - y0) * W + px) * 3;
      out[j] = Math.min(255, Math.max(0, Math.round(Math.pow(col[0], 1 / 1.0) * 255)));
      out[j + 1] = Math.min(255, Math.max(0, Math.round(col[1] * 255)));
      out[j + 2] = Math.min(255, Math.max(0, Math.round(col[2] * 255)));
    }
  }
  return out;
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

if (isMainThread) {
  const o = parseArgs(process.argv.slice(2));
  const t0 = Date.now();
  const A = buildAnatomy(await loadModules(o.modules));
  for (const w of A.warnings) console.warn('warning:', w);
  const nW = Math.max(1, Math.min(cpus().length - 1, 12));
  const rows = Math.ceil(o.h / nW);
  const parts: Promise<{ y0: number; data: Uint8Array }>[] = [];
  for (let i = 0; i < nW; i++) {
    const y0 = i * rows, y1 = Math.min(o.h, y0 + rows);
    if (y0 >= y1) break;
    parts.push(new Promise((res, rej) => {
      const w = new Worker(fileURLToPath(import.meta.url), { workerData: { o, y0, y1 }, execArgv: process.execArgv });
      w.once('message', (data: Uint8Array) => res({ y0, data }));
      w.once('error', rej);
    }));
  }
  Promise.all(parts).then((res) => {
    const rgb = new Uint8Array(o.w * o.h * 3);
    for (const r of res) rgb.set(r.data, r.y0 * o.w * 3);
    drawMarks(o, rgb);
    writePNG(o.out, o.w, o.h, rgb);
    const layerInfo = o.layers.map((l) => `${l}:${A.layers[l]?.leaves ?? 0}`).join(' ');
    console.log(`wrote ${o.out} (${o.w}x${o.h}) in ${((Date.now() - t0) / 1000).toFixed(1)}s  leaves[${layerInfo}]`);
  }).catch((e) => { console.error(e); process.exit(1); });
} else {
  const { o, y0, y1 } = workerData as { o: Opts; y0: number; y1: number };
  const A = buildAnatomy(await loadModules(o.modules));
  const data = renderRows(o, A, y0, y1);
  parentPort!.postMessage(data, [data.buffer as ArrayBuffer]);
}
