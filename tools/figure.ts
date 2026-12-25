/**
 * Point figure of the loading screen (src/ui/figure.ts) → public/ui/figure.bin: points spread evenly over the
 * scanned skin, the heart, the arteries, the veins and the central nervous system of the atlas itself (scan
 * space), so the picture the player waits with is the body he is about to fly through.
 *
 *   npx tsx tools/figure.ts            (needs public/skin/; ≈ 1 min)
 *
 * Format: Uint16 counts per kind (KINDS order, 8 of them), then per point Uint16 x, y, z (FIGURE_BOX) and the
 * octahedral normal in two bytes.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { MODULES } from '../src/anatomy/modules';
import { buildAnatomy } from '../src/anatomy/registry';
import { scanSpaceOf, SCAN_GRID_ID, SCAN_MAP_ID } from '../src/app/scanSpace';
import { evalD, evalInfo, gradient } from '../src/sdf/evalScalar';
import type { CNode, V3 } from '../src/sdf/types';
import { FIGURE_BOX, FIGURE_KINDS, type FigureKind } from '../src/ui/figureFormat';
import { loadGridFile } from './grid/node';
import { loadRestMapFile } from './restmap/node';

const root = resolve(import.meta.dirname, '..');
loadGridFile(resolve(root, 'public/skin/scan_hull.bin'), SCAN_GRID_ID);
loadRestMapFile(SCAN_MAP_ID, resolve(root, 'public/skin/restmap.bin'));
const A = buildAnatomy(MODULES, { scan: scanSpaceOf() });

interface P { p: V3; n: V3 }

let seed = 20261224;
const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };

/** Crossings of random chords with the surface (uniform per area); `keep` filters and may be slow. */
function sample(node: CNode, c: V3, r: number, want: number, keep: (p: V3) => boolean, maxRays: number): P[] {
  const out: P[] = [];
  for (let k = 0; k < maxRays && out.length < want; k++) {
    const z = 2 * rnd() - 1, a = 2 * Math.PI * rnd(), s = Math.sqrt(1 - z * z);
    const d: V3 = [s * Math.cos(a), z, s * Math.sin(a)];
    const u: V3 = Math.abs(d[1]) < 0.9 ? norm([d[2], 0, -d[0]]) : norm([0, d[2], -d[1]]);
    const v: V3 = [d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0]];
    const q = r * Math.sqrt(rnd()), b = 2 * Math.PI * rnd(), cu = q * Math.cos(b), cv = q * Math.sin(b);
    const o: V3 = [0, 1, 2].map((i) => c[i] + u[i] * cu + v[i] * cv - d[i] * r) as V3;
    let t = 0, prev = 1;
    for (let i = 0; i < 900 && t < 2 * r; i++) {
      const p: V3 = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
      const f = evalD(node, p[0], p[1], p[2]);
      if ((f < 0) !== (prev < 0) && i > 0 && keep(p)) out.push({ p, n: gradient(node, p[0], p[1], p[2], 5e-4) });
      prev = f;
      t += Math.max(Math.abs(f) * 0.9, 4e-4);
    }
  }
  return out;
}

const norm = (v: V3): V3 => { const l = Math.hypot(...v) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };

/** An even subset of about `n` points: the largest spacing that still leaves that many. */
function even(all: P[], n: number): P[] {
  const pick = (r: number): P[] => {
    const cell = new Map<string, P[]>(), res: P[] = [];
    for (const a of all) {
      const i = a.p.map((x) => Math.floor(x / r));
      let ok = true;
      for (let x = -1; x <= 1 && ok; x++) for (let y = -1; y <= 1 && ok; y++) for (let z = -1; z <= 1 && ok; z++) {
        for (const b of cell.get(`${i[0] + x},${i[1] + y},${i[2] + z}`) ?? []) {
          if (Math.hypot(a.p[0] - b.p[0], a.p[1] - b.p[1], a.p[2] - b.p[2]) < r) { ok = false; break; }
        }
      }
      if (!ok) continue;
      const k = i.join(',');
      const c = cell.get(k);
      if (c) c.push(a); else cell.set(k, [a]);
      res.push(a);
    }
    return res;
  };
  let lo = 1e-4, hi = 0.05, best = all;
  for (let i = 0; i < 14; i++) {
    const m = Math.sqrt(lo * hi), res = pick(m);
    if (res.length >= n) { lo = m; best = res; } else hi = m;
  }
  return best.slice(0, n);
}

const info = { d: 0, tid: 0, lid: 0 };
const nameAt = (node: CNode, p: V3) => { evalInfo(node, p[0], p[1], p[2], info); return A.labels[info.lid] ?? null; };
const L = A.layers;
const vein = /вен(а|ы|ный|озн)|венечный синус/i;
const chamber = /желудоч|предсерди|ушко|борозда/i;
const seen = new Map<string, number>();
const layerNode = (id: 'vessels' | 'organs' | 'nervous') => (L[id].geo ?? L[id].root)!;
const byLabel = (id: 'vessels' | 'organs' | 'nervous', test: (name: string, system: string | undefined) => boolean) => (p: V3) => {
  const l = nameAt(L[id].root!, p);
  if (!l || !test(l.name, l.system)) return false;
  seen.set(`${id}: ${l.name}`, (seen.get(`${id}: ${l.name}`) ?? 0) + 1);
  return true;
};

const WANT: Record<FigureKind, number> = { skin: 9000, heart: 1100, artery: 3400, vein: 1700, nerve: 1300 };
const body: V3 = [0, 0.92, 0.03], chest: V3 = [0.01, 1.28, 0.03];
const sets: Record<FigureKind, () => P[]> = {
  skin: () => sample((A.hullGeo ?? A.hull)!, body, 1.05, WANT.skin * 3, () => true, 4e5),
  heart: () => sample(layerNode('organs'), chest, 0.16, WANT.heart * 3, byLabel('organs', (n, s) => s === 'cardiovascular' && chamber.test(n)), 4e4),
  artery: () => sample(layerNode('vessels'), body, 1.05, WANT.artery * 3, byLabel('vessels', (n, s) => s === 'cardiovascular' && !vein.test(n)), 6e5),
  vein: () => sample(layerNode('vessels'), body, 1.05, WANT.vein * 3, byLabel('vessels', (n) => vein.test(n)), 4e5),
  nerve: () => sample(layerNode('nervous'), [0, 1.45, 0], 0.4, WANT.nerve * 3, (p) => p[1] > 1.05 && Math.abs(p[0]) < 0.09, 6e4),
};

const counts = new Uint16Array(8);
const pts: P[] = [];
for (const [i, k] of FIGURE_KINDS.entries()) {
  const t0 = performance.now();
  const all = sets[k]();
  const res = even(all, WANT[k]);
  counts[i] = res.length;
  pts.push(...res);
  console.log(`${k}: ${all.length} crossings → ${res.length} points, ${((performance.now() - t0) / 1000).toFixed(1)} s`);
}
console.log([...seen].sort((a, b) => b[1] - a[1]).slice(0, 60).map(([n, c]) => `${n} ${c}`).join('\n'));

const buf = Buffer.alloc(16 + pts.length * 8);
counts.forEach((c, i) => buf.writeUInt16LE(c, i * 2));
pts.forEach(({ p, n }, i) => {
  const o = 16 + i * 8;
  for (let a = 0; a < 3; a++) {
    const [lo, hi] = FIGURE_BOX[a];
    buf.writeUInt16LE(Math.max(0, Math.min(65535, Math.round(((p[a] - lo) / (hi - lo)) * 65535))), o + a * 2);
  }
  const s = Math.abs(n[0]) + Math.abs(n[1]) + Math.abs(n[2]) || 1;
  let u = n[0] / s, v = n[1] / s;
  if (n[2] < 0) [u, v] = [(1 - Math.abs(v)) * (u >= 0 ? 1 : -1), (1 - Math.abs(u)) * (v >= 0 ? 1 : -1)];
  buf.writeUInt8(Math.round((u * 0.5 + 0.5) * 255), o + 6);
  buf.writeUInt8(Math.round((v * 0.5 + 0.5) * 255), o + 7);
});
mkdirSync(resolve(root, 'public/ui'), { recursive: true });
writeFileSync(resolve(root, 'public/ui/figure.bin'), buf);
const mm = [0, 1, 2].map((a) => [Math.min(...pts.map((q) => q.p[a])).toFixed(3), Math.max(...pts.map((q) => q.p[a])).toFixed(3)]);
const heart = pts.slice(counts[0], counts[0] + counts[1]);
console.log('box', mm.join(' '), 'heart centre', [0, 1, 2].map((a) => (heart.reduce((s, q) => s + q.p[a], 0) / heart.length).toFixed(3)).join(' '), `${buf.length} bytes`);
