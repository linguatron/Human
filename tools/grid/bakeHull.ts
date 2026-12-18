/**
 * Bake the procedural body hull (buildAnatomy().hullGeo; labels from the hull's leaves) into a
 * sampled SDF grid asset (src/sdf/grid.ts) with tools/grid/bake.ts. Self-gzipped unless --raw.
 *
 *   npx tsx tools/grid/bakeHull.ts --out out/grid/hull.bin
 *   npx tsx tools/grid/bakeHull.ts --out out/grid/hull.bin --h0 0.012 --levels 3:0.008,3:0.003 --region -0.12,1.45,-0.12,0.12,1.80,0.15
 *
 * Options:
 *   --out FILE         asset path (default out/grid/hull.bin)
 *   --id ID            grid id stored in the asset (default body-hull)
 *   --modules a,b      anatomy modules to build (default: all)
 *   --h0 H             level 0 spacing in metres (default 0.012)
 *   --levels R:B[:F],… finer levels: ratio to the previous one, band half-width (m), fade cells
 *                      (default 3:0.008)
 *   --region x0,y0,z0,x1,y1,z1[;…]  boxes the LAST level is limited to (default: everywhere)
 *   --sub N            sub-samples per cell axis for the overestimate (default 3)
 *   --raw              write uncompressed
 */
import { loadModules } from '../lib/loadModules';
import { buildAnatomy } from '../../src/anatomy/registry';
import { evalInfo } from '../../src/sdf/evalScalar';
import type { Box } from '../../src/sdf/types';
import { bakeGrid, type BakeLevel } from './bake';
import { saveGridFile } from './node';

const a: Record<string, string> = {};
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  if (!argv[i].startsWith('--')) continue;
  const k = argv[i].slice(2);
  a[k] = argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[++i] : 'true';
}
const levels: BakeLevel[] = (a.levels ?? '3:0.008').split(',').filter(Boolean).map((s) => {
  const [r, b, f] = s.split(':').map(Number);
  if (!(r >= 2 && b > 0)) throw new Error(`bad --levels entry ${s} (ratio:band[:fade])`);
  return { ratio: r, band: b, ...(f ? { fade: f } : {}) };
});
if (a.region && levels.length) {
  levels[levels.length - 1].regions = a.region.split(';').map((r) => {
    const v = r.split(',').map(Number);
    if (v.length !== 6 || v.some((x) => !Number.isFinite(x))) throw new Error(`bad --region ${r}`);
    return v as Box;
  });
}

const t0 = Date.now();
const A = buildAnatomy(await loadModules(a.modules ? a.modules.split(',') : undefined));
const field = A.hullGeo ?? A.hull;
if (!field || !A.hull) throw new Error('the anatomy has no hull');
const hull = A.hull;
console.log(`anatomy built in ${((Date.now() - t0) / 1000).toFixed(1)} s; hull box ${field.bb.map((v) => v.toFixed(3)).join(', ')}`);
const keys = A.labels.map((l) => l?.key ?? '');
const res = bakeGrid({
  id: a.id ?? 'body-hull',
  field,
  label: (x, y, z) => keys[evalInfo(hull, x, y, z).lid] || null,
  box: field.bb,
  h0: Number(a.h0 ?? 0.012),
  levels,
  sub: a.sub ? Number(a.sub) : undefined,
  info: { source: 'procedural hull (buildAnatomy)', modules: a.modules ?? 'all', date: new Date().toISOString() },
  log: (s) => console.log(s),
});
const out = a.out ?? 'out/grid/hull.bin';
const n = saveGridFile(out, res.bytes, a.raw !== 'true');
console.log(`${out}: ${(n / 1e6).toFixed(2)} MB (${(res.bytes.length / 1e6).toFixed(2)} MB uncompressed), L ${res.stats.L.toFixed(3)}, ` +
  `palette ${res.grid.palette.length - 1} labels, ${((Date.now() - t0) / 1000).toFixed(1)} s`);
