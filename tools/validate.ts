/**
 * Anatomy validator.
 *
 *   npx tsx tools/validate.ts                 # everything
 *   npx tsx tools/validate.ts --module ear    # focus reports on one module (others still built)
 *   npx tsx tools/validate.ts --only ear,body # build only these modules
 *   npx tsx tools/validate.ts --time          # + time per section (stderr)
 *
 * Checks:
 *  1. build warnings (unknown tissues/labels, duplicate keys) and per-layer leaf counts
 *  2. PATHS: every sample along every module path must be in free space (outside all solid
 *     layers) with ≥ clearance; reports the blocking layer + structure label
 *  3. POIS: teleport positions must be in free space with room for the observer
 *  4. CORRIDORS: other modules' footprints must keep CLEARANCE away from reserved corridors
 *  5. LUMEN CONTACTS: lumens of different modules must not touch / come closer than 1.5 mm
 *     unless the pair is listed in LUMEN_CONNECTIONS
 * Exit code 1 if any error.
 *
 * Speed (the report is the one the plain point-by-point evaluation of the whole trees gives): only
 * samples that could fail are evaluated on the whole trees. The rest are settled by the trees pruned
 * to their 8 mm cell (tools/lib/cells.ts: exact within the margin, beyond it only "farther than the
 * margin") or, for corridors, by a proof that a whole corridor segment stays clear of a footprint
 * (tools/lib/segment.ts); a sample that comes within 1e-9 m of a threshold goes to the whole trees.
 */
import { loadModules } from './lib/loadModules';
import { buildAnatomy } from '../src/anatomy/registry';
import { CORRIDORS, CLEARANCE, LUMEN_CONNECTIONS, samplePolyline } from '../src/anatomy/landmarks';
import { evalD, evalInfo } from '../src/sdf/evalScalar';
import { geometryOnly } from '../src/sdf/geometry';
import type { CNode, V3 } from '../src/sdf/types';
import { LAYERS } from '../src/anatomy/types';
import { boxInter, boxEmpty, boxExpand } from '../src/sdf/math';
import { BUILTIN_POIS } from '../src/data/pois';
import { CellTrees, prunedValue } from './lib/cells';
import { segClear } from './lib/segment';

const args = process.argv.slice(2);
const arg = (k: string) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : undefined; };
const focus = arg('module');
const only = arg('only')?.split(',');
const T0 = performance.now();
const tick = (s: string) => { if (args.includes('--time')) console.error(`[time] ${s}: ${((performance.now() - T0) / 1000).toFixed(2)} s`); };

/** Guard band: a value within this of a threshold is decided on the whole trees. */
const GUARD = 1e-9;
/** Cell size and prune margin of the fast checks (m); the margin covers every threshold below it. */
const CELL = 0.008;

const A = buildAnatomy(await loadModules(only));
tick('build');
let errors = 0, warns = 0;
const err = (m: string) => { errors++; console.log('  ✗ ' + m); };
const warn = (m: string) => { warns++; console.log('  ! ' + m); };
const fmt = (p: V3) => `(${p.map((v) => v.toFixed(4)).join(', ')})`;
const label = (lid: number) => A.labels[lid]?.name ?? '?';

console.log('── build ──');
for (const w of A.warnings) warn(w);
console.log('  leaves: ' + LAYERS.map((l) => {
  const L = A.layers[l];
  return `${l}=${L.leaves}${L.geoLeaves !== undefined && L.geoLeaves !== L.leaves ? ` (geometry ${L.geoLeaves})` : ''}`;
}).join('  '));

const solidLayers = LAYERS.filter((l) => A.layers[l].solid && A.layers[l].root)
  .map((l) => ({ id: l, root: A.layers[l].root as CNode, geo: (A.layers[l].geo ?? A.layers[l].root) as CNode }));
/** Free space as the app's collisions see it (geometry-only trees); the blocker's label (lazy) from the full tree. */
function freeAt(p: V3) {
  let best = Infinity, layer = '', root: CNode | null = null;
  for (const L of solidLayers) {
    const d = evalD(L.geo, p[0], p[1], p[2]);
    if (d < best) { best = d; layer = L.id; root = L.root; }
  }
  const r = root as CNode | null;
  return { d: best, layer, get lid(): number { return r ? evalInfo(r, p[0], p[1], p[2], { d: 0, tid: 0, lid: 0 }).lid : 0; } };
}

/**
 * True if the free space at p is provably ≥ T (T ≤ margin): every layer's pruned value is beyond the
 * margin or (exact) ≥ T + GUARD. False: decide with freeAt().
 */
const pathCells = new CellTrees(solidLayers.map((L) => L.geo), {
  cell: CELL,
  margin: Math.max(CELL, ...A.paths.map((p) => p.clearance ?? 0.0008)) + 0.001,
});
function surelyFree(p: V3, T: number): boolean {
  const P = pathCells.at(p[0], p[1], p[2]);
  for (const t of P) if (!(prunedValue(t, p[0], p[1], p[2]) >= T + GUARD)) return false;
  return true;
}

console.log('── paths ──');
for (const path of A.paths) {
  if (focus && path.module !== focus) continue;
  const clr = path.clearance ?? 0.0008;
  const pts = samplePolyline(path.points, 0.0005);
  let bad = 0, worst = Infinity, worstP: V3 = [0, 0, 0], worstInfo = { d: 0, layer: '', lid: 0 };
  for (const p of pts) {
    if (surelyFree(p, clr)) continue; // f.d ≥ clr: neither bad nor the worst blocked sample
    const f = freeAt(p);
    if (f.d < clr) { bad++; if (f.d < worst) { worst = f.d; worstP = p; worstInfo = f; } }
  }
  if (bad) err(`path ${path.module}/${path.id} "${path.name}": ${bad}/${pts.length} samples blocked; worst d=${(worst * 1000).toFixed(2)}mm at ${fmt(worstP)} by ${worstInfo.layer}:"${label(worstInfo.lid)}"`);
  else console.log(`  ✓ path ${path.module}/${path.id} (${pts.length} samples, ${(pts.length * 0.5).toFixed(0)} mm)`);
}
tick('paths');

console.log('── teleport points ──');
// built-in points (src/data/pois.ts) sit in the assembled anatomy: checked when every module is built
const builtins = only || focus ? [] : BUILTIN_POIS;
for (const poi of [...builtins, ...A.pois]) {
  const f = freeAt(poi.pos);
  const need = poi.scale * 0.3;
  if (f.d < need) err(`poi ${poi.id} "${poi.name}": free space ${(f.d * 1000).toFixed(2)}mm < ${(need * 1000).toFixed(2)}mm (blocked by ${f.layer}:"${label(f.lid)}") at ${fmt(poi.pos)}`);
}
console.log(`  checked ${A.pois.length + builtins.length} POIs (${builtins.length} built-in)`);
tick('teleport points');

console.log('── corridors ──');
for (const c of CORRIDORS) {
  const pts = samplePolyline(c.pts, 0.002);
  // the corridor's polyline segments (samplePolyline's points lie on them)
  const segs = c.pts.slice(1).map((b, i) => {
    const a = c.pts[i];
    return { o: a, d: [b[0] - a[0], b[1] - a[1], b[2] - a[2]], t0: 0, t1: 1 };
  });
  for (const fp of A.footprints) {
    if (!fp.node || fp.id === c.owner || c.allow?.includes(fp.id)) continue;
    if (focus && fp.id !== focus && c.owner !== focus) continue;
    // the drawn surface (geometry-only tree); the intruder's label from the full tree
    const geo = geometryOnly(fp.node) ?? fp.node;
    // only gaps below CLEARANCE are reported: a footprint provably farther than r + CLEARANCE from the
    // whole corridor line has none
    const T = c.r + CLEARANCE + GUARD;
    if (segs.every((s) => segClear(geo, s, T))) continue;
    let worst = Infinity, wp: V3 = [0, 0, 0];
    for (const p of pts) {
      const gap = evalD(geo, p[0], p[1], p[2]) - c.r;
      if (gap < worst) { worst = gap; wp = p; }
    }
    if (worst < CLEARANCE) {
      const wl = evalInfo(fp.node, wp[0], wp[1], wp[2], { d: 0, tid: 0, lid: 0 }).lid;
      err(`corridor ${c.owner}/${c.name}: module '${fp.id}' intrudes (gap ${(worst * 1000).toFixed(2)}mm) near ${fmt(wp)} — "${label(wl)}"`);
    }
  }
}
tick('corridors');

console.log('── lumen contacts ──');
const allowed = (a: string, b: string) => a === b || LUMEN_CONNECTIONS.some(([x, y]) => (x === a && y === b) || (x === b && y === a));
const sys = A.lumenSystems;
/** Margin of the pruned lumen trees: covers the 3 mm skip test and the 1.5 mm report threshold. */
const LM = 0.006;
for (let i = 0; i < sys.length; i++) for (let j = i + 1; j < sys.length; j++) {
  const a = sys[i], b = sys[j];
  if (allowed(a.module, b.module)) continue;
  if (focus && a.module !== focus && b.module !== focus) continue;
  const bb = boxInter(boxExpand(a.root.bb, 0.002), boxExpand(b.root.bb, 0.002));
  if (boxEmpty(bb)) continue;
  const vol = (bb[3] - bb[0]) * (bb[4] - bb[1]) * (bb[5] - bb[2]);
  const step = Math.max(0.001, Math.cbrt(vol / 400000));
  const cells = new CellTrees([a.root, b.root], { cell: CELL, margin: LM });
  let worst = Infinity, wp: V3 = [0, 0, 0];
  for (let x = bb[0]; x <= bb[3]; x += step)
    for (let y = bb[1]; y <= bb[4]; y += step)
      for (let z = bb[2]; z <= bb[5]; z += step) {
        // pruned values: exact within ±LM; beyond it only the side. A point is settled without the
        // whole trees when a is surely > 3 mm away (skipped, as below) or the separation is surely
        // ≥ 1.5 mm (it can be neither reported nor the reported worst point).
        const P = cells.at(x, y, z);
        const ra = prunedValue(P[0], x, y, z);
        if (ra > 0.003 + GUARD) continue;
        if (ra >= -LM) {
          const rb = prunedValue(P[1], x, y, z);
          if (rb > 0.0015 + GUARD) continue; // s ≥ max(db, 0) > 1.5 mm
          if (rb >= -LM && Math.max(ra, 0) + Math.max(rb, 0) + Math.min(0, Math.max(ra, rb)) >= 0.0015 + GUARD) continue;
        }
        const da = evalD(a.root, x, y, z);
        if (da > 0.003) continue;
        const db = evalD(b.root, x, y, z);
        const s = Math.max(da, 0) + Math.max(db, 0) + Math.min(0, Math.max(da, db));
        if (s < worst) { worst = s; wp = [x, y, z]; }
      }
  if (worst < 0.0015) err(`lumens ${a.module}/${a.id} and ${b.module}/${b.id} touch or are closer than 1.5mm (sep≈${(worst * 1000).toFixed(2)}mm, grid ${(step * 1000).toFixed(1)}mm) near ${fmt(wp)}`);
}
tick('lumen contacts');

console.log(`\n${errors ? '✗' : '✓'} ${errors} error(s), ${warns} warning(s)`);
process.exit(errors ? 1 : 0);
