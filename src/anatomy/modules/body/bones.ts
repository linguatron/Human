/**
 * Cross-module diagnostic for the body hull: finds solid structures of OTHER modules (bones, organs,
 * vessels, nerves) that come close to the skin or poke through it.
 *
 *   npx tsx src/anatomy/modules/body/bones.ts [region|x0,y0,z0,x1,y1,z1] [--modules body,skeleton] [--step 0.003] [--margin 0.003]
 *
 * Regions: head, neck, trunk, pelvis, arm, hand, leg, foot (left side; the body is symmetric) or "all".
 * For every structure label it prints the smallest skin depth found (negative = outside the skin).
 * Real subcutaneous landmarks (acromion, patella, malleoli, phalanges) lie 2–5 mm under the skin.
 */
import { loadModules } from '../../../../tools/lib/loadModules';
import { buildAnatomy } from '../../registry';
import { evalD, evalInfo } from '../../../sdf/evalScalar';
import type { CNode, V3 } from '../../../sdf/types';

const REGIONS: Record<string, number[]> = {
  head: [-0.09, 1.49, -0.13, 0.09, 1.78, 0.14],
  neck: [-0.07, 1.42, -0.10, 0.07, 1.53, 0.08],
  trunk: [0.0, 0.95, -0.16, 0.20, 1.48, 0.14],
  pelvis: [0.0, 0.75, -0.16, 0.20, 1.00, 0.13],
  arm: [0.12, 0.86, -0.10, 0.36, 1.48, 0.08],
  hand: [0.24, 0.70, -0.04, 0.37, 0.90, 0.12],
  leg: [0.02, 0.10, -0.14, 0.20, 0.80, 0.12],
  foot: [0.04, 0.0, -0.10, 0.17, 0.14, 0.22],
  all: [0.0, 0.0, -0.16, 0.40, 1.78, 0.16],
};

const argv = process.argv.slice(2);
const opt = (k: string, d: string) => { const i = argv.indexOf(k); return i >= 0 ? argv[i + 1] : d; };
const pos = argv.filter((a, i) => !a.startsWith('--') && !(i > 0 && argv[i - 1].startsWith('--')));
const regionArg = pos[0] ?? 'head';
const box = REGIONS[regionArg] ?? regionArg.split(',').map(Number);
if (box.length !== 6 || box.some((v) => !Number.isFinite(v))) {
  console.error(`unknown region "${regionArg}" (use ${Object.keys(REGIONS).join(', ')} or x0,y0,z0,x1,y1,z1)`);
  process.exit(2);
}
const only = opt('--modules', 'body,skeleton').split(',');
if (!only.includes('body')) only.push('body');
const step = Number(opt('--step', '0.003'));
const margin = Number(opt('--margin', '0.003'));

const A = buildAnatomy(await loadModules(only));
const hull = A.hull as CNode;
const layers = (['skeleton', 'organs', 'vessels', 'nervous'] as const)
  .map((id) => ({ id, root: A.layers[id]?.root as CNode | undefined }))
  .filter((l): l is { id: typeof l.id; root: CNode } => !!l.root);
const info = { d: 0, tid: 0, lid: 0 };
const hits = new Map<string, { n: number; depth: number; p: V3 }>();
for (let x = box[0]; x <= box[3] + 1e-9; x += step)
  for (let y = box[1]; y <= box[4] + 1e-9; y += step)
    for (let z = box[2]; z <= box[5] + 1e-9; z += step) {
      const h = evalD(hull, x, y, z);
      if (h < -margin) continue; // deeper than the margin under the skin: fine
      for (const l of layers) {
        evalInfo(l.root, x, y, z, info);
        if (info.d >= 0) continue;
        const key = `${l.id}:${A.labels[info.lid]?.key ?? '?'}`;
        const e = hits.get(key) ?? { n: 0, depth: Infinity, p: [x, y, z] as V3 };
        e.n++;
        if (-h < e.depth) { e.depth = -h; e.p = [x, y, z]; }
        hits.set(key, e);
      }
    }
const rows = [...hits.entries()].sort((a, b) => a[1].depth - b[1].depth);
console.log(`region ${regionArg} [${box.join(', ')}], step ${step * 1000} mm, structures within ${margin * 1000} mm of the skin:`);
if (!rows.length) console.log('  none');
for (const [k, v] of rows) {
  const tag = v.depth < 0 ? 'OUTSIDE' : v.depth < 0.0015 ? 'thin' : '';
  console.log(`  ${k.padEnd(44)} ${String(v.n).padStart(5)} pts  min depth ${(v.depth * 1000).toFixed(1).padStart(5)} mm at ${v.p.map((q) => q.toFixed(3)).join(',')} ${tag}`);
}
