/**
 * DEV TOOL: map the space available to the small-intestine centreline.
 *
 *   npx tsx src/anatomy/modules/digestive/dev/space.ts [--R 0.0125] [--step 0.004] [--path]
 *
 * Prints horizontal (y) slices of the abdomen: '.' = a tube of OUTER radius R fits with its
 * centreline here, a letter = the limiting obstacle (c colon, s skin, k cardio, n nervous,
 * b skeleton/bones, d duodenum, B bladder, u ureter, …). Also reports the admissible volume.
 * With --path, the current SI centreline is overlaid ('o').
 */
import type { V3 } from '../../../../sdf/types';
import { buildField } from './field';
import { SI_CENTRELINE } from '../siPath';
import { SI } from '../intestine';

const args = process.argv.slice(2);
const arg = (k: string, d: string) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
const R = Number(arg('R', String(SI.rJejunum + SI.wall)));
const ST = Number(arg('step', '0.004'));
const F = await buildField({ colon: true, cache: arg('cache', 'out/digestive/field-si.bin') });
const CH: Record<string, string> = {
  colon: 'c', appendix: 'a', skin: 's', cardio: 'k', nervous: 'n', skeleton: 'b', body: 'm', respiratory: 'r',
  duodenum: 'd', stomach: 'S', bladder: 'B', ureter: 'u', kidney: 'K', liver: 'L', pancreas: 'P', spleen: 'p',
  gallbladder: 'g', esophagus: 'e',
};
let vol = 0;
const y0 = Number(arg('y0', '0.86')), y1 = Number(arg('y1', '1.04'));
for (let y = y1; y >= y0 - 1e-9; y -= Number(arg('dy', '0.012'))) {
  const rows: string[] = [];
  for (let z = 0.096; z >= -0.06; z -= ST) {
    let row = '';
    for (let x = -0.11; x <= 0.11 + 1e-9; x += ST) {
      const p: V3 = [x, y, z];
      const v = F.f(p);
      if (v >= R) { row += '.'; } else {
        const w = F.why(p);
        row += v >= R - 0.003 ? (CH[w.n] ?? '?').toLowerCase() === CH[w.n] ? ',' : ',' : (CH[w.n] ?? '?');
      }
    }
    rows.push(`${z.toFixed(3).padStart(7)} ${row}`);
  }
  if (args.includes('--path')) {
    for (const p of SI_CENTRELINE) {
      if (Math.abs(p[1] - y) > 0.006) continue;
      const i = Math.round((p[0] + 0.11) / ST), j = Math.round((0.096 - p[2]) / ST);
      if (j >= 0 && j < rows.length) { const r = rows[j]; rows[j] = r.slice(0, 8 + i) + 'o' + r.slice(9 + i); }
    }
  }
  console.log(`y=${y.toFixed(3)}  (x → from -0.11 [right] to +0.11 [left]; rows: z from front 0.096 down to back -0.06)`);
  console.log(rows.join('\n'));
}
// admissible volume (fine grid)
for (let x = -0.12; x <= 0.12; x += 0.003) for (let y = 0.84; y <= 1.06; y += 0.003) for (let z = -0.07; z <= 0.10; z += 0.003) {
  if (F.f([x, y, z]) >= R) vol += 0.003 ** 3;
}
console.log(`admissible centreline volume for R=${R}: ${(vol * 1e6).toFixed(1)} cm³`);
