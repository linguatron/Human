/**
 * DEV TOOL: fit the large-intestine frame into the cavity left by the neighbouring modules.
 *   npx tsx src/anatomy/modules/digestive/dev/relaxColon.ts
 *
 * Starts from the anatomical target frame below (cecum → … → rectum), resamples it densely and
 * relaxes the centreline: points closer to an obstacle than (outer radius + slack) are pushed
 * along the clearance gradient, Laplacian smoothing keeps the curve fair and a weak spring pulls
 * every point back to its target. The rectal end is pinned (it continues into the anal canal).
 * Prints the control points to paste into layout.ts (COLON) and a per-point clearance report.
 * NOTE: layout.ts then got hand tweaks at the hepatic and splenic flexures (points 5, 6, 11, 12:
 * radius 18 mm, moved 1–1.5 mm) so their walls stay clear of the duodenum and the stomach.
 */
import type { V3 } from '../../../../sdf/types';
import { catmullRom, catmullRomRadii } from '../../../../sdf/math';
import { buildField } from './field';
import { arcLengths, pointAt } from '../util';

type L = 'dig_cecum' | 'dig_ascending_colon' | 'dig_transverse_colon' | 'dig_descending_colon' | 'dig_sigmoid' | 'dig_rectum';
const T: { p: V3; r: number; l: L }[] = [
  { p: [-0.0820, 0.9640, 0.0140], r: 0.0225, l: 'dig_cecum' },
  { p: [-0.0880, 0.9800, -0.0040], r: 0.0225, l: 'dig_cecum' },
  { p: [-0.0940, 0.9900, -0.0200], r: 0.0210, l: 'dig_ascending_colon' },
  { p: [-0.0980, 1.0100, -0.0250], r: 0.0200, l: 'dig_ascending_colon' },
  { p: [-0.0960, 1.0280, -0.0150], r: 0.0200, l: 'dig_ascending_colon' },
  { p: [-0.0860, 1.0380, 0.0070], r: 0.0190, l: 'dig_transverse_colon' },
  { p: [-0.0700, 1.0340, 0.0340], r: 0.0190, l: 'dig_transverse_colon' },
  { p: [-0.0450, 1.0300, 0.0580], r: 0.0185, l: 'dig_transverse_colon' },
  { p: [-0.0100, 1.0280, 0.0640], r: 0.0185, l: 'dig_transverse_colon' },
  { p: [0.0250, 1.0280, 0.0630], r: 0.0185, l: 'dig_transverse_colon' },
  { p: [0.0580, 1.0300, 0.0540], r: 0.0185, l: 'dig_transverse_colon' },
  { p: [0.0850, 1.0400, 0.0360], r: 0.0185, l: 'dig_transverse_colon' },
  { p: [0.1040, 1.0500, 0.0080], r: 0.0185, l: 'dig_descending_colon' },
  { p: [0.1080, 1.0380, -0.0180], r: 0.0185, l: 'dig_descending_colon' },
  { p: [0.1040, 1.0150, -0.0300], r: 0.0185, l: 'dig_descending_colon' },
  { p: [0.0960, 0.9900, -0.0330], r: 0.0180, l: 'dig_descending_colon' },
  { p: [0.0880, 0.9760, -0.0180], r: 0.0180, l: 'dig_descending_colon' },
  { p: [0.0760, 0.9700, 0.0040], r: 0.0180, l: 'dig_sigmoid' },
  { p: [0.0500, 0.9620, 0.0110], r: 0.0180, l: 'dig_sigmoid' },
  { p: [0.0250, 0.9520, 0.0090], r: 0.0180, l: 'dig_sigmoid' },
  { p: [0.0080, 0.9400, 0.0030], r: 0.0180, l: 'dig_sigmoid' },
  { p: [0.0010, 0.9250, -0.0060], r: 0.0180, l: 'dig_sigmoid' },
  { p: [0.0000, 0.9100, -0.0160], r: 0.0180, l: 'dig_sigmoid' },
  { p: [0.0000, 0.8960, -0.0260], r: 0.0175, l: 'dig_rectum' },
  { p: [0.0000, 0.8800, -0.0380], r: 0.0185, l: 'dig_rectum' },
  { p: [0.0000, 0.8660, -0.0470], r: 0.0175, l: 'dig_rectum' },
  { p: [0.0000, 0.8490, -0.0570], r: 0.0130, l: 'dig_rectum' },
];
const WALL = 0.0025;
const SLACK = 0.0006;
const PIN_END = 1; // control points at the rectal end that stay fixed

const F = await buildField({});
const dense = catmullRom(T.map((t) => t.p), 6);
const R = catmullRomRadii(T.map((t) => t.r), 6);
const target = dense.map((p) => [...p] as V3);
const P = dense.map((p) => [...p] as V3);
const nFix = PIN_END * 6;
for (let it = 0; it < 400; it++) {
  for (let i = 0; i < P.length - nFix; i++) {
    const p = P[i];
    const need = R[i] + WALL + SLACK;
    const f = F.f(p);
    const d: V3 = [0, 0, 0];
    if (f < need) {
      const g = F.grad(p);
      const gl = Math.hypot(...g) || 1;
      const k = Math.min(0.0012, (need - f) * 0.7);
      d[0] += (g[0] / gl) * k; d[1] += (g[1] / gl) * k; d[2] += (g[2] / gl) * k;
    }
    for (let a = 0; a < 3; a++) {
      if (i > 0) d[a] += ((P[i - 1][a] + P[i + 1][a]) / 2 - p[a]) * 0.15;
      d[a] += (target[i][a] - p[a]) * 0.01;
    }
    P[i] = [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
  }
}
// report
let worst = Infinity;
const cum = arcLengths(P);
console.log(`length ${cum[cum.length - 1].toFixed(3)} m`);
P.forEach((p, i) => {
  const need = R[i] + WALL;
  const w = F.why(p);
  const m = w.v - need;
  worst = Math.min(worst, m);
  if (m < 0.0015 && i % 2 === 0) console.log(`  ${m < 0 ? '✗' : '·'} ${i} [${p.map((v) => v.toFixed(4))}] margin ${(m * 1000).toFixed(1)} mm (${w.n})`);
});
console.log(`worst margin ${(worst * 1000).toFixed(2)} mm`);
// control points: map each target control point to the relaxed dense point with the same index
const ctrl = T.map((t, i) => ({ p: P[Math.min(P.length - 1, i * 6)], r: t.r, l: t.l }));
console.log('export const COLON: { p: V3; r: number; l: string }[] = [');
for (const c of ctrl) console.log(`  { p: [${c.p.map((v) => v.toFixed(4)).join(', ')}], r: ${c.r.toFixed(4)}, l: '${c.l}' },`);
console.log('];');
void pointAt;
