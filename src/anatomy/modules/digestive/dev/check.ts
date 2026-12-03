/**
 * DEV TOOL: self-checks of the digestive module (run after every layout change).
 *   npx tsx src/anatomy/modules/digestive/dev/check.ts
 *
 *  1. small intestine: length ≥ 2.8 m, outer diameter ≥ 20 mm, wall ≥ 1.5 mm, lumens of non-adjacent
 *     loops ≥ SI.gap apart (walls may fuse), bend radius ≥ 8 mm
 *  2. own lumen systems never merge except at their junctions (and report wall overlaps)
 *  3. lumen radii / wall thickness / leaf budget / build time
 */
import type { V3, CNode } from '../../../../sdf/types';
import { compile, countLeaves } from '../../../../sdf/compile';
import { evalD } from '../../../../sdf/evalScalar';
import { digestiveModule } from '../../digestive';
import { smallIntestine, SI } from '../intestine';
import { STOMACH, DJ_FLEXURE, ILEOCECAL_VALVE, ESOPHAGUS, COLON } from '../layout';
import { resample } from '../util';

const RES = { tissue: () => 0, label: () => 0 };
let fails = 0;
const ok = (c: boolean, m: string) => { if (!c) fails++; console.log(`${c ? '  ✓' : '  ✗'} ${m}`); };

const t0 = performance.now();
const out = digestiveModule.build();
const t1 = performance.now();
digestiveModule.build();
const t2 = performance.now();
ok(t2 - t1 < 50, `build ${(t1 - t0).toFixed(1)} ms (warm ${(t2 - t1).toFixed(1)} ms)`);

let leaves = 0;
for (const l of out.lumens ?? []) leaves += countLeaves(compile(l.node, RES));
for (const s of out.solids ?? []) leaves += countLeaves(compile(s.node, RES));
ok(leaves <= 4000, `leaves ${leaves} ≤ 4000`);

const si = smallIntestine();
ok(si.length >= 2.8, `small intestine length ${si.length.toFixed(3)} m ≥ 2.8 m`);
ok(Math.min(SI.rJejunum, SI.rIleum) + SI.wall >= 0.010 && SI.wall >= 0.0015,
  `SI outer diameter ${(2 * (SI.rJejunum + SI.wall) * 1000).toFixed(0)} → ${(2 * (SI.rIleum + SI.wall) * 1000).toFixed(0)} mm ≥ 20 mm (lumen r ${(SI.rJejunum * 1000).toFixed(1)} → ${(SI.rIleum * 1000).toFixed(1)} mm), wall ${(SI.wall * 1000).toFixed(1)} mm ≥ 1.5 mm`);
ok(si.sep.ok, `SI loops: lumens ≥ ${(SI.gap * 1000).toFixed(1)} mm apart, worst margin ${(si.sep.worst * 1000).toFixed(2)} mm (at s=${si.sep.at.map((v) => v.toFixed(3)).join(', ')})`);
{
  // bend radius: circumradius through centreline points 6 mm apart
  const P = resample(si.centre, 0.003);
  let m = Infinity, at = 0;
  for (let i = 2; i < P.length - 2; i++) {
    const a = P[i - 2], b = P[i], c = P[i + 2];
    const ab = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]), bc = Math.hypot(c[0] - b[0], c[1] - b[1], c[2] - b[2]);
    const ac = Math.hypot(c[0] - a[0], c[1] - a[1], c[2] - a[2]);
    const h = (ab + bc + ac) / 2;
    const r = (ab * bc * ac) / (4 * Math.sqrt(Math.max(0, h * (h - ab) * (h - bc) * (h - ac))) || 1e-12);
    if (r < m) { m = r; at = i * 0.003; }
  }
  ok(m >= 0.008, `SI bend radius ≥ 8 mm: ${(m * 1000).toFixed(1)} mm (at s≈${at.toFixed(3)})`);
}

// own lumen systems pairwise
const sys = (out.lumens ?? []).map((l) => ({ id: l.id, wall: l.wall, c: compile(l.node, RES) as CNode }));
const junctions: Record<string, V3[]> = {
  'dig_esophagus|dig_stomach': [ESOPHAGUS[ESOPHAGUS.length - 1]],
  'dig_stomach|dig_small_intestine': [STOMACH.pylorus],
  'dig_small_intestine|dig_large_intestine': [ILEOCECAL_VALVE],
  'dig_oral|dig_esophagus': [],
};
void DJ_FLEXURE; void COLON;
for (let i = 0; i < sys.length; i++) for (let j = i + 1; j < sys.length; j++) {
  const a = sys[i], b = sys[j];
  const key = `${a.id}|${b.id}`;
  const skip = junctions[key] ?? [];
  const bb = [
    Math.max(a.c.bb[0], b.c.bb[0]) - 0.004, Math.max(a.c.bb[1], b.c.bb[1]) - 0.004, Math.max(a.c.bb[2], b.c.bb[2]) - 0.004,
    Math.min(a.c.bb[3], b.c.bb[3]) + 0.004, Math.min(a.c.bb[4], b.c.bb[4]) + 0.004, Math.min(a.c.bb[5], b.c.bb[5]) + 0.004,
  ];
  if (bb[0] > bb[3] || bb[1] > bb[4] || bb[2] > bb[5]) continue;
  const st = 0.0015;
  let worst = Infinity, wp: V3 = [0, 0, 0];
  for (let x = bb[0]; x <= bb[3]; x += st) for (let y = bb[1]; y <= bb[4]; y += st) for (let z = bb[2]; z <= bb[5]; z += st) {
    if (skip.some((q) => Math.hypot(q[0] - x, q[1] - y, q[2] - z) < 0.030)) continue;
    const da = evalD(a.c, x, y, z);
    if (da > 0.008) continue;
    const db = evalD(b.c, x, y, z);
    const s = Math.max(da, 0) + Math.max(db, 0) + Math.min(0, Math.max(da, db));
    if (s < worst) { worst = s; wp = [x, y, z]; }
  }
  if (worst === Infinity) continue;
  const need = a.wall + b.wall;
  const msg = `${a.id} ↔ ${b.id}: lumen gap ${(worst * 1000).toFixed(1)} mm (walls ${(need * 1000).toFixed(1)}) near [${wp.map((v) => v.toFixed(3))}]`;
  ok(worst > 0.0005, msg + (worst < need ? '  (walls fused)' : ''));
}
console.log(fails ? `✗ ${fails} problem(s)` : '✓ all checks passed');
process.exit(fails ? 1 : 0);
