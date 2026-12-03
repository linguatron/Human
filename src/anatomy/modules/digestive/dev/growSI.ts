/**
 * DEV TOOL: lay out the jejunum/ileum centreline by constrained differential growth.
 *
 *   npx tsx src/anatomy/modules/digestive/dev/fieldGrid.ts          # once: fill the clearance cache
 *   npx tsx src/anatomy/modules/digestive/dev/growSI.ts --out si.json   # grow (≈ 15–30 min)
 *   npx tsx src/anatomy/modules/digestive/dev/growSI.ts --in si.json --iters 0 --write   # check + write
 *        [--seed 4] [--target 3.0] [--iters 60000] [--grow/--soft/--bend/--jam/--noise/--bias …]
 *        [--rj/--ri/--gap/--taper trial overrides of SI] [--dump] [--cache f.bin]
 *
 * With the defaults the run passes through siPath.ts (2.980 m, ≈ 8 800 iterations) for the
 * neighbouring modules of iteration 3 (the initial route alone keeps the mesenteric order). The
 * radius profile (SI in intestine.ts) and the clearance field (field.ts: the loops' walls may fuse
 * with the colon's and the duodenum's, lumens ≥ SI_FUSE apart) set how much fits.
 *
 * The centreline joins the duodenojejunal flexure to the ileocecal valve. Its first and last few
 * millimetres are PINNED (hand-placed exits out of the duodenum and into the cecum, exempt from the
 * clearance field because there the tube joins those lumens). The rest starts as a short route along
 * the mesenteric order (below) and grows as a nearly inextensible chain whose segment rest lengths
 * increase by GROW per iteration (segments longer than 1.5·H are split; rest lengths may run ahead
 * of the actual ones by JAM at most), so the chain buckles into meanders that spread through the free
 * space. Every iteration:
 *   soft forces — bi-Laplacian fairing, push from obstacles, loop repulsion out to SOFT beyond the
 *                 hard spacing, smooth noise (varied, irregular loops), optionally (--bias) a pull
 *                 of every part of the tube towards where the mesenteric order puts it;
 *   hard projection — chain lengths; field.ts clearance: centreline ≥ r(u) + wall from every
 *                 obstacle; lumens of non-adjacent parts ≥ SI.gap apart (intestine.ts →
 *                 siSeparation); the peritoneal cavity bounds (cavity.ts: posterior parietal
 *                 peritoneum, transverse mesocolon, true pelvis); bend radius ≥ BEND.
 * Growth runs in cycles followed by a settling phase (no growth, no noise, compression released);
 * the longest settled state that passes the strict checks (exact clearance, separation, cavity,
 * bend radius ≥ BENDCHK) is kept. Deterministic for a given seed and neighbouring modules.
 */
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import type { V3 } from '../../../../sdf/types';
import { catmullRom } from '../../../../sdf/math';
import { buildField } from './field';
import { margin as cavMargin, clamp as cavClamp, push as cavPush } from './cavity';
import { siSeparation, siRadius, SI } from '../intestine';
import { resample, arcLengths, pointAt, prng } from '../util';
import { SI_START, SI_END } from './siEnds';

const args = process.argv.slice(2);
const arg = (k: string, d: string) => { const i = args.indexOf('--' + k); return i >= 0 ? args[i + 1] : d; };
const num = (k: string, d: number) => Number(arg(k, String(d)));
// trial overrides of intestine.ts (write the values used back into SI before committing a layout)
SI.rJejunum = num('rj', SI.rJejunum);
SI.rIleum = num('ri', SI.rIleum);
SI.gap = num('gap', SI.gap);
if (args.includes('--taper')) SI.taper = arg('taper', '').split(',').map(Number) as [number, number];
const ITERS = num('iters', 60000);
const rnd = prng(num('seed', 4));
const TARGET = num('target', 3.0);
const GROW = num('grow', 0.002);
const FAIR = num('fair', 0.12);
/** Noise knots every NOISE_PTS points; rest lengths may exceed the actual length by JAM. */
const NOISE_PTS = num('noisepts', 8);
const JAM = num('jam', 1.05);
/** Settling cycles after the target length is reached (loops spread out evenly). */
const RELAX = num('relax', 3);
const CYCLE = num('cycle', 100);
const SETTLE = num('settle', 60);
const NOISE = num('noise', 0.0002);
/** Extra spacing (beyond the hard lumen gap) over which loops still push each other apart. */
const SOFT = num('soft', 0.0008);
/** Minimum bend radius of the centreline. */
const BEND = num('bend', 0.009);
/** Strict check: smallest allowed bend radius (6 mm chords). */
const BENDCHK = num('bendchk', 0.008);
/**
 * Soft push bands: obstacles and cavity bounds start pushing this close (the hard limits keep
 * 0.3 mm). Narrow, so the loops lie against the walls and the colon instead of keeping a layer of
 * unused space along every surface (3 mm bands cost ≈ 20 % of the room).
 */
const OBS_BAND = num('obsband', 0.0008);
const CAV_BAND = num('cavband', 0.0008);
/** Stop after this many cycles without a longer valid state. */
const STALL = num('stall', 25);
const H = 0.003; // point spacing
/** The cavity top bound applies beyond this arc length (the pinned exit starts above it). */
const FREE_ARC = 0.05;

mkdirSync('out/digestive', { recursive: true });
const F = await buildField({ colon: true, cache: arg('cache', 'out/digestive/field-si.bin') });

const NS = SI_START.length, NE = SI_END.length;

/**
 * Mesenteric order of the coils, by normalised arc position: the jejunum (first ≈ 2/5) in the upper
 * left of the infracolic space — first loops in the left infracolic recess behind the transverse
 * colon, then down the left side and over to the umbilical region — the ileum in the right
 * infracolic space, the lower abdomen and the pelvis (above the bladder, in front of the sigmoid and
 * rectum), the terminal ileum rising out of the pelvis over the right iliac vessels to the cecum.
 * Each part of the tube is pulled towards its guide point only beyond a leash, so the loops stay
 * free; the same route (shortened) is the initial chain.
 */
const ORDER: V3[] = [
  [0.0334, 0.9995, 0.0333], // end of the pinned exit
  [0.058, 1.020, 0.000],    // left infracolic recess (behind the transverse colon)
  [0.050, 0.995, -0.012],   // left infracolic space, posterior
  [0.065, 0.985, 0.045],    // left side, anterior
  [0.050, 0.955, 0.050],    // left lower quadrant (above the sigmoid)
  [0.020, 0.975, 0.050],    // umbilical region (end of the jejunum ≈ 0.4)
  [-0.030, 0.990, 0.040],   // right upper infracolic space
  [-0.055, 0.995, -0.008],  // right infracolic space, posterior
  [-0.060, 0.970, 0.045],   // right side
  [-0.030, 0.945, 0.050],   // hypogastric region
  [0.000, 0.930, 0.045],
  [0.010, 0.908, 0.025],    // pelvis (above the bladder, in front of the rectum)
  [-0.030, 0.920, 0.030],
  [-0.045, 0.950, 0.030],   // terminal ileum rising to the cecum
  SI_END[0],
];
/** Pull strength beyond a leash of LEASH metres from the guide curve (off: the initial route suffices). */
const BIAS = num('bias', 0);
const LEASH = num('leash', 0.035);
/** The guide is parameterised by its own normalised arc length. */
const ORDER_CUM = arcLengths(ORDER);
const ORDER_AT = (u: number): V3 => pointAt(ORDER, ORDER_CUM, u * ORDER_CUM[ORDER_CUM.length - 1]);

let P: V3[] = args.includes('--in')
  ? (JSON.parse(readFileSync(arg('in', ''), 'utf8')) as V3[])
  : [...SI_START, ...resample(catmullRom(ORDER, 6), H).slice(1, -1), ...SI_END];

const dist = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const lengthOf = (pts: V3[]) => { const c = arcLengths(pts); return c[c.length - 1]; };
const pinned = (i: number, n: number) => i < NS || i >= n - NE;

interface Check { field: number; sep: number; cav: number; bend: number; ok: boolean; L: number }
/** Strict validity: exact clearance (every 1.5 mm), loop separation, cavity bounds. */
function check(pts: V3[], exact: boolean): Check {
  const n = pts.length;
  const cum = arcLengths(pts);
  const L = cum[n - 1];
  let field = Infinity, cav = Infinity;
  for (let i = NS; i < n - NE - 1; i++) {
    const a = pts[i], b = pts[i + 1];
    const k = Math.max(1, Math.ceil(dist(a, b) / 0.0015));
    for (let t = 0; t < k; t++) {
      const p: V3 = [a[0] + ((b[0] - a[0]) * t) / k, a[1] + ((b[1] - a[1]) * t) / k, a[2] + ((b[2] - a[2]) * t) / k];
      const s = cum[i] + ((cum[i + 1] - cum[i]) * t) / k;
      const R = siRadius(s / L) + SI.wall;
      field = Math.min(field, (exact ? F.exact(p) : F.f(p)) - R);
      cav = Math.min(cav, cavMargin(p, s > FREE_ARC));
    }
  }
  const sep = siSeparation(pts).worst;
  const bend = minBend(pts);
  return { field, sep, cav, bend, ok: field >= 0 && sep >= -1e-4 && cav >= -1e-4 && bend >= BENDCHK, L };
}

// ── spatial hash for loop–loop interactions ──
const CELL = 2 * SI.rJejunum + SI.gap + SOFT;
const key = (x: number, y: number, z: number) => ((x + 512) * 1024 + (y + 512)) * 1024 + (z + 512);
function buildHash(pts: V3[]) {
  const g = new Map<number, number[]>();
  pts.forEach((p, i) => {
    const k = key(Math.floor(p[0] / CELL), Math.floor(p[1] / CELL), Math.floor(p[2] / CELL));
    const c = g.get(k);
    if (c) c.push(i); else g.set(k, [i]);
  });
  return g;
}
/** Calls fn(i, j, d, need) for every non-adjacent pair closer than need + extra. */
function pairs(pts: V3[], cum: number[], rad: number[], extra: number, fn: (i: number, j: number, d: number, need: number) => void) {
  const g = buildHash(pts);
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const cx = Math.floor(p[0] / CELL), cy = Math.floor(p[1] / CELL), cz = Math.floor(p[2] / CELL);
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c = -1; c <= 1; c++) {
      const cellPts = g.get(key(cx + a, cy + b, cz + c));
      if (!cellPts) continue;
      for (const j of cellPts) {
        if (j <= i) continue;
        const need = rad[i] + rad[j] + SI.gap;
        if (cum[j] - cum[i] < ((Math.PI * need) / 2) * 1.08) continue;
        const q = pts[j];
        const d = dist(p, q);
        if (d < need + extra) fn(i, j, d || 1e-9, need);
      }
    }
  }
}

/** Rest length of every segment (grows; segments longer than 1.5·H are split). */
let rest: number[] = [];
const initRest = () => { rest = P.slice(1).map((p, i) => dist(P[i], p)); };
initRest();

/** Loop separation, clearance field and cavity bounds (hard constraints). */
function projectHard() {
  const n = P.length;
  const cum = arcLengths(P);
  const L = cum[n - 1];
  const rad = cum.map((s) => siRadius(s / L));
  const corr: V3[] = P.map(() => [0, 0, 0]);
  const cnt = new Float64Array(n);
  pairs(P, cum, rad, 0.0004, (i, j, d, need) => {
    const want = need + 0.0004;
    if (d >= want) return;
    const s = (want - d) / 2 / d;
    for (let k = 0; k < 3; k++) { const u = (P[i][k] - P[j][k]) * s; corr[i][k] += u; corr[j][k] -= u; }
    cnt[i]++; cnt[j]++;
  });
  for (let i = 0; i < n; i++) {
    if (pinned(i, n)) continue;
    const p = P[i];
    if (cnt[i]) for (let k = 0; k < 3; k++) p[k] += corr[i][k] / Math.max(1, cnt[i] * 0.6);
    const s = F.f(p) - (rad[i] + SI.wall) - 0.0003;
    if (s < 0) {
      const g = F.grad(p);
      const gl = Math.hypot(g[0], g[1], g[2]) || 1e-9;
      for (let k = 0; k < 3; k++) p[k] -= (g[k] / gl) * s;
    }
    cavClamp(p, cum[i] > FREE_ARC);
  }
}

/** Bend radius ≥ BEND at two scales: straighten around the centre of mass of each triple. */
function projectBend() {
  const n = P.length;
  for (const st of [1, 2]) {
    for (let i = st; i < n - st; i++) {
      const a = P[i - st], p = P[i], b = P[i + st];
      if (pinned(i, n)) {
        // junction with a pinned end: bend the free neighbour towards the straight continuation
        const fa = !pinned(i - st, n), fb = !pinned(i + st, n);
        if (fa === fb) continue;
        const [q, o] = fa ? [a, b] : [b, a];
        const u: V3 = [p[0] - o[0], p[1] - o[1], p[2] - o[2]], v: V3 = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        const lu = Math.hypot(...u), lv = Math.hypot(...v);
        const c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (lu * lv || 1e-12);
        if (c < Math.cos((lu + lv) / 2 / BEND)) for (let k = 0; k < 3; k++) q[k] += (2 * p[k] - o[k] - q[k]) * 0.2;
        continue;
      }
      const u: V3 = [p[0] - a[0], p[1] - a[1], p[2] - a[2]], v: V3 = [b[0] - p[0], b[1] - p[1], b[2] - p[2]];
      const lu = Math.hypot(...u), lv = Math.hypot(...v);
      const c = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (lu * lv || 1e-12);
      // turning angle over the mean segment length must stay below that of a circle of radius BEND
      if (c >= Math.cos((lu + lv) / 2 / BEND)) continue;
      const fa = !pinned(i - st, n), fb = !pinned(i + st, n);
      for (let k = 0; k < 3; k++) {
        const d = ((a[k] + b[k]) / 2 - p[k]) * 0.35;
        p[k] += d;
        if (fa) a[k] -= d / 2;
        if (fb) b[k] -= d / 2;
      }
    }
  }
}

/** Smallest circumradius of (p[i−2], p[i], p[i+2]) on the curve resampled at 3 mm. */
function minBend(pts: V3[]): number {
  const Q = resample(pts, 0.003);
  let m = Infinity;
  for (let i = 2; i < Q.length - 2; i++) {
    const a = Q[i - 2], b = Q[i], c = Q[i + 2];
    const ab = dist(a, b), bc = dist(b, c), ac = dist(a, c);
    const s = (ab + bc + ac) / 2;
    const area = Math.sqrt(Math.max(0, s * (s - ab) * (s - bc) * (s - ac)));
    m = Math.min(m, (ab * bc * ac) / (4 * area || 1e-12));
  }
  return m;
}

const cp: V3 = [0, 0, 0];
function step(grow: number, noise: number, jam = JAM) {
  let n = P.length;
  const cum = arcLengths(P);
  const L = cum[n - 1];
  const rad = cum.map((s) => siRadius(s / L));
  const disp: V3[] = P.map(() => [0, 0, 0]);
  // soft forces: bi-Laplacian fairing (smooths kinks without shrinking loops), push away from
  // obstacles, loop repulsion, smooth noise (coherent along ~NOISE_LEN of tube)
  const lap: V3[] = P.map((p, i) => (i === 0 || i === n - 1 ? [0, 0, 0] : [
    (P[i - 1][0] + P[i + 1][0]) / 2 - p[0], (P[i - 1][1] + P[i + 1][1]) / 2 - p[1], (P[i - 1][2] + P[i + 1][2]) / 2 - p[2]]));
  const nz: V3[] = [];
  if (noise) {
    const knots = Math.ceil(n / NOISE_PTS) + 2;
    const kv: V3[] = Array.from({ length: knots }, () => [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5]);
    const off = rnd() * NOISE_PTS;
    for (let i = 0; i < n; i++) {
      const t = (i + off) / NOISE_PTS, k0 = Math.floor(t), f = t - k0, w = f * f * (3 - 2 * f);
      nz.push([0, 1, 2].map((k) => (kv[k0][k] * (1 - w) + kv[k0 + 1][k] * w) * noise) as V3);
    }
  }
  for (let i = 0; i < n; i++) {
    if (pinned(i, n)) continue;
    const p = P[i];
    for (let k = 0; k < 3; k++) disp[i][k] += (lap[i][k] - (lap[i - 1][k] + lap[i + 1][k]) / 2) * FAIR;
    if (noise) for (let k = 0; k < 3; k++) disp[i][k] += nz[i][k];
    const v = F.f(p) - (rad[i] + SI.wall);
    if (v < OBS_BAND) {
      const g = F.grad(p);
      const gl = Math.hypot(g[0], g[1], g[2]) || 1e-9;
      for (let k = 0; k < 3; k++) disp[i][k] += (g[k] / gl) * (OBS_BAND - v) * 0.15;
    }
    // mesenteric order: a weak pull towards where this part of the tube belongs
    if (BIAS) {
      const t = ORDER_AT(cum[i] / L);
      const d = dist(t, p);
      if (d > LEASH) for (let k = 0; k < 3; k++) disp[i][k] += ((t[k] - p[k]) / d) * (d - LEASH) * BIAS;
    }
    // cavity bounds push gently too (the hard clamp alone would leave kinks)
    cavPush(p, cum[i] > FREE_ARC, CAV_BAND, cp);
    for (let k = 0; k < 3; k++) disp[i][k] += cp[k] * 0.15;
  }
  pairs(P, cum, rad, SOFT, (i, j, d, need) => {
    const s = need + SOFT;
    const f = ((s - d) / SOFT) * 0.0002;
    const pi = P[i], pj = P[j];
    for (let k = 0; k < 3; k++) { const u = ((pi[k] - pj[k]) / d) * f; disp[i][k] += u; disp[j][k] -= u; }
  });
  for (let i = 0; i < n; i++) {
    if (pinned(i, n)) continue;
    const m = Math.hypot(disp[i][0], disp[i][1], disp[i][2]);
    const s = m > 0.0006 ? 0.0006 / m : 1;
    for (let k = 0; k < 3; k++) P[i][k] += disp[i][k] * s;
  }
  // growth: every segment's rest length grows a little
  if (grow) for (let i = 0; i < rest.length; i++) if (!pinned(i, n) && !pinned(i + 1, n)) rest[i] *= 1 + grow * (0.5 + rnd());
  // hard projection (Gauss–Seidel): chain lengths, then clearance / separation / cavity, then bends
  for (let pass = 0; pass < 4; pass++) {
    // segment lengths (inextensible chain): the chain must buckle to take up its growing length
    for (let i = 0; i < n - 1; i++) {
      const a = P[i], b = P[i + 1];
      const fa = !pinned(i, n), fb = !pinned(i + 1, n);
      if (!fa && !fb) continue;
      const l = dist(a, b) || 1e-9;
      const e = (l - rest[i]) / l;
      const wa = fa && fb ? 0.5 : fa ? 1 : 0, wb = fa && fb ? 0.5 : fb ? 1 : 0;
      for (let k = 0; k < 3; k++) { const u = (b[k] - a[k]) * e; a[k] += u * wa; b[k] -= u * wb; }
    }
    projectHard();
    projectBend();
  }
  // finish with the bend pass: hard constraints carry margins (0.3 mm field, 0.4 mm separation)
  // that absorb the small straightening moves
  projectHard();
  projectBend();
  projectBend();
  // jammed segments stop growing: rest length never runs ahead of the actual length by > JAM
  for (let i = 0; i < n - 1; i++) rest[i] = Math.min(rest[i], dist(P[i], P[i + 1]) * jam);
  // re-sample: split long segments, merge short ones
  const Q: V3[] = [P[0]], R: number[] = [];
  for (let i = 1; i < n; i++) {
    const a = Q[Q.length - 1], b = P[i];
    const r = rest[i - 1];
    if (r < H * 0.5 && !pinned(i, n) && !pinned(i - 1, n) && i < n - NE - 1) { rest[i] += r; continue; }
    if (r > H * 1.5) {
      Q.push([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2]);
      R.push(r / 2, r / 2);
    } else R.push(r);
    Q.push(b);
  }
  P = Q;
  rest = R;
  n = P.length;
}

const t0 = performance.now();
let it = 0;
const c0 = check(P, false);
console.log(`SI r ${(SI.rJejunum * 1000).toFixed(2)} → ${(SI.rIleum * 1000).toFixed(2)} mm, gap ${(SI.gap * 1000).toFixed(2)} mm, wall ${(SI.wall * 1000).toFixed(1)} mm`);
console.log(`start: ${c0.L.toFixed(3)} m, ${P.length} pts, field ${(c0.field * 1000).toFixed(2)} mm, sep ${(c0.sep * 1000).toFixed(2)} mm, cavity ${(c0.cav * 1000).toFixed(2)} mm`);
let best: V3[] | null = c0.ok ? P.map((p) => [...p] as V3) : null;
let bestLen = best ? c0.L : 0;
let stall = 0, settled = 0;
const outFile = arg('out', 'out/digestive/si-best.json');
for (let cyc = 0; it < ITERS; cyc++) {
  let growing = lengthOf(P) < TARGET;
  for (let k = 0; k < CYCLE; k++, it++) {
    if (growing && k % 10 === 0 && lengthOf(P) >= TARGET) growing = false;
    step(growing ? GROW : 0, NOISE);
  }
  // settling: compression released (rest lengths follow the actual ones), kinks straighten out
  for (let k = 0; k < SETTLE; k++, it++) step(0, 0, 1.0);
  const c = check(P, false);
  // once the target is reached the latest valid (more relaxed) state wins
  if (c.ok && (c.L > bestLen + 1e-4 || (c.L >= TARGET && bestLen >= TARGET))) {
    best = P.map((p) => [...p] as V3); bestLen = c.L; stall = 0;
    writeFileSync(outFile, JSON.stringify(best));
  } else stall++;
  console.log(`it ${it}: L=${c.L.toFixed(3)} ok=${c.ok} best=${bestLen.toFixed(3)} pts=${P.length} field=${(c.field * 1000).toFixed(2)} sep=${(c.sep * 1000).toFixed(2)} cav=${(c.cav * 1000).toFixed(2)} bend=${(c.bend * 1000).toFixed(1)}  ${((performance.now() - t0) / 1000).toFixed(0)}s`);
  if (args.includes('--dump')) writeFileSync(outFile.replace(/\.json$/, '-cur.json'), JSON.stringify(P));
  if (stall > STALL || (c.L >= TARGET && c.ok && ++settled > RELAX)) break;
}
if (!best) { console.log('no valid state'); process.exit(1); }
writeFileSync(outFile, JSON.stringify(best));
const fin = check(best, true);
console.log(`best: ${bestLen.toFixed(3)} m — exact field margin ${(fin.field * 1000).toFixed(2)} mm, separation margin ${(fin.sep * 1000).toFixed(2)} mm, cavity ${(fin.cav * 1000).toFixed(2)} mm, bend radius ${(fin.bend * 1000).toFixed(1)} mm → ${fin.ok ? 'OK' : 'FAIL'}`);
if (args.includes('--write')) {
  if (!fin.ok) { console.log('not written: strict check failed'); process.exit(1); }
  const out = best.map((p) => p.map((v) => Math.round(v * 100000) / 100000));
  const file = new URL('../siPath.ts', import.meta.url);
  writeFileSync(file, `/**
 * Jejunum/ileum centreline (GENERATED by dev/growSI.ts — re-run it after changing the layout).
 * Length ≈ ${bestLen.toFixed(3)} m; loop separation margin ≥ ${(fin.sep * 1000).toFixed(1)} mm beyond the ${(SI.gap * 1000).toFixed(1)} mm lumen gap;
 * clearance margin ${(fin.field * 1000).toFixed(1)} mm.
 */
import type { V3 } from '../../../sdf/types';

export const SI_CENTRELINE: V3[] = ${JSON.stringify(out)};
`);
  console.log('wrote', file.pathname);
}
