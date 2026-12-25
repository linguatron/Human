/**
 * Generator of the lymphatic module geometry (dev tool, not part of the app bundle): fits the thoracic
 * duct, the lymph nodes, the thymus, the trunks and the superficial collectors of the limbs into the free
 * room of the anatomy built without the lymphatic and endocrine modules, and bakes ./placed.ts (and the
 * parathyroid glands into ../endocrine/placed.ts).
 *
 *   npx tsx src/anatomy/modules/lymphatic/gen.ts <stage>…      run stages, keep their results in GEN_DIR
 *   npx tsx src/anatomy/modules/lymphatic/gen.ts write          assemble placed.ts from the stage results
 *
 * Stages: duct · neck · axilla · thorax · abdomen · groin · knee · para (parathyroids) · tubes (needs
 * every other stage) · write. Stages other than duct/tubes/write are independent (run them in parallel).
 * GEN_DIR (default: <tmpdir>/lymph-gen) holds one JSON per stage.
 * Stage 'airway' (alone) refits only the nodes around the trachea and the bronchi in the baked placed.ts
 * (after the airway moved; see stageAirway). Stage 'collectors' (alone) gives the baked collectors of the limbs
 * their smooth ends and radii (sweepEnd).
 *
 * Rules (genlib.ts Room): every surface point of a node, the thymus, a trunk away from its attached ends
 * and the duct wall keeps ≥ CLEARANCE (1.5 mm) from the structures of other modules, the lumens and the
 * reserved corridors, and stays ≥ 1 mm under the inner surface of the skin. Exceptions: the duct pierces
 * the posterior diaphragm beside the aortic hiatus (no room between the aorta corridor and the crura)
 * and opens into the left venous angle; trunks join the duct and the venous angles; the superficial
 * collectors of the limbs lie on the superficial fascia, in the 1.8 mm between the skin shell and the
 * muscles (≥ 0.3 mm from both).
 */
import { writeFileSync, readFileSync, mkdirSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { V3 } from '../../../sdf/types';
import { evalD } from '../../../sdf/evalScalar';
import { compile } from '../../../sdf/compile';
import * as S from '../../../sdf/build';
import { frame } from '../../../sdf/math';
import { LIMBS, CLEARANCE } from '../../landmarks';
import { thyroidGland } from '../respiratory/trachea';
import {
  buildWorld, Room, worldWithout, bestIn, ellRoom, type World, type Ell, fitNode, ellObstacle, tubeObstacle, snake, resample, routeTube, ellSurface, ellDist,
  add, sub, mul, dot, cross, norm, dist, lerp, mx, r4, perpOf, spline, polyLength, len,
} from './genlib';
import type { PlacedNode, PlacedTube, PlacedEll } from './placed';
import { THYMUS_K } from './build';

const HERE = dirname(fileURLToPath(import.meta.url));
const GEN_DIR = process.env.GEN_DIR ?? join(tmpdir(), 'lymph-gen');
mkdirSync(GEN_DIR, { recursive: true });
const save = (stage: string, data: unknown) => writeFileSync(join(GEN_DIR, `${stage}.json`), JSON.stringify(data));
const load = <T>(stage: string): T | null => (existsSync(join(GEN_DIR, `${stage}.json`)) ? JSON.parse(readFileSync(join(GEN_DIR, `${stage}.json`), 'utf8')) as T : null);
const log = (...a: unknown[]) => console.log(...a);
const mm = (v: number) => (v * 1000).toFixed(2);

/**
 * Thoracic duct wall (build.ts DUCT_WALL): not thinner than the thinnest wall of the other lumens (the
 * eye, the inner ear: 1 mm), which sets the LOD's wall-thickening threshold for every layer.
 */
const WALL = 0.001;

interface DuctOut { duct: { pts: V3[]; r: number[]; l: string[] }; cisterna: { pts: V3[]; r: number[] }; valves: { c: V3; t: V3; u: V3; r: number }[] }
interface NodesOut { nodes: PlacedNode[]; ells?: PlacedEll[] }

let WORLD: World | null = null;
async function world(): Promise<World> {
  if (!WORLD) {
    const t0 = Date.now();
    WORLD = await buildWorld(['lymphatic', 'endocrine']);
    log(`world built in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
  }
  return WORLD;
}

// ───────────────────────────── thoracic duct ─────────────────────────────

/** Duct course (snake start); the diaphragm crossing (no room) and the entry into the vein stay fixed. */
const DUCT_VIA: V3[] = [
  [0.0, 1.118, -0.040], [0.001, 1.140, -0.043], [0.001, 1.160, -0.045], [0.0005, 1.178, -0.047], [0.0, 1.195, -0.048],
  [0.0, 1.24, -0.0475], [0.0, 1.30, -0.044], [0.0, 1.34, -0.040], [0.0, 1.37, -0.034], [0.004, 1.40, -0.029], [0.012, 1.425, -0.022],
  [0.022, 1.447, -0.012], [0.033, 1.458, -0.006], [0.044, 1.455, 0.000], [0.050, 1.443, 0.005], [0.051, 1.430, 0.009], [0.0475, 1.4205, 0.0135],
];
/** Lumen point inside the left venous angle (junction of the internal jugular and subclavian veins). */
const DUCT_END: V3 = [0.0465, 1.4185, 0.0150];
const DIAPHRAGM_Y: [number, number] = [1.163, 1.188];

async function stageDuct(): Promise<DuctOut> {
  const R = new Room(await world()).focus([-0.04, 1.05, -0.09, 0.08, 1.49, 0.05]);
  const via = [...DUCT_VIA, DUCT_END];
  const fixed = (i: number, P: V3[]) => (P[i][1] > DIAPHRAGM_Y[0] && P[i][1] < DIAPHRAGM_Y[1]) || dist(P[i], DUCT_END) < 0.009;
  let P = snake(R, via, 0.004, Number(process.env.ITERS ?? 30), 0.0004, 0.25, fixed);
  P = resample(spline(P, 3), 0.0025);
  // radius from the room (lumen + wall + CLEARANCE); fixed radius across the diaphragm and at the entry
  const raw = P.map((p) => {
    const nearEnd = dist(p, DUCT_END);
    if (nearEnd < 0.010) return 1.8e-3;
    if (p[1] > DIAPHRAGM_Y[0] - 0.003 && p[1] < DIAPHRAGM_Y[1] + 0.003) return 1.35e-3;
    return Math.max(1.1e-3, Math.min(p[1] > 1.40 ? 1.75e-3 : 1.6e-3, R.at(p) - CLEARANCE - WALL - 0.0001));
  });
  const r = raw.map((_, i) => Math.min(raw[i], (raw[Math.max(0, i - 1)] + raw[i] + raw[Math.min(raw.length - 1, i + 1)]) / 3));
  const l = P.map((p) => (p[1] > 1.45 || (p[0] > 0.028 && p[1] > 1.41) ? 'lym_duct_arch' : 'lym_thoracic_duct'));
  // report
  let worst = Infinity, wi = 0;
  P.forEach((p, i) => {
    if (dist(p, DUCT_END) < 0.010 || (p[1] > DIAPHRAGM_Y[0] - 0.003 && p[1] < DIAPHRAGM_Y[1] + 0.003)) return;
    const w = R.at(p) - r[i] - WALL;
    if (w < worst) { worst = w; wi = i; }
  });
  log(`duct: ${P.length} pts, ${(polyLength(P) * 100).toFixed(1)} cm, r ${mm(Math.min(...r))}–${mm(Math.max(...r))} mm, worst clearance ${mm(worst)} mm at ${P[wi].map(r4)} (${R.near(P[wi])})`);

  // cisterna chyli: spindle below the duct start, centred in the room in front of L1–L2
  const top = P[0];
  const cp: V3[] = [], cr: number[] = [];
  const ys = [1.070, 1.076, 1.083, 1.090, 1.097, 1.104, 1.111];
  const cap = [1.4e-3, 2.0e-3, 2.4e-3, 2.6e-3, 2.5e-3, 2.2e-3, 1.9e-3];
  ys.forEach((y, k) => {
    const seed: V3 = [lerp([0, 1.07, -0.036], top, (y - 1.07) / (top[1] - 1.07))[0], y, -0.037];
    const a = R.ascend(seed, 0.006, 40, (q) => [q[0], y, q[2]]);
    cp.push(a.p);
    cr.push(Math.max(1.2e-3, Math.min(cap[k], a.r - CLEARANCE - WALL - 0.0001)));
    log(`  cisterna y ${y}: ${a.p.map(r4)} room ${mm(a.r)} → r ${mm(cr[k])}`);
  });
  // smooth the cisterna centre line, end exactly at the duct start
  const cs = cp.map((p, i) => (i === 0 || i === cp.length - 1 ? p : mul(add(add(cp[i - 1], cp[i + 1]), mul(p, 2)), 0.25)));
  cs.push(top); cr.push(r[0]);

  // valves every ≈ 4 cm and the terminal valve
  const valves: DuctOut['valves'] = [];
  const L: number[] = [0];
  for (let i = 1; i < P.length; i++) L.push(L[i - 1] + dist(P[i], P[i - 1]));
  const total = L[L.length - 1];
  const at = (s: number) => { let i = 1; while (i < L.length - 1 && L[i] < s) i++; return i; };
  const marks = [0.075, 0.12, 0.165, 0.21, 0.255, 0.30, 0.345, total - 0.024, total - 0.0115];
  for (const s of marks) {
    const i = at(s);
    if (P[i][1] > DIAPHRAGM_Y[0] - 0.006 && P[i][1] < DIAPHRAGM_Y[1] + 0.006) continue;
    const t = norm(sub(P[Math.min(P.length - 1, i + 1)], P[Math.max(0, i - 1)]));
    // commissures across the body (cusps facing front and back)
    const u = perpOf(t, [0, 0, 1]);
    valves.push({ c: P[i], t, u, r: r[i] });
  }
  log(`valves: ${valves.length}`);
  return { duct: { pts: P, r, l }, cisterna: { pts: cs, r: cr }, valves };
}

// ───────────────────────────── lymph nodes ─────────────────────────────

/** A node to place: at a seed point, or (box) at the point of most room in a box. */
interface Seed { p: V3; want: V3; axis?: V3; move?: number; box?: [number, number, number, number, number, number] }
interface Group { l: string; seeds: Seed[] }

const S1 = (x: number, y: number, z: number, a: number, b = a * 0.7, c = a * 0.5, move = 0.008, axis?: V3): Seed => ({ p: [x, y, z], want: [a, b, c], move, axis });
/** Seed at the most room inside a box (x0,y0,z0,x1,y1,z1). */
const SB = (box: [number, number, number, number, number, number], a: number, axis?: V3): Seed => ({ p: [0, 0, 0], want: [a, a * 0.7, a * 0.5], move: 0.004, axis, box });

function fitGroup(R: Room, g: Group, out: PlacedNode[], gap = 0.0006): void {
  for (const s0 of g.seeds) {
    let s = s0;
    if (s.box) {
      const b = bestIn(R, s.box, 0.002, out.map((n) => n.c), 0.004);
      if (!b || b.r < s.want[2] + CLEARANCE) { log(`  ${g.l} box ${s.box.map(r4)}: best room ${b ? mm(b.r) : '-'} mm`); continue; }
      s = { ...s, p: b.p };
    }
    const f = fitNode(R, s.p, s.want, s.axis ?? [0, 1, 0], s.move ?? 0.008);
    if (!f) { log(`  ${g.l} seed ${s.p.map(r4)}: no room (${R.near(s.p)})`); continue; }
    const n: PlacedNode = { l: g.l, c: f.e.c, r: f.e.r, a: f.e.a, b: f.e.b };
    out.push(n);
    R.extra.push(ellObstacle(f.e, gap));
    log(`  ${g.l} ${f.e.c.map(r4)} ${f.e.r.map((v) => mm(v)).join('×')} mm (×${f.scale.toFixed(2)}, room ${mm(f.room)})`);
  }
}

/** Mirror a left-side group to the right (seeds only: the right side is fitted on its own). */
const mirrorSeeds = (g: Group): Group => ({ l: g.l, seeds: g.seeds.map((s) => ({
  ...s, p: mx(s.p), axis: s.axis ? mx(s.axis) : undefined,
  box: s.box ? [-s.box[3], s.box[1], s.box[2], -s.box[0], s.box[4], s.box[5]] as Seed['box'] : undefined,
})) });

const IJV_L: V3[] = [[0.031, 1.6, -0.018], [0.032, 1.595, -0.016], [0.036, 1.54, 0], [0.037, 1.46, 0.006], [0.038, 1.43, 0.009]];
function ijvAt(y: number): V3 {
  for (let i = 1; i < IJV_L.length; i++) if (y >= IJV_L[i][1]) { const a = IJV_L[i - 1], b = IJV_L[i]; return lerp(a, b, (a[1] - y) / (a[1] - b[1])); }
  return IJV_L[IJV_L.length - 1];
}

function neckGroups(): Group[] {
  const cerv: Seed[] = [];
  const ys = [1.585, 1.565, 1.548, 1.530, 1.512, 1.494, 1.476, 1.462];
  ys.forEach((y, i) => {
    const v = ijvAt(y);
    const side = i % 2 ? 0.009 : -0.008; // alternately in front of / behind the vein
    const big = y === 1.548 ? 1.6 : 1;   // jugulodigastric node
    cerv.push(S1(v[0] + 0.011, y, v[2] + side, 0.0042 * big, 0.0029 * big, 0.0021 * big, 0.008, [0, 1, 0]));
  });
  // lower deep cervical (supraclavicular) nodes above the subclavian vein
  cerv.push(S1(0.058, 1.452, 0.006, 0.0038, 0.0027, 0.002, 0.008, [1, 0, 0]));
  cerv.push(S1(0.070, 1.446, -0.004, 0.0034, 0.0024, 0.0018, 0.008, [1, 0, 0]));
  const subm: Seed[] = [SB([0.018, 1.512, 0.030, 0.048, 1.540, 0.070], 0.0035), SB([0.018, 1.512, 0.020, 0.050, 1.540, 0.070], 0.003), SB([0.018, 1.512, 0.020, 0.050, 1.540, 0.070], 0.0028)];
  const l: Group[] = [{ l: 'lym_nodes_cervical', seeds: cerv }, { l: 'lym_nodes_submandibular', seeds: subm }];
  return [...l, ...l.map(mirrorSeeds)];
}

function axillaGroups(side: 1 | -1): Group[] {
  const g: Group = { l: 'lym_nodes_axillary', seeds: [
    S1(0.124, 1.402, -0.003, 0.0045, 0.0032, 0.0023, 0.008, [1, 0.6, 0]), // apical
    S1(0.112, 1.388, 0.006, 0.0038, 0.0027, 0.002, 0.008, [1, 0.6, 0]),
    S1(0.146, 1.368, -0.008, 0.006, 0.0042, 0.003, 0.009),               // central
    S1(0.138, 1.356, 0.004, 0.0045, 0.0032, 0.0023, 0.009),
    S1(0.160, 1.362, -0.028, 0.0045, 0.0032, 0.0023, 0.009),             // lateral (humeral)
    S1(0.128, 1.338, 0.020, 0.0045, 0.0032, 0.0023, 0.009),              // pectoral
    S1(0.122, 1.318, 0.014, 0.0038, 0.0027, 0.002, 0.009),
    S1(0.128, 1.352, -0.040, 0.0045, 0.0032, 0.0023, 0.009),             // subscapular
    S1(0.118, 1.330, -0.032, 0.0038, 0.0027, 0.002, 0.009),
  ] };
  return [side === 1 ? g : mirrorSeeds(g)];
}

function thoraxGroups(): Group[] {
  return [
    // around the airway (AIRWAY: the carina at T4–T5, the main bronchi, the lobar divisions in the hila)
    { l: 'lym_nodes_tracheobronchial', seeds: [
      S1(0.001, 1.341, 0.002, 0.005, 0.0035, 0.0025, 0.006, [1, 0, 0]),         // inferior (subcarinal), under the carina
      S1(-0.013, 1.370, 0.027, 0.0042, 0.00294, 0.0021, 0.003),                // right superior, in front of the lower trachea
      S1(0.015, 1.359, 0.000, 0.0025, 0.00175, 0.00125, 0.002, [0, 1, 0]),    // left superior: tracheobronchial angle under the arch
      S1(-0.0180, 1.3813, 0.0246, 0.0035, 0.00245, 0.00175, 0.002),            // right paratracheal
    ] },
    { l: 'lym_nodes_bronchopulmonary', seeds: [
      // hilar: at the divisions of the main bronchi into the lobar bronchi
      // (right: the upper lobe bronchus / bronchus intermedius, then the middle / lower lobe bronchi;
      //  left: under the arching pulmonary artery at the upper / lower lobe bronchi, then the basal trunk)
      SB([-0.050, 1.324, -0.020, -0.026, 1.334, 0.012], 0.0035), SB([-0.050, 1.294, -0.024, -0.028, 1.324, 0.012], 0.0032),
      SB([0.034, 1.314, -0.018, 0.058, 1.340, 0.008], 0.0035), SB([0.038, 1.288, -0.016, 0.062, 1.316, 0.012], 0.0032),
    ] },
    { l: 'lym_nodes_mediastinal', seeds: [
      S1(-0.024, 1.378, 0.054, 0.0035, 0.0025, 0.0018, 0.008), // anterior, by the brachiocephalic veins
      S1(0.030, 1.384, 0.040, 0.0032),
      SB([-0.024, 1.220, -0.046, 0.024, 1.300, -0.014], 0.003),   // posterior, along the oesophagus
      SB([-0.024, 1.300, -0.046, 0.024, 1.370, -0.012], 0.003),
      SB([-0.024, 1.180, -0.046, 0.024, 1.240, -0.010], 0.0028),
    ] },
  ];
}

function abdomenGroups(): Group[] {
  return [
    { l: 'lym_nodes_lumbar', seeds: [
      S1(0.031, 1.070, -0.026, 0.0045), S1(0.031, 1.045, -0.024, 0.0045), S1(0.029, 1.020, -0.022, 0.004), // left lateral aortic
      S1(-0.008, 1.065, -0.010, 0.004), S1(-0.007, 1.035, -0.008, 0.0045),                                // aortocaval
      S1(-0.042, 1.060, -0.024, 0.004), S1(-0.042, 1.025, -0.022, 0.004),                                 // right (by the vena cava)
      S1(0.010, 1.018, 0.002, 0.0035),                                                                    // preaortic
    ] },
    { l: 'lym_nodes_mesenteric', seeds: [
      S1(0.004, 1.082, 0.006, 0.0045, 0.0032, 0.0023, 0.009), // central, at the root of the superior mesenteric artery
      S1(0.020, 1.064, 0.022, 0.004), S1(0.004, 1.048, 0.026, 0.004), S1(-0.012, 1.032, 0.022, 0.004),
      S1(-0.028, 1.014, 0.020, 0.0035), S1(-0.044, 0.998, 0.015, 0.0035), S1(0.026, 1.040, 0.034, 0.0035),
      S1(0.006, 1.024, 0.040, 0.0035), S1(-0.016, 1.004, 0.040, 0.0035), S1(0.030, 1.012, 0.040, 0.003),
    ] },
    { l: 'lym_nodes_iliac', seeds: [
      S1(0.030, 0.986, -0.006, 0.004), S1(0.047, 0.954, -0.013, 0.004), S1(0.052, 0.934, -0.003, 0.0038), S1(0.028, 0.950, -0.040, 0.0035),
      S1(-0.024, 0.992, 0.006, 0.004), S1(-0.054, 0.955, 0.007, 0.004), S1(-0.060, 0.934, 0.016, 0.0038), S1(-0.046, 0.946, -0.020, 0.0035),
    ] },
  ];
}

function groinGroups(): Group[] {
  const g: Group = { l: 'lym_nodes_inguinal', seeds: [
    S1(0.040, 0.862, 0.068, 0.0045, 0.0032, 0.0022, 0.009, [1, 0.4, 0]), S1(0.070, 0.866, 0.070, 0.0045, 0.0032, 0.0022, 0.009, [1, 0.4, 0]),
    S1(0.096, 0.876, 0.068, 0.004, 0.0028, 0.002, 0.009, [1, 0.4, 0]),                                           // horizontal (superficial)
    S1(0.062, 0.836, 0.064, 0.0045), S1(0.058, 0.814, 0.060, 0.004),                                             // vertical (superficial)
    S1(0.053, 0.824, 0.041, 0.0055, 0.0038, 0.0027, 0.009), S1(0.055, 0.802, 0.042, 0.0045),                      // deep
  ] };
  return [g, mirrorSeeds(g)];
}

function kneeGroups(): Group[] {
  const g: Group = { l: 'lym_nodes_popliteal', seeds: [
    S1(0.100, 0.505, -0.040, 0.0035, 0.0025, 0.0018, 0.010), S1(0.094, 0.530, -0.036, 0.0032), S1(0.106, 0.478, -0.042, 0.003),
  ] };
  const c: Group = { l: 'lym_nodes_cubital', seeds: [S1(0.238, 1.165, -0.030, 0.0032, 0.0024, 0.0017, 0.010), S1(0.232, 1.185, -0.028, 0.0028)] };
  return [g, mirrorSeeds(g), c, mirrorSeeds(c)];
}

const REGIONS: Record<string, { box: [number, number, number, number, number, number]; groups: () => Group[] }> = {
  neck: { box: [-0.10, 1.40, -0.07, 0.10, 1.62, 0.09], groups: neckGroups },
  axillaL: { box: [0.07, 1.27, -0.09, 0.22, 1.47, 0.07], groups: () => axillaGroups(1) },
  axillaR: { box: [-0.22, 1.27, -0.09, -0.07, 1.47, 0.07], groups: () => axillaGroups(-1) },
  abdomen: { box: [-0.10, 0.90, -0.08, 0.10, 1.13, 0.09], groups: abdomenGroups },
  groin: { box: [-0.15, 0.76, -0.02, 0.15, 0.93, 0.12], groups: groinGroups },
  knee: { box: [-0.30, 0.42, -0.10, 0.30, 1.25, 0.06], groups: kneeGroups },
};

/** The duct (lumen + wall) as an obstacle for the nodes and the thymus. */
function ductObstacle(d: DuctOut | null, gap: number) {
  if (!d) return null;
  return tubeObstacle([...d.cisterna.pts, ...d.duct.pts], [...d.cisterna.r, ...d.duct.r].map((r) => r + WALL), gap);
}

async function stageNodes(region: string): Promise<NodesOut> {
  const reg = REGIONS[region];
  const R = new Room(await world()).focus(reg.box);
  const duct = ductObstacle(load<DuctOut>('duct'), 0.001);
  if (duct) R.extra.push(duct);
  const nodes: PlacedNode[] = [];
  for (const g of reg.groups()) fitGroup(R, g, nodes);
  log(`${region}: ${nodes.length} nodes, ${R.evals} evaluations`);
  return { nodes };
}

// ───────────────────────────── thymus + thoracic nodes ─────────────────────────────

async function stageThorax(): Promise<NodesOut> {
  const R = new Room(await world()).focus([-0.08, 1.24, -0.08, 0.08, 1.46, 0.10]);
  const duct = ductObstacle(load<DuctOut>('duct'), 0.001);
  if (duct) R.extra.push(duct);
  // the thymus (stage 'thymus') is an obstacle for the mediastinal nodes
  const pending: Ell[] = load<{ ells: PlacedEll[] }>('thymus')?.ells ?? [];
  const ells: PlacedEll[] = [];
  // the lobes are obstacles for the mediastinal nodes
  for (const e of pending) R.extra.push(ellObstacle(e, 0.0012));
  const nodes: PlacedNode[] = [];
  for (const g of thoraxGroups()) fitGroup(R, g, nodes);
  log(`thorax: ${nodes.length} nodes, thymus ${ells.length} parts, ${R.evals} evaluations`);
  return { nodes, ells };
}

// ───────────────────────────── thymus ─────────────────────────────

/**
 * Thymus: two lobes, each a smooth union (k THYMUS_K) of flattened ellipsoids along its centre line in the
 * room behind the manubrium, in front of the trachea, the brachiocephalic veins and the arch; a part
 * thins (down to 1/3) before it shrinks and is left out below half its size. The adult gland is small:
 * the lobes end where the slab behind the sternum gets too thin.
 */
async function stageThymus(): Promise<{ ells: PlacedEll[] }> {
  const R = new Room(await world()).focus([-0.06, 1.30, -0.02, 0.06, 1.47, 0.10]);
  for (const n of load<NodesOut>('thorax')?.nodes ?? []) R.extra.push(ellObstacle(n, 0.0012));
  // centre lines: the upper poles in front of the trachea up to the level of the lower poles of the
  // thyroid lobes (below its isthmus), the lower parts spreading laterally in the slab between the
  // sternum and the brachiocephalic veins / arch (wider away from the midline)
  const lobes: V3[][] = [
    [[-0.0085, 1.4320, 0.0470], [-0.0120, 1.4180, 0.0500], [-0.0180, 1.4050, 0.0570], [-0.0220, 1.3920, 0.0600], [-0.0240, 1.3780, 0.0620], [-0.0240, 1.3640, 0.0640]],
    [[0.0090, 1.4340, 0.0470], [0.0130, 1.4200, 0.0500], [0.0190, 1.4060, 0.0570], [0.0240, 1.3920, 0.0600], [0.0270, 1.3780, 0.0620], [0.0270, 1.3640, 0.0640], [0.0250, 1.3500, 0.0660]],
  ];
  const ells: PlacedEll[] = [];
  const margin = CLEARANCE + 0.375 * THYMUS_K;
  for (const lobe0 of lobes) {
    // parts every ≈ 6 mm along the line: they overlap into one plate
    const lobe = resample(spline(lobe0, 4), 0.006);
    let prev: Ell | null = null;
    for (let i = 0; i < lobe.length; i++) {
      const p = lobe[i];
      const along = norm(sub(lobe[Math.min(lobe.length - 1, i + 1)], lobe[Math.max(0, i - 1)]));
      // the lower parts (in front of the brachiocephalic vein and the arch) are thin plates
      const low = p[1] < 1.415;
      const w = i === 0 ? 0.8 : 1;
      const f = fitNode(R, p, low ? [0.0070, 0.0075, 0.0024] : [0.0075 * w, 0.0080 * w, 0.0030], along, low ? 0.005 : 0.003, margin, low ? 0.35 : 0.5, true);
      if (!f) { log(`  thymus ${p.map(r4)}: no room (${R.near(p)})`); prev = null; continue; }
      // a bridge from the previous part: an elongated ellipsoid along the joining segment, flat front to
      // back like the lobe (where a lobe squeezes between the sternum and a vein); its thin middle swells
      // little in the smooth union, so it keeps CLEARANCE + 0.5 mm (checked on the final surface: 'thymuschk')
      if (prev && dist(prev.c, f.e.c) > 0.6 * (Math.min(prev.r[0], prev.r[1]) + Math.min(f.e.r[0], f.e.r[1]))) {
        const d = dist(prev.c, f.e.c);
        const ax = norm(sub(f.e.c, prev.c));
        let ok = false;
        for (const [ap, lat] of [[0.0020, 0.0025], [0.0016, 0.0022], [0.0012, 0.0020], [0.0009, 0.0018]]) {
          const br: Ell = { c: lerp(prev.c, f.e.c, 0.5), r: [d / 2, ap, lat], a: ax, b: perpOf(ax, [0, 0, 1]) };
          if (ellRoom(R, br) >= (ap < 0.0016 ? CLEARANCE + 0.0005 : margin)) { ells.push({ c: br.c, r: br.r, a: br.a, b: br.b }); ok = true; break; }
        }
        if (!ok) log(`  thymus: no bridge ${prev.c.map(r4)} → ${f.e.c.map(r4)}`);
      }
      ells.push({ c: f.e.c, r: f.e.r, a: f.e.a, b: f.e.b });
      prev = f.e;
      log(`  thymus ${f.e.c.map(r4)} ${f.e.r.map((v) => mm(v)).join('×')} (×${f.scale.toFixed(2)}, room ${mm(f.room)})`);
    }
  }
  // the final surface (the smooth union swells between the parts): clearance from the other modules
  const node = compile(S.smooth(THYMUS_K, ...ells.map((e) => S.ellipsoid(e.c, e.r, { m: frame(e.a, e.b, cross(e.a, e.b)) }))), { tissue: () => 0, label: () => 0 });
  const h = 0.0002;
  let worst = Infinity, wp: V3 = [0, 0, 0];
  for (const e of ells) for (let q of ellSurface(e, 16, 10)) {
    for (let it = 0; it < 4; it++) {
      const d = evalD(node, q[0], q[1], q[2]);
      const g = norm([evalD(node, q[0] + h, q[1], q[2]) - evalD(node, q[0] - h, q[1], q[2]), evalD(node, q[0], q[1] + h, q[2]) - evalD(node, q[0], q[1] - h, q[2]), evalD(node, q[0], q[1], q[2] + h) - evalD(node, q[0], q[1], q[2] - h)]);
      q = sub(q, mul(g, d));
    }
    if (evalD(node, q[0], q[1], q[2]) > 0.0001) continue;
    const c = R.at(q, { noExtra: true });
    if (c < worst) { worst = c; wp = q; }
  }
  log(`thymus surface: worst clearance ${mm(worst)} mm at ${wp.map(r4)} (${R.near(wp)})`);
  return { ells };
}

// ───────────────────────────── parathyroids (endocrine) ─────────────────────────────

async function stagePara(): Promise<{ glands: PlacedEll[] }> {
  const W = await world();
  // the room left by everything but the thyroid itself (the glands lie on its capsule)
  const R = new Room(worldWithout(W, ['resp_thyroid_gland'])).focus([-0.06, 1.40, -0.04, 0.06, 1.50, 0.07]);
  const thy = compile(thyroidGland(), { tissue: () => 0, label: () => 0 });
  const tg = (p: V3): V3 => {
    const h = 1e-4;
    return norm([0, 1, 2].map((k) => { const a = [...p] as V3, b = [...p] as V3; a[k] += h; b[k] -= h; return evalD(thy, ...a) - evalD(thy, ...b); }) as V3);
  };
  const glands: PlacedEll[] = [];
  for (const s of [1, -1]) {
    // superior: back of the lobe at the junction of its upper and middle thirds; inferior: near the lower pole
    for (const [p0, name] of [[[s * 0.0168, 1.4605, 0.0215], 'sup'], [[s * 0.0160, 1.4405, 0.0225], 'inf']] as [V3, string][]) {
      let best: { e: Ell; w: number } | null = null;
      // slide along the back of the lobe (±3 mm) for the most room
      for (const dy of [0, 0.0015, -0.0015, 0.003, -0.003]) for (const dx of [0, 0.0015 * s, -0.0015 * s]) {
        let p: V3 = [p0[0] + dx, p0[1] + dy, p0[2]];
        for (let k = 0; k < 6; k++) { const d = evalD(thy, ...p); p = sub(p, mul(tg(p), d)); }
        const n = tg(p);
        for (let sc = 1; sc >= 0.55; sc -= 0.15) {
          const r: V3 = [0.0028 * sc, 0.0019 * sc, 0.0011 * sc];
          const c = add(p, mul(n, r[2] - 0.0004)); // ≈ 0.4 mm into the capsule
          const a = norm(sub([0, 1, 0], mul(n, n[1])));
          const e: Ell = { c, r, a, b: cross(n, a) };
          let w = Infinity;
          for (const q of ellSurface(e)) w = Math.min(w, R.at(q));
          const score = w + sc * 0.002; // prefer the larger gland when both fit
          if (w >= CLEARANCE && (!best || score > best.w + (best.e.r[0] / 0.0028) * 0.002)) best = { e, w };
          if (w >= CLEARANCE) break;
        }
      }
      if (best) {
        glands.push({ c: best.e.c, r: best.e.r, a: best.e.a, b: best.e.b });
        log(`  parathyroid ${s > 0 ? 'L' : 'R'} ${name}: ${best.e.c.map(r4)} ${best.e.r.map((v) => mm(v)).join('×')} room ${mm(best.w)} (${R.near(best.e.c)})`);
      } else log(`  parathyroid ${s > 0 ? 'L' : 'R'} ${name}: no room`);
    }
  }
  return { glands };
}

// ───────────────────────────── trunks, chains, collectors ─────────────────────────────

function nodesOf(all: PlacedNode[], l: string, pred: (n: PlacedNode) => boolean = () => true): PlacedNode[] {
  return all.filter((n) => n.l === l && pred(n));
}
/** Point on a node's surface towards `to`. */
function nodeExit(n: PlacedNode, to: V3): V3 {
  const d = norm(sub(to, n.c));
  const cc = cross(n.a, n.b);
  const k = Math.hypot(dot(d, n.a) / n.r[0], dot(d, n.b) / n.r[1], dot(d, cc) / n.r[2]);
  return add(n.c, mul(d, 0.85 / k));
}
/** Nearest point of the duct centre line (with its radius) to `p`, above `minY`. */
function ductNear(d: DuctOut, p: V3, minY = -Infinity): { p: V3; r: number; i: number } {
  let best = Infinity, bi = 0;
  d.duct.pts.forEach((q, i) => { if (q[1] >= minY) { const x = dist(q, p); if (x < best) { best = x; bi = i; } } });
  return { p: d.duct.pts[bi], r: d.duct.r[bi], i: bi };
}
/** A point on the outer surface of the duct wall facing `from`. */
function ductPort(d: DuctOut, from: V3, minY = -Infinity): V3 {
  const q = ductNear(d, from, minY);
  return add(q.p, mul(norm(sub(from, q.p)), q.r + WALL * 0.6));
}

/** Chain the nodes of a group: each node to its nearest already-linked neighbour (a spanning tree). */
function chainLinks(nodes: PlacedNode[], maxLen: number): [PlacedNode, PlacedNode][] {
  if (nodes.length < 2) return [];
  const inTree = [nodes[0]];
  const rest = nodes.slice(1);
  const out: [PlacedNode, PlacedNode][] = [];
  while (rest.length) {
    let bi = -1, bj = -1, bd = Infinity;
    rest.forEach((n, i) => inTree.forEach((m, j) => { const x = dist(n.c, m.c); if (x < bd) { bd = x; bi = i; bj = j; } }));
    const n = rest.splice(bi, 1)[0];
    if (bd <= maxLen) out.push([inTree[bj], n]);
    inTree.push(n);
  }
  return out;
}

/** Depth-following polyline on the limb: `guide` points projected to `depth` under the hull surface. */
function subcutaneous(W: World, guide: V3[], depth: number, step = 0.004): V3[] {
  const hull = W.hull!;
  const h = 1e-4;
  const grad = (p: V3): V3 => norm([0, 1, 2].map((k) => { const a = [...p] as V3, b = [...p] as V3; a[k] += h; b[k] -= h; return evalD(hull, ...a) - evalD(hull, ...b); }) as V3);
  const P = resample(spline(guide, 6), step);
  return P.map((p0) => {
    let p = p0;
    for (let k = 0; k < 8; k++) { const d = evalD(hull, ...p) + depth; p = sub(p, mul(grad(p), d)); }
    return p;
  });
}

async function stageTubes(): Promise<{ tubes: PlacedTube[] }> {
  const W = await world();
  const duct = load<DuctOut>('duct');
  if (!duct) throw new Error('run the duct stage first');
  const all: PlacedNode[] = [];
  for (const s of ['neck', 'axillaL', 'axillaR', 'thorax', 'abdomen', 'groin', 'knee']) all.push(...(load<NodesOut>(s)?.nodes ?? []));
  const thymus = load<{ ells: PlacedEll[] }>('thymus')?.ells ?? [];
  const R = new Room(W).focus([-0.20, 0.75, -0.12, 0.20, 1.62, 0.12]);
  // every node, the thymus and the duct are obstacles (the tubes attach to them only at their ends)
  for (const n of all) R.extra.push(ellObstacle(n, 0.0003));
  for (const e of thymus) R.extra.push(ellObstacle(e, 0.0006));
  R.extra.push(ductObstacle(duct, 0.0003)!);
  const tubes: PlacedTube[] = [];
  const add1 = (l: string, via: V3[], rMax: number, o: { attachA?: number; attachB?: number; carve?: boolean; rMin?: number; iters?: number } = {}) => {
    const t = routeTube(R, via, rMax, o.rMin ?? 0.00045, { attachA: o.attachA ?? 0.003, attachB: o.attachB ?? 0.003, iters: o.iters ?? 30 });
    if (t.worst < CLEARANCE * 0.85) { log(`  ✗ ${l}: worst ${mm(t.worst)} mm at ${t.at >= 0 ? t.pts[t.at].map(r4) : '-'} (${t.at >= 0 ? R.near(t.pts[t.at]) : ''}) — dropped`); return false; }
    tubes.push({ l, pts: t.pts, r: t.r, ...(o.carve ? { carve: true } : {}) });
    log(`  ${l}: ${(polyLength(t.pts) * 1000).toFixed(0)} mm, r ${mm(Math.min(...t.r))}–${mm(Math.max(...t.r))}, worst ${mm(t.worst)} mm`);
    return true;
  };
  const lowest = (ns: PlacedNode[]) => ns.reduce((a, b) => (b.c[1] < a.c[1] ? b : a));
  const highest = (ns: PlacedNode[]) => ns.reduce((a, b) => (b.c[1] > a.c[1] ? b : a));
  const side = (s: 1 | -1) => (n: PlacedNode) => n.c[0] * s > 0;

  // right lymphatic duct: behind and above the right venous angle, into the vein
  const rdA: V3 = [-0.050, 1.440, 0.000], rdB: V3 = [-0.0425, 1.4185, 0.0140];
  add1('lym_right_duct', [rdA, lerp(rdA, rdB, 0.5), rdB], 0.0011, { attachB: 0.007, carve: true });
  for (const s of [1, -1] as const) {
    const cerv = nodesOf(all, 'lym_nodes_cervical', side(s)).filter((n) => n.c[1] > 1.46 || Math.abs(n.c[0]) < 0.05);
    const ax = nodesOf(all, 'lym_nodes_axillary', side(s));
    const tb = nodesOf(all, 'lym_nodes_tracheobronchial', side(s));
    const target = (from: V3) => (s === 1 ? ductPort(duct, from, 1.425) : rdA);
    // (trunks joining the duct are carved by its lumen: their ends open into it)
    if (cerv.length) { const n = lowest(cerv); const t = target(n.c); add1('lym_jugular_trunk', [nodeExit(n, t), t], 0.0008, { attachB: 0.004, carve: s === 1 }); }
    if (ax.length) {
      // below the subclavian vein (between the clavicle and the cupola), into its lower wall beside the angle
      const n = highest(ax);
      const f = (p: V3): V3 => [p[0] * s, p[1], p[2]];
      const t = f([0.0625, 1.4135, 0.0195]);
      add1('lym_subclavian_trunk', [nodeExit(n, f([0.105, 1.418, 0.012])), f([0.105, 1.418, 0.012]), f([0.080, 1.410, 0.020]), t], 0.0008, { attachB: 0.0075, carve: true, iters: 40 });
    }
    if (tb.length && s === -1) {
      // right: up along the trachea and behind the internal jugular vein to the right duct (the left
      // trunk would have to cross the arch of the aorta, whose corridor leaves no room: its nodes drain
      // through the chain to the subcarinal node)
      const n = highest(tb);
      const via: V3[] = [[-0.022, 1.398, 0.014], [-0.030, 1.425, -0.004]];
      add1('lym_bronchomediastinal_trunk', [nodeExit(n, via[0]), ...via, rdA], 0.0008, { attachB: 0.004, iters: 40 });
    }
  }
  // lumbar trunks: the right one from the lowest right lumbar node up to the cisterna; the left one
  // under the aortic bifurcation (behind the aorta the corridor leaves no room) into the right one
  let rightLumbar: V3[] = [];
  for (const s of [-1, 1] as const) {
    const lum = nodesOf(all, 'lym_nodes_lumbar', (n) => (s === 1 ? n.c[0] > 0.015 : n.c[0] < -0.02));
    if (!lum.length) continue;
    const n = lowest(lum);
    if (s === -1) {
      const cb = duct.cisterna.pts[1];
      const port = add(cb, mul(norm(sub(n.c, cb)), duct.cisterna.r[1] + WALL * 0.6));
      if (add1('lym_lumbar_trunk', [nodeExit(n, port), port], 0.0009, { attachB: 0.004, carve: true })) rightLumbar = tubes[tubes.length - 1].pts;
    } else if (rightLumbar.length) {
      const via: V3[] = [[0.024, 0.995, -0.036], [0.008, 0.980, -0.036], [-0.008, 0.986, -0.036]];
      // joins the right trunk behind the vena cava's left edge, right of the aorta
      const tgt: V3 = [-0.008, 1.062, -0.035];
      const join = rightLumbar.reduce((a, b) => (dist(b, tgt) < dist(a, tgt) ? b : a), rightLumbar[rightLumbar.length - 1]);
      add1('lym_lumbar_trunk', [nodeExit(n, via[0]), ...via, join], 0.0008, { attachB: 0.003, iters: 40 });
    }
  }
  // intestinal trunk: from the central mesenteric node to the cisterna (around the right of the aorta)
  const mes = nodesOf(all, 'lym_nodes_mesenteric');
  if (mes.length) {
    const n = highest(mes);
    const cm = duct.cisterna.pts[3];
    const port = add(cm, mul(norm(sub([-0.010, cm[1], -0.025], cm)), duct.cisterna.r[3] + WALL * 0.6));
    add1('lym_intestinal_trunk', [nodeExit(n, [-0.008, 1.09, -0.012]), [-0.008, 1.09, -0.012], port], 0.0009, { attachB: 0.004, iters: 40, carve: true });
  }
  // chains inside the groups
  const groups = [...new Set(all.map((n) => n.l))];
  for (const l of groups) {
    for (const s of [1, -1]) {
      const ns = all.filter((n) => n.l === l && (l === 'lym_nodes_mesenteric' || l === 'lym_nodes_tracheobronchial' ? s === 1 : n.c[0] * s > 0));
      for (const [a, b] of chainLinks(ns, 0.035)) add1('lym_efferent', [nodeExit(a, b.c), nodeExit(b, a.c)], 0.0006, { attachA: 0.0015, attachB: 0.0015, rMin: 0.0004, iters: 25 });
    }
  }
  // superficial collectors of the limbs (on the fascia: their own rule, see the file comment)
  for (const s of [1, -1] as const) {
    const f = (p: V3): V3 => (s === 1 ? p : mx(p));
    const ax = nodesOf(all, 'lym_nodes_axillary', side(s));
    const ing = nodesOf(all, 'lym_nodes_inguinal', side(s));
    const el = LIMBS.elbow, sh = LIMBS.shoulder, wr = LIMBS.wrist;
    const arms: V3[][] = [
      // along the cephalic vein: radial side of the forearm, lateral to the biceps, deltopectoral groove
      [add(wr, [0.000, 0.010, 0.020]), add(lerp(wr, el, 0.5), [0.004, 0, 0.026]), add(el, [0.004, 0.010, 0.030]), add(lerp(el, sh, 0.45), [0.012, 0, 0.034]), add(lerp(el, sh, 0.8), [-0.004, 0, 0.040])],
      // along the basilic vein: ulnar side of the forearm, medial elbow, medial bicipital groove
      [add(wr, [-0.012, 0.010, -0.010]), add(lerp(wr, el, 0.5), [-0.020, 0, -0.006]), add(el, [-0.026, 0.020, 0.000]), add(lerp(el, sh, 0.4), [-0.030, 0, 0.000]), add(lerp(el, sh, 0.72), [-0.034, 0, -0.006])],
    ];
    const legs: V3[][] = [
      // along the great saphenous vein: in front of the medial malleolus, medial leg, behind the medial condyle, medial thigh
      [add(LIMBS.ankle, [-0.024, 0.020, 0.028]), add(lerp(LIMBS.ankle, LIMBS.knee, 0.5), [-0.034, 0, 0.004]), add(LIMBS.knee, [-0.040, 0.010, -0.012]), add(lerp(LIMBS.knee, LIMBS.hip, 0.5), [-0.044, 0, 0.012]), add(lerp(LIMBS.knee, LIMBS.hip, 0.85), [-0.030, 0, 0.050])],
      // a parallel collector on the front of the leg and thigh
      [add(LIMBS.ankle, [-0.008, 0.030, 0.034]), add(lerp(LIMBS.ankle, LIMBS.knee, 0.5), [-0.016, 0, 0.034]), add(LIMBS.knee, [-0.020, 0.0, 0.036]), add(lerp(LIMBS.knee, LIMBS.hip, 0.5), [-0.022, 0, 0.060]), add(lerp(LIMBS.knee, LIMBS.hip, 0.88), [-0.010, 0, 0.068])],
    ];
    const collect = (guide: V3[], ends: PlacedNode[], kind: string) => {
      // centre 4.6 mm under the skin surface: the 0.7 mm vessel reaches 0.1 mm into the 4 mm skin shell
      // (unseen from outside) and stays ≥ 0.5 mm above the muscles (5.8 mm deep)
      const P = subcutaneous(W, guide.map(f), 0.0046);
      if (!ends.length) return;
      const last = P[P.length - 1];
      const n = ends.reduce((a, b) => (dist(b.c, last) < dist(a.c, last) ? b : a));
      // the end: from the fascia down to the node through the room
      const t = routeTube(R, [last, nodeExit(n, last)], 0.0007, 0.0005, { attachA: 0.004, attachB: 0.0015, iters: 20 });
      const pts = sweepEnd(R, [...P.slice(0, -1), ...t.pts], n);
      tubes.push({ l: 'lym_superficial_vessels', pts, r: collectorRadii(pts) });
      log(`  collector ${kind} ${s > 0 ? 'L' : 'R'}: ${(polyLength(pts) * 100).toFixed(0)} cm, deep end worst ${mm(t.worst)} mm`);
    };
    for (const g of arms) collect(g, ax, 'arm');
    for (const g of legs) collect(g, ing, 'leg');
  }
  log(`tubes: ${tubes.length}, ${R.evals} evaluations`);
  return { tubes };
}

/** Radii of a collector: it gathers from a point at the wrist or the ankle and widens up the limb. */
function collectorRadii(pts: V3[]): number[] {
  let s = 0;
  return pts.map((p, i) => {
    if (i) s += dist(p, pts[i - 1]);
    return 0.0002 + 0.0003 * Math.min(1, s / 0.04) + 0.0002 * Math.min(1, s / 0.3);
  });
}

/** Largest turn of a polyline (rad per m, over ±`k` of its steps). */
function sharpest(P: V3[], k = 2): number {
  let m = 0;
  for (let i = k; i < P.length - k; i++) {
    const a = sub(P[i], P[i - k]), b = sub(P[i + k], P[i]);
    m = Math.max(m, (2 * Math.acos(Math.min(1, dot(norm(a), norm(b))))) / (len(a) + len(b)));
  }
  return m;
}

/** The point under p at the depth of the collectors (centre 4.6 mm under the skin). */
function onFascia(p: V3): V3 {
  const H = WORLD!.hull!, h = 0.0005;
  const d = (q: V3) => evalD(H, q[0], q[1], q[2]);
  for (let i = 0; i < 4; i++) {
    const g = [0, 1, 2].map((k) => {
      const a = [...p] as V3, b = [...p] as V3;
      a[k] += h; b[k] -= h;
      return (d(a) - d(b)) / (2 * h);
    }) as V3;
    p = sub(p, mul(g, (d(p) + 0.0046) / Math.max(0.2, dot(g, g))));
  }
  return p;
}

const bezier = (a: V3, m: V3, c: V3, b: V3): V3[] => Array.from({ length: 41 }, (_, j) => {
  const t = j / 40, u = 1 - t;
  return add(add(mul(a, u * u * u), mul(m, 3 * u * u * t)), add(mul(c, 3 * u * t * t), mul(b, t * t * t)));
});

/**
 * The last centimetres of a collector: it leaves the fascia and dives to its node in one wide bend (it used to go
 * on to the last guide point and turn there at a right angle). First a curve from 5–14 cm before the end straight
 * to the node; where muscles stand in the way (the upper arm), the old way in, with the turn made before it, on
 * the fascia. Both relaxed through the room; the first one bent wider than 25 mm wins, otherwise the widest.
 */
function sweepEnd(R: Room, P: V3[], n: PlacedNode): V3[] {
  const own = (p: V3) => ellDist(n, p) < 0.003;
  let best: { pts: V3[]; k: number; worst: number } | null = null;
  /** From P[i] on: `flat` (on the fascia), then `line`; the line up to P[i] stays. */
  const attempt = (i: number, flat: V3[], line: V3[]): void => {
    const start = resample(P.slice(i - 6, i + 1), 0.003), f = flat.length ? resample(flat, 0.003).slice(1) : [];
    let Q = [...start, ...f, ...resample(line, 0.003).slice(1)];
    for (let it = 0; it < 60; it++) {
      const N = Q.map((p) => [...p] as V3);
      for (let j = start.length; j < Q.length - 1; j++) {
        // (a thin plate: the bend spreads out)
        for (let k = 0; k < 3; k++) {
          if (j === Q.length - 2) N[j][k] += 0.4 * ((Q[j - 1][k] + Q[j + 1][k]) / 2 - Q[j][k]);
          else N[j][k] -= 0.12 * (Q[j - 2][k] - 4 * Q[j - 1][k] + 6 * Q[j][k] - 4 * Q[j + 1][k] + Q[j + 2][k]);
        }
        if (j < start.length + f.length - 2) { N[j] = onFascia(N[j]); continue; }
        const d = own(Q[j]) ? 1 : R.at(Q[j]) - 0.0009;
        if (d < 0) { const g = R.grad(Q[j]); N[j] = add(N[j], mul(g, Math.min(0.0008, -d) / Math.max(0.3, len(g)))); }
      }
      Q = N;
    }
    const worst = Math.min(...resample(Q, 0.001).filter((p) => !own(p)).map((p) => R.at(p) - 0.0007));
    Q = resample(Q, 0.002);
    const k = sharpest(Q);
    // (on the fascia the centre has 0.6 mm to the skin shell: collect)
    if (worst >= -0.0002 && (!best || k < best.k)) best = { pts: [...P.slice(0, i - 6), ...Q], k, worst };
  };
  const wide = () => !!best && (best as { k: number }).k < 1 / 0.025;
  const before = (i: number, cut: number) => { for (let s = 0; i > 7 && s < cut; i--) s += dist(P[i], P[i - 1]); return i; };
  const along = (i: number) => norm(sub(P[i], P[i - 3]));
  for (const cut of [0.05, 0.08, 0.11, 0.14]) for (const h of [0.3, 0.5, 0.8]) {
    if (wide()) break;
    const i = before(P.length - 1, cut), m = add(P[i], mul(along(i), h * dist(P[i], n.c))), b = nodeExit(n, m);
    attempt(i, [], bezier(P[i], m, lerp(b, m, 0.25), b));
  }
  const off = P.findIndex((p, i) => i > P.length / 2 && evalD(WORLD!.hull!, p[0], p[1], p[2]) < -0.0056);
  if (off > 0) for (const at of [off - 1, off + 1]) for (const cut of [0.11, 0.14]) for (const [h, g] of [[0.35, 0.55], [0.55, 0.35]]) {
    if (wide()) break;
    const i = before(at, cut), L = dist(P[i], P[at]), into = norm(sub(P[Math.min(P.length - 1, at + 6)], P[at]));
    attempt(i, bezier(P[i], add(P[i], mul(along(i), h * L)), sub(P[at], mul(into, g * L)), P[at]).map(onFascia), P.slice(at));
  }
  const b = best as { pts: V3[]; k: number; worst: number } | null;
  if (!b) { log('  ✗ no smooth end'); return P; }
  log(`    end: bend radius ${mm(1 / b.k)} mm, worst ${mm(b.worst)} mm`);
  return b.pts;
}

/** Stage 'collectors' (alone): reshape the superficial collectors baked in ./placed.ts (sweepEnd, collectorRadii). */
async function stageCollectors(): Promise<void> {
  const P = await import('./placed');
  const R = new Room(await world());
  for (const n of P.NODES) R.extra.push(ellObstacle(n, 0.0004));
  const tubes = P.TUBES.map((t) => {
    if (t.l !== 'lym_superficial_vessels') return t;
    const e = t.pts[t.pts.length - 1];
    const n = P.NODES.reduce((a, b) => (dist(b.c, e) < dist(a.c, e) ? b : a));
    R.focus([Math.min(e[0], n.c[0]) - 0.12, e[1] - 0.18, e[2] - 0.12, Math.max(e[0], n.c[0]) + 0.12, e[1] + 0.12, e[2] + 0.12]);
    const pts = sweepEnd(R, t.pts, n);
    return { l: t.l, pts, r: collectorRadii(pts) };
  });
  writeFileSync(join(HERE, 'placed.ts'), placedSource({ duct: P.DUCT, cisterna: P.CISTERNA, valves: P.VALVES }, P.NODES, tubes, P.THYMUS));
}

// ───────────────────────────── airway nodes (in place) ─────────────────────────────

const AIRWAY_GROUPS = new Set(['lym_nodes_tracheobronchial', 'lym_nodes_bronchopulmonary']);

/**
 * Stage 'airway' (alone, after the airway was moved): refit only the tracheobronchial and bronchopulmonary
 * nodes (thoraxGroups) around the current airway, with the rest of the baked geometry (./placed.ts: the
 * duct, the thymus, every other node) as obstacles; re-route the tubes that hang on them (the right
 * bronchomediastinal trunk and the chains of these groups, as stageTubes does) and rewrite ./placed.ts
 * in place: everything else stays as baked, the stage results in GEN_DIR are not needed.
 */
async function stageAirway(): Promise<void> {
  const P = await import('./placed');
  const duct: DuctOut = { duct: P.DUCT, cisterna: P.CISTERNA, valves: P.VALVES };
  const W = await world();
  const R = new Room(W).focus([-0.08, 1.24, -0.08, 0.08, 1.46, 0.10]);
  R.extra.push(ductObstacle(duct, 0.001)!);
  for (const e of P.THYMUS) R.extra.push(ellObstacle(e, 0.0012));
  const keep = P.NODES.filter((n) => !AIRWAY_GROUPS.has(n.l));
  for (const n of keep) R.extra.push(ellObstacle(n, 0.0006));
  // 0.6 mm more from the reserved corridors (aorta, airway): the room is sampled on the node's surface
  // grid, the validator measures the drawn node from the corridor's axis
  R.extra.push((p) => R.corridor(p) - 0.0006);
  const fresh: PlacedNode[] = [];
  for (const g of thoraxGroups().filter((x) => AIRWAY_GROUPS.has(x.l))) fitGroup(R, g, fresh);

  // tubes: every node, the thymus and the duct are obstacles (the tubes attach to them only at their ends)
  const RT = new Room(W).focus([-0.10, 1.24, -0.08, 0.10, 1.47, 0.10]);
  for (const n of [...keep, ...fresh]) RT.extra.push(ellObstacle(n, 0.0003));
  for (const e of P.THYMUS) RT.extra.push(ellObstacle(e, 0.0006));
  RT.extra.push(ductObstacle(duct, 0.0003)!);
  RT.extra.push((p) => RT.corridor(p) - 0.0006);
  const tubes: PlacedTube[] = [];
  const add1 = (l: string, via: V3[], rMax: number, o: { attachA?: number; attachB?: number; rMin?: number; iters?: number } = {}) => {
    const t = routeTube(RT, via, rMax, o.rMin ?? 0.00045, { attachA: o.attachA ?? 0.003, attachB: o.attachB ?? 0.003, iters: o.iters ?? 30 });
    if (t.worst < CLEARANCE * 0.85) { log(`  ✗ ${l}: worst ${mm(t.worst)} mm at ${t.at >= 0 ? t.pts[t.at].map(r4) : '-'} (${t.at >= 0 ? RT.near(t.pts[t.at]) : ''}) — dropped`); return; }
    tubes.push({ l, pts: t.pts, r: t.r });
    log(`  ${l}: ${(polyLength(t.pts) * 1000).toFixed(0)} mm, r ${mm(Math.min(...t.r))}–${mm(Math.max(...t.r))}, worst ${mm(t.worst)} mm`);
  };
  // right bronchomediastinal trunk (stageTubes): from the highest right tracheobronchial node to the right duct
  const tbR = fresh.filter((n) => n.l === 'lym_nodes_tracheobronchial' && n.c[0] < 0);
  if (tbR.length) {
    const n = tbR.reduce((a, b) => (b.c[1] > a.c[1] ? b : a));
    const via: V3[] = [[-0.022, 1.398, 0.014], [-0.030, 1.425, -0.004]];
    add1('lym_bronchomediastinal_trunk', [nodeExit(n, via[0]), ...via, [-0.050, 1.440, 0.000]], 0.0008, { attachB: 0.004, iters: 40 });
  }
  // chains inside the groups (the tracheobronchial nodes as one chain, the bronchopulmonary per side)
  for (const l of AIRWAY_GROUPS) for (const s of [1, -1]) {
    const ns = fresh.filter((n) => n.l === l && (l === 'lym_nodes_tracheobronchial' ? s === 1 : n.c[0] * s > 0));
    for (const [a, b] of chainLinks(ns, 0.035)) add1('lym_efferent', [nodeExit(a, b.c), nodeExit(b, a.c)], 0.0006, { attachA: 0.0015, attachB: 0.0015, rMin: 0.0004, iters: 25 });
  }

  // splice: the new nodes and tubes take the places of the old ones
  const old = P.NODES.filter((n) => AIRWAY_GROUPS.has(n.l));
  const onOld = (p: V3) => old.some((n) => ellDist(n, p) < 0.0015);
  const dropped = (t: PlacedTube) => t.l === 'lym_bronchomediastinal_trunk' || (t.l === 'lym_efferent' && (onOld(t.pts[0]) || onOld(t.pts[t.pts.length - 1])));
  const i0 = P.NODES.findIndex((n) => AIRWAY_GROUPS.has(n.l));
  const nodes = [...P.NODES.slice(0, i0).filter((n) => !AIRWAY_GROUPS.has(n.l)), ...fresh, ...P.NODES.slice(i0).filter((n) => !AIRWAY_GROUPS.has(n.l))];
  const t0 = P.TUBES.findIndex(dropped);
  const kept = P.TUBES.filter((t) => !dropped(t));
  const at = t0 < 0 ? kept.length : P.TUBES.slice(0, t0).filter((t) => !dropped(t)).length;
  const allTubes = [...kept.slice(0, at), ...tubes, ...kept.slice(at)];
  writeFileSync(join(HERE, 'placed.ts'), placedSource(duct, nodes, allTubes, P.THYMUS));
  log(`airway: ${old.length} → ${fresh.length} nodes, ${P.TUBES.length - kept.length} → ${tubes.length} tubes; placed.ts rewritten`);
}

// ───────────────────────────── write ─────────────────────────────

const v3s = (p: V3) => `[${p.map((v) => r4(v)).join(', ')}]`;
const arr = (a: number[]) => `[${a.map((v) => r4(v)).join(', ')}]`;
const ellS = (e: PlacedEll) => `c: ${v3s(e.c)}, r: ${v3s(e.r)}, a: ${v3s(e.a.map((v) => Math.round(v * 1e4) / 1e4) as V3)}, b: ${v3s(e.b.map((v) => Math.round(v * 1e4) / 1e4) as V3)}`;

function stageWrite(): void {
  const d = load<DuctOut>('duct');
  const nodes: PlacedNode[] = [];
  for (const s of ['neck', 'axillaL', 'axillaR', 'thorax', 'abdomen', 'groin', 'knee']) nodes.push(...(load<NodesOut>(s)?.nodes ?? []));
  const thymus = load<{ ells: PlacedEll[] }>('thymus')?.ells ?? [];
  const tubes = load<{ tubes: PlacedTube[] }>('tubes')?.tubes ?? [];
  writeFileSync(join(HERE, 'placed.ts'), placedSource(d, nodes, tubes, thymus));
  log(`placed.ts: duct ${d?.duct.pts.length ?? 0} pts, ${nodes.length} nodes, ${tubes.length} tubes, thymus ${thymus.length}`);
  const para = load<{ glands: PlacedEll[] }>('para');
  if (para) {
    writeFileSync(join(HERE, '../endocrine/placed.ts'), `/**
 * GENERATED by ../lymphatic/gen.ts (stage 'para') — do not edit by hand.
 * Parathyroid glands on the back of the thyroid lobes (superior and inferior, left and right).
 */
import type { V3 } from '../../../sdf/types';

export interface PlacedGland { c: V3; r: V3; a: V3; b: V3 }
export const PARATHYROIDS: PlacedGland[] = [
${para.glands.map((e) => `  { ${ellS(e)} },`).join('\n')}
];
`);
    log(`endocrine/placed.ts: ${para.glands.length} parathyroids`);
  }
}

/** Source text of ./placed.ts. */
function placedSource(d: DuctOut | null, nodes: PlacedNode[], tubes: PlacedTube[], thymus: PlacedEll[]): string {
  const L: string[] = [];
  L.push(`/**
 * GENERATED by ./gen.ts (npx tsx src/anatomy/modules/lymphatic/gen.ts …) — do not edit by hand.
 * Geometry of the lymphatic module fitted to the built anatomy (see build.ts and gen.ts).
 */
import type { V3 } from '../../../sdf/types';

/** Ellipsoid: centre, semi-axes along a, b and a×b (unit vectors). */
export interface PlacedEll { c: V3; r: V3; a: V3; b: V3 }
export interface PlacedNode extends PlacedEll { l: string }
export interface PlacedTube { l: string; pts: V3[]; r: number[]; carve?: boolean }
`);
  L.push(`export const DUCT: { pts: V3[]; r: number[]; l: string[] } = {`);
  L.push(`  pts: [${(d?.duct.pts ?? []).map(v3s).join(', ')}],`);
  L.push(`  r: ${arr(d?.duct.r ?? [])},`);
  L.push(`  l: [${(d?.duct.l ?? []).map((x) => `'${x}'`).join(', ')}],\n};`);
  L.push(`export const CISTERNA: { pts: V3[]; r: number[] } = { pts: [${(d?.cisterna.pts ?? []).map(v3s).join(', ')}], r: ${arr(d?.cisterna.r ?? [])} };`);
  L.push(`export const VALVES: { c: V3; t: V3; u: V3; r: number }[] = [\n${(d?.valves ?? []).map((v) => `  { c: ${v3s(v.c)}, t: ${v3s(v.t)}, u: ${v3s(v.u)}, r: ${r4(v.r)} },`).join('\n')}\n];`);
  L.push(`export const NODES: PlacedNode[] = [\n${nodes.map((n) => `  { l: '${n.l}', ${ellS(n)} },`).join('\n')}\n];`);
  L.push(`export const TUBES: PlacedTube[] = [\n${tubes.map((t) => `  { l: '${t.l}', pts: [${t.pts.map(v3s).join(', ')}], r: ${arr(t.r)}${t.carve ? ', carve: true' : ''} },`).join('\n')}\n];`);
  L.push(`export const THYMUS: PlacedEll[] = [\n${thymus.map((e) => `  { ${ellS(e)} },`).join('\n')}\n];\n`);
  return L.join('\n');
}

// ───────────────────────────── main ─────────────────────────────
const stages = process.argv.slice(2);
for (const st of stages) {
  const t0 = Date.now();
  if (st === 'duct') save('duct', await stageDuct());
  else if (st === 'thorax') save('thorax', await stageThorax());
  else if (st === 'thymus') save('thymus', await stageThymus());
  else if (st === 'para') save('para', await stagePara());
  else if (st === 'tubes') save('tubes', await stageTubes());
  else if (st === 'write') stageWrite();
  else if (st === 'airway') await stageAirway();
  else if (st === 'collectors') await stageCollectors();
  else if (REGIONS[st]) save(st, await stageNodes(st));
  else throw new Error(`unknown stage ${st}`);
  log(`stage ${st}: ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}
