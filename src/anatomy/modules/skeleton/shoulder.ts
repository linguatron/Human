/**
 * Shoulder girdle: clavicles and scapulae (left authored, mirrored).
 * The scapular blade is laid over the posterior rib cage (thorax.ts scapulaZ()) with room for the muscles
 * between them and under the muscles of the back.
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import { catmullRom } from '../../../sdf/math';
import { LIMBS } from '../../landmarks';
import { BONE, add, sub, mul, norm, len, lerp, plate, loftPlate, resampleGrid, polyAt, torsoSection } from './util';
import { scapulaZ, scapulaFit, scapulaClear, BLADE_H } from './thorax';

/** Direction the glenoid cavity faces (left side). */
export const GLENOID_DIR: V3 = norm([1, 0.06, 0.45]);
/** Humeral head radius. */
export const HUMERAL_HEAD_R = 0.0225;
/** Glenoid centre (left). */
export const GLENOID: V3 = sub(LIMBS.shoulder, mul(GLENOID_DIR, HUMERAL_HEAD_R + 0.0018));

/**
 * Clavicle centreline (left), sternal end → acromial end. The sternal end sits in the clavicular notch at
 * the superolateral angle of the manubrium (its head rising ≈ 1.5 cm above the superior border, beside the
 * jugular notch); the shaft rises a little laterally.
 */
export const CLAVICLE: V3[] = [
  [0.0235, 1.4260, 0.0600], [0.0500, 1.4330, 0.0585], [0.0800, 1.4400, 0.0505], [0.1100, 1.4460, 0.0350],
  [0.1370, 1.4500, 0.0160], [0.1560, 1.4525, -0.0010], [0.1625, 1.4535, -0.0095],
];

/** The left clavicle (bone). */
export function clavicle(): SdfNode {
  const P = catmullRom(CLAVICLE, 4);
  const r = P.map((_, i) => {
    const t = i / (P.length - 1);
    return t < 0.1 ? 0.0078 - 0.012 * t : t > 0.85 ? 0.0058 + 0.004 * (t - 0.85) : 0.0066 - 0.0012 * t;
  });
  return S.tag(S.smooth(0.002,
    S.tube(P, r),
    // sternal end (on the clavicular notch of the manubrium, just clear of the first costal cartilage below it)
    S.ellipsoid(add(CLAVICLE[0], [0, 0.0005, 0]), [0.0070, 0.0080, 0.0075]),
    plate(CLAVICLE[CLAVICLE.length - 1], [0, 1, 0], [0.3, 0, -1], 0.0075, 0.0068, 0.0040), // flattened acromial end
  ), BONE, 'skel_clavicle');
}

/**
 * Posterior skin surface of the upper back / shoulders (z at x, y), sampled from the body hull.
 * Used only to keep the scapula a few millimetres under the skin.
 */
const BACK_X = [0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.175];
const BACK_Y = [1.25, 1.28, 1.31, 1.34, 1.37, 1.40, 1.42, 1.44, 1.46];
const BACK_Z = [
  [-0.126, -0.124, -0.123, -0.118, -0.101, -0.080, -0.060],
  [-0.128, -0.125, -0.121, -0.114, -0.095, -0.070, -0.040],
  [-0.127, -0.123, -0.116, -0.107, -0.085, -0.060, -0.049],
  [-0.123, -0.118, -0.110, -0.097, -0.067, -0.045, -0.055],
  [-0.117, -0.112, -0.103, -0.089, -0.063, -0.058, -0.059],
  [-0.109, -0.103, -0.094, -0.081, -0.064, -0.059, -0.061],
  [-0.102, -0.096, -0.088, -0.077, -0.062, -0.054, -0.057],
  [-0.094, -0.089, -0.081, -0.071, -0.059, -0.051, -0.050],
  [-0.084, -0.078, -0.074, -0.068, -0.059, -0.043, -0.037],
];
export function skinBackZ(x: number, y: number): number {
  const f = (arr: number[], v: number) => {
    const c = Math.min(Math.max(v, arr[0]), arr[arr.length - 1]);
    let i = 0;
    while (i < arr.length - 2 && c > arr[i + 1]) i++;
    return { i, t: (c - arr[i]) / (arr[i + 1] - arr[i]) };
  };
  const a = f(BACK_X, x), b = f(BACK_Y, y);
  const z = (j: number, k: number) => BACK_Z[j][k];
  const r0 = z(b.i, a.i) * (1 - a.t) + z(b.i, a.i + 1) * a.t;
  const r1 = z(b.i + 1, a.i) * (1 - a.t) + z(b.i + 1, a.i + 1) * a.t;
  return Math.min(torsoSection(y).back + 0.03, r0 * (1 - b.t) + r1 * b.t);
}
const underSkin = (p: V3, margin: number): V3 => [p[0], p[1], Math.max(p[2], skinBackZ(p[0], p[1]) + margin)];

/** Radius of the medial border of the scapula (a rounded lip: the rhomboids behind it, the serratus anterior in front). */
const MEDIAL_R = 0.0016;
/** Radii of the lateral border (inferior angle → infraglenoid tubercle → neck), on its Catmull–Rom samples (3 per segment). */
const LATERAL_R = [0.0030, 0.0034, 0.0040, 0.0042, 0.0044, 0.0045, 0.0040, 0.0034, 0.0030, 0.0030, 0.0030, 0.0030, 0.0030, 0.0030, 0.0030, 0.0030];

/** One plate of the blade: centre, costal normal, the directions up (inferior → superior) and across, half-sizes. */
export interface BladeCell { c: V3; n: V3; v: V3; u: V3; hv: number; hu: number }
interface Blade { medial: V3[]; lateral: V3[]; grid: V3[][]; cells: BladeCell[]; N: number; M: number }
let bladeMemo: Blade | null = null;

/**
 * The blade of the left scapula (placed by thorax.ts scapulaZ()): its medial border (inferior angle →
 * superior angle), lateral border (inferior angle → infraglenoid tubercle → neck → coracoid base), the
 * grid of points of its centre plane between them (N + 1 rows from the inferior angle up, M + 1 points
 * medial → lateral) and its plates (one per grid cell; muscles/keepouts.ts builds the space on the
 * costal side of the blade from them; the bone itself is lofted over a finer grid through the same points).
 */
export function scapulaBlade(): Blade {
  if (bladeMemo) return bladeMemo;
  const at = (x: number, y: number, h: number, lift = 0): V3 => [x, y, scapulaZ(x, y, h, lift)];
  // medial border: inferior angle → superior angle (the superior angle a little off the cage)
  const medial: V3[] = [
    at(0.0920, 1.2580, MEDIAL_R), at(0.0820, 1.2800, MEDIAL_R), at(0.0750, 1.3100, MEDIAL_R), at(0.0700, 1.3500, MEDIAL_R),
    at(0.0680, 1.3900, MEDIAL_R), at(0.0700, 1.4100, MEDIAL_R, 0.0005), at(0.0770, 1.4285, MEDIAL_R, 0.0015),
  ];
  // lateral border: inferior angle → infraglenoid tubercle → neck → coracoid base (superior border); its
  // lower part rises off the curved cage
  const lateral: V3[] = [
    medial[0], at(0.1040, 1.2900, LATERAL_R[3], 0.0035), at(0.1180, 1.3300, LATERAL_R[6], 0.0065), [0.1320, 1.3680, -0.0560],
    [0.1430, 1.3950, -0.0400], [0.1470, 1.4120, -0.0330], [0.1420, 1.4250, -0.0400], [0.1300, 1.4300, -0.0520],
  ];
  // lofted blade: rows of points medial → (curved middle) → lateral, joined by thin box plates
  const N = 18, M = 4;
  const grid: V3[][] = [];
  for (let i = 0; i <= N; i++) {
    const t = i / N;
    const m = polyAt(medial, t), l = polyAt(lateral, t);
    const row: V3[] = [];
    for (let j = 0; j <= M; j++) {
      let p = lerp(m, l, j / M);
      if (j > 0 && j < M) p = scapulaFit([p[0], p[1], Math.min(p[2], scapulaZ(p[0], p[1], BLADE_H, 0.0005))], BLADE_H);
      // (kept clear of the bed with a margin for the plates' chords between the points and the fillets)
      row.push(scapulaClear(p, BLADE_H + 0.0005));
    }
    grid.push(row);
  }
  const cells: BladeCell[] = [];
  for (let i = 0; i < N; i++) for (let j = 0; j < M; j++) {
    const a = grid[i][j], b = grid[i][j + 1], c = grid[i + 1][j], d = grid[i + 1][j + 1];
    const ctr = mul(add(add(a, b), add(c, d)), 0.25);
    const u = norm(sub(add(b, d), add(a, c)));
    const vRaw = sub(add(c, d), add(a, b));
    const v = norm(sub(vRaw, mul(u, vRaw[0] * u[0] + vRaw[1] * u[1] + vRaw[2] * u[2])));
    const hu = 0.25 * (Math.hypot(...sub(b, a)) + Math.hypot(...sub(d, c))) + 0.0010;
    const hv = 0.25 * (Math.hypot(...sub(c, a)) + Math.hypot(...sub(d, b))) + 0.0010;
    cells.push({ c: ctr, n: norm([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]), v, u, hv, hu });
  }
  return (bladeMemo = { medial, lateral, grid, cells, N, M });
}

function scapula(): SdfNode {
  const T = { t: BONE, l: 'skel_scapula' };
  const B = scapulaBlade();
  const { medial, lateral } = B;
  const parts: SdfNode[] = [];
  // hard union: a smooth union of overlapping coplanar plates would raise ridges along every seam
  const FN = 40, FM = 14;
  const lat = catmullRom(lateral.slice(0, 6), 3);
  // (radius of the lateral border at a point of the edge: that of the nearest sample of LATERAL_R)
  const latR = (p: V3) => LATERAL_R[lat.reduce((b, q, i) => (len(sub(p, q)) < len(sub(p, lat[b])) ? i : b), 0)];
  const fine = resampleGrid(B.grid, FN, FM);
  const edgeR = fine.map((row) => latR(row[FM]));
  fine.forEach((row, i) => { row[0] = scapulaClear(row[0], MEDIAL_R + 0.0008); row[FM] = scapulaClear(row[FM], edgeR[i] + 0.0008); });
  // the limits of the placement bend the grid by a few millimetres from point to point: relax it between its
  // ends into one sheet, keeping it off the bed of the ribs
  for (let k = 0; k < 24; k++) {
    const g = fine.map((row) => [...row]);
    for (let i = 1; i < FN; i++) for (let j = 0; j <= FM; j++) {
      const nb = j > 0 && j < FM ? [g[i - 1][j], g[i + 1][j], g[i][j - 1], g[i][j + 1]] : [g[i - 1][j], g[i + 1][j]]; // (the borders along themselves)
      const r = j === 0 ? MEDIAL_R + 0.0008 : j < FM ? BLADE_H + 0.0003 : edgeR[i] + 0.0008;
      fine[i][j] = scapulaClear(lerp(g[i][j], mul(nb.reduce(add), 1 / nb.length), 0.5), r);
    }
  }
  const plates: SdfNode[] = [];
  for (let i = 0; i < FN; i++) for (let j = 0; j < FM; j++) {
    // (the outermost plates end inside the borders: their corners would scallop them)
    const inset = (e: V3, to: V3, by: number) => lerp(e, to, Math.min(0.5, by / (len(sub(e, to)) + 1e-9)));
    const p = (r: V3[]) => (j > 0 ? r[j] : inset(r[0], r[1], 0.0022)), q = (r: V3[]) => (j < FM - 1 ? r[j + 1] : inset(r[FM], r[j], 0.0022));
    const c = [p(fine[i]), q(fine[i]), p(fine[i + 1]), q(fine[i + 1])];
    // (low plates along the medial border: the rows meet it at a slant, and the square corners of tall ones would stick out)
    const n = j > 0 ? 1 : 3;
    for (let k = 0; k < n; k++) {
      const at = (u: number, t: number) => lerp(c[u], c[u + 2], t);
      plates.push(loftPlate(at(0, k / n), at(1, k / n), at(0, (k + 1) / n), at(1, (k + 1) / n), BLADE_H, T));
    }
  }
  parts.push(S.union(...plates));
  // thickened borders, on the edges of the plates
  parts.push(S.tube(fine.map((row) => row[0]), MEDIAL_R, T));
  parts.push(S.tube(fine[FN], MEDIAL_R, T)); // superior border
  parts.push(S.tube(fine.map((row) => row[FM]), edgeR, T));
  // spine of the scapula: a posterior ridge from its root on the medial border (a flat triangle level with
  // the blade) rising laterally (above the ribs, the supraspinous region, placed from the skin) → acromion;
  // its medial half under the trapezius and the infraspinatus, its lateral half and the acromion close under
  // the skin (the crest is palpable)
  // (radii on the Catmull–Rom samples, 3 per segment: thin at the root, where it is level with the blade)
  const SPINE_R = [0.0018, 0.0022, 0.0026, 0.0030, 0.0032, 0.0032, 0.0032, 0.0032, 0.0032, 0.0032, 0.0032, 0.0032, 0.0032];
  const CREST_R = [0.0016, 0.0020, 0.0026, 0.0032, 0.0038, 0.0040, 0.0042, 0.0042, 0.0042, 0.0042, 0.0042, 0.0042, 0.0042];
  const M = 0.0005; // (margin for the fillets of the smooth union)
  const spineBase: V3[] = [scapulaClear(medial[4], SPINE_R[0] + M), scapulaClear([0.0950, 1.4030, scapulaZ(0.0950, 1.4030, SPINE_R[3] + M, 0.0010)], SPINE_R[3] + M),
    scapulaFit([0.1200, 1.4180, skinBackZ(0.1200, 1.4180) + 0.0135], SPINE_R[6]),
    underSkin([0.1450, 1.4380, -0.0640], 0.0135), underSkin([0.1640, 1.4490, -0.0390], 0.0135)];
  const rise = [0, -0.0025, -0.0055, -0.0065, -0.0045];
  const crest = spineBase.map((p, i) => {
    const q = add(p, [0, 0.001, rise[i]] as V3);
    return i <= 1 ? scapulaFit(q, CREST_R[3 * i] + M) : underSkin(q, 0.0078);
  });
  // (the curves between the points kept clear of the bed too)
  parts.push(S.tube(catmullRom(spineBase, 3).map((p, i) => scapulaClear(p, SPINE_R[i] + M)), SPINE_R.slice(0, catmullRom(spineBase, 3).length), T));
  parts.push(S.tube(catmullRom(crest, 3).map((p, i) => scapulaClear(p, CREST_R[i] + M)), CREST_R.slice(0, catmullRom(crest, 3).length), T));
  // acromion: flat shelf over the humeral head, which the crest of the spine turns into at the acromial angle
  const tip = add(crest[crest.length - 1], [0.0004, -0.0012, 0.0040]); // (inside the end of the crest: no swelling under the skin)
  parts.push(S.smooth(0.004,
    plate([0.1725, 1.4525, -0.0170], [0, 1, 0.08], [0.32, 0, 1], 0.0190, 0.0105, 0.0034, T),
    S.tube([tip, [0.1660, 1.4508, -0.0325], [0.1700, 1.4520, -0.0200]], [0.0032, 0.0035, 0.0029], T),
    S.tube([tip, [0.1700, 1.4498, -0.0335], [0.1760, 1.4515, -0.0200]], [0.0028, 0.0032, 0.0028], T),
  ));
  // glenoid neck + shallow glenoid cavity facing the humeral head
  const G = GLENOID;
  // (the neck widens into the rim of the cavity)
  const Gn = (up: number, back: number): V3 => add(sub(G, mul(GLENOID_DIR, back)), [0, up, 0]);
  parts.push(S.subtract(
    S.smooth(0.004,
      S.cone([0.1430, 1.4180, -0.0360], Gn(0.0060, 0.0085), 0.0060, 0.0088, T),
      S.cone([0.1430, 1.4060, -0.0370], Gn(-0.0060, 0.0085), 0.0056, 0.0094, T),
      plate(Gn(0, 0.0025), GLENOID_DIR, [0, 1, 0], 0.0170, 0.0115, 0.0046, T),
    ),
    S.sphere(LIMBS.shoulder, HUMERAL_HEAD_R + 0.0012),
  ));
  // coracoid process: from the top of the neck, up and forward under the clavicle
  parts.push(S.tube(catmullRom([[0.1420, 1.4250, -0.0370], [0.1480, 1.4370, -0.0200], [0.1510, 1.4380, -0.0040], [0.1530, 1.4290, 0.0140]], 3),
    [0.0048, 0.0046, 0.0044, 0.0042, 0.0040, 0.0038, 0.0037, 0.0036, 0.0034, 0.0032], T));
  return S.tag(S.smooth(0.0028, ...parts), BONE, 'skel_scapula');
}

export function shoulderGirdle(): SdfNode {
  return S.bilateral(S.union(clavicle(), scapula()));
}
