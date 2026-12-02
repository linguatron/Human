/**
 * Shoulder girdle: clavicles and scapulae (left authored, mirrored).
 * The scapular blade is laid over the posterior rib cage (ribcageBackZ) with a muscle gap.
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import { catmullRom } from '../../../sdf/math';
import { LIMBS } from '../../landmarks';
import { BONE, add, sub, mul, norm, lerp, plate, slabBox, polyAt, torsoSection } from './util';
import { ribcageBackZ } from './thorax';

/** Direction the glenoid cavity faces (left side). */
export const GLENOID_DIR: V3 = norm([1, 0.06, 0.45]);
/** Humeral head radius. */
export const HUMERAL_HEAD_R = 0.0225;
/** Glenoid centre (left). */
export const GLENOID: V3 = sub(LIMBS.shoulder, mul(GLENOID_DIR, HUMERAL_HEAD_R + 0.0018));

/** Clavicle centreline (left), sternal end → acromial end. */
export const CLAVICLE: V3[] = [
  [0.0235, 1.4305, 0.0600], [0.0500, 1.4360, 0.0585], [0.0800, 1.4415, 0.0505], [0.1100, 1.4460, 0.0350],
  [0.1370, 1.4500, 0.0160], [0.1560, 1.4525, -0.0010], [0.1625, 1.4535, -0.0095],
];

function clavicle(): SdfNode {
  const P = catmullRom(CLAVICLE, 4);
  const r = P.map((_, i) => {
    const t = i / (P.length - 1);
    return t < 0.1 ? 0.0078 - 0.012 * t : t > 0.85 ? 0.0058 + 0.004 * (t - 0.85) : 0.0066 - 0.0012 * t;
  });
  return S.tag(S.smooth(0.002,
    S.tube(P, r),
    S.ellipsoid(CLAVICLE[0], [0.0070, 0.0085, 0.0075]), // sternal end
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

function scapula(): SdfNode {
  const T = { t: BONE, l: 'skel_scapula' };
  const gapOf = (x: number, y: number, gap: number): number => {
    const zr = ribcageBackZ(x, y) - 0.0047 - gap;
    // keep the blade ≥ 8 mm under the skin of the back
    return Math.max(zr, skinBackZ(x, y) + 0.0080);
  };
  const onBack = (x: number, y: number, gap: number): V3 => [x, y, gapOf(x, y, gap)];
  // medial border: inferior angle → superior angle
  const medial: V3[] = [
    onBack(0.0920, 1.2580, 0.0055), onBack(0.0820, 1.2800, 0.0055), onBack(0.0750, 1.3100, 0.0055),
    onBack(0.0700, 1.3500, 0.0055), onBack(0.0680, 1.3900, 0.0055), onBack(0.0700, 1.4100, 0.0060), onBack(0.0770, 1.4285, 0.0070),
  ];
  // lateral border: inferior angle → infraglenoid tubercle → neck → coracoid base (superior border)
  const lateral: V3[] = [
    medial[0], onBack(0.1040, 1.2900, 0.0090), onBack(0.1180, 1.3300, 0.0120), [0.1320, 1.3680, -0.0560],
    [0.1430, 1.3950, -0.0400], [0.1470, 1.4120, -0.0330], [0.1420, 1.4250, -0.0400], [0.1300, 1.4300, -0.0520],
  ];
  const parts: SdfNode[] = [];
  // lofted blade: rows of points medial → (curved middle) → lateral, joined by thin box strips
  const N = 18, M = 4;
  const grid: V3[][] = [];
  for (let i = 0; i <= N; i++) {
    const t = i / N;
    const m = polyAt(medial, t), l = polyAt(lateral, t);
    const row: V3[] = [];
    for (let j = 0; j <= M; j++) {
      const p = lerp(m, l, j / M);
      if (j > 0 && j < M) p[2] = Math.min(p[2], gapOf(p[0], p[1], 0.0060));
      row.push(p);
    }
    grid.push(row);
  }
  const blade: SdfNode[] = [];
  for (let i = 0; i < N; i++) for (let j = 0; j < M; j++) {
    const a = grid[i][j], b = grid[i][j + 1], c = grid[i + 1][j], d = grid[i + 1][j + 1];
    const ctr = mul(add(add(a, b), add(c, d)), 0.25);
    const u = norm(sub(add(b, d), add(a, c)));
    const vRaw = sub(add(c, d), add(a, b));
    const v = norm(sub(vRaw, mul(u, vRaw[0] * u[0] + vRaw[1] * u[1] + vRaw[2] * u[2])));
    const hu = 0.25 * (Math.hypot(...sub(b, a)) + Math.hypot(...sub(d, c))) + 0.0010;
    const hv = 0.25 * (Math.hypot(...sub(c, a)) + Math.hypot(...sub(d, b))) + 0.0010;
    blade.push(slabBox(ctr, norm([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]), v, hv, hu, 0.0019, 0.0008, T));
  }
  // hard union: a smooth union of overlapping coplanar plates would raise ridges along every seam
  parts.push(S.union(...blade));
  // thickened borders
  parts.push(S.tube(catmullRom(medial, 3), 0.0028, T));
  parts.push(S.tube(catmullRom(lateral.slice(0, 6), 3), [0.0030, 0.0034, 0.0040, 0.0042, 0.0044, 0.0045, 0.0040, 0.0034, 0.0030, 0.0030, 0.0030, 0.0030, 0.0030, 0.0030, 0.0030, 0.0030].slice(0, catmullRom(lateral.slice(0, 6), 3).length), T));
  // spine of the scapula (a posterior ridge) → acromion
  // above the ribs (supraspinous region) the spine is placed from the skin only: z = -1 → pushed to skin + margin
  const spineRaw: V3[] = [medial[4], onBack(0.0950, 1.4030, 0.0065), [0.1200, 1.4180, -1], [0.1450, 1.4380, -0.0640], [0.1640, 1.4490, -0.0390]];
  const spineBase = spineRaw.map((p) => underSkin(p, 0.0135));
  const crest = spineBase.map((p, i) => underSkin(add(p, [0, 0.001, -0.0045 - 0.002 * Math.sin((i / 4) * Math.PI)] as V3), 0.0078));
  parts.push(S.tube(catmullRom(spineBase, 3), 0.0032, T));
  parts.push(S.tube(catmullRom(crest, 3), [0.0028, 0.0034, 0.0038, 0.0040, 0.0042, 0.0042, 0.0042, 0.0042, 0.0042, 0.0042, 0.0042, 0.0042, 0.0042].slice(0, catmullRom(crest, 3).length), T));
  // acromion: flat shelf over the humeral head
  parts.push(plate([0.1725, 1.4525, -0.0170], [0, 1, 0.08], [0.32, 0, 1], 0.0190, 0.0105, 0.0034, T));
  // glenoid neck + shallow glenoid cavity facing the humeral head
  const G = GLENOID;
  parts.push(S.capsule([0.1440, 1.4140, -0.0350], sub(G, mul(GLENOID_DIR, 0.004)), 0.0062, T));
  parts.push(S.subtract(
    plate(sub(G, mul(GLENOID_DIR, 0.0025)), GLENOID_DIR, [0, 1, 0], 0.0170, 0.0110, 0.0042, T),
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
