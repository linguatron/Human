/**
 * Hip bones (ilium, ischium, pubis — left authored, mirrored) and the pubic symphysis.
 * The iliac wing is lofted between the iliac crest and its lower line with thin box strips;
 * the pelvic cavity stays open for the bladder / rectum (keep-outs from landmarks).
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import { catmullRom, frameZ } from '../../../sdf/math';
import { LIMBS, TORSO, URINARY } from '../../landmarks';
import { BONE, CART, add, sub, mul, norm, lerp, polyAt, slabBox, halfBox, cross } from './util';
import { FEMORAL_HEAD_R } from './limbs';

/** Direction the acetabulum opens (left): lateral, down, forward. */
export const ACETABULUM_DIR: V3 = norm([0.70, -0.58, 0.32]);

/** Iliac crest (left): ASIS → highest point → PSIS. */
export const ILIAC_CREST: V3[] = [
  [0.1100, 0.9680, 0.0640], [0.1255, 0.9900, 0.0430], [0.1340, 1.0030, 0.0140], [0.1340, 1.0080, -0.0200],
  [0.1240, 1.0020, -0.0500], [0.1000, 0.9900, -0.0740], [0.0730, 0.9740, -0.0900], [0.0520, 0.9550, -0.0960],
];
/** Lower line of the wing (AIIS → above the acetabulum → greater sciatic notch → PIIS). */
const WING_LOW: V3[] = [
  [0.1040, 0.9380, 0.0520], [0.0960, 0.9300, 0.0220], [0.0870, 0.9280, -0.0100], [0.0740, 0.9270, -0.0420], [0.0600, 0.9350, -0.0760],
];
/** Posterior column of the hip bone (sciatic notch border) down to the ischial tuberosity. */
export const SCIATIC_BORDER: V3[] = [[0.0560, 0.9360, -0.0820], [0.0660, 0.9140, -0.0540], [0.0690, 0.9000, -0.0400], [0.0590, 0.8720, -0.0420], [0.0600, 0.8480, -0.0280]];
export const ISCHIAL_TUBEROSITY: V3 = [0.0600, 0.8480, -0.0280];

function hipBone(): SdfNode {
  const parts: SdfNode[] = [];
  const wing: SdfNode[] = [];
  const Il = { t: BONE, l: 'skel_ilium' }, Is = { t: BONE, l: 'skel_ischium' }, Pu = { t: BONE, l: 'skel_pubis' };
  // ── iliac wing: loft crest → lower line, the middle bulging laterally (iliac fossa is concave inside)
  const NC = 14, NR = 4;
  const grid: V3[][] = [];
  for (let i = 0; i <= NC; i++) {
    const t = i / NC;
    const top = polyAt(ILIAC_CREST, t), bot = polyAt(WING_LOW, t);
    const row: V3[] = [];
    for (let j = 0; j <= NR; j++) {
      const s = j / NR;
      const p = lerp(top, bot, s);
      const bulge = Math.sin(s * Math.PI) * 0.0055 * Math.sin(t * Math.PI * 0.9 + 0.2);
      row.push(add(p, [bulge, 0, -bulge * 0.4]));
    }
    grid.push(row);
  }
  for (let i = 0; i < NC; i++) for (let j = 0; j < NR; j++) {
    const a = grid[i][j], b = grid[i + 1][j], c = grid[i][j + 1], d = grid[i + 1][j + 1];
    const ctr = mul(add(add(a, b), add(c, d)), 0.25);
    const u = norm(sub(add(b, d), add(a, c)));
    const vr = sub(add(c, d), add(a, b));
    const v = norm(sub(vr, mul(u, vr[0] * u[0] + vr[1] * u[1] + vr[2] * u[2])));
    const hu = 0.25 * (Math.hypot(...sub(b, a)) + Math.hypot(...sub(d, c))) + 0.0010;
    const hv = 0.25 * (Math.hypot(...sub(c, a)) + Math.hypot(...sub(d, b))) + 0.0010;
    wing.push(slabBox(ctr, norm(cross(u, v)), v, hv, hu, 0.0022 + 0.0012 * (j / (NR - 1)), 0.0008, Il));
  }
  // hard union: a smooth union of overlapping coplanar plates would raise ridges along every seam
  parts.push(S.union(...wing));
  // iliac crest (thick rim), anterior superior / inferior iliac spines
  const crest = catmullRom(ILIAC_CREST, 3);
  parts.push(S.tube(crest, crest.map((_, i) => 0.0050 + 0.0012 * Math.sin((i / (crest.length - 1)) * Math.PI)), Il));
  parts.push(S.sphere(ILIAC_CREST[0], 0.0058, Il));
  parts.push(S.sphere(WING_LOW[0], 0.0055, Il));
  parts.push(S.tube([ILIAC_CREST[0], lerp(ILIAC_CREST[0], WING_LOW[0], 0.5), WING_LOW[0]], 0.0042, Il)); // anterior border
  // auricular (sacro-iliac) part, thick, behind
  parts.push(S.ellipsoid([0.0600, 0.9330, -0.0825], [0.0080, 0.0190, 0.0135], Il));
  parts.push(S.tube([ILIAC_CREST[ILIAC_CREST.length - 1], [0.0560, 0.9450, -0.0900], SCIATIC_BORDER[0]], 0.0060, Il));
  // body of the ilium above the acetabulum
  const H = LIMBS.hip;
  parts.push(S.tube(catmullRom(WING_LOW, 3), 0.0060, Il));
  parts.push(S.capsule([0.0900, 0.9300, 0.0050], add(H, [0.000, 0.0200, 0.0000]), 0.0120, Il));
  parts.push(S.capsule([0.0700, 0.9250, -0.0400], add(H, [-0.010, 0.0150, -0.0150]), 0.0110, Il));
  // ── acetabulum: thick rim around the socket
  // cup-shaped: wide around the socket, flat towards the pelvic cavity (thin quadrilateral plate)
  const rimC = sub(H, mul(ACETABULUM_DIR, 0.0040));
  parts.push(S.ellipsoid(rimC, [0.0330, 0.0330, 0.0240], { ...Il, m: frameZ(ACETABULUM_DIR) }));
  // ── ischium: posterior column, spine, tuberosity, ramus
  parts.push(S.tube(catmullRom(SCIATIC_BORDER, 3), [0.0062, 0.0068, 0.0075, 0.0080, 0.0085, 0.0088, 0.0090, 0.0092, 0.0095, 0.0098, 0.0100, 0.0102, 0.0105].slice(0, catmullRom(SCIATIC_BORDER, 3).length), Is));
  parts.push(S.capsule(add(H, [-0.008, -0.016, -0.016]), ISCHIAL_TUBEROSITY, 0.0105, Is));
  parts.push(S.cone([0.0560, 0.8780, -0.0440], [0.0420, 0.8760, -0.0540], 0.0050, 0.0028, Is)); // ischial spine
  parts.push(S.ellipsoid(ISCHIAL_TUBEROSITY, [0.0105, 0.0150, 0.0135], Is));
  const ramus: V3[] = [ISCHIAL_TUBEROSITY, [0.0520, 0.8420, -0.0080], [0.0400, 0.8450, 0.0250], [0.0250, 0.8560, 0.0550], [0.0140, 0.8650, 0.0680]];
  parts.push(S.tube(catmullRom(ramus, 3), 0.0058, Is));
  // ── pubis: superior ramus, body, tubercle
  const sup: V3[] = [add(H, [-0.012, -0.004, 0.024]), [0.0550, 0.8920, 0.0430], [0.0320, 0.8840, 0.0610], [0.0150, 0.8780, 0.0715]];
  parts.push(S.tube(catmullRom(sup, 3), [0.0105, 0.0100, 0.0094, 0.0088, 0.0082, 0.0078, 0.0075, 0.0074, 0.0074, 0.0075], Pu));
  const sym = TORSO.pubicSymphysis;
  parts.push(S.ellipsoid([0.0130, sym[1] - 0.002, sym[2] + 0.0010], [0.0090, 0.0170, 0.0082], Pu));
  parts.push(S.sphere([0.0250, 0.8815, 0.0760], 0.0040, Pu)); // pubic tubercle
  parts.push(S.tube([[0.0130, 0.8650, 0.0690], [0.0200, 0.8560, 0.0600], [0.0250, 0.8560, 0.0550]], 0.0058, Pu)); // inferior ramus
  const bone = S.smooth(0.0045, ...parts);
  // ── carve the acetabular socket (opening laterally-down-forward)
  const socket = S.union(
    S.sphere(H, FEMORAL_HEAD_R + 0.0022),
    halfBox(add(H, mul(ACETABULUM_DIR, 0.0080)), ACETABULUM_DIR, 0.05),
  );
  return S.subtract(bone, S.tag(socket, BONE, 'skel_acetabulum'));
}

export function pelvis(): SdfNode {
  const sym = TORSO.pubicSymphysis;
  const symphysis = S.tag(S.box([0, sym[1] - 0.002, sym[2] + 0.001], [0.0046, 0.0145, 0.0068], { round: 0.003 }), CART, 'skel_pubic_symphysis');
  // keep the bladder and the retropubic space in front of it free (the colon lumen, if it crosses bone,
  // carves it automatically): sphere 8 mm above / 4 mm in front of the bladder centre, ≈ 8.5 mm
  // beyond its mean radius (the former landmark sphere, so the pubic bones keep their shape)
  const keep = S.tag(S.sphere(add(URINARY.bladder.center, [0, 0.008, 0.004]), URINARY.bladder.radius + 0.0085), BONE, 'skel_pubis');
  return S.union(S.subtract(S.bilateral(hipBone()), keep), symphysis);
}
