/**
 * Great vessels and the peripheral vascular tree (lumens).
 * Left-sided limb / neck vessels are authored once and mirrored (labels remapped where they carry a side).
 *
 * Systems: 'aorta' (2 mm wall), 'arteries' (1.4 mm), 'arteries_small' (1.1 mm), 'veins' (1.1 mm),
 * 'pulm_art' (1.5 mm), 'pulm_veins' (1.1 mm).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, norm, len, lerp, dot, catmullRom, catmullRomRadii } from '../../../sdf/math';
import { LIMBS, VESSELS, VERTEBRAE, mx } from '../../landmarks';
import { type Vessel, type LumenSys, perp, alongPolyline, closestOnPolyline, tangentAt, forkArms, vesselSamples } from './geom';
import { PT_PTS, PT_RADII, PV, PVn, SVC_IN, IVC_IN, PV_IN } from './heart';
import { ribPath, cartilagePath } from '../skeleton/thorax';
import { vertFrame } from '../skeleton/spine';

const LINING: Record<LumenSys, string> = {
  heart: 'endocardium', aorta: 'artery_lumen', arteries: 'artery_lumen', arteries_small: 'artery_lumen',
  veins: 'vein_lumen', pulm_art: 'vein_lumen', pulm_veins: 'artery_lumen',
};

const ves = (id: string, l: string, sys: LumenSys, pts: V3[], r: number | number[], conn: string[], smooth = 4): Vessel => ({
  id, l, sys, t: LINING[sys], pts, r: typeof r === 'number' ? pts.map(() => r) : r, conn, smooth,
});

/** Linear radius ramp over the control points. */
const ramp = (n: number, a: number, b: number) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / Math.max(1, n - 1));

/** Mirror a left-side vessel to the right side. */
function mirror(v: Vessel, labels: Record<string, string>): Vessel {
  const rid = (id: string) => (id.endsWith('_l') ? id.slice(0, -2) + '_r' : id);
  return {
    ...v,
    id: rid(v.id),
    l: labels[v.l] ?? v.l,
    pts: v.pts.map(mx),
    conn: v.conn.map(rid),
  };
}

export interface VesselBuild {
  vessels: Vessel[];
  /** Dense aorta centreline (for paths / POIs). */
  aortaLine: V3[];
  /** Solid ends of vessels whose lumen stops short (intercostalTails). */
  tails: SdfNode[];
}

// ───────────────────────────── aorta ─────────────────────────────
const AO = VESSELS.aorta;
const AO_R = [0.0115, 0.0115, 0.0115, 0.0110, 0.0109, 0.0110, 0.0110, 0.0108, 0.0105, 0.0101, 0.0096, 0.0088];
const AO_SEG = 6;
export const AORTA_LINE: V3[] = catmullRom(AO, AO_SEG);
const AORTA_RAD: number[] = catmullRomRadii(AO_R, AO_SEG);

/** Point on the aorta centreline nearest to `hint`, plus the radius and tangent there. */
function aortaAt(hint: V3): { p: V3; r: number; t: V3; i: number } {
  const c = closestOnPolyline(AORTA_LINE, hint);
  return { p: c.p, r: AORTA_RAD[c.i], t: tangentAt(AORTA_LINE, c.i), i: c.i };
}
/** Branch origin: a point inside the aortic lumen, pushed `f`·r towards `dir`. */
function origin(hint: V3, dir: V3, f = 0.45): V3 {
  const a = aortaAt(hint);
  return add(a.p, mul(norm(perp(dir, a.t)), a.r * f));
}
/** Index of the first sample with y below `y` (descending part). */
function idxBelowY(y: number, from: number): number {
  for (let i = from; i < AORTA_LINE.length; i++) if (AORTA_LINE[i][1] < y) return i;
  return AORTA_LINE.length - 1;
}
/** Descending / abdominal aorta at height y: centre, radius, tangent (downwards). */
function aortaAtY(y: number): { p: V3; r: number; t: V3 } {
  const i0 = aortaAt(AO[5]).i;
  for (let i = i0; i < AORTA_LINE.length - 1; i++) {
    const a = AORTA_LINE[i], b = AORTA_LINE[i + 1];
    if (b[1] > y) continue;
    const f = (a[1] - y) / (a[1] - b[1]);
    return { p: lerp(a, b, f), r: AORTA_RAD[i] + (AORTA_RAD[i + 1] - AORTA_RAD[i]) * f, t: norm(sub(b, a)) };
  }
  const n = AORTA_LINE.length;
  return { p: AORTA_LINE[n - 1], r: AORTA_RAD[n - 1], t: tangentAt(AORTA_LINE, n - 1) };
}
/** Point at arc length d before the end of a polyline: sample index before it and the fraction past it. */
function backAlong(pts: V3[], d: number): { p: V3; i: number; f: number } {
  for (let i = pts.length - 1; i > 0; i--) {
    const l = len(sub(pts[i], pts[i - 1]));
    if (d <= l) return { p: lerp(pts[i], pts[i - 1], d / l), i: i - 1, f: 1 - d / l };
    d -= l;
  }
  return { p: pts[0], i: 0, f: 0 };
}

// ───────────────────────────── aortic bifurcation ─────────────────────────────
/**
 * The aorta does not end in a dome: over its last ≈ 2 cm it flattens and divides (geom.ts forkArms).
 * The spur (carina) lies at the old end of the centreline, AO[11] (L4); each common iliac artery
 * leaves it at 30° to the aortic axis (≈ 60° between them, towards the first point of its pelvic
 * route) with its own radius. The tube of the aorta ends at the split point, where both arms start
 * with the aortic radius; the arms (the end of the aorta, labelled so) reach the carina level and
 * the common iliac arteries continue from there.
 */
const AO_END = AO[AO.length - 1];
const CIA_THETA = (30 * Math.PI) / 180;
const CIA_R0 = 0.0052;
function computeAoFork() {
  const a = norm(sub(AO_END, backAlong(AORTA_LINE, 0.021).p));
  const arms: [{ u: V3; theta: number; r: number }, { u: V3; theta: number; r: number }] = [
    { u: sub(CIA_L[1], AO_END), theta: CIA_THETA, r: CIA_R0 },
    { u: sub(CIA_R[1], AO_END), theta: CIA_THETA, r: CIA_R0 },
  ];
  const H = forkArms(AO_END, a, 0, arms).H;
  // the aortic tube ends at s; drop a sample closer than 3 mm to it
  const b = backAlong(AORTA_LINE, H);
  const last = b.f * len(sub(AORTA_LINE[b.i + 1], AORTA_LINE[b.i])) < 0.003 ? b.i - 1 : b.i;
  const rS = AORTA_RAD[b.i] + (AORTA_RAD[b.i + 1] - AORTA_RAD[b.i]) * b.f;
  return { ...forkArms(AO_END, a, rS, arms), last, rS };
}
let aoForkMemo: ReturnType<typeof computeAoFork> | null = null;
/** (lazy: the pelvic routes of the common iliac arteries are defined further down) */
const aoFork = () => (aoForkMemo ??= computeAoFork());

function aorta(): Vessel[] {
  const iArch = aortaAt(AO[3]).i, iDesc = aortaAt(AO[6]).i, iAbd = idxBelowY(1.147, iDesc);
  const piece = (id: string, l: string, a: number, b: number): Vessel => ({
    id, l, sys: 'aorta', t: 'artery_lumen', pts: AORTA_LINE.slice(a, b + 1), r: AORTA_RAD.slice(a, b + 1), conn: [], smooth: 0,
  });
  const asc = piece('ao_asc', 'cardio_aorta_asc', 0, iArch);
  const arch = piece('ao_arch', 'cardio_aortic_arch', iArch, iDesc);
  const desc = piece('ao_desc', 'cardio_aorta_desc', iDesc, iAbd);
  const fork = aoFork();
  const abd = piece('ao_abd', 'cardio_aorta_abd', iAbd, fork.last);
  abd.pts.push(fork.s);
  abd.r.push(fork.rS);
  asc.conn = ['aorta_root', 'ao_arch'];
  arch.conn = ['ao_asc', 'ao_desc', 'bct', 'cca_l', 'sca_l'];
  desc.conn = ['ao_arch', 'ao_abd', ...IC_LEVELS.flatMap((n) => [`ic${n}_l`, `ic${n}_r`])];
  abd.conn = ['ao_desc', 'celiac', 'sma', 'renal_a_l', 'renal_a_r', 'ima', 'ao_bif_l', 'ao_bif_r'];
  // the two arms of the division (still the aorta)
  const [al, ar] = fork.arms;
  const bifL: Vessel = { ...ves('ao_bif_l', 'cardio_aorta_abd', 'aorta', al.pts, al.r, ['ao_abd', 'ao_bif_r', 'cia_l', 'cia_r', 'ima'], 2), cones: true };
  const bifR: Vessel = { ...ves('ao_bif_r', 'cardio_aorta_abd', 'aorta', ar.pts, ar.r, ['ao_abd', 'ao_bif_l', 'cia_l', 'cia_r', 'ima'], 2), cones: true };
  return [asc, arch, desc, abd, bifL, bifR, ...intercostals(), inferiorMesenteric()];
}

/** Posterior intercostal arteries III–XI (the spaces below ribs III–XI). */
const IC_LEVELS = [3, 4, 5, 6, 7, 8, 9, 10, 11];
/** Route of one posterior intercostal artery (see intercostals()). */
interface IcRoute {
  /** Origin height on the descending aorta (m). */
  yo: number;
  /** Exit angle on the aortic wall (°, 0 = straight back, − = towards the midline). */
  ph: number;
  /** First point beyond the aortic lumen (mm). */
  ext: number;
  /** Height where it passes under the sympathetic trunk, relative to the centre of its vertebra (mm). */
  dyc: number;
  /**
   * Points on the vertebral bodies [u, du mm, θ°, g mm]: height yo + u·(yc − yo) + du, angle θ round the
   * bodies (0 = left side, 90 = front, 180 = right side), g off the bone; the last two lie under and
   * behind the sympathetic trunk.
   */
  way: [number, number, number, number][];
  /** [drop, inward] mm from the rib centreline beside the neck, at the tubercle, at the start of the costal groove. */
  nk: [number, number]; tb: [number, number]; s10: [number, number];
}
/**
 * Routes (computed with a clearance-maximising search against exact distance fields of the lungs and
 * diaphragm, the vertebrae and ribs, the sympathetic trunks and intercostal nerves, the thoracic duct and
 * the oesophagus, keeping the arteries ≥ 0.8 mm apart wall to wall and free of crossings when unrolled
 * round the vertebral column; min ≈ 3 mm). III–V leave the first centimetres of the descending aorta
 * (T4–T5 disc to the lower T5); III and IV climb in a fan to their spaces (≈ 35 and 20–26 mm), from V
 * down each leaves at the height of its own space (V ≈ 5–6 mm below its rib neck, VI–XI within ≈ 5 mm). The
 * left ones meet the left side of the bodies at θ ≈ 21–26°; the right ones reach the front of the bodies
 * at θ ≈ 63–82° and cross it behind the thoracic duct and the oesophagus to the right side.
 */
const IC: Record<string, IcRoute> = {
  ic3_l: { yo: 1.3620, ph: -27, ext: 2.0, dyc: -9.0, way: [[0.52, 5.7, 22, 3.5], [0.84, -2.4, 18, 2.6], [1.00, 0.0, -5, 1.9], [1.00, 0.0, -16, 3.7]], nk: [10.0, 4.0], tb: [6.9, 4.3], s10: [7.5, 3.4] },
  ic3_r: { yo: 1.3620, ph: -63, ext: 3.3, dyc: -9.0, way: [[0.33, 5.7, 88, 2.8], [0.44, 3.4, 95, 2.0], [0.69, 2.2, 133, 1.8], [1.00, 0.0, 180, 2.2], [1.00, 0.0, 194, 4.1]], nk: [10.0, 4.6], tb: [6.9, 4.2], s10: [7.5, 3.4] },
  ic4_l: { yo: 1.3505, ph: -25, ext: 2.0, dyc: -9.0, way: [[0.46, 1.5, 24, 3.5], [0.73, -1.9, 19, 2.3], [1.00, 0.0, -5, 2.2], [1.00, 0.0, -19, 4.9]], nk: [10.0, 3.5], tb: [6.6, 4.3], s10: [7.5, 3.8] },
  ic4_r: { yo: 1.3485, ph: -70, ext: 2.0, dyc: -8.9, way: [[0.14, 8.0, 96, 2.1], [0.72, 0.8, 130, 1.4], [0.92, -0.9, 152, 1.3], [1.00, 0.0, 180, 2.0], [1.00, 0.0, 193, 3.7]], nk: [10.0, 4.0], tb: [6.6, 4.3], s10: [7.5, 3.8] },
  ic5_l: { yo: 1.3422, ph: -22, ext: 2.8, dyc: -5.2, way: [[0.56, 1.3, 20, 3.4], [0.00, 3.5, 12, 2.1], [1.00, 0.0, -5, 2.9], [1.00, 0.0, -15, 4.3]], nk: [8.7, 5.1], tb: [6.4, 4.5], s10: [7.5, 3.7] },
  ic5_r: { yo: 1.3422, ph: -73, ext: 5.9, dyc: -4.8, way: [[0.07, 3.5, 95, 2.3], [0.50, 1.9, 108, 1.9], [0.66, 1.6, 140, 1.6], [1.00, 0.0, 167, 1.5], [1.00, 0.0, 195, 4.0]], nk: [8.7, 5.7], tb: [6.4, 4.5], s10: [7.5, 3.7] },
  ic6_l: { yo: 1.3193, ph: -21, ext: 2.3, dyc: -3.5, way: [[0.85, 0.3, 21, 3.3], [1.00, 0.0, 10, 1.9], [1.00, 0.0, -7, 2.9]], nk: [7.7, 6.8], tb: [6.6, 3.9], s10: [7.5, 3.7] },
  ic6_r: { yo: 1.3170, ph: -73, ext: 2.0, dyc: -5.1, way: [[0.04, 1.5, 97, 2.6], [0.79, -0.1, 140, 1.4], [1.00, 0.0, 173, 1.5], [1.00, 0.0, 187, 2.6]], nk: [8.5, 7.5], tb: [6.6, 4.0], s10: [7.5, 3.7] },
  ic7_l: { yo: 1.2939, ph: -23, ext: 2.0, dyc: -3.0, way: [[0.48, 0.2, 8, 2.0], [1.00, 0.0, -5, 2.6], [1.00, 0.0, -23, 5.4]], nk: [6.9, 7.5], tb: [5.6, 5.6], s10: [7.5, 3.7] },
  ic7_r: { yo: 1.2904, ph: -71, ext: 6.6, dyc: -4.9, way: [[0.85, -0.5, 85, 3.2], [0.01, 0.9, 94, 2.3], [0.02, 1.2, 114, 1.9], [1.00, 0.0, 152, 1.4], [1.00, 0.0, 199, 4.5]], nk: [8.4, 7.1], tb: [6.2, 4.7], s10: [7.5, 3.6] },
  ic8_l: { yo: 1.2662, ph: -17, ext: 2.0, dyc: -3.4, way: [[0.24, -0.3, 17, 2.6], [1.00, 0.0, -5, 2.3], [1.00, 0.0, -18, 3.9]], nk: [7.0, 7.5], tb: [5.6, 5.2], s10: [7.5, 3.6] },
  ic8_r: { yo: 1.2620, ph: -70, ext: 7.0, dyc: -6.9, way: [[0.30, -0.6, 96, 2.1], [0.12, -0.5, 100, 1.8], [0.80, -0.4, 110, 1.6], [1.00, 0.0, 146, 1.3], [1.00, 0.0, 188, 2.1]], nk: [8.9, 5.5], tb: [6.2, 4.3], s10: [7.5, 3.5] },
  ic9_l: { yo: 1.2387, ph: -16, ext: 2.5, dyc: -3.2, way: [[0.08, -1.6, 18, 2.9], [1.00, 0.0, 2, 1.9], [1.00, 0.0, -30, 6.4]], nk: [6.5, 7.5], tb: [5.0, 5.6], s10: [7.5, 3.3] },
  ic9_r: { yo: 1.2344, ph: -71, ext: 4.6, dyc: -5.5, way: [[0.85, -1.5, 92, 3.0], [0.39, -1.3, 105, 2.3], [0.94, -1.1, 145, 1.5], [1.00, 0.0, 180, 1.9], [1.00, 0.0, 193, 2.9]], nk: [7.4, 7.3], tb: [5.0, 5.7], s10: [7.5, 3.4] },
  ic10_l: { yo: 1.2084, ph: -24, ext: 4.9, dyc: -3.9, way: [[0.71, -0.5, 11, 1.5], [1.00, 0.0, -5, 1.6], [1.00, 0.0, -17, 2.6]], nk: [6.8, 7.5], tb: [5.0, 5.1], s10: [7.5, 3.1] },
  ic10_r: { yo: 1.2036, ph: -70, ext: 2.8, dyc: -6.6, way: [[0.09, -1.1, 91, 2.9], [0.92, -0.9, 99, 2.1], [0.78, -0.5, 138, 1.6], [1.00, 0.0, 177, 1.5], [1.00, 0.0, 199, 2.9]], nk: [8.1, 6.9], tb: [5.0, 5.3], s10: [7.5, 3.5] },
  ic11_l: { yo: 1.1751, ph: -15, ext: 2.0, dyc: -5.7, way: [[0.97, -0.2, 21, 2.6], [1.00, 0.0, -5, 1.6], [1.00, 0.0, -32, 4.2]], nk: [7.2, 7.5], tb: [5.7, 2.9], s10: [7.5, 1.5] },
  ic11_r: { yo: 1.1761, ph: -58, ext: 2.3, dyc: -3.8, way: [[0.95, -0.3, 68, 3.5], [0.97, -0.4, 72, 2.4], [0.27, -2.2, 117, 2.4], [1.00, 0.0, 160, 1.4], [1.00, 0.0, 196, 1.8]], nk: [7.1, 7.5], tb: [5.7, 2.9], s10: [7.5, 1.5] },
};
/** Inward offset of the artery in the costal groove (mm), by rib: the smaller lower ribs need less. */
const IC_IN: Record<number, number> = { 3: 5.0, 4: 5.0, 5: 5.0, 6: 5.0, 7: 4.9, 8: 4.8, 9: 4.6, 10: 4.5, 11: 4.6 };
/**
 * Extra groove stations [catmullRom(ribPath, 4) index, drop mm, inward mm] where a neighbour bulges against
 * the rib: the left posterior costodiaphragmatic recess reaches the inner face of rib XI.
 */
const IC_DIPS: Record<string, [number, number, number][]> = { ic11_l: [[19, 6.7, 1.4], [20, 6.6, 1.6], [21, 6.0, 2.4], [22, 4.9, 3.7]] };
/** Point `g` off the surface of the vertebral bodies at height y, angle th° (0 = left side, 90 = front, 180 = right side). */
function bodyAt(y: number, th: number, g: number): V3 {
  let i = 7;
  while (i < 19 && VERTEBRAE[i + 1].c[1] > y) i++;
  const P = (k: number) => {
    const F = vertFrame(k), t = (th * Math.PI) / 180;
    return F.P((F.v.rx + g) * Math.cos(t), y - F.v.c[1], (F.v.rz + g) * Math.sin(t));
  };
  const a = VERTEBRAE[i].c[1], b = VERTEBRAE[i + 1].c[1];
  return lerp(P(i), P(i + 1), Math.max(0, Math.min(1, (a - y) / (a - b))));
}
/**
 * Posterior intercostal arteries III–XI, both sides. Each leaves the posterior wall of the descending
 * aorta (the right one medial to the left one; III–V close together just below the end of the arch at
 * the T4–T5 disc, III and IV ascending to their spaces) and reaches the vertebral bodies. The left ones
 * run back on the left side of the bodies; the right ones cross the front of the bodies behind the
 * oesophagus and the thoracic duct, so they are the longer. Each passes medial to the sympathetic trunk
 * (between the trunk and the bone) below the ganglion of its vertebra and enters its space beside the
 * neck of the rib, where it lies in the middle of the space. From the tubercle on it rises into the
 * costal groove of the rib above (ribPath, the same centreline as the rib and the intercostal nerve):
 * from the angle of the rib ≈ 4.3 mm below and 4.5–5 mm inside the rib centreline (XI: 4.0 / 4.6 mm),
 * against the inner face of the lower border of the rib, 3.2 mm above the intercostal nerve
 * (nervous/nerves.ts: 7.5 mm below, 0.5 mm outside) — vein–artery–nerve from above, so seen from the
 * pleura the nerve shows below the artery — between the rib and the pleura, round the chest wall to the
 * costochondral junction (III–VI, where the anterior intercostal arteries take over), the start of the
 * costal arch (VII–X) or the abdominal wall (XI).
 * Lumen 1.1 mm at the ostium, 0.95 mm at the tubercle, 0.8 mm at the end.
 */
function intercostals(): Vessel[] {
  const out: Vessel[] = [];
  const mm = 0.001;
  for (const n of IC_LEVELS) {
    const v = VERTEBRAE[6 + n];
    for (const s of [1, -1]) {
      const id = `ic${n}_${s > 0 ? 'l' : 'r'}`;
      const q = IC[id];
      const yc = v.c[1] + q.dyc * mm;
      const a = aortaAtY(q.yo);
      const post = norm(perp([0, 0, -1], a.t)), left = norm(perp([1, 0, 0], a.t));
      const t = (q.ph * Math.PI) / 180;
      const d = norm(add(mul(post, Math.cos(t)), mul(left, Math.sin(t))));
      const pts: V3[] = [add(a.p, mul(d, a.r * 0.55)), add(a.p, mul(d, a.r + q.ext * mm))];
      for (const [u, du, th, g] of q.way) pts.push(bodyAt(q.yo + u * (yc - q.yo) + du * mm, th, g * mm));
      // beside the rib neck, at the tubercle, the start of the groove, then the costal groove (every
      // other sample of the rib, plus the dips)
      const D = catmullRom(ribPath(n, s), 4);
      const off = (p: V3, [dd, ii]: [number, number]): V3 => add(add(p, [0, -dd * mm, 0]), mul(norm([-p[0], 0, -(p[2] + 0.012)]), ii * mm));
      pts.push(off(D[6], q.nk));
      const nPost = pts.length;
      pts.push(off(D[8], q.tb), off(D[10], q.s10));
      const last = n >= 7 && n <= 10 ? D.length - 5 : D.length - 1;
      const groove: [number, number] = [n === 11 ? 4.0 : 4.3, IC_IN[n]];
      const dips = IC_DIPS[id] ?? [];
      for (let i = 12; i <= last; i++) {
        const dip = dips.find((x) => x[0] === i);
        if (dip) pts.push(off(D[i], [dip[1], dip[2]]));
        else if (i % 2 === 0 && !dips.some((x) => Math.abs(x[0] - i) === 1)) pts.push(off(D[i], groove));
      }
      const r = pts.map((_, i) => (i < nPost ? 0.0011 - (0.00015 * i) / nPost : 0.00095 - (0.00015 * (i - nPost)) / (pts.length - 1 - nPost)));
      out.push(ves(id, 'cardio_intercostal_a', 'arteries_small', pts, r, ['ao_desc'], 3));
    }
  }
  return out;
}

/** Length of the solid end of an intercostal artery, its bend into the cartilage, how much of its own direction it keeps there, its tip radius, the wall of its lumen (cardio.ts SYSTEMS), m. */
const TAIL = { len: 0.015, bend: 0.018, straight: 0.7, tip: 0.0005, wall: 0.0011 };
/** … of the 6th, which would run on in front of the heart and read as a branch of its coronary artery. */
const TAIL_6 = 0.012;

/**
 * The lumens of the intercostal arteries stop at the front ends of the ribs, where they stood in the open chest as cut
 * rods. A short solid tail carries each on, nearly straight, and lets it run out (longer and up along the cartilage the
 * tails stood in a row of sharp Vs; full at first: a plain cone read as a needle).
 * Ending at the joint it leaves in the direction of the artery and bends in: the corner between rib and cartilage showed as a broken line.
 */
function intercostalTails(arteries: Vessel[]): SdfNode[] {
  return arteries.map((v) => {
    const s = v.id.endsWith('_l') ? 1 : -1, n = parseInt(v.id.slice(2));
    const end = v.pts[v.pts.length - 1], r = v.r[v.r.length - 1] + TAIL.wall, whole = n === 6 ? TAIL_6 : TAIL.len;
    const D = [...catmullRom(ribPath(n, s), 4), ...catmullRom(cartilagePath(n, s), 4).slice(1)];
    // keep the artery's offset from the rib it ends at
    const from = closestOnPolyline(D, end), off = sub(end, from.p), along = tangentAt(D, Math.min(from.i, D.length - 2));
    const pts: V3[] = [end];
    let L = 0;
    for (let i = from.i + 1; i < D.length && L < whole; i++) {
      const p = add(D[i], off), q = pts[pts.length - 1], d = len(sub(p, q));
      if (d < 0.003 || dot(sub(D[i], from.p), along) <= 0) continue;
      pts.push(L + d > whole ? lerp(q, p, (whole - L) / d) : p);
      L += d;
    }
    // (the 11th rib ends free: on in the abdominal wall)
    const k = pts.length - 1;
    if (L < 0.7 * whole) pts.push(add(pts[k], mul(k ? norm(sub(pts[k], pts[k - 1])) : along, 0.7 * whole - L)));
    let line = Array.from({ length: 18 }, (_, i) => alongPolyline(pts, i / 17)), b = Math.min(17, Math.round((17 * TAIL.bend) / whole));
    const out = norm(sub(end, v.pts[v.pts.length - 2]));
    if (n < 7) line = line.map((p, i) => lerp(p, add(end, mul(out, (whole * i) / 17)), TAIL.straight));
    const c = add(end, mul(out, 0.45 * len(sub(line[b], end))));
    // (from the 7th on the artery stops short of the joint: there the cone keeps to the groove)
    if (n < 7) for (let i = 1; i < b; i++) line[i] = lerp(lerp(end, c, i / b), lerp(c, line[b], i / b), i / b);
    // (the corner between rib and cartilage, and the joint of the bend with the groove)
    for (let k = 0; k < 8; k++) line = line.map((p, i) => (i > 1 && i < 17 ? lerp(p, lerp(line[i - 1], line[i + 1], 0.5), 0.5) : p));
    let l = 0;
    const R = line.map((p, i) => { if (i) l += len(sub(p, line[i - 1])); return l; }).map((x) => r + (TAIL.tip - r) * (x / l) ** 1.7);
    return S.tube(line, R, { t: 'artery', l: v.l });
  });
}

/**
 * Inferior mesenteric artery: from the anterior-left wall at L3 (≈ 3 cm above the spur), down and to
 * the left towards the sigmoid colon, in front of the left psoas; its first ≈ 3.5 cm (routed clear of
 * the duodenum, the small intestine and the para-aortic lymph nodes).
 */
function inferiorMesenteric(): Vessel {
  const a = aortaAtY(1.032);
  const post = norm(perp([0, 0, -1], a.t)), left = norm(perp([1, 0, 0], a.t));
  const ph = (140 * Math.PI) / 180;
  const d = norm(add(mul(post, Math.cos(ph)), mul(left, Math.sin(ph))));
  const p1 = add(add(a.p, mul(d, a.r + 0.004)), [0, -0.001, 0]);
  const p2 = add(p1, [0.004, -0.010, 0.004]);
  const p3 = add(p2, [0.005, -0.010, 0.000]);
  const p4 = add(p3, [0.004, -0.010, -0.001]);
  return ves('ima', 'cardio_ima', 'arteries_small', [add(a.p, mul(d, a.r * 0.5)), p1, p2, p3, p4],
    [0.0019, 0.0018, 0.0017, 0.0016, 0.0015], ['ao_abd', 'ao_bif_l', 'ao_bif_r']);
}

// ───────────────────────────── neck & arm arteries ─────────────────────────────
const UP: V3 = [0, 1, 0];

function archBranches(): Vessel[] {
  const out: Vessel[] = [];
  // brachiocephalic trunk → right common carotid + right subclavian
  const bctBif: V3 = [-0.0200, 1.4180, 0.0300];
  out.push(ves('bct', 'cardio_bct', 'arteries', [origin([0.008, 1.362, 0.040], UP), [-0.0030, 1.3830, 0.0375], [-0.0135, 1.4030, 0.0335], bctBif],
    [0.0060, 0.0059, 0.0057, 0.0055], ['ao_arch', 'cca_r', 'sca_r']));
  // left common carotid → bifurcation at C4 (internal + external carotid)
  const lccaO = origin([0.024, 1.372, 0.018], UP);
  const cc = VESSELS.carotidL;
  const bifL: V3 = [0.0240, 1.5300, 0.0095];
  out.push(ves('cca_l', 'cardio_cca_l', 'arteries', [lccaO, [0.0240, 1.3930, 0.0165], cc[1], [0.0240, 1.4950, 0.0115], bifL],
    [0.0037, 0.0036, 0.0035, 0.0035, 0.0036], ['ao_arch', 'ica_l', 'eca_l']));
  out.push(ves('cca_r', 'cardio_cca_r', 'arteries', [bctBif, [-0.0225, 1.4350, 0.0220], mx(cc[1]), [-0.0240, 1.4950, 0.0115], mx(bifL)],
    [0.0037, 0.0036, 0.0035, 0.0035, 0.0036], ['bct', 'ica_r', 'eca_r']));
  const icaL = ves('ica_l', 'cardio_ica_l', 'arteries_small',
    [[0.0240, 1.5280, 0.0095], [0.0236, 1.5550, 0.0040], [0.0222, 1.5720, -0.0020], cc[3], [0.0195, 1.5920, -0.0100]],
    [0.0030, 0.0028, 0.0027, 0.0026, 0.0025], ['cca_l']);
  const ecaL = ves('eca_l', 'cardio_eca_l', 'arteries_small',
    [[0.0240, 1.5300, 0.0100], [0.0265, 1.5450, 0.0160], [0.0295, 1.5620, 0.0215]], [0.0024, 0.0022, 0.0019], ['cca_l']);
  out.push(icaL, ecaL, mirror(icaL, { cardio_ica_l: 'cardio_ica_r' }), mirror(ecaL, { cardio_eca_l: 'cardio_eca_r' }));
  // subclavian arteries arch over the pleural cupola, behind the internal jugular veins
  const scaTail: V3[] = [[0.0750, 1.4470, -0.0030], [0.1000, 1.4380, -0.0040], [0.1250, 1.4180, -0.0070]];
  out.push(ves('sca_l', 'cardio_sca_l', 'arteries',
    [origin([0.034, 1.370, -0.004], UP), [0.0380, 1.3950, -0.0080], [0.0440, 1.4250, -0.0080], [0.0560, 1.4430, -0.0060], ...scaTail],
    [0.0047, 0.0046, 0.0045, 0.0044, 0.0044, 0.0043, 0.0042], ['ao_arch', 'axa_l']));
  out.push(ves('sca_r', 'cardio_sca_r', 'arteries',
    [bctBif, [-0.0220, 1.4240, 0.0120], [-0.0280, 1.4300, -0.0040], [-0.0400, 1.4380, -0.0100], [-0.0580, 1.4450, -0.0080], ...scaTail.map(mx)],
    [0.0046, 0.0045, 0.0045, 0.0045, 0.0044, 0.0044, 0.0043, 0.0042], ['bct', 'axa_r']));
  return out;
}

/** Arm frame helpers (left arm). */
function armFrames() {
  const d1 = norm(sub(LIMBS.elbow, LIMBS.shoulder));
  const med1 = norm(perp([-1, 0, 0], d1));
  const ant1 = norm(perp([0, 0, 1], d1));
  const up = (t: number, m: number, a: number): V3 => add(add(lerp(LIMBS.shoulder, LIMBS.elbow, t), mul(med1, m)), mul(ant1, a));
  return { up };
}

function armArteries(): Vessel[] {
  const { up } = armFrames();
  const axa = ves('axa_l', 'cardio_axa', 'arteries', [[0.1250, 1.4180, -0.0070], [0.1450, 1.3950, -0.0060], up(0.10, 0.0300, 0.0020), up(0.20, 0.0250, 0.0040)],
    [0.0042, 0.0040, 0.0038, 0.0036], ['sca_l', 'bra_l']);
  // brachial artery: medial bicipital groove → cubital fossa (in front of the elbow joint)
  const bif: V3 = [0.2580, 1.1050, -0.0090];
  const bra = ves('bra_l', 'cardio_bra', 'arteries_small',
    [up(0.20, 0.0250, 0.0040), up(0.40, 0.0200, 0.0070), up(0.62, 0.0180, 0.0100), up(0.84, 0.0120, 0.0180), [0.2459, 1.1413, -0.0082], [0.2470, 1.1165, -0.0080], bif],
    [0.0030, 0.0028, 0.0027, 0.0026, 0.0025, 0.0025, 0.0024], ['axa_l', 'rad_l', 'uln_l']);
  // forearm arteries on the flexor (palmar) side, which faces the thigh in this pose; routed with a
  // clearance search between the radius / ulna, the median nerve and the skin
  const rad = ves('rad_l', 'cardio_rad', 'arteries_small',
    [bif, [0.2680, 1.0850, -0.0050], [0.2770, 1.0625, -0.0050], [0.2845, 1.0400, -0.0050], [0.2845, 0.9890, -0.0050], [0.2860, 0.9395, -0.0035],
      [0.2905, 0.9170, 0.0010], [0.2920, 0.8930, 0.0040], [0.2935, 0.8850, 0.0060]],
    [0.0019, 0.0018, 0.0017, 0.0016, 0.0016, 0.0015, 0.0015, 0.0015, 0.0015], ['bra_l']);
  const uln = ves('uln_l', 'cardio_uln', 'arteries_small',
    [bif, [0.2545, 1.0820, -0.0140], [0.2620, 1.0595, -0.0140], [0.2680, 1.0355, -0.0140], [0.2740, 0.9980, -0.0140], [0.2815, 0.9620, -0.0140],
      [0.2870, 0.9250, -0.0140], [0.2905, 0.8885, -0.0140], [0.2935, 0.8850, -0.0130]],
    [0.0021, 0.0020, 0.0019, 0.0018, 0.0017, 0.0016, 0.0016, 0.0016, 0.0016], ['bra_l']);
  return [axa, bra, rad, uln];
}

// ───────────────────────────── abdominal branches ─────────────────────────────
const FWD: V3 = [0, 0, 1];

function abdominalBranches(): Vessel[] {
  const out: Vessel[] = [];
  // coeliac trunk (L1) → common hepatic, splenic, left gastric
  const tri: V3 = [0.0155, 1.1090, -0.0095];
  out.push(ves('celiac', 'cardio_celiac', 'arteries', [origin([0.016, 1.110, -0.030], FWD, 0.5), [0.0160, 1.1100, -0.0170], tri],
    [0.0034, 0.0033, 0.0032], ['ao_abd', 'cha', 'splenic_a', 'lga']));
  out.push(ves('cha', 'cardio_cha', 'arteries_small', [tri, [0.0040, 1.1070, -0.0060], [-0.0090, 1.1030, -0.0020], [-0.0200, 1.0980, 0.0030]],
    [0.0024, 0.0023, 0.0022, 0.0021], ['celiac']));
  // splenic artery: along the upper border of the pancreas, in front of the left renal vessels and the
  // upper pole of the left kidney, into the hilum of the spleen
  out.push(ves('splenic_a', 'cardio_splenic_a', 'arteries_small', [tri, [0.0290, 1.1080, -0.0190], [0.0410, 1.1120, -0.0250], [0.0510, 1.1160, -0.0290], [0.0640, 1.1240, -0.0330], [0.0780, 1.1320, -0.0370], [0.0900, 1.1390, -0.0410], [0.0970, 1.1440, -0.0440]],
    [0.0024, 0.0023, 0.0022, 0.0021, 0.0021, 0.0020, 0.0019, 0.0018], ['celiac']));
  out.push(ves('lga', 'cardio_lga', 'arteries_small', [tri, [0.0180, 1.1140, -0.0060], [0.0210, 1.1180, -0.0030]],
    [0.0016, 0.0015, 0.0013], ['celiac']));
  // superior mesenteric artery: leaves at a steep angle, the left renal vein passes beneath it
  out.push(ves('sma', 'cardio_sma', 'arteries', [origin([0.0155, 1.099, -0.030], FWD, 0.5), [0.0150, 1.0920, -0.0100], [0.0135, 1.0780, 0.0060], [0.0120, 1.0550, 0.0130]],
    [0.0034, 0.0033, 0.0031, 0.0029], ['ao_abd']));
  // renal arteries (L1/L2, just below the SMA, to the hila at L1 / L1–L2): both pass in front of the
  // diaphragmatic crura, the right one behind the IVC and the right renal vein
  out.push(ves('renal_a_r', 'cardio_renal_a_r', 'arteries', [origin([0.012, 1.094, -0.028], [-1, 0, -0.25], 0.5), [-0.0040, 1.0950, -0.0305], [-0.0160, 1.0975, -0.0345], [-0.0280, 1.1000, -0.0400], [-0.0370, 1.1020, -0.0460], [-0.0440, 1.1040, -0.0525], [-0.0510, 1.1065, -0.0570], [-0.0580, 1.1090, -0.0590]],
    [0.0028, 0.0028, 0.0027, 0.0026, 0.0025, 0.0024, 0.0023, 0.0022], ['ao_abd']));
  out.push(ves('renal_a_l', 'cardio_renal_a_l', 'arteries', [origin([0.016, 1.096, -0.028], [1, 0, -0.3], 0.5), [0.0300, 1.0985, -0.0370], [0.0375, 1.1050, -0.0460], [0.0440, 1.1140, -0.0535], [0.0510, 1.1200, -0.0575], [0.0580, 1.1240, -0.0590]],
    [0.0028, 0.0028, 0.0027, 0.0026, 0.0024, 0.0023], ['ao_abd']));
  return out;
}

// ───────────────────────────── pelvis & leg arteries ─────────────────────────────
/** Leg frame helpers (left leg). */
function legFrames() {
  const d1 = norm(sub(LIMBS.knee, LIMBS.hip));
  const med1 = norm(perp([-1, 0, 0], d1));
  const ant1 = norm(perp([0, 0, 1], d1));
  const d2 = norm(sub(LIMBS.ankle, LIMBS.knee));
  const lat2 = norm(perp([1, 0, 0], d2));
  const ant2 = norm(perp([0, 0, 1], d2));
  const th = (t: number, m: number, a: number): V3 => add(add(lerp(LIMBS.hip, LIMBS.knee, t), mul(med1, m)), mul(ant1, a));
  const sh = (t: number, l: number, a: number): V3 => add(add(lerp(LIMBS.knee, LIMBS.ankle, t), mul(lat2, l)), mul(ant2, a));
  return { th, sh };
}

/**
 * Pelvic routing (computed with a clearance-maximising path search through the space left by the
 * digestive / urinary / skeleton / nervous modules, then hand-smoothed). The pelvis is crowded: small
 * intestine loops fill the front of the sacral promontory and the sigmoid colon the left iliac fossa.
 * - Arteries: the right common iliac crosses in front of the IVC origin; the left one runs behind the
 *   ileal loops. The external iliac arteries reach the inguinal ligament through the gap between the
 *   small intestine and the colon and cross the superior pubic ramus to become the femoral arteries.
 * - Veins lie posterior / medial to the arteries; the left common iliac vein passes behind the right
 *   common iliac artery (as in the body). There is no room for the external iliac veins next to the
 *   arteries over the pubic ramus, so they reach the thigh below the ramus (simplification).
 */
const CIA_BIF_L: V3 = [0.0385, 0.9650, -0.0240];
const CIA_BIF_R: V3 = [-0.0425, 0.9575, -0.0015];
const CIA_L: V3[] = [[0.0145, 0.9905, -0.0165], [0.0205, 0.9830, -0.0165], [0.0265, 0.9770, -0.0195], [0.0325, 0.9710, -0.0240], CIA_BIF_L];
const CIA_R: V3[] = [[-0.0050, 0.9920, -0.0120], [-0.0110, 0.9860, -0.0060], [-0.0185, 0.9800, -0.0015], [-0.0275, 0.9725, -0.0015], [-0.0350, 0.9650, -0.0015], CIA_BIF_R];
/** End of the external iliac artery at the inguinal ligament, over the superior pubic ramus (left). */
const EIA_END_L: V3 = [0.0730, 0.8960, 0.0505];
const EIA_L: V3[] = [CIA_BIF_L, [0.0390, 0.9545, -0.0240], [0.0415, 0.9455, -0.0235], [0.0445, 0.9365, -0.0195], [0.0450, 0.9290, -0.0120],
  [0.0455, 0.9245, -0.0030], [0.0470, 0.9230, 0.0080], [0.0510, 0.9228, 0.0165], [0.0580, 0.9225, 0.0240], [0.0655, 0.9170, 0.0315],
  [0.0700, 0.9125, 0.0375], [0.0728, 0.9065, 0.0435], EIA_END_L];
const EIA_R: V3[] = [CIA_BIF_R, [-0.0485, 0.9500, -0.0030], [-0.0515, 0.9410, -0.0015], [-0.0520, 0.9335, 0.0060], [-0.0545, 0.9265, 0.0175],
  [-0.0620, 0.9205, 0.0305], [-0.0680, 0.9125, 0.0410], [-0.0725, 0.9050, 0.0475], [-EIA_END_L[0], EIA_END_L[1], EIA_END_L[2]]];
/** Common iliac veins start inside the IVC origin. */
const IVC_ORIGIN: V3 = [-0.0230, 0.9640, -0.0245];
const CIV_L: V3[] = [[-0.0180, 0.9660, -0.0240], [-0.0095, 0.9665, -0.0240], [-0.0005, 0.9635, -0.0240], [0.0050, 0.9580, -0.0290], [0.0070, 0.9485, -0.0300]];
const CIV_R: V3[] = [[-0.0250, 0.9640, -0.0245], [-0.0275, 0.9575, -0.0270], [-0.0350, 0.9500, -0.0270]];
/** External iliac vein ends (start of the femoral vein), left side; the right is mirrored. */
const EIV_END_L: V3 = [0.0535, 0.8600, 0.0300];
const EIV_L: V3[] = [CIV_L[CIV_L.length - 1], [0.0070, 0.9380, -0.0300], [0.0100, 0.9290, -0.0285], [0.0160, 0.9230, -0.0225], [0.0220, 0.9170, -0.0165],
  [0.0280, 0.9110, -0.0105], [0.0295, 0.9020, -0.0090], [0.0300, 0.8930, -0.0030], [0.0355, 0.8870, 0.0030], [0.0415, 0.8810, 0.0090],
  [0.0475, 0.8750, 0.0150], [0.0530, 0.8690, 0.0210], EIV_END_L];
const EIV_R: V3[] = [CIV_R[CIV_R.length - 1], [-0.0395, 0.9410, -0.0270], [-0.0440, 0.9320, -0.0270], [-0.0440, 0.9215, -0.0270], [-0.0440, 0.9110, -0.0255],
  [-0.0425, 0.9035, -0.0180], [-0.0425, 0.8975, -0.0090], [-0.0425, 0.8900, 0.0000], [-0.0470, 0.8825, 0.0075], [-0.0530, 0.8765, 0.0135],
  [-0.0530, 0.8690, 0.0210], [-EIV_END_L[0], EIV_END_L[1], EIV_END_L[2]]];

/** Origin height of the deep femoral artery (≈ 4 cm below the inguinal ligament). */
const PFA_Y = 0.856;
/** Left femoral (with the deep femoral) → popliteal → tibial arteries (authored on the left, mirrored). */
function legArteries(): Vessel[] {
  const { th, sh } = legFrames();
  // starts at the inguinal ligament in front of the hip joint (mid-inguinal point)
  const fem = ves('fem_a_l', 'cardio_fem_a', 'arteries',
    [EIA_END_L, [0.0730, 0.8800, 0.0495], [0.0730, 0.8655, 0.0465], th(0.16, 0.0160, 0.0410), th(0.30, 0.0170, 0.0270), th(0.50, 0.0175, 0.0125), th(0.66, 0.0175, -0.0030), th(0.78, 0.0110, -0.0200)],
    [0.0043, 0.0043, 0.0042, 0.0042, 0.0041, 0.0040, 0.0038, 0.0036], ['eia_l', 'pop_a_l', 'pfa_l']);
  // deep femoral artery (profunda femoris), its largest branch: from the posterolateral wall ≈ 4 cm
  // below the inguinal ligament (y 0.856, the ligament at EIA_END_L 0.896) at an acute angle down and
  // back; it passes behind the femoral artery, then medially behind the femoral vein, and descends deep
  // to (behind) the adductor longus, on the adductor brevis and then the adductor magnus, converging on
  // the medial side of the femur (thigh frame of muscles/lowerLimb.ts: the longus is the superficial
  // sector at θ 268–312°, brevis and magnus the deep ones), where it ends as the last perforating artery
  // in the lower third of the thigh
  const fs = vesselSamples(fem);
  let k = 0;
  while (fs.p[k + 1][1] > PFA_Y) k++;
  const f = (fs.p[k][1] - PFA_Y) / (fs.p[k][1] - fs.p[k + 1][1]);
  const c = lerp(fs.p[k], fs.p[k + 1], f), rf = fs.r[k] + (fs.r[k + 1] - fs.r[k]) * f, tn = norm(sub(fs.p[k + 1], fs.p[k]));
  const pl = norm(perp([1, 0, -1.2], tn));
  const pfa = ves('pfa_l', 'cardio_pfa', 'arteries',
    [add(c, mul(pl, rf * 0.5)), add(add(c, mul(pl, rf + 0.003)), mul(tn, 0.006)), th(0.17, 0.0140, 0.0270), th(0.21, 0.0235, 0.0110),
      th(0.25, 0.0245, -0.0045), th(0.32, 0.0230, -0.0070), th(0.40, 0.0200, -0.0090), th(0.48, 0.0145, -0.0110), th(0.58, 0.0080, -0.0125)],
    [0.0027, 0.0027, 0.0026, 0.0025, 0.0024, 0.0023, 0.0022, 0.0020, 0.0019], ['fem_a_l']);
  // popliteal division below the knee (geom.ts forkArms): the tibioperoneal continuation (posterior
  // tibial artery) goes on almost straight, the anterior tibial artery leaves forwards and outwards
  // at ≈ 50° towards the gap above the interosseous membrane; spur at popBif, no end dome
  const popBif = sh(0.12, 0.0000, -0.0300);
  const popPrev = sh(0.06, -0.0020, -0.0320);
  const ataNext = sh(0.15, 0.0100, -0.0150), ptaNext = sh(0.22, -0.0080, -0.0220);
  const fk = forkArms(popBif, sub(popBif, popPrev), 0.0030, [
    { u: sub(ataNext, popBif), theta: (50 * Math.PI) / 180, r: 0.0021 },
    { u: sub(ptaNext, popBif), theta: (12 * Math.PI) / 180, r: 0.0022 },
  ]);
  const [fa, fp] = fk.arms;
  const pop = ves('pop_a_l', 'cardio_pop_a', 'arteries_small',
    [th(0.78, 0.0110, -0.0200), th(0.90, 0.0060, -0.0290), [LIMBS.knee[0] - 0.0030, LIMBS.knee[1], LIMBS.knee[2] - 0.0320], popPrev, fk.s],
    [0.0034, 0.0033, 0.0032, 0.0031, 0.0030], ['fem_a_l', 'pop_bif_a_l', 'pop_bif_p_l']);
  const bifA: Vessel = { ...ves('pop_bif_a_l', 'cardio_pop_a', 'arteries_small', fa.pts, fa.r, ['pop_a_l', 'pop_bif_p_l', 'ata_l', 'pta_l'], 2), cones: true };
  const bifP: Vessel = { ...ves('pop_bif_p_l', 'cardio_pop_a', 'arteries_small', fp.pts, fp.r, ['pop_a_l', 'pop_bif_a_l', 'ata_l', 'pta_l'], 2), cones: true };
  const ata = ves('ata_l', 'cardio_ata', 'arteries_small',
    [fa.pts[fa.pts.length - 1], ataNext, sh(0.19, 0.0150, 0.0000), sh(0.24, 0.0160, 0.0130), sh(0.45, 0.0145, 0.0140), sh(0.70, 0.0120, 0.0140), sh(0.88, 0.0080, 0.0170), sh(0.98, 0.0040, 0.0250)],
    [0.0021, 0.0020, 0.0019, 0.0018, 0.0017, 0.0016, 0.0015, 0.0014], ['pop_bif_a_l', 'pop_bif_p_l', 'pta_l']);
  const pta = ves('pta_l', 'cardio_pta', 'arteries_small',
    [fp.pts[fp.pts.length - 1], ptaNext, sh(0.45, -0.0090, -0.0200), sh(0.70, -0.0110, -0.0190), sh(0.90, -0.0150, -0.0180), sh(1.02, -0.0170, -0.0170)],
    [0.0022, 0.0020, 0.0019, 0.0018, 0.0017, 0.0016], ['pop_bif_a_l', 'pop_bif_p_l', 'ata_l']);
  return [fem, pfa, pop, bifA, bifP, ata, pta];
}

function iliacArteries(): Vessel[] {
  const out: Vessel[] = [];
  // from the carina level of the aortic division (their first route point lies inside the fork)
  const [al, ar] = aoFork().arms;
  const ciaL = [al.pts[al.pts.length - 1], ...CIA_L.slice(1)], ciaR = [ar.pts[ar.pts.length - 1], ...CIA_R.slice(1)];
  out.push(ves('cia_l', 'cardio_cia_l', 'arteries', ciaL, ramp(ciaL.length, CIA_R0, 0.0049), ['ao_bif_l', 'ao_bif_r', 'cia_r', 'eia_l', 'iia_l']));
  out.push(ves('cia_r', 'cardio_cia_r', 'arteries', ciaR, ramp(ciaR.length, CIA_R0, 0.0049), ['ao_bif_l', 'ao_bif_r', 'cia_l', 'eia_r', 'iia_r']));
  out.push(ves('eia_l', 'cardio_eia', 'arteries', EIA_L, ramp(EIA_L.length, 0.0046, 0.0043), ['cia_l', 'fem_a_l']));
  out.push(ves('eia_r', 'cardio_eia', 'arteries', EIA_R, ramp(EIA_R.length, 0.0046, 0.0043), ['cia_r', 'fem_a_r']));
  // internal iliac arteries: short stubs dipping posteriorly into the true pelvis
  out.push(ves('iia_l', 'cardio_iia', 'arteries', [CIA_BIF_L, [0.0340, 0.9610, -0.0285], [0.0300, 0.9575, -0.0325]], [0.0036, 0.0034, 0.0031], ['cia_l']));
  out.push(ves('iia_r', 'cardio_iia', 'arteries', [CIA_BIF_R, [-0.0470, 0.9545, -0.0050], [-0.0505, 0.9515, -0.0090]], [0.0034, 0.0032, 0.0030], ['cia_r']));
  return out;
}

// ───────────────────────────── veins ─────────────────────────────
function veins(): Vessel[] {
  const out: Vessel[] = [];
  // superior vena cava from the confluence of the brachiocephalic veins into the RA
  const svcTop: V3 = [-0.0340, 1.3770, 0.0375];
  out.push(ves('svc', 'cardio_svc', 'veins', [svcTop, [-0.0320, 1.3300, 0.0395], [-0.0310, 1.2830, 0.0390], SVC_IN],
    [0.0088, 0.0090, 0.0090, 0.0092], ['RA', 'bcv_r', 'bcv_l']));
  // internal jugular veins (venous angle at the bottom)
  const jg = VESSELS.jugularL;
  // venous angle behind the sternoclavicular joint (raised above the arch: refined VESSELS.jugularL)
  const angleL: V3 = [0.0400, 1.4100, 0.0160];
  const ijvL = ves('ijv_l', 'cardio_ijv_l', 'veins', [[0.0310, 1.6000, -0.0180], jg[3], jg[2], jg[1], [0.0380, 1.4300, 0.0090], angleL],
    [0.0042, 0.0045, 0.0050, 0.0055, 0.0058, 0.0060], ['bcv_l', 'sclv_l']);
  out.push(ijvL, mirror(ijvL, { cardio_ijv_l: 'cardio_ijv_r' }));
  const sclvL = ves('sclv_l', 'cardio_sclv_l', 'veins', [angleL, [0.0550, 1.4180, 0.0180], [0.0720, 1.4220, 0.0200], [0.0920, 1.4240, 0.0200]],
    [0.0055, 0.0052, 0.0050, 0.0048], ['ijv_l', 'bcv_l']);
  out.push(sclvL, mirror(sclvL, { cardio_sclv_l: 'cardio_sclv_r' }));
  // brachiocephalic veins: the left one crosses in front of the arch branches
  out.push(ves('bcv_l', 'cardio_bcv_l', 'veins', [angleL, [0.0300, 1.4080, 0.0300], [0.0150, 1.4040, 0.0460], [-0.0050, 1.3980, 0.0520], [-0.0220, 1.3900, 0.0480], svcTop],
    [0.0060, 0.0060, 0.0060, 0.0060, 0.0062, 0.0070], ['ijv_l', 'sclv_l', 'svc']));
  out.push(ves('bcv_r', 'cardio_bcv_r', 'veins', [mx(angleL), [-0.0390, 1.3950, 0.0260], svcTop],
    [0.0062, 0.0066, 0.0075], ['ijv_r', 'sclv_r', 'svc']));
  // inferior vena cava: iliac confluence → behind the liver (tunnels through it) → diaphragm → RA
  const iv = VESSELS.ivc;
  out.push(ves('ivc', 'cardio_ivc', 'veins', [IVC_ORIGIN, [-0.0250, 0.9850, -0.0225], [-0.0258, 1.0100, -0.0215], iv[1], iv[2], iv[3], iv[4], IVC_IN],
    [0.0095, 0.0100, 0.0102, 0.0105, 0.0108, 0.0110, 0.0110, 0.0110], ['RA', 'civ_r', 'civ_l', 'renal_v_r', 'renal_v_l', 'hv_r', 'hv_m', 'hv_l']));
  // hepatic veins open into the IVC just below the diaphragm (≈ 1.5 cm below the caval foramen),
  // fanning out into the right lobe, between the lobes and into the left lobe
  out.push(ves('hv_r', 'cardio_hepatic_v', 'veins', [[-0.0240, 1.1880, 0.0110], [-0.0450, 1.1820, 0.0110], [-0.0680, 1.1700, 0.0120]], [0.0045, 0.0040, 0.0034], ['ivc']));
  out.push(ves('hv_m', 'cardio_hepatic_v', 'veins', [[-0.0220, 1.1910, 0.0170], [-0.0300, 1.1820, 0.0330], [-0.0350, 1.1680, 0.0480]], [0.0040, 0.0036, 0.0030], ['ivc']));
  out.push(ves('hv_l', 'cardio_hepatic_v', 'veins', [[-0.0180, 1.1925, 0.0150], [-0.0040, 1.1870, 0.0270], [0.0100, 1.1780, 0.0380]], [0.0036, 0.0032, 0.0028], ['ivc']));
  // renal veins (in front of the arteries at the hila): the right one short, the left one long, down
  // and across in front of the aorta, between it and the superior mesenteric artery (≈ L2)
  out.push(ves('renal_v_r', 'cardio_renal_v_r', 'veins', [[-0.0590, 1.1080, -0.0500], [-0.0470, 1.0970, -0.0410], [-0.0390, 1.0920, -0.0330], [-0.0310, 1.0895, -0.0260], [-0.0255, 1.0885, -0.0200]],
    [0.0042, 0.0043, 0.0044, 0.0045, 0.0046], ['ivc']));
  out.push(ves('renal_v_l', 'cardio_renal_v_l', 'veins', [[0.0590, 1.1230, -0.0500], [0.0470, 1.1120, -0.0405], [0.0390, 1.1000, -0.0305], [0.0310, 1.0870, -0.0185], [0.0200, 1.0760, -0.0080], [0.0060, 1.0700, -0.0045], [-0.0110, 1.0680, -0.0090], [-0.0250, 1.0665, -0.0180]],
    [0.0040, 0.0041, 0.0041, 0.0042, 0.0042, 0.0043, 0.0044, 0.0046], ['ivc']));
  // common iliac veins (the left one crosses behind the right common iliac artery)
  out.push(ves('civ_r', 'cardio_civ_r', 'veins', CIV_R, ramp(CIV_R.length, 0.0060, 0.0056), ['ivc', 'eiv_r']));
  out.push(ves('civ_l', 'cardio_civ_l', 'veins', CIV_L, ramp(CIV_L.length, 0.0058, 0.0054), ['ivc', 'eiv_l']));
  // external iliac → femoral → popliteal veins (left authored, mirrored)
  const { th, sh } = legFrames();
  const eivL = ves('eiv_l', 'cardio_eiv', 'veins', EIV_L, ramp(EIV_L.length, 0.0050, 0.0046), ['civ_l', 'fem_v_l']);
  const eivR = ves('eiv_r', 'cardio_eiv', 'veins', EIV_R, ramp(EIV_R.length, 0.0052, 0.0046), ['civ_r', 'fem_v_r']);
  const femVL = ves('fem_v_l', 'cardio_fem_v', 'veins',
    [EIV_END_L, th(0.13, 0.0290, 0.0330), th(0.30, 0.0290, 0.0170), th(0.50, 0.0280, 0.0020), th(0.66, 0.0230, -0.0140), th(0.78, 0.0150, -0.0320)],
    ramp(6, 0.0047, 0.0045), ['eiv_l', 'pop_v_l']);
  const popVL = ves('pop_v_l', 'cardio_pop_v', 'veins',
    [th(0.78, 0.0150, -0.0320), th(0.90, -0.0040, -0.0380), [LIMBS.knee[0] + 0.0080, LIMBS.knee[1], LIMBS.knee[2] - 0.0370], sh(0.08, 0.0095, -0.0380)],
    ramp(4, 0.0042, 0.0038), ['fem_v_l']);
  out.push(eivL, eivR);
  for (const v of [femVL, popVL]) out.push(v, mirror(v, {}));
  return out;
}

// ───────────────────────────── pulmonary circulation ─────────────────────────────
/**
 * Pulmonary arteries and veins. The trunk bifurcates under the arch (T6, 3.4 cm below the carina, to
 * the left and in front of it); the lung roots lie at T5–T7 (y ≈ 1.355–1.285), each with the usual
 * order of its elements:
 *  - right: the upper lobe bronchus is the highest (eparterial); the right pulmonary artery runs
 *    level under the carina, behind the ascending aorta and the SVC and in front of the right main
 *    bronchus / bronchus intermedius, to divide at the hilum into the truncus anterior (up in front of
 *    the upper lobe bronchus) and the interlobar artery (down, lateral and behind the bronchus
 *    intermedius into the lower lobe); the superior vein is the most anterior and lies below the
 *    artery, the inferior vein is the lowest (T7) and behind it;
 *  - left: the left pulmonary artery arches over the left main / upper lobe bronchus (the highest
 *    element, in front of the left vagus), then descends behind the upper lobe bronchus and lateral
 *    to the lower lobe bronchus; the superior vein lies in front of and below the bronchus, the
 *    inferior vein lowest.
 * The heart is fixed (its atrium lies low, T8), so the veins rise from their ostia (PV_IN) up and
 * out to the hila.
 */
export const PULM = {
  rpa: [[0.0255, 1.3315, 0.0300], [0.0090, 1.3335, 0.0215], [-0.0080, 1.3315, 0.0222], [-0.0225, 1.3295, 0.0210], [-0.0340, 1.3290, 0.0162]] as V3[],
  rpaEnd: [-0.0420, 1.3285, 0.0125] as V3,
  /** truncus anterior: up in front of the upper lobe bronchus */
  rpaUp: [[-0.0445, 1.3400, 0.0170], [-0.0470, 1.3520, 0.0190], [-0.0500, 1.3680, 0.0160]] as V3[],
  /** interlobar artery: down, lateral to and behind the bronchus intermedius, into the lower lobe */
  rpaLow: [[-0.0480, 1.3170, 0.0020], [-0.0545, 1.3000, -0.0035], [-0.0625, 1.2810, -0.0065], [-0.0710, 1.2580, -0.0080]] as V3[],
  /** up and back over the left main bronchus, in front of the left vagus, under the arch */
  lpa: [[0.0410, 1.3375, 0.0275], [0.0435, 1.3445, 0.0150]] as V3[],
  lpaTop: [0.0500, 1.3455, 0.0040] as V3,
  /** down behind the upper lobe bronchus, lateral to the vagus, into the oblique fissure */
  lpaDesc: [[0.0600, 1.3430, -0.0040]] as V3[],
  lpaEnd: [0.0640, 1.3320, -0.0120] as V3,
  /** apical and posterior branches: from the descending part up, behind B1+2, lateral to the vagus */
  lpaUp: [[0.0660, 1.3560, -0.0100], [0.0700, 1.3700, -0.0160]] as V3[],
  lpaLow: [[0.0670, 1.3150, -0.0190], [0.0690, 1.2950, -0.0250], [0.0710, 1.2720, -0.0280]] as V3[],
  /** veins: hilar end first, then towards the atrium */
  pvRs: [[-0.0510, 1.3000, 0.0275], [-0.0400, 1.2960, 0.0220], [-0.0290, 1.2860, 0.0165], [-0.0175, 1.2795, 0.0115]] as V3[],
  pvRi: [[-0.0520, 1.2830, -0.0200], [-0.0400, 1.2790, -0.0130], [-0.0270, 1.2700, -0.0055], [-0.0150, 1.2600, -0.0010]] as V3[],
  pvLs: [[0.0600, 1.3200, 0.0300], [0.0500, 1.3070, 0.0230], [0.0420, 1.2970, 0.0100], [0.0345, 1.2875, 0.0020]] as V3[],
  pvLi: [[0.0520, 1.2840, -0.0220], [0.0425, 1.2775, -0.0125], [0.0345, 1.2700, -0.0045]] as V3[],
};
function pulmonary(): Vessel[] {
  const out: Vessel[] = [];
  const P = PULM;
  const bif = PT_PTS[PT_PTS.length - 1];
  out.push(ves('pt', 'cardio_pt', 'pulm_art', [add(PV, mul(PVn, -0.002)), ...PT_PTS], PT_RADII, ['RV', 'rpa', 'lpa']));
  out.push(ves('rpa', 'cardio_rpa', 'pulm_art', [bif, ...P.rpa, P.rpaEnd],
    [0.0072, 0.0071, 0.0070, 0.0069, 0.0068, 0.0067, 0.0065], ['pt', 'rpa_up', 'rpa_low']));
  out.push(ves('rpa_up', 'cardio_pa_lobar', 'pulm_art', [P.rpaEnd, ...P.rpaUp], [0.0042, 0.0039, 0.0035, 0.0032], ['rpa']));
  out.push(ves('rpa_low', 'cardio_pa_lobar', 'pulm_art', [P.rpaEnd, ...P.rpaLow], [0.0052, 0.0049, 0.0045, 0.0040, 0.0035], ['rpa']));
  // (the proximal top of the left pulmonary artery is joined to the underside of the arch by the
  // ≈ 1 cm ligamentum arteriosum, cardio.ts)
  out.push(ves('lpa', 'cardio_lpa', 'pulm_art', [bif, ...P.lpa, P.lpaTop, ...P.lpaDesc, P.lpaEnd],
    [0.0078, 0.0076, 0.0074, 0.0072, 0.0070, 0.0066], ['pt', 'lpa_up', 'lpa_low']));
  out.push(ves('lpa_up', 'cardio_pa_lobar', 'pulm_art', [P.lpaDesc[0], ...P.lpaUp], [0.0040, 0.0036, 0.0032], ['lpa']));
  out.push(ves('lpa_low', 'cardio_pa_lobar', 'pulm_art', [P.lpaEnd, ...P.lpaLow], [0.0058, 0.0054, 0.0050, 0.0046], ['lpa']));
  // four pulmonary veins from the hila into the left atrium
  out.push(ves('pv_rs', 'cardio_pv_rs', 'pulm_veins', [...P.pvRs, PV_IN.rs], [0.0050, 0.0053, 0.0055, 0.0057, 0.0058], ['LA']));
  out.push(ves('pv_ri', 'cardio_pv_ri', 'pulm_veins', [...P.pvRi, PV_IN.ri], [0.0050, 0.0053, 0.0055, 0.0057, 0.0058], ['LA']));
  out.push(ves('pv_ls', 'cardio_pv_ls', 'pulm_veins', [...P.pvLs, PV_IN.ls], [0.0050, 0.0053, 0.0055, 0.0057, 0.0058], ['LA']));
  out.push(ves('pv_li', 'cardio_pv_li', 'pulm_veins', [...P.pvLi, PV_IN.li], [0.0050, 0.0054, 0.0056, 0.0058], ['LA']));
  return out;
}

export function buildVessels(): VesselBuild {
  const vessels: Vessel[] = [
    ...aorta(),
    ...archBranches(),
    ...abdominalBranches(),
    ...iliacArteries(),
    ...veins(),
    ...pulmonary(),
  ];
  const right: Record<string, string> = {};
  for (const v of [...armArteries(), ...legArteries()]) vessels.push(v, mirror(v, right));
  // the flown aorta ends at the split point of its division (the common iliac arteries start at the
  // carina level of their arms)
  const fork = aoFork();
  const tails = intercostalTails(vessels.filter((v) => /^ic\d+_[lr]$/.test(v.id)));
  return { vessels, tails, aortaLine: [...AORTA_LINE.slice(0, fork.last + 1), fork.s] };
}
