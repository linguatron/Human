/**
 * Thoracic cage: 12 pairs of ribs, costal cartilages, sternum (manubrium, body, xiphoid process).
 * Rib centrelines are exported (ribPath) so the nervous module can route intercostal nerves.
 */
import * as S from '../../../sdf/build';
import type { CNode, SdfNode, V3 } from '../../../sdf/types';
import { catmullRom } from '../../../sdf/math';
import { TORSO } from '../../landmarks';
import { BONE, CART, add, sub, mul, norm, lerp, torsoSection, mxp, rows, cross } from './util';
import { vertFrame, thoracicTpTip } from './spine';
import { buildTrunk } from '../body/torso';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';

interface RibSpec {
  /** Costochondral junction (anterior end of the bony rib), or free tip for ribs 11–12 (left side). */
  J: V3;
  /** Costal cartilage path after J (ends at the sternum, at another cartilage, or a short cap). */
  cart: V3[];
  /** Lateral half-width of the rib centreline. */
  W: number;
  /** z of the widest point (mid-axillary line). */
  zMid: number;
  r: number;
  /**
   * Height the shaft heads for at the junction (default J[1]): the posterior and lateral arc slope down
   * along the line from the angle to it; in front of that the arc bends down further to J — the
   * anterior ends of the upper ribs slope more steeply down to their cartilages.
   */
  yArc?: number;
}

/**
 * Sternal ends of the cartilages: the 1st just below the clavicular notch of the manubrium, the 2nd at
 * the sternal angle (T4/T5 disc, y 1.364), the 3rd–6th spaced evenly along the body down to the 7th at
 * the xiphisternal joint (T9, y 1.241); each sternal end ≈ 5 mm behind the front of the sternum.
 * The costochondral junctions V–IX and the cartilages of the costal margin lie 2.5–6 mm deeper than the
 * hull alone would allow (their centrelines ≥ 11 mm under the skin: the cartilages stay out of the skin
 * and the lower border of the pectoralis major keeps its thickness over them).
 */
const RIBS: RibSpec[] = [
  { J: [0.0350, 1.4180, 0.0520], cart: [[0.0260, 1.4135, 0.0610], [0.0175, 1.4095, 0.0680]], W: 0.064, zMid: 0.008, r: 0.0050 },
  { J: [0.0520, 1.3670, 0.0690], cart: [[0.0340, 1.3655, 0.0744], [0.0165, 1.3640, 0.0763]], W: 0.104, zMid: -0.004, r: 0.0046, yArc: 1.3810 },
  { J: [0.0640, 1.3340, 0.0805], cart: [[0.0400, 1.3365, 0.0818], [0.0160, 1.3390, 0.0787]], W: 0.120, zMid: -0.008, r: 0.0046, yArc: 1.3460 },
  { J: [0.0740, 1.3030, 0.0870], cart: [[0.0450, 1.3085, 0.0880], [0.0160, 1.3150, 0.0824]], W: 0.131, zMid: -0.012, r: 0.0046, yArc: 1.3130 },
  { J: [0.0804, 1.2730, 0.0861], cart: [[0.0491, 1.2805, 0.0888], [0.0155, 1.2900, 0.0851]], W: 0.135, zMid: -0.012, r: 0.0046, yArc: 1.2810 },
  { J: [0.0848, 1.2440, 0.0872], cart: [[0.0541, 1.2525, 0.0917], [0.0150, 1.2660, 0.0880]], W: 0.137, zMid: -0.012, r: 0.0046, yArc: 1.2470 },
  { J: [0.0890, 1.2140, 0.0856], cart: [[0.0619, 1.2120, 0.0918], [0.0338, 1.2240, 0.0947], [0.0125, 1.2410, 0.0915]], W: 0.139, zMid: -0.012, r: 0.0045 },
  { J: [0.0974, 1.1810, 0.0796], cart: [[0.0857, 1.1920, 0.0862], [0.0653, 1.2105, 0.0923]], W: 0.139, zMid: -0.012, r: 0.0044 },
  { J: [0.1082, 1.1570, 0.0724], cart: [[0.0986, 1.1700, 0.0816], [0.0877, 1.1900, 0.0874]], W: 0.137, zMid: -0.012, r: 0.0042 },
  { J: [0.1170, 1.1330, 0.0600], cart: [[0.1120, 1.1470, 0.0700], [0.1010, 1.1690, 0.0825]], W: 0.132, zMid: -0.012, r: 0.0041 },
  { J: [0.1280, 1.1150, 0.0280], cart: [[0.1250, 1.1110, 0.0390]], W: 0.128, zMid: -0.014, r: 0.0039 },
  // 12th rib: short, its tip ends in the posterior abdominal wall behind the lateral border of the kidney
  { J: [0.1010, 1.1110, -0.0790], cart: [[0.1040, 1.1090, -0.0730]], W: 0.110, zMid: -0.030, r: 0.0037 },
];

/**
 * Centreline control points of rib n (1..12) on side s (+1 left, −1 right):
 * head → neck → tubercle → angle → lateral arc → costochondral junction.
 */
export function ribPath(n: number, s: number): V3[] {
  const R = RIBS[n - 1];
  const vi = 6 + n;
  const F = vertFrame(vi);
  const v = F.v;
  // head: ribs 2–10 articulate at the disc between two vertebrae (upper border of their own body)
  const headV = n === 1 || n >= 11 ? v.h * 0.2 : v.h * 0.92;
  const H = F.P(v.rx + 0.0034, headV, -v.rz * 0.42);
  const tp = thoracicTpTip(vi, 1);
  const Tb = add(add(tp, mul(F.ez, 0.0046)), mul(F.ey, -0.0012));
  const neck = lerp(H, Tb, 0.5);
  const J = R.J;
  // angle of the rib, a little lateral and behind the tubercle, under the back muscles
  const yA = H[1] - 0.004 - 0.0006 * n;
  const back = torsoSection(yA).back;
  const ax = Math.min(0.052 + 0.0018 * n, R.W * 0.62);
  const A: V3 = [ax, yA, Math.max(back + 0.0175, Tb[2] - 0.010)];
  // super-ellipse (fuller than an ellipse, like a real rib cage) through A, the widest point
  // (x = W at zMid) and the junction J
  const W = R.W;
  const e = 0.84;
  const pw = (x: number) => Math.pow(Math.max(0, x), e);
  const phA = Math.asin(Math.min(0.98, Math.pow(A[0] / W, 1 / e)));
  const Db = (R.zMid - A[2]) / pw(Math.cos(phA));
  const front = J[2] > R.zMid;
  const sJ = Math.asin(Math.min(0.999, Math.pow(J[0] / W, 1 / e)));
  const phJ = front ? Math.PI - sJ : sJ;
  const ef = 0.74; // fuller anterior quadrant
  const pf = (x: number) => Math.pow(Math.max(0, x), ef);
  const Df = front ? (J[2] - R.zMid) / pf(-Math.cos(phJ)) : Db;
  // height: along the line from the angle towards yArc, plus the bend of the anterior end (from 40 % of
  // the way along the arc — in front of the posterior axillary line — easing in to J). The posterior
  // arcs, which the scapula lies on (scapulaZ()), do not depend on the levels of the anterior ends.
  const yArc = R.yArc ?? J[1];
  const ph0 = phA + (phJ - phA) * 0.4;
  const yAt = (ph: number) => yA + (yArc - yA) * ((ph - phA) / (phJ - phA))
    + (J[1] - yArc) * Math.max(0, (ph - ph0) / (phJ - ph0)) ** 1.5;
  const E = (ph: number): V3 => [W * pw(Math.sin(ph)), yAt(ph),
    ph <= Math.PI / 2 ? R.zMid - Db * pw(Math.cos(ph)) : R.zMid + Df * pf(-Math.cos(ph))];
  const pts: V3[] = [H, neck, Tb, A];
  if (front) {
    const steps = 5;
    for (let k = 1; k < steps; k++) pts.push(E(phA + ((phJ - phA) * k) / steps));
  } else {
    // floating ribs end in the back/side: fewer samples
    for (let k = 1; k < 3; k++) pts.push(E(phA + ((phJ - phA) * k) / 3));
  }
  pts.push(J);
  // the spine is symmetric about x = 0, so the right rib is a plain mirror image
  return s > 0 ? pts : pts.map(mxp);
}

/** Cartilage path (left side) starting at the junction. */
export function cartilagePath(n: number, s: number): V3[] {
  const R = RIBS[n - 1];
  const pts = [R.J, ...R.cart];
  return s > 0 ? pts : pts.map(mxp);
}

/** Samples per control segment of the meshed rib centrelines (denser than the polylines the other modules use: no facets). */
const FINE = 8;
/**
 * The meshed centrelines of rib n and of its cartilage: the splines of ribPath() and cartilagePath(), which
 * meet at an angle at the junction J, with that corner rounded off (at most 2.2 mm off J) so that the bone
 * runs on into the cartilage. The other modules keep to the plain splines.
 */
function ribAndCartilage(n: number, s: number): { rib: V3[]; cart: V3[] } {
  const R = catmullRom(ribPath(n, s), FINE), c = cartilagePath(n, s), C = c.length >= 3 ? catmullRom(c, FINE) : c;
  const J = C[0], d0 = norm(sub(J, R[R.length - 2])), d1 = norm(sub(C[1], J));
  const half = Math.sqrt(Math.max(0, (1 - (d0[0] * d1[0] + d0[1] * d1[1] + d0[2] * d1[2])) / 2)); // sin of half the turn
  const L = Math.hypot(...sub(C[C.length - 1], J));
  const reach = Math.min(0.018, L * 0.45, 0.0044 / Math.max(half, 0.05));
  // the points `reach` before and after J, and the parabola between them
  const cutAt = (p: V3[]): { rest: V3[]; at: V3 } => {
    // (p starts at J)
    let i = 1;
    while (i < p.length - 1 && Math.hypot(...sub(p[i], J)) < reach) i++;
    const a = Math.hypot(...sub(p[i - 1], J)), b = Math.hypot(...sub(p[i], J));
    return { rest: p.slice(i), at: lerp(p[i - 1], p[i], Math.min(1, (reach - a) / (b - a))) };
  };
  const A = cutAt([...R].reverse()), B = cutAt(C);
  const bez = (t: number) => lerp(lerp(A.at, J, t), lerp(J, B.at, t), t);
  const arc = [0, 1, 2, 3, 4, 5, 6, 7, 8].map((k) => bez(k / 8));
  return { rib: [...A.rest.reverse(), ...arc.slice(0, 5)], cart: [...arc.slice(4), ...B.rest] };
}

function rib(n: number, s: number): SdfNode {
  const R = RIBS[n - 1];
  const P = ribAndCartilage(n, s).rib;
  const lab = `skel_rib_${n}`;
  const tAt = (i: number) => i / (P.length - 1);
  // radius: neck thinner, shaft full, tapering at the anterior end
  const rr = P.map((_, i) => {
    const t = tAt(i);
    return R.r * (t < 0.12 ? 0.78 + 1.8 * t : 1 - 0.1 * Math.max(0, t - 0.8));
  });
  // flattened cross-section: two tubes stacked along the local vertical — the 1st rib from its tubercle
  // on is broad and flat instead, its surfaces facing up and down (the tubes side by side across it:
  // ≈ 12 mm wide, 7 mm thick), the subclavian artery and vein crossing its upper surface; towards the
  // cartilage the section becomes as round as it
  const flat = (i: number) => (n === 1 ? Math.min(1, Math.max(0, (i / FINE - 2) / 1.5)) : 0);
  const round = (i: number) => (n === 1 ? 0 : Math.max(0, (tAt(i) - 0.88) / 0.12));
  const off = P.map((p, i): V3 => {
    const w = flat(i), up: V3 = [0, 0.0021 * (1 - 0.5 * round(i)), 0];
    if (!w) return up;
    const t = norm(sub(P[Math.min(P.length - 1, i + 1)], P[Math.max(0, i - 1)]));
    return add(mul(up, 1 - w), mul(norm([t[2], 0, -t[0]]), 0.0026 * w));
  });
  const rk = rr.map((r, i) => r * (0.82 - 0.14 * flat(i) + 0.05 * round(i)));
  const a = S.tube(P.map((p, i) => add(p, off[i])), rk, { t: BONE, l: lab });
  const b = S.tube(P.map((p, i) => sub(p, off[i])), rk, { t: BONE, l: lab });
  // the head is a small knob
  const head = S.sphere(P[0], R.r * 0.95, { t: BONE, l: lab });
  return S.smooth(0.0022, a, b, head);
}

function cartilage(n: number, s: number): SdfNode {
  const R = RIBS[n - 1];
  const pts = ribAndCartilage(n, s).cart;
  const r0 = R.r * 1.00, r1 = n <= 7 ? R.r * 0.9 : R.r * 0.75;
  // (a small flare where a true rib's cartilage meets the sternum)
  const flare = (i: number) => (n <= 7 ? 0.12 * Math.max(0, 1 - Math.hypot(...sub(pts[i], pts[pts.length - 1])) / 0.008) : 0);
  return S.tube(pts, pts.map((_, i) => (r0 + (r1 - r0) * (i / Math.max(1, pts.length - 1))) * (1 + flare(i))), { t: CART, l: 'skel_costal_cartilage' });
}

/** Manubriosternal joint (sternal angle): T4/T5 disc, level with the carina; the 2nd cartilages join here. */
export const STERNAL_ANGLE_Y = 1.364;
/** Xiphisternal joint: T9; the 7th cartilages join here. */
export const XIPHISTERNAL_Y = 1.238;

/** Sternum line → local frame. The landmark line is taken as the FRONT surface of the sternum. */
export function sternumFrame() {
  const top = TORSO.sternumTop, bot = TORSO.sternumBottom;
  const down = norm(sub(bot, top));
  const ex: V3 = [1, 0, 0];
  const ez = norm(cross(ex, mul(down, -1))); // forward
  const at = (t: number, u: number, w: number): V3 => add(add(lerp(top, bot, t), mul(ex, u)), mul(ez, w));
  return { top, bot, down, ex, ez, at };
}

function sternum(): SdfNode {
  const F = sternumFrame();
  const m = rows(F.ex, mul(F.down, -1), F.ez);
  const L = Math.hypot(...sub(F.bot, F.top));
  const yAt = (y: number) => (F.top[1] - y) / (F.top[1] - F.bot[1]);
  const tMan = yAt(STERNAL_ANGLE_Y), tXi = yAt(XIPHISTERNAL_Y);
  // (broad and thick at the clavicular notches, narrowing and thinning to the width of the body at the
  // sternal angle)
  const manubrium = S.subtract(
    S.smooth(0.006,
      S.box(F.at(tMan * 0.33, 0, -0.0055), [0.0215, tMan * L * 0.33, 0.0055], { m, round: 0.004 }),
      S.box(F.at(tMan * 0.72, 0, -0.0050), [0.0150, tMan * L * 0.28, 0.0050], { m, round: 0.004 }),
    ),
    S.sphere(F.at(-0.004, 0, -0.004), 0.0075), // jugular notch
  );
  const body = S.smooth(0.004,
    S.box(F.at((tMan + tXi) / 2, 0, -0.0050), [0.0128, ((tXi - tMan) * L) / 2, 0.0048], { m, round: 0.0035 }),
    S.ellipsoid(F.at(tMan + (tXi - tMan) * 0.62, 0, -0.0050), [0.0158, (tXi - tMan) * L * 0.33, 0.0048], { m }),
  );
  const xiphoid = S.cone(F.at(tXi + 0.004, 0, -0.0055), F.at(0.995, 0, -0.0065), 0.0060, 0.0025);
  return S.union(
    S.tag(manubrium, BONE, 'skel_manubrium'),
    S.tag(body, BONE, 'skel_sternum_body'),
    S.tag(xiphoid, CART, 'skel_xiphoid'),
  );
}

export function thorax(): SdfNode {
  const parts: SdfNode[] = [];
  for (let n = 1; n <= 12; n++) for (const s of [1, -1]) {
    parts.push(rib(n, s));
    parts.push(cartilage(n, s));
  }
  return S.union(sternum(), ...parts);
}

/** Bed of the muscles that lie on the rib cage: this far outside the rib and cartilage centrelines
 * (≈ 1.7 mm outside the bone; muscles/keepouts.ts ribCageKeepout()). */
export const CAGE_BED = 0.0055;
/**
 * Placement of the scapula (skeleton/shoulder.ts scapula(), muscles/upperLimb.ts bladeAt()), by distance
 * from the bed of the rib cage (bedAt() below) and by depth under the skin of the trunk (its signed
 * distance, the measure of the muscles' bands under the skin, muscles/util.ts band()):
 *  - the costal face of the bone lies at least SCAP_ROOM_MIN outside the bed of the rib cage (the slips
 *    of the serratus anterior between it and the ribs) and, where the back allows, SCAP_ROOM outside it
 *    (the subscapularis on the costal face as well);
 *  - its back surface lies at least SCAP_COVER under the skin: the subcutaneous layer of the muscles
 *    (muscles/util.ts INSET, 5.8 mm) and ≥ 2 mm of the trapezius and the infraspinatus over the bone.
 * Where the back is too thin for both, the bed wins: the bone never lies on the ribs.
 */
export const SCAP_ROOM = 0.0100, SCAP_ROOM_MIN = 0.0025, SCAP_COVER = 0.0088;
/** Half-thickness of the blade of the scapula (skeleton/shoulder.ts). */
export const BLADE_H = 0.0013;

/**
 * The bed of the rib cage as muscles/keepouts.ts ribCageKeepout() builds it over the ribs: tubes of radius
 * BED_R along the rib (and cartilage) centrelines and two lines interpolated across each intercostal
 * space, set BED_R − CAGE_BED inside them (radially from the axis of the cage, x = 0, z = CAGE_AX). Its
 * segments, flat: [ax, ay, az, bx, by, bz] each.
 */
const BED_R = 0.012, CAGE_AX = -0.012;
let bedSegs: Float64Array | null = null;
function bedSegments(): Float64Array {
  if (bedSegs) return bedSegs;
  const polar = (p: V3) => ({ phi: Math.atan2(p[2] - CAGE_AX, p[0]), r: Math.hypot(p[0], p[2] - CAGE_AX), y: p[1] });
  const ribs = Array.from({ length: 12 }, (_, i) => {
    const c = cartilagePath(i + 1, 1);
    return [...catmullRom(ribPath(i + 1, 1), 4).slice(3 * 4), ...(c.length >= 3 ? catmullRom(c, 4) : c).slice(1)].map(polar);
  });
  const at = (c: ReturnType<typeof polar>[], phi: number) => {
    for (let i = 1; i < c.length; i++) {
      const a = c[i - 1], b = c[i];
      if ((a.phi - phi) * (b.phi - phi) <= 0 && a.phi !== b.phi) {
        const f = (phi - a.phi) / (b.phi - a.phi);
        return { r: a.r + (b.r - a.r) * f, y: a.y + (b.y - a.y) * f };
      }
    }
    return null;
  };
  const inset = (phi: number, r: number, y: number): V3 => [(r - BED_R + CAGE_BED) * Math.cos(phi), y, CAGE_AX + (r - BED_R + CAGE_BED) * Math.sin(phi)];
  const lines: V3[][] = ribs.map((c) => c.map((q) => inset(q.phi, q.r, q.y)));
  for (let n = 0; n < 11; n++) {
    const a = ribs[n], b = ribs[n + 1];
    const lo = Math.max(Math.min(a[0].phi, a[a.length - 1].phi), Math.min(b[0].phi, b[b.length - 1].phi));
    const hi = Math.min(Math.max(a[0].phi, a[a.length - 1].phi), Math.max(b[0].phi, b[b.length - 1].phi));
    for (const f of [1 / 3, 2 / 3]) {
      const pts: V3[] = [];
      const steps = Math.max(2, Math.ceil((hi - lo) / 0.035));
      for (let k = 0; k <= steps; k++) {
        const phi = lo + ((hi - lo) * k) / steps;
        const p = at(a, phi), q = at(b, phi);
        if (p && q) pts.push(inset(phi, p.r + (q.r - p.r) * f, p.y + (q.y - p.y) * f));
      }
      if (pts.length >= 2) lines.push(pts);
    }
  }
  const out: number[] = [];
  for (const l of lines) for (let i = 1; i < l.length; i++) out.push(...l[i - 1], ...l[i]);
  return (bedSegs = Float64Array.from(out));
}

/** Segments of the bed by 8 mm cell: those whose bounding box lies within BED_REACH of the cell (built on demand). */
const BED_CELL = 0.008, BED_REACH = 0.035;
const bedCells = new Map<number, Int32Array>();
function cellSegs(i: number, j: number, k: number): Int32Array {
  const key = ((i + 512) * 1024 + (j + 512)) * 1024 + (k + 512);
  let c = bedCells.get(key);
  if (c) return c;
  const s = bedSegments(), lo = [i * BED_CELL, j * BED_CELL, k * BED_CELL], out: number[] = [];
  for (let q = 0; q < s.length; q += 6) {
    let g2 = 0;
    for (let a = 0; a < 3; a++) {
      const mn = Math.min(s[q + a], s[q + 3 + a]), mx = Math.max(s[q + a], s[q + 3 + a]);
      const g = Math.max(0, mn - (lo[a] + BED_CELL), lo[a] - mx);
      g2 += g * g;
    }
    if (g2 <= BED_REACH * BED_REACH) out.push(q);
  }
  bedCells.set(key, (c = Int32Array.from(out)));
  return c;
}

/**
 * Distance of p from the bed of the rib cage (negative inside it) and the outward normal there — exact
 * within BED_REACH − BED_R (23 mm) of it, farther a lower bound: enough for the placement (≤ 15 mm off
 * the bed) and for tracing towards it.
 */
function bedAt(p: V3): { d: number; n: V3 } {
  const s = bedSegments(), L = cellSegs(Math.floor(p[0] / BED_CELL), Math.floor(p[1] / BED_CELL), Math.floor(p[2] / BED_CELL));
  let best = BED_REACH * BED_REACH, cx = 0, cy = 0, cz = -1;
  for (let m = 0; m < L.length; m++) {
    const i = L[m];
    const ax = s[i], ay = s[i + 1], az = s[i + 2], ux = s[i + 3] - ax, uy = s[i + 4] - ay, uz = s[i + 5] - az;
    const wx = p[0] - ax, wy = p[1] - ay, wz = p[2] - az;
    const uu = ux * ux + uy * uy + uz * uz;
    const t = uu > 0 ? Math.max(0, Math.min(1, (wx * ux + wy * uy + wz * uz) / uu)) : 0;
    const dx = wx - ux * t, dy = wy - uy * t, dz = wz - uz * t, d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best) { best = d2; cx = dx; cy = dy; cz = dz; }
  }
  const r = Math.sqrt(best), nl = Math.hypot(cx, cy, cz);
  return { d: r - BED_R, n: [cx / nl, cy / nl, cz / nl] };
}

/**
 * z where the surface `d` outside the bed of the rib cage crosses the line (x, y, ·) at the back, traced
 * forwards from behind the body (its outermost crossing); null where the line passes it (round the side
 * of the cage) — every point of the line behind z = −2 cm is then ≥ d off the bed.
 */
function bedBackZ(x: number, y: number, d: number): number | null {
  let z = -0.25;
  for (let i = 0; i < 200 && z < -0.02; i++) {
    const e = bedAt([x, y, z]).d - d;
    if (e < 2e-5) return z;
    z += e;
  }
  return null;
}

let trunkHull: CNode | null = null;
const hull = (): CNode => (trunkHull ??= compile(buildTrunk(), { tissue: () => 0, label: () => 0 }));

/** z of the skin of the back on the line (x, y, ·), traced forwards from behind the body (the trunk of the body hull). */
function backSkinZ(x: number, y: number): number {
  const H = hull();
  let z = -0.25;
  for (let i = 0; i < 400 && z < 0.05; i++) {
    const d = evalD(H, x, y, z);
    if (d < 2e-5) return z;
    z += Math.max(d * 0.85, 1e-4);
  }
  return z;
}

/** z on the line (x, y, ·) where the depth under the skin of the back (−SDF of the trunk) reaches `depth`. */
function skinDepthZ(x: number, y: number, depth: number): number {
  const H = hull();
  const f = (z: number) => evalD(H, x, y, z) + depth;
  const z0 = backSkinZ(x, y);
  let lo = z0, hi = z0;
  for (let k = 0; k < 120; k++) {
    hi = lo + 0.0005;
    if (f(hi) <= 0) break;
    lo = hi;
  }
  if (f(hi) > 0) return hi;
  for (let k = 0; k < 12; k++) { const m = (lo + hi) / 2; if (f(m) <= 0) hi = m; else lo = m; }
  return hi;
}

const limMemo = new Map<string, { pref: number | null; near: number | null; skin: number }>();
/** The placement of a bone point at (x, y) reaching h round it: preferred, nearest to the bed and nearest to the skin z. */
function limits(x: number, y: number, h: number) {
  const key = `${x.toFixed(6)},${y.toFixed(6)},${h.toFixed(6)}`;
  let L = limMemo.get(key);
  if (!L) {
    L = { pref: bedBackZ(x, y, SCAP_ROOM + h), near: bedBackZ(x, y, SCAP_ROOM_MIN + h), skin: skinDepthZ(x, y, SCAP_COVER + h) };
    limMemo.set(key, L);
  }
  return L;
}

/**
 * z of a point of the scapula at (x, y) (left side) whose bone reaches `h` round it (the half-thickness of
 * the blade, the radius of a border): SCAP_ROOM off the bed — or `lift` further back, a border that rises
 * off the curved cage —, never closer to the skin than SCAP_COVER, never closer to the bed than
 * SCAP_ROOM_MIN (the limits above).
 */
export function scapulaZ(x: number, y: number, h: number, lift = 0): number {
  const L = limits(x, y, h);
  const z = L.pref === null ? L.skin : Math.max(L.pref - lift, L.skin);
  return L.near === null ? z : Math.min(z, L.near);
}

/** A point of the scapula reaching `h` round it moved (along z) within the limits of scapulaZ(). */
export function scapulaFit(p: V3, h: number): V3 {
  return scapulaClear([p[0], p[1], Math.max(p[2], limits(p[0], p[1], h).skin)], h);
}

/**
 * p moved, where it lies closer, SCAP_ROOM_MIN + h off the bed of the rib cage: out along its normal
 * (round the side of the cage too, where a line along z would graze it).
 */
export function scapulaClear(p: V3, h: number): V3 {
  let q = p;
  for (let k = 0; k < 4; k++) {
    const b = bedAt(q), e = SCAP_ROOM_MIN + h - b.d;
    if (e <= 1e-5) break;
    q = [q[0] + b.n[0] * (e + 1e-5), q[1] + b.n[1] * (e + 1e-5), q[2] + b.n[2] * (e + 1e-5)];
  }
  return q;
}

/** z of the centre plane of the blade of the scapula at (x, y) (left side; scapulaZ() with the blade's half-thickness). */
export function bladeZ(x: number, y: number): number {
  return scapulaZ(x, y, BLADE_H);
}
