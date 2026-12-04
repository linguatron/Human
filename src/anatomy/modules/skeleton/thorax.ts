/**
 * Thoracic cage: 12 pairs of ribs, costal cartilages, sternum (manubrium, body, xiphoid process).
 * Rib centrelines are exported (ribPath) so the nervous module can route intercostal nerves.
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import { catmullRom } from '../../../sdf/math';
import { TORSO } from '../../landmarks';
import { BONE, CART, add, sub, mul, norm, lerp, torsoSection, mxp, rows, cross } from './util';
import { vertFrame, thoracicTpTip } from './spine';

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
}

const RIBS: RibSpec[] = [
  { J: [0.0350, 1.4210, 0.0520], cart: [[0.0260, 1.4175, 0.0590], [0.0175, 1.4140, 0.0625]], W: 0.064, zMid: 0.008, r: 0.0050 },
  { J: [0.0520, 1.3810, 0.0690], cart: [[0.0340, 1.3795, 0.0725], [0.0165, 1.3780, 0.0735]], W: 0.104, zMid: -0.004, r: 0.0046 },
  { J: [0.0640, 1.3460, 0.0805], cart: [[0.0400, 1.3490, 0.0810], [0.0160, 1.3520, 0.0770]], W: 0.120, zMid: -0.008, r: 0.0046 },
  { J: [0.0740, 1.3130, 0.0870], cart: [[0.0450, 1.3190, 0.0870], [0.0160, 1.3260, 0.0805]], W: 0.131, zMid: -0.012, r: 0.0046 },
  { J: [0.0820, 1.2810, 0.0880], cart: [[0.0500, 1.2890, 0.0900], [0.0155, 1.2990, 0.0840]], W: 0.135, zMid: -0.012, r: 0.0046 },
  { J: [0.0880, 1.2470, 0.0910], cart: [[0.0560, 1.2560, 0.0950], [0.0150, 1.2700, 0.0875]], W: 0.137, zMid: -0.012, r: 0.0046 },
  { J: [0.0930, 1.2140, 0.0900], cart: [[0.0650, 1.2120, 0.0970], [0.0350, 1.2240, 0.0985], [0.0125, 1.2410, 0.0915]], W: 0.139, zMid: -0.012, r: 0.0045 },
  { J: [0.1010, 1.1810, 0.0830], cart: [[0.0890, 1.1920, 0.0900], [0.0680, 1.2105, 0.0965]], W: 0.139, zMid: -0.012, r: 0.0044 },
  { J: [0.1090, 1.1570, 0.0730], cart: [[0.1000, 1.1700, 0.0830], [0.0900, 1.1900, 0.0900]], W: 0.137, zMid: -0.012, r: 0.0042 },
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
  const yAt = (ph: number) => yA + (J[1] - yA) * ((ph - phA) / (phJ - phA));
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

function rib(n: number, s: number): SdfNode {
  const R = RIBS[n - 1];
  const P = catmullRom(ribPath(n, s), 4);
  const lab = `skel_rib_${n}`;
  // radius: neck thinner, shaft full, tapering at the anterior end
  const rr = P.map((_, i) => {
    const t = i / (P.length - 1);
    return R.r * (t < 0.12 ? 0.78 + 1.8 * t : 1 - 0.1 * Math.max(0, t - 0.8));
  });
  // flattened cross-section: two tubes stacked along the local vertical
  const up: V3 = [0, 0.0021, 0];
  const a = S.tube(P.map((p) => add(p, up)), rr.map((r) => r * 0.82), { t: BONE, l: lab });
  const b = S.tube(P.map((p) => sub(p, up)), rr.map((r) => r * 0.82), { t: BONE, l: lab });
  // the head is a small knob
  const head = S.sphere(P[0], R.r * 0.95, { t: BONE, l: lab });
  return S.smooth(0.0022, a, b, head);
}

function cartilage(n: number, s: number): SdfNode {
  const R = RIBS[n - 1];
  const P = cartilagePath(n, s);
  const pts = P.length >= 3 ? catmullRom(P, 4) : P;
  const r0 = R.r * 0.92, r1 = n <= 7 ? R.r * 0.9 : R.r * 0.75;
  return S.tube(pts, pts.map((_, i) => r0 + (r1 - r0) * (i / Math.max(1, pts.length - 1))), { t: CART, l: 'skel_costal_cartilage' });
}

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
  const tMan = yAt(1.378), tXi = yAt(1.238);
  const manubrium = S.subtract(
    S.smooth(0.004,
      S.box(F.at(tMan * 0.5, 0, -0.0055), [0.0215, (tMan * L) / 2, 0.0055], { m, round: 0.004 }),
      S.box(F.at(tMan * 0.78, 0, -0.0055), [0.0150, tMan * L * 0.22, 0.0052], { m, round: 0.004 }),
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

let backTable: { y: number; x: number; z: number }[][] | null = null;

/**
 * z of the posterior rib-cage surface (rib centrelines, left side) at (x, y), for placing the scapula.
 * Interpolates between the two ribs that bracket y at the given lateral position x.
 */
export function ribcageBackZ(x: number, y: number): number {
  if (!backTable) {
    backTable = [];
    for (let n = 1; n <= 10; n++) {
      // posterior arcs only (behind the mid-axillary line): the scapula never lies over the lateral/front parts
      const P = catmullRom(ribPath(n, 1), 6).filter((p) => p[2] < -0.02);
      backTable.push(P.map((p) => ({ x: p[0], y: p[1], z: p[2] })));
    }
  }
  // per rib: point on its posterior arc closest in x
  const hits = backTable.map((pts) => {
    let best = pts[0];
    for (const p of pts) if (Math.abs(p.x - x) < Math.abs(best.x - x)) best = p;
    return best;
  }).filter((h) => Math.abs(h.x - x) < 0.01);
  if (!hits.length) return -0.1;
  hits.sort((a, b) => b.y - a.y);
  if (y >= hits[0].y) return hits[0].z;
  for (let i = 1; i < hits.length; i++) {
    if (y >= hits[i].y) {
      const t = (y - hits[i].y) / (hits[i - 1].y - hits[i].y);
      // the outer surface between ribs is convex: take the more posterior of the two plus interpolation
      return Math.min(hits[i].z + (hits[i - 1].z - hits[i].z) * t, Math.max(hits[i].z, hits[i - 1].z));
    }
  }
  return hits[hits.length - 1].z;
}
