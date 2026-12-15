/**
 * Cheap keep-out volumes for the body cavities next to the muscles (left side; symmetric shapes are
 * mirrored with the muscles). The muscles subtract them (grown by CLEARANCE) where they come close.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { catmullRom } from '../../../sdf/math';
import { URINARY, CLEARANCE, spinalCordPath } from '../../landmarks';
import { ribPath, cartilagePath, sternumFrame, STERNAL_ANGLE_Y, XIPHISTERNAL_Y } from '../skeleton/thorax';
import { rows, slabBox } from '../skeleton/util';
import { clavicle, scapulaBlade } from '../skeleton/shoulder';
import { segsAlong, mul, add, type Seg } from './util';
import { intercostalNervePaths } from './channels';

/**
 * Lesser pelvis: the space inside the pelvic ring (bladder, ureters, rectum, internal iliac vessels,
 * sacral plexus) that the adductors, gracilis, obturator region and iliopsoas must not enter.
 */
export function pelvisKeepout(): SdfNode {
  const b = URINARY.bladder;
  // pelvic part of the ureter (digestive/urinary.ts ureterPath, lower course to the bladder)
  const ur: [number, number, number][] = [[0.0470, 0.9320, -0.0480], [0.0540, 0.9060, -0.0440], [0.0500, 0.8850, -0.0240], [0.0320, 0.8740, 0.0000], [0.0190, 0.8690, 0.0140]];
  const ureter = ur.slice(1).map((p, i) => S.capsule(ur[i], p, 0.0025 + CLEARANCE + 0.0015));
  return S.union(
    S.ellipsoid([0, 0.920, -0.008], [0.056, 0.080, 0.080]),
    // the pelvic inlet above the superior pubic rami, where loops of the ileum lie (pectineus, adductors;
    // digestive/layout.ts: the lowest loop reaches y ≈ 0.905 beside the iliopsoas)
    S.ellipsoid([0, 0.940, 0.040], [0.070, 0.045, 0.045]),
    S.ellipsoid([0.052, 0.924, 0.050], [0.034, 0.024, 0.030]),
    S.sphere(b.center, b.radius + 0.0025 + CLEARANCE),
    ...ureter,
  );
}

/**
 * The left clavicle grown by 0.5 mm: the pectoralis major, whose band under the skin passes through the
 * subcutaneous clavicle, arises from its front and lies below it, never inside it.
 */
export function clavicleKeepout(): SdfNode {
  return (clavNode ??= S.offset(clavicle(), 0.0005));
}
let clavNode: SdfNode | null = null;

/**
 * The space on the costal side of the blade of the left scapula (skeleton/shoulder.ts scapulaBlade()):
 * one slab per plate of the blade, from `start` in front of the plate's centre plane to `depth` in front of it,
 * towards the ribs (with start 0 the back face of the slabs lies inside the bone, under its back surface),
 * the outermost slabs moved `edge` beyond the borders of the blade (negative: short of them). Built once
 * per (depth, edge, start).
 *  - The sheets of the back (trapezius, latissimus, infraspinatus) are carved by it from the costal face of
 *    the blade on: they lie behind the blade, never on its costal side, where the subscapularis and the
 *    serratus anterior lie. (Carved from the centre plane, they were cut down to the 2–3 mm between the
 *    skin band and the blade along the medial border, where the blade lies closest to the skin, and the
 *    trapezius broke up there into holes at coarse levels of detail.)
 *  - The body of the subscapularis is (part of) it: it fills the subscapular fossa.
 */
export function scapulaCostal(depth: number, edge: number, start = 0): SdfNode {
  const key = `${depth},${edge},${start}`;
  let n = costalMemo.get(key);
  if (n) return n;
  const B = scapulaBlade();
  const out: SdfNode[] = [];
  // (one slab per plate of the bone, on its own centre plane: a slab over several plates lies off the
  // curved blade — 2 × 2 plates up to 2 mm in front of it at their middle, and the sheets of the back
  // filled the gap there, in front of the costal face)
  B.cells.forEach((q, k) => {
    const i = Math.floor(k / B.M), j = k % B.M;
    // (grown — or shrunk — at the medial and lateral borders, the inferior angle and the superior border)
    const e0 = j === 0 ? edge : 0, e1 = j === B.M - 1 ? edge : 0, f0 = i === 0 ? edge : 0, f1 = i === B.N - 1 ? edge : 0;
    const c = add(add(q.c, mul(q.n, (start + depth) / 2)), add(mul(q.u, (e1 - e0) / 2), mul(q.v, (f1 - f0) / 2)));
    out.push(slabBox(c, q.n, q.v, q.hv + (f0 + f1) / 2, q.hu + (e0 + e1) / 2, (depth - start) / 2, 0.0008));
  });
  n = S.union(...out);
  costalMemo.set(key, n);
  return n;
}
const costalMemo = new Map<string, SdfNode>();

/**
 * The diaphragm where it lies against the posterior and lateral thoracic wall (respiratory/thorax.ts
 * chestWall(): the sheet's mid-surface follows this wall from its costal origin up) grown by half the
 * sheet, the clearance and a margin; only from y = 1.04 up (below it the abdominal wall begins).
 */
export function diaphragmKeepout(): SdfNode {
  // (one node: the groups that carve it and share a skin clip are pooled under one copy of the clip)
  return (diaNode ??= buildDiaphragmKeepout());
}
let diaNode: SdfNode | null = null;
function buildDiaphragmKeepout(): SdfNode {
  const grow = 0.0025 + CLEARANCE + 0.0015;
  const wall = S.smoothInter(0.015,
    S.box([0, 1.15, -0.105], [0.122 + grow, 0.25, 0.1915 + grow], { round: 0.085 }),
    S.ellipsoid([0, 1.13, 0.0], [0.137 + grow, 0.30 + grow, 0.110 + grow]));
  return S.inter(wall, S.plane([0, -1, 0], -1.040), S.plane([0, 1, 0], 1.300));
}

/**
 * diaphragmKeepout() for the muscles of the back: only in front of the most posterior point of the
 * diaphragm (z ≈ −0.101 beside the spine at y ≈ 1.13; respiratory/thorax.ts) grown by the clearance
 * and a margin. The wall above reaches the skin of the back at the lumbar level (its ellipsoid is
 * 0.11 deep), so the whole keep-out would carve away the erector spinae and the thoracolumbar fascia
 * there (a window onto the lumbar vertebrae).
 */
export function backDiaphragmKeepout(): SdfNode {
  // (inside where z > −(0.1010 + clearance + 1 mm))
  return S.inter(diaphragmKeepout(), S.plane([0, 0, -1], 0.1010 + CLEARANCE + 0.0010));
}

/**
 * The spinal canal corridor (landmarks.ts CORRIDORS 'spinal_canal': the cord path, r = 9 mm) grown by
 * the clearance, as corridor segments: the back muscles at the base of the neck come within 2 cm of
 * the canal under the thin skin there.
 */
export function spinalCanalSegs(): Seg[] {
  return segsAlong(spinalCordPath(), 0.009 + CLEARANCE + 0.0005, 0.002);
}

/** Outer surface of the rib-cage bed (ribCageKeepout()) from the rib / cartilage centrelines (m). */
export const CAGE_OUT = 0.0055;
/** ... and from the front surface of the sternum. */
const STERNUM_OUT = 0.0005;
/** ... and from the centreline of the intercostal nerves (their radius 1.1 mm + 1.3 mm). */
const NERVE_OUT = 0.0024;

/**
 * The rib cage as the bed of the muscles that lie on it (assemble() `floor`: the pectoralis major and
 * minor, the subclavius, the serratus anterior, the latissimus dorsi and the other sheets of the back,
 * the teres major and the subscapularis): they lie entirely outside it — between them and the pleura
 * only the ribs and the intercostal muscles. One node for all of them (built once: the groups that share
 * a skin clip and this floor are pooled under one copy of the clip, util.ts sharedClips()).
 * Its outer surface runs CAGE_OUT outside the rib and cartilage centrelines (skeleton/thorax.ts ribPath(),
 * cartilagePath(): ≈ 1.3 mm outside the bone, outside the intercostal nerves), bridged across each
 * intercostal space by two lines interpolated between its ribs, and STERNUM_OUT in front of the sternum;
 * it follows the ribs wherever the skeleton moves them. Built (left side) as capsules of radius 12 mm
 * along these lines, set 12 mm − CAGE_OUT inside them: between two lines ≤ 14 mm apart the surface sags
 * < 2.2 mm, so it stays ≥ 3.3 mm outside the surface through the rib centrelines everywhere. One more
 * line runs along each intercostal nerve (channels.ts intercostalNervePaths()) NERVE_OUT outside it: the
 * lower ones (T10–T12) lie 1.5–3 mm outside their ribs, close under the latissimus dorsi at the back.
 */
export function ribCageKeepout(): SdfNode {
  return (cageNode ??= buildRibCage());
}
let cageNode: SdfNode | null = null;

/** Axis of the rib cage for the polar coordinates below (x = 0, z = CAGE_AXIS; trunk.ts ribOut(), nervous intercostals). */
export const CAGE_AXIS = -0.012;
/** A point in polar coordinates round the axis of the rib cage: angle (0 lateral, +π/2 front), radius, height. */
export interface Polar { phi: number; r: number; y: number }
export const toPolar = (p: V3): Polar => ({ phi: Math.atan2(p[2] - CAGE_AXIS, p[0]), r: Math.hypot(p[0], p[2] - CAGE_AXIS), y: p[1] });
export const fromPolar = (phi: number, r: number, y: number): V3 => [r * Math.cos(phi), y, CAGE_AXIS + r * Math.sin(phi)];

/**
 * The centreline of each left rib (1–12) from its angle (lateral to the back muscles) to the end of its
 * cartilage, in polar coordinates, on the splines the bones are built on (skeleton/thorax.ts rib(),
 * cartilage(): 4 points per segment). Built once.
 */
export function ribLines(): Polar[][] {
  return (linesMemo ??= Array.from({ length: 12 }, (_, i) => {
    const c = cartilagePath(i + 1, 1);
    return [...catmullRom(ribPath(i + 1, 1), 4).slice(3 * 4), ...(c.length >= 3 ? catmullRom(c, 4) : c).slice(1)].map(toPolar);
  }));
}
let linesMemo: Polar[][] | null = null;

/**
 * As ribLines(), from the tubercle of each rib on (the external intercostals reach back to the
 * tubercles, medial to the angles). Built once.
 */
export function icLines(): Polar[][] {
  return (icMemo ??= Array.from({ length: 12 }, (_, i) => {
    const c = cartilagePath(i + 1, 1);
    return [...catmullRom(ribPath(i + 1, 1), 4).slice(2 * 4), ...(c.length >= 3 ? catmullRom(c, 4) : c).slice(1)].map(toPolar);
  }));
}
let icMemo: Polar[][] | null = null;

/** Radius and height of a rib line (ribLines()) at polar angle phi (null where it does not reach). */
export function lineAt(c: Polar[], phi: number): { r: number; y: number } | null {
  for (let i = 1; i < c.length; i++) {
    const a = c[i - 1], b = c[i];
    if ((a.phi - phi) * (b.phi - phi) <= 0 && a.phi !== b.phi) {
      const f = (phi - a.phi) / (b.phi - a.phi);
      return { r: a.r + (b.r - a.r) * f, y: a.y + (b.y - a.y) * f };
    }
  }
  return null;
}

function buildRibCage(): SdfNode {
  const R = 0.012, AX = CAGE_AXIS;
  const polar = toPolar;
  const ribs = ribLines();
  const at = lineAt;
  // (line points moved in by R − CAGE_OUT along the horizontal outward normal)
  const inset = (phi: number, r: number, y: number): V3 => [(r - R + CAGE_OUT) * Math.cos(phi), y, AX + (r - R + CAGE_OUT) * Math.sin(phi)];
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
  // the intercostal nerves from the angles of their ribs on, on the spline their tubes are built on
  // (nervous/nerves.ts: 3 points per segment; control points [exit, tubercle, angle, …])
  for (const nv of intercostalNervePaths()) {
    lines.push(catmullRom(nv, 3).slice(2 * 3).map(polar).map((q) => inset(q.phi, q.r + NERVE_OUT - CAGE_OUT, q.y)));
  }
  // tubes of radius R along the lines (Douglas–Peucker within 0.6 mm: the tube covers the line ≤ 0.6 mm
  // beyond it) — the solid of a chain of capsules, one leaf per 6 segments — cut into pieces of ≤ 6
  // segments, so that a group's copy of the floor keeps only the pieces near it (util.ts floorNear())
  const tubes = lines.flatMap((pts) => {
    const sg = segsAlong(pts, R - 0.0006, 0.0006);
    const v = [sg[0].a, ...sg.map((g) => g.b)];
    const out: SdfNode[] = [];
    for (let i = 0; i < v.length - 1; i += 6) out.push(S.tube(v.slice(i, i + 7), R));
    return out;
  });
  // the sternum: its front surface (the TORSO line) + STERNUM_OUT, as deep slabs within its borders
  const F = sternumFrame();
  const m = rows(F.ex, mul(F.down, -1), F.ez);
  const L = Math.hypot(F.bot[0] - F.top[0], F.bot[1] - F.top[1], F.bot[2] - F.top[2]);
  const tOf = (y: number) => (F.top[1] - y) / (F.top[1] - F.bot[1]);
  const slab = (t0: number, t1: number, hw: number) =>
    S.box(F.at((t0 + t1) / 2, 0, STERNUM_OUT - 0.015), [hw, ((t1 - t0) * L) / 2, 0.015], { m });
  const sternum = S.union(slab(0, tOf(STERNAL_ANGLE_Y), 0.019), slab(tOf(STERNAL_ANGLE_Y), tOf(XIPHISTERNAL_Y), 0.012));
  return S.union(...tubes, sternum);
}

/**
 * The inner face of the intercostal muscles (trunk.ts externalIntercostals()): a smooth surface `out`
 * outside the rib and cartilage centrelines of ribs 1–10 (icLines(): from the tubercles to the ends of the
 * cartilages) and the middle line of each space between them, built as tubes of radius 25 mm along these
 * lines set 25 mm − `out` in along the normal of the cage there (the plane of the line's course and of
 * the way across the space), each space (its two ribs and its middle line) in a smooth union of radius
 * `k`; the spaces meet in a hard union along their common rib. Seen from the pleura it is one smooth
 * surface (ribs alone left the wide first space open and creased the others in the middle; an inset
 * radial from the axis of the cage set the tubes too far out where the cage slopes, at the top, and
 * where the cartilages run in towards the sternum). Built once per (out, k).
 */
export function intercostalFace(out: number, k: number): SdfNode {
  const key = `${out},${k}`;
  let n = faceMemo.get(key);
  if (n) return n;
  const R = 0.025, L = icLines();
  const P3 = (q: { phi: number; r: number; y: number }): V3 => fromPolar(q.phi, q.r, q.y);
  // a line (polar points) and the way across the space at each point (3D) → a tube set in along the normal
  const tube = (c: { phi: number; r: number; y: number }[], across: (q: Polar) => V3 | null): SdfNode => {
    let N: V3 = [1, 0, 0];
    const pts = c.map((q, i) => {
      const p = P3(q), t1 = sub3(P3(c[Math.min(c.length - 1, i + 1)]), P3(c[Math.max(0, i - 1)])), t2 = across(q);
      if (t2) {
        const m = cross3(t1, t2), l = Math.hypot(m[0], m[1], m[2]);
        if (l > 1e-9) {
          const radial: V3 = [Math.cos(q.phi), 0, Math.sin(q.phi)];
          const sgn = m[0] * radial[0] + m[2] * radial[2] < 0 ? -1 : 1;
          N = [(sgn * m[0]) / l, (sgn * m[1]) / l, (sgn * m[2]) / l];
        }
      }
      return add(p, mul(N, -(R - out)));
    });
    // (straight on 20 mm past both ends: the rounded end caps of the tubes showed through the sheet's
    // ends as a row of domes, one per space, beside the spine and the sternum)
    const ext = (a: V3, b: V3): V3 => { const d = sub3(a, b), l = Math.hypot(d[0], d[1], d[2]) || 1; return add(a, mul(d, 0.020 / l)); };
    if (pts.length >= 2) pts.unshift(ext(pts[0], pts[1])), pts.push(ext(pts[pts.length - 1], pts[pts.length - 2]));
    const sg = segsAlong(pts, R - 0.0008, 0.0008);
    const v = [sg[0].a, ...sg.map((g) => g.b)];
    const t: SdfNode[] = [];
    for (let i = 0; i < v.length - 1; i += 6) t.push(S.tube(v.slice(i, i + 7), R));
    // (the pieces of one line in a hard union: smoothed, they bulged out at every joint)
    return S.union(...t);
  };
  // across the space at a rib: from the rib above to the rib below (one-sided at rib 1)
  const acrossRib = (n: number) => (q: Polar): V3 | null => {
    const a = n > 0 ? lineAt(L[n - 1], q.phi) : null, b = lineAt(L[n + 1], q.phi);
    if (!a && !b) return null;
    const p0 = a ? fromPolar(q.phi, a.r, a.y) : P3(q), p1 = b ? fromPolar(q.phi, b.r, b.y) : P3(q);
    const d = sub3(p1, p0);
    return Math.hypot(d[0], d[1], d[2]) > 0.008 ? d : null;
  };
  const ribs = L.slice(0, 10).map((c, n) => tube(c, acrossRib(n)));
  const spaces = ribs.slice(0, -1).map((t, n) => {
    // middle line of the space, where both ribs reach and lie ≥ 8 mm apart
    const A = L[n], B = L[n + 1];
    const mid: Polar[] = [];
    const lo = Math.max(Math.min(A[0].phi, A[A.length - 1].phi), Math.min(B[0].phi, B[B.length - 1].phi));
    const hi = Math.min(Math.max(A[0].phi, A[A.length - 1].phi), Math.max(B[0].phi, B[B.length - 1].phi));
    for (let i = 0, K = Math.ceil((hi - lo) / 0.01); i <= K; i++) {
      const phi = lo + ((hi - lo) * i) / K, a = lineAt(A, phi), b = lineAt(B, phi);
      if (!a || !b || Math.hypot(b.r - a.r, b.y - a.y) < 0.008) continue;
      mid.push({ phi, r: (a.r + b.r) / 2, y: (a.y + b.y) / 2 });
    }
    const across = (q: Polar): V3 | null => {
      const a = lineAt(A, q.phi), b = lineAt(B, q.phi);
      return a && b ? sub3(fromPolar(q.phi, b.r, b.y), fromPolar(q.phi, a.r, a.y)) : null;
    };
    return mid.length > 2 ? S.smooth(k, t, tube(mid, across), ribs[n + 1]) : S.smooth(k, t, ribs[n + 1]);
  });
  faceMemo.set(key, (n = S.union(...spaces)));
  return n;
}
const sub3 = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross3 = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const faceMemo = new Map<string, SdfNode>();
