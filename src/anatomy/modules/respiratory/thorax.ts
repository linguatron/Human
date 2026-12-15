/**
 * Thoracic organs of the respiratory module: lungs (right: 3 lobes, left: 2 lobes with the cardiac
 * notch), the diaphragm (two domes + central tendon with the caval, oesophageal and aortic openings;
 * at the periphery it lies against the chest wall down to its costal origin, a rounded rim with slips
 * along the costal arch — see diaphragmRim()).
 *
 * Each lung is the pleural cavity of the chest (one ellipsoid ≥ 15 mm inside the skin: ribs,
 * intercostal muscles, fat) on its side of the midline, minus
 *  - the mediastinum: a replica of the cardio module's heart + pericardium, great vessels, trachea,
 *    oesophagus, vagus nerves, spine with the rib necks, lung roots, sternum (see neighbors.ts),
 *  - the diaphragm (the lung base rests on the dome),
 *  - the costal impressions of the 2nd–10th ribs (shallow grooves on the costal surface, lobes only).
 * Fissures are thin (≈1.8 mm) gaps between lobes, given by tilted planes.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { norm, catmullRom, len, frame } from '../../../sdf/math';
import { AIRWAY, CLEARANCE, LUNGS, TORSO, VERTEBRAE, VESSELS, mx } from '../../landmarks';
import { ESOPHAGUS } from '../digestive/layout';
import { dot, probe, add, sub, mul, cross } from './util';
import { ribPath, cartilagePath } from '../skeleton/thorax';
import { PULM_MEDIASTINAL, NECK_BASE, AURICLES, MEDIASTINAL_THIN, vesselCaps, heartReplica } from './neighbors';
import { IVC_IN, SVC_IN } from '../cardio/heart';

// ───────────────────────── chest wall ─────────────────────────

/** Skin section (half width, front, back) interpolated from TORSO.sections. */
export function torsoSection(y: number): { hw: number; front: number; back: number } {
  const s = TORSO.sections; // sorted by descending y
  if (y >= s[0].y) return s[0];
  for (let i = 1; i < s.length; i++) {
    if (y >= s[i].y) {
      const a = s[i - 1], b = s[i];
      const t = (y - b.y) / (a.y - b.y);
      return { hw: b.hw + (a.hw - b.hw) * t, front: b.front + (a.front - b.front) * t, back: b.back + (a.back - b.back) * t };
    }
  }
  return s[s.length - 1];
}

// ───────────────────────── diaphragm ─────────────────────────

/**
 * Dome geometry (tops of the abdominal-side solid; the muscle sheet is ±1.5 mm around its surface).
 * Each dome is high in front (the anterior costodiaphragmatic recess is shallow) and falls steeply
 * backwards into the deep posterior recess; the periphery (`base`: the posterior and lateral
 * recesses down to the 12th rib) is a lower, wider pair of domes blended into them.
 */
const DOMES = {
  right: { x: -0.0600, z: 0.0180, r: [0.0720, 0.1250, 0.1120] as V3 },
  left: { x: 0.0680, z: 0.0050, r: [0.0700, 0.1200, 0.1080] as V3 },
  /**
   * Central tendon: broad and nearly flat (≈ 1.5–3 cm below the domes), under the whole diaphragmatic
   * surface of the heart from the apex back to the coronary sinus (its top is moulded to the heart);
   * behind it the muscular part slopes down to the oesophageal hiatus.
   */
  tendon: { x: 0.0200, z: 0.0400, r: [0.1000, 0.0550, 0.1000] as V3 },
  base: [
    { c: [-0.058, 1.178 - 0.178, 0.004] as V3, r: [0.088, 0.178, 0.118] as V3 },
    { c: [0.062, 1.164 - 0.172, -0.002] as V3, r: [0.086, 0.172, 0.114] as V3 },
    { c: [0.0, 1.156 - 0.110, 0.020] as V3, r: [0.060, 0.110, 0.088] as V3 },
  ],
  /** Heart + epicardial vessels and fat + pericardium + half the sheet: the tendon's surface stays this far below the heart replica. */
  cradle: 0.0072,
};

/**
 * Abdominal side of the diaphragm (solid BELOW the upper surface of the muscle sheet).
 * Right dome top ≈ LUNGS.domeRightY (≈ 6th rib in front, just below the nipple line), left
 * ≈ domeLeftY (1–2 cm lower), central tendon ≈ centralTendonY (≈ xiphisternal level, slightly below
 * both domes): the heart's whole diaphragmatic surface rests on it — the tendon is moulded to the
 * cardio module's heart (cradle: epicardial fat and vessels, pericardium between them). The IVC
 * pierces the tendon at ≈ 1.20 (right of the midline, ≈ 1–2 cm below its entry into the right atrium), the oesophagus
 * passes the muscular hiatus at ≈ 1.185 and the aorta goes behind the median arcuate ligament at
 * ≈ 1.155 (see crura()). At the periphery it is clipped by the chest wall (chestWall()): where the
 * domes reach out beyond it the sheet lies against the wall (zone of apposition) down to its costal
 * origin, so the abdominal organs trimmed to it hug the wall there too.
 * Also used by the digestive module to trim the liver, stomach neighbours and spleen.
 */
export function domeBody(): SdfNode {
  return S.subtract(domeBodyNoCradle(), S.offset(heartReplica(), DOMES.cradle), 0.006);
}

/**
 * The same dome body without the cradle of the heart (a handful of ellipsoids instead of the heart
 * replica): identical to domeBody() more than ≈ 2 cm away from the heart, so organs far from it (the
 * kidneys and adrenals under the posterior part of the domes) are trimmed cheaply.
 */
export function domeBodyNoCradle(): SdfNode {
  const D = DOMES;
  const yR = LUNGS.domeRightY, yL = LUNGS.domeLeftY, yC = LUNGS.centralTendonY;
  const top = (d: { x: number; z: number; r: V3 }, y: number) => S.ellipsoid([d.x, y - d.r[1], d.z], d.r);
  const domes = S.smooth(0.020, top(D.right, yR), top(D.left, yL), top(D.tendon, yC));
  const base = S.smooth(0.022, ...D.base.map((b) => S.ellipsoid(b.c, b.r)));
  return S.smoothInter(0.008, S.smooth(0.015, domes, base), chestWall());
}

/**
 * Corridors piercing the diaphragm: oesophageal hiatus (refined digestive path; ≈ 3.5 mm wider for
 * the vagal trunks), aortic hiatus, caval foramen.
 */
function diaphragmOpenings(extra: number): SdfNode {
  const caps = (pts: V3[], r: number) => S.union(...pts.slice(1).map((p, i) => S.capsule(pts[i], p, r)));
  return S.union(
    caps(ESOPHAGUS.filter((p) => p[1] < 1.27), 0.0130 + extra),
    caps(VESSELS.aorta.slice(6), VESSELS.aortaRadius + 0.002 + extra),
    // the caval foramen follows the vein up to its entry into the right atrium
    caps([...VESSELS.ivc, IVC_IN], 0.0125 + extra),
  );
}

/** Spinal column region (vertebral bodies, canal, posterior elements) to keep organs away from. */
function spineColumn(r: number, from: number, to: number, dz = -0.012): SdfNode {
  const pts = VERTEBRAE.slice(from, to + 1).map((v) => [0, v.c[1], v.c[2] + dz] as V3);
  return S.union(...pts.slice(1).map((p, i) => S.capsule(pts[i], p, r)));
}

/**
 * Crura: the right crus (from the front of the bodies of L1–L3, to the right of the aorta; its
 * fibres encircle the oesophageal hiatus) and the shorter left crus (L1–L2), joined in front of the
 * aorta by the median arcuate ligament (the aortic hiatus, ≈ T12). Tapering bands on the front of
 * the vertebral bodies (≈ 1 mm in front of the bone), medial to the sympathetic trunks; the renal
 * arteries pass in front of them (the right one ≈ 1 cm from the aorta), the coeliac trunk above.
 */
export const CRURA = {
  right: { pts: [[-0.0030, 1.1820, -0.0300], [-0.0070, 1.1550, -0.0370], [-0.0090, 1.1250, -0.0420], [-0.0090, 1.1000, -0.0412], [-0.0080, 1.0750, -0.0365], [-0.0070, 1.0520, -0.0318], [-0.0062, 1.0400, -0.0300]] as V3[],
    r: [0.0040, 0.0045, 0.0040, 0.0034, 0.0029, 0.0023, 0.0016] },
  left: { pts: [[0.0425, 1.1720, -0.0340], [0.0415, 1.1480, -0.0440], [0.0350, 1.1250, -0.0500], [0.0270, 1.1050, -0.0505], [0.0205, 1.0880, -0.0463], [0.0175, 1.0780, -0.0423]] as V3[],
    r: [0.0038, 0.0040, 0.0035, 0.0028, 0.0023, 0.0016] },
  arcuate: [[-0.0060, 1.1560, -0.0360], [0.0030, 1.1545, -0.0255], [0.0200, 1.1530, -0.0195], [0.0350, 1.1540, -0.0280], [0.0410, 1.1540, -0.0390]] as V3[],
};
/** The crura and the median arcuate ligament (solid bands; the diaphragm clips them to the openings). */
export function crura(): SdfNode {
  const C = CRURA;
  return S.smooth(0.004,
    S.tube(C.right.pts, C.right.r, { smooth: 3 }),
    S.tube(C.left.pts, C.left.r, { smooth: 3 }),
    S.tube(C.arcuate, 0.0024, { smooth: 3 }),
  );
}

/**
 * Posterior keep-outs of the muscle sheet (it arches over them as the arcuate ligaments): the
 * transverse processes of T12–L2, the spinal nerves leaving the foramina T11/T12–L1/L2, the 12th
 * ribs and the sympathetic trunks on the sides of the vertebral bodies (nervous/cord.ts), each with
 * ≥ 1.5 mm to spare.
 */
function posteriorKeepOut(): SdfNode {
  const parts: SdfNode[] = [];
  for (const s of [1, -1]) {
    for (let i = 18; i <= 20; i++) {
      const v = VERTEBRAE[i];
      parts.push(S.capsule([s * 0.016, v.c[1], v.c[2] - 0.020], [s * 0.046, v.c[1] - 0.002, v.c[2] - 0.023], 0.0090));
      // spinal nerve leaving the intervertebral foramen below this vertebra (with its ganglion)
      const w = VERTEBRAE[i - 1];
      const ym = (v.c[1] + w.c[1]) / 2, zm = (v.c[2] + w.c[2]) / 2 - 0.020;
      parts.push(S.capsule([s * 0.022, ym, zm], [s * 0.040, ym - 0.006, zm - 0.002], 0.0065));
    }
    const trunk = VERTEBRAE.slice(15, 22).map((v, j) => [s * (15 + j < 19 ? v.rx + 0.004 : v.rx * 0.97 + 0.003), v.c[1], v.c[2] + v.rz * 0.25] as V3);
    parts.push(S.tube(trunk, 0.0021 + CLEARANCE + 0.0010));
    // the 12th rib with its short cartilaginous tip
    parts.push(S.tube(catmullRom([...ribPath(12, s), ...cartilagePath(12, s).slice(1)], 3), 0.0055 + CLEARANCE));
  }
  return S.union(...parts);
}

// ───────────────────────── costal origin ─────────────────────────

/**
 * Inner surface of the lower thoracic wall = mid-surface of the diaphragm where it lies against the
 * wall (the zone of apposition) down to its costal origin: a rounded box (the costal arch is flat
 * in front and square at the corners, the back rounded like the old sheet); the sheet stays ≥ 5 mm
 * inside the costal cartilages 7–10 and the 10th rib, ≈ 7 mm behind the xiphoid process and ≈ 1 mm
 * inside the 11th rib at the sides, its back at the posterior wall of the old sheet (the 12th rib is
 * carved out of the sheet, posteriorKeepOut()).
 * It clips domeBody(), so the liver and the spleen, which reached out to the ribs, are trimmed
 * DIAPHRAGM_GAP inside the sheet there too.
 */
const WALL = {
  // front face z = 0.0865, back z = −0.110 (the back of the old sheet), sides x = ±0.122
  box: { c: [0, 1.15, -0.01175] as V3, h: [0.122, 0.25, 0.09825] as V3, round: 0.085 },
};
function chestWallRaw(): SdfNode {
  return S.box(WALL.box.c, WALL.box.h, { round: WALL.box.round });
}
/**
 * The same wall grown by `grow` (exact: a rounded box): the diaphragm stays ≤ 1 mm outside it (its
 * rim and its zone of apposition), so other modules keep clear of the sheet with
 * diaphragmWall(1 mm + their clearance).
 */
export function diaphragmWall(grow = 0): SdfNode {
  return S.offset(chestWallRaw(), grow);
}
function chestWall(): SdfNode {
  // below the costal origin (≥ 1.108 everywhere) the abdominal wall bounds the organs, not this one
  return S.smooth(0.010, chestWallRaw(), S.plane([0, 1, 0], 1.075));
}

/** Axis of the azimuth φ used for the costal origin (φ = 0 in front, +90° = left mid-axillary line). */
const AXIS_Z = -0.010;
const dirAt = (phi: number): V3 => [Math.sin((phi * Math.PI) / 180), 0, Math.cos((phi * Math.PI) / 180)];

/**
 * Costal origin. The muscular slips arise from the inner surfaces of the xiphoid process (pars
 * sternalis), the costal cartilages 7–10 and the ribs 11–12 (pars costalis), interdigitating with the
 * slips of the transversus abdominis below them. Along the costal arch the edge of the sheet is a
 * rounded rim (≈ 3.6–4.6 mm thick, the sheet thickening towards it over ≈ 1 cm) whose lowest point
 * stays `clear` above the lower border of the arch: the abdominal wall begins there (the muscles
 * module keeps its muscles clear of diaphragmWall()). In front, where the arch rises to the
 * sternum and the heart lies right behind the cartilages, the sheet ends where its anterior part
 * meets the wall, just below and behind the tip of the xiphoid process. Slips: between the slips the
 * rim rises by `drop` (the transversus slips interdigitate there), at each slip it is a little thicker.
 * Coarse meshing: the edge is a cut ACROSS the sheet (horizontal where the sheet lies against the
 * wall, underRim()) under the rounded rim, so 5–10 mm cells resolve it cleanly (the old sheet ended
 * where the domes grazed the chest-wall ellipsoid: a long thin wedge that broke into a fringe at
 * coarse cells).
 */
const COSTAL = {
  /** the costal rim ends at the 12th rib (costalMax, degrees); the lumbocostal part continues it below
   * the 12th rib (lateral and medial arcuate ligaments over the quadratus lumborum and the psoas, ≈ L1)
   * to phiMax beside the spine, where the crura take over */
  costalMax: 126, phiMax: 178, lumbarY: 1.110,
  step: 4, clear: 0.0015, rr: 0.0018, rrSlip: 0.0005, drop: 0.0030,
  /** slips: centres (degrees) on the cartilages 8, 9, 10, the 11th rib (two) and the 12th rib */
  slips: [37, 47, 59, 77, 99, 122], slipHalf: [4.5, 5, 7, 9, 10, 6],
  /** in front the sheet ends this far below the junction of the anterior part with the wall */
  frontDrop: 0.0010, rimIn: 0.0010,
  /**
   * Cut-away region under the rim (the sheet lying against the wall below it, see underRim()): a
   * tube of radius cutR1 touching the rim from below and one of radius cutR2 from cutTop2 below it
   * down to the bottom planes.
   */
  cutR1: 0.008, cutR2: 0.025, cutTop2: 0.010,
};

/**
 * Lower border of the costal arch above azimuth φ (left side φ > 0): lowest point of the ribs /
 * cartilages 7–12 crossing that azimuth (centreline − radius), Infinity where none does (in front).
 */
let ARCH: { pts: V3[]; r: number }[] | null = null;
function archLow(phi: number): number {
  if (!ARCH) {
    ARCH = [];
    for (let n = 7; n <= 12; n++) for (const sd of [1, -1] as const) {
      ARCH.push({ pts: catmullRom([...ribPath(n, sd), ...cartilagePath(n, sd).slice(1)], 10), r: n <= 10 ? 0.0042 : 0.0039 });
    }
  }
  const a = (phi * Math.PI) / 180;
  let low = Infinity;
  for (const c of ARCH) {
    for (let i = 1; i < c.pts.length; i++) {
      const p = c.pts[i - 1], q = c.pts[i];
      if (Math.hypot(p[0], p[2] - AXIS_Z) < 0.06) continue;
      const ap = Math.atan2(p[0], p[2] - AXIS_Z), aq = Math.atan2(q[0], q[2] - AXIS_Z);
      if ((ap - a) * (aq - a) > 0 || Math.abs(ap - aq) > 1) continue;
      const t = Math.abs(aq - ap) < 1e-12 ? 0 : (a - ap) / (aq - ap);
      low = Math.min(low, p[1] + (q[1] - p[1]) * t - c.r);
    }
  }
  return low;
}

/** Slip weight (0…1) at azimuth |φ|: cos² bumps around the slip centres. */
function slipW(phi: number): number {
  let w = 0;
  COSTAL.slips.forEach((c, i) => {
    const u = Math.abs(phi - c) / COSTAL.slipHalf[i];
    if (u < 1) w = Math.max(w, Math.cos((u * Math.PI) / 2) ** 2);
  });
  return w;
}

/**
 * Rim of the costal origin, from the right 12th rib round the front to the left one: points on the
 * mid-surface of the sheet (domeBody) every COSTAL.step degrees and the rim radius at each. Along
 * the arch the rim centre keeps clear + its radius above the lower border of the arch (a smooth
 * curve over a ±6° running maximum of that bound, so the free ends of the 11th and 12th ribs, which
 * hang lower than the rib above, are bridged by a gentle slope), and rises by DROP between the slips;
 * in front it follows the junction of the anterior part with the wall. Memoised (pure geometry).
 */
let RIM: { pts: V3[]; r: number[] } | null = null;
export function diaphragmRim(): { pts: V3[]; r: number[] } {
  if (RIM) return RIM;
  const C = COSTAL;
  const body = probe(domeBody());
  const wall = probe(chestWall());
  const at = (phi: number, y: number, r: number): V3 => { const d = dirAt(phi); return [d[0] * r, y, AXIS_Z + d[2] * r]; };
  /** The wall (convex) along the horizontal ray at height y and azimuth φ: radius of the crossing. */
  const wallR = (phi: number, y: number): number => {
    let lo = 0, hi = 0.25;
    for (let k = 0; k < 24; k++) { const m = (lo + hi) / 2; if (wall(at(phi, y, m)) < 0) lo = m; else hi = m; }
    return (lo + hi) / 2;
  };
  /** Outermost crossing of the sheet body (inside the wall) along that ray, or −1. */
  const bodyR = (phi: number, y: number): number => {
    let r = wallR(phi, y) + 0.001;
    while (r > 0.03 && body(at(phi, y, r)) > 0) r -= 0.001;
    if (r <= 0.03) return -1;
    let lo = r, hi = r + 0.001;
    for (let k = 0; k < 20; k++) { const m = (lo + hi) / 2; if (body(at(phi, y, m)) < 0) lo = m; else hi = m; }
    return (lo + hi) / 2;
  };
  // lower bound of the rim centre along the arch (1° grid, mirror-symmetric skeleton), running max, mean
  const lb: number[] = [];
  for (let k = 0; k <= C.costalMax + 12; k++) lb.push(archLow(k) + C.clear + C.rr + C.rrSlip);
  const mx = lb.map((_, k) => Math.max(...lb.slice(Math.max(0, k - 6), k + 7)));
  const costal = (ap: number) => {
    const k = Math.round(Math.min(ap, C.costalMax)), w = mx.slice(Math.max(0, k - 6), k + 7);
    return w.reduce((a, b) => a + b, 0) / w.length;
  };
  // behind the 12th rib: a smooth descent to the lateral arcuate ligament
  const base = (ap: number) => {
    if (ap <= C.costalMax) return costal(ap);
    const u = Math.min(1, (ap - C.costalMax) / (C.phiMax - C.costalMax)), e = u * u * (3 - 2 * u);
    return costal(C.costalMax) + (C.lumbarY - costal(C.costalMax)) * e;
  };
  const pts: V3[] = [], r: number[] = [];
  for (let phi = -C.phiMax; phi <= C.phiMax + 1e-9; phi += C.step) {
    const ap = Math.abs(phi), w = slipW(ap), d = dirAt(phi);
    // the slips (and the dips between them) fade out behind the costal part
    const dipW = Math.max(0, Math.min(1, (C.costalMax + 8 - ap) / 8));
    // front: the anterior part meets the wall (the sheet body reaches the wall at this height: a
    // point 3 mm inside the wall is inside it — not a sliver left by the cradle of the heart)
    // (searched down from the costal height: where the body already reaches the wall there, the
    // costal height holds). Only in front: behind the mid-axillary line the sheet may stay a few mm
    // inside the rounded wall, and the rim keeps the costal height (above the 11th and 12th ribs).
    const yc = Math.min(base(ap), 1.26);
    const reaches = (y: number) => body(at(phi, y, wallR(phi, y) - 0.003)) < 0;
    let yj = yc;
    if (ap < 60 && !reaches(yc)) {
      while (yj > 1.10 && !reaches(yj)) yj -= 0.002;
      let lo = yj, hi = Math.min(yc, yj + 0.002);
      for (let k = 0; k < 4; k++) { const m = (lo + hi) / 2; if (reaches(m)) lo = m; else hi = m; }
      yj = Math.min(lo, yc - 1e-6);
    }
    const y = (yj < yc ? yj - C.frontDrop : yc) + (C.drop * (1 - w) - (ap < 36 ? C.drop : 0)) * dipW;
    // (rimIn inside the mid-surface of the sheet: the rim bulges inwards, its outer side stays
    // within the sheet's outer face lying against the wall)
    const rb = Math.max(bodyR(phi, y), 0) - C.rimIn;
    pts.push([d[0] * rb, y, AXIS_Z + d[2] * rb]);
    r.push(C.rr + C.rrSlip * w);
  }
  RIM = { pts, r };
  return RIM;
}

/**
 * Centreline of a tube of radius R hanging under the rim polyline P, `top` below it: each point moved
 * down the wall, perpendicular to the rim, by top + R, and further down until it keeps top + R from
 * the whole polyline — a ball rolling under the rim (optionally shifted `out` outwards). (Where the rim bends down more sharply than R,
 * along the costal arch or over a slip, the plain offset folds back and its tube would eat into the
 * sheet above the rim; the rolling ball leaves a stub under such a bend instead, < 1 mm for cutR1,
 * inside the rim.)
 */
function hangBelow(P: V3[], R: number, top: number, out = 0): V3[] {
  const segD = (q: V3, a: V3, b: V3) => {
    const ab = sub(b, a), aq = sub(q, a);
    const t = Math.max(0, Math.min(1, dot(ab, aq) / Math.max(dot(ab, ab), 1e-18)));
    return len(sub(aq, mul(ab, t)));
  };
  const dmin = (q: V3) => {
    let d = Infinity;
    for (let j = 1; j < P.length; j++) d = Math.min(d, segD(q, P[j - 1], P[j]));
    return d;
  };
  return P.map((p, i) => {
    const t = norm(sub(P[Math.min(P.length - 1, i + 1)], P[Math.max(0, i - 1)]));
    const n = norm([p[0], 0, p[2] - AXIS_Z]);
    let u = norm(cross(t, n));
    if (u[1] > 0) u = mul(u, -1);
    const o = mul(n, out);
    let k = top + R;
    while (k < top + 4 * R && dmin(add(add(p, mul(u, k)), o)) < top + R - 1e-5) k += 0.0002;
    return add(add(p, mul(u, k)), o);
  });
}

/**
 * Region cut away under the rim (polyline P: the rim tube's own centreline): two tubes hanging under
 * it (hangBelow). Their surfaces cross the sheet lying against the wall at the rim (never run along
 * it), and pass well below the anterior part, which runs nearly level behind the rim in front
 * (within 2.5 mm). Unlike a cut built from planes, their field is a true distance on both sides, so
 * the blend of the rim after the cut forms no fins or notches.
 */
function underRim(P: V3[]): SdfNode {
  const C = COSTAL;
  return S.union(
    S.tube(hangBelow(P, C.cutR1, 0), C.cutR1),
    // (the lower one shifted outwards: behind, the sheet below the rim slopes out to the wall)
    S.tube(hangBelow(P, C.cutR2, C.cutTop2, C.cutR2 * 0.3), C.cutR2),
  );
}

export function diaphragm(): SdfNode {
  const rim = diaphragmRim();
  // below the rim the sheet (lying against the wall) is cut away: the cut crosses the sheet at the
  // rim (never runs along it, which would leave a fringe at coarse cells); the bottom planes below it
  // (along the polyline of the rim tube's own centreline, so cut and rim share their kinks)
  const under = underRim(catmullRom(rim.pts, 2));
  const sheet = S.inter(
    S.shell(domeBody(), 0.0015),
    S.plane([0, -1, 0], -1.090),
    // in front of the spine the sheet ends higher (the costal origin is above the abdominal wall)
    S.plane(norm([0, -1, 0.8]), dot(norm([0, -1, 0.8]), [0, 1.060, -0.020])),
  );
  // rounded rim along the costal origin: the sheet thickens towards it over ≈ 1 cm; where the sheet
  // lies against the wall it stays flat against it (≤ 1 mm outside: the blend thickens it inwards
  // only, clear of the ribs)
  const rimTube = S.tube(rim.pts, rim.r, { smooth: 2 });
  const edge = S.inter(
    S.smooth(0.0090, S.subtract(sheet, under), rimTube),
    S.offset(chestWallRaw(), 0.0010),
  );
  const muscle = S.union(
    S.subtract(edge, S.union(diaphragmOpenings(0.0045), spineColumn(0.0285, 16, 21), posteriorKeepOut()), 0.002),
    S.subtract(crura(), S.union(diaphragmOpenings(CLEARANCE + 0.0005), spineColumn(0.0270, 16, 21)), 0.0015),
  );
  return S.union(
    S.tag(muscle, 'diaphragm', 'resp_diaphragm'),
    // central tendon: a label-only copy of the sheet (same surface, sdf/build.ts labelOnly) gives the
    // trefoil under the heart the whitish tendon tissue; the muscle fibres radiate from its edge
    S.labelOnly(S.tag(S.inter(S.offset(muscle, 0.0002), centralTendonRegion()), 'tendon', 'resp_central_tendon'), { tissue: true }),
  );
}

/**
 * Central tendon (trefoil): the anterior leaflet under the diaphragmatic surface of the heart, the right
 * leaflet back and to the right (the caval foramen lies in it, between it and the anterior leaflet) and
 * the smaller left leaflet back and to the left; the oesophageal hiatus behind it stays in the muscle.
 * Vertical prisms (tall ellipsoids) over the domes, so only their outline in the horizontal plane counts.
 */
export const CENTRAL_TENDON = {
  anterior: { c: [0.0120, 1.20, 0.0460] as V3, r: [0.0400, 0.10, 0.0300] as V3 },
  right: { c: [-0.0380, 1.20, 0.0060] as V3, r: [0.0300, 0.10, 0.0200] as V3, axis: norm([-0.8, 0, -0.6]) },
  left: { c: [0.0480, 1.20, 0.0060] as V3, r: [0.0260, 0.10, 0.0170] as V3, axis: norm([0.8, 0, -0.6]) },
};
function centralTendonRegion(): SdfNode {
  const T = CENTRAL_TENDON;
  // local x = the leaflet's long axis (horizontal), y up
  const leaf = (l: { c: V3; r: V3; axis: V3 }) => S.ellipsoid(l.c, l.r, { m: frame(l.axis, [0, 1, 0], cross(l.axis, [0, 1, 0])) });
  return S.smooth(0.012, S.ellipsoid(T.anterior.c, T.anterior.r), leaf(T.right), leaf(T.left));
}

// ───────────────────────── mediastinum ─────────────────────────

/**
 * Heart + pericardium envelope: the cardio module's heart (replica) with ~1.5 mm for the epicardial
 * fat and coronary vessels. The heart rests on the central tendon (domeBody's cradle), so there is
 * no space under it for the lungs.
 */
function heartEnvelope(): SdfNode {
  return S.offset(heartReplica(), 0.0015);
}

/** Bottom of the subcarinal space kept free of lung (above the roof of the left atrium). */
const SUBCARINAL: V3 = [0, 1.318, 0.004];

/**
 * Lung roots (the bronchi and the pulmonary vessels between the mediastinum and the lungs, with the
 * hilar lymph nodes and fat), T5–T7: the right one from the upper lobe bronchus (y ≈ 1.345) down to
 * the inferior pulmonary vein (≈ 1.29); the left one a little higher, under the arching left pulmonary
 * artery (Lup: between it and the bronchus).
 */
export const ROOT = {
  R: { c: [-0.030, 1.320, 0.002] as V3, r: [0.012, 0.026, 0.018] as V3 },
  L: { c: [0.038, 1.322, 0.000] as V3, r: [0.012, 0.024, 0.018] as V3 },
  Lup: { c: [0.046, 1.338, 0.010] as V3, r: [0.010, 0.010, 0.014] as V3 },
};
/** Middle mediastinum above the left atrium, below the right pulmonary artery (see mediastinum()). */
export const MID = { c: [0.011, 1.303, 0.016] as V3, r: [0.023, 0.022, 0.024] as V3 };
/** Left pulmonary ligament / para-oesophageal space below the left root (see mediastinum()). */
export const LIG_L = { c: [0.024, 1.290, -0.016] as V3, r: [0.012, 0.026, 0.013] as V3 };

/**
 * Centreline of the arch and the descending aorta, VESSELS.aorta [3]–[8] sampled on the Catmull-Rom curve
 * the vessel is built on (cardio/vessels.ts): the control polygon cuts across the bends of the arch, so a
 * keep-out on it alone let the left upper lobe into the wall at the top of the posterior limb.
 */
function aortaCurve(): V3[] {
  return catmullRom(VESSELS.aorta, 3).slice(9, 25);
}

function mediastinum(m: number): SdfNode {
  const caps = (pts: V3[], r: number) => S.union(...pts.slice(1).map((p, i) => S.capsule(pts[i], p, r)));
  return S.smooth(0.012,
    S.offset(heartEnvelope(), m),
    // the aorta on its control polygon (its reserved corridor, landmarks.ts CORRIDORS) and, over the arch
    // and the descending aorta (the aortic impression of the left lung), on the curve itself, in ONE
    // hard union: two equal capsules as separate members of the smooth union add k/4 = 3 mm to the
    // keep-out (which kept the left lung ≈ 7.5 mm off the aorta instead of ≈ 4.5)
    S.union(caps(VESSELS.aorta, VESSELS.aortaRadius + 0.002 + m), caps(aortaCurve(), VESSELS.aortaRadius + 0.002 + m)),
    // the left vagus on the left side of the arch and down behind the root (nervous/nerves.ts
    // vagi()) lies on the aorta under the mediastinal pleura: the left upper lobe stays lateral to it
    // (blended with the arch, no lung slips in between the nerve and the aortic wall)
    caps([[0.0402, 1.3927, 0.0057], [0.0500, 1.3794, 0.0023], [0.0498, 1.3557, -0.0069], [0.0420, 1.3300, -0.0160]], 0.0015 + m / 2),
    caps(VESSELS.svc, 0.0105 + m),
    caps([...VESSELS.ivc.slice(2), IVC_IN], 0.0125 + m),
    caps([VESSELS.svc[VESSELS.svc.length - 1], SVC_IN], 0.0105 + m),
    caps(VESSELS.pulmonaryTrunk, 0.014 + m),
    // trachea, main bronchi and the bronchus intermedius (lumen + wall) down to the lobar divisions:
    // the lungs' mediastinal surfaces wrap them to their roots
    caps([AIRWAY.tracheaTop, AIRWAY.carina], AIRWAY.tracheaRadius + AIRWAY.tracheaWall + m),
    caps([AIRWAY.carina, AIRWAY.rightMainEnd, AIRWAY.intermediusEnd], 0.009 + m),
    caps([AIRWAY.carina, AIRWAY.leftMainEnd], 0.0076 + m),
    // subcarinal space (inferior tracheobronchial lymph nodes, fat) between the main bronchi, down to
    // the left atrium
    caps([AIRWAY.carina, SUBCARINAL], 0.0105 + m),
    // posterior mediastinum behind the left main bronchus, between the oesophagus and the descending
    // aorta (the left vagus on its way to the oesophageal plexus, bronchial vessels, lymph nodes): the
    // left lung stays lateral to the aorta here (without it a loose wedge of lung was left in the gap)
    S.ellipsoid([0.022, 1.326, -0.017], [0.006 + m, 0.009 + m, 0.007 + m]),
    // …and above it, under the arch: behind the left main bronchus, in front of the beginning of the
    // descending aorta at T4–T5 (left recurrent laryngeal nerve, tracheobronchial lymph nodes): the left
    // upper lobe stays lateral to the aorta here too
    S.ellipsoid([0.025, 1.351, -0.017], [0.010 + m, 0.012 + m, 0.010 + m]),
    // posterior mediastinum medial to the descending aorta, between it, the oesophagus and the vertebral
    // bodies (thoracic duct, hemiazygos veins, the posterior intercostal arteries on their way to the
    // spine): the left pleura turns off the aorta, so the left lung stays lateral to it (without this a
    // thin sheet of the left lobes hung down between the oesophagus and the aorta from T5 to T10); from
    // the end of the arch at the T4–T5 disc down
    caps([[0.013, 1.368, -0.038], [0.012, 1.352, -0.042], [0.011, 1.330, -0.045], [0.010, 1.260, -0.047], [0.008, 1.180, -0.043]], 0.008 + m),
    caps([[0.020, 1.366, -0.049], [0.019, 1.352, -0.052], [0.017, 1.330, -0.054], [0.015, 1.260, -0.056]], 0.005 + m),
    // …and in front of it below the left root, between the aorta and the oesophagus (para-oesophageal
    // lymph nodes, the posterior attachment of the left pulmonary ligament): the left lower lobe lies on
    // the anterolateral surface of the aorta but does not wrap round it towards the oesophagus
    caps([[0.031, 1.316, -0.027], [0.030, 1.268, -0.028]], 0.002 + m),
    // transverse pericardial sinus between the pulmonary trunk, the ascending aorta, the right pulmonary
    // artery and the left auricle (a closed pocket: a speck of lung used to be left in it)
    S.ellipsoid([0.018, 1.294, 0.039], [0.003 + m, 0.003 + m, 0.003 + m]),
    caps(ESOPHAGUS.slice(1), 0.010 + m),
    // great arteries and brachiocephalic veins above the arch, superior mediastinum
    S.ellipsoid([0.0, 1.405, 0.022], [0.032, 0.050, 0.032]),
    S.ellipsoid([0.0, 1.445, -0.008], [0.026, 0.060, 0.040]),
    // pulmonary trunk branches / veins in the mediastinum, vessels at the root of the neck, auricles
    vesselCaps(PULM_MEDIASTINAL, 0.0015 + m),
    vesselCaps(NECK_BASE, 0.0020 + m),
    ...AURICLES.map((a) => S.offset(a, m)),
    // carotid sheaths (common carotid + internal jugular) rising into the neck
    caps(VESSELS.carotidL.slice(1), 0.0045 + m), caps(VESSELS.carotidL.slice(1).map(mx), 0.0045 + m),
    caps(VESSELS.jugularL.slice(1), 0.0065 + m), caps(VESSELS.jugularL.slice(1).map(mx), 0.0065 + m),
    spineColumn(0.027 + m, 7, 19),
    // heads and necks of the ribs, transverse processes beside the vertebral bodies
    spineColumn(0.026 + m, 7, 19, -0.026),
    // roots of the lungs (bronchi + pulmonary vessels leave the mediastinum here)
    S.ellipsoid(ROOT.R.c, ROOT.R.r),
    // between the superior vena cava, the ascending aorta, the right pulmonary artery above and the
    // right superior pulmonary vein below (pericardial reflection, fat): a loose piece of the middle
    // lobe was left here
    S.ellipsoid([-0.016, 1.303, 0.020], [0.010, 0.016, 0.012]),
    // …and behind it, in front of the bronchus intermedius above the left atrium (subcarinal fat)
    S.ellipsoid([-0.014, 1.303, 0.003], [0.008, 0.007, 0.006]),
    S.ellipsoid(ROOT.L.c, ROOT.L.r),
    // left hilum between the arching left pulmonary artery and the main bronchus (lymph nodes, fat)
    S.ellipsoid(ROOT.Lup.c, ROOT.Lup.r),
    // middle mediastinum between the roof of the left atrium and the right pulmonary artery / carina,
    // behind the ascending aorta and the pulmonary trunk (transverse and oblique pericardial sinuses,
    // the pericardial reflection over the pulmonary veins, inferior tracheobronchial nodes): no lung
    // wraps in here from either side (it did once the roots had risen to T5–T7)
    S.ellipsoid(MID.c, MID.r),
    // left pulmonary ligament and the para-oesophageal space below the left root, between the
    // oesophagus, the descending aorta and the left atrium (para-oesophageal lymph nodes): the left
    // lower lobe stays lateral to it
    S.ellipsoid(LIG_L.c, LIG_L.r),
    // aortopulmonary window under the arch, between the origins of the right and left pulmonary arteries
    // and in front of the left main bronchus (ligamentum arteriosum, left recurrent laryngeal nerve,
    // lymph nodes): a speck of the left upper lobe was left here
    S.ellipsoid([0.028, 1.347, 0.020], [0.009, 0.007, 0.009]),
    // pericardium (oblique sinus) between the back of the heart and the oesophagus: no lung in front of it
    S.ellipsoid([0.0140, 1.2300, -0.0050], [0.0160, 0.0320, 0.0080]),
  );
}

// ───────────────────────── lungs ─────────────────────────

export type LobeId = 'ru' | 'rm' | 'rl' | 'lu' | 'll';
export const LOBE_LABEL: Record<LobeId, string> = {
  ru: 'resp_lung_r_upper', rm: 'resp_lung_r_middle', rl: 'resp_lung_r_lower',
  lu: 'resp_lung_l_upper', ll: 'resp_lung_l_lower',
};

/**
 * Plane through three points; the normal is flipped to point towards `up` (the upper-lobe side).
 */
function plane3(a: V3, b: V3, c: V3, up: V3): { n: V3; p: V3 } {
  const u: V3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], v: V3 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  let n = norm([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]);
  if (dot(n, up) < 0) n = [-n[0], -n[1], -n[2]];
  return { n, p: a };
}

/**
 * Fissure planes (n points to the upper / anterior lobe side).
 * Oblique fissures: from the posterior border at ≈ T4–T5 (Q) down and forwards behind the hilum and
 * round its lower border to the inferior border in front near the midclavicular line (≈ 6th costal
 * cartilage, P3), crossing the mid-axillary line in the 5th intercostal space (M). A plane cannot pass
 * behind the hilum and reach both ends, so each is folded along a line through M: a posterior plane
 * through Jb (just behind the root, so the superior segment of the lower lobe lies right behind it),
 * M and Q, and an anterior plane through Jf (at the lower front of the root), M and P3; the lower lobe
 * lies below both. Seen from the front they run from lateral-high to medial-low, so in front of the
 * lung the lower lobe shows only as a lateral strip near the base, and the anterior-inferior part next
 * to the heart belongs to the middle lobe (right) or to the lingula of the upper lobe (left, at the
 * cardiac notch).
 * Right horizontal fissure: from the front of the root (JH) through M and forward to the anterior
 * border at the 4th costal cartilage (A), nearly level (rising a little to the front): the middle lobe
 * is the anterior-inferior wedge between the two fissures.
 * All three fissures of the right lung meet the root, where the lobar bronchi enter their lobes.
 */
const FJ = {
  R: { f: [-0.045, 1.288, 0.006] as V3, b: [-0.040, 1.322, -0.016] as V3, h: [-0.040, 1.312, 0.012] as V3, M: [-0.122, 1.292, -0.010] as V3,
    P: [-0.050, 1.204, 0.076] as V3, Q: [-0.045, 1.362, -0.085] as V3, A: [-0.020, 1.326, 0.080] as V3 },
  L: { f: [0.052, 1.290, 0.004] as V3, b: [0.048, 1.326, -0.016] as V3, M: [0.122, 1.285, -0.014] as V3,
    P: [0.045, 1.180, 0.075] as V3, Q: [0.050, 1.372, -0.085] as V3 },
};
const FISSURE = {
  obliqueRf: plane3(FJ.R.f, FJ.R.M, FJ.R.P, [0, 1, 0.5]),
  obliqueRb: plane3(FJ.R.b, FJ.R.M, FJ.R.Q, [0, 1, 0.5]),
  horizontalR: plane3(FJ.R.h, FJ.R.M, FJ.R.A, [0, 1, 0]),
  obliqueLf: plane3(FJ.L.f, FJ.L.M, FJ.L.P, [0, 1, 0.5]),
  obliqueLb: plane3(FJ.L.b, FJ.L.M, FJ.L.Q, [0, 1, 0.5]),
};
/** Width of the fissure gaps; the lobe edges along them are rounded by FISSURE_ROUND. */
const GAP = 0.0022;
/**
 * Rounding of the lobe edges at the fissures (smooth intersection). With sharp cuts the thin wedges of
 * lung where a fissure meets the mediastinal surface at a grazing angle meshed as a comb of spikes.
 */
const FISSURE_ROUND = 0.0030;

/** A half-space solid where dot(p, n) < o (same convention as S.plane). */
export interface HalfSpace { n: V3; o: number }

/** Half-space on the positive (n) side of a fissure plane, shifted by gap/2. */
function above(f: { n: V3; p: V3 }): HalfSpace {
  return { n: [-f.n[0], -f.n[1], -f.n[2]], o: -(dot(f.n, f.p) + GAP / 2) };
}
function below(f: { n: V3; p: V3 }): HalfSpace {
  return { n: f.n, o: dot(f.n, f.p) - GAP / 2 };
}

/**
 * Pleural cavity of the chest: a tall ellipsoid fitted ≥ 15 mm inside the body skin (ribs,
 * intercostal muscles, fat). Its top forms the cupola over the lung apices (y ≈ 1.43).
 */
export const CHEST = { c: [0, 1.235, -0.010] as V3, r: [0.133, 0.200, 0.100] as V3 };

function lungBody(side: 1 | -1): SdfNode {
  const cavity = S.ellipsoid(CHEST.c, CHEST.r);
  // keep each lung on its own side of the midline
  const half = S.plane([-side, 0, 0], -0.004);
  return S.subtract(
    S.smoothInter(0.012, cavity, half),
    S.union(
      mediastinum(0.004),
      S.offset(domeBody(), 0.0035),
      // anterior mediastinum behind the sternum (thymus remnant, fat) and the sternum / costal cartilages
      S.ellipsoid([0, 1.330, 0.078], [0.011, 0.110, 0.030]),
      S.ellipsoid([0, 1.300, 0.0975], [0.050, 0.160, 0.0165]),
      // the spine and the rib necks bulge forward into the back of the thorax
      S.ellipsoid([0, 1.270, -0.118], [0.065, 0.200, 0.0295]),
      // cardiac notch of the left lung: the pericardium touches the chest wall here
      S.ellipsoid([0.030, 1.222, 0.088], [0.036, 0.042, 0.030]),
      // the cleft between the diaphragmatic surface of the heart and the central tendon beside the
      // midline (without it a loose sheet of the left lower lobe < 1 mm thick was left in it)
      S.ellipsoid([0.012, 1.2046, 0.008], [0.010, 0.0045, 0.010]),
      // vagus nerves and the ligamentum arteriosum
      vesselCaps(MEDIASTINAL_THIN, CLEARANCE + 0.0012),
    ),
    0.008,
  );
}

/**
 * Which lung each lobe belongs to and the fissure half-spaces that cut it out of that lung: inside all
 * of `cuts` and, if given, inside at least one of `anyOf` (above the folded oblique fissure).
 */
export const LOBES: { id: LobeId; side: 1 | -1; cuts: HalfSpace[]; anyOf?: HalfSpace[] }[] = [
  { id: 'ru', side: -1, cuts: [above(FISSURE.horizontalR)], anyOf: [above(FISSURE.obliqueRf), above(FISSURE.obliqueRb)] },
  { id: 'rm', side: -1, cuts: [below(FISSURE.horizontalR)], anyOf: [above(FISSURE.obliqueRf), above(FISSURE.obliqueRb)] },
  { id: 'rl', side: -1, cuts: [below(FISSURE.obliqueRf), below(FISSURE.obliqueRb)] },
  { id: 'lu', side: 1, cuts: [], anyOf: [above(FISSURE.obliqueLf), above(FISSURE.obliqueLb)] },
  { id: 'll', side: 1, cuts: [below(FISSURE.obliqueLf), below(FISSURE.obliqueLb)] },
];

/** Signed distance (a lower bound outside) of p to the lobe's half-space cuts (negative inside). */
export function lobeCut(l: { cuts: HalfSpace[]; anyOf?: HalfSpace[] }, p: V3): number {
  let d = -Infinity;
  for (const c of l.cuts) d = Math.max(d, dot(p, c.n) - c.o);
  if (l.anyOf) {
    let e = Infinity;
    for (const c of l.anyOf) e = Math.min(e, dot(p, c.n) - c.o);
    d = Math.max(d, e);
  }
  return d;
}

/** Whole right (-1) / left (+1) lung before the fissures are cut (no tissue tags). */
export function lungShape(side: 1 | -1): SdfNode {
  return lungBody(side);
}

/**
 * Costal impressions: the shallow grooves (≈ 1.3 mm deep, ≈ 1 cm wide) the ribs leave on the costal
 * surface of a lung. Each rib (2nd–10th, from the angle to the costochondral junction, the skeleton
 * module's centrelines) is projected along the surface normal onto the pleural cavity (CHEST, which
 * forms the costal surface), and a tube of radius R rides on the surface, sunk by the groove depth
 * (fading out at both ends). Plain geometry: a few short tube leaves under the lung's BVH; the
 * bronchial tree keeps using the smooth lung shape.
 */
const GROOVE = { R: 0.0080, depth: 0.0017, ribs: [2, 3, 4, 5, 6, 7, 8, 9, 10], blend: 0.0025 };
function costalImpressions(side: 1 | -1): SdfNode {
  const cav = probe(S.ellipsoid(CHEST.c, CHEST.r));
  const e = 1e-4;
  const grad = (p: V3): V3 => norm([
    cav([p[0] + e, p[1], p[2]]) - cav([p[0] - e, p[1], p[2]]),
    cav([p[0], p[1] + e, p[2]]) - cav([p[0], p[1] - e, p[2]]),
    cav([p[0], p[1], p[2] + e]) - cav([p[0], p[1], p[2] - e]),
  ]);
  const grooves: SdfNode[] = [];
  for (const n of GROOVE.ribs) {
    // from between the tubercle and the angle to the costochondral junction
    const P = catmullRom(ribPath(n, side), 4).slice(9);
    const pts: V3[] = [];
    for (let i = 0; i < P.length; i += 3) {
      let q = P[i];
      for (let k = 0; k < 5; k++) q = sub(q, mul(grad(q), cav(q)));
      const t = pts.length / Math.max(1, Math.ceil(P.length / 3) - 1);
      // full depth in the middle, ≈ 0 at both ends
      const dep = GROOVE.depth * Math.min(1, 4 * Math.min(t, 1 - t)) - 0.0004;
      pts.push(add(q, mul(grad(q), GROOVE.R - dep)));
    }
    grooves.push(S.tube(pts, GROOVE.R));
  }
  return S.union(...grooves);
}

/** Lung lobes as separate solids (organs layer), with fissure gaps between them. */
export function lungLobes(): { id: LobeId; node: SdfNode }[] {
  const body = {
    [-1]: S.subtract(lungBody(-1), costalImpressions(-1), GROOVE.blend),
    [1]: S.subtract(lungBody(1), costalImpressions(1), GROOVE.blend),
  } as Record<1 | -1, SdfNode>;
  return LOBES.map(({ id, side, cuts, anyOf }) => ({
    id,
    node: S.tag(S.smoothInter(FISSURE_ROUND, body[side], ...cuts.map((h) => S.plane(h.n, h.o)),
      ...(anyOf ? [S.union(...anyOf.map((h) => S.plane(h.n, h.o)))] : [])), 'lung', LOBE_LABEL[id]),
  }));
}
