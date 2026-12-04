/**
 * Thoracic organs of the respiratory module: lungs (right: 3 lobes, left: 2 lobes with the cardiac
 * notch), the diaphragm (two domes + central tendon with the caval, oesophageal and aortic openings).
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
import { norm, catmullRom } from '../../../sdf/math';
import { AIRWAY, CLEARANCE, LUNGS, TORSO, VERTEBRAE, VESSELS, mx } from '../../landmarks';
import { ESOPHAGUS } from '../digestive/layout';
import { dot, probe, add, sub, mul } from './util';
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

/**
 * Inside of the lower rib cage / costal margin (bounds the diaphragm sheet): one tall ellipsoid
 * fitted to the TORSO sections at y ≈ 1.06…1.20, inset by `inset`.
 */
function lowerChest(inset: number): SdfNode {
  const s = torsoSection(1.13);
  const zc = (s.front + s.back) / 2, hd = (s.front - s.back) / 2;
  return S.ellipsoid([0, 1.13, zc], [s.hw - inset, 0.20, hd - inset]);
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
 * ≈ 1.155 (see crura()).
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
  return S.smooth(0.015, domes, base);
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

export function diaphragm(): SdfNode {
  const sheet = S.inter(
    S.shell(domeBody(), 0.0015),
    // only where it spans the trunk (attached to the ribs / costal margin)
    lowerChest(0.010),
    // below the domes the ellipsoids' lower halves are discarded
    S.plane([0, -1, 0], -1.060),
  );
  return S.tag(S.union(
    S.subtract(sheet, S.union(diaphragmOpenings(0.0045), spineColumn(0.0285, 16, 21), posteriorKeepOut()), 0.002),
    S.subtract(crura(), S.union(diaphragmOpenings(CLEARANCE + 0.0005), spineColumn(0.0270, 16, 21)), 0.0015),
  ), 'diaphragm', 'resp_diaphragm');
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

function mediastinum(m: number): SdfNode {
  const caps = (pts: V3[], r: number) => S.union(...pts.slice(1).map((p, i) => S.capsule(pts[i], p, r)));
  return S.smooth(0.012,
    S.offset(heartEnvelope(), m),
    caps(VESSELS.aorta, VESSELS.aortaRadius + 0.002 + m),
    caps(VESSELS.svc, 0.0105 + m),
    caps([...VESSELS.ivc.slice(2), IVC_IN], 0.0125 + m),
    caps([VESSELS.svc[VESSELS.svc.length - 1], SVC_IN], 0.0105 + m),
    caps(VESSELS.pulmonaryTrunk, 0.014 + m),
    caps([AIRWAY.tracheaTop, AIRWAY.carina], AIRWAY.tracheaRadius + AIRWAY.tracheaWall + m),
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
    S.ellipsoid([-0.034, 1.294, 0.002], [0.021, 0.030, 0.024]),
    S.ellipsoid([0.037, 1.297, -0.006], [0.022, 0.030, 0.024]),
    // left hilum between the arching left pulmonary artery and the main bronchus (lymph nodes, fat)
    S.ellipsoid([0.044, 1.322, 0.012], [0.014, 0.016, 0.022]),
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
 * Fissure planes (n points to the upper / anterior lobe side). The oblique fissure runs from the
 * back at the level of T3–T4 through the hilum down to the 6th costal cartilage in front; it is
 * tilted so that medially it reaches the hilum while laterally it lies further back and lower.
 */
const FISSURE = {
  obliqueR: plane3([-0.070, 1.36, -0.105], [-0.052, 1.285, -0.004], [-0.120, 1.15, 0.020], [0, 1, 0.5]),
  horizontalR: { n: norm([0, 1, -0.06]), p: [0, 1.290, 0.0] as V3 },
  obliqueL: plane3([0.070, 1.36, -0.105], [0.055, 1.290, -0.008], [0.120, 1.15, 0.020], [0, 1, 0.5]),
};
const GAP = 0.0018;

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
      // vagus nerves and the ligamentum arteriosum
      vesselCaps(MEDIASTINAL_THIN, CLEARANCE + 0.0012),
    ),
    0.008,
  );
}

/** Which lung each lobe belongs to and the fissure half-spaces that cut it out of that lung. */
export const LOBES: { id: LobeId; side: 1 | -1; cuts: HalfSpace[] }[] = [
  { id: 'ru', side: -1, cuts: [above(FISSURE.obliqueR), above(FISSURE.horizontalR)] },
  { id: 'rm', side: -1, cuts: [above(FISSURE.obliqueR), below(FISSURE.horizontalR)] },
  { id: 'rl', side: -1, cuts: [below(FISSURE.obliqueR)] },
  { id: 'lu', side: 1, cuts: [above(FISSURE.obliqueL)] },
  { id: 'll', side: 1, cuts: [below(FISSURE.obliqueL)] },
];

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
  return LOBES.map(({ id, side, cuts }) => ({
    id,
    node: S.tag(S.inter(body[side], ...cuts.map((h) => S.plane(h.n, h.o))), 'lung', LOBE_LABEL[id]),
  }));
}
