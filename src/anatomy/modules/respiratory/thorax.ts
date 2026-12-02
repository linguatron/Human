/**
 * Thoracic organs of the respiratory module: lungs (right: 3 lobes, left: 2 lobes with the cardiac
 * notch), the diaphragm (two domes + central tendon with the caval, oesophageal and aortic openings).
 *
 * Each lung is the pleural cavity of the chest (one ellipsoid ≥ 15 mm inside the skin: ribs,
 * intercostal muscles, fat) on its side of the midline, minus
 *  - the mediastinum: a replica of the cardio module's heart + pericardium, great vessels, trachea,
 *    oesophagus, vagus nerves, spine with the rib necks, lung roots, sternum (see neighbors.ts),
 *  - the diaphragm (the lung base rests on the dome).
 * Fissures are thin (≈1.8 mm) gaps between lobes, given by tilted planes.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { norm } from '../../../sdf/math';
import { AIRWAY, CLEARANCE, DIGESTIVE, LUNGS, TORSO, VERTEBRAE, VESSELS, mx } from '../../landmarks';
import { dot } from './util';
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
 * Abdominal side of the diaphragm (solid BELOW the upper surface of the muscle sheet).
 * Right dome top ≈ LUNGS.domeRightY, left ≈ domeLeftY, central tendon ≈ centralTendonY,
 * sloping down to the costodiaphragmatic recesses at the back and sides.
 */
export function domeBody(): SdfNode {
  const yR = LUNGS.domeRightY, yL = LUNGS.domeLeftY, yC = LUNGS.centralTendonY;
  return S.smooth(0.022,
    S.ellipsoid([-0.058, yR - 0.178, 0.004], [0.088, 0.178, 0.118]),
    S.ellipsoid([0.062, yL - 0.172, -0.002], [0.086, 0.172, 0.114]),
    // central tendon (the heart rests on it), rising towards the xiphoid in front
    S.ellipsoid([0.0, yC - 0.110, 0.020], [0.060, 0.110, 0.088]),
  );
}

/** Corridors piercing the diaphragm (oesophageal hiatus, aortic hiatus, caval foramen). */
function diaphragmOpenings(extra: number): SdfNode {
  const caps = (pts: V3[], r: number) => S.union(...pts.slice(1).map((p, i) => S.capsule(pts[i], p, r)));
  return S.union(
    caps(DIGESTIVE.esophagus.slice(4), 0.010 + extra),
    caps(VESSELS.aorta.slice(6), VESSELS.aortaRadius + 0.002 + extra),
    caps(VESSELS.ivc, 0.0125 + extra),
  );
}

/** Spinal column region (vertebral bodies, canal, posterior elements) to keep organs away from. */
function spineColumn(r: number, from: number, to: number, dz = -0.012): SdfNode {
  const pts = VERTEBRAE.slice(from, to + 1).map((v) => [0, v.c[1], v.c[2] + dz] as V3);
  return S.union(...pts.slice(1).map((p, i) => S.capsule(pts[i], p, r)));
}

export function diaphragm(): SdfNode {
  const sheet = S.inter(
    S.shell(domeBody(), 0.0015),
    // only where it spans the trunk (attached to the ribs / costal margin)
    lowerChest(0.010),
    // below the domes the ellipsoids' lower halves are discarded
    S.plane([0, -1, 0], -1.060),
  );
  return S.tag(S.subtract(
    sheet,
    S.union(diaphragmOpenings(0.0045), spineColumn(0.026, 16, 21)),
    0.002,
  ), 'diaphragm', 'resp_diaphragm');
}

// ───────────────────────── mediastinum ─────────────────────────

/**
 * Heart + pericardium envelope: the cardio module's heart (replica) with ~1.5 mm for the epicardial
 * fat and coronary vessels, plus the lower part of the pericardial sac down to the central tendon
 * (the heart of the shared landmarks sits ~5 cm above the diaphragm; the lungs flank this space
 * instead of creeping under the heart).
 */
function heartEnvelope(): SdfNode {
  return S.smooth(0.014,
    S.offset(heartReplica(), 0.0015),
    // lower pericardial sac between the ventricles and the central tendon
    S.ellipsoid([0.024, 1.180, 0.042], [0.036, 0.040, 0.026]),
  );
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
    caps(DIGESTIVE.esophagus, 0.010 + m),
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

/** Lung lobes as separate solids (organs layer), with fissure gaps between them. */
export function lungLobes(): { id: LobeId; node: SdfNode }[] {
  const body = { [-1]: lungBody(-1), [1]: lungBody(1) } as Record<1 | -1, SdfNode>;
  return LOBES.map(({ id, side, cuts }) => ({
    id,
    node: S.tag(S.inter(body[side], ...cuts.map((h) => S.plane(h.n, h.o))), 'lung', LOBE_LABEL[id]),
  }));
}
