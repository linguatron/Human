/**
 * Neurovascular corridors the muscles keep free (left side; mirrored with the muscles).
 *
 * Vessels come from cardio/vessels.ts buildVessels() (the same centrelines and radii the cardio
 * module builds); nerves repeat the control points of nervous/nerves.ts (frames and routing of the
 * limb nerves, intercostal nerves on ribPath()). Each corridor is a chain of capsules around the
 * centreline: lumen / nerve radius + wall + CLEARANCE + a small margin for the spline sagging between
 * the coarse samples. Muscles subtract only the capsules near them (util.ts flesh()).
 */
import type { V3 } from '../../../sdf/types';
import { CLEARANCE, LIMBS, handLayout } from '../../landmarks';
import { buildVessels } from '../cardio/vessels';
import { vesselSamples } from '../cardio/geom';
import { nerveExits } from '../nervous/cord';
import { ribPath } from '../skeleton/thorax';
import { add, sub, mul, norm, lerp, dot, segsAlong, type Seg } from './util';

const WALL: Record<string, number> = { aorta: 0.0020, arteries: 0.0014, arteries_small: 0.0011, veins: 0.0011 };
const MARGIN = 0.0015;

/** Vessels (left side) the muscles of the upper / lower limb keep clear of. */
const ARM_VESSELS = ['axa_l', 'bra_l', 'rad_l', 'uln_l', 'sca_l', 'sclv_l', 'ijv_l', 'cca_l'];
const LEG_VESSELS = ['eia_l', 'fem_a_l', 'pfa_l', 'pop_a_l', 'ata_l', 'pta_l', 'eiv_l', 'fem_v_l', 'pop_v_l', 'iia_l', 'cia_l', 'civ_l'];

/** Left vessels whose right counterparts differ from their mirror image by millimetres. */
const ASYMMETRIC = ['eiv_l', 'civ_l', 'cia_l', 'eia_l', 'iia_l'];

function vesselSegs(ids: string[]): Seg[] {
  const out: Seg[] = [];
  for (const v of buildVessels().vessels) {
    // the right iliac vessels mirrored onto the left too: the muscles are mirrored as a whole, while
    // these vessels are not symmetric (the right-sided inferior vena cava)
    const right = v.id.endsWith('_r') && ASYMMETRIC.includes(v.id.replace(/_r$/, '_l')) && ids.includes(v.id.replace(/_r$/, '_l'));
    if (!ids.includes(v.id) && !right) continue;
    const pts = right ? v.pts.map((p): V3 => [-p[0], p[1], p[2]]) : v.pts;
    // the control polygon (the spline sags ≤ 1 mm from it on these gently curved vessels: MARGIN)
    out.push(...segsAlong(pts, v.r.map((x) => x + (WALL[v.sys] ?? 0.0014) + CLEARANCE + MARGIN)));
  }
  return out;
}

const perp = (v: V3, d: V3): V3 => sub(v, mul(d, dot(v, d)));

/** The limb frames of nervous/nerves.ts. */
function frames() {
  const d1 = norm(sub(LIMBS.elbow, LIMBS.shoulder));
  const med1 = norm(perp([-1, 0, 0], d1)), ant1 = norm(perp([0, 0, 1], d1));
  const d2 = norm(sub(LIMBS.wrist, LIMBS.elbow));
  const flex2 = norm(perp([-1, 0, 0], d2)), rad2 = norm(perp([0, 0, 1], d2));
  const l1 = norm(sub(LIMBS.knee, LIMBS.hip));
  const lmed1 = norm(perp([-1, 0, 0], l1)), lant1 = norm(perp([0, 0, 1], l1));
  const l2 = norm(sub(LIMBS.ankle, LIMBS.knee));
  const lat2 = norm(perp([1, 0, 0], l2)), lant2 = norm(perp([0, 0, 1], l2));
  return {
    up: (t: number, m: number, a: number): V3 => add(add(lerp(LIMBS.shoulder, LIMBS.elbow, t), mul(med1, m)), mul(ant1, a)),
    fo: (t: number, f: number, r: number): V3 => add(add(lerp(LIMBS.elbow, LIMBS.wrist, t), mul(flex2, f)), mul(rad2, r)),
    th: (t: number, m: number, a: number): V3 => add(add(lerp(LIMBS.hip, LIMBS.knee, t), mul(lmed1, m)), mul(lant1, a)),
    sh: (t: number, l: number, a: number): V3 => add(add(lerp(LIMBS.knee, LIMBS.ankle, t), mul(lat2, l)), mul(lant2, a)),
  };
}

function nerve(pts: V3[], r: number | number[], smooth = 3): Seg[] {
  void smooth; // the control polygon is used (see vesselSegs)
  const R = typeof r === 'number' ? pts.map(() => r) : r;
  return segsAlong(pts, R.map((x) => x + CLEARANCE + MARGIN));
}

const taper = (n: number, a: number, b: number) => Array.from({ length: n }, (_, i) => a + (b - a) * (i / Math.max(1, n - 1)));

function upperLimbNerves(): Seg[] {
  const { up, fo } = frames();
  const H = handLayout();
  const at = (along: number, across: number, out: number): V3 =>
    add(add(add(H.wrist, mul(H.down, along)), mul(H.forward, across)), mul(H.palmNormal, out));
  const ex = nerveExits();
  const E = (name: string) => ex.find((e) => e.name === name)!.end;
  const upperTrunk: V3 = [0.0470, 1.4810, -0.0215], lowerTrunk: V3 = [0.0480, 1.4540, -0.0250];
  const cord0: V3 = [0.0760, 1.4590, -0.0190];
  const bundle: V3[] = [cord0, [0.1050, 1.4370, -0.0200], [0.1280, 1.4120, -0.0200], [0.1460, 1.3920, -0.0210]];
  const ax = bundle[bundle.length - 1];
  return [
    // brachial plexus: roots C5–T1, trunks, the bundle of cords to the axilla
    ...nerve([E('C5'), [0.0400, 1.5050, -0.0260], upperTrunk], 0.0019),
    ...nerve([E('C6'), [0.0420, 1.4920, -0.0250], upperTrunk], 0.0020),
    ...nerve([E('C7'), [0.0450, 1.4740, -0.0240], [0.0580, 1.4650, -0.0210], cord0], 0.0021),
    ...nerve([E('C8'), [0.0420, 1.4580, -0.0270], lowerTrunk], 0.0020),
    ...nerve([E('T1'), [0.0390, 1.4490, -0.0380], lowerTrunk], 0.0019),
    ...nerve([upperTrunk, [0.0610, 1.4720, -0.0200], cord0], 0.0028),
    ...nerve([lowerTrunk, [0.0620, 1.4560, -0.0220], cord0], 0.0028),
    ...nerve(bundle, [0.0040, 0.0040, 0.0038, 0.0036]),
    // digital branches of the median nerve in the palm
    ...nerve([at(0.040, 0.0040, 0.0066), at(0.062, 0.0150, 0.0060), at(0.080, 0.0240, 0.0055)], 0.0010),
    ...nerve([at(0.040, 0.0040, 0.0066), at(0.070, 0.0080, 0.0062)], 0.0010),
    ...nerve([ax, up(0.10, 0.0300, -0.0120), up(0.25, 0.0220, -0.0090), up(0.45, 0.0200, -0.0070), up(0.65, 0.0190, -0.0030),
      up(0.85, 0.0190, 0.0080), up(0.98, 0.0180, 0.0165), fo(0.08, 0.0180, 0.0100), fo(0.20, 0.0185, 0.0050), fo(0.35, 0.0180, 0.0030),
      fo(0.60, 0.0175, 0.0030), fo(0.85, 0.0165, 0.0035), fo(0.97, 0.0140, 0.0035), at(0.012, 0.0020, 0.0080), at(0.040, 0.0040, 0.0066)],
    [...taper(13, 0.0019, 0.0017), 0.0015, 0.0013]),
    ...nerve([ax, up(0.10, 0.0360, -0.0160), up(0.25, 0.0300, -0.0190), up(0.45, 0.0260, -0.0200), up(0.70, 0.0240, -0.0170),
      up(0.90, 0.0230, -0.0140), up(0.98, 0.0235, -0.0125), fo(0.06, 0.0220, -0.0125), fo(0.15, 0.0200, -0.0140), fo(0.40, 0.0160, -0.0165),
      fo(0.70, 0.0105, -0.0160), fo(0.98, 0.0095, -0.0155), at(0.012, -0.0070, 0.0078), at(0.025, -0.0060, 0.0075), at(0.048, -0.0150, 0.0065)],
    [...taper(12, 0.0017, 0.0015), 0.0013, 0.0012, 0.0011]),
    ...nerve([ax, up(0.10, 0.0220, -0.0200), up(0.22, 0.0160, -0.0210), up(0.35, 0.0060, -0.0200), up(0.48, -0.0050, -0.0190),
      up(0.62, -0.0140, -0.0120), up(0.80, -0.0200, 0.0000), up(0.95, -0.0220, 0.0130), fo(0.10, -0.0020, 0.0170),
      fo(0.40, 0.0020, 0.0185), fo(0.70, 0.0020, 0.0170), fo(0.90, 0.0000, 0.0165)],
    [0.0019, 0.0019, 0.0019, 0.0019, 0.0019, 0.0018, 0.0018, 0.0017, 0.0015, 0.0013, 0.0012, 0.0011]),
  ];
}

function lowerLimbNerves(): Seg[] {
  const { th, sh } = frames();
  const ex = nerveExits();
  const E = (name: string) => ex.find((e) => e.name === name)!.end;
  const K = LIMBS.knee;
  const f0: V3 = [0.0500, 0.9820, -0.0560];
  const p0: V3 = [0.0420, 0.9050, -0.0640];
  const trunk: V3 = [0.0360, 0.9350, -0.0540];
  const bif = th(0.82, -0.0080, -0.0340);
  return [
    ...nerve([E('L2'), [0.0400, 1.0250, -0.0580], f0], 0.0014),
    ...nerve([E('L3'), [0.0420, 1.0000, -0.0580], f0], 0.0015),
    ...nerve([E('L4'), [0.0440, 0.9850, -0.0600], f0], 0.0015),
    ...nerve([f0, [0.0590, 0.9620, -0.0320], [0.0700, 0.9460, -0.0120], [0.0755, 0.9290, 0.0210], [0.0820, 0.9050, 0.0400],
      [0.0880, 0.8800, 0.0470], [0.0920, 0.8660, 0.0500], th(0.12, -0.0040, 0.0520), th(0.20, -0.0060, 0.0500)],
    [0.0022, 0.0023, 0.0024, 0.0024, 0.0024, 0.0024, 0.0023, 0.0020, 0.0016]),
    ...nerve([E('L4'), [0.0330, 0.9700, -0.0600], trunk], 0.0017),
    ...nerve([E('L5'), [0.0330, 0.9500, -0.0600], trunk], 0.0019),
    ...nerve([trunk, p0], 0.0026, 1),
    ...nerve([E('S1'), [0.0340, 0.9150, -0.0560], p0], 0.0020),
    ...nerve([E('S2'), [0.0330, 0.8990, -0.0600], p0], 0.0019),
    ...nerve([E('S3'), [0.0320, 0.8850, -0.0640], p0], 0.0016),
    ...nerve([p0, [0.0560, 0.8930, -0.0740], [0.0740, 0.8730, -0.0680], [0.0900, 0.8520, -0.0550], th(0.15, -0.0120, -0.0400),
      th(0.30, -0.0080, -0.0400), th(0.50, -0.0050, -0.0400), th(0.70, -0.0060, -0.0380), bif],
    [0.0036, 0.0040, 0.0042, 0.0042, 0.0042, 0.0041, 0.0040, 0.0038, 0.0036]),
    ...nerve([bif, add(K, [0.0175, 0.0400, -0.0300]), add(K, [0.0175, 0.0200, -0.0320]), add(K, [0.0200, 0.0000, -0.0280]),
      add(K, [0.0215, -0.0200, -0.0275]), add(K, [0.0190, -0.0400, -0.0300]), sh(0.22, 0.0040, -0.0280), sh(0.45, -0.0010, -0.0270),
      sh(0.70, -0.0040, -0.0260), sh(0.90, -0.0100, -0.0235), sh(1.00, -0.0150, -0.0240)],
    taper(11, 0.0028, 0.0020)),
    ...nerve([bif, th(0.92, -0.0220, -0.0320), add(K, [0.0300, -0.0060, -0.0310]), add(K, [0.0345, -0.0220, -0.0265]), add(K, [0.0365, -0.0340, -0.0215]),
      add(K, [0.0390, -0.0450, -0.0120]), add(K, [0.0385, -0.0540, -0.0020]), add(K, [0.0340, -0.0620, 0.0080]), sh(0.18, 0.0240, 0.0060), sh(0.40, 0.0220, 0.0080), sh(0.70, 0.0190, 0.0090), sh(0.88, 0.0160, 0.0100)],
    taper(12, 0.0021, 0.0013)),
  ];
}

/**
 * Control points of the intercostal nerves T1–T12 (left; nervous/nerves.ts intercostals(): from the
 * spinal nerve, then from the tubercle of the rib on along its lower border, in the costal groove).
 */
export function intercostalNervePaths(): V3[][] {
  const ex = nerveExits();
  const out: V3[][] = [];
  for (let n = 1; n <= 12; n++) {
    const e = ex.find((x) => x.name === `T${n}`)!.end;
    const P = ribPath(n, 1);
    const pts: V3[] = [e];
    const last = n === 1 ? P.length - 5 : n >= 7 && n <= 10 ? P.length - 2 : n === 12 ? P.length - 2 : P.length - 1;
    const drop = n >= 11 ? -0.0072 : -0.0075;
    const outward = n >= 11 ? 0.0030 : n >= 10 ? 0.0015 : 0.0005;
    for (let i = 2; i <= last; i++) {
      const p = P[i];
      const inward = norm([-p[0], 0, -(p[2] + 0.012)]);
      pts.push(add(add(p, [0, drop, 0]), mul(inward, -outward)));
    }
    out.push(pts);
  }
  return out;
}

/** Intercostal nerves (nervous/nerves.ts intercostals(): along the lower border of each rib). */
function intercostalNerves(): Seg[] {
  return intercostalNervePaths().flatMap((pts) => segsAlong(pts, 0.0011 + CLEARANCE + MARGIN, 0.0018));
}

/**
 * Posterior intercostal arteries (cardio/vessels.ts intercostals(): from the aorta round the vertebral
 * bodies into the intercostal spaces and from the angle of the rib in the costal groove, ≈ 3 mm above
 * and inside the intercostal nerves). The right ones are not mirror images of the left ones (they cross
 * the vertebral bodies): mirrored onto the left side too.
 */
function intercostalArteries(): Seg[] {
  const out: Seg[] = [];
  for (const v of buildVessels().vessels) {
    if (!/^ic\d+_[lr]$/.test(v.id)) continue;
    const s = vesselSamples(v);
    const pts = v.id.endsWith('_r') ? s.p.map((p): V3 => [-p[0], p[1], p[2]]) : s.p;
    out.push(...segsAlong(pts, s.r.map((x) => x + WALL.arteries_small + CLEARANCE + MARGIN), 0.0018));
  }
  return out;
}

export interface Corridors {
  /** Arm, forearm and hand: axillary / brachial / radial / ulnar vessels, plexus, median / ulnar / radial nerves. */
  arm: Seg[];
  /** Pelvis, thigh and leg: iliac / femoral / popliteal / tibial vessels, lumbosacral plexus and its nerves. */
  leg: Seg[];
  /** Intercostal nerves and posterior intercostal arteries (thoracic wall). */
  chest: Seg[];
}

export function corridors(): Corridors {
  return {
    arm: [...vesselSegs(ARM_VESSELS), ...upperLimbNerves()],
    leg: [...vesselSegs(LEG_VESSELS), ...lowerLimbNerves()],
    chest: [...intercostalNerves(), ...intercostalArteries()],
  };
}
