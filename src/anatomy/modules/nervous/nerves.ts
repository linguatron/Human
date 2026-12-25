/**
 * Peripheral nerves (left authored, mirrored): brachial plexus → median, ulnar, radial nerves;
 * lumbosacral plexus → femoral and sciatic → tibial / common peroneal nerves; intercostal nerves
 * along the ribs; vagus nerves (asymmetric) from the medulla down the neck into the thorax.
 *
 * Routing keeps ≥ 3 mm from the cardio module's vessel lines (brachial / femoral / popliteal /
 * tibial arteries, carotids, jugular and subclavian vessels): limb nerves run posterior-medial.
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import { catmullRom } from '../../../sdf/math';
import { LIMBS, handLayout } from '../../landmarks';
import { add, sub, mul, norm, lerp, dot, mxp } from '../skeleton/util';
import { JUGULAR_FORAMEN_L } from '../skeleton/skull';
import { ribPath } from '../skeleton/thorax';
import { nerveExits } from './cord';

const NERVE = 'nerve';
const perp = (v: V3, d: V3): V3 => sub(v, mul(d, dot(v, d)));

/** Arm / forearm / thigh / leg frames (same conventions as the vessel routing). */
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

const nerve = (pts: V3[], r: number | number[], label: string, smooth = 3) =>
  S.tag(S.tube(pts, r, { smooth, t: NERVE }), NERVE, label);

function taper(n: number, a: number, b: number): number[] {
  return Array.from({ length: n }, (_, i) => a + (b - a) * (i / Math.max(1, n - 1)));
}

function upperLimb(): SdfNode {
  const { up, fo } = frames();
  const ex = nerveExits();
  const E = (name: string) => ex.find((e) => e.name === name)!.end;
  const H = handLayout();
  const at = (along: number, across: number, out: number): V3 =>
    add(add(add(H.wrist, mul(H.down, along)), mul(H.forward, across)), mul(H.palmNormal, out));
  const upperTrunk: V3 = [0.0470, 1.4810, -0.0215], lowerTrunk: V3 = [0.0480, 1.4540, -0.0250];
  const cord0: V3 = [0.0760, 1.4590, -0.0190];
  // cords run under the clavicle and the coracoid, behind the axillary artery, into the axilla
  const bundle: V3[] = [cord0, [0.1050, 1.4370, -0.0200], [0.1280, 1.4120, -0.0200], [0.1460, 1.3920, -0.0210]];
  const plexus = S.union(
    nerve([E('C5'), [0.0400, 1.5050, -0.0260], upperTrunk], 0.0019, 'nerv_brachial_plexus'),
    nerve([E('C6'), [0.0420, 1.4920, -0.0250], upperTrunk], 0.0020, 'nerv_brachial_plexus'),
    nerve([E('C7'), [0.0450, 1.4740, -0.0240], [0.0580, 1.4650, -0.0210], cord0], 0.0021, 'nerv_brachial_plexus'),
    nerve([E('C8'), [0.0420, 1.4580, -0.0270], lowerTrunk], 0.0020, 'nerv_brachial_plexus'),
    nerve([E('T1'), [0.0390, 1.4490, -0.0380], lowerTrunk], 0.0019, 'nerv_brachial_plexus'),
    nerve([upperTrunk, [0.0610, 1.4720, -0.0200], cord0], 0.0028, 'nerv_brachial_plexus'),
    nerve([lowerTrunk, [0.0620, 1.4560, -0.0220], cord0], 0.0028, 'nerv_brachial_plexus'),
    nerve(bundle, [0.0040, 0.0040, 0.0036, 0.0012], 'nerv_brachial_plexus'),
  );
  // the arm nerves begin inside the bundle and part from it little by little, while it runs out between them
  const ax = bundle.slice(1, 3);
  // median: lateral → in front of the elbow (medial to the brachial artery) → flexor side of the
  // forearm between the radial and ulnar arteries → carpal tunnel
  const median = nerve([...ax, up(0.10, 0.0300, -0.0120), up(0.25, 0.0220, -0.0090), up(0.45, 0.0200, -0.0070), up(0.65, 0.0190, -0.0030),
    up(0.85, 0.0190, 0.0080), up(0.98, 0.0180, 0.0165), fo(0.08, 0.0180, 0.0100), fo(0.20, 0.0185, 0.0050), fo(0.35, 0.0180, 0.0030),
    fo(0.60, 0.0175, 0.0030), fo(0.85, 0.0165, 0.0035), fo(0.97, 0.0140, 0.0035), at(0.012, 0.0020, 0.0080), at(0.040, 0.0040, 0.0066)], [...taper(14, 0.0019, 0.0017), 0.0015, 0.0013], 'nerv_median');
  const medDigits = S.union(
    nerve([at(0.040, 0.0040, 0.0066), at(0.062, 0.0150, 0.0060), at(0.080, 0.0240, 0.0055)], 0.0010, 'nerv_median', 3),
    nerve([at(0.040, 0.0040, 0.0066), at(0.070, 0.0080, 0.0062)], 0.0010, 'nerv_median', 1),
  );
  // ulnar: behind the medial epicondyle ("funny bone"), then along the ulnar (medial) side of the forearm
  const ulnar = nerve([...ax, [0.1420, 1.3930, -0.0235], up(0.10, 0.0360, -0.0160), up(0.25, 0.0300, -0.0190), up(0.45, 0.0260, -0.0200), up(0.70, 0.0240, -0.0170),
    up(0.90, 0.0230, -0.0140), up(0.98, 0.0235, -0.0125), fo(0.06, 0.0220, -0.0125), fo(0.15, 0.0200, -0.0140), fo(0.40, 0.0160, -0.0165),
    fo(0.70, 0.0105, -0.0160), fo(0.98, 0.0095, -0.0155), at(0.012, -0.0070, 0.0078), at(0.025, -0.0060, 0.0075), at(0.048, -0.0150, 0.0065)],
  [...taper(14, 0.0017, 0.0015), 0.0013, 0.0012, 0.0011], 'nerv_ulnar');
  const radial = nerve([...ax, [0.1440, 1.3950, -0.0260], [0.1630, 1.3835, -0.0365], up(0.22, 0.0160, -0.0210), up(0.35, 0.0060, -0.0200), up(0.48, -0.0050, -0.0190),
    up(0.62, -0.0140, -0.0120), up(0.80, -0.0200, 0.0000), up(0.95, -0.0220, 0.0130), fo(0.10, -0.0020, 0.0170),
    fo(0.40, 0.0020, 0.0185), fo(0.70, 0.0020, 0.0170), fo(0.90, 0.0000, 0.0165)], [0.0019, 0.0019, 0.0019, 0.0019, 0.0019, 0.0019, 0.0019, 0.0018, 0.0018, 0.0017, 0.0015, 0.0013, 0.0012, 0.0011], 'nerv_radial');
  return S.union(plexus, median, medDigits, ulnar, radial);
}

function lowerLimb(): SdfNode {
  const { th, sh } = frames();
  const ex = nerveExits();
  const E = (name: string) => ex.find((e) => e.name === name)!.end;
  const K = LIMBS.knee;
  // femoral nerve (L2–L4): along the psoas, in front of the hip joint, into the front of the thigh
  const f0: V3 = [0.0500, 0.9820, -0.0560];
  const femoral = S.union(
    nerve([E('L2'), [0.0400, 1.0250, -0.0580], f0], 0.0014, 'nerv_lumbosacral_plexus'),
    nerve([E('L3'), [0.0420, 1.0000, -0.0580], f0], 0.0015, 'nerv_lumbosacral_plexus'),
    nerve([E('L4'), [0.0440, 0.9850, -0.0600], f0], 0.0015, 'nerv_lumbosacral_plexus'),
    nerve([f0, [0.0590, 0.9620, -0.0320], [0.0700, 0.9460, -0.0120], [0.0755, 0.9290, 0.0210], [0.0820, 0.9050, 0.0400],
      [0.0880, 0.8800, 0.0470], [0.0920, 0.8660, 0.0500], th(0.12, -0.0040, 0.0520), th(0.20, -0.0060, 0.0500)],
    [0.0022, 0.0023, 0.0024, 0.0024, 0.0024, 0.0024, 0.0023, 0.0020, 0.0016], 'nerv_femoral'),
  );
  // sacral plexus (L4–S3) → sciatic nerve through the greater sciatic foramen
  const p0: V3 = [0.0420, 0.9050, -0.0640];
  const trunk: V3 = [0.0360, 0.9350, -0.0540];
  const plexus = S.union(
    nerve([E('L4'), [0.0330, 0.9700, -0.0600], trunk], 0.0017, 'nerv_lumbosacral_plexus'),
    nerve([E('L5'), [0.0330, 0.9500, -0.0600], trunk], 0.0019, 'nerv_lumbosacral_plexus'),
    nerve([trunk, p0], 0.0026, 'nerv_lumbosacral_plexus', 1),
    nerve([E('S1'), [0.0340, 0.9150, -0.0560], p0], 0.0020, 'nerv_lumbosacral_plexus'),
    nerve([E('S2'), [0.0330, 0.8990, -0.0600], p0], 0.0019, 'nerv_lumbosacral_plexus'),
    nerve([E('S3'), [0.0320, 0.8850, -0.0640], p0], 0.0016, 'nerv_lumbosacral_plexus'),
  );
  const bif = th(0.82, -0.0080, -0.0340);
  const sciatic = nerve([p0, [0.0560, 0.8930, -0.0740], [0.0740, 0.8730, -0.0680], [0.0900, 0.8520, -0.0550], th(0.15, -0.0120, -0.0400),
    th(0.30, -0.0080, -0.0400), th(0.50, -0.0050, -0.0400), th(0.70, -0.0060, -0.0380), bif],
  [0.0036, 0.0040, 0.0042, 0.0042, 0.0042, 0.0041, 0.0040, 0.0038, 0.0036], 'nerv_sciatic');
  // tibial nerve: through the popliteal fossa lateral-posterior to the popliteal vessels, then deep in the calf
  const tibial = nerve([bif, add(K, [0.0175, 0.0400, -0.0300]), add(K, [0.0175, 0.0200, -0.0320]), add(K, [0.0200, 0.0000, -0.0280]),
    add(K, [0.0215, -0.0200, -0.0275]), add(K, [0.0190, -0.0400, -0.0300]), sh(0.22, 0.0040, -0.0280), sh(0.45, -0.0010, -0.0270),
    sh(0.70, -0.0040, -0.0260), sh(0.90, -0.0100, -0.0235), sh(1.00, -0.0150, -0.0240)],
  taper(11, 0.0028, 0.0020), 'nerv_tibial');
  // common peroneal: behind the lateral femoral condyle, around the neck of the fibula, then forwards
  const peroneal = nerve([bif, th(0.92, -0.0220, -0.0320), add(K, [0.0300, -0.0060, -0.0310]), add(K, [0.0345, -0.0220, -0.0265]), add(K, [0.0365, -0.0340, -0.0215]),
    add(K, [0.0390, -0.0450, -0.0120]), add(K, [0.0385, -0.0540, -0.0020]), add(K, [0.0340, -0.0620, 0.0080]), sh(0.18, 0.0240, 0.0060), sh(0.40, 0.0220, 0.0080), sh(0.70, 0.0190, 0.0090), sh(0.88, 0.0160, 0.0100)],
  taper(12, 0.0021, 0.0013), 'nerv_peroneal');
  return S.union(femoral, plexus, sciatic, tibial, peroneal);
}

/** Intercostal nerves T1–T11 + subcostal (T12) in the costal grooves along the lower rib borders. */
function intercostals(): SdfNode {
  const ex = nerveExits();
  const parts: SdfNode[] = [];
  for (let n = 1; n <= 12; n++) {
    const e = ex.find((x) => x.name === `T${n}`)!.end;
    const P = ribPath(n, 1);
    // out of the ganglion in one bend, under the artery (cardio/vessels.ts), into the groove halfway between the
    // tubercle and the angle of the rib (by way of the tubercle, medial to the end of the root, it made a hook)
    const g = catmullRom(P, 4)[10];
    const pts: V3[] = [add(e, [-0.0145, 0, -0.0010]), [e[0], e[1] + 0.0007, e[2] + (g[2] - e[2]) * (n === 11 ? 0.62 : 0.40)],
      add(g, n === 11 ? [0.0010, -0.0100, -0.0025] : [0, -0.0090, 0])];
    // T1 is tiny (it mostly joins the brachial plexus); the costal-cartilage end of ribs 7–10 curves
    // up towards the costal margin and T12 stops at the free tip of its rib: end before those parts
    const last = n === 1 ? P.length - 5 : n >= 7 && n <= 10 ? P.length - 2 : n === 12 ? P.length - 2 : P.length - 1;
    // along the rib in the chest wall behind the pleura, in the costal groove at the lower border of the rib
    const drop = n >= 11 ? -0.0072 : -0.0075;
    const outward = n >= 11 ? 0.0030 : n >= 10 ? 0.0015 : 0.0005;
    for (const p of P.slice(3, last + 1)) {
      const inward = norm([-p[0], 0, -(p[2] + 0.012)]);
      pts.push(add(add(p, [0, drop, 0]), mul(inward, -outward)));
    }
    parts.push(S.tube(catmullRom(pts, 3), 0.0011, { t: NERVE }));
  }
  return S.tag(S.union(...parts), NERVE, 'nerv_intercostal');
}

/** Vagus nerves: medulla → jugular foramen → carotid sheath → thorax (left anterior, right posterior to the oesophagus). */
function vagi(): SdfNode {
  const jf = JUGULAR_FORAMEN_L;
  const neck: V3[] = [[0.0075, 1.6090, -0.0262], [0.0160, 1.6075, -0.0240], [jf[0], jf[1], jf[2]], [0.0245, 1.5920, -0.0225],
    [0.0260, 1.5850, -0.0250], [0.0280, 1.5650, -0.0180], [0.0310, 1.5400, -0.0100], [0.0310, 1.5000, -0.0070], [0.0310, 1.4600, -0.0060]];
  // (between the left common carotid and subclavian arteries onto the left side of the aortic arch, whose
  // top lies ≈ 2.5 cm below the jugular notch: landmarks.ts VESSELS.aorta; it lies ≈ 2 mm off the wall of
  // the arch, inside the left lung's aortic impression)
  const left = [...neck, [0.0290, 1.4300, -0.0040], [0.0304, 1.4014, 0.0017], [0.0402, 1.3927, 0.0057], [0.0500, 1.3794, 0.0023], [0.0498, 1.3557, -0.0069],
    [0.0420, 1.3300, -0.0160], [0.0280, 1.3000, -0.0220], [0.0185, 1.2700, -0.0290], [0.0225, 1.2300, -0.0250], [0.0240, 1.2120, -0.0145],
    [0.0225, 1.1980, -0.0060], [0.0250, 1.1860, -0.0025]] as V3[];
  // the left vagus ends as the anterior vagal trunk on the front of the oesophagus at the hiatus, the
  // right one as the posterior trunk behind it (the hiatus lies at ≈ 1.18–1.19, digestive/layout.ts)
  const right = [...neck.map(mxp), [-0.0280, 1.4400, -0.0120], [-0.0260, 1.4320, -0.0160], [-0.0220, 1.4000, -0.0160], [-0.0180, 1.3300, -0.0260],
    [-0.0120, 1.2800, -0.0340], [-0.0060, 1.2200, -0.0320], [0.0050, 1.1990, -0.0315], [0.0095, 1.1880, -0.0300]] as V3[];
  return S.union(
    nerve(left, 0.0015, 'nerv_vagus'),
    nerve(right, 0.0015, 'nerv_vagus'),
  );
}

export function peripheralNerves(): SdfNode {
  const limbs = S.union(upperLimb(), lowerLimb(), intercostals());
  return S.union(limbs, S.mirrorX(limbs), vagi());
}
