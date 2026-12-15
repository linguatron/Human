/**
 * Muscles of the shoulder, arm, forearm and hand (LEFT side; muscles.ts mirrors them).
 *
 * Arm and forearm are split into sectors around the limb axis (util.ts limbFrame / wedge): θ = 0 is
 * the front (+Z), θ = 90° lateral (+X). In this A-pose the forearm is in the mid-position: the thumb
 * (radius) points forward, the palm faces the thigh — so on the forearm θ ≈ 90° is the dorsal
 * (extensor) side and θ ≈ 270° the palmar (flexor) side. Superficial muscles fill their sector out to
 * the skin clip; deep ones lie inside a cone around the axis (axisCone) and show only where no
 * superficial muscle covers them. Tendons run from the end of the bellies to their insertions.
 * Each region is one group (util.ts assemble): one skin clip and one set of corridors per group.
 */
import type { FiberSpec, M3, SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { LIMBS, handLayout } from '../../landmarks';
import { HUMERAL_HEAD_R } from '../skeleton/shoulder';
import { bladeZ } from '../skeleton/thorax';
import {
  add, sub, mul, norm, lerp, cross, dot, limbFrame, wedge, axisBelly, axisCone, spindle, roundSpindle, tendon,
  flatTendon, halfSpace, skinClip, ortho, muscle, assemble, envOf, pruneNode, nodeBox, nodeBoxes, channelsNear, GAP, APONEUROSIS, MUSCLE, PRUNE_SAFETY,
  type LimbFrame, type MPart, type Seg,
} from './util';
import { skinRegions, type SkinRegions } from './skin';
import { corridors } from './channels';
import { ribCageKeepout, scapulaCostal } from './keepouts';

export const UA = limbFrame(LIMBS.shoulder, LIMBS.elbow);
export const FA = limbFrame(LIMBS.elbow, LIMBS.wrist);
const SH = LIMBS.shoulder, EL = LIMBS.elbow, WR = LIMBS.wrist;

/** Plane through p1, p2, p3 whose solid side contains `inside` (pulled in by gap). */
export function plane3(p1: V3, p2: V3, p3: V3, inside: V3, gap = 0): SdfNode {
  let n = norm(cross(sub(p2, p1), sub(p3, p1)));
  if (dot(sub(inside, p1), n) > 0) n = mul(n, -1);
  return halfSpace(n, p1, gap);
}

/** World→local frame with local Y along d and local X towards xHint. */
export function frameAlong(d: V3, xHint: V3): M3 {
  const ey = norm(d), ex = ortho(xHint, ey), ez = cross(ex, ey);
  return [ex[0], ex[1], ex[2], ey[0], ey[1], ey[2], ez[0], ez[1], ez[2]];
}

// ───────────────────────── scapula reference points (as skeleton/shoulder.ts places them) ─────────────────────────

/**
 * Point at (x, y) of the centre plane of the scapular blade (skeleton/thorax.ts bladeZ()) moved back by
 * `gap` − 5.5 mm (a smaller gap: in front of the plane, towards the ribs).
 */
export function bladeAt(x: number, y: number, gap = 0.0055): V3 {
  return [x, y, bladeZ(x, y) - (gap - 0.0055)];
}
/** Posterior normal of the blade (approximate, left). */
export const BLADE_N: V3 = norm([0.35, 0.05, -1]);
export const SCAP = {
  inferior: bladeAt(0.0920, 1.2580),
  superior: bladeAt(0.0770, 1.4285, 0.0070),
  spineRoot: bladeAt(0.0680, 1.3900),
  medialMid: bladeAt(0.0700, 1.3500),
  infraglenoid: [0.1320, 1.3680, -0.0560] as V3,
  coracoidTip: [0.1530, 1.4290, 0.0140] as V3,
  acromion: [0.1725, 1.4525, -0.0170] as V3,
};

// ───────────────────────── bone attachment points ─────────────────────────

/** Skeleton limb frame (skeleton/limbs.ts limbFrame): along d, lateral ≈ +x, anterior. */
function boneFrame(a: V3, b: V3) {
  const d = norm(sub(b, a));
  const lat = norm(sub([1, 0, 0], mul(d, d[0])));
  const ant = norm(cross(d, lat));
  return (o: V3, along: number, l: number, n: number): V3 => add(add(add(o, mul(d, along)), mul(lat, l)), mul(ant, n));
}
const HP = boneFrame(SH, EL);
const FP = boneFrame(EL, WR);
export const HUM = {
  greaterTubercle: HP(SH, 0.006, 0.0165, 0.004),
  lesserTubercle: HP(SH, 0.012, 0.004, 0.0160),
  deltoidTuberosity: HP(SH, 0.120, 0.0105, 0.003),
  /** crest of the greater tubercle (pectoralis major), sulcus floor (latissimus), crest of the lesser tubercle (teres major) */
  crestGreater: HP(SH, 0.060, 0.0090, 0.0100),
  sulcus: HP(SH, 0.050, 0.0030, 0.0110),
  crestLesser: HP(SH, 0.060, -0.0040, 0.0100),
  midMedial: HP(SH, 0.150, -0.0100, 0.0020),
  medialEpicondyle: HP(EL, -0.008, -0.0300, -0.002),
  lateralEpicondyle: HP(EL, -0.008, 0.0235, -0.001),
  olecranon: HP(EL, -0.006, -0.0105, -0.0140),
};
export const FORE = {
  radialTuberosity: FP(EL, 0.036, 0.0065, 0.0010),
  ulnarTuberosity: FP(EL, 0.026, -0.0085, 0.0060),
  radialStyloid: add(WR, [0, 0, 0.0160]),
  radiusMidLateral: FP(EL, 0.115, 0.0150, 0.0040),
};

// ───────────────────────── hand reference points ─────────────────────────

const H = handLayout();
const hAcross = ortho(H.forward, H.down);       // across the palm towards the thumb
const hDorsal = norm(cross(hAcross, H.down));   // back of the hand
/** Hand point: along the hand from the wrist, across (towards the thumb), dorsal (+) / palmar (−). */
export const HA = (along: number, across: number, dorsal: number): V3 =>
  add(H.wrist, add(mul(H.down, along), add(mul(hAcross, across), mul(hDorsal, dorsal))));
const MC_ACROSS = [0, 0.0072, -0.0015, -0.0105, -0.0175];
const mcBase = (k: number, dorsal: number): V3 => HA(0.031, MC_ACROSS[k], dorsal);

// ───────────────────────── sector muscles ─────────────────────────

interface SectorOpts {
  /** belly centre distance from the axis, across half-width, radial half-thickness (default: from the skin radius) */
  off?: number; W?: number; T?: number; thc?: number;
  /** deep muscle: inside this cone (geometry and label) */
  deep?: SdfNode;
  /** superficial muscle: its label copy outside this cone */
  outside?: SdfNode;
  /** label copy out of these envelopes (muscles lying on top) */
  under?: SdfNode[];
  tendons?: SdfNode[];
  /** Fibre direction (default 'each': the belly along the limb axis). */
  fb?: FiberSpec;
}

/** Mean skin radius (m) along a limb segment, sampled from the body hull (s = 0, 0.1, … 1). */
const SKIN_R: Record<string, number[]> = {
  UA: [0.046, 0.050, 0.046, 0.044, 0.044, 0.044, 0.042, 0.039, 0.037, 0.036, 0.039],
  FA: [0.039, 0.038, 0.040, 0.040, 0.038, 0.034, 0.029, 0.026, 0.025, 0.026, 0.028],
  TH: [0.085, 0.082, 0.080, 0.077, 0.075, 0.072, 0.069, 0.064, 0.058, 0.053, 0.052],
  LG: [0.052, 0.049, 0.050, 0.051, 0.048, 0.045, 0.043, 0.040, 0.037, 0.035, 0.038],
};
export function skinR(key: string, s: number): number {
  const t = SKIN_R[key];
  const x = Math.min(Math.max(s, 0), 1) * 10, i = Math.min(Math.floor(x), 9);
  return t[i] + (t[i + 1] - t[i]) * (x - i);
}

/**
 * Sector muscle: a rounded belly (ellipsoid along the axis s0 … s1, centred `off` from the axis towards
 * θc, half-width W across, half-thickness T radially) inside the wedge θ0 … θ1. By default the belly
 * is sized from the skin radius so that its crown is trimmed by the skin clip and its flanks fall
 * away into the grooves next to its neighbours.
 */
function sector(label: string, F: LimbFrame, key: string, s0: number, s1: number, th0: number, th1: number, o: SectorOpts = {}): MPart {
  const rs = skinR(key, (s0 + s1) / 2);
  const span = ((th1 - th0) * Math.PI) / 180;
  const off = o.off ?? 0.45 * rs;
  const T = o.T ?? 0.62 * rs;
  const W = o.W ?? Math.max(0.006, 0.5 * span * (off + 0.25 * T) + 0.002);
  const thc = o.thc ?? (th0 + th1) / 2;
  const a = add(F.ax(s0), mul(F.dir(thc), off)), b = add(F.ax(s1), mul(F.dir(thc), off));
  const belly = spindle(a, b, 2 * W, 2 * T, F.dir(thc));
  const geom: SdfNode[] = [belly, ...wedge(F, th0, th1)];
  if (o.deep) geom.push(o.deep);
  const labelParts: SdfNode[] = [];
  // (o.outside only documents the layer: the superficial belly is far more negative on its own surface)
  for (const u of o.under ?? []) labelParts.push(S.neg(u));
  // the label copy: the belly alone (neighbouring bellies barely overlap), inside the deep cone if any
  const core = o.deep ? S.inter(geom[0], o.deep) : geom[0];
  return muscle(label, geom, { labelParts, tendons: o.tendons, core, fb: o.fb });
}

// ───────────────────────── shoulder ─────────────────────────

/** Floor of the subscapularis: this far outside the bed of the rib cage (under the blade the serratus
 * anterior lies between them, trunk.ts chest()). */
export const SUBSC_OFF = 0.0021;
/** Depth of the subscapular fossa the subscapularis fills: from the centre plane of the blade towards the ribs (to its floor). */
const SUBSC_FOSSA = 0.016;
/**
 * The body of the subscapularis before its floor: it fills the subscapular fossa — the space on the costal
 * face of the blade (keepouts.ts scapulaCostal(), its back face inside the bone), 2 mm short of the
 * borders of the blade — and converges on the lesser tubercle in front of the shoulder joint (a fan of
 * spindles from the fossa). Built once.
 */
export function subscapBody(): SdfNode {
  if (sscBody) return sscBody;
  const fan = [bladeAt(0.0850, 1.3100, -0.0045), bladeAt(0.0820, 1.3750, -0.0045), bladeAt(0.1060, 1.3400, -0.0035)]
    .map((p) => spindle(p, add(HUM.lesserTubercle, [-0.003, -0.002, -0.004]), 0.040, 0.007, BLADE_N, 0.004));
  return (sscBody = S.smooth(0.006, ...fan, scapulaCostal(SUBSC_FOSSA, -0.002)));
}
let sscBody: SdfNode | null = null;

function shoulder(sk: SkinRegions, segs: Seg[], chestSegs: Seg[]): { nodes: SdfNode[]; deltEnv: SdfNode } {
  const T = add(HUM.deltoidTuberosity, mul(UA.dir(90), 0.004));
  const m = frameAlong(UA.d, UA.dir(90));
  // deltoid: thick cap over the shoulder joint, V-shaped down to the deltoid tuberosity
  const cap = S.ellipsoid(add(add(SH, mul(UA.dir(90), 0.010)), mul(UA.d, 0.028)), [0.062, 0.095, 0.066], { m, t: MUSCLE });
  const clav: V3 = [0.1150, 1.4480, 0.0310], spine: V3 = [0.1150, 1.4220, -0.0720];
  const inPt = add(SH, mul(UA.dir(90), 0.03));
  const ant = plane3(clav, T, add(clav, [-0.03, 0.0, -0.05]), inPt, GAP);
  const post = plane3(spine, T, add(spine, [-0.03, 0, 0.05]), inPt, GAP);
  // (its origin: the front of the lateral clavicle, the lateral margin of the acromion, the spine of the
  // scapula — the upper border lies level with the top of the acromion, which stays bare)
  const top = plane3([0.1100, 1.4530, 0.0360], [0.1820, 1.4560, -0.0190], [0.1100, 1.4330, -0.0740], add(SH, [0.03, -0.04, 0]), GAP);
  // the space under it: the humeral head, the greater tubercle and the surgical neck grown by the
  // subacromial (subdeltoid) bursa and the cuff tendons, 3.5 mm — the deltoid covers the head from the
  // clavicle and the acromion down (the skin over the front of the shoulder is only ≈ 18 mm above the
  // head: a looser hollow left the top of the head bare between the clavicle and the deltoid)
  const hollow = S.smooth(0.008,
    S.sphere(SH, HUMERAL_HEAD_R + 0.0035),
    S.sphere(HUM.greaterTubercle, 0.0125 + 0.0035),
    S.cone(HP(SH, 0.012, 0.006, 0), HP(SH, 0.080, 0.004, 0.001), 0.0170 + 0.0035, 0.0118 + 0.0040));
  // (its fibres converge on the deltoid tuberosity: the fan's centre 25 mm beyond it, down the arm)
  const delt = muscle('musc_deltoid', [cap, ant, post, top, S.neg(hollow)], { k: 0.004, core: S.inter(cap, ant, post, top, S.neg(hollow)), fb: S.fan(add(T, mul(UA.d, 0.025))) });
  const deltEnv = envOf(delt);

  // rotator cuff and teres major (under the trapezius / deltoid)
  const gt = HUM.greaterTubercle;
  // (the infraspinatus is a sheet in the band of the back muscles: trunk.ts back())
  const notDelt = [S.neg(deltEnv)];
  const tmA = add(SCAP.inferior, mul(BLADE_N, 0.002));
  const tmB = add(HUM.crestLesser, mul(UA.dir(200), 0.004));
  const tmMid = add(lerp(tmA, tmB, 0.45), [0.004, 0.006, -0.006]);
  // (the teres major, the long head of the triceps and the supraspinatus pass close over the ribs at the
  // back: like the trunk muscles they lie on the bed of the rib cage, keepouts.ts ribCageKeepout(), never
  // inside it)
  const cage = ribCageKeepout();
  const superficial = assemble([
    delt,
    muscle('musc_teres_minor', [spindle(add(bladeAt(0.1130, 1.3200, 0.0110), mul(BLADE_N, 0.003)), add(gt, add(mul(UA.dir(175), 0.009), mul(UA.d, 0.018))), 0.020, 0.014, BLADE_N, 0.004)],
      { labelParts: notDelt }),
    muscle('musc_teres_major', [S.smooth(0.008, roundSpindle(tmA, tmMid, 0.017, 0.006), roundSpindle(tmMid, tmB, 0.0135, 0.004))], { labelParts: notDelt }),
    // long head of the triceps: infraglenoid tubercle → between the teres muscles into the arm
    muscle('musc_triceps', [roundSpindle(add(SCAP.infraglenoid, [0.002, -0.006, -0.004]), UA.at(0.26, 215, 0.022), 0.011, 0.006)], { labelParts: notDelt }),
  ], { clip: skinClip(sk.full), segs: [...segs, ...chestSegs], floor: cage });
  // supraspinatus: supraspinous fossa → under the acromion → top of the greater tubercle (under the trapezius)
  const ssA: V3 = [0.0840, 1.4170, -0.0600], ssB: V3 = [0.1320, 1.4340, -0.0440];
  const supra = assemble([
    muscle('musc_supraspinatus', [S.smooth(0.006, spindle(ssA, ssB, 0.028, 0.016, [0, 0.4, -1]),
      roundSpindle(lerp(ssA, ssB, 0.6), add(gt, [-0.002, 0.006, 0]), 0.0080))], { labelParts: notDelt }),
  ], { clip: skinClip(sk.trunk, 0.0045), segs, floor: cage });
  // subscapularis: costal surface of the blade → lesser tubercle (between the scapula and the ribs; its
  // body subscapBody()). Its floor is the bed of the rib cage grown by SUBSC_OFF: under it the serratus
  // anterior lies on the bed (trunk.ts chest()), between it and the ribs — the subscapularis seen from the
  // chest through a gap between the slips of the serratus, never in front of them (its name too)
  const sscFloor = S.offset(cage, SUBSC_OFF);
  const subscap = assemble([muscle('musc_subscapularis', [subscapBody()], { labelParts: [S.neg(sscFloor)] })],
    { clip: skinClip(sk.full), segs: [...segs, ...chestSegs], floor: sscFloor });
  return { nodes: [...superficial, ...supra, ...subscap], deltEnv };
}

// ───────────────────────── arm and forearm ─────────────────────────

/** Tendon from the end of a forearm belly (s, θ) across the wrist to `ins`. */
function foreTendon(s: number, th: number, rWrist: number, ins: V3, r = 0.0018, thWrist = th): SdfNode {
  return tendon([FA.at(s, th, 0.014), FA.at(0.90, thWrist, rWrist - 0.002), FA.at(1.0, thWrist, rWrist), ins], [r * 1.15, r, r, r * 0.8]);
}

function armAndForearm(sk: SkinRegions, segs: Seg[], deltEnv: SdfNode): SdfNode[] {
  const t0 = H.digits[0].joints;
  const dors = (k: number) => mcBase(k, 0.0065);
  const palm = (k: number) => mcBase(k, -0.0060);
  const fSplit = axisCone(FA, -0.05, 1.0, 0.017, 0.0105);
  const fSup: SectorOpts = { outside: fSplit };

  // ── forearm: extensors (dorsal / lateral side) ──
  const br = sector('musc_brachioradialis', FA, 'FA', -0.22, 0.66, 0, 42, {
    ...fSup, thc: 25,
    tendons: [tendon([FA.at(0.60, 12, 0.017), FA.at(0.85, 5, 0.019), FORE.radialStyloid], [0.0026, 0.0022, 0.0018])],
  });
  const ecrl = sector('musc_ecrl', FA, 'FA', -0.14, 0.56, 42, 66, { ...fSup, tendons: [foreTendon(0.52, 52, 0.020, dors(1), 0.0019, 55)] });
  const ecrb = sector('musc_ecrb', FA, 'FA', -0.04, 0.62, 66, 93, { ...fSup, tendons: [foreTendon(0.58, 80, 0.018, dors(2), 0.0019, 70)] });
  const ed = sector('musc_extensor_digitorum', FA, 'FA', 0.0, 0.70, 93, 126, {
    ...fSup,
    tendons: [1, 2, 3, 4].map((k) => tendon([FA.at(0.66, 108, 0.014), FA.at(0.92, 100 + 6 * (k - 2), 0.016), HA(0.040, MC_ACROSS[k] * 0.8, 0.0075),
      add(H.digits[k].joints[0], mul(hDorsal, 0.0062))], [0.0016, 0.0014, 0.0013, 0.0012])),
  });
  const edm = sector('musc_extensor_digiti_minimi', FA, 'FA', 0.02, 0.70, 126, 141, {
    ...fSup, tendons: [tendon([FA.at(0.66, 133, 0.014), FA.at(0.95, 130, 0.016), add(H.digits[4].joints[0], mul(hDorsal, 0.006))], 0.0011)],
  });
  const ecu = sector('musc_ecu', FA, 'FA', 0.0, 0.78, 141, 178, { ...fSup, tendons: [foreTendon(0.74, 160, 0.018, add(dors(4), mul(hAcross, -0.006)), 0.0019, 165)] });
  const anc = sector('musc_anconeus', FA, 'FA', -0.08, 0.16, 125, 178, { ...fSup, thc: 160 });
  // outcropping muscles of the thumb: from the back of the radius / ulna across the radial extensors
  const aplA = FA.at(0.40, 110, 0.011), aplB = FA.at(0.80, 40, 0.019);
  const apl = muscle('musc_apl', [spindle(aplA, aplB, 0.013, 0.009, FA.dir(70), 0.004)], {
    tendons: [tendon([aplB, FA.at(1.0, 15, 0.022), add(t0[0], mul(hDorsal, 0.004))], [0.0017, 0.0016, 0.0014])],
  });
  const epbA = FA.at(0.50, 115, 0.011), epbB = FA.at(0.84, 52, 0.018);
  const epb = muscle('musc_epb', [spindle(epbA, epbB, 0.010, 0.008, FA.dir(80), 0.004)], {
    tendons: [tendon([epbB, FA.at(1.0, 30, 0.021), add(t0[1], mul(hDorsal, 0.0045))], [0.0013, 0.0012, 0.0011])],
  });
  const epl = muscle('musc_epl', [spindle(FA.at(0.36, 125, 0.008), FA.at(0.74, 105, 0.012), 0.011, 0.008, FA.dir(110), 0.004)], {
    tendons: [tendon([FA.at(0.72, 105, 0.013), FA.at(0.97, 75, 0.016), HA(0.030, 0.012, 0.009), add(t0[1], mul(hDorsal, 0.0045))], 0.0012)],
  });
  // (the supinator wraps the neck of the radius: fibres obliquely around the forearm's axis)
  const supin = sector('musc_supinator', FA, 'FA', -0.02, 0.26, 40, 150, { deep: fSplit, thc: 95, fb: S.ring(FA.ax(0.12), FA.d, { tilt: 0.7 }) });
  // ── forearm: flexors (palmar / medial side) ──
  const fcu = sector('musc_fcu', FA, 'FA', -0.06, 0.84, 200, 238, {
    ...fSup,
    tendons: [tendon([FA.at(0.80, 220, 0.015), FA.at(0.96, 215, 0.017), HA(0.012, -0.012, -0.0070)], [0.0024, 0.0022, 0.0020])],
  });
  const fds = sector('musc_fds', FA, 'FA', 0.06, 0.86, 238, 262, {
    ...fSup,
    tendons: [1, 2, 3, 4].map((k) => tendon([FA.at(0.82, 250, 0.013), FA.at(0.97, 262, 0.014), HA(0.040, MC_ACROSS[k] * 0.8, -0.0060),
      add(H.digits[k].joints[0], mul(hDorsal, -0.0055))], 0.0012)),
  });
  const pl = sector('musc_palmaris_longus', FA, 'FA', -0.02, 0.48, 262, 280, {
    ...fSup,
    tendons: [tendon([FA.at(0.44, 271, 0.016), FA.at(0.80, 271, 0.016), FA.at(1.0, 272, 0.017), HA(0.022, 0.0, -0.0078)], [0.0014, 0.0011, 0.0011, 0.0011])],
  });
  const fcr = sector('musc_fcr', FA, 'FA', -0.02, 0.62, 280, 318, { ...fSup, tendons: [foreTendon(0.58, 298, 0.016, palm(1), 0.0021, 300)] });
  const pt = sector('musc_pronator_teres', FA, 'FA', -0.10, 0.44, 318, 356, {
    ...fSup, thc: 337, tendons: [tendon([FA.at(0.36, 10, 0.014), FORE.radiusMidLateral], 0.0026)],
  });
  const fdp = sector('musc_fdp', FA, 'FA', 0.04, 0.84, 180, 300, { deep: fSplit, thc: 240 });
  const fpl = sector('musc_fpl', FA, 'FA', 0.28, 0.86, 300, 358, {
    deep: fSplit, thc: 330,
    tendons: [tendon([FA.at(0.84, 330, 0.010), FA.at(1.0, 330, 0.012), add(t0[1], mul(hDorsal, -0.004))], 0.0013)],
  });
  // (transverse fibres from the ulna to the radius)
  const pq = sector('musc_pronator_quadratus', FA, 'FA', 0.80, 0.98, 210, 340, { deep: fSplit, thc: 275, fb: S.ring(FA.ax(0.89), FA.d) });

  // ── arm ──
  const aSplit = axisCone(UA, 0.30, 1.02, 0.026, 0.021);
  // forearm muscles that start above the elbow: the arm muscles' names yield to them
  const elbow = [envOf(br), envOf(ecrl), envOf(pt)];
  const bic = sector('musc_biceps', UA, 'UA', 0.10, 0.90, -50, 46, {
    thc: -2, outside: aSplit, under: [deltEnv],
    tendons: [
      tendon([UA.at(0.86, 5, 0.018), UA.at(0.97, 0, 0.016), add(FORE.radialTuberosity, [0, 0, 0.004])], [0.0042, 0.0035, 0.0030]),
      // bicipital aponeurosis: from the tendon medially over the flexor origin
      flatTendon(UA.at(0.93, -15, 0.020), FA.at(0.12, 300, 0.028), 0.016, 0.0016, UA.dir(-30), APONEUROSIS),
    ],
  });
  const brachialis = sector('musc_brachialis', UA, 'UA', 0.40, 1.06, -78, 82, {
    off: 0.006, W: 0.030, T: 0.028, under: [envOf(bic), ...elbow], tendons: [tendon([UA.at(0.98, 0, 0.012), FORE.ulnarTuberosity], 0.0035)],
  });
  const cb = muscle('musc_coracobrachialis', [roundSpindle(add(SCAP.coracoidTip, [0.004, -0.010, -0.004]), add(HUM.midMedial, mul(UA.dir(270), 0.004)), 0.0085, 0.006)],
    { labelParts: [S.neg(deltEnv)] });
  const tricLat = sector('musc_triceps', UA, 'UA', 0.06, 0.80, 92, 178, {
    thc: 140, under: [deltEnv, ...elbow],
    tendons: [flatTendon(UA.at(0.60, 180, 0.030), add(HUM.olecranon, [0, 0.006, -0.004]), 0.030, 0.006, UA.dir(180))],
  });
  const tricLong = sector('musc_triceps', UA, 'UA', 0.02, 0.86, 178, 262, { thc: 220, under: [deltEnv] });
  const tricMed = sector('musc_triceps', UA, 'UA', 0.42, 1.02, 100, 262, { thc: 180, deep: aSplit, under: [envOf(anc), envOf(fcu)] });

  const clip = skinClip(sk.arm);
  return [
    ...assemble([bic, brachialis, cb, tricLat, tricLong, tricMed], { clip, segs }),
    ...assemble([br, ecrl, ecrb, ed, edm, ecu, anc, apl, epb, epl, supin, fcu, fds, pl, fcr, pt, fdp, fpl, pq], { clip, segs }),
  ];
}

// ───────────────────────── hand ─────────────────────────

function hand(sk: SkinRegions, segs: Seg[]): SdfNode[] {
  const th = H.digits[0];
  const thumbDir = norm(sub(th.joints[1], th.joints[0]));
  const clip = skinClip(sk.arm);
  const muscles: MPart[] = [
    // thenar eminence (abductor pollicis brevis, flexor pollicis brevis, opponens pollicis)
    muscle('musc_thenar', [S.ellipsoid(add(lerp(th.joints[0], th.joints[1], 0.40), mul(hDorsal, -0.0050)), [0.0135, 0.026, 0.0125], { m: frameAlong(thumbDir, hAcross), t: MUSCLE })]),
    // adductor pollicis: deep in the web between the thumb and the index metacarpal
    muscle('musc_adductor_pollicis', [spindle(HA(0.050, -0.002, -0.0035), add(th.joints[1], mul(hDorsal, -0.002)), 0.020, 0.006, hDorsal, 0.003)]),
    // hypothenar eminence (abductor, flexor and opponens of the little finger)
    muscle('musc_hypothenar', [S.ellipsoid(HA(0.050, -0.0295, -0.0035), [0.0105, 0.034, 0.0090], { m: frameAlong(H.down, hAcross), t: MUSCLE })]),
    // lumbricals: four slips along the radial side of the flexor tendons in the palm
    muscle('musc_lumbricals', [S.union(...[1, 2, 3, 4].map((k) => spindle(HA(0.045, MC_ACROSS[k] * 0.8 + 0.004, -0.0055),
      add(H.digits[k].joints[0], add(mul(hAcross, 0.006), mul(hDorsal, -0.0030))), 0.0065, 0.0045, hDorsal, 0.002)))]),
    // dorsal interossei: between the metacarpals on the back of the hand
    muscle('musc_interossei', [S.union(...[0, 1, 2, 3].map((i) => {
      const k0 = i + 1, k1 = Math.min(i + 2, 4);
      const ac = i === 0 ? 0.018 : (MC_ACROSS[k0] + MC_ACROSS[k1]) / 2;
      const b = i === 0 ? add(H.digits[1].joints[0], mul(hAcross, 0.005)) : lerp(H.digits[k0].joints[0], H.digits[k1].joints[0], 0.5);
      return spindle(HA(0.040, ac, 0.0015), add(b, mul(hDorsal, 0.0012)), i === 0 ? 0.012 : 0.0075, 0.007, hDorsal, 0.002);
    }))]),
  ];
  // sheets of dense connective tissue: palmar aponeurosis, flexor and extensor retinacula
  const sheet = (label: string, n: SdfNode, fb: FiberSpec = 'each') => S.tag(S.tag(S.fiber(n, fb), APONEUROSIS), undefined, label);
  const near = (c: SdfNode, n: SdfNode) => pruneNode(c, nodeBox(n)!, PRUNE_SAFETY) ?? c;
  const prunedClip = (n: SdfNode) => S.smoothInter(0.0012, n, near(clip, n));
  const palmar = S.union(...[1, 2, 3, 4].map((k) => flatTendon(HA(0.024, 0.0, -0.0075), add(H.digits[k].joints[0], mul(hDorsal, -0.0070)), 0.011, 0.0016, hDorsal, APONEUROSIS)));
  const flexRet = flatTendon(HA(0.012, 0.018, -0.0080), HA(0.012, -0.016, -0.0080), 0.016, 0.0018, hDorsal, APONEUROSIS);
  // extensor retinaculum: a band just under the skin clip over the back of the wrist
  const retBall = S.sphere(FA.ax(0.935), 0.034);
  const extRet = S.inter(retBall, S.shell(near(skinClip(sk.arm, 0.0010), retBall), 0.0008),
    halfSpace(FA.d, FA.ax(0.965)), halfSpace(mul(FA.d, -1), FA.ax(0.905)), ...wedge(FA, 10, 175, 0));
  // the sheets keep clear of the nerves and vessels crossing them (Guyon's canal, palmar arches)
  const clear = (n: SdfNode) => { const c = channelsNear(segs, nodeBoxes(n), n); return c ? S.smoothInter(0.0012, prunedClip(n), S.neg(c)) : prunedClip(n); };
  return [
    ...assemble(muscles, { clip, segs }),
    sheet('musc_palmar_aponeurosis', clear(palmar)),
    sheet('musc_flexor_retinaculum', clear(flexRet)),
    // (its fibres run across the back of the wrist, around the forearm's axis)
    sheet('musc_extensor_retinaculum', extRet, S.ring(FA.ax(0.935), FA.d)),
  ];
}

/** All muscles of the left upper limb (with the muscles of the scapula). */
/**
 * The muscles of the shoulder (left: deltoid, teres major and minor, long head of the triceps,
 * supraspinatus, subscapularis) assembled exactly as in upperLimbL(). For tests and tools.
 */
export function shoulderMuscles(): SdfNode[] {
  const cor = corridors();
  return shoulder(skinRegions(), cor.arm, cor.chest).nodes;
}

export function upperLimbL(sk: SkinRegions, segs: Seg[], chestSegs: Seg[] = []): SdfNode[] {
  const sh = shoulder(sk, segs, chestSegs);
  return [...sh.nodes, ...armAndForearm(sk, segs, sh.deltEnv), ...hand(sk, segs)];
}
