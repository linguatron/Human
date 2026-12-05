/**
 * Muscles of the hip, thigh, leg and foot (LEFT side; muscles.ts mirrors them).
 *
 * Thigh and leg are split into sectors around the limb axis like the arm (util.ts limbFrame): θ = 0
 * front (+Z), 90° lateral (+X), 180° back, 270° medial. The gluteal muscles, iliopsoas, sartorius and
 * the iliotibial tract are fans / straps of spindles along their fibres. Straps lying on top of the
 * thigh muscles (sartorius, iliotibial tract) carve a bed into them so they stay visible.
 */
import type { FiberSpec, SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { LIMBS, footLayout } from '../../landmarks';
import { ISCHIAL_TUBEROSITY, ILIAC_CREST } from '../skeleton/pelvis';
import {
  add, sub, mul, norm, lerp, limbFrame, wedge, axisCone, spindle, roundSpindle, tendon, flatTendon, skinClip,
  muscle, assemble, envOf, band, sheetPoly, GAP, INSET, APONEUROSIS, type LimbFrame, type MPart, type Seg,
} from './util';
import { skinProjector, type SkinRegions } from './skin';
import { pelvisKeepout } from './keepouts';
import { skinR } from './upperLimb';

export const TH = limbFrame(LIMBS.hip, LIMBS.knee);
export const LG = limbFrame(LIMBS.knee, LIMBS.ankle);
const K = LIMBS.knee, A = LIMBS.ankle;

// ───────────────────────── bone attachment points ─────────────────────────
export const BONE_PTS = {
  asis: ILIAC_CREST[0],
  aiis: [0.1040, 0.9380, 0.0520] as V3,
  greaterTrochanter: [0.1420, 0.8960, -0.0090] as V3,
  lesserTrochanter: [0.1135, 0.8430, -0.0175] as V3,
  glutealTuberosity: [0.1250, 0.8000, -0.0160] as V3,
  ischialTuberosity: ISCHIAL_TUBEROSITY,
  pubicTubercle: [0.0250, 0.8815, 0.0760] as V3,
  pubicBody: [0.0150, 0.8650, 0.0700] as V3,
  patellaTop: add(K, [0.0005, 0.0500, 0.0390]),
  patella: add(K, [0.0005, 0.0285, 0.0395]),
  tibialTuberosity: add(K, [0.0005, -0.0410, 0.0255]),
  gerdy: add(K, [0.0300, -0.0300, 0.0150]),
  fibularHead: add(K, [0.0300, -0.0355, -0.0135]),
  pesAnserinus: add(K, [-0.0230, -0.0550, 0.0120]),
  medialTibialCondyle: add(K, [-0.0280, -0.0150, -0.0120]),
  adductorTubercle: add(K, [-0.0330, 0.0420, -0.0060]),
  calcaneus: [0.1000, 0.0290, -0.0640] as V3,
  medialCuneiform: [0.0745, 0.0450, 0.0500] as V3,
  mt1Base: [0.0745, 0.0400, 0.0640] as V3,
  mt5Tuberosity: [0.1265, 0.0245, 0.0505] as V3,
};
const B = BONE_PTS;
/** Thickness of the gluteus maximus sheet (util.ts band()). */
const GMAX_T = 0.022;

// ───────────────────────── sector muscles (same scheme as the arm) ─────────────────────────

interface SectorOpts { off?: number; W?: number; T?: number; thc?: number; deep?: SdfNode; outside?: SdfNode; under?: SdfNode[]; tendons?: SdfNode[]; fb?: FiberSpec }

function sector(label: string, F: LimbFrame, key: string, s0: number, s1: number, th0: number, th1: number, o: SectorOpts = {}): MPart {
  const rs = skinR(key, (s0 + s1) / 2);
  const span = ((th1 - th0) * Math.PI) / 180;
  const off = o.off ?? 0.45 * rs;
  const T = o.T ?? 0.62 * rs;
  const W = o.W ?? Math.max(0.006, 0.5 * span * (off + 0.25 * T) + 0.002);
  const thc = o.thc ?? (th0 + th1) / 2;
  const a = add(F.ax(s0), mul(F.dir(thc), off)), b = add(F.ax(s1), mul(F.dir(thc), off));
  const geom: SdfNode[] = [spindle(a, b, 2 * W, 2 * T, F.dir(thc)), ...wedge(F, th0, th1)];
  if (o.deep) geom.push(o.deep);
  const labelParts: SdfNode[] = [];
  // (o.outside only documents the layer: the superficial belly is far more negative on its own surface)
  for (const u of o.under ?? []) labelParts.push(S.neg(u));
  // the label copy: the belly alone (neighbouring bellies barely overlap), inside the deep cone if any
  const core = o.deep ? S.inter(geom[0], o.deep) : geom[0];
  return muscle(label, geom, { labelParts, tendons: o.tendons, core, fb: o.fb });
}

/**
 * Strap along a path of limb-frame stations (s, θ): spindles between consecutive stations, lying
 * `depth` under the skin clip (radius from skinR), `w` wide and `t` thick.
 */
function strapPts(F: LimbFrame, key: string, st: [number, number][], depth: number): V3[] {
  return st.map(([s, th]) => F.at(s, th, skinR(key, s) - 0.0055 - depth));
}
function strap(pts: V3[], w: number, t: number, F: LimbFrame): SdfNode {
  const segs: SdfNode[] = [];
  for (let i = 1; i < pts.length; i++) {
    const mid = lerp(pts[i - 1], pts[i], 0.5);
    const rel = sub(mid, F.a);
    const s = (rel[0] * F.d[0] + rel[1] * F.d[1] + rel[2] * F.d[2]) / F.length;
    segs.push(spindle(pts[i - 1], pts[i], w, t, norm(sub(mid, F.ax(s))), 0.012));
  }
  return segs.length === 1 ? segs[0] : S.smooth(0.006, ...segs);
}

// ───────────────────────── hip ─────────────────────────

function hip(sk: SkinRegions, segs: Seg[]): { nodes: SdfNode[]; tflEnv: SdfNode } {
  const out: SdfNode[] = [];
  const clip = skinClip(sk.full);
  // gluteus maximus: posterior iliac crest, sacrum, coccyx → iliotibial tract and gluteal tuberosity;
  // a thick sheet in its own band under the skin of the buttock, outlined by the posterior iliac crest,
  // the lateral border of the sacrum and coccyx, the gluteal fold and the iliotibial tract
  const { P, normal } = skinProjector(sk.full);
  const gc = INSET + GMAX_T / 2;
  // (its upper medial angle chamfered: the border runs from the posterior superior iliac spine obliquely
  // down along the sacrum — it lies on the thoracolumbar fascia there, which stays visible above it)
  const gmPoly: V3[] = [[0.040, 0.955, -0.098], [0.069, 0.976, -0.090], [0.118, 0.958, -0.072], [0.158, 0.897, -0.032], [0.150, 0.805, -0.026],
    [0.092, 0.778, -0.062], [0.032, 0.842, -0.092]];
  // (its fibres run down and laterally, nearly parallel, to the iliotibial tract and the gluteal
  // tuberosity: a fan from far below and lateral — ≈ 40° to the horizontal above, ≈ 25° below)
  const gmax = sheetPoly('musc_gluteus_maximus', gmPoly.map((p) => P(p, gc)), normal, { margin: 0.035, fb: S.fan([0.385, 0.683, 0.0]) });
  // (geometry: the gluteus medius keeps a groove under the gluteus maximus)
  const gmaxEnv = envOf(gmax, GAP);
  const notGmax = S.neg(gmaxEnv);
  // gluteus medius: outer surface of the ilium below the crest → greater trochanter (fan)
  const gt = B.greaterTrochanter;
  const gmedO: V3[] = [[0.1200, 0.9850, 0.0320], [0.1320, 0.9970, -0.0050], [0.1200, 0.9920, -0.0450], [0.0950, 0.9700, -0.0720]];
  const gmed = muscle('musc_gluteus_medius', [S.smooth(0.010, ...gmedO.map((o) => spindle(o, add(gt, [0.004, 0.004, 0]), 0.034, 0.024, norm([1, 0.2, -0.3]), 0.006))), notGmax]);
  const gmedEnv = envOf(gmed);
  const gminO: V3[] = [[0.1150, 0.9700, 0.0250], [0.1180, 0.9700, -0.0150], [0.1050, 0.9550, -0.0500]];
  const gmin = muscle('musc_gluteus_minimus', [S.smooth(0.008, ...gminO.map((o) => spindle(o, add(gt, [-0.002, 0.008, 0.008]), 0.026, 0.014, norm([1, 0.2, -0.2]), 0.004)))],
    { labelParts: [S.neg(gmedEnv)] });
  // (the label copy of the gluteus maximus, its whole prism, outweighs the muscles under it: they need
  // no envelope of it in their own copies)
  const piri = muscle('musc_piriformis', [roundSpindle([0.0500, 0.9250, -0.0880], add(gt, [-0.004, 0.010, -0.006]), 0.0100, 0.004)]);
  // tensor fasciae latae: anterior iliac crest at the ASIS → iliotibial tract
  const tfl = muscle('musc_tfl', [spindle(add(B.asis, [0.010, -0.006, -0.012]), [0.1600, 0.8100, 0.0200], 0.026, 0.020, norm([1, 0, 0.5]), 0.004)],
    { labelParts: [S.neg(gmedEnv)] });
  out.push(...assemble([gmax], { clip: band(sk.full, INSET, INSET + GMAX_T), segs, carve: [pelvisKeepout()], k: 0.007 }));
  out.push(...assemble([gmed, gmin, piri, tfl], { clip, segs, carve: [pelvisKeepout()] }));
  return { nodes: out, tflEnv: envOf(tfl) };
}

/** Psoas major and iliacus (inside the abdomen and pelvis; no skin clip). */
function iliopsoas(segs: Seg[]): SdfNode[] {
  // psoas: sides of the T12–L4 vertebral bodies, along the pelvic brim, under the inguinal ligament
  // (lateral to the femoral nerve and vessels), in front of the hip joint to the lesser trochanter
  // (behind the ureter and lateral to the sympathetic trunk on the vertebral bodies; the femoral nerve
  // and the lumbar plexus run through it: corridors)
  const psoasPts: V3[] = [[0.0300, 1.1250, -0.0640], [0.0345, 1.0800, -0.0660], [0.0395, 1.0350, -0.0650], [0.0460, 0.9950, -0.0610],
    [0.0530, 0.9650, -0.0530], [0.0650, 0.9450, -0.0370], [0.0850, 0.9250, -0.0050], [0.0980, 0.9120, 0.0210], [0.1040, 0.8850, 0.0270],
    [0.1080, 0.8620, 0.0100], add(B.lesserTrochanter, [0, 0.004, 0.006])];
  const psoas = S.tube(psoasPts, [0.0050, 0.0070, 0.0088, 0.0098, 0.0100, 0.0100, 0.0100, 0.0095, 0.0088, 0.0078, 0.0050], { t: 'muscle', smooth: 2 });
  // iliacus: thin fan lining the iliac fossa, joining the psoas tendon
  const iliacO: V3[] = [[0.1130, 0.9850, 0.0200], [0.1180, 0.9850, -0.0200], [0.0930, 0.9700, -0.0550]];
  const iliacus = S.smooth(0.008, ...iliacO.map((o) => spindle(o, [0.1020, 0.9050, 0.0250], 0.030, 0.0055, norm([-1, 0.3, 0.3]), 0.004)));
  return assemble([
    muscle('musc_psoas_major', [psoas]),
    muscle('musc_iliacus', [iliacus], { labelParts: [S.neg(psoas)] }),
  ], { segs, carve: [pelvisKeepout()] });
}

// ───────────────────────── thigh ─────────────────────────

function thigh(sk: SkinRegions, segs: Seg[], tflEnv: SdfNode): SdfNode[] {
  const clip = skinClip(sk.leg);
  const split = axisCone(TH, 0.0, 1.0, 0.040, 0.026);
  const sup = { outside: split };
  // straps on top: sartorius and the iliotibial tract (carve a bed into the muscles under them)
  const sartPts = [B.asis, ...strapPts(TH, 'TH', [[0.10, 25], [0.28, -15], [0.48, -55], [0.68, -85], [0.86, -112], [1.0, -128]], 0.004)];
  const sart = strap(sartPts, 0.026, 0.010, TH);
  const sartTendon = tendon([sartPts[sartPts.length - 1], LG.at(0.06, -95, 0.036), B.pesAnserinus], [0.0030, 0.0028, 0.0024]);
  const itPts = strapPts(TH, 'TH', [[0.12, 88], [0.40, 92], [0.70, 92], [0.95, 82]], 0.001);
  const itTract = S.smooth(0.004, flatTendon(add(itPts[0], [0, 0.03, 0.008]), itPts[1], 0.032, 0.0032, TH.dir(90), APONEUROSIS),
    flatTendon(itPts[1], itPts[2], 0.030, 0.0032, TH.dir(92), APONEUROSIS), flatTendon(itPts[2], B.gerdy, 0.024, 0.0032, TH.dir(85), APONEUROSIS));
  const bed = [S.offset(sart, 0.0012), S.offset(itTract, 0.0015)];
  // (label copies out of the muscles lying on top: the tfl in front, the gluteus maximus behind)
  // (the gluteus maximus' own label copy outweighs the muscles under it, see hip())
  const underTfl = [tflEnv];
  // quadriceps femoris
  const quadTendon = tendon([TH.at(0.84, 0, 0.040), TH.at(0.94, 0, 0.044), B.patellaTop], [0.0060, 0.0055, 0.0050]);
  const patLig = flatTendon(add(B.patella, [0, -0.018, 0.004]), B.tibialTuberosity, 0.020, 0.006, [0, 0, 1]);
  const rf = sector('musc_rectus_femoris', TH, 'TH', -0.05, 0.90, -24, 22, { ...sup, under: underTfl, tendons: [quadTendon, patLig] });
  const vl = sector('musc_vastus_lateralis', TH, 'TH', 0.08, 0.94, 22, 148, { ...sup, under: underTfl, thc: 92 });
  const vm = sector('musc_vastus_medialis', TH, 'TH', 0.36, 0.97, -72, -24, { ...sup, thc: -45, off: 0.034 });
  const vi = sector('musc_vastus_intermedius', TH, 'TH', 0.10, 0.88, -55, 120, { deep: split, thc: 32, off: 0.010, T: 0.035, W: 0.040 });
  // posterior (hamstrings): from the ischial tuberosity
  const bfTendon = tendon([TH.at(0.84, 160, 0.040), TH.at(0.98, 150, 0.040), B.fibularHead], [0.0045, 0.0042, 0.0038]);
  const bf = sector('musc_biceps_femoris', TH, 'TH', 0.06, 0.90, 148, 196, { ...sup, tendons: [bfTendon] });
  const bfShort = sector('musc_biceps_femoris', TH, 'TH', 0.42, 0.92, 120, 170, { deep: split, thc: 150 });
  const stTendon = tendon([TH.at(0.66, 210, 0.044), TH.at(0.95, 225, 0.042), LG.at(0.05, 250, 0.036), B.pesAnserinus], [0.0032, 0.0030, 0.0028, 0.0024]);
  const st = sector('musc_semitendinosus', TH, 'TH', 0.06, 0.70, 196, 224, { ...sup, tendons: [stTendon] });
  const sm = sector('musc_semimembranosus', TH, 'TH', 0.18, 0.95, 224, 248, {
    ...sup, tendons: [tendon([TH.at(0.92, 236, 0.034), B.medialTibialCondyle], 0.0045)],
  });
  // medial (adductors)
  const gr = sector('musc_gracilis', TH, 'TH', 0.02, 0.80, 248, 268, {
    ...sup, T: 0.030, off: 0.050,
    tendons: [tendon([TH.at(0.76, 258, 0.050), TH.at(0.96, 245, 0.044), LG.at(0.06, 255, 0.036), B.pesAnserinus], [0.0028, 0.0026, 0.0024, 0.0022])],
  });
  const al = sector('musc_adductor_longus', TH, 'TH', -0.02, 0.58, 268, 312, { ...sup, thc: 285 });
  const pect = sector('musc_pectineus', TH, 'TH', -0.015, 0.20, 312, 346, { ...sup, thc: 328, off: 0.040 });
  const ab = sector('musc_adductor_brevis', TH, 'TH', 0.02, 0.40, 262, 320, { deep: split, thc: 290 });
  const am = sector('musc_adductor_magnus', TH, 'TH', 0.04, 0.92, 200, 290, {
    deep: axisCone(TH, 0.0, 1.0, 0.055, 0.036), thc: 245, under: [envOf(gr), envOf(st)],
    tendons: [tendon([TH.at(0.86, 262, 0.030), B.adductorTubercle], 0.0030)],
  });
  return [
    ...assemble([rf, vl, vm, vi, bf, bfShort, st, sm, gr, al, pect, ab, am], { clip, segs, carve: [...bed, pelvisKeepout()] }),
    ...assemble([muscle('musc_sartorius', [sart], { tendons: [sartTendon] })], { clip, segs }),
    ...assemble([muscle('musc_it_tract', [], { tendons: [itTract] })], { clip }),
  ];
}

// ───────────────────────── leg ─────────────────────────

function leg(sk: SkinRegions, segs: Seg[]): SdfNode[] {
  const clip = skinClip(sk.leg);
  const split = axisCone(LG, 0.0, 1.0, 0.024, 0.016);
  const sup = { outside: split };
  const F = footLayout();
  const toeBase = (k: number, up = 0.004): V3 => add(F.toes[k].joints[0], [0, up, 0]);
  // anterior compartment
  const ta = sector('musc_tibialis_anterior', LG, 'LG', 0.04, 0.70, -8, 38, {
    ...sup, tendons: [tendon([LG.at(0.66, 10, 0.022), LG.at(0.92, -5, 0.024), add(A, [-0.012, 0.002, 0.030]), add(B.medialCuneiform, [-0.004, 0.004, 0.002])], [0.0030, 0.0028, 0.0026, 0.0024])],
  });
  const edl = sector('musc_edl', LG, 'LG', 0.03, 0.76, 38, 66, {
    ...sup, tendons: [1, 2, 3, 4].map((k) => tendon([LG.at(0.72, 50, 0.022), LG.at(0.97, 25, 0.026), add(A, [0.008 + 0.004 * k, 0.002, 0.036]), toeBase(k)], [0.0016, 0.0014, 0.0013, 0.0011])),
  });
  const ehl = muscle('musc_ehl', [spindle(LG.at(0.40, 40, 0.014), LG.at(0.80, 22, 0.020), 0.011, 0.010, LG.dir(30), 0.004)], {
    tendons: [tendon([LG.at(0.78, 22, 0.021), LG.at(0.97, 5, 0.026), add(A, [-0.004, 0.0, 0.036]), toeBase(0, 0.006)], [0.0019, 0.0018, 0.0017, 0.0015])],
  });
  // lateral compartment
  const malL = add(A, [0.0215, -0.0060, -0.0085]);
  const fl = sector('musc_fibularis_longus', LG, 'LG', -0.02, 0.58, 66, 112, {
    ...sup, tendons: [tendon([LG.at(0.55, 95, 0.020), LG.at(0.92, 115, 0.020), add(malL, [0.002, -0.012, -0.010]), [0.1150, 0.0150, 0.0300], [0.0850, 0.0200, 0.0600]],
      [0.0022, 0.0021, 0.0020, 0.0019, 0.0017])],
  });
  const fb = sector('musc_fibularis_brevis', LG, 'LG', 0.44, 0.84, 76, 118, {
    ...sup, thc: 100, tendons: [tendon([LG.at(0.82, 105, 0.018), add(malL, [0.002, -0.010, -0.007]), add(B.mt5Tuberosity, [0.002, 0.002, -0.004])], [0.0021, 0.0020, 0.0019])],
  });
  // posterior compartment
  const achilles = S.cone(LG.at(0.62, 180, 0.024), add(B.calcaneus, [0, 0.006, -0.004]), 0.0075, 0.0055, { t: 'tendon' });
  const gl = sector('musc_gastrocnemius', LG, 'LG', -0.06, 0.48, 120, 180, { ...sup, thc: 150 });
  const gmh = sector('musc_gastrocnemius', LG, 'LG', -0.06, 0.54, 180, 248, { ...sup, thc: 214 });
  const gastroEnv = [envOf(gl), envOf(gmh)];
  const sol = sector('musc_soleus', LG, 'LG', 0.12, 0.84, 112, 268, { thc: 185, off: 0.014, T: 0.032, W: 0.040, under: gastroEnv });
  const achillesPart = muscle('musc_achilles', [], { tendons: [achilles] });
  const fdl = sector('musc_fdl', LG, 'LG', 0.24, 0.86, 262, 292, {
    thc: 275, off: 0.016, T: 0.018,
    tendons: [tendon([LG.at(0.84, 270, 0.016), add(A, [-0.020, -0.010, -0.014]), [0.0850, 0.0130, 0.0200], toeBase(2, -0.006)], [0.0016, 0.0015, 0.0014, 0.0012])],
  });
  const tp = sector('musc_tibialis_posterior', LG, 'LG', 0.10, 0.82, 150, 250, { deep: split, thc: 200 });
  const fhl = sector('musc_fhl', LG, 'LG', 0.36, 0.88, 120, 190, {
    deep: split, thc: 160, tendons: [tendon([LG.at(0.86, 175, 0.012), add(A, [-0.012, -0.016, -0.018]), [0.0800, 0.0150, 0.0400], toeBase(0, -0.006)], 0.0017)],
  });
  // (oblique fibres from the lateral femoral condyle down and medially to the back of the tibia)
  const pop = sector('musc_popliteus', LG, 'LG', 0.0, 0.20, 150, 250, { deep: split, thc: 205, fb: [-0.62, -0.78, -0.05] });
  return assemble([ta, edl, ehl, fl, fb, gl, gmh, sol, achillesPart, fdl, tp, fhl, pop], { clip, segs });
}

// ───────────────────────── foot ─────────────────────────

function foot(sk: SkinRegions): SdfNode[] {
  const clip = skinClip(sk.leg);
  const F = footLayout();
  const up: V3 = [0, 1, 0], down: V3 = [0, -1, 0];
  const t = F.toes;
  const parts: MPart[] = [
    muscle('musc_edb', [S.smooth(0.004, ...[1, 2, 3].map((k) => spindle([0.1150, 0.0420, 0.0050], add(t[k].joints[0], [0, 0.008, -0.006]), 0.012, 0.007, up, 0.003)))]),
    muscle('musc_abductor_hallucis', [spindle([0.0880, 0.0240, -0.0500], add(t[0].joints[0], [-0.004, -0.002, -0.012]), 0.016, 0.014, norm([-1, -0.4, 0]), 0.004)]),
    muscle('musc_fdb', [S.smooth(0.004, ...[1, 2, 3, 4].map((k) => spindle([0.1000, 0.0120, -0.0350], add(t[k].joints[0], [0, -0.008, -0.016]), 0.014, 0.008, down, 0.003)))]),
    muscle('musc_abductor_digiti_minimi_foot', [spindle([0.1120, 0.0200, -0.0450], add(t[4].joints[0], [0.002, -0.004, -0.010]), 0.014, 0.012, norm([1, -0.5, 0]), 0.004)]),
  ];
  const aponeurosis = S.union(...[0, 1, 2, 3, 4].map((k) => flatTendon([0.1000, 0.0070, -0.0450], add(t[k].joints[0], [0, -0.0110, -0.010]), 0.012, 0.0018, down, APONEUROSIS)));
  return [
    ...assemble(parts, { clip }),
    ...assemble([muscle('musc_plantar_aponeurosis', [], { tendons: [aponeurosis] })], { clip }),
  ];
}

/** All muscles of the left lower limb (with the gluteal muscles and the iliopsoas). */
export function lowerLimbL(sk: SkinRegions, segs: Seg[]): SdfNode[] {
  const h = hip(sk, segs);
  return [...h.nodes, ...iliopsoas(segs), ...thigh(sk, segs, h.tflEnv), ...leg(sk, segs), ...foot(sk)];
}

