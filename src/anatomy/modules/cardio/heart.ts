/**
 * The heart: four chambers (lumens) inside a myocardial body, septa, valves (glass membranes),
 * papillary muscles with chordae tendineae, moderator band, trabeculae, auricles, epicardial fat
 * in the grooves and coronary vessels on the surface.
 *
 * Frame: L = long axis (base → apex), SD = septal direction (from the LV axis towards the RV),
 * TD = L × SD (points to the diaphragmatic / inferior surface).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, norm, dot, cross, len, lerp } from '../../../sdf/math';
import { HEART, VESSELS } from '../../landmarks';
import { ell, perp, basis, rot, vesselSamples, type Vessel } from './geom';
import { field, type Field } from './sdfq';

// ───────────────────────────── key points ─────────────────────────────
const AO = VESSELS.aorta;
/** Aortic valve: axis and annulus centre (9 mm below the first aortic landmark). */
export const AVn: V3 = norm(sub(AO[1], AO[0]));
export const AV: V3 = add(AO[0], mul(AVn, -0.009));
/**
 * Pulmonary valve and trunk (VESSELS.pulmonaryTrunk; kept ≥ 3 mm behind the sternum): ≈ 6 cm up,
 * back and to the left, bifurcating in the concavity of the aortic arch (its wall ≈ 1.5 cm below the
 * underside of the arch; the left pulmonary artery is tied to the arch by the ≈ 1 cm ligamentum arteriosum).
 */
export const PV: V3 = VESSELS.pulmonaryTrunk[0];
export const PT_PTS: V3[] = VESSELS.pulmonaryTrunk.slice();
/**
 * Back surface of the sternum / costal cartilages (plane fitted ~12 mm behind the TORSO sternum line):
 * the sternocostal surface of the heart is flattened against it. Solid where dot(p, CHEST_N) < CHEST_O.
 */
const CHEST_N: V3 = norm([0, 0.127, 1]);
const CHEST_O = (0.072 + 1.425 * 0.127 - 0.0125) / Math.hypot(0.127, 1);
const behindSternum = (inset: number, t = 'myocardium', l = 'cardio_rv') => S.plane(CHEST_N, CHEST_O - inset, { t, l });
export const PVn: V3 = norm(sub(PT_PTS[1], PV));
/** Lumen radii of the trunk: a point 2.5 mm below the valve, then one per PT_PTS point. */
export const PT_RADII = [0.0105, 0.0108, 0.0112, 0.0113, 0.0112, 0.0110];
/**
 * Mitral and tricuspid annulus centres. The mitral annulus is tilted down and back: its posterior
 * (mural) leaflet hinges at the posterior AV groove, just above the inferobasal (diaphragmatic) wall
 * of the LV. MV_FRAME (the former annulus centre) only defines the ventricular frame (base → apex).
 */
const MV_FRAME: V3 = [0.0315, 1.2625, 0.0255];
export const MV: V3 = [0.0300, 1.2515, 0.0195];
export const TV: V3 = [-0.0085, 1.2385, 0.0545];
export const APEX: V3 = HEART.apex;
const BASE: V3 = lerp(AV, MV_FRAME, 0.5);
export const L: V3 = norm(sub(APEX, BASE));
export const LVc: V3 = add(BASE, mul(L, 0.0435));
export const SD: V3 = norm(perp(sub(HEART.RV, LVc), L));
export const TD: V3 = cross(L, SD);

/** Chamber centres (refined). */
export const RAc: V3 = [-0.0245, 1.2515, 0.0355];
export const LAc: V3 = [0.0185, 1.2805, 0.0100];
export const RVc: V3 = add(add(LVc, mul(SD, 0.0195)), mul(L, -0.004));

/** Mitral / tricuspid inflow directions (towards the respective apex). */
export const nMV: V3 = norm(add(mul(norm(sub(LVc, MV)), 0.5), mul(L, 0.5)));
export const nTV: V3 = norm(add(mul(norm(sub(RVc, TV)), 0.55), mul(L, 0.45)));

export const RA_AX: [V3, V3, V3] = basis(norm([0.07, -1, -0.22]), [1, 0, 0]);
const LA_AX: [V3, V3, V3] = basis(norm([1, 0.12, -0.08]), [0, 1, 0]);
const LA_R: V3 = [0.0255, 0.0125, 0.0135];

/**
 * Diaphragmatic surface. The heart rests on the central tendon (LUNGS.centralTendonY): the inferior
 * walls of both ventricles are flat on it from the apex back to the posterior AV groove, under the
 * left atrium; the floor of the LA reaches down to that groove (coronary sinus) and the right atrium
 * hangs down to the caval opening just above the tendon.
 *  - LV_INF: inferobasal part of the LV cavity (outer surface ≈ 9.5 mm beyond it),
 *  - RV_INF: inferior (diaphragmatic) recess of the RV inflow, right of the posterior interventricular groove,
 *  - LA_FLOOR: lower part of the LA cavity behind and below the mitral annulus (oblique sinus behind),
 *  - RA_LOW: lower RA (sinus venarum) receiving the IVC and the coronary sinus.
 */
export const LV_INF = { c: [0.0340, 1.2315, 0.0270] as V3, r: [0.0270, 0.0145, 0.0170] as V3 };
export const RV_INF = { c: [0.0020, 1.2255, 0.0520] as V3, r: [0.0150, 0.0140, 0.0215] as V3 };
export const LA_FLOOR = { c: [0.0185, 1.2445, 0.0055] as V3, r: [0.0220, 0.0170, 0.0112] as V3 };
export const RA_LOW = { c: add(add(RAc, mul(RA_AX[0], 0.0160)), [0.0040, 0, -0.0060]), r: [0.0200, 0.0175, 0.0145] as V3 };

/** Openings of the great veins into the atria (lumen end points inside the chambers). */
export const SVC_IN: V3 = add(RAc, mul(RA_AX[0], -0.017));
export const IVC_IN: V3 = add(RAc, mul(RA_AX[0], 0.0280));
const laP = (x: number, y: number, z: number): V3 => add(LAc, add(add(mul(LA_AX[0], x), mul(LA_AX[1], y)), mul(LA_AX[2], z)));
/** Pulmonary vein openings on the posterior-lateral LA wall (inside the LA). */
export const PV_IN = {
  rs: laP(-0.0175, 0.0055, -0.0045),
  ri: laP(-0.0165, -0.0055, -0.0060),
  ls: laP(0.0185, 0.0055, -0.0045),
  li: laP(0.0175, -0.0055, -0.0060),
};

export interface Part { id: string; node: SdfNode; conn: string[] }

export interface HeartBuild {
  parts: Part[];
  organs: SdfNode[];
  vesselSolids: SdfNode[];
  membranes: SdfNode[];
  coronaries: Vessel[];
  /** Root of the aorta (sinuses of Valsalva) — belongs to the aorta lumen system. */
  aorticRoot: SdfNode;
  /** Path waypoints through the chambers. */
  way: Record<string, V3>;
  /** Coronary path (aortic sinus → LMCA → LAD). */
  coronaryPath: V3[];
  /** Outer surface query of the heart (for POI placement). */
  outer: Field;
  /** Groove curves (debug / tooling). */
  grooves: Grooves;
}

const EN = 'endocardium';

/** Three-cusp semilunar valve (closed). Returns cusp membranes and the cusp centre directions. */
function semilunar(V: V3, u: V3, R: number, toward: V3, label: string): { cusps: SdfNode[]; dirs: V3[] } {
  const [U, e1] = basis(u, sub(toward, V));
  const cusps: SdfNode[] = [];
  const dirs: V3[] = [];
  const hf = R * 0.42; // free-edge height above the annulus
  for (let k = 0; k < 3; k++) {
    const ec = rot(e1, U, Math.PI / 3 + (k * 2 * Math.PI) / 3);
    dirs.push(ec);
    const c0 = rot(e1, U, (k * 2 * Math.PI) / 3);
    const c1 = rot(e1, U, ((k + 1) * 2 * Math.PI) / 3);
    const centre = add(add(V, mul(U, hf)), mul(ec, R * 0.5));
    const tang = norm(cross(U, ec));
    const pocket = ell(centre, [ec, tang, U], [R * 0.54, R * 0.66, R * 0.62]);
    // sector between the two commissures c0 → c1 (counter-clockwise around U): n0 / n1 point out of it
    const n0 = norm(cross(c0, U));
    const n1 = norm(cross(U, c1));
    const leaf = S.inter(
      S.shell(pocket, 0.0005),
      S.plane(U, dot(U, V) + hf),
      S.plane(n0, dot(n0, V) + 0.0003),
      S.plane(n1, dot(n1, V) + 0.0003),
      S.capsule(sub(V, mul(U, 0.004)), add(V, mul(U, hf + 0.002)), R * 0.99),
    );
    cusps.push(S.tag(leaf, 'valve', label));
    // nodule of Arantius at the middle of the free edge
    cusps.push(S.sphere(add(add(V, mul(U, hf - 0.0004)), mul(ec, 0.0012)), 0.0008, { t: 'valve', l: label }));
  }
  return { cusps, dirs };
}

/** Atrioventricular valve leaflets: open funnel hanging from the annulus, split at the commissures. */
function avValve(
  A: V3, n: V3, Ra: number, depth: number, Rf: number, commissures: V3[], label: string,
): { node: SdfNode; edge: (dir: V3) => V3 } {
  const U = norm(n);
  const tip = add(A, mul(U, depth));
  const funnel = S.inter(
    S.shell(S.cone(A, tip, Ra, Rf), 0.0005),
    S.plane(mul(U, -1), -dot(U, A) - 0.0003),
    S.plane(U, dot(U, tip)),
  );
  const gaps: SdfNode[] = commissures.map((c) => {
    const e = norm(perp(c, U));
    const t = norm(cross(U, e));
    const mid = add(add(A, mul(U, depth * 0.72)), mul(e, (Ra + Rf) * 0.5));
    return S.box(mid, [0.006, 0.0007, depth * 0.3], { m: [e[0], e[1], e[2], t[0], t[1], t[2], U[0], U[1], U[2]] });
  });
  const node = S.tag(gaps.length ? S.subtract(funnel, S.union(...gaps)) : funnel, 'valve', label);
  const edge = (dir: V3): V3 => add(add(tip, mul(U, -0.0006)), mul(norm(perp(dir, U)), Rf + 0.0002));
  return { node, edge };
}

const LVOT_MID: V3 = [0.0215, 1.2540, 0.0418];
const RVOT_MID: V3 = [0.0215, 1.2575, 0.0700];
const RA_SEPT: V3 = [-0.0135, 1.2620, 0.0215];

/** Chamber cavity primitives (smooth envelopes without trabeculae), shared by buildHeart() and heartShape(). */
function chamberShapes() {
  // LV: ellipsoidal body tapering to a conical apex, with the flat inferobasal (diaphragmatic) part
  const lvCavE = S.smooth(0.008,
    ell(add(LVc, mul(L, -0.006)), [L, SD, TD], [0.030, 0.0165, 0.0175], { t: EN, l: 'cardio_lv' }),
    S.cone(LVc, add(APEX, mul(L, -0.0125)), 0.0150, 0.0035, { t: EN, l: 'cardio_lv' }),
    S.ellipsoid(LV_INF.c, LV_INF.r, { t: EN, l: 'cardio_lv' }),
  );
  const lvot = S.tube(
    [add(LVc, add(mul(L, -0.0165), mul(SD, -0.004))), LVOT_MID, add(AV, mul(AVn, -0.003)), add(AV, mul(AVn, 0.0015))],
    [0.0115, 0.0108, 0.0104, 0.0104], { t: EN, l: 'cardio_lvot' });
  const laIn = lerp(LAc, MV, 0.45);
  const mvTube = S.tube([laIn, MV, add(MV, mul(nMV, 0.012))], [0.0110, 0.0122, 0.0130], { t: EN, l: 'cardio_lv' });
  // RV: crescent wrapped around the septum, outflow (conus) up to the pulmonary valve
  const rvBodyE = S.smooth(0.008,
    ell(RVc, [L, SD, TD], [0.031, 0.0178, 0.0300], { t: EN, l: 'cardio_rv' }),
    S.ellipsoid(RV_INF.c, RV_INF.r, { t: EN, l: 'cardio_rv' }),
  );
  const rvot = S.tube(
    [add(add(RVc, mul(L, -0.010)), mul(TD, -0.012)), RVOT_MID, add(PV, mul(PVn, -0.003)), add(PV, mul(PVn, 0.0015))],
    [0.0118, 0.0112, 0.0105, 0.0105], { t: EN, l: 'cardio_rvot' });
  const raIn = lerp(RAc, TV, 0.5);
  const tvTube = S.tube([raIn, TV, add(TV, mul(nTV, 0.012))], [0.0115, 0.0125, 0.0130], { t: EN, l: 'cardio_rv' });
  // atria: RA with the sinus venarum hanging down to the IVC, LA with its floor down to the posterior AV groove
  const raBody = S.smooth(0.006,
    ell(RAc, RA_AX, [0.0225, 0.0165, 0.0160], { t: EN, l: 'cardio_ra' }),
    ell(RA_LOW.c, RA_AX, RA_LOW.r, { t: EN, l: 'cardio_ra' }),
    S.sphere(RA_SEPT, 0.0120, { t: EN, l: 'cardio_ra' }), // sinus venarum towards the septum
  );
  // right auricle: flat triangular flap over the right side of the aortic root
  const raaAx = basis(norm([0.25, 0.73, 0.64]), norm([-0.83, 0, 0.556]));
  const raaE = S.smooth(0.004,
    ell([-0.0200, 1.2735, 0.0570], [raaAx[0], raaAx[1], raaAx[2]], [0.0110, 0.0040, 0.0075], { t: EN, l: 'cardio_raa' }),
    ell([-0.0220, 1.2655, 0.0500], [raaAx[0], raaAx[1], raaAx[2]], [0.0080, 0.0055, 0.0085], { t: EN, l: 'cardio_raa' }),
  );
  const laBody = S.smooth(0.006,
    ell(LAc, LA_AX, LA_R, { t: EN, l: 'cardio_la' }),
    S.ellipsoid(LA_FLOOR.c, LA_FLOOR.r, { t: EN, l: 'cardio_la' }),
  );
  // left auricle: hooked finger-like lobe curving forward along the left side of the pulmonary trunk
  const laaE = S.smooth(0.004,
    S.tube([[0.0340, 1.2890, 0.0160], [0.0440, 1.2915, 0.0255]], [0.0060, 0.0055], { t: EN, l: 'cardio_laa' }),
    ell([0.0470, 1.2900, 0.0335], basis(norm([0.30, -0.05, 0.95]), [1, 0, 0]), [0.0120, 0.0040, 0.0060], { t: EN, l: 'cardio_laa' }),
  );
  return { lvCavE, lvot, laIn, mvTube, rvBodyE, rvot, raIn, tvTube, raBody, raaE, laBody, laaE };
}

/** Myocardial walls around the cavities (outer surface of the heart without epicardial fat). */
function myocardialShell(c: ReturnType<typeof chamberShapes>) {
  const myo = (n: SdfNode, l: string) => S.tag(n, 'myocardium', l);
  const mvLow = S.tube([MV, add(MV, mul(nMV, 0.012))], [0.0122, 0.0130]);
  const tvLow = S.tube([TV, add(TV, mul(nTV, 0.012))], [0.0125, 0.0130]);
  const lvOuter = S.union(myo(S.offset(c.lvCavE, 0.0095), 'cardio_lv'), myo(S.offset(S.union(c.lvot, mvLow), 0.0055), 'cardio_lv'));
  const rvOuter = S.union(myo(S.offset(S.union(c.rvBodyE, c.rvot), 0.0042), 'cardio_rv'), myo(S.offset(tvLow, 0.0040), 'cardio_rv'));
  const atrOuter = S.union(
    myo(S.offset(c.raBody, 0.0026), 'cardio_ra'), myo(S.offset(c.raaE, 0.0018), 'cardio_raa'),
    myo(S.offset(c.laBody, 0.0028), 'cardio_la'), myo(S.offset(c.laaE, 0.0018), 'cardio_laa'),
  );
  const heartCore = S.smoothInter(0.010, S.smooth(0.0075, lvOuter, rvOuter, atrOuter), behindSternum(0));
  return { lvOuter, rvOuter, atrOuter, heartCore };
}

/**
 * Outer surface of the heart (myocardium, without the epicardial fat and coronary vessels) for the
 * neighbouring modules: the cardiac impressions of the lungs and the cradle of the central tendon.
 */
export function heartShape(): SdfNode {
  return myocardialShell(chamberShapes()).heartCore;
}

export function buildHeart(): HeartBuild {
  const C = chamberShapes();
  const { lvCavE, lvot, laIn, mvTube, rvBodyE, rvot, tvTube, raBody, raaE, laBody, laaE } = C;
  void laIn;
  const lvBody = S.disp(lvCavE, 'ridged', -0.0009, 260, { seed: 11 });
  const lvShape = S.union(lvCavE, lvot, mvTube);
  const rvBody = S.disp(rvBodyE, 'ridged', -0.0011, 210, { seed: 12 });

  // ───────── aortic root (aorta lumen system) and pulmonary root ─────────
  const AVR = 0.0104;
  const aValve = semilunar(AV, AVn, AVR, PV, 'cardio_valve_aortic');
  const sinusC = (e: V3) => add(add(AV, mul(AVn, 0.0068)), mul(e, 0.0058));
  const sinuses = aValve.dirs.map((e) => S.sphere(sinusC(e), 0.0083, { t: 'artery_lumen', l: 'cardio_aortic_root' }));
  const aorticRoot = S.smooth(0.003,
    S.tube([add(AV, mul(AVn, -0.0025)), add(AV, mul(AVn, 0.012)), AO[0], AO[1]], [AVR, 0.0112, 0.0115, 0.0115], { t: 'artery_lumen', l: 'cardio_aortic_root' }),
    ...sinuses,
  );
  const ptRoot = S.tube([add(PV, mul(PVn, -0.0025)), ...PT_PTS], PT_RADII, { t: 'vein_lumen', l: 'cardio_pt' });

  // ───────── atria with auricles (pectinate muscles in the auricles) ─────────
  const raa = S.disp(raaE, 'ridged', -0.0007, 380, { seed: 21 });
  const laa = S.disp(laaE, 'ridged', -0.0007, 380, { seed: 22 });
  const laShape = S.union(laBody, laaE);

  // ───────── papillary muscles, chordae, moderator band ─────────
  const solidsLV: SdfNode[] = [];
  const solidsRV: SdfNode[] = [];
  const amDir = norm(perp(sub(AV, MV), nMV)); // towards the anterior (aortic) leaflet
  const comm1 = norm(cross(nMV, amDir));
  const mitral = avValve(MV, nMV, 0.0122, 0.0125, 0.0072, [comm1, mul(comm1, -1)], 'cardio_valve_mitral');
  for (const pd of [comm1, mul(comm1, -1)]) {
    // anterolateral / posteromedial papillary muscles rise from the free wall below the commissures
    const w = norm(add(mul(pd, 0.85), mul(SD, -0.5)));
    const base = add(add(LVc, mul(L, 0.012)), mul(w, 0.0150));
    const tip = add(add(LVc, mul(L, -0.006)), mul(w, 0.0095));
    solidsLV.push(S.cone(base, tip, 0.0050, 0.0030, { t: 'myocardium', l: 'cardio_papillary' }));
    for (let j = -1; j <= 1; j++) {
      solidsLV.push(S.capsule(tip, mitral.edge(rot(pd, nMV, j * 0.55)), 0.00055, { t: 'tendon', l: 'cardio_chordae' }));
    }
  }
  const tvRef = norm(perp(sub(RVc, TV), nTV));
  const tvComms: V3[] = [0, 1, 2].map((k) => rot(tvRef, nTV, 0.6 + (k * 2 * Math.PI) / 3));
  const tricuspid = avValve(TV, nTV, 0.0125, 0.0120, 0.0078, tvComms, 'cardio_valve_tricuspid');
  const antPmBase = add(add(RVc, mul(L, 0.012)), add(mul(SD, 0.011), mul(TD, -0.004)));
  const antPmTip = add(add(RVc, mul(L, -0.004)), add(mul(SD, 0.007), mul(TD, 0.002)));
  const postPmBase = add(add(RVc, mul(L, 0.006)), add(mul(SD, 0.004), mul(TD, 0.019)));
  const postPmTip = add(add(RVc, mul(L, -0.008)), add(mul(SD, 0.003), mul(TD, 0.012)));
  solidsRV.push(S.cone(antPmBase, antPmTip, 0.0042, 0.0026, { t: 'myocardium', l: 'cardio_papillary' }));
  solidsRV.push(S.cone(postPmBase, postPmTip, 0.0036, 0.0024, { t: 'myocardium', l: 'cardio_papillary' }));
  // moderator band: from the low septum to the base of the anterior papillary muscle
  const septPt = add(add(LVc, mul(L, 0.016)), mul(SD, 0.0255));
  solidsRV.push(S.capsule(septPt, antPmBase, 0.0020, { t: 'myocardium', l: 'cardio_moderator_band' }));
  for (let k = 0; k < 3; k++) {
    const tipP = k === 1 ? postPmTip : antPmTip;
    for (let j = -1; j <= 1; j += 2) {
      solidsRV.push(S.capsule(tipP, tricuspid.edge(rot(tvComms[k], nTV, j * 0.45)), 0.00055, { t: 'tendon', l: 'cardio_chordae' }));
    }
  }

  // ───────── chambers (septa via offset subtraction) ─────────
  const LV = S.inter(S.subtract(S.union(lvBody, lvot, mvTube), S.union(...solidsLV)), behindSternum(0.0085, EN, 'cardio_lv'));
  const RV = S.inter(S.subtract(
    S.subtract(S.union(rvBody, rvot, tvTube), S.union(
      S.tag(S.offset(lvCavE, 0.0085), EN, 'cardio_ivs'),
      S.tag(S.offset(lvot, 0.0055), EN, 'cardio_ivs'),
      S.tag(S.offset(aorticRoot, 0.0035), EN, 'cardio_rvot'),
    )),
    S.union(...solidsRV),
  ), behindSternum(0.0045, EN, 'cardio_rv'));

  // the carved-away neighbour volumes become the atrial wall surface: tag them as atrial endocardium
  const LA = S.subtract(S.union(laBody, laa), S.tag(S.union(
    S.offset(S.union(lvCavE, lvot), 0.0045),
    S.offset(aorticRoot, 0.0035),
    S.offset(ptRoot, 0.0035),
  ), EN, 'cardio_la'));
  const raCore = S.subtract(S.union(raBody, raa), S.union(
    S.tag(S.offset(laShape, 0.0056), EN, 'cardio_ias'),
    S.tag(S.union(
      S.offset(lvShape, 0.0045),
      S.offset(S.union(rvBodyE, rvot), 0.0045),
      S.offset(aorticRoot, 0.0035),
    ), EN, 'cardio_ra'),
  ));
  // fossa ovalis: shallow oval dent in the septum on the RA side
  const fRA = field(raCore);
  const fossaDir = norm(sub(LAc, RA_SEPT));
  const tF = fRA.rayOut(RA_SEPT, fossaDir, 0.03);
  let RA: SdfNode = raCore;
  if (tF > 0) {
    const sp = add(RA_SEPT, mul(fossaDir, tF));
    const nrm = fRA.grad(sp);
    RA = S.union(raCore, ell(add(sp, mul(nrm, -0.0002)), basis(nrm, [0, 1, 0]), [0.0014, 0.0060, 0.0070], { t: EN, l: 'cardio_fossa_ovalis' }));
  }

  const parts: Part[] = [
    { id: 'LV', node: LV, conn: ['LA', 'aorta_root'] },
    { id: 'RV', node: RV, conn: ['RA', 'pt'] },
    { id: 'LA', node: LA, conn: ['LV', 'pv_rs', 'pv_ri', 'pv_ls', 'pv_li'] },
    { id: 'RA', node: RA, conn: ['RV', 'svc', 'ivc'] },
  ];

  // ───────── myocardial body ─────────
  const { lvOuter, rvOuter, atrOuter, heartCore } = myocardialShell(C);
  const fCore = field(heartCore);

  // ───────── grooves (epicardial fat) and coronary vessels ─────────
  // the ring search uses the heart with the great-artery roots filled in (no internal notch)
  const fFilled = field(S.union(heartCore, S.offset(aorticRoot, 0.005), S.offset(ptRoot, 0.004)));
  const g = grooves(fCore, fFilled, field(lvOuter), field(rvOuter), field(S.union(lvOuter, rvOuter)), field(atrOuter));
  const fat: SdfNode[] = [];
  const fatTube = (pts: V3[], r: number, l: string) => {
    if (pts.length >= 2) fat.push(S.tube(pts.map((p) => add(p, mul(fCore.grad(p), -0.0006))), r, { t: 'epicardial_fat', l }));
  };
  fatTube(g.avRight, 0.0040, 'cardio_coronary_sulcus');
  fatTube(g.avLeft, 0.0038, 'cardio_coronary_sulcus');
  fatTube(g.ant, 0.0032, 'cardio_ant_iv_sulcus');
  fatTube(g.post, 0.0032, 'cardio_post_iv_sulcus');
  const heartBody = S.smooth(0.0035, heartCore, ...fat);
  const fBody = field(heartBody);

  const cor = coronaries(fBody, g, aValve.dirs.map(sinusC));

  const membranes: SdfNode[] = [
    ...aValve.cusps,
    ...semilunar(PV, PVn, 0.0103, AV, 'cardio_valve_pulmonary').cusps,
    mitral.node,
    tricuspid.node,
  ];

  // deepest point of the RV crescent on a radial probe below the outflow tract
  const fRV = field(RV);
  const rvProbe = add(LVc, mul(L, -0.012));
  let rvWay: V3 = add(rvProbe, mul(SD, 0.031)), rvBest = Infinity;
  for (let k = 0; k <= 40; k++) {
    const q = add(add(rvProbe, mul(SD, 0.020 + 0.0005 * k)), mul(TD, -0.004));
    const dv = fRV.d(q);
    if (dv < rvBest) { rvBest = dv; rvWay = q; }
  }
  const tvIn = add(TV, mul(nTV, 0.010));
  // detour around the chordae of the anterior papillary muscle (found with a clearance search)
  const rvIn = add(lerp(tvIn, rvWay, 0.5), add(add(mul(L, -0.008), mul(SD, -0.010)), mul(TD, 0.004)));
  const way: Record<string, V3> = {
    RA: RAc, TV, TV_in: tvIn, RV_in: rvIn,
    RV: rvWay, RVOT: RVOT_MID, PV,
    LA: LAc, MV, MV_in: add(MV, mul(nMV, 0.014)), LV: add(LVc, mul(L, -0.004)), LVOT: LVOT_MID, AV,
    SVC_IN, IVC_IN,
  };

  return {
    parts,
    organs: [heartBody],
    vesselSolids: cor.solids,
    membranes,
    coronaries: cor.vessels,
    aorticRoot,
    way,
    coronaryPath: cor.path,
    outer: fBody,
    grooves: g,
  };
}

// ───────────────────────────── grooves ─────────────────────────────
/** Distance from p to segment ab. */
function segDist(p: V3, a: V3, b: V3): number {
  const ab = sub(b, a);
  const h = Math.max(0, Math.min(1, dot(sub(p, a), ab) / dot(ab, ab)));
  return len(sub(p, add(a, mul(ab, h))));
}

export interface Grooves {
  /** Right / left AV (coronary) sulcus, each ordered from anterior (great arteries) to the crux. */
  avRight: V3[]; avLeft: V3[];
  /** Interventricular sulci, ordered base → apex. */
  ant: V3[]; post: V3[];
}

/**
 * Grooves = crease curves where two lobes of the heart meet on the outer surface:
 * the zero set of dA − dB restricted to the union surface (A, B = lobe fields).
 */
function grooves(fU: Field, fFilled: Field, fLV: Field, fRV: Field, fVent: Field, fAtr: Field): Grooves {
  /** Outermost surface point along the ray o + t·dir (marching inwards from t = 70 mm). */
  const surfWith = (f: Field) => (o: V3, dir: V3): V3 | null => {
    if (f.d(o) >= 0) return null;
    const u = norm(dir);
    const T = 0.07;
    let t = T, prev = f.d(add(o, mul(u, T)));
    while (t > 0) {
      // sphere-trace inwards while far, fixed steps near the surface
      const step = Math.max(0.0007, Math.min(prev * 0.9, 0.012));
      const tn = t - step;
      const cur = f.d(add(o, mul(u, tn)));
      if (cur < 0) {
        let a = tn, b = t;
        for (let k = 0; k < 10; k++) { const m = (a + b) / 2; if (f.d(add(o, mul(u, m))) < 0) a = m; else b = m; }
        return add(o, mul(u, (a + b) / 2));
      }
      t = tn; prev = cur;
    }
    return null;
  };
  const surfAt = surfWith(fU);
  const surfRing = surfWith(fFilled);
  /** Search parameter range [a0,a1] for the sign change of dA−dB on the surface; returns the parameter. */
  const creaseParam = (pt: (a: number) => V3 | null, fa: Field, fb: Field, a0: number, a1: number, n: number): number | null => {
    let prevA = a0, prevG = NaN;
    const gOf = (a: number) => { const p = pt(a); return p ? fa.d(p) - fb.d(p) : null; };
    for (let i = 0; i <= n; i++) {
      const a = a0 + ((a1 - a0) * i) / n;
      const g = gOf(a);
      if (g === null) { prevG = NaN; continue; }
      if (!Number.isNaN(prevG) && Math.sign(g) !== Math.sign(prevG) && Math.abs(g) < 0.01 && Math.abs(prevG) < 0.01) {
        let lo = prevA, hi = a, glo = prevG;
        for (let k = 0; k < 8; k++) {
          const m = (lo + hi) / 2;
          const gm = gOf(m);
          if (gm === null) break;
          if (Math.sign(gm) === Math.sign(glo)) { lo = m; glo = gm; } else hi = m;
        }
        return (lo + hi) / 2;
      }
      prevA = a; prevG = g;
    }
    return null;
  };
  const crease = (pt: (a: number) => V3 | null, fa: Field, fb: Field, a0: number, a1: number, n: number): V3 | null => {
    const a = creaseParam(pt, fa, fb, a0, a1, n);
    return a === null ? null : pt(a);
  };
  // interventricular sulci
  const iv = (sign: number): V3[] => {
    const pts: V3[] = [];
    for (let s = -0.030; s <= 0.040; s += 0.005) {
      const o = add(LVc, mul(L, s));
      const p = crease((a) => surfAt(o, add(mul(SD, Math.cos(a)), mul(TD, sign * Math.sin(a)))), fRV, fLV, 0.0, 2.6, 26);
      if (p) pts.push(p);
    }
    return pts;
  };
  const ant = iv(-1);
  const post = iv(1);
  // coronary sulcus: crease between ventricles and atria around the base
  const ringC = lerp(lerp(MV, TV, 0.5), AV, 0.2);
  const [, e1, e2] = basis(L, [0, 1, 0]);
  const N = 40;
  const dirOf = (th: number) => add(mul(e1, Math.cos(th)), mul(e2, Math.sin(th)));
  const rootish = (p: V3) => segDist(p, AV, AO[1]) < 0.021 || segDist(p, PV, PT_PTS[1]) < 0.019;
  const ring: { th: number; s: number | null; root: boolean }[] = [];
  for (let i = 0; i < N; i++) {
    const th = (i / N) * Math.PI * 2;
    const ptS = (s: number) => surfRing(add(ringC, mul(L, s)), dirOf(th));
    const sv = creaseParam(ptS, fVent, fAtr, 0.03, -0.03, 24);
    const p = sv === null ? ptS(0) : ptS(sv);
    // the notch occupied by the aortic root / pulmonary trunk is not part of the epicardial ring
    ring.push({ th, s: sv, root: !p || rootish(p) });
  }
  // the anterior notch (great arteries) is the sector around the direction to the arterial roots
  const toRoots = norm(perp(sub(lerp(AV, PV, 0.5), ringC), L));
  const thRoots = Math.atan2(dot(toRoots, e2), dot(toRoots, e1));
  const angDist = (a: number, b: number) => { const d = Math.abs(a - b) % (Math.PI * 2); return Math.min(d, Math.PI * 2 - d); };
  const valid: { th: number; p: V3 }[] = [];
  for (const q of ring) {
    if (q.s === null || q.root || angDist(q.th, thRoots) < 0.95) continue;
    const p = surfRing(add(ringC, mul(L, q.s)), dirOf(q.th));
    if (p) valid.push({ th: q.th, p });
  }
  // start right after the notch, go around the back
  const rel = (th: number) => ((th - thRoots + Math.PI * 4) % (Math.PI * 2));
  valid.sort((a, b) => rel(a.th) - rel(b.th));
  // bridge angular gaps (lobes not meeting cleanly) by interpolating and projecting onto the surface
  const arc: V3[] = [];
  for (let i = 0; i < valid.length; i++) {
    if (i > 0 && rel(valid[i].th) - rel(valid[i - 1].th) > (Math.PI * 2 / N) * 1.5) {
      const a = valid[i - 1].p, b = valid[i].p;
      const n = Math.ceil(len(sub(b, a)) / 0.005);
      for (let k = 1; k < n; k++) arc.push(fU.project(lerp(a, b, k / n)));
    }
    arc.push(valid[i].p);
  }
  // split at the crux: ring point closest to the top of the posterior IV sulcus
  const top = post[0];
  let ci = Math.floor(arc.length / 2);
  if (top) {
    let bd = Infinity;
    arc.forEach((p, i) => { const d = len(sub(p, top)); if (d < bd) { bd = d; ci = i; } });
  }
  let A = arc.slice(0, ci + 1), B = arc.slice(ci).reverse();
  const meanX = (q: V3[]) => q.reduce((s, p) => s + p[0], 0) / Math.max(1, q.length);
  if (meanX(A) > meanX(B)) [A, B] = [B, A];
  return { avRight: A, avLeft: B, ant, post };
}

// ───────────────────────────── coronaries ─────────────────────────────
function coronaries(f: Field, g: Grooves, sinusCentres: V3[]): { vessels: Vessel[]; solids: SdfNode[]; path: V3[] } {
  const vessels: Vessel[] = [];
  const solids: SdfNode[] = [];
  /** Point on the epicardial surface lifted by h along the outward normal. */
  const lift = (p: V3, h: number): V3 => { const q = f.project(p); return add(q, mul(f.grad(q), h)); };
  const liftAll = (pts: V3[], h: number) => pts.map((p) => lift(p, h));
  const seg = (pts: V3[], i0: number, i1: number) => pts.slice(Math.max(0, i0), Math.min(pts.length, i1));
  const H = 0.0021; // lumen centre height above the fat surface line
  // sinuses: right = the one with smaller x among the two facing the pulmonary valve (closest to PV)
  const byPV = sinusCentres.map((c, i) => ({ c, i, d: len(sub(c, PV)) })).sort((a, b) => a.d - b.d);
  const facing = [byPV[0], byPV[1]].sort((a, b) => a.c[0] - b.c[0]);
  const rSinus = facing[0].c, lSinus = facing[1].c;
  const ostium = (sc: V3, toward: V3): { o: V3; out: V3 } => {
    const out = norm(perp(sub(sc, AV), AVn));
    const o = add(sc, mul(out, 0.0060));
    void toward;
    return { o, out };
  };

  // ── left coronary artery: LMCA → LAD + LCx ──
  const antG = liftAll(g.ant, H);
  const leftG = liftAll(g.avLeft, H);
  const rightG = liftAll(g.avRight, H);
  const postG = liftAll(g.post, H);
  const lo = ostium(lSinus, antG[0] ?? PV);
  const bif = lift(lerp(antG[0] ?? lo.o, leftG[0] ?? lo.o, 0.5), H);
  const lmca: V3[] = [lSinus, lo.o, add(lo.o, mul(lo.out, 0.004)), bif];
  vessels.push({ id: 'cor_lmca', l: 'cardio_lca', t: 'artery_lumen', sys: 'arteries_small', pts: lmca, r: [0.0020, 0.0020, 0.0019, 0.0018], smooth: 4, conn: ['aorta_root', 'cor_lad', 'cor_lcx'] });
  const nLad = Math.max(2, Math.round(antG.length * 0.62));
  const lad = [bif, ...seg(antG, 1, nLad)];
  vessels.push({ id: 'cor_lad', l: 'cardio_lad', t: 'artery_lumen', sys: 'arteries_small', pts: lad, r: lad.map((_, i) => 0.0016 - (0.0004 * i) / Math.max(1, lad.length - 1)), smooth: 3, conn: ['cor_lmca'] });
  const ladRest = liftAll(seg(g.ant, nLad - 1, g.ant.length), H * 0.9);
  ladRest.push(lift(add(APEX, mul(L, 0.002)), 0.0012));
  solids.push(S.tube(ladRest, ladRest.map((_, i) => 0.0023 - (0.0013 * i) / Math.max(1, ladRest.length - 1)), { smooth: 3, t: 'artery', l: 'cardio_lad' }));
  const nLcx = Math.max(2, Math.round(leftG.length * 0.4));
  // the LCx sits deeper in the groove fat (the left pulmonary veins pass just above it)
  const lcx = [bif, ...seg(liftAll(g.avLeft, H * 0.65), 1, nLcx)];
  vessels.push({ id: 'cor_lcx', l: 'cardio_lcx', t: 'artery_lumen', sys: 'arteries_small', pts: lcx, r: lcx.map((_, i) => 0.0015 - (0.0003 * i) / Math.max(1, lcx.length - 1)), smooth: 3, conn: ['cor_lmca'] });
  const lcxRest = liftAll(seg(g.avLeft, nLcx - 1, Math.round(g.avLeft.length * 0.85)), H * 0.9);
  if (lcxRest.length >= 2) solids.push(S.tube(lcxRest, lcxRest.map((_, i) => 0.0022 - (0.0010 * i) / Math.max(1, lcxRest.length - 1)), { smooth: 3, t: 'artery', l: 'cardio_lcx' }));
  // obtuse marginal branch: from the LCx down the left (obtuse) margin of the LV towards the apex
  const omStart = lcx[lcx.length - 1];
  // aimed ≈ 1.5 cm above the apex: the branch stays on the pulmonary (lateral) surface, off the diaphragmatic one
  const omAim = add(APEX, [-0.002, 0.015, -0.004]);
  const omPts = [omStart, lift(lerp(omStart, omAim, 0.35), 0.0014), lift(lerp(omStart, omAim, 0.7), 0.0012)];
  solids.push(S.tube(omPts, [0.0018, 0.0014, 0.0010], { smooth: 4, t: 'artery', l: 'cardio_om' }));
  // diagonal branches from the LAD over the anterior LV wall
  for (const k of [0.25, 0.5]) {
    const i = Math.min(antG.length - 1, Math.round(antG.length * k));
    const s = antG[i];
    if (!s) continue;
    const dir = norm(perp(sub(add(APEX, mul(SD, -0.03)), s), f.grad(s)));
    const d1 = lift(add(s, mul(dir, 0.018)), 0.0012), d2 = lift(add(s, mul(dir, 0.034)), 0.0011);
    solids.push(S.tube([lift(s, 0.0015), d1, d2], [0.0016, 0.0012, 0.0009], { smooth: 4, t: 'artery', l: 'cardio_diag' }));
  }

  // ── right coronary artery: right AV groove → crux → posterior descending ──
  const ro = ostium(rSinus, rightG[0] ?? TV);
  // lumen ends before the crux (the coronary sinus and IVC open nearby); the rest continues as a solid
  const nRca = Math.max(2, rightG.length - 3);
  const rca = [rSinus, ro.o, add(ro.o, mul(ro.out, 0.004)), ...seg(rightG, 0, nRca)];
  vessels.push({ id: 'cor_rca', l: 'cardio_rca', t: 'artery_lumen', sys: 'arteries_small', pts: rca, r: rca.map((_, i) => (i < 2 ? 0.0019 : 0.0017 - (0.0004 * (i - 2)) / Math.max(1, rca.length - 3))), smooth: 3, conn: ['aorta_root'] });
  const pda = liftAll(g.post, H * 0.9);
  if (pda.length >= 2) {
    pda.unshift(...liftAll(seg(g.avRight, nRca - 1, g.avRight.length), H * 0.9));
    solids.push(S.tube(pda, pda.map((_, i) => 0.0023 - (0.0014 * i) / Math.max(1, pda.length - 1)), { smooth: 3, t: 'artery', l: 'cardio_pda' }));
  }
  // acute marginal branch along the inferior border of the RV
  const amI = Math.round(rightG.length * 0.45);
  if (rightG[amI]) {
    const s = rightG[amI];
    const target = add(add(RVc, mul(L, 0.03)), mul(SD, 0.03));
    const dir = norm(perp(sub(target, s), f.grad(s)));
    solids.push(S.tube([lift(s, 0.0016), lift(add(s, mul(dir, 0.02)), 0.0012), lift(add(s, mul(dir, 0.038)), 0.0011)], [0.0016, 0.0012, 0.0009], { smooth: 4, t: 'artery', l: 'cardio_am' }));
  }

  // ── cardiac veins (solid): great cardiac vein → coronary sinus → RA; middle cardiac vein ──
  const side = (pts: V3[], off: number) => pts.map((p, i) => {
    const t = norm(sub(pts[Math.min(pts.length - 1, i + 1)], pts[Math.max(0, i - 1)]));
    const n = f.grad(p);
    return lift(add(p, mul(norm(cross(n, t)), off)), 0.0016);
  });
  const gcvAnt = side(seg(g.ant, 1, Math.round(g.ant.length * 0.8)).reverse(), -0.0042);
  const gcvLeft = side(seg(g.avLeft, 0, Math.round(g.avLeft.length * 0.5)), 0.0042);
  const gcv = [...gcvAnt, ...gcvLeft];
  if (gcv.length >= 2) solids.push(S.tube(gcv, gcv.map((_, i) => 0.0012 + (0.0010 * i) / Math.max(1, gcv.length - 1)), { smooth: 3, t: 'vein', l: 'cardio_gcv' }));
  const csPts = side(seg(g.avLeft, Math.round(g.avLeft.length * 0.5) - 1, g.avLeft.length), 0.0045);
  if (csPts.length >= 2) {
    // ends against the posterior wall of the RA, beside the IVC opening
    csPts.push(lift(add(IVC_IN, [0.010, 0.004, -0.010]), 0.0006));
    solids.push(S.tube(csPts, csPts.map((_, i) => 0.0024 + (0.0014 * i) / Math.max(1, csPts.length - 1)), { smooth: 3, t: 'vein', l: 'cardio_cs' }));
  }
  const mcv = side(seg(g.post, 1, g.post.length), 0.0040).reverse();
  if (mcv.length >= 2 && csPts.length) {
    mcv.push(csPts[csPts.length - 2] ?? csPts[0]);
    solids.push(S.tube(mcv, mcv.map((_, i) => 0.0010 + (0.0012 * i) / Math.max(1, mcv.length - 1)), { smooth: 3, t: 'vein', l: 'cardio_mcv' }));
  }

  // the flight path follows the smoothed lumen centrelines (the tubes are Catmull-Rom curves)
  const ladV = vessels.find((v) => v.id === 'cor_lad')!, lmcaV = vessels.find((v) => v.id === 'cor_lmca')!;
  const path = [add(AV, mul(AVn, 0.008)), lSinus, ...vesselSamples(lmcaV).p.slice(1), ...vesselSamples(ladV).p.slice(1)];
  return { vessels, solids, path };
}
