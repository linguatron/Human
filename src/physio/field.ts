/**
 * The physiology displacement field d(p, t): one smooth, bounded vector field over the REST anatomy
 * (the meshed SDF), drawn by moving every vertex of every layer by d (vertex shader, glsl.ts — the
 * same formulas in float32) and used by the spatial queries (index.ts: inverse map, distance scale).
 * Applying ONE field to all layers keeps them consistent: for |∇d| small enough the map p → p + d(p)
 * is a diffeomorphism, so nothing that is apart at rest can intersect while it moves.
 *
 * Components (each with a compact support inside an axis-aligned box):
 *  - heart: radial contraction of the ventricles towards the LV long axis (the RV free wall towards
 *    the septum), descent of the AV plane towards the apex (≈ 12 mm, the atria stretch), atrial
 *    contraction towards the RA / LA centres, the chordae and free edges of the mitral / tricuspid
 *    cusps drawn in with the closing leaflets, all clamped at the back of the sternum (the heart
 *    slides along the anterior chest wall instead of pushing into it);
 *  - arteries: the pressure pulse widens the aortic root, ascending aorta, arch and pulmonary trunk (≈ 7 %);
 *  - breath: descent of the diaphragm domes with the lungs, heart and upper abdominal organs (≈ 17 mm),
 *    forward motion of the anterior chest and abdominal wall (pump handle, ≈ 5 mm), lateral motion
 *    of the lower ribs (bucket handle, ≈ 2 mm); the spine and the arms stay;
 *  - peristalsis: a contraction ring travelling down the oesophagus (≈ 3.5 cm/s), antral waves of
 *    the stomach towards the pylorus (3/min), each a radial contraction about the lumen centreline;
 *  - valves (glass only): the mitral / tricuspid leaflets close the orifice (they hang 0–3 mm from the
 *    inflow walls, so a closure of every layer would drag the walls along), the cusps of the aortic
 *    and pulmonary valves swing open against the sinus wall. This motion is applied first, in rest
 *    space, and the moved point is then carried by the other components (d = v + d_all(p + v)): the
 *    leaflets keep their place relative to the walls they hang in however those move.
 *
 * Every position below is relative to an ANCHOR (rest-space point): the shader receives the anchors
 * relative to a reference point near the camera (precise at cell scale), the JS version uses them
 * in double precision. Keep displace() and glsl.ts in step (tests/physio.test.ts checks the bounds,
 * the browser parity check compares both).
 */
import type { Box, V3 } from '../sdf/types';
import { add, cross, dot, mul, norm, sub } from '../sdf/math';
import { VESSELS } from '../anatomy/landmarks';
import {
  APEX, AV, AVn, hd, L, LAc, LVc, MV, nMV, nTV, PT_PTS, PV, PVn, RA_AX, RAc, SD, TD, TV, TV_LOBE, TV_SADDLE,
} from '../anatomy/modules/cardio/heart';
import { AORTA_LINE } from '../anatomy/modules/cardio/vessels';
import { basis } from '../anatomy/modules/cardio/geom';
import { ESOPHAGUS, ESOPHAGUS_R, STOMACH } from '../anatomy/modules/digestive/layout';
import { ESO_AMP, type Drive } from './cycle';
import type { RestMap } from '../sdf/restMap';
import { blockK, buildRestTable, onTable, pushForward, REACH, tablePBox, tableU, type RestTable } from './restTable';

// ───────────────────────────── geometry ─────────────────────────────

/** Back of the sternum / costal cartilages: the plane the heart's sternocostal surface is flattened to (cardio/heart.ts). */
const CHEST_N: V3 = norm([0, 0.127, 1]);
const CHEST_O = (0.072 + 1.425 * 0.127 - 0.0125) / Math.hypot(0.127, 1);
const LA_AX = basis(hd(norm([1, 0.12, -0.08])), hd([0, 1, 0]));

/** Semilunar valve frame (as in cardio/heart.ts semilunar()): axis, commissure reference e1, e2 = U × e1. */
function slFrame(V: V3, U: V3, toward: V3): [V3, V3, V3] {
  const [u, e1] = basis(U, sub(toward, V));
  return [u, e1, cross(u, e1)];
}
const AVF = slFrame(AV, AVn, PV);
const PVF = slFrame(PV, PVn, AV);

/** Douglas–Peucker: the fewest points of P that keep every point of P within tol of the polyline. */
function simplify(P: V3[], tol: number): V3[] {
  const keep = P.map((_, i) => i === 0 || i === P.length - 1);
  const rec = (i: number, j: number): void => {
    const a = P[i], ab = sub(P[j], a), l2 = dot(ab, ab);
    let m = 0, k = -1;
    for (let q = i + 1; q < j; q++) {
      const ap = sub(P[q], a), t = Math.max(0, Math.min(1, dot(ap, ab) / l2));
      const d = Math.hypot(ap[0] - ab[0] * t, ap[1] - ab[1] * t, ap[2] - ab[2] * t);
      if (d > m) { m = d; k = q; }
    }
    if (m > tol) { keep[k] = true; rec(i, k); rec(k, j); }
  };
  rec(0, P.length - 1);
  return P.filter((_, i) => keep[i]);
}
/**
 * Aortic root → arch (pulse): the centreline the aorta is built along (cardio/vessels.ts AORTA_LINE,
 * the spline through VESSELS.aorta; its control polygon lies up to 4.7 mm off it) from the valve to
 * the 7th landmark (beyond the arch), thinned to 0.5 mm. Pulmonary trunk; oesophagus; gastric antrum
 * (body → pylorus).
 */
const AO_END = AORTA_LINE.reduce((b, p, i, a) => (Math.hypot(...sub(p, VESSELS.aorta[6])) < Math.hypot(...sub(a[b], VESSELS.aorta[6])) ? i : b), 0);
const AORTA_PTS: V3[] = [AV, ...simplify(AORTA_LINE.slice(0, AO_END + 1), 0.0005)];
const PT_LINE: V3[] = [PV, ...PT_PTS.slice(1)];
const ESO_PTS: V3[] = ESOPHAGUS.map((p) => [...p] as V3);
const STO_FROM = 4;
const STO_PTS: V3[] = STOMACH.path.slice(STO_FROM).map((p) => [...p] as V3);
const STO_R: number[] = STOMACH.radii.slice(STO_FROM);

/** Cumulative arc length of a polyline (first entry 0). */
function cumLen(P: V3[]): number[] {
  const c = [0];
  for (let i = 1; i < P.length; i++) c.push(c[i - 1] + Math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1], P[i][2] - P[i - 1][2]));
  return c;
}

/** Anchor indices (rest-space points; the shader gets them relative to its reference point). */
export const A = {
  apex: 0, lv: 1, ra: 2, la: 3, chest: 4, breath: 5, av: 6, pv: 7, mv: 8, tv: 9,
  aorta: 10, pt: 10 + AORTA_PTS.length, eso: 10 + AORTA_PTS.length + PT_LINE.length,
  sto: 10 + AORTA_PTS.length + PT_LINE.length + ESO_PTS.length,
} as const;

export const ANCHORS: V3[] = [
  APEX, LVc, RAc, LAc, mul(CHEST_N, CHEST_O), [0, 1.2, 0], AV, PV, MV, TV,
  ...AORTA_PTS, ...PT_LINE, ...ESO_PTS, ...STO_PTS,
];

/** Constants of the field (shared with glsl.ts). Lengths in metres. */
export const F = {
  // heart frame: L (base → apex), SD (septal: LV axis → RV), TD = L × SD
  L, SD, TD,
  /** Ventricular contraction: LV fraction and its radial window (r from the LV axis), RV free wall. */
  lvF: 0.21, lvR0: 0.014, lvR1: 0.036,
  rvF: 0.105, rvIn0: 0.020, rvIn1: 0.030, rvOut0: 0.040, rvOut1: 0.056, rvSide0: 0.2, rvSide1: 0.6,
  /** Ventricular window along u (distance from the apex towards the base). */
  vU0: 0.0, vU1: 0.02, vU2: 0.08, vU3: 0.105,
  /** AV-plane descent: amplitude, ramp apex → AV plane, stretch of the atria, lateral support. */
  bd: 0.012, gU1: 0.09, gA0: 0.092, gA1: 0.135, gA2: 0.165, latR0: 0.055, latR1: 0.085,
  /** Atria: frames and radii of the contraction ellipsoids, fraction, falloff in normalised radius. */
  raAx: RA_AX as [V3, V3, V3], raR: [0.026, 0.020, 0.019] as V3,
  laAx: LA_AX as [V3, V3, V3], laR: [0.028, 0.016, 0.016] as V3,
  atF: 0.16, atK0: 0.85, atK1: 1.55,
  /**
   * Mitral / tricuspid leaflets (cardio/heart.ts avValve): axis U (into the ventricle) and the body the
   * leaflets hang on — a round cone from the annulus (radius Ra) to the free edge (Rf, `depth` below
   * it); z1: depth below the annulus where the closure is complete; reach: radius beyond which
   * nothing moves. The tricuspid annulus is oval and saddle-shaped (TV_LOBE, TV_SADDLE): its body is
   * blended (k) with the lobe — an ellipsoid centred `o` from TV, axes ax, radii r (h1 = 7 mm along U,
   * as in buildHeart) — and depths count from the bent annulus (the cylinder of radius rc round the
   * axis through TV + o along w; depth = rc − distance from it).
   */
  mv: { U: nMV, Ra: 0.0122, depth: 0.0125, Rf: 0.0072, z1: 0.005, reach: 0.0122 + 0.003, chH0: 0.0125 + 0.0006, chH1: 0.0188 },
  tv: {
    U: nTV, Ra: 0.0125, depth: 0.0120, Rf: 0.0100, z1: 0.0055,
    reach: Math.max(0.0125, TV_LOBE.d + TV_LOBE.r) + TV_LOBE.k / 4 + 0.004, chH0: 0.0120 + 0.0006, chH1: 0.018,
  },
  tvLobe: {
    o: mul(TV_LOBE.v, TV_LOBE.d), ax: [TV_LOBE.v, norm(cross(nTV, TV_LOBE.v)), nTV] as [V3, V3, V3],
    r: [TV_LOBE.r, TV_LOBE.r, 0.007] as V3, k: TV_LOBE.k,
  },
  tvSaddle: { o: mul(nTV, TV_SADDLE.rc), w: TV_SADDLE.w, rc: TV_SADDLE.rc },
  /**
   * Closure (AV closed, drive avc): every point near the leaflets moves towards the valve axis by a
   * fraction of its distance. Glass (the leaflets, in rest space; displace() then carries them with
   * every layer): avcMax, ramped in from the annulus to z1, faded out below the free edge (depth →
   * depth + avcB) and outside the body (avcW0 → avcW1) — the orifice closes to a pinhole. All layers (the chordae and the papillary tips by the free edge): avcC,
   * ramped in avcC0 → avcC1 below the annulus and faded out avcCW0 → avcCW1 outside the body — the
   * chordae follow part of the way while the inflow walls next to the leaflets stay (≤ 2.4 mm).
   */
  avcMax: 0.97, avcB: 0.009, avcW0: 0.0007, avcW1: 0.003,
  avcC: 0.6, avcC0: 0.006, avcC1: 0.009, avcCW0: 0.00045, avcCW1: 0.0024,
  /**
   * The chordae themselves (displaceChordae; drawn for the tendon vertices of the solid layer): they
   * close with the leaflets they hold — avcMax of the way to the valve axis, ramped in below the annulus
   * as the leaflets (z1), so at their insertions they move exactly as the leaflet edge — down to just
   * below the deepest free edge (chH0, in mv / tv; above it a chord can lie beside a leaflet, which must
   * not overtake it), then faded out to rest at chH1: the tricuspid at its septal papillary head (19.5 mm
   * below the annulus), the mitral just above the forks of its chordae (18.9 … 21.4 mm; the papillary heads
   * are 34.5 mm down), whose bundled thin cones the coarser mesh levels wrap with a few vertices of the
   * cavity's endocardium — those keep the space field, so the chordae must be at rest there. Beyond
   * chR0 → chR1 from the axis it fades out too (the chordae stay within 14.2 mm of their own valve's
   * axis, ≥ 31 mm from the other's).
   */
  chR0: 0.015, chR1: 0.018,
  /** Chest plane clamp: normal, normal-motion fade (behind the plane), total fade (around it). */
  chestN: CHEST_N, chestK1: 0.012, chestF0: -0.004, chestF1: 0.002,
  /** Arterial pulse: radial widening fraction, lumen radii, falloff (normalised radius). */
  aoF: 0.07, aoR: 0.0115, ptR: 0.011, aoK0: 1.0, aoK1: 1.6,
  /**
   * Semilunar cusps (glass): frames, annulus radii; the window of the cusps in h / R (cardio/heart.ts
   * semilunar(): commissures and the top of the cusps at 0.62 R + 0.2 mm, so the whole cusp turns and
   * nothing above it moves).
   */
  avF: AVF, avR: 0.0104, pvF: PVF, pvR: 0.0103, slTop0: 0.68, slTop1: 0.88,
  /**
   * Opening: each cusp point turns about the hinge (on the attachment: 0.6 mm outside the annulus,
   * 0.5 mm below it) towards the polar angle slOpen in the (ρ − R, h) plane, by 1 − slKeep of the way
   * — the cusp lies back in its sinus (aortic 80°, pulmonary 82°; at the commissures 92°, along the
   * wall). slKeep: the share of its spread of polar angles the open cusp keeps (turned all the way, the
   * 1 mm cusp collapsed to a sheet of zero thickness, its two faces coinciding).
   */
  slHinge: [0.0006, -0.0005] as [number, number],
  slOpen: [(80 * Math.PI) / 180, (82 * Math.PI) / 180] as [number, number], slOpenC: (92 * Math.PI) / 180, slKeep: 0.12,
  /** Breathing (relative to the anchor (0, 1.2, 0)). */
  brD: 0.017,
  brVTop: 0.23, brVDome: 0.01, brVLow0: -0.26, brVLow1: -0.01,
  brAx: 0.13, brAz: 0.075, brH0: 0.5, brH1: 1.0, brSpineZ: -0.065, brSp0: 0.03, brSp1: 0.065,
  brChest: 0.034, brChY: [0.27, 0.19, -0.10, -0.04] as [number, number, number, number],
  brAbd: 0.045, brAbY: [0.0, -0.08, -0.30, -0.22] as [number, number, number, number],
  brZ0: -0.03, brZf0: -0.05, brZf1: -0.01, brZc0: 0.16, brZc1: 0.24, brWz0: 0.15, brWz1: 0.2,
  brLat: 0.022, brLatY: [0.24, 0.12, -0.14, -0.07] as [number, number, number, number], brWl0: 0.14, brWl1: 0.17,
  /** Lateral motion only within the trunk's depth (front cap brZc*, back -0.15 → -0.22). */
  brZb0: -0.15, brZb1: -0.22,
  /** Peristalsis: radii, wave half-widths, falloff. */
  esoR: ESOPHAGUS_R, esoSigma: 0.02, esoK0: 1.0, esoK1: 2.0,
  stoSigma: 0.018, stoK0: 1.0, stoK1: 1.6, stoA0: 0.45, stoA1: 0.55,
  esoN: ESO_PTS.length, stoN: STO_PTS.length, aoN: AORTA_PTS.length, ptN: PT_LINE.length,
  esoCum: cumLen(ESO_PTS), stoCum: cumLen(STO_PTS), stoR: STO_R,
} as const;

/** Lengths of the peristalsis centrelines (m). */
export const ESO_LEN = F.esoCum[F.esoCum.length - 1];
export const STO_LEN = F.stoCum[F.stoCum.length - 1];

// ───────────────────────────── support boxes ─────────────────────────────

function boxOf(P: V3[], r: number): Box {
  const b: Box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (const p of P) for (let i = 0; i < 3; i++) { b[i] = Math.min(b[i], p[i] - r); b[i + 3] = Math.max(b[i + 3], p[i] + r); }
  return b;
}
function boxJoin(...bs: Box[]): Box {
  const b: Box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (const x of bs) for (let i = 0; i < 3; i++) { b[i] = Math.min(b[i], x[i]); b[i + 3] = Math.max(b[i + 3], x[i + 3]); }
  return b;
}

/** Component ids, in the order of SUPPORT / BOUND. */
export const COMPONENTS = ['heart', 'breath', 'arteries', 'eso', 'stomach', 'valves'] as const;
export type ComponentId = (typeof COMPONENTS)[number];

/**
 * Axis-aligned boxes (rest space) outside which a component is exactly zero (conservative). The
 * heart: the cylinder u ∈ [0, gA2], r < latR1 about the LV axis (ventricles, descent) plus the atrial
 * ellipsoids; the valves lie inside it.
 */
export const SUPPORT: Record<ComponentId, Box> = (() => {
  const top = add(APEX, mul(L, -F.gA2));
  const heart = boxJoin(
    boxOf([APEX, top], F.latR1),
    boxOf([RAc], Math.max(...F.raR) * F.atK1), boxOf([LAc], Math.max(...F.laR) * F.atK1),
  );
  const B0: V3 = [0, 1.2, 0];
  const bx = Math.max(F.brWl1, F.brWz1) + 0.005;
  const breath: Box = [-bx, B0[1] + F.brAbY[2], F.brZb1 - 0.005, bx, B0[1] + F.brChY[0], F.brZc1 + 0.005];
  const arteries = boxJoin(boxOf(AORTA_PTS, F.aoR * F.aoK1), boxOf(PT_LINE, F.ptR * F.aoK1));
  const eso = boxOf(ESO_PTS, F.esoR * F.esoK1);
  const stomach = boxOf(STO_PTS, Math.max(...STO_R) * F.stoK1);
  const avBox = (c: V3, V: { U: V3; depth: number; reach: number }) => boxOf([c, add(c, mul(V.U, V.depth + F.avcB))], V.reach);
  const valves = boxJoin(boxOf([AV], F.avR * 1.6), boxOf([PV], F.pvR * 1.6), avBox(MV, F.mv), avBox(TV, F.tv));
  // (the heart's chest clamp only removes motion; the box is padded by 1 mm for float32 slack)
  const pad = (b: Box): Box => [b[0] - 0.001, b[1] - 0.001, b[2] - 0.001, b[3] + 0.001, b[4] + 0.001, b[5] + 0.001];
  return { heart: pad(heart), breath: pad(breath), arteries: pad(arteries), eso: pad(eso), stomach: pad(stomach), valves: pad(valves) };
})();

/** Union of all supports. */
export const SUPPORT_ALL: Box = boxJoin(...COMPONENTS.map((c) => SUPPORT[c]));

/**
 * Upper bounds of |d| per component at full amplitude (m; measured on a dense grid in
 * tests/physio.test.ts, rounded up ≥ 20 %).
 */
export const BOUND: Record<ComponentId, number> = {
  heart: 0.019, breath: 0.022, arteries: 0.0016, eso: 0.006, stomach: 0.011, valves: 0.021,
};

/** Largest displacement anywhere (m): the sum of the component bounds. */
export const MAX_DISPLACEMENT = COMPONENTS.reduce((s, c) => s + BOUND[c], 0);

const inBox = (b: Box, x: number, y: number, z: number) =>
  x >= b[0] && y >= b[1] && z >= b[2] && x <= b[3] && y <= b[4] && z <= b[5];
const boxesMeet = (a: Box | ArrayLike<number>, b: Box) =>
  a[0] <= b[3] && a[3] >= b[0] && a[1] <= b[4] && a[4] >= b[1] && a[2] <= b[5] && a[5] >= b[2];

/** Current amplitude scale of each component under drive D (0 when the component is still). */
export function componentScale(c: ComponentId, D: Drive): number {
  switch (c) {
    case 'heart': return Math.max(Math.abs(D.cv), D.ca, Math.abs(D.bd), D.avc);
    case 'breath': return D.br;
    case 'arteries': return D.ao;
    case 'eso': return D.ea / ESO_AMP;
    case 'stomach': return D.sa / 0.5;
    case 'valves': return Math.max(D.so, D.avc);
  }
}

/**
 * The space the field is queried in (every entry point that takes a point or a box: displace,
 * displaceChordae, restPoint, maxDisplacementIn; index.ts physioResidual and the shader): P itself (the
 * atlas), or the scan space S (scan mode, plan R2: physio stays defined in P) through the fitted rest map
 * M: S → P — a vertex at y moves by the field pushed forward through the map (restTable.ts: D(y) = y* − y with
 * M(y*) = M(y) + d_P(M(y)), one discrete M̃ for the GPU and the CPU). The field's own constants (ANCHORS,
 * SUPPORT, F) stay in P. setRestMap(null): the atlas, exactly as before.
 */
let REST_MAP: RestMap | null = null;
let REST_TABLE: RestTable | null = null;
/** Tables built so far (a map set again keeps its table). */
const TABLES = new WeakMap<RestMap, RestTable>();

/** Query the field in the space of `map` (null: in P). The table is built on first use (≈ 0.3 s). */
export function setRestMap(map: RestMap | null): void {
  if (map === REST_MAP) return;
  REST_MAP = map && !map.identity ? map : null;
  REST_TABLE = null;
}

/** The rest map the field is queried through (null: the atlas). */
export function restMapOf(): RestMap | null {
  return REST_MAP;
}

/** The table of the rest map (built now if needed); null in the atlas. */
export function restTable(): RestTable | null {
  if (!REST_MAP) return null;
  if (!REST_TABLE) {
    REST_TABLE = TABLES.get(REST_MAP) ?? buildRestTable(REST_MAP, SUPPORT_ALL);
    TABLES.set(REST_MAP, REST_TABLE);
  }
  return REST_TABLE;
}

/**
 * A query box in the field's space (P): the box itself in the atlas; in the scan space a P box containing the
 * rest points of the box's part on the table (null: nothing of it moves).
 */
export function fieldBox(b: Box | ArrayLike<number>): Box | ArrayLike<number> | null {
  const T = restTable();
  return T ? tablePBox(T, b) : b;
}

/**
 * Bound factor of the drawn displacement over the field's in an S box (|D| ≤ k·|d|; restTable.ts blockK):
 * 1 in the atlas; without a box, the largest anywhere.
 */
export function pushBound(box?: Box | ArrayLike<number>): number {
  const T = restTable();
  return T ? (box ? blockK(T, box, REACH) : T.k) : 1;
}

/**
 * Upper bound of |d(p)| over a box (rest space, [minX, minY, minZ, maxX, maxY, maxZ]): the sum of
 * the bounds of the components whose support meets it, scaled by their current amplitude when a
 * drive is given (0 while the animation is off). Cheap: ≤ 6 box tests.
 */
export function maxDisplacementIn(box: Box | ArrayLike<number>, D?: Drive | null): number {
  if (D && !(D.m > 0)) return 0;
  const T = restTable();
  if (T) {
    // (scan space: the rest points of the box, and the push-forward's bound)
    const pb = tablePBox(T, box);
    if (!pb) return 0;
    const s = boundIn(pb, D);
    return s > 0 ? s * blockK(T, box, REACH) : 0;
  }
  return boundIn(box, D);
}

function boundIn(box: Box | ArrayLike<number>, D?: Drive | null): number {
  if (!boxesMeet(box, SUPPORT_ALL)) return 0;
  let s = 0;
  for (const c of COMPONENTS) {
    if (!boxesMeet(box, SUPPORT[c])) continue;
    s += BOUND[c] * (D ? Math.min(1, componentScale(c, D)) : 1);
  }
  return s;
}

// ───────────────────────────── evaluation ─────────────────────────────

/** smoothstep with any edge order (GLSL's built-in is undefined for e0 ≥ e1; glsl.ts uses the same formula). */
export function ss(e0: number, e1: number, x: number): number {
  let t = (x - e0) / (e1 - e0);
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  return t * t * (3 - 2 * t);
}

const P = ANCHORS;
/** Scratch of the polyline projection: [s, ex, ey, ez, r, R]. */
const LN = new Float64Array(6);
/** Softness of the polyline projection (m): blends the segments' feet near the bisector of a bend. */
export const LINE_TAU = 0.0008;
const SEG_D = new Float64Array(32), SEG_S = new Float64Array(32), SEG_E = new Float64Array(96), SEG_R = new Float64Array(32);

/**
 * Smooth projection onto polyline P[i0 … i0+n−1]: the plain closest point jumps across the bisector
 * of every bend (inner side), so the segments' feet are blended with weights exp(−(dᵢ − d_min)/τ):
 * arc length s and radius R are weighted means, the direction is the normalised weighted mean of the
 * radial vectors and the distance a soft minimum (≤ d_min, smooth). Writes LN = [s, ê·r (radial
 * vector), r, R].
 */
function line(i0: number, n: number, cum: readonly number[], radii: readonly number[] | null, x: number, y: number, z: number): Float64Array {
  let dmin = Infinity;
  for (let i = 0; i < n - 1; i++) {
    const a = P[i0 + i], b = P[i0 + i + 1];
    const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
    const apx = x - a[0], apy = y - a[1], apz = z - a[2];
    let t = (apx * abx + apy * aby + apz * abz) / (abx * abx + aby * aby + abz * abz);
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    const ex = apx - abx * t, ey = apy - aby * t, ez = apz - abz * t;
    const d = Math.sqrt(ex * ex + ey * ey + ez * ez);
    SEG_D[i] = d; SEG_S[i] = cum[i] + t * (cum[i + 1] - cum[i]);
    SEG_E[3 * i] = ex; SEG_E[3 * i + 1] = ey; SEG_E[3 * i + 2] = ez;
    SEG_R[i] = radii ? radii[i] + t * (radii[i + 1] - radii[i]) : 0;
    if (d < dmin) dmin = d;
  }
  let ws = 0, s = 0, R = 0, ex = 0, ey = 0, ez = 0;
  for (let i = 0; i < n - 1; i++) {
    const w = Math.exp(-(SEG_D[i] - dmin) / LINE_TAU);
    ws += w; s += w * SEG_S[i]; R += w * SEG_R[i];
    ex += w * SEG_E[3 * i]; ey += w * SEG_E[3 * i + 1]; ez += w * SEG_E[3 * i + 2];
  }
  const r = Math.max(dmin - LINE_TAU * Math.log(ws), 0);
  const el = Math.sqrt(ex * ex + ey * ey + ez * ez);
  const k = el > 1e-12 ? r / el : 0;
  LN[0] = s / ws; LN[1] = ex * k; LN[2] = ey * k; LN[3] = ez * k; LN[4] = r; LN[5] = R / ws;
  return LN;
}

/** Round cone about an axis, in its (ρ, h) half-plane: radius r1 at h = 0, r2 at h = len (exact, iq). */
export function roundCone2(rho: number, h: number, r1: number, r2: number, len: number): number {
  const b = (r1 - r2) / len, a = Math.sqrt(1 - b * b);
  const k = a * h - b * rho;
  if (k < 0) return Math.sqrt(rho * rho + h * h) - r1;
  if (k > a * len) return Math.sqrt(rho * rho + (h - len) * (h - len)) - r2;
  return a * rho + b * h - r1;
}
/** Polynomial smooth minimum (sdf/evalScalar.ts smin). */
function smin(a: number, b: number, k: number): number {
  let h = 0.5 + (0.5 * (b - a)) / k;
  h = h < 0 ? 0 : h > 1 ? 1 : h;
  return b + (a - b) * h - k * h * (1 - h);
}

/** Radial vector of the last avClosure() (from the valve axis). */
const AVR = new Float64Array(3);
/**
 * Mitral (j = 0) / tricuspid (1) closure at (x, y, z): the fraction of the way to the valve axis — of
 * every layer (`glass` false: chordae, papillary tips) or of the leaflets (`glass` true; displace()
 * moves them first and then with every layer at the moved point, near the axis where the every-layer
 * closure is small: 1 − (1 − cf)(1 − c) ≥ cf of the way). Leaves the radial vector in AVR.
 */
export function avClosure(j: number, x: number, y: number, z: number, glass: boolean): number {
  const c = P[j === 0 ? A.mv : A.tv], V = j === 0 ? F.mv : F.tv, U = V.U;
  const ex = x - c[0], ey = y - c[1], ez = z - c[2];
  const h = ex * U[0] + ey * U[1] + ez * U[2];
  const bot = 1 - ss(V.depth, V.depth + F.avcB, h);
  if (!(bot > 0) || h <= -0.002) return 0;
  const rx = ex - h * U[0], ry = ey - h * U[1], rz = ez - h * U[2];
  const rho = Math.sqrt(rx * rx + ry * ry + rz * rz);
  if (rho >= V.reach) return 0;
  // depth below the annulus (tricuspid: below the saddle)
  let hs = h, sd = roundCone2(rho, h, V.Ra, V.Rf, V.depth);
  if (j === 1) {
    const s = F.tvSaddle, qx = ex - s.o[0], qy = ey - s.o[1], qz = ez - s.o[2];
    const t = qx * s.w[0] + qy * s.w[1] + qz * s.w[2];
    const px = qx - t * s.w[0], py = qy - t * s.w[1], pz = qz - t * s.w[2];
    hs = s.rc - Math.sqrt(px * px + py * py + pz * pz);
    // the lobe of the oval annulus (iq's ellipsoid distance)
    const lb = F.tvLobe, lx = ex - lb.o[0], ly = ey - lb.o[1], lz = ez - lb.o[2];
    const a0 = lx * lb.ax[0][0] + ly * lb.ax[0][1] + lz * lb.ax[0][2];
    const a1 = lx * lb.ax[1][0] + ly * lb.ax[1][1] + lz * lb.ax[1][2];
    const a2 = lx * lb.ax[2][0] + ly * lb.ax[2][1] + lz * lb.ax[2][2];
    const k0 = Math.hypot(a0 / lb.r[0], a1 / lb.r[1], a2 / lb.r[2]);
    const k1 = Math.hypot(a0 / (lb.r[0] * lb.r[0]), a1 / (lb.r[1] * lb.r[1]), a2 / (lb.r[2] * lb.r[2]));
    sd = smin(sd, k1 > 1e-12 ? (k0 * (k0 - 1)) / k1 : -lb.r[2], lb.k);
  }
  if (hs <= 0) return 0;
  AVR[0] = rx; AVR[1] = ry; AVR[2] = rz;
  if (glass) return F.avcMax * bot * ss(0, V.z1, hs) * (1 - ss(F.avcW0, F.avcW1, sd));
  return F.avcC * bot * ss(F.avcC0, F.avcC1, hs) * (1 - ss(F.avcCW0, F.avcCW1, sd));
}

/**
 * Chordae of the mitral (j = 0) / tricuspid (1) valve at (x, y, z): the fraction of the way to the
 * valve axis (F.chR0 …: the leaflets' closure, avcMax ramped in below the annulus over z1, down to chH0,
 * faded out to the papillary heads at chH1 and beyond chR0 → chR1 from the axis). It depends on the
 * radius only through that outer fade, so at every depth and azimuth the chordae keep their radial
 * order (no chord overtakes another). Leaves the radial vector in AVR.
 */
export function chordClosure(j: number, x: number, y: number, z: number): number {
  const c = P[j === 0 ? A.mv : A.tv], V = j === 0 ? F.mv : F.tv, U = V.U;
  const ex = x - c[0], ey = y - c[1], ez = z - c[2];
  const h = ex * U[0] + ey * U[1] + ez * U[2];
  if (!(h > 0) || h >= V.chH1) return 0;
  const rx = ex - h * U[0], ry = ey - h * U[1], rz = ez - h * U[2];
  const rho = Math.sqrt(rx * rx + ry * ry + rz * rz);
  if (rho >= F.chR1) return 0;
  // depth below the annulus (tricuspid: below the saddle), as the leaflets
  let hs = h;
  if (j === 1) {
    const s = F.tvSaddle, qx = ex - s.o[0], qy = ey - s.o[1], qz = ez - s.o[2];
    const t = qx * s.w[0] + qy * s.w[1] + qz * s.w[2];
    const px = qx - t * s.w[0], py = qy - t * s.w[1], pz = qz - t * s.w[2];
    hs = s.rc - Math.sqrt(px * px + py * py + pz * pz);
  }
  if (hs <= 0) return 0;
  AVR[0] = rx; AVR[1] = ry; AVR[2] = rz;
  return F.avcMax * ss(0, V.z1, hs) * (1 - ss(V.chH0, V.chH1, h)) * (1 - ss(F.chR0, F.chR1, rho));
}

/** Heart component (all layers). Adds to out. */
function heart(D: Drive, x: number, y: number, z: number, out: Float64Array | number[]): void {
  const { L: l, SD: sd, TD: td } = F;
  let dx = 0, dy = 0, dz = 0;
  // frame of the LV axis
  const ax = x - P[A.apex][0], ay = y - P[A.apex][1], az = z - P[A.apex][2];
  const u = -(ax * l[0] + ay * l[1] + az * l[2]);
  const qx = x - P[A.lv][0], qy = y - P[A.lv][1], qz = z - P[A.lv][2];
  const qs = qx * sd[0] + qy * sd[1] + qz * sd[2];
  const qt = qx * td[0] + qy * td[1] + qz * td[2];
  const r = Math.sqrt(qs * qs + qt * qt);
  // every term vanishes outside the cylinder u ∈ [0, gA2], r < latR1 (the atria and valves lie inside)
  if (u <= 0 || u >= F.gA2 || r >= F.latR1) return;
  // ventricles: radial contraction towards the LV axis; the RV free wall towards the septum
  if (D.cv !== 0) {
    const pu = ss(F.vU0, F.vU1, u) * (1 - ss(F.vU2, F.vU3, u));
    const flv = F.lvF * (1 - ss(F.lvR0, F.lvR1, r));
    const side = ss(F.rvSide0, F.rvSide1, qs / Math.max(r, 1e-6));
    const frv = F.rvF * side * ss(F.rvIn0, F.rvIn1, r) * (1 - ss(F.rvOut0, F.rvOut1, r));
    const k = -D.cv * pu * (flv + frv);
    dx += k * (qs * sd[0] + qt * td[0]); dy += k * (qs * sd[1] + qt * td[1]); dz += k * (qs * sd[2] + qt * td[2]);
  }
  // AV plane descends towards the apex; the atria stretch
  if (D.bd !== 0) {
    const g = ss(0, F.gU1, u) - 0.75 * ss(F.gA0, F.gA1, u) - 0.25 * ss(F.gA1, F.gA2, u);
    const k = D.bd * F.bd * g * (1 - ss(F.latR0, F.latR1, r));
    dx += k * l[0]; dy += k * l[1]; dz += k * l[2];
  }
  // atria contract towards their centres
  if (D.ca !== 0) {
    for (let j = 0; j < 2; j++) {
      const c = P[j === 0 ? A.ra : A.la], ex = j === 0 ? F.raAx : F.laAx, R = j === 0 ? F.raR : F.laR;
      const ex0 = x - c[0], ey0 = y - c[1], ez0 = z - c[2];
      const a0 = (ex0 * ex[0][0] + ey0 * ex[0][1] + ez0 * ex[0][2]) / R[0];
      const a1 = (ex0 * ex[1][0] + ey0 * ex[1][1] + ez0 * ex[1][2]) / R[1];
      const a2 = (ex0 * ex[2][0] + ey0 * ex[2][1] + ez0 * ex[2][2]) / R[2];
      const rho = Math.sqrt(a0 * a0 + a1 * a1 + a2 * a2);
      const k = -D.ca * F.atF * (1 - ss(F.atK0, F.atK1, rho));
      dx += k * ex0; dy += k * ey0; dz += k * ez0;
    }
  }
  // mitral / tricuspid closure: the chordae and the papillary tips by the free edges follow the leaflets in part
  if (D.avc !== 0) {
    for (let j = 0; j < 2; j++) {
      const k = -D.avc * avClosure(j, x, y, z, false);
      if (k !== 0) { dx += k * AVR[0]; dy += k * AVR[1]; dz += k * AVR[2]; }
    }
  }
  // the sternocostal surface slides along the back of the sternum instead of pushing into it
  const n = F.chestN, c = P[A.chest];
  const delta = (c[0] - x) * n[0] + (c[1] - y) * n[1] + (c[2] - z) * n[2];
  const dn = dx * n[0] + dy * n[1] + dz * n[2];
  if (dn > 0) {
    const k = dn * (1 - ss(0, F.chestK1, delta));
    dx -= k * n[0]; dy -= k * n[1]; dz -= k * n[2];
  }
  const f = ss(F.chestF0, F.chestF1, delta);
  out[0] += dx * f; out[1] += dy * f; out[2] += dz * f;
}

/** Breathing component (all layers). Adds to out. */
function breathing(D: Drive, x: number, y: number, z: number, out: Float64Array | number[]): void {
  const b = P[A.breath];
  const bx = x - b[0], by = y - b[1], bz = z - b[2];
  const ax = Math.abs(bx);
  // descent: lungs, heart, diaphragm and upper abdomen (not the spine, ribs or sternum)
  const v = ss(F.brVTop, F.brVDome, by) * ss(F.brVLow0, F.brVLow1, by);
  const rh = Math.sqrt((bx / F.brAx) * (bx / F.brAx) + (bz / F.brAz) * (bz / F.brAz));
  const sp = Math.sqrt(bx * bx + (bz - F.brSpineZ) * (bz - F.brSpineZ));
  const hw = (1 - ss(F.brH0, F.brH1, rh)) * ss(F.brSp0, F.brSp1, sp);
  out[1] -= D.br * F.brD * v * hw;
  // anterior chest (pump handle) and abdominal wall
  const Y = F.brChY, Ab = F.brAbY;
  const ez = F.brChest * ss(Y[0], Y[1], by) * ss(Y[2], Y[3], by) + F.brAbd * ss(Ab[0], Ab[1], by) * ss(Ab[2], Ab[3], by);
  const zf = (bz - F.brZ0) * ss(F.brZf0, F.brZf1, bz) * (1 - ss(F.brZc0, F.brZc1, bz));
  out[2] += D.br * ez * zf * (1 - ss(F.brWz0, F.brWz1, ax));
  // lower ribs (bucket handle)
  const LY = F.brLatY;
  const ex = F.brLat * ss(LY[0], LY[1], by) * ss(LY[2], LY[3], by);
  out[0] += D.br * ex * bx * (1 - ss(F.brWl0, F.brWl1, ax)) * (1 - ss(F.brZc0, F.brZc1, bz)) * (1 - ss(F.brZb0, F.brZb1, bz));
}

/** Arterial pulse (all layers). Adds to out. */
function arteries(D: Drive, x: number, y: number, z: number, out: Float64Array | number[]): void {
  for (let j = 0; j < 2; j++) {
    const R = j === 0 ? F.aoR : F.ptR;
    const ln = j === 0 ? line(A.aorta, F.aoN, ZERO_CUM_AO, null, x, y, z) : line(A.pt, F.ptN, ZERO_CUM_PT, null, x, y, z);
    const k = D.ao * F.aoF * (1 - ss(F.aoK0, F.aoK1, ln[4] / R));
    out[0] += k * ln[1]; out[1] += k * ln[2]; out[2] += k * ln[3];
  }
}
const ZERO_CUM_AO = new Array(F.aoN).fill(0);
const ZERO_CUM_PT = new Array(F.ptN).fill(0);

/** Oesophageal peristalsis (all layers). Adds to out. */
function esophagus(D: Drive, x: number, y: number, z: number, out: Float64Array | number[]): void {
  const ln = line(A.eso, F.esoN, F.esoCum, null, x, y, z);
  const t = (ln[0] - D.ew) / F.esoSigma;
  const k = -D.ea * Math.exp(-t * t) * (1 - ss(F.esoK0, F.esoK1, ln[4] / F.esoR));
  out[0] += k * ln[1]; out[1] += k * ln[2]; out[2] += k * ln[3];
}

/** Antral peristalsis (all layers). Adds to out. */
function stomach(D: Drive, x: number, y: number, z: number, out: Float64Array | number[]): void {
  const ln = line(A.sto, F.stoN, F.stoCum, F.stoR, x, y, z);
  const t = (ln[0] - D.sw) / F.stoSigma;
  const amp = D.sa * (F.stoA0 + F.stoA1 * (ln[0] / STO_LEN));
  const k = -amp * Math.exp(-t * t) * (1 - ss(F.stoK0, F.stoK1, ln[4] / ln[5]));
  out[0] += k * ln[1]; out[1] += k * ln[2]; out[2] += k * ln[3];
}

/** Semilunar cusps swing open about their annulus (glass layer only). Adds to out. */
function semilunar(D: Drive, x: number, y: number, z: number, out: Float64Array | number[]): void {
  for (let j = 0; j < 2; j++) {
    const c = P[j === 0 ? A.av : A.pv], [U, e1, e2] = j === 0 ? F.avF : F.pvF, R = j === 0 ? F.avR : F.pvR;
    const ex0 = x - c[0], ey0 = y - c[1], ez0 = z - c[2];
    const h = ex0 * U[0] + ey0 * U[1] + ez0 * U[2];
    const rx = ex0 - h * U[0], ry = ey0 - h * U[1], rz = ez0 - h * U[2];
    const rho = Math.sqrt(rx * rx + ry * ry + rz * rz);
    const w = (1 - ss(R, R * 1.18, rho)) * ss(-0.004, -0.0025, h) * (1 - ss(R * F.slTop0, R * F.slTop1, h));
    if (!(w > 0)) continue;
    const inv = 1 / Math.max(rho, 1e-5);
    const nx = rx * inv, ny = ry * inv, nz = rz * inv;
    // the target angle: the middle of each cusp lies back in its sinus, by the commissures (azimuth 0,
    // 120°, 240° from e1) the cusp edges and the coaptation lines go up along the wall. (Every part of
    // the cusp turns with it: holding the part near the wall by the commissures while the inner part
    // turned folded the cusp over itself there.)
    const az = Math.atan2(nx * e2[0] + ny * e2[1] + nz * e2[2], nx * e1[0] + ny * e1[1] + nz * e1[2]);
    const sm = Math.abs(Math.sin(1.5 * az));
    // turn (ρ − R, h) about the hinge towards the wall line (polar angle, branch cut straight down
    // from the hinge: never on a cusp)
    const q0 = rho - R - F.slHinge[0], q1 = h - F.slHinge[1];
    let be = Math.atan2(q1, q0);
    if (be < -Math.PI / 2) be += 2 * Math.PI;
    const ql = Math.sqrt(q0 * q0 + q1 * q1);
    const b2 = be + D.so * (1 - F.slKeep) * (F.slOpenC + (F.slOpen[j] - F.slOpenC) * sm - be);
    const d0 = ql * Math.cos(b2) - q0, d1 = ql * Math.sin(b2) - q1;
    out[0] += w * (d0 * nx + d1 * U[0]); out[1] += w * (d0 * ny + d1 * U[1]); out[2] += w * (d0 * nz + d1 * U[2]);
  }
}

/** Valves (glass layer only, in rest space): the AV leaflets close, the semilunar cusps open. Adds to out. */
function valves(D: Drive, x: number, y: number, z: number, out: Float64Array | number[]): void {
  if (D.so !== 0) semilunar(D, x, y, z, out);
  if (D.avc !== 0) {
    for (let j = 0; j < 2; j++) {
      const k = -D.avc * avClosure(j, x, y, z, true);
      if (k !== 0) { out[0] += k * AVR[0]; out[1] += k * AVR[1]; out[2] += k * AVR[2]; }
    }
  }
}

/** Every layer's displacement at (x, y, z) (adds nothing outside the supports). Writes out. */
function layers(D: Drive, x: number, y: number, z: number, out: Float64Array | number[]): void {
  out[0] = 0; out[1] = 0; out[2] = 0;
  if (!inBox(SUPPORT_ALL, x, y, z)) return;
  const S = SUPPORT;
  if (inBox(S.heart, x, y, z)) heart(D, x, y, z, out);
  if (D.br !== 0 && inBox(S.breath, x, y, z)) breathing(D, x, y, z, out);
  if (D.ao !== 0 && inBox(S.arteries, x, y, z)) arteries(D, x, y, z, out);
  if (D.ea !== 0 && inBox(S.eso, x, y, z)) esophagus(D, x, y, z, out);
  if (D.sa !== 0 && inBox(S.stomach, x, y, z)) stomach(D, x, y, z, out);
}

const VG = new Float64Array(3);

/**
 * d(p) at a rest-space point (m). `glass`: the glass layer — the valve leaflets / cusps first move in
 * rest space (valves(): v, relative to the rest walls they hang in), then with every layer at the moved
 * point: d = v + d_all(p + v). (Added at p instead, the cusps laid back against the REST sinus wall
 * went through the wall the ventricular contraction had moved in by up to 4 mm; composed, a cusp point
 * is inside the drawn lumen exactly when p + v is inside the rest lumen.) Writes and returns `out`.
 */
export function displace(D: Drive, x: number, y: number, z: number, out: Float64Array | number[], glass = false): Float64Array | number[] {
  if (REST_MAP) return mapped(D, x, y, z, out, glass ? 1 : 0);
  return displaceP(D, x, y, z, out, glass);
}

const U0 = new Float64Array(3), G0 = new Float64Array(9);

/**
 * The scan space (restTable.ts): the field at the rest point M̃(y) = y + ũ(y), pushed forward to S. kind: 0
 * every layer, 1 glass, 2 the chordae.
 */
function mapped(D: Drive, x: number, y: number, z: number, out: Float64Array | number[], kind: 0 | 1 | 2): Float64Array | number[] {
  out[0] = 0; out[1] = 0; out[2] = 0;
  const T = restTable()!;
  if (!(D.m > 0) || !onTable(T, x, y, z)) return out;
  tableU(T, x, y, z, U0, G0);
  const px = x + U0[0], py = y + U0[1], pz = z + U0[2];
  if (kind === 2) displaceChordaeP(D, px, py, pz, out);
  else displaceP(D, px, py, pz, out, kind === 1);
  pushForward(T, x, y, z, U0, G0, out);
  return out;
}

/** displace() at a point of P. */
function displaceP(D: Drive, x: number, y: number, z: number, out: Float64Array | number[], glass: boolean): Float64Array | number[] {
  out[0] = 0; out[1] = 0; out[2] = 0;
  if (!(D.m > 0) || !inBox(SUPPORT_ALL, x, y, z)) return out;
  if (glass && (D.so !== 0 || D.avc !== 0) && inBox(SUPPORT.valves, x, y, z)) {
    VG[0] = 0; VG[1] = 0; VG[2] = 0;
    valves(D, x, y, z, VG);
    const vx = VG[0], vy = VG[1], vz = VG[2];
    layers(D, x + vx, y + vy, z + vz, out);
    out[0] += vx; out[1] += vy; out[2] += vz;
    return out;
  }
  layers(D, x, y, z, out);
  return out;
}

/**
 * d(p) of the chordae tendineae (rest space; the shader applies it to the tendon vertices of the solid
 * layer — tissue `tendon`, in the heart only the chordae): they first close towards the valve axis with
 * the leaflets they hold (chordClosure; at their insertions exactly as the leaflet edge, fading out
 * towards the papillary muscles), then move with every layer at the moved point — as the glass leaflets
 * (displace): w + d_all(p + w). The space field (displace, the queries, every other vertex) is not
 * changed by it: a closure that strong for every layer would squeeze the whole orifice and drag the
 * inflow walls the leaflets hang next to. Writes and returns `out`.
 */
export function displaceChordae(D: Drive, x: number, y: number, z: number, out: Float64Array | number[]): Float64Array | number[] {
  if (REST_MAP) return mapped(D, x, y, z, out, 2);
  return displaceChordaeP(D, x, y, z, out);
}

/** displaceChordae() at a point of P. */
function displaceChordaeP(D: Drive, x: number, y: number, z: number, out: Float64Array | number[]): Float64Array | number[] {
  out[0] = 0; out[1] = 0; out[2] = 0;
  if (!(D.m > 0) || !inBox(SUPPORT_ALL, x, y, z)) return out;
  if (D.avc !== 0 && inBox(SUPPORT.valves, x, y, z)) {
    let vx = 0, vy = 0, vz = 0;
    for (let j = 0; j < 2; j++) {
      const k = -D.avc * chordClosure(j, x, y, z);
      if (k !== 0) { vx += k * AVR[0]; vy += k * AVR[1]; vz += k * AVR[2]; }
    }
    layers(D, x + vx, y + vy, z + vz, out);
    out[0] += vx; out[1] += vy; out[2] += vz;
    return out;
  }
  layers(D, x, y, z, out);
  return out;
}

/** Box (rest space) outside which the chordae move as every layer (chordClosure is 0), within SUPPORT.valves. */
export const CHORDAE_BOX: Box = (() => {
  const ch = (c: V3, V: { U: V3; chH1: number }) => boxOf([c, add(c, mul(V.U, V.chH1))], F.chR1);
  const b = boxJoin(ch(MV, F.mv), ch(TV, F.tv)), s = SUPPORT.valves;
  return [Math.max(b[0], s[0]), Math.max(b[1], s[1]), Math.max(b[2], s[2]), Math.min(b[3], s[3]), Math.min(b[4], s[4]), Math.min(b[5], s[5])];
})();

/**
 * Upper bound of |displaceChordae − displace| (m) anywhere in CHORDAE_BOX through the cycle at full
 * amplitude (measured on a 0.5 mm grid: 20.4 mm, rounded up ≥ 20 %; tests/physio-valves.test.ts). Within
 * maxDisplacementIn, which counts BOUND.valves for every layer there.
 */
export const BOUND_CHORDAE = 0.025;

// ───────────────────────────── inverse map, local distortion ─────────────────────────────

const T0 = new Float64Array(3), T1 = new Float64Array(3);

/**
 * Jacobian of d at (x,y,z) by central differences (row-major into J[0..8]: J[3i + j] = ∂d_i/∂x_j).
 */
export function jacobian(D: Drive, x: number, y: number, z: number, J: Float64Array, h = 2e-5): Float64Array {
  for (let j = 0; j < 3; j++) {
    displace(D, j === 0 ? x + h : x, j === 1 ? y + h : y, j === 2 ? z + h : z, T0);
    displace(D, j === 0 ? x - h : x, j === 1 ? y - h : y, j === 2 ? z - h : z, T1);
    for (let i = 0; i < 3; i++) J[3 * i + j] = (T0[i] - T1[i]) / (2 * h);
  }
  return J;
}

/** Smallest singular value of I + J (J row-major 3×3): how much the map p → p + d(p) can shrink lengths. */
export function sigmaMin(J: Float64Array): number {
  const a = [1 + J[0], J[1], J[2], J[3], 1 + J[4], J[5], J[6], J[7], 1 + J[8]];
  // M = Fᵀ F (symmetric positive semi-definite); smallest eigenvalue by the trigonometric method
  const m00 = a[0] * a[0] + a[3] * a[3] + a[6] * a[6];
  const m11 = a[1] * a[1] + a[4] * a[4] + a[7] * a[7];
  const m22 = a[2] * a[2] + a[5] * a[5] + a[8] * a[8];
  const m01 = a[0] * a[1] + a[3] * a[4] + a[6] * a[7];
  const m02 = a[0] * a[2] + a[3] * a[5] + a[6] * a[8];
  const m12 = a[1] * a[2] + a[4] * a[5] + a[7] * a[8];
  const p1 = m01 * m01 + m02 * m02 + m12 * m12;
  const q = (m00 + m11 + m22) / 3;
  if (p1 < 1e-30) return Math.sqrt(Math.max(0, Math.min(m00, m11, m22)));
  const p2 = (m00 - q) ** 2 + (m11 - q) ** 2 + (m22 - q) ** 2 + 2 * p1;
  const p = Math.sqrt(p2 / 6);
  const b00 = (m00 - q) / p, b11 = (m11 - q) / p, b22 = (m22 - q) / p, b01 = m01 / p, b02 = m02 / p, b12 = m12 / p;
  const det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
  const r = Math.max(-1, Math.min(1, det / 2));
  const phi = Math.acos(r) / 3;
  const lmin = q + 2 * p * Math.cos(phi + (2 * Math.PI) / 3);
  return Math.sqrt(Math.max(0, lmin));
}

/** Solve (I + J) x = b in place (Cramer). False if singular. */
function solveIJ(J: Float64Array, b: Float64Array): boolean {
  const a0 = 1 + J[0], a1 = J[1], a2 = J[2], a3 = J[3], a4 = 1 + J[4], a5 = J[5], a6 = J[6], a7 = J[7], a8 = 1 + J[8];
  const c0 = a4 * a8 - a5 * a7, c1 = a5 * a6 - a3 * a8, c2 = a3 * a7 - a4 * a6;
  const det = a0 * c0 + a1 * c1 + a2 * c2;
  if (!(Math.abs(det) > 1e-12)) return false;
  const k = 1 / det, x = b[0], y = b[1], z = b[2];
  b[0] = (c0 * x + (a2 * a7 - a1 * a8) * y + (a1 * a5 - a2 * a4) * z) * k;
  b[1] = (c1 * x + (a0 * a8 - a2 * a6) * y + (a2 * a3 - a0 * a5) * z) * k;
  b[2] = (c2 * x + (a1 * a6 - a0 * a7) * y + (a0 * a4 - a1 * a3) * z) * k;
  return true;
}

/** Workspace of restPoint(): the Jacobian it used (at the solution) and its position. */
export interface InverseWork {
  J: Float64Array;
  /** Where J was taken (NaN: none yet) and the drive epoch it belongs to. */
  jx: number; jy: number; jz: number; epoch: number;
  /** Field evaluations of the last call (diagnostics). */
  evals: number;
}

export function inverseWork(): InverseWork {
  return { J: new Float64Array(9), jx: NaN, jy: NaN, jz: NaN, epoch: -1, evals: 0 };
}

const R = new Float64Array(3), DX = new Float64Array(3);

/**
 * Rest point X with X + d(X) = p (the inverse of the drawn deformation): X₀ = p − d(p), one
 * fixed-point refinement X₁ = p − d(X₀), then damped Newton steps with the Jacobian (re-used within
 * `reuse` metres and the same epoch) until the residual is below `tol`. Writes out[0..2]; returns the
 * final residual (m).
 */
export function restPoint(D: Drive, x: number, y: number, z: number, out: Float64Array | number[], W: InverseWork, epoch: number, tol = 1e-11, reuse = 0.001): number {
  W.evals = 0;
  out[0] = x; out[1] = y; out[2] = z;
  // (scan space: the table's box, where anything moves, and the push-forward's bound)
  const T = restTable();
  const B = T ? T.box : SUPPORT_ALL;
  if (!(D.m > 0) || !inBox(B, x, y, z)) {
    // outside every support at p: X = p unless a support reaches p from up to MAX_DISPLACEMENT away
    if (!(D.m > 0)) return 0;
    const M = T ? MAX_DISPLACEMENT * T.k : MAX_DISPLACEMENT;
    if (x < B[0] - M || y < B[1] - M || z < B[2] - M || x > B[3] + M || y > B[4] + M || z > B[5] + M) return 0;
  }
  displace(D, x, y, z, R); W.evals++;
  let X0 = x - R[0], X1 = y - R[1], X2 = z - R[2];
  displace(D, X0, X1, X2, R); W.evals++;
  X0 = x - R[0]; X1 = y - R[1]; X2 = z - R[2];
  let res = Infinity;
  // (damped: a step that does not lower the residual is halved — the full step overshoots where the
  // AV closure bends the map strongly, and plain Newton then cycles between two points)
  let base = Infinity, b0 = 0, b1 = 0, b2 = 0, s0 = 0, s1 = 0, s2 = 0, halved = 0;
  for (let it = 0; it < 12; it++) {
    displace(D, X0, X1, X2, R); W.evals++;
    DX[0] = X0 + R[0] - x; DX[1] = X1 + R[1] - y; DX[2] = X2 + R[2] - z;
    const r = Math.hypot(DX[0], DX[1], DX[2]);
    if (r < res) { res = r; out[0] = X0; out[1] = X1; out[2] = X2; }
    if (r <= tol) break;
    if (r >= base && halved < 5) {
      halved++; s0 *= 0.5; s1 *= 0.5; s2 *= 0.5;
      X0 = b0 - s0; X1 = b1 - s1; X2 = b2 - s2;
      W.jx = NaN; // (and a fresh Jacobian at the next point)
      continue;
    }
    // a re-used Jacobian that no longer cuts the residual tenfold is refreshed
    const slow = r > 0.1 * base;
    halved = 0; base = r; b0 = X0; b1 = X1; b2 = X2;
    if (slow || !(W.epoch === epoch && Math.abs(W.jx - X0) < reuse && Math.abs(W.jy - X1) < reuse && Math.abs(W.jz - X2) < reuse)) {
      jacobian(D, X0, X1, X2, W.J); W.evals += 6;
      W.jx = X0; W.jy = X1; W.jz = X2; W.epoch = epoch;
    }
    if (!solveIJ(W.J, DX)) break;
    // (at most 3 mm per step: where the map compresses strongly the linear step shoots far off)
    const sl = Math.hypot(DX[0], DX[1], DX[2]), sk = sl > 0.003 ? 0.003 / sl : 1;
    s0 = DX[0] * sk; s1 = DX[1] * sk; s2 = DX[2] * sk;
    X0 -= s0; X1 -= s1; X2 -= s2;
  }
  return res;
}
