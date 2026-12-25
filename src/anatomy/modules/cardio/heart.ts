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
import { add, sub, mul, norm, dot, cross, len, lerp, catmullRom, catmullRomRadii } from '../../../sdf/math';
import { VESSELS } from '../../landmarks';
import { ell, perp, basis, rot, vesselSamples, vesselNode, forkArms, type Vessel } from './geom';
import { field, type Field } from './sdfq';

// ───────────────────────────── pose ─────────────────────────────
/**
 * Pose of the heart in the chest. The chambers, valves, septa and their relations are authored in
 * an older frame in which the long axis (base → apex) dipped 39° below the horizontal; the posterior
 * AV groove and the floor of the left atrium then hung 2–3 cm above the central tendon. In vivo the
 * long axis runs from the base (posterior, superior, right) to the apex (anterior, inferior, left)
 * ≈ 45–50° to the sagittal plane and only ≈ 25–30° below the horizontal, so the diaphragmatic surface
 * (LV ⅔, RV ⅓) lies on the central tendon from the apex back to the coronary sinus, and the left
 * atrium, the most posterior chamber, sits right in front of the oesophagus.
 * hp() maps authored points into the body, hd() authored directions: the heart is turned base-down by
 * TILT about the horizontal axis perpendicular to its long axis, about PIVOT (behind the left atrium,
 * so it does not move back into the oesophagus), and lowered by SHIFT onto the tendon.
 */
const POSE = {
  tilt: (12 * Math.PI) / 180,
  pivot: [0.0150, 1.2400, 0.0000] as V3,
  shift: [0, -0.0130, 0.0020] as V3,
};
/**
 * Authored (pre-pose) landmarks: aortic root and ascending aorta, pulmonary valve, apex, RV. The posed
 * aortic root (VESSELS.aorta[0]) and pulmonary trunk (VESSELS.pulmonaryTrunk) are in landmarks.ts.
 */
const A_AO: V3[] = [[0.004, 1.272, 0.046], [-0.006, 1.305, 0.050]];
const A_PV: V3 = [0.0285, 1.2760, 0.0675];
const A_APEX: V3 = [0.075, 1.205, 0.080];
const A_RV: V3 = [0.018, 1.235, 0.072];
const A_MV_FRAME: V3 = [0.0315, 1.2625, 0.0255];
const A_AVn: V3 = norm(sub(A_AO[1], A_AO[0]));
const A_AV: V3 = add(A_AO[0], mul(A_AVn, -0.009));
const A_L: V3 = norm(sub(A_APEX, lerp(A_AV, A_MV_FRAME, 0.5)));
/** Tilt axis: horizontal, perpendicular to the horizontal projection of the authored long axis. */
const TILT_K: V3 = norm(cross(norm([A_L[0], 0, A_L[2]]), [0, 1, 0]));
/** Authored direction → body. */
export const hd = (v: V3): V3 => rot(v, TILT_K, POSE.tilt);
/** Authored point → body. */
export const hp = (p: V3): V3 => add(add(hd(sub(p, POSE.pivot)), POSE.pivot), POSE.shift);

// ───────────────────────────── key points ─────────────────────────────
const AO = VESSELS.aorta;
/**
 * Aortic valve: annulus centre and axis (9 mm below VESSELS.aorta[0]). The axis is turned with the
 * heart, then tipped forward a little so the ascending aorta still runs up, forward and to the right.
 */
export const AV: V3 = hp(A_AV);
export const AVn: V3 = norm(add(hd(A_AVn), [0, 0, 0.10]));
/**
 * Pulmonary valve and trunk (VESSELS.pulmonaryTrunk; kept ≥ 3 mm behind the sternum): ≈ 6 cm up,
 * back and to the left, bifurcating in the concavity of the aortic arch (its wall ≈ 1.5 cm below the
 * underside of the arch; the left pulmonary artery is tied to the arch by the ≈ 1 cm ligamentum arteriosum).
 */
export const PV: V3 = hp(A_PV);
export const PT_PTS: V3[] = [PV, ...VESSELS.pulmonaryTrunk.slice(1)];
/**
 * Back surface of the sternum / costal cartilages (plane fitted ~12 mm behind the TORSO sternum line):
 * the sternocostal surface of the heart is flattened against it. Solid where dot(p, CHEST_N) < CHEST_O.
 * (In the body frame: it is not posed.)
 */
const CHEST_N: V3 = norm([0, 0.127, 1]);
const CHEST_O = (0.072 + 1.425 * 0.127 - 0.0125) / Math.hypot(0.127, 1);
const behindSternum = (inset: number, t = 'myocardium', l = 'cardio_rv') => S.plane(CHEST_N, CHEST_O - inset, { t, l });
export const PVn: V3 = norm(sub(PT_PTS[1], PV));
/**
 * Lumen radii of the trunk: a point 2–2.5 mm below the valve, then one per PT_PTS point. Below the
 * valve the trunk's lumen stays inside the smooth conus of the RV (r 10.5–10.6 mm), so the lining
 * changes at the level of the valve ring in one clean circle (with equal radii there the two linings
 * tied and the trunk's showed as a ragged violet ring on the conus).
 */
export const PT_RADII = [0.0098, 0.0108, 0.0112, 0.0113, 0.0112, 0.0110];
/**
 * Mitral and tricuspid annulus centres. The mitral annulus is tilted down and back: its posterior
 * (mural) leaflet hinges at the posterior AV groove, just above the inferobasal (diaphragmatic) wall
 * of the LV. MV_FRAME (the former annulus centre) only defines the ventricular frame (base → apex).
 */
const MV_FRAME: V3 = hp(A_MV_FRAME);
export const MV: V3 = hp([0.0300, 1.2515, 0.0195]);
export const TV: V3 = hp([-0.0085, 1.2385, 0.0545]);
export const APEX: V3 = hp(A_APEX);
const BASE: V3 = lerp(AV, MV_FRAME, 0.5);
export const L: V3 = norm(sub(APEX, BASE));
export const LVc: V3 = add(BASE, mul(L, 0.0435));
export const SD: V3 = norm(perp(sub(hp(A_RV), LVc), L));
export const TD: V3 = cross(L, SD);

/** Chamber centres (refined). */
export const RAc: V3 = hp([-0.0245, 1.2515, 0.0355]);
export const LAc: V3 = hp([0.0185, 1.2805, 0.0100]);
export const RVc: V3 = add(add(LVc, mul(SD, 0.0195)), mul(L, -0.004));

/** Mitral / tricuspid inflow directions (towards the respective apex). */
export const nMV: V3 = norm(add(mul(norm(sub(LVc, MV)), 0.5), mul(L, 0.5)));
export const nTV: V3 = norm(add(mul(norm(sub(RVc, TV)), 0.55), mul(L, 0.45)));
/**
 * The tricuspid annulus is an egg-shaped oval, not a circle: the circle of 12.5 mm round TV blended
 * (smooth union, k 4 mm) with a circle of 9.5 mm whose centre lies 8 mm from TV towards azimuth 250°
 * (azimuths about nTV from the direction to the RV centre, as for the commissures in buildHeart: the
 * posterior, diaphragmatic part of the annulus, where the inlet of the RV has room; towards the
 * sternum, the acute margin and the septum the annulus stays at 12.5 mm, under the right AV groove).
 * So the annulus is a 30 × 25 mm oval, 86 mm round (≈ 37 × 30 mm and 105 mm at life size; the mitral
 * annulus is 24.4 mm round). The inflow funnel, the annulus ring and the leaflets (avValve's `lobe`)
 * follow it; the leaflets narrow to a round free edge (10 mm), so the open orifice stays round. (A lobe
 * of 10 mm reaching 18.5 mm out at 240° thinned the inferior wall of the right AV junction to 1.1 mm;
 * now it keeps ≥ 3 mm there.)
 */
export const TV_LOBE = { v: rot(norm(perp(sub(RVc, TV), nTV)), nTV, (250 * Math.PI) / 180), d: 0.0080, r: 0.0095, k: 0.004 };
/**
 * …and a mild saddle: the plane of the annulus is bent into a cylinder of radius 45 mm round an axis
 * along azimuth 28° (the anteroseptal commissure) 45 mm on the ventricular side, so the annulus is
 * highest (towards the atrium) at the anteroseptal commissure and opposite it (posterolateral) and dips
 * towards the ventricle half-way between (anterolateral and posteroseptal): 1.7 mm at 12.5 mm from that
 * axis (≈ 2 mm at life size). The annulus ring and the base of the leaflets follow it.
 */
export const TV_SADDLE = { w: rot(norm(perp(sub(RVc, TV), nTV)), nTV, (28 * Math.PI) / 180), rc: 0.045 };
/** Region within `r` of the saddle's cylinder axis (A + n·rc, along w): solid on the ventricular side. */
const saddleCyl = (A: V3, n: V3, sd: typeof TV_SADDLE, r: number): SdfNode => {
  const c = add(A, mul(norm(n), sd.rc));
  return S.cylinder(add(c, mul(sd.w, -0.06)), add(c, mul(sd.w, 0.06)), r);
};

export const RA_AX: [V3, V3, V3] = basis(hd(norm([0.07, -1, -0.22])), hd([1, 0, 0]));
const LA_AX: [V3, V3, V3] = basis(hd(norm([1, 0.12, -0.08])), hd([0, 1, 0]));
const LA_R: V3 = [0.0255, 0.0125, 0.0135];

/**
 * Diaphragmatic surface (body frame, not posed: flat on the tendon). The heart rests on the central
 * tendon (LUNGS.centralTendonY): the inferior walls of both ventricles lie on it from the apex back to
 * the posterior AV groove, under the left atrium; the floor of the LA reaches down to that groove
 * (coronary sinus) and the right atrium hangs down to the caval opening just above the tendon.
 *  - LV_INF: inferobasal part of the LV cavity (outer surface ≈ 9.5 mm beyond it),
 *  - RV_INF: inferior (diaphragmatic) recess of the RV inflow, right of the posterior interventricular groove,
 *  - LA_FLOOR: lower part of the LA behind and below the mitral annulus (oblique sinus behind) — of its
 *    outer shape only: the cavity ends at the body of the atrium and opens into the mitral funnel,
 *  - RA_LOW: lower RA (sinus venarum) receiving the IVC and the coronary sinus.
 */
export const LV_INF = { c: hp([0.0340, 1.2315, 0.0270]), r: [0.0270, 0.0145, 0.0170] as V3 };
export const RV_INF = { c: hp([0.0020, 1.2255, 0.0520]), r: [0.0150, 0.0140, 0.0215] as V3 };
export const LA_FLOOR = { c: hp([0.0185, 1.2445, 0.0055]), r: [0.0220, 0.0170, 0.0112] as V3 };
export const RA_LOW = { c: add(add(RAc, mul(RA_AX[0], 0.0160)), hd([0.0040, 0, -0.0060])), r: [0.0200, 0.0175, 0.0145] as V3 };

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
  /**
   * Extra lumen nodes of the small coronary arteries (system 'arteries_small'): fillets where a branch
   * leaves a flown vessel (the branch blended into a short copy of its parent).
   */
  coronaryFillets: SdfNode[];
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
/** Lining of the right atrium and ventricle: venous blood (darker, towards the colour of the veins). */
const ENV = 'endocardium_venous';

/**
 * Three-cusp semilunar valve (closed). Returns the cusp centre directions and a builder of the cusp
 * membranes for the lumen of the root they hang in. Each cusp is a pocket open towards the vessel: the
 * lower part of an ellipsoidal bowl (a 1 mm shell) whose deepest point lies on the wall below the middle
 * of the cusp (the nadir, at the level of the annulus) and whose rim reaches the wall at the two
 * commissures, 0.62 R higher. The bowl runs on 0.6 mm into the root wall all round, so the cusp's
 * attachment is the clean intersection of the bowl with the wall: a smooth crescent (U-shaped) line from
 * one commissure down to the nadir and up to the next, with the sinus bulging out behind it. The bowls
 * are fitted to the root they hang in: the wall radius at each commissure (at the commissural height) is
 * measured, and each bowl's ellipsoid passes through the two wall points of its commissures, its centre
 * 3 mm above them. So the bowl meets the wall at the commissures at a steep angle and its rim closes in
 * a point there, flush with the wall. (With the centre at the commissural height the bowl's equator ran
 * tangentially along the wall, and with the free-edge cone rising on beyond R the cusp tops rose past
 * the commissures in pointed fins standing off the wall.) Nothing of a cusp rises above the commissures
 * (+0.2 mm). Along the planes through the axis and the commissures the bowls of neighbouring cusps meet
 * in coincident sheets (the coaptation surfaces, with the lunulae) under the free edges; the three bowls
 * are blended (k 0.3 mm), so the valleys between them are rounded but still read as three lines.
 * Three rounded cords (1.2 mm) rise straight from the centre of the valve (0.40 R above the nadirs) to
 * the commissures on the wall and blend smoothly (1 mm) into one central nodule (r 1 mm, the nodules of
 * Arantius of the three cusps meeting in the middle) — one smooth knot, not a cluster of balls (with
 * r 0.8 mm and k 0.5 mm the junction was a crumpled, faceted cluster at medium quality); cords and
 * nodule are blended into the cusp sheets (k 0.4 mm) in one membrane, and under the valve the three-way
 * valley where the bowls meet on the axis is filleted.
 * (The opening in physio/field.ts swings the cusps fully up to 0.42 R + 1 mm ≈ 0.52 R.) The closed
 * cusps meet without a gap: the flight paths pass through them (membranes do not collide, and the
 * shader dissolves a membrane within about one observer size of the camera).
 */
function semilunar(V: V3, u: V3, R: number, toward: V3, label: string): { dirs: V3[]; cusps: (lumen: SdfNode) => SdfNode[] } {
  const [U, e1] = basis(u, sub(toward, V));
  const dirs = [0, 1, 2].map((k) => rot(e1, U, Math.PI / 3 + (k * 2 * Math.PI) / 3));
  const hk = R * 0.62; // commissures above the nadirs
  const hc = R * 0.40; // free edges at the centre of the valve
  const zc = hk + 0.003; // bowl centres: 3 mm above the commissures
  const cusps = (lumen: SdfNode): SdfNode[] => {
    const wall = S.offset(lumen, 0.0006);
    // the free edges: the cone from the centre of the valve through the commissures, capped 0.2 mm
    // above the commissural height (cusps below both)
    const LC = 0.05;
    const aboveEdges = S.union(
      S.cone(add(V, mul(U, hc)), add(V, mul(U, hc + LC)), 0, LC * Math.sin(Math.atan2(R, hk - hc))),
      S.plane(mul(U, -1), -(dot(U, V) + hk + 0.0002)),
    );
    // the wall radius at each commissure (c_k = rot(e1, k·120°)) at the commissural height
    const fl = field(lumen);
    const Rw = [0, 1, 2].map((k) => {
      const t = fl.rayOut(add(V, mul(U, hk)), rot(e1, U, (k * 2 * Math.PI) / 3), 0.03, 0.0002);
      return t > 0 ? t : R;
    });
    const shells: SdfNode[] = [];
    const cords: SdfNode[] = [];
    let zAxis = 0; // height where the bowls cross the axis of the valve (mean of the three)
    for (let k = 0; k < 3; k++) {
      const ec = dirs[k];
      const c0 = rot(e1, U, (k * 2 * Math.PI) / 3);
      const c1 = rot(e1, U, ((k + 1) * 2 * Math.PI) / 3);
      const tang = norm(cross(U, ec));
      // sector between the two commissures c0 → c1 (counter-clockwise around U): n0 / n1 point out of it
      const n0 = norm(cross(c0, U));
      const n1 = norm(cross(U, c1));
      // bowl: ellipsoid centred R out along ec at zc, radii r1 (along ec) : r2 (across) = 1.386 : 1 and
      // zc (along U); r2 so that the rim passes through both commissures on the wall (rw from the
      // axis at the angle ±60° from ec, at the height hk)
      const rw = (Rw[k] + Rw[(k + 1) % 3]) / 2;
      const q = ((rw * 0.5 - R) / 1.386) ** 2 + ((rw * Math.sqrt(3)) / 2) ** 2;
      const r2 = Math.sqrt(q / (1 - ((zc - hk) / zc) ** 2)), r1 = 1.386 * r2;
      const bowl = S.inter(
        ell(add(add(V, mul(U, zc)), mul(ec, R)), [ec, tang, U], [r1, r2, zc]),
        S.plane(n0, dot(n0, V)), S.plane(n1, dot(n1, V)),
        S.plane(U, dot(U, V) + hk + 0.003),
      );
      shells.push(S.shell(bowl, 0.0005));
      zAxis += (zc - zc * Math.sqrt(Math.max(0, 1 - (R / r1) ** 2))) / 3;
      // free-edge cord from the centre of the valve to the commissure c0 on the wall
      cords.push(S.capsule(add(V, mul(U, hc - 0.0002)), add(add(V, mul(U, hk - 0.0002)), mul(c0, Rw[k] + 0.0003)), 0.0006));
    }
    // (the three bowls blended, k 0.3 mm: where two of them met in a plain union, the sharp valley
    // between them under each coaptation line rendered as a dashed line of white sparkles; with k 0.8 mm
    // the valleys filled up and the valve read as one blob without its three coaptation lines)
    const nodule = S.sphere(add(V, mul(U, hc - 0.0003)), 0.001);
    // underneath, where the three bowls meet on the axis, a flat lens (1.6 mm round, flush with their
    // lower faces) blended in (k 0.6 mm) rounds the three-way valley into one smooth dimple: seen from the
    // ventricle a few centimetres away, the sharp junction meshed into a crumpled cluster of white sparkles
    const fillet = ell(add(V, mul(U, zAxis + 0.0004)), [U, e1, norm(cross(U, e1))], [0.0009, 0.0016, 0.0016]);
    // (one membrane: the cords and the nodule blended into the cusp sheets, k 0.4 mm. As two separate
    // membranes their surfaces crossed inside each other at the centre of the valve, and the glass
    // rendered the crossings as a crumpled cluster of white sparkles round the nodule)
    return [
      S.tag(S.inter(S.smooth(0.0004,
        S.subtract(S.smooth(0.0006, S.smooth(0.0003, ...shells), fillet), aboveEdges),
        S.smooth(0.001, ...cords, nodule),
      ), wall), 'valve', label),
    ];
  };
  return { dirs, cusps };
}

/**
 * Atrioventricular valve leaflets: open funnel hanging from the annulus, cut into cusps. Each cusp is
 * the part of the funnel inside a sphere centred above the annulus on its side, fitted to that cusp's
 * own width (the cusps of a valve differ): its free edge hangs to `depth` × the cusp's share in the
 * middle and rises in a curve to 12 % of the depth at the commissures, where neighbouring cusps meet in
 * a V-shaped notch (deep, reaching almost to the annulus, so the cusps read as separate leaflets, not as
 * one funnel). Optional `scallops` split one cusp's edge into three rounded lobes separated by shallow
 * clefts (the posterior mitral leaflet).
 * Optional `slots` (the tricuspid): each cusp's sphere is confined to its own sector between the two
 * commissures and fitted so that its free edge hangs nearly level, rising only to `rise` × the cusp's
 * depth at the commissures; at each commissure a rounded U-shaped notch (a slot of half-width `w`, its
 * round top `z` below the annulus) separates the neighbouring cusps, and the leaflet corners beside it
 * are rounded (smooth subtraction, `k`). Optional `clefts` cut narrower, shallower rounded notches of
 * the same kind into the cusps (direction `dir`, half-width `w`, top `z`), so their free edges are
 * scalloped. So the cusps read as three scalloped curtains with commissures between them, while the
 * open orifice stays round (its outline is the level free edges with several small notches; deep
 * V-shaped notches made the funnel read as a triangle, shallow dips as a uniform sleeve, and three
 * notches alone, 3 mm wide and reaching half-way up, as a rounded triangle with corners at the
 * commissures).
 * The leaflet is a thin sheet (0.8 mm) with a rounded, thickened free edge (the rough zone where the
 * chordae insert, ≈ 1.1 mm), in the slightly opaque leaflet tissue (still a glass membrane: the flight
 * paths pass through it). `edge(dir)` is the attachment point of chordae on that edge.
 */
function avValve(
  A: V3, n: V3, Ra: number, depth: number, Rf: number, commissures: V3[], label: string,
  opts: {
    share?: (mid: V3) => number; scallops?: V3;
    slots?: { w: number; z: number; k: number; rise: number; clefts?: { dir: V3; w: number; z: number }[] };
    lobe?: { v: V3; d: number; r: number; k: number; h1: number }; saddle?: typeof TV_SADDLE;
  } = {},
): { node: SdfNode; edge: (dir: V3) => V3 } {
  const LF = 'cardio_leaflet';
  const U = norm(n);
  const tip = add(A, mul(U, depth));
  const lb = opts.lobe;
  // oval annulus (`lobe`): the funnel is the smooth union of the cone with a lobe — the lower half of an
  // ellipsoid whose equator is the lobe circle of the annulus (centre d from the axis towards v, radius
  // r) and which reaches h1 below it, above the free edges (S.cone is a round cone: with a large top
  // sphere its sides bulged far out of the line between the two radii). The leaflets hang from the
  // oval and narrow to a round free edge.
  const body = lb
    ? S.smooth(lb.k, S.cone(A, tip, Ra, Rf), ell(add(A, mul(lb.v, lb.d)), [lb.v, norm(cross(U, lb.v)), U], [lb.r, lb.r, lb.h1]))
    : S.cone(A, tip, Ra, Rf);
  // (saddle: the leaflets start 0.3 mm above the saddle's cylinder instead of the plane of the annulus)
  const funnel = S.inter(
    S.shell(body, 0.0004),
    opts.saddle ? saddleCyl(A, U, opts.saddle, opts.saddle.rc + 0.0003) : S.plane(mul(U, -1), -dot(U, A) - 0.0003),
    S.plane(U, dot(U, tip)),
  );
  const [, b1, b2] = basis(U, commissures[0] ?? perp([1, 0, 0], U));
  const az = (d: V3) => Math.atan2(dot(d, b2), dot(d, b1));
  const dirAt = (a: number): V3 => add(mul(b1, Math.cos(a)), mul(b2, Math.sin(a)));
  const cs = commissures.map(az).sort((a, b) => a - b);
  // radius of the funnel at depth z and azimuth a: the cone's, or (oval) where the ray from the axis
  // leaves the funnel's body (its own field, tabulated every 0.5° and z/48)
  const rCone = (z: number) => Ra + ((Rf - Ra) * z) / depth;
  let rz = (z: number, _a: number) => rCone(z);
  if (lb) {
    const fb = field(body), NZ = 48, NA = 720;
    const tab = new Float64Array((NZ + 1) * NA);
    for (let iz = 0; iz <= NZ; iz++) {
      const o = add(A, mul(U, (depth * iz) / NZ));
      for (let ia = 0; ia < NA; ia++) {
        const d = dirAt((ia / NA) * 2 * Math.PI);
        let lo = 0, hi = 0.03;
        for (let k = 0; k < 32; k++) { const m = (lo + hi) / 2; if (fb.d(add(o, mul(d, m))) <= 0) lo = m; else hi = m; }
        tab[iz * NA + ia] = lo;
      }
    }
    // (one lookup closure per valve, not per call: under tsx every named closure costs a defineProperty)
    const at = (j: number, i: number) => tab[j * NA + i];
    rz = (z: number, a: number) => {
      const fz = Math.min(NZ, Math.max(0, (z / depth) * NZ)), iz = Math.min(NZ - 1, Math.floor(fz)), tz = fz - iz;
      const fa = ((((a / (2 * Math.PI)) % 1) + 1) % 1) * NA, ia = Math.floor(fa) % NA, ta = fa - Math.floor(fa), ib = (ia + 1) % NA;
      return (at(iz, ia) * (1 - ta) + at(iz, ib) * ta) * (1 - tz) + (at(iz + 1, ia) * (1 - ta) + at(iz + 1, ib) * ta) * tz;
    };
  }
  // sphere (centre A − U·h + m·e, radius² rho2) through the free edge: z_edge(θ) at θ from its middle m
  const d2 = (h: number, e: number, m: number, th: number, z: number) => {
    const r = rz(z, m + th);
    return (z + h) ** 2 + r * r + e * e - 2 * r * e * Math.cos(th);
  };
  const zEdge = (h: number, e: number, rho2: number, m: number, th: number) => {
    if (d2(h, e, m, th, 0) > rho2) return 0;
    if (d2(h, e, m, th, depth) <= rho2) return depth;
    let lo = 0, hi = depth;
    for (let k = 0; k < 30; k++) { const z = (lo + hi) / 2; if (d2(h, e, m, th, z) <= rho2) lo = z; else hi = z; }
    return lo;
  };
  type Fit = { m: number; h: number; e: number; rho2: number };
  /** Sphere whose edge hangs to z0 in the middle (azimuth m) and passes (±θ, z) at the given angles. */
  const fit = (m: number, z0: number, pts: [number, number, number][]): Fit => {
    let best = { err: Infinity, m, h: 0, e: 0, rho2: 0 };
    for (let h = -0.01; h <= 0.03; h += 0.0005) {
      for (let e = 0; e <= 0.04; e += 0.0005) {
        const rho2 = d2(h, e, m, 0, z0);
        let err = 0;
        for (const [th, z, w] of pts) err += lb
          ? (w * (Math.abs(zEdge(h, e, rho2, m, th) - z) + Math.abs(zEdge(h, e, rho2, m, -th) - z))) / 2
          : w * Math.abs(zEdge(h, e, rho2, m, th) - z);
        if (err < best.err) best = { err, m, h, e, rho2 };
      }
    }
    return best;
  };
  const fits: Fit[] = [];
  const NOTCH = 0.12;
  const sl = opts.slots;
  const sectors: SdfNode[] = [];
  for (let i = 0; i < cs.length; i++) {
    const a0 = cs[i], a1 = i + 1 < cs.length ? cs[i + 1] : cs[0] + Math.PI * 2;
    const half = (a1 - a0) / 2, m = a0 + half;
    const z0 = depth * (opts.share?.(dirAt(m)) ?? 1);
    if (sl) {
      // a nearly level free edge: 0.97 of the depth half-way to the commissures, `rise` at them; the
      // sphere only within the cusp's own sector (two planes through the axis: solid on the cusp's side)
      fits.push(fit(m, z0, [[half, sl.rise * z0, 1], [half / 2, 0.97 * z0, 0.5]]));
      const nA = cross(dirAt(a0), U), nB = cross(U, dirAt(a1));
      sectors.push(S.inter(S.plane(nA, dot(nA, A)), S.plane(nB, dot(nB, A))));
      continue;
    }
    const scal = opts.scallops && Math.cos(az(opts.scallops) - m) > Math.cos(half);
    if (!scal) {
      fits.push(fit(m, z0, [[half, NOTCH * depth, 1], [half / 2, 0.85 * z0, 0.5]]));
      continue;
    }
    // three scallops: rounded lobes over the middle 0.2–0.8 of the cusp, shallow clefts between them,
    // a low base sphere keeps the deep notches at the commissures
    fits.push(fit(m, 0.55 * z0, [[half, NOTCH * depth, 1], [half / 2, 0.45 * z0, 0.5]]));
    const w = (half * 2) / 3;
    for (const k of [-1, 0, 1]) fits.push(fit(m + k * w * 0.95, z0, [[w / 2, 0.68 * z0, 1], [w, 0.2 * z0, 0.5]]));
  }
  const centre = (q: Fit) => add(sub(A, mul(U, q.h)), mul(dirAt(q.m), q.e));
  const spheres = fits.map((q) => S.sphere(centre(q), Math.sqrt(q.rho2)));
  let cusps: SdfNode | null = fits.length ? S.union(...spheres) : null;
  if (sl && fits.length) {
    // U-shaped commissural notches: at each commissure a slot (rounded box: radial × tangential × axial)
    // whose cross-section is a stadium of half-width w with its round top at depth z
    // (and the shallower, narrower scallop clefts within the cusps, the same way)
    const slot = (c: V3, w: number, z: number) => {
      const t = norm(cross(U, c)), hz = depth;
      return S.box(add(add(A, mul(U, z + hz)), mul(c, 0.014)), [0.012, w, hz], { m: [...c, ...t, ...U], round: w });
    };
    const slots = [...cs.map((a) => slot(dirAt(a), sl.w, sl.z)), ...(sl.clefts ?? []).map((q) => slot(norm(perp(q.dir, U)), q.w, q.z))];
    cusps = S.subtract(S.union(...spheres.map((s, i) => S.inter(s, sectors[i]))), S.union(...slots), sl.k);
  }
  const fK = sl && cusps ? field(cusps) : null;
  /** Funnel mid-surface point at azimuth a and depth z. */
  const surf = (a: number, z: number): V3 => add(add(A, mul(U, z)), mul(dirAt(a), rz(z, a)));
  /** Depth of the free edge at azimuth a (the lowest point of the cusps there). */
  const zAt = (a: number) => {
    if (!fits.length) return depth;
    if (fK) {
      if (fK.d(surf(a, 0)) > 0) return 0;
      if (fK.d(surf(a, depth)) <= 0) return depth;
      let lo = 0, hi = depth;
      for (let k = 0; k < 30; k++) { const m = (lo + hi) / 2; if (fK.d(surf(a, m)) <= 0) lo = m; else hi = m; }
      return lo;
    }
    let z = 0;
    for (const q of fits) z = Math.max(z, zEdge(q.h, q.e, q.rho2, q.m, Math.atan2(Math.sin(a - q.m), Math.cos(a - q.m))));
    return z;
  };
  // rounded free edge: a thin tube along the edge on the mid-surface of the sheet
  const rim: V3[] = [];
  if (fK) {
    // (traced every 0.25°, set 0.2 mm into the cusp along the edge's normal in the sheet, resampled every
    // 0.6 mm: the sides of the notches are steep in azimuth)
    const NA = 1440, raw: V3[] = [];
    for (let k = 0; k < NA; k++) {
      const a = (k / NA) * Math.PI * 2, p = surf(a, zAt(a));
      const nS = norm(perp(sub(p, add(A, mul(U, dot(sub(p, A), U)))), U));
      raw.push(sub(p, mul(norm(perp(fK.grad(p), nS)), 0.0002)));
    }
    raw.push(raw[0]);
    let acc = 0;
    rim.push(raw[0]);
    for (let k = 1; k < raw.length; k++) {
      acc += len(sub(raw[k], raw[k - 1]));
      if (acc >= 0.0006 || k === raw.length - 1) { rim.push(raw[k]); acc = 0; }
    }
  } else {
    for (let k = 0; k < 180; k++) {
      const a = (k / 180) * Math.PI * 2, z = zAt(a);
      rim.push(add(add(A, mul(U, z - 0.0002)), mul(dirAt(a), rz(z, a))));
    }
    rim.push(rim[0]);
  }
  const node = S.tag(S.union(cusps ? S.inter(funnel, cusps) : funnel, S.tube(rim, 0.00055)), LF, label);
  const edge = (dir: V3): V3 => {
    const a = az(dir), z = zAt(a);
    return add(add(A, mul(U, z - 0.0005)), mul(norm(perp(dir, U)), rz(z, a) + 0.0001));
  };
  return { node, edge };
}

/**
 * Annulus of an atrioventricular valve, as a volume carved out of the cavities round the orifice: a flat
 * ring from `up` on the atrial side of the annulus plane (A, normal n towards the ventricle) to `down`
 * on the ventricular side, from just inside the base of the leaflets (they hang from Ra, starting
 * 0.3 mm below the plane) out to Ra + `width`. Carved from the inflow funnel and the ventricle, it
 * makes the funnel narrow into the leaflets all round, and closes the recesses of the ventricle that
 * reach up beside the funnel above the base of the leaflets (they left a crescent slit between the
 * hinge of a leaflet and the wall, with a thin sharp-edged wall between the funnel and the recess).
 */
function annulus(A: V3, n: V3, Ra: number, o: { up: number; down: number; width: number; inset?: number; lobe?: typeof TV_LOBE; saddle?: typeof TV_SADDLE }): SdfNode {
  const U = norm(n);
  const R0 = 0.0015; // rounding of the outer edges (the cylinder grows by it along its axis)
  const a = add(A, mul(U, -o.up + R0)), b = add(A, mul(U, o.down - R0));
  // (the hole reaches 3 cm beyond the ring both ways: near its ends the distance bound of the
  // subtraction is the distance to its caps, which inside the orifice would understate the free space
  // round the flight paths and the observer)
  if (o.lobe) {
    // oval: the hole is the circle blended with the lobe circle (as the leaflets' base), the ring its
    // band `width` wide
    const lb = o.lobe, c = mul(lb.v, lb.d);
    const hole = S.smooth(lb.k,
      S.cylinder(add(a, mul(U, -0.030)), add(b, mul(U, 0.030)), Ra),
      S.cylinder(add(add(a, c), mul(U, -0.030)), add(add(b, c), mul(U, 0.030)), lb.r));
    // the ring between its atrial and ventricular faces: two planes, or (saddle) the plane on the atrial
    // side and the saddle's cylinder on the ventricular side, below the base of the leaflets (an atrial
    // face bent with the saddle sank towards the ventricle at the sides, and recesses of the ventricle
    // rose past it beside the funnel: a pocket in the atrial floor next to the annulus, with a crease)
    const slab = o.saddle
      ? S.subtract(S.plane(mul(U, -1), -dot(U, A) + o.up), saddleCyl(A, U, o.saddle, o.saddle.rc - o.down))
      : S.cylinder(add(a, mul(U, -R0)), add(b, mul(U, R0)), Ra + lb.d + o.width + 0.002);
    return S.subtract(
      S.smoothInter(R0, slab, S.offset(hole, o.width)),
      S.offset(hole, -(o.inset ?? 0.00015)),
      0.0006,
    );
  }
  return S.subtract(
    S.cylinder(a, b, Ra + o.width, { round: R0 }),
    S.cylinder(add(a, mul(U, -0.030)), add(b, mul(U, 0.030)), Ra - (o.inset ?? 0.00015)),
    0.0006,
  );
}

/**
 * Chordae tendineae of one head of a papillary muscle: a primary cord (≈ 0.8 mm thick) runs from the
 * head towards the valve and forks at ≈ 55 % of the way into three secondary cords (≈ 0.45–0.55 mm)
 * attached to the free edge of the cusp, spread ±`spread` rad around `dir` (about the valve axis).
 * Each fan leaves from its own head, ≈ 1.2 mm off the tip of the muscle towards its cusp. The primary
 * cord tapers into the fork and joins the secondary cords in one smooth union (a filleted crotch; a
 * plain union left a seam ring where the thick cord ended round the thin ones). The secondaries are a
 * plain union among themselves (they leave the fork nearly together: blending each with the others
 * would swell the fork into a knot).
 */
function chordFan(tip: V3, edge: (dir: V3) => V3, axis: V3, dir: V3, spread: number, out: SdfNode[]): void {
  const T = { t: 'tendon', l: 'cardio_chordae' };
  const ends = [-1, 0, 1].map((j) => edge(rot(dir, axis, j * spread)));
  const head = add(tip, mul(norm(perp(sub(ends[1], tip), axis)), 0.0012));
  const b = lerp(head, mul(add(add(ends[0], ends[1]), ends[2]), 1 / 3), 0.55);
  // the secondaries emerge thin from inside the end of the primary and thicken a little towards the
  // cusp, so the bundle right after the fork is no wider than the primary cord (no waist and knot)
  const b0 = lerp(head, b, 0.9);
  // coarse meshes thicken thin cords (meshing/inflate.ts): at most to a third of the way to the next one, so none at
  // the fork, where the cords of the fan leave together, and at the papillary tip, where the fans do
  const gap = Math.min(len(sub(ends[1], ends[0])), len(sub(ends[2], ends[1])));
  out.push(S.smooth(0.0003,
    { ...S.cone(head, b, 0.0004, 0.00034, T), room: [0.0004, 0.0009] },
    S.union(...ends.map((e): SdfNode => ({ ...S.cone(b0, e, 0.00021, 0.00027, T), room: [0.00021, 0.35 * gap] }))),
  ));
}

const LVOT_MID: V3 = hp([0.0215, 1.2540, 0.0418]);
const RVOT_MID: V3 = hp([0.0215, 1.2575, 0.0700]);
const RA_SEPT: V3 = hp([-0.0135, 1.2620, 0.0215]);

/**
 * Pectinate muscles of an auricle: parallel muscular ridges, like the teeth of a comb, along its long
 * axis on both flat inner walls (normals ±ax[1]), `n` per wall, spread across ax[2]. Each ridge is a
 * thin tube laid along the wall (found by casting from the mid-plane of the auricle), centred just
 * inside the cavity and smoothly subtracted from it: a rounded ridge up to ≈ 0.7 mm high, fading out
 * at both ends, with smooth furrows between the ridges. (Isotropic noise made a crumpled, terraced lump
 * that looked like a thrombus.) The ridges carry the label of the pectinate muscles.
 */
function pectinate(cav: SdfNode, a: { c: V3; ax: [V3, V3, V3]; half: number; width: number }, n: number, t: string, body: SdfNode): SdfNode {
  const fc = field(cav), fb = field(body);
  const ridges: SdfNode[] = [];
  for (const sg of [-1, 1]) {
    for (let j = 0; j < n; j++) {
      const w = (-1 + (2 * (j + 0.5)) / n) * a.width;
      const pts: V3[] = [];
      for (let k = 0; k <= 8; k++) {
        const o = add(add(a.c, mul(a.ax[0], a.half * (-0.75 + (1.6 * k) / 8))), mul(a.ax[2], w));
        if (fc.d(o) > -0.001) continue;
        const hit = fc.rayOut(o, mul(a.ax[1], sg), 0.02, 0.0003);
        const q = add(o, mul(a.ax[1], sg * (hit - 0.00015)));
        // (the ridges end short of the mouth of the auricle: the atrium's own cavity, united with the
        // auricle after the ridges are carved, would cut them off there with blunt ends)
        if (hit > 0 && fb.d(q) > 0.0025) pts.push(q);
      }
      // (thickest in the middle, fading into the wall at both ends: no blunt rounded ends)
      if (pts.length >= 3) ridges.push(S.tube(pts, pts.map((_, i) => 0.0002 + 0.00036 * Math.sin(Math.PI * (0.1 + (0.8 * i) / (pts.length - 1)))), { smooth: 3, t, l: 'cardio_pectinate' }));
    }
  }
  return ridges.length ? S.subtract(cav, S.union(...ridges), 0.0004) : cav;
}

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
    ell(RVc, [L, SD, TD], [0.031, 0.0178, 0.0300], { t: ENV, l: 'cardio_rv' }),
    S.ellipsoid(RV_INF.c, RV_INF.r, { t: ENV, l: 'cardio_rv' }),
  );
  const rvot = S.tube(
    [add(add(RVc, mul(L, -0.010)), mul(TD, -0.012)), RVOT_MID, add(PV, mul(PVn, -0.003)), add(PV, mul(PVn, 0.0015))],
    [0.0118, 0.0112, 0.0105, 0.0105], { t: ENV, l: 'cardio_rvot' });
  const raIn = lerp(RAc, TV, 0.5);
  // the inflow funnel through the oval annulus (TV_LOBE): the circular tube blended with a lobe that
  // grows out of it from 9 mm above the annulus (centre 4 mm off the axis, r 6 mm: inside the tube) to
  // the full lobe of the annulus at its plane, and runs on 6 mm into the RV inlet
  const tvLobe = S.tube(
    [add(add(TV, mul(TV_LOBE.v, TV_LOBE.d * 0.5)), mul(nTV, -0.009)), add(TV, mul(TV_LOBE.v, TV_LOBE.d)), add(add(TV, mul(TV_LOBE.v, TV_LOBE.d)), mul(nTV, 0.006))],
    [0.0060, TV_LOBE.r, TV_LOBE.r], { t: ENV, l: 'cardio_rv' });
  const tvTube = S.smooth(TV_LOBE.k, S.tube([raIn, TV, add(TV, mul(nTV, 0.012))], [0.0115, 0.0125, 0.0130], { t: ENV, l: 'cardio_rv' }), tvLobe);
  // atria: RA with the sinus venarum hanging down to the IVC, LA with its floor down to the posterior AV groove
  const raBody = S.smooth(0.006,
    ell(RAc, RA_AX, [0.0225, 0.0165, 0.0160], { t: ENV, l: 'cardio_ra' }),
    ell(RA_LOW.c, RA_AX, RA_LOW.r, { t: ENV, l: 'cardio_ra' }),
    S.sphere(RA_SEPT, 0.0120, { t: ENV, l: 'cardio_ra' }), // sinus venarum towards the septum
  );
  // right auricle: flat triangular flap over the right side of the aortic root
  const raaAx = basis(hd(norm([0.25, 0.73, 0.64])), hd(norm([-0.83, 0, 0.556])));
  const raaE = S.smooth(0.004,
    ell(hp([-0.0200, 1.2735, 0.0570]), [raaAx[0], raaAx[1], raaAx[2]], [0.0110, 0.0040, 0.0075], { t: ENV, l: 'cardio_raa' }),
    ell(hp([-0.0220, 1.2655, 0.0500]), [raaAx[0], raaAx[1], raaAx[2]], [0.0080, 0.0055, 0.0085], { t: ENV, l: 'cardio_raa' }),
  );
  const laBody = S.smooth(0.006,
    ell(LAc, LA_AX, LA_R, { t: EN, l: 'cardio_la' }),
    S.ellipsoid(LA_FLOOR.c, LA_FLOOR.r, { t: EN, l: 'cardio_la' }),
  );
  // the cavity is the body of the atrium alone: its floor is the mitral funnel (the LV's mvTube, which
  // reaches up into the atrium), so the floor runs straight into the annulus all round. (The floor
  // ellipsoid in the cavity hung behind and below the bulge of the LV base as a hidden lower chamber,
  // open to the LA only through a deep crescent slit under the mitral orifice; a raised, smaller one
  // left a sharp-rimmed pouch beside the funnel and reached out of the heart in the left AV groove,
  // into the circumflex artery. The outer shape keeps the full floor: thick muscle there.)
  const laCav = ell(LAc, LA_AX, LA_R, { t: EN, l: 'cardio_la' });
  // left auricle: hooked finger-like lobe curving forward along the left side of the pulmonary trunk
  const laaAx = basis(hd(norm([0.30, -0.05, 0.95])), hd([1, 0, 0]));
  const laaE = S.smooth(0.004,
    S.tube([hp([0.0340, 1.2890, 0.0160]), hp([0.0440, 1.2915, 0.0255])], [0.0060, 0.0055], { t: EN, l: 'cardio_laa' }),
    ell(hp([0.0470, 1.2900, 0.0335]), laaAx, [0.0120, 0.0040, 0.0060], { t: EN, l: 'cardio_laa' }),
  );
  // frames of the auricles for their pectinate muscles: centre, axes (long, thin, wide), half-length, half-width
  const auricles = {
    ra: { c: lerp(hp([-0.0200, 1.2735, 0.0570]), hp([-0.0220, 1.2655, 0.0500]), 0.5), ax: raaAx, half: 0.0125, width: 0.0060 },
    la: { c: hp([0.0470, 1.2900, 0.0335]), ax: laaAx, half: 0.0115, width: 0.0042 },
  };
  return { lvCavE, lvot, laIn, mvTube, rvBodyE, rvot, raIn, tvTube, raBody, raaE, laBody, laCav, laaE, auricles };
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
  const { lvCavE, lvot, laIn, mvTube, rvBodyE, rvot, tvTube, raBody, raaE, laBody, laCav, laaE } = C;
  void laIn;
  // annuli of the AV valves (see annulus()), sparing the outflow tracts. Carved with a smooth subtraction
  // (k 2 mm): the funnel narrows into the ring in a rounded shoulder, the ring's faces meet the walls in
  // rounded creases, and the base of the leaflets is buried ≈ 0.5 mm in it all round (measured: the
  // cavity in the plane of each annulus reaches 0.1–0.6 mm inside the base of the leaflets). The ring
  // is carved from the smooth envelopes of the ventricles before their trabeculae are applied (the
  // ridges run on over its faces: a ring carved after them left a smooth patch with a sharp outline on
  // the wall below the posterior leaflet) and from the inflow funnels; a narrow copy carved last keeps
  // the ring round the base of the leaflets smooth (no furrow under a hinge).
  const annMV = (width: number, inset?: number) => S.tag(S.subtract(annulus(MV, nMV, 0.0122, { up: 0.0045, down: 0.0014, width, inset }), S.offset(lvot, 0.0015)), EN, 'cardio_lv');
  const annTV = (width: number, inset?: number) => S.tag(S.subtract(annulus(TV, nTV, 0.0125, { up: 0.0045, down: 0.0014, width, inset, lobe: TV_LOBE, saddle: TV_SADDLE }), S.offset(rvot, 0.0015)), ENV, 'cardio_rv');
  const mvAnn = annMV(0.010), tvAnn = annTV(0.010), mvRing = annMV(0.0015, 0.0005), tvRing = annTV(0.0015, 0.0005);
  // LV inflow: below the mitral annulus the wall leaves the ring's ventricular face 1.8 mm outside the base
  // of the leaflets and flares into the cavity at 40° to the plane of the annulus (a cone round the mitral
  // axis, blended in with k 5 mm). The smooth envelope of the LV reached up beside the ring: under its
  // lower face a flat shelf out to 2–3 cm from the axis and, past the ring's edge, a recess rising above
  // the plane of the annulus; with the trabeculae on them they made a crumpled fold round the funnel.
  // Near the annulus the inflow wall is smooth, and the trabeculae rise out of it gradually: the smooth
  // envelope, cut off 11 mm below the annulus and 6.5 mm from the outflow tract by a smooth intersection
  // (k 6 mm), fills the ridges up to the depth it lies below the envelope there — none within 5 mm of the
  // annulus, ≤ 0.2 mm at 7 mm, ≤ 0.4 mm at 8 mm, ≤ 0.7 mm at 9 mm, full height (0.9 mm) from ≈ 10 mm;
  // beside the outflow tract none within 0.5 mm, ≤ 0.3 mm at 3 mm, full from ≈ 5 mm. (Zones cut off by
  // plain planes, 6 and 9 mm below the annulus, ended in straight terraces across the ridges.) The
  // funnel is blended into the body (k 2 mm), and the body into the outflow tract (k 1.5 mm): where the
  // ridged body met the smooth outflow tube in a plain union, between the outflow tract and the mitral
  // funnel, the crease between them was crumpled by the ridges.
  const flareTan = Math.tan((50 * Math.PI) / 180);
  const flareApex = add(MV, mul(nMV, 0.0014 - 0.014 / flareTan));
  const flare = S.cone(flareApex, add(flareApex, mul(nMV, 0.15)), 0, 0.15 * Math.sin((50 * Math.PI) / 180), { t: EN, l: 'cardio_lv' });
  const lvEnv = S.smoothInter(0.005, S.subtract(lvCavE, mvAnn, 0.002), flare);
  const lvBody = S.disp(lvEnv, 'ridged', -0.0009, 260, { seed: 11 });
  const nearMV = (d: number) => S.plane(nMV, dot(nMV, MV) + d, { t: EN, l: 'cardio_lv' });
  const lvInflow = S.smooth(0.002,
    lvBody,
    S.smoothInter(0.006, lvEnv, S.union(nearMV(0.011), S.offset(lvot, 0.0065))),
    S.subtract(mvTube, mvAnn, 0.002),
  );
  const lvShape = S.union(lvCavE, lvot, mvTube);

  // ───────── aortic root (aorta lumen system) and pulmonary root ─────────
  const AVR = 0.0104;
  const aValve = semilunar(AV, AVn, AVR, PV, 'cardio_valve_aortic');
  const sinusC = (e: V3) => add(add(AV, mul(AVn, 0.0068)), mul(e, 0.0058));
  const sinuses = aValve.dirs.map((e) => S.sphere(sinusC(e), 0.0083, { t: 'artery_lumen', l: 'cardio_aortic_root' }));
  // (0.05–0.1 mm wider than the ascending aorta where the two overlap, so the bulb's label wins there
  // by distance instead of by the order of a tie in the lumen tree)
  // the sinus wall flares into each coronary ostium: a funnel (filleted by the smooth union) narrowing
  // to just inside the artery's lumen, so the opening has no sharp lip
  const ostia = coronaryOstia(aValve.dirs.map(sinusC));
  // (the funnel is the mouth of the artery: labelled so)
  const funnel = (q: { o: V3; out: V3 }, r1: number, l: string) =>
    S.cone(sub(q.o, mul(q.out, 0.0005)), add(q.o, mul(q.out, 0.0040)), 0.0034, r1, { t: 'artery_lumen', l });
  const aorticRoot = S.smooth(0.003,
    S.tube([add(AV, mul(AVn, -0.0025)), add(AV, mul(AVn, 0.012)), AO[0], AO[1]], [AVR, 0.0112, 0.0116, 0.01155], { t: 'artery_lumen', l: 'cardio_aortic_root' }),
    ...sinuses,
    funnel(ostia.left, 0.00175, 'cardio_lca'), funnel(ostia.right, 0.0016, 'cardio_rca'),
  );
  const ptRoot = S.tube([add(PV, mul(PVn, -0.0025)), ...PT_PTS], PT_RADII, { t: 'vein_lumen', l: 'cardio_pt' });

  // ───────── atria with auricles (pectinate muscles in the auricles) ─────────
  // (pectinate muscles: parallel ridges along each auricle, see pectinate(); the auricles open from the
  // atria through a wide, smoothly rounded mouth)
  const raa = pectinate(raaE, C.auricles.ra, 5, ENV, raBody);
  const laa = pectinate(laaE, C.auricles.la, 4, EN, laCav);
  const laShape = S.union(laBody, laaE);

  // ───────── papillary muscles, chordae, moderator band ─────────
  const solidsLV: SdfNode[] = [];
  const solidsRV: SdfNode[] = [];
  const amDir = norm(perp(sub(AV, MV), nMV)); // towards the anterior (aortic) leaflet
  const comm1 = norm(cross(nMV, amDir));
  // the anterior (aortic) leaflet is the taller one and takes ≈ 1/3 of the annulus (commissures ±65°
  // from its middle); the posterior (mural) leaflet is lower and longer round the annulus, with three
  // scallops
  const mitral = avValve(MV, nMV, 0.0122, 0.0125, 0.0072, [rot(amDir, nMV, 1.13), rot(amDir, nMV, -1.13)], 'cardio_valve_mitral',
    { share: (m) => (dot(m, amDir) > 0 ? 1 : 0.68), scallops: mul(amDir, -1) });
  for (const pd of [comm1, mul(comm1, -1)]) {
    // anterolateral / posteromedial papillary muscles rise from the free wall below the commissures
    const w = norm(add(mul(pd, 0.85), mul(SD, -0.5)));
    const base = add(add(LVc, mul(L, 0.012)), mul(w, 0.0150));
    const tip = add(add(LVc, mul(L, -0.006)), mul(w, 0.0095));
    solidsLV.push(S.cone(base, tip, 0.0050, 0.0030, { t: 'myocardium', l: 'cardio_papillary' }));
    for (let j = -1; j <= 1; j++) chordFan(tip, mitral.edge, nMV, rot(pd, nMV, j * 0.55), 0.18, solidsLV);
  }
  // tricuspid: unequal cusps on the oval, saddle-shaped annulus (TV_LOBE, TV_SADDLE: 30 × 25 mm, 86 mm
  // round). Azimuths from the direction to the RV centre about nTV: septum ≈ −43°, sternum ≈ +51°…+108°,
  // diaphragm ≈ −129°. Commissures anteroseptal 28°, anteroposterior 182°, posteroseptal 266°: the
  // anterior cusp is the largest (154°, 33.6 mm of the annulus, facing the sternocostal wall, hanging
  // deepest: 12.3 mm, leaflet up to 12.1 mm long), the septal one (122°, 29.2 mm, 10.7 mm deep, 11.0 mm
  // long) lies along the septum, the posterior one is the smallest (84°, 23.6 mm, 9.3 mm deep, 11.5 mm
  // long) on the lobe of the annulus over the diaphragmatic wall. The leaflets hang as a curtain from the
  // annulus and narrow to a round free edge (Rf 10 mm; the lobe of the funnel ends 7 mm below the
  // annulus, inside it), the edge of each cusp hanging lowest in its middle: the open orifice is round,
  // not a polygon. At each commissure a broad rounded U-shaped notch (5 mm wide, its shoulders rounded
  // with k 2.5 mm) rises to 6.1–6.7 mm below the annulus, about half the height of the anterior cusp
  // (3–6 mm above the edges beside it), and the free edges are scalloped by shallow rounded clefts
  // (3 mm wide, 1.3–2.3 mm deep: two in the anterior cusp, one in the posterior and one in the septal),
  // so the cusps read as three scalloped curtains. (Deep V-shaped notches reaching almost to the annulus
  // made the funnel a triangle; shallow dips and clefts to 75–88 % of the depth left a uniform round
  // sleeve; narrow slots alone, 3 mm wide to 4.2–5.2 mm below the annulus, read as three spikes, or as a
  // rounded triangle with its corners at the commissures, round the orifice seen from the atrium.)
  const tvRef = norm(perp(sub(RVc, TV), nTV));
  const deg = Math.PI / 180;
  const tvComms: V3[] = [28, 182, 266].map((a) => rot(tvRef, nTV, a * deg));
  const tvAz = (d: V3) => { const a = Math.atan2(dot(d, cross(nTV, tvRef)), dot(d, tvRef)) / deg; return a < 0 ? a + 360 : a; };
  const tvCusp = (m: V3) => { const a = tvAz(m); return a > 28 && a < 182 ? 0 : a >= 182 && a < 266 ? 1 : 2; }; // anterior, posterior, septal
  const tricuspid = avValve(TV, nTV, 0.0125, 0.0120, 0.0100, tvComms, 'cardio_valve_tricuspid', {
    share: (m) => [1, 0.78, 0.88][tvCusp(m)],
    slots: {
      w: 0.0025, z: 0.0070, k: 0.0025, rise: 0.8,
      clefts: ([[78, 0.0100], [134, 0.0100], [224, 0.0074], [322, 0.0086]] as const).map(([a, z]) => ({ dir: rot(tvRef, nTV, a * deg), w: 0.0015, z })),
    },
    lobe: { ...TV_LOBE, h1: 0.007 },
    saddle: TV_SADDLE,
  });
  // three papillary muscles, one under each commissure, each sending chordae to the two cusps that
  // meet there (each fan to the nearest muscle: no chordae cross the orifice):
  //   anterior — the largest (r 4.2 → 2.6 mm, 17 mm long), from the anterior free wall near the acute
  //     margin under the anteroposterior commissure; the moderator band runs to its base from the septum;
  //   posterior — smaller (3.6 → 2.4 mm, 16 mm long), rising obliquely from the floor of the inlet
  //     (the diaphragmatic wall, ≈ 41 mm below the annulus there) under the posteroseptal commissure
  //     (its base used to hang free in the cavity, 10 mm off the wall);
  //   septal (conal) — the smallest (2.4 → 1.6 mm, 9 mm long), rising from the septum under the
  //     anteroseptal commissure.
  // Each base is sunk 1.5–2 mm in its wall (measured without the muscles), each tip stands free.
  // The flight path through the valve passes over the septal cusp, beside the septal muscle's fans.
  const tvPt = (azDeg: number, dep: number, rad: number) => add(add(TV, mul(nTV, dep)), mul(rot(tvRef, nTV, azDeg * deg), rad));
  const antPmBase = tvPt(196, 0.040, 0.0130);
  const antPmTip = tvPt(184, 0.0245, 0.0065);
  const postPmBase = tvPt(262, 0.042, 0.0130);
  const postPmTip = tvPt(272, 0.027, 0.0080);
  const septPmBase = tvPt(352, 0.027, 0.0090);
  const septPmTip = tvPt(18, 0.0195, 0.0058);
  solidsRV.push(S.cone(antPmBase, antPmTip, 0.0042, 0.0026, { t: 'myocardium', l: 'cardio_papillary' }));
  solidsRV.push(S.cone(postPmBase, postPmTip, 0.0036, 0.0024, { t: 'myocardium', l: 'cardio_papillary' }));
  solidsRV.push(S.cone(septPmBase, septPmTip, 0.0024, 0.0016, { t: 'myocardium', l: 'cardio_papillary' }));
  // moderator band (septomarginal trabecula): from the low septum across the cavity to the base of the
  // anterior papillary muscle
  const septPt = add(add(LVc, mul(L, 0.016)), mul(SD, 0.0255));
  solidsRV.push(S.capsule(septPt, antPmBase, 0.0020, { t: 'myocardium', l: 'cardio_moderator_band' }));
  const pmTips = [septPmTip, antPmTip, postPmTip]; // under the commissures 28°, 182°, 266°
  for (let k = 0; k < 3; k++) {
    for (let j = -1; j <= 1; j += 2) chordFan(pmTips[k], tricuspid.edge, nTV, rot(tvComms[k], nTV, j * 0.45), 0.2, solidsRV);
  }

  // ───────── chambers (septa via offset subtraction) ─────────
  const LV = S.subtract(
    S.inter(S.subtract(S.smooth(0.0015, lvInflow, lvot), S.union(...solidsLV)), behindSternum(0.0085, EN, 'cardio_lv')),
    mvRing, 0.001);
  // the trabeculae of the inflow part cover its flattened sternocostal wall too (the ridges are applied
  // after the chest plane has shaped the cavity, so that wall is no smooth cut), and lower ones the
  // septal wall (the inflow route runs close to it). Towards the pulmonary valve they fade: the outflow
  // tract carries the same ridge pattern (same noise) at ≈ 45 %, the conus arteriosus below the valve
  // and the tricuspid orifice are smooth. Each weaker level's chest-plane cut and septum lie a little
  // deeper (and the smooth conus is a little narrower at its lower end) than the stronger one's: where
  // the cavities overlap, the stronger ridges win except in their deepest valleys, so the trabeculae
  // flatten gradually. (With coincident cuts the weakest level won the whole overlap: a smooth patch
  // with a sharp outline on the sternocostal and septal walls next to the outflow tract, and isolated
  // light pits where it showed through the ridges.)
  const rvSeptum = S.union(
    S.tag(S.offset(lvCavE, 0.0085), ENV, 'cardio_ivs'),
    S.tag(S.offset(lvot, 0.0055), ENV, 'cardio_ivs'),
    S.tag(S.offset(aorticRoot, 0.0035), ENV, 'cardio_rvot'),
  );
  const chestRV = (deeper = 0) => behindSternum(0.0045 + deeper, ENV, 'cardio_rv');
  // (the septal ridges only where the septum bounds this cavity: the offset LV envelope reaches round
  // the whole LV, and noise evaluated over all of it would make every chunk near the heart slower)
  const ridgedPart = (cav: SdfNode, wallAmp: number, septAmp: number, deeper: number) => S.subtract(
    S.disp(S.inter(cav, chestRV(deeper)), 'ridged', wallAmp, 210, { seed: 12 }),
    S.disp(S.inter(deeper ? S.offset(rvSeptum, deeper) : rvSeptum, S.offset(cav, 0.002)), 'ridged', septAmp, 210, { seed: 13 }),
  );
  const pvLow = add(PV, mul(PVn, -0.003));
  const conus = S.tube([lerp(RVOT_MID, pvLow, 0.35), pvLow, add(PV, mul(PVn, 0.0015))], [0.0104, 0.0106, 0.0106], { t: ENV, l: 'cardio_rvot' });
  // (a smooth union: where two of these cavities meet, a plain union left a sharp concave crease
  // that rendered as a dark seam line)
  const RV = S.subtract(S.subtract(
    S.smooth(0.0012,
      ridgedPart(S.subtract(rvBodyE, tvAnn, 0.002), -0.0011, 0.0005, 0),
      // (the ridges of the outflow tract end ≈ 6 mm below the valve: the conus arteriosus is smooth-walled
      // and its lining meets the trunk's in a clean ring; ridges up to the valve poked through it)
      S.smoothInter(0.002, ridgedPart(rvot, -0.0005, 0.00022, 0.0005), S.plane(PVn, dot(PVn, PV) - 0.006)),
      S.inter(S.subtract(S.union(conus, S.subtract(tvTube, tvAnn, 0.002)), S.offset(rvSeptum, 0.0009)), chestRV(0.0009)),
    ),
    S.union(...solidsRV),
  ), tvRing, 0.001);

  // the carved-away neighbour volumes become the atrial wall surface: tag them as atrial endocardium
  const LA = S.subtract(S.smooth(0.002, laCav, laa), S.tag(S.union(
    S.offset(S.union(lvCavE, lvot), 0.0045),
    S.offset(aorticRoot, 0.0035),
    S.offset(ptRoot, 0.0035),
  ), EN, 'cardio_la'), 0.0015);
  // (the carved shells are blended into each other and into the atrium: where two of them met, their
  // crease became a sharp ridge on the atrial wall that rendered as a bright jagged crack)
  const raCore = S.subtract(S.smooth(0.002, raBody, raa), S.smooth(0.0015,
    S.tag(S.offset(laShape, 0.0056), ENV, 'cardio_ias'),
    S.tag(S.smooth(0.0015,
      S.offset(lvShape, 0.0045),
      S.offset(S.union(rvBodyE, rvot), 0.0045),
      S.offset(aorticRoot, 0.0035),
    ), ENV, 'cardio_ra'),
  ), 0.0012);
  // fossa ovalis: shallow oval dent in the septum on the RA side
  const fRA = field(raCore);
  const fossaDir = norm(sub(LAc, RA_SEPT));
  const tF = fRA.rayOut(RA_SEPT, fossaDir, 0.03);
  let RA: SdfNode = raCore;
  if (tF > 0) {
    const sp = add(RA_SEPT, mul(fossaDir, tF));
    const nrm = fRA.grad(sp);
    RA = S.union(raCore, ell(add(sp, mul(nrm, -0.0002)), basis(nrm, [0, 1, 0]), [0.0014, 0.0060, 0.0070], { t: ENV, l: 'cardio_fossa_ovalis' }));
  }
  // the atrial part of the tricuspid funnel (the RV's tvTube reaches up into the atrium; carved here as
  // in the RV, so the two coincide) is blended into the atrium: where the funnel leaves the atrial wall
  // the two cavities met in a sharp ridge (55–85°) on the lower septal wall, which the mesh rendered as
  // a bright jagged crack; now it is a gentle fold (k 4 mm: ≤ 1 mm deeper, the wall there is ≥ 3 mm)
  const tvAtrial = S.subtract(
    S.tag(S.inter(S.subtract(tvTube, S.offset(rvSeptum, 0.0009)), chestRV(0.0009), S.plane(nTV, dot(nTV, TV) - 0.0005)), ENV, 'cardio_rv'),
    tvAnn, 0.002);
  RA = S.subtract(S.smooth(0.004, RA, tvAtrial), tvRing, 0.001);

  const parts: Part[] = [
    { id: 'LV', node: LV, conn: ['LA', 'aorta_root'] },
    { id: 'RV', node: RV, conn: ['RA', 'pt'] },
    { id: 'LA', node: LA, conn: ['LV', 'pv_rs', 'pv_ri', 'pv_ls', 'pv_li'] },
    { id: 'RA', node: RA, conn: ['RV', 'svc', 'ivc', 'cor_cs'] },
  ];

  // ───────── myocardial body ─────────
  const { lvOuter, rvOuter, atrOuter, heartCore } = myocardialShell(C);
  const fCore = field(heartCore);

  // ───────── grooves (epicardial fat) and coronary vessels ─────────
  // the ring search uses the heart with the great-artery roots filled in (no internal notch)
  const fFilled = field(S.union(heartCore, S.offset(aorticRoot, 0.005), S.offset(ptRoot, 0.004)));
  const g = grooves(fCore, fFilled, field(lvOuter), field(rvOuter), field(S.union(lvOuter, rvOuter)), field(atrOuter));
  const fat: SdfNode[] = [];
  // groove fat: a tube along the crease, sunk 0.6 mm; its ends taper and sink so they leave no caps
  const fatTube = (pts: V3[], r: number, l: string) => {
    if (pts.length < 2) return;
    const n = pts.length;
    const sink = (i: number) => (i === 0 || i === n - 1 ? -0.0020 : -0.0006);
    const rad = (i: number) => (i === 0 || i === n - 1 ? r * 0.45 : r);
    fat.push(S.tube(pts.map((p, i) => add(p, mul(fCore.grad(p), sink(i)))), pts.map((_, i) => rad(i)), { t: 'epicardial_fat', l }));
  };
  fatTube(g.avRight, 0.0040, 'cardio_coronary_sulcus');
  fatTube(g.avLeft, 0.0038, 'cardio_coronary_sulcus');
  fatTube(g.ant, 0.0032, 'cardio_ant_iv_sulcus');
  fatTube(g.post, 0.0032, 'cardio_post_iv_sulcus');
  const heartBody = S.smooth(0.0035, heartCore, ...fat);
  const fBody = field(heartBody);

  const cor = coronaries(fBody, g, aValve.dirs.map(sinusC), field(S.union(LV, RV)), field(RA));
  const body = cor.fat.length ? S.smooth(0.003, heartBody, ...cor.fat) : heartBody;

  const membranes: SdfNode[] = [
    ...aValve.cusps(aorticRoot),
    ...semilunar(PV, PVn, 0.0103, AV, 'cardio_valve_pulmonary').cusps(ptRoot),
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
    organs: [body],
    vesselSolids: cor.solids,
    membranes,
    coronaries: cor.vessels,
    coronaryFillets: cor.fillets,
    aorticRoot,
    way,
    coronaryPath: cor.path,
    outer: body === heartBody ? fBody : field(body),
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
  /** Every sign change of dA−dB over [a0,a1] (refined), not only the first one. */
  const creaseParams = (pt: (a: number) => V3 | null, fa: Field, fb: Field, a0: number, a1: number, n: number): number[] => {
    const out: number[] = [];
    const gOf = (a: number) => { const p = pt(a); return p ? fa.d(p) - fb.d(p) : null; };
    let prevA = a0, prevG = NaN;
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
        out.push((lo + hi) / 2);
      }
      prevA = a; prevG = g;
    }
    return out;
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
  // the posterior sulcus ends at the inferior border (apical notch): a last crease point found just over
  // the border on the sternocostal surface is dropped, so its fat, the PDA and the middle cardiac vein
  // stay on the diaphragmatic surface (the LAD is the one that turns round the apex)
  const post = iv(1);
  while (post.length > 2 && dot(fU.grad(post[post.length - 1]), CHEST_N) > 0.5) post.pop();
  // coronary sulcus: crease between ventricles and atria around the base
  const ringC = lerp(lerp(MV, TV, 0.5), AV, 0.2);
  const [, e1, e2] = basis(L, [0, 1, 0]);
  const N = 40;
  const dirOf = (th: number) => add(mul(e1, Math.cos(th)), mul(e2, Math.sin(th)));
  const rootish = (p: V3) => segDist(p, AV, AO[1]) < 0.021 || segDist(p, PV, PT_PTS[1]) < 0.019;
  // every ventricle/atrium crease crossing along each ray fan: besides the AV groove, a ray may also
  // find the bottom of a cleft (between the inferior vena cava, the coronary sinus and the left atrium
  // at the crux, ≈ 1.5 cm up on the atria) — the groove is picked by continuity below
  const ring: { th: number; cands: { s: number; p: V3 }[]; root: boolean }[] = [];
  for (let i = 0; i < N; i++) {
    const th = (i / N) * Math.PI * 2;
    const ptS = (s: number) => surfRing(add(ringC, mul(L, s)), dirOf(th));
    const ss = creaseParams(ptS, fVent, fAtr, 0.03, -0.03, 24);
    const p = ss.length ? ptS(ss[0]) : ptS(0);
    // the notch occupied by the aortic root / pulmonary trunk is not part of the epicardial ring
    const cands: { s: number; p: V3 }[] = [];
    for (const sv of ss) { const q = ptS(sv); if (q && !rootish(q)) cands.push({ s: sv, p: q }); }
    ring.push({ th, cands, root: !p || rootish(p) });
  }
  // the anterior notch (great arteries) is the sector around the direction to the arterial roots
  const toRoots = norm(perp(sub(lerp(AV, PV, 0.5), ringC), L));
  const thRoots = Math.atan2(dot(toRoots, e2), dot(toRoots, e1));
  const angDist = (a: number, b: number) => { const d = Math.abs(a - b) % (Math.PI * 2); return Math.min(d, Math.PI * 2 - d); };
  // start right after the notch, go around the back
  const rel = (th: number) => ((th - thRoots + Math.PI * 4) % (Math.PI * 2));
  const seq = ring.filter((q) => q.cands.length && !q.root && angDist(q.th, thRoots) >= 0.95).sort((a, b) => rel(a.th) - rel(b.th));
  // continuity: the chain of crossings (at most one per ray) with the smallest total change of the
  // axial parameter s, a skipped ray costing SKIP (an isolated jump of ≥ 6 mm out and back costs more
  // than leaving that ray out; a lasting step, where the groove climbs steeply between two rays, is kept)
  const SKIP = 0.012;
  const best: { c: number; prev: [number, number] | null }[][] = seq.map((q) => q.cands.map(() => ({ c: Infinity, prev: null })));
  for (let i = 0; i < seq.length; i++) {
    for (let k = 0; k < seq[i].cands.length; k++) {
      let c = SKIP * i, prev: [number, number] | null = null;
      for (let j = 0; j < i; j++) {
        for (let m = 0; m < seq[j].cands.length; m++) {
          const v = best[j][m].c + Math.abs(seq[i].cands[k].s - seq[j].cands[m].s) + SKIP * (i - j - 1);
          if (v < c) { c = v; prev = [j, m]; }
        }
      }
      best[i][k] = { c, prev };
    }
  }
  let end: [number, number] | null = null, endC = SKIP * seq.length;
  for (let i = 0; i < seq.length; i++) {
    for (let k = 0; k < seq[i].cands.length; k++) {
      const v = best[i][k].c + SKIP * (seq.length - 1 - i);
      if (v < endC) { endC = v; end = [i, k]; }
    }
  }
  const valid: { th: number; p: V3 }[] = [];
  for (let e: [number, number] | null = end; e; e = best[e[0]][e[1]].prev) valid.unshift({ th: seq[e[0]].th, p: seq[e[0]].cands[e[1]].p });
  // bridge gaps (rays left out, lobes not meeting cleanly, steep steps between two rays) by
  // interpolating and projecting onto the surface
  const arc: V3[] = [];
  for (let i = 0; i < valid.length; i++) {
    if (i > 0) {
      const a = valid[i - 1].p, b = valid[i].p;
      const n = Math.ceil(len(sub(b, a)) / 0.005);
      if (rel(valid[i].th) - rel(valid[i - 1].th) > (Math.PI * 2 / N) * 1.5 || len(sub(b, a)) > 0.009) {
        for (let k = 1; k < n; k++) arc.push(fU.project(lerp(a, b, k / n)));
      }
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
/**
 * Coronary ostia: the left and right aortic sinuses are the two facing the pulmonary valve (right = the
 * one with the smaller x); each ostium lies 6 mm out from its sinus centre, radially from the root axis.
 */
function coronaryOstia(sinusCentres: V3[]): { left: { sc: V3; o: V3; out: V3 }; right: { sc: V3; o: V3; out: V3 } } {
  const byPV = sinusCentres.map((c) => ({ c, d: len(sub(c, PV)) })).sort((a, b) => a.d - b.d);
  const facing = [byPV[0], byPV[1]].sort((a, b) => a.c[0] - b.c[0]);
  const at = (sc: V3) => { const out = norm(perp(sub(sc, AV), AVn)); return { sc, o: add(sc, mul(out, 0.0060)), out }; };
  return { right: at(facing[0].c), left: at(facing[1].c) };
}

/** `f`: outer surface of the heart (epicardium with the groove fat); `fCav`: the ventricles; `fRA`: the RA. */
function coronaries(f: Field, g: Grooves, sinusCentres: V3[], fCav: Field, fRA: Field): { vessels: Vessel[]; solids: SdfNode[]; fillets: SdfNode[]; fat: SdfNode[]; path: V3[] } {
  const vessels: Vessel[] = [];
  const solids: SdfNode[] = [];
  const fillets: SdfNode[] = [];
  const fat: SdfNode[] = []; // epicardial fat to blend into the body (the bed of the proximal RCA)
  /** Point on the epicardial surface lifted by h along the outward normal. */
  const lift = (p: V3, h: number): V3 => { const q = f.project(p); return add(q, mul(f.grad(q), h)); };
  const liftAll = (pts: V3[], h: number) => pts.map((p) => lift(p, h));
  const seg = (pts: V3[], i0: number, i1: number) => pts.slice(Math.max(0, i0), Math.min(pts.length, i1));
  const H = 0.0021; // lumen centre height above the fat surface line
  /**
   * Distal part of an epicardial branch (solid). The centreline is resampled every 2 mm and every
   * sample is projected onto the epicardial surface, so the branch follows the curvature (round the
   * apex and the margins) instead of cutting chords. Its centre settles from ≤ 0.8 r above the surface
   * at the parent vessel to ≤ 0.2 r (a low ridge half-sunk in the subepicardial fat: it never floats,
   * and seen edge-on at an outline it hardly rises above it). The end neither stops as
   * a rounded cap nor tapers to a needle: the branch walks on along the surface for EXT, and over the
   * last DIVE (≈ 1 cm) it sinks smoothly into the myocardium at nearly constant calibre (intramural
   * course), so it disappears into the muscle and never leaves the surface tangentially at an outline.
   * `rev` treats the first point as the end (veins begin as small branches emerging from the muscle).
   */
  const STEP = 0.002, EXT = 0.006, DIVE = 0.010, SETTLE = 0.012;
  const ease = (u: number) => { const x = Math.max(0, Math.min(1, u)); return x * x * (3 - 2 * x); };
  /**
   * Centre-height caps (× r): `cap0` at the junction with the parent, held over the first `hold` of arc
   * length, then settling to `cap` over `settle` (default SETTLE).
   */
  type Caps = { cap0?: number; cap?: number; hold?: number; settle?: number };
  const dive = (pts: V3[], r: number[], rev = false, caps: Caps = {}): { pts: V3[]; r: number[] } => {
    const CAP0 = caps.cap0 ?? 0.8, CAP = caps.cap ?? 0.2, HOLD = caps.hold ?? 0, SET = caps.settle ?? SETTLE;
    if (pts.length < 2) return { pts, r };
    const Pc = rev ? pts.slice().reverse() : pts.slice(), Rc0 = rev ? r.slice().reverse() : r.slice();
    // a smooth course through the given points (no kinks); heights interpolated like the radii
    const P0 = catmullRom(Pc, 4), R0 = catmullRomRadii(Rc0, 4), H0 = catmullRomRadii(Pc.map((p) => f.d(p)), 4);
    // samples: foot point on the surface, outward normal, centre height above it (capped: CAP0 → CAP
    // over SETTLE from the junction with the parent vessel), radius
    const Q: V3[] = [], N: V3[] = [], Hc: number[] = [], Rc: number[] = [];
    let s = 0;
    const put = (q: V3, h: number, rr: number) => {
      if (Q.length) s += len(sub(q, Q[Q.length - 1]));
      Q.push(q); N.push(f.grad(q)); Hc.push(Math.min(h, (CAP0 + (CAP - CAP0) * ease((s - HOLD) / SET)) * rr)); Rc.push(rr);
    };
    put(f.project(P0[0]), H0[0], R0[0]);
    for (let i = 1; i < P0.length; i++) {
      const m = Math.max(1, Math.ceil(len(sub(P0[i], P0[i - 1])) / STEP));
      for (let k = 1; k <= m; k++) {
        const u = k / m;
        put(f.project(lerp(P0[i - 1], P0[i], u)), H0[i - 1] + (H0[i] - H0[i - 1]) * u, R0[i - 1] + (R0[i] - R0[i - 1]) * u);
      }
    }
    // walk on along the surface: a step in the tangent plane, re-projected (follows the curvature)
    const hL = Hc[Hc.length - 1], rL = Rc[Rc.length - 1], re = Math.min(rL, 0.0011);
    let q = Q[Q.length - 1];
    let t = norm(perp(sub(q, Q[Math.max(0, Q.length - 3)]), N[N.length - 1]));
    for (let w = STEP; w <= EXT + 1e-9; w += STEP) {
      const qn = f.project(add(q, mul(t, STEP)));
      put(qn, hL, rL + ((re - rL) * w) / EXT);
      t = norm(perp(sub(qn, q), N[N.length - 1]));
      q = qn;
    }
    // sink over the last DIVE of arc length: from the course height to fully inside the muscle
    const S0: number[] = [0];
    for (let i = 1; i < Q.length; i++) S0.push(S0[i - 1] + len(sub(Q[i], Q[i - 1])));
    const sD = S0[S0.length - 1] - DIVE;
    const P: V3[] = [], R: number[] = [];
    for (let i = 0; i < Q.length; i++) {
      const e = ease((S0[i] - sD) / DIVE);
      const rr = Rc[i] * (1 - 0.15 * e);
      P.push(add(Q[i], mul(N[i], Hc[i] + (-(rr + 0.0006) - Hc[i]) * e)));
      R.push(rr);
    }
    return rev ? { pts: P.reverse(), r: R.reverse() } : { pts: P, r: R };
  };
  const tubeDive = (pts: V3[], r: number[], o: { t: string; l: string }, rev = false, caps: Caps = {}) => {
    const d = dive(pts, r, rev, caps);
    return S.tube(d.pts, d.r, o); // dense samples on the surface: no spline (it would cut the curvature)
  };
  const { left: lo, right: ro } = coronaryOstia(sinusCentres);
  const lSinus = lo.sc, rSinus = ro.sc;

  /** Arc lengths along a polyline (cumulative, from 0). */
  const arcs = (pts: V3[]) => { const a = [0]; for (let i = 1; i < pts.length; i++) a.push(a[i - 1] + len(sub(pts[i], pts[i - 1]))); return a; };
  /** Polyline resampled at equal arc-length steps ≈ ds (both ends kept). */
  const resample = (pts: V3[], ds: number): V3[] => {
    const acc = arcs(pts), total = acc[acc.length - 1];
    const n = Math.max(1, Math.round(total / ds));
    const out: V3[] = [];
    for (let k = 0, j = 0; k <= n; k++) {
      const s = (total * k) / n;
      while (j < pts.length - 2 && acc[j + 1] < s) j++;
      const sl = acc[j + 1] - acc[j];
      out.push(lerp(pts[j], pts[j + 1], sl > 0 ? Math.min(1, (s - acc[j]) / sl) : 0));
    }
    return out;
  };
  /**
   * Moving average over 2w+1 points, `passes` times; the first `keep` points and the last one stay, and
   * the smoothing fades in over the next `ramp` points (a full average right after fixed points would
   * pull the curve inside and leave a corner there).
   */
  const relax = (pts: V3[], w: number, passes: number, keep: number, ramp = 6): V3[] => {
    let P = pts.slice();
    for (let p = 0; p < passes; p++) {
      P = P.map((q, i) => {
        if (i < keep || i === P.length - 1) return q;
        let acc: V3 = [0, 0, 0], n = 0;
        for (let k = Math.max(0, i - w); k <= Math.min(P.length - 1, i + w); k++) { acc = add(acc, P[k]); n++; }
        return lerp(q, mul(acc, 1 / n), ease((i - keep + 1) / ramp));
      });
    }
    return P;
  };
  /** Cubic Hermite curve from a (leaving along ta) to b (arriving along tb), n + 1 samples. */
  const hermite = (a: V3, ta: V3, b: V3, tb: V3, n: number): V3[] => {
    const k = len(sub(b, a)) * 0.4;
    const c1 = add(a, mul(ta, k)), c2 = sub(b, mul(tb, k));
    const out: V3[] = [];
    for (let i = 0; i <= n; i++) {
      const t = i / n, u = 1 - t;
      out.push(add(add(mul(a, u * u * u), mul(c1, 3 * u * u * t)), add(mul(c2, 3 * u * t * t), mul(b, t * t * t))));
    }
    return out;
  };
  /**
   * Course of a branch leaving a fork arm (end `e`, direction `dir`): a smooth curve joining the groove
   * line `gl` at point j, then along the groove to `end` (a point on it); resampled every 2 mm and
   * relaxed (no kinks where the curve meets the groove, no zigzag of the crease samples), then lifted
   * onto the epicardium (height h, blending from the arm's height over the first samples).
   */
  const branchCourse = (e: V3, dir: V3, gl: V3[], j: number, end: V3[], h: number): V3[] => {
    const tj = norm(sub(gl[Math.min(gl.length - 1, j + 1)], gl[Math.max(0, j - 1)]));
    const h0 = f.d(e);
    // (near the fork the course leaves the arm along its axis and settles onto the surface gradually)
    const onSurf = (P: V3[]) => P.map((p, i) => (i === 0 ? p : lerp(p, lift(p, h0 + (h - h0) * ease(i / 4)), ease(i / 5))));
    // (a few rounds: the base of the heart between the great arteries and the auricles is uneven, and a
    // single projection of the relaxed curve could jump between nearby folds of the surface)
    let P = [...hermite(e, dir, gl[j], tj, 12), ...end];
    for (let k = 0; k < 4; k++) P = onSurf(relax(resample(P, 0.002), 2, 3, 2));
    return P;
  };

  // ── left coronary artery: LMCA → division → LAD + LCx ──
  // The left main stem runs from the left sinus to the left between the pulmonary trunk and the left
  // auricle and divides without an end chamber (geom.ts forkArms): the LAD leaves forwards and the
  // circumflex branch backwards, each at ≈ 40° to the stem (≈ 80° between them), with a spur between
  // the two ostia; the arms are the end of the stem (labelled so). The spur lies ≈ 1.6 cm beyond the
  // aortic wall, short of the former T-junction midway between the anterior IV and left AV grooves.
  const antG = liftAll(g.ant, H);
  const leftG = liftAll(g.avLeft, H);
  const rightG = liftAll(g.avRight, H);
  const t1 = add(lo.o, mul(lo.out, 0.004));
  const tJ = lift(lerp(antG[0] ?? lo.o, leftG[0] ?? lo.o, 0.5), H);
  const carina = lift(lerp(t1, tJ, 0.72), H);
  const stemAx = norm(sub(carina, t1));
  const nC = f.grad(f.project(carina));
  const sideTo = (q: V3) => perp(sub(q, carina), nC);
  const fk = forkArms(carina, stemAx, 0.0018, [
    { u: sideTo(antG[1] ?? add(carina, [0, 0, 0.01])), theta: (40 * Math.PI) / 180, r: 0.0016 },
    { u: sideTo(leftG[2] ?? add(carina, [0, 0, -0.01])), theta: (40 * Math.PI) / 180, r: 0.0015 },
  ]);
  const [armL, armC] = fk.arms;
  const lmca: V3[] = [lSinus, lo.o, t1, lerp(t1, fk.s, 0.5), fk.s];
  vessels.push({ id: 'cor_lmca', l: 'cardio_lca', t: 'artery_lumen', sys: 'arteries_small', pts: lmca, r: [0.0020, 0.0020, 0.0019, 0.00185, 0.0018], smooth: 4, conn: ['aorta_root', 'cor_lca_fork_d', 'cor_lca_fork_c'] });
  vessels.push({ id: 'cor_lca_fork_d', l: 'cardio_lca', t: 'artery_lumen', sys: 'arteries_small', pts: armL.pts, r: armL.r, smooth: 2, cones: true, conn: ['cor_lmca', 'cor_lca_fork_c', 'cor_lad', 'cor_lcx'] });
  vessels.push({ id: 'cor_lca_fork_c', l: 'cardio_lca', t: 'artery_lumen', sys: 'arteries_small', pts: armC.pts, r: armC.r, smooth: 2, cones: true, conn: ['cor_lmca', 'cor_lca_fork_d', 'cor_lad', 'cor_lcx'] });
  // LAD: round the left side of the pulmonary trunk into the anterior IV sulcus; the lumen reaches
  // 0.85 of the sulcus, narrowing 1.6 → 1.15 mm over its first three quarters (the part the coronary
  // path flies, see the end of this function) and on to 0.7 mm over the last quarter, and closes in a
  // cone (seen from inside: it narrows on)
  const eL = armL.pts[armL.pts.length - 1];
  const antAcc = arcs(antG), antCut = 0.85 * antAcc[antAcc.length - 1];
  const iCut = Math.max(1, antAcc.findIndex((s) => s >= antCut));
  const cutPt = lerp(antG[iCut - 1], antG[iCut], (antCut - antAcc[iCut - 1]) / Math.max(1e-9, antAcc[iCut] - antAcc[iCut - 1]));
  const ladC = branchCourse(eL, armL.dir, antG, 1, [...antG.slice(2, iCut), cutPt], H);
  const ladS = arcs(ladC), ladLen = ladS[ladS.length - 1];
  const TIP = 0.003; // length of the closing cone
  const iTip = Math.max(2, ladS.findIndex((s) => s >= ladLen - TIP));
  const lad = ladC.slice(0, iTip + 1);
  const ladR = (s: number) => {
    const u = Math.min(1, s / (ladLen - TIP));
    return u < 0.75 ? 0.0016 - 0.00045 * (u / 0.75) : 0.00115 - 0.00045 * ((u - 0.75) / 0.25);
  };
  vessels.push({ id: 'cor_lad', l: 'cardio_lad', t: 'artery_lumen', sys: 'arteries_small', pts: lad, r: lad.map((_, i) => ladR(ladS[i])), smooth: 2, conn: ['cor_lca_fork_d', 'cor_lad_tip', 'cor_d1', 'cor_s1', 'cor_s2'] });
  vessels.push({ id: 'cor_lad_tip', l: 'cardio_lad', t: 'artery_lumen', sys: 'arteries_small', pts: [lad[lad.length - 1], ladC[ladC.length - 1]], r: [ladR(ladS[iTip]), 0.00012], cones: true, conn: ['cor_lad'] });
  /** Point and unit tangent of the LAD lumen centreline at arc length s. */
  const ladAt = (s: number): { p: V3; t: V3 } => {
    const k = ladS.findIndex((x) => x >= s);
    const i = k < 0 ? ladS.length - 1 : Math.max(1, k);
    const u = (s - ladS[i - 1]) / Math.max(1e-9, ladS[i] - ladS[i - 1]);
    return { p: lerp(ladC[i - 1], ladC[i], u), t: norm(sub(ladC[i], ladC[i - 1])) };
  };
  // past the end of the lumen the LAD goes on as a solid. It starts 4 mm before the closing cone on the
  // lumen's own centreline with the lumen's outer radius (lumen + wall), covers the cone at the calibre
  // of its base and keeps the lumen's height until ≈ 2 mm past the tip, so the outside of the vessel is
  // continuous (a solid begun lower and thinner showed a rounded cap over a sunken continuation); then
  // it settles into the groove fat over 16 mm, narrowing towards the apex.
  const WALL = 0.0011; // wall of the 'arteries_small' lumens (cardio.ts SYSTEMS)
  const sOv = ladLen - TIP - 0.004;
  const ladTail = ladC.filter((_, i) => ladS[i] > sOv);
  const ladRest = [ladAt(sOv).p, ...ladTail, ...liftAll(g.ant.slice(iCut), H).filter((p) => len(sub(p, ladC[ladC.length - 1])) > 0.001)];
  // past the end of the sulcus the LAD runs on towards the apical notch and sweeps along the inferior
  // border to the apex (a circular arc tangent to the sulcus: a bend, not a kink); dive() walks it on
  // round the tip of the apex and sinks it into the muscle there (a wrap-around LAD). (A last point
  // back towards the end of the posterior sulcus, ≈ 25 mm from the apex, made a hairpin hook at the
  // apex: the posterior sulcus ends next to the anterior one, not beyond the apex.)
  const antEnd = g.ant[g.ant.length - 1];
  const apexPt = lift(add(APEX, mul(L, 0.002)), 0.0012);
  if (g.ant.length >= 2) {
    const dS = norm(sub(antEnd, g.ant[g.ant.length - 2])), v = sub(apexPt, antEnd);
    const a = dot(v, dS), w = perp(v, dS), b = len(w);
    if (a > 0 && b > 0.003) {
      const R = (a * a + b * b) / (2 * b), e = mul(w, 1 / b);
      const phi = Math.atan2(a / R, 1 - b / R); // sweep of the arc from the sulcus to the apex
      for (const k of [0.35, 0.7]) ladRest.push(lift(add(antEnd, add(mul(dS, R * Math.sin(k * phi)), mul(e, R * (1 - Math.cos(k * phi))))), 0.0012));
    }
  }
  ladRest.push(apexPt);
  {
    const rs = arcs(ladRest), rEnd = rs[rs.length - 1];
    const sLum = ladLen - TIP - sOv, sHold = ladLen - sOv + 0.002;
    const rTip = ladR(ladLen - TIP) + WALL;
    const rr = rs.map((s) => (s <= sLum ? ladR(sOv + s) + WALL : s <= sHold ? rTip : rTip + ((0.0008 - rTip) * (s - sHold)) / Math.max(1e-6, rEnd - sHold)));
    solids.push(tubeDive(ladRest, rr, { t: 'artery', l: 'cardio_lad' }, false, { cap0: H / rTip, hold: sHold, settle: 0.016 }));
  }
  // LCx: backwards into the left AV groove, lumen over its first 40 %. (It lies a little lower in the
  // groove fat than the LAD — the left pulmonary veins pass just above it — but not as deep as the
  // crease line: there the wall of the LV outflow below the groove is thin.)
  const nLcx = Math.max(4, Math.round(leftG.length * 0.4));
  const leftGc = liftAll(g.avLeft, H * 0.9);
  const jC = Math.min(2, nLcx - 2);
  const lcx = branchCourse(armC.pts[armC.pts.length - 1], armC.dir, leftGc, jC, leftGc.slice(jC + 1, nLcx), H * 0.9);
  const lcxS = arcs(lcx), lcxLen = lcxS[lcxS.length - 1];
  vessels.push({ id: 'cor_lcx', l: 'cardio_lcx', t: 'artery_lumen', sys: 'arteries_small', pts: lcx, r: lcxS.map((s) => 0.0015 - (0.0003 * s) / lcxLen), smooth: 2, conn: ['cor_lca_fork_c'] });
  // the LCx runs on in the posterior AV groove and ends just before the crux (right-dominant
  // circulation: the RCA gives the posterior interventricular branch); dive() walks it on along the
  // groove and sinks it into the muscle there. (A gap in the crease curve still stops it early.)
  const lcxRest = liftAll(seg(g.avLeft, nLcx - 1, g.avLeft.length - 1), H * 0.9);
  const lcxGap = lcxRest.findIndex((p, i) => i > 0 && len(sub(p, lcxRest[i - 1])) > 0.015);
  if (lcxGap > 1) lcxRest.length = lcxGap;
  if (lcxRest.length >= 2) solids.push(tubeDive(lcxRest, lcxRest.map((_, i) => 0.0022 - (0.0010 * i) / Math.max(1, lcxRest.length - 1)), { t: 'artery', l: 'cardio_lcx' }));
  // obtuse marginal branch: from the LCx down the left (obtuse) margin of the LV towards the apex
  const omStart = lcx[lcx.length - 1];
  // aimed ≈ 1.5 cm above the apex: the branch stays on the pulmonary (lateral) surface, off the diaphragmatic one
  const omAim = add(APEX, [-0.002, 0.015, -0.004]);
  const omPts = [omStart, lift(lerp(omStart, omAim, 0.35), 0.0014), lift(lerp(omStart, omAim, 0.7), 0.0012)];
  solids.push(tubeDive(omPts, [0.0017, 0.0013, 0.0009], { t: 'artery', l: 'cardio_om' }));

  // branches of the proximal LAD, where it reaches the sulcus (s at the point nearest to its top)
  let sJ = 0;
  if (antG[1]) { let bd = Infinity; ladC.forEach((p, i) => { const d = len(sub(p, antG[1])); if (d < bd) { bd = d; sJ = ladS[i]; } }); }
  /** Direction over the anterior LV wall towards the left margin and the apex, `ang` from the LAD. */
  const toLeftWall = (p: V3, t: V3, ang: number): V3 => {
    const n = f.grad(f.project(p));
    const side = norm(perp(perp(sub(add(APEX, mul(SD, -0.03)), p), n), t));
    return norm(perp(add(mul(t, Math.cos(ang)), mul(side, Math.sin(ang))), n));
  };
  // first diagonal: a short lumen (its ostium is seen from inside the LAD), ≈ 45° to the LAD, then a
  // solid over the anterior wall of the LV; the second diagonal is a solid from the sulcus
  const d1 = ladAt(sJ + 0.002);
  const dD1 = toLeftWall(d1.p, d1.t, 0.8);
  const d1Pts = [d1.p, lift(add(d1.p, mul(dD1, 0.005)), 0.0018), lift(add(d1.p, mul(dD1, 0.010)), 0.0016)];
  const d1V: Vessel = { id: 'cor_d1', l: 'cardio_diag', t: 'artery_lumen', sys: 'arteries_small', pts: d1Pts, r: [0.0009, 0.00085, 0.00075], smooth: 3, conn: ['cor_lad'] };
  vessels.push(d1V);
  // its ostium: the diagonal's lumen blended (k 0.8 mm) into a copy of the LAD's around it (≈ ±9 mm of
  // the same Catmull-Rom tube, so the two coincide), which rounds the spur between them (a plain union
  // left a thin sharp lip that the mesh rendered as a saw-tooth edge)
  {
    const iD = Math.max(0, ladS.findIndex((x) => x >= sJ + 0.002));
    const i0 = Math.max(0, iD - 5), i1 = Math.min(lad.length, iD + 6);
    if (i1 - i0 >= 4) {
      const piece = lad.slice(i0, i1);
      fillets.push(S.smooth(0.0008,
        S.tube(piece, piece.map((_, k) => ladR(ladS[i0 + k])), { smooth: 2, t: 'artery_lumen', l: 'cardio_lad' }),
        vesselNode(d1V)));
    }
  }
  solids.push(tubeDive([lift(add(d1.p, mul(dD1, 0.007)), 0.0016), lift(add(d1.p, mul(dD1, 0.022)), 0.0012), lift(add(d1.p, mul(dD1, 0.038)), 0.0011)],
    [0.0018, 0.0012, 0.0008], { t: 'artery', l: 'cardio_diag' }, false, { cap0: 0.9 }));
  {
    const i = Math.min(antG.length - 1, Math.round(antG.length * 0.5));
    const s = antG[i];
    if (s) {
      const dir = norm(perp(sub(add(APEX, mul(SD, -0.03)), s), f.grad(s)));
      const p1 = lift(add(s, mul(dir, 0.018)), 0.0012), p2 = lift(add(s, mul(dir, 0.034)), 0.0011);
      solids.push(tubeDive([lift(s, 0.0015), p1, p2], [0.0015, 0.0011, 0.0008], { t: 'artery', l: 'cardio_diag' }));
    }
  }
  // septal branches: from the deep side of the LAD straight down into the interventricular septum,
  // kept on the midline between the two ventricles (the crest of the distance to their cavities);
  // short lumens narrowing to a blind end in the muscle (only their ostia and first mm are seen)
  const septal = (id: string, s0: number, length: number, r0: number) => {
    const { p: p0, t } = ladAt(s0);
    let dir = norm(perp(mul(f.grad(f.project(p0)), -1), t));
    const pts: V3[] = [p0];
    let p = p0;
    const st = 0.0015;
    const n = Math.round(length / st);
    for (let k = 0; k < n; k++) {
      // inside the muscle, steer gently towards the crest (away from the nearer cavity)
      if (f.d(p) < -0.002) dir = norm(add(dir, mul(perp(fCav.grad(p), dir), 0.25)));
      const q = add(p, mul(dir, st));
      const r = r0 + ((0.0004 - r0) * (k + 1)) / n;
      if (fCav.d(q) < r + 0.0018) break; // ≥ 1.1 mm wall + 0.7 mm muscle from either cavity
      p = q; pts.push(q);
    }
    if (pts.length < 4) return;
    vessels.push({ id, l: 'cardio_septal', t: 'artery_lumen', sys: 'arteries_small', pts, r: pts.map((_, i) => r0 + ((0.0004 - r0) * i) / (pts.length - 1)), smooth: 2, conn: ['cor_lad'] });
  };
  septal('cor_s1', sJ + 0.0055, 0.012, 0.0008);
  septal('cor_s2', sJ + 0.015, 0.010, 0.0007);

  // ── right coronary artery: right AV groove → crux → posterior descending ──
  // lumen ends before the crux (the coronary sinus and IVC open nearby); the rest continues as a solid
  const nRca = Math.max(2, rightG.length - 3);
  // from the ostium 4 mm straight out, then a Hermite curve (≈ 3 mm samples) into the groove line at
  // its second sample, arriving along the groove: the first groove sample lies almost beside the ostium,
  // and joining it directly turned the artery by ≈ 100° within 2 mm (a bend of radius ≈ 1.2 mm right
  // behind the ostium, whose lit outer wall read as a knob in the sinus and creased the ostium rim);
  // now it turns at ≤ 19°/mm and stays ≥ 2 mm from the cavities
  const rcaJ = Math.min(1, rightG.length - 2);
  const rcaOut = add(ro.o, mul(ro.out, 0.004));
  const rcaIn = hermite(rcaOut, ro.out, rightG[rcaJ], norm(sub(rightG[rcaJ + 1], rightG[Math.max(0, rcaJ - 1)])),
    Math.max(3, Math.round(len(sub(rightG[rcaJ], rcaOut)) / 0.003)));
  const rca = [rSinus, ro.o, rcaOut, ...rcaIn.slice(1, -1), ...seg(rightG, rcaJ, nRca)];
  const rcaV: Vessel = { id: 'cor_rca', l: 'cardio_rca', t: 'artery_lumen', sys: 'arteries_small', pts: rca, r: rca.map((_, i) => (i < 2 ? 0.0019 : 0.0017 - (0.0004 * (i - 2)) / Math.max(1, rca.length - 3))), smooth: 3, conn: ['aorta_root'] };
  vessels.push(rcaV);
  // fat bed of the proximal RCA: on its smooth course the artery bridges the cleft between the aortic
  // root and the right auricle before it reaches the groove (centre up to 6.6 mm above the surface over
  // s = 11–37 mm; it hung free like a hose). Anatomically it runs embedded in the fat of the right AV
  // groove, so the cleft beneath it is filled with fat: at every sample of its centreline (s = 6–46 mm,
  // where the centre is outside the body) a column from the centre down to 1 mm inside the surface point
  // below it, as a tube (centre half-way, radius half the column), smoothed (moving average, 6 passes;
  // every third sample, Catmull-Rom), its ends sunk into the body, and blended into the body (k 3 mm).
  // The artery lies half-sunk in it (the ring of its outer wall 33–54 % in the body over s = 9–39 mm).
  {
    const sm = vesselSamples(rcaV);
    const C: V3[] = [], R: number[] = [];
    let s = 0;
    for (let i = 0; i < sm.p.length; i++) {
      if (i > 0) s += len(sub(sm.p[i], sm.p[i - 1]));
      if (s < 0.006 || s > 0.046) continue;
      const p = sm.p[i], q = f.project(p), n = f.grad(q);
      if (dot(sub(p, q), n) <= 0) continue; // centre in the body already
      const q1 = sub(q, mul(n, 0.001));
      C.push(lerp(q1, p, 0.5)); R.push(Math.max(0.0008, len(sub(p, q1)) / 2));
    }
    if (C.length >= 4) {
      let Cs = C, Rs = R;
      for (let k = 0; k < 6; k++) {
        Cs = Cs.map((c, i) => (i === 0 || i === Cs.length - 1 ? c : mul(add(add(Cs[i - 1], c), Cs[i + 1]), 1 / 3)));
        Rs = Rs.map((r, i) => (i === 0 || i === Rs.length - 1 ? r : (Rs[i - 1] + r + Rs[i + 1]) / 3));
      }
      const nE = Cs.length - 1;
      for (const [i, w] of [[0, 1], [1, 0.5], [nE, 1], [nE - 1, 0.5]] as [number, number][]) {
        Cs[i] = sub(Cs[i], mul(f.grad(f.project(Cs[i])), Rs[i] * w)); Rs[i] *= 1 - 0.5 * w;
      }
      const keep = Cs.map((_, i) => i).filter((i) => i % 3 === 0 || i === nE);
      fat.push(S.tube(keep.map((i) => Cs[i]), keep.map((i) => Rs[i]), { smooth: 8, t: 'epicardial_fat', l: 'cardio_coronary_sulcus' }));
    }
  }
  const pda = liftAll(g.post, H * 0.9);
  if (pda.length >= 2) {
    pda.unshift(...liftAll(seg(g.avRight, nRca - 1, g.avRight.length), H * 0.9));
    solids.push(tubeDive(pda, pda.map((_, i) => 0.0023 - (0.0015 * i) / Math.max(1, pda.length - 1)), { t: 'artery', l: 'cardio_pda' }));
  }
  // acute marginal branch along the inferior border of the RV
  const amI = Math.round(rightG.length * 0.45);
  if (rightG[amI]) {
    const s = rightG[amI];
    const target = add(add(RVc, mul(L, 0.03)), mul(SD, 0.03));
    const dir = norm(perp(sub(target, s), f.grad(s)));
    solids.push(tubeDive([lift(s, 0.0016), lift(add(s, mul(dir, 0.02)), 0.0012), lift(add(s, mul(dir, 0.038)), 0.0011)], [0.0015, 0.0011, 0.0008], { t: 'artery', l: 'cardio_am' }));
  }

  // ── cardiac veins (solid): great cardiac vein → coronary sinus → RA; middle cardiac vein ──
  const side = (pts: V3[], off: number) => pts.map((p, i) => {
    const t = norm(sub(pts[Math.min(pts.length - 1, i + 1)], pts[Math.max(0, i - 1)]));
    const n = f.grad(p);
    return lift(add(p, mul(norm(cross(n, t)), off)), 0.0016);
  });
  const gcvAnt = side(seg(g.ant, 1, g.ant.length).reverse(), -0.0042);
  const gcvLeft = side(seg(g.avLeft, 0, Math.round(g.avLeft.length * 0.5)), 0.0042);
  const gcv = [...gcvAnt, ...gcvLeft];
  // the veins begin as threads emerging from the myocardium near the apex
  // (it rides higher on the surface than the arteries — a vein half out of the groove fat, ≥ 1.6 mm in
  // radius — so it shows along the whole sulcus, not as a short spindle next to the LAD)
  if (gcv.length >= 2) solids.push(tubeDive(gcv, gcv.map((_, i) => 0.0016 + (0.0008 * i) / Math.max(1, gcv.length - 1)), { t: 'vein', l: 'cardio_gcv' }, true, { cap0: 0.8, cap: 0.6 }));
  const csPts = side(seg(g.avLeft, Math.round(g.avLeft.length * 0.5) - 1, g.avLeft.length), 0.0045);
  if (csPts.length >= 4) {
    // Opens into the RA through the nearest part of its wall — the lower septal wall, medial to the IVC
    // opening and below the tricuspid orifice — crossing it squarely. The last ≈ 1.5 cm of the sinus is
    // a lumen (veins) opening there — its ostium is seen from inside the RA —, the rest a solid vein
    // ending just outside the atrial wall.
    // (the wall point is found from the end of the groove line, at the crux; the sinus itself turns
    // into the atrium from the point before it, so its course has no hairpin there)
    const wall = fRA.project(csPts.pop()!, 12);
    const u = mul(fRA.grad(wall), -1); // into the RA
    const n = csPts.length;
    csPts.push(sub(wall, mul(u, 0.001)));
    solids.push(S.tube(csPts, csPts.map((_, i) => 0.0024 + (0.0018 * i) / Math.max(1, csPts.length - 1)), { smooth: 3, t: 'vein', l: 'cardio_cs' }));
    const cs = [add(wall, mul(norm(sub(wall, csPts[n - 1])), 0.0035)), wall, lerp(wall, csPts[n - 1], 0.5), csPts[n - 1], csPts[n - 2]];
    vessels.push({ id: 'cor_cs', l: 'cardio_cs', t: 'vein_lumen', sys: 'veins', pts: cs, r: [0.0030, 0.0030, 0.0027, 0.0024, 0.0022], smooth: 3, conn: ['RA'] });
  }
  const mcv = side(seg(g.post, 1, g.post.length), 0.0040).reverse();
  if (mcv.length >= 2 && csPts.length) {
    mcv.push(csPts[csPts.length - 2] ?? csPts[0]);
    solids.push(tubeDive(mcv, mcv.map((_, i) => 0.0010 + (0.0012 * i) / Math.max(1, mcv.length - 1)), { t: 'vein', l: 'cardio_mcv' }, true));
  }

  // the flight path follows the smoothed lumen centrelines (the tubes are Catmull-Rom curves)
  // (through the left arm of the division; it ends ≈ 57 mm into the LAD, where the lumen is still
  // ≥ 1.1 mm: the beating heart squeezes the mid LAD to ≈ 0.53 of its rest calibre at the peaks of the
  // cycle, and the path keeps ≥ 0.58 mm of clearance there)
  const vs = (id: string) => vesselSamples(vessels.find((v) => v.id === id)!);
  const ladP = vs('cor_lad');
  const ladEnd = ladP.r.findIndex((r) => r < 0.0011);
  const path = [add(AV, mul(AVn, 0.008)), lSinus, ...vs('cor_lmca').p.slice(1), ...vs('cor_lca_fork_d').p.slice(1),
    ...ladP.p.slice(1, ladEnd > 1 ? ladEnd : undefined)];
  return { vessels, solids, fillets, fat, path };
}
