/**
 * Eye geometry: key dimensions of the LEFT eye in an eye-local millimetre frame and helpers to
 * convert them to world coordinates. The right eye is produced by mirroring (S.mirrorX) the
 * finished SDF trees.
 *
 * Eye-local frame (left eye): origin = eyeball centre HEAD.eyeL, x = lateral (temporal, +X world),
 * y = up, z = forward (optical axis, +Z world). All numbers in this file are millimetres unless the
 * name says otherwise.
 *
 * Optics / anatomy used (adult emmetropic eye, rounded):
 *   globe radius 12, sclera 1 (inner radius 11), cornea: radius of curvature 7.8, thickness 0.55,
 *   visible diameter ≈ 11.8, apex 13.5 in front of the centre (sag ≈ 2.7 over the limbus);
 *   anterior chamber depth ≈ 3.2; lens 9 × 3.9 (front radius 8, back radius 5.4); pupil Ø 4;
 *   iris Ø 12; optic disc ≈ 4 mm nasal to the fovea (15° of visual angle ≈ 21° about the globe
 *   centre), Ø ≈ 1.7; macula Ø ≈ 4.4 with the fovea pit Ø ≈ 1.
 *
 * Landmark deviation (see report): HEAD comment puts the corneal apex at EYE_R + 2.5 mm = 14.5 mm.
 * With a 7.8 mm corneal curvature that would make the cornea ≈ 13 mm wide, so the apex is placed at
 * 13.5 mm (sag over the limbus ≈ 2.7 mm, corneal diameter ≈ 11.8 mm).
 */
import type { V3, M3, SdfNode } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, norm, cross, dot, len, frame } from '../../../sdf/math';
import { HEAD } from '../../landmarks';

export const mm = (v: number) => v * 0.001;

/** Eyeball centre (left). */
export const E: V3 = HEAD.eyeL;

/** Eye-local millimetres → world point. */
export const P = (x: number, y: number, z: number): V3 => [E[0] + x * 0.001, E[1] + y * 0.001, E[2] + z * 0.001];
/** World point → eye-local millimetres. */
export const toLocal = (p: V3): V3 => [(p[0] - E[0]) * 1000, (p[1] - E[1]) * 1000, (p[2] - E[2]) * 1000];

/**
 * Orbit apex (optic canal entrance) on the left, ≈ 2.5 mm above the eye centre, where the nervous
 * module's optic nerve starts. Same value as skeleton/skull.ts ORBIT_APEX_L (kept local to avoid a
 * cross-module import).
 */
export const ORBIT_APEX: V3 = [0.016, HEAD.eyeL[1] + 0.0025, 0.040];

export const G = {
  /** globe (scleral) outer radius */
  R: HEAD.eyeRadius * 1000,
  /** inner radius of the sclera (= retina surface) */
  Ri: HEAD.eyeRadius * 1000 - 1.0,
  /** cornea */
  apex: 13.5,
  rc: 7.8,
  cornT: 0.55,
  /** z of the cornea's sphere centre */
  get cz() { return this.apex - this.rc; },
  /** limbus (sclera ends, cornea starts) */
  limbR: 5.9,
  get limbZ() { return this.cz + Math.sqrt(this.rc * this.rc - this.limbR * this.limbR); },
  /** iris: front surface = sphere (0,0,irisCz) radius irisRf; thickness irisT; pupil radius */
  pupilR: 2.0,
  irisRootR: 5.95,
  irisT: 0.85,
  irisCz: -18.86,
  irisRf: 29.43,
  /** lens: biconvex, anterior pole z, front/back radii, equator */
  lensFront: 9.75,
  lensRa: 8.0,
  lensRp: 5.4,
  lensEqR: 4.5,
  get lensCa() { return this.lensFront - this.lensRa; },
  get lensBack() { return this.lensFront - (this.lensRa - Math.sqrt(this.lensRa ** 2 - this.lensEqR ** 2)) - (this.lensRp - Math.sqrt(this.lensRp ** 2 - this.lensEqR ** 2)); },
  get lensCp() { return this.lensBack + this.lensRp; },
  get lensEqZ() { return this.lensCa + Math.sqrt(this.lensRa ** 2 - this.lensEqR ** 2); },
  /** ora serrata (retina ends anteriorly) */
  oraZ: 4.8,
  /** anterior chamber outer radius (angle) */
  acR: 5.7,
};

/** z of the iris FRONT surface at radius r (mm). */
export function irisFrontZ(r: number): number {
  return G.irisCz + Math.sqrt(G.irisRf * G.irisRf - r * r);
}
/** z of the lens front surface at radius r (mm). */
export function lensFrontZ(r: number): number {
  return G.lensCa + Math.sqrt(G.lensRa * G.lensRa - r * r);
}

/**
 * Direction on the globe from gnomonic "fundus" coordinates (degrees) around the POSTERIOR pole:
 * u = temporal (lateral) angle, v = superior angle. (0,0) = posterior pole.
 */
export function fundusDir(uDeg: number, vDeg: number): V3 {
  return norm([Math.tan((uDeg * Math.PI) / 180), Math.tan((vDeg * Math.PI) / 180), -1]);
}

/**
 * Fovea centre and optic disc centre (fundus coordinates, degrees about the globe centre).
 * The disc lies ≈ 4 mm nasal (medial, −X for the left eye) and slightly above the fovea; the fovea
 * is ≈ at the posterior pole, a little temporal and inferior.
 */
export const FUNDUS = {
  fovea: [1.5, -1.0] as [number, number],
  disc: [-20.0, 1.5] as [number, number],
};

/** Eye-local direction → world point at radius rho (mm) from the centre. */
export const onGlobe = (d: V3, rho: number): V3 => P(d[0] * rho, d[1] * rho, d[2] * rho);

/**
 * Direction on the globe from polar angle `theta` (deg from the ANTERIOR pole) and meridian
 * azimuth `phi` (deg; 0 = up, 90 = lateral, 180 = down, 270 = medial).
 */
export function globeDir(thetaDeg: number, phiDeg: number): V3 {
  const t = (thetaDeg * Math.PI) / 180, f = (phiDeg * Math.PI) / 180;
  return [Math.sin(t) * Math.sin(f), Math.sin(t) * Math.cos(f), Math.cos(t)];
}

/**
 * Ellipsoid whose distance estimate never undercuts its bounding box (see ear/geom.ts `ellip`):
 * max(approximate ellipsoid distance, exact oriented-box distance) keeps BVH culling consistent
 * for flat ellipsoids.
 */
export function ellip(c: V3, r: V3, o?: { t?: string; l?: string; m?: M3 }): SdfNode {
  return S.inter(S.ellipsoid(c, r, o), S.box(c, r, o));
}

/** Orthonormal frame with local Z = zDir and local Y ≈ yHint (rows = local axes, world→local). */
export function frameZY(zDir: V3, yHint: V3): M3 {
  const ez = norm(zDir);
  let ey = sub(yHint, mul(ez, dot(yHint, ez)));
  if (len(ey) < 1e-9) ey = Math.abs(ez[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  ey = norm(sub(ey, mul(ez, dot(ey, ez))));
  const ex = cross(ey, ez);
  return frame(ex, ey, ez);
}

export { add, sub, mul, norm, cross, dot, len };
