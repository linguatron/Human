/**
 * Ear geometry: every key point / frame of the LEFT ear in world coordinates (metres).
 * The right ear is produced by mirroring (S.mirrorX) the finished SDF trees.
 *
 * Coordinate system: +X = body's left = LATERAL for the left ear, +Y up, +Z forward.
 * All numbers below that are written in millimetres are converted with `mm()`.
 *
 * Landmark deviations (see report): the brain envelope (temporal lobe) comes down to
 * y ≈ 1.633 above the labyrinth, so the vestibule is lowered by ~1.8 mm and the semicircular
 * canal cluster is moved postero-laterally/down from EAR.semicircular to keep every inner-ear
 * lumen ≥ 3 mm below brainEnvelope(). (Written when the ear sat 10 mm higher; since the face
 * proportion pass lowered the EAR landmarks with the eyes, the margin is ≈ 10 mm larger.)
 */
import type { V3, M3 } from '../../../sdf/types';
import { add, sub, mul, norm, cross, dot, frame, len } from '../../../sdf/math';
import { EAR, HEAD } from '../../landmarks';
import * as S from '../../../sdf/build';
import type { SdfNode } from '../../../sdf/types';

export const mm = (v: number) => v * 0.001;

/**
 * Ellipsoid whose distance estimate never undercuts its bounding box: the approximate ellipsoid
 * SDF can be far below the true distance for flat ellipsoids, which makes the evaluator's
 * bounding-box culling inconsistent (visible creases). max(approx, exact distance to its oriented
 * box) is still a lower bound of the true distance, and is consistent with culling.
 */
export function ellip(c: V3, r: V3, o?: { t?: string; l?: string; m?: M3 }): SdfNode {
  return S.inter(S.ellipsoid(c, r, o), S.box(c, r, o));
}

/** p + Σ dir·k (k in millimetres). */
export function off(p: V3, ...terms: [V3, number][]): V3 {
  let r: V3 = [p[0], p[1], p[2]];
  for (const [d, k] of terms) r = add(r, mul(d, k * 0.001));
  return r;
}

/** World point from a millimetre offset relative to p. */
export const rel = (p: V3, x: number, y: number, z: number): V3 => [p[0] + x * 0.001, p[1] + y * 0.001, p[2] + z * 0.001];

export const X: V3 = [1, 0, 0];
export const Y: V3 = [0, 1, 0];
export const Z: V3 = [0, 0, 1];

/** Orthonormal frame from two directions: local Z = zDir, local Y ≈ yHint. Rows = local axes. */
export function frameZY(zDir: V3, yHint: V3): { m: M3; ex: V3; ey: V3; ez: V3 } {
  const ez = norm(zDir);
  const ey = norm(sub(yHint, mul(ez, dot(yHint, ez))));
  const ex = cross(ey, ez);
  return { m: frame(ex, ey, ez), ex, ey, ez };
}

/** Rotate vector v around unit axis k by angle a (Rodrigues). */
export function rotate(v: V3, k: V3, a: number): V3 {
  const c = Math.cos(a), s = Math.sin(a);
  const kv = cross(k, v), kd = dot(k, v);
  return [
    v[0] * c + kv[0] * s + k[0] * kd * (1 - c),
    v[1] * c + kv[1] * s + k[1] * kd * (1 - c),
    v[2] * c + kv[2] * s + k[2] * kd * (1 - c),
  ];
}

// ─────────────────────────── eardrum (tympanic membrane) ───────────────────────────
/**
 * Eardrum: shallow cone. `c` = centre of the rim plane, `n` = lateral normal (points into the
 * canal; faces laterally, downwards and forwards, ~41° from the canal axis). The umbo (apex)
 * lies `depth` medial of the rim plane.
 */
export const DRUM = (() => {
  const c = EAR.eardrum;
  const n = norm([1, -0.7, 0.5]);
  const up = norm(add(Y, mul(n, -dot(Y, n))));
  const ant = cross(n, up); // in-plane anterior (points forward and medially)
  const R = mm(4.9);
  const depth = mm(1.9);
  /** half thickness of the membrane */
  const t = mm(0.3);
  /** half thickness of the overlap slab of the canal and tympanic lumens (inside drumCylinder only) */
  const eps = mm(1.5);
  const umbo = add(c, mul(n, -depth));
  /** Point on the membrane's lateral cone surface at in-plane offsets (mm). */
  const surf = (a: number, b: number): V3 => {
    const rho = Math.hypot(a, b) * 0.001;
    const d = depth * Math.max(0, 1 - rho / R);
    return add(add(add(c, mul(ant, a * 0.001)), mul(up, b * 0.001)), mul(n, -d));
  };
  return { c, n, up, ant, R, depth, t, eps, umbo, surf };
})();

// ─────────────────────────── external acoustic canal ───────────────────────────
/** Canal centreline (lateral → medial). Starts ~4.5 mm outside the skin in the concha. */
export const CANAL = (() => {
  const entry = HEAD.earCanalEntryL;
  const pts: V3[] = [
    rel(entry, 4.7, -0.1, -1.0), // in the concha air, outside the skin
    rel(entry, -0.5, 0.0, -0.1), // skin level
    rel(entry, -6.0, 1.8, -1.8), // cartilaginous part: medially, up and back
    rel(entry, -11.5, 2.2, -1.0), // isthmus
    rel(entry, -16.5, 1.1, 2.6), // bony part: forward and down
    DRUM.c,
    off(DRUM.c, [norm([-1, -0.05, 0.05]), 2.6]),
  ];
  const r = [mm(4.4), mm(4.0), mm(3.6), mm(3.2), mm(3.5), mm(3.45), mm(3.45)];
  return { pts, r };
})();

// ─────────────────────────── tympanic cavity ───────────────────────────
export const TYMP = {
  center: EAR.tympanic,
  meso: rel(EAR.tympanic, 0.6, -0.8, -0.3),
  epi: rel(EAR.tympanic, 4.0, 4.0, -1.4),
  hypo: rel(EAR.tympanic, 1.6, -5.9, 0.2),
  /** opening of the Eustachian tube (protympanum) */
  proto: EAR.eustachianTympanic,
  aditus: rel(EAR.tympanic, 5.0, 4.4, -6.6),
  antrum: rel(EAR.tympanic, 6.8, 3.8, -11.0),
};

// ─────────────────────────── ossicles ───────────────────────────
export const OSS = (() => {
  const { n, up, ant } = DRUM;
  const embed = DRUM.t + mm(0.45);
  // malleus handle along the membrane from the umbo up to the lateral process
  const umboM = off(DRUM.surf(0, -0.2), [n, -embed * 1000]);
  const lpSurf = DRUM.surf(0.9, 3.9);
  const latProc = off(lpSurf, [n, -(embed * 1000 - 0.15)]);
  const handleMid = off(DRUM.surf(0.45, 1.9), [n, -embed * 1000]);
  const head = off(DRUM.c, [up, 6.3], [n, -2.4], [ant, -0.4]);
  const neck = off(latProc, [up, 1.1], [n, -0.8]);
  const antProc = off(neck, [ant, 2.2], [n, -0.3]);
  // incus: body behind the malleus head, short process backwards, long process downwards
  const incBody = add(head, [mm(-0.5), mm(-0.3), mm(-2.3)]);
  const incShort = add(incBody, [mm(-0.3), mm(0.4), mm(-3.0)]);
  const lenticular = rel(EAR.tympanic, 1.6, -0.1, -3.6);
  const incLongTip = add(lenticular, [mm(0.9), mm(0.25), mm(-0.1)]);
  const incLongMid = add(lerp3(incBody, incLongTip, 0.5), [mm(0.25), 0, mm(-0.35)]);
  // stapes: head at the lenticular process, footplate in the oval window (lateral wall of the vestibule)
  const stHead = add(lenticular, [mm(-0.35), 0, 0]);
  const footplate = rel(EAR.tympanic, -2.1, -0.35, -3.3);
  return { umboM, latProc, handleMid, head, neck, antProc, incBody, incShort, incLongMid, incLongTip, lenticular, stHead, footplate };
})();

export function lerp3(a: V3, b: V3, t: number): V3 {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

// ─────────────────────────── inner ear ───────────────────────────
/** Vestibule: lowered 1.8 mm vs EAR.vestibule (brain clearance), centred on the oval window. */
export const VEST = (() => {
  // the oval window opens into the upper part of the vestibule's lateral wall
  const c: V3 = [OSS.footplate[0] - mm(2.15), OSS.footplate[1] - mm(1.2), OSS.footplate[2] + mm(0.2)];
  const r: V3 = [mm(1.55), mm(2.0), mm(2.7)];
  return { c, r };
})();

/** Oval window: channel from the vestibule's lateral wall to the tympanic cavity. */
export const OVAL = (() => {
  const c = OSS.footplate;
  return { c, halfLen: mm(0.75), r: mm(0.72) };
})();

/** Cochlea: conical spiral, axis forward-lateral-down from the base to the apex. */
export const COCH = (() => {
  // moved 2.5 mm laterally / 3.1 mm back / 1.1 mm up vs EAR.cochlea: basal turn next to the vestibule, promontory bulge
  const center = rel(EAR.cochlea, 3.0, 1.1, -3.1);
  const axis = norm([0.55, -0.28, 0.78]);
  const turns = 2.75;
  const rho0 = mm(3.5), rho1 = mm(0.7), H = mm(4.4), pz = 1.2, pr = 0.9;
  const r0 = mm(1.0), r1 = mm(0.6);
  const base = add(center, mul(axis, -H / 2 - mm(0.2)));
  // start direction: towards the round window region (postero-lateral-inferior)
  const toRW = norm(sub(rel(EAR.tympanic, -2.6, -3.4, -2.2), base));
  const e1 = norm(sub(toRW, mul(axis, dot(toRW, axis))));
  let e2 = cross(axis, e1);
  // winding direction: the basal turn must run forwards (towards +Z) from its start
  if (e2[2] < 0) e2 = mul(e2, -1);
  const at = (f: number): V3 => {
    const th = f * turns * 2 * Math.PI;
    const rho = rho0 + (rho1 - rho0) * Math.pow(f, pr);
    const z = H * (1 - Math.pow(1 - f, pz));
    return add(add(base, mul(axis, z)), add(mul(e1, rho * Math.cos(th)), mul(e2, rho * Math.sin(th))));
  };
  const radial = (f: number): V3 => {
    const th = f * turns * 2 * Math.PI;
    return add(mul(e1, Math.cos(th)), mul(e2, Math.sin(th)));
  };
  const tangent = (f: number): V3 => norm(sub(at(Math.min(1, f + 0.002)), at(Math.max(0, f - 0.002))));
  const rAt = (f: number) => r0 + (r1 - r0) * f;
  return { center, axis, turns, base, e1, e2, at, radial, tangent, rAt, r0, r1, H };
})();

/** Round window: on the basal end of the cochlea, opening postero-inferiorly into the tympanic cavity. */
export const RW = (() => {
  const onCoch = COCH.at(0.0);
  const dir = norm(sub(rel(EAR.tympanic, 0.0, -3.6, -2.6), onCoch));
  return { onCoch, dir };
})();

/**
 * Semicircular canals (explicit layout, mm offsets from the vestibule centre).
 * Planes: posterior canal ⟂ K (K = antero-lateral axis, parallel to the petrous ridge normal);
 * anterior and lateral canal planes are rotated about K (anterior canal leans postero-laterally by
 * `betaA` because the temporal lobe is lower medially; lateral canal tilts `betaL`, its posterior
 * arc lower, like the real ~20–30° tilt). A–P and L–P are exactly 90°, A–L = 90° − |betaA − betaL|.
 */
export interface CanalDef { center: V3; R: number; gap: number; entryAmp: V3; entryEnd: V3; apex?: V3 }
export const SCC_AXIS: V3 = norm([1, 0, 1]);
export const SCC_DEF = (() => {
  const betaA = -0.5, betaL = -0.36;
  const nA = rotate(norm([-1, 0, 1]), SCC_AXIS, betaA);
  const eA = rotate(Y, SCC_AXIS, betaA); // anterior canal apex direction
  const nL = rotate(Y, SCC_AXIS, betaL);
  const nP = SCC_AXIS;
  /** top of the common crus */
  const CC: V3 = [-1.0, 2.6, -2.2];
  return {
    betaA, betaL, nA, nL, nP, eA, CC,
    A: { center: [0.5, 3.0, -0.4], R: 2.45, gap: 0.95, entryAmp: [0.6, 1.5, 1.6], entryEnd: CC } as CanalDef,
    P: { center: [0.64, -0.75, -3.85], R: 2.8, gap: 0.95, entryAmp: [0.2, -1.2, -2.0], entryEnd: CC } as CanalDef,
    L: { center: [3.05, 3.4, -3.3], R: 2.2, gap: 1.0, entryAmp: [0.5, 1.7, 1.2], entryEnd: [0.9, 0.9, -2.4], apex: [0.95, 0, -0.3] } as CanalDef,
  };
})();
export const SCC = { r: mm(0.62), rAmp: mm(1.05) };

/** Internal acoustic meatus: from the fundus (medial to vestibule/cochlea) towards the brainstem. */
export const IAM = {
  fundus: rel(EAR.vestibule, -3.0, -4.6, 2.8),
  porus: rel(EAR.vestibule, -10.5, -7.2, -1.0),
  end: rel(EAR.vestibule, -16.5, -9.6, -4.2),
};

/** Unit vector helpers re-exported for builders. */
export { add, sub, mul, norm, cross, dot, len };
