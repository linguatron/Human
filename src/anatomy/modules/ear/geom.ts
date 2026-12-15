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

/**
 * Internal acoustic meatus: from the fundus (medial to vestibule/cochlea) to the porus on the posterior face
 * of the petrous bone, about level (the porus 0.1 mm lower), medially and back.
 */
export const IAM = {
  fundus: rel(EAR.vestibule, -3.0, -4.6, 2.8),
  porus: rel(EAR.vestibule, -10.5, -4.7, -1.0),
};

/** Points every ≤ `step` (equal arc lengths) along the straight segment a → b, both ends included. */
function segment(a: V3, b: V3, step = mm(1.0)): V3[] {
  const n = Math.max(1, Math.ceil(len(sub(b, a)) / step));
  return Array.from({ length: n + 1 }, (_, i) => lerp3(a, b, i / n));
}

/** Points every ≤ `step` (equal arc lengths) along the cubic Bézier curve p0 (p1, p2) p3, both ends included. */
function bezier(p0: V3, p1: V3, p2: V3, p3: V3, step = mm(1.0)): V3[] {
  const N = 512;
  const d = Array.from({ length: N + 1 }, (_, i) => {
    const t = i / N, u = 1 - t;
    return add(add(mul(p0, u * u * u), mul(p1, 3 * u * u * t)), add(mul(p2, 3 * u * t * t), mul(p3, t * t * t)));
  });
  const s = [0];
  for (let i = 1; i <= N; i++) s.push(s[i - 1] + len(sub(d[i], d[i - 1])));
  const n = Math.ceil(s[N] / step);
  let j = 0;
  return Array.from({ length: n + 1 }, (_, k) => {
    const sk = (s[N] * k) / n;
    while (j < N - 1 && s[j + 1] < sk) j++;
    return lerp3(d[j], d[j + 1], Math.min(1, (sk - s[j]) / (s[j + 1] - s[j])));
  });
}

/**
 * Cerebellopontine angle (left; the right side is the mirror copy, ear.ts): the vestibulocochlear (VIII)
 * and facial (VII) nerves leave the porus and cross the cistern medially, back and up to their root zones
 * at the lateral end of the pontomedullary junction (nervous/brain.ts): VIII in the corner under the lower
 * border of the pons, in front of the lateral recess of the fourth ventricle and the flocculus; VII ≈ 3 mm
 * in front of and medial to it, at the lower border of the pons. The brainstem lies ≈ 9 mm higher than the
 * porus in this model (real: about level), so the nerves also rise, ≈ 25° (straight line porus → root:
 * 22°). In the meatus VII lies in the anterosuperior quadrant (`o7`), in a shallow groove of the VIII trunk
 * (cochlear part in front, vestibular parts behind: one trunk here); it stays anterosuperior to VIII across
 * the cistern and parts from it towards the brainstem, ≈ 1 mm in front of VIII at the root.
 *
 * VIII: straight through the meatus; from the porus a cubic Bézier curve (tangent-continuous) bends most
 * just past the porus (≤ 3.4° per mm, radius ≥ 17 mm; ≈ 27° over the first 10 mm), then runs on almost
 * straight (≤ 1.2° per mm) to its root zone, which it enters ≈ 8° from the surface normal (`n8`, measured:
 * the surface there faces down, out and forward), and on 1.4 mm under the surface, so that the root
 * merges into the brainstem without an end cap; it never sags below the porus. VII: the
 * cisternal VIII course shifted by an offset that turns smoothly from the groove at the porus (`o7`) to its
 * own root zone (rez7 − rez8), then 1.8 mm under the surface of the pons; straight in the meatus. The root
 * zones were measured on the brainstem (stemPoint(0.0200, 0.0065, 0.0120) and stemPoint(0.0190, 0.0090,
 * 0.0100)) and are kept as numbers: this file must not import the nervous module.
 */
export const CPA = (() => {
  /** meatus axis, pointing medially (out of the porus) */
  const axis = norm(sub(IAM.porus, IAM.fundus));
  const sup = norm(sub(Y, mul(axis, dot(Y, axis))));
  const ant = norm(sub(sub(Z, mul(axis, dot(Z, axis))), mul(sup, dot(Z, sup))));
  /** direction from the VIII trunk to the facial nerve in the meatus (anterosuperior quadrant) */
  const o7 = norm(add(sup, ant));
  const porus7 = off(IAM.porus, [o7, 1.6]);
  const fundus7 = off(IAM.fundus, [o7, 1.45]);
  /** VII in the meatus, 0.6 of the way to the fundus (then the labyrinthine segment, inner.ts FACIAL) */
  const lab7 = lerp3(porus7, fundus7, 0.6);
  const rez8: V3 = [0.0120, 1.6231, -0.0206];
  const rez7: V3 = [0.0100, 1.6230, -0.0179];
  /** outward normal of the brainstem surface at rez8 (measured) */
  const n8 = norm([0.48, -0.45, 0.75]);
  const sstep = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
  // VIII: fundus → porus → root zone → 1.4 mm under the surface; 2.1 → 2.4 mm thick in the meatus, 2.8 mm at the root
  const L = len(sub(IAM.porus, rez8));
  /** direction from the root zone out into the cistern: between the surface normal and the line to the porus */
  const e8 = norm(add(norm(sub(IAM.porus, rez8)), n8));
  const meatus8 = segment(IAM.fundus, IAM.porus);
  const cist8 = bezier(IAM.porus, off(IAM.porus, [axis, L * 350]), off(rez8, [e8, L * 350]), rez8);
  const p8 = [...meatus8, ...cist8.slice(1), ...segment(rez8, off(rez8, [e8, -1.4])).slice(1)];
  const iPorus8 = meatus8.length - 1, iRoot8 = iPorus8 + cist8.length - 1;
  const r8 = p8.map((_, i) => (i <= iPorus8 ? mm(1.05) + mm(0.15) * sstep(i / iPorus8) : mm(1.2) + mm(0.2) * sstep((i - iPorus8) / (iRoot8 - iPorus8))));
  // VII: 1.8 mm under its root zone → porus → lab7; 1.5 mm thick at the root, 1.4 at the porus, 1.25 in the meatus
  const n = cist8.length - 1, o0 = sub(porus7, IAM.porus), o1 = sub(rez7, rez8);
  const cist7 = cist8.map((p, k) => add(p, lerp3(o0, o1, sstep(k / n)))).reverse();
  const t7 = norm(sub(cist7[0], cist7[1]));
  const root7 = segment(add(rez7, mul(t7, mm(1.8))), rez7);
  const p7 = [...root7, ...cist7.slice(1), ...segment(porus7, lab7).slice(1)];
  const iR = root7.length - 1, iP = iR + cist7.length - 1, n7 = p7.length - 1;
  const r7 = p7.map((_, i) => (i <= iP ? mm(0.75) - mm(0.05) * sstep((i - iR) / (iP - iR)) : mm(0.7) - mm(0.08) * sstep((i - iP) / (n7 - iP))));
  return { axis, o7, porus7, fundus7, lab7, rez8, rez7, n8, p8, r8, iPorus8, iRoot8, p7, r7 };
})();

/** Unit vector helpers re-exported for builders. */
export { add, sub, mul, norm, cross, dot, len };
