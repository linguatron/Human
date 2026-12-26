/**
 * Cavity occlusion seen from OUTSIDE the body. OWNER: render agent.
 *
 * The renderer has no shadows: the studio lights reach every surface whatever lies in front of it,
 * so the inside of every opening read as if it were lit from within — an orange-red pupil (lit
 * fundus), a pink mouth gap, pale nostrils and ear canals. This module darkens surfaces by how deep
 * they lie in the body, as an ambient-occlusion-like visibility factor of the light that can reach
 * them through the opening:
 *
 *  - Hull depth: the per-vertex attribute `aDepth` (signed distance to the body hull in metres,
 *    clamped to ±0.05, negative inside; provided by meshing/) — a surface `d` below the skin keeps
 *    the view factor of an opening above it (see CAVITY), down to `residual`. The skin itself
 *    (d < start) and everything outside the hull (the cornea, the eyeball's front) are untouched.
 *    Without the attribute (older meshes) WebGL reads 0 → no darkening.
 *  - Orientation (`aOpen` = 2 + n·ĝ): a shallow surface inside an opening that faces away from it
 *    (the floor of a nostril vestibule, the lower edge of the ear-canal entrance) gets no outside
 *    light although it lies only 1–2 mm deep (see CAVITY.open*).
 *  - Back light (fragment shader, directional lights only): a light from behind the view reaches
 *    the head only where its macro shape (an ellipsoid fitted to the HEAD landmarks) faces the light,
 *    so the rim light no longer draws white streaks along inner contours of the face (see
 *    CAVITY.back*; tissueShader.ts TISSUE_DIR_AFTER).
 *  - Eyes: the front half of the eyeball sits OUTSIDE the hull (eyeball pocket), so the fundus is
 *    only ~6 mm "below the skin" by hull depth while it lies ~22 mm behind the pupil. Inside each
 *    globe (within the sclera) the depth behind the corneal apex along the optical axis (+Z) is used
 *    as well: iris and lens front (≤ 4 mm) keep their light, the fundus seen through the pupil goes
 *    black, the outside of the sclera is untouched.
 *
 * Gating (CPU, per frame, `updateCavity`):
 *  - hull term: only while the camera is outside the hull (fades out with state.insideness between
 *    `insideFade[0]` and `insideFade[1]`), with the body (skin) layer visible and X-ray off — with the
 *    skin hidden or translucent the inner organs are seen directly and must not be darkened;
 *  - eye term: only while the camera is outside that eyeball (fades out as it enters the globe);
 *    inside a globe the hull term is off as well (a closed chamber lit by the endoscope lamp).
 *
 * Applied in the vertex shader (smooth, cheap) to diffuse + specular + environment light of the
 * tissue chunks (all layers incl. glass deep inside, e.g. the eardrum at the end of a dark canal)
 * and of the micro-structure instances (per-instance `aDepth`).
 */
import * as THREE from 'three';
import { HEAD } from '../anatomy/landmarks';
import type { AppState } from '../app/state';
import { EYE_LOOK_UNIFORMS } from './eyeLook';

/**
 * Tuning constants (exported for tests / live tuning from the console). Light kept at depth d:
 *   residual + (1 − residual) · a² / (a² + x²) · (1 − smoothstep(fadeStart, fadeEnd, d)),
 *   x = max(d − start, 0)
 * — the view factor of a round opening of radius `a` seen from depth x below it (the share of the
 * outside light that still reaches the surface), faded to `residual` at depth (no light survives
 * the bends of a real cavity).
 */
export const CAVITY = {
  /** Hull term: depth (m) where darkening starts, aperture radius (m), fade to residual between fadeStart…fadeEnd (m). */
  start: 0.001,
  aperture: 0.003,
  fadeStart: 0.01,
  fadeEnd: 0.024,
  /** Light left at full depth (0…1). */
  residual: 0.012,
  /**
   * Extra power for DIRECT light (key / rim directional lights): it keeps factor^(1 + directPow)
   * in total. The view factor describes diffuse sky light; a directional light reaches a surface in
   * an opening only along the opening's axis, so the floor of the nostrils and of the ear-canal
   * entrance (2–5 mm deep, facing the key light) no longer reads brighter than the shadowed skin
   * around the opening. Shallow surfaces barely change (2 mm: 0.73 instead of 0.90). The camera
   * headlamp is off whenever the hull term is on (outside the body). 0 = like the ambient light.
   */
  directPow: 2,
  /** Fade of the hull term with state.insideness: full effect below [0], none above [1]. */
  insideFade: [0.05, 0.5] as [number, number],
  /**
   * Orientation term (per-vertex `aOpen` = 2 + n·ĝ, n = surface normal, ĝ = outward unit gradient of
   * the hull; meshing/chunkMesh.ts). Depth alone cannot tell which way a surface in an opening faces:
   * the floor of a nostril vestibule or the lower edge of the ear-canal entrance lies only 1–3 mm
   * deep but faces up into the body (n·ĝ < 0), towards the key light and the sky — a pale "pill"
   * where a dark opening should be. Light from outside reaches a surface through the opening, i.e.
   * roughly along ĝ, so a surface turned away from ĝ keeps only interreflected light: the hull term
   * is multiplied by smoothstep(openLo, openHi, n·ĝ), faded in with the depth between openDepth[0]
   * and openDepth[1] (skin, rims of the openings, lips and alae stay untouched) at openStrength.
   * A missing attribute (WebGL default 0 → aOpen < 0.5) or an unknown direction (exactly 2) has no
   * effect.
   */
  openLo: -0.1,
  openHi: 0.9,
  openDepth: [0, 0.0008] as [number, number],
  openStrength: 0.95,
  /**
   * Back-light occlusion by the head (outside; gated like the hull term). A light from behind the
   * view — the studio rim light — reaches a point of the head only near the silhouette: an inner
   * contour of the face (the side wall of an ala seen edge-on, lip and lid margins, the folds of the
   * auricle) lies in the head's own shadow, yet without shadows it got the rim light's grazing
   * specular, sharpened by the relief into white streaks (the alar groove at close range). Local
   * cues fail there (skin: depth 0, aOpen 3; the streak runs along the inflection between the convex
   * ala and the concave groove, curvature ≈ 0), the macro shape decides: the head is approximated by
   * an ellipsoid fitted to the HEAD landmarks; its outward normal n_m must face the light. Direct
   * light of a directional light is scaled by
   *   1 − backStrength · smoothstep(backView[0], backView[1], −L·V) · (1 − smoothstep(backMacro[0], backMacro[1], n_m·L))
   * inside the ellipsoid (fading out between headFade[0] and headFade[1] times its radii — the nose,
   * lips and auricles stand out of it — and below the chin between headBottom[1] and headBottom[0]
   * (y offset / y radius), so the neck, shoulders and the rest of the body are untouched). Lights
   * from the front (the key light: L·V > 0) are never affected. Diffuse and specular alike.
   */
  backStrength: 0.95,
  backView: [0.1, 0.4] as [number, number],
  backMacro: [-0.3, 0] as [number, number],
  headFade: [1.4, 1.65] as [number, number],
  headBottom: [-1.3, -1.0] as [number, number],
  /**
   * … and of the bare brain (the body hidden): its own ellipsoid (brainEllipsoid), this share of backStrength. The
   * rim light glinted ice-blue at the bottom of the sulci on the side turned away from it.
   */
  backBrain: 0.7,
  /**
   * In front of a nostril the opening is looked into by the lamp (lighting.ts LIGHT.otoscope): the light kept at
   * depth models the studio's light only, and is lifted by up to this share.
   */
  openingLift: 0.5,
  /**
   * Eye term (depth behind the corneal apex along the optical axis): start (behind the iris and the
   * lens front), aperture = pupil radius, fade.
   */
  eyeStart: 0.0055,
  eyeAperture: 0.002,
  eyeFadeStart: 0.01,
  eyeFadeEnd: 0.018,
  /** Corneal apex = eye centre + (0, 0, eyeRadius + eyeApex) (compiled into the shader). */
  eyeApex: 0.0025,
  /**
   * The eye term covers the INSIDE of the globe only (retina, vitreous, ciliary body: r ≤ eyeRadius −
   * eyeInset) and fades out over eyeBand, so the outer sclera stays lit when the eye is seen from
   * the side or behind (skin hidden). Compiled into the shader.
   */
  eyeInset: 0.0008,
  eyeBand: 0.0004,
  /** Camera distance outside the corneal sphere (× observer size, min eyeFadeMin m) over which the eye term fades in. */
  eyeFadeK: 1.0,
  eyeFadeMin: 0.0005,
};

type U<T> = { value: T };

export interface CavityUniforms {
  /** Hull term: start, aperture, fadeStart, fadeEnd (m). */
  uTsCavity: U<THREE.Vector4>;
  /** Eye term: start, aperture, fadeStart, fadeEnd (m). */
  uTsCavityE: U<THREE.Vector4>;
  /**
   * x: residual, y: hull-term strength (0…1), z: outer end of the eye-term fade (m from the eye
   * centre), w: extra power of the factor for direct light (CAVITY.directPow).
   */
  uTsCavityS: U<THREE.Vector4>;
  /** Corneal apex of each eye (world) + eye-term strength. */
  uTsEyeA: U<THREE.Vector4>;
  uTsEyeB: U<THREE.Vector4>;
  /** Orientation term: openLo, openHi, openDepth[0], openDepth[1] (see CAVITY). */
  uTsOpen: U<THREE.Vector4>;
  /** Orientation term strength (CAVITY.openStrength). */
  uTsOpenK: U<number>;
  /** Back-light occlusion: head ellipsoid centre (world) + strength (backStrength × hull gate). */
  uTsHeadC: U<THREE.Vector4>;
  /** Head ellipsoid: 1 / radii (x, y, z). */
  uTsHeadR: U<THREE.Vector4>;
  /** Back-light occlusion: backView[0], backView[1], backMacro[0], backMacro[1]. */
  uTsBack: U<THREE.Vector4>;
  /** Back-light occlusion: headFade[0], headFade[1], headBottom[0], headBottom[1]. */
  uTsBackF: U<THREE.Vector4>;
  /**
   * Opening term (scan mode, setScanOpenings): per opening the rim centre (world) + lateral radius (m, 0 =
   * none) and the inward axis (unit) + strength. MAX_OPENINGS entries.
   */
  uTsOpC: U<THREE.Vector4[]>;
  uTsOpD: U<THREE.Vector4[]>;
}

/** Openings of the opening term (scan mode: the nostrils and the ear canals). */
export const MAX_OPENINGS = 4;

/**
 * Head proxy for the back-light occlusion: an ellipsoid through the vertex and ≈ the menton (1.2 cm
 * below the soft-tissue pogonion), the face plane at the glabella (the nose, lips and chin stand on
 * it) and the ear-canal entrances (+4 mm). Centre (world), radii (m).
 */
export function headEllipsoid(
  H: Record<'vertex' | 'chin' | 'center' | 'earCanalEntryL' | 'earCanalEntryR' | 'glabella', readonly number[]> = HEAD,
): { c: [number, number, number]; r: [number, number, number] } {
  const top = H.vertex[1], bottom = H.chin[1] - 0.012;
  const cz = H.center[2];
  // (x: the midline between the ear canals — 0 in the atlas, the scan's own midline in S)
  return {
    c: [(H.earCanalEntryL[0] + H.earCanalEntryR[0]) / 2, (top + bottom) / 2, cz],
    // z: the face plane at the glabella, and the soft-tissue chin at most 5 % in front of it (the atlas chin
    // lies behind it; the scanned chin is more prominent)
    r: [Math.abs(H.earCanalEntryL[0] - H.earCanalEntryR[0]) / 2 + 0.004, (top - bottom) / 2, Math.max(H.glabella[2] - cz, (H.chin[2] - cz) / 1.05)],
  };
}
const HEAD_E = headEllipsoid();

/** The brain as an ellipsoid, from the same landmarks: under the vault, down to the skull base at the ear canals. */
function brainEllipsoid(H: Parameters<typeof headEllipsoid>[0] = HEAD): ReturnType<typeof headEllipsoid> {
  const top = H!.vertex[1] - 0.016, bottom = (H!.earCanalEntryL[1] + H!.earCanalEntryR[1]) / 2 - 0.01, cz = H!.center[2];
  return {
    c: [(H!.earCanalEntryL[0] + H!.earCanalEntryR[0]) / 2, (top + bottom) / 2, cz],
    r: [Math.abs(H!.earCanalEntryL[0] - H!.earCanalEntryR[0]) / 2 - 0.006, (top - bottom) / 2, H!.glabella[2] - cz - 0.015],
  };
}
/** The two proxies of the back-light occlusion: with the body's skin, without it (updateCavity). */
const BACK_E = { head: HEAD_E, brain: brainEllipsoid() };

const EYE_APEX = HEAD.eyeRadius + CAVITY.eyeApex;

/** Shared by every tissue and micro material (same objects). */
export const CAVITY_UNIFORMS: CavityUniforms = {
  uTsCavity: { value: new THREE.Vector4() },
  uTsCavityE: { value: new THREE.Vector4() },
  uTsCavityS: { value: new THREE.Vector4() },
  uTsEyeA: { value: new THREE.Vector4(HEAD.eyeL[0], HEAD.eyeL[1], HEAD.eyeL[2] + EYE_APEX, 0) },
  uTsEyeB: { value: new THREE.Vector4(HEAD.eyeR[0], HEAD.eyeR[1], HEAD.eyeR[2] + EYE_APEX, 0) },
  uTsOpen: { value: new THREE.Vector4() },
  uTsOpenK: { value: 0 },
  uTsHeadC: { value: new THREE.Vector4(HEAD_E.c[0], HEAD_E.c[1], HEAD_E.c[2], 0) },
  uTsHeadR: { value: new THREE.Vector4(1 / HEAD_E.r[0], 1 / HEAD_E.r[1], 1 / HEAD_E.r[2], 0) },
  uTsBack: { value: new THREE.Vector4() },
  uTsBackF: { value: new THREE.Vector4() },
  uTsOpC: { value: Array.from({ length: MAX_OPENINGS }, () => new THREE.Vector4(0, 0, 0, 0)) },
  uTsOpD: { value: Array.from({ length: MAX_OPENINGS }, () => new THREE.Vector4(0, 0, 1, 0)) },
};

/**
 * Opening term (scan mode): the hull term measures depth below the hull, but the scanned hull follows the
 * scan's opening collars into the nostrils and ear canals (a tube 5–7 mm deep, closed by a cap) — their
 * walls, the caps and the atlas lumen walls next to them all lie at hull depth ≈ 0 and were lit like the
 * open skin, the cap's shelf beside the darkened lumen wall: a lit step in the nostril vestibule. Inside
 * each opening the light kept also follows the depth along its axis from the rim (the same view factor,
 * CAVITY hull term), the smaller of the two wins; faded out laterally beyond ~ the opening's size.
 * Nothing set: no effect (the atlas).
 */
export function setScanOpenings(list: readonly { c: readonly number[]; D: readonly number[]; r: number }[]): void {
  const U = CAVITY_UNIFORMS;
  for (let i = 0; i < MAX_OPENINGS; i++) {
    const o = list[i];
    if (!o) { U.uTsOpC.value[i].set(0, 0, 0, 0); U.uTsOpD.value[i].set(0, 0, 1, 0); continue; }
    const L = Math.hypot(o.D[0], o.D[1], o.D[2]) || 1;
    U.uTsOpC.value[i].set(o.c[0], o.c[1], o.c[2], o.r);
    // (D points out of the opening: the inward axis is −D)
    U.uTsOpD.value[i].set(-o.D[0] / L, -o.D[1] / L, -o.D[2] / L, 1);
  }
}

/** Camera depth (m) along the opening's inward axis over which its term fades out (start, end). */
export const OPENING_CAMERA_FADE: [number, number] = [-0.001, 0.002];
/**
 * …and from this depth (m, outside) for a camera close to the opening's axis (within half its radius): a
 * flight straight into the opening. From −1 mm alone the lamp took over in the last second of the flight
 * into the nostril — the underside of the nose, lit only by the studio lights from above, and the dark
 * opening ahead filled the frame (mean ≈ 40 of 255) for ≈ 2 s. Only near the axis: «Путь пищи» passes the
 * nostril 7 mm off its axis on the way to the mouth.
 */
export const OPENING_APPROACH_FADE = -0.014;

/**
 * Strength of opening i's term for a camera at p: 1 outside, fading to 0 as the camera enters the opening
 * (within its lateral radius, depth OPENING_CAMERA_FADE along the axis; from OPENING_APPROACH_FADE near the axis). From inside the vestibule the
 * opening's own walls are what the camera looks at, lit by its lamp (as the atlas's carved vestibule is):
 * the light kept at depth from the rim models only the view from outside. Unset opening: 0.
 */
export function openingStrength(i: number, p: { x: number; y: number; z: number }, U: CavityUniforms = CAVITY_UNIFORMS): number {
  const c = U.uTsOpC.value[i], d = U.uTsOpD.value[i];
  if (!(c.w > 0)) return 0;
  const qx = p.x - c.x, qy = p.y - c.y, qz = p.z - c.z;
  const t = qx * d.x + qy * d.y + qz * d.z;
  const rho = Math.hypot(qx - t * d.x, qy - t * d.y, qz - t * d.z);
  const near = (1 - smoothstep(c.w, 1.5 * c.w, rho)) * smoothstep(OPENING_CAMERA_FADE[0], OPENING_CAMERA_FADE[1], t);
  const axial = (1 - smoothstep(0.5 * c.w, 0.75 * c.w, rho)) * smoothstep(OPENING_APPROACH_FADE, OPENING_CAMERA_FADE[1], t);
  return 1 - Math.max(near, axial);
}

/**
 * How far a point is inside one of the scan's openings (0 outside every opening, 1 well inside one):
 * 1 − openingStrength, largest over the openings. The vestibule of the nostril lies outside the scan
 * hull (insideness 0), yet it is a tunnel like any other: the lighting switches to the headlamp there
 * (lighting.ts insideFor) — the studio key and rim lights would otherwise reach its walls unshadowed.
 */
export function openingInside(p: { x: number; y: number; z: number }, U: CavityUniforms = CAVITY_UNIFORMS): number {
  let r = 0;
  for (let i = 0; i < MAX_OPENINGS; i++) if (U.uTsOpC.value[i].w > 0) r = Math.max(r, 1 - openingStrength(i, p, U));
  for (const o of LAMP_OPENINGS) r = Math.max(r, 1 - lampOpeningStrength(o, p));
  return r;
}

/**
 * An opening for the lighting switch only (scan mode, setScanLampOpenings): rim centre `c` (world), outward
 * axis `D`, lateral radius `r` (m), `approach` (m, < 0: outside the rim) — the depth along the axis from which a
 * camera close to the axis starts to count as inside —, and `depth` (m): beyond it (+1 cm) the opening ends
 * (a camera behind the head on the axis' extension is not in it).
 */
export interface LampOpening {
  c: readonly number[];
  D: readonly number[];
  r: number;
  approach: number;
  depth: number;
}

interface LampOpeningU { c: THREE.Vector3; d: THREE.Vector3; r: number; approach: number; depth: number }
const LAMP_OPENINGS: LampOpeningU[] = [];

/**
 * Openings that switch the lighting to the lamp (lighting.ts insideFor, studioSpecFor) and fade the hull term
 * out (updateCavity) like the scan openings of setScanOpenings, but without their per-surface term: the
 * mouth. The channel from the parted lips past the teeth to the oral cavity lies outside the scanned hull, as
 * a nostril vestibule does, but its walls are the atlas' lips, teeth and gums (no scan collar at hull depth
 * ≈ 0 to darken), and the light kept at depth along its axis would grey the teeth seen from outside.
 */
export function setScanLampOpenings(list: readonly LampOpening[]): void {
  LAMP_OPENINGS.length = 0;
  for (const o of list) {
    const d = new THREE.Vector3(-o.D[0], -o.D[1], -o.D[2]).normalize();
    LAMP_OPENINGS.push({ c: new THREE.Vector3(o.c[0], o.c[1], o.c[2]), d, r: o.r, approach: o.approach, depth: o.depth });
  }
}

/** Strength of a lamp opening's outside light for a camera at p (as openingStrength): 1 outside, 0 well inside. */
function lampOpeningStrength(o: LampOpeningU, p: { x: number; y: number; z: number }): number {
  const qx = p.x - o.c.x, qy = p.y - o.c.y, qz = p.z - o.c.z;
  const t = qx * o.d.x + qy * o.d.y + qz * o.d.z;
  const rho = Math.hypot(qx - t * o.d.x, qy - t * o.d.y, qz - t * o.d.z);
  const near = (1 - smoothstep(o.r, 1.5 * o.r, rho)) * smoothstep(OPENING_CAMERA_FADE[0], OPENING_CAMERA_FADE[1], t);
  const axial = (1 - smoothstep(0.5 * o.r, 0.75 * o.r, rho)) * smoothstep(o.approach, OPENING_CAMERA_FADE[1], t);
  return 1 - Math.max(near, axial) * (1 - smoothstep(o.depth, o.depth + 0.01, t));
}

const EYES: [number, number, number][] = [[HEAD.eyeL[0], HEAD.eyeL[1], HEAD.eyeL[2]], [HEAD.eyeR[0], HEAD.eyeR[1], HEAD.eyeR[2]]];

/**
 * The scan space (scan mode): the eye centres and the head ellipsoid are built from landmarks of the atlas
 * (P-space); `toS` maps them to the runtime space once at load and the ellipsoid is refitted to the mapped
 * landmarks (the scanned head's own proportions). The optical axis stays as authored (+z).
 */
export function placeCavityLandmarks(toS: (p: V3) => V3): void {
  const U = CAVITY_UNIFORMS;
  [HEAD.eyeL, HEAD.eyeR].forEach((e, i) => {
    const s = toS([e[0], e[1], e[2]]);
    EYES[i][0] = s[0]; EYES[i][1] = s[1]; EYES[i][2] = s[2];
    (i ? U.uTsEyeB : U.uTsEyeA).value.set(s[0], s[1], s[2] + EYE_APEX, 0);
  });
  const m = (p: readonly number[]): V3 => toS([p[0], p[1], p[2]]);
  const marks = {
    vertex: m(HEAD.vertex), chin: m(HEAD.chin), center: m(HEAD.center),
    earCanalEntryL: m(HEAD.earCanalEntryL), earCanalEntryR: m(HEAD.earCanalEntryR), glabella: m(HEAD.glabella),
  };
  BACK_E.head = headEllipsoid(marks);
  BACK_E.brain = brainEllipsoid(marks);
  setBackProxy(BACK_E.head);
}

function setBackProxy(E: ReturnType<typeof headEllipsoid>): void {
  const U = CAVITY_UNIFORMS;
  U.uTsHeadC.value.set(E.c[0], E.c[1], E.c[2], U.uTsHeadC.value.w);
  U.uTsHeadR.value.set(1 / E.r[0], 1 / E.r[1], 1 / E.r[2], 0);
}

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/** Strength of the hull term for a state (and the current X-ray blend 0…1). */
export function hullStrength(state: Pick<AppState, 'insideness' | 'layers'>, xray: number): number {
  return state.layers.body ? outsideStrength(state, xray) : 0;
}

/** 1 for a camera outside the hull, 0 inside or in the X-ray. */
function outsideStrength(state: Pick<AppState, 'insideness'>, xray: number): number {
  const f = 1 - smoothstep(CAVITY.insideFade[0], CAVITY.insideFade[1], state.insideness);
  return f * (1 - Math.min(Math.max(xray, 0), 1));
}

/** Strength of the eye term for eye i (0 = left, 1 = right) seen from camera position p. */
export function eyeStrength(i: number, p: THREE.Vector3, scale: number): number {
  const c = EYES[i];
  // outside the sphere through the corneal apex around the eye centre
  const r = Math.hypot(p.x - c[0], p.y - c[1], p.z - c[2]) - EYE_APEX;
  const w = Math.max(CAVITY.eyeFadeK * scale, CAVITY.eyeFadeMin);
  return smoothstep(0, w, r);
}

/** Depth (m) of point p behind the corneal apex of eye i along the optical axis (+Z); < 0 in front of it. */
export function eyeApexDepth(i: number, p: THREE.Vector3): number {
  return EYES[i][2] + EYE_APEX - p.z;
}

const tmp = new THREE.Vector3(), tmpD = new THREE.Vector3();

/** Distances (m) from a point just inside the rim over which openingAhead rises, and the cosines of the view's angle to it. */
const AHEAD_NEAR: [number, number] = [0.026, 0.010], AHEAD_FACE: [number, number] = [0.80, 0.97];
const ahead = { share: 0, at: 0 };

/**
 * The scan opening (nostril) the camera at p looks into along `dir` (unit) from close in front: share 0…1 and the
 * distance (m) to a point 3 mm inside its rim. Every frame's answer is the same object.
 */
export function openingAhead(p: THREE.Vector3, dir: THREE.Vector3, U: CavityUniforms = CAVITY_UNIFORMS): { readonly share: number; readonly at: number } {
  ahead.share = 0;
  for (let i = 0; i < MAX_OPENINGS; i++) {
    const c = U.uTsOpC.value[i], d = U.uTsOpD.value[i];
    if (!(c.w > 0)) continue;
    const x = c.x + 0.003 * d.x - p.x, y = c.y + 0.003 * d.y - p.y, z = c.z + 0.003 * d.z - p.z;
    const r = Math.max(Math.hypot(x, y, z), 1e-6);
    const k = (1 - smoothstep(AHEAD_NEAR[1], AHEAD_NEAR[0], r)) * smoothstep(AHEAD_FACE[0], AHEAD_FACE[1], (x * dir.x + y * dir.y + z * dir.z) / r);
    if (k > ahead.share) { ahead.share = k; ahead.at = r; }
  }
  return ahead;
}

/** Copy CAVITY into the uniforms (live-tunable) and set the strengths of the hull term and the back-light occlusion. */
export function setCavityConstants(hull: number, back = hull): void {
  const U = CAVITY_UNIFORMS, C = CAVITY;
  U.uTsCavity.value.set(C.start, C.aperture, C.fadeStart, Math.max(C.fadeEnd, C.fadeStart + 1e-4));
  U.uTsCavityE.value.set(C.eyeStart, C.eyeAperture, C.eyeFadeStart, Math.max(C.eyeFadeEnd, C.eyeFadeStart + 1e-4));
  U.uTsCavityS.value.set(C.residual, hull, HEAD.eyeRadius - C.eyeInset + C.eyeBand, Math.max(C.directPow, 0));
  U.uTsOpen.value.set(C.openLo, Math.max(C.openHi, C.openLo + 1e-3), C.openDepth[0], Math.max(C.openDepth[1], C.openDepth[0] + 1e-5));
  U.uTsOpenK.value = Math.min(Math.max(C.openStrength, 0), 1);
  U.uTsHeadC.value.w = Math.min(Math.max(C.backStrength, 0), 1) * back;
  U.uTsBack.value.set(C.backView[0], Math.max(C.backView[1], C.backView[0] + 1e-3), C.backMacro[0], Math.max(C.backMacro[1], C.backMacro[0] + 1e-3));
  U.uTsBackF.value.set(C.headFade[0], Math.max(C.headFade[1], C.headFade[0] + 1e-3), C.headBottom[0], Math.max(C.headBottom[1], C.headBottom[0] + 1e-3));
}
setCavityConstants(0);

/** Per frame: constants and the gating strengths. */
export function updateCavity(camera: THREE.Camera, state: AppState, xray: number): void {
  camera.getWorldPosition(tmp);
  const s = state.effectiveScale;
  const a = eyeStrength(0, tmp, s), b = eyeStrength(1, tmp, s);
  // inside an eyeball the camera is in a closed chamber (its front half lies outside the hull, so
  // insideness alone does not switch the hull term off): the lamp lights the globe from within
  // in a scan opening (a nostril, an ear canal) the camera sees the opening's walls by its lamp: the opening
  // term and the hull term fade out (the atlas lumen there lies deeper below the scanned hull than below the
  // atlas's own carved hull, and would be shaded as deep cavity)
  let op = 1;
  // (looked into by the lamp from outside as well)
  const lift = state.headlamp ? 1 - CAVITY.openingLift * openingAhead(tmp, camera.getWorldDirection(tmpD)).share : 1;
  for (let i = 0; i < MAX_OPENINGS; i++) {
    const k = CAVITY_UNIFORMS.uTsOpC.value[i].w > 0 ? openingStrength(i, tmp) * lift : 0;
    CAVITY_UNIFORMS.uTsOpD.value[i].w = k;
    if (CAVITY_UNIFORMS.uTsOpC.value[i].w > 0) op = Math.min(op, k);
  }
  for (const o of LAMP_OPENINGS) op = Math.min(op, lampOpeningStrength(o, tmp));
  const hull = hullStrength(state, xray) * Math.min(a, b) * op;
  setBackProxy(state.layers.body ? BACK_E.head : BACK_E.brain);
  setCavityConstants(hull, state.layers.body ? hull : CAVITY.backBrain * outsideStrength(state, xray));
  CAVITY_UNIFORMS.uTsEyeA.value.w = a;
  CAVITY_UNIFORMS.uTsEyeB.value.w = b;
  // the scan-mode eye look (eyeLook.ts) fades out like the eye term as the camera enters a globe
  EYE_LOOK_UNIFORMS.uTsEyeLc0.value.w = a;
  EYE_LOOK_UNIFORMS.uTsEyeLc1.value.w = b;
}

/** Light kept at depth d (m) for parameters (start, aperture, fadeStart, fadeEnd) and residual. */
export function cavityTerm(d: number, p: THREE.Vector4, residual: number): number {
  const x = Math.max(d - p.x, 0);
  const a2 = p.y * p.y;
  return residual + (1 - residual) * (a2 / (a2 + x * x)) * (1 - smoothstep(p.z, p.w, d));
}

/**
 * Orientation factor of a surface with attribute aOpen (2 + n·ĝ; < 0.5 = absent, exactly 2 =
 * unknown → 1) at depth d (m, ≥ 0) below the hull, for the uniform values.
 */
export function openTerm(aOpen: number, d: number, U: CavityUniforms = CAVITY_UNIFORMS): number {
  if (!(aOpen > 0.5) || aOpen === 2) return 1;
  const o = U.uTsOpen.value;
  const face = smoothstep(o.x, o.y, aOpen - 2);
  return 1 + (face - 1) * U.uTsOpenK.value * smoothstep(o.z, o.w, d);
}

type V3 = readonly [number, number, number];

/**
 * JS reference of the back-light occlusion (tests, tissueShader.ts TISSUE_FRAG_BACK_*): share of the
 * direct light of a directional light towards L (unit) kept at world point p seen along V (unit,
 * surface → camera), for the uniform values. 1 = untouched.
 */
export function backLightFactor(p: V3, L: V3, V: V3, U: CavityUniforms = CAVITY_UNIFORMS): number {
  const c = U.uTsHeadC.value, r = U.uTsHeadR.value, b = U.uTsBack.value, f = U.uTsBackF.value;
  if (!(c.w > 0)) return 1;
  const e = [(p[0] - c.x) * r.x, (p[1] - c.y) * r.y, (p[2] - c.z) * r.z];
  const k = c.w * (1 - smoothstep(f.x, f.y, Math.hypot(e[0], e[1], e[2]))) * smoothstep(f.z, f.w, e[1]);
  if (!(k > 0)) return 1;
  // outward normal of the ellipsoid: gradient of |e|², ∝ (p − c) / r²
  const g = [e[0] * r.x, e[1] * r.y, e[2] * r.z];
  const gl = Math.hypot(g[0], g[1], g[2]) || 1;
  const nl = (g[0] * L[0] + g[1] * L[1] + g[2] * L[2]) / gl;
  const back = smoothstep(b.x, b.y, -(L[0] * V[0] + L[1] * V[1] + L[2] * V[2]));
  return 1 - k * back * (1 - smoothstep(b.z, b.w, nl));
}

/**
 * JS reference of the shader factor (tests): light kept by a surface at world point p with hull
 * depth attribute aDepth (and orientation attribute aOpen, 0 = absent), for the current uniform values.
 */
export function cavityFactor(aDepth: number, p: [number, number, number], U: CavityUniforms = CAVITY_UNIFORMS, aOpen = 0): number {
  const S = U.uTsCavityS.value;
  const d = Math.max(-aDepth, 0);
  const hull = cavityTerm(d, U.uTsCavity.value, S.x) * openTerm(Math.fround(aOpen), d, U);
  let f = 1 + (hull - 1) * S.y;
  for (const e of [U.uTsEyeA.value, U.uTsEyeB.value]) {
    if (!(e.w > 0)) continue;
    const r = Math.hypot(p[0] - e.x, p[1] - e.y, p[2] - (e.z - EYE_APEX));
    const inGlobe = 1 - smoothstep(S.z - CAVITY.eyeBand, S.z, r);
    const eye = cavityTerm(e.z - p[2], U.uTsCavityE.value, S.x);
    f *= 1 + (eye - 1) * inGlobe * e.w;
  }
  return f;
}

/**
 * Vertex shader declarations. Needs `transformed` (local position) — computes its own world
 * position (instancing aware).
 */
export const CAVITY_VERT_PARS = /* glsl */ `
attribute float aDepth;
attribute float aOpen;
uniform vec4 uTsCavity;
uniform vec4 uTsCavityE;
uniform vec4 uTsCavityS;
uniform vec4 uTsEyeA;
uniform vec4 uTsEyeB;
uniform vec4 uTsOpen;
uniform float uTsOpenK;
uniform vec4 uTsOpC[ ${MAX_OPENINGS} ];
uniform vec4 uTsOpD[ ${MAX_OPENINGS} ];
varying float vTsOcc;

// orientation: aOpen = 2 + n.g (n: normal, g: outward hull gradient); < 0.5 = attribute absent,
// exactly 2 = direction unknown (no effect). A surface turned away from the outside (n.g < 0) inside
// an opening receives no outside light.
float tsOpenTerm( float o, float d ) {
  if ( o < 0.5 || o == 2.0 ) return 1.0;
  float face = smoothstep( uTsOpen.x, uTsOpen.y, o - 2.0 );
  return mix( 1.0, face, uTsOpenK * smoothstep( uTsOpen.z, uTsOpen.w, d ) );
}

// light kept at depth d below an opening (p: start, aperture, fadeStart, fadeEnd)
float tsCavityTerm( float d, vec4 p ) {
  float x = max( d - p.x, 0.0 );
  float a2 = p.y * p.y;
  return uTsCavityS.x + ( 1.0 - uTsCavityS.x ) * ( a2 / ( a2 + x * x ) ) * ( 1.0 - smoothstep( p.z, p.w, d ) );
}

// opening term (scan mode, setScanOpenings): light kept at depth along the opening's axis, for surfaces
// that do not face away from it (n: world normal; the outer skin of an ala beside the axis stays lit)
float tsOpeningTerm( vec3 p, vec3 n ) {
  float k = 1.0;
  for ( int i = 0; i < ${MAX_OPENINGS}; i ++ ) {
    vec4 c = uTsOpC[ i ];
    if ( c.w <= 0.0 ) continue;
    vec3 q = p - c.xyz;
    float t = dot( q, uTsOpD[ i ].xyz );
    if ( t <= 0.0 ) continue;
    vec3 rq = q - t * uTsOpD[ i ].xyz;
    float rho = length( rq );
    // (the axis ends with the opening: the nostrils' axes come out at the crown, 15 cm further on)
    float w = ( 1.0 - smoothstep( 0.7 * c.w, c.w, rho ) ) * ( 1.0 - smoothstep( 0.03, 0.05, t ) );
    if ( rho > 1e-6 ) w *= 1.0 - smoothstep( 0.2, 0.6, dot( n, rq ) / rho );
    if ( w <= 0.0 ) continue;
    k = min( k, mix( 1.0, tsCavityTerm( t, uTsCavity ), w * uTsOpD[ i ].w ) );
  }
  return k;
}

// eye term: inside the globe (within the sclera), depth behind the corneal apex (eye.xyz) along the
// optical axis (+Z); the eye centre lies TS_EYE_APEX behind the apex
const float TS_EYE_APEX = ${EYE_APEX.toFixed(5)};
const float TS_EYE_BAND = ${CAVITY.eyeBand.toFixed(5)};
float tsEyeTerm( vec4 eye, vec3 p ) {
  if ( eye.w <= 0.0 ) return 1.0;
  float r = length( p - vec3( eye.xy, eye.z - TS_EYE_APEX ) );
  float inGlobe = 1.0 - smoothstep( uTsCavityS.z - TS_EYE_BAND, uTsCavityS.z, r );
  return mix( 1.0, tsCavityTerm( eye.z - p.z, uTsCavityE ), inGlobe * eye.w );
}
`;

/** Vertex main (after project_vertex): the occlusion factor → vTsOcc. */
export const CAVITY_VERT_MAIN = /* glsl */ `
{
  vec4 tsWp = vec4( transformed, 1.0 );
#ifdef USE_INSTANCING
  tsWp = instanceMatrix * tsWp;
#endif
  tsWp = modelMatrix * tsWp;
  vTsOcc = 1.0;
  if ( uTsCavityS.y > 0.0 ) {
    float tsD = max( - aDepth, 0.0 );
    vTsOcc = mix( 1.0, tsCavityTerm( tsD, uTsCavity ) * tsOpenTerm( aOpen, tsD ), uTsCavityS.y );
    if ( uTsOpC[ 0 ].w > 0.0 ) {
      vec3 tsNw = normalize( ( vec4( transformedNormal, 0.0 ) * viewMatrix ).xyz );
      vTsOcc = min( vTsOcc, mix( 1.0, tsOpeningTerm( tsWp.xyz, tsNw ), uTsCavityS.y ) );
    }
  }
  vTsOcc *= tsEyeTerm( uTsEyeA, tsWp.xyz ) * tsEyeTerm( uTsEyeB, tsWp.xyz );
}
`;

export const CAVITY_FRAG_PARS = /* glsl */ `
varying float vTsOcc;
uniform vec4 uTsCavityS;
`;

/**
 * After lights_fragment_end (physical materials): direct light is occluded more strongly than the
 * ambient / environment light (CAVITY.directPow); CAVITY_FRAG_APPLY then darkens everything.
 */
export const CAVITY_FRAG_DIRECT = /* glsl */ `
if ( vTsOcc < 0.9999 && uTsCavityS.w > 0.0 ) {
  float tsDirOcc = pow( max( vTsOcc, 0.0 ), uTsCavityS.w );
  reflectedLight.directDiffuse *= tsDirOcc;
  reflectedLight.directSpecular *= tsDirOcc;
#ifdef USE_CLEARCOAT
  clearcoatSpecularDirect *= tsDirOcc;
#endif
#ifdef USE_SHEEN
  sheenSpecularDirect *= tsDirOcc;
#endif
}
`;

/** Before opaque_fragment: darken all reflected light (diffuse, specular, environment, clearcoat). */
export const CAVITY_FRAG_APPLY = /* glsl */ `
outgoingLight *= vTsOcc;
`;
