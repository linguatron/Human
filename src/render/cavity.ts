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
}

const EYE_APEX = HEAD.eyeRadius + CAVITY.eyeApex;

/** Shared by every tissue and micro material (same objects). */
export const CAVITY_UNIFORMS: CavityUniforms = {
  uTsCavity: { value: new THREE.Vector4() },
  uTsCavityE: { value: new THREE.Vector4() },
  uTsCavityS: { value: new THREE.Vector4() },
  uTsEyeA: { value: new THREE.Vector4(HEAD.eyeL[0], HEAD.eyeL[1], HEAD.eyeL[2] + EYE_APEX, 0) },
  uTsEyeB: { value: new THREE.Vector4(HEAD.eyeR[0], HEAD.eyeR[1], HEAD.eyeR[2] + EYE_APEX, 0) },
};

const EYES = [HEAD.eyeL, HEAD.eyeR];

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/** Strength of the hull term for a state (and the current X-ray blend 0…1). */
export function hullStrength(state: Pick<AppState, 'insideness' | 'layers'>, xray: number): number {
  if (!state.layers.body) return 0;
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

const tmp = new THREE.Vector3();

/** Copy CAVITY into the uniforms (live-tunable) and set the hull-term strength. */
export function setCavityConstants(hull: number): void {
  const U = CAVITY_UNIFORMS, C = CAVITY;
  U.uTsCavity.value.set(C.start, C.aperture, C.fadeStart, Math.max(C.fadeEnd, C.fadeStart + 1e-4));
  U.uTsCavityE.value.set(C.eyeStart, C.eyeAperture, C.eyeFadeStart, Math.max(C.eyeFadeEnd, C.eyeFadeStart + 1e-4));
  U.uTsCavityS.value.set(C.residual, hull, HEAD.eyeRadius - C.eyeInset + C.eyeBand, Math.max(C.directPow, 0));
}
setCavityConstants(0);

/** Per frame: constants and the gating strengths. */
export function updateCavity(camera: THREE.Camera, state: AppState, xray: number): void {
  camera.getWorldPosition(tmp);
  const s = state.effectiveScale;
  const a = eyeStrength(0, tmp, s), b = eyeStrength(1, tmp, s);
  // inside an eyeball the camera is in a closed chamber (its front half lies outside the hull, so
  // insideness alone does not switch the hull term off): the lamp lights the globe from within
  setCavityConstants(hullStrength(state, xray) * Math.min(a, b));
  CAVITY_UNIFORMS.uTsEyeA.value.w = a;
  CAVITY_UNIFORMS.uTsEyeB.value.w = b;
}

/** Light kept at depth d (m) for parameters (start, aperture, fadeStart, fadeEnd) and residual. */
export function cavityTerm(d: number, p: THREE.Vector4, residual: number): number {
  const x = Math.max(d - p.x, 0);
  const a2 = p.y * p.y;
  return residual + (1 - residual) * (a2 / (a2 + x * x)) * (1 - smoothstep(p.z, p.w, d));
}

/**
 * JS reference of the shader factor (tests): light kept by a surface at world point p with hull
 * depth attribute aDepth, for the current uniform values.
 */
export function cavityFactor(aDepth: number, p: [number, number, number], U: CavityUniforms = CAVITY_UNIFORMS): number {
  const S = U.uTsCavityS.value;
  const hull = cavityTerm(Math.max(-aDepth, 0), U.uTsCavity.value, S.x);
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
uniform vec4 uTsCavity;
uniform vec4 uTsCavityE;
uniform vec4 uTsCavityS;
uniform vec4 uTsEyeA;
uniform vec4 uTsEyeB;
varying float vTsOcc;

// light kept at depth d below an opening (p: start, aperture, fadeStart, fadeEnd)
float tsCavityTerm( float d, vec4 p ) {
  float x = max( d - p.x, 0.0 );
  float a2 = p.y * p.y;
  return uTsCavityS.x + ( 1.0 - uTsCavityS.x ) * ( a2 / ( a2 + x * x ) ) * ( 1.0 - smoothstep( p.z, p.w, d ) );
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
  if ( uTsCavityS.y > 0.0 ) vTsOcc = mix( 1.0, tsCavityTerm( max( - aDepth, 0.0 ), uTsCavity ), uTsCavityS.y );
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
