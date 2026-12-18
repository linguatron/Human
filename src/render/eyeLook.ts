/**
 * The eyes seen through the scan skin's lid fissures (scan mode, the default; `?skin=procedural` turns it off).
 *
 * The atlas eyeball is modelled for the inside tours: an iris of trabeculae, furrows and crypts a tenth of a
 * millimetre in size, a sclera with the atlas tissue's flat values. Seen from outside through the scanned lids
 * at close range it read as an embossed coin (the geometric relief, meshed a few cells per feature, under the
 * camera's headlamp) next to a flat white wedge of sclera, and through the scan's inner canthus — wider than
 * the globe — the grey orbit behind it showed (the scan's collar ends open; the atlas lids are body chunks,
 * not drawn while the scan skin covers the body).
 *
 * While the scan skin is drawn (uniform strength, App) and the camera is outside that eye (the cavity eye
 * term's fade), the tissue shader shades the front of each globe from its analytic shape instead
 * (EYE_LOOK_FRAG, after the relief):
 *  - iris (r < limbus, on the iris's front sphere): the smooth normal of that sphere; albedo from the tissue
 *    colour with fine radial streaks (the baked noise in polar coordinates), a lighter collarette, a dark
 *    limbal ring and the pigment ruff at the pupil (a light tissue there - the sclera's limbal sulcus - dark);
 *  - within the iris's reach but not facing forward (the anterior chamber's wall at the limbus, seen across the
 *    iris from the side): the iris's dark limbal edge (the cornea's refraction hides that wall in a real eye);
 *  - globe shell (sclera, conjunctiva): the sphere's normal; shaded towards the canthi (the globe turns away
 *    into the orbit), under the upper lid, with a pinkish conjunctival tint at the edges, a wetter film;
 *  - everything else in front of the globe's equator within reach of the fissure (orbit, fat, muscles, the
 *    medial gap): the dark pink of the caruncle and the conjunctival fornix.
 * Positions are in the eye's own frame: centre, optical axis and scale of the atlas eye mapped to S
 * (placeEyeLook), millimetres of the atlas eye (anatomy/modules/eye/geom.ts G).
 */
import * as THREE from 'three';
import { HEAD } from '../anatomy/landmarks';
import { NOISE_P } from './precision';

type U<T> = { value: T };

export interface EyeLookUniforms {
  /** x: strength (0 = off: the default atlas; scan mode: 1 while the scan skin is drawn, without X-ray). */
  uTsEyeLook: U<THREE.Vector4>;
  /** Eye centre (world) + strength of this eye (camera outside it), left / right. */
  uTsEyeLc0: U<THREE.Vector4>;
  uTsEyeLc1: U<THREE.Vector4>;
  /** Optical axis (unit, world) + metres per eye-local millimetre, left / right. */
  uTsEyeLz0: U<THREE.Vector4>;
  uTsEyeLz1: U<THREE.Vector4>;
}

export const EYE_LOOK_UNIFORMS: EyeLookUniforms = {
  uTsEyeLook: { value: new THREE.Vector4(0, 0, 0, 0) },
  uTsEyeLc0: { value: new THREE.Vector4(HEAD.eyeL[0], HEAD.eyeL[1], HEAD.eyeL[2], 0) },
  uTsEyeLc1: { value: new THREE.Vector4(HEAD.eyeR[0], HEAD.eyeR[1], HEAD.eyeR[2], 0) },
  uTsEyeLz0: { value: new THREE.Vector4(0, 0, 1, 0.001) },
  uTsEyeLz1: { value: new THREE.Vector4(0, 0, 1, 0.001) },
};

/** Apex of the atlas cornea in front of the eye centre (mm; eye/geom.ts G.apex): the axis is measured to it. */
const APEX_MM = 13.5;

/**
 * Place the eye frames: the atlas eye centres and their optical axes (+z) mapped by `toS` (W: P → S). The
 * axis and the scale come from the image of the corneal apex.
 */
export function placeEyeLook(toS: (p: [number, number, number]) => readonly number[]): void {
  const U = EYE_LOOK_UNIFORMS;
  [HEAD.eyeL, HEAD.eyeR].forEach((e, i) => {
    const c = toS([e[0], e[1], e[2]]);
    const a = toS([e[0], e[1], e[2] + APEX_MM * 1e-3]);
    const d = [a[0] - c[0], a[1] - c[1], a[2] - c[2]];
    const L = Math.hypot(d[0], d[1], d[2]) || 1;
    (i ? U.uTsEyeLc1 : U.uTsEyeLc0).value.set(c[0], c[1], c[2], 0);
    (i ? U.uTsEyeLz1 : U.uTsEyeLz0).value.set(d[0] / L, d[1] / L, d[2] / L, L / APEX_MM);
  });
}

/**
 * Per frame: the overall strength (0 = off) and each eye's (the camera outside it: cavity.ts eyeStrength,
 * so a flight into the globe keeps the atlas eye's own surfaces).
 */
export function updateEyeLook(on: number, left: number, right: number): void {
  const U = EYE_LOOK_UNIFORMS;
  U.uTsEyeLook.value.x = Math.min(Math.max(on, 0), 1);
  U.uTsEyeLc0.value.w = left;
  U.uTsEyeLc1.value.w = right;
}

/** Fragment declarations (after the tissue declarations: uses tsSlice and the camera split). */
export const EYE_LOOK_FRAG_PARS = /* glsl */ `
uniform vec4 uTsEyeLook;
uniform vec4 uTsEyeLc0;
uniform vec4 uTsEyeLc1;
uniform vec4 uTsEyeLz0;
uniform vec4 uTsEyeLz1;
`;

/**
 * After the relief (TISSUE_FRAG_NORMAL): replaces normal, albedo and wetness of the front of the globes and of
 * the recess around them. Not in the scan skin's own program, not in the glass (the cornea stays as it is).
 */
export const EYE_LOOK_FRAG = /* glsl */ `
#if ! defined( TS_SKIN ) && ! defined( TISSUE_GLASS )
if ( uTsEyeLook.x > 0.0 && gl_FrontFacing ) {
  for ( int tsEi = 0; tsEi < 2; tsEi ++ ) {
    vec4 tsC = tsEi == 0 ? uTsEyeLc0 : uTsEyeLc1;
    vec4 tsZ = tsEi == 0 ? uTsEyeLz0 : uTsEyeLz1;
    float tsS = tsC.w * uTsEyeLook.x;
    if ( tsS <= 0.0 ) continue;
    // eye-local millimetres (camera hi/lo split: exact at this scale)
    vec3 tsQ = ( ( uTsCamHi - tsC.xyz ) + ( uTsCamLo + vTsRel ) ) / tsZ.w;
    float tsD = length( tsQ );
    if ( tsD > 17.0 ) continue;
    float tsAz = dot( tsQ, tsZ.xyz );
    // only what lies in front of the globe's equator: the fissure's view
    if ( tsAz < 0.0 ) continue;
    vec3 tsUp = normalize( vec3( 0.0, 1.0, 0.0 ) - tsZ.y * tsZ.xyz );
    vec3 tsSide = cross( tsUp, tsZ.xyz );
    vec3 tsRad = tsQ - tsAz * tsZ.xyz;
    float tsR = length( tsRad );
    float tsYv = dot( tsRad, tsUp );
    vec3 tsNw = vec3( 0.0 );
    vec3 tsCol = diffuseColor.rgb;
    float tsWetE = tsWet;
    // world size of a pixel in eye millimetres (mip level of the streaks)
    float tsPxm = max( length( fwidth( vTsRel ) ) / tsZ.w, 1e-6 );
    // iris: front sphere (0, 0, -18.86) r 29.43 (eye/geom.ts), between the pupil and the limbus
    float tsIz = -18.86 + sqrt( max( 29.43 * 29.43 - tsR * tsR, 0.0 ) );
    if ( tsR < 6.05 && abs( tsAz - tsIz ) < 0.9 && dot( normal, normalize( mat3( viewMatrix ) * tsZ.xyz ) ) < 0.7 ) {
      // within the iris's reach but not facing forward: the anterior chamber's wall at the limbus (the sclera's
      // inner edge, the iris root), seen across the iris from the side. Shaded as the iris it took the sclera's
      // albedo and the iris streaks: a light, dashed, lens-like rim on the near side of the iris in 3/4 views.
      // In a real eye the cornea's refraction carries the iris up to the limbus: the iris's own dark limbal edge
      tsNw = normalize( tsQ + vec3( 18.86 ) * tsZ.xyz );
      tsCol = vec3( 0.04, 0.02, 0.012 );
      tsWetE = max( tsWet, 0.5 );
    } else if ( tsR < 6.05 && abs( tsAz - tsIz ) < 0.9 ) {
      tsNw = normalize( tsQ + vec3( 18.86 ) * tsZ.xyz );
      float tsTh = atan( dot( tsRad, tsSide ), dot( tsRad, tsUp ) ) * 0.15915494;
      // streaks: the noise's lattice around the circle (a whole number of tiles: no seam), stretched along r
      float tsCell = 6.2831853 * max( tsR, 0.5 ) / ${(2 * NOISE_P).toFixed(1)};
      float tsLod = max( log2( tsPxm / tsCell * TS_NOISE_R ) - 0.5, 0.0 );
      float tsF1 = tsSlice( vec2( tsTh * 2.0 + 0.13, tsR * 0.021 ), tsLod ).x;
      float tsF2 = tsSlice( vec2( tsTh + 0.57, tsR * 0.006 + 0.31 ), max( tsLod - 1.0, 0.0 ) ).x;
      float tsColl = exp( - pow( ( tsR - 3.4 ) / 0.45, 2.0 ) );
      float tsLimb = smoothstep( 4.7, 5.9, tsR );
      float tsRuff = 1.0 - smoothstep( 2.0, 2.35, tsR );
      vec3 tsB = diffuseColor.rgb;
      tsCol = tsB * ( 0.82 + 0.30 * tsF1 + 0.12 * tsF2 );
      // the streaks take the fragment's own tissue colour: within the iris's reach that is also the sclera's light
      // limbal sulcus (the globe's surface where the cornea joins it, a few cells wide in the mesh, seen through the
      // cornea from the side) - a thin, dashed light line along the near edge of the iris in 3/4 views. A light
      // tissue (luminance above the iris's ~0.06) here is the iris's dark limbal edge instead
      float tsOther = smoothstep( 0.15, 0.3, dot( tsB, vec3( 0.2126, 0.7152, 0.0722 ) ) );
      tsCol = mix( tsCol, tsB * vec3( 1.45, 1.22, 0.9 ), 0.45 * tsColl );
      tsCol *= 1.0 - 0.6 * tsLimb;
      tsCol = mix( tsCol, vec3( 0.012, 0.009, 0.008 ), tsRuff );
      tsCol = mix( tsCol, vec3( 0.04, 0.02, 0.012 ), tsOther );
      // a whisper of the streaks in the normal (no relief one could read as embossing)
      tsNw = normalize( tsNw + 0.05 * tsF1 * tsSide );
      tsWetE = max( tsWet, 0.5 );
    } else if ( abs( tsD - 12.0 ) < 0.8 ) {
      // globe shell (sclera / bulbar conjunctiva): the sphere
      tsNw = tsQ / tsD;
      float tsEdge = smoothstep( 5.5, 11.0, tsR );
      // under the lids: the upper lid's shadow, a little of the lower one's
      float tsLid = smoothstep( 1.0, 6.0, tsYv ) + 0.4 * smoothstep( - 3.0, - 7.0, tsYv );
      tsCol *= 0.9 * mix( 1.0, 0.5, tsEdge ) * ( 1.0 - 0.35 * tsLid );
      tsCol = mix( tsCol, tsCol * vec3( 1.0, 0.74, 0.7 ), 0.55 * tsEdge );
      // the limbus: a grey ring where the cornea joins the sclera (0.3: at 0.15 the sclera's cut edge around the
      // cornea read as a light rim beside the iris in 3/4 views)
      tsCol *= 1.0 - 0.3 * ( 1.0 - smoothstep( 5.9, 7.0, tsR ) );
      tsWetE = max( tsWet, 0.6 );
    } else if ( tsR > 4.0 || tsAz < 9.0 ) {
      // the recess around the globe seen through the fissure: caruncle / fornix
      tsCol = vec3( 0.24, 0.085, 0.075 ) * ( 0.75 + 0.25 * smoothstep( 17.0, 12.0, tsD ) );
      tsWetE = max( tsWet, 0.5 );
    } else {
      continue;
    }
    if ( dot( tsNw, tsNw ) > 0.0 ) normal = normalize( mix( normal, normalize( mat3( viewMatrix ) * tsNw ), tsS ) );
    diffuseColor.rgb = mix( diffuseColor.rgb, tsCol, tsS );
    tsWet = mix( tsWet, tsWetE, tsS );
    break;
  }
}
#endif
`;
