/**
 * The eyes seen through the scan skin's lid fissures (scan mode, the default; `?skin=procedural` turns it off).
 *
 * The atlas eyeball is modelled for the inside tours: an iris of trabeculae, furrows and crypts a tenth of a
 * millimetre in size, a sclera with the atlas tissue's flat values. Seen from outside through the scanned lids
 * it read as an embossed coin next to a flat white wedge, set some 4 mm behind the lids.
 *
 * While the scan skin is drawn (uniform strength, App) and the camera is outside that eye (the cavity eye
 * term's fade), an eyeball of its own therefore fills the fissure (skin/eyeballs.ts: meshes in the skin's
 * material), shaded here per fragment from its analytic shape in the eye's own frame (placeEyeLook: centre,
 * optical axis and scale of the atlas eye mapped to S; millimetres of the atlas eye):
 *  - the globe and the corneal sphere through the limbus; the iris (tsIris: fibres, collarette, crypts, furrows,
 *    limbal ring, pigment ruff) on a plane behind the cornea's refraction, the light the cornea focuses on it,
 *    the pupil breathing a little, tiny saccades; past the iris the dome is clear (nothing is drawn there);
 *  - the sclera with its veins, pinker towards the canthi, under the shade of the lids and lashes; the tear line
 *    along the lower lid, both from the measured distances to the lids;
 *  - the mirror of the studio in the cornea is a mesh of its own (skin/eyeballs.ts);
 *  - the atlas's own cornea, lens and pupil veil are faded out (the glass programs); what the atlas shows beside
 *    the eyeball is the dark pink of the conjunctival fornix.
 * As the camera comes to the cornea the eyeball settles back onto the atlas's own globe (eyeSettle), which takes
 * over inside.
 *
 * The same hook carries the living surface of the skin (skin/skinGlsl.ts SKIN_FRAG_SURFACE) and the fundus
 * (fundus.ts).
 */
import * as THREE from 'three';
import { HEAD } from '../anatomy/landmarks';
import { buildFundus, FUNDUS_FRAG, FUNDUS_FRAG_PARS, FUNDUS_UNIFORMS } from './fundus';
import { SKIN_FRAG_SURFACE } from './skin/skinGlsl';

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
  /** The vessels of the retina (fundus.ts). */
  uTsFundus: U<THREE.Texture>;
  uTsFundusOn: U<number>;
  /** Which way the scan's hair runs (skin/hairField.ts); null: unknown, the painted hair stays plain. */
  uTsHairDir: U<THREE.Texture | null>;
}

export const EYE_LOOK_UNIFORMS: EyeLookUniforms = {
  uTsEyeLook: { value: new THREE.Vector4(0, 0, 0, 0) },
  uTsEyeLc0: { value: new THREE.Vector4(HEAD.eyeL[0], HEAD.eyeL[1], HEAD.eyeL[2], 0) },
  uTsEyeLc1: { value: new THREE.Vector4(HEAD.eyeR[0], HEAD.eyeR[1], HEAD.eyeR[2], 0) },
  uTsEyeLz0: { value: new THREE.Vector4(0, 0, 1, 0.001) },
  uTsEyeLz1: { value: new THREE.Vector4(0, 0, 1, 0.001) },
  ...FUNDUS_UNIFORMS,
  uTsHairDir: { value: null },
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
  buildFundus();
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

/** The analytic eye (mm, centre at the origin, +z the line of sight): globe, limbus and corneal sphere through it. */
const R = 12, LIMB = 5.35, RC = 7.4;
const ZL = Math.sqrt(R * R - LIMB * LIMB), ZC = ZL - Math.sqrt(RC * RC - LIMB * LIMB);
/** Plane of the iris (mm in front of the centre): an anterior chamber some 3 mm deep. */
const ZI = 10.0;
const f = (v: number) => v.toFixed(4);
const v3 = (d: readonly number[]) => `vec3( ${d.map((x) => x.toFixed(2)).join(', ')} )`;

/**
 * The eye as the scanned lids hold it. They stand ~4 mm in front of the atlas globe, so the eyeball is moved
 * against them (mm, world axes); `gaze` turns the line of sight (radians: to the temple, up).
 */
export const EYE = {
  R, LIMB, RC, ZL, ZC, ZI,
  shiftL: [1.8, 1.0, 3.7] as const, shiftR: [-2.0, 0.3, 3.7] as const,
  /** The caruncle, a small mound in the inner corner: foot, half-widths and height (mm from the eye's centre, x to the temple). */
  carL: [-4.9, 0.9, 13.2] as const, carR: [-5.5, -0.2, 13.1] as const, carS: [1.75, 2.0, 1.55] as const,
  gaze: [0.05, 0.03] as const,
};

/**
 * Share of that move for a camera `d` mm from the atlas eye's centre: 1 from outside, 0 at the cornea, where the
 * flight into the eye meets the atlas's own globe.
 */
const SETTLE = [15.5, 20.5] as const;
export function eyeSettle(d: number): number {
  const t = Math.min(Math.max((d - SETTLE[0]) / (SETTLE[1] - SETTLE[0]), 0), 1);
  return t * t * (3 - 2 * t);
}

/** Fragment declarations (after the tissue declarations: uses tsSlice and the camera split). */
export const EYE_LOOK_FRAG_PARS = /* glsl */ `
uniform vec4 uTsEyeLook;
uniform vec4 uTsEyeLc0;
uniform vec4 uTsEyeLc1;
uniform vec4 uTsEyeLz0;
uniform vec4 uTsEyeLz1;

float tsEyeHash( float n ) { return fract( sin( n * 12.9898 ) * 43758.5453 ); }

// where the gaze rests: tiny saccades between fixations (radians; amplitude ~0.6 deg), alive but calm
vec2 tsEyeDrift( float t ) {
  float k = floor( t * 0.55 ), u = smoothstep( 0.0, 0.07, fract( t * 0.55 ) );
  vec2 a = vec2( tsEyeHash( k ), tsEyeHash( k + 17.0 ) ), b = vec2( tsEyeHash( k + 1.0 ), tsEyeHash( k + 18.0 ) );
  return ( mix( a, b, u ) - 0.5 ) * vec2( 0.022, 0.012 );
}

// iris stroma at radius r (mm), turn th (0..1), pixel size px (mm): albedo
vec3 tsIris( float r, float th, float px, float pupil ) {
  float cell = 6.2831853 * max( r, 1.0 ) / 64.0;
  float lod = max( log2( px / cell * TS_NOISE_R ), 0.0 );
  float slow = tsSlice( vec2( th + 0.37, 0.11 ), 0.0 ).x;
  // fibres run radially with a slight weave; three generations of them
  float w = 0.010 * tsSlice( vec2( th + 0.71, r * 0.020 ), max( lod - 1.0, 0.0 ) ).x;
  float a = tsSlice( vec2( th + w, r * 0.0065 + 0.21 ), lod ).x;
  float b = tsSlice( vec2( ( th + w ) * 2.0 + 0.43, r * 0.010 + 0.63 ), lod + 1.0 ).x;
  float c = tsSlice( vec2( ( th + 0.6 * w ) * 4.0 + 0.19, r * 0.016 + 0.37 ), lod + 2.0 ).x;
  float fib = 0.55 * ( 1.0 - abs( a ) * 2.2 ) + 0.45 * ( 1.0 - abs( b ) * 2.4 ) + 0.5 * c;
  // the collarette: a wavy ridge about a third of the way out
  float rc = pupil + 1.15 + 0.32 * slow + 0.20 * a;
  float inner = 1.0 - smoothstep( - 0.22, 0.22, r - rc );
  float ridge = exp( - pow2( ( r - rc ) / 0.24 ) );
  // crypts: lozenge gaps between the bundles, just outside the collarette
  float cr = tsSlice( vec2( th * 0.5 + 0.09, r * 0.018 + 0.77 ), max( lod - 1.0, 0.0 ) ).x;
  float crypt = smoothstep( 0.16, 0.42, cr ) * smoothstep( 0.05, 0.5, r - rc ) * ( 1.0 - smoothstep( 1.5, 2.3, r - rc ) );
  // contraction furrows: faint broken circles near the root
  float fur = ( exp( - pow2( ( r - 4.15 - 0.1 * slow ) / 0.07 ) ) + exp( - pow2( ( r - 4.62 + 0.1 * slow ) / 0.07 ) ) ) * smoothstep( - 0.1, 0.3, slow + 0.3 * cr );
  vec3 deep = vec3( 0.026, 0.011, 0.005 ), mid = vec3( 0.105, 0.046, 0.019 ), lite = vec3( 0.27, 0.135, 0.055 );
  vec3 col = mix( deep, mid, saturate( 0.25 + 0.85 * fib ) );
  col = mix( col, lite, saturate( fib - 0.45 ) * 0.9 );
  // the periphery greyer and cooler, the pupillary zone warmer and darker
  col = mix( col, col * vec3( 0.80, 0.92, 1.10 ), smoothstep( 3.2, 4.8, r ) );
  col = mix( col, col * vec3( 0.95, 0.68, 0.50 ), inner * 0.8 );
  col = mix( col, lite * ( 0.75 + 0.35 * fib ), 0.42 * ridge );
  col *= 1.0 - 0.72 * crypt;
  col *= 1.0 - 0.35 * fur;
  // the scanned person's eyes are dark brown (app/scanSpace.ts SCAN_TISSUE_OVERRIDES.iris)
  // (deeper from afar, where the fibres' dark gaps and the limbal ring fall under a pixel)
  col *= vec3( 0.62, 0.59, 0.60 ) * mix( 1.0, 0.66, smoothstep( 0.05, 0.35, px ) );
  // dark limbal ring and the pigment ruff round the pupil
  col = mix( col, vec3( 0.016, 0.010, 0.008 ), 0.95 * smoothstep( 4.20, 5.05, r + 0.10 * a ) );
  col = mix( col, vec3( 0.022, 0.010, 0.006 ), 1.0 - smoothstep( 0.04, 0.30, r - pupil + 0.05 * b ) );
  return col;
}
` + FUNDUS_FRAG_PARS;

/** The eyeball (skin program, the meshes of skin/eyeballs.ts: texture coordinate u < −1). */
const EYEBALL_FRAG = /* glsl */ `
if ( tsBall ) {
  bool tsLf = ( uTsCamHi.x + ( uTsCamLo.x + vTsRel.x ) ) > 0.0;
  vec4 tsC = tsLf ? uTsEyeLc0 : uTsEyeLc1;
  vec4 tsZ = tsLf ? uTsEyeLz0 : uTsEyeLz1;
  float tsSg = tsLf ? 1.0 : - 1.0;
  // the camera enters the eye: the atlas's own surfaces take over (a dissolve: this mesh is opaque)
  float tsS = tsC.w * uTsEyeLook.x;
  if ( tsS < 0.999 && fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) ) >= tsS ) discard;
  // eye millimetres from the atlas globe's centre (camera hi/lo split: exact at this scale)
  vec3 tsCamE = ( ( uTsCamHi - tsC.xyz ) + uTsCamLo ) / tsZ.w;
  vec3 tsQ = ( ( uTsCamHi - tsC.xyz ) + ( uTsCamLo + vTsRel ) ) / tsZ.w;
  float tsNear = smoothstep( ${f(SETTLE[0])}, ${f(SETTLE[1])}, length( tsCamE ) );
  vec3 tsSh = tsNear * ( tsLf ? ${v3(EYE.shiftL)} : ${v3(EYE.shiftR)} );
  vec2 tsDr = vec2( tsSg * ${f(EYE.gaze[0])}, ${f(EYE.gaze[1])} ) + tsEyeDrift( uTsTime );
  vec3 tsEz = normalize( tsZ.xyz + vec3( tsDr, 0.0 ) );
  vec3 tsEx = normalize( cross( vec3( 0.0, 1.0, 0.0 ), tsEz ) );
  vec3 tsEy = cross( tsEz, tsEx );
  vec3 tsP = tsQ - tsSh;
  vec3 tsRd = normalize( vTsRel );
  float tsPxm = max( length( fwidth( tsRd ) ) * length( tsQ - tsCamE ), 1e-5 );
  // the ray against the globe and the corneal sphere (from the closest approach: exact at any distance)
  float tsTa = - dot( tsP, tsRd );
  vec3 tsPa = tsP + tsTa * tsRd;
  float tsHa = ${f(R * R)} - dot( tsPa, tsPa );
  vec3 tsP2 = tsP - ${f(ZC)} * tsEz;
  float tsTb = - dot( tsP2, tsRd );
  vec3 tsPb = tsP2 + tsTb * tsRd;
  float tsHb = ${f(RC * RC)} - dot( tsPb, tsPb );
  float tsT = 1e9;
  bool tsCor = false;
  vec3 tsPh = tsP, tsNg = normalize( tsP );
  if ( tsHa > 0.0 ) {
    float h = sqrt( tsHa );
    vec3 p = tsPa - h * tsRd;
    if ( dot( p, tsEz ) <= ${f(ZL)} ) { tsT = tsTa - h; tsPh = p; tsNg = p / ${f(R)}; }
  }
  if ( tsHb > 0.0 ) {
    float h = sqrt( tsHb );
    vec3 p = tsPb - h * tsRd;
    if ( tsTb - h < tsT && dot( p, tsEz ) + ${f(ZC)} > ${f(ZL)} ) { tsT = tsTb - h; tsPh = p + ${f(ZC)} * tsEz; tsNg = p / ${f(RC)}; tsCor = true; }
  }
  // (the white follows its mesh, which falls back towards the temple)
  if ( ! tsCor ) { tsPh = tsP; tsNg = normalize( ( vec4( nonPerturbedNormal, 0.0 ) * viewMatrix ).xyz ); }
  vec3 tsPc = tsPh;                      // where the surface is entered (the lids' shade belongs to it)
  vec3 tsCol, tsNw = tsNg, tsNc = tsNg;
  float tsOc = 1.0, tsPup = 0.0, tsGlass = 0.0;
  if ( tsCor ) {
    // -- through the cornea to the iris: refracted from outside; close to it the ray straightens (the atlas
    // cornea does not refract), which also opens the clear chamber between the dome and the iris --
    vec3 tsRf = refract( tsRd, tsNg, mix( 1.0, 0.7485, smoothstep( 27.0, 40.0, length( tsCamE ) ) ) );
    float tsRz = dot( tsRf, tsEz );
    vec3 tsPl = tsPh + tsRf * ( ( ${f(ZL)} - dot( tsPh, tsEz ) ) / min( tsRz, - 1e-3 ) );
    float tsRl = length( vec2( dot( tsPl, tsEx ), dot( tsPl, tsEy ) ) );
    if ( tsRz > - 1e-3 || tsRl > ${f(LIMB)} ) {
      // out through the far side of the dome: the white behind it, or nothing
      float h2 = ${f(R * R)} - ( dot( tsPh, tsPh ) - pow2( dot( tsPh, tsRd ) ) );
      vec3 p = tsPh + ( - dot( tsPh, tsRd ) - sqrt( max( h2, 0.0 ) ) ) * tsRd;
      if ( h2 <= 0.0 || dot( p, tsEz ) > ${f(ZL)} || dot( p - tsPh, tsRd ) < 0.0 ) discard;
      tsPh = p; tsNg = p / ${f(R)}; tsNw = tsNg; tsNc = tsNg; tsCor = false;
    } else {
      vec3 tsPi = tsPh + tsRf * ( ( ${f(ZI)} - dot( tsPh, tsEz ) ) / tsRz );
      vec2 tsIv = vec2( dot( tsPi, tsEx ), dot( tsPi, tsEy ) );
      float tsRi = min( length( tsIv ), 5.6 );
      float tsPu = 1.75 + 0.05 * sin( uTsTime * 0.9 ) + 0.035 * sin( uTsTime * 2.3 + 1.0 );
      tsCol = tsIris( tsRi, atan( tsIv.y, tsIv.x ) * 0.15915494, tsPxm, tsPu );
      // the cornea focuses the key light onto the far side of the iris
#if NUM_DIR_LIGHTS > 0
      vec3 tsKw = ( vec4( directionalLights[ 0 ].direction, 0.0 ) * viewMatrix ).xyz;
      tsCol *= 1.0 + 0.95 * smoothstep( - 0.2, 1.0, dot( tsIv / 5.0, - vec2( dot( tsKw, tsEx ), dot( tsKw, tsEy ) ) * 1.3 ) );
#endif
      float tsPe = max( tsPxm, 0.05 );
      tsPup = 1.0 - smoothstep( tsPu - tsPe, tsPu + tsPe, tsRi );
      tsNw = tsEz; tsNc = tsEz;
      tsGlass = 1.0;
    }
  }
  {
    // -- sclera, and the limbus: the cornea's edge overlaps the white in a soft grey-brown zone --
    vec3 tsL = vec3( dot( tsPh, tsEx ), dot( tsPh, tsEy ), dot( tsPh, tsEz ) );
    float tsRs = length( tsL.xy );
    float tsWh = tsCor ? smoothstep( ${f(LIMB - 0.45)}, ${f(LIMB + 0.05)}, tsRs ) * 0.55 : 1.0 - 0.45 * ( 1.0 - smoothstep( ${f(LIMB)}, ${f(LIMB + 0.65)}, tsRs ) );
    float tsXt = tsSg * ( tsPh.x + tsSh.x );   // + towards the temple
    float tsCan = max( smoothstep( 4.6, 8.8, tsXt ), smoothstep( - 3.4, - 5.6, tsXt ) );
    vec3 tsWhite = mix( vec3( 0.86, 0.755, 0.665 ), vec3( 0.68, 0.43, 0.36 ), 0.60 * tsCan );
    // veins: tortuous, from the corners towards the cornea, in three calibres; each fades into the tint of what
    // it covers once it is thinner than a pixel
    vec2 tsUv = vec2( tsL.x, tsL.y ) + vec2( 0.0, 7.3 );
    vec2 tsWp = tsSlice( tsUv * 0.021 + 0.3, max( log2( tsPxm * 0.021 * 512.0 ), 0.0 ) ).yz * 0.16;
    float tsVe = 0.0;
    for ( int k = 0; k < 3; k ++ ) {
      float fq = k == 0 ? 0.0135 : k == 1 ? 0.029 : 0.062, wd = k == 0 ? 0.052 : k == 1 ? 0.036 : 0.024;
      vec2 q = ( tsUv + tsWp * ( k == 0 ? 2.2 : 1.2 ) ) * vec2( 0.55, 1.45 ) * fq + float( k ) * 0.37;
      vec3 n = tsSlice( q, max( log2( tsPxm * fq * 512.0 ) - 0.5, 0.0 ) );
      // (distance to the zero line of the noise, mm)
      float d = abs( n.x ) / max( length( n.yz * vec2( 0.55, 1.45 ) ) * fq / TS_NOISE_INV_P, 1e-3 );
      float w = max( wd, 0.55 * tsPxm );
      float gate = smoothstep( - 0.10, 0.25, tsSlice( q * 0.41 + 0.6, 1.0 ).x + 0.35 * tsCan );
      tsVe = max( tsVe, ( 1.0 - smoothstep( 0.2 * w, 1.4 * w, d ) ) * ( wd / w ) * gate * ( k == 0 ? 1.0 : k == 1 ? 0.8 : 0.6 ) );
    }
    tsVe *= smoothstep( ${f(LIMB + 0.3)}, ${f(LIMB + 2.6)}, tsRs ) * ( 0.45 + 0.55 * tsCan );
    tsWhite = mix( tsWhite, vec3( 0.50, 0.115, 0.085 ), 0.66 * tsVe );
    vec3 tsLimb = vec3( 0.115, 0.075, 0.055 );
    tsCol = tsCor ? mix( tsCol, tsWhite * 0.62, tsWh * tsWh ) : mix( tsLimb, tsWhite, smoothstep( ${f(LIMB - 0.35)}, ${f(LIMB + 0.70)}, tsRs ) );
    tsCol = mix( tsCol, vec3( 0.0012 ), tsPup );
  }
  // -- the outer corner: the scan's lids meet in a few straight edges there; the pink of the lids' lining runs out
  // over the white and hides them --
  float tsWe = 0.0;
  {
    float x = tsSg * ( tsP.x + tsSh.x ), e = min( ( - vMapUv.x - 2.0 ) * 20.0, vMapUv.y * 20.0 );
    tsWe = max( smoothstep( 8.6, 10.6, x ), 0.9 * smoothstep( 6.2, 8.6, x ) * ( 1.0 - smoothstep( 0.05, 0.75, e ) ) );
    tsCol = mix( tsCol, vec3( 0.55, 0.255, 0.195 ), 0.90 * tsWe );
  }
  // -- the caruncle in the inner corner: moist, pink, uneven --
  float tsCa = 0.0;
  {
    vec2 q = ( vec3( tsSg, 1.0, 1.0 ) * ( tsP + tsSh ) - ( tsLf ? ${v3(EYE.carL)} : ${v3(EYE.carR)} ) ).xy / ${v3(EYE.carS)}.xy;
    tsCa = 1.0 - smoothstep( 0.35, 1.1, dot( q, q ) );
    if ( tsCa > 0.0 ) {
      vec3 n3 = tsSlice( tsP.xy * 0.05, max( log2( tsPxm * 0.05 * 512.0 ), 0.0 ) );
      tsCol = mix( tsCol, vec3( 0.62, 0.265, 0.215 ) * ( 1.0 + 0.16 * n3.x ), tsCa );
      tsNw = tsNc = normalize( mix( tsNw, normalize( ( vec4( nonPerturbedNormal, 0.0 ) * viewMatrix ).xyz ) + 0.10 * vec3( n3.yz, 0.0 ), tsCa ) );
      tsPup *= 1.0 - tsCa; tsGlass *= 1.0 - step( 0.5, tsCa );
    }
  }
  // -- the lids over it (distances measured on the scan, mm): the shade under the upper lid and its lashes, a
  // little at the lower one, dark in the very line of contact --
  float tsUp = max( ( - vMapUv.x - 2.0 ) * 20.0, 0.0 ), tsLo = max( vMapUv.y * 20.0, 0.0 );
  tsOc = 0.40 + 0.60 * smoothstep( - 0.4, 2.8, tsUp );
  tsOc *= 0.70 + 0.30 * smoothstep( 0.0, 1.8, tsLo );
  tsOc *= 1.0 - 0.55 * ( 1.0 - max( tsCa, tsWe ) ) * exp( - min( tsUp, tsLo ) / 0.30 );
  {
    float x = tsSg * ( tsPc.x + tsSh.x );
    tsOc *= 1.0 - 0.30 * smoothstep( 7.0, 10.5, x ) - 0.12 * smoothstep( - 4.0, - 7.0, x );
  }
  tsOc = mix( tsOc, 0.92, 0.85 * tsCa );
  // the tear film gathers along the lower lid's edge: a thin bright line, broken here and there
  float tsTe = ( 1.0 - tsGlass * 0.3 ) * ( 1.0 - tsWe ) * exp( - pow2( ( tsLo - 0.17 ) / max( 0.09, 0.7 * tsPxm ) ) ) * min( 0.13 / max( 0.7 * tsPxm, 1e-4 ), 1.0 );
  tsCol = mix( tsCol, vec3( 0.50, 0.27, 0.23 ), 0.45 * ( 1.0 - smoothstep( 0.05, 0.45, tsLo ) ) );
  normal = normalize( mat3( viewMatrix ) * normalize( tsNw + 0.5 * tsTe * tsEy ) );
  // (the film's normal: TISSUE_FRAG_CLEARCOAT_NORMAL takes the middle of the two; over the white it is a little uneven)
  vec3 tsUn = tsGlass > 0.5 ? vec3( 0.0 ) : 0.10 * vec3( tsSlice( tsPh.xy * 0.055, max( log2( tsPxm * 0.055 * 512.0 ), 0.0 ) ).yz, 0.0 );
  nonPerturbedNormal = 2.0 * ( mat3( viewMatrix ) * normalize( tsNc + tsUn + 0.6 * tsTe * tsEy ) ) - normal;
#if NUM_DIR_LIGHTS > 0
  totalEmissiveRadiance += tsTe * ( 0.02 + 0.14 * smoothstep( 0.0, 0.4, tsSlice( vec2( tsPh.x * 0.02, 0.4 ), 0.0 ).x ) ) * directionalLights[ 0 ].color * ( 0.4 + 0.6 * smoothstep( 0.0, 2.5, tsUp ) );
#endif
  tsClsW = vec4( 0.0, 0.0, 1.0, 0.0 );
  diffuseColor.rgb = tsCol;
  // (the cornea's mirror is its own mesh: here only the dull stroma behind it; no light comes back from the pupil)
  tsWet = tsGlass > 0.5 ? 0.0 : 0.40;
  roughnessFactor = tsGlass > 0.5 ? 0.85 : 0.60;
  tsOccE = tsOc * ( 1.0 - 0.97 * tsPup );
}
`;

/**
 * After the relief (TISSUE_FRAG_NORMAL), in every tissue program. The occlusion of the later cavity and light
 * hooks is taken over by a local copy (the eye and the hair have their own).
 */
export const EYE_LOOK_FRAG = /* glsl */ `
float tsOccE = vTsOcc;
#define vTsOcc tsOccE
#ifdef TS_SKIN
#ifdef USE_MAP
bool tsBall = vMapUv.x < - 1.0;
#else
bool tsBall = false;
#endif
#endif
` + SKIN_FRAG_SURFACE + /* glsl */ `
#ifdef TISSUE_GLASS
float tsGlassE = uTsGlassWall;
#define uTsGlassWall tsGlassE
#endif
if ( uTsEyeLook.x > 0.0 ) {
#ifdef TS_SKIN
#ifdef USE_MAP
` + EYEBALL_FRAG + /* glsl */ `
#endif
#else
#ifndef TISSUE_GLASS
  {
    // teeth and tongue seen between the lips stand in their shade (the key light has no shadow here)
    vec3 tsMo = uTsCamHi + ( uTsCamLo + vTsRel );
    float tsMs = uTsEyeLook.x * smoothstep( 0.116, 0.108, tsMo.z ) * step( 0.05, tsMo.z ) * smoothstep( 0.045, 0.034, abs( tsMo.x ) ) * smoothstep( 0.024, 0.014, abs( tsMo.y - 1.545 ) );
    float tsMx = max( diffuseColor.r, max( diffuseColor.g, diffuseColor.b ) );
    // enamel: warm ivory, no steel-blue mirror of the room on it; deeper in the mouth the shade closes
    float tsEn = tsMs * smoothstep( 0.45, 0.68, min( diffuseColor.r, min( diffuseColor.g, diffuseColor.b ) ) / max( tsMx, 1e-3 ) ) * smoothstep( 0.25, 0.45, tsMx );
    diffuseColor.rgb = mix( diffuseColor.rgb, vec3( 0.80, 0.675, 0.505 ) * mix( vec3( 0.10, 0.055, 0.040 ), vec3( 1.0 ), smoothstep( 0.082, 0.103, tsMo.z ) ), tsEn );
    tsOccE = mix( tsOccE * ( 1.0 - 0.30 * tsMs ), 0.30 + 0.50 * smoothstep( 0.080, 0.104, tsMo.z ), tsEn );
    tsWet *= 1.0 - mix( 0.6, 0.80, tsEn ) * tsMs;
    roughnessFactor = mix( roughnessFactor, 0.55, tsEn );
  }
#endif
  for ( int tsEi = 0; tsEi < 2; tsEi ++ ) {
    vec4 tsC = tsEi == 0 ? uTsEyeLc0 : uTsEyeLc1;
    vec4 tsZ = tsEi == 0 ? uTsEyeLz0 : uTsEyeLz1;
    float tsS = tsC.w * uTsEyeLook.x;
    if ( tsS <= 0.0 ) continue;
    vec3 tsQ = ( ( uTsCamHi - tsC.xyz ) + ( uTsCamLo + vTsRel ) ) / tsZ.w;
    if ( dot( tsQ, tsQ ) > 340.0 ) continue;
#ifdef TISSUE_GLASS
    // the atlas' cornea, lens and pupil veil: the living eye has its own
    if ( dot( tsQ, tsQ ) < 289.0 ) tsGlassE *= 1.0 - tsS;
#else
    // what the atlas shows beside the eyeball: the dark pink of the fornix (its own globe only from inside)
    if ( dot( tsQ, tsZ.xyz ) > - 6.0 && pow2( abs( tsQ.x ) - 2.0 ) + pow2( 1.5 * ( tsQ.y - 1.0 ) ) < 150.0 ) {
      diffuseColor.rgb = mix( diffuseColor.rgb, vec3( 0.22, 0.075, 0.062 ), tsS );
      tsWet = mix( tsWet, 0.6, tsS );
      tsOccE = mix( tsOccE, 0.6, tsS );
      break;
    }
#endif
  }
#endif
}
` + FUNDUS_FRAG;
