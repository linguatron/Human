/**
 * GLSL injected into MeshPhysicalMaterial for tissue chunks (see materials.ts).
 *
 * Inputs (chunk geometry contract with meshing/):
 *   color  (vec3, linear rgb) → vertex colours (three's color chunks)
 *   aMat   (vec4: roughness, wetness 0..1, bump 0..1, patternId 0..8 per PATTERNS)
 *   aDepth (float: signed distance to the body hull, m, ±0.05, negative inside) → cavity occlusion
 *          seen from outside (cavity.ts); missing attribute reads 0 = no darkening
 *   aOpen  (float: 2 + n·ĝ, n = normal, ĝ = outward hull gradient; 0 = absent, exactly 2 = unknown)
 *          → orientation term of the cavity occlusion (cavity.ts)
 *
 * Light sets (define TS_LIGHTS, shaderUtil.ts): lights that are off are compiled out. Directional
 * lights from behind the view are occluded by a head proxy outside the body (cavity.ts CAVITY.back*).
 *
 * Procedural relief: world-anchored 3D gradient noise (analytic derivatives; lattice gradients from
 * a periodic 64³ table, precision.ts gradientTable — cheaper than hashing every corner) evaluated in
 * 2–3 octave bands whose frequency follows the distance to the camera
 * (features ≈ distance / uTsDetail), blended with a Hann window so detail keeps appearing as
 * the observer approaches without visible band switching. Bands below ~1.5 px per feature are
 * faded out (anti-aliasing, also handles grazing angles). See precision.ts for the hi/lo camera
 * split that keeps the lattice exact at micrometre scale.
 */
import { bindLightUniforms, ChunkPatcher, LIGHTS_BEGIN_SETS, LIGHTS_MAPS_SETS, LIGHTS_PARS_SCALE_FREE, patchVertexLogDepth, wrapDirectionalDirect } from './shaderUtil';
import { BAND_SKIP, GRAD_N } from './precision';
import { CAVITY_FRAG_APPLY, CAVITY_FRAG_DIRECT, CAVITY_FRAG_PARS, CAVITY_UNIFORMS, CAVITY_VERT_MAIN, CAVITY_VERT_PARS } from './cavity';

export interface TissueShaderOptions {
  /** Body layer: X-ray support (uTsXray). */
  xray?: boolean;
  /** Glass layer: Fresnel/specular-driven alpha. */
  glass?: boolean;
}

// ───────────────────────────── vertex ─────────────────────────────

export const TISSUE_VERT_PARS = /* glsl */ `
attribute vec4 aMat;
varying vec4 vTsMat;
varying vec3 vTsRel;
varying vec4 vTsPatA;
varying vec4 vTsPatB;
`;

export const TISSUE_VERT_MAIN = /* glsl */ `
vTsMat = aMat;
#if defined( TISSUE_GLASS ) && ! defined( FLAT_SHADED )
// thin transparent film: shade both faces alike. Vertex normals of a membrane thinner than a mesh
// cell may point to either face (vertices refined onto the nearer true surface); orient them all
// towards the viewer so they interpolate smoothly instead of flipping between facets.
if ( dot( vNormal, mvPosition.xyz ) > 0.0 ) vNormal = - vNormal;
#endif
// camera-relative world offset: inverse view rotation of the (precise) view-space position
vTsRel = ( vec4( mvPosition.xyz, 0.0 ) * viewMatrix ).xyz;
{
  float tsPid = floor( aMat.w + 0.5 );
  vTsPatA = vec4( equal( vec4( tsPid ), vec4( 1.0, 2.0, 3.0, 4.0 ) ) );
  vTsPatB = vec4( equal( vec4( tsPid ), vec4( 5.0, 6.0, 7.0, 8.0 ) ) );
}
`;

// ───────────────────────────── fragment ─────────────────────────────

/**
 * Largest feature of each relief pattern (metres), indexed by pattern id (PATTERNS in
 * anatomy/tissues.ts). Coarser octave bands fade to a faint generic unevenness, finer bands keep
 * the pattern (self-similar, so detail keeps appearing down to cell scale).
 */
export const PATTERN_MAX_FEATURE: readonly number[] = [
  0.012,  // smooth: gentle unevenness only
  0.002,  // skin: furrow network ~1–2 mm, pores ~0.1–0.2 mm
  0.012,  // mucosa: soft folds
  0.003,  // bone: vascular foramina / pits
  0.004,  // fibres: fascicles
  0.004,  // brain: fine cortical texture (gyri are geometry)
  0.006,  // glandular: lobules (liver ~1–2 mm, lung ~1 cm)
  0.0015, // papillae: tongue papillae, intestinal villi
  0.005,  // enamel: perikymata waves
];

/** GLSL float literal of log2(1 / PATTERN_MAX_FEATURE[i]). */
function lmax(i: number): string {
  return Math.log2(1 / PATTERN_MAX_FEATURE[i]).toFixed(3);
}

export const TISSUE_FRAG_PARS = /* glsl */ `
uniform vec3 uTsCamHi;
uniform vec3 uTsCamLo;
uniform float uTsDetail;
uniform float uTsBump;
uniform float uTsCoat;
uniform float uTsTime;
uniform float uTsScale;
uniform vec3 uTsBackTint;
#ifdef TISSUE_XRAY
uniform float uTsXray;
uniform vec3 uTsXrayRim;
#endif
varying vec4 vTsMat;
varying vec3 vTsRel;
varying vec4 vTsPatA;
varying vec4 vTsPatB;

#ifndef TS_BANDS
#define TS_BANDS 3
#endif

// log2( 1 / largest feature size in metres ) per pattern (see PATTERN_MAX_FEATURE in tissueShader.ts)
const vec4 TS_LMAX_A = vec4( ${lmax(1)}, ${lmax(2)}, ${lmax(3)}, ${lmax(4)} ); // skin, mucosa, bone, fibres
const vec4 TS_LMAX_B = vec4( ${lmax(5)}, ${lmax(6)}, ${lmax(7)}, ${lmax(8)} ); // brain, glandular, papillae, enamel
const float TS_LMAX_SMOOTH = ${lmax(0)};
// back-light occlusion by the head (cavity.ts CAVITY.back*)
uniform vec4 uTsHeadC;
uniform vec4 uTsHeadR;
uniform vec4 uTsBack;
uniform vec4 uTsBackF;
#ifndef TS_LIGHTS
#define TS_LIGHTS 0
#endif
// window weights below .x are skipped, between .x and .y faded (see BAND_SKIP in precision.ts)
const vec2 TS_WFADE = vec2( ${BAND_SKIP[0].toFixed(3)}, ${BAND_SKIP[1].toFixed(3)} );

// lattice gradients: periodic table of TS_GRAD_N^3 points (precision.ts gradientTable), x2 - 1
uniform sampler3D uTsGrad;
#define TS_GRAD_MASK ${GRAD_N - 1}
#define tsGrad( x, y, z ) ( texelFetch( uTsGrad, ivec3( x, y, z ), 0 ).xyz * 2.0 - 1.0 )

// 3D gradient noise with analytic derivatives (after I. Quilez, MIT). Returns (value, d/dq).
vec4 tsNoised( ivec3 i, vec3 f ) {
  vec3 u = f * f * f * ( f * ( f * 6.0 - 15.0 ) + 10.0 );
  vec3 du = 30.0 * f * f * ( f * ( f - 2.0 ) + 1.0 );
  ivec3 i0 = i & TS_GRAD_MASK;
  ivec3 i1 = ( i + 1 ) & TS_GRAD_MASK;
  vec3 ga = tsGrad( i0.x, i0.y, i0.z );
  vec3 gb = tsGrad( i1.x, i0.y, i0.z );
  vec3 gc = tsGrad( i0.x, i1.y, i0.z );
  vec3 gd = tsGrad( i1.x, i1.y, i0.z );
  vec3 ge = tsGrad( i0.x, i0.y, i1.z );
  vec3 gf = tsGrad( i1.x, i0.y, i1.z );
  vec3 gg = tsGrad( i0.x, i1.y, i1.z );
  vec3 gh = tsGrad( i1.x, i1.y, i1.z );
  float va = dot( ga, f );
  float vb = dot( gb, f - vec3( 1.0, 0.0, 0.0 ) );
  float vc = dot( gc, f - vec3( 0.0, 1.0, 0.0 ) );
  float vd = dot( gd, f - vec3( 1.0, 1.0, 0.0 ) );
  float ve = dot( ge, f - vec3( 0.0, 0.0, 1.0 ) );
  float vf = dot( gf, f - vec3( 1.0, 0.0, 1.0 ) );
  float vg = dot( gg, f - vec3( 0.0, 1.0, 1.0 ) );
  float vh = dot( gh, f - vec3( 1.0, 1.0, 1.0 ) );
  float k1 = vb - va;
  float k2 = vc - va;
  float k3 = ve - va;
  float k4 = va - vb - vc + vd;
  float k5 = va - vc - ve + vg;
  float k6 = va - vb - ve + vf;
  float k7 = - va + vb + vc - vd + ve - vf - vg + vh;
  float v = va + u.x * k1 + u.y * k2 + u.z * k3 + u.x * u.y * k4 + u.y * u.z * k5 + u.z * u.x * k6 + u.x * u.y * u.z * k7;
  vec3 d = ga + u.x * ( gb - ga ) + u.y * ( gc - ga ) + u.z * ( ge - ga )
    + u.x * u.y * ( ga - gb - gc + gd ) + u.y * u.z * ( ga - gc - ge + gg ) + u.z * u.x * ( ga - gb - ge + gf )
    + u.x * u.y * u.z * ( - ga + gb + gc - gd + ge - gf - gg + gh )
    + du * ( vec3( k1, k2, k3 ) + u.yzx * vec3( k4, k5, k6 ) + u.zxy * vec3( k6, k4, k5 ) + u.yzx * u.zxy * k7 );
  return vec4( v, d );
}

// Noise of octave band 'lvl' (integer-valued; frequency 2^lvl cycles/m, times 2^ax per axis) at
// world point uTsCamHi + local. Exact lattice for any magnitude of the camera position.
// Returns (value, gradient in units of the band's main frequency).
vec4 tsBand( float lvl, ivec3 ax, vec3 local ) {
  ivec3 e = ivec3( int( lvl ) ) + ax;
  vec3 fr = intBitsToFloat( ( e + 127 ) << 23 );
  vec3 A = uTsCamHi * fr;
  vec3 Ai = floor( A );
  vec3 q = ( A - Ai ) + local * fr;
  vec3 qi = floor( q );
  vec4 n = tsNoised( ivec3( Ai ) + ivec3( qi ), q - qi );
  return vec4( n.x, n.yzw * intBitsToFloat( ( ax + 127 ) << 23 ) );
}

// (1 - |n|)^p : ridge along the zero set of the noise. Returns (h, dh).
vec4 tsRidge( vec4 n, float p ) {
  float a = 1.0 - min( abs( n.x ), 1.0 );
  float s = n.x >= 0.0 ? 1.0 : - 1.0;
  float ap = pow( a, p - 1.0 );
  return vec4( ap * a, - p * ap * s * n.yzw );
}

// smoothstep( e0, e1, n ). Returns (h, dh).
vec4 tsStep( vec4 n, float e0, float e1 ) {
  float t = clamp( ( n.x - e0 ) / ( e1 - e0 ), 0.0, 1.0 );
  return vec4( t * t * ( 3.0 - 2.0 * t ), ( 6.0 * t * ( 1.0 - t ) / ( e1 - e0 ) ) * n.yzw );
}
`;

/** Backface tint (inside of a cut tissue reads as flesh) — right after vertex colours are applied. */
export const TISSUE_FRAG_COLOR = /* glsl */ `
#ifndef TISSUE_GLASS
if ( ! gl_FrontFacing ) {
  diffuseColor.rgb = mix( diffuseColor.rgb * vec3( 0.62, 0.40, 0.38 ), uTsBackTint, 0.35 );
}
#endif
`;

/**
 * Shading-normal consistency. After normal_fragment_begin.
 *  - Every layer: a structure thinner than a mesh cell (sclera, iris, cornea, eyelid margins at a
 *    distance) is meshed as one sheet whose vertices are refined onto whichever true face is
 *    nearer, so a vertex normal may belong to the OTHER face and point against its own triangle:
 *    light/dark streaks ("crumpled chrome"). The true facet orientation is known from the
 *    screen-space derivatives: a normal on the wrong side of its triangle is mirrored across the
 *    triangle plane, and one far off the facet (> ~60°: it belongs to another nearby surface) gives
 *    way to the facet normal. Consistent normals (within ~45° of their facet — any resolved surface,
 *    silhouettes included) are untouched.
 *  - Glass: the shading normal always faces the viewer (thin film, see TISSUE_VERT_MAIN).
 */
export const TISSUE_FRAG_NORMAL_FIX = /* glsl */ `
{
  // cosine between vertex normal and facet below which the facet takes over (lo) / above which
  // the vertex normal is kept (hi)
  const float TS_NFIX_LO = 0.3;
  const float TS_NFIX_HI = 0.7;
  // (derivatives rescaled to ~1 first: at cell scale they are ~1e-8 m and their cross product
  // would underflow float32)
  vec3 tsDx = dFdx( vViewPosition ), tsDy = dFdy( vViewPosition );
  float tsK = 1.0 / max( max( length( tsDx ), length( tsDy ) ), 1e-30 );
  vec3 tsFn = cross( tsDx * tsK, tsDy * tsK );
  float tsFl = dot( tsFn, tsFn );
  if ( tsFl > 0.0 ) {
    tsFn *= inversesqrt( tsFl );
    if ( dot( tsFn, vViewPosition ) < 0.0 ) tsFn = - tsFn;
    float tsC = dot( normal, tsFn );
    if ( tsC < 0.0 ) { normal = normalize( normal - 2.0 * tsC * tsFn ); tsC = - tsC; }
    // a vertex normal far off its facet belongs to another nearby surface (vertices of an
    // under-resolved structure land on whichever face is nearest): use the facet instead
    normal = normalize( mix( tsFn, normal, smoothstep( TS_NFIX_LO, TS_NFIX_HI, tsC ) ) );
  }
#ifdef TISSUE_GLASS
  if ( dot( normal, vViewPosition ) < 0.0 ) normal = - normal;
#endif
  nonPerturbedNormal = normal;
}
`;

/**
 * Back-light occlusion by the head (cavity.ts CAVITY.back*, JS reference backLightFactor). Before
 * the lights: strength at this point (head ellipsoid, fading out around it) and the ellipsoid's
 * outward normal in view space. Studio light sets only (inside the body: compiled out).
 */
export const TISSUE_FRAG_BACK_PREP = /* glsl */ `
float tsBackK = 0.0;
vec3 tsMacroN = vec3( 0.0, 0.0, 1.0 );
#if TS_LIGHTS != 2
if ( uTsHeadC.w > 0.0 ) {
  // ellipsoid-normalised offset from the head centre (camera hi/lo split: exact at any scale)
  vec3 tsE = ( ( uTsCamHi - uTsHeadC.xyz ) + ( uTsCamLo + vTsRel ) ) * uTsHeadR.xyz;
  tsBackK = uTsHeadC.w * ( 1.0 - smoothstep( uTsBackF.x, uTsBackF.y, length( tsE ) ) ) * smoothstep( uTsBackF.z, uTsBackF.w, tsE.y );
  tsMacroN = normalize( mat3( viewMatrix ) * ( tsE * uTsHeadR.xyz ) );
}
#endif
`;

/** Around RE_Direct of each directional light (see shaderUtil.ts wrapDirectionalDirect). */
export const TISSUE_DIR_BEFORE = /* glsl */ `
vec3 tsD0 = reflectedLight.directDiffuse, tsS0 = reflectedLight.directSpecular;
#ifdef USE_CLEARCOAT
vec3 tsC0 = clearcoatSpecularDirect;
#endif`;
export const TISSUE_DIR_AFTER = /* glsl */ `
if ( tsBackK > 0.0 ) {
  // a light from behind the view reaches the head only where its macro shape faces the light
  float tsB = 1.0 - tsBackK * smoothstep( uTsBack.x, uTsBack.y, - dot( directLight.direction, geometryViewDir ) )
    * ( 1.0 - smoothstep( uTsBack.z, uTsBack.w, dot( tsMacroN, directLight.direction ) ) );
  reflectedLight.directSpecular = tsS0 + ( reflectedLight.directSpecular - tsS0 ) * tsB;
  reflectedLight.directDiffuse = tsD0 + ( reflectedLight.directDiffuse - tsD0 ) * tsB;
#ifdef USE_CLEARCOAT
  clearcoatSpecularDirect = tsC0 + ( clearcoatSpecularDirect - tsC0 ) * tsB;
#endif
}`;

const LIGHTS_BEGIN_TISSUE = wrapDirectionalDirect(LIGHTS_BEGIN_SETS, TISSUE_DIR_BEFORE, TISSUE_DIR_AFTER);

/** Roughness from aMat.x, a bit lower when wet. Replaces roughnessmap_fragment. */
export const TISSUE_FRAG_ROUGHNESS = /* glsl */ `
float tsWet = saturate( vTsMat.y ) * ( gl_FrontFacing ? 1.0 : 0.35 );
// aMat missing (default attribute 0,0,0,1) -> neutral roughness instead of a mirror
float tsRough = vTsMat.x > 0.0 ? vTsMat.x : 0.6;
float roughnessFactor = clamp( tsRough * ( 1.0 - 0.3 * tsWet ), 0.04, 1.0 );
`;

/** Procedural relief → perturbed normal + cavity/vessel albedo modulation. After normal_fragment_maps. */
export const TISSUE_FRAG_NORMAL = /* glsl */ `
{
  vec3 tsLocal = uTsCamLo + vTsRel;
  float tsDist = max( length( vTsRel ), 1e-9 );
  // world size of one pixel (larger at grazing angles): anti-aliasing of fine bands
  float tsPx = max( length( fwidth( vTsRel ) ) * 0.6, 1e-12 );
  float wSkin = vTsPatA.x;
  float wMuc = vTsPatA.y;
  float wBone = vTsPatA.z;
  float wFib = vTsPatA.w;
  float wBrain = vTsPatB.x;
  float wGland = vTsPatB.y;
  float wPap = vTsPatB.z;
  float wEnam = vTsPatB.w;
  float wSmooth = saturate( 1.0 - wSkin - wMuc - wBone - wFib - wBrain - wGland - wPap - wEnam );
  float wIso = 1.0 - wFib;
  float tsAmp = saturate( vTsMat.z ) * uTsBump * ( gl_FrontFacing ? 1.0 : 0.6 );
#ifdef TISSUE_GLASS
  // membranes: a very faint relief only. The lamp's highlight on a smooth film is a sharp, bright
  // band (the eardrum's light reflex); relief normals break it into radial streaks of crumpled foil
  tsAmp *= 0.08;
#endif
  // natural size of each pattern: log2 of the frequency (cycles/m) of its largest features.
  // Bands coarser than that only carry a faint generic unevenness (no pores 5 cm wide on the
  // skin seen from 3 m); finer bands show the pattern, self-similar down to cell scale.
  float tsLmax = dot( vTsPatA, TS_LMAX_A ) + dot( vTsPatB, TS_LMAX_B ) + wSmooth * TS_LMAX_SMOOTH;

  float tsLvl0 = log2( uTsDetail / tsDist ) + 0.5;
  float tsLf = floor( tsLvl0 );
  float tsLfr = tsLvl0 - tsLf;
  vec3 tsG = vec3( 0.0 );
  float tsH = 0.0;
  float tsV = 0.0;
  if ( tsAmp > 1e-4 ) {
    for ( int tsK = 0; tsK < TS_BANDS; tsK ++ ) {
#if TS_BANDS >= 3
      float tsT = float( tsK - 1 ) - tsLfr;
      float tsW = ( 0.5 - 0.5 * cos( 2.0943951 * ( tsT + 2.0 ) ) ) / 1.5;
      float tsLvl = tsLf + float( tsK - 1 );
#else
      float tsT = float( tsK ) - tsLfr;
      float tsW = 1.0 - abs( tsT );
      float tsLvl = tsLf + float( tsK );
#endif
      tsLvl = clamp( tsLvl, - 20.0, 26.0 );
      // a band at the edge of the window adds next to nothing: fade it out below TS_WFADE.y and skip
      // it below TS_WFADE.x (~40 % of the fragments evaluate one band less; amplitude dip < 8 %)
      tsW *= smoothstep( TS_WFADE.x, TS_WFADE.y, tsW );
      // ridges / steps are sharper than the base noise: keep >= ~2-5 px per feature (no sparkle)
      tsW *= smoothstep( 2.0, 5.0, exp2( - tsLvl ) / tsPx );
      if ( tsW < 1e-3 ) continue;
      float tsEnv = smoothstep( tsLmax - 1.25, tsLmax + 0.5, tsLvl );
      if ( wIso > 1e-3 ) {
        vec4 tsN = tsBand( tsLvl, ivec3( 0 ), tsLocal ) * 1.5;
        vec4 tsS = vec4( 0.0 );
        if ( tsEnv > 1e-3 ) {
          tsS += wSmooth * 0.22 * tsN;
          // skin: fine furrow network + pores
          if ( wSkin > 1e-3 ) {
            // furrows along two directions (noise stretched 4x along Y / along X) -> rhomboid
            // network of the skin surface, pores at the noise peaks
            vec4 tsA = tsBand( tsLvl, ivec3( 0, - 2, 0 ), tsLocal ) * 1.5;
            vec4 tsB = tsBand( tsLvl, ivec3( - 2, 0, 0 ), tsLocal ) * 1.5;
            tsS += wSkin * ( - 0.13 * tsRidge( tsA, 10.0 ) - 0.13 * tsRidge( tsB, 10.0 ) - 0.45 * tsStep( tsN, 0.6, 0.95 ) + 0.06 * tsN );
          }
          // mucosa: soft rounded folds
          if ( wMuc > 1e-3 ) tsS += wMuc * ( 0.48 * tsN + 0.22 * tsRidge( tsN, 2.0 ) );
          // bone: small pits / pores in a slightly uneven surface
          if ( wBone > 1e-3 ) tsS += wBone * ( - 0.55 * tsStep( tsN, 0.4, 0.78 ) + 0.12 * tsN );
          // brain: fine soft granular texture
          if ( wBrain > 1e-3 ) tsS += wBrain * ( 0.26 * tsN - 0.14 * tsRidge( tsN, 3.0 ) );
          // glandular: lobules separated by thin septa
          if ( wGland > 1e-3 ) tsS += wGland * ( - 0.17 * tsRidge( tsN, 6.0 ) + 0.16 * tsN );
          // papillae: dense small bumps
          if ( wPap > 1e-3 ) tsS += wPap * ( 0.45 * tsStep( tsN, 0.2, 0.75 ) + 0.05 * tsN );
          // enamel: very soft waves
          if ( wEnam > 1e-3 ) tsS += wEnam * ( 0.05 * tsN );
          tsS *= tsEnv;
          tsH += tsW * tsS.x;
          // thin capillary network under wet mucosa (zero set of the noise)
          float tsVein = 1.0 - min( abs( tsN.x ), 1.0 );
          tsVein *= tsVein; tsVein *= tsVein; tsVein *= tsVein; // ^8
          tsV += tsW * tsEnv * tsVein * ( wMuc + wPap );
        }
        // faint generic unevenness at sizes the pattern does not have
        tsS += ( 1.0 - tsEnv ) * wIso * 0.06 * tsN;
        tsG += tsW * tsS.yzw;
      }
      if ( wFib > 1e-3 ) {
        // fibres / striation: noise stretched 8x along world Y
        vec4 tsN = tsBand( tsLvl, ivec3( 0, - 3, 0 ), tsLocal ) * 1.5;
        float tsF = wFib * mix( 0.06, 0.38, tsEnv );
        tsH += tsW * wFib * 0.38 * tsEnv * tsN.x;
        tsG += tsW * tsF * tsN.yzw;
      }
    }
    vec3 tsGv = mat3( viewMatrix ) * tsG;
    vec3 tsNb = normal - tsAmp * ( tsGv - dot( tsGv, normal ) * normal );
    float tsL = dot( tsNb, tsNb );
    if ( tsL > 1e-12 ) normal = tsNb * inversesqrt( tsL );
    // pores / furrows / pits read darker, papillae lighter; mucosal capillaries
    diffuseColor.rgb *= clamp( 1.0 + 0.8 * saturate( vTsMat.z ) * tsH, 0.55, 1.25 );
    diffuseColor.rgb = mix( diffuseColor.rgb, diffuseColor.rgb * vec3( 0.62, 0.22, 0.25 ), clamp( tsV, 0.0, 1.0 ) * 0.5 );
  }
}
`;

/** The wet film is smoother than the tissue under it but follows the big folds. */
export const TISSUE_FRAG_CLEARCOAT_NORMAL = /* glsl */ `
#ifdef USE_CLEARCOAT
  clearcoatNormal = normalize( mix( nonPerturbedNormal, normal, 0.5 ) );
#endif
`;

/** Wetness → clearcoat-like highlight. After lights_physical_fragment. */
export const TISSUE_FRAG_MATERIAL = /* glsl */ `
#ifdef USE_CLEARCOAT
  material.clearcoat = saturate( tsWet * uTsCoat );
  material.clearcoatRoughness = min( max( mix( 0.4, 0.12, tsWet ), 0.045 ) + geometryRoughness, 1.0 );
#endif
`;

/** Cavity occlusion, X-ray (body) and glass alpha. Before opaque_fragment. */
export const TISSUE_FRAG_ALPHA = /* glsl */ `
${CAVITY_FRAG_APPLY}
#ifdef TISSUE_XRAY
{
  float tsXf = 1.0 - saturate( abs( dot( nonPerturbedNormal, geometryViewDir ) ) );
  tsXf *= tsXf;
  outgoingLight = mix( outgoingLight, outgoingLight * 0.55 + uTsXrayRim * tsXf, uTsXray );
  diffuseColor.a = mix( diffuseColor.a, 0.07 + 0.55 * tsXf, uTsXray );
}
#endif
#ifdef TISSUE_GLASS
{
  // grazing view: longer path through the film, more opaque; from the smooth (unbumped)
  // normal: the relief must not turn the rim of a membrane into a streaky white ring
  float tsGf = 1.0 - saturate( abs( dot( nonPerturbedNormal, geometryViewDir ) ) );
  tsGf = tsGf * tsGf * tsGf;
  // one (the nearest) glass surface is drawn per pixel (depth prepass, see materials.ts), so the
  // base opacity stands for the whole membrane
  float tsBase = mix( 0.12, 0.6, smoothstep( 0.05, 0.4, vTsMat.x ) );
  // highlights make the film locally opaque (reflection dominates), but never fully
  float tsSpec = min( dot( totalSpecular * vTsOcc, vec3( 0.3333 ) ), 0.5 );
  diffuseColor.a = clamp( tsBase + 0.5 * tsGf + tsSpec, 0.0, 0.92 );
}
#endif
`;

export interface ShaderLike {
  vertexShader: string;
  fragmentShader: string;
  uniforms: Record<string, { value: unknown }>;
}

/** Patch a MeshPhysicalMaterial shader in place. Returns the include points that were not found. */
export function patchTissueShader(shader: ShaderLike, uniforms: Record<string, { value: unknown }>): string[] {
  Object.assign(shader.uniforms, uniforms, CAVITY_UNIFORMS);
  bindLightUniforms(shader.uniforms);

  const v = new ChunkPatcher(shader.vertexShader);
  v.after('common', TISSUE_VERT_PARS + CAVITY_VERT_PARS);
  v.after('project_vertex', TISSUE_VERT_MAIN + CAVITY_VERT_MAIN);

  const f = new ChunkPatcher(shader.fragmentShader);
  f.after('common', TISSUE_FRAG_PARS + CAVITY_FRAG_PARS);
  f.replace('lights_pars_begin', LIGHTS_PARS_SCALE_FREE);
  f.after('color_fragment', TISSUE_FRAG_COLOR);
  f.replace('roughnessmap_fragment', TISSUE_FRAG_ROUGHNESS);
  f.after('normal_fragment_begin', TISSUE_FRAG_NORMAL_FIX);
  f.after('normal_fragment_maps', TISSUE_FRAG_NORMAL);
  f.after('clearcoat_normal_fragment_begin', TISSUE_FRAG_CLEARCOAT_NORMAL);
  f.after('lights_physical_fragment', TISSUE_FRAG_MATERIAL);
  // light sets (define TS_LIGHTS, see shaderUtil.ts LIGHT_SETS): inactive lights compiled out;
  // back-light occlusion around the directional lights
  f.before('lights_fragment_begin', TISSUE_FRAG_BACK_PREP);
  if (LIGHTS_BEGIN_SETS && LIGHTS_MAPS_SETS) {
    f.replace('lights_fragment_begin', LIGHTS_BEGIN_TISSUE ?? LIGHTS_BEGIN_SETS);
    f.replace('lights_fragment_maps', LIGHTS_MAPS_SETS);
    if (!LIGHTS_BEGIN_TISSUE) f.missing.push('lights_fragment_begin:back-light');
  } else {
    f.missing.push('lights_fragment_begin:TS_LIGHTS');
  }
  f.after('lights_fragment_end', CAVITY_FRAG_DIRECT);
  f.before('opaque_fragment', TISSUE_FRAG_ALPHA);
  patchVertexLogDepth(v, f);

  shader.vertexShader = v.src;
  shader.fragmentShader = f.src;
  return [...v.missing.map((m) => `vertex:${m}`), ...f.missing.map((m) => `fragment:${m}`)];
}
