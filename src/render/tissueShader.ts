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
 * Procedural relief: world-anchored 3D gradient noise, baked into a tileable 2D slice with value and
 * gradient (precision.ts bakeNoiseSlice: same noise, same statistics) and sampled in three
 * axis-aligned projections blended by the surface normal (1–3 filtered fetches per noise instead of
 * 8 gradient fetches + ~180 ALU), evaluated in 2–3 octave bands whose frequency follows the distance
 * to the camera
 * (features ≈ distance / uTsDetail), blended with a Hann window so detail keeps appearing as
 * the observer approaches without visible band switching. Bands below ~1.5 px per feature are
 * faded out (anti-aliasing, also handles grazing angles). See precision.ts for the hi/lo camera
 * split that keeps the lattice exact at micrometre scale.
 */
import { Vector3 } from 'three';
import { bindLightUniforms, ChunkPatcher, HAZE_FRAG, LAMP_SPEC, LIGHTS_BEGIN_SETS, LIGHTS_MAPS_SETS, LIGHTS_PARS_SCALE_FREE, patchVertexLogDepth, VERTEX_DEPTH_PULL, VERTEX_DEPTH_PULL_PARS, wrapDirectionalDirect, wrapLightDirect } from './shaderUtil';
import { BAND_SKIP, NOISE_G, NOISE_P, NOISE_R, TRI_DROP, TRI_OFFSETS } from './precision';
import { CAVITY_FRAG_APPLY, CAVITY_FRAG_DIRECT, CAVITY_FRAG_PARS, CAVITY_UNIFORMS, CAVITY_VERT_MAIN, CAVITY_VERT_PARS } from './cavity';
// physiology animation (src/physio): vertex displacement d(p, t), uniform-branched (off: free)
import { PHYSIO_FRAG_GLASS, PHYSIO_FRAG_PARS, PHYSIO_VERT_BEGIN, physioVertPars } from '../physio/glsl';
import { PHYSIO_UNIFORMS } from '../physio/uniforms';
// the textured scan skin's own material chunks (render/skin)
import { SKIN_FRAG_MATERIAL, SKIN_FRAG_PARS } from './skin/skinGlsl';
// the eyes seen through the scan skin's lid fissures (scan mode; uniform-branched, off by default)
import { EYE_LOOK_FRAG, EYE_LOOK_FRAG_PARS, EYE_LOOK_UNIFORMS } from './eyeLook';

export interface TissueShaderOptions {
  /** Body layer: X-ray support (uTsXray). */
  xray?: boolean;
  /** Glass layer: Fresnel/specular-driven alpha. */
  glass?: boolean;
}

// ───────────────────────────── vertex ─────────────────────────────

export const TISSUE_VERT_PARS = /* glsl */ `
#ifdef TS_NO_AMAT
// geometry without per-vertex tissue parameters (the textured skin, render/skin): the value a missing
// attribute reads, as a constant (no attribute slot, no chordae test in the physio hook)
const vec4 aMat = vec4( 0.0, 0.0, 0.0, 1.0 );
#else
attribute vec4 aMat;
#endif
#ifdef TS_AREST
// rest (atlas, P-space) position of each vertex, absolute metres (physio/glsl.ts PHYSIO_VERT_BEGIN)
attribute vec3 aRest;
#endif
#ifdef TS_FIBERS
attribute vec4 aFiber;
flat varying float vTsFibId;
#endif
#if defined( TISSUE_XRAY ) && ! defined( TS_SKIN )
// the body layer's hull depth for its underlay under the scan skin (TISSUE_FRAG_UNDERLAY)
varying float vTsHullD;
#endif
#ifndef TS_SKIN
varying vec4 vTsMat;
varying vec4 vTsPatA;
varying vec4 vTsPatB;
#endif
varying vec3 vTsRel;
`;

export const TISSUE_VERT_MAIN = /* glsl */ `
#if defined( TISSUE_XRAY ) && ! defined( TS_SKIN )
vTsHullD = aDepth;
#endif
#ifndef TS_SKIN
#ifdef TS_FIBERS
// muscle-fibre records (meshing/chunkMesh.ts aFiber): id lo, delta to hi (0: one record), weight of
// hi; lo = 0: none, also the default of a missing attribute. (vTsMat.w - the pattern id, needed only
// here, below - carries the weight.)
vTsMat = vec4( aMat.xyz, aFiber.w * ( 1.0 / 255.0 ) );
vTsFibId = aFiber.x + 256.0 * aFiber.y + 65536.0 * aFiber.z; // lo + 65536 delta (exact in float)
#else
vTsMat = aMat;
#endif
#endif
#if defined( TISSUE_GLASS ) && ! defined( FLAT_SHADED )
// thin transparent film: shade both faces alike. Vertex normals of a membrane thinner than a mesh
// cell may point to either face (vertices refined onto the nearer true surface); orient them all
// towards the viewer so they interpolate smoothly instead of flipping between facets.
if ( dot( vNormal, mvPosition.xyz ) > 0.0 ) vNormal = - vNormal;
#endif
// camera-relative world offset: inverse view rotation of the (precise) view-space position
vTsRel = ( vec4( mvPosition.xyz, 0.0 ) * viewMatrix ).xyz;
// (physio) relief at the rest position: it stays attached to the moving tissue
vTsRel -= tsPhD;
#ifndef TS_SKIN
{
  float tsPid = floor( aMat.w + 0.5 );
  vTsPatA = vec4( equal( vec4( tsPid ), vec4( 1.0, 2.0, 3.0, 4.0 ) ) );
  vTsPatB = vec4( equal( vec4( tsPid ), vec4( 5.0, 6.0, 7.0, 8.0 ) ) );
}
#endif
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
  0.0012, // bone: vascular pores (from 40 cm it is smooth)
  0.009,  // fibres: fascicles (seen from a metre away as well)
  0.004,  // brain: fine cortical texture (gyri are geometry)
  0.006,  // glandular: lobules (liver ~1–2 mm, lung ~1 cm)
  0.0015, // papillae: tongue papillae, intestinal villi
  0.005,  // enamel: perikymata waves
];

/** GLSL float literal of log2(1 / PATTERN_MAX_FEATURE[i]). */
function lmax(i: number): string {
  return Math.log2(1 / PATTERN_MAX_FEATURE[i]).toFixed(3);
}

/**
 * Fibre relief along the muscle-fibre field of the surface (aFiber: id of a record of the fibre
 * table, sdf/fiber.ts; muscle, tendon, myocardium, diaphragm …). The record is an analytic field —
 * parallel (DIR), fan through an apex (FAN), circles / helices around an axis (RING) — whose
 * fibre-aligned coordinates (c0, c1 across, c2 along the fibres; metres) are computed per fragment,
 * exactly as sdf/fiber.ts fiberCoords. The noise is evaluated in those coordinates, stretched
 * FIB_STRETCH× along c2, with triplanar weights from the surface normal in the fibre frame: fibres
 * follow fans and rings exactly, stay world-anchored (no swimming as the camera moves), never break,
 * and a cut across them shows their cross-section. A ring's azimuth has a seam: two charts with the
 * seam on opposite sides are blended near it (variance-preserving). Precision: the coordinates are
 * relative to the record's origin (≤ ~0.3 m: float32 resolves ~30 nm).
 * Compiled only with TS_FIBERS: the layer materials' fibre twins (materials.ts), drawn for chunks that
 * carry records (fiberTable.ts useFiberTwin). Every other chunk keeps the program without it — no
 * aFiber, no flat varying, no fibre code — so views without fibre fields render and cost as before.
 */
export const FIB_STRETCH = 8;
/** Width of the fibre table texture (records per row; each record is three texel rows). */
export const FIB_TABLE_W = 1024;
const FIBER_GLSL = /* glsl */ `
#ifdef TS_FIBERS
uniform highp sampler2D uTsFib;

// Fibre field of record 'id' at this fragment (world normal nw): coordinates c (ring: chart with the
// seam at theta = +-pi) and c2 (ring: seam at 0; others: = c), world gradients j0..j2 of the
// coordinates, chart weights k. False where the field is undefined (a fan's apex, a ring's axis).
bool tsFibreField( int id, vec3 nw, out vec3 c, out vec3 c2, out vec3 j0, out vec3 j1, out vec3 j2, out vec2 k ) {
  ivec2 t = ivec2( id & ${FIB_TABLE_W - 1}, ( id >> ${Math.log2(FIB_TABLE_W)} ) * 3 );
  vec4 r0 = texelFetch( uTsFib, t, 0 );
  vec4 r1 = texelFetch( uTsFib, t + ivec2( 0, 1 ), 0 );
  vec4 r2 = texelFetch( uTsFib, t + ivec2( 0, 2 ), 0 );
  // offset from the record's origin (camera hi/lo split: precise near the camera)
  vec3 rel = ( uTsCamHi - r0.yzw ) + ( uTsCamLo + vTsRel );
  int kind = int( r0.x + 0.5 );
  c = vec3( 0.0 ); c2 = vec3( 0.0 ); j0 = vec3( 0.0 ); j1 = vec3( 0.0 ); j2 = vec3( 0.0 ); k = vec2( 1.0, 0.0 );
  if ( kind == 1 ) {
    // parallel fibres along T
    vec3 B2 = cross( r1.xyz, r2.xyz );
    j0 = r2.xyz; j1 = B2; j2 = r1.xyz;
    c = vec3( dot( rel, r2.xyz ), dot( rel, B2 ), dot( rel, r1.xyz ) );
    c2 = c;
    return true;
  }
  if ( kind == 2 ) {
    // fan: distance from the apex along, azimuthal-equidistant chart of the direction across
    float r = length( rel );
    if ( r < 1e-9 ) return false;
    vec3 u = rel / r;
    vec3 B2 = cross( r1.xyz, r2.xyz );
    float cp = clamp( dot( u, r1.xyz ), - 1.0, 1.0 );
    float sp = sqrt( max( 1.0 - cp * cp, 0.0 ) );
    float kk = r1.w * ( sp > 1e-4 ? acos( cp ) / sp : 1.0 );
    float a = dot( u, r2.xyz ), b = dot( u, B2 );
    c = vec3( kk * a, kk * b, r );
    c2 = c;
    float g = kk / r;
    j0 = g * ( r2.xyz - u * a ); j1 = g * ( B2 - u * b ); j2 = u;
    return true;
  }
  if ( kind == 3 ) {
    // ring / helix around the axis u: radius, tilted (axial, arc length) pair
    vec3 u = r1.xyz;
    float z = dot( rel, u );
    vec3 q = rel - u * z;
    float rho = length( q );
    if ( rho < 1e-9 ) return false;
    vec3 rh = q / rho;
    vec3 e1 = normalize( cross( u, abs( u.y ) < 0.9 ? vec3( 0.0, 1.0, 0.0 ) : vec3( 1.0, 0.0, 0.0 ) ) );
    float th = atan( dot( rh, cross( u, e1 ) ), dot( rh, e1 ) );
    // surfaces facing the axis take the inner tilt
    vec2 cs = dot( nw, rh ) < 0.0 ? r2.zw : r2.xy;
    float s = th * r1.w, s2 = ( th < 0.0 ? th + 6.2831853 : th ) * r1.w;
    c = vec3( rho, cs.x * z - cs.y * s, cs.y * z + cs.x * s );
    c2 = vec3( rho, cs.x * z - cs.y * s2, cs.y * z + cs.x * s2 );
    vec3 circ = cross( u, rh ) * ( r1.w / rho );
    j0 = rh; j1 = cs.x * u - cs.y * circ; j2 = cs.y * u + cs.x * circ;
    float wb = smoothstep( ${(0.55 * Math.PI).toFixed(4)}, ${(0.85 * Math.PI).toFixed(4)}, abs( th ) );
    k = vec2( 1.0 - wb, wb );
    return true;
  }
  return false;
}

// Noise of octave band 'lvl' at fibre coordinates c (metres): frequency 2^lvl across, 2^lvl / 8 along
// (c.z); triplanar weights tw in the fibre frame. Returns (value, gradient per coordinate in units of
// the band's main frequency), as tsBand.
vec4 tsBandC( float lvl, vec3 c, vec3 tw, float lod ) {
  ivec3 e = ivec3( int( lvl ) ) + ivec3( 0, 0, - ${Math.log2(FIB_STRETCH)} );
  vec3 fr = intBitsToFloat( ( e + 127 ) << 23 );
  vec3 q = c * fr;
  vec3 qi = floor( q );
  vec3 p = ( vec3( ivec3( qi ) & TS_NOISE_MASK ) + ( q - qi ) ) * TS_NOISE_INV_P;
  const vec3 sc = vec3( 1.0, 1.0, ${(1 / FIB_STRETCH).toFixed(6)} );
  vec4 r = vec4( 0.0 );
  if ( tw.x > 0.0 ) { vec3 s = tsSlice( p.yz + vec2( ${TRI_OFFSETS[0][0].toFixed(2)}, ${TRI_OFFSETS[0][1].toFixed(2)} ), lod ); r += tw.x * vec4( s.x, 0.0, s.y * sc.y, s.z * sc.z ); }
  if ( tw.y > 0.0 ) { vec3 s = tsSlice( p.zx + vec2( ${TRI_OFFSETS[1][0].toFixed(2)}, ${TRI_OFFSETS[1][1].toFixed(2)} ), lod ); r += tw.y * vec4( s.x, s.z * sc.x, 0.0, s.y * sc.z ); }
  if ( tw.z > 0.0 ) { vec3 s = tsSlice( p.xy + vec2( ${TRI_OFFSETS[2][0].toFixed(2)}, ${TRI_OFFSETS[2][1].toFixed(2)} ), lod ); r += tw.z * vec4( s.x, s.y * sc.x, s.z * sc.y, 0.0 ); }
  return r;
}

// Fibre relief of the fragment's records, added to the relief height h and its world gradient g: what
// the world-Y striation adds (TISSUE_FRAG_NORMAL), in fibre coordinates. Runs after the band loop of the
// other patterns (its registers are not live at the same time as theirs) with the same band window.
// Records: lo (weight 1 - w) and, near its boundary with another record, hi = lo + delta (weight w),
// crossfaded variance-preserving (vTsFibId = lo + 65536 delta, vTsMat.w = w). Per record, once: its
// field (three texel fetches; coordinates in two ring charts), triplanar weights in the fibre frame, and
// how much faster than the world the cross-fibre coordinates change (a fan near its apex, a ring near
// its axis): bands too fine in fibre coordinates fade out like the world bands below ~2-5 px, finer mip.
void tsFibreRelief( float lf, float lfr, float px, float lmax, float wf, vec3 nw, inout float h, inout vec3 g, inout float bun ) {
  // from afar finer bands than those of the other patterns (the fascicles are long: they still read as streaks)
  float ls = lf + lfr;
  ls += 1.25 * ( 1.0 - smoothstep( lmax - 0.5, lmax + 2.0, ls ) );
  lf = floor( ls );
  lfr = ls - lf;
  float dl = floor( vTsFibId * ( 1.0 / 65536.0 ) );
  int lo = int( vTsFibId - dl * 65536.0 + 0.5 );
  float wb = dl > 0.5 ? clamp( vTsMat.w, 0.0, 1.0 ) : 0.0;
  vec2 rw = vec2( 1.0 - wb, wb );
  rw *= step( 0.02, rw );
  rw *= inversesqrt( max( dot( rw, rw ), 1e-12 ) );
  for ( int r = 0; r < 2; r ++ ) {
    float w = r == 0 ? rw.x : rw.y;
    if ( w <= 0.0 ) continue;
    vec3 c, c2, j0, j1, j2;
    vec2 k;
    if ( ! tsFibreField( lo + ( r == 0 ? 0 : int( dl + 0.5 ) ), nw, c, c2, j0, j1, j2, k ) ) continue;
    float jm = max( 1.0, max( length( j0 ), length( j1 ) ) );
    vec3 tw = vec3( dot( nw, normalize( j0 ) ), dot( nw, normalize( j1 ) ), dot( nw, normalize( j2 ) ) );
    tw *= tw; tw *= tw;
    tw = max( tw / max( tw.x + tw.y + tw.z, 1e-12 ) - ${TRI_DROP.toFixed(3)}, 0.0 );
    tw *= inversesqrt( max( dot( tw, tw ), 1e-12 ) );
    k *= inversesqrt( dot( k, k ) );
    // bundles of a fixed size (~2 cm, ~1 cm), darker in the furrows between them: the way a muscle runs, seen from a metre
    for ( int b = 6; b < 8; b ++ ) {
      float lvl = float( b );
      float a = w * wf * smoothstep( 2.0, 4.5, exp2( - lvl ) / ( px * jm ) );
      if ( a < 1e-3 ) continue;
      float lod = max( log2( px * exp2( lvl ) * TS_NOISE_R ) - 0.5, 0.0 ) + log2( jm );
      vec4 m = vec4( 0.0 );
      if ( k.x > 0.0 ) m += k.x * tsBandC( lvl, c, tw, lod );
      if ( k.y > 0.0 ) m += k.y * tsBandC( lvl, c2, tw, lod );
      m *= 1.5 * a;
      bun += 0.22 * m.x - 0.16 * a * pow( 1.0 - min( abs( m.x ), 1.0 ), 8.0 );
      g += 0.16 * ( m.y * j0 + m.z * j1 + m.w * j2 );
    }
    for ( int b = 0; b < TS_BANDS; b ++ ) {
#if TS_BANDS >= 3
      float t = float( b - 1 ) - lfr;
      float bw = ( 0.5 - 0.5 * cos( 2.0943951 * ( t + 2.0 ) ) ) / 1.5;
      float lvl = lf + float( b - 1 );
#else
      float t = float( b ) - lfr;
      float bw = 1.0 - abs( t );
      float lvl = lf + float( b );
#endif
      lvl = clamp( lvl, - 20.0, 26.0 );
      bw *= smoothstep( TS_WFADE.x, TS_WFADE.y, bw );
      bw *= smoothstep( 2.0, 5.0, exp2( - lvl ) / ( px * jm ) );
      if ( bw < 1e-3 ) continue;
      float env = smoothstep( lmax - 1.25, lmax + 0.5, lvl );
      float lod = max( log2( px * exp2( lvl ) * TS_NOISE_R ) - 1.0, 0.0 ) + log2( jm );
      vec4 m = vec4( 0.0 );
      if ( k.x > 0.0 ) m += k.x * tsBandC( lvl, c, tw, lod );
      if ( k.y > 0.0 ) m += k.y * tsBandC( lvl, c2, tw, lod );
      m *= 1.5 * w * bw * wf;
      h += 0.38 * env * m.x;
      g += mix( 0.06, 0.38, env ) * ( m.y * j0 + m.z * j1 + m.w * j2 );
    }
  }
}
#endif
`;

export const TISSUE_FRAG_PARS = /* glsl */ `
uniform vec3 uTsCamHi;
uniform vec3 uTsCamLo;
uniform float uTsDetail;
uniform float uTsBump;
uniform float uTsCoat;
uniform float uTsTime;
uniform float uTsScale;
// glass: the near fade of a membrane, from x to y observer sizes (materials.ts glassNearRange)
uniform vec2 uTsGlassNear;
// opacity share of glass while the camera is near a glass surface (materials.ts GLASS_WALL)
uniform float uTsGlassWall;
uniform vec3 uTsBackTint;
// skin relief: weights of the furrow network (x) and the pores (y)
uniform vec2 uTsSkinPat;
// lamp disc radius, fill / studio highlight shares (shaderUtil.ts LAMP_SPEC)
uniform vec4 uTsLampSpec;
#ifdef TISSUE_XRAY
uniform float uTsXray;
uniform vec3 uTsXrayRim;
#ifndef TS_SKIN
uniform float uTsUnderlay;
varying float vTsHullD;
#endif
#endif
#ifdef TS_SKIN
// the textured skin: tissue parameters per fragment from its surface classes, set at the start of the
// material (render/skin/skinGlsl.ts SKIN_FRAG_MATERIAL) - plain globals under the varyings' names
vec4 vTsMat;
vec4 vTsPatA;
vec4 vTsPatB;
#else
varying vec4 vTsMat;
varying vec4 vTsPatA;
varying vec4 vTsPatB;
#endif
varying vec3 vTsRel;
#ifdef TS_FIBERS
flat varying float vTsFibId;
#endif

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

// waves of the wet film on a mucosa (slope per slope of the coarsest noise band)
const float TS_FILM_WAVE = 0.036;

// share of the light on the walls around that reaches a wall again
const float TS_BOUNCE = 0.12;

// baked relief noise: a tileable 2D slice of the 3D gradient noise (precision.ts bakeNoiseSlice),
// rgb = value, d/du, d/dv (encoded), a = vessels (tsVessels), REPEAT, mipmapped; sampled in three axis-aligned projections
uniform sampler2D uTsNoise;
uniform float uTsMottle;
#define TS_NOISE_MASK ${NOISE_P - 1}
const float TS_NOISE_INV_P = ${(1 / NOISE_P).toFixed(8)};
const float TS_NOISE_G = ${NOISE_G.toFixed(1)};
const float TS_NOISE_R = ${NOISE_R.toFixed(1)};
const float TS_NOISE_TEXELS = ${(NOISE_P * NOISE_R).toFixed(1)};

vec3 tsSlice( vec2 uv, float lod ) {
  vec3 s = textureLod( uTsNoise, uv, lod ).xyz * 2.0 - 1.0;
  return vec3( s.x, s.yz * TS_NOISE_G );
}

// Noise of octave band 'lvl' (integer-valued; frequency 2^lvl cycles/m, times 2^ax per axis) at
// world point uTsCamHi + local: exact lattice cell (integer, masked to the period) + fraction for
// any magnitude of the camera position; triplanar lookup with weights tw (sum of tw^2 = 1, see
// TISSUE_FRAG_NORMAL) at mip level lod. Returns (value, gradient in units of the band's main
// frequency); the gradient has no component along the projection axis (it is projected onto the
// surface afterwards anyway).
vec4 tsBand( float lvl, ivec3 ax, vec3 local, vec3 tw, float lod ) {
  ivec3 e = ivec3( int( lvl ) ) + ax;
  vec3 fr = intBitsToFloat( ( e + 127 ) << 23 );
  vec3 A = uTsCamHi * fr;
  vec3 Ai = floor( A );
  vec3 q = ( A - Ai ) + local * fr;
  vec3 qi = floor( q );
  vec3 p = ( vec3( ( ivec3( Ai ) + ivec3( qi ) ) & TS_NOISE_MASK ) + ( q - qi ) ) * TS_NOISE_INV_P;
  vec3 sc = intBitsToFloat( ( ax + 127 ) << 23 );
  vec4 r = vec4( 0.0 );
  if ( tw.x > 0.0 ) { vec3 s = tsSlice( p.yz + vec2( ${TRI_OFFSETS[0][0].toFixed(2)}, ${TRI_OFFSETS[0][1].toFixed(2)} ), lod ); r += tw.x * vec4( s.x, 0.0, s.y * sc.y, s.z * sc.z ); }
  if ( tw.y > 0.0 ) { vec3 s = tsSlice( p.zx + vec2( ${TRI_OFFSETS[1][0].toFixed(2)}, ${TRI_OFFSETS[1][1].toFixed(2)} ), lod ); r += tw.y * vec4( s.x, s.z * sc.x, 0.0, s.y * sc.z ); }
  if ( tw.z > 0.0 ) { vec3 s = tsSlice( p.xy + vec2( ${TRI_OFFSETS[2][0].toFixed(2)}, ${TRI_OFFSETS[2][1].toFixed(2)} ), lod ); r += tw.z * vec4( s.x, s.y * sc.x, s.z * sc.y, 0.0 ); }
  return r;
}

// (1 - |n|)^p : ridge along the zero set of the noise. Returns (h, dh).
vec4 tsRidge( vec4 n, float p ) {
  float a = 1.0 - min( abs( n.x ), 1.0 );
  float s = n.x >= 0.0 ? 1.0 : - 1.0;
  float ap = pow( a, p - 1.0 );
  return vec4( ap * a, - p * ap * s * n.yzw );
}

// the same with a rounded crest: no crease in the normal along the zero set (wet tissue, brain, glands)
vec4 tsRidgeSoft( vec4 n, float p ) {
  float r = sqrt( n.x * n.x + 0.0484 );
  float a = 1.0 - min( r, 1.0 );
  float ap = pow( a, p - 1.0 );
  return vec4( ap * a, - p * ap * ( n.x / r ) * n.yzw );
}

// smoothstep( e0, e1, n ). Returns (h, dh).
vec4 tsStep( vec4 n, float e0, float e1 ) {
  float t = clamp( ( n.x - e0 ) / ( e1 - e0 ), 0.0, 1.0 );
  return vec4( t * t * ( 3.0 - 2.0 * t ), ( 6.0 * t * ( 1.0 - t ) / ( e1 - e0 ) ) * n.yzw );
}

// Vessels under a mucosa (0..1: how much blood shows): the tile of branching trees in the noise's alpha
// (precision.ts bakeVessels), 1/16 m wide and, as the camera comes closer, 1/64, 1/256 ... m: the trunks of one size
// give way to a finer tree of their own. px: world size of a pixel, tw as in tsBand.
float tsVessels( vec3 local, vec3 nw, vec3 tw, float px ) {
  float k = max( - 0.5 * log2( px * TS_NOISE_TEXELS * 16.0 ), 0.0 );
  float k0 = floor( k ), f = k - k0, v = 0.0;
  for ( int i = 0; i < 2; i ++ ) {
    float w = min( 2.0 * ( i == 0 ? 1.0 - f : f ), 1.0 );
    if ( w < 0.01 ) continue;
    float kk = k0 + float( i );
    float fr = exp2( 4.0 + 2.0 * min( kk, 9.0 ) );
    vec3 p = fract( uTsCamHi * fr ) + local * fr + kk * vec3( 0.37, 0.71, 0.13 );
    float lod = max( log2( px * fr * TS_NOISE_TEXELS ) - 0.5, 0.0 );
    // (the two sides of a projection differ: the body is symmetric, its vessels are not)
    vec3 t = tw * tw, s = vec3( 0.0 ), sd = 0.31 * step( 0.0, nw );
    if ( t.x > 0.0 ) s.x = textureLod( uTsNoise, p.yz + sd.x, lod ).a;
    if ( t.y > 0.0 ) s.y = textureLod( uTsNoise, p.zx + 0.43 + sd.y, lod ).a;
    if ( t.z > 0.0 ) s.z = textureLod( uTsNoise, p.xy + 0.79 + sd.z, lod ).a;
    v = max( v, w * dot( t, s ) );
  }
  return v;
}

${FIBER_GLSL}

#if ! defined( TISSUE_GLASS ) && ! defined( TS_SKIN )
#define TS_SCATTER
uniform float uTsScatter;
// Light that enters wet flesh and leaves it a little farther on: the shaded side of a fold does not go black
// but glows red (wrapped diffuse per channel: red travels farthest). Returns what is added to the plain cosine.
// (bone and enamel are denser: a third of it; the pale cortex holds little blood: less of it and hardly tinted,
// or the brain seen from behind and from below turns the colour of the liver)
// Cartilage and the like, pale and not warm, hold no blood at all: one side of the thyroid cartilage was white, the other pink.
float tsBloodless( vec3 c ) {
  return smoothstep( 0.3, 0.5, dot( c, vec3( 0.3, 0.55, 0.15 ) ) ) * ( 1.0 - saturate( 4.0 * ( 1.0 - c.b / max( c.r, 1e-4 ) ) ) );
}
vec3 tsScatter( float nl, vec3 albedo ) {
  vec3 w = mix( vec3( 0.55, 0.16, 0.10 ), vec3( 0.34, 0.24, 0.20 ), vTsPatB.x );
  // (skin: the horny layer over the blood, far less red than bare flesh: the wings of the nose, seen from the
  // nostril in half-shade, were crimson plastic next to the scan's face)
  w = mix( w, vec3( 0.20, 0.15, 0.12 ), vTsPatA.x );
  w = mix( w, vec3( 0.24 ), tsBloodless( albedo ) ) * uTsScatter * ( 1.0 - 0.65 * ( vTsPatA.z + vTsPatB.w ) );
  return max( ( vec3( nl ) + w ) / ( 1.0 + w ), 0.0 ) - max( nl, 0.0 );
}
#endif
`;

/**
 * The body layer under the scan skin (scan mode, TissueMaterials.setBodyUnderlay): while the textured skin
 * covers the body, the body chunks of the face openings are still drawn, but only where they lie deeper than
 * uTsUnderlay (m) inside the hull — the lumen and pocket walls beyond the ends of the scan's collars (the
 * vestibules, the eye pockets, the ear canals, the mouth). The outer surface (hull depth ≈ 0: the scan's own
 * surface, already drawn textured) and the collars' caps are dropped. 0: off (the atlas).
 */
export const TISSUE_FRAG_UNDERLAY = /* glsl */ `
#if defined( TISSUE_XRAY ) && ! defined( TS_SKIN )
if ( uTsUnderlay > 0.0 && vTsHullD > - uTsUnderlay ) discard;
#endif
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
}
#ifdef TS_SCATTER
reflectedLight.directDiffuse += tsScatter( dot( geometryNormal, directLight.direction ), diffuseColor.rgb ) * directLight.color * BRDF_Lambert( material.diffuseContribution );
#endif
// studio highlights: none inside an eyeball (uTsLampSpec.z, see shaderUtil.ts LAMP_SPEC)
reflectedLight.directSpecular = tsS0 + ( reflectedLight.directSpecular - tsS0 ) * uTsLampSpec.z;
#ifdef USE_CLEARCOAT
clearcoatSpecularDirect = tsC0 + ( clearcoatSpecularDirect - tsC0 ) * uTsLampSpec.z;
#endif`;

/**
 * Around RE_Direct of the endoscope lamp (spot light) and its fill (point light): `pos` is the light's
 * view-space position, `spec` the share of its highlight (GLSL expression, or null for all of it).
 * The lamp is a disc of radius uTsLampSpec.x, not a point: its highlight is that disc mirrored by the
 * wet film, so the GGX lobes of the base layer and the clearcoat widen by r / (2 d) (Karis 2013,
 * "Real Shading in Unreal Engine 4", sphere lights) — the peak of a highlight falls as the lamp comes
 * closer instead of covering a wall that faces the lens from ~1 observer size away with a white field
 * of glints; far walls keep their sharp glints.
 */
export function tissueLampDirect(pos: string, spec: string | null): (call: string) => string {
  return (call) => /* glsl */ `
float tsLw = 0.5 * uTsLampSpec.x / max( length( ${pos} - geometryPosition ), 1e-30 );
PhysicalMaterial tsLm = material;
tsLm.roughness = sqrt( min( pow2( max( material.roughness, 0.045 ) ) + tsLw, 1.0 ) );
#ifdef USE_CLEARCOAT
tsLm.clearcoatRoughness = sqrt( min( pow2( max( material.clearcoatRoughness, 0.045 ) ) + tsLw, 1.0 ) );
vec3 tsLc0 = clearcoatSpecularDirect;
#endif
vec3 tsLs0 = reflectedLight.directSpecular;
${call.replace(', material, ', ', tsLm, ')}
#ifdef TS_SCATTER
reflectedLight.directDiffuse += tsScatter( dot( geometryNormal, directLight.direction ), diffuseColor.rgb ) * directLight.color * BRDF_Lambert( material.diffuseContribution );
#endif
${spec === null ? '' : `reflectedLight.directSpecular = tsLs0 + ( reflectedLight.directSpecular - tsLs0 ) * ${spec};
#ifdef USE_CLEARCOAT
clearcoatSpecularDirect = tsLc0 + ( clearcoatSpecularDirect - tsLc0 ) * ${spec};
#endif`}`;
}

/** JS reference of tissueLampDirect: GGX roughness of a lobe lit by a lamp disc of radius r at distance d. */
export function lampLobeRoughness(roughness: number, r: number, d: number): number {
  const a = Math.max(roughness, 0.045) ** 2;
  return Math.sqrt(Math.min(a + (0.5 * r) / Math.max(d, 1e-30), 1));
}

const LIGHTS_BEGIN_TISSUE = wrapLightDirect(
  wrapLightDirect(
    wrapDirectionalDirect(LIGHTS_BEGIN_SETS, TISSUE_DIR_BEFORE, TISSUE_DIR_AFTER),
    'spot', tissueLampDirect('spotLight.position', null)),
  'point', tissueLampDirect('pointLight.position', 'uTsLampSpec.y'));

/**
 * Before lights_fragment_end: the environment's highlights (studio softboxes) follow the studio share
 * uTsLampSpec.z (none inside an eyeball, see LAMP_SPEC). Its diffuse light stays.
 */
export const TISSUE_FRAG_ENV_SPEC = /* glsl */ `
#if defined( RE_IndirectSpecular ) && TS_LIGHTS != 2
radiance *= uTsLampSpec.z;
#ifdef USE_CLEARCOAT
clearcoatRadiance *= uTsLampSpec.z;
#endif
#endif
#if TS_LIGHTS != 1 && NUM_SPOT_LIGHTS > 0 && ! defined( TISSUE_GLASS )
{
  // Light thrown back by the walls around: they are lit as the lamp would light a wall here, no nearer than the
  // nearest one (uTsReach.x). A face turned away from the bright tissue near the lens gets less of it (or folds and
  // rings lose their form). Without it the shade is brown-black, and a wet wall seen along a tube, too steep for the
  // lamp's highlight, mirrors nothing. (None inside an eyeball; the teeth stay white.)
  float tsBd = max( length( geometryPosition ), uTsReach.x );
  vec3 tsWl = spotLights[ 0 ].color / max( tsBd * tsBd + uTsLightSoft, 1e-24 ) * min( uTsEyeLc0.w, uTsEyeLc1.w ) * ( 1.0 - vTsPatB.w )
    * mix( vec3( 0.62, 0.22, 0.17 ), diffuseColor.rgb, 0.6 );
  irradiance += TS_BOUNCE * tsWl * mix( 0.25, 1.0, smoothstep( 0.0, 0.8, dot( geometryNormal, geometryViewDir ) ) );
#ifdef USE_CLEARCOAT
  // the flatter the view, the farther down the tube lies the wall that the film mirrors
  float tsBv = saturate( dot( geometryClearcoatNormal, geometryViewDir ) );
  clearcoatRadiance += tsWl / ( 1.0 + 2.0 * uTsReach.x / ( tsBd * max( tsBv, 0.02 ) ) );
#endif
}
#endif
`;

/** Roughness from aMat.x, a bit lower when wet. Replaces roughnessmap_fragment. */
export const TISSUE_FRAG_ROUGHNESS = /* glsl */ `
float tsWet = saturate( vTsMat.y ) * ( gl_FrontFacing ? 1.0 : 0.35 );
// aMat missing (default attribute 0,0,0,1) -> neutral roughness instead of a mirror
float tsRough = vTsMat.x > 0.0 ? vTsMat.x : 0.6;
float roughnessFactor = clamp( tsRough * ( 1.0 - 0.3 * tsWet ), 0.04, 1.0 );
// mucosa and papillae: the tissue only shines softly, the sharp light belongs to the film on it (its normal and
// roughness: below). Not inside an eyeball (uTsEyeLc*.w, eyeLook.ts): the retina keeps its own look.
float tsFilm = ( vTsPatA.y + vTsPatB.z ) * min( uTsEyeLc0.w, uTsEyeLc1.w );
roughnessFactor = mix( roughnessFactor, max( roughnessFactor, 0.45 ), tsFilm );
`;

/** Procedural relief → perturbed normal + cavity/vessel albedo modulation. After normal_fragment_maps. */
export const TISSUE_FRAG_NORMAL = /* glsl */ `
#ifndef TS_SKIN
// relief of the wet film: the slope of the coarsest band alone (view space)
vec3 tsFilmG = vec3( 0.0 );
#else
float tsFilm = 0.0;
#endif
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

  // triplanar weights of the baked noise from the world-space (unbumped) normal: |n|^4, small
  // ones dropped (no fetch), variance-preserving (sum of w^2 = 1: blend zones keep the contrast)
  vec3 tsTw = ( vec4( nonPerturbedNormal, 0.0 ) * viewMatrix ).xyz;
  tsTw *= tsTw; tsTw *= tsTw;
  tsTw = max( tsTw / max( tsTw.x + tsTw.y + tsTw.z, 1e-12 ) - ${TRI_DROP.toFixed(3)}, 0.0 );
  tsTw *= inversesqrt( max( dot( tsTw, tsTw ), 1e-12 ) );

#ifdef TS_FIBERS
  // muscle-fibre field (aFiber, see FIBER_GLSL: after the band loop). Without one: world Y as before.
  bool tsFib = vTsFibId > 0.5;
#endif

  float tsLvl0 = log2( uTsDetail / tsDist ) + 0.5;
  float tsLf = floor( tsLvl0 );
  float tsLfr = tsLvl0 - tsLf;
  vec3 tsG = vec3( 0.0 );
  float tsH = 0.0;
  float tsFh = 0.0;
  float tsPit = 0.0;
  float tsBun = 0.0;
#ifndef TS_SKIN
  vec3 tsGc = vec3( 0.0 );
  // the pores of a bone cluster: many here, none a few centimetres on
  float tsPor = 0.0;
  if ( wBone > 1e-3 ) tsPor = smoothstep( - 0.25, 0.35, tsBand( 5.0, ivec3( 0 ), tsLocal, tsTw, max( log2( tsPx * 32.0 * TS_NOISE_R ), 0.0 ) ).x * 1.5 );
#endif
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
      float tsSk = smoothstep( TS_WFADE.x, TS_WFADE.y, tsW );
      tsW *= smoothstep( TS_WFADE.x, TS_WFADE.y, tsW );
      // ridges / steps are sharper than the base noise: keep >= ~2-5 px per feature (no sparkle)
      float tsAa = smoothstep( 2.0, 5.0, exp2( - tsLvl ) / tsPx );
      tsW *= tsAa;
      if ( tsW < 1e-3 ) continue;
      float tsEnv = smoothstep( tsLmax - 1.25, tsLmax + 0.5, tsLvl );
      // mip level of the baked noise: texels per pixel at this band (biased sharp; the band is faded
      // out before its features get smaller than ~2 px anyway)
      float tsLod = max( log2( tsPx * exp2( tsLvl ) * TS_NOISE_R ) - 1.0, 0.0 );
      if ( wIso > 1e-3 ) {
        vec4 tsN = tsBand( tsLvl, ivec3( 0 ), tsLocal, tsTw, tsLod ) * 1.5;
        vec4 tsS = vec4( 0.0 );
        if ( tsEnv > 1e-3 ) {
          tsS += wSmooth * 0.22 * tsN;
          // skin: fine furrow network + pores
          if ( wSkin > 1e-3 ) {
            // furrows along two directions (noise stretched 4x along Y / along X) -> rhomboid
            // network of the skin surface, pores at the noise peaks
            vec4 tsA = tsBand( tsLvl, ivec3( 0, - 2, 0 ), tsLocal, tsTw, tsLod ) * 1.5;
            vec4 tsB = tsBand( tsLvl, ivec3( - 2, 0, 0 ), tsLocal, tsTw, tsLod ) * 1.5;
            tsS += wSkin * ( - 0.13 * uTsSkinPat.x * tsRidge( tsA, 10.0 ) - 0.13 * uTsSkinPat.x * tsRidge( tsB, 10.0 ) - 0.45 * uTsSkinPat.y * tsStep( tsN, 0.6, 0.95 ) + 0.06 * tsN );
          }
          // mucosa: soft rounded folds (flatter where vessels show, see tsVg below: they make the picture there)
          if ( wMuc > 1e-3 ) tsS += wMuc * mix( 1.43, 1.0, smoothstep( 0.3, 0.42, vTsMat.z ) ) * ( 0.19 * tsN + 0.07 * tsRidgeSoft( tsN, 2.0 ) );
#ifndef TS_SKIN
          // bone: small round pores, darker inside, in a slightly uneven surface
          if ( wBone > 1e-3 ) {
            vec4 tsP = tsStep( tsN, 0.55, 0.95 );
            tsS += wBone * ( vec4( - 0.32 * tsP.x, - 0.64 * tsP.yzw ) * tsP.x * tsPor + 0.12 * tsN );
            tsPit += tsW * tsEnv * wBone * tsPor * tsP.x;
          }
#endif
          // brain: fine soft granular texture
          if ( wBrain > 1e-3 ) tsS += wBrain * ( 0.26 * tsN - 0.14 * tsRidgeSoft( tsN, 3.0 ) );
          // glandular: lobules separated by thin septa
          // (mostly a matter of colour: under the capsule the surface is smooth, or its highlights show a net of worms)
          if ( wGland > 1e-3 ) tsS += wGland * ( vec4( - 0.16, vec3( - 0.03 ) ) * tsRidgeSoft( tsN, 5.0 ) + 0.11 * tsN );
          // papillae, villi: a dense velvety nap
          if ( wPap > 1e-3 ) tsS += wPap * ( 0.20 * tsStep( tsN, - 0.5, 0.7 ) + 0.10 * tsN );
          // enamel: very soft waves
          if ( wEnam > 1e-3 ) tsS += wEnam * ( 0.05 * tsN );
          tsS *= tsEnv;
          tsH += tsW * tsS.x;
        }
        // faint generic unevenness at sizes the pattern does not have
        tsS += ( 1.0 - tsEnv ) * wIso * 0.06 * tsN;
        tsG += tsW * tsS.yzw;
#ifndef TS_SKIN
        // (its two lowest bands crossfade linearly: the window's own weight of the coarsest one falls to zero)
        if ( tsK < 2 ) tsGc += tsSk * tsAa * ( tsK == 0 ? 1.0 - tsLfr : tsLfr ) * tsN.yzw;
#endif
      }
#ifdef TS_FIBERS
      if ( wFib > 1e-3 && ! tsFib ) {
#else
      if ( wFib > 1e-3 ) {
#endif
        // fibres / striation: noise stretched 8x along world Y (with a muscle-fibre field: below)
        vec4 tsN = tsBand( tsLvl, ivec3( 0, - 3, 0 ), tsLocal, tsTw, tsLod ) * 1.5;
        float tsF = wFib * mix( 0.06, 0.38, tsEnv );
        tsFh += tsW * wFib * 0.38 * tsEnv * tsN.x;
        tsG += tsW * tsF * tsN.yzw;
      }
    }
#ifdef TS_FIBERS
    // fibres along the muscle-fibre field of the surface (aFiber; FIBER_GLSL tsFibreRelief)
    if ( tsFib && wFib > 1e-3 )
      tsFibreRelief( tsLf, tsLfr, tsPx, tsLmax, wFib, normalize( ( vec4( nonPerturbedNormal, 0.0 ) * viewMatrix ).xyz ), tsFh, tsG, tsBun );
#endif
    vec3 tsGv = mat3( viewMatrix ) * tsG;
    vec3 tsNb = normal - tsAmp * ( tsGv - dot( tsGv, normal ) * normal );
    float tsL = dot( tsNb, tsNb );
    if ( tsL > 1e-12 ) normal = tsNb * inversesqrt( tsL );
#ifndef TS_SKIN
    // (the film of a rough wall is no rougher)
    tsFilmG = TS_FILM_WAVE * ( mat3( viewMatrix ) * tsGc );
    diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.58, 0.45, 0.32 ), saturate( 0.8 * tsPit ) );
#endif
    // pores / furrows / pits read darker, papillae lighter
    diffuseColor.rgb *= clamp( 1.0 + 0.8 * saturate( vTsMat.z ) * ( tsH + tsFh ), 0.55, 1.25 );
    diffuseColor.rgb *= clamp( 1.0 + tsBun, 0.6, 1.3 );
    // red muscle between paler sheets of connective tissue: the bundles differ in colour, not only in relief
    float tsRed = saturate( 1.0 - 1.6 * diffuseColor.g / max( diffuseColor.r, 1e-4 ) );
    diffuseColor.rgb *= max( vec3( 1.0 ) + tsRed * tsFh * vec3( 1.1, 3.6, 3.2 ), 0.3 );
  }
#ifndef TS_SKIN
  // the fine relief of a mucosa shades itself at a flat angle: dark edges between folds and rings, without the grain
  // (little on the smooth linings of the heart and the gums, none in a vessel)
  diffuseColor.rgb *= 1.0 - 0.5 * smoothstep( 0.2, 0.45, vTsMat.z ) * tsFilm * ( 1.0 - smoothstep( 0.0, 0.6, abs( dot( nonPerturbedNormal, normalize( vViewPosition ) ) ) ) );
#endif
#if ! defined( TISSUE_GLASS ) && ! defined( TS_SKIN )
  {
    // living tissue is never one colour: blood-filled and paler patches, twice the size of the pattern's largest
    // feature, gone where they would be smaller than a few pixels
    float tsMl = floor( tsLmax + 0.5 ) - 1.0;
    float tsMk = smoothstep( 3.0, 9.0, exp2( - tsMl ) / tsPx );
    float tsVd = 1.0;
    if ( tsMk > 0.0 ) {
      float tsM = tsBand( tsMl, ivec3( 0 ), tsLocal, tsTw, max( log2( tsPx * exp2( tsMl ) * TS_NOISE_R ), 0.0 ) ).x * 1.5 * tsMk * uTsMottle;
      tsM *= 1.0 - 0.6 * ( wBone + wEnam + wFib );
      diffuseColor.rgb *= vec3( 1.0 ) + tsM * vec3( 0.13, 0.26, 0.22 );
      tsVd = clamp( 0.8 + 1.4 * tsM, 0.25, 1.0 );
      // the connective-tissue sheet over a muscle or an organ: thin milky patches, denser at grazing view
      float tsFas = ( 1.0 - wBone - wEnam - wMuc - wPap ) * uTsMottle * ( 1.0 - tsBloodless( diffuseColor.rgb ) );
      float tsNv = 1.0 - saturate( abs( dot( nonPerturbedNormal, normalize( vViewPosition ) ) ) );
      float tsLum = dot( diffuseColor.rgb, vec3( 0.3, 0.55, 0.15 ) );
      diffuseColor.rgb = mix( diffuseColor.rgb, vec3( 1.25, 0.95, 0.86 ) * ( 0.09 + tsLum ), saturate( tsFas * tsMk * ( 0.10 + 0.13 * tsM + 0.35 * tsNv * tsNv ) ) );
    }
    // vessels shining through a mucosa, more in some places than in others: a matter of colour only (none in the
    // lining of a vessel or of the heart: their relief is too low; none on the back of the tongue, rougher than the gut)
    float tsVg = tsFilm * ( 1.0 - vTsPatB.z * ( 0.35 + 0.65 * smoothstep( 0.31, 0.34, vTsMat.x ) ) ) * 0.88 * smoothstep( 0.3, 0.42, vTsMat.z ) * tsVd;
    if ( tsVg > 0.0 ) diffuseColor.rgb *= mix( vec3( 1.0 ), vec3( 0.70, 0.29, 0.31 ), tsVg * tsVessels( tsLocal, ( vec4( nonPerturbedNormal, 0.0 ) * viewMatrix ).xyz, tsTw, tsPx ) );
  }
#endif
}
`;

/** The wet film is smoother than the tissue under it but follows the big folds. */
export const TISSUE_FRAG_CLEARCOAT_NORMAL = /* glsl */ `
#ifdef USE_CLEARCOAT
  clearcoatNormal = normalize( nonPerturbedNormal + ( normal - nonPerturbedNormal ) * ( 0.8 + 0.8 * ( vTsPatA.y + vTsPatB.z - tsFilm ) ) );
#ifndef TS_SKIN
  // on mucosa the film fills the fine relief and only sways with the coarsest: one soft highlight per fold (rippling
  // with the tissue it broke into hundreds of shards, crumpled foil)
  clearcoatNormal = normalize( mix( clearcoatNormal, normalize( nonPerturbedNormal - ( tsFilmG - dot( tsFilmG, nonPerturbedNormal ) * nonPerturbedNormal ) ), tsFilm ) );
#endif
#endif
`;

/**
 * Wetness → clearcoat-like highlight. After lights_physical_fragment.
 * Relief finer than a pixel widens the lobes (Tokuyoshi & Kaplanyan 2019, "Improved Geometric Specular
 * Antialiasing"): highlights over rough wet walls are soft sheens with a few sharp glints, not torn white scraps.
 */
export const TISSUE_FRAG_MATERIAL = /* glsl */ `
{
  vec3 tsDu = dFdx( normal ), tsDv = dFdy( normal );
  float tsVar = min( 0.16 * ( dot( tsDu, tsDu ) + dot( tsDv, tsDv ) ), 0.08 );
  material.roughness = sqrt( sqrt( saturate( pow2( pow2( material.roughness ) ) + tsVar ) ) );
#ifdef USE_CLEARCOAT
  geometryRoughness = max( geometryRoughness, 0.45 * sqrt( sqrt( tsVar ) ) );
#endif
}
#ifdef USE_CLEARCOAT
  // (tissue under water mirrors little of its own: both glosses together made a milky veil round every highlight)
  material.specularColor *= 1.0 - 0.6 * tsFilm;
  // (three reads this one for the lamp)
  material.specularColorBlended *= 1.0 - 0.6 * tsFilm;
  material.specularF90 *= 1.0 - 0.6 * tsFilm;
  material.clearcoat = saturate( tsWet * uTsCoat );
  material.clearcoatRoughness = min( max( mix( 0.4, mix( 0.12, 0.10, tsFilm ), tsWet ), 0.045 ) + geometryRoughness, 1.0 );
#endif
`;

/**
 * Sulcal clefts. The walls of a sulcus face each other across ≈ 1 mm ('brain_sulcus' cortex: the
 * brain pattern with a matte, dry surface — roughness ≥ CLEFT_ROUGH, no other brain tissue is that
 * rough). Seen edge-on — the long flat walls of the stem of the lateral sulcus from below — the
 * opposite wall hides the studio lights and the environment, but the shader lit them as an open
 * surface: a grey-blue band (Fresnel reflection of the cool rim light and environment at grazing
 * angles). The light reaching such a wall falls off towards grazing view, so the cleft reads dark.
 * Before opaque_fragment.
 */
export const CLEFT_ROUGH = 0.8;
export const TISSUE_FRAG_CLEFT = /* glsl */ `
#ifndef TISSUE_GLASS
{
  float tsCleft = vTsPatB.x * smoothstep( ${(CLEFT_ROUGH - 0.05).toFixed(2)}, ${(CLEFT_ROUGH + 0.05).toFixed(2)}, vTsMat.x );
  if ( tsCleft > 0.0 ) {
    float tsNv = abs( dot( nonPerturbedNormal, geometryViewDir ) );
    outgoingLight *= 1.0 - tsCleft * 0.85 * ( 1.0 - smoothstep( 0.06, 0.6, tsNv ) );
  }
}
#endif
`;

/** Cavity occlusion, X-ray (body) and glass alpha. Before opaque_fragment. */
export const TISSUE_FRAG_ALPHA = /* glsl */ `
${TISSUE_FRAG_CLEFT}
${CAVITY_FRAG_APPLY}
#ifdef TISSUE_XRAY
{
  float tsXf = 1.0 - saturate( abs( dot( nonPerturbedNormal, geometryViewDir ) ) );
#ifdef TS_SKIN
  // clean blue glass with a glowing contour: its own light, not the albedo's (cloth and hair were dark patches)
  tsXf *= tsXf * tsXf;
  outgoingLight = mix( outgoingLight, vec3( 0.30, 0.70, 1.25 ) * ( 0.10 + 2.4 * tsXf ) + 0.05 * dot( outgoingLight, vec3( 0.2126, 0.7152, 0.0722 ) ), uTsXray );
  diffuseColor.a = mix( diffuseColor.a, 0.05 + 0.85 * tsXf, uTsXray );
#else
  tsXf *= tsXf;
  outgoingLight = mix( outgoingLight, outgoingLight * 0.55 + uTsXrayRim * tsXf, uTsXray );
  diffuseColor.a = mix( diffuseColor.a, 0.07 + 0.55 * tsXf, uTsXray );
#endif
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
  // light passes through the thin fibrous sheet and comes out warm: ivory, not grey glass
  outgoingLight *= mix( vec3( 1.0 ), vec3( 1.5, 1.27, 1.1 ), smoothstep( 0.05, 0.4, vTsMat.x ) );
  // highlights make the film locally opaque (reflection dominates), but never fully
  float tsSpec = min( dot( totalSpecular * vTsOcc, vec3( 0.3333 ) ), 0.5 );
  diffuseColor.a = clamp( tsBase + 0.5 * tsGf + tsSpec, 0.0, 0.92 );
  // a membrane the camera flies through (valve cusps on a tour, the eardrum, the cornea) dissolves
  // near the camera instead of being cut by the near plane into ragged triangles: within ~1 observer
  // size at rest, farther ahead while the camera moves (materials.ts glassNearRange)
  diffuseColor.a *= smoothstep( uTsGlassNear.x, uTsGlassNear.y, length( vViewPosition ) / max( uTsScale, 1e-9 ) );
  // crossing a glass surface (into the cornea, between the lens layers) the glass beyond fades in (materials.ts GLASS_WALL)
  diffuseColor.a *= uTsGlassWall;
}
#endif
`;

export interface ShaderLike {
  vertexShader: string;
  fragmentShader: string;
  uniforms: Record<string, { value: unknown }>;
}

/**
 * Patch a MeshPhysicalMaterial shader in place. Returns the include points that were not found.
 * `variant` 'skin': the textured scan skin (render/skin; defines TS_SKIN + TS_NO_AMAT) — its tissue
 * parameters come from the surface-class mask and the roughness map (skinGlsl.ts) instead of aMat.
 */
export function patchTissueShader(shader: ShaderLike, uniforms: Record<string, { value: unknown }>, variant: 'tissue' | 'skin' = 'tissue'): string[] {
  const skin = variant === 'skin';
  Object.assign(shader.uniforms, uniforms, CAVITY_UNIFORMS, PHYSIO_UNIFORMS, EYE_LOOK_UNIFORMS);
  bindLightUniforms(shader.uniforms);
  shader.uniforms.uTsLampSpec = LAMP_SPEC;
  shader.uniforms.uTsPull ??= { value: 0 };
  shader.uniforms.uTsPullAll ??= { value: 0 };
  shader.uniforms.uTsRootC ??= { value: new Vector3() };
  shader.uniforms.uTsRootN ??= { value: new Vector3() };

  const v = new ChunkPatcher(shader.vertexShader);
  v.after('common', VERTEX_DEPTH_PULL_PARS + TISSUE_VERT_PARS + CAVITY_VERT_PARS + physioVertPars());
  v.after('begin_vertex', PHYSIO_VERT_BEGIN);
  v.after('project_vertex', TISSUE_VERT_MAIN + CAVITY_VERT_MAIN);

  const f = new ChunkPatcher(shader.fragmentShader);
  f.after('common', TISSUE_FRAG_PARS + CAVITY_FRAG_PARS + PHYSIO_FRAG_PARS + (skin ? SKIN_FRAG_PARS : '') + EYE_LOOK_FRAG_PARS);
  f.after('clipping_planes_fragment', PHYSIO_FRAG_GLASS + TISSUE_FRAG_UNDERLAY);
  f.replace('lights_pars_begin', LIGHTS_PARS_SCALE_FREE);
  f.after('color_fragment', TISSUE_FRAG_COLOR);
  f.replace('roughnessmap_fragment', skin ? SKIN_FRAG_MATERIAL : TISSUE_FRAG_ROUGHNESS);
  f.after('normal_fragment_begin', TISSUE_FRAG_NORMAL_FIX);
  f.after('normal_fragment_maps', TISSUE_FRAG_NORMAL + EYE_LOOK_FRAG);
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
  f.before('lights_fragment_end', TISSUE_FRAG_ENV_SPEC);
  f.after('lights_fragment_end', CAVITY_FRAG_DIRECT);
  f.before('opaque_fragment', TISSUE_FRAG_ALPHA);
  f.after('fog_fragment', HAZE_FRAG);
  patchVertexLogDepth(v, f, VERTEX_DEPTH_PULL);

  shader.vertexShader = v.src;
  shader.fragmentShader = f.src;
  return [...v.missing.map((m) => `vertex:${m}`), ...f.missing.map((m) => `fragment:${m}`)];
}
