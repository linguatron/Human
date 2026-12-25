/**
 * GLSL of the micro level: noise and cellular patterns, the light model of small wet translucent
 * bodies, and one "look" per family of structures (vertex deformation + fragment detail).
 *
 * All patterns live in the instance's own space `vMcP` (units of ProtoDef.size, before the bend), so
 * they are glued to the structure; every frequency fades out where it falls below the pixel size
 * (`mcPx` = size of a pixel in the same units), so nothing shimmers at a distance.
 *
 * The lamp of the endoscope sits at the camera, which alone gives flat, plastic looking cells: the
 * side facing the lens is lit, the outline goes black. Real tissue at this scale is lit by light that
 * has scattered inside it. `mcIrr` collects the light arriving at the point whatever its direction,
 * and the looks give part of it back as glow at thin edges and tips, and as bounce light from the
 * tissue around — always in proportion to the lamp, so exposure and falloff stay those of the scene.
 */

import { POLAR_S } from './geometries';
import { MOSAIC_FRAG, MOSAIC_SHAPE, MOSAIC_VERT, MOSAIC_VERT_PARS } from './mosaicGlsl';

/**
 * Vertex shader declarations shared by all looks. aSeed = three random numbers and, packed, how far the
 * instance is there (whole part / 63: 1 in full, 0 gone) with the phase of the cilia or the place along
 * a fibre (fraction).
 */
export const MC_VERT_PARS = /* glsl */ `
attribute vec4 aSeed;
uniform float uMcTime;
uniform float uMcShare;
uniform float uMcSize;
uniform float uMcPix;
uniform vec2 uMcBias;
uniform vec3 uMcOrg;
varying vec3 vMcP;
varying vec4 vMcS;
varying vec4 vMcUp;
varying vec4 vMcC;
varying vec3 vMcW;
`;

/** After <project_vertex>: the way up and the fade; the place in the world (units of size, modulo 64). */
export const MC_VERT_PLACE = /* glsl */ `
vMcUp = vec4( ( modelViewMatrix * vec4( instanceMatrix[ 1 ].xyz, 0.0 ) ).xyz / max( length( instanceMatrix[ 1 ].xyz ), 1e-20 ), floor( aSeed.w ) / 63.0 );
vMcW = uMcOrg + ( instanceMatrix * vec4( transformed, 1.0 ) ).xyz / uMcSize;
`;

/**
 * Depth test of surface structures as if they stood a little nearer to the lens (uMcBias: a tenth
 * of their size and 1 % of the distance, more for cups and villi): the wall is meshed coarser than its curvature, and it showed through the floors
 * of cups and cells standing on the exact surface (after the logarithmic depth of shaderUtil.ts: its
 * derivative × the shift). An instance about to go loses the shift and sinks into the wall.
 */
export const MC_VERT_DEPTH = /* glsl */ `
#ifdef USE_LOGARITHMIC_DEPTH_BUFFER
  {
    float w = max( gl_Position.w, 0.0 );
    float near_ = ( uMcBias.x * length( instanceMatrix[ 0 ].xyz ) + uMcBias.y * w ) * smoothstep( 0.0, 0.2, floor( aSeed.w ) / 63.0 );
    gl_Position.z -= min( near_, 0.4 * w ) * 1.4426950 / ( 1.0 + w ) * logDepthBufFC * w;
  }
#endif
`;

/** Fragment shader declarations shared by all looks: noise, cells, relief, plasma, light model. */
export const MC_FRAG_PARS = /* glsl */ `
uniform float uMcTime;
uniform float uMcSize;
uniform float uMcSoft;
uniform float uMcNearK;
uniform vec3 uMcReach;
uniform vec2 uMcRoot;
uniform vec3 uMcWall;
varying vec3 vMcP;
varying vec4 vMcS;
varying vec4 vMcUp;
varying vec4 vMcC;
varying vec3 vMcW;

float mcHash( vec2 p ) {
  vec3 q = fract( vec3( p.xyx ) * 0.1031 );
  q += dot( q, q.yzx + 33.33 );
  return fract( ( q.x + q.y ) * q.z );
}
vec2 mcHash2( vec2 p ) {
  vec3 q = fract( vec3( p.xyx ) * vec3( 0.1031, 0.1030, 0.0973 ) );
  q += dot( q, q.yzx + 33.33 );
  return fract( ( q.xx + q.yz ) * q.zy );
}
float mcHash3( vec3 p ) {
  p = fract( p * 0.1031 );
  p += dot( p, p.zyx + 31.32 );
  return fract( ( p.x + p.y ) * p.z );
}
/** Smooth value noise, 0…1. */
float mcNoise( vec3 x ) {
  vec3 i = floor( x ), f = fract( x );
  f = f * f * ( 3.0 - 2.0 * f );
  return mix(
    mix( mix( mcHash3( i ), mcHash3( i + vec3( 1, 0, 0 ) ), f.x ), mix( mcHash3( i + vec3( 0, 1, 0 ) ), mcHash3( i + vec3( 1, 1, 0 ) ), f.x ), f.y ),
    mix( mix( mcHash3( i + vec3( 0, 0, 1 ) ), mcHash3( i + vec3( 1, 0, 1 ) ), f.x ), mix( mcHash3( i + vec3( 0, 1, 1 ) ), mcHash3( i + vec3( 1, 1, 1 ) ), f.x ), f.y ), f.z );
}
float mcFbm( vec3 x ) {
  return 0.55 * mcNoise( x ) + 0.3 * mcNoise( x * 2.13 + 7.1 ) + 0.15 * mcNoise( x * 4.31 + 3.7 );
}
/**
 * Voronoi cells: x = distance to the cell's centre, y = distance to its border (exact for the two
 * nearest sites), z = random number of the cell. \`per\`: period along x in cells (0: none).
 */
vec3 mcCells( vec2 p, float per, float jit ) {
  vec2 i = floor( p ), f = p - i, r1 = vec2( 9.0 ), r2 = vec2( 9.0 );
  float d1 = 99.0, d2 = 99.0, id = 0.0;
  for ( int b = - 1; b <= 1; b ++ ) for ( int a = - 1; a <= 1; a ++ ) {
    vec2 g = vec2( float( a ), float( b ) ), c = i + g;
    if ( per > 0.0 ) c.x = mod( c.x, per );
    vec2 r = g + 0.5 + ( mcHash2( c ) - 0.5 ) * jit - f;
    float d = dot( r, r );
    if ( d < d1 ) { d2 = d1; r2 = r1; d1 = d; r1 = r; id = mcHash( c + 17.3 ); }
    else if ( d < d2 ) { d2 = d; r2 = r; }
  }
  return vec3( sqrt( d1 ), ( d2 - d1 ) / ( 2.0 * length( r2 - r1 ) + 1e-5 ), id );
}
/**
 * Net of round tubes with rounded meshes: x = height of the tube (0 in the middle of a mesh, 1 on the
 * tube), yz = its exact slope along p, w = random number of the mesh. The meshes are soft blobs that add
 * up, so there is no crease anywhere; the exact slope keeps the relief free of steps between pixels.
 */
vec4 mcNet( vec2 p, float jit, float lo, float hi ) {
  vec2 i = floor( p ), f = p - i, g = vec2( 0.0 );
  float S = 0.0, id = 0.0;
  for ( int b = - 1; b <= 1; b ++ ) for ( int a = - 1; a <= 1; a ++ ) {
    vec2 c = vec2( float( a ), float( b ) ), h = mcHash2( i + c );
    vec2 r = f - c - 0.5 - ( h - 0.5 ) * jit;
    float e = exp( - 8.5 * dot( r, r ) );
    S += e; id += h.x * e; g -= 17.0 * r * e;
  }
  float x = clamp( ( S - lo ) / ( hi - lo ), 0.0, 1.0 );
  return vec4( 1.0 - x * x * ( 3.0 - 2.0 * x ), - g * 6.0 * x * ( 1.0 - x ) / ( hi - lo ), id / max( S, 1e-4 ) );
}
/** Pits scattered over a surface in the world's own space (no seams between instances): 0…1, 1 the middle. */
float mcPits( vec3 p, float r ) {
  vec3 i = floor( p ), f = p - i;
  float m = 0.0;
  for ( int c = - 1; c <= 1; c ++ ) for ( int b = - 1; b <= 1; b ++ ) for ( int a = - 1; a <= 1; a ++ ) {
    vec3 g = vec3( float( a ), float( b ), float( c ) ), q = mod( i + g, 64.0 );
    vec3 o = g + 0.5 + 0.7 * ( vec3( mcHash3( q ), mcHash3( q + 71.3 ), mcHash3( q + 139.7 ) ) - 0.5 ) - f;
    m = max( m, 1.0 - dot( o, o ) / ( r * r ) );
  }
  return max( m, 0.0 );
}
/** 1 where a pattern of this frequency (cycles per unit) is resolved by the pixels, 0 where not. */
float mcFine( float px, float freq ) { return 1.0 - smoothstep( 0.22, 0.55, px * freq ); }

/** Normal bent by a height field given in units of size (screen-space derivatives). */
vec3 mcRelief( vec3 n, vec3 p, float h ) {
  vec3 sx = dFdx( p ), sy = dFdy( p );
  vec3 r1 = cross( sy, n ), r2 = cross( n, sx );
  float det = dot( sx, r1 );
  vec3 g = sign( det ) * ( dFdx( h ) * r1 + dFdy( h ) * r2 );
  // slopes above ≈ 60° come from the pixel grid, not from the relief
  float gl = length( g ), lim = 1.7 * abs( det );
  if ( gl > lim ) g *= lim / gl;
  return normalize( abs( det ) * n - g );
}
/** The same for a height whose slope \`g\` along the pattern's coordinates \`q\` is known. */
vec3 mcReliefG( vec3 n, vec3 p, vec2 g, vec2 q ) {
  vec3 sx = dFdx( p ), sy = dFdy( p );
  vec3 r1 = cross( sy, n ), r2 = cross( n, sx );
  float det = dot( sx, r1 );
  vec3 G = sign( det ) * ( dot( g, dFdx( q ) ) * r1 + dot( g, dFdy( q ) ) * r2 );
  float gl = length( G ), lim = 1.2 * abs( det );
  if ( gl > lim ) G *= lim / gl;
  return normalize( abs( det ) * n - G );
}
`;

/** The light model: replaces RE_Direct of three.js (after <lights_physical_pars_fragment>). */
export const MC_LIGHT_PARS = /* glsl */ `
/** light arriving at the point, whatever the facing */
vec3 mcIrr = vec3( 0.0 );
/** how far light creeps around the terminator, per channel (red travels farthest in tissue) */
vec3 mcWrap = vec3( 0.4, 0.22, 0.18 );
float mcSpec = 1.0;
/** compensation of the lamp's falloff right in front of the lens */
float mcNear = 1.0;

void RE_Direct_Micro( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
  IncidentLight l = directLight;
  l.color *= mcNear;
  mcIrr += l.color;
  ReflectedLight r = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
  RE_Direct_Physical( l, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, r );
  reflectedLight.directSpecular += r.directSpecular * mcSpec;
  vec3 d = saturate( ( dot( geometryNormal, l.direction ) + mcWrap ) / ( 1.0 + mcWrap ) );
  reflectedLight.directDiffuse += l.color * d * BRDF_Lambert( material.diffuseColor );
}
#undef RE_Direct
#define RE_Direct RE_Direct_Micro
`;

/**
 * Colour of the blood plasma seen along a view-space direction: light scattered by countless cells
 * out of focus — brighter along the vessel and where the lamp points, dark towards the walls, with
 * slow clouds. Shared by the backdrop, the red cells (their haze) and the far cells (plasma.ts).
 */
export const MC_PLASMA = /* glsl */ `
uniform vec3 uMcAxis;
uniform float uMcLamp;
uniform float uMcHaze;
float mcPlHash( vec3 p ) {
  p = fract( p * 0.1031 );
  p += dot( p, p.zyx + 31.32 );
  return fract( ( p.x + p.y ) * p.z );
}
float mcPlNoise( vec3 x ) {
  vec3 i = floor( x ), f = fract( x );
  f = f * f * ( 3.0 - 2.0 * f );
  return mix(
    mix( mix( mcPlHash( i ), mcPlHash( i + vec3( 1, 0, 0 ) ), f.x ), mix( mcPlHash( i + vec3( 0, 1, 0 ) ), mcPlHash( i + vec3( 1, 1, 0 ) ), f.x ), f.y ),
    mix( mix( mcPlHash( i + vec3( 0, 0, 1 ) ), mcPlHash( i + vec3( 1, 0, 1 ) ), f.x ), mix( mcPlHash( i + vec3( 0, 1, 1 ) ), mcPlHash( i + vec3( 1, 1, 1 ) ), f.x ), f.y ), f.z );
}
vec3 mcPlasma( vec3 dirView, float detail ) {
  vec3 w = dirView * mat3( viewMatrix );
  float along = abs( dot( w, uMcAxis ) );
  float lamp = smoothstep( 0.35, 1.0, - dirView.z );
  float c = 0.5;
  if ( detail > 0.0 ) {
    vec3 q = w * 2.6 + uMcAxis * uMcTime * 0.05;
    c = 0.62 * mcPlNoise( q ) + 0.38 * mcPlNoise( q * 2.3 + 5.0 );
  }
  float g = ( 0.1 + 0.55 * along * along * along + 0.5 * lamp ) * ( 0.35 + 1.3 * c );
  vec3 deep = vec3( 0.022, 0.0016, 0.0018 ), warm = vec3( 0.19, 0.017, 0.008 );
  return mix( deep, warm, clamp( g, 0.0, 1.0 ) ) * uMcLamp;
}
`;

// ───────────────────────────── looks: vertex ─────────────────────────────

/**
 * Vertex code of each look, run on \`mcPos\` (local position) and \`objectNormal\` (local normal)
 * before the instance matrix. \`vMcP\` was set to the undeformed position.
 */
export const MC_VERT_LOOK: Record<string, string> = {
  tissue: '',
  // (vMcC.x = 1: fungiform)
  papilla: 'vMcC.x = aSeed.y < uMcShare ? 1.0 : 0.0;\n',
  // red cells are never perfect discs: folded a little along one axis, the rim gently wavy
  blood: /* glsl */ `
  {
    vec2 k = ( aSeed.xy - 0.5 ) * vec2( 0.42, 0.26 );
    float a = atan( mcPos.z, mcPos.x ), r2 = dot( mcPos.xz, mcPos.xz );
    float wob = ( aSeed.z - 0.5 ) * 0.22;
    // y += f(x, z): the normal shears with the gradient of f (exact for a height shear)
    float f = k.x * mcPos.x * mcPos.x + k.y * mcPos.z * mcPos.z + wob * r2 * mcPos.x;
    vec2 g = vec2( 2.0 * k.x * mcPos.x + wob * ( r2 + 2.0 * mcPos.x * mcPos.x ), 2.0 * k.y * mcPos.z + 2.0 * wob * mcPos.x * mcPos.z );
    float ring = smoothstep( 0.05, 0.25, r2 );
    float e = 1.0 + ring * 0.05 * ( sin( 2.0 * a + aSeed.x * 6.28 ) * aSeed.y + 0.5 * sin( 3.0 * a + aSeed.z * 6.28 ) );
    mcPos.xz *= e;
    mcPos.y += f;
    objectNormal = normalize( vec3( objectNormal.x - g.x * objectNormal.y, objectNormal.y, objectNormal.z - g.y * objectNormal.y ) );
  }
`,
  cell: '',
  platelet: '',
  // fibres run in long shallow waves of their own
  fibre: /* glsl */ `
  {
    // the place along the endless fibre: overlapping segments of one lane draw the same waves
    float X = fract( aSeed.w ) * 64.0 + mcPos.x, lane = aSeed.x * 6.2832, kind = aCil.z;
    float rs = kind > 1.5 && kind < 2.5 ? mix( 0.72, 1.02, aSeed.y ) : 1.0, dr = 0.0;
    vMcS.w = aSeed.y;
    if ( kind > 1.5 && kind < 2.5 ) {
      // a node of Ranvier in the middle of every other segment: the myelin thins out towards it
      float node = step( 0.5, fract( sin( floor( fract( aSeed.w ) * 640.0 ) * 12.9898 ) * 43758.5453 ) );
      float at_ = clamp( ( abs( mcPos.x ) - 0.03 ) / 0.8, 0.0, 1.0 );
      rs *= 1.0 - 0.2 * node * ( 1.0 - at_ * at_ * ( 3.0 - 2.0 * at_ ) );
      dr = 0.2 * node * 6.0 * at_ * ( 1.0 - at_ ) / 0.8 * 0.5 * sign( mcPos.x );
      vMcS.w = node;
    }
    vec2 o = ( mcPos.yz - aCil.xy ) * rs, c = aCil.xy;
    // (all periods divide LANE_WRAP)
    float a1 = X * 0.3927 + lane, a2 = X * 0.6872 + lane * 3.0;
    vec2 at = vec2( 0.03 * sin( a2 ) - 0.09 * aSeed.z, 0.03 * sin( a1 ) ), sl = vec2( 0.0206 * cos( a2 ), 0.0118 * cos( a1 ) );
    if ( kind > 3.5 ) { at = vec2( 0.0 ); sl = at; }
    else if ( kind < 1.5 ? kind > 0.5 : kind > 2.5 ) {
      // thin fibres and capillaries wind in the groove
      float a3 = X * 1.1781 + lane * 5.0 + c.y * 40.0, a4 = X * 0.7854 + lane * 2.0 + c.y * 60.0;
      at += vec2( 0.03 * sin( a4 ), 0.055 * sin( a3 ) ); sl += vec2( 0.0236 * cos( a4 ), 0.0648 * cos( a3 ) );
    }
    // the ends dive into the next segment of the fibre
    // (beyond the place where the next segment has taken over)
    float e0 = kind > 1.5 ? 0.87 : 0.76;
    float e = kind > 3.5 ? 0.0 : max( abs( mcPos.x ) / aCil.w - e0, 0.0 ) / ( 1.0 - e0 );
    at.x -= 0.95 * e * e; sl.x -= 1.9 * e / ( ( 1.0 - e0 ) * aCil.w ) * sign( mcPos.x );
    vMcC = vec4( X, objectNormal.yz, kind );
    mcPos.yz = c + at + o * ( 1.0 - 0.3 * e );
    objectNormal = normalize( objectNormal - vec3( dot( sl, objectNormal.yz ) + dr, 0.0, 0.0 ) );
  }
`,
  neuron: /* glsl */ `
  vMcC = aCil;
`,
  // cilium beat: a straight, fast effective stroke, a curled slow recovery close to the cell; the
  // phase (aSeed.w) runs over the epithelium as a metachronal wave. aCil = root x, root z, height
  // along the cilium 0…1, its length (0: the cell body, which does not move; −1: the canopy, the soft
  // surface of the carpet at the height aCil.z). vMcC = height, kind (0 cell, 1 goblet cell, 2 cilium,
  // 3 canopy), random number of the cilium, how well a cilium is resolved by the pixels
  cilia: /* glsl */ `
  vMcC = vec4( aCil.z, aCil.w > 0.0 ? 2.0 : aCil.w < 0.0 ? 3.0 : aCil.x, 0.5, 1.0 );
  if ( aCil.w != 0.0 ) {
    bool hair = aCil.w > 0.0;
    float h = aCil.z, L = hair ? aCil.w : 1.0, rnd = fract( sin( aCil.x * 127.1 + aCil.y * 311.7 + aSeed.x * 74.7 ) * 4375.85 );
    // the thinner than a pixel, the wider it is drawn and the less it stands out of its neighbours
    float px = 0.045 * uMcSize * uMcPix / max( length( instanceMatrix[ 3 ].xyz ), 1e-9 );
    float seen = smoothstep( 0.8, 2.6, px );
    float u = fract( uMcTime * 0.85 - fract( aSeed.w ) - aCil.x * 0.06 + 0.05 * sin( aCil.y * 21.0 ) );
    float eff = smoothstep( 0.0, 0.32, u ), rec = smoothstep( 0.32, 1.0, u );
    float a0 = mix( - 0.55, 0.62, eff - rec );
    float curl = ( u < 0.32 ? 0.35 * sin( u / 0.32 * 3.1416 ) : - 1.5 * sin( ( u - 0.32 ) / 0.68 * 3.1416 ) ) + 0.25;
    if ( hair ) curl += 0.14 * sin( aCil.x * 37.0 + aCil.y * 51.0 );
    float side = ( hair ? 0.07 * sin( aCil.x * 43.0 - aCil.y * 29.0 ) : 0.0 ) - 0.7 * rec * ( 1.0 - rec );
    float c = abs( curl ) < 0.02 ? 0.02 : curl;
    float A = a0 + c * h;
    vec3 T = vec3( sin( A ), cos( A ), 0.0 ), N = vec3( T.y, - T.x, 0.0 );
    vec3 tip = vec3( ( cos( a0 ) - cos( A ) ) / c, ( sin( A ) - sin( a0 ) ) / c, side * h * h ) * L;
    // light on the carpet as a whole: the slope of the hairs' tips, which makes the wave visible
    vec3 whole = normalize( vec3( - 0.75 * T.x, 1.0, - 0.5 * side ) );
    if ( hair ) {
      // (the outer ones lean outwards and close the gaps between the cells)
      vec2 lean = aCil.xy * 0.3;
      mcPos = vec3( aCil.x, mcPos.y - h * L, aCil.y ) + tip + vec3( lean.x, 0.0, lean.y ) * h;
      T = normalize( T + vec3( lean.x, 0.0, lean.y + 2.0 * side * h ) );
      // a ribbon turned to the lens, shaded as a round thread
      mat3 im = mat3( instanceMatrix );
      vec3 eye = - ( instanceMatrix[ 3 ].xyz * im ) / vec3( dot( im[ 0 ], im[ 0 ] ), max( dot( im[ 1 ], im[ 1 ] ), 1e-24 ), dot( im[ 2 ], im[ 2 ] ) ) - mcPos;
      vec3 across = cross( T, eye );
      across /= max( length( across ), 1e-6 );
      float half_ = position.x - aCil.x;
      mcPos += across * half_ * clamp( 1.3 / px, 1.0, 3.2 );
      vec3 n = normalize( cross( across, T ) * 0.62 + across * sign( half_ ) * 0.78 );
      objectNormal = normalize( mix( whole, n, 0.2 + 0.8 * seen ) );
    } else {
      mcPos += tip - vec3( 0.0, h, 0.0 );
      objectNormal = normalize( mix( whole, objectNormal, 0.25 ) );
    }
    vMcC.zw = vec2( rnd, seen );
    vMcS.w = 0.5 + 0.5 * cos( ( u - 0.3 ) * 6.2832 );
  }
`,
};

/** The finger of a villus bent by its own random curve, and a slow sway of the free end. */
const VILLUS_BEND = /* glsl */ `
    {
      float y = max( mcPos.y - 0.12, 0.0 ), a = aSeed.y * 40.0;
      vec2 g = vec2( cos( a ), sin( a ) ) * ( 0.05 + 0.2 * aSeed.x ) + 0.035 * vec2( sin( uMcTime * 0.55 + aSeed.x * 17.0 ), cos( uMcTime * 0.43 + aSeed.z * 23.0 ) );
      mcPos.xz += g * y * y;
      objectNormal.y -= dot( 2.0 * g * y, objectNormal.xz );
      objectNormal = normalize( objectNormal );
    }
`;
for (const k of [...Object.keys(MOSAIC_SHAPE), 'alveoli']) MC_VERT_LOOK[k] = MOSAIC_VERT(POLAR_S, k === 'villi' ? VILLUS_BEND : '');

/** Extra vertex declarations of a look. */
export const MC_VERT_LOOK_PARS: Record<string, string> = {
  cilia: 'attribute vec4 aCil;\n',
  fibre: 'attribute vec4 aCil;\n',
  neuron: 'attribute vec4 aCil;\n',
};
for (const k of Object.keys(MOSAIC_SHAPE)) MC_VERT_LOOK_PARS[k] = MOSAIC_VERT_PARS + MOSAIC_SHAPE[k];

/** GLSL of the alveolar cup, with the constants of geometries.ts ALVEOLUS (one source for both). */
export function alveolusGlsl(A: Record<'cap' | 'septum' | 'height' | 'floor' | 'mouth' | 'lip' | 'apron' | 'low', number>): string {
  const n = (x: number) => (Number.isInteger(x) ? x.toFixed(1) : String(x));
  return MOSAIC_VERT_PARS + /* glsl */ `
// s: 0 the floor's centre … 0.8 the mouth … 0.9 the crest … 1 the shared border … 1.2 the outside skirt
vec3 mcCup( vec2 d, float s, float dh ) {
  vec3 r = mcWall( d );
  // a side without a neighbour within reach: the cup stays round and small, its crest low
  float lone = smoothstep( 0.98, 1.25, r.z );
  float R1 = min( r.z, mix( 1.16, ${n(A.cap)}, lone ) );
  r.y *= R1 / r.x;
  r.x = R1;
  float t = min( s / 0.8, 1.0 );
  float psi = t * ${n(A.mouth)};
  float ri = ( r.y - ${n(A.septum)} ) * sin( psi );
  // the septa sag towards the corners, and towards a side without a neighbour they run out into a low
  // swell of the wall (a border point is equally far from both cells: they agree on the height)
  float H = ${n(A.height)} * ( 1.0 - ${n(A.low)} * smoothstep( 0.42, 1.2, r.z ) );
  float h = ${n(A.floor)} + dh + ( H - ${n(A.lip)} - ${n(A.floor)} - dh ) * ( 1.0 - cos( psi ) ) * ${n(1 / (1 - Math.cos(A.mouth)))};
  float l = clamp( ( s - 0.8 ) / 0.2, 0.0, 1.0 );
  float R = mix( ri, r.x, l * l * ( 3.0 - 2.0 * l ) * 0.5 + 0.5 * l );
  h += ${n(A.lip)} * sin( l * 1.5708 );
  // outside, where the alveoli end: a rounded shoulder running out into the tissue, never across the
  // border to a neighbour (with one right there it drops straight down inside the shared wall)
  float o = max( s - 1.0, 0.0 ) * 7.854;
  if ( o > 0.0 ) {
    R = min( R + ${n(A.apron)} * lone * sin( o ), max( r.z, r.x ) ) - 0.004 * ( 1.0 - lone );
    h -= ( H + 0.12 ) * ( 1.0 - cos( o ) );
  }
  return vec3( d.x * R, h, d.y * R );
}
vec3 mcShape( vec2 d, float s ) { return mcCup( d, s, ( aSeed.x - 0.5 ) * 0.04 ); }
`;
}

// ───────────────────────────── looks: fragment ─────────────────────────────

/** Before the look: view angle, pixel size, lens compensation. Local names, one block for all looks. */
export const MC_FRAG_BEGIN = /* glsl */ `
  vec3 mcView = normalize( vViewPosition );
  vec3 mcPu = - vViewPosition / uMcSize;
  float mcPx = 0.5 * ( length( dFdx( vMcP ) ) + length( dFdy( vMcP ) ) );
  float mcD2 = dot( vViewPosition, vViewPosition );
  {
    // the lamp falls off as 1/(d² + r0²) and is exposed for the distance uMcReach.x: nearer structures
    // follow the softer 1/(d² + k r0²), so nothing burns out in front of the lens
    float a = uMcSoft, b = uMcNearK * uMcSoft, d0 = uMcReach.x * uMcReach.x;
    if ( a > 0.0 ) mcNear = min( ( mcD2 + a ) / ( mcD2 + b ) * ( d0 + b ) / ( d0 + a ), 1.0 );
  }
  vec3 mcBase = diffuseColor.rgb;
  float mcAo = 1.0;                      // how open the point is to the light around it
  vec3 mcGlow = vec3( 0.0 );             // light coming through from behind (albedo-like)
  vec3 mcSheen = vec3( 0.0 );            // velvet: fine fuzz catching light at the outline
  vec3 mcThru = vec3( 0.0 );             // light shining through a thin wall, whatever the view angle
  float mcRimP = 2.2;
`;

/** After the look, before the light loops. */
export const MC_FRAG_SHADE = /* glsl */ `
  diffuseColor.rgb = max( mcBase, vec3( 0.0 ) );
`;

/** The same for a structure on a wall: while it sinks it takes the wall's colour and smoothness. */
export const MC_FRAG_SHADE_WALL = /* glsl */ `
  {
    float g = 1.0 - smoothstep( 0.08, 0.85, vMcUp.w );
    mcBase = mix( mcBase, uMcWall, g );
    mcAo = mix( mcAo, 0.95, g );
    mcGlow *= 1.0 - g; mcSheen *= 1.0 - g; mcThru *= 1.0 - g;
    mcSpec = mix( mcSpec, 0.7, g );
    roughnessFactor = mix( roughnessFactor, 0.34, g );
    if ( g > 0.0 ) normal = normalize( mix( normal, normalize( vMcUp.xyz ), 0.8 * g ) );
  }
  diffuseColor.rgb = max( mcBase, vec3( 0.0 ) );
`;

/** Before <opaque_fragment>: glow, bounce light and sheen, all proportional to the lamp's light here. */
export const MC_FRAG_END = /* glsl */ `
  {
    float nv = saturate( dot( normal, mcView ) );
    float rim = pow( 1.0 - nv, mcRimP );
    float up = 0.5 + 0.5 * dot( normal, normalize( vMcUp.xyz ) );
    vec3 E = mcIrr * RECIPROCAL_PI;
    // the tissue around gives warm light back, more to what faces the open lumen; and from one side
    // more than from the other (the far wall lit by the lamp), which models the forms
    float side = saturate( 0.5 + 0.5 * dot( normal, vec3( - 0.5, 0.8, 0.33 ) ) );
    vec3 bounce = diffuseColor.rgb * ( mix( vec3( 0.06, 0.025, 0.02 ), vec3( 0.16, 0.11, 0.1 ), up ) + vec3( 0.42, 0.36, 0.33 ) * side * side );
    outgoingLight = outgoingLight * mix( 0.24, 0.85, mcAo ) + E * ( bounce * mcAo + mcGlow * ( 0.35 + 0.65 * rim ) + mcSheen * rim + mcThru );
  }
`;

/** Fragment code of each look: sets mcBase, mcAo, mcGlow, mcSheen, normal, roughnessFactor. */
export const MC_FRAG_LOOK: Record<string, string> = {
  /** Default: soft moist cells with a fine irregular relief; vertex colours carry the structure. */
  tissue: /* glsl */ `
  {
    vec3 q = vMcP * uMcGrain.x + vMcS.xyz * 19.0;
    float f1 = mcFine( mcPx, uMcGrain.x ), f2 = mcFine( mcPx, uMcGrain.x * 2.9 );
    float n1 = mcNoise( q ), n2 = f2 > 0.0 ? mcNoise( q * 2.9 + 4.0 ) : 0.5;
    float h = ( n1 * f1 + 0.4 * n2 * f2 ) * uMcGrain.y;
    if ( uMcGrain.y > 0.0 ) normal = mcRelief( normal, mcPu, h );
    float v = mix( 0.5, n1, f1 ) * 0.7 + mix( 0.5, n2, f2 ) * 0.3;
    mcBase *= 0.72 + 0.56 * v;
    roughnessFactor = clamp( roughnessFactor + ( v - 0.5 ) * 0.22, 0.12, 1.0 );
    // structures standing in the tissue get less light towards their roots
    mcAo = mix( 0.16, 1.0, smoothstep( uMcRoot.x, uMcRoot.y, vMcP.y ) );
    mcGlow = mcBase * vec3( 0.62, 0.3, 0.24 ) * uMcGrain.z * mcAo;
    mcSheen = mix( mcBase, vec3( 1.0, 0.86, 0.8 ), 0.35 ) * 0.3 * uMcGrain.w * mcAo;
  }
`,

  /** Skeletal muscle fibre (kind 0), capillary (1), myelinated axon (2); vMcC = along, around, kind. */
  fibre: /* glsl */ `
  {
    float x = vMcC.x, kind = vMcC.w, a = atan( vMcC.z, vMcC.y ) / 6.2831853 + 0.5;
    // (random numbers of the lane: overlapping segments of one fibre look the same)
    vec3 sd = vMcS.xyz * 23.0;
    float n0 = mcFbm( vec3( x * 0.5, a * 5.0, sd.x ) );
    // the flanks are in the shade of the next fibre
    float open_ = smoothstep( 0.1, 0.85, vMcC.y );
    if ( kind < 0.5 ) {
      // muscle fibre: sarcomeres of 2.5 µm — dark A bands, light I bands with the thin Z line
      float fs = mcFine( mcPx, 20.0 ), ff = mcFine( mcPx, 26.0 );
      float ph = x * 20.0 + 0.5 * mcNoise( vec3( x * 0.7, a * 34.0, sd.x ) ) + 0.8 * n0;
      float w = fract( ph ), band = smoothstep( 0.08, 0.2, w ) * smoothstep( 0.68, 0.56, w );
      float zl = smoothstep( 0.05, 0.0, abs( w - 0.84 ) );
      float fib = ff > 0.0 ? mcNoise( vec3( x * 0.6, a * 74.0, sd.y ) ) : 0.5;
      // flat nuclei just under the membrane
      vec2 q = vec2( x * 0.5 + sd.z, a * 7.0 ), qi = floor( q );
      vec2 h = mcHash2( qi + floor( sd.x * 7.0 ) );
      vec2 e = ( fract( q ) - 0.25 - 0.5 * h ) / vec2( 0.09, 0.13 );
      float nuc = ( 1.0 - smoothstep( 0.7, 1.05, length( e ) ) ) * step( 0.45, fract( h.x * 7.7 ) );
      // endomysium: fine pale fibres along the membrane, denser in the grooves
      float web = smoothstep( 0.62, 0.85, mcNoise( vec3( x * 0.9 + n0 * 2.0, a * 38.0 + x * 0.8, sd.z ) ) ) * ff;
      normal = mcRelief( normal, mcPu, ( band * 0.0015 * fs + fib * 0.01 * ff ) * ( 1.0 - nuc ) + nuc * 0.012 + web * 0.006 + n0 * 0.02 );
      mcBase = mix( vec3( 0.17, 0.027, 0.026 ), vec3( 0.31, 0.066, 0.058 ), 0.6 * n0 + 0.4 * vMcS.w );
      mcBase *= mix( 1.0, mix( 1.16, 0.84, band ) - 0.16 * zl, fs ) * mix( 1.0, 0.72 + 0.56 * fib, ff );
      mcBase = mix( mcBase, vec3( 0.3, 0.07, 0.085 ), nuc * 0.55 );
      mcBase = mix( mcBase, vec3( 0.55, 0.22, 0.17 ), web * 0.22 + 0.3 * ( 1.0 - open_ ) );
      roughnessFactor = mix( 0.58, 0.44, n0 );
      mcSpec = 0.45;
      mcWrap = vec3( 0.24, 0.08, 0.065 );
      mcGlow = vec3( 0.09, 0.02, 0.015 );
      mcSheen = vec3( 0.42, 0.15, 0.115 ) * 0.34;
      mcAo = mix( 0.2, 1.0, open_ );
    } else if ( kind < 1.5 ) {
      // capillary: red cells in single file behind the thin wall
      float cells = smoothstep( 0.05, 0.7, abs( fract( x * 3.4 - uMcTime * 0.5 + n0 ) - 0.5 ) * 2.0 );
      mcBase = mix( vec3( 0.42, 0.06, 0.045 ), vec3( 0.32, 0.014, 0.014 ), cells );
      normal = mcRelief( normal, mcPu, cells * 0.006 );
      roughnessFactor = 0.3;
      mcGlow = vec3( 0.26, 0.03, 0.02 );
      mcSheen = vec3( 0.6, 0.2, 0.15 ) * 0.5;
      mcAo = mix( 0.25, 1.0, smoothstep( - 0.5, 0.7, vMcC.y ) );
    } else if ( kind < 2.5 ) {
      // myelin: soft pearl, a long faint nucleus of the Schwann cell, fine collagen fibrils; the
      // fibre narrows to the bare axon in the node of Ranvier (the middle of a segment)
      float at = abs( vMcP.x ), is = step( 0.5, vMcS.w ), node = smoothstep( 0.16, 0.03, at ) * is, para = smoothstep( 0.6, 0.12, at ) * is;
      float ff = mcFine( mcPx, 26.0 );
      float col_ = ff > 0.0 ? mcNoise( vec3( x * 0.7 + n0, a * 46.0, sd.y ) ) : 0.5;
      float str = smoothstep( 0.5, 0.9, col_ ) * ff;
      vec2 e = vec2( at - 2.4 - vMcS.x, ( fract( a + 0.2 * ( vMcS.y - 0.5 ) ) - 0.5 ) * 3.1 ) / vec2( 0.7, 0.2 );
      float nuc = 1.0 - smoothstep( 0.35, 1.1, length( e ) );
      normal = mcRelief( normal, mcPu, str * 0.006 + nuc * 0.02 + n0 * 0.03 );
      mcBase = mix( vec3( 0.58, 0.44, 0.35 ), vec3( 0.76, 0.64, 0.54 ), 0.65 * n0 + 0.35 * vMcS.z );
      mcBase = mix( mcBase, vec3( 0.8, 0.71, 0.62 ), str * 0.35 );
      mcBase = mix( mcBase, vec3( 0.52, 0.27, 0.24 ), nuc * 0.45 );
      mcBase = mix( mcBase, vec3( 0.56, 0.33, 0.25 ), max( 0.8 * node, 0.3 * para ) );
      roughnessFactor = mix( 0.5, 0.36, n0 );
      mcSpec = 0.55;
      mcWrap = vec3( 0.46, 0.3, 0.2 );
      mcGlow = vec3( 0.2, 0.125, 0.085 );
      // an impulse jumps from node to node
      float t = fract( uMcTime * 0.45 + vMcS.z * 7.0 );
      mcGlow += vec3( 1.0, 0.6, 0.32 ) * exp( - at * at * 22.0 ) * exp( - t * 9.0 ) * is;
      mcSheen = vec3( 0.62, 0.51, 0.43 ) * 0.5;
      mcAo = mix( 0.22, 1.0, open_ );
    } else if ( kind < 3.5 ) {
      // thin unmyelinated fibres winding in the groove
      mcBase = mix( vec3( 0.52, 0.27, 0.2 ), vec3( 0.66, 0.42, 0.32 ), n0 );
      roughnessFactor = 0.44;
      mcSpec = 0.6;
      mcWrap = vec3( 0.42, 0.22, 0.16 );
      mcGlow = vec3( 0.2, 0.08, 0.05 );
      mcSheen = vec3( 0.55, 0.32, 0.24 ) * 0.4;
      mcAo = mix( 0.2, 0.85, smoothstep( - 0.5, 0.8, vMcC.y ) );
    } else {
      // endoneurium: loose fibrils in the depth between the fibres
      float ff = mcFine( mcPx, 18.0 );
      float st = ff > 0.0 ? mcNoise( vec3( x * 0.8, vMcP.z * 30.0 + sin( x * 0.7 ), sd.y ) ) : 0.5;
      normal = mcRelief( normal, mcPu, st * 0.02 * ff );
      mcBase = mix( vec3( 0.3, 0.12, 0.085 ), vec3( 0.52, 0.28, 0.2 ), 0.5 * n0 + 0.5 * st );
      roughnessFactor = 0.5;
      mcSpec = 0.5;
      mcWrap = vec3( 0.36, 0.16, 0.11 );
      mcGlow = vec3( 0.12, 0.04, 0.025 );
      mcAo = 0.42;
    }
    mcBase *= vColor.rgb;
    mcGlow *= mcAo;
    mcSheen *= mcAo;
  }
`,

  /** Nerve cell: a soft translucent body; impulses run along the dendrites and the axon. */
  neuron: /* glsl */ `
  {
    float way = vMcC.x, ax = vMcC.y;
    float f1 = mcFine( mcPx, 24.0 ), f2 = mcFine( mcPx, 60.0 );
    vec3 q = vMcP * 24.0 + vMcS.xyz * 19.0;
    float n1 = mcNoise( q ), n2 = f2 > 0.0 ? mcNoise( q * 2.6 ) : 0.5, n0 = mcNoise( q * 0.2 );
    float body = 1.0 - smoothstep( 0.0, 0.03, way );
    // synaptic boutons and spines sit on the dendrites as fine knobs
    float knob = smoothstep( 0.62, 0.86, n2 ) * f2 * ( 1.0 - body ) * ( 1.0 - ax );
    normal = mcRelief( normal, mcPu, n1 * 0.004 * f1 + knob * 0.007 );
    vec3 nq = ( vMcP - vec3( 0.0, 0.05, 0.0 ) ) / 0.05;
    mcBase = vColor.rgb * mix( 0.42, 0.68, 0.6 * n1 * f1 + 0.4 * n0 );
    mcBase = mix( mcBase, vec3( 0.66, 0.4, 0.3 ), knob * 0.5 );
    // Nissl bodies: dark flecks around the pale nucleus
    mcBase *= 1.0 - 0.4 * body * smoothstep( 0.5, 0.75, n1 ) * f1;
    mcAo = mix( 0.3, 1.0, smoothstep( - 0.03, 0.2, vMcP.y ) );
    roughnessFactor = 0.36;
    mcSpec = 0.75;
    mcWrap = vec3( 0.5, 0.26, 0.2 );
    mcGlow = mcBase * vec3( 1.0, 0.5, 0.36 ) * 0.8;
    mcSheen = vec3( 0.7, 0.42, 0.34 ) * 0.8;
    // one impulse every few seconds: down the dendrites to the soma, then out along the axon
    float t = fract( uMcTime * 0.22 + vMcS.z ) * 3.6 - 0.9;
    float d = ax > 0.5 ? way - max( t, - 9.0 ) * step( 0.0, t ) - 9.0 * step( t, 0.0 ) : way + min( t, 0.0 ) + 9.0 * step( 0.0, t );
    float pulse = exp( - d * d * 160.0 );
    mcGlow += vec3( 1.7, 0.95, 0.5 ) * pulse;
  }
`,

  /** Lingual papilla: squamous cells overlapping like tiles, horny pale tips. */
  papilla: /* glsl */ `
  {
    float a = atan( vMcP.z, vMcP.x ) / 6.2831853 + 0.5, r = length( vMcP.xz ), y = vMcP.y;
    vec3 sd = vMcS.xyz * 19.0;
    float cap = smoothstep( 1.0, 1.12, y ) * smoothstep( 0.62, 0.45, r );
    float f1 = mcFine( mcPx, 7.0 ), f2 = mcFine( mcPx, 26.0 );
    float n0 = mcFbm( vMcP * 3.0 + sd ), n2 = f2 > 0.0 ? mcNoise( vMcP * 26.0 + sd ) * f2 : 0.5;
    vec3 c = cap > 0.5 ? mcCells( vMcP.xz * 7.0 + sd.xy, 0.0, 0.9 ) : mcCells( vec2( a * 18.0, y * 7.0 + sd.x ), 18.0, 0.9 );
    float seam = smoothstep( 0.0, 0.15, c.y );
    // pores of the taste buds in the smooth cap of a fungiform papilla
    float pores = 0.0, ring = 0.0;
    if ( vMcC.x > 0.5 ) {
      for ( int i = 0; i < 4; i++ ) {
        float b = float( i ) * 1.7 + vMcS.x * 6.28;
        float d = length( vMcP.xz - vec2( cos( b ), sin( b ) ) * ( 0.14 + 0.09 * float( i ) ) );
        pores = max( pores, smoothstep( 0.045, 0.025, d ) );
        ring = max( ring, smoothstep( 0.12, 0.06, d ) );
      }
      pores *= smoothstep( 1.0, 1.1, y ); ring *= smoothstep( 1.0, 1.1, y );
    }
    normal = mcRelief( normal, mcPu, ( seam * 0.014 + ( 1.0 - c.x ) * 0.01 ) * f1 + n2 * 0.004 + n0 * 0.03 + ring * 0.03 - pores * 0.05 );
    mcBase = mix( vColor.rgb, vColor.rgb * ( 0.6 + 0.8 * c.z ), 0.5 * f1 ) * ( 0.62 + 0.5 * n0 ) * mix( 1.0, 0.62 + 0.38 * seam, f1 ) * 0.85;
    mcBase = mix( mcBase, vec3( 0.7, 0.42, 0.34 ), ring * 0.4 );
    mcBase = mix( mcBase, vec3( 0.12, 0.012, 0.016 ), pores );
    mcAo = mix( 0.08, 1.0, smoothstep( - 0.05, 0.85, y ) );
    roughnessFactor = mix( 0.42, 0.26, n0 );
    mcSpec = 0.85;
    mcWrap = vec3( 0.36, 0.1, 0.08 );
    mcGlow = mix( vec3( 0.24, 0.035, 0.03 ), vec3( 0.42, 0.17, 0.11 ), smoothstep( 0.7, 1.3, y ) * ( 1.0 - vMcC.x ) ) * mcAo * ( 1.0 - pores );
    mcSheen = vec3( 0.6, 0.27, 0.23 ) * 0.7 * mcAo;
  }
`,

  /** Red cell: haemoglobin absorbs with the path length; the thin centre lets the light through. */
  blood: /* glsl */ `
  float mcDist = sqrt( mcD2 );
  {
    float r = min( length( vMcP.xz ) * 2.0, 1.0 ), r2 = r * r;
    // thickness of the Evans-Fung disc (µm), and the way of the light through it
    float t = sqrt( max( 1.0 - r2, 0.0 ) ) * ( 0.81 + 7.83 * r2 - 4.39 * r2 * r2 );
    float nv = saturate( abs( dot( normal, mcView ) ) );
    float path = min( t / max( nv, 0.35 ), 4.2 );
    vec3 T = exp( - vec3( 0.16, 1.15, 1.55 ) * path );
    float mott = mcFbm( vMcP * 7.0 + vMcS.xyz * 13.0 );
    // membrane: fine grain, only close up
    float f = mcFine( mcPx, 26.0 );
    if ( f > 0.0 ) normal = mcRelief( normal, mcPu, ( mcNoise( vMcP * 26.0 + vMcS.xyz * 7.0 ) * 0.0022 + mott * 0.009 ) * f );
    vec3 thick = vec3( 0.27, 0.0035, 0.008 ), thin = vec3( 0.37, 0.014, 0.012 );
    mcBase = mix( thick, thin, smoothstep( 0.0, 0.36, T.g ) ) * vColor.rgb * ( 0.76 + 0.48 * mott );
    roughnessFactor = 0.3 + 0.14 * mott;
    mcWrap = vec3( 0.04, 0.0, 0.0 );
    mcAo = mix( 0.42, 1.0, smoothstep( 0.05, 0.78, r ) );
    // light of the lumen behind the cell shines through, reddened by the haemoglobin
    mcGlow = T * vec3( 0.12, 0.018, 0.011 ) + vec3( 0.03, 0.0012, 0.0008 );
    mcSheen = vec3( 0.46, 0.03, 0.014 );
    mcSpec = 0.62;
    mcRimP = 3.2;
  }
`,

  /** White cell / platelet: pale, ruffled, glassy; vertex colour carries the folds. */
  cell: /* glsl */ `
  float mcDist = sqrt( mcD2 );
  {
    vec3 q = vMcP * 15.0 + vMcS.xyz * 11.0;
    float w = mcNoise( q * 0.4 );
    float f1 = mcFine( mcPx, 15.0 ), f2 = mcFine( mcPx, 36.0 );
    // thin curled folds (ridges of the noise), granules between them
    float r1 = 1.0 - abs( 2.0 * mcNoise( q + w * 2.5 ) - 1.0 ), r2 = 1.0 - abs( 2.0 * mcNoise( q * 2.3 + 9.0 ) - 1.0 );
    float h = ( r1 * r1 * f1 + 0.4 * r2 * r2 * f2 ) * uMcGrain.y;
    normal = mcRelief( normal, mcPu, h );
    mcAo = mix( 1.0, 0.45 + 0.55 * r1, f1 * 0.8 );
    mcBase *= mix( 1.0, 0.55 + 0.55 * r1, f1 ) * 0.5;
    roughnessFactor = 0.46;
    mcWrap = vec3( 0.3, 0.2, 0.22 );
    mcSpec = 0.6;
    mcGlow = mcBase * vec3( 0.4, 0.2, 0.2 );
    mcSheen = vec3( 0.42, 0.26, 0.27 );
  }
`,

  /** Platelet: a smooth translucent lens, faint granules in the middle. */
  platelet: /* glsl */ `
  float mcDist = sqrt( mcD2 );
  {
    float r = length( vMcP.xz ) * 2.0;
    float n = mcFbm( vMcP * 4.0 + vMcS.xyz * 11.0 );
    float gr = mcFine( mcPx, 16.0 ) * smoothstep( 0.62, 0.8, mcNoise( vMcP * 16.0 + vMcS.xyz * 7.0 ) ) * smoothstep( 0.8, 0.3, r );
    mcBase = mix( vec3( 0.58, 0.33, 0.23 ), vec3( 0.66, 0.44, 0.33 ), n );
    mcBase = mix( mcBase, vec3( 0.42, 0.17, 0.16 ), 0.4 * gr ) * vColor.rgb * 0.46;
    normal = mcRelief( normal, mcPu, n * 0.03 );
    roughnessFactor = 0.5;
    mcSpec = 0.5;
    mcWrap = vec3( 0.5, 0.24, 0.16 );
    // (thin: the light goes through it everywhere)
    mcGlow = vec3( 0.16, 0.06, 0.034 );
    mcThru = vec3( 0.045, 0.014, 0.008 );
    mcSheen = vec3( 0.5, 0.25, 0.17 ) * 0.6;
    mcRimP = 1.8;
  }
`,

  /** Villus: brush-border velvet, enterocytes, creases, capillaries under the epithelium, crypts. */
  villi: /* glsl */ `
  {
    float s = vMcC.x, y = vMcP.y - 0.1;                     // height above the floor
    float a = atan( vMcP.z, vMcP.x ) / 6.2831853 + 0.5;
    float cut = 0.45 + 0.36 * vMcS.z;                       // where the rounded tip begins (mcShape)
    float tip = smoothstep( 0.35, 1.0, y / ( cut + 0.17 ) );
    float body = smoothstep( 0.84, 0.68, s );
    vec3 sd = vMcS.xyz * 23.0;
    // creases around the finger, deeper towards the base
    float fc = mcFine( mcPx, 20.0 );
    vec3 cq = vec3( vMcP.x * 11.0, y * 26.0, vMcP.z * 11.0 ) + sd;
    float c1 = mcNoise( cq + mcNoise( cq * 0.45 ) * 1.6 );
    float crease = smoothstep( 0.45, 0.95, 1.0 - abs( 2.0 * c1 - 1.0 ) ) * body;
    // enterocytes: a mosaic of 8 µm cells, every tenth a goblet cell with its mucus pore
    float fe = mcFine( mcPx, 62.0 ) * body;
    vec3 en = fe > 0.0 ? mcCells( y < cut ? vec2( a * 38.0, y * 62.0 + vMcS.x * 40.0 ) : vMcP.xz * 66.0 + vMcS.xz * 40.0, y < cut ? 38.0 : 0.0, 0.85 ) : vec3( 0.3, 0.25, 0.5 );
    float seam = smoothstep( 0.0, 0.16, en.y ), gob = step( 0.9, en.z ) * smoothstep( 0.42, 0.2, en.x ) * fe;
    // capillaries just below the epithelium, a faint net (over the tip mapped from above: no pole)
    float cr = smoothstep( cut, cut - 0.04, y ) + smoothstep( cut, cut + 0.04, y );
    vec2 vq = y < cut ? vec2( a * 15.0, y * 23.0 + vMcS.y * 30.0 ) : vMcP.xz * 27.0 + vMcS.yz * 30.0;
    vq += 0.7 * ( vec2( mcNoise( vMcP * 21.0 + sd ), mcNoise( vMcP * 21.0 - sd ) ) - 0.5 );
    float fv = mcFine( mcPx, 26.0 );
    vec3 ca = mcCells( vq, y < cut ? 15.0 : 0.0, 0.9 );
    float cap = ( 1.0 - smoothstep( 0.02, 0.26, ca.y ) ) * body * cr * smoothstep( 0.02, 0.14, y );
    // colour: rosy lamina propria through a pale translucent epithelium, warm and light at the tip
    float mott = mcFbm( vMcW * 6.0 );
    vec3 low = uMcWall * vec3( 0.55, 0.42, 0.42 ), mid = vec3( 0.52, 0.165, 0.13 ), top = vec3( 0.62, 0.265, 0.21 );
    vec3 col = mix( mix( low, mid, smoothstep( 0.0, 0.42, y ) ), top, tip );
    col *= 0.7 + 0.6 * mott;
    col = mix( col, vec3( 0.36, 0.022, 0.02 ), cap * mix( 0.08, 0.17, fv ) * ( 0.4 + 1.2 * mott ) );
    col *= mix( 1.0, 0.55 + 0.45 * seam, fe * 0.6 ) * ( 1.0 - 0.1 * crease * fc );
    col = mix( col, vec3( 0.74, 0.5, 0.4 ), gob * 0.4 );
    // the floor between the villi: one mucosa for all of them, with the soft mouths of the crypts
    float h = 0.0, pit = 0.0;
    if ( body < 1.0 ) {
      float fp = mcFine( mcPx, 9.0 );
      pit = fp > 0.0 ? mcPits( vMcW * 8.0 + 0.5 * ( mott - 0.5 ), 0.6 ) : 0.0;
      float hole = smoothstep( 0.15, 0.95, pit );
      vec3 fl = uMcWall * vec3( 0.84, 0.66, 0.64 ) * ( 0.72 + 0.56 * mott );
      fl = mix( fl, uMcWall * vec3( 0.42, 0.14, 0.13 ), hole * 0.7 );
      col = mix( fl, col, body );
      h = - 0.05 * hole * ( 1.0 - body );
      pit = hole * ( 1.0 - body );
    }
    // relief
    float fuzz = mcFine( mcPx, 130.0 );
    h += ( crease * - 0.0045 * fc + ( seam * 0.0016 - gob * 0.003 ) * fe + cap * 0.002 * fv ) + ( fuzz > 0.0 ? mcNoise( vMcP * 130.0 ) * 0.0012 * fuzz : 0.0 );
    normal = mcRelief( normal, mcPu, h );
    mcBase = col * mix( vec3( 1.0 ), vColor.rgb, body );
    mcAo = mix( 0.26, 1.0, smoothstep( 0.0, 0.8, y / ( cut + 0.17 ) ) ) * ( 1.0 - 0.18 * crease * fc ) * ( 1.0 - 0.55 * pit );
    roughnessFactor = mix( 0.56, 0.44, tip ) + 0.18 * ( mott - 0.5 );
    mcSpec = 0.75;
    mcWrap = vec3( 0.3, 0.1, 0.07 );
    // thin at the outline and at the tip: the light of the lamp comes through, reddened by the blood
    mcGlow = mix( vec3( 0.13, 0.02, 0.014 ), vec3( 0.28, 0.062, 0.04 ), tip ) * ( 1.0 - 0.45 * cap ) * mcAo;
    mcSheen = vec3( 0.62, 0.24, 0.19 ) * ( 0.3 + 0.4 * tip ) * ( 0.6 + 0.8 * mott ) * mcAo;
    mcRimP = 2.0;
  }
`,

  /** Ciliated epithelium: wet cell tops with tight borders, microvilli, pale cilia; goblet cells. */
  cilia: /* glsl */ `
  if ( vMcC.y > 1.5 ) {
    // a cilium: pale rosy ivory at the tip, sinking into red shade at the root; no two alike. The
    // carpet as a whole gets brighter and darker with the wave running through it
    float h = vMcC.x, own = vMcC.z, seen = vMcC.w, wave = vMcS.w;
    if ( vMcC.y > 2.5 ) {
      // the depth of the carpet between the cilia
      float f = mcFine( mcPx, 13.0 );
      own = mix( 0.5, f > 0.0 ? mcNoise( vec3( vMcP.xz * vec2( 13.0, 21.0 ) + vMcS.xy * 40.0, 0.0 ) ) : 0.5, f );
      normal = mcRelief( normal, mcPu, own * 0.05 * f );
      seen = 1.0;
    }
    float up = smoothstep( 0.0, 1.0, h );
    mcBase = mix( vec3( 0.26, 0.055, 0.048 ), mix( vec3( 0.61, 0.275, 0.23 ), vec3( 0.7, 0.395, 0.33 ), own ), up );
    mcBase *= mix( 1.0, 0.72 + 0.56 * own, 0.4 + 0.6 * seen ) * ( 0.84 + 0.3 * wave ) * vColor.rgb;
    roughnessFactor = 0.5;
    mcSpec = 0.45;
    mcAo = mix( 0.12, 1.0, smoothstep( 0.08, 0.95, h ) );
    mcWrap = vec3( 0.5, 0.26, 0.2 );
    mcGlow = vec3( 0.17, 0.06, 0.038 ) * mcAo * ( 0.6 + 0.8 * wave );
    mcSheen = vec3( 0.5, 0.28, 0.21 ) * mcAo * 0.7;
  } else {
    float r = length( vMcP.xz ), gobl = vMcC.y;
    float f = mcFine( mcPx, 24.0 );
    float n1 = mcFbm( vMcP * 5.0 + vMcS.xyz * 17.0 );
    // microvilli stipple between the cilia
    vec3 mv = f > 0.0 ? mcCells( vMcP.xz * 17.0, 0.0, 0.9 ) : vec3( 0.3, 0.2, 0.5 );
    float dots = smoothstep( 0.42, 0.1, mv.x );
    normal = mcRelief( normal, mcPu, ( dots * 0.02 + n1 * 0.05 ) * f );
    float edge = smoothstep( 0.42, 0.86, r );
    vec3 cil = mix( vec3( 0.5, 0.17, 0.14 ), vec3( 0.3, 0.065, 0.055 ), edge );
    mcBase = cil * ( 0.7 + 0.6 * n1 ) * mix( 1.0, 0.75 + 0.5 * dots, f ) * vColor.rgb;
    // goblet cell: swollen with pale mucus granules
    if ( gobl > 0.5 ) {
      // (granules of mucin shine through the taut membrane; the tip is about to burst)
      vec3 g = mcCells( vMcP.xz * 5.0 + 0.5 * n1 + vMcS.xy * 9.0, 0.0, 1.0 );
      float gr = smoothstep( 0.75, 0.1, g.x ) * ( 0.3 + 0.7 * g.z ) * mcFine( mcPx, 5.0 );
      normal = mcRelief( normal, mcPu, gr * 0.028 + n1 * 0.1 );
      mcBase = mix( vec3( 0.6, 0.33, 0.24 ), vec3( 0.38, 0.1, 0.08 ), smoothstep( 0.25, 0.8, r ) ) * ( 0.86 + 0.2 * gr ) * ( 0.55 + 0.9 * n1 ) * vColor.rgb;
    }
    // (in the shade of the cilia)
    mcAo = mix( 1.0, 0.3, edge ) * mix( 0.3, 1.0, gobl );
    // the periciliary fluid keeps the cells wet
    roughnessFactor = mix( 0.28, 0.44, n1 );
    mcGlow = mcBase * vec3( 0.5, 0.24, 0.18 ) * mix( 0.5, 1.0, gobl );
    mcSheen = vec3( 0.6, 0.33, 0.27 ) * mix( 0.3, 1.0, gobl );
  }
`,

  /** Alveolus: a wall a cell thick around the dense capillary net, lit through from the next one. */
  alveoli: /* glsl */ `
  {
    float s = vMcC.x;
    vec2 d = normalize( vMcC.yz + vec2( 1e-6, 0.0 ) );
    // map of the cup: the way along the wall from the middle of the floor, in true size: the meshes of
    // the net are equally large in wide and narrow cups
    float R = length( vMcP.xz );
    vec2 q = d * ( s < 1.0 ? R + 0.85 * max( vMcP.y - 0.14, 0.0 ) : R + 0.4 - 0.85 * ( vMcP.y - 0.4 ) );
    float n0 = mcNoise( vec3( q * 5.0, vMcS.y * 40.0 ) ), n1 = mcNoise( vec3( q * 9.0 + 7.0, vMcS.z * 40.0 ) );
    float lip = smoothstep( 0.78, 0.9, s ), out_ = smoothstep( 1.0, 1.08, s );
    // the capillary net: smooth round tubes, a fifth of the wall between them
    const float K = 19.0;
    float f = mcFine( mcPx, 16.0 );
    vec2 nq = ( q + ( vec2( n0, n1 ) - 0.5 ) * 0.045 ) * K + vMcS.xy * 50.0;
    vec4 net = f > 0.0 ? mcNet( nq, 0.62, 0.1, 0.86 ) : vec4( 0.6, 0.0, 0.0, 0.5 );
    float tube = mix( 0.6, net.x, f );
    // red cells pass through it in single file: slow soft beads
    float beads = f > 0.0 ? mcNoise( vec3( nq * 2.2, vMcS.x * 30.0 + uMcTime * 0.35 ) ) : 0.5;
    normal = mcReliefG( normal, mcPu, net.yz * 0.0052 * f * ( 1.0 - lip ), nq );
    float fib = mcNoise( vec3( d * 7.0, s * 40.0 + vMcS.x * 9.0 ) );
    normal = mcRelief( normal, mcPu, n1 * 0.01 + lip * fib * 0.0025 * mcFine( mcPx, 30.0 ) );
    float depth = smoothstep( 0.1, 0.44, vMcP.y );
    vec3 skin = mix( vec3( 0.5, 0.165, 0.13 ), vec3( 0.62, 0.255, 0.2 ), depth );
    vec3 red = mix( vec3( 0.4, 0.062, 0.052 ), vec3( 0.52, 0.1, 0.078 ), beads );
    vec3 col = mix( skin, red, ( 0.2 + 0.62 * tube ) * ( 0.75 + 0.25 * n0 ) * ( 1.0 - 0.6 * lip ) );
    vec3 rimc = mix( vec3( 0.55, 0.2, 0.155 ), vec3( 0.66, 0.31, 0.245 ), fib );
    mcBase = mix( col, rimc, lip * ( 0.8 - 0.6 * out_ ) ) * vColor.rgb * ( 0.82 + 0.36 * n0 );
    mcAo = mix( 0.34, 1.0, smoothstep( 0.0, 0.92, min( s, 1.0 ) * ( 0.45 + 0.55 * depth ) + 0.1 ) );
    mcAo *= mix( 1.0, smoothstep( - 0.05, 0.3, vMcP.y ) * 0.6 + 0.4, out_ );
    roughnessFactor = mix( 0.42, 0.5, net.x ) + 0.1 * ( n1 - 0.5 );
    mcSpec = 0.6;
    mcWrap = vec3( 0.42, 0.13, 0.09 );
    // the septum is thinner than a hair: light comes through it, most at the free edge
    mcGlow = vec3( 0.34, 0.075, 0.042 ) * mix( 0.7, 1.0, depth ) * ( 1.0 - 0.3 * tube ) * ( 1.0 - 0.5 * out_ );
    mcThru = vec3( 0.2, 0.056, 0.03 ) * smoothstep( 0.55, 0.92, s ) * ( 1.0 - out_ ) * depth;
    mcSheen = vec3( 0.5, 0.19, 0.13 ) * 0.5;
    mcRimP = 1.6;
  }
`,
};

Object.assign(MC_FRAG_LOOK, MOSAIC_FRAG);

/** Red cells and their company dissolve into the plasma (linear colour, before tone mapping). */
export const MC_FRAG_HAZE = /* glsl */ `
  {
    float x = mcDist / uMcHaze;
    // (vMcUp.w: a cell that comes or goes sinks into the glow instead of shrinking to a dot)
    // (never all of it: in front of a bright vessel wall a cell in the colour of deep plasma is a black hole)
    float hz = 1.0 - max( exp( - x * sqrt( x ) ), 0.36 ) * smoothstep( 0.0, 0.6, vMcUp.w );
    outgoingLight = mix( outgoingLight, mcPlasma( - mcView, 1.0 ), hz );
  }
`;
