/**
 * Picture finishing between the scene pass and the canvas (output.ts). OWNER: render agent (docs/ARCHITECTURE.md §5.4).
 *
 * All in screen space from the scene's colour and depth, so it costs the same for every anatomy and quality of the
 * meshes. Passes of one frame:
 *  1. `depth`   half resolution, R32F: distance along the view axis w (m) of each second pixel. Where nothing was
 *     drawn and the studio floor is in view, minus the distance of the floor: the floor takes part in the occlusion
 *     and the shadows like any surface.
 *  2. `occlusion` half resolution: ambient occlusion (GTAO: Jimenez et al. 2016, "Practical Real-Time Strategies for
 *     Accurate Indirect Occlusion"), the shadow of the studio's key light (a march towards the light through the
 *     depth) and, on the floor, where the mirrored ray meets the body. Everything is measured in units of the
 *     pixel's own distance: a cell at 10 µm gets the same shading as the body at 3 m, without loss of precision.
 *  3. `blur`    two depth-aware passes (the noise of 2 is a 4 × 4 pattern).
 *  4. `apply`   full resolution: the occlusion tints instead of blackening (light bounced between red walls is red),
 *     the shadow keeps the light of the fill; floor with its pool of light and reflection.
 *  (temporal anti-aliasing of output.ts, when it is on)
 *  5. `bloom`   five half-size steps down and up: wet highlights and lit rims glow softly.
 *  6. `finish`  bloom, sharpening of the TAA image, tone curve, split toning, vignette, grain (also dithers).
 *
 * Lighting fills LOOK every frame (studio ↔ inside, direction of the key light). Live from the console:
 * app.lighting.output.post.tune.ao = 0 …; app.lighting.output.post.on = false for the plain picture.
 */
import * as THREE from 'three';

/** What the lights are doing this frame (written by Lighting.update). */
export const LOOK = {
  /** 0: studio around the body, 1: endoscope inside. */
  inside: 0,
  /** Colour of the fog: the depth of the lumen (the blood's glow of micro/plasma.ts ends in the same one). */
  depth: new THREE.Color(0),
  /** The observer in a blood-filled lumen (0...1; this and the next two are written by MicroSystem). */
  blood: 0,
  /** The lumen is a vessel, of blood or lymph (0...1; not a chamber of the heart), and its radius (m, 0: unknown). */
  vessel: 0,
  bore: 0,
  /** X-ray fade: the transparent body stands in a darker studio and casts only a faint shadow. */
  xray: 0,
  /** Direction towards the key light (world). */
  key: new THREE.Vector3(0, 1, 0),
  /** The scene has been lit at least once (tests, tools without Lighting: no finishing). */
  ready: false,
  /** Seconds, for the grain. */
  time: 0,
};

/** Tunables. */
export const POST = {
  /** Ambient occlusion: strength (exponent of the visibility) in the studio / inside, radius in units of the distance. */
  ao: 1.5,
  aoInside: 1.05,
  aoRadius: 0.13,
  /** Shadow of the key light: share of the light it takes, length in units of the distance (surfaces) and in metres (floor). */
  shadow: 0.62,
  shadowLen: 0.22,
  shadowFloorLen: 2.1,
  /** Studio floor: height (m), radius of its pool of light (m), its brightness, reflectivity at grazing view. */
  floorY: -0.004,
  floorPool: 1.2,
  floorLight: 1.25,
  floorMirror: 1,
  /** Dark line where something touches the floor (share of the light it takes). */
  contact: 0.85,
  /** Bloom: strength in the studio / inside, brightness (linear) where it sets in. */
  bloom: 0.05,
  bloomInside: 0.075,
  bloomFrom: 0.62,
  /** Tone: S-curve, saturation, vignette (studio / inside), grain (of 1/255), sharpening of the TAA image. */
  contrast: 0.16,
  saturation: 1.05,
  vignette: 0.22,
  vignetteInside: 0.34,
  grain: 1.6,
  sharpen: 0.35,
};

/** Half-size steps of the bloom. */
const BLOOM_STEPS = 5;
/** Largest height (px) of the half-resolution passes (a 5K canvas does not need more occlusion samples). */
const HALF_MAX = 800;

const COMMON = /* glsl */ `
precision highp float;
precision highp sampler2D;
varying vec2 vUv;
`;

/** Window depth of the logarithmic mapping -> distance along the view axis; exact for a few micrometres too. */
const LINEAR_DEPTH = /* glsl */ `
float poLinear( float z ) {
  float e = z * uLogFar * 0.69314718;
  return e < 0.03 ? e * ( 1.0 + e * ( 0.5 + e * 0.16666667 ) ) : exp( e ) - 1.0;
}
`;

export const POST_DEPTH_FRAG = /* glsl */ `${COMMON}
uniform sampler2D tDepth;
uniform float uLogFar;
uniform vec2 uTan;
uniform vec3 uUp;     // world up in view space
uniform float uCamY;  // height of the camera above the floor; <= 0: no floor
${LINEAR_DEPTH}
void main() {
  // the middle of a half-resolution pixel is the corner of four pixels: one of them picked by rounding jumped from
  // row to row and from column to column, and the shadow and the occlusion of a flat surface came out as a plaid
  ivec2 top = textureSize( tDepth, 0 ) - 1;
  vec2 q = vUv * vec2( top + 1 ) - 0.5, f = fract( q );
  ivec2 i0 = ivec2( floor( q ) );
  float w = 0.0, near = 1e9, far = 0.0, sum = 0.0;
  for ( int i = 0; i < 4; i ++ ) {
    ivec2 o = ivec2( i & 1, i >> 1 );
    float z = texelFetch( tDepth, clamp( i0 + o, ivec2( 0 ), top ), 0 ).r;
    float d = z < 0.9999 ? max( poLinear( z ), 1e-9 ) : 1e9;
    near = min( near, d ); far = max( far, d );
    // (1 / distance is what runs evenly over the picture of a plane)
    sum += ( o.x == 1 ? f.x : 1.0 - f.x ) * ( o.y == 1 ? f.y : 1.0 - f.y ) / d;
  }
  // one surface: the distance at the very middle; an edge: the nearer side
  if ( near < 1e8 ) w = far < 1.1 * near ? 1.0 / sum : near;
  else if ( uCamY > 0.0 ) {
    float dy = dot( uUp, vec3( ( vUv * 2.0 - 1.0 ) * uTan, - 1.0 ) );
    if ( dy < - 1e-4 ) { float t = - uCamY / dy; if ( t < 14.0 ) w = - t; }
  }
  gl_FragColor = vec4( w, 0.0, 0.0, 1.0 );
}
`;

export const POST_OCCLUSION_FRAG = /* glsl */ `${COMMON}
uniform sampler2D tLin;
uniform vec2 uTan;
uniform vec2 uTexel;
uniform vec3 uUp;
uniform vec3 uKey;      // towards the key light, view space
uniform vec4 uAo;       // radius (of the distance), noise phase, shadow strength, mirror on/off
uniform vec2 uShadow;   // length: of the distance / on the floor (m)
#ifndef PO_SLICES
#define PO_SLICES 2
#endif
#ifndef PO_STEPS
#define PO_STEPS 5
#endif
const float PI = 3.14159265;

float lin( vec2 uv ) { return texture2D( tLin, uv ).r; }
// position over the distance of the centre pixel: numbers around 1 at every scale
vec3 pos( vec2 uv, float w ) { return vec3( ( uv * 2.0 - 1.0 ) * uTan * w, - w ); }
vec2 project( vec3 p ) { return ( p.xy / ( - p.z * uTan ) ) * 0.5 + 0.5; }

void main() {
  float c = lin( vUv );
  if ( c == 0.0 ) { gl_FragColor = vec4( 1.0, 1.0, 0.0, 0.0 ); return; }
  bool ground = c < 0.0;
  float w0 = abs( c ), k = 1.0 / w0;
  vec3 P = pos( vUv, 1.0 );
  vec3 V = normalize( - P );
  // normal from the nearer neighbour on each axis (no halo across silhouettes)
  vec3 N;
  if ( ground ) N = uUp;
  else {
    vec2 dx = vec2( uTexel.x, 0.0 ), dy = vec2( 0.0, uTexel.y );
    float l = abs( lin( vUv - dx ) ) * k, r = abs( lin( vUv + dx ) ) * k, b = abs( lin( vUv - dy ) ) * k, t = abs( lin( vUv + dy ) ) * k;
    vec3 ex = abs( l - 1.0 ) < abs( r - 1.0 ) && l > 0.0 || r == 0.0 ? P - pos( vUv - dx, l ) : pos( vUv + dx, r ) - P;
    vec3 ey = abs( b - 1.0 ) < abs( t - 1.0 ) && b > 0.0 || t == 0.0 ? P - pos( vUv - dy, b ) : pos( vUv + dy, t ) - P;
    N = cross( ex, ey );
    float nn = dot( N, N );
    N = nn > 1e-24 ? N * inversesqrt( nn ) : V;
    if ( dot( N, V ) < 0.0 ) N = - N;
  }

  // 4 x 4 noise pattern: rotation of the slices, offset of the steps (the blur takes one period)
  ivec2 q = ivec2( gl_FragCoord.xy );
  float n1 = fract( float( ( ( q.x + q.y ) & 3 ) * 4 + ( q.x & 3 ) ) / 16.0 + uAo.y );
  float n2 = fract( float( ( q.y - q.x ) & 3 ) * 0.25 + 0.125 + uAo.y );

  // ---- ambient occlusion (GTAO)
  float vis = 0.0, open = 0.0;
  float R = uAo.x;
  vec2 rUv = 0.5 * R / uTan;
  for ( int s = 0; s < PO_SLICES; s ++ ) {
    float phi = ( float( s ) + n1 ) * PI / float( PO_SLICES );
    vec2 dir = vec2( cos( phi ), sin( phi ) );
    vec3 sd = vec3( dir, 0.0 );
    vec3 ortho = sd - dot( sd, V ) * V;
    vec3 axis = normalize( cross( ortho, V ) );
    vec3 pn = N - axis * dot( N, axis );
    float pl = max( length( pn ), 1e-4 );
    float cn = clamp( dot( pn, V ) / pl, 0.0, 1.0 );
    float n = ( dot( ortho, pn ) < 0.0 ? - 1.0 : 1.0 ) * acos( cn );
    float low0 = cos( n + 0.5 * PI ), low1 = cos( n - 0.5 * PI );
    float h0 = low0, h1 = low1;
    for ( int j = 0; j < PO_STEPS; j ++ ) {
      float t = ( float( j ) + n2 ) / float( PO_STEPS );
      vec2 o = dir * rUv * ( t * t * 0.96 + 0.04 );
      vec2 u0 = vUv + o, u1 = vUv - o;
      float a = lin( u0 ) * k, b = lin( u1 ) * k;
      // (the floor does not shade itself)
      if ( ! ground ) { a = abs( a ); b = abs( b ); }
      if ( a > 0.0 ) {
        vec3 d = pos( u0, a ) - P; float L = length( d );
        h0 = max( h0, mix( low0, dot( d, V ) / max( L, 1e-6 ), clamp( 1.6 - 1.6 * L / R, 0.0, 1.0 ) ) );
      }
      if ( b > 0.0 ) {
        vec3 d = pos( u1, b ) - P; float L = length( d );
        h1 = max( h1, mix( low1, dot( d, V ) / max( L, 1e-6 ), clamp( 1.6 - 1.6 * L / R, 0.0, 1.0 ) ) );
      }
    }
    float a0 = - acos( clamp( h1, - 1.0, 1.0 ) ), a1 = acos( clamp( h0, - 1.0, 1.0 ) );
    float sn = sin( n );
    vis += pl * 0.25 * ( ( cn + 2.0 * a0 * sn - cos( 2.0 * a0 - n ) ) + ( cn + 2.0 * a1 * sn - cos( 2.0 * a1 - n ) ) );
    a0 = - acos( clamp( low1, - 1.0, 1.0 ) ); a1 = acos( clamp( low0, - 1.0, 1.0 ) );
    open += pl * 0.25 * ( ( cn + 2.0 * a0 * sn - cos( 2.0 * a0 - n ) ) + ( cn + 2.0 * a1 * sn - cos( 2.0 * a1 - n ) ) );
  }
  // (few slices at a grazing view miss the mean of the open floor: against its own value, or its horizon is a row of dark lines)
  vis = clamp( ground ? vis / max( open, 1e-3 ) : vis / float( PO_SLICES ), 0.0, 1.0 );

  // ---- shadow of the key light
  float sh = 0.0;
  float nl = dot( N, uKey );
  if ( uAo.z > 0.0 && nl > 0.0 ) {
    // (at arm's length a hand's breadth is more than the usual share of the distance; closer still the shadow of
    // what stands out of the picture would come loose from it)
    float arm = k / ( 1.0 + pow( k / 6.0, 4.0 ) );
    float len = ground ? uShadow.y * k : clamp( 0.20 * arm, uShadow.x, 0.5 );
    const int M = 14;
    vec3 o = P + N * ( ground ? 0.002 : 0.004 + 0.012 * ( 1.0 - nl ) );
    float hit = 0.0;
    for ( int j = 0; j < M; j ++ ) {
      float t = ( float( j ) + n2 ) / float( M );
      t *= ground ? 1.0 : t;
      vec3 p = o + uKey * ( len * max( t, 0.02 ) );
      if ( p.z > - 0.02 ) break;
      vec2 u = project( p );
      if ( u.x < 0.0 || u.y < 0.0 || u.x > 1.0 || u.y > 1.0 ) break;
      float s = lin( u ) * k;
      if ( s <= 0.0 ) continue;
      float d = - p.z - s; // the ray is behind the surface by d
      float thick = ground ? 0.28 * k : clamp( 0.12 * arm, 0.10, 0.35 );
      if ( d > 0.003 && d < thick ) { hit = ground ? 1.0 - 0.75 * t : 1.0 - 0.6 * t; break; }
    }
    // (nearer than a hand to the lens it is gone: the row of lashes drew a grey arc across the lid)
    sh = hit * smoothstep( 0.0, 0.3, nl ) * ( 1.0 - smoothstep( 8.0, 16.0, k ) );
  }

  // ---- floor: where the mirrored view ray meets the body
  vec2 mir = vec2( 0.0 );
  if ( ground && uAo.w > 0.0 ) {
    vec3 rd = reflect( - V, N );
    float far = 0.9 * k, t0 = 0.0, t1 = 0.0;
    const int M = 20;
    for ( int j = 0; j < M; j ++ ) {
      t0 = t1;
      float f = ( float( j ) + 0.5 + 0.5 * n2 ) / float( M );
      t1 = far * f * f;
      vec3 p = P + rd * t1;
      if ( p.z > - 0.02 ) break;
      vec2 u = project( p );
      if ( u.x < 0.0 || u.y < 0.0 || u.x > 1.0 || u.y > 1.0 ) break;
      float s = lin( u ) * k;
      float d = - p.z - s;
      if ( s <= 0.0 || d <= 0.0 || d > 0.35 * k ) continue;
      float a = t0, b = t1, e = d;
      for ( int i = 0; i < 5; i ++ ) {
        float tm = 0.5 * ( a + b );
        vec3 q = P + rd * tm;
        float g = lin( project( q ) ) * k;
        if ( g > 0.0 && - q.z > g ) { b = tm; e = - q.z - g; } else a = tm;
      }
      // (a ray that only passes behind an outline has not met the surface: it drew curtains under the toes)
      if ( e > 0.02 * k ) continue;
      mir = clamp( project( P + rd * b ), 0.001, 0.999 );
      break;
    }
  }
  gl_FragColor = vec4( vis, 1.0 - sh, mir );
}
`;

/** Depth-aware blur along one axis: a period of the noise pattern (7 taps, triangular). */
export const POST_BLUR_FRAG = /* glsl */ `${COMMON}
uniform sampler2D tSrc;
uniform sampler2D tLin;
uniform vec2 uStep;
void main() {
  float c = texture2D( tLin, vUv ).r;
  vec4 s0 = texture2D( tSrc, vUv );
  if ( c == 0.0 ) { gl_FragColor = s0; return; }
  // the slope along the axis: a wall seen at a grazing angle is not an edge
  float a = texture2D( tLin, vUv + uStep ).r, b = texture2D( tLin, vUv - uStep ).r;
  float slope = 0.5 * ( abs( a ) - abs( b ) );
  if ( a * c <= 0.0 || b * c <= 0.0 || abs( slope ) > 0.06 * abs( c ) ) slope = 0.0;
  vec2 sum = s0.xy * 4.0;
  float W = 4.0;
  for ( int i = 1; i <= 3; i ++ ) {
    float f = float( i ), g = 4.0 - f;
    vec2 u0 = vUv + uStep * f, u1 = vUv - uStep * f;
    float d0 = texture2D( tLin, u0 ).r, d1 = texture2D( tLin, u1 ).r;
    float w0 = d0 * c > 0.0 ? g * exp( - 70.0 * abs( abs( d0 ) - abs( c ) - slope * f ) / abs( c ) ) : 0.0;
    float w1 = d1 * c > 0.0 ? g * exp( - 70.0 * abs( abs( d1 ) - abs( c ) + slope * f ) / abs( c ) ) : 0.0;
    sum += texture2D( tSrc, u0 ).xy * w0 + texture2D( tSrc, u1 ).xy * w1;
    W += w0 + w1;
  }
  gl_FragColor = vec4( sum / W, s0.zw );
}
`;

const SRGB = /* glsl */ `
vec3 poToLinear( vec3 c ) { return mix( c / 12.92, pow( ( c + 0.055 ) / 1.055, vec3( 2.4 ) ), step( 0.04045, c ) ); }
vec3 poToSrgb( vec3 c ) { c = max( c, 0.0 ); return mix( c * 12.92, 1.055 * pow( c, vec3( 1.0 / 2.4 ) ) - 0.055, step( 0.0031308, c ) ); }
`;

export const POST_APPLY_FRAG = /* glsl */ `${COMMON}
uniform sampler2D tSrc;
uniform sampler2D tDepth;
uniform sampler2D tOcc;
uniform sampler2D tLin;
uniform vec2 uHalf;     // size of the half-resolution targets
uniform float uLogFar;
uniform vec2 uTan;
uniform vec3 uUp;
uniform vec3 uCam;      // camera: x, height above the floor (<= 0: no floor), z
uniform mat3 uRot;      // view -> world
uniform vec4 uK;        // AO exponent, shadow share, inside, floor light
uniform vec3 uFloor;    // radius of the pool of light, mirror, contact line
uniform vec2 uPool;     // middle of the pool of light (world x, z)
${LINEAR_DEPTH}
${SRGB}
float hash( vec2 p ) { vec3 q = fract( vec3( p.xyx ) * 0.1031 ); q += dot( q, q.yzx + 33.33 ); return fract( ( q.x + q.y ) * q.z ); }
float noise( vec2 p ) {
  vec2 i = floor( p ), f = p - i;
  f = f * f * ( 3.0 - 2.0 * f );
  return mix( mix( hash( i ), hash( i + vec2( 1.0, 0.0 ) ), f.x ), mix( hash( i + vec2( 0.0, 1.0 ) ), hash( i + 1.0 ), f.x ), f.y );
}
vec2 project( vec3 p ) { return ( p.xy / ( - p.z * uTan ) ) * 0.5 + 0.5; }
// height of what hangs over the floor point P (view space), up to top; none: 1e3
float overhang( vec3 P, float top ) {
  float h0 = 0.0, h1 = 0.0;
  for ( int j = 1; j <= 7; j ++ ) {
    h0 = h1;
    h1 = top * float( j * j ) / 49.0;
    vec3 p = P + uUp * h1;
    float s = texture2D( tLin, project( p ) ).r;
    if ( s <= 0.0 || - p.z < s || - p.z > s + 0.12 ) continue;
    for ( int i = 0; i < 4; i ++ ) {
      float h = 0.5 * ( h0 + h1 );
      p = P + uUp * h;
      s = texture2D( tLin, project( p ) ).r;
      if ( s > 0.0 && - p.z > s ) h1 = h; else h0 = h;
    }
    return h1;
  }
  return 1e3;
}
void main() {
  vec4 src = texture2D( tSrc, vUv );
  ivec2 size = textureSize( tDepth, 0 );
  float z = texelFetch( tDepth, clamp( ivec2( vUv * vec2( size ) ), ivec2( 0 ), size - 1 ), 0 ).r;
  float w = z < 0.9999 ? poLinear( z ) : 0.0;
  vec3 dir = vec3( ( vUv * 2.0 - 1.0 ) * uTan, - 1.0 );
  bool ground = false;
  if ( z >= 0.9999 && uCam.y > 0.0 ) {
    float dy = dot( uUp, dir );
    if ( dy < - 1e-4 && - uCam.y / dy < 14.0 ) { ground = true; w = uCam.y / dy; }
  }
  if ( w == 0.0 ) { gl_FragColor = vec4( src.rgb, 1.0 ); return; }

  // the four half-resolution samples around the pixel, those of the same surface
  vec2 h = vUv * uHalf - 0.5;
  vec2 i0 = floor( h ), f = h - i0;
  vec4 occ = vec4( 0.0 );
  float W = 0.0;
  vec4 best = vec4( 1.0, 1.0, 0.0, 0.0 );
  float bd = 1e9, mirror = 0.0;
  for ( int y = 0; y < 2; y ++ ) for ( int x = 0; x < 2; x ++ ) {
    vec2 u = ( i0 + vec2( float( x ), float( y ) ) + 0.5 ) / uHalf;
    float l = texture2D( tLin, u ).r;
    vec4 o = texture2D( tOcc, u );
    float e = l * w > 0.0 ? abs( abs( l ) - abs( w ) ) / abs( w ) : 10.0;
    if ( e < bd ) { bd = e; best.xy = o.xy; }
    float near = ( x == 0 ? 1.0 - f.x : f.x ) * ( y == 0 ? 1.0 - f.y : f.y );
    if ( l < 0.0 && o.z > 0.0 ) { mirror += near; best.zw = o.zw; }
    float g = near * exp( - 60.0 * e ) + 1e-6;
    occ += o * g; W += g;
  }
  occ = bd < 0.2 && W > 1e-3 ? occ / W : best;

  vec3 c = poToLinear( src.rgb );
  if ( ground ) {
    vec3 p = uRot * ( dir * - w ) + vec3( uCam.x, 0.0, uCam.z );
    float r = length( p.xz - uPool );
    // polished dark floor: a pool of light under the body, lost in the backdrop farther out
    float pool = exp( - r * r / ( uFloor.x * uFloor.x ) );
    float fade = 1.0 - smoothstep( 1.6 * uFloor.x, 4.2 * uFloor.x, r );
    vec3 fl = vec3( 0.050, 0.058, 0.072 ) * ( pool * 0.95 + 0.05 * fade ) * uK.w * ( 1.0 - uK.z );
    float cosV = clamp( dot( uUp, normalize( - dir ) ), 0.0, 1.0 );
    // a satin finish: faint clouds in the shine, gone where they would be finer than a pixel
    float px = 2.0 * uTan.y * - w / uHalf.y, foot = px / max( cosV, 0.05 );
    float satin = ( noise( p.xz * 9.0 ) - 0.5 ) * ( 1.0 - smoothstep( 0.03, 0.08, foot ) ) + 0.6 * ( noise( p.xz * 41.0 ) - 0.5 ) * ( 1.0 - smoothstep( 0.006, 0.018, foot ) );
    fl *= 1.0 + 0.12 * satin;
    float fr = ( 0.07 + 0.93 * pow( 1.0 - cosV, 5.0 ) ) * ( 1.0 + 0.35 * satin );
    float vis = pow( occ.x, uK.x * 1.15 );
    if ( uFloor.z > 0.0 ) {
      float fall = max( 0.006, px );
      vis *= 1.0 - uFloor.z * exp( - overhang( dir * - w, 5.0 * fall ) / fall );
    }
    c = ( c + fl ) * mix( 1.0, vis, 0.92 * fade ) * mix( vec3( 1.0 ), vec3( 0.34, 0.36, 0.42 ), ( 1.0 - occ.y ) * 0.9 * fade );
    if ( best.z > 0.0 && uFloor.y > 0.0 ) {
      // the picture of the body in the floor: softer and fainter the longer the mirrored ray
      float hw = abs( texture2D( tLin, best.zw ).r );
      float len = length( vec3( ( best.zw * 2.0 - 1.0 ) * uTan, - 1.0 ) * hw + dir * w );
      vec2 R = ( 0.004 + 0.12 * len ) / ( 2.0 * uTan * max( hw, 1e-6 ) );
      vec3 m = vec3( 0.0 );
      for ( int i = 0; i < 9; i ++ ) {
        float o = float( i ), a = o * 2.399963;
        vec2 u = best.zw + R * sqrt( o / 9.0 ) * vec2( cos( a ), sin( a ) );
        // (only what stands on the floor: the backdrop is in the floor's own light already)
        float s = texture2D( tLin, u ).r;
        if ( s > 0.0 && abs( s - hw ) < 0.15 ) m += poToLinear( texture2D( tSrc, u ).rgb );
      }
      c += m / 9.0 * uFloor.y * fr * mirror * exp( - len / 0.2 ) * ( 1.0 - uK.z ) * fade;
    }
  } else {
    // (inside a tube every wall sees the opposite one: only what is darker than that is a fold)
    float vis = pow( clamp( occ.x * ( 1.0 + 0.4 * uK.z ), 0.0, 1.0 ), uK.x );
    // light bounced between the walls of a fold carries their colour (Jimenez 2016, multi-bounce fit)
    vec3 al = clamp( c * 1.7 + 0.04, 0.0, 0.92 );
    vec3 a = 2.0404 * al - 0.3324, b = - 4.7951 * al + 0.6417, d = 2.7552 * al + 0.6903;
    vec3 ao = max( vec3( vis ), ( ( vis * a + b ) * vis + d ) * vis );
    // highlights are mirrored light, not ambient
    float lum = dot( c, vec3( 0.2126, 0.7152, 0.0722 ) );
    ao = mix( ao, vec3( 1.0 ), 0.75 * smoothstep( 0.55, 0.95, lum ) );
    // shadow: the fill and the light scattered under a surface stay, warm
    vec3 sh = mix( vec3( 1.0 ), vec3( 1.0 - uK.y ) + uK.y * vec3( 0.16, 0.05, 0.03 ), 1.0 - occ.y );
    c *= ao * sh;
  }
  gl_FragColor = vec4( poToSrgb( c ), 1.0 );
}
`;

export const POST_BRIGHT_FRAG = /* glsl */ `${COMMON}
uniform sampler2D tSrc;
uniform vec2 uTexel;
uniform float uFrom;
${SRGB}
vec3 pick( vec2 u ) {
  vec3 c = poToLinear( clamp( texture2D( tSrc, u ).rgb, 0.0, 1.0 ) );
  float l = max( c.r, max( c.g, c.b ) );
  // the scene is already tone-mapped: give the brightest part its range back
  float k = smoothstep( uFrom, 1.0, l ) * ( 1.0 + 3.0 * smoothstep( 0.8, 1.0, l ) );
  c = c * k + c * 0.025;
  return c / ( 1.0 + 0.25 * max( c.r, max( c.g, c.b ) ) );
}
void main() {
  gl_FragColor = vec4( 0.25 * ( pick( vUv + uTexel * vec2( - 0.5, - 0.5 ) ) + pick( vUv + uTexel * vec2( 0.5, - 0.5 ) )
    + pick( vUv + uTexel * vec2( - 0.5, 0.5 ) ) + pick( vUv + uTexel * vec2( 0.5, 0.5 ) ) ), 1.0 );
}
`;

/** 13-tap half-size step (Jimenez 2014, "Next Generation Post Processing in Call of Duty: Advanced Warfare"). */
export const POST_DOWN_FRAG = /* glsl */ `${COMMON}
uniform sampler2D tSrc;
uniform vec2 uTexel;
vec3 s( float x, float y ) { return texture2D( tSrc, vUv + uTexel * vec2( x, y ) ).rgb; }
void main() {
  vec3 c = ( s( - 1.0, - 1.0 ) + s( 1.0, - 1.0 ) + s( - 1.0, 1.0 ) + s( 1.0, 1.0 ) ) * 0.125;
  c += s( 0.0, 0.0 ) * 0.125;
  c += ( s( - 2.0, - 2.0 ) + s( 2.0, - 2.0 ) + s( - 2.0, 2.0 ) + s( 2.0, 2.0 ) ) * 0.03125;
  c += ( s( 0.0, - 2.0 ) + s( - 2.0, 0.0 ) + s( 2.0, 0.0 ) + s( 0.0, 2.0 ) ) * 0.0625;
  gl_FragColor = vec4( c, 1.0 );
}
`;

/** Tent-filtered step up, added to the level above. */
export const POST_UP_FRAG = /* glsl */ `${COMMON}
uniform sampler2D tSrc;
uniform sampler2D tAdd;
uniform vec2 uTexel;
vec3 s( float x, float y ) { return texture2D( tSrc, vUv + uTexel * vec2( x, y ) ).rgb; }
void main() {
  vec3 c = s( 0.0, 0.0 ) * 0.25 + ( s( 0.0, 1.0 ) + s( 0.0, - 1.0 ) + s( 1.0, 0.0 ) + s( - 1.0, 0.0 ) ) * 0.125
    + ( s( 1.0, 1.0 ) + s( - 1.0, 1.0 ) + s( 1.0, - 1.0 ) + s( - 1.0, - 1.0 ) ) * 0.0625;
  gl_FragColor = vec4( texture2D( tAdd, vUv ).rgb + c, 1.0 );
}
`;

export const POST_FINISH_FRAG = /* glsl */ `${COMMON}
uniform sampler2D tSrc;
uniform sampler2D tBloom;
uniform vec2 uTexel;
uniform vec4 uTone;   // contrast, saturation, vignette, grain
uniform vec4 uMix;    // bloom, sharpen, inside, time
${SRGB}
float hash( vec2 p ) { vec3 q = fract( vec3( p.xyx ) * 0.1031 ); q += dot( q, q.yzx + 33.33 ); return fract( ( q.x + q.y ) * q.z ); }
void main() {
  vec3 e = clamp( texture2D( tSrc, vUv ).rgb, 0.0, 1.0 );
  if ( uMix.y > 0.0 ) {
    vec3 n = texture2D( tSrc, vUv + vec2( 0.0, uTexel.y ) ).rgb, s = texture2D( tSrc, vUv - vec2( 0.0, uTexel.y ) ).rgb;
    vec3 a = texture2D( tSrc, vUv + vec2( uTexel.x, 0.0 ) ).rgb, b = texture2D( tSrc, vUv - vec2( uTexel.x, 0.0 ) ).rgb;
    vec3 lo = min( e, min( min( n, s ), min( a, b ) ) ), hi = max( e, max( max( n, s ), max( a, b ) ) );
    e = clamp( e + ( e - 0.25 * ( n + s + a + b ) ) * uMix.y, lo, hi );
  }
  vec3 c = poToLinear( e );
  vec3 bl = texture2D( tBloom, vUv ).rgb * uMix.x;
  // (screen-like: bright areas do not clip)
  c = c + bl * ( 1.0 - 0.6 * c );
  vec2 r = ( vUv * 2.0 - 1.0 ) * vec2( 0.92, 0.80 );
  float vg = dot( r, r );
  c *= 1.0 - uTone.z * smoothstep( 0.25, 1.75, vg );
  e = poToSrgb( c );
  e = min( e, 1.0 );
  // S-curve around middle grey, a touch of cool in the shadows and warmth in the lights
  e = mix( e, e * e * ( 3.0 - 2.0 * e ), uTone.x );
  float l = dot( e, vec3( 0.299, 0.587, 0.114 ) );
  // (pure reds and blues are toned down like on film: flesh, not plastic)
  float hi1 = max( e.r, max( e.g, e.b ) ), sat = ( hi1 - min( e.r, min( e.g, e.b ) ) ) / max( hi1, 1e-3 );
  e = l + ( e - l ) * uTone.y * ( 1.0 - 0.26 * smoothstep( 0.55, 0.95, sat ) );
  vec3 cool = mix( vec3( - 0.004, 0.0, 0.010 ), vec3( 0.006, - 0.001, 0.001 ), uMix.z );
  e += cool * ( 1.0 - smoothstep( 0.0, 0.45, l ) ) * smoothstep( 0.0, 0.04, l ) + vec3( 0.008, 0.002, - 0.006 ) * smoothstep( 0.5, 1.0, l );
  float g = hash( gl_FragCoord.xy + 61.0 * fract( uMix.w * 7.13 ) ) + hash( gl_FragCoord.yx + 17.0 + 37.0 * fract( uMix.w * 5.37 ) ) - 1.0;
  e += g * uTone.w / 255.0 * ( 1.0 - 0.5 * l );
  gl_FragColor = vec4( e, 1.0 );
}
`;

const VERT = /* glsl */ `
varying vec2 vUv;
void main() { vUv = position.xy * 0.5 + 0.5; gl_Position = vec4( position.xy, 0.0, 1.0 ); }
`;

type RenderFn = (scene: THREE.Object3D, camera: THREE.Camera) => void;
type Uniforms = Record<string, THREE.IUniform>;

/**
 * X-ray blend (0…1) up to which the fading skin is the surface the finishing passes see (TissueMaterials.bodyPrepass);
 * beyond it they see the organs behind. Around the change their effect is faded out: at full strength the whole
 * picture jumped darker or lighter in one frame.
 */
export const XRAY_SKIN = 0.6;
const xrayShare = (x: number) => (x > 0 && x < 1 ? THREE.MathUtils.smoothstep(Math.abs(x - XRAY_SKIN), 0.02, 0.38) : 1);

export class PostFx {
  /** Off: the plain picture of the scene pass (A/B). */
  on = true;
  readonly tune = POST;
  /** 1 full; 0 for weak GPUs (low quality): coarse occlusion alone, no key shadow, no mirror in the floor, no bloom. */
  detail = 1;
  private built = -1;
  private readonly quad: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>;
  private readonly cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly mat: Record<'depth' | 'occ' | 'occLow' | 'blur' | 'apply' | 'bright' | 'down' | 'up' | 'finish', THREE.ShaderMaterial>;
  private rt: { lin: THREE.WebGLRenderTarget; occ: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget]; full: THREE.WebGLRenderTarget; bloom: THREE.WebGLRenderTarget[]; up: THREE.WebGLRenderTarget[] } | null = null;
  private w = 0;
  private h = 0;
  private supported: boolean | null = null;
  private readonly rot = new THREE.Matrix3();
  private readonly v = new THREE.Vector3();

  constructor(private readonly renderer: THREE.WebGLRenderer, private readonly renderFn: RenderFn) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    const make = (name: string, fragmentShader: string, uniforms: Uniforms, defines: Record<string, number> = {}) => new THREE.ShaderMaterial({
      name: `post:${name}`, uniforms, defines, vertexShader: VERT, fragmentShader, depthTest: false, depthWrite: false, toneMapped: false,
    });
    const v2 = () => ({ value: new THREE.Vector2() }), v3 = () => ({ value: new THREE.Vector3() }), v4 = () => ({ value: new THREE.Vector4() }), tex = () => ({ value: null });
    const occ = (): Uniforms => ({ tLin: tex(), uTan: v2(), uTexel: v2(), uUp: v3(), uKey: v3(), uAo: v4(), uShadow: v2() });
    this.mat = {
      depth: make('depth', POST_DEPTH_FRAG, { tDepth: tex(), uLogFar: { value: 1 }, uTan: v2(), uUp: v3(), uCamY: { value: 0 } }),
      occ: make('occlusion', POST_OCCLUSION_FRAG, occ()),
      occLow: make('occlusion-low', POST_OCCLUSION_FRAG, occ(), { PO_SLICES: 1, PO_STEPS: 4 }),
      blur: make('blur', POST_BLUR_FRAG, { tSrc: tex(), tLin: tex(), uStep: v2() }),
      apply: make('apply', POST_APPLY_FRAG, {
        tSrc: tex(), tDepth: tex(), tOcc: tex(), tLin: tex(), uHalf: v2(), uLogFar: { value: 1 }, uTan: v2(), uUp: v3(), uCam: v3(),
        uRot: { value: this.rot }, uK: v4(), uFloor: v3(), uPool: v2(),
      }),
      bright: make('bright', POST_BRIGHT_FRAG, { tSrc: tex(), uTexel: v2(), uFrom: { value: 0.6 } }),
      down: make('down', POST_DOWN_FRAG, { tSrc: tex(), uTexel: v2() }),
      up: make('up', POST_UP_FRAG, { tSrc: tex(), tAdd: tex(), uTexel: v2() }),
      finish: make('finish', POST_FINISH_FRAG, { tSrc: tex(), tBloom: tex(), uTexel: v2(), uTone: v4(), uMix: v4() }),
    };
    this.quad = new THREE.Mesh(g, this.mat.apply);
    this.quad.name = 'post';
    this.quad.frustumCulled = false;
    this.quad.matrixAutoUpdate = false;
  }

  /** Finishing runs for lit scenes on GPUs with renderable float targets (all of WebGL2's desktop and phone GPUs in practice). */
  active(): boolean {
    if (!this.on || !LOOK.ready) return false;
    if (this.supported === null) {
      const ext = (this.renderer as { extensions?: { has(n: string): boolean } }).extensions;
      this.supported = !!ext && ext.has('EXT_color_buffer_float');
    }
    return this.supported;
  }

  private run(m: THREE.ShaderMaterial, target: THREE.WebGLRenderTarget | null): void {
    this.quad.material = m;
    this.renderer.setRenderTarget(target);
    this.renderFn(this.quad, this.cam);
  }

  private targets(w: number, h: number): NonNullable<PostFx['rt']> {
    if (this.rt && this.w === w && this.h === h && this.built === this.detail) return this.rt;
    this.release();
    this.w = w; this.h = h; this.built = this.detail;
    const div = Math.max(this.detail > 0 ? 2 : 3, h / HALF_MAX);
    const hw = Math.max(1, Math.round(w / div)), hh = Math.max(1, Math.round(h / div));
    const make = (name: string, tw: number, th: number, type: THREE.TextureDataType, format: THREE.PixelFormat, filter: THREE.MagnificationTextureFilter) => {
      const t = new THREE.WebGLRenderTarget(tw, th, { type, format, depthBuffer: false, stencilBuffer: false, minFilter: filter, magFilter: filter, generateMipmaps: false });
      t.texture.name = `post:${name}`;
      return t;
    };
    const half = THREE.HalfFloatType, rgba = THREE.RGBAFormat, lf = THREE.LinearFilter, nf = THREE.NearestFilter;
    const bloom: THREE.WebGLRenderTarget[] = [], up: THREE.WebGLRenderTarget[] = [];
    let bw = Math.max(1, w >> 1), bh = Math.max(1, h >> 1);
    // (a retina canvas starts one step lower: the glow has the same size in the picture)
    while (bh > 640) { bw = Math.max(1, bw >> 1); bh = Math.max(1, bh >> 1); }
    for (let i = 0; i < (this.detail > 0 ? BLOOM_STEPS : 0); i++) {
      bloom.push(make(`bloom-${i}`, bw, bh, half, rgba, lf));
      if (i < BLOOM_STEPS - 1) up.push(make(`bloom-up-${i}`, bw, bh, half, rgba, lf));
      bw = Math.max(1, bw >> 1); bh = Math.max(1, bh >> 1);
    }
    this.rt = {
      lin: make('depth', hw, hh, THREE.FloatType, THREE.RedFormat, nf),
      occ: [make('occlusion-0', hw, hh, half, rgba, nf), make('occlusion-1', hw, hh, half, rgba, nf)],
      full: make('applied', w, h, half, rgba, lf),
      bloom, up,
    };
    return this.rt;
  }

  /** Occlusion, shadow and floor over the scene in `t` (colour encoded for display + depth). Returns the new picture. */
  shade(t: THREE.WebGLRenderTarget, cam: THREE.PerspectiveCamera, phase: number): THREE.WebGLRenderTarget {
    const rt = this.targets(t.width, t.height), P = this.tune, out = 1 - LOOK.inside, share = xrayShare(LOOK.xray);
    const logFar = Math.log2(cam.far + 1);
    const ty = Math.tan(THREE.MathUtils.degToRad(cam.fov) / 2) / Math.max(cam.zoom, 1e-6), tx = ty * cam.aspect;
    const e = cam.matrixWorld.elements;
    // the floor belongs to the studio
    const camY = out > 1e-3 ? e[13] - P.floorY : 0;
    const d = this.mat.depth.uniforms;
    d.tDepth.value = t.depthTexture;
    d.uLogFar.value = logFar;
    d.uTan.value.set(tx, ty);
    d.uUp.value.set(e[1], e[5], e[9]);
    d.uCamY.value = camY;
    this.run(this.mat.depth, rt.lin);

    const om = this.detail > 0 ? this.mat.occ : this.mat.occLow, o = om.uniforms;
    o.tLin.value = rt.lin.texture;
    o.uTan.value.set(tx, ty);
    o.uTexel.value.set(1 / rt.lin.width, 1 / rt.lin.height);
    o.uUp.value.set(e[1], e[5], e[9]);
    const k = LOOK.key;
    o.uKey.value.set(e[0] * k.x + e[1] * k.y + e[2] * k.z, e[4] * k.x + e[5] * k.y + e[6] * k.z, e[8] * k.x + e[9] * k.y + e[10] * k.z).normalize();
    o.uAo.value.set(P.aoRadius, phase, this.detail > 0 && out > 0.01 ? P.shadow * out : 0, this.detail > 0 && camY > 0 ? P.floorMirror : 0);
    o.uShadow.value.set(P.shadowLen, P.shadowFloorLen);
    this.run(om, rt.occ[0]);

    const b = this.mat.blur.uniforms;
    b.tLin.value = rt.lin.texture;
    b.tSrc.value = rt.occ[0].texture;
    b.uStep.value.set(1 / rt.lin.width, 0);
    this.run(this.mat.blur, rt.occ[1]);
    b.tSrc.value = rt.occ[1].texture;
    b.uStep.value.set(0, 1 / rt.lin.height);
    this.run(this.mat.blur, rt.occ[0]);

    const a = this.mat.apply.uniforms;
    a.tSrc.value = t.texture;
    a.tDepth.value = t.depthTexture;
    a.tOcc.value = rt.occ[0].texture;
    a.tLin.value = rt.lin.texture;
    a.uHalf.value.set(rt.lin.width, rt.lin.height);
    a.uLogFar.value = logFar;
    a.uTan.value.set(tx, ty);
    a.uUp.value.set(e[1], e[5], e[9]);
    a.uCam.value.set(e[12], camY, e[14]);
    this.rot.setFromMatrix4(cam.matrixWorld);
    a.uK.value.set((P.ao * out + P.aoInside * LOOK.inside) * share, P.shadow * out * (1 - 0.6 * LOOK.xray) * share, LOOK.inside, P.floorLight * (1 - 0.5 * LOOK.xray));
    a.uFloor.value.set(P.floorPool, this.detail > 0 ? P.floorMirror : 0, P.contact * share);
    // the pool of light lies a little towards the key light
    a.uPool.value.set(0.3 * k.x, 0.02 + 0.3 * k.z);
    this.run(this.mat.apply, rt.full);
    return rt.full;
  }

  /** Bloom and tone of the picture `src` (encoded for display) into `target` (null: the canvas). `sharpen`: it went through the TAA. */
  finish(src: THREE.Texture, target: THREE.WebGLRenderTarget | null, sharpen: boolean): void {
    const rt = this.rt, P = this.tune;
    if (!rt) return;
    const glow = rt.bloom.length > 0 ? this.bloom(rt, src) : null;
    const f = this.mat.finish.uniforms, q = LOOK.inside;
    f.tSrc.value = src;
    f.tBloom.value = glow;
    f.uTexel.value.set(1 / this.w, 1 / this.h);
    f.uTone.value.set(P.contrast, P.saturation, P.vignette + (P.vignetteInside - P.vignette) * q, P.grain);
    f.uMix.value.set(glow ? P.bloom + (P.bloomInside - P.bloom) * q : 0, sharpen ? P.sharpen : 0, q, LOOK.time % 97);
    this.run(this.mat.finish, target);
  }

  /** The glow around the brightest places of `src`. */
  private bloom(rt: NonNullable<PostFx['rt']>, src: THREE.Texture): THREE.Texture {
    const s = this.mat.bright.uniforms;
    s.tSrc.value = src;
    s.uTexel.value.set(1 / rt.bloom[0].width, 1 / rt.bloom[0].height);
    s.uFrom.value = this.tune.bloomFrom;
    this.run(this.mat.bright, rt.bloom[0]);
    const d = this.mat.down.uniforms;
    for (let i = 1; i < BLOOM_STEPS; i++) {
      const from = rt.bloom[i - 1];
      d.tSrc.value = from.texture;
      d.uTexel.value.set(1 / from.width, 1 / from.height);
      this.run(this.mat.down, rt.bloom[i]);
    }
    const u = this.mat.up.uniforms;
    let last = rt.bloom[BLOOM_STEPS - 1];
    for (let i = BLOOM_STEPS - 2; i >= 0; i--) {
      u.tSrc.value = last.texture;
      u.tAdd.value = rt.bloom[i].texture;
      u.uTexel.value.set(1 / last.width, 1 / last.height);
      this.run(this.mat.up, rt.up[i]);
      last = rt.up[i];
    }
    return last.texture;
  }

  private release(): void {
    if (!this.rt) return;
    for (const t of [this.rt.lin, ...this.rt.occ, this.rt.full, ...this.rt.bloom, ...this.rt.up]) t.dispose();
    this.rt = null;
  }

  dispose(): void {
    this.release();
    this.quad.geometry.dispose();
    for (const m of Object.values(this.mat)) m.dispose();
  }
}
