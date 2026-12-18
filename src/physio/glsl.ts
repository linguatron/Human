/**
 * GLSL of the physiology displacement field — the float32 twin of field.ts displace() (same
 * formulas, same constants, generated from F). Positions are relative to uPhRef (a float32 point
 * near the camera's rest position): the anchors arrive as uPhP[i] = anchor − ref computed in double,
 * so the field stays exact at cell scale.
 *
 * Hooks:
 *  - tissue chunks (render/tissueShader.ts): PHYSIO_VERT_BEGIN after <begin_vertex> moves
 *    `transformed` (chunk-local; mesh = translation only) and leaves the displacement in `tsPhD`, so
 *    the relief can stay attached to the tissue (vTsRel − tsPhD);
 *  - instanced micro structures (micro/microMaterials.ts): PHYSIO_VERT_INSTANCED after
 *    <project_vertex> translates each instance by d at its origin.
 * Tissue programs compile the hook in only while the animation is drawn (define PHYSIO, set by
 * TissueMaterials.setPhysio): switched off, the programs are exactly the ones without the animation.
 * Micro structures keep a uniform branch (uPhB.w = 0: nothing evaluated; a few thousand instances).
 */
import type { V3 } from '../sdf/types';
import { TISSUES } from '../anatomy/tissues';
import { A, ANCHORS, COMPONENTS, F, LINE_TAU, restMapOf, STO_LEN } from './field';
import { DET_MIN } from './restTable';

const n = (x: number): string => {
  const s = Number.isInteger(x) ? x.toFixed(1) : x.toPrecision(9);
  return s.includes('e') ? x.toExponential(8) : s;
};
const v3 = (v: readonly number[]): string => `vec3( ${n(v[0])}, ${n(v[1])}, ${n(v[2])} )`;
const scaled = (v: V3, k: number): V3 => [v[0] * k, v[1] * k, v[2] * k];

/** Number of anchors / support boxes (uniform array sizes). */
export const PH_ANCHORS = ANCHORS.length;
export const PH_BOXES = (COMPONENTS.length + 1) * 2;

/**
 * The chordae's vertices in the solid layer: aMat (meshing/chunkMesh.ts: roughness, wetness, bump,
 * pattern id of the vertex's tissue) of `tendon` — in the heart only the chordae tendineae are tendon
 * (the mesher gives their surface exactly these values; no other tissue lies within the tolerance,
 * tests/physio-valves.test.ts) — within CHORDAE_TOL per channel.
 */
const TENDON = TISSUES.find((t) => t.key === 'tendon')!;
export const CHORDAE_MAT: readonly [number, number, number, number] = [TENDON.rough, TENDON.wet, TENDON.bump, TENDON.pattern];
export const CHORDAE_TOL: readonly [number, number, number, number] = [0.01, 0.01, 0.01, 0.5];

function lineFn(name: string, i0: number, count: number, cum: readonly number[] | null, radii: readonly number[] | null): string {
  const m = count - 1;
  const cumArr = cum ? `const float ${name}_CUM[${count}] = float[${count}]( ${cum.map(n).join(', ')} );` : '';
  const radArr = radii ? `const float ${name}_R[${count}] = float[${count}]( ${radii.map(n).join(', ')} );` : '';
  return /* glsl */ `
${cumArr}
${radArr}
// smooth projection onto the polyline (field.ts line(): the same weighted means, accumulated online
// with a running minimum - no local arrays): xyz = radial vector (length r), w = arc length
vec4 ${name}( vec3 p, out float r, out float R ) {
  float m = 1e9, ws = 0.0, s = 0.0, rs = 0.0;
  vec3 es = vec3( 0.0 );
  for ( int i = 0; i < ${m}; i ++ ) {
    vec3 a = uPhP[ ${i0} + i ];
    vec3 ab = uPhP[ ${i0} + i + 1 ] - a, ap = p - a;
    float t = clamp( dot( ap, ab ) / dot( ab, ab ), 0.0, 1.0 );
    vec3 e = ap - ab * t;
    float d = length( e );
    float si = ${cum ? `${name}_CUM[ i ] + t * ( ${name}_CUM[ i + 1 ] - ${name}_CUM[ i ] )` : '0.0'};
    float ri = ${radii ? `${name}_R[ i ] + t * ( ${name}_R[ i + 1 ] - ${name}_R[ i ] )` : '0.0'};
    if ( d < m ) {
      float k = exp( ( d - m ) * ${n(1 / LINE_TAU)} );
      ws = ws * k + 1.0; s = s * k + si; rs = rs * k + ri; es = es * k + e;
      m = d;
    } else {
      float w = exp( ( m - d ) * ${n(1 / LINE_TAU)} );
      ws += w; s += w * si; rs += w * ri; es += w * e;
    }
  }
  r = max( m - ${n(LINE_TAU)} * log( ws ), 0.0 );
  R = rs / ws;
  float el = length( es );
  return vec4( el > 1e-12 ? es * ( r / el ) : vec3( 0.0 ), s / ws );
}`;
}

/**
 * Mitral / tricuspid closure (field.ts avClosure): the fraction of the way to the valve axis times the
 * radial vector — of every layer (glass false) or of the leaflets (glass true, in rest space).
 */
function avValve(name: string, j: 0 | 1): string {
  const V = j === 0 ? F.mv : F.tv, idx = j === 0 ? A.mv : A.tv;
  const lb = F.tvLobe, sa = F.tvSaddle;
  const tv = j === 1 ? /* glsl */ `
  vec3 q = e - ${v3(sa.o)};
  hs = ${n(sa.rc)} - length( q - dot( q, ${v3(sa.w)} ) * ${v3(sa.w)} );
  vec3 l = e - ${v3(lb.o)};
  vec3 la = vec3( dot( l, ${v3(lb.ax[0])} ), dot( l, ${v3(lb.ax[1])} ), dot( l, ${v3(lb.ax[2])} ) );
  float k0 = length( la * ${v3(lb.r.map((r) => 1 / r))} ), k1 = length( la * ${v3(lb.r.map((r) => 1 / (r * r)))} );
  sd = phSmin( sd, k1 > 1e-12 ? k0 * ( k0 - 1.0 ) / k1 : ${n(-lb.r[2])}, ${n(lb.k)} );` : '';
  return /* glsl */ `
vec3 ${name}( vec3 p, bool glass ) {
  vec3 e = p - uPhP[ ${idx} ];
  float h = dot( e, ${v3(V.U)} );
  float bot = 1.0 - phS( ${n(V.depth)}, ${n(V.depth + F.avcB)}, h );
  if ( bot <= 0.0 || h <= -0.002 ) return vec3( 0.0 );
  vec3 rv = e - h * ${v3(V.U)};
  float rho = length( rv );
  if ( rho >= ${n(V.reach)} ) return vec3( 0.0 );
  float hs = h, sd = phRoundCone( rho, h, ${n(V.Ra)}, ${n(V.Rf)}, ${n(V.depth)} );${tv}
  if ( hs <= 0.0 ) return vec3( 0.0 );
  float c = glass
    ? ${n(F.avcMax)} * bot * phS( 0.0, ${n(V.z1)}, hs ) * ( 1.0 - phS( ${n(F.avcW0)}, ${n(F.avcW1)}, sd ) )
    : ${n(F.avcC)} * bot * phS( ${n(F.avcC0)}, ${n(F.avcC1)}, hs ) * ( 1.0 - phS( ${n(F.avcCW0)}, ${n(F.avcCW1)}, sd ) );
  return c * rv;
}`;
}

/** Chordae of the mitral / tricuspid valve (field.ts chordClosure): the fraction of the way to the axis times the radial vector. */
function chordFn(name: string, j: 0 | 1): string {
  const V = j === 0 ? F.mv : F.tv, idx = j === 0 ? A.mv : A.tv, sa = F.tvSaddle;
  const tv = j === 1 ? /* glsl */ `
  vec3 q = e - ${v3(sa.o)};
  hs = ${n(sa.rc)} - length( q - dot( q, ${v3(sa.w)} ) * ${v3(sa.w)} );` : '';
  return /* glsl */ `
vec3 ${name}( vec3 p ) {
  vec3 e = p - uPhP[ ${idx} ];
  float h = dot( e, ${v3(V.U)} );
  if ( h <= 0.0 || h >= ${n(V.chH1)} ) return vec3( 0.0 );
  vec3 rv = e - h * ${v3(V.U)};
  float rho = length( rv );
  if ( rho >= ${n(F.chR1)} ) return vec3( 0.0 );
  float hs = h;${tv}
  if ( hs <= 0.0 ) return vec3( 0.0 );
  return ( ${n(F.avcMax)} * phS( 0.0, ${n(V.z1)}, hs ) * ( 1.0 - phS( ${n(V.chH0)}, ${n(V.chH1)}, h ) ) * ( 1.0 - phS( ${n(F.chR0)}, ${n(F.chR1)}, rho ) ) ) * rv;
}`;
}

function atrium(idx: number, ax: [V3, V3, V3], R: V3): string {
  return /* glsl */ `
  {
    vec3 e = p - uPhP[ ${idx} ];
    float rho = length( vec3( dot( e, ${v3(scaled(ax[0], 1 / R[0]))} ), dot( e, ${v3(scaled(ax[1], 1 / R[1]))} ), dot( e, ${v3(scaled(ax[2], 1 / R[2]))} ) ) );
    d += ( - uPhA.y * ${n(F.atF)} * ( 1.0 - phS( ${n(F.atK0)}, ${n(F.atK1)}, rho ) ) ) * e;
  }`;
}

function semilunar(idx: number, fr: readonly [V3, V3, V3], R: number, open: number): string {
  return /* glsl */ `
  {
    vec3 e = p - uPhP[ ${idx} ];
    float h = dot( e, ${v3(fr[0])} );
    vec3 rv = e - h * ${v3(fr[0])};
    float rho = length( rv );
    float w = ( 1.0 - phS( ${n(R)}, ${n(R * 1.18)}, rho ) ) * phS( -0.004, -0.0025, h ) * ( 1.0 - phS( ${n(R * F.slTop0)}, ${n(R * F.slTop1)}, h ) );
    if ( w > 0.0 ) {
      vec3 nr = rv / max( rho, 1e-5 );
      float az = atan( dot( nr, ${v3(fr[2])} ), dot( nr, ${v3(fr[1])} ) );
      float sm = abs( sin( 1.5 * az ) );
      float q0 = rho - ${n(R + F.slHinge[0])}, q1 = h + ${n(-F.slHinge[1])};
      float be = atan( q1, q0 );
      if ( be < ${n(-Math.PI / 2)} ) be += ${n(2 * Math.PI)};
      float ql = sqrt( q0 * q0 + q1 * q1 );
      float b2 = be + uPhB.z * ${n(1 - F.slKeep)} * ( ${n(F.slOpenC)} + ${n(open - F.slOpenC)} * sm - be );
      float d0 = ql * cos( b2 ) - q0, d1 = ql * sin( b2 ) - q1;
      d += w * ( d0 * nr + d1 * ${v3(fr[0])} );
    }
  }`;
}

/** Uniform declarations + field functions (vertex shader, after <common>). */
export const PHYSIO_VERT_PARS = /* glsl */ `
uniform vec4 uPhA; // cv, ca, bd, ao
uniform vec4 uPhB; // br, avc, so, on
uniform vec4 uPhW; // eso wave centre, amplitude; antral wave centre, amplitude
uniform vec3 uPhRef;
uniform vec3 uPhP[ ${PH_ANCHORS} ];
uniform vec3 uPhBox[ ${PH_BOXES} ];

float phS( float e0, float e1, float x ) { float t = clamp( ( x - e0 ) / ( e1 - e0 ), 0.0, 1.0 ); return t * t * ( 3.0 - 2.0 * t ); }
bool phIn( vec3 p, int i ) { return all( greaterThanEqual( p, uPhBox[ i ] ) ) && all( lessThanEqual( p, uPhBox[ i + 1 ] ) ); }
// round cone about an axis in its (rho, h) half-plane; polynomial smooth minimum (field.ts)
float phRoundCone( float rho, float h, float r1, float r2, float len ) {
  float b = ( r1 - r2 ) / len, a = sqrt( 1.0 - b * b );
  float k = a * h - b * rho;
  if ( k < 0.0 ) return length( vec2( rho, h ) ) - r1;
  if ( k > a * len ) return length( vec2( rho, h - len ) ) - r2;
  return a * rho + b * h - r1;
}
float phSmin( float a, float b, float k ) { float h = clamp( 0.5 + 0.5 * ( b - a ) / k, 0.0, 1.0 ); return b + ( a - b ) * h - k * h * ( 1.0 - h ); }
${avValve('phMitral', 0)}
${avValve('phTricuspid', 1)}
${chordFn('phMitralCh', 0)}
${chordFn('phTricuspidCh', 1)}
${lineFn('phAorta', A.aorta, F.aoN, null, null)}
${lineFn('phPt', A.pt, F.ptN, null, null)}
${lineFn('phEso', A.eso, F.esoN, F.esoCum, null)}
${lineFn('phSto', A.sto, F.stoN, F.stoCum, F.stoR)}

vec3 phHeart( vec3 p ) {
  vec3 d = vec3( 0.0 );
  float u = - dot( p - uPhP[ ${A.apex} ], ${v3(F.L)} );
  vec3 q = p - uPhP[ ${A.lv} ];
  float qs = dot( q, ${v3(F.SD)} ), qt = dot( q, ${v3(F.TD)} );
  float r = sqrt( qs * qs + qt * qt );
  // every heart term vanishes outside the cylinder u in [0, gA2], r < latR1 (exact early exit)
  if ( u <= 0.0 || u >= ${n(F.gA2)} || r >= ${n(F.latR1)} ) return d;
  if ( uPhA.x != 0.0 ) {
    float pu = phS( ${n(F.vU0)}, ${n(F.vU1)}, u ) * ( 1.0 - phS( ${n(F.vU2)}, ${n(F.vU3)}, u ) );
    float flv = ${n(F.lvF)} * ( 1.0 - phS( ${n(F.lvR0)}, ${n(F.lvR1)}, r ) );
    float side = phS( ${n(F.rvSide0)}, ${n(F.rvSide1)}, qs / max( r, 1e-6 ) );
    float frv = ${n(F.rvF)} * side * phS( ${n(F.rvIn0)}, ${n(F.rvIn1)}, r ) * ( 1.0 - phS( ${n(F.rvOut0)}, ${n(F.rvOut1)}, r ) );
    d += ( - uPhA.x * pu * ( flv + frv ) ) * ( qs * ${v3(F.SD)} + qt * ${v3(F.TD)} );
  }
  if ( uPhA.z != 0.0 ) {
    float g = phS( 0.0, ${n(F.gU1)}, u ) - 0.75 * phS( ${n(F.gA0)}, ${n(F.gA1)}, u ) - 0.25 * phS( ${n(F.gA1)}, ${n(F.gA2)}, u );
    d += ( uPhA.z * ${n(F.bd)} * g * ( 1.0 - phS( ${n(F.latR0)}, ${n(F.latR1)}, r ) ) ) * ${v3(F.L)};
  }
  if ( uPhA.y != 0.0 ) {${atrium(A.ra, F.raAx, F.raR)}${atrium(A.la, F.laAx, F.laR)}
  }
  if ( uPhB.y != 0.0 ) d -= uPhB.y * ( phMitral( p, false ) + phTricuspid( p, false ) );
  // the sternocostal surface slides along the back of the sternum
  float delta = dot( uPhP[ ${A.chest} ] - p, ${v3(F.chestN)} );
  float dn = dot( d, ${v3(F.chestN)} );
  if ( dn > 0.0 ) d -= ${v3(F.chestN)} * ( dn * ( 1.0 - phS( 0.0, ${n(F.chestK1)}, delta ) ) );
  return d * phS( ${n(F.chestF0)}, ${n(F.chestF1)}, delta );
}

vec3 phBreath( vec3 p ) {
  vec3 b = p - uPhP[ ${A.breath} ];
  float ax = abs( b.x );
  float v = phS( ${n(F.brVTop)}, ${n(F.brVDome)}, b.y ) * phS( ${n(F.brVLow0)}, ${n(F.brVLow1)}, b.y );
  float rh = length( vec2( b.x * ${n(1 / F.brAx)}, b.z * ${n(1 / F.brAz)} ) );
  float sp = length( vec2( b.x, b.z - ${n(F.brSpineZ)} ) );
  float hw = ( 1.0 - phS( ${n(F.brH0)}, ${n(F.brH1)}, rh ) ) * phS( ${n(F.brSp0)}, ${n(F.brSp1)}, sp );
  float ez = ${n(F.brChest)} * phS( ${n(F.brChY[0])}, ${n(F.brChY[1])}, b.y ) * phS( ${n(F.brChY[2])}, ${n(F.brChY[3])}, b.y )
    + ${n(F.brAbd)} * phS( ${n(F.brAbY[0])}, ${n(F.brAbY[1])}, b.y ) * phS( ${n(F.brAbY[2])}, ${n(F.brAbY[3])}, b.y );
  float zf = ( b.z - ${n(F.brZ0)} ) * phS( ${n(F.brZf0)}, ${n(F.brZf1)}, b.z ) * ( 1.0 - phS( ${n(F.brZc0)}, ${n(F.brZc1)}, b.z ) );
  float ex = ${n(F.brLat)} * phS( ${n(F.brLatY[0])}, ${n(F.brLatY[1])}, b.y ) * phS( ${n(F.brLatY[2])}, ${n(F.brLatY[3])}, b.y );
  return uPhB.x * vec3(
    ex * b.x * ( 1.0 - phS( ${n(F.brWl0)}, ${n(F.brWl1)}, ax ) ) * ( 1.0 - phS( ${n(F.brZc0)}, ${n(F.brZc1)}, b.z ) ) * ( 1.0 - phS( ${n(F.brZb0)}, ${n(F.brZb1)}, b.z ) ),
    - ${n(F.brD)} * v * hw,
    ez * zf * ( 1.0 - phS( ${n(F.brWz0)}, ${n(F.brWz1)}, ax ) ) );
}

vec3 phArteries( vec3 p ) {
  float r, R;
  vec4 a = phAorta( p, r, R );
  vec3 d = ( uPhA.w * ${n(F.aoF)} * ( 1.0 - phS( ${n(F.aoK0)}, ${n(F.aoK1)}, r * ${n(1 / F.aoR)} ) ) ) * a.xyz;
  a = phPt( p, r, R );
  return d + ( uPhA.w * ${n(F.aoF)} * ( 1.0 - phS( ${n(F.aoK0)}, ${n(F.aoK1)}, r * ${n(1 / F.ptR)} ) ) ) * a.xyz;
}

vec3 phEsophagus( vec3 p ) {
  float r, R;
  vec4 a = phEso( p, r, R );
  float t = ( a.w - uPhW.x ) * ${n(1 / F.esoSigma)};
  return ( - uPhW.y * exp( - t * t ) * ( 1.0 - phS( ${n(F.esoK0)}, ${n(F.esoK1)}, r * ${n(1 / F.esoR)} ) ) ) * a.xyz;
}

vec3 phStomach( vec3 p ) {
  float r, R;
  vec4 a = phSto( p, r, R );
  float t = ( a.w - uPhW.z ) * ${n(1 / F.stoSigma)};
  float amp = uPhW.w * ( ${n(F.stoA0)} + ${n(F.stoA1 / STO_LEN)} * a.w );
  return ( - amp * exp( - t * t ) * ( 1.0 - phS( ${n(F.stoK0)}, ${n(F.stoK1)}, r / R ) ) ) * a.xyz;
}

vec3 phValves( vec3 p ) {
  vec3 d = vec3( 0.0 );
  if ( uPhB.z != 0.0 ) {${semilunar(A.av, F.avF, F.avR, F.slOpen[0])}${semilunar(A.pv, F.pvF, F.pvR, F.slOpen[1])}
  }
  if ( uPhB.y != 0.0 ) d -= uPhB.y * ( phMitral( p, true ) + phTricuspid( p, true ) );
  return d;
}

// every layer's displacement at rest point p (relative to uPhRef)
vec3 physioLayers( vec3 p ) {
  vec3 d = vec3( 0.0 );
  if ( ! phIn( p, 0 ) ) return d;
  if ( phIn( p, 2 ) ) d += phHeart( p );
  if ( uPhB.x != 0.0 && phIn( p, 4 ) ) d += phBreath( p );
  if ( uPhA.w != 0.0 && phIn( p, 6 ) ) d += phArteries( p );
  if ( uPhW.y != 0.0 && phIn( p, 8 ) ) d += phEsophagus( p );
  if ( uPhW.w != 0.0 && phIn( p, 10 ) ) d += phStomach( p );
  return d;
}

// d(p) at rest point p; glass: the valves (AV leaflets, semilunar cusps) move in rest space first,
// then with every layer at the moved point (field.ts displace: d = v + d_all(p + v))
vec3 physioDisp( vec3 p, bool glass ) {
  if ( glass && ( uPhB.y != 0.0 || uPhB.z != 0.0 ) && phIn( p, 0 ) && phIn( p, 12 ) ) {
    vec3 v = phValves( p );
    return v + physioLayers( p + v );
  }
  return physioLayers( p );
}

// d(p) of the chordae tendineae (field.ts displaceChordae): they close with the leaflets they hold in
// rest space, then move with every layer at the moved point
vec3 physioChordae( vec3 p ) {
  if ( uPhB.y != 0.0 && phIn( p, 0 ) && phIn( p, 12 ) ) {
    vec3 w = - uPhB.y * ( phMitralCh( p ) + phTricuspidCh( p ) );
    return w + physioLayers( p + w );
  }
  return physioLayers( p );
}
#ifdef PHYSIO_MAP
// the scan space (physio/restTable.ts): the field is defined in P, the vertices are in S; y below is an S
// position relative to uPhRef, the field is evaluated at the rest point M(y) - uPhRef = y + u(y) (the anchors
// are P points relative to the same uPhRef) and its displacement pushed forward to S
uniform highp sampler3D uPhMapT;
uniform vec4 uPhMapO;
uniform vec3 uPhMapC;
// the table's node coordinates of y
vec3 phMapF( vec3 y ) { return y * uPhMapO.w + uPhMapO.xyz; }
// y is on the table (restTable.ts onTable: nothing moves elsewhere)
bool phMapIn( vec3 y ) {
  vec3 f = phMapF( y );
  return all( greaterThanEqual( f, vec3( 0.0 ) ) ) && all( lessThanEqual( f, vec3( textureSize( uPhMapT, 0 ) - 1 ) ) );
}
// u(y) = M(y) - y, trilinear in the half-float nodes, clamped onto the table, and its gradient G (column a:
// du / dx_a; 0 along an axis where y is clamped) (restTable.ts tableU)
vec3 phMapU( vec3 y, out mat3 G ) {
  ivec3 n = textureSize( uPhMapT, 0 );
  vec3 r = phMapF( y );
  vec3 f = clamp( r, vec3( 0.0 ), vec3( n - 1 ) );
  vec3 g = vec3( equal( f, r ) ) * uPhMapO.w;
  ivec3 i = min( ivec3( floor( f ) ), n - 2 );
  vec3 t = f - vec3( i );
  vec3 v000 = texelFetch( uPhMapT, i, 0 ).xyz, v100 = texelFetch( uPhMapT, i + ivec3( 1, 0, 0 ), 0 ).xyz;
  vec3 v010 = texelFetch( uPhMapT, i + ivec3( 0, 1, 0 ), 0 ).xyz, v110 = texelFetch( uPhMapT, i + ivec3( 1, 1, 0 ), 0 ).xyz;
  vec3 v001 = texelFetch( uPhMapT, i + ivec3( 0, 0, 1 ), 0 ).xyz, v101 = texelFetch( uPhMapT, i + ivec3( 1, 0, 1 ), 0 ).xyz;
  vec3 v011 = texelFetch( uPhMapT, i + ivec3( 0, 1, 1 ), 0 ).xyz, v111 = texelFetch( uPhMapT, i + ivec3( 1, 1, 1 ), 0 ).xyz;
  vec3 c00 = v000 + ( v100 - v000 ) * t.x, c10 = v010 + ( v110 - v010 ) * t.x;
  vec3 c01 = v001 + ( v101 - v001 ) * t.x, c11 = v011 + ( v111 - v011 ) * t.x;
  vec3 c0 = c00 + ( c10 - c00 ) * t.y, c1 = c01 + ( c11 - c01 ) * t.y;
  vec3 ex0 = ( v100 - v000 ) + ( ( v110 - v010 ) - ( v100 - v000 ) ) * t.y;
  vec3 ex1 = ( v101 - v001 ) + ( ( v111 - v011 ) - ( v101 - v001 ) ) * t.y;
  G = mat3( ( ex0 + ( ex1 - ex0 ) * t.z ) * g.x, ( c10 - c00 + ( ( c11 - c01 ) - ( c10 - c00 ) ) * t.z ) * g.y, ( c1 - c0 ) * g.z );
  return c0 + ( c1 - c0 ) * t.z + uPhMapC;
}
// ( I + G )^-1 b; b itself where | det | < DET_MIN (restTable.ts solveIG)
vec3 phSolve( mat3 G, vec3 b ) {
  mat3 A = mat3( 1.0 ) + G;
  return abs( determinant( A ) ) >= ${n(DET_MIN)} ? inverse( A ) * b : b;
}
// the field's displacement d at the rest point pushed forward to S: y* - y with y* + u(y*) = y + u0 + d, the
// linear step and one Newton step (restTable.ts pushForward); d = 0 stays 0
vec3 phPush( vec3 y, vec3 u0, mat3 G0, vec3 d ) {
  if ( d == vec3( 0.0 ) ) return d;
  vec3 e = phSolve( G0, d );
  mat3 G;
  vec3 u = phMapU( y + e, G );
  return e - phSolve( G, e + ( u - u0 ) - d );
}
// physioDisp / physioChordae of the vertex drawn at S position y (field.ts displace / displaceChordae)
vec3 physioDispS( vec3 y, bool glass ) {
  if ( ! phMapIn( y ) ) return vec3( 0.0 );
  mat3 G;
  vec3 u0 = phMapU( y, G );
  return phPush( y, u0, G, physioDisp( y + u0, glass ) );
}
vec3 physioChordaeS( vec3 y ) {
  if ( ! phMapIn( y ) ) return vec3( 0.0 );
  mat3 G;
  vec3 u0 = phMapU( y, G );
  return phPush( y, u0, G, physioChordae( y + u0 ) );
}
#endif
`;

/** Defines line of the scan space (the field queried through a rest map: field.ts setRestMap). */
export const PHYSIO_MAP_DEFINE = '#define PHYSIO_MAP\n';

/**
 * PHYSIO_VERT_PARS for a program compiled now: with the scan space's define while the field is queried
 * through a rest map (set once at the start, before any program is compiled), else exactly PHYSIO_VERT_PARS.
 */
export function physioVertPars(): string {
  return restMapOf() ? PHYSIO_MAP_DEFINE + PHYSIO_VERT_PARS : PHYSIO_VERT_PARS;
}

/** The hook's choice of the field (chordae / glass / every layer) at rest point tsPhP into tsPhD. */
const PHYSIO_PICK = /* glsl */ `
#ifdef TISSUE_GLASS
  tsPhD = physioDisp( tsPhP, true );
#elif defined( TS_NO_AMAT )
  tsPhD = physioDisp( tsPhP, false );
#else
  if ( all( lessThan( abs( aMat - vec4( ${CHORDAE_MAT.map(n).join(', ')} ) ), vec4( ${CHORDAE_TOL.map(n).join(', ')} ) ) ) ) tsPhD = physioChordae( tsPhP );
  else tsPhD = physioDisp( tsPhP, false );
#endif`;

/**
 * Tissue chunks, after <begin_vertex>: rest position = chunk origin (modelMatrix translation; the
 * subtraction of two nearby float32 values is exact) + local position. Leaves `tsPhD`. The tendon
 * vertices of the solid layers (aMat ≈ CHORDAE_MAT; within the valves' box only the chordae) take the
 * chordae's own motion, every other vertex the space field.
 * Geometry without aMat (TS_NO_AMAT: the textured skin, render/skin) has no chordae: the space field.
 * PHYSIO_MAP (the scan space, plan R2): the drawn position is in S, the rest point M̃(y) in P (restTable.ts)
 * and the displacement is pushed forward to S. TS_AREST: the rest position is the per-vertex attribute aRest
 * (absolute atlas metres) instead of M̃(y) (the push-forward still through the table); without PHYSIO_MAP
 * the drawn vertex moves by d(aRest).
 */
export const PHYSIO_VERT_BEGIN = /* glsl */ `
vec3 tsPhD = vec3( 0.0 );
#ifdef PHYSIO
if ( uPhB.w > 0.5 ) {
#ifdef PHYSIO_MAP
  vec3 tsPhY = ( modelMatrix[ 3 ].xyz - uPhRef ) + transformed;
  if ( phMapIn( tsPhY ) ) {
    mat3 tsPhG;
    vec3 tsPhU = phMapU( tsPhY, tsPhG );
#ifdef TS_AREST
    vec3 tsPhP = aRest - uPhRef;
#else
    vec3 tsPhP = tsPhY + tsPhU;
#endif
${PHYSIO_PICK}
    tsPhD = phPush( tsPhY, tsPhU, tsPhG, tsPhD );
  }
#else
#ifdef TS_AREST
  vec3 tsPhP = aRest - uPhRef;
#else
  vec3 tsPhP = ( modelMatrix[ 3 ].xyz - uPhRef ) + transformed;
#endif
${PHYSIO_PICK}
#endif
  transformed += tsPhD;
}
#endif
`;

/** Instanced micro structures, after <project_vertex>: the whole instance moves with d at its origin. */
export const PHYSIO_VERT_INSTANCED = /* glsl */ `
#ifdef USE_INSTANCING
if ( uPhB.w > 0.5 ) {
#ifdef PHYSIO_MAP
  vec3 phD = physioDispS( ( modelMatrix[ 3 ].xyz - uPhRef ) + instanceMatrix[ 3 ].xyz, false );
#else
  vec3 phD = physioDisp( ( modelMatrix[ 3 ].xyz - uPhRef ) + instanceMatrix[ 3 ].xyz, false );
#endif
  mvPosition.xyz += mat3( viewMatrix ) * phD;
  gl_Position = projectionMatrix * mvPosition;
}
#endif
`;

/** Fragment declarations (glass: torn coaptation webs, see PHYSIO_FRAG_GLASS). */
export const PHYSIO_FRAG_PARS = /* glsl */ `
uniform vec4 uPhB;
`;

/**
 * Glass, at the start of the fragment shader. The three cusps of a closed semilunar valve meet (and
 * are meshed as one sheet) along the coaptation lines; opening them is a tear no continuous vertex
 * displacement can make, so the tips and the webs across the orifice are stretched instead. Fragments
 * of triangles stretched more than 3× (area > 9× the rest area: rest position vTsRel vs drawn
 * vViewPosition) are dropped — the orifice opens. Never happens without the opening (uPhB.z = 0).
 */
export const PHYSIO_FRAG_GLASS = /* glsl */ `
#if defined( TISSUE_GLASS ) && defined( PHYSIO )
if ( uPhB.z > 0.0 ) {
  float phA = length( cross( dFdx( vViewPosition ), dFdy( vViewPosition ) ) );
  float phR = length( cross( dFdx( vTsRel ), dFdy( vTsRel ) ) );
  if ( phA > 9.0 * phR ) discard;
}
#endif
`;
