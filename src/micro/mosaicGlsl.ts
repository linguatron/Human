/**
 * Cell mosaics: prototypes whose instances share their borders (ProtoDef.mosaic). The geometry is a
 * polar grid (geometries.ts polar): every vertex knows its direction from the cell's axis and its place
 * `s` along the way out — 0 the centre, 1 the common border, above 1 a skirt that dives under the
 * neighbour. The vertex shader finds the border from the planes to the neighbours (attributes aNb*,
 * MicroSystem.linkMosaic) and `mcShape( d, s )` of the look puts the surface there: a gapless sheet
 * of irregular polygons, each with its own relief, whatever the neighbours are.
 */

/** Declarations: distance from the axis to the common border along a direction. */
export const MOSAIC_VERT_PARS = /* glsl */ `
attribute vec4 aNb0;
attribute vec4 aNb1;
attribute vec4 aNb2;
attribute vec4 aNb3;
attribute vec3 aBend;
uniform vec2 uMcCap;
// x: exactly to the border (the neighbour computes the same line), y: with rounded corners,
// z: exactly, without the limit uMcCap that ends the cell where there is no neighbour
vec3 mcWall( vec2 d ) {
  vec4 a = max( vec4( dot( aNb0.xy, d ), dot( aNb0.zw, d ), dot( aNb1.xy, d ), dot( aNb1.zw, d ) ), 0.0 );
  vec4 b = max( vec4( dot( aNb2.xy, d ), dot( aNb2.zw, d ), dot( aNb3.xy, d ), dot( aNb3.zw, d ) ), 0.0 );
  float C = length( d / uMcCap );
  vec4 m = max( a, b );
  float near_ = max( max( m.x, m.y ), max( m.z, m.w ) );
  float k = 1.0 / max( near_, C );
  // (relative to the exact value: no overflow of the 8th powers)
  a *= k; b *= k; a *= a; a *= a; b *= b; b *= b;
  float c8 = C * k; c8 *= c8; c8 *= c8; c8 *= c8;
  float soft = pow( dot( a, a ) + dot( b, b ) + c8, 0.125 ) / k;
  return vec3( k, 1.0 / soft, 1.0 / max( near_, 1e-3 ) );
}
/** Height of the curved wall under a point of the cell: without it the crests of cells on a curved wall missed each other. */
// the neighbour whose border is met first along a direction
vec2 mcFirst( vec2 d ) {
  vec2 m[ 8 ] = vec2[ 8 ]( aNb0.xy, aNb0.zw, aNb1.xy, aNb1.zw, aNb2.xy, aNb2.zw, aNb3.xy, aNb3.zw );
  vec2 r = vec2( 0.0 );
  float b = 0.0;
  for ( int i = 0; i < 8; i ++ ) { float v = dot( m[ i ], d ); if ( v > b ) { b = v; r = m[ i ]; } }
  return r;
}
// A vertex close to a corner of the cell moves onto it, in all the cells that meet there: with corners
// cut off at random between two vertices the crests ended in spikes and gaps.
vec2 mcSnap( vec2 d ) {
  const vec2 t = vec2( 0.9934, 0.1149 );   // cos, sin of 6.6°
  vec2 k = mcFirst( vec2( d.x * t.x + d.y * t.y, d.y * t.x - d.x * t.y ) ) - mcFirst( vec2( d.x * t.x - d.y * t.y, d.y * t.x + d.x * t.y ) );
  float l = dot( k, k );
  if ( l < 1e-6 ) return d;
  vec2 p = vec2( - k.y, k.x ) * inversesqrt( l );
  float c = dot( p, d );
  return abs( c ) > t.x ? p * sign( c ) : d;
}
float mcCurve( vec3 p ) {
  float l2 = dot( p.xz, p.xz );
  return ( aBend.x * p.x * p.x + aBend.y * p.x * p.z + aBend.z * p.z * p.z ) * min( 1.0, 0.72 / max( l2, 1e-6 ) );
}
/** 0…1 over the skirt outside the border. */
#define mcSkirt( s ) ( max( s - 1.0, 0.0 ) * ${(1 / 0.12).toFixed(4)} )
`;

/**
 * Vertex main: position and normal of the look's surface by central differences. \`after\`: what bends
 * the finished surface (mcPos, objectNormal); the patterns stay glued to the undeformed vMcP.
 */
export const MOSAIC_VERT = (S: number, after = '') => /* glsl */ `
  {
    vec2 d = mcSnap( normalize( normal.xz ) ), e = vec2( - d.y, d.x );
    float s = normal.y * ${S.toFixed(3)};
    const float E = 0.02;
    vec3 p0 = mcShape( d, s ), n;
    if ( s < 0.02 ) n = vec3( 0.0, 1.0, 0.0 );
    // (at the border from the inside only: the skirt is hidden under the neighbour)
    else n = cross( mcShape( normalize( d + e * E ), s ) - mcShape( normalize( d - e * E ), s ), mcShape( d, s > 1.0 ? s + E : min( s + E, 1.0 ) ) - mcShape( d, max( s - E, 0.0 ) ) );
    objectNormal = normalize( n );
    objectNormal = normalize( vec3( objectNormal.x - objectNormal.y * ( 2.0 * aBend.x * p0.x + aBend.y * p0.z ), objectNormal.y, objectNormal.z - objectNormal.y * ( aBend.y * p0.x + 2.0 * aBend.z * p0.z ) ) );
    mcPos = p0 + vec3( 0.0, mcCurve( p0 ), 0.0 );
    vMcP = p0;
    vMcC = vec4( s, d, mcWall( d ).x );
    ${after}
  }
`;

/** Surface of each look: local position for direction d and place s (units of size). */
export const MOSAIC_SHAPE: Record<string, string> = {
  // a finger with a rounded tip, a little flattened, on its own share of the floor (the floor is at
  // y = 0.1; geometries.ts villi for the places s)
  villi: /* glsl */ `
vec3 mcShape( vec2 d, float s ) {
  vec3 w = mcWall( d );
  float H = 0.62 + 0.36 * aSeed.z, a = aSeed.x * 6.2832, q = s / 0.74;
  float c = dot( d, vec2( cos( a ), sin( a ) ) );
  float R0 = ( 0.076 + 0.02 * aSeed.y ) * ( 1.0 + 0.3 * ( c * c - 0.5 ) );
  float R, y, y1 = H - 0.15;
  float foot = min( R0 * 1.12 + 0.045, w.x * 0.9 );
  if ( q < 0.36 ) {
    float ph = q / 0.36 * 1.5708;
    R = R0 * sin( ph ); y = y1 + 0.15 * cos( ph );
  } else if ( q < 1.0 ) {
    float t = ( q - 0.36 ) / 0.64, k = max( t - 0.72, 0.0 ) / 0.28;
    y = y1 * ( 1.0 - t );
    // belly, waist, creases across the finger; a hollow rounding out into the floor
    float v = y * 9.0 + aSeed.z * 6.28;
    R = R0 * ( 1.0 + 0.12 * t * t + smoothstep( 0.0, 0.2, t ) * ( 0.07 * sin( v ) + 0.035 * sin( v * 2.7 + aSeed.x * 9.0 + 1.2 * c ) ) );
    R = mix( R, foot, k * k );
    y = max( y, 0.0 );
  } else {
    float u = min( ( s - 0.74 ) / 0.26, 1.0 );
    R = mix( foot, w.x, u ) + 0.1 * mcSkirt( s ) * w.x;
    y = - 0.12 * mcSkirt( s );
  }
  return vec3( d.x * R, 0.1 + y, d.y * R );
}
`,
  // horny scale: a thin plate larger than its share, tipped so that it lies over some neighbours and
  // under the others, with a ragged, slightly curled edge
  skin_cells: /* glsl */ `
vec3 mcShape( vec2 d, float s ) {
  float a = atan( d.y, d.x ), t = min( s, 1.0 ), o = mcSkirt( s );
  float rag = 0.05 * sin( a * 3.0 + aSeed.x * 40.0 ) + 0.035 * sin( a * 7.0 + aSeed.y * 40.0 ) + 0.02 * sin( a * 13.0 + aSeed.z * 40.0 );
  float R = min( mcWall( d ).y * ( 1.2 + rag ), 0.72 ) * t;
  vec2 tip = ( aSeed.xy - 0.5 ) * 0.24;
  float t2 = t * t;
  float h = 0.075 + 0.06 * aSeed.z + dot( tip, d ) * R + 0.05 * t2 * t2 * sin( a * 2.0 + aSeed.z * 17.0 ) + 0.02 * t2;
  return vec3( d.x * R, h - 0.045 * o, d.y * R );
}
`,
  epithelium: /* glsl */ `
vec3 mcShape( vec2 d, float s ) {
  float t = min( s, 1.0 ), o = mcSkirt( s ), t2 = t * t;
  float R = mcWall( d ).x * ( t + 0.1 * o );
  vec2 q = d * R - ( aSeed.xy - 0.5 ) * 0.16;
  float h = 0.06 + ( 0.07 + 0.1 * aSeed.z ) * ( 1.0 - t2 * t2 ) + 0.06 * exp( - dot( q, q ) * 26.0 );
  return vec3( d.x * R, h - 0.12 * o, d.y * R );
}
`,
  // spindles lying along the flow, a long low nucleus under the membrane
  endothelium: /* glsl */ `
vec3 mcShape( vec2 d, float s ) {
  float t = min( s, 1.0 ), o = mcSkirt( s );
  float R = mcWall( d ).x * ( t + 0.16 * o );
  vec2 q = d * R - ( aSeed.xy - 0.5 ) * vec2( 0.16, 0.03 );
  float h = 0.02 + 0.04 * ( 1.0 - t * t * t ) + ( 0.05 + 0.03 * aSeed.z ) * exp( - q.x * q.x * 26.0 - q.y * q.y * 150.0 );
  return vec3( d.x * R, h - 0.05 * o, d.y * R );
}
`,
  hepatocytes: /* glsl */ `
vec3 mcShape( vec2 d, float s ) {
  float t = min( s, 1.0 ), o = mcSkirt( s ), t2 = t * t;
  float R = mcWall( d ).x * ( t + 0.08 * o );
  float h = 0.1 + ( 0.16 + 0.06 * aSeed.z ) * sqrt( max( 1.0 - 0.94 * t2 * t2 * t2, 0.0 ) );
  return vec3( d.x * R, h - 0.14 * o, d.y * R );
}
`,
  // a drop of fat in a thin membrane: as high as it is wide
  adipocytes: /* glsl */ `
vec3 mcShape( vec2 d, float s ) {
  float t = min( s, 1.0 ), o = mcSkirt( s );
  vec3 w = mcWall( d );
  float R = mix( w.y, w.x, t * t * t * t ) * ( t + 0.06 * o );
  float h = 0.02 + 0.62 * ( sqrt( max( 1.0 - 0.95 * t * t, 0.0 ) ) - 0.2236 ) + 0.1 * ( 1.0 - t * t ) * ( aSeed.z - 0.5 );
  return vec3( d.x * R, h - 0.1 * o, d.y * R );
}
`,
  // cushion of surface cells around the mouth of a pit
  gastric_pits: /* glsl */ `
vec3 mcShape( vec2 d, float s ) {
  float o = mcSkirt( s ), a = atan( d.y, d.x );
  float rp = ( 0.13 + 0.06 * aSeed.y ) * ( 1.0 + 0.32 * aSeed.x * cos( 2.0 * a + aSeed.z * 6.28 ) );
  float t = min( s / 0.42, 1.0 ), u = clamp( ( s - 0.42 ) / 0.58, 0.0, 1.0 );
  float W = mcWall( d ).x, R = s < 0.42 ? rp * sqrt( t ) : mix( rp, W, u ) + 0.08 * o * W;
  float h = s < 0.42 ? 0.3 - 0.28 * pow( 1.0 - t, 1.3 ) : 0.3 + 0.085 * sin( 3.1416 * pow( u, 0.62 ) ) - 0.1 * u * u * u;
  return vec3( d.x * R, h - 0.12 * o, d.y * R );
}
`,
  crypts: /* glsl */ `
vec3 mcShape( vec2 d, float s ) {
  float o = mcSkirt( s ), a = atan( d.y, d.x );
  float rp = ( 0.105 + 0.03 * aSeed.y ) * ( 1.0 + 0.16 * aSeed.x * cos( 2.0 * a + aSeed.z * 6.28 ) );
  float t = min( s / 0.42, 1.0 ), u = clamp( ( s - 0.42 ) / 0.58, 0.0, 1.0 );
  float W = mcWall( d ).x, R = s < 0.42 ? rp * sqrt( t ) : mix( rp, W, u ) + 0.08 * o * W;
  float h = s < 0.42 ? 0.27 - 0.25 * pow( 1.0 - t, 1.3 ) : 0.27 + 0.05 * sin( 3.1416 * pow( u, 0.55 ) ) - 0.035 * u * u * u;
  return vec3( d.x * R, h - 0.12 * o, d.y * R );
}
`,
  // a polished cut of compact bone: flat, the canal open in the middle
  osteons: /* glsl */ `
vec3 mcShape( vec2 d, float s ) {
  float o = mcSkirt( s ), a = atan( d.y, d.x );
  float rp = ( 0.06 + 0.03 * aSeed.y ) * ( 1.0 + 0.2 * aSeed.x * cos( 2.0 * a + aSeed.z * 6.28 ) );
  float t = min( s / 0.42, 1.0 ), u = clamp( ( s - 0.42 ) / 0.58, 0.0, 1.0 );
  float W = mcWall( d ).x, R = s < 0.42 ? rp * sqrt( t ) : mix( rp, W, u ) + 0.06 * o * W;
  float h = s < 0.42 ? 0.13 - 0.12 * pow( 1.0 - t, 1.6 ) : 0.13 + 0.012 * sin( 3.1416 * sqrt( u ) );
  return vec3( d.x * R, h - 0.08 * o, d.y * R );
}
`,
  // glassy matrix with an oval lacuna; the two daughter cells of the last division lie in it. Each pair
  // sits in a soft mound of its own matrix (a chondron); the mounds run into one another
  chondrocytes: /* glsl */ `
vec3 mcShape( vec2 d, float s ) {
  float o = mcSkirt( s );
  vec2 l = vec2( 0.5, 0.36 ) * ( 0.85 + 0.35 * aSeed.y );
  float rp = 1.0 / length( d / l ), W = mcWall( d ).x;
  rp = min( rp, W * 0.8 );
  float t = min( s / 0.42, 1.0 ), u = clamp( ( s - 0.42 ) / 0.58, 0.0, 1.0 );
  float R = s < 0.42 ? rp * t : mix( rp, W, u ) + 0.2 * o * W;
  vec2 q = d * R;
  // the floor of the lacuna with the two cells in it
  float x = abs( q.x ) - 0.44 * l.x;
  float c = 1.0 - ( x * x * 14.0 + q.y * q.y * 11.0 ) / ( l.y * l.y * 7.0 );
  float h = s < 0.42 ? 0.05 + 0.25 * smoothstep( 0.72, 1.0, t ) + 0.17 * sqrt( max( c, 0.0 ) ) * ( 1.0 - smoothstep( 0.8, 0.96, t ) ) : 0.3 + 0.03 * sin( 3.1416 * min( u * 3.0, 1.0 ) ) - 0.17 * u * u * ( 1.6 - 0.6 * u );
  return vec3( q.x, h - 0.1 * o, q.y );
}
`,
  // long branching cells side by side
  cardiomyocytes: /* glsl */ `
vec3 mcShape( vec2 d, float s ) {
  float t = min( s, 1.0 ), o = mcSkirt( s );
  float R = mcWall( d ).x * ( t + 0.08 * o );
  float h = 0.02 + ( 0.1 + 0.03 * aSeed.z ) * sqrt( max( 1.0 - 0.93 * t * t * t, 0.0 ) );
  return vec3( d.x * R, h - 0.05 * o, d.y * R );
}
`,
};

/** Start of every mosaic fragment look: place in the cell, distance to the border, seeds. */
const FRAG = /* glsl */ `
    float s = vMcC.x, bd = max( 1.0 - s, 0.0 ) * vMcC.w, o = smoothstep( 1.0, 1.08, s );
    vec2 p = vMcP.xz, d = normalize( vMcC.yz + vec2( 1e-6, 0.0 ) );
    vec3 sd = vMcS.xyz * 37.0;
    float r = length( p );
`;

/** Colour, relief and light of each look. */
export const MOSAIC_FRAG: Record<string, string> = {
  skin_cells: /* glsl */ `
  {${FRAG}
    float f1 = mcFine( mcPx, 8.0 ), f2 = mcFine( mcPx, 26.0 ), f3 = mcFine( mcPx, 60.0 );
    float n0 = mcFbm( vec3( p * 3.0, sd.x ) );
    // the dry membrane wrinkles into a net of fine folds
    vec3 c = f1 > 0.0 ? mcCells( p * 9.0 + n0 * 2.0 + sd.xy, 0.0, 1.0 ) : vec3( 0.3, 0.2, 0.5 );
    float fold = ( 1.0 - smoothstep( 0.0, 0.2, c.y ) ) * f1;
    float g = f2 > 0.0 ? mcNoise( vec3( p * 26.0, sd.y ) ) * f2 + 0.5 * mcNoise( vec3( p * 60.0, sd.z ) ) * f3 : 0.4;
    float edge = smoothstep( 0.72, 1.0, s );
    normal = mcRelief( normal, mcPu, fold * 0.012 + g * 0.006 + n0 * 0.05 );
    mcBase = mix( vec3( 0.55, 0.31, 0.21 ), vec3( 0.68, 0.45, 0.32 ), n0 ) * ( 0.82 + 0.3 * g ) * vColor.rgb;
    mcBase = mix( mcBase, vec3( 0.8, 0.6, 0.46 ), 0.5 * edge + 0.2 * fold ) * ( 1.0 - 0.6 * o );
    mcAo = mix( 0.22, 1.0, smoothstep( - 0.02, 0.13, vMcP.y ) );
    roughnessFactor = 0.62 - 0.12 * fold;
    mcSpec = 0.55;
    mcWrap = vec3( 0.36, 0.18, 0.12 );
    mcGlow = vec3( 0.34, 0.13, 0.07 ) * ( 0.3 + 0.7 * edge ) * mcAo;
    mcSheen = vec3( 0.6, 0.42, 0.32 ) * 0.6;
  }
`,

  epithelium: /* glsl */ `
  {${FRAG}
    float f1 = mcFine( mcPx, 24.0 ), f0 = mcFine( mcPx, 7.0 );
    float n0 = mcFbm( vec3( p * 3.2, sd.x ) );
    // microplicae: the surface of a mucosal cell is a fingerprint of low ridges around the nucleus
    float lab = 0.5;
    if ( f1 > 0.0 ) {
      vec2 w = p + 0.34 * ( vec2( mcNoise( vec3( p * 4.0, sd.y ) ), mcNoise( vec3( p * 4.0, sd.z ) ) ) - 0.5 );
      float ph = length( w - ( vMcS.xy - 0.5 ) * 0.3 ) * 142.0 + 3.0 * mcNoise( vec3( p * 9.0, sd.x ) );
      float cut = mcNoise( vec3( p * 17.0, sd.y + 5.0 ) );
      lab = ( 0.5 + 0.5 * sin( ph ) ) * smoothstep( 0.2, 0.42, cut );
    }
    float seam = smoothstep( 0.0, 0.03, bd ), ridge = seam * ( 1.0 - smoothstep( 0.03, 0.075, bd ) );
    vec2 q = p - ( vMcS.xy - 0.5 ) * 0.16;
    float nuc = exp( - dot( q, q ) * 34.0 );
    normal = mcRelief( normal, mcPu, lab * 0.009 * f1 * seam + ridge * 0.012 * f0 + n0 * 0.03 );
    mcBase = mix( vec3( 0.42, 0.12, 0.1 ), vec3( 0.64, 0.26, 0.21 ), 0.35 * n0 + 0.65 * vMcS.z );
    mcBase = mix( mcBase, vec3( 0.36, 0.075, 0.1 ), nuc * 0.55 );
    mcBase *= mix( 1.0, 0.72 + 0.5 * lab, f1 ) * mix( 0.45, 1.0, seam ) * vColor.rgb;
    mcAo = mix( 0.25, 1.0, smoothstep( 0.0, 0.2, bd ) ) * ( 1.0 - 0.7 * o );
    roughnessFactor = mix( 0.4, 0.27, n0 );
    mcSpec = 0.8;
    mcWrap = vec3( 0.34, 0.1, 0.08 );
    mcGlow = vec3( 0.26, 0.05, 0.035 ) * ( 1.0 - 0.5 * nuc ) * mcAo;
    mcSheen = vec3( 0.55, 0.23, 0.19 ) * 0.7 * mcAo;
  }
`,

  endothelium: /* glsl */ `
  {${FRAG}
    float f1 = mcFine( mcPx, 34.0 ), f2 = mcFine( mcPx, 70.0 );
    float n0 = mcFbm( vec3( p * vec2( 3.0, 9.0 ), sd.x ) );
    // fine folds along the flow, pits of the caveolae
    float st = f1 > 0.0 ? mcNoise( vec3( p.x * 5.0, p.y * 46.0, sd.y ) ) : 0.5;
    vec3 c = f2 > 0.0 ? mcCells( p * 60.0 + sd.xy, 0.0, 1.0 ) : vec3( 0.5, 0.2, 0.5 );
    float cav = smoothstep( 0.32, 0.12, c.x ) * step( 0.55, c.z ) * f2;
    float seam = smoothstep( 0.0, 0.014, bd ), ridge = seam * ( 1.0 - smoothstep( 0.014, 0.034, bd ) );
    vec2 q = ( p - ( vMcS.xy - 0.5 ) * vec2( 0.16, 0.03 ) ) * vec2( 5.1, 12.2 );
    float nuc = exp( - dot( q, q ) );
    normal = mcRelief( normal, mcPu, ( st * 0.006 - cav * 0.004 ) * f1 + ridge * 0.008 * mcFine( mcPx, 14.0 ) + n0 * 0.018 );
    mcBase = mix( vec3( 0.36, 0.075, 0.06 ), vec3( 0.56, 0.17, 0.13 ), 0.5 * n0 + 0.5 * vMcS.z );
    mcBase = mix( mcBase, vec3( 0.4, 0.085, 0.085 ), smoothstep( 0.25, 0.7, nuc ) * 0.6 );
    mcBase = mix( mcBase, vec3( 0.7, 0.32, 0.25 ), ridge * 0.6 );
    mcBase *= mix( 1.0, 0.8 + 0.4 * st, f1 ) * mix( 0.36, 1.0, seam ) * ( 1.0 - 0.35 * cav ) * vColor.rgb;
    mcAo = mix( 0.35, 1.0, smoothstep( 0.0, 0.09, bd ) ) * ( 1.0 - 0.6 * o );
    roughnessFactor = mix( 0.36, 0.24, n0 );
    mcSpec = 0.85;
    mcWrap = vec3( 0.32, 0.08, 0.06 );
    mcGlow = vec3( 0.24, 0.035, 0.022 ) * mcAo;
    mcSheen = vec3( 0.55, 0.2, 0.16 ) * 0.7;
  }
`,

  hepatocytes: /* glsl */ `
  {${FRAG}
    float f1 = mcFine( mcPx, 15.0 ), f2 = mcFine( mcPx, 34.0 );
    float n0 = mcFbm( vec3( p * 3.4, sd.x ) );
    // cytoplasm packed with mitochondria and glycogen; pale droplets of fat
    vec3 c = f1 > 0.0 ? mcCells( p * 15.0 + sd.xy, 0.0, 1.0 ) : vec3( 0.4, 0.2, 0.5 );
    float gr = smoothstep( 0.62, 0.1, c.x ) * f1;
    float fine = f2 > 0.0 ? mcNoise( vec3( p * 34.0, sd.y ) ) * f2 : 0.5;
    float drop = step( 0.93, c.z ) * smoothstep( 0.4, 0.25, c.x ) * f1;
    // one round nucleus, in every fourth cell two
    float two = step( 0.74, vMcS.y );
    vec2 q = p - ( vMcS.xz - 0.5 ) * 0.14;
    if ( two > 0.5 ) { float a = vMcS.x * 6.28; vec2 u = vec2( cos( a ), sin( a ) ); q -= u * 0.16 * sign( dot( q, u ) ); }
    float rn = length( q ) / ( 0.17 - 0.03 * two );
    float nuc = 1.0 - smoothstep( 0.92, 1.05, rn ), ring = nuc * smoothstep( 0.72, 0.95, rn );
    float nucl = smoothstep( 0.36, 0.24, length( q - vec2( 0.05, 0.02 ) * ( vMcS.z - 0.3 ) ) / 0.17 ) * nuc;
    float seam = smoothstep( 0.0, 0.03, bd );
    normal = mcRelief( normal, mcPu, ( gr * 0.012 + fine * 0.006 ) * ( 1.0 - nuc ) + nuc * sqrt( max( 1.0 - rn * rn, 0.0 ) ) * 0.05 + drop * 0.01 + n0 * 0.03 );
    mcBase = mix( vec3( 0.27, 0.06, 0.03 ), vec3( 0.46, 0.15, 0.08 ), 0.55 * n0 + 0.25 * gr + 0.3 * vMcS.z - 0.05 ) * ( 0.8 + 0.4 * fine );
    mcBase = mix( mcBase, vec3( 0.72, 0.48, 0.25 ), drop * 0.8 );
    mcBase = mix( mcBase, vec3( 0.25, 0.05, 0.06 ) * ( 0.85 + 0.35 * ring + 0.4 * fine ), nuc * 0.72 );
    mcBase = mix( mcBase, vec3( 0.13, 0.014, 0.022 ), nucl * 0.7 );
    // bile canaliculi run in the seams between the cells
    float bile = ( 1.0 - smoothstep( 0.004, 0.02, bd ) ) * mcFine( mcPx, 14.0 );
    mcBase = mix( mcBase * mix( 0.45, 1.0, seam ), vec3( 0.2, 0.14, 0.025 ), bile * 0.7 ) * vColor.rgb;
    mcAo = mix( 0.2, 1.0, smoothstep( 0.0, 0.16, bd ) ) * ( 1.0 - 0.6 * o );
    roughnessFactor = mix( 0.46, 0.3, nuc );
    mcSpec = 0.75;
    mcWrap = vec3( 0.3, 0.08, 0.05 );
    mcGlow = vec3( 0.22, 0.045, 0.018 ) * mcAo + vec3( 0.06, 0.045, 0.006 ) * bile;
    mcSheen = vec3( 0.5, 0.17, 0.09 ) * 0.6 * mcAo;
  }
`,

  adipocytes: /* glsl */ `
  {${FRAG}
    float n0 = mcFbm( vec3( p * 2.4, sd.x ) );
    float f1 = mcFine( mcPx, 20.0 );
    float top = smoothstep( 0.02, 0.45, vMcP.y );
    // the flat nucleus pressed against the membrane
    float a = vMcS.y * 6.2832; vec2 u = vec2( cos( a ), sin( a ) );
    vec2 q = p - u * 0.62 * vMcC.w; q = vec2( dot( q, u ), dot( q, vec2( - u.y, u.x ) ) );
    float nuc = smoothstep( 1.0, 0.8, length( q / vec2( 0.045, 0.1 ) ) );
    // reticular fibres of the membrane, a capillary in the groove of every other cell
    float fib = f1 > 0.0 ? 1.0 - smoothstep( 0.0, 0.14, abs( mcNoise( vec3( p * 7.0, sd.z ) + 1.5 * n0 ) - 0.5 ) ) : 0.0;
    float along = mcNoise( vec3( d * 3.0, sd.y ) );
    float cap = smoothstep( 0.075, 0.045, bd + 0.03 * along ) * step( 0.45, vMcS.x );
    normal = mcRelief( normal, mcPu, fib * 0.003 * f1 + nuc * 0.02 + n0 * 0.03 + cap * 0.015 );
    mcBase = mix( vec3( 0.6, 0.29, 0.055 ), vec3( 0.8, 0.5, 0.15 ), n0 * 0.6 + 0.4 * vMcS.z );
    mcBase = mix( mcBase, vec3( 0.86, 0.64, 0.32 ), 0.22 * fib * f1 );
    mcBase = mix( mcBase, vec3( 0.5, 0.2, 0.1 ), nuc * 0.55 );
    mcBase = mix( mcBase, vec3( 0.42, 0.022, 0.018 ), cap * 0.85 ) * vColor.rgb;
    mcAo = mix( 0.2, 1.0, top ) * ( 1.0 - 0.5 * o );
    roughnessFactor = 0.2 + 0.12 * n0;
    mcSpec = 0.8;
    mcWrap = vec3( 0.55, 0.36, 0.12 );
    // the drop of fat carries the light through the whole cell
    mcGlow = vec3( 0.52, 0.25, 0.045 ) * mix( 0.35, 1.0, top ) * ( 1.0 - 0.7 * max( cap, nuc ) );
    mcSheen = vec3( 0.75, 0.5, 0.22 ) * 0.8;
    mcRimP = 2.8;
  }
`,

  gastric_pits: /* glsl */ `
  {${FRAG}
    float n0 = mcFbm( vec3( p * 3.0, sd.x ) ), f1 = mcFine( mcPx, 7.5 ), f2 = mcFine( mcPx, 28.0 );
    // surface mucous cells: domed tops swollen with mucus
    vec3 c = mcCells( p * 7.5 + sd.xy, 0.0, 0.9 );
    float seam = smoothstep( 0.0, 0.16, c.y ), dome = 1.0 - c.x * c.x;
    float gran = f2 > 0.0 ? mcNoise( vec3( p * 30.0, sd.y ) ) * f2 : 0.5;
    float in_ = 1.0 - smoothstep( 0.3, 0.46, s ), depth = smoothstep( 0.02, 0.3, vMcP.y );
    normal = mcRelief( normal, mcPu, ( ( dome * 0.024 + seam * 0.012 ) * f1 + gran * 0.0025 ) * ( 1.0 - 0.6 * in_ ) + n0 * 0.02 );
    vec3 cell = mix( vec3( 0.47, 0.11, 0.075 ), vec3( 0.66, 0.24, 0.17 ), 0.5 * n0 + 0.5 * c.z );
    mcBase = cell * mix( 1.0, 0.58 + 0.42 * seam, f1 ) * ( 0.86 + 0.28 * gran );
    mcBase = mix( vec3( 0.2, 0.018, 0.016 ), mcBase, mix( 1.0, depth, in_ ) ) * vColor.rgb;
    float groove = smoothstep( 0.0, 0.14, bd );
    mcAo = mix( 0.42, 1.0, groove ) * mix( 0.06, 1.0, depth * depth ) * ( 1.0 - 0.6 * o );
    roughnessFactor = mix( 0.34, 0.16, n0 );
    mcSpec = mix( 1.0, 0.3, in_ );
    mcWrap = vec3( 0.34, 0.09, 0.06 );
    mcGlow = vec3( 0.3, 0.055, 0.03 ) * mcAo;
    mcSheen = vec3( 0.6, 0.24, 0.17 ) * 0.7 * mcAo;
  }
`,

  crypts: /* glsl */ `
  {${FRAG}
    float n0 = mcFbm( vec3( p * 3.0, sd.x ) ), f1 = mcFine( mcPx, 8.0 ), f2 = mcFine( mcPx, 40.0 );
    vec3 c = mcCells( p * 8.0 + sd.xy, 0.0, 0.9 );
    float seam = smoothstep( 0.0, 0.14, c.y );
    // every fourth cell is a goblet cell: pale, swollen, its mucus welling out of the pore
    float gob = step( 0.76, c.z ), pore = gob * smoothstep( 0.24, 0.15, c.x ), plug = gob * smoothstep( 0.15, 0.06, c.x );
    float mv = f2 > 0.0 ? mcNoise( vec3( p * 44.0, sd.y ) ) * f2 : 0.5;
    float in_ = 1.0 - smoothstep( 0.3, 0.46, s ), depth = smoothstep( 0.02, 0.27, vMcP.y );
    normal = mcRelief( normal, mcPu, ( seam * 0.011 + gob * ( 1.0 - c.x * c.x ) * 0.02 - pore * 0.015 + plug * 0.012 ) * f1 * ( 1.0 - 0.6 * in_ ) + mv * 0.0018 + n0 * 0.018 );
    vec3 cell = mix( vec3( 0.5, 0.18, 0.125 ), vec3( 0.68, 0.33, 0.24 ), 0.55 * n0 + 0.45 * fract( c.z * 7.3 ) );
    cell = mix( cell, vec3( 0.78, 0.53, 0.38 ), gob * f1 * 0.85 );
    cell = mix( cell, vec3( 0.36, 0.12, 0.09 ), ( pore - plug ) * f1 * 0.8 );
    mcBase = cell * mix( 1.0, 0.62 + 0.38 * seam, f1 ) * ( 0.88 + 0.24 * mv );
    mcBase = mix( vec3( 0.2, 0.025, 0.018 ), mcBase, mix( 1.0, depth, in_ ) ) * vColor.rgb;
    float groove = smoothstep( 0.0, 0.1, bd );
    mcAo = mix( 0.6, 1.0, groove ) * mix( 0.05, 1.0, depth * depth ) * ( 1.0 - 0.6 * o );
    roughnessFactor = mix( 0.36, 0.2, n0 );
    mcSpec = mix( 0.95, 0.3, in_ );
    mcWrap = vec3( 0.36, 0.13, 0.09 );
    mcGlow = vec3( 0.3, 0.075, 0.042 ) * mcAo;
    mcSheen = vec3( 0.62, 0.31, 0.23 ) * 0.7 * mcAo;
  }
`,

  osteons: /* glsl */ `
  {${FRAG}
    float n0 = mcFbm( vec3( p * 3.0, sd.x ) ), a = atan( p.y, p.x );
    // the cement line: round, cut off where a younger osteon has replaced the bone
    float rim = 0.4 + 0.07 * vMcS.x + 0.035 * mcNoise( vec3( d * 1.6, sd.y ) );
    float out_ = smoothstep( rim, rim + 0.006, r );
    // lamellae: around the canal, outside the cement line remnants of older osteons
    float ring = r / rim;
    float la = vMcS.z * 3.14;
    float x = mix( ring * 11.0 + 0.25 * mcNoise( vec3( d * 3.0, ring * 6.0 + sd.y ) ), dot( p, vec2( cos( la ), sin( la ) ) ) * 22.0 + n0, out_ );
    float fl = mcFine( mcPx, 22.0 ), lam = 0.5 + 0.5 * sin( x * 6.2832 );
    lam = mix( 0.5, lam, fl );
    // osteocytes in their lacunae between the lamellae, with canaliculi running out
    float k = floor( x + 0.25 ), m = max( 3.0, floor( k * 2.2 ) );
    float aa = ( a / 6.2832 + 0.5 ) * m + mcHash( vec2( k, sd.x ) ) * 5.0, id = mcHash( vec2( mod( floor( aa ), m ), k + sd.z ) );
    vec2 lq = vec2( ( fract( aa ) - 0.5 ) / m * 6.2832 * r, ( fract( x + 0.25 ) - 0.5 ) / 22.0 );
    float inR = step( 1.5, k ) * step( 0.42, id ) * ( 1.0 - out_ );
    float lac = inR * ( 1.0 - smoothstep( 0.75, 1.1, length( lq / vec2( 0.026, 0.0095 ) ) ) );
    float fc = mcFine( mcPx, 60.0 );
    float can = fc > 0.0 ? smoothstep( 0.66, 0.8, mcNoise( vec3( a * 46.0 / 6.2832 * 4.0, ring * 7.0, sd.y ) ) ) * inR * ( 1.0 - smoothstep( 1.0, 3.0, length( lq / vec2( 0.03, 0.02 ) ) ) ) * fc : 0.0;
    float cement = ( 1.0 - smoothstep( 0.0, 0.012, abs( r - rim ) ) ) * mcFine( mcPx, 16.0 );
    float in_ = 1.0 - smoothstep( 0.34, 0.44, s ), depth = smoothstep( 0.0, 0.13, vMcP.y );
    float seam = smoothstep( 0.0, 0.012, bd );
    normal = mcRelief( normal, mcPu, ( lam * 0.0032 - lac * 0.012 - can * 0.003 - cement * 0.004 ) + n0 * 0.012 );
    mcBase = mix( vec3( 0.47, 0.32, 0.17 ), vec3( 0.74, 0.6, 0.41 ), 0.55 * lam + 0.35 * n0 + 0.1 * vMcS.y );
    mcBase = mix( mcBase, mcBase * vec3( 0.86, 0.8, 0.74 ), out_ );
    mcBase *= ( 1.0 - 0.4 * can ) * ( 1.0 - 0.45 * cement ) * mix( 0.8, 1.0, seam );
    mcBase = mix( mcBase, vec3( 0.16, 0.05, 0.03 ), lac * 0.92 );
    // the vessel in the canal
    mcBase = mix( mcBase, vec3( 0.34, 0.02, 0.016 ), in_ * ( 1.0 - depth ) ) * vColor.rgb;
    mcAo = mix( 0.3, 1.0, mix( 1.0, depth, in_ ) ) * ( 1.0 - 0.5 * o ) * ( 1.0 - 0.5 * lac );
    roughnessFactor = mix( 0.6, 0.42, lam ) - 0.2 * in_;
    mcSpec = 0.7;
    mcWrap = vec3( 0.3, 0.2, 0.13 );
    mcGlow = vec3( 0.26, 0.15, 0.07 ) * mcAo * ( 1.0 - 0.8 * lac );
    mcSheen = vec3( 0.55, 0.42, 0.28 ) * 0.4;
  }
`,

  chondrocytes: /* glsl */ `
  {${FRAG}
    float n0 = mcFbm( vec3( p * 2.2, sd.x ) ), f1 = mcFine( mcPx, 16.0 );
    vec2 l = vec2( 0.5, 0.36 ) * ( 0.85 + 0.35 * vMcS.y );
    float in_ = 1.0 - smoothstep( 0.37, 0.42, s );
    vec2 q = p; q.x = abs( q.x ) - 0.44 * l.x;
    float cell = in_ * ( 1.0 - smoothstep( 0.62, 0.8, ( q.x * q.x * 14.0 + q.y * q.y * 11.0 ) / ( l.y * l.y * 7.0 ) ) );
    float gr = f1 > 0.0 ? mcNoise( vec3( p * 17.0, sd.y ) ) * f1 : 0.5;
    float rn = length( q - vec2( 0.02, ( vMcS.z - 0.5 ) * 0.08 ) ) / 0.085, nuc = cell * ( 1.0 - smoothstep( 0.85, 1.05, rn ) );
    // territorial matrix: denser and darker around the lacuna, fading into the clear one
    float ter = smoothstep( 0.95, 0.42, s ) * ( 1.0 - in_ );
    float fib = mcFine( mcPx, 30.0 ) * mcNoise( vec3( p * 34.0, sd.z ) );
    normal = mcRelief( normal, mcPu, gr * 0.01 * cell + nuc * 0.03 * sqrt( max( 1.0 - rn * rn, 0.0 ) ) + fib * 0.002 * ( 1.0 - cell ) + n0 * 0.03 * smoothstep( 0.0, 0.3, bd ) );
    n0 = mix( 0.5, n0, smoothstep( 0.0, 0.3, bd ) );
    vec3 matrix = mix( vec3( 0.2, 0.34, 0.41 ), vec3( 0.31, 0.46, 0.5 ), n0 );
    matrix = mix( matrix, vec3( 0.21, 0.2, 0.4 ), ter * 0.85 );
    matrix = mix( matrix, vec3( 0.42, 0.5, 0.52 ), 0.35 * fib * ( 1.0 - ter ) );
    vec3 cyt = mix( vec3( 0.46, 0.24, 0.27 ), vec3( 0.62, 0.38, 0.38 ), gr );
    mcBase = mix( matrix, vec3( 0.1, 0.1, 0.17 ), in_ * ( 1.0 - cell ) * 0.8 );
    mcBase = mix( mcBase, cyt, cell );
    mcBase = mix( mcBase, vec3( 0.24, 0.09, 0.2 ), nuc * 0.85 ) * vColor.rgb;
    mcAo = mix( mix( 0.62, 1.0, smoothstep( 0.0, 0.32, bd ) ), mix( 0.3, 0.9, cell ), in_ );
    roughnessFactor = mix( 0.2, 0.4, cell );
    mcSpec = 0.8;
    mcWrap = vec3( 0.34, 0.34, 0.36 );
    mcGlow = mix( vec3( 0.1, 0.16, 0.19 ), vec3( 0.22, 0.09, 0.09 ), cell ) * mcAo;
    mcSheen = vec3( 0.4, 0.52, 0.58 ) * 0.7;
  }
`,

  cardiomyocytes: /* glsl */ `
  {${FRAG}
    float n0 = mcFbm( vec3( p * vec2( 4.0, 12.0 ), sd.x ) );
    // sarcomeres of 2 µm, in register across the myofibrils of a cell
    float fs = mcFine( mcPx, 50.0 ), ff = mcFine( mcPx, 60.0 );
    float shift = 0.35 * mcNoise( vec3( p * vec2( 3.0, 24.0 ), sd.y ) );
    float z = 0.5 + 0.5 * cos( ( p.x * 50.0 + shift ) * 6.2832 );
    float band = mix( 0.5, smoothstep( 0.25, 0.8, z ), fs );
    float fibr = mix( 0.5, mcNoise( vec3( p.x * 3.0, p.y * 64.0, sd.z ) ), ff );
    // broad faint bands where the sarcomeres are too small to be seen
    vec2 q = ( p - vec2( ( vMcS.x - 0.5 ) * 0.2, 0.0 ) ) / vec2( 0.075, 0.026 );
    float nuc = 1.0 - smoothstep( 0.8, 1.1, length( q ) );
    float pole = exp( - q.y * q.y * 1.4 ) * smoothstep( 4.5, 1.0, abs( q.x ) ) * ( 1.0 - nuc );
    // intercalated discs: the end borders, stepped, dense with junctions
    float endw = smoothstep( 0.9, 0.985, abs( d.x ) );
    float stepd = bd + 0.02 * floor( mcNoise( vec3( p.y * 40.0, sd.x, 0.0 ) ) * 3.0 );
    float disc = endw * ( 1.0 - smoothstep( 0.02, 0.034, stepd ) );
    float seam = smoothstep( 0.0, 0.016, bd );
    normal = mcRelief( normal, mcPu, ( band * 0.0022 * fs + fibr * 0.004 * ff ) * ( 1.0 - nuc ) + nuc * 0.01 + disc * 0.006 + n0 * 0.02 );
    mcBase = mix( vec3( 0.25, 0.03, 0.022 ), vec3( 0.47, 0.1, 0.07 ), 0.45 * n0 + 0.3 * band + 0.25 * vMcS.z ) * ( 0.72 + 0.56 * fibr );
    mcBase = mix( mcBase, vec3( 0.5, 0.2, 0.1 ), pole * 0.35 );
    mcBase = mix( mcBase, vec3( 0.3, 0.07, 0.085 ), nuc * 0.7 );
    mcBase = mix( mcBase, vec3( 0.7, 0.3, 0.22 ), disc * 0.75 ) * mix( 0.35, 1.0, max( seam, disc ) ) * vColor.rgb;
    mcAo = mix( 0.16, 1.0, smoothstep( 0.0, 0.11, bd + 0.1 * endw * step( bd, 0.1 ) ) ) * ( 1.0 - 0.6 * o );
    roughnessFactor = mix( 0.42, 0.28, n0 );
    mcSpec = 0.8;
    mcWrap = vec3( 0.28, 0.05, 0.04 );
    mcGlow = vec3( 0.22, 0.028, 0.017 ) * mcAo;
    mcSheen = vec3( 0.5, 0.13, 0.09 ) * 0.7 * mcAo;
  }
`,
};
