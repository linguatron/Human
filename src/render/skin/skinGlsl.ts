/**
 * GLSL of the textured scan skin (render/skin/scanSkin.ts): the parts of the tissue shader
 * (render/tissueShader.ts patchTissueShader, variant 'skin') that differ from a chunk layer.
 *
 * The skin has no per-vertex tissue parameters (define TS_NO_AMAT: no aMat attribute) — its material is
 * set per fragment (define TS_SKIN) from the scan's maps:
 *  - albedo: map (sRGB colour texture), no vertex colours;
 *  - roughness: roughnessMap (ORM, green channel), a little lower where wet (as the chunk layers);
 *  - wetness → clearcoat, relief amplitude (procedural pores and furrows, with the albedo modulation):
 *    by SURFACE CLASS. The classes come from a mask texture in the same UV layout (define TS_SKIN_MASK,
 *    sampler uTsSkinMask: r = skin, g = lips, b = eye, matte = 1 − r − g − b: hair, briefs, nails,
 *    brows; a = hair and brows). Without a mask everything is skin. Matte surfaces get no pores, no albedo
 *    modulation and no clearcoat. Per-class values: uTsSkinWet / uTsSkinBump (x skin, y lips, z eye, w matte);
 *  - the living surface over the maps and its light response: SKIN_FRAG_SURFACE, tsSkinDirect.
 * Lights, light sets, relief bands, X-ray, cavity, physio and the per-vertex logarithmic depth are the
 * tissue shader's own.
 */

/** Surface classes of the mask (channel order of uTsSkinWet / uTsSkinBump). */
export const SKIN_CLASSES = ['skin', 'lips', 'eye', 'matte'] as const;

/**
 * Per-class tissue values: wetness (clearcoat film, see TISSUE_FRAG_MATERIAL) and relief amplitude
 * (× uTsBump). Skin as the chunk skin of the scan mode (anatomy/tissues.ts 'skin': wet 0.08; bump as
 * app/scanSpace.ts SCAN_TISSUE_OVERRIDES.skin, 0.15 — the scan's own normal map carries the skin's shape,
 * the procedural relief adds only faint pores: at the atlas' 0.35 its furrow network covered the face with
 * a wavy "worm" pattern at close range); lips a little wetter with a finer relief; the painted eye glossy
 * and smooth; hair / briefs / nails matte and smooth.
 */
export const SKIN_CLASS_WET: readonly [number, number, number, number] = [0.08, 0.3, 0.6, 0];
export const SKIN_CLASS_BUMP: readonly [number, number, number, number] = [0.15, 0.1, 0, 0];
/** Roughness without a roughness map (the texture-less path), and the skin class's floor: 0.62 (v3; was the chunk
 * skin's 0.55) - at 0.55 the cheeks and the forehead carried a broad, plastic-looking highlight in the studio light. */
export const SKIN_ROUGH = 0.62;

/** Fragment declarations (after <common>). */
export const SKIN_FRAG_PARS = /* glsl */ `
#ifdef TS_SKIN
uniform vec4 uTsSkinWet;
uniform vec4 uTsSkinBump;
uniform float uTsSkinRough;
uniform sampler2D uTsHairDir;
#if defined( TS_SKIN_MASK ) && defined( USE_MAP )
uniform sampler2D uTsSkinMask;
#endif

// per-fragment surface classes and the state of the light response (SKIN_FRAG_SURFACE)
vec4 tsClsW = vec4( 1.0, 0.0, 0.0, 0.0 );
float tsFur = 0.0;                  // hair and brows
vec3 tsSkinN = vec3( 0.0, 0.0, 1.0 ); // the skin's broad shape (view space): what the scattered light sees
float tsSss = 0.0;                  // share of the subsurface response
vec3 tsThin = vec3( 0.0 );          // light through thin parts (ears, wings of the nose)
vec3 tsHairT = vec3( 0.0, 1.0, 0.0 ); // strand direction (view space)
float tsHairS = 0.0;                // hair share of the fragment, strand noise in tsHairJ
float tsHairJ = 0.0;
float tsHairK = 1.0;                // root to tip along tsHairT: 1, against it: -1, across the comb: 0
float tsDull = 0.0;                // no gloss and no down: the skin under the edge of the hair
vec3 tsHairC = vec3( 0.0 );

float tsBlob( vec3 p, vec3 c, vec3 s ) { vec3 d = ( p - c ) / s; return exp( - dot( d, d ) ); }

/**
 * Round pores: a scatter of small balls in space (one per cube of side s, m), each a pit where the surface cuts
 * it - no projection, so a pore is round on any slope. Returns (depth 0..1, its gradient over the radius).
 */
vec4 tsPores( vec3 x, float s, float r0 ) {
  vec3 q = x / s, b = floor( q - 0.5 );
  vec4 h = vec4( 0.0 );
  for ( int i = 0; i < 8; i ++ ) {
    ivec3 c = ivec3( b ) + ivec3( i & 1, ( i >> 1 ) & 1, i >> 2 );
    uvec3 v = uvec3( c + 65536 ) * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    vec3 r = vec3( v >> 8u ) / 16777216.0;
    vec3 e = q - vec3( c ) - 0.25 - 0.5 * r;
    float R = r0 * ( 0.55 + 0.9 * fract( r.x * 17.0 ) ), t = 1.0 - dot( e, e ) / ( R * R );
    if ( t > 0.0 ) h += vec4( t * t, - 4.0 * t * e / R );
  }
  return h;
}

/**
 * Light response of skin and hair, added to what the physical BRDF gave (macro RE_Direct, SKIN_FRAG_SURFACE).
 * Skin: light scattered under the surface reaches past the terminator, red farthest (mean free path ~3.7 mm
 * against 1.4 / 0.7 of green and blue): each channel is lit by its own mix of the relief and the broad shape,
 * wrapped by its own width. Hair: the Lambert of a rounded bundle and two shifted highlights along the strand
 * (Kajiya-Kay, Scheuermann 2004) in place of the round GGX spot.
 */
void tsSkinDirect( IncidentLight L, vec3 n, vec3 v, vec3 albedo, vec3 spec0, vec3 diff0, inout ReflectedLight r ) {
  float d0 = dot( n, L.direction ), ds = dot( tsSkinN, L.direction );
  // a light from behind the view only edges the figure softly: no lacquered line along a contour
  float bk = smoothstep( 0.1, 0.5, - dot( L.direction, v ) );
  r.directSpecular = mix( spec0, r.directSpecular, 1.0 - 0.6 * bk );
  r.directDiffuse = mix( diff0, r.directDiffuse, 1.0 - 0.45 * bk );
  r.directSpecular = mix( r.directSpecular, spec0, tsDull );
  if ( tsSss > 0.0 ) {
    vec3 w = vec3( 0.44, 0.17, 0.09 );
    vec3 nl = mix( vec3( d0 ), vec3( ds ), vec3( 0.85, 0.5, 0.25 ) );
    vec3 s = saturate( ( nl + w ) / ( 1.0 + w ) );
    s = pow( s, 1.0 + 1.6 * w ) ;
    r.directDiffuse += tsSss * L.color * albedo * RECIPROCAL_PI * ( s - saturate( d0 ) );
    // through thin parts: the light behind them, red
    float t = pow( saturate( dot( - v, normalize( L.direction + 0.35 * n ) ) ), 2.5 ) + 0.25 * saturate( - ds );
    r.directDiffuse += tsThin * L.color * t;
    // the down on the skin catches the light at the contour
    float fz = 1.0 - saturate( dot( tsSkinN, v ) );
    r.directDiffuse += ( 1.0 - tsDull ) * tsSss * L.color * vec3( 0.050, 0.036, 0.028 ) * fz * fz * fz * smoothstep( - 0.4, 0.6, ds );
  }
  if ( tsHairS > 0.0 ) {
    vec3 h = normalize( L.direction + v );
    vec3 t1 = normalize( tsHairT + tsHairK * ( - 0.10 + 0.22 * tsHairJ ) * tsSkinN );
    vec3 t2 = normalize( tsHairT + tsHairK * ( 0.14 + 0.30 * tsHairJ ) * tsSkinN );
    float a = dot( t1, h ), b = dot( t2, h );
    float k1 = pow( max( 1.0 - a * a, 0.0 ), 70.0 );
    float k2 = pow( max( 1.0 - b * b, 0.0 ), 14.0 );
    float lit = smoothstep( - 0.1, 0.8, ds ) * ( 1.0 - 0.5 * bk );
    vec3 sp = L.color * lit * ( vec3( 0.050, 0.043, 0.036 ) * k1 * tsHairJ * tsHairJ * 1.6 + 0.85 * tsHairC * k2 * ( 0.35 + 0.9 * tsHairJ ) );
    vec3 df = L.color * albedo * RECIPROCAL_PI * mix( saturate( 0.35 + 0.65 * d0 ), sqrt( max( 1.0 - pow2( dot( tsHairT, L.direction ) ), 0.0 ) ), 0.35 ) * smoothstep( - 0.35, 0.6, ds );
    r.directSpecular = mix( r.directSpecular, spec0 + sp, tsHairS );
    r.directDiffuse = mix( r.directDiffuse, diff0 + df, tsHairS );
  }
}
#endif
`;

/**
 * Replaces roughnessmap_fragment (instead of TISSUE_FRAG_ROUGHNESS): the per-fragment tissue parameters
 * (vTsMat: roughness, wetness, bump, pattern; vTsPatA/B: pattern weights — globals under TS_SKIN) and
 * the roughness. Declares tsWet and roughnessFactor like TISSUE_FRAG_ROUGHNESS.
 */
export const SKIN_FRAG_MATERIAL = /* glsl */ `
#if defined( TS_SKIN_MASK ) && defined( USE_MAP )
vec3 tsCls = texture2D( uTsSkinMask, vMapUv ).rgb;
tsFur = texture2D( uTsSkinMask, vMapUv ).a;
#else
vec3 tsCls = vec3( 1.0, 0.0, 0.0 );
#endif
tsClsW = vec4( tsCls, saturate( 1.0 - tsCls.r - tsCls.g - tsCls.b ) );
#ifdef USE_ROUGHNESSMAP
// the scan's roughness (ORM green) is glossy for skin (median 0.42 on open skin): with the scene's head lamp
// the chest and shoulders read as oiled next to the de-lit albedo (out/tripo/skin/v2/delight.png); the skin
// class is held at least at the chunk skin's roughness (uTsSkinRough), the other classes keep the map's
float tsRough = texture2D( roughnessMap, vRoughnessMapUv ).g;
tsRough = mix( tsRough, max( tsRough, uTsSkinRough ), tsClsW.x );
#else
float tsRough = uTsSkinRough;
#endif
vTsMat = vec4( tsRough, dot( tsClsW, uTsSkinWet ), dot( tsClsW, uTsSkinBump ), 1.0 );
// the skin relief pattern everywhere; its amplitude (vTsMat.z) is the class's
vTsPatA = vec4( 1.0, 0.0, 0.0, 0.0 );
vTsPatB = vec4( 0.0 );
float tsWet = saturate( vTsMat.y );
float roughnessFactor = clamp( max( tsRough, 0.04 ) * ( 1.0 - 0.3 * tsWet ), 0.04, 1.0 );
`;

/**
 * After the relief (in the hook of render/eyeLook.ts EYE_LOOK_FRAG): the living surface over the scan's maps,
 * in the scan's own space (metres: x left, y up, z forward) — colour zones (blood in the cheeks, the nose, the
 * ears, the joints; a faint beard shadow; mottling), pores and fine creases that fade in as the camera comes,
 * an oil film by zone, moist lips, strands of hair, the brows' ground — and the light response (tsSkinDirect).
 */
export const SKIN_FRAG_SURFACE = /* glsl */ `
#ifdef TS_SKIN
if ( ! tsBall ) {
  vec3 p = uTsCamHi + ( uTsCamLo + vTsRel );
  vec3 pl = uTsCamLo + vTsRel;
  float px = max( length( fwidth( vTsRel ) ) * 0.6, 1e-9 );
#ifdef USE_MAP
  float pu = max( length( fwidth( vMapUv ) ) * 0.6, 1e-9 );
#endif
  vec3 nw = normalize( ( vec4( nonPerturbedNormal, 0.0 ) * viewMatrix ).xyz );
  vec3 tw = nw * nw; tw *= tw;
  tw = max( tw / max( tw.x + tw.y + tw.z, 1e-12 ) - 0.02, 0.0 );
  tw *= inversesqrt( max( dot( tw, tw ), 1e-12 ) );
  float ax = abs( p.x ), sd = p.x < 0.0 ? - 1.0 : 1.0;
  vec3 pm = vec3( ax, p.yz );
  float head = smoothstep( 1.475, 1.50, p.y );
  const vec3 LUM = vec3( 0.2126, 0.7152, 0.0722 ), HUE = vec3( 1.62, 0.855, 0.605 ); // (the skin's own hue, luminance 1)
#define TS_LOD( l ) max( log2( px * exp2( l ) * TS_NOISE_R ) - 0.6, 0.0 )
  vec3 g = vec3( 0.0 );   // relief gradient (world)
  float cav = 1.0;
  vec3 c = diffuseColor.rgb;
  float lu = dot( c, LUM );

  // -- the scan's maps put right (its shape stays): light, brows, lashes and mist painted into the colour --
  float isBrow = smoothstep( 0.060, 0.070, p.z ) * smoothstep( 1.652, 1.646, p.y ) * head;
  float ear = smoothstep( 0.068, 0.076, ax ) * smoothstep( 1.560, 1.572, p.y ) * smoothstep( 1.640, 1.625, p.y ) * smoothstep( 0.04, 0.02, abs( p.z + 0.005 ) );
  float fu = tsFur * ( 1.0 - isBrow ), hl = 0.0;
#if defined( TS_SKIN_MASK ) && defined( USE_MAP )
  // hl: beside the hair (the class mask, some 9 mm wide); dark texels there are hair, not skin
  // (none below the nape's hair, lowest at 1.545: there the blurred mask only picks up a neighbouring chart)
  hl = head * ( 1.0 - isBrow ) * ( 1.0 - ear ) * smoothstep( 1.528, 1.541, p.y ) * textureLod( uTsSkinMask, vMapUv, 3.5 ).a;
  #ifdef USE_ROUGHNESSMAP
  // (hair is rough in the scan's own map, 0.9 against 0.4 of the skin: finds what the classes left out at the hairline)
  fu = max( fu, smoothstep( 0.66, 0.82, tsRough ) * smoothstep( 1.600, 1.615, p.y ) * ( 1.0 - isBrow ) * ( 1.0 - ear ) );
#endif
  tsDull = smoothstep( 0.02, 0.30, hl );
#endif
  // (a sum: the larger of the two dips to a half where the classes meet and drew the brow's outline as a line)
  float skin = min( tsClsW.x + tsFur * isBrow, 1.0 ) * ( 1.0 - fu ), lips = tsClsW.y;
  // (its yellow-green stains on the shoulders and the neck take the skin's hue)
  float ye = skin * smoothstep( 0.66, 0.52, c.b / max( c.g, 1e-3 ) );
  c = mix( c, vec3( 1.70, 0.838, 0.567 ) * mix( lu, 0.40, 0.45 * smoothstep( 0.10, 0.22, lu ) ), 0.8 * ye );
  {
    lu = dot( c, LUM );
    float face = skin * head * smoothstep( 0.040, 0.066, p.z );
    float upper = face * smoothstep( 1.589, 1.598, p.y );
    // shade painted into the face: lifted over the upper half (all but a rest, which draws the folds of the lids),
    // a little on the cheeks; the nostrils and the corners of the mouth keep theirs
    float lift = max( 0.76 * upper, 0.30 * face * smoothstep( 0.014, 0.024, ax ) * smoothstep( 1.545, 1.560, p.y ) );
    // the ridge of the nose: one tone, the painted edge gone from the colour and from the relief
    vec3 on = ( pm - vec3( 0.0, 1.6045, 0.122 ) ) / vec3( 0.0165, 0.0175, 0.026 );
    float br = upper * saturate( 1.7 * exp( - dot( on, on ) * dot( on, on ) ) );
    // the old brow's outline, a hand's breadth of it above the new one, and the lid under it
    vec3 oc = ( pm - vec3( 0.036, 1.6275, 0.100 ) ) / vec3( 0.036, 0.0165, 0.040 );
    float orb = isBrow * saturate( 1.9 * exp( - dot( oc, oc ) * dot( oc, oc ) ) );
    float l1 = mix( lu, max( lu, 0.37 ), lift );
    l1 = mix( l1, 0.40, 0.85 * br );
    l1 = mix( l1, clamp( l1, 0.30, 0.40 ), 0.8 * orb );
    l1 *= 1.0 - 0.30 * head * skin * smoothstep( 0.44, 0.72, l1 );
    c = mix( c * l1 / max( lu, 1e-3 ), HUE * l1, max( 0.62 * face, 0.92 * max( br, orb ) ) );
    // roots shade the skin at the hairline
    c *= mix( vec3( 1.0 ), vec3( 0.72, 0.62, 0.56 ), skin * 0.75 * smoothstep( 0.02, 0.45, hl ) );
    // the folds of the upper lid glinted like foil
    float fold = isBrow * exp( - pow2( ( ax - 0.033 ) / 0.017 ) - pow2( pow2( ( p.y - 1.6215 ) / 0.0042 ) ) );
    // (three splinters of the scan stand on edge: over both lids' outer thirds and, long and thin, under the right
    // eye. They take the tone and the slope of the skin they stand on)
    vec3 ql = ( p - vec3( 0.0388, 1.6181, 0.0971 ) ) / vec3( 0.0022, 0.0016, 0.003 ), qr = ( p - vec3( - 0.0450, 1.6154, 0.0954 ) ) / vec3( 0.0022, 0.0024, 0.003 );
    float sl = saturate( 1.6 * exp( - dot( ql, ql ) ) ), sr = saturate( 1.6 * exp( - dot( qr, qr ) ) );
    float su = saturate( 1.5 * exp( - pow2( ( p.x + 0.0393 ) / 0.0013 ) ) ) * smoothstep( 1.5995, 1.602, p.y ) * smoothstep( 1.6092, 1.6076, p.y ) * step( 0.085, p.z ) * step( p.x, 0.0 );
    float sw = max( su, max( sl, sr ) );
    c = mix( c, HUE * ( su > 0.0 ? 0.36 : 0.31 ), 0.9 * sw );
    normal = normalize( mix( normal, nonPerturbedNormal, max( 0.80 * br, fold ) ) );
    vec3 fl = normalize( mat3( viewMatrix ) * ( ( p - vec3( 0.0325 * sd, 1.6135, 0.076 ) ) * vec3( 0.7, 1.0, 1.0 ) ) );
    normal = normalize( mix( normal, fl, 0.75 * fold ) );
    nonPerturbedNormal = normalize( mix( nonPerturbedNormal, fl, 0.75 * fold ) );
    if ( sw > 0.0 ) {
      vec3 ns = mat3( viewMatrix ) * ( su > 0.0 ? vec3( - 0.47, - 0.10, 0.87 ) : p.x > 0.0 ? vec3( 0.33, - 0.60, 0.72 ) : vec3( - 0.50, - 0.47, 0.72 ) );
      normal = normalize( mix( normal, ns, sw ) );
      nonPerturbedNormal = normalize( mix( nonPerturbedNormal, ns, sw ) );
    }
  }
  // under the brow's hairs: roots and shade (the hairs themselves are geometry: fur.ts, the same arc)
  float bb = saturate( ( ax - 0.0145 ) / 0.0395 );
  float yc = ( p.x > 0.0 ? 1.6271 : 1.6264 ) - 0.0021 * ( 1.0 - bb ) * ( 1.0 - bb ) + 0.0014 * sin( 3.14159 * min( bb * 0.8 + 0.12, 1.0 ) ) - 0.0042 * bb * bb * bb;
  {
    // (the scan's brow is a ledge of clumped hair: its upper slope faces down and shaded a dark band above the
    // brow; there the shading takes the forehead's own curve)
    float lg = isBrow * smoothstep( yc - 0.0035, yc + 0.0025, p.y ) * smoothstep( 1.6500, 1.6385, p.y ) * smoothstep( 0.004, 0.014, ax ) * smoothstep( 0.069, 0.058, ax );
    if ( lg > 0.0 ) {
      vec3 fn = normalize( mat3( viewMatrix ) * ( ( p - vec3( 0.0, 1.640, 0.020 ) ) / vec3( 0.0056, 0.0144, 0.0100 ) ) );
      normal = normalize( mix( normal, fn, lg ) );
      nonPerturbedNormal = normalize( mix( nonPerturbedNormal, fn, lg ) );
    }
  }
  tsSkinN = normalize( mix( nonPerturbedNormal, normal, 0.35 ) );

  // -- zones of the face and the body --
  float cheek = tsBlob( pm, vec3( 0.047, 1.572, 0.088 ), vec3( 0.021, 0.018, 0.035 ) );
  float nose = tsBlob( pm, vec3( 0.0, 1.578, 0.137 ), vec3( 0.016, 0.014, 0.022 ) );
  float wing = tsBlob( pm, vec3( 0.017, 1.574, 0.120 ), vec3( 0.008, 0.010, 0.012 ) );
  float brow = tsBlob( pm, vec3( 0.0, 1.663, 0.110 ), vec3( 0.045, 0.022, 0.040 ) );
  float chin = tsBlob( pm, vec3( 0.0, 1.513, 0.116 ), vec3( 0.018, 0.013, 0.022 ) );
  float hand = smoothstep( 0.86, 0.80, p.y ) * smoothstep( 0.20, 0.23, ax );
  float foot = smoothstep( 0.10, 0.05, p.y );
  float knee = tsBlob( pm, vec3( 0.105, 0.485, 0.05 ), vec3( 0.045, 0.045, 0.06 ) );
  float oil = head * saturate( 0.30 + 0.75 * brow + 0.95 * nose + 0.55 * chin + 0.5 * wing );
  // the thin skin of the lids and the hollow beside the nose: a breath of red
  vec3 ol = ( pm - vec3( 0.032, 1.6155, 0.100 ) ) / vec3( 0.022, 0.0105, 0.030 );
  float lid = head * saturate( 1.5 * exp( - dot( ol, ol ) * dot( ol, ol ) ) ) * smoothstep( 0.060, 0.070, p.z );

  // -- colour --
  vec4 m1 = tsBand( 6.0, ivec3( 0 ), pl, tw, TS_LOD( 6.0 ) );
  vec4 m2 = tsBand( 8.0, ivec3( 0 ), pl, tw, TS_LOD( 8.0 ) );
  float red = 0.62 * cheek + 0.75 * nose + 0.6 * wing + 0.55 * ear + 0.25 * chin + 0.12 * hand + 0.28 * foot + 0.10 * knee + 0.42 * lid;
  red += 0.32 * m1.x + 0.22 * m2.x;
  vec3 cs = c * mix( vec3( 1.0 ), vec3( 1.10, 0.76, 0.72 ), clamp( red, - 0.6, 1.0 ) );
  cs *= 1.0 + 0.10 * m1.x + 0.10 * m2.x;
  // the shaved beard: follicles under the skin, a cool shade over jaw, chin and upper lip
  float bz = saturate( ( p.z - 0.02 ) / 0.05 );
  float top = mix( 1.585, 1.546, bz ) + 0.016 * smoothstep( 0.034, 0.018, ax );
  float beard = head * smoothstep( top + 0.006, top - 0.006, p.y ) * smoothstep( 0.012, 0.035, p.z ) * skin;
  cs = mix( cs, cs * vec3( 0.80, 0.86, 0.93 ), 0.55 * beard );
  // freckles: a few small spots
  vec4 m3 = tsBand( 9.0, ivec3( 0 ), pl + vec3( 0.37, 0.11, 0.23 ), tw, TS_LOD( 9.0 ) );
  cs *= mix( vec3( 1.0 ), vec3( 0.66, 0.52, 0.45 ), smoothstep( 0.52, 0.66, m3.x ) * 0.5 );

  // -- relief: pores and creases, each once it is wider than ~2 px --
  float f9 = smoothstep( 1.6, 4.0, exp2( - 9.0 ) / px );
  float f11 = smoothstep( 1.8, 4.0, exp2( - 11.0 ) / px );
  float f12 = smoothstep( 1.8, 4.0, exp2( - 12.0 ) / px );
  if ( f9 > 0.0 && skin > 0.0 ) {
    vec4 b9 = tsBand( 9.0, ivec3( 0 ), pl, tw, TS_LOD( 9.0 ) );
    g += 0.050 * f9 * b9.yzw;
    cs *= 1.0 + 0.10 * f9 * b9.x;
  }
  if ( f11 > 0.0 && skin > 0.0 ) {
    // (hardly any on the lids)
    float big = saturate( 0.35 + cheek + 1.2 * nose + 0.8 * wing + 0.5 * brow + 0.5 * chin ) * ( 1.0 - 0.85 * lid );
    vec4 po = tsPores( p, 0.00105, 0.26 );
    g -= 0.085 * big * f11 * po.yzw;
    cav *= 1.0 - 0.17 * big * f11 * po.x;
    // stubble: dark points where the beard grows
    if ( beard > 0.01 ) cs *= 1.0 - 0.45 * beard * f11 * smoothstep( 0.1, 0.6, tsPores( p + 0.0313, 0.00085, 0.20 ).x );
  }
#if TS_BANDS >= 3
  if ( f12 > 0.0 && skin > 0.0 ) {
    // smaller pores everywhere, and the fine rhomboid net of creases between them
    vec4 pf = tsPores( p + 0.0177, 0.00052, 0.27 );
    g -= 0.065 * f12 * pf.yzw;
    cav *= 1.0 - 0.10 * f12 * pf.x;
    vec4 ca = tsRidge( tsBand( 12.0, ivec3( 0, - 2, 0 ), pl, tw, TS_LOD( 12.0 ) ) * 1.5, 6.0 );
    vec4 cb = tsRidge( tsBand( 12.0, ivec3( - 2, 0, 0 ), pl, tw, TS_LOD( 12.0 ) ) * 1.5, 6.0 );
    g -= 0.012 * f12 * ( ca.yzw + cb.yzw );
    cav *= 1.0 - 0.05 * f12 * ( ca.x + cb.x );
  }
#endif
  c = mix( c, cs * cav, skin );
  // -- lips: fine vertical creases, a moist film --
  if ( lips > 0.01 ) {
    float fl = smoothstep( 1.5, 4.0, 0.0011 / px );
    vec4 lv = tsBand( 10.0, ivec3( 0, - 2, - 2 ), pl, vec3( 0.0, 0.0, 1.0 ), TS_LOD( 10.0 ) ) * 1.5;
    vec4 lr = tsRidge( lv, 3.0 );
    g -= lips * fl * 0.11 * lr.yzw;
    c *= mix( vec3( 1.0 ), vec3( 0.96, 0.80, 0.80 ) * ( 1.0 - 0.22 * fl * lr.x ), lips );
  }
  // -- the film of oil --
  tsWet = mix( tsWet, clamp( 0.07 + 0.34 * oil + 0.05 * m2.x, 0.0, 1.0 ) * ( 1.0 - 0.6 * lid ) * ( 1.0 - smoothstep( 0.0, 0.3, hl ) ), skin );
  roughnessFactor = mix( roughnessFactor, clamp( 0.60 - 0.12 * oil + 0.07 * m2.x + 0.04 * ( 1.0 - cav ) + 0.25 * smoothstep( 0.0, 0.3, hl ), 0.3, 1.0 ), skin );
  tsWet = mix( tsWet, 0.42, lips );
  roughnessFactor = mix( roughnessFactor, 0.42, lips );
  tsSss = skin + 0.8 * lips;
  tsThin = vec3( 0.80, 0.16, 0.07 ) * ( 0.24 * ear + 0.08 * wing );
  tsOccE *= 1.0 - 0.30 * skin * smoothstep( 0.05, 0.5, hl );
  // (light bounced from the nose and the cheek into the inner corner of the orbit: no lamp of the studio reaches it)
  tsOccE *= 1.0 + 0.75 * skin * head * tsBlob( pm, vec3( 0.0165, 1.6205, 0.102 ), vec3( 0.0095, 0.0105, 0.018 ) );
  // -- the rim of the lids, moist and pink where it turns in to the eyeball, and the caruncle in the corner --
  {
    vec3 em = ( p - ( sd > 0.0 ? uTsEyeLc0.xyz : uTsEyeLc1.xyz ) ) * vec3( 1000.0 * sd, 1000.0, 1000.0 );
    if ( dot( em, em ) < 480.0 && em.z > 5.0 ) {
      float el = pow2( ( em.x - 2.5 ) / 12.5 ) + pow2( ( em.y - 1.0 ) / 6.4 );
      float rim = smoothstep( 1.0, 0.8, el ) * smoothstep( 0.70, 0.25, nw.z ) * smoothstep( 18.2, 16.8, em.z );
      // (the mound itself is part of the eyeball's mesh: the skin round it takes its colour)
      vec3 cp = ( em - ( sd > 0.0 ? vec3( - 5.6, 1.2, 14.8 ) : vec3( - 6.2, - 0.1, 14.8 ) ) ) / vec3( 2.4, 2.1, 2.6 );
      float ca = exp( - dot( cp, cp ) );
      float wetr = max( rim, saturate( 1.6 * ca ) );
      c = mix( c, vec3( 0.60, 0.265, 0.215 ), 0.85 * wetr );
      tsWet = mix( tsWet, 0.40, wetr );
      // (the pocket beside the eyeball lies in the shade of the lids)
      tsOccE *= 1.0 - 0.5 * smoothstep( 17.6, 15.4, em.z ) * smoothstep( 1.0, 0.8, el ) * smoothstep( 0.75, 0.35, nw.z );
      tsOccE *= 1.0 - 0.35 * saturate( 1.4 * ca );
      // the inner corner's pocket is a handful of facets in the scan; behind the glass of the cornea it looked like
      // a cut stone: one soft slope, in the shade
      float pk = smoothstep( - 2.6, - 4.2, em.x ) * smoothstep( 1.25, 0.9, pow2( ( em.x + 3.0 ) / 5.5 ) + pow2( ( em.y - 1.2 ) / 4.2 ) ) * smoothstep( 17.4, 15.8, em.z );
      if ( pk > 0.0 ) {
        vec3 pn = normalize( mat3( viewMatrix ) * vec3( 0.35 * sd, 0.15, 0.92 ) );
        normal = normalize( mix( normal, pn, 0.92 * pk ) );
        nonPerturbedNormal = normalize( mix( nonPerturbedNormal, pn, 0.92 * pk ) );
        tsSkinN = normalize( mix( tsSkinN, pn, 0.92 * pk ) );
        c = mix( c, vec3( 0.58, 0.262, 0.182 ), 0.75 * pk );
        tsOccE *= 1.0 - 0.45 * pk;
      }
      roughnessFactor = mix( roughnessFactor, 0.45, wetr );
    }
  }
  {
    vec3 gv = mat3( viewMatrix ) * g;
    normal = normalize( normal - ( skin + lips ) * ( gv - dot( gv, normal ) * normal ) );
  }
  {
    float hh = 0.0045 * min( 1.0, 0.45 + 4.0 * bb ) * ( 1.0 - 0.60 * bb * bb );
    float dn = isBrow * smoothstep( 1.25, 0.25, abs( p.y - yc ) / hh ) * smoothstep( 0.0115, 0.0175, ax ) * smoothstep( 0.0555, 0.0480, ax );
    if ( dn > 0.0 ) {
      // hairs run up at the nose, along the arc to the temple
      float sl = 1.45 * ( 1.0 - bb ) * ( 1.0 - bb ) - 0.40 * bb;
      float fl = 0.0395 * ( - 0.4833 * pow( 1.0 - bb, 3.0 ) - 0.20 * bb * bb );
      vec2 bu = vec2( ( p.y - 1.62 - fl ) / sqrt( 1.0 + sl * sl ), ax * 0.10 + step( 0.0, p.x ) * 0.013 );
      float fq = 2400.0, am = smoothstep( 1.0, 2.5, 1.0 / ( fq * px ) );
      float st = am * tsSlice( bu * fq * TS_NOISE_INV_P, max( log2( px * fq * TS_NOISE_R ) - 0.5, 0.0 ) ).x;
      c = mix( c, vec3( 0.058, 0.032, 0.020 ), dn * saturate( mix( 0.26, 0.58, smoothstep( 0.00006, 0.0003, px ) ) + 1.2 * st ) );
      roughnessFactor = mix( roughnessFactor, 0.72, dn );
      tsWet *= 1.0 - 0.7 * dn;
      tsSss *= 1.0 - 0.4 * dn;
    }
  }
  // -- hair --
  if ( fu > 0.01 ) {
    // (the comb, over the head from the forehead back and down the nape: tells root from tip)
    vec3 q = p - vec3( 0.0, 1.622, 0.008 );
    vec3 T = mat3( viewMatrix ) * normalize( vec3( - 0.25 * q.x, q.z, - q.y ) + 1e-5 );
    float st = 0.0;
    // (the scan paints orange skin and grey mist into the hairline: one hue for all the hair)
    float lh = dot( c, vec3( 0.2126, 0.7152, 0.0722 ) );
    c *= min( 1.0, ( 0.10 + 0.13 * lh ) / max( lh, 1e-3 ) ) * fu + 1.0 - fu;
    c = mix( c, vec3( 1.36, 0.945, 0.60 ) * min( lh, 0.066 + 0.13 * lh ), 0.75 * fu );
#if defined( USE_MAP ) && defined( USE_NORMALMAP_TANGENTSPACE )
    // The scan's colour paints the locks; the strands between its texels follow the same streaks (hairField.ts).
    // Tiles of ~9 mm, each with straight strands along the axis at its centre, blend into each other.
    vec2 gc = vMapUv * 174.0, gi = floor( gc ), gf = gc - gi, sg = vec2( 0.0 );
    // a wisp (~1 mm), a strand (~0.4 mm), a hair (~0.15 mm): cycles across per unit of texture space (1.57 m)
    const vec3 fq = vec3( 1500.0, 3900.0, 10500.0 );
    vec3 am = smoothstep( vec3( 1.2 ), vec3( 3.0 ), 1.0 / ( fq * pu ) ), ld = max( log2( pu * fq * TS_NOISE_R ) - 0.5, 0.0 ), sn = vec3( 0.0 );
    float w2 = 0.0;
    if ( am.x > 0.0 ) for ( int i = 0; i < 4; i ++ ) {
      vec2 k = vec2( float( i & 1 ), float( i >> 1 ) ), r = gf - k, wv = 1.0 - abs( r );
      wv *= wv * ( 3.0 - 2.0 * wv );
      float w = wv.x * wv.y;
      if ( w < 0.004 ) continue;
      w2 += w * w;
      vec2 cn = gi + k, t2 = textureLod( uTsHairDir, cn / 174.0, 0.0 ).xy * 2.0 - 1.0;
      float an = 0.5 * atan( t2.y, t2.x );
      vec2 d = vec2( cos( an ), sin( an ) ), s = vec2( - d.y, d.x );
      vec2 uv = vec2( dot( r, s ), dot( r, d ) ) / 174.0, jt = fract( cn * vec2( 0.7549, 0.5698 ) + cn.yx * vec2( 0.3247, 0.6180 ) );
      for ( int b = 0; b < 3; b ++ ) {
        if ( am[ b ] <= 0.0 ) continue;
        vec3 n = tsSlice( uv * vec2( fq[ b ], fq[ b ] / ( 12.0 + 12.0 * float( b ) ) ) * TS_NOISE_INV_P + jt + 0.31 * float( b ), ld[ b ] );
        sn[ b ] += w * n.x;
        sg += w * am[ b ] * n.y * s * ( 0.16 + 0.10 * float( b ) );
      }
    }
    float nrm = inversesqrt( max( w2, 1e-3 ) );
    st = nrm * dot( sn * am, vec3( 0.42, 0.95, 0.80 ) );
    vec2 h2 = texture2D( uTsHairDir, vMapUv ).xy * 2.0 - 1.0;
    float ha = 0.5 * atan( h2.y, h2.x );
    vec3 Td = tbn[ 0 ] * cos( ha ) - tbn[ 1 ] * sin( ha );
    // (an axis has no sign: where the locks lie across the comb the highlights' shift passes through zero; choosing
    // a side there cut the shine off along a jagged edge over the temple)
    tsHairK = clamp( 2.2 * dot( Td, T ), - 1.0, 1.0 );
    T = Td;
    normal = normalize( mix( normal, normalize( normal - nrm * ( tbn[ 0 ] * sg.x - tbn[ 1 ] * sg.y ) ), fu ) );
#endif
    c *= mix( 1.0, clamp( 1.0 + st, 0.42, 1.75 ), fu );
    tsHairS = fu;
    tsHairT = normalize( T - dot( T, tsSkinN ) * tsSkinN );
    tsHairJ = saturate( 0.5 + 0.8 * st );
    tsHairC = c;
    roughnessFactor = mix( roughnessFactor, 0.78, fu );
    tsWet *= 1.0 - fu;
  }
  // edge-on the film breaks up over the skin's relief: no lacquered line along the contour
  float gz = 1.0 - saturate( dot( tsSkinN, normalize( vViewPosition ) ) );
  gz *= gz;
  roughnessFactor = mix( roughnessFactor, 0.95, gz * 0.8 );
  tsWet *= 1.0 - 0.85 * gz;
  diffuseColor.rgb = max( c, vec3( 0.0 ) );
}
#undef TS_LOD
#undef RE_Direct
#define RE_Direct( dl, gp, gn, gv, gc, mt, rl ) { vec3 tsS0k = rl.directSpecular, tsD0k = rl.directDiffuse; RE_Direct_Physical( dl, gp, gn, gv, gc, mt, rl ); tsSkinDirect( dl, gn, gv, mt.diffuseContribution, tsS0k, tsD0k, rl ); clearcoatSpecularDirect *= 1.0 - 0.5 * smoothstep( 0.1, 0.5, - dot( dl.direction, gv ) ); }
#endif
`;
