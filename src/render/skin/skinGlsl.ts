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
 *    brows). Without a mask everything is skin. Matte surfaces get no pores, no albedo modulation and
 *    no clearcoat. Per-class values: uTsSkinWet / uTsSkinBump (x skin, y lips, z eye, w matte).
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
#if defined( TS_SKIN_MASK ) && defined( USE_MAP )
uniform sampler2D uTsSkinMask;
#endif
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
#else
vec3 tsCls = vec3( 1.0, 0.0, 0.0 );
#endif
vec4 tsClsW = vec4( tsCls, saturate( 1.0 - tsCls.r - tsCls.g - tsCls.b ) );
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
