/**
 * Helpers for patching built-in three.js shaders in onBeforeCompile.
 */
import * as THREE from 'three';

/**
 * String patcher for `#include <chunk>` injection points. Missing include points are recorded
 * (and reported once) instead of throwing, so a three.js update degrades gracefully.
 */
export class ChunkPatcher {
  readonly missing: string[] = [];

  constructor(public src: string) {}

  private find(chunk: string): number {
    const i = this.src.indexOf(`#include <${chunk}>`);
    if (i < 0) this.missing.push(chunk);
    return i;
  }

  /** Insert code right after `#include <chunk>`. */
  after(chunk: string, code: string): this {
    const inc = `#include <${chunk}>`;
    if (this.find(chunk) >= 0) this.src = this.src.replace(inc, () => `${inc}\n${code}\n`);
    return this;
  }

  /** Insert code right before `#include <chunk>`. */
  before(chunk: string, code: string): this {
    const inc = `#include <${chunk}>`;
    if (this.find(chunk) >= 0) this.src = this.src.replace(inc, () => `${code}\n${inc}`);
    return this;
  }

  /** Replace `#include <chunk>` entirely. */
  replace(chunk: string, code: string): this {
    const inc = `#include <${chunk}>`;
    if (this.find(chunk) >= 0) this.src = this.src.replace(inc, () => code);
    return this;
  }
}

const ATTENUATION_ORIGINAL = 'max( pow( lightDistance, decayExponent ), 0.01 )';
const ATTENUATION_PATCHED = 'max( pow( lightDistance, decayExponent ) + uTsLightSoft, 1e-24 ) * tsReachGain( lightDistance )';

/**
 * Reach of the scaled lights (the endoscope lamp and its fill), shared like LIGHT_SOFT and set by
 * Lighting each frame: (d0, k, gMax). Beyond the distance d0 of the nearest wall (the one the
 * auto-exposure normalises) the falloff is compensated by (d / d0)^k, capped at gMax — far walls of
 * a large cavity (the vitreous body seen from the retina, the stomach, the nasal cavity) fall off as
 * 1/d^(2 − k) instead of 1/d² and stay readable; the near walls keep their light. gMax ≤ 1: off (an
 * unset uniform reads 0 = off).
 */
export const LIGHT_REACH: { value: THREE.Vector3 } = { value: new THREE.Vector3(1, 0, 0) };

/**
 * A larger cavity behind a narrowing ahead, set by Lighting each frame: (distance of the narrowing, share 0…1, gMax).
 * Behind the narrowing the falloff is compensated up to this gMax whatever the reach is; the walls before it — the
 * lips of the opening, the tube the camera is in — keep their light. The share is one of the gain's logarithm: full
 * gains are ×20…120, a linear 10 % of that would already double the light. Share 0 (or unset): off.
 */
export const LIGHT_OPEN: { value: THREE.Vector3 } = { value: new THREE.Vector3(0, 0, 0) };

/**
 * Glow of the lumen ahead, set by Lighting each frame (1 / m; 0: none): the fog's colour is added to what is seen
 * through it over this shorter length, while the fog itself hides things only farther on. In a blood vessel the wall
 * past the lamp's light sinks into the red instead of a black ring, and the valve at its end is still there.
 */
export const LUMEN_HAZE: { value: number } = { value: 0 };
/** … after three's fog_fragment. */
export const HAZE_FRAG = /* glsl */ `
#if defined( USE_FOG ) && defined( FOG_EXP2 )
  gl_FragColor.rgb += fogColor * max( 1.0 - fogFactor - exp( - uTsHaze * uTsHaze * vFogDepth * vFogDepth ), 0.0 );
#endif
`;

const REACH_PARS = /* glsl */ `
uniform float uTsLightSoft;
uniform float uTsHaze;
uniform vec3 uTsReach;
uniform vec3 uTsAhead;
float tsReachGain( const in float d ) {
  float full = pow( max( d / max( uTsReach.x, 1e-9 ), 1.0 ), uTsReach.y );
  float g = uTsReach.z > 1.0 ? min( full, uTsReach.z ) : 1.0;
  return uTsAhead.y > 0.0 ? g * pow( max( min( full, uTsAhead.z ) / g, 1.0 ), uTsAhead.y * smoothstep( uTsAhead.x, 1.5 * uTsAhead.x + 1e-9, d ) ) : g;
}
`;

/**
 * Squared "lamp size" of the scaled lights (m²), shared by every patched material and set by
 * Lighting each frame: the falloff becomes 1 / (d² + r0²) instead of 1 / d², so structures
 * floating right in front of the endoscope (red cells, villi) are not blown out to white.
 */
export const LIGHT_SOFT: { value: number } = { value: 0 };

/**
 * three.js clamps the inverse-square falloff at 1/0.01 (i.e. for lights closer than 10 cm).
 * Our endoscope lamp is scaled with the observer (intensity ∝ scale², distances ∝ scale, down to
 * 5 µm), so the clamp would make the lamp ~10⁸× too dark at cell scale. This variant of
 * `lights_pars_begin` keeps the physically based 1/d² law down to sub-micron distances (softened
 * by LIGHT_SOFT near the lamp). Materials using it must provide the `uTsLightSoft` uniform
 * (an unset uniform reads 0 = plain 1/d²).
 */
export const LIGHTS_PARS_SCALE_FREE: string = THREE.ShaderChunk.lights_pars_begin.includes(ATTENUATION_ORIGINAL)
  ? REACH_PARS + THREE.ShaderChunk.lights_pars_begin.replace(ATTENUATION_ORIGINAL, ATTENUATION_PATCHED)
  : THREE.ShaderChunk.lights_pars_begin;

/** Bind the shared uniforms of LIGHTS_PARS_SCALE_FREE (lamp softening, reach, the cavity ahead). */
export function bindLightUniforms(uniforms: Record<string, { value: unknown }>): void {
  uniforms.uTsLightSoft = LIGHT_SOFT;
  uniforms.uTsReach = LIGHT_REACH;
  uniforms.uTsHaze = LUMEN_HAZE;
  uniforms.uTsAhead = LIGHT_OPEN;
}

/** True when the attenuation patch could be applied to this three.js version. */
export const LIGHT_PATCH_OK = LIGHTS_PARS_SCALE_FREE !== THREE.ShaderChunk.lights_pars_begin;

// ───────────────────────── light sets (TS_LIGHTS) ─────────────────────────

/**
 * Light sets compiled into the tissue programs (define TS_LIGHTS). The scene's light set is constant
 * (lights are faded by intensity, never added or removed), so three.js evaluates every light per
 * fragment even at intensity 0: inside the body the two studio directional lights (full physical
 * BRDF + clearcoat each), the hemisphere light and the studio environment (three cube lookups)
 * contribute exactly nothing, outside the endoscope spot + fill point light likewise. Uniform
 * branches do not help on Apple GPUs (measured: the compiler flattens them), compiled-out blocks do:
 * −0.7…0.8 ms of 5.7–6.6 ms inside, −0.3 ms at the face (GPU timer, 1024×768, "medium").
 *  ALL     every light (the outside ↔ inside crossfade),
 *  STUDIO  hemisphere + directional + environment (outside: the lamp is off),
 *  LAMP    point + spot + ambient (inside: the studio lights are off).
 */
export const LIGHT_SETS = { ALL: 0, STUDIO: 1, LAMP: 2 } as const;
export type LightSet = (typeof LIGHT_SETS)[keyof typeof LIGHT_SETS];

/**
 * Light set the scene needs: chosen by Lighting.update (the lights a set drops are below 1e-3 of their
 * full intensity) and applied by the tissue materials through `listeners` right away, i.e. before
 * the frame is drawn (App updates the materials before the lights).
 */
export const LIGHT_SET: { value: LightSet; readonly listeners: Set<(s: LightSet) => void> } = {
  value: LIGHT_SETS.ALL,
  listeners: new Set(),
};

/** Publish the light set (notifies the materials when it changed). */
export function setLightSet(s: LightSet): void {
  if (s === LIGHT_SET.value) return;
  LIGHT_SET.value = s;
  for (const f of LIGHT_SET.listeners) f(s);
}

/** [original, patched] pairs of `lights_fragment_begin` / `lights_fragment_maps` (three r187). */
const LIGHT_SET_EDITS: { chunk: 'lights_fragment_begin' | 'lights_fragment_maps'; from: string; to: string }[] = [
  { chunk: 'lights_fragment_begin', from: '#if ( NUM_POINT_LIGHTS > 0 ) && defined( RE_Direct )', to: '#if ( NUM_POINT_LIGHTS > 0 ) && defined( RE_Direct ) && TS_LIGHTS != 1' },
  { chunk: 'lights_fragment_begin', from: '#if ( NUM_SPOT_LIGHTS > 0 ) && defined( RE_Direct )', to: '#if ( NUM_SPOT_LIGHTS > 0 ) && defined( RE_Direct ) && TS_LIGHTS != 1' },
  { chunk: 'lights_fragment_begin', from: '#if ( NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct )', to: '#if ( NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct ) && TS_LIGHTS != 2' },
  { chunk: 'lights_fragment_begin', from: '#if ( NUM_HEMI_LIGHTS > 0 )', to: '#if ( NUM_HEMI_LIGHTS > 0 ) && TS_LIGHTS != 2' },
  { chunk: 'lights_fragment_maps', from: '#if defined( USE_ENVMAP ) && defined( ENVMAP_TYPE_PMREM )', to: '#if defined( USE_ENVMAP ) && defined( ENVMAP_TYPE_PMREM ) && TS_LIGHTS != 2' },
  { chunk: 'lights_fragment_maps', from: '#if defined( USE_ENVMAP ) && defined( RE_IndirectSpecular )', to: '#if defined( USE_ENVMAP ) && defined( RE_IndirectSpecular ) && TS_LIGHTS != 2' },
];

function lightSetChunk(chunk: 'lights_fragment_begin' | 'lights_fragment_maps'): string | null {
  let src: string = THREE.ShaderChunk[chunk];
  for (const e of LIGHT_SET_EDITS) {
    if (e.chunk !== chunk) continue;
    if (!src.includes(e.from)) return null;
    src = src.replace(e.from, e.to);
  }
  return '#ifndef TS_LIGHTS\n#define TS_LIGHTS 0\n#endif\n' + src;
}

/** Light-set variants of the two chunks (null: this three.js version does not match; all lights then). */
export const LIGHTS_BEGIN_SETS = lightSetChunk('lights_fragment_begin');
export const LIGHTS_MAPS_SETS = lightSetChunk('lights_fragment_maps');

const DIR_BLOCK = '#if ( NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct )';
const LIGHT_BLOCKS = {
  dir: DIR_BLOCK,
  point: '#if ( NUM_POINT_LIGHTS > 0 ) && defined( RE_Direct )',
  spot: '#if ( NUM_SPOT_LIGHTS > 0 ) && defined( RE_Direct )',
} as const;
export const RE_DIRECT_CALL = 'RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );';

/**
 * `lights_fragment_begin` (or a variant of it) with the RE_Direct call of one light loop (directional,
 * point or spot; `directLight` holds the light inside the loop, `pointLight` / `spotLight` the light
 * itself) replaced by `code(call)` — `call` is the original RE_Direct call. Null when the pattern is not
 * found (three.js update): callers keep the unwrapped chunk.
 */
export function wrapLightDirect(chunk: string | null, kind: keyof typeof LIGHT_BLOCKS, code: (call: string) => string): string | null {
  if (!chunk) return null;
  const i = chunk.indexOf(LIGHT_BLOCKS[kind]);
  const j = i < 0 ? -1 : chunk.indexOf(RE_DIRECT_CALL, i);
  const end = i < 0 ? -1 : chunk.indexOf('#pragma unroll_loop_end', i);
  if (j < 0 || end < 0 || j > end) return null;
  return chunk.slice(0, j) + `{\n${code(RE_DIRECT_CALL)}\n}` + chunk.slice(j + RE_DIRECT_CALL.length);
}

/**
 * `lights_fragment_begin` (or a variant of it) with code wrapped around the RE_Direct call of the
 * DIRECTIONAL light loop only (`directLight` holds the light inside the loop). Null when the pattern
 * is not found (three.js update): callers keep the unwrapped chunk.
 */
export function wrapDirectionalDirect(chunk: string | null, before: string, after: string): string | null {
  return wrapLightDirect(chunk, 'dir', (call) => `${before}\n${call}\n${after}`);
}

/**
 * Highlights of the endoscope lamp and of the studio lights, shared by the tissue programs (uniform
 * uTsLampSpec) and set by Lighting each frame:
 *  x  radius (m, ∝ observer size) of the lamp's emitting disc. Its highlight on a wet wall is the
 *     reflection of that disc, not of a point: the GGX lobes of the lamp and its fill widen by
 *     x / (2 d) at distance d (Karis 2013, sphere lights). Far walls keep their sharp glints; a wall
 *     facing the lens from ~1 observer size away no longer turns into a white field of glints (the
 *     peak radiance of the highlight is bounded by the lamp's radiance, ∝ 1 / x²);
 *  y  share of the fill light's highlight (its own glint next to the lamp's read as a second "eye" on
 *     every smooth convex membrane);
 *  z  share of the studio lights' highlights (directional + environment), 0 with the camera inside an
 *     eyeball: the rectangular studio softboxes reflected by the fundus, the lens and the iris read as
 *     square ghosts in the transparent media;
 *  w  unused.
 */
export const LAMP_SPEC: { value: THREE.Vector4 } = { value: new THREE.Vector4(0, 1, 1, 0) };

// ───────────────────────── per-vertex logarithmic depth ─────────────────────────

const VERTEX_LOG_DEPTH_PARS = /* glsl */ `
#ifdef USE_LOGARITHMIC_DEPTH_BUFFER
uniform float logDepthBufFC;
#endif
`;

const VERTEX_LOG_DEPTH = /* glsl */ `
#ifdef USE_LOGARITHMIC_DEPTH_BUFFER
  // same mapping as three.js (window depth = log2( 1 + w ) / log2( far + 1 )), but per vertex
  gl_Position.z = ( log2( max( 1.0 + gl_Position.w, 1e-6 ) ) * logDepthBufFC - 1.0 ) * gl_Position.w;
#endif
`;

/**
 * Depth pull (m, capped at DEPTH_PULL_REL of the distance) of the vessel layer towards the camera.
 * The heart and the vessel walls are carved by the same lumens, so where a great vessel runs inside the
 * heart (the aortic root) both layers show the SAME surface; their meshes differ by micrometres, and
 * single triangles of the heart showed through the aorta at the upper edge of the overlap, where the heart
 * ends. With the pull the vessel, whose wall goes on, covers that edge. At the lower edge, in the outflow
 * tract, it is the vessel that ends: pulled there, its own edge would show as a ring, so the pull fades
 * out inside the overlap (DEPTH_PULL_ROOT); below the valve it turns round and the vessel lies behind the heart's
 * whole wall (single triangles of its end shone through the cusps as pale scraps). 0 everywhere else. (polygonOffset
 * cannot do this: its units vanish in the 32-bit float depth buffer near the camera, its slope factor alone left
 * some triangles.)
 */
export const DEPTH_PULL_VESSELS = 4e-5;
export const DEPTH_PULL_REL = 0.004;
/**
 * The same for the whole muscle layer (m): the sheets of the scalp and the fan of the temporal muscle lie on the bone,
 * 1 mm thick, and from a distance the coarser mesh of the vault came through them in rows of single triangles.
 */
export const DEPTH_PULL_MUSCLES = 1.2e-3;
/**
 * Where the pull acts, in the frame of the aortic valve (centre and outflow axis from the anatomy's own POIs, so it
 * follows the body model: uTsRootC, uTsRootN; materials.ts aorticRoot). Metres. h: heights above the valve where it
 * starts and is full (the vessel wall ends 1–13 mm below the valve, the heart wall 6.6 mm above it or higher); r:
 * distances from the valve where it starts to fade and is 0 (the heart's edge lies within 17.9 mm; the right
 * ventricle's outflow, with an overlap of its own, begins at 19.1 mm); back: heights below which it pushes back in
 * full and above which not at all. Checked by tests/aortic-root-pull.test.ts.
 */
export const DEPTH_PULL_ROOT = { h: [0.0005, 0.005], r: [0.018, 0.0195], back: [-0.0008, 0.0002] } as const;

/**
 * The scan's skin, its eyes and its hairs lie closer than they are by this many metres at the distance w: until the
 * fine meshes are there, the coarse ones of the skull and the muscles come through the skin (pale specks in the hair).
 * 0 close up, where the skin meets the atlas at the nostrils, the ears and the eyes.
 */
export const SKIN_PULL = 'min( 0.006, 0.02 * max( 0.0, gl_Position.w - 0.15 ) )';
/** … for shaders with three.js's logarithmic depth (after its chunk logdepthbuf_vertex). */
export const SKIN_PULL_VERT = /* glsl */ `
#ifdef USE_LOGARITHMIC_DEPTH_BUFFER
  vFragDepth -= ${SKIN_PULL};
#endif
`;

/** Its uniforms (vertex shader). */
export const VERTEX_DEPTH_PULL_PARS = 'uniform float uTsPull;\nuniform float uTsPullAll;\nuniform vec3 uTsRootC;\nuniform vec3 uTsRootN;\n';

/** GLSL after VERTEX_LOG_DEPTH: d(depth)/dw × the pull of uniform uTsPull around the aortic root. */
export const VERTEX_DEPTH_PULL = /* glsl */ `
#ifdef USE_LOGARITHMIC_DEPTH_BUFFER
  {
    float tsW = max( gl_Position.w, 0.0 );
    vec3 tsRoot = cameraPosition + vTsRel - uTsRootC;
    float tsRootH = dot( tsRoot, uTsRootN );
    float tsPull = uTsPull * ( smoothstep( ${DEPTH_PULL_ROOT.h.join(', ')}, tsRootH ) - 1.0 + smoothstep( ${DEPTH_PULL_ROOT.back.join(', ')}, tsRootH ) )
      * ( 1.0 - smoothstep( ${DEPTH_PULL_ROOT.r.join(', ')}, length( tsRoot ) ) ) + uTsPullAll;
    tsPull = min( tsPull, ${DEPTH_PULL_REL} * tsW );
    #ifdef TS_SKIN
      tsPull = ${SKIN_PULL};
    #endif
    gl_Position.z -= tsPull * 1.4426950 / ( 1.0 + tsW ) * logDepthBufFC * tsW;
  }
#endif
`;

const VERTEX_LOG_DEPTH_FRAG = '// logarithmic depth is written per vertex (keeps the early depth test)';

/**
 * three.js writes logarithmic depth per fragment (gl_FragDepth), which disables the GPU's early
 * depth test: every hidden fragment behind a cavity wall (lungs, bones, skin, … all layers) then
 * runs the full tissue shader — measured 50–80 ms/frame inside the trachea vs ~8 ms when early-z
 * works. This patch writes the SAME logarithmic mapping per vertex instead and removes the
 * gl_FragDepth write. Chunk triangles are small relative to their distance (LOD), so the
 * interpolation error is ~1e-4 of the distance — far below the separation of distinct surfaces;
 * materials using three's own logarithmic depth stay compatible with it. `extra`: GLSL after it.
 */
export function patchVertexLogDepth(v: ChunkPatcher, f: ChunkPatcher, extra = ''): void {
  v.after('logdepthbuf_pars_vertex', VERTEX_LOG_DEPTH_PARS);
  v.after('logdepthbuf_vertex', VERTEX_LOG_DEPTH + extra);
  f.replace('logdepthbuf_fragment', VERTEX_LOG_DEPTH_FRAG);
}

let warned = false;
export function warnMissing(where: string, missing: string[]): void {
  if (!missing.length || warned) return;
  warned = true;
  console.warn(`[render] ${where}: shader include points not found: ${missing.join(', ')}`);
}

/**
 * Apply the scale-free light attenuation to a lit material's fragment shader. Pass the shader's
 * uniforms to also bind the shared LIGHT_SOFT uniform.
 */
export function patchLightAttenuation(fragmentShader: string, uniforms?: Record<string, { value: unknown }>): { src: string; missing: string[] } {
  if (uniforms) bindLightUniforms(uniforms);
  const p = new ChunkPatcher(fragmentShader);
  p.replace('lights_pars_begin', LIGHTS_PARS_SCALE_FREE);
  if (!LIGHT_PATCH_OK) p.missing.push('lights_pars_begin:getDistanceAttenuation');
  return { src: p.src, missing: p.missing };
}
