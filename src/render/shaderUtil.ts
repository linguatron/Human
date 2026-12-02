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
const ATTENUATION_PATCHED = 'max( pow( lightDistance, decayExponent ) + uTsLightSoft, 1e-24 )';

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
  ? 'uniform float uTsLightSoft;\n' + THREE.ShaderChunk.lights_pars_begin.replace(ATTENUATION_ORIGINAL, ATTENUATION_PATCHED)
  : THREE.ShaderChunk.lights_pars_begin;

/** True when the attenuation patch could be applied to this three.js version. */
export const LIGHT_PATCH_OK = LIGHTS_PARS_SCALE_FREE !== THREE.ShaderChunk.lights_pars_begin;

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

const VERTEX_LOG_DEPTH_FRAG = '// logarithmic depth is written per vertex (keeps the early depth test)';

/**
 * three.js writes logarithmic depth per fragment (gl_FragDepth), which disables the GPU's early
 * depth test: every hidden fragment behind a cavity wall (lungs, bones, skin, … all layers) then
 * runs the full tissue shader — measured 50–80 ms/frame inside the trachea vs ~8 ms when early-z
 * works. This patch writes the SAME logarithmic mapping per vertex instead and removes the
 * gl_FragDepth write. Chunk triangles are small relative to their distance (LOD), so the
 * interpolation error is ~1e-4 of the distance — far below the separation of distinct surfaces;
 * materials using three's own logarithmic depth stay compatible with it.
 */
export function patchVertexLogDepth(v: ChunkPatcher, f: ChunkPatcher): void {
  v.after('logdepthbuf_pars_vertex', VERTEX_LOG_DEPTH_PARS);
  v.after('logdepthbuf_vertex', VERTEX_LOG_DEPTH);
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
  if (uniforms) uniforms.uTsLightSoft = LIGHT_SOFT;
  const p = new ChunkPatcher(fragmentShader);
  p.replace('lights_pars_begin', LIGHTS_PARS_SCALE_FREE);
  if (!LIGHT_PATCH_OK) p.missing.push('lights_pars_begin:getDistanceAttenuation');
  return { src: p.src, missing: p.missing };
}
