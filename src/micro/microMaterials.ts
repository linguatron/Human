/**
 * Shared materials of micro-structure instances: vertex colours × instance tint, moist cell look.
 * Uses the scale-free light attenuation (the endoscope lamp sits micrometres away at cell scale).
 */
import * as THREE from 'three';
import { ChunkPatcher, LIGHT_SOFT, LIGHTS_PARS_SCALE_FREE, LIGHT_PATCH_OK, patchVertexLogDepth, warnMissing } from '../render/shaderUtil';

/** Subtle wet rim highlight so cells read as soft, moist bodies even in flat lamp light. */
const RIM = /* glsl */ `
{
  float mcRim = 1.0 - saturate( abs( dot( normal, geometryViewDir ) ) );
  outgoingLight += diffuseColor.rgb * ( mcRim * mcRim * 0.18 ) * ( reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + vec3( 0.02 ) );
}
`;

export function createMicroMaterial(open: boolean): THREE.MeshStandardMaterial {
  const m = new THREE.MeshStandardMaterial({
    name: open ? 'micro:open' : 'micro:closed',
    vertexColors: true,
    roughness: 0.38,
    metalness: 0,
    side: open ? THREE.DoubleSide : THREE.FrontSide,
  });
  m.onBeforeCompile = (shader) => {
    shader.uniforms.uTsLightSoft = LIGHT_SOFT;
    const v = new ChunkPatcher(shader.vertexShader);
    const f = new ChunkPatcher(shader.fragmentShader);
    f.replace('lights_pars_begin', LIGHTS_PARS_SCALE_FREE);
    f.before('opaque_fragment', RIM);
    // same depth mapping as the tissue chunks (per-vertex logarithmic depth, early depth test)
    patchVertexLogDepth(v, f);
    shader.vertexShader = v.src;
    shader.fragmentShader = f.src;
    const missing = [...v.missing.map((x) => `vertex:${x}`), ...f.missing.map((x) => `fragment:${x}`)];
    if (!LIGHT_PATCH_OK) missing.push('lights_pars_begin:getDistanceAttenuation');
    warnMissing('micro', missing);
  };
  m.customProgramCacheKey = () => `micro-v2|${open ? 'open' : 'closed'}`;
  return m;
}
