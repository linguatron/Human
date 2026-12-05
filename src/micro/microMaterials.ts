/**
 * Shared materials of micro-structure instances: vertex colours × instance tint, moist cell look.
 * Uses the scale-free light attenuation (the endoscope lamp sits micrometres away at cell scale) and
 * the same cavity occlusion as the tissue chunks (render/cavity.ts; per-instance `aDepth` = hull
 * depth of the instance, written by MicroSystem).
 */
import * as THREE from 'three';
import { bindLightUniforms, ChunkPatcher, LIGHTS_PARS_SCALE_FREE, LIGHT_PATCH_OK, patchVertexLogDepth, warnMissing } from '../render/shaderUtil';
import { CAVITY_FRAG_APPLY, CAVITY_FRAG_PARS, CAVITY_UNIFORMS, CAVITY_VERT_MAIN, CAVITY_VERT_PARS } from '../render/cavity';
// physiology animation: instances placed on the rest anatomy move with the tissue (d at their origin)
import { PHYSIO_VERT_INSTANCED, PHYSIO_VERT_PARS } from '../physio/glsl';
import { PHYSIO_UNIFORMS } from '../physio/uniforms';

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
    bindLightUniforms(shader.uniforms);
    Object.assign(shader.uniforms, CAVITY_UNIFORMS, PHYSIO_UNIFORMS);
    const v = new ChunkPatcher(shader.vertexShader);
    const f = new ChunkPatcher(shader.fragmentShader);
    v.after('common', CAVITY_VERT_PARS + PHYSIO_VERT_PARS);
    v.after('project_vertex', PHYSIO_VERT_INSTANCED + CAVITY_VERT_MAIN);
    f.after('common', CAVITY_FRAG_PARS);
    f.replace('lights_pars_begin', LIGHTS_PARS_SCALE_FREE);
    f.before('opaque_fragment', RIM + CAVITY_FRAG_APPLY);
    // same depth mapping as the tissue chunks (per-vertex logarithmic depth, early depth test)
    patchVertexLogDepth(v, f);
    shader.vertexShader = v.src;
    shader.fragmentShader = f.src;
    const missing = [...v.missing.map((x) => `vertex:${x}`), ...f.missing.map((x) => `fragment:${x}`)];
    if (!LIGHT_PATCH_OK) missing.push('lights_pars_begin:getDistanceAttenuation');
    warnMissing('micro', missing);
  };
  m.customProgramCacheKey = () => `micro-v3|${open ? 'open' : 'closed'}`;
  return m;
}
