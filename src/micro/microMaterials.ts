/**
 * Materials of micro-structure instances: vertex colours × instance tint and one shader "look" per
 * family (microGlsl.ts) on top of MeshStandardMaterial. Uses the scale-free light attenuation (the
 * endoscope lamp sits micrometres away at cell scale) and the same cavity occlusion as the tissue
 * chunks (render/cavity.ts; per-instance `aDepth` = hull depth of the instance, written by
 * MicroSystem).
 */
import * as THREE from 'three';
import { bindLightUniforms, ChunkPatcher, LIGHT_REACH, LIGHT_SOFT, LIGHTS_PARS_SCALE_FREE, LIGHT_PATCH_OK, patchVertexLogDepth, warnMissing } from '../render/shaderUtil';
import { CAVITY_FRAG_APPLY, CAVITY_FRAG_PARS, CAVITY_UNIFORMS, CAVITY_VERT_MAIN, CAVITY_VERT_PARS } from '../render/cavity';
// physiology animation: instances placed on the rest anatomy move with the tissue (d at their origin)
import { PHYSIO_VERT_INSTANCED, physioVertPars } from '../physio/glsl';
import { PHYSIO_UNIFORMS } from '../physio/uniforms';
import { mosaicCap, type MicroLook, type ProtoDef } from './catalog';
import { ALVEOLUS } from './geometries';
import {
  alveolusGlsl, MC_FRAG_BEGIN, MC_FRAG_END, MC_FRAG_HAZE, MC_FRAG_LOOK, MC_FRAG_PARS, MC_FRAG_SHADE, MC_FRAG_SHADE_WALL, MC_LIGHT_PARS, MC_PLASMA,
  MC_VERT_DEPTH, MC_VERT_LOOK, MC_VERT_LOOK_PARS, MC_VERT_PARS, MC_VERT_PLACE,
} from './microGlsl';

/** Uniforms shared by all micro programs (MicroSystem sets them each frame). */
export const MICRO_UNIFORMS = {
  uMcTime: { value: 0 },
  /** Frame counter 0…7 (dissolve pattern). */
  uMcFrame: { value: 0 },
  /** Direction of the blood flow (world). */
  uMcAxis: { value: new THREE.Vector3(0, 0, 1) },
  /** Brightness of the light scattered in the plasma (headlamp on: 1). */
  uMcLamp: { value: 1 },
  /** Distance (m) at which the plasma has swallowed 63 % of a cell's light. */
  uMcHaze: { value: 1e-4 },
  /** Pixels per unit of size/distance (half the picture's height × focal length). */
  uMcPix: { value: 500 },
};

/** Uniforms of one prototype, set by MicroSystem (material.userData.micro). */
export interface MicroMaterialUniforms {
  /** Colour of the wall under the structures (linear). */
  uMcWall: { value: THREE.Color };
  /** The camera's place in units of size, modulo 64: patterns that run on from instance to instance. */
  uMcOrg: { value: THREE.Vector3 };
}

/** Looks that float in the blood: they fade into the plasma instead of the scene's fog. */
const IN_PLASMA: ReadonlySet<MicroLook> = new Set<MicroLook>(['blood', 'cell', 'platelet']);

export function createMicroMaterial(open: boolean, def?: Pick<ProtoDef, 'look' | 'size' | 'grain' | 'root' | 'variant' | 'mosaic'>): THREE.MeshStandardMaterial {
  const look: MicroLook = def?.look ?? 'tissue';
  const plasma = IN_PLASMA.has(look);
  const m = new THREE.MeshStandardMaterial({
    name: `micro:${look}${open ? ':open' : ''}`,
    // (a mosaic is white and has no attribute slot left: 16 with the neighbours' planes)
    vertexColors: !def?.mosaic,
    roughness: 0.4,
    metalness: 0,
    side: open ? THREE.DoubleSide : THREE.FrontSide,
    fog: !plasma,
  });
  const own: MicroMaterialUniforms = { uMcWall: { value: new THREE.Color(0.5, 0.2, 0.17) }, uMcOrg: { value: new THREE.Vector3() } };
  m.userData.micro = own;
  m.onBeforeCompile = (shader) => {
    bindLightUniforms(shader.uniforms);
    Object.assign(shader.uniforms, CAVITY_UNIFORMS, PHYSIO_UNIFORMS, MICRO_UNIFORMS, own, {
      uMcSize: { value: def?.size ?? 1 },
      uMcSoft: LIGHT_SOFT,
      uMcNearK: { value: plasma ? 26 : 12 },
      uMcReach: LIGHT_REACH,
      uMcCap: { value: new THREE.Vector2(...mosaicCap(def?.mosaic)) },
      uMcShare: { value: def?.variant ?? 0 },
      uMcBias: { value: look === 'alveoli' ? new THREE.Vector2(0.2, 0.035) : look === 'villi' ? new THREE.Vector2(0.32, 0.05) : new THREE.Vector2(0.1, 0.01) },
      uMcRoot: { value: new THREE.Vector2(...(def?.root ?? [-0.1, 0.35])) },
      uMcGrain: { value: new THREE.Vector4(...(def?.grain ?? [9, 0.012, 1, 1])) },
    });
    const v = new ChunkPatcher(shader.vertexShader);
    const f = new ChunkPatcher(shader.fragmentShader);
    v.after('common', CAVITY_VERT_PARS + physioVertPars() + MC_VERT_PARS + (MC_VERT_LOOK_PARS[look] ?? '') + (look === 'alveoli' ? alveolusGlsl(ALVEOLUS) : ''));
    v.after('beginnormal_vertex', `vec3 mcPos = position;\nvMcP = position;\nvMcS = aSeed;\nvMcC = vec4( 0.0 );\n${MC_VERT_LOOK[look]}`);
    v.after('begin_vertex', 'transformed = mcPos;');
    v.after('project_vertex', PHYSIO_VERT_INSTANCED + CAVITY_VERT_MAIN + MC_VERT_PLACE);
    f.after('common', CAVITY_FRAG_PARS + 'uniform vec4 uMcGrain;\n' + MC_FRAG_PARS + (plasma ? MC_PLASMA : ''));
    f.replace('lights_pars_begin', LIGHTS_PARS_SCALE_FREE);
    f.after('lights_physical_pars_fragment', MC_LIGHT_PARS);
    f.after('normal_fragment_maps', MC_FRAG_BEGIN + MC_FRAG_LOOK[look] + (plasma ? MC_FRAG_SHADE : MC_FRAG_SHADE_WALL));
    f.before('opaque_fragment', MC_FRAG_END + (plasma ? MC_FRAG_HAZE : '') + CAVITY_FRAG_APPLY);
    // same depth mapping as the tissue chunks (per-vertex logarithmic depth, early depth test)
    patchVertexLogDepth(v, f, plasma ? '' : MC_VERT_DEPTH);
    shader.vertexShader = v.src;
    shader.fragmentShader = f.src;
    const missing = [...v.missing.map((x) => `vertex:${x}`), ...f.missing.map((x) => `fragment:${x}`)];
    if (!LIGHT_PATCH_OK) missing.push('lights_pars_begin:getDistanceAttenuation');
    warnMissing('micro', missing);
  };
  // (size and grain are uniforms: prototypes of one look share a program)
  m.customProgramCacheKey = () => `micro-v6|${look}|${open ? 'open' : 'closed'}`;
  return m;
}
