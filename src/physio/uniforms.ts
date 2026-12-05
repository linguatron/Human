/**
 * Shared uniforms of the physiology field (glsl.ts). One set of objects, merged into every tissue
 * program (render/tissueShader.ts) and micro-structure program (micro/microMaterials.ts), written
 * once per frame by Physio (index.ts).
 */
import * as THREE from 'three';
import { PH_ANCHORS, PH_BOXES } from './glsl';

export interface PhysioUniforms {
  [key: string]: { value: unknown };
  /** cv, ca, bd, ao */
  uPhA: { value: THREE.Vector4 };
  /** br, avc, so, on (0 = nothing evaluated) */
  uPhB: { value: THREE.Vector4 };
  /** oesophageal wave centre, amplitude; antral wave centre, amplitude */
  uPhW: { value: THREE.Vector4 };
  /** Reference point (float32 values) near the camera's rest position. */
  uPhRef: { value: THREE.Vector3 };
  /** Anchors − reference. */
  uPhP: { value: THREE.Vector3[] };
  /** Support boxes − reference (min, max per component; 0 = union). */
  uPhBox: { value: THREE.Vector3[] };
}

export const PHYSIO_UNIFORMS: PhysioUniforms = {
  uPhA: { value: new THREE.Vector4() },
  uPhB: { value: new THREE.Vector4() },
  uPhW: { value: new THREE.Vector4(-1, 0, -1, 0) },
  uPhRef: { value: new THREE.Vector3() },
  uPhP: { value: Array.from({ length: PH_ANCHORS }, () => new THREE.Vector3()) },
  uPhBox: { value: Array.from({ length: PH_BOXES }, () => new THREE.Vector3()) },
};
