/**
 * Shared uniforms of the physiology field (glsl.ts). One set of objects, merged into every tissue
 * program (render/tissueShader.ts) and micro-structure program (micro/microMaterials.ts), written
 * once per frame by Physio (index.ts).
 */
import * as THREE from 'three';
import { PH_ANCHORS, PH_BOXES } from './glsl';
import type { RestTable } from './restTable';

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
  /** Scan space (define PHYSIO_MAP): the rest map's table ũ − c (restTable.ts; RGBA16F, texelFetch only). */
  uPhMapT: { value: THREE.Data3DTexture | null };
  /** Scan space: the reference point in the table's node coordinates ((ref − o) / h), and 1 / h. */
  uPhMapO: { value: THREE.Vector4 };
  /** Scan space: the table's constant c (m). */
  uPhMapC: { value: THREE.Vector3 };
}

export const PHYSIO_UNIFORMS: PhysioUniforms = {
  uPhA: { value: new THREE.Vector4() },
  uPhB: { value: new THREE.Vector4() },
  uPhW: { value: new THREE.Vector4(-1, 0, -1, 0) },
  uPhRef: { value: new THREE.Vector3() },
  uPhP: { value: Array.from({ length: PH_ANCHORS }, () => new THREE.Vector3()) },
  uPhBox: { value: Array.from({ length: PH_BOXES }, () => new THREE.Vector3()) },
  uPhMapT: { value: null },
  uPhMapO: { value: new THREE.Vector4() },
  uPhMapC: { value: new THREE.Vector3() },
};

let mapTable: RestTable | null = null;

/** Upload the rest map's table (once per table; the previous texture is released). */
export function setMapTexture(T: RestTable | null): void {
  if (T === mapTable) return;
  mapTable = T;
  const U = PHYSIO_UNIFORMS;
  U.uPhMapT.value?.dispose();
  U.uPhMapT.value = null;
  if (!T) return;
  const tex = new THREE.Data3DTexture(T.half, T.n[0], T.n[1], T.n[2]);
  tex.format = THREE.RGBAFormat;
  tex.type = THREE.HalfFloatType;
  tex.internalFormat = 'RGBA16F';
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  U.uPhMapT.value = tex;
  U.uPhMapC.value.set(T.c[0], T.c[1], T.c[2]);
}
