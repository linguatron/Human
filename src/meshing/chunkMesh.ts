/**
 * Main-thread wrapper of one meshed (node, layer): a THREE.Mesh whose index buffer keeps the core
 * faces first and packs only the skirt classes currently needed behind them (single draw call).
 *
 * Attribute contract with render/materials.ts: position (local; mesh.position = node min),
 * normal, color (linear RGB), aMat (roughness, wetness, bump, patternId).
 */
import * as THREE from 'three';
import type { LayerId } from '../anatomy/types';
import { FACE_CLASSES, type ChunkMeshData } from './chunkMesher';

/** For a 7-bit set of differing +neighbours (bit o = offset o ∈ 1..7, o = x | y<<1 | z<<2) → class mask. */
export const CLASSES_FOR_DIFF: Uint8Array = (() => {
  const t = new Uint8Array(256);
  for (let diff = 0; diff < 256; diff++) {
    let m = 0;
    for (let k = 1; k < FACE_CLASSES; k++)
      for (let o = 1; o < FACE_CLASSES; o++)
        if ((diff >> o) & 1 && (o & ~k) === 0) { m |= 1 << k; break; }
    t[diff] = m;
  }
  return t;
})();

export class ChunkMesh {
  readonly mesh: THREE.Mesh;
  readonly geometry: THREE.BufferGeometry;
  readonly bytes: number;
  readonly res: number;
  readonly vertexCount: number;
  /** Currently drawn skirt classes (bit k = class k); −1 before the first setClasses. */
  private classMask = -1;
  private readonly coreCount: number;
  private readonly classStart: Uint32Array;
  /** Pristine copy of the skirt part of the index buffer (classes 1..7 in order). */
  private readonly skirt: Uint16Array | Uint32Array;
  private readonly indexAttr: THREE.BufferAttribute;
  /** Occlusion statistics of the vertices (see ChunkMeshData.occ). */
  readonly occ: Float32Array | null;
  /** Book-keeping for LodManager. */
  shownFrame = -1;
  inScene = false;

  constructor(data: ChunkMeshData, min: ArrayLike<number>, res: number, readonly layer: LayerId, material: THREE.Material) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(data.position, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(data.normal, 3));
    g.setAttribute('color', new THREE.BufferAttribute(data.color, 3));
    g.setAttribute('aMat', new THREE.BufferAttribute(data.mat, 4));
    this.indexAttr = new THREE.BufferAttribute(data.index, 1);
    g.setIndex(this.indexAttr);
    const b = data.bbox, s = data.sphere;
    g.boundingBox = new THREE.Box3(new THREE.Vector3(b[0], b[1], b[2]), new THREE.Vector3(b[3], b[4], b[5]));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(s[0], s[1], s[2]), s[3]);
    this.geometry = g;
    this.classStart = data.classStart;
    this.coreCount = data.classStart[1];
    this.skirt = data.index.slice(this.coreCount);
    this.res = res;
    this.occ = data.occ ?? null;
    this.vertexCount = data.vertexCount;
    this.bytes = data.position.byteLength + data.normal.byteLength + data.color.byteLength + data.mat.byteLength +
      data.index.byteLength + this.skirt.byteLength + 512;

    const m = new THREE.Mesh(g, material);
    m.position.set(min[0], min[1], min[2]);
    m.matrixAutoUpdate = false;
    m.updateMatrix();
    m.frustumCulled = true;
    m.renderOrder = layer === 'glass' ? 1 : 0;
    m.name = `lod:${layer}`;
    m.userData.layer = layer;
    this.mesh = m;
    this.setClasses(0);
  }

  /** Triangles currently drawn. */
  get triangles(): number {
    return this.geometry.drawRange.count / 3;
  }

  /** Triangles of the core faces (without skirts). */
  get coreTriangles(): number {
    return this.coreCount / 3;
  }

  /** Draw the core plus the skirt classes in `mask` (bit k = class k, k = 1..7). */
  setClasses(mask: number): void {
    mask &= 0xfe;
    if (mask === this.classMask) return;
    this.classMask = mask;
    const idx = this.indexAttr.array as Uint16Array | Uint32Array;
    const cs = this.classStart, base = this.coreCount;
    let w = base;
    for (let k = 1; k < FACE_CLASSES; k++) {
      if (!((mask >> k) & 1)) continue;
      const a = cs[k] - base, b = cs[k + 1] - base;
      if (b > a) {
        idx.set(this.skirt.subarray(a, b), w);
        w += b - a;
      }
    }
    if (w > base) {
      this.indexAttr.clearUpdateRanges();
      this.indexAttr.addUpdateRange(base, w - base);
      this.indexAttr.needsUpdate = true;
    }
    this.geometry.setDrawRange(0, w);
  }

  /**
   * Free the GPU buffers but keep the CPU-side arrays (cached chunks): three.js uploads them again
   * the next time the mesh is drawn.
   */
  releaseGpu(): void {
    this.mesh.removeFromParent();
    this.inScene = false;
    this.geometry.dispose();
  }

  dispose(): void {
    this.releaseGpu();
  }
}
