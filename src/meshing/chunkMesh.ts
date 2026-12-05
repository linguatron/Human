/**
 * Main-thread wrapper of one meshed (node, layer): a THREE.Mesh whose index buffer keeps the core
 * faces first and packs only the skirt classes currently needed behind them (single draw call).
 *
 * Attribute contract with render/materials.ts (every chunk mesh of every layer has all of them):
 *   position  vec3  LOCAL to the node min corner (mesh.position = node min; world = min + position)
 *   normal    vec3  unit SDF gradient, pointing out of the solid (direction of increasing distance)
 *   color     vec3  tissue colour, linear RGB
 *   aMat      vec4  roughness, wetness, bump, patternId (tissue procedural pattern)
 *   aFiber    vec4  (4 unsigned bytes, not normalized) muscle-fibre records of the vertex (the
 *                   renderer's fibre table, sdf/fiber.ts): id lo = x + 256·y, hi = lo + z (z = 0: one
 *                   record), w/255 = weight of hi (crossfade near a boundary; chunkMesher.ts
 *                   encodeFiberPair). lo = 0: none (fibre relief along world Y; also the WebGL default
 *                   when missing). Only on chunks with a record (ChunkMeshData.fibers): they draw
 *                   with the layer material's fibre twin (render/fiberTable.ts useFiberTwin)
 *   aDepth    float signed distance from the vertex to the body hull (Anatomy.hull) in metres:
 *                   negative inside the body, ≈ 0 on the skin surface, −SKIN_T on the inner side of
 *                   the skin shell; exact within ±DEPTH_CAP (0.05 m) and clamped to ±DEPTH_CAP
 *                   (so ≤ −0.05 = "at least 5 cm deep", +0.05 = "at least 5 cm outside", e.g. the
 *                   lumen openings 3–5 mm outside the skin show small positive values). Meshes built
 *                   without a hull get +DEPTH_CAP everywhere. Interpolated linearly across triangles.
 *   aOpen     float 2 + clamp(n · ĝ, −1, 1): n = the vertex normal, ĝ = the unit gradient of the body
 *                   hull at the vertex (outwards, away from the body). 3 = facing out like the skin,
 *                   1 = facing into the body (e.g. the floor of a nostril seen from outside), 2 =
 *                   sideways; exactly 2 where aDepth is at ±DEPTH_CAP, without a hull, where the
 *                   gradient is degenerate, and where the renderer cannot use it (chunkMesher.ts
 *                   OPEN_SURFACE): on and outside the hull (aDepth > −2 µm: the orientation term is
 *                   faded in with the depth below the hull) and on vertices used only by interior
 *                   faces (drawn only without the occlusion model: behind the opaque skin, or with
 *                   the skin hidden / in X-ray, when the hull term is off). The +2 offset lets the
 *                   shader tell a missing attribute (WebGL default 0) from a present one: aOpen <
 *                   0.5 = "absent". The same value at a
 *                   point on every LOD level (fixed tap distance, chunkMesher.ts OPEN_EPS).
 * Index: Uint16 (≤ 65535 vertices) or Uint32; the core faces first, then the skirt classes in use
 * (see setClasses). Chunks of the glass layer draw their skirts too (LodManager noSkirts: watertight
 * seams), so its draws overlap by up to a cell along LOD seams; the renderer keeps one surface per
 * pixel (depth prepass, render/materials.ts). Other transparent materials (X-ray skin) are drawn
 * without skirts unless their material sets `userData.seamOverlap = true`.
 */
import * as THREE from 'three';
import type { LayerId } from '../anatomy/types';
import { FACE_CLASSES, INTERIOR, type ChunkMeshData } from './chunkMesher';
import { hasFiberRecords, useFiberTwin } from '../render/fiberTable';

export { DEPTH_CAP, OPEN_NONE } from './chunkMesher';

/**
 * Draw order of the chunks of the solid layers: before every other object of the scene at the default
 * order 0 (micro-structures, ...), so that the hardware occlusion queries, issued right after them
 * (occlusionQuery.ts QUERY_RENDER_ORDER), test against the depth of the anatomy only — a chunk hidden
 * behind a micro-structure that then vanishes is never culled by a stale result. (Glass: 1, drawn
 * with the transparent objects.)
 */
export const CHUNK_RENDER_ORDER = -1;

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
  /** Currently drawn skirt classes (bit k = class k) and interior flag; −1 before the first setClasses. */
  private classMask = -1;
  private interior = false;
  /** Index count of the exposed core faces (always drawn, at the start of the index buffer). */
  private readonly coreCount: number;
  private readonly classStart: Uint32Array;
  /** Pristine copy of the index buffer after the exposed core (index classes 1 … INDEX_CLASSES − 1). */
  private readonly tail: Uint16Array | Uint32Array;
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
    g.setAttribute('aDepth', new THREE.BufferAttribute(data.depth, 1));
    g.setAttribute('aOpen', new THREE.BufferAttribute(data.open, 1));
    // muscle-fibre records: only chunks that have some (drawn with the layer's fibre twin, below)
    const fibers = data.fibers ?? hasFiberRecords(data.fiber, data.vertexCount);
    if (fibers) g.setAttribute('aFiber', new THREE.BufferAttribute(data.fiber, 4));
    this.indexAttr = new THREE.BufferAttribute(data.index, 1);
    g.setIndex(this.indexAttr);
    const b = data.bbox, s = data.sphere;
    g.boundingBox = new THREE.Box3(new THREE.Vector3(b[0], b[1], b[2]), new THREE.Vector3(b[3], b[4], b[5]));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(s[0], s[1], s[2]), s[3]);
    this.geometry = g;
    this.classStart = data.classStart;
    this.coreCount = data.classStart[1];
    this.tail = data.index.slice(this.coreCount);
    this.res = res;
    this.occ = data.occ ?? null;
    this.vertexCount = data.vertexCount;
    this.bytes = data.position.byteLength + data.normal.byteLength + data.color.byteLength + data.mat.byteLength +
      (fibers ? data.fiber.byteLength : 0) + data.depth.byteLength + data.open.byteLength + data.index.byteLength + this.tail.byteLength + 512;

    const m = new THREE.Mesh(g, material);
    if (fibers) useFiberTwin(m);
    m.position.set(min[0], min[1], min[2]);
    m.matrixAutoUpdate = false;
    m.updateMatrix();
    m.frustumCulled = true;
    m.renderOrder = layer === 'glass' ? 1 : CHUNK_RENDER_ORDER;
    m.name = `lod:${layer}`;
    m.userData.layer = layer;
    this.mesh = m;
    this.setClasses(0, true);
  }

  /** Triangles currently drawn. */
  get triangles(): number {
    return this.geometry.drawRange.count / 3;
  }

  /** Triangles of the core faces (without skirts); exposed ones only unless `interior`. */
  coreTriangles(interior = true): number {
    const cs = this.classStart;
    return (cs[1] + (interior ? cs[INTERIOR + 1] - cs[INTERIOR] : 0)) / 3;
  }

  /**
   * Draw the exposed core faces plus the skirt classes in `mask` (bit k = class k, k = 1..7), and the
   * interior faces of those classes too when `interior` (see chunkMesher.ts, "exposure").
   */
  setClasses(mask: number, interior: boolean): void {
    mask &= 0xfe;
    if (mask === this.classMask && interior === this.interior) return;
    this.classMask = mask;
    this.interior = interior;
    const idx = this.indexAttr.array as Uint16Array | Uint32Array;
    const cs = this.classStart, base = this.coreCount, tail = this.tail;
    let w = base;
    const copy = (c: number): void => {
      const a = cs[c] - base, b = cs[c + 1] - base;
      if (b > a) {
        idx.set(tail.subarray(a, b), w);
        w += b - a;
      }
    };
    if (interior) copy(INTERIOR);
    for (let k = 1; k < FACE_CLASSES; k++) {
      if (!((mask >> k) & 1)) continue;
      copy(k);
      if (interior) copy(INTERIOR + k);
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
