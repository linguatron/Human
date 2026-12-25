/**
 * Messages between LodManager (main thread) and the mesher workers.
 */
import type { CNode, V3 } from '../sdf/types';
import type { GridBuffer } from '../sdf/grid';
import type { RestMapSpec } from '../sdf/restMap';
import type { LayerId } from '../anatomy/types';
import type { ChunkMeshData } from './chunkMesher';

/** Sent once per worker before any request. */
export interface InitMsg {
  type: 'init';
  layers: Partial<Record<LayerId, CNode | null>>;
  /** Per tissue CH floats: linear r, g, b, roughness, wetness, bump. */
  tissueChannels: Float32Array;
  /** Per tissue procedural pattern id. */
  tissuePatterns: Uint8Array;
  /** Per tissue colour variation (Anatomy.tissueVary). */
  tissueVary?: Float32Array;
  /** Thinnest wall of the anatomy (m): coarser chunks thicken walls to 2 cells (0 = off). */
  minThickness?: number;
  /** Outer body surface: lumen openings through it stay open on thickened chunks. */
  hull?: CNode | null;
  /** Solids thinner than this many cells are inflated in the sign grid (0 = off; see chunkMesher.ts). */
  inflateCells?: number;
  /** Fields whose extremes over each mesh's vertices are returned in mesh.occ (hull, lumen sets). */
  occFields?: CNode[];
  /** Sort faces into exposed / interior classes (hull + occFields 1…; see chunkMesher.ts). */
  exposure?: boolean;
  /**
   * Sampled SDF grids the trees reference by id (sdf/grid.ts gridBuffers): registered by the worker
   * before anything is evaluated. Sent once per worker, never inside a tree.
   */
  grids?: GridBuffer[];
  /** Rest maps of the trees' warp nodes (sdf/restMap.ts restMapSpecs), registered with the grids. */
  maps?: RestMapSpec[];
}

/** Mesh the cubic node [min, min + size]³ with `res` cells per edge, for each listed layer. */
export interface MeshRequest {
  type: 'mesh';
  id: number;
  min: V3;
  size: number;
  res: number;
  layers: LayerId[];
}

/** Drop queued requests (best effort; each request is still answered exactly once). */
export interface CancelMsg {
  type: 'cancel';
  ids: number[];
}

export type ToWorker = InitMsg | MeshRequest | CancelMsg;

export interface LayerResult {
  layer: LayerId;
  /** No surface in the node box (no mesh, no children needed). */
  empty: boolean;
  mesh: ChunkMeshData | null;
}

/** Answer to a MeshRequest (results empty when canceled or failed). */
export interface MeshResponse {
  type: 'result';
  id: number;
  res: number;
  results: LayerResult[];
  /** Worker time spent on this request (ms). */
  ms: number;
  canceled?: boolean;
  error?: string;
}

export type FromWorker = MeshResponse;

/** ArrayBuffers of a response, for zero-copy postMessage. */
export function transferables(r: MeshResponse): Transferable[] {
  const out: Transferable[] = [];
  for (const l of r.results) {
    const m = l.mesh;
    if (!m) continue;
    out.push(m.position.buffer, m.normal.buffer, m.color.buffer, m.mat.buffer, m.fiber.buffer, m.depth.buffer, m.open.buffer, m.index.buffer, m.classStart.buffer, m.bbox.buffer, m.sphere.buffer);
    if (m.occ) out.push(m.occ.buffer);
  }
  return out as Transferable[];
}
