/**
 * LRU cache of results of nodes that left the octree (merged away), so flying back re-uses them
 * instead of re-meshing. Bounded by bytes (CPU-side geometry memory) and by entry count (empty
 * results). Cached chunks give their GPU buffers back; they are re-uploaded when shown again.
 */
import type { ChunkMesh } from './chunkMesh';

export interface CachedResult {
  /** Resolution the result was meshed at (emptiness is valid at any resolution). */
  res: number;
  empty: boolean;
  chunk: ChunkMesh | null;
}

export class MeshCache {
  private readonly map = new Map<string, CachedResult>();
  private bytesUsed = 0;

  constructor(private readonly maxBytes: number, private readonly maxEntries = 60000) {}

  get bytes(): number {
    return this.bytesUsed;
  }

  get size(): number {
    return this.map.size;
  }

  /** Store (replacing and disposing any previous entry for the key). */
  put(key: string, r: CachedResult): void {
    const old = this.map.get(key);
    if (old) {
      this.map.delete(key);
      this.release(old, r.chunk);
    }
    if (r.chunk) {
      r.chunk.releaseGpu();
      this.bytesUsed += r.chunk.bytes;
    }
    this.map.set(key, r);
    this.evict();
  }

  /** Look at an entry without taking it (does not refresh its LRU position). */
  peek(key: string): CachedResult | undefined {
    return this.map.get(key);
  }

  /** Remove and return an entry (ownership of the chunk moves to the caller). */
  take(key: string): CachedResult | undefined {
    const r = this.map.get(key);
    if (!r) return undefined;
    this.map.delete(key);
    if (r.chunk) this.bytesUsed -= r.chunk.bytes;
    return r;
  }

  clear(): void {
    for (const r of this.map.values()) r.chunk?.dispose();
    this.map.clear();
    this.bytesUsed = 0;
  }

  private release(r: CachedResult, keep: ChunkMesh | null): void {
    if (!r.chunk) return;
    this.bytesUsed -= r.chunk.bytes;
    if (r.chunk !== keep) r.chunk.dispose();
  }

  private evict(): void {
    // Map iterates in insertion order → oldest first
    for (const [k, r] of this.map) {
      if (this.bytesUsed <= this.maxBytes && this.map.size <= this.maxEntries) break;
      this.map.delete(k);
      this.release(r, null);
    }
  }
}
