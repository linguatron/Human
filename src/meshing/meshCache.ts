/**
 * LRU cache of results of nodes that left the octree (merged away), so flying back re-uses them
 * instead of re-meshing. Bounded by bytes (CPU-side geometry memory) and by entry count (empty
 * results). Cached chunks leave the scene at once and give their GPU buffers back a little later
 * (drain: within the LOD's per-frame time budget — a merge of a large subtree released hundreds of
 * buffers in one frame, 2–4 ms); they are re-uploaded when shown again, unless taken back before.
 *
 * Coarse results (`coarse`: the top levels of the octree — the same for every pose, and the most
 * expensive to mesh: 0.5–1.3 s of worker time per chunk in the abdomen) are evicted only after
 * every fine one, while they take at most COARSE_SHARE of the budget: a long flight through fine
 * detail does not push them out, and a teleport back to a region seen before finds them. The two
 * kinds are kept in separate LRU lists, so an eviction is O(1).
 */
import type { ChunkMesh } from './chunkMesh';

export interface CachedResult {
  /** Resolution the result was meshed at (emptiness is valid at any resolution). */
  res: number;
  empty: boolean;
  chunk: ChunkMesh | null;
  /** A coarse (top-level) result: evicted last (see the header). */
  coarse?: boolean;
}

/** Share of the byte budget that coarse results may keep against eviction. */
const COARSE_SHARE = 0.5;
/** Cached chunks whose GPU buffers may wait for drain(); beyond it they are freed regardless of time. */
const MAX_PENDING_GPU = 600;

export class MeshCache<Key = string> {
  /** Fine and coarse entries, each in LRU order (Map iteration order: oldest first). */
  private readonly fine = new Map<Key, CachedResult>();
  private readonly crs = new Map<Key, CachedResult>();
  private bytesUsed = 0;
  private coarseBytes = 0;
  private puts = 0;
  /** Cached chunks whose GPU buffers are still to be freed (see drain), oldest first. */
  private readonly gpu = new Set<ChunkMesh>();
  /**
   * Eviction cursors of the two lists (live Map iterators: they see later insertions and skip
   * deleted entries). Everything before a cursor has been evicted, so its next entry is the oldest.
   * A new iterator per eviction would scan the deleted entries V8 keeps at the front of the table
   * until it is rehashed: 10–50 µs per eviction once the cache is full — 5–9 ms in the frames that
   * merge large subtrees.
   */
  private fineIt: Iterator<[Key, CachedResult]> | null = null;
  private crsIt: Iterator<[Key, CachedResult]> | null = null;

  constructor(private readonly maxBytes: number, private readonly maxEntries = 60000) {}

  get bytes(): number {
    return this.bytesUsed;
  }

  get size(): number {
    return this.fine.size + this.crs.size;
  }

  /** Bytes held by coarse results. */
  get coarse(): number {
    return this.coarseBytes;
  }

  /** Changes with every put (an entry absent at one version is absent until the next). */
  get version(): number {
    return this.puts;
  }

  /** Cached chunks whose GPU buffers have not been freed yet. */
  get pendingGpu(): number {
    return this.gpu.size;
  }

  /** Store (replacing and disposing any previous entry for the key). */
  put(key: Key, r: CachedResult): void {
    this.puts++;
    const old = this.remove(key);
    if (old) this.release(old, r.chunk);
    if (r.chunk) {
      // out of the scene now; the GPU buffers go in drain()
      r.chunk.mesh.removeFromParent();
      r.chunk.inScene = false;
      this.gpu.add(r.chunk);
      this.bytesUsed += r.chunk.bytes;
      if (r.coarse) this.coarseBytes += r.chunk.bytes;
    }
    (r.coarse ? this.crs : this.fine).set(key, r);
    this.evict();
  }

  /** Look at an entry without taking it (does not refresh its LRU position). */
  peek(key: Key): CachedResult | undefined {
    return this.fine.get(key) ?? this.crs.get(key);
  }

  /** Remove and return an entry (ownership of the chunk moves to the caller). */
  take(key: Key): CachedResult | undefined {
    const r = this.remove(key);
    if (!r) return undefined;
    if (r.chunk) {
      this.bytesUsed -= r.chunk.bytes;
      if (r.coarse) this.coarseBytes -= r.chunk.bytes;
      // (taken back before its buffers were freed: shown again without a re-upload)
      this.gpu.delete(r.chunk);
    }
    return r;
  }

  /**
   * Free the GPU buffers of cached chunks, oldest first, for up to `ms` milliseconds (all beyond
   * MAX_PENDING_GPU regardless). Returns the time spent.
   */
  drain(ms: number, now: () => number): number {
    if (!this.gpu.size) return 0;
    const t0 = now();
    let t = t0;
    for (const c of this.gpu) {
      if (this.gpu.size <= MAX_PENDING_GPU && t - t0 >= ms) break;
      this.gpu.delete(c);
      c.releaseGpu();
      t = now();
    }
    return t - t0;
  }

  clear(): void {
    for (const m of [this.fine, this.crs]) {
      for (const r of m.values()) r.chunk?.dispose();
      m.clear();
    }
    this.gpu.clear();
    this.fineIt = this.crsIt = null;
    this.bytesUsed = 0;
    this.coarseBytes = 0;
  }

  /** Take the entry of `key` out of its list (no accounting). */
  private remove(key: Key): CachedResult | undefined {
    let r = this.fine.get(key);
    if (r) this.fine.delete(key);
    else {
      r = this.crs.get(key);
      if (r) this.crs.delete(key);
    }
    return r;
  }

  private release(r: CachedResult, keep: ChunkMesh | null): void {
    if (!r.chunk) return;
    this.bytesUsed -= r.chunk.bytes;
    if (r.coarse) this.coarseBytes -= r.chunk.bytes;
    if (r.chunk !== keep) {
      this.gpu.delete(r.chunk);
      r.chunk.dispose();
    }
  }

  private over(): boolean {
    return this.bytesUsed > this.maxBytes || this.size > this.maxEntries;
  }

  private evict(): void {
    // oldest first: fine results — coarse ones first only beyond their share, or when no fine is left
    while (this.over()) {
      const coarse = this.crs.size > 0 && (!this.fine.size || this.coarseBytes > COARSE_SHARE * this.maxBytes);
      const e = this.oldest(coarse);
      if (!e) return;
      (coarse ? this.crs : this.fine).delete(e[0]);
      this.release(e[1], null);
    }
  }

  /** The oldest entry of a list (see fineIt). */
  private oldest(coarse: boolean): [Key, CachedResult] | undefined {
    const m = coarse ? this.crs : this.fine;
    let it = coarse ? this.crsIt : this.fineIt;
    let e: [Key, CachedResult] | undefined;
    for (let pass = 0; pass < 2 && !e; pass++) {
      if (!it) it = m.entries();
      const r = it.next();
      if (r.done) it = null; // (exhausted: entries added since are found by a new cursor)
      else e = r.value;
    }
    if (coarse) this.crsIt = it;
    else this.fineIt = it;
    return e;
  }
}
