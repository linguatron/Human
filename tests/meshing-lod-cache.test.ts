import { describe, it, expect } from 'vitest';
import * as THREE from 'three';
import { MeshCache } from '../src/meshing/meshCache';
import type { ChunkMesh } from '../src/meshing/chunkMesh';

/** A stand-in for a chunk: bytes, a mesh in a group, GPU release / dispose counters. */
function chunk(bytes: number, group?: THREE.Group): ChunkMesh & { gpuFreed: number; disposed: number } {
  const mesh = new THREE.Mesh();
  group?.add(mesh);
  const c = {
    mesh, bytes, inScene: !!group, gpuFreed: 0, disposed: 0,
    releaseGpu() { this.mesh.removeFromParent(); this.inScene = false; this.gpuFreed++; },
    dispose() { this.releaseGpu(); this.disposed++; },
  };
  return c as unknown as ChunkMesh & { gpuFreed: number; disposed: number };
}

describe('MeshCache', () => {
  it('evicts fine results first, coarse ones only beyond their share, in O(1) per eviction', () => {
    const cache = new MeshCache(1000);
    // coarse results first (oldest), then a long run of fine ones
    const coarse = [0, 1, 2, 3].map((i) => { const c = chunk(100); cache.put('c' + i, { res: 8, empty: false, chunk: c, coarse: true }); return c; });
    for (let i = 0; i < 50; i++) cache.put('f' + i, { res: 8, empty: false, chunk: chunk(100) });
    expect(cache.bytes).toBeLessThanOrEqual(1000);
    // every coarse result is still there (400 ≤ half the budget), the oldest fine ones went
    for (let i = 0; i < 4; i++) expect(cache.peek('c' + i)?.chunk).toBe(coarse[i]);
    expect(cache.peek('f0')).toBeUndefined();
    expect(cache.peek('f49')).toBeTruthy();
    // coarse beyond their share: the oldest coarse go
    for (let i = 4; i < 9; i++) cache.put('c' + i, { res: 8, empty: false, chunk: chunk(100), coarse: true });
    expect(cache.coarse).toBeLessThanOrEqual(1000);
    expect(cache.bytes).toBeLessThanOrEqual(1000);
    expect(cache.peek('c8')).toBeTruthy();
    // entry count bound (empty results) without quadratic scans — of the coarse entries kept at the
    // front, or of the deleted entries a Map keeps until it is rehashed: 300k puts over a 20k cap
    // (timed against the same puts without evictions: a fresh iterator per eviction was ~100× slower)
    const fill = (cap: number): [MeshCache, number] => {
      const c = new MeshCache(1e9, cap);
      for (let i = 0; i < 50; i++) c.put('k' + i, { res: 8, empty: false, chunk: chunk(10), coarse: true });
      const t0 = performance.now();
      for (let i = 0; i < 300000; i++) c.put('e' + i, { res: 8, empty: true, chunk: null });
      return [c, performance.now() - t0];
    };
    const [, tFree] = fill(1e9);
    const [small, tEvict] = fill(20000);
    expect(tEvict).toBeLessThan(5 * tFree + 100);
    expect(small.size).toBeLessThanOrEqual(20000);
    expect(small.peek('k0')).toBeTruthy();
    expect(small.peek('e' + (300000 - 19000))).toBeTruthy();
    expect(small.peek('e' + (300000 - 21000))).toBeUndefined();
  });

  it('cached chunks leave the scene at once and free their GPU buffers in drain(), within its time', () => {
    const group = new THREE.Group();
    const cache = new MeshCache(1e9);
    const cs = Array.from({ length: 20 }, () => chunk(10, group));
    cs.forEach((c, i) => cache.put('k' + i, { res: 8, empty: false, chunk: c }));
    expect(group.children.length).toBe(0);
    expect(cs.every((c) => !c.inScene)).toBe(true);
    expect(cs.every((c) => c.gpuFreed === 0)).toBe(true);
    expect(cache.pendingGpu).toBe(20);
    // taken back before the drain: no release (shown again without a re-upload)
    const back = cache.take('k3')!;
    expect(back.chunk).toBe(cs[3]);
    expect(cache.pendingGpu).toBe(19);
    // a clock that advances 1 ms per call: a 3 ms drain frees a few, oldest first
    let t = 0;
    const clock = (): number => t++;
    const spent = cache.drain(3, clock);
    expect(spent).toBeLessThanOrEqual(4);
    const freed = cs.filter((c) => c.gpuFreed > 0).length;
    expect(freed).toBeGreaterThan(0);
    expect(freed).toBeLessThan(19);
    expect(cs[0].gpuFreed).toBe(1);
    // the rest in later frames; the chunk taken back is never released by the cache
    for (let i = 0; i < 20 && cache.pendingGpu; i++) cache.drain(3, clock);
    expect(cache.pendingGpu).toBe(0);
    expect(cs[3].gpuFreed).toBe(0);
    expect(cs.filter((c, i) => i !== 3).every((c) => c.gpuFreed === 1 && c.disposed === 0)).toBe(true);
    // eviction / clear dispose the chunks (pending or not)
    cache.put('x', { res: 8, empty: false, chunk: cs[3] });
    cache.clear();
    expect(cs[3].disposed).toBe(1);
    expect(cache.pendingGpu).toBe(0);
  });
});
