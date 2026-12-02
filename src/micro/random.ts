/**
 * Deterministic hashing / random numbers for stable (world-anchored) micro-structure placement.
 */

/** 32-bit integer hash of up to 4 integers (xxhash-like avalanche). */
export function hash4(a: number, b: number, c: number, d = 0): number {
  let h = 0x9e3779b1 ^ Math.imul(a | 0, 0x85ebca77);
  h = Math.imul(h ^ (h >>> 15), 0xc2b2ae3d);
  h ^= Math.imul(b | 0, 0x27d4eb2f);
  h = Math.imul(h ^ (h >>> 13), 0x165667b1);
  h ^= Math.imul(c | 0, 0xd3a2646c);
  h = Math.imul(h ^ (h >>> 16), 0xfd7046c5);
  h ^= Math.imul(d | 0, 0xb55a4f09);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca77);
  h ^= h >>> 13;
  return h >>> 0;
}

/** Small fast PRNG (mulberry32). Returns floats in [0,1). */
export class Rng {
  private s: number;
  constructor(seed: number) {
    this.s = seed >>> 0;
  }
  next(): number {
    let t = (this.s = (this.s + 0x6d2b79f5) >>> 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  /** Uniform in [a,b). */
  range(a: number, b: number): number {
    return a + (b - a) * this.next();
  }
  /** Symmetric in (-a, a). */
  sym(a: number): number {
    return (this.next() * 2 - 1) * a;
  }
}

/** Uniform random unit vector from two uniforms. */
export function unitVector(u: number, v: number, out: number[] = [0, 0, 0]): number[] {
  const z = u * 2 - 1;
  const r = Math.sqrt(Math.max(0, 1 - z * z));
  const a = v * Math.PI * 2;
  out[0] = r * Math.cos(a); out[1] = r * Math.sin(a); out[2] = z;
  return out;
}
