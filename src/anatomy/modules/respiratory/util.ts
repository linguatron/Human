/**
 * Small helpers for the respiratory module: seeded PRNG, vector shorthands, compiled-SDF probes.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import type { CNode } from '../../../sdf/types';
import { add, sub, mul, norm, len, dot, cross } from '../../../sdf/math';

export { add, sub, mul, norm, len, dot, cross };

/** Deterministic PRNG (mulberry32). Returns floats in [0, 1). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const NULL_RESOLVER = { tissue: () => 0, label: () => 0 };

/** Compile an authoring node for build-time point queries (inside tests, distance probes). */
export function probe(n: SdfNode): (p: V3) => number {
  const c: CNode = compile(n, NULL_RESOLVER);
  return (p: V3) => evalD(c, p[0], p[1], p[2]);
}

/** Point at parameter t along segment a→b. */
export const at = (a: V3, b: V3, t: number): V3 => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];

/** Mirror a point across X = 0. */
export const mxv = (p: V3): V3 => [-p[0], p[1], p[2]];

/** Rotate vector v around unit axis k by angle a (Rodrigues). */
export function rotate(v: V3, k: V3, a: number): V3 {
  const c = Math.cos(a), s = Math.sin(a);
  const kxv = cross(k, v);
  const kdv = dot(k, v);
  return [
    v[0] * c + kxv[0] * s + k[0] * kdv * (1 - c),
    v[1] * c + kxv[1] * s + k[1] * kdv * (1 - c),
    v[2] * c + kxv[2] * s + k[2] * kdv * (1 - c),
  ];
}

/** Angle between two vectors (radians). */
export function angleBetween(a: V3, b: V3): number {
  const c = dot(norm(a), norm(b));
  return Math.acos(Math.max(-1, Math.min(1, c)));
}

/** Any unit vector perpendicular to v. */
export function perp(v: V3): V3 {
  const n = norm(v);
  const h: V3 = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  return norm(cross(n, h));
}

/** Round to 0.1 µm to keep the generated JSON compact and stable. */
export const r7 = (x: number) => Math.round(x * 1e7) / 1e7;
export const rv = (p: V3): V3 => [r7(p[0]), r7(p[1]), r7(p[2])];
