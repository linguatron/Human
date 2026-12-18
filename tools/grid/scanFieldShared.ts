/** Shared definitions of tools/grid/scanField.ts and its worker (tools/grid/meshSdfWorker.ts). */

/** Sub-sample fractions per cell axis (tools/grid/bake.ts with sub = 3: a / (sub + 1), a = 1…3). */
export const SUB = 3;
export const SUBS = [1 / 4, 2 / 4, 3 / 4];
/** Sub-points per cell / per brick. */
export const SUB3 = 27;
export const BRICK_SUB = 512 * SUB3;

export interface FieldJob {
  id: number;
  kind: 'lattice' | 'sub' | 'points';
  /** Lattice origin and spacing (lattice / sub jobs). */
  lo: [number, number, number];
  h: number;
  /** Brick coordinates (bi, bj, bk)… (lattice / sub jobs). */
  bricks?: Int32Array;
  /** Output float32 SharedArrayBuffer and the first element written. */
  out: SharedArrayBuffer;
  off: number;
  /** Closest-face output (int32 SharedArrayBuffer, same indexing as out; lattice jobs). */
  faces?: SharedArrayBuffer;
  /** Points job: float64 SharedArrayBuffer of x, y, z and the range [p0, p1) (out indexed by point). */
  pts?: SharedArrayBuffer;
  p0?: number;
  p1?: number;
}

const F32 = new Float32Array(1);
const U32 = new Uint32Array(F32.buffer);

/** The largest float32 ≤ v (finite v). */
export function f32Down(v: number): number {
  F32[0] = v;
  if (F32[0] <= v) return F32[0];
  // F32[0] > v: step one ulp towards −∞
  if (F32[0] > 0) U32[0]--;
  else if (F32[0] < 0) U32[0]++;
  else { U32[0] = 0x80000001; } // 0 > v (tiny negative): the smallest negative subnormal
  return F32[0];
}
