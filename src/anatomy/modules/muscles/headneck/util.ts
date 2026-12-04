/**
 * Helpers for the head and neck muscles (left side authored, mirrored by the caller).
 */
import type { SdfNode, V3 } from '../../../../sdf/types';
import * as S from '../../../../sdf/build';
import { frame, cross, norm, sub, add, mul, lerp } from '../../../../sdf/math';
import { brainEnvelope } from '../../../landmarks';
import { BLOBS, TUBES as TUBE_ROWS } from './plates';
import { STRIPS, TUBES, stripK } from './strips';

export { add, sub, mul, norm, lerp, cross };

export const MUSCLE = 'muscle';
export const TENDON = 'tendon';
/** Tissue of flat tendinous sheets (defined by the muscles module, ../labels.ts MUSCLE_TISSUES). */
export const APONEUROSIS = 'aponeurosis';

/** Left-side belly of a strip: its baked blobs (flat ellipsoids, plates.ts) smooth-blended. */
export function stripL(id: string, t = MUSCLE): SdfNode | null {
  const st = STRIPS.find((s) => s.id === id);
  if (!st) throw new Error(`headneck: no strip '${id}'`);
  const rows = BLOBS[id];
  if (!rows?.length) return null;
  const ell = (r: number[]) => {
    const ex: V3 = [r[3], r[4], r[5]], ey: V3 = [r[6], r[7], r[8]];
    return S.ellipsoid([r[0], r[1], r[2]], [r[9], r[10], r[11]], { m: frame(ex, ey, cross(ex, ey)), t, l: st.key });
  };
  return rows.length === 1 ? ell(rows[0]) : S.smooth(stripK(st), ...rows.map(ell));
}

/** A deep round muscle (baked tube, plates.ts), mirrored to both sides. */
export function tube(id: string): SdfNode | null {
  const sp = TUBES.find((s) => s.id === id);
  if (!sp) throw new Error(`headneck: no tube '${id}'`);
  const rows = TUBE_ROWS[id];
  if (!rows || rows.length < 2) return null;
  return S.bilateral(S.tube(rows.map((r) => [r[0], r[1], r[2]] as V3), rows.map((r) => r[3]), { t: sp.tissue ?? MUSCLE, l: sp.key }));
}

/** A strap / sheet muscle, mirrored to both sides unless the strip is a midline ring. */
export function strip(id: string, t = MUSCLE): SdfNode | null {
  const st = STRIPS.find((s) => s.id === id);
  const n = stripL(id, t);
  if (!n) return null;
  return st?.mirror === false ? n : S.bilateral(n);
}

/**
 * Epicranial sheet: the level set band of the shared brain envelope between `r0` and `r1` (the skull vault
 * is offset(envelope, 8.5 mm), the scalp offset(envelope, 14.5 mm): a band ending ≤ 9.5 mm stays ≥ 1 mm
 * under the 4 mm skin shell), cut to a region.
 */
export function envSheet(r0: number, r1: number, region: SdfNode, t: string, l: string): SdfNode {
  return S.tag(S.inter(S.shell(S.offset(brainEnvelope(), (r0 + r1) / 2), (r1 - r0) / 2), region), t, l);
}

/** Half-space solid on the side of `p0` towards −n (dot(p − p0, n) < 0). */
export function half(n: V3, p0: V3): SdfNode {
  const u = norm(n);
  return S.plane(u, u[0] * p0[0] + u[1] * p0[1] + u[2] * p0[2]);
}

/** Flat oriented ellipsoid: `along` = long axis, `normal` = thickness axis. */
export function slab(c: V3, along: V3, normal: V3, r: V3, t: string, l: string): SdfNode {
  const ey = norm(along);
  const ez0 = norm(normal);
  const ez = norm(sub(ez0, mul(ey, ey[0] * ez0[0] + ey[1] * ez0[1] + ey[2] * ez0[2])));
  const ex = cross(ey, ez);
  return S.ellipsoid(c, r, { m: frame(ex, ey, ez), t, l });
}
