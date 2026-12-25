/**
 * Spinal cord (foramen magnum → conus medullaris at L1) with cervical and lumbar enlargements,
 * filum terminale, cauda equina, paired spinal nerve roots with dorsal-root ganglia leaving through
 * the intervertebral foramina, and the sympathetic trunks along the vertebral bodies.
 * Exit points are exported so nerves.ts can continue them into plexuses / intercostal nerves.
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import { catmullRom } from '../../../sdf/math';
import { VERTEBRAE, spinalCordPath } from '../../landmarks';
import { add, mul, lerp, mxp } from '../skeleton/util';
import { canalCenter, foramenPoint, vertFrame, sacralCanal, sacralRootPath, SACRAL, COCCYX, CANAL_CLEAR } from '../skeleton/spine';

const NERVE = 'nerve';

/** Cord radius at each spinalCordPath() point (FM, C1..L1). */
const CORD_R = [0.0058, 0.0056, 0.0055, 0.0057, 0.0062, 0.0065, 0.0066, 0.0064, 0.0058, 0.0050, 0.0048, 0.0047, 0.0047,
  0.0047, 0.0047, 0.0047, 0.0048, 0.0050, 0.0054, 0.0052, 0.0030];

/** Conus tip (≈ L1/L2 disc level). */
export function conusTip(): V3 {
  return lerp(canalCenter(19), canalCenter(20), 0.55);
}

export interface Exit {
  /** Segment name, e.g. 'C5', 'T3', 'L4', 'S2'. */
  name: string;
  /** End point of the short spinal nerve stub outside the foramen (left side). */
  end: V3;
  /** Direction the stub points (left side). */
  dir: V3;
}

/** Spinal nerve exits (left side): C2–C8, T1–T12, L1–L5 via intervertebral foramina, S1–S4 via sacral foramina. */
export function nerveExits(): Exit[] {
  const out: Exit[] = [];
  const names = ['C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9', 'T10', 'T11', 'T12',
    'L1', 'L2', 'L3', 'L4', 'L5'];
  for (let i = 0; i < 24; i++) {
    const F = vertFrame(i);
    const p = foramenPoint(i).p;
    const end = add(add(p, mul(F.ex, 0.030)), mul(F.ez, i >= 19 ? 0.004 : 0.003));
    out.push({ name: names[i], end, dir: add(mul(F.ex, 0.93), mul(F.ez, 0.37)) });
  }
  for (let j = 0; j < 4; j++) {
    const s = SACRAL[j];
    const x = Math.max(0.0105, s.rx * 0.62 + 0.0035);
    out.push({ name: `S${j + 1}`, end: [x + 0.012, s.c[1] - s.h - 0.003, s.c[2] + s.rz + 0.008], dir: [0.6, -0.2, 0.75] });
  }
  return out;
}

/** Roots that no nerve continues (nerves.ts): their stubs run out to a point instead of ending as cut rods. */
const LOOSE = new Set(['C2', 'C3', 'C4', 'L1', 'S4']);
const TIP = 0.0002;

function cord(): SdfNode {
  const P = spinalCordPath();
  const pts = [...P, conusTip()];
  const r = [...CORD_R.slice(0, P.length), 0.0012];
  const C = catmullRom(pts, 3);
  const R = catmullRom(r.map((v) => [v, 0, 0] as V3), 3).map((v) => v[0]);
  const sideA = S.tube(C.map((p) => add(p, [0.0011, 0, 0])), R.map((v) => v * 0.86));
  const sideB = S.tube(C.map((p) => add(p, [-0.0011, 0, 0])), R.map((v) => v * 0.86));
  const body = S.smooth(0.0015, sideA, sideB);
  // label: the lowest part (below T12) is the conus medullaris
  const conusBox = S.box([0, canalCenter(19)[1] - 0.010, canalCenter(19)[2]], [0.02, 0.016, 0.03]);
  return S.union(
    S.tag(S.subtract(body, conusBox), 'spinal_cord', 'nerv_spinal_cord'),
    S.tag(S.inter(body, conusBox), 'spinal_cord', 'nerv_conus'),
  );
}

function filumAndCauda(): SdfNode {
  const tip = conusTip();
  const sac = sacralCanal();
  // the filum leaves the sacral hiatus and attaches to the back of the coccyx
  const filum = S.tube([tip, canalCenter(20), canalCenter(21), canalCenter(22), canalCenter(23), ...sac.slice(1), [0, 0.8700, -0.1040], [0, COCCYX[1][1] + 0.0015, COCCYX[1][2] - 0.0068]], 0.0007, { smooth: 3 });
  const strands: SdfNode[] = [];
  const exits = nerveExits();
  // lumbar roots L1–L5 (descend inside the canal, then out through their foramina)
  for (let i = 19; i < 24; i++) {
    const k = i - 19;
    const F = vertFrame(i);
    const p = foramenPoint(i).p;
    const start: V3 = add(lerp(canalCenter(18), canalCenter(19), 0.6 + 0.08 * k), [0.0020 + 0.0006 * k, 0, 0.0010]);
    const inCanal: V3 = add(p, mul(F.ex, 0.0040 + 0.0005 * k));
    inCanal[1] += 0.009;
    const pts: V3[] = [start, lerp(start, inCanal, 0.5), inCanal, add(p, mul(F.ex, CANAL_CLEAR + 0.0020)), exits[i].end];
    strands.push(S.tube(pts, [0.0010, 0.0011, 0.0012, 0.0016, LOOSE.has(exits[i].name) ? TIP : 0.0019], { smooth: 3 }));
    strands.push(S.sphere(add(p, mul(F.ex, 0.0175)), 0.0026)); // dorsal root ganglion
  }
  // sacral roots S1–S4 (down the sacral canal, forward through the anterior sacral foramina)
  for (let j = 0; j < 4; j++) {
    const start: V3 = add(tip, [0.0012 + 0.0004 * j, -0.004, -0.0006]);
    const pts: V3[] = [start, add(canalCenter(22), [0.0026 + 0.0005 * j, 0, -0.0010]), ...sacralRootPath(j), exits[24 + j].end];
    strands.push(S.tube(pts, [0.0009, 0.0009, 0.0010, 0.0013, 0.0015, LOOSE.has(exits[24 + j].name) ? TIP : 0.0018], { smooth: 3 }));
  }
  const half = S.union(...strands);
  return S.union(
    S.tag(filum, NERVE, 'nerv_filum'),
    S.tag(S.union(half, S.mirrorX(half)), NERVE, 'nerv_cauda_equina'),
  );
}

/** Spinal nerve roots C2–T12 with dorsal-root ganglia (left authored, mirrored). */
function roots(): SdfNode {
  const parts: SdfNode[] = [];
  const P = spinalCordPath();
  const exits = nerveExits();
  for (let i = 0; i < 19; i++) {
    const F = vertFrame(i);
    const p = foramenPoint(i).p;
    // cord segments lie higher than their foramina in the lower thoracic region
    const rise = 0.004 + Math.max(0, i - 8) * 0.0012;
    let o = P[Math.min(P.length - 1, i + 1)];
    for (let k = 1; k < P.length; k++) if (P[k][1] <= p[1] + rise) { o = lerp(P[k - 1], P[k], (P[k - 1][1] - (p[1] + rise)) / (P[k - 1][1] - P[k][1])); break; }
    const origin = add(o, [0.0035, 0, 0.0015]);
    const pts: V3[] = [origin, add(add(p, mul(F.ex, CANAL_CLEAR - 0.0020)), [0, 0.001, 0]), add(p, mul(F.ex, CANAL_CLEAR + 0.0030)), i > 7 ? add(p, mul(F.ex, 0.0180)) : exits[i].end];
    const rr = i < 8 ? 0.0016 : 0.0013;
    parts.push(S.tube(pts, [rr * 0.8, rr, rr, LOOSE.has(exits[i].name) ? TIP : rr * 1.1], { smooth: 3 }));
    parts.push(S.sphere(add(p, mul(F.ex, CANAL_CLEAR + 0.0060)), rr * 1.65));
  }
  const half = S.union(...parts);
  return S.tag(S.union(half, S.mirrorX(half)), NERVE, 'nerv_spinal_nerve');
}

/** Sympathetic trunks: chains of ganglia on the sides of the vertebral bodies, C2 → sacrum. */
function sympathetic(): SdfNode {
  const pts: V3[] = [];
  const gang: SdfNode[] = [];
  for (let i = 1; i < 24; i++) {
    const F = vertFrame(i);
    const v = VERTEBRAE[i];
    // lumbar trunk on the sides of the bodies, behind the renal vessels and the diaphragmatic crura
    const p = i < 7 ? F.P(0.0165, 0, -0.0010) : i < 19 ? F.P(v.rx + 0.0040, 0, v.rz * 0.25) : F.P(v.rx * 0.97 + 0.0030, 0, v.rz * 0.25);
    pts.push(p);
    if (i === 2) gang.push(S.ellipsoid(add(p, [0, 0.004, 0]), [0.0028, 0.0095, 0.0028])); // superior cervical ganglion
    else if (i === 5) gang.push(S.sphere(p, 0.0024)); // middle cervical ganglion
    else if (i === 6) gang.push(S.ellipsoid(add(p, [0.001, -0.008, 0]), [0.0030, 0.0055, 0.0030])); // stellate
    else if (i >= 7) gang.push(S.sphere(p, 0.0021));
  }
  // continue down the front of the sacrum and meet at the ganglion impar on the coccyx
  for (let j = 0; j < 4; j++) {
    const s = SACRAL[j];
    pts.push([Math.max(0.0105, s.rx * 0.62 + 0.0035) - 0.0045, s.c[1], s.c[2] + s.rz + 0.0020]);
  }
  pts.push([0.0012, COCCYX[0][1] + 0.002, COCCYX[0][2] + 0.0065]);
  const half = S.union(S.tube(catmullRom(pts, 2), 0.0010), ...gang);
  return S.tag(S.union(half, S.mirrorX(half)), NERVE, 'nerv_sympathetic');
}

export function spinalCord(): SdfNode {
  return S.union(cord(), filumAndCauda(), roots(), sympathetic());
}

export { mxp };
