/**
 * Vertebral column: C1–L5 from VERTEBRAE, intervertebral discs, sacrum and coccyx.
 * Every vertebra is built in its own frame (local Y along the spinal curve) around the
 * spinal canal, which is kept open with radius ≥ CANAL_CLEAR (the cord is the nervous module's).
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import { VERTEBRAE, SACRUM, CORRIDORS, CLEARANCE, FORAMEN_MAGNUM, spinalCanal } from '../../landmarks';
import { BONE, DISC, axes, at, ellipticSlab, rows, plate, corridorKeepout, add, sub, mul, norm, lerp, torsoSection, table, polyAt } from './util';

/** Minimum radius of the bony spinal canal (corridor radius is 9 mm). */
export const CANAL_CLEAR = 0.0105;
/** Radius of the guaranteed-open canal core (spinal-canal corridor r = 9 mm + margin). */
export const CANAL_CORE = 0.0093;

/** Canal centreline FM → C1 … L5 (canal core carved from every vertebra and disc). */
function canalLine(): V3[] {
  return [FORAMEN_MAGNUM, ...VERTEBRAE.map((_, i) => canalCenter(i))];
}

/** Canal core around vertebra i (capsules to the neighbouring canal centres). */
function canalCore(i: number): SdfNode {
  const L = canalLine();
  const j = i + 1; // index of vertebra i in canalLine()
  const parts: SdfNode[] = [S.capsule(L[j - 1], L[j], CANAL_CORE)];
  if (j >= 2) parts.push(S.capsule(L[j - 2], L[j - 1], CANAL_CORE)); // the dens of C2 rises into the atlas level
  if (j + 1 < L.length) parts.push(S.capsule(L[j], L[j + 1], CANAL_CORE));
  return S.union(...parts);
}

export type Region = 'C' | 'T' | 'L';
export const regionOf = (i: number): Region => (i < 7 ? 'C' : i < 19 ? 'T' : 'L');

/** Spinal-canal centre for any vertebra index (landmarks only define it via spinalCanal()). */
export function canalCenter(i: number): V3 {
  if (i <= 19) return spinalCanal(i);
  const v = VERTEBRAE[i];
  return [v.c[0], v.c[1], v.c[2] - (v.rz + 0.011)];
}

/** Spine axis (pointing up) at vertebra i. */
export function spineAxis(i: number): V3 {
  const V = VERTEBRAE;
  const a = V[Math.max(0, i - 1)].c, b = V[Math.min(V.length - 1, i + 1)].c;
  if (i === 0) return norm(sub(V[0].c, V[1].c));
  return norm(sub(a, b));
}

/** Sacral body centres S1..S5 + coccyx (Co1..Co3) along a curve concave anteriorly. */
export const SACRAL: { c: V3; rx: number; rz: number; h: number; w: number }[] = [
  { c: [0, 0.9380, -0.0645], rx: 0.0235, rz: 0.0160, h: 0.0098, w: 0.0500 },
  { c: [0, 0.9180, -0.0745], rx: 0.0190, rz: 0.0125, h: 0.0088, w: 0.0430 },
  { c: [0, 0.8995, -0.0820], rx: 0.0150, rz: 0.0100, h: 0.0080, w: 0.0320 },
  { c: [0, 0.8830, -0.0870], rx: 0.0120, rz: 0.0082, h: 0.0072, w: 0.0225 },
  { c: [0, 0.8695, -0.0895], rx: 0.0095, rz: 0.0068, h: 0.0062, w: 0.0145 },
];
export const COCCYX: V3[] = [[0, 0.8625, -0.0905], [0, 0.8575, -0.0900], [0, 0.8545, -0.0893], SACRUM.tip];

/** Sacral canal centreline (continues the vertebral canal down to the sacral hiatus). */
export function sacralCanal(): V3[] {
  return [canalCenter(23), ...SACRAL.slice(0, 4).map((s) => [0, s.c[1] - 0.002, s.c[2] - s.rz - 0.0075] as V3)];
}

/**
 * Sacral nerve j (0 = S1) inside the sacrum (left): from the lateral part of the sacral canal through the
 * intervertebral foramen to the anterior sacral foramen. [canal side, anterior foramen exit].
 */
export function sacralRootPath(j: number): [V3, V3, V3] {
  const s = SACRAL[j];
  const x = Math.max(0.0105, s.rx * 0.62 + 0.0035);
  const yF = s.c[1] - s.h - 0.0005;
  const canal = polyAt(sacralCanal(), Math.min(1, (j + 1) / 4.2));
  return [[0.0018 + 0.0005 * j, canal[1] + 0.004, canal[2]], [x, yF + 0.0010, s.c[2] - s.rz - 0.002], [x, yF, s.c[2] + s.rz + 0.002]];
}

/** Gap (y) where spinal nerve i exits: just below the pedicle of vertebra i, above the disc. */
export function foramenPoint(i: number): { p: V3; axis: V3 } {
  const v = VERTEBRAE[i];
  const { ey, ez } = axes(spineAxis(i));
  const k = canalCenter(i);
  // local position: below the pedicle, anterior half of the canal
  const kl = sub(k, v.c);
  const w = kl[0] * ez[0] + kl[1] * ez[1] + kl[2] * ez[2];
  if (i === 0) {
    // C2 nerve: leaves between the posterior arch of the atlas and the lamina of the axis,
    // behind the lateral atlanto-axial joint
    return { p: add(add(v.c, mul(ey, -0.0085)), mul(ez, w - 0.0030)), axis: ey };
  }
  // cervical foramina sit a little more anteriorly (in front of the facet columns)
  return { p: add(add(v.c, mul(ey, -v.h * 0.95 - 0.0015)), mul(ez, w + (i < 7 ? 0.0068 : 0.0055))), axis: ey };
}

/** Local frame of vertebra i: point builder P(u,v,w) around the body centre and K(...) around the canal. */
export function vertFrame(i: number) {
  const v = VERTEBRAE[i];
  const { ex, ey, ez } = axes(spineAxis(i));
  const P = (u: number, vv: number, w: number) => at(v.c, ex, ey, ez, u, vv, w);
  const kl = sub(canalCenter(i), v.c);
  const kw = kl[0] * ez[0] + kl[1] * ez[1] + kl[2] * ez[2];
  const K = (u: number, vv: number, w: number) => P(u, vv, kw + w);
  return { v, ex, ey, ez, P, K, kw };
}

/** Tip of the transverse process of thoracic vertebra i (7..18) on side s (rib tubercles rest here). */
export function thoracicTpTip(i: number, s: number): V3 {
  const reach = 0.0255 + 0.0015 * Math.min(1, (i - 7) / 4) - 0.004 * Math.max(0, (i - 15) / 3);
  return vertFrame(i).K(s * reach, 0.0025, -0.0060);
}

/** Skin of the back on the midline (z at height y): body hull samples above 1.30 m, torso sections below. */
function backMidline(y: number): number {
  const tab: [number, number][] = [[1.30, -0.130], [1.35, -0.123], [1.40, -0.114], [1.43, -0.104], [1.45, -0.098], [1.46, -0.096], [1.47, -0.093], [1.50, -0.079], [1.55, -0.070]];
  if (y >= 1.30) return table(tab, y);
  return Math.max(torsoSection(y).back, -0.130);
}

function vertebra(i: number): SdfNode {
  const v = VERTEBRAE[i];
  const R = regionOf(i);
  const lab = `skel_v_${v.name.toLowerCase()}`;
  const T = { t: BONE, l: lab };
  const axis = spineAxis(i);
  const { ex, ey, ez } = axes(axis);
  const P = (u: number, vv: number, w: number) => at(v.c, ex, ey, ez, u, vv, w);
  const k = canalCenter(i);
  const kl = sub(k, v.c);
  const kw = kl[0] * ez[0] + kl[1] * ez[1] + kl[2] * ez[2]; // canal centre in local w (negative)
  const K = (u: number, vv: number, w: number) => P(u, vv, kw + w);
  const RC = R === 'C' ? CANAL_CLEAR + 0.0008 : CANAL_CLEAR;
  const parts: SdfNode[] = [];

  const lam = R === 'C' ? 0.0022 : R === 'T' ? 0.0025 : 0.0031; // lamina half-thickness
  const ped = R === 'C' ? 0.0024 : R === 'T' ? 0.0029 : 0.0040; // pedicle radius
  const archM = rows(ex, mul(ez, -1), ey);

  if (i === 0) {
    // ── atlas (C1): ring with lateral masses, no body
    const ringC = K(0, 0, 0.0052);
    parts.push(S.torus(ringC, 0.0198, 0.0034, { m: rows(ex, ey, ez), ...T }));
    for (const s of [1, -1]) {
      parts.push(S.ellipsoid(K(s * 0.0172, 0, 0.0105), [0.0060, 0.0072, 0.0082], { m: rows(ex, ey, ez), ...T }));
      // transverse processes (wide, with a foramen for the vertebral artery implied)
      parts.push(S.cone(K(s * 0.0215, 0, 0.0090), K(s * 0.0335, -0.0005, 0.0080), 0.0042, 0.0034, T));
    }
    parts.push(S.ellipsoid(K(0, 0, 0.0262), [0.0045, 0.0050, 0.0030], { m: rows(ex, ey, ez), ...T })); // anterior tubercle
    parts.push(S.ellipsoid(K(0, 0, -0.0150), [0.0040, 0.0042, 0.0030], { m: rows(ex, ey, ez), ...T })); // posterior tubercle
    return S.tag(S.smooth(0.003, ...parts), BONE, lab);
  }

  // ── body
  // (waisted: a narrower core between the rims of the two end plates, as wide as the discs)
  const rim = Math.min(0.0030, v.h * 0.3);
  parts.push(S.smooth(0.0032,
    ellipticSlab(v.c, axis, [1, 0, 0], v.rx * 0.86, v.rz * 0.88, v.h - 0.0026, 0.0010, T),
    ...[1, -1].map((s) => ellipticSlab(P(0, s * (v.h - rim), 0), axis, [1, 0, 0], v.rx, v.rz, rim, 0.0016, T)),
  ));
  if (i === 1) {
    // dens (odontoid process) of the axis rises into the atlas ring
    parts.push(S.cone(P(0, v.h * 0.6, 0.0006), add(VERTEBRAE[0].c, mul(axis, 0.0072)), 0.0055, 0.0040, T));
  }
  if (R === 'C' && i >= 2) {
    // uncinate processes: raised lateral lips of the cervical body top
    for (const s of [1, -1]) parts.push(S.sphere(P(s * v.rx * 0.82, v.h * 0.75, 0), 0.0022, T));
  }

  // ── pedicles (upper half of the body → lateral canal wall)
  for (const s of [1, -1]) {
    parts.push(S.capsule(P(s * v.rx * 0.55, v.h * 0.25, -v.rz * 0.72), K(s * (RC + ped * 0.9), v.h * 0.25, 0.0035), ped, T));
  }

  // ── laminae (stacked arcs around the back of the canal)
  const archH = R === 'C' ? 0.0026 : R === 'T' ? 0.0034 : 0.0040;
  for (const dv of [-archH, 0, archH]) {
    parts.push(S.arc(K(0, v.h * 0.05 + dv, 0), RC + lam, lam, 1.72, { m: archM, ...T }));
  }

  const segUp = i > 0 ? Math.abs(VERTEBRAE[i - 1].c[1] - v.c[1]) : 0.02;
  const segDn = i < VERTEBRAE.length - 1 ? Math.abs(v.c[1] - VERTEBRAE[i + 1].c[1]) : 0.022;
  // below them the plates of the laminae: arcs narrowing towards the spinous process and moving back, so that
  // the lower edge of each arch lies behind the upper edge of the next one like a shingle (nearly closed in
  // the chest, with wider gaps between the cervical and the lumbar arches)
  const ext = segDn * (R === 'C' ? 0.44 : R === 'T' ? 0.56 : 0.42) - archH, back0 = 0.25;
  const rowsN = Math.max(1, Math.ceil(ext / (lam * 1.3)));
  for (let q = 1; q <= rowsN; q++) {
    const t = q / rowsN;
    parts.push(S.arc(K(0, v.h * 0.05 - archH - ext * t, 0), RC + lam + back0 * ext * t, lam * (1 - 0.12 * t), R === 'T' ? 1.25 - 0.90 * t : 1.35 - 0.55 * t, { m: archM, ...T }));
  }

  // ── articular process columns (facet joints with the neighbours)
  const fr = R === 'C' ? 0.0031 : R === 'T' ? 0.0028 : 0.0036;
  const fu = RC + (R === 'L' ? 0.0042 : 0.0034);
  for (const s of [1, -1]) {
    // superior articular process (faces back) and inferior process (sits behind the next one's superior)
    if (i === 1) {
      // C2: the superior facets sit forward, under the lateral masses of the atlas (the C2 nerve passes behind)
      parts.push(S.capsule(K(s * (fu + 0.0020), 0, 0.0085), K(s * (fu + 0.0025), segUp * 0.50, 0.0095), fr, T));
    } else parts.push(S.capsule(K(s * fu, 0, 0.0002), K(s * (fu + 0.0005), segUp * 0.50, 0.0010), fr, T));
    parts.push(S.capsule(K(s * (fu - 0.0010), 0, -0.0030), K(s * (fu - 0.0015), -segDn * 0.50, -0.0058), fr * 0.92, T));
  }

  // ── transverse processes
  for (const s of [1, -1]) {
    if (R === 'C') {
      // anterior and posterior bars around the foramen transversarium, joined at the tip
      const tip = K(s * 0.0225, -0.0005, 0.0075);
      parts.push(S.capsule(P(s * v.rx * 0.9, 0, -v.rz * 0.1), tip, 0.0019, T));
      parts.push(S.capsule(K(s * (RC + 0.0015), 0, 0.0030), tip, 0.0019, T));
      parts.push(S.sphere(tip, 0.0026, T));
    } else if (R === 'T') {
      const tip = thoracicTpTip(i, s);
      parts.push(S.cone(K(s * (RC + 0.002), 0.0005, -0.0005), tip, 0.0037, 0.0033, T));
      parts.push(S.sphere(tip, 0.0039, T));
    } else {
      // lumbar "costal" processes start at the pedicle (outside the canal) and reach laterally
      const reach = i === 21 ? 0.041 : i === 20 || i === 22 ? 0.038 : i === 19 ? 0.032 : 0.034;
      const half = reach * 0.42;
      parts.push(S.ellipsoid(K(s * (RC + 0.0020 + half), 0.0, 0.0050), [half, 0.0038, 0.0028], { m: rows(ex, ey, ez), ...T }));
    }
  }

  // ── spinous process
  const back = mul(ez, -1);
  const down = mul(ey, -1);
  const base = K(0, v.h * 0.05, -(RC + lam * 1.6));
  // slope (radians below horizontal) and length per vertebra
  const n = v.name;
  const slope = R === 'C' ? (n === 'C7' ? 0.35 : 0.42) : R === 'T' ? [0.55, 0.75, 0.9, 1.0, 1.05, 1.08, 1.08, 1.05, 0.95, 0.75, 0.55, 0.35][i - 7] : 0.06;
  let length = R === 'C' ? (n === 'C2' ? 0.017 : n === 'C7' ? 0.023 : n === 'C6' ? 0.016 : 0.012) : R === 'T' ? (i < 10 ? 0.027 : i < 16 ? 0.031 : 0.026) : 0.024;
  const dir = norm(add(mul(back, Math.cos(slope)), mul(down, Math.sin(slope))));
  // keep the tip ≥ 9 mm under the skin of the back
  for (let it = 0; it < 14; it++) {
    const tip = add(base, mul(dir, length));
    if (tip[2] - 0.0035 > backMidline(tip[1]) + 0.008) break;
    length -= 0.0015;
  }
  const tip = add(base, mul(dir, length));
  if (R === 'L') {
    // broad, hatchet-shaped lumbar spinous process
    const c = add(base, mul(dir, length * 0.5));
    parts.push(plate(c, ex, dir, length * 0.55, 0.0088, 0.0030, T));
    parts.push(S.capsule(add(tip, mul(ey, 0.004)), add(tip, mul(ey, -0.005)), 0.0034, T));
  } else {
    parts.push(S.cone(base, tip, R === 'C' ? 0.0032 : 0.0038, R === 'C' ? 0.0022 : 0.0026, T));
    if (R === 'C' && n !== 'C7') {
      // bifid tip of C2–C6
      for (const s of [1, -1]) parts.push(S.sphere(add(tip, mul(ex, s * 0.0028)), 0.0026, T));
    } else parts.push(S.sphere(tip, R === 'C' ? 0.0033 : 0.0036, T));
  }

  // the canal core stays open whatever the processes / body rims do
  return S.subtract(S.tag(S.smooth(R === 'L' ? 0.0028 : 0.0022, ...parts), BONE, lab), S.tag(canalCore(i), BONE, lab));
}

/** Intervertebral discs C2/C3 … L5/S1 (C1/C2 has none). */
function discs(): SdfNode {
  const V = VERTEBRAE;
  const out: SdfNode[] = [];
  for (let i = 1; i < V.length; i++) {
    const a = V[i], b = i + 1 < V.length ? V[i + 1] : null;
    const topB: V3 = b ? add(b.c, mul(spineAxis(i + 1), b.h)) : add(SACRAL[0].c, mul(sacralAxis(0), SACRAL[0].h));
    const botA = add(a.c, mul(spineAxis(i), -a.h));
    const c = lerp(botA, topB, 0.5);
    const hh = Math.max(0.0015, (botA[1] - topB[1]) * 0.5 + 0.0006);
    const rx = b ? (a.rx + b.rx) * 0.5 : a.rx, rz = b ? (a.rz + b.rz) * 0.5 : a.rz;
    out.push(ellipticSlab(c, norm(sub(botA, topB)), [1, 0, 0], rx * 0.965, rz * 0.965, hh, 0.0012, { t: DISC, l: 'skel_disc' }));
  }
  return S.subtract(S.tag(S.union(...out), DISC, 'skel_disc'), S.tag(S.tube(canalLine(), CANAL_CORE), DISC, 'skel_disc'));
}

function sacralAxis(j: number): V3 {
  const a = j === 0 ? canalCenter(23) : SACRAL[j - 1].c;
  const b = j + 1 < SACRAL.length ? SACRAL[j + 1].c : COCCYX[0];
  if (j === 0) return norm(sub(SACRAL[0].c, SACRAL[1].c));
  return norm(sub(a, b));
}

function sacrum(): SdfNode {
  const T = { t: BONE, l: 'skel_sacrum' };
  const parts: SdfNode[] = [];
  for (let j = 0; j < SACRAL.length; j++) {
    const s = SACRAL[j];
    const ax = sacralAxis(j);
    const { ex, ey, ez } = axes(ax);
    parts.push(ellipticSlab(s.c, ax, [1, 0, 0], s.rx, s.rz, s.h * 1.08, 0.002, T));
    // fused lateral masses / alae (sacral wings): a broad plate behind the bodies
    parts.push(S.ellipsoid(at(s.c, ex, ey, ez, 0, 0.0005, -s.rz * 0.55), [s.w, s.h * 1.25, s.rz * 0.95], { m: rows(ex, ey, ez), ...T }));
    // median sacral crest (fused spinous processes); absent at S4–S5 (sacral hiatus)
    if (j < 3) parts.push(S.sphere(at(s.c, ex, ey, ez, 0, 0, -s.rz - 0.0125 + j * 0.0012), 0.0040 - j * 0.0003, T));
  }
  // auricular surfaces for the sacro-iliac joints (thickened upper lateral parts)
  for (const sx of [1, -1]) parts.push(S.ellipsoid([sx * 0.0410, 0.9300, -0.0760], [0.0100, 0.0175, 0.0120], T));
  const body = S.smooth(0.0055, ...parts);
  // sacral canal and the anterior/posterior sacral foramina (S1–S4)
  const holes: SdfNode[] = [S.tube(sacralCanal(), [0.0095, 0.0090, 0.0078, 0.0062, 0.0046])];
  for (let j = 0; j < 4; j++) {
    const s = SACRAL[j];
    const x = Math.max(0.0105, s.rx * 0.62 + 0.0035);
    for (const sx of [1, -1]) {
      holes.push(S.capsule([sx * x, s.c[1] - s.h - 0.0005, s.c[2] + 0.020], [sx * x, s.c[1] - s.h - 0.0010, s.c[2] - 0.030], Math.max(0.0025, 0.0032 - j * 0.0004)));
      // intervertebral foramen inside the sacrum: canal → anterior/posterior foramina (sacral nerve roots)
      const [c, a] = sacralRootPath(j);
      holes.push(S.capsule([sx * c[0], c[1], c[2]], [sx * a[0], a[1], a[2]], Math.max(0.0023, 0.0028 - j * 0.0003)));
    }
  }
  const sac = S.subtract(body, S.tag(S.union(...holes), BONE, 'skel_sacrum'));
  const cocc = S.tag(S.smooth(0.002,
    ...COCCYX.slice(0, 3).map((c, j) => S.ellipsoid(c, [0.0070 - j * 0.0012, 0.0030, 0.0042 - j * 0.0006], { t: BONE })),
    S.tube(COCCYX, [0.0040, 0.0034, 0.0028, 0.0018], { t: BONE }),
  ), BONE, 'skel_coccyx');
  return S.union(S.tag(sac, BONE, 'skel_sacrum'), cocc);
}

export function spine(): SdfNode {
  const verts = VERTEBRAE.map((_, i) => vertebra(i));
  // keep vertebral bodies clear of the aorta / vena cava / oesophagus corridors
  const near = CORRIDORS.filter((c) => ['aorta', 'ivc', 'esophagus', 'pharynx'].includes(c.name));
  const keep = S.tag(corridorKeepout(near, CLEARANCE + 0.0008), BONE, 'skel_disc');
  return S.subtract(S.union(...verts, discs(), sacrum()), keep);
}
