/**
 * The muscles that lie on the rib cage (muscles/trunk.ts cageMuscles(): the pectoralis major and minor,
 * the subclavius, the serratus anterior, the latissimus dorsi) stay entirely outside it — between them and
 * the pleura only the ribs, the cartilages and the intercostal muscles:
 *  - the lumen + wall of every posterior intercostal artery (cardio/vessels.ts ic3…ic11, both sides) and
 *    every intercostal nerve (nervous/nerves.ts 'nerv_intercostal') is never inside one of them, tested
 *    as rings along the tubes every ≤ 1 mm;
 *  - no point of them lies on the pleural side of the surface through the rib and cartilage centrelines
 *    (interpolated across each intercostal space, the sternum taken 5.5 mm behind its front surface):
 *    a 1 mm grid over its first 5 mm (any intrusion connected to the muscle crosses it), then 2 mm and
 *    4 mm grids down to 6 cm (detached deep pieces).
 * The muscles of the shoulder that pass over the back of the cage (muscles/upperLimb.ts shoulderMuscles():
 * the teres major and minor, the long head of the triceps, the subscapularis, the deltoid) and the
 * trapezius and the infraspinatus do neither; the intercostal muscles and the muscles of the
 * anterolateral wall (wallMuscles(): transversus, obliques, rectus and its sheath) hold no intercostal
 * artery and, but for the transversus and the internal oblique (the lower nerves run on between them), no
 * intercostal nerve either (they lie outside the costal grooves).
 * Under the scapula the serratus anterior runs between the ribs and the blade: it never reaches behind
 * the blade (columns along z over the blade, every 1.5 mm), and it reaches the medial border of the blade
 * at its superior angle, along the border and at its inferior angle. The scapula itself lies on the back
 * of the cage: no point of it on the pleural side of the rib centrelines.
 * The muscles are built on the left; the right side is tested mirrored. Values in metres.
 */
import { describe, it, expect } from 'vitest';
import { cageMuscles, wallMuscles } from '../src/anatomy/modules/muscles/trunk';
import { shoulderMuscles } from '../src/anatomy/modules/muscles/upperLimb';
import { shoulderGirdle } from '../src/anatomy/modules/skeleton/shoulder';
import { geometryOnly } from '../src/sdf/geometry';
import * as SB from '../src/sdf/build';
import { ribPath, cartilagePath } from '../src/anatomy/modules/skeleton/thorax';
import { peripheralNerves } from '../src/anatomy/modules/nervous/nerves';
import { buildVessels } from '../src/anatomy/modules/cardio/vessels';
import { vesselSamples } from '../src/anatomy/modules/cardio/geom';
import { TORSO } from '../src/anatomy/landmarks';
import { compile } from '../src/sdf/compile';
import { evalD } from '../src/sdf/evalScalar';
import { prune, EMPTY, FULL, type Pruned } from '../src/sdf/prune';
import { catmullRom } from '../src/sdf/math';
import type { CNode, SdfNode, V3, Box } from '../src/sdf/types';

const LABELS = ['musc_pectoralis_major', 'musc_pectoralis_minor', 'musc_subclavius', 'musc_serratus_anterior', 'musc_latissimus'];
const M = cageMuscles();
const C = new Map(LABELS.map((l) => [l, compile(M.get(l)!, { tissue: () => 0, label: () => 0 }) as CNode & { bb: Box }]));
/** The muscles of the anterolateral wall (grouped with the intercostal muscles, and the external oblique). */
const W = wallMuscles();
const WALL_LABELS = ['musc_transversus', 'musc_internal_oblique', 'musc_external_oblique', 'musc_external_oblique_fleshy', 'musc_rectus_abdominis', 'musc_rectus_sheath'];
const CW = new Map([...W].map(([l, n]) => [l, compile(n, { tissue: () => 0, label: () => 0 }) as CNode & { bb: Box }]));
const inBox = (b: Box, p: V3, m = 0) => p[0] > b[0] - m && p[0] < b[3] + m && p[1] > b[1] - m && p[1] < b[4] + m && p[2] > b[2] - m && p[2] < b[5] + m;
/**
 * Sign test of a compiled shape, `inside(x, y, z)`: on the tree pruned to the 8 mm cell of the point
 * (sdf/prune.ts, as the mesher evaluates it: the sign is the same, the tree much smaller).
 */
const CELL = 0.008;
const TESTERS = new WeakMap<CNode, (x: number, y: number, z: number) => boolean>();
function tester(c: CNode & { bb: Box }): (x: number, y: number, z: number) => boolean {
  let f = TESTERS.get(c);
  if (f) return f;
  const cells = new Map<string, Pruned>();
  f = (x, y, z) => {
    if (!inBox(c.bb, [x, y, z])) return false;
    const i = Math.floor(x / CELL), j = Math.floor(y / CELL), k = Math.floor(z / CELL), key = `${i},${j},${k}`;
    let p = cells.get(key);
    if (p === undefined) cells.set(key, (p = prune(c, [i * CELL, j * CELL, k * CELL, (i + 1) * CELL, (j + 1) * CELL, (k + 1) * CELL], 1e-4)));
    return p === FULL ? true : p === EMPTY ? false : evalD(p, x, y, z) < 0;
  };
  TESTERS.set(c, f);
  return f;
}
/** All the muscles on the cage (the five and the trapezius, the infraspinatus) and those of the shoulder. */
const CA = new Map([...M].map(([l, n]) => [l, compile(n, { tissue: () => 0, label: () => 0 }) as CNode & { bb: Box }]));
const SH = shoulderMuscles().map((n) => geometryOnly(compile(n, { tissue: () => 0, label: () => 0 }))).filter((g): g is CNode & { bb: Box } => !!g);
/** Muscles a point (left side) lies inside: on the cage, of the shoulder (`shoulder#i`). */
const inside = (p: V3) => [...[...CA.keys()].filter((l) => tester(CA.get(l)!)(p[0], p[1], p[2])),
  ...SH.flatMap((g, i) => (tester(g)(p[0], p[1], p[2]) ? [`shoulder#${i}`] : []))];
/** Intercostal muscles and muscles of the anterolateral wall a point (left side) lies inside. */
const insideWall = (p: V3) => [...CW.keys()].filter((l) => tester(CW.get(l)!)(p[0], p[1], p[2]));
const left = (p: V3): V3 => [Math.abs(p[0]), p[1], p[2]];
const mm = (p: V3) => p.map((x) => (x * 1000).toFixed(1)).join(', ') + ' mm';
/** The intercostal nerve tubes (nervous/nerves.ts 'nerv_intercostal': T1–T12, both sides). */
function nerveTubes(): { pts: V3[]; r: number[] }[] {
  const tubes: { pts: V3[]; r: number[] }[] = [];
  const walk = (s: SdfNode, on: boolean) => {
    const o = s as { op?: string; k?: string; l?: string; ch?: SdfNode | SdfNode[]; a?: SdfNode; b?: SdfNode; pts?: V3[]; r?: number[] };
    const here = on || (o.op === 'tag' && o.l === 'nerv_intercostal');
    if (here && o.k === 'tube') tubes.push({ pts: o.pts!, r: o.r! });
    for (const c of Array.isArray(o.ch) ? o.ch : o.ch ? [o.ch] : []) walk(c, here);
    if (o.a) walk(o.a, here);
    if (o.b) walk(o.b, here);
  };
  walk(peripheralNerves(), false);
  return tubes;
}

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const nrm = (a: V3): V3 => { const l = len(a); return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
/** The centre and n points on a circle of radius rr round p, across the direction t. */
function ring(p: V3, t: V3, rr: number, n = 16): V3[] {
  const a = nrm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])), b = cross(t, a);
  return [p, ...Array.from({ length: n }, (_, k) => {
    const th = (2 * Math.PI * k) / n, c = Math.cos(th) * rr, s = Math.sin(th) * rr;
    return [p[0] + c * a[0] + s * b[0], p[1] + c * a[1] + s * b[1], p[2] + c * a[2] + s * b[2]] as V3;
  })];
}
/** Stations every ≤ 1 mm along a polyline with radii. */
function stations(P: V3[], R: number[]): { p: V3; t: V3; r: number }[] {
  const out: { p: V3; t: V3; r: number }[] = [];
  for (let i = 0; i < P.length - 1; i++) {
    const a = P[i], b = P[i + 1], d = len(sub(b, a));
    if (d < 1e-9) continue;
    const k = Math.max(1, Math.ceil(d / 0.001)), t = nrm(sub(b, a));
    for (let j = 0; j <= k; j++) {
      const f = j / k;
      out.push({ p: [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f], t, r: R[i] + (R[i + 1] - R[i]) * f });
    }
  }
  return out;
}

// ── the reference surface through the rib centrelines, in polar coordinates round the y axis ──────────
const theta = (p: V3) => Math.atan2(p[2], Math.abs(p[0]));
const rad = (p: V3) => Math.hypot(p[0], p[2]);
/**
 * Left rib n from its angle (lateral to the back muscles) to the end of its cartilage, on the splines the
 * bones are built on (skeleton/thorax.ts rib(), cartilage()); ribs 1–7 on to the middle of the sternum.
 */
const CURVES = Array.from({ length: 12 }, (_, i) => {
  const n = i + 1, C0 = cartilagePath(n, 1);
  const pts = [...catmullRom(ribPath(n, 1), 4).slice(3 * 4), ...(C0.length >= 3 ? catmullRom(C0, 4) : C0).slice(1)];
  if (n <= 7) {
    const e = C0[C0.length - 1], t = (TORSO.sternumTop[1] - e[1]) / (TORSO.sternumTop[1] - TORSO.sternumBottom[1]);
    pts.push([0, e[1], TORSO.sternumTop[2] + (TORSO.sternumBottom[2] - TORSO.sternumTop[2]) * t - 0.0055]);
  }
  return pts.map((p) => ({ th: theta(p), r: rad(p), y: p[1] }));
});
function ribAt(n: number, th: number): { r: number; y: number } | null {
  const c = CURVES[n - 1];
  for (let i = 1; i < c.length; i++) {
    const a = c[i - 1], b = c[i];
    if ((a.th - th) * (b.th - th) <= 0 && a.th !== b.th) {
      const f = (th - a.th) / (b.th - a.th);
      return { r: a.r + (b.r - a.r) * f, y: a.y + (b.y - a.y) * f };
    }
  }
  return null;
}
/** Radius of the surface at (th, y) between the two ribs that bracket y (null outside the cage wall). */
function cageAt(th: number, y: number): number | null {
  let prev: { r: number; y: number } | null = null;
  for (let n = 1; n <= 12; n++) {
    const h = ribAt(n, th);
    if (!h) { if (prev) return null; continue; }
    if (prev && y <= prev.y && y >= h.y) return prev.r + ((h.r - prev.r) * (prev.y - y)) / (prev.y - h.y);
    if (!prev && y > h.y) return null;
    prev = h;
  }
  return null;
}

/**
 * Points of a compiled muscle (left side) on the pleural side of the surface through the rib centrelines:
 * a 1 mm grid over its first 5 mm, then 2 mm and 4 mm grids down to 6 cm; `outer` counts the points of the
 * muscle found just outside it (non-vacuity).
 */
function pleuralScan(c: CNode & { bb: Box }): { n: number; outer: number; bad: string[] } {
  const bb = c.bb, at = tester(c);
  const layers: [number, number[]][] = [
    [0.001, [0, -0.001, -0.002, -0.003, -0.004, -0.005]],
    [0.002, Array.from({ length: 8 }, (_, i) => -0.007 - 0.002 * i)],
    [0.004, Array.from({ length: 10 }, (_, i) => -0.024 - 0.004 * i)],
  ];
  const bad: string[] = [];
  let n = 0, outer = 0;
  for (const [step, drs] of layers) {
    for (let y = Math.min(bb[4], 1.46); y >= Math.max(bb[1], 1.0); y -= step) {
      for (let th = -1.4; th <= Math.PI / 2; th += step / 0.12) {
        const r0 = cageAt(th, y);
        if (r0 === null) continue;
        const cs = Math.cos(th), sn = Math.sin(th);
        if (step === 0.001) for (const dr of [0.006, 0.008, 0.010]) {
          const p: V3 = [(r0 + dr) * cs, y, (r0 + dr) * sn];
          if (at(p[0], p[1], p[2])) outer++;
        }
        for (const dr of drs) {
          const p: V3 = [(r0 + dr) * cs, y, (r0 + dr) * sn];
          if (!inBox(bb, p)) continue;
          n++;
          if (at(p[0], p[1], p[2])) bad.push(`${mm(p)} (${(-dr * 1000).toFixed(0)} mm inside the rib centrelines)`);
        }
      }
    }
  }
  return { n, outer, bad };
}

describe('muscles on the rib cage', () => {
  it('all five are built and have volume', () => {
    for (const l of LABELS) expect(M.get(l), l).toBeTruthy();
  });

  it('the muscles of the anterolateral wall are built (transversus, obliques, rectus and its sheath)', () => {
    for (const l of WALL_LABELS) expect(CW.get(l), l).toBeTruthy();
  });

  it('no intercostal artery (lumen + wall) and no intercostal nerve runs inside the intercostal muscles or the muscles of the anterolateral wall', () => {
    const vb = buildVessels();
    const IC = vb.vessels.filter((v) => /^ic\d+_[lr]$/.test(v.id));
    expect(IC.length).toBe(18);
    const WALL = 0.0011; // the wall of the 'arteries_small' lumens (cardio.ts SYSTEMS)
    const bad: string[] = [];
    let n = 0;
    for (const v of IC) {
      const S = vesselSamples(v);
      for (const { p, t, r } of stations(S.p, S.r)) {
        n++;
        const hit = [...new Set(ring(p, t, r + WALL).flatMap((q) => insideWall(left(q))))];
        if (hit.length) bad.push(`${v.id} at ${mm(p)}: in ${hit.join(', ')}`);
      }
    }
    for (const tb of nerveTubes()) {
      const R = tb.r.length === tb.pts.length ? tb.r : tb.pts.map(() => tb.r[0]);
      for (const { p, t, r } of stations(tb.pts, R)) {
        n++;
        // (the lower nerves run on between the internal oblique and the transversus: not tested against these two)
        const hit = [...new Set(ring(p, t, r, 12).flatMap((q) => insideWall(left(q)).filter((l) => l !== 'musc_transversus' && l !== 'musc_internal_oblique')))];
        if (hit.length) bad.push(`intercostal nerve (${p[0] < 0 ? 'right' : 'left'}) at ${mm(p)}: in ${hit.join(', ')}`);
      }
    }
    expect(n).toBeGreaterThan(8000);
    expect(bad.slice(0, 20)).toEqual([]);
  }, 90_000);

  it('no intercostal artery (lumen + wall) and no intercostal nerve runs inside them, the trapezius, the infraspinatus or the muscles of the shoulder', () => {
    const vb = buildVessels();
    const IC = vb.vessels.filter((v) => /^ic\d+_[lr]$/.test(v.id));
    expect(IC.length).toBe(18);
    const WALL = 0.0011; // the wall of the 'arteries_small' lumens (cardio.ts SYSTEMS)
    const bad: string[] = [];
    let n = 0;
    for (const v of IC) {
      const S = vesselSamples(v);
      for (const { p, t, r } of stations(S.p, S.r)) {
        n++;
        const hit = [...new Set(ring(p, t, r + WALL).flatMap((q) => inside(left(q))))];
        if (hit.length) bad.push(`${v.id} at ${mm(p)}: in ${hit.join(', ')}`);
      }
    }
    // the intercostal nerve tubes (T1–T12, both sides)
    const tubes = nerveTubes();
    expect(tubes.length).toBe(24);
    for (const tb of tubes) {
      const R = tb.r.length === tb.pts.length ? tb.r : tb.pts.map(() => tb.r[0]);
      for (const { p, t, r } of stations(tb.pts, R)) {
        n++;
        const hit = [...new Set(ring(p, t, r, 12).flatMap((q) => inside(left(q))))];
        if (hit.length) bad.push(`intercostal nerve (${p[0] < 0 ? 'right' : 'left'}) at ${mm(p)}: in ${hit.join(', ')}`);
      }
    }
    expect(n).toBeGreaterThan(5000);
    expect(bad.slice(0, 20)).toEqual([]);
  }, 60_000);

  for (const l of LABELS) {
    it(`${l}: no point on the pleural side of the rib cage`, () => {
      const r = pleuralScan(C.get(l)!);
      expect(r.n).toBeGreaterThan(1000);
      expect(r.outer).toBeGreaterThan(l === 'musc_subclavius' ? 20 : 500);
      expect(r.bad.slice(0, 20)).toEqual([]);
    }, 60_000);
  }

  it('the muscles of the shoulder (teres major and minor, triceps, subscapularis): no point on the pleural side', () => {
    const geo = shoulderMuscles().map((n) => geometryOnly(compile(n, { tissue: () => 0, label: () => 0 }))).filter((g): g is CNode & { bb: Box } => !!g);
    expect(geo.length).toBeGreaterThan(1);
    const bad: string[] = [];
    let n = 0, outer = 0;
    for (const g of geo) {
      const r = pleuralScan(g);
      n += r.n; outer += r.outer; bad.push(...r.bad);
    }
    expect(n).toBeGreaterThan(1000);
    expect(outer).toBeGreaterThan(100);
    expect(bad.slice(0, 20)).toEqual([]);
  }, 60_000);

  it('the scapula lies on the back of the cage: no point of the shoulder girdle on the pleural side', () => {
    const G = compile(SB.union(shoulderGirdle()), { tissue: () => 0, label: () => 0 }) as CNode & { bb: Box };
    const r = pleuralScan(G);
    expect(r.n).toBeGreaterThan(1000);
    expect(r.outer).toBeGreaterThan(200);
    expect(r.bad.slice(0, 20)).toEqual([]);
  }, 60_000);

  it('the serratus anterior reaches the medial border of the scapula: superior angle, medial border, inferior angle', () => {
    // (the medial border of the blade, skeleton/shoulder.ts scapula(): x at heights y, inferior → superior angle)
    const MEDIAL = [[0.0920, 1.2580], [0.0820, 1.2800], [0.0750, 1.3100], [0.0700, 1.3500], [0.0680, 1.3900], [0.0700, 1.4100], [0.0770, 1.4285]];
    const medX = (y: number) => {
      for (let i = 1; i < MEDIAL.length; i++) if (y >= MEDIAL[i - 1][1] && y <= MEDIAL[i][1]) return MEDIAL[i - 1][0] + ((MEDIAL[i][0] - MEDIAL[i - 1][0]) * (y - MEDIAL[i - 1][1])) / (MEDIAL[i][1] - MEDIAL[i - 1][1]);
      return NaN;
    };
    const c = tester(C.get('musc_serratus_anterior')!);
    // within 10 mm of the border: some point of the serratus behind the cage (z < −2 cm) in this row
    const reaches = (y: number) => {
      const mx = medX(y);
      for (let x = mx - 0.004; x <= mx + 0.010; x += 0.001) for (let z = -0.13; z <= -0.02; z += 0.0005) if (c(x, y, z)) return true;
      return false;
    };
    const rows = Array.from({ length: 34 }, (_, i) => 1.26 + 0.005 * i);
    const miss = rows.filter((y) => !reaches(y)).map((y) => y.toFixed(3));
    // the inferior angle (slips VI–IX), the medial border (III–V), the superior angle (I–II); not at the
    // root of the spine (y 1.39–1.415: there the blade lies on the 3rd rib) and between the 3rd and 4th slips
    for (const y of [1.265, 1.28, 1.295, 1.31, 1.32, 1.345, 1.35, 1.38, 1.42, 1.425]) expect(miss, `y ${y}`).not.toContain(y.toFixed(3));
    expect(miss.length, miss.join(' ')).toBeLessThanOrEqual(8);
  }, 60_000);

  it('the serratus anterior stays in front of the scapula: it never reaches behind the blade', () => {
    const G = tester(compile(SB.union(shoulderGirdle()), { tissue: () => 0, label: () => 0 }) as CNode & { bb: Box });
    const c = tester(C.get('musc_serratus_anterior')!);
    const bad: string[] = [];
    let cols = 0, under = 0;
    for (let x = 0.040; x <= 0.160; x += 0.0015) for (let y = 1.24; y <= 1.46; y += 0.0015) {
      // the blade in this column: its back face (least z) and front face
      let zb = 9, zf = -9;
      for (let z = -0.13; z <= -0.02; z += 0.0005) if (G(x, y, z)) { zb = Math.min(zb, z); zf = Math.max(zf, z); }
      if (zb > 1) continue;
      cols++;
      for (let z = zf + 0.0005; z <= zf + 0.006; z += 0.0005) if (c(x, y, z)) { under++; break; }
      for (let z = zb - 0.0002; z >= zb - 0.012; z -= 0.0005) {
        if (c(x, y, z) && !G(x, y, z)) { bad.push(`${mm([x, y, z])} (blade's back face at z ${(zb * 1000).toFixed(1)} mm)`); break; }
      }
    }
    expect(cols).toBeGreaterThan(2000);
    // (non-vacuity: the slips pass in front of the blade)
    expect(under).toBeGreaterThan(200);
    expect(bad.slice(0, 20)).toEqual([]);
  }, 60_000);
});
