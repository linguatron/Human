/**
 * Vessels of the pia mater on the convexity of the hemispheres: the cortical branches of the middle
 * cerebral artery, which leave the lateral sulcus and climb along the sulci, branches of the anterior
 * cerebral artery turning over the superior margin, and the superficial cerebral veins (superior veins
 * towards the longitudinal fissure, the superficial middle vein along the lateral sulcus, the superior
 * and inferior anastomotic veins). Drawn in the vessels layer.
 *
 * A vessel is authored as a chain of outline vertices of the gyral map (brain.ts) or chart points of the
 * left hemisphere; the right one mirrors the chain with a meander of its own. Its course is laid on the
 * folded surface: arteries sink into the grooves they follow or cross, veins span them (HANG). A branch
 * starts (or a vein ends) on the actual centreline of the vessel it joins; the superior veins turn over the
 * margin into the longitudinal fissure; free ends taper off and sink into the cortex. Large veins get a few
 * thin tributaries.
 */
import * as S from '../../../sdf/build';
import type { CNode, SdfNode, V3 } from '../../../sdf/types';
import { evalD, gradient } from '../../../sdf/evalScalar';
import { add, cross, dot, len, mul, norm, sub } from '../../../sdf/math';
import { vnoise } from '../../../sdf/prims';
import { brainBase, brainCharts, brainLayout, brainStem, foldedHemisphere, GAP } from './brain';
import { mxp } from '../skeleton/util';

type Stop = string | V3;
/** `id`: other vessels join it; `from` / `to`: joins that vessel at its first / last stop (a free end tapers off otherwise). `twigs`: tributaries. */
interface Vessel { v: Stop[]; r: [number, number]; vein?: boolean; only?: 'L' | 'R'; id?: string; from?: string; to?: string; twigs?: number }

const { lat, side, bas } = brainCharts;
/** Medial surface just below the superior margin: where a superior vein enters the longitudinal fissure. */
const fissure = (z: number, down = 0.0060): V3 => { const m = brainCharts.margin(z); return [GAP, m[1] - down, z]; };
const VESSELS = (): Vessel[] => {
  const stem = brainStem();
  return [
    // ── middle cerebral artery: trunk in the lateral sulcus, cortical branches
    { id: 'mca', v: [stem[4], 'LS0', 'LS1', 'LSo', 'LS2', 'LS3', 'LS4', 'LS5'], r: [0.0010, 0.0006] },
    { from: 'mca', v: ['LS1', 'LH', 'IF1', side(1.6960, 0.047), lat(0.052, 34)], r: [0.0006, 0.00016] },
    { from: 'mca', v: ['LS1', 'LA', 'IFa', side(1.7010, 0.031), lat(0.030, 30)], r: [0.0006, 0.00016] },
    { from: 'mca', v: ['LSo', 'PR5', 'PR4', 'PR3', 'PR2', lat(0.016, 16)], r: [0.0007, 0.00016] },
    { from: 'mca', v: ['LS2', 'CS5', 'CS4', 'CS3', 'CS2', 'CS1'], r: [0.0007, 0.00016] },
    { from: 'mca', v: ['LS3', 'PO5', 'PO4', 'PO3', 'IP1', lat(-0.050, 30)], r: [0.0007, 0.00016] },
    { from: 'mca', v: ['LS5', side(1.6960, -0.034), side(1.7050, -0.040), lat(-0.052, 44), lat(-0.060, 28)], r: [0.0006, 0.00016] },
    { from: 'mca', v: ['LS5', 'ST5', 'OB3', side(1.6800, -0.076)], r: [0.0006, 0.00016] },
    { from: 'mca', v: ['LS1', 'ST0', 'IT0', side(1.6360, 0.012)], r: [0.0006, 0.00016] },
    { from: 'mca', v: ['LS2', 'ST1', side(1.6500, -0.004), 'IT2', side(1.6400, -0.030)], r: [0.0006, 0.00016] },
    { from: 'mca', v: ['LS4', 'ST3', side(1.6580, -0.036), 'IT3', side(1.6480, -0.056)], r: [0.0006, 0.00016] },
    // ── anterior cerebral artery: branches turning over the superior margin
    { v: [fissure(0.043), lat(0.044, 14), lat(0.050, 27)], r: [0.0005, 0.00016] },
    { v: [fissure(0.025), lat(0.026, 11), lat(0.031, 21)], r: [0.0005, 0.00016], only: 'L' },
    { v: [fissure(-0.045), lat(-0.044, 13), lat(-0.040, 24)], r: [0.0005, 0.00016] },
    // ── veins: superficial middle cerebral vein, from the end of the lateral sulcus forward and into its stem
    { id: 'smv', v: ['LS5', 'LS4', side(1.6725, -0.015), side(1.6670, 0.004), side(1.6615, 0.018), 'LS0', stem[4], stem[6]], r: [0.0005, 0.0012], vein: true, twigs: 1 },
    // superior anastomotic vein (Trolard) down to it, inferior anastomotic vein (Labbé) from it back and under the lower margin towards the transverse sinus
    { v: [fissure(-0.031), lat(-0.024, 11), lat(-0.017, 30), side(1.7080, -0.018), side(1.6930, -0.012), side(1.6790, -0.003), side(1.6680, 0.002)], to: 'smv', r: [0.0012, 0.0007], vein: true, twigs: 3 },
    { from: 'smv', v: [side(1.6700, -0.010), side(1.6590, -0.024), side(1.6500, -0.038), side(1.6462, -0.045), bas(0.044, -0.047), bas(0.036, -0.045), bas(0.028, -0.042)], r: [0.0007, 0.0011], vein: true, twigs: 2 },
    // superior cerebral veins
    { v: [fissure(0.044), lat(0.038, 12), lat(0.041, 26), side(1.7040, 0.044), 'IF1'], r: [0.0009, 0.00018], vein: true, twigs: 2 },
    { v: [fissure(0.026), lat(0.020, 14), lat(0.022, 30), side(1.7020, 0.023), 'IFa'], r: [0.0009, 0.00018], vein: true, twigs: 2 },
    { v: [fissure(0.009), lat(0.001, 12), lat(0.003, 28), side(1.7080, 0.004), side(1.6990, 0.008)], r: [0.0009, 0.00018], vein: true, only: 'R', twigs: 1 },
    { v: [fissure(-0.061), lat(-0.058, 16), lat(-0.050, 32), side(1.7000, -0.050), side(1.6900, -0.046)], r: [0.0009, 0.00018], vein: true, twigs: 2 },
    { v: [fissure(-0.074, 0.0045), lat(-0.072, 24), side(1.6900, -0.072), 'OB3'], r: [0.0008, 0.00018], vein: true, only: 'L', twigs: 1 },
  ];
};

const STEP = 0.0013;
/** Coarser meshes (cells in m) leave these vessels out: only those of the far view, or the vessels would break off at chunk borders. */
const FINE = 0.0027;
/** How far a vessel follows the floor of the grooves it crosses (0: spans them, 1: lies on the floor). */
const HANG = { vein: 0.25, artery: 0.42 };

/** Centreline and radii of a vessel on one side (as in the left hemisphere). */
interface Course { C: V3[]; R: number[] }
interface Bend { vein: boolean; seed: number; sway: number; from?: V3; to?: V3; r: [number, number] }

/** Lay a course through the stops (points of the smooth hemisphere) onto the folded surface f (sx = −1: the right one, mirrored). */
function lay(keys: V3[], f: CNode, sx: number, o: Bend): Course {
  const base = brainBase();
  // Catmull–Rom through the stops, on the smooth hemisphere, with a meander
  const P: V3[] = [];
  for (let k = 0; k + 1 < keys.length; k++) {
    const a = keys[Math.max(0, k - 1)], b = keys[k], c = keys[k + 1], d = keys[Math.min(keys.length - 1, k + 2)];
    const n = Math.max(2, Math.ceil(len(sub(c, b)) / STEP));
    for (let j = k ? 1 : 0; j <= n; j++) {
      const t = j / n;
      P.push([0, 1, 2].map((x) => 0.5 * (2 * b[x] + (c[x] - a[x]) * t + (2 * a[x] - 5 * b[x] + 4 * c[x] - d[x]) * t * t + (3 * b[x] - a[x] - 3 * c[x] + d[x]) * t * t * t)) as V3);
    }
  }
  const m = P.length, N: V3[] = [], D: number[] = [];
  const fall = (j: number, n: number) => { const t = Math.max(0, 1 - j / n); return t * t * (3 - 2 * t); };
  const Q = P.map((p, j) => {
    const t = norm(sub(P[Math.min(m - 1, j + 1)], P[Math.max(0, j - 1)])), g = norm(gradient(base, p[0], p[1], p[2]) as V3);
    const w = Math.min(1, j / 5, (m - 1 - j) / (o.to ? 5 : 1)) * o.sway;
    const q = brainCharts.project(add(p, mul(norm(cross(g, t)), w * (vnoise(p[0] * 105, p[1] * 105, p[2] * 105, o.seed) + 0.16 * vnoise(p[0] * 240, p[1] * 240, p[2] * 240, o.seed + 50)))));
    const n = norm(gradient(base, q[0], q[1], q[2]) as V3);
    N.push(n);
    // depth of the folded surface below the smooth one
    let s = 0; for (let k = 0; k < 24 && s < 0.007; k++) { const e = evalD(f, sx * (q[0] - n[0] * s), q[1] - n[1] * s, q[2] - n[2] * s); if (e < 2e-5) break; s += e * 0.9; }
    D.push(s);
    return q;
  });
  // how deep it lies: a vein spans the grooves, an artery hangs into them; the free ends go down to the floor
  const hang = o.vein ? HANG.vein : HANG.artery;
  let E = D.map((_, j) => {
    let lo = Infinity; for (let k = Math.max(0, j - 4); k <= Math.min(m - 1, j + 4); k++) lo = Math.min(lo, D[k]);
    const h = hang + (1 - hang) * Math.max(o.from ? 0 : fall(j, 3), o.to ? 0 : fall(m - 1 - j, 5));
    return lo + (D[j] - lo) * h;
  });
  for (let it = 0; it < 4; it++) E = E.map((e, j) => (E[Math.max(0, j - 1)] + 2 * e + E[Math.min(m - 1, j + 1)]) / 4);
  const R = Q.map((_, j) => 0.85 * (o.r[0] + (o.r[1] - o.r[0]) * (j / (m - 1))));
  let C = Q.map((q, j) => add(q, mul(N[j], 0.15 * R[j] + 0.00008 - Math.min(E[j], D[j]) - (0.0005 + R[j]) * Math.max(o.from ? 0 : fall(j, 3), o.to ? 0 : fall(m - 1 - j, 5)))));
  // the joints: bent onto the centreline of the vessel joined
  const join = (at: V3 | undefined, i0: number): void => { if (at) { const e = sub(at, C[i0]); C = C.map((c, j) => add(c, mul(e, fall(Math.abs(j - i0), 6)))); } };
  join(o.from, 0); join(o.to, m - 1);
  // round bends, but not through the crowns (nor from the bottom of a groove straight through its wall): what lies
  // deeper in the cortex than a part of its radius rises again
  const i0 = o.from ? 1 : 3, i1 = m - 1 - (o.to ? 1 : 3);
  for (let it = 0; it < 14; it++) {
    C = C.map((c, j) => (j === 0 || j === m - 1 ? c : add(mul(c, 0.5), mul(add(C[j - 1], C[j + 1]), 0.25))));
    C = C.map((c, j) => { if (j < i0 || j > i1) return c; const e = -(R[j] > 0.0004 ? 0.45 : 0.05) * R[j] - evalD(f, sx * c[0], c[1], c[2]); return e > 0 ? add(c, mul(N[j], Math.min(e, 0.0012))) : c; });
  }
  return { C, R };
}

/** Centreline sampled for the tube: straight stretches thinned out. */
function thin({ C, R }: Course): Course {
  const m = C.length, pts: V3[] = [C[0]], rs: number[] = [R[0]];
  for (let a = 0; a < m - 1;) {
    let b = a + 1;
    for (let e = Math.min(m - 1, a + 4); e > a + 1; e--) {
      const ab = sub(C[e], C[a]), l2 = dot(ab, ab) || 1;
      let ok = true;
      for (let k = a + 1; k < e; k++) { const q = sub(C[k], C[a]); if (len(sub(q, mul(ab, dot(q, ab) / l2))) > 0.00004) { ok = false; break; } }
      if (ok) { b = e; break; }
    }
    pts.push(C[b]); rs.push(R[b]); a = b;
  }
  return { C: pts, R: rs };
}

/** A thin tributary of a vein: leaves it at C[i] slanting, runs over a gyrus and ends in the next groove. */
function twig(trunk: Course, i: number, f: CNode, sx: number, seed: number): Course | null {
  const base = brainBase(), p0 = brainCharts.project(trunk.C[i]);
  const rnd = (k: number) => 0.5 + 0.5 * vnoise(p0[0] * 900 + k * 7.3, p0[1] * 900, p0[2] * 900, seed);
  const g = norm(gradient(base, p0[0], p0[1], p0[2]) as V3), t = norm(sub(trunk.C[Math.min(trunk.C.length - 1, i + 2)], trunk.C[Math.max(0, i - 2)]));
  const sg = rnd(1) < 0.5 ? 1 : -1, an = 0.75 + 0.5 * rnd(2);
  let x = add(mul(cross(g, t), sg * Math.sin(an)), mul(t, Math.cos(an))), p = p0;
  const keys: V3[] = [p0];
  const l = 0.010 + 0.007 * rnd(3), bend = (rnd(4) - 0.5) * 0.5;
  for (let k = 0; k < 4; k++) {
    p = brainCharts.project(add(p, mul(x, l / 4))); keys.push(p);
    const n = norm(gradient(base, p[0], p[1], p[2]) as V3);
    x = norm(sub(x, mul(n, dot(x, n)))); x = norm(add(mul(x, Math.cos(bend)), mul(cross(n, x), Math.sin(bend))));
    if (p[0] < 0.006) return null; // (over the margin)
  }
  return lay(keys, f, sx, { vein: true, seed: seed + 9, sway: 0.0012, from: trunk.C[i], r: [Math.min(0.00042, 0.55 * trunk.R[i]), 0.00016] });
}

/** Vessels of one kind on both hemispheres. */
export function pialVessels(vein: boolean): SdfNode {
  const V = brainLayout().vertices, out: SdfNode[] = [], all = VESSELS();
  for (const right of [false, true]) {
    const f = foldedHemisphere(right), sx = right ? -1 : 1, named = new Map<string, Course>();
    const put = (c: Course) => { const { C, R } = thin(c); out.push(S.tube(right ? C.map(mxp) : C, R, { t: vein ? 'vein' : 'artery', l: vein ? 'nerv_pial_veins' : 'nerv_pial_arteries', fine: FINE })); };
    all.forEach((ves, i) => {
      if (!!ves.vein !== vein || (ves.only && (ves.only === 'R') !== right)) return;
      const keys = ves.v.map((k) => brainCharts.project(typeof k === 'string' ? V[k] : k)), seed = 100 + i * 2 + (right ? 1 : 0);
      const nearest = (id: string | undefined, p: V3): V3 | undefined => id ? named.get(id)!.C.reduce((a, c) => (len(sub(c, p)) < len(sub(a, p)) ? c : a)) : undefined;
      const from = nearest(ves.from, keys[0]), to = nearest(ves.to, keys[keys.length - 1]);
      if (from) keys[0] = brainCharts.project(from);
      if (to) keys[keys.length - 1] = brainCharts.project(to);
      const c = lay(keys, f, sx, { vein, seed, sway: vein ? 0.0024 : 0.0014, from, to, r: ves.r });
      if (ves.id) named.set(ves.id, c);
      put(c);
      for (let k = 0; k < (ves.twigs ?? 0); k++) {
        const h = 0.24 + (0.52 * (k + 0.5 + 0.35 * vnoise(seed * 1.7, k * 3.1, 0.5, 7))) / ves.twigs!;
        const w = twig(c, Math.round(h * (c.C.length - 1)), f, sx, seed * 3 + k);
        if (w) put(w);
      }
    });
  }
  return S.union(...out);
}
