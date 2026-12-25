/**
 * Bakes src/sdf/gyriMap.ts: the map of cortical sulci read by sdf/gyri.ts ('gyri' displacement).
 *
 *   npx tsx tools/brain/bakeGyri.ts [--preview dir]
 *
 * Run it again after a change of the hemisphere's shape, of the outlines or of the sulci of
 * src/anatomy/modules/nervous/brain.ts. Deterministic (fixed seeds), ≈ 30 s.
 *
 * Per hemisphere (the right one mirrored to the left, with its own seed and its own meander of the
 * named sulci):
 *  1. points spread evenly over the smooth cortex (H apart), with normals and neighbour lists;
 *  2. a direction field parallel to the named sulci, fading with the distance from them, and a field of
 *     gyral widths (8–13 mm between sulci), both set per region: beside the central sulcus the gyri run as
 *     whole bands along it, on the temporal lobe the direction wanders and the sulci are short;
 *  3. a labyrinth grown from noise by repeated oriented band-pass filtering with saturation (the lateral
 *     inhibition that makes stripes of a given width), the named sulci held at the bottom: the
 *     secondary folds line up with them, wind, branch and end like cortical ones;
 *  4. the axes of its valleys, traced point by point to a fraction of H, each with a shallowness σ: weak or
 *     randomly bridged ones are shallow, none near the ventricles; on the basal surfaces resting on the skull
 *     base and the tentorium all are; the orbital surface gets the H-shaped orbital sulcus instead; a few
 *     curved side branches notch the pre- and postcentral gyri;
 *  5. for each texel of the six cube faces around the apex of the gyral cones: the distance to the axes as the
 *     potential Φ = ∫ dl / (r² + σ²)^(3/2) of all axes around, s = √(2/Φ): exactly √(r² + σ²) beside a straight
 *     sulcus, but smooth over the crests and rounded at the corners between two sulci.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { brainBase, brainCharts, brainCuts, brainLayout, brainStem, brainSulci } from '../../src/anatomy/modules/nervous/brain';
import { ventricleLumen } from '../../src/anatomy/modules/nervous/ventricles';
import { compile } from '../../src/sdf/compile';
import { evalD, gradient } from '../../src/sdf/evalScalar';
import { vnoise } from '../../src/sdf/prims';
import { add, cross, dot, len, mul, norm, sub } from '../../src/sdf/math';
import type { V3 } from '../../src/sdf/types';
import { encodePNG } from '../lib/png';

const APEX: V3 = brainLayout().apex;
const FACES = [128, 88, 128, 128, 172, 172], BORDER = 2, STEP = 0.000025, SOFT = 0.0006;
const H = 0.00085;
/** Width of a gyrus + its sulcus where nothing else asks for more. */
const LAMBDA = 0.0108;
/** Shorter valleys (m) are left out. */
const CRUMB = 0.0105;
const preview = process.argv.includes('--preview') ? process.argv[process.argv.indexOf('--preview') + 1] : null;

const base = brainBase();
const lumen = compile(ventricleLumen().node, { tissue: () => 0, label: () => 0 });
const L = brainLayout();
const smooth = (a: number, b: number, x: number): number => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** Which labelled gyrus a direction from the apex points at ('' = none: the hidden medial wall around the midline structures). */
function gyrusAt(d: V3, at?: V3): string {
  const q = at ?? brainCharts.project(add(APEX, d));
  for (const c of L.cells) for (const p of c.pieces) {
    let ok = !c.half || c.half.every((h) => dot(h.n, sub(q, h.p)) >= 0);
    for (const m of p.planes) if (dot(m, d) < 0) { ok = false; break; }
    if (ok) return c.l;
  }
  return '';
}
const faceDir = (f: number, u: number, v: number): V3 => norm(
  f === 0 ? [1, u, v] : f === 1 ? [-1, u, v] : f === 2 ? [u, 1, v] : f === 3 ? [u, -1, v] : f === 4 ? [u, v, 1] : [u, v, -1]);

class Hash {
  private m = new Map<number, number[]>();
  constructor(readonly c: number) {}
  private key(i: number, j: number, k: number) { return (i + 512) * 1048576 + (j + 4096 - 1500) * 1024 + k + 512; }
  add(p: V3, id: number) {
    const k = this.key(Math.floor(p[0] / this.c), Math.floor((p[1] - 1.6) / this.c), Math.floor(p[2] / this.c));
    const l = this.m.get(k); if (l) l.push(id); else this.m.set(k, [id]);
  }
  near(p: V3, r: number, f: (id: number) => void) {
    const n = Math.ceil(r / this.c), i = Math.floor(p[0] / this.c), j = Math.floor((p[1] - 1.6) / this.c), k = Math.floor(p[2] / this.c);
    for (let a = -n; a <= n; a++) for (let b = -n; b <= n; b++) for (let c = -n; c <= n; c++) {
      const l = this.m.get(this.key(i + a, j + b, k + c));
      if (l) for (const id of l) f(id);
    }
  }
}

// ── 1. points of the smooth cortex (shared by both hemispheres)
console.time('points');
const P: V3[] = [], N: V3[] = [], G: string[] = [];
{
  const h = new Hash(H);
  const M = 330;
  // visit the candidates in a scattered order (an even blue-noise spread instead of rows)
  const cand: [number, number, number][] = [];
  for (let f = 0; f < 6; f++) { const m = f === 1 ? 160 : f === 0 ? 240 : M; for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) cand.push([f, ((i + 0.5) / m) * 2 - 1, ((j + 0.5) / m) * 2 - 1]); }
  let r = 12345;
  for (let i = cand.length - 1; i > 0; i--) { r = (Math.imul(r, 1103515245) + 12345) & 0x7fffffff; const j = r % (i + 1); [cand[i], cand[j]] = [cand[j], cand[i]]; }
  for (const [f, u, v] of cand) {
    const d = faceDir(f, u, v), p = brainCharts.project(add(APEX, d));
    let ok = true;
    h.near(p, H, (id) => { if (ok && len(sub(P[id], p)) < H) ok = false; });
    if (!ok) continue;
    h.add(p, P.length); P.push(p); N.push(norm(gradient(base, p[0], p[1], p[2]) as V3)); G.push(gyrusAt(d, p));
  }
}
const n = P.length;
console.timeEnd('points');
console.log(`${n} points, hidden ${G.filter((g) => !g).length}`);
const HP = new Hash(0.003);
P.forEach((p, i) => HP.add(p, i));
/** Room for a sulcus before it comes within 3 mm of a ventricle. */
const ROOM = P.map((p) => evalD(lumen, p[0], p[1], p[2]) - 0.003);
/**
 * Shallowness of the folds on the surfaces cut out for the skull base, the tentorium and the brainstem and on the
 * rounded edge towards them (the convexity is folded at full depth: carried over the edge it ended in blades).
 */
const cuts = brainCuts();
const basal = (p: V3): number => { let b = 0; for (const c of cuts) b = Math.max(b, c.shallow * smooth(c.reach, 0.0015, evalD(c.node, p[0], p[1], p[2]))); return b; };
const BASAL = P.map(basal);
const TEMPORAL = new Set(['nerv_superior_temporal_gyrus', 'nerv_middle_temporal_gyrus', 'nerv_inferior_temporal_gyrus', 'nerv_fusiform_gyrus', 'nerv_temporal_pole']);
/** The back of the hemisphere: the sulci wander (parallel to the named ones they swept round it in long stripes). */
const WANDER = new Set(['nerv_occipital_lobe', 'nerv_angular_gyrus', 'nerv_superior_parietal_lobule', 'nerv_supramarginal_gyrus']);
const CENTRAL = new Set(['nerv_precentral_gyrus', 'nerv_postcentral_gyrus']);
const ORBITAL = new Set(['nerv_orbital_gyri', 'nerv_gyrus_rectus', 'nerv_anterior_perforated']);
/** Sulci of the orbital surface without a label (atlas: the H-shaped orbital sulcus): x, z seen from below, per side. */
const ORBIT_H: [number, number][][][] = [
  [[[0.0185, 0.0640], [0.0190, 0.0560], [0.0205, 0.0480], [0.0200, 0.0400], [0.0215, 0.0320]], [[0.0340, 0.0590], [0.0345, 0.0520], [0.0330, 0.0450], [0.0360, 0.0370]], [[0.0204, 0.0470], [0.0260, 0.0492], [0.0333, 0.0468]]],
  [[[0.0175, 0.0620], [0.0195, 0.0540], [0.0195, 0.0460], [0.0215, 0.0380], [0.0210, 0.0320]], [[0.0330, 0.0610], [0.0320, 0.0530], [0.0345, 0.0440], [0.0345, 0.0360]], [[0.0195, 0.0452], [0.0270, 0.0436], [0.0342, 0.0454]]],
];

/** J₀ (Bessel), for the isotropic band-pass kernel. */
function j0(x: number): number {
  const a = Math.abs(x);
  if (a < 8) { let s = 1, t = 1; for (let k = 1; k < 30; k++) { t *= -(a * a) / (4 * k * k); s += t; } return s; }
  return Math.sqrt(2 / (Math.PI * a)) * Math.cos(a - Math.PI / 4);
}

const lerp3 = (a: V3, b: V3, t: number): V3 => add(a, mul(sub(b, a), t));
interface Seg { a: V3; b: V3; oa: number; ob: number }
function segDist(s: Seg, p: V3): number {
  const ab = sub(s.b, s.a), h = Math.max(0, Math.min(1, dot(sub(p, s.a), ab) / (dot(ab, ab) || 1)));
  return len(sub(p, add(s.a, mul(ab, h)))) + s.oa + (s.ob - s.oa) * h;
}

function hemisphere(side: number): Uint8Array {
  const seed = side ? 91 : 17;
  // ── named sulci of this side: line pieces, sampled with tangents
  const prim: Seg[] = [], lines: { p: V3; t: V3 }[] = [];
  // the lowest named sulcus of the lateral surface comes and goes (with the inferior temporal one it ran as a second straight furrow)
  const weak = (l: string, p: V3): number => (l === 'nerv_occipitotemporal_sulcus' ? 0.0004 + 0.0010 * smooth(-0.25, 0.35, vnoise(p[0] * 70, p[1] * 70, p[2] * 70, seed + 61)) : 0);
  for (const s of brainSulci(side === 1)) {
    for (let i = 0; i + 1 < s.P.length; i++) {
      // (tapered free ends are shallower: up to 1 mm of "shallowness")
      const o = (w: number) => 0.0014 * (1 - (w - 0.35) / 0.65);
      prim.push({ a: s.P[i], b: s.P[i + 1], oa: Math.max(o(s.W[i]), basal(s.P[i]) * 0.8, weak(s.l, s.P[i])), ob: Math.max(o(s.W[i + 1]), basal(s.P[i + 1]) * 0.8, weak(s.l, s.P[i + 1])) });
      const l = len(sub(s.P[i + 1], s.P[i])), t = norm(sub(s.P[i + 1], s.P[i])), m = Math.max(1, Math.ceil(l / 0.0015));
      for (let j = 0; j < m; j++) lines.push({ p: add(s.P[i], mul(t, (l * (j + 0.5)) / m)), t });
    }
  }
  {
    const st = brainStem();
    for (let i = 0; i + 1 < st.length; i++) prim.push({ a: st[i], b: st[i + 1], oa: 0, ob: 0 });
  }
  for (const l of ORBIT_H[side]) {
    const m = 14, pts: V3[] = [];
    for (let k = 0; k <= m; k++) {
      const t = (k / m) * (l.length - 1), i = Math.min(l.length - 2, Math.floor(t)), f = t - i, g = (q: number) => l[Math.max(0, Math.min(l.length - 1, q))];
      const c = [0, 1].map((x) => 0.5 * (2 * g(i)[x] + (g(i + 1)[x] - g(i - 1)[x]) * f + (2 * g(i - 1)[x] - 5 * g(i)[x] + 4 * g(i + 1)[x] - g(i + 2)[x]) * f * f + (3 * g(i)[x] - g(i - 1)[x] - 3 * g(i + 1)[x] + g(i + 2)[x]) * f * f * f));
      pts.push(brainCharts.bas(c[0], c[1]));
    }
    // (free ends rise to the surface)
    const o = (k: number) => (l.length === 3 ? 0.0010 : 0.0008) + 0.0016 * (l.length === 3 ? 0 : Math.max(0, 1 - Math.min(k, m - k) / 3));
    for (let k = 0; k < m; k++) if (len(sub(pts[k + 1], pts[k])) < 0.008) prim.push({ a: pts[k], b: pts[k + 1], oa: o(k), ob: o(k + 1) });
  }
  const HL = new Hash(0.006); lines.forEach((l, i) => HL.add(l.p, i));
  const dPrim = new Float32Array(n).fill(1);
  const HS = new Hash(0.006);
  prim.forEach((s, i) => { const m = Math.ceil(len(sub(s.b, s.a)) / 0.003); for (let j = 0; j <= m; j++) HS.add(add(s.a, mul(sub(s.b, s.a), j / m)), i); });
  const nearPrim = (p: V3, r: number): [number, number] => { let d = 1, k = -1; const seen = new Set<number>(); HS.near(p, r, (i) => { if (seen.has(i)) return; seen.add(i); const e = segDist(prim[i], p); if (e < d) { d = e; k = i; } }); return [d, k]; };
  for (let i = 0; i < n; i++) dPrim[i] = nearPrim(P[i], 0.012)[0];

  // ── 2. direction along the folds (O), its strength, widths
  const O: V3[] = [], A = new Float32Array(n), W = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const nn = N[i], e1 = norm(cross(nn, Math.abs(nn[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])), e2 = cross(nn, e1);
    // structure tensor of the lines around (double angle)
    let c2 = 0, s2 = 0, w = 0;
    HL.near(P[i], 0.030, (j) => {
      const r = len(sub(lines[j].p, P[i]));
      if (r > 0.032) return;
      const a = dot(lines[j].t, e1), b = dot(lines[j].t, e2), g = Math.exp(-(r * r) / (2 * 0.010 * 0.010));
      c2 += g * (a * a - b * b); s2 += g * 2 * a * b; w += g;
    });
    // a slow swirl of its own takes over away from the named sulci
    const th0 = 2.2 * vnoise(P[i][0] * 30, P[i][1] * 30, P[i][2] * 30, seed + 3) + side;
    const g0 = 0.9;
    c2 += g0 * Math.cos(2 * th0); s2 += g0 * Math.sin(2 * th0); w += g0;
    // (and the folds wander off their course by up to ≈ 40°)
    const th = 0.5 * Math.atan2(s2, c2) + 0.75 * vnoise(P[i][0] * 62, P[i][1] * 62, P[i][2] * 62, seed + 5) * smooth(0.004, 0.012, dPrim[i]);
    O.push(add(mul(e1, Math.cos(th)), mul(e2, Math.sin(th))));
    A[i] = 0.66 * smooth(0.05, 0.75, Math.hypot(c2, s2) / w) * (0.35 + 0.65 * smooth(0.024, 0.004, dPrim[i]));
    const l = G[i];
    let lam = LAMBDA * (1 + 0.26 * vnoise(P[i][0] * 45, P[i][1] * 45, P[i][2] * 45, seed + 7));
    if (CENTRAL.has(l)) { lam = 0.0122 * (1 + 0.10 * vnoise(P[i][0] * 60, P[i][1] * 60, P[i][2] * 60, seed + 7)); A[i] = 0.92; }
    if (TEMPORAL.has(l)) { lam = 0.0118 * (1 + 0.34 * vnoise(P[i][0] * 60, P[i][1] * 60, P[i][2] * 60, seed + 7)); A[i] *= 0.25 + 0.4 * smooth(0.006, 0.002, dPrim[i]); }
    if (WANDER.has(l)) { lam = 0.0108 * (1 + 0.32 * vnoise(P[i][0] * 60, P[i][1] * 60, P[i][2] * 60, seed + 7)); A[i] *= 0.45; }
    if (l === 'nerv_occipital_lobe' || l === 'nerv_cuneus' || l === 'nerv_lingual_gyrus') lam *= 0.9;
    W[i] = lam;
  }

  // ── 3. the labyrinth
  const start = new Int32Array(n + 1);
  const nb: number[][] = [], kw: number[][] = [];
  let cnt = 0;
  for (let i = 0; i < n; i++) {
    const lam = W[i], R = Math.min(0.0165, 1.05 * lam), p = P[i], nn = N[i], o = O[i], m = cross(nn, o), a = A[i];
    const ids: number[] = [], w: number[] = [];
    let s1 = 0, sg = 0, resp = 0;
    HP.near(p, R, (j) => {
      const e = sub(P[j], p), r = len(e);
      if (r > R || dot(N[j], nn) < 0.25) return;
      // (arc length across the curved surface instead of the projection)
      const x = dot(e, m), y = dot(e, o), q = Math.hypot(x, y), k = q > 1e-9 ? r / q : 1, du = x * k, dv = y * k;
      const g = Math.exp(-(du * du) / (2 * 0.16 * lam * lam) - (dv * dv) / (2 * 0.26 * lam * lam));
      const gi = Math.exp(-(r * r) / (2 * 0.17 * lam * lam));
      ids.push(j); w.push(a * g * Math.cos((2 * Math.PI * du) / lam) * 1.25 + (1 - a) * gi * j0((2 * Math.PI * r) / lam) * 2);
      s1 += w[w.length - 1]; sg += gi;
    });
    // no response to a constant, unit response to stripes of width lam
    for (let k = 0; k < ids.length; k++) {
      const e = sub(P[ids[k]], p), r = len(e);
      w[k] -= (s1 / sg) * Math.exp(-(r * r) / (2 * 0.17 * lam * lam));
      const x = dot(e, m), y = dot(e, o), q = Math.hypot(x, y);
      resp += w[k] * Math.cos((2 * Math.PI * x * (q > 1e-9 ? r / q : 1)) / lam);
    }
    for (let k = 0; k < w.length; k++) w[k] /= resp;
    nb.push(ids); kw.push(w); cnt += ids.length; start[i + 1] = cnt;
  }
  const NB = new Int32Array(cnt), KW = new Float32Array(cnt);
  for (let i = 0; i < n; i++) { NB.set(nb[i], start[i]); KW.set(kw[i], start[i]); }
  nb.length = kw.length = 0;
  let phi = new Float32Array(n), nxt = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = P[i];
    phi[i] = 0.9 * vnoise(x[0] * 260, x[1] * 260, x[2] * 260, seed) + 0.5 * vnoise(x[0] * 120, x[1] * 120, x[2] * 120, seed + 1);
    if (dPrim[i] < 0.009) phi[i] = phi[i] * smooth(0.002, 0.009, dPrim[i]) - Math.cos((2 * Math.PI * dPrim[i]) / W[i]) * (1 - smooth(0.004, 0.009, dPrim[i]));
  }
  const filt = (src: Float32Array, dst: Float32Array) => { for (let i = 0; i < n; i++) { let s = 0; for (let k = start[i]; k < start[i + 1]; k++) s += KW[k] * src[NB[k]]; dst[i] = s; } };
  for (let it = 0; it < 70; it++) {
    filt(phi, nxt);
    for (let i = 0; i < n; i++) {
      // crowns a little wider than the valleys
      let v = Math.tanh(1.9 * nxt[i] + 0.10);
      if (dPrim[i] < 0.0016) v = -1;
      else if (!G[i]) v = 0.6;
      phi[i] = v;
    }
  }
  filt(phi, nxt);
  [phi, nxt] = [nxt, phi];

  // ── 4. axes of the valleys, bent sideways by a two-scale meander (w: 0 beside the named sulci)
  const meander = (p: V3, nn: V3, w: number): V3 => {
    const f = (a: number, b: number): number => 0.0030 * vnoise(p[0] * 72 + a, p[1] * 72, p[2] * 72, seed + b) + 0.0014 * vnoise(p[0] * 165, p[1] * 165 + a, p[2] * 165, seed + b + 1);
    const d: V3 = [f(3.1, 31), f(17.7, 41), f(9.3, 51)];
    return add(p, mul(sub(d, mul(nn, dot(d, nn))), w));
  };
  const val: Seg[] = [];
  let dropped = 0;
  for (let i = 0; i < n; i++) {
    if (!G[i]) continue;
    const p = P[i], nn = N[i], e1 = norm(cross(nn, Math.abs(nn[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])), e2 = cross(nn, e1), R = 0.26 * W[i];
    // quadratic fit f = c + gx·x + gy·y + ½(a x² + 2b xy + d y²) around the point
    const S = Array.from({ length: 6 }, () => new Float64Array(7));
    HP.near(p, R, (j) => {
      const e = sub(P[j], p), r = len(e);
      if (r > R || dot(N[j], nn) < 0.25) return;
      const x = dot(e, e1) / R, y = dot(e, e2) / R, w = (1 - (r * r) / (R * R)) ** 2;
      const b = [1, x, y, 0.5 * x * x, x * y, 0.5 * y * y];
      for (let q = 0; q < 6; q++) { for (let c = 0; c < 6; c++) S[q][c] += w * b[q] * b[c]; S[q][6] += w * b[q] * phi[j]; }
    });
    let bad = false;
    for (let q = 0; q < 6 && !bad; q++) {
      let b = q; for (let c = q + 1; c < 6; c++) if (Math.abs(S[c][q]) > Math.abs(S[b][q])) b = c;
      [S[q], S[b]] = [S[b], S[q]];
      if (Math.abs(S[q][q]) < 1e-9) { bad = true; break; }
      for (let c = 0; c < 6; c++) if (c !== q) { const f = S[c][q] / S[q][q]; for (let e = q; e < 7; e++) S[c][e] -= f * S[q][e]; }
    }
    if (bad) continue;
    const [c0, gx, gy, a, b, d] = S.map((r, q) => r[6] / r[q]);
    const tr = (a + d) / 2, dt = Math.hypot((a - d) / 2, b), l1 = tr + dt; // the larger curvature: across the valley
    if (l1 <= 0.25) continue;
    const th = 0.5 * Math.atan2(2 * b, a - d), cx = Math.cos(th), cy = Math.sin(th);
    const t = -(gx * cx + gy * cy) / l1; // (units of R)
    if (Math.abs(t) * R > 0.62 * H) continue;
    const f0 = c0 + 0.5 * t * (gx * cx + gy * cy);
    // shallowness: weak valleys, a slow random modulation with a few bridges between neighbouring gyri
    let o = 0.0030 * smooth(-0.30, 0.15, f0);
    const v = vnoise(p[0] * 85, p[1] * 85, p[2] * 85, seed + 21);
    o += 0.00035 * (1 + v) * 0.5 + 0.0022 * smooth(0.45, 0.75, v);
    if (CENTRAL.has(G[i])) o += 0.0004;
    if (ORBITAL.has(G[i])) { dropped++; continue; }
    if (dPrim[i] < (TEMPORAL.has(G[i]) ? 0.0085 : 0.0062)) {
      // beside a named sulcus: a parallel fold is dropped, a branch gets shallower towards it
      const k = nearPrim(p, 0.012)[1];
      if (k >= 0) {
        const pt = norm(sub(prim[k].b, prim[k].a)), al = add(mul(e1, -cy), mul(e2, cx)), par = Math.abs(dot(pt, al));
        if (TEMPORAL.has(G[i]) && par > 0.8) o += 0.0040 * smooth(0.0085, 0.0070, dPrim[i]);
        o += par * par * 0.0060 * smooth(0.0062, 0.0030, dPrim[i]) + 0.0004 * smooth(0.006, 0.002, dPrim[i]);
      }
    }
    o += Math.max(0, 0.0056 - ROOM[i]) * 0.2 + (ROOM[i] < 0.001 ? 0.004 : 0);
    if (o > 0.0034) { dropped++; continue; }
    const q = add(p, add(mul(e1, t * R * cx), mul(e2, t * R * cy)));
    const al = mul(add(mul(e1, -cy), mul(e2, cx)), 0.55 * H), wm = smooth(0.0035, 0.012, dPrim[i]);
    o = Math.max(o, BASAL[i]);
    val.push({ a: meander(sub(q, al), nn, wm), b: meander(add(q, al), nn, wm), oa: o, ob: o });
  }
  // drop the crumbs: valley pieces that hang together over less than CRUMB (unless they branch off a named sulcus)
  {
    const HU = new Hash(0.0026), up = val.map((_, i) => i), root = (i: number): number => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; };
    const mid = val.map((v) => mul(add(v.a, v.b), 0.5));
    mid.forEach((p, i) => { HU.near(p, 0.0026, (j) => { if (len(sub(mid[j], p)) < 0.0026) up[root(i)] = root(j); }); HU.add(p, i); });
    const size = new Map<number, number>(), tied = new Set<number>();
    mid.forEach((p, i) => { const r = root(i); size.set(r, (size.get(r) ?? 0) + 1); if (nearPrim(p, 0.012)[0] < 0.0018) tied.add(r); });
    const keep = val.filter((_, i) => { const r = root(i), l = size.get(r)! * H; return l > CRUMB || (tied.has(r) && l > 0.5 * CRUMB); });
    val.length = 0; val.push(...keep);
  }
  // even out the traced pieces: each moves onto the line through its neighbours along the valley, takes their mean
  // direction and shallowness, stands for its share of the length, and rises towards a free end
  const share: number[] = [];
  for (let pass = 0; pass < 3; pass++) {
    const R = 0.0034, mid = val.map((v) => mul(add(v.a, v.b), 0.5)), dir = val.map((v) => norm(sub(v.b, v.a))), HM = new Hash(R);
    mid.forEach((p, i) => HM.add(p, i));
    const next = val.map((v, i): Seg => {
      const p = mid[i], t = dir[i], b = norm(cross(norm(gradient(base, p[0], p[1], p[2]) as V3), t));
      let sw = 0, sx = 0, sxx = 0, sy = 0, sxy = 0, so = 0, dens = 0, lo = 0, hi = 0;
      HM.near(p, R, (j) => {
        const e = sub(mid[j], p), x = dot(e, t), y = dot(e, b), c = dot(dir[j], t);
        if (len(e) > R || Math.abs(c) < 0.75 || Math.abs(y) > 0.0013 + 0.25 * Math.abs(x)) return;
        const g = Math.exp(-(x * x) / (2 * 0.0013 ** 2)); sw += g; sx += g * x; sxx += g * x * x; sy += g * y; sxy += g * x * y; so += g * val[j].oa; dens += Math.exp(-(x * x) / (2 * 0.0009 ** 2)) / (0.0009 * Math.sqrt(2 * Math.PI));
        if (nearPrim(mid[j], 0.012)[0] < 0.0018) { lo = Math.min(lo, -1); hi = Math.max(hi, 1); } else { lo = Math.min(lo, x); hi = Math.max(hi, x); }
      });
      const q = sw * sxx - sx * sx, sl = q > 1e-14 ? (sw * sxy - sx * sy) / q : 0, y0 = (sy - sl * sx) / sw;
      if (pass === 2) share[i] = 1 / dens;
      const o = so / sw + (pass === 2 ? 0.0013 * (1 - smooth(0, R * 0.95, Math.min(-lo, hi))) : 0);
      const m = brainCharts.project(add(p, mul(b, y0))), h = mul(norm(add(t, mul(b, sl))), 0.5 * H);
      return { a: sub(m, h), b: add(m, h), oa: o, ob: o };
    });
    val.splice(0, val.length, ...next);
  }
  const traced = val.length;
  // a few curved side branches notch the pre- and postcentral gyri from the sulci around them, at uneven distances
  let rnd = seed * 7919;
  const rand = () => { rnd = (Math.imul(rnd, 1103515245) + 12345) & 0x7fffffff; return rnd / 0x7fffffff; };
  const HV = new Hash(0.003); val.forEach((v, i) => HV.add(v.a, i));
  const roots: V3[] = [];
  let notches = 0;
  for (let i = 5, sg = 1; i < lines.length; i += 3 + Math.floor(rand() * 5), sg = rand() < 0.5 ? -sg : sg) {
    const p0 = lines[i].p, g0 = norm(gradient(base, p0[0], p0[1], p0[2]) as V3), t = lines[i].t;
    if (roots.some((q) => len(sub(q, p0)) < 0.0145)) continue;
    // leaves the sulcus slanting (35–70° from its course) and bends back towards it
    const sl = (rand() < 0.5 ? -1 : 1) * (0.45 + 0.55 * rand()), l = 0.0060 + 0.0055 * rand(), bend = -sl * (0.5 + 0.6 * rand());
    const side0 = mul(cross(g0, t), sg);
    if (!CENTRAL.has(gyrusAt(norm(sub(add(p0, mul(side0, 0.6 * l)), APEX))))) continue;
    const m = 8, pt: V3[] = [p0]; let q = p0, an = sl;
    for (let j = 0; j < m; j++) { q = brainCharts.project(add(q, mul(add(mul(side0, Math.cos(an)), mul(t, Math.sin(an))), l / m))); an += bend / m; pt.push(q); }
    let free = true;
    for (const e of [pt[5], pt[m]]) HV.near(e, 0.0052, (k) => { if (len(sub(val[k].a, e)) < 0.0052) free = false; });
    if (!free || nearPrim(pt[m], 0.012)[0] < 0.0040) continue;
    const o = (k: number) => 0.0007 + 0.0011 * smooth(0.35, 1, k / m) + 0.0005 * smooth(0.3, 0, k / m);
    for (let j = 0; j < m; j++) { val.push({ a: pt[j], b: pt[j + 1], oa: o(j), ob: o(j + 1) }); HV.add(pt[j], val.length - 1); }
    roots.push(p0); notches++;
  }
  // (a curved axis over the surface: from p0 in direction x, bending by `bend` over its length l)
  const curve = (p0: V3, x: V3, l: number, bend: number, m = 9): V3[] => {
    const pt: V3[] = [p0]; let q = p0, t = x;
    for (let j = 0; j < m; j++) {
      const g = norm(gradient(base, q[0], q[1], q[2]) as V3);
      t = norm(sub(t, mul(g, dot(t, g))));
      q = brainCharts.project(add(q, mul(t, l / m))); pt.push(q);
      const b = cross(g, t); t = norm(add(mul(t, Math.cos(bend / m)), mul(b, Math.sin(bend / m))));
    }
    return pt;
  };
  const push = (pt: V3[], o: (h: number) => number) => {
    for (let j = 0; j + 1 < pt.length; j++) { const f = (k: number, p: V3) => Math.max(o(k / (pt.length - 1)), basal(p)); val.push({ a: pt[j], b: pt[j + 1], oa: f(j, pt[j]), ob: f(j + 1, pt[j + 1]) }); HV.add(pt[j], val.length - 1); }
  };
  // on the temporal lobe oblique branches from the long sulci cross the gyri or end inside them (Y-junctions)
  let bridges = 0, stg = 0;
  {
    const from: V3[] = [];
    for (const s of brainSulci(side === 1)) {
      if (s.l !== 'nerv_superior_temporal_sulcus' && s.l !== 'nerv_inferior_temporal_sulcus' && s.l !== 'nerv_occipitotemporal_sulcus') continue;
      let run = 0.006 + 0.010 * rand(), sg = rand() < 0.5 ? 1 : -1;
      for (let i = 0; i + 1 < s.P.length; i++) {
        const l = len(sub(s.P[i + 1], s.P[i])); run -= l;
        if (run > 0) continue;
        const p0 = lerp3(s.P[i + 1], s.P[i], Math.min(1, -run / l)), t = norm(sub(s.P[i + 1], s.P[i])), g = norm(gradient(base, p0[0], p0[1], p0[2]) as V3);
        const near = from.some((q) => len(sub(q, p0)) < 0.0085);
        run += 0.013 + 0.012 * rand(); sg = rand() < 0.7 ? -sg : sg;
        if (near) continue;
        const an = (rand() < 0.62 ? 1 : -1) * (0.45 + 0.45 * rand()), x = add(mul(cross(g, t), sg * Math.cos(an)), mul(t, Math.sin(an)));
        const L0 = 0.0085 + 0.0085 * rand(), bend = -Math.sign(an) * sg * (0.3 + 0.9 * rand()) * (rand() < 0.75 ? -1 : 1), pt = curve(p0, x, L0, bend);
        // stops short of, or runs into, the next sulcus: never along it
        let k = 2; while (k < pt.length && nearPrim(pt[k], 0.012)[0] > 0.0016 + 0.0009 * k * (k < 4 ? 0 : 1) * 0.3) k++;
        let cut = pt.slice(0, k + 1); if (cut.length < 5) continue;
        // (the superior temporal gyrus stays one long band: two short notches, no cuts across it)
        const across = gyrusAt(norm(sub(pt[3], APEX))) !== 'nerv_superior_temporal_gyrus';
        if (!across) { if (stg++ > 1) continue; cut = cut.slice(0, 6); }
        push(cut, (h) => 0.0003 + (k < pt.length && across ? 0.0004 : 0.0013 * smooth(0.5, 1, h)));
        from.push(p0, cut[cut.length - 1]); bridges++;
      }
    }
  }
  // what is still a bare field gets a sulcus of its own, bent along the folds around it
  let fills = 0;
  {
    const need = (i: number) => (CENTRAL.has(G[i]) ? 0.0078 : G[i] === 'nerv_temporal_pole' ? 0.0064 : 0.0070);
    const dist = new Float32Array(n);
    const measure = (i: number) => { let d = dPrim[i]; HV.near(P[i], 0.0085, (k) => { const e = segDist({ ...val[k], oa: 0, ob: 0 }, P[i]); if (e < d) d = e; }); return Math.min(d, 0.0095); };
    for (let i = 0; i < n; i++) dist[i] = G[i] && !ORBITAL.has(G[i]) ? measure(i) : 0;
    for (; fills < 90; fills++) {
      let b = -1, bv = 0; for (let i = 0; i < n; i++) { const v = dist[i] - need(i); if (v > bv) { bv = v; b = i; } }
      if (b < 0) break;
      // it branches off the sulcus it reaches first (of a few slanting courses) and ends free on the other side
      const other = (p: V3) => { let d = nearPrim(p, 0.012)[0]; HV.near(p, 0.004, (k) => { const e = segDist({ ...val[k], oa: 0, ob: 0 }, p); if (e < d) d = e; }); return d; };
      let best: V3[] = [], bend = 0, x = O[b];
      for (let q = 0; q < 12; q++) {
        const g = N[b], an = (q >> 1) * 0.33 * (q & 1 ? 1 : -1) + (q >= 6 ? Math.PI : 0), y = add(mul(O[b], Math.cos(an)), mul(cross(g, O[b]), Math.sin(an))), bd = (rand() - 0.5) * 1.6;
        const c = curve(P[b], y, 0.0150, bd, 15); let k = 1; while (k < c.length && other(c[k]) > 0.0008) k++;
        if (k < c.length && (!best.length || k + 2 < best.length)) { best = c.slice(0, k + 1); bend = bd; x = y; }
      }
      if (!best.length) best = curve(P[b], x, 0.0045, 0.3, 5);
      const p2 = curve(P[b], mul(x, -1), 0.0030 + 0.0035 * rand(), -bend * 0.5 + (rand() - 0.5) * 0.8, 5);
      push([...p2.slice(1).reverse(), ...best], (h) => 0.0006 + 0.0012 * smooth(0.30, 0, h));
      HP.near(P[b], 0.018, (j) => { if (dist[j]) dist[j] = Math.min(dist[j], measure(j)); });
      dist[b] = 0;
    }
  }
  console.log(`${notches} side branches, ${bridges} bridges on the temporal lobe, ${fills} filled fields`);
  console.log(`side ${side}: ${val.length} valley pieces (≈ ${(val.length * H * 100).toFixed(0)} cm), ${dropped} dropped; named ${(lines.length * 0.15).toFixed(0)} cm`);

  // ── 5. distance to the axes
  const all = [...prim, ...val], HA = new Hash(0.003);
  /** Points along the axes: position, length, σ², normal. */
  const AP: V3[] = [], AL: number[] = [], AS: number[] = [], AN: V3[] = [], AI: number[] = [];
  all.forEach((s, i) => {
    const l = len(sub(s.b, s.a)), m = Math.max(1, Math.ceil(l / 0.0005));
    for (let j = 0; j < m; j++) {
      const h = (j + 0.5) / m, p = add(s.a, mul(sub(s.b, s.a), h)), o = s.oa + (s.ob - s.oa) * h;
      HA.add(p, AP.length); AP.push(p); AL.push((i >= prim.length && i < prim.length + traced ? Math.min(0.0025, share[i - prim.length]) : l) / m); AS.push(o * o); AI.push(i);
      AN.push(j && i === AI[AI.length - 2] ? AN[AN.length - 1] : norm(gradient(base, p[0], p[1], p[2]) as V3));
    }
  });
  const CAP = 0.0062, REACH = 0.0125;
  // (the exact distance close to an axis: to the pieces themselves, the traced ones lengthened until they overlap)
  const SEG = all.map((s, i) => { if (i < prim.length || i >= prim.length + traced) return s; const e = mul(sub(s.b, s.a), 0.75); return { a: sub(s.a, e), b: add(s.b, e), oa: s.oa, ob: s.ob }; });
  const field = (p: V3, nn: V3): number => {
    let f = 0, e = 1;
    HA.near(p, REACH, (i) => {
      const x = AP[i][0] - p[0], y = AP[i][1] - p[1], z = AP[i][2] - p[2], r2 = x * x + y * y + z * z;
      if (r2 > REACH * REACH) return;
      const c = smooth(-0.35, 0.35, dot(AN[i], nn)), q = r2 + AS[i];
      if (c <= 0) return;
      f += (c * AL[i]) / (Math.sqrt(q + 1e-8) * (q + 1e-8));
      if (c > 0.5 && q < 0.0032 ** 2) { const s = SEG[AI[i]], ab = sub(s.b, s.a), h = Math.max(0, Math.min(1, dot(sub(p, s.a), ab) / (dot(ab, ab) || 1))), o = s.oa + (s.ob - s.oa) * h, v = sub(p, add(s.a, mul(ab, h))), k = dot(v, v) + o * o; if (k < e) e = k; }
    });
    const far = Math.sqrt(2 / (f + 1e-9)), near = Math.sqrt(e);
    // (beside an axis the point sum is not a line any more)
    return Math.min(CAP, near + (far - near) * smooth(0.0007, 0.0020, near));
  };
  const out: number[] = [];
  const s0 = new Float32Array(n);
  if (preview) for (let i = 0; i < n; i++) s0[i] = G[i] ? field(P[i], N[i]) : CAP;
  for (let f = 0; f < 6; f++) {
    const m = FACES[f], h = (m - 1) / 2 - BORDER;
    for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) {
      const d = faceDir(f, (i - (m - 1) / 2) / h, (j - (m - 1) / 2) / h), p = brainCharts.project(add(APEX, d));
      let best = 1, hid = 0;
      HP.near(p, 0.003, (k) => { const r = len(sub(P[k], p)); if (r < best) { best = r; hid = G[k] ? 0 : 1; } });
      let q = field(p, norm(gradient(base, p[0], p[1], p[2]) as V3));
      if (hid && q > 0.002) q = CAP;
      out.push(Math.min(255, Math.round(Math.sqrt(q * q + SOFT * SOFT) / STEP)));
    }
  }
  if (preview) {
    mkdirSync(preview, { recursive: true });
    const X = 900, Y = 640, views: [string, (a: number, b: number) => [V3, V3]][] = [
      ['lateral', (a, b) => [[0.12, 1.672 - b * 0.066, 0.0 - a * 0.093], [-1, 0, 0]]],
      ['top', (a, b) => [[0.036 + b * 0.066, 1.80, 0.0 - a * 0.093], [0, -1, 0]]],
    ];
    for (const [name, ray] of views) {
      const img = new Uint8Array(X * Y * 3);
      for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++) {
        const [o, dir] = ray((x / X) * 2 - 1, (y / Y) * 2 - 1);
        let t = 0, d = 1; for (let k = 0; k < 60; k++) { d = evalD(base, o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t); if (d < 1e-4 || t > 0.25) break; t += d; }
        if (d >= 1e-3) continue;
        const p: V3 = [o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t];
        let b = 1, k = 0; HP.near(p, 0.003, (j) => { const r = len(sub(P[j], p)); if (r < b) { b = r; k = j; } });
        const c = Math.min(255, (s0[k] / CAP) * 255), prm = dPrim[k] < 0.0012, q = (y * X + x) * 3;
        img[q] = prm ? 255 : c; img[q + 1] = c; img[q + 2] = c;
      }
      writeFileSync(`${preview}/gyri_${side}_${name}.png`, encodePNG(X, Y, img));
    }
  }
  return Uint8Array.from(out);
}

const maps = [0, 1].map((s) => { console.time(`side ${s}`); const r = hemisphere(s); console.timeEnd(`side ${s}`); return r; });
const bytes = Buffer.alloc(maps[0].length * 2);
let k = 0;
for (const m of maps) { let o = 0; for (const w of FACES) for (let y = 0; y < w; y++) for (let x = 0; x < w; x++, o++, k++) bytes[k] = (m[o] - (x ? m[o - 1] : 0)) & 255; }
const b64 = bytes.toString('base64');
writeFileSync(new URL('../../src/sdf/gyriMap.ts', import.meta.url), `/**
 * Map of the cortical sulci (sdf/gyri.ts 'gyri'). GENERATED by tools/brain/bakeGyri.ts — do not edit.
 * Per hemisphere six cube faces (+x −x +y −y +z −z around GYRI_APEX, GYRI_FACES texels wide, 2 of them a
 * border): √(s² + GYRI_SOFT²) / GYRI_STEP, s = distance to the axis of the nearest sulcus; rows stored as
 * differences mod 256, base64.
 */
export const GYRI_APEX: readonly [number, number, number] = [${APEX.join(', ')}];
export const GYRI_STEP = ${STEP}, GYRI_SOFT = ${SOFT};
export const GYRI_FACES: readonly number[] = [${FACES.join(', ')}];
export const GYRI_MAP = '${b64}';
`);
console.log(`gyriMap.ts: ${bytes.length} texels, base64 ${(b64.length / 1024).toFixed(0)} KB, gzipped ${(gzipSync(b64).length / 1024).toFixed(0)} KB`);
