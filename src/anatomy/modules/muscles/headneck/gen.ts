/**
 * Ribbon generator of the head and neck muscles (dev tool, not part of the app bundle): bakes ./plates.ts from
 * ./strips.ts against the built anatomy (all modules but the muscles; the trunk muscles are obstacles).
 *
 *   npx tsx src/anatomy/modules/muscles/headneck/gen.ts                 all strips and tubes
 *   ONLY=scm,omohyoid npx tsx src/anatomy/modules/muscles/headneck/gen.ts   only these (the rest is kept)
 *   npx tsx …/gen.ts <strips.ts|-> <out plates.ts>                         other spec / output file
 *   DEBUG=scm (or '*')  prints the violations of every repair round
 *
 * Strips → ribbons (./ribbon.ts). The centre line of a strip (Catmull–Rom through its points) is cast onto the
 * body hull along its direction every 0.5 mm and resampled on the skin into stations every `step` mm. At every
 * station: the smoothed skin normal, the outer face `depth` under the skin surface ('skin' mode), or the inner
 * face on the first structure beneath along the cast ('deep' mode: 0.3 mm into a bone, or `clr` from a soft
 * structure); where the soft tissue is thin and the strip is `visible`, the sheet rises to the skin limit and
 * thins so that it stays above the bone (down to `minT`); the radius of the sheet across the fibres follows the
 * skin (fitted at the mid-surface level). Depth, thickness, width and curvature are smoothed along the line. The
 * sweeps are kept regular: the sheet normal of a row is made perpendicular to the mid-surface line, the radius
 * across stays ≤ RB_FOLD / (rate at which that normal turns away along the line) and changes along the line by
 * ≤ RB_SLOPE per metre (otherwise the inner sweep of one station would hollow out its neighbours).
 * The ribbon is then verified on its real surface (samples on both faces, the edges and the rounded ends,
 * Newton-projected onto the compiled solid, on the left side and the mirrored right side) and repaired station by
 * station (spread to the neighbours, so that the shape stays smooth):
 *   skin      every surface point at hull field ≤ −5.0 mm (≥ 1 mm under the inner surface of the 4 mm skin
 *             shell): the station sinks;
 *   soft      ≥ clr from organs / vessels / nerves / glass / lumens / body-layer walls (≥ 1.1 mm) / trunk muscles
 *             (0.3 mm) / the strips named in `under` (0.3 mm) / reserved corridors (CLEARANCE, also measured from
 *             their centre lines with the evaluated SDF, as the validator does): an obstacle under the inner face
 *             thins the sheet from beneath (then raises it up to the skin limit), one above it sinks it, one at
 *             the side narrows it; bones may be touched.
 *   hole      the sheet must be solid at every station (middle and half way to the edges): where it is not, the
 *             radius across shrinks around the station.
 * Stations that still conflict after the repairs are cut out (the ribbon splits into runs). Deep tubes are
 * nudged away from obstacles on both sides of the body and thinned where they still lack room.
 */
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { buildAnatomy } from '../../../registry';
import { loadModules } from '../../../../../tools/lib/loadModules';
import { evalD, evalInfo, gradient } from '../../../../sdf/evalScalar';
import { prune } from '../../../../sdf/prune';
import { compile } from '../../../../sdf/compile';
import * as S from '../../../../sdf/build';
import type { CNode, V3, Box } from '../../../../sdf/types';
import type { Strip, TubeSpec } from './strips';
import { catmullRom, catmullRomRadii } from '../../../../sdf/math';
import { ribbonNode, bandNode, runBox, RIB } from './ribbon';
import { buildHead } from '../../body/head';
import { buildTrunk } from '../../body/torso';
import { pruneTo } from './prune';

const HERE = dirname(fileURLToPath(import.meta.url));
const specFile = process.argv[2] && process.argv[2] !== '-' ? process.argv[2] : join(HERE, 'strips.ts');
const outFile = process.argv[3] ?? join(HERE, 'plates.ts');
const only = process.env.ONLY?.split(',');
const DEBUG = process.env.DEBUG;
const { STRIPS, TUBES } = (await import(specFile)) as { STRIPS: Strip[]; TUBES: TubeSpec[] };
let OLD: Record<string, number[][][]> = {};
try { OLD = (await import(outFile)).RIBBONS ?? {}; } catch { /* none */ }
const t0 = Date.now();
const EXTRA_CLR = Number(process.env.EXTRA_CLR ?? 0.3) / 1000; // trunk muscles: contact allowed (this clearance)
const mods = (await loadModules()).filter((m) => m.id !== 'muscles');
const A = buildAnatomy(mods);
console.error(`anatomy ${((Date.now() - t0) / 1000).toFixed(1)} s`);
const hull = (A.hullGeo ?? A.hull) as CNode;
const G = (id: string) => (A.layers[id as 'body'].geo ?? A.layers[id as 'body'].root) as CNode | null;
const SOFT: CNode[] = [G('organs'), G('vessels'), G('nervous'), G('glass'), A.lumens as CNode].filter(Boolean) as CNode[];
const SOFT_EXTRA: CNode[] = [];
const RES0 = { tissue: () => 0, label: () => 0 } as never;
// reserved corridors of other modules (landmarks.ts CORRIDORS): ≥ CLEARANCE (+0.1 mm) from every strip and tube
const { CORRIDORS, CLEARANCE, samplePolyline } = await import('../../../landmarks');
const CORRS = (CORRIDORS as { pts: V3[]; r: number; allow?: string[] }[]).filter((c) => !c.allow?.includes('muscles'));
const CORR: CNode = compile(S.union(...CORRS.flatMap((c) => c.pts.slice(1).map((p, i) => S.capsule(c.pts[i], p, c.r)))), RES0);
const CORR_CLR = (CLEARANCE as number) + 0.0001;
// the validator measures the corridors from their centre lines with the evaluated SDF of the module
const CORR_PTS: { q: V3; r: number }[] = CORRS.flatMap((c) => (samplePolyline(c.pts, 0.002) as V3[]).map((q) => ({ q, r: c.r })));
const BODY = G('body')!;
const BONE = G('skeleton')!;
// the trunk and limb muscles (muscles agent) are obstacles too: the strips must not merge into them
try {
  const mm = (await import('../../muscles')).musclesModule;
  const o = mm.build();
  const nodes = (o.solids ?? []).slice(0, 2).map((s: { node: unknown }) => s.node);
  SOFT_EXTRA.push(compile(S.union(...(nodes as never[])), RES0));
  console.error('trunk muscles loaded as obstacles');
} catch (e) { console.error('no trunk muscles: ' + (e as Error).message.split('\n')[0]); }

const nrm = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const add = (a: V3, b: V3, s = 1): V3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const crs = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const perp = (v: V3, n: V3): V3 => nrm(add(v, n, -dot(v, n)));
const lerp3 = (a: V3, b: V3, u: number): V3 => [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u];
const mx = (p: V3): V3 => [-p[0], p[1], p[2]];
const MM = 0.001;

type P = CNode | null;
const pr = (n: CNode, c: V3, r: number): P => {
  const b: Box = [c[0] - r, c[1] - r, c[2] - r, c[0] + r, c[1] + r, c[2] + r] as Box;
  const x = prune(n, b, 0.002);
  return typeof x === 'string' ? (x === 'FULL' ? n : null) : x;
};
/** Compiled ribbons of the strips generated so far (obstacles for strips that lie `under` them). */
const GEN = new Map<string, CNode>();
/** The solid of one run as the module builds it (util.ts stripL): a ribbon, or a skin band cut by its outline. */
const BODY_HULL = S.union(buildHead(), buildTrunk());
function runNode(rows: number[][], band?: [number, number]) {
  if (!band) return ribbonNode(rows);
  const h = pruneTo(BODY_HULL, runBox(rows, band[1] / 1000 + 0.004), 0.002);
  if (!h) throw new Error('no hull at a band');
  return bandNode(rows, h, band[0] / 1000, band[1] / 1000);
}
const BANDS = new Map(STRIPS.map((s) => [s.id, s.band]));
const runsNode = (runs: number[][][], band?: [number, number]) => compile(S.union(...runs.map((r) => runNode(r, band))), RES0);
for (const [id, runs] of Object.entries(OLD)) if (runs.length) GEN.set(id, runsNode(runs, BANDS.get(id)));
let UNDER: CNode[] = [];
let USE_WALLS = true;
let EXTRA_NOW = EXTRA_CLR;
/** Local evaluators around c (radius r): bone, hull, soft obstacles (signed clearance-adjusted). */
function local(c: V3, r: number, clrV = 0.0016) {
  const h = pr(hull, c, r);
  const soft = SOFT.map((n) => pr(n, c, r)).filter(Boolean) as CNode[];
  const extra = [...SOFT_EXTRA, ...UNDER].map((n) => pr(n, c, r)).filter(Boolean) as CNode[];
  const body = pr(BODY, c, r);
  const bone = pr(BONE, c, r);
  const corr = pr(CORR, c, r);
  return {
    B: (p: V3) => (bone ? evalD(bone, p[0], p[1], p[2]) : 1),
    H: (p: V3) => (h ? evalD(h, p[0], p[1], p[2]) : 1),
    who: (p: V3) => {
      const names = ['organs', 'vessels', 'nervous', 'glass', 'lumens'];
      let v = 1, w = '-';
      SOFT.forEach((n, i) => { const d = evalD(n, p[0], p[1], p[2]); if (d < v) { v = d; w = names[i]; } });
      if (USE_WALLS) { const d = evalD(BODY, p[0], p[1], p[2]) + Math.max(0, clrV - 0.0011); if (d < v) { v = d; w = 'body'; } }
      [...SOFT_EXTRA, ...UNDER].forEach((n) => { const e = evalD(n, p[0], p[1], p[2]) + clrV - EXTRA_NOW; if (e < v) { v = e; w = 'muscle'; } });
      { const e = evalD(CORR, p[0], p[1], p[2]) + clrV - CORR_CLR; if (e < v) { v = e; w = 'corridor'; } }
      const full = w === 'lumens' ? A.lumens : w === 'muscle' || w === 'corridor' ? null : A.layers[w as 'body'].root;
      const lab = full ? A.labels[evalInfo(full as CNode, p[0], p[1], p[2]).lid]?.key : '';
      return `${w}:${lab}:${(v * 1000).toFixed(2)}`;
    },
    soft: (p: V3) => {
      let v = 1;
      for (const n of soft) { const d = evalD(n, p[0], p[1], p[2]); if (d < v) v = d; }
      if (body && USE_WALLS) { const d = evalD(body, p[0], p[1], p[2]) + Math.max(0, clrV - 0.0011); if (d < v) v = d; }
      for (const n of extra) { const d = evalD(n, p[0], p[1], p[2]) + clrV - EXTRA_NOW; if (d < v) v = d; }
      if (corr) { const d = evalD(corr, p[0], p[1], p[2]) + clrV - CORR_CLR; if (d < v) v = d; }
      return v;
    },
  };
}
type Loc = ReturnType<typeof local>;
function cast(p: V3, dir: V3): V3 | null {
  const d0 = nrm(dir);
  // start on the nearest outside point behind p (a far start may lie inside another part of the body)
  let back = 0.004;
  while (back < 0.08) { const o = add(p, d0, -back); if (evalD(hull, o[0], o[1], o[2]) > 0.0005) break; back += 0.002; }
  if (back >= 0.08) return null;
  const o = add(p, d0, -back);
  let s = 0;
  for (let k = 0; k < 800 && s < 0.2; k++) {
    const q = add(o, d0, s);
    const d = evalD(hull, q[0], q[1], q[2]);
    if (d < 0.00002) return q;
    s += Math.max(d * 0.8, 0.00002);
  }
  return null;
}
/** Newton projection onto the hull field level −lvl. */
function toLevel(p: V3, lvl: number): V3 {
  let q = p;
  for (let i = 0; i < 8; i++) {
    const d = evalD(hull, q[0], q[1], q[2]) + lvl;
    if (Math.abs(d) < 0.00001) break;
    const g = nrm(gradient(hull, q[0], q[1], q[2]));
    q = add(q, g, -Math.max(-0.01, Math.min(0.01, d)));
  }
  return q;
}
/** Smooth a per-station array along the line (closed: wrap around). */
function smoothArr(v: number[], closed: boolean, passes = 2, keepMin = false): number[] {
  let a = v.slice();
  const n = a.length;
  for (let p = 0; p < passes; p++) {
    const b = a.slice();
    for (let i = 0; i < n; i++) {
      const g = (j: number) => a[closed ? (j + n) % n : Math.max(0, Math.min(n - 1, j))];
      const s = (g(i - 2) + 2 * g(i - 1) + 3 * g(i) + 2 * g(i + 1) + g(i + 2)) / 9;
      b[i] = keepMin ? Math.min(a[i], s) : s;
    }
    a = b;
  }
  return a;
}

const report: string[] = [];
const out: Record<string, number[][][]> = { ...OLD };
const SKIN = 5.0 * MM;          // the surface stays at hull ≤ −SKIN
const OD_MIN = 5.12 * MM;       // shallowest outer face the placement uses
const RMAX = 0.060;             // flattest sheet across

interface St {
  q: V3; n: V3; tg: V3; e: V3; dir: V3; deep: boolean;
  od: number; t: number; a: number; rb: number; rbMax: number;
  innerTight: boolean; drop: boolean;
  /** Effective radius across (regularised, see rbAll) and the rotation rate of the normal along the line (1/m). */
  rbE: number; kap: number; rbCap: number;
  /** Normal of the sheet: the station normal made perpendicular to the mid-surface line (rows, sweeps). */
  nP: V3;
}

/** Slope limit of the radius across along the line (|Δrb| per metre of the line). */
const RB_SLOPE = 0.5;
/** The radius across stays ≤ RB_FOLD / (rotation rate of the normal along the line): the inner sweep never folds. */
const RB_FOLD = 0.8;

for (const st of STRIPS) {
  if (only && !only.includes(st.id)) continue;
  const ts = Date.now();
  UNDER = (st.under ?? []).map((id) => GEN.get(id)).filter(Boolean) as CNode[];
  USE_WALLS = st.walls !== false;
  EXTRA_NOW = st.trunkClr !== undefined ? st.trunkClr / 1000 : EXTRA_CLR;
  const closed = !!st.closed;
  const n0 = st.pts.length;
  const arr = (v: number | number[] | undefined, d: number) => (v === undefined ? st.pts.map(() => d) : typeof v === 'number' ? st.pts.map(() => v) : v);
  const W = arr(st.w, 8), T = arr(st.t, 1.5), DP = arr(st.depth, 5.6);
  const D0 = st.dirs ?? st.pts.map(() => st.dir ?? [0, 0, -1] as V3);
  const MD = typeof st.mode === 'object' ? st.mode : st.pts.map(() => st.mode ?? 'skin');
  const clr = (st.clr ?? 1.6) * MM;
  const minT = (st.minT ?? 1.0) * MM;
  const aMin = (st.minW ?? 2.0) * MM / 2;
  const step = (st.step ?? 2.5) * MM;
  const BAND = st.band;
  const VIS = st.visible !== false && !BAND;
  // dense centre line with attributes (Catmull–Rom on the points, linear attributes), cast onto the skin
  const segs = closed ? n0 : n0 - 1;
  const NS = 48;
  const at = (i: number) => closed ? st.pts[((i % n0) + n0) % n0] : st.pts[Math.max(0, Math.min(n0 - 1, i))];
  const dense: { q: V3; w: number; t: number; d: number; dir: V3; deep: boolean }[] = [];
  for (let i = 0; i < segs; i++) {
    const p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
    const j = (i + 1) % n0;
    for (let s = 0; s < NS || (!closed && i === segs - 1 && s === NS); s++) {
      const u = s / NS, u2 = u * u, u3 = u2 * u;
      const p = [0, 1, 2].map((c) => 0.5 * (2 * p1[c] + (-p0[c] + p2[c]) * u + (2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c]) * u2 + (-p0[c] + 3 * p1[c] - 3 * p2[c] + p3[c]) * u3)) as V3;
      const L = (a: number[]) => a[i] * (1 - u) + a[j] * u;
      const da = nrm(D0[i] as V3), db = nrm(D0[j] as V3);
      const dir = nrm(lerp3(da, db, u));
      const q = cast(p, dir);
      if (q) dense.push({ q, w: L(W), t: L(T), d: L(DP), deep: MD[u < 0.5 ? i : j] === 'deep', dir });
    }
  }
  // stations every `step` along the skin
  const cum = [0];
  for (let i = 1; i < dense.length; i++) cum.push(cum[i - 1] + Math.hypot(...sub(dense[i].q, dense[i - 1].q)));
  const Ltot = cum[cum.length - 1] + (closed ? Math.hypot(...sub(dense[0].q, dense[dense.length - 1].q)) : 0);
  const nSt = closed ? Math.max(6, Math.round(Ltot / step)) : Math.max(1, Math.round(Ltot / step)) + 1;
  const sts: St[] = [];
  for (let s = 0; s < nSt; s++) {
    const L = closed ? (s / nSt) * Ltot : nSt === 1 ? 0 : (s / (nSt - 1)) * Ltot;
    let i = 0; while (i < cum.length - 2 && cum[i + 1] < L) i++;
    const j = Math.min(dense.length - 1, i + 1);
    const u = cum[j] > cum[i] ? Math.max(0, Math.min(1, (L - cum[i]) / (cum[j] - cum[i]))) : 0;
    const A0 = dense[i], A1 = dense[j];
    const q = lerp3(A0.q, A1.q, u);
    const qq = cast(q, A0.dir) ?? q;
    sts.push({
      q: qq, n: [0, 0, 1], tg: [0, 1, 0], e: [1, 0, 0], dir: A0.dir, deep: A0.deep,
      od: (A0.d + (A1.d - A0.d) * u) * MM, t: (A0.t + (A1.t - A0.t) * u) * MM, a: (A0.w + (A1.w - A0.w) * u) * MM / 2,
      rb: RMAX, rbMax: RMAX, innerTight: false, drop: false, rbE: RMAX, kap: 0, rbCap: RMAX, nP: [0, 0, 1],
    });
  }
  const N = sts.length;
  const idx = (i: number) => closed ? (i + N) % N : Math.max(0, Math.min(N - 1, i));
  // smoothed normals and the frame
  // the sheet normal: the skin normal, or the cast direction reversed (`normal: 'cast'`: the sheet lies across the
  // cast — in the lips the skin normal turns with the curl of the lip)
  const n1 = sts.map((s) => st.normal === 'cast' ? nrm([-s.dir[0], -s.dir[1], -s.dir[2]]) : nrm(gradient(hull, s.q[0], s.q[1], s.q[2])));
  sts.forEach((s, i) => {
    let v: V3 = [0, 0, 0];
    for (let k = -2; k <= 2; k++) v = add(v, n1[idx(i + k)], 3 - Math.abs(k));
    s.n = nrm(v);
  });
  sts.forEach((s, i) => {
    const a = sts[idx(i + 1)].q, b = sts[idx(i - 1)].q;
    s.tg = N > 1 ? perp(sub(a, b), s.n) : perp([0, 1, 0], s.n);
    s.e = nrm(crs(s.tg, s.n));
  });

  // initial placement: depth of the outer face and thickness
  for (const s of sts) {
    if (BAND) { s.od = BAND[0] * MM; s.t = (BAND[1] - BAND[0]) * MM; continue; }
    const Lq = local(s.q, s.a + s.od + s.t + 0.012, clr);
    if (s.deep) {
      // along the cast direction: the outer face at the skin limit or deeper, the inner face on the first structure
      // beneath (bone: 0.3 mm into it; soft: at the clearance)
      const dc = nrm(s.dir);
      const cosn = Math.max(0.3, -dot(dc, s.n));
      let uo = 0.002;
      for (; uo < 0.03; uo += 0.0001) { const p = add(s.q, dc, uo); if (Lq.H(p) <= -(OD_MIN + 0.0001)) break; }
      let u = uo;
      for (; u < uo + 0.03; u += 0.0001) { const p = add(s.q, dc, u); if (Lq.soft(p) < clr + 0.0002 || Lq.B(p) < -0.0003) break; }
      const outer = Math.max(uo, u - s.t / cosn);
      s.t = Math.max(minT, (u - outer) * cosn);
      s.od = Math.max(OD_MIN, outer * cosn);
    } else if (VIS) {
      // keep the sheet above the bone where the soft tissue allows it: bone depth under the station (median of
      // samples across the strip)
      const bd: number[] = [];
      for (const u of [-0.8, -0.4, 0, 0.4, 0.8]) {
        const q = cast(add(s.q, s.e, u * s.a), s.dir) ?? s.q;
        let d = 0.0005;
        for (; d < 0.03; d += 0.0001) { const p = add(q, s.n, -d); if (Lq.B(p) < 0) break; }
        bd.push(d);
      }
      bd.sort((x, y) => x - y);
      const b = bd[1];
      const room = b - OD_MIN - 0.0001;
      if (room >= s.t) s.od = Math.max(OD_MIN, Math.min(s.od, b - s.t - 0.0001));
      else { s.t = Math.max(minT, room); s.od = OD_MIN; }
    }
    s.od = Math.max(OD_MIN, s.od);
  }
  // across radius: fitted at the mid-surface level; ≤ 0.7 × the convex radius along the line
  const mid = (s: St) => add(s.q, s.n, -(s.od + s.t / 2));
  for (const s of sts) {
    const L = s.od + s.t / 2;
    const span = Math.max(s.a, 0.005); // a wider chord: the sagitta of a narrow strip is lost in the noise
    const pts = [-1, 1].map((u) => { const q = cast(add(s.q, s.e, u * span), s.dir); return q ? toLevel(add(q, nrm(gradient(hull, q[0], q[1], q[2])), -L), L) : null; });
    const c0 = toLevel(mid(s), L);
    let rb = RMAX;
    if (pts[0] && pts[1]) {
      const m = lerp3(pts[0], pts[1], 0.5), h = Math.hypot(...sub(pts[1], pts[0])) / 2, sg = dot(sub(c0, m), s.n);
      if (sg > 1e-5) rb = Math.min(RMAX, (h * h + sg * sg) / (2 * sg));
    }
    s.rb = rb;
  }
  sts.forEach((s, i) => {
    if (N < 3) return;
    const a = mid(sts[idx(i - 2)]), b = mid(s), c = mid(sts[idx(i + 2)]);
    if (!closed && (i < 2 || i > N - 3)) return;
    const m = lerp3(a, c, 0.5), h = Math.hypot(...sub(c, a)) / 2, sg = dot(sub(b, m), s.n);
    if (sg > 1e-5) s.rbMax = Math.min(RMAX, 0.7 * (h * h + sg * sg) / (2 * sg));
  });
  {
    const rbMax = smoothArr(sts.map((s) => s.rbMax), closed, 2, true);
    const rb = smoothArr(sts.map((s) => s.rb), closed, 6);
    const od = smoothArr(sts.map((s) => s.od), closed, 2);
    const t = smoothArr(sts.map((s) => s.t), closed, 2);
    sts.forEach((s, i) => { s.rbMax = rbMax[i]; s.rb = Math.min(rb[i], rbMax[i]); if (!BAND) { s.od = Math.max(OD_MIN, od[i]); s.t = Math.max(minT, t[i]); } });
  }
  /**
   * Effective radii across (s.rbE): the fitted radius, flat enough for the width (≥ 1.15 a), capped where the
   * normal turns away along the line (≤ RB_FOLD / rate: the inner sweep D = C − rb·n never folds back onto the
   * sheet), then slope-limited along the line (|Δrb| ≤ RB_SLOPE × distance, both directions: a jump of the radius
   * would let the inner sweep of one station hollow out its neighbours), never below t/2 + 1.5 mm.
   */
  const rbAll = () => {
    const r = sts.map((s) => {
      let v = Math.max(s.rb, s.a * 1.15, s.t / 2 + 0.003);
      if (s.kap > 1e-6) v = Math.min(v, RB_FOLD / s.kap);
      return Math.max(Math.min(v, s.rbCap), s.t / 2 + 0.0015, 0.004);
    });
    const dist = (i: number, j: number) => Math.hypot(...sub(sts[i].q, sts[j].q));
    for (let pass = 0; pass < (closed ? 3 : 1); pass++) {
      for (let i = 1; i < N + (closed ? 1 : 0); i++) { const a = idx(i - 1), b = idx(i); r[b] = Math.min(r[b], r[a] + RB_SLOPE * dist(a, b)); }
      for (let i = N - 2; i >= (closed ? -1 : 0); i--) { const a = idx(i + 1), b = idx(i); r[b] = Math.min(r[b], r[a] + RB_SLOPE * dist(a, b)); }
    }
    sts.forEach((s, i) => { s.rbE = Math.max(r[i], s.t / 2 + 0.0015, 0.004); });
  };
  /**
   * Frame of the sweeps: the sheet normal nP ⟂ the mid-surface line (where the depth changes along the line the
   * station normal leans along it: the inner sweep of a neighbour would come nearer than rb and hollow the sheet
   * out), and how fast nP turns away along the line (diverging normals: the offset line D = C − rb·nP folds where
   * rb exceeds 1 / rate; the largest over ±2 stations).
   */
  const frameAll = () => {
    const C = sts.map((s) => mid(s));
    sts.forEach((s, i) => {
      const j0 = idx(i - 1), j1 = idx(i + 1);
      s.nP = N > 1 && j0 !== j1 ? perp(s.n, nrm(sub(C[j1], C[j0]))) : s.n;
    });
    const k0 = sts.map((s, i) => {
      const j0 = idx(i - 1), j1 = idx(i + 1);
      if (N < 3 || j0 === j1) return 0;
      const T = sub(C[j1], C[j0]), ds = Math.hypot(...T);
      return ds > 1e-6 ? Math.max(0, dot(sub(sts[j1].nP, sts[j0].nP), T) / (ds * ds)) : 0;
    });
    sts.forEach((s, i) => { s.kap = Math.max(...[-2, -1, 0, 1, 2].map((k) => k0[idx(i + k)])); });
  };
  frameAll();
  rbAll();
  const rbOf = (s: St) => s.rbE;
  const rowOf = (s: St): number[] => {
    const c = add(s.q, s.n, -(s.od + s.t / 2));
    return [...c, ...s.nP, s.a, s.t, rbOf(s)];
  };
  /** Runs of the live stations (closed and whole: one run with the first row repeated). */
  const runsOf = (): { rows: number[][]; ids: number[] }[] => {
    const live = sts.map((s) => !s.drop && s.a >= 0.0006);
    if (closed && live.every(Boolean)) { const ids = [...sts.keys(), 0]; return [{ rows: ids.map((i) => rowOf(sts[i])), ids }]; }
    const runs: number[][] = [];
    let cur: number[] = [];
    const start = closed ? Math.max(0, live.indexOf(false)) : 0;
    for (let k = 0; k < N; k++) {
      const i = closed ? (start + k) % N : k;
      if (live[i]) cur.push(i); else { if (cur.length) runs.push(cur); cur = []; }
    }
    if (cur.length) runs.push(cur);
    return runs.filter((r) => r.length >= 2).map((ids) => ({ rows: ids.map((i) => rowOf(sts[i])), ids }));
  };
  // local evaluators per station (both sides), reused by the rounds
  const LOC = sts.map((s) => local(s.q, s.a + s.od + s.t + 0.009, clr));
  const LOCM = sts.map((s) => local(mx(s.q), s.a + s.od + s.t + 0.009, clr));
  interface Smp { p: V3; w: { i: number; f: number }[]; kind: 'out' | 'in' | 'edge'; u: number; cap?: boolean }
  /** Surface samples of a run: both faces across, the edges, the rounded ends. */
  const samples = (ids: number[], isClosed: boolean): Smp[] => {
    const out: Smp[] = [];
    const R = ids.map((i) => sts[i]);
    const push = (c: V3, n: V3, e: V3, a: number, t: number, rb: number, w: { i: number; f: number }[]) => {
      const D = add(c, n, -rb);
      const nu = Math.max(3, 2 * Math.ceil(a / 0.0008) + 1);
      for (let k = 0; k < nu; k++) {
        const x = (-1 + (2 * k) / (nu - 1)) * a * 0.97;
        const th = Math.asin(Math.max(-1, Math.min(1, x / rb)));
        const dirv = nrm(add(add([0, 0, 0], n, Math.cos(th)), e, Math.sin(th)));
        const u = x / a;
        out.push({ p: add(D, dirv, rb + t / 2), w, kind: 'out', u }, { p: add(D, dirv, rb - t / 2), w, kind: 'in', u });
      }
      for (const sg of [-1, 1]) {
        const th = Math.asin(Math.max(-1, Math.min(1, (sg * a) / rb)));
        const dirv = nrm(add(add([0, 0, 0], n, Math.cos(th)), e, Math.sin(th)));
        out.push({ p: add(D, dirv, rb), w, kind: 'edge', u: sg });
      }
    };
    const segN = isClosed ? R.length : R.length - 1;
    for (let k = 0; k < R.length; k++) {
      const s = R[k];
      push(add(s.q, s.n, -(s.od + s.t / 2)), s.nP, nrm(crs(s.tg, s.nP)), s.a, s.t, rbOf(s), [{ i: ids[k], f: 1 }]);
      if (k < segN) {
        const s2 = R[(k + 1) % R.length];
        for (const u of [1 / 3, 2 / 3]) {
          const n = nrm(lerp3(s.n, s2.n, u)), nP = nrm(lerp3(s.nP, s2.nP, u)), e = nrm(crs(nrm(lerp3(s.tg, s2.tg, u)), nP));
          const od = s.od + (s2.od - s.od) * u, t = s.t + (s2.t - s.t) * u, a = s.a + (s2.a - s.a) * u, rb = rbOf(s) + (rbOf(s2) - rbOf(s)) * u;
          const q = lerp3(s.q, s2.q, u);
          push(add(q, n, -(od + t / 2)), nP, e, a, t, rb, [{ i: ids[k], f: 1 - u }, { i: ids[(k + 1) % R.length], f: u }]);
        }
      }
    }
    if (!isClosed) for (const end of [0, R.length - 1]) {
      const s = R[end];
      const tout = end === 0 ? s.tg.map((v) => -v) as V3 : s.tg;
      const c = add(s.q, s.n, -(s.od + s.t / 2));
      for (let k = 1; k < 8; k++) {
        const ph = (k / 8) * Math.PI;
        const dv = nrm(add(add([0, 0, 0], s.e, Math.cos(ph)), tout, Math.sin(ph)));
        for (const r of [s.a * 0.5, s.a * 0.85]) {
          const m = add(c, dv, r);
          out.push({ p: add(m, s.n, s.t / 2), w: [{ i: ids[end], f: 1 }], kind: 'out', u: r / s.a, cap: true }, { p: add(m, s.n, -s.t / 2), w: [{ i: ids[end], f: 1 }], kind: 'in', u: r / s.a, cap: true });
        }
        out.push({ p: add(c, dv, s.a), w: [{ i: ids[end], f: 1 }], kind: 'edge', u: 1, cap: true });
      }
    }
    return out;
  };
  const verify = (fix: boolean) => {
    frameAll();
    rbAll();
    const runs = runsOf();
    const isClosedRun = (r: { ids: number[] }) => closed && r.ids.length === N + 1;
    const viol = sts.map(() => ({ skin: 0, sin: 0, sout: 0, sedge: 0, corr: 0, narrow: 0, cap: 0, hole: 0 }));
    let vSkin = 0, vSoft = 0, vCorr = 0, nS = 0;
    const why: string[] = [];
    const mids = sts.map((s) => add(s.q, s.n, -(s.od + s.t / 2)));
    for (const run of runs) {
      const U = compile(runNode(run.rows, BAND), RES0);
      const ids = isClosedRun(run) ? run.ids.slice(0, -1) : run.ids;
      // integrity: the sheet is solid at its stations (the middle and half way to the edges, on the arc across): a
      // sweep of another station must not hollow it out (a skin band: only its outline counts)
      if (!BAND) for (const i of ids) {
        const s = sts[i], c = mids[i], D = add(c, s.nP, -s.rbE), e = nrm(crs(nrm(sub(mids[idx(i + 1)], mids[idx(i - 1)])), s.nP));
        for (const x of [-0.5, 0, 0.5]) {
          const th = Math.asin(Math.max(-1, Math.min(1, (x * s.a) / s.rbE)));
          const p = add(D, nrm(add(add([0, 0, 0], s.nP, Math.cos(th)), e, Math.sin(th))), s.rbE);
          const d = evalD(U, p[0], p[1], p[2]);
          if (d > -0.3 * s.t / 2) {
            viol[i].hole = Math.max(viol[i].hole, d + s.t / 2);
            if ((DEBUG === st.id || DEBUG === '*') && why.length < 40) {
              let bj = -1, bd = Infinity;
              for (const j of ids) { const Dj = add(mids[j], sts[j].nP, -sts[j].rbE); const dd = Math.hypot(...sub(p, Dj)) - sts[j].rbE; if (dd < bd) { bd = dd; bj = j; } }
              why.push(`hole@s${i} x ${x} d ${(d * 1000).toFixed(2)} rb ${(s.rbE * 1000).toFixed(1)} a ${(s.a * 1000).toFixed(1)} kap ${(s.kap / 1000).toFixed(3)}/mm nearest-D s${bj} ${(bd * 1000).toFixed(2)} n ${s.n.map((v) => v.toFixed(2))} n${bj} ${sts[bj].n.map((v) => v.toFixed(2))}`);
            }
          }
        }
      }
      for (const sm of samples(ids, isClosedRun(run))) {
        let p = sm.p;
        for (let it = 0; it < 4; it++) {
          const d = evalD(U, p[0], p[1], p[2]);
          if (Math.abs(d) < 0.000003) break;
          p = add(p, nrm(gradient(U, p[0], p[1], p[2])), -d);
        }
        if (Math.abs(evalD(U, p[0], p[1], p[2])) > 0.00005) continue;
        nS++;
        // a sample that the projection moved away from its station belongs to the nearest one
        let i0 = sm.w.reduce((b, x) => (x.f > b.f ? x : b)).i;
        if (Math.hypot(...sub(p, sm.p)) > 0.0003) {
          let bd = Infinity;
          for (const i of ids) { const c = mids[i]; const dd = (c[0] - p[0]) ** 2 + (c[1] - p[1]) ** 2 + (c[2] - p[2]) ** 2; if (dd < bd) { bd = dd; i0 = i; } }
          sm.w = [{ i: i0, f: 1 }];
          const s0 = sts[i0], c0 = mids[i0];
          const u = dot(sub(p, c0), s0.e) / s0.a, h = dot(sub(p, c0), s0.n);
          sm.u = u; sm.cap = false;
          sm.kind = Math.abs(u) > 0.95 ? 'edge' : h >= 0 ? 'out' : 'in';
        }
        for (const side of [1, -1]) {
          const L = side > 0 ? LOC[i0] : LOCM[i0];
          const q = side > 0 ? p : mx(p);
          const dS = L.H(q) + SKIN;
          const dF = clr - L.soft(q);
          if (dS > 0 || dF > 0) {
            if (DEBUG === st.id || DEBUG === '*') if (Math.max(dS, dF) > 0.0001 && why.length < 12) why.push(`${sm.kind}@s${i0}${side < 0 ? 'R' : ''} skin ${(dS * 1000).toFixed(2)} soft ${(dF * 1000).toFixed(2)} ${dF > 0 ? L.who(q) : ''}`);
            for (const { i, f } of sm.w) {
              const v = viol[i];
              if (dS > 0) { if (sm.cap) v.cap = Math.max(v.cap, dS); else v.skin = Math.max(v.skin, dS * f); }
              if (dF > 0) {
                // near the edges an obstacle is avoided by narrowing the strip, in the middle by thinning / sinking it
                const au = Math.abs(sm.u);
                if (sm.kind === 'edge' || au > 0.7) { v.sedge = Math.max(v.sedge, dF * f); v.narrow = Math.max(v.narrow, (1 - Math.min(1, au)) * sts[i].a * 0.3 * f); }
                else if (sm.kind === 'in') v.sin = Math.max(v.sin, dF * f); else v.sout = Math.max(v.sout, dF * f);
              }
            }
            vSkin = Math.max(vSkin, dS); vSoft = Math.max(vSoft, dF);
          }
        }
      }
      // corridors as the validator measures them (evaluated SDF from their centre lines, both sides): the nearest
      // surface point of the ribbon says which station and which face to repair
      for (const side of [1, -1]) for (const cp of CORR_PTS) {
        const need = cp.r + CORR_CLR + 0.0001;
        const q = side > 0 ? cp.q : mx(cp.q);
        const d = evalD(U, q[0], q[1], q[2]);
        if (d >= need) continue;
        let p = q;
        for (let it = 0; it < 6; it++) { const dd = evalD(U, p[0], p[1], p[2]); if (Math.abs(dd) < 0.000005) break; p = add(p, nrm(gradient(U, p[0], p[1], p[2])), -dd); }
        let bi = ids[0], bd = Infinity;
        for (const i of ids) { const c = add(sts[i].q, sts[i].n, -(sts[i].od + sts[i].t / 2)); const dd = Math.hypot(...sub(c, p)); if (dd < bd) { bd = dd; bi = i; } }
        const s = sts[bi], c = add(s.q, s.n, -(s.od + s.t / 2));
        const u = dot(sub(p, c), s.e) / s.a, h = dot(sub(p, c), s.n);
        const v = viol[bi], e = need - d;
        if (Math.abs(u) > 0.7) { v.sedge = Math.max(v.sedge, e); v.narrow = Math.max(v.narrow, (1 - Math.min(1, Math.abs(u))) * s.a * 0.5); }
        else if (h < 0) v.sin = Math.max(v.sin, e); else v.sout = Math.max(v.sout, e);
        v.corr = Math.max(v.corr, e);
        vCorr = Math.max(vCorr, e);
      }
    }
    if (why.length) console.error('   ' + why.join('\n   '));
    let bad = 0;
    if (fix) {
      const dOd = sts.map(() => 0), dT = sts.map(() => 0), dA = sts.map(() => 0);
      viol.forEach((v, i) => {
        const s = sts[i];
        if (v.hole > 0) for (let k = -2; k <= 2; k++) { const j = idx(i + k); sts[j].rbCap = Math.min(sts[j].rbCap, sts[j].rbE * (k === 0 ? 0.7 : 0.85)); }
        if (v.skin + v.sin + v.sout + v.sedge + v.corr + v.cap + v.hole <= 0) return;
        bad++;
        if (v.skin + v.sin + v.sout + v.sedge + v.corr + v.cap <= 0) return;
        // no room between the skin limit and the obstacle beneath (both faces in conflict at the thinnest): cut the
        // station out instead of narrowing its neighbours
        if (v.skin > 0.00005 && v.sin > 0.00005 && s.t <= minT + 0.00002) { s.drop = true; return; }
        // a skin band keeps its depth and thickness: only its outline narrows
        if (BAND) { dA[i] = -(Math.max(v.skin, v.sin, v.sout, v.sedge, v.corr, v.cap) * 1.25 + 0.00005 + v.narrow); return; }
        let od = 0, t = 0, a = 0;
        // an obstacle at both faces: it lies on the side of the larger conflict
        if (v.sin > 0 && v.sout > 0) { if (v.sin >= v.sout) v.sout = 0; else v.sin = 0; }
        if (v.skin > 0) { od += v.skin * 1.25 + 0.00005; if (s.innerTight || s.deep) t -= v.skin * 1.25 + 0.00005; }
        if (v.sout > 0) { od += v.sout * 1.25 + 0.00004; if (s.innerTight) t -= v.sout * 1.25 + 0.00004; }
        if (v.sin > 0) {
          s.innerTight = true;
          const need = v.sin * 1.25 + 0.00004;
          const can = Math.max(0, s.t + t - minT);
          if (can >= need) t -= need;
          else { t -= can; od -= need - can; }
        }
        if (v.sedge > 0) {
          a -= v.sedge * 1.25 + 0.00005 + v.narrow;
          // not narrower than the floor: the rest is taken by thinning from beneath
          if (s.a + a < aMin) {
            const room = Math.max(0, s.t + t - minT);
            if (room > 0.00001) { a = Math.min(0, aMin - s.a); t -= Math.min(room, v.sedge * 1.25 + 0.00004); s.innerTight = true; }
            else a = Math.max(a, aMin * 0.5 - s.a); // nothing left to thin: below the floor, down to half of it
          }
        }
        // the rounded end reaches into the skin where the surface turns: shorten the end (narrower cap)
        if (v.cap > 0) a -= Math.max(s.a * 0.2, v.cap * 1.5);
        dOd[i] = od; dT[i] = t; dA[i] = a;
      });
      // spread to the neighbours (keeps the ribbon smooth)
      const spread = (d: number[], f1 = 0.6, f2 = 0.3) => d.map((_, i) => {
        let best = d[i];
        for (const [k, f] of [[1, f1], [2, f2], [-1, f1], [-2, f2]] as [number, number][]) {
          const j = closed ? (i + k + N) % N : i + k;
          if (j < 0 || j >= N) continue;
          const v = d[j] * f;
          if (Math.abs(v) > Math.abs(best) && Math.sign(v) === Math.sign(d[j])) best = v;
        }
        return best;
      });
      const so = spread(dOd), stt = spread(dT), sa = spread(dA, 0.4, 0.15);
      sts.forEach((s, i) => {
        s.od += so[i]; s.t = Math.max(minT, s.t + stt[i]); s.a += sa[i];
        if (s.od < OD_MIN) { s.a *= 0.8; s.od = OD_MIN; }
        if (s.a < 0.0006) s.drop = true;
      });
    } else viol.forEach((v) => { if (v.skin + v.sin + v.sout + v.sedge + v.corr + v.cap + v.hole > 0) bad++; });
    const holes = viol.filter((v) => v.hole > 0).length;
    return { bad, vSkin, vSoft, vCorr, nS, viol, holes };
  };
  let rep = 0, last = { bad: 0, vSkin: 0, vSoft: 0, vCorr: 0, nS: 0, holes: 0, viol: [] as { skin: number; sin: number; sout: number; sedge: number; corr: number; narrow: number; cap: number; hole: number }[] };
  for (; rep < 24; rep++) {
    last = verify(true);
    if (DEBUG === st.id || DEBUG === '*') console.error(`  ${st.id} round ${rep}: bad ${last.bad} holes ${last.holes} skin ${(last.vSkin * 1000).toFixed(2)} soft ${(last.vSoft * 1000).toFixed(2)} corr ${(last.vCorr * 1000).toFixed(2)}`);
    if (!last.bad) break;
    if (rep === 17) {
      // still in conflict: cut those stations out
      last.viol.forEach((v, i) => { if (v.skin + v.sin + v.sout + v.sedge + v.corr + v.cap + v.hole > 0.00001) sts[i].drop = true; });
    }
  }
  const fin = verify(false);
  frameAll();
  rbAll();
  if (DEBUG === st.id || DEBUG === '*') sts.forEach((s, i) => console.error(`   s${i} ${s.drop ? 'CUT' : '   '} od ${(s.od * 1000).toFixed(2)} t ${(s.t * 1000).toFixed(2)} a ${(s.a * 1000).toFixed(2)} rb ${(rbOf(s) * 1000).toFixed(1)} (fit ${(s.rb * 1000).toFixed(1)} kap ${(s.kap / 1000).toFixed(3)}/mm) q ${s.q.map((v) => (v * 1000).toFixed(1)).join(',')}`));
  const runs = runsOf();
  const r5 = (v: number) => +v.toFixed(5), r4 = (v: number) => +v.toFixed(4);
  out[st.id] = runs.map((r) => r.rows.map((row) => row.map((v, k) => (k >= 3 && k < 6 ? r4(v) : r5(v)))));
  if (out[st.id].length) GEN.set(st.id, runsNode(out[st.id], BAND));
  const nRows = runs.reduce((s, r) => s + r.rows.length, 0);
  const tmin = Math.min(...sts.filter((s) => !s.drop).map((s) => s.t)) * 1000, tmax = Math.max(...sts.filter((s) => !s.drop).map((s) => s.t)) * 1000;
  const line = `${st.id.padEnd(14)} ${runs.length} run(s) ${nRows} st (${sts.filter((s) => s.drop).length} cut)  t ${tmin.toFixed(1)}–${tmax.toFixed(1)} mm  rb ${(Math.min(...sts.map(rbOf)) * 1000).toFixed(0)}–${(Math.max(...sts.map(rbOf)) * 1000).toFixed(0)} mm  rounds ${rep}  samples ${fin.nS}${fin.bad ? `  RESIDUAL ${fin.bad} st (holes ${fin.holes}) skin ${(fin.vSkin * 1000).toFixed(2)} soft ${(fin.vSoft * 1000).toFixed(2)} corr ${(fin.vCorr * 1000).toFixed(2)}` : ''}  ${((Date.now() - ts) / 1000).toFixed(1)}s`;
  report.push(line); console.error(line);
}
// ── deep tubes ──
let OLDT: Record<string, number[][]> = {};
try { OLDT = (await import(outFile)).TUBES ?? {}; } catch { /* none */ }
if (!Object.keys(OLDT).length) try { OLDT = (await import(join(HERE, 'plates.ts'))).TUBES ?? {}; } catch { /* none */ }
const outT: Record<string, number[][]> = { ...OLDT };
for (const tb of TUBES ?? []) {
  if (only && !only.includes(tb.id)) continue;
  const ts = Date.now();
  UNDER = []; USE_WALLS = true; EXTRA_NOW = EXTRA_CLR;
  const clr = ((tb.clr ?? 1.6) + 0.4) * MM; // + margin: the tube between the samples may come closer
  const R0 = (typeof tb.r === 'number' ? tb.pts.map(() => tb.r as number) : tb.r).map((v) => v * MM);
  const P: V3[] = catmullRom(tb.pts, 6);
  const R: number[] = tb.pts.length < 3 ? R0.slice() : catmullRomRadii(R0, 6);
  const Rin = R.slice();
  const disp0 = P.map(() => [0, 0, 0] as V3);
  let it = 0, worst = 0;
  const DSKt = 5.1 * MM;
  for (; it < 60; it++) {
    worst = 0;
    const d: V3[] = P.map(() => [0, 0, 0]);
    P.forEach((p, i) => {
      const r = R[i];
      for (const side of [1, -1]) {
        const q = side > 0 ? p : mx(p);
        const Lc = local(q, r + 0.012, clr);
        const f = (x: V3) => Math.min(Lc.soft(x) - clr, -(Lc.H(x) + DSKt));
        const v = f(q) - r;
        if (v >= 0) continue;
        worst = Math.max(worst, -v);
        const e = 0.0002;
        let g: V3 = [f([q[0] + e, q[1], q[2]]) - f([q[0] - e, q[1], q[2]]), f([q[0], q[1] + e, q[2]]) - f([q[0], q[1] - e, q[2]]), f([q[0], q[1], q[2] + e]) - f([q[0], q[1], q[2] - e])];
        g = nrm(g);
        if (side < 0) g = mx(g);
        const mv = -v + 0.00005;
        d[i] = add(d[i], g, mv);
      }
    });
    if (worst <= 0) break;
    // smooth the displacements along the line, apply; points that moved > 4 mm shrink instead
    const sm = d.map((v, i) => { const a = d[Math.max(0, i - 1)], b = d[Math.min(d.length - 1, i + 1)]; return [0, 1, 2].map((c) => 0.5 * v[c] + 0.25 * (a[c] + b[c])) as V3; });
    P.forEach((p, i) => {
      const nd = add(disp0[i], sm[i]);
      if (Math.hypot(...nd) > 0.004) { R[i] = Math.max(Rin[i] * 0.6, R[i] * 0.92); }
      else { disp0[i] = nd; P[i] = add(p, sm[i]); }
    });
  }
  // last resort: thin the tube where it still lacks clearance
  if (worst > 0) {
    P.forEach((p, i) => {
      for (const side of [1, -1]) {
        const q = side > 0 ? p : mx(p);
        const Lc = local(q, R[i] + 0.012, clr);
        const v = Math.min(Lc.soft(q) - clr, -(Lc.H(q) + DSKt)) - R[i];
        if (v < 0) R[i] = Math.max(0.0008, R[i] + v - 0.00005);
      }
    });
    worst = 0;
    P.forEach((p, i) => { for (const side of [1, -1]) { const q = side > 0 ? p : mx(p); const Lc = local(q, R[i] + 0.012, clr); worst = Math.max(worst, -(Math.min(Lc.soft(q) - clr, -(Lc.H(q) + DSKt)) - R[i])); } });
  }
  if (worst > 0) P.forEach((p, i) => {
    for (const side of [1, -1]) {
      const q = side > 0 ? p : mx(p);
      const Lc = local(q, R[i] + 0.012, clr);
      const v = Math.min(Lc.soft(q) - clr, -(Lc.H(q) + DSKt)) - R[i];
      if (v < -0.0005) console.error(`   ${tb.id} p${i} side ${side} ${q.map((x) => (x * 1000).toFixed(1))} r ${(R[i] * 1000).toFixed(1)} def ${(-v * 1000).toFixed(1)} H ${((Lc.H(q) + DSKt) * 1000).toFixed(1)} ${Lc.who(q)}`);
    }
  });
  const r5 = (v: number) => +v.toFixed(5);
  outT[tb.id] = P.map((p, i) => [...p.map(r5), r5(R[i])]);
  const maxD = Math.max(...disp0.map((v) => Math.hypot(...v))) * 1000, minRf = Math.min(...R.map((r, i) => r / Rin[i]));
  const line = `${tb.id.padEnd(14)} tube ${P.length} pts  it ${it}  moved ≤ ${maxD.toFixed(1)} mm  r ≥ ${(minRf * 100).toFixed(0)} %${worst > 0 ? `  RESIDUAL ${(worst * 1000).toFixed(2)} mm` : ''}  ${((Date.now() - ts) / 1000).toFixed(1)}s`;
  report.push(line); console.error(line);
}
const tids = (TUBES ?? []).map((t) => t.id);
const bodyT = Object.entries(outT).filter(([id]) => tids.includes(id)).map(([id, rows]) => `  ${JSON.stringify(id)}: [\n${rows.map((r) => `    [${r.join(', ')}],`).join('\n')}\n  ],`);
const ids = STRIPS.map((s) => s.id);
const body = Object.entries(out).filter(([id]) => ids.includes(id)).map(([id, runs]) =>
  `  ${JSON.stringify(id)}: [\n${runs.map((rows) => `    [\n${rows.map((r) => `      [${r.join(', ')}],`).join('\n')}\n    ],`).join('\n')}\n  ],`);
writeFileSync(outFile, `/**
 * Baked bellies of the head and neck muscles — GENERATED from ./strips.ts by the ribbon generator ./gen.ts (see its
 * header); do not edit by hand.
 *
 * RIBBONS: per strip a list of runs (./ribbon.ts), each a list of stations [cx, cy, cz, nx, ny, nz, a, t, rb]:
 * the centre of the mid-surface, its outward normal, the half width, the thickness and the radius of the sheet
 * across the fibres (metres). Fitted and verified against the anatomy on both sides of the body: the surface lies
 * ≥ 1 mm under the inner surface of the 4 mm skin shell (hull field ≤ −5 mm) and keeps the strip's clearance from
 * organs, vessels, nerves, glass, lumens, the body-layer walls, the trunk muscles and the reserved corridors.
 */
export const RIBBONS: Record<string, number[][][]> = {
${body.join('\n')}
};

/**
 * Deep round muscles (TUBES of ./strips.ts): per tube its sampled centre line, each row [x, y, z, radius], nudged
 * clear of soft structures on both sides of the body.
 */
export const TUBES: Record<string, number[][]> = {
${bodyT.join('\n')}
};
`);
void RIB;
console.log(report.join('\n'));
console.log(`wrote ${outFile} in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
