/**
 * Blob-sheet generator of the head and neck muscles (dev tool, not part of the app bundle): bakes ./plates.ts from
 * ./strips.ts against the built anatomy (all modules but the muscles; the trunk muscles are obstacles).
 *
 *   npx tsx src/anatomy/modules/muscles/headneck/gen.ts            all strips and tubes
 *   ONLY=scm,omohyoid npx tsx src/anatomy/modules/muscles/headneck/gen.ts   only these (the rest is kept)
 *   DEBUG=scm (or '*')  prints why blobs were dropped
 *
 * Every strip is resampled into stations along its centre line; each station is cast onto the body hull along its
 * direction and spread across the strip. At every cast point a flat ellipsoid ("blob") is placed with its outer
 * face `depth` mm under the skin surface (hull field level, Newton-projected; 'deep' mode: the inner face on the
 * first structure beneath along the cast), thin axis = skin normal, long axis = along the strip. Each blob is then
 * fitted by an ordered search (full size first, then thinner, then 15 % smaller, at the smallest offset along its
 * normal, preferring placements whose outer face is above the bone):
 *   skin      every surface point at hull field ≤ −(5.0 mm + bulge of the smooth union + 0.1 mm): ≥ 1 mm under
 *             the inner surface of the 4 mm skin shell;
 *   soft      every surface point ≥ clr from organs / vessels / nerves / glass / lumens / body-layer walls
 *             (≥ 1.1 mm) / trunk muscles (0.3 mm) / reserved corridors (CLEARANCE, also measured from their centre
 *             lines with the evaluated SDF, as the validator does); bones may be touched;
 * a blob that cannot fit is split into 2 × 2 smaller ones (one level), else dropped. The smooth union of each strip
 * is then verified on its real surface and repaired (blobs that stay in conflict are dropped). Deep tubes are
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

const HERE = dirname(fileURLToPath(import.meta.url));
const specFile = process.argv[2] && process.argv[2] !== '-' ? process.argv[2] : join(HERE, 'strips.ts');
const outFile = process.argv[3] ?? join(HERE, 'plates.ts');
const only = process.env.ONLY?.split(',');
const { STRIPS, stripK, TUBES } = (await import(specFile)) as { STRIPS: Strip[]; stripK: (s: Strip) => number; TUBES: TubeSpec[] };
let OLD: Record<string, number[][]> = {};
try { OLD = (await import(outFile)).BLOBS ?? {}; } catch { /* none */ }
const t0 = Date.now();
const EXTRA_CLR = Number(process.env.EXTRA_CLR ?? 0.3) / 1000; // trunk muscles: contact allowed (this clearance)
const mods = (await loadModules()).filter((m) => m.id !== 'muscles');
const A = buildAnatomy(mods);
console.error(`anatomy ${((Date.now() - t0) / 1000).toFixed(1)} s`);
const hull = (A.hullGeo ?? A.hull) as CNode;
const G = (id: string) => (A.layers[id as 'body'].geo ?? A.layers[id as 'body'].root) as CNode | null;
const SOFT: CNode[] = [G('organs'), G('vessels'), G('nervous'), G('glass'), A.lumens as CNode].filter(Boolean) as CNode[];
const SOFT_EXTRA: CNode[] = [];
// reserved corridors of other modules (landmarks.ts CORRIDORS): ≥ CLEARANCE (+0.1 mm) from every strip and tube
const { CORRIDORS, CLEARANCE } = await import('../../../landmarks');
const CORR: CNode = compile(S.union(...(CORRIDORS as { pts: V3[]; r: number; allow?: string[] }[]).filter((c) => !c.allow?.includes('muscles'))
  .flatMap((c) => c.pts.slice(1).map((p, i) => S.capsule(c.pts[i], p, c.r)))), { tissue: () => 0, label: () => 0 } as never);
const CORR_CLR = (CLEARANCE as number) + 0.0001;
// the validator measures the corridors from their centre lines with the evaluated SDF, which for flat ellipsoids
// is only a lower bound far away (prims.ts): every blob must also pass that test
const { samplePolyline } = await import('../../../landmarks');
const CORR_PTS: { q: V3; r: number }[] = (CORRIDORS as { pts: V3[]; r: number; allow?: string[] }[]).filter((c) => !c.allow?.includes('muscles'))
  .flatMap((c) => (samplePolyline(c.pts, 0.002) as V3[]).map((q) => ({ q, r: c.r })));
/** The evaluated (approximate) SDF of a blob, as prims.ts computes it. */
function ellD(b: { c: V3; ex: V3; ey: V3; ez: V3; r: V3 }, q: V3): number {
  const d: V3 = [q[0] - b.c[0], q[1] - b.c[1], q[2] - b.c[2]];
  const lx = d[0] * b.ex[0] + d[1] * b.ex[1] + d[2] * b.ex[2], ly = d[0] * b.ey[0] + d[1] * b.ey[1] + d[2] * b.ey[2], lz = d[0] * b.ez[0] + d[1] * b.ez[1] + d[2] * b.ez[2];
  const [rx, ry, rz] = b.r;
  const k0 = Math.hypot(lx / rx, ly / ry, lz / rz), k1 = Math.hypot(lx / (rx * rx), ly / (ry * ry), lz / (rz * rz));
  const f = k1 < 1e-12 ? -Math.min(rx, ry, rz) : (k0 * (k0 - 1)) / k1;
  if (k0 > 1) { const sph = Math.hypot(lx, ly, lz) - Math.max(rx, ry, rz); if (sph > f) return sph; }
  return f;
}
const BODY = G('body')!;
const BONE = G('skeleton')!;
// the trunk and limb muscles (muscles agent) are obstacles too: the strips must not merge into them
try {
  const mm = (await import('../../muscles')).musclesModule;
  const o = mm.build();
  const nodes = (o.solids ?? []).slice(0, 2).map((s: { node: unknown }) => s.node);
  const resv = { tissue: () => 0, label: () => 0 };
  SOFT_EXTRA.push(compile(S.union(...(nodes as never[])), resv as never));
  console.error('trunk muscles loaded as obstacles');
} catch (e) { console.error('no trunk muscles: ' + (e as Error).message.split('\n')[0]); }

const nrm = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const add = (a: V3, b: V3, s = 1): V3 => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const crs = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const perp = (v: V3, n: V3): V3 => nrm(add(v, n, -dot(v, n)));
const MM = 0.001;

type P = CNode | null;
const pr = (n: CNode, c: V3, r: number): P => {
  const b: Box = [c[0] - r, c[1] - r, c[2] - r, c[0] + r, c[1] + r, c[2] + r] as Box;
  const x = prune(n, b, 0.002);
  return typeof x === 'string' ? (x === 'FULL' ? n : null) : x;
};
/** Local evaluators around c (radius r). */
/** Compiled unions of the strips generated so far (obstacles for strips that lie `under` them). */
const GEN = new Map<string, CNode>();
const rowsNode = (rows: number[][]) => {
  const ell = (r: number[]) => S.ellipsoid([r[0], r[1], r[2]], [r[9], r[10], r[11]], { m: [r[3], r[4], r[5], r[6], r[7], r[8], r[4] * r[8] - r[5] * r[7], r[5] * r[6] - r[3] * r[8], r[3] * r[7] - r[4] * r[6]] as never });
  return compile(rows.length === 1 ? ell(rows[0]) : S.union(...rows.map(ell)), { tissue: () => 0, label: () => 0 } as never);
};
for (const [id, rows] of Object.entries(OLD)) if (rows.length) GEN.set(id, rowsNode(rows));
let UNDER: CNode[] = [];
let USE_WALLS = true;
let EXTRA_NOW = EXTRA_CLR;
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
      { const e = evalD(CORR, p[0], p[1], p[2]) + clrV - CORR_CLR; if (e < v) { v = e; w = 'muscle'; } }
      const full = w === 'lumens' ? A.lumens : w === 'muscle' ? null : A.layers[w as 'body'].root;
      const lab = full ? A.labels[evalInfo(full as CNode, p[0], p[1], p[2]).lid]?.key : '';
      return `${w}:${lab}:${(v * 1000).toFixed(2)}`;
    },
    soft: (p: V3) => { let v = 1; for (const n of soft) { const d = evalD(n, p[0], p[1], p[2]); if (d < v) v = d; } if (body && USE_WALLS) { const d = evalD(body, p[0], p[1], p[2]) + Math.max(0, clrV - 0.0011); if (d < v) v = d; } for (const n of extra) { const d = evalD(n, p[0], p[1], p[2]) + clrV - EXTRA_NOW; if (d < v) v = d; } if (corr) { const d = evalD(corr, p[0], p[1], p[2]) + clrV - CORR_CLR; if (d < v) v = d; } return v; },
  };
}
function cast(p: V3, dir: V3): V3 | null {
  const d0 = nrm(dir);
  const o = add(p, d0, -0.08);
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

// unit-sphere sample directions in blob coordinates (u around, v latitude)
/** Unit-sphere sample directions in blob coordinates (u around, v latitude), dense enough that the surface
 *  samples of a blob of size r are ≤ ~1.5 mm apart (a thin nerve must not slip between them). */
function sphere(nu0: number, nv: number): V3[] {
  const out: V3[] = [];
  for (let iv = -nv; iv <= nv; iv++) {
    const v = (iv / (nv + 0.5)) * (Math.PI / 2);
    const nu = Math.max(8, Math.round(nu0 * Math.cos(v) + 4));
    for (let iu = 0; iu < nu; iu++) { const u = (iu / nu) * 2 * Math.PI; out.push([Math.cos(v) * Math.cos(u), Math.cos(v) * Math.sin(u), Math.sin(v)]); }
  }
  out.push([0, 0, 1], [0, 0, -1]);
  return out;
}
const SPH_CACHE = new Map<string, V3[]>();
function sph(r: V3): V3[] {
  const R = Math.max(r[0], r[1]);
  const nu = Math.min(96, Math.max(24, Math.ceil((2 * Math.PI * R) / 0.0012)));
  const nv = Math.min(14, Math.max(3, Math.ceil((Math.PI * R) / 2 / 0.0012)));
  const key = `${nu}/${nv}`;
  let s = SPH_CACHE.get(key);
  if (!s) SPH_CACHE.set(key, (s = sphere(nu, nv)));
  return s;
}
const SPH = sphere(24, 3);

interface Blob { c: V3; ex: V3; ey: V3; ez: V3; r: V3 }
const surf = (b: Blob, s: V3): V3 => add(add(add(b.c, b.ex, s[0] * b.r[0]), b.ey, s[1] * b.r[1]), b.ez, s[2] * b.r[2]);

const report: string[] = [];
const out: Record<string, number[][]> = { ...OLD };

for (const st of STRIPS) {
  if (only && !only.includes(st.id)) continue;
  const ts = Date.now();
  UNDER = (st.under ?? []).map((id) => GEN.get(id)).filter(Boolean) as CNode[];
  USE_WALLS = st.walls !== false;
  EXTRA_NOW = st.trunkClr !== undefined ? st.trunkClr / 1000 : EXTRA_CLR;
  const n0 = st.pts.length;
  const arr = (v: number | number[] | undefined, d: number) => (v === undefined ? st.pts.map(() => d) : typeof v === 'number' ? st.pts.map(() => v) : v);
  const W = arr(st.w, 8), T = arr(st.t, 1.5), DP = arr(st.depth, 5.6);
  const D0 = st.dirs ?? st.pts.map(() => st.dir ?? [0, 0, -1] as V3);
  const k = stripK(st);
  const DSK = (5.0 + k * 1000 / 4 + 0.1) * MM;
  const clr = (st.clr ?? 1.6) * MM;
  const minT = (st.minT ?? 1.0) * MM;
  const step = (st.step ?? 6) * MM, across = (st.across ?? 40) * MM;
  // dense centre line with attributes (Catmull-Rom on the points, linear attributes)
  const segs = st.closed ? n0 : n0 - 1;
  const dense: { p: V3; w: number; t: number; d: number; dir: V3; deep: boolean }[] = [];
  const MD = typeof st.mode === 'object' ? st.mode : st.pts.map(() => st.mode ?? 'skin');
  const NS = 24;
  const at = (i: number) => st.closed ? st.pts[((i % n0) + n0) % n0] : st.pts[Math.max(0, Math.min(n0 - 1, i))];
  for (let i = 0; i < segs; i++) {
    const p0 = at(i - 1), p1 = at(i), p2 = at(i + 1), p3 = at(i + 2);
    const j = (i + 1) % n0;
    for (let s = 0; s < NS || (!st.closed && i === segs - 1 && s === NS); s++) {
      const u = s / NS, u2 = u * u, u3 = u2 * u;
      const p = [0, 1, 2].map((c) => 0.5 * (2 * p1[c] + (-p0[c] + p2[c]) * u + (2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c]) * u2 + (-p0[c] + 3 * p1[c] - 3 * p2[c] + p3[c]) * u3)) as V3;
      const L = (a: number[]) => a[i] * (1 - u) + a[j] * u;
      const da = nrm(D0[i] as V3), db = nrm(D0[j] as V3);
      dense.push({ p, w: L(W), t: L(T), d: L(DP), deep: (MD[u < 0.5 ? i : j]) === 'deep', dir: nrm([da[0] * (1 - u) + db[0] * u, da[1] * (1 - u) + db[1] * u, da[2] * (1 - u) + db[2] * u]) });
      if (n0 === 1) break;
    }
  }
  // stations every `step` along the (pre-cast) centre line
  const cum = [0];
  for (let i = 1; i < dense.length; i++) cum.push(cum[i - 1] + Math.hypot(...sub(dense[i].p, dense[i - 1].p)));
  const Ltot = cum[cum.length - 1] + (st.closed ? Math.hypot(...sub(dense[0].p, dense[dense.length - 1].p)) : 0);
  const nSt = st.closed ? Math.max(3, Math.round(Ltot / step)) : Math.max(1, Math.round(Ltot / step)) + 1;
  const stations = [] as typeof dense;
  for (let s = 0; s < nSt; s++) {
    const L = st.closed ? (s / nSt) * Ltot : nSt === 1 ? 0 : (s / (nSt - 1)) * Ltot;
    let i = 0; while (i < cum.length - 1 && cum[i + 1] < L) i++;
    stations.push(dense[Math.min(i, dense.length - 1)]);
  }
  // cast the station centres
  const C = stations.map((s) => cast(s.p, s.dir));
  const notes: string[] = [];
  const blobs: Blob[] = [];
  const realStep: number[] = stations.map((_, i) => {
    const a = C[i], b = C[st.closed ? (i + 1) % nSt : Math.min(nSt - 1, i + 1)], c = C[st.closed ? (i - 1 + nSt) % nSt : Math.max(0, i - 1)];
    if (!a) return step;
    const d1 = b ? Math.hypot(...sub(b, a)) : 0, d2 = c ? Math.hypot(...sub(c, a)) : 0;
    return Math.max(d1, d2, step * 0.5);
  });
  for (let i = 0; i < nSt; i++) {
    const s = stations[i], q0 = C[i];
    if (!q0) { notes.push(`s${i}:miss`); continue; }
    const iN = st.closed ? (i + 1) % nSt : Math.min(nSt - 1, i + 1), iP = st.closed ? (i - 1 + nSt) % nSt : Math.max(0, i - 1);
    const n0v = nrm(gradient(hull, q0[0], q0[1], q0[2]));
    const qa = C[iN] ?? stations[iN].p, qb = C[iP] ?? stations[iP].p;
    const al = perp(sub(qa, qb), n0v);
    const ex0 = nrm(crs(al, n0v));
    const m = Math.max(1, Math.ceil(s.w * MM / across - 0.15));
    const wj = (s.w * MM) / m;
    const end = !st.closed && (i === 0 || i === nSt - 1);
    for (let j = 0; j < m; j++) {
      const o = (j + 0.5) * wj - (s.w * MM) / 2;
      const q = m === 1 ? q0 : cast(add(s.p, ex0, o), s.dir);
      if (!q) { notes.push(`s${i}j${j}:miss`); continue; }
      let lvl = s.d * MM + s.t * MM / 2;
      const nq = nrm(gradient(hull, q[0], q[1], q[2]));
      let tt = s.t * MM;
      let c: V3, ez: V3;
      if (s.deep) {
        // along the cast direction: the outer face at the skin limit or deeper, the inner face on the first
        // structure beneath (bone: 0.3 mm into it; soft: at the clearance); thickness axis = the cast direction
        const Lq = local(q, 0.04, clr);
        const dc = nrm(s.dir);
        let uo = 0.002;
        for (; uo < 0.03; uo += 0.0001) { const p = add(q, dc, uo); if (Lq.H(p) <= -(DSK + 0.0002)) break; }
        let u = uo;
        for (; u < uo + 0.03; u += 0.0002) { const p = add(q, dc, u); if (Lq.soft(p) < clr + 0.0002 || Lq.B(p) < -0.0003) break; }
        const outer = Math.max(uo, u - tt);
        tt = Math.max(minT, u - outer);
        c = add(q, dc, outer + tt / 2);
        ez = [-dc[0], -dc[1], -dc[2]];
      } else {
        c = toLevel(add(q, nq, -lvl), lvl);
        ez = nrm(gradient(hull, c[0], c[1], c[2]));
      }
      const ey = perp(al, ez), exv = crs(ey, ez);
      const rx = m === 1 ? (s.w * MM) / 2 : wj / 2 * 1.5;
      const ry = realStep[i] * (end ? 1.0 : 1.4);
      blobs.push({ c, ex: exv, ey, ez, r: [rx, Math.max(ry, tt), tt / 2] });
    }
  }
  // per-blob fit: the largest blob (in-plane scale first, then thickness) that fits at the smallest offset
  // along its normal
  const fitted: Blob[] = [];
  let thin = 0, shrunk = 0, dropped = 0, pushed = 0, searched = 0;
  const offs: number[] = [0];
  for (let o = 0.0002; o <= 0.0040001; o += 0.0002) offs.push(-o, o);
  type Loc = ReturnType<typeof local>;
  // visibility: the outer face (upper samples) above the bone, so that the muscle is not hidden in the skull
  const VIS = st.visible !== false && !(typeof st.mode === 'object' ? st.mode.includes('deep') : st.mode === 'deep');
  const fits = (t: Blob, Lc: Loc, vis = false) => {
    const R = Math.max(...t.r);
    for (const cp of CORR_PTS) {
      const dx = cp.q[0] - t.c[0], dy = cp.q[1] - t.c[1], dz = cp.q[2] - t.c[2];
      if (dx * dx + dy * dy + dz * dz > (R + cp.r + 0.004) ** 2) continue;
      if (ellD(t, cp.q) < cp.r + CORR_CLR + k * 0.75 + 0.0001) return false;
    }
    const SP = sph(t.r);
    for (const sv of SP) { const p = surf(t, sv); if (Lc.H(p) + DSK > 0 || Lc.soft(p) < clr) return false; }
    if (vis) for (const sv of SP) { if (sv[2] <= 0.6) continue; const p = surf(t, sv); if (Lc.B(p) < 0.0002) return false; }
    return true;
  };
  /** Fit one blob; when it cannot fit (even 15 % smaller), split it into 2 × 2 overlapping halves (2 levels). */
  const fitBlob = (b0: Blob, Lc: Loc, level: number): Blob[] => {
    const tf = [1, 0.85, 0.7, 0.55, 0.4].map((f) => Math.max(minT / 2, b0.r[2] * f)).filter((v, i, a) => a.indexOf(v) === i);
    for (const vis of VIS ? [true, false] : [false]) for (const sc of [1, 0.85]) {
      if (b0.r[0] * sc < 0.0011 || b0.r[1] * sc < 0.0013) break;
      for (const rz of tf) for (const o of offs) {
        const t: Blob = { ...b0, c: add(b0.c, b0.ez, o), r: [b0.r[0] * sc, b0.r[1] * sc, rz] };
        if (fits(t, Lc, vis)) { if (sc < 1) shrunk++; if (rz < b0.r[2]) thin++; if (o !== 0) pushed++; if (vis) visible++; return [t]; }
      }
    }
    if (level >= MAXLEVEL || b0.r[0] * 0.6 < 0.0011 || b0.r[1] * 0.6 < 0.0013) {
      dropped++;
      if (process.env.DEBUG === st.id || process.env.DEBUG === '*') {
        let worst = 0, at: V3 = b0.c, zs = 0;
        for (const sv of SPH) { const p = surf(b0, sv); const d = clr - Lc.soft(p); if (d > worst) { worst = d; at = p; zs = sv[2]; } }
        console.error(`  ${st.id} drop L${level} c0 ${b0.c.map((v) => (v * 1000).toFixed(1))} r ${b0.r.map((v) => (v * 1000).toFixed(1))} H(c0) ${(Lc.H(b0.c) * 1000).toFixed(1)} soft ${(worst * 1000).toFixed(2)} z ${zs.toFixed(2)} ${Lc.who(at)}`);
      }
      return [];
    }
    split++;
    const out: Blob[] = [];
    const lvlH = Lc.H(b0.c);
    for (const ia of [-1, 1]) for (const ja of [-1, 1]) {
      let c = add(add(b0.c, b0.ex, ia * b0.r[0] * 0.5), b0.ey, ja * b0.r[1] * 0.5);
      let ez = b0.ez;
      if (!deepStrip) { c = toLevel(c, -lvlH); ez = nrm(gradient(hull, c[0], c[1], c[2])); }
      const ey = perp(b0.ey, ez), ex = crs(ey, ez);
      out.push(...fitBlob({ c, ex, ey, ez, r: [b0.r[0] * 0.6, b0.r[1] * 0.6, b0.r[2]] }, Lc, level + 1));
    }
    return out;
  };
  let split = 0, visible = 0;
  const MAXLEVEL = Number(process.env.MAXLEVEL ?? 1);
  const deepStrip = (typeof st.mode === 'object' ? st.mode.includes('deep') : st.mode === 'deep');
  for (const b0 of blobs) {
    const Lc = local(b0.c, Math.max(...b0.r) + 0.008, clr);
    const got = fitBlob(b0, Lc, 0);
    searched += got.length;
    fitted.push(...got);
  }
  // drop blobs that lie wholly inside the others (no change of the shape, fewer leaves)
  {
    const res0 = { tissue: () => 0, label: () => 0 };
    const nodes = fitted.map((b) => compile(S.ellipsoid(b.c, b.r, { m: [...b.ex, ...b.ey, ...b.ez] as never }), res0 as never));
    const alive = fitted.map(() => true);
    const order = fitted.map((_, i) => i).sort((a, b2) => fitted[a].r[0] * fitted[a].r[1] * fitted[a].r[2] - fitted[b2].r[0] * fitted[b2].r[1] * fitted[b2].r[2]);
    let removed = 0;
    for (const i of order) {
      const b = fitted[i], R = Math.max(...b.r);
      const near = fitted.map((o, j) => j).filter((j) => j !== i && alive[j] && Math.hypot(...sub(fitted[j].c, b.c)) < R + Math.max(...fitted[j].r));
      if (!near.length) continue;
      let hidden = true;
      for (const sv of sph(b.r)) {
        const p = surf(b, sv);
        let m = 1; for (const j of near) { const d = evalD(nodes[j], p[0], p[1], p[2]); if (d < m) m = d; }
        if (m > -0.00015) { hidden = false; break; }
      }
      if (hidden) { alive[i] = false; removed++; }
    }
    if (removed) { const keep = fitted.filter((_, i) => alive[i]); fitted.splice(0, fitted.length, ...keep); notes.push(`hidden-${removed}`); }
  }
  // union verification (real surface of the smooth union) and repair
  const res = { tissue: () => 0, label: () => 0 };
  const ell = (b: Blob) => S.ellipsoid(b.c, b.r, { m: [...b.ex, ...b.ey, ...b.ez] as never });
  let rep = 0, vSkin = 0, vSoft = 0;
  for (; rep < 11 && fitted.length; rep++) {
    const U = compile(fitted.length === 1 ? ell(fitted[0]) : S.smooth(k, ...fitted.map(ell)), res as never);
    const bad = new Map<number, { skin: number; soft: number; z: number }>();
    vSkin = 0; vSoft = 0;
    fitted.forEach((b, bi) => {
      const Lc = local(b.c, Math.max(...b.r) + 0.008, clr);
      for (const s of sph(b.r)) {
        let p = surf(b, s);
        for (let it = 0; it < 3; it++) {
          const d = evalD(U, p[0], p[1], p[2]);
          if (Math.abs(d) < 0.000005) break;
          p = add(p, nrm(gradient(U, p[0], p[1], p[2])), -d);
        }
        const dS = Lc.H(p) + 5.0 * MM + 0.00003;
        const dF = clr - 0.00005 - Lc.soft(p);
        if (dS > 0 || dF > 0) {
          const e = bad.get(bi) ?? { skin: 0, soft: 0, z: 0 };
          e.skin = Math.max(e.skin, dS); e.soft = Math.max(e.soft, dF); e.z += s[2];
          bad.set(bi, e);
          vSkin = Math.max(vSkin, dS); vSoft = Math.max(vSoft, dF);
        }
      }
    });
    if (!bad.size) break;
    const keep: Blob[] = [];
    if (rep === 9) { fitted.forEach((b, bi) => { if (!bad.has(bi)) keep.push(b); else dropped++; }); fitted.splice(0, fitted.length, ...keep); notes.push(`verify-dropped-${bad.size}`); continue; }
    fitted.forEach((b, bi) => {
      const e = bad.get(bi);
      if (!e) { keep.push(b); return; }
      if (e.skin > 0) { b.c = add(b.c, b.ez, -(e.skin * 1.2 + 0.00005)); keep.push(b); return; }
      const dl = Math.min(e.soft / 2 + 0.00003, b.r[2] - minT / 2);
      if (e.z < 0 && dl > 0.000005) { b.r[2] -= dl; b.c = add(b.c, b.ez, dl); keep.push(b); return; }
      b.r[0] *= 0.85; b.r[1] *= 0.85;
      if (b.r[0] > 0.0012 && b.r[1] > 0.0015) keep.push(b); else dropped++;
    });
    fitted.splice(0, fitted.length, ...keep);
  }
  // final corridor test after the repairs (validator-style, evaluated SDF from the centre lines)
  {
    const keep: Blob[] = [];
    for (const b of fitted) {
      let t = b, ok = false;
      for (let i = 0; i < 4 && !ok; i++) {
        const R = Math.max(...t.r);
        ok = CORR_PTS.every((cp) => { const dd = Math.hypot(cp.q[0] - t.c[0], cp.q[1] - t.c[1], cp.q[2] - t.c[2]); return dd > R + cp.r + 0.004 || ellD(t, cp.q) >= cp.r + CORR_CLR + k * 0.75 + 0.0001; });
        if (!ok) t = { ...t, r: [t.r[0] * 0.85, t.r[1] * 0.85, t.r[2]] };
      }
      if (ok) keep.push(t); else { dropped++; notes.push('corridor-drop'); }
    }
    fitted.splice(0, fitted.length, ...keep);
  }
  const r5 = (v: number) => +v.toFixed(5), r4 = (v: number) => +v.toFixed(4);
  out[st.id] = fitted.map((b) => [...b.c.map(r5), ...b.ex.map(r4), ...b.ey.map(r4), ...b.r.map(r5)]);
  if (out[st.id].length) GEN.set(st.id, rowsNode(out[st.id]));
  report.push(`${st.id.padEnd(14)} ${String(fitted.length).padStart(3)}/${blobs.length} (${searched} placed)  pushed ${pushed} thinned ${thin} shrunk ${shrunk} split ${split} visible ${visible} dropped ${dropped}  verify rep ${rep}${rep === 11 ? ` RESIDUAL skin ${(vSkin * 1000).toFixed(2)} soft ${(vSoft * 1000).toFixed(2)}` : ''}  ${notes.join(' ')}  ${((Date.now() - ts) / 1000).toFixed(1)}s`);
  console.error(report[report.length - 1]);
}
// ── deep tubes ──
let OLDT: Record<string, number[][]> = {};
try { OLDT = (await import(outFile)).TUBES ?? {}; } catch { /* none */ }
const outT: Record<string, number[][]> = { ...OLDT };
const mx = (p: V3): V3 => [-p[0], p[1], p[2]];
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
const body = Object.entries(out).filter(([id]) => ids.includes(id)).map(([id, rows]) => `  ${JSON.stringify(id)}: [\n${rows.map((r) => `    [${r.join(', ')}],`).join('\n')}\n  ],`);
writeFileSync(outFile, `/**
 * Baked bellies of the head and neck muscles — GENERATED from ./strips.ts by the blob-sheet generator (see the
 * header of strips.ts); do not edit by hand.
 *
 * Per strip a list of flat ellipsoids ("blobs"), each row: centre (3), local X axis = across the muscle (3),
 * local Y axis = along the fibres (3), radii (across, along, half thickness). Local Z = X × Y is the outward
 * skin normal. The module smooth-unions the blobs of a strip (radius stripK()). Fitted and verified against
 * the anatomy: the surface lies ≥ 1 mm under the inner surface of the 4 mm skin shell (hull field ≤ −5 mm) and
 * keeps the strip's clearance from organs, vessels, nerves, glass, lumens and the body-layer walls.
 */
export const BLOBS: Record<string, number[][]> = {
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
console.log(report.join('\n'));
console.log(`wrote ${outFile} in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
