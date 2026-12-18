/**
 * Pixel core of the CPU renderer (tools/render.ts): options, camera and the shading of one tile.
 * Runs in the render workers (tools/lib/renderWorker.ts) on trees the main thread built once.
 *
 * The image is the one the original per-pixel evaluation of the whole trees gives (`--full` renders
 * it that way, `--verify` compares every value with it); the distances are only computed faster:
 *  - rays that provably miss every layer (tools/lib/segment.ts) are not marched;
 *  - the scene distance (min over the layers' geometry trees, clipped) comes from the trees pruned to
 *    the point's 8 mm cell (tools/lib/cells.ts: exact within the prune margin, signs everywhere);
 *    layers that cannot be the minimum are not evaluated; beyond the margin of every layer the full
 *    trees with sphere bounds answer (tools/lib/evalFar.ts; coarser cells with larger margins were
 *    measured slower on multi-layer views and cost 1–4 GB more memory);
 *  - the tissue at a hit: full evalInfo only for the layers nearest to the surface there;
 *  - slices: signs and edges from the pruned full trees, the tissue of the deepest layer from the full
 *    tree (evalInfo) only for the layers the pixel is inside.
 * The distances are the full trees' values up to rounding in the last bits, not bitwise: the pruned
 * trees and evalFar skip smooth-min terms that change a result by about an ulp (cells.ts, evalFar.ts).
 * `--verify` on the whole body (iso, 360 px): 13 % of 1.37 M values differ, by at most 2.2e-16 m,
 * with no sign, edge or tissue change. No pixel has differed from the original renderer in any
 * comparison so far (tools/PROBE.md).
 */
import type { CNode, V3 } from '../../src/sdf/types';
import type { LayerId } from '../../src/anatomy/types';
import type { GridBuffer } from '../../src/sdf/grid';
import type { RestMapSpec } from '../../src/sdf/restMap';
import { evalD, evalInfo } from '../../src/sdf/evalScalar';
import { CellTrees, EMPTY, FULL, type Pruned } from './cells';
import { segClear } from './segment';
import { evalFar, minFar } from './evalFar';

export interface Opts {
  modules?: string[];
  layers: LayerId[];
  view: string;
  target: V3;
  span: number;
  eye?: V3;
  fov?: number;
  clips: { axis: number; gt: boolean; v: number }[];
  slice?: { axis: number; v: number };
  w: number;
  h: number;
  marks: V3[];
  grid?: number;
  out: string;
  /** Worker threads (default: cores − 1, at most 12). */
  workers?: number;
  /** Check every fast value against the full trees (slow; prints mismatch counts). */
  verify?: boolean;
  /** Original per-pixel evaluation of the whole trees (reference / benchmarks). */
  full?: boolean;
}

/** What the workers need from the anatomy (sent once, structured clone). */
export interface SceneData {
  layers: { id: LayerId; root: CNode; geo: CNode }[];
  hullGeo: CNode | null;
  lumens: CNode | null;
  /** Tissue colours (#rrggbb) by tissue id. */
  colors: string[];
  /** Sampled SDF grids the trees reference by id (src/sdf/grid.ts), registered by each worker first. */
  grids?: GridBuffer[];
  /** Rest maps of the trees' warp nodes (src/sdf/restMap.ts), registered with the grids. */
  maps?: RestMapSpec[];
}

export const VIEWS: Record<string, { dir: V3; up: V3 }> = {
  front: { dir: [0, 0, 1], up: [0, 1, 0] },
  back: { dir: [0, 0, -1], up: [0, 1, 0] },
  left: { dir: [1, 0, 0], up: [0, 1, 0] },
  right: { dir: [-1, 0, 0], up: [0, 1, 0] },
  top: { dir: [0, 1, 0], up: [0, 0, -1] },
  bottom: { dir: [0, -1, 0], up: [0, 0, 1] },
  iso: { dir: [0.55, 0.35, 0.76], up: [0, 1, 0] },
  iso2: { dir: [-0.55, 0.35, 0.76], up: [0, 1, 0] },
};

const nrm = (v: V3): V3 => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
const crs = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export function camera(o: Opts) {
  let fwd: V3, up: V3, eye: V3;
  if (o.eye) {
    eye = o.eye;
    fwd = nrm([o.target[0] - eye[0], o.target[1] - eye[1], o.target[2] - eye[2]]);
    up = Math.abs(fwd[1]) > 0.95 ? [0, 0, -1] : [0, 1, 0];
  } else if (o.slice) {
    const ax = o.slice.axis;
    fwd = ax === 0 ? [-1, 0, 0] : ax === 1 ? [0, -1, 0] : [0, 0, -1];
    up = ax === 1 ? [0, 0, -1] : [0, 1, 0];
    eye = [...o.target] as V3;
    eye[ax] = o.slice.v;
  } else {
    const v = VIEWS[o.view] ?? VIEWS.front;
    fwd = nrm([-v.dir[0], -v.dir[1], -v.dir[2]]);
    up = v.up;
    eye = [o.target[0] + v.dir[0] * 4, o.target[1] + v.dir[1] * 4, o.target[2] + v.dir[2] * 4];
  }
  const right = nrm(crs(fwd, up));
  const up2 = crs(right, fwd);
  return { eye, fwd, right, up: up2 };
}

function hexRGB(hex: string): V3 {
  const v = parseInt(hex.replace('#', ''), 16);
  return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
}

/** Cell size and prune margin of the fast evaluation (metres). */
export const CELL = 0.008;
export const MARGIN = 0.008;
export interface VerifyStats { calls: number; fast: number; mismatch: number; maxDiff: number; signFlips: number }

/** Renderer state of one worker: the scene, its cell caches and the exact fast evaluators. */
export class TileRenderer {
  private readonly o: Opts;
  private readonly S: SceneData;
  private readonly cam: ReturnType<typeof camera>;
  private readonly tcol: V3[];
  readonly geoCells: CellTrees;
  private readonly rootCells: CellTrees;
  private readonly auxCells: CellTrees;
  private readonly m: number;
  private readonly st: Int8Array;
  private readonly geos: CNode[];
  private readonly rv: Float64Array;
  readonly stats: VerifyStats = { calls: 0, fast: 0, mismatch: 0, maxDiff: 0, signFlips: 0 };

  constructor(o: Opts, S: SceneData) {
    this.o = o;
    this.S = S;
    this.cam = camera(o);
    this.tcol = S.colors.map(hexRGB);
    const pix = o.span / o.h;
    // slices read |d| < 0.7 px from the pruned trees: the margin must cover it
    this.m = Math.max(MARGIN, pix);
    const opt = { cell: CELL, margin: this.m };
    this.geoCells = new CellTrees(S.layers.map((l) => l.geo), opt);
    this.rootCells = new CellTrees(S.layers.map((l) => l.root), opt);
    this.auxCells = new CellTrees([S.lumens, S.hullGeo], opt);
    this.st = new Int8Array(S.layers.length);
    this.geos = S.layers.map((l) => l.geo);
    this.rv = new Float64Array(S.layers.length);
  }

  private clipD(x: number, y: number, z: number): number {
    let d = -Infinity;
    for (const c of this.o.clips) {
      const v = c.axis === 0 ? x : c.axis === 1 ? y : z;
      d = Math.max(d, c.gt ? v - c.v : c.v - v); // remove where (v > c) → keep v <= c
    }
    return d;
  }

  /** The original scene distance: every layer's full geometry tree. */
  private sceneFull(x: number, y: number, z: number): number {
    let d = Infinity;
    for (const l of this.S.layers) { const v = evalD(l.geo, x, y, z); if (v < d) d = v; }
    if (this.o.clips.length) d = Math.max(d, this.clipD(x, y, z));
    return d;
  }

  /**
   * The same value from the cell-pruned trees. Per layer the pruned value r is exact when |r| ≤ m;
   * r > m (EMPTY) means the true value is > m, r < −m (FULL) that it is < −m. The minimum over the
   * layers is then: among the deep layers (< −m) if any — their exact values from the full trees,
   * unless the clip settles max(min, clip) by itself; else the smallest exact value; else (every
   * layer beyond +m) the full trees with a running cap (evalBelow: exact below it).
   */
  private sceneFast(x: number, y: number, z: number): number {
    const L = this.S.layers, n = L.length, m = this.m, st = this.st;
    const P = this.geoCells.at(x, y, z);
    let dmin = Infinity, deep = false;
    for (let i = 0; i < n; i++) {
      const p = P[i];
      if (p === EMPTY) { st[i] = 1; continue; }
      if (p === FULL) { st[i] = -1; deep = true; continue; }
      const r = evalD(p, x, y, z);
      if (r > m) st[i] = 1;
      else if (r < -m) { st[i] = -1; deep = true; }
      else { st[i] = 0; if (r < dmin) dmin = r; }
    }
    const clip = this.o.clips.length > 0;
    let d: number;
    if (deep) {
      const cd = clip ? this.clipD(x, y, z) : -Infinity;
      // the minimum is < −m: max(min, clip) is the clip itself when the clip is ≥ −m
      if (clip && cd >= -m) return cd;
      d = Infinity;
      for (let i = 0; i < n; i++) if (st[i] < 0) {
        const v = evalFar(L[i].geo, x, y, z);
        if (v < d) d = v;
      }
      return clip ? Math.max(d, cd) : d;
    }
    d = dmin < Infinity ? dmin : minFar(this.geos, x, y, z);
    if (clip) d = Math.max(d, this.clipD(x, y, z));
    return d;
  }

  /** True if the ray (t ∈ [0, tMax]) provably stays > eps from every layer (tools/lib/segment.ts). */
  private rayClear(ro: V3, rd: V3, tMax: number, eps: number): boolean {
    const seg = { o: ro, d: rd, t0: 0, t1: tMax };
    for (const l of this.S.layers) if (!segClear(l.geo, seg, eps)) return false;
    return true;
  }

  private scene(x: number, y: number, z: number): number {
    if (this.o.full) return this.sceneFull(x, y, z);
    if (!this.o.verify) return this.sceneFast(x, y, z);
    const a = this.sceneFast(x, y, z), b = this.sceneFull(x, y, z);
    this.check(a, b);
    return b;
  }

  private check(a: number, b: number) {
    const s = this.stats;
    s.calls++;
    if (a !== b) {
      s.mismatch++;
      const df = Math.abs(a - b);
      if (df > s.maxDiff) s.maxDiff = df;
      if ((a < 0) !== (b < 0)) s.signFlips++;
    }
  }

  /** Render pixels [x0, x1) × [y0, y1) (rows from the top) into RGB bytes. */
  renderTile(x0: number, y0: number, x1: number, y1: number): Uint8Array {
    const o = this.o, cam = this.cam, tcol = this.tcol;
    const W = o.w, H = o.h, TW = x1 - x0;
    const out = new Uint8Array(TW * (y1 - y0) * 3);
    const aspect = W / H;
    const pix = o.span / H;
    const scene = (x: number, y: number, z: number) => this.scene(x, y, z);
    const clipD = (x: number, y: number, z: number) => this.clipD(x, y, z);

    const info = { d: 0, tid: 0, lid: 0 };
    for (let py = y0; py < y1; py++) {
      for (let px = x0; px < x1; px++) {
        const u = ((px + 0.5) / W - 0.5) * aspect, v = 0.5 - (py + 0.5) / H;
        let col: V3 = [0.09 + 0.05 * (1 - (py / H)), 0.1 + 0.05 * (1 - py / H), 0.12 + 0.06 * (1 - py / H)];
        if (o.slice) {
          const p: V3 = [
            cam.eye[0] + cam.right[0] * u * o.span + cam.up[0] * v * o.span,
            cam.eye[1] + cam.right[1] * u * o.span + cam.up[1] * v * o.span,
            cam.eye[2] + cam.right[2] * u * o.span + cam.up[2] * v * o.span,
          ];
          col = o.full ? this.slicePixelFull(p, pix, info) : this.slicePixel(p, pix, info);
        } else {
          let ro: V3, rd: V3, tMax: number;
          if (o.fov) {
            const th = Math.tan((o.fov * Math.PI) / 360);
            rd = nrm([
              cam.fwd[0] + cam.right[0] * u * 2 * th + cam.up[0] * v * 2 * th,
              cam.fwd[1] + cam.right[1] * u * 2 * th + cam.up[1] * v * 2 * th,
              cam.fwd[2] + cam.right[2] * u * 2 * th + cam.up[2] * v * 2 * th,
            ]);
            ro = cam.eye;
            tMax = 4;
          } else {
            ro = [
              cam.eye[0] + cam.right[0] * u * o.span + cam.up[0] * v * o.span,
              cam.eye[1] + cam.right[1] * u * o.span + cam.up[1] * v * o.span,
              cam.eye[2] + cam.right[2] * u * o.span + cam.up[2] * v * o.span,
            ];
            rd = cam.fwd;
            tMax = 8;
          }
          const pixAng = o.fov ? (2 * Math.tan((o.fov * Math.PI) / 360)) / H : 0;
          let t = 0, hit = false;
          // a ray that provably stays farther than the largest hit threshold from every layer hits
          // nothing: the pixel is the background whatever the march would do
          const clear = !o.full && this.rayClear(ro, rd, tMax, o.fov ? Math.max(tMax * pixAng * 0.5, 2e-6) : pix * 0.5);
          if (!clear || o.verify) for (let i = 0; i < 400 && t < tMax; i++) {
            const x = ro[0] + rd[0] * t, y = ro[1] + rd[1] * t, z = ro[2] + rd[2] * t;
            const d = scene(x, y, z);
            const eps = o.fov ? Math.max(t * pixAng * 0.5, 2e-6) : pix * 0.5;
            if (d < eps) { hit = true; break; }
            t += Math.max(d * 0.85, eps * 0.5);
          }
          if (clear && hit) { this.stats.calls++; this.stats.mismatch++; this.stats.signFlips++; }
          if (hit) {
            const x = ro[0] + rd[0] * t, y = ro[1] + rd[1] * t, z = ro[2] + rd[2] * t;
            const e = o.fov ? Math.max(t * pixAng, 2e-6) : pix * 0.5;
            const nx = scene(x + e, y, z) - scene(x - e, y, z);
            const ny = scene(x, y + e, z) - scene(x, y - e, z);
            const nz = scene(x, y, z + e) - scene(x, y, z - e);
            const n = nrm([nx, ny, nz]);
            // which layer / tissue
            const tid = o.full ? this.hitTissueFull(x, y, z, info) : this.hitTissue(x, y, z, info);
            const cut = o.clips.length > 0 && Math.abs(clipD(x, y, z)) < e * 2;
            const base = tcol[tid];
            const L1 = nrm([-0.4, 0.7, 0.6]);
            const L2: V3 = [-rd[0], -rd[1], -rd[2]];
            const dif = Math.max(0, n[0] * L1[0] + n[1] * L1[1] + n[2] * L1[2]) * 0.6 +
              Math.max(0, n[0] * L2[0] + n[1] * L2[1] + n[2] * L2[2]) * 0.45;
            // cheap AO
            let ao = 0;
            const aoStep = o.fov ? Math.max(t * 0.02, 1e-5) : o.span * 0.006;
            for (let k = 1; k <= 4; k++) {
              const s = aoStep * k;
              ao += Math.max(0, s - scene(x + n[0] * s, y + n[1] * s, z + n[2] * s)) / s;
            }
            const occ = Math.max(0.35, 1 - ao * 0.22);
            const amb = 0.18;
            const k = (amb + dif) * occ * (cut ? 0.8 : 1);
            col = [base[0] * k, base[1] * k, base[2] * k];
            if (cut) col = [col[0] * 0.9 + 0.05, col[1] * 0.9 + 0.05, col[2] * 0.9 + 0.08];
            if (o.fov) { // depth fog for inside views
              const f = Math.exp(-t / 0.25);
              col = [col[0] * f + 0.02 * (1 - f), col[1] * f, col[2] * f];
            }
          }
        }
        // grid
        if (o.grid && !o.fov) {
          const p: V3 = [
            cam.eye[0] + cam.right[0] * u * o.span + cam.up[0] * v * o.span,
            cam.eye[1] + cam.right[1] * u * o.span + cam.up[1] * v * o.span,
            cam.eye[2] + cam.right[2] * u * o.span + cam.up[2] * v * o.span,
          ];
          const ga = (val: number) => Math.abs(val / o.grid! - Math.round(val / o.grid!)) * o.grid! < pix * 0.5;
          let g = false;
          for (let k = 0; k < 3; k++) if (Math.abs(cam.fwd[k]) < 0.5 && ga(p[k])) g = true;
          if (g) col = [col[0] * 0.6 + 0.12, col[1] * 0.6 + 0.14, col[2] * 0.6 + 0.16];
        }
        const j = ((py - y0) * TW + (px - x0)) * 3;
        out[j] = Math.min(255, Math.max(0, Math.round(Math.pow(col[0], 1 / 1.0) * 255)));
        out[j + 1] = Math.min(255, Math.max(0, Math.round(col[1] * 255)));
        out[j + 2] = Math.min(255, Math.max(0, Math.round(col[2] * 255)));
      }
    }
    return out;
  }

  /** Tissue at a hit, original: the layer nearest to its surface (|d| of the full trees). */
  private hitTissueFull(x: number, y: number, z: number, info: { d: number; tid: number; lid: number }): number {
    let best = Infinity, tid = 0;
    for (const l of this.S.layers) {
      evalInfo(l.root, x, y, z, info);
      if (Math.abs(info.d) < best) { best = Math.abs(info.d); tid = info.tid; }
    }
    return tid;
  }

  /**
   * The same from the pruned full trees: layers beyond ±m cannot be the nearest when one is within
   * it; full evalInfo only for the layers whose |d| is within rounding of the smallest (a tie keeps
   * the original order); the original loop when every layer is beyond the margin.
   */
  private hitTissue(x: number, y: number, z: number, info: { d: number; tid: number; lid: number }): number {
    const L = this.S.layers, m = this.m, rv = this.rv;
    if (L.length === 1) { // the only layer is the nearest (the original loop's test kept)
      evalInfo(L[0].root, x, y, z, info);
      return Math.abs(info.d) < Infinity ? info.tid : 0;
    }
    const P = this.rootCells.at(x, y, z);
    let amin = Infinity;
    for (let i = 0; i < L.length; i++) {
      const p = P[i];
      const r = p === EMPTY || p === FULL ? Infinity : Math.abs(evalD(p, x, y, z));
      rv[i] = r <= m ? r : Infinity;
      if (rv[i] < amin) amin = rv[i];
    }
    let tid: number;
    if (amin === Infinity) tid = this.hitTissueFull(x, y, z, info);
    else {
      let best = Infinity;
      tid = 0;
      for (let i = 0; i < L.length; i++) {
        if (!(rv[i] <= amin + 1e-12)) continue;
        evalInfo(L[i].root, x, y, z, info);
        if (Math.abs(info.d) < best) { best = Math.abs(info.d); tid = info.tid; }
      }
    }
    if (this.o.verify) {
      const t0 = this.hitTissueFull(x, y, z, { d: 0, tid: 0, lid: 0 });
      this.stats.calls++;
      if (t0 !== tid) { this.stats.mismatch++; this.stats.signFlips++; }
    }
    return tid;
  }

  /** Slice pixel, original: every layer's full tree. */
  private slicePixelFull(p: V3, pix: number, info: { d: number; tid: number; lid: number }): V3 {
    const S = this.S, tcol = this.tcol;
    let col: V3;
    let best = Infinity, bt = -1, edge = false;
    for (const l of S.layers) {
      evalInfo(l.root, p[0], p[1], p[2], info);
      if (Math.abs(info.d) < pix * 0.7) edge = true;
      if (info.d < 0 && info.d < best) { best = info.d; bt = info.tid; }
    }
    if (bt >= 0) col = tcol[bt];
    else if (S.lumens && evalD(S.lumens, p[0], p[1], p[2]) < 0) col = [0.16, 0.22, 0.38];
    else if (S.hullGeo && evalD(S.hullGeo, p[0], p[1], p[2]) < 0) col = [0.2, 0.17, 0.16];
    else col = [0.04, 0.04, 0.05];
    if (edge) col = [col[0] * 0.35, col[1] * 0.35, col[2] * 0.35];
    return col;
  }

  /**
   * Slice pixel from the pruned full trees: the edge test |d| < 0.7 px reads values within the margin
   * (m ≥ 1 px), inside = the sign; the deepest layer and its tissue from the full trees, only for the
   * layers the point is inside; lumens and hull by sign.
   */
  private slicePixel(p: V3, pix: number, info: { d: number; tid: number; lid: number }): V3 {
    const S = this.S, tcol = this.tcol, L = S.layers, m = this.m, rv = this.rv;
    const [x, y, z] = p;
    const P = this.rootCells.at(x, y, z);
    let edge = false, anyIn = false;
    for (let i = 0; i < L.length; i++) {
      const r = P[i] === EMPTY ? Infinity : P[i] === FULL ? -Infinity : evalD(P[i] as CNode, x, y, z);
      rv[i] = r;
      if (r >= -m && r <= m && Math.abs(r) < pix * 0.7) edge = true;
      if (r < 0) anyIn = true;
    }
    let best = Infinity, bt = -1;
    if (anyIn) for (let i = 0; i < L.length; i++) if (rv[i] < 0) {
      evalInfo(L[i].root, x, y, z, info);
      if (info.d < 0 && info.d < best) { best = info.d; bt = info.tid; }
    }
    if (this.o.verify) this.checkSlice(p, pix, edge, bt, info);
    let col: V3;
    if (bt >= 0) col = tcol[bt];
    else if (S.lumens && this.auxSign(0, x, y, z) < 0) col = [0.16, 0.22, 0.38];
    else if (S.hullGeo && this.auxSign(1, x, y, z) < 0) col = [0.2, 0.17, 0.16];
    else col = [0.04, 0.04, 0.05];
    if (edge) col = [col[0] * 0.35, col[1] * 0.35, col[2] * 0.35];
    return col;
  }

  private auxSign(i: number, x: number, y: number, z: number): number {
    const p: Pruned = this.auxCells.at(x, y, z)[i];
    const v = p === EMPTY ? 1 : p === FULL ? -1 : evalD(p, x, y, z);
    if (this.o.verify) {
      const f = evalD((i === 0 ? this.S.lumens : this.S.hullGeo)!, x, y, z);
      this.stats.calls++;
      if ((v < 0) !== (f < 0)) { this.stats.mismatch++; this.stats.signFlips++; }
    }
    return v;
  }

  private checkSlice(p: V3, pix: number, edge: boolean, bt: number, info: { d: number; tid: number; lid: number }) {
    const s = this.stats;
    let best = Infinity, bt0 = -1, edge0 = false;
    const tmp = { d: 0, tid: 0, lid: 0 };
    for (const l of this.S.layers) {
      evalInfo(l.root, p[0], p[1], p[2], tmp);
      if (Math.abs(tmp.d) < pix * 0.7) edge0 = true;
      if (tmp.d < 0 && tmp.d < best) { best = tmp.d; bt0 = tmp.tid; }
    }
    s.calls++;
    if (edge0 !== edge || bt0 !== bt) { s.mismatch++; s.signFlips++; }
    void info;
  }
}
