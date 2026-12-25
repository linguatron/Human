/**
 * Vectorised evaluation of compiled (and usually pruned) SDF trees over many points at once.
 * Used by the meshing workers: one pass for the distance grid, one pass with material channels
 * for the final vertices.
 *
 * Material channels (CH = 6 floats per point): r, g, b (linear), roughness, wetness, bump.
 * Plus a dominant tissue id per point, and optionally the global id of the winning leaf's fibre
 * record (CFiber[1], see sdf/fiber.ts; 0 = none). Every leaf has one tissue (grid leaves too: their
 * point-dependent labels only matter to evalInfo, sdf/evalScalar.ts).
 *
 * Warp nodes (sdf/restMap.ts): the P coordinates M(x) and the child's whole evaluation stay in DOUBLE
 * precision (a second evaluator whose scratch arrays are Float64Array; the loops are the same), and
 * only σ·child is rounded to the caller's float32 output — so a warp adds no rounding of its own and
 * agrees bit for bit with the scalar evaluator wherever the child's batch evaluation does (primitives,
 * hard unions, intersections and subtractions). The identity map passes the child straight through
 * (bit for bit the unwarped tree).
 */
import type { CNode, CPrim } from './types';
import { isCPrim } from './types';
import { primDist, dispValue, roundCone, ringShape } from './prims';
import { gridDist, gridOf } from './grid';
import { warpMapOf } from './restMap';

export const CH = 6;
/** Floats per tissue of the colour variation table (Anatomy.tissueVary): r, g, b ratio, 1 / size, amount. */
export const VARY = 5;

/** Point / value arrays of the batch evaluators: float32, or float64 below a warp (see the module doc). */
export type FArr = Float32Array | Float64Array;

/** Scratch arrays by length (float64 ones for the evaluator of warp children). */
export class Pool {
  private free = new Map<number, FArr[]>();
  constructor(private readonly f64 = false) {}
  get(n: number): FArr {
    const l = this.free.get(n);
    return l && l.length ? l.pop()! : this.f64 ? new Float64Array(n) : new Float32Array(n);
  }
  put(a: FArr) {
    let l = this.free.get(a.length);
    if (!l) { l = []; this.free.set(a.length, l); }
    l.push(a);
  }
}

export class BatchEvaluator {
  private pool: Pool;
  /** The double-precision evaluator of warp children (this one if it is that already), on first use. */
  private w64: BatchEvaluator | null = null;
  /** Work counter: primitive evaluations (points × leaves) of mat() since construction. */
  primEvals = 0;
  /** tissueChannels[tid*CH + c]; f64: scratch in double precision (the evaluator of warp children). */
  constructor(private tissueChannels: Float32Array, private readonly f64 = false) {
    this.pool = new Pool(f64);
  }

  private wide(): BatchEvaluator {
    return this.f64 ? this : (this.w64 ??= new BatchEvaluator(this.tissueChannels, true));
  }

  // ───────────────────────── distance only ─────────────────────────
  dist(n: CNode, X: FArr, Y: FArr, Z: FArr, cnt: number, out: FArr): void {
    if (isCPrim(n)) { primBatch(n, X, Y, Z, cnt, out); return; }
    switch (n.op) {
      case 'union': {
        this.dist(n.ch[0], X, Y, Z, cnt, out);
        if (n.ch.length === 1) return;
        const tmp = this.pool.get(out.length);
        const k = n.k;
        for (let c = 1; c < n.ch.length; c++) {
          this.dist(n.ch[c], X, Y, Z, cnt, tmp);
          if (k > 0) {
            const ik = 1 / k;
            for (let i = 0; i < cnt; i++) {
              const a = out[i], b = tmp[i];
              let h = 0.5 + 0.5 * (b - a) * ik;
              h = h < 0 ? 0 : h > 1 ? 1 : h;
              out[i] = b + (a - b) * h - k * h * (1 - h);
            }
          } else {
            for (let i = 0; i < cnt; i++) if (tmp[i] < out[i]) out[i] = tmp[i];
          }
        }
        this.pool.put(tmp);
        return;
      }
      case 'inter': {
        this.dist(n.ch[0], X, Y, Z, cnt, out);
        const tmp = this.pool.get(out.length);
        const k = n.k;
        for (let c = 1; c < n.ch.length; c++) {
          this.dist(n.ch[c], X, Y, Z, cnt, tmp);
          if (k > 0) {
            const ik = 1 / k;
            for (let i = 0; i < cnt; i++) {
              const a = out[i], b = tmp[i];
              let h = 0.5 - 0.5 * (b - a) * ik;
              h = h < 0 ? 0 : h > 1 ? 1 : h;
              out[i] = b + (a - b) * h + k * h * (1 - h);
            }
          } else {
            for (let i = 0; i < cnt; i++) if (tmp[i] > out[i]) out[i] = tmp[i];
          }
        }
        this.pool.put(tmp);
        return;
      }
      case 'sub': {
        this.dist(n.a, X, Y, Z, cnt, out);
        const tmp = this.pool.get(out.length);
        this.dist(n.b, X, Y, Z, cnt, tmp);
        const k = n.k;
        if (k > 0) {
          const ik = 1 / k;
          for (let i = 0; i < cnt; i++) {
            const a = out[i], b = -tmp[i];
            let h = 0.5 - 0.5 * (b - a) * ik;
            h = h < 0 ? 0 : h > 1 ? 1 : h;
            out[i] = b + (a - b) * h + k * h * (1 - h);
          }
        } else {
          for (let i = 0; i < cnt; i++) { const b = -tmp[i]; if (b > out[i]) out[i] = b; }
        }
        this.pool.put(tmp);
        return;
      }
      case 'shell': {
        this.dist(n.ch, X, Y, Z, cnt, out);
        const t = n.t;
        for (let i = 0; i < cnt; i++) out[i] = Math.abs(out[i]) - t;
        return;
      }
      case 'offset': {
        this.dist(n.ch, X, Y, Z, cnt, out);
        const r = n.r;
        for (let i = 0; i < cnt; i++) out[i] -= r;
        return;
      }
      case 'neg': {
        this.dist(n.ch, X, Y, Z, cnt, out);
        for (let i = 0; i < cnt; i++) out[i] = -out[i];
        return;
      }
      case 'disp': {
        this.dist(n.ch, X, Y, Z, cnt, out);
        const { fn, amp, freq, axis, seed } = n;
        // only points near the surface need displacement; far points keep their value
        const lim = Math.abs(amp) * 4 + 1e-9;
        for (let i = 0; i < cnt; i++) {
          if (Math.abs(out[i]) > lim) continue;
          out[i] -= amp * dispValue(fn, X[i], Y[i], Z[i], freq, axis[0], axis[1], axis[2], seed, out[i], amp);
        }
        return;
      }
      case 'warp': {
        const map = warpMapOf(n);
        if (map.identity) { this.dist(n.ch, X, Y, Z, cnt, out); return; }
        // P coordinates and the child in double precision, σ·child rounded once into out
        const w = this.wide(), len = out.length, p = w.pool;
        const PX = p.get(len) as Float64Array, PY = p.get(len) as Float64Array, PZ = p.get(len) as Float64Array, D = p.get(len);
        map.applyBatch(X, Y, Z, cnt, PX, PY, PZ);
        w.dist(n.ch, PX, PY, PZ, cnt, D);
        // σ·child, or the map's local σ field (restMap.ts scale)
        map.scaleBatch(X, Y, Z, cnt, D, out, n.s);
        p.put(PX); p.put(PY); p.put(PZ); p.put(D);
        return;
      }
    }
  }

  // ───────────────────────── distance + material ─────────────────────────
  /**
   * outD: distance; outC: CH channels per point (interleaved); outT: dominant tissue id; outF
   * (optional; three sections of outF.length / 3 ≥ cnt): [0, S) the fibre record id of the winning
   * leaf (0 = none; −1 = a fibreless clipping leaf, FiberMark.fc, see pickFiber), [S, 2S) the
   * runner-up record of a union (the nearest other record competing for the point; 0 = none) and
   * [2S, 3S) its gap (the difference of the two distances, m; NO_GAP = none) — the renderer
   * crossfades two records near their boundary. The fibre follows the tissue, except that a winner
   * without fibres in an intersection or subtraction (a clipping surface: a shared skin clip, a
   * corridor) keeps the fibres of what it clips.
   */
  mat(
    n: CNode, X: FArr, Y: FArr, Z: FArr, cnt: number,
    outD: FArr, outC: FArr, outT: FArr, outF?: FArr,
  ): void {
    if (isCPrim(n)) {
      primBatch(n, X, Y, Z, cnt, outD);
      this.primEvals += cnt;
      const tid = (n as CPrim).tid;
      const tc = this.tissueChannels, o = tid * CH;
      for (let i = 0; i < cnt; i++) {
        const j = i * CH;
        for (let c = 0; c < CH; c++) outC[j + c] = tc[o + c];
        outT[i] = tid;
      }
      if (outF) {
        const p = n as CPrim, S = outF.length / 3;
        outF.fill(p.fb ? p.fb[1] : p.fc ? -1 : 0, 0, cnt);
        outF.fill(0, S, S + cnt);
        outF.fill(NO_GAP, 2 * S, 2 * S + cnt);
      }
      return;
    }
    const pool = this.pool;
    switch (n.op) {
      case 'union': case 'inter': {
        const isU = n.op === 'union';
        this.mat(n.ch[0], X, Y, Z, cnt, outD, outC, outT, outF);
        if (n.ch.length === 1) return;
        const tD = pool.get(outD.length), tC = pool.get(outC.length), tT = pool.get(outT.length);
        const tF = outF ? pool.get(outF.length) : undefined;
        const S = outF ? outF.length / 3 : 0, S2 = 2 * S;
        const k = n.k, ik = k > 0 ? 1 / k : 0;
        for (let c = 1; c < n.ch.length; c++) {
          this.mat(n.ch[c], X, Y, Z, cnt, tD, tC, tT, tF);
          for (let i = 0; i < cnt; i++) {
            const a = outD[i], b = tD[i];
            let h: number; // weight of a
            if (k > 0) {
              h = isU ? 0.5 + 0.5 * (b - a) * ik : 0.5 - 0.5 * (b - a) * ik;
              h = h < 0 ? 0 : h > 1 ? 1 : h;
              outD[i] = isU ? b + (a - b) * h - k * h * (1 - h) : b + (a - b) * h + k * h * (1 - h);
            } else {
              const takeA = isU ? a <= b : a >= b;
              h = takeA ? 1 : 0;
              outD[i] = takeA ? a : b;
            }
            if (h < 1) {
              const j = i * CH;
              if (h <= 0) { for (let q = 0; q < CH; q++) outC[j + q] = tC[j + q]; }
              else { for (let q = 0; q < CH; q++) outC[j + q] = tC[j + q] + (outC[j + q] - tC[j + q]) * h; }
              if (h < 0.5) outT[i] = tT[i];
            }
            if (tF) {
              const F = outF!, fa = F[i], fb = tF[i];
              if (isU) {
                // the winner's fibres; the runner-up: the loser's record (gap = the difference of
                // the two distances) or the winner's own runner-up, whichever is closer
                const gap = a > b ? a - b : b - a;
                if (h < 0.5) {
                  F[i] = fb;
                  if (fa > 0 && fa !== fb && gap < tF[S2 + i]) { F[S + i] = fa; F[S2 + i] = gap; }
                  else { F[S + i] = tF[S + i]; F[S2 + i] = tF[S2 + i]; }
                } else if (fb > 0 && fb !== fa && gap < F[S2 + i]) { F[S + i] = fb; F[S2 + i] = gap; }
              } else {
                // intersection: the winner's, else the loser's (a clip shows the fibres of what it
                // clips); the runner-up goes with the record
                const f = h < 0.5 ? pickFiber(fb, fa) : pickFiber(fa, fb);
                if (f !== fa) {
                  F[i] = f;
                  if (f === fb) { F[S + i] = tF[S + i]; F[S2 + i] = tF[S2 + i]; } else { F[S + i] = 0; F[S2 + i] = NO_GAP; }
                }
              }
            }
          }
        }
        pool.put(tD); pool.put(tC); pool.put(tT);
        if (tF) pool.put(tF);
        return;
      }
      case 'sub': {
        this.mat(n.a, X, Y, Z, cnt, outD, outC, outT, outF);
        const tD = pool.get(outD.length), tC = pool.get(outC.length), tT = pool.get(outT.length);
        const tF = outF ? pool.get(outF.length) : undefined;
        const S = outF ? outF.length / 3 : 0, S2 = 2 * S;
        this.mat(n.b, X, Y, Z, cnt, tD, tC, tT, tF);
        const k = n.k, ik = k > 0 ? 1 / k : 0;
        for (let i = 0; i < cnt; i++) {
          const a = outD[i], b = -tD[i];
          let h: number;
          if (k > 0) {
            h = 0.5 - 0.5 * (b - a) * ik;
            h = h < 0 ? 0 : h > 1 ? 1 : h;
            outD[i] = b + (a - b) * h + k * h * (1 - h);
          } else {
            h = a >= b ? 1 : 0;
            outD[i] = a >= b ? a : b;
          }
          if (h < 1) {
            const j = i * CH;
            if (h <= 0) { for (let q = 0; q < CH; q++) outC[j + q] = tC[j + q]; }
            else { for (let q = 0; q < CH; q++) outC[j + q] = tC[j + q] + (outC[j + q] - tC[j + q]) * h; }
            if (h < 0.5) {
              outT[i] = tT[i];
              // the cut surface: b's fibres, else those of the solid it cuts
              if (tF) {
                const F = outF!, fa = F[i], f = pickFiber(tF[i], fa);
                if (f !== fa) {
                  F[i] = f;
                  if (f === tF[i]) { F[S + i] = tF[S + i]; F[S2 + i] = tF[S2 + i]; } else { F[S + i] = 0; F[S2 + i] = NO_GAP; }
                }
              }
            }
          }
        }
        pool.put(tD); pool.put(tC); pool.put(tT);
        if (tF) pool.put(tF);
        return;
      }
      case 'shell': {
        this.mat(n.ch, X, Y, Z, cnt, outD, outC, outT, outF);
        for (let i = 0; i < cnt; i++) outD[i] = Math.abs(outD[i]) - n.t;
        return;
      }
      case 'offset': {
        this.mat(n.ch, X, Y, Z, cnt, outD, outC, outT, outF);
        for (let i = 0; i < cnt; i++) outD[i] -= n.r;
        return;
      }
      case 'neg': {
        this.mat(n.ch, X, Y, Z, cnt, outD, outC, outT, outF);
        for (let i = 0; i < cnt; i++) outD[i] = -outD[i];
        return;
      }
      case 'disp': {
        this.mat(n.ch, X, Y, Z, cnt, outD, outC, outT, outF);
        const { fn, amp, freq, axis, seed, sid } = n;
        const lim = Math.abs(amp) * 4 + 1e-9;
        const tc = this.tissueChannels, so = sid === undefined ? 0 : sid * CH;
        for (let i = 0; i < cnt; i++) {
          if (Math.abs(outD[i]) > lim) continue;
          const v = amp * dispValue(fn, X[i], Y[i], Z[i], freq, axis[0], axis[1], axis[2], seed, outD[i], amp);
          outD[i] -= v;
          // the displaced surface sinks into the tissue of the grooves (full at a depth of 1 / freq)
          if (sid !== undefined && v < 0) {
            let t = -v * freq;
            t = t > 1 ? 1 : t * t * (3 - 2 * t);
            const j = i * CH;
            for (let q = 0; q < CH; q++) outC[j + q] += (tc[so + q] - outC[j + q]) * t;
          }
        }
        return;
      }
      case 'warp': {
        const map = warpMapOf(n);
        if (map.identity) { this.mat(n.ch, X, Y, Z, cnt, outD, outC, outT, outF); return; }
        // as dist(): the child in double precision; channels, tissue and fibres are the child's at M(x)
        const w = this.wide(), len = outD.length, p = w.pool;
        const PX = p.get(len) as Float64Array, PY = p.get(len) as Float64Array, PZ = p.get(len) as Float64Array, D = p.get(len);
        map.applyBatch(X, Y, Z, cnt, PX, PY, PZ);
        const e0 = w.primEvals;
        w.mat(n.ch, PX, PY, PZ, cnt, D, outC, outT, outF);
        if (w !== this) this.primEvals += w.primEvals - e0;
        const s = n.s;
        map.scaleBatch(X, Y, Z, cnt, D, outD, s);
        if (outF) {
          // the runner-up gaps are child (P) distances: scaled like the distance at that point in S
          const S = outF.length / 3;
          for (let i = 0; i < cnt; i++) {
            const g = 2 * S + i;
            if (outF[g] === NO_GAP) continue;
            const f = map.local && D[i] !== 0 ? outD[i] / D[i] : s;
            outF[g] = (f > 0 ? f : s) * outF[g];
          }
        }
        p.put(PX); p.put(PY); p.put(PZ); p.put(D);
        return;
      }
    }
  }
}

/** Gap of "no runner-up" in BatchEvaluator.mat's fibre channel. */
export const NO_GAP = 1e9;

/**
 * Fibre of a surface whose winner has fibre value w and the other operand l (intersection,
 * subtraction): a record (> 0) of the winner, else of the other; else "clip" (−1: a fibreless clipping
 * leaf, resolved by the mesher, see FiberMark.fc) if either is; else none (0).
 */
function pickFiber(w: number, l: number): number {
  return w > 0 ? w : l > 0 ? l : w < 0 || l < 0 ? -1 : 0;
}

/** Evaluate one primitive over many points (specialised loops for the hot primitive kinds). */
export function primBatch(p: CPrim, X: FArr, Y: FArr, Z: FArr, cnt: number, out: FArr): void {
  switch (p.k) {
    case 'sphere': {
      const cx = p.c[0], cy = p.c[1], cz = p.c[2], r = p.r;
      for (let i = 0; i < cnt; i++) {
        const dx = X[i] - cx, dy = Y[i] - cy, dz = Z[i] - cz;
        out[i] = Math.sqrt(dx * dx + dy * dy + dz * dz) - r;
      }
      return;
    }
    case 'capsule': {
      const ax = p.a[0], ay = p.a[1], az = p.a[2];
      const bax = p.b[0] - ax, bay = p.b[1] - ay, baz = p.b[2] - az;
      const bb = bax * bax + bay * bay + baz * baz, ibb = bb > 0 ? 1 / bb : 0, r = p.r;
      for (let i = 0; i < cnt; i++) {
        const pax = X[i] - ax, pay = Y[i] - ay, paz = Z[i] - az;
        let h = (pax * bax + pay * bay + paz * baz) * ibb;
        h = h < 0 ? 0 : h > 1 ? 1 : h;
        const qx = pax - bax * h, qy = pay - bay * h, qz = paz - baz * h;
        out[i] = Math.sqrt(qx * qx + qy * qy + qz * qz) - r;
      }
      return;
    }
    case 'ellipsoid': {
      const cx = p.c[0], cy = p.c[1], cz = p.c[2];
      const irx = 1 / p.r[0], iry = 1 / p.r[1], irz = 1 / p.r[2];
      const rmin = Math.min(p.r[0], p.r[1], p.r[2]);
      const rmax = Math.max(p.r[0], p.r[1], p.r[2]);
      if (!p.m) {
        // axis-aligned: the identity rotation leaves the offsets unchanged (up to the sign of zero)
        for (let i = 0; i < cnt; i++) {
          const lx = X[i] - cx, ly = Y[i] - cy, lz = Z[i] - cz;
          const ax = lx * irx, ay = ly * iry, az = lz * irz;
          const k0 = Math.sqrt(ax * ax + ay * ay + az * az);
          const bx = ax * irx, by = ay * iry, bz = az * irz;
          const k1 = Math.sqrt(bx * bx + by * by + bz * bz);
          let f = k1 < 1e-12 ? -rmin : (k0 * (k0 - 1)) / k1;
          if (k0 > 1) { const sph = Math.sqrt(lx * lx + ly * ly + lz * lz) - rmax; if (sph > f) f = sph; }
          out[i] = f;
        }
        return;
      }
      const m = p.m;
      for (let i = 0; i < cnt; i++) {
        const dx = X[i] - cx, dy = Y[i] - cy, dz = Z[i] - cz;
        const lx = m[0] * dx + m[1] * dy + m[2] * dz;
        const ly = m[3] * dx + m[4] * dy + m[5] * dz;
        const lz = m[6] * dx + m[7] * dy + m[8] * dz;
        const ax = lx * irx, ay = ly * iry, az = lz * irz;
        const k0 = Math.sqrt(ax * ax + ay * ay + az * az);
        const bx = ax * irx, by = ay * iry, bz = az * irz;
        const k1 = Math.sqrt(bx * bx + by * by + bz * bz);
        let f = k1 < 1e-12 ? -rmin : (k0 * (k0 - 1)) / k1;
        // outside, |p| − rmax is a true lower bound; it fixes the far-field underestimate (see prims.ts)
        if (k0 > 1) { const sph = Math.sqrt(lx * lx + ly * ly + lz * lz) - rmax; if (sph > f) f = sph; }
        out[i] = f;
      }
      return;
    }
    case 'cone': {
      const a = p.a, b = p.b;
      for (let i = 0; i < cnt; i++) out[i] = roundCone(X[i], Y[i], Z[i], a[0], a[1], a[2], b[0], b[1], b[2], p.ra, p.rb);
      return;
    }
    case 'plane': {
      const nx = p.n[0], ny = p.n[1], nz = p.n[2], o = p.o;
      for (let i = 0; i < cnt; i++) out[i] = X[i] * nx + Y[i] * ny + Z[i] * nz - o;
      return;
    }
    case 'tube': {
      // segment-outer loop with the per-segment constants hoisted; every point computes exactly the
      // expressions of primDist (same order of operations), so the results are bit-identical
      const pts = p.pts, rs = p.r, len = p.len;
      const amp = p.ringAmp ?? 0, per = p.ringPeriod ?? 1, s0 = p.s0 ?? 0;
      const ns = pts.length - 1;
      if (ns < 1) { for (let i = 0; i < cnt; i++) out[i] = Infinity; return; }
      for (let s = 0; s < ns; s++) {
        const a = pts[s], b = pts[s + 1];
        const ax = a[0], ay = a[1], az = a[2];
        const bax = b[0] - ax, bay = b[1] - ay, baz = b[2] - az;
        const bb = bax * bax + bay * bay + baz * baz;
        const r0 = rs[s], dr = rs[s + 1] - rs[s];
        const l0 = len[s], dl = len[s + 1] - len[s];
        const first = s === 0;
        if (amp === 0) {
          for (let i = 0; i < cnt; i++) {
            const pax = X[i] - ax, pay = Y[i] - ay, paz = Z[i] - az;
            let h = bb > 0 ? (pax * bax + pay * bay + paz * baz) / bb : 0;
            h = h < 0 ? 0 : h > 1 ? 1 : h;
            const qx = pax - bax * h, qy = pay - bay * h, qz = paz - baz * h;
            const r = r0 + dr * h;
            const d = Math.sqrt(qx * qx + qy * qy + qz * qz) - r;
            if (first || d < out[i]) out[i] = d;
          }
          continue;
        }
        // ring modulation: the factor 1 + amp·ring (ring ∈ [0, 1]) is at most ringMax, so (rounding
        // is monotonic) d ≥ |q| − r·ringMax — a segment that cannot beat the running minimum skips
        // the cosine; the others compute exactly the expression above
        const ringMax = amp > 0 ? 1 + amp : 1;
        for (let i = 0; i < cnt; i++) {
          const pax = X[i] - ax, pay = Y[i] - ay, paz = Z[i] - az;
          let h = bb > 0 ? (pax * bax + pay * bay + paz * baz) / bb : 0;
          h = h < 0 ? 0 : h > 1 ? 1 : h;
          const qx = pax - bax * h, qy = pay - bay * h, qz = paz - baz * h;
          let r = r0 + dr * h;
          const q = Math.sqrt(qx * qx + qy * qy + qz * qz);
          if (!first && q - r * ringMax >= out[i]) continue;
          r *= 1 + amp * ringShape((s0 + l0 + dl * h) / per);
          const d = q - r;
          if (first || d < out[i]) out[i] = d;
        }
      }
      return;
    }
    case 'box': {
      // the expressions of primDist (same order of operations: bit-identical)
      const cx = p.c[0], cy = p.c[1], cz = p.c[2];
      const hx = p.h[0], hy = p.h[1], hz = p.h[2];
      const rr = p.round ?? 0;
      const m = p.m;
      for (let i = 0; i < cnt; i++) {
        let dx = X[i] - cx, dy = Y[i] - cy, dz = Z[i] - cz;
        if (m) {
          const lx = m[0] * dx + m[1] * dy + m[2] * dz;
          const ly = m[3] * dx + m[4] * dy + m[5] * dz;
          const lz = m[6] * dx + m[7] * dy + m[8] * dz;
          dx = lx; dy = ly; dz = lz;
        }
        const qx = Math.abs(dx) - hx + rr, qy = Math.abs(dy) - hy + rr, qz = Math.abs(dz) - hz + rr;
        const ox = Math.max(qx, 0), oy = Math.max(qy, 0), oz = Math.max(qz, 0);
        out[i] = Math.sqrt(ox * ox + oy * oy + oz * oz) + Math.min(Math.max(qx, qy, qz), 0) - rr;
      }
      return;
    }
    case 'grid': {
      // the scalar expression itself (sdf/grid.ts gridDist): bit-identical; the data resolved once
      gridOf(p);
      for (let i = 0; i < cnt; i++) out[i] = gridDist(p, X[i], Y[i], Z[i]);
      return;
    }
    default:
      for (let i = 0; i < cnt; i++) out[i] = primDist(p, X[i], Y[i], Z[i]);
  }
}
