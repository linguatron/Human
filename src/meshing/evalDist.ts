/**
 * Batch distance evaluator for the mesher: same semantics as sdf/evalBatch BatchEvaluator.dist,
 * plus the thin-wall subtraction of the mesher's thickened trees (see chunkMesher.ts, "Thin walls"):
 *
 *   sub with T:      d = max(A, −B)  (smooth k: smax(A, −B, k)),  B = max(b, X)
 *     without h:     A = a,  X = a + T                          — a − (b ∩ inset(a, T)): walls grow
 *                                                                  inwards (into the cavity) to T
 *     with h (hull): X = min(a + T, −h − T)                     — the same, but only deeper than T
 *                                                                  below the hull surface;
 *                    A = min(a, G),  G = max(b − T, a − T, h + hc, −h − T)
 *                                                                — within that skin band, walls grow
 *                                                                  outwards instead (clipped by the hull),
 *                                                                  so lumen openings stay open, nothing
 *                                                                  sticks out of the skin, and the cavity
 *                                                                  itself stays exact
 *     out (partly open hollowings): B = b,  A = min(a, G),  G = max(b − T, a − T, h + hc)
 *                                                                — outward growth only, clipped by the
 *                                                                  hull (h = −∞ with hFull)
 *   hc (default 0): outward growth stops hc below the hull (inner layers must not reach the skin)
 *   sub with bFull:  b is −∞ over the evaluated region
 */
import type { CNode } from '../sdf/types';
import { isCPrim } from '../sdf/types';
import { primBatch } from '../sdf/evalBatch';
import { dispValue } from '../sdf/prims';
import type { XSub } from './cull';

class Pool {
  private free = new Map<number, Float32Array[]>();
  get(n: number): Float32Array {
    const l = this.free.get(n);
    return l && l.length ? l.pop()! : new Float32Array(n);
  }
  put(a: Float32Array): void {
    let l = this.free.get(a.length);
    if (!l) this.free.set(a.length, (l = []));
    l.push(a);
  }
}

export class DistEvaluator {
  private readonly pool = new Pool();
  private readonly idxFree: Int32Array[] = [];
  private idxLive = 0;
  /** Work counter: primitive evaluations (points × leaves) since construction. */
  primEvals = 0;

  /** Index scratch for the current nesting level (h selections never nest deeper than the tree). */
  private idx(n: number): Int32Array {
    let a = this.idxFree[this.idxLive];
    if (!a || a.length < n) this.idxFree[this.idxLive] = a = new Int32Array(n);
    return a;
  }

  dist(n: CNode, X: Float32Array, Y: Float32Array, Z: Float32Array, cnt: number, out: Float32Array): void {
    if (isCPrim(n)) {
      primBatch(n, X, Y, Z, cnt, out);
      this.primEvals += cnt;
      return;
    }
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
        if (n.ch.length === 1) return;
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
        const x = n as XSub;
        const tmp = this.pool.get(out.length);
        if (x.bFull) tmp.fill(-1e30, 0, cnt);
        else this.dist(n.b, X, Y, Z, cnt, tmp);
        const T = x.T ?? 0;
        if (T > 0 && (x.h || x.out)) {
          // h only matters where a lumen is within T of the wall (b < a + T): growth needs
          // b − T < a, and X can only exceed b if b < a + T. Evaluate it for those points only.
          const hc = x.hc ?? 0;
          let th: Float32Array | null = null;
          let sel: Int32Array | null = null, m = 0;
          if (x.h) {
            sel = this.idx(out.length);
            for (let i = 0; i < cnt; i++) if (tmp[i] < out[i] + T) sel[m++] = i;
            if (m > 0) {
              const SX = this.pool.get(out.length), SY = this.pool.get(out.length), SZ = this.pool.get(out.length);
              for (let j = 0; j < m; j++) { const i = sel[j]; SX[j] = X[i]; SY[j] = Y[i]; SZ[j] = Z[i]; }
              th = this.pool.get(out.length);
              this.idxLive++; // sel stays live while h is evaluated
              this.dist(x.h, SX, SY, SZ, m, th);
              this.idxLive--;
              this.pool.put(SX); this.pool.put(SY); this.pool.put(SZ);
            }
          }
          if (x.out) {
            // outward growth only: A = min(a, max(b − T, a − T, h + hc)), B = b
            if (sel) {
              for (let j = 0; j < m; j++) {
                const i = sel[j], a = out[i];
                let g = tmp[i] - T;
                if (a - T > g) g = a - T;
                if (th![j] + hc > g) g = th![j] + hc;
                if (g < a) out[i] = g;
              }
            } else {
              // h ≡ −∞ (hFull)
              for (let i = 0; i < cnt; i++) {
                const a = out[i];
                let g = tmp[i] - T;
                if (a - T > g) g = a - T;
                if (g < a) out[i] = g;
              }
            }
          } else {
            // root: B = max(b, min(a + T, −h − T)); A = min(a, max(b − T, a − T, h + hc, −h − T))
            for (let j = 0; j < m; j++) {
              const i = sel![j], a = out[i], b = tmp[i], h = th![j];
              const xa = a + T, xh = -h - T;
              const xv = xa < xh ? xa : xh;
              if (xv > b) tmp[i] = xv;
              let g = b - T;
              if (a - T > g) g = a - T;
              if (h + hc > g) g = h + hc;
              if (xh > g) g = xh;
              if (g < a) out[i] = g;
            }
          }
          if (th) this.pool.put(th);
        } else if (T > 0) {
          for (let i = 0; i < cnt; i++) { const c = out[i] + T; if (c > tmp[i]) tmp[i] = c; }
        }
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
        const lim = Math.abs(amp) * 4 + 1e-9;
        for (let i = 0; i < cnt; i++) {
          if (Math.abs(out[i]) > lim) continue;
          out[i] -= amp * dispValue(fn, X[i], Y[i], Z[i], freq, axis[0], axis[1], axis[2], seed);
        }
        return;
      }
    }
  }
}
