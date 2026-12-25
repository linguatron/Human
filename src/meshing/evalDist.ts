/**
 * Batch distance evaluator for the mesher: same semantics as sdf/evalBatch BatchEvaluator.dist,
 * plus the thin-wall subtraction of the mesher's thickened trees (see chunkMesher.ts, "Thin walls"):
 *
 *   sub with T:      d = max(A, −B)  (smooth k: smax(A, −B, k)),  B = max(b, X)
 *     without h:     A = a,  X = min(a, b) + T                  — a − (b ∩ inset(a, T)): walls grow
 *                                                                  inwards (into the cavity) to T, and
 *                                                                  never more than T from the cavity's
 *                                                                  wall: where a's surface crosses the
 *                                                                  open lumen (an airway through the face
 *                                                                  of a bone primitive) there is no wall,
 *                                                                  and a + T alone lidded it with a
 *                                                                  T-thick membrane (flat slabs across
 *                                                                  the choanae at coarse levels)
 *     with h (hull): X = min(a + T, b + T − g, −h − T)          — the same, but only deeper than T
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
 *   g (default 0): inward growth stops g short of T (X ≤ b + T − g; also without h: X = min(a, b − g) + T):
 *                  the bones stay under the airway mucosa of the body layer (thicken.ts SKELETON_LUMEN_INSET)
 *   sub with bFull:  b is −∞ over the evaluated region
 *   sub with rs (a root over warps, thicken.ts): where the growth above is active, X = min(X, rs·X̂) and
 *                  G = max(G, rs·Ĝ), X̂ and Ĝ the same terms on a and b in the stretch mode (the warps' P values
 *                  divided by the stretch at the point, restMap.ts withWarpStretch; no h terms, the certified
 *                  X and G have them): the walls measured to first order, not up to 3× short. Stretch-mode
 *                  growth implies the certified one (|certified| ≤ |stretch mode|, the same signs), so the solid
 *                  lies between the certified thickening and a − b, and rs·(stretch mode) is as Lipschitz as
 *                  a certified value: the field keeps its bound
 *
 * Warp nodes (sdf/restMap.ts): as sdf/evalBatch — the child is evaluated at M(x) in double precision
 * (a second evaluator with Float64 scratch) and σ·child is rounded once; the identity map passes through.
 */
import type { CNode } from '../sdf/types';
import { isCPrim } from '../sdf/types';
import { primBatch, Pool, type FArr } from '../sdf/evalBatch';
import { dispValue } from '../sdf/prims';
import { getRestMap, warpMapOf, withWarpStretch } from '../sdf/restMap';
import type { XSub } from './cull';

export class DistEvaluator {
  private readonly pool: Pool;
  /** The double-precision evaluator of warp children (this one if it is that already), on first use. */
  private w64: DistEvaluator | null = null;
  /** f64: scratch in double precision (the evaluator of warp children). */
  constructor(private readonly f64 = false) {
    this.pool = new Pool(f64);
  }

  private wide(): DistEvaluator {
    return this.f64 ? this : (this.w64 ??= new DistEvaluator(true));
  }
  private readonly idxFree: Int32Array[] = [];
  private idxLive = 0;
  /**
   * The child values of the warp nodes evaluated on the points X of a root over warps (XSub.rs), by node:
   * the stretch mode replays them (wrep: on X = those points' subset act) instead of evaluating the
   * children again — only the scaling differs.
   */
  private wrec: { X: FArr; m: Map<object, FArr> } | null = null;
  private wrep: { X: FArr; act: Int32Array; m: Map<object, FArr> } | null = null;
  /** Work counter: primitive evaluations (points × leaves) since construction. */
  primEvals = 0;

  /** Index scratch for the current nesting level (h selections never nest deeper than the tree). */
  private idx(n: number): Int32Array {
    let a = this.idxFree[this.idxLive];
    if (!a || a.length < n) this.idxFree[this.idxLive] = a = new Int32Array(n);
    return a;
  }

  /**
   * The stretch-mode growth of a root over warps (XSub.rs; see the header) at the points act[0..na) whose
   * certified growth terms are XV (X) and GV (G): a and b again in the stretch mode, then B = max(b, min(X, X′))
   * into tmp and A = min(a, max(G, G′)) into out. The caller keeps act alive (idxLive) while this runs.
   */
  private stretchGrowth(
    x: XSub, act: Int32Array, na: number, X: FArr, Y: FArr, Z: FArr, out: FArr, tmp: FArr,
    XV: FArr, GV: FArr, T: number, inset: number, rec: Map<object, FArr> | null,
  ): void {
    const len = out.length, rs = x.rs!;
    const SX = this.pool.get(len), SY = this.pool.get(len), SZ = this.pool.get(len);
    const RA = this.pool.get(len), RB = this.pool.get(len);
    for (let j = 0; j < na; j++) { const i = act[j]; SX[j] = X[i]; SY[j] = Y[i]; SZ[j] = Z[i]; }
    // the stretch of each map at the points (once: the warps of a and b evaluated on SX itself reuse it)
    const E = new Map<string, FArr>();
    for (const id of x.rm ?? []) {
      const m = getRestMap(id), e = this.pool.get(len);
      for (let j = 0; j < na; j++) e[j] = m.stretchSmooth(SX[j], SY[j], SZ[j]);
      E.set(id, e);
    }
    const rep0 = this.wrep;
    this.wrep = rec ? { X: SX, act, m: rec } : null;
    try {
      withWarpStretch(SX, E, () => {
        this.dist(x.a, SX, SY, SZ, na, RA);
        if (x.bFull) RB.fill(-1e30, 0, na);
        else this.dist(x.b, SX, SY, SZ, na, RB);
      });
    } finally {
      this.wrep = rep0;
    }
    for (let j = 0; j < na; j++) {
      const i = act[j], a = out[i], b = tmp[i], ra = RA[j], rb = RB[j], rbg = rb - inset;
      let xv = rs * ((ra < rbg ? ra : rbg) + T);
      if (XV[j] < xv) xv = XV[j];
      if (xv > b) tmp[i] = xv;
      let g = rs * ((ra > rb ? ra : rb) - T);
      if (GV[j] > g) g = GV[j];
      if (g < a) out[i] = g;
    }
    for (const e of E.values()) this.pool.put(e);
    this.pool.put(SX); this.pool.put(SY); this.pool.put(SZ); this.pool.put(RA); this.pool.put(RB);
  }

  dist(n: CNode, X: FArr, Y: FArr, Z: FArr, cnt: number, out: FArr): void {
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
        const x = n as XSub;
        // a root over warps: record its warps' child values for the stretch mode (stretchGrowth)
        const rec0 = this.wrec;
        const rec = x.rs !== undefined ? new Map<object, FArr>() : null;
        if (rec) this.wrec = { X, m: rec };
        this.dist(n.a, X, Y, Z, cnt, out);
        const tmp = this.pool.get(out.length);
        if (x.bFull) tmp.fill(-1e30, 0, cnt);
        else this.dist(n.b, X, Y, Z, cnt, tmp);
        if (rec) this.wrec = rec0;
        const T = x.T ?? 0, inset = x.g ?? 0;
        if (T > 0 && (x.h || x.out)) {
          // h only matters where a lumen is within T of the wall (b < a + T): growth needs
          // b − T < a, and X can only exceed b if b < a + T. Evaluate it for those points only.
          const hc = x.hc ?? 0;
          let th: FArr | null = null;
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
          } else if (x.rs !== undefined && m > 0) {
            // root over warps: the certified terms, then the stretch-mode ones where the growth is active
            const XV = this.pool.get(out.length), GV = this.pool.get(out.length);
            this.idxLive++;
            const act = this.idx(out.length);
            let na = 0;
            for (let j = 0; j < m; j++) {
              const i = sel![j], a = out[i], b = tmp[i], h = th![j];
              const bg = b - inset, xa = (a < bg ? a : bg) + T, xh = -h - T;
              const xv = xa < xh ? xa : xh;
              let g = b - T;
              if (a - T > g) g = a - T;
              if (h + hc > g) g = h + hc;
              if (xh > g) g = xh;
              if (xv > b || g < a) { act[na] = i; XV[na] = xv; GV[na] = g; na++; }
            }
            if (na > 0) {
              this.idxLive++;
              this.stretchGrowth(x, act, na, X, Y, Z, out, tmp, XV, GV, T, inset, rec);
              this.idxLive--;
            }
            this.idxLive--;
            this.pool.put(XV); this.pool.put(GV);
          } else {
            // root: B = max(b, min(a + T, b + T − g, −h − T)); A = min(a, max(b − T, a − T, h + hc, −h − T))
            for (let j = 0; j < m; j++) {
              const i = sel![j], a = out[i], b = tmp[i], h = th![j];
              const bg = b - inset, xa = (a < bg ? a : bg) + T, xh = -h - T;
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
        } else if (T > 0 && x.rs !== undefined) {
          // the same over warps: the stretch mode where the growth is active (G = +∞ without h)
          const XV = this.pool.get(out.length), GV = this.pool.get(out.length);
          const act = this.idx(out.length);
          let na = 0;
          for (let i = 0; i < cnt; i++) {
            const a = out[i], b = tmp[i], bg = b - inset, c = (a < bg ? a : bg) + T;
            if (c > b) { act[na] = i; XV[na] = c; GV[na] = Infinity; na++; }
          }
          if (na > 0) {
            this.idxLive++;
            this.stretchGrowth(x, act, na, X, Y, Z, out, tmp, XV, GV, T, inset, rec);
            this.idxLive--;
          }
          this.pool.put(XV); this.pool.put(GV);
        } else if (T > 0) {
          // X = min(a, b − g) + T: growth stops T − g from the cavity's wall (no lid where a's surface crosses it)
          for (let i = 0; i < cnt; i++) { const a = out[i], b = tmp[i], bg = b - inset, c = (a < bg ? a : bg) + T; if (c > b) tmp[i] = c; }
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
        if (rec) { const wp = this.wide().pool; for (const D of rec.values()) wp.put(D); }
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
          out[i] -= amp * dispValue(fn, X[i], Y[i], Z[i], freq, axis[0], axis[1], axis[2], seed, out[i], amp);
        }
        return;
      }
      case 'warp': {
        const map = warpMapOf(n);
        if (map.identity) { this.dist(n.ch, X, Y, Z, cnt, out); return; }
        const w = this.wide(), len = out.length, p = w.pool;
        const rep = this.wrep, C = rep !== null && rep.X === X ? rep.m.get(n) : undefined;
        if (C !== undefined) {
          // the stretch mode of a root over warps: the child's values recorded at these points
          const D = p.get(len), act = rep!.act;
          for (let i = 0; i < cnt; i++) D[i] = C[act[i]];
          map.scaleBatch(X, Y, Z, cnt, D, out, n.s);
          p.put(D);
          return;
        }
        const PX = p.get(len) as Float64Array, PY = p.get(len) as Float64Array, PZ = p.get(len) as Float64Array, D = p.get(len);
        map.applyBatch(X, Y, Z, cnt, PX, PY, PZ);
        const e0 = w.primEvals;
        w.dist(n.ch, PX, PY, PZ, cnt, D);
        if (w !== this) this.primEvals += w.primEvals - e0;
        // σ·child, or the map's local σ field (restMap.ts scale)
        map.scaleBatch(X, Y, Z, cnt, D, out, n.s);
        p.put(PX); p.put(PY); p.put(PZ);
        const rec = this.wrec;
        if (rec !== null && rec.X === X) {
          const old = rec.m.get(n);
          if (old !== undefined) p.put(old);
          rec.m.set(n, D);
        } else p.put(D);
        return;
      }
    }
  }
}
