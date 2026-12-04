/**
 * Scalar (single point) evaluation of compiled SDF trees with bounding-box culling.
 * Used on the main thread (collision, region lookup, micro-detail placement) and by CPU tools.
 */
import type { CNode, CPrim, V3 } from './types';
import { isCPrim } from './types';
import { primDist, dispValue } from './prims';
import { lowerBound, atLeast } from './bounds';

/*
 * Bounding-box culling is exact (results are identical to evaluating every node, see
 * tests/sdf-cull.test.ts): a union child is skipped only when its static lower bound (sdf/bounds.ts)
 * proves smin(best, child, k) === best; a subtracted tree (all lumens) only when atLeast() proves it
 * cannot cut into a; hard unions are visited nearest-first (min is order-independent). Displacement
 * is applied where |d| ≤ 4|amp| — the same rule as the batch evaluators (sdf/evalBatch,
 * meshing/evalDist), so scalar queries, CPU renders and meshes agree.
 */

export function evalD(n: CNode, x: number, y: number, z: number): number {
  if (isCPrim(n)) return primDist(n, x, y, z);
  switch (n.op) {
    case 'union': {
      const k = n.k, ch = n.ch;
      if (k === 0 && ch.length > 2 && ch.length <= MAX_FAN) return hardUnion(ch, x, y, z);
      let best = evalD(ch[0], x, y, z);
      for (let i = 1; i < ch.length; i++) {
        const c = ch[i];
        if (lowerBound(c, x, y, z) - best >= k) continue;
        const d = evalD(c, x, y, z);
        if (k > 0) best = smin(best, d, k);
        else if (d < best) best = d;
      }
      return best;
    }
    case 'inter': {
      const k = n.k, ch = n.ch;
      let best = evalD(ch[0], x, y, z);
      for (let i = 1; i < ch.length; i++) {
        const d = evalD(ch[i], x, y, z);
        if (k > 0) best = smax(best, d, k);
        else if (d > best) best = d;
      }
      return best;
    }
    case 'sub': {
      const a = evalD(n.a, x, y, z);
      const b0 = n.b;
      // smax(a, −b, k) === a whenever b ≥ k − a
      if (atLeast(b0, x, y, z, n.k - a)) return a;
      const b = -evalD(b0, x, y, z);
      return n.k > 0 ? smax(a, b, n.k) : Math.max(a, b);
    }
    case 'shell': return Math.abs(evalD(n.ch, x, y, z)) - n.t;
    case 'offset': return evalD(n.ch, x, y, z) - n.r;
    case 'neg': return -evalD(n.ch, x, y, z);
    case 'disp': {
      const d = evalD(n.ch, x, y, z);
      // far from the surface the displacement is irrelevant (same cut-off as the batch evaluators)
      if (Math.abs(d) > Math.abs(n.amp) * 4 + 1e-9) return d;
      return d - n.amp * dispValue(n.fn, x, y, z, n.freq, n.axis[0], n.axis[1], n.axis[2], n.seed);
    }
  }
}

/*
 * Hard unions (min is exactly order-independent): visit children nearest-first by their lower bound
 * and stop as soon as the next bound cannot beat the running minimum (branch and bound). Smooth
 * unions must keep the authored order (a chain of smooth mins is not associative).
 */
const MAX_FAN = 16;
const lbPool: Float64Array[] = [];
let lbTop = 0;

function hardUnion(ch: CNode[], x: number, y: number, z: number): number {
  const n = ch.length;
  const lb = lbPool[lbTop] ?? (lbPool[lbTop] = new Float64Array(MAX_FAN));
  lbTop++;
  for (let i = 0; i < n; i++) lb[i] = lowerBound(ch[i], x, y, z);
  let best = Infinity;
  for (;;) {
    let j = -1, m = Infinity;
    for (let i = 0; i < n; i++) if (lb[i] < m) { m = lb[i]; j = i; }
    if (j < 0 || m >= best) break;
    lb[j] = Infinity;
    const d = evalD(ch[j], x, y, z);
    if (d < best) best = d;
  }
  lbTop--;
  return best;
}

/**
 * evalD(n) where it is below `cap` — bit-identical — and otherwise SOME value ≥ cap (a lower bound,
 * a partial result): the caller only learns that the value is not below cap. Branch and bound for
 * the nearest of several trees (AnatomyRuntime.free / region: the best value so far is the cap of
 * the next tree): nodes whose static lower bound reaches the cap are not evaluated, hard unions
 * evaluate their children against the running minimum, a subtraction (or an intersection) whose
 * minuend (a child) is not below the cap is not below it either (smax ≥ max), so the lumens are not
 * evaluated for a layer that is farther than the cap anyway. Smooth unions, offsets etc. evaluate
 * exactly (evalD). The ≥-cap results may exceed the true value by rounding (an ulp of smax), so a
 * caller comparing them with a value v passes cap = v + a small slack (see BELOW_SLACK) — as the
 * hard unions here do with their running minimum.
 */
export function evalBelow(n: CNode, x: number, y: number, z: number, cap: number): number {
  if (!(cap < Infinity)) return evalD(n, x, y, z);
  const lb = lowerBound(n, x, y, z);
  if (lb >= cap) return lb;
  if (isCPrim(n)) return primDist(n, x, y, z);
  switch (n.op) {
    case 'union': {
      const k = n.k, ch = n.ch;
      if (k > 0) return evalD(n, x, y, z);
      if (ch.length <= MAX_FAN) return hardUnionBelow(ch, x, y, z, cap);
      // min over the children: each against the running minimum (exact below it; + slack: a child
      // reported "not below" must be provably ≥ best, see BELOW_SLACK)
      let best = cap;
      for (let i = 0; i < ch.length; i++) {
        const c = ch[i];
        if (lowerBound(c, x, y, z) >= best) continue;
        const d = evalBelow(c, x, y, z, best + BELOW_SLACK);
        if (d < best) best = d;
      }
      return best;
    }
    case 'inter': {
      // smax / max ≥ every child: one child not below the cap settles it; otherwise all are exact
      const k = n.k, ch = n.ch;
      let best = evalBelow(ch[0], x, y, z, cap);
      if (best >= cap) return best;
      for (let i = 1; i < ch.length; i++) {
        const d = evalBelow(ch[i], x, y, z, cap);
        if (d >= cap) return d;
        if (k > 0) best = smax(best, d, k);
        else if (d > best) best = d;
      }
      return best;
    }
    case 'sub': {
      const a = evalBelow(n.a, x, y, z, cap);
      if (a >= cap) return a; // smax(a, −b, k) ≥ a
      const b0 = n.b;
      if (atLeast(b0, x, y, z, n.k - a)) return a;
      const b = -evalD(b0, x, y, z);
      return n.k > 0 ? smax(a, b, n.k) : Math.max(a, b);
    }
    default: return evalD(n, x, y, z);
  }
}

/**
 * Slack for evalBelow caps (m): a result reported as "not below cap" may exceed the true value by a
 * few ulps (smax(a, −b) rounds to within an ulp of a), so min-queries pass cap = best + BELOW_SLACK —
 * the values below `best` are then exact, and the rest provably ≥ best.
 */
export const BELOW_SLACK = 1e-9;

/** hardUnion() starting from cap: exact when the minimum is below cap, otherwise cap. */
function hardUnionBelow(ch: CNode[], x: number, y: number, z: number, cap: number): number {
  const n = ch.length;
  const lb = lbPool[lbTop] ?? (lbPool[lbTop] = new Float64Array(MAX_FAN));
  lbTop++;
  for (let i = 0; i < n; i++) lb[i] = lowerBound(ch[i], x, y, z);
  let best = cap;
  for (;;) {
    let j = -1, m = Infinity;
    for (let i = 0; i < n; i++) if (lb[i] < m) { m = lb[i]; j = i; }
    if (j < 0 || m >= best) break;
    lb[j] = Infinity;
    const d = evalBelow(ch[j], x, y, z, best + BELOW_SLACK);
    if (d < best) best = d;
  }
  lbTop--;
  return best;
}

export function smin(a: number, b: number, k: number): number {
  let h = 0.5 + (0.5 * (b - a)) / k;
  h = h < 0 ? 0 : h > 1 ? 1 : h;
  return b + (a - b) * h - k * h * (1 - h);
}
export function smax(a: number, b: number, k: number): number {
  let h = 0.5 - (0.5 * (b - a)) / k;
  h = h < 0 ? 0 : h > 1 ? 1 : h;
  return b + (a - b) * h + k * h * (1 - h);
}

/** Result of an info query: distance + dominant tissue id + dominant label id. */
export interface Info { d: number; tid: number; lid: number }

// Scratch Info records for evalInfo's recursion (one per nesting level, reused: no per-call garbage).
const infoStack: Info[] = [];
let infoTop = 0;
function scratch(): Info {
  let s = infoStack[infoTop];
  if (!s) infoStack[infoTop] = s = { d: 0, tid: 0, lid: 0 };
  infoTop++;
  return s;
}
function release(): void { infoTop--; }

/**
 * Distance + dominant tissue/label. With `keepInside`, a subtraction whose result is inside the
 * solid keeps the minuend's tissue/label even where the subtracted part is nearer — use it for
 * REGION names ("which cavity am I in"), not for surface materials.
 */
export function evalInfo(
  n: CNode, x: number, y: number, z: number, out: Info = { d: 0, tid: 0, lid: 0 }, keepInside = false,
): Info {
  if (isCPrim(n)) {
    out.d = primDist(n, x, y, z);
    out.tid = (n as CPrim).tid;
    out.lid = (n as CPrim).lid;
    return out;
  }
  switch (n.op) {
    case 'union': {
      const k = n.k, ch = n.ch;
      evalInfo(ch[0], x, y, z, out, keepInside);
      if (ch.length === 1) return out;
      let best = out.d, tid = out.tid, lid = out.lid;
      const tmp = scratch();
      for (let i = 1; i < ch.length; i++) {
        const c = ch[i];
        if (lowerBound(c, x, y, z) - best >= k) continue;
        evalInfo(c, x, y, z, tmp, keepInside);
        if (tmp.d < best) { tid = tmp.tid; lid = tmp.lid; }
        best = k > 0 ? smin(best, tmp.d, k) : Math.min(best, tmp.d);
      }
      release();
      out.d = best; out.tid = tid; out.lid = lid;
      return out;
    }
    case 'inter': {
      const k = n.k, ch = n.ch;
      evalInfo(ch[0], x, y, z, out, keepInside);
      if (ch.length === 1) return out;
      let best = out.d, tid = out.tid, lid = out.lid;
      const tmp = scratch();
      for (let i = 1; i < ch.length; i++) {
        evalInfo(ch[i], x, y, z, tmp, keepInside);
        if (tmp.d > best) { tid = tmp.tid; lid = tmp.lid; }
        best = k > 0 ? smax(best, tmp.d, k) : Math.max(best, tmp.d);
      }
      release();
      out.d = best; out.tid = tid; out.lid = lid;
      return out;
    }
    case 'sub': {
      evalInfo(n.a, x, y, z, out, keepInside);
      const b0 = n.b;
      if (atLeast(b0, x, y, z, n.k - out.d)) return out;
      const a = out.d, ta = out.tid, la = out.lid;
      const tmp = evalInfo(b0, x, y, z, scratch(), keepInside);
      const b = -tmp.d;
      const d = n.k > 0 ? smax(a, b, n.k) : Math.max(a, b);
      if (b > a && !(keepInside && d < 0)) { out.tid = tmp.tid; out.lid = tmp.lid; } else { out.tid = ta; out.lid = la; }
      release();
      out.d = d;
      return out;
    }
    case 'shell': evalInfo(n.ch, x, y, z, out, keepInside); out.d = Math.abs(out.d) - n.t; return out;
    case 'offset': evalInfo(n.ch, x, y, z, out, keepInside); out.d -= n.r; return out;
    case 'neg': evalInfo(n.ch, x, y, z, out, keepInside); out.d = -out.d; return out;
    case 'disp': {
      evalInfo(n.ch, x, y, z, out, keepInside);
      if (Math.abs(out.d) > Math.abs(n.amp) * 4 + 1e-9) return out;
      out.d -= n.amp * dispValue(n.fn, x, y, z, n.freq, n.axis[0], n.axis[1], n.axis[2], n.seed);
      return out;
    }
  }
}

/** Gradient (unnormalised direction of increasing distance) via tetrahedral differences. */
export function gradient(n: CNode, x: number, y: number, z: number, eps = 1e-4): V3 {
  const a = evalD(n, x + eps, y - eps, z - eps);
  const b = evalD(n, x - eps, y - eps, z + eps);
  const c = evalD(n, x - eps, y + eps, z - eps);
  const d = evalD(n, x + eps, y + eps, z + eps);
  const gx = a - b - c + d, gy = -a - b + c + d, gz = -a + b - c + d;
  const l = Math.hypot(gx, gy, gz) || 1;
  return [gx / l, gy / l, gz / l];
}

/** Sphere-trace a ray; returns hit distance t or -1. */
export function raymarch(
  n: CNode, o: V3, dir: V3, tMax: number, eps: number, maxSteps = 256,
): number {
  let t = 0;
  for (let i = 0; i < maxSteps && t < tMax; i++) {
    const d = evalD(n, o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t);
    if (d < eps * Math.max(1, t * 0.002 / eps)) return t;
    t += Math.max(d * 0.9, eps * 0.5);
  }
  return -1;
}
