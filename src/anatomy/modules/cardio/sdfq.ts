/**
 * Build-time SDF queries on the module's own authoring nodes (used to place structures on
 * surfaces: grooves, coronary vessels, fossa ovalis). Compiles with a dummy resolver.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { add, mul, norm, sub } from '../../../sdf/math';

const RES = { tissue: () => 0, label: () => 0 };

export interface Field {
  d(p: V3): number;
  grad(p: V3): V3;
  /** Project p onto the zero level set (Newton steps along the gradient). */
  project(p: V3, iters?: number): V3;
  /** Find the surface crossing along a ray from `o` (inside) in direction `dir`, up to tMax. */
  rayOut(o: V3, dir: V3, tMax: number, step?: number): number;
  /** Last inside→outside crossing along the ray (outermost surface), or -1. */
  rayLast(o: V3, dir: V3, tMax: number, step?: number): number;
}

export function field(n: SdfNode): Field {
  const c = compile(n, RES);
  const d = (p: V3) => evalD(c, p[0], p[1], p[2]);
  const grad = (p: V3): V3 => {
    const e = 1e-4;
    return norm([
      d([p[0] + e, p[1], p[2]]) - d([p[0] - e, p[1], p[2]]),
      d([p[0], p[1] + e, p[2]]) - d([p[0], p[1] - e, p[2]]),
      d([p[0], p[1], p[2] + e]) - d([p[0], p[1], p[2] - e]),
    ]);
  };
  const project = (p: V3, iters = 6): V3 => {
    let q = p;
    for (let i = 0; i < iters; i++) {
      const dv = d(q);
      if (Math.abs(dv) < 1e-6) break;
      q = sub(q, mul(grad(q), dv));
    }
    return q;
  };
  const rayOut = (o: V3, dir: V3, tMax: number, step = 0.0005): number => {
    const u = norm(dir);
    let prev = d(o);
    for (let t = step; t <= tMax; t += step) {
      const cur = d(add(o, mul(u, t)));
      if (prev < 0 && cur >= 0) {
        // bisection refine
        let a = t - step, b = t;
        for (let k = 0; k < 20; k++) {
          const m = (a + b) / 2;
          if (d(add(o, mul(u, m))) < 0) a = m; else b = m;
        }
        return (a + b) / 2;
      }
      prev = cur;
    }
    return -1;
  };
  const rayLast = (o: V3, dir: V3, tMax: number, step = 0.0006): number => {
    const u = norm(dir);
    let prev = d(o), last = -1;
    for (let t = step; t <= tMax; t += step) {
      const cur = d(add(o, mul(u, t)));
      if (prev < 0 && cur >= 0) last = t;
      prev = cur;
    }
    if (last < 0) return -1;
    let a = last - step, b = last;
    for (let k = 0; k < 20; k++) {
      const m = (a + b) / 2;
      if (d(add(o, mul(u, m))) < 0) a = m; else b = m;
    }
    return (a + b) / 2;
  };
  return { d, grad, project, rayOut, rayLast };
}
