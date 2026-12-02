import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import type { Box, CNode, SdfNode, V3 } from '../src/sdf/types';
import { Cavities, ContactSearch } from '../src/meshing/occlusion';

const C = (n: SdfNode): CNode => compile(n, { tissue: () => 0, label: () => 0 });
const CLAMP: Box = [-1, -1, -1, 1, 1, 1];

/**
 * Body: a 10 cm ball. Lumen A: an L-shaped tube (up the y axis, then along +x) whose horizontal leg
 * leaves the ball (an opening). B: a small chamber at the corner of the L (a portal with A).
 * C: a closed cavity of another component.
 */
function scene() {
  const hull = C(S.sphere([0, 0, 0], 0.1));
  const A = C(S.union(
    S.capsule([0, -0.06, 0], [0, 0.05, 0], 0.006),
    S.capsule([0, 0.05, 0], [0.12, 0.05, 0], 0.006),
  ));
  const B = C(S.sphere([-0.012, 0.05, 0], 0.009));
  const Cc = C(S.sphere([0, -0.05, 0.05], 0.01));
  const cav = new Cavities(hull, [A, B, Cc], [0, 0, 1], CLAMP);
  for (let i = 0; i < 10000 && !cav.prepare(performance.now() + 5); i++);
  return cav;
}

describe('occlusion: cavities seen from the camera', () => {
  const cav = scene();

  it('finds openings and portals by subdivision', () => {
    expect(cav.ready).toBe(true);
    const oa = cav.opening(0)!;
    expect(oa.length).toBeGreaterThan(0);
    // opening points lie in the horizontal leg, outside the ball
    for (const p of oa) {
      expect(Math.hypot(p[0], p[1], p[2])).toBeGreaterThan(0.1);
      expect(Math.abs(p[1] - 0.05)).toBeLessThan(0.007);
    }
    expect(cav.opening(1)).toEqual([]);
    expect(cav.opening(2)).toEqual([]);
    expect(cav.isOpen(0)).toBe(true);
    expect(cav.isOpen(1)).toBe(false);
    const ab = cav.portal(0, 1)!;
    expect(ab.length).toBeGreaterThan(0);
    for (const p of ab) expect(Math.hypot(p[0] + 0.012, p[1] - 0.05, p[2])).toBeLessThan(0.0095);
    expect(cav.portal(0, 2)).toEqual([]);
    // the outside sees into the open component only
    expect(cav.openSystems()).toEqual([0, 1]);
  });

  it('line of sight: the corner chamber is visible from the vertical leg, the opening is not', () => {
    const v = cav.fromLumen([0, -0.05, 0], [0], 0.0004, 0.001);
    expect(v.systems).toEqual([0, 1]);
    expect(v.outside).toBe(false);
    // in the horizontal leg the opening is in sight
    const w = cav.fromLumen([0.06, 0.05, 0], [0], 0.0004, 0.001);
    expect(w.outside).toBe(true);
    // the closed cavity of the other component is never visible from A
    expect(w.systems).not.toContain(2);
    // from inside the chamber: A through the portal, not the opening around the corner
    const b = cav.fromLumen([-0.014, 0.05, 0], [1], 0.0004, 0.001);
    expect(b.systems).toEqual([0, 1]);
    expect(b.outside).toBe(true); // straight along the horizontal leg
    const c = cav.fromLumen([0, -0.05, 0.05], [2], 0.0004, 0.001);
    expect(c).toEqual({ systems: [2], outside: false });
  });

  it('sight test: blocked by a wall, free inside the lumen', () => {
    const field = C(S.union(
      S.capsule([0, -0.06, 0], [0, 0.05, 0], 0.006),
      S.capsule([0, 0.05, 0], [0.12, 0.05, 0], 0.006),
    ));
    const p: V3 = [0, 0.04, 0], q: V3 = [0.05, 0.05, 0], r: V3 = [0, -0.05, 0];
    expect(cav.sight(r, p, 0.0004, field)).toBe(true);
    expect(cav.sight(r, q, 0.0004, field)).toBe(false);
  });

  it('contact search: resumable, undecided beyond its budget', () => {
    const x = C(S.sphere([0.3, 0.2, 0.1], 0.02));
    const s = new ContactSearch(x, [0, 0, 0, 0.5, 0.5, 0.5], CLAMP);
    let slices = 0;
    while (!s.run(performance.now() - 1)) slices++;
    expect(slices).toBeGreaterThan(0);
    expect(s.result!.length).toBeGreaterThan(0);
    for (const p of s.result!) expect(Math.hypot(p[0] - 0.3, p[1] - 0.2, p[2] - 0.1)).toBeLessThan(0.021);
    const none = new ContactSearch(x, [-0.5, -0.5, -0.5, -0.2, -0.2, -0.2], CLAMP);
    none.run();
    expect(none.result).toEqual([]);
  });
});
