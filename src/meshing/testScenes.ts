/**
 * Synthetic SDF scenes for mesher tests and benchmarks (not used by the app).
 */
import * as S from '../sdf/build';
import type { CNode, SdfNode, V3 } from '../sdf/types';
import { countLeaves } from '../sdf/compile';

export function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

/**
 * ~200-leaf torso-like scene assembled like a registry layer:
 * (skin shell ∪ organs ∪ vessels ∪ ribs ∪ airway walls) − airway lumens.
 */
export function benchScene(C: (n: SdfNode) => CNode): { root: CNode; leaves: number } {
  const r = rng(42);
  const R = (a: number, b: number) => a + (b - a) * r();
  const hull = S.smooth(0.03,
    S.ellipsoid([0, 1.28, 0], [0.17, 0.2, 0.12]),
    S.ellipsoid([0, 1.0, 0], [0.15, 0.15, 0.1]),
    S.capsule([0.16, 1.4, 0], [0.3, 1.05, 0.02], 0.045),
    S.capsule([-0.16, 1.4, 0], [-0.3, 1.05, 0.02], 0.045),
    S.ellipsoid([0, 1.6, 0.01], [0.08, 0.1, 0.1]),
  );
  const airways: SdfNode[] = [];
  const branch = (p: V3, dir: V3, len: number, rad: number, gen: number) => {
    const pts: V3[] = [];
    for (let i = 0; i < 4; i++) {
      const t = (i / 3) * len;
      pts.push([p[0] + dir[0] * t + R(-1, 1) * 0.002 * i, p[1] + dir[1] * t, p[2] + dir[2] * t + R(-1, 1) * 0.002 * i]);
    }
    airways.push(S.tube(pts, [rad, rad * 0.97, rad * 0.94, rad * 0.9], { t: 'a' }));
    if (gen >= 4) return;
    const end = pts[3];
    for (const s of [-1, 1]) {
      const a = s * R(0.35, 0.6);
      const d: V3 = [dir[0] * Math.cos(a) - dir[1] * Math.sin(a), dir[0] * Math.sin(a) + dir[1] * Math.cos(a), dir[2] + R(-0.2, 0.2)];
      const l = Math.hypot(d[0], d[1], d[2]);
      branch(end, [d[0] / l, d[1] / l, d[2] / l], len * 0.8, rad * 0.72, gen + 1);
    }
  };
  branch([0, 1.5, 0.02], [0, -1, 0], 0.11, 0.009, 0);
  const lumens = S.union(...airways);
  const organs: SdfNode[] = [];
  for (let i = 0; i < 40; i++)
    organs.push(S.ellipsoid([R(-0.12, 0.12), R(0.9, 1.4), R(-0.07, 0.07)], [R(0.01, 0.04), R(0.01, 0.04), R(0.01, 0.03)], { t: 'b' }));
  const vessels: SdfNode[] = [];
  for (let i = 0; i < 50; i++) {
    const a: V3 = [R(-0.13, 0.13), R(0.9, 1.45), R(-0.08, 0.08)];
    vessels.push(S.cone(a, [a[0] + R(-0.05, 0.05), a[1] + R(-0.08, 0.08), a[2] + R(-0.03, 0.03)], R(0.003, 0.008), R(0.002, 0.005)));
  }
  const ribs: SdfNode[] = [];
  for (let i = 0; i < 15; i++)
    for (const s of [-1, 1]) {
      const y = 1.12 + i * 0.018;
      ribs.push(S.capsule([s * 0.02, y, -0.1], [s * 0.15, y - 0.04, 0.02], 0.005, { t: 'a' }));
    }
  const skin = S.subtract(hull, S.offset(hull, -0.004));
  const solids = S.union(skin, S.smooth(0.004, ...organs), ...vessels, ...ribs, S.tag(S.offset(lumens, 0.0015), 'b'));
  const root = C(S.subtract(solids, lumens));
  const leaves = countLeaves(root);
  return { root, leaves };
}
