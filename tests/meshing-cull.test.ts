import { describe, it, expect } from 'vitest';
import * as S from '../src/sdf/build';
import { compile, countLeaves } from '../src/sdf/compile';
import { frameY, euler } from '../src/sdf/math';
import { prune } from '../src/sdf/prune';
import type { Box, CNode, SdfNode, V3 } from '../src/sdf/types';
import { isCPrim } from '../src/sdf/types';
import { cull, EMPTY, FULL, type Pruned, type XSub } from '../src/meshing/cull';
import { DistEvaluator } from '../src/meshing/evalDist';
import { thickenTree, classifySub, SKELETON_LUMEN_INSET } from '../src/meshing/thicken';
import { rng } from '../src/meshing/testScenes';
import { registerRestMap, getRestMap, withWarpStretch } from '../src/sdf/restMap';

const resolver = { tissue: () => 0, label: () => 0 };
const C = (n: SdfNode): CNode => compile(n, resolver);

/** A scene exercising every operator and primitive kind, with nested smooth blends. */
function zoo(): SdfNode {
  const r = rng(3);
  const R = (a: number, b: number) => a + (b - a) * r();
  const blobs: SdfNode[] = [];
  for (let i = 0; i < 40; i++) {
    const c: V3 = [R(-0.2, 0.2), R(-0.2, 0.2), R(-0.2, 0.2)];
    switch (i % 8) {
      case 0: blobs.push(S.ellipsoid(c, [R(0.005, 0.06), R(0.005, 0.03), R(0.01, 0.05)], { m: euler(R(0, 3), R(0, 3), R(0, 3)) })); break;
      case 1: blobs.push(S.capsule(c, [c[0] + R(-0.1, 0.1), c[1] + R(-0.1, 0.1), c[2]], R(0.003, 0.02))); break;
      case 2: blobs.push(S.cone(c, [c[0], c[1] + R(0.02, 0.1), c[2] + R(-0.05, 0.05)], R(0.005, 0.03), R(0.002, 0.02))); break;
      case 3: blobs.push(S.box(c, [R(0.005, 0.04), R(0.005, 0.04), R(0.005, 0.04)], { m: euler(R(0, 3), 0, R(0, 3)), round: 0.003 })); break;
      case 4: blobs.push(S.torus(c, R(0.02, 0.05), R(0.003, 0.01), { axis: [0, 1, 0] })); break;
      case 5: blobs.push(S.arc(c, R(0.02, 0.05), R(0.003, 0.01), R(0.5, 2.5), { m: frameY([R(-1, 1), 1, R(-1, 1)]) })); break;
      case 6: blobs.push(S.cylinder(c, [c[0] + R(-0.05, 0.05), c[1] + 0.05, c[2]], R(0.005, 0.02), { round: 0.002 })); break;
      case 7: blobs.push(S.tube([c, [c[0] + 0.03, c[1] + 0.02, c[2]], [c[0] + 0.06, c[1] + 0.01, c[2] + 0.03], [c[0] + 0.1, c[1], c[2] + 0.02]],
        [0.01, 0.012, 0.008, 0.006], { ringAmp: i % 16 === 7 ? -0.15 : 0.1, ringPeriod: 0.006 })); break;
    }
  }
  const body = S.smooth(0.02,
    S.smooth(0.012, ...blobs.slice(0, 14)),
    S.union(...blobs.slice(14, 26)),
    S.smooth(0.006, S.disp(S.sphere([0.05, 0, 0], 0.08), 'noise', 0.002, 40), ...blobs.slice(26, 34)),
  );
  const cut = S.smoothInter(0.01, body, S.plane([0, 1, 0], 0.15), S.offset(S.sphere([0, 0, 0], 0.3), 0.01));
  const hollow = S.subtract(cut, S.offset(S.sphere([0.05, 0, 0], 0.08), -0.004));
  const carved = S.subtract(hollow, S.union(...blobs.slice(34, 38)), 0.004);
  return S.union(
    carved,
    S.shell(S.sphere([-0.1, 0.1, 0], 0.04), 0.002),
    S.inter(S.sphere([0.1, -0.1, 0.1], 0.05), S.subtract(S.sphere([0.1, -0.1, 0.1], 0.06), blobs[38])),
    S.inter(S.sphere([-0.12, -0.12, 0.05], 0.05), S.neg(S.disp(S.capsule([-0.2, -0.12, 0.05], [0, -0.1, 0.05], 0.02), 'waves', 0.001, 300, { axis: [1, 0, 0] }))),
    S.offset(blobs[39], 0.003),
  );
}

const de = new DistEvaluator();

/**
 * Culled values must equal the full values wherever |d| < margin (up to the smooth-blend slack of
 * margin pruning, as in sdf/prune) and have the same sign everywhere in the box.
 */
function check(
  root: CNode, boxes: number, seed: number, sizes: [number, number], margins: [number, number], spread = 0.25,
  reduce: (n: CNode, q: Box, margin: number) => Pruned = cull,
) {
  const r = rng(seed);
  const n = 48;
  const X = new Float32Array(n), Y = new Float32Array(n), Z = new Float32Array(n), F = new Float32Array(n), V = new Float32Array(n);
  let bad = 0, compared = 0, reduced = 0;
  for (let t = 0; t < boxes; t++) {
    const h = sizes[0] + (sizes[1] - sizes[0]) * r() ** 2;
    const c = [(r() * 2 - 1) * spread, (r() * 2 - 1) * spread, (r() * 2 - 1) * spread];
    const box: Box = [c[0] - h, c[1] - h, c[2] - h, c[0] + h, c[1] + h, c[2] + h];
    const m = margins[0] + (margins[1] - margins[0]) * r();
    const p: Pruned = reduce(root, box, m);
    for (let i = 0; i < n; i++) { X[i] = box[0] + r() * 2 * h; Y[i] = box[1] + r() * 2 * h; Z[i] = box[2] + r() * 2 * h; }
    de.dist(root, X, Y, Z, n, F);
    if (p !== EMPTY && p !== FULL) {
      de.dist(p, X, Y, Z, n, V);
      if (countLeavesX(p) < countLeavesX(root)) reduced++;
    }
    for (let i = 0; i < n; i++) {
      const f = F[i];
      const v = p === EMPTY ? Infinity : p === FULL ? -Infinity : V[i];
      if (Math.abs(f) < 1e-7) continue;
      if ((v < 0) !== (f < 0)) bad++;
      if (Math.abs(f) < 0.75 * m) {
        compared++;
        if (Math.abs(v - f) > 1e-6 + 1e-5 * Math.abs(f)) bad++;
      }
    }
  }
  return { bad, compared, reduced };
}

function countLeavesX(n: CNode): number {
  if (isCPrim(n)) return 1;
  const o = n as Exclude<CNode, { k: string }>;
  switch (o.op) {
    case 'union': case 'inter': return o.ch.reduce((a, c) => a + countLeavesX(c), 0);
    case 'sub': {
      const x = o as XSub;
      return countLeavesX(o.a) + (x.bFull ? 0 : countLeavesX(o.b)) + (x.h ? countLeavesX(x.h) : 0);
    }
    default: return countLeavesX(o.ch);
  }
}

describe('cull: interval culling of SDF trees', () => {
  const scene = zoo();
  const root = C(scene);

  it('preserves values within the margin and signs everywhere (all operators and primitives)', () => {
    const { bad, compared, reduced } = check(root, 1500, 1, [0.002, 0.12], [0.001, 0.02]);
    expect(bad).toBe(0);
    expect(compared).toBeGreaterThan(3000);
    expect(reduced).toBeGreaterThan(500);
  });

  it('keeps no more leaves than sdf/prune and far fewer inside nested smooth blends', () => {
    const r = rng(9);
    let lc = 0, lp = 0;
    for (let t = 0; t < 400; t++) {
      const h = 0.003 + 0.02 * r();
      const c = [r() * 0.4 - 0.2, r() * 0.4 - 0.2, r() * 0.4 - 0.2];
      const box: Box = [c[0] - h, c[1] - h, c[2] - h, c[0] + h, c[1] + h, c[2] + h];
      const a = cull(root, box, h * 0.5), b = prune(root, box, h * 0.5);
      lc += a === EMPTY || a === FULL ? 0 : countLeavesX(a);
      lp += b === EMPTY || b === FULL ? 0 : countLeaves(b);
    }
    expect(lc).toBeLessThan(lp * 0.8);
  });

  it('thickened trees (T, opening field h, bFull) cull exactly as well', () => {
    // layer-like root: (solids) − lumens, the lumens leaving through the hull
    const hull = C(S.ellipsoid([0, 0, 0], [0.2, 0.18, 0.15]));
    const lumens = S.union(
      S.tube([[-0.1, -0.1, -0.1], [0.1, -0.05, -0.1]], 0.04),
      S.tube([[0, 0, 0], [0.05, 0.05, 0.05], [0.1, 0.1, 0.25]], 0.012),
      S.tube([[-0.15, 0, 0], [-0.05, 0.02, 0], [0.05, 0, 0.02]], [0.006, 0.01, 0.004]),
    );
    const layer = C(S.subtract(S.union(scene, S.offset(lumens, 0.002)), lumens));
    for (const T of [0.003, 0.012, 0.03]) {
      // (the middle case as a layer under the skin: outward growth stops 4 mm below the hull)
      const thick = thickenTree(layer, T, hull, T === 0.012 ? 0.004 : 0);
      expect(thick).not.toBe(root);
      expect((thick as XSub).T).toBe(T);
      expect((thick as XSub).h).toBe(hull);
      const { bad, compared } = check(thick, 600, 2 + T * 1000, [0.002, 0.1], [0.002, 0.02]);
      expect(bad).toBe(0);
      expect(compared).toBeGreaterThan(1000);
    }
  });

  it('thickened root subtraction lids no lumen where a crosses it: growth stops T from the cavity wall', () => {
    // a bone block whose +z face (z = 0) cuts across a 6 mm airway: there is no wall at that face, the
    // lumen runs on through it. The cavity used to keep a T-thick membrane under a's surface (X = a + T):
    // a flat slab across the airway at coarse levels.
    const bone = S.box([0, 0, -0.02], [0.0065, 0.0065, 0.02]);
    const airway = S.cylinder([0, 0, -0.06], [0, 0, 0.06], 0.006);
    const layer = C(S.subtract(bone, airway));
    const hull = C(S.sphere([0, 0, 0], 0.5));
    const T = 0.002;
    for (const h of [null, hull]) {
      const thick = thickenTree(layer, T, h, 0);
      const v = (p: V3) => { const X = new Float32Array([p[0]]), Y = new Float32Array([p[1]]), Z = new Float32Array([p[2]]), D = new Float32Array(1); de.dist(thick, X, Y, Z, 1, D); return D[0]; };
      // on the axis just under the face: deep in the lumen, open (it was −0.5 mm: solid)
      expect(v([0, 0, -0.0005])).toBeGreaterThan(0.003);
      // the thin side wall (0.5 mm between the 6 mm airway and the 6.5 mm half-width) still grows to T
      expect(v([0.0052, 0, -0.01])).toBeLessThan(0);
      expect(v([0.0040, 0, -0.01])).toBeGreaterThan(0);
      // the pruned trees agree with the full one
      const { bad, compared } = check(thick, 300, 91, [0.001, 0.008], [0.0005, 0.003], 0.012);
      expect(bad).toBe(0);
      expect(compared).toBeGreaterThan(500);
    }
  });

  it('skeleton lumen inset: a hole through a thin bone plate narrows by T − g only, under the 2 mm mucosa', () => {
    // the bony choana: a 1.5 mm plate with a 10 mm hole. Thickened by the full T the hole narrowed by T all
    // round, 2 mm proud of the airway mucosa (body layer, thickened by T − 2 mm): a pale bony frame inside
    // the choana at coarse levels, gone at the fine ones
    const plate = S.box([0, 0, 0], [0.02, 0.02, 0.00075]);
    const hole = S.cylinder([0, 0, -0.01], [0, 0, 0.01], 0.005);
    const layer = C(S.subtract(plate, hole));
    const hull = C(S.sphere([0, 0, 0], 0.5));
    const T = 0.004;
    for (const h of [null, hull]) {
      const val = (n: CNode, p: V3) => { const X = new Float32Array([p[0]]), Y = new Float32Array([p[1]]), Z = new Float32Array([p[2]]), D = new Float32Array(1); de.dist(n, X, Y, Z, 1, D); return D[0]; };
      // the full T: solid 2 mm in from the hole's wall (the frame)
      expect(val(thickenTree(layer, T, h, 0), [0.003, 0, 0])).toBeLessThan(0);
      const thick = thickenTree(layer, T, h, 0, SKELETON_LUMEN_INSET);
      // inset: the bone grows T − g = 1.5 mm into the hole, 0.5 mm short of the mucosa's T − 2 mm
      expect(val(thick, [0.004, 0, 0])).toBeLessThan(0);
      expect(val(thick, [0.0034, 0, 0])).toBeGreaterThan(0);
      expect(val(thick, [0.003, 0, 0])).toBeGreaterThan(0);
      // the plate itself stays
      expect(val(thick, [0.008, 0, 0])).toBeLessThan(0);
      const { bad, compared } = check(thick, 300, 92, [0.001, 0.008], [0.0005, 0.003], 0.012);
      expect(bad).toBe(0);
      expect(compared).toBeGreaterThan(500);
    }
  });

  it('classifies subtractions: closed hollowing / partly open hollowing / carving', () => {
    const ball = S.sphere([0, 0, 0], 0.012);
    const closed = C(S.subtract(ball, S.offset(ball, -0.001)));
    const open = C(S.subtract(ball, S.union(S.sphere([0, 0, 0], 0.011), S.cylinder([0, 0, 0.008], [0, 0, 0.02], 0.004))));
    const carve = C(S.subtract(ball, S.capsule([-0.02, 0, 0.012], [0.02, 0, 0.012], 0.004)));
    const kind = (n: CNode) => classifySub(n as Extract<CNode, { op: 'sub' }>);
    expect(kind(closed)).toBe('closed');
    expect(kind(open)).toBe('open');
    expect(kind(carve)).toBe('carve');
  });

  it('thin carvings buried in bulk (grooves, a cistern open at one side) are carvings; hollowings stay hollowings', () => {
    const kind = (n: CNode) => classifySub(n as Extract<CNode, { op: 'sub' }>);
    const block = S.ellipsoid([0, 0, 0], [0.06, 0.05, 0.07]);
    // sulcus-like grooves: thin channels cut into the surface, their surface almost all inside the bulk
    const grooves = S.union(
      S.capsule([-0.03, 0.045, -0.04], [0.03, 0.047, 0.03], 0.0012),
      S.capsule([0.055, -0.02, -0.03], [0.056, 0.02, 0.03], 0.0012),
      S.capsule([-0.05, 0.02, 0.04], [-0.02, 0.035, 0.05], 0.0012),
    );
    expect(kind(C(S.subtract(block, grooves, 0.001)))).toBe('carve');
    // a cistern: a cavity under the surface that opens at one side (≈ 15 % of its surface outside)
    expect(kind(C(S.subtract(block, S.ellipsoid([0, -0.045, 0.01], [0.0125, 0.0105, 0.0125]), 0.001)))).toBe('carve');
    // a shallow wide depression (an axilla): carved, not a closed hollowing
    expect(kind(C(S.subtract(block, S.ellipsoid([0.07, 0, 0], [0.025, 0.03, 0.03]), 0.004)))).toBe('carve');
    // hollowings stay: a concentric shell (no offset node), a shell with a small window, a lumen pipe
    expect(kind(C(S.subtract(block, S.ellipsoid([0, 0, 0], [0.058, 0.048, 0.068]))))).toBe('closed');
    expect(kind(C(S.subtract(block, S.union(S.ellipsoid([0, 0, 0], [0.058, 0.048, 0.068]), S.cylinder([0, 0, 0.05], [0, 0, 0.09], 0.006)))))).toBe('open');
    const tube = S.capsule([0, -0.05, 0], [0, 0.05, 0], 0.008);
    expect(kind(C(S.subtract(tube, S.capsule([0, -0.049, 0], [0, 0.049, 0], 0.0065))))).toBe('closed');
    // a void just under the surface (its cap faces out of a) and one buried deeper: hollowings
    expect(kind(C(S.subtract(block, S.ellipsoid([0, -0.038, 0.01], [0.0125, 0.0105, 0.0125]), 0.001)))).toBe('closed');
    expect(kind(C(S.subtract(block, S.ellipsoid([0, -0.034, 0.01], [0.0125, 0.0105, 0.0125]), 0.001)))).toBe('closed');
  });

  it('open hollowings grow outwards (clipped by the hull), cull exactly, keep the cavity and opening', () => {
    // an eye-like 1 mm shell with a front opening, its front at the hull surface
    const eye = S.subtract(S.sphere([0, 0, 0], 0.012), S.union(S.sphere([0, 0, 0], 0.011), S.cylinder([0, 0, 0.008], [0, 0, 0.02], 0.004)));
    const hullS = S.subtract(S.ellipsoid([0, 0, -0.05], [0.08, 0.08, 0.0615]), S.capsule([-0.01, 0, 0.012], [0.01, 0, 0.012], 0.006));
    const hull = C(hullS);
    const layer = C(S.subtract(S.union(eye, S.box([0, -0.03, -0.04], [0.02, 0.005, 0.02])), S.capsule([0, -0.06, -0.04], [0, 0.06, -0.04], 0.003)));
    const T = 0.003;
    const thick = thickenTree(layer, T, hull, 0.001);
    let outs = 0;
    const walk = (n: CNode): void => {
      if (isCPrim(n)) return;
      const o = n as XSub & { ch?: CNode | CNode[] };
      if (o.op === 'sub') { if (o.out) { outs++; expect(o.h).toBe(hull); } walk(o.a); walk(o.b); return; }
      const ch = (n as { ch: CNode | CNode[] }).ch;
      for (const c of Array.isArray(ch) ? ch : [ch]) walk(c);
    };
    walk(thick);
    expect(outs).toBe(1);
    const { bad, compared } = check(thick, 800, 77, [0.001, 0.015], [0.0005, 0.006], 0.03);
    expect(bad).toBe(0);
    expect(compared).toBeGreaterThan(1000);
    const v = (p: V3) => { const X = new Float32Array([p[0]]), Y = new Float32Array([p[1]]), Z = new Float32Array([p[2]]), D = new Float32Array(1); de.dist(thick, X, Y, Z, 1, D); return D[0]; };
    // the wall is ≥ T thick behind the hull surface (grown outwards from r = 12 mm)
    expect(v([0, 0.0125, -0.003])).toBeLessThan(0);
    expect(v([0, 0.0135, -0.003])).toBeLessThan(0);
    // the cavity and the front opening stay exact, nothing grows outside the hull
    expect(v([0, 0, 0])).toBeGreaterThan(0.005);
    expect(v([0, 0, 0.0115])).toBeGreaterThan(0);
    expect(v([0.0085, 0, 0.0095])).toBeGreaterThan(0);
  });

  it('n-ary smooth unions with large blend radii: a far early child stays exact through the chain', () => {
    // A smooth union folds its children one at a time; a child dropped (or culled) at margin M + k
    // changes the running value only above M, but later children blending with that value carry
    // the change down (regression: 0.1–0.4 mm stair seams on the cheek and the upper eyelid, where
    // the head's unions blend with k ≈ 2 cm).
    const r = rng(21);
    const R = (a: number, b: number) => a + (b - a) * r();
    const chains: SdfNode[] = [];
    for (let t = 0; t < 24; t++) {
      const k = R(0.01, 0.025);
      const kids: SdfNode[] = [];
      // a chain of blobs along x, spaced about one blend radius apart, in fold order far → near
      for (let i = 0; i < 6; i++) {
        const x = (5 - i) * R(0.6, 1.1) * k;
        kids.push(i % 2
          ? S.sphere([x, R(-0.004, 0.004), R(-0.004, 0.004)], R(0.004, 0.012))
          : S.ellipsoid([x, R(-0.004, 0.004), R(-0.004, 0.004)], [R(0.004, 0.012), R(0.004, 0.012), R(0.004, 0.012)]));
      }
      chains.push(S.smooth(k, ...kids));
    }
    let bad = 0, compared = 0;
    for (const n of chains) {
      const root = C(n);
      const res = check(root, 60, 5 + compared, [0.001, 0.006], [0.0003, 0.002], 0.03);
      bad += res.bad;
      compared += res.compared;
    }
    expect(compared).toBeGreaterThan(2000);
    expect(bad).toBe(0);
    // sdf/prune uses the same positional margins (static bounds instead of intervals)
    let pbad = 0, pcompared = 0;
    for (const n of chains) {
      const res = check(C(n), 60, 5 + pcompared, [0.001, 0.006], [0.0003, 0.002], 0.03, prune);
      pbad += res.bad;
      pcompared += res.compared;
    }
    expect(pcompared).toBeGreaterThan(2000);
    expect(pbad).toBe(0);
  });

  it('n-ary smooth intersections: a far early child stays exact through the chain (cull and prune)', () => {
    // The mirror image: v_i = smax(v_{i−1}, c_i) carries a change UP by k per later child that may
    // blend; big blobs whose surfaces pass about one blend radius apart, in fold order far → near.
    // (The uniform M + k rule of iteration 3 was off by up to 0.2 mm here.)
    const r = rng(31);
    const R = (a: number, b: number) => a + (b - a) * r();
    const chains: SdfNode[] = [];
    for (let t = 0; t < 24; t++) {
      const k = R(0.01, 0.025);
      const kids: SdfNode[] = [];
      for (let i = 0; i < 6; i++) {
        const x = (5 - i) * R(0.6, 1.1) * k;
        const rad = R(0.03, 0.05);
        const c: V3 = [x - rad + 0.004, R(-0.004, 0.004), R(-0.004, 0.004)];
        kids.push(i % 2 ? S.sphere(c, rad) : S.ellipsoid(c, [rad, rad * R(0.8, 1.2), rad * R(0.8, 1.2)]));
      }
      chains.push(S.smoothInter(k, ...kids));
    }
    for (const reduce of [cull, prune]) {
      let bad = 0, compared = 0;
      for (const n of chains) {
        const res = check(C(n), 160, 5 + compared, [0.001, 0.006], [0.0003, 0.002], 0.03, reduce);
        bad += res.bad;
        compared += res.compared;
      }
      expect(compared).toBeGreaterThan(1000);
      expect(bad).toBe(0);
    }
  });

  it('EMPTY / FULL are decided from bounds', () => {
    const s = C(S.sphere([0, 0, 0], 0.1));
    expect(cull(s, [0.5, 0.5, 0.5, 0.6, 0.6, 0.6], 0.01)).toBe(EMPTY);
    expect(cull(s, [-0.01, -0.01, -0.01, 0.01, 0.01, 0.01], 0.01)).toBe(FULL);
    expect(cull(s, [0.09, -0.01, -0.01, 0.11, 0.01, 0.01], 0.01)).toBe(s);
  });
});

describe('thickened roots over warps (XSub.rs: the stretch mode)', () => {
  // a strong shear 30 cm away sets the map's global factor σ = 1 / L; around the wall M is the identity, so the
  // certified values there are σ × the distance — the scan's body layer, whose root subtraction lies above its warps
  registerRestMap({
    id: 'test-thick-shear', type: 'synthetic',
    params: { c: [0.3, 0, 0], r0: 0.01, r1: 0.05, t: [0, 0, 0], axis: [1, 0, 0], angle: 0, shear: { c: [0.3, 0, 0], r: 0.04, e: [0, 1, 0], d: [0, 0, 1], g: 0.6 }, n: 16 },
  });
  const sigma = 1 / getRestMap('test-thick-shear').L;
  const W = (n: SdfNode) => S.warp(n, 'test-thick-shear');
  const hull = C(S.sphere([0, 0, 0], 0.2));
  // a 2 mm wall around a 10 mm cavity, both under the warp; T between σ·2 mm and 2 mm
  const T = 0.0018;
  const inner = (t: CNode): number => {
    // the cavity's wall along +x: the first solid point from the centre
    const n = 400, X = new Float32Array(n), Y = new Float32Array(n), Z = new Float32Array(n), D = new Float32Array(n);
    for (let i = 0; i < n; i++) X[i] = 0.008 + (i * 0.003) / n;
    de.dist(t, X, Y, Z, n, D);
    for (let i = 0; i < n; i++) if (D[i] < 0) return X[i];
    return NaN;
  };

  it('measures the wall with the stretch-mode values: no growth into a cavity whose wall is thicker than T', () => {
    expect(sigma).toBeLessThan(0.85);
    expect(sigma * 0.002).toBeLessThan(T);
    const layer = C(S.subtract(W(S.sphere([0, 0, 0], 0.012)), W(S.sphere([0, 0, 0], 0.01))));
    const thick = thickenTree(layer, T, hull) as XSub;
    expect(thick.rs).toBeCloseTo(sigma, 12);
    expect(thick.rm).toEqual(['test-thick-shear']);
    expect(inner(thick)).toBeCloseTo(0.01, 4);
    // the certified values alone (2 mm read as σ·2 mm) grew the wall into the cavity: to 12 mm − T / σ
    const cert: XSub = { ...thick };
    delete cert.rs;
    expect(inner(cert)).toBeCloseTo(0.012 - T / sigma, 4);
    // a wall thinner than T still grows (to T, as below a warp)
    const thin = thickenTree(C(S.subtract(W(S.sphere([0, 0, 0], 0.0112)), W(S.sphere([0, 0, 0], 0.01)))), T, hull);
    expect(inner(thin)).toBeCloseTo(0.0112 - T, 4);
  });

  it('culls exactly: the pruned a and b give the same stretch-mode growth (warp intervals widened to the P ones)', () => {
    // a non-warp box in the union with the warped shell: the dominance between them must hold for both modes
    const layer = C(S.subtract(
      S.union(W(S.sphere([0, 0, 0], 0.012)), S.box([0.011, 0, 0], [0.003, 0.004, 0.004])),
      S.union(W(S.sphere([0, 0, 0], 0.01)), W(S.capsule([-0.02, 0, 0], [0.02, 0, 0], 0.002))),
    ));
    const thick = thickenTree(layer, T, hull);
    expect((thick as XSub).rs).toBeCloseTo(sigma, 12);
    const { bad, compared, reduced } = check(thick, 600, 17, [0.001, 0.008], [0.0005, 0.003], 0.015);
    expect(bad).toBe(0);
    expect(compared).toBeGreaterThan(1000);
    expect(reduced).toBeGreaterThan(50);
    // the operands themselves: in the stretch mode the pruned a and b equal the full ones within their margins
    // and keep their signs — the certified intervals alone dropped the box where the warped shell was
    // certified shallower but deeper in P
    const r = rng(23), n = 64;
    const X = new Float32Array(n), Y = new Float32Array(n), Z = new Float32Array(n), F = new Float32Array(n), V = new Float32Array(n);
    let wrong = 0, near = 0;
    for (let t = 0; t < 800; t++) {
      const h = 0.0005 + 0.004 * r();
      const c = [0.006 + 0.008 * r(), (r() * 2 - 1) * 0.004, (r() * 2 - 1) * 0.004];
      const box: Box = [c[0] - h, c[1] - h, c[2] - h, c[0] + h, c[1] + h, c[2] + h];
      const m = 0.0003 + 0.001 * r();
      const p = cull(thick, box, m);
      if (p === EMPTY || p === FULL || (p as XSub).rs === undefined) continue;
      for (let i = 0; i < n; i++) { X[i] = box[0] + r() * 2 * h; Y[i] = box[1] + r() * 2 * h; Z[i] = box[2] + r() * 2 * h; }
      for (const k of ['a', 'b'] as const) {
        withWarpStretch(X, new Map(), () => {
          de.dist((thick as XSub)[k], X, Y, Z, n, F);
          de.dist((p as XSub)[k], X, Y, Z, n, V);
        });
        // (recThickSub keeps b exact T further out only while the hull may clip the growth)
        const mk = k === 'a' || (p as XSub).h ? m + T : m;
        for (let i = 0; i < n; i++) {
          if ((V[i] < 0) !== (F[i] < 0)) wrong++;
          if (Math.abs(F[i]) < mk) { near++; if (Math.abs(V[i] - F[i]) > 1e-7) wrong++; }
        }
      }
    }
    expect(wrong).toBe(0);
    expect(near).toBeGreaterThan(5000);
  });
});
