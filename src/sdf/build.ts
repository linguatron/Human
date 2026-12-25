/**
 * Builder helpers for authoring SDF anatomy. All functions return plain JSON nodes.
 *
 *   import * as S from '../../sdf/build';
 *   const nose = S.smooth(0.004,
 *     S.ellipsoid([0, 1.60, 0.10], [0.012, 0.022, 0.015], { t: 'skin', l: 'nose' }),
 *     S.capsule([0, 1.64, 0.09], [0, 1.60, 0.115], 0.006));
 */
import type {
  SdfNode, V3, M3, Prim, Sphere, Ellipsoid, Capsule, Cone, BoxPrim, Torus, Arc, Cylinder, Tube, Plane,
  DispNode, UnionNode, FiberSpec, GridPrim, WarpNode,
} from './types';
import { isPrim } from './types';
import { catmullRom, catmullRomRadii, mirrorM3, mirrorXv, frameY, norm, m3orthoError, IDENTITY } from './math';
import { mapDet, mapFiberSpec } from './fiber';
import { getGrid } from './grid';

export interface Tags { t?: string; l?: string }

const tags = (o?: Tags) => {
  const r: Tags = {};
  if (o?.t) r.t = o.t;
  if (o?.l) r.l = o.l;
  return r;
};

// ───────── primitives ─────────
export const sphere = (c: V3, r: number, o?: Tags): Sphere => ({ k: 'sphere', c, r, ...tags(o) });

export const ellipsoid = (c: V3, r: V3, o?: Tags & { m?: M3 }): Ellipsoid =>
  o?.m ? { k: 'ellipsoid', c, r, m: o.m, ...tags(o) } : { k: 'ellipsoid', c, r, ...tags(o) };

export const capsule = (a: V3, b: V3, r: number, o?: Tags): Capsule => ({ k: 'capsule', a, b, r, ...tags(o) });

/** Round cone: radius ra at a → rb at b. */
export const cone = (a: V3, b: V3, ra: number, rb: number, o?: Tags): Cone => ({ k: 'cone', a, b, ra, rb, ...tags(o) });

export const box = (c: V3, h: V3, o?: Tags & { m?: M3; round?: number }): BoxPrim => {
  const n: BoxPrim = { k: 'box', c, h, ...tags(o) };
  if (o?.m) n.m = o.m;
  if (o?.round) n.round = o.round;
  return n;
};

/** Torus; ring lies in the plane perpendicular to `axis` (default world Y). */
export const torus = (c: V3, R: number, r: number, o?: Tags & { axis?: V3; m?: M3 }): Torus => {
  const n: Torus = { k: 'torus', c, R, r, ...tags(o) };
  const m = o?.m ?? (o?.axis ? frameY(o.axis) : undefined);
  if (m) n.m = m;
  return n;
};

/**
 * Arc (capped torus). In LOCAL coords the arc lies in the XY plane, centred on +Y, spanning ±ang.
 * Use `m` (e.g. from frame()/frameZ()) to orient it. ang = Math.PI gives a full ring.
 */
export const arc = (c: V3, R: number, r: number, ang: number, o?: Tags & { m?: M3 }): Arc => {
  const n: Arc = { k: 'arc', c, R, r, ang, ...tags(o) };
  if (o?.m) n.m = o.m;
  return n;
};

export const cylinder = (a: V3, b: V3, r: number, o?: Tags & { round?: number }): Cylinder => {
  const n: Cylinder = { k: 'cylinder', a, b, r, ...tags(o) };
  if (o?.round) n.round = o.round;
  return n;
};

/**
 * Tube along a polyline. `r` may be a single radius or one radius per point.
 * Set `smooth` (samples per control segment) to pass the points through a Catmull-Rom spline first.
 * Ring modulation: radius *= 1 + ringAmp * (0.5 + 0.5 cos(2π s / ringPeriod)); negative ringAmp = inward ridges.
 */
export const tube = (
  pts: V3[], r: number | number[],
  o?: Tags & { smooth?: number; ringAmp?: number; ringPeriod?: number; s0?: number; fine?: number },
): Tube => {
  let P = pts;
  let R = typeof r === 'number' ? pts.map(() => r) : r;
  if (R.length !== pts.length) throw new Error(`tube: radii (${R.length}) != points (${pts.length})`);
  if (o?.smooth && pts.length >= 3) {
    P = catmullRom(pts, o.smooth);
    R = catmullRomRadii(R, o.smooth);
  }
  const n: Tube = { k: 'tube', pts: P, r: R, ...tags(o) };
  if (o?.ringAmp) { n.ringAmp = o.ringAmp; n.ringPeriod = o.ringPeriod ?? 0.004; }
  if (o?.s0) n.s0 = o.s0;
  if (o?.fine) n.fine = o.fine;
  return n;
};

/** Half-space solid where dot(p, n) < o. */
export const plane = (n: V3, o: number, t?: Tags): Plane => ({ k: 'plane', n: norm(n), o, ...tags(t) });

/**
 * A sampled SDF grid (sdf/grid.ts) registered in the grid store as `id` (load it before compiling the
 * tree: sdf/gridLoad.ts in the browser, tools/grid/node.ts under Node). Placed by an isometry:
 * local = m·(p − at) — `m` an orthonormal world→local matrix (a rotation or a reflection), `at` the
 * world position of the grid's local origin. `pal` replaces the asset's palette of label keys (index 0:
 * the leaf's own label `l`). Point-dependent labels come from the palette; the tissue `t` is constant.
 */
export const grid = (id: string, o?: Tags & { at?: V3; m?: M3; pal?: (string | null)[] }): GridPrim => {
  const n: GridPrim = { k: 'grid', id, ...tags(o) };
  if (o?.at) n.at = o.at;
  if (o?.m) {
    if (!(m3orthoError(o.m) < 1e-9)) throw new Error(`grid '${id}': m must be orthonormal (rigid placement only)`);
    n.m = o.m;
  }
  if (o?.pal) n.pal = o.pal;
  return n;
};

/**
 * A grid leaf transformed by mapNode: only isometries (fp affine with the linear part fm, no scale).
 * The local axes must map consistently: fp(at + s·rowᵢ(m)) = fp(at) + s·rowᵢ(fm(m)).
 */
function mapGrid(
  n: GridPrim, p: GridPrim, fp: (p: V3) => V3, fm: (m: M3 | undefined) => M3 | undefined,
  fl?: (l: string | undefined) => string | undefined, fs?: (s: number) => number,
): GridPrim {
  const fail = (why: string): never => { throw new Error(`grid '${n.id}': mapNode supports rigid transforms only (${why})`); };
  if (fs && !(Math.abs(fs(1) - 1) < 1e-12)) fail('scaled');
  const a0: V3 = n.at ?? [0, 0, 0], m0: M3 = n.m ?? IDENTITY;
  const a1 = fp(a0), m1 = fm(m0) ?? m0;
  if (!(m3orthoError(m1) < 1e-9)) fail('the frame is not orthonormal');
  const S = 0.25;
  for (let i = 0; i < 4; i++) {
    // the three local axes and their diagonal
    const d: V3 = i < 3 ? [m0[3 * i], m0[3 * i + 1], m0[3 * i + 2]] : [m0[0] + m0[3] + m0[6], m0[1] + m0[4] + m0[7], m0[2] + m0[5] + m0[8]];
    const e: V3 = i < 3 ? [m1[3 * i], m1[3 * i + 1], m1[3 * i + 2]] : [m1[0] + m1[3] + m1[6], m1[1] + m1[4] + m1[7], m1[2] + m1[5] + m1[8]];
    const q = fp([a0[0] + S * d[0], a0[1] + S * d[1], a0[2] + S * d[2]]);
    const err = Math.hypot(q[0] - a1[0] - S * e[0], q[1] - a1[1] - S * e[1], q[2] - a1[2] - S * e[2]);
    if (!(err < 1e-9 * (1 + Math.hypot(a1[0], a1[1], a1[2])))) fail('the point map is not the rigid motion of the frame');
  }
  const r: GridPrim = { ...p };
  if (a1[0] !== 0 || a1[1] !== 0 || a1[2] !== 0) r.at = a1; else delete r.at;
  if (m3orthoError(m1) === 0 && m1.every((v, i) => v === IDENTITY[i])) delete r.m; else r.m = m1;
  if (fl) {
    const keys = n.pal ?? getGrid(n.id).palette;
    r.pal = keys.map((k, i) => (i === 0 || !k ? null : fl(k) ?? null));
  }
  return r;
}

// ───────── operators ─────────
export const union = (...ch: SdfNode[]): UnionNode => ({ op: 'union', ch });
export const smooth = (k: number, ...ch: SdfNode[]): UnionNode => ({ op: 'union', ch, k });
export const inter = (...ch: SdfNode[]): SdfNode => ({ op: 'inter', ch });
export const smoothInter = (k: number, ...ch: SdfNode[]): SdfNode => ({ op: 'inter', ch, k });
/** a minus b, optional smooth radius k. */
export const subtract = (a: SdfNode, b: SdfNode, k?: number): SdfNode => (k ? { op: 'sub', a, b, k } : { op: 'sub', a, b });
/** Hollow wall of half-thickness t around the surface of ch. */
export const shell = (ch: SdfNode, t: number): SdfNode => ({ op: 'shell', ch, t });
/** Inflate (r>0) or shrink (r<0). */
export const offset = (ch: SdfNode, r: number): SdfNode => ({ op: 'offset', ch, r });
export const neg = (ch: SdfNode): SdfNode => ({ op: 'neg', ch });
export const disp = (
  ch: SdfNode, fn: DispNode['fn'], amp: number, freq: number, o?: { axis?: V3; seed?: number; sink?: string },
): SdfNode => {
  const n: DispNode = { op: 'disp', ch, fn, amp, freq };
  if (o?.axis) n.axis = norm(o.axis);
  if (o?.seed !== undefined) n.seed = o.seed;
  if (o?.sink) n.sink = o.sink;
  return n;
};
/**
 * Evaluate the subtree `ch` (authored in P, the atlas' rest space) through the registered rest map
 * `map` (sdf/restMap.ts; M: S → P): value(x) = σ·ch(M(x)), a lower bound of the distance in S. The
 * map must be registered before compiling (the built-in 'identity' always is).
 */
export const warp = (ch: SdfNode, map: string): WarpNode => ({ op: 'warp', ch, map });
/** Force tissue and/or label for the whole subtree (outermost tag wins). */
export const tag = (ch: SdfNode, t?: string, l?: string): SdfNode => {
  const n: { op: 'tag'; ch: SdfNode; t?: string; l?: string } = { op: 'tag', ch };
  if (t) n.t = t;
  if (l) n.l = l;
  return n;
};

/**
 * Mark a subtree as label-only (see LabelOnly in types.ts): a region-naming copy that changes the
 * surface by at most a tiny epsilon — typically `tag(inter(regionClip, offset(base, ε)), t, l)` in a
 * union with `base`. It is skipped by everything that only needs the surface (meshing distance passes,
 * collisions: sdf/geometry.ts geometryOnly()) and kept by label queries (evalInfo).
 * `tissue: true` when it may also change the tissue of the surface (then the mesher's material pass
 * keeps it); by default it must keep the tissue of the surface it names, and meshing skips it entirely.
 */
export const labelOnly = (ch: SdfNode, o?: { tissue?: boolean }): SdfNode =>
  ({ op: 'tag', ch, lo: o?.tissue ? 'tissue' : 'label' });

// ───────── muscle-fibre directions ─────────

/**
 * Give a subtree a muscle-fibre direction: the renderer's fibre relief (tissues with the 'fibres'
 * pattern: muscle, tendon, aponeurosis …) runs along it (without one it runs along world Y).
 * Metadata only: the shape, tissues and labels are unchanged, and meshing costs no extra evaluation.
 * The innermost fiber() wins, so a muscle-wide field can be refined for one part. A surface that
 * clips the subtree (intersection or subtraction: a shared skin clip, a corridor) shows the fibres of
 * what it clips. mirrorX() / bilateral() / translate() transform the spec (mirrored helices flip).
 * Specs (FiberSpec in types.ts; sdf/fiber.ts renders them exactly, any scale, no seams):
 *
 *   S.fiber(belly, 'axis')                          the first leaf's own axis: capsule / cone /
 *                                                   cylinder a → b, ellipsoid / box longest axis, tube
 *                                                   along it (arc or chord), torus / arc around it
 *   S.fiber(sheet, 'each')                          the leaves' own axes: when they are near-parallel
 *                                                   or converge on one point (the rays of a sheet),
 *                                                   ONE field fitted to them all (a direction / a fan,
 *                                                   no seams between the rays); else every leaf its
 *                                                   own (neighbouring leaves then meet along a seam:
 *                                                   prefer one field per muscle)
 *   S.fiber(obliqueSheet, [0.6, -0.8, 0.2])         a constant direction (any length, either sign)
 *   S.fiber(pectoralis, S.fan(insertion))           fan: straight fibres through a point (the tendon);
 *                                                   fibres up to ≈ 150° from the mean direction
 *   S.fiber(orbicularisOris, S.ring(mouth, fwd))    circular fibres around an axis (sphincters)
 *   S.fiber(sternocleido, S.along([mastoid, mid, sternum]))  a polyline: the arc through its ends and
 *                                                   middle (or its chord when straight / S-shaped)
 *
 * Example (left side; bilateral()/mirrorX() give the right one mirrored fibres):
 *   const extOblique = S.fiber(S.tag(sheet, 'muscle', 'm_obliquus_ext'), [0.45, -0.75, 0.48]);
 *   const deltoid = S.fiber(S.tag(S.smooth(0.004, front, mid, back), 'muscle', 'm_deltoid'), S.fan(tuberosity));
 */
export const fiber = (ch: SdfNode, spec: FiberSpec): SdfNode => ({ op: 'tag', ch, fb: spec });
/**
 * Fan-shaped fibres through `apex` (direction p − apex). `axis`: the fan's mean direction from the
 * apex (default: towards the centre of the subtree's bounds); `radius`: typical distance of the
 * muscle from the apex (default: to that centre) — the scale of the fibre spacing.
 */
export const fan = (apex: V3, o?: { axis?: V3; radius?: number }): FiberSpec => {
  const r: { fan: V3; axis?: V3; radius?: number } = { fan: apex };
  if (o?.axis) r.axis = o.axis;
  if (o?.radius !== undefined) r.radius = o.radius;
  return r;
};
/**
 * Circular fibres around the line through `center` along `axis`. `tilt` (radians) inclines them
 * towards the axis (a helix); `tiltIn` replaces it on surfaces facing the axis (inner walls);
 * `radius`: typical ring radius (default from the subtree's bounds).
 */
export const ring = (center: V3, axis: V3, o?: { tilt?: number; tiltIn?: number; radius?: number }): FiberSpec => {
  const r: { ring: V3; axis: V3; tilt?: number; tiltIn?: number; radius?: number } = { ring: center, axis };
  if (o?.tilt !== undefined) r.tilt = o.tilt;
  if (o?.tiltIn !== undefined) r.tiltIn = o.tiltIn;
  if (o?.radius !== undefined) r.radius = o.radius;
  return r;
};
/** Fibres along a polyline (fitted by the circular arc through its ends and middle, or its chord). */
export const along = (pts: V3[]): FiberSpec => ({ path: pts });

// ───────── structural helpers ─────────

/**
 * Deep-clone a node applying a point transform (and matrix transform for oriented prims). Grid leaves
 * accept rigid transforms only (translate, mirrorX, rotations): anything else throws; warp nodes throw.
 */
export function mapNode(
  n: SdfNode, fp: (p: V3) => V3, fm: (m: M3 | undefined) => M3 | undefined,
  fl?: (l: string | undefined) => string | undefined, fs?: (s: number) => number,
): SdfNode {
  const scale = fs ?? ((s: number) => s);
  if (isPrim(n)) {
    const p = { ...n } as Prim & Record<string, unknown>;
    if (fl && 'l' in n) {
      const nl = fl(n.l);
      if (nl) p.l = nl; else delete p.l;
    }
    switch (n.k) {
      case 'sphere': return { ...p, c: fp(n.c), r: scale(n.r) } as Sphere;
      case 'ellipsoid': {
        const e = { ...p, c: fp(n.c), r: n.r.map(scale) as V3 } as Ellipsoid;
        const m = fm(n.m ?? [1, 0, 0, 0, 1, 0, 0, 0, 1]);
        if (m) e.m = m;
        return e;
      }
      case 'capsule': return { ...p, a: fp(n.a), b: fp(n.b), r: scale(n.r) } as Capsule;
      case 'cone': return { ...p, a: fp(n.a), b: fp(n.b), ra: scale(n.ra), rb: scale(n.rb), ...(n.room ? { room: n.room.map(scale) } : {}) } as Cone;
      case 'box': {
        const b = { ...p, c: fp(n.c), h: n.h.map(scale) as V3 } as BoxPrim;
        const m = fm(n.m ?? [1, 0, 0, 0, 1, 0, 0, 0, 1]);
        if (m) b.m = m;
        return b;
      }
      case 'torus': {
        const t = { ...p, c: fp(n.c), R: scale(n.R), r: scale(n.r) } as Torus;
        const m = fm(n.m ?? [1, 0, 0, 0, 1, 0, 0, 0, 1]);
        if (m) t.m = m;
        return t;
      }
      case 'arc': {
        const t = { ...p, c: fp(n.c), R: scale(n.R), r: scale(n.r) } as Arc;
        const m = fm(n.m ?? [1, 0, 0, 0, 1, 0, 0, 0, 1]);
        if (m) t.m = m;
        return t;
      }
      case 'cylinder': return { ...p, a: fp(n.a), b: fp(n.b), r: scale(n.r) } as Cylinder;
      case 'tube': return { ...p, pts: n.pts.map(fp), r: n.r.map(scale) } as Tube;
      case 'plane': {
        // transform plane by mapping a point on it and its normal direction
        const p0 = fp([n.n[0] * n.o, n.n[1] * n.o, n.n[2] * n.o]);
        const p1 = fp([n.n[0] * (n.o + 1), n.n[1] * (n.o + 1), n.n[2] * (n.o + 1)]);
        const nn = norm([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]);
        return { ...p, n: nn, o: nn[0] * p0[0] + nn[1] * p0[1] + nn[2] * p0[2] } as Plane;
      }
      case 'grid': return mapGrid(n, p as GridPrim, fp, fm, fl, fs);
    }
  }
  const m = (c: SdfNode) => mapNode(c, fp, fm, fl, fs);
  switch (n.op) {
    case 'union': return { ...n, ch: n.ch.map(m), ...(n.k ? { k: scale(n.k) } : {}) };
    case 'inter': return { ...n, ch: n.ch.map(m), ...(n.k ? { k: scale(n.k) } : {}) };
    case 'sub': return { ...n, a: m(n.a), b: m(n.b), ...(n.k ? { k: scale(n.k) } : {}) };
    case 'shell': return { ...n, ch: m(n.ch), t: scale(n.t) };
    case 'offset': return { ...n, ch: m(n.ch), r: scale(n.r) };
    case 'neg': return { ...n, ch: m(n.ch) };
    case 'disp': {
      const r = { ...n, ch: m(n.ch), amp: scale(n.amp) };
      if (n.axis) {
        const o = fp([0, 0, 0]), a = fp(n.axis);
        r.axis = norm([a[0] - o[0], a[1] - o[1], a[2] - o[2]]);
      }
      return r;
    }
    // the subtree lives in another space: moving it would need a new rest map (compose the maps there)
    case 'warp': throw new Error(`mapNode: cannot transform a warp node (rest map '${n.map}'); transform its subtree in P instead`);
    case 'tag': {
      const r = { ...n, ch: m(n.ch) };
      if (fl && n.l) { const nl = fl(n.l); if (nl) r.l = nl; else delete r.l; }
      if (n.fb !== undefined) r.fb = mapFiberSpec(n.fb, fp, mapDet(fp));
      return r;
    }
  }
}

/**
 * Mirror a subtree across the X = 0 plane (body midline). Optional label remap,
 * e.g. mirrorX(rightLung, { lung_right: 'lung_left' }).
 */
export function mirrorX(n: SdfNode, labelMap?: Record<string, string>): SdfNode {
  return mapNode(
    n, mirrorXv, (m) => (m ? mirrorM3(m) : m),
    labelMap ? (l) => (l && labelMap[l] ? labelMap[l] : l) : undefined,
  );
}

/** Return union(node, mirrorX(node)). */
export function bilateral(n: SdfNode, labelMap?: Record<string, string>, k?: number): SdfNode {
  return k ? smooth(k, n, mirrorX(n, labelMap)) : union(n, mirrorX(n, labelMap));
}

/** Translate a subtree. */
export function translate(n: SdfNode, d: V3): SdfNode {
  return mapNode(n, (p) => [p[0] + d[0], p[1] + d[1], p[2] + d[2]], (m) => m);
}

/** Count primitives in a subtree (for budgeting). */
export function countPrims(n: SdfNode): number {
  if (isPrim(n)) return 1;
  switch (n.op) {
    case 'union': case 'inter': return n.ch.reduce((s, c) => s + countPrims(c), 0);
    case 'sub': return countPrims(n.a) + countPrims(n.b);
    default: return countPrims(n.ch);
  }
}
