/**
 * Probe kit for throw-away anatomy measurement scripts (clearances, gaps, sign scans). See tools/PROBE.md.
 *
 *   import { anatomy, field, stations, radialGap, firstInside, timed } from '/Users/agent/p/Human/tools/lib/probe';
 *   const A = await anatomy(['respiratory', 'skeleton']);   // only these modules
 *   const bone = A.footprint('skeleton');                     // { full, geo, field }
 *   bone.field.inside([0, 1.3, 0.05]);                        // exact sign, cell-pruned (fast)
 *
 * Everything here answers exactly what the plain evaluation of the whole tree answers:
 *  - signs (inside / firstInside / radialGap / ringGap / grid) are exact: the cell-pruned tree has the
 *    same sign as the whole tree, and points within 1e-12 m of the surface go to the whole tree;
 *  - values (Field.value) equal evalD within ±margin up to rounding in the last bits (≤ ~3e-17 m), not
 *    bitwise; beyond the margin only the side is known. Field.exact() falls back to the whole tree
 *    there; Field.settle() compares with thresholds inside the margin exactly (and throws beyond it).
 * Project rule: never read evalD values as clearances (the fields are not exact distances away from
 * the surface; they underestimate or overestimate), measure gaps by SIGN along rays / growing rings.
 */
import { loadModules } from './loadModules';
import { buildAnatomy, type Anatomy } from '../../src/anatomy/registry';
import { geometryOnly } from '../../src/sdf/geometry';
import { compile } from '../../src/sdf/compile';
import { evalD, evalInfo } from '../../src/sdf/evalScalar';
import type { CNode, SdfNode, V3 } from '../../src/sdf/types';
import type { LayerId } from '../../src/anatomy/types';
import { CellTree, GUARD, type CellOptions } from './cells';
import { segClear } from './segment';

// ── fields ──

/** Options of a Field: cell edge (default 8 mm) and value margin (default 0.5 mm; signs need none). */
export type FieldOptions = Pick<CellOptions, 'cell' | 'margin' | 'levels' | 'coarse' | 'maxCells'>;

/**
 * A compiled tree with fast exact queries: the tree pruned per cell (memoised), the whole tree only
 * where rounding could matter. Build one per tree and reuse it (the memo is the speed).
 */
export class Field {
  readonly tree: CNode;
  private readonly ct: CellTree;
  constructor(tree: CNode, opts: FieldOptions = {}) {
    this.tree = tree;
    this.ct = new CellTree(tree, { cell: 0.008, margin: 0.0005, ...opts });
  }
  get margin(): number { return this.ct.margin; }
  get stats() { return this.ct.stats; }
  /** Exact sign: same as evalD(tree, p) < 0. */
  inside(p: V3): boolean { return this.ct.inside(p[0], p[1], p[2]); }
  insideXYZ(x: number, y: number, z: number): boolean { return this.ct.inside(x, y, z); }
  /** evalD within ±margin (rounding ~1e-17); beyond it a value (maybe ±Infinity) on the same side. */
  value(p: V3): number { return this.ct.value(p[0], p[1], p[2]); }
  /** evalD up to rounding everywhere (the whole tree beyond ±margin: slow far from the surface). */
  exact(p: V3): number { return this.ct.exact(p[0], p[1], p[2]); }
  /** A value that compares with each threshold t of T exactly as evalD does; every |t| < margin (else it throws). */
  settle(p: V3, T: readonly number[]): number { return this.ct.settle(p[0], p[1], p[2], T); }
  /** The whole tree (reference / printing). */
  full(p: V3): number { return evalD(this.tree, p[0], p[1], p[2]); }
}

export const field = (tree: CNode, opts?: FieldOptions) => new Field(tree, opts);

/** Compile a hand-built node (sdf/build.ts) for probing: tissue / label 0. */
export const compileNode = (n: SdfNode): CNode => compile(n, { tissue: () => 0, label: () => 0 });

// ── anatomy ──

export interface Part { full: CNode; geo: CNode; field: Field }

export class ProbeAnatomy {
  readonly A: Anatomy;
  private parts = new Map<string, Part | null>();
  constructor(A: Anatomy) { this.A = A; }
  private part(key: string, full: CNode | null | undefined, geo?: CNode | null): Part | null {
    if (!this.parts.has(key)) {
      const g = full ? (geo ?? geometryOnly(full) ?? full) : null;
      this.parts.set(key, full && g ? { full, geo: g, field: new Field(g) } : null);
    }
    return this.parts.get(key)!;
  }
  /** A module's footprint: full tree (labels), geometry-only tree (drawn surface) and its Field. */
  footprint(id: string): Part {
    const p = this.part('fp:' + id, this.A.footprints.find((f) => f.id === id)?.node);
    if (!p) throw new Error(`no footprint '${id}' (modules built: ${this.A.footprints.map((f) => f.id).join(', ')})`);
    return p;
  }
  /** A layer (body, skeleton, organs, vessels, nervous, glass, muscles, gut). */
  layer(id: LayerId): Part {
    const L = this.A.layers[id];
    const p = this.part('layer:' + id, L.root, L.geo);
    if (!p) throw new Error(`layer '${id}' is empty`);
    return p;
  }
  /** The body hull (negative inside the body), geometry-only as the app draws it. */
  hull(): Part {
    const p = this.part('hull', this.A.hull, this.A.hullGeo);
    if (!p) throw new Error('no hull (body module not built)');
    return p;
  }
  /** Label key / name of a label id. */
  labelKey(lid: number): string { return this.A.labels[lid]?.key ?? String(lid); }
  labelName(lid: number): string { return this.A.labels[lid]?.name ?? '?'; }
  /** Label key of the structure a full tree reports at p (call it at a point found inside). */
  labelAt(full: CNode, p: V3): string {
    return this.labelKey(evalInfo(full, p[0], p[1], p[2], { d: 0, tid: 0, lid: 0 }).lid);
  }
}

/** Build the anatomy from the given module ids only (all modules when omitted). */
export async function anatomy(modules?: string[]): Promise<ProbeAnatomy> {
  return new ProbeAnatomy(buildAnatomy(await loadModules(modules)));
}

// ── vectors ──

export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const mul = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
export const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
export const nrm = (a: V3): V3 => { const l = len(a); return [a[0] / l, a[1] / l, a[2] / l]; };
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const at = (o: V3, d: V3, t: number): V3 => [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
/** Millimetres with `n` decimals. */
export const mm = (v: number, n = 1) => (v * 1000).toFixed(n);

// ── tubes ──

/** A tube station: centre p, unit tangent t, radius r (interpolated), segment index i. */
export interface Station { p: V3; t: V3; r: number; i: number }

/**
 * Stations every ≤ `step` along a polyline with per-point radii (a vessel: vesselSamples(v) gives
 * { p, r }; a constant radius: pass a number). Each segment a→b gives k = ⌈|ab| / step⌉ stations at
 * a + (b − a)·j/k, j = 0 … k − 1; the last point is added at the end.
 */
export function stations(pts: V3[], r: number[] | number, step = 0.001): Station[] {
  const R = (i: number) => (typeof r === 'number' ? r : r[i]);
  const out: Station[] = [];
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1], ab = sub(b, a), L = len(ab);
    if (L === 0) continue;
    const t = mul(ab, 1 / L), k = Math.max(1, Math.ceil(L / step));
    for (let j = 0; j < k; j++) {
      const f = j / k;
      out.push({ p: [a[0] + ab[0] * f, a[1] + ab[1] * f, a[2] + ab[2] * f], t, r: R(i) + (R(i + 1) - R(i)) * f, i });
    }
  }
  const n = pts.length - 1;
  if (n >= 1) out.push({ p: pts[n], t: out.length ? out[out.length - 1].t : [0, 1, 0], r: R(n), i: n - 1 });
  return out;
}

/** n unit directions ⊥ t (k = 0 … n − 1 at angle 2πk/n from a fixed side vector). */
export function ringDirs(t: V3, n = 16): V3[] {
  const a = nrm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])), b = cross(t, a);
  return Array.from({ length: n }, (_, k) => {
    const th = (2 * Math.PI * k) / n, c = Math.cos(th), s = Math.sin(th);
    return [c * a[0] + s * b[0], c * a[1] + s * b[1], c * a[2] + s * b[2]] as V3;
  });
}

/** Points of a ring of radius rr around station s. */
export const ring = (s: { p: V3; t: V3 }, rr: number, n = 16): V3[] => ringDirs(s.t, n).map((u) => at(s.p, u, rr));

// ── sign marches ──

/**
 * Index of the first sample o + d·(t0 + k·step), k = 0 … K, that is inside f; −1 if none. Exact (the
 * samples a plain loop of evalD(…) < 0 tests, in order); stretches the culling bounds prove clear
 * are skipped without evaluating anything.
 */
export function firstInsideK(f: Field, o: V3, d: V3, t0: number, step: number, K: number): number {
  const tk = (k: number) => t0 + k * step;
  const rec = (k0: number, k1: number): number => {
    if (k1 - k0 >= 8 && segClear(f.tree, { o, d, t0: tk(k0), t1: tk(k1) }, GUARD)) return -1;
    if (k1 - k0 < 16) {
      for (let k = k0; k <= k1; k++) {
        const t = tk(k);
        if (f.insideXYZ(o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t)) return k;
      }
      return -1;
    }
    const m = (k0 + k1) >> 1;
    const l = rec(k0, m);
    return l >= 0 ? l : rec(m + 1, k1);
  };
  return K < 0 ? -1 : rec(0, K);
}

/** Number of the last step k with t0 + k·step ≤ t1 (as a loop `t <= t1` would, up to rounding). */
const lastK = (t0: number, t1: number, step: number) => Math.floor((t1 - t0) / step + 1e-9);

/**
 * First t = t0 + k·step ≤ t1 (k = 0, 1, …) where o + d·t is inside f; NaN if none. Exact, see
 * firstInsideK. d need not be unit length (t is then in units of |d|).
 */
export function firstInside(f: Field, o: V3, d: V3, t0: number, t1: number, step: number): number {
  const k = firstInsideK(f, o, d, t0, step, lastK(t0, t1, step));
  return k < 0 ? NaN : t0 + k * step;
}

/** First inside point on the segment a→b sampled every ≤ step (k/n of the way, n = ⌈|ab|/step⌉); null if none. */
export function segmentFirstInside(f: Field, a: V3, b: V3, step: number): V3 | null {
  const ab = sub(b, a), n = Math.max(1, Math.ceil(len(ab) / step));
  const k = firstInsideK(f, a, mul(ab, 1 / n), 0, 1, n);
  return k < 0 ? null : at(a, ab, k / n);
}

export interface Gap { g: number; q: V3; dir: V3 }

/**
 * Smallest offset g = from + k·step ≤ to such that, along one of the n directions ⊥ the tangent
 * (ringDirs order), the point at radius s.r + wall + g is inside f — i.e. per direction the first
 * inside sample of a radial march, minimised over the directions (the first direction wins a tie).
 * The same answer as a growing ring that stops at the first radius with any point inside. null:
 * nothing within `to`. from < 0 also finds penetrations.
 */
export function radialGap(f: Field, s: Station, o: { n?: number; from?: number; to?: number; step?: number; wall?: number } = {}): Gap | null {
  const n = o.n ?? 48, from = o.from ?? 0, to = o.to ?? 0.008, step = o.step ?? 0.00025;
  const t0 = s.r + (o.wall ?? 0) + from;
  let kBest = lastK(from, to, step) + 1, dBest: V3 | null = null;
  for (const u of ringDirs(s.t, n)) {
    // only an earlier sample than the best so far can change the answer
    const k = firstInsideK(f, s.p, u, t0, step, kBest - 1);
    if (k >= 0) { kBest = k; dBest = u; }
  }
  if (!dBest) return null;
  return { g: from + kBest * step, q: at(s.p, dBest, t0 + kBest * step), dir: dBest };
}

/** radialGap with growing-ring defaults (16 directions, −1 … +2 mm in 0.1 mm steps). */
export const ringGap = (f: Field, s: Station, o: { n?: number; from?: number; to?: number; step?: number; wall?: number } = {}) =>
  radialGap(f, s, { n: 16, from: -0.001, to: 0.002, step: 0.0001, ...o });

// ── grids ──

/**
 * Inside flags on a box grid: X0 + i·h … (i = 0 … nx − 1, nx = round((X1 − X0)/h) + 1, same for y, z),
 * index (i·ny + j)·nz + k. Exact signs.
 */
export function gridInside(f: Field, box: [number, number, number, number, number, number], h: number) {
  const [X0, Y0, Z0, X1, Y1, Z1] = box;
  const nx = Math.round((X1 - X0) / h) + 1, ny = Math.round((Y1 - Y0) / h) + 1, nz = Math.round((Z1 - Z0) / h) + 1;
  const v = new Uint8Array(nx * ny * nz);
  for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) for (let k = 0; k < nz; k++)
    if (f.insideXYZ(X0 + i * h, Y0 + j * h, Z0 + k * h)) v[(i * ny + j) * nz + k] = 1;
  return { v, nx, ny, nz, idx: (i: number, j: number, k: number) => (i * ny + j) * nz + k, p: (i: number, j: number, k: number): V3 => [X0 + i * h, Y0 + j * h, Z0 + k * h] };
}

// ── timing ──

/** Run fn, print "label: X s" to stderr, return its result. */
export function timed<T>(label: string, fn: () => T): T {
  const t0 = performance.now();
  const r = fn();
  console.error(`${label}: ${((performance.now() - t0) / 1000).toFixed(2)} s`);
  return r;
}
