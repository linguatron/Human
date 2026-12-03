/**
 * DEV TOOL (not imported by the app): clearance field of the abdominal cavity built from the REAL
 * neighbouring modules (body hull, skeleton, cardio, nervous, respiratory) and this module's own
 * solid organs / upper-GI lumens. Used by relaxColon.ts, space.ts, fieldGrid.ts and growSI.ts.
 *
 *   field.f(p) = min over obstacles of (signed distance to the obstacle − its margin)
 *
 * so a tube of OUTER radius R (lumen + wall) may have its centreline at p iff f(p) ≥ R.
 * Margins: skin 10 mm (TORSO rule), foreign structures and corridors CLEARANCE, own organs 1.2 mm,
 * own lumens = their wall + 0.4 mm (walls of two own tubes may touch, lumens never merge). When
 * planning the small intestine (`colon: true`) its loops may lie against the colon and the duodenum
 * as against each other — walls fused, lumens ≥ SI_FUSE apart (the margin is SI_FUSE − SI.wall).
 * Values are cached on a lazily filled 2 mm grid and interpolated trilinearly.
 */
import type { V3, CNode, SdfNode } from '../../../../sdf/types';
import * as S from '../../../../sdf/build';
import { compile } from '../../../../sdf/compile';
import { evalD } from '../../../../sdf/evalScalar';
import { CLEARANCE, CORRIDORS } from '../../../landmarks';
import { colon, duodenumProxy, esophagus, stomach } from '../gut';
import { liver, gallbladder, pancreas, spleen } from '../organs';
import { urinary } from '../urinary';
import { APPENDIX, APPENDIX_R } from '../layout';
import { SI } from '../intestine';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';

const RES = { tissue: () => 0, label: () => 0 };
const C = (n: SdfNode): CNode => compile(n, RES);

export interface Obstacle { n: string; d: (p: V3) => number; m: number }

/** Smallest lumen–lumen distance between a small-intestine loop and the colon / duodenum (walls fused). */
export const SI_FUSE = 0.003;

/**
 * Small-intestine centreline points this close to the duodenojejunal flexure / ileocecal valve are
 * exempt from the field: there the tube joins the duodenum / cecum lumens.
 */
export const EXEMPT_DJ = 0.040, EXEMPT_IC = 0.026;

export interface Field {
  f(p: V3): number;
  /** Exact (uncached) evaluation with the name of the limiting obstacle. */
  why(p: V3): { n: string; v: number };
  /** Exact (uncached) value. */
  exact(p: V3): number;
  /** The cache grid (NaN = not computed yet), laid out as GRID describes. */
  grid: Float32Array;
  grad(p: V3, e?: number): V3;
  /** Write the lazily filled cache grid to `opts.cache` (if given). */
  save(): void;
}

let foreignCache: { id: string; node: CNode }[] | null = null;
let hullCache: CNode | null = null;

/** Footprints of the neighbouring modules + the body hull (built once per process). */
export async function neighbours(): Promise<{ hull: CNode | null; foreign: { id: string; node: CNode }[] }> {
  if (!foreignCache) {
    const { loadModules } = await import('../../../../../tools/lib/loadModules');
    const { buildAnatomy } = await import('../../../registry');
    const A = buildAnatomy(await loadModules(['body', 'skeleton', 'cardio', 'nervous', 'respiratory']));
    hullCache = A.hull;
    foreignCache = A.footprints.filter((f) => f.node && f.id !== 'body').map((f) => ({ id: f.id, node: f.node as CNode }));
  }
  return { hull: hullCache, foreign: foreignCache };
}

/** Cache grid geometry: 2 mm cells, index (k·NY + j)·NX + i. */
export const GRID = { H: 0.002, X0: -0.17, Y0: 0.78, Z0: -0.14, NX: 171, NY: 181, NZ: 141 };

export interface FieldOpts {
  /** Include the large intestine (+ appendix) as an obstacle (for planning the small intestine). */
  colon?: boolean;
  /** Extra obstacles. */
  extra?: Obstacle[];
  /** Cache file for the 2 mm grid (dev speed-up; delete it when any obstacle changes). */
  cache?: string;
}

export async function buildField(opts: FieldOpts = {}): Promise<Field> {
  const { hull, foreign } = await neighbours();
  const obs: Obstacle[] = [];
  if (hull) obs.push({ n: 'skin', d: (p) => -evalD(hull, p[0], p[1], p[2]), m: 0.010 });
  for (const f of foreign) obs.push({ n: f.id, d: (p) => evalD(f.node, p[0], p[1], p[2]), m: CLEARANCE });
  // other modules' reserved corridors (the validator keeps our footprint CLEARANCE outside them)
  for (const c of CORRIDORS) {
    if (c.owner === 'digestive' || c.allow?.includes('digestive')) continue;
    const segs = c.pts.slice(1).map((b, i) => [c.pts[i], b] as const);
    obs.push({
      n: 'corridor:' + c.name, m: CLEARANCE,
      d: (p) => {
        let m = Infinity;
        for (const [a, b] of segs) {
          const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
          const t = Math.max(0, Math.min(1, (ab[0] * ap[0] + ab[1] * ap[1] + ab[2] * ap[2]) / (ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2 || 1)));
          m = Math.min(m, Math.hypot(ap[0] - ab[0] * t, ap[1] - ab[1] * t, ap[2] - ab[2] * t));
        }
        return m - c.r;
      },
    });
  }
  const gb = gallbladder();
  const ur = urinary();
  const solid = (n: string, node: SdfNode) => { const c = C(node); obs.push({ n, d: (p) => evalD(c, p[0], p[1], p[2]), m: 0.0012 }); };
  solid('liver', liver(gb.proxy));
  solid('gallbladder', S.union(gb.node, gb.ducts));
  solid('pancreas', pancreas());
  solid('spleen', spleen());
  solid('kidney', S.union(ur.kidneys, ur.adrenals, ur.pelvis));
  solid('ureter', ur.ureters);
  solid('bladder', ur.bladder);
  const lumen = (n: string, node: SdfNode, wall: number) => { const c = C(node); obs.push({ n, d: (p) => evalD(c, p[0], p[1], p[2]), m: wall + 0.0004 }); };
  lumen('stomach', stomach().envelope, 0.003);
  // the small intestine fuses its wall with the duodenum's and the colon's (lumens SI_FUSE apart)
  const fused = (n: string, node: SdfNode) => { const c = C(node); obs.push({ n, d: (p) => evalD(c, p[0], p[1], p[2]), m: SI_FUSE - SI.wall }); };
  if (opts.colon) fused('duodenum', duodenumProxy(0)); else lumen('duodenum', duodenumProxy(0), SI.wall);
  lumen('esophagus', esophagus().lumen, 0.003);
  if (opts.colon) {
    fused('colon', colon().lumen);
    lumen('appendix', S.tube(APPENDIX, APPENDIX_R), 0.0025);
  }
  obs.push(...(opts.extra ?? []));

  const exact = (p: V3) => {
    let m = Infinity;
    for (const o of obs) { const v = o.d(p) - o.m; if (v < m) m = v; }
    return m;
  };
  // lazily filled cache grid
  const { H, X0, Y0, Z0, NX, NY, NZ } = GRID;
  const grid = new Float32Array(NX * NY * NZ).fill(NaN);
  if (opts.cache && existsSync(opts.cache)) {
    const buf = readFileSync(opts.cache);
    if (buf.byteLength === grid.byteLength) grid.set(new Float32Array(new Uint8Array(buf).buffer));
  }
  const at = (i: number, j: number, k: number) => {
    const idx = (k * NY + j) * NX + i;
    let v = grid[idx];
    if (Number.isNaN(v)) { v = exact([X0 + i * H, Y0 + j * H, Z0 + k * H]); grid[idx] = v; }
    return v;
  };
  const f = (p: V3) => {
    const gx = (p[0] - X0) / H, gy = (p[1] - Y0) / H, gz = (p[2] - Z0) / H;
    const i = Math.floor(gx), j = Math.floor(gy), k = Math.floor(gz);
    if (i < 0 || j < 0 || k < 0 || i >= NX - 1 || j >= NY - 1 || k >= NZ - 1) return exact(p);
    const u = gx - i, v = gy - j, w = gz - k;
    const c00 = at(i, j, k) * (1 - u) + at(i + 1, j, k) * u;
    const c10 = at(i, j + 1, k) * (1 - u) + at(i + 1, j + 1, k) * u;
    const c01 = at(i, j, k + 1) * (1 - u) + at(i + 1, j, k + 1) * u;
    const c11 = at(i, j + 1, k + 1) * (1 - u) + at(i + 1, j + 1, k + 1) * u;
    return (c00 * (1 - v) + c10 * v) * (1 - w) + (c01 * (1 - v) + c11 * v) * w;
  };
  return {
    f,
    exact,
    grid,
    why(p) {
      let m = Infinity, n = '';
      for (const o of obs) { const v = o.d(p) - o.m; if (v < m) { m = v; n = o.n; } }
      return { n, v: m };
    },
    save() {
      if (opts.cache) writeFileSync(opts.cache, Buffer.from(grid.buffer));
    },
    grad(p, e = 0.0015) {
      return [
        (f([p[0] + e, p[1], p[2]]) - f([p[0] - e, p[1], p[2]])) / (2 * e),
        (f([p[0], p[1] + e, p[2]]) - f([p[0], p[1] - e, p[2]])) / (2 * e),
        (f([p[0], p[1], p[2] + e]) - f([p[0], p[1], p[2] - e])) / (2 * e),
      ];
    },
  };
}
