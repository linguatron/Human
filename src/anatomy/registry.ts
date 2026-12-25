/**
 * Assembles anatomy modules into compiled render/collision layers.
 *
 *   body     = (skinShell ∪ walls[body]) − bodyLumens,  skinShell = hull − inset(hull, SKIN_T)
 *              (bodyLumens: allLumens with LumenSystem.bodyNode in place of node where given)
 *   L        = (solids[L] ∪ walls[L]) − allLumens        for skeleton / organs / vessels / nervous / muscles / gut
 *              ∪ solids that keep clear of the lumens (SolidPart.outsideLumens: not carved)
 *   glass    = ∪ membranes                                (not carved, not solid)
 *   wall(s)  = tag(offset(s.node, s.wall), s.wallTissue) [∩ hull if clipToHull]
 */
import type { SdfNode, CNode, COp, Box, V3 } from '../sdf/types';
import { isCPrim } from '../sdf/types';
import { compile, countLeaves } from '../sdf/compile';
import { prune } from '../sdf/prune';
import { geometryOnly } from '../sdf/geometry';
import { boxExpand, boxInter, boxEmpty } from '../sdf/math';
import * as S from '../sdf/build';
import { CH, VARY } from '../sdf/evalBatch';
import type {
  AnatomyModule, LabelDef, LayerId, LumenSystem, ModuleOutput, PathDef, Poi, TissueDef,
} from './types';
import { LAYERS } from './types';
import { TISSUES, hexToLinear } from './tissues';
import { getRestMap, restForward, type RestMap } from '../sdf/restMap';

export const SKIN_T = 0.004;
export const HULL_K = 0.003;
/** Depth below the scanned hull to which the layers under the skin are trimmed in ScanSpace.trims (m). */
export const SCAN_TRIM_DEPTH = 0.0003;
/** … and the depth at which the wall of the bowel ends under the scanned skin (the anus), inside its 4 mm shell (m). */
export const SCAN_GUT_DEPTH = 0.001;

/** Smoothing of the face openings carved into the scanned hull (as body/head.ts SCAN_CARVE_K). */
export const SCAN_CARVE_K = 0.0008;

export interface CompiledLayer {
  id: LayerId;
  /** Full tree: surface, tissues and labels (label-only subtrees included, see sdf/geometry.ts). */
  root: CNode | null;
  /**
   * Geometry-only tree: `root` without its label-only subtrees (=== root when it has none). Use it
   * wherever only the surface matters (collisions, distances, ray marching); its surface differs from
   * root's by at most the label copies' inflation (50 µm in the brain). Always set by buildAnatomy();
   * hand-made anatomies (tests) may omit it — read it as `geo ?? root`.
   */
  geo?: CNode | null;
  solid: boolean;
  leaves: number;
  /** Leaves of `geo` (set by buildAnatomy()). */
  geoLeaves?: number;
}

export interface ModuleFootprint {
  id: string;
  /** Union of everything the module occupies (solids, membranes and lumens inflated by their walls). */
  node: CNode | null;
  /** Lumens of this module only. */
  lumens: CNode | null;
}

export interface Anatomy {
  layers: Record<LayerId, CompiledLayer>;
  /** Outer body shape (negative inside the body), with its region labels. */
  hull: CNode | null;
  /**
   * Geometry-only hull: label-only skin caps removed (=== hull when it has none). Set by
   * buildAnatomy(); hand-made anatomies may omit it — read it as `hullGeo ?? hull`.
   */
  hullGeo?: CNode | null;
  /** All lumens together (negative inside any cavity). */
  lumens: CNode | null;
  lumenSystems: { id: string; name: string; module: string; wall: number; wallLayer?: LayerId; root: CNode }[];
  tissues: TissueDef[];
  /** Per tissue CH floats: linear r,g,b, rough, wet, bump. */
  tissueChannels: Float32Array;
  tissuePatterns: Uint8Array;
  /** Per tissue VARY floats (TissueDef.vary): the second colour as a linear r,g,b ratio to the first, 1 / size, amount (0 = plain). */
  tissueVary?: Float32Array;
  /** labels[lid]; lid 0 = unknown. */
  labels: LabelDef[];
  pois: Poi[];
  paths: (PathDef & { module: string })[];
  footprints: ModuleFootprint[];
  warnings: string[];
}

/**
 * The scan space (the default scan body; ?skin=procedural turns it off; plan: out/tripo/design/plan.md, architecture R2). Everything the
 * runtime sees lives in S, the scanned body's space: the outer hull is the scanned surface (a grid leaf),
 * and the atlas anatomy, authored in P, is evaluated through a warp node of the fitted rest map M: S → P.
 * Authored points (POIs, path points) are mapped to S once, through W = M⁻¹ (restForward).
 */
export interface ScanSpace {
  /** Id of the registered grid of the scanned hull (S-space; sdf/grid.ts). */
  grid: string;
  /** Id of the registered rest map M: S → P (sdf/restMap.ts). */
  map: string;
  /**
   * POIs placed in S by hand instead of through W (by id; app/scanSpace.ts SCAN_POI_OVERRIDES): views of the
   * face whose subject is the scanned surface or one of its openings (the naris, the ear canal, the lips),
   * which W maps exactly only where the scan and the atlas agree. Position and look point; the rest of the
   * POI (name, text, scale) is kept.
   */
  pois?: Readonly<Record<string, { readonly pos: readonly number[]; readonly look: readonly number[] }>>;
  /**
   * Tissue look overrides (by tissue key; app/scanSpace.ts SCAN_TISSUE_OVERRIDES): tissues that must match
   * the scanned person rather than the atlas' generic one (the iris colour of the scan's eyes).
   */
  tissues?: Readonly<Record<string, Partial<Pick<TissueDef, 'color' | 'rough' | 'wet' | 'bump'>>>>;
  /**
   * Balls (S-space centre, radius) in which the layers under the skin are kept SCAN_TRIM_DEPTH below the
   * scanned hull (app/scanSpace.ts SCAN_TRIMS: the ear canals). The canal's skin wall is clipped to the hull,
   * so where the scan's canal is wider than the atlas canal nothing covered the canal's bone: a pale bony
   * crescent stood in the canal at the stop «Наружный слуховой проход».
   */
  trims?: readonly { readonly c: readonly number[]; readonly r: number }[];
}

export interface BuildOptions {
  /** Only build these module ids (for tools). */
  only?: string[];
  /** Post-compile simplification of hard intersections (default true; tools may disable to compare). */
  optimize?: boolean;
  /**
   * Build in the scan space (see ScanSpace). undefined: the process default (setDefaultScanSpace; null
   * unless a dev mode set it); null: the procedural atlas (P = S, today's app).
   */
  scan?: ScanSpace | null;
}

let defaultScan: ScanSpace | null = null;

/** Default scan space of buildAnatomy (the app's scan mode, the default test mode); null: off. */
export function setDefaultScanSpace(s: ScanSpace | null): void {
  defaultScan = s;
}

/** The current default scan space (null: the procedural atlas). */
export function defaultScanSpace(): ScanSpace | null {
  return defaultScan;
}

/** W(p) = M⁻¹(p): a P-space point in S (Newton, double precision; unchanged outside the map's support). */
export function pointToScan(map: RestMap, p: readonly number[] | V3): V3 {
  const out: V3 = [0, 0, 0];
  const r = restForward(map, p, out);
  if (!r.ok && r.res > 1e-6) throw new Error(`rest map '${map.id}': W(${p.join(', ')}) did not converge (residual ${r.res})`);
  return out;
}

/** A POI mapped to S (position and look point; the size is kept), or placed by the scan space's override. */
export function poiToScan<T extends Poi>(map: RestMap, p: T, space?: ScanSpace | null): T {
  const o = space?.pois?.[p.id];
  if (o) return { ...p, pos: [o.pos[0], o.pos[1], o.pos[2]], look: [o.look[0], o.look[1], o.look[2]] };
  return { ...p, pos: pointToScan(map, p.pos), look: pointToScan(map, p.look) };
}

const boxVol = (b: Box) => Math.max(0, b[3] - b[0]) * Math.max(0, b[4] - b[1]) * Math.max(0, b[5] - b[2]);

/**
 * Hard intersections whose children differ a lot in extent (typically a lumen wall clipped by the
 * whole body hull, `wall ∩ hull`) evaluate the big child everywhere the small one is evaluated.
 * Replace the big child by its pruned copy for the intersection box (+ margin): the zero set is
 * unchanged (outside the box the small child is positive), values are exact where |d| < margin,
 * and elsewhere the result stays a conservative bound. Mutates and returns the tree.
 */
export function simplifyIntersections(n: CNode, margin = 0.006): CNode {
  if (isCPrim(n)) return n;
  const o = n as COp;
  switch (o.op) {
    case 'union': case 'inter': o.ch = o.ch.map((c) => simplifyIntersections(c, margin)); break;
    case 'sub': o.a = simplifyIntersections(o.a, margin); o.b = simplifyIntersections(o.b, margin); break;
    default: o.ch = simplifyIntersections(o.ch, margin);
  }
  if (o.op === 'inter' && !o.k && o.ch.length >= 2) {
    let box = o.ch[0].bb;
    for (const c of o.ch) box = boxInter(box, c.bb);
    if (boxEmpty(box)) return o;
    const q = boxExpand(box, margin);
    const qv = boxVol(q);
    o.ch = o.ch.map((c) => {
      if (boxVol(c.bb) < qv * 4) return c;
      const p = prune(c, q, margin);
      return typeof p === 'string' ? c : p;
    });
  }
  return o;
}

export function buildAnatomy(modules: AnatomyModule[], opts: BuildOptions = {}): Anatomy {
  const warnings: string[] = [];
  const outputs: { mod: AnatomyModule; out: ModuleOutput }[] = [];
  for (const mod of modules) {
    if (opts.only && !opts.only.includes(mod.id)) continue;
    try {
      outputs.push({ mod, out: mod.build() });
    } catch (e) {
      warnings.push(`module ${mod.id} failed to build: ${(e as Error).message}`);
    }
  }

  // ── tissues ──
  const tissues: TissueDef[] = [...TISSUES];
  const tIndex = new Map<string, number>();
  tissues.forEach((t, i) => tIndex.set(t.key, i));
  for (const { mod, out } of outputs)
    for (const t of out.tissues ?? []) {
      if (tIndex.has(t.key)) { warnings.push(`${mod.id}: tissue '${t.key}' already defined, ignored`); continue; }
      tIndex.set(t.key, tissues.length);
      tissues.push(t);
    }

  // ── labels ──
  const labels: LabelDef[] = [{ key: 'none', name: '—', system: 'general', desc: '' }];
  const lIndex = new Map<string, number>([['none', 0]]);
  for (const { mod, out } of outputs)
    for (const l of out.labels ?? []) {
      if (lIndex.has(l.key)) { warnings.push(`${mod.id}: label '${l.key}' duplicated`); continue; }
      lIndex.set(l.key, labels.length);
      labels.push(l);
    }
  const missingT = new Set<string>(), missingL = new Set<string>();
  const resolver = {
    tissue(key: string | undefined) {
      if (!key) return 0;
      const i = tIndex.get(key);
      if (i === undefined) { missingT.add(key); return 0; }
      return i;
    },
    label(key: string | undefined) {
      if (!key) return 0;
      let i = lIndex.get(key);
      if (i === undefined) {
        missingL.add(key);
        i = labels.length;
        lIndex.set(key, i);
        labels.push({ key, name: key, system: 'general', desc: '' });
      }
      return i;
    },
  };

  // ── gather parts ──
  const hullParts: SdfNode[] = [];
  const carveParts: SdfNode[] = [];
  const systems: (LumenSystem & { module: string })[] = [];
  const solids: Record<LayerId, SdfNode[]> = { body: [], skeleton: [], organs: [], vessels: [], nervous: [], glass: [], muscles: [], gut: [] };
  /** Solids that keep clear of every lumen (SolidPart.outsideLumens): not carved by allLumens. */
  const lumenFree: Record<LayerId, SdfNode[]> = { body: [], skeleton: [], organs: [], vessels: [], nervous: [], glass: [], muscles: [], gut: [] };
  const pois: Poi[] = [];
  const paths: (PathDef & { module: string })[] = [];
  for (const { mod, out } of outputs) {
    hullParts.push(...(out.hull ?? []));
    carveParts.push(...(out.hullCarves ?? []));
    for (const s of out.lumens ?? []) systems.push({ ...s, module: mod.id });
    for (const p of out.solids ?? []) (p.outsideLumens ? lumenFree : solids)[p.layer].push(p.node);
    solids.glass.push(...(out.membranes ?? []));
    pois.push(...(out.pois ?? []));
    for (const p of out.paths ?? []) paths.push({ ...p, module: mod.id });
  }

  const hull: SdfNode | null = hullParts.length ? (hullParts.length === 1 ? hullParts[0] : S.smooth(HULL_K, ...hullParts)) : null;
  const lumenAll: SdfNode | null = systems.length ? S.union(...systems.map((s) => s.node)) : null;
  /** The lumens as carved from the body layer (LumenSystem.bodyNode). */
  const lumenBody: SdfNode | null = systems.some((s) => s.bodyNode) ? S.union(...systems.map((s) => s.bodyNode ?? s.node)) : lumenAll;
  /** The lumens as carved from the other layers (LumenSystem.solidNode). */
  const lumenSolid: SdfNode | null = systems.some((s) => s.solidNode) ? S.union(...systems.map((s) => s.solidNode ?? s.node)) : lumenAll;

  /** The lumens as carved from the skeleton (LumenSystem.boneNode). */
  const lumenBone: SdfNode | null = systems.some((s) => s.boneNode) ? S.union(...systems.map((s) => s.boneNode ?? s.solidNode ?? s.node)) : lumenSolid;

  // ── the scan space (ScanSpace; null: P = S) ──
  const scan = opts.scan === undefined ? defaultScan : opts.scan;
  /** The scanned skin lies outside the procedural hull at the anus: there the bowel's wall reaches for the scan. */
  const clipsToScan = (id: LayerId) => !!scan && id === 'gut';
  const wallOf = (s: LumenSystem): SdfNode => {
    const w = S.tag(S.offset(s.node, s.wall), s.wallTissue);
    return s.clipToHull && hull && !clipsToScan(s.wallLayer) ? S.inter(w, hull) : w;
  };
  const map = scan ? getRestMap(scan.map) : null;
  /** A P-space subtree in S. */
  const W = (n: SdfNode): SdfNode => (scan ? S.warp(n, scan.map) : n);
  /** The S-space hull: the scanned surface with the atlas' face openings (eyeball pockets, mouth slit) carved through M. */
  const hullS: SdfNode | null = !scan || !hull ? hull : (() => {
    const g = S.grid(scan.grid, { t: 'skin' });
    return carveParts.length ? S.subtract(g, W(carveParts.length === 1 ? carveParts[0] : S.union(...carveParts)), SCAN_CARVE_K) : g;
  })();
  const lumenS: SdfNode | null = lumenAll ? W(lumenAll) : null;
  const lumenBodyS: SdfNode | null = lumenBody === lumenAll ? lumenS : lumenBody ? W(lumenBody) : null;

  /**
   * A layer in S. The body layer is built around the scanned hull: its 4 mm shell, the lumen walls of the
   * body layer warped and clipped to the scanned hull, everything carved by the warped lumens. Every other
   * layer is the P-space layer (lumen walls clipped to the procedural hull, carved in P) through one warp;
   * the gut is carved in S (below).
   */
  const layerNodeS = (id: LayerId): SdfNode | null => {
    if (id !== 'body') {
      const n = layerNode(id);
      if (!n) return null;
      // within the trim balls nothing under the skin comes closer than SCAN_TRIM_DEPTH to the scanned hull
      // (the root stays the warp: meshing/thicken.ts passes a top-level intersection's root mode to it)
      const balls = scan?.trims?.length && hullS ? scan.trims.map((t) => S.sphere([t.c[0], t.c[1], t.c[2]], t.r)) : null;
      const clip: SdfNode[] = balls ? [S.union(S.offset(hullS!, -SCAN_TRIM_DEPTH), S.neg(S.union(...balls)))] : [];
      if (clipsToScan(id) && hullS) {
        // carved in S like the body layer's walls: meshing/thicken.ts then measures the wall as it is there, and
        // coarse cells keep both faces (carved in P, the squeezed wall of the stomach fell under two cells and
        // its lining came through the outside in rows of dots)
        const wall = W(solidOf(id)!);
        return S.inter(lumenSolid ? S.subtract(wall, W(lumenSolid)) : wall, ...clip, S.offset(hullS, -SCAN_GUT_DEPTH));
      }
      return clip.length ? S.inter(W(n), ...clip) : W(n);
    }
    const parts: SdfNode[] = [];
    if (hullS) parts.push(S.subtract(hullS, S.tag(S.offset(hullS, -SKIN_T), 'subcutis')));
    const clipped: SdfNode[] = [], plain: SdfNode[] = [...solids.body];
    for (const s of systems) {
      if (s.wallLayer !== 'body') continue;
      const w = S.tag(S.offset(s.node, s.wall), s.wallTissue);
      (s.clipToHull && hullS ? clipped : plain).push(w);
    }
    const U = (a: SdfNode[]) => (a.length === 1 ? a[0] : S.union(...a));
    if (clipped.length) parts.push(S.inter(W(U(clipped)), hullS!));
    if (plain.length) parts.push(W(U(plain)));
    const free = lumenFree.body;
    if (!parts.length && !free.length) return null;
    const u = parts.length ? U(parts) : null;
    const carved = u && lumenBodyS ? S.subtract(u, lumenBodyS) : u;
    return free.length ? S.union(...(carved ? [carved] : []), W(U(free))) : carved;
  };

  /** The solids and lumen walls of a layer, not carved. */
  const solidOf = (id: LayerId): SdfNode | null => {
    const parts: SdfNode[] = [...solids[id]];
    if (id === 'body' && hull) parts.push(S.subtract(hull, S.tag(S.offset(hull, -SKIN_T), 'subcutis')));
    for (const s of systems) if (s.wallLayer === id) parts.push(wallOf(s));
    return parts.length === 1 ? parts[0] : parts.length ? S.union(...parts) : null;
  };

  const layerNode = (id: LayerId): SdfNode | null => {
    const parts = solids[id];
    if (id === 'glass') return parts.length ? S.union(...parts) : null;
    const u = solidOf(id), free = lumenFree[id];
    if (!u && !free.length) return null;
    const lum = id === 'body' ? lumenBody : id === 'skeleton' ? lumenBone : lumenSolid;
    const carved = u && lum ? S.subtract(u, lum) : u;
    return free.length ? S.union(...(carved ? [carved] : []), ...free) : carved;
  };

  const comp = (n: SdfNode | null) => (n ? compile(n, resolver, { defaultTissue: 'default' }) : null);

  const layers = {} as Record<LayerId, CompiledLayer>;
  for (const id of LAYERS) {
    let root = comp(scan ? layerNodeS(id) : layerNode(id));
    if (root && opts.optimize !== false) root = simplifyIntersections(root);
    const geo = root ? geometryOnly(root) : null;
    layers[id] = {
      id, root, geo, solid: id !== 'glass',
      leaves: root ? countLeaves(root) : 0, geoLeaves: geo === root ? (root ? countLeaves(root) : 0) : geo ? countLeaves(geo) : 0,
    };
  }
  const hullC = comp(hullS);

  const footprints: ModuleFootprint[] = outputs.map(({ mod, out }) => {
    const parts: SdfNode[] = [];
    for (const p of out.solids ?? []) parts.push(p.node);
    for (const m of out.membranes ?? []) parts.push(m);
    for (const s of out.lumens ?? []) parts.push(S.offset(s.node, s.wall));
    const lum = (out.lumens ?? []).map((s) => s.node);
    return {
      id: mod.id,
      node: comp(parts.length ? W(S.union(...parts)) : null),
      lumens: comp(lum.length ? W(S.union(...lum)) : null),
    };
  });

  // ── tissue channels ──
  const tissueChannels = new Float32Array(tissues.length * CH);
  const tissuePatterns = new Uint8Array(tissues.length);
  const tissueVary = new Float32Array(tissues.length * VARY);
  if (scan?.tissues) tissues.forEach((t, i) => { const o = scan.tissues![t.key]; if (o) tissues[i] = { ...t, ...o }; });
  tissues.forEach((t, i) => {
    const c = hexToLinear(t.color);
    tissueChannels.set([c[0], c[1], c[2], t.rough, t.wet, t.bump], i * CH);
    tissuePatterns[i] = t.pattern;
    if (t.vary) {
      const v = hexToLinear(t.vary.to);
      tissueVary.set([v[0] / Math.max(c[0], 1e-3), v[1] / Math.max(c[1], 1e-3), v[2] / Math.max(c[2], 1e-3), 1 / t.vary.size, t.vary.amount], i * VARY);
    }
  });

  if (missingT.size) warnings.push(`unknown tissues (rendered as default): ${[...missingT].join(', ')}`);
  if (missingL.size) warnings.push(`labels used but not defined: ${[...missingL].join(', ')}`);

  return {
    layers,
    hull: hullC,
    hullGeo: hullC ? geometryOnly(hullC) : null,
    lumens: comp(lumenS),
    lumenSystems: systems.map((s) => ({ id: s.id, name: s.name, module: s.module, wall: s.wall, wallLayer: s.wallLayer, root: comp(W(s.node))! })),
    tissues,
    tissueChannels,
    tissuePatterns,
    tissueVary,
    labels,
    // authored in P: the points are mapped to S once (exactly consistent with the warp's M)
    pois: map ? pois.map((p) => poiToScan(map, p, scan)) : pois,
    paths: map ? paths.map((p) => ({ ...p, points: p.points.map((q) => pointToScan(map, q)) })) : paths,
    footprints,
    warnings,
  };
}
