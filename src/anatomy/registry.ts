/**
 * Assembles anatomy modules into compiled render/collision layers.
 *
 *   body     = (skinShell ∪ walls[body]) − allLumens,   skinShell = hull − inset(hull, SKIN_T)
 *   L        = (solids[L] ∪ walls[L]) − allLumens        for skeleton / organs / vessels / nervous / muscles
 *              ∪ solids that keep clear of the lumens (SolidPart.outsideLumens: not carved)
 *   glass    = ∪ membranes                                (not carved, not solid)
 *   wall(s)  = tag(offset(s.node, s.wall), s.wallTissue) [∩ hull if clipToHull]
 */
import type { SdfNode, CNode, COp, Box } from '../sdf/types';
import { isCPrim } from '../sdf/types';
import { compile, countLeaves } from '../sdf/compile';
import { prune } from '../sdf/prune';
import { geometryOnly } from '../sdf/geometry';
import { boxExpand, boxInter, boxEmpty } from '../sdf/math';
import * as S from '../sdf/build';
import { CH } from '../sdf/evalBatch';
import type {
  AnatomyModule, LabelDef, LayerId, LumenSystem, ModuleOutput, PathDef, Poi, TissueDef,
} from './types';
import { LAYERS } from './types';
import { TISSUES, hexToLinear } from './tissues';

export const SKIN_T = 0.004;
export const HULL_K = 0.003;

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
  lumenSystems: { id: string; name: string; module: string; wall: number; root: CNode }[];
  tissues: TissueDef[];
  /** Per tissue CH floats: linear r,g,b, rough, wet, bump. */
  tissueChannels: Float32Array;
  tissuePatterns: Uint8Array;
  /** labels[lid]; lid 0 = unknown. */
  labels: LabelDef[];
  pois: Poi[];
  paths: (PathDef & { module: string })[];
  footprints: ModuleFootprint[];
  warnings: string[];
}

export interface BuildOptions {
  /** Only build these module ids (for tools). */
  only?: string[];
  /** Post-compile simplification of hard intersections (default true; tools may disable to compare). */
  optimize?: boolean;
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
  const systems: (LumenSystem & { module: string })[] = [];
  const solids: Record<LayerId, SdfNode[]> = { body: [], skeleton: [], organs: [], vessels: [], nervous: [], glass: [], muscles: [] };
  /** Solids that keep clear of every lumen (SolidPart.outsideLumens): not carved by allLumens. */
  const lumenFree: Record<LayerId, SdfNode[]> = { body: [], skeleton: [], organs: [], vessels: [], nervous: [], glass: [], muscles: [] };
  const pois: Poi[] = [];
  const paths: (PathDef & { module: string })[] = [];
  for (const { mod, out } of outputs) {
    hullParts.push(...(out.hull ?? []));
    for (const s of out.lumens ?? []) systems.push({ ...s, module: mod.id });
    for (const p of out.solids ?? []) (p.outsideLumens ? lumenFree : solids)[p.layer].push(p.node);
    solids.glass.push(...(out.membranes ?? []));
    pois.push(...(out.pois ?? []));
    for (const p of out.paths ?? []) paths.push({ ...p, module: mod.id });
  }

  const hull: SdfNode | null = hullParts.length ? (hullParts.length === 1 ? hullParts[0] : S.smooth(HULL_K, ...hullParts)) : null;
  const lumenAll: SdfNode | null = systems.length ? S.union(...systems.map((s) => s.node)) : null;

  const wallOf = (s: LumenSystem): SdfNode => {
    const w = S.tag(S.offset(s.node, s.wall), s.wallTissue);
    return s.clipToHull && hull ? S.inter(w, hull) : w;
  };

  const layerNode = (id: LayerId): SdfNode | null => {
    const parts: SdfNode[] = [...solids[id]];
    if (id === 'glass') return parts.length ? S.union(...parts) : null;
    if (id === 'body' && hull) parts.push(S.subtract(hull, S.tag(S.offset(hull, -SKIN_T), 'subcutis')));
    for (const s of systems) if (s.wallLayer === id) parts.push(wallOf(s));
    const free = lumenFree[id];
    if (!parts.length && !free.length) return null;
    const u = parts.length === 1 ? parts[0] : parts.length ? S.union(...parts) : null;
    const carved = u && lumenAll ? S.subtract(u, lumenAll) : u;
    return free.length ? S.union(...(carved ? [carved] : []), ...free) : carved;
  };

  const comp = (n: SdfNode | null) => (n ? compile(n, resolver, { defaultTissue: 'default' }) : null);

  const layers = {} as Record<LayerId, CompiledLayer>;
  for (const id of LAYERS) {
    let root = comp(layerNode(id));
    if (root && opts.optimize !== false) root = simplifyIntersections(root);
    const geo = root ? geometryOnly(root) : null;
    layers[id] = {
      id, root, geo, solid: id !== 'glass',
      leaves: root ? countLeaves(root) : 0, geoLeaves: geo === root ? (root ? countLeaves(root) : 0) : geo ? countLeaves(geo) : 0,
    };
  }
  const hullC = comp(hull);

  const footprints: ModuleFootprint[] = outputs.map(({ mod, out }) => {
    const parts: SdfNode[] = [];
    for (const p of out.solids ?? []) parts.push(p.node);
    for (const m of out.membranes ?? []) parts.push(m);
    for (const s of out.lumens ?? []) parts.push(S.offset(s.node, s.wall));
    const lum = (out.lumens ?? []).map((s) => s.node);
    return {
      id: mod.id,
      node: comp(parts.length ? S.union(...parts) : null),
      lumens: comp(lum.length ? S.union(...lum) : null),
    };
  });

  // ── tissue channels ──
  const tissueChannels = new Float32Array(tissues.length * CH);
  const tissuePatterns = new Uint8Array(tissues.length);
  tissues.forEach((t, i) => {
    const c = hexToLinear(t.color);
    tissueChannels.set([c[0], c[1], c[2], t.rough, t.wet, t.bump], i * CH);
    tissuePatterns[i] = t.pattern;
  });

  if (missingT.size) warnings.push(`unknown tissues (rendered as default): ${[...missingT].join(', ')}`);
  if (missingL.size) warnings.push(`labels used but not defined: ${[...missingL].join(', ')}`);

  return {
    layers,
    hull: hullC,
    hullGeo: hullC ? geometryOnly(hullC) : null,
    lumens: comp(lumenAll),
    lumenSystems: systems.map((s) => ({ id: s.id, name: s.name, module: s.module, wall: s.wall, root: comp(s.node)! })),
    tissues,
    tissueChannels,
    tissuePatterns,
    labels,
    pois,
    paths,
    footprints,
    warnings,
  };
}
