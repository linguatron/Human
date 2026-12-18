/**
 * Authoring helpers for the muscles module (layer 'muscles').
 *
 * A muscle is built as an intersection of cheap shapes (each one a SdfNode):
 *   flesh = smoothInter(K_EDGE, belly…, sector planes…, skin clip, ¬channels)
 * - the belly (ellipsoid / spindle / tube) gives the length, taper and the attachment ends;
 * - sector planes through a limb axis split the limb into neighbouring muscles with a small groove;
 * - the skin clip (a region of the body hull shrunk by INSET) makes the outer surface follow the skin
 *   1.5 mm below its 4 mm shell — no muscle can poke through the skin;
 * - ¬channels (the complement of capsules around nearby vessels and nerves) keeps the neurovascular
 *   bundles of the limbs free.
 * The smooth intersection rounds every edge, which also leaves a rounded groove between neighbours.
 * Muscles are authored for the LEFT side (+X) and mirrored as a whole (S.mirrorX).
 *
 * Every primitive inside a muscle is tagged with tissue 'muscle' (or 'tendon' / 'aponeurosis' for
 * the tendinous parts, outside the clip) and the whole muscle with its label.
 */
import type { SdfNode, V3, M3, FiberSpec, GridPrim, Box } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, norm, cross, dot, lerp, len, frame, frameY } from '../../../sdf/math';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { gridLeafBox } from '../../../sdf/grid';
import { getRestMap, hasRestMap } from '../../../sdf/restMap';

export { add, sub, mul, norm, cross, dot, lerp, len, frame, frameY };

/** Depth of the outer muscle surface under the skin surface (4 mm skin + 1.8 mm: ≥ 1 mm with margin). */
export const INSET = 0.0058;
/** Radius of the smooth intersection that rounds the edges of a muscle (and opens the grooves). */
export const K_EDGE = 0.0025;
/** Half-width of the gap left between neighbouring muscles of a sector partition. */
export const GAP = 0.0008;

export const MUSCLE = 'muscle';
/** Labels of the assembled geometry (the label-only copies name the individual muscles on top of them). */
export const GENERIC_MUSCLE = 'musc_skeletal_muscle';
export const GENERIC_TENDON = 'musc_tendon';
export const TENDON = 'tendon';
export const APONEUROSIS = 'aponeurosis';

const deg = Math.PI / 180;

/** Component of v orthogonal to unit u, normalised. */
export function ortho(v: V3, u: V3): V3 {
  return norm(sub(v, mul(u, dot(v, u))));
}

/** Rotation matrix (world→local) with local Y along `dir` and local Z as close to `zHint` as possible. */
export function frameYZ(dir: V3, zHint: V3): M3 {
  const ey = norm(dir);
  const ez = ortho(zHint, ey);
  const ex = cross(ey, ez);
  return frame(ex, ey, ez);
}

/**
 * Flattened spindle (ellipsoid) from a to b: `w` total width across, `t` total thickness along
 * `nHint` (orthogonalised to the axis). The ends are the ellipsoid tips at a and b (+ `over` beyond).
 */
export function spindle(a: V3, b: V3, w: number, t: number, nHint: V3, over = 0): SdfNode {
  const d = sub(b, a);
  const L = len(d) / 2 + over;
  return S.ellipsoid(lerp(a, b, 0.5), [w / 2, L, t / 2], { m: frameYZ(d, nHint), t: MUSCLE });
}

/** Round spindle (ellipsoid of revolution) from a to b with radius r at the middle. */
export function roundSpindle(a: V3, b: V3, r: number, over = 0): SdfNode {
  return spindle(a, b, 2 * r, 2 * r, ortho([0, 0, 1], norm(sub(b, a))), over);
}

/** Tendon (or aponeurosis strip) as a tapering tube through `pts`. */
export function tendon(pts: V3[], r: number | number[], tissue = TENDON, smooth = 0): SdfNode {
  return S.tube(pts, r, { t: tissue, smooth: pts.length > 2 && smooth > 0 ? smooth : undefined });
}

/** Flat tendon / aponeurosis plate: ellipsoid from a to b, `w` wide, `t` thick (normal ≈ nHint). */
export function flatTendon(a: V3, b: V3, w: number, t: number, nHint: V3, tissue = TENDON): SdfNode {
  const d = sub(b, a);
  return S.ellipsoid(lerp(a, b, 0.5), [w / 2, len(d) / 2, t / 2], { m: frameYZ(d, nHint), t: tissue });
}

// ───────────────────────── limb frames and sectors ─────────────────────────

/**
 * Limb segment frame: axis a → b (s = 0 … 1 along it), angle θ (degrees) around the axis measured
 * from `front` (θ = 0) towards `lateral` (θ = 90). For the left limbs front = +Z, lateral = +X.
 */
export interface LimbFrame {
  a: V3; b: V3; d: V3; length: number;
  e0: V3; e90: V3;
  /** Unit direction at angle θ (degrees), perpendicular to the axis. */
  dir(th: number): V3;
  /** Point at axial fraction s, angle θ, radius r. */
  at(s: number, th: number, r: number): V3;
  /** Axis point at fraction s. */
  ax(s: number): V3;
}

export function limbFrame(a: V3, b: V3, front: V3 = [0, 0, 1], lateral: V3 = [1, 0, 0]): LimbFrame {
  const d = norm(sub(b, a));
  const e0 = ortho(front, d);
  let e90 = ortho(lateral, d);
  e90 = ortho(e90, e0);
  const length = len(sub(b, a));
  const dir = (th: number): V3 => add(mul(e0, Math.cos(th * deg)), mul(e90, Math.sin(th * deg)));
  const ax = (s: number): V3 => add(a, mul(d, s * length));
  return { a, b, d, length, e0, e90, dir, ax, at: (s, th, r) => add(ax(s), mul(dir(th), r)) };
}

/**
 * Sector θ0 … θ1 (degrees, increasing towards `lateral`, span < 180°) around the limb axis as two
 * half-spaces through the axis, each pulled in by `gap` (half of the groove between neighbours).
 */
export function wedge(F: LimbFrame, th0: number, th1: number, gap = GAP): SdfNode[] {
  if (th1 - th0 >= 179.5) throw new Error(`wedge span ${th1 - th0}° ≥ 180°`);
  // solid where dot(p − a, u(θ0 + 90)) > gap and dot(p − a, u(θ1 − 90)) > gap
  const n0 = mul(F.dir(th0 + 90), -1), n1 = mul(F.dir(th1 - 90), -1);
  return [S.plane(n0, dot(F.a, n0) - gap), S.plane(n1, dot(F.a, n1) - gap)];
}

/** Half-space through point p, solid on the side opposite to n (dot(x − p, n) < −gap). */
export function halfSpace(n: V3, p: V3, gap = 0): SdfNode {
  const nn = norm(n);
  return S.plane(nn, dot(nn, p) - gap);
}

/**
 * Ellipsoid spanning s0 … s1 along a limb axis, centred `off` metres from the axis towards θc,
 * radius R across: the belly of a sector muscle (the clip and the wedge trim it to shape).
 */
export function axisBelly(F: LimbFrame, s0: number, s1: number, R: number, thc = 0, off = 0, Rz?: number): SdfNode {
  const a = add(F.ax(s0), mul(F.dir(thc), off)), b = add(F.ax(s1), mul(F.dir(thc), off));
  return spindle(a, b, 2 * R, 2 * (Rz ?? R), F.dir(thc));
}

/** Round cone around the limb axis between s0 and s1 (radii r0, r1): radial split of deep / superficial. */
export function axisCone(F: LimbFrame, s0: number, s1: number, r0: number, r1: number): SdfNode {
  return S.cone(F.ax(s0), F.ax(s1), r0, r1);
}

// ───────────────────────── channels (neurovascular corridors) ─────────────────────────

/** Capsule segment of a corridor (radius already includes the vessel / nerve and clearance). */
export interface Seg { a: V3; b: V3; r: number }

/** Box of a set of points grown by `m`. */
export function boxOf(pts: V3[], m: number): [number, number, number, number, number, number] {
  const b: [number, number, number, number, number, number] = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (const p of pts) for (let i = 0; i < 3; i++) { b[i] = Math.min(b[i], p[i] - m); b[i + 3] = Math.max(b[i + 3], p[i] + m); }
  return b;
}

function segNearBox(s: Seg, b: number[]): boolean {
  const lo = [Math.min(s.a[0], s.b[0]) - s.r, Math.min(s.a[1], s.b[1]) - s.r, Math.min(s.a[2], s.b[2]) - s.r];
  const hi = [Math.max(s.a[0], s.b[0]) + s.r, Math.max(s.a[1], s.b[1]) + s.r, Math.max(s.a[2], s.b[2]) + s.r];
  for (let i = 0; i < 3; i++) if (hi[i] < b[i] || lo[i] > b[i + 3]) return false;
  return true;
}

/** Boxes of the pieces of a node: one per union member (recursively), one for an intersection. */
export function nodeBoxes(n: SdfNode): number[][] {
  const o = n as unknown as { op?: string; ch?: SdfNode[] };
  if (o.op === 'union') return o.ch!.flatMap(nodeBoxes);
  if (o.op === 'tag') return nodeBoxes((n as unknown as { ch: SdfNode }).ch);
  const b = nodeBox(n);
  return b ? [b] : [];
}

/**
 * Union of the corridor capsules that reach into any of the boxes (null when none). With `vol` (the
 * volume the capsules will be carved from) only the capsules that come within `margin` of it (the
 * smooth intersection blends them in up to K_EDGE away) are kept:
 * the capsule axis is sampled every 2 mm and tested against the compiled volume (exact distances or
 * lower bounds, so no capsule that touches the volume is dropped).
 */
export function channelsNear(segs: Seg[], boxes: number[] | number[][], vol?: SdfNode, margin = K_EDGE + 0.001): SdfNode | null {
  const bs = (typeof boxes[0] === 'number' ? [boxes] : boxes) as number[][];
  let near = segs.filter((s) => bs.some((b) => segNearBox(s, b)));
  if (vol && near.length) {
    const c = compile(vol, { tissue: () => 0, label: () => 0 });
    near = near.filter((s) => {
      const L = len(sub(s.b, s.a)), n = Math.max(1, Math.ceil(L / 0.002));
      for (let i = 0; i <= n; i++) {
        const p = lerp(s.a, s.b, i / n);
        if (evalD(c, p[0], p[1], p[2]) < s.r + margin + L / n) return true;
      }
      return false;
    });
  }
  if (!near.length) return null;
  const caps = near.map((s) => S.capsule(s.a, s.b, s.r));
  return caps.length === 1 ? caps[0] : S.union(...caps);
}

/** Corridor segments along a (smoothed) polyline with per-point radii. */
export function segsAlong(pts: V3[], r: number[] | number, tol = 0.0025): Seg[] {
  const R = typeof r === 'number' ? pts.map(() => r) : r;
  // Douglas–Peucker: drop points within `tol` of the chord (the capsules grow by tol to cover them)
  const keep = new Array<boolean>(pts.length).fill(false);
  keep[0] = keep[pts.length - 1] = true;
  const rec = (i0: number, i1: number) => {
    let best = -1, dmax = tol;
    const a = pts[i0], ab = sub(pts[i1], a), L2 = dot(ab, ab) || 1e-12;
    for (let i = i0 + 1; i < i1; i++) {
      const t = Math.min(1, Math.max(0, dot(sub(pts[i], a), ab) / L2));
      const d = len(sub(pts[i], add(a, mul(ab, t))));
      if (d > dmax) { dmax = d; best = i; }
    }
    if (best >= 0) { keep[best] = true; rec(i0, best); rec(best, i1); }
  };
  rec(0, pts.length - 1);
  const out: Seg[] = [];
  let prev = 0;
  for (let i = 1; i < pts.length; i++) {
    if (!keep[i]) continue;
    let rmax = 0;
    for (let j = prev; j <= i; j++) rmax = Math.max(rmax, R[j]);
    out.push({ a: pts[prev], b: pts[i], r: rmax + tol });
    prev = i;
  }
  return out;
}

// ───────────────────────── muscle assembly ─────────────────────────

/**
 * One muscle of a group. Its geometry (`geom`, intersected; belly first) is merged with the other
 * muscles of the group and clipped once (assemble()); its name comes from a label-only copy of its
 * own volume (geom ∩ labelParts) — label-only subtrees are skipped by meshing and collisions and only
 * name the surface (sdf/build.ts labelOnly), so the per-muscle cost is a few primitives.
 */
export interface MPart {
  label: string;
  geom: SdfNode[];
  /** The bounded body of the muscle (its belly): the label copy uses it instead of the whole geom. */
  core?: SdfNode;
  /** Extra intersected parts for the label copy only (e.g. outside a split cone, out of a covering muscle). */
  labelParts?: SdfNode[];
  /** Tendinous parts (primitives with tissue 'tendon' / 'aponeurosis'), named after the muscle. */
  tendons?: SdfNode[];
  /** Smooth-intersection radius of geom. */
  k?: number;
  /**
   * Muscle-fibre direction of the fleshy part (sdf/build.ts fiber(); default 'each': every leaf along
   * its own axis — the bellies, spindles and fascicles are laid along the fibres, belly first; the
   * planes and clips that trim them have none and show the fibres of what they clip).
   */
  fb?: FiberSpec;
  /** Fibre direction of the tendons (default 'each': along each tendon / plate). */
  tendonFb?: FiberSpec;
  /**
   * The bed this muscle lies on (e.g. the rib cage near it, floorNear()): carved from its fleshy part
   * with the rounding FLOOR_K, outside its fibre tag — a fibreless clip, whose surface shows the fibres
   * of the muscle (inside the tag every leaf of the bed would bring a fibre record of its own, and the
   * records of the bed and of the muscle alternated in patches on its face).
   */
  bed?: SdfNode;
}

export function muscle(label: string, geom: SdfNode[], o: { labelParts?: SdfNode[]; tendons?: SdfNode[]; k?: number; core?: SdfNode; fb?: FiberSpec; tendonFb?: FiberSpec; bed?: SdfNode } = {}): MPart {
  return { label, geom, ...o };
}

/** Label-copy inflation (the copy wins the label inside its own muscle; meshing skips it). */
export const LABEL_EPS = 0.0003;

/**
 * Envelope of a part (its core, or its geometry, grown by `grow`). For label carving of the muscles
 * under it (labelParts / under: S.neg(env)) keep grow = 0: the region it takes from their copies is then
 * exactly the one its own copy names (a larger envelope left a shell around it named by neither: the
 * generic «Скелетная мышца»).
 */
export function envOf(p: MPart, grow = 0): SdfNode {
  if (p.core) return S.offset(p.core, grow);
  return S.offset(p.geom.length > 1 ? S.inter(...p.geom) : p.geom[0], grow);
}

/**
 * Rounding of the floor (assemble() `floor`): small, so a sheet thinned to a few millimetres between its
 * band under the skin and the bones it lies on keeps its thickness (a smooth intersection removes a
 * layer thinner than about half its radius).
 */
export const FLOOR_K = 0.0010;

/**
 * A group's copy of its floor keeps only the parts of it within this distance of the group's box: the
 * parts beyond it lie farther than that from every point of the group, where the floor changes nothing
 * (no muscle of a floored group is thicker than 2 × (FLOOR_REACH − FLOOR_K)).
 */
export const FLOOR_REACH = 0.030;

/** The floor of a group, pruned to its box (null: none of it near). */
export function floorNear(floor: SdfNode, box: number[]): SdfNode | null {
  return pruneNode(floor, box, FLOOR_REACH);
}

/** Options of assemble(). */
export interface AssembleOpts {
  /** Skin region clip (skinClip() / band()). */
  clip?: SdfNode | null;
  /** Neurovascular corridors: the capsules near the group are carved from it. */
  segs?: Seg[];
  /** Keep-out volumes carved from the fleshy parts and the tendons (with the group's rounding `k`). */
  carve?: SdfNode[];
  /** Smooth-intersection radius of the clip (default K_EDGE). */
  k?: number;
  tendonClip?: SdfNode;
  /**
   * The bed the fleshy parts lie on (e.g. keepouts.ts ribCageKeepout()): carved after the clip with the
   * small rounding FLOOR_K instead of `k`, so a sheet pressed between the skin and the bones thins down
   * instead of being eaten by the rounding of its band.
   */
  floor?: SdfNode;
}

/**
 * Assemble a group of muscles: one geometry node (union of the parts, clipped by the skin region
 * pruned to the group, minus the neurovascular corridors near it) tagged 'muscle', the tendons
 * clipped and tagged with their tissue, and one label-only copy per muscle and per tendon.
 */
export function assemble(parts: MPart[], o: AssembleOpts = {}): SdfNode[] {
  const out: SdfNode[] = [];
  const raw = parts.map((p) => (!p.geom.length ? null : p.geom.length > 1 ? S.smoothInter(p.k ?? K_EDGE, ...p.geom) : p.geom[0]));
  const vols = raw.map((v, i) => {
    if (!v) return null;
    const f = S.fiber(v, parts[i].fb ?? 'each'), b = parts[i].bed;
    return b ? S.smoothInter(FLOOR_K, f, S.neg(b)) : f;
  });
  const fleshy = vols.filter((v): v is SdfNode => !!v);
  // (the group's floor near it: the names stop at it too)
  let labelFloor: SdfNode | null = null;
  if (fleshy.length) {
    const union = fleshy.length === 1 ? fleshy[0] : S.union(...fleshy);
    const box = nodeBox(union) ?? partsBox(parts.flatMap((p) => p.geom));
    const ch: SdfNode[] = [union];
    let inside = true;
    if (o.clip && box) {
      const c = pruneNode(o.clip, box, PRUNE_SAFETY);
      if (c) ch.push(c); else inside = false; // the group lies outside its skin region
    }
    const carve = [...(o.carve ?? [])];
    // (corridors tested against the clipped volume: a band keeps only a thin layer of a sheet's footprint)
    let chan: SdfNode | null = null;
    if (o.segs && box) { chan = channelsNear(o.segs, fleshy.flatMap(nodeBoxes), ch.length > 1 ? S.inter(...ch) : union); if (chan) carve.push(chan); }
    if (carve.length) ch.push(S.neg(carve.length === 1 ? carve[0] : S.union(...carve)));
    if (inside) {
      const k = o.k ?? K_EDGE;
      const g = ch.length > 1 ? S.smoothInter(k, ...ch) : ch[0];
      const fl = o.floor && box ? floorNear(o.floor, box) : null;
      labelFloor = fl;
      const n = S.tag(fl ? S.smoothInter(FLOOR_K, g, S.neg(fl)) : g, MUSCLE, GENERIC_MUSCLE);
      if (o.clip && box && SHARED_CLIPS.has(o.clip)) PENDING.set(n, { geom: union, clip: o.clip, k, t: MUSCLE, l: GENERIC_MUSCLE, box, chan, keep: o.carve ?? [], floor: o.floor ?? null });
      out.push(n);
    }
  }
  // tendons by tissue, clipped once per tissue
  const byTissue = new Map<string, SdfNode[]>();
  for (const p of parts) for (const t of p.tendons ?? []) {
    const tissue = (t as { t?: string }).t ?? TENDON;
    byTissue.set(tissue, [...(byTissue.get(tissue) ?? []), S.fiber(t, p.tendonFb ?? 'each')]);
  }
  // (tendonClip: the tendons' own clip, e.g. the band of the sheets with its outer face a little
  // deeper — a tendinous sheet under the muscles of its band where they overlap it, instead of sharing
  // their outer surface)
  const tclip = o.tendonClip ?? o.clip;
  for (const [tissue, all] of byTissue) {
    // tendons that stay clear of the clip surface (deep ones) need no clip: only the others share it
    const deep: SdfNode[] = [], ts: SdfNode[] = [];
    if (tclip) for (const t of all) (clearOfClip(t, tclip) ? deep : ts).push(t);
    else ts.push(...all);
    if (deep.length) {
      const du = deep.length === 1 ? deep[0] : S.union(...deep);
      const keep = [...(o.carve ?? [])];
      if (o.segs) { const cc = channelsNear(o.segs, deep.flatMap(nodeBoxes), du); if (cc) keep.push(cc); }
      out.push(S.tag(keep.length ? S.smoothInter(0.0012, du, S.neg(keep.length === 1 ? keep[0] : S.union(...keep))) : du, tissue, GENERIC_TENDON));
    }
    if (!ts.length) continue;
    const u = ts.length === 1 ? ts[0] : S.union(...ts);
    const tb = nodeBox(u);
    const ch: SdfNode[] = [u];
    const c = tclip && tb ? pruneNode(tclip, tb, PRUNE_SAFETY) : null;
    if (c) ch.push(c);
    // tendons keep clear of the corridors too (only the capsules near each tendon)
    const keep = [...(o.carve ?? [])];
    const cc = o.segs ? channelsNear(o.segs, ts.flatMap(nodeBoxes), u) : null;
    if (cc) keep.push(cc);
    if (keep.length) ch.push(S.neg(keep.length === 1 ? keep[0] : S.union(...keep)));
    const n = S.tag(ch.length > 1 ? S.smoothInter(0.0012, ...ch) : u, tissue, GENERIC_TENDON);
    if (c && tb && SHARED_CLIPS.has(tclip!)) PENDING.set(n, { geom: u, clip: tclip!, k: 0.0012, t: tissue, l: GENERIC_TENDON, box: tb, chan: cc, keep: o.carve ?? [], floor: null });
    out.push(n);
  }
  // names: label-only copies (they carry the tissue of the surface they name)
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i], v = vols[i];
    if (v) {
      const lp = [...(p.labelParts ?? []), ...(labelFloor ? [S.neg(labelFloor)] : [])];
      const c = p.core ?? (p.bed ? S.smoothInter(FLOOR_K, raw[i]!, S.neg(p.bed)) : raw[i]!);
      out.push(S.labelOnly(S.tag(S.offset(lp.length ? S.inter(c, ...lp) : c, LABEL_EPS), MUSCLE, p.label)));
    }
    // (a part without fleshy geometry applies its labelParts to its tendons' copies: e.g. the fascia
    // under the muscles of its band yields their names to them)
    const tlp = !v && p.labelParts?.length ? p.labelParts : null;
    for (const t of p.tendons ?? []) {
      const tc = S.offset(t, LABEL_EPS * 2);
      out.push(S.labelOnly(S.tag(tlp ? S.inter(tc, ...tlp) : tc, (t as { t?: string }).t ?? TENDON, p.label)));
    }
  }
  return out;
}

/**
 * Whether a tendon lies wholly inside its clip: no point within 0.6 mm of it (a 1.2 mm grid over its box;
 * tendons are ≥ 2 mm thick) is less than INSET − 0.2 mm under the skin region, so the tendon stays ≥ 5 mm
 * under the skin (1 mm under the 4 mm skin shell) without the clip. Such a tendon is left unclipped (it
 * only loses the 1.2 mm rounding where it would touch the clip). Corridor carving is unaffected.
 */
function clearOfClip(t: SdfNode, clip: SdfNode): boolean {
  const b = nodeBox(t);
  if (!b) return false;
  const pc = pruneNode(clip, b, PRUNE_SAFETY);
  if (!pc) return false;
  const R = { tissue: () => 0, label: () => 0 };
  const ct = compile(t, R), cc = compile(pc, R);
  const h = 0.0012;
  for (let x = b[0]; x <= b[3]; x += h)
    for (let y = b[1]; y <= b[4]; y += h)
      for (let z = b[2]; z <= b[5]; z += h)
        if (evalD(ct, x, y, z) < h / 2 && evalD(cc, x, y, z) > 0.0002) return false;
  return true;
}

/**
 * A tendon primitive (with its own tissue) kept under the skin clip: the clipped surface keeps the
 * tendon's tissue. Nodes that are not primitives (already assembled parts) are returned unchanged.
 */
export function clipTendon(t: SdfNode, clip: SdfNode): SdfNode {
  const tissue = (t as { t?: string }).t;
  if ('op' in t || !tissue) return t;
  const b = nodeBox(t);
  const c = b ? pruneNode(clip, b, PRUNE_SAFETY) : clip;
  return c ? S.tag(S.smoothInter(0.0012, t, c), tissue) : t;
}

/** Box of the intersection of the bounded parts (null if none is bounded). */
export function partsBox(parts: SdfNode[]): number[] | null {
  let b: number[] | null = null;
  for (const p of parts) {
    const pb = nodeBox(p);
    if (pb) b = b ? [Math.max(b[0], pb[0]), Math.max(b[1], pb[1]), Math.max(b[2], pb[2]), Math.min(b[3], pb[3]), Math.min(b[4], pb[4]), Math.min(b[5], pb[5])] : pb;
  }
  return b;
}

/** Values of a skin clip above this level do not shape the muscles (edge rounding K_EDGE + 1 mm). */
export const PRUNE_SAFETY = K_EDGE + 0.001;
/** Slack for approximate primitive distances (ellipsoids) in the pruning test. */
const PRUNE_SLACK = 0.003;

function boxGap(a: number[], b: number[]): number {
  let g = 0;
  for (let i = 0; i < 3; i++) g = Math.max(g, a[i] - b[i + 3], b[i] - a[i + 3]);
  return g;
}

/**
 * SdfNode-level pruning of a skin clip for one group's box q, exact wherever the node's value is
 * ≤ `lvl` inside q (the clip only matters up to PRUNE_SAFETY above its zero level). A union member
 * whose value on q certainly exceeds lvl + k (its box gap) cannot change the union there; the members
 * of a smooth union matter up to lvl + k/4 (smin ≥ min − k/4); offsets shift the level. Label-only
 * copies (tag with `lo`) are removed. Returns null when nothing reaches q (value > lvl on all of q).
 */
export function pruneNode(n: SdfNode, q: number[], lvl: number, kParent = 0): SdfNode | null {
  if (!('op' in n)) {
    const b = nodeBox(n);
    return b && boxGap(b, q) > Math.max(lvl, 0) + kParent + PRUNE_SLACK ? null : n;
  }
  const o = n as unknown as { op: string; ch: SdfNode | SdfNode[]; a: SdfNode; b: SdfNode; k?: number; r?: number; lo?: string };
  switch (o.op) {
    case 'union': {
      const k = o.k ?? 0;
      const ch = (o.ch as SdfNode[]).map((c) => pruneNode(c, q, lvl + k / 4, k)).filter((c): c is SdfNode => !!c);
      if (!ch.length) return null;
      if (ch.length === 1) return ch[0];
      return { ...(n as object), ch } as SdfNode;
    }
    case 'inter': {
      const ch: SdfNode[] = [];
      for (const c of o.ch as SdfNode[]) {
        const pc = pruneNode(c, q, lvl, kParent);
        if (!pc) return null;
        ch.push(pc);
      }
      return { ...(n as object), ch } as SdfNode;
    }
    case 'sub': {
      const a = pruneNode(o.a, q, lvl, kParent);
      if (!a) return null;
      const bb = nodeBox(o.b);
      return bb && boxGap(bb, q) > 0.03 ? a : ({ ...(n as object), a } as SdfNode);
    }
    case 'offset': {
      const c = pruneNode(o.ch as SdfNode, q, lvl + (o.r ?? 0), kParent);
      return c ? ({ ...(n as object), ch: c } as SdfNode) : null;
    }
    case 'shell': {
      // |c| − t ≤ lvl only where c ≤ lvl + t
      const c = pruneNode(o.ch as SdfNode, q, lvl + ((n as unknown as { t: number }).t ?? 0), kParent);
      return c ? ({ ...(n as object), ch: c } as SdfNode) : null;
    }
    case 'tag': {
      if (o.lo) return null;
      const c = pruneNode(o.ch as SdfNode, q, lvl, kParent);
      return c ? ({ ...(n as object), ch: c } as SdfNode) : null;
    }
    default: return n;
  }
}

/**
 * Band of a skin region from d0 to d1 metres under its surface (d0 ≥ INSET): the bed of the broad flat
 * muscles. Used as the clip of a group of sheet() parts, it gives them their outer surface (parallel to
 * the skin) and their thickness with a single copy of the region.
 */
export function band(region: SdfNode, d0: number, d1: number): SdfNode {
  return sharedClip(region, `b${d0},${d1}`, () => S.shell(S.offset(region, -(d0 + d1) / 2), (d1 - d0) / 2));
}

/**
 * Broad flat muscle (pectoralis major, obliques, trapezius, latissimus, gluteus maximus): its footprint
 * on the band (assemble() clip = band()) is the smooth union of tubes of radius `r` along its fibre
 * rays (points in the band, origin → insertion), so the sheet is continuous between the rays and its
 * borders are rounded; the band itself gives the thickness. The label copy is the footprint.
 */
export function sheet(label: string, rays: V3[][], r: number | number[], o: { k?: number; tendons?: SdfNode[]; rayFb?: (FiberSpec | undefined)[] } = {}): MPart {
  const R = typeof r === 'number' ? rays.map(() => r) : r;
  // (fibres along the rays: 'each' tube along its polyline; rayFb overrides a ray, e.g. a closing ray
  // along the origin line that is not a fibre)
  const tubes = rays.map((pts, i) => {
    const t = pts.length === 2 ? S.capsule(pts[0], pts[1], R[i]) : S.tube(pts, R[i]);
    const f = o.rayFb?.[i];
    return f ? S.fiber(t, f) : t;
  });
  const fp = tubes.length === 1 ? tubes[0] : S.smooth(o.k ?? 0.012, ...tubes);
  return muscle(label, [fp], { core: fp, tendons: o.tendons, fb: 'each' });
}

/**
 * Broad flat muscle with a convex outline: `poly` (points in its band, in order around the outline) cut
 * out of the band by one half-space per edge — through the edge and the skin normal at its middle,
 * pulled in by GAP — and by the box of the outline grown by `margin`. Better than sheet() where the
 * fibres fan out widely (no gaps between rays). The label copy is the same prism.
 */
export function sheetPoly(label: string, poly: V3[], normal: (p: V3) => V3, o: { margin?: number; extra?: SdfNode[]; tendons?: SdfNode[]; fb: FiberSpec }): MPart {
  const c = poly.reduce<V3>((a, p) => add(a, mul(p, 1 / poly.length)), [0, 0, 0]);
  const planes = poly.map((a, i) => {
    const b = poly[(i + 1) % poly.length];
    let m = norm(cross(sub(b, a), normal(lerp(a, b, 0.5))));
    if (dot(sub(c, a), m) > 0) m = mul(m, -1);
    return halfSpace(m, a, GAP);
  });
  const bx = boxOf(poly, o.margin ?? 0.025);
  const box = S.box([(bx[0] + bx[3]) / 2, (bx[1] + bx[4]) / 2, (bx[2] + bx[5]) / 2], [(bx[3] - bx[0]) / 2, (bx[4] - bx[1]) / 2, (bx[5] - bx[2]) / 2]);
  const geom = [box, ...planes, ...(o.extra ?? [])];
  // (the prism has no fibre axis of its own: `fb` is required — a fan to the insertion or a direction)
  return muscle(label, geom, { core: S.inter(...geom), tendons: o.tendons, fb: o.fb });
}

/**
 * Apex of a fan of fibres (S.fan) for a muscle converging on `insertion`: the insertion moved `d` metres
 * further from the muscle (the centroid of `from`), so the fleshy part never reaches the fan's centre,
 * where the fibre relief would crowd into noise.
 */
export function fanApex(insertion: V3, from: V3[], d: number): V3 {
  const c = from.reduce<V3>((a, p) => add(a, mul(p, 1 / from.length)), [0, 0, 0]);
  return add(insertion, mul(norm(sub(insertion, c)), d));
}

/** Skin clip of a hull region: the region shrunk by INSET (+ extra). */
export function skinClip(region: SdfNode, extra = 0): SdfNode {
  return sharedClip(region, `c${extra}`, () => S.offset(region, -(INSET + extra)));
}

// ───────────────────────── shared skin clips ─────────────────────────
//
// Every group used to carry its own copy of its skin clip (pruned to the group's box): where groups
// meet — and along the midline, where both mirrored halves of a group are evaluated — the mesher
// evaluated the same region several times per sample. The groups clipped by the same clip node are now
// pooled under ONE copy of it (sharedClips(), muscles.ts), and the regions symmetric about x = 0 (the
// trunk, the whole hull) clip the mirrored pair of a pool once. assemble() still returns the clipped
// groups (usable as they are); the pooled form is recorded beside them (PENDING).

/** Clip nodes made by skinClip() / band(): one per region and depth (pooled by node identity). */
const SHARED_CLIPS = new WeakSet<SdfNode>();
const CLIP_MEMO = new WeakMap<SdfNode, Map<string, SdfNode>>();
/** Regions symmetric about x = 0 (skin.ts: the trunk and the whole hull). */
const SYMMETRIC = new WeakSet<SdfNode>();

function sharedClip(region: SdfNode, key: string, make: () => SdfNode): SdfNode {
  let m = CLIP_MEMO.get(region);
  if (!m) CLIP_MEMO.set(region, (m = new Map()));
  let c = m.get(key);
  if (!c) {
    c = make();
    m.set(key, c);
    SHARED_CLIPS.add(c);
    if (SYMMETRIC.has(region)) SYMMETRIC.add(c);
  }
  return c;
}

/** Declare a skin region symmetric about x = 0 (its clips may clip a mirrored pair at once). */
export function markSymmetric(region: SdfNode): SdfNode {
  SYMMETRIC.add(region);
  return region;
}

/**
 * A clipped group (assemble()): its geometry before the clip, the clip, and what is carved after the
 * clip — the corridor capsules near the group (`chan`) and its keep-out volumes (`keep`).
 */
interface Pending {
  geom: SdfNode; clip: SdfNode; k: number; t: string; l: string; box: number[];
  chan: SdfNode | null; keep: SdfNode[];
  /** The bed carved after the clip with FLOOR_K (assemble() `floor`). */
  floor: SdfNode | null;
}
const PENDING = new WeakMap<SdfNode, Pending>();

const boxUnion = (a: number[], b: number[]): number[] =>
  [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.min(a[2], b[2]), Math.max(a[3], b[3]), Math.max(a[4], b[4]), Math.max(a[5], b[5])];

/**
 * One solid of the layer from assembled LEFT-side nodes (mirrored with S.bilateral when `mirror`):
 * the clipped groups that share a clip node, rounding, tissue, label, keep-out volumes and floor are
 * pooled under one copy of the clip, pruned to the pool's box, and the union of their corridor capsules
 * is carved after it (then the floor, with FLOOR_K); pools of a symmetric clip are mirrored before the clip (one copy for both sides).
 * Exact: x ↦ smax(smax(x, clip), ¬carve) is monotone, so it maps min(a, b) to the min of the images;
 * and a group's capsules are all those within reach of it (channelsNear()), so the capsules a pool
 * adds from the other groups lie beyond the rounding radius of it and change nothing there.
 */
export function sharedClips(nodes: SdfNode[], mirror: boolean): SdfNode {
  const plain: SdfNode[] = [];
  const pools = new Map<string, Pending[]>();
  const ids = new Map<SdfNode, number>();
  for (const n of nodes) {
    const p = PENDING.get(n);
    if (!p) { plain.push(n); continue; }
    for (const n of [p.clip, ...p.keep]) if (!ids.has(n)) ids.set(n, ids.size);
    if (p.floor && !ids.has(p.floor)) ids.set(p.floor, ids.size);
    const key = `${[p.clip, ...p.keep].map((n) => ids.get(n)).join(',')}|${p.floor ? ids.get(p.floor) : '-'}|${p.k}|${p.t}|${p.l}`;
    const a = pools.get(key);
    if (a) a.push(p); else pools.set(key, [p]);
  }
  const mirrored: SdfNode[] = [];
  for (const ps of pools.values()) {
    const { clip, k, t, l, keep, floor } = ps[0];
    const sym = mirror && SYMMETRIC.has(clip);
    let box = ps.slice(1).reduce((b, p) => boxUnion(b, p.box), ps[0].box);
    if (sym) box = boxUnion(box, [-box[3], box[1], box[2], -box[0], box[4], box[5]]);
    const c = pruneNode(clip, box, PRUNE_SAFETY);
    if (!c) continue;
    const u = ps.length === 1 ? ps[0].geom : S.union(...ps.map((p) => p.geom));
    const cv = [...keep, ...ps.map((p) => p.chan).filter((x): x is SdfNode => !!x)];
    const cu = cv.length ? (cv.length === 1 ? cv[0] : S.union(...cv)) : null;
    const ch = [sym ? S.bilateral(u) : u, c];
    if (cu) ch.push(S.neg(sym ? S.bilateral(cu) : cu));
    let g = S.smoothInter(k, ...ch);
    const fl = floor ? floorNear(floor, box) : null;
    if (fl) g = S.smoothInter(FLOOR_K, g, S.neg(sym ? S.bilateral(fl) : fl));
    (sym ? mirrored : plain).push(S.tag(g, t, l));
  }
  const side = plain.length ? (plain.length === 1 ? plain[0] : S.union(...plain)) : null;
  const all = [...(side ? [mirror ? S.bilateral(side) : side] : []), ...mirrored];
  return all.length === 1 ? all[0] : S.union(...all);
}

/** Axis-aligned box of a node (prims exactly or conservatively; planes/neg: unbounded → null). */
export function nodeBox(n: SdfNode): number[] | null {
  const P = n as SdfNode & { k?: string };
  const fromPts = (pts: V3[], r: number) => boxOf(pts, r);
  if (!('op' in n)) {
    const p = n as unknown as Record<string, unknown>;
    switch (P.k) {
      case 'sphere': return fromPts([p.c as V3], p.r as number);
      case 'capsule': case 'cylinder': return fromPts([p.a as V3, p.b as V3], p.r as number);
      case 'cone': return fromPts([p.a as V3, p.b as V3], Math.max(p.ra as number, p.rb as number));
      case 'tube': return fromPts(p.pts as V3[], Math.max(...(p.r as number[])));
      case 'ellipsoid': case 'box': {
        const c = p.c as V3, r = (p.k === 'box' ? p.h : p.r) as V3, m = p.m as M3 | undefined;
        const round = (p.round as number | undefined) ?? 0;
        const h = [0, 0, 0];
        for (let i = 0; i < 3; i++) {
          // world axis i in local coordinates = column i of the world→local matrix
          h[i] = m ? Math.hypot(r[0] * m[i], r[1] * m[3 + i], r[2] * m[6 + i]) + (p.k === 'box' ? Math.abs(r[0] * m[i]) + Math.abs(r[1] * m[3 + i]) + Math.abs(r[2] * m[6 + i]) - Math.hypot(r[0] * m[i], r[1] * m[3 + i], r[2] * m[6 + i]) : 0) : r[i];
          h[i] += round;
        }
        return [c[0] - h[0], c[1] - h[1], c[2] - h[2], c[0] + h[0], c[1] + h[1], c[2] + h[2]];
      }
      // a sampled grid: its surface box, placed (null while its asset is not registered)
      case 'grid': return gridLeafBox(n as GridPrim);
      default: return null;
    }
  }
  const o = n as unknown as { op: string; ch?: SdfNode | SdfNode[]; a?: SdfNode; r?: number; t?: number };
  switch (o.op) {
    case 'union': {
      let b: number[] | null = null;
      for (const c of o.ch as SdfNode[]) {
        const cb = nodeBox(c);
        if (!cb) return null;
        b = b ? [Math.min(b[0], cb[0]), Math.min(b[1], cb[1]), Math.min(b[2], cb[2]), Math.max(b[3], cb[3]), Math.max(b[4], cb[4]), Math.max(b[5], cb[5])] : cb;
      }
      return b;
    }
    case 'inter': {
      let b: number[] | null = null;
      for (const c of o.ch as SdfNode[]) {
        const cb = nodeBox(c);
        if (!cb) continue;
        b = b ? [Math.max(b[0], cb[0]), Math.max(b[1], cb[1]), Math.max(b[2], cb[2]), Math.min(b[3], cb[3]), Math.min(b[4], cb[4]), Math.min(b[5], cb[5])] : cb;
      }
      return b;
    }
    case 'sub': return nodeBox(o.a as SdfNode);
    case 'offset': { const b = nodeBox(o.ch as SdfNode); const r = o.r ?? 0; return b && [b[0] - r, b[1] - r, b[2] - r, b[3] + r, b[4] + r, b[5] + r]; }
    case 'tag': case 'disp': return nodeBox(o.ch as SdfNode);
    // a warped (P-space) subtree: its box carried to S by the rest map (null while unregistered)
    case 'warp': {
      const b = nodeBox(o.ch as SdfNode), id = (o as unknown as { map: string }).map;
      return b && hasRestMap(id) ? getRestMap(id).toS(b as Box) : null;
    }
    default: return null;
  }
}
