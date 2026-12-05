/**
 * Anatomy module: Лимфатическая и иммунная система (lymphatic system).
 *
 * Thoracic duct (a flyable lumen, system 'lym_duct'): the cisterna chyli in front of L1–L2 to the right
 * of the aorta → through the aortic hiatus (it pierces the posterior diaphragm just right of the aorta,
 * whose corridor and crura leave no room) → up the posterior mediastinum on the vertebral bodies
 * between the aorta and the right lung → to the left behind the oesophagus at T3–T4 → arch over the
 * pleural cupola behind the carotid sheath → left venous angle (LUMEN_CONNECTIONS: lymphatic ↔ cardio;
 * the duct opens into no other lumen). Valves are glass membranes (two cusps each).
 * Solid parts (geometry baked by ./gen.ts into ./placed.ts against the built anatomy, every surface
 * point ≥ CLEARANCE from other modules): lymph node groups (organs layer, bean-shaped), the thymus
 * (organs), the trunks, the right lymphatic duct and the chains of vessels between nodes (vessels layer),
 * the superficial collectors of the limbs (organs layer: see buildLymphatic).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { frame } from '../../../sdf/math';
import type { AnatomyModule, LumenSystem, ModuleOutput, SolidPart, TissueDef } from '../../types';
import { PATTERNS } from '../../tissues';
import { LYMPH_LABELS } from './labels';
import { LYMPH_POIS, LYMPH_PATHS } from './pois';
import { DUCT, CISTERNA, VALVES, NODES, TUBES, THYMUS, type PlacedEll } from './placed';

/**
 * Wall of the thoracic duct (lumen r 1.25–1.7 mm, cisterna up to 2.1 mm): as thin as the thinnest wall
 * of the other lumens (1 mm) — a thinner one would lower the LOD's wall-thickening threshold everywhere.
 */
export const DUCT_WALL = 0.001;

/**
 * Smoothing of the thymus parts into two lobes. gen.ts fits the parts CLEARANCE + 0.375·K away from the
 * neighbours: between the thin plates the smooth union swells by more than K/4 (measured on the final
 * surface by the thymus stage).
 */
export const THYMUS_K = 0.004;

export const LYMPH_TISSUES: TissueDef[] = [
  { key: 'lymph_vessel', name: 'Стенка лимфатического сосуда', color: '#b9d58a', rough: 0.35, wet: 0.6, bump: 0.15, pattern: PATTERNS.smooth },
  { key: 'lymph_lining', name: 'Внутренняя оболочка лимфатического протока', color: '#efe8cf', rough: 0.22, wet: 0.9, bump: 0.2, pattern: PATTERNS.mucosa },
  { key: 'lymph_node', name: 'Лимфатический узел', color: '#86ab62', rough: 0.4, wet: 0.55, bump: 0.35, pattern: PATTERNS.glandular },
  { key: 'thymus', name: 'Вилочковая железа (тимус)', color: '#e6c58f', rough: 0.45, wet: 0.5, bump: 0.55, pattern: PATTERNS.glandular, micro: 'adipocytes' },
];

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const len = (a: V3): number => Math.hypot(a[0], a[1], a[2]);

/** Ellipsoid with semi-axes r along a, b, a×b. */
function ell(e: PlacedEll, t: string, l: string): SdfNode {
  return S.ellipsoid(e.c, e.r, { m: frame(e.a, e.b, cross(e.a, e.b)), t, l });
}

/** Bean-shaped lymph node: an ellipsoid with a shallow hilum on its −b side. */
function lymphNode(e: PlacedEll, l: string): SdfNode {
  const body = ell(e, 'lymph_node', l);
  if (e.r[0] < 0.0022) return body;
  const rr = 0.36 * e.r[0];
  return S.subtract(body, S.sphere(add(e.c, mul(e.b, -(e.r[1] + rr * 0.5))), rr), rr * 0.35);
}

/** A lymphatic valve: two thin cusps slanting downstream (along t) from the wall to the axis. */
function valve(c: V3, t: V3, u: V3, r: number): SdfNode {
  const w = norm(cross(t, u));
  const cusps: SdfNode[] = [];
  for (const k of [1, -1]) {
    const A = add(c, mul(u, k * r * 1.02));
    const B = add(add(c, mul(t, 0.75 * r)), mul(u, k * 0.05 * r));
    const e1 = norm(sub(B, A)), e3 = norm(cross(e1, w));
    cusps.push(S.box(mul(add(A, B), 0.5), [len(sub(B, A)) / 2, r * 1.05, 0.00015], { m: frame(e1, w, e3), t: 'valve', l: 'lym_duct_valve' }));
  }
  // trimmed to the lumen (the cusps do not reach into the wall)
  return S.inter(S.union(...cusps), S.capsule(add(c, mul(t, -r)), add(c, mul(t, 1.3 * r)), r * 0.97));
}

export function buildLymphatic(): ModuleOutput {
  // ── thoracic duct lumen: labelled pieces sharing their end points
  const pieces: SdfNode[] = [S.tube(CISTERNA.pts, CISTERNA.r, { t: 'lymph_lining', l: 'lym_cisterna' })];
  let from = 0;
  for (let i = 1; i <= DUCT.pts.length; i++) {
    if (i < DUCT.pts.length && DUCT.l[i] === DUCT.l[from]) continue;
    const end = Math.min(DUCT.pts.length - 1, i);
    pieces.push(S.tube(DUCT.pts.slice(from, end + 1), DUCT.r.slice(from, end + 1), { t: 'lymph_lining', l: DUCT.l[from] }));
    from = end;
  }
  const lumens: LumenSystem[] = [
    { id: 'lym_duct', name: 'Грудной проток', node: S.union(...pieces), wall: DUCT_WALL, wallLayer: 'vessels', wallTissue: 'lymph_vessel' },
  ];

  // Every solid is carved by the lumens like the other modules' parts (SolidPart.outsideLumens is NOT
  // used although they keep CLEARANCE from the lumens): an uncarved part turns the layer root from
  // "parts − lumens" into "(parts − lumens) ∪ part", and the mesher's wall thickening then classifies the
  // lumen subtraction (≈ 1 s per worker and layer on a cold start) and treats it as an open hollowing
  // instead of the lumen carving (meshing/thicken.ts: only the top-level subtraction is the carving).
  const solids: SolidPart[] = [];
  if (NODES.length) solids.push({ layer: 'organs', node: S.union(...NODES.map((n) => lymphNode(n, n.l))) });
  if (THYMUS.length) solids.push({ layer: 'organs', node: S.smooth(THYMUS_K, ...THYMUS.map((e) => ell(e, 'thymus', 'lym_thymus'))) });
  // The superficial collectors of the limbs go to the organs layer, which has nothing else in the limbs:
  // in the vessels layer, at coarse LOD cells (5–10 mm) their thin-solid inflation (meshing/inflate.ts)
  // merged them with the nearby arteries into pale sheets along the forearms and thighs. (Trunks that
  // open into the duct or a vein — `carve` — rely on the lumens cutting their ends open.)
  const limb = (t: (typeof TUBES)[number]) => t.l === 'lym_superficial_vessels';
  const trunks = TUBES.filter((t) => !limb(t)), limbs = TUBES.filter(limb);
  const tube = (t: (typeof TUBES)[number]) => S.tube(t.pts, t.r, { t: 'lymph_vessel', l: t.l, ...(t.beads ? { ringAmp: t.beads, ringPeriod: 0.006 } : {}) });
  if (trunks.length) solids.push({ layer: 'vessels', node: S.union(...trunks.map(tube)) });
  if (limbs.length) solids.push({ layer: 'organs', node: S.union(...limbs.map(tube)) });

  return {
    lumens,
    solids,
    membranes: VALVES.length ? [S.union(...VALVES.map((v) => valve(v.c, v.t, v.u, v.r)))] : [],
    labels: LYMPH_LABELS,
    tissues: LYMPH_TISSUES,
    pois: LYMPH_POIS,
    paths: LYMPH_PATHS,
  };
}

export const lymphaticModule: AnatomyModule = {
  id: 'lymphatic',
  name: 'Лимфатическая и иммунная система',
  build: buildLymphatic,
};
