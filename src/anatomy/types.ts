/**
 * Contracts for anatomy content modules.
 * See docs/ARCHITECTURE.md §3 for the full explanation and rules.
 */
import type { SdfNode, V3 } from '../sdf/types';

/** Render / collision layers. All but `glass` are solid (collide). */
export type LayerId = 'body' | 'skeleton' | 'organs' | 'vessels' | 'nervous' | 'glass';
export const LAYERS: LayerId[] = ['body', 'skeleton', 'organs', 'vessels', 'nervous', 'glass'];

export type SystemId =
  | 'integumentary' | 'respiratory' | 'digestive' | 'cardiovascular' | 'nervous'
  | 'skeletal' | 'sensory' | 'urinary' | 'muscular' | 'endocrine' | 'immune' | 'general';

export const SYSTEM_NAMES: Record<SystemId, string> = {
  integumentary: 'Покровная система',
  respiratory: 'Дыхательная система',
  digestive: 'Пищеварительная система',
  cardiovascular: 'Сердечно-сосудистая система',
  nervous: 'Нервная система',
  skeletal: 'Скелет',
  sensory: 'Органы чувств',
  urinary: 'Мочевыделительная система',
  muscular: 'Мышечная система',
  endocrine: 'Эндокринная система',
  immune: 'Иммунная система',
  general: 'Общее',
};

/**
 * A connected system of hollow spaces the observer can fly through (air or fluid).
 * - `node` describes the CAVITY volume (solid where the cavity is). Leaf tissues = lining of
 *   the inner wall (seen from inside); leaf labels = region names (shown in the HUD).
 * - All lumens are subtracted from every solid layer (they carve tunnels through bones/organs).
 * - A wall of thickness `wall` is generated around the lumen in `wallLayer` with `wallTissue`
 *   on its outer surface.
 * - `clipToHull`: clip the wall to the body hull (for passages that open to the outside:
 *   nose, mouth, ear canal, anus) so the wall does not stick out of the skin.
 */
export interface LumenSystem {
  id: string;
  name: string;
  node: SdfNode;
  wall: number;
  wallLayer: LayerId;
  wallTissue: string;
  clipToHull?: boolean;
}

export interface SolidPart {
  layer: Exclude<LayerId, 'glass'>;
  node: SdfNode;
}

export interface LabelDef {
  key: string;
  /** Russian display name, e.g. 'Трахея'. */
  name: string;
  system: SystemId;
  /** 2–4 sentences, Russian, educational. */
  desc: string;
  /** Optional short facts (Russian). */
  facts?: string[];
}

export type PoiGroup =
  | 'outside' | 'head' | 'respiratory' | 'digestive' | 'cardio' | 'nervous' | 'skeleton' | 'urinary' | 'micro';

export const POI_GROUP_NAMES: Record<PoiGroup, string> = {
  outside: 'Снаружи',
  head: 'Голова и органы чувств',
  respiratory: 'Дыхательная система',
  digestive: 'Пищеварительная система',
  cardio: 'Сердце и сосуды',
  nervous: 'Нервная система',
  skeleton: 'Скелет',
  urinary: 'Почки и мочевые пути',
  micro: 'Микромир',
};

/** Teleport point. */
export interface Poi {
  id: string;
  name: string;
  group: PoiGroup;
  /** Camera position (must be in free space: outside all solids, ideally inside a lumen or outside the body). */
  pos: V3;
  /** Point to look at. */
  look: V3;
  /** Observer size in metres (≈ 1/10 of the free space around pos is a good value). */
  scale: number;
  desc?: string;
  /** Layer visibility overrides applied on arrival. */
  layers?: Partial<Record<LayerId, boolean>>;
  /** Enable X-ray (semi-transparent skin) on arrival. */
  xray?: boolean;
  /** 1–9 quick-teleport hotkey (assigned centrally; modules leave undefined). */
  hotkey?: number;
}

/**
 * A path through lumens, used by the validator (every sample must be inside free space with
 * at least `clearance` metres to the nearest wall) and later for guided tours.
 */
export interface PathDef {
  id: string;
  name: string;
  points: V3[];
  /** Minimum free radius required along the path (default 0.0008 m). */
  clearance?: number;
  /** Point indexes where the path crosses a membrane (glass layer) — allowed to touch glass. */
  throughMembranes?: boolean;
}

/** Additional tissue definition a module may contribute (prefer existing tissues). */
export interface TissueDef {
  key: string;
  name: string;
  /** sRGB hex colour. */
  color: string;
  /** 0..1 */
  rough: number;
  /** 0..1, wet/specular look of mucosa. */
  wet: number;
  /** 0..1, strength of procedural relief in the shader. */
  bump: number;
  /** Procedural relief pattern id, see PATTERNS. */
  pattern: number;
  /** Micro-structure prototype key shown at cell scale (see micro/). */
  micro?: string;
}

export interface ModuleOutput {
  /** Parts of the outer body shape (skin). Merged with a small smooth union. */
  hull?: SdfNode[];
  lumens?: LumenSystem[];
  solids?: SolidPart[];
  /** Thin transparent pass-through structures (cornea, lens, eardrum, valves). Layer `glass`. */
  membranes?: SdfNode[];
  labels?: LabelDef[];
  pois?: Poi[];
  paths?: PathDef[];
  tissues?: TissueDef[];
}

export interface AnatomyModule {
  id: string;
  name: string;
  build(): ModuleOutput;
}
