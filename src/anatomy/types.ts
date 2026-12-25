/**
 * Contracts for anatomy content modules.
 * See docs/ARCHITECTURE.md §3 for the full explanation and rules.
 */
import type { SdfNode, V3 } from '../sdf/types';

/**
 * Render / collision layers. All but `glass` are solid (collide). New layers are APPENDED: the index
 * of a layer is part of saved links (tours/views.ts flags), per-layer arrays and Shift+digit keys.
 */
export type LayerId = 'body' | 'skeleton' | 'organs' | 'vessels' | 'nervous' | 'glass' | 'muscles' | 'gut';
export const LAYERS: LayerId[] = ['body', 'skeleton', 'organs', 'vessels', 'nervous', 'glass', 'muscles', 'gut'];

/**
 * Layers without a switch or a name of their own: the walls of the stomach and the bowels belong to the
 * organs for the user (AppState.setLayer: they follow them). A layer apart from the organs because views of
 * what lies behind the bowels hide them alone (Poi.layers gut: false), and apart from the body because the
 * opened body would be empty without them.
 */
export const UNLISTED: readonly LayerId[] = ['gut'];

/**
 * Layers X-ray mode hides: the muscles would cover the organs the translucent skin is meant to show.
 * While X-ray is on they are not meshed, drawn, collided with or aimed at; the user's layer choice
 * itself is kept (it applies again when X-ray goes off).
 */
export const XRAY_HIDES: readonly LayerId[] = ['muscles'];

/** Whether a layer is shown: switched on and not hidden by X-ray. */
export function layerShown(s: { readonly layers: Readonly<Record<LayerId, boolean>>; readonly xray: boolean }, id: LayerId): boolean {
  return !!s.layers[id] && !(s.xray && XRAY_HIDES.includes(id));
}

/** Visibility of every layer as drawn (layerShown for each): a fresh object per call. */
export function shownLayers(s: { readonly layers: Readonly<Record<LayerId, boolean>>; readonly xray: boolean }): Record<LayerId, boolean> {
  const out = {} as Record<LayerId, boolean>;
  for (const id of LAYERS) out[id] = layerShown(s, id);
  return out;
}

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
  /**
   * The lumen as carved from the body layer, when it differs from `node`. A cavity with a body-layer wall
   * that faces solids of other layers (the teeth, gums and tongue in the mouth) is carved a little into them
   * from the body, so that the body's surface lies hidden behind theirs instead of on them: two meshings of
   * one surface fight in the depth buffer. The other layers, the walls and the lumens' own uses take `node`.
   */
  bodyNode?: SdfNode;
  /**
   * The lumen as carved from the layers other than the body, when it differs from `node`: a body-walled lumen
   * through bone (the external ear canal) is carved a little wider from the bone, so that the bone's surface
   * lies behind the wall's instead of on it (the bone's rim showed in the canal as a ragged line where the
   * bone ends). The walls and the lumens' own uses take `node`.
   */
  solidNode?: SdfNode;
  /**
   * The lumen as carved from the skeleton, when it differs from `solidNode` / `node`: a lumen carves its lining
   * onto what it cuts, but a bare skull has no mucosa (its nose was painted red).
   */
  boneNode?: SdfNode;
}

export interface SolidPart {
  layer: Exclude<LayerId, 'glass'>;
  node: SdfNode;
  /**
   * The part keeps clear of every lumen by construction (≥ CLEARANCE from the walls; tools/validate.ts
   * corridors check it): the registry does not carve the lumens from it, which spares the meshing of
   * its surface the evaluation of the lumens nearby (the muscles of the trunk and limbs run along the
   * blood vessels everywhere).
   */
  outsideLumens?: boolean;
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
  | 'outside' | 'head' | 'respiratory' | 'digestive' | 'cardio' | 'nervous' | 'skeleton' | 'muscles' | 'urinary'
  | 'lymphatic' | 'endocrine' | 'micro';

export const POI_GROUP_NAMES: Record<PoiGroup, string> = {
  outside: 'Снаружи',
  head: 'Голова и органы чувств',
  respiratory: 'Дыхательная система',
  digestive: 'Пищеварительная система',
  cardio: 'Сердце и сосуды',
  nervous: 'Нервная система',
  skeleton: 'Скелет',
  muscles: 'Мышцы',
  urinary: 'Почки и мочевые пути',
  lymphatic: 'Лимфатическая и иммунная система',
  endocrine: 'Эндокринные железы',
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
  /**
   * Blotches of a second colour (vertex colours, meshing/chunkMesher.ts): a living organ is never one flat
   * colour. `to` sRGB hex, `size` of the blotches in metres, `amount` 0..1 of the way to it at most.
   */
  vary?: { to: string; size: number; amount: number };
}

export interface ModuleOutput {
  /** Parts of the outer body shape (skin). Merged with a small smooth union. */
  hull?: SdfNode[];
  /**
   * Openings already carved into this module's hull parts (palpebral fissures with the eyeball pockets,
   * the mouth slit). Not used by the default build; the scanned hull (scan mode, registry.ts) is carved
   * by them through the rest map so the atlas structures behind them stay connected to the scan's openings.
   */
  hullCarves?: SdfNode[];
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
