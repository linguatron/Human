/**
 * Catalogue of micro-structure prototypes (cell-scale detail shown around the observer).
 * Keys match TissueDef.micro in anatomy/tissues.ts. Sizes are real (metres); geometry is modelled
 * in units of `size` (see geometries.ts). Pure data + helpers (no three.js) — unit-tested.
 */

export type MicroKey =
  | 'villi' | 'cilia' | 'alveoli' | 'rbc' | 'skin_cells' | 'epithelium' | 'endothelium' | 'neurons'
  | 'photoreceptors' | 'hair_cells' | 'osteons' | 'muscle_fibers' | 'adipocytes' | 'hepatocytes'
  | 'taste_buds' | 'gastric_pits' | 'crypts' | 'cardiomyocytes' | 'nephrons' | 'chondrocytes' | 'axons'
  | 'retina' | 'cones' | 'leukocyte' | 'platelet';

/** Shader family of a prototype (microGlsl.ts). */
export type MicroLook = 'tissue' | 'blood' | 'cell' | 'platelet' | 'villi' | 'cilia' | 'alveoli' | 'skin_cells' | 'epithelium' | 'endothelium'
  | 'fibre' | 'neuron' | 'papilla' | 'hepatocytes' | 'adipocytes' | 'gastric_pits' | 'crypts' | 'osteons' | 'chondrocytes' | 'cardiomyocytes';

/**
 * Cells of a sheet with common borders (mosaicGlsl.ts): the border runs halfway between two
 * neighbours. Units of size.
 *  cap      radius of the cell where there is no neighbour,
 *  crest    height at which the borders meet,
 *  stretch  the metric along local X and Z: cells elongated along the fibre direction,
 *  crowd    neighbours closer than this (× spacing) are thinned out.
 */
export interface Mosaic { cap: number; crest: number; stretch?: [number, number]; crowd?: number }

/** Radii of a lone cell along local X and Z. */
export function mosaicCap(m?: Mosaic): [number, number] {
  return m ? [m.cap * (m.stretch?.[0] ?? 1), m.cap * (m.stretch?.[1] ?? 1)] : [1, 1];
}

export interface ProtoDef {
  key: MicroKey;
  /** Russian display name. */
  name: string;
  /** Characteristic size in metres (= 1 geometry unit). Visible for scale ∈ [size/50, size×far[1]]. */
  size: number;
  /**
   * Upper end of the visible range, observer sizes in units of `size`: whole up to far[0], gone at far[1].
   * Between them a carpet keeps its cells where they are, sinks and takes the colour of the wall.
   */
  far: [number, number];
  /** Share of the instance budget one instance takes (cheap carpets that must reach far: < 1). */
  cost: number;
  /**
   * Fibres lying side by side (surface.ts placeLanes): distance between them, distance between the
   * segments of one fibre (units of size). The segments overlap, so a fibre has no visible end.
   */
  lane?: { pitch: number; step: number };
  /** Room kept free around the lens (units of size): tall soft structures lean out of its way. */
  part?: number;
  /** Surface: spacing of the placement lattice (m). Volume (rbc): spacing of the flow lattice. */
  spacing: number;
  mode: 'surface' | 'volume';
  /** normal: local +Y along the surface normal, random twist. tangent: +Y normal, +X along the fibre direction. */
  orient: 'normal' | 'tangent';
  /** Sink below the surface, in geometry units (instances look rooted). */
  embed: number;
  /** Uniform scale jitter range. */
  scale: [number, number];
  /** Extra independent per-axis scale jitter (fraction) for x, y, z. */
  aniso: [number, number, number];
  /** Max random tilt away from the normal (rad). */
  tilt: number;
  /** Max twist jitter for tangent orientation (rad). */
  twist: number;
  /** Per-instance brightness/hue jitter amplitude. */
  tint: number;
  /** Open shapes (cups) need double-sided rendering. */
  open: boolean;
  /** Beating cilia: every instance gets the phase of the metachronal wave at its place. */
  wave?: boolean;
  look: MicroLook;
  /** Placement jitter: half-width of an instance's window in its lattice cell (0.5: anywhere in it). */
  jitter: number;
  /** Instances share borders with their neighbours (the shader gets the neighbours' positions). */
  mosaic?: Mosaic;
  /** Levels of detail: full geometry nearer than lod[0] sizes, the middle one up to lod[1] sizes. */
  lod: [number, number];
  /** Share of the instances drawn as the second variant of the geometry (goblet cells). */
  variant?: number;
  /** 'tissue' look: heights (units of size) between which the light fades towards the roots. */
  root: [number, number];
  /** Relief and light of the 'tissue' look: grain frequency (per size), its height, glow, sheen. */
  grain: [number, number, number, number];
}

const P = (d: Omit<ProtoDef, 'far' | 'cost' | 'scale' | 'aniso' | 'tilt' | 'twist' | 'tint' | 'open' | 'mode' | 'orient' | 'embed' | 'look' | 'jitter' | 'lod' | 'root' | 'grain'> & Partial<ProtoDef>): ProtoDef => ({
  mode: 'surface', orient: 'normal', embed: 0.05, scale: [0.85, 1.15], aniso: [0.1, 0.1, 0.1], tilt: 0.12, twist: 0.12,
  tint: 0.08, open: false, look: 'tissue', jitter: 0.42, lod: [6, 18], root: [-0.1, 0.35], grain: [9, 0.012, 1, 1], far: [5 / 3, 3], cost: 1, ...d,
});

export const PROTOS: ProtoDef[] = [
  // a finger on its own share of the floor; the floors join along common borders (mosaicGlsl.ts villi)
  P({ key: 'villi', name: 'Ворсинки кишки', size: 6e-4, spacing: 1.6e-4, embed: 0.02, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, look: 'villi', jitter: 0.3, mosaic: { cap: 0.3, crest: 0.1, crowd: 0.6 }, lod: [2.6, 6], tint: 0.1, cost: 0.55, part: 0.24 }),
  // cells of one sheet: every cell top is the same dome, wider than its share, so neighbours cut each
  // other exactly at their common border (geometries.ts sheet); +X = the way of the mucus
  P({ key: 'cilia', name: 'Реснички мерцательного эпителия', size: 6e-6, spacing: 6.6e-6, orient: 'tangent', embed: 0.08, scale: [0.97, 1.03], aniso: [0.02, 0.1, 0.02], tilt: 0.04, twist: 0.3, wave: true, look: 'cilia', jitter: 0.27, lod: [7, 17], variant: 0.1, tint: 0.1, far: [3.5, 6.2], cost: 0.4 }),
  // one instance = one alveolus (0.2–0.3 mm), a cup open to the air; the shader cuts it at the walls
  // it shares with its neighbours. The tissue surface is at y = embed
  P({ key: 'alveoli', name: 'Альвеолы', size: 3.6e-4, spacing: 2.05e-4, embed: 0.03, open: true, tilt: 0.02, scale: [0.99, 1.01], aniso: [0.01, 0.01, 0.01], look: 'alveoli', jitter: 0.3, mosaic: { cap: 1.25, crest: 0.4, crowd: 0.8 }, lod: [5, 12], tint: 0.06 }),
  P({ key: 'rbc', name: 'Эритроциты', size: 7.5e-6, spacing: 1.75e-5, mode: 'volume', scale: [0.93, 1.07], aniso: [0.03, 0.05, 0.03], tint: 0.06, look: 'blood', lod: [4.5, 9], far: [4, 11] }),
  // per 1000 red cells: about 1–2 white cells and 50 platelets (blood.ts)
  P({ key: 'leukocyte', name: 'Лейкоцит', size: 1.3e-5, spacing: 1.75e-5, mode: 'volume', look: 'cell', lod: [5, 12], grain: [0, 0.035, 1, 1], far: [2.3, 6.3] }),
  P({ key: 'platelet', name: 'Тромбоцит', size: 2.6e-6, spacing: 1.75e-5, mode: 'volume', look: 'platelet', lod: [16, 45], far: [11, 31] }),
  // sheets of cells with common borders (mosaicGlsl.ts)
  P({ key: 'skin_cells', name: 'Роговые чешуйки эпидермиса', size: 3e-5, spacing: 2.2e-5, embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, jitter: 0.36, look: 'skin_cells', mosaic: { cap: 0.68, crest: 0.08 }, lod: [6, 14] }),
  P({ key: 'epithelium', name: 'Клетки эпителия', size: 1.5e-5, spacing: 1.35e-5, embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, jitter: 0.32, look: 'epithelium', mosaic: { cap: 0.85, crest: 0.06 }, lod: [6, 14] }),
  P({ key: 'endothelium', name: 'Эндотелий сосуда', size: 4e-5, spacing: 2.4e-5, orient: 'tangent', twist: 0, embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, jitter: 0.46, look: 'endothelium', mosaic: { cap: 0.62, crest: 0.02, stretch: [1.65, 0.6], crowd: 0.42 }, lod: [4, 9] }),
  P({ key: 'neurons', name: 'Нейроны', size: 1e-4, spacing: 7e-5, embed: 0.0, scale: [0.8, 1.2], aniso: [0.15, 0.25, 0.15], tilt: 0.14, look: 'neuron', lod: [4, 9], tint: 0.12 }),
  // outer segments at the wall (pigment epithelium), nuclei towards the light (geometries.ts retinaKit)
  P({ key: 'photoreceptors', name: 'Палочки и колбочки', size: 4e-5, spacing: 1.2e-5, embed: 0.02, aniso: [0.06, 0.06, 0.06], tilt: 0.04, lod: [5, 12], root: [0, 1.1], grain: [12, 0.006, 1, 1] }),
  P({ key: 'hair_cells', name: 'Волосковые клетки', size: 1e-5, spacing: 9.5e-6, orient: 'tangent', embed: 0.02, scale: [0.97, 1.03], aniso: [0.03, 0.06, 0.03], tilt: 0.03, twist: 0.06, jitter: 0.1, lod: [6, 14], root: [0.02, 0.5], grain: [9, 0.008, 1, 1] }),
  P({ key: 'osteons', name: 'Остеоны', size: 2.2e-4, spacing: 2.2e-4, embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, jitter: 0.28, look: 'osteons', mosaic: { cap: 0.85, crest: 0.13 }, lod: [5, 12], tint: 0.1 }),
  P({ key: 'muscle_fibers', name: 'Мышечные волокна', size: 5e-5, spacing: 1.55e-4, orient: 'tangent', embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, twist: 0, look: 'fibre', lane: { pitch: 0.9, step: 7 }, lod: [6, 14], tint: 0, variant: 0.45 }),
  P({ key: 'adipocytes', name: 'Жировые клетки', size: 1e-4, spacing: 9e-5, embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, jitter: 0.34, look: 'adipocytes', mosaic: { cap: 0.72, crest: 0.02 }, lod: [6, 14] }),
  P({ key: 'hepatocytes', name: 'Гепатоциты', size: 2.5e-5, spacing: 2.3e-5, embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, jitter: 0.26, look: 'hepatocytes', mosaic: { cap: 0.8, crest: 0.14 }, lod: [6, 14] }),
  P({ key: 'taste_buds', name: 'Сосочки и вкусовые почки', size: 6e-5, spacing: 6.6e-5, orient: 'tangent', embed: 0.0, scale: [0.85, 1.2], aniso: [0.1, 0.2, 0.1], tilt: 0.1, twist: 0.4, jitter: 0.3, look: 'papilla', variant: 0.12, lod: [6, 14] }),
  P({ key: 'gastric_pits', name: 'Желудочные ямки', size: 6e-5, spacing: 5.5e-5, embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, jitter: 0.26, look: 'gastric_pits', mosaic: { cap: 0.8, crest: 0.2 }, lod: [6, 14], tint: 0.06 }),
  P({ key: 'crypts', name: 'Крипты толстой кишки', size: 7e-5, spacing: 6.5e-5, embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, jitter: 0.2, look: 'crypts', mosaic: { cap: 0.8, crest: 0.235 }, lod: [6, 14], tint: 0.06 }),
  P({ key: 'cardiomyocytes', name: 'Кардиомиоциты', size: 1e-4, spacing: 4.5e-5, orient: 'tangent', twist: 0, embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, jitter: 0.46, look: 'cardiomyocytes', mosaic: { cap: 0.52, crest: 0.04, stretch: [1.9, 0.5], crowd: 0.42 }, lod: [4, 9] }),
  P({ key: 'nephrons', name: 'Почечные тельца (нефроны)', size: 2.5e-4, spacing: 4.2e-4, embed: 0.1, scale: [0.9, 1.1], aniso: [0.05, 0.05, 0.05], tilt: 0.12, jitter: 0.3, lod: [3.8, 9], root: [-0.02, 0.4], grain: [14, 0.006, 1, 1] }),
  P({ key: 'chondrocytes', name: 'Хондроциты в лакунах', size: 2.5e-5, spacing: 3.8e-5, embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, jitter: 0.28, look: 'chondrocytes', mosaic: { cap: 1.3, crest: 0.28 }, lod: [7, 16] }),
  P({ key: 'axons', name: 'Аксоны (нервные волокна)', size: 1e-5, spacing: 3.6e-5, orient: 'tangent', embed: 0, scale: [1, 1], aniso: [0, 0, 0], tilt: 0, twist: 0, look: 'fibre', lane: { pitch: 0.98, step: 11 }, lod: [7, 16], tint: 0 }),
  // the eye's fundus: nerve fibres on top, photoreceptors at the wall (fibres along local Z, see
  // geometries.ts retina); size 100 µm keeps the «Сетчатка вблизи» view (observer 0.12 mm) fully visible
  P({ key: 'retina', name: 'Сетчатка: волокна, нейроны, палочки и колбочки', size: 1e-4, spacing: 3e-5, orient: 'tangent', embed: 0.02, scale: [0.94, 1.06], aniso: [0.05, 0.04, 0.05], tilt: 0.02, twist: 0.1, tint: 0.1, jitter: 0.36, lod: [3.2, 7], root: [0, 0.8], grain: [24, 0.0025, 0.75, 0.9], variant: 0.22 }),
  P({ key: 'cones', name: 'Колбочки центральной ямки', size: 5e-5, spacing: 1.1e-5, embed: 0.02, aniso: [0.06, 0.06, 0.06], tilt: 0.03, tint: 0.05, lod: [5, 12], root: [0, 1.0], grain: [14, 0.005, 1.2, 1] }),
];

export const PROTO_INDEX: ReadonlyMap<string, number> = new Map(PROTOS.map((p, i) => [p.key, i]));

/** The micro system is active below this observer size (m). */
export const MICRO_MAX_SCALE = 2e-3;

/** Patch (projection cell) edge in units of the prototype spacing. */
export const PATCH_CELLS = 8;

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/**
 * 0…1 visibility of a prototype for observer size s: 1 well inside [size/50, size×far[1]],
 * smooth log-space fade near both ends, 0 outside.
 */
export function scaleVisibility(def: Pick<ProtoDef, 'size' | 'far'>, s: number): number {
  if (!(s > 0)) return 0;
  const lo = def.size / 50, hi = def.size * def.far[1];
  if (s <= lo || s >= hi) return 0;
  const L = Math.log(s);
  const fin = smoothstep(Math.log(lo), Math.log(lo * 2.5), L);
  const fout = 1 - smoothstep(Math.log(def.size * def.far[0]), Math.log(hi), L);
  return fin * fout;
}

/** Prototype placed on a surface whose tissue has micro key `key` (null: nothing to show). */
export function surfaceProtoFor(key: string | undefined): number {
  if (!key) return -1;
  // blood-lining tissues show endothelium on the wall; the red cells float in the lumen
  const k = key === 'rbc' ? 'endothelium' : key;
  const i = PROTO_INDEX.get(k);
  return i !== undefined && PROTOS[i].mode === 'surface' ? i : -1;
}

/** Indices of prototypes visible (> 0) at observer size s. */
export function visibleProtos(s: number): number[] {
  if (!(s < MICRO_MAX_SCALE)) return [];
  const out: number[] = [];
  PROTOS.forEach((p, i) => { if (scaleVisibility(p, s) > 0) out.push(i); });
  return out;
}
