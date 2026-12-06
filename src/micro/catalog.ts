/**
 * Catalogue of micro-structure prototypes (cell-scale detail shown around the observer).
 * Keys match TissueDef.micro in anatomy/tissues.ts. Sizes are real (metres); geometry is modelled
 * in units of `size` (see geometries.ts). Pure data + helpers (no three.js) — unit-tested.
 */

export type MicroKey =
  | 'villi' | 'cilia' | 'alveoli' | 'rbc' | 'skin_cells' | 'epithelium' | 'endothelium' | 'neurons'
  | 'photoreceptors' | 'hair_cells' | 'osteons' | 'muscle_fibers' | 'adipocytes' | 'hepatocytes'
  | 'taste_buds' | 'gastric_pits' | 'crypts' | 'cardiomyocytes' | 'nephrons' | 'chondrocytes' | 'axons'
  | 'retina' | 'cones';

export interface ProtoDef {
  key: MicroKey;
  /** Russian display name. */
  name: string;
  /** Characteristic size in metres (= 1 geometry unit). Visible for scale ∈ [size/50, size×3]. */
  size: number;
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
  /** Beating cilia animation. */
  wave?: boolean;
}

const P = (d: Omit<ProtoDef, 'scale' | 'aniso' | 'tilt' | 'twist' | 'tint' | 'open' | 'mode' | 'orient' | 'embed'> & Partial<ProtoDef>): ProtoDef => ({
  mode: 'surface', orient: 'normal', embed: 0.05, scale: [0.85, 1.15], aniso: [0.1, 0.1, 0.1], tilt: 0.12, twist: 0.12,
  tint: 0.08, open: false, ...d,
});

export const PROTOS: ProtoDef[] = [
  P({ key: 'villi', name: 'Ворсинки кишки', size: 6e-4, spacing: 1.6e-4, embed: 0.1, aniso: [0.1, 0.25, 0.35], tilt: 0.2 }),
  P({ key: 'cilia', name: 'Реснички мерцательного эпителия', size: 6e-6, spacing: 7.5e-6, embed: 0.08, tilt: 0.05, wave: true }),
  // a honeycomb of pits standing on the sac wall (geometries.ts alveoli): its septa must stay parallel
  // to the surface, so little tilt; the tissue surface is at y = embed
  P({ key: 'alveoli', name: 'Альвеолы', size: 3.6e-4, spacing: 4.6e-4, embed: 0.03, open: true, tilt: 0.06, scale: [0.97, 1.03] }),
  P({ key: 'rbc', name: 'Эритроциты', size: 7.5e-6, spacing: 2.2e-5, mode: 'volume', scale: [0.93, 1.07], aniso: [0.03, 0.05, 0.03], tint: 0.06 }),
  P({ key: 'skin_cells', name: 'Роговые чешуйки эпидермиса', size: 3e-5, spacing: 2.2e-5, embed: 0.0, aniso: [0.25, 0.3, 0.25], tilt: 0.14 }),
  P({ key: 'epithelium', name: 'Клетки эпителия', size: 1.5e-5, spacing: 1.35e-5, embed: 0.15, aniso: [0.15, 0.2, 0.15], tilt: 0.06 }),
  P({ key: 'endothelium', name: 'Эндотелий сосуда', size: 4e-5, spacing: 2.4e-5, orient: 'tangent', embed: 0.02, aniso: [0.2, 0.2, 0.2], tilt: 0.02 }),
  P({ key: 'neurons', name: 'Нейроны', size: 1e-4, spacing: 1.1e-4, embed: 0.03, aniso: [0.2, 0.25, 0.2], tilt: 0.3, tint: 0.1 }),
  // outer segments at the wall (pigment epithelium), nuclei towards the light (geometries.ts retinaKit)
  P({ key: 'photoreceptors', name: 'Палочки и колбочки', size: 4e-5, spacing: 1.4e-5, embed: 0.02, aniso: [0.06, 0.06, 0.06], tilt: 0.04 }),
  P({ key: 'hair_cells', name: 'Волосковые клетки', size: 1e-5, spacing: 1.1e-5, orient: 'tangent', embed: 0.02, tilt: 0.03, twist: 0.05 }),
  P({ key: 'osteons', name: 'Остеоны', size: 2.2e-4, spacing: 2.5e-4, embed: 0.02, aniso: [0.2, 0.1, 0.2], tilt: 0.05 }),
  P({ key: 'muscle_fibers', name: 'Мышечные волокна', size: 5e-5, spacing: 1.3e-4, orient: 'tangent', embed: 0.35, aniso: [0.15, 0.1, 0.1], tilt: 0.02, twist: 0.06 }),
  P({ key: 'adipocytes', name: 'Жировые клетки', size: 1e-4, spacing: 9e-5, embed: 0.2, aniso: [0.15, 0.2, 0.15], tilt: 0.2 }),
  P({ key: 'hepatocytes', name: 'Гепатоциты', size: 2.5e-5, spacing: 2.3e-5, embed: 0.38, scale: [1.0, 1.2], aniso: [0.12, 0.15, 0.12], tilt: 0.08 }),
  P({ key: 'taste_buds', name: 'Сосочки и вкусовые почки', size: 6e-5, spacing: 1.5e-4, embed: 0.1, aniso: [0.15, 0.25, 0.15], tilt: 0.15 }),
  P({ key: 'gastric_pits', name: 'Желудочные ямки', size: 6e-5, spacing: 5.5e-5, embed: 0.02, aniso: [0.15, 0.2, 0.15], tilt: 0.05 }),
  P({ key: 'crypts', name: 'Крипты толстой кишки', size: 7e-5, spacing: 6.5e-5, embed: 0.02, aniso: [0.12, 0.2, 0.12], tilt: 0.05 }),
  P({ key: 'cardiomyocytes', name: 'Кардиомиоциты', size: 1e-4, spacing: 4.5e-5, orient: 'tangent', embed: 0.06, aniso: [0.15, 0.15, 0.15], tilt: 0.03, twist: 0.2 }),
  P({ key: 'nephrons', name: 'Почечные тельца (нефроны)', size: 2.5e-4, spacing: 4.5e-4, embed: 0.15, open: true, tilt: 0.2 }),
  P({ key: 'chondrocytes', name: 'Хондроциты в лакунах', size: 2.5e-5, spacing: 4e-5, embed: 0.0, open: true, tilt: 0.15 }),
  P({ key: 'axons', name: 'Аксоны (нервные волокна)', size: 1e-5, spacing: 1.4e-5, orient: 'tangent', embed: 0.3, aniso: [0.05, 0.2, 0.2], tilt: 0.02, twist: 0.04 }),
  // the eye's fundus: nerve fibres on top, photoreceptors at the wall (fibres along local Z, see
  // geometries.ts retina); size 100 µm keeps the «Сетчатка вблизи» view (observer 0.12 mm) fully visible
  P({ key: 'retina', name: 'Сетчатка: волокна, нейроны, палочки и колбочки', size: 1e-4, spacing: 3e-5, orient: 'tangent', embed: 0.02, scale: [0.92, 1.08], aniso: [0.06, 0.05, 0.06], tilt: 0.03, twist: 0.05, tint: 0.06 }),
  P({ key: 'cones', name: 'Колбочки центральной ямки', size: 5e-5, spacing: 1.1e-5, embed: 0.02, aniso: [0.06, 0.06, 0.06], tilt: 0.03, tint: 0.05 }),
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
 * 0…1 visibility of a prototype for observer size s: 1 well inside [size/50, size×3],
 * smooth log-space fade near both ends, 0 outside.
 */
export function scaleVisibility(def: Pick<ProtoDef, 'size'>, s: number): number {
  if (!(s > 0)) return 0;
  const lo = def.size / 50, hi = def.size * 3;
  if (s <= lo || s >= hi) return 0;
  const L = Math.log(s);
  const fin = smoothstep(Math.log(lo), Math.log(lo * 2.5), L);
  const fout = 1 - smoothstep(Math.log(hi / 1.8), Math.log(hi), L);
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
