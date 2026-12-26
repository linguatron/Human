/**
 * Central tissue table. Modules reference tissues by key (SdfNode `t` field / tag()).
 * Colours are sRGB hex; the registry converts them to linear for the shader. They are albedos of living
 * tissue (muted: light and grading add contrast and saturation), and keep the code of anatomical atlases:
 * arteries red, veins blue, nerves yellow, lymph green. `vary`: blotches of a second colour (types.ts).
 *
 * pattern ids (procedural relief in the shader, implemented in render/):
 */
import type { TissueDef } from './types';

export const PATTERNS = {
  smooth: 0,
  skin: 1,      // pores, fine wrinkles
  mucosa: 2,    // soft folds, glistening
  bone: 3,      // porous / trabecular
  fibers: 4,    // muscle striation
  brain: 5,     // fine cortical texture
  glandular: 6, // lobules (liver, pancreas, lung)
  papillae: 7,  // tongue, intestinal velvet
  enamel: 8,    // very smooth, slight waves
} as const;

const P = PATTERNS;

export const TISSUES: TissueDef[] = [
  { key: 'default', name: 'Ткань', color: '#b09a90', rough: 0.6, wet: 0.1, bump: 0.2, pattern: P.smooth },

  // ── integument ──
  { key: 'skin', name: 'Кожа', color: '#d9a184', rough: 0.55, wet: 0.08, bump: 0.35, pattern: P.skin, micro: 'skin_cells' },
  { key: 'skin_dark', name: 'Кожа (пигментированная)', color: '#b9775e', rough: 0.5, wet: 0.1, bump: 0.35, pattern: P.skin, micro: 'skin_cells' },
  { key: 'lip', name: 'Красная кайма губ', color: '#c26a62', rough: 0.4, wet: 0.3, bump: 0.25, pattern: P.skin, micro: 'skin_cells' },
  { key: 'nail', name: 'Ноготь', color: '#e9c9bd', rough: 0.3, wet: 0.2, bump: 0.1, pattern: P.enamel },
  { key: 'scalp', name: 'Кожа волосистой части головы', color: '#c9937a', rough: 0.6, wet: 0.05, bump: 0.4, pattern: P.skin, micro: 'skin_cells' },
  { key: 'subcutis', name: 'Подкожная жировая клетчатка', color: '#dfc182', rough: 0.45, wet: 0.45, bump: 0.5, pattern: P.glandular, micro: 'adipocytes', vary: { to: '#cda160', size: 0.009, amount: 0.45 } },
  { key: 'fat', name: 'Жировая ткань', color: '#e6cd8a', rough: 0.45, wet: 0.45, bump: 0.5, pattern: P.glandular, micro: 'adipocytes', vary: { to: '#d3a964', size: 0.009, amount: 0.45 } },

  // ── mucosa / linings ──
  { key: 'mucosa', name: 'Слизистая оболочка', color: '#c4716a', rough: 0.22, wet: 0.9, bump: 0.5, pattern: P.mucosa, micro: 'epithelium', vary: { to: '#a94f4d', size: 0.007, amount: 0.35 } },
  { key: 'nasal_mucosa', name: 'Слизистая носа', color: '#c26a65', rough: 0.2, wet: 0.95, bump: 0.55, pattern: P.mucosa, micro: 'cilia', vary: { to: '#a34a4c', size: 0.006, amount: 0.35 } },
  { key: 'airway_mucosa', name: 'Слизистая дыхательных путей', color: '#dc958f', rough: 0.2, wet: 0.9, bump: 0.45, pattern: P.mucosa, micro: 'cilia', vary: { to: '#bd6c68', size: 0.006, amount: 0.35 } },
  { key: 'alveolar', name: 'Альвеолярный эпителий', color: '#dba39d', rough: 0.3, wet: 0.8, bump: 0.6, pattern: P.glandular, micro: 'alveoli' },
  { key: 'oral_mucosa', name: 'Слизистая полости рта', color: '#b0665f', rough: 0.2, wet: 0.95, bump: 0.4, pattern: P.mucosa, micro: 'epithelium', vary: { to: '#964d4b', size: 0.008, amount: 0.35 } },
  { key: 'gum', name: 'Десна', color: '#bd7f79', rough: 0.3, wet: 0.8, bump: 0.3, pattern: P.mucosa, micro: 'epithelium', vary: { to: '#a4605b', size: 0.006, amount: 0.4 } },
  { key: 'tongue', name: 'Язык', color: '#a85f59', rough: 0.35, wet: 0.85, bump: 0.9, pattern: P.papillae, micro: 'taste_buds', vary: { to: '#924a47', size: 0.008, amount: 0.4 } },
  { key: 'pharynx_mucosa', name: 'Слизистая глотки', color: '#ae655f', rough: 0.2, wet: 0.9, bump: 0.5, pattern: P.mucosa, micro: 'epithelium', vary: { to: '#934a48', size: 0.007, amount: 0.35 } },
  { key: 'esophagus_mucosa', name: 'Слизистая пищевода', color: '#d58c84', rough: 0.25, wet: 0.85, bump: 0.5, pattern: P.mucosa, micro: 'epithelium', vary: { to: '#b9645e', size: 0.007, amount: 0.3 } },
  { key: 'stomach_mucosa', name: 'Слизистая желудка', color: '#bd645a', rough: 0.18, wet: 1.0, bump: 0.7, pattern: P.mucosa, micro: 'gastric_pits', vary: { to: '#9c4540', size: 0.011, amount: 0.4 } },
  { key: 'intestine_mucosa', name: 'Слизистая тонкой кишки', color: '#dc9b92', rough: 0.3, wet: 0.9, bump: 0.9, pattern: P.papillae, micro: 'villi', vary: { to: '#c26f68', size: 0.008, amount: 0.35 } },
  // Peyer's patch: aggregated lymphoid follicles of the ileum — paler (whitish-pink) and matte, cobbled by
  // the follicle domes; no villi over the domes (micro level: the follicle-associated epithelium)
  { key: 'peyer_patch', name: 'Лимфоидная ткань (пейерова бляшка)', color: '#f4d0c6', rough: 0.45, wet: 0.65, bump: 0.6, pattern: P.glandular, micro: 'epithelium' },
  { key: 'colon_mucosa', name: 'Слизистая толстой кишки', color: '#dfa39b', rough: 0.25, wet: 0.85, bump: 0.5, pattern: P.mucosa, micro: 'crypts', vary: { to: '#c8736c', size: 0.01, amount: 0.35 } },
  { key: 'ear_canal_skin', name: 'Кожа слухового прохода', color: '#d39a80', rough: 0.5, wet: 0.2, bump: 0.35, pattern: P.skin, micro: 'skin_cells' },
  { key: 'middle_ear_mucosa', name: 'Слизистая барабанной полости', color: '#e6b2a6', rough: 0.25, wet: 0.7, bump: 0.3, pattern: P.mucosa, micro: 'epithelium' },
  { key: 'cochlea_lining', name: 'Перепончатый лабиринт', color: '#efd6c6', rough: 0.3, wet: 0.7, bump: 0.3, pattern: P.smooth, micro: 'hair_cells' },
  { key: 'serosa', name: 'Серозная оболочка', color: '#d9ab96', rough: 0.25, wet: 0.7, bump: 0.25, pattern: P.smooth, vary: { to: '#c48b7a', size: 0.014, amount: 0.4 } },
  { key: 'bladder_lining', name: 'Слизистая мочевого пузыря', color: '#d49f92', rough: 0.25, wet: 0.8, bump: 0.5, pattern: P.mucosa, micro: 'epithelium' },

  // ── skeleton ──
  { key: 'bone', name: 'Кость', color: '#e3d5b9', rough: 0.7, wet: 0.05, bump: 0.5, pattern: P.bone, micro: 'osteons', vary: { to: '#c9ae82', size: 0.02, amount: 0.42 } },
  { key: 'bone_marrow', name: 'Костный мозг', color: '#9c4139', rough: 0.5, wet: 0.5, bump: 0.6, pattern: P.glandular },
  { key: 'cartilage', name: 'Хрящ', color: '#d9dbd5', rough: 0.42, wet: 0.45, bump: 0.15, pattern: P.smooth, micro: 'chondrocytes', vary: { to: '#c5c6c1', size: 0.012, amount: 0.4 } },
  { key: 'disc', name: 'Межпозвонковый диск', color: '#d3d3c4', rough: 0.4, wet: 0.3, bump: 0.2, pattern: P.fibers },
  { key: 'tooth', name: 'Зубная эмаль', color: '#f3eee0', rough: 0.15, wet: 0.4, bump: 0.05, pattern: P.enamel },

  // ── muscle ──
  { key: 'muscle', name: 'Мышечная ткань', color: '#7a3731', rough: 0.5, wet: 0.33, bump: 0.6, pattern: P.fibers, micro: 'muscle_fibers', vary: { to: '#a55a50', size: 0.012, amount: 0.24 } },
  { key: 'diaphragm', name: 'Диафрагма', color: '#87403a', rough: 0.5, wet: 0.33, bump: 0.5, pattern: P.fibers, micro: 'muscle_fibers', vary: { to: '#ae6358', size: 0.012, amount: 0.24 } },
  { key: 'tendon', name: 'Сухожилие', color: '#c9bda6', rough: 0.35, wet: 0.3, bump: 0.3, pattern: P.fibers },

  // ── heart / vessels ──
  { key: 'myocardium', name: 'Миокард', color: '#76352f', rough: 0.35, wet: 0.6, bump: 0.5, pattern: P.fibers, micro: 'cardiomyocytes', vary: { to: '#a0574d', size: 0.010, amount: 0.24 } },
  { key: 'epicardial_fat', name: 'Эпикардиальная жировая ткань', color: '#e2c486', rough: 0.4, wet: 0.5, bump: 0.5, pattern: P.glandular, vary: { to: '#cf9f5f', size: 0.007, amount: 0.45 } },
  { key: 'endocardium', name: 'Эндокард', color: '#a94e48', rough: 0.2, wet: 0.9, bump: 0.3, pattern: P.mucosa, micro: 'rbc', vary: { to: '#8d3835', size: 0.009, amount: 0.35 } },
  // right atrium and ventricle: venous blood (the atlas colour convention, between the left heart and vein_lumen)
  { key: 'endocardium_venous', name: 'Эндокард правых отделов сердца', color: '#8c5350', rough: 0.2, wet: 0.9, bump: 0.3, pattern: P.mucosa, micro: 'rbc', vary: { to: '#754340', size: 0.009, amount: 0.35 } },
  { key: 'artery', name: 'Стенка артерии', color: '#97403a', rough: 0.3, wet: 0.6, bump: 0.15, pattern: P.smooth, vary: { to: '#a9564c', size: 0.014, amount: 0.35 } },
  { key: 'artery_lumen', name: 'Внутренняя оболочка артерии', color: '#a2535a', rough: 0.18, wet: 0.95, bump: 0.2, pattern: P.mucosa, micro: 'rbc', vary: { to: '#86414d', size: 0.007, amount: 0.3 } },
  { key: 'vein', name: 'Стенка вены', color: '#4c5870', rough: 0.3, wet: 0.6, bump: 0.15, pattern: P.smooth, vary: { to: '#5e6a80', size: 0.014, amount: 0.4 } },
  { key: 'vein_lumen', name: 'Внутренняя оболочка вены', color: '#7a5058', rough: 0.2, wet: 0.9, bump: 0.2, pattern: P.mucosa, micro: 'rbc', vary: { to: '#63404e', size: 0.007, amount: 0.3 } },
  { key: 'valve', name: 'Клапан', color: '#e9dccd', rough: 0.3, wet: 0.6, bump: 0.1, pattern: P.smooth },

  // ── organs ──
  { key: 'lung', name: 'Лёгочная ткань', color: '#c69f9a', rough: 0.45, wet: 0.5, bump: 0.6, pattern: P.glandular, micro: 'alveoli', vary: { to: '#867a7d', size: 0.008, amount: 0.72 } },
  { key: 'liver', name: 'Печень', color: '#5f322a', rough: 0.3, wet: 0.7, bump: 0.35, pattern: P.glandular, micro: 'hepatocytes', vary: { to: '#76463a', size: 0.016, amount: 0.55 } },
  { key: 'gallbladder', name: 'Жёлчный пузырь', color: '#474d2c', rough: 0.3, wet: 0.7, bump: 0.2, pattern: P.smooth, vary: { to: '#5d5a34', size: 0.013, amount: 0.5 } },
  { key: 'spleen', name: 'Селезёнка', color: '#59303c', rough: 0.35, wet: 0.6, bump: 0.3, pattern: P.glandular, vary: { to: '#6d434b', size: 0.012, amount: 0.45 } },
  { key: 'pancreas', name: 'Поджелудочная железа', color: '#d9b38a', rough: 0.45, wet: 0.5, bump: 0.7, pattern: P.glandular, vary: { to: '#c4926f', size: 0.008, amount: 0.5 } },
  { key: 'kidney', name: 'Почка', color: '#753c33', rough: 0.3, wet: 0.6, bump: 0.25, pattern: P.glandular, micro: 'nephrons', vary: { to: '#8a5145', size: 0.014, amount: 0.5 } },
  { key: 'adrenal', name: 'Надпочечник', color: '#cca055', rough: 0.45, wet: 0.5, bump: 0.5, pattern: P.glandular, vary: { to: '#b7813f', size: 0.006, amount: 0.45 } },
  { key: 'bladder', name: 'Мочевой пузырь', color: '#d8aa99', rough: 0.35, wet: 0.6, bump: 0.3, pattern: P.fibers, vary: { to: '#c38a7a', size: 0.016, amount: 0.45 } },
  { key: 'ureter', name: 'Мочеточник', color: '#dfb9a2', rough: 0.35, wet: 0.6, bump: 0.2, pattern: P.smooth },
  { key: 'thyroid', name: 'Щитовидная железа', color: '#a4594b', rough: 0.35, wet: 0.6, bump: 0.5, pattern: P.glandular, vary: { to: '#b97567', size: 0.007, amount: 0.45 } },
  { key: 'gi_wall', name: 'Стенка пищеварительного тракта', color: '#d9a893', rough: 0.25, wet: 0.7, bump: 0.25, pattern: P.smooth, vary: { to: '#c58674', size: 0.015, amount: 0.5 } },
  { key: 'colon_wall', name: 'Стенка толстой кишки', color: '#d3ab8d', rough: 0.3, wet: 0.65, bump: 0.3, pattern: P.smooth, vary: { to: '#bf8a70', size: 0.018, amount: 0.5 } },
  { key: 'stomach_wall', name: 'Стенка желудка', color: '#d59f8c', rough: 0.25, wet: 0.7, bump: 0.25, pattern: P.smooth, vary: { to: '#bd7a6a', size: 0.02, amount: 0.5 } },
  { key: 'airway_wall', name: 'Стенка дыхательных путей', color: '#cd988c', rough: 0.35, wet: 0.5, bump: 0.3, pattern: P.fibers },

  // ── nervous ──
  { key: 'brain_gray', name: 'Серое вещество (кора мозга)', color: '#d2a798', rough: 0.4, wet: 0.6, bump: 0.4, pattern: P.brain, micro: 'neurons', vary: { to: '#bd8274', size: 0.012, amount: 0.5 } },
  { key: 'brain_white', name: 'Белое вещество', color: '#eadfd2', rough: 0.4, wet: 0.5, bump: 0.2, pattern: P.brain, micro: 'neurons' },
  { key: 'cerebellum', name: 'Кора мозжечка', color: '#c89c8c', rough: 0.4, wet: 0.6, bump: 0.6, pattern: P.brain, micro: 'neurons', vary: { to: '#a56f60', size: 0.012, amount: 0.45 } },
  { key: 'spinal_cord', name: 'Спинной мозг', color: '#e8d9c1', rough: 0.4, wet: 0.5, bump: 0.2, pattern: P.fibers, micro: 'neurons' },
  { key: 'nerve', name: 'Нервная ткань (нерв)', color: '#e6d4a0', rough: 0.4, wet: 0.4, bump: 0.3, pattern: P.fibers, micro: 'axons', vary: { to: '#d6bd84', size: 0.014, amount: 0.4 } },
  { key: 'meninges', name: 'Мозговые оболочки', color: '#d8c4c8', rough: 0.3, wet: 0.6, bump: 0.2, pattern: P.smooth },
  // villous capillary tufts covered by a cuboidal epithelium in the ventricles of the brain: red, wet
  { key: 'choroid_plexus', name: 'Сосудистое сплетение', color: '#a84a43', rough: 0.3, wet: 0.85, bump: 0.8, pattern: P.papillae, micro: 'epithelium' },

  // ── eye ──
  { key: 'sclera', name: 'Склера', color: '#f3f0ea', rough: 0.3, wet: 0.7, bump: 0.1, pattern: P.smooth },
  { key: 'iris', name: 'Радужка', color: '#5a7a96', rough: 0.4, wet: 0.5, bump: 0.6, pattern: P.fibers },
  { key: 'pupil', name: 'Зрачок', color: '#0a0a0c', rough: 0.2, wet: 0.8, bump: 0.0, pattern: P.smooth },
  { key: 'retina', name: 'Сетчатка', color: '#c9533c', rough: 0.3, wet: 0.8, bump: 0.3, pattern: P.mucosa, micro: 'photoreceptors' },
  { key: 'optic_disc', name: 'Диск зрительного нерва', color: '#f0c898', rough: 0.3, wet: 0.8, bump: 0.2, pattern: P.smooth },
  { key: 'cornea', name: 'Роговица', color: '#dceeff', rough: 0.05, wet: 1.0, bump: 0.0, pattern: P.smooth },
  { key: 'lens', name: 'Хрусталик', color: '#f6f1d8', rough: 0.05, wet: 1.0, bump: 0.0, pattern: P.smooth },
  { key: 'eardrum', name: 'Барабанная перепонка', color: '#e9d7cc', rough: 0.3, wet: 0.5, bump: 0.1, pattern: P.fibers },
  { key: 'membrane', name: 'Мембрана', color: '#e6dcd4', rough: 0.3, wet: 0.6, bump: 0.1, pattern: P.smooth },
];

/** sRGB hex → linear RGB triple. */
export function hexToLinear(hex: string): [number, number, number] {
  const v = parseInt(hex.replace('#', ''), 16);
  const c = [(v >> 16) & 255, (v >> 8) & 255, v & 255].map((x) => {
    const s = x / 255;
    return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return [c[0], c[1], c[2]];
}
