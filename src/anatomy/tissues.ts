/**
 * Central tissue table. Modules reference tissues by key (SdfNode `t` field / tag()).
 * Colours are sRGB hex; the registry converts them to linear for the shader.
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
  { key: 'subcutis', name: 'Подкожная жировая клетчатка', color: '#e6c46e', rough: 0.45, wet: 0.45, bump: 0.5, pattern: P.glandular, micro: 'adipocytes' },
  { key: 'fat', name: 'Жировая ткань', color: '#efd27c', rough: 0.45, wet: 0.45, bump: 0.5, pattern: P.glandular, micro: 'adipocytes' },

  // ── mucosa / linings ──
  { key: 'mucosa', name: 'Слизистая оболочка', color: '#d9736f', rough: 0.22, wet: 0.9, bump: 0.5, pattern: P.mucosa, micro: 'epithelium' },
  { key: 'nasal_mucosa', name: 'Слизистая носа', color: '#d46a69', rough: 0.2, wet: 0.95, bump: 0.55, pattern: P.mucosa, micro: 'cilia' },
  { key: 'airway_mucosa', name: 'Слизистая дыхательных путей', color: '#e3928c', rough: 0.2, wet: 0.9, bump: 0.45, pattern: P.mucosa, micro: 'cilia' },
  { key: 'alveolar', name: 'Альвеолярный эпителий', color: '#eaa6a4', rough: 0.3, wet: 0.8, bump: 0.6, pattern: P.glandular, micro: 'alveoli' },
  { key: 'oral_mucosa', name: 'Слизистая полости рта', color: '#d0646a', rough: 0.2, wet: 0.95, bump: 0.4, pattern: P.mucosa, micro: 'epithelium' },
  { key: 'gum', name: 'Десна', color: '#d97a82', rough: 0.3, wet: 0.8, bump: 0.3, pattern: P.mucosa, micro: 'epithelium' },
  { key: 'tongue', name: 'Язык', color: '#c95b62', rough: 0.35, wet: 0.85, bump: 0.9, pattern: P.papillae, micro: 'taste_buds' },
  { key: 'pharynx_mucosa', name: 'Слизистая глотки', color: '#cf6a6c', rough: 0.2, wet: 0.9, bump: 0.5, pattern: P.mucosa, micro: 'epithelium' },
  { key: 'esophagus_mucosa', name: 'Слизистая пищевода', color: '#dc8c84', rough: 0.25, wet: 0.85, bump: 0.5, pattern: P.mucosa, micro: 'epithelium' },
  { key: 'stomach_mucosa', name: 'Слизистая желудка', color: '#cf5e5a', rough: 0.18, wet: 1.0, bump: 0.7, pattern: P.mucosa, micro: 'gastric_pits' },
  { key: 'intestine_mucosa', name: 'Слизистая тонкой кишки', color: '#e3a49a', rough: 0.3, wet: 0.9, bump: 0.9, pattern: P.papillae, micro: 'villi' },
  // Peyer's patch: aggregated lymphoid follicles of the ileum — paler (whitish-pink) and matte, cobbled by
  // the follicle domes; no villi over the domes (micro level: the follicle-associated epithelium)
  { key: 'peyer_patch', name: 'Лимфоидная ткань (пейерова бляшка)', color: '#f4d0c6', rough: 0.45, wet: 0.65, bump: 0.6, pattern: P.glandular, micro: 'epithelium' },
  { key: 'colon_mucosa', name: 'Слизистая толстой кишки', color: '#e8b4a8', rough: 0.25, wet: 0.85, bump: 0.5, pattern: P.mucosa, micro: 'crypts' },
  { key: 'ear_canal_skin', name: 'Кожа слухового прохода', color: '#d39a80', rough: 0.5, wet: 0.2, bump: 0.35, pattern: P.skin, micro: 'skin_cells' },
  { key: 'middle_ear_mucosa', name: 'Слизистая барабанной полости', color: '#e6b2a6', rough: 0.25, wet: 0.7, bump: 0.3, pattern: P.mucosa, micro: 'epithelium' },
  { key: 'cochlea_lining', name: 'Перепончатый лабиринт', color: '#efd6c6', rough: 0.3, wet: 0.7, bump: 0.3, pattern: P.smooth, micro: 'hair_cells' },
  { key: 'serosa', name: 'Серозная оболочка', color: '#e8b49e', rough: 0.25, wet: 0.7, bump: 0.25, pattern: P.smooth },
  { key: 'bladder_lining', name: 'Слизистая мочевого пузыря', color: '#e0a49a', rough: 0.25, wet: 0.8, bump: 0.5, pattern: P.mucosa, micro: 'epithelium' },

  // ── skeleton ──
  { key: 'bone', name: 'Кость', color: '#e6d8ba', rough: 0.7, wet: 0.05, bump: 0.5, pattern: P.bone, micro: 'osteons' },
  { key: 'bone_marrow', name: 'Костный мозг', color: '#b8463e', rough: 0.5, wet: 0.5, bump: 0.6, pattern: P.glandular },
  { key: 'cartilage', name: 'Хрящ', color: '#cfdde3', rough: 0.35, wet: 0.35, bump: 0.15, pattern: P.smooth, micro: 'chondrocytes' },
  { key: 'disc', name: 'Межпозвонковый диск', color: '#d9dcd0', rough: 0.4, wet: 0.3, bump: 0.2, pattern: P.fibers },
  { key: 'tooth', name: 'Зубная эмаль', color: '#f3eee0', rough: 0.15, wet: 0.4, bump: 0.05, pattern: P.enamel },

  // ── muscle ──
  { key: 'muscle', name: 'Мышечная ткань', color: '#a8433c', rough: 0.4, wet: 0.5, bump: 0.6, pattern: P.fibers, micro: 'muscle_fibers' },
  { key: 'diaphragm', name: 'Диафрагма', color: '#b04a42', rough: 0.4, wet: 0.5, bump: 0.5, pattern: P.fibers, micro: 'muscle_fibers' },
  { key: 'tendon', name: 'Сухожилие', color: '#e9e2d4', rough: 0.35, wet: 0.3, bump: 0.3, pattern: P.fibers },

  // ── heart / vessels ──
  { key: 'myocardium', name: 'Миокард', color: '#9c3a33', rough: 0.35, wet: 0.6, bump: 0.5, pattern: P.fibers, micro: 'cardiomyocytes' },
  { key: 'epicardial_fat', name: 'Эпикардиальная жировая ткань', color: '#e8c878', rough: 0.4, wet: 0.5, bump: 0.5, pattern: P.glandular },
  { key: 'endocardium', name: 'Эндокард', color: '#b8504c', rough: 0.2, wet: 0.9, bump: 0.35, pattern: P.mucosa, micro: 'rbc' },
  // right atrium and ventricle: venous blood (the atlas colour convention, between the left heart and vein_lumen)
  { key: 'endocardium_venous', name: 'Эндокард правых отделов сердца', color: '#9e4c5e', rough: 0.2, wet: 0.9, bump: 0.35, pattern: P.mucosa, micro: 'rbc' },
  { key: 'artery', name: 'Стенка артерии', color: '#c4443a', rough: 0.3, wet: 0.6, bump: 0.15, pattern: P.smooth },
  { key: 'artery_lumen', name: 'Внутренняя оболочка артерии', color: '#d4605a', rough: 0.18, wet: 0.95, bump: 0.2, pattern: P.mucosa, micro: 'rbc' },
  { key: 'vein', name: 'Стенка вены', color: '#5a5aa0', rough: 0.3, wet: 0.6, bump: 0.15, pattern: P.smooth },
  { key: 'vein_lumen', name: 'Внутренняя оболочка вены', color: '#8a4a6a', rough: 0.2, wet: 0.9, bump: 0.2, pattern: P.mucosa, micro: 'rbc' },
  { key: 'valve', name: 'Клапан', color: '#efe2d6', rough: 0.3, wet: 0.6, bump: 0.1, pattern: P.smooth },

  // ── organs ──
  { key: 'lung', name: 'Лёгочная ткань', color: '#e3a0a2', rough: 0.45, wet: 0.5, bump: 0.6, pattern: P.glandular, micro: 'alveoli' },
  { key: 'liver', name: 'Печень', color: '#7d3024', rough: 0.3, wet: 0.7, bump: 0.35, pattern: P.glandular, micro: 'hepatocytes' },
  { key: 'gallbladder', name: 'Жёлчный пузырь', color: '#5b7d3e', rough: 0.3, wet: 0.7, bump: 0.2, pattern: P.smooth },
  { key: 'spleen', name: 'Селезёнка', color: '#6e2c45', rough: 0.35, wet: 0.6, bump: 0.3, pattern: P.glandular },
  { key: 'pancreas', name: 'Поджелудочная железа', color: '#e2bb8e', rough: 0.45, wet: 0.5, bump: 0.7, pattern: P.glandular },
  { key: 'kidney', name: 'Почка', color: '#8b3b2f', rough: 0.3, wet: 0.6, bump: 0.25, pattern: P.glandular, micro: 'nephrons' },
  { key: 'adrenal', name: 'Надпочечник', color: '#d9a040', rough: 0.45, wet: 0.5, bump: 0.5, pattern: P.glandular },
  { key: 'bladder', name: 'Мочевой пузырь', color: '#e2b0a0', rough: 0.35, wet: 0.6, bump: 0.3, pattern: P.fibers },
  { key: 'ureter', name: 'Мочеточник', color: '#e8c0a8', rough: 0.35, wet: 0.6, bump: 0.2, pattern: P.smooth },
  { key: 'thyroid', name: 'Щитовидная железа', color: '#a8443e', rough: 0.35, wet: 0.6, bump: 0.5, pattern: P.glandular },
  { key: 'gi_wall', name: 'Стенка пищеварительного тракта', color: '#e6b3a0', rough: 0.25, wet: 0.7, bump: 0.25, pattern: P.smooth },
  { key: 'colon_wall', name: 'Стенка толстой кишки', color: '#dfb796', rough: 0.3, wet: 0.65, bump: 0.3, pattern: P.smooth },
  { key: 'stomach_wall', name: 'Стенка желудка', color: '#e3a796', rough: 0.25, wet: 0.7, bump: 0.25, pattern: P.smooth },
  { key: 'airway_wall', name: 'Стенка дыхательных путей', color: '#e9c4bc', rough: 0.35, wet: 0.5, bump: 0.3, pattern: P.fibers },

  // ── nervous ──
  { key: 'brain_gray', name: 'Серое вещество (кора мозга)', color: '#d6aaa0', rough: 0.4, wet: 0.6, bump: 0.4, pattern: P.brain, micro: 'neurons' },
  { key: 'brain_white', name: 'Белое вещество', color: '#eee2d6', rough: 0.4, wet: 0.5, bump: 0.2, pattern: P.brain, micro: 'neurons' },
  { key: 'cerebellum', name: 'Кора мозжечка', color: '#cf9e94', rough: 0.4, wet: 0.6, bump: 0.6, pattern: P.brain, micro: 'neurons' },
  { key: 'spinal_cord', name: 'Спинной мозг', color: '#ecdcc4', rough: 0.4, wet: 0.5, bump: 0.2, pattern: P.fibers, micro: 'neurons' },
  { key: 'nerve', name: 'Нервная ткань (нерв)', color: '#f0dc9c', rough: 0.4, wet: 0.4, bump: 0.3, pattern: P.fibers, micro: 'axons' },
  { key: 'meninges', name: 'Мозговые оболочки', color: '#d8c4c8', rough: 0.3, wet: 0.6, bump: 0.2, pattern: P.smooth },
  // villous capillary tufts covered by a cuboidal epithelium in the ventricles of the brain: red, wet
  { key: 'choroid_plexus', name: 'Сосудистое сплетение', color: '#b8504a', rough: 0.3, wet: 0.85, bump: 0.8, pattern: P.papillae, micro: 'epithelium' },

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
