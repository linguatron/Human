/**
 * Quiz content: topics, label groups, labels the quizzes never ask about and the hand-checked
 * «Факты» questions. «Найди структуру» and «Что это?» questions are generated from the atlas itself
 * (labels seen from the teleport points and along the anatomy paths, see src/quiz/survey.ts).
 */
import type { SystemId } from '../anatomy/types';

export type QuizTopicId =
  | 'respiratory' | 'digestive' | 'cardio' | 'nervous' | 'sensory' | 'skeleton' | 'muscles' | 'lymph' | 'endocrine' | 'body' | 'all';

export interface QuizTopicDef {
  id: QuizTopicId;
  name: string;
  /** Label systems the topic asks about. */
  systems: SystemId[];
  /** One line for the topic list. */
  short: string;
}

const ALL_SYSTEMS: SystemId[] = [
  'integumentary', 'respiratory', 'digestive', 'cardiovascular', 'nervous', 'skeletal', 'sensory', 'urinary', 'muscular',
  'endocrine', 'immune', 'general',
];

export const QUIZ_TOPICS: QuizTopicDef[] = [
  { id: 'respiratory', name: 'Дыхательная система', systems: ['respiratory'], short: 'Нос, глотка, гортань, трахея, бронхи, лёгкие' },
  { id: 'digestive', name: 'Пищеварительная система', systems: ['digestive'], short: 'Рот, пищевод, желудок, кишечник, печень' },
  { id: 'cardio', name: 'Сердце и сосуды', systems: ['cardiovascular'], short: 'Камеры и клапаны сердца, артерии и вены' },
  { id: 'nervous', name: 'Нервная система', systems: ['nervous'], short: 'Головной и спинной мозг, нервы' },
  { id: 'sensory', name: 'Органы чувств', systems: ['sensory'], short: 'Глаз и ухо' },
  { id: 'skeleton', name: 'Скелет', systems: ['skeletal'], short: 'Кости, суставы, позвоночник' },
  { id: 'muscles', name: 'Мышцы', systems: ['muscular'], short: 'Скелетные мышцы и сухожилия' },
  { id: 'lymph', name: 'Лимфатическая и иммунная система', systems: ['immune'], short: 'Грудной проток, лимфатические узлы, тимус, селезёнка' },
  { id: 'endocrine', name: 'Эндокринные железы', systems: ['endocrine'], short: 'Гипофиз, эпифиз, щитовидная и околощитовидные железы, надпочечники' },
  { id: 'body', name: 'Внешнее строение тела', systems: ['integumentary', 'general'], short: 'Области тела и кожа' },
  { id: 'all', name: 'Все системы', systems: ALL_SYSTEMS, short: 'Вопросы обо всём теле вперемешку' },
];

export interface QuizGroupDef {
  id: string;
  /** Name in questions («Найдите: Сердце»); for a series, the answer of «Что это?». */
  name: string;
  /** Member label keys; a trailing * matches a key prefix. Keys missing in the atlas are ignored. */
  members: string[];
  /**
   * A series of look-alike structures (ribs, vertebrae): «Что это?» answers with the group name and
   * «Найди» asks for the group, not for one numbered member.
   */
  merge?: boolean;
  /**
   * Members are visibly different structures (skull bones, heart chambers): they may be offered as
   * answer options of each other. Otherwise parts of one organ (stomach, small intestine) are never
   * options of each other — from inside they look alike.
   */
  distinct?: boolean;
}

/**
 * Wholes and series over the atlas labels. A «Найди» question about a group accepts any member under
 * the crosshair (and a label of the same name: «Носовая полость» accepts the conchae).
 */
export const QUIZ_GROUPS: QuizGroupDef[] = [
  // series
  { id: 'ribs', name: 'Ребро', members: ['skel_rib_*'], merge: true },
  { id: 'vert_c', name: 'Шейный позвонок', members: ['skel_v_c3', 'skel_v_c4', 'skel_v_c5', 'skel_v_c6'], merge: true },
  { id: 'vert_t', name: 'Грудной позвонок', members: ['skel_v_t*'], merge: true },
  { id: 'vert_l', name: 'Поясничный позвонок', members: ['skel_v_l*'], merge: true },
  // skeleton
  { id: 'spine', name: 'Позвоночный столб', members: ['skel_v_*', 'skel_disc', 'skel_sacrum', 'skel_coccyx'] },
  { id: 'skull', name: 'Череп', distinct: true, members: [
    'skel_frontal', 'skel_parietal', 'skel_temporal', 'skel_occipital', 'skel_sphenoid', 'skel_ethmoid', 'skel_orbit',
    'skel_nasal_aperture', 'skel_maxilla', 'skel_zygomatic', 'skel_nasal_bone', 'skel_palate', 'skel_mandible'] },
  { id: 'sternum', name: 'Грудина', distinct: true, members: ['skel_manubrium', 'skel_sternum_body', 'skel_xiphoid'] },
  { id: 'hipbone', name: 'Тазовая кость', distinct: true, members: ['skel_ilium', 'skel_ischium', 'skel_pubis', 'skel_acetabulum'] },
  { id: 'hand', name: 'Кости кисти', distinct: true, members: ['skel_carpals', 'skel_metacarpals', 'skel_phalanges_hand'] },
  { id: 'foot', name: 'Кости стопы', distinct: true, members: ['skel_talus', 'skel_calcaneus', 'skel_tarsals', 'skel_metatarsals', 'skel_phalanges_foot'] },
  // respiratory
  { id: 'nasal', name: 'Носовая полость', distinct: true, members: [
    'resp_nasal_cavity', 'resp_concha_inf', 'resp_concha_mid', 'resp_concha_sup', 'resp_nasal_septum', 'resp_olfactory'] },
  { id: 'pharynx', name: 'Глотка', members: [
    'resp_nasopharynx', 'resp_oropharynx', 'resp_laryngopharynx', 'resp_piriform', 'resp_vallecula', 'resp_tubal_orifice', 'resp_adenoid'] },
  { id: 'larynx', name: 'Гортань', distinct: true, members: [
    'resp_larynx_inlet', 'resp_larynx_vestibule', 'resp_vestibular_folds', 'resp_larynx_ventricle', 'resp_vocal_folds',
    'resp_subglottis', 'resp_thyroid_cartilage', 'resp_cricoid', 'resp_arytenoid', 'resp_epiglottis'] },
  { id: 'bronchi', name: 'Бронхи', members: ['resp_bronchus_*', 'resp_bronchiole*'] },
  { id: 'lung_r', name: 'Правое лёгкое', members: ['resp_lung_r_*'] },
  { id: 'lung_l', name: 'Левое лёгкое', members: ['resp_lung_l_*'] },
  // digestive
  { id: 'stomach', name: 'Желудок', members: ['dig_cardia', 'dig_fundus', 'dig_stomach_body', 'dig_antrum', 'dig_pylorus'] },
  { id: 'small_int', name: 'Тонкая кишка', members: ['dig_duodenum', 'dig_papilla', 'dig_jejunum', 'dig_ileum'] },
  // (the caecum, the colon and the rectum are different questions; from inside they look alike: QUIZ_LOOKALIKE)
  { id: 'large_int', name: 'Толстая кишка', distinct: true, members: [
    'dig_cecum', 'dig_appendix', 'dig_ileocecal_valve', 'dig_ascending_colon', 'dig_transverse_colon', 'dig_descending_colon',
    'dig_sigmoid', 'dig_rectum', 'dig_anal_canal', 'dig_taenia'] },
  { id: 'liver', name: 'Печень', members: ['dig_liver_*'] },
  { id: 'mouth', name: 'Полость рта', distinct: true, members: [
    'dig_oral_cavity', 'dig_hard_palate', 'dig_soft_palate', 'dig_tongue', 'dig_gum', 'dig_incisor', 'dig_canine', 'dig_premolar', 'dig_molar'] },
  // heart and vessels
  { id: 'heart', name: 'Сердце', distinct: true, members: [
    'cardio_ra', 'cardio_raa', 'cardio_la', 'cardio_laa', 'cardio_rv', 'cardio_rvot', 'cardio_lv', 'cardio_lvot', 'cardio_ivs',
    'cardio_ias', 'cardio_fossa_ovalis', 'cardio_valve_*', 'cardio_papillary', 'cardio_chordae', 'cardio_moderator_band',
    'cardio_coronary_sulcus', 'cardio_ant_iv_sulcus', 'cardio_post_iv_sulcus', 'cardio_lca', 'cardio_lad', 'cardio_lcx',
    'cardio_rca', 'cardio_pda', 'cardio_diag', 'cardio_om', 'cardio_am', 'cardio_gcv', 'cardio_mcv', 'cardio_cs'] },
  { id: 'aorta', name: 'Аорта', members: ['cardio_aortic_root', 'cardio_aorta_asc', 'cardio_aortic_arch', 'cardio_aorta_desc', 'cardio_aorta_abd'] },
  // nervous system
  { id: 'brainstem', name: 'Ствол мозга', distinct: true, members: ['nerv_midbrain', 'nerv_pons', 'nerv_medulla'] },
  { id: 'cerebellum', name: 'Мозжечок', members: ['nerv_cerebellum', 'nerv_vermis'] },
  { id: 'ventricles', name: 'Желудочки мозга', members: [
    'nerv_lateral_ventricle', 'nerv_monro', 'nerv_third_ventricle', 'nerv_aqueduct', 'nerv_fourth_ventricle', 'nerv_*_recess'] },
  { id: 'spinal', name: 'Спинной мозг', members: ['nerv_spinal_cord', 'nerv_conus', 'nerv_filum'] },
  // sense organs
  { id: 'auricle', name: 'Ушная раковина', distinct: true, members: [
    'ear_auricle', 'ear_helix', 'ear_antihelix', 'ear_concha', 'ear_tragus', 'ear_antitragus', 'ear_lobule'] },
  { id: 'ossicles', name: 'Слуховые косточки', distinct: true, members: ['ear_malleus', 'ear_incus', 'ear_stapes'] },
  { id: 'labyrinth', name: 'Внутреннее ухо', distinct: true, members: ['ear_vestibule', 'ear_semicircular', 'ear_cochlea'] },
  { id: 'eye_muscles', name: 'Мышцы глазного яблока', members: ['eye_rectus_*', 'eye_oblique_*'] },
  // lymphatic system
  { id: 'thoracic_duct', name: 'Грудной проток', members: ['lym_cisterna', 'lym_thoracic_duct', 'lym_duct_arch', 'lym_duct_valve'] },
  { id: 'lymph_nodes', name: 'Лимфатические узлы', members: ['lym_nodes_*'] },
];

/**
 * Labels the quizzes never ask about: technical regions and names that only make sense in the
 * context of another structure.
 */
export const QUIZ_EXCLUDE: ReadonlySet<string> = new Set([
  'none',
  'skel_cranium', // the cranial cavity as seen when flying through bone
  'skel_nasal_cavity', // bony nasal cavity: the same place as «Носовая полость»
  'resp_bronchus_small', 'resp_bronchiole', // generic «мелкие бронхи» / «бронхиолы» around the modelled tree
  'cardio_pa_lobar', // a lobar pulmonary artery without a side / lobe
  'lym_efferent', 'lym_duct_valve', // generic vessels between the nodes; a valve inside the thoracic duct
]);

// ───────────────────────────── «Факты» ─────────────────────────────

export interface QuizFactDef {
  id: string;
  /** Topic of the question (it also appears in «Все системы»). */
  topic: Exclude<QuizTopicId, 'all'>;
  /** The question. */
  q: string;
  /**
   * Answer options, the CORRECT ONE FIRST (shown shuffled). Two options = true / false question
   * ['Верно', 'Неверно'] or ['Неверно', 'Верно'] (shown in that fixed order).
   */
  options: string[];
  /** Explanation shown after the answer (1–2 sentences). */
  why: string;
  /** Atlas label to review (card / teleport), if the question is about one structure. */
  ref?: string;
}

export const TF_OPTIONS = ['Верно', 'Неверно'] as const;

/**
 * Cavities recognisable from inside: the answers of «Где вы находитесь?» (a view inside another
 * cavity — a plain stretch of an artery, a bronchus — makes no fair question).
 */
export const QUIZ_PLACES: ReadonlySet<string> = new Set([
  'resp_nasal_cavity', 'resp_nasopharynx', 'resp_larynx_vestibule', 'resp_trachea', 'resp_carina', 'resp_alveoli', 'resp_frontal_sinus',
  'resp_bronchus_main_r', 'resp_bronchus_main_l',
  'dig_oral_cavity', 'dig_esophagus', 'dig_stomach_body', 'dig_duodenum', 'dig_jejunum', 'dig_cecum', 'dig_transverse_colon', 'dig_rectum',
  'cardio_ra', 'cardio_rv', 'cardio_la', 'cardio_lv', 'cardio_aortic_arch',
  'nerv_lateral_ventricle', 'nerv_third_ventricle', 'nerv_fourth_ventricle',
  'ear_canal', 'ear_tympanic', 'ear_cochlea', 'ear_vestibule', 'eye_anterior_chamber', 'eye_vitreous',
]);

/**
 * Cell-scale teleport points (group 'micro') whose cavity is recognisable by what is seen there:
 * the alveoli, the villi of the small intestine. Elsewhere (cilia of a bronchus, red cells in the
 * aorta) the cavity itself cannot be told at that scale: no «Что это?» question there.
 */
export const QUIZ_MICRO_PLACES: ReadonlySet<string> = new Set(['resp_alveoli', 'dig_jejunum']);

/**
 * Cavities that look alike from inside (an airway tube, a blood vessel): never the answer and an
 * option of the same «Где вы находитесь?» question. A trailing * matches a key prefix.
 */
export const QUIZ_LOOKALIKE: string[][] = [
  ['resp_trachea', 'resp_carina', 'resp_subglottis', 'resp_bronchus_*', 'resp_bronchiole*'],
  ['cardio_aort*', 'cardio_bct', 'cardio_cca*', 'cardio_ica*', 'cardio_eca*', 'cardio_sca*', 'cardio_axa', 'cardio_bra', 'cardio_rad',
    'cardio_uln', 'cardio_celiac', 'cardio_cha', 'cardio_splenic_a', 'cardio_lga', 'cardio_sma', 'cardio_renal*', 'cardio_cia*',
    'cardio_iia', 'cardio_eia', 'cardio_fem*', 'cardio_pop*', 'cardio_ata', 'cardio_pta', 'cardio_svc', 'cardio_bcv*', 'cardio_ijv*',
    'cardio_sclv*', 'cardio_ivc', 'cardio_hepatic_v', 'cardio_civ*', 'cardio_eiv', 'cardio_pt', 'cardio_rpa', 'cardio_lpa',
    'cardio_pa_*', 'cardio_pv_*', 'cardio_lca', 'cardio_lad', 'cardio_lcx', 'cardio_rca', 'cardio_pda', 'cardio_diag', 'cardio_om',
    'cardio_am', 'cardio_gcv', 'cardio_mcv', 'cardio_cs'],
  ['eye_vitreous', 'eye_retina', 'eye_posterior_chamber', 'eye_macula', 'eye_optic_disc'],
  ['ear_vestibule', 'ear_semicircular'],
  ['dig_oral_cavity', 'dig_vestibule', 'dig_mouth_opening', 'dig_fauces'],
  ['dig_cecum', 'dig_appendix', 'dig_ileocecal_valve', 'dig_ascending_colon', 'dig_transverse_colon', 'dig_descending_colon',
    'dig_sigmoid', 'dig_taenia', 'dig_rectum', 'dig_anal_canal'],
  ['resp_larynx_inlet', 'resp_larynx_vestibule', 'resp_larynx_ventricle', 'resp_subglottis'],
  ['resp_nasal_cavity', 'resp_nasal_vestibule'],
];

/**
 * Labels asked in another topic than their system's: regions of the body surface named after a bone
 * or a muscle belong to «Внешнее строение тела». (The pineal gland and the pituitary, system 'endocrine',
 * are asked in «Эндокринные железы».)
 */
export const QUIZ_TOPIC_OF: Readonly<Record<string, Exclude<QuizTopicId, 'all'>>> = {
  body_clavicle: 'body', body_scapula: 'body', body_elbow: 'body', body_wrist: 'body', body_thumb: 'body', body_fingers: 'body',
  body_knee: 'body', body_ankle: 'body', body_heel: 'body', body_toes: 'body', body_nape: 'body', body_flank: 'body',
  body_buttocks: 'body', body_calf: 'body',
};

// Hand-checked against the Russian anatomy textbooks (Сапин; Привес, Лысенков, Бушкович).
export const QUIZ_FACTS: QuizFactDef[] = [
  // ── дыхательная система
  { id: 'resp_main_bronchus', topic: 'respiratory', ref: 'resp_bronchus_main_r',
    q: 'Какой главный бронх короче, шире и идёт круче, так что вдохнутые предметы чаще попадают именно в него?',
    options: ['Правый главный бронх', 'Левый главный бронх', 'Промежуточный бронх', 'Сегментарный бронх'],
    why: 'Правый главный бронх короче (около 3 см против 4–5 см у левого), шире и почти продолжает направление трахеи.' },
  { id: 'resp_trachea_rings', topic: 'respiratory', ref: 'resp_trachea',
    q: 'Верно ли, что стенку трахеи поддерживают замкнутые хрящевые кольца?',
    options: ['Неверно', 'Верно'],
    why: 'Хрящи трахеи — 16–20 незамкнутых полуколец. Сзади их концы соединяет перепончатая стенка, к которой прилежит пищевод.' },
  { id: 'resp_voice', topic: 'respiratory', ref: 'resp_vocal_folds',
    q: 'Где образуется голос?',
    options: ['В гортани, голосовыми складками', 'В трахее', 'В носоглотке', 'В главных бронхах'],
    why: 'Звук рождают колебания голосовых складок гортани; глотка, рот и полость носа служат резонаторами.' },
  { id: 'resp_epiglottis', topic: 'respiratory', ref: 'resp_epiglottis',
    q: 'Какая структура при глотании прикрывает вход в гортань?',
    options: ['Надгортанник', 'Мягкое нёбо', 'Щитовидный хрящ', 'Нёбная миндалина'],
    why: 'При глотании гортань поднимается, а надгортанник наклоняется и прикрывает вход в неё — пища уходит в пищевод.' },
  { id: 'resp_gas_exchange', topic: 'respiratory', ref: 'resp_alveoli',
    q: 'Где кислород из воздуха переходит в кровь?',
    options: ['В альвеолах', 'В трахее', 'В главных бронхах', 'В носовой полости'],
    why: 'Газообмен идёт через тончайшую стенку альвеол и оплетающих их капилляров; общая площадь альвеол — десятки квадратных метров.' },
  { id: 'resp_lobes', topic: 'respiratory', ref: 'resp_lung_r_middle',
    q: 'Верно ли, что в правом лёгком три доли, а в левом — две?',
    options: ['Верно', 'Неверно'],
    why: 'Левое лёгкое меньше: часть левой половины грудной полости занимает сердце (на левом лёгком — сердечная вырезка).' },
  { id: 'resp_conchae', topic: 'respiratory', ref: 'resp_concha_inf',
    q: 'Что в носовой полости закручивает поток воздуха и помогает согреть и увлажнить его?',
    options: ['Носовые раковины', 'Носовая перегородка', 'Лобная пазуха', 'Преддверие носа'],
    why: 'Три носовые раковины с каждой стороны увеличивают площадь слизистой, а густая сеть её сосудов согревает воздух.' },
  { id: 'resp_rate', topic: 'respiratory',
    q: 'Сколько дыхательных движений в минуту делает взрослый человек в покое?',
    options: ['16–20', '4–6', '40–50', '80–100'],
    why: 'В покое взрослый делает 16–20 вдохов в минуту и вдыхает за один вдох около 0,5 л воздуха.' },

  // ── пищеварительная система
  { id: 'dig_longest', topic: 'digestive', ref: 'dig_jejunum',
    q: 'Какой отдел пищеварительного тракта самый длинный?',
    options: ['Тонкая кишка', 'Толстая кишка', 'Пищевод', 'Желудок'],
    why: 'Тонкая кишка у живого человека длиной несколько метров (в атласе — 3 м), толстая — около 1,5 м, пищевод — около 25 см.' },
  { id: 'dig_teeth', topic: 'digestive', ref: 'dig_molar',
    q: 'Сколько постоянных зубов у взрослого человека вместе с зубами мудрости?',
    options: ['32', '28', '36', '20'],
    why: 'В каждой половине челюсти 8 зубов: 2 резца, клык, 2 малых и 3 больших коренных зуба. Молочных зубов — 20.' },
  { id: 'dig_bile', topic: 'digestive', ref: 'dig_gallbladder',
    q: 'Верно ли, что жёлчь вырабатывается в жёлчном пузыре?',
    options: ['Неверно', 'Верно'],
    why: 'Жёлчь вырабатывает печень, а жёлчный пузырь лишь накапливает и сгущает её между приёмами пищи.' },
  { id: 'dig_largest_gland', topic: 'digestive', ref: 'dig_liver_right',
    q: 'Какая железа — самая крупная в теле человека?',
    options: ['Печень', 'Поджелудочная железа', 'Щитовидная железа', 'Околоушная слюнная железа'],
    why: 'Печень взрослого весит около 1,5 кг. Это главная «химическая лаборатория» тела: она обезвреживает вещества, запасает гликоген и вырабатывает жёлчь.' },
  { id: 'dig_pylorus', topic: 'digestive', ref: 'dig_pylorus',
    q: 'Какой мышечный жом отделяет желудок от двенадцатиперстной кишки?',
    options: ['Привратник', 'Кардия', 'Илеоцекальный клапан', 'Наружный сфинктер заднего прохода'],
    why: 'Привратник порциями пропускает содержимое желудка в двенадцатиперстную кишку.' },
  { id: 'dig_papilla', topic: 'digestive', ref: 'dig_papilla',
    q: 'Куда открываются общий жёлчный проток и проток поджелудочной железы?',
    options: ['В двенадцатиперстную кишку', 'В желудок', 'В тощую кишку', 'В слепую кишку'],
    why: 'Оба протока открываются на большом сосочке двенадцатиперстной кишки.' },
  { id: 'dig_appendix', topic: 'digestive', ref: 'dig_appendix',
    q: 'Верно ли, что червеобразный отросток (аппендикс) отходит от слепой кишки?',
    options: ['Верно', 'Неверно'],
    why: 'Аппендикс отходит от слепой кишки — начального отдела толстой кишки, обычно в правой подвздошной ямке.' },
  { id: 'dig_villi', topic: 'digestive', ref: 'dig_jejunum',
    q: 'Что многократно увеличивает площадь всасывания в тонкой кишке?',
    options: ['Круговые складки и ворсинки', 'Хрящевые полукольца', 'Ленты и вздутия', 'Мышечный жом'],
    why: 'Круговые складки, ворсинки и микроворсинки клеток увеличивают поверхность всасывания в сотни раз.' },

  // ── сердце и сосуды
  { id: 'cardio_thickest', topic: 'cardio', ref: 'cardio_lv',
    q: 'Какая камера сердца имеет самую толстую стенку?',
    options: ['Левый желудочек', 'Правый желудочек', 'Левое предсердие', 'Правое предсердие'],
    why: 'Левый желудочек нагнетает кровь в большой круг кровообращения: его стенка около 1 см и толще, у правого — 3–5 мм.' },
  { id: 'cardio_mitral', topic: 'cardio', ref: 'cardio_valve_mitral',
    q: 'Какой клапан расположен между левым предсердием и левым желудочком?',
    options: ['Митральный (двустворчатый)', 'Трёхстворчатый', 'Аортальный', 'Клапан лёгочного ствола'],
    why: 'Левое предсердно-желудочковое отверстие закрывает митральный клапан из двух створок; правое — трёхстворчатый.' },
  { id: 'cardio_pulm_veins', topic: 'cardio', ref: 'cardio_pv_rs',
    q: 'Верно ли, что по лёгочным венам течёт артериальная кровь, богатая кислородом?',
    options: ['Верно', 'Неверно'],
    why: 'Лёгочные вены несут насыщенную кислородом кровь из лёгких в левое предсердие, а лёгочные артерии — венозную кровь в лёгкие.' },
  { id: 'cardio_pt', topic: 'cardio', ref: 'cardio_pt',
    q: 'Какой сосуд выносит кровь из правого желудочка?',
    options: ['Лёгочный ствол', 'Аорта', 'Верхняя полая вена', 'Лёгочные вены'],
    why: 'Из правого желудочка венозная кровь уходит в лёгочный ствол и по лёгочным артериям — в лёгкие (малый круг).' },
  { id: 'cardio_coronary', topic: 'cardio', ref: 'cardio_lca',
    q: 'Какие артерии питают саму сердечную мышцу?',
    options: ['Венечные (коронарные) артерии', 'Лёгочные артерии', 'Общие сонные артерии', 'Подключичные артерии'],
    why: 'Правая и левая венечные артерии отходят от луковицы аорты сразу над аортальным клапаном.' },
  { id: 'cardio_ivc', topic: 'cardio', ref: 'cardio_ivc',
    q: 'Верно ли, что нижняя полая вена впадает в левое предсердие?',
    options: ['Неверно', 'Верно'],
    why: 'Обе полые вены — верхняя и нижняя — впадают в правое предсердие.' },
  { id: 'cardio_aorta', topic: 'cardio', ref: 'cardio_aorta_asc',
    q: 'Какая артерия — самая крупная в теле человека?',
    options: ['Аорта', 'Лёгочный ствол', 'Бедренная артерия', 'Общая сонная артерия'],
    why: 'Аорта начинается от левого желудочка; у её начала диаметр около 2,5–3 см. От неё отходят все артерии большого круга.' },
  { id: 'cardio_lig', topic: 'cardio', ref: 'cardio_lig_arteriosum',
    q: 'Что такое артериальная связка между лёгочным стволом и дугой аорты?',
    options: ['Заросший артериальный проток плода', 'Сухожилие сосочковой мышцы', 'Связка, на которой подвешено сердце', 'Остаток овального окна'],
    why: 'У плода артериальный (боталлов) проток сбрасывает кровь из лёгочного ствола в аорту; после рождения он зарастает.' },

  // ── нервная система
  { id: 'nerv_motor', topic: 'nervous', ref: 'nerv_precentral_gyrus',
    q: 'В какой доле мозга лежит предцентральная извилина — первичная двигательная кора?',
    options: ['В лобной', 'В теменной', 'В височной', 'В затылочной'],
    why: 'Предцентральная извилина лежит в лобной доле впереди центральной борозды и управляет произвольными движениями.' },
  { id: 'nerv_visual', topic: 'nervous', ref: 'nerv_occipital_lobe',
    q: 'Где находится первичная зрительная кора?',
    options: ['В затылочной доле, по краям шпорной борозды', 'В лобной доле', 'В височной доле', 'В мозжечке'],
    why: 'Зрительная информация от сетчатки приходит в кору затылочной доли — по берегам шпорной борозды.' },
  { id: 'nerv_callosum', topic: 'nervous', ref: 'nerv_corpus_callosum',
    q: 'Какая структура соединяет правое и левое полушария большого мозга?',
    options: ['Мозолистое тело', 'Мост', 'Таламус', 'Мозжечок'],
    why: 'Мозолистое тело — самая крупная спайка мозга: около 200 миллионов нервных волокон связывают кору двух полушарий.' },
  { id: 'nerv_cord_end', topic: 'nervous', ref: 'nerv_conus',
    q: 'Верно ли, что спинной мозг взрослого заканчивается на уровне I–II поясничных позвонков?',
    options: ['Верно', 'Неверно'],
    why: 'Ниже мозгового конуса в позвоночном канале идут только корешки спинномозговых нервов — конский хвост.' },
  { id: 'nerv_cranial', topic: 'nervous', ref: 'nerv_vagus',
    q: 'Сколько пар черепных нервов у человека?',
    options: ['12', '31', '8', '24'],
    why: 'От головного мозга отходят 12 пар черепных нервов (блуждающий — X пара), от спинного — 31 пара спинномозговых.' },
  { id: 'nerv_sciatic', topic: 'nervous', ref: 'nerv_sciatic',
    q: 'Какой нерв — самый толстый и длинный в теле?',
    options: ['Седалищный', 'Бедренный', 'Блуждающий', 'Срединный'],
    why: 'Седалищный нерв выходит из таза через большое седалищное отверстие и иннервирует заднюю поверхность бедра, голень и стопу.' },
  { id: 'nerv_csf', topic: 'nervous', ref: 'nerv_lateral_ventricle',
    q: 'Где вырабатывается спинномозговая жидкость (ликвор)?',
    options: ['В сосудистых сплетениях желудочков мозга', 'В мозжечке', 'В гипофизе', 'В спинномозговых нервах'],
    why: 'Сосудистые сплетения желудочков вырабатывают около 500 мл ликвора в сутки; одновременно его около 150 мл.' },
  { id: 'nerv_cerebellum', topic: 'nervous', ref: 'nerv_cerebellum',
    q: 'Какой отдел мозга отвечает за равновесие и точность движений?',
    options: ['Мозжечок', 'Гипофиз', 'Шишковидное тело', 'Обонятельная луковица'],
    why: 'Мозжечок сверяет задуманное движение с выполняемым и поддерживает равновесие и мышечный тонус.' },

  // ── органы чувств
  { id: 'sens_stapes', topic: 'sensory', ref: 'ear_stapes',
    q: 'Какая из слуховых косточек — самая маленькая кость в теле?',
    options: ['Стремя', 'Молоточек', 'Наковальня', 'Подъязычная кость'],
    why: 'Стремя длиной около 3 мм; его основание закрывает окно преддверия и передаёт колебания жидкости внутреннего уха.' },
  { id: 'sens_cornea', topic: 'sensory', ref: 'eye_cornea',
    q: 'Какая часть глаза преломляет свет сильнее всего?',
    options: ['Роговица', 'Хрусталик', 'Стекловидное тело', 'Радужка'],
    why: 'Роговица даёт около двух третей преломляющей силы глаза (около 40 диоптрий), хрусталик — около 20, зато меняет её при аккомодации.' },
  { id: 'sens_blind_spot', topic: 'sensory', ref: 'eye_optic_disc',
    q: 'Верно ли, что слепое пятно — это место выхода зрительного нерва из глаза?',
    options: ['Верно', 'Неверно'],
    why: 'В диске зрительного нерва нет палочек и колбочек, поэтому изображение, попавшее на него, не воспринимается.' },
  { id: 'sens_eustachian', topic: 'sensory', ref: 'ear_eustachian',
    q: 'Что соединяет барабанную полость с носоглоткой?',
    options: ['Слуховая (евстахиева) труба', 'Наружный слуховой проход', 'Улитка', 'Полукружные каналы'],
    why: 'Слуховая труба выравнивает давление по обе стороны барабанной перепонки — поэтому при глотании «отпускает» уши в самолёте.' },
  { id: 'sens_cochlea', topic: 'sensory', ref: 'ear_cochlea',
    q: 'Где находятся рецепторы слуха?',
    options: ['В улитке', 'В полукружных каналах', 'В барабанной полости', 'В ушной раковине'],
    why: 'Спиральный (кортиев) орган улитки превращает колебания жидкости внутреннего уха в нервные импульсы.' },
  { id: 'sens_canals', topic: 'sensory', ref: 'ear_semicircular',
    q: 'Что воспринимают полукружные каналы внутреннего уха?',
    options: ['Повороты головы', 'Звук', 'Давление в барабанной полости', 'Запах'],
    why: 'Три полукружных канала лежат в трёх взаимно перпендикулярных плоскостях; их рецепторы чувствуют угловые ускорения головы.' },
  { id: 'sens_eye_colour', topic: 'sensory', ref: 'eye_iris',
    q: 'Верно ли, что цвет глаз определяется пигментом хрусталика?',
    options: ['Неверно', 'Верно'],
    why: 'Цвет глаз зависит от количества и распределения пигмента меланина в радужке; хрусталик прозрачен.' },
  { id: 'sens_macula', topic: 'sensory', ref: 'eye_macula',
    q: 'В каком месте сетчатки острота зрения максимальна?',
    options: ['В центральной ямке жёлтого пятна', 'В диске зрительного нерва', 'На периферии сетчатки', 'Рядом с ресничным телом'],
    why: 'В центральной ямке плотнее всего лежат колбочки, а слои сетчатки над ними раздвинуты — свет падает прямо на рецепторы.' },

  // ── скелет
  { id: 'skel_count', topic: 'skeleton',
    q: 'Сколько костей в скелете взрослого человека?',
    options: ['Около 206', 'Около 120', 'Около 300', 'Около 450'],
    why: 'У новорождённого костей больше: часть из них позже срастается (например, кости таза и крестцовые позвонки).' },
  { id: 'skel_femur', topic: 'skeleton', ref: 'skel_femur',
    q: 'Какая кость — самая длинная и прочная в теле человека?',
    options: ['Бедренная', 'Большеберцовая', 'Плечевая', 'Малоберцовая'],
    why: 'Бедренная кость составляет около четверти роста и выдерживает нагрузки во много раз больше веса тела.' },
  { id: 'skel_atlas', topic: 'skeleton', ref: 'skel_v_c1',
    q: 'Верно ли, что у атланта (I шейного позвонка) нет тела?',
    options: ['Верно', 'Неверно'],
    why: 'Атлант — кольцо из двух дуг. Он вращается вместе с головой вокруг зуба осевого позвонка.' },
  { id: 'skel_ribs', topic: 'skeleton', ref: 'skel_rib_1',
    q: 'Сколько пар рёбер у человека?',
    options: ['12', '10', '14', '24'],
    why: 'I–VII пары — истинные рёбра (крепятся к грудине), VIII–X — ложные, XI–XII — колеблющиеся.' },
  { id: 'skel_patella', topic: 'skeleton', ref: 'skel_patella',
    q: 'Какая кость лежит в сухожилии четырёхглавой мышцы бедра?',
    options: ['Надколенник', 'Таранная кость', 'Пяточная кость', 'Головка малоберцовой кости'],
    why: 'Надколенник — самая крупная сесамовидная кость: он увеличивает рычаг четырёхглавой мышцы при разгибании голени.' },
  { id: 'skel_cervical', topic: 'skeleton', ref: 'skel_v_c3',
    q: 'Сколько позвонков в шейном отделе позвоночника?',
    options: ['7', '5', '12', '4'],
    why: 'В позвоночнике 7 шейных, 12 грудных и 5 поясничных позвонков; крестец — 5 сросшихся позвонков, копчик — 3–5.' },
  { id: 'skel_mandible', topic: 'skeleton', ref: 'skel_mandible',
    q: 'Какая кость черепа подвижна?',
    options: ['Нижняя челюсть', 'Верхняя челюсть', 'Лобная кость', 'Скуловая кость'],
    why: 'Нижняя челюсть — единственная подвижная кость черепа: она сочленяется с височными костями височно-нижнечелюстными суставами.' },
  { id: 'skel_hyoid', topic: 'skeleton', ref: 'skel_hyoid',
    q: 'Верно ли, что подъязычная кость не образует суставов с другими костями?',
    options: ['Верно', 'Неверно'],
    why: 'Подъязычная кость подвешена на мышцах и связках между нижней челюстью и гортанью.' },

  // ── мышцы
  { id: 'mus_diaphragm', topic: 'muscles', ref: 'resp_diaphragm',
    q: 'Какая мышца — главная дыхательная?',
    options: ['Диафрагма', 'Большая грудная мышца', 'Трапециевидная мышца', 'Прямая мышца живота'],
    why: 'Сокращаясь, купол диафрагмы опускается и увеличивает объём грудной полости — происходит вдох.' },
  { id: 'mus_biceps', topic: 'muscles', ref: 'musc_biceps',
    q: 'Что делает двуглавая мышца плеча (бицепс)?',
    options: ['Сгибает руку в локтевом суставе', 'Разгибает руку в локтевом суставе', 'Отводит плечо в сторону', 'Сжимает пальцы в кулак'],
    why: 'Бицепс сгибает предплечье и поворачивает его ладонью вверх; разгибает руку в локте трёхглавая мышца.' },
  { id: 'mus_achilles', topic: 'muscles', ref: 'musc_achilles',
    q: 'Сухожилием какой мышцы является ахиллово (пяточное) сухожилие?',
    options: ['Трёхглавой мышцы голени', 'Четырёхглавой мышцы бедра', 'Передней большеберцовой мышцы', 'Двуглавой мышцы бедра'],
    why: 'Пяточное сухожилие — общее сухожилие икроножной и камбаловидной мышц, самое прочное в теле.' },
  { id: 'mus_deltoid', topic: 'muscles', ref: 'musc_deltoid',
    q: 'Какая мышца отводит плечо — поднимает руку в сторону?',
    options: ['Дельтовидная', 'Большая грудная', 'Двуглавая мышца плеча', 'Трёхглавая мышца плеча'],
    why: 'Дельтовидная мышца покрывает плечевой сустав и поднимает руку в сторону до горизонтали.' },
  { id: 'mus_smallest', topic: 'muscles', ref: 'ear_stapedius',
    q: 'Верно ли, что самая маленькая скелетная мышца человека находится в среднем ухе?',
    options: ['Верно', 'Неверно'],
    why: 'Это стременная мышца: она натягивает стремя и смягчает слишком громкие звуки.' },
  { id: 'mus_eye', topic: 'muscles', ref: 'eye_rectus_lateral',
    q: 'Сколько прямых мышц поворачивают глазное яблоко?',
    options: ['Четыре', 'Две', 'Шесть', 'Три'],
    why: 'Четыре прямые мышцы (верхняя, нижняя, медиальная и латеральная) и две косые — всего шесть мышц глазного яблока.' },
  { id: 'mus_scm', topic: 'muscles', ref: 'mus_sternocleidomastoid',
    q: 'Какая мышца при сокращении с одной стороны наклоняет голову в свою сторону и поворачивает лицо в противоположную?',
    options: ['Грудино-ключично-сосцевидная', 'Трапециевидная', 'Дельтовидная', 'Большая грудная'],
    why: 'Грудино-ключично-сосцевидная мышца идёт от грудины и ключицы к сосцевидному отростку височной кости.' },
  { id: 'mus_pull', topic: 'muscles', ref: 'musc_triceps',
    q: 'Верно ли, что мышца может только тянуть, но не толкать?',
    options: ['Верно', 'Неверно'],
    why: 'Мышца лишь укорачивается при сокращении. Обратное движение выполняет мышца-антагонист: бицепс сгибает локоть, трицепс разгибает.' },

  // ── внешнее строение тела
  { id: 'body_skin_area', topic: 'body',
    q: 'Верно ли, что площадь кожи взрослого человека — около 1,5–2 м²?',
    options: ['Верно', 'Неверно'],
    why: 'Кожа — наружный покров тела площадью 1,5–2 м²; она защищает, участвует в терморегуляции и несёт множество рецепторов.' },
  { id: 'body_navel', topic: 'body', ref: 'body_navel',
    q: 'Что такое пупок?',
    options: ['Рубец на месте пупочного кольца, через которое проходила пуповина', 'Вход в брюшную полость', 'Лимфатический узел', 'Выход протока железы'],
    why: 'До рождения через пупочное кольцо проходили сосуды пуповины; после рождения кольцо зарастает рубцом.' },
  { id: 'body_axilla', topic: 'body', ref: 'body_axilla',
    q: 'Как называется углубление между плечом и боковой стенкой груди?',
    options: ['Подмышечная впадина', 'Локтевая ямка', 'Подключичная ямка', 'Яремная вырезка'],
    why: 'В глубине подмышечной впадины проходят подмышечные артерия и вена, нервы плечевого сплетения, лежат лимфатические узлы.' },
  { id: 'body_nails', topic: 'body', ref: 'body_nails',
    q: 'Верно ли, что ногти — производные кожи?',
    options: ['Верно', 'Неверно'],
    why: 'Ногти, как и волосы, — роговые производные эпидермиса; ноготь растёт из ногтевого корня примерно на 3 мм в месяц.' },
  { id: 'body_adams_apple', topic: 'body', ref: 'body_adams_apple',
    q: 'Что образует кадык — выступ на передней поверхности шеи?',
    options: ['Щитовидный хрящ гортани', 'Подъязычная кость', 'Перстневидный хрящ', 'Щитовидная железа'],
    why: 'Выступ гортани образуют сходящиеся под углом пластинки щитовидного хряща; у мужчин угол острее и выступ заметнее.' },

  // ── лимфатическая и иммунная система
  { id: 'lym_duct_end', topic: 'lymph', ref: 'lym_duct_arch',
    q: 'Куда впадает грудной проток?',
    options: ['В левый венозный угол', 'В правое предсердие', 'В воротную вену', 'В нижнюю полую вену'],
    why: 'Грудной проток впадает в левый венозный угол — место слияния левых внутренней яремной и подключичной вен; так лимфа возвращается в кровь.' },
  { id: 'lym_cisterna', topic: 'lymph', ref: 'lym_cisterna',
    q: 'Как называется расширенное начало грудного протока в брюшной полости?',
    options: ['Цистерна грудного протока', 'Венозный угол', 'Кишечный ствол', 'Лимфатический синус'],
    why: 'Цистерна лежит на уровне XII грудного – II поясничного позвонков позади аорты; в неё впадают поясничные и кишечный стволы.' },
  { id: 'lym_right_duct', topic: 'lymph', ref: 'lym_right_duct',
    q: 'Верно ли, что правый лимфатический проток собирает лимфу от правой половины головы и шеи, правой руки и правой половины грудной клетки?',
    options: ['Верно', 'Неверно'],
    why: 'Правый проток собирает лимфу примерно с четверти тела, всю остальную лимфу несёт грудной проток.' },
  { id: 'lym_thymus_t', topic: 'lymph', ref: 'lym_thymus',
    q: 'В каком органе созревают Т-лимфоциты?',
    options: ['В вилочковой железе (тимусе)', 'В селезёнке', 'В лимфатических узлах', 'В печени'],
    why: 'Т-лимфоциты созревают и проходят отбор в тимусе — буква «Т» в их названии и означает «тимус».' },
  { id: 'lym_thymus_age', topic: 'lymph', ref: 'lym_thymus',
    q: 'Верно ли, что вилочковая железа с возрастом становится всё больше?',
    options: ['Неверно', 'Верно'],
    why: 'Тимус крупнее всего к половому созреванию, затем он уменьшается и постепенно замещается жировой тканью.' },
  { id: 'lym_valves', topic: 'lymph', ref: 'lym_thoracic_duct',
    q: 'Что не даёт лимфе течь по лимфатическим сосудам обратно?',
    options: ['Клапаны', 'Мышечные сфинктеры', 'Реснички эпителия', 'Давление в артериях'],
    why: 'Лимфатические сосуды и протоки снабжены многочисленными клапанами, которые пропускают лимфу только в сторону сердца.' },
  { id: 'lym_node_role', topic: 'lymph', ref: 'lym_nodes_cervical',
    q: 'Какую работу выполняют лимфатические узлы?',
    options: ['Фильтруют лимфу и участвуют в иммунной защите', 'Вырабатывают жёлчь', 'Образуют эритроциты', 'Вырабатывают гормон роста'],
    why: 'В узлах лимфа очищается от микробов и чужеродных частиц, здесь размножаются и активируются лимфоциты; поэтому при инфекции узлы увеличиваются.' },
  { id: 'lym_spleen', topic: 'lymph', ref: 'dig_spleen',
    q: 'Какой орган фильтрует кровь и удаляет из неё старые эритроциты?',
    options: ['Селезёнка', 'Вилочковая железа', 'Нёбная миндалина', 'Поджелудочная железа'],
    why: 'Селезёнка лежит в левом подреберье: в её красной пульпе разрушаются старые эритроциты, в белой размножаются лимфоциты.' },
  { id: 'lym_ring', topic: 'lymph', ref: 'resp_tonsil',
    q: 'Что образуют нёбные, глоточная, язычная и трубные миндалины?',
    options: ['Лимфоэпителиальное глоточное кольцо', 'Артериальный круг большого мозга', 'Пупочное кольцо', 'Фиброзное кольцо'],
    why: 'Кольцо миндалин (Пирогова — Вальдейера) окружает вход в глотку и первым встречает микробов из вдыхаемого воздуха и пищи.' },
  { id: 'lym_chyle', topic: 'lymph', ref: 'lym_intestinal_trunk',
    q: 'Почему после жирной еды лимфа кишечного ствола молочно-белая?',
    options: ['В ней много всосавшихся жиров', 'В ней много эритроцитов', 'В ней много жёлчи', 'В ней много кальция'],
    why: 'Жиры из кишки всасываются в лимфатические капилляры ворсинок; такую лимфу называют хилусом.' },

  // ── эндокринные железы
  { id: 'endo_master', topic: 'endocrine', ref: 'nerv_pituitary',
    q: 'Какая железа внутренней секреции управляет работой многих других желёз?',
    options: ['Гипофиз', 'Щитовидная железа', 'Надпочечник', 'Шишковидное тело'],
    why: 'Гормоны гипофиза регулируют щитовидную железу, кору надпочечников, половые железы и рост; сам гипофиз подчиняется гипоталамусу.' },
  { id: 'endo_sella', topic: 'endocrine', ref: 'nerv_pituitary',
    q: 'Где лежит гипофиз?',
    options: ['В турецком седле клиновидной кости', 'В стенке III желудочка мозга', 'На верхнем полюсе почки', 'Впереди трахеи'],
    why: 'Гипофиз лежит в гипофизарной ямке турецкого седла и ножкой (воронкой) связан с гипоталамусом.' },
  { id: 'endo_iodine', topic: 'endocrine', ref: 'resp_thyroid_gland',
    q: 'Для синтеза гормонов какой железы необходим йод?',
    options: ['Щитовидной железы', 'Поджелудочной железы', 'Надпочечника', 'Вилочковой железы'],
    why: 'Тироксин и трийодтиронин содержат йод; при его нехватке щитовидная железа разрастается — развивается зоб.' },
  { id: 'endo_insulin', topic: 'endocrine', ref: 'dig_pancreas',
    q: 'Какие клетки вырабатывают инсулин?',
    options: ['Бета-клетки островков поджелудочной железы', 'Клетки коры надпочечника', 'Клетки печени', 'Клетки щитовидной железы'],
    why: 'Островки Лангерганса составляют 1–2 % массы поджелудочной железы: бета-клетки выделяют инсулин, снижающий уровень глюкозы, альфа-клетки — глюкагон, повышающий его.' },
  { id: 'endo_adrenaline', topic: 'endocrine', ref: 'dig_adrenal',
    q: 'Какая часть надпочечника выделяет адреналин?',
    options: ['Мозговое вещество', 'Корковое вещество', 'Капсула', 'Клубочковая зона'],
    why: 'Мозговое вещество выделяет адреналин и норадреналин, а кора — кортизол, альдостерон и половые гормоны.' },
  { id: 'endo_parathyroid_ca', topic: 'endocrine', ref: 'endo_parathyroid',
    q: 'Верно ли, что околощитовидные железы регулируют уровень кальция в крови?',
    options: ['Верно', 'Неверно'],
    why: 'Паратгормон повышает уровень кальция в крови, а кальцитонин щитовидной железы понижает его.' },
  { id: 'endo_parathyroid_n', topic: 'endocrine', ref: 'endo_parathyroid',
    q: 'Сколько обычно околощитовидных желёз у человека?',
    options: ['Четыре', 'Две', 'Одна', 'Шесть'],
    why: 'Обычно две верхние и две нижние околощитовидные железы лежат на задней поверхности долей щитовидной железы.' },
  { id: 'endo_melatonin', topic: 'endocrine', ref: 'nerv_pineal',
    q: 'Какой гормон шишковидное тело (эпифиз) выделяет в темноте?',
    options: ['Мелатонин', 'Адреналин', 'Инсулин', 'Тироксин'],
    why: 'Мелатонин согласует суточные ритмы сна и бодрствования со сменой дня и ночи; на свету его выработка падает.' },
  { id: 'endo_no_ducts', topic: 'endocrine',
    q: 'Верно ли, что железы внутренней секреции выделяют гормоны прямо в кровь, без выводных протоков?',
    options: ['Верно', 'Неверно'],
    why: 'У эндокринных желёз нет выводных протоков: гормоны поступают в кровь и лимфу и разносятся по всему телу.' },
];
