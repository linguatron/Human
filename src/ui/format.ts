/**
 * Pure formatting / filtering helpers for the overlay UI (no DOM access — unit-tested in node).
 */
import type { LabelDef, LayerId, Poi, PoiGroup, SystemId } from '../anatomy/types';
import { POI_GROUP_NAMES, SYSTEM_NAMES, UNLISTED } from '../anatomy/types';
import type { AimTarget, QualityId, Region } from '../app/state';

/** Russian layer names (UI + toasts). */
export const LAYER_NAMES: Record<LayerId, string> = {
  body: 'Кожа и полости',
  skeleton: 'Скелет',
  organs: 'Органы',
  vessels: 'Сосуды',
  nervous: 'Нервная система',
  glass: 'Прозрачные структуры',
  muscles: 'Мышцы',
  // (never named apart: types.ts UNLISTED)
  gut: 'Органы',
};

/** One-line explanation of what each layer contains. */
export const LAYER_HINTS: Record<LayerId, string> = {
  body: 'Кожа, слизистые, стенки дыхательных путей, рта, пищевода и уха',
  skeleton: 'Кости, зубы, хрящи',
  organs: 'Сердце, лёгкие, печень, желудок, кишечник, почки, глаза…',
  vessels: 'Аорта, полые вены, артерии и вены',
  nervous: 'Головной и спинной мозг, нервы',
  glass: 'Роговица, хрусталик, перепонки, клапаны',
  muscles: 'Скелетные мышцы, сухожилия, апоневрозы',
  gut: 'Сердце, лёгкие, печень, желудок, кишечник, почки, глаза…',
};

/** Short captions for the quality presets. */
export const QUALITY_HINTS: Record<QualityId, string> = {
  low: 'Быстрее всего — для слабых компьютеров',
  medium: 'Баланс скорости и деталей',
  high: 'Больше деталей вблизи',
  ultra: 'Максимум деталей — мощная видеокарта',
};

/** Accent colour per organ system (HUD dot, info card chip, mini-map). */
export const SYSTEM_COLORS: Record<SystemId, string> = {
  integumentary: '#f2b8a0',
  respiratory: '#7cc7ff',
  digestive: '#ffb14e',
  cardiovascular: '#ff5c6c',
  nervous: '#ffe066',
  skeletal: '#e8e0cc',
  sensory: '#c39bff',
  urinary: '#5fd6c4',
  muscular: '#d9645a',
  endocrine: '#8fe08a',
  immune: '#b48cf2',
  general: '#b4b8c4',
};

const NBSP = ' ';

/** Round to `sig` significant digits (sig ≥ 1). Non-finite and 0 pass through. */
export function roundSig(v: number, sig = 2): number {
  if (!Number.isFinite(v) || v === 0) return v;
  const k = Math.floor(Math.log10(Math.abs(v))) + 1 - sig;
  const f = Math.pow(10, -k);
  // the extra division avoids most binary artefacts (0.30000000000000004)
  return Math.round(v * f) / f;
}

/** Number with 2 significant digits and a decimal comma (value expected ≥ 0). */
export function formatSig2(v: number): string {
  if (!Number.isFinite(v)) return '—';
  if (v === 0) return '0';
  const r = roundSig(v, 2);
  const mag = Math.floor(Math.log10(Math.abs(r)));
  const decimals = Math.max(0, 1 - mag);
  return r.toFixed(decimals).replace('.', ',');
}

const LENGTH_UNITS: { f: number; u: string }[] = [
  { f: 1, u: 'м' },
  { f: 1e-2, u: 'см' },
  { f: 1e-3, u: 'мм' },
  { f: 1e-6, u: 'мкм' },
];

/**
 * Length in metres → «25 см», «1,2 мм», «7,5 мкм», «2,0 м» (2 significant digits).
 * The value is rounded first so that 0.00999 becomes «1,0 см», not «10 мм».
 */
export function formatLength(m: number): string {
  if (!Number.isFinite(m)) return '—';
  if (m <= 0) return `0${NBSP}м`;
  const r = roundSig(m, 2);
  for (const { f, u } of LENGTH_UNITS) {
    if (r >= f * 0.99999) return `${formatSig2(r / f)}${NBSP}${u}`;
  }
  const last = LENGTH_UNITS[LENGTH_UNITS.length - 1];
  return `${formatSig2(r / last.f)}${NBSP}${last.u}`;
}

/** Observer size. Alias of formatLength kept for readability at call sites. */
export const formatScale = formatLength;

/** Speed in m/s → «1,0 м/с», «4,8 мм/с», «0 м/с». */
export function formatSpeed(mps: number): string {
  if (!Number.isFinite(mps) || mps < 1e-9) return `0${NBSP}м/с`;
  return `${formatLength(mps)}/с`;
}

/** Large counts → «950», «12 тыс.», «1,2 млн». */
export function formatCount(n: number): string {
  if (!Number.isFinite(n) || n < 0) return '—';
  if (n < 1000) return String(Math.round(n));
  if (n < 1e6) return `${formatSig2(n / 1e3)}${NBSP}тыс.`;
  if (n < 1e9) return `${formatSig2(n / 1e6)}${NBSP}млн`;
  return `${formatSig2(n / 1e9)}${NBSP}млрд`;
}

/** Familiar objects of a given typical size (metres) for «Вы размером с …». */
const SIZE_REFS: [number, string][] = [
  [1.7, 'с человека'],
  [0.6, 'с собаку'],
  [0.25, 'с кошку'],
  [0.08, 'с мышь'],
  [0.025, 'с жука'],
  [0.006, 'с муравья'],
  [0.002, 'с блоху'],
  [0.0007, 'с песчинку'],
  [0.0002, 'с пылинку'],
  [0.00007, 'с толщину волоса'],
  [0.00003, 'с клетку кожи'],
  [0.0000075, 'с эритроцит'],
];

/** Nearest (in log scale) familiar object for an observer size: «с муравья». */
export function sizeComparison(m: number): string {
  if (!Number.isFinite(m) || m <= 0) return '';
  const l = Math.log(m);
  let best = SIZE_REFS[0];
  for (const r of SIZE_REFS) if (Math.abs(Math.log(r[0]) - l) < Math.abs(Math.log(best[0]) - l)) best = r;
  return best[1];
}

/**
 * Position of a size on a logarithmic ruler between `min` and `max` → 0..1 (clamped).
 */
export function logPosition(v: number, min: number, max: number): number {
  if (!(v > 0) || !(min > 0) || !(max > min)) return 0;
  const t = (Math.log(v) - Math.log(min)) / (Math.log(max) - Math.log(min));
  return Math.min(1, Math.max(0, t));
}

/** True when auto-scale currently shrinks the observer noticeably below the chosen size. */
export function isAutoShrunk(autoScale: boolean, effectiveScale: number, userScale: number): boolean {
  return autoScale && effectiveScale < userScale * 0.97;
}

export interface WhereText {
  /** Small line above the title («Снаружи — рядом:»). */
  kicker: string;
  /** Main title (structure name or a fallback). */
  title: string;
  /** Full single-line context («Снаружи — рядом: Голова»). */
  line: string;
  label: LabelDef | null;
  /** The text names the structure under the crosshair («в прицеле»), not the region. */
  aimed?: boolean;
}

/**
 * Axis-aligned box around the whole body (metres, see anatomy/landmarks.ts: 1.75 m, A-pose).
 * Used only for UI wording («рядом» makes no sense two metres away from the skin).
 */
export const BODY_BOX = { min: [-0.37, 0, -0.15] as const, max: [0.37, 1.765, 0.23] as const };

/** Distance (m) from a point to BODY_BOX; 0 inside the box. */
export function distanceToBody(p: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < 3; i++) {
    const v = p[i];
    if (!Number.isFinite(v)) return Infinity;
    const d = Math.max(BODY_BOX.min[i] - v, 0, v - BODY_BOX.max[i]);
    s += d * d;
  }
  return Math.sqrt(s);
}

/** Outside and farther than this from BODY_BOX → the HUD shows an overview instead of «рядом: …». */
export const FAR_FROM_BODY = 0.5;
/** Hysteresis band (m) so the wording does not flicker at the threshold. */
export const FAR_HYSTERESIS = 0.08;

/** Far-from-body state with hysteresis. */
export function isFarFromBody(dist: number, wasFar: boolean): boolean {
  return wasFar ? dist > FAR_FROM_BODY - FAR_HYSTERESIS : dist > FAR_FROM_BODY + FAR_HYSTERESIS;
}

/** Russian kicker of the aimed-structure wording («Снаружи — в прицеле:»). */
export function aimKicker(where: Region['where']): string {
  return `${where === 'cavity' ? 'Полость тела' : 'Снаружи'} — в прицеле:`;
}

/**
 * Context text for the region the observer is in.
 * @param far the observer is outside and far from the body: the nearest skin label is dropped.
 * @param aim structure under the crosshair chosen by ui/aim.ts (outside / body cavity only). Far
 *   from the body the overview stays unless the crosshair names something under the skin (x-ray,
 *   skin hidden): the skin region under the crosshair is not the subject of a whole-body view.
 */
export function describeRegion(region: Region, far = false, aim: AimTarget | null = null): WhereText {
  const aimed = aim?.label && (region.where === 'outside' || region.where === 'cavity') ? aim : null;
  const overview = far && region.where === 'outside';
  if (aimed && !(overview && (aimed.layer === 'body' || aimed.ring))) {
    const kicker = aimKicker(region.where);
    const title = aimed.label!.name?.trim() || 'Структура';
    return { kicker, title, line: `${kicker} ${title}`, label: aimed.label, aimed: true };
  }
  if (overview) {
    return { kicker: 'Снаружи', title: 'Тело человека', line: 'Снаружи · Тело человека', label: null };
  }
  const label = region.label;
  const name = label?.name?.trim() || '';
  let kicker: string;
  let title: string;
  switch (region.where) {
    case 'lumen':
      kicker = 'Внутри полости';
      title = name || 'Полость';
      break;
    case 'cavity':
      kicker = name ? 'Полость тела — рядом:' : 'Полость тела';
      title = name || 'Между органами';
      break;
    case 'solid':
      kicker = 'Внутри структуры (сквозь стены)';
      title = name || (region.layer ? LAYER_NAMES[region.layer] : 'Ткань');
      break;
    case 'outside':
    default:
      kicker = name ? 'Снаружи — рядом:' : 'Снаружи';
      title = name || 'Вне тела';
      break;
  }
  const line = kicker.endsWith(':') ? `${kicker} ${title}` : `${kicker} · ${title}`;
  return { kicker, title, line, label };
}

/** Russian system name, tolerant to unknown ids. */
export function systemName(id: string | undefined | null): string {
  if (!id) return '';
  return (SYSTEM_NAMES as Record<string, string>)[id] ?? '';
}

export function systemColor(id: string | undefined | null): string {
  return (id && (SYSTEM_COLORS as Record<string, string>)[id]) || SYSTEM_COLORS.general;
}

// ───────────────────────────── search ─────────────────────────────

/** Lower-case, ё→е, collapse whitespace. Keeps string length for Russian/Latin text. */
export function normalizeSearch(s: string): string {
  return s.toLowerCase().replace(/ё/g, 'е');
}

export function searchTokens(query: string): string[] {
  return normalizeSearch(query).split(/[\s,.;:!?«»"'()]+/).filter(Boolean);
}

/**
 * Match score of a POI for a query: -1 = no match, 0 = name starts with the query,
 * 1 = every token in the name, 2 = matched via description / group name.
 */
export function poiScore(poi: Poi, tokens: string[]): number {
  if (tokens.length === 0) return 0;
  const name = normalizeSearch(poi.name);
  const rest = normalizeSearch(`${poi.desc ?? ''} ${groupName(poi.group)}`);
  let inName = 0;
  for (const t of tokens) {
    if (name.includes(t)) inName++;
    else if (!rest.includes(t)) return -1;
  }
  if (inName === tokens.length) {
    const first = tokens[0];
    return name.startsWith(first) || name.includes(` ${first}`) ? 0 : 1;
  }
  return 2;
}

export function groupName(g: string): string {
  return (POI_GROUP_NAMES as Record<string, string>)[g] ?? 'Другое';
}

export interface PoiSection {
  group: PoiGroup | 'other';
  name: string;
  items: Poi[];
}

/**
 * Filter POIs by the query and group them in POI_GROUP_NAMES order (unknown groups last).
 * Inside a group: better matches first, original order otherwise (stable).
 */
export function groupPois(pois: Poi[], query = ''): PoiSection[] {
  const tokens = searchTokens(query);
  const order = Object.keys(POI_GROUP_NAMES) as PoiGroup[];
  const buckets = new Map<string, { poi: Poi; score: number; i: number }[]>();
  pois.forEach((poi, i) => {
    const score = poiScore(poi, tokens);
    if (score < 0) return;
    const key = order.includes(poi.group) ? poi.group : 'other';
    let b = buckets.get(key);
    if (!b) buckets.set(key, (b = []));
    b.push({ poi, score, i });
  });
  const out: PoiSection[] = [];
  for (const key of [...order, 'other'] as (PoiGroup | 'other')[]) {
    const b = buckets.get(key);
    if (!b || b.length === 0) continue;
    b.sort((a, c) => a.score - c.score || a.i - c.i);
    out.push({ group: key, name: key === 'other' ? 'Другое' : POI_GROUP_NAMES[key], items: b.map((x) => x.poi) });
  }
  return out;
}

/**
 * Locate the first token of `query` inside `text` for highlighting.
 * Returns [start, end) in `text` or null.
 */
export function highlightRange(text: string, query: string): [number, number] | null {
  const tokens = searchTokens(query);
  if (!tokens.length) return null;
  const norm = normalizeSearch(text);
  if (norm.length !== text.length) return null;
  let best: [number, number] | null = null;
  for (const t of tokens) {
    const i = norm.indexOf(t);
    if (i >= 0 && (!best || t.length > best[1] - best[0])) best = [i, i + t.length];
  }
  return best;
}

/** Current view settings a teleport may change. */
export interface ViewSettings { layers: Partial<Record<LayerId, boolean>>; xray: boolean }

/**
 * Human description of what a POI changes on arrival («Включит рентген», «Скроет: Кожа и полости»).
 * With `now`, only real changes are listed (points carry their complete recommended view).
 */
export function poiEffects(poi: Poi, now?: ViewSettings): string[] {
  const out: string[] = [];
  if (poi.xray !== undefined && (!now || poi.xray !== now.xray)) out.push(poi.xray ? 'Включит рентген' : 'Выключит рентген');
  if (poi.layers) {
    const on: string[] = [], off: string[] = [];
    for (const [k, v] of Object.entries(poi.layers)) {
      const n = LAYER_NAMES[k as LayerId];
      if (!n || UNLISTED.includes(k as LayerId) || (now && !!now.layers[k as LayerId] === !!v)) continue;
      (v ? on : off).push(n);
    }
    if (on.length) out.push(`Покажет: ${on.join(', ')}`);
    if (off.length) out.push(`Скроет: ${off.join(', ')}`);
  }
  return out;
}

/** Russian plural form: plural(5, 'точка', 'точки', 'точек') → 'точек'. */
export function plural(n: number, one: string, few: string, many: string): string {
  const a = Math.abs(Math.trunc(n)) % 100, b = a % 10;
  if (a > 10 && a < 20) return many;
  if (b === 1) return one;
  if (b >= 2 && b <= 4) return few;
  return many;
}

/** «1 FPS» colour class: ok / warn / bad. */
export function fpsLevel(fps: number): 'ok' | 'warn' | 'bad' {
  if (fps >= 45) return 'ok';
  if (fps >= 25) return 'warn';
  return 'bad';
}

/** Duration for the tours list: «40 с», «3 мин», «1 ч 05 мин» (rounded to whole minutes from 90 s). */
export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  if (seconds < 90) return `${Math.max(5, Math.round(seconds / 5) * 5)}${NBSP}с`;
  const min = Math.round(seconds / 60);
  if (min < 60) return `${min}${NBSP}мин`;
  return `${Math.floor(min / 60)}${NBSP}ч ${String(min % 60).padStart(2, '0')}${NBSP}мин`;
}

/** Date of a bookmark: «4 дек.» this year, «4 дек. 2025» otherwise; '' for unknown. */
export function formatDay(ms: number, now = Date.now()): string {
  if (!Number.isFinite(ms) || ms <= 0) return '';
  const d = new Date(ms), n = new Date(now);
  const months = ['янв.', 'февр.', 'марта', 'апр.', 'мая', 'июня', 'июля', 'авг.', 'сент.', 'окт.', 'нояб.', 'дек.'];
  const s = `${d.getDate()}${NBSP}${months[d.getMonth()]}`;
  return d.getFullYear() === n.getFullYear() ? s : `${s} ${d.getFullYear()}`;
}

/** Russian line breaking: no break after a short preposition or conjunction, between a number and what it counts, before a dash. */
export function glue(text: string): string {
  return text
    .replace(/(^|[\s(«])([А-Яа-яЁё]{1,2}) (?=\S)/g, '$1$2\u00a0')
    .replace(/(^|[\s(«\u00a0])([А-Яа-яЁё]{1,2}) (?=\S)/g, '$1$2\u00a0') // (two of them in a row)
    .replace(/(\d) (?=\S)/g, '$1\u00a0')
    .replace(/ (?=[—–] )/g, '\u00a0');
}
