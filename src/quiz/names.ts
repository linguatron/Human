/**
 * Name logic of the quizzes (pure, unit-tested): which atlas names mean the same structure, which
 * could be mistaken for each other (they never appear together among the answer options), and the
 * label groups of src/data/quiz.ts (a «Найди» target such as «Сердце» accepts every part of it).
 */
import type { LabelDef } from '../anatomy/types';
import type { QuizGroupDef } from '../data/quiz';

/** Lower case, ё → е, single spaces. */
export function norm(s: string): string {
  return s.toLowerCase().replace(/ё/g, 'е').replace(/\s+/g, ' ').trim();
}

/** Name without its parenthetical parts: «Печень (левая доля)» → «печень». */
export function baseName(name: string): string {
  return norm(name.replace(/\([^)]*\)/g, ' '));
}

/**
 * Words that do not identify a structure on their own («левая», «артерия», «мышца»…): two names
 * sharing only such words are different structures.
 */
const GENERIC_WORD = new RegExp('^(?:'
  + '(?:лев|прав|верхн|нижн|средн|передн|задн|внутренн|наружн|общ|больш|мал|глубок|поверхностн|длинн|коротк|латеральн|медиальн)'
  + '(?:ый|ая|ое|ого|ой|ий|яя|ее|его|ей|ие|ые|их|ых|ую|юю|ым|им)'
  + '|мышц[аыу]?|кост[ьи]|артери[яий]|вен[аы]?|нерв(?:а|ы|ов)?|част[ьи]|област[ьи]|дол[яи]|ветв[ьи]|борозд[аы]'
  + '|извилин[аы]|полост[ьи]|кишк[аи]|отросток|проток[и]?|желез[аы]|тело|ствол|сосуд(?:ы|ов)|связк[аи]|хрящ(?:и)?'
  + '|складк[аи]|ямк[аи]|углублени[ея]|оболочк[аи]|сухожили[ея]|головк[аи]|отдел|сторон[аы]|стенк[аи]'
  + ')$');

/** Prefix used to compare words of different grammatical forms (crude Russian stemming). */
const STEM = 5;

/** Short words that never identify a structure. */
const SHORT_WORDS = new Set(['над', 'под', 'для', 'без', 'при', 'его', 'или']);

const stemCache = new Map<string, string[]>();

/** Significant word stems of a name (generic and function words dropped; «нос», «лоб» kept). */
export function stems(name: string): string[] {
  const hit = stemCache.get(name);
  if (hit) return hit;
  const out: string[] = [];
  for (const w of norm(name).split(/[^a-zа-я0-9]+/)) {
    if (w.length < 3 || SHORT_WORDS.has(w) || GENERIC_WORD.test(w)) continue;
    out.push(w.slice(0, STEM));
  }
  if (stemCache.size > 4000) stemCache.clear();
  stemCache.set(name, out);
  return out;
}

/**
 * Two names that may describe the same or an overlapping structure, or differ only by side /
 * level («Правый желудочек» — «Левый желудочек», «Область ключицы» — «Ключица»,
 * «Мягкое нёбо» — «Мягкое нёбо и язычок»): never offered together as answer options.
 */
export function confusable(a: string, b: string): boolean {
  const ba = baseName(a), bb = baseName(b);
  if (ba === bb || ba.startsWith(`${bb} `) || bb.startsWith(`${ba} `)) return true;
  const sa = stems(a), sb = stems(b);
  for (const x of sa) for (const y of sb) if (x.startsWith(y) || y.startsWith(x)) return true;
  return false;
}

/** Compiled label groups: member keys (prefix patterns expanded against the atlas labels). */
export interface QuizGroup {
  def: QuizGroupDef;
  keys: Set<string>;
}

/** Label keys matching patterns (a * matches any run of characters); keys not in `all` are ignored. */
export function matchKeys(patterns: readonly string[], all: readonly string[]): Set<string> {
  const out = new Set<string>();
  for (const m of patterns) {
    if (!m.includes('*')) { if (all.includes(m)) out.add(m); continue; }
    const re = new RegExp(`^${m.split('*').map((x) => x.replace(/[.+?^${}()|[\]\\]/g, '\\$&')).join('.*')}$`);
    for (const k of all) if (re.test(k)) out.add(k);
  }
  return out;
}

/** Expand the group definitions against the labels of the atlas (missing members are ignored). */
export function compileGroups(defs: readonly QuizGroupDef[], labels: readonly LabelDef[]): QuizGroup[] {
  const all = labels.filter((l) => !!l?.key).map((l) => l.key);
  return defs.map((def) => ({ def, keys: matchKeys(def.members, all) }));
}

/** Groups that contain a label. */
export function groupsOf(groups: readonly QuizGroup[], key: string): QuizGroup[] {
  return groups.filter((g) => g.keys.has(key));
}

/** Two labels share a group (parts of one organ, one series): not distractors of each other. */
export function sameGroup(groups: readonly QuizGroup[], a: string, b: string): boolean {
  return groups.some((g) => g.keys.has(a) && g.keys.has(b));
}
