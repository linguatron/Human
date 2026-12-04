/**
 * Question bank of the quizzes (pure, unit-tested): turns the atlas (labels, teleport points) and
 * the survey (src/quiz/survey.ts — what the HUD names, and from where) into questions.
 *
 *  - «Найди структуру»: a structure (or a group: «Сердце», «Желудок»…) the HUD names from at least one
 *    view; any label of the group / of the same name under the crosshair counts. The question sets the
 *    layers / x-ray of its best view; hints: the system and where to look, the teleport point it is
 *    seen from, «Показать» (teleport to the view).
 *  - «Что это?»: a view — the structure in the crosshair, or the cavity the observer is in — and four
 *    names of the same system. Options never include two names that could mean the same structure
 *    (names.ts confusable), parts of one organ that look alike (QUIZ_GROUPS without `distinct`) or a
 *    cavity next to an organ surface (a cavity view is answered by cavities, a surface by surfaces).
 *  - «Факты»: the hand-checked questions of src/data/quiz.ts.
 */
import type { LabelDef, Poi, SystemId } from '../anatomy/types';
import {
  QUIZ_EXCLUDE, QUIZ_FACTS, QUIZ_GROUPS, QUIZ_LOOKALIKE, QUIZ_MICRO_PLACES, QUIZ_PLACES, QUIZ_TOPIC_OF, QUIZ_TOPICS, TF_OPTIONS,
  type QuizFactDef, type QuizTopicDef, type QuizTopicId,
} from '../data/quiz';
import { baseName, compileGroups, confusable, matchKeys, type QuizGroup } from './names';
import type { SurveyView } from './survey';

export type QuestionKind = 'find' | 'what' | 'fact';
export type QuizMode = 'mixed' | QuestionKind;

export const QUIZ_MODES: QuizMode[] = ['mixed', 'find', 'what', 'fact'];
export const ROUND_SIZE = 10;
/** Kinds of a mixed round (in this order, before shuffling). */
const MIXED: Record<QuestionKind, number> = { find: 4, what: 3, fact: 3 };

/** A structure the quiz can name: one atlas name (all labels of that name) or a group. */
export interface Concept {
  id: string;
  name: string;
  system: SystemId;
  topic: Exclude<QuizTopicId, 'all'>;
  /** Labels it accepts under the crosshair / as the place. */
  keys: Set<string>;
  /** Label for the structure card. */
  ref: string;
  /** Views where the HUD names one of its labels, best first. */
  views: SurveyView[];
  /** Seen as a cavity the observer is in (lumen). */
  place: boolean;
  /** Seen in the crosshair: on the skin (body surface from outside) / inside the body. */
  skin: boolean;
  inner: boolean;
  group?: QuizGroup;
}

export interface FindQuestion {
  kind: 'find';
  concept: Concept;
  /** «Показать» goes here; its layers / x-ray are set when the question starts. */
  view: SurveyView;
  /** The teleport point the structure is seen from (hint), if any. */
  poi: Poi | null;
}

export interface WhatQuestion {
  kind: 'what';
  concept: Concept;
  view: SurveyView;
  /** The observer is inside the structure («Где вы находитесь?») rather than looking at it. */
  place: boolean;
  options: string[];
  correct: number;
}

export interface FactQuestion {
  kind: 'fact';
  def: QuizFactDef;
  options: string[];
  correct: number;
  /** Concept to review, if the fact is about one structure. */
  concept: Concept | null;
}

export type Question = FindQuestion | WhatQuestion | FactQuestion;

/** Deterministic random numbers (tests) — mulberry32. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffle<T>(a: T[], rand: () => number): T[] {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/** Topic of a label (its system, unless src/data/quiz.ts moves it), null: no topic. */
export function topicOfLabel(l: LabelDef): Exclude<QuizTopicId, 'all'> | null {
  const o = QUIZ_TOPIC_OF[l.key];
  if (o) return o;
  for (const t of QUIZ_TOPICS) if (t.id !== 'all' && t.systems.includes(l.system)) return t.id as Exclude<QuizTopicId, 'all'>;
  return null;
}

/** A label the quizzes may ask about: defined (name and description), not technical. */
export function askable(l: LabelDef | null | undefined): l is LabelDef {
  return !!l && !!l.key && !QUIZ_EXCLUDE.has(l.key) && !!l.name && l.name !== l.key && !!l.desc && l.desc.trim().length > 0;
}

/** «Факты» questions of a topic. */
export function factDefsFor(topic: QuizTopicId, facts: readonly QuizFactDef[] = QUIZ_FACTS): QuizFactDef[] {
  return facts.filter((f) => topic === 'all' || f.topic === topic);
}

/** A view of the skin from outside (body regions), as opposed to a structure inside the body. */
function isSkin(v: SurveyView): boolean {
  return v.aimed && v.where === 'outside' && v.layer === 'body';
}

/**
 * Score of a view as the «best» one of a structure (lower is better): teleport points first, then
 * nearest the point's own view; cell-scale points last (the structure is better seen at body scale).
 */
function viewRank(v: SurveyView): number {
  return (v.src.kind === 'poi' ? 0 : 10) + (v.scale < 2e-4 ? 20 : 0) + v.angle;
}

export class QuizBank {
  readonly concepts: Concept[] = [];
  /** Concept of each askable label (by key; for a series: the series). */
  readonly byKey = new Map<string, Concept>();
  /** Group concepts («Найди» only). */
  readonly groups: Concept[] = [];
  private readonly groupList: QuizGroup[];
  /** Cavities that look alike from inside (QUIZ_LOOKALIKE). */
  private readonly lookalikeSets: Set<string>[];
  private readonly poiById = new Map<string, Poi>();

  constructor(
    readonly labels: readonly LabelDef[],
    readonly pois: readonly Poi[],
    readonly views: readonly SurveyView[],
    /** Labels of the skin regions (survey: the outer body shape). */
    skinKeys: Iterable<string> = [],
    readonly facts: readonly QuizFactDef[] = QUIZ_FACTS,
  ) {
    const skinSet = new Set(skinKeys);
    for (const p of pois) this.poiById.set(p.id, p);
    this.groupList = compileGroups(QUIZ_GROUPS, labels);
    const allKeys = labels.filter((l) => !!l?.key).map((l) => l.key);
    this.lookalikeSets = QUIZ_LOOKALIKE.map((m) => matchKeys(m, allKeys));
    const merged = new Map<string, QuizGroup>();
    for (const g of this.groupList) if (g.def.merge) for (const k of g.keys) if (!merged.has(k)) merged.set(k, g);

    // one concept per atlas name (labels sharing a base name are one structure) or per series
    const byId = new Map<string, Concept>();
    for (const l of labels) {
      if (!askable(l)) continue;
      const topic = topicOfLabel(l);
      if (!topic) continue;
      const g = merged.get(l.key);
      const id = g ? `g:${g.def.id}` : `n:${baseName(l.name)}`;
      let c = byId.get(id);
      if (!c) {
        c = { id, name: g ? g.def.name : l.name.trim(), system: l.system, topic, keys: new Set(), ref: l.key, views: [], place: false, skin: false, inner: false, group: g };
        byId.set(id, c);
        this.concepts.push(c);
      } else if (!g && c.keys.size === 1) {
        // several labels of one name: name the structure without the parenthetical part
        c.name = l.name.replace(/\s*\([^)]*\)/g, '').trim() || c.name;
      }
      c.keys.add(l.key);
      if (skinSet.has(l.key)) c.skin = true;
      this.byKey.set(l.key, c);
    }
    for (const v of views) {
      const c = this.byKey.get(v.key);
      if (!c) continue;
      c.views.push(v);
      if (v.where === 'lumen') c.place = true;
      else if (v.aimed && isSkin(v)) c.skin = true;
      else if (v.aimed) c.inner = true;
    }
    for (const c of this.concepts) c.views.sort((a, b) => viewRank(a) - viewRank(b));

    // group concepts for «Найди» (wholes: «Сердце», «Желудок»; a series is already a concept)
    for (const g of this.groupList) {
      if (g.def.merge || g.keys.size < 2) continue;
      const keys = new Set<string>();
      let first: Concept | null = null;
      for (const k of g.keys) {
        const c = this.byKey.get(k);
        if (!c) continue;
        for (const kk of c.keys) keys.add(kk);
        if (!first) first = c;
      }
      // a label of the same name as the group belongs to it («Носовая полость»)
      const gb = baseName(g.def.name);
      for (const c of this.concepts) if (baseName(c.name) === gb) { for (const k of c.keys) keys.add(k); first = c; }
      if (!first) continue;
      const vs = this.views.filter((v) => keys.has(v.key)).sort((a, b) => viewRank(a) - viewRank(b));
      this.groups.push({
        id: `g:${g.def.id}`, name: g.def.name, system: first.system, topic: first.topic, keys, ref: first.ref, views: vs,
        place: vs.some((v) => v.where === 'lumen'), skin: vs.some((v) => v.aimed && isSkin(v)),
        inner: vs.some((v) => v.aimed && !isSkin(v)), group: g,
      });
    }
  }

  topic(id: QuizTopicId): QuizTopicDef {
    return QUIZ_TOPICS.find((t) => t.id === id) ?? QUIZ_TOPICS[QUIZ_TOPICS.length - 1];
  }

  private inTopic(c: { topic: string }, topic: QuizTopicId): boolean {
    return topic === 'all' || c.topic === topic;
  }

  // ───────────────────────────── «Найди» ─────────────────────────────

  /** Structures of a topic that can be found (seen from at least one view). */
  findTargets(topic: QuizTopicId): Concept[] {
    const out: Concept[] = [];
    const groupNames = new Set(this.groups.map((g) => baseName(g.name)));
    for (const c of this.concepts) {
      if (!this.inTopic(c, topic) || !c.views.length) continue;
      // a label of a group's name is asked as the group (it accepts the group's parts)
      if (groupNames.has(baseName(c.name))) continue;
      out.push(c);
    }
    for (const g of this.groups) if (this.inTopic(g, topic) && g.views.length) out.push(g);
    return out;
  }

  /** The teleport point a view comes from, or the nearest point with a cavity view (path views). */
  hintPoi(view: SurveyView): Poi | null {
    if (view.src.kind === 'poi') return this.poiById.get(view.src.poi) ?? null;
    let best: Poi | null = null, bd = Infinity;
    for (const v of this.views) {
      if (v.src.kind !== 'poi' || v.where !== 'lumen' || v.angle !== 0) continue;
      const d = Math.hypot(v.pos[0] - view.pos[0], v.pos[1] - view.pos[1], v.pos[2] - view.pos[2]);
      if (d < bd) { bd = d; best = this.poiById.get(v.src.poi) ?? null; }
    }
    return best;
  }

  private findQuestion(c: Concept): FindQuestion {
    const view = c.views[0];
    return { kind: 'find', concept: c, view, poi: this.hintPoi(view) };
  }

  // ───────────────────────────── «Что это?» ─────────────────────────────

  /**
   * Views that make a fair «Что это?» question about a concept of the topic: a cavity recognisable
   * from inside, or a structure in the crosshair — with enough wrong options of the same kind.
   */
  whatViews(topic: QuizTopicId): { c: Concept; view: SurveyView }[] {
    const cached = this.whatCache.get(topic);
    if (cached) return cached;
    const out: { c: Concept; view: SurveyView }[] = [];
    for (const c of this.concepts) {
      if (!this.inTopic(c, topic)) continue;
      for (const v of c.views) {
        if (v.where === 'lumen' && !QUIZ_PLACES.has(v.key)) continue;
        if (v.src.kind === 'poi' && this.poiById.get(v.src.poi)?.group === 'micro' && !QUIZ_MICRO_PLACES.has(v.key)) continue;
        if (!this.distractors(c, v, rng(1), topic)) continue;
        out.push({ c, view: v });
      }
    }
    this.whatCache.set(topic, out);
    return out;
  }

  private readonly whatCache = new Map<QuizTopicId, { c: Concept; view: SurveyView }[]>();

  /**
   * Three wrong options for a concept: same system (a topic of several systems: same topic), same
   * kind (cavities for a cavity, surfaces for a surface), none confusable with the answer or with
   * each other, no look-alike of the answer. Null when there are not enough.
   */
  distractors(c: Concept, view: SurveyView, rand: () => number, topic: QuizTopicId): Concept[] | null {
    const place = view.where === 'lumen';
    const skin = !place && isSkin(view);
    const ok = (d: Concept) => d !== c && !confusable(d.name, c.name) && !this.lookAlike(c, d, place);
    const sameSys = (d: Concept) => (topic === 'all' ? d.system === c.system : d.topic === c.topic);
    // the same kind of thing: a cavity, a region of the skin, a structure inside the body
    const kind = (d: Concept) => (place ? d.place : skin ? d.skin : d.inner || (!d.place && !d.skin && d.views.length === 0));
    const pool = this.concepts.filter((d) => sameSys(d) && ok(d) && kind(d));
    // nearest alternatives first: other parts of the same organ / bones of the same region
    // (for a cavity: only the cavities recognisable from inside — chambers of the heart, not its vessels)
    const sib = (d: Concept) => (!place || [...d.keys].some((k) => QUIZ_PLACES.has(k)))
      && this.groupList.some((g) => g.def.distinct && [...g.keys].some((k) => c.keys.has(k)) && [...g.keys].some((k) => d.keys.has(k)));
    const tiers = [
      pool.filter((d) => sib(d) && d.views.length > 0),
      pool.filter((d) => d.views.length > 0),
      pool,
    ];
    const picked: Concept[] = [];
    for (const tier of tiers) {
      for (const d of shuffle([...tier], rand)) {
        if (picked.length >= 3) break;
        if (picked.includes(d) || picked.some((p) => confusable(p.name, d.name))) continue;
        picked.push(d);
      }
    }
    return picked.length === 3 ? picked : null;
  }

  /**
   * Two concepts that cannot be told apart in a question: parts of one organ (a group without
   * `distinct`), one series, or — for a cavity the observer is in — cavities that look alike.
   */
  lookAlike(a: Concept, b: Concept, place = false): boolean {
    const ma = this.memberships(a), mb = this.memberships(b);
    if (ma.groups.some((g) => mb.groups.includes(g))) return true;
    return place && ma.sets.some((x) => mb.sets.includes(x));
  }

  /** Non-distinct groups and look-alike sets a concept belongs to (indices; cached). */
  private memberships(c: Concept): { groups: number[]; sets: number[] } {
    let m = this.memberCache.get(c);
    if (!m) {
      const has = (keys: Set<string>) => [...c.keys].some((k) => keys.has(k));
      m = {
        groups: this.groupList.flatMap((g, i) => (!g.def.distinct && has(g.keys) ? [i] : [])),
        sets: this.lookalikeSets.flatMap((s, i) => (has(s) ? [i] : [])),
      };
      this.memberCache.set(c, m);
    }
    return m;
  }

  private readonly memberCache = new Map<Concept, { groups: number[]; sets: number[] }>();

  private whatQuestion(c: Concept, view: SurveyView, rand: () => number, topic: QuizTopicId): WhatQuestion | null {
    const place = view.where === 'lumen';
    const ds = this.distractors(c, view, rand, topic);
    if (!ds) return null;
    const options = shuffle([c.name, ...ds.map((d) => d.name)], rand);
    return { kind: 'what', concept: c, view, place, options, correct: options.indexOf(c.name) };
  }

  // ───────────────────────────── «Факты» ─────────────────────────────

  factDefs(topic: QuizTopicId): QuizFactDef[] {
    return factDefsFor(topic, this.facts);
  }

  factQuestion(def: QuizFactDef, rand: () => number): FactQuestion {
    const tf = def.options.length === 2 && def.options.every((o) => (TF_OPTIONS as readonly string[]).includes(o));
    const options = tf ? [...TF_OPTIONS] : shuffle([...def.options], rand);
    const concept = def.ref ? this.byKey.get(def.ref) ?? null : null;
    return { kind: 'fact', def, options, correct: options.indexOf(def.options[0]), concept };
  }

  // ───────────────────────────── rounds ─────────────────────────────

  /**
   * How many questions of each kind one round of a topic can have: structures, counting the parts of
   * an organ that look alike once (a round asks about one of them).
   */
  available(topic: QuizTopicId): Record<QuestionKind, number> {
    let a = this.availCache.get(topic);
    if (!a) this.availCache.set(topic, (a = this.countAvailable(topic)));
    return a;
  }

  /** available() is known without computing (the topic list fills in over a few tasks). */
  availableCached(topic: QuizTopicId): Record<QuestionKind, number> | null {
    return this.availCache.get(topic) ?? null;
  }

  private readonly availCache = new Map<QuizTopicId, Record<QuestionKind, number>>();

  private countAvailable(topic: QuizTopicId): Record<QuestionKind, number> {
    const clusters = (cs: Concept[]) => new Set(cs.map((c) =>
      this.groupList.find((g) => !g.def.distinct && [...c.keys].some((k) => g.keys.has(k)))?.def.id ?? c.id)).size;
    return {
      find: clusters(this.findTargets(topic)),
      what: clusters([...new Set(this.whatViews(topic).map((x) => x.c))]),
      fact: this.factDefs(topic).length,
    };
  }

  /** Questions of a round (up to ROUND_SIZE; fewer when the topic has not enough). */
  round(topic: QuizTopicId, mode: QuizMode, rand: () => number = Math.random, size = ROUND_SIZE): Question[] {
    const want: Record<QuestionKind, number> = mode === 'mixed' ? { ...MIXED } : { find: 0, what: 0, fact: 0, [mode]: size };
    const used = new Set<string>();
    const usedKeys = new Set<string>();
    // one structure once per round, and at most one part of an organ whose parts look alike (two lobes
    // of the right lung, two parts of the small intestine are near-duplicate questions)
    const usedGroups = new Set<QuizGroup>();
    const alike = (c: Concept) => this.groupList.filter((g) => !g.def.distinct && [...c.keys].some((k) => g.keys.has(k)));
    const fresh = (c: Concept) => !used.has(c.id) && ![...c.keys].some((k) => usedKeys.has(k)) && !alike(c).some((g) => usedGroups.has(g));
    const take = (c: Concept) => { used.add(c.id); for (const k of c.keys) usedKeys.add(k); for (const g of alike(c)) usedGroups.add(g); };
    const out: Question[] = [];
    const count = (k: QuestionKind) => out.filter((q) => q.kind === k).length;

    // «Что это?»: one question per teleport point, unless the topic runs short
    const views = shuffle([...this.whatViews(topic)], rand); // (a copy: the list is cached)
    const usedSrc = new Set<string>();
    const addWhat = (n: number) => {
      for (const pass of [0, 1]) {
        for (const { c, view } of views) {
          if (n <= 0) return n;
          if (!fresh(c)) continue;
          const src = view.src.kind === 'poi' ? view.src.poi : `path:${view.src.path}`;
          if (pass === 0 && usedSrc.has(src)) continue;
          const q = this.whatQuestion(c, view, rand, topic);
          if (!q) continue;
          take(c);
          usedSrc.add(src);
          out.push(q);
          n--;
        }
      }
      return n;
    };
    const targets = shuffle(this.findTargets(topic), rand);
    const addFind = (n: number) => {
      for (const c of targets) {
        if (n <= 0) return n;
        if (!fresh(c)) continue;
        take(c);
        out.push(this.findQuestion(c));
        n--;
      }
      return n;
    };
    const facts = shuffle(this.factDefs(topic), rand);
    const addFact = (n: number) => {
      for (const f of facts) {
        if (n <= 0) return;
        if (out.some((q) => q.kind === 'fact' && q.def === f)) continue;
        // a fact about a structure another question of the round asks for would give the answer away
        if (f.ref && usedKeys.has(f.ref)) continue;
        out.push(this.factQuestion(f, rand));
        n--;
      }
    };
    // «Что это?» and «Найди» draw on the same structures: alternate so that both get some (a «Что это?»
    // first — it needs the most specific material: a view and options), then the facts
    for (let w = want.what, f = want.find; w > 0 || f > 0;) {
      const w0 = w, f0 = f;
      if (w > 0) w = addWhat(1) === 0 ? w - 1 : 0;
      if (f > 0) f = addFind(1) === 0 ? f - 1 : 0;
      if (w === w0 && f === f0) break;
    }
    addFact(want.fact);
    if (mode === 'mixed') {
      // a kind ran short (or shares its structures with another kind): top up from the others
      const need = () => size - out.length;
      addWhat(Math.min(need(), Math.max(0, want.what + 1 - count('what'))));
      addFind(need());
      addFact(need());
      addWhat(need());
    }
    // mixed rounds: the kinds interleaved
    return mode === 'mixed' ? shuffle(out, rand) : out;
  }
}
