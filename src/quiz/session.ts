/**
 * Glue between App and the quizzes: prepares the question bank (survey in a worker, main-thread time
 * slices without workers), runs a round — sets the layers of a «Найди» question, teleports to a
 * «Что это?» view with the HUD masked, judges «Найди» by what the HUD names under the crosshair —
 * keeps the best results and hands view models to the UI (quiz bar, quiz panel).
 */
import type { Anatomy } from '../anatomy/registry';
import type { LabelDef, LayerId, Poi } from '../anatomy/types';
import { LAYERS, UNLISTED } from '../anatomy/types';
import type { AppState } from '../app/state';
import { QUIZ_TOPICS, type QuizTopicDef, type QuizTopicId } from '../data/quiz';
import { storage } from '../ui/dom';
import { LAYER_NAMES, systemName } from '../ui/format';
import { QuizBank, ROUND_SIZE, factDefsFor, type Concept, type Question, type QuestionKind, type QuizMode } from './bank';
import { MAX_TEXT_HINTS, QuizRound, type AnswerRecord, type Outcome } from './round';
import { BestStore, type BestScore } from './scores';
import { surveyTask, type SurveyResult, type SurveyView } from './survey';
import type { FromSurvey, ToSurvey } from './survey.worker';
import { gridBuffers } from '../sdf/grid';
import { restMapSpecs } from '../sdf/restMap';

/** The HUD must name the target this long (s) before a «Найди» question counts as found. */
export const FIND_DWELL = 0.45;
/** Main-thread survey slice per frame (ms) when workers are unavailable. */
const SLICE_MS = 3;

export interface QuizHost {
  readonly state: AppState;
  readonly anatomy: Anatomy;
  readonly pois: Poi[];
  /** Label the HUD names now («в прицеле» / «где я»), as on screen. */
  hudLabel(): LabelDef | null;
  /** Fade-teleport without the arrival toast / narration (the name would give the answer away). */
  teleportQuiet(p: { pos: Poi['pos']; look: Poi['look']; scale: number; layers: Record<LayerId, boolean>; xray: boolean }): void;
  /** A teleport fade is running. */
  teleporting(): boolean;
  /** Observer position (m). */
  position(): [number, number, number];
  /** Release the mouse (the options need it). */
  unlock(): void;
  /** Stop a running guided tour. */
  interruptTour(): void;
  toast(msg: string): void;
  /** View model changed (null: no round). */
  onChange(v: QuizView | null): void;
  /** The round ended (results). */
  onResults(r: QuizResults): void;
}

export interface QuizView {
  topic: QuizTopicDef;
  mode: QuizMode;
  /** 0-based question index and the round size. */
  index: number;
  count: number;
  score: number;
  phase: 'ask' | 'feedback';
  kind: QuestionKind;
  /** «Найдите структуру» / «Что в центре прицела?» / «Где вы находитесь?» / «Вопрос». */
  kicker: string;
  /** The name to find / the question text (empty for «Что это?»: the view is the question). */
  title: string;
  /** System colour of the question (null for facts of several systems). */
  system: LabelDef['system'] | null;
  options: string[] | null;
  chosen: number | null;
  correct: number | null;
  outcome: Outcome | null;
  /** Feedback line («Верно!», «Неверно. Правильный ответ: …»). */
  verdict: string;
  /** Explanation after the answer. */
  why: string;
  /** Hint lines shown so far («Найди»). */
  hints: string[];
  canHint: boolean;
  canShow: boolean;
  /** «Вернуть вид» («Что это?»: the observer moved away from the question's view). */
  canReturn: boolean;
  /** 0…1 while the HUD names the target («Найди»). */
  dwell: number;
  /** The structure to review (card) after the answer. */
  ref: LabelDef | null;
}

export interface QuizResultItem {
  kind: QuestionKind;
  /** What was asked («Найдите структуру», «Что в центре прицела?», the fact question). */
  question: string;
  /** The right answer (the structure for «Найди» / «Что это?»). */
  answer: string;
  /** The option chosen (what / fact), null otherwise. */
  chosen: string | null;
  outcome: Outcome;
  points: number;
  /** Structure card to review, and a view to fly to. */
  ref: LabelDef | null;
  view: SurveyView | null;
}

export interface QuizResults {
  topic: QuizTopicDef;
  mode: QuizMode;
  score: number;
  /** Questions answered (the round may have been ended early). */
  answered: number;
  count: number;
  complete: boolean;
  record: boolean;
  previous: BestScore | null;
  best: BestScore | null;
  items: QuizResultItem[];
}

export interface QuizTopicInfo {
  def: QuizTopicDef;
  /** Questions of each kind (null until the survey is done). */
  available: Record<QuestionKind, number> | null;
  best: BestScore | null;
}

export const MODE_NAMES: Record<QuizMode, string> = {
  mixed: 'Всё вместе',
  find: 'Найди структуру',
  what: 'Что это?',
  fact: 'Факты',
};

export class QuizSession {
  bank: QuizBank | null = null;
  round: QuizRound | null = null;
  readonly best = new BestStore(storage);
  /** Survey progress: 'idle' → 'running' → 'ready' | 'failed'. */
  surveyState: 'idle' | 'running' | 'ready' | 'failed' = 'idle';
  surveyMs = 0;
  private readonly waiters: (() => void)[] = [];
  private worker: Worker | null = null;
  /** The survey's answer until the quiz is first opened (makeBank). */
  private survey: SurveyResult | null = null;
  private task: Generator<void, SurveyResult> | null = null;
  private readonly budget = { ms: SLICE_MS };
  private dwellT = 0;
  private masked = false;
  /** Label the HUD named when a «Найди» question was found (by question index): its card. */
  private readonly foundKeys = new Map<number, string>();
  private emitKey = '';
  /** The observer is at the view of the current «Что это?» question (set after the teleport). */
  private atView = false;
  /** ... and has flown away from it since («Вернуть вид»). */
  private away = false;

  constructor(private readonly host: QuizHost) {}

  get active(): boolean { return !!this.round && this.round.phase !== 'done'; }

  /** The HUD must not name what is in the crosshair (a «Что это?» question is open). */
  get hudMasked(): boolean { return this.masked; }

  // ───────────────────────────── survey ─────────────────────────────

  /** Give the anatomy to the survey's worker (≈ 0.1 s of copying on this thread): behind the loading screen, not in flight. */
  load(): void {
    if (!this.worker && this.surveyState === 'idle' && typeof Worker !== 'undefined') {
      const A = this.host.anatomy;
      try {
        const w = new Worker(new URL('./survey.worker.ts', import.meta.url), { type: 'module', name: 'quiz-survey' });
        w.onmessage = (e: MessageEvent<FromSurvey>) => {
          const m = e.data;
          w.terminate();
          this.worker = null;
          if (m.type === 'done') { this.surveyMs = performance.now() - this.surveyMs; this.ready(m.result); } else this.fallback(m.message);
        };
        // (failed before the survey: prepare tries once more)
        w.onerror = (e: ErrorEvent) => { e.preventDefault?.(); w.terminate(); this.worker = null; if (this.surveyState === 'running') this.fallback(e.message || 'worker error'); };
        const labels = A.labels.map((l): LabelDef => ({ key: l?.key ?? '', name: l?.name ?? '', system: l?.system ?? 'general', desc: '' }));
        const layers = Object.fromEntries(Object.entries(A.layers).map(([k, L]) =>
          [k, { id: L.id, root: L.root, geo: L.geo, solid: L.solid, leaves: L.leaves }])) as Anatomy['layers'];
        const pois = this.host.pois.map((p) => ({ ...p }));
        w.postMessage({
          type: 'load', anatomy: { layers, hull: A.hull, hullGeo: A.hullGeo, lumens: A.lumens, labels, paths: A.paths }, pois,
          grids: gridBuffers(),
          maps: restMapSpecs(),
        } satisfies ToSurvey);
        this.worker = w;
      } catch (e) {
        console.warn('[quiz] survey worker unavailable', e);
      }
    }
  }

  /** Prepare the questions in the background; `onReady` once the bank is there (or has failed). */
  prepare(onReady?: () => void): void {
    if (onReady) {
      if (this.surveyState === 'ready' || this.surveyState === 'failed') { this.makeBank(); onReady(); } else this.waiters.push(onReady);
    }
    if (this.surveyState !== 'idle') return;
    this.load();
    this.surveyState = 'running';
    this.surveyMs = performance.now();
    if (this.worker) this.worker.postMessage({ type: 'run' } satisfies ToSurvey);
    else this.task = surveyTask(this.host.anatomy, this.host.pois, this.budget);
  }

  private fallback(why: string): void {
    console.warn(`[quiz] survey worker failed (${why}); surveying on the main thread`);
    this.task = surveyTask(this.host.anatomy, this.host.pois, this.budget);
  }

  private ready(r: SurveyResult): void {
    this.survey = r;
    this.surveyState = 'ready';
    console.info(`[quiz] ${r.views.length} views, ${r.rays} rays, ${r.ms.toFixed(0)} ms`);
    if (this.waiters.length) this.makeBank();
    for (const f of this.waiters.splice(0)) f();
  }

  /** The question bank of the survey's answer: when the quiz is opened (≈ 20 ms would drop a frame in flight). */
  private makeBank(): void {
    const r = this.survey;
    if (!r) return;
    this.survey = null;
    try {
      this.bank = new QuizBank(this.host.anatomy.labels, this.host.pois, r.views, r.skin);
    } catch (e) {
      console.warn('[quiz] question bank failed', e);
      this.surveyState = 'failed';
    }
  }

  /** Synchronous bank (tests / automation): runs the survey on this thread. */
  prepareNow(): QuizBank {
    if (this.bank) return this.bank;
    const it = surveyTask(this.host.anatomy, this.host.pois, { ms: 0 });
    let s = it.next();
    while (!s.done) s = it.next();
    this.ready(s.value);
    this.makeBank();
    return this.bank!;
  }

  // ───────────────────────────── topics ─────────────────────────────

  /** Topics with their question counts (null until known: see warm()) and best results. */
  topics(): QuizTopicInfo[] {
    return QUIZ_TOPICS.map((def) => ({
      def,
      available: this.bank ? this.bank.availableCached(def.id) : null,
      best: this.best.get(def.id),
    }));
  }

  /**
   * Count the questions of every topic in the background, one topic per task (each up to tens of ms:
   * the «Что это?» views are checked for their options), `onUpdate` after each.
   */
  warm(onUpdate: () => void): void {
    const bank = this.bank;
    if (!bank || this.warming) return;
    const todo = QUIZ_TOPICS.filter((t) => !bank.availableCached(t.id));
    if (!todo.length) return;
    this.warming = true;
    const step = () => {
      const t = todo.shift();
      if (!t || this.bank !== bank) { this.warming = false; return; }
      bank.available(t.id);
      onUpdate();
      setTimeout(step, 0);
    };
    setTimeout(step, 0);
  }

  private warming = false;

  /** Questions a mode of a topic would have (null: not known until the survey is done). */
  roundSize(topic: QuizTopicId, mode: QuizMode): number | null {
    // facts need no survey
    if (!this.bank) return mode === 'fact' ? Math.min(ROUND_SIZE, factDefsFor(topic).length) : null;
    const a = this.bank.available(topic);
    return Math.min(ROUND_SIZE, mode === 'mixed' ? a.find + a.what + a.fact : a[mode]);
  }

  // ───────────────────────────── round ─────────────────────────────

  /** Start a round. Returns false when the topic has no questions for this mode (yet). */
  start(topic: QuizTopicId, mode: QuizMode, rand: () => number = Math.random): boolean {
    // facts need no survey
    const bank = this.bank ?? (mode === 'fact' ? new QuizBank(this.host.anatomy.labels, this.host.pois, []) : null);
    if (!bank) return false;
    const qs = bank.round(topic, mode, rand);
    if (!qs.length) return false;
    this.host.interruptTour();
    this.foundKeys.clear();
    this.round = new QuizRound(topic, mode, qs);
    this.beginQuestion();
    return true;
  }

  /** End the round now (results of what was answered). */
  stop(): void {
    const r = this.round;
    if (!r || r.phase === 'done') return;
    r.stop();
    this.finish();
  }

  /** Drop the round silently (a tour starts, the app is reset). */
  abandon(): void {
    if (!this.round) return;
    this.round = null;
    this.masked = false;
    this.host.onChange(null);
  }

  /** Option i of the current question. */
  choose(i: number): void {
    const r = this.round;
    if (!r || r.phase !== 'ask') return;
    if (r.choose(i)) this.answered();
  }

  hint(): void {
    const r = this.round;
    if (!r || r.phase !== 'ask' || r.current?.kind !== 'find') return;
    r.hint();
    this.emit(true);
  }

  /** «Показать»: teleport to a view of the target (counts as a hint). */
  show(): void {
    const r = this.round, q = r?.current;
    if (!r || r.phase === 'done' || q?.kind !== 'find') return;
    r.show();
    this.host.teleportQuiet(poseOf(q.view));
    this.host.toast('Подсказка: цель — в центре прицела');
    this.emit(true);
  }

  skip(): void {
    const r = this.round;
    if (!r || r.phase !== 'ask') return;
    if (r.skip()) this.answered();
  }

  /** «Вернуть вид»: back to the view of a «Что это?» question. */
  returnToView(): void {
    const q = this.round?.current;
    if (q?.kind !== 'what') return;
    this.goToView(q.view);
  }

  /** Next question (after the feedback), or the results. */
  next(): void {
    const r = this.round;
    if (!r || r.phase !== 'feedback') return;
    r.next();
    if (!r.current) { this.finish(); return; }
    this.beginQuestion();
  }

  /**
   * Keyboard (App.onKey, after its typing / modifier checks). Digits 1–4 answer an open question with
   * options, → goes on after the feedback. True when handled.
   */
  key(code: string): boolean {
    const r = this.round;
    if (!r || r.phase === 'done') return false;
    const q = r.current;
    const m = code.match(/^(?:Digit|Numpad)([1-9])$/);
    if (m && r.phase === 'ask' && q && q.kind !== 'find') {
      const i = Number(m[1]) - 1;
      if (i < q.options.length) { this.choose(i); return true; }
      return false;
    }
    if (code === 'ArrowRight' && r.phase === 'feedback') { this.next(); return true; }
    return false;
  }

  /** Per frame: the «Найди» judge (the HUD's label held under the crosshair for FIND_DWELL). */
  update(dt: number): void {
    if (!this.bank && this.task) {
      const s = this.task.next();
      if (s.done) { this.task = null; this.ready(s.value); }
    }
    const r = this.round;
    if (!r || r.phase !== 'ask') return;
    const q = r.current;
    if (q?.kind === 'what') {
      // after the arrival the view is the question; flying away offers «Вернуть вид»
      if (this.host.teleporting()) return;
      if (!this.atView) { this.atView = true; this.away = false; this.emit(); return; }
      const p = this.host.position(), v = q.view;
      const away = Math.hypot(p[0] - v.pos[0], p[1] - v.pos[1], p[2] - v.pos[2]) > Math.max(v.scale * 0.5, 1e-4);
      if (away !== this.away) { this.away = away; this.emit(); }
      return;
    }
    if (q?.kind !== 'find') return;
    const l = this.host.hudLabel();
    const on = !!l && q.concept.keys.has(l.key);
    const was = this.dwellT;
    this.dwellT = on && !this.host.teleporting() ? this.dwellT + Math.max(0, Math.min(dt, 0.1)) : 0;
    if (this.dwellT >= FIND_DWELL) {
      this.dwellT = 0;
      if (l) this.foundKeys.set(r.index, l.key);
      if (r.found()) { this.answered(); return; }
    }
    if ((was > 0) !== (this.dwellT > 0) || this.dwellT > 0) this.emit();
  }

  // ───────────────────────────── view model ─────────────────────────────

  view(): QuizView | null {
    const r = this.round;
    if (!r || r.phase === 'done') return null;
    const q = r.current!;
    const topic = QUIZ_TOPICS.find((t) => t.id === r.topic)!;
    const a = r.last;
    const base = {
      topic, mode: r.mode, index: r.index, count: r.count, score: r.score, phase: r.phase as 'ask' | 'feedback', kind: q.kind,
      chosen: a?.chosen ?? null, outcome: a?.outcome ?? null, dwell: Math.min(1, this.dwellT / FIND_DWELL),
    };
    const verdict = (correctText: string) => (!a ? '' : a.outcome === 'correct' ? 'Верно!'
      : a.outcome === 'hinted' ? 'Найдено с подсказкой — ½ балла.'
        : a.outcome === 'skipped' ? `Пропущено. ${correctText}` : `Неверно. ${correctText}`);
    switch (q.kind) {
      case 'find': {
        const c = q.concept;
        const hints: string[] = [];
        if (r.hints >= 1) hints.push(this.whereHint(q.concept, q.view));
        if (r.hints >= 2) hints.push(this.poiHint(q.view, q.poi));
        return {
          ...base, kicker: 'Найдите структуру', title: c.name, system: c.system, options: null, correct: null,
          verdict: verdict('Кнопка «Показать» перенесёт к цели.'),
          why: a ? shortDesc(this.findRef(r.index, q.view)) : '',
          // (after the answer «Показать» still shows where it is)
          hints, canHint: r.hints < MAX_TEXT_HINTS, canShow: true, canReturn: false, ref: a ? this.findRef(r.index, q.view) : null,
        };
      }
      case 'what': {
        const right = q.options[q.correct];
        return {
          ...base, kicker: q.place ? 'Где вы находитесь?' : 'Что в центре прицела?', title: '', system: q.concept.system,
          options: q.options, correct: a ? q.correct : null, verdict: verdict(`Правильный ответ: ${right}.`),
          why: a ? shortDesc(this.label(q.view.key)) : '', hints: [], canHint: false, canShow: false,
          canReturn: this.atView && this.away, ref: a ? this.label(q.view.key) : null,
        };
      }
      case 'fact': {
        const right = q.options[q.correct];
        return {
          ...base, kicker: 'Вопрос', title: q.def.q, system: q.concept?.system ?? null, options: q.options,
          correct: a ? q.correct : null, verdict: verdict(`Правильный ответ: ${right}.`), why: a ? q.def.why : '',
          hints: [], canHint: false, canShow: false, canReturn: false, ref: a && q.def.ref ? this.label(q.def.ref) : null,
        };
      }
    }
  }

  // ───────────────────────────── internals ─────────────────────────────

  private label(key: string): LabelDef | null {
    return this.host.anatomy.labels.find((l) => l?.key === key) ?? null;
  }

  /** The structure a «Найди» question is about: what the HUD named when found, else its view's label. */
  private findRef(index: number, view: SurveyView): LabelDef | null {
    return this.label(this.foundKeys.get(index) ?? view.key);
  }

  /** First hint: the system, and how the target is seen. */
  private whereHint(c: Concept, v: SurveyView): string {
    const sys = systemName(c.system);
    const how = v.where === 'lumen' ? 'Цель — полость или просвет органа: в неё нужно влететь.'
      : v.xray ? 'Цель видна снаружи в режиме рентгена.'
        : !v.layers.body ? 'Цель видна, когда кожа скрыта (слои уже настроены).'
          : v.where === 'cavity' ? 'Цель видна из полости тела, между органами.' : 'Цель видна снаружи тела.';
    return sys ? `${sys}. ${how}` : how;
  }

  /** Second hint: the teleport point it is seen from (a path view: the nearest point). */
  private poiHint(v: SurveyView, poi: Poi | null): string {
    if (!poi) return 'Цель лежит на маршруте одной из экскурсий («Экскурсии», G).';
    return v.src.kind === 'poi'
      ? `Цель видна из точки телепортации «${poi.name}» (меню «Телепорт», T).`
      : `Ближайшая точка телепортации — «${poi.name}» (меню «Телепорт», T); оттуда долетите до цели.`;
  }

  private beginQuestion(): void {
    const r = this.round;
    const q = r?.current;
    this.dwellT = 0;
    this.atView = false;
    this.away = false;
    if (!r || !q) return;
    switch (q.kind) {
      case 'find': {
        this.masked = false;
        this.applyLayers(q.view.layers, q.view.xray);
        break;
      }
      case 'what':
        this.masked = true;
        this.host.unlock();
        this.goToView(q.view);
        break;
      case 'fact':
        this.masked = false;
        this.host.unlock();
        break;
    }
    this.emit(true);
  }

  private goToView(v: SurveyView): void {
    this.atView = false;
    this.away = false;
    this.host.teleportQuiet(poseOf(v));
    this.emit(true);
  }

  /** Make the target of a «Найди» question findable: its view's layers and x-ray. */
  private applyLayers(layers: Record<LayerId, boolean>, xray: boolean): void {
    const s = this.host.state;
    const shown: string[] = [], hidden: string[] = [];
    for (const l of LAYERS) {
      const on = layers[l] !== false;
      if (!!s.layers[l] === on) continue;
      s.setLayer(l, on);
      if (!UNLISTED.includes(l)) (on ? shown : hidden).push(LAYER_NAMES[l]);
    }
    const parts: string[] = [];
    if (s.xray !== xray) { s.set('xray', xray); parts.push(xray ? 'включён рентген' : 'рентген выключен'); }
    if (shown.length) parts.push(`показаны: ${shown.join(', ')}`);
    if (hidden.length) parts.push(`скрыты: ${hidden.join(', ')}`);
    if (parts.length) this.host.toast(`Для поиска ${parts.join('; ')}`);
  }

  /** An answer was recorded: the HUD may name the structure again; the feedback shows. */
  private answered(): void {
    this.dwellT = 0;
    this.masked = false;
    this.emit(true);
  }

  private finish(): void {
    const r = this.round;
    if (!r) return;
    this.masked = false;
    const topic = QUIZ_TOPICS.find((t) => t.id === r.topic)!;
    let record = false;
    let previous: BestScore | null = this.best.get(r.topic, r.mode);
    if (r.complete) ({ record, previous } = this.best.record(r.topic, r.mode, r.score, r.count));
    const items = r.answers.map((a, i) => resultItem(a, (k) => this.label(k), this.foundKeys.get(i) ?? null));
    this.foundKeys.clear();
    const res: QuizResults = {
      topic, mode: r.mode, score: r.score, answered: r.answered, count: r.count, complete: r.complete, record, previous,
      best: this.best.get(r.topic, r.mode), items,
    };
    this.round = null;
    this.host.onChange(null);
    this.host.onResults(res);
  }

  private emit(force = false): void {
    const v = this.view();
    // the find dwell changes every frame: re-render only on visible changes (10 steps)
    const key = v ? `${v.index}|${v.phase}|${v.hints.length}|${v.canReturn}|${Math.round(v.dwell * 10)}|${v.outcome}` : '';
    if (!force && key === this.emitKey) return;
    this.emitKey = key;
    this.host.onChange(v);
  }
}

/** Teleport pose of a survey view. */
export function poseOf(v: SurveyView): { pos: Poi['pos']; look: Poi['look']; scale: number; layers: Record<LayerId, boolean>; xray: boolean } {
  return { pos: [v.pos[0], v.pos[1], v.pos[2]], look: [v.look[0], v.look[1], v.look[2]], scale: v.scale, layers: { ...v.layers }, xray: v.xray };
}

/** First sentence of a structure's description (the explanation after a «Найди» / «Что это?» answer). */
export function shortDesc(l: LabelDef | null): string {
  const d = l?.desc?.trim() ?? '';
  if (!d) return '';
  const m = d.match(/^.+?[.!?](?=\s+[А-ЯЁA-Z0-9«]|$)/);
  return (m ? m[0] : d).trim();
}

function resultItem(a: AnswerRecord, label: (k: string) => LabelDef | null, found: string | null): QuizResultItem {
  const q: Question = a.q;
  const chosen = (opts: string[]) => (a.chosen !== null ? opts[a.chosen] ?? null : null);
  switch (q.kind) {
    case 'find':
      return {
        kind: 'find', question: 'Найдите структуру', answer: q.concept.name, chosen: null, outcome: a.outcome, points: a.points,
        ref: label(found ?? q.view.key), view: q.view,
      };
    case 'what':
      return {
        kind: 'what', question: q.place ? 'Где вы находитесь?' : 'Что в центре прицела?', answer: q.options[q.correct],
        chosen: chosen(q.options), outcome: a.outcome, points: a.points, ref: label(q.view.key), view: q.view,
      };
    case 'fact':
      return {
        kind: 'fact', question: q.def.q, answer: q.options[q.correct], chosen: chosen(q.options), outcome: a.outcome, points: a.points,
        ref: q.concept ? label(q.def.ref ?? q.concept.ref) : null, view: q.concept?.views[0] ?? null,
      };
  }
}
