/**
 * Quiz UI: the «Квиз» dialog (K) — topics with the best results, the question type, «Начать», and the
 * results of a round with what to review — and the quiz bar (bottom centre, non-modal) with the
 * current question. Rendered from the view models of src/quiz/session.ts; text only via textContent.
 *
 * Keyboard: in the dialog ↑/↓ choose the topic, ←/→ the question type (radio group), Enter starts;
 * on the bar 1–4 answer, → goes on (App routes them); Tab moves within the bar once it has focus
 * (F6 reaches it, see UI).
 */
import type { LabelDef } from '../anatomy/types';
import type { QuizTopicId } from '../data/quiz';
import { QUIZ_MODES, type QuizMode } from '../quiz/bank';
import type { Outcome } from '../quiz/round';
import { formatPoints, ratio, type BestScore } from '../quiz/scores';
import { MODE_NAMES, type QuizResults, type QuizResultItem, type QuizTopicInfo, type QuizView } from '../quiz/session';
import type { SurveyView } from '../quiz/survey';
import { focusables, h, inputEnv, nextId, setFlag, setText } from './dom';
import { plural, systemColor } from './format';
import { icon } from './icons';

export interface QuizPanelOptions {
  topics(): QuizTopicInfo[];
  /** The bank is being prepared (survey). */
  preparing(): boolean;
  /** Prepare the bank; `onReady` re-renders the counts. */
  prepare(onReady: () => void): void;
  /** Questions a topic / mode would have (null: unknown yet). */
  roundSize(topic: QuizTopicId, mode: QuizMode): number | null;
  start(topic: QuizTopicId, mode: QuizMode): void;
  /** A round runs: «вопрос 3 из 10 · тема». */
  running(): string | null;
  resume(): void;
  stopRound(): void;
  /** Review: the structure card / fly to its view. */
  card(l: LabelDef): void;
  go(v: SurveyView): void;
  onClose(): void;
}

const MODE_HINTS: Record<QuizMode, string> = {
  mixed: 'Вопросы всех трёх видов вперемешку.',
  find: 'Назван орган или структура — найдите её в теле и наведите на неё прицел. Можно летать и телепортироваться.',
  what: 'Вы переноситесь в точку тела; что в центре прицела или где вы находитесь? Четыре варианта ответа.',
  fact: 'Вопросы о строении и работе органов с выбором ответа.',
};

const OUTCOME_MARK: Record<Outcome, string> = { correct: '✓', hinted: '½', wrong: '✗', skipped: '–' };
const OUTCOME_TEXT: Record<Outcome, string> = { correct: 'верно', hinted: 'с подсказкой', wrong: 'неверно', skipped: 'пропущено' };

/** «7 из 10», «7,5 из 10». */
export function scoreText(s: { score: number; total: number }): string {
  return `${formatPoints(s.score)} из ${s.total}`;
}

/** «0 баллов», «1 балл», «1,5 балла» (a fraction takes the genitive singular). */
export function pointsText(v: number): string {
  const n = formatPoints(v);
  return Number.isInteger(v) ? `${n} ${plural(v, 'балл', 'балла', 'баллов')}` : `${n} балла`;
}

/** Verdict of a round for the results screen. */
export function resultTitle(score: number, total: number): string {
  const r = total > 0 ? score / total : 0;
  if (r >= 0.95) return 'Превосходно!';
  if (r >= 0.75) return 'Отличный результат';
  if (r >= 0.5) return 'Хороший результат';
  return 'Есть что повторить';
}

export class QuizPanel {
  readonly el: HTMLElement;
  private readonly menu: HTMLElement;
  private readonly results: HTMLElement;
  private readonly list: HTMLElement;
  private readonly detail: HTMLElement;
  private readonly banner: HTMLElement;
  private readonly bannerText = h('span', { class: 'hv-qz-banner-text' });
  /** «Итоги последнего раунда» (back to the review list after a card or a teleport). */
  private readonly lastBtn: HTMLButtonElement;
  private readonly lastText = h('span');
  private readonly foot: HTMLElement;
  private readonly id = nextId('hv-quiz');
  private rows: { info: QuizTopicInfo; btn: HTMLButtonElement; meta: HTMLElement }[] = [];
  private active = 0;
  private mode: QuizMode = 'mixed';
  private modeBtns = new Map<QuizMode, HTMLButtonElement>();
  private startBtn: HTMLButtonElement | null = null;
  private last: QuizResults | null = null;
  private isOpen = false;

  constructor(private readonly o: QuizPanelOptions) {
    const titleId = `${this.id}-title`;
    this.list = h('div', { class: 'hv-tours-list', role: 'listbox', 'aria-label': 'Темы квиза' });
    this.list.addEventListener('keydown', (e) => this.onListKey(e));
    this.detail = h('div', { class: 'hv-tours-detail hv-qz-detail' });
    this.banner = h('div', { class: 'hv-qz-banner', hidden: true },
      icon('quiz', 18), this.bannerText,
      h('button', { class: 'hv-btn hv-btn-primary hv-tb-btn', type: 'button', onclick: () => this.o.resume() }, 'К вопросу'),
      h('button', { class: 'hv-btn hv-tb-btn', type: 'button', onclick: () => this.o.stopRound() }, 'Завершить раунд'));
    this.lastBtn = h('button', { class: 'hv-btn hv-tb-btn hv-qz-last', type: 'button', hidden: true, onclick: () => { if (this.last) this.showResults(this.last); } },
      icon('trophy', 15), this.lastText);
    this.menu = h('div', { class: 'hv-qz-menu' },
      h('p', { class: 'hv-tours-lead' },
        'Проверьте себя: найдите структуру в теле, узнайте её в прицеле или ответьте на вопрос. ',
        'В раунде до 10 вопросов; лучший результат по каждой теме сохраняется.'),
      this.banner,
      this.lastBtn,
      h('div', { class: 'hv-tours-body' }, this.list, this.detail));
    this.results = h('div', { class: 'hv-qz-results hv-dialog-scroll', hidden: true });
    this.foot = h('footer', { class: 'hv-dialog-foot' },
      h('span', { class: 'hv-foot-hint hv-k-only' },
        h('kbd', { class: 'hv-kbd' }, '↑'), h('kbd', { class: 'hv-kbd' }, '↓'), ' тема · ',
        h('kbd', { class: 'hv-kbd' }, '←'), h('kbd', { class: 'hv-kbd' }, '→'), ' вид вопросов · ',
        h('kbd', { class: 'hv-kbd' }, 'Enter'), ' начать · ',
        h('kbd', { class: 'hv-kbd' }, 'Esc'), ' закрыть'));
    this.el = h('div', { class: 'hv-dialog hv-glass hv-tours hv-quiz', role: 'dialog', tabindex: '-1', 'aria-modal': 'true', 'aria-labelledby': titleId },
      h('header', { class: 'hv-dialog-head' },
        h('h2', { class: 'hv-dialog-title', id: titleId }, icon('quiz', 20), 'Квиз'),
        h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': 'Закрыть квиз', onclick: () => this.o.onClose() }, icon('close')),
      ),
      this.menu,
      this.results,
      this.foot,
    );
  }

  /** The dialog opened: the topic menu (or the results of the round that just ended). */
  open(results?: QuizResults | null): void {
    this.isOpen = true;
    if (results) { this.showResults(results); return; }
    this.showMenu();
    this.o.prepare(() => { if (this.isOpen && !this.menu.hidden) this.refresh(); });
  }

  close(): void { this.isOpen = false; }

  /** Results of a round (the dialog shows them; «Ещё раунд» repeats it). */
  showResults(r: QuizResults): void {
    this.last = r;
    this.menu.hidden = true;
    this.foot.hidden = true;
    this.results.hidden = false;
    const pct = r.count > 0 ? Math.round((r.score / Math.max(1, r.answered || r.count)) * 100) : 0;
    const head = h('div', { class: 'hv-qz-score' },
      h('div', { class: 'hv-kicker' }, `${r.topic.name} · ${MODE_NAMES[r.mode]}`),
      h('div', { class: 'hv-qz-score-big' }, scoreText({ score: r.score, total: r.complete ? r.count : r.answered })),
      h('div', { class: 'hv-qz-score-title' }, r.answered ? resultTitle(r.score, r.complete ? r.count : r.answered) : 'Раунд завершён'),
      r.record
        ? h('div', { class: 'hv-qz-record' }, icon('trophy', 16), r.previous ? `Новый рекорд! Было ${scoreText(r.previous)}.` : 'Результат сохранён как лучший.')
        : r.best ? h('div', { class: 'hv-qz-best' }, `Лучший результат: ${scoreText(r.best)}`) : null,
      !r.complete ? h('div', { class: 'hv-qz-best' }, `Раунд завершён досрочно: отвечено ${r.answered} из ${r.count}. В рекорды идут только полные раунды.`) : null,
    );
    void pct;
    const review = r.items.filter((it) => it.outcome !== 'correct');
    const list = (items: QuizResultItem[]) => h('ol', { class: 'hv-qz-items' }, ...items.map((it) => this.itemRow(it)));
    const actions = h('div', { class: 'hv-qz-actions' },
      h('button', { class: 'hv-btn hv-btn-primary', type: 'button', onclick: () => this.o.start(r.topic.id, r.mode) }, icon('replay', 16), 'Ещё раунд'),
      h('button', { class: 'hv-btn', type: 'button', onclick: () => { this.showMenu(); this.refresh(); } }, icon('quiz', 16), 'Другая тема'),
      h('button', { class: 'hv-btn', type: 'button', onclick: () => this.o.onClose() }, icon('play', 16), 'Летать дальше'));
    this.results.replaceChildren(...[
      head,
      actions,
      review.length
        ? h('section', { class: 'hv-qz-review' }, h('h3', { class: 'hv-sec-title' }, 'Что повторить'), list(review))
        : r.answered ? h('p', { class: 'hv-qz-allright' }, 'Все ответы верны — повторять нечего.') : null,
      r.items.length > review.length
        ? h('section', { class: 'hv-qz-review' }, h('h3', { class: 'hv-sec-title' }, 'Верные ответы'), list(r.items.filter((it) => it.outcome === 'correct')))
        : null,
    ].filter((x): x is HTMLElement => x !== null));
    requestAnimationFrame(() => (actions.firstElementChild as HTMLElement | null)?.focus({ preventScroll: true }));
  }

  private itemRow(it: QuizResultItem): HTMLElement {
    const btns: HTMLElement[] = [];
    if (it.ref) btns.push(h('button', { class: 'hv-btn hv-tb-btn', type: 'button', onclick: () => this.o.card(it.ref!) }, icon('info', 15), 'Карточка'));
    if (it.view) btns.push(h('button', { class: 'hv-btn hv-tb-btn', type: 'button', onclick: () => this.o.go(it.view!) }, icon('teleport', 15), 'Показать'));
    // «Найди» / «Что это?»: the structure is the subject; a fact: the question
    const title = it.kind === 'fact' ? it.question : it.answer;
    const meta: string[] = [it.kind === 'find' ? 'Найди структуру' : it.kind === 'what' ? it.question : `Ответ: ${it.answer}`];
    if (it.outcome === 'wrong' && it.chosen) meta.push(`ваш ответ: ${it.chosen}`);
    else if (it.outcome !== 'correct') meta.push(OUTCOME_TEXT[it.outcome]);
    return h('li', { class: `hv-qz-item is-${it.outcome}` },
      h('span', { class: 'hv-qz-mark', role: 'img', 'aria-label': OUTCOME_TEXT[it.outcome], title: OUTCOME_TEXT[it.outcome] }, OUTCOME_MARK[it.outcome]),
      h('div', { class: 'hv-qz-item-main' },
        h('div', { class: 'hv-qz-item-q' }, title),
        h('div', { class: 'hv-qz-item-a' }, meta.join(' · ')),
        btns.length ? h('div', { class: 'hv-qz-item-btns' }, ...btns) : null));
  }

  private showMenu(): void {
    this.menu.hidden = false;
    this.foot.hidden = false;
    this.results.hidden = true;
    const run = this.o.running();
    this.banner.hidden = !run;
    setText(this.bannerText, run ? `Идёт раунд: ${run}` : '');
    const last = this.last;
    this.lastBtn.hidden = !last || !!run;
    if (last) setText(this.lastText, `Итоги последнего раунда: ${last.topic.name}, ${scoreText({ score: last.score, total: last.complete ? last.count : last.answered })}`);
    this.render();
    requestAnimationFrame(() => {
      if (run) (this.banner.querySelector('button') as HTMLElement | null)?.focus({ preventScroll: true });
      else this.rows[this.active]?.btn.focus({ preventScroll: true });
    });
  }

  /** Counts and best results changed (survey done, a round recorded). */
  refresh(): void {
    if (this.menu.hidden) return;
    const infos = this.o.topics();
    this.rows.forEach((r, i) => { r.info = infos[i] ?? r.info; setText(r.meta, topicMeta(r.info)); });
    this.renderDetail();
  }

  private render(): void {
    const infos = this.o.topics();
    this.active = Math.max(0, Math.min(this.active, infos.length - 1));
    this.rows = infos.map((info, i) => {
      const meta = h('span', { class: 'hv-tour-meta' }, topicMeta(info));
      const btn = h('button', { class: 'hv-tour', type: 'button', role: 'option', id: `${this.id}-t${i}`, 'aria-selected': 'false', tabindex: '-1' },
        h('span', { class: 'hv-sys-dot', 'aria-hidden': 'true', style: `background:${topicColor(info.def.id)}` }),
        h('span', { class: 'hv-tour-main' },
          h('span', { class: 'hv-tour-name' }, info.def.name),
          h('span', { class: 'hv-tour-short' }, info.def.short),
          meta));
      btn.addEventListener('click', () => this.select(i, false));
      btn.addEventListener('dblclick', () => this.startSelected());
      btn.addEventListener('focus', () => this.select(i, false));
      return { info, btn, meta };
    });
    this.list.replaceChildren(...this.rows.map((r) => r.btn));
    this.select(this.active, false, true);
  }

  private select(i: number, focus: boolean, force = false): void {
    const n = this.rows.length;
    if (!n) return;
    i = Math.max(0, Math.min(n - 1, i));
    if (i === this.active && !force) { if (focus) this.rows[i].btn.focus(); return; }
    this.rows.forEach((r, k) => {
      const on = k === i;
      r.btn.classList.toggle('is-active', on);
      r.btn.setAttribute('aria-selected', String(on));
      r.btn.tabIndex = on ? 0 : -1;
    });
    this.active = i;
    this.list.setAttribute('aria-activedescendant', this.rows[i].btn.id);
    if (focus) { this.rows[i].btn.focus(); this.rows[i].btn.scrollIntoView({ block: 'nearest' }); }
    this.renderDetail();
  }

  private renderDetail(): void {
    const r = this.rows[this.active];
    if (!r) { this.detail.replaceChildren(); return; }
    const { def, best } = r.info;
    const radios = h('div', { class: 'hv-qz-modes', role: 'radiogroup', 'aria-label': 'Вид вопросов' });
    this.modeBtns.clear();
    for (const m of QUIZ_MODES) {
      const n = this.o.roundSize(def.id, m);
      const b = h('button', {
        class: 'hv-qz-mode', type: 'button', role: 'radio', 'aria-checked': String(m === this.mode), tabindex: m === this.mode ? '0' : '-1',
        onclick: () => this.setMode(m, false),
      }, h('span', { class: 'hv-qz-mode-name' }, MODE_NAMES[m]), h('span', { class: 'hv-qz-mode-n' }, n === null ? '…' : n ? `${n}` : 'нет'));
      if (n === 0) b.classList.add('is-empty');
      b.classList.toggle('is-on', m === this.mode);
      this.modeBtns.set(m, b);
      radios.appendChild(b);
    }
    radios.addEventListener('keydown', (e) => {
      const dir = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
      if (!dir) return;
      e.preventDefault();
      e.stopPropagation();
      const i = QUIZ_MODES.indexOf(this.mode);
      this.setMode(QUIZ_MODES[(i + dir + QUIZ_MODES.length) % QUIZ_MODES.length], true);
    });
    const n = this.o.roundSize(def.id, this.mode);
    const wait = n === null;
    this.startBtn = h('button', {
      class: 'hv-btn hv-btn-primary', type: 'button', disabled: wait || n === 0, onclick: () => this.startSelected(),
    }, icon('play', 16), wait ? 'Готовим вопросы…' : n ? `Начать: ${n} ${plural(n, 'вопрос', 'вопроса', 'вопросов')}` : 'Нет вопросов');
    this.detail.replaceChildren(...([
      h('div', { class: 'hv-kicker' }, 'Тема'),
      h('h3', { class: 'hv-tp-detail-title' }, def.name),
      h('p', { class: 'hv-tour-meta' }, best ? `Лучший результат: ${scoreText(best)}` : 'Ещё не пройдена'),
      h('h4', { class: 'hv-sec-title hv-qz-modes-title' }, 'Вид вопросов'),
      radios,
      h('p', { class: 'hv-tp-detail-desc hv-qz-mode-hint' }, MODE_HINTS[this.mode]),
      this.o.preparing() && this.mode !== 'fact' ? h('p', { class: 'hv-tour-meta' }, 'Ищем структуры, видимые из точек телепортации…') : null,
      this.startBtn,
    ] as (HTMLElement | null)[]).filter((x): x is HTMLElement => x !== null));
  }

  private setMode(m: QuizMode, focus: boolean): void {
    this.mode = m;
    this.renderDetail();
    if (focus) this.modeBtns.get(m)?.focus();
  }

  private startSelected(): void {
    const r = this.rows[this.active];
    if (!r) return;
    const n = this.o.roundSize(r.info.def.id, this.mode);
    if (!n) return;
    this.o.start(r.info.def.id, this.mode);
  }

  private onListKey(e: KeyboardEvent): void {
    switch (e.key) {
      case 'ArrowDown': e.preventDefault(); e.stopPropagation(); this.select(this.active + 1, true); return;
      case 'ArrowUp': e.preventDefault(); e.stopPropagation(); this.select(this.active - 1, true); return;
      case 'ArrowRight': case 'ArrowLeft': {
        e.preventDefault();
        e.stopPropagation(); // App binds → to the tours / quiz «далее»
        const i = QUIZ_MODES.indexOf(this.mode), dir = e.key === 'ArrowRight' ? 1 : -1;
        this.setMode(QUIZ_MODES[(i + dir + QUIZ_MODES.length) % QUIZ_MODES.length], false);
        return;
      }
      case 'Home': e.preventDefault(); this.select(0, true); return;
      case 'End': e.preventDefault(); this.select(this.rows.length - 1, true); return;
      case 'Enter': e.preventDefault(); this.startSelected(); return;
    }
  }
}

function topicMeta(info: QuizTopicInfo): string {
  const parts: string[] = [];
  if (info.best) parts.push(`лучший: ${scoreText(info.best)}`);
  if (info.available) {
    const n = info.available.find + info.available.what + info.available.fact;
    parts.push(`${n} ${plural(n, 'вопрос', 'вопроса', 'вопросов')} в запасе`);
  }
  return parts.join(' · ') || 'ещё не пройдена';
}

const TOPIC_SYSTEM: Record<QuizTopicId, string> = {
  respiratory: 'respiratory', digestive: 'digestive', cardio: 'cardiovascular', nervous: 'nervous', sensory: 'sensory',
  skeleton: 'skeletal', muscles: 'muscular', lymph: 'immune', endocrine: 'endocrine', body: 'integumentary', all: 'general',
};

export function topicColor(id: QuizTopicId): string {
  return systemColor(TOPIC_SYSTEM[id]);
}

// ───────────────────────────── quiz bar ─────────────────────────────

export interface QuizBarActions {
  choose(i: number): void;
  hint(): void;
  show(): void;
  skip(): void;
  next(): void;
  returnToView(): void;
  card(l: LabelDef): void;
  /** End the round (results). */
  stop(): void;
}

export class QuizBar {
  readonly el: HTMLElement;
  private readonly dot = h('span', { class: 'hv-sys-dot', 'aria-hidden': 'true' });
  private readonly title = h('span', { class: 'hv-tb-title' });
  private readonly count = h('span', { class: 'hv-tb-count' });
  private readonly fill = h('span', { class: 'hv-tb-fill' });
  private readonly progress: HTMLElement;
  private readonly kicker = h('div', { class: 'hv-kicker hv-tb-kicker' });
  private readonly question = h('h3', { class: 'hv-tb-stop hv-qz-q' });
  private readonly hints = h('ul', { class: 'hv-qz-hints' });
  private readonly dwell = h('div', { class: 'hv-qz-dwell', hidden: true }, h('span', { class: 'hv-qz-dwell-fill' }), h('span', { class: 'hv-qz-dwell-text' }, 'В прицеле — держите…'));
  private readonly options = h('div', { class: 'hv-qz-options', role: 'group', 'aria-label': 'Варианты ответа' });
  private readonly feedback = h('div', { class: 'hv-qz-feedback', 'aria-live': 'polite' });
  private readonly verdict = h('div', { class: 'hv-qz-verdict' });
  private readonly why = h('p', { class: 'hv-tb-text hv-qz-why' });
  private readonly controls: HTMLElement;
  private readonly hintBtn: HTMLButtonElement;
  private readonly showBtn: HTMLButtonElement;
  private readonly skipBtn: HTMLButtonElement;
  private readonly returnBtn: HTMLButtonElement;
  private readonly cardBtn: HTMLButtonElement;
  private readonly nextBtn: HTMLButtonElement;
  private readonly nextLabel = h('span', { class: 'hv-tb-label' }, 'Далее');
  private readonly keys: HTMLElement;
  private view: QuizView | null = null;
  private lastKey = '';
  private onResize: ResizeObserver | null = null;

  constructor(private readonly a: QuizBarActions, private readonly onHeight: (px: number) => void) {
    this.progress = h('div', { class: 'hv-tb-progress', role: 'progressbar', 'aria-label': 'Вопрос', 'aria-valuemin': '0', 'aria-valuemax': '10' }, this.fill);
    const btn = (cls: string, ic: Parameters<typeof icon>[0], label: string, fn: () => void, title?: string) =>
      h('button', { class: `hv-btn hv-tb-btn ${cls}`.trim(), type: 'button', title: title ?? label, 'aria-label': label, onclick: fn },
        icon(ic, 16), h('span', { class: 'hv-tb-label' }, label));
    this.hintBtn = btn('', 'bulb', 'Подсказка', () => this.a.hint(), 'Подсказка — ½ балла');
    this.showBtn = btn('', 'eye', 'Показать', () => this.a.show(), 'Перенестись туда, где её видно — ½ балла');
    this.skipBtn = btn('', 'skip', 'Пропустить', () => this.a.skip());
    this.returnBtn = btn('', 'target', 'Вернуть вид', () => this.a.returnToView(), 'Вернуться к виду вопроса');
    this.cardBtn = btn('', 'info', 'Карточка', () => { if (this.view?.ref) this.a.card(this.view.ref); }, 'Карточка структуры');
    this.nextBtn = h('button', { class: 'hv-btn hv-btn-primary hv-tb-btn hv-tb-next', type: 'button', title: 'Далее — →', 'aria-keyshortcuts': 'ArrowRight', onclick: () => this.a.next() },
      this.nextLabel, icon('next', 16));
    this.controls = h('div', { class: 'hv-tb-controls' }, this.hintBtn, this.showBtn, this.returnBtn, this.cardBtn,
      h('div', { class: 'hv-tb-right' }, this.skipBtn, this.nextBtn));
    this.feedback.append(this.verdict, this.why);
    this.keys = h('div', { class: 'hv-tb-hint' });
    this.el = h('section', { class: 'hv-tourbar hv-quizbar hv-glass', 'aria-label': 'Квиз', hidden: true },
      h('div', { class: 'hv-tb-head' },
        this.dot, this.title, this.count,
        h('button', { class: 'hv-icon-btn hv-tb-close', type: 'button', 'aria-label': 'Завершить раунд', title: 'Завершить раунд и показать итоги', onclick: () => this.a.stop() }, icon('close', 16))),
      this.progress,
      h('div', { class: 'hv-tb-body', 'aria-live': 'polite', 'aria-atomic': 'true' }, this.kicker, this.question),
      this.hints,
      this.dwell,
      this.options,
      this.feedback,
      this.controls,
      this.keys,
    );
    if (typeof ResizeObserver === 'function') {
      this.onResize = new ResizeObserver(() => this.reportHeight());
      this.onResize.observe(this.el);
    }
  }

  get visible(): boolean { return !this.el.hidden; }

  private reportHeight(): void {
    this.onHeight(this.el.hidden ? 0 : this.el.getBoundingClientRect().height);
  }

  render(v: QuizView | null): void {
    const was = !this.el.hidden;
    const prev = this.view;
    // (read before the controls change: a button that gets hidden loses the focus)
    const hadFocus = this.el.contains(document.activeElement) && document.activeElement !== this.el;
    this.view = v;
    setFlag(this.el, 'hidden', !v);
    if (!v) { this.lastKey = ''; if (was) this.reportHeight(); return; }
    const color = v.system ? systemColor(v.system) : topicColor(v.topic.id);
    this.dot.style.background = topicColor(v.topic.id);
    setText(this.title, `Квиз · ${v.topic.name}`);
    setText(this.count, `${v.index + 1} / ${v.count} · ${pointsText(v.score)}`);
    this.fill.style.transform = `scaleX(${((v.index + (v.phase === 'feedback' ? 1 : 0)) / Math.max(1, v.count)).toFixed(4)})`;
    this.progress.setAttribute('aria-valuemax', String(v.count));
    this.progress.setAttribute('aria-valuenow', String(v.index + 1));
    this.el.dataset.kind = v.kind;
    this.el.dataset.phase = v.phase;

    const key = `${v.index}|${v.phase}|${v.kind}`;
    const fresh = key !== this.lastKey;
    if (fresh) {
      this.lastKey = key;
      setText(this.kicker, v.kicker);
      this.kicker.style.color = color;
      setText(this.question, v.kind === 'what' ? (v.phase === 'ask' ? 'Выберите ответ' : v.options![v.correct!]) : v.title);
      // options: rebuilt per question / phase
      this.options.replaceChildren(...(v.options ?? []).map((o, i) => {
        const b = h('button', {
          class: 'hv-qz-opt', type: 'button', 'aria-keyshortcuts': String(i + 1), disabled: v.phase !== 'ask',
          onclick: () => this.a.choose(i),
        }, h('span', { class: 'hv-qz-opt-key', 'aria-hidden': 'true' }, String(i + 1)), h('span', { class: 'hv-qz-opt-text' }, o));
        if (v.phase === 'feedback') {
          if (i === v.correct) b.classList.add('is-right');
          else if (i === v.chosen) b.classList.add('is-wrong');
        }
        return b;
      }));
    }
    setFlag(this.options, 'hidden', !v.options);
    this.hints.replaceChildren(...v.hints.map((t) => h('li', null, t)));
    setFlag(this.hints, 'hidden', !v.hints.length || v.phase !== 'ask');
    const dw = v.kind === 'find' && v.phase === 'ask' && v.dwell > 0;
    setFlag(this.dwell, 'hidden', !dw);
    if (dw) this.dwell.style.setProperty('--p', v.dwell.toFixed(3));

    setFlag(this.feedback, 'hidden', v.phase !== 'feedback');
    setText(this.verdict, v.verdict);
    this.verdict.className = `hv-qz-verdict is-${v.outcome ?? 'none'}`;
    setText(this.why, v.why);
    setFlag(this.why, 'hidden', !v.why);

    const ask = v.phase === 'ask';
    setFlag(this.hintBtn, 'hidden', !(ask && v.kind === 'find'));
    this.hintBtn.disabled = !v.canHint;
    setFlag(this.showBtn, 'hidden', !v.canShow);
    setFlag(this.returnBtn, 'hidden', !(v.kind === 'what' && v.canReturn));
    setFlag(this.skipBtn, 'hidden', !ask);
    setFlag(this.cardBtn, 'hidden', !(v.phase === 'feedback' && v.ref));
    setFlag(this.nextBtn, 'hidden', ask);
    setText(this.nextLabel, v.index + 1 >= v.count ? 'Итоги' : 'Далее');
    setFlag(this.controls, 'hidden', false);
    this.renderKeys(v);

    // keep the keyboard user in the bar across question changes (an answer → «Далее», a new question →
    // its first option / button)
    if (fresh && hadFocus) requestAnimationFrame(() => this.focusFirst());
    void prev;
    if (!was) this.reportHeight();
  }

  private renderKeys(v: QuizView): void {
    const k = (t: string) => h('kbd', { class: 'hv-kbd' }, t);
    const parts: (Node | string)[] = [];
    // touch: the buttons say it all — only how a «Найди» answer is given
    if (inputEnv.touch) {
      const find = v.phase === 'ask' && v.kind === 'find';
      if (find) parts.push('долетите до структуры и наведите на неё прицел — HUD назовёт её');
      this.keys.replaceChildren(...parts);
      setFlag(this.keys, 'hidden', !find);
      return;
    }
    setFlag(this.keys, 'hidden', false);
    if (v.phase === 'ask' && v.options) parts.push(k('1'), '…', k(String(v.options.length)), ' ответ');
    else if (v.phase === 'ask' && v.kind === 'find') parts.push('наведите прицел на структуру — HUD назовёт её');
    else parts.push(k('→'), ' далее');
    parts.push(' · ', k('F6'), ' к панели');
    this.keys.replaceChildren(...parts);
  }

  /** First control of the bar (F6 / a new question while the bar has focus): «Далее» after an answer, an option, a button. */
  focusFirst(): void {
    if (this.view?.phase === 'feedback' && !this.nextBtn.hidden) { this.nextBtn.focus({ preventScroll: true }); return; }
    const list = focusables(this.el);
    const first = list.find((el) => el.classList.contains('hv-qz-opt')) ?? list.find((el) => !el.classList.contains('hv-tb-close')) ?? list[0];
    first?.focus({ preventScroll: true });
  }

  dispose(): void {
    this.onResize?.disconnect();
  }
}

/** Best score badge text (topic list). */
export function bestText(b: BestScore | null): string {
  return b ? `${scoreText(b)} (${Math.round(ratio(b) * 100)} %)` : '';
}
