/**
 * One quiz round (pure, unit-tested): the questions, the answers, hints and the score.
 *
 *   ask → (answer / found / skip) → feedback → next → ask … → done
 *
 * Points: 1 for a right answer, ½ when hints were used on a «Найди» question (a text hint or
 * «Показать»), 0 for a wrong or skipped one.
 */
import type { QuizTopicId } from '../data/quiz';
import type { Question, QuizMode } from './bank';

export type Outcome = 'correct' | 'hinted' | 'wrong' | 'skipped';

export const POINTS: Record<Outcome, number> = { correct: 1, hinted: 0.5, wrong: 0, skipped: 0 };

/** Text hints of a «Найди» question before «Показать» (system / where, then the teleport point). */
export const MAX_TEXT_HINTS = 2;

export interface AnswerRecord {
  q: Question;
  outcome: Outcome;
  points: number;
  /** Option chosen (what / fact), null otherwise. */
  chosen: number | null;
  /** Hints used (text hints + «Показать»). */
  hints: number;
}

export type RoundPhase = 'ask' | 'feedback' | 'done';

export class QuizRound {
  readonly answers: AnswerRecord[] = [];
  /** Index of the current question. */
  index = 0;
  /** Text hints shown on the current question. */
  hints = 0;
  /** «Показать» used on the current question. */
  shown = false;
  /** The answer of the current question while its feedback is on screen. */
  last: AnswerRecord | null = null;
  /** The round was ended before its last question. */
  stopped = false;

  constructor(readonly topic: QuizTopicId, readonly mode: QuizMode, readonly questions: Question[]) {}

  get current(): Question | null { return this.questions[this.index] ?? null; }

  get phase(): RoundPhase {
    if (this.stopped || this.index >= this.questions.length) return 'done';
    return this.last ? 'feedback' : 'ask';
  }

  get count(): number { return this.questions.length; }

  /** Points so far. */
  get score(): number { return this.answers.reduce((s, a) => s + a.points, 0); }

  /** Questions answered (incl. skipped). */
  get answered(): number { return this.answers.length; }

  /** Every question was answered. */
  get complete(): boolean { return !this.stopped && this.answers.length === this.questions.length && this.questions.length > 0; }

  /** Show the next text hint of a «Найди» question; returns how many are shown. */
  hint(): number {
    const q = this.current;
    if (this.phase !== 'ask' || q?.kind !== 'find') return this.hints;
    this.hints = Math.min(MAX_TEXT_HINTS, this.hints + 1);
    return this.hints;
  }

  /** «Показать»: the app teleports to the view; counts as a hint. */
  show(): void {
    if (this.phase === 'ask' && this.current?.kind === 'find') this.shown = true;
  }

  /** Hints used on the current question. */
  get hintsUsed(): number { return this.hints + (this.shown ? 1 : 0); }

  /** An option of a «Что это?» / «Факты» question. */
  choose(i: number): AnswerRecord | null {
    const q = this.current;
    if (this.phase !== 'ask' || !q || q.kind === 'find') return null;
    if (!Number.isInteger(i) || i < 0 || i >= q.options.length) return null;
    return this.record(i === q.correct ? 'correct' : 'wrong', i);
  }

  /** The HUD named the target of a «Найди» question. */
  found(): AnswerRecord | null {
    const q = this.current;
    if (this.phase !== 'ask' || q?.kind !== 'find') return null;
    return this.record(this.hintsUsed > 0 ? 'hinted' : 'correct', null);
  }

  skip(): AnswerRecord | null {
    if (this.phase !== 'ask' || !this.current) return null;
    return this.record('skipped', null);
  }

  /** Leave the feedback for the next question. */
  next(): void {
    if (this.phase !== 'feedback') return;
    this.last = null;
    this.index++;
    this.hints = 0;
    this.shown = false;
  }

  /** End the round now (the results show what was answered). */
  stop(): void {
    if (this.phase === 'ask' || this.phase === 'feedback') {
      if (this.last) { this.last = null; this.index++; }
      this.stopped = this.index < this.questions.length;
    }
  }

  private record(outcome: Outcome, chosen: number | null): AnswerRecord {
    const a: AnswerRecord = { q: this.current!, outcome, points: POINTS[outcome], chosen, hints: this.hintsUsed };
    this.answers.push(a);
    this.last = a;
    return a;
  }
}
