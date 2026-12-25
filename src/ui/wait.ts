/**
 * The dark between two places (UI.setFade): plain black for the moment a teleport normally takes. When the
 * surfaces of the destination are still being built it becomes a small loading screen in the language of the
 * first one (front.css): the name of the place, the ECG trace drawn as far as the arrival has got, later a fact.
 * It dissolves into the scene as a whole.
 */
import { h, s } from './dom';
import { glue } from './format';
import { LOADING_FACTS } from './loadingFacts';

/** Seconds of waiting after which the trace, the words and the first fact come in; a fact stays FACT_S. */
const TRACE_S = 0.5, WORDS_S = 1.2, FIRST_FACT_S = 3, FACT_S = 9;

/** One cardiac cycle on x in [0, 1): P, Q, R, S, T (as in figure.ts). */
export function ecg(x: number): number {
  x -= Math.floor(x);
  const g = (c: number, w: number) => Math.exp(-(((x - c) / w) ** 2));
  return 0.13 * g(0.18, 0.028) - 0.1 * g(0.283, 0.0085) + g(0.305, 0.0105) - 0.24 * g(0.33, 0.01) + 0.24 * g(0.52, 0.045);
}

export class WaitScreen {
  readonly el: HTMLElement;
  private readonly kicker = h('div', { class: 'hv-wait-kicker' });
  private readonly name = h('div', { class: 'hv-wait-name' });
  private readonly fact = h('div', { class: 'hv-load-fact' });
  private readonly base = s('path', { class: 'hv-wait-base' });
  private readonly line = s('path', { class: 'hv-wait-line' });
  private readonly svg = s('svg', { class: 'hv-wait-trace' }, this.base, this.line);
  private readonly dot = h('span', { class: 'hv-wait-dot' });
  private w = 0;
  private amp = 0;
  private waiting = false;
  private t0 = 0;
  private last = 0;
  /** Share of the trace drawn: follows the reported progress, never runs back. */
  private p = 0;
  private factN = -1;
  private factAt = Math.floor(Math.random() * LOADING_FACTS.length);

  constructor() {
    this.el = h('div', { class: 'hv-fade', 'aria-hidden': 'true' },
      h('div', { class: 'hv-wait' },
        h('div', { class: 'hv-front' },
          this.svg, this.dot,
          h('div', { class: 'hv-wait-head' }, this.kicker, this.name),
          h('p', { class: 'hv-wait-text' }, 'Строим поверхности тела…'),
          this.fact)));
  }

  /** The scene is not to be seen now. */
  get dark(): boolean { return this.waiting; }

  /** Where the teleport leads (null: not to be told). */
  setPlace(w: { kicker: string; name: string } | null): void {
    this.kicker.textContent = w?.kicker ?? '';
    this.name.textContent = glue(w?.name ?? '');
    this.name.classList.toggle('is-long', (w?.name.length ?? 0) > 26);
    // (another place chosen during a wait: from the start)
    this.p = 0;
    this.t0 = this.last = performance.now();
  }

  /** `a`: 0 = the scene, 1 = dark; `progress` in [0, 1] only while waiting for the destination. */
  set(a: number, progress?: number): void {
    const v = Number.isFinite(a) ? Math.max(0, Math.min(1, a)) : 0;
    this.el.style.opacity = v.toFixed(3);
    this.el.style.visibility = v > 0.001 ? 'visible' : 'hidden';
    const now = performance.now();
    if (progress !== undefined && Number.isFinite(progress)) {
      if (!this.waiting) {
        this.waiting = true;
        this.p = 0;
        this.t0 = this.last = now;
        this.factN = -1;
        this.fact.replaceChildren();
      }
      const t = (now - this.t0) / 1000;
      // before the first surfaces exist there is nothing to report: the trace creeps on
      const goal = Math.max(this.p, Math.min(1, progress), 0.3 * (1 - Math.exp(-t / 15)));
      this.p += (goal - this.p) * (1 - Math.exp(-(now - this.last) / 350));
      if (t >= TRACE_S) { this.draw(); this.el.classList.add('is-waiting'); }
      this.el.classList.toggle('has-words', t >= WORDS_S);
      const n = Math.floor((t - FIRST_FACT_S) / FACT_S);
      if (n > this.factN) { this.factN = n; this.nextFact(); }
    } else if (this.waiting) {
      // ready: the trace runs out while the scene comes through
      this.p += (1 - this.p) * 0.25;
      if (this.el.classList.contains('is-waiting')) this.draw();
      if (v <= 0.001) { this.waiting = false; this.el.classList.remove('is-waiting', 'has-words'); }
    }
    this.last = now;
  }

  private nextFact(): void {
    const f = LOADING_FACTS[this.factAt++ % LOADING_FACTS.length];
    this.fact.replaceChildren(h('div', { class: 'hv-load-fact-in' },
      h('div', { class: 'hv-load-fact-name' }, f.name), h('p', null, glue(f.text))));
  }

  /** Height of the trace over its baseline at x (CSS px). */
  private y(x: number): number { return this.amp * ecg(x / (this.amp * 4.6)); }

  private draw(): void {
    const r = this.svg.getBoundingClientRect();
    if (r.width !== this.w || r.height / 1.4 !== this.amp) {
      this.w = r.width;
      this.amp = r.height / 1.4;
      if (!(this.w > 0 && this.amp > 0)) return;
      let d = '';
      for (let x = 0; x <= this.w; x += 1.5) d += `${d ? 'L' : 'M'}${x.toFixed(1)} ${(this.amp - this.y(x)).toFixed(1)}`;
      this.base.setAttribute('d', d);
      this.line.setAttribute('d', d);
    }
    const x = this.p * this.w;
    this.line.style.clipPath = `inset(-20px ${(100 - this.p * 100).toFixed(2)}% -20px 0)`;
    this.dot.style.transform = `translate(${x.toFixed(1)}px, ${(-this.y(x)).toFixed(1)}px)`;
  }

  dispose(): void { this.el.remove(); }
}
