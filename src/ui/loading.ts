/**
 * Loading screen: the markup is part of index.html (#boot), so it is on screen before any script runs; this
 * module brings it to life — the picture (figure.ts: the body as points, the ECG trace that runs with the
 * progress), the percentage, a rotating fact — and dissolves it into the scene. If loading stalls, it offers
 * to show the scene anyway after a while (the LOD keeps refining in the background).
 *
 * One screen per page: boot.ts starts it, App reports the phases before the overlay exists, UI adopts it.
 */
import { h, prefersReducedMotion, setText } from './dom';
import { glue } from './format';
import { FIGURE_SETTLE, Figure, type FigureState } from './figure';
import type { FigureMessage } from './figure.worker';
import { LOADING_FACTS } from './loadingFacts';

const STALL_MS = 15000;
/**
 * App reports only the start of each phase, so in between the value creeps towards the phase's end (`until`
 * of set()) — the page never looks frozen, and never pretends to be further than it is.
 */
const CREEP_CAP = 0.96;
const CREEP_TICK_MS = 200;
const CREEP_RATE = 0.03;
const FACT_MS = 7500;
/** Cross-fade into the scene (front.css .hv-loading), after the figure has settled. */
const FADE_MS = 1300;

export class LoadingScreen {
  readonly el: HTMLElement;
  /** Called when the scene takes over (the cross-fade starts). */
  onHidden: (() => void) | null = null;

  private readonly num: HTMLElement;
  private readonly text: HTMLElement;
  private readonly line: HTMLElement;
  private readonly fact: HTMLElement;
  private readonly skip: HTMLButtonElement;
  private readonly picture: Picture | null;
  private readonly still = prefersReducedMotion();
  private shown = true;
  private adopted = false;
  private value = 0;
  private until = CREEP_CAP;
  private timers = { hide: 0, stall: 0, creep: 0, fact: 0 };
  private factAt = Math.floor(Math.random() * LOADING_FACTS.length);

  constructor(el: HTMLElement | null) {
    this.el = el ?? fallbackMarkup();
    const q = (sel: string) => this.el.querySelector<HTMLElement>(sel)!;
    this.num = q('.hv-load-num > span');
    this.text = q('.hv-load-text');
    this.line = q('.hv-load-line');
    this.fact = q('.hv-load-fact');
    this.skip = h('button', { class: 'hv-load-skip', type: 'button', hidden: true, onclick: () => this.finish() },
      'Показать сцену, не дожидаясь');
    q('.hv-load-status').appendChild(this.skip);
    const canvas = this.el.querySelector('canvas');
    this.picture = canvas ? new Picture(canvas, this.still, () => this.el.classList.add('has-figure')) : null;
    this.nextFact();
    this.timers.fact = window.setInterval(() => this.nextFact(), FACT_MS);
    this.timers.creep = window.setInterval(() => {
      if (this.value < this.until) this.render(this.value + (this.until - this.value) * CREEP_RATE);
    }, CREEP_TICK_MS);
    this.set(0.02, 'Подготовка…', 0.08);
  }

  get visible(): boolean { return this.shown; }

  /** The overlay exists: from now on the scene can be shown before the loading is complete. */
  adopt(onHidden: () => void): void {
    this.onHidden = onHidden;
    this.adopted = true;
  }

  /** Progress 0…1 with the name of the phase and the value it ends at; 1 ends the loading. */
  set(p: number, text?: string, until = CREEP_CAP): void {
    const v = Number.isFinite(p) ? Math.max(0, Math.min(1, p)) : 0;
    if (v >= 1) { this.finish(); return; }
    if (!this.shown) return;
    this.until = until;
    this.render(Math.max(this.value, v));
    if (text !== undefined) setText(this.text, text);
    if (this.adopted && !this.timers.stall) {
      this.timers.stall = window.setTimeout(() => { this.skip.hidden = !this.shown; }, STALL_MS);
    }
  }

  private render(v: number): void {
    this.value = v;
    const pc = Math.round(v * 100);
    setText(this.num, String(pc));
    this.line.setAttribute('aria-valuenow', String(pc));
    this.line.style.setProperty('--p', v.toFixed(3));
    this.picture?.state({ progress: v, settle: !this.shown, still: this.still });
  }

  private nextFact(): void {
    const f = LOADING_FACTS[this.factAt++ % LOADING_FACTS.length];
    const old = this.fact.firstElementChild;
    old?.classList.add('is-leaving');
    window.setTimeout(() => {
      this.fact.replaceChildren(h('div', { class: 'hv-load-fact-in' },
        h('div', { class: 'hv-load-fact-name' }, f.name), h('p', null, glue(f.text))));
    }, old && !this.still ? 450 : 0);
  }

  /** The scene is ready: the trace reaches the heart, the figure stops where the real body stands, cross-fade. */
  finish(): void {
    if (!this.shown) return;
    this.shown = false;
    this.stopTimers();
    this.render(1);
    this.skip.hidden = true;
    this.el.setAttribute('aria-busy', 'false');
    this.el.classList.add('is-leaving');
    const settle = this.picture?.ready && !this.still ? FIGURE_SETTLE * 1000 : 0;
    this.timers.hide = window.setTimeout(() => {
      this.el.classList.add('is-done');
      this.timers.hide = window.setTimeout(() => this.remove(), this.still ? 250 : FADE_MS + 100);
    }, settle);
    this.onHidden?.();
  }

  /** The atlas cannot start: say so in place of the progress. */
  fail(message: string): void {
    this.shown = true;
    this.stopTimers();
    this.el.hidden = false;
    this.el.classList.remove('is-leaving', 'is-done');
    this.el.classList.add('is-failed');
    this.el.setAttribute('aria-busy', 'false');
    if (!this.el.isConnected) document.body.appendChild(this.el);
    this.text.setAttribute('role', 'alert');
    setText(this.text, message);
  }

  private remove(): void {
    this.picture?.dispose();
    this.el.hidden = true;
    this.el.remove();
  }

  private stopTimers(): void {
    window.clearTimeout(this.timers.hide);
    window.clearTimeout(this.timers.stall);
    window.clearInterval(this.timers.creep);
    window.clearInterval(this.timers.fact);
  }

  dispose(): void {
    this.stopTimers();
    this.remove();
  }
}

let screen: LoadingScreen | null = null;

/** The page's loading screen (index.html #boot). */
export function loadingScreen(): LoadingScreen {
  return (screen ??= new LoadingScreen(document.getElementById('boot')));
}

/** A page without the boot markup (src/ui/dev/playground.ts). */
function fallbackMarkup(): HTMLElement {
  const el = h('div', { id: 'boot', class: 'hv-loading', 'aria-busy': 'true' },
    h('div', { class: 'hv-front' },
      h('h1', { class: 'hv-lockup' }, 'Путешествие по телу человека'),
      h('div', { class: 'hv-load-line', role: 'progressbar', 'aria-label': 'Загрузка', 'aria-valuemin': 0, 'aria-valuemax': 100 }, h('span')),
      h('div', { class: 'hv-load-status' },
        h('p', { class: 'hv-load-num', 'aria-hidden': 'true' }, h('span', null, '0'), h('small', null, '%')),
        h('p', { class: 'hv-load-text' })),
      h('div', { class: 'hv-load-fact' })));
  document.body.appendChild(el);
  return el;
}

/** The point figure on the boot canvas: in a worker where canvases can be handed over, else on this thread. */
class Picture {
  ready = false;
  private worker: Worker | null = null;
  private figure: Figure | null = null;
  private raf = 0;
  private stopped = false;
  private st: FigureState;
  private readonly onResize = (): void => { this.post({ type: 'size', ...this.size() }); };

  constructor(private readonly canvas: HTMLCanvasElement, still: boolean, private readonly onReady: () => void) {
    this.st = { progress: 0, settle: false, still };
    const url = new URL(`${import.meta.env.BASE_URL}ui/figure.bin`, document.baseURI).href;
    window.addEventListener('resize', this.onResize);
    try {
      if (typeof canvas.transferControlToOffscreen === 'function' && typeof Worker === 'function') {
        const w = new Worker(new URL('./figure.worker.ts', import.meta.url), { type: 'module' });
        w.onmessage = () => this.shown();
        const off = canvas.transferControlToOffscreen();
        this.worker = w;
        w.postMessage({ type: 'init', canvas: off, url, state: this.st, ...this.size() } satisfies FigureMessage, [off]);
        return;
      }
      void this.runHere(url);
    } catch (e) {
      console.warn('[loading] the picture is unavailable:', e);
    }
  }

  private async runHere(url: string): Promise<void> {
    const r = await fetch(url);
    if (!r.ok || this.stopped) return;
    this.figure = new Figure(this.canvas, await r.arrayBuffer());
    const frame = (t: number): void => {
      if (this.stopped || !this.figure) return;
      const s = this.size();
      this.figure.render(t / 1000, s.w, s.h, s.dpr, this.st);
      if (!this.ready) this.shown();
      this.raf = requestAnimationFrame(frame);
    };
    this.raf = requestAnimationFrame(frame);
  }

  private shown(): void {
    this.ready = true;
    this.onReady();
  }

  private size(): { w: number; h: number; dpr: number } {
    const r = this.canvas.parentElement!.getBoundingClientRect();
    return { w: r.width || window.innerWidth, h: r.height || window.innerHeight, dpr: Math.min(window.devicePixelRatio || 1, 2) };
  }

  private post(m: FigureMessage): void {
    this.worker?.postMessage(m);
  }

  state(st: FigureState): void {
    this.st = st;
    this.post({ type: 'state', state: st });
  }

  dispose(): void {
    if (this.stopped) return;
    this.stopped = true;
    window.removeEventListener('resize', this.onResize);
    cancelAnimationFrame(this.raf);
    this.figure?.dispose();
    this.post({ type: 'stop' });
  }
}
