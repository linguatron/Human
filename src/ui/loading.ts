/**
 * Loading screen with progress bar. Fades out at p ≥ 1. If loading stalls, offers to show the
 * scene anyway after a while (the LOD keeps refining in the background).
 */
import { h, setText } from './dom';

const STALL_MS = 12000;
/**
 * App reports only coarse steps (e.g. 0.1 → 1 when the first LOD level is ready), so between
 * reports the bar creeps towards CREEP_CAP — the page never looks frozen.
 */
const CREEP_CAP = 0.92;
const CREEP_TICK_MS = 250;
const CREEP_RATE = 0.045;

export class LoadingScreen {
  readonly el: HTMLElement;
  private readonly bar = h('div', { class: 'hv-load-bar-fill' });
  private readonly text = h('p', { class: 'hv-load-text' });
  private readonly skip: HTMLButtonElement;
  private readonly progress: HTMLElement;
  private shown = true;
  private hideTimer = 0;
  private stallTimer = 0;
  private creepTimer = 0;
  private shownValue = 0;

  constructor(private readonly opts: { onHidden(): void }) {
    this.skip = h('button', { class: 'hv-btn hv-load-skip', type: 'button', hidden: true, onclick: () => this.finish() },
      'Показать сцену, не дожидаясь');
    this.progress = h('div', {
      class: 'hv-load-bar', role: 'progressbar', 'aria-label': 'Загрузка', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': 0,
    }, this.bar);
    this.el = h('div', { class: 'hv-loading', 'aria-busy': 'true' },
      h('div', { class: 'hv-load-inner' },
        h('div', { class: 'hv-load-logo', 'aria-hidden': 'true' }, logo()),
        h('h1', { class: 'hv-load-title' }, 'Путешествие по телу человека'),
        h('p', { class: 'hv-load-sub' }, 'Образовательный 3D-атлас: полёт снаружи и внутри тела'),
        this.progress,
        this.text,
        this.skip,
      ),
    );
    this.set(0, 'Подготовка…');
  }

  get visible(): boolean { return this.shown; }

  set(p: number, text?: string): void {
    const v = Number.isFinite(p) ? Math.max(0, Math.min(1, p)) : 0;
    if (v >= 1) { this.finish(); return; }
    window.clearTimeout(this.hideTimer);
    if (!this.shown) {
      this.shown = true;
      this.shownValue = 0;
      this.el.hidden = false;
      void this.el.offsetWidth;
    }
    this.el.classList.remove('is-done');
    this.el.setAttribute('aria-busy', 'true');
    this.shownValue = Math.max(this.shownValue, v);
    this.renderBar();
    if (text !== undefined) setText(this.text, text);
    if (!this.stallTimer) this.stallTimer = window.setTimeout(() => { this.skip.hidden = false; }, STALL_MS);
    if (!this.creepTimer) {
      this.creepTimer = window.setInterval(() => {
        if (this.shownValue >= CREEP_CAP) return;
        this.shownValue += (CREEP_CAP - this.shownValue) * CREEP_RATE;
        this.renderBar();
      }, CREEP_TICK_MS);
    }
  }

  private renderBar(): void {
    this.bar.style.transform = `scaleX(${this.shownValue.toFixed(3)})`;
    this.progress.setAttribute('aria-valuenow', String(Math.round(this.shownValue * 100)));
  }

  private stopCreep(): void {
    window.clearInterval(this.creepTimer);
    this.creepTimer = 0;
  }

  /** Fade out and hide. */
  finish(): void {
    window.clearTimeout(this.stallTimer);
    this.stallTimer = 0;
    this.stopCreep();
    this.skip.hidden = true;
    if (!this.shown) return;
    this.shown = false;
    this.shownValue = 1;
    this.renderBar();
    this.el.setAttribute('aria-busy', 'false');
    this.el.classList.add('is-done');
    window.clearTimeout(this.hideTimer);
    this.hideTimer = window.setTimeout(() => { if (!this.shown) this.el.hidden = true; }, 700);
    this.opts.onHidden();
  }

  dispose(): void {
    window.clearTimeout(this.hideTimer);
    window.clearTimeout(this.stallTimer);
    this.stopCreep();
  }
}

/** Simple stylised figure (inline SVG). */
function logo(): SVGSVGElement {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 64 64');
  svg.setAttribute('width', '64');
  svg.setAttribute('height', '64');
  svg.innerHTML =
    '<defs><radialGradient id="hv-logo-g" cx="50%" cy="40%" r="60%"><stop offset="0" stop-color="#ffb4a2"/><stop offset="1" stop-color="#ff6b6b"/></radialGradient></defs>' +
    '<circle cx="32" cy="32" r="30" fill="none" stroke="url(#hv-logo-g)" stroke-width="2" opacity=".5"/>' +
    '<circle cx="32" cy="16" r="6" fill="url(#hv-logo-g)"/>' +
    '<path d="M22 26c3-2 17-2 20 0l3 14h-4l-2-8-1 22h-4l-2-12-2 12h-4l-1-22-2 8h-4z" fill="url(#hv-logo-g)"/>';
  return svg;
}
