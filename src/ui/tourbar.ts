/**
 * Tour bar (bottom centre, non-modal) while a guided tour runs: tour title and stop number,
 * progress, the caption (stop name + narration, or where the autopilot is heading), controls
 * «Пауза/Продолжить», «Далее», «Подробнее» (structure card), speed and narration aloud, «Стоп».
 * Rendered from TourView (src/tours/player.ts); text only via textContent.
 */
import type { TourView } from '../tours/player';
import { TOUR_SPEEDS } from '../tours/player';
import { h, inputEnv, setFlag, setText } from './dom';
import { plural, systemColor, systemName } from './format';
import { icon } from './icons';

export interface TourBarActions {
  pause(): void;
  next(): void;
  stop(): void;
  card(): void;
  setSpeed(k: number): void;
  setVoice(on: boolean): void;
  restart(id: string): void;
  openTours(): void;
}

const speedLabel = (k: number) => `×${String(k).replace('.', ',')}`;

export class TourBar {
  readonly el: HTMLElement;
  private readonly dot = h('span', { class: 'hv-sys-dot', 'aria-hidden': 'true' });
  private readonly title = h('span', { class: 'hv-tb-title' });
  private readonly count = h('span', { class: 'hv-tb-count' });
  private readonly fill = h('span', { class: 'hv-tb-fill' });
  private readonly progress: HTMLElement;
  private readonly kicker = h('div', { class: 'hv-kicker hv-tb-kicker' });
  private readonly stopName = h('h3', { class: 'hv-tb-stop' });
  private readonly text = h('p', { class: 'hv-tb-text' });
  private readonly body: HTMLElement;
  private readonly controls: HTMLElement;
  private readonly doneRow: HTMLElement;
  private readonly pauseBtn: HTMLButtonElement;
  private readonly pauseLabel = h('span', { class: 'hv-tb-label' });
  private readonly nextBtn: HTMLButtonElement;
  private readonly nextLabel = h('span', { class: 'hv-tb-label' });
  private readonly cardBtn: HTMLButtonElement;
  private readonly voiceBtn: HTMLButtonElement;
  private readonly speedBtns = new Map<number, HTMLButtonElement>();
  /** Narrow touch layouts: one button that cycles the speed instead of the four-way switch. */
  private readonly speedCycle: HTMLButtonElement;
  private readonly hint: HTMLElement;
  private view: TourView | null = null;
  private lastKey = '';
  private onResize: ResizeObserver | null = null;

  constructor(private readonly a: TourBarActions, private readonly onHeight: (px: number) => void) {
    this.progress = h('div', { class: 'hv-tb-progress', role: 'progressbar', 'aria-label': 'Пройдено', 'aria-valuemin': '0', 'aria-valuemax': '100' }, this.fill);
    this.pauseBtn = h('button', { class: 'hv-btn hv-tb-btn', type: 'button', title: 'P', onclick: () => this.a.pause() }, icon('pause', 16), this.pauseLabel);
    this.nextBtn = h('button', { class: 'hv-btn hv-btn-primary hv-tb-btn hv-tb-next', type: 'button', title: '→', onclick: () => this.a.next() },
      this.nextLabel, icon('next', 16));
    this.cardBtn = h('button', { class: 'hv-btn hv-tb-btn', type: 'button', title: 'Подробнее — I', 'aria-label': 'Подробнее: карточка структуры', onclick: () => this.a.card() }, icon('info', 16),
      h('span', { class: 'hv-tb-label' }, 'Подробнее'));
    const speed = h('div', { class: 'hv-tb-speed', role: 'radiogroup', 'aria-label': 'Скорость экскурсии ([ и ])' });
    for (const k of TOUR_SPEEDS) {
      const b = h('button', { class: 'hv-tb-speed-btn', type: 'button', role: 'radio', 'aria-checked': 'false', onclick: () => this.a.setSpeed(k) }, speedLabel(k));
      this.speedBtns.set(k, b);
      speed.appendChild(b);
    }
    speed.addEventListener('keydown', (e) => {
      const dir = e.key === 'ArrowRight' || e.key === 'ArrowUp' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowDown' ? -1 : 0;
      if (!dir || !this.view) return;
      e.preventDefault();
      e.stopPropagation(); // App binds → to «Далее»
      const i = TOUR_SPEEDS.findIndex((k) => k === this.view!.speed);
      const k = TOUR_SPEEDS[Math.max(0, Math.min(TOUR_SPEEDS.length - 1, (i < 0 ? 1 : i) + dir))];
      this.a.setSpeed(k);
      requestAnimationFrame(() => this.speedBtns.get(k)?.focus());
    });
    this.speedCycle = h('button', {
      class: 'hv-btn hv-tb-btn hv-tb-speed-cycle', type: 'button',
      onclick: () => {
        const i = TOUR_SPEEDS.findIndex((k) => Math.abs(k - (this.view?.speed ?? 1)) < 1e-9);
        this.a.setSpeed(TOUR_SPEEDS[(i + 1) % TOUR_SPEEDS.length]);
      },
    }, speedLabel(1));
    this.voiceBtn = h('button', { class: 'hv-icon-btn hv-tb-voice', type: 'button', 'aria-pressed': 'false', onclick: () => this.a.setVoice(!(this.view?.voice ?? false)) },
      icon('mute', 18));
    this.controls = h('div', { class: 'hv-tb-controls' }, this.pauseBtn, this.nextBtn, this.cardBtn,
      h('div', { class: 'hv-tb-right' }, speed, this.speedCycle, this.voiceBtn));
    this.doneRow = h('div', { class: 'hv-tb-controls', hidden: true },
      h('button', { class: 'hv-btn hv-tb-btn', type: 'button', onclick: () => this.view && this.a.restart(this.view.id) }, icon('replay', 16), 'Ещё раз'),
      h('button', { class: 'hv-btn hv-tb-btn', type: 'button', onclick: () => this.a.openTours() }, icon('route', 16), 'Другие экскурсии'),
      h('button', { class: 'hv-btn hv-btn-primary hv-tb-btn', type: 'button', onclick: () => this.a.stop() }, icon('check', 16), 'Закрыть'));
    this.hint = h('div', { class: 'hv-tb-hint' },
      h('span', { class: 'hv-k-only' },
        h('kbd', { class: 'hv-kbd' }, 'W'), h('kbd', { class: 'hv-kbd' }, 'A'), h('kbd', { class: 'hv-kbd' }, 'S'), h('kbd', { class: 'hv-kbd' }, 'D'),
        ', мышь в полёте или ', h('kbd', { class: 'hv-kbd' }, 'Esc'), ' — взять управление · ',
        h('kbd', { class: 'hv-kbd' }, 'P'), ' пауза · ', h('kbd', { class: 'hv-kbd' }, '→'), ' далее · ',
        h('kbd', { class: 'hv-kbd' }, 'F6'), ' кнопки'),
      h('span', { class: 'hv-t-only' }, 'Джойстик, кнопки ▲ ▼ или движение пальцем по экрану — взять управление'));
    this.body = h('div', { class: 'hv-tb-body', 'aria-live': 'polite', 'aria-atomic': 'true' }, this.kicker, this.stopName, this.text);
    this.el = h('section', { class: 'hv-tourbar hv-glass', 'aria-label': 'Экскурсия', hidden: true },
      h('div', { class: 'hv-tb-head' },
        this.dot, this.title, this.count,
        h('button', { class: 'hv-icon-btn hv-tb-close', type: 'button', 'aria-label': 'Завершить экскурсию (Esc)', title: 'Завершить экскурсию — Esc', onclick: () => this.a.stop() }, icon('close', 16))),
      this.progress,
      this.body,
      this.controls,
      this.doneRow,
      this.hint,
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

  /** Render a tour view (null hides the bar). */
  render(v: TourView | null): void {
    this.view = v;
    const was = !this.el.hidden;
    setFlag(this.el, 'hidden', !v);
    if (!v) { this.lastKey = ''; if (was) this.reportHeight(); return; }
    this.dot.style.background = systemColor(v.system);
    setText(this.title, v.title);
    const done = v.phase === 'done';
    setText(this.count, done ? 'завершена' : `${v.stopNumber} / ${v.stopCount}`);
    const pct = Math.round(v.progress * 100);
    this.fill.style.transform = `scaleX(${v.progress.toFixed(4)})`;
    this.progress.setAttribute('aria-valuenow', String(pct));
    this.el.dataset.phase = v.phase;
    this.el.classList.toggle('is-paused', v.paused);

    // caption: rebuilt only when its content changes (screen readers announce it once)
    const key = `${v.phase}|${v.stop?.n ?? ''}|${v.next?.n ?? ''}|${v.paused ? 1 : 0}|${v.speaking ? 1 : 0}`;
    if (key !== this.lastKey) {
      this.lastKey = key;
      if (done) {
        setText(this.kicker, 'Экскурсия завершена');
        setText(this.stopName, v.title);
        setText(this.text, `Вы прошли ${v.stopCount} ${plural(v.stopCount, 'остановку', 'остановки', 'остановок')}. Теперь можно летать самостоятельно — `
          + `${inputEnv.touch ? 'джойстиком слева внизу' : 'кликните по сцене'}, или выберите другую экскурсию.`);
        this.kicker.style.color = '';
      } else if (v.phase === 'stop' && v.stop) {
        const sys = systemName(v.stop.label?.system);
        setText(this.kicker, `Остановка ${v.stopNumber}${sys ? ` · ${sys}` : ''}${v.paused ? ' · пауза' : v.speaking ? ' · озвучка' : ''}`);
        this.kicker.style.color = systemColor(v.stop.label?.system);
        setText(this.stopName, v.stop.title);
        setText(this.text, v.stop.text);
      } else {
        setText(this.kicker, v.paused ? 'Пауза' : v.phase === 'teleport' ? 'Переход' : 'Автопилот');
        this.kicker.style.color = '';
        setText(this.stopName, v.next ? `Дальше: ${v.next.title}` : v.legTitle);
        setText(this.text, v.legTitle && v.next ? v.legTitle : '');
      }
    }
    setFlag(this.text, 'hidden', !this.text.textContent);
    setFlag(this.controls, 'hidden', done);
    setFlag(this.doneRow, 'hidden', !done);
    setFlag(this.hint, 'hidden', done);

    setText(this.pauseLabel, v.paused ? 'Продолжить' : 'Пауза');
    // (the label is hidden on narrow screens: the button keeps its name)
    this.pauseBtn.setAttribute('aria-label', v.paused ? 'Продолжить (P)' : 'Пауза (P)');
    const pi = v.paused ? 'play' : 'pause';
    if (this.pauseBtn.dataset.icon !== pi) {
      this.pauseBtn.dataset.icon = pi;
      this.pauseBtn.replaceChild(icon(pi, 16), this.pauseBtn.firstChild!);
    }
    this.pauseBtn.setAttribute('aria-pressed', String(v.paused));
    setText(this.nextLabel, v.phase === 'stop' ? 'Далее' : 'К остановке');
    this.nextBtn.title = v.phase === 'stop' ? 'Далее — →' : 'Перейти к следующей остановке — →';
    this.nextBtn.disabled = v.phase === 'teleport';
    this.nextBtn.style.setProperty('--p', v.phase === 'stop' && !v.paused ? v.dwell.toFixed(3) : '0');
    this.cardBtn.disabled = !(v.phase === 'stop' && v.stop?.label);
    for (const [k, b] of this.speedBtns) {
      const on = Math.abs(k - v.speed) < 1e-9;
      b.setAttribute('aria-checked', String(on));
      b.classList.toggle('is-on', on);
      b.tabIndex = on ? 0 : -1;
    }
    setText(this.speedCycle, speedLabel(v.speed));
    this.speedCycle.setAttribute('aria-label', `Скорость экскурсии ${speedLabel(v.speed)} — нажмите, чтобы сменить`);
    setFlag(this.voiceBtn, 'hidden', !v.voiceAvailable);
    this.voiceBtn.setAttribute('aria-pressed', String(v.voice));
    const vl = v.voice ? 'Озвучка: вкл' : 'Озвучка: выкл';
    this.voiceBtn.setAttribute('aria-label', vl);
    this.voiceBtn.title = vl;
    const want = v.voice ? 'speaker' : 'mute';
    if (this.voiceBtn.dataset.icon !== want) {
      this.voiceBtn.dataset.icon = want;
      this.voiceBtn.replaceChildren(icon(want, 18));
    }
    if (!was) this.reportHeight();
  }

  dispose(): void {
    this.onResize?.disconnect();
  }
}
