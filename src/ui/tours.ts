/**
 * «Экскурсии» panel (G): the list of guided tours with duration and stops, a detail pane with the
 * introduction and the stop list, and «Начать экскурсию». Keyboard: ↑/↓, Home/End select, Enter
 * starts, Esc closes (UI). Click selects, double-click or the button starts.
 */
import type { TourInfo } from '../tours/player';
import { byInput, h, nextId, setText } from './dom';
import { formatDuration, systemColor, systemName, plural } from './format';
import { icon } from './icons';

export interface ToursPanelOptions {
  getTours(): TourInfo[];
  /** Compute missing stop lists / durations in the background; calls back after each tour. */
  warm(onUpdate: () => void): void;
  onStart(id: string): void;
  onClose(): void;
  /** Id of the running tour (highlighted), if any. */
  activeId(): string | null;
}

export class ToursPanel {
  readonly el: HTMLElement;
  private readonly list: HTMLElement;
  private readonly detail: HTMLElement;
  private readonly id = nextId('hv-tours');
  private rows: { info: TourInfo; btn: HTMLButtonElement; meta: HTMLElement }[] = [];
  private active = 0;
  private open_ = false;

  constructor(private readonly o: ToursPanelOptions) {
    const titleId = `${this.id}-title`;
    this.list = h('div', { class: 'hv-tours-list', role: 'listbox', 'aria-label': 'Экскурсии', id: `${this.id}-list` });
    this.list.addEventListener('keydown', (e) => this.onListKey(e));
    this.detail = h('div', { class: 'hv-tours-detail', 'aria-live': 'polite' });
    this.el = h('div', { class: 'hv-dialog hv-glass hv-tours', role: 'dialog', tabindex: '-1', 'aria-modal': 'true', 'aria-labelledby': titleId },
      h('header', { class: 'hv-dialog-head' },
        h('h2', { class: 'hv-dialog-title', id: titleId }, icon('route', 20), 'Экскурсии'),
        h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': 'Закрыть экскурсии', onclick: () => this.o.onClose() }, icon('close')),
      ),
      h('p', { class: 'hv-tours-lead' },
        'Автопилот проведёт вас по полостям тела и остановится у главных структур с коротким рассказом. ',
        byInput(['Любая клавиша полёта, движение мыши в полёте или Esc вернут управление вам.'],
          ['Джойстик, кнопки ▲ ▼ или движение пальцем по экрану вернут управление вам.'])),
      h('div', { class: 'hv-tours-body' }, this.list, this.detail),
      h('footer', { class: 'hv-dialog-foot' },
        h('span', { class: 'hv-foot-hint hv-k-only' },
          h('kbd', { class: 'hv-kbd' }, '↑'), h('kbd', { class: 'hv-kbd' }, '↓'), ' выбор · ',
          h('kbd', { class: 'hv-kbd' }, 'Enter'), ' начать · ',
          h('kbd', { class: 'hv-kbd' }, 'Esc'), ' закрыть'),
      ),
    );
  }

  /** The dialog opened: rebuild, focus the selected tour, compute the estimates in the background. */
  open(): void {
    this.open_ = true;
    const run = this.o.activeId();
    const tours = this.o.getTours();
    const i = run ? tours.findIndex((t) => t.def.id === run) : -1;
    if (i >= 0) this.active = i;
    this.render();
    requestAnimationFrame(() => this.rows[this.active]?.btn.focus({ preventScroll: true }));
    this.o.warm(() => { if (this.open_) this.refreshMeta(); });
  }

  close(): void { this.open_ = false; }

  private render(): void {
    const tours = this.o.getTours();
    const run = this.o.activeId();
    this.active = Math.max(0, Math.min(this.active, tours.length - 1));
    this.rows = tours.map((info, i) => {
      const meta = h('span', { class: 'hv-tour-meta' });
      const btn = h('button', {
        class: 'hv-tour', type: 'button', role: 'option', id: `${this.id}-o${i}`, 'aria-selected': 'false', tabindex: '-1',
      },
      h('span', { class: 'hv-sys-dot', 'aria-hidden': 'true', style: `background:${systemColor(info.def.system)}` }),
      h('span', { class: 'hv-tour-main' },
        h('span', { class: 'hv-tour-name' }, info.def.title, run === info.def.id ? h('span', { class: 'hv-tour-now' }, ' · идёт') : null),
        h('span', { class: 'hv-tour-short' }, info.def.short),
        meta),
      );
      btn.addEventListener('click', () => this.select(i, false));
      btn.addEventListener('dblclick', () => this.o.onStart(info.def.id));
      btn.addEventListener('focus', () => this.select(i, false));
      return { info, btn, meta };
    });
    this.list.replaceChildren(...this.rows.map((r) => r.btn));
    this.refreshMeta();
    this.select(this.active, false, true);
  }

  /** Stop counts and durations as they become known. */
  private refreshMeta(): void {
    const tours = this.o.getTours();
    let activeChanged = false;
    this.rows.forEach((r, i) => {
      const next = tours[i] ?? r.info;
      if (i === this.active && (next.stops !== r.info.stops || next.seconds !== r.info.seconds || next.error !== r.info.error)) activeChanged = true;
      r.info = next;
      setText(r.meta, metaText(r.info));
    });
    // rebuild the detail pane only when its own tour changed (keeps the focus on «Начать»)
    if (activeChanged || !this.detail.firstChild) this.renderDetail();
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
    const { def, stops, error } = r.info;
    const running = this.o.activeId() === def.id;
    const start = h('button', {
      class: 'hv-btn hv-btn-primary', type: 'button', onclick: () => this.o.onStart(def.id), disabled: !!error,
    }, icon(running ? 'replay' : 'play', 16), running ? 'Начать заново' : 'Начать экскурсию');
    const parts: (HTMLElement | null)[] = [
      h('div', { class: 'hv-kicker' }, systemName(def.system)),
      h('h3', { class: 'hv-tp-detail-title' }, def.title),
      h('p', { class: 'hv-tp-detail-desc' }, def.intro),
      h('p', { class: 'hv-tour-meta' }, metaText(r.info)),
      error ? h('p', { class: 'hv-tours-error' }, `Экскурсия сейчас недоступна: ${error}.`) : null,
      start,
      stops ? h('section', { class: 'hv-tour-stops' },
        h('h4', { class: 'hv-sec-title' }, 'Остановки'),
        h('ol', null, ...stops.map((s) => h('li', null, s)))) : null,
    ];
    this.detail.replaceChildren(...parts.filter((x): x is HTMLElement => x !== null));
  }

  private onListKey(e: KeyboardEvent): void {
    switch (e.key) {
      case 'ArrowDown': e.preventDefault(); e.stopPropagation(); this.select(this.active + 1, true); return;
      case 'ArrowUp': e.preventDefault(); e.stopPropagation(); this.select(this.active - 1, true); return;
      case 'Home': e.preventDefault(); this.select(0, true); return;
      case 'End': e.preventDefault(); this.select(this.rows.length - 1, true); return;
      case 'Enter': {
        e.preventDefault();
        const r = this.rows[this.active];
        if (r && !r.info.error) this.o.onStart(r.info.def.id);
        return;
      }
    }
  }
}

function metaText(info: TourInfo): string {
  const parts: string[] = [];
  if (info.seconds !== null) parts.push(`≈ ${formatDuration(info.seconds)}`);
  if (info.stops) parts.push(`${info.stops.length} ${plural(info.stops.length, 'остановка', 'остановки', 'остановок')}`);
  if (info.error) parts.push('недоступна');
  return parts.length ? parts.join(' · ') : 'считаем маршрут…';
}
