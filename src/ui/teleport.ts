/**
 * Teleport menu: grouped, searchable list of points of interest with 1–9 hotkey badges,
 * a detail pane for the hovered / selected point and keyboard navigation
 * (↑/↓, Home/End, Enter, digits 1–9 when the search box is empty, Esc).
 */
import type { Poi } from '../anatomy/types';
import { h, isTyping, nextId, setFlag, setText } from './dom';
import { formatScale, groupName, groupPois, highlightRange, poiEffects, searchTokens, type ViewSettings } from './format';
import { icon } from './icons';

export interface TeleportMenuOptions {
  getPois(): Poi[];
  /** Current layers / x-ray: the detail pane lists only what a point would change. */
  getView?(): ViewSettings;
  onPick(poi: Poi): void;
  /** Where «back» leads now: the main menu, the place before the last teleport, nowhere. */
  getBack(): 'menu' | 'place' | null;
  onBack(): void;
  onClose(): void;
}

interface Row { poi: Poi; btn: HTMLButtonElement }

export class TeleportMenu {
  readonly el: HTMLElement;
  private readonly input: HTMLInputElement;
  private readonly list: HTMLElement;
  private readonly count: HTMLElement;
  private readonly detail: HTMLElement;
  private readonly clearBtn: HTMLButtonElement;
  private readonly backText = h('span', null, 'Назад');
  private readonly backBtn: HTMLButtonElement;
  private readonly id = nextId('hv-tp');
  private rows: Row[] = [];
  private active = -1;
  private pois: Poi[] = [];

  constructor(private readonly opts: TeleportMenuOptions) {
    const titleId = `${this.id}-title`;
    this.input = h('input', {
      class: 'hv-search-input', type: 'search', placeholder: 'Поиск: нос, сердце, желудок…',
      autocomplete: 'off', spellcheck: 'false', role: 'combobox', 'aria-autocomplete': 'list',
      'aria-expanded': 'true', 'aria-controls': `${this.id}-list`, 'aria-label': 'Поиск точки телепортации',
    });
    this.input.addEventListener('input', () => this.render());
    this.input.addEventListener('keydown', (e) => this.onInputKey(e));
    this.list = h('div', { class: 'hv-tp-list', id: `${this.id}-list`, role: 'listbox', 'aria-label': 'Точки телепортации' });
    this.list.addEventListener('keydown', (e) => this.onListKey(e));
    this.count = h('span', { class: 'hv-tp-count', 'aria-live': 'polite' });
    this.clearBtn = h('button', {
      class: 'hv-search-clear', type: 'button', hidden: true, tabindex: '-1', 'aria-label': 'Очистить поиск',
      onclick: () => { this.input.value = ''; this.render(); this.input.focus(); },
    }, icon('close', 14));
    this.detail = h('div', { class: 'hv-tp-detail', 'aria-live': 'polite' });
    this.backBtn = h('button', { class: 'hv-btn', type: 'button', onclick: () => this.opts.onBack(), title: 'Backspace' }, icon('back', 16), this.backText);

    this.el = h('div', { class: 'hv-dialog hv-glass hv-tp', role: 'dialog', tabindex: '-1', 'aria-modal': 'true', 'aria-labelledby': titleId },
      h('header', { class: 'hv-dialog-head' },
        h('h2', { class: 'hv-dialog-title', id: titleId }, icon('teleport', 20), 'Телепортация'),
        h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': 'Закрыть меню телепортации', onclick: () => this.opts.onClose() }, icon('close')),
      ),
      h('div', { class: 'hv-search' }, icon('search', 16), this.input, this.count, this.clearBtn),
      h('div', { class: 'hv-tp-body' }, this.list, this.detail),
      h('footer', { class: 'hv-dialog-foot' },
        this.backBtn,
        h('span', { class: 'hv-foot-hint hv-k-only' },
          h('kbd', { class: 'hv-kbd' }, '↑'), h('kbd', { class: 'hv-kbd' }, '↓'), ' выбор · ',
          h('kbd', { class: 'hv-kbd' }, 'Enter'), ' перейти · ',
          h('kbd', { class: 'hv-kbd' }, '1–9'), ' быстро · ',
          h('kbd', { class: 'hv-kbd' }, 'Esc'), ' закрыть'),
      ),
    );
    this.el.addEventListener('keydown', (e) => this.onDialogKey(e));
  }

  /** Called when the dialog opens: refresh points, clear the search, focus it. */
  open(focus: boolean): void {
    this.pois = this.opts.getPois() ?? [];
    this.input.value = '';
    const back = this.opts.getBack();
    setText(this.backText, back === 'menu' ? 'В меню' : 'Назад');
    // (keeps its place, so the key hints stay on the right)
    this.backBtn.style.visibility = back ? '' : 'hidden';
    this.render();
    if (focus) requestAnimationFrame(() => this.input.focus({ preventScroll: true }));
  }

  private render(): void {
    const q = this.input.value;
    const sections = groupPois(this.pois, q);
    const prev = this.rows[this.active]?.poi;
    this.rows = [];
    this.active = -1;
    this.list.replaceChildren();
    for (const sec of sections) {
      const hid = nextId('hv-tp-g');
      const group = h('div', { class: 'hv-tp-group', role: 'group', 'aria-labelledby': hid },
        h('div', { class: 'hv-tp-group-name', id: hid }, sec.name));
      for (const poi of sec.items) {
        const idx = this.rows.length;
        const btn = this.makeRow(poi, idx, q);
        this.rows.push({ poi, btn });
        group.appendChild(btn);
      }
      this.list.appendChild(group);
    }
    const n = this.rows.length;
    setText(this.count, q.trim() ? `${n} из ${this.pois.length}` : '');
    setFlag(this.clearBtn, 'hidden', q === '');
    if (n === 0) {
      this.list.appendChild(h('div', { class: 'hv-tp-empty' },
        this.pois.length ? 'Ничего не найдено. Попробуйте другое слово.' : 'Точки телепортации ещё не загружены.'));
    }
    // keep the previous selection when it is still visible, otherwise pick the first match
    const keep = prev ? this.rows.findIndex((r) => r.poi === prev) : -1;
    this.setActive(keep >= 0 && q.trim() === '' ? keep : n ? 0 : -1, false);
  }

  private makeRow(poi: Poi, idx: number, q: string): HTMLButtonElement {
    const name = h('span', { class: 'hv-poi-name' });
    const r = searchTokens(q).length ? highlightRange(poi.name, q) : null;
    if (r) name.append(poi.name.slice(0, r[0]), h('mark', null, poi.name.slice(r[0], r[1])), poi.name.slice(r[1]));
    else name.textContent = poi.name;
    const btn = h('button', {
      class: 'hv-poi', type: 'button', role: 'option', id: `${this.id}-o${idx}`, 'aria-selected': 'false', tabindex: '-1',
      'data-idx': idx,
    },
    poi.hotkey ? h('span', { class: 'hv-poi-key', title: `Клавиша ${poi.hotkey}` }, String(poi.hotkey)) : h('span', { class: 'hv-poi-key is-empty', 'aria-hidden': 'true' }),
    h('span', { class: 'hv-poi-main' }, name, poi.desc ? h('span', { class: 'hv-poi-desc' }, poi.desc) : null),
    h('span', { class: 'hv-poi-scale', title: 'Размер наблюдателя' }, formatScale(poi.scale)),
    );
    btn.addEventListener('click', () => this.opts.onPick(poi));
    // (a pointer that moves: the list opening or scrolling under a resting cursor does not choose)
    btn.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse' && (e.movementX || e.movementY)) this.setActive(idx, false); });
    btn.addEventListener('focus', () => this.setActive(idx, false));
    return btn;
  }

  private setActive(i: number, scroll: boolean): void {
    if (i === this.active && this.rows[i]) { if (scroll) this.rows[i].btn.scrollIntoView({ block: 'nearest' }); return; }
    const old = this.rows[this.active];
    if (old) { old.btn.classList.remove('is-active'); old.btn.setAttribute('aria-selected', 'false'); old.btn.tabIndex = -1; }
    this.active = i;
    const row = this.rows[i];
    if (row) {
      row.btn.classList.add('is-active');
      row.btn.setAttribute('aria-selected', 'true');
      row.btn.tabIndex = 0;
      this.input.setAttribute('aria-activedescendant', row.btn.id);
      if (scroll) row.btn.scrollIntoView({ block: 'nearest' });
    } else {
      this.input.removeAttribute('aria-activedescendant');
    }
    this.renderDetail(row?.poi ?? null);
  }

  private renderDetail(poi: Poi | null): void {
    if (!poi) {
      this.detail.replaceChildren(h('p', { class: 'hv-muted' }, 'Выберите точку, чтобы увидеть описание.'));
      return;
    }
    const effects = poiEffects(poi, this.opts.getView?.());
    const parts: (HTMLElement | null)[] = [
      h('div', { class: 'hv-kicker' }, groupName(poi.group)),
      h('h3', { class: 'hv-tp-detail-title' }, poi.name),
      poi.desc ? h('p', { class: 'hv-tp-detail-desc' }, poi.desc) : h('p', { class: 'hv-muted' }, 'Описание этой точки пока не добавлено — отправляйтесь и посмотрите сами!'),
      h('dl', { class: 'hv-meta' },
        h('dt', null, 'Размер наблюдателя'), h('dd', null, formatScale(poi.scale)),
        poi.hotkey ? h('dt', { class: 'hv-k-only' }, 'Быстрая клавиша') : null,
        poi.hotkey ? h('dd', { class: 'hv-k-only' }, h('kbd', { class: 'hv-kbd' }, String(poi.hotkey))) : null,
      ),
      effects.length ? h('ul', { class: 'hv-tp-effects' }, ...effects.map((t) => h('li', null, t))) : null,
      h('button', { class: 'hv-btn hv-btn-primary', type: 'button', onclick: () => this.opts.onPick(poi) }, icon('play', 16), 'Переместиться'),
    ];
    this.detail.replaceChildren(...parts.filter((x): x is HTMLElement => x !== null));
  }

  private move(delta: number, focusRow: boolean): void {
    const n = this.rows.length;
    if (!n) return;
    let i = this.active < 0 ? (delta > 0 ? 0 : n - 1) : this.active + delta;
    i = Math.max(0, Math.min(n - 1, i));
    this.setActive(i, true);
    if (focusRow) this.rows[i].btn.focus({ preventScroll: true });
  }

  private hotkey(n: number): boolean {
    const poi = this.pois.find((p) => p.hotkey === n);
    if (!poi) return false;
    this.opts.onPick(poi);
    return true;
  }

  private onInputKey(e: KeyboardEvent): void {
    switch (e.key) {
      case 'ArrowDown': e.preventDefault(); this.move(1, false); return;
      case 'ArrowUp': e.preventDefault(); this.move(-1, false); return;
      case 'PageDown': e.preventDefault(); this.move(6, false); return;
      case 'PageUp': e.preventDefault(); this.move(-6, false); return;
      case 'Enter': {
        e.preventDefault();
        const row = this.rows[this.active];
        if (row) this.opts.onPick(row.poi);
        return;
      }
      case 'Escape':
        if (this.input.value) { e.preventDefault(); e.stopPropagation(); this.input.value = ''; this.render(); }
        return;
    }
    // digits pick hotkeyed points while the search box is empty
    if (!this.input.value && /^[1-9]$/.test(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey) {
      if (this.hotkey(Number(e.key))) { e.preventDefault(); e.stopPropagation(); }
    }
  }

  private onListKey(e: KeyboardEvent): void {
    switch (e.key) {
      case 'ArrowDown': e.preventDefault(); this.move(1, true); return;
      case 'ArrowUp':
        e.preventDefault();
        if (this.active <= 0) this.input.focus(); else this.move(-1, true);
        return;
      case 'Home': e.preventDefault(); this.setActive(0, true); this.rows[0]?.btn.focus(); return;
      case 'End': e.preventDefault(); this.setActive(this.rows.length - 1, true); this.rows[this.active]?.btn.focus(); return;
    }
  }

  /**
   * Keys pressed anywhere in the dialog outside the search box (rows, buttons): digits 1–9 and
   * Backspace act here — and close the menu — instead of reaching App's global handler, which
   * would teleport behind the still-open menu.
   */
  private onDialogKey(e: KeyboardEvent): void {
    if (e.defaultPrevented || isTyping(e) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.code === 'Backspace') {
      e.preventDefault();
      e.stopPropagation();
      if (this.opts.getBack()) this.opts.onBack();
      return;
    }
    const m = e.code.match(/^Digit([1-9])$/);
    if (m && !e.shiftKey) {
      e.preventDefault();
      e.stopPropagation();
      this.hotkey(Number(m[1]));
    }
  }
}
