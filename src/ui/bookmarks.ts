/**
 * «Закладки» panel (B): save the current view under a name (default: where the observer is),
 * go back to a saved view, rename, copy its link, delete (two-step), and copy a link to the current
 * view. Names are user text: rendered with textContent only, cleaned by tours/views.ts cleanName().
 */
import type { Bookmark } from '../tours/views';
import { MAX_NAME } from '../tours/views';
import { focusField, h, nextId, setFlag } from './dom';
import { formatDay, formatScale } from './format';
import { icon } from './icons';

export interface BookmarksPanelOptions {
  list(): Bookmark[];
  /** Suggested name for the current view («где я»). */
  defaultName(): string;
  save(name: string): Bookmark | null;
  go(b: Bookmark): void;
  rename(id: string, name: string): void;
  remove(id: string): void;
  /** Link to a bookmark, or to the current view without one. */
  link(b?: Bookmark): string;
  copy(text: string): Promise<boolean>;
  toast(msg: string): void;
  onClose(): void;
}

export class BookmarksPanel {
  readonly el: HTMLElement;
  private readonly nameInput: HTMLInputElement;
  private readonly listEl: HTMLElement;
  private readonly countEl = h('span', { class: 'hv-bm-count' });
  private readonly linkBox: HTMLElement;
  private readonly linkInput: HTMLInputElement;
  private readonly id = nextId('hv-bm');
  private editing: string | null = null;
  private confirmDel: { id: string; timer: number } | null = null;

  constructor(private readonly o: BookmarksPanelOptions) {
    const titleId = `${this.id}-title`;
    this.nameInput = h('input', {
      class: 'hv-bm-input', type: 'text', maxlength: String(MAX_NAME), autocomplete: 'off', spellcheck: 'false',
      'aria-label': 'Название новой закладки',
    });
    this.nameInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); this.saveCurrent(); }
    });
    this.listEl = h('ul', { class: 'hv-bm-list', 'aria-label': 'Сохранённые виды' });
    this.linkInput = h('input', { class: 'hv-bm-input', type: 'text', readonly: true, 'aria-label': 'Ссылка на вид' });
    this.linkInput.addEventListener('focus', () => this.linkInput.select());
    this.linkBox = h('div', { class: 'hv-bm-linkbox', hidden: true },
      h('p', { class: 'hv-sec-note' }, 'Не удалось скопировать автоматически — выделите ссылку и скопируйте её (Ctrl+C / ⌘C):'),
      this.linkInput);
    this.el = h('div', { class: 'hv-dialog hv-glass hv-bookmarks', role: 'dialog', tabindex: '-1', 'aria-modal': 'true', 'aria-labelledby': titleId },
      h('header', { class: 'hv-dialog-head' },
        h('h2', { class: 'hv-dialog-title', id: titleId }, icon('bookmark', 20), 'Закладки', this.countEl),
        h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': 'Закрыть закладки', onclick: () => this.o.onClose() }, icon('close')),
      ),
      h('div', { class: 'hv-dialog-scroll' },
        h('section', { class: 'hv-sec' },
          h('h3', { class: 'hv-sec-title' }, 'Сохранить текущий вид'),
          h('p', { class: 'hv-sec-note' }, 'Запоминаются место, направление взгляда, размер наблюдателя, слои и рентген.'),
          h('div', { class: 'hv-bm-save' },
            this.nameInput,
            h('button', { class: 'hv-btn hv-btn-primary', type: 'button', onclick: () => this.saveCurrent() }, icon('bookmark', 16), 'Сохранить'))),
        h('section', { class: 'hv-sec' },
          h('h3', { class: 'hv-sec-title' }, 'Сохранённые виды'),
          this.listEl),
        this.linkBox,
      ),
      h('footer', { class: 'hv-dialog-foot' },
        h('button', { class: 'hv-btn', type: 'button', onclick: () => void this.copyLink(), title: 'L' }, icon('link', 16), 'Скопировать ссылку на этот вид'),
        h('span', { class: 'hv-foot-hint' }, 'Ссылка откроет то же место и тот же вид'),
      ),
    );
  }

  /** Dialog opened: suggest a name, render the list, focus the name field. */
  open(showLink?: string): void {
    this.editing = null;
    this.nameInput.value = '';
    this.nameInput.placeholder = this.o.defaultName();
    setFlag(this.linkBox, 'hidden', !showLink);
    if (showLink) this.linkInput.value = showLink;
    this.render();
    // (touch: no on-screen keyboard over the list until the user taps the name field)
    requestAnimationFrame(() => (showLink ? this.linkInput.focus({ preventScroll: true }) : focusField(this.nameInput)));
  }

  /** Show a link that could not be copied automatically. */
  showLink(url: string): void {
    this.linkInput.value = url;
    setFlag(this.linkBox, 'hidden', false);
    requestAnimationFrame(() => { this.linkInput.focus({ preventScroll: true }); this.linkInput.select(); });
  }

  private saveCurrent(): void {
    const name = this.nameInput.value.trim() || this.nameInput.placeholder;
    const b = this.o.save(name);
    if (!b) { this.o.toast('Не удалось сохранить закладку'); return; }
    this.o.toast(`Закладка сохранена: ${b.name}`);
    this.nameInput.value = '';
    this.render();
    this.listEl.querySelector<HTMLElement>(`[data-id="${b.id}"] .hv-bm-go`)?.focus({ preventScroll: true });
  }

  private async copyLink(b?: Bookmark): Promise<void> {
    const url = this.o.link(b);
    if (await this.o.copy(url)) this.o.toast('Ссылка на вид скопирована');
    else this.showLink(url);
  }

  private render(): void {
    const items = this.o.list();
    this.countEl.textContent = items.length ? String(items.length) : '';
    if (!items.length) {
      this.listEl.replaceChildren(h('li', { class: 'hv-bm-empty' },
        'Пока нет закладок. Сохраните текущий вид — к нему можно будет вернуться одним нажатием или поделиться ссылкой.'));
      return;
    }
    this.listEl.replaceChildren(...items.slice().reverse().map((b) => (this.editing === b.id ? this.editRow(b) : this.row(b))));
  }

  private row(b: Bookmark): HTMLElement {
    const meta = [formatScale(b.scale), b.xray ? 'рентген' : '', formatDay(b.created)].filter(Boolean).join(' · ');
    const pending = this.confirmDel?.id === b.id;
    const del = h('button', {
      class: `hv-icon-btn hv-bm-del${pending ? ' is-confirm' : ''}`, type: 'button',
      'aria-label': pending ? `Точно удалить «${b.name}»?` : `Удалить «${b.name}»`, title: pending ? 'Нажмите ещё раз, чтобы удалить' : 'Удалить',
      onclick: () => this.onDelete(b),
    }, icon('trash', 16), pending ? h('span', { class: 'hv-bm-confirm' }, 'Удалить?') : null);
    return h('li', { class: 'hv-bm', 'data-id': b.id },
      h('button', { class: 'hv-bm-go', type: 'button', title: 'Перейти', onclick: () => this.o.go(b) },
        h('span', { class: 'hv-bm-name' }, b.name),
        h('span', { class: 'hv-bm-meta' }, meta)),
      h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': `Ссылка на «${b.name}»`, title: 'Скопировать ссылку', onclick: () => void this.copyLink(b) }, icon('link', 16)),
      h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': `Переименовать «${b.name}»`, title: 'Переименовать', onclick: () => { this.editing = b.id; this.render(); } }, icon('edit', 16)),
      del,
    );
  }

  private editRow(b: Bookmark): HTMLElement {
    const input = h('input', { class: 'hv-bm-input', type: 'text', maxlength: String(MAX_NAME), value: b.name, 'aria-label': 'Новое название' });
    const done = (save: boolean) => {
      if (save) this.o.rename(b.id, input.value);
      this.editing = null;
      this.render();
      this.listEl.querySelector<HTMLElement>(`[data-id="${b.id}"] .hv-bm-go`)?.focus({ preventScroll: true });
    };
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); done(true); }
      else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); done(false); }
    });
    requestAnimationFrame(() => { input.focus(); input.select(); });
    return h('li', { class: 'hv-bm is-editing', 'data-id': b.id },
      input,
      h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': 'Сохранить название', onclick: () => done(true) }, icon('check', 16)),
      h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': 'Отменить', onclick: () => done(false) }, icon('close', 16)),
    );
  }

  private onDelete(b: Bookmark): void {
    if (this.confirmDel?.id === b.id) {
      window.clearTimeout(this.confirmDel.timer);
      this.confirmDel = null;
      this.o.remove(b.id);
      this.o.toast(`Закладка удалена: ${b.name}`);
      this.render();
      this.listEl.querySelector<HTMLElement>('.hv-bm-go')?.focus({ preventScroll: true });
      return;
    }
    if (this.confirmDel) window.clearTimeout(this.confirmDel.timer);
    const timer = window.setTimeout(() => { this.confirmDel = null; this.render(); }, 4000);
    this.confirmDel = { id: b.id, timer };
    this.render();
    this.listEl.querySelector<HTMLElement>(`[data-id="${b.id}"] .hv-bm-del`)?.focus({ preventScroll: true });
  }
}
