/**
 * Transient messages, bottom-centre, stacked; auto-hide after ~1.8 s.
 * A message with the same «prefix:» as a visible one replaces it (e.g. «Рентген: вкл/выкл»).
 */
import { h } from './dom';

const LIFETIME = 1800;
const MAX_VISIBLE = 4;

interface Toast { el: HTMLElement; key: string; timer: number }

export class Toasts {
  readonly el = h('div', { class: 'hv-toasts', role: 'status', 'aria-live': 'polite' });
  private items: Toast[] = [];

  show(msg: string): void {
    const text = String(msg ?? '').trim();
    if (!text) return;
    const colon = text.indexOf(':');
    const key = colon > 0 && colon < 40 ? text.slice(0, colon) : text;
    const same = this.items.find((t) => t.key === key && !t.el.classList.contains('is-leaving'));
    if (same) {
      same.el.textContent = text;
      window.clearTimeout(same.timer);
      same.timer = window.setTimeout(() => this.remove(same), LIFETIME);
      same.el.classList.remove('is-bump');
      void same.el.offsetWidth; // restart the bump animation
      same.el.classList.add('is-bump');
      return;
    }
    const el = h('div', { class: 'hv-toast' }, text);
    const t: Toast = { el, key, timer: 0 };
    t.timer = window.setTimeout(() => this.remove(t), LIFETIME);
    this.items.push(t);
    this.el.appendChild(el);
    while (this.items.filter((x) => !x.el.classList.contains('is-leaving')).length > MAX_VISIBLE) {
      const oldest = this.items.find((x) => !x.el.classList.contains('is-leaving'));
      if (!oldest) break;
      this.remove(oldest);
    }
  }

  private remove(t: Toast): void {
    window.clearTimeout(t.timer);
    if (t.el.classList.contains('is-leaving')) return;
    t.el.classList.add('is-leaving');
    const done = () => {
      t.el.remove();
      this.items = this.items.filter((x) => x !== t);
    };
    // transitionend may not fire (reduced motion / hidden tab) → timeout fallback
    t.el.addEventListener('transitionend', done, { once: true });
    window.setTimeout(done, 400);
  }

  dispose(): void {
    for (const t of this.items) window.clearTimeout(t.timer);
    this.items = [];
    this.el.replaceChildren();
  }
}
