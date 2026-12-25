/**
 * Tiny DOM helpers for the overlay (no framework).
 */

type Child = Node | string | number | null | undefined | false;
type AttrValue = string | number | boolean | null | undefined;
export type Attrs = Record<string, AttrValue | ((e: Event) => void)>;

function apply(el: Element, attrs: Attrs | null | undefined, children: Child[]): void {
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === null || v === undefined || v === false) continue;
      if (typeof v === 'function') {
        el.addEventListener(k.replace(/^on/, '').toLowerCase(), v as EventListener);
      } else if (k === 'class') {
        el.setAttribute('class', String(v));
      } else if (v === true) {
        el.setAttribute(k, '');
      } else {
        el.setAttribute(k, String(v));
      }
    }
  }
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    el.appendChild(typeof c === 'string' || typeof c === 'number' ? document.createTextNode(String(c)) : c);
  }
}

/** Create an HTML element. Attributes starting with `on` and holding a function become listeners. */
export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K, attrs?: Attrs | null, ...children: Child[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  apply(el, attrs, children);
  return el;
}

const SVG_NS = 'http://www.w3.org/2000/svg';

/** Create an SVG element. */
export function s<K extends keyof SVGElementTagNameMap>(
  tag: K, attrs?: Attrs | null, ...children: Child[]
): SVGElementTagNameMap[K] {
  const el = document.createElementNS(SVG_NS, tag);
  apply(el, attrs, children);
  return el;
}

/** Set textContent only when it changes (avoids layout work in the 10 Hz HUD update). */
export function setText(el: Element, text: string): void {
  if (el.textContent !== text) el.textContent = text;
}

/** Toggle a boolean attribute only when it changes. */
export function setFlag(el: Element, name: string, on: boolean): void {
  if (el.hasAttribute(name) !== on) el.toggleAttribute(name, on);
}

/** Render key caps: ['W','A'] → <kbd>W</kbd>/<kbd>A</kbd>. */
export function kbds(keys: string[], chord = false): DocumentFragment {
  const f = document.createDocumentFragment();
  keys.forEach((k, i) => {
    if (i > 0) f.appendChild(h('span', { class: 'hv-kbd-sep', 'aria-hidden': 'true' }, chord ? '+' : '/'));
    f.appendChild(h('kbd', { class: 'hv-kbd' }, k));
  });
  return f;
}

/**
 * Keyboard wording and its touch counterpart side by side; the stylesheet shows one of them
 * (`.hv-k-only` / `.hv-t-only`, by `.hv-touch` on the overlay root).
 */
export function byInput(keys: Child[], touch: Child[]): DocumentFragment {
  const f = document.createDocumentFragment();
  f.append(h('span', { class: 'hv-k-only' }, ...keys), h('span', { class: 'hv-t-only' }, ...touch));
  return f;
}

/** Gesture names as pills («Палец слева», «▲ / ▼»): the touch counterpart of kbds(). */
export function gestureCaps(keys: string[]): DocumentFragment {
  const f = document.createDocumentFragment();
  keys.forEach((k, i) => {
    if (i > 0) f.appendChild(h('span', { class: 'hv-kbd-sep', 'aria-hidden': 'true' }, '/'));
    f.appendChild(h('span', { class: 'hv-gesture' }, k));
  });
  return f;
}

/** The name (and key) of an icon button, shown on hover and keyboard focus (styles.css .hv-tip); the button needs an aria-label. */
export function tip(text: string, key?: string): HTMLElement {
  return h('span', { class: 'hv-tip', 'aria-hidden': 'true' }, text, key ? h('kbd', { class: 'hv-kbd' }, key) : null);
}

/** Elements that can take keyboard focus inside `root` (visible ones only). */
export function focusables(root: Element): HTMLElement[] {
  const sel = 'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), a[href], [tabindex]:not([tabindex="-1"])';
  return Array.from(root.querySelectorAll<HTMLElement>(sel)).filter(
    (el) => el.offsetParent !== null || el.getClientRects().length > 0,
  );
}

/** Keep Tab / Shift+Tab focus inside `root`. Returns true when the event was handled. */
export function trapTab(e: KeyboardEvent, root: Element): boolean {
  if (e.key !== 'Tab') return false;
  const list = focusables(root);
  if (list.length === 0) { e.preventDefault(); return true; }
  const first = list[0], last = list[list.length - 1];
  const active = document.activeElement as HTMLElement | null;
  const inside = !!active && active !== root && root.contains(active);
  if (e.shiftKey && (active === first || !inside)) { e.preventDefault(); last.focus(); return true; }
  if (!e.shiftKey && (active === last || !inside)) { e.preventDefault(); first.focus(); return true; }
  return true;
}

/** Whether a keyboard event comes from a text-entry control (shortcuts must not fire). */
export function isTyping(e: Event): boolean {
  const t = e.target as HTMLElement | null;
  if (!t) return false;
  if (t.isContentEditable) return true;
  if (t.tagName === 'TEXTAREA' || t.tagName === 'SELECT') return true;
  if (t.tagName === 'INPUT') {
    const type = (t as HTMLInputElement).type;
    return type !== 'checkbox' && type !== 'radio' && type !== 'button' && type !== 'range';
  }
  return false;
}

/**
 * Input environment of the overlay (set by UI.setInputMode). In touch mode panels do not move the
 * focus into text fields (that would pop up the on-screen keyboard) and keyboard hints give way to
 * touch wording; `touchOnly`: the device has no fine pointer (no keyboard hints at all).
 */
export const inputEnv = { touch: false, touchOnly: false };

/** Focus a text field — unless the on-screen keyboard would cover the panel (touch mode). */
export function focusField(el: HTMLElement, select = false): void {
  if (inputEnv.touch) return;
  el.focus({ preventScroll: true });
  if (select && el instanceof HTMLInputElement) el.select();
}

let reducedMotion: MediaQueryList | null | undefined;
export function prefersReducedMotion(): boolean {
  if (reducedMotion === undefined) {
    try { reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)'); } catch { reducedMotion = null; }
  }
  return !!reducedMotion?.matches;
}

/** localStorage helpers that never throw (private mode, disabled storage). */
export const storage = {
  get(key: string): string | null {
    try { return window.localStorage.getItem(key); } catch { return null; }
  },
  set(key: string, value: string): void {
    try { window.localStorage.setItem(key, value); } catch { /* ignore */ }
  },
};

/**
 * Copy text to the clipboard: the async Clipboard API where allowed, otherwise a hidden textarea
 * with execCommand('copy'). Resolves false when both are refused (the caller shows the text).
 */
export async function copyToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function' && window.isSecureContext !== false) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch { /* permission / focus: try the fallback */ }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.left = '-9999px';
    ta.style.opacity = '0';
    const prev = document.activeElement as HTMLElement | null;
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    prev?.focus?.({ preventScroll: true });
    return ok;
  } catch {
    return false;
  }
}

let uid = 0;
/** Unique id for aria / svg references. */
export function nextId(prefix: string): string {
  return `${prefix}-${++uid}`;
}
