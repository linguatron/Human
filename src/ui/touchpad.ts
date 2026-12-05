/**
 * Touch controls overlay (shown in touch mode only, `.hv-touch` on the UI root):
 *
 *   - the virtual stick: a resting ring in the lower-left corner shows where the left thumb goes;
 *     while a thumb is down the stick is drawn where it landed (floating), the knob follows it and
 *     the ring turns accent-coloured when pushed past the rim (sprint);
 *   - the observer size next to the fingers while pinching;
 *   - buttons (lower right): ▲ up and ▼ down (hold), » sprint switch.
 *
 * Gestures on the scene are recognised by src/controls (TouchInput / TouchGestures); this file
 * draws their state and feeds the buttons back through `TouchSource.setButton`. The buttons are
 * ≥ 52 px, pressing them never selects text or opens a context menu.
 */
import type { TouchButton, TouchView } from '../controls/touchGestures';
import type { TouchSource } from '../controls/touchInput';
import { h, setFlag, setText } from './dom';
import { icon, type IconName } from './icons';

/** Reserved band at the bottom for the stick and the buttons (px, without the safe-area inset). */
export function touchBand(radius: number): number {
  return Math.round(Math.max(2 * radius + 44, 156));
}

export class TouchPad {
  readonly el: HTMLElement;
  private readonly home: HTMLElement;
  private readonly joy: HTMLElement;
  private readonly knob: HTMLElement;
  private readonly pinch: HTMLElement;
  private readonly pinchText = h('span', { class: 'hv-pinch-text' });
  private readonly btns = {} as Record<TouchButton, HTMLButtonElement>;
  private src: TouchSource | null = null;
  private radius = 0;
  private last: TouchView | null = null;

  constructor(private readonly opts: {
    /** Root that carries the layout variables (--hv-joy-r, --hv-touch-band). */
    root: HTMLElement;
    /** Observer size as the HUD writes it («12 мм»). */
    scaleText(): string;
  }) {
    this.home = h('div', { class: 'hv-joy-home', 'aria-hidden': 'true' },
      h('span', { class: 'hv-joy-knob' }),
      ...(['n', 'e', 's', 'w'] as const).map((d) => h('span', { class: `hv-joy-arrow hv-joy-arrow-${d}` })));
    this.knob = h('span', { class: 'hv-joy-knob' });
    this.joy = h('div', { class: 'hv-joy', 'aria-hidden': 'true', hidden: true }, this.knob);
    this.pinch = h('div', { class: 'hv-pinch', 'aria-hidden': 'true', hidden: true }, icon('pinch', 16), this.pinchText);
    const btn = (b: TouchButton, ic: IconName, label: string) => {
      const el = h('button', { class: `hv-tbtn hv-tbtn-${b}`, type: 'button', 'aria-label': label, title: label }, icon(ic, 26));
      this.btns[b] = el;
      this.wire(el, b);
      return el;
    };
    const pad = h('div', { class: 'hv-tbtns', role: 'group', 'aria-label': 'Полёт' },
      btn('up', 'up', 'Вверх'),
      btn('sprint', 'fast', 'Быстрее ×2,5'),
      btn('down', 'down', 'Вниз'));
    this.btns.sprint.setAttribute('aria-pressed', 'false');
    this.el = h('div', { class: 'hv-touchpad' }, this.home, this.joy, this.pinch, pad);
    this.setRadius(56);
  }

  /** Connect to the touch input (FlyControls.touch). */
  bind(src: TouchSource): void {
    this.src = src;
    this.render(src.view());
  }

  /** Press-and-hold buttons: pointer capture keeps the release even when the finger slides off. */
  private wire(el: HTMLButtonElement, b: TouchButton): void {
    const held = new Set<number>();
    const release = (e: PointerEvent) => {
      if (!held.delete(e.pointerId)) return;
      this.src?.setButton(b, false, e.pointerId);
    };
    el.addEventListener('pointerdown', (e) => {
      if (e.button !== 0 && e.pointerType === 'mouse') return;
      e.preventDefault(); // no focus ring / text selection / emulated mouse events
      held.add(e.pointerId);
      try { el.setPointerCapture(e.pointerId); } catch { /* gone already */ }
      this.src?.setButton(b, true, e.pointerId);
    });
    el.addEventListener('pointerup', release);
    el.addEventListener('pointercancel', release);
    el.addEventListener('lostpointercapture', release);
    el.addEventListener('contextmenu', (e) => e.preventDefault());
    // keyboard / screen reader activation (no pointer): the switch toggles, up / down nudge 0.4 s
    el.addEventListener('click', (e) => {
      if (e.detail !== 0 || !this.src) return;
      const id = -1;
      this.src.setButton(b, true, id);
      if (b !== 'sprint') setTimeout(() => this.src?.setButton(b, false, id), 400);
    });
  }

  private setRadius(r: number): void {
    if (r === this.radius) return;
    this.radius = r;
    const st = this.opts.root.style;
    st.setProperty('--hv-joy-r', `${r}px`);
    st.setProperty('--hv-touch-band', `${touchBand(r)}px`);
  }

  /** Draw the stick, the pinch label and the button states. */
  render(v: TouchView): void {
    this.setRadius(v.radius);
    const j = v.joy;
    setFlag(this.joy, 'hidden', !j);
    this.home.classList.toggle('is-idle', !j);
    if (j) {
      this.joy.style.transform = `translate(${(j.ox - j.r).toFixed(1)}px, ${(j.oy - j.r).toFixed(1)}px)`;
      this.knob.style.transform = `translate(${(j.kx - j.ox).toFixed(1)}px, ${(j.ky - j.oy).toFixed(1)}px)`;
      this.joy.classList.toggle('is-sprint', j.sprint);
      this.joy.classList.toggle('is-on', j.mag > 0);
    }
    setFlag(this.pinch, 'hidden', !v.pinch);
    if (v.pinch) {
      setText(this.pinchText, this.opts.scaleText());
      this.pinch.style.transform = `translate(${v.pinch.x.toFixed(1)}px, ${(v.pinch.y - 64).toFixed(1)}px) translate(-50%, -50%)`;
    }
    const prev = this.last;
    if (!prev || prev.up !== v.up) this.btns.up.classList.toggle('is-down', v.up);
    if (!prev || prev.down !== v.down) this.btns.down.classList.toggle('is-down', v.down);
    if (!prev || prev.sprint !== v.sprint) {
      this.btns.sprint.classList.toggle('is-on', v.sprint);
      this.btns.sprint.setAttribute('aria-pressed', String(v.sprint));
    }
    this.last = v;
  }
}
