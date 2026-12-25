/**
 * «Ещё» (touch layouts): a sheet with what the keyboard reaches by single keys — back (Backspace),
 * the outside view (R), X-ray (X), through walls (N), headlamp (F), physiology (J), the mini-map (V),
 * the view link (L) and the help (H). Toggles show their state; every target is a ≥ 48 px tile. On very narrow
 * phones (< 360 px) the bookmarks leave the toolbar for a tile here (`.hv-more-narrow`).
 *
 * «Управление пальцами»: the drag-to-look speed and the look by turning the device (gyroscope;
 * offered where the browser has device orientation — iOS asks for permission on the first switch-on).
 */
import type { GyroResult } from '../controls/touchGyro';
import { h, nextId, setFlag, setText } from './dom';
import { icon, type IconName } from './icons';

export type MoreToggle = 'xray' | 'ghost' | 'headlamp' | 'minimap' | 'physio';

/** Look speed presets (multipliers of the default) and their names. */
const SPEEDS: { k: number; name: string }[] = [
  { k: 0.6, name: 'Медленно' },
  { k: 1, name: 'Обычно' },
  { k: 1.6, name: 'Быстро' },
];

export interface MoreOptions {
  back(): void;
  overview(): void;
  link(): void;
  help(): void;
  /** «Главное меню» (the title screen). */
  menu(): void;
  bookmarks(): void;
  toggle(id: MoreToggle): void;
  /** Current state of a toggle. */
  isOn(id: MoreToggle): boolean;
  /** Drag-to-look speed (multiplier). */
  lookSpeed(): number;
  setLookSpeed(k: number): void;
  /** Device orientation is offered / on; switching it on resolves with the outcome. */
  gyroAvailable(): boolean;
  gyroOn(): boolean;
  setGyro(on: boolean): Promise<GyroResult>;
  toast(msg: string): void;
  onClose(): void;
}

export class MorePanel {
  readonly el: HTMLElement;
  private readonly toggles = new Map<MoreToggle, { btn: HTMLButtonElement; state: HTMLElement }>();
  private readonly first: HTMLButtonElement;
  private readonly speedBtns = new Map<number, HTMLButtonElement>();
  private readonly gyroBtn: HTMLButtonElement;
  private readonly gyroState = h('span', { class: 'hv-more-hint' });
  private gyroBusy = false;

  constructor(private readonly o: MoreOptions) {
    const titleId = nextId('hv-more-title');
    const action = (ic: IconName, name: string, hint: string, fn: () => void) =>
      h('button', { class: 'hv-more-tile', type: 'button', onclick: fn },
        icon(ic, 22), h('span', { class: 'hv-more-name' }, name), h('span', { class: 'hv-more-hint' }, hint));
    const toggle = (id: MoreToggle, ic: IconName, name: string) => {
      const state = h('span', { class: 'hv-more-hint' });
      const btn = h('button', {
        class: 'hv-more-tile', type: 'button', role: 'switch', 'aria-checked': 'false',
        onclick: () => { this.o.toggle(id); this.sync(); },
      }, icon(ic, 22), h('span', { class: 'hv-more-name' }, name), state);
      this.toggles.set(id, { btn, state });
      return btn;
    };
    const narrow = (el: HTMLElement) => { el.classList.add('hv-more-narrow'); return el; };
    this.first = action('back', 'Назад', 'к месту до телепорта', () => this.o.back());

    const speed = h('div', { class: 'hv-seg hv-more-speed', role: 'radiogroup', 'aria-label': 'Скорость обзора пальцем' });
    for (const s of SPEEDS) {
      const b = h('button', {
        class: 'hv-seg-btn', type: 'button', role: 'radio', 'aria-checked': 'false',
        onclick: () => { this.o.setLookSpeed(s.k); this.sync(); },
      }, h('span', { class: 'hv-seg-name' }, s.name));
      this.speedBtns.set(s.k, b);
      speed.appendChild(b);
    }
    this.gyroBtn = h('button', {
      class: 'hv-more-tile hv-more-gyro', type: 'button', role: 'switch', 'aria-checked': 'false',
      // (no await before setGyro: iOS shows its permission prompt only inside the tap)
      onclick: () => this.switchGyro(),
    }, icon('tilt', 22), h('span', { class: 'hv-more-name' }, 'Поворот телефона'), this.gyroState);

    this.el = h('div', { class: 'hv-dialog hv-glass hv-more', role: 'dialog', tabindex: '-1', 'aria-modal': 'true', 'aria-labelledby': titleId },
      h('header', { class: 'hv-dialog-head' },
        h('h2', { class: 'hv-dialog-title', id: titleId }, icon('more', 20), 'Ещё'),
        h('button', { class: 'hv-icon-btn', type: 'button', 'aria-label': 'Закрыть', onclick: () => this.o.onClose() }, icon('close')),
      ),
      h('div', { class: 'hv-dialog-scroll' },
        h('div', { class: 'hv-more-grid' },
          this.first,
          action('home', 'Обзор', 'тело снаружи', () => this.o.overview()),
          toggle('xray', 'xray', 'Рентген'),
          toggle('ghost', 'ghost', 'Сквозь стены'),
          toggle('headlamp', 'lamp', 'Фонарик'),
          toggle('physio', 'pulse', 'Физиология'),
          toggle('minimap', 'map', 'Мини-карта'),
          action('link', 'Ссылка', 'на этот вид', () => this.o.link()),
          action('help', 'Справка', 'жесты и кнопки', () => this.o.help()),
          action('menu', 'Меню', 'главный экран', () => this.o.menu()),
          narrow(action('bookmark', 'Закладки', 'сохранить вид', () => this.o.bookmarks())),
        ),
        h('section', { class: 'hv-sec hv-more-sec' },
          h('h3', { class: 'hv-sec-title' }, 'Управление пальцами'),
          h('p', { class: 'hv-sec-note' }, 'Скорость поворота обзора, когда ведёте пальцем по экрану.'),
          speed,
          h('div', { class: 'hv-more-row' },
            this.gyroBtn,
            h('p', { class: 'hv-sec-note hv-more-gyro-note' },
              'Обзор поворотом устройства: поворачивайте телефон или планшет — взгляд повернётся вместе с ним. ',
              'Пальцы и джойстик работают как прежде.')),
        ),
      ),
    );
  }

  /** Reflect the toggles (on open and after every change). */
  sync(): void {
    for (const [id, t] of this.toggles) {
      const on = this.o.isOn(id);
      t.btn.setAttribute('aria-checked', String(on));
      t.btn.classList.toggle('is-on', on);
      setText(t.state, on ? 'вкл' : 'выкл');
    }
    const k = this.o.lookSpeed();
    for (const [v, b] of this.speedBtns) {
      const on = Math.abs(v - k) < 1e-6;
      b.setAttribute('aria-checked', String(on));
      b.classList.toggle('is-on', on);
      b.tabIndex = on ? 0 : -1;
    }
    const avail = this.o.gyroAvailable();
    setFlag(this.gyroBtn.parentElement ?? this.gyroBtn, 'hidden', !avail);
    const gon = this.o.gyroOn();
    this.gyroBtn.setAttribute('aria-checked', String(gon));
    this.gyroBtn.classList.toggle('is-on', gon);
    this.gyroBtn.disabled = this.gyroBusy;
    setText(this.gyroState, this.gyroBusy ? '…' : gon ? 'вкл' : 'выкл');
  }

  focusFirst(): void {
    this.first.focus({ preventScroll: true });
  }

  private switchGyro(): void {
    if (this.gyroBusy) return;
    if (this.o.gyroOn()) { void this.o.setGyro(false); this.sync(); return; }
    this.gyroBusy = true;
    const pending = this.o.setGyro(true);
    this.sync();
    void pending.then((r) => {
      this.gyroBusy = false;
      if (r === 'denied') this.o.toast('Нет доступа к датчикам движения — разрешите его в настройках браузера');
      else if (r === 'unsupported') this.o.toast('Датчик поворота не найден на этом устройстве');
      else this.o.toast('Обзор поворотом телефона: вкл');
      this.sync();
    });
  }
}
