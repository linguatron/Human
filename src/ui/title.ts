/**
 * Title screen: the game's name and the main menu over the live scene, the camera swinging slowly around the
 * body behind them (frontCamera.ts). It is shown at the start unless a link or a tool opened a view of its own,
 * and again from «Главное меню»; it leaves by itself: at «Начать полёт» (a click into the scene, W A S D) the camera glides down to the
 * «Обзор» point; a teleport, a tour, a quiz or anybody else who places the camera just takes over.
 *
 * One row is lit, and it is the one with the keyboard focus: the arrows, Tab and a moving mouse all move the focus.
 *
 * The pose is written through FlyControls.rig() once per frame, so nothing else in the app has to know.
 */
import type { V3 } from '../sdf/types';
import { h, inputEnv, isTyping, prefersReducedMotion, trapTab } from './dom';
import { frontPose, frontTurn } from './frontCamera';

/** The parts of the app the title moves and watches. */
export interface TitleHost {
  camera: { readonly position: { x: number; y: number; z: number }; fov: number; readonly aspect: number; updateProjectionMatrix(): void };
  controls: {
    rig(pos: V3, yaw: number, pitch: number, roll: number, scale: number): void;
    readonly locked: boolean;
    readonly teleporter: { readonly busy: boolean };
    /** Where back() leads from here: the overview, not the title's own camera (its lens is another one). */
    homePose: { pos: V3; look: V3; scale: number } | null;
  };
  /** Where the flight begins. */
  overview: { pos: V3; look: V3; scale: number };
}

export interface TitleItem { id: string; label: string; note: string; run(): void }

interface TitleOptions {
  items: TitleItem[];
  /** Capture the mouse / the touch flight («Начать полёт»). */
  fly(): void;
  /** The title came or went. */
  onChange(): void;
  /** A dialog lies over the title. */
  covered(): boolean;
}

/** Seconds of the glide from the title's view into the flight. */
const GLIDE = 1.5;
/** The figure of the loading screen needs this long to settle and dissolve: then the camera starts to swing. */
const HOLD = 1.6;

type Mode = 'off' | 'on' | 'leaving' | 'glide';

export class TitleScreen {
  readonly el: HTMLElement;
  private mode: Mode = 'off';
  private host: TitleHost | null = null;
  private readonly buttons: HTMLButtonElement[] = [];
  private readonly note: HTMLElement;
  private readonly count = h('div', { class: 'hv-title-count' });
  private active = 0;
  private t = 0;
  private entered = false;
  private fading = false;
  /** The teleport that leads back to the title is still running (it is not somebody else's). */
  private arriving = false;
  private hideTimer = 0;
  private since = 0;
  private turn = 0;
  private flightFov = 70;
  private fovFrom = 70;
  private readonly at: V3 = [NaN, NaN, NaN];
  private from: { r: number; a: number; y: number; yaw: number; pitch: number } | null = null;

  constructor(private readonly opts: TitleOptions) {
    this.note = h('p', { class: 'hv-menu-note', 'aria-hidden': 'true' });
    const list = h('ul', { class: 'hv-menu-list' });
    opts.items.forEach((it, i) => {
      const id = `hv-menu-note-${it.id}`;
      const b = h('button', { class: 'hv-menu-item', type: 'button', 'aria-describedby': id, onclick: () => it.run() },
        h('span', null, it.label), h('span', { id, hidden: true }, it.note));
      // (only a pointer that moves: a menu that comes back under a resting cursor keeps its row)
      b.addEventListener('pointermove', (e) => {
        if (this.on && e.pointerType === 'mouse' && (e.movementX || e.movementY) && document.activeElement !== b) b.focus({ preventScroll: true });
      });
      b.addEventListener('focus', () => this.setActive(i));
      const li = h('li', null, b);
      li.style.setProperty('--i', String(i));
      this.buttons.push(b);
      list.appendChild(li);
    });
    const key = (k: string[], text: string) => h('span', null, ...k.map((x) => h('kbd', { class: 'hv-kbd' }, x)), text);
    const foot = h('div', { class: 'hv-title-foot', 'aria-hidden': 'true' },
      key(['↑', '↓'], 'выбор'), key(['Enter'], 'открыть'), key(['H'], 'справка'));
    this.note.style.setProperty('--i', String(opts.items.length));
    foot.style.setProperty('--i', String(opts.items.length + 1));
    this.count.style.setProperty('--i', String(opts.items.length + 1));
    this.el = h('section', { class: 'hv-title is-off', 'aria-label': 'Главное меню', hidden: true },
      h('div', { class: 'hv-front' }, lockup(), h('nav', { class: 'hv-menu', 'aria-label': 'Главное меню' }, list, this.note), foot, this.count));
    this.setActive(0);
  }

  /** The title is on screen (the HUD, the hint and the bars keep out of the way). */
  get on(): boolean { return this.mode === 'on'; }

  /** On screen or still fading out: the flight's interface comes in after it, not through it. */
  get onStage(): boolean { return this.on || this.fading; }

  setCount(text: string): void { this.count.textContent = text; }

  /** Take the camera: the pose stands from now on (behind the loading screen), the menu waits for enter(). */
  begin(host: TitleHost): void {
    this.end();
    window.clearTimeout(this.hideTimer);
    this.host = host;
    this.flightFov = host.camera.fov;
    host.controls.homePose = host.overview;
    this.mode = 'on';
    this.t = this.turn = 0;
    this.at[0] = NaN;
    this.from = null;
    this.entered = false;
    this.arriving = host.controls.teleporter.busy;
    this.el.classList.add('is-off');
    this.el.hidden = false;
    window.addEventListener('keydown', this.onKey, true);
    this.setActive(0);
    this.frame(0);
    this.opts.onChange();
  }

  /** The scene shows: the menu comes in, the camera begins to swing. `delay`: seconds until the first row. */
  enter(delay: number): void {
    if (this.mode !== 'on' || this.entered) return;
    this.entered = true;
    this.t = -HOLD;
    this.el.style.setProperty('--d', `${delay}s`);
    this.el.classList.add('is-in');
    this.el.classList.remove('is-off');
    this.focus();
  }

  /** Keyboard focus to the current row (not on touch screens). */
  focus(): void {
    if (this.mode === 'on' && this.entered && !inputEnv.touch) this.buttons[this.active].focus({ preventScroll: true });
  }

  private setActive(i: number): void {
    const n = this.buttons.length;
    const k = (i + n) % n;
    if (k === this.active && this.note.childElementCount) return;
    this.active = k;
    this.buttons.forEach((b, j) => b.classList.toggle('is-active', j === k));
    this.note.replaceChildren(h('span', null, this.opts.items[k].note));
  }

  /** «Начать полёт»: glide to the «Обзор» distance on the side of the body the camera is on. */
  start(): void {
    if (this.mode !== 'on' || !this.host) return;
    this.opts.fly();
    this.glide();
  }

  private glide(): void {
    const p = this.host!.camera.position;
    const pose = frontPose(this.host!.camera.aspect, this.turn);
    this.from = { r: Math.hypot(p.x, p.z), a: Math.atan2(p.x, p.z), y: p.y, yaw: pose.yaw, pitch: pose.pitch };
    this.fovFrom = this.host!.camera.fov;
    if (this.mode === 'on') this.hide();
    this.mode = 'glide';
    this.since = 0;
  }

  /** Something else takes over (teleport, tour, quiz): the menu goes, the view stands until the cut. */
  leave(): void {
    if (this.mode !== 'on') return;
    this.mode = 'leaving';
    this.since = 0;
    this.hide();
  }

  private hide(): void {
    this.el.classList.add('is-off');
    this.el.classList.remove('is-in');
    const a = document.activeElement as HTMLElement | null;
    if (a && this.el.contains(a)) a.blur();
    this.fading = true;
    window.setTimeout(() => { this.fading = false; this.opts.onChange(); }, 380);
    this.opts.onChange();
  }

  private setFov(fov: number): void {
    const c = this.host!.camera;
    if (c.fov === fov) return;
    c.fov = fov;
    c.updateProjectionMatrix();
  }

  private end(): void {
    if (this.mode === 'off') return;
    const was = this.mode;
    this.setFov(this.flightFov);
    this.host!.controls.homePose = null;
    this.mode = 'off';
    if (was === 'on') this.hide();
    window.removeEventListener('keydown', this.onKey, true);
    this.hideTimer = window.setTimeout(() => { this.el.hidden = true; }, 500);
    this.opts.onChange();
  }

  /** Once per frame, after everything else that may move the camera. */
  frame(dt: number): void {
    const H = this.host;
    if (this.mode === 'off' || !H) return;
    const c = H.camera, p = c.position, at = this.at;
    const moved = Math.hypot(p.x - at[0], p.y - at[1], p.z - at[2]);
    // somebody else has placed the camera: his from here on, with the flight's lens at once
    if (moved > 0.01) { this.end(); return; }
    this.since += dt;
    if (this.mode === 'on') {
      if (!H.controls.teleporter.busy) {
        this.arriving = false;
        if (H.controls.locked) this.glide();
      } else if (!this.arriving) this.leave();
    }
    // nobody took the camera away (a question «Найди структуру» asked from the title): it flies to where a flight begins
    if (this.mode === 'leaving' && !H.controls.teleporter.busy && this.since > 0.1) this.glide();
    const f = this.from;
    if (this.mode === 'glide' && f) {
      const k = Math.min(1, this.since / (prefersReducedMotion() ? 0.01 : GLIDE)), e = smooth(k);
      const o = H.overview, r = Math.hypot(o.pos[0], o.pos[2]);
      const rr = mix(f.r, r, e), y = mix(f.y, o.pos[1], e);
      const pitch = Math.atan2(o.look[1] - o.pos[1], r);
      this.write([rr * Math.sin(f.a), y, rr * Math.cos(f.a)], mix(f.yaw, f.a, e), mix(f.pitch, pitch, e), o.scale);
      this.setFov(mix(this.fovFrom, this.flightFov, e));
      if (k >= 1) this.end();
      return;
    }
    if (this.entered && this.mode === 'on') this.t += dt;
    this.turn = prefersReducedMotion() ? 0 : frontTurn(this.t);
    const pose = frontPose(c.aspect, this.turn);
    this.write(pose.pos, pose.yaw, pose.pitch, H.overview.scale);
    this.setFov(pose.fov);
  }

  private write(pos: V3, yaw: number, pitch: number, scale: number): void {
    const H = this.host!;
    H.controls.rig(pos, yaw, pitch, 0, scale);
    const p = H.camera.position;
    this.at[0] = p.x; this.at[1] = p.y; this.at[2] = p.z;
  }

  /** In the capture phase: the menu's keys must not reach the app's shortcuts (Tab opens the teleport menu there). */
  private readonly onKey = (e: KeyboardEvent): void => {
    if (this.mode !== 'on' || !this.entered || this.opts.covered() || isTyping(e) || e.ctrlKey || e.metaKey || e.altKey) return;
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.code];
    if (step) this.setActive(this.active + step);
    else if (e.code === 'Home') this.setActive(0);
    else if (e.code === 'End') this.setActive(this.buttons.length - 1);
    else if (e.code === 'Tab') { e.stopPropagation(); trapTab(e, this.el); return; }
    else if (/^Key[WASD]$/.test(e.code)) { e.stopPropagation(); if (!e.repeat) this.start(); return; }
    else if (e.code === 'Enter' && !this.el.contains(document.activeElement)) { if (!e.repeat) this.buttons[this.active].click(); }
    else return;
    e.preventDefault();
    e.stopPropagation();
    if (step || e.code === 'Home' || e.code === 'End') this.buttons[this.active].focus({ preventScroll: true });
  };

  dispose(): void {
    this.mode = 'off';
    window.removeEventListener('keydown', this.onKey, true);
  }
}

const mix = (a: number, b: number, t: number): number => a + (b - a) * t;
const smooth = (t: number): number => t * t * t * (t * (6 * t - 15) + 10);

/** The game's name, in the same place as on the loading screen (whose markup it repeats). */
function lockup(): HTMLElement {
  const boot = document.querySelector('.hv-lockup');
  if (boot) return boot.cloneNode(true) as HTMLElement;
  return h('h1', { class: 'hv-lockup' }, 'Путешествие по телу человека');
}
