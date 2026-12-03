/**
 * HTML overlay: HUD, teleport menu, info card, settings, help, mini-map, loading screen,
 * fade overlay and toasts. Plain DOM + CSS (styles.css), no framework.
 * OWNER: UI agent (docs/ARCHITECTURE.md §5.3).
 *
 * Keyboard: global hotkeys live in App.ts. The UI itself only handles Escape (close panels)
 * and V (mini-map) globally; inside its dialogs it also handles Tab (focus trap) and list
 * navigation keys, stopping their propagation so App does not act on them twice.
 */
import type { Anatomy } from '../anatomy/registry';
import type { LayerId, Poi } from '../anatomy/types';
import type { AppState, QualityId } from '../app/state';
import type { LodStats } from '../meshing/LodManager';
import { h, isTyping, kbds, storage, trapTab } from './dom';
import { describeRegion, distanceToBody, formatCount, isFarFromBody, plural, systemColor } from './format';
import { HelpOverlay } from './help';
import { Hud } from './hud';
import { icon, type IconName } from './icons';
import { InfoCard } from './info';
import { HINT_KEYS } from './keys';
import { LoadingScreen } from './loading';
import { MiniMap } from './minimap';
import { SettingsPanel } from './settings';
import { TeleportMenu } from './teleport';
import { Toasts } from './toasts';

export interface UIActions {
  /** All teleport points (built-in + modules) with hotkeys assigned. */
  getPois(): Poi[];
  teleport(poi: Poi): void;
  back(): void;
  setQuality(id: QualityId): void;
  setLayer(layer: LayerId, on: boolean): void;
  setXray(on: boolean): void;
  setCollision(on: boolean): void;
  setAutoScale(on: boolean): void;
  setHeadlamp(on: boolean): void;
  /** Re-capture the mouse and continue flying. */
  resume(): void;
}

export interface HudInfo {
  fps: number;
  position: [number, number, number];
  lod: LodStats;
  /**
   * Unit camera forward vector (optional). Used for the mini-map facing tick; when absent the
   * UI falls back to the direction of motion.
   */
  forward?: [number, number, number];
}

type ModalId = 'teleport' | 'settings' | 'help';
type ToolId = 'teleport' | 'info' | 'settings' | 'help' | 'minimap';
type V3 = [number, number, number];

const HELP_SEEN_KEY = 'hv-help-seen';
const MINIMAP_KEY = 'hv-minimap';
/** Windows where the mini-map is shown by default (it would cover the scene on phones). */
const WIDE_QUERY = '(min-width: 720px) and (min-height: 520px)';

export class UI {
  private readonly hud: Hud;
  private readonly teleportMenu: TeleportMenu;
  private readonly settings: SettingsPanel;
  private readonly help: HelpOverlay;
  private readonly info: InfoCard;
  private readonly minimap: MiniMap;
  private readonly toasts = new Toasts();
  private readonly loading: LoadingScreen;

  private readonly layer: HTMLElement;
  private readonly dialogs: Record<ModalId, HTMLElement>;
  private readonly fadeEl = h('div', { class: 'hv-fade', 'aria-hidden': 'true' });
  private readonly crosshair = h('div', { class: 'hv-crosshair', 'aria-hidden': 'true' }, h('span'), h('span'));
  private readonly hint: HTMLElement;
  private readonly toolbar: HTMLElement;
  private readonly toolBtns = {} as Record<ToolId, HTMLButtonElement>;
  private readonly owned: HTMLElement[] = [];

  private modal: ModalId | null = null;
  private infoOpen = false;
  private unsubscribe: () => void;
  private lastPos: V3 | null = null;
  private heading: V3 | null = null;
  private disposed = false;
  /** Outside and far from the body: the HUD shows an overview instead of «рядом: …». */
  private far = false;
  private wideQuery: MediaQueryList | null = null;

  constructor(
    readonly root: HTMLElement,
    readonly state: AppState,
    readonly anatomy: Anatomy,
    readonly actions: UIActions,
  ) {
    this.hud = new Hud(state);

    this.teleportMenu = new TeleportMenu({
      getPois: () => this.actions.getPois(),
      getView: () => ({ layers: this.state.layers, xray: this.state.xray }),
      onPick: (poi) => {
        this.actions.teleport(poi);
        this.closeModal();
        this.actions.resume();
      },
      onBack: () => {
        this.actions.back();
        this.closeModal();
        this.actions.resume();
      },
      onClose: () => this.closeModal(),
    });

    this.settings = new SettingsPanel({
      state,
      actions,
      getMinimap: () => this.minimap?.isVisible ?? false,
      setMinimap: (on) => this.setMinimap(on, false),
      onClose: (resume) => this.closeModal(resume),
      onHelp: () => this.openModal('help'),
    });

    this.help = new HelpOverlay({ onClose: (resume) => this.closeModal(resume) });
    this.info = new InfoCard({ onClose: () => this.toggleInfo() });
    this.info.el.hidden = true;
    this.minimap = new MiniMap({ onClose: () => this.setMinimap(false, false) });
    this.loading = new LoadingScreen({ onHidden: () => this.onLoaded() });

    // modal layer (the layer itself acts as the backdrop)
    this.dialogs = { teleport: this.teleportMenu.el, settings: this.settings.el, help: this.help.el };
    this.layer = h('div', { class: 'hv-modal-layer' }, this.teleportMenu.el, this.settings.el, this.help.el);
    this.layer.addEventListener('mousedown', (e) => {
      // click on the dimmed backdrop → close and continue flying
      if (e.target === this.layer && e.button === 0) this.layer.dataset.downOnBackdrop = '1';
    });
    this.layer.addEventListener('click', (e) => {
      const ok = e.target === this.layer && this.layer.dataset.downOnBackdrop === '1';
      delete this.layer.dataset.downOnBackdrop;
      if (ok) this.closeModal(true);
    });
    this.layer.addEventListener('keydown', (e) => {
      if (e.key !== 'Tab' || !this.modal) return;
      // keep focus inside the dialog; App binds Tab to the teleport menu — not inside dialogs
      e.stopPropagation();
      trapTab(e, this.dialogs[this.modal]);
    });

    this.hint = h('div', { class: 'hv-hint hv-glass', role: 'note' },
      h('div', { class: 'hv-hint-title' }, 'Кликните, чтобы начать полёт'),
      h('dl', { class: 'hv-keys hv-hint-keys' },
        ...HINT_KEYS.flatMap((k) => [h('dt', null, kbds(k.keys, k.chord)), h('dd', null, k.text)])),
      h('div', { class: 'hv-hint-help' }, h('kbd', { class: 'hv-kbd' }, 'H'), ' — справка по управлению'),
      isTouchOnly() ? h('div', { class: 'hv-hint-touch' }, 'Для полёта нужны клавиатура и мышь.') : null,
    );

    const tool = (id: ToolId, ic: IconName, label: string, key: string, fn: () => void) => {
      const b = h('button', { class: 'hv-tool', type: 'button', 'aria-label': `${label} (${key})`, title: `${label} — ${key}`, onclick: fn },
        icon(ic, 18), h('span', { class: 'hv-tool-label' }, label));
      this.toolBtns[id] = b;
      return b;
    };
    this.toolbar = h('nav', { class: 'hv-toolbar', 'aria-label': 'Панели' },
      tool('teleport', 'teleport', 'Телепорт', 'T', () => this.toggleTeleport()),
      tool('info', 'info', 'Карточка', 'I', () => this.toggleInfo()),
      tool('minimap', 'map', 'Карта', 'V', () => this.setMinimap(!this.minimap.isVisible, false)),
      tool('settings', 'settings', 'Настройки', 'O', () => this.toggleSettings()),
      tool('help', 'help', 'Справка', 'H', () => this.toggleHelp()),
    );
    this.toolBtns.info.setAttribute('aria-pressed', 'false');

    for (const el of [
      this.hud.el, this.toolbar, this.crosshair, this.hint, this.info.el, this.minimap.el, this.toasts.el,
      this.layer, this.loading.el, this.fadeEl,
    ]) {
      root.appendChild(el);
      this.owned.push(el);
    }

    // mini-map: the user's choice when there is one, otherwise on for wide-enough windows
    // (and it keeps following the window size until the user toggles it)
    const savedMap = storage.get(MINIMAP_KEY);
    if (savedMap === null) {
      try { this.wideQuery = window.matchMedia(WIDE_QUERY); } catch { this.wideQuery = null; }
      this.wideQuery?.addEventListener('change', this.onWideChange);
      this.setMinimap(this.wideQuery?.matches ?? window.innerWidth >= 720, false, false);
    } else {
      this.setMinimap(savedMap === '1', false, false);
    }
    this.setFade(0);

    this.unsubscribe = state.on((key) => {
      switch (key) {
        case 'region': case 'aim':
          this.hud.renderRegion();
          this.renderAim();
          if (this.infoOpen) this.info.render(this.state.region, this.far, this.state.aim);
          break;
        case 'quality': case 'xray': case 'collision': case 'autoScale': case 'headlamp': case 'layers':
          this.hud.renderModes();
          this.settings.sync();
          break;
        case 'flying':
          this.refresh();
          break;
        default:
          // speed / effectiveScale / userScale change every frame — read in update() instead
          break;
      }
    });
    window.addEventListener('keydown', this.onKeyDown);
    this.refresh();
  }

  /** Called ~10×/s with live info; also read `state` for region, scale, speed, toggles. */
  update(info: HudInfo): void {
    if (this.disposed) return;
    this.hud.update(info);
    const p = info.position;
    if (!p) return;
    const far = isFarFromBody(distanceToBody(p), this.far);
    if (far !== this.far) {
      this.far = far;
      this.hud.setFar(far);
      this.renderAim();
      if (this.infoOpen) this.info.render(this.state.region, far, this.state.aim);
    }
    let dir: V3 | null = null;
    const f = info.forward;
    if (f && Number.isFinite(f[0])) {
      const l = Math.hypot(f[0], f[1], f[2]);
      if (l > 1e-9) dir = [f[0] / l, f[1] / l, f[2] / l];
    } else {
      // fallback: direction of motion (kept while hovering)
      if (this.lastPos) {
        const d: V3 = [p[0] - this.lastPos[0], p[1] - this.lastPos[1], p[2] - this.lastPos[2]];
        const l = Math.hypot(d[0], d[1], d[2]);
        if (l > Math.max(this.state.effectiveScale * 0.05, 1e-7)) this.heading = [d[0] / l, d[1] / l, d[2] / l];
        if (l > 0.5) this.heading = null; // teleport jump, not motion
      }
      dir = this.heading;
    }
    this.lastPos = [p[0], p[1], p[2]];
    this.minimap.update([p[0], p[1], p[2]], dir, this.state.region.where !== 'outside');
  }

  /** Crosshair accent while the HUD names the structure under it («в прицеле»). */
  private renderAim(): void {
    const w = describeRegion(this.state.region, this.far, this.state.aim);
    const on = !!w.aimed;
    this.crosshair.classList.toggle('is-aim', on);
    this.crosshair.style.setProperty('--hv-aim', on ? systemColor(w.label?.system) : '');
  }

  /** 0 = transparent, 1 = black (teleport transitions). */
  setFade(a: number): void {
    const v = Number.isFinite(a) ? Math.max(0, Math.min(1, a)) : 0;
    this.fadeEl.style.opacity = v.toFixed(3);
    this.fadeEl.style.visibility = v > 0.001 ? 'visible' : 'hidden';
  }

  toggleTeleport(): void {
    if (this.modal === 'teleport') this.closeModal(); else this.openModal('teleport');
  }

  toggleInfo(): void {
    this.infoOpen = !this.infoOpen;
    this.info.el.hidden = !this.infoOpen;
    this.root.classList.toggle('hv-info-open', this.infoOpen);
    if (this.infoOpen) this.info.render(this.state.region, this.far, this.state.aim);
    this.toolBtns.info.setAttribute('aria-pressed', String(this.infoOpen));
  }

  toggleHelp(): void {
    if (this.modal === 'help') this.closeModal(); else this.openModal('help');
  }

  toggleSettings(): void {
    if (this.modal === 'settings') this.closeModal(); else this.openModal('settings');
  }

  /** Short transient message. */
  toast(msg: string): void {
    this.toasts.show(msg);
  }

  /** True while a panel that needs the mouse is open (pointer lock must stay released). */
  get modalOpen(): boolean { return this.modal !== null; }

  /** Loading screen progress 0..1; hidden at 1. */
  setLoading(p: number, text?: string): void {
    this.loading.set(p, text);
    this.refresh();
  }

  /** Mini-map visibility (V). Persisted per browser. */
  setMinimap(on: boolean, announce = true, persist = true): void {
    this.minimap.setVisible(on);
    if (persist) {
      storage.set(MINIMAP_KEY, on ? '1' : '0');
      this.stopFollowingWidth();
    }
    this.toolBtns.minimap.setAttribute('aria-pressed', String(on));
    this.settings.sync();
    if (announce) this.toast(on ? 'Мини-карта: вкл' : 'Мини-карта: выкл');
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.unsubscribe();
    window.removeEventListener('keydown', this.onKeyDown);
    this.stopFollowingWidth();
    this.toasts.dispose();
    this.minimap.dispose();
    this.loading.dispose();
    for (const el of this.owned) el.remove();
    this.root.classList.remove('hv-flying', 'hv-info-open');
  }

  // ───────────────────────────── internals ─────────────────────────────

  private openModal(id: ModalId): void {
    if (this.modal === id) return;
    if (this.modal) this.dialogs[this.modal].classList.remove('is-open');
    this.modal = id;
    // a dialog needs the mouse
    if (document.pointerLockElement) document.exitPointerLock();
    this.layer.classList.add('is-open');
    this.dialogs[id].classList.add('is-open');
    this.layer.dataset.modal = id;
    switch (id) {
      case 'teleport':
        this.teleportMenu.open(true);
        break;
      case 'settings':
        this.settings.sync();
        requestAnimationFrame(() => this.settings.focusFirst());
        break;
      case 'help': {
        const nLabels = this.anatomy?.labels?.filter((l, i) => i > 0 && !!l?.key).length ?? 0;
        const nPois = this.actions.getPois()?.length ?? 0;
        this.help.setStats(nLabels || nPois
          ? `В атласе: ${formatCount(nLabels)} ${plural(nLabels, 'структура', 'структуры', 'структур')} с описаниями и ${formatCount(nPois)} ${plural(nPois, 'точка', 'точки', 'точек')} телепортации.`
          : '');
        this.help.setHotkeys(this.actions.getPois() ?? []);
        requestAnimationFrame(() => this.help.focusFirst());
        break;
      }
    }
    this.refresh();
  }

  private closeModal(resume = false): void {
    if (!this.modal) return;
    this.dialogs[this.modal].classList.remove('is-open');
    this.modal = null;
    this.layer.classList.remove('is-open');
    delete this.layer.dataset.modal;
    // never leave focus in a hidden input: App ignores hotkeys typed into inputs
    const a = document.activeElement as HTMLElement | null;
    if (a && this.layer.contains(a)) a.blur();
    this.refresh();
    if (resume) this.actions.resume();
  }

  private onLoaded(): void {
    this.refresh();
    if (storage.get(HELP_SEEN_KEY) !== '1') {
      storage.set(HELP_SEEN_KEY, '1');
      if (!this.modal) this.openModal('help');
    }
  }

  /** Visibility of the hint / crosshair / toolbar depending on flying, dialogs and loading. */
  private refresh(): void {
    const flying = this.state.flying;
    const busy = this.loading.visible;
    this.hint.hidden = flying || this.modal !== null || busy;
    this.crosshair.classList.toggle('is-idle', !flying);
    this.crosshair.hidden = this.modal !== null || busy;
    this.root.classList.toggle('hv-flying', flying);
    for (const id of ['teleport', 'settings', 'help'] as const) {
      this.toolBtns[id].setAttribute('aria-expanded', String(this.modal === id));
    }
  }

  private onWideChange = (e: MediaQueryListEvent): void => {
    if (!this.disposed) this.setMinimap(e.matches, false, false);
  };

  private stopFollowingWidth(): void {
    this.wideQuery?.removeEventListener('change', this.onWideChange);
    this.wideQuery = null;
  }

  private onKeyDown = (e: KeyboardEvent): void => {
    if (e.defaultPrevented && e.key !== 'Escape') return;
    if (e.key === 'Escape' || e.code === 'Escape') {
      if (this.modal) {
        e.preventDefault();
        this.closeModal();
      } else if (this.infoOpen && !document.pointerLockElement && !this.state.flying) {
        this.toggleInfo();
      }
      return;
    }
    if (e.code === 'KeyV' && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey && !isTyping(e)) {
      this.setMinimap(!this.minimap.isVisible);
    }
  };
}

function isTouchOnly(): boolean {
  try {
    return window.matchMedia('(pointer: coarse)').matches && !window.matchMedia('(any-pointer: fine)').matches;
  } catch {
    return false;
  }
}
