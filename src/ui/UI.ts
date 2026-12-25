/**
 * HTML overlay: title screen, HUD, teleport menu, info card, settings, help, mini-map, place titles,
 * fade overlay and toasts (the loading screen lies over all of it: loading.ts). Plain DOM + CSS (styles.css), no framework.
 * OWNER: UI agent (docs/ARCHITECTURE.md §5.3).
 *
 * Keyboard: global hotkeys live in App.ts. The UI itself only handles Escape (close panels, end
 * a guided tour) and V (mini-map) globally; inside its dialogs it also handles Tab (focus trap) and
 * list navigation keys, stopping their propagation so App does not act on them twice.
 *
 * Guided tours: «Экскурсии» (G) lists them, the tour bar (bottom) shows the running one; the HUD,
 * the info card (stop structure) and the mini-map (route) follow setTour(). «Закладки» (B) saves
 * and restores views and copies links to them. «Квиз» (K): the quiz dialog (topics, results) and the
 * quiz bar (bottom) with the current question; while a «Что это?» question is open the HUD and the
 * info card do not name what is in the crosshair (setQuizMask).
 *
 * Keyboard access to the bars: F6 (or Shift+F6) moves the focus into the quiz / tour bar, the info
 * card and the toolbar in turn and back to the scene; Tab and Shift+Tab then move within that part.
 * With nothing focused Tab still opens the teleport menu (App).
 *
 * Touch (bindTouch / setInputMode): in touch mode the root gets `.hv-touch` — the stick and the
 * flight buttons appear (touchpad.ts), tap targets grow to ≥ 44 px, dialogs become bottom sheets on
 * phones, the bars move above the stick band, «Ещё» collects what keys do (more.ts), and the start
 * hint / help explain gestures instead of keys. `.hv-touch-only` (no fine pointer at all) also hides
 * keyboard hints. Both inputs keep working on hybrid devices.
 */
import type { Anatomy, ScanSpace } from '../anatomy/registry';
import type { LabelDef, LayerId, Poi } from '../anatomy/types';
import type { AppState, QualityId } from '../app/state';
import type { LodStats } from '../meshing/LodManager';
import type { TourInfo, TourView } from '../tours/player';
import type { QuizTopicId } from '../data/quiz';
import type { QuizMode } from '../quiz/bank';
import type { QuizResults, QuizTopicInfo, QuizView } from '../quiz/session';
import type { SurveyView } from '../quiz/survey';
import type { Bookmark } from '../tours/views';
import type { V3 as Vec3 } from '../sdf/types';
import type { InputMode, TouchSource } from '../controls/touchInput';
import { BookmarksPanel } from './bookmarks';
import { copyToClipboard, focusables, gestureCaps, h, inputEnv, isTyping, kbds, storage, tip, trapTab } from './dom';
import { describeRegion, distanceToBody, formatCount, formatScale, groupName, isFarFromBody, plural, systemColor, systemName } from './format';
import { HelpOverlay } from './help';
import { Hud } from './hud';
import { icon, type IconName } from './icons';
import { InfoCard } from './info';
import { HINT_KEYS, TOUCH_HINT_KEYS } from './keys';
import { loadingScreen } from './loading';
import { MiniMap } from './minimap';
import { scanMapSpace } from './scanSilhouette';
import { MorePanel } from './more';
import { PlaceGate, PlaceTitle, placeWords } from './placeTitle';
import { QuizBar, QuizPanel } from './quiz';
import { SettingsPanel } from './settings';
import { TeleportMenu } from './teleport';
import { TitleScreen, type TitleHost } from './title';
import { Toasts } from './toasts';
import { TouchPad } from './touchpad';
import { TourBar } from './tourbar';
import { ToursPanel } from './tours';
import { WaitScreen } from './wait';

export interface UIActions {
  /** All teleport points (built-in + modules) with hotkeys assigned. */
  getPois(): Poi[];
  teleport(poi: Poi): void;
  back(): void;
  /** There is a place to go back to. */
  canGoBack(): boolean;
  /** «Главное меню»: end whatever runs and bring the title screen back. */
  mainMenu(): void;
  setQuality(id: QualityId): void;
  setLayer(layer: LayerId, on: boolean): void;
  setXray(on: boolean): void;
  setCollision(on: boolean): void;
  setAutoScale(on: boolean): void;
  setHeadlamp(on: boolean): void;
  /** «Озвучка» (narration of cards, teleport points and tour stops). */
  setNarration(on: boolean): void;
  /** The browser can speak (Web Speech API). */
  narrationAvailable(): boolean;
  /** Re-capture the mouse and continue flying. */
  resume(): void;

  // ── guided tours (src/tours)
  getTours(): TourInfo[];
  /** Resolve the tours / estimate their durations in the background; `onUpdate` after each. */
  warmTours(onUpdate: () => void): void;
  startTour(id: string): void;
  stopTour(): void;
  /** Pause ↔ continue. */
  pauseTour(): void;
  nextStop(): void;
  setTourSpeed(k: number): void;
  setTourVoice(on: boolean): void;
  activeTourId(): string | null;

  // ── bookmarks and view links
  getBookmarks(): Bookmark[];
  saveBookmark(name: string): Bookmark | null;
  goBookmark(b: Bookmark): void;
  renameBookmark(id: string, name: string): void;
  deleteBookmark(id: string): void;
  /** Link (URL with #v=…) to a bookmark, or to the current view. */
  viewLink(b?: Bookmark): string;

  // ── quizzes (src/quiz)
  quizTopics(): QuizTopicInfo[];
  quizPreparing(): boolean;
  /** Prepare the question bank in the background; `onReady` after it. */
  quizPrepare(onReady: () => void): void;
  quizRoundSize(topic: QuizTopicId, mode: QuizMode): number | null;
  startQuiz(topic: QuizTopicId, mode: QuizMode): void;
  /** A round runs: its short description, else null. */
  quizRunning(): string | null;
  quizChoose(i: number): void;
  quizHint(): void;
  quizShow(): void;
  quizSkip(): void;
  quizNext(): void;
  quizReturn(): void;
  /** End the round (results). */
  quizStop(): void;
  /** Fly to a view (review of a structure after a round). */
  quizGo(v: SurveyView): void;

  // ── narration (settings «Озвучка»)
  /** The info card was opened (I) showing this structure / closed (null). */
  cardShown(label: LabelDef | null, title: string): void;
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

/** The title of an arrival waits this long for the picture (ms); then a toast says the name. */
const PLACE_WAIT_MS = 6000;

/** Heading above a point's name; a bookmark, a link or a tour stop belongs to no group of the list. */
const groupOf = (poi: Poi): string => (['view', 'tour', 'quiz-review'].includes(poi.id) ? '' : groupName(poi.group));

type ModalId = 'teleport' | 'settings' | 'help' | 'tours' | 'bookmarks' | 'quiz' | 'more';
type ToolId = 'teleport' | 'tours' | 'quiz' | 'bookmarks' | 'info' | 'settings' | 'help' | 'minimap' | 'more';
type V3 = [number, number, number];

/** Drag-to-look speed on touch screens (per browser). */
const LOOK_SPEED_KEY = 'hv-touch-look';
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
  private readonly loading = loadingScreen();
  private readonly title: TitleScreen;
  private readonly place = new PlaceTitle();
  private readonly placeGate = new PlaceGate();
  private readonly toursPanel: ToursPanel;
  private readonly bookmarksPanel: BookmarksPanel;
  private readonly tourBar: TourBar;
  private readonly quizPanel: QuizPanel;
  private readonly quizBar: QuizBar;
  private readonly morePanel: MorePanel;
  private readonly touchPad: TouchPad;
  /** Touch mode: the start hint explains gestures once, until the first touch flight. */
  private touchMode = false;
  private touchHintDone = false;
  /** The user has flown: the key hint has done its work. */
  private flown = false;
  private touchSrc: TouchSource | null = null;
  /** Current quiz question (null: no round). */
  private quiz: QuizView | null = null;
  /** A «Что это?» question is open: the HUD / card must not name the structure in the crosshair. */
  private quizMask = false;
  /** Structure pinned to the info card (quiz review), until the card is closed or the user flies. */
  private pinned: { label: LabelDef; kicker: string } | null = null;
  /** Results waiting for the quiz dialog. */
  private pendingResults: QuizResults | null = null;
  /** Running tour (null: none) and the structure of the stop on screen. */
  private tour: TourView | null = null;
  private tourLabel: LabelDef | null = null;
  private tourRouteId = '';

  private readonly layer: HTMLElement;
  private readonly dialogs: Record<ModalId, HTMLElement>;
  private readonly fade = new WaitScreen();
  /** A teleport has arrived where the picture is still coarse: its title waits for it. */
  private pendingPlace: { poi: Poi; ready: () => boolean; since: number } | null = null;
  private readonly crosshair = h('div', { class: 'hv-crosshair', 'aria-hidden': 'true' }, h('span'), h('span'));
  private readonly hint: HTMLElement;
  private readonly hintTouch: HTMLElement;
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
    this.hud = new Hud(state, (id) => {
      const s = this.state;
      if (id === 'ghost') this.actions.setCollision(!s.collision);
      else if (id === 'autoScale') this.actions.setAutoScale(!s.autoScale);
      else if (id === 'xray') this.actions.setXray(!s.xray);
      else this.actions.setHeadlamp(!s.headlamp);
    });

    this.teleportMenu = new TeleportMenu({
      getPois: () => this.actions.getPois(),
      getView: () => ({ layers: this.state.layers, xray: this.state.xray }),
      onPick: (poi) => {
        this.actions.teleport(poi);
        this.closeModal();
        this.actions.resume();
      },
      // (over the title screen «back» is the menu)
      getBack: () => (this.title.on ? 'menu' : this.actions.canGoBack() ? 'place' : null),
      onBack: () => {
        if (this.title.on) { this.closeModal(); return; }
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
      inMenu: () => this.title.on,
      onMenu: () => this.toMenu(),
    });

    this.help = new HelpOverlay({
      // («Понятно — в полёт» over the title screen is its «Начать полёт»)
      onClose: (resume) => { this.closeModal(resume); if (resume && this.title.on) this.title.start(); },
    });
    this.toursPanel = new ToursPanel({
      getTours: () => this.actions.getTours(),
      warm: (cb) => this.actions.warmTours(cb),
      onStart: (id) => { this.closeModal(); this.actions.startTour(id); },
      onClose: () => this.closeModal(),
      activeId: () => this.actions.activeTourId(),
    });
    this.bookmarksPanel = new BookmarksPanel({
      list: () => this.actions.getBookmarks(),
      defaultName: () => this.defaultViewName(),
      save: (name) => this.actions.saveBookmark(name),
      go: (b) => { this.closeModal(); this.actions.goBookmark(b); },
      rename: (id, name) => this.actions.renameBookmark(id, name),
      remove: (id) => this.actions.deleteBookmark(id),
      link: (b) => this.actions.viewLink(b),
      copy: (text) => copyToClipboard(text),
      toast: (msg) => this.toast(msg),
      onClose: () => this.closeModal(),
    });
    this.tourBar = new TourBar({
      pause: () => this.actions.pauseTour(),
      next: () => this.actions.nextStop(),
      stop: () => this.actions.stopTour(),
      card: () => { if (!this.infoOpen) this.toggleInfo(); else this.renderInfo(); },
      setSpeed: (k) => this.actions.setTourSpeed(k),
      setVoice: (on) => this.actions.setTourVoice(on),
      restart: (id) => this.actions.startTour(id),
      openTours: () => this.openModal('tours'),
    }, (px) => this.root.style.setProperty('--hv-tb-h', `${Math.round(px)}px`));
    const barHeight = (px: number) => this.root.style.setProperty('--hv-tb-h', `${Math.round(px)}px`);
    this.quizPanel = new QuizPanel({
      topics: () => this.actions.quizTopics(),
      preparing: () => this.actions.quizPreparing(),
      prepare: (cb) => this.actions.quizPrepare(cb),
      roundSize: (t, m) => this.actions.quizRoundSize(t, m),
      start: (t, m) => { this.closeModal(); this.actions.startQuiz(t, m); },
      running: () => this.actions.quizRunning(),
      resume: () => { this.closeModal(); requestAnimationFrame(() => this.quizBar.focusFirst()); },
      stopRound: () => this.actions.quizStop(),
      card: (l) => { this.closeModal(); this.showLabelCard(l, 'Квиз · повторить'); },
      go: (v) => { this.closeModal(); this.actions.quizGo(v); },
      onClose: () => this.closeModal(),
    });
    this.quizBar = new QuizBar({
      choose: (i) => this.actions.quizChoose(i),
      hint: () => this.actions.quizHint(),
      show: () => this.actions.quizShow(),
      skip: () => this.actions.quizSkip(),
      next: () => this.actions.quizNext(),
      returnToView: () => this.actions.quizReturn(),
      card: (l) => this.showLabelCard(l, 'Квиз'),
      stop: () => this.actions.quizStop(),
    }, barHeight);
    this.info = new InfoCard({ onClose: () => this.toggleInfo() });
    this.info.el.hidden = true;
    this.minimap = new MiniMap({ onClose: () => this.setMinimap(false, false) });
    this.loading.adopt(() => this.onLoaded());
    this.title = new TitleScreen({
      items: [
        { id: 'fly', label: 'Начать полёт', note: 'Летите сами: вокруг тела и внутри него — уменьшаясь до размера клетки.', run: () => this.title.start() },
        { id: 'tours', label: 'Экскурсии', note: 'Автопилот проведёт по телу и расскажет, что вокруг.', run: () => this.openModal('tours') },
        { id: 'quiz', label: 'Квиз', note: 'Найдите структуру, узнайте её с виду, проверьте себя на фактах.', run: () => this.openModal('quiz') },
        { id: 'teleport', label: 'Телепорт', note: 'Сразу в нужное место: выберите точку в списке или найдите её по названию.', run: () => this.openModal('teleport') },
        { id: 'settings', label: 'Настройки', note: 'Детализация, слои тела, режимы полёта, озвучка.', run: () => this.openModal('settings') },
      ],
      fly: () => this.actions.resume(),
      onChange: () => this.refresh(),
      covered: () => this.modal !== null,
    });
    this.morePanel = new MorePanel({
      back: () => { this.closeModal(); this.actions.back(); this.actions.resume(); },
      overview: () => {
        const o = this.actions.getPois().find((p) => p.id === 'overview');
        this.closeModal();
        if (o) this.actions.teleport(o);
        this.actions.resume();
      },
      link: () => { this.closeModal(); void this.copyLink(this.actions.viewLink()); },
      help: () => this.openModal('help'),
      menu: () => this.toMenu(),
      bookmarks: () => this.openModal('bookmarks'),
      toggle: (id) => {
        const s = this.state;
        switch (id) {
          case 'xray': this.actions.setXray(!s.xray); break;
          case 'ghost': this.actions.setCollision(!s.collision); break;
          case 'headlamp': this.actions.setHeadlamp(!s.headlamp); break;
          case 'physio': s.set('physio', !s.physio); break;
          case 'minimap': this.setMinimap(!this.minimap.isVisible, false); break;
        }
      },
      isOn: (id) => id === 'xray' ? this.state.xray : id === 'ghost' ? !this.state.collision
        : id === 'headlamp' ? this.state.headlamp : id === 'physio' ? this.state.physio : this.minimap.isVisible,
      lookSpeed: () => this.touchSrc?.lookSpeed ?? 1,
      setLookSpeed: (k) => {
        if (!this.touchSrc) return;
        this.touchSrc.lookSpeed = k;
        storage.set(LOOK_SPEED_KEY, String(k));
      },
      gyroAvailable: () => this.touchSrc?.gyroAvailable ?? false,
      gyroOn: () => this.touchSrc?.gyroOn ?? false,
      setGyro: (on) => this.touchSrc ? this.touchSrc.setGyro(on) : Promise.resolve('unsupported'),
      toast: (m) => this.toast(m),
      onClose: () => this.closeModal(true),
    });
    this.touchPad = new TouchPad({ root, scaleText: () => formatScale(this.state.userScale) });

    // modal layer (the layer itself acts as the backdrop)
    this.dialogs = {
      teleport: this.teleportMenu.el, settings: this.settings.el, help: this.help.el,
      tours: this.toursPanel.el, bookmarks: this.bookmarksPanel.el, quiz: this.quizPanel.el, more: this.morePanel.el,
    };
    this.layer = h('div', { class: 'hv-modal-layer' }, ...Object.values(this.dialogs));
    this.layer.addEventListener('pointerdown', (e) => {
      // click / tap on the dimmed backdrop → close and continue flying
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

    // one line at the bottom edge: the keys until the first flight, then — whenever the mouse is free — how to go on
    const hintItem = (caps: DocumentFragment, text: string) => h('span', { class: 'hv-hint-item' }, caps, text);
    this.hint = h('div', { class: 'hv-hint is-off', role: 'note' },
      h('div', { class: 'hv-hint-row hv-hint-fly' },
        hintItem(kbds(['Мышь']), 'обзор'),
        ...HINT_KEYS.map((k) => hintItem(kbds(k.keys, k.chord), k.text))),
      h('div', { class: 'hv-hint-row hv-hint-pause' },
        h('span', { class: 'hv-hint-title' }, 'Кликните по сцене, чтобы лететь'),
        hintItem(kbds(['G']), 'экскурсии'), hintItem(kbds(['K']), 'квиз'), hintItem(kbds(['H']), 'справка')),
    );
    // touch screens: no click needed — the gestures, once, until the first touch flight
    this.hintTouch = h('div', { class: 'hv-hint hv-hint-t is-off', role: 'note' },
      h('div', { class: 'hv-hint-row' },
        ...TOUCH_HINT_KEYS.map((k) => hintItem(gestureCaps(k.keys), k.text))),
    );

    const tool = (id: ToolId, ic: IconName, label: string, key: string, fn: () => void) => {
      const b = h('button', {
        class: 'hv-tool', type: 'button', 'aria-label': `${label} (${key})`, onclick: fn,
        'data-label': label, 'data-key': key,
      }, icon(ic, 19), tip(label, key === '…' ? undefined : key));
      this.toolBtns[id] = b;
      return b;
    };
    this.toolbar = h('nav', { class: 'hv-toolbar', 'aria-label': 'Панели' },
      tool('teleport', 'teleport', 'Телепорт', 'T', () => this.toggleTeleport()),
      tool('tours', 'route', 'Экскурсии', 'G', () => this.toggleTours()),
      tool('quiz', 'quiz', 'Квиз', 'K', () => this.toggleQuiz()),
      tool('bookmarks', 'bookmark', 'Закладки', 'B', () => this.toggleBookmarks()),
      tool('info', 'info', 'Карточка', 'I', () => this.toggleInfo()),
      tool('minimap', 'map', 'Карта', 'V', () => this.setMinimap(!this.minimap.isVisible, false)),
      tool('settings', 'settings', 'Настройки', 'O', () => this.toggleSettings()),
      tool('help', 'help', 'Справка', 'H', () => this.toggleHelp()),
      tool('more', 'more', 'Ещё', '…', () => this.toggleMore()),
    );
    this.toolBtns.info.setAttribute('aria-pressed', 'false');
    // touch layouts: the mini-map and the help move into «Ещё» (seven ≥ 44 px buttons fit a phone)
    this.toolBtns.minimap.classList.add('hv-tool-desk');
    this.toolBtns.help.classList.add('hv-tool-desk');
    this.toolBtns.more.classList.add('hv-tool-touch');
    this.toolBtns.bookmarks.classList.add('hv-tool-narrow');
    this.toolBtns.more.setAttribute('aria-label', 'Ещё: назад, обзор, рентген, сквозь стены, фонарик, физиология, мини-карта, ссылка, справка');

    for (const el of [
      this.touchPad.el, this.hud.el, this.toolbar, this.crosshair, this.hint, this.hintTouch, this.info.el, this.minimap.el,
      this.place.el, this.tourBar.el, this.quizBar.el, this.title.el, this.toasts.el, this.layer, this.fade.el,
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

    // the bars: Tab moves within a bar that has the focus (App binds Tab to the teleport menu)
    for (const bar of [this.tourBar.el, this.quizBar.el]) {
      bar.addEventListener('keydown', (e) => {
        if (e.key !== 'Tab') return;
        e.stopPropagation();
        trapTab(e, bar);
      });
    }
    this.info.el.addEventListener('keydown', (e) => {
      if (e.key !== 'Tab' || this.modal) return;
      e.stopPropagation();
      trapTab(e, this.info.el);
    });

    this.unsubscribe = state.on((key) => {
      switch (key) {
        case 'region': case 'aim':
          this.hud.renderRegion();
          this.renderAim();
          if (this.infoOpen) this.renderInfo();
          break;
        case 'quality': case 'xray': case 'collision': case 'autoScale': case 'headlamp': case 'layers': case 'narration':
        case 'stats': case 'physio': case 'physioSpeed':
          this.hud.renderModes();
          this.settings.sync();
          if (this.modal === 'more') this.morePanel.sync();
          break;
        case 'flying':
          // flying again: a structure pinned to the card (quiz review) gives way to «где я»
          if (this.state.flying && this.pinned) { this.pinned = null; if (this.infoOpen) this.renderInfo(); }
          this.refresh();
          break;
        default:
          // speed / effectiveScale / userScale change every frame — read in update() instead
          break;
      }
    });
    window.addEventListener('keydown', this.onKeyDown);
    allowSafeArea();
    this.refresh();
  }

  // ───────────────────────────── touch ─────────────────────────────

  /** Connect the touch controls (FlyControls.touch): the stick / buttons overlay and the input mode. */
  bindTouch(src: TouchSource): void {
    this.touchSrc = src;
    const k = Number(storage.get(LOOK_SPEED_KEY));
    if (k > 0.2 && k < 5) src.lookSpeed = k;
    this.touchPad.bind(src);
    src.onView = (v) => this.touchPad.render(v);
    src.onMode = (m) => this.setInputMode(m, src.touchOnly);
    this.setInputMode(src.mode, src.touchOnly);
  }

  /** Touch or mouse layout (see the file comment). */
  setInputMode(mode: InputMode, touchOnly = false): void {
    const touch = mode === 'touch';
    inputEnv.touch = touch;
    inputEnv.touchOnly = touchOnly;
    this.root.classList.toggle('hv-touch-only', touchOnly);
    // (no keyboard: the buttons are named without their keys)
    for (const b of Object.values(this.toolBtns)) {
      const { label, key } = b.dataset;
      if (!label || b === this.toolBtns.more) continue;
      b.setAttribute('aria-label', touchOnly ? label : `${label} (${key})`);
    }
    if (touch === this.touchMode && this.root.classList.contains('hv-touch') === touch) return;
    this.touchMode = touch;
    this.root.classList.toggle('hv-touch', touch);
    // (the tool rows that move into «Ещё» in touch mode)
    if (!touch && this.modal === 'more') this.closeModal();
    this.refresh();
  }

  /** «Ещё» (touch layouts): back, overview, quick toggles, link, help. */
  toggleMore(): void {
    if (this.modal === 'more') this.closeModal(); else this.openModal('more');
  }

  /**
   * The title screen over the live scene (App, before the first frame, unless a link or a tool opened a view):
   * it holds the camera until the player chooses something.
   */
  showTitle(host: TitleHost): void {
    const nLabels = this.anatomy.labels.filter((l, i) => i > 0 && !!l?.key).length, nPois = this.actions.getPois().length;
    this.title.setCount(`${formatCount(nLabels)} ${plural(nLabels, 'структура', 'структуры', 'структур')} · ${formatCount(nPois)} ${plural(nPois, 'точка', 'точки', 'точек')} телепорта`);
    this.title.begin(host);
  }

  /** The way back to the title is over: the menu comes in. */
  enterTitle(): void { this.title.enter(0); }

  private toMenu(): void {
    this.closeModal();
    this.actions.mainMenu();
  }

  /** Every frame, after whatever else moves the camera (App.frame). */
  frame(dt: number): void {
    this.title.frame(dt);
  }

  /** A teleport starts: the old place's title goes; the waiting screen gets the destination's name (null: not to be told). */
  departing(poi: Poi | null): void {
    this.place.drop();
    this.pendingPlace = null;
    this.fade.setPlace(poi && !this.quiz ? { ...(placeWords(poi.name, groupOf(poi)) ?? { kicker: '', name: poi.name }) } : null);
  }

  /**
   * Arrival by teleport: the place's name as a title, once `ready` says that the picture is no longer coarse;
   * as a toast where a bar or a panel has the word, and for points that are a view rather than a place.
   */
  arrived(poi: Poi, ready: () => boolean = () => true): void {
    if (this.tour || this.quiz || this.modal || this.infoOpen || !placeWords(poi.name, '')) { this.toast(poi.name); return; }
    this.pendingPlace = { poi, ready, since: performance.now() };
    // (the hollow around the point is not a second title)
    this.placeGate.arrive(performance.now() / 1000);
    this.announceArrival();
  }

  private announceArrival(): void {
    const w = this.pendingPlace;
    if (!w) return;
    const waited = performance.now() - w.since;
    if (!w.ready() && waited < PLACE_WAIT_MS) return;
    this.pendingPlace = null;
    if (waited >= PLACE_WAIT_MS || this.tour || this.quiz || this.modal || this.infoOpen) { this.toast(w.poi.name); return; }
    const r = describeRegion(this.state.region, false, null);
    const sys = this.state.region.where !== 'outside' ? r.label?.system : undefined;
    this.place.show(placeWords(w.poi.name, groupOf(w.poi) || systemName(sys))!, systemColor(sys));
    this.placeGate.arrive(performance.now() / 1000);
  }

  /** Entering another hollow of the body (a chamber, a vessel, a bronchus…): its name, large, for a moment. */
  private announcePlace(): void {
    const r = this.state.region;
    const quiet = this.modal !== null || this.tour !== null || this.quiz !== null || this.infoOpen || this.title.on || this.loading.visible
      || this.fade.dark || this.pendingPlace !== null;
    const name = r.where === 'lumen' ? r.label?.name?.trim() || null : null;
    const show = this.placeGate.step(performance.now() / 1000, name, quiet);
    if (!show) return;
    const sys = r.label?.system;
    this.place.show(placeWords(show, systemName(sys)) ?? { kicker: systemName(sys), name: show, sub: '' }, systemColor(sys));
  }

  /** Called ~10×/s with live info; also read `state` for region, scale, speed, toggles. */
  update(info: HudInfo): void {
    if (this.disposed) return;
    this.hud.update(info);
    const p = info.position;
    if (!p) return;
    this.announceArrival();
    this.announcePlace();
    // the first flight: the key hint fades
    if (!this.flown && this.state.flying && this.state.speed > this.state.effectiveScale * 0.08) {
      this.flown = true;
      if (this.touchMode) this.touchHintDone = true;
      this.refresh();
    }
    const far = isFarFromBody(distanceToBody(p), this.far);
    if (far !== this.far) {
      this.far = far;
      this.hud.setFar(far);
      this.renderAim();
      if (this.infoOpen) this.renderInfo();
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
    // (a «Что это?» question: the ring's colour would name the system)
    const on = !!w.aimed && !this.quizMask;
    this.crosshair.classList.toggle('is-aim', on);
    this.crosshair.style.setProperty('--hv-aim', on ? systemColor(w.label?.system) : '');
  }

  /**
   * 0 = transparent, 1 = black (teleport transitions). `progress` (0…1) is given while the screen
   * stays dark waiting for the destination to be built: after a moment it says what it waits for (wait.ts).
   */
  setFade(a: number, progress?: number): void { this.fade.set(a, progress); }

  toggleTeleport(): void {
    if (this.modal === 'teleport') this.closeModal(); else this.openModal('teleport');
  }

  toggleInfo(): void {
    this.infoOpen = !this.infoOpen;
    this.info.el.hidden = !this.infoOpen;
    this.root.classList.toggle('hv-info-open', this.infoOpen);
    if (this.infoOpen) this.renderInfo();
    else this.pinned = null;
    this.toolBtns.info.setAttribute('aria-pressed', String(this.infoOpen));
    // narration («Озвучка»): read the card that was just opened / stop reading
    if (this.infoOpen) {
      const shown = this.cardLabel();
      this.actions.cardShown(shown.label, shown.title);
    } else {
      this.actions.cardShown(null, '');
    }
  }

  /** What the card shows: a pinned structure, the tour stop, or «где я» / «в прицеле» (masked in a quiz). */
  private cardLabel(): { label: LabelDef | null; title: string } {
    if (this.pinned) return { label: this.pinned.label, title: this.pinned.label.name };
    if (this.tourLabel) return { label: this.tourLabel, title: this.tourLabel.name };
    if (this.quizMask) return { label: null, title: '' };
    const w = describeRegion(this.state.region, this.far, this.state.aim);
    return { label: w.label, title: w.title };
  }

  /** The card shows the structure of the tour stop on screen, otherwise «где я» / «в прицеле». */
  private renderInfo(): void {
    if (this.pinned) this.info.renderLabel(this.pinned.label, this.pinned.kicker);
    else if (this.tourLabel) this.info.renderLabel(this.tourLabel, this.tour ? `Экскурсия · остановка ${this.tour.stopNumber}` : 'Экскурсия');
    else if (this.quizMask) this.info.renderMasked();
    else this.info.render(this.state.region, this.far, this.state.aim);
  }

  /** Open the info card on a structure (quiz review) until it is closed or the user flies on. */
  showLabelCard(label: LabelDef, kicker: string): void {
    this.pinned = { label, kicker };
    if (!this.infoOpen) this.toggleInfo();
    else { this.renderInfo(); this.actions.cardShown(label, label.name); }
  }

  /** The label the HUD names now, exactly as on screen (quiz «Найди» judge). */
  hudLabel(): LabelDef | null {
    return describeRegion(this.state.region, this.far, this.state.aim).label;
  }

  // ───────────────────────────── quiz ─────────────────────────────

  toggleQuiz(): void {
    if (this.modal === 'quiz') this.closeModal(); else this.openModal('quiz');
  }

  /** Current quiz question (null: no round): the quiz bar. */
  setQuiz(v: QuizView | null): void {
    const was = this.quiz;
    this.quiz = v;
    if (v) { this.title.leave(); this.place.drop(); this.pendingPlace = null; }
    this.quizBar.render(v);
    this.root.classList.toggle('hv-quizzing', !!v);
    if (!!was !== !!v) this.refresh();
  }

  /** «Что это?»: the HUD and the card stop naming the structure in the crosshair. */
  setQuizMask(on: boolean): void {
    if (this.quizMask === on) return;
    this.quizMask = on;
    this.hud.setMask(on ? 'Квиз: что это?' : null);
    this.renderAim();
    if (this.infoOpen) this.renderInfo();
  }

  /** A round ended: the results in the quiz dialog. */
  showQuizResults(r: QuizResults): void {
    this.pendingResults = r;
    if (this.modal === 'quiz') { this.quizPanel.showResults(r); this.pendingResults = null; return; }
    this.openModal('quiz');
  }

  /** The quiz dialog re-reads counts / best results (survey done, a result saved). */
  refreshQuiz(): void {
    if (this.modal === 'quiz') this.quizPanel.refresh();
  }

  /** A quiz round is on screen (its bar). */
  get quizzing(): boolean { return this.quiz !== null; }

  /**
   * F6 / Shift+F6: move the keyboard focus to the next / previous part of the screen — the quiz bar,
   * the tour bar, the info card, the toolbar — and back to the scene. True when handled.
   */
  cycleFocus(back = false): boolean {
    if (this.modal) return false;
    const parts = [this.quizBar.el, this.tourBar.el, this.info.el, this.toolbar].filter((el) => !el.hidden && focusables(el).length > 0);
    if (!parts.length) return false;
    const a = document.activeElement as HTMLElement | null;
    const cur = parts.findIndex((el) => !!a && el.contains(a));
    // -1 (nothing focused) → first / last part; past the end → the scene
    const next = cur < 0 ? (back ? parts.length - 1 : 0) : cur + (back ? -1 : 1);
    if (next < 0 || next >= parts.length) {
      if (a && typeof a.blur === 'function') a.blur();
      this.toast('Фокус — на сцене');
      return true;
    }
    const el = parts[next];
    if (el === this.quizBar.el) { this.quizBar.focusFirst(); return true; }
    // the bar's first control, not its «✕» (Enter there would end the tour)
    const list = focusables(el);
    (list.find((x) => !x.classList.contains('hv-tb-close')) ?? list[0])?.focus({ preventScroll: true });
    return true;
  }

  toggleTours(): void {
    if (this.modal === 'tours') this.closeModal(); else this.openModal('tours');
  }

  /** Bookmarks panel; `link` shows a view link that could not be copied automatically. */
  toggleBookmarks(link?: string): void {
    if (this.modal === 'bookmarks' && !link) { this.closeModal(); return; }
    if (this.modal === 'bookmarks') { this.bookmarksPanel.showLink(link!); return; }
    this.pendingLink = link ?? null;
    this.openModal('bookmarks');
  }

  private pendingLink: string | null = null;

  /** Name for a new bookmark: what the HUD calls the current place. */
  defaultViewName(): string {
    if (this.quizMask) return 'Вид на тело';
    const w = describeRegion(this.state.region, this.far, this.state.aim);
    const t = w.title.trim();
    return t && t !== 'Вне тела' ? t : 'Вид на тело';
  }

  /** Copy a link (toast), or show it in the bookmarks panel when the clipboard is refused. */
  async copyLink(url: string): Promise<void> {
    if (await copyToClipboard(url)) this.toast('Ссылка на вид скопирована');
    else this.toggleBookmarks(url);
  }

  /** Running tour (null: none): tour bar, HUD line, stop card, mini-map route. */
  setTour(v: TourView | null, route?: () => Vec3[][]): void {
    const was = this.tour;
    this.tour = v;
    if (v) { this.title.leave(); this.place.drop(); this.pendingPlace = null; }
    this.tourBar.render(v);
    this.root.classList.toggle('hv-touring', !!v);
    this.hud.setTour(v ? (v.phase === 'done' ? 'Экскурсия завершена' : `Экскурсия · остановка ${v.stopNumber} из ${v.stopCount}`) : null);
    const id = v?.id ?? '';
    if (id !== this.tourRouteId) {
      this.tourRouteId = id;
      this.minimap.setRoute(v && route ? route() : null);
    }
    const label = v?.phase === 'stop' ? v.stop?.label ?? null : null;
    if (label !== this.tourLabel) {
      this.tourLabel = label;
      if (this.infoOpen) this.renderInfo();
    }
    if (!!was !== !!v) this.refresh();
  }

  /** A tour is running (its bar is on screen). */
  get touring(): boolean { return this.tour !== null; }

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
  /** Scan mode (scan mode): the mini-map shows the scanned body (built when the map is first shown). */
  setScanSpace(space: ScanSpace): void {
    this.minimap.setSpace(() => scanMapSpace(space));
  }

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
    this.tourBar.dispose();
    this.quizBar.dispose();
    this.minimap.dispose();
    this.loading.dispose();
    this.title.dispose();
    this.fade.dispose();
    this.place.dispose();
    for (const el of this.owned) el.remove();
    this.root.classList.remove('hv-front-on', 'hv-modal-on', 'hv-flying', 'hv-info-open', 'hv-touring', 'hv-quizzing', 'hv-touch', 'hv-touch-only');
    if (this.touchSrc) { this.touchSrc.onView = null; this.touchSrc.onMode = null; }
  }

  // ───────────────────────────── internals ─────────────────────────────

  private openModal(id: ModalId): void {
    if (this.modal === id) return;
    if (this.modal) this.dialogs[this.modal].classList.remove('is-open');
    this.modal = id;
    this.place.drop();
    // a dialog needs the mouse
    if (document.pointerLockElement) document.exitPointerLock();
    this.layer.classList.add('is-open');
    this.dialogs[id].classList.add('is-open');
    this.layer.dataset.modal = id;
    switch (id) {
      case 'teleport':
        // (touch: no focus in the search field — the on-screen keyboard would cover the list)
        this.teleportMenu.open(!this.touchMode);
        break;
      case 'more':
        this.morePanel.sync();
        requestAnimationFrame(() => this.morePanel.focusFirst());
        break;
      case 'settings':
        this.settings.open();
        requestAnimationFrame(() => this.settings.focusFirst());
        break;
      case 'tours':
        this.toursPanel.open();
        break;
      case 'quiz':
        this.quizPanel.open(this.pendingResults);
        this.pendingResults = null;
        break;
      case 'bookmarks':
        this.bookmarksPanel.open(this.pendingLink ?? undefined);
        this.pendingLink = null;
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
    if (this.modal === 'tours') this.toursPanel.close();
    if (this.modal === 'quiz') this.quizPanel.close();
    this.dialogs[this.modal].classList.remove('is-open');
    this.modal = null;
    this.layer.classList.remove('is-open');
    delete this.layer.dataset.modal;
    // never leave focus in a hidden input: App ignores hotkeys typed into inputs
    const a = document.activeElement as HTMLElement | null;
    if (a && this.layer.contains(a)) a.blur();
    this.refresh();
    // (over the title screen a dialog closes back to the menu)
    if (this.title.on) this.title.focus();
    else if (resume) this.actions.resume();
  }

  /** The loading screen begins to dissolve: the menu comes in over the scene behind it. */
  private onLoaded(): void {
    this.refresh();
    this.title.enter(1.5);
  }

  /** Visibility of the hint / crosshair / toolbar depending on flying, dialogs and loading. */
  private refresh(): void {
    const flying = this.state.flying;
    // the loading or the title screen has the stage: nothing of the flight's interface
    const front = this.loading.visible || this.title.onStage;
    this.root.classList.toggle('hv-front-on', front);
    this.root.classList.toggle('hv-modal-on', this.modal !== null);
    // during a tour / quiz round the bar says what to do
    const quiet = this.modal !== null || front || this.tour !== null || this.quiz !== null;
    this.hint.classList.toggle('is-off', quiet || this.touchMode || (flying && this.flown));
    this.hint.dataset.mode = flying ? 'fly' : 'pause';
    // touch flight needs no click: the gestures are explained until the first touch flight
    this.hintTouch.classList.toggle('is-off', quiet || !this.touchMode || this.touchHintDone);
    this.crosshair.classList.toggle('is-idle', !flying);
    this.crosshair.hidden = this.modal !== null || front;
    this.root.classList.toggle('hv-flying', flying);
    for (const id of ['teleport', 'tours', 'quiz', 'bookmarks', 'settings', 'help', 'more'] as const) {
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
      const a = document.activeElement as HTMLElement | null;
      if (!this.modal && a && [this.quizBar.el, this.tourBar.el, this.info.el, this.toolbar].some((el) => el.contains(a))) {
        // focus in a bar / the card / the toolbar (F6, Tab): back to the scene first
        e.preventDefault();
        a.blur();
        return;
      }
      if (this.modal) {
        e.preventDefault();
        this.closeModal();
      } else if (this.tour) {
        // Esc ends the guided tour (control goes back to the user)
        e.preventDefault();
        this.actions.stopTour();
      } else if (this.infoOpen && !document.pointerLockElement && !this.state.flying) {
        this.toggleInfo();
      }
      return;
    }
    if (e.code === 'KeyV' && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey && !isTyping(e)) {
      this.setMinimap(!this.minimap.isVisible);
    }
    if (e.key === 'F6' && !e.ctrlKey && !e.metaKey && !e.altKey) {
      if (this.cycleFocus(e.shiftKey)) e.preventDefault();
    }
  };
}

/**
 * Let the page extend under notches / rounded corners (`viewport-fit=cover`); the overlay keeps its
 * controls inside env(safe-area-inset-*) (styles.css).
 */
function allowSafeArea(): void {
  try {
    const m = document.querySelector<HTMLMetaElement>('meta[name="viewport"]');
    if (m && !/viewport-fit/.test(m.content)) m.content = `${m.content}, viewport-fit=cover`;
  } catch { /* no document head (tests) */ }
}
