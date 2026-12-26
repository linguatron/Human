/**
 * Application wiring: builds the anatomy, creates subsystems, runs the frame loop and maps
 * global keyboard shortcuts. Movement keys / mouse look / wheel are handled by FlyControls.
 */
import * as THREE from 'three';
import { MODULES } from '../anatomy/modules';
import { buildAnatomy, type Anatomy, type ScanSpace } from '../anatomy/registry';
import { AnatomyRuntime } from '../anatomy/runtime';
import type { LayerId, Poi } from '../anatomy/types';
import { LAYERS, UNLISTED, layerShown } from '../anatomy/types';
import { AppState, QUALITY, type QualityId, type Region } from './state';
import { Probe, type ProbeAnswer, type ProbeQuery } from './probe';
import { AimSelector, sameAim } from '../ui/aim';
import { createRenderer, getActiveOutput, pixelRatioFor } from '../render/renderer';
import { TissueMaterials } from '../render/materials';
import { Lighting } from '../render/lighting';
import type { V3 } from '../sdf/types';
import { openAheadMarch } from '../render/openAhead';
import { Motes } from '../render/motes';
import { FACE_BOX, LIMB_BOXES, LodManager } from '../meshing/LodManager';
import { FlyControls, type Pose } from '../controls/FlyControls';
import { HOLD_READY } from '../controls/Teleporter';
import { MicroSystem } from '../micro/MicroSystem';
import { UI, type UIActions } from '../ui/UI';
import { assignHotkeys, BUILTIN_POIS } from '../data/pois';
import { LAYER_NAMES } from '../ui/format';
import { loadingScreen } from '../ui/loading';
import { fitOverview, frontView } from '../ui/frontCamera';
import { isTyping } from '../ui/dom';
import { TourSession } from '../tours/session';
import { Narration } from '../tours/narration';
import { QuizSession, MODE_NAMES } from '../quiz/session';
import { physio, physioBound } from '../physio';
import { setRestMap } from '../physio/field';
import { getRestMap } from '../sdf/restMap';
import { EYE_LOOK_UNIFORMS } from '../render/eyeLook';
import { ScanSkin, scanSkinRequested, scanSkinTier, scanSkinUrl, type SkinStatus } from '../render/skin/scanSkin';
import type { ViewSpace } from '../tours/session';
import { gridLipsReady } from '../sdf/gridLoad';
import { loadScanSpace, mapAppToScan, SCAN_SKIN_RELIEF, SCAN_UNDERLAY_DEPTH, scanBox, scanViewSpace, scanWindows } from './scanSpace';
import { TOURS } from '../data/tours';
import { evalD } from '../sdf/evalScalar';

/** «Где я» / «в прицеле» probe period (s) and main-thread slice while the probe worker starts (ms). */
const PROBE_PERIOD = 0.15;
/** The quiz surveys the body in the background once the scene has stood complete this long (s): opening it then costs no wait. */
const QUIZ_AHEAD = 3;
/**
 * The living motion stops by itself where frames come slower than `fps` for `hold` s with the scene complete (unless the
 * player chose it). It comes back, for good, when they are not `gain` times faster `wait` s later: it was not the cause
 * (a browser saving power draws 30 frames per second whatever the load).
 */
const PHYSIO_GUARD = { fps: 32, hold: 5, wait: 3, gain: 1.2 } as const;
const PROBE_SLICE_MS = 0.35;
/** A teleport waits this long at most for a view that is still coarse (s); before the first surfaces of the session are built, longer. */
const HOLD_COARSE = 10;
const HOLD_FIRST = 45;

export class App {
  readonly state = new AppState();
  readonly scene = new THREE.Scene();
  readonly camera = new THREE.PerspectiveCamera(70, 1, 0.001, 50);
  anatomy!: Anatomy;
  runtime!: AnatomyRuntime;
  renderer!: THREE.WebGLRenderer;
  materials!: TissueMaterials;
  lighting!: Lighting;
  motes!: Motes;
  lod!: LodManager;
  controls!: FlyControls;
  micro!: MicroSystem;
  ui!: UI;
  /** Guided tours, bookmarks and view links (src/tours). */
  tours!: TourSession;
  /** Quizzes (src/quiz). */
  quiz!: QuizSession;
  /** «Озвучка» of the structure card and the teleport points (src/tours/narration.ts). */
  narration!: Narration;
  /** Physiology animation: heartbeat, breathing, peristalsis, blood flow (src/physio). */
  readonly physio = physio;
  /** The textured scan skin (the default scan body; ?skin=procedural turns it off, render/skin/scanSkin.ts); null: the procedural skin only. */
  skin: ScanSkin | null = null;
  pois: Poi[] = [];
  /** Links and bookmarks: their conversion from the shared atlas space (TourSession; scan mode only). */
  viewSpace: ViewSpace | null = null;

  /** Loading state of the scan skin ('off' without the flag). */
  get skinStatus(): SkinStatus {
    return this.skin?.status ?? 'off';
  }

  /**
   * False while the scan skin (scan mode) is loading or failed to load: tools that capture images
   * (tools/views, tools/video/plate.js) wait for it. The app itself never waits (the first frames show
   * the procedural skin).
   */
  get skinReady(): boolean {
    return !this.skin || this.skin.status === 'ready';
  }

  private readonly timer = new THREE.Timer();
  private fpsAcc = 0;
  private fpsFrames = 0;
  private fps = 60;
  /** Seconds of slow frames with the living motion on, and the guard switching it off (PHYSIO_GUARD). */
  private slowFor = 0;
  private guarding = false;
  /** The guard's trial without the motion: seconds left (0: none) and the frame rate before it; done once per session. */
  private trial = { left: 0, fps: 0, done: false };
  /** Seconds of a complete scene left before the quiz prepares its questions ahead (0: only when it is opened). */
  private quizAhead = 0;
  private hudTimer = 0;
  private regionTimer = 0;
  /** The look ahead for the lamp in progress, and where it started. */
  private ahead: { march: Generator<void, void>; from: V3 } | null = null;
  private readonly freeRest = (x: number, y: number, z: number): number => this.runtime.freeRest(x, y, z);
  probe!: Probe;
  private readonly aimSel = new AimSelector();
  private time = 0;
  private readonly fwd = new THREE.Vector3();

  constructor(private readonly container: HTMLElement) {}

  async start(): Promise<void> {
    this.state.load();
    const canvas = document.createElement('canvas');
    canvas.id = 'scene';
    this.container.appendChild(canvas);
    const uiRoot = document.createElement('div');
    uiRoot.id = 'ui';
    this.container.appendChild(uiRoot);

    // the scan space (the default scan body; ?skin=procedural turns it off): the scanned hull and the rest map load before the anatomy is
    // built in S (the built-in POIs, the tours' points and the physiology field are mapped to S with it)
    let builtins: Poi[] = BUILTIN_POIS;
    let scan: ScanSpace | null = null;
    if (scanSkinRequested(location.search)) {
      loadingScreen().set(0.08, 'Загрузка тела…', 0.45);
      try {
        scan = await loadScanSpace(import.meta.env.BASE_URL);
        builtins = mapAppToScan(scan, BUILTIN_POIS, TOURS);
        // the physiology field (defined in P) is queried and drawn through the rest map (physio/restTable.ts)
        setRestMap(getRestMap(scan.map));
      } catch (e) {
        console.error('[scan] the scan space is unavailable, the procedural atlas is used:', e);
        scan = null;
      }
    }
    loadingScreen().set(0.45, 'Сборка анатомии…', 0.6);
    // (the anatomy builds in one go on this thread: let the line above be painted first)
    await new Promise((r) => setTimeout(r, 0));
    const t0 = performance.now();
    this.anatomy = buildAnatomy(MODULES, { scan });
    for (const w of this.anatomy.warnings) console.warn('[anatomy]', w);
    console.info(`[anatomy] built in ${(performance.now() - t0).toFixed(0)} ms${scan ? ' (scan space)' : ''}`,
      Object.fromEntries(LAYERS.map((l) => [l, this.anatomy.layers[l].leaves])));
    this.pois = assignHotkeys([...builtins, ...this.anatomy.pois]);

    this.runtime = new AnatomyRuntime(this.anatomy, this.state);
    this.probe = new Probe(this.runtime, (a, q) => this.onProbe(a, q));
    this.renderer = createRenderer(canvas, this.state);
    this.materials = new TissueMaterials(this.anatomy);
    this.lighting = new Lighting(this.scene);
    this.motes = new Motes(this.scene);
    this.scene.add(this.camera);
    // the textured scan skin (dev flag): loads in the background, never fails the start
    if (scan) {
      this.skin = new ScanSkin(this.materials);
      this.scene.add(this.skin.group);
      void this.skin.load(scanSkinUrl(location.search, import.meta.env.BASE_URL), this.camera, scanSkinTier(location.search));
    }
    // the hull grid's local Lipschitz map (computed by its decoder worker while the anatomy was built) goes to
    // the mesher workers with the grid (sdf/gridLoad.ts): wait for it before they start
    if (scan) await gridLipsReady();
    this.lod = new LodManager({ scene: this.scene, anatomy: this.anatomy, materials: this.materials, quality: this.state.quality });
    this.lod.limbBoxes = scan ? LIMB_BOXES.map((b) => scanBox(scan, b)) : LIMB_BOXES;
    if (scan) {
      this.lod.skinWindows = scanWindows(scan);
      this.lod.faceBox = scanBox(scan, FACE_BOX);
      this.viewSpace = scanViewSpace(scan);
      this.materials.setSkinRelief(SCAN_SKIN_RELIEF.furrows, SCAN_SKIN_RELIEF.pores);
    }
    // teleport destinations: their cavity views and panoramas are precomputed while the occlusion worker idles
    this.lod.warm(this.pois);
    this.controls = new FlyControls(this.camera, canvas, this.runtime, this.state);
    this.micro = new MicroSystem(this.scene, this.runtime, this.state);
    // physiology animation: collision / auto-scale follow the moving walls, micro structures move along
    this.runtime.deform = physio;
    this.micro.physio = physio;
    physio.setEnabled(this.state.physio);
    physio.setSpeed(this.state.physioSpeed);
    this.tours = new TourSession(this);
    this.narration = new Narration(this.tours.player.narrator, {
      enabled: () => this.state.narration,
      touring: () => this.tours.player.active,
    });
    this.quiz = new QuizSession({
      state: this.state,
      anatomy: this.anatomy,
      pois: this.pois,
      hudLabel: () => this.ui.hudLabel(),
      teleportQuiet: (p) => this.teleport({ id: 'quiz', name: '', group: 'outside', ...p }, true),
      teleporting: () => this.controls.teleporter.busy,
      position: () => { const c = this.camera.position; return [c.x, c.y, c.z]; },
      unlock: () => this.controls.unlock(),
      interruptTour: () => this.tours.interrupt(),
      toast: (m) => this.ui.toast(m),
      onChange: (v) => { this.ui.setQuiz(v); this.ui.setQuizMask(this.quiz.hudMasked); },
      onResults: (r) => { this.ui.setQuizMask(false); this.ui.showQuizResults(r); },
    });
    this.ui = new UI(uiRoot, this.state, this.anatomy, this.actions());
    if (scan) this.ui.setScanSpace(scan);
    // touch: the stick / buttons overlay and the touch ↔ mouse layout follow the controls
    this.ui.bindTouch(this.controls.touch);
    // teleport arrival: the LOD meshes the destination from the start of the fade-out, and the view
    // fades in once it is complete there (at most Teleporter.holdMax / holdCoarse later)
    this.controls.teleporter.arrival = {
      begin: (p) => this.lod.prefetch(p.pos, p.look, p.scale),
      jumped: () => this.lighting.viewJumped(),
      progress: () => this.arrivalProgress(),
    };

    for (const l of LAYERS) this.lod.setLayerVisible(l, layerShown(this.state, l));
    this.materials.setXray(this.state.xray);
    this.state.on((key) => this.onStateChange(key));

    const start = this.pois.find((p) => p.id === 'overview') ?? builtins[0];
    this.controls.setPose({ pos: start.pos, look: start.look, scale: start.scale });
    // the session starts at the overview with its recommended view (all layers, no x-ray), not with
    // whatever layer set the previous session ended in
    if (start.layers) for (const [l, on] of Object.entries(start.layers)) this.state.setLayer(l as LayerId, !!on);
    this.state.set('xray', start.xray ?? false);
    // a link to a view (#v=…) opens that view instead; otherwise the title screen has the camera first (not
    // for the dev tools' scripts, which drive the scene themselves)
    const linked = this.tours.applyInitialView();
    const scripted = new URLSearchParams(location.search).has('devtool');
    const title = !linked && !scripted;
    if (!scripted && (navigator.hardwareConcurrency || 4) >= 6) this.quizAhead = QUIZ_AHEAD;

    window.addEventListener('resize', () => this.resize());
    this.resize();
    if (title) this.showTitle();
    canvas.addEventListener('click', () => { if (!this.ui.modalOpen) this.controls.lock(); });
    document.addEventListener('pointerlockchange', () => this.state.set('flying', this.controls.locked));
    window.addEventListener('keydown', (e) => this.onKey(e));

    this.ui.setLoading(0.6, title ? 'Подготовка сцены…' : 'Построение поверхностей…');
    // «где я» / «в прицеле» are answered by their own worker (one structured clone of the trees, ≈ 15 ms
    // of main-thread time behind the loading screen; ready ≈ 30 ms later). Until then, and without
    // workers, the probe runs on the main thread in time slices.
    this.probe.startWorker();
    // (the quiz's survey gets its copy here too, not in flight)
    if (this.quizAhead > 0) this.quiz.load();
    this.timer.connect(document);
    this.renderer.setAnimationLoop((t) => this.frame(t));
    // the title shows the body from outside, where the scanned skin covers all of it: it needs the skin (never the
    // stand-in drawn until the scan has loaded), not the surfaces inside, which go on being built behind it.
    // Without the scan, or with a very slow one: as for any other view, the first complete set of surfaces
    const surfaces = this.lod.ready;
    const mouth = this.lod.skinWindows?.[4]; // (scanWindows: the box around the middle of the lips)
    if (mouth) this.skin?.plugMouth([(mouth[0] + mouth[3]) / 2, (mouth[1] + mouth[4]) / 2, (mouth[2] + mouth[5]) / 2], surfaces);
    const shown = title && this.skin
      ? Promise.race([this.skin.ready.then((ok) => (ok ? undefined : surfaces)), surfaces.then(() => new Promise((r) => setTimeout(r, 20000)))])
      : surfaces;
    void shown.then(() => this.ui.setLoading(1));
    if (!scripted) {
      // a place chosen while its surfaces are still coarse: the arrival waits behind «Строим поверхности…»
      const tp = this.controls.teleporter;
      tp.holdCoarse = HOLD_FIRST;
      void surfaces.then(() => {
        // (a wait that began before the first surfaces gets its share from here on)
        const own = tp.busy ? tp.lastHold : 0;
        tp.holdCoarse = own + HOLD_COARSE;
        if (own) setTimeout(() => { tp.holdCoarse = HOLD_COARSE; }, HOLD_COARSE * 1000);
      });
    }
  }

  /** The «Обзор» point: where the flight begins. */
  private get overview(): Poi { return fitOverview(this.pois.find((p) => p.id === 'overview') ?? BUILTIN_POIS[0], this.camera.aspect); }

  private showTitle(): void {
    this.ui.showTitle({ camera: this.camera, controls: this.controls, overview: this.overview });
  }

  /** «Главное меню»: through black to the title screen; whatever runs ends. */
  private toTitle(): void {
    this.tours.interrupt();
    this.dropQuiz();
    this.controls.unlock();
    void this.teleport({ ...this.overview, ...frontView(this.camera.aspect) }, true, () => this.showTitle())
      .then((own) => { if (own) this.ui.enterTitle(); });
  }

  /** Back to the place before the last teleport. */
  private back(): void {
    this.tours.interrupt();
    if (!this.controls.canGoBack) return;
    this.ui.departing(null);
    void this.controls.back((a, p) => this.ui.setFade(a, p));
  }

  /** How complete the view at the camera is, 0…1. */
  private arrivalProgress(): number {
    const p = this.lod.arrivalProgress(this.camera.position);
    // under the opaque scanned skin only its openings show what is still coarse (shaderUtil.ts SKIN_PULL keeps the
    // rest behind it): nothing to wait for down to a view of a hand or a face, and closer by not for the first
    // surfaces of the whole body
    const covered = !!this.skin?.drawn && !this.state.xray && this.materials.xray < 0.01;
    const enough = covered && (this.state.effectiveScale >= 0.012 || this.controls.teleporter.lastHold > HOLD_COARSE);
    return enough ? Math.max(p, HOLD_READY) : p;
  }

  private actions(): UIActions {
    return {
      getPois: () => this.pois,
      teleport: (poi) => { this.tours.interrupt(); void this.teleport(poi); },
      back: () => this.back(),
      canGoBack: () => this.controls.canGoBack,
      mainMenu: () => this.toTitle(),
      setQuality: (id) => this.setQuality(id),
      setLayer: (layer, on) => this.state.setLayer(layer, on),
      setXray: (on) => this.state.set('xray', on),
      setCollision: (on) => this.state.set('collision', on),
      setAutoScale: (on) => this.state.set('autoScale', on),
      setHeadlamp: (on) => this.state.set('headlamp', on),
      setNarration: (on) => this.tours.actions().setTourVoice(on),
      narrationAvailable: () => this.tours.player.narrator.available,
      resume: () => this.controls.lock(),
      ...this.tours.actions(),
      // a guided tour and a quiz round exclude each other
      startTour: (id) => { this.dropQuiz(); this.tours.actions().startTour(id); },
      ...this.quizActions(),
      cardShown: (label) => this.narration.card(label),
    };
  }

  /** The quiz part of the UI actions. */
  private quizActions(): Pick<UIActions, 'quizTopics' | 'quizPreparing' | 'quizPrepare' | 'quizRoundSize' | 'startQuiz' |
    'quizRunning' | 'quizChoose' | 'quizHint' | 'quizShow' | 'quizSkip' | 'quizNext' | 'quizReturn' | 'quizStop' | 'quizGo'> {
    const q = this.quiz;
    return {
      quizTopics: () => q.topics(),
      quizPreparing: () => q.surveyState === 'running',
      // the bank is surveyed in a worker; then the topic counts fill in, one topic per task
      quizPrepare: (cb) => q.prepare(() => { cb(); this.ui.refreshQuiz(); q.warm(() => this.ui.refreshQuiz()); }),
      quizRoundSize: (t, m) => q.roundSize(t, m),
      startQuiz: (t, m) => { if (!q.start(t, m)) this.ui.toast('Для этой темы пока нет вопросов'); },
      quizRunning: () => {
        const v = q.view();
        return v ? `вопрос ${v.index + 1} из ${v.count} · ${v.topic.name} · ${MODE_NAMES[v.mode]}` : null;
      },
      quizChoose: (i) => q.choose(i),
      quizHint: () => q.hint(),
      quizShow: () => q.show(),
      quizSkip: () => q.skip(),
      quizNext: () => q.next(),
      quizReturn: () => q.returnToView(),
      quizStop: () => q.stop(),
      // review after a round: fly to the structure (its name as the toast, its description read aloud)
      quizGo: (v) => {
        this.tours.interrupt();
        const l = this.anatomy.labels.find((x) => x?.key === v.key);
        this.teleport({
          id: 'quiz-review', name: l?.name ?? 'Квиз: повторение', desc: l?.desc, group: 'outside',
          pos: v.pos, look: v.look, scale: v.scale, layers: v.layers, xray: v.xray,
        });
      },
    };
  }

  /** A tour starts while a quiz round runs: the round is dropped. */
  private dropQuiz(): void {
    if (!this.quiz.active) return;
    this.quiz.abandon();
    this.ui.setQuizMask(false);
    this.ui.toast('Квиз прерван');
  }

  /**
   * Fade-teleport to a point. `quiet`: no place title and no narration (quiz views — the name would give the
   * answer away). `jumped`: runs in the dark, right after the jump. Resolves with false when another teleport
   * took its place: only the last one of a quick row is announced.
   */
  teleport(poi: Poi, quiet = false, jumped?: () => void): Promise<boolean> {
    if (poi.id === 'overview' && !quiet) poi = fitOverview(poi, this.camera.aspect); // (quiet: the title's own pose)
    // the point's layers / x-ray travel with the pose: FlyControls.setPose applies them at the jump (full
    // black, nothing pops in visibly) before it places the observer — they are the collision field the
    // observer is sized in (a tour leg that starts after a view hiding the skin and the bones)
    const onJump = () => {
      // a cut: the TAA history of the old view must not bleed into the new one
      getActiveOutput()?.resetHistory();
      jumped?.();
    };
    // «Озвучка»: a new teleport silences the last description; the new one is read on arrival
    this.narration.stop();
    this.ui.departing(quiet ? null : poi);
    const pose: Pose = { pos: poi.pos, look: poi.look, scale: poi.scale, layers: poi.layers, xray: poi.xray };
    const trip = this.controls.teleport(pose, (a, p) => this.ui.setFade(a, p), onJump);
    void trip.then((own) => {
      if (!own || quiet) return;
      this.ui.arrived(poi, () => this.arrivalProgress() >= HOLD_READY);
      if (poi.id !== 'tour') this.narration.poi(poi);
    });
    return trip;
  }

  /** A probe answer: region («где я») and the structure under the crosshair («в прицеле»). */
  private onProbe(a: ProbeAnswer, q: ProbeQuery): void {
    const s = this.state;
    const labels = this.anatomy.labels;
    const lab = (lid: number) => (lid > 0 ? labels[lid] ?? null : null);
    const r: Region = { ...a.region, label: lab(a.region.lid) };
    const regionChanged = r.lid !== s.region.lid || r.where !== s.region.where || r.layer !== s.region.layer;
    if (regionChanged) s.region = r;
    else s.region.dist = r.dist;
    const hit = a.aim ? { ...a.aim, label: lab(a.aim.lid) } : null;
    const aim = this.aimSel.update(r, hit, q.scale);
    const aimChanged = !sameAim(aim, s.aim);
    // one coherent update: the region event re-renders with the new aim already in place
    if (aimChanged) s.aim = aim;
    if (regionChanged) s.set('region', s.region);
    else if (aimChanged) s.set('aim', aim);
  }

  setQuality(id: QualityId): void {
    const q = QUALITY.find((x) => x.id === id);
    if (!q) return;
    this.state.set('quality', q);
  }

  /** Layer visibility to the meshing: as the state draws it, the X-ray counted while it is still fading out. */
  private applyLayers(): void {
    const s = this.state, v = { layers: s.layers, xray: s.xray || this.lod.xrayHold };
    for (const l of LAYERS) this.lod.setLayerVisible(l, layerShown(v, l));
  }

  private onStateChange(key: string): void {
    const s = this.state;
    switch (key) {
      case 'quality':
        this.lod.setQuality(s.quality);
        this.renderer.setPixelRatio(pixelRatioFor(s));
        this.ui.toast(`Детализация: ${s.quality.name}`);
        break;
      case 'layers':
        this.applyLayers();
        break;
      case 'xray':
        // (X-ray hides the muscles: types.ts XRAY_HIDES.) Switched off, the body fades back first: the meshing
        // keeps drawing as in X-ray (no occlusion culling, the muscles hidden) until it is opaque — see loop()
        this.materials.setXray(s.xray);
        this.lod.xrayHold = !s.xray;
        this.applyLayers();
        break;
    }
    if (key === 'narration' && !s.narration) this.narration.stop();
    if (key === 'physio') { physio.setEnabled(s.physio); if (!s.physio) s.physioInfo = null; if (!this.guarding) s.physioChosen = true; }
    if (key === 'physioSpeed') physio.setSpeed(s.physioSpeed);
    if (['quality', 'layers', 'xray', 'collision', 'autoScale', 'headlamp', 'narration', 'stats', 'physio', 'physioSpeed'].includes(key)) s.save();
  }

  /** PHYSIO_GUARD, 10 times a second; `calm`: the scene is complete and the window in front. */
  private guardMotion(calm: boolean): void {
    const s = this.state, G = PHYSIO_GUARD, t = this.trial;
    const set = (on: boolean) => { this.guarding = true; s.set('physio', on); this.guarding = false; };
    if (t.left > 0) {
      if (s.physioChosen) t.left = 0;
      else if (calm && (t.left -= 0.1) <= 0) {
        if (this.fps < t.fps * G.gain) set(true);
        else this.ui.toast('Физиология выключена: так плавнее (J — включить)');
      }
      return;
    }
    this.slowFor = calm && physio.active && !t.done && !s.physioChosen && this.fps > 0 && this.fps < G.fps ? this.slowFor + 0.1 : 0;
    if (this.slowFor <= G.hold) return;
    this.slowFor = 0;
    this.trial = { left: G.wait, fps: this.fps, done: true };
    set(false);
  }

  private onKey(e: KeyboardEvent): void {
    if (isTyping(e) || e.metaKey || e.altKey) return;
    // held keys auto-repeat: toggles would flicker, +/− would rebuild the LOD on every repeat
    if (e.repeat) { if (/^(Tab|F1|Backspace)$/.test(e.code)) e.preventDefault(); return; }
    // Ctrl is sprint while flying; otherwise Ctrl+letter shortcuts belong to the browser
    if (e.ctrlKey) { if (!this.controls.locked) return; e.preventDefault(); }
    const s = this.state;
    const qi = QUALITY.indexOf(s.quality);
    if (this.ui.modalOpen && /^(Digit[1-9]|KeyR|Backspace)$/.test(e.code)) return;
    // a quiz question: 1–4 answer, → goes on (before the teleport hotkeys and the tour keys)
    if (!this.ui.modalOpen && !e.shiftKey && this.quiz.key(e.code)) { e.preventDefault(); return; }
    switch (e.code) {
      case 'KeyT': case 'Tab': e.preventDefault(); this.controls.unlock(); this.ui.toggleTeleport(); return;
      case 'KeyI': this.ui.toggleInfo(); return;
      case 'KeyH': case 'F1': e.preventDefault(); this.controls.unlock(); this.ui.toggleHelp(); return;
      case 'KeyO': this.controls.unlock(); this.ui.toggleSettings(); return;
      case 'KeyX': s.set('xray', !s.xray); this.ui.toast(s.xray ? 'Рентген: вкл' : 'Рентген: выкл'); return;
      case 'KeyN': s.set('collision', !s.collision); this.ui.toast(s.collision ? 'Столкновения: вкл' : 'Сквозь стены'); return;
      case 'KeyF': s.set('headlamp', !s.headlamp); this.ui.toast(s.headlamp ? 'Фонарик: вкл' : 'Фонарик: выкл'); return;
      case 'KeyM': s.set('autoScale', !s.autoScale); this.ui.toast(s.autoScale ? 'Автомасштаб: вкл' : 'Автомасштаб: выкл'); return;
      // physiology animation (src/physio); Shift+J: playback speed ×1 → ×0,5 → ×0,25
      case 'KeyJ':
        if (e.shiftKey) {
          const sp = s.physioSpeed >= 1 ? 0.5 : s.physioSpeed >= 0.5 ? 0.25 : 1;
          s.set('physioSpeed', sp);
          this.ui.toast(`Физиология: скорость ×${String(sp).replace('.', ',')}`);
        } else {
          s.set('physio', !s.physio);
          this.ui.toast(s.physio ? 'Физиология: сердце бьётся, лёгкие дышат' : 'Физиология: выкл');
        }
        return;
      case 'KeyR': { const o = this.pois.find((p) => p.id === 'overview'); if (o) { this.tours.interrupt(); this.teleport(o); } return; }
      case 'Backspace': e.preventDefault(); this.back(); return;
      // guided tours, bookmarks, view links (src/tours/session.ts)
      case 'KeyG': this.controls.unlock(); this.ui.toggleTours(); return;
      // quizzes (src/quiz/session.ts)
      case 'KeyK': this.controls.unlock(); this.ui.toggleQuiz(); return;
      case 'KeyB': this.controls.unlock(); this.ui.toggleBookmarks(); return;
      case 'KeyL': this.tours.copyLink(); return;
      case 'KeyP': case 'ArrowRight': case 'BracketLeft': case 'BracketRight': if (this.tours.tourKey(e.code)) e.preventDefault(); return;
      case 'Equal': case 'NumpadAdd': if (qi < QUALITY.length - 1) this.setQuality(QUALITY[qi + 1].id); return;
      case 'Minus': case 'NumpadSubtract': if (qi > 0) this.setQuality(QUALITY[qi - 1].id); return;
    }
    const m = e.code.match(/^Digit([1-9])$/);
    if (m) {
      const n = Number(m[1]);
      if (e.shiftKey) {
        const layer = LAYERS[n - 1];
        if (layer && !UNLISTED.includes(layer)) { s.setLayer(layer, !s.layers[layer]); this.ui.toast(`Слой «${LAYER_NAMES[layer]}»: ${s.layers[layer] ? 'вкл' : 'выкл'}`); }
        return;
      }
      const poi = this.pois.find((p) => p.hotkey === n);
      if (poi) { this.tours.interrupt(); this.teleport(poi); }
    }
  }

  private resize(): void {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    if (!(w > 0 && h > 0)) return; // collapsed container: keep the last valid projection
    this.renderer.setPixelRatio(pixelRatioFor(this.state)); // DPR changes when moving between monitors
    this.renderer.setSize(w, h, false);
    // CSS-pixel viewport height: LodManager uses it for its screen-space error metric
    this.camera.userData.viewportHeight = h;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  /**
   * The video recorder draws a second image during a handover of the scan skin (ScanSkin.dissolve, SKIN_FADE):
   * true switches the frame's anti-aliasing from TAA to FXAA while it does (renderSkinState).
   */
  skinDissolveRender = false;

  /** The scan skin drawn or not, with the body chunks as its underlay or in full (per frame and for renderSkinState). */
  private applySkinState(drawn: boolean): void {
    const s = this.state;
    if (this.skin) this.skin.group.visible = drawn;
    // under the opaque skin the body chunks of the openings stay as its underlay: the walls beyond the scan's
    // collars (LodManager.skinWindows, TissueMaterials.setBodyUnderlay); in X-ray the skin alone
    const under = drawn && !s.xray && this.materials.xray === 0;
    this.materials.setBodyDrawn(!drawn || under);
    this.materials.setBodyUnderlay(under ? SCAN_UNDERLAY_DEPTH : 0);
    // the eyes seen through the scan's lid fissures: shaded from their analytic shape while the skin covers
    // the body (render/eyeLook.ts), fading with the X-ray as the skin does
    EYE_LOOK_UNIFORMS.uTsEyeLook.value.x = drawn ? 1 - this.materials.xray : 0;
  }

  /**
   * Video recorder (tools/video/plate.js): draw the current frame again with the scan skin drawn or not — the state
   * before its last handover (ScanSkin.dissolve) — into the canvas, then restore the frame's state. The recorder
   * blends this image over the frame's own (a dissolve instead of a cut at an opening).
   */
  renderSkinState(drawn: boolean): void {
    const sk = this.skin;
    if (!sk) return;
    this.applySkinState(drawn);
    sk.syncOrder();
    this.renderer.render(this.scene, this.camera);
    this.applySkinState(sk.drawn);
  }

  private frame(timestamp?: number): void {
    this.timer.update(timestamp);
    const dt = Math.max(0, Math.min(this.timer.getDelta(), 0.1));
    this.time += dt;
    const s = this.state;

    // a dialog is open but the drag-look fallback still "flies": stop it
    if (this.ui.modalOpen && this.controls.locked) this.controls.unlock();
    // physiology animation: advance the cycles first (collision then sees this frame's walls)
    physio.update(dt);
    this.controls.update(dt);
    this.tours.update(dt);
    this.quiz.update(dt);
    // the title screen: last, so that it sees who else has placed the camera
    this.ui.frame(dt);
    // «Озвучка» stops when the user flies on (a movement key while flying, the touch stick / buttons)
    if (this.narration.reading && !this.controls.pilot && this.controls.steering) this.narration.stop();
    const p = this.camera.position;
    // the observer's rest point: the queries of the rest anatomy (probe, insideness) and the shader's
    // reference frame follow what is drawn while the physiology animation moves it
    physio.setCamera(p.x, p.y, p.z);
    const rp = physio.restCam;

    // «где я» + «в прицеле» (throttled; answered by the probe worker, or in main-thread time slices
    // of ≤ PROBE_SLICE_MS until it is ready)
    this.regionTimer -= dt;
    if (this.regionTimer <= 0 && !this.probe.busy) {
      this.regionTimer = PROBE_PERIOD;
      const f = this.camera.getWorldDirection(this.fwd);
      this.probe.request({
        p: [rp[0], rp[1], rp[2]], dir: [f.x, f.y, f.z], scale: s.effectiveScale, layers: s.layers, xray: s.xray,
      });
    }
    this.probe.pump(PROBE_SLICE_MS);
    // nearest-wall distance for exposure etc. (the flight model already measured it this frame)
    {
      const f = this.controls.model.lastFree;
      s.wallDist = Number.isFinite(f) ? Math.max(0, Math.min(f, 10)) : 10;
    }
    // a larger cavity behind a narrowing ahead: the lamp reaches into it before the camera does (≤ 41
    // clearance queries of ≈ 0.1 ms, 6 a frame, only where the lamp lights the view)
    if (s.insideness < 0.5 || !s.headlamp) { s.openAhead.ratio = 1; this.ahead = null; }
    else {
      const a = this.ahead;
      // (a jump: what lay ahead of the old place says nothing here)
      if (a && Math.hypot(rp[0] - a.from[0], rp[1] - a.from[1], rp[2] - a.from[2]) > 2 * s.effectiveScale) this.ahead = null;
      if (!this.ahead) {
        const f = this.camera.getWorldDirection(this.fwd), from: V3 = [rp[0], rp[1], rp[2]];
        this.ahead = { march: openAheadMarch(this.freeRest, from, [f.x, f.y, f.z], s.effectiveScale, s.openAhead), from };
      }
      for (let i = 0; i < 6 && this.ahead; i++) if (this.ahead.march.next().done) this.ahead = null;
    }
    // insideness every frame (one hull evaluation) so the outside/endoscope crossfade is crisp
    const hd = this.runtime.hullD(rp[0], rp[1], rp[2]);
    {
      const inside = THREE.MathUtils.clamp(-hd / Math.max(s.effectiveScale * 2, 0.002) + 0.5, 0, 1);
      s.insideness = THREE.MathUtils.lerp(s.insideness, inside, 1 - Math.exp(-dt * 12));
    }
    // distance to the nearest glass surface (one evaluation, ≈ 7 µs): glass fades while the camera crosses one (GLASS_WALL)
    s.glassDist = s.layers.glass ? Math.abs(this.runtime.glassD(rp[0], rp[1], rp[2])) : Infinity;
    // the scan skin stands in for the body layer's outer surface while the camera is outside: the body
    // chunks are not drawn then, and the muscles stay hidden whatever else is switched off
    if (this.skin) {
      // close-range handover (plan: OUTER chunk faces near the openings): in an opening of the scan (a window
      // box of LodManager.skinWindows) and already inside a lumen — the nostril, the mouth, the ear canal,
      // still outside the hull — the body chunks draw the walls (the scan's collars are coarse tubes, not
      // meant to be seen from inside), so the skin gives way as if the camera were inside
      let hs = hd;
      const inWindow = hd > 0 && !!this.lod.skinWindows?.some((b) =>
        rp[0] >= b[0] && rp[0] <= b[3] && rp[1] >= b[1] && rp[1] <= b[4] && rp[2] >= b[2] && rp[2] <= b[5]);
      if (inWindow && this.anatomy.lumens) {
        if (evalD(this.anatomy.lumens, rp[0], rp[1], rp[2]) < 0) hs = -hd;
      }

      const drawn = this.skin.update({ body: s.layers.body, hullD: hs, scale: s.effectiveScale, dt });
      this.applySkinState(drawn);
      this.lod.skinCover = drawn;
    }

    // depth range follows the observer size (log depth buffer handles the ratio)
    const near = THREE.MathUtils.clamp(s.effectiveScale * 0.02, 1e-7, 0.05);
    if (Math.abs(this.camera.near - near) / near > 0.05) {
      this.camera.near = near;
      this.camera.far = 60;
      this.camera.updateProjectionMatrix();
    }

    // animated anatomy: the chunks' culling volumes grow by the displacement bound (null: no cost)
    // (frustum spheres follow the motion: shifted by d at their centre, grown only by the strain bound)
    this.lod.setDisplacement(physio.active ? physioBound : null, physio);
    // the tissue programs carry the displacement hook only while the animation is drawn
    this.materials.setPhysio(physio.active);
    // (and its SDF queries at the camera — lumen, panorama, solids — look from the rest-space camera)
    this.lod.setRestCamera(physio.active ? physio.restCam : null);
    this.lod.update(this.camera, s);
    this.micro.update(this.camera, dt);
    // the wall of the stomach or the bowels turns translucent in X-ray only around an observer inside it
    this.materials.setGutXray(s.xray && this.runtime.inGut(rp[0], rp[1], rp[2]));
    this.materials.update(this.camera, s, this.time);
    // the X-ray has faded out: the meshing and the muscles follow now (behind the opaque body)
    if (this.lod.xrayHold && !s.xray && this.materials.xray <= 0) { this.lod.xrayHold = false; this.applyLayers(); }
    this.lighting.update(this.camera, s, dt, this.materials.xray);
    // dust in the studio light, specks in the lumens; none between the organs' walls and inside solids
    const amount = s.quality.id === 'low' || s.xray ? 0 : s.region.where === 'solid' ? 0 : s.region.where === 'cavity' ? 0.4 : 1;
    this.motes.update(this.renderer, this.camera, s.effectiveScale, this.lighting.inside, this.lighting.lampOn, amount, dt);
    // (the X-ray switch and fade changed the skin's transparency this frame: its draw order follows)
    this.skin?.syncOrder();
    // (a second render this frame for the recorder's dissolve: the temporal AA would blend the two)
    if (this.skinDissolveRender && this.skin?.dissolve) getActiveOutput()?.setMode('fxaa');
    this.renderer.render(this.scene, this.camera);

    this.fpsAcc += dt; this.fpsFrames++;
    if (this.fpsAcc > 0.5) { this.fps = this.fpsFrames / this.fpsAcc; this.fpsAcc = 0; this.fpsFrames = 0; }
    this.hudTimer -= dt;
    if (this.hudTimer <= 0) {
      this.hudTimer = 0.1;
      s.physioInfo = physio.active ? physio.info() : null;
      const f = this.camera.getWorldDirection(this.fwd);
      const lod = this.lod.stats();
      this.ui.update({ fps: this.fps, position: [p.x, p.y, p.z], lod, forward: [f.x, f.y, f.z] });
      // a weak machine: smooth flight before the living motion
      this.guardMotion(lod.pending === 0 && document.hasFocus());
      // (not while the workers mesh, and not on machines with too few cores to spare one; the dialog asks for it anyway)
      if (this.quizAhead > 0 && this.quiz.surveyState === 'idle') {
        this.quizAhead = lod.pending > 0 ? QUIZ_AHEAD : this.quizAhead - 0.1;
        if (this.quizAhead <= 0) this.quiz.prepare();
      }
    }
  }
}
