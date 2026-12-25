/**
 * Minecraft-creative-style first-person flight with SDF collision and auto-scale.
 * OWNER: controls agent (docs/ARCHITECTURE.md §5.2).
 *
 * Handles ONLY: KeyW/A/S/D, Space, Shift, Ctrl, KeyQ/E, mouse wheel, mouse movement, and touch on
 * the scene (stick, look, pinch) plus the on-screen up / down / sprint buttons.
 * Everything else (menus, teleport hotkeys, toggles) is App's.
 *
 *   FlyControls   — DOM events, pointer lock, camera + AppState I/O
 *   FlightModel   — pure movement / collision / auto-scale (tested in Node)
 *   InputState    — key, sprint, wheel and mouse-look filtering (tested in Node)
 *   TouchInput    — touch on the canvas, input mode (touchInput.ts); gestures in touchGestures.ts (tested)
 *   Teleporter    — fade transitions + back history (tested in Node)
 *
 * Touch flight needs no pointer lock: the first finger on the scene (or lock() in touch mode, e.g.
 * «Продолжить» in a dialog) starts it and announces it like a pointer-lock change, so App's
 * `state.flying` and the tours behave as with the mouse; unlock() ends it and drops the fingers.
 */
import * as THREE from 'three';
import type { V3 } from '../sdf/types';
import type { AnatomyRuntime } from '../anatomy/runtime';
import { LAYERS, type LayerId } from '../anatomy/types';
import { MIN_SCALE, MAX_SCALE, type AppState } from '../app/state';
import { FlightModel, NO_INPUT, type FlightSettings, type MoveInput } from './FlightModel';
import { InputState, isMetaKey, isTakeOverKey } from './InputState';
import { Teleporter, type FadeFn } from './Teleporter';
import { TouchInput } from './touchInput';

export interface Pose {
  pos: V3;
  look: V3;
  scale: number;
  /**
   * View settings that belong to the pose (optional). getPose() records them, so back() returns to
   * the layers / x-ray the previous view had (a point that hides the skin must not leave the next
   * view without its walls, nor the view before it).
   */
  layers?: Partial<Record<LayerId, boolean>>;
  xray?: boolean;
}

/** Observer size step for Q/E/wheel. */
export const SCALE_STEP = 1.25;

/**
 * Pinch → observer size: size ∝ (finger distance)^−PINCH_GAIN — spreading the fingers to twice the
 * distance makes the observer 4× smaller (finer detail), like ≈ 6 presses of Q.
 */
export const PINCH_GAIN = 2;

/**
 * Autopilot hook (src/tours): while set, it drives the flight model instead of the keyboard. Each
 * frame `drive` fills `input.world` (target velocity, observer sizes / s, world space) and may turn
 * the model's view; it returns the observer size cap (m) for auto-scale. Collision and auto-scale
 * stay in the flight model — the autopilot can never move the observer through a wall.
 */
export interface Pilot {
  drive(dt: number, model: FlightModel, input: MoveInput): number;
}

/** What the user did to take control back from the autopilot. */
export type TakeOverKind = 'key' | 'look' | 'wheel';

const now = () => performance.now();

function isEditable(t: EventTarget | null): boolean {
  const el = t as HTMLElement | null;
  if (!el || typeof el.tagName !== 'string') return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable === true;
}

/** A focused control where Space/Enter mean "press me", not "fly": buttons, links, list options. */
function isControl(t: EventTarget | null): boolean {
  const el = t as HTMLElement | null;
  if (!el || typeof el.tagName !== 'string') return false;
  if (el.tagName === 'BUTTON' || el.tagName === 'A' || el.tagName === 'SUMMARY') return true;
  const role = typeof el.getAttribute === 'function' ? el.getAttribute('role') : null;
  return role === 'button' || role === 'option' || role === 'radio' || role === 'switch' || role === 'tab';
}

export class FlyControls {
  /** Mouse-look sensitivity (radians per pixel of pointer movement). */
  sensitivity = 0.0022;
  invertY = false;
  /** Request raw (OS-unaccelerated) mouse input where supported. */
  rawInput = false;
  /** Field-of-view multiplier while sprinting (1 disables the Minecraft-style FOV kick). */
  sprintFov = 1.1;
  /** Touch drag-to-look (radians per CSS pixel; fast drags get more, see touchGestures.lookGain). */
  touchSensitivity = 0.006;

  readonly model: FlightModel;
  readonly input = new InputState();
  /** Touch on the scene and the input mode (the overlay binds to it: UI.bindTouch). */
  readonly touch: TouchInput;
  readonly teleporter: Teleporter<Pose>;

  /** Autopilot driving the observer (null: the user flies). */
  pilot: Pilot | null = null;
  /**
   * Called when the user moves (flight key, mouse look while flying, wheel) while a pilot drives.
   * The handler is expected to stop the autopilot; the input itself then acts normally.
   */
  onTakeOver: ((kind: TakeOverKind) => void) | null = null;

  private readonly move: MoveInput = { forward: 0, right: 0, up: 0, sprint: false };
  private readonly touchAxes: MoveInput = { forward: 0, right: 0, up: 0, sprint: false };
  private readonly mixed: MoveInput = { forward: 0, right: 0, up: 0, sprint: false };
  private readonly guided: MoveInput = { forward: 0, right: 0, up: 0, sprint: false, world: [0, 0, 0] };
  private readonly settings: FlightSettings = { collision: true, autoScale: true, userScale: 0.25 };
  private readonly written = new THREE.Vector3(NaN, NaN, NaN);
  private readonly writtenQ = new THREE.Quaternion(NaN, NaN, NaN, NaN);
  private readonly tmpV = new THREE.Vector3();
  private baseFov: number;
  private fovK = 1;
  private lastFov: number;
  private pubScale = NaN;
  private pubSpeed = NaN;
  private wasLocked = false;
  private lastLayers: unknown = null;
  private lastXray = false;
  private readonly off: (() => void)[] = [];
  // Fallback when the environment refuses pointer lock (embedded webviews, sandboxed iframes…):
  // a "pseudo lock" with drag-to-look; Esc leaves it.
  private pseudo = false;
  private dragging = false;
  private lockRequestT = -Infinity;
  private unlockT = -Infinity;
  /** Touch flight (no pointer lock): started by a finger on the scene, ended by unlock(). */
  private touchFlying = false;

  constructor(
    readonly camera: THREE.PerspectiveCamera,
    readonly dom: HTMLElement,
    readonly runtime: AnatomyRuntime,
    readonly state: AppState,
  ) {
    this.model = new FlightModel(runtime);
    this.teleporter = new Teleporter<Pose>({ getPose: () => ({ ...this.getPose(), ...this.homePose }), setPose: (p) => this.setPose(p) });
    this.baseFov = this.lastFov = camera.fov;
    camera.rotation.order = 'YXZ';
    // adopt whatever pose the camera has now
    const p = camera.position;
    this.model.pos[0] = p.x; this.model.pos[1] = p.y; this.model.pos[2] = p.z;
    camera.getWorldDirection(this.tmpV);
    this.model.setDirection(this.tmpV.x, this.tmpV.y, this.tmpV.z);
    this.model.scale = THREE.MathUtils.clamp(state.effectiveScale || state.userScale, MIN_SCALE, MAX_SCALE);
    this.applyCamera();
    this.touch = new TouchInput(dom);
    this.touch.onEngage = () => this.setTouchFlying(true);
    this.listen();
  }

  // ───────────────────────────── public API ─────────────────────────────

  /**
   * Request pointer lock (call from a user gesture). Falls back to drag-to-look if refused. In touch
   * mode there is nothing to capture: touch flight starts (the stick and look work right away).
   */
  lock(): void {
    const el = this.dom;
    if (this.touch.mode === 'touch') { if (!this.locked) this.setTouchFlying(true); return; }
    // a hybrid device: the mouse clicked the scene during touch flight — capture it now (silently:
    // flight goes on, an unlock event here would read as Esc to a running tour)
    if (this.touchFlying && !this.pseudo && document.pointerLockElement !== el) {
      this.touchFlying = false;
      this.touch.cancelAll();
    }
    if (this.locked) return;
    if (typeof el.requestPointerLock !== 'function') { this.setPseudo(true); return; }
    this.lockRequestT = now();
    // Browsers report a refusal by rejecting the promise and/or firing pointerlockerror.
    const refused = () => this.onLockRefused();
    const plain = () => {
      try {
        const r = el.requestPointerLock() as Promise<void> | undefined;
        r?.catch?.(refused);
      } catch { refused(); }
    };
    if (!this.rawInput) { plain(); return; }
    try {
      const r = el.requestPointerLock({ unadjustedMovement: true }) as Promise<void> | undefined;
      r?.catch?.((err: unknown) => { if ((err as DOMException)?.name === 'NotSupportedError') plain(); else refused(); });
    } catch { plain(); }
  }

  unlock(): void {
    if (this.touchFlying) this.setTouchFlying(false);
    if (this.pseudo) this.setPseudo(false);
    else if (document.pointerLockElement) document.exitPointerLock();
  }

  /** Flying: the pointer is locked (or the drag-to-look fallback, or touch flight, is active). */
  get locked(): boolean { return this.pseudo || this.touchFlying || document.pointerLockElement === this.dom; }

  /** The user is steering right now: a flight key while flying, the stick or an up / down button. */
  get steering(): boolean {
    if (this.touch.gestures.steering) return true;
    if (!this.locked) return false;
    const m = this.input.move(this.move);
    return m.forward !== 0 || m.right !== 0 || m.up !== 0;
  }

  /** Flying without real pointer lock (it was refused): look around by dragging with the mouse. */
  get dragLook(): boolean { return this.pseudo; }

  /** What back() returns to instead of the camera's place, while that is no place to fly from (the title's camera). */
  homePose: Pose | null = null;

  /** Black between two places (up to 10 s, Teleporter.holdCoarse): what the player does now must not move the arrival. */
  private get dark(): boolean { return this.teleporter.busy && this.teleporter.fade >= 1; }

  /** Pose history for back() exists. */
  get canGoBack(): boolean { return this.teleporter.canGoBack; }

  /** Integrate movement for dt seconds: input → velocity → collision → camera. */
  update(dt: number): void {
    dt = Number.isFinite(dt) ? Math.min(Math.max(dt, 0), 0.1) : 0;
    this.syncExternalCamera();
    const locked = this.locked;
    if (locked !== this.wasLocked) {
      // pointerlockchange may be missed in edge cases; never keep stale keys after unlocking
      if (!locked) this.input.releaseAll();
      this.wasLocked = locked;
    }
    const steps = this.input.tick(dt);
    if (steps !== 0 && locked && !this.dark) this.stepScale(steps);
    this.applyTouch();

    const s = this.state;
    if (s.layers !== this.lastLayers || s.xray !== this.lastXray) {
      // layer visibility changes the collision field (AppState.setLayer replaces the object); so does
      // X-ray, which hides the muscles (anatomy/types.ts XRAY_HIDES)
      this.lastLayers = s.layers;
      this.lastXray = s.xray;
      this.model.invalidate();
    }
    const st = this.settings;
    st.collision = s.collision;
    st.autoScale = s.autoScale;
    st.userScale = s.userScale;
    let inp: Readonly<MoveInput>;
    const pilot = this.pilot;
    if (pilot) {
      // guided flight: the pilot's velocity and size cap, auto-scale always on (collision as set)
      let cap = pilot.drive(dt, this.model, this.guided);
      cap = THREE.MathUtils.clamp(Number.isFinite(cap) && cap > 0 ? cap : s.userScale, MIN_SCALE, MAX_SCALE);
      st.userScale = cap;
      st.autoScale = true;
      // the size the user ends up with when the tour stops = the size flown now (no state event:
      // nobody listens to userScale; the HUD reads it 10×/s)
      s.userScale = cap;
      inp = this.guided;
    } else {
      inp = locked && !this.dark ? this.input.move(this.move) : NO_INPUT;
      // the stick and the up / down buttons add to the keys (a tablet with a keyboard uses both)
      const t = this.touch.gestures.axes(this.touchAxes);
      if (!this.dark && (t.forward !== 0 || t.right !== 0 || t.up !== 0)) {
        const m = this.mixed;
        m.forward = THREE.MathUtils.clamp(inp.forward + t.forward, -1, 1);
        m.right = THREE.MathUtils.clamp(inp.right + t.right, -1, 1);
        m.up = THREE.MathUtils.clamp(inp.up + t.up, -1, 1);
        m.sprint = inp.sprint || t.sprint;
        inp = m;
      }
    }
    this.model.update(dt, inp, st);
    // the autopilot's roll (see FlightModel.roll) eases out once the user flies
    if (!pilot && this.model.roll !== 0) {
      this.model.roll *= Math.exp(-dt / 0.25);
      if (Math.abs(this.model.roll) < 1e-3) this.model.roll = 0;
    }
    this.applyCamera();
    this.updateFov(dt, inp.sprint && this.model.relSpeed > this.model.params.speed * 1.3);
    this.publish(false);
  }

  /** Place the camera immediately (and apply the pose's layers / x-ray, if it carries them). */
  setPose(p: Pose): void {
    const s = this.state;
    // view settings first: the visible layers are the collision field the observer is placed in
    if (p.layers) for (const l of LAYERS) {
      const on = p.layers[l];
      if (on !== undefined && s.layers[l] !== on) s.setLayer(l, on);
    }
    if (p.xray !== undefined) s.set('xray', p.xray);
    const scale = THREE.MathUtils.clamp(Number.isFinite(p.scale) && p.scale > 0 ? p.scale : s.userScale, MIN_SCALE, MAX_SCALE);
    s.set('userScale', scale);
    this.model.place([p.pos[0], p.pos[1], p.pos[2]], [p.look[0], p.look[1], p.look[2]], scale, {
      collision: s.collision, autoScale: s.autoScale, userScale: scale,
    });
    this.applyCamera();
    this.publish(true);
  }

  /**
   * The video camera (tours/cinema.ts) sets the whole pose every frame: rest-space position, view, roll and
   * size exactly as given — no flight model motion, no fade, no state events but the size.
   */
  rig(pos: V3, yaw: number, pitch: number, roll: number, scale: number): void {
    const s = this.state;
    this.model.rig(pos, yaw, pitch, roll, THREE.MathUtils.clamp(scale, MIN_SCALE, MAX_SCALE));
    // the size the user ends up with when the tour stops (no state event, as under the autopilot)
    s.userScale = this.model.scale;
    this.applyCamera();
    this.publish(false);
  }

  /**
   * Move the observer to `pos` (looking at `look`) without a fade, keeping the user's size and
   * the view settings. Used by the autopilot to put a stuck observer back on its validated path.
   */
  nudge(pos: V3, look: V3): void {
    const s = this.state;
    this.model.place([pos[0], pos[1], pos[2]], [look[0], look[1], look[2]], s.userScale, {
      collision: s.collision, autoScale: true, userScale: s.userScale,
    });
    this.applyCamera();
    this.publish(true);
  }

  getPose(): Pose {
    this.syncExternalCamera();
    const m = this.model;
    const d = m.direction();
    // a rest-space anatomy point (physiology animation): setPose() → FlightModel.place() draws it where it is now
    const [x, y, z] = m.restPos();
    const s = this.state;
    return { pos: [x, y, z], look: [x + d[0], y + d[1], z + d[2]], scale: s.userScale, layers: { ...s.layers }, xray: s.xray };
  }

  /**
   * Fade out → jump → fade in. `fade(alpha)` drives the UI overlay (0 = clear, 1 = black). Pushes history.
   * The pose's layers / x-ray (if it carries them) are applied at the jump, while the screen is black,
   * before the observer is placed (setPose): they are the collision field it is sized in.
   * Optional `onJump` runs right after the jump while the screen is black.
   * The promise resolves after the fade-in (or with the transition that superseded this one).
   */
  teleport(p: Pose, fade: FadeFn, onJump?: () => void): Promise<boolean> {
    const copy: Pose = { pos: [p.pos[0], p.pos[1], p.pos[2]], look: [p.look[0], p.look[1], p.look[2]], scale: p.scale };
    if (p.layers) copy.layers = { ...p.layers };
    if (p.xray !== undefined) copy.xray = p.xray;
    return this.teleporter.teleport(copy, fade, onJump);
  }

  /** Return to the pose before the last teleport. */
  back(fade: FadeFn): Promise<boolean> {
    return this.teleporter.back(fade);
  }

  /** Change the user's observer size by `n` steps of ×1.25 (negative = smaller). */
  stepScale(n: number): void {
    if (!n) return;
    this.scaleBy(Math.pow(SCALE_STEP, n));
  }

  /** Multiply the user's observer size by `f` (< 1 = smaller); pinch is continuous, Q/E step. */
  scaleBy(f: number): void {
    if (!(f > 0) || f === 1 || !Number.isFinite(f)) return;
    const s = this.state;
    let u = s.userScale;
    // When auto-scale (or a tight spot) already made the observer smaller than the chosen size,
    // "smaller" must act on what the user sees, not on the hidden upper bound.
    if (f < 1) u = Math.min(u, this.model.scale);
    u *= f;
    u = THREE.MathUtils.clamp(u, MIN_SCALE, MAX_SCALE);
    if (u !== s.userScale) s.set('userScale', u);
  }

  dispose(): void {
    if (this.locked) this.unlock();
    for (const f of this.off.splice(0)) f();
    this.touch.dispose();
    this.input.releaseAll();
  }

  // ───────────────────────────── touch ─────────────────────────────

  /**
   * Once per frame: the look drag and the pinch since the last frame; touch input while the
   * autopilot drives takes control back (the stick or a held button like a flight key, a look drag
   * like the mouse, a pinch like the wheel). Redraws the overlay.
   */
  private applyTouch(): void {
    const g = this.touch.gestures;
    const [dx, dy] = g.takeLook();
    const pinch = g.takePinch();
    // device-orientation look: never a take-over (a hand always trembles) — ignored under the autopilot
    const [gy, gp] = this.touch.gyro.take();
    if (this.pilot) {
      if (g.steering) this.onTakeOver?.('key');
      else if (dx !== 0 || dy !== 0) this.onTakeOver?.('look');
      else if (pinch !== 0) this.onTakeOver?.('wheel');
    }
    if (this.dark) { this.touch.flush(); return; }
    if (dx !== 0 || dy !== 0) {
      const k = this.touchSensitivity * this.touch.lookSpeed;
      this.model.look(-dx * k, (this.invertY ? dy : -dy) * k);
    }
    if (!this.pilot && (gy !== 0 || gp !== 0)) this.model.look(gy, gp);
    if (pinch !== 0) this.scaleBy(Math.exp(-pinch * PINCH_GAIN));
    this.touch.flush();
  }

  /** Start / end touch flight; announced like a pointer-lock change (App sets `flying`). */
  private setTouchFlying(on: boolean): void {
    if (this.touchFlying === on) return;
    this.touchFlying = on;
    // a dialog opened, a tour started, a quiz view: the fingers that were flying stop acting
    if (!on) this.touch.cancelAll();
    document.dispatchEvent(new Event('pointerlockchange'));
  }

  // ───────────────────────────── camera / state ─────────────────────────────

  private applyCamera(): void {
    const c = this.camera, m = this.model;
    c.position.set(m.pos[0], m.pos[1], m.pos[2]);
    c.rotation.set(m.pitch, m.yaw, m.roll, 'YXZ');
    c.updateMatrixWorld();
    this.written.copy(c.position);
    this.writtenQ.copy(c.quaternion);
  }

  /** Someone moved the camera directly (debug console, other code): adopt it. */
  private syncExternalCamera(): void {
    const c = this.camera, m = this.model;
    if (!c.position.equals(this.written)) {
      m.pos[0] = c.position.x; m.pos[1] = c.position.y; m.pos[2] = c.position.z;
      m.stop();
      this.written.copy(c.position);
    }
    if (!c.quaternion.equals(this.writtenQ)) {
      this.tmpV.set(0, 0, -1).applyQuaternion(c.quaternion);
      m.setDirection(this.tmpV.x, this.tmpV.y, this.tmpV.z);
      this.writtenQ.copy(c.quaternion);
    }
  }

  private updateFov(dt: number, sprinting: boolean): void {
    const c = this.camera;
    if (c.fov !== this.lastFov) this.baseFov = c.fov; // changed elsewhere: that is the new base
    const target = sprinting ? this.sprintFov : 1;
    this.fovK += (target - this.fovK) * (1 - Math.exp(-dt / 0.15));
    if (Math.abs(this.fovK - target) < 1e-4) this.fovK = target;
    const fov = this.baseFov * this.fovK;
    if (Math.abs(fov - c.fov) > 1e-6) {
      c.fov = fov;
      c.updateProjectionMatrix();
    }
    this.lastFov = c.fov;
  }

  /** Write effectiveScale / speed; listeners are notified only on noticeable changes. */
  private publish(force: boolean): void {
    const s = this.state;
    const e = this.model.scale, v = this.model.speed;
    if (force || !(Math.abs(e - this.pubScale) <= this.pubScale * 0.002)) {
      this.pubScale = e;
      s.set('effectiveScale', e);
    } else s.effectiveScale = e;
    const dv = Math.abs(v - this.pubSpeed);
    if (force || !(dv <= Math.max(this.pubSpeed * 0.02, e * 0.01)) || (v === 0 && this.pubSpeed !== 0)) {
      this.pubSpeed = v;
      s.set('speed', v);
    } else s.speed = v;
  }

  // ───────────────────────────── DOM events ─────────────────────────────

  private on<K extends keyof WindowEventMap>(t: Window, type: K, fn: (e: WindowEventMap[K]) => void, opts?: AddEventListenerOptions): void;
  private on<K extends keyof DocumentEventMap>(t: Document, type: K, fn: (e: DocumentEventMap[K]) => void, opts?: AddEventListenerOptions): void;
  private on<K extends keyof HTMLElementEventMap>(t: HTMLElement, type: K, fn: (e: HTMLElementEventMap[K]) => void, opts?: AddEventListenerOptions): void;
  private on(t: EventTarget, type: string, fn: (e: Event) => void, opts?: AddEventListenerOptions): void {
    t.addEventListener(type, fn, opts);
    this.off.push(() => t.removeEventListener(type, fn, opts));
  }

  /**
   * Our pointer-lock request was refused. Right after Esc browsers refuse re-locking for about a
   * second — the user simply clicks again. Any other refusal (permissions policy, sandboxed iframe,
   * embedded webview) → drag-to-look fallback. Every new click tries the real lock first.
   */
  private onLockRefused(): void {
    const t = now();
    if (this.locked || t - this.unlockT < 1500 || t - this.lockRequestT > 3000) return;
    this.setPseudo(true);
  }

  /** Enter/leave the drag-to-look fallback; announces it like a pointer-lock change (App sets `flying`). */
  private setPseudo(on: boolean): void {
    if (this.pseudo === on) return;
    this.pseudo = on;
    this.dragging = false;
    this.setCursor(on ? 'grab' : '');
    document.dispatchEvent(new Event('pointerlockchange'));
  }

  private setCursor(c: string): void {
    const st = (this.dom as Partial<HTMLElement>).style;
    if (st) st.cursor = c;
  }

  private listen(): void {
    this.on(document, 'pointerlockchange', () => {
      if (this.locked) {
        this.wasLocked = true;
        this.input.onLock(now());
        // Space must not "click" a UI button that kept focus
        const a = document.activeElement as HTMLElement | null;
        if (a && a !== document.body && typeof a.blur === 'function') a.blur();
      } else {
        this.wasLocked = false;
        this.unlockT = now();
        this.input.releaseAll();
      }
    });

    this.on(document, 'pointerlockerror', () => this.onLockRefused());

    this.on(this.dom, 'mousedown', (e) => {
      if (!this.pseudo || e.button !== 0) return;
      this.dragging = true;
      this.setCursor('grabbing');
      e.preventDefault();
    });
    this.on(window, 'mouseup', () => {
      if (!this.dragging) return;
      this.dragging = false;
      this.setCursor(this.pseudo ? 'grab' : '');
    });

    this.on(document, 'mousemove', (e) => {
      // mouse look: real pointer lock, or a drag in the fallback (never just a mouse moving while
      // touch flight is on — a hybrid laptop's mouse must not turn the view)
      if (document.pointerLockElement !== this.dom && !(this.pseudo && this.dragging && (e.buttons & 1))) return;
      const mx = e.movementX, my = e.movementY;
      if (!this.input.acceptLook(mx, my, now())) return;
      if (this.pilot && (mx !== 0 || my !== 0)) this.onTakeOver?.('look');
      if (this.dark) return;
      const k = this.sensitivity;
      this.model.look(-mx * k, (this.invertY ? my : -my) * k);
    });

    this.on(window, 'keydown', (e) => {
      if (isEditable(e.target)) return;
      // (Space on a focused button presses the button — e.g. «Пауза» of the tour bar — it does not fly)
      if (this.pilot && isTakeOverKey(e.code) && !e.repeat && !e.ctrlKey && !e.metaKey && !e.altKey
        && !(e.code === 'Space' && isControl(e.target))) {
        // a movement key during the autopilot: the user takes over and flies right away
        this.onTakeOver?.('key');
        if (!this.locked) {
          this.lock();
          this.input.keyDown(e, now());
          e.preventDefault();
          return;
        }
      }
      if (!this.locked) {
        if (isMetaKey(e.code)) this.input.releaseAll();
        return;
      }
      if ((this.pseudo || this.touchFlying) && e.code === 'Escape' && document.pointerLockElement !== this.dom) { this.unlock(); return; }
      const r = this.input.keyDown(e, now());
      if (!r.handled) return;
      // Blocks Space scrolling/activating buttons and Ctrl+S/D/A/E dialogs while sprinting.
      // (Ctrl+W cannot be cancelled by a page — see the beforeunload guard below.)
      e.preventDefault();
      if (r.scale && !this.dark) this.stepScale(r.scale);
    });

    this.on(window, 'keyup', (e) => {
      const handled = this.input.keyUp(e.code, now());
      if (handled && this.locked) e.preventDefault();
    });

    // losing focus ends flight like a real pointer lock would
    this.on(window, 'blur', () => { this.input.releaseAll(); this.setPseudo(false); });
    this.on(document, 'visibilitychange', () => { if (document.hidden) { this.input.releaseAll(); this.setPseudo(false); } });

    // Sprinting with Ctrl and pressing W closes the tab on Windows/Linux and pages cannot cancel
    // that shortcut. Ask for confirmation instead of silently losing the session.
    this.on(window, 'beforeunload', (e) => {
      if (this.input.ctrlRecently(now()) && (this.locked || this.wasLocked)) {
        e.preventDefault();
        e.returnValue = true;
      }
    });

    this.on(this.dom, 'wheel', (e) => {
      if (!this.locked) return;
      e.preventDefault(); // also stops Ctrl+wheel page zoom while sprinting
      if (this.pilot) this.onTakeOver?.('wheel');
      const px = e.deltaMode === 1 ? e.deltaY * 40 : e.deltaMode === 2 ? e.deltaY * 800 : e.deltaY;
      const step = this.input.wheel(px, now());
      if (step && !this.dark) this.stepScale(step);
    }, { passive: false });
  }
}
