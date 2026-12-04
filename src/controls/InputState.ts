/**
 * Keyboard / wheel / mouse-look state for flight controls, decoupled from the DOM so it can be
 * unit-tested. Times are in milliseconds (performance.now()).
 *
 * Handled keys (docs/ARCHITECTURE.md §5.2): KeyW/A/S/D, Space, Shift, Ctrl, KeyQ/E.
 * Everything else belongs to App. Physical key codes are used, so the controls work the same with
 * a Russian (ЙЦУКЕН) layout.
 */
import type { MoveInput } from './FlightModel';

/** Minimal KeyboardEvent shape. */
export interface KeyLike {
  code: string;
  repeat?: boolean;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
}

const MOVE_CODES = new Set([
  'KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'ShiftRight', 'ControlLeft', 'ControlRight', 'KeyQ', 'KeyE',
]);
const META_CODES = new Set(['MetaLeft', 'MetaRight', 'OSLeft', 'OSRight']);

export function isFlightKey(code: string): boolean { return MOVE_CODES.has(code); }
export function isMetaKey(code: string): boolean { return META_CODES.has(code); }

/**
 * Keys that take control back from the autopilot: movement and size keys. Ctrl alone does not
 * (it is also the modifier of browser shortcuts such as Ctrl+C on a caption).
 */
const TAKE_OVER_CODES = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ShiftLeft', 'ShiftRight', 'KeyQ', 'KeyE']);
export function isTakeOverKey(code: string): boolean { return TAKE_OVER_CODES.has(code); }

export interface KeyResult {
  /** The event is a flight key and was consumed (caller should preventDefault while locked). */
  handled: boolean;
  /** Immediate scale step: −1 = smaller (Q), +1 = bigger (E). */
  scale: -1 | 0 | 1;
}

const NOT_HANDLED: KeyResult = Object.freeze({ handled: false, scale: 0 }) as KeyResult;

export class InputState {
  /** Second W press within this window latches sprint (until W is released). */
  doubleTapMs = 300;
  /** Q/E auto-repeat: initial delay and interval (s). */
  repeatDelay = 0.4;
  repeatInterval = 0.14;
  repeatIntervalMin = 0.05;
  /** Wheel: pixels per step within one continuous gesture; silence that starts a new gesture (ms). */
  wheelNotchPx = 100;
  wheelGestureGapMs = 180;
  wheelMinIntervalMs = 35;
  /** Mouse-look deltas above this are always dropped (browser glitches). */
  lookHardLimit = 1500;

  private readonly down = new Set<string>();
  private sprintLatch = false;
  private lastWDown = -Infinity;
  private lastCtrl = -Infinity;
  // Q/E hold
  private scaleDir: -1 | 0 | 1 = 0;
  private holdT = 0;
  private repeatT = 0;
  // wheel
  private wheelLastT = -Infinity;
  private wheelLastStepT = -Infinity;
  private wheelAcc = 0;
  private wheelSign = 0;
  // look filter
  private lockT = -Infinity;
  private lookAvg = 0;
  private lookLastT = -Infinity;

  isDown(code: string): boolean { return this.down.has(code); }

  get ctrl(): boolean { return this.down.has('ControlLeft') || this.down.has('ControlRight'); }

  get sprint(): boolean { return this.ctrl || this.sprintLatch; }

  /** True while Ctrl is held or was released less than `ms` ago (guards Ctrl+W & co). */
  ctrlRecently(t: number, ms = 600): boolean { return this.ctrl || t - this.lastCtrl < ms; }

  /** Process a keydown. Combos with Meta/Alt are left to the browser / App. */
  keyDown(e: KeyLike, t: number): KeyResult {
    const code = e.code;
    if (isMetaKey(code)) {
      // macOS does not deliver keyup for keys released while ⌘ is held → avoid stuck keys.
      this.releaseAll();
      return NOT_HANDLED;
    }
    if (!MOVE_CODES.has(code) || e.metaKey || e.altKey) return NOT_HANDLED;
    if (e.repeat || this.down.has(code)) return { handled: true, scale: 0 };
    this.down.add(code);
    let scale: -1 | 0 | 1 = 0;
    switch (code) {
      case 'KeyW':
        if (t - this.lastWDown < this.doubleTapMs) this.sprintLatch = true;
        this.lastWDown = t;
        break;
      case 'ControlLeft': case 'ControlRight':
        this.lastCtrl = t;
        // Minecraft: pressing sprint while moving forward keeps sprinting until W is released.
        if (this.down.has('KeyW')) this.sprintLatch = true;
        break;
      case 'KeyQ': case 'KeyE':
        scale = code === 'KeyQ' ? -1 : 1;
        this.scaleDir = scale;
        this.holdT = 0;
        this.repeatT = 0;
        break;
    }
    return { handled: true, scale };
  }

  /** Process a keyup. Returns true for flight keys. */
  keyUp(code: string, t = 0): boolean {
    if (isMetaKey(code)) { this.releaseAll(); return false; }
    if (!MOVE_CODES.has(code)) return false;
    this.down.delete(code);
    switch (code) {
      case 'KeyW': this.sprintLatch = false; break;
      case 'ControlLeft': case 'ControlRight': this.lastCtrl = t; break;
      case 'KeyQ': case 'KeyE': {
        const other = code === 'KeyQ' ? 'KeyE' : 'KeyQ';
        this.scaleDir = this.down.has(other) ? (other === 'KeyQ' ? -1 : 1) : 0;
        this.holdT = 0;
        this.repeatT = 0;
        break;
      }
    }
    return true;
  }

  /** Forget every pressed key (focus loss, pointer unlock). */
  releaseAll(): void {
    this.down.clear();
    this.sprintLatch = false;
    this.scaleDir = 0;
    this.holdT = 0;
    this.repeatT = 0;
  }

  /** Called when pointer lock is acquired (starts the look settle window). */
  onLock(t: number): void {
    this.lockT = t;
    this.lookAvg = 0;
    this.lookLastT = t;
  }

  /** Current movement intent. */
  move(out: MoveInput = { forward: 0, right: 0, up: 0, sprint: false }): MoveInput {
    const d = this.down;
    out.forward = (d.has('KeyW') ? 1 : 0) - (d.has('KeyS') ? 1 : 0);
    out.right = (d.has('KeyD') ? 1 : 0) - (d.has('KeyA') ? 1 : 0);
    out.up = (d.has('Space') ? 1 : 0) - (d.has('ShiftLeft') || d.has('ShiftRight') ? 1 : 0);
    out.sprint = this.sprint;
    return out;
  }

  /** Advance hold timers; returns the number of scale steps (signed) due to holding Q/E. */
  tick(dt: number): number {
    if (this.scaleDir === 0 || !(dt > 0)) return 0;
    this.holdT += dt;
    if (this.holdT < this.repeatDelay) return 0;
    this.repeatT += dt;
    // repeat accelerates the longer the key is held
    const interval = Math.max(this.repeatIntervalMin, this.repeatInterval - 0.04 * (this.holdT - this.repeatDelay));
    let n = 0;
    while (this.repeatT >= interval && n < 4) { this.repeatT -= interval; n++; }
    if (this.repeatT >= interval) this.repeatT = 0;
    return n * this.scaleDir;
  }

  /**
   * Wheel → scale steps. `dy` in pixels (positive = scroll down / toward the user).
   * One step per mouse-wheel notch; trackpads step every `wheelNotchPx` of continuous scrolling.
   * Returns −1 (smaller: scroll up / away), +1 (bigger) or 0.
   */
  wheel(dy: number, t: number): -1 | 0 | 1 {
    if (!(Math.abs(dy) > 0) || !Number.isFinite(dy)) return 0;
    const sign = dy > 0 ? 1 : -1;
    const gap = t - this.wheelLastT;
    this.wheelLastT = t;
    const step = (sign > 0 ? 1 : -1) as -1 | 1;
    if (gap > this.wheelGestureGapMs) {
      // new gesture: react immediately unless it is trackpad jitter
      this.wheelSign = sign;
      this.wheelAcc = 0;
      if (Math.abs(dy) >= 4 && t - this.wheelLastStepT >= this.wheelMinIntervalMs * 0.5) {
        this.wheelLastStepT = t;
        return step;
      }
      this.wheelAcc = Math.abs(dy);
      return 0;
    }
    if (sign !== this.wheelSign) {
      // reversal inside a gesture: start accumulating in the new direction
      this.wheelSign = sign;
      this.wheelAcc = 0;
    }
    this.wheelAcc = Math.min(this.wheelAcc + Math.abs(dy), this.wheelNotchPx * 1.5);
    if (this.wheelAcc >= this.wheelNotchPx && t - this.wheelLastStepT >= this.wheelMinIntervalMs) {
      this.wheelAcc -= this.wheelNotchPx;
      this.wheelLastStepT = t;
      return step;
    }
    return 0;
  }

  /**
   * Filter a pointer-locked mouse delta. Returns false for glitches: huge jumps some browsers
   * report right after locking or at random (isolated spikes far above the recent motion).
   */
  acceptLook(mx: number, my: number, t: number): boolean {
    if (!Number.isFinite(mx) || !Number.isFinite(my)) return false;
    const m = Math.max(Math.abs(mx), Math.abs(my));
    if (m === 0) return true;
    if (m > this.lookHardLimit) return false;
    if (t - this.lockT < 100 && m > 60) return false;
    // decay the recent-motion average with time (half-life ≈ 70 ms)
    const age = Math.max(0, t - this.lookLastT);
    this.lookLastT = t;
    this.lookAvg *= Math.exp(-age / 100);
    if (m > 250 && m > 6 * (this.lookAvg + 20)) return false;
    this.lookAvg = this.lookAvg * 0.7 + m * 0.3;
    return true;
  }
}
