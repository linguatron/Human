/**
 * Touch gesture recogniser for the flight controls — DOM-free, unit-tested in Node.
 *
 *   left thumb, lower-left zone — a floating virtual joystick (appears where the thumb lands):
 *                                 horizontal flight along the view yaw (up = forward); pushed past
 *                                 the rim it sprints
 *   any other finger            — drag to look around (yaw / pitch); taps do not turn the view
 *   two fingers (not a stick)   — pinch: spreading them makes the observer smaller (finer detail),
 *                                 like Q / the wheel; two fingers landing together close to each
 *                                 other pinch wherever they are (also across the stick zone), while
 *                                 two thumbs landing together far apart are stick + look
 *   on-screen buttons           — up / down (held) and the «быстрее» sprint switch (setButton)
 *
 * Coordinates are CSS pixels (clientX / clientY), times milliseconds (event.timeStamp). FlyControls
 * consumes the accumulated look / pinch once per frame (takeLook / takePinch) and reads the stick
 * and buttons as a MoveInput (axes).
 */

export type TouchRole = 'joy' | 'look' | 'pinch' | 'ignored';
export type TouchZone = 'joy' | 'look';
export type TouchButton = 'up' | 'down' | 'sprint';

export interface TouchConfig {
  /** Joystick radius (px): full deflection at this distance from where the thumb landed. */
  radius: number;
  /** Dead zone as a fraction of the radius (resting thumbs do not drift). */
  deadZone: number;
  /** Response exponent after the dead zone (>1: finer control of slow flight near the centre). */
  curve: number;
  /** Pushing the stick this far (× radius) sprints while held. */
  sprintAt: number;
  /** A look finger turns the view only after moving this far (px): taps never rotate. */
  lookSlop: number;
  /** Faster drags turn more per pixel: gain grows from 1 to 1 + lookAccel between these speeds (px/s). */
  lookAccel: number;
  lookAccelFrom: number;
  lookAccelTo: number;
  /** The finger distance must change by this much (px) before a pinch resizes. */
  pinchSlop: number;
  /**
   * A finger landing within this time (ms) and distance (px) of another one that has not moved yet
   * makes a pinch with it, even across the stick zone (thumbs for stick + look land much further apart).
   */
  pinchJoinMs: number;
  pinchJoinDist: number;
}

export const DEFAULT_TOUCH: Readonly<TouchConfig> = Object.freeze({
  radius: 56,
  deadZone: 0.12,
  curve: 1.5,
  sprintAt: 1.4,
  lookSlop: 6,
  lookAccel: 0.8,
  lookAccelFrom: 500,
  lookAccelTo: 2000,
  pinchSlop: 8,
  pinchJoinMs: 250,
  pinchJoinDist: 160,
});

/** Joystick radius (px) for a viewport: ≈ 14 % of the short side, 46…64 px. */
export function joyRadius(w: number, h: number): number {
  const s = Math.min(w, h);
  return Number.isFinite(s) && s > 0 ? Math.round(Math.min(64, Math.max(46, s * 0.14))) : DEFAULT_TOUCH.radius;
}

/** Stick zone: the left half below the top 35 % of the view (the HUD / toolbar row stays a look area). */
export function zoneAt(x: number, y: number, w: number, h: number): TouchZone {
  return x < w * 0.5 && y > h * 0.35 ? 'joy' : 'look';
}

/**
 * Stick axes from a displacement (px). Returns forward (screen up), right, and the deflection
 * after the dead zone and response curve (0…1). Sprint when pushed past `sprintAt` radii.
 */
export function stickAxes(dx: number, dy: number, c: Readonly<TouchConfig>): { forward: number; right: number; mag: number; sprint: boolean } {
  const r = c.radius > 0 ? c.radius : DEFAULT_TOUCH.radius;
  const vx = dx / r, vy = dy / r;
  const m = Math.hypot(vx, vy);
  if (!(m > c.deadZone)) return { forward: 0, right: 0, mag: 0, sprint: false };
  const out = Math.pow(Math.min(1, (m - c.deadZone) / (1 - c.deadZone)), c.curve);
  return { forward: (-vy / m) * out, right: (vx / m) * out, mag: out, sprint: m >= c.sprintAt };
}

/** Look gain for a drag speed (px/s): 1 for slow, precise drags, up to 1 + lookAccel for flicks. */
export function lookGain(speed: number, c: Readonly<TouchConfig>): number {
  if (!(speed > c.lookAccelFrom)) return 1;
  const t = Math.min(1, (speed - c.lookAccelFrom) / Math.max(1, c.lookAccelTo - c.lookAccelFrom));
  return 1 + c.lookAccel * t * t * (3 - 2 * t);
}

interface Finger {
  id: number;
  role: TouchRole;
  /** Where it landed (the stick's origin). */
  x0: number; y0: number;
  x: number; y: number;
  t0: number; t: number;
  /** A look finger has passed the slop (turns the view); a stick has left the dead zone. */
  engaged: boolean;
}

/** What the overlay draws (src/ui/touchpad.ts). */
export interface TouchView {
  /** The stick under the thumb: origin, knob (clamped to the rim), radius, deflection 0…1, sprinting. */
  joy: { ox: number; oy: number; kx: number; ky: number; r: number; mag: number; sprint: boolean } | null;
  /** Pinch in progress: midpoint of the two fingers. */
  pinch: { x: number; y: number } | null;
  /** A finger is looking around. */
  look: boolean;
  /** Held buttons and the sprint switch. */
  up: boolean;
  down: boolean;
  sprint: boolean;
  /** Joystick radius for the resting placeholder (px). */
  radius: number;
}

export class TouchGestures {
  readonly c: TouchConfig;
  private readonly fingers = new Map<number, Finger>();
  private lookX = 0;
  private lookY = 0;
  private pinchLog = 0;
  /** Pinch pair and its last finger distance (px); pinchD0: distance when it formed (slop). */
  private pair: [number, number] | null = null;
  private pinchD = 0;
  private pinchD0 = 0;
  private pinchOn = false;
  private readonly held = { up: new Set<number>(), down: new Set<number>() };
  private sprintLatch = false;
  /** Something changed since the last view (the overlay redraws). */
  dirty = true;

  constructor(cfg: Partial<TouchConfig> = {}) {
    this.c = { ...DEFAULT_TOUCH, ...cfg };
  }

  /** Fingers on the scene (not counting the buttons). */
  get count(): number { return this.fingers.size; }

  /** Any touch input held: a finger on the scene or a held button. */
  get active(): boolean { return this.fingers.size > 0 || this.held.up.size > 0 || this.held.down.size > 0; }

  get sprint(): boolean { return this.sprintLatch; }

  /** The stick finger, if any. */
  private joy(): Finger | null {
    for (const f of this.fingers.values()) if (f.role === 'joy') return f;
    return null;
  }

  /** A finger lands on the scene. `zone` is where it landed (zoneAt). Returns its role. */
  down(id: number, x: number, y: number, t: number, zone: TouchZone): TouchRole {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return 'ignored';
    if (this.fingers.has(id)) this.up(id, t); // a lost pointerup: restart cleanly
    const f: Finger = { id, role: 'look', x0: x, y0: y, x, y, t0: t, t, engaged: false };
    this.dirty = true;
    if (this.pair) { f.role = 'ignored'; this.fingers.set(id, f); return f.role; }
    const c = this.c;
    // two fingers landing together close to each other: a pinch, wherever they are
    let mate: Finger | null = null;
    for (const g of this.fingers.values()) {
      if ((g.role === 'look' || g.role === 'joy') && !g.engaged && t - g.t0 <= c.pinchJoinMs
        && Math.hypot(g.x - x, g.y - y) <= c.pinchJoinDist) { mate = g; break; }
    }
    if (!mate && zone === 'joy' && !this.joy()) {
      f.role = 'joy';
      this.fingers.set(id, f);
      return f.role;
    }
    // a second finger while one looks around: pinch with it
    if (!mate) for (const g of this.fingers.values()) if (g.role === 'look') { mate = g; break; }
    if (mate) {
      this.fingers.set(id, f);
      this.startPinch(mate, f);
      return 'pinch';
    }
    this.fingers.set(id, f);
    return f.role;
  }

  private startPinch(a: Finger, b: Finger): void {
    a.role = 'pinch';
    b.role = 'pinch';
    this.pair = [a.id, b.id];
    this.pinchD = this.pinchD0 = Math.max(1, Math.hypot(a.x - b.x, a.y - b.y));
    this.pinchOn = false;
  }

  move(id: number, x: number, y: number, t: number): void {
    const f = this.fingers.get(id);
    if (!f || !Number.isFinite(x) || !Number.isFinite(y)) return;
    const dx = x - f.x, dy = y - f.y;
    const dt = Math.max(1, t - f.t);
    f.x = x; f.y = y; f.t = t;
    if (dx === 0 && dy === 0) return;
    switch (f.role) {
      case 'joy': {
        const c = this.c;
        if (!f.engaged && Math.hypot(x - f.x0, y - f.y0) > c.deadZone * c.radius) f.engaged = true;
        this.dirty = true;
        break;
      }
      case 'look': {
        if (!f.engaged) {
          // the slop is spent first, so the view does not jump when it starts turning
          const d = Math.hypot(x - f.x0, y - f.y0);
          if (d <= this.c.lookSlop) return;
          f.engaged = true;
          this.dirty = true;
          const k = (d - this.c.lookSlop) / d;
          this.lookX += (x - f.x0) * k;
          this.lookY += (y - f.y0) * k;
          return;
        }
        const g = lookGain(Math.hypot(dx, dy) / (dt / 1000), this.c);
        this.lookX += dx * g;
        this.lookY += dy * g;
        break;
      }
      case 'pinch': {
        const p = this.pair;
        if (!p) return;
        const a = this.fingers.get(p[0]), b = this.fingers.get(p[1]);
        if (!a || !b) return;
        const d = Math.max(1, Math.hypot(a.x - b.x, a.y - b.y));
        if (!this.pinchOn) {
          if (Math.abs(d - this.pinchD0) <= this.c.pinchSlop) { this.dirty = true; return; }
          this.pinchOn = true;
          // start from the slop boundary: no jump when the pinch begins
          this.pinchD = this.pinchD0 + Math.sign(d - this.pinchD0) * this.c.pinchSlop;
        }
        this.pinchLog += Math.log(d / this.pinchD);
        this.pinchD = d;
        this.dirty = true;
        break;
      }
    }
  }

  /** A finger leaves the scene (pointerup). */
  up(id: number, _t = 0): void {
    const f = this.fingers.get(id);
    if (!f) return;
    this.fingers.delete(id);
    this.dirty = true;
    const p = this.pair;
    if (p && (p[0] === id || p[1] === id)) {
      this.pair = null;
      this.pinchOn = false;
      // the other finger looks on — from where it is now, after the slop again
      const rest = this.fingers.get(p[0] === id ? p[1] : p[0]);
      if (rest) { rest.role = 'look'; rest.x0 = rest.x; rest.y0 = rest.y; rest.engaged = false; }
    }
  }

  /** The browser took a finger over (pointercancel): like up, but nothing it started keeps acting. */
  cancel(id: number): void { this.up(id); }

  /** Forget every finger and held button (visibility change, orientation change, blur). */
  cancelAll(): void {
    if (this.fingers.size || this.held.up.size || this.held.down.size || this.pair) this.dirty = true;
    this.fingers.clear();
    this.pair = null;
    this.pinchOn = false;
    this.held.up.clear();
    this.held.down.clear();
    this.lookX = this.lookY = 0;
    this.pinchLog = 0;
  }

  /**
   * On-screen buttons: up / down are held per pointer (`id`, several fingers may press); `sprint`
   * toggles the sprint switch on press (`on` = true), the release is ignored.
   */
  setButton(b: TouchButton, on: boolean, id = 0): void {
    if (b === 'sprint') {
      if (on) { this.sprintLatch = !this.sprintLatch; this.dirty = true; }
      return;
    }
    const s = this.held[b];
    const had = s.has(id);
    if (on) s.add(id); else s.delete(id);
    if (had !== on) this.dirty = true;
  }

  /** Sprint switch state (e.g. restored or reset). */
  setSprint(on: boolean): void {
    if (this.sprintLatch !== on) { this.sprintLatch = on; this.dirty = true; }
  }

  /** Movement intent from the stick and the up / down buttons; sprint by the switch or the rim push. */
  axes(out: { forward: number; right: number; up: number; sprint: boolean } = { forward: 0, right: 0, up: 0, sprint: false }) {
    const j = this.joy();
    let fw = 0, rt = 0, sp = false;
    if (j) {
      const a = stickAxes(j.x - j.x0, j.y - j.y0, this.c);
      fw = a.forward; rt = a.right; sp = a.sprint;
    }
    out.forward = fw;
    out.right = rt;
    out.up = (this.held.up.size > 0 ? 1 : 0) - (this.held.down.size > 0 ? 1 : 0);
    out.sprint = this.sprintLatch || sp;
    return out;
  }

  /** The stick is deflected past its dead zone or a vertical button is held (the user flies). */
  get steering(): boolean {
    const j = this.joy();
    if (j && stickAxes(j.x - j.x0, j.y - j.y0, this.c).mag > 0) return true;
    return this.held.up.size > 0 || this.held.down.size > 0;
  }

  /** Look drag since the last call (px, screen axes: +x right, +y down); resets it. */
  takeLook(): [number, number] {
    const r: [number, number] = [this.lookX, this.lookY];
    this.lookX = this.lookY = 0;
    return r;
  }

  /** Pinch since the last call: ln(finger distance ratio) (> 0: spread apart); resets it. */
  takePinch(): number {
    const r = this.pinchLog;
    this.pinchLog = 0;
    return r;
  }

  /** Role of a finger (tests, overlay). */
  role(id: number): TouchRole | null { return this.fingers.get(id)?.role ?? null; }

  view(): TouchView {
    this.dirty = false;
    const c = this.c;
    const j = this.joy();
    let joy: TouchView['joy'] = null;
    if (j) {
      const dx = j.x - j.x0, dy = j.y - j.y0;
      const d = Math.hypot(dx, dy);
      const k = d > c.radius ? c.radius / d : 1;
      const a = stickAxes(dx, dy, c);
      joy = { ox: j.x0, oy: j.y0, kx: j.x0 + dx * k, ky: j.y0 + dy * k, r: c.radius, mag: a.mag, sprint: a.sprint };
    }
    let pinch: TouchView['pinch'] = null;
    if (this.pair) {
      const a = this.fingers.get(this.pair[0]), b = this.fingers.get(this.pair[1]);
      if (a && b) pinch = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
    }
    let look = false;
    for (const f of this.fingers.values()) if (f.role === 'look') { look = true; break; }
    return {
      joy, pinch, look,
      up: this.held.up.size > 0, down: this.held.down.size > 0, sprint: this.sprintLatch,
      radius: c.radius,
    };
  }
}
