/**
 * Teleport transitions (fade out → jump → [hold] → fade in) with a "back" history.
 *
 * A new teleport/back while another transition is running supersedes it: the fade continues from
 * the current alpha (no flash), a superseded transition that has not jumped yet is dropped, and its
 * promise resolves (with false) together with the transition that replaced it. Rapid "back" presses
 * accumulate (two Backspaces = two steps back).
 *
 * Arrival (optional `arrival` hooks): `begin(target)` runs when a transition starts — the destination
 * can be prepared during the fade-out (App: the LOD meshes it) — and after the jump the screen stays
 * black until `progress()` reports 1 (the view there is complete), at least `holdMin` and at most
 * `holdMax` seconds — longer, up to `holdCoarse`, while the picture there is still far from complete
 * (progress below HOLD_READY); the fade function gets the progress as its second argument meanwhile
 * (a cue for longer waits).
 */

/** Overlay alpha (0 = clear, 1 = black); `progress` in [0, 1] only while holding black for the arrival. */
export type FadeFn = (alpha: number, progress?: number) => void;

export interface TeleportHost<P> {
  getPose(): P;
  setPose(p: P): void;
}

/** Preparation of the destination (see the header). */
export interface ArrivalHooks<P> {
  /** A transition towards `target` starts (at the start of the fade-out). */
  begin?(target: P): void;
  /** The jump has just been made (screen black): the view is another one, however near the old one it is. */
  jumped?(): void;
  /** After the jump: readiness of the destination in [0, 1]; the fade-in starts at 1 (or holdMax). */
  progress?(): number;
}

/** Frame clock: `raf` schedules a callback for the next frame, `now` returns milliseconds. */
export interface FrameScheduler {
  raf(cb: () => void): void;
  now(): number;
}

export function browserScheduler(): FrameScheduler {
  return {
    raf: (cb) => {
      if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => cb());
      else setTimeout(cb, 16);
    },
    now: () => (typeof performance !== 'undefined' ? performance.now() : Date.now()),
  };
}

interface Transition<P> {
  id: number;
  kind: 'teleport' | 'back';
  target: P | null;
  backSteps: number;
  jumped: boolean;
  onJump?: () => void;
}

/** Arrival progress from which the view may be shown after holdMax. */
export const HOLD_READY = 0.9;

const smoothstep = (k: number) => k * k * (3 - 2 * k);

export class Teleporter<P> {
  /** Fade to black (s), fade back in (s). */
  fadeOutTime = 0.2;
  fadeInTime = 0.25;
  maxHistory = 30;
  /** Longest wait at full black for the last details of the arrival (s). */
  holdMax = 1.5;
  /** Longest wait while the view is still coarse (progress < HOLD_READY; s); then it fades in anyway. 0: holdMax alone. */
  holdCoarse = 0;
  /**
   * Shortest wait at full black with arrival hooks (s): the auto-exposure snaps at the jump and then
   * meters the new view from the rendered frames (render/exposureMeter.ts: a reading every 4 frames,
   * fetched a few frames later) — even with everything already meshed the first frames are metered
   * for the old view's brightness.
   */
  holdMin = 0.2;
  arrival: ArrivalHooks<P> | null = null;
  /** Duration of the last arrival hold (s; diagnostics). */
  lastHold = 0;

  private readonly stack: P[] = [];
  private gen = 0;
  private alpha = 0;
  private cur: Transition<P> | null = null;
  private latest: Promise<boolean> = Promise.resolve(true);

  constructor(private readonly host: TeleportHost<P>, private readonly sched: FrameScheduler = browserScheduler()) {}

  /** Poses that back() returns to, oldest first. */
  get history(): readonly P[] { return this.stack; }
  get canGoBack(): boolean { return this.stack.length > 0; }
  /** A transition is in progress. */
  get busy(): boolean { return this.cur !== null; }
  /** Current overlay alpha (0 = clear, 1 = black). */
  get fade(): number { return this.alpha; }

  clearHistory(): void { this.stack.length = 0; }

  /**
   * Fade out, remember the current pose, jump to `p`, fade in. `onJump` runs right after the jump
   * while the screen is fully black (e.g. to switch layers unseen); not called if superseded.
   * Resolves with true when this transition itself arrived, false when another one took its place.
   */
  teleport(p: P, fade: FadeFn, onJump?: () => void): Promise<boolean> {
    return this.start({ id: 0, kind: 'teleport', target: p, backSteps: 0, jumped: false, onJump }, fade);
  }

  /** Return to the pose before the last teleport (no-op with an empty history). */
  back(fade: FadeFn): Promise<boolean> {
    const c = this.cur;
    const pending = c && c.kind === 'back' && !c.jumped ? c.backSteps : 0;
    const steps = Math.min(pending + 1, this.stack.length);
    if (steps === 0) return Promise.resolve(false);
    if (steps === pending) return this.latest; // nothing more to go back to
    return this.start({ id: 0, kind: 'back', target: null, backSteps: steps, jumped: false }, fade);
  }

  private start(tr: Transition<P>, fade: FadeFn): Promise<boolean> {
    const pr = this.run(tr, fade);
    this.latest = pr;
    return pr;
  }

  private async run(tr: Transition<P>, fade: FadeFn): Promise<boolean> {
    const id = (tr.id = ++this.gen);
    this.cur = tr;
    // the destination is known now: let the host prepare it during the fade-out
    const dest = tr.kind === 'teleport' ? tr.target : this.stack[this.stack.length - tr.backSteps];
    if (dest !== undefined && dest !== null && this.arrival?.begin) {
      try { this.arrival.begin(dest); } catch (e) { console.error('[controls] arrival.begin failed', e); }
    }
    if (!(await this.animate(1, this.fadeOutTime, fade, id))) return this.awaitLatest();

    tr.jumped = true;
    let target: P | undefined;
    if (tr.kind === 'teleport') {
      this.stack.push(this.host.getPose());
      if (this.stack.length > this.maxHistory) this.stack.splice(0, this.stack.length - this.maxHistory);
      target = tr.target ?? undefined;
    } else {
      for (let i = 0; i < tr.backSteps && this.stack.length > 0; i++) target = this.stack.pop();
    }
    if (target !== undefined) {
      try { this.host.setPose(target); } catch (e) { console.error('[controls] teleport failed', e); }
      try { this.arrival?.jumped?.(); } catch (e) { console.error('[controls] arrival.jumped failed', e); }
    }
    if (tr.onJump) {
      try { tr.onJump(); } catch (e) { console.error('[controls] onJump failed', e); }
    }

    if (!(await this.hold(id, fade))) return this.awaitLatest();
    if (!(await this.animate(0, this.fadeInTime, fade, id))) return this.awaitLatest();
    if (this.cur !== tr) return false;
    this.cur = null;
    return true;
  }

  /** Stay black until the arrival progress reaches 1 or the wait is over (holdMax, holdCoarse); false if superseded. */
  private hold(id: number, fade: FadeFn): Promise<boolean> {
    const progress = this.arrival?.progress;
    this.lastHold = 0;
    if (!progress || !(this.holdMax > 0)) return Promise.resolve(id === this.gen);
    const t0 = this.sched.now();
    return new Promise<boolean>((resolve) => {
      const tick = () => {
        if (id !== this.gen) { resolve(false); return; }
        let p = 1;
        try { p = progress(); } catch (e) { console.error('[controls] arrival.progress failed', e); }
        const t = (this.sched.now() - t0) / 1000;
        this.lastHold = t;
        const limit = p < HOLD_READY ? Math.max(this.holdMax, this.holdCoarse) : this.holdMax;
        if ((!(p < 1) && t >= this.holdMin) || t >= limit) { resolve(true); return; }
        fade(1, Math.max(0, p));
        this.sched.raf(tick);
      };
      this.sched.raf(tick);
    });
  }

  /** Resolve when the transition(s) that superseded us have finished. */
  private async awaitLatest(): Promise<false> {
    let p: Promise<boolean>;
    do { p = this.latest; await p; } while (p !== this.latest);
    return false;
  }

  /** Animate the overlay toward `to`; resolves false if superseded. Speed is constant per unit alpha. */
  private animate(to: number, dur: number, fade: FadeFn, id: number): Promise<boolean> {
    const from = this.alpha;
    const span = Math.abs(to - from);
    if (span < 1e-6 || !(dur > 0)) {
      this.alpha = to;
      fade(to);
      return Promise.resolve(id === this.gen);
    }
    const total = dur * span * 1000;
    const t0 = this.sched.now();
    return new Promise<boolean>((resolve) => {
      const tick = () => {
        if (id !== this.gen) { resolve(false); return; }
        const k = Math.min(1, Math.max(0, (this.sched.now() - t0) / total));
        const a = k >= 1 ? to : from + (to - from) * smoothstep(k);
        this.alpha = a;
        fade(a);
        if (k >= 1) resolve(true);
        else this.sched.raf(tick);
      };
      this.sched.raf(tick);
    });
  }
}
