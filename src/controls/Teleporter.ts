/**
 * Teleport transitions (fade out → jump → fade in) with a "back" history.
 *
 * A new teleport/back while another transition is running supersedes it: the fade continues from
 * the current alpha (no flash), a superseded transition that has not jumped yet is dropped, and its
 * promise resolves together with the transition that replaced it. Rapid "back" presses accumulate
 * (two Backspaces = two steps back).
 */

export type FadeFn = (alpha: number) => void;

export interface TeleportHost<P> {
  getPose(): P;
  setPose(p: P): void;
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

const smoothstep = (k: number) => k * k * (3 - 2 * k);

export class Teleporter<P> {
  /** Fade to black (s), fade back in (s). */
  fadeOutTime = 0.2;
  fadeInTime = 0.25;
  maxHistory = 30;

  private readonly stack: P[] = [];
  private gen = 0;
  private alpha = 0;
  private cur: Transition<P> | null = null;
  private latest: Promise<void> = Promise.resolve();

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
   */
  teleport(p: P, fade: FadeFn, onJump?: () => void): Promise<void> {
    return this.start({ id: 0, kind: 'teleport', target: p, backSteps: 0, jumped: false, onJump }, fade);
  }

  /** Return to the pose before the last teleport (no-op with an empty history). */
  back(fade: FadeFn): Promise<void> {
    const c = this.cur;
    const pending = c && c.kind === 'back' && !c.jumped ? c.backSteps : 0;
    const steps = Math.min(pending + 1, this.stack.length);
    if (steps === 0) return Promise.resolve();
    if (steps === pending) return this.latest; // nothing more to go back to
    return this.start({ id: 0, kind: 'back', target: null, backSteps: steps, jumped: false }, fade);
  }

  private start(tr: Transition<P>, fade: FadeFn): Promise<void> {
    const pr = this.run(tr, fade);
    this.latest = pr;
    return pr;
  }

  private async run(tr: Transition<P>, fade: FadeFn): Promise<void> {
    const id = (tr.id = ++this.gen);
    this.cur = tr;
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
    }
    if (tr.onJump) {
      try { tr.onJump(); } catch (e) { console.error('[controls] onJump failed', e); }
    }

    if (!(await this.animate(0, this.fadeInTime, fade, id))) return this.awaitLatest();
    if (this.cur === tr) this.cur = null;
  }

  /** Resolve when the transition(s) that superseded us have finished. */
  private async awaitLatest(): Promise<void> {
    let p: Promise<void>;
    do { p = this.latest; await p; } while (p !== this.latest);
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
