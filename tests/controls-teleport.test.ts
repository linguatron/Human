import { describe, it, expect } from 'vitest';
import { Teleporter, type FrameScheduler } from '../src/controls/Teleporter';

/** Deterministic frame clock: frame(ms) advances time and runs the callbacks queued so far. */
class FakeFrames implements FrameScheduler {
  t = 0;
  private q: (() => void)[] = [];
  raf(cb: () => void): void { this.q.push(cb); }
  now(): number { return this.t; }
  frame(ms = 16): void {
    this.t += ms;
    const q = this.q;
    this.q = [];
    for (const cb of q) cb();
  }
  get pending(): number { return this.q.length; }
  /** Run frames (flushing microtasks between them) until nothing is scheduled. */
  async runAll(ms = 16, max = 500): Promise<number> {
    let n = 0;
    await flush();
    while (this.pending > 0 && n < max) { this.frame(ms); await flush(); n++; }
    return n;
  }
}
const flush = async () => { for (let i = 0; i < 10; i++) await Promise.resolve(); };

type P = { name: string };
function setup() {
  const frames = new FakeFrames();
  const host = { pose: { name: 'start' } as P, sets: [] as string[] };
  const tp = new Teleporter<P>({ getPose: () => host.pose, setPose: (p) => { host.pose = p; host.sets.push(p.name); } }, frames);
  const alphas: number[] = [];
  const fade = (a: number) => alphas.push(a);
  return { frames, host, tp, alphas, fade };
}

describe('teleport', () => {
  it('fades out over 0.2 s, jumps, fades in over 0.25 s', async () => {
    const { frames, host, tp, alphas, fade } = setup();
    const done = tp.teleport({ name: 'B' }, fade);
    expect(tp.busy).toBe(true);
    const frameCount = await frames.runAll(10);
    await done;
    expect(host.pose.name).toBe('B');
    expect(host.sets).toEqual(['B']);
    expect(frameCount).toBeGreaterThanOrEqual(44);
    expect(frameCount).toBeLessThanOrEqual(48);
    // 0 → 1 → 0, monotonic in each phase
    const peak = alphas.indexOf(1);
    expect(peak).toBeGreaterThan(15);
    for (let i = 1; i <= peak; i++) expect(alphas[i]).toBeGreaterThanOrEqual(alphas[i - 1]);
    for (let i = peak + 1; i < alphas.length; i++) expect(alphas[i]).toBeLessThanOrEqual(alphas[i - 1]);
    expect(alphas[alphas.length - 1]).toBe(0);
    expect(tp.busy).toBe(false);
    expect(tp.history.map((p) => p.name)).toEqual(['start']);
  });

  it('onJump runs once, at full black, right after the jump', async () => {
    const { frames, host, tp, alphas, fade } = setup();
    const seen: { alpha: number; pose: string }[] = [];
    const p = tp.teleport({ name: 'B' }, fade, () => seen.push({ alpha: alphas[alphas.length - 1], pose: host.pose.name }));
    await frames.runAll();
    await p;
    expect(seen).toEqual([{ alpha: 1, pose: 'B' }]);
  });

  it('back() returns along the history and is a no-op when empty', async () => {
    const { frames, host, tp, fade } = setup();
    for (const n of ['B', 'C', 'D']) { const p = tp.teleport({ name: n }, fade); await frames.runAll(); await p; }
    expect(tp.history.map((p) => p.name)).toEqual(['start', 'B', 'C']);
    let p = tp.back(fade); await frames.runAll(); await p;
    expect(host.pose.name).toBe('C');
    p = tp.back(fade); await frames.runAll(); await p;
    p = tp.back(fade); await frames.runAll(); await p;
    expect(host.pose.name).toBe('start');
    expect(tp.canGoBack).toBe(false);
    const sets = host.sets.length;
    p = tp.back(fade);
    expect(frames.pending).toBe(0);
    await p;
    expect(host.sets.length).toBe(sets);
  });

  it('keeps at most 30 history entries', async () => {
    const { frames, tp, fade } = setup();
    tp.fadeOutTime = tp.fadeInTime = 0;
    for (let i = 0; i < 40; i++) { const p = tp.teleport({ name: `p${i}` }, fade); await frames.runAll(); await p; }
    expect(tp.history.length).toBe(30);
    expect(tp.history[29].name).toBe('p38');
    expect(tp.history[0].name).toBe('p9');
  });

  it('a new teleport supersedes a running one without a flash; both promises resolve', async () => {
    const { frames, host, tp, alphas, fade } = setup();
    let firstDone = false;
    const a = tp.teleport({ name: 'B' }, fade).then(() => { firstDone = true; });
    for (let i = 0; i < 5; i++) { frames.frame(16); await flush(); }
    const mid = alphas[alphas.length - 1];
    expect(mid).toBeGreaterThan(0);
    expect(mid).toBeLessThan(1);
    const b = tp.teleport({ name: 'C' }, fade);
    frames.frame(16); await flush();
    frames.frame(16); await flush();
    // continues from the current alpha (no drop to 0)
    expect(alphas[alphas.length - 1]).toBeGreaterThanOrEqual(mid);
    expect(firstDone).toBe(false);
    await frames.runAll();
    await Promise.all([a, b]);
    expect(firstDone).toBe(true);
    expect(host.sets).toEqual(['C']); // B was never visited
    expect(tp.history.map((p) => p.name)).toEqual(['start']);
    expect(tp.fade).toBe(0);
  });

  it('two quick back presses go back two steps', async () => {
    const { frames, host, tp, fade } = setup();
    tp.fadeOutTime = tp.fadeInTime = 0;
    for (const n of ['B', 'C']) { const p = tp.teleport({ name: n }, fade); await frames.runAll(); await p; }
    tp.fadeOutTime = 0.2; tp.fadeInTime = 0.25;
    const p1 = tp.back(fade);
    frames.frame(16); await flush();
    const p2 = tp.back(fade);
    const p3 = tp.back(fade); // nothing further to go back to beyond 'start'
    await frames.runAll();
    await Promise.all([p1, p2, p3]);
    expect(host.pose.name).toBe('start');
    expect(tp.canGoBack).toBe(false);
  });

  it('a failing setPose does not leave the screen black', async () => {
    const frames = new FakeFrames();
    const tp = new Teleporter<P>({ getPose: () => ({ name: 'x' }), setPose: () => { throw new Error('boom'); } }, frames);
    const alphas: number[] = [];
    const orig = console.error;
    console.error = () => {};
    try {
      const p = tp.teleport({ name: 'y' }, (a) => alphas.push(a));
      await frames.runAll();
      await p;
    } finally { console.error = orig; }
    expect(alphas[alphas.length - 1]).toBe(0);
  });
});
