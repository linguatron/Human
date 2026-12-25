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
}
const flush = async () => { for (let i = 0; i < 10; i++) await Promise.resolve(); };

type P = { name: string };
function setup() {
  const frames = new FakeFrames();
  const host = { pose: { name: 'start' } as P };
  const tp = new Teleporter<P>({ getPose: () => host.pose, setPose: (p) => { host.pose = p; } }, frames);
  const fades: [number, number | undefined][] = [];
  const fade = (a: number, p?: number) => fades.push([a, p]);
  return { frames, host, tp, fades, fade };
}
/** Run frames until the transition settles; returns the frames run. */
async function run(frames: FakeFrames, ms = 16, max = 1000): Promise<number> {
  let n = 0;
  await flush();
  while (frames.pending > 0 && n < max) { frames.frame(ms); await flush(); n++; }
  return n;
}

describe('teleport arrival', () => {
  it('begin() gets the destination at the start of the fade-out (teleport and back)', async () => {
    const { frames, host, tp, fade } = setup();
    const begun: string[] = [];
    tp.arrival = { begin: (p) => begun.push(`${p.name}@${host.pose.name}`) };
    const done = tp.teleport({ name: 'B' }, fade);
    // called synchronously, before the jump
    expect(begun).toEqual(['B@start']);
    await run(frames);
    await done;
    const back = tp.back(fade);
    expect(begun).toEqual(['B@start', 'start@B']);
    await run(frames);
    await back;
    expect(host.pose.name).toBe('start');
  });

  it('holds full black after the jump until the destination is ready, passing the progress', async () => {
    const { frames, host, tp, fades, fade } = setup();
    let progress = 0;
    tp.arrival = { progress: () => progress };
    const done = tp.teleport({ name: 'B' }, fade);
    // fade-out (0.2 s) and the jump
    for (let i = 0; i < 20; i++) { frames.frame(16); await flush(); }
    expect(host.pose.name).toBe('B');
    expect(tp.fade).toBe(1);
    // waiting: black, with the progress as the second argument
    progress = 0.4;
    for (let i = 0; i < 10; i++) { frames.frame(16); await flush(); }
    expect(tp.fade).toBe(1);
    const held = fades.filter(([a, p]) => a === 1 && p !== undefined);
    expect(held.length).toBeGreaterThan(5);
    expect(held[held.length - 1][1]).toBeCloseTo(0.4, 9);
    // ready: the fade-in starts the next frame
    progress = 1;
    await run(frames);
    await done;
    expect(tp.fade).toBe(0);
    expect(tp.lastHold).toBeGreaterThan(0.1);
    expect(tp.lastHold).toBeLessThan(tp.holdMax);
    // the fade-in itself carries no progress
    expect(fades[fades.length - 1]).toEqual([0, undefined]);
  });

  it('jumped() reports the jump once, at full black, with the new pose set (the exposure snaps)', async () => {
    const { frames, host, tp, fade } = setup();
    const seen: string[] = [];
    tp.arrival = { jumped: () => seen.push(`${host.pose.name}@${tp.fade}`) };
    const done = tp.teleport({ name: 'B' }, fade);
    expect(seen).toEqual([]);
    await run(frames);
    await done;
    expect(seen).toEqual(['B@1']);
    const back = tp.back(fade);
    await run(frames);
    await back;
    expect(seen).toEqual(['B@1', 'start@1']);
  });

  it('holds at least holdMin even when the destination is ready at once (exposure metering)', async () => {
    const { frames, tp, fade } = setup();
    tp.arrival = { progress: () => 1 };
    const done = tp.teleport({ name: 'B' }, fade);
    await run(frames, 16);
    await done;
    expect(tp.lastHold).toBeGreaterThanOrEqual(tp.holdMin);
    expect(tp.lastHold).toBeLessThan(tp.holdMin + 0.05);
  });

  it('fades in after holdMax even when never ready; no hold without hooks', async () => {
    const { frames, tp, fade } = setup();
    tp.arrival = { progress: () => 0.2 };
    const done = tp.teleport({ name: 'B' }, fade);
    const n = await run(frames, 16);
    await done;
    expect(tp.lastHold).toBeGreaterThanOrEqual(tp.holdMax);
    expect(tp.lastHold).toBeLessThan(tp.holdMax + 0.05);
    // 0.2 s out + holdMax + 0.25 s in at 16 ms per frame
    const want = (0.2 + tp.holdMax + 0.25) / 0.016;
    expect(n).toBeGreaterThan(want - 5);
    expect(n).toBeLessThan(want + 8);
    tp.arrival = null;
    const d2 = tp.teleport({ name: 'C' }, fade);
    const n2 = await run(frames, 16);
    await d2;
    expect(tp.lastHold).toBe(0);
    expect(n2).toBeLessThan(35);
  });

  it('a new teleport during the hold supersedes it without a flash', async () => {
    const { frames, host, tp, fades, fade } = setup();
    let ready = false;
    tp.arrival = { progress: () => (ready ? 1 : 0) };
    const first = tp.teleport({ name: 'B' }, fade);
    for (let i = 0; i < 30; i++) { frames.frame(16); await flush(); }
    expect(host.pose.name).toBe('B');
    const mark = fades.length;
    const second = tp.teleport({ name: 'C' }, fade);
    for (let i = 0; i < 5; i++) { frames.frame(16); await flush(); }
    // still black: the overlay never cleared in between
    expect(fades.slice(mark).every(([a]) => a === 1)).toBe(true);
    ready = true;
    await run(frames);
    await Promise.all([first, second]);
    expect(host.pose.name).toBe('C');
    expect(tp.history.map((p) => p.name)).toEqual(['start', 'B']);
    expect(tp.fade).toBe(0);
  });

  it('announces one arrival of two teleports in a row: the second', async () => {
    const { frames, host, tp, fade } = setup();
    tp.arrival = { progress: () => 1 };
    const told: string[] = [];
    // (what App.teleport does with the answer)
    const go = (name: string) => tp.teleport({ name }, fade).then((own) => { if (own) told.push(name); });
    // superseded during its hold, during its fade-out, and not at all
    for (const wait of [20, 4]) {
      const first = go('Трахея');
      for (let i = 0; i < wait; i++) { frames.frame(16); await flush(); }
      const second = go('Лицо');
      await run(frames);
      await Promise.all([first, second]);
      expect(told).toEqual(['Лицо']);
      expect(host.pose.name).toBe('Лицо');
      told.length = 0;
    }
    // «back» takes over just the same
    const trip = go('Трахея');
    for (let i = 0; i < 20; i++) { frames.frame(16); await flush(); }
    void tp.back(fade);
    await run(frames);
    await trip;
    expect(told).toEqual([]);
    const last = go('Трахея');
    await run(frames);
    await last;
    expect(told).toEqual(['Трахея']);
  });

  it('waits longer than holdMax while the view is coarse, up to holdCoarse, and leaves as soon as it is not', async () => {
    const { frames, tp, fade } = setup();
    tp.holdCoarse = 10;
    let progress = 0.4;
    tp.arrival = { progress: () => progress };
    let done = tp.teleport({ name: 'B' }, fade);
    for (let i = 0; i < 250; i++) { frames.frame(16); await flush(); }
    expect(tp.fade).toBe(1);
    // nearly complete: no reason to stay dark for the last details
    progress = 0.93;
    await run(frames);
    await done;
    expect(tp.lastHold).toBeGreaterThan(3.5);
    expect(tp.lastHold).toBeLessThan(4);
    // nearly complete from the start: holdMax, as ever
    done = tp.teleport({ name: 'C' }, fade);
    await run(frames);
    await done;
    expect(tp.lastHold).toBeLessThan(tp.holdMax + 0.05);
    // never: holdCoarse
    progress = 0.2;
    done = tp.teleport({ name: 'D' }, fade);
    await run(frames);
    await done;
    expect(tp.lastHold).toBeGreaterThanOrEqual(10);
    expect(tp.lastHold).toBeLessThan(10.05);
  });
});
