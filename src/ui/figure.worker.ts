/** Runs the loading picture (figure.ts) off the main thread on a transferred canvas. */
import { Figure, type FigureState } from './figure';

export type FigureMessage =
  | { type: 'init'; canvas: OffscreenCanvas; url: string; w: number; h: number; dpr: number; state: FigureState }
  | { type: 'size'; w: number; h: number; dpr: number }
  | { type: 'state'; state: FigureState }
  | { type: 'stop' };

let fig: Figure | null = null;
let size = { w: 1, h: 1, dpr: 1 };
let state: FigureState = { progress: 0, settle: false, still: false };
let stopped = false;

const frame = (t: number): void => {
  if (stopped || !fig) return;
  fig.render(t / 1000, size.w, size.h, size.dpr, state);
  self.requestAnimationFrame(frame);
};

self.onmessage = async (e: MessageEvent<FigureMessage>) => {
  const m = e.data;
  if (m.type === 'size') size = m;
  else if (m.type === 'state') state = m.state;
  else if (m.type === 'stop') { stopped = true; fig?.dispose(); self.close(); }
  else {
    size = m;
    state = m.state;
    try {
      const r = await fetch(m.url);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const data = await r.arrayBuffer();
      if (stopped) return;
      fig = new Figure(m.canvas, data);
      self.postMessage('ready');
      self.requestAnimationFrame(frame);
    } catch (err) {
      console.warn('[loading] the picture is unavailable:', err);
    }
  }
};
