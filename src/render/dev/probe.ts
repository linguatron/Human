/**
 * Developer probe for the REAL app page (not part of the build: nothing imports it). Load it from
 * the console / browser automation of the dev server:
 *
 *   const P = await import('/src/render/dev/probe.ts');
 *   await P.go('trachea')            place the observer at a point of interest (no fade), apply its
 *                                    recommended layers / x-ray, drive frames until the LOD settles
 *   P.measure()                      render one frame and return pixel statistics (dark / clipped
 *                                    shares, luminance percentiles), optionally of a centre crop
 *   P.clean(true)                    hide the overlay for clean screenshots
 *
 * The animation loop is paused while the probe drives frames (the pane may be hidden: rAF ~1 fps)
 * and restored by P.resume().
 */
import type { App } from '../../app/App';
import type { LayerId, Poi } from '../../anatomy/types';
import { LAYERS } from '../../anatomy/types';

type AnyApp = App;

function app(): AnyApp {
  return (window as unknown as { app: AnyApp }).app;
}

/** App.frame is private: the probe drives it directly. */
function frameAt(a: AnyApp, ts: number): void {
  (a as unknown as { frame(t: number): void }).frame(ts);
}

let t = 0;
let paused = false;

/** Pause the app's own animation loop (frames are driven by the probe). */
export function pause(): void {
  if (paused) return;
  paused = true;
  app().renderer.setAnimationLoop(null);
  t = performance.now();
}

/** Restore the app's animation loop. */
export function resume(): void {
  if (!paused) return;
  paused = false;
  const a = app();
  a.renderer.setAnimationLoop((ts) => frameAt(a, ts));
}

const tick = () => new Promise<void>((r) => setTimeout(r, 0));

/** Drive n frames of dt seconds each (yielding so worker results arrive). */
export async function run(n: number, dt = 1 / 30): Promise<void> {
  pause();
  const a = app();
  for (let i = 0; i < n; i++) {
    t += dt * 1000;
    frameAt(a, t);
    await tick();
  }
}

/** Drive frames until the LOD has nothing pending (and at least `min` frames). */
export async function settle(min = 45, maxMs = 60000): Promise<{ frames: number; ms: number }> {
  pause();
  const a = app();
  const t0 = performance.now();
  let n = 0, quiet = 0;
  while (performance.now() - t0 < maxMs) {
    t += 1000 / 30;
    frameAt(a, t);
    n++;
    await new Promise<void>((r) => setTimeout(r, 4));
    if (a.lod.stats().pending === 0) quiet++;
    else quiet = 0;
    if (n >= min && quiet >= 10) break;
  }
  return { frames: n, ms: Math.round(performance.now() - t0) };
}

export function poi(id: string): Poi {
  const p = app().pois.find((x) => x.id === id);
  if (!p) throw new Error(`no poi ${id}`);
  return p;
}

/** Place the observer at a POI with its recommended layers / x-ray (like App.teleport, no fade). */
export async function go(id: string, opts: { layers?: Partial<Record<LayerId, boolean>>; xray?: boolean; min?: number } = {}): Promise<unknown> {
  const a = app();
  const p = poi(id);
  pause();
  a.controls.setPose({ pos: p.pos, look: p.look, scale: p.scale });
  const layers = { ...(p.layers ?? {}), ...(opts.layers ?? {}) };
  for (const l of LAYERS) if (l in layers) a.state.setLayer(l, !!layers[l]);
  a.state.set('xray', opts.xray ?? p.xray ?? false);
  const s = await settle(opts.min ?? 60);
  const st = a.state;
  return {
    id, ...s, lod: a.lod.stats(), scale: st.effectiveScale, insideness: +st.insideness.toFixed(3),
    wallDist: st.wallDist, region: st.region.label ?? st.region.where,
  };
}

export interface PixelStats {
  w: number; h: number;
  /** Share of near-black pixels (max channel < 12/255). */
  dark: number;
  /** Share of clipped pixels (max channel ≥ 250/255). */
  clipped: number;
  /** Mean / percentiles of sRGB luma (0…255). */
  mean: number; p05: number; p50: number; p95: number;
}

/** Render one frame and measure the drawing buffer (crop: centre fraction of the frame, 1 = all). */
export function measure(crop = 1): PixelStats {
  const a = app();
  pause();
  t += 1000 / 30;
  frameAt(a, t);
  const gl = a.renderer.getContext();
  const W = gl.drawingBufferWidth, H = gl.drawingBufferHeight;
  const cw = Math.max(1, Math.round(W * crop)), ch = Math.max(1, Math.round(H * crop));
  const x0 = Math.round((W - cw) / 2), y0 = Math.round((H - ch) / 2);
  const px = new Uint8Array(cw * ch * 4);
  gl.readPixels(x0, y0, cw, ch, gl.RGBA, gl.UNSIGNED_BYTE, px);
  const hist = new Uint32Array(256);
  let dark = 0, clipped = 0, sum = 0;
  const n = cw * ch;
  for (let i = 0; i < n; i++) {
    const r = px[i * 4], g = px[i * 4 + 1], b = px[i * 4 + 2];
    const m = Math.max(r, g, b);
    if (m < 12) dark++;
    if (m >= 250) clipped++;
    const y = Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b);
    hist[y]++;
    sum += y;
  }
  const pct = (q: number) => {
    let acc = 0;
    for (let i = 0; i < 256; i++) { acc += hist[i]; if (acc >= q * n) return i; }
    return 255;
  };
  const r3 = (v: number) => Math.round(v * 1000) / 1000;
  return { w: cw, h: ch, dark: r3(dark / n), clipped: r3(clipped / n), mean: Math.round(sum / n), p05: pct(0.05), p50: pct(0.5), p95: pct(0.95) };
}

/** Mean sRGB colour of a small window around (u, v) in [0,1]² (v = 0 at the top). */
export function sample(u: number, v: number, r = 3): [number, number, number] {
  const a = app();
  const gl = a.renderer.getContext();
  t += 1000 / 30;
  frameAt(a, t);
  const W = gl.drawingBufferWidth, H = gl.drawingBufferHeight;
  const x = Math.round(u * W) - r, y = Math.round((1 - v) * H) - r, s = 2 * r + 1;
  const px = new Uint8Array(s * s * 4);
  gl.readPixels(x, y, s, s, gl.RGBA, gl.UNSIGNED_BYTE, px);
  const acc = [0, 0, 0];
  for (let i = 0; i < s * s; i++) for (let c = 0; c < 3; c++) acc[c] += px[i * 4 + c];
  return acc.map((v2) => Math.round(v2 / (s * s))) as [number, number, number];
}

/** Hide / show the overlay (clean screenshots). */
export function clean(on = true): void {
  const ui = document.getElementById('ui');
  if (ui) ui.style.display = on ? 'none' : '';
}

/** Render one frame now (so a screenshot shows the current state). */
export function draw(): void {
  pause();
  t += 1000 / 30;
  frameAt(app(), t);
}

let mag: HTMLCanvasElement | null = null;

/**
 * Render one frame and show the crop (u0,v0)–(u1,v1) of it (fractions, v = 0 at the top),
 * enlarged over the whole window (for close-up screenshots). P.magnify() with no args removes it.
 */
export function magnify(u0?: number, v0?: number, u1?: number, v1?: number): void {
  if (u0 === undefined || v0 === undefined || u1 === undefined || v1 === undefined) {
    mag?.remove();
    mag = null;
    return;
  }
  const a = app();
  draw();
  const src = a.renderer.domElement;
  const W = src.width, H = src.height;
  if (!mag) {
    mag = document.createElement('canvas');
    mag.style.cssText = 'position:fixed;inset:0;width:100vw;height:100vh;z-index:99;background:#000';
    document.body.appendChild(mag);
  }
  mag.width = innerWidth;
  mag.height = innerHeight;
  const g = mag.getContext('2d')!;
  g.fillStyle = '#000';
  g.fillRect(0, 0, mag.width, mag.height);
  const sw = (u1 - u0) * W, sh = (v1 - v0) * H;
  const k = Math.min(mag.width / sw, mag.height / sh);
  g.imageSmoothingEnabled = k < 2;
  g.drawImage(src, u0 * W, v0 * H, sw, sh, (mag.width - sw * k) / 2, (mag.height - sh * k) / 2, sw * k, sh * k);
}

// Other agents edit modules all the time: once the probe is loaded, keep the page instead of
// full-reloading on every dependency update (reload manually: location.reload()).
if (import.meta.hot) {
  import.meta.hot.on('vite:beforeFullReload', (p: { path?: string }) => {
    if (!(window as unknown as { __probeLive?: boolean }).__probeLive) p.path = '/__render_probe_no_reload__.html';
  });
}

/**
 * Import the SAME module instance the app uses (Vite appends ?t= to modules updated since the
 * server started; a plain import would create a second instance). e.g. P.mod('/src/render/cavity.ts').
 */
export async function mod(path: string): Promise<unknown> {
  const urls = performance.getEntriesByType('resource').map((e) => e.name).filter((n) => n.includes(path));
  return import(/* @vite-ignore */ urls.pop() ?? path);
}
