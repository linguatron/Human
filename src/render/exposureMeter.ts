/**
 * Image-based metering for the endoscope lamp (second stage of the auto-exposure, see Lighting).
 *
 * The lamp is first normalised to the distance of the nearest wall (predictive, instant at teleports);
 * what that cannot know is how bright the walls ARE: pale skin of the ear canal or cartilage rings
 * wash out at the irradiance that leaves dark-red myocardium murky. Like a camera, the meter reads
 * the rendered frame back and nudges the lamp so the mean (sRGB) brightness approaches a target,
 * within a limited range and with highlight protection.
 *
 * Non-blocking: every few frames, right after the scene is drawn (Scene.onAfterRender), a few full
 * rows of the drawing buffer are copied into a pixel-pack buffer (WebGL2 PBO) and a fence is
 * inserted; the data is fetched frames later, once the fence has signalled — never stalling the GPU.
 * Without WebGL2 / in tests the meter stays neutral (correction 1).
 */

/** Tunables (exported for tests / live tuning). */
export const METER = {
  /** Mean sRGB brightness (0…255) of the sampled pixels the lamp aims for. */
  target: 88,
  /** Exponent from the sRGB ratio to the exposure change (≈ display gamma, partially). */
  gain: 1.6,
  /** Range of the correction factor. */
  min: 0.3,
  max: 3,
  /**
   * Highlight protection: the 95th percentile of the brightest channel aims no higher than this
   * (expose for the near walls, like an endoscope camera — a dark far end must not push them into
   * clipping).
   */
  highTarget: 236,
  /** Exponent from the highlight ratio to the exposure change (highlights are compressed by ACES). */
  highGain: 2.4,
  /** Rows sampled per measurement and the frame interval between measurements. */
  rows: 12,
  every: 4,
  /** Adaptation time constants (s): brightening, darkening, and right after a snap (teleport). */
  tauUp: 0.7,
  tauDown: 0.35,
  tauFast: 0.07,
  /** How long (s) the fast adaptation lasts after a snap (counted while the meter is active). */
  fastFor: 0.8,
  /**
   * A correction further than this factor from its goal adapts with tauFast as well: the scene
   * changed a lot (e.g. on a first visit the coarse LOD levels, often seen from within an unresolved
   * wall, are several times brighter than the walls that replace them seconds later — the slow
   * adaptation left the view dark for 2–3 s).
   */
  fastRatio: 1.8,
};

export interface MeterSample {
  /** Mean sRGB luma (0…255). */
  mean: number;
  /** 95th percentile of the brightest channel (0…255). */
  high: number;
  /** Share of clipped pixels (max channel ≥ 250). */
  clipped: number;
}

const hist = new Uint32Array(256);

/** Statistics of RGBA8 pixels (tests use it directly). */
export function meterStats(px: Uint8Array, count = px.length >> 2): MeterSample {
  if (!count) return { mean: METER.target, high: METER.highTarget, clipped: 0 };
  hist.fill(0);
  let sum = 0, clipped = 0;
  for (let i = 0; i < count; i++) {
    const r = px[i * 4], g = px[i * 4 + 1], b = px[i * 4 + 2];
    sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const m = r > g ? (r > b ? r : b) : (g > b ? g : b);
    hist[m]++;
    if (m >= 250) clipped++;
  }
  let acc = 0, high = 255;
  const q = 0.95 * count;
  for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= q) { high = v; break; } }
  return { mean: sum / count, high, clipped: clipped / count };
}

/** Correction factor a frame measured with `s` asks for, given the correction it was rendered with. */
export function meterTarget(s: MeterSample, correctionAtCapture: number): number {
  // brighten / darken towards the mean target, but never beyond what keeps the highlights in range
  const byMean = Math.pow(METER.target / Math.max(s.mean, 1), METER.gain);
  const byHigh = Math.pow(METER.highTarget / Math.max(s.high, 1), METER.highGain);
  // one measurement moves at most ~1 stop
  const ratio = Math.min(Math.max(Math.min(byMean, byHigh), 0.5), 2);
  return Math.min(Math.max(correctionAtCapture * ratio, METER.min), METER.max);
}

interface Pending {
  fence: WebGLSync;
  correction: number;
  pixels: number;
}

export class ExposureMeter {
  /** Current correction factor of the lamp (1 = neutral). */
  correction = 1;
  /** Correction the meter is adapting to. */
  goal = 1;
  /** Last measurement (diagnostics). */
  last: MeterSample | null = null;
  private gl: WebGL2RenderingContext | null;
  private pbo: WebGLBuffer | null = null;
  private pboBytes = 0;
  private data = new Uint8Array(0);
  private pending: Pending | null = null;
  private frame = 0;
  private fast = 0;
  private active = false;

  constructor(gl: WebGL2RenderingContext | null) {
    this.gl = gl && typeof (gl as WebGL2RenderingContext).fenceSync === 'function' ? gl : null;
  }

  /** Called right after the scene was drawn into the default framebuffer. */
  capture(): void {
    const gl = this.gl;
    if (!gl || !this.active || this.pending || gl.isContextLost()) return;
    if (++this.frame % METER.every !== 0) return;
    try {
      const W = gl.drawingBufferWidth, H = gl.drawingBufferHeight;
      if (!(W > 0 && H > 0)) return;
      const rows = METER.rows;
      const bytes = W * 4 * rows;
      if (!this.pbo || !gl.isBuffer(this.pbo) || this.pboBytes !== bytes) {
        if (this.pbo) gl.deleteBuffer(this.pbo);
        this.pbo = gl.createBuffer();
        this.pboBytes = bytes;
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
        gl.bufferData(gl.PIXEL_PACK_BUFFER, bytes, gl.STREAM_READ);
      } else {
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
      }
      for (let k = 0; k < rows; k++) {
        // rows spread over the central 90 % of the frame
        const y = Math.min(H - 1, Math.floor(H * (0.05 + 0.9 * (k + 0.5) / rows)));
        gl.readPixels(0, y, W, 1, gl.RGBA, gl.UNSIGNED_BYTE, k * W * 4);
      }
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (fence) this.pending = { fence, correction: this.correction, pixels: W * rows };
    } catch {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      this.pending = null;
    }
  }

  /** Fetch a finished measurement (never waits). */
  private poll(): void {
    const gl = this.gl, p = this.pending;
    if (!gl || !p) return;
    if (gl.isContextLost()) { this.pending = null; this.pbo = null; return; }
    const st = gl.getSyncParameter(p.fence, gl.SYNC_STATUS);
    if (st !== gl.SIGNALED) return;
    gl.deleteSync(p.fence);
    this.pending = null;
    if (this.data.length !== p.pixels * 4) this.data = new Uint8Array(p.pixels * 4);
    try {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, this.pbo);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this.data);
    } catch {
      return;
    } finally {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }
    if (!this.active) return;
    this.last = meterStats(this.data, p.pixels);
    this.goal = meterTarget(this.last, p.correction);
  }

  /**
   * Per frame. `active`: the lamp lights the scene (inside, headlamp on) — otherwise the correction
   * relaxes to 1. `snap`: the view jumped (teleport) — restart from neutral with fast adaptation.
   */
  update(dt: number, active: boolean, snap: boolean): number {
    this.active = active && !!this.gl;
    if (snap) {
      this.fast = METER.fastFor;
      this.goal = this.correction = 1;
      if (this.pending) { this.gl?.deleteSync(this.pending.fence); this.pending = null; }
    }
    this.poll();
    if (!this.active) this.goal = 1;
    const far = Math.abs(Math.log(this.goal / this.correction)) > Math.log(METER.fastRatio);
    const tau = this.fast > 0 || far ? METER.tauFast : this.goal < this.correction ? METER.tauDown : METER.tauUp;
    // the fast window after a snap starts with the first measurements (the lamp fades in first)
    if (this.active) this.fast = Math.max(0, this.fast - dt);
    const k = 1 - Math.exp(-Math.max(dt, 0) / tau);
    this.correction = Math.exp(Math.log(this.correction) + (Math.log(this.goal) - Math.log(this.correction)) * k);
    return this.correction;
  }

  dispose(): void {
    const gl = this.gl;
    if (gl && !gl.isContextLost()) {
      if (this.pending) gl.deleteSync(this.pending.fence);
      if (this.pbo) gl.deleteBuffer(this.pbo);
    }
    this.pending = null;
    this.pbo = null;
    this.gl = null;
  }
}
