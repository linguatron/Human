/**
 * Image-based metering for the endoscope lamp (second stage of the auto-exposure, see Lighting).
 *
 * The lamp is first normalised to the distance of the nearest wall (predictive, instant at teleports);
 * what that cannot know is how bright the walls ARE: pale skin of the ear canal or cartilage rings
 * wash out at the irradiance that leaves dark-red myocardium murky. Like a camera, the meter reads
 * the rendered frame back and nudges the lamp so the mean (sRGB) brightness approaches a target,
 * within a limited range and with highlight protection.
 *
 * Non-blocking: every few frames, right after the scene is drawn (FrameOutput.onOutput), a few full
 * rows of the frame are copied into a pixel-pack buffer (WebGL2 PBO) and a fence is inserted; the
 * data is fetched frames later, once the fence has signalled — never stalling the GPU. Every
 * measurement uses a NEW buffer, deleted once read: Chrome keeps a shadow copy of a READ-usage buffer
 * per fence to serve getBufferSubData without a stall, and a reused buffer (even one read back in
 * between) got "READ-usage buffer was written, then fenced, but written again before being read back"
 * performance warnings — one per measurement. A fresh ~50 KB buffer every 4 frames costs nothing.
 * Without WebGL2 / in tests the meter stays neutral (correction 1).
 */

/** Tunables (exported for tests / live tuning). */
export const METER = {
  /** Mean sRGB brightness (0…255) of the sampled pixels the lamp aims for. */
  target: 88,
  /**
   * A saturated colour reads brighter than its luma (red counts 0.21 there): the excess of its strongest channel
   * over 1.6 × luma adds this share. By luma alone the lamp drove the red lining of an artery to orange and the
   * plum one of a vein to hot pink before the frame was "bright enough".
   */
  vivid: 0.35,
  /**
   * Dark tissue stays darker (the exposure-compensation curve of a camera): beyond a correction of darkFrom the
   * target falls as correction^-darkKeep. Lit to the same brightness as everything else, the liver turned
   * terracotta and the myocardium pale red.
   */
  darkFrom: 1.4,
  darkKeep: 0.3,
  /**
   * … and pale tissue stays paler: the target rises by paleLift where the green channel has more than pale[0] of the
   * strongest one (fully at pale[1]; not for what is grey, pale[2] to pale[3]: no tissue). Dimmed to the same brightness
   * as everything else, the pale lining of the gut and the lymph turned to mud. By colour, not by the correction: the
   * same view can settle at several (how much of it the reach has taken over depends on the way there). Green, as the
   * plum lining of a vein has blue enough to pass for pale.
   */
  paleLift: 0.2,
  pale: [0.51, 0.62, 0.82, 0.94] as [number, number, number, number],
  /** … nor where the brightest twentieth of the picture is at this level (gone at the second): a nerve near the lens burnt out to white. */
  paleHigh: [195, 232] as [number, number],
  /** Exponent from the sRGB ratio to the exposure change (≈ display gamma, partially). */
  gain: 1.6,
  /**
   * Range of the correction factor. The distance normalisation (Lighting) assumes walls seen at an
   * angle; a wall facing the lens across the whole frame (the blind end of a vessel, an alveolar sac, a
   * sinus wall) receives its full irradiance everywhere and needed ≈ ×0.15 — at ×0.3 it stayed at
   * twice the target brightness, a pale washed-out field.
   */
  min: 0.12,
  max: 3,
  /**
   * Highlight protection: the 95th percentile of the brightest channel aims no higher than this
   * (expose for the near walls, like an endoscope camera — a dark far end must not push them into
   * clipping).
   */
  highTarget: 236,
  /**
   * X-ray fade-out: the lamp (correction, Lighting's reach) returns to the plain view's as (blend / blend at the
   * start of the fade)^xrayFadePow. The lamp multiplies the whole frame while the pale opaque wall grows in front
   * of the darker organ behind it: following the blend linearly (1) the frame brightened ×1.5 mid-fade behind
   * the heart, with 2 by ≈ 10 %, with 3 it darkened by ≈ 12 %.
   */
  xrayFadePow: 2,
  /**
   * While the X-ray fades in, and this long (s) after: the fast adaptation at once, without the farHold wait. The
   * see-through view behind a wall is several times darker than the wall the lamp was metered for — a change of
   * the scene by intent, not a glint (the left atrium in «Путь пищи»: mean 22 of 255 for ≈ 0.5 s, back ≈ 1 s later).
   */
  xrayFastFor: 0.4,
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
   * The fast window of a snap is dropped if the meter has not turned on within this long (s): a teleport
   * outside the body (the video's opening shot) left it pending until the camera flew into the first
   * cavity seconds later, and the lamp's exposure jumped there in 0.1 s.
   */
  fastWait: 1.5,
  /**
   * A correction further than this factor from its goal adapts with tauFast as well: the scene
   * changed a lot (e.g. on a first visit the coarse LOD levels, often seen from within an unresolved
   * wall, are several times brighter than the walls that replace them seconds later — the slow
   * adaptation left the view dark for 2–3 s).
   */
  fastRatio: 1.8,
  /**
   * …once the goal has stayed that far for farHold (s), eased in over farRamp (s): the goal follows every
   * measurement (4 frames), and the highlight term jumps with the glints of the wet walls sweeping past —
   * switched on at once, the fast path turned each such swing into a step of the whole frame's brightness in
   * 0.1 s (the «Дыхание» video at the oropharynx, every second or so, and once in a still hold).
   */
  farHold: 0.3,
  farRamp: 0.3,
  /**
   * For this long (s) after the meter turns on without a snap (the camera flew into a cavity: the studio
   * lights faded into the headlamp — at the nostril's vestibule for one) the first correction is not taken
   * as "far": it adapts at tauUp / tauDown, not in a flash of 0.1 s right where the crossfade ends.
   */
  gentleFor: 1.2,
  /**
   * The reach signal (meterPush) grows with the frame's brightness error beyond its band, full at this ratio
   * beyond the band's edge: hovering at the edge (a still view, the breathing walls, glints sweeping past)
   * the on/off signal moved the reach at full speed for a measurement or two — a step of the far walls'
   * brightness every few seconds in the oropharynx's narration (the «Дыхание» video).
   */
  pushSpan: 1.4,
  /** Percentile of the depth-meter distances taken as the far walls of the cavity in view. */
  depthQ: 0.9,
};

export interface MeterSample {
  /** Mean brightness (0…255): sRGB luma, more for a saturated colour (METER.vivid). */
  mean: number;
  /** 95th percentile of the brightest channel (0…255). */
  high: number;
  /** Share of clipped pixels (max channel ≥ 250). */
  clipped: number;
  /** Paleness of the colours: green / strongest channel (METER.pale; not given: as a saturated colour). */
  white?: number;
}

const hist = new Uint32Array(256);

/** Statistics of RGBA8 pixels (tests use it directly). `mean` counts a saturated colour as brighter (METER.vivid). */
export function meterStats(px: Uint8Array, count = px.length >> 2): MeterSample {
  if (!count) return { mean: METER.target, high: METER.highTarget, clipped: 0 };
  hist.fill(0);
  let sum = 0, clipped = 0, green = 0, top = 0;
  for (let i = 0; i < count; i++) {
    const r = px[i * 4], g = px[i * 4 + 1], b = px[i * 4 + 2];
    const y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const m = r > g ? (r > b ? r : b) : (g > b ? g : b);
    sum += m > 1.6 * y ? y + METER.vivid * (m - 1.6 * y) : y;
    hist[m]++;
    top += m;
    green += g;
    if (m >= 250) clipped++;
  }
  let acc = 0, high = 255;
  const q = 0.95 * count;
  for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= q) { high = v; break; } }
  return { mean: sum / count, high, clipped: clipped / count, white: green / Math.max(top, 1) };
}

function smoothstep01(x: number): number {
  const t = x <= 0 ? 0 : x >= 1 ? 1 : x;
  return t * t * (3 - 2 * t);
}

/** Mean brightness aimed for in a frame of the paleness `white`, its highlights at `high`, rendered with correction `c` (METER.darkFrom, METER.pale). */
export function meterAim(c: number, white = 0, high = 0): number {
  const [a, b, d, e] = METER.pale, [f, g] = METER.paleHigh;
  const pale = smoothstep01((white - a) / (b - a)) * (1 - smoothstep01((white - d) / (e - d))) * (1 - smoothstep01((high - f) / (g - f)));
  // (a high correction says dark tissue only where the colour does not say pale)
  return METER.target * (1 + METER.paleLift * pale) * Math.pow(Math.max(c / METER.darkFrom, 1), -METER.darkKeep * (1 - pale));
}

/** Correction factor a frame measured with `s` asks for, given the correction it was rendered with. */
export function meterTarget(s: MeterSample, correctionAtCapture: number): number {
  // brighten / darken towards the mean target, but never beyond what keeps the highlights in range
  const byMean = Math.pow(meterAim(correctionAtCapture, s.white, s.high) / Math.max(s.mean, 1), METER.gain);
  const byHigh = Math.pow(METER.highTarget / Math.max(s.high, 1), METER.highGain);
  // one measurement moves at most ~1 stop
  const ratio = Math.min(Math.max(Math.min(byMean, byHigh), 0.5), 2);
  return Math.min(Math.max(correctionAtCapture * ratio, METER.min), METER.max);
}

/**
 * Whether the lamp's reach compensation (Lighting, LIGHT.reach*) should grow (+1), shrink (−1) or
 * hold (0) for a frame measured with `s` and rendered with correction `c`: grow while the frame is
 * darker than the target although the lamp cannot get brighter (the highlights of the near walls
 * are at their limit, or the correction at its maximum) — the far part of the view is out of
 * reach —, shrink while it is brighter than the target. Monotone (more reach → brighter frame), so
 * it settles instead of pumping. The signal (−1…1) grows with the error beyond the band (METER.pushSpan).
 */
export function meterPush(s: MeterSample, c: number): number {
  const byMean = Math.pow(meterAim(c, s.white, s.high) / Math.max(s.mean, 1), METER.gain);
  const byHigh = Math.pow(METER.highTarget / Math.max(s.high, 1), METER.highGain);
  const span = Math.log(METER.pushSpan);
  if (byMean > 1.15 && (byHigh < byMean * 0.9 || c >= METER.max * 0.97)) return Math.min(1, Math.log(byMean / 1.15) / span);
  if (byMean < 0.9) return -Math.min(1, Math.log(0.9 / byMean) / span);
  return 0;
}

/** Distances of the depth meter (output.ts), central region of the frame. */
export interface DepthSample {
  /** Percentiles of the distance to the drawn surfaces (m). */
  p10: number;
  p50: number;
  /** METER.depthQ percentile: the far walls of the cavity in view (m). */
  far: number;
  /** Share of the samples where nothing was drawn (background). */
  open: number;
}

/** Central region of the depth grid used for the statistics (fraction of the frame cut at each side). */
const DEPTH_BORDER = 0.05;

/** Statistics of a depth-meter grid (RGBA8 texels, w × h; output.ts decodeDepthTexel). */
export function depthStats(px: Uint8Array, offset: number, w: number, h: number, decode: (r: number, g: number, b: number) => number): DepthSample | null {
  const d: number[] = [];
  let open = 0, n = 0;
  const x0 = Math.floor(w * DEPTH_BORDER), x1 = w - x0, y0 = Math.floor(h * DEPTH_BORDER), y1 = h - y0;
  for (let y = y0; y < y1; y++)
    for (let x = x0; x < x1; x++) {
      const o = offset + (y * w + x) * 4;
      const v = decode(px[o], px[o + 1], px[o + 2]);
      n++;
      if (Number.isFinite(v)) d.push(v); else open++;
    }
  if (!d.length) return null;
  d.sort((a, b) => a - b);
  const q = (f: number) => d[Math.min(d.length - 1, Math.floor(f * d.length))];
  return { p10: q(0.1), p50: q(0.5), far: q(METER.depthQ), open: open / Math.max(n, 1) };
}

/** Where the depth grid of a frame can be read (FrameOutput). */
export interface DepthGridSource {
  /** Bind the depth grid for reading; its size, or null when there is none this frame. */
  bindDepthGrid(): { w: number; h: number } | null;
  /** Bind the canvas again. */
  bindCanvas(): void;
}

interface Pending {
  fence: WebGLSync;
  /** The pixel-pack buffer of this measurement (deleted once read). */
  pbo: WebGLBuffer;
  correction: number;
  pixels: number;
  /** Depth grid read after the rows (0 × 0: none). */
  gridW: number;
  gridH: number;
}

export class ExposureMeter {
  /** Current correction factor of the lamp (1 = neutral). */
  correction = 1;
  /** Correction the meter is adapting to. */
  goal = 1;
  /** Last measurement (diagnostics). */
  last: MeterSample | null = null;
  /** Reach compensation wanted by the last measurement (meterPush; 0 while inactive). */
  push = 0;
  /** Last depth-meter statistics (null: none yet / no depth grid). */
  depth: DepthSample | null = null;
  /** Decoder of the depth-grid texels (set by Lighting: output.ts decodeDepthTexel). */
  decodeDepth: ((r: number, g: number, b: number) => number) | null = null;
  private gl: WebGL2RenderingContext | null;
  private data = new Uint8Array(0);
  private pending: Pending | null = null;
  private frame = 0;
  private fast = 0;
  private active = false;
  /** Time (s) since the meter turned on (0 while off); a snap counts as long ago (the fast path applies). */
  private onFor = 0;
  /** Time (s) since the last snap. */
  private sinceSnap = Infinity;
  /** Time (s) the goal has been further than fastRatio from the correction (builds while far, decays while not). */
  private farT = 0;
  /** Correction of the plain view (no X-ray): the X-ray fades back out to it (update()'s `xray`). */
  private plain = 1;
  private xrayLast = 0;
  /** Time (s) left of the fast adaptation of an X-ray fade-in (METER.xrayFastFor). */
  private xrayFast = 0;
  /** Where the X-ray began to fade out: its blend and the correction then (null: not fading out). */
  private fadeOut: { blend: number; correction: number } | null = null;

  constructor(gl: WebGL2RenderingContext | null) {
    this.gl = gl && typeof (gl as WebGL2RenderingContext).fenceSync === 'function' ? gl : null;
  }

  /**
   * Called right after the frame reached the canvas (canvas bound). `grid`: the frame's depth meter,
   * read back together with the rows.
   */
  capture(grid?: DepthGridSource | null): void {
    const gl = this.gl;
    if (!gl || !this.active || this.pending || gl.isContextLost()) return;
    if (++this.frame % METER.every !== 0) return;
    let pbo: WebGLBuffer | null = null;
    try {
      const W = gl.drawingBufferWidth, H = gl.drawingBufferHeight;
      if (!(W > 0 && H > 0)) return;
      const rows = METER.rows;
      pbo = gl.createBuffer();
      if (!pbo) return;
      const g = (this.decodeDepth && grid?.bindDepthGrid()) || null;
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, pbo);
      gl.bufferData(gl.PIXEL_PACK_BUFFER, W * 4 * rows + (g ? g.w * g.h * 4 : 0), gl.STREAM_READ);
      if (g) {
        gl.readPixels(0, 0, g.w, g.h, gl.RGBA, gl.UNSIGNED_BYTE, W * 4 * rows);
        grid!.bindCanvas();
      }
      for (let k = 0; k < rows; k++) {
        // rows spread over the central 90 % of the frame
        const y = Math.min(H - 1, Math.floor(H * (0.05 + 0.9 * (k + 0.5) / rows)));
        gl.readPixels(0, y, W, 1, gl.RGBA, gl.UNSIGNED_BYTE, k * W * 4);
      }
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      const fence = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      if (fence) {
        this.pending = { fence, pbo, correction: this.correction, pixels: W * rows, gridW: g?.w ?? 0, gridH: g?.h ?? 0 };
        pbo = null;
      }
    } catch {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      this.pending = null;
    } finally {
      if (pbo) gl.deleteBuffer(pbo);
    }
  }

  /** Drop a measurement (its fence and buffer). */
  private discard(p: Pending): void {
    const gl = this.gl;
    if (!gl || gl.isContextLost()) return;
    gl.deleteSync(p.fence);
    gl.deleteBuffer(p.pbo);
  }

  /** Fetch a finished measurement (never waits). */
  private poll(): void {
    const gl = this.gl, p = this.pending;
    if (!gl || !p) return;
    if (gl.isContextLost()) { this.pending = null; return; }
    const st = gl.getSyncParameter(p.fence, gl.SYNC_STATUS);
    if (st !== gl.SIGNALED) return;
    gl.deleteSync(p.fence);
    this.pending = null;
    const bytes = (p.pixels + p.gridW * p.gridH) * 4;
    if (this.data.length !== bytes) this.data = new Uint8Array(bytes);
    try {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, p.pbo);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, this.data);
    } catch {
      return;
    } finally {
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      gl.deleteBuffer(p.pbo);
    }
    if (p.gridW && this.decodeDepth) this.depth = depthStats(this.data, p.pixels * 4, p.gridW, p.gridH, this.decodeDepth);
    if (!this.active) return;
    this.last = meterStats(this.data, p.pixels);
    // (through the see-through body the bones and the studio are pale, not the tissue)
    if (this.xrayLast > 0) this.last.white = 0;
    this.goal = meterTarget(this.last, p.correction);
    this.push = meterPush(this.last, p.correction);
  }

  /**
   * Per frame. `active`: the lamp lights the scene (inside, headlamp on) — otherwise the correction
   * relaxes to 1. `snap`: the view jumped (teleport) — restart from neutral with fast adaptation.
   * `xray`: the X-ray blend of the body (0…1). The X-ray view is dark (the body at a few % opacity, its
   * light at 55 %), so the meter pushes the lamp up — to its maximum behind the heart. Fading back out,
   * the opaque wall came back under that lamp: a washed-out flash for ≈ 0.5 s until the meter caught up
   * (the «Путь пищи» video). Fading out, the correction returns to the plain view's along with the fade.
   */
  update(dt: number, active: boolean, snap: boolean, xray = 0): number {
    const before = this.correction;
    this.active = active && !!this.gl;
    this.onFor = this.active ? this.onFor + Math.max(dt, 0) : 0;
    this.sinceSnap += Math.max(dt, 0);
    if (!this.active && this.sinceSnap > METER.fastWait) this.fast = 0;
    if (snap) {
      this.sinceSnap = 0;
      this.onFor = Infinity;
      this.fast = METER.fastFor;
      this.goal = this.correction = 1;
      if (this.pending) { this.discard(this.pending); this.pending = null; }
      this.depth = null;
      this.push = 0;
    }
    this.poll();
    if (!this.active) { this.goal = 1; this.push = 0; }
    const far = this.onFor > METER.gentleFor && Math.abs(Math.log(this.goal / this.correction)) > Math.log(METER.fastRatio);
    // (decays as fast as it builds: a big change adapts over several measurements, each asking ≤ 2×, and the
    // gap dips under fastRatio between them — it must not restart the hold every time)
    this.farT = far ? Math.min(this.farT + Math.max(dt, 0), METER.farHold + METER.farRamp) : Math.max(0, this.farT - Math.max(dt, 0));
    // a lasting big change speeds up gradually (log-blend of the time constants), a short swing not at all
    const base = this.goal < this.correction ? METER.tauDown : METER.tauUp;
    this.xrayFast = xray > this.xrayLast ? METER.xrayFastFor : Math.max(0, this.xrayFast - Math.max(dt, 0));
    const sf = this.fast > 0 || this.xrayFast > 0 ? 1 : smoothstep01((this.farT - METER.farHold) / METER.farRamp);
    const tau = sf >= 1 ? METER.tauFast : sf <= 0 ? base : Math.exp(Math.log(base) + (Math.log(METER.tauFast) - Math.log(base)) * sf);
    // the fast window after a snap starts with the first measurements (the lamp fades in first)
    if (this.active) this.fast = Math.max(0, this.fast - dt);
    const k = 1 - Math.exp(-Math.max(dt, 0) / tau);
    this.correction = Math.exp(Math.log(this.correction) + (Math.log(this.goal) - Math.log(this.correction)) * k);
    if (snap) this.plain = 1;
    if (xray <= 0) {
      // the plain view (again): straight back to its correction if an X-ray just ended
      if (this.xrayLast > 0) { this.correction = this.goal = this.plain; this.push = 0; }
      this.fadeOut = null;
      this.plain = this.correction;
    } else if (xray < this.xrayLast) {
      const f = this.fadeOut ?? (this.fadeOut = { blend: this.xrayLast, correction: before });
      const w = Math.pow(Math.min(1, xray / Math.max(f.blend, 1e-6)), METER.xrayFadePow);
      this.correction = this.goal = Math.exp(Math.log(this.plain) + (Math.log(f.correction) - Math.log(this.plain)) * w);
      this.push = 0;
    } else this.fadeOut = null;
    this.xrayLast = Math.max(0, xray);
    return this.correction;
  }

  dispose(): void {
    const gl = this.gl;
    if (gl && this.pending) this.discard(this.pending);
    this.pending = null;
    this.gl = null;
  }
}
