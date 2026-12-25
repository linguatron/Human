/**
 * The picture of the loading screen: the atlas' own body as a cloud of light points (public/ui/figure.bin,
 * tools/figure.ts) with its heart beating, and an ECG trace that runs from the left edge of the screen to the
 * heart with the progress; the arteries light up outwards from the heart as far as the loading has come.
 *
 * Plain WebGL2 on any canvas, so it runs in a worker (figure.worker.ts): the picture stays fluid while the main
 * thread decodes the scan and builds the anatomy. ≈ 16 500 point sprites, three small programs, no textures.
 */
import { FIGURE_BOX, FIGURE_KINDS } from './figureFormat';
import { frontPose } from './frontCamera';

export interface FigureState {
  /** Loading progress 0…1 (smoothed here). */
  progress: number;
  /** The loading is over: the swing settles into the title's first pose, the trace reaches the heart. */
  settle: boolean;
  /** No motion (prefers-reduced-motion). */
  still: boolean;
}

/** Seconds from `settle` until the figure stands in the title's pose. */
export const FIGURE_SETTLE = 1.1;

const FULL_VS = `#version 300 es
const vec2 P[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
void main() { gl_Position = vec4(P[gl_VertexID], 0.0, 1.0); }`;

/** Backdrop and trace in one pass: a gradient with a soft light behind the chest, dithered against banding. */
const BACK_FS = `#version 300 es
precision highp float;
uniform vec2 uRes;
uniform vec2 uHeartPx;
uniform float uDpr, uProgress, uBeat, uTime, uAmp, uFlash, uIn;
out vec4 o;
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
// one cardiac cycle: P, Q, R, S, T
float ecg(float x) {
  x = fract(x);
  float g = 0.0;
  g += 0.13 * exp(-pow((x - 0.18) / 0.028, 2.0));
  g -= 0.10 * exp(-pow((x - 0.283) / 0.0085, 2.0));
  g += 1.00 * exp(-pow((x - 0.305) / 0.0105, 2.0));
  g -= 0.24 * exp(-pow((x - 0.330) / 0.0100, 2.0));
  g += 0.24 * exp(-pow((x - 0.52) / 0.045, 2.0));
  return g;
}
float curve(float x) {
  float env = smoothstep(0.0, 90.0 * uDpr, x) * smoothstep(0.0, 110.0 * uDpr, uHeartPx.x - x);
  return uHeartPx.y + uAmp * env * ecg((x - uHeartPx.x) / (uAmp * 4.6) + 0.94);
}
void main() {
  vec2 p = gl_FragCoord.xy;
  vec2 uv = p / uRes;
  float up = smoothstep(0.0, 1.0, uv.y);
  vec3 c = mix(vec3(0.030, 0.034, 0.043), vec3(0.070, 0.086, 0.110), up);
  float r = length((p - vec2(uHeartPx.x, uRes.y * 0.52)) / vec2(uRes.y * 0.62));
  c += vec3(0.050, 0.064, 0.078) * exp(-r * r * 2.2) * uIn;
  float rh = length(p - uHeartPx) / uRes.y;
  c += vec3(0.150, 0.030, 0.024) * exp(-rh * rh * 26.0) * (0.45 + 0.75 * uBeat + 2.2 * uFlash) * uIn;
  vec2 q = uv - 0.5;
  c *= 1.0 - 0.55 * smoothstep(0.35, 0.95, length(q * vec2(1.0, 1.15)) * 1.25);

  // the trace: distance to the curve through short chords around this column
  float w = 1.15 * uDpr;
  if (p.x < uHeartPx.x + 4.0 * uDpr && abs(p.y - uHeartPx.y) < uAmp * 1.5) {
    float st = 1.25 * uDpr, dmin = 1e9;
    vec2 a = vec2(p.x - 7.0 * st, 0.0); a.y = curve(a.x);
    for (int i = 1; i <= 14; i++) {
      vec2 b = vec2(p.x + (float(i) - 7.0) * st, 0.0); b.y = curve(b.x);
      vec2 ab = b - a, ap = p - a;
      dmin = min(dmin, length(ap - ab * clamp(dot(ap, ab) / dot(ab, ab), 0.0, 1.0)));
      a = b;
    }
    float tip = uProgress * uHeartPx.x;
    float on = 1.0 - smoothstep(tip - 1.5 * uDpr, tip + 1.5 * uDpr, p.x);
    float back = (tip - p.x) / (uRes.y * 0.55);
    float glow = 0.42 + 0.58 * exp(-max(back, 0.0) * 1.7);
    float line = smoothstep(w, 0.25 * w, dmin - 0.35 * uDpr);
    float fade = smoothstep(0.0, uHeartPx.x * 0.16, p.x);
    vec3 red = vec3(1.0, 0.36, 0.30);
    c += on * fade * (line * mix(red, vec3(1.0, 0.86, 0.82), 0.35 * glow) * glow + red * 0.16 * glow * exp(-dmin / (7.0 * uDpr)));
    c += (1.0 - on) * fade * smoothstep(1.1 * uDpr, 0.2 * uDpr, abs(p.y - uHeartPx.y)) * vec3(0.10, 0.11, 0.13);
    vec2 t = vec2(tip, curve(tip));
    float dt = length(p - t) / uDpr;
    float live = 1.0 - smoothstep(0.985, 1.0, uProgress);
    c += live * (vec3(1.0, 0.92, 0.88) * smoothstep(2.9, 1.7, dt) + red * 0.55 * exp(-dt / 6.5)) * step(0.004, uProgress);
  }
  c *= 0.25 + 0.75 * uIn;
  c += (hash(p + fract(uTime) * 61.0) - 0.5) / 160.0;
  o = vec4(max(c, 0.0), 1.0);
}`;

const POINT_VS = `#version 300 es
layout(location = 0) in vec3 aP;
layout(location = 1) in vec2 aN;
uniform mat4 uVP;
uniform vec3 uEye, uHeart, uLo, uSize, uCol;
uniform float uPx, uR, uTime, uReach, uBeat, uPulse, uGlow, uIn, uFlash;
uniform int uKind;
out vec3 vCol;
float hash(float n) { return fract(sin(n * 12.9898) * 43758.5453); }
void main() {
  vec3 p = uLo + aP * uSize;
  vec2 e = aN * 2.0 - 1.0;
  vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
  if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
  n = normalize(n);
  float rnd = hash(float(gl_VertexID) + 1.0);
  float d = distance(p, uHeart);
  if (uKind == 1) p += (p - uHeart) * (0.07 * uBeat);
  vec3 v = uEye - p;
  float dist = length(v);
  float f = dot(n, v / dist);
  float k;
  if (uKind == 0) {
    // the skin: an X-ray shell, bright where it turns away from the eye
    float rim = pow(1.0 - abs(f), 2.4);
    k = (0.17 + 1.25 * rim) * (f > 0.0 ? 1.0 : 0.42);
    float scan = mod(uTime * 0.16, 1.5) * 2.0 - 0.3;
    k *= 1.0 + 1.6 * exp(-pow((p.y - scan) / 0.035, 2.0));
    k *= 0.75 + 0.5 * rnd;
  } else if (uKind == 1) {
    k = (0.55 + 0.45 * max(f, 0.0)) * (0.65 + 0.6 * uBeat + 0.9 * uFlash);
  } else if (uKind == 4) {
    float tw = sin(uTime * (0.8 + 2.4 * rnd) + 40.0 * rnd);
    k = (0.16 + 0.34 * pow(1.0 - abs(f), 1.5)) * (0.8 + 0.9 * smoothstep(0.86, 1.0, tw));
  } else {
    // the vessels: dark until the loading has reached them; each beat sends a wave of light outwards
    float lit = 1.0 - smoothstep(uReach - 0.10, uReach + 0.02, d);
    float front = exp(-pow((d - uPulse * 1.9) / 0.075, 2.0)) * exp(-d * 0.8);
    float edge = exp(-pow((d - uReach) / 0.03, 2.0)) * step(uReach, 1.45);
    k = 0.05 + lit * (uKind == 2 ? 0.50 : 0.30) * (0.6 + 0.4 * max(f, 0.0)) + lit * front * (uKind == 2 ? 1.5 : 0.35) + edge * 0.6 + 0.5 * uFlash * lit;
  }
  k *= smoothstep(0.0, 1.0, uIn * 1.7 - 0.7 * rnd);
  float px = uPx * uR / dist;
  gl_Position = uVP * vec4(p, 1.0);
  gl_PointSize = max(px, 1.2) * uGlow;
  vCol = uCol * k * min(1.0, px / 1.2) * (uGlow > 1.0 ? 0.045 : 1.0);
}`;

const POINT_FS = `#version 300 es
precision mediump float;
in vec3 vCol;
out vec4 o;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  float r = dot(q, q);
  if (r > 1.0) discard;
  float a = 1.0 - r;
  o = vec4(vCol * a * a, 0.0);
}`;

/** Per kind: colour, radius (m), glow pass (size factor, 0: none). Order: FIGURE_KINDS. */
const LOOK: readonly { c: readonly [number, number, number]; r: number; glow: number }[] = [
  { c: [0.60, 0.77, 0.94], r: 0.0050, glow: 0 },
  { c: [1.00, 0.30, 0.24], r: 0.0040, glow: 7 },
  { c: [1.00, 0.34, 0.27], r: 0.0044, glow: 6 },
  { c: [0.38, 0.50, 0.86], r: 0.0040, glow: 0 },
  { c: [0.96, 0.86, 0.72], r: 0.0040, glow: 0 },
];

/** Seconds between two beats of the picture's heart (≈ 60 / min, calm). */
const BEAT = 1.02;

export class Figure {
  private readonly gl: WebGL2RenderingContext;
  private readonly back: WebGLProgram;
  private readonly points: WebGLProgram;
  private readonly uniforms = new Map<string, WebGLUniformLocation | null>();
  private readonly counts: number[];
  private readonly heart: [number, number, number] = [0, 0, 0];
  private p = 0;
  private t = 0;
  private born = -1;
  private settleT = -1;
  private last = -1;

  constructor(private readonly canvas: HTMLCanvasElement | OffscreenCanvas, data: ArrayBuffer) {
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, powerPreference: 'low-power' }) as WebGL2RenderingContext | null;
    if (!gl) throw new Error('no WebGL2');
    this.gl = gl;
    this.back = this.program(FULL_VS, BACK_FS);
    this.points = this.program(POINT_VS, POINT_FS);
    this.counts = [...new Uint16Array(data, 0, FIGURE_KINDS.length)];
    const h0 = this.counts[0], h1 = h0 + this.counts[1];
    const u = new DataView(data, 16);
    for (let i = h0; i < h1; i++) for (let a = 0; a < 3; a++) {
      const [lo, hi] = FIGURE_BOX[a];
      this.heart[a] += (lo + (u.getUint16(i * 8 + a * 2, true) / 65535) * (hi - lo)) / (h1 - h0);
    }
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(data, 16), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.UNSIGNED_SHORT, true, 8, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.UNSIGNED_BYTE, true, 8, 6);
    gl.disable(gl.DEPTH_TEST);
    gl.blendFunc(gl.ONE, gl.ONE);
  }

  private program(vs: string, fs: string): WebGLProgram {
    const gl = this.gl, pr = gl.createProgram()!;
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]] as const) {
      const sh = gl.createShader(type)!;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      gl.attachShader(pr, sh);
    }
    gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) {
      throw new Error(`figure: ${gl.getProgramInfoLog(pr)} ${gl.getAttachedShaders(pr)?.map((s) => gl.getShaderInfoLog(s)).join(' ')}`);
    }
    return pr;
  }

  private u(pr: WebGLProgram, name: string): WebGLUniformLocation | null {
    const key = (pr === this.back ? 'b.' : 'p.') + name;
    let l = this.uniforms.get(key);
    if (l === undefined) this.uniforms.set(key, (l = this.gl.getUniformLocation(pr, name)));
    return l;
  }

  /** Draw at `now` (s). `w`, `h`: CSS pixels of the canvas. */
  render(now: number, w: number, h: number, dpr: number, st: Readonly<FigureState>): void {
    const gl = this.gl, c = this.canvas;
    const W = Math.max(2, Math.round(w * dpr)), H = Math.max(2, Math.round(h * dpr));
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    const dt = this.last < 0 ? 0 : Math.min(0.1, now - this.last);
    this.last = now;
    if (this.born < 0) this.born = now;
    if (!st.still) this.t += dt;
    const goal = st.settle ? 1 : Math.min(0.985, st.progress);
    // (the trace never jumps: it runs after the reported progress)
    this.p += (goal - this.p) * (1 - Math.exp(-dt * (st.settle ? 6.5 : 2.4)));
    if (st.settle && this.settleT < 0) this.settleT = now;
    const settled = this.settleT < 0 ? 0 : Math.min(1, (now - this.settleT) / FIGURE_SETTLE);
    const ease = settled * settled * (3 - 2 * settled);
    const intro = st.still ? 1 : Math.min(1, (now - this.born) / 1.6);

    // camera: a wider and quicker swing than the title's, ending in its first pose
    const swing = st.still ? 0 : 0.85 * Math.sin((this.t * 2 * Math.PI) / 26) * (1 - ease);
    const pose = frontPose(W / H, swing);
    const vp = viewProjection(pose.pos, pose.yaw, pose.pitch, pose.fov, W / H);
    const hx = this.heart, clip = [0, 1, 3].map((r) => vp[r] * hx[0] + vp[4 + r] * hx[1] + vp[8 + r] * hx[2] + vp[12 + r]);
    const heartPx = [(clip[0] / clip[2] * 0.5 + 0.5) * W, (clip[1] / clip[2] * 0.5 + 0.5) * H];

    // the beat: a quick contraction, a slower release
    const b = (this.t % BEAT) / BEAT;
    const beat = st.still ? 0.3 : Math.exp(-Math.pow((b - 0.09) / 0.055, 2)) + 0.45 * Math.exp(-Math.pow((b - 0.30) / 0.075, 2));
    const pulse = st.still ? 9 : b * BEAT;
    const flash = settled > 0 ? Math.exp(-Math.pow((settled - 0.42) / 0.2, 2)) : 0;

    gl.viewport(0, 0, W, H);
    gl.disable(gl.BLEND);
    gl.useProgram(this.back);
    const B = (n: string) => this.u(this.back, n);
    gl.uniform2f(B('uRes'), W, H);
    gl.uniform2f(B('uHeartPx'), heartPx[0], heartPx[1]);
    gl.uniform1f(B('uDpr'), dpr);
    gl.uniform1f(B('uProgress'), this.p);
    gl.uniform1f(B('uBeat'), beat);
    gl.uniform1f(B('uTime'), this.t);
    gl.uniform1f(B('uAmp'), Math.min(H * 0.075, 74 * dpr));
    gl.uniform1f(B('uFlash'), flash);
    gl.uniform1f(B('uIn'), intro);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.enable(gl.BLEND);
    gl.useProgram(this.points);
    const P = (n: string) => this.u(this.points, n);
    gl.uniformMatrix4fv(P('uVP'), false, vp);
    gl.uniform3fv(P('uEye'), pose.pos);
    gl.uniform3fv(P('uHeart'), this.heart);
    gl.uniform3f(P('uLo'), FIGURE_BOX[0][0], FIGURE_BOX[1][0], FIGURE_BOX[2][0]);
    gl.uniform3f(P('uSize'), FIGURE_BOX[0][1] - FIGURE_BOX[0][0], FIGURE_BOX[1][1] - FIGURE_BOX[1][0], FIGURE_BOX[2][1] - FIGURE_BOX[2][0]);
    gl.uniform1f(P('uPx'), H / (2 * Math.tan((pose.fov * Math.PI) / 360)));
    gl.uniform1f(P('uTime'), this.t);
    gl.uniform1f(P('uReach'), 0.06 + 1.45 * this.p * this.p);
    gl.uniform1f(P('uBeat'), beat);
    gl.uniform1f(P('uPulse'), pulse);
    gl.uniform1f(P('uIn'), intro);
    gl.uniform1f(P('uFlash'), flash);
    let first = 0;
    LOOK.forEach((k, i) => {
      const n = this.counts[i];
      gl.uniform1i(P('uKind'), i);
      gl.uniform3fv(P('uCol'), k.c);
      gl.uniform1f(P('uR'), k.r);
      gl.uniform1f(P('uGlow'), 1);
      gl.drawArrays(gl.POINTS, first, n);
      if (k.glow) {
        gl.uniform1f(P('uGlow'), k.glow);
        gl.drawArrays(gl.POINTS, first, n);
      }
      first += n;
    });
  }

  dispose(): void {
    // (a page may keep only a few WebGL contexts: give this one back at once)
    this.gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}

/** Column-major view-projection of a camera at `p` turned by yaw, then pitch (three.js 'YXZ', no roll). */
function viewProjection(p: readonly number[], yaw: number, pitch: number, fov: number, aspect: number): Float32Array {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  // camera axes in the world: right, up, back
  const r = [cy, 0, -sy], u = [sy * sp, cp, cy * sp], b = [sy * cp, -sp, cy * cp];
  const dot = (a: readonly number[]) => a[0] * p[0] + a[1] * p[1] + a[2] * p[2];
  const f = 1 / Math.tan((fov * Math.PI) / 360), n = 0.05, z = 20;
  const A = f / aspect, C = (z + n) / (n - z), D = (2 * z * n) / (n - z);
  const m = new Float32Array(16);
  for (let i = 0; i < 3; i++) {
    m[i * 4] = A * r[i];
    m[i * 4 + 1] = f * u[i];
    m[i * 4 + 2] = C * b[i];
    m[i * 4 + 3] = -b[i];
  }
  m[12] = -A * dot(r);
  m[13] = -f * dot(u);
  m[14] = -C * dot(b) + D;
  m[15] = dot(b);
  return m;
}
