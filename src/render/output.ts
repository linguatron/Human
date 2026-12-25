/**
 * Frame output: how the scene reaches the canvas. OWNER: render agent (docs/ARCHITECTURE.md §5.4).
 *
 * Anti-aliasing. Inside the body every pixel of the frame is a wall drawn with the tissue shader
 * (procedural relief ≈ 80 % of its cost) and the chunk meshes are made of small triangles (≈ 4–6 px).
 * With multisampling a pixel is shaded once by EVERY triangle that covers one of its samples, so
 * along the dense triangle edges most pixels were shaded two or three times: −30…−45 % GPU time
 * without MSAA at the inside points, −40…−65 % at the face (1024×768, «Среднее»). Two paths,
 * chosen per quality preset (aaForQuality):
 *  - 'fxaa': the scene is drawn into a single-sampled target and an FXAA pass (luma edge search,
 *    ≈ 0.1 ms) writes it to the canvas — silhouettes and occlusion edges are smoothed, the inside of
 *    surfaces is untouched (no triangle-edge overshading);
 *  - 'msaa': the scene is drawn into a 4× multisampled target, resolved and copied to the canvas
 *    (identical to drawing into a multisampled canvas);
 *  - 'taa' («Низкое» / «Среднее»): temporal anti-aliasing. The scene is drawn single-sampled with a
 *    sub-pixel jitter of the projection (Halton 2,3, 8 positions) and accumulated into a history
 *    (RGBA16F: display-encoded colour + log₂ distance): the resolve pass (TAA_FRAG) reprojects every
 *    pixel into the previous frame from the scene depth (camera motion, matrices relative to the
 *    current view in double precision → exact at cell scale), drops the history where something
 *    nearer stood there in the previous frame (disocclusion) or outside it, clips the history to the
 *    colour box of the 3×3 neighbourhood (YCoCg variance clipping: LOD swaps, the moving lamp, moving
 *    cells and blood leave no ghosts) and blends ≈ 10 % of the new frame in. A still or slowly moving
 *    view converges to an 8× supersampled image: thin sub-pixel structures (vessels and nerves in
 *    X-ray, cilia, chordae, distant sulci) stop flickering, silhouettes are as smooth as with MSAA,
 *    for one full-screen pass more than FXAA (≈ +0.1 ms at 1024×768). Without renderable half-float
 *    targets the path falls back to FXAA.
 * three.js tone-maps and sRGB-encodes into these targets itself (they are flagged as output
 * targets, `isXRRenderTarget`, with a plain RGBA8 store), so their bytes equal what the canvas
 * used to receive. The canvas itself is single-sampled.
 *
 * Depth. The scene targets carry a 32-bit float depth texture: the per-vertex logarithmic depth
 * (shaderUtil.ts) keeps float precision from 2 m down to cell scale on every GPU (a 24-bit
 * fixed-point canvas depth resolved ≈ 2.5 % of the distance at a 10 µm observer).
 *
 * Depth meter. After the scene, a DEPTH_GRID_W × DEPTH_GRID_H pass samples the scene depth on a grid
 * and stores the distance from the camera of each sample (log₂ encoded in two bytes, B = nothing
 * drawn): the exposure meter reads it back with its rows (non-blocking) and the lamp's reach follows
 * the size of the cavity in view (Lighting, LIGHT.reach*).
 *
 * Finishing (post.ts, `output.post`): occlusion, key-light shadow and the studio floor go over the scene before the
 * TAA resolve, bloom and tone after it, on the way to the canvas. Without Lighting (tests, tools) and without
 * renderable float targets the scene goes to the canvas as it is.
 *
 * Installed by createRenderer as the renderer's `render` for scenes drawn into the canvas, so
 * callers and diagnostics that call `renderer.render(scene, camera)` get the real frame; renders
 * into other targets pass through. `onOutput` callbacks run once per frame right after the frame
 * reached the canvas (canvas bound): the exposure meter captures there.
 */
import * as THREE from 'three';
import { PostFx } from './post';

export const AA_MODES = ['msaa', 'fxaa', 'taa'] as const;
export type AaMode = (typeof AA_MODES)[number];

/** Anti-aliasing path of a quality preset: the two highest keep 4× MSAA, the others use TAA. */
export function aaForQuality(id: string): AaMode {
  return id === 'high' || id === 'ultra' ? 'msaa' : 'taa';
}

/** Sub-pixel jitter positions of the TAA path (Halton 2, 3; pixels, in [−½, ½)). */
export const TAA_JITTER: readonly (readonly [number, number])[] = (() => {
  const h = (i: number, b: number) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };
  return Array.from({ length: 8 }, (_, i) => [h(i + 1, 2) - 0.5, h(i + 1, 3) - 0.5] as const);
})();

/** TAA tunables (live: app.lighting.output.taa). */
export const TAA = {
  /** Weight of the new frame in a still / slow view (≈ 10-frame exponential window). */
  alpha: 0.1,
  /** … rising to this at `fastPx` pixels of image motion per frame (less blur when flying fast:
   *  the motion hides the aliasing there). */
  alphaFast: 0.5,
  fastPx: 12,
  /** Variance clipping box: mean ± gamma · standard deviation of the 3×3 neighbourhood (YCoCg). */
  gamma: 1.25,
  /** Disocclusion: the history is dropped where the previous frame stored a surface nearer than
   *  expected by more than this (log₂ distance) plus the local depth spread. */
  depthTol: 0.15,
  /** A view rotated by more than this (radians) or a projection change starts a new history. */
  maxTurn: 0.5,
};

/** Samples of the depth meter grid (columns × rows over the whole frame). */
export const DEPTH_GRID_W = 32;
export const DEPTH_GRID_H = 24;
/** Distance encoding of the depth meter: t = (log2(d) + DEPTH_LOG_MIN) / DEPTH_LOG_RANGE, two bytes. */
export const DEPTH_LOG_MIN = 24;
export const DEPTH_LOG_RANGE = 32;

/** Decode one depth-meter texel (RGBA8): distance in metres, or Infinity where nothing was drawn. */
export function decodeDepthTexel(r: number, g: number, b: number): number {
  if (b > 127) return Infinity;
  const t = (r + g / 255) / 255;
  return Math.pow(2, t * DEPTH_LOG_RANGE - DEPTH_LOG_MIN);
}

/**
 * Depth meter pass: scene depth (window depth of the per-vertex logarithmic mapping,
 * log2(1 + w) / log2(far + 1), see shaderUtil.ts) → distance from the camera → two bytes.
 */
export const DEPTH_METER_FRAG = /* glsl */ `
uniform sampler2D tDepth;
uniform float uLogFar;
uniform vec2 uTan;
varying vec2 vUv;
void main() {
  float z = texture2D( tDepth, vUv ).r;
  if ( z >= 0.9999 ) { gl_FragColor = vec4( 0.0, 0.0, 1.0, 1.0 ); return; }
  float w = exp2( z * uLogFar ) - 1.0;
  float d = w * length( vec3( ( vUv * 2.0 - 1.0 ) * uTan, 1.0 ) );
  float t = clamp( ( log2( max( d, 1e-12 ) ) + ${DEPTH_LOG_MIN.toFixed(1)} ) / ${DEPTH_LOG_RANGE.toFixed(1)}, 0.0, 1.0 ) * 255.0;
  gl_FragColor = vec4( floor( t ) / 255.0, fract( t ), 0.0, 1.0 );
}
`;

/**
 * FXAA (after T. Lottes' FXAA 3.11, "quality" variant): local luma contrast → edge orientation →
 * search along the edge for its ends (up to 8 steps of 1–4 px) → sub-pixel offset towards the
 * blended side; plus sub-pixel aliasing blur. Input and output are display-encoded (sRGB) colours.
 */
export const FXAA_FRAG = /* glsl */ `
uniform sampler2D tSrc;
uniform vec2 uInv;
varying vec2 vUv;
// luma of the encoded colour (perceptual already)
float fxLuma( vec2 uv ) { return dot( texture2D( tSrc, uv ).rgb, vec3( 0.299, 0.587, 0.114 ) ); }
void main() {
  vec3 cM = texture2D( tSrc, vUv ).rgb;
  float lM = dot( cM, vec3( 0.299, 0.587, 0.114 ) );
  float lN = fxLuma( vUv + vec2( 0.0, uInv.y ) );
  float lS = fxLuma( vUv - vec2( 0.0, uInv.y ) );
  float lE = fxLuma( vUv + vec2( uInv.x, 0.0 ) );
  float lW = fxLuma( vUv - vec2( uInv.x, 0.0 ) );
  float lMin = min( lM, min( min( lN, lS ), min( lE, lW ) ) );
  float lMax = max( lM, max( max( lN, lS ), max( lE, lW ) ) );
  float range = lMax - lMin;
  // flat area (most of the frame): plain copy
  if ( range < max( 0.0312, lMax * 0.125 ) ) { gl_FragColor = vec4( cM, 1.0 ); return; }
  float lNW = fxLuma( vUv + vec2( - uInv.x, uInv.y ) );
  float lNE = fxLuma( vUv + uInv );
  float lSW = fxLuma( vUv - uInv );
  float lSE = fxLuma( vUv + vec2( uInv.x, - uInv.y ) );
  float eH = abs( lNW + lNE - 2.0 * lN ) + 2.0 * abs( lW + lE - 2.0 * lM ) + abs( lSW + lSE - 2.0 * lS );
  float eV = abs( lNW + lSW - 2.0 * lW ) + 2.0 * abs( lN + lS - 2.0 * lM ) + abs( lNE + lSE - 2.0 * lE );
  bool hor = eH >= eV;
  float l1 = hor ? lS : lW, l2 = hor ? lN : lE;
  float g1 = abs( l1 - lM ), g2 = abs( l2 - lM );
  float stepLen = hor ? uInv.y : uInv.x;
  float lLocal;
  if ( g1 >= g2 ) { stepLen = - stepLen; lLocal = 0.5 * ( l1 + lM ); } else { lLocal = 0.5 * ( l2 + lM ); }
  float gScaled = 0.25 * max( g1, g2 );
  vec2 uv = vUv;
  if ( hor ) uv.y += 0.5 * stepLen; else uv.x += 0.5 * stepLen;
  vec2 off = hor ? vec2( uInv.x, 0.0 ) : vec2( 0.0, uInv.y );
  vec2 p1 = uv - off, p2 = uv + off;
  float e1 = fxLuma( p1 ) - lLocal, e2 = fxLuma( p2 ) - lLocal;
  bool d1 = abs( e1 ) >= gScaled, d2 = abs( e2 ) >= gScaled;
  for ( int i = 0; i < 8; i ++ ) {
    if ( d1 && d2 ) break;
    float q = i < 3 ? 1.0 : ( i < 6 ? 2.0 : 4.0 );
    if ( ! d1 ) { p1 -= off * q; e1 = fxLuma( p1 ) - lLocal; d1 = abs( e1 ) >= gScaled; }
    if ( ! d2 ) { p2 += off * q; e2 = fxLuma( p2 ) - lLocal; d2 = abs( e2 ) >= gScaled; }
  }
  float dist1 = hor ? vUv.x - p1.x : vUv.y - p1.y;
  float dist2 = hor ? p2.x - vUv.x : p2.y - vUv.y;
  bool near1 = dist1 < dist2;
  float pxOff = 0.5 - min( dist1, dist2 ) / ( dist1 + dist2 );
  // only towards the side the edge really continues on
  bool good = ( ( near1 ? e1 : e2 ) < 0.0 ) != ( lM < lLocal );
  float fin = good ? pxOff : 0.0;
  // sub-pixel aliasing (single-pixel features)
  float sub = clamp( abs( ( 2.0 * ( lN + lS + lE + lW ) + lNW + lNE + lSW + lSE ) / 12.0 - lM ) / range, 0.0, 1.0 );
  float sub2 = ( - 2.0 * sub + 3.0 ) * sub * sub;
  fin = max( fin, sub2 * sub2 * 0.75 );
  vec2 fuv = vUv;
  if ( hor ) fuv.y += fin * stepLen; else fuv.x += fin * stepLen;
  gl_FragColor = vec4( texture2D( tSrc, fuv ).rgb, 1.0 );
}
`;

/**
 * TAA resolve (see the file comment). Inputs: the jittered scene (tCur, display-encoded), its depth
 * (tDepth, logarithmic: log2(1 + w) / log2(far + 1)), the history (tHist: rgb + log₂ distance);
 * uRel maps the current view space into the previous one, uPrevProj is the previous (unjittered)
 * projection. Output: the new history (rgb + log₂ distance of the nearest surface around the pixel).
 */
export const TAA_FRAG = /* glsl */ `
uniform sampler2D tCur;
uniform sampler2D tDepth;
uniform sampler2D tHist;
uniform mat4 uRel;
uniform mat4 uPrevProj;
uniform vec2 uTan;
uniform vec2 uInv;
uniform float uLogFar;
uniform float uFar;
uniform float uReset;
uniform vec4 uTaa; // alpha, alphaFast, 1 / fastPx, gamma
uniform float uDepthTol;
varying vec2 vUv;
vec3 taaYCoCg( vec3 c ) { return vec3( 0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * ( c.r - c.b ), 0.5 * c.g - 0.25 * ( c.r + c.b ) ); }
vec3 taaRgb( vec3 c ) { return vec3( c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z ); }
float taaDist( float z ) { return z >= 0.9999 ? uFar : exp2( z * uLogFar ) - 1.0; }
// history colour at uv: Catmull-Rom from 5 bilinear taps (no blur when the history is resampled)
vec3 taaHistory( vec2 uv ) {
  vec2 sp = uv / uInv;
  vec2 t1 = floor( sp - 0.5 ) + 0.5;
  vec2 f = sp - t1;
  vec2 w0 = f * ( - 0.5 + f * ( 1.0 - 0.5 * f ) );
  vec2 w1 = 1.0 + f * f * ( - 2.5 + 1.5 * f );
  vec2 w2 = f * ( 0.5 + f * ( 2.0 - 1.5 * f ) );
  vec2 w3 = f * f * ( - 0.5 + 0.5 * f );
  vec2 w12 = w1 + w2;
  vec2 t0 = ( t1 - 1.0 ) * uInv, t3 = ( t1 + 2.0 ) * uInv, t12 = ( t1 + w2 / w12 ) * uInv;
  float a = w12.x * w0.y, b = w0.x * w12.y, c = w12.x * w12.y, d = w3.x * w12.y, e = w12.x * w3.y;
  vec3 s = texture2D( tHist, vec2( t12.x, t0.y ) ).rgb * a + texture2D( tHist, vec2( t0.x, t12.y ) ).rgb * b
    + texture2D( tHist, t12 ).rgb * c + texture2D( tHist, vec2( t3.x, t12.y ) ).rgb * d + texture2D( tHist, vec2( t12.x, t3.y ) ).rgb * e;
  return max( s / ( a + b + c + d + e ), 0.0 );
}
void main() {
  ivec2 p = ivec2( gl_FragCoord.xy );
  ivec2 mx = textureSize( tCur, 0 ) - 1;
  vec3 m1 = vec3( 0.0 ), m2 = vec3( 0.0 ), cC = vec3( 0.0 );
  float zMin = 1.0, zMax = 0.0;
  for ( int j = - 1; j <= 1; j ++ ) for ( int i = - 1; i <= 1; i ++ ) {
    ivec2 q = clamp( p + ivec2( i, j ), ivec2( 0 ), mx );
    vec3 c = taaYCoCg( texelFetch( tCur, q, 0 ).rgb );
    m1 += c; m2 += c * c;
    if ( i == 0 && j == 0 ) cC = c;
    if ( i * j == 0 ) { float z = texelFetch( tDepth, q, 0 ).r; zMin = min( zMin, z ); zMax = max( zMax, z ); }
  }
  // reproject the nearest surface around the pixel (silhouettes follow the foreground) from the
  // unjittered pixel centre into the previous frame
  vec2 uv = ( vec2( p ) + 0.5 ) * uInv;
  float w = taaDist( zMin );
  vec3 vp = vec3( ( uv * 2.0 - 1.0 ) * uTan * w, - w );
  vec4 pv = uRel * vec4( vp, 1.0 );
  vec4 pc = uPrevProj * pv;
  vec2 puv = pc.xy / pc.w * 0.5 + 0.5;
  float dNow = log2( max( length( vp ), 1e-30 ) );
  vec3 res = cC;
  if ( uReset < 0.5 && pc.w > 0.0 && all( greaterThanEqual( puv, vec2( 0.0 ) ) ) && all( lessThanEqual( puv, vec2( 1.0 ) ) ) ) {
    float dPrev = texelFetch( tHist, ivec2( puv / uInv ), 0 ).a;
    float dExp = log2( max( length( pv.xyz ), 1e-30 ) );
    float spread = log2( max( taaDist( zMax ), 1e-30 ) ) - log2( max( w, 1e-30 ) );
    // disocclusion: the previous frame saw something nearer here
    if ( dPrev >= dExp - uDepthTol - spread ) {
      vec3 mu = m1 / 9.0;
      vec3 sig = sqrt( max( m2 / 9.0 - mu * mu, 0.0 ) ) * uTaa.w + 1e-4;
      vec3 h = taaYCoCg( taaHistory( puv ) ) - mu;
      vec3 a = abs( h / sig );
      float k = max( a.x, max( a.y, a.z ) );
      if ( k > 1.0 ) h /= k;
      float speed = length( ( uv - puv ) / uInv );
      res = mix( mu + h, cC, mix( uTaa.x, uTaa.y, smoothstep( 0.0, 1.0, speed * uTaa.z ) ) );
    }
  }
  gl_FragColor = vec4( taaRgb( res ), dNow );
}
`;

const COPY_FRAG = /* glsl */ `
uniform sampler2D tSrc;
varying vec2 vUv;
void main() { gl_FragColor = vec4( texture2D( tSrc, vUv ).rgb, 1.0 ); }
`;

const FULLSCREEN_VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4( position.xy, 0.0, 1.0 );
}
`;

type RenderFn = (scene: THREE.Object3D, camera: THREE.Camera) => void;
type Quad = THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>;

export class FrameOutput {
  /** Active anti-aliasing path (as asked for; 'taa' draws through FXAA where it is unsupported). */
  mode: AaMode = 'msaa';
  /** TAA tunables (shared object, live). */
  readonly taa = TAA;
  /** Diagnostics / A/B: a path that overrides the preset's (null: follow setMode). */
  force: AaMode | null = null;
  /** Called once per frame after the frame reached the canvas (canvas bound for reading). */
  readonly onOutput = new Set<(out: FrameOutput) => void>();
  /** The depth grid of the last frame is valid (a perspective camera drew the scene). */
  depthGridValid = false;
  private readonly targets: Partial<Record<AaMode, THREE.WebGLRenderTarget>> = {};
  private readonly depthGrid: THREE.WebGLRenderTarget;
  private readonly fxaa: Quad;
  private readonly copy: Quad;
  private readonly depthPass: Quad;
  private readonly quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly size = new THREE.Vector2();
  private busy = false;
  // ── TAA state ──
  private readonly taaQuad: Quad;
  /** Occlusion, shadow, floor, bloom, tone (post.ts). */
  readonly post: PostFx;
  /** FXAA behind the finishing pass needs one more target. */
  private finished: THREE.WebGLRenderTarget | null = null;
  /** Ping-pong history targets (rgb + log₂ distance). */
  private hist: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget] | null = null;
  private histIdx = 0;
  /** The history holds a frame of the current view setup (cleared on resize / path change / jumps). */
  private histValid = false;
  private jitterIdx = 0;
  private readonly prevView = new THREE.Matrix4();
  private readonly prevProj = new THREE.Matrix4();
  private readonly proj = new THREE.Matrix4();
  private readonly rel = new THREE.Matrix4();
  private taaSupported: boolean | null = null;
  /** Frames drawn by the TAA path since its history was last restarted (diagnostics / tests). */
  taaFrames = 0;

  constructor(private readonly renderer: THREE.WebGLRenderer, private readonly renderFn: RenderFn) {
    const g = new THREE.BufferGeometry();
    // one oversized triangle covering clip space
    g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    const quad = (name: string, fragmentShader: string, uniforms: Record<string, THREE.IUniform>): Quad => {
      const m = new THREE.ShaderMaterial({
        name, uniforms, vertexShader: FULLSCREEN_VERT, fragmentShader, depthTest: false, depthWrite: false, toneMapped: false,
      });
      const q = new THREE.Mesh(g, m);
      q.name = name;
      q.frustumCulled = false;
      q.matrixAutoUpdate = false;
      return q;
    };
    this.fxaa = quad('output:fxaa', FXAA_FRAG, { tSrc: { value: null }, uInv: { value: new THREE.Vector2() } });
    this.copy = quad('output:copy', COPY_FRAG, { tSrc: { value: null } });
    this.depthPass = quad('output:depth-meter', DEPTH_METER_FRAG, { tDepth: { value: null }, uLogFar: { value: 1 }, uTan: { value: new THREE.Vector2() } });
    this.taaQuad = quad('output:taa', TAA_FRAG, {
      tCur: { value: null }, tDepth: { value: null }, tHist: { value: null },
      uRel: { value: new THREE.Matrix4() }, uPrevProj: { value: new THREE.Matrix4() },
      uTan: { value: new THREE.Vector2() }, uInv: { value: new THREE.Vector2() },
      uLogFar: { value: 1 }, uFar: { value: 1 }, uReset: { value: 1 },
      uTaa: { value: new THREE.Vector4() }, uDepthTol: { value: TAA.depthTol },
    });
    this.depthGrid = new THREE.WebGLRenderTarget(DEPTH_GRID_W, DEPTH_GRID_H, { depthBuffer: false, stencilBuffer: false });
    this.depthGrid.texture.name = 'output:depth-grid';
    this.depthGrid.texture.generateMipmaps = false;
    this.post = new PostFx(renderer, renderFn);
  }

  /** Path asked for by the quality preset (Lighting, every frame); `force` wins. */
  setMode(m: AaMode): void {
    this.mode = this.force ?? m;
  }

  /** TAA needs renderable half-float targets (EXT_color_buffer_float / _half_float). */
  private canTaa(): boolean {
    if (this.taaSupported === null) {
      const ext = (this.renderer as { extensions?: { has(n: string): boolean } }).extensions;
      this.taaSupported = !ext || ext.has('EXT_color_buffer_float') || ext.has('EXT_color_buffer_half_float');
    }
    return this.taaSupported;
  }

  /** The two history targets of the TAA path, sized like the scene target (re-created on resize). */
  private history(w: number, h: number): [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget] {
    if (this.hist && (this.hist[0].width !== w || this.hist[0].height !== h)) this.releaseHistory();
    if (!this.hist) {
      const make = (i: number) => {
        const t = new THREE.WebGLRenderTarget(w, h, {
          type: THREE.HalfFloatType, depthBuffer: false, stencilBuffer: false,
          minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: false,
        });
        t.texture.name = `output:taa-history-${i}`;
        return t;
      };
      this.hist = [make(0), make(1)];
      this.histValid = false;
    }
    return this.hist;
  }

  private releaseHistory(): void {
    this.hist?.forEach((t) => t.dispose());
    this.hist = null;
    this.histValid = false;
  }

  /** Start a new TAA history with the next frame (e.g. after a cut). */
  resetHistory(): void {
    this.histValid = false;
  }

  /** The scene target of a path, sized to the drawing buffer (the other path's target is released). */
  private sceneTarget(mode: AaMode): THREE.WebGLRenderTarget {
    const s = this.renderer.getDrawingBufferSize(this.size);
    const w = Math.max(1, Math.floor(s.x)), h = Math.max(1, Math.floor(s.y));
    for (const m of AA_MODES) {
      const o = this.targets[m];
      if (m === mode || !o) continue;
      o.depthTexture?.dispose();
      o.dispose();
      delete this.targets[m];
    }
    let t = this.targets[mode];
    if (!t) {
      t = new THREE.WebGLRenderTarget(w, h, {
        samples: mode === 'msaa' ? 4 : 0,
        depthBuffer: true,
        stencilBuffer: false,
        depthTexture: new THREE.DepthTexture(w, h, THREE.FloatType),
        resolveDepthBuffer: true,
      });
      // three.js tone-maps and sRGB-encodes into targets flagged as output targets; the plain RGBA8
      // store keeps the encoded bytes as they are (like the canvas)
      (t as THREE.WebGLRenderTarget & { isXRRenderTarget: boolean }).isXRRenderTarget = true;
      t.texture.colorSpace = THREE.SRGBColorSpace;
      t.texture.internalFormat = 'RGBA8';
      t.texture.generateMipmaps = false;
      t.texture.minFilter = t.texture.magFilter = THREE.LinearFilter;
      t.texture.name = `output:scene-${mode}`;
      this.targets[mode] = t;
    } else if (t.width !== w || t.height !== h) {
      t.setSize(w, h);
    }
    return t;
  }

  /** The renderer's render(): a scene into the canvas goes through the active path. */
  render(scene: THREE.Object3D, camera: THREE.Camera): void {
    const r = this.renderer;
    // (split views with a scissor rectangle — the render lab — draw straight into the canvas)
    if (this.busy || r.getRenderTarget() !== null || !(scene as THREE.Scene).isScene || r.getScissorTest()) {
      this.renderFn(scene, camera);
      return;
    }
    this.busy = true;
    // (renderer.info.autoReset is off: one reset per frame, statistics of all passes)
    r.info.reset();
    try {
      const persp = camera instanceof THREE.PerspectiveCamera ? camera : null;
      const mode: AaMode = this.mode === 'taa' && !(persp && this.canTaa()) ? 'fxaa' : this.mode;
      if (mode !== 'taa' && this.hist) this.releaseHistory();
      const t = this.sceneTarget(mode);
      r.setRenderTarget(t);
      if (mode === 'taa' && persp) {
        // sub-pixel jitter of the projection for this frame's scene only (picking, culling and the
        // next frame see the plain projection)
        const j = TAA_JITTER[this.jitterIdx++ % TAA_JITTER.length];
        const e = persp.projectionMatrix.elements;
        this.proj.copy(persp.projectionMatrix);
        e[8] += (2 * j[0]) / t.width;
        e[9] += (2 * j[1]) / t.height;
        persp.projectionMatrixInverse.copy(persp.projectionMatrix).invert();
        try {
          this.renderFn(scene, camera);
        } finally {
          persp.projectionMatrix.copy(this.proj);
          persp.projectionMatrixInverse.copy(this.proj).invert();
        }
      } else {
        this.renderFn(scene, camera);
      }
      // depth meter: distances on a grid (the lamp's reach, see Lighting)
      this.depthGridValid = false;
      if (camera instanceof THREE.PerspectiveCamera) {
        const u = this.depthPass.material.uniforms;
        u.tDepth.value = t.depthTexture;
        u.uLogFar.value = Math.log2(camera.far + 1);
        const ty = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) / Math.max(camera.zoom, 1e-6);
        (u.uTan.value as THREE.Vector2).set(ty * camera.aspect, ty);
        r.setRenderTarget(this.depthGrid);
        this.renderFn(this.depthPass, this.quadCam);
        this.depthGridValid = true;
      }
      let src = t.texture;
      const post = persp !== null && this.post.active();
      if (post) src = this.post.shade(t, persp, mode === 'taa' ? (this.jitterIdx % 8) * 0.618034 : 0).texture;
      if (mode === 'taa' && persp) src = this.resolveTaa(t, persp, src);
      const toFxaa = post && mode === 'fxaa';
      if (post) this.post.finish(src, toFxaa ? this.finishedTarget(t.width, t.height) : null, mode === 'taa');
      if (toFxaa) src = this.finished!.texture;
      if (!post || toFxaa) {
        r.setRenderTarget(null);
        const q = mode === 'fxaa' ? this.fxaa : this.copy;
        q.material.uniforms.tSrc.value = src;
        if (q === this.fxaa) (q.material.uniforms.uInv.value as THREE.Vector2).set(1 / t.width, 1 / t.height);
        this.renderFn(q, this.quadCam);
      }
      for (const f of this.onOutput) f(this);
    } finally {
      this.busy = false;
    }
  }

  private finishedTarget(w: number, h: number): THREE.WebGLRenderTarget {
    if (this.finished && (this.finished.width !== w || this.finished.height !== h)) { this.finished.dispose(); this.finished = null; }
    this.finished ??= new THREE.WebGLRenderTarget(w, h, { depthBuffer: false, stencilBuffer: false, generateMipmaps: false });
    return this.finished;
  }

  /** TAA resolve of the frame in `t` (its colour: `cur`) into the next history target; returns its texture. */
  private resolveTaa(t: THREE.WebGLRenderTarget, cam: THREE.PerspectiveCamera, cur: THREE.Texture): THREE.Texture {
    const [h0, h1] = this.history(t.width, t.height);
    const src = this.histIdx === 0 ? h0 : h1, dst = this.histIdx === 0 ? h1 : h0;
    const u = this.taaQuad.material.uniforms;
    // current view space → previous view space (double precision here: exact at cell scale)
    this.rel.multiplyMatrices(this.prevView, cam.matrixWorld);
    const m = this.rel.elements;
    const turn = Math.acos(Math.min(1, Math.max(-1, (m[0] + m[5] + m[10] - 1) / 2)));
    const reset = !this.histValid || !(turn <= TAA.maxTurn);
    (u.uRel.value as THREE.Matrix4).copy(this.rel);
    (u.uPrevProj.value as THREE.Matrix4).copy(this.prevProj);
    const ty = Math.tan(THREE.MathUtils.degToRad(cam.fov) / 2) / Math.max(cam.zoom, 1e-6);
    (u.uTan.value as THREE.Vector2).set(ty * cam.aspect, ty);
    (u.uInv.value as THREE.Vector2).set(1 / t.width, 1 / t.height);
    u.uLogFar.value = Math.log2(cam.far + 1);
    u.uFar.value = cam.far;
    u.uReset.value = reset ? 1 : 0;
    (u.uTaa.value as THREE.Vector4).set(TAA.alpha, TAA.alphaFast, 1 / Math.max(TAA.fastPx, 1e-3), TAA.gamma);
    u.uDepthTol.value = TAA.depthTol;
    u.tCur.value = cur;
    u.tDepth.value = t.depthTexture;
    u.tHist.value = src.texture;
    this.renderer.setRenderTarget(dst);
    this.renderFn(this.taaQuad, this.quadCam);
    this.histIdx = 1 - this.histIdx;
    this.histValid = true;
    this.taaFrames = reset ? 1 : this.taaFrames + 1;
    // this frame's camera (plain projection) for the next reprojection
    this.prevView.copy(cam.matrixWorldInverse);
    this.prevProj.copy(cam.projectionMatrix);
    return dst.texture;
  }

  /** Bind the depth grid of the last frame for reading (readPixels); returns its size or null. */
  bindDepthGrid(): { w: number; h: number } | null {
    if (!this.depthGridValid) return null;
    this.renderer.setRenderTarget(this.depthGrid);
    return { w: DEPTH_GRID_W, h: DEPTH_GRID_H };
  }

  /** Bind the canvas again (after bindDepthGrid). */
  bindCanvas(): void {
    this.renderer.setRenderTarget(null);
  }

  dispose(): void {
    for (const m of AA_MODES) {
      this.targets[m]?.depthTexture?.dispose();
      this.targets[m]?.dispose();
      delete this.targets[m];
    }
    this.depthGrid.dispose();
    this.releaseHistory();
    this.finished?.dispose();
    this.post.dispose();
    this.fxaa.geometry.dispose();
    for (const q of [this.fxaa, this.copy, this.depthPass, this.taaQuad]) q.material.dispose();
    this.onOutput.clear();
  }
}
