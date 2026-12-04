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
 *    (identical to drawing into a multisampled canvas).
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
 * Installed by createRenderer as the renderer's `render` for scenes drawn into the canvas, so
 * callers and diagnostics that call `renderer.render(scene, camera)` get the real frame; renders
 * into other targets pass through. `onOutput` callbacks run once per frame right after the frame
 * reached the canvas (canvas bound): the exposure meter captures there.
 */
import * as THREE from 'three';

export const AA_MODES = ['msaa', 'fxaa'] as const;
export type AaMode = (typeof AA_MODES)[number];

/** Anti-aliasing path of a quality preset: the two highest keep 4× MSAA, the others use FXAA. */
export function aaForQuality(id: string): AaMode {
  return id === 'high' || id === 'ultra' ? 'msaa' : 'fxaa';
}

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
  /** Active anti-aliasing path. */
  mode: AaMode = 'msaa';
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
    this.depthGrid = new THREE.WebGLRenderTarget(DEPTH_GRID_W, DEPTH_GRID_H, { depthBuffer: false, stencilBuffer: false });
    this.depthGrid.texture.name = 'output:depth-grid';
    this.depthGrid.texture.generateMipmaps = false;
  }

  /** Path asked for by the quality preset (Lighting, every frame); `force` wins. */
  setMode(m: AaMode): void {
    this.mode = this.force ?? m;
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
      const t = this.sceneTarget(this.mode);
      r.setRenderTarget(t);
      this.renderFn(scene, camera);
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
      r.setRenderTarget(null);
      const q = this.mode === 'fxaa' ? this.fxaa : this.copy;
      q.material.uniforms.tSrc.value = t.texture;
      if (q === this.fxaa) (q.material.uniforms.uInv.value as THREE.Vector2).set(1 / t.width, 1 / t.height);
      this.renderFn(q, this.quadCam);
      for (const f of this.onOutput) f(this);
    } finally {
      this.busy = false;
    }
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
    this.fxaa.geometry.dispose();
    for (const q of [this.fxaa, this.copy, this.depthPass]) q.material.dispose();
    this.onOutput.clear();
  }
}
