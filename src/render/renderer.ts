/**
 * WebGL renderer factory. OWNER: render agent (docs/ARCHITECTURE.md §5.4).
 *
 * WebGL2, ACES filmic tone mapping, sRGB output, pixel ratio capped by the quality preset.
 *
 * Depth (the observer spans 2 m … 5 µm, i.e. a depth ratio of ~10⁸): logarithmic depth written per
 * vertex (shaderUtil.ts patchVertexLogDepth keeps the GPU's early depth test) into the 32-bit float
 * depth texture of the frame output's scene target (float precision at every scale on every GPU).
 *
 * Frame output (output.ts): the renderer's `render` is wrapped so the main scene goes through the
 * active anti-aliasing path (MSAA canvas, or a single-sampled target + FXAA — far fewer fragments
 * shaded along the dense triangle edges of the chunk meshes). `resetState` (used mid-frame by the
 * occlusion queries) keeps the bound scene target.
 */
import * as THREE from 'three';
import type { AppState } from '../app/state';
import { FrameOutput } from './output';

let activeRenderer: THREE.WebGLRenderer | null = null;
let activeOutput: FrameOutput | null = null;

/**
 * The renderer created by the last createRenderer() call (null before / in tests).
 * Lighting uses it to pre-filter the studio environment map (PMREM), because its constructor
 * only receives the scene.
 */
export function getActiveRenderer(): THREE.WebGLRenderer | null {
  return activeRenderer;
}

/** Frame output of the active renderer (anti-aliasing path, per-frame output callbacks). */
export function getActiveOutput(): FrameOutput | null {
  return activeOutput;
}

/** Device pixel ratio clamped by the quality preset. */
export function pixelRatioFor(state: AppState): number {
  const dpr = typeof window !== 'undefined' && window.devicePixelRatio ? window.devicePixelRatio : 1;
  return Math.max(0.5, Math.min(dpr, state.quality.pixelRatio));
}

/**
 * Route the renderer's render() of a scene into the canvas through `out`, and keep the bound render
 * target across resetState() (three.js resets the framebuffer binding with its state cache).
 */
export function installOutput(r: THREE.WebGLRenderer, makeOut: (render: (s: THREE.Object3D, c: THREE.Camera) => void) => FrameOutput): FrameOutput {
  const render = r.render.bind(r);
  const out = makeOut((s, c) => render(s, c));
  r.render = (scene: THREE.Object3D, camera: THREE.Camera) => out.render(scene, camera);
  const resetState = r.resetState.bind(r);
  r.resetState = () => {
    const target = r.getRenderTarget();
    resetState();
    if (target) r.setRenderTarget(target);
  };
  return out;
}

/** Create the renderer: WebGL2, logarithmic depth, ACES tone mapping, sRGB output, frame output (AA). */
export function createRenderer(canvas: HTMLCanvasElement, state: AppState): THREE.WebGLRenderer {
  let r: THREE.WebGLRenderer;
  try {
    r = new THREE.WebGLRenderer({
      canvas,
      // anti-aliasing happens in the frame output (FXAA or a multisampled scene target): the canvas
      // only receives the final full-screen pass
      antialias: false,
      logarithmicDepthBuffer: true,
      powerPreference: 'high-performance',
      precision: 'highp',
      alpha: false,
      stencil: false,
      depth: true,
      premultipliedAlpha: true,
      preserveDrawingBuffer: false,
    });
  } catch (e) {
    throw new Error(
      'Браузер или видеокарта не поддерживают WebGL2. Обновите браузер или включите аппаратное ускорение. ' +
      `(${(e as Error)?.message ?? e})`,
    );
  }
  r.setPixelRatio(pixelRatioFor(state));
  r.outputColorSpace = THREE.SRGBColorSpace;
  r.toneMapping = THREE.ACESFilmicToneMapping;
  r.toneMappingExposure = 1.0;
  r.setClearColor(0x14171d, 1);
  r.sortObjects = true;
  // No shadow maps: lights are either far "studio" lights or the endoscope lamp at the eye,
  // where shadows are invisible anyway.
  r.shadowMap.enabled = false;
  // a frame is the scene pass plus the output pass: statistics cover both (reset per frame by FrameOutput)
  r.info.autoReset = false;
  activeOutput?.dispose();
  activeOutput = installOutput(r, (render) => new FrameOutput(r, render));

  canvas.addEventListener('webglcontextlost', (e) => {
    // Allow the browser to restore the context; three.js re-uploads resources on restore.
    e.preventDefault();
    console.warn('[render] WebGL context lost');
  });
  canvas.addEventListener('webglcontextrestored', () => console.info('[render] WebGL context restored'));

  activeRenderer = r;
  return r;
}
