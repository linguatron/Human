/**
 * WebGL renderer factory. OWNER: render agent (docs/ARCHITECTURE.md §5.4).
 *
 * WebGL2 + logarithmic depth buffer (the observer spans 2 m … 5 µm, i.e. a depth ratio of ~10⁸),
 * ACES filmic tone mapping, sRGB output, pixel ratio capped by the quality preset.
 */
import * as THREE from 'three';
import type { AppState } from '../app/state';

let activeRenderer: THREE.WebGLRenderer | null = null;

/**
 * The renderer created by the last createRenderer() call (null before / in tests).
 * Lighting uses it to pre-filter the studio environment map (PMREM), because its constructor
 * only receives the scene.
 */
export function getActiveRenderer(): THREE.WebGLRenderer | null {
  return activeRenderer;
}

/** Device pixel ratio clamped by the quality preset. */
export function pixelRatioFor(state: AppState): number {
  const dpr = typeof window !== 'undefined' && window.devicePixelRatio ? window.devicePixelRatio : 1;
  return Math.max(0.5, Math.min(dpr, state.quality.pixelRatio));
}

/** Create the renderer: WebGL2, logarithmic depth buffer, ACES tone mapping, sRGB output. */
export function createRenderer(canvas: HTMLCanvasElement, state: AppState): THREE.WebGLRenderer {
  let r: THREE.WebGLRenderer;
  try {
    r = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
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

  canvas.addEventListener('webglcontextlost', (e) => {
    // Allow the browser to restore the context; three.js re-uploads resources on restore.
    e.preventDefault();
    console.warn('[render] WebGL context lost');
  });
  canvas.addEventListener('webglcontextrestored', () => console.info('[render] WebGL context restored'));

  activeRenderer = r;
  return r;
}
