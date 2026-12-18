/**
 * Dev check (browser console, not part of the app bundle): evaluate the GLSL displacement field
 * (glsl.ts, float32 on the GPU) at sample points and compare it with field.ts displace() (double).
 *
 *   const { physioParity } = await import('/src/physio/parity.ts');
 *   await physioParity(app.renderer, app.physio)   // → { n, maxErr, rmsErr, maxD } (metres)
 *   await physioParity(app.renderer, app.physio, 4096, false, true)   // the chordae: physioChordae / displaceChordae
 *
 * Each sample is one point primitive in a float render target; the fragment writes d(p) in µm.
 * Scan space (scan mode; field.ts setRestMap): the samples are S points where each component's support is
 * drawn, the GPU side is the PHYSIO_MAP path (physioDispS / physioChordaeS: the rest map's table, the push-forward).
 */
import * as THREE from 'three';
import { CHORDAE_BOX, COMPONENTS, displace, displaceChordae, restTable, SUPPORT } from './field';
import { physioVertPars } from './glsl';
import { tableSBox } from './restTable';
import type { Box } from '../sdf/types';
import type { Physio } from './index';

export interface ParityResult {
  n: number;
  /** Largest |d_gpu − d_js| (m) and RMS (m). */
  maxErr: number;
  rmsErr: number;
  /** Largest |d| among the samples (m). */
  maxD: number;
  /** Per component: largest error (m). */
  per: Record<string, number>;
}

export async function physioParity(renderer: THREE.WebGLRenderer, physio: Physio, perComponent = 4096, glass = true, chordae = false): Promise<ParityResult> {
  const W = 256;
  const pts: number[] = [];
  const comp: string[] = [];
  let seed = 12345;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const T = restTable();
  for (const c of chordae ? ['chordae' as const, ...COMPONENTS] : COMPONENTS) {
    const bP = c === 'chordae' ? CHORDAE_BOX : SUPPORT[c];
    const b: Box | null = T ? tableSBox(T, bP) : bP;
    if (!b) continue;
    for (let i = 0; i < perComponent; i++) {
      pts.push(b[0] + (b[3] - b[0]) * rnd(), b[1] + (b[4] - b[1]) * rnd(), b[2] + (b[5] - b[2]) * rnd());
      comp.push(c);
    }
  }
  const n = comp.length, H = Math.ceil(n / W);
  // the reference point: the physio's (camera rest point, float32); positions relative to it. The drive and
  // the uniforms as they are now (the render below is synchronous; the app's frames may move both before the
  // pixels are read back)
  const U = physio.uniforms;
  const drive = { ...physio.drive };
  const ref = U.uPhRef.value;
  const rel = new Float32Array(n * 3), pix = new Float32Array(n * 2);
  const P64 = new Float64Array(n * 3);
  for (let i = 0; i < n; i++) {
    // the GPU sees float32 relative positions: compare at exactly those points
    for (let k = 0; k < 3; k++) {
      rel[3 * i + k] = pts[3 * i + k] - ref.getComponent(k);
      P64[3 * i + k] = rel[3 * i + k] + ref.getComponent(k);
    }
    pix[2 * i] = ((i % W) + 0.5) / W * 2 - 1;
    pix[2 * i + 1] = (Math.floor(i / W) + 0.5) / H * 2 - 1;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(rel, 3));
  g.setAttribute('aPix', new THREE.Float32BufferAttribute(pix, 2));
  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: U as unknown as Record<string, THREE.IUniform>,
    vertexShader: /* glsl */ `
      in vec2 aPix;
      out vec3 vD;
      ${physioVertPars()}
      void main() {
        vD = ${chordae ? `physioChordae${T ? 'S' : ''}( position )` : `physioDisp${T ? 'S' : ''}( position, ${glass ? 'true' : 'false'} )`} * 1e6;
        gl_Position = vec4( aPix, 0.0, 1.0 );
        gl_PointSize = 1.0;
      }`,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec3 vD;
      out vec4 outColor;
      void main() { outColor = vec4( vD, 1.0 ); }`,
    depthTest: false, depthWrite: false,
  });
  const points = new THREE.Points(g, mat);
  points.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.add(points);
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const rt = new THREE.WebGLRenderTarget(W, H, { type: THREE.FloatType, format: THREE.RGBAFormat, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: false });
  const prev = renderer.getRenderTarget();
  renderer.setRenderTarget(rt);
  renderer.setClearColor(0x000000, 0);
  renderer.clear();
  renderer.render(scene, cam);
  const buf = new Float32Array(W * H * 4);
  await renderer.readRenderTargetPixelsAsync(rt, 0, 0, W, H, buf);
  renderer.setRenderTarget(prev);
  rt.dispose(); g.dispose(); mat.dispose();

  const out = new Float64Array(3);
  let maxErr = 0, sum = 0, maxD = 0;
  const per: Record<string, number> = {};
  for (let i = 0; i < n; i++) {
    if (chordae) displaceChordae(drive, P64[3 * i], P64[3 * i + 1], P64[3 * i + 2], out);
    else displace(drive, P64[3 * i], P64[3 * i + 1], P64[3 * i + 2], out, glass);
    const o = 4 * i;
    const e = Math.hypot(buf[o] * 1e-6 - out[0], buf[o + 1] * 1e-6 - out[1], buf[o + 2] * 1e-6 - out[2]);
    maxErr = Math.max(maxErr, e);
    sum += e * e;
    maxD = Math.max(maxD, Math.hypot(out[0], out[1], out[2]));
    per[comp[i]] = Math.max(per[comp[i]] ?? 0, e);
  }
  return { n, maxErr, rmsErr: Math.sqrt(sum / n), maxD, per };
}
