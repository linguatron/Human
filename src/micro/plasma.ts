/**
 * The blood around the cells: what the observer sees between and behind the red cells of blood.ts.
 *  - backdrop: the glow of the plasma behind everything (one full-screen triangle at a fixed depth,
 *    dithered in depth so that walls sink into it gradually);
 *  - far cells: soft discs out of focus beyond the modelled cells, darkening into the glow;
 *  - motes: faint specks of protein and fat (chylomicrons) drifting past the lens.
 * All of it moves with the flow of blood.ts. Nothing here writes depth: the auto-exposure and the
 * temporal anti-aliasing see the cells and the walls only.
 */
import * as THREE from 'three';
import { ChunkPatcher, patchVertexLogDepth } from '../render/shaderUtil';
import { LOOK } from '../render/post';
import type { V3 } from '../sdf/types';
import { MC_PLASMA } from './microGlsl';
import { MICRO_UNIFORMS } from './microMaterials';
import { Rng } from './random';

const N_FAR = 4200, N_MOTES = 420;

const BACK_VERT = /* glsl */ `
uniform float uDepth;
varying vec3 vDir;
void main() {
  vDir = vec3( position.x / projectionMatrix[ 0 ][ 0 ], position.y / projectionMatrix[ 1 ][ 1 ], - 1.0 );
  gl_Position = vec4( position.xy, 0.0, 1.0 );
}
`;

const BACK_FRAG = /* glsl */ `
uniform float uMcTime;
uniform float uMcFrame;
uniform float uDepth;
uniform float uBand;
uniform float uAlpha;
uniform float uDeep;
uniform vec3 uFar;
#ifdef USE_LOGARITHMIC_DEPTH_BUFFER
uniform float logDepthBufFC;
#endif
varying vec3 vDir;
#include <common>
${MC_PLASMA}
void main() {
  gl_FragColor = vec4( mcPlasma( normalize( vDir ), 1.0 ), uAlpha );
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
  // in a vessel seen whole the glow is the colour its walls sink into (Lighting's fog): no disc at the end of the tube
  gl_FragColor.rgb = mix( gl_FragColor.rgb, linearToOutputTexel( vec4( uFar * uMcLamp, 1.0 ) ).rgb, 0.8 * uDeep );
  // (dither against banding of the dark gradient)
  float n = fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) );
  gl_FragColor.rgb += ( n - 0.5 ) / 255.0;
  n = fract( 52.9829189 * fract( dot( gl_FragCoord.xy + uMcFrame * 5.588238, vec2( 0.06711056, 0.00583715 ) ) ) );
  float w = uDepth * mix( mix( uBand, 1.0, sqrt( n ) ), uBand - 0.28 * log( 1.0 - 0.999 * n ), uDeep );
  #ifdef USE_LOGARITHMIC_DEPTH_BUFFER
    gl_FragDepth = log2( 1.0 + w ) * logDepthBufFC * 0.5;
  #else
    gl_FragDepth = 0.99999;
  #endif
}
`;

// aRnd: place in the periodic box (3), random number; uShift: flow and camera, modulo the box
const DISC_VERT = /* glsl */ `
attribute vec4 aRnd;
uniform vec3 uShift;
uniform float uBox;
uniform vec4 uDisc;   // radius (m), blur (m per m), spin rate, smallest aspect
uniform float uMcTime;
varying vec2 vUv2;
varying vec4 vPar;
varying vec3 vDir;
#include <common>
#include <logdepthbuf_pars_vertex>
void main() {
  vec3 p = ( fract( aRnd.xyz + uShift ) - 0.5 ) * uBox;
  float d = length( p );
  vec4 mv = viewMatrix * vec4( p, 0.0 );
  float h1 = fract( aRnd.w * 57.31 ), h2 = fract( aRnd.w * 91.73 ), h3 = fract( aRnd.w * 13.17 );
  // a tumbling disc seen as an ellipse
  float turn = uMcTime * uDisc.z * ( h1 - 0.5 ) + h2 * 6.2832;
  float asp = mix( uDisc.w, 1.0, abs( sin( turn * 1.3 + h3 * 6.2832 ) ) );
  float blur = uDisc.y * d;
  float r = uDisc.x * ( 0.85 + 0.3 * h3 );
  vec2 q = position.xy * ( vec2( r, r * asp ) + blur );
  float c = cos( turn ), s = sin( turn );
  mv.xy += vec2( c * q.x - s * q.y, s * q.x + c * q.y );
  vUv2 = position.xy;
  vPar = vec4( d, ( r * asp ) / ( r * asp + blur ), h1, asp );
  vDir = mv.xyz;
  gl_Position = projectionMatrix * vec4( mv.xyz, 1.0 );
  #include <logdepthbuf_vertex>
}
`;

const FAR_FRAG = /* glsl */ `
uniform float uMcTime;
uniform float uAlpha;
uniform vec2 uRange;
varying vec2 vUv2;
varying vec4 vPar;
varying vec3 vDir;
#include <common>
#include <logdepthbuf_pars_fragment>
${MC_PLASMA}
void main() {
  #include <logdepthbuf_fragment>
  float e = length( vUv2 );
  float a = 1.0 - smoothstep( max( vPar.y - 0.25, 0.0 ), 1.0, e );
  a *= smoothstep( uRange.x * 0.72, uRange.x, vPar.x ) * ( 1.0 - smoothstep( uRange.y * 0.7, uRange.y, vPar.x ) );
  // (one in three is a dark one passing in front of the glow)
  float dark = step( 0.66, vPar.z );
  if ( a < 0.004 ) discard;
  vec3 pl = mcPlasma( normalize( vDir ), 0.0 );
  float x = vPar.x / uMcHaze, hz = 1.0 - exp( - x * sqrt( x ) * 0.8 );
  // the thin centre of a disc seen face-on is lighter
  float face = smoothstep( 0.55, 1.0, vPar.w ) * smoothstep( 0.6, 0.0, e );
  vec3 c = mix( vec3( 0.27, 0.012, 0.009 ), vec3( 0.44, 0.036, 0.02 ), 0.7 * face + 0.35 * vPar.z ) * uMcLamp;
  gl_FragColor = vec4( mix( 1.0, 0.7, dark ) * mix( c, pl * 1.5 + vec3( 0.02, 0.0008, 0.0006 ), hz ), a * uAlpha * ( 0.9 - 0.3 * hz ) );
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

const MOTE_FRAG = /* glsl */ `
uniform float uMcTime;
uniform float uAlpha;
uniform vec2 uRange;
varying vec2 vUv2;
varying vec4 vPar;
varying vec3 vDir;
#include <common>
#include <logdepthbuf_pars_fragment>
${MC_PLASMA}
void main() {
  #include <logdepthbuf_fragment>
  float e = dot( vUv2, vUv2 );
  float a = exp( - e * 4.0 ) * ( 1.0 - e );
  a *= smoothstep( 0.0, uRange.x, vPar.x ) * ( 1.0 - smoothstep( uRange.y * 0.55, uRange.y, vPar.x ) );
  if ( a < 0.004 ) discard;
  gl_FragColor = vec4( mix( vec3( 0.62, 0.3, 0.16 ), vec3( 0.75, 0.5, 0.3 ), vPar.z ) * uMcLamp, a * uAlpha * ( 0.1 + 0.4 * vPar.z * vPar.z ) );
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

function discs(n: number, seed: number): THREE.InstancedBufferGeometry {
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  const rng = new Rng(seed), a = new Float32Array(n * 4);
  for (let i = 0; i < a.length; i++) a[i] = rng.next();
  g.setAttribute('aRnd', new THREE.InstancedBufferAttribute(a, 4));
  g.instanceCount = n;
  return g;
}

/** Fractional part of a in units of b (double precision), 0…1. */
const phase = (a: number, b: number) => { const x = a / b; return x - Math.floor(x); };

export class PlasmaField {
  /** Backdrop, far discs, motes (compiled ahead by MicroSystem.warm). */
  readonly meshes: THREE.Mesh[] = [];
  private readonly alpha = { value: 0 };
  private readonly depth = { value: 1 };
  /** Where walls begin to sink into the glow (part of `depth`). */
  private readonly band = { value: 0.3 };
  /** 0: single cells in the plasma, 1: a vessel seen whole. */
  private readonly deep = { value: 0 };
  private readonly far;
  private readonly motes;

  constructor(private readonly scene: THREE.Scene) {
    const back = new THREE.BufferGeometry();
    back.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    this.add('backdrop', back, BACK_VERT, BACK_FRAG, { uDepth: this.depth, uBand: this.band, uAlpha: this.alpha, uDeep: this.deep, uFar: { value: LOOK.depth } }, -1002);
    const disc = (vert: THREE.Vector4) => ({
      uShift: { value: new THREE.Vector3() }, uBox: { value: 1 }, uDisc: { value: vert }, uRange: { value: new THREE.Vector2(0, 1) }, uAlpha: { value: 0 },
    });
    this.far = disc(new THREE.Vector4(3.9e-6, 0.016, 0.5, 0.36));
    this.add('far', discs(N_FAR, 71), DISC_VERT, FAR_FRAG, this.far, -1001);
    this.motes = disc(new THREE.Vector4(1.1e-7, 0.004, 0, 1));
    this.add('motes', discs(N_MOTES, 72), DISC_VERT, MOTE_FRAG, this.motes, 2);
  }

  private add(name: string, g: THREE.BufferGeometry, vert: string, frag: string, uniforms: Record<string, THREE.IUniform>, order: number): void {
    const v = new ChunkPatcher(vert), f = new ChunkPatcher(frag);
    if (name !== 'backdrop') patchVertexLogDepth(v, f);
    const m = new THREE.Mesh(g, new THREE.ShaderMaterial({
      name: `micro:plasma-${name}`, uniforms: { ...MICRO_UNIFORMS, ...uniforms }, vertexShader: v.src, fragmentShader: f.src,
      transparent: true, depthWrite: false, fog: false,
    }));
    m.name = `plasma:${name}`;
    m.frustumCulled = false;
    m.renderOrder = order;
    m.visible = false;
    m.raycast = () => {};
    this.scene.add(m);
    this.meshes.push(m);
  }

  /**
   * Per frame. `s`: observer size, `offset`: flow displacement (blood.ts), `cells`: radius of the
   * cloud of modelled cells (m), `vis`: 0…1 visibility of the whole.
   */
  update(cam: V3, s: number, offset: V3, cells: number, vis: number): void {
    const on = vis > 0.004;
    for (const m of this.meshes) {
      m.visible = on;
      if (on) m.position.set(cam[0], cam[1], cam[2]);
    }
    if (!on) return;
    this.alpha.value = vis;
    // The haze of far cells reaches farther for a larger observer: single discs out of focus at the
    // scale of the cells, soft clouds that run into each other above ≈ 0.1 mm
    const big = Math.min(Math.max(Math.log(s / 2e-5) / Math.log(20), 0), 1);
    const reach = Math.max(cells * 3, s * (22 + 18 * big)), near = cells * 0.85 * (1 - big) + reach * 0.5 * big;
    this.depth.value = reach * 1.1;
    this.deep.value = big;
    this.far.uDisc.value.y = 0.016 + 0.05 * big;
    const place = (u: PlasmaField['far'], box: number, near: number, far: number, a: number) => {
      u.uBox.value = box;
      u.uShift.value.set(phase(offset[0] - cam[0], box), phase(offset[1] - cam[1], box), phase(offset[2] - cam[2], box));
      u.uRange.value.set(near, far);
      u.uAlpha.value = a;
    };
    place(this.far, reach * 2, near, reach, vis * (1 - big));
    place(this.motes, s * 9, s * 0.5, s * 4.5, vis);
    this.motes.uDisc.value.x = Math.min(1.1e-7, s * 0.012);
  }

  dispose(): void {
    for (const m of this.meshes) {
      this.scene.remove(m);
      m.geometry.dispose();
      (m.material as THREE.Material).dispose();
    }
    this.meshes.length = 0;
  }
}
