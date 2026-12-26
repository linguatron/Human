/**
 * The eyeballs behind the scan's lid fissures: what the living eye (render/eyeLook.ts) is drawn on.
 *
 * The scan's lids end in open collars and the atlas globe stands ~4 mm behind them. Each eye is therefore a mesh
 * of its own: the front of the globe with the corneal dome, lying against the lids. It is opaque and uses the
 * skin's material (its shader tells it by the texture coordinates), so nothing behind it can show through the
 * iris. How far each of its points lies from the upper and the lower lid is measured on the scan when the skin is
 * built (contact shade, tear line). In front of the iris a second, transparent mesh is the cornea itself: its
 * mirror of the studio lamps and the brighter rim that shows the dome in profile.
 *
 * As the camera comes to the cornea to fly in, both settle back onto the atlas globe (eyeSettle).
 */
import * as THREE from 'three';
import { STUDIO_DIRS } from '../environment';
import { EYE, EYE_LOOK_UNIFORMS, eyeSettle } from '../eyeLook';
import { SKIN_PULL_VERT } from '../shaderUtil';
import type { FurSurface } from './fur';

type V3 = [number, number, number];

/** Spacing (mm) and extent (mm from the eye's centre; x towards the temple) of the grid of an eyeball. */
const STEP = 0.3, X0 = -9, X1 = 14.1, Y0 = -7.5, Y1 = 9;
/** The mesh runs on this far (mm) under the lids. */
const TUCK = 0.7;
/** Distances (mm) are stored in the texture coordinates: u = −(2 + upper lid / LID_UV), v = lower lid / LID_UV. */
export const LID_UV = 20;

export interface EyeFrame {
  /** 1 left, −1 right. */
  side: 1 | -1;
  /** Eye centre (S, m), line of sight at rest (unit), metres per millimetre of the eye. */
  c: V3;
  ez: V3;
  mm: number;
}

/** The frames placed by placeEyeLook. */
export function eyeFrames(): EyeFrame[] {
  const U = EYE_LOOK_UNIFORMS;
  return ([1, -1] as const).map((side) => {
    const c = (side > 0 ? U.uTsEyeLc0 : U.uTsEyeLc1).value, z = (side > 0 ? U.uTsEyeLz0 : U.uTsEyeLz1).value;
    const e = new THREE.Vector3(z.x + side * EYE.gaze[0], z.y + EYE.gaze[1], z.z).normalize();
    return { side, c: [c.x, c.y, c.z], ez: [e.x, e.y, e.z], mm: z.w };
  });
}

/** How far (mm) the white falls back from the globe towards the temple, where the scan's lids meet farther back. */
const recess = (xt: number): number => { const t = Math.min(Math.max((xt - 6.6) / 3.8, 0), 1); return 4.6 * t * t * (3 - 2 * t); };

/** Front surface of the eye over (x, y) (mm, world axes, from the eye's centre): z, or NaN beside the globe. */
export function eyeFront(f: EyeFrame, x: number, y: number): number {
  const s = f.side > 0 ? EYE.shiftL : EYE.shiftR;
  const a = EYE.R * EYE.R - (x - s[0]) ** 2 - (y - s[1]) ** 2;
  const c = [s[0] + EYE.ZC * f.ez[0], s[1] + EYE.ZC * f.ez[1], s[2] + EYE.ZC * f.ez[2]];
  const b = EYE.RC * EYE.RC - (x - c[0]) ** 2 - (y - c[1]) ** 2;
  let g = a > 0 ? s[2] + Math.sqrt(a) - recess(f.side * x) : NaN;
  const m = f.side > 0 ? EYE.carL : EYE.carR, q = ((f.side * x - m[0]) / EYE.carS[0]) ** 2 + ((y - m[1]) / EYE.carS[1]) ** 2;
  if (q < 4) { const h = m[2] + EYE.carS[2] * Math.exp(-q); g = Number.isNaN(g) ? h : Math.max(g, h); }
  if (!(b > 0)) return g;
  const k = c[2] + Math.sqrt(b);
  return Number.isNaN(g) ? k : Math.max(g, k);
}

/** Where segment a→b meets triangle t (Möller–Trumbore): parameter 0…1 along it, or −1. */
function hit(a: V3, b: V3, t: readonly [V3, V3, V3]): number {
  const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], [p, q, r] = t;
  const e1 = [q[0] - p[0], q[1] - p[1], q[2] - p[2]], e2 = [r[0] - p[0], r[1] - p[1], r[2] - p[2]];
  const h = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
  const k = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
  if (Math.abs(k) < 1e-12) return -1;
  const s = [a[0] - p[0], a[1] - p[1], a[2] - p[2]], u = (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]) / k;
  if (u < -1e-6 || u > 1 + 1e-6) return -1;
  const g = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]];
  const v = (d[0] * g[0] + d[1] * g[1] + d[2] * g[2]) / k;
  if (v < -1e-6 || u + v > 1 + 1e-6) return -1;
  const w = (e2[0] * g[0] + e2[1] * g[1] + e2[2] * g[2]) / k;
  return w >= 0 && w <= 1 ? w : -1;
}

export interface EyeGrid {
  nx: number;
  ny: number;
  /** Grid points (mm, world axes, from the eye's centre). */
  p: Float32Array;
  /** Distance (mm) to the line where the eye meets the upper / the lower lid; negative under the lid. */
  up: Float32Array;
  low: Float32Array;
  /** Points of the open eye (between the lids). */
  open: Uint8Array;
}

/** The front of one eye and its contact with the lids of the scan (null: the scan has no fissure there). */
export function eyeGrid(s: Pick<FurSurface, 'position' | 'index'>, f: EyeFrame): EyeGrid | null {
  const nx = Math.round((X1 - X0) / STEP) + 1, ny = Math.round((Y1 - Y0) / STEP) + 1, n = nx * ny;
  const p = new Float32Array(n * 3);
  const at = (i: number): V3 => [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
  // (columns run from the nose to the temple in both eyes)
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const x = f.side * (X0 + i * STEP), y = Y0 + j * STEP, z = eyeFront(f, x, y);
    p.set([x, y, Number.isNaN(z) ? -99 : z], 3 * (j * nx + i));
  }
  // triangles of the scan round the eye, and the grid edges they cut
  const P = s.position, cutR = new Float32Array(n).fill(-1), cutU = new Float32Array(n).fill(-1);
  const mm = 1 / f.mm;
  for (let t = 0; t < s.index.length; t += 3) {
    const v = [0, 1, 2].map((k): V3 => { const o = 3 * s.index[t + k]; return [(P[o] - f.c[0]) * mm, (P[o + 1] - f.c[1]) * mm, (P[o + 2] - f.c[2]) * mm]; }) as [V3, V3, V3];
    if (v.every((q) => q[2] < 4)) continue;
    const u = v.map((q) => (f.side * q[0] - X0) / STEP), w = v.map((q) => (q[1] - Y0) / STEP);
    const i0 = Math.max(0, Math.floor(Math.min(...u)) - 1), i1 = Math.min(nx - 1, Math.ceil(Math.max(...u)));
    const j0 = Math.max(0, Math.floor(Math.min(...w)) - 1), j1 = Math.min(ny - 1, Math.ceil(Math.max(...w)));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const o = j * nx + i, a = at(o);
      if (i + 1 < nx) { const h = hit(a, at(o + 1), v); if (h >= 0) cutR[o] = h; }
      if (j + 1 < ny) { const h = hit(a, at(o + nx), v); if (h >= 0) cutU[o] = h; }
    }
  }
  // the open eye: what is reached from the pupil without crossing the lids
  const open = new Uint8Array(n);
  const sh = f.side > 0 ? EYE.shiftL : EYE.shiftR;
  const start = Math.round((sh[1] - Y0) / STEP) * nx + Math.round((f.side * sh[0] - X0) / STEP);
  const stack = [start], rim: V3[][] = [[], []];
  open[start] = 1;
  const mid = (x: number) => 1.6 - 0.10 * Math.max(f.side * x, 0);
  let leak = false;
  while (stack.length) {
    const o = stack.pop()!, i = o % nx, j = (o - i) / nx;
    if (!i || !j || i === nx - 1 || j === ny - 1) { leak = true; break; }
    for (const [q, c, fwd] of [[o + 1, cutR[o], 1], [o - 1, cutR[o - 1], 0], [o + nx, cutU[o], 1], [o - nx, cutU[o - nx], 0]] as const) {
      if (c < 0) { if (!open[q]) { open[q] = 1; stack.push(q); } continue; }
      const a = at(fwd ? o : q), b = at(fwd ? q : o);
      const r: V3 = [a[0] + (b[0] - a[0]) * c, a[1] + (b[1] - a[1]) * c, a[2] + (b[2] - a[2]) * c];
      rim[r[1] > mid(r[0]) ? 0 : 1].push(r);
    }
  }
  if (leak || !rim[0].length || !rim[1].length) return null;
  const dist = (o: number, R: V3[]) => {
    let m = 1e9;
    for (const r of R) m = Math.min(m, (r[0] - p[3 * o]) ** 2 + (r[1] - p[3 * o + 1]) ** 2 + (r[2] - p[3 * o + 2]) ** 2);
    return Math.sqrt(m);
  };
  const up = new Float32Array(n), low = new Float32Array(n);
  for (let o = 0; o < n; o++) {
    up[o] = dist(o, rim[0]); low[o] = dist(o, rim[1]);
    // (under a lid: negative at the nearer one)
    if (!open[o]) { if (up[o] < low[o]) up[o] = -up[o]; else low[o] = -low[o]; }
  }
  for (const a of [up, low]) for (let k = 0; k < 2; k++) smooth(a, nx, ny);
  return { nx, ny, p, up, low, open };
}

/** One pass of a 1-2-1 kernel along both axes (the contact line is measured at points: no ripple in the shade). */
function smooth(a: Float32Array, nx: number, ny: number): void {
  for (const [n, m, d, e] of [[ny, nx, 1, nx], [nx, ny, nx, 1]] as const) for (let j = 0; j < n; j++) {
    let prev = a[j * e];
    for (let i = 1; i < m - 1; i++) { const o = j * e + i * d, c = a[o]; a[o] = 0.25 * prev + 0.5 * c + 0.25 * a[o + d]; prev = c; }
  }
}

/** Triangles of the grid's cells whose corners all satisfy `keep`, facing out; vertices renumbered. */
function cells(g: EyeGrid, side: number, keep: (o: number) => boolean): { index: number[]; use: number[] } {
  const id = new Map<number, number>(), use: number[] = [], index: number[] = [];
  const v = (o: number) => { let k = id.get(o); if (k === undefined) { k = use.length; id.set(o, k); use.push(o); } return k; };
  for (let j = 0; j + 1 < g.ny; j++) for (let i = 0; i + 1 < g.nx; i++) {
    const a = j * g.nx + i, b = a + 1, c = a + g.nx, d = c + 1;
    if (!(keep(a) && keep(b) && keep(c) && keep(d))) continue;
    if (side > 0) index.push(v(a), v(b), v(d), v(a), v(d), v(c));
    else index.push(v(b), v(a), v(c), v(b), v(c), v(d));
  }
  return { index, use };
}

/** The opaque front of one eye in the skin material's vertex layout. */
function ballGeometry(g: EyeGrid, f: EyeFrame): THREE.BufferGeometry {
  const { index, use } = cells(g, f.side, (o) => g.p[3 * o + 2] > -50 && Math.min(g.up[o], g.low[o]) > -TUCK);
  const n = use.length, pos = new Float32Array(3 * n), uv = new Float32Array(2 * n), tan = new Float32Array(4 * n);
  use.forEach((o, i) => {
    for (let k = 0; k < 3; k++) pos[3 * i + k] = g.p[3 * o + k] * f.mm;
    // (in the inner corner the tucked border dives: level, it came out through the pocket's facets in crumbs)
    const t = Math.min(Math.max((-3 - f.side * g.p[3 * o]) / 1.5, 0), 1);
    pos[3 * i + 2] += 2 * t * Math.min(g.up[o], g.low[o], 0) * f.mm;
    uv[2 * i] = -(2 + g.up[o] / LID_UV); uv[2 * i + 1] = g.low[o] / LID_UV;
    tan.set([1, 0, 0, 1], 4 * i);
  });
  const b = new THREE.BufferGeometry();
  b.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  b.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  b.setAttribute('tangent', new THREE.BufferAttribute(tan, 4));
  b.setIndex(index);
  b.computeVertexNormals();
  b.computeBoundingSphere();
  return b;
}

/** The corneal dome in front of the iris: a cap of its sphere down to the limbus, with the lids' distances. */
function domeGeometry(g: EyeGrid, f: EyeFrame): THREE.BufferGeometry {
  const s = f.side > 0 ? EYE.shiftL : EYE.shiftR, NR = 22, NA = 64, a1 = Math.asin(EYE.LIMB / EYE.RC) + 0.05;
  const z = new THREE.Vector3(...f.ez), x = new THREE.Vector3(0, 1, 0).cross(z).normalize(), y = z.clone().cross(x);
  const pos: number[] = [], nor: number[] = [], lid: number[] = [], index: number[] = [];
  const sample = (a: Float32Array, px: number, py: number) => {
    const u = Math.min(Math.max((f.side * px - X0) / STEP, 0), g.nx - 1.001), v = Math.min(Math.max((py - Y0) / STEP, 0), g.ny - 1.001);
    const i = Math.floor(u), j = Math.floor(v), o = j * g.nx + i, fu = u - i, fv = v - j;
    return (a[o] * (1 - fu) + a[o + 1] * fu) * (1 - fv) + (a[o + g.nx] * (1 - fu) + a[o + g.nx + 1] * fu) * fv;
  };
  for (let i = 0; i <= NR; i++) for (let k = 0; k <= NA; k++) {
    const a = (a1 * i) / NR, t = (2 * Math.PI * k) / NA;
    const m = new THREE.Vector3().addScaledVector(z, Math.cos(a)).addScaledVector(x, Math.sin(a) * Math.cos(t)).addScaledVector(y, Math.sin(a) * Math.sin(t));
    const q = m.clone().multiplyScalar(EYE.RC + 0.02).addScaledVector(z, EYE.ZC).add(new THREE.Vector3(...s));
    pos.push(q.x * f.mm, q.y * f.mm, q.z * f.mm);
    nor.push(m.x, m.y, m.z);
    lid.push(sample(g.up, q.x, q.y), sample(g.low, q.x, q.y), EYE.RC * Math.sin(a));
    if (i && k) { const c = i * (NA + 1) + k, d = c - NA - 1; index.push(d - 1, c - 1, c, d - 1, c, d); }
  }
  const b = new THREE.BufferGeometry();
  b.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  b.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  b.setAttribute('aLid', new THREE.Float32BufferAttribute(lid, 3));
  b.setIndex(index);
  b.computeBoundingSphere();
  return b;
}

const DOME_VERT = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_vertex>
attribute vec3 aLid;
varying vec3 vN;
varying vec3 vP;
varying vec3 vLid;
varying vec3 vO;
varying vec3 vD;
uniform vec3 uO;
uniform float uMm;
void main() {
  vec4 mvPosition = modelViewMatrix * vec4( position, 1.0 );
  vN = mat3( modelViewMatrix ) * normal;
  vP = mvPosition.xyz;
  vLid = aLid;
  // mm from the globe's centre, world axes; the ray from the camera
  vO = ( position - uO ) / uMm;
  vD = ( vec4( mvPosition.xyz, 0.0 ) * modelViewMatrix ).xyz / uMm;
  gl_Position = projectionMatrix * mvPosition;
  #include <logdepthbuf_vertex>
  ${SKIN_PULL_VERT}
}
`;

const DOME_FRAG = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_fragment>
uniform vec3 uKey;      // the studio's lamps (view space, towards them)
uniform vec3 uRim;
uniform vec3 uUp;
uniform float uFade;
uniform vec3 uEz;       // the line of sight
uniform float uSide;
varying vec3 vO;
varying vec3 vD;
varying vec3 vN;
varying vec3 vP;
varying vec3 vLid;      // mm: upper lid, lower lid, off the axis
float window( vec3 r, vec3 l, vec2 h, float s ) {
  vec3 x = normalize( cross( uUp, l ) ), y = cross( l, x );
  float k = dot( r, l );
  if ( k <= 0.0 ) return 0.0;
  vec2 d = abs( vec2( dot( r, x ), dot( r, y ) ) / k ) - h + 0.09;
  return 1.0 - smoothstep( - s, s, length( max( d, 0.0 ) ) - 0.09 );
}
void main() {
  #include <logdepthbuf_fragment>
  vec3 n = normalize( vN ), v = normalize( - vP );
  float nv = saturate( dot( n, v ) ), px = length( fwidth( vN ) );
  float fr = 0.034 + 0.966 * pow( 1.0 - nv, 5.0 );
  vec3 r = reflect( - v, n );
  // under the lid and its lashes nothing is mirrored; the film thins out into the limbus
  float open = smoothstep( 0.1, 1.5, vLid.x ) * smoothstep( - 0.05, 0.35, vLid.y );
  float edge = 1.0 - smoothstep( ${(EYE.LIMB - 0.70).toFixed(2)}, ${(EYE.LIMB + 0.05).toFixed(2)}, vLid.z );
  float s = 0.035 + 1.2 * px;
  // the key softbox (one clean window), the cool strip behind, the dim room
  vec3 c = vec3( 1.0, 0.95, 0.88 ) * 24.0 * window( r, uKey, vec2( 0.27, 0.33 ), s ) * open;
  c += vec3( 0.80, 0.88, 1.0 ) * 1.2 * window( r, uRim, vec2( 0.16, 0.45 ), 0.10 + s ) * open;
  float up = dot( r, uUp );
  c += mix( vec3( 0.030, 0.034, 0.044 ), vec3( 0.16, 0.19, 0.26 ), smoothstep( - 0.1, 0.9, up ) ) * mix( 0.35, 1.0, open );
  c *= fr;
  // the rim of the dome, where the ray runs along the film: the outline of a watch glass
  float g = pow( 1.0 - nv, 2.5 );
  c += vec3( 0.20, 0.235, 0.27 ) * g * mix( 0.4, 1.0, open );
  float a = 0.02 + 0.30 * g;
  // (a lamp's image hides what lies behind the film)
  a = max( a, min( dot( c, vec3( 0.6 ) ), 0.9 ) );
  // Past the iris a real cornea bends what lies behind it into a soft blur; the scan's inner corner is a few hard
  // facets there. Close by, looking towards the nose, the film veils them in the corner's own tone.
  float dl = length( vD );
  vec3 rd = vD / dl;
  float b = dot( vO, rd ), h2 = ${(EYE.R * EYE.R).toFixed(3)} - dot( vO, vO ) + b * b, t = - b - sqrt( max( h2, 0.0 ) );
  bool globe = h2 > 0.0 && t > 0.0 && dot( vO + t * rd, uEz ) < ${EYE.ZL.toFixed(3)};
  float rz = dot( rd, uEz ), tp = ( ${EYE.ZL.toFixed(3)} - dot( vO, uEz ) ) / min( rz, - 1e-3 );
  vec3 pl = vO + tp * rd - ${EYE.ZL.toFixed(3)} * uEz;
  float veil = globe || ( rz < - 1e-3 && dot( pl, pl ) < ${(EYE.LIMB * EYE.LIMB).toFixed(3)} ) ? 0.0 : 0.86 * smoothstep( 0.72, 0.90, - rd.x * uSide ) * ( 1.0 - smoothstep( 22.0, 32.0, dl ) );
  c += ( 1.0 - a ) * veil * mix( vec3( 0.165, 0.080, 0.064 ), vec3( 0.40, 0.235, 0.185 ), smoothstep( 0.05, 0.75, g ) );
  a += ( 1.0 - a ) * veil;
  gl_FragColor = vec4( c, a ) * uFade * edge;
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

export interface Eyeballs {
  /** Balls and domes (children for the skin's group). */
  meshes: THREE.Mesh[];
  /** Show or hide (hidden in X-ray); `order`: the skin's render order (the balls share its material, the domes follow). */
  setVisible(on: boolean, order: number): void;
  dispose(): void;
}

/** Both eyes behind the lids of the scan surface `s`, the balls in the skin's `material` (null: no fissures). */
export function createEyeballs(s: Pick<FurSurface, 'position' | 'index'>, material: THREE.Material, frames = eyeFrames()): Eyeballs | null {
  const meshes: THREE.Mesh[] = [], domes: THREE.Mesh[] = [];
  const cam = new THREE.Vector3(), yaw = new THREE.Quaternion(), e = new THREE.Euler(0, 0, 0, 'YXZ');
  for (const f of frames) {
    const g = eyeGrid(s, f);
    if (!g) { for (const m of meshes) m.geometry.dispose(); return null; }
    const c = new THREE.Vector3(...f.c), sh = new THREE.Vector3(...(f.side > 0 ? EYE.shiftL : EYE.shiftR)).multiplyScalar(f.mm);
    const w = f.side > 0 ? EYE_LOOK_UNIFORMS.uTsEyeLc0 : EYE_LOOK_UNIFORMS.uTsEyeLc1;
    // settled back onto the atlas globe near the cornea: the same rule as in the shader (eyeLook.ts)
    const place = (m: THREE.Mesh, camera: THREE.Camera) => {
      const d = cam.setFromMatrixPosition(camera.matrixWorld).distanceTo(c) / f.mm;
      m.position.copy(c).addScaledVector(sh, eyeSettle(d) - 1);
      m.updateMatrix();
      m.matrixWorld.copy(m.matrix);
    };
    const ball = new THREE.Mesh(ballGeometry(g, f), material);
    ball.name = `scan-skin:eye-${f.side > 0 ? 'left' : 'right'}`;
    ball.onBeforeRender = (_r, _s, camera) => place(ball, camera);
    const dm = new THREE.ShaderMaterial({
      name: 'scan-skin:cornea', vertexShader: DOME_VERT, fragmentShader: DOME_FRAG,
      uniforms: { uKey: { value: new THREE.Vector3() }, uRim: { value: new THREE.Vector3() }, uUp: { value: new THREE.Vector3() }, uFade: { value: 1 },
        uO: { value: sh.clone() }, uMm: { value: f.mm }, uEz: { value: new THREE.Vector3(...f.ez) }, uSide: { value: f.side } },
      transparent: true, depthWrite: false, side: THREE.FrontSide,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
    });
    const dome = new THREE.Mesh(domeGeometry(g, f), dm);
    dome.name = `scan-skin:cornea-${f.side > 0 ? 'left' : 'right'}`;
    dome.renderOrder = 1.4; // after the glass, before the lashes
    dome.onBeforeRender = (_r, _s, camera) => {
      place(dome, camera);
      // the studio lights turn with the camera (render/lighting.ts)
      e.setFromRotationMatrix(camera.matrixWorld);
      yaw.setFromAxisAngle(THREE.Object3D.DEFAULT_UP, e.y);
      const u = dm.uniforms;
      (u.uKey.value as THREE.Vector3).copy(STUDIO_DIRS.key).applyQuaternion(yaw).transformDirection(camera.matrixWorldInverse);
      (u.uRim.value as THREE.Vector3).copy(STUDIO_DIRS.rim).applyQuaternion(yaw).transformDirection(camera.matrixWorldInverse);
      (u.uUp.value as THREE.Vector3).set(0, 1, 0).transformDirection(camera.matrixWorldInverse);
      u.uFade.value = w.value.w * EYE_LOOK_UNIFORMS.uTsEyeLook.value.x;
      dm.uniformsNeedUpdate = true;
    };
    for (const m of [ball, dome]) {
      m.position.copy(c);
      m.matrixAutoUpdate = false;
      m.updateMatrix();
      m.raycast = () => {};
      m.geometry.boundingSphere!.radius += 0.006;
      meshes.push(m);
    }
    domes.push(dome);
  }
  return {
    meshes,
    setVisible(on, order) {
      for (const m of meshes) { m.visible = on; m.renderOrder = domes.includes(m) ? Math.max(1.4, order + 0.1) : Math.max(0, order); }
    },
    dispose() {
      for (const m of meshes) m.geometry.dispose();
      for (const d of domes) (d.material as THREE.Material).dispose();
    },
  };
}
