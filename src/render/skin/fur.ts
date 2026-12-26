/**
 * Hairs of the scan skin: eyelashes, eyebrows and the loose strands over the combed hair.
 *
 * The scan is a closed surface with painted hair: its lids are bare, the brows are a smear and the head has
 * the outline of a cap. The hairs here are thin ribbons that turn to the camera, grown from the scan's own
 * surface when the skin is built (its shape is not touched): lashes from the lid margins, brow hairs along the
 * brow's arc, strands along the comb. One geometry, one draw call; a ribbon thinner than a pixel keeps the
 * width of a pixel and fades instead, so the hairs never sparkle at a distance.
 */
import * as THREE from 'three';
import { STUDIO_DIRS } from '../environment';
import { SKIN_PULL_VERT } from '../shaderUtil';
import { hairAxis, type HairField } from './hairField';

type V3 = [number, number, number];

/** What the hairs grow on: welded head surface of the scan (S-space metres), hair weight per vertex. */
export interface FurSurface {
  position: Float32Array;
  normal: Float32Array;
  /** Hair / brow class weight 0…1 per vertex (scanSkin.ts mask, alpha), or null without a mask. */
  hair: Float32Array | null;
  /** Axis of the painted strands per vertex (unit, S-space; 0: unknown), from hairField.ts; null without a field. */
  comb: Float32Array | null;
  index: Uint32Array;
}

/**
 * Lid margins, where the lashes stand: roots on the front lip of each lid, measured on the scan (mm from the
 * atlas eye's centre in S-space, x towards the temple), upper and lower, left and right eye.
 */
const LIDS: { c: V3; side: 1 | -1; up: V3[]; low: V3[] }[] = [
  {
    c: [0.029963, 1.61374, 0.082671], side: 1,
    up: [[-5, 4.1, 15.7], [-3, 5.0, 16.2], [0, 5.3, 16.7], [2, 5.1, 16.8], [4, 4.5, 16.1], [6, 3.95, 15.3], [8, 3.25, 14.0], [10, 2.3, 12.0]],
    low: [[-3, -1.45, 17.9], [0, -1.8, 17.2], [3, -2.15, 16.7], [6, -2.2, 15.3], [8, -2.15, 13.8], [9.4, -1.55, 12.0]],
  },
  {
    c: [-0.033333, 1.613205, 0.08313], side: -1,
    up: [[-5, 4.0, 15.7], [-3, 4.4, 16.4], [0, 4.5, 16.8], [2, 4.25, 16.7], [4, 3.95, 16.3], [6, 3.35, 15.5], [8, 2.35, 14.3], [10, 1.0, 12.4]],
    low: [[-3, -1.9, 17.1], [0, -2.5, 17.0], [3, -3.1, 16.5], [6, -3.3, 15.0], [8, -3.3, 13.4], [10, -2.9, 11.0]],
  },
];

/** The brow's arc: height (m) of its middle line and half its width at |x| (m); [left, right] middle lines. */
export const BROW = { x0: 0.0145, x1: 0.054, y: [1.6271, 1.6264] } as const;
export function browAt(ax: number, right: boolean): { y: number; h: number } {
  const b = Math.min(Math.max((ax - BROW.x0) / (BROW.x1 - BROW.x0), 0), 1);
  return {
    y: BROW.y[right ? 1 : 0] - 0.0021 * (1 - b) * (1 - b) + 0.0014 * Math.sin(Math.PI * Math.min(b * 0.8 + 0.12, 1)) - 0.0042 * b * b * b,
    h: 0.0045 * Math.min(1, 0.45 + 4 * b) * (1 - 0.6 * b * b),
  };
}

/** Ear-to-ear axis of the comb: from the forehead back and down the nape (which end of a strand is its root). */
const COMB: V3 = [0, 1.622, 0.008];

const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const mad = (a: V3, b: V3, k: number): V3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];

/** Point of a polyline (sorted by x) at x. */
function curveAt(c: V3[], x: number): V3 {
  let i = 0;
  while (i < c.length - 2 && x > c[i + 1][0]) i++;
  const a = c[i], b = c[i + 1], t = Math.min(Math.max((x - a[0]) / (b[0] - a[0]), 0), 1);
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

/** One hair: centre line (m, S-space), root half-width (m), shade (colour × this), kind (0 lash, 1 brow, 2 hair). */
interface Hair { p: V3[]; w: number; shade: number; kind: number }

/** Hairs of both eyes' lids (pure data: tests). */
export function lashes(rnd: () => number, skin?: (x: number, y: number) => number): Hair[] {
  const out: Hair[] = [];
  for (const e of LIDS) {
    for (const upper of [true, false]) {
      const line = upper ? e.up : e.low;
      const n = upper ? 95 : 46, x0 = upper ? line[0][0] : 0, x1 = line[line.length - 1][0];
      let clump: V3 = [0, 0, 0], left = 0;
      for (let i = 0; i < n; i++) {
        const u = (i + rnd()) / n, x = x0 + (x1 - x0) * u;
        const r = curveAt(line, x);
        // neighbours lean together in small groups
        if (left-- <= 0) { left = 1 + Math.floor(rnd() * 3); clump = [(rnd() - 0.5) * 0.9, (rnd() - 0.5) * 0.5, 0]; }
        const full = Math.sin(Math.PI * Math.min(0.18 + 0.62 * u, 1)) * (1 - 0.45 * Math.pow(u, 6));
        const len = (upper ? 6.8 : 3.4) * (0.45 + 0.55 * full) * (upper ? 0.75 + 0.4 * rnd() : 0.5 + 0.75 * rnd());
        const fan = (u - 0.42) * (upper ? 1.25 : 1.5) + (rnd() - 0.5) * (upper ? 0.22 : 0.55);
        const dir = unit([fan, upper ? -0.09 : 0.02 - 0.2 * rnd(), 1]);
        const curl = upper ? 0.44 : -0.62;
        const p: V3[] = [];
        const K = 12;
        for (let k = 0; k <= K; k++) {
          const t = k / K;
          const q: V3 = [
            r[0] + dir[0] * len * t + clump[0] * t * t,
            r[1] + dir[1] * len * t + curl * len * t * t + clump[1] * t * t + (upper ? -0.05 : 0.05),
            r[2] - 0.25 + dir[2] * len * (t - 0.24 * t * t),
          ];
          const w: V3 = [e.c[0] + e.side * q[0] * 1e-3, e.c[1] + q[1] * 1e-3, e.c[2] + q[2] * 1e-3];
          // on the lid, never in it (the lower lashes hang close over its curve)
          const h = skin ? skin(w[0], w[1]) : NaN;
          if (h > w[2] - 1e-4 * (1 + 2 * t) && h < e.c[2] + 0.021) w[2] = h + 1e-4 * (1 + 2 * t);
          p.push(w);
        }
        out.push({ p, w: (upper ? 0.036e-3 : 0.026e-3) * (0.8 + 0.4 * rnd()), shade: 0.8 + 0.4 * rnd(), kind: 0 });
      }
    }
  }
  return out;
}

/** Height field of the face: z of the frontmost surface over (x, y), from the triangles of a patch. */
function frontField(s: FurSurface, box: [number, number, number, number], zMin: number): (x: number, y: number) => number {
  const P = s.position, I = s.index, tr: number[] = [];
  const cell = 0.002, nx = Math.ceil((box[1] - box[0]) / cell), ny = Math.ceil((box[3] - box[2]) / cell);
  const grid: number[][] = Array.from({ length: nx * ny }, () => []);
  for (let i = 0; i < I.length; i += 3) {
    const a = I[i] * 3, b = I[i + 1] * 3, c = I[i + 2] * 3;
    if (P[a + 2] < zMin) continue;
    const x0 = Math.min(P[a], P[b], P[c]), x1 = Math.max(P[a], P[b], P[c]);
    const y0 = Math.min(P[a + 1], P[b + 1], P[c + 1]), y1 = Math.max(P[a + 1], P[b + 1], P[c + 1]);
    if (x1 < box[0] || x0 > box[1] || y1 < box[2] || y0 > box[3]) continue;
    const t = tr.length;
    tr.push(a, b, c);
    for (let j = Math.max(0, Math.floor((y0 - box[2]) / cell)); j <= Math.min(ny - 1, Math.floor((y1 - box[2]) / cell)); j++)
      for (let k = Math.max(0, Math.floor((x0 - box[0]) / cell)); k <= Math.min(nx - 1, Math.floor((x1 - box[0]) / cell)); k++) grid[j * nx + k].push(t);
  }
  return (x, y) => {
    const k = Math.floor((x - box[0]) / cell), j = Math.floor((y - box[2]) / cell);
    let z = NaN;
    if (k < 0 || j < 0 || k >= nx || j >= ny) return z;
    for (const t of grid[j * nx + k]) {
      const a = tr[t], b = tr[t + 1], c = tr[t + 2];
      const d = (P[b + 1] - P[c + 1]) * (P[a] - P[c]) + (P[c] - P[b]) * (P[a + 1] - P[c + 1]);
      if (Math.abs(d) < 1e-14) continue;
      const u = ((P[b + 1] - P[c + 1]) * (x - P[c]) + (P[c] - P[b]) * (y - P[c + 1])) / d;
      const v = ((P[c + 1] - P[a + 1]) * (x - P[c]) + (P[a] - P[c]) * (y - P[c + 1])) / d;
      if (u < -1e-5 || v < -1e-5 || u + v > 1.00001) continue;
      const h = u * P[a + 2] + v * P[b + 2] + (1 - u - v) * P[c + 2];
      if (!(z >= h)) z = h;
    }
    return z;
  };
}

/** Brow hairs: upright at the nose, then swept to the temple; the lower rows rise, the upper ones dip to meet them. */
function brows(s: FurSurface, rnd: () => number): Hair[] {
  const out: Hair[] = [];
  const z = frontField(s, [-0.072, 0.072, 1.608, 1.650], 0.05);
  for (const side of [1, -1] as const) {
    for (let i = 0; i < 620; i++) {
      const b = Math.pow(rnd(), 0.92), ax = BROW.x0 + (BROW.x1 - BROW.x0) * b;
      const m = browAt(ax, side < 0);
      const v = (rnd() + rnd() - 1) * 0.95; // −1 lower edge … 1 upper edge, denser in the middle
      let x = ax, y = m.y + v * m.h - 0.0008;
      const len = (6.4 - 2.2 * b + 1.6 * (rnd() - 0.5)) * 1e-3 * (0.75 + 0.35 * rnd());
      let ang = (1 - b) * (1 - b) * 1.15 + 0.22 - 0.62 * b - 0.42 * v * (0.4 + b) + (rnd() - 0.5) * 0.36;
      const lift = (0.25 + 0.5 * rnd()) * 1e-3, K = 8, p: V3[] = [];
      for (let k = 0; k <= K; k++) {
        const t = k / K, h = z(side * x, y);
        if (!Number.isFinite(h)) break;
        p.push([side * x, y, h + lift * Math.sin(Math.PI * Math.min(t * 0.75, 1)) - (k ? 0 : 1e-4)]);
        x += (Math.cos(ang) * len) / K; y += (Math.sin(ang) * len) / K;
        ang -= 0.0625;
      }
      if (p.length === K + 1) out.push({ p, w: 0.030e-3 * (0.8 + 0.4 * rnd()), shade: 0.75 + 0.6 * rnd(), kind: 1 });
    }
  }
  return out;
}

/** Strands over the hair: traced along the comb on the scan's surface, lifting off it towards the tips. */
function strands(s: FurSurface, count: number, rnd: () => number): Hair[] {
  if (!s.hair) return [];
  const P = s.position, N = s.normal, n = P.length / 3;
  const at = (i: number): V3 => [P[3 * i], P[3 * i + 1], P[3 * i + 2]];
  const nb: number[][] = Array.from({ length: n }, () => []);
  for (let i = 0; i < s.index.length; i += 3) {
    const a = s.index[i], b = s.index[i + 1], c = s.index[i + 2];
    nb[a].push(b, c); nb[b].push(a, c); nb[c].push(a, b);
  }
  const roots: number[] = [];
  for (let i = 0; i < n; i++) if (s.hair[i] > 0.6 && !(P[3 * i + 2] > 0.06 && P[3 * i + 1] < 1.65)) roots.push(i);
  if (roots.length < 100) return [];
  const out: Hair[] = [];
  for (let i = 0; i < count; i++) {
    let v = roots[Math.floor(rnd() * roots.length)], p = at(v);
    const fly = rnd() < 0.10, yaw = (rnd() - 0.5) * (fly ? 0.7 : 0.3);
    const step = (fly ? 3.2 : 4.4) * 1e-3 * (0.7 + 0.6 * rnd()), K = 8;
    const lift = (fly ? 2.5 + 3.5 * rnd() : 0.3 + 1.3 * rnd() * rnd()) * 1e-3;
    const line: V3[] = [];
    let last: V3 | null = null;
    for (let k = 0; k <= K; k++) {
      const nr = unit([N[3 * v], N[3 * v + 1], N[3 * v + 2]]);
      const t = k / K;
      line.push(mad(p, nr, (k ? 0.15e-3 : -0.2e-3) + lift * t * t));
      const q: V3 = [p[0] - COMB[0], p[1] - COMB[1], p[2] - COMB[2]];
      let d = unit([-0.25 * q[0], q[2], -q[1]]);
      if (s.comb) {
        // along the painted lock: either way to begin with (the comb's), then straight on
        const c: V3 = [s.comb[3 * v], s.comb[3 * v + 1], s.comb[3 * v + 2]], m = dot(c, last ?? d);
        if (dot(c, c) > 0.5) d = m < 0 ? [-c[0], -c[1], -c[2]] : c;
        else if (last) d = last;
        if (last) d = unit(mad(d, last, 0.8));
      }
      d = unit(mad(d, nr, -dot(d, nr)));
      last = d;
      const sd: V3 = [nr[1] * d[2] - nr[2] * d[1], nr[2] * d[0] - nr[0] * d[2], nr[0] * d[1] - nr[1] * d[0]];
      // (against the field: from the nape up and the crown forward the comb runs back and down: −field on the front)
      p = mad(mad(p, d, step), sd, step * yaw);
      // nearest vertex, by descent over the mesh, and back onto its tangent plane
      for (let g = 0; g < 24; g++) {
        let best = v, bd = Math.hypot(p[0] - P[3 * v], p[1] - P[3 * v + 1], p[2] - P[3 * v + 2]);
        for (const w of nb[v]) {
          const e = Math.hypot(p[0] - P[3 * w], p[1] - P[3 * w + 1], p[2] - P[3 * w + 2]);
          if (e < bd) { bd = e; best = w; }
        }
        if (best === v) break;
        v = best;
      }
      const nv = unit([N[3 * v], N[3 * v + 1], N[3 * v + 2]]), a = at(v);
      p = mad(p, nv, -((p[0] - a[0]) * nv[0] + (p[1] - a[1]) * nv[1] + (p[2] - a[2]) * nv[2]));
      if (s.hair[v] < 0.5) break;
    }
    if (line.length >= 4) out.push({ p: line, w: 0.055e-3 * (0.7 + 0.6 * rnd()), shade: 0.55 + 1.1 * rnd(), kind: 2 });
  }
  return out;
}

/** The back of the left ear, which the scan's classes take for hair (the shader's `earB`); `m`: widened by (m). */
const onEarBack = (x: number, y: number, z: number, m = 0): boolean => x > 0.0785 - m && z < 0.001 + m && y > 1.565 - m && y < 1.630 + m;

/** Short hairs over the edge of the hair: they root in the skin just outside it and lie back over it. */
function hairline(s: FurSurface, count: number, rnd: () => number): Hair[] {
  if (!s.hair) return [];
  const P = s.position, N = s.normal, edge: [number, V3][] = [], sum = new Map<number, V3>();
  // the vertices along the edge, and which way the hair lies from each
  for (let i = 0; i < s.index.length; i += 3) for (let k = 0; k < 3; k++) {
    const a = s.index[i + k], b = s.index[i + ((k + 1) % 3)];
    if ((s.hair[a] > 0.5) === (s.hair[b] > 0.5)) continue;
    const [o, h] = s.hair[a] > 0.5 ? [b, a] : [a, b];
    // not the brows, not round the ears
    if (P[3 * o + 1] < 1.60 || onEarBack(P[3 * o], P[3 * o + 1], P[3 * o + 2], 0.004) || (P[3 * o + 2] > 0.06 && P[3 * o + 1] < 1.652)) continue;
    const d = sum.get(o) ?? [0, 0, 0];
    sum.set(o, [d[0] + P[3 * h] - P[3 * o], d[1] + P[3 * h + 1] - P[3 * o + 1], d[2] + P[3 * h + 2] - P[3 * o + 2]]);
  }
  for (const [v, d] of sum) edge.push([v, unit(d)]);
  if (edge.length < 20) return [];
  const out: Hair[] = [];
  for (let i = 0; i < count; i++) {
    const [v, d] = edge[Math.floor(rnd() * edge.length)];
    const nr = unit([N[3 * v], N[3 * v + 1], N[3 * v + 2]]);
    const side: V3 = [nr[1] * d[2] - nr[2] * d[1], nr[2] * d[0] - nr[0] * d[2], nr[0] * d[1] - nr[1] * d[0]];
    const lean = (rnd() - 0.5) * 1.3, dir = unit(mad(d, side, lean)), len = (3.5 + 6 * rnd()) * 1e-3, bow = (rnd() - 0.5) * 0.5;
    const root = mad(mad([P[3 * v], P[3 * v + 1], P[3 * v + 2]], side, (rnd() - 0.5) * 5e-3), d, (rnd() - 0.55) * 4e-3);
    const K = 5, line: V3[] = [];
    for (let k = 0; k <= K; k++) {
      const t = k / K;
      line.push(mad(mad(mad(root, dir, len * t), side, bow * len * t * t), nr, -0.15e-3 + len * (0.42 * t - 0.16 * t * t)));
    }
    out.push({ p: line, w: 0.040e-3 * (0.7 + 0.6 * rnd()), shade: 0.45 + 0.8 * rnd(), kind: 2 });
  }
  return out;
}

/** Ribbon geometry of a list of hairs around `origin`. */
function ribbons(list: Hair[], origin: V3): THREE.BufferGeometry {
  let nv = 0, ni = 0;
  for (const h of list) { nv += 2 * h.p.length; ni += 6 * (h.p.length - 1); }
  const pos = new Float32Array(nv * 3), tan = new Float32Array(nv * 3), fur = new Float32Array(nv * 4), idx = new Uint32Array(ni);
  let v = 0, o = 0;
  for (const h of list) {
    const m = h.p.length;
    for (let k = 0; k < m; k++) {
      const a = h.p[Math.max(k - 1, 0)], b = h.p[Math.min(k + 1, m - 1)];
      const t = unit([b[0] - a[0], b[1] - a[1], b[2] - a[2]]), u = k / (m - 1);
      const w = h.w * (1 - (h.kind > 1 ? 0.85 : 0.97) * Math.pow(u, 1.6));
      for (const sd of [-1, 1]) {
        for (let c = 0; c < 3; c++) { pos[3 * v + c] = h.p[k][c] - origin[c]; tan[3 * v + c] = t[c]; }
        fur[4 * v] = sd; fur[4 * v + 1] = w; fur[4 * v + 2] = u; fur[4 * v + 3] = h.kind + Math.min(h.shade * 0.5, 0.99);
        v++;
      }
      if (k) { idx.set([v - 4, v - 3, v - 2, v - 2, v - 3, v - 1], o); o += 6; }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('aTan', new THREE.BufferAttribute(tan, 3));
  g.setAttribute('aFur', new THREE.BufferAttribute(fur, 4));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeBoundingSphere();
  return g;
}

/** Camera distance to the eye's centre (m) over which its lashes fade in as a row: gone in a flight to the cornea. */
export const LASH_NEAR: [number, number] = [0.0185, 0.0235];

const VERT = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_vertex>
attribute vec3 aTan;
attribute vec4 aFur;      // side, half-width (m), 0 root .. 1 tip, kind + shade / 2
uniform float uPx;        // size of a pixel at unit distance
uniform vec2 uLash;       // the lashes of the left and the right eye: 1, 0 with the lens at the cornea
uniform float uFade;      // the X-ray takes them away with the skin
varying vec4 vC;          // the hair's colour, opacity
varying vec3 vT;          // along the hair, to the camera (view space)
varying vec3 vV;
varying vec4 vS;          // side, 0 root .. 1 tip, how many pixels wide, kind
void main() {
  vec4 mvPosition = modelViewMatrix * vec4( position, 1.0 );
  vec3 T = normalize( mat3( modelViewMatrix ) * aTan );
  vec3 V = normalize( - mvPosition.xyz );
  float z = max( - mvPosition.z, 1e-6 );
  // never thinner than a pixel: it fades instead
  float mn = 0.55 * uPx * z, hw = max( aFur.y, mn );
  float kind = floor( aFur.w ), shade = 2.0 * fract( aFur.w );
  // (from a portrait's distance lashes and brows keep the weight of the coarser hairs they had been drawn for)
  float far = kind < 1.5 ? smoothstep( 0.05, 0.25, z ) : 0.0;
  float a = min( aFur.y * ( 1.0 + 0.45 * far ) / mn, 1.0 );
  mvPosition.xyz += normalize( cross( V, T ) + 1e-6 ) * aFur.x * hw;
  gl_Position = projectionMatrix * mvPosition;
  #include <logdepthbuf_vertex>
  ${SKIN_PULL_VERT}
  vec3 base = kind < 0.5 ? vec3( 0.022, 0.013, 0.009 ) : kind < 1.5 ? vec3( 0.045, 0.026, 0.016 ) : vec3( 0.062, 0.041, 0.026 );
  base *= shade * ( 1.0 - 0.40 * far );
  // near the lens the hairs give way: the lashes a whole row at once, evenly (no cut across them)
  a *= kind < 0.5 ? ( position.x > 0.0 ? uLash.x : uLash.y ) : smoothstep( 0.004, 0.010, z );
  a *= ( kind > 1.5 ? 0.85 : 1.0 ) * uFade;
  vC = vec4( base, a );
  vT = T; vV = V;
  vS = vec4( aFur.x, aFur.z, aFur.y / mn, kind );
}
`;

const FRAG = /* glsl */ `
#include <common>
#include <logdepthbuf_pars_fragment>
uniform vec3 uKey;        // key light, rim light (view space)
uniform vec3 uRim;
varying vec4 vC;
varying vec3 vT;
varying vec3 vV;
varying vec4 vS;
void main() {
  #include <logdepthbuf_fragment>
  vec3 T = normalize( vT ), V = normalize( vV );
  // the round of the hair across the ribbon (none left once it is a pixel wide)
  float thick = smoothstep( 1.2, 3.0, vS.z ), s = vS.x * thick * 0.97;
  vec3 Sd = normalize( cross( V, T ) + 1e-6 ), N = Sd * s + normalize( cross( T, Sd ) ) * sqrt( 1.0 - s * s );
  if ( dot( N, V ) < 0.0 ) N = 2.0 * s * Sd - N;
  // a lit cylinder, and a highlight along it (Kajiya-Kay), narrow across
  float tl = sqrt( max( 1.0 - pow2( dot( T, uKey ) ), 0.0 ) ), tr = sqrt( max( 1.0 - pow2( dot( T, uRim ) ), 0.0 ) );
  vec3 H = normalize( uKey + V ), R = normalize( uRim + V );
  float sh = pow( max( 1.0 - pow2( dot( T, H ) ), 0.0 ), 40.0 ), sr = pow( max( 1.0 - pow2( dot( T, R ) ), 0.0 ), 30.0 );
  sh *= mix( 1.0, 2.2 * pow( saturate( dot( N, H ) ), 12.0 ), thick );
  sr *= mix( 1.0, 2.0 * pow( saturate( dot( N, R ) ), 8.0 ), thick );
  bool loose = vS.w > 1.5;
  vec3 base = vC.rgb * ( loose ? 1.0 : 1.0 + 0.3 * vS.y );
  float lit = mix( tl, 1.25 * saturate( 0.30 + 0.70 * dot( N, uKey ) ), thick ), edge = mix( 0.0, saturate( dot( N, uRim ) ), thick );
  vec3 c = base * ( 0.35 + 0.85 * lit + 0.5 * tr * edge ) + ( vec3( 0.05, 0.043, 0.036 ) + base ) * 0.55 * sh;
  c += ( vec3( 0.03, 0.034, 0.042 ) + 0.6 * base ) * ( loose ? 0.9 : 0.3 ) * sr;
  c *= loose ? 0.55 + 0.45 * vS.y : 0.7 + 0.3 * vS.y;
  // soft sides; out of the skin without a cut end
  float a = vC.a * ( 1.0 - thick * smoothstep( 0.80, 1.0, abs( vS.x ) ) ) * ( loose ? 1.0 : smoothstep( 0.0, 0.05, vS.y ) );
  gl_FragColor = vec4( c, a );
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

/** Strands over the hair (each 16 triangles): a scatter, not a coat — the scan's painted hair stays the body of it. */
export const STRANDS = 2600;
/** Short hairs along the edge of the hair (each 10 triangles). */
export const HAIRLINE = 1500;

/** The hairs of a scan surface as one mesh (null: nothing to grow on). */
export function createFur(s: FurSurface): THREE.Mesh | null {
  let seed = 4711;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const b = brows(s, rnd);
  if (b.length < 100) return null; // not the approved head: its lids are elsewhere
  const origin: V3 = [0, 1.62, 0.05];
  // brows and lashes first: farther away fewer of the loose strands are drawn (drawRange, below)
  const face = [...b, ...hairline(s, HAIRLINE, rnd), ...lashes(rnd, frontField(s, [-0.056, 0.056, 1.600, 1.626], 0.05))];
  const g = ribbons([...face, ...strands(s, STRANDS, rnd)], origin);
  const all = g.getIndex()!.count, own = face.reduce((n, h) => n + 6 * (h.p.length - 1), 0);
  const m = new THREE.ShaderMaterial({
    name: 'scan-skin:hairs',
    vertexShader: VERT, fragmentShader: FRAG,
    uniforms: { uPx: { value: 0.001 }, uKey: { value: new THREE.Vector3(0, 0, 1) }, uRim: { value: new THREE.Vector3(0, 0, -1) }, uLash: { value: new THREE.Vector2(1, 1) }, uFade: { value: 1 } },
    transparent: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: true,
  });
  const mesh = new THREE.Mesh(g, m);
  mesh.name = 'scan-skin:hairs';
  mesh.renderOrder = 1.5; // after the glass
  mesh.raycast = () => {};
  mesh.position.set(...origin);
  mesh.matrixAutoUpdate = false;
  mesh.updateMatrix();
  const size = new THREE.Vector2(), yaw = new THREE.Quaternion(), e = new THREE.Euler(0, 0, 0, 'YXZ'), e3 = new THREE.Vector3();
  mesh.onBeforeRender = (r, _s, cam) => {
    const t = r.getRenderTarget();
    const h = t ? t.height : r.getDrawingBufferSize(size).y;
    m.uniforms.uPx.value = 2 / (cam.projectionMatrix.elements[5] * Math.max(h, 1));
    const d = e3.setFromMatrixPosition(cam.matrixWorld).distanceTo(mesh.position);
    const [l, q] = LIDS.map((k) => THREE.MathUtils.smoothstep(Math.hypot(e3.x - k.c[0], e3.y - k.c[1], e3.z - k.c[2]), LASH_NEAR[0], LASH_NEAR[1]));
    (m.uniforms.uLash.value as THREE.Vector2).set(l, q);
    g.setDrawRange(0, own + 48 * Math.floor(((all - own) / 48) * Math.min(Math.max(1.5 - 0.6 * d, 0), 1)));
    // the studio lights turn with the camera (render/lighting.ts)
    e.setFromRotationMatrix(cam.matrixWorld);
    yaw.setFromAxisAngle(THREE.Object3D.DEFAULT_UP, e.y);
    (m.uniforms.uKey.value as THREE.Vector3).copy(STUDIO_DIRS.key).applyQuaternion(yaw).transformDirection(cam.matrixWorldInverse);
    (m.uniforms.uRim.value as THREE.Vector3).copy(STUDIO_DIRS.rim).applyQuaternion(yaw).transformDirection(cam.matrixWorldInverse);
    m.uniformsNeedUpdate = true;
  };
  return mesh;
}

/** The head of the scan as one welded surface (S-space): what createFur grows on. */
export function headSurface(clusters: readonly { geometry: THREE.BufferGeometry; origin: THREE.Vector3 }[], mask: THREE.Texture | null | undefined, field: HairField | null = null): FurSurface {
  const pos: number[] = [], nor: number[] = [], hair: number[] = [], comb: number[] = [], idx: number[] = [];
  const img = mask?.image as { data?: Uint8Array; width: number; height: number } | undefined;
  const weld = new Map<string, number>();
  for (const c of clusters) {
    const p = c.geometry.getAttribute('position'), n = c.geometry.getAttribute('normal'), uv = c.geometry.getAttribute('uv'), ix = c.geometry.getIndex(), tg = c.geometry.getAttribute('tangent');
    if (!p || !n || !ix) continue;
    const map = new Int32Array(p.count).fill(-1);
    for (let i = 0; i < p.count; i++) {
      const y = p.getY(i) + c.origin.y;
      if (y < 1.52) continue;
      const x = p.getX(i) + c.origin.x, z = p.getZ(i) + c.origin.z;
      const k = `${Math.round(x * 5e4)},${Math.round(y * 5e4)},${Math.round(z * 5e4)}`;
      let v = weld.get(k);
      if (v === undefined) {
        v = pos.length / 3;
        weld.set(k, v);
        pos.push(x, y, z);
        nor.push(n.getX(i), n.getY(i), n.getZ(i));
        let h = 0;
        if (img?.data && uv) {
          const u = Math.min(img.width - 1, Math.max(0, Math.floor(uv.getX(i) * img.width))), w = Math.min(img.height - 1, Math.max(0, Math.floor(uv.getY(i) * img.height)));
          h = img.data[(w * img.width + u) * 4 + 3] / 255;
        }
        hair.push(onEarBack(x, y, z) ? 0 : h);
        const ax = field && uv && tg ? hairAxis(field, uv.getX(i), uv.getY(i)) : null;
        if (ax && tg) {
          // (u along the tangent, v — down — against the bitangent cross(n, t) w)
          const N: V3 = [n.getX(i), n.getY(i), n.getZ(i)], t: V3 = [tg.getX(i), tg.getY(i), tg.getZ(i)], k = -ax[1] * tg.getW(i);
          comb.push(...unit([
            t[0] * ax[0] + (N[1] * t[2] - N[2] * t[1]) * k,
            t[1] * ax[0] + (N[2] * t[0] - N[0] * t[2]) * k,
            t[2] * ax[0] + (N[0] * t[1] - N[1] * t[0]) * k,
          ]));
        } else comb.push(0, 0, 0);
      }
      map[i] = v;
    }
    for (let i = 0; i < ix.count; i += 3) {
      const a = map[ix.getX(i)], b = map[ix.getX(i + 1)], d = map[ix.getX(i + 2)];
      if (a >= 0 && b >= 0 && d >= 0) idx.push(a, b, d);
    }
  }
  return { position: new Float32Array(pos), normal: new Float32Array(nor), hair: img?.data ? new Float32Array(hair) : null, comb: field ? new Float32Array(comb) : null, index: new Uint32Array(idx) };
}
