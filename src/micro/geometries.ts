/**
 * Procedural geometries of micro-structure prototypes, up to three levels of detail each.
 * Units: 1 = ProtoDef.size; local +Y = surface normal (base at y ≈ 0), +X = fibre direction
 * for tangent-oriented prototypes. Vertex colours (linear) give within-instance variation;
 * per-instance tint multiplies them. The fine detail (cell mosaics, capillaries, creases) is in the
 * shader (microGlsl.ts), the outlines are here.
 */
import * as THREE from 'three';
import { mosaicCap, PROTOS, type MicroKey } from './catalog';
import { hash4, Rng } from './random';

type Col = THREE.ColorRepresentation | ((x: number, y: number, z: number) => THREE.Color);

const _v = new THREE.Vector3();
const _n = new THREE.Vector3();
const _nm = new THREE.Matrix3();
const _c = new THREE.Color();

/** Merges transformed primitives into one indexed geometry with position/normal/color. */
class Geo {
  private pos: number[] = [];
  private nor: number[] = [];
  private col: number[] = [];
  private idx: number[] = [];
  /** Extra per-vertex attribute (name, components); vertices added without a value read 0. */
  private readonly ext: number[] = [];

  constructor(private readonly extName = '', private readonly extSize = 4) {}

  /** add() with one value of the extra attribute per vertex of `g`. */
  addExt(g: THREE.BufferGeometry, color: Col, value: (i: number) => readonly number[]): this {
    const base = this.pos.length / 3, n = g.getAttribute('position').count;
    while (this.ext.length < base * this.extSize) this.ext.push(0);
    for (let i = 0; i < n; i++) this.ext.push(...value(i));
    return this.add(g, color);
  }

  add(g: THREE.BufferGeometry, color: Col, m: THREE.Matrix4 = new THREE.Matrix4()): this {
    if (!g.getAttribute('normal')) g.computeVertexNormals();
    const p = g.getAttribute('position');
    const n = g.getAttribute('normal');
    _nm.getNormalMatrix(m);
    const base = this.pos.length / 3;
    const fixed = typeof color === 'function' ? null : new THREE.Color(color);
    for (let i = 0; i < p.count; i++) {
      _v.fromBufferAttribute(p, i).applyMatrix4(m);
      _n.fromBufferAttribute(n, i).applyMatrix3(_nm).normalize();
      this.pos.push(_v.x, _v.y, _v.z);
      this.nor.push(_n.x, _n.y, _n.z);
      const c = fixed ?? (color as (x: number, y: number, z: number) => THREE.Color)(_v.x, _v.y, _v.z);
      this.col.push(c.r, c.g, c.b);
    }
    if (g.index) for (let i = 0; i < g.index.count; i++) this.idx.push(base + g.index.getX(i));
    else for (let i = 0; i < p.count; i++) this.idx.push(base + i);
    g.dispose();
    return this;
  }

  build(): THREE.BufferGeometry {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.nor, 3));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.col, 3));
    const n = this.pos.length / 3;
    if (this.extName) {
      while (this.ext.length < n * this.extSize) this.ext.push(0);
      g.setAttribute(this.extName, new THREE.Float32BufferAttribute(this.ext, this.extSize));
    }
    g.setIndex(n > 65535 ? new THREE.Uint32BufferAttribute(this.idx, 1) : new THREE.Uint16BufferAttribute(this.idx, 1));
    g.computeBoundingSphere();
    g.computeBoundingBox();
    return g;
  }
}

// ───────────────────────────── helpers ─────────────────────────────

const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
const T = (x: number, y: number, z: number) => new THREE.Matrix4().makeTranslation(x, y, z);
const S = (x: number, y: number, z: number) => new THREE.Matrix4().makeScale(x, y, z);

/** Linear colour from sRGB hex. */
const C = (hex: number) => new THREE.Color(hex);

/** Lathe around +Y from (radius, y) points ordered bottom → top (outward normals). */
function lathe(pts: [number, number][], segments: number): THREE.BufferGeometry {
  return new THREE.LatheGeometry(pts.map(([r, y]) => new THREE.Vector2(Math.max(r, 0), y)), segments);
}

const rotZ = (a: number) => new THREE.Matrix4().makeRotationZ(a);

// ───────────────────────────── prototypes ─────────────────────────────

/** Smooth value noise −1…1 (shapes that must differ from a sphere: folds of a white cell). */
function vnoise(x: number, y: number, z: number, seed = 0): number {
  const X = Math.floor(x), Y = Math.floor(y), Z = Math.floor(z);
  const f = (t: number) => t * t * (3 - 2 * t);
  const u = f(x - X), v = f(y - Y), w = f(z - Z);
  let r = 0;
  for (let i = 0; i < 8; i++) {
    const a = i & 1, b = (i >> 1) & 1, c = i >> 2;
    r += (hash4(X + a, Y + b, Z + c, seed) / 4294967296) * (a ? u : 1 - u) * (b ? v : 1 - v) * (c ? w : 1 - w);
  }
  return r * 2 - 1;
}

/**
 * Top of a cell in a continuous sheet: a dome y(r), the same for every cell and wider than the
 * cell's share of the surface. Where two of them overlap the depth buffer keeps the higher one, and
 * two equal domes are equally high exactly on the line halfway between their centres — so jittered
 * instances turn into a gapless mosaic of irregular polygons with a crease at every border, whatever
 * the neighbours are. The rim dives under the tissue surface.
 */
function sheet(radius: number, top: number, drop: number, power: number, segments: number, rings: number): THREE.BufferGeometry {
  const pts: [number, number][] = [[radius * 1.04, top - drop - 0.12]];
  for (let i = rings; i >= 0; i--) {
    const t = i / rings;
    pts.push([radius * t, top - drop * Math.pow(t, power)]);
  }
  return lathe(pts, segments);
}

/**
 * A villus on its share of the floor (mosaicGlsl.ts villi): places s along the way out — 0 the tip,
 * 0.74 the foot of the finger, 1 the common border of the floors, above 1 the skirt.
 */
function villi(lod: number): THREE.BufferGeometry {
  const rings = [
    [0.03, 0.07, 0.11, 0.15, 0.19, 0.225, 0.26, 0.31, 0.37, 0.43, 0.49, 0.55, 0.6, 0.64, 0.68, 0.71, 0.74, 0.8, 0.88, 1, 1.12],
    [0.05, 0.11, 0.17, 0.23, 0.29, 0.4, 0.51, 0.61, 0.68, 0.74, 0.86, 1, 1.12],
    [0.08, 0.17, 0.27, 0.45, 0.63, 0.74, 1, 1.12],
  ][lod];
  return polar(rings, [28, 16, 9][lod], (s, th) => {
    const q = Math.min(s / 0.74, 1), r = s > 0.74 ? 0.13 + (0.3 - 0.13) * Math.min((s - 0.74) / 0.26, 1) : 0.1 * Math.min(q * 3, 1);
    return V(r * Math.cos(th), s > 1 ? -0.1 : 0.1 + 0.98 * (1 - q), r * Math.sin(th));
  });
}

/**
 * A ciliated cell (or, variant 1, a goblet cell) of the respiratory epithelium. The cell top is a
 * sheet() dome. A cilium is a tapered ribbon the vertex shader turns to the lens and bends by the beat
 * (attribute aCil: root x, root z, height along the cilium 0…1, length; position.x − root = half its
 * width): round to look at for two triangles a step, so that a cell can have as many as it needs. Real
 * proportions: 6–7 µm long, 0.25 µm thick; ≈ 200 per cell in life, 150 here. Farther off a dark soft
 * sheet (aCil.w = −1) stands for the depth of the carpet between them.
 */
function cilia(lod: number, variant: number): THREE.BufferGeometry {
  const geo = new Geo('aCil', 4);
  const goblet = variant === 1;
  const R = 1.02, top = goblet ? 0.62 : 0.36, drop = goblet ? 0.56 : 0.3, pw = goblet ? 2.2 : 2.4;
  const height = (r: number) => top - drop * Math.pow(Math.min(r / R, 1), pw);
  if (goblet || lod < 2) {
    const rings = goblet ? [9, 6, 4][lod] : [7, 3][lod], around = goblet ? [32, 20, 12][lod] : [30, 14][lod];
    geo.addExt(sheet(R, top, drop, pw, around, rings), 0xffffff, () => [goblet ? 1 : 0, 0, 0, 0]);
  }
  if (goblet) return geo.build();
  const rng = new Rng(11);
  if (lod > 0) {
    const h = [0, 0.34, 0.52][lod], n = [0, 12, 10][lod];
    const ring = [0.55, 1.05].map((r, k) => Array.from({ length: n }, (_, j) => {
      const a = ((j + 0.5 * k) / n) * Math.PI * 2;
      return V(r * 0.74 * Math.cos(a), top + h - 0.3 * k, r * 0.74 * Math.sin(a));
    }));
    geo.addExt(ringGrid(ring, V(0, top + h, 0)), 0xffffff, () => [0, 0, h, -1]);
  }
  const N = [150, 92, 42][lod], seg = [6, 3, 2][lod], thick = [1, 1.1, 1.35][lod];
  const pos: number[] = [], nor: number[] = [], idx: number[] = [], ext: number[][] = [];
  for (let i = 0; i < N; i++) {
    // sunflower spiral with a little disorder: even cover, no rows
    const r = 0.66 * Math.sqrt((i + 0.5) / N), a = i * 2.399963 + rng.sym(0.3);
    const x = r * Math.cos(a) + rng.sym(0.025), z = r * Math.sin(a) + rng.sym(0.025);
    const len = rng.range(0.82, 1.1), y0 = height(Math.hypot(x, z)) - 0.02, b = pos.length / 3;
    for (let k = 0; k <= seg; k++) {
      const t = k / seg, w = 0.0225 * thick * (t > 0.99 ? 0.42 : 1 - 0.28 * t);
      pos.push(x - w, y0 + t * len, z, x + w, y0 + t * len, z);
      nor.push(-1, 0, 0, 1, 0, 0);
      ext.push([x, z, t, len], [x, z, t, len]);
      if (k < seg) idx.push(b + 2 * k, b + 2 * k + 1, b + 2 * k + 2, b + 2 * k + 1, b + 2 * k + 3, b + 2 * k + 2);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setIndex(idx);
  geo.addExt(g, 0xffffff, (v) => ext[v]);
  return geo.build();
}

/**
 * Indexed grid of rings (each `n` points, closed around) with an optional pole before the first
 * ring; normals smooth across the seam (computeVertexNormals on shared vertices).
 */
function ringGrid(rings: THREE.Vector3[][], pole?: THREE.Vector3): THREE.BufferGeometry {
  const n = rings[0].length;
  const pos: number[] = [];
  const idx: number[] = [];
  const o = pole ? 1 : 0;
  if (pole) pos.push(pole.x, pole.y, pole.z);
  for (const r of rings) for (const p of r) pos.push(p.x, p.y, p.z);
  if (pole) for (let j = 0; j < n; j++) idx.push(0, o + (j + 1) % n, o + j);
  for (let i = 0; i + 1 < rings.length; i++) {
    for (let j = 0; j < n; j++) {
      const a = o + i * n + j, b = o + i * n + (j + 1) % n, c = a + n, d = b + n;
      idx.push(a, d, c, a, b, d);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/**
 * One alveolus: a cup standing in the wall, open to the air. Shape constants shared with the shader
 * (microGlsl.ts alveolusGlsl), which draws the cup's outline from the walls it shares with the
 * neighbours; the geometry built here is the lone cup (no neighbours). Units of size (0.36 mm).
 *  cap     radius where there is no neighbour,
 *  septum  half-thickness of the wall between two alveoli (7 µm between the two: real),
 *  height  crest above the instance's origin, floor: bottom of the cup (the tissue is at y = embed),
 *  mouth   polar angle where the wall ends: a little > π/2, the mouth is hardly narrower than the belly,
 *  lip     height of the rounded entrance ring,
 *  apron   width of the shoulder running out into the tissue where there is no neighbour,
 *  low     how much lower the crest is on a side without a neighbour (the last alveoli are shallow
 *          dimples of the duct's wall, not pots standing on it).
 */
export const ALVEOLUS = { cap: 0.62, septum: 0.01, height: 0.46, floor: 0.12, mouth: 1.74, lip: 0.012, apron: 0.22, low: 0.7 };

/** Scale of the place along the way out stored in the normals of a polar grid. */
export const POLAR_S = 1.25;

/**
 * Polar grid of a cell in a mosaic (mosaicGlsl.ts): `point(s, angle)` is the lone cell; the vertex
 * shader computes the real positions and normals (all vertex attributes are taken), so `normal`
 * carries the direction from the axis (x, z) and the place along the way out, s / POLAR_S (y).
 */
function polar(rings: readonly number[], n: number, point: (s: number, th: number) => THREE.Vector3, stretch: readonly [number, number] = [1, 1]): THREE.BufferGeometry {
  // (an elongated cell needs more directions towards its ends)
  const at = (j: number) => Math.atan2(stretch[1] * Math.sin((j / n) * Math.PI * 2), stretch[0] * Math.cos((j / n) * Math.PI * 2));
  const g = ringGrid(rings.map((s) => Array.from({ length: n }, (_, j) => point(s, at(j)))), point(0, 0));
  const nor = g.getAttribute('normal');
  nor.setXYZ(0, 1, 0, 0);
  rings.forEach((s, k) => {
    const y = s / POLAR_S, c = Math.sqrt(1 - y * y);
    for (let j = 0; j < n; j++) nor.setXYZ(1 + k * n + j, c * Math.cos(at(j)), y, c * Math.sin(at(j)));
  });
  return new Geo().add(g, 0xffffff).build();
}

/** Cell of a flat sheet: a disc with the radii of the lone cell, `h` high, and the skirt. */
const cell = (key: MicroKey, h: number) => (lod: number): THREE.BufferGeometry => {
  const mosaic = PROTOS.find((p) => p.key === key)!.mosaic;
  const [rx, rz] = mosaicCap(mosaic);
  const rings = [
    [0.07, 0.15, 0.23, 0.31, 0.38, 0.42, 0.47, 0.54, 0.62, 0.7, 0.78, 0.85, 0.91, 0.96, 1, 1.12],
    [0.16, 0.3, 0.42, 0.54, 0.7, 0.84, 0.94, 1, 1.12],
    [0.25, 0.42, 0.7, 1, 1.12],
  ][lod];
  return polar(rings, [40, 24, 14][lod], (s, th) => {
    const r = Math.min(s, 1) / Math.hypot(Math.cos(th) / rx, Math.sin(th) / rz);
    return V(r * Math.cos(th), s > 1 ? 0 : h, r * Math.sin(th));
  }, mosaic?.stretch);
};

function alveoli(lod: number): THREE.BufferGeometry {
  const A = ALVEOLUS;
  const NA = [48, 28, 17][lod];
  const S = [
    [0.05, 0.12, 0.19, 0.26, 0.33, 0.4, 0.47, 0.54, 0.61, 0.68, 0.74, 0.8, 0.83, 0.86, 0.9, 0.95, 1, 1.04, 1.08, 1.12, 1.16, 1.2],
    [0.09, 0.2, 0.31, 0.42, 0.53, 0.64, 0.73, 0.8, 0.85, 0.91, 1, 1.07, 1.14, 1.2],
    [0.16, 0.34, 0.52, 0.67, 0.8, 0.89, 1, 1.1, 1.2],
  ][lod];
  const cup = (s: number, th: number) => {
    const t = Math.min(s / 0.8, 1), psi = t * A.mouth, l = THREE.MathUtils.clamp((s - 0.8) / 0.2, 0, 1), o = Math.max(s - 1, 0) * 5;
    const ri = (A.cap - A.septum) * Math.sin(psi), w = 0.5 * (l * l * (3 - 2 * l) + l);
    const r = ri + (A.cap - ri) * w + A.apron * Math.sin(o * Math.PI / 2);
    const h = A.floor + (A.height - A.lip - A.floor) * (1 - Math.cos(psi)) / (1 - Math.cos(A.mouth)) + A.lip * Math.sin(l * Math.PI / 2) - (A.height + 0.12) * (1 - Math.cos(o * Math.PI / 2));
    return V(r * Math.cos(th), h, r * Math.sin(th));
  };
  return polar(S, NA, cup);
}

function rbc(lod: number): THREE.BufferGeometry {
  // Evans–Fung biconcave profile, diameter 7.82 µm → 1 unit
  const half = (x: number) => (0.5 * Math.sqrt(Math.max(0, 1 - x * x)) * (0.81 + 7.83 * x * x - 4.39 * x ** 4)) / 7.82;
  const n = [17, 10, 6][lod];
  // samples denser towards the rim, where the profile turns
  const xs = Array.from({ length: n + 1 }, (_, i) => Math.sin(Math.pow(i / n, 0.92) * Math.PI / 2));
  const pts: [number, number][] = [];
  for (const x of xs) pts.push([0.5 * x, -half(x)]);
  for (let i = xs.length - 2; i >= 0; i--) pts.push([0.5 * xs[i], half(xs[i])]);
  return new Geo().add(lathe(pts, [64, 30, 14][lod]), 0xffffff).build();
}

/** White cell (≈ 12 µm): a sphere covered with folds and short ruffles. */
function leukocyte(lod: number): THREE.BufferGeometry {
  const g = new THREE.SphereGeometry(0.5, [72, 36, 18][lod], [46, 24, 12][lod]);
  const p = g.getAttribute('position');
  const fold = new Map<string, number>();
  const key = (x: number, y: number, z: number) => `${x.toFixed(3)},${y.toFixed(3)},${z.toFixed(3)}`;
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i) * 2, y = p.getY(i) * 2, z = p.getZ(i) * 2;
    const w = vnoise(x * 2 + 5, y * 2, z * 2, 1) * 0.9;
    const a = 1 - Math.abs(vnoise(x * 5 + w, y * 5 + w, z * 5, 2)) * 2.2, b = 1 - Math.abs(vnoise(x * 9 - w, y * 9, z * 9 + w, 3)) * 2.2;
    const r = 0.5 * (0.93 + 0.05 * vnoise(x * 1.4, y * 1.4, z * 1.4, 4) + 0.085 * Math.max(a, 0) ** 2 + 0.035 * Math.max(b, 0) ** 2);
    p.setXYZ(i, x * r, y * r, z * r);
    fold.set(key(x * r, y * r, z * r), THREE.MathUtils.clamp((r / 0.5 - 0.9) / 0.13, 0, 1));
  }
  g.deleteAttribute('normal');
  g.computeVertexNormals();
  weld(g);
  const low = C(0x8a6a80), high = C(0xdcc6c4);
  return new Geo().add(g, (x, y, z) => _c.copy(low).lerp(high, fold.get(key(x, y, z)) ?? 0.5)).build();
}

/** Resting platelet (≈ 2.6 µm): a smooth lens with a rounded rim, a little oval and bent. */
function platelet(lod: number): THREE.BufferGeometry {
  const n = [12, 8, 5][lod], prof: [number, number][] = [];
  for (let i = 0; i <= n; i++) {
    const a = -Math.PI / 2 + (i / n) * Math.PI;
    prof.push([0.5 * Math.pow(Math.max(Math.cos(a), 0), 0.8), 0.19 * Math.sin(a)]);
  }
  const g = lathe(prof, [40, 22, 12][lod]);
  const p = g.getAttribute('position');
  for (let i = 0; i < p.count; i++) {
    const x = p.getX(i), z = p.getZ(i);
    p.setXYZ(i, x * (1.06 + 0.1 * z), p.getY(i) + 0.16 * x * x - 0.08 * z * x, z * 0.94);
  }
  g.deleteAttribute('normal');
  g.computeVertexNormals();
  weld(g);
  return new Geo().add(g, C(0xd9b09a)).build();
}

/** Average the normals of vertices at the same place (the seam and the poles of a displaced sphere). */
function weld(g: THREE.BufferGeometry): void {
  const p = g.getAttribute('position'), n = g.getAttribute('normal');
  const at = new Map<string, number[]>();
  for (let i = 0; i < p.count; i++) {
    const k = `${p.getX(i).toFixed(4)},${p.getY(i).toFixed(4)},${p.getZ(i).toFixed(4)}`;
    const l = at.get(k);
    if (l) l.push(i); else at.set(k, [i]);
  }
  for (const l of at.values()) {
    if (l.length < 2) continue;
    _n.set(0, 0, 0);
    for (const i of l) _n.add(_v.fromBufferAttribute(n, i));
    _n.normalize();
    for (const i of l) n.setXYZ(i, _n.x, _n.y, _n.z);
  }
}

/**
 * Smooth tapered tube along a curve through `pts` (radii at the points), the ends closed by round
 * caps. `radial` corners, `segs` steps.
 */
function strand(pts: readonly THREE.Vector3[], radii: readonly number[], radial: number, segs: number): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3([...pts], false, 'centripetal');
  const n = V(0, 0, 0), b = V(0, 0, 0), t = V(0, 0, 0), t0 = V(0, 0, 0), p = V(0, 0, 0);
  curve.getTangent(0, t0);
  n.set(Math.abs(t0.y) < 0.9 ? 0 : 1, Math.abs(t0.y) < 0.9 ? 1 : 0, 0).addScaledVector(t0, -(Math.abs(t0.y) < 0.9 ? t0.y : t0.x)).normalize();
  const rings: THREE.Vector3[][] = [];
  const rad = (u: number) => {
    const x = u * (radii.length - 1), i = Math.min(Math.floor(x), radii.length - 2);
    return radii[i] + (radii[i + 1] - radii[i]) * (x - i);
  };
  for (let i = 0; i <= segs; i++) {
    const u = i / segs;
    curve.getPoint(u, p);
    curve.getTangent(u, t);
    n.addScaledVector(t, -n.dot(t)).normalize();
    b.crossVectors(t, n);
    const r = rad(u);
    const ring = (at: THREE.Vector3, k: number) => Array.from({ length: radial }, (_, j) => {
      const a = (j / radial) * Math.PI * 2;
      return at.clone().addScaledVector(n, Math.cos(a) * k).addScaledVector(b, Math.sin(a) * k);
    });
    const cap = radial > 6 ? [[0.95, 0.03], [0.72, 0.66], [0.38, 0.92]] : radial > 4 ? [[0.95, 0.03], [0.6, 0.76]] : [[0.75, 0.02]];
    if (i === 0) for (const [d, k] of cap) rings.push(ring(p.clone().addScaledVector(t, -r * d), r * k));
    rings.push(ring(p, r));
    if (i === segs) for (const [d, k] of [...cap].reverse()) rings.push(ring(p.clone().addScaledVector(t, r * d), r * k));
  }
  return ringGrid(rings);
}

/** Smooth ellipsoid. */
const ellipsoid = (rx: number, ry: number, rz: number, w: number, h: number) => new THREE.SphereGeometry(1, w, h).applyMatrix4(S(rx, ry, rz));

/**
 * Pyramidal neuron: soma drawn out into the apical dendrite, branching dendrites, a thin axon.
 * Attribute aCil.x = way along the cell from the soma (the shader runs the impulses along it),
 * y = 1 on the axon.
 */
function neurons(lod: number): THREE.BufferGeometry {
  const geo = new Geo('aCil', 4);
  const rng = new Rng(7);
  const radial = [7, 5, 4][lod], step = [0.045, 0.09, 0.18][lod], depthMax = [2, 2, 1][lod];
  const soma = C(0xd9a08c), dend = C(0xc98f86), axon = C(0xd8b27c);
  // (way: distance of the root from the soma; the points of a strand are evenly spread along it)
  const wire = (pts: THREE.Vector3[], radii: number[], col: THREE.Color, way: number, ax: number) => {
    let len = 0;
    for (let i = 1; i < pts.length; i++) len += pts[i].distanceTo(pts[i - 1]);
    const segs = Math.max(2, Math.round(len / step));
    geo.addExt(strand(pts, radii, radial, segs), col, (i) => [way + len * Math.min(Math.max((Math.floor(i / radial) - (radial > 6 ? 3 : radial > 4 ? 2 : 1)) / segs, 0), 1), ax, 0, 0]);
    return way + len;
  };
  const branch = (a: THREE.Vector3, dir: THREE.Vector3, len: number, r: number, depth: number, way: number, col: THREE.Color) => {
    const side = V(-dir.z, rng.sym(0.6), dir.x).multiplyScalar(len * rng.sym(0.3));
    const m = a.clone().addScaledVector(dir, len * 0.5).add(side), b = a.clone().addScaledVector(dir, len);
    b.y = Math.max(b.y, 0.012);
    const w = wire([a, m, b], [r, r * 0.72, r * 0.5], col, way, 0);
    if (depth <= 0) return;
    const d = b.clone().sub(m).normalize();
    for (const s of [-1, 1]) {
      const d2 = d.clone().applyAxisAngle(V(0, 1, 0), s * rng.range(0.35, 0.75)).add(V(0, rng.sym(0.3), 0)).normalize();
      branch(b, d2, len * rng.range(0.55, 0.85), r * 0.55, depth - 1, w, col);
    }
  };
  // soma: a pyramid with rounded corners running into the apical dendrite
  geo.addExt(lathe([[0, -0.03], [0.05, -0.02], [0.078, 0.02], [0.08, 0.06], [0.062, 0.11], [0.04, 0.16], [0.028, 0.21], [0.0235, 0.26]], [16, 10, 7][lod]), soma, () => [0, 0, 0, 0]);
  const tip = V(0.03, 0.62, 0.02);
  const w = wire([V(0, 0.25, 0), V(-0.015, 0.42, 0.012), tip], [0.0235, 0.017, 0.012], dend, 0.2, 0);
  for (let i = 0; i < 4; i++) {
    const a = i * 1.571 + rng.sym(0.4);
    branch(tip, V(Math.cos(a) * 0.8, rng.range(0.1, 0.7), Math.sin(a) * 0.8).normalize(), rng.range(0.13, 0.2), 0.0085, depthMax - 1, w, dend);
  }
  // side branches of the apical dendrite and the skirt of basal dendrites
  for (let i = 0; i < 3; i++) {
    const a = i * 2.1 + rng.sym(0.4), y = 0.32 + i * 0.09;
    branch(V(0, y, 0), V(Math.cos(a), 0.35, Math.sin(a)).normalize(), rng.range(0.16, 0.24), 0.009, depthMax - 1, 0.3, dend);
  }
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2 + rng.sym(0.3);
    branch(V(Math.cos(a) * 0.055, 0.02, Math.sin(a) * 0.055), V(Math.cos(a), rng.range(-0.1, 0.12), Math.sin(a)).normalize(), rng.range(0.2, 0.3), 0.0165, depthMax - 1, 0.05, dend);
  }
  // axon: leaves along the surface to the neighbours
  wire([V(0.02, -0.01, 0.01), V(0.2, 0.012, 0.13), V(0.5, 0.02, 0.06), V(0.85, 0.014, 0.22), V(1.25, 0.012, 0.12)], [0.012, 0.0075, 0.007, 0.007, 0.006], axon, 0, 1);
  return geo.build();
}

/**
 * Retina pieces, dimensions in micrometres (scaled by `sizeUm` = the prototype's size). y = 0 is the
 * wall — the pigment epithelium on the choroid — and +Y points into the eye, towards the light. The
 * retina is "inverted": light crosses the nerve-fibre layer, the ganglion and bipolar cells and the
 * photoreceptor nuclei before it reaches the outer segments, which dip into the pigment epithelium.
 */
function retinaKit(sizeUm: number, lod: number) {
  const geo = new Geo();
  const k = 1 / sizeUm, q = [8, 6, 4][lod];
  const v = (x: number, y: number, z: number) => V(x * k, y * k, z * k);
  const col = {
    rpe: C(0x2c1610), rodOut: C(0xa23f52), rodIn: C(0xc99a86), coneOut: C(0xc4742f), coneIn: C(0xd9b27e),
    nucleus: C(0x7c5a86), fibre: C(0xb98d84), synapse: C(0xb0707c), bipolar: C(0xb5798f), ganglion: C(0xbf8668),
    nerve: C(0x8f6f60),
  };
  /** Outline of a round nucleus (centre height, radius) between two thin fibres of radius `r0`. */
  const ball = (y: number, r: number, r0: number): [number, number][] => {
    const a0 = Math.acos(Math.min(r0 / r, 1)), n = [6, 3, 2][lod];
    return Array.from({ length: n + 1 }, (_, i) => { const a = -a0 + (2 * a0 * i) / n; return [r * Math.cos(a), y + r * 1.15 * Math.sin(a)]; });
  };
  const kit = {
    geo, col, v, k, q,
    line(pts: [number, number, number][], radii: number[], c: THREE.Color, segs: number, radial = q): void {
      geo.add(strand(pts.map((p) => v(...p)), radii.map((r) => r * k), radial, segs), c);
    },
    ell(x: number, y: number, z: number, rx: number, ry: number, rz: number, c: THREE.Color, w = q + 2, h = Math.max(4, q - 1)): void {
      geo.add(ellipsoid(rx * k, ry * k, rz * k, w, h), c, T(x * k, y * k, z * k));
    },
    /** One body of revolution around the vertical through (x, z): [radius, height] in µm, a colour per height. */
    spin(x: number, z: number, prof: [number, number][], c: (y: number) => THREE.Color, n = q): void {
      geo.add(lathe(prof.map(([r, y]) => [r * k, y * k]), n), (_x, y) => c(y / k), T(x * k, 0, z * k));
    },
    /** Pigment epithelium: a dark floor of cells the outer segments dip into. */
    rpe(r: number): void {
      geo.add(sheet(r * k, 4 * k, 5 * k, 2.4, [20, 14, 7][lod], [3, 3, 2][lod]), col.rpe);
    },
    /** Rod: outer segment (rhodopsin, at the wall) → inner segment → nucleus → synaptic spherule. */
    rod(x: number, z: number, dy: number): void {
      const prof: [number, number][] = [
        ...([[[1.15, 1.5], [1.15, 25.4], [0.7, 26.2], [1.4, 27.4], [1.35, 37]], [[1.15, 1.5], [0.8, 26.2], [1.4, 28]], [[1.1, 6], [1.3, 28]]][lod] as [number, number][]),
        ...ball(43.6 + dy, 2.35, 0.5),
        ...([[[0.45, 51], [1.15, 52.4], [0.9, 53.8], [0, 54.2]], [[0.45, 51], [1.1, 53], [0, 54.2]], [[0, 52]]][lod] as [number, number][]),
      ];
      kit.spin(x, z, prof, (y) => (y < 26 ? col.rodOut : y < 38 ? col.rodIn : y > 41 + dy && y < 46.4 + dy ? col.nucleus : y > 51.5 ? col.synapse : col.fibre), [8, 6, 5][lod]);
    },
    /** Cone: tapered outer segment pointing at the wall → fat inner segment → nucleus → pedicle. */
    cone(x: number, z: number, slim = 1): void {
      const w = slim;
      const prof: [number, number][] = [
        ...([[[0, 6.5], [0.5 * w, 7], [1.2 * w, 14], [1.9 * w, 21.4], [1.2 * w, 22.4], [2.5 * w, 24.5], [3.1 * w, 28.5], [2.7 * w, 33], [1.2 * w, 36.4]], [[0, 6.5], [1.9 * w, 21.4], [1.2 * w, 22.4], [3.0 * w, 27], [2.7 * w, 33], [1.1 * w, 37]], [[0.6 * w, 8], [1.9 * w, 21.4], [3.0 * w, 28]]][lod] as [number, number][]),
        ...ball(41.6, 2.7 * w, 0.8 * w),
        ...([[[0.65 * w, 50], [2.2 * w, 51.6], [2.1 * w, 52.8], [0, 53.2]], [[0.65 * w, 50], [2.2 * w, 52], [0, 53.2]], [[0, 52.6]]][lod] as [number, number][]),
      ];
      kit.spin(x, z, prof, (y) => (y < 22 ? col.coneOut : y < 36 ? col.coneIn : y > 38.8 && y < 44.4 ? col.nucleus : y > 51 ? col.synapse : col.fibre), [12, 8, 5][lod]);
    },
  };
  return kit;
}

/** Places of n receptors around the middle one: rings with a little disorder. */
function around(n: number, step: number, seed: number): [number, number][] {
  const rng = new Rng(seed);
  return Array.from({ length: n }, (_, i) => {
    const r = step * Math.sqrt(i + 1.1), a = i * 2.399963;
    return [r * Math.cos(a) + rng.sym(step * 0.12), r * Math.sin(a) + rng.sym(step * 0.12)];
  });
}

/** Photoreceptor layer: one cone among rods on the pigment epithelium (size 40 µm). */
function photoreceptors(lod: number): THREE.BufferGeometry {
  const r = retinaKit(40, lod);
  r.rpe(11);
  r.cone(0, 0);
  around(7, 3.5, 5).forEach(([x, z], i) => r.rod(x, z, (i % 3) * 3));
  return r.geo.build();
}

/** Fovea centralis: only slender cones, densely packed (size 50 µm). */
function cones(lod: number): THREE.BufferGeometry {
  const r = retinaKit(50, lod);
  r.rpe(9.5);
  r.cone(0, 0, 0.62);
  for (const [x, z] of around(9, 2.35, 6)) r.cone(x, z, 0.62);
  return r.geo.build();
}

/**
 * The retina as seen from the vitreous (size 100 µm), all layers in their true order: on top the
 * nerve-fibre layer (unmyelinated ganglion-cell axons gathered in bundles that run towards the optic
 * disc), under it a ganglion cell and bipolar cells, then the photoreceptors — nuclei up, outer
 * segments down in the pigment epithelium. The photoreceptors show between the fibre bundles.
 * Fibres run along local Z: on the spherical fundus the micro system's fibre direction (local X) is
 * world up projected on the wall, so local Z is horizontal at the back of the eye — the direction of
 * the papillomacular bundle — and meridional (towards the back of the eye) near the equator.
 */
function retina(lod: number, variant: number): THREE.BufferGeometry {
  const r = retinaKit(100, lod);
  const { col } = r, rng = new Rng(21);
  r.rpe(27);
  r.cone(0, 0);
  around([15, 13, 8][lod], [4.0, 4.3, 5.4][lod], 8).forEach(([x, z], i) => r.rod(x, z, (i % 3) * 3));
  // bipolar cells: dendrites from the receptor terminals, the axon up to the ganglion cell
  for (const [x, z] of [[-3.5, 4], [6, 6.5], [-8, -5]].slice(0, 3 - lod)) {
    r.ell(x, 62, z, 2.5, 3.4, 2.5, col.bipolar);
    r.line([[x * 0.5, 53, z * 0.4], [x * 0.9, 56, z * 0.8], [x, 60, z]], [0.4, 0.5, 0.8], col.bipolar, 3, 4);
    if (lod < 2) r.line([[x, 64.5, z], [x * 0.5 + 2, 68, z * 0.5 - 2], [4.5, 71.5, -4]], [0.7, 0.45, 0.5], col.bipolar, 4, 4);
  }
  // ganglion cell, its axon joining the bundle; variant 1: a capillary of the inner plexus instead
  // (its ends dive between the nuclei below, a branch leaves it: the vessels of neighbours make a net)
  if (variant === 1) {
    const red = C(0x7a2220), rad = [12, 8, 5][lod];
    r.line([[1, 38, -50], [3, 56, -41], [0, 69, -27], [5, 74.5, -11], [3, 75.5, 6], [7, 73, 22], [4, 61, 36], [6, 40, 47]], [2.1, 2.4, 2.6, 2.7, 2.7, 2.6, 2.3, 2.1], red, [30, 16, 8][lod], rad);
    r.line([[4, 75, -4], [11, 75, 5], [20, 71, 12], [28, 58, 17], [33, 38, 20]], [2.2, 2.0, 1.9, 1.9, 1.8], red, [16, 9, 5][lod], rad);
  } else r.ell(6, 74, -6, 5.2, 4.3, 5.2, col.ganglion, r.q + 5, r.q + 1);
  if (variant === 0) r.line([[6.8, 77, -4], [8.6, 80.6, 1], [9.4, 82, 9], [9.6, 82.2, 20]], [1.3, 0.8, 0.7, 0.6], col.ganglion, [8, 5, 3][lod], Math.max(4, r.q - 2));
  for (let i = 0; i < (variant ? 0 : [4, 3, 0][lod]); i++) {
    const a = i * 1.6 + 0.6;
    r.line([[6 + 4 * Math.cos(a), 73, -6 + 4 * Math.sin(a)], [6 + 9 * Math.cos(a + 0.3), 71 + rng.sym(1), -6 + 9 * Math.sin(a + 0.3)], [6 + 14 * Math.cos(a), 69, -6 + 14 * Math.sin(a)]], [1.0, 0.55, 0.3], col.ganglion, 5, 4);
  }
  // the bundle of nerve fibres: thin axons lying side by side, longer than the spacing, so the
  // bundles of neighbouring instances run into each other
  const n = [5, 4, 2][lod];
  for (let i = 0; i < n; i++) {
    const x = 9 + (i - (n - 1) / 2) * [1.5, 1.9, 3.4][lod], y = 82.5 + rng.sym(1.2), w = rng.sym(2.2);
    r.line([[x + rng.sym(4), y - 20, -43], [x + w, y - 1.5, -22], [x - w, y + rng.sym(0.7), 2], [x + w * 0.6, y - 0.8, 22], [x + rng.sym(4), y - 20, 43]],
      [0.4, 0.58, 0.62, 0.58, 0.4], col.nerve, [16, 9, 5][lod], Math.max(4, r.q - 2));
  }
  return r.geo.build();
}

/**
 * Hair cell of the organ of Corti: the cuticular plate in the flat mosaic of the reticular lamina
 * and the bundle of stereocilia — three rows, each taller than the one before, in a shallow V.
 */
function hairCells(lod: number): THREE.BufferGeometry {
  const geo = new Geo();
  const rng = new Rng(4);
  geo.add(sheet(0.86, 0.14, 0.13, 3, [30, 20, 12][lod], [6, 5, 3][lod]), (x, _y, z) => {
    const r = Math.hypot(x, z);
    return _c.copy(C(0xc98f7a)).lerp(C(0x7d4038), THREE.MathUtils.smoothstep(r, 0.34, 0.6));
  });
  const per = [15, 11, 7][lod], radial = [6, 5, 4][lod];
  const heights = [0.24, 0.44, 0.7];
  const foot = C(0xb98876), tip = C(0xe9cdb2);
  for (let r = 0; r < 3; r++) {
    for (let i = 0; i < per; i++) {
      const t = (i / (per - 1)) * 2 - 1;
      const x = t * 0.36, z = -0.13 + r * 0.075 + (1 - Math.abs(t)) * -0.13 + Math.abs(t) * 0.12;
      const h = heights[r] * (1 - 0.16 * t * t) * rng.range(0.97, 1.03), w = [0.021, 0.024, 0.032][lod] * (per === 15 ? 1 : 1.1);
      // thin at the root (rootlet), round tip, leaning a little towards the taller row
      geo.add(strand([V(x, 0.12, z), V(x, 0.12 + h * 0.5, z + 0.004), V(x * 1.02, 0.12 + h, z + 0.02)], [w * 0.6, w, w, w * 0.92], radial, [5, 3, 2][lod]),
        (_x, y) => _c.copy(foot).lerp(tip, THREE.MathUtils.clamp((y - 0.12) / 0.5, 0, 1)));
    }
  }
  return geo.build();
}

/**
 * Segment of a fibre lying along local X (ProtoDef.lane): rings at the places `xs` with the radius
 * `r(x)`, only the upper part of the round (± `arc`): the underside is never seen. Attribute aCil = axis
 * height, axis z, kind, half-length; the shader (look `fibre`) bends the ends down into the next segment.
 */
function laneTube(geo: Geo, xs: readonly number[], r: (x: number) => number, y0: number, z0: number, kind: number, half: number, radial: number, arc = 2.2): void {
  const pos: number[] = [], nor: number[] = [], idx: number[] = [], n = radial + 1;
  for (const x of xs) {
    const slope = (r(x + 0.02) - r(x - 0.02)) / 0.04, k = 1 / Math.hypot(1, slope);
    for (let j = 0; j < n; j++) {
      const a = -arc + (2 * arc * j) / radial;
      pos.push(x, y0 + r(x) * Math.cos(a), z0 + r(x) * Math.sin(a));
      nor.push(-slope * k, Math.cos(a) * k, Math.sin(a) * k);
    }
  }
  for (let i = 0; i + 1 < xs.length; i++) for (let j = 0; j + 1 < n; j++) {
    const a = i * n + j, b = a + 1, c = a + n, d = c + 1;
    idx.push(a, b, c, b, d, c);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setIndex(idx);
  geo.addExt(g, 0xffffff, () => [y0, z0, kind, half]);
}

/** Places along a segment: `n` even steps over the raised part, denser where the ends dive. */
const laneSteps = (half: number, n: number, ends: readonly number[], mid: readonly number[] = []): number[] => {
  const a = new Set<number>([0]);
  for (let i = 1; i <= n; i++) a.add((i / n) * half * 0.76);
  for (const e of ends) a.add(half * e);
  for (const m of mid) a.add(m);
  const up = [...a].sort((x, y) => x - y);
  return [...up.slice(1).reverse().map((x) => -x), ...up];
};

/**
 * Skeletal muscle fibre (50 µm thick, unit of size): endless, the segments of a lane overlap. Variant 1
 * has a capillary in the groove beside it. The shader draws the striation, the nuclei and the endomysium.
 */
function muscleFibers(lod: number, variant: number): THREE.BufferGeometry {
  const geo = new Geo('aCil', 4), half = 5.4;
  const ends = [[0.8, 0.85, 0.9, 0.95, 1], [0.84, 0.92, 1], [0.88, 1]][lod];
  laneTube(geo, laneSteps(half, [6, 4, 2][lod], ends), () => 0.5, 0.2, 0, 0, half, [24, 14, 8][lod]);
  if (variant === 1) laneTube(geo, laneSteps(half, [16, 9, 4][lod], ends), () => 0.062, 0.44, 0.44, 1, half, [10, 6, 4][lod], 3.1416);
  return geo.build();
}

/**
 * Myelinated nerve fibre (size 10 µm; the shader narrows it to a node of Ranvier in the middle of some
 * segments), thin unmyelinated fibres (kind 3) in the grooves beside it, and the loose tissue between
 * the fibres (kind 4), which closes the gaps over the nerve's wall.
 */
function axons(lod: number): THREE.BufferGeometry {
  const geo = new Geo('aCil', 4), half = 7.1;
  const ends = [[0.85, 0.89, 0.915, 0.94, 0.97, 1], [0.88, 0.94, 1], [0.89, 1]][lod];
  laneTube(geo, laneSteps(half, [6, 4, 2][lod], ends, [[0.06, 0.12, 0.2, 0.3, 0.42, 0.55], [0.1, 0.25, 0.5], [0.4]][lod]), () => 0.5, 0.24, 0, 2, half, [22, 13, 8][lod]);
  const thin: [number, number, number][] = [[0.3, 0.47, 0.1], [0.44, 0.38, 0.055], [0.41, 0.56, 0.065], [0.17, 0.6, 0.085]];
  for (const [y, z, w] of thin.slice(0, [4, 3, 1][lod])) laneTube(geo, laneSteps(half, [14, 8, 3][lod], ends), () => w, y, z, 3, half, [8, 5, 4][lod], 2.6);
  laneTube(geo, laneSteps(half, 1, [1]), () => 0.62, -0.5, 0.49, 4, half, 4, 0.9);
  return geo.build();
}

/**
 * Lingual papillae. Variant 0: filiform — a core with a crown of horny threads bent towards the
 * throat; variant 1: fungiform — a round smooth cap with the pores of its taste buds.
 */
function tasteBuds(lod: number, variant: number): THREE.BufferGeometry {
  const geo = new Geo();
  const n = [36, 20, 11][lod];
  const low = C(0x7c2c30), mid = C(0xc26a68), top = C(0xe2b6a2);
  if (variant === 1) {
    const prof: [number, number][] = [[0.85, -0.12], [0.62, 0.02], [0.53, 0.12], [0.485, 0.24], [0.475, 0.36], [0.5, 0.48], [0.56, 0.6], [0.64, 0.7], [0.705, 0.8], [0.73, 0.9], [0.71, 0.99], [0.64, 1.07], [0.53, 1.14], [0.38, 1.19], [0.2, 1.215], [0, 1.222]];
    geo.add(lathe(lod < 2 ? prof : prof.filter((_, i) => i % 2 === 0 || i === 15), n),
      (_x, y) => _c.copy(C(0x842f34)).lerp(C(0xd4716c), THREE.MathUtils.smoothstep(y, 0.1, 0.95)));
    return geo.build();
  }
  geo.add(lathe([[0.82, -0.14], [0.62, 0.0], [0.53, 0.08], [0.47, 0.16], [0.4, 0.36], [0.35, 0.56], [0.27, 0.74], [0.19, 0.83], [0.1, 0.88], [0, 0.9]], n),
    (_x, y) => _c.copy(low).lerp(mid, THREE.MathUtils.smoothstep(y, 0, 0.8)));
  const rng = new Rng(13), N = [10, 8, 5][lod];
  for (let i = 0; i < N; i++) {
    const a = (i / (N - 1)) * Math.PI * 2 + rng.sym(0.2), r = i === N - 1 ? 0 : 0.2, len = rng.range(0.45, 0.8) * (r ? 1 : 1.2);
    const x = r * Math.cos(a), z = r * Math.sin(a), y = r ? 0.7 : 0.82, w = rng.range(0.85, 1.1), lean = rng.range(0.16, 0.34);
    geo.add(strand([V(x, y - 0.12, z), V(x * 1.35 + 0.01, y + len * 0.3, z * 1.35), V(x * 1.6 + 0.3 * lean, y + len * 0.68, z * 1.55), V(x * 1.7 + lean, y + len, z * 1.6)],
      [0.1 * w, 0.088 * w, 0.06 * w, 0.026 * w], [12, 8, 5][lod], [12, 7, 3][lod]),
      (_x, yy) => _c.copy(mid).lerp(top, THREE.MathUtils.smoothstep(yy, 0.6, 1.3)));
  }
  return geo.build();
}

/**
 * Renal corpuscle in the cortex (size 0.25 mm): the tuft of capillary loops hanging from the vascular
 * pole inside Bowman's capsule, which is cut open; around it the convoluted tubules that fill the
 * cortex between the corpuscles.
 */
function nephrons(lod: number): THREE.BufferGeometry {
  const geo = new Geo();
  const rng = new Rng(5);
  const rad = [10, 7, 4][lod];
  // tubules: coils wandering over the surface, wide enough to meet those of the neighbours
  const pct = C(0xa3574a), dct = C(0xb97a62);
  // a tubule winds around the corpuscle in hairpins. Its course is a sine-generated curve (the shape of
  // a meandering river): the bend is spread evenly along the turn, nowhere tighter than the tube is wide
  const W = 1.9, J0 = 0.2818;
  const coil = (a0: number, a1: number, R: number, M: number, w: number, y: number, c: THREE.Color, ph: number) => {
    const k = [20, 15, 8][lod], turns = Math.max(1, Math.round(((a1 - a0) * R) / (M * J0))), n = turns * k, ds = M / k;
    const pts: THREE.Vector3[] = [];
    let along = 0, out = 0;
    for (let i = 0; i <= n; i++) {
      const s = (i / k) * Math.PI * 2, a = a0 + along / R, r = R + out + 0.04 * Math.sin(s * 0.37 + ph);
      pts.push(V(r * Math.cos(a), i === 0 || i === n ? -0.08 : y + 0.045 * Math.sin(s * 0.5 + ph), r * Math.sin(a)));
      const th = W * (0.94 + 0.06 * Math.sin(s * 0.23 + ph)) * Math.sin(((i + 0.5) / k) * Math.PI * 2);
      along += Math.cos(th) * ds; out += Math.sin(th) * ds;
      if (i % k === k - 1) out *= 0.6;
    }
    geo.add(strand(pts, pts.map(() => w), rad, n), c);
  };
  coil(0.2, 3.4, 0.62, 1.2, 0.082, 0.12, pct, 0);
  coil(3.5, 6.6, 0.64, 1.15, 0.078, 0.11, pct, 2.1);
  coil(1.0, 5.4, 0.86, 0.95, 0.06, 0.24, dct, 4.0);
  if (lod < 2) coil(4.6, 7.6, 0.98, 1.1, 0.075, 0.05, pct, 1.0);
  // capsule: an open thin cup with a rounded rim
  const cap: [number, number][] = [];
  for (let i = 0; i <= 9; i++) { const t = Math.PI * (0.98 - 0.62 * (i / 9)); cap.push([0.43 * Math.sin(t), 0.27 + 0.4 * Math.cos(t)]); }
  for (let i = 9; i >= 0; i--) { const t = Math.PI * (0.98 - 0.62 * (i / 9)); cap.push([0.405 * Math.sin(t), 0.275 + 0.375 * Math.cos(t)]); }
  geo.add(lathe(cap, [44, 24, 13][lod]), (_x, y) => _c.copy(C(0x7a3a32)).lerp(C(0xb9786a), THREE.MathUtils.smoothstep(y, 0, 0.42)));
  // glomerulus: loops out of the vascular pole
  const deep = C(0x5c0d0d), high = C(0xa82622);
  const L = [13, 9, 5][lod];
  for (let i = 0; i < L; i++) {
    const y = 1 - ((i + 0.5) / L) * 1.25, s = Math.sqrt(Math.max(1 - y * y, 0)), a = i * 2.399963;
    const d = V(s * Math.cos(a), y, s * Math.sin(a)), t = V(-Math.sin(a), rng.sym(0.6), Math.cos(a)).normalize(), c = V(0, 0.27, 0);
    const at = (k: number, m: number) => c.clone().addScaledVector(d, k).addScaledVector(t, m);
    geo.add(strand([V(0.02 * i / L, 0.06, 0), at(0.13, 0.05), at(0.27, 0.1), at(0.315, 0.02), at(0.29, -0.07), at(0.2, -0.1), at(0.2, 0.0), at(0.08, -0.05)], [0.03, 0.036, 0.04, 0.042, 0.04, 0.038, 0.036, 0.03].map((v) => v * [1, 1.1, 1.35][lod]), rad, [22, 13, 7][lod]),
      (x, yy, z) => _c.copy(deep).lerp(high, THREE.MathUtils.smoothstep(Math.hypot(x, yy - 0.27, z), 0.16, 0.34)));
  }
  // arterioles at the vascular pole
  geo.add(strand([V(0.3, 0.1, 0.2), V(0.46, 0.2, 0.3), V(0.68, 0.14, 0.34), V(0.95, 0.05, 0.5)], [0.05, 0.05, 0.045, 0.04], rad, [14, 8, 4][lod]), C(0x9c211b));
  return geo.build();
}

const BUILDERS: Record<MicroKey, (lod: number, variant: number) => THREE.BufferGeometry> = {
  villi, cilia, alveoli, rbc, leukocyte, platelet, neurons, photoreceptors,
  hair_cells: hairCells, muscle_fibers: muscleFibers, taste_buds: tasteBuds,
  nephrons, axons, retina, cones,
  skin_cells: cell('skin_cells', 0.13), epithelium: cell('epithelium', 0.2), endothelium: cell('endothelium', 0.08),
  hepatocytes: cell('hepatocytes', 0.3), adipocytes: cell('adipocytes', 0.5), gastric_pits: cell('gastric_pits', 0.36),
  crypts: cell('crypts', 0.32), osteons: cell('osteons', 0.13), chondrocytes: cell('chondrocytes', 0.33), cardiomyocytes: cell('cardiomyocytes', 0.13),
};

/** Prototypes with three levels of detail (the others have one geometry for all distances). */
const LOD_KEYS: ReadonlySet<MicroKey> = new Set<MicroKey>([
  'villi', 'cilia', 'rbc', 'leukocyte', 'platelet', 'neurons', 'photoreceptors', 'cones', 'retina', 'hair_cells',
  'muscle_fibers', 'axons', 'taste_buds', 'nephrons', ...PROTOS.filter((p) => p.mosaic).map((p) => p.key),
]);

/** Number of levels of detail of a prototype. */
export function microLods(key: MicroKey): number {
  return LOD_KEYS.has(key) ? 3 : 1;
}

/** Build the unit geometry of a prototype: level of detail 0 (full) … 2 (far), variant 0 or 1. */
export function buildMicroGeometry(key: MicroKey, lod = 0, variant = 0): THREE.BufferGeometry {
  return BUILDERS[key](Math.min(lod, microLods(key) - 1), variant);
}
