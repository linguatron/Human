/**
 * Procedural low-poly geometries of micro-structure prototypes.
 * Units: 1 = ProtoDef.size; local +Y = surface normal (base at y ≈ 0), +X = fibre direction
 * for tangent-oriented prototypes. Vertex colours (linear) give within-instance variation;
 * per-instance tint multiplies them.
 */
import * as THREE from 'three';
import type { MicroKey } from './catalog';
import { Rng } from './random';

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
/** Gradient colour function along local y between y0 and y1. */
const gradY = (a: number, b: number, y0: number, y1: number) => {
  const ca = C(a), cb = C(b);
  return (_x: number, y: number) => _c.copy(ca).lerp(cb, THREE.MathUtils.clamp((y - y0) / (y1 - y0), 0, 1));
};

/** Lathe around +Y from (radius, y) points ordered bottom → top (outward normals). */
function lathe(pts: [number, number][], segments: number): THREE.BufferGeometry {
  return new THREE.LatheGeometry(pts.map(([r, y]) => new THREE.Vector2(Math.max(r, 0), y)), segments);
}

/** Tapered tube from a to b (radii ra at a, rb at b). */
function tube(a: THREE.Vector3, b: THREE.Vector3, ra: number, rb: number, radial = 5, segs = 1, open = true): [THREE.BufferGeometry, THREE.Matrix4] {
  const d = new THREE.Vector3().subVectors(b, a);
  const len = d.length();
  const g = new THREE.CylinderGeometry(rb, ra, len, radial, segs, open);
  const q = new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), d.normalize());
  const m = new THREE.Matrix4().compose(new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5), q, V(1, 1, 1));
  return [g, m];
}

/** Bend a +Y-oriented geometry along +X: x += k·y². */
function bendX(g: THREE.BufferGeometry, k: number): THREE.BufferGeometry {
  const p = g.getAttribute('position');
  for (let i = 0; i < p.count; i++) {
    const y = p.getY(i);
    p.setX(i, p.getX(i) + k * Math.max(y, 0) * Math.max(y, 0));
  }
  g.deleteAttribute('normal');
  g.computeVertexNormals();
  return g;
}

/** Open spherical cup (opening up), radius r, opening half-angle a0 (rad from +Y). */
function cup(r: number, a0: number, segments: number, rings: number): THREE.BufferGeometry {
  const pts: [number, number][] = [];
  for (let i = 0; i <= rings; i++) {
    const t = Math.PI - (Math.PI - a0) * (i / rings);
    pts.push([r * Math.sin(t), r * Math.cos(t)]);
  }
  return lathe(pts, segments);
}

const rotX = (a: number) => new THREE.Matrix4().makeRotationX(a);
const rotZ = (a: number) => new THREE.Matrix4().makeRotationZ(a);
const rotY = (a: number) => new THREE.Matrix4().makeRotationY(a);
const mul = (...ms: THREE.Matrix4[]) => ms.reduce((acc, m) => acc.multiply(m), new THREE.Matrix4());

// ───────────────────────────── prototypes ─────────────────────────────

function villi(): THREE.BufferGeometry {
  return new Geo().add(
    lathe([[0, -0.15], [0.1, -0.15], [0.1, 0], [0.085, 0.3], [0.092, 0.6], [0.095, 0.78], [0.088, 0.88], [0.074, 0.945], [0.052, 0.985], [0.027, 1.005], [0, 1.012]], 12),
    gradY(0xb8665c, 0xf3b9a4, 0, 1),
  ).build();
}

function cilia(): THREE.BufferGeometry {
  const geo = new Geo();
  // apical surface of the ciliated cell
  geo.add(lathe([[0.6, -0.25], [0.6, -0.02], [0.5, 0.03], [0.3, 0.065], [0, 0.07]], 6), C(0xd98f8a));
  const rng = new Rng(11);
  const spots: [number, number][] = [[0, 0]];
  for (let i = 0; i < 6; i++) spots.push([0.22 * Math.cos(i * Math.PI / 3), 0.22 * Math.sin(i * Math.PI / 3)]);
  for (let i = 0; i < 12; i++) spots.push([0.43 * Math.cos(i * Math.PI / 6 + 0.26), 0.43 * Math.sin(i * Math.PI / 6 + 0.26)]);
  for (const [x, z] of spots) {
    const len = rng.range(0.85, 1.05);
    const g = new THREE.CylinderGeometry(0.018, 0.026, len, 3, 3, true);
    g.translate(0, len / 2, 0);
    bendX(g, 0.22);
    const m = mul(T(x, 0.05, z), rotY(rng.sym(0.25)), rotZ(rng.sym(0.08)), rotX(rng.sym(0.08)));
    geo.add(g, gradY(0xe6c3ba, 0xfbf0ea, 0, 1), m);
  }
  return geo.build();
}

function alveoli(): THREE.BufferGeometry {
  const geo = new Geo();
  const r = 0.21, a0 = 0.75;
  const wall = gradY(0xd98d8a, 0xf0b9b4, -0.3, 0.3);
  const ring = C(0xbf4a46);
  const addCup = (m: THREE.Matrix4) => {
    geo.add(cup(r, a0, 10, 6), wall, m);
    const t = new THREE.TorusGeometry(r * Math.sin(a0), 0.014, 4, 16);
    geo.add(t, ring, mul(m.clone(), T(0, r * Math.cos(a0), 0), rotX(Math.PI / 2)));
  };
  addCup(T(0, 0.02, 0));
  for (let i = 0; i < 6; i++) {
    const a = i * Math.PI / 3 + 0.3;
    addCup(mul(T(0.36 * Math.cos(a), -0.04, 0.36 * Math.sin(a)), rotY(-a), rotZ(-0.22)));
  }
  return geo.build();
}

function rbc(): THREE.BufferGeometry {
  // Evans–Fung biconcave profile, diameter 7.82 µm → 1 unit
  const half = (x: number) => (0.5 * Math.sqrt(Math.max(0, 1 - x * x)) * (0.81 + 7.83 * x * x - 4.39 * x ** 4)) / 7.82;
  const xs = [0, 0.15, 0.3, 0.45, 0.58, 0.68, 0.76, 0.83, 0.89, 0.935, 0.97, 0.99, 1];
  const pts: [number, number][] = [];
  for (const x of xs) pts.push([0.5 * x, -half(x)]);
  for (let i = xs.length - 2; i >= 0; i--) pts.push([0.5 * xs[i], half(xs[i])]);
  const rim = C(0xb0242a), centre = C(0xc54a46);
  return new Geo().add(lathe(pts, 16), (x, _y, z) => _c.copy(centre).lerp(rim, THREE.MathUtils.smoothstep(Math.hypot(x, z), 0.1, 0.35))).build();
}

function skinCells(): THREE.BufferGeometry {
  const g = new THREE.CylinderGeometry(0.5, 0.5, 0.035, 6, 1, false);
  g.translate(0, 0.0175, 0);
  // slightly curled rims (flakes)
  const p = g.getAttribute('position');
  for (let i = 0; i < p.count; i++) {
    const r2 = p.getX(i) ** 2 + p.getZ(i) ** 2;
    p.setY(i, p.getY(i) + 0.05 * r2);
  }
  g.deleteAttribute('normal');
  g.computeVertexNormals();
  const a = C(0xead2c0), b = C(0xcfa894);
  return new Geo().add(g, (x, _y, z) => _c.copy(a).lerp(b, Math.min(1, Math.hypot(x, z) * 2))).build();
}

function epithelium(): THREE.BufferGeometry {
  return new Geo().add(
    lathe([[0.5, -0.35], [0.5, 0.05], [0.43, 0.24], [0.3, 0.36], [0.15, 0.42], [0, 0.44]], 6),
    gradY(0xcf7d77, 0xeeaba4, -0.1, 0.44),
  ).build();
}

function endothelium(): THREE.BufferGeometry {
  const geo = new Geo();
  geo.add(new THREE.SphereGeometry(0.5, 12, 6), C(0xcf6f68), S(1, 0.07, 0.3));
  geo.add(new THREE.SphereGeometry(0.5, 8, 6), C(0x9c4256), mul(T(0.06, 0.02, 0), S(0.24, 0.1, 0.13)));
  return geo.build();
}

function neurons(): THREE.BufferGeometry {
  const geo = new Geo();
  const rng = new Rng(7);
  const soma = C(0xd8a3c6), dend = C(0xc497cf), axon = C(0xe6d09c);
  geo.add(new THREE.IcosahedronGeometry(0.09, 1), soma, mul(T(0, 0.07, 0), S(1, 1.3, 1)));
  const branch = (a: THREE.Vector3, dir: THREE.Vector3, len: number, r: number, depth: number) => {
    const b = a.clone().addScaledVector(dir, len);
    const [g, m] = tube(a, b, r, r * 0.55, 5, 2);
    geo.add(g, dend, m);
    if (depth > 0) {
      for (const s of [-1, 1]) {
        const d2 = dir.clone().applyAxisAngle(V(0, 1, 0), s * rng.range(0.35, 0.6)).add(V(0, rng.sym(0.25), 0)).normalize();
        branch(b, d2, len * rng.range(0.55, 0.75), r * 0.55, depth - 1);
      }
    }
  };
  // apical dendrite (up, slightly tilted)
  branch(V(0, 0.17, 0), V(0.08, 1, 0.05).normalize(), 0.3, 0.026, 1);
  // basal dendrites spreading along the surface
  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2 + rng.sym(0.3);
    const dir = V(Math.cos(a), rng.range(-0.25, 0.05), Math.sin(a)).normalize();
    branch(V(Math.cos(a) * 0.07, 0.05, Math.sin(a) * 0.07), dir, rng.range(0.18, 0.26), 0.02, 1);
  }
  const [ga, ma] = tube(V(0, 0.0, 0), V(0.06, -0.45, 0.04), 0.013, 0.01, 4, 2);
  geo.add(ga, axon, ma);
  return geo.build();
}

function photoreceptors(): THREE.BufferGeometry {
  const geo = new Geo();
  const inner = C(0xead0c0), rod = C(0xa45d97), coneIn = C(0xefd7a4), coneOut = C(0xd6ad55);
  const addRod = (x: number, z: number, h: number) => {
    let [g, m] = tube(V(x, -0.05, z), V(x, 0.5 * h, z), 0.026, 0.024, 6, 1, true);
    geo.add(g, inner, m);
    [g, m] = tube(V(x, 0.5 * h, z), V(x, h, z), 0.022, 0.022, 6, 1, true);
    geo.add(g, rod, m);
    // rounded outer-segment tip
    geo.add(new THREE.SphereGeometry(0.022, 6, 3, 0, Math.PI * 2, 0, Math.PI / 2), rod, T(x, h, z));
  };
  addRod(0, 0, 1);
  for (let i = 0; i < 6; i++) addRod(0.07 * Math.cos(i * Math.PI / 3), 0.07 * Math.sin(i * Math.PI / 3), 0.96 + 0.04 * (i % 2));
  for (let i = 0; i < 3; i++) {
    const a = i * (2 * Math.PI / 3) + Math.PI / 6;
    const x = 0.135 * Math.cos(a), z = 0.135 * Math.sin(a);
    let [g, m] = tube(V(x, -0.05, z), V(x, 0.42, z), 0.045, 0.032, 6, 1, false);
    geo.add(g, coneIn, m);
    [g, m] = tube(V(x, 0.42, z), V(x, 0.68, z), 0.032, 0.006, 6, 1, false);
    geo.add(g, coneOut, m);
  }
  return geo.build();
}

function hairCells(): THREE.BufferGeometry {
  const geo = new Geo();
  geo.add(new THREE.SphereGeometry(0.5, 10, 5), C(0xe4c8b2), S(0.44, 0.07, 0.32));
  const heights = [0.26, 0.46, 0.7];
  for (let r = 0; r < 3; r++) {
    for (let t = -3; t <= 3; t++) {
      const x = t * 0.055;
      const z = -0.1 + r * 0.06 + Math.abs(t) * 0.04;
      const h = heights[r] * (1 - Math.abs(t) * 0.03);
      const [g, m] = tube(V(x, 0.02, z), V(x, h, z), 0.019, 0.015, 4, 1, false);
      geo.add(g, gradY(0xf1e2cc, 0xfff8ea, 0, 0.7), m);
    }
  }
  return geo.build();
}

function osteons(): THREE.BufferGeometry {
  const geo = new Geo();
  geo.add(new THREE.CylinderGeometry(0.5, 0.52, 0.08, 20, 1, false), C(0xd9c6a0), T(0, 0, 0));
  const radii = [0.44, 0.35, 0.26, 0.17];
  radii.forEach((R, i) => geo.add(new THREE.TorusGeometry(R, 0.032, 4, 28), C(i % 2 ? 0xd4bf96 : 0xefe2c4), mul(T(0, 0.04, 0), rotX(Math.PI / 2))));
  geo.add(new THREE.CylinderGeometry(0.075, 0.075, 0.03, 12, 1, false), C(0x5a3224), T(0, 0.046, 0));
  const rng = new Rng(3);
  for (let i = 0; i < 12; i++) {
    const R = [0.215, 0.305, 0.395][i % 3], a = rng.next() * Math.PI * 2;
    geo.add(new THREE.IcosahedronGeometry(0.022, 0), C(0x7a5a40), mul(T(R * Math.cos(a), 0.045, R * Math.sin(a)), rotY(-a), S(0.7, 0.6, 1.8)));
  }
  return geo.build();
}

function muscleFibers(): THREE.BufferGeometry {
  const geo = new Geo();
  const a = C(0xa8443d), b = C(0x8a342f);
  const stripes = (x: number) => (Math.floor(x * 5 + 100) % 2 ? a : b);
  const fibres: [number, number, number][] = [[-0.9, 0, -0.5], [0.7, 0, 0.5], [0.1, 0.83, 0]];
  for (const [ox, oy, oz] of fibres) {
    const g = new THREE.CylinderGeometry(0.47, 0.47, 8, 7, 40, false);
    geo.add(g, (x) => _c.copy(stripes(x)), mul(T(ox, oy, oz), rotZ(-Math.PI / 2)));
  }
  return geo.build();
}

function adipocytes(): THREE.BufferGeometry {
  return new Geo().add(new THREE.SphereGeometry(0.5, 12, 8), gradY(0xe7c66a, 0xfae6a6, -0.5, 0.5)).build();
}

function hepatocytes(): THREE.BufferGeometry {
  const geo = new Geo();
  geo.add(new THREE.CylinderGeometry(0.5, 0.5, 0.9, 6, 1, false), gradY(0x86392d, 0xa5503f, -0.45, 0.45));
  geo.add(new THREE.SphereGeometry(0.13, 8, 6), C(0x6c2a26), T(0.06, 0.43, 0.02));
  return geo.build();
}

function tasteBuds(): THREE.BufferGeometry {
  const geo = new Geo();
  geo.add(lathe([[0.3, -0.3], [0.28, 0.1], [0.3, 0.3], [0.45, 0.45], [0.48, 0.55], [0.42, 0.66], [0.25, 0.72], [0.08, 0.745], [0, 0.75]], 10),
    gradY(0xc25d6c, 0xe7909c, 0, 0.75));
  geo.add(new THREE.CylinderGeometry(0.055, 0.055, 0.012, 8, 1, false), C(0x6a2638), T(0, 0.752, 0));
  for (let i = 0; i < 5; i++) {
    const a = i * Math.PI * 0.4;
    const [g, m] = tube(V(0.02 * Math.cos(a), 0.75, 0.02 * Math.sin(a)), V(0.05 * Math.cos(a), 0.84, 0.05 * Math.sin(a)), 0.006, 0.004, 3, 1, true);
    geo.add(g, C(0xf4d2da), m);
  }
  return geo.build();
}

function gastricPits(): THREE.BufferGeometry {
  // a low cushion of surface mucous cells with a gastric pit opening in the middle
  const rim = C(0xe2796f), hole = C(0x5e1a18);
  return new Geo().add(
    lathe([[0.62, -0.06], [0.58, 0.03], [0.48, 0.08], [0.32, 0.1], [0.2, 0.09], [0.14, 0.05], [0.11, 0.0], [0.09, -0.06], [0, -0.07]], 12),
    (x, _y, z) => _c.copy(hole).lerp(rim, THREE.MathUtils.smoothstep(Math.hypot(x, z), 0.1, 0.22)),
  ).build();
}

function crypts(): THREE.BufferGeometry {
  const geo = new Geo();
  const rim = C(0xdca78e), hole = C(0x6a3729);
  geo.add(lathe([[0.6, -0.06], [0.55, 0.03], [0.44, 0.08], [0.28, 0.1], [0.17, 0.08], [0.12, 0.03], [0.1, -0.03], [0.08, -0.07], [0, -0.075]], 12),
    (x, _y, z) => _c.copy(hole).lerp(rim, THREE.MathUtils.smoothstep(Math.hypot(x, z), 0.09, 0.19)));
  // pale mucus-filled goblet cells around the crypt opening
  for (let i = 0; i < 6; i++) {
    const a = i * Math.PI / 3;
    geo.add(new THREE.SphereGeometry(0.05, 6, 4), C(0xf2e5d8), mul(T(0.25 * Math.cos(a), 0.085, 0.25 * Math.sin(a)), S(1, 0.6, 1)));
  }
  return geo.build();
}

function cardiomyocytes(): THREE.BufferGeometry {
  const geo = new Geo();
  const a = C(0x9d3b34), b = C(0x7e2f29);
  const stripes = (x: number, z: number) => (Math.floor((x + z * 0.3) * 25 + 100) % 2 ? a : b);
  geo.add(new THREE.CylinderGeometry(0.075, 0.075, 0.75, 7, 24, false), (x, _y, z) => _c.copy(stripes(x, z)), rotZ(-Math.PI / 2));
  const [g, m] = tube(V(0.12, 0, 0), V(0.46, 0, 0.2), 0.065, 0.06, 6, 10, false);
  geo.add(g, (x, _y, z) => _c.copy(stripes(x, z)), m);
  const disc = C(0xe3b4a6);
  geo.add(new THREE.CylinderGeometry(0.079, 0.079, 0.012, 10, 1, false), disc, mul(T(-0.375, 0, 0), rotZ(Math.PI / 2)));
  geo.add(new THREE.CylinderGeometry(0.079, 0.079, 0.012, 10, 1, false), disc, mul(T(0.375, 0, 0), rotZ(Math.PI / 2)));
  return geo.build();
}

function nephrons(): THREE.BufferGeometry {
  const geo = new Geo();
  // Bowman's capsule: a cup open towards the viewer
  geo.add(cup(0.3, 0.75, 14, 7), gradY(0xd2a493, 0xeccbbd, -0.3, 0.2), T(0, 0.02, 0));
  // glomerulus: a tuft of capillary loops filling the capsule
  const rng = new Rng(5);
  const cap = (_x: number, y: number) => _c.copy(C(0x9e2a26)).lerp(C(0xc8453c), THREE.MathUtils.clamp((y + 0.1) / 0.3, 0, 1));
  for (let i = 0; i < 16; i++) {
    const R = rng.range(0.05, 0.08);
    const d = V(rng.sym(1), rng.range(-0.2, 1), rng.sym(1)).normalize().multiplyScalar(rng.range(0.06, 0.15));
    const m = new THREE.Matrix4().compose(
      d.add(V(0, 0.03, 0)),
      new THREE.Quaternion().setFromEuler(new THREE.Euler(rng.next() * 6.3, rng.next() * 6.3, rng.next() * 6.3)),
      V(1, 1, 1),
    );
    geo.add(new THREE.TorusGeometry(R, 0.024, 4, 10), cap, m);
  }
  // afferent / efferent arterioles at the vascular pole, diving into the tissue
  let [g, m] = tube(V(0.05, -0.05, 0.02), V(0.42, -0.3, 0.12), 0.035, 0.032, 6, 2);
  geo.add(g, C(0xb8362c), m);
  [g, m] = tube(V(-0.04, -0.05, -0.02), V(-0.38, -0.3, -0.16), 0.028, 0.026, 6, 2);
  geo.add(g, C(0x93302a), m);
  // proximal convoluted tubule coiling beside the corpuscle
  const tub = C(0xdda08c);
  geo.add(new THREE.TorusGeometry(0.44, 0.055, 5, 20, 3.6), tub, mul(T(0, -0.06, 0), rotX(Math.PI / 2), rotZ(0.6)));
  geo.add(new THREE.TorusGeometry(0.2, 0.05, 5, 14, 4.2), tub, mul(T(0.5, -0.05, -0.32), rotX(Math.PI / 2), rotZ(2.2)));
  return geo.build();
}

function chondrocytes(): THREE.BufferGeometry {
  const geo = new Geo();
  geo.add(cup(0.45, 1.25, 12, 5), C(0xd9e4ea), S(1, 0.55, 0.8));
  geo.add(new THREE.SphereGeometry(0.17, 10, 7), C(0xa1afd6), T(0.15, -0.05, 0));
  geo.add(new THREE.SphereGeometry(0.16, 10, 7), C(0x9aa6cf), T(-0.15, -0.06, 0.02));
  return geo.build();
}

function axons(): THREE.BufferGeometry {
  const myelin = C(0xe4d8c0), node = C(0xc09a6a);
  const g = lathe([[0.26, -6], [0.45, -5.6], [0.5, -5.2], [0.5, -0.6], [0.42, -0.3], [0.26, -0.2], [0.26, 0.2], [0.42, 0.3], [0.5, 0.6], [0.5, 5.2], [0.45, 5.6], [0.26, 6]], 8);
  return new Geo().add(g, (x) => (Math.abs(x) < 0.32 ? node : myelin), rotZ(-Math.PI / 2)).build();
}

const BUILDERS: Record<MicroKey, () => THREE.BufferGeometry> = {
  villi, cilia, alveoli, rbc, skin_cells: skinCells, epithelium, endothelium, neurons, photoreceptors,
  hair_cells: hairCells, osteons, muscle_fibers: muscleFibers, adipocytes, hepatocytes, taste_buds: tasteBuds,
  gastric_pits: gastricPits, crypts, cardiomyocytes, nephrons, chondrocytes, axons,
};

/** Build the unit geometry of a prototype. */
export function buildMicroGeometry(key: MicroKey): THREE.BufferGeometry {
  return BUILDERS[key]();
}

