/**
 * The human being seen from outside and from inside the eye: hairs grown on the scan's head (render/skin/fur.ts),
 * the way its painted hair runs (render/skin/hairField.ts), the hair weight of the class mask, the eyeballs behind
 * the lids (render/skin/eyeballs.ts), the drawn fundus (render/fundus.ts).
 */
import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { FUNDUS, G, fundusDir } from '../src/anatomy/modules/eye/geom';
import { fundusMap } from '../src/render/fundus';
import { BROW, browAt, createFur, lashes } from '../src/render/skin/fur';
import { HAIR_FIELD, hairAxis, hairField, sewHairField, type HairField } from '../src/render/skin/hairField';
import { maskFromClasses } from '../src/render/skin/scanSkin';
import { SCAN_POI_OVERRIDES } from '../src/app/scanSpace';
import { eyeSettle } from '../src/render/eyeLook';
import { eyeFront, eyeGrid, type EyeFrame } from '../src/render/skin/eyeballs';

const seeded = () => { let s = 7; return () => (s = (s * 16807) % 2147483647) / 2147483647; };

describe('hairs of the head', () => {
  it('lashes: four rows, finite, pointing out of the face', () => {
    const L = lashes(seeded());
    expect(L.length).toBeGreaterThan(250);
    for (const h of L) {
      for (const q of h.p) expect(q.every(Number.isFinite)).toBe(true);
      const a = h.p[0], b = h.p[h.p.length - 1];
      expect(b[2] - a[2]).toBeGreaterThan(5e-4);
      expect(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])).toBeLessThan(0.012);
    }
    expect(L.filter((h) => h.p[0][0] > 0).length).toBe(L.filter((h) => h.p[0][0] < 0).length);
  });

  it('brow: an arc that thins out to the temple', () => {
    expect(browAt(0.025, false).h).toBeGreaterThan(browAt(BROW.x1, false).h * 2);
    expect(browAt(0.035, false).y).toBeGreaterThan(browAt(BROW.x1, false).y);
  });

  it('nothing grows on a surface without the approved face', () => {
    expect(createFur({ position: new Float32Array(9), normal: new Float32Array(9), hair: null, comb: null, index: new Uint32Array([0, 1, 2]) })).toBeNull();
  });

  it('class mask: alpha is hair and brows, not briefs or nails', () => {
    const grey = new Uint8Array([0, 32, 64, 96, 128, 160, 192]);
    const d = maskFromClasses(grey, 7, 1, 1, 0).image.data as Uint8Array;
    expect([0, 1, 2, 3, 4, 5, 6].map((i) => d[i * 4 + 3])).toEqual([0, 0, 255, 0, 0, 0, 255]);
  });
});

describe('direction of the painted hair', () => {
  // streaks along 25 degrees in the middle of a square, a bright border (skin) round it
  const W = 1024, a0 = (25 * Math.PI) / 180, rgba = new Uint8ClampedArray(W * W * 4);
  const hair = (i: number) => { const x = i % W, y = (i - x) / W; return x > 200 && x < 820 && y > 200 && y < 820 ? 1 : 0; };
  for (let i = 0; i < W * W; i++) {
    const x = i % W, y = (i - x) / W, v = hair(i) ? 60 + 30 * Math.sin((-x * Math.sin(a0) + y * Math.cos(a0)) * 0.9) : 230;
    rgba.set([v, v * 0.8, v * 0.6, 255], 4 * i);
  }
  const f = hairField(rgba, W, hair);

  it('follows the streaks, also at the edge of the hair', () => {
    for (const [u, v] of [[0.5, 0.5], [0.3, 0.7], [0.21, 0.5], [0.79, 0.21]]) {
      const d = hairAxis(f, u, v)!;
      expect(d).not.toBeNull();
      expect(Math.abs(d[0] * Math.cos(a0) + d[1] * Math.sin(a0))).toBeGreaterThan(Math.cos((6 * Math.PI) / 180));
    }
  });

  it('knows nothing far from any hair', () => {
    expect(hairAxis(f, 0.02, 0.02)).toBeNull();
  });
});

describe('sewing the direction field over the joins of the charts', () => {
  // a flat sheet, x and y 0…60 mm, cut along x = 30 mm: the right half lies in the texture turned by 90 degrees
  const N = 41, S = HAIR_FIELD;
  const half = (right: boolean) => {
    const pos: number[] = [], nor: number[] = [], uv: number[] = [], tan: number[] = [], idx: number[] = [];
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const x = (i / (N - 1)) * 0.03, y = (j / (N - 1)) * 0.06;
      pos.push(x + (right ? 0.03 : 0), 1.6 + y, 0); nor.push(0, 0, 1);
      // left: u = x, v = −y; right: u = y, v = x (the tangent runs up)
      if (right) { uv.push(0.6 + y / 1.5, 0.6 + x / 1.5); tan.push(0, 1, 0, 1); } else { uv.push(0.2 + x / 1.5, 0.3 - y / 1.5); tan.push(1, 0, 0, 1); }
      if (i && j) { const a = j * N + i; idx.push(a - N - 1, a - N, a, a - N - 1, a, a - 1); }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setAttribute('tangent', new THREE.Float32BufferAttribute(tan, 4)); g.setIndex(idx);
    return { geometry: g, origin: new THREE.Vector3() };
  };
  /** Axis over the sheet (angle to x, degrees) at a point given in one of the charts. */
  const angle = (f: HairField, right: boolean, x: number, y: number) => {
    const a = right ? hairAxis(f, 0.6 + y / 1.5, 0.6 + (x - 0.03) / 1.5)! : hairAxis(f, 0.2 + x / 1.5, 0.3 - y / 1.5)!;
    const d = right ? [a[1], a[0]] : [a[0], -a[1]]; // u, v → x, y
    return ((Math.atan2(d[1], d[0]) * 180) / Math.PI + 360) % 180;
  };

  it('both sides of a join run the same way; far from it nothing changes', () => {
    // all the hair runs along y, but the texels beside the cut say x
    const f: HairField = { data: new Uint8Array(S * S * 4), size: S };
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const u = (x + 0.5) / S, v = (y + 0.5) / S, right = u > 0.5, sx = right ? 0.03 + (v - 0.6) * 1.5 : (u - 0.2) * 1.5;
      const alongU = right !== (Math.abs(sx - 0.03) < 0.005); // (along y: u in the right chart, v in the left)
      f.data.set([alongU ? 255 : 0, 128, 255, 255], 4 * (y * S + x));
    }
    expect(Math.abs(angle(f, false, 0.0285, 0.03) - 90)).toBeGreaterThan(80); // (0 and 180 are one axis)
    expect(sewHairField(f, [half(false), half(true)])).toBeGreaterThan(20);
    for (const [right, x] of [[false, 0.0285], [true, 0.0315], [false, 0.005], [true, 0.055]] as const) {
      expect(Math.abs(angle(f, right, x, 0.03) - 90)).toBeLessThan(12);
    }
  });

  it('leaves a sheet without joins alone', () => {
    const f: HairField = { data: new Uint8Array(S * S * 4).fill(200), size: S };
    expect(sewHairField(f, [half(false)])).toBe(0);
  });
});

describe('the eyeball behind the lids', () => {
  const eye: EyeFrame = { side: 1, c: [0, 0, 0], ez: [0, 0, 1], mm: 1e-3 };
  /** Lids: a sheet 17 mm in front of the centre with an almond hole, turned in to a collar 7 mm deep. */
  const lids = (deep: number) => {
    const N = 96, pos: number[] = [], idx: number[] = [];
    for (let i = 0; i < N; i++) {
      const t = (2 * Math.PI * i) / N, x = 2 + 7 * Math.cos(t), y = 1 + 3.2 * Math.sin(t);
      for (const [k, z] of [[4, 17], [1, 17], [1, 17 - deep]]) pos.push((2 + (x - 2) * k) * 1e-3, (1 + (y - 1) * k) * 1e-3, z * 1e-3);
      const a = 3 * i, b = 3 * ((i + 1) % N);
      idx.push(a, b, a + 1, b, b + 1, a + 1, a + 1, b + 1, a + 2, b + 1, b + 2, a + 2);
    }
    return { position: new Float32Array(pos), index: new Uint32Array(idx) };
  };

  it('fills the fissure and knows how far the lids are', () => {
    const g = eyeGrid(lids(10), eye)!;
    expect(g).not.toBeNull();
    let n = 0;
    for (let o = 0; o < g.open.length; o++) {
      const x = g.p[3 * o], y = g.p[3 * o + 1], q = ((x - 2) / 7) ** 2 + ((y - 1) / 3.2) ** 2;
      if (q < 0.9) expect(g.open[o]).toBe(1);
      if (q > 1.1) expect(g.open[o]).toBe(0);
      n += g.open[o];
      if (Math.abs(x - 2) < 0.2 && Math.abs(y - 3) < 0.2) { expect(g.up[o]).toBeGreaterThan(0.7); expect(g.up[o]).toBeLessThan(1.8); expect(g.low[o]).toBeGreaterThan(3.5); }
    }
    expect(n).toBeGreaterThan(500);
  });

  it('is not drawn where the lids do not close round it', () => {
    expect(eyeGrid({ position: new Float32Array(9), index: new Uint32Array([0, 1, 2]) }, eye)).toBeNull();
    expect(eyeGrid(lids(0.5), eye)).toBeNull();
  });

  it('stands against the lids from outside and settles back onto the atlas globe at the cornea', () => {
    expect(eyeSettle(30)).toBe(1);
    expect(eyeSettle(14)).toBe(0);
    for (let d = 14; d < 24; d += 0.5) expect(eyeSettle(d + 0.5)).toBeGreaterThanOrEqual(eyeSettle(d));
    expect(eyeFront(eye, 1.8, 1)).toBeGreaterThan(16); // apex of the cornea: under the front of the lids
    expect(eyeFront(eye, 1.8, 1)).toBeLessThan(18);
  });

  it('the cornea stop looks across the dome, not into the iris', () => {
    const { pos, look } = SCAN_POI_OVERRIDES.eye_tour_cornea;
    const d = look.map((v, i) => v - pos[i]), l = Math.hypot(d[0], d[1], d[2]);
    expect((Math.acos(-d[2] / l) * 180) / Math.PI).toBeGreaterThan(68);
  });
});

describe('fundus map', () => {
  const N = 512, half = 1.24 * G.Ri, map = fundusMap(N);
  const at = (uv: readonly number[], dx = 0, dy = 0): [number, number] => {
    const d = fundusDir(uv[0], uv[1]), s = Math.hypot(d[0], d[1]) || 1, k = (Math.acos(-d[2]) / s) * G.Ri;
    const x = Math.round(((d[0] * k + dx + half) / (2 * half)) * N - 0.5), y = Math.round(((d[1] * k + dy + half) / (2 * half)) * N - 0.5);
    return [map[(y * N + x) * 2], map[(y * N + x) * 2 + 1]];
  };
  const inside = 255 / 4; // distance = radius of the vessel

  it('the fovea is avascular', () => {
    for (let a = 0; a < 16; a++) for (const r of [0, 0.15, 0.3]) {
      const [art, vein] = at(FUNDUS.fovea, r * Math.cos((a * Math.PI) / 8), r * Math.sin((a * Math.PI) / 8));
      expect(Math.min(art, vein)).toBeGreaterThan(inside);
    }
  });

  it('arteries and veins leave the disc', () => {
    let art = 0, vein = 0;
    for (let a = 0; a < 720; a++) {
      const q = at(FUNDUS.disc, 1.2 * Math.cos((a * Math.PI) / 360), 1.2 * Math.sin((a * Math.PI) / 360));
      if (q[0] < inside) art++;
      if (q[1] < inside) vein++;
    }
    expect(art).toBeGreaterThan(8);
    expect(vein).toBeGreaterThan(art * 0.8);
  });
});
