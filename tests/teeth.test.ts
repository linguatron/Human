/**
 * The dental arches (digestive/mouth.ts): neighbouring crowns stand in contact, without slits between them, and
 * the incisal edges of the front teeth of a jaw run level; the jaws (skeleton/skull.ts) keep behind the mucosa.
 * Geometry in the atlas frame, metres.
 */
import { describe, it, expect } from 'vitest';
import { buildMouth } from '../src/anatomy/modules/digestive/mouth';
import { mandible, skull } from '../src/anatomy/modules/skeleton/skull';
import { compile } from '../src/sdf/compile';
import { evalD } from '../src/sdf/evalScalar';

const RES = { tissue: () => 0, label: () => 0 };
const M = buildMouth(), T = compile(M.teeth, RES), G = compile(M.gums, RES);

/** Rays from the midline at depth z0 outwards at height y (rising towards the molars), ±amax° every 0.5°: which leave between the teeth (gums = false: through the crowns alone). */
function open(y: number, slope: number, z0 = 0.050, amax = 80, gums = true): number[] {
  const out: number[] = [];
  for (let a = -amax; a <= amax; a += 0.5) {
    const dx = Math.sin((a * Math.PI) / 180), dz = Math.cos((a * Math.PI) / 180);
    let hit = false;
    for (let t = 0.004; t < 0.098 - z0 && !hit;) {
      const x = dx * t, z = z0 + dz * t, yy = y + slope * (0.088 - z);
      const d = Math.min(evalD(T, x, yy, z), gums ? evalD(G, x, yy, z) : Infinity);
      hit = d < 0;
      t += Math.max(0.00005, 0.6 * d);
    }
    if (!hit) out.push(a);
  }
  return out;
}

describe('dental arches', () => {
  it('have no slits between neighbouring teeth from the gum to near the edges', () => {
    for (let y = 1.5670; y <= 1.5735; y += 0.0005) expect(open(y, 0.06), `upper, y ${y.toFixed(4)}`).toEqual([]);
    for (let y = 1.5520; y <= 1.5585; y += 0.0005) expect(open(y, 0), `lower, y ${y.toFixed(4)}`).toEqual([]);
    // the joint of the last two molars: by the crowns alone (the papilla hides a slit there), straight across the
    // upper arch and from behind for the lower one
    for (let y = 1.5670; y <= 1.5710; y += 0.0005) expect(open(y, 0.06, 0.050, 100, false), `upper molars, y ${y.toFixed(4)}`).toEqual([]);
    for (let y = 1.5590; y <= 1.5605; y += 0.0005) expect(open(y, 0, 0.035, 72, false), `lower molars, y ${y.toFixed(4)}`).toEqual([]);
  }, 30_000);

  it('front teeth: the incisal edges run level (≤ 0.8 mm from incisor to canine)', () => {
    // lowest / highest point of the teeth in vertical slices across the front of the arch (|x| ≤ 11 mm), grooves left out
    for (const up of [true, false]) {
      const edges: number[] = [];
      for (let x = 0.002; x <= 0.011; x += 0.0005) {
        let e = up ? Infinity : -Infinity;
        for (let z = 0.070; z <= 0.092; z += 0.0004) {
          for (let y = up ? 1.5630 : 1.5625; up ? y < 1.5700 : y > 1.5550; y += up ? 0.0001 : -0.0001) {
            if (evalD(T, x, y, z) < 0) { e = up ? Math.min(e, y) : Math.max(e, y); break; }
          }
        }
        edges.push(e);
      }
      edges.sort((a, b) => a - b);
      const n = edges.length;
      expect(edges[n - 2] - edges[1], up ? 'upper' : 'lower').toBeLessThan(0.0008);
    }
  }, 30_000);

  it('the gum covers the front of the lower jaw and ends behind the last upper molar', () => {
    const B = compile(mandible(), RES), front = (n: typeof B, x: number, y: number) => {
      for (let z = 0.0940; z > 0.0740; z -= 0.00005) if (evalD(n, x, y, z) < 0) return z;
      return 0;
    };
    for (let x = 0.0002; x < 0.012; x += 0.0008) for (let y = 1.5490; y <= 1.5560; y += 0.0005) {
      const b = front(B, x, y), g = Math.max(front(G, x, y), front(T, x, y));
      if (b && g) expect(g - b, `x ${x.toFixed(4)}, y ${y.toFixed(4)}`).toBeGreaterThan(0.0002);
    }
    // the last upper molar ends at z = 42.7 mm; the alveolar line runs on into the pterygoid muscle
    for (let z = 0.0120; z < 0.0310; z += 0.001) for (let x = 0; x < 0.045; x += 0.001) for (let y = 1.565; y < 1.590; y += 0.001) {
      if (evalD(G, x, y, z) < 0) throw new Error(`gum at ${[x, y, z].map((v) => v.toFixed(3)).join(' ')}`);
    }
  }, 30_000);

  it('the lower border of the gum over the lower jaw runs without a step', () => {
    // from inside the arch outwards every 2°: the lowest height where the gum lies outside the mandible
    const B = compile(mandible(), RES), border: number[] = [];
    for (let a = 10; a <= 70; a += 2) {
      const dx = Math.sin((a * Math.PI) / 180), dz = Math.cos((a * Math.PI) / 180);
      const out = (n: typeof B, y: number) => {
        for (let t = 0.060; t > 0.010; t -= 0.0001) if (evalD(n, dx * t, y, 0.045 + dz * t) < 0) return t;
        return 0;
      };
      let y = 1.5440;
      while (y < 1.5600 && !(out(G, y) > out(B, y))) y += 0.0002;
      border.push(y);
    }
    for (let i = 1; i < border.length; i++) expect(Math.abs(border[i] - border[i - 1]), `at ${10 + 2 * i}°`).toBeLessThan(0.0013);
  }, 30_000);

  it('the jaws stay ≥ 0.3 mm behind the surfaces of the mouth (no bone along the gums)', () => {
    const L = compile(M.lumen, RES);
    for (const [name, jaw, y0, y1, n] of [['mandible', mandible(), 1.5460, 1.5680, 3000], ['maxilla', skull(), 1.5700, 1.5860, 2000]] as const) {
      const B = compile(jaw, RES);
      let bone = 0;
      const out: string[] = [];
      for (let z = 0.0200; z <= 0.0880; z += 0.0011) for (let x = 0; x <= 0.0360; x += 0.0007) for (let y = y0; y <= y1; y += 0.0007) {
        if (evalD(B, x, y, z) > 0) continue;
        bone++;
        if (evalD(L, x, y, z) < 0.0003) out.push([x, y, z].map((v) => v.toFixed(4)).join(' '));
      }
      expect(bone, name).toBeGreaterThan(n);
      expect(out, name).toEqual([]);
    }
  }, 60_000);
});
