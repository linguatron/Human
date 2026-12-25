/**
 * Choanae (respiratory nose.ts CHOANA / POSTERIOR_ROOF, pharynx.ts nasopharynx, skeleton skull.ts):
 *  - each soft-tissue choana, in the middle of the choanal frame, is an oval ≈ 13 × 24 mm (12–14 mm
 *    wide, 23–26 mm high), the two separated by the free edge of the vomer (≥ 0.8 mm each side);
 *  - the bony choanae (no bone along z through the frame): two separate openings of the same size,
 *    bounded by the vomer, the medial pterygoid plates, the body of the sphenoid and the horizontal
 *    plates of the palatine bones;
 *  - the posterior nasal cavity in front of the frame is as high as the choana, and the vault of the
 *    nasopharynx behind it rises to the choana's upper border;
 *  - the skull stays closed above them: ≥ 2 mm of bone over the 2 mm airway wall before the cranial
 *    cavity or the pituitary fossa;
 *  - no slots in the bone around them: the medial pterygoid plate joins the body of the sphenoid above
 *    the nasopharynx, the back of the hard palate is one piece, the lower half of the frame is bone
 *    up to the soft choana.
 * Values in metres; the anatomy is built once from the modules involved.
 */
import { describe, it, expect } from 'vitest';
import { buildAnatomy } from '../src/anatomy/registry';
import { bodyModule } from '../src/anatomy/modules/body';
import { respiratoryModule } from '../src/anatomy/modules/respiratory';
import { skeletonModule } from '../src/anatomy/modules/skeleton';
import { nervousModule } from '../src/anatomy/modules/nervous';
import { CHOANA } from '../src/anatomy/modules/respiratory/nose';
import { prune } from '../src/sdf/prune';
import type { Box, CNode } from '../src/sdf/types';
import { cellField } from './lib/cellPrune';
import { toS, boxToS } from './lib/scan';

const A = buildAnatomy([bodyModule, respiratoryModule, skeletonModule, nervousModule]);
// (atlas boxes and probes: their place in the runtime space, tests/lib/scan.ts)
const BOX: Box = boxToS([-0.03, 1.57, 0.0, 0.03, 1.64, 0.06]);
const local = (n: CNode | null | undefined): CNode => {
  const p = prune(n!, BOX, 0.004);
  if (typeof p === 'string') throw new Error(`pruned to ${p}`);
  return p;
};
const lumens = local(A.lumens);
const bone = local(A.layers.skeleton.geo ?? A.layers.skeleton.root);
// (sign tests on the trees pruned to the 8 mm cell of each point, tests/lib/cellPrune.ts: the same sign,
// far smaller trees)
const lumIn = cellField(lumens), boneIn = cellField(bone);
const lum = (x: number, y: number, z: number) => { const q = toS([x, y, z]); return lumIn.inside(q[0], q[1], q[2]); };
const isBone = (x: number, y: number, z: number) => { const q = toS([x, y, z]); return boneIn.inside(q[0], q[1], q[2]); };
const ZM = (CHOANA.frontZ + CHOANA.cavityEnd) / 2;
const mm = (v: number) => (v * 1000).toFixed(1);

/** Bounds of the 4-connected region of `open` cells (0.2 mm grid) around (sx, sy), within ±30 mm. */
function region(open: (x: number, y: number) => boolean, sx: number, sy: number, h = 0.0002) {
  const seen = new Set<number>();
  const st: [number, number][] = [[0, 0]];
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  while (st.length) {
    const [i, j] = st.pop()!;
    const k = (i + 500) * 1000 + (j + 500);
    if (seen.has(k) || Math.abs(i) > 150 || Math.abs(j) > 150) continue;
    seen.add(k);
    const x = sx + i * h, y = sy + j * h;
    if (!open(x, y)) continue;
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    st.push([i + 1, j], [i - 1, j], [i, j + 1], [i, j - 1]);
  }
  return { x0, x1, y0, y1, w: x1 - x0, h: y1 - y0 };
}
/** Vertical extent of the lumen through (x, y, z). */
function column(x: number, y: number, z: number) {
  let a = y, b = y;
  while (lum(x, a - 0.0001, z) && a > 1.56) a -= 0.0001;
  while (lum(x, b + 0.0001, z) && b < 1.65) b += 0.0001;
  return { a, b };
}

describe('choanae', () => {
  const soft = [1, -1].map((s) => region((x, y) => lum(x, y, ZM), s * CHOANA.c[0], CHOANA.c[1]));

  it('soft tissue: two ovals ≈ 13 × 24 mm, separated by the free edge of the vomer', () => {
    for (const [i, r] of soft.entries()) {
      const s = i === 0 ? 1 : -1;
      expect(r.w, `width ${mm(r.w)} mm`).toBeGreaterThan(0.012);
      expect(r.w, `width ${mm(r.w)} mm`).toBeLessThan(0.014);
      expect(r.h, `height ${mm(r.h)} mm`).toBeGreaterThan(0.023);
      expect(r.h, `height ${mm(r.h)} mm`).toBeLessThan(0.026);
      // the region stays on its own side: ≥ 0.8 mm of vomer between it and the midline
      expect(Math.min(Math.abs(r.x0), Math.abs(r.x1)), `vomer ${s}`).toBeGreaterThan(0.0008);
      expect(Math.sign(r.x0 + r.x1)).toBe(s);
    }
    // the midline of the frame is closed over the whole height of the openings
    for (let y = soft[0].y0; y <= soft[0].y1; y += 0.0005) expect(lum(0, y, ZM), `midline y ${y.toFixed(4)}`).toBe(false);
  }, 60_000);

  it('bone: two separate openings of about the same size in the frame', () => {
    // no bone anywhere along z through the frame (the rims of the posterior edge of the palate, the
    // medial pterygoid plate and the sphenoid lie in different planes of it)
    const rayOpen = (x: number, y: number) => {
      for (let z = CHOANA.frontZ - 0.0005; z <= CHOANA.cavityEnd + 0.002; z += 0.00025) if (isBone(x, y, z)) return false;
      return true;
    };
    for (const s of [1, -1]) {
      const r = region(rayOpen, s * CHOANA.c[0], CHOANA.c[1]);
      expect(r.w, `bony width ${mm(r.w)} mm`).toBeGreaterThan(0.012);
      expect(r.w, `bony width ${mm(r.w)} mm`).toBeLessThan(0.0145);
      expect(r.h, `bony height ${mm(r.h)} mm`).toBeGreaterThan(0.023);
      expect(r.h, `bony height ${mm(r.h)} mm`).toBeLessThan(0.0265);
      expect(Math.min(Math.abs(r.x0), Math.abs(r.x1)), 'bony vomer').toBeGreaterThan(0.0005);
    }
  }, 60_000);

  it('the posterior nasal cavity is as high as the choana, the nasopharyngeal vault rises to its top', () => {
    const top = soft[0].y1, x = CHOANA.c[0];
    for (const z of [0.033, 0.036]) {
      const c = column(x, 1.598, z);
      expect(c.b - c.a, `cavity at z ${z}: ${mm(c.b - c.a)} mm`).toBeGreaterThan(0.023);
    }
    for (const xx of [0, x]) {
      const c = column(xx, 1.598, CHOANA.frontZ - 0.0015);
      expect(c.b, `vault behind the frame at x ${xx}`).toBeGreaterThan(top - 0.0012);
    }
  });

  it('keeps ≥ 2 mm of bone over the airway wall up to the cranial cavity', () => {
    for (const z of [0.020, 0.023, 0.026, ZM, 0.033, 0.036])
      for (const x of [0, 0.004, CHOANA.c[0], 0.011]) {
        if (!lum(x, 1.598, z)) continue;
        const t = column(x, 1.598, z).b;
        if (t < 1.610) continue; // under a concha, not the roof
        // the bone above the lumen (in the frame carved by the lumen itself, in the cavity 2.5 mm above
        // it) up to the next free space; only what lies above the 2 mm airway wall counts
        let b0 = NaN, b1 = NaN;
        for (let y = t; y < t + 0.03; y += 0.0001) {
          const b = isBone(x, y, z);
          if (b && isNaN(b0)) b0 = y;
          if (!b && !isNaN(b0)) { b1 = y; break; }
        }
        const th = b1 - Math.max(b0, t + 0.002);
        expect(th, `x ${x} z ${z}: bone ${mm(th)} mm`).toBeGreaterThan(0.0018);
        expect(lum(x, b1 + 0.0002, z), 'no other lumen right above').toBe(false);
      }
  }, 60_000);

  it('the bone around the choanae has no slots: pterygoid root, posterior palate, lower frame', () => {
    // lateral wall of the nasopharynx above the tubal region: from the vault outwards the bone of the
    // body of the sphenoid runs on into the medial pterygoid plate (a slot opened between them)
    for (const s of [1, -1])
      for (let z = 0.019; z <= 0.0275; z += 0.001)
        for (let y = 1.6062; y <= 1.6108; y += 0.0006) {
          let x = 0.004;
          while (lum(s * x, y, z) && x < 0.016) x += 0.0001;
          let first = NaN;
          for (; x <= 0.0165; x += 0.0001) {
            const b = isBone(s * x, y, z);
            if (b && isNaN(first)) first = x;
            if (!isNaN(first)) expect(b, `slot at x ${mm(s * x)} y ${y.toFixed(4)} z ${mm(z)}`).toBe(true);
          }
        }
    // posterior hard palate: one bone run in each column (a crevice opened between the palatine
    // plates and the tapering back of the palate)
    for (let x = 0; x <= 0.0135; x += 0.0015)
      for (let z = 0.031; z <= 0.040; z += 0.0015) {
        let runs = 0, prev = false;
        for (let y = 1.580; y <= 1.5905; y += 0.00005) {
          const b = isBone(x, y, z);
          if (b && !prev) runs++;
          prev = b;
        }
        expect(runs, `palate at x ${mm(x)} z ${mm(z)}`).toBe(1);
      }
    // lower half of the frame: across each choana's lower half, from the free edge of the vomer to the
    // medial pterygoid plate, bone wherever the choana is not (no open corners under the airway wall)
    // (the bone starts 0.3 mm behind the mucosa: respiratory.ts LINING_GAP)
    for (const s of [1, -1])
      for (let y = 1.5895; y <= CHOANA.c[1] - 0.004; y += 0.0007)
        for (let x = 0; x <= 0.0145; x += 0.0003)
          if (![-0.0004, 0, 0.0004].some((d) => lum(s * x + d, y, ZM) || lum(s * x, y + d, ZM))) expect(isBone(s * x, y, ZM), `frame at x ${mm(s * x)} y ${y.toFixed(4)}`).toBe(true);
  }, 60_000);
});
