/**
 * Scan mode: the external ear canal at the scan's canal opening («Слух», stop «Наружный слуховой проход»).
 * The canal's skin wall is clipped to the scanned hull, and where the scan's canal is wider than the atlas
 * canal the canal's bone stood bare in the opening: a pale bony crescent at the bottom of the frame.
 *  - the trims (ScanSpace.trims, app/scanSpace.ts SCAN_TRIMS) keep the layers under the skin below the hull;
 *  - the bone is carved wider than the canal's skin (ear.ts CANAL_BONE_INSET), so it never shares the
 *    canal's surface: once trimmed, its rim showed in the canal as a ragged line.
 * The camera is the stop's pose as the player sets it (tools/views shot of 2026-12-20), S-space.
 */
import { describe, it, expect } from 'vitest';
import { buildAnatomy, SCAN_TRIM_DEPTH } from '../src/anatomy/registry';
import { MODULES } from '../src/anatomy/modules';
import { evalD } from '../src/sdf/evalScalar';
import { prune } from '../src/sdf/prune';
import type { Box, CNode, V3 } from '../src/sdf/types';
import { SCAN_TRIMS } from '../src/app/scanSpace';
import { SCAN } from './lib/scan';

const A = buildAnatomy(MODULES);
const POS: V3 = [0.06562, 1.59419, 0.00835];
const LOOK: V3 = [0.06069, 1.59597, 0.0076];
const R = 0.03;
const BOX: Box = [POS[0] - R, POS[1] - R, POS[2] - R, POS[0] + R, POS[1] + R, POS[2] + R];
const local = (n: CNode | null): CNode | null => {
  const p = prune(n!, BOX, 0.004);
  return typeof p === 'string' ? null : p;
};
const LAYERS = (['body', 'skeleton', 'organs', 'vessels', 'nervous', 'muscles', 'glass'] as const)
  .map((id) => [id, local(A.layers[id]?.geo ?? A.layers[id]?.root ?? null)] as const)
  .filter((e): e is readonly [typeof e[0], CNode] => e[1] !== null);

/** The layer a ray from the camera meets first (sphere tracing on the certified fields) and where, or null. */
function firstLayer(d: V3): { id: string; p: V3 } | null {
  let t = 0;
  while (t < R) {
    const p: V3 = [POS[0] + d[0] * t, POS[1] + d[1] * t, POS[2] + d[2] * t];
    let m = Infinity, who = '';
    for (const [id, n] of LAYERS) {
      const e = evalD(n, p[0], p[1], p[2]);
      if (e < m) { m = e; who = id; }
    }
    if (m < 0.00003) return { id: who, p };
    t += Math.max(m * 0.8, 0.00002);
  }
  return null;
}
const SKEL = LAYERS.find(([id]) => id === 'skeleton')![1];

describe.skipIf(!SCAN)('scan: the ear canal at the scan\'s canal opening', () => {
  it('shows no bone: every ray of the stop\'s view meets the skin first, and the skin\'s surface is not the bone\'s', () => {
    const f = LOOK.map((v, i) => v - POS[i]); const fl = Math.hypot(...f); const F = f.map((v) => v / fl);
    const r0 = [-F[2], 0, F[0]]; const rl = Math.hypot(...r0); const Rt = r0.map((v) => v / rl);
    const U = [Rt[1] * F[2] - Rt[2] * F[1], Rt[2] * F[0] - Rt[0] * F[2], Rt[0] * F[1] - Rt[1] * F[0]];
    const th = Math.tan((35 * Math.PI) / 180), W = 48, H = 27;
    const bare: string[] = [];
    let skin = 0, shared = 0;
    for (let j = 0; j < H; j++) {
      for (let i = 0; i < W; i++) {
        const x = (((i + 0.5) / W) * 2 - 1) * th * 16 / 9, y = (1 - ((j + 0.5) / H) * 2) * th;
        const d = [0, 1, 2].map((k) => F[k] + Rt[k] * x + U[k] * y); const dl = Math.hypot(...d);
        const hit = firstLayer(d.map((v) => v / dl) as V3);
        // the eardrum (glass) at the far end: the ossicles behind it are seen through it
        if (hit?.id === 'body') {
          skin++;
          // the skin's surface is not the bone's too (≥ 0.1 mm of the 0.3 mm inset, a certified value)
          if (evalD(SKEL, hit.p[0], hit.p[1], hit.p[2]) < 0.0001) shared++;
        } else if (hit && hit.id !== 'glass') bare.push(`${hit.id} at ${i},${j}`);
      }
    }
    expect(bare).toEqual([]);
    expect(shared).toBe(0);
    expect(skin).toBeGreaterThan(W * H * 0.9);
  }, 30_000); // seconds of ray marching: over the default 5 s when the whole suite runs in parallel

  it('keeps the layers under the skin SCAN_TRIM_DEPTH below the hull around both canal openings', () => {
    const hull = A.hullGeo ?? A.hull!;
    const skel = (A.layers.skeleton!.geo ?? A.layers.skeleton!.root)!;
    let near = 0;
    for (const t of SCAN_TRIMS) {
      for (let k = 0; k < 4000; k++) {
        // a deterministic spread over the ball (golden-angle spiral, radius by cube root)
        const u = (k + 0.5) / 4000, phi = k * 2.399963, cz = 1 - 2 * u, sz = Math.sqrt(1 - cz * cz);
        const rr = t.r * Math.cbrt((k * 0.618034) % 1);
        const p = [t.c[0] + rr * sz * Math.cos(phi), t.c[1] + rr * sz * Math.sin(phi), t.c[2] + rr * cz];
        const h = evalD(hull, p[0], p[1], p[2]);
        if (h < -SCAN_TRIM_DEPTH * 0.99) continue;
        near++;
        expect(evalD(skel, p[0], p[1], p[2])).toBeGreaterThan(0);
      }
    }
    expect(near).toBeGreaterThan(400);
  });
});
