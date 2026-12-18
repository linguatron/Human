/**
 * The scan space's own placements (app/scanSpace.ts; scan mode only): the POI overrides at the scan's
 * openings, the tissue looks, and the conversion of links / bookmarks between P (shared) and S.
 */
import { describe, it, expect } from 'vitest';
import { SCAN_OPENINGS, SCAN_POI_OVERRIDES, SCAN_TISSUE_OVERRIDES, scanViewSpace } from '../src/app/scanSpace';
import { buildAnatomy, defaultScanSpace } from '../src/anatomy/registry';
import { bodyModule } from '../src/anatomy/modules/body';
import { respiratoryModule } from '../src/anatomy/modules/respiratory';
import { evalD } from '../src/sdf/evalScalar';
import { viewDirection } from '../src/tours/views';
import { hexToLinear } from '../src/anatomy/tissues';
import { SCAN, toS } from './lib/scan';

describe.skipIf(!SCAN)('scan space: placements and links', () => {
  it('nose_entry is placed in front of the scan naris, outside the skin, looking into it', () => {
    const A = buildAnatomy([bodyModule, respiratoryModule]);
    const p = A.pois.find((q) => q.id === 'nose_entry')!;
    expect(p.pos).toEqual(SCAN_POI_OVERRIDES.nose_entry.pos);
    const d = evalD(A.hull!, p.pos[0], p.pos[1], p.pos[2]);
    // outside the skin, at most 2 cm off it
    expect(d).toBeGreaterThan(0.002);
    expect(d).toBeLessThan(0.02);
    // the look point is in the naris (≤ 3 mm from the opening's centre)
    const c = SCAN_OPENINGS.nostrilL.c;
    expect(Math.hypot(p.look[0] - c[0], p.look[1] - c[1], p.look[2] - c[2])).toBeLessThan(0.003);
  }, 120_000);

  it('the tissue overrides reach the anatomy (iris colour of the scan)', () => {
    const A = buildAnatomy([bodyModule]);
    const i = A.tissues.findIndex((t) => t.key === 'iris');
    const c = hexToLinear(SCAN_TISSUE_OVERRIDES.iris.color!);
    expect(Array.from(A.tissueChannels.slice(i * 6, i * 6 + 3))).toEqual(c.map((v) => Math.fround(v)));
  }, 120_000);

  it('a link / bookmark view goes P → S → P unchanged (< 0.05 mm, < 0.05°)', () => {
    const vs = scanViewSpace(defaultScanSpace()!);
    for (const pos of [[0.0, 1.55, 0.2], [0.03, 1.613, 0.0827], [0.1, 1.2, 0.0]]) {
      const v = { pos: pos as [number, number, number], yaw: 20, pitch: -10, scale: 0.002, layers: {} as never, xray: false };
      const s = vs.toApp(v), back = vs.toShared(s);
      expect(Math.hypot(...s.pos.map((x, k) => x - toS(pos)[k]))).toBeLessThan(1e-6);
      expect(Math.hypot(...back.pos.map((x, k) => x - pos[k]))).toBeLessThan(5e-5);
      const a = viewDirection(v.yaw, v.pitch), b = viewDirection(back.yaw, back.pitch);
      expect(Math.acos(Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])) * 180 / Math.PI).toBeLessThan(0.05);
      expect(back.scale).toBe(v.scale);
    }
  });
});
