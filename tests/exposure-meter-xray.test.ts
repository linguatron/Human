/**
 * The image meter of the endoscope lamp (src/render/exposureMeter.ts) and the X-ray: the dark X-ray view pushes
 * the lamp up; fading back out, the correction must return to the plain view's with the fade — not stay up and
 * wash the opaque wall out until the meter catches up (the flash after the left atrium in «Путь пищи»).
 */
import { describe, it, expect } from 'vitest';
import { ExposureMeter } from '../src/render/exposureMeter';

describe('exposure meter: X-ray fade-out', () => {
  it('brings the correction back to the plain view with the fade, monotonically', () => {
    const m = new ExposureMeter(null);
    const dt = 1 / 60;
    // the plain view, metered at ×0.68
    m.correction = m.goal = 0.68;
    m.update(dt, true, false, 0);
    const plain = m.correction;
    // the X-ray fades in, the meter pushes the lamp to its maximum
    for (const x of [0.25, 0.5, 0.75, 1]) m.update(dt, true, false, x);
    m.correction = m.goal = 3;
    // fading out over 0.35 s
    const seen: number[] = [];
    for (let x = 1 - dt / 0.35; x > 0; x -= dt / 0.35) seen.push(m.update(dt, true, false, x));
    seen.push(m.update(dt, true, false, 0));
    for (let i = 1; i < seen.length; i++) expect(seen[i]).toBeLessThanOrEqual(seen[i - 1] + 1e-9);
    expect(seen[0]).toBeGreaterThan(2.5);
    expect(seen.at(-1)).toBeCloseTo(plain, 6);
    // halfway through the fade, halfway (in log) between the two
    const mid = seen[Math.floor(seen.length / 2)];
    expect(mid).toBeGreaterThan(plain * 1.3);
    expect(mid).toBeLessThan(2.4);
  });

  it('leaves the correction alone without an X-ray', () => {
    const m = new ExposureMeter(null);
    m.correction = m.goal = 1;
    for (let i = 0; i < 10; i++) expect(m.update(1 / 60, true, false, 0)).toBeCloseTo(1, 9);
  });
});
