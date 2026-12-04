/**
 * Long-stretch speed-up of the tour autopilot (cochlea, long vessels): the boost law and the matching
 * duration estimate used by the tours list.
 */
import { describe, it, expect } from 'vitest';
import { DEFAULT_PILOT, boostedTime, stretchBoost } from '../src/tours/autopilot';

const P = DEFAULT_PILOT;

describe('tour long-stretch boost', () => {
  it('no boost for short stretches, √(t/T0) growth, capped', () => {
    expect(stretchBoost(P.boostT0 * 0.5, 2.5, P)).toBe(1);
    expect(stretchBoost(P.boostT0, 2.5, P)).toBe(1);
    expect(stretchBoost(P.boostT0 * 2, 1, P)).toBeCloseTo(Math.SQRT2, 9);
    expect(stretchBoost(1e6, 1, P)).toBe(P.boostMax);
    // never above boostCap sizes / s; a base already above it is not slowed down
    expect(stretchBoost(1e6, 2.5, P) * 2.5).toBeCloseTo(Math.min(P.boostMax * 2.5, P.boostCap), 9);
    expect(stretchBoost(1e6, 6.25, P)).toBe(1);
    expect(stretchBoost(Number.NaN, 2, P)).toBe(1);
  });

  it('the estimate integrates the same law (and never exceeds the unboosted time)', () => {
    // simulate dτ/dt = −b(τ) with small steps and compare
    for (const [tau, base] of [[5, 2.5], [20, 2.5], [43, 2], [120, 2.5], [300, 1], [60, 6.25]] as const) {
      let t = 0, rest = tau;
      const dt = 1e-3;
      while (rest > 0) { rest -= stretchBoost(rest, base, P) * dt; t += dt; }
      expect(boostedTime(tau, base, P), `${tau}/${base}`).toBeCloseTo(t, 1);
      expect(boostedTime(tau, base, P)).toBeLessThanOrEqual(tau + 1e-9);
    }
    // the cochlea stretch (≈ 43 s at ×1, leg factor 0,8) takes about two thirds of it
    expect(boostedTime(43, 2, P)).toBeGreaterThan(25);
    expect(boostedTime(43, 2, P)).toBeLessThan(30);
  });
});
