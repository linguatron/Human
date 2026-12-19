/**
 * Scan mode: the mouth as a lamp opening (render/cavity.ts setScanLampOpenings, app/scanSpace.ts SCAN_MOUTH).
 * The channel from the parted lips to the oral cavity lies outside the scan hull; «Путь пищи» flies through it
 * and went dark for ≈ 3 s until the hull's insideness switched the lamp on past the teeth. Positions are the
 * tour's track as recorded (out/video-work/trace.log, the test take of 2026-12-19), S-space.
 */
import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import * as THREE from 'three';
import { openingInside, setScanLampOpenings, setScanOpenings } from '../src/render/cavity';
import { SCAN_MOUTH, SCAN_NARES } from '../src/app/scanSpace';
import { Lighting } from '../src/render/lighting';

const V = (p: readonly number[]) => new THREE.Vector3(p[0], p[1], p[2]);
/** The first stop (in front of the lips) and the second (the tongue), and the track between them. */
const STOP1 = [-0.0001, 1.5448, 0.1197];
const STOP2 = [-0.0005, 1.5461, 0.0915];

describe('scan openings: the mouth switches the lighting to the lamp', () => {
  beforeAll(() => {
    setScanOpenings(SCAN_NARES);
    setScanLampOpenings([SCAN_MOUTH]);
  });
  afterAll(() => {
    setScanOpenings([]);
    setScanLampOpenings([]);
  });

  it('studio light at the first stop, the lamp along the channel to the tongue, without a step', () => {
    expect(openingInside(V(STOP1))).toBeLessThan(0.01);
    let prev = openingInside(V(STOP1));
    let firstFull = -1;
    const n = 400;
    for (let i = 1; i <= n; i++) {
      const f = i / n;
      const p = STOP1.map((v, k) => v + (STOP2[k] - v) * f);
      const v = openingInside(V(p));
      expect(v).toBeGreaterThanOrEqual(prev - 1e-12);
      // 0.07 mm per step: the camera moves ≈ 2 mm/s, a frame ≈ 0.07 mm
      expect(v - prev).toBeLessThan(0.05);
      if (firstFull < 0 && v > 0.9) firstFull = STOP1[2] - p[2];
      prev = v;
    }
    expect(prev).toBe(1);
    // full lamp within 5 mm past the stop (the dark stretch began ≈ 9 mm past it)
    expect(firstFull).toBeGreaterThan(0.001);
    expect(firstFull).toBeLessThan(0.005);
    // insideFor takes it (insideness is 0 in the channel)
    expect(Lighting.insideFor(0, V([-0.0003, 1.5435, 0.1039]), 0.0007)).toBe(1);
  });

  it('nowhere else: in front of the face, on the way to a nostril, behind the head, in the pharynx', () => {
    // the face approach of «Дыхание» / «Путь пищи» (in front of the nose and the mouth)
    for (const p of [[0.0053, 1.5701, 0.1532], [0, 1.575, 0.34], [0.0263, 1.5875, 0.2223], [0, 1.5452, 0.15]]) expect(openingInside(V(p))).toBe(0);
    // behind the head on the mouth's axis
    expect(openingInside(V([0, 1.5530, -0.12]))).toBe(0);
    expect(openingInside(V([0, 1.5540, -0.2]))).toBe(0);
    // the oropharynx, 6 cm behind the lips: the opening has ended (the hull's insideness lights it)
    expect(openingInside(V([0, 1.52, 0.057]))).toBe(0);
    // beside the mouth (the cheek, 2 cm off the axis, at the lips' depth)
    expect(openingInside(V([0.02, 1.545, 0.11]))).toBe(0);
  });

  it('the nostrils keep their own approach', () => {
    const n = SCAN_NARES[0];
    const D = V(n.D).normalize();
    const out = V(n.c).addScaledVector(D, 0.02);
    const inside = V(n.c).addScaledVector(D, -0.003);
    expect(openingInside(out)).toBe(0);
    expect(openingInside(inside)).toBe(1);
  });
});
