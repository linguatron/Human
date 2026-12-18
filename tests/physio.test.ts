/**
 * Physiology animation (src/physio): cycle timing, the displacement field (bounds, support,
 * continuity, no folding), the inverse map, maxDisplacement(box), the controller and the GLSL twin.
 */
import { describe, expect, it } from 'vitest';
import {
  arterialPressure, atrial, avClosure, breath, breathPhase, CARDIAC, CARDIAC_PERIOD, cardiacPhase, driveAt, ease4, esoWave,
  ESO_AMP, HEART_RATE, BREATH_RATE, INSPIRATION, semilunarOpen, stomachWave, ventricular, ZERO_DRIVE, type Drive,
} from '../src/physio/cycle';
import {
  BOUND, COMPONENTS, displace, ESO_LEN, inverseWork, jacobian, MAX_DISPLACEMENT, maxDisplacementIn, restPoint, sigmaMin, STO_LEN,
  SUPPORT, SUPPORT_ALL, type ComponentId,
} from '../src/physio/field';
import { PHYSIO_VERT_BEGIN, PHYSIO_VERT_INSTANCED, PHYSIO_VERT_PARS, PH_ANCHORS } from '../src/physio/glsl';
import { MAX_POINT_DISPLACEMENT, Physio, PHYSIO_SPEEDS } from '../src/physio';
import type { Box } from '../src/sdf/types';
import { useProcedural } from './lib/scan';

/** Deterministic pseudo-random numbers. */
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}
const D0: Drive = { ...ZERO_DRIVE, m: 1 };
/** Full amplitude of one component (the worst instants). */
const FULL: Record<ComponentId, Drive[]> = {
  heart: [{ ...D0, cv: 1, bd: 1, avc: 1 }, { ...D0, ca: 1, bd: -0.12, avc: 0.35 }, { ...D0, cv: 1, ca: 1, bd: 1, avc: 1 }],
  breath: [{ ...D0, br: 1 }],
  arteries: [{ ...D0, ao: 1 }],
  eso: [0, 0.08, 0.16, 0.24, ESO_LEN].map((s) => ({ ...D0, ew: s, ea: ESO_AMP })),
  stomach: [0, 0.03, 0.06, STO_LEN].map((s) => ({ ...D0, sw: s, sa: 0.5 })),
  // glass: the semilunar cusps open, the AV leaflets close
  valves: [{ ...D0, so: 1 }, { ...D0, avc: 1 }],
};
/** Everything at once (systole + inspiration + both waves + open cusps). */
const ALL: Drive = { cv: 1, ca: 1, bd: 1, ao: 1, br: 1, avc: 1, so: 1, ew: 0.3, ea: ESO_AMP, sw: 0.06, sa: 0.5, m: 1 };
const inBox = (b: Box, p: number[]) => p[0] >= b[0] && p[1] >= b[1] && p[2] >= b[2] && p[0] <= b[3] && p[1] <= b[4] && p[2] <= b[5];
const sample = (b: Box, r: () => number, pad = 0): [number, number, number] => [
  b[0] - pad + (b[3] - b[0] + 2 * pad) * r(), b[1] - pad + (b[4] - b[1] + 2 * pad) * r(), b[2] - pad + (b[5] - b[2] + 2 * pad) * r(),
];

describe('physio: cycle timing', { timeout: 60_000 }, () => {
  it('72 beats and 14 breaths per minute; phases of the cardiac cycle (Wiggers)', () => {
    expect(HEART_RATE).toBe(72);
    expect(BREATH_RATE).toBe(14);
    const T = CARDIAC_PERIOD;
    expect(T).toBeCloseTo(0.8333, 3);
    const C = CARDIAC;
    // atrial systole ≈ 0.1 s, ventricular systole ≈ 0.3 s (isovolumetric ≈ 0.05 s), diastole ≈ 0.4 s
    expect(C.atrialEnd * T).toBeGreaterThan(0.08);
    expect(C.atrialEnd * T).toBeLessThan(0.12);
    expect((C.isoContractionEnd - C.atrialEnd) * T).toBeCloseTo(0.05, 2);
    const vs = (C.ejectionEnd - C.atrialEnd) * T;
    expect(vs).toBeGreaterThan(0.28);
    expect(vs).toBeLessThan(0.34);
    expect((1 - C.ejectionEnd) * T).toBeGreaterThan(0.38);
    // phase names in order
    const seq = [0.05, 0.15, 0.3, 0.55, 0.8].map(cardiacPhase);
    expect(seq).toEqual(['atrialSystole', 'isoContraction', 'ejection', 'isoRelaxation', 'filling']);
    // inspiration : expiration ≈ 1 : 1.5
    expect(INSPIRATION / (1 - INSPIRATION)).toBeCloseTo(1 / 1.5, 2);
    expect(breathPhase(0.2)).toBe('inspiration');
    expect(breathPhase(0.7)).toBe('expiration');
  });

  it('volumes and valves follow the cycle: isovolumetric phases, valve states, continuity', () => {
    const C = CARDIAC;
    // rest geometry = end-diastole
    expect(ventricular(C.atrialEnd)).toBe(0);
    expect(ventricular((C.atrialEnd + C.isoContractionEnd) / 2)).toBe(0); // isovolumetric contraction
    expect(ventricular((C.ejectionEnd + C.isoRelaxationEnd) / 2)).toBe(1); // isovolumetric relaxation
    // rapid ejection: more than half of the stroke volume in the first third of ejection
    expect(ventricular(C.isoContractionEnd + (C.ejectionEnd - C.isoContractionEnd) / 3)).toBeGreaterThan(0.5);
    // all valves closed in the isovolumetric phases; semilunar open only in ejection, AV closed then
    for (const f of [0.15, 0.55]) { expect(semilunarOpen(f)).toBe(0); expect(avClosure(f)).toBe(1); }
    expect(semilunarOpen(0.3)).toBe(1);
    expect(avClosure(0.3)).toBe(1);
    expect(avClosure(0.7)).toBe(0); // rapid filling: wide open
    expect(semilunarOpen(0.7)).toBe(0);
    expect(atrial(0.08)).toBeCloseTo(1, 2);
    expect(atrial(0.4)).toBe(0);
    // continuity (also across the wrap) and ranges
    for (const fn of [ventricular, atrial, arterialPressure, semilunarOpen, avClosure, breath]) {
      let prev = fn(0), maxJump = 0, lo = Infinity, hi = -Infinity;
      for (let i = 1; i <= 20000; i++) {
        const v = fn(i / 20000);
        lo = Math.min(lo, v); hi = Math.max(hi, v);
        maxJump = Math.max(maxJump, Math.abs(v - prev));
        prev = v;
      }
      expect(lo, fn.name).toBeGreaterThanOrEqual(-1e-9);
      expect(hi, fn.name).toBeLessThanOrEqual(1 + 1e-9);
      expect(maxJump, fn.name).toBeLessThan(0.005);
    }
    expect(ease4(0)).toBe(0);
    expect(ease4(1)).toBe(1);
    // arterial pulse: peak in ejection, dicrotic notch at its end, minimum just before the next ejection
    expect(arterialPressure(0.3)).toBeCloseTo(1, 3);
    expect(arterialPressure(C.isoContractionEnd)).toBeCloseTo(0, 6);
  });

  it('peristaltic waves travel at 3.5 cm/s (oesophagus) and 3/min (antrum)', () => {
    const a = esoWave(2, ESO_LEN), b = esoWave(3, ESO_LEN);
    expect(b.s - a.s).toBeCloseTo(0.035, 6);
    expect(a.a).toBeCloseTo(ESO_AMP, 2);
    expect(esoWave(12.9, ESO_LEN).a).toBe(0); // between swallows
    const s1 = stomachWave(5, STO_LEN), s2 = stomachWave(25, STO_LEN);
    expect(s1.s).toBeCloseTo(s2.s, 9); // period 20 s
    expect(stomachWave(10, STO_LEN).a).toBeCloseTo(0.5, 2);
  });
});

describe('physio: displacement field', { timeout: 120_000 }, () => {
  // (the field's own definition in P: the support boxes are P boxes, also in the scan test mode)
  useProcedural();
  it('is zero when off, outside the supports, and bounded per component', () => {
    const out = new Float64Array(3);
    const r = rng(7);
    for (let i = 0; i < 2000; i++) {
      const p = sample(SUPPORT_ALL, r, 0.05);
      displace({ ...ALL, m: 0 }, p[0], p[1], p[2], out, true);
      expect(Math.hypot(...out)).toBe(0);
    }
    // outside the union box nothing moves
    for (let i = 0; i < 500; i++) {
      const p = sample(SUPPORT_ALL, r, 0.3);
      if (inBox(SUPPORT_ALL, p)) continue;
      displace(ALL, p[0], p[1], p[2], out, true);
      expect(Math.hypot(...out)).toBe(0);
    }
    for (const c of COMPONENTS) {
      let max = 0;
      for (const D of FULL[c]) {
        for (let i = 0; i < 6000; i++) {
          const p = sample(SUPPORT[c], r);
          displace(D, p[0], p[1], p[2], out, c === 'valves');
          max = Math.max(max, Math.hypot(...out));
        }
      }
      expect(max, c).toBeLessThanOrEqual(BOUND[c]);
      expect(max, `${c} moves`).toBeGreaterThan(BOUND[c] * 0.3);
    }
    // any single point: bounded by MAX_POINT_DISPLACEMENT (everything at once)
    let worst = 0;
    for (let i = 0; i < 20000; i++) {
      const p = sample(SUPPORT.heart, r);
      displace(ALL, p[0], p[1], p[2], out, true);
      worst = Math.max(worst, Math.hypot(...out));
    }
    expect(worst).toBeLessThan(MAX_POINT_DISPLACEMENT);
  });

  it('amplitudes match the physiology (AV plane ≈ 12 mm, diaphragm ≈ 17 mm, chest wall ≈ 5 mm)', () => {
    const out = new Float64Array(3);
    // AV plane (mitral annulus) moves towards the apex in systole
    const mv = [0.0277, 1.2432, 0.0197];
    displace({ ...D0, bd: 1 }, mv[0], mv[1], mv[2], out);
    expect(Math.hypot(...out)).toBeGreaterThan(0.010);
    expect(Math.hypot(...out)).toBeLessThan(0.0135);
    // apex nearly still
    displace({ ...D0, cv: 1, bd: 1 }, 0.0790, 1.2129, 0.0852, out);
    expect(Math.hypot(...out)).toBeLessThan(0.002);
    // diaphragm dome top (right) descends 1.5–2 cm in inspiration
    displace({ ...D0, br: 1 }, -0.06, 1.23, 0.0, out);
    expect(-out[1]).toBeGreaterThan(0.015);
    expect(-out[1]).toBeLessThan(0.02);
    // anterior chest wall (skin over the sternum) rises a few mm; the spine stays
    displace({ ...D0, br: 1 }, 0, 1.30, 0.112, out);
    expect(out[2]).toBeGreaterThan(0.003);
    expect(out[2]).toBeLessThan(0.007);
    displace({ ...D0, br: 1 }, 0, 1.25, -0.073, out);
    expect(Math.hypot(...out)).toBeLessThan(5e-4);
    // the arms stay
    displace({ ...D0, br: 1 }, 0.21, 1.25, 0.0, out);
    expect(Math.hypot(...out)).toBe(0);
  });

  it('is continuous and never folds (det(I + ∇d) > 0, σmin ≥ 0.05) at full amplitude', () => {
    const r = rng(11);
    const J = new Float64Array(9), a = new Float64Array(3), b = new Float64Array(3);
    for (const c of COMPONENTS) {
      if (c === 'valves') continue; // glass only: the cusps swing, no space-filling map needed
      let minS = Infinity, maxLip = 0;
      for (const D of [...FULL[c], ALL]) {
        for (let i = 0; i < 3000; i++) {
          const p = sample(SUPPORT[c], r);
          jacobian(D, p[0], p[1], p[2], J, 1e-6);
          const det = (1 + J[0]) * ((1 + J[4]) * (1 + J[8]) - J[5] * J[7]) - J[1] * (J[3] * (1 + J[8]) - J[5] * J[6]) + J[2] * (J[3] * J[7] - (1 + J[4]) * J[6]);
          expect(det, c).toBeGreaterThan(0);
          minS = Math.min(minS, sigmaMin(J));
          // continuity: finite differences over 50 µm stay bounded (a jump would show as a huge slope)
          const h = 5e-5, dir = [r() - 0.5, r() - 0.5, r() - 0.5], l = Math.hypot(...dir);
          displace(D, p[0], p[1], p[2], a);
          displace(D, p[0] + (dir[0] / l) * h, p[1] + (dir[1] / l) * h, p[2] + (dir[2] / l) * h, b);
          maxLip = Math.max(maxLip, Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / h);
        }
      }
      expect(minS, `${c} σmin`).toBeGreaterThan(0.05);
      expect(maxLip, `${c} slope`).toBeLessThan(6);
    }
  });

  it('inverse map: X + d(X) = p to < 1e-9 m (Newton), also at peak deformation', () => {
    const r = rng(3);
    const W = inverseWork(), out = new Float64Array(3), d = new Float64Array(3);
    let worst = 0, evals = 0, n = 0;
    for (const D of [ALL, ...FULL.heart, ...FULL.breath, ...FULL.eso, ...FULL.stomach]) {
      for (let i = 0; i < 400; i++) {
        const p = sample(SUPPORT_ALL, r);
        restPoint(D, p[0], p[1], p[2], out, W, 1);
        displace(D, out[0], out[1], out[2], d);
        worst = Math.max(worst, Math.hypot(out[0] + d[0] - p[0], out[1] + d[1] - p[1], out[2] + d[2] - p[2]));
        evals += W.evals; n++;
      }
    }
    expect(worst).toBeLessThan(1e-9);
    // a few evaluations per query (the Jacobian is re-used nearby)
    expect(evals / n).toBeLessThan(14);
  });

  it('maxDisplacement(box) bounds every point of the box; 0 while off', () => {
    const r = rng(5);
    const out = new Float64Array(3);
    for (let k = 0; k < 300; k++) {
      const c = sample(SUPPORT_ALL, r, 0.05), s = 0.002 + 0.06 * r();
      const box: Box = [c[0] - s, c[1] - s, c[2] - s, c[0] + s, c[1] + s, c[2] + s];
      const D = k % 3 === 0 ? ALL : driveAt(r(), r(), 13 * r(), 20 * r(), 1, ESO_LEN, STO_LEN, { ...ZERO_DRIVE });
      const bound = maxDisplacementIn(box, D);
      for (let i = 0; i < 60; i++) {
        const p = [box[0] + (box[3] - box[0]) * r(), box[1] + (box[4] - box[1]) * r(), box[2] + (box[5] - box[2]) * r()];
        displace(D, p[0], p[1], p[2], out, true);
        expect(Math.hypot(...out)).toBeLessThanOrEqual(bound + 1e-12);
      }
      expect(maxDisplacementIn(box, { ...D, m: 0 })).toBe(0);
    }
    expect(maxDisplacementIn([2, 2, 2, 3, 3, 3], ALL)).toBe(0); // far away
    expect(MAX_DISPLACEMENT).toBeGreaterThan(0.03);
  });
});

describe('physio: controller', () => {
  it('fades in / out, advances with the speed, pauses at speed 0 dt, uniforms on/off', () => {
    const P = new Physio();
    expect(P.active).toBe(false);
    P.update(0.016);
    expect(P.uniforms.uPhB.value.w).toBe(0);
    P.setEnabled(true);
    for (let i = 0; i < 60; i++) P.update(1 / 60);
    expect(P.master).toBe(1);
    expect(P.active).toBe(true);
    expect(P.uniforms.uPhB.value.w).toBe(1);
    // one beat per 0.833 s at ×1, a quarter of it at ×0.25
    const phi0 = P.phi;
    P.setSpeed(0.25);
    for (let i = 0; i < 50; i++) P.update(CARDIAC_PERIOD / 50);
    expect(((P.phi - phi0 + 1) % 1)).toBeCloseTo(0.25, 6);
    expect(PHYSIO_SPEEDS).toEqual([0.25, 0.5, 1]);
    const e0 = P.epoch;
    P.update(0.016);
    expect(P.epoch).toBeGreaterThan(e0);
    P.setEnabled(false);
    for (let i = 0; i < 60; i++) P.update(1 / 60);
    expect(P.active).toBe(false);
    expect(P.uniforms.uPhB.value.w).toBe(0);
    expect(P.maxDisplacement(SUPPORT_ALL)).toBe(0);
  });

  it('toRest(): inverse point and a distance factor in (0, 1]; blood flow pulsatile in arteries only', () => {
    const P = new Physio();
    P.setPhase(0.45, 0.35, 5, 8, 1);
    const out = new Float64Array(3), d = new Float64Array(3);
    for (const p of [[0.045, 1.235, 0.058], [0, 1.40, 0.02], [0.005, 1.30, -0.02], [0.3, 1.0, 0.5]]) {
      const k = P.toRest(p[0], p[1], p[2], out);
      expect(k).toBeGreaterThan(0);
      expect(k).toBeLessThanOrEqual(1);
      P.displacement(out[0], out[1], out[2], d);
      expect(Math.hypot(out[0] + d[0] - p[0], out[1] + d[1] - p[1], out[2] + d[2] - p[2])).toBeLessThan(1e-9);
    }
    expect(P.toRest(0.3, 1.0, 0.5, out)).toBe(1); // far from everything
    // pulsatile: ejection fast, diastole slow; veins steady-ish
    P.setPhase(0.3, 0.5, 0, 0, 1);
    const sys = P.bloodFlow('artery_lumen', undefined);
    P.setPhase(0.8, 0.5, 0, 0, 1);
    const dia = P.bloodFlow('artery_lumen', undefined);
    expect(sys).toBeGreaterThan(2);
    expect(dia).toBeLessThan(0.5);
    expect(P.bloodFlow('vein_lumen', 'cardio_ivc')).toBeGreaterThan(0.85);
    expect(P.bloodFlow('endocardium', 'cardio_lv')).toBe(dia);
    // mean arterial flow over a cycle ≈ 1 (the cells keep their average speed)
    let m = 0;
    for (let i = 0; i < 1000; i++) { P.setPhase(i / 1000, 0.5, 0, 0, 1); m += P.bloodFlow('artery_lumen', undefined) / 1000; }
    expect(m).toBeGreaterThan(0.8);
    expect(m).toBeLessThan(1.2);
  });

  it('HUD info names the phases in Russian', () => {
    const P = new Physio();
    P.setPhase(0.05, 0.1, 0, 0, 1);
    expect(P.info().heart).toBe('Систола предсердий');
    expect(P.info().breathName).toBe('Вдох');
    P.setPhase(0.3, 0.7, 0, 0, 1);
    expect(P.info().heart).toBe('Систола желудочков');
    expect(P.info().breathName).toBe('Выдох');
    P.setPhase(0.8, 0.7, 0, 0, 1);
    expect(P.info().heart).toBe('Диастола');
  });
});

describe('physio: GLSL twin', () => {
  it('is ASCII, balanced, declares the uniform arrays and uses only defined helpers', () => {
    for (const [name, code] of Object.entries({ PHYSIO_VERT_PARS, PHYSIO_VERT_BEGIN, PHYSIO_VERT_INSTANCED })) {
      expect(/^[\x00-\x7f]*$/.test(code), `${name} ASCII`).toBe(true);
      let depth = 0;
      for (const ch of code.replace(/\/\/.*$/gm, '')) { if ('({['.includes(ch)) depth++; else if (')}]'.includes(ch)) depth--; expect(depth).toBeGreaterThanOrEqual(0); }
      expect(depth, `${name} balanced`).toBe(0);
    }
    expect(PHYSIO_VERT_PARS).toContain(`uniform vec3 uPhP[ ${PH_ANCHORS} ];`);
    for (const fn of ['phHeart', 'phBreath', 'phArteries', 'phEsophagus', 'phStomach', 'phValves', 'physioDisp']) {
      expect(PHYSIO_VERT_PARS).toContain(`vec3 ${fn}(`);
    }
    // no NaN / Infinity literals from the constant generator
    expect(PHYSIO_VERT_PARS).not.toMatch(/NaN|Infinity/);
    // compiled in only while drawn (define PHYSIO), then one uniform branch for the fade
    expect(PHYSIO_VERT_BEGIN).toContain('#ifdef PHYSIO');
    expect(PHYSIO_VERT_BEGIN).toContain('if ( uPhB.w > 0.5 )');
  });
});
