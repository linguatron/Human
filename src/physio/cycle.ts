/**
 * Physiology timing: the cardiac cycle (Wiggers diagram, 72 beats/min), quiet breathing (14/min),
 * peristaltic waves of the oesophagus and the gastric antrum. Pure functions of the phase / time —
 * no DOM, no three.js (unit-tested in Node).
 *
 * The rest geometry (the meshed SDF) is the END-DIASTOLIC heart (largest ventricles, closed semilunar
 * valves, open atrioventricular valves) and the END-EXPIRATORY chest: every amplitude below is 0 there.
 */

/** Heart rate (beats/min) and breathing rate (breaths/min) at speed ×1. */
export const HEART_RATE = 72;
export const BREATH_RATE = 14;
export const CARDIAC_PERIOD = 60 / HEART_RATE;
export const BREATH_PERIOD = 60 / BREATH_RATE;

/**
 * Cardiac cycle as fractions of the period, from the onset of atrial systole (P wave). At 72/min
 * (0.83 s): atrial systole 0.10 s, ventricular systole 0.31 s (isovolumetric contraction 0.05 s,
 * ejection 0.26 s), diastole 0.42 s (isovolumetric relaxation 0.08 s, filling 0.33 s).
 */
export const CARDIAC = {
  /** End of atrial systole = closure of the AV valves, onset of ventricular systole. */
  atrialEnd: 0.125,
  /** End of isovolumetric contraction = opening of the semilunar valves. */
  isoContractionEnd: 0.185,
  /** End of ejection = closure of the semilunar valves (dicrotic notch). */
  ejectionEnd: 0.5,
  /** End of isovolumetric relaxation = opening of the AV valves. */
  isoRelaxationEnd: 0.6,
  /** End of rapid filling (then diastasis). */
  rapidFillingEnd: 0.75,
} as const;

/** Inspiration takes this fraction of the breath (I:E ≈ 1:1.5). */
export const INSPIRATION = 0.4;

/** Primary peristalsis of the oesophagus: wave speed (m/s) and the time between swallows (s). */
export const ESO_WAVE_SPEED = 0.035;
export const ESO_PERIOD = 13;
/** Peak radial contraction of the oesophageal ring (fraction of the distance to the centreline). */
export const ESO_AMP = 0.6;
/** Gastric antral waves: 3 per minute. */
export const STOMACH_PERIOD = 20;

export type CardiacPhase = 'atrialSystole' | 'isoContraction' | 'ejection' | 'isoRelaxation' | 'filling';
export type BreathPhase = 'inspiration' | 'expiration';

const clamp01 = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x);
/** Smoothstep on [0, 1]. */
export const sm = (x: number): number => { const t = clamp01(x); return t * t * (3 - 2 * t); };
/** Ease with a fast start and zero slope at both ends (peak rate at x = 1/4): ejection, rapid filling. */
export const ease4 = (x: number): number => { const t = clamp01(x); const u = 1 - t; return 1 - u * u * u * u * (1 + 4 * t); };
const frac = (x: number) => x - Math.floor(x);

/**
 * Ventricular contraction 0…1 (1 − normalised ventricular volume: 0 = end-diastolic = rest geometry,
 * 1 = end-systolic).
 */
export function ventricular(phi: number): number {
  const C = CARDIAC;
  const f = frac(phi);
  if (f < C.atrialEnd) return 0.12 * (1 - sm(f / C.atrialEnd)); // atrial kick fills the last 12 %
  if (f < C.isoContractionEnd) return 0; // isovolumetric: volume unchanged
  if (f < C.ejectionEnd) return ease4((f - C.isoContractionEnd) / (C.ejectionEnd - C.isoContractionEnd));
  if (f < C.isoRelaxationEnd) return 1;
  if (f < C.rapidFillingEnd) return 1 - 0.8 * ease4((f - C.isoRelaxationEnd) / (C.rapidFillingEnd - C.isoRelaxationEnd));
  return 0.2 - 0.08 * sm((f - C.rapidFillingEnd) / (1 - C.rapidFillingEnd)); // diastasis
}

/** Atrial contraction 0…1 (a bump over atrial systole, relaxing into early ventricular systole). */
export function atrial(phi: number): number {
  const x = frac(phi) / 0.16;
  if (x >= 1) return 0;
  const s = Math.sin(Math.PI * x);
  return s * s;
}

/** Aortic (and pulmonary) pressure above the diastolic minimum, 0…1: rise, dicrotic notch, run-off. */
export function arterialPressure(phi: number): number {
  const C = CARDIAC;
  const f = frac(phi);
  const peak = 0.3;
  const notch = C.ejectionEnd + 0.03;
  if (f >= C.isoContractionEnd && f < peak) return sm((f - C.isoContractionEnd) / (peak - C.isoContractionEnd));
  if (f >= peak && f < C.ejectionEnd) return 1 - 0.25 * sm((f - peak) / (C.ejectionEnd - peak));
  if (f >= C.ejectionEnd && f < notch) return 0.75 - 0.06 * Math.sin((Math.PI * (f - C.ejectionEnd)) / (notch - C.ejectionEnd));
  // diastolic run-off from the notch to the next ejection (exponential, reaching 0 exactly there)
  const g = f >= notch ? f : f + 1;
  const x = (g - notch) / (1 + C.isoContractionEnd - notch);
  const e3 = Math.exp(-3);
  return (0.75 * (Math.exp(-3 * x) - e3)) / (1 - e3);
}

/** Opening of the semilunar (aortic, pulmonary) valves 0…1: open during ejection. */
export function semilunarOpen(phi: number): number {
  const C = CARDIAC;
  const f = frac(phi);
  if (f < C.isoContractionEnd || f >= C.ejectionEnd) return 0;
  return sm((f - C.isoContractionEnd) / 0.03) * (1 - sm((f - (C.ejectionEnd - 0.03)) / 0.03));
}

/**
 * Closure of the atrioventricular (mitral, tricuspid) valves 0…1: closed through ventricular systole
 * and isovolumetric relaxation; the cusps float half-shut in diastasis and open wide with the
 * atrial kick.
 */
export function avClosure(phi: number): number {
  const C = CARDIAC;
  const f = frac(phi);
  if (f < 0.05) return 0.35 * (1 - sm(f / 0.05));
  if (f < C.atrialEnd - 0.02) return 0;
  if (f < C.atrialEnd + 0.005) return sm((f - (C.atrialEnd - 0.02)) / 0.025);
  if (f < C.isoRelaxationEnd) return 1;
  if (f < C.isoRelaxationEnd + 0.04) return 1 - sm((f - C.isoRelaxationEnd) / 0.04);
  if (f < 0.8) return 0;
  return 0.35 * sm((f - 0.8) / 0.15);
}

export function cardiacPhase(phi: number): CardiacPhase {
  const C = CARDIAC;
  const f = frac(phi);
  if (f < C.atrialEnd) return 'atrialSystole';
  if (f < C.isoContractionEnd) return 'isoContraction';
  if (f < C.ejectionEnd) return 'ejection';
  if (f < C.isoRelaxationEnd) return 'isoRelaxation';
  return 'filling';
}

/** Inspiration 0…1 (0 = end-expiration = rest geometry). Passive expiration ends with a short pause. */
export function breath(psi: number): number {
  const f = frac(psi);
  if (f < INSPIRATION) return (1 - Math.cos((Math.PI * f) / INSPIRATION)) / 2;
  const x = Math.min(1, (f - INSPIRATION) / ((1 - INSPIRATION) * 0.8));
  return (1 + Math.cos(Math.PI * x)) / 2;
}

export function breathPhase(psi: number): BreathPhase {
  return frac(psi) < INSPIRATION ? 'inspiration' : 'expiration';
}

/** Russian names of the phases (HUD, info panel). */
export const CARDIAC_PHASE_NAMES: Record<CardiacPhase, { main: string; sub: string }> = {
  atrialSystole: { main: 'Систола предсердий', sub: 'предсердия дополняют желудочки кровью' },
  isoContraction: { main: 'Систола желудочков', sub: 'изометрическое сокращение: все клапаны закрыты' },
  ejection: { main: 'Систола желудочков', sub: 'изгнание крови в аорту и лёгочный ствол' },
  isoRelaxation: { main: 'Диастола', sub: 'изометрическое расслабление: все клапаны закрыты' },
  filling: { main: 'Диастола', sub: 'наполнение желудочков' },
};
export const BREATH_PHASE_NAMES: Record<BreathPhase, string> = { inspiration: 'Вдох', expiration: 'Выдох' };

/**
 * Amplitudes driving the displacement field (field.ts) at one instant. All in [0, 1] except where
 * noted; the master fade (switching the animation on/off) is already multiplied in.
 */
export interface Drive {
  /** Ventricular contraction. */
  cv: number;
  /** Atrial contraction. */
  ca: number;
  /** Descent of the AV plane towards the apex (≈ cv; slightly negative in atrial systole). */
  bd: number;
  /** Arterial pressure pulse (aortic root, arch, pulmonary trunk). */
  ao: number;
  /** Inspiration. */
  br: number;
  /** Closure of the AV valves. */
  avc: number;
  /** Opening of the semilunar valves (glass only). */
  so: number;
  /** Oesophageal wave: centre (m along the oesophagus centreline from its top) and amplitude. */
  ew: number;
  ea: number;
  /** Antral wave: centre (m along the antrum centreline from the body) and amplitude. */
  sw: number;
  sa: number;
  /** Master fade 0…1 (> 0: the animation is drawn). */
  m: number;
}

export const ZERO_DRIVE: Readonly<Drive> = Object.freeze({ cv: 0, ca: 0, bd: 0, ao: 0, br: 0, avc: 0, so: 0, ew: -1, ea: 0, sw: -1, sa: 0, m: 0 });

/** Oesophageal wave at time t (s) for a centreline of length len (m): centre and amplitude (≤ ESO_AMP). */
export function esoWave(t: number, len: number): { s: number; a: number } {
  const s = -0.03 + (t - Math.floor(t / ESO_PERIOD) * ESO_PERIOD) * ESO_WAVE_SPEED;
  const a = ESO_AMP * sm((s + 0.03) / 0.03) * (1 - sm((s - (len - 0.01)) / 0.035));
  return { s, a };
}

/** Antral wave at time t (s) for an antrum centreline of length len (m): centre and amplitude (≤ 0.5). */
export function stomachWave(t: number, len: number): { s: number; a: number } {
  const x = (t - Math.floor(t / STOMACH_PERIOD) * STOMACH_PERIOD) / STOMACH_PERIOD;
  const s = -0.015 + x * (len + 0.03);
  const a = 0.5 * sm((s + 0.015) / 0.025) * (1 - sm((s - len) / 0.015));
  return { s, a };
}

/** Fill `out` with the drive at cardiac phase phi, breathing phase psi, peristalsis time te / ts. */
export function driveAt(phi: number, psi: number, te: number, ts: number, master: number, esoLen: number, stoLen: number, out: Drive): Drive {
  const m = clamp01(master);
  const cv = ventricular(phi), ca = atrial(phi);
  out.cv = cv * m;
  out.ca = ca * m;
  out.bd = (cv - 0.12 * ca) * m;
  out.ao = arterialPressure(phi) * m;
  out.br = breath(psi) * m;
  out.avc = avClosure(phi) * m;
  out.so = semilunarOpen(phi) * m;
  const e = esoWave(te, esoLen), s = stomachWave(ts, stoLen);
  out.ew = e.s; out.ea = e.a * m;
  out.sw = s.s; out.sa = s.a * m;
  out.m = m;
  return out;
}
