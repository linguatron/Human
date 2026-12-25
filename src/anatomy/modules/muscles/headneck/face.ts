/**
 * Muscles of facial expression (mimic muscles) and the epicranius.
 *
 * Over the cranial vault the soft tissue is thin (scalp ≈ 6 mm): the galea aponeurotica and the frontal and
 * occipital bellies of the occipitofrontalis are bands of the shared brain-envelope level set lying on the
 * pericranium (util.ts envSheet). The muscles of the face are strap/sheet bellies made of baked plates
 * (strips.ts → plates.ts) that follow the skin at a fixed depth or rest on the bone / mucosa beneath.
 */
import type { SdfNode } from '../../../../sdf/types';
import * as S from '../../../../sdf/build';
import { brainEnvelope } from '../../../landmarks';
import { envSheet, half, strip, MUSCLE, APONEUROSIS } from './util';

/**
 * Envelope level-set band of the epicranial sheets (the vault surface is the 8.5 mm level). About 1 mm of it shows
 * over the bone; the rest lies inside the vault, unseen: 1.2 mm in all fell into single cells of the mesh with both of
 * its faces wherever it runs askew to the grid, and rows of pinholes showed the bone.
 */
export const EPI0 = 0.0045, EPI1 = 0.00945;

/** Forehead region of the LEFT frontal belly. */
function frontalRegion(): SdfNode {
  return S.inter(
    half([0, 0, -1], [0, 0, 0.040]),            // front of the head
    half([0, 1, 0.55], [0, 1.722, 0.080]),       // upper border (junction with the galea), lower at the sides
    half([-1, 0.16, 0], [0.0035, 1.660, 0]),     // medial border: the bellies diverge a little upwards (galea between)
    half([1, 0, -0.42], [0.049, 0, 0.060]),      // lateral border: temporal line
    half([0, -1, 0], [0, 1.659, 0]),             // lower border: the brows (the band ends on the brow ridge)
  );
}

/** Occipital region of the LEFT occipital belly (above the superior nuchal line). */
function occipitalRegion(): SdfNode {
  return S.inter(
    half([0, 0, 1], [0, 0, -0.060]),
    half([0, -1, 0], [0, 1.646, 0]),
    half([0, 1, 0], [0, 1.690, 0]),
    half([-1, 0, 0], [0.010, 0, 0]),
    half([1, 0, 0], [0.055, 0, 0]),
  );
}

/** Temporal fossa of the LEFT side (the temporalis fan; masticatory muscles, jaw.ts). */
export function temporalRegion(): SdfNode {
  return S.inter(
    S.ellipsoid([0.075, 1.648, 0.004], [0.050, 0.046, 0.050]),
    half([-1, 0, 0], [0.030, 0, 0]),
  );
}

export function epicranius(): SdfNode {
  const fr = frontalRegion(), oc = occipitalRegion(), tp = temporalRegion();
  // fibres: the frontal and occipital bellies vertical (up into the galea), the galea front to back
  const frontalL = S.fiber(envSheet(EPI0, EPI1, fr, MUSCLE, 'mus_frontalis'), [0, 1, 0]);
  const occipitalL = S.fiber(envSheet(EPI0, EPI1, oc, MUSCLE, 'mus_occipitalis'), [0, 1, 0.25]);
  // galea aponeurotica: the rest of the vault above the temporal lines, between the bellies
  const notBellies = S.union(fr, S.mirrorX(fr), oc, S.mirrorX(oc), tp, S.mirrorX(tp));
  const galea = S.fiber(S.tag(S.subtract(
    S.inter(S.shell(S.offset(brainEnvelope(), (EPI0 + EPI1) / 2), (EPI1 - EPI0) / 2),
      half([0, -1, 0], [0, 1.650, 0]), half([0, -1, 0.9], [0, 1.700, 0.060])),
    notBellies,
  ), APONEUROSIS, 'mus_galea'), [0, 0, 1]);
  return S.union(galea, S.bilateral(frontalL), S.bilateral(occipitalL));
}

export function mimicMuscles(): SdfNode[] {
  return ([
    epicranius(),
    strip('orb_oculi'),
    strip('corrugator'),
    strip('procerus'),
    strip('nasalis'),
    strip('lev_labii'),
    strip('zyg_minor'),
    strip('zyg_major'),
    strip('risorius'),
    strip('dao'),
    strip('dli'),
    strip('mentalis'),
    strip('orb_oris'),
    strip('buccinator'),
  ] as (SdfNode | null)[]).filter((n): n is SdfNode => !!n);
}
