/**
 * Middle ear of the LEFT side: tympanic cavity (meso-, epi-, hypotympanum, aditus and mastoid
 * antrum), ossicular chain, tendons of the tensor tympani and stapedius, chorda tympani, and the
 * auditory (Eustachian) tube.
 *
 * Solids that sit INSIDE the cavity (ossicles, tendons, chorda, facial canal, labyrinth bulge =
 * promontory) are subtracted from the cavity lumen, otherwise the lumen would carve them away.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, norm, frame, dot, cross } from '../../../sdf/math';
import { EAR } from '../../landmarks';
import { DRUM, OSS, TYMP, RW, mm, rel, off, lerp3, ellip } from './geom';
import { labyrinth, facialCanal, ovalWindowChannel, roundWindowChannel, HOOK } from './inner';
import { dishSide, drumCylinder } from './outer';

const MUC = 'middle_ear_mucosa';
/** Tissue of the ossicles: bone as smooth as it is under its thin mucosa, too slight for the osteons of large bones. */
export const OSSICLE = 'ossicle';

function frameZ(z: V3, yHint: V3 = [0, 1, 0]) {
  const ez = norm(z);
  const ey = norm(sub(yHint, mul(ez, dot(yHint, ez))));
  return frame(cross(ey, ez), ey, ez);
}

// ─────────────────────────── ossicles ───────────────────────────
export function malleus(): SdfNode {
  const o = OSS, l = 'ear_malleus', t = OSSICLE;
  return S.smooth(mm(0.35),
    ellip(o.head, [mm(1.15), mm(1.4), mm(1.1)], { t, l, m: frameZ(sub(o.head, o.neck), [0, 0, 1]) }),
    S.cone(o.head, o.neck, mm(0.8), mm(0.55), { t, l }),
    S.cone(o.neck, o.latProc, mm(0.55), mm(0.5), { t, l }),
    // lateral process: small knob pressing on the eardrum
    S.cone(o.latProc, off(o.latProc, [DRUM.n, 0.45]), mm(0.42), mm(0.25), { t, l }),
    // handle (manubrium) along the membrane down to the umbo, spatulate end
    S.tube([o.latProc, o.handleMid, o.umboM], [mm(0.48), mm(0.44), mm(0.4)], { t, l }),
    ellip(o.umboM, [mm(0.62), mm(0.62), mm(0.32)], { t, l, m: frameZ(DRUM.n) }),
    // anterior process
    S.cone(o.neck, o.antProc, mm(0.32), mm(0.14), { t, l }),
  );
}

export function incus(): SdfNode {
  const o = OSS, l = 'ear_incus', t = OSSICLE;
  return S.smooth(mm(0.35),
    ellip(o.incBody, [mm(1.15), mm(1.5), mm(1.25)], { t, l, m: frameZ(sub(o.incBody, o.incLongTip), [0, 0, 1]) }),
    S.cone(o.incBody, o.incShort, mm(0.85), mm(0.35), { t, l }),
    S.tube([o.incBody, o.incLongMid, o.incLongTip], [mm(0.62), mm(0.46), mm(0.4)], { t, l, smooth: 3 }),
    // lenticular process bending medially to the stapes head
    S.cone(o.incLongTip, o.lenticular, mm(0.36), mm(0.38), { t, l }),
  );
}

export function stapes(): SdfNode {
  const o = OSS, l = 'ear_stapes', t = OSSICLE;
  const fp = o.footplate;
  const neck = rel(o.stHead, -0.55, 0, 0);
  const lateralFace = rel(fp, 0.22, 0, 0);
  const antEnd = rel(lateralFace, 0, 0.05, 1.05);
  const postEnd = rel(lateralFace, 0, 0.05, -1.05);
  const crus = (end: V3, side: number) => S.tube(
    [neck, add(lerp3(neck, end, 0.5), [0, 0, mm(0.38 * side)]), end],
    [mm(0.3), mm(0.24), mm(0.26)], { t, l, smooth: 3 },
  );
  return S.smooth(mm(0.18),
    S.sphere(o.stHead, mm(0.42), { t, l }),
    S.cone(o.stHead, neck, mm(0.36), mm(0.3), { t, l }),
    crus(antEnd, 1),
    crus(postEnd, -1),
    footplate(),
  );
}

/** Stapes footplate: oval plate in the oval window, leaving a narrow annular gap. */
export function footplate(): SdfNode {
  return ellip(OSS.footplate, [mm(0.3), mm(0.6), mm(1.33)], { t: OSSICLE, l: 'ear_stapes' });
}

export function ossicles(): SdfNode {
  return S.union(malleus(), incus(), stapes());
}

/** Tendons + chorda tympani (thin strands crossing the cavity). */
export function strands(): { tendons: SdfNode; chorda: SdfNode } {
  const o = OSS;
  // tensor tympani: from the cochleariform process (medial wall, above the promontory) to the malleus neck
  const cochleariform = rel(EAR.tympanic, -2.0, 2.6, 2.0);
  const tensor = S.tube([rel(cochleariform, -0.8, 0, 0.3), cochleariform, lerp3(cochleariform, o.neck, 0.6), add(o.neck, [mm(-0.2), mm(-0.3), 0])],
    [mm(0.4), mm(0.34), mm(0.3), mm(0.3)], { t: 'tendon', l: 'ear_tensor_tympani', smooth: 2 });
  // stapedius: from the pyramidal eminence (posterior wall) to the stapes neck
  const pyramid = rel(EAR.tympanic, -0.4, 0.4, -7.4);
  const stapedius = S.union(
    S.cone(rel(pyramid, -0.3, -0.2, -0.9), pyramid, mm(0.7), mm(0.45), { t: 'bone', l: 'ear_stapedius' }),
    S.tube([pyramid, rel(o.stHead, -0.3, 0.05, -0.35)], [mm(0.26), mm(0.22)], { t: 'tendon', l: 'ear_stapedius' }),
  );
  // chorda tympani: posterior wall → between the handle of the malleus and the long process of the incus → anterior wall
  const yC = o.latProc[1] + mm(0.15);
  const chordaPts: V3[] = [
    [o.latProc[0] - mm(0.5), yC - mm(0.45), EAR.tympanic[2] - mm(8.6)],
    [o.latProc[0] - mm(0.9), yC - mm(0.2), EAR.tympanic[2] - mm(5.8)],
    [o.latProc[0] - mm(1.05), yC + mm(0.05), o.latProc[2] - mm(0.3)],
    [o.latProc[0] - mm(0.8), yC, EAR.tympanic[2] + mm(2.6)],
    [o.latProc[0] - mm(0.55), yC - mm(0.5), EAR.tympanic[2] + mm(5.2)],
  ];
  const chorda = S.tube(chordaPts, mm(0.22), { t: 'nerve', l: 'ear_chorda_tympani', smooth: 3 });
  return { tendons: S.union(tensor, stapedius), chorda };
}

// ─────────────────────────── tympanic cavity ───────────────────────────
function cavityShape(): SdfNode {
  const { n, up, ant } = DRUM;
  const l = 'ear_tympanic';
  const drumSide = ellip(off(DRUM.c, [n, -1.3]), [mm(6.0), mm(6.2), mm(3.0)], { t: MUC, l, m: frame(ant, up, n) });
  const meso = ellip(TYMP.meso, [mm(2.9), mm(5.0), mm(5.6)], { t: MUC, l });
  // medial extension: the promontory (basal turn of the cochlea) is sculpted into it by the labyrinth envelope
  const medial = ellip(rel(TYMP.meso, -2.2, -1.6, 0.6), [mm(2.0), mm(3.6), mm(4.4)], { t: MUC, l: 'ear_promontory' });
  const epi = ellip(TYMP.epi, [mm(3.2), mm(2.6), mm(4.7)], { t: MUC, l: 'ear_epitympanum' });
  const hypo = ellip(TYMP.hypo, [mm(2.5), mm(2.3), mm(4.2)], { t: MUC, l });
  const proto = S.capsule(rel(TYMP.meso, -0.3, -0.6, 3.0), TYMP.proto, mm(2.0), { t: MUC, l });
  const aditus = S.tube([rel(TYMP.epi, 0.2, 0.1, -2.6), TYMP.aditus, TYMP.antrum], [mm(1.6), mm(1.4), mm(1.6)], { t: MUC, l: 'ear_antrum' });
  const antrum = ellip(TYMP.antrum, [mm(3.0), mm(2.6), mm(3.4)], { t: MUC, l: 'ear_antrum' });
  return S.smooth(mm(1.4), drumSide, meso, medial, epi, hypo, proto, aditus, antrum);
}

/** Bony part of the auditory tube + cartilaginous part (separate lumen systems, overlapping at the isthmus). */
export const TUBE = (() => {
  const a = EAR.eustachianTympanic, b = EAR.eustachianPharyngeal;
  // offsets authored for a 24 mm drop from the tympanic to the pharyngeal opening; the vertical
  // components scale with the actual drop (the tube runs forward, medially and down, ≈ 25°)
  const k = (a[1] - b[1]) / 0.024;
  const r = (x: number, y: number, z: number) => rel(a, x, y * k, z);
  const bony: V3[] = [r(0.8, 0.4, -1.2), a, r(-2.6, -2.4, 4.2), r(-8.2, -7.2, 6.6), r(-14.6, -12.6, 7.4)];
  const cart: V3[] = [r(-13.0, -11.4, 7.3), r(-19.0, -16.4, 7.8), r(-24.6, -20.6, 8.0), b, rel(b, -2.6, -1.4, 0.2)];
  return {
    bony, bonyR: [mm(2.0), mm(1.9), mm(1.6), mm(1.35), mm(1.2)],
    cart, cartR: [mm(1.2), mm(1.4), mm(1.7), mm(2.1), mm(2.6)],
    isthmus: r(-14.0, -12.1, 7.4),
    opening: b,
  };
})();

/** Everything that hangs inside the cavity (must be excluded from every lumen that reaches it). */
export function cavityInclusions(): SdfNode {
  const { tendons, chorda } = strands();
  return S.union(ossicles(), tendons, chorda);
}

export function middleEarLumen(): SdfNode {
  const lab = labyrinth();
  // the promontory and the facial canal prominence shape the medial wall; like the whole cavity they
  // are covered by mucosa (lab.outer is tagged so; the canal keeps its label)
  let cav: SdfNode = S.subtract(cavityShape(), lab.outer, mm(0.8));
  cav = S.subtract(cav, S.tag(facialCanal(), MUC), mm(0.4));
  // the round window lies at the bottom of a niche: bone all round the membrane for ≥ 0.7 mm (the
  // cavity used to reach the membrane's rim on one side, leaving it bare there — a ragged dark line)
  const rwAxis = HOOK.rwMem;
  cav = S.subtract(cav, S.cylinder(add(rwAxis, mul(RW.dir, mm(-0.4))), add(rwAxis, mul(RW.dir, mm(0.7))), mm(1.4), { t: MUC, l: 'ear_promontory', round: mm(0.25) }), mm(0.3));
  // oval & round window niches lead through the bony labyrinth wall to the windows (rounded rims: a
  // sharp rim meshes as a ragged dark outline)
  cav = S.smooth(mm(0.3), cav, ovalWindowChannel('middle'), roundWindowChannel('middle'));
  cav = S.subtract(cav, cavityInclusions());
  // lateral boundary: the eardrum surface (overlap ±eps with the canal lumen)
  const lateral = S.union(S.subtract(dishSide(), drumCylinder()), S.offset(dishSide(), -DRUM.eps));
  cav = S.subtract(cav, S.tag(lateral, MUC, 'ear_tympanic'));
  const bonyTube = S.tube(TUBE.bony, TUBE.bonyR, { t: MUC, l: 'ear_eustachian', smooth: 3 });
  return S.union(cav, bonyTube);
}

export function eustachianCartLumen(): SdfNode {
  return S.tube(TUBE.cart, TUBE.cartR, { t: 'airway_mucosa', l: 'ear_eustachian', smooth: 3 });
}

export function middleEarSolids(): { skeleton: SdfNode; nervous: SdfNode; organs: SdfNode } {
  const { tendons, chorda } = strands();
  return { skeleton: ossicles(), nervous: chorda, organs: tendons };
}

void mul;
