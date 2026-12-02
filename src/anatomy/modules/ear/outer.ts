/**
 * External ear of the LEFT side (except the auricle): external acoustic canal and the eardrum.
 *
 * The eardrum is a shallow cone (umbo pointing medially). `dishSide()` is the solid region LATERAL
 * of the membrane surface (the cone inside the disc, the rim plane outside it). The canal lumen is
 * clipped to dishSide + eps and the tympanic cavity to the complement − eps, so the two lumens
 * overlap only in a thin slab that the (pass-through) membrane covers completely.
 */
import type { SdfNode } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { dot, mul, frame } from '../../../sdf/math';
import { DRUM, CANAL, off, ellip } from './geom';

/** Round cone whose lateral surface is the eardrum cone (apex at the umbo). */
function drumCone(): SdfNode {
  const L = 0.02;
  const ra = 0.00004;
  const halfAngle = Math.atan2(DRUM.R, DRUM.depth);
  return S.cone(DRUM.umbo, off(DRUM.umbo, [DRUM.n, L * 1000]), ra, ra + L * Math.sin(halfAngle));
}

/**
 * Cylinder along the drum axis just inside the membrane rim. The canal and the tympanic cavity may
 * overlap (by ±DRUM.eps) only inside it, so every passage between them crosses the membrane.
 */
export function drumCylinder(): SdfNode {
  return S.cylinder(off(DRUM.c, [DRUM.n, -25]), off(DRUM.c, [DRUM.n, 25]), DRUM.R - 0.00015);
}

/** Solid region lateral of the eardrum surface (unbounded: lateral half-space outside the disc). */
export function dishSide(): SdfNode {
  const n = DRUM.n;
  return S.union(drumCone(), S.plane(mul(n, -1), -dot(DRUM.c, n)));
}

export function canalLumen(): SdfNode {
  const tube = S.tube(CANAL.pts, CANAL.r, { t: 'ear_canal_skin', l: 'ear_canal', smooth: 5 });
  // slightly oval, funnel-shaped opening into the concha
  const mouth = ellip(CANAL.pts[1], [0.0032, 0.0046, 0.0036], { t: 'ear_canal_skin', l: 'ear_canal' });
  const body = S.smooth(0.0015, tube, mouth);
  const side = S.union(dishSide(), S.inter(drumCylinder(), S.offset(dishSide(), DRUM.eps)));
  return S.inter(body, S.tag(side, 'ear_canal_skin', 'ear_canal'));
}

/** Eardrum membrane (glass layer): conical shell inside the rim. */
export function eardrum(): SdfNode {
  const { n, up, ant } = DRUM;
  const memb = S.inter(
    S.shell(drumCone(), DRUM.t),
    S.cylinder(off(DRUM.umbo, [n, -1.0]), off(DRUM.c, [n, 1.0]), DRUM.R + 0.0001),
  );
  // slightly thicker fibrocartilaginous rim (annulus) — still part of the membrane
  const annulus = S.torus(off(DRUM.c, [n, -0.05]), DRUM.R - 0.0002, 0.00042, { m: frame(ant, n, up) });
  return S.tag(S.union(memb, annulus), 'eardrum', 'ear_eardrum');
}
