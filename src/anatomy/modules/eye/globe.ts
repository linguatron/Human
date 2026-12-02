/**
 * Eyeball of the LEFT eye: sclera, cornea, iris, ciliary body, lens, zonule, the fluid/gel chambers
 * (one lumen system) with the retina, macula, optic disc and the retinal vessels.
 *
 * How the pieces map onto the registry (see docs/ARCHITECTURE.md §3):
 *  - The whole interior is ONE lumen (`eyeLumen`): anterior chamber, pupil, lens region, posterior
 *    chamber, vitreous (+ a thin retina shell, pars plana, optic-disc cup, macula/fovea). The leaf
 *    tissues are the linings seen from inside (retina, macula, optic disc, pigmented ciliary body);
 *    the leaf labels are the HUD region names.
 *  - Iris, ciliary body and retinal vessels are SOLIDS (organs layer) and are subtracted from the
 *    lumen (otherwise the lumen would carve them away). Their surfaces facing the chambers therefore
 *    take their own tissue (iris, ciliary pigment, vessel red).
 *  - The lumen is clipped to the body hull (clipToHull): the front half of the eye sits in the
 *    body's eyeball pocket / palpebral fissure, OUTSIDE the hull, so the automatic lumen wall does not
 *    close the front (it would cover the cornea). The sclera is therefore also built explicitly.
 *  - Cornea, lens and zonule are membranes (glass layer: transparent and pass-through). The lumen
 *    reaches into the cornea and contains the lens, so the observer can fly
 *    cornea → anterior chamber → pupil → lens → vitreous.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { G, P, E, mm, FUNDUS, fundusDir, onGlobe, irisFrontZ, frameZY, add, sub, mul, norm, cross } from './geom';

const Z0 = E[2];
/** Optical axis (world +Z for both eyes). */
const AXIS: V3 = [0, 0, 1];
/** Half-space z_local < z (solid side). */
const below = (z: number) => S.plane([0, 0, 1], Z0 + mm(z));
/** Half-space z_local > z (solid side). */
const above = (z: number) => S.plane([0, 0, -1], -(Z0 + mm(z)));
/** Cylinder along the optical axis between local z0..z1. */
const axisCyl = (z0: number, z1: number, r: number, o?: { round?: number }) => S.cylinder(P(0, 0, z0), P(0, 0, z1), mm(r), o);

// ─────────────────────────── outer coats ───────────────────────────
/** Outer shape of the globe: scleral sphere smoothly joined to the corneal sphere (limbal sulcus). */
function outerShape(): SdfNode {
  return S.smooth(mm(1.5), S.sphere(E, mm(G.R)), S.sphere(P(0, 0, G.cz), mm(G.rc)));
}

/** Sclera (solid): outer shape behind the limbus, hollowed by the 11 mm inner sphere. */
export function sclera(): SdfNode {
  const shellOut = S.smoothInter(mm(0.35), outerShape(), below(G.limbZ));
  // hollow: vitreous sphere + anterior segment cylinder (keeps the distance bound tight near the pupil)
  const inner = S.union(S.sphere(E, mm(G.Ri)), axisCyl(7.5, 16, 5.55));
  return S.tag(S.subtract(shellOut, inner), 'sclera', 'eye_sclera');
}

/**
 * Cornea (membrane): front surface Rc 7.8 in front of the limbus, tucked 0.45 mm under the sclera
 * edge. The transparent body is filled back to 0.5 mm in front of the iris (cornea + aqueous humour
 * as one glass volume, ≈ 2.4 mm thick at the apex): a 0.55 mm shell broke up at viewing-distance LOD
 * (1–2 mm cells) into a crumpled, mirror-like blob over the iris; a thick dome meshes as one smooth,
 * wet surface. The observer still flies through it (glass layer).
 */
export function cornea(): SdfNode {
  const c = P(0, 0, G.cz);
  const back = S.sphere(P(0, 0, G.irisCz + 0.35), mm(G.irisRf + 0.15));
  return S.tag(
    S.subtract(S.inter(S.sphere(c, mm(G.rc)), above(G.limbZ - 0.45)), back),
    'cornea', 'eye_cornea',
  );
}

// ─────────────────────────── lens & zonule ───────────────────────────
/** Biconvex lens volume inflated by `d` mm (front radius 8, back radius 5.4, rounded equator). */
function lensShape(d = 0): SdfNode {
  return S.smoothInter(mm(0.5),
    S.sphere(P(0, 0, G.lensCa), mm(G.lensRa + d)),
    S.sphere(P(0, 0, G.lensCp), mm(G.lensRp + d)),
  );
}

/** Lens (membrane) with a hint of the denser nucleus inside (two nested transparent surfaces). */
export function lens(): SdfNode {
  const nucleus = S.ellipsoid(P(0, 0, G.lensEqZ - 0.25), [mm(2.9), mm(2.9), mm(1.35)]);
  return S.union(S.tag(S.union(lensShape(0), nucleus), 'eye_lens_amber', 'eye_lens'), pupilVeil());
}

/**
 * Pupil "darkness" (membrane, pass-through): the renderer has no shadows, so the lit lens and fundus
 * made the pupil read amber/red from outside — in reality almost no light comes back out of the eye
 * and the pupil looks black. Dark-pigment glass in the pupil aperture absorbs most of that light: a
 * plug from just in front of the lens to the iris front (≈ 1.1 mm thick, just behind the corneal
 * body), split by a thin internal gap (four absorbing surfaces at close range). Labelled as the
 * pupil; the observer flies through (glass layer).
 */
function pupilVeil(): SdfNode {
  const r = G.pupilR + 0.05;
  const zM = irisFrontZ(r) + 0.3, top = 10.95;            // dome: margin height → apex (behind the cornea body)
  const R = (r * r + (top - zM) ** 2) / (2 * (top - zM));
  const dome = S.inter(S.sphere(P(0, 0, top - R), mm(R)), above(9.82), axisCyl(9, 13, r));
  // a 0.12 mm internal gap: one thick body at coarse LOD, four absorbing surfaces up close
  return S.tag(S.subtract(dome, axisCyl(10.40, 10.52, r + 0.2)), 'eye_ciliary', 'eye_pupil');
}

/** Zonule (suspensory ligament) — thin transparent annulus from the ciliary processes to the lens equator. */
export function zonule(): SdfNode {
  const z = G.lensEqZ;
  return S.tag(
    S.subtract(axisCyl(z - 0.13, z + 0.13, 5.35), axisCyl(z - 1, z + 1, 4.3)),
    'membrane', 'eye_zonule',
  );
}

// ─────────────────────────── iris ───────────────────────────
/** Iris (solid): curved diaphragm Ø 11.9 with a round pupil Ø 4, collarette, radial trabeculae and pupillary ruff. */
export function iris(): SdfNode {
  const c = P(0, 0, G.irisCz);
  const slab = S.subtract(S.sphere(c, mm(G.irisRf)), S.sphere(c, mm(G.irisRf - G.irisT)));
  const disc = S.subtract(S.inter(slab, axisCyl(6, 14, G.irisRootR)), axisCyl(6, 14, G.pupilR), mm(0.25));
  // pupillary zone 0.35 mm thicker (front bulges forward, tapering out by r ≈ 4.4 mm): the inner iris
  // stays a solid coloured ring at viewing-distance LOD (≈ 1 mm cells) instead of breaking up
  const inner = S.subtract(
    S.inter(S.subtract(S.sphere(P(0, 0, G.irisCz + 0.35), mm(G.irisRf)), S.sphere(c, mm(G.irisRf - G.irisT))), axisCyl(6, 14, 4.4, { round: mm(0.6) })),
    axisCyl(6, 14, G.pupilR), mm(0.25));
  const parts: SdfNode[] = [disc, inner];
  // collarette: raised ring ~1.4 mm from the pupil margin dividing pupillary and ciliary zones
  parts.push(S.torus(P(0, 0, irisFrontZ(3.4) + 0.2), mm(3.6), mm(0.3), { axis: AXIS }));
  // radial trabeculae of the ciliary zone: low, irregular stromal ridges (deterministic jitter)
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const N = 26;
  for (let i = 0; i < N; i++) {
    const a0 = ((i + 0.5 + (rnd() - 0.5) * 0.7) / N) * 2 * Math.PI;
    const bend = (rnd() - 0.5) * 0.12;
    const r0 = 3.6 + rnd() * 0.3, r1 = 4.9 + rnd() * 0.75, rm = (r0 + r1) / 2;
    const at = (r: number, a: number): V3 => P(Math.sin(a) * r, Math.cos(a) * r, irisFrontZ(r) - 0.13);
    // broad, low ridges (a few voxels wide at viewing distance: no sparkle at coarse LOD)
    parts.push(S.tube([at(r0 - 0.05, a0), at(rm, a0 + bend), at(r1, a0 + bend * 0.4)], mm(0.17 + rnd() * 0.05)));
  }
  const stroma = S.tag(S.smooth(mm(0.12), ...parts), 'iris', 'eye_iris');
  // pupillary ruff: dark pigment epithelium curling round the pupil margin
  const zm = (irisFrontZ(G.pupilR) * 2 - G.irisT) / 2;
  // the ruff forms the pupil margin itself (0.1 mm proud of the stroma, so the two never coincide);
  // tagged after the cut so the cut face (the visible margin) is pigment too
  const ruff = S.tag(S.subtract(S.torus(P(0, 0, zm), mm(G.pupilR + 0.12), mm(0.3), { axis: AXIS }), axisCyl(6, 14, G.pupilR - 0.1), mm(0.06)), 'pupil', 'eye_pupil');
  return S.smooth(mm(0.1), stroma, ruff);
}

// ─────────────────────────── ciliary body ───────────────────────────
/** Ciliary body (solid): ring against the sclera behind the iris root with ~32 radial ciliary processes. */
export function ciliaryBody(): SdfNode {
  // base ring lining the sclera from the pars plana to the iris root + pars plicata bulge
  const base = S.subtract(S.inter(S.sphere(E, mm(G.Ri + 0.1)), axisCyl(6.6, 9.9, 7.8)), axisCyl(2, 17, 6.2), mm(0.4));
  const parts: SdfNode[] = [base, S.torus(P(0, 0, 8.0), mm(6.55), mm(1.0), { axis: AXIS })];
  const N = 32;
  for (let i = 0; i < N; i++) {
    const a = ((i + 0.25) / N) * 2 * Math.PI;
    const rad: V3 = [Math.sin(a), Math.cos(a), 0];
    const tan: V3 = [Math.cos(a), -Math.sin(a), 0];
    const rc = 5.78 + (i % 2) * 0.1;
    parts.push(S.box(P(rad[0] * rc, rad[1] * rc, 8.3), [mm(0.3), mm(0.78), mm(0.88)], {
      m: [tan[0], tan[1], tan[2], rad[0], rad[1], rad[2], 0, 0, 1], round: mm(0.26),
    }));
  }
  return S.tag(S.smooth(mm(0.25), ...parts), 'eye_ciliary', 'eye_ciliary');
}

// ─────────────────────────── retinal vessels ───────────────────────────
/**
 * Central retinal artery/vein branches leaving the optic disc: four arcades (superior/inferior
 * temporal arching round the macula, superior/inferior nasal) and two small macular branches.
 *
 * On the retina the vessels are colour strips of the lumen lining (a tube centred on the wall,
 * clipped to a sphere 8 µm outside it — no relief). Protruding solid vessels would have to be
 * subtracted from the lumen, and then they would "win" the HUD region label in most of the vitreous
 * (a subtracted solid that is marginally nearer than the wall labels the space in front of it).
 * Only inside the optic-disc cup, below the level of the retina, are the trunks real 3-D solids.
 */
const ARCADES: { pts: [number, number][]; side: number }[] = [
  // superior / inferior temporal arcades arching round the macula (≈ 3.5 mm above / below the fovea)
  { pts: [[-20, 1.5], [-18.5, 7.5], [-13, 14], [-4, 18], [7, 18.5], [17, 16.5], [27, 12.5], [37, 8], [46, 3.5]], side: 1 },
  { pts: [[-20, 1.5], [-18.5, -4.5], [-13, -11.5], [-4, -16], [7, -16.5], [17, -14.5], [27, -10.5], [37, -6], [46, -1.5]], side: -1 },
  // superior / inferior nasal branches
  { pts: [[-20, 1.5], [-22.5, 6.5], [-27, 12], [-34, 18], [-42, 24]], side: 1 },
  { pts: [[-20, 1.5], [-22.5, -3.5], [-27, -9], [-34, -15], [-42, -21]], side: -1 },
  // small macular branches ending at the edge of the macula (the fovea itself stays avascular)
  { pts: [[-18, 5], [-12, 6], [-7, 5.5]], side: 1 },
  { pts: [[-18, -2], [-12, -3.5], [-7, -6]], side: -1 },
];

interface Vessel { uv: [number, number][]; r0: number; r1: number; t: string }

/** Artery + vein (the vein wider and darker, slightly towards the periphery) for every branch. */
function vessels(): Vessel[] {
  const out: Vessel[] = [];
  ARCADES.forEach((a, k) => {
    const main = k < 4;
    const off = (dv: number): [number, number][] => a.pts.map(([u, v], i) => (i === 0 ? [u, v] : [u + dv * 0.35, v + dv * a.side]));
    out.push({ uv: off(main ? -0.75 : -0.35), r0: main ? 0.1 : 0.06, r1: main ? 0.06 : 0.035, t: 'eye_retinal_artery' });
    out.push({ uv: off(main ? 0.95 : 0.4), r0: main ? 0.13 : 0.07, r1: main ? 0.075 : 0.04, t: 'eye_retinal_vein' });
  });
  return out;
}

/** Vessel strips: lumen-lining caps (8 µm proud of the retina, above the 3–6 µm retina/macula caps). */
export function vesselStrips(): SdfNode {
  const parts = vessels().map((v) => {
    const pts = v.uv.map(([u, w]) => onGlobe(fundusDir(u, w), G.Ri));
    const rs = v.uv.map((_, i) => mm(v.r0 + ((v.r1 - v.r0) * i) / Math.max(1, v.uv.length - 1)));
    return S.tag(S.inter(S.tube(pts, rs, { smooth: 3 }), S.sphere(E, mm(G.Ri + 0.008))), v.t, 'eye_retinal_vessels');
  });
  return S.union(...parts);
}

/** Vessel trunks inside the optic-disc cup (solid), from the cup floor up to the rim, below retina level. */
export function discVessels(): SdfNode {
  const parts = vessels().filter((_, i) => i < 8).map((v) => {
    const [u0, w0] = v.uv[0], [u1, w1] = v.uv[1];
    const d = Math.hypot(u1 - u0, w1 - w0);
    const rim: [number, number] = [u0 + ((u1 - u0) / d) * 4.6, w0 + ((w1 - w0) / d) * 4.6];
    const c: [number, number] = [u0 + ((u1 - u0) / d) * 0.5, w0 + ((w1 - w0) / d) * 0.5];
    const pts = [onGlobe(fundusDir(c[0], c[1]), G.Ri + 0.32), onGlobe(fundusDir(rim[0], rim[1]), G.Ri + 0.1 + v.r0)];
    return S.tube(pts, [mm(v.r0 * 1.1), mm(v.r0)], { t: v.t, l: 'eye_retinal_vessels' });
  });
  return S.union(...parts);
}

// ─────────────────────────── chambers (lumen) ───────────────────────────
/** Everything solid that hangs inside the eye (subtracted from the lumen). */
export function innerSolids(): SdfNode {
  return S.union(iris(), ciliaryBody(), discVessels());
}

/** Optic disc centre direction (eye-local unit vector). */
export const DISC_DIR = fundusDir(FUNDUS.disc[0], FUNDUS.disc[1]);
export const FOVEA_DIR = fundusDir(FUNDUS.fovea[0], FUNDUS.fovea[1]);

/**
 * The eye's cavities as ONE lumen.
 *
 * Distance-bound hygiene (collision and auto-scale use this field): a union of pieces that merely
 * touch or overlap thinly has a field close to 0 along the seam even deep inside the cavity — an
 * invisible "wall" that would shrink the observer. Therefore
 *  - the vitreous runs right up to the wall, and the retina / pars plana / macula are thin label caps
 *    (protruding 3–6 µm) that only decide the lining tissue and, near the wall, the HUD label;
 *  - the chamber pieces that partition the volume for their labels (anterior chamber, pupil, lens,
 *    posterior chamber, vitreous) are joined with smooth unions, which keep the field deep across
 *    the junctions. Their outer surfaces only cross inside the iris / ciliary body, which are
 *    subtracted afterwards, so the smoothing never shows.
 */
export function eyeLumen(): SdfNode {
  const cc = P(0, 0, G.cz);
  // anterior chamber: behind the cornea (reaching half-way into it), in front of the iris
  const ac = S.tag(
    S.subtract(
      S.inter(S.sphere(cc, mm(G.rc - G.cornT / 2)), axisCyl(8.8, 14.5, G.acR, { round: mm(0.3) })),
      S.sphere(P(0, 0, G.irisCz), mm(G.irisRf - 0.12)),
    ),
    'sclera', 'eye_anterior_chamber');
  // pupil: channel through the iris aperture from the lens up into the anterior chamber
  const pupil = S.tag(axisCyl(9.3, 11.2, G.pupilR), 'iris', 'eye_pupil');
  // lens region (the lens itself is a pass-through membrane inside the lumen)
  const lensRegion = S.tag(lensShape(0.1), 'lens', 'eye_lens');
  // posterior chamber: between the iris, ciliary processes and lens
  const pc = S.tag(S.subtract(axisCyl(7.9, 9.85, 6.25), lensShape(-0.6)), 'iris', 'eye_posterior_chamber');
  // vitreous body: the large rear chamber up to the retina (hyaloid fossa round the back of the lens)
  const vitreous = S.tag(S.subtract(S.inter(S.sphere(E, mm(G.Ri)), below(8.45)), lensShape(-0.6)), 'eye_fundus', 'eye_vitreous');

  // label caps on the wall: retina behind the ora serrata, pigmented pars plana in front of it.
  // Each is deeper than the vitreous within ≈ 0.2 mm of the wall (HUD shows "Сетчатка" there).
  const cap = (h: number) => S.subtract(S.sphere(E, mm(G.Ri + h)), S.sphere(E, mm(G.Ri - 0.4)));
  const retina = S.tag(S.inter(cap(0.003), below(G.oraZ)), 'eye_fundus', 'eye_retina');
  const parsPlana = S.tag(S.inter(cap(0.003), above(G.oraZ), below(8.45)), 'eye_ciliary', 'eye_ciliary');
  // macula lutea (Ø ≈ 4.4 mm): tissue region (6 µm cap inside a cone round the fovea direction, no
  // visible step at its edge); the fovea centralis is a small pit in its centre
  const fd = FOVEA_DIR;
  const macula = S.tag(S.inter(
    cap(0.006),
    S.plane([-fd[0], -fd[1], -fd[2]], -(E[0] * fd[0] + E[1] * fd[1] + E[2] * fd[2]) - mm(G.Ri - 0.22)),
  ), 'eye_macula', 'eye_macula');
  const fovea = S.tag(S.sphere(onGlobe(fd, G.Ri + 0.18 - 0.9), mm(0.9)), 'eye_macula', 'eye_macula');
  // optic disc: pale disc Ø ≈ 1.7 mm with a shallow (0.3 mm) physiological cup
  const disc = S.tag(S.sphere(onGlobe(DISC_DIR, G.Ri - 1.054), mm(1.354)), 'optic_disc', 'eye_optic_disc');

  const front = S.smooth(mm(1.0), ac, pupil);
  const back = S.smooth(mm(1.5), pupil, lensRegion, pc, vitreous);
  // wall details join with a plain union (a smooth union of lumens would carve grooves round rims)
  const all = S.union(front, back, retina, parsPlana, macula, fovea, disc, vesselStrips());
  return S.subtract(all, innerSolids());
}

/** Unit helpers re-exported for orbit.ts. */
export { add, sub, mul, norm, cross, frameZY };
