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
import { G, P, E, mm, FUNDUS, fundusDir, onGlobe, irisFrontZ, frameZY, ellip, add, sub, mul, norm, cross } from './geom';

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
  // of the anterior chamber's radius, its rim edge rounded. A narrower cylinder (5.55 mm) crossed the
  // chamber's front sphere at a grazing angle right at the rim: a knife edge that meshed as a
  // saw-tooth with white glints along the limbus.
  return S.tag(S.subtract(S.subtract(shellOut, S.sphere(E, mm(G.Ri))), axisCyl(7.5, 16, G.acR), mm(0.2)), 'sclera', 'eye_sclera');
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
/**
 * Iris (solid): curved diaphragm Ø 11.9 with a round pupil Ø 4. Front surface:
 *  - pupillary zone (pupil margin → collarette, r ≤ 3.4): circular fibre relief over the sphincter
 *    of the pupil (S.ring), edged by the dark pigment ruff at the margin;
 *  - collarette: a low wavy ridge ≈ 1.4 mm from the pupil margin;
 *  - ciliary zone (collarette → root): radial stroma (S.fan about the optical axis) with ≈ 70 thin
 *    trabeculae of varied length, a few crypts beside the collarette and interrupted concentric
 *    contraction furrows towards the root; the root edge is rounded.
 */
export function iris(): SdfNode {
  const c = P(0, 0, G.irisCz);
  const COL = 3.4;
  const slab = S.subtract(S.sphere(c, mm(G.irisRf)), S.sphere(c, mm(G.irisRf - G.irisT)));
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  /** Point at radius r, angle a (0 = up, clockwise seen from the front) and `dz` mm off the front surface. */
  const at = (r: number, a: number, dz: number): V3 => P(Math.sin(a) * r, Math.cos(a) * r, irisFrontZ(r) + dz);

  // ciliary zone: radial fibres; rounded root (a hard cylinder cut meshed as a saw-tooth rim)
  const root = S.smoothInter(mm(0.3), slab, axisCyl(6, 14, G.irisRootR));
  const ciliaryBase = S.subtract(root, axisCyl(6, 14, COL - 0.2), mm(0.1));
  // chamber angle: the iris front curves up into the wall of the anterior chamber (the lumen's edge
  // at r = acR) in a fillet — the sharp 90° crease there meshed as a saw-tooth with glints along the
  // limbus. Fillet = smooth union with a ring standing on the wall, minus the ring; only the iris
  // periphery (r > 4.9) in front of z = 9.85 (the root's back stays as it is), joined with a plain
  // union (identical to the iris surface away from the wall: no bulge).
  const ring = S.subtract(axisCyl(9.5, 10.45, 6.4), axisCyl(9, 11, G.acR));
  const angleFillet = S.subtract(S.inter(S.smooth(mm(0.4), root, ring), above(9.85)), S.union(ring, axisCyl(6, 14, 4.9)));
  const cil: SdfNode[] = [ciliaryBase];
  // trabeculae: thin radial stromal ridges of varied length from the collarette towards the root
  const N = 70;
  for (let i = 0; i < N; i++) {
    const a0 = ((i + 0.5 + (rnd() - 0.5) * 0.8) / N) * 2 * Math.PI;
    const r0 = COL + 0.05 + rnd() * 0.45;
    const r1 = Math.min(5.35, r0 + 0.7 + rnd() * 1.5);
    const bend = (rnd() - 0.5) * 0.08;
    const w = 0.075 + rnd() * 0.05;
    const rm = (r0 + r1) / 2;
    cil.push(S.tube([at(r0, a0, -0.5 * w), at(rm, a0 + bend, -0.45 * w), at(r1, a0 + bend * 0.3, -0.7 * w)], [mm(w * 0.8), mm(w), mm(w * 0.6)]));
  }
  // contraction furrows: interrupted concentric grooves in the outer ciliary zone
  const furrows: SdfNode[] = [];
  for (const rf of [4.75, 5.2]) {
    for (let j = 0; j < 4; j++) {
      const mid = (j + 0.2 + rnd() * 0.6) * (Math.PI / 2);
      const half = 0.35 + rnd() * 0.3;
      // arc in the local XY plane centred on +Y; rotate about the optical axis to `mid`
      const ca = Math.cos(mid), sa = Math.sin(mid);
      furrows.push(S.arc(P(0, 0, irisFrontZ(rf) + 0.07), mm(rf), mm(0.11), half, { m: [ca, -sa, 0, sa, ca, 0, 0, 0, 1] }));
    }
  }
  // crypts of Fuchs: a few irregular lozenge-shaped pits beside the collarette (unevenly spaced)
  const crypts: SdfNode[] = [];
  for (const a0 of [0.35, 0.62, 1.9, 2.75, 3.05, 4.3, 5.1]) {
    const a = a0 + (rnd() - 0.5) * 0.2;
    const r = COL + 0.35 + rnd() * 0.45;
    const rad: V3 = [Math.sin(a), Math.cos(a), 0], tan: V3 = [Math.cos(a), -Math.sin(a), 0];
    crypts.push(ellip(at(r, a, 0.08), [mm(0.2 + rnd() * 0.14), mm(0.32 + rnd() * 0.25), mm(0.2)], { m: [tan[0], tan[1], tan[2], rad[0], rad[1], rad[2], 0, 0, 1] }));
  }
  const ciliaryZone = S.fiber(S.subtract(S.union(S.smooth(mm(0.08), ...cil), angleFillet), S.union(...furrows, ...crypts), mm(0.1)),
    S.fan(P(0, 0, irisFrontZ(0)), { axis: AXIS }));

  // pupillary zone with the sphincter's circular fibres
  const pupillaryZone = S.fiber(S.subtract(S.inter(slab, axisCyl(6, 14, COL + 0.2)), axisCyl(6, 14, G.pupilR), mm(0.25)),
    S.ring(P(0, 0, irisFrontZ(0)), AXIS));
  // collarette: low wavy ridge between the zones (hides their seam)
  const colPts: V3[] = [];
  for (let i = 0; i <= 48; i++) {
    const a = (i / 48) * 2 * Math.PI;
    colPts.push(at(COL + 0.1 * Math.sin(a * 13) + 0.05 * Math.sin(a * 5 + 1), a, -0.08));
  }
  const collarette = S.tube(colPts, mm(0.17));
  const stroma = S.tag(S.smooth(mm(0.12), ciliaryZone, pupillaryZone, collarette), 'iris', 'eye_iris');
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

// ─────────────────────────── fundus landmarks ───────────────────────────
/** Optic disc centre direction (eye-local unit vector). */
export const DISC_DIR = fundusDir(FUNDUS.disc[0], FUNDUS.disc[1]);
export const FOVEA_DIR = fundusDir(FUNDUS.fovea[0], FUNDUS.fovea[1]);
/** Fundus degrees → mm on the retina. */
const DEG = (G.Ri * Math.PI) / 180;

/**
 * Optic disc: vertically oval (≈ 1.5 × 1.8 mm), level with the retina — a pinkish-orange
 * neuroretinal rim round a pale central cup (cup/disc ≈ 0.4). The cup: a pit `depth` deep and
 * `r` wide at the surface, its rim rounded by a smooth union (k).
 */
const DISC = { rx: 0.75, ry: 0.9 };
const CUP = { r: 0.28, depth: 0.22, k: 0.12 };
/**
 * Fovea centralis: a smooth, shallow pit Ø ≈ 1.5 mm, 0.12 mm deep (walls ≤ ≈ 18°: a steeper pit lit
 * by the head lamp read as a dark ball).
 */
const FOVEA = { r: 0.75, depth: 0.12, k: 0.2 };

/** Sphere radius of a pit `depth` deep and `r` wide at the surface. */
const pitR = (p: { r: number; depth: number }) => (p.r * p.r + p.depth * p.depth) / (2 * p.depth);

/**
 * A smooth pit in the retina (lumen piece): the inner globe sphere smoothly united with a sphere
 * bulging `depth` beyond it along `dir`, clipped to the neighbourhood (beyond the clip the plain
 * retina caps lie deeper and win the surface).
 */
function pit(dir: V3, p: { r: number; depth: number; k: number }, clip: number): SdfNode {
  const R = pitR(p);
  return S.inter(
    S.smooth(mm(p.k), S.sphere(E, mm(G.Ri)), S.sphere(onGlobe(dir, G.Ri + p.depth - R), mm(R))),
    S.sphere(onGlobe(dir, G.Ri), mm(clip)),
  );
}

/** Polynomial smooth minimum (the same as sdf/evalScalar smin; scale-free, used in mm). */
function smin(a: number, b: number, k: number): number {
  let h = 0.5 + (0.5 * (b - a)) / k;
  h = h < 0 ? 0 : h > 1 ? 1 : h;
  return b + (a - b) * h - k * h * (1 - h);
}

/** Depth (mm, outwards) of the wall below the retina level along direction d: the optic-disc cup. */
function cupDepth(d: V3): number {
  const R = pitR(CUP);
  const c = DISC_DIR.map((x) => x * (G.Ri + CUP.depth - R));
  const f = (rho: number) => smin(rho - G.Ri, Math.hypot(d[0] * rho - c[0], d[1] * rho - c[1], d[2] * rho - c[2]) - R, CUP.k);
  if (f(G.Ri) >= 0) return 0;
  let lo = G.Ri, hi = G.Ri + CUP.depth + CUP.k;
  for (let i = 0; i < 30; i++) {
    const m = (lo + hi) / 2;
    if (f(m) < 0) lo = m; else hi = m;
  }
  return lo - G.Ri;
}

// ─────────────────────────── retinal vessels ───────────────────────────
/**
 * Branches of the central retinal artery and vein, in fundus degrees (u temporal, v superior; see
 * geom.ts fundusDir). All start in the optic-disc cup. The superior and inferior temporal arcades
 * arch round the macula ≈ 3.4 mm above / below the fovea and then diverge towards the periphery;
 * second-order branches run to the periphery and towards the macula (ending ≥ 1.2 mm from the
 * fovea: the foveal avascular zone), with small third-order twigs. `parent`/`at`: the branch leaves
 * that vertex of its parent. `r`: vein radius (mm) at the start and end; arteries are ≈ 0.78× that.
 */
interface VesselDef { pts: [number, number][]; r: [number, number]; parent?: number; at?: number }
const D0: [number, number] = [FUNDUS.disc[0], FUNDUS.disc[1]];
const VESSELS: VesselDef[] = [
  // 0–1 superior / inferior temporal arcades
  { pts: [D0, [-19.4, 4.6], [-17.6, 9], [-13.8, 13.6], [-7, 17], [1, 18.6], [10, 19.4], [19, 21], [28, 24], [37, 28.5], [46, 34]], r: [0.09, 0.045] },
  { pts: [D0, [-19.4, -1.8], [-17.6, -6.2], [-13.8, -10.8], [-7, -14.4], [1, -16], [10, -16.8], [19, -18.4], [28, -21.4], [37, -26], [46, -31.5]], r: [0.09, 0.045] },
  // 2–3 superior / inferior nasal
  { pts: [D0, [-21.6, 5], [-25, 10], [-30, 15.5], [-37.5, 22], [-46, 29]], r: [0.075, 0.04] },
  { pts: [D0, [-21.6, -2], [-25, -7], [-30, -12.5], [-37.5, -19], [-46, -26]], r: [0.075, 0.04] },
  // 4–5 small macular branches from the temporal side of the disc
  { pts: [D0, [-16.6, 3.0], [-12, 4.2], [-7.5, 4.6], [-4, 4.2]], r: [0.045, 0.03] },
  { pts: [D0, [-16.6, 0], [-12, -1.8], [-7.5, -3.2], [-4, -3.6]], r: [0.045, 0.03] },
  // 6–11 from the superior arcade: towards the macula, to the periphery
  { parent: 0, at: 5, pts: [[1, 18.6], [2.6, 14], [3.8, 9.6], [4.2, 6.4]], r: [0.04, 0.03] },
  { parent: 0, at: 4, pts: [[-7, 17], [-5.2, 12.6], [-3.6, 9]], r: [0.04, 0.03] },
  { parent: 0, at: 3, pts: [[-13.8, 13.6], [-14.4, 20], [-14, 27], [-12.6, 35]], r: [0.055, 0.035] },
  { parent: 0, at: 6, pts: [[10, 19.4], [11.6, 25], [13.6, 31], [15, 38]], r: [0.05, 0.035] },
  { parent: 0, at: 7, pts: [[19, 21], [24, 18.5], [30, 16.5], [38, 15.5], [46, 15]], r: [0.05, 0.035] },
  { parent: 0, at: 9, pts: [[37, 28.5], [40, 36], [42, 44]], r: [0.042, 0.032] },
  // 12–17 the same from the inferior arcade
  { parent: 1, at: 5, pts: [[1, -16], [2.6, -12.4], [3.6, -9.4], [4, -7.2]], r: [0.04, 0.03] },
  { parent: 1, at: 4, pts: [[-7, -14.4], [-5.2, -10.4], [-3.6, -7.4]], r: [0.04, 0.03] },
  { parent: 1, at: 3, pts: [[-13.8, -10.8], [-14.4, -17.4], [-14, -24.4], [-12.6, -32.4]], r: [0.055, 0.035] },
  { parent: 1, at: 6, pts: [[10, -16.8], [11.6, -22.4], [13.6, -28.4], [15, -35.4]], r: [0.05, 0.035] },
  { parent: 1, at: 7, pts: [[19, -18.4], [24, -16], [30, -14.2], [38, -13.2], [46, -12.8]], r: [0.05, 0.035] },
  { parent: 1, at: 9, pts: [[37, -26], [40, -33.5], [42, -41.5]], r: [0.042, 0.032] },
  // 18–21 from the nasal branches
  { parent: 2, at: 2, pts: [[-25, 10], [-31, 9], [-38, 9.6], [-46, 11]], r: [0.048, 0.032] },
  { parent: 2, at: 3, pts: [[-30, 15.5], [-29, 22], [-28, 30]], r: [0.045, 0.032] },
  { parent: 3, at: 2, pts: [[-25, -7], [-31, -6], [-38, -6.6], [-46, -8]], r: [0.048, 0.032] },
  { parent: 3, at: 3, pts: [[-30, -12.5], [-29, -19], [-28, -27]], r: [0.045, 0.032] },
];

/** Third-order twigs: one from the middle of every second-order branch (alternating sides). */
function withTwigs(defs: VesselDef[]): VesselDef[] {
  const out = defs.slice();
  defs.forEach((v, i) => {
    if (v.parent === undefined || v.pts.length < 3) return;
    const k = v.pts.length >> 1;
    const [u0, w0] = v.pts[k], [u1, w1] = v.pts[k + 1] ?? v.pts[k];
    const [up, wp] = v.pts[k - 1];
    const du = u1 - up, dw = w1 - wp, l = Math.hypot(du, dw) || 1;
    const side = i % 2 ? 1 : -1;
    const ca = Math.cos(0.75 * side), sa = Math.sin(0.75 * side);
    const tu = (du * ca - dw * sa) / l, tw = (du * sa + dw * ca) / l;
    const end: [number, number] = [u0 + tu * 5, w0 + tw * 5];
    // the fovea stays avascular
    if (Math.hypot(end[0] - FUNDUS.fovea[0], end[1] - FUNDUS.fovea[1]) < 7) return;
    out.push({ parent: i, at: k, pts: [[u0, w0], [u0 + tu * 2.6, w0 + tw * 2.6 + 0.3 * side], end], r: [0.032, 0.026] });
  });
  return out;
}

/** Catmull-Rom densification of a uv polyline (n samples per segment). */
function densify(p: [number, number][], n: number): [number, number][] {
  if (p.length < 3) {
    const out: [number, number][] = [];
    for (let i = 0; i < p.length - 1; i++) for (let j = 0; j < n; j++) out.push([p[i][0] + ((p[i + 1][0] - p[i][0]) * j) / n, p[i][1] + ((p[i + 1][1] - p[i][1]) * j) / n]);
    out.push(p[p.length - 1]);
    return out;
  }
  const out: [number, number][] = [];
  const P_ = (i: number) => p[Math.max(0, Math.min(p.length - 1, i))];
  for (let i = 0; i < p.length - 1; i++) {
    const p0 = P_(i - 1), p1 = P_(i), p2 = P_(i + 1), p3 = P_(i + 2);
    for (let j = 0; j < n; j++) {
      const t = j / n, t2 = t * t, t3 = t2 * t;
      const f = (a: number, b: number, c: number, d: number) => 0.5 * (2 * b + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2 + (-a + 3 * b - 3 * c + d) * t3);
      out.push([f(p0[0], p1[0], p2[0], p3[0]), f(p0[1], p1[1], p2[1], p3[1])]);
    }
  }
  out.push(p[p.length - 1]);
  return out;
}

/** Unit normal of a uv polyline at vertex i (left of the direction of travel). */
function uvNormal(p: [number, number][], i: number): [number, number] {
  const a = p[Math.max(0, i - 1)], b = p[Math.min(p.length - 1, i + 1)];
  const du = b[0] - a[0], dw = b[1] - a[1], l = Math.hypot(du, dw) || 1;
  return [-dw / l, du / l];
}

/** A retinal artery or vein: smooth centre line (fundus degrees, left eye) and radius (mm) per point. */
export interface RetinalLine { kind: 'artery' | 'vein'; uv: [number, number][]; r: number[] }

/** Centre lines of the retinal arteries, then of the veins (also drawn by render/fundus.ts). */
export function retinalLines(): RetinalLine[] {
  const defs = withTwigs(VESSELS);
  const out: RetinalLine[] = [];
  for (const [kind, rs, sign] of [['artery', 0.78, -1], ['vein', 1, 1]] as const) {
    // offset centrelines (uv) per branch; a child starts on its parent's offset line
    const lines: [number, number][][] = [];
    defs.forEach((v, i) => {
      // artery and vein ≈ 1 vessel width apart (closer, the coarse cells of a fundus view merged them)
      const half = (0.5 * 2.2 * (0.78 + 1) * v.r[0]) / DEG;
      const line = v.pts.map(([u, w], j): [number, number] => {
        if (j === 0) return v.parent === undefined ? [u, w] : lines[v.parent][v.at!];
        const n = uvNormal(v.pts, j);
        return [u + sign * half * n[0], w + sign * half * n[1]];
      });
      lines[i] = line;
      const uv = densify(line, 4);
      const n = uv.length;
      out.push({ kind, uv, r: uv.map((_, j) => rs * (v.r[0] + ((v.r[1] - v.r[0]) * j) / Math.max(1, n - 1))) });
    });
  }
  return out;
}

/**
 * Retinal vessels (solids, subtracted from the lumen): rounded tubes lying on the retina and
 * protruding half their radius into the eye (≈ 30–50 µm for the main branches; low, broad ridges
 * mesh smoothly at the coarse cells of a fundus view), artery and vein side by side
 * (the vein wider and darker). From the floor of the optic-disc cup the trunks climb its wall. In the
 * cavity the HUD keeps the chamber's name (runtime.region evaluates the lumen with keepInside).
 */
export function retinalVessels(): SdfNode {
  return S.union(...retinalLines().map((v) => {
    const pts = v.uv.map(([u, w], j): V3 => {
      const d = fundusDir(u, w);
      return onGlobe(d, G.Ri + cupDepth(d) + 0.5 * v.r[j]);
    });
    return S.tube(pts, v.r.map(mm), { t: v.kind === 'artery' ? 'eye_retinal_artery' : 'eye_retinal_vein', l: 'eye_retinal_vessels' });
  }));
}

// ─────────────────────────── chambers (lumen) ───────────────────────────
/** Everything solid that hangs inside the eye (subtracted from the lumen). */
export function innerSolids(): SdfNode {
  return S.union(iris(), ciliaryBody(), retinalVessels());
}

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
  // Each is deeper than the vitreous within ≈ 0.35 mm of the wall (HUD shows "Сетчатка" there, also
  // at the «Сетчатка вблизи» point 0.28 mm off the macula).
  const cap = (h: number) => S.subtract(S.sphere(E, mm(G.Ri + h)), S.sphere(E, mm(G.Ri - 0.7)));
  const retina = S.tag(S.inter(cap(0.003), below(G.oraZ)), 'eye_fundus', 'eye_retina');
  const parsPlana = S.tag(S.inter(cap(0.003), above(G.oraZ), below(8.45)), 'eye_ciliary', 'eye_ciliary');
  // macula lutea (Ø ≈ 4.4 mm): tissue region — a 6 µm cap inside a cone round the fovea direction,
  // label-only (tissue): it names the surface without touching the meshed geometry (the 3 µm step at
  // its edge tilted the normals into a light ring round the macula)
  const fd = FOVEA_DIR;
  const macula = S.labelOnly(S.tag(S.inter(
    cap(0.006),
    S.plane([-fd[0], -fd[1], -fd[2]], -(E[0] * fd[0] + E[1] * fd[1] + E[2] * fd[2]) - mm(G.Ri - 0.22)),
  ), 'eye_macula', 'eye_macula'), { tissue: true });
  // fovea centralis in its centre: a smooth shallow pit; its tissue (a hair darker, only cones at
  // the micro level) is a label-only copy of the pit inflated by 2 µm, clipped to the pit's radius
  // (the rounded rim stays macula). The copy follows the pit floor: the micro level (surface.ts
  // probe: materialTree keeps tissue copies) places the cones on it — a cap of the globe sphere lay
  // 0.12–0.18 mm behind the meshed floor and hid them inside the wall. The floor is ≥ 64 µm deep
  // inside the clip, so the copy wins over the 6 µm macula cap there.
  const fovea = S.tag(pit(fd, FOVEA, 1.6), 'eye_macula', 'eye_macula');
  const foveaTissue = S.labelOnly(S.tag(
    S.inter(S.offset(pit(fd, FOVEA, 1.6), mm(0.002)), S.cylinder(onGlobe(fd, G.Ri - 0.5), onGlobe(fd, G.Ri + 0.5), mm(FOVEA.r))),
    'eye_fovea', 'eye_macula'), { tissue: true });
  // optic disc, level with the retina: pinkish-orange neuroretinal rim (label-only 8 µm cap inside
  // the vertical oval) round a small pale central cup, from which the vessels emerge
  const rim = S.labelOnly(S.tag(S.inter(cap(0.008), ellip(onGlobe(DISC_DIR, G.Ri), [mm(DISC.rx), mm(DISC.ry), mm(0.6)], { m: frameZY(DISC_DIR, [0, 1, 0]) })),
    'eye_disc_rim', 'eye_optic_disc'), { tissue: true });
  const cup = S.tag(pit(DISC_DIR, CUP, 0.75), 'optic_disc', 'eye_optic_disc');

  const front = S.smooth(mm(1.0), ac, pupil);
  const back = S.smooth(mm(1.5), pupil, lensRegion, pc, vitreous);
  // wall details join with a plain union (a smooth union of lumens would carve grooves round rims)
  const all = S.union(front, back, retina, parsPlana, macula, fovea, foveaTissue, rim, cup);
  return S.subtract(all, innerSolids());
}

/** Unit helpers re-exported for orbit.ts. */
export { add, sub, mul, norm, cross, frameZY };
