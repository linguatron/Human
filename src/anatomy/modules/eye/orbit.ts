/**
 * Orbital contents of the LEFT eye: the six extraocular muscles (4 recti + 2 obliques, with the
 * trochlea), the orbital part of the optic nerve (globe → orbit apex, where the nervous module's
 * optic nerve continues to the chiasm) and the lacrimal gland.
 *
 * A muscle is a flat band: where it wraps the globe (arc of contact) it is an exact spherical-shell
 * band (shell ∩ slab ∩ wedge, smooth and concentric with the sclera); from the tangent point it runs
 * straight to its origin as a chain of rounded boxes (stadium cross-section) with a fusiform profile.
 * Paths are computed in the eye-local millimetre frame (see geom.ts), whose axes are parallel to the
 * world axes.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { frame } from '../../../sdf/math';
import { G, P, E, mm, ORBIT_APEX, toLocal, globeDir, ellip, add, sub, mul, norm, cross, dot, len } from './geom';
import { DISC_DIR } from './globe';

const R = G.R;
const GAP = 0.05; // muscle rests 0.05 mm off the sclera

// ─────────────────────────── orbit frame ───────────────────────────
/** Orbit apex in eye-local mm and the unit axis from the apex towards the globe centre. */
const APEX = toLocal(ORBIT_APEX);
const AX = norm(mul(APEX, -1));
/** Perpendicular "up" and "lateral" directions at the apex (eye-local). */
const UPP = norm(sub([0, 1, 0], mul(AX, AX[1])));
const LATP = norm(cross(UPP, AX));
/** Common tendinous ring (annulus of Zinn) centre, 4 mm in front of the apex. */
const ZINN = add(APEX, mul(AX, 4));
const ring = (up: number, lat: number, fwd = 0): V3 => add(add(add(ZINN, mul(UPP, up)), mul(LATP, lat)), mul(AX, fwd));

const toW = (p: V3): V3 => P(p[0], p[1], p[2]);
const neg = (v: V3): V3 => [-v[0], -v[1], -v[2]];

// ─────────────────────────── band pieces ───────────────────────────
/**
 * Band hugging the globe along the great circle d(t) = a·cos t + b·sin t, t ∈ [t0, t1] (radians),
 * half-width w and half-thickness h (mm). Exact pieces: spherical shell ∩ slab ∩ wedge.
 */
function shellBand(a: V3, b: V3, t0: number, t1: number, w: number, h: number, t: string, l: string): SdfNode {
  const nP = norm(cross(a, b));
  const td = (u: number): V3 => add(mul(a, -Math.sin(u)), mul(b, Math.cos(u)));
  const td0 = td(t0), td1 = td(t1);
  const k = mm(Math.min(h * 0.9, 0.4));
  return S.tag(S.smoothInter(k,
    S.shell(S.sphere(E, mm(R + GAP + h)), mm(h)),
    S.plane(nP, dot(E, nP) + mm(w)),
    S.plane(neg(nP), -dot(E, nP) + mm(w)),
    S.plane(neg(td0), -dot(E, td0)),
    S.plane(td1, dot(E, td1)),
  ), t, l);
}

/** Outward direction for a straight segment: radial from the apex→centre line. */
function outward(p: V3): V3 {
  const rel = sub(p, APEX);
  const radial = sub(rel, mul(AX, dot(rel, AX)));
  return len(radial) > 1e-6 ? norm(radial) : norm(p);
}

/**
 * Straight flat band from p0 to p1 (eye-local mm): a tapered round cone (half-width w0 → w1)
 * flattened by a slab of half-thickness h around its axis, plus an optional fusiform bulge (the
 * thickest part of the belly) — all exact, smooth primitives. Tissue/label applied by the caller.
 */
function flatBand(p0: V3, p1: V3, w0: number, w1: number, h: number, bulge?: { at: number; h: number; w: number }, normal?: V3): SdfNode {
  const ez = norm(sub(p1, p0));
  const mid = mul(add(p0, p1), 0.5);
  const nn = normal ?? outward(mid);
  const ny = norm(sub(nn, mul(ez, dot(nn, ez))));
  const c = toW(mid);
  const slab = S.inter(S.plane(ny, dot(c, ny) + mm(h)), S.plane(neg(ny), -dot(c, ny) + mm(h)));
  const body = S.smoothInter(mm(Math.min(h * 0.9, 0.5)), S.cone(toW(p0), toW(p1), mm(w0), mm(w1)), slab);
  if (!bulge) return body;
  const L = len(sub(p1, p0));
  const bc = add(p0, mul(sub(p1, p0), bulge.at));
  const ex = cross(ny, ez);
  const fus = ellip(toW(bc), [mm(bulge.w), mm(bulge.h), mm(L * 0.36)], { m: frame(ex, ny, ez) });
  return S.smooth(mm(0.8), body, fus);
}

interface MuscleSpec {
  label: string;
  /** insertion direction (unit, eye-local) */
  ins: V3;
  /** origin (eye-local mm) — or the pulley for the reflected superior oblique tendon */
  origin: V3;
  /** tendon length from the insertion (mm) */
  tendon: number;
  wIns: number; hT: number;
  wBelly: number; hArc: number; hBelly: number;
  wOrigin: number; hOrigin: number;
  /** the whole band is tendon (reflected superior oblique tendon) */
  allTendon?: boolean;
}

/** Muscle that wraps the globe from its insertion and then runs straight to its origin. */
function muscle(sp: MuscleSpec): SdfNode {
  const a = sp.ins;
  const o = sp.origin;
  const b = norm(sub(o, mul(a, dot(o, a))));
  const rho = R + GAP + sp.hArc;
  const angTo = Math.acos(Math.max(-1, Math.min(1, dot(a, o) / len(o))));
  const tT = Math.max(0, angTo - Math.acos(Math.min(1, rho / len(o))));
  const tJ = sp.tendon / (R + sp.hT); // musculotendinous junction (angle)
  const parts: SdfNode[] = [];
  const lab = sp.label;
  if (sp.allTendon) {
    // fan-shaped tendon: wide at the insertion, narrowing towards the pulley
    parts.push(shellBand(a, b, 0, tT * 0.55, sp.wIns, sp.hT, 'tendon', lab));
    parts.push(shellBand(a, b, tT * 0.45, tT + 0.04, (sp.wIns + sp.wOrigin) / 2, sp.hT, 'tendon', lab));
  } else {
    parts.push(shellBand(a, b, 0, Math.min(tJ + 0.06, tT + 0.04), sp.wIns, sp.hT, 'tendon', lab));
    if (tT > tJ) parts.push(shellBand(a, b, tJ, tT + 0.03, sp.wBelly, sp.hArc, 'muscle', lab));
  }
  // straight part from the tangent point to the origin
  const dT = add(mul(a, Math.cos(tT)), mul(b, Math.sin(tT)));
  const p0 = mul(dT, rho);
  const L = len(sub(o, p0));
  if (sp.allTendon) {
    parts.push(S.tag(flatBand(p0, o, (sp.wIns + sp.wOrigin) / 2, sp.wOrigin, sp.hT, undefined, dT), 'tendon', lab));
  } else {
    const tendonLeft = Math.max(0, sp.tendon - tT * rho);
    const w0 = tT > tJ ? sp.wBelly : sp.wIns;
    let q0 = p0;
    if (tendonLeft > 0.3) {
      // the tendon of insertion continues past the tangent point
      q0 = add(p0, mul(norm(sub(o, p0)), Math.min(tendonLeft, L * 0.4)));
      parts.push(S.tag(flatBand(p0, q0, w0, w0 * 0.97, sp.hT, undefined, dT), 'tendon', lab));
    }
    const Lm = len(sub(o, q0));
    const qT = add(o, mul(norm(sub(q0, o)), Math.min(3.0, Lm * 0.18))); // start of the tendon of origin
    parts.push(S.tag(flatBand(q0, qT, sp.wBelly, sp.wOrigin, Math.max(sp.hOrigin, tT > tJ ? sp.hArc : sp.hT),
      { at: 0.35, h: sp.hBelly, w: sp.wBelly * 0.85 }, norm(add(dT, outward(qT)))), 'muscle', lab));
    parts.push(S.tag(S.cone(toW(qT), toW(o), mm(Math.min(sp.wOrigin, 0.9)), mm(0.55)), 'tendon', lab));
  }
  return S.smooth(mm(0.35), ...parts);
}

// ─────────────────────────── the six muscles ───────────────────────────
/** Trochlea (fibrocartilaginous pulley) for the superior oblique tendon, eye-local mm. */
const TROCHLEA: V3 = [-10.6, 9.4, 8.2];

function superiorOblique(): SdfNode {
  const origin = ring(2.6, -2.6, -0.8);
  // belly along the superomedial orbital wall, then a round tendon to the trochlea
  const via: V3 = [-12.6, 7.6, -7.0];
  const bellyEnd: V3 = [-11.6, 9.1, 1.5];
  const belly = S.smooth(mm(0.6),
    S.tag(S.cone(toW(origin), toW(add(origin, mul(norm(sub(via, origin)), 2.5))), mm(0.6), mm(0.75)), 'tendon', 'eye_oblique_superior'),
    S.tag(flatBand(origin, via, 0.9, 1.9, 0.75, { at: 0.75, h: 0.95, w: 1.7 }), 'muscle', 'eye_oblique_superior'),
    S.tag(flatBand(via, bellyEnd, 1.9, 0.8, 0.7), 'muscle', 'eye_oblique_superior'),
    S.tube([toW(bellyEnd), toW(TROCHLEA)], [mm(0.55), mm(0.42)], { t: 'tendon', l: 'eye_oblique_superior' }),
  );
  // reflected tendon: trochlea → over the globe (under the superior rectus) → posterosuperior-lateral insertion
  const refl = muscle({
    label: 'eye_oblique_superior', ins: globeDir(108, 42), origin: TROCHLEA, tendon: 99,
    wIns: 4.0, hT: 0.3, wBelly: 0, hArc: 0.3, hBelly: 0, wOrigin: 0.7, hOrigin: 0.4, allTendon: true,
  });
  // trochlea: small ring around the tendon, axis along the tendon's course through the pulley
  const tIn = norm(sub(bellyEnd, TROCHLEA));
  const insDir = globeDir(108, 42);
  const tOut = norm(sub(mul(insDir, R), TROCHLEA));
  const troch = S.tag(S.torus(toW(TROCHLEA), mm(0.95), mm(0.42), { axis: norm(sub(tOut, tIn)) }), 'cartilage', 'eye_trochlea');
  return S.union(belly, refl, troch);
}

function inferiorOblique(): SdfNode {
  // origin: orbital floor, anteromedial (lateral to the nasolacrimal canal)
  return muscle({
    label: 'eye_oblique_inferior', ins: globeDir(116, 118), origin: [-9.6, -11.6, 7.3], tendon: 2.0,
    wIns: 4.2, hT: 0.35, wBelly: 3.3, hArc: 0.75, hBelly: 0.9, wOrigin: 1.6, hOrigin: 0.55,
  });
}

export function extraocularMuscles(): SdfNode {
  const rect = (label: string, theta: number, phi: number, origin: V3, tendon: number, wIns: number, wBelly: number, hBelly: number) =>
    muscle({ label, ins: globeDir(theta, phi), origin, tendon, wIns, hT: 0.3, wBelly, hArc: hBelly * 0.75, hBelly, wOrigin: 1.3, hOrigin: 0.55 });
  const recti = S.union(
    // insertions follow the spiral of Tillaux: medial 5.5, inferior 6.5, lateral 6.9, superior 7.7 mm from the limbus
    rect('eye_rectus_superior', 66, -8, ring(3.3, 0.6), 5.8, 5.3, 4.3, 1.15),
    rect('eye_rectus_inferior', 60.5, 188, ring(-3.3, -0.3), 5.5, 4.9, 4.1, 1.15),
    rect('eye_rectus_lateral', 62.5, 90, ring(0.2, 3.4), 8.8, 4.6, 4.2, 1.1),
    rect('eye_rectus_medial', 56, 270, ring(-0.2, -3.3), 3.7, 5.4, 4.6, 1.25),
  );
  // In front of the palpebral fissure's base (2 mm before the equator) the recti lie flush on the
  // globe under the conjunctiva: there each band is pressed into the sclera (inflated 0.1 mm, so it
  // merges with it) and clipped 0.03 mm above it — the insertions show only as a faint glossy patch,
  // not as white straps standing off the eyeball in the palpebral fissure (nor can the short medial
  // rectus bulge its red belly into the corner of the eye).
  const front = S.plane([0, 0, -1], -(E[2] + mm(2.0)));
  return S.union(
    S.inter(recti, S.plane([0, 0, 1], E[2] + mm(2.0))),
    S.tag(S.inter(S.offset(recti, mm(0.1)), S.sphere(E, mm(R + 0.03)), front), 'tendon'),
    superiorOblique(),
    inferiorOblique(),
  );
}

// ─────────────────────────── optic nerve ───────────────────────────
/** Orbital part of the optic nerve (with its dural sheath), from the back of the globe to the apex. */
export function opticNerve(): SdfNode {
  const d = DISC_DIR;
  const p0: V3 = mul(d, G.Ri + 0.3);
  const p1: V3 = mul(d, R + 2.2);
  const toA = sub(APEX, p1);
  // gentle S-shaped slack (the nerve is longer than the distance it spans, so the eye can rotate)
  const p2 = add(add(p1, mul(toA, 0.35)), [0.7, -0.6, 0]);
  const p3 = add(add(p1, mul(toA, 0.72)), [0.2, 0.35, 0]);
  const p5 = add(APEX, mul(AX, -1.8)); // 1.8 mm into the optic canal (overlaps the nervous module)
  const pts = [p0, p1, p2, p3, APEX, p5].map(toW);
  // the nerve's rounded end stops 0.3 mm behind the retina (behind the floor of the optic-disc cup):
  // reaching the lumen it coincided with the disc lining and showed through it (z-fighting)
  return S.subtract(
    S.tube(pts, [mm(1.45), mm(1.75), mm(2.0), mm(2.0), mm(1.9), mm(1.85)], { t: 'nerve', l: 'eye_optic_nerve', smooth: 4 }),
    S.sphere(E, mm(G.Ri + 0.3)),
  );
}

// ─────────────────────────── lacrimal gland ───────────────────────────
/** Lacrimal gland: almond-shaped, in the lacrimal fossa of the superolateral orbit, clear of the globe. */
export function lacrimalGland(): SdfNode {
  const dir = norm([0.64, 0.66, 0.40]);
  const c = mul(dir, R + 3.1);
  const ey = dir;
  const ez = norm(cross([0, 0, 1], dir)); // long axis follows the orbital rim (lateral-down → medial-up)
  const ex = cross(ey, ez);
  const m = frame(ex, ey, ez);
  return S.tag(S.smooth(mm(1.0),
    ellip(toW(c), [mm(3.0), mm(1.3), mm(5.2)], { m }),
    // smaller palpebral lobe, further forward and lower, towards the upper eyelid (≥ 2.5 mm under the lid skin)
    ellip(P(c[0] + 0.8, c[1] - 1.3, c[2] + 1.8), [mm(1.6), mm(0.8), mm(2.3)], { m }),
  ), 'eye_lacrimal', 'eye_lacrimal_gland');
}

/** Exported for POIs/paths/checks. */
export const ORBIT = { APEX, AX, ZINN, TROCHLEA };
