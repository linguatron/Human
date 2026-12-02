/**
 * Inner ear of the LEFT side: bony labyrinth as a lumen (vestibule, three semicircular canals with
 * ampullae, cochlea with a hint of the spiral lamina / basilar membrane, oval- and round-window
 * channels) and the vestibulocochlear + facial nerves (solids).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, norm, cross, dot, frame } from '../../../sdf/math';
import { COCH, VEST, OVAL, RW, SCC, SCC_DEF, IAM, OSS, mm, rel, lerp3, ellip } from './geom';
import type { CanalDef } from './geom';

const LINING = 'cochlea_lining';

// ─────────────────────────── cochlea ───────────────────────────
/** Samples of the cochlear spiral (f ∈ [0,1]) — also used for paths. */
export function cochleaSamples(perTurn = 22): { f: number; p: V3; r: number }[] {
  const n = Math.round(COCH.turns * perTurn);
  const out: { f: number; p: V3; r: number }[] = [];
  for (let i = 0; i <= n; i++) {
    const f = i / n;
    out.push({ f, p: COCH.at(f), r: COCH.rAt(f) });
  }
  return out;
}

/** Hook (basal end) lead-in: from the vestibule to the start of the spiral, passing the round window. */
export const HOOK = (() => {
  const start = COCH.at(0);
  const t0 = COCH.tangent(0);
  const back = mul(t0, -1);
  // round-window membrane centre: beside the basal end, towards the tympanic cavity
  const rwMem = add(add(start, mul(back, mm(0.6))), mul(RW.dir, mm(1.0) + mm(0.75)));
  // lead-in towards the vestibule (scala vestibuli ↔ vestibule)
  const vEntry = add(VEST.c, mul(norm(sub(start, VEST.c)), mm(1.2)));
  const p1 = add(start, mul(back, mm(1.6)));
  const p2 = lerp3(p1, vEntry, 0.55);
  return { start, rwMem, vEntry, p1, p2, back };
})();

function cochleaLumen(): SdfNode {
  const samp = cochleaSamples();
  const lead: V3[] = [HOOK.vEntry, HOOK.p2, HOOK.p1];
  const pts = [...lead, ...samp.map((s) => s.p)];
  const r = [mm(1.05), mm(1.0), COCH.r0, ...samp.map((s) => s.r)];
  return S.tube(pts, r, { t: LINING, l: 'ear_cochlea', smooth: 2 });
}

/**
 * Osseous spiral lamina + basilar membrane hint: a thin shelf projecting from the modiolus side of
 * the canal, perpendicular to the cochlear axis. It is SUBTRACTED from the lumen, so it becomes a
 * solid shelf (the lumen carves every solid it overlaps).
 */
function spiralShelf(): SdfNode {
  const parts: SdfNode[] = [];
  const N = Math.round(COCH.turns * 16);
  for (let i = 0; i < N; i++) {
    const f0 = (i + 0.08) / N, f1 = (i + 0.92) / N, fm = (f0 + f1) / 2;
    if (fm > 0.84) break;
    const r = COCH.rAt(fm);
    // full width over the basal turn, fading towards the helicotrema
    const fade = (fm < 0.06 ? Math.max(0, (fm - 0.025) / 0.035) : 1) * (fm < 0.36 ? 1 : Math.max(0, 1 - (fm - 0.36) / 0.5));
    const w = 0.47 * r * fade;
    if (w < mm(0.12)) continue;
    const a = COCH.at(f0), b = COCH.at(f1), m = COCH.at(fm);
    const rad = COCH.radial(fm);
    const tng = norm(sub(b, a));
    const ax = norm(cross(tng, rad));
    const radO = cross(ax, tng); // radial, orthogonal to the tangent
    const c = add(m, mul(radO, -(r - w / 2) + mm(0.05)));
    const half = (Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / 2) * 1.08;
    parts.push(S.box(c, [half, w / 2, mm(0.11)], { t: LINING, l: 'ear_cochlea', m: frame(tng, radO, ax), round: mm(0.05) }));
  }
  return S.union(...parts);
}

// ─────────────────────────── semicircular canals ───────────────────────────
/**
 * One canal: arc of a circle (centre, plane normal n, apex direction e1, radius R) leaving a gap of
 * 2·gap radians towards the vestibule, plus limbs to the two vestibular openings. The ampulla
 * (dilation) is at the `entryAmp` end.
 */
function canal(def: CanalDef, n: V3, apexHint: V3): { pts: V3[]; r: number[] } {
  const V = VEST.c;
  const W = (v: V3): V3 => add(V, mul(v, 0.001));
  const e1 = norm(sub(apexHint, mul(n, dot(apexHint, n))));
  const e2 = cross(n, e1);
  const C = W(def.center), R = def.R * 0.001, N = 14;
  const arc: V3[] = [];
  for (let i = 0; i <= N; i++) {
    const phi = (Math.PI - def.gap) - (2 * (Math.PI - def.gap) * i) / N;
    arc.push(add(C, add(mul(e1, R * Math.cos(phi)), mul(e2, R * Math.sin(phi)))));
  }
  const A = W(def.entryAmp), B = W(def.entryEnd);
  const d = (a: V3, b: V3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  if (d(arc[N], A) < d(arc[0], A)) arc.reverse();
  // ampulla: dilation on the limb next to the vestibule (not on the arc itself)
  const amp = lerp3(A, arc[0], 0.5);
  const pts = [A, amp, ...arc, B];
  const r = pts.map(() => SCC.r);
  r[0] = mm(0.8); r[1] = SCC.rAmp; r[2] = mm(0.68);
  return { pts, r };
}

/** Semicircular canal centrelines in world space (left ear) + radii (ampulla at the first points). */
export function semicircularGeometry() {
  const D = SCC_DEF;
  const a = canal(D.A, D.nA, D.eA);
  const pc = canal(D.P, D.nP, norm([1, 0, -1]));
  const l = canal(D.L, D.nL, norm(D.L.apex ?? [0.75, 0, -0.66]));
  const crusTube = { pts: [add(VEST.c, mul(D.CC, 0.001)), add(VEST.c, mul([-0.5, 1.2, -1.6], 0.001))], r: [mm(0.72), mm(0.8)] };
  return { a, p: pc, l, crusTube };
}

function semicircularLumen(): SdfNode {
  const g = semicircularGeometry();
  const mk = (c: { pts: V3[]; r: number[] }, smooth: number) => S.tube(c.pts, c.r, { t: LINING, l: 'ear_semicircular', smooth });
  return S.union(mk(g.a, 3), mk(g.p, 3), mk(g.l, 3), mk(g.crusTube, 0));
}

// ─────────────────────────── windows ───────────────────────────
/** Oval window: stadium-shaped channel (inner side) from the vestibule to just past the footplate. */
export function ovalWindowChannel(side: 'inner' | 'middle'): SdfNode {
  const c = OVAL.c;
  // x-extent of each half (inner: vestibule → footplate + 0.25 mm; middle: footplate − 0.25 mm → cavity)
  const x0 = side === 'inner' ? VEST.c[0] + mm(0.6) : c[0] - mm(0.25);
  const x1 = side === 'inner' ? c[0] + mm(0.25) : c[0] + mm(1.6);
  const h: V3 = [(x1 - x0) / 2, OVAL.r, OVAL.halfLen + OVAL.r];
  return S.box([(x0 + x1) / 2, c[1], c[2]], h, { t: side === 'inner' ? LINING : 'middle_ear_mucosa', l: 'ear_oval_window', round: OVAL.r * 0.95 });
}

/** Round window channel (inner side): from the basal end of the cochlea to just past the membrane. */
export function roundWindowChannel(side: 'inner' | 'middle', eps = mm(0.15)): SdfNode {
  const m = HOOK.rwMem;
  if (side === 'inner') {
    const a = add(HOOK.start, mul(HOOK.back, mm(0.6)));
    return S.capsule(a, add(m, mul(RW.dir, eps)), mm(0.75), { t: LINING, l: 'ear_cochlea' });
  }
  return S.cone(add(m, mul(RW.dir, -eps)), add(m, mul(RW.dir, mm(2.4))), mm(0.8), mm(1.3), { t: 'middle_ear_mucosa', l: 'ear_round_window' });
}

/** Round window membrane (glass). */
export function roundWindowMembrane(): SdfNode {
  const n = RW.dir;
  return ellip(HOOK.rwMem, [mm(1.05), mm(1.05), mm(0.13)], { t: 'membrane', l: 'ear_round_window', m: frameZ(n) });
}

function frameZ(z: V3) {
  const ez = norm(z);
  const hint: V3 = Math.abs(ez[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const ey = norm(sub(hint, mul(ez, dot(hint, ez))));
  return frame(cross(ey, ez), ey, ez);
}

// ─────────────────────────── assembly ───────────────────────────
let cached: { lumen: SdfNode; outer: SdfNode } | null = null;

/** Bony labyrinth lumen (left) and its outer envelope (for carving the tympanic cavity). */
export function labyrinth(): { lumen: SdfNode; outer: SdfNode } {
  if (cached) return cached;
  const vest = ellip(VEST.c, VEST.r, { t: LINING, l: 'ear_vestibule' });
  const body = S.smooth(mm(0.5), vest, cochleaLumen(), semicircularLumen());
  const lumen = S.union(
    // the lamina protrudes into the canal, so as a subtracted solid it would own the HUD region label
    // in most of the canal: label it as the cochlea (its lining tissue still carries the hair cells)
    S.subtract(body, S.tag(spiralShelf(), undefined, 'ear_cochlea')),
    ovalWindowChannel('inner'),
    roundWindowChannel('inner'),
  );
  // envelope of the bony labyrinth (lumen + its 1 mm wall + margin) WITHOUT the window channels
  const outer = S.tag(S.offset(S.smooth(mm(0.5), vest, cochleaLumen(), semicircularLumen()), mm(1.15)), 'bone', 'ear_promontory');
  cached = { lumen, outer };
  return cached;
}

// ─────────────────────────── nerves ───────────────────────────
/** Facial nerve course (left): IAM → labyrinthine segment → geniculate ganglion → tympanic → mastoid. */
export const FACIAL = (() => {
  const O = OVAL.c;
  // tympanic segment: above the oval window, sloping down backwards under the lateral canal
  const gg = rel(O, -0.6, 1.2, 4.6);
  const tymp: V3[] = [gg, rel(O, 1.3, 1.0, 2.4), rel(O, 1.1, 1.35, 0.0), rel(O, 1.05, 1.0, -2.0), rel(O, 1.4, -0.3, -3.5)];
  const mastoid: V3[] = [rel(O, 1.8, -2.6, -4.3), rel(O, 2.3, -7.0, -4.7), rel(O, 3.0, -13.0, -4.4), rel(O, 3.8, -19.0, -3.8), rel(O, 5.9, -22.5, -0.8)];
  const lab: V3[] = [IAM.porus, lerp3(IAM.porus, IAM.fundus, 0.6), rel(IAM.fundus, 0.8, 1.2, 0.4), rel(gg, -2.6, 0.2, -0.6), gg];
  return { gg, tymp, mastoid, lab, r: mm(0.45) };
})();

export function nerves(): SdfNode {
  // vestibulocochlear nerve: cochlear root from the modiolus base, vestibular root from the vestibule
  const modBase = add(COCH.base, mul(COCH.axis, mm(-0.4)));
  const cochlear = S.tube([modBase, lerp3(modBase, IAM.fundus, 0.5), IAM.fundus], [mm(0.75), mm(0.8), mm(0.85)], { t: 'nerve', l: 'ear_vestibulocochlear_nerve' });
  const vEnd = add(VEST.c, [mm(-2.3), mm(0.0), mm(0.4)]);
  const vestibular = S.tube([vEnd, lerp3(vEnd, IAM.fundus, 0.5), IAM.fundus], [mm(0.6), mm(0.7), mm(0.8)], { t: 'nerve', l: 'ear_vestibulocochlear_nerve' });
  const trunk = S.tube([IAM.fundus, IAM.porus, IAM.end], [mm(1.05), mm(1.15), mm(1.2)], { t: 'nerve', l: 'ear_vestibulocochlear_nerve', smooth: 3 });
  const facial = S.union(
    S.tube([IAM.end, ...FACIAL.lab], [mm(0.75), mm(0.7), mm(0.6), mm(0.5), mm(0.45), mm(0.45)].slice(0, FACIAL.lab.length + 1), { t: 'nerve', l: 'ear_facial_nerve', smooth: 3 }),
    S.sphere(FACIAL.gg, mm(0.75), { t: 'nerve', l: 'ear_facial_nerve' }),
    S.tube([...FACIAL.tymp, ...FACIAL.mastoid], FACIAL.tymp.concat(FACIAL.mastoid).map(() => FACIAL.r), { t: 'nerve', l: 'ear_facial_nerve', smooth: 3 }),
  );
  return S.union(cochlear, vestibular, trunk, facial);
}

/** Bony canal of the facial nerve (tympanic + start of mastoid segment), carved out of the tympanic cavity. */
export function facialCanal(): SdfNode {
  const pts = [...FACIAL.tymp, FACIAL.mastoid[0], FACIAL.mastoid[1]];
  return S.tube(pts, pts.map(() => FACIAL.r + mm(0.5)), { t: 'bone', l: 'ear_facial_nerve', smooth: 3 });
}

/** Stapes footplate position helper for others. */
export const FOOTPLATE = OSS.footplate;
