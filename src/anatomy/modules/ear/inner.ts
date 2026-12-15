/**
 * Inner ear of the LEFT side: bony labyrinth as a lumen (vestibule, three semicircular canals with
 * ampullae, cochlea divided by the osseous spiral lamina and the cochlear duct — basilar and
 * vestibular membranes, organ of Corti —, oval- and round-window channels) and the
 * vestibulocochlear + facial nerves (solids).
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, norm, cross, dot, frame, catmullRom, catmullRomRadii } from '../../../sdf/math';
import { COCH, VEST, OVAL, RW, SCC, SCC_DEF, IAM, CPA, OSS, mm, rel, lerp3, ellip } from './geom';
import type { CanalDef } from './geom';

const LINING = 'cochlea_lining';
/** Tissue of the cochlear canal and the lamina (perilymphatic scalae: no hair cells there; module tissue, ear.ts). */
export const COCH_WALL = 'cochlea_wall';
/** Organ of Corti, the only place in the cochlea with hair cells (module tissue, ear.ts). */
export const CORTI = 'organ_corti';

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

/**
 * Hook (basal end) lead-in: from the vestibule to the start of the spiral, passing the round window.
 * Behind the start the canal bends towards the vestibule along a circular arc of radius 1.3 mm (more
 * than the canal radius: a tighter bend folds the tube over itself on its inner side, a crease that
 * meshes as a zig-zag crack), up to where the arc's tangent points at the vestibule entry.
 */
export const HOOK = (() => {
  const start = COCH.at(0);
  const t0 = COCH.tangent(0);
  const back = mul(t0, -1);
  // round-window membrane centre: beside the basal end, towards the tympanic cavity
  const rwMem = add(add(start, mul(back, mm(0.6))), mul(RW.dir, mm(1.0) + mm(0.75)));
  // lead-in towards the vestibule (scala vestibuli ↔ vestibule). It bends away in the plane of the
  // basal end, medial to the round window, and rises to the vestibule only beyond the niche: passing
  // next to the window it left only a sliver of bone around the membrane's rim (a ragged dark line).
  const vEntry = add(add(VEST.c, mul(norm(sub(start, VEST.c)), mm(1.2))), mul(RW.dir, mm(-0.9)));
  const toV = sub(vEntry, start);
  const side = norm(sub(toV, add(mul(t0, dot(toV, t0)), mul(RW.dir, dot(toV, RW.dir)))));
  const R = mm(1.3);
  const arcAt = (ph: number): V3 => add(start, add(mul(side, R * (1 - Math.cos(ph))), mul(back, R * Math.sin(ph))));
  let phE = Math.PI / 2, best = -2;
  for (let ph = 0.3; ph <= 2.4; ph += 0.01) {
    const tau = add(mul(side, Math.sin(ph)), mul(back, Math.cos(ph)));
    const c = dot(tau, norm(sub(vEntry, arcAt(ph))));
    if (c > best) { best = c; phE = ph; }
  }
  /** lead-in points from the vestibule entry to just behind the start (excluded) */
  const lead: V3[] = [vEntry, ...[6, 5, 4, 3, 2, 1].map((k) => arcAt((phE * k) / 6))];
  return { start, rwMem, vEntry, back, lead };
})();

function cochleaLumen(): SdfNode {
  const samp = cochleaSamples();
  const pts = [...HOOK.lead, ...samp.map((s) => s.p)];
  const r = [mm(1.05), ...HOOK.lead.slice(1).map(() => COCH.r0), ...samp.map((s) => s.r)];
  return S.tube(pts, r, { t: COCH_WALL, l: 'ear_cochlea', smooth: 2 });
}

// ─────────────────────────── cochlear partition ───────────────────────────
/**
 * The canal is divided along f ∈ [PART.f0, PART.f1] by the osseous spiral lamina (solid shelf from
 * the modiolar wall) and the cochlear duct: basilar membrane from the lamina's free edge to the outer
 * wall, vestibular (Reissner's) membrane from the top of the lamina obliquely up to the outer wall,
 * and the organ of Corti as a ridge on the basilar membrane. Above (apex-ward) lies the scala
 * vestibuli, below the scala tympani (round window, guided path). Beyond PART.f1: the helicotrema.
 */
export const PART = { f0: 0.0, f1: 0.9, perTurn: 24 };

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));

/**
 * Cross-section frame of the cochlear canal at f: centre c, T along the canal, U away from the
 * modiolus, A towards the cupula (apex), canal radius r.
 */
export function canalFrame(f: number): { c: V3; T: V3; U: V3; A: V3; r: number } {
  const T = COCH.tangent(f);
  const A = norm(sub(COCH.axis, mul(T, dot(COCH.axis, T))));
  const rad = COCH.radial(f);
  const U = norm(sub(rad, add(mul(T, dot(rad, T)), mul(A, dot(rad, A)))));
  return { c: COCH.at(f), T, U, A, r: COCH.rAt(f) };
}

/** World point at cross-section coordinates (u away from the modiolus, v towards the apex; metres). */
export function canalPoint(f: number, u: number, v: number): V3 {
  const F = canalFrame(f);
  return add(F.c, add(mul(F.U, u), mul(F.A, v)));
}

/** Partition profile at f (cross-section coordinates, metres). */
export function partitionAt(f: number) {
  const r = COCH.rAt(f);
  const s = clamp01((f - PART.f0) / (PART.f1 - PART.f0));
  const x = clamp01((f - PART.f0) / 0.035);
  const ramp = x * x * (3 - 2 * x); // the lamina grows out of the wall at the start of the basal turn
  /** level of the lamina: a little apex-ward of the centre (the scala tympani is the larger scala) */
  const v = r * (0.18 + 0.1 * s);
  /** lamina half thickness: 0.4 mm at the base → 0.3 mm at the apex */
  const t = mm(0.2) - mm(0.05) * s;
  /** lamina width from the inner wall: wide at the base, narrow at the apex (the membrane widens) */
  const w = 2 * r * (0.4 - 0.26 * s) * ramp;
  const tip = -r + w;
  const outer = Math.sqrt(r * r - v * v);
  /** basilar membrane: continues the lamina from its edge, entering it near mid-thickness (a membrane
   *  almost flush with the lamina's lower face z-fights with it along the junction: a jagged line) */
  const bmV = v - 0.15 * t;
  return { r, s, v, t, w, tip, outer, bmV };
}

/** Half thickness of the basilar and vestibular membranes. */
const MEM_T = mm(0.07);

/**
 * Thin flat band along the spiral: in every 1/perTurn-turn segment a rounded box spanning the
 * cross-section points a → b (u, v) with half thickness h; neighbouring boxes overlap, so the band
 * is continuous. `null` skips the segment.
 */
function ribbon(
  span: (f: number) => { a: [number, number]; b: [number, number]; h: number } | null,
  o: { t: string; l: string; round: (h: number) => number },
): SdfNode[] {
  const out: SdfNode[] = [];
  const n = Math.ceil((PART.f1 - PART.f0) * COCH.turns * PART.perTurn);
  const df = (PART.f1 - PART.f0) / n;
  for (let i = 0; i < n; i++) {
    const fa = PART.f0 + i * df, fb = fa + df, fm = fa + df / 2;
    const e = span(fm);
    if (!e) continue;
    const mid = (f: number): V3 => {
      const q = span(f) ?? e;
      return canalPoint(f, (q.a[0] + q.b[0]) / 2, (q.a[1] + q.b[1]) / 2);
    };
    const chord = sub(mid(fb), mid(fa));
    const pa = canalPoint(fm, e.a[0], e.a[1]), pb = canalPoint(fm, e.b[0], e.b[1]);
    const ab = sub(pb, pa);
    const width = Math.hypot(ab[0], ab[1], ab[2]);
    const y = mul(ab, 1 / width);
    const x = norm(sub(chord, mul(y, dot(chord, y))));
    const z = cross(x, y);
    // overlap the neighbours by more than the rounding: rounded box ends inside the band would notch
    // its edge and groove its faces at every joint
    const round = o.round(e.h);
    const half = Math.hypot(chord[0], chord[1], chord[2]) / 2 + 1.3 * round + mm(0.03);
    out.push(S.box(lerp3(pa, pb, 0.5), [half, width / 2, e.h], { t: o.t, l: o.l, m: frame(x, y, z), round }));
  }
  return out;
}

/**
 * Osseous spiral lamina: solid shelf from the modiolar wall (subtracted from the lumen), built from
 * parallel rods along the spiral, blended into one plate: smooth along the spiral and rounded at the
 * free edge. (Flat boxes per segment cannot follow the twist of the helicoidal shelf: they left creases
 * at every joint.)
 */
function spiralLamina(): SdfNode {
  const K = 6;
  const n = Math.ceil((PART.f1 - PART.f0) * COCH.turns * PART.perTurn);
  const rods: SdfNode[] = [];
  for (let k = 0; k < K; k++) {
    const pts: V3[] = [], rr: number[] = [];
    for (let i = 0; i <= n; i++) {
      const f = PART.f0 + ((PART.f1 - PART.f0) * i) / n;
      const p = partitionAt(f);
      // from inside the wall to the free edge (the outermost rod's surface is the edge)
      const u0 = -p.r - mm(0.25), u1 = Math.max(u0, p.tip - p.t);
      pts.push(canalPoint(f, u0 + ((u1 - u0) * k) / (K - 1), p.v));
      rr.push(p.t);
    }
    rods.push(S.tube(pts, rr, { t: COCH_WALL, l: 'ear_spiral_lamina', smooth: 2 }));
  }
  return S.smooth(mm(0.1), ...rods);
}

/** Organ of Corti: rounded ridge on the scala-media side of the basilar membrane, on its inner part (next to the lamina). */
function organOfCorti(): SdfNode {
  const pts: V3[] = [], r: number[] = [];
  const n = Math.ceil((PART.f1 - PART.f0) * COCH.turns * PART.perTurn);
  for (let i = 0; i <= n; i++) {
    const f = PART.f0 + 0.012 + ((PART.f1 - PART.f0 - 0.02) * i) / n;
    const p = partitionAt(f);
    // tapered ends (a full-radius round cap reads as a blob)
    const taper = Math.min(1, 0.35 + 0.65 * Math.min(i, n - i) / 3);
    const R = (mm(0.15) - mm(0.04) * p.s) * taper;
    pts.push(canalPoint(f, p.tip + 0.14 * (p.outer - p.tip) + R, p.bmV + MEM_T + 0.45 * R));
    r.push(R);
  }
  return S.tube(pts, r, { t: CORTI, l: 'ear_organ_corti', smooth: 2 });
}

/** Basilar + vestibular (Reissner's) membranes (glass layer): the floor and roof of the cochlear duct. */
export function cochlearMembranes(): SdfNode {
  const basilar = ribbon((f) => {
    const p = partitionAt(f);
    return { a: [p.tip - mm(0.15), p.bmV], b: [p.outer + mm(0.2), p.bmV], h: MEM_T };
  }, { t: 'membrane', l: 'ear_basilar_membrane', round: (h) => h * 0.7 });
  const vestibular = ribbon((f) => {
    const p = partitionAt(f);
    // from the top of the lamina near its edge (spiral limbus) up to the outer wall
    const ui = p.tip - Math.min(mm(0.3), 0.45 * p.w), vi = p.v + p.t - mm(0.05);
    const vo = p.v + 0.62 * p.r, uo = Math.sqrt(Math.max(0, p.r * p.r - vo * vo));
    const d = norm([uo - ui, vo - vi, 0]);
    return { a: [ui, vi], b: [uo + d[0] * mm(0.2), vo + d[1] * mm(0.2)], h: MEM_T };
  }, { t: 'membrane', l: 'ear_reissner_membrane', round: (h) => h * 0.7 });
  return S.union(...basilar, ...vestibular);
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

/**
 * Radius of the round-window channel at the membrane. Both halves have it there (the inner capsule
 * up to the membrane, the niche cone from it), so the membrane's rim meets a smooth wall, not a step.
 */
const RW_R = mm(0.82);

/**
 * Round window channel. Inner side: from the start of the scala tympani (basal end of the cochlea)
 * to just past the membrane. Middle side: the niche, widening from the membrane to the tympanic cavity
 * (its rounded start overlaps the inner channel behind the membrane).
 */
export function roundWindowChannel(side: 'inner' | 'middle', eps = mm(0.15)): SdfNode {
  const m = HOOK.rwMem;
  if (side === 'inner') {
    const a = add(HOOK.start, mul(HOOK.back, mm(0.6)));
    return S.capsule(a, add(m, mul(RW.dir, eps)), RW_R, { t: COCH_WALL, l: 'ear_cochlea' });
  }
  return S.cone(m, add(m, mul(RW.dir, mm(2.4))), RW_R, mm(1.3), { t: 'middle_ear_mucosa', l: 'ear_round_window' });
}

/**
 * Round window membrane (glass): a flat disc of uniform thickness whose rim is buried 0.15 mm in the
 * bony wall of the channel (an ellipsoid thins towards its rim, thinner than a mesh cell where it met
 * the wall). The niche keeps bone all round the rim (middleEarLumen): both had shown as a ragged
 * saw-tooth edge.
 */
export function roundWindowMembrane(): SdfNode {
  const n = RW.dir, h = mm(0.13);
  return S.cylinder(add(HOOK.rwMem, mul(n, -h)), add(HOOK.rwMem, mul(n, h)), RW_R + mm(0.15), { t: 'membrane', l: 'ear_round_window', round: mm(0.06) });
}

// ─────────────────────────── assembly ───────────────────────────
let cached: { lumen: SdfNode; outer: SdfNode } | null = null;

/** Bony labyrinth lumen (left) and its outer envelope (for carving the tympanic cavity). */
export function labyrinth(): { lumen: SdfNode; outer: SdfNode } {
  if (cached) return cached;
  const vest = ellip(VEST.c, VEST.r, { t: LINING, l: 'ear_vestibule' });
  const body = S.smooth(mm(0.5), vest, cochleaLumen(), semicircularLumen());
  // window channels joined with a fillet (a sharp crease meshes as a zig-zag line)
  const open = S.smooth(mm(0.25), body, ovalWindowChannel('inner'), roundWindowChannel('inner'));
  // lamina + organ of Corti are solids inside the canal: carved out of the lumen, filleted to the wall
  // (region names keep the minuend's label: evalInfo keepInside)
  const lumen = S.subtract(open, S.union(spiralLamina(), organOfCorti()), mm(0.15));
  // envelope of the bony labyrinth (lumen + its 1 mm wall + margin) WITHOUT the window channels;
  // it shapes the promontory and the medial wall of the tympanic cavity, which are lined by mucosa
  const outer = S.tag(S.offset(S.smooth(mm(0.5), vest, cochleaLumen(), semicircularLumen()), mm(1.15)), 'middle_ear_mucosa', 'ear_promontory');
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
  // intrameatal part in the anterosuperior quadrant of the meatus (beside the VIII trunk), labyrinthine
  // segment from the fundus up and forward to the geniculate ganglion
  const lab: V3[] = [CPA.lab7, rel(IAM.fundus, 0.8, 1.2, 0.4), rel(gg, -2.6, 0.2, -0.6), gg];
  return { gg, tymp, mastoid, lab, r: mm(0.45) };
})();

/**
 * Centrelines and radii of the vestibulocochlear trunk (fundus → meatus → cerebellopontine angle → its
 * root under the brainstem surface) and of the facial nerve from its root to the geniculate ganglion.
 * One tube each, tangent-continuous through the porus (geom.ts CPA).
 */
export function nerveCourses(): { vc: { pts: V3[]; r: number[] }; facial: { pts: V3[]; r: number[] } } {
  const vc = { pts: CPA.p8, r: CPA.r8 };
  // labyrinthine segment (Catmull-Rom): a phantom point before lab7, on the tangent of the intrameatal
  // course there, starts it along that course, so the tube stays tangent-continuous through lab7
  const p7 = CPA.p7, n = p7.length - 1;
  const t = norm(sub(p7[n], p7[n - 1])), d = Math.hypot(...sub(FACIAL.lab[1], FACIAL.lab[0]));
  const ph = sub(FACIAL.lab[1], mul(t, 2 * d));
  const lab = catmullRom([ph, ...FACIAL.lab], 3).slice(3);
  const labR = catmullRomRadii([mm(0.62), mm(0.62), mm(0.5), mm(0.45), mm(0.45)], 3).slice(3);
  const facial = { pts: [...CPA.p7, ...lab.slice(1)], r: [...CPA.r7, ...labR.slice(1)] };
  return { vc, facial };
}

export function nerves(): SdfNode {
  // vestibulocochlear nerve: cochlear root from the modiolus base, vestibular root from the vestibule
  const modBase = add(COCH.base, mul(COCH.axis, mm(-0.4)));
  const cochlear = S.tube([modBase, lerp3(modBase, IAM.fundus, 0.5), IAM.fundus], [mm(0.75), mm(0.8), mm(0.85)], { t: 'nerve', l: 'ear_vestibulocochlear_nerve' });
  const vEnd = add(VEST.c, [mm(-2.3), mm(0.0), mm(0.4)]);
  const vestibular = S.tube([vEnd, lerp3(vEnd, IAM.fundus, 0.5), IAM.fundus], [mm(0.6), mm(0.7), mm(0.8)], { t: 'nerve', l: 'ear_vestibulocochlear_nerve' });
  const c = nerveCourses();
  // VII lies in a shallow groove of VIII and leaves it at both ends: a fillet instead of a hairline crease
  // where the two tubes become tangent (it meshed as a saw-tooth seam)
  const pair = S.smooth(mm(0.3),
    S.tube(c.vc.pts, c.vc.r, { t: 'nerve', l: 'ear_vestibulocochlear_nerve' }),
    S.tube(c.facial.pts, c.facial.r, { t: 'nerve', l: 'ear_facial_nerve' }),
  );
  const facial = S.union(
    pair,
    S.sphere(FACIAL.gg, mm(0.75), { t: 'nerve', l: 'ear_facial_nerve' }),
    S.tube([...FACIAL.tymp, ...FACIAL.mastoid], FACIAL.tymp.concat(FACIAL.mastoid).map(() => FACIAL.r), { t: 'nerve', l: 'ear_facial_nerve', smooth: 3 }),
  );
  return S.union(cochlear, vestibular, facial);
}

/** Bony canal of the facial nerve (tympanic + start of mastoid segment), carved out of the tympanic cavity. */
export function facialCanal(): SdfNode {
  const pts = [...FACIAL.tymp, FACIAL.mastoid[0], FACIAL.mastoid[1]];
  return S.tube(pts, pts.map(() => FACIAL.r + mm(0.5)), { t: 'bone', l: 'ear_facial_nerve', smooth: 3 });
}

/** Stapes footplate position helper for others. */
export const FOOTPLATE = OSS.footplate;
