/**
 * Muscles of the chest, abdomen and back (LEFT side; muscles.ts mirrors them) and the midline
 * aponeuroses (linea alba).
 *
 * Broad trunk muscles are built as fans of fascicles: chains of flattened spindles laid along the body
 * surface at a chosen depth under the skin (skin.ts skinProjector), clipped by the trunk skin region.
 * Their fascicles give the surface its fibre relief. Deep layers (internal oblique, transversus,
 * pectoralis minor, rhomboids, erector spinae, intercostals) lie under the superficial ones.
 */
import type { CNode, SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { catmullRom } from '../../../sdf/math';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { prune, EMPTY, FULL, type Pruned } from '../../../sdf/prune';
import { VERTEBRAE } from '../../landmarks';
import { ribPath, BLADE_H } from '../skeleton/thorax';
import { shoulderGirdle, scapulaBlade } from '../skeleton/shoulder';
import { ILIAC_CREST } from '../skeleton/pelvis';
import { torsoSection } from '../skeleton/util';
import {
  add, sub, mul, norm, lerp, cross, dot, len, halfSpace, fanApex, GAP, spindle, roundSpindle, flatTendon, tendon, skinClip, muscle, assemble, envOf, band, sheet, sheetPoly,
  APONEUROSIS, MUSCLE, INSET, LABEL_EPS, PRUNE_SAFETY, floorNear, nodeBox, frameYZ, pruneNode, type MPart, type Seg, type AssembleOpts,
} from './util';
import { skinProjector, skinRegions, type SkinRegions } from './skin';
import { backDiaphragmKeepout, diaphragmKeepout, spinalCanalSegs, ribCageKeepout, clavicleKeepout, scapulaCostal, intercostalFace, icLines, lineAt, fromPolar, CAGE_OUT } from './keepouts';
import { corridors } from './channels';
import { SCAP, HUM, bladeAt, BLADE_N, SUBSC_OFF, subscapBody } from './upperLimb';

/** Muscles assembled together (one assemble() call) with their clip, corridors and keep-outs. */
interface Group { parts: MPart[]; opts: AssembleOpts }

type Proj = (p: V3, depth: number) => V3;
/** Outward skin normal near a point (set by trunkL from the projector). */
let skinN: (p: V3) => V3 = () => [0, 0, 1];

/** Outward normal of the rib cage at a rib point (as nervous/nerves.ts intercostals()). */
const ribOut = (p: V3): V3 => norm([p[0], 0, p[2] + 0.012]);

/** Rough skin point of the trunk at (x, y) on the front / back (for the projector to refine). */
function trunkPt(x: number, y: number, side: 'front' | 'back'): V3 {
  const s = torsoSection(y);
  const k = Math.min(0.95, Math.abs(x) / s.hw);
  const zf = s.front * Math.sqrt(1 - k * k), zb = s.back * Math.sqrt(1 - k * k);
  return [x, y, side === 'front' ? zf : zb];
}

/**
 * A fascicle along `pts` (each projected to `depth` under the skin unless it is a bone point given
 * with depth < 0), as a smooth chain of flattened spindles `w` wide and `t` thick.
 */
function fascicle(P: Proj, pts: (V3 | [V3, number])[], depth: number, w: number | number[], t: number | number[]): SdfNode {
  const q = pts.map((p) => (Array.isArray(p[0]) ? P(p[0] as V3, p[1] as number) : P(p as V3, depth)));
  const segs: SdfNode[] = [];
  for (let i = 1; i < q.length; i++) {
    const W = typeof w === 'number' ? w : w[i - 1], T = typeof t === 'number' ? t : t[i - 1];
    // the spindle's thin axis follows the skin normal at its middle
    segs.push(spindle(q[i - 1], q[i], W, T, skinN(lerp(q[i - 1], q[i], 0.5)), 0.010));
  }
  return segs.length === 1 ? segs[0] : S.smooth(0.006, ...segs);
}

/**
 * A fan muscle: its fascicles merged. (Its label copy is the whole fan: label-only copies cost nothing
 * in meshing; one spindle per fascicle as a stand-in left its arcs and ends unnamed.)
 */
function fan(label: string, fs: SdfNode[], o: { k?: number; tendons?: SdfNode[] } = {}): ReturnType<typeof muscle> {
  return muscle(label, [fs.length === 1 ? fs[0] : S.smooth(0.006, ...fs)], o);
}

/** Thickness of the sheet muscles (bands under the skin, util.ts band()). */
const PEC_T = 0.0105, EO_T = 0.0075, BACK_T = 0.0085;
/** Depth of the rhomboids under the outer face of the band of the sheets of the back (the trapezius over them). */
const RHOMB_UNDER = 0.0015;
/** Edge rounding of the sheets (their borders taper instead of ending in a cliff as thick as the band). */
const SHEET_K = 0.005;

/** Point fixed in space (bone attachment): fascicle() keeps it instead of projecting it. */
const fixed = (p: V3): [V3, number] => [p, Number.NaN];

function fixProj(P: Proj): Proj {
  return (p, d) => (Number.isNaN(d) ? p : P(p, d));
}

/**
 * Points from a to b every ≤ `step` metres, interpolated in cylindrical coordinates (angle, radius,
 * height) about the axis of the rib cage (x = 0, z = −0.012): a path round the chest wall.
 */
function polarPath(a: V3, b: V3, step: number): V3[] {
  const pol = (p: V3) => ({ f: Math.atan2(p[2] + 0.012, p[0]), r: Math.hypot(p[0], p[2] + 0.012), y: p[1] });
  const A = pol(a), B = pol(b);
  const n = Math.max(1, Math.ceil(len(sub(b, a)) / step));
  return Array.from({ length: n + 1 }, (_, k) => {
    const t = k / n, f = A.f + (B.f - A.f) * t, r = A.r + (B.r - A.r) * t;
    return [r * Math.cos(f), A.y + (B.y - A.y) * t, r * Math.sin(f) - 0.012] as V3;
  });
}

/** Points every ≤ `step` metres along a polyline (its vertices kept where they fall). */
function resample(pts: V3[], step: number): V3[] {
  const out: V3[] = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    const n = Math.max(1, Math.ceil(len(sub(pts[i], pts[i - 1])) / step));
    for (let k = 1; k <= n; k++) out.push(lerp(pts[i - 1], pts[i], k / n));
  }
  return out;
}

/**
 * Distance to the compiled `c` through copies of it pruned to 8 mm cells (built once per cell): exact
 * where it is below `margin`, ≥ margin elsewhere. (The probes of the serratus below evaluate the rib
 * cage and the bones of the shoulder girdle thousands of times close to the same few places.)
 */
function localEval(c: CNode, margin: number): (x: number, y: number, z: number) => number {
  const C = 0.008, cells = new Map<number, Pruned>();
  return (x, y, z) => {
    const i = Math.floor(x / C), j = Math.floor(y / C), k = Math.floor(z / C);
    const key = ((i + 512) * 1024 + (j + 512)) * 1024 + (k + 512);
    let t = cells.get(key);
    if (t === undefined) cells.set(key, (t = prune(c, [i * C, j * C, k * C, (i + 1) * C, (j + 1) * C, (k + 1) * C], margin)));
    return t === EMPTY ? margin : t === FULL ? -margin : evalD(t, x, y, z);
  };
}

/**
 * Projector onto the bed of the rib cage (keepouts.ts ribCageKeepout()): moves a point along the
 * gradient of the keep-out to `h` metres outside it (Newton steps on the compiled keep-out — an exact
 * distance: a union of capsules), and its outward normal there.
 */
function bedProjector(cage: SdfNode): { P: (p: V3, h: number) => V3; normal: (p: V3) => V3 } {
  const M = 0.02, c = localEval(compile(cage, { tissue: () => 0, label: () => 0 }), M);
  const e = 2e-4;
  const normal = (q: V3): V3 => {
    const d0 = c(q[0], q[1], q[2]);
    return norm([c(q[0] + e, q[1], q[2]) - d0, c(q[0], q[1] + e, q[2]) - d0, c(q[0], q[1], q[2] + e) - d0]);
  };
  const P = (p: V3, h: number): V3 => {
    let q = p;
    for (let i = 0; i < 8; i++) {
      const d = c(q[0], q[1], q[2]) - h;
      if (Math.abs(d) < 5e-5) break;
      q = add(q, mul(normal(q), -Math.max(-M / 2, Math.min(M / 2, d))));
    }
    return q;
  };
  return { P, normal };
}

/**
 * Serratus slips: their lift off the bed; under the blade the outer face of their band (under the floor
 * of the subscapularis, upperLimb.ts SUBSC_OFF) and its width; the least gap their spindles leave to the
 * costal face of the blade; the overlap of their spindles (3 mm left waists at the joints: the borders of
 * the slips waved).
 */
const SERR_LIFT = 0.0005, SERR_TOP = SUBSC_OFF - 0.0001, SERR_W = 0.026, SERR_GAP = 0.0004, SERR_OVER = 0.006;
/** The inner face of the external intercostals: this far outside the rib centrelines (keepouts.ts intercostalFace()). */
const IC_INNER = 0.0025;
/** Heights of the ends of the slips I–IX on the medial border of the scapula. */
const SERR_ENDS = [1.425, 1.405, 1.384, 1.364, 1.344, 1.323, 1.303, 1.282, 1.262];

/** x of the medial border of the blade of the scapula (its centre line) at height y. */
function medialBorderX(y: number): number {
  const m = scapulaBlade().medial;
  if (y <= m[0][1]) return m[0][0];
  for (let i = 1; i < m.length; i++) if (y <= m[i][1]) return m[i - 1][0] + ((m[i][0] - m[i - 1][0]) * (y - m[i - 1][1])) / (m[i][1] - m[i - 1][1]);
  return m[m.length - 1][0];
}

/**
 * The bed of the rib cage, the bone of the shoulder girdle (skeleton/shoulder.ts: the scapula and the
 * clavicle) and the subscapularis (its body above its floor, upperLimb.ts) along the line through q in
 * direction n: where it leaves the bed (`bed`), enters the bone (`inn`) and the subscapularis (`sub`), as
 * distances from q along n (∞ where there is none within 20 mm of the bed); null far from the bones.
 * (Sphere tracing: the composed distances underestimate, so the steps never skip a surface.)
 */
function bedAndBone(cage: SdfNode): (q: V3, n: V3, below: number) => { bed: number; inn: number; sub: number } | null {
  const R = { tissue: () => 0, label: () => 0 }, M = 0.03;
  const g = localEval(compile(shoulderGirdle(), R), M), c = localEval(compile(cage, R), M), f = localEval(compile(subscapBody(), R), M);
  type F = typeof g;
  const at = (N: F, q: V3, n: V3, s: number) => N(q[0] + n[0] * s, q[1] + n[1] * s, q[2] + n[2] * s);
  const trace = (N: F, q: V3, n: V3, s: number, end: number) => {
    for (let d = at(N, q, n, s); d > 1e-4 && s < end; d = at(N, q, n, s)) s += Math.max(d, 2e-4);
    return s < end ? s : Infinity;
  };
  return (q, n, below) => {
    if (at(g, q, n, 0) > 0.03) return null;
    // (the bed: the outermost crossing out of the keep-out, traced in from 4 mm above q, then bisected)
    let hi = 0.004;
    for (let d = at(c, q, n, hi); d > 1e-4 && hi > -below - 0.008; d = at(c, q, n, hi)) hi -= Math.max(d, 2e-4);
    let lo = hi - 0.0005;
    hi += 1e-4;
    for (let k = 0; k < 6; k++) { const m = (lo + hi) / 2; if (at(c, q, n, m) <= 0) lo = m; else hi = m; }
    const bed = hi;
    // (the bone and the subscapularis from the bed outwards; the bone may already begin under the bed)
    const inn = trace(g, q, n, bed, bed + 0.02);
    const sub = trace(f, q, n, bed + SUBSC_OFF, Math.min(inn, bed + 0.02));
    return { bed, inn, sub: Math.max(sub, bed + SUBSC_OFF) };
  };
}

/**
 * A muscle named only outside the bed `cage` near it (its geometry is not carved by it): the core of a
 * sheet clipped by its band reaches centimetres deeper, and its name covered the intercostals.
 */
function namedOnBed(p: MPart, cage: SdfNode): MPart {
  const box = nodeBox(p.geom.length > 1 ? S.inter(...p.geom) : p.geom[0]);
  const fl = box ? floorNear(cage, box) : null;
  return fl ? { ...p, labelParts: [...(p.labelParts ?? []), S.neg(fl)] } : p;
}

/**
 * The name of the fleshy external oblique where it reaches in between the cartilages of the costal
 * margin, under the bed (namedOnBed() stops its name at the bed: seen from the chest it read as
 * «Скелетная мышца» there): a label copy of the oblique as assemble() clips it (smooth intersection
 * SHEET_K with its band), so it names only its own surface, and not inside the intercostal sheet (where
 * the two lie flush the sheet keeps its name). Boxed to the lateral costal margin.
 */
function eoUnderBed(eo: MPart, sk: SkinRegions, ic: MPart): SdfNode | null {
  const q = [0.086, 1.186, 0.039, 0.138, 1.26, 0.095];
  const b = pruneNode(band(sk.trunk, INSET, INSET + EO_T), q, PRUNE_SAFETY), e = pruneNode(envOf(eo), q, 0.004);
  const sh = pruneNode(ic.geom[0], q, 0.004);
  return b && e ? S.labelOnly(S.tag(S.inter(S.offset(S.inter(S.box([0.112, 1.223, 0.067], [0.026, 0.037, 0.028]), S.smoothInter(SHEET_K, e, b)), LABEL_EPS), ...(sh ? [S.neg(sh)] : [])), MUSCLE, eo.label)) : null;
}

/** A muscle laid on the bed `cage`: its fleshy part carved by the bed near it (rounding FLOOR_K, util.ts MPart.bed). */
function onBed(p: MPart, cage: SdfNode): MPart {
  const box = nodeBox(p.geom.length > 1 ? S.inter(...p.geom) : p.geom[0]);
  const fl = box ? floorNear(cage, box) : null;
  return fl ? { ...p, bed: fl } : p;
}

/**
 * Intercostal muscles: a sheet IC_T thick between the ribs, in every space from the tubercles of its ribs
 * round the side and along the costal cartilages to the sternum or the costal margin (external
 * intercostals from the tubercles to the cartilages, the internal ones on between the cartilages). Its
 * inner face, seen from inside the chest between the ribs, is a smooth surface IC_INNER outside the rib
 * and cartilage centrelines (keepouts.ts intercostalFace(), smooth union IC_K across each space), its
 * outer face the same surface IC_T further out; along the space it is bounded by overlapping plates
 * (≤ IC_W wide, centred every IC_DPHI of polar angle) reaching past both ribs (fibres down and
 * forward). The plates are IC_PT thick, much thicker than the sheet: inside the space the sheet lies
 * deep within them, and the mesher drops them there — they are evaluated only near the sheet's borders
 * (12 mm plates cost as much as the face itself; plates every 0.32 rad left notches in the ends of the
 * lower spaces). (Four flat plates per space from the
 * angle to the junction left the lateral wall and the cartilage spaces open — seen from the chest, the
 * creased floor of the serratus and the pectoralis showed there — and their own rounded faces showed as
 * scales inside and as pillows up to 9 mm outside the ribs.)
 */
const IC_W = 0.060, IC_DPHI = 0.20, IC_K = 0.006, IC_T = 0.0030, IC_PO = 0.0045, IC_PT = 0.040;
function externalIntercostals(over: SdfNode | null): MPart {
  const ic: SdfNode[] = [];
  const L = icLines();
  for (let n = 1; n <= 9; n++) {
    const A = L[n - 1], B = L[n];
    const lo = Math.max(Math.min(A[0].phi, A[A.length - 1].phi), Math.min(B[0].phi, B[B.length - 1].phi));
    const hi = Math.min(Math.max(A[0].phi, A[A.length - 1].phi), Math.max(B[0].phi, B[B.length - 1].phi));
    // the space by polar angle: its two ribs and its middle line, while they lie ≥ 8 mm apart (the
    // cartilages of the costal margin join the one above)
    const st: { a: V3; b: V3; s: number }[] = [];
    let s0 = 0;
    for (let k = 0, K = Math.ceil((hi - lo) / 0.005); k <= K; k++) {
      const phi = lo + ((hi - lo) * k) / K, p = lineAt(A, phi), q = lineAt(B, phi);
      if (!p || !q) continue;
      const a = fromPolar(phi, p.r, p.y), b = fromPolar(phi, q.r, q.y);
      if (len(sub(b, a)) < 0.008) break;
      if (st.length) s0 += len(sub(lerp(a, b, 0.5), lerp(st[st.length - 1].a, st[st.length - 1].b, 0.5)));
      st.push({ a, b, s: s0 });
    }
    if (st.length < 2) continue;
    // (centres at equal steps of polar angle, IC_DPHI: closer where the ribs curve tighter, by the
    // tubercles — flat plates at equal steps along the space sagged apart there)
    const total = st[st.length - 1].s, last = st.length - 1, m = Math.max(1, Math.round((last * ((hi - lo) / Math.ceil((hi - lo) / 0.005))) / IC_DPHI));
    const at = (x: number) => {
      const i = Math.min(last - 1, Math.max(0, Math.floor(x))), t = Math.min(1, Math.max(0, x - i));
      return { a: lerp(st[i].a, st[i + 1].a, t), b: lerp(st[i].b, st[i + 1].b, t), s: st[i].s + (st[i + 1].s - st[i].s) * t, i };
    };
    for (let k = 0; k < m; k++) {
      const x = ((k + 0.5) * last) / m, { a, b, s: sc, i } = at(x);
      const g = st[i + 1], f = st[i];
      const ds = at(x + last / (2 * m)).s - at(x - last / (2 * m)).s;
      // (normal of the cage there: across the course of the space, not radial from its axis — by the
      // tubercles the ribs run out from the axis at up to 45°, and radial plates left the sheet there)
      const along = sub(lerp(g.a, g.b, 0.5), lerp(f.a, f.b, 0.5));
      let o = norm(cross(along, sub(b, a)));
      if (dot(o, ribOut(lerp(a, b, 0.5))) < 0) o = mul(o, -1);
      // fibres from the lower border of the rib above obliquely down and forward to the rib below
      // (45° between the rib-to-rib direction and the rib's course towards the sternum)
      const fd = norm(add(norm(sub(b, a)), norm(sub(g.a, f.a))));
      // (narrower at the ends of the space: to the tubercles; on under the edge of the sternum, which
      // hides its rounded end, or to the costal margin)
      const w = Math.min(IC_W, 2.2 * ds, 2 * Math.min(sc + 0.004, total - sc + 0.010));
      // (past both ribs by 6 mm, but not below the 10th: the 10th intercostal nerve runs under it, outside
      // the costal groove)
      const ab = norm(sub(b, a)), ob = n === 9 ? 0 : 0.006;
      ic.push(S.fiber(spindle(add(add(a, mul(o, IC_PO)), mul(ab, -0.006)), add(add(b, mul(o, IC_PO)), mul(ab, ob)), w, IC_PT, o), fd));
    }
  }
  const face = intercostalFace(IC_INNER, IC_K);
  // (the sheet: 0 < d(face) < IC_T, one evaluation of the face; carved by the muscles over the costal
  // margin, costalMarginOver(), with a hard intersection: the sheet and they together fill the same
  // space as before, so no groove opens along their outlines)
  const sh = S.smoothInter(0.0015, S.union(...ic), S.shell(S.offset(face, IC_T / 2), IC_T / 2));
  return muscle('musc_external_intercostal', [over ? S.inter(sh, S.neg(over)) : sh]);
}

/**
 * The aponeurotic sheet of the abdominal wall (abdomen()) at the costal margin, as it lies in its band: the
 * intercostal sheet, whose face comes up to the same depth over the steep cartilages, yields to it (they
 * broke into red and white specks there). Boxed: the mesher evaluates it only at the costal margin.
 */
function costalMarginOver(ab: ReturnType<typeof abdomen>, sk: SkinRegions): SdfNode | null {
  const q = [-0.005, 1.13, 0.03, 0.105, 1.255, 0.125];
  const sh = pruneNode(ab.apo[0].tendons![0], q, 0.004), b = pruneNode(band(sk.trunk, INSET, INSET + APO_IN + APO_T), q, PRUNE_SAFETY);
  return sh && b ? S.inter(S.box([0.050, 1.1925, 0.0775], [0.055, 0.0625, 0.0475]), sh, b) : null;
}

// ───────────────────────── chest ─────────────────────────

/**
 * Muscles of the chest. They lie on the rib cage (`cage`, keepouts.ts ribCageKeepout(), their floor):
 * none reaches the pleural side of the ribs, where the intercostal vessels and nerves run.
 */
function chest(sk: SkinRegions, P: Proj, cor: { arm: Seg[]; chest: Seg[] }, cage: SdfNode): { pec: Group; wall: Group } {
  // pectoralis major: clavicular, sternocostal and abdominal parts converging on the crest of the
  // greater tubercle; a sheet in its band under the skin with the outline of the muscle: medial third
  // of the clavicle, sternum, 6th costal cartilage, the anterior axillary fold, the deltopectoral groove
  // (the tendon passes under the deltoid)
  const pm = PEC_T / 2 + INSET;
  // (its sternal origin on the front of the sternum, ≈ 7 mm from the midline: a narrow strip of the
  // sternum shows between the two muscles)
  const pecPoly: V3[] = [[0.007, 1.426, 0.078], [0.075, 1.437, 0.066], [0.103, 1.434, 0.058], [0.150, 1.378, 0.040], [0.162, 1.338, 0.030],
    [0.118, 1.262, 0.090], [0.058, 1.232, 0.106], [0.006, 1.250, 0.107]];
  // (its fibres converge on the crest of the greater tubercle)
  const pec = sheetPoly('musc_pectoralis_major', pecPoly.map((p) => P(p, pm)), skinN, { fb: S.fan(fanApex(HUM.crestGreater, pecPoly, 0.030)) });
  // pectoralis minor: ribs III–V near their cartilages → coracoid process (under the pectoralis major;
  // its origins on the outer face of the ribs, its inner face on the bed of the rib cage)
  const cor0 = add(SCAP.coracoidTip, [-0.004, -0.004, -0.002]);
  const pmin = muscle('musc_pectoralis_minor', [S.smooth(0.006, ...[3, 4, 5].map((n) => {
    const R = ribPath(n, 1);
    const p = R.reduce((a, b) => (Math.abs(b[0] - 0.090) < Math.abs(a[0] - 0.090) && b[2] > 0 ? b : a));
    return spindle(add(p, mul(ribOut(p), CAGE_OUT + 0.0035)), cor0, 0.020, 0.008, norm([0.25, 0.1, 1]), 0.004);
  }))], {});
  // subclavius: first costal cartilage → underside of the clavicle
  const subcl = muscle('musc_subclavius', [roundSpindle([0.0320, 1.4165, 0.0560], [0.1050, 1.4380, 0.0350], 0.0050, 0.003)], {});
  // serratus anterior: digitations from the outer faces of ribs I–IX around the lateral wall to the
  // medial border of the scapula, between the ribs and the blade. Each slip is a chain of flat spindles
  // ≤ 18 mm long along its rib and on round the wall towards the blade, laid on the bed of the rib cage
  // (its stations put half the slip's thickness outside `cage`: the chain follows the curve of the wall
  // and the slips of the upper ribs pass round the narrow top of the cage instead of cutting through it).
  // Under the scapula the blade lies only 3–8 mm off the bed, the subscapularis between them: there,
  // from the first spindle that would reach into the subscapularis or the bone, the slip goes on as a thin
  // band on the bed (SERR_LIFT…SERR_TOP outside it, under the floor of the subscapularis) to its end on
  // the medial border, never entering the bone. The superior part (ribs I–II) inserts on the superior
  // angle, the intermediate part (III–V) along the medial border, the inferior part (VI–IX) converges on
  // the inferior angle.
  const bed = bedProjector(cage);
  const probe = bedAndBone(cage);
  const underBlade = S.shell(S.offset(cage, (SERR_LIFT + SERR_TOP) / 2), (SERR_TOP - SERR_LIFT) / 2);
  const serr: SdfNode[] = [], strips: SdfNode[] = [];
  for (let n = 1; n <= 9; n++) {
    const R = catmullRom(ribPath(n, 1), 4);
    const lat = R.reduce((a, b) => (b[0] > a[0] ? b : a));
    const ant = R.filter((p) => p[2] > lat[2]).reduce((a, b) => (Math.abs(b[0] - 0.85 * lat[0]) < Math.abs(a[0] - 0.85 * lat[0]) ? b : a), lat);
    // (it leaves its rib behind the angle; the 4th slip earlier, where the lateral border of the blade
    // crosses its rib — under the border the long spindles on the rib would ride over the bed)
    const px = n === 4 ? 0.125 : 0.105;
    const post = R.filter((p) => p[2] < lat[2] - 0.02).reduce((a, b) => (Math.abs(b[0] - px) < Math.abs(a[0] - px) ? b : a), lat);
    // (its end on the medial border: slips I–II on the superior angle, III–V spread along the border
    // above the root of the spine and below it, VI–IX converging on the inferior angle; each band
    // SERR_W wide, so together they line the whole border)
    const yb = SERR_ENDS[n - 1];
    const end = bladeAt(medialBorderX(yb) + 0.0010, yb, 0.0018);
    const t = n <= 4 ? 0.007 : 0.009;
    const ia = R.indexOf(ant), il = R.indexOf(lat), ip = R.indexOf(post);
    const lo = Math.min(ia, il, ip), hi = Math.max(ia, il, ip);
    const arc = R.slice(lo, hi + 1);
    if (ia > ip) arc.reverse();
    // (on from the last rib station to the blade round the wall: interpolated in polar coordinates about
    // the axis of the cage, not along the chord, which cuts through it)
    const path = [...resample(arc, 0.018), ...polarPath(arc[arc.length - 1], end, 0.018).slice(1)];
    // (the slip from the last rib station to the blade is wider and thinner: it passes under the blade)
    let along = 0;
    for (let i = 1; i < arc.length; i++) along += len(sub(arc[i], arc[i - 1]));
    const wd: number[] = [], th: number[] = [];
    let s0 = 0;
    for (let i = 1; i < path.length; i++) {
      const toBlade = s0 > along;
      s0 += len(sub(path[i], path[i - 1]));
      wd.push(toBlade ? SERR_W : 0.020);
      th.push(toBlade ? Math.min(t, 0.006) : t);
    }
    // (each station half the thinner of its spindles off the bed)
    const pts = path.map((p, i) => bed.P(p, Math.min(th[i - 1] ?? Infinity, th[i] ?? Infinity) / 2 + SERR_LIFT));
    const axis = (A: V3, B: V3) => {
      const dir = norm(sub(B, A)), nb = bed.normal(lerp(A, B, 0.5));
      return { dir, n: norm(sub(nb, mul(dir, dot(nb, dir)))) };
    };
    // the spindles up to the first one that does not fit: over its whole footprint (every ≤ 3 mm along it
    // and its overlap, at its axis and 50 % and 90 % out to its sides) its top must stay under the
    // subscapularis (the floor of its fossa) and SERR_GAP in front of the costal face of the blade
    let first = th.length;
    for (let i = 1; i < pts.length && first === th.length; i++) {
      const A = pts[i - 1], B = pts[i], { dir, n: nh } = axis(A, B), across = cross(nh, dir), C = lerp(A, B, 0.5);
      const hl = len(sub(B, A)) / 2 + SERR_OVER, k = Math.ceil((2 * hl) / 0.003), w = wd[i - 1], tau = th[i - 1];
      for (let j = 0; j <= k && first === th.length; j++) for (const f of [-0.9, -0.5, 0, 0.5, 0.9]) {
        const u = -hl + (2 * hl * j) / k, e = Math.sqrt(Math.max(0, 1 - (u / hl) ** 2 - f * f));
        if (e <= 0) continue;
        const pr = probe(add(add(C, mul(dir, u)), mul(across, (f * w) / 2)), nh, tau / 2 + SERR_LIFT);
        if (pr && (tau / 2) * e > Math.min(pr.inn - SERR_GAP, pr.sub) + 2e-5) { first = i - 1; break; }
      }
    }
    const sp: SdfNode[] = [];
    // (each spindle with its fibres along the slip: the short ones are wider than long, and their own
    // longest axis ran across it)
    for (let i = 1; i <= first; i++) sp.push(S.fiber(spindle(pts[i - 1], pts[i], wd[i - 1], th[i - 1], axis(pts[i - 1], pts[i]).n, SERR_OVER), sub(pts[i], pts[i - 1])));
    if (sp.length) serr.push(S.smooth(0.005, ...sp));
    // the band on from there: the slip's strip (SERR_W wide) on the bed under the subscapularis, cut
    // square at the medial border
    if (first < th.length) {
      const rp = pts.slice(first), E = rp[rp.length - 1], dir = norm(sub(E, rp[rp.length - 2]));
      strips.push(S.inter(S.tube(rp, SERR_W / 2), S.box(sub(E, mul(dir, 0.05)), [0.05, 0.05, 0.05], { m: frameYZ(dir, bed.normal(E)) })));
    }
  }
  // The chains carved by the bed near them (onBed(): their chords cut the curve of the wall); the strips
  // of all slips cut by the one layer on the bed (outside it already: the bed evaluated once where they
  // overlap, and not twice)
  // (two parts of one muscle: the chains on their bed, a fibreless clip, util.ts MPart.bed; the strips)
  const serratus = [onBed(muscle('musc_serratus_anterior', [S.union(...serr)]), cage)];
  if (strips.length) serratus.push(muscle('musc_serratus_anterior', [S.inter(underBlade, S.union(...strips))]));
  // (the intercostal nerves run in the costal grooves under it: in this lean body they come within
  // ≈ 1 cm of the skin over the anterior ribs, so a channel around them would hole the sheet — they stay
  // covered by it instead, 4–5 mm deep to its outer surface; muscles and nerves are separate layers)
  return {
    // (its name stops at its floor, util.ts assemble(): the core of the sheet reaches centimetres deeper
    // and named the intercostals)
    pec: { parts: [pec], opts: { clip: band(sk.trunk, INSET, INSET + PEC_T), segs: cor.arm, carve: [clavicleKeepout()], k: SHEET_K, floor: cage } },
    // (each carved by the bed near it on its own: the group then pools with the abdominal wall under one
    // copy of the skin clip of the trunk)
    wall: { parts: [...[pmin, subcl].map((p) => onBed(p, cage)), ...serratus], opts: { clip: skinClip(sk.trunk), segs: cor.arm, carve: [diaphragmKeepout()] } },
  };
}

// ───────────────────────── abdomen ─────────────────────────

/** Outline points of the front of the abdominal wall, (x, y) on the skin (projected to the depth of their band). */
const FRONT = (...q: [number, number][]): V3[] => q.map(([x, y]) => trunkPt(x, y, 'front'));
/**
 * The rectus abdominis lies in a band RECT_T thick under the skin. The aponeurotic front of the wall (linea
 * alba, rectus sheath, aponeurosis of the external oblique) is one sheet APO_T thick APO_IN deeper than the
 * outer face of the muscles: it closes the wall under both recti, their tendinous intersections and the free
 * border of the external oblique, whose rounded edges end on it. (Thin plates side by side left slits
 * between them, and their rims thinned to nothing: ragged white strips and holes into the abdomen.)
 */
const RECT_T = 0.0105, APO_IN = 0.0024, APO_T = 0.0048;
const apoBand = (sk: SkinRegions): SdfNode => band(sk.trunk, INSET + APO_IN, INSET + APO_IN + APO_T);
/** Tendinous intersections of the rectus: height at the medial and at the lateral border. */
const INTERSECTIONS: [number, number][] = [[1.2040, 1.2120], [1.1480, 1.1430], [1.0800, 1.0880]];

function abdomen(P: Proj): { rectus: MPart; apo: MPart[]; deep: MPart[]; eo: MPart } {
  const em = INSET + EO_T / 2, am = INSET + APO_IN + APO_T / 2;
  // rectus abdominis (pubis → cartilages V–VII): one outline, the two muscles 2 cm apart over the navel and
  // 1 cm below it, its bellies parted by a groove down to the sheet along every tendinous intersection
  const rPoly = FRONT([0.0110, 1.285], [0.0850, 1.275], [0.0830, 1.200], [0.0765, 1.100], [0.0660, 1.000], [0.0500, 0.930], [0.0320, 0.884], [0.0045, 0.884], [0.0045, 1.050]);
  const rect = sheetPoly('musc_rectus_abdominis', rPoly.map((p) => P(p, INSET + RECT_T / 2)), skinN, { fb: [0, 1, 0] });
  const cuts = INTERSECTIONS.map(([y0, y1]) =>
    S.tube([0, 0.022, 0.040, 0.058, 0.092].map((x, i) => P(trunkPt(x, y0 + (y1 - y0) * [0.3, -0.3, 0.7, 0.4, 1][i], 'front'), 0.0040)), 0.0059));
  const rectus: MPart = { ...rect, geom: [S.subtract(S.inter(...rect.geom), S.union(...cuts), 0.0040)] };
  const semilunar = (y: number): V3 => trunkPt(0.090 - 0.035 * Math.max(0, (1.20 - y) / 0.30), y, 'front');
  // external oblique: a sheet in its own band from ribs V–XII to the iliac crest, with one free border: down
  // beside the semilunar line and round to the anterior superior iliac spine; its fibres down and medially
  const eoPoly: V3[] = [...FRONT([0.0840, 1.275], [0.0895, 1.130], [0.0925, 1.050], [0.0950, 1.018], [0.1025, 0.997]), [0.1160, 0.985, 0.066], [0.1450, 1.004, 0.012],
    [0.1420, 1.014, -0.044], [0.1490, 1.100, -0.030], [0.1540, 1.196, -0.024], [0.1520, 1.222, 0.024], [0.1310, 1.262, 0.068]];
  const eo = sheetPoly('musc_external_oblique', eoPoly.map((p) => P(p, em)), skinN, { fb: S.fan([-0.030, 0.800, 0.140]) });
  // the aponeurotic sheet: over the midline, up to the costal margin, under the free border of the external
  // oblique, down to the inguinal ligament; named by its parts on either side of the semilunar line
  const apoPoly = (q: V3[]): SdfNode => S.tag(S.inter(...sheetPoly('', q.map((p) => P(p, am)), skinN, { fb: EO_APO_FIBRES }).geom), APONEUROSIS);
  const sheath = apoPoly([...FRONT([-0.0030, 1.250], [0.0850, 1.225], [0.0980, 1.150], [0.1050, 1.050], [0.1080, 0.975], [0.0260, 0.8800], [-0.0030, 0.8800])]);
  const eoApo = apoPoly([...FRONT([0.0700, 1.150], [0.0980, 1.150], [0.1050, 1.050]), [0.1140, 0.968, 0.064], ...FRONT([0.0260, 0.8800])]);
  const sA = P(semilunar(1.12), am), sB = P(semilunar(0.92), am);
  let sn = norm(cross(sub(sB, sA), skinN(lerp(sA, sB, 0.5))));
  if (sn[0] < 0) sn = mul(sn, -1);
  const inguinal = tendon([P(ILIAC_CREST[0], 0.0090), P(lerp(ILIAC_CREST[0], [0.025, 0.8815, 0.0760], 0.5), 0.0092), P([0.0280, 0.8830, 0.0780], 0.0090)],
    0.0026, APONEUROSIS);
  // internal oblique and transversus abdominis (deep layers of the lateral wall)
  const io: SdfNode[] = [];
  const ta: SdfNode[] = [];
  for (let i = 0; i < 3; i++) {
    const y = 1.00 + 0.06 * i;
    const lat = trunkPt(0.135, y - 0.02, 'front'), med = add(semilunar(y + 0.05), [0.012, 0, 0]);
    io.push(fascicle(P, [lat, lerp(lat, med, 0.5), med], 0.0165, 0.042, 0.0065));
    // (its highest fascicle ends below the anterior ends of the 9th intercostal vessels)
    const y2 = y + (i === 2 ? 0.018 : 0.03);
    const lat2 = trunkPt(0.140, y2, 'front'), med2 = add(semilunar(y2), [0.018, 0, 0]);
    ta.push(fascicle(P, [lat2, lerp(lat2, med2, 0.5), med2], 0.0215, 0.042, 0.0045));
  }
  return {
    rectus,
    // (the sheath and the aponeurosis continue the fibres of the external oblique: down and medially)
    apo: [
      muscle('musc_rectus_sheath', [], { tendons: [sheath], tendonFb: EO_APO_FIBRES, labelParts: [halfSpace(sn, sA), S.plane([-1, 0, 0], -LINEA_HW)] }),
      muscle('musc_external_oblique', [], { tendons: [eoApo], tendonFb: EO_APO_FIBRES, labelParts: [halfSpace(mul(sn, -1), sA)] }),
      muscle('musc_inguinal_ligament', [], { tendons: [inguinal] }),
    ],
    // (the deep layers of the lateral wall, ≥ 13 mm under the skin)
    deep: [fan('musc_internal_oblique', io), fan('musc_transversus', ta)],
    eo,
  };
}

/** Fibres of the aponeurosis of the external oblique (left side): down, medially and a little forward. */
const EO_APO_FIBRES: V3 = [-0.55, -0.80, 0.20];
/** Half-width of the linea alba (its name; the sheet of the abdominal wall runs on under both recti). */
const LINEA_HW = 0.009;

/** Midline aponeuroses (not mirrored): the linea alba, in the band of the sheet of the abdominal wall. */
export function midlineTrunk(sk: SkinRegions): SdfNode[] {
  const { P } = skinProjector(sk.trunk);
  const at = (y: number) => P(trunkPt(0, y, 'front'), INSET + APO_IN + APO_T / 2);
  const ys = [1.245, 1.125, 1.005, 0.883];
  return assemble([muscle('musc_linea_alba', [], {
    tendons: ys.slice(1).map((y, i) => S.tag(S.box(lerp(at(ys[i]), at(y), 0.5), [LINEA_HW, (ys[i] - y) / 2 + 0.002, 0.009]), APONEUROSIS)),
    tendonFb: [0, 1, 0],
  })], { clip: apoBand(sk) });
}

// ───────────────────────── back ─────────────────────────

const bk = (x: number, y: number) => trunkPt(x, y, 'back');

/**
 * The superficial sheets of the back (trapezius, latissimus dorsi, infraspinatus, thoracolumbar fascia)
 * in one band under the skin, on the bed of the rib cage (`cage`).
 */
function backSheets(sk: SkinRegions, P: Proj, cor: { arm: Seg[]; chest: Seg[] }, cage: SdfNode): Group {
  // trapezius: occipital bone, nuchal ligament and spinous processes C7–T12 → clavicle, acromion, scapular spine
  const trapF: [V3[], number[]][] = [
    [[[0.014, 1.598, -0.085], [0.050, 1.520, -0.060], [0.120, 1.456, 0.016]], [0.026, 0.030]],
    [[[0.006, 1.550, -0.080], [0.075, 1.488, -0.055], [0.150, 1.458, -0.006]], [0.030, 0.032]],
    [[[0.004, 1.500, -0.085], [0.090, 1.468, -0.060], [0.163, 1.458, -0.030]], [0.034, 0.030]],
    [[bk(0.004, 1.455), [0.085, 1.445, -0.085], [0.145, 1.440, -0.062]], [0.040, 0.030]],
    [[bk(0.004, 1.405), bk(0.060, 1.412), [0.112, 1.420, -0.078]], [0.042, 0.030]],
    [[bk(0.004, 1.350), bk(0.050, 1.372), [0.086, 1.396, -0.090]], [0.040, 0.026]],
    [[bk(0.004, 1.290), bk(0.042, 1.335), [0.078, 1.390, -0.094]], [0.036, 0.022]],
    [[bk(0.004, 1.225), bk(0.034, 1.290), [0.072, 1.386, -0.097]], [0.030, 0.018]],
    [[bk(0.004, 1.165), bk(0.026, 1.245), [0.068, 1.383, -0.099]], [0.024, 0.014]],
  ];
  // trapezius and latissimus: sheets in one band under the skin; the ends of the rays stop short of the
  // bones they reach (clavicle, acromion, spine of the scapula) by their radius, and the latissimus lies
  // under the lower trapezius (its sheet yields to the trapezius' footprint)
  const bm = INSET + BACK_T / 2;
  const shorten = (pts: V3[], d: number): V3[] => {
    const a = pts[pts.length - 2], b = pts[pts.length - 1], L = Math.hypot(...sub(b, a));
    return [...pts.slice(0, -1), lerp(a, b, Math.max(0.3, 1 - d / L))];
  };
  // (radii wide enough that neighbouring rays overlap at the origin line, 4–6 cm apart there)
  const trapR = [0.0130, 0.0160, 0.0190, 0.0215, 0.0225, 0.0215, 0.0195, 0.0165, 0.0135];
  // (+ a ray along the origin line, external occipital protuberance → T12, so the sheet is closed there)
  const origin = [[0.004, 1.598, -0.086], [0.004, 1.500, -0.085], bk(0.004, 1.405), bk(0.004, 1.290), bk(0.004, 1.180)] as V3[];
  // (the closing ray along the origin line takes the fibres of a fan converging on the acromion:
  // descending above, transverse in the middle, ascending below)
  const trap = sheet('musc_trapezius', [...trapF.map(([pts], i) => shorten(pts, trapR[i] * 0.8).map((p) => P(p, bm))), origin.map((p) => P(p, bm))],
    [...trapR, 0.0120], { k: 0.020, rayFb: [...trapF.map(() => undefined), S.fan(SCAP.acromion)] });
  // the lower lateral border of the trapezius (its last ray, T12 → root of the spine of the scapula,
  // grown by the ray radius) as one plane: the sheets under its edge stop there
  const tA = P(bk(0.017, 1.157), bm), tB = P([0.081, 1.374, -0.098], bm);
  let tn = norm(cross(sub(tB, tA), skinN(lerp(tA, tB, 0.5))));
  if (dot(sub(P(bk(0, 1.30), bm), tA), tn) < 0) tn = mul(tn, -1);
  const trapEdge = halfSpace(tn, tA, GAP);
  // latissimus dorsi: from the thoracolumbar fascia (T7–sacrum), iliac crest and lower ribs → floor of
  // the intertubercular sulcus (its tendon runs deep in the axilla, under the teres major)
  // (outline: upper border over the inferior angle of the scapula, the posterior axillary fold, the
  // free lateral border down the side of the trunk, the iliac crest, the lateral edge of the fascia)
  // (its medial border 8 mm over the thoracolumbar fascia, whose plates thin to nothing at their rims:
  // along the border a slit opened through both down to the ribs)
  const latPoly: V3[] = [bk(0.034, 1.305), bk(0.112, 1.302), [0.150, 1.300, -0.062], [0.162, 1.255, -0.024], [0.158, 1.120, -0.014],
    [0.146, 1.034, -0.036], bk(0.096, 1.012)];
  // (its fibres converge on the floor of the intertubercular sulcus)
  const lat = sheetPoly('musc_latissimus', latPoly.map((p) => P(p, bm)), skinN, { extra: [trapEdge], fb: S.fan(fanApex(HUM.sulcus, latPoly, 0.030)) });
  // infraspinatus: infraspinous fossa → greater tubercle (between the spine of the scapula, the teres
  // muscles and the latissimus; its lateral end under the deltoid; from the medial border of the blade,
  // where the trapezius does not cover it)
  const isPoly: V3[] = [bk(0.066, 1.390), [0.148, 1.434, -0.058], [0.172, 1.396, -0.036], [0.150, 1.318, -0.058], bk(0.100, 1.262), bk(0.070, 1.284), bk(0.062, 1.330)];
  // (not in front of the plane of the blade within 15 mm of its borders: the band under the skin turns
  // forward round the lateral border, where the sheet reached the ribs between the blade and the serratus)
  const infra = sheetPoly('musc_infraspinatus', isPoly.map((p) => P(p, bm)), skinN, {
    extra: [trapEdge, S.neg(scapulaCostal(0.030, 0.015, BLADE_H - 0.0009))], fb: S.fan(fanApex(HUM.greaterTubercle, isPoly, 0.020)) });
  // thoracolumbar fascia: the aponeurotic origin of the latissimus over the lumbar back
  // (plates centred in the band of the sheets and thicker than it, so the band clip gives the fascia its
  // flat, skin-parallel faces and the plates' tapering ellipsoid rims show only at its outline: thin
  // 3.4 mm plates tapered to nothing over most of their overlaps, which the mesher broke into ragged
  // strips with gaps. Six rows: a 80 mm chord sags < 2 mm on the curved back, within the 3.75 mm the
  // plate keeps on either side of the band)
  const plates: SdfNode[] = [];
  // (it reaches from the spinous processes to the medial edge of the latissimus' fleshy part; below the
  // latissimus it widens to the iliac crest, then narrows to the sacrum)
  const latBorder = (y: number) => 0.042 + (0.062 * (1.305 - y)) / 0.293;
  // (the tapered rim of the outer plates reaches well under the border of the latissimus: over the last rib
  // its bed leaves the sheet so thin there that it tore into a row of holes)
  const EDGE: [number, number][] = [[1.300, latBorder(1.300) + 0.0070], [1.030, latBorder(1.030) + 0.0070], [1.000, 0.112], [0.940, 0.050]];
  const edge = (y: number) => {
    for (let i = 1; i < EDGE.length; i++) {
      const [ya, xa] = EDGE[i - 1], [yb, xb] = EDGE[i];
      if (y >= yb) return xa + ((xb - xa) * (ya - y)) / (ya - yb);
    }
    return EDGE[EDGE.length - 1][1];
  };
  const TLF_T = 0.024;
  for (const [y0, y1] of [[1.300, 1.240], [1.240, 1.180], [1.180, 1.120], [1.120, 1.060], [1.060, 1.000], [1.000, 0.940]]) {
    for (const f of [1 / 6, 1 / 2, 5 / 6]) {
      // three columns between the midline (the two sides overlap there) and the edge
      const x0 = -0.003;
      const xa = x0 + f * (edge(y0) - x0), xb = x0 + f * (edge(y1) - x0);
      const w = ((edge((y0 + y1) / 2) - x0) / 3) + 0.012;
      // (the plates overlap their neighbours by ≈ 1 cm across and 2 cm along)
      const a0 = bk(xa, y0), b0 = bk(xb, y1), e = mul(norm(sub(b0, a0)), 0.010);
      const a = P(sub(a0, e), bm), b = P(add(b0, e), bm);
      plates.push(flatTendon(a, b, w, TLF_T, skinN(lerp(a, b, 0.5)), APONEUROSIS));
    }
  }
  // (a smooth union fills the pits where the tapered corners of four plates meet)
  const tlf = [S.tag(S.smooth(0.008, ...plates), APONEUROSIS)];
  const canal = spinalCanalSegs();
  // (the diaphragm ends at y ≈ 1.11 at the back: below it its keep-out only left a skin of the fascia, with
  // holes over the spinous processes and beside them)
  const diaphragm = S.subtract(backDiaphragmKeepout(), S.box([0, 1.062, -0.085], [0.105, 0.042, 0.032]), 0.004);
  // (the outer face of the fascia lies 0.8 mm under that of the band: where the latissimus and the
  // trapezius overlap it their surface is on top — coincident faces of two tissues broke into red and
  // white specks — and the fascia yields their names to them; it goes 2.5 mm deeper than they do, into the
  // erector spinae: under the scanned skin, which is slimmer, the bare band was thinner than a cell of the
  // overviews and tore)
  return {
    // (their names only within their band: the cores reach centimetres deeper and named the erector
    // spinae, the rhomboids and the intercostals under them)
    parts: [...[trap, lat, infra].map((p) => ({ ...p, labelParts: [...(p.labelParts ?? []), band(sk.trunk, INSET, INSET + BACK_T)] })), muscle('musc_thoracolumbar_fascia', [], { tendons: tlf, labelParts: [S.neg(envOf(lat)), S.neg(envOf(trap))], tendonFb: S.fan(fanApex(HUM.sulcus, latPoly, 0.030)) })],
    // (their floor: the bed of the rib cage and, over the scapula, the space on the costal side of the
    // blade from its costal face on — the sheets lie behind the blade, through the bone down to that face,
    // the subscapularis and the serratus in front of it)
    opts: { clip: band(sk.trunk, INSET, INSET + BACK_T), segs: [...cor.arm, ...canal], carve: [diaphragm], k: SHEET_K, tendonClip: band(sk.trunk, INSET + 0.0008, INSET + BACK_T + 0.0025), floor: S.union(cage, scapulaCostal(0.010, 0.003, BLADE_H - 0.0009)) },
  };
}

function back(sk: SkinRegions, P: Proj, cor: { arm: Seg[]; chest: Seg[] }, sheets: Group): SdfNode[] {
  const clip = skinClip(sk.trunk);
  // rhomboids (under the trapezius): spinous processes C7–T5 → medial border of the scapula
  const rhMin = fan('musc_rhomboid_minor', [fascicle(P, [bk(0.012, 1.460), [0.050, 1.430, -0.100], fixed(add(bladeAt(0.0700, 1.3950), mul(BLADE_N, 0.004)))], 0.0130, 0.022, 0.0065)]);
  const rhMaj = fan('musc_rhomboid_major', [1.425, 1.385, 1.345].map((y, i) =>
    fascicle(P, [bk(0.012, y), fixed(add(bladeAt(0.0700 + 0.007 * i, 1.360 - 0.035 * i), mul(BLADE_N, 0.004)))], 0.0130, 0.030, 0.0065)));
  // levator scapulae: transverse processes C1–C4 → superior angle of the scapula
  const c2 = VERTEBRAE[1].c, c4 = VERTEBRAE[3].c;
  const levator = muscle('musc_levator_scapulae', [S.smooth(0.004,
    roundSpindle([0.036, c2[1], c2[2] - 0.004], [0.050, 1.500, -0.048], 0.0075, 0.004),
    roundSpindle([0.034, c4[1], c4[2] - 0.006], [0.050, 1.500, -0.048], 0.0070, 0.004),
    roundSpindle([0.050, 1.500, -0.048], add(SCAP.superior, mul(BLADE_N, 0.002)), 0.0085, 0.004),
  )]);
  // erector spinae: three columns beside the spine (spinalis, longissimus, iliocostalis)
  const column = (x: (y: number) => number, ys: number[], depth: (y: number) => number, r: (y: number) => number) => {
    const pts = ys.map((y) => P(bk(x(y), y), depth(y)));
    return S.tube(pts, ys.map(r), { t: MUSCLE });
  };
  const spinalis = column(() => 0.011, [1.420, 1.330, 1.240, 1.150, 1.080], () => 0.0140, () => 0.0060);
  // (lumbar parts ≥ 7.5 mm under the trunk skin: the thoracolumbar fascia over them lies 6.6 mm deep)
  const longissimus = column((y) => 0.026 + 0.004 * Math.max(0, 1.10 - y) / 0.15, [1.450, 1.360, 1.260, 1.160, 1.060, 0.980, 0.940],
    (y) => (y < 1.15 ? 0.0210 : 0.0160), (y) => (y < 1.15 ? 0.0115 : y < 1.30 ? 0.0085 : 0.0065));
  const iliocostalis = column((y) => (y < 1.10 ? 0.050 : 0.058), [1.420, 1.330, 1.240, 1.150, 1.060, 0.990],
    (y) => (y < 1.15 ? 0.0200 : 0.0150), (y) => (y < 1.15 ? 0.0110 : 0.0075));
  const canal = spinalCanalSegs();
  const segs = [...cor.arm, ...cor.chest, ...canal];
  return [
    // superficial: the band of the sheets (it also keeps the thoracolumbar fascia under the skin)
    ...assemble(sheets.parts, sheets.opts),
    // erector spinae: under the sheets, ≥ 7 mm under the skin by construction (no skin clip); on the
    // bed of the rib cage and outside the intercostal muscles (the iliocostalis lies on the angles of the
    // ribs: its round column went through them and the intercostals, a row of blocks between the ribs
    // seen from the chest, and the longissimus by the tubercles)
    ...assemble([
      muscle('musc_spinalis', [spinalis]),
      muscle('musc_longissimus', [longissimus]),
      muscle('musc_iliocostalis', [iliocostalis]),
    ], { segs, carve: [backDiaphragmKeepout(), S.offset(intercostalFace(IC_INNER, IC_K), IC_T)], floor: ribCageKeepout() }),
    // rhomboids (they end on the medial border of the scapula, close under the skin) under the trapezius:
    // ≥ 1.5 mm under the outer face of its band (they reached it there, and the surface of the two muscles
    // broke into specks); the levator scapulae reaches the skin of the posterior triangle of the neck
    ...assemble([rhMin, rhMaj].map((p) => ({ ...p, labelParts: [...(p.labelParts ?? []), skinClip(sk.trunk, RHOMB_UNDER)] })), { clip: skinClip(sk.trunk, RHOMB_UNDER), segs }),
    ...assemble([levator], { clip, segs }),
  ];
}

/** The groups of trunk muscles that lie on the rib cage (and the projector they were laid with). */
function cageGroups(sk: SkinRegions, cor: { arm: Seg[]; chest: Seg[] }) {
  const proj = skinProjector(sk.full);
  skinN = proj.normal;
  const P = fixProj(proj.P);
  const cage = ribCageKeepout();
  return { P, cage, chest: chest(sk, P, cor, cage), sheets: backSheets(sk, P, cor, cage) };
}

/** The fleshy external oblique: a sheet in its band under the skin (as the pectoralis major: the intercostal nerves stay covered; only the two ends that touch its inner face get a notch there). */
const EO_OPTS = (sk: SkinRegions, cor: { leg: Seg[] }): AssembleOpts =>
  ({ clip: band(sk.trunk, INSET, INSET + EO_T), segs: [...cor.leg, ...NERVE_ENDS], carve: [diaphragmKeepout()], k: SHEET_K });

/** The ends of two intercostal nerves (nervous/nerves.ts) at the costal margin, against the inner faces of the oblique and the rectus. */
const NERVE_ENDS: Seg[] = [
  { a: [0.0900, 1.2386, 0.0841], b: [0.0840, 1.2361, 0.0884], r: 0.0022 },
  { a: [0.0830, 1.2664, 0.0850], b: [0.0795, 1.2650, 0.0873], r: 0.0022 },
];
/**
 * diaphragmKeepout() for the front of the abdominal wall: not below the costal margin, where the diaphragm lies
 * ≥ 2 cm behind it (the keep-out left ≤ 5 mm of rectus and sheet there, less than a cell of the overviews:
 * white flecks in the muscle).
 */
const frontDiaphragm = (): SdfNode => (frontDia ??= S.subtract(diaphragmKeepout(), S.box([0, 1.090, 0.100], [0.100, 0.066, 0.060]), 0.004));
let frontDia: SdfNode | null = null;
/** The rectus abdominis in its band under the skin; the aponeurotic sheet of the wall in its own, deeper one. */
const RECTUS_OPTS = (sk: SkinRegions, cor: { leg: Seg[] }): AssembleOpts =>
  ({ clip: band(sk.trunk, INSET, INSET + RECT_T), segs: [...cor.leg, ...NERVE_ENDS], carve: [frontDiaphragm()], k: 0.005 });
const APO_OPTS = (sk: SkinRegions, cor: { leg: Seg[] }): AssembleOpts => ({ clip: apoBand(sk), segs: cor.leg, carve: [frontDiaphragm()] });

/** All muscles of the left half of the trunk. */
export function trunkL(sk: SkinRegions, cor: { arm: Seg[]; leg: Seg[]; chest: Seg[] }): SdfNode[] {
  const { P, cage, chest: ch, sheets } = cageGroups(sk, cor);
  // chest wall under the pectoralis major and the serratus, and the abdominal wall: one group (one skin clip)
  const ab = abdomen(P);
  // (the intercostal nerves run in the costal grooves between the layers of the intercostal muscles:
  // the muscles of the chest wall cover them — no channels, which would open the intercostal spaces)
  const ic = externalIntercostals(costalMarginOver(ab, sk));
  const front = assemble([ic, ...ab.deep], { clip: skinClip(sk.trunk), segs: [...cor.arm, ...cor.leg], carve: [diaphragmKeepout()] });
  const rectus = assemble([namedOnBed(ab.rectus, cage)], RECTUS_OPTS(sk, cor));
  const apo = assemble(ab.apo, APO_OPTS(sk, cor));
  const eo = assemble([namedOnBed(ab.eo, cage)], EO_OPTS(sk, cor));
  const eoName = eoUnderBed(ab.eo, sk, ic);
  return [...assemble(ch.pec.parts, ch.pec.opts), ...assemble(ch.wall.parts, ch.wall.opts), ...front, ...rectus, ...apo, ...eo, ...(eoName ? [eoName] : []), ...back(sk, P, cor, sheets)];
}

/**
 * The external intercostals and the muscles of the anterolateral wall grouped with them in trunkL()
 * (rectus abdominis, rectus sheath, inguinal ligament, aponeurosis of the external oblique, internal
 * oblique, transversus) and the fleshy external oblique, each assembled alone exactly as in trunkL(): label → its geometry
 * (left side; fleshy part and tendons). For tests and tools; the module never builds these.
 */
export function wallMuscles(): Map<string, SdfNode> {
  const sk = skinRegions(), cor = corridors(), proj = skinProjector(sk.full);
  skinN = proj.normal;
  const ab = abdomen(fixProj(proj.P));
  const out = new Map<string, SdfNode>();
  // (the geometry only: not the label copies, `lo`)
  const put = (label: string, all: SdfNode[]) => {
    const n = all.filter((x) => !(x as { lo?: boolean }).lo);
    if (n.length) out.set(label, n.length === 1 ? n[0] : S.union(...n));
  };
  for (const p of [externalIntercostals(costalMarginOver(ab, sk)), ...ab.deep]) put(p.label, assemble([p], { clip: skinClip(sk.trunk), segs: [...cor.arm, ...cor.leg], carve: [diaphragmKeepout()] }));
  put(ab.rectus.label, assemble([ab.rectus], RECTUS_OPTS(sk, cor)));
  for (const p of ab.apo) put(p.label, assemble([p], APO_OPTS(sk, cor)));
  put('musc_external_oblique_fleshy', assemble([ab.eo], EO_OPTS(sk, cor)));
  return out;
}

/**
 * The muscles of the trunk that lie on the rib cage (pectoralis major and minor, subclavius, serratus
 * anterior, latissimus dorsi, trapezius, infraspinatus), each assembled alone exactly as in trunkL():
 * label → its fleshy geometry (left side). For tests and tools; the module never builds these.
 */
export function cageMuscles(): Map<string, SdfNode> {
  const { chest: ch, sheets } = cageGroups(skinRegions(), corridors());
  const out = new Map<string, SdfNode>();
  for (const g of [ch.pec, ch.wall, sheets]) {
    for (const p of g.parts) {
      if (!p.geom.length) continue;
      const a = assemble([p], g.opts)[0], prev = out.get(p.label);
      out.set(p.label, prev ? S.union(prev, a) : a);
    }
  }
  return out;
}

