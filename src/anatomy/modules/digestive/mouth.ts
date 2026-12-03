/**
 * Mouth: oral fissure (slit between the lips), vestibule, oral cavity proper (vaulted palate,
 * floor with the tongue), fauces and the short passage that overlaps the respiratory oropharynx.
 * Solids: 32 teeth (skeleton), gingiva (organs), tongue (organs).
 *
 * Because every lumen carves all solid layers and is lined by a body-layer wall, the structures
 * that face the oral cavity (teeth, gums, tongue) are SUBTRACTED from the lumen volume with their
 * own tissue/label: the lumen surface then coincides exactly with the solid's surface and carries
 * the same tissue, so the wall and the solid render identically there.
 */
import type { SdfNode, V3, M3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { add, sub, mul, dot, cross, norm, lerp, catmullRom, catmullRomRadii, frame, frameZ } from '../../../sdf/math';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { arcLengths, pointAt, tangentAt, toWorld, halfSpace } from './util';
import { MOUTH as MOUTH0, UPPER_ARCH as UPPER_ARCH0, LOWER_ARCH as LOWER_ARCH0, LOWER_CREST_R, PHARYNX_PROXY } from './layout';
import { DIGESTIVE } from '../../landmarks';
import { PHARYNX } from '../respiratory/pharynx';

// ───────────────────────── oral complex lift ─────────────────────────
/*
 * Face proportions: with the layout of layout.ts the stomion lay 37 mm below the subnasale (real
 * upper lip ≈ 20–23 mm) and the nasal floor 13 mm below the nostrils (the alar base is level
 * with it in reality). The whole oral complex — dental arches with the teeth and gums, alveolar processes,
 * palate, oral cavity proper with the vestibule and the oral fissure, and the oral part of the
 * tongue — is therefore built in the layout frame and lifted by ORAL_LIFT as one rigid block
 * (skeleton/skull.ts lifts the alveolar processes, the hard palate and the mandible by the same
 * amount; body/head.ts places the lips at HEAD.mouthCenter, which already includes it). The
 * fauces, the back of the tongue and the soft palate (respiratory/pharynx.ts PHARYNX) connect the
 * lifted cavity to the unchanged oropharynx.
 */
export const ORAL_LIFT = 0.012;
const lifted = (n: SdfNode): SdfNode => S.translate(n, [0, ORAL_LIFT, 0]);

// ───────────────────────── dental arches behind the lips ─────────────────────────
/*
 * Face pass: with the arches of layout.ts the incisors stood only ~8 mm behind the front of the
 * lips and their edges reached into the lip gap, so they showed through the slightly open mouth.
 * The arches are set back here by up to 5 mm at the incisors (tapering to 0 at the maxillary
 * tuberosity / retromolar region); the lower front is lowered by up to 2.2 mm (the jaw is a little
 * open: ≈ 11 mm between the incisal edges, enough to fly through; a wider opening made the lower
 * face too long) and the upper front raised by 1.6 mm, so at rest the lips cover the teeth (≈ 2.7 mm
 * behind each lip edge) and only a dark gap shows between them. skeleton/skull.ts carries the same arches (UPPER_ALVEOLAR / MANDIBLE_CREST,
 * generated with these functions) — keep both in sync.
 */
const sstep = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
/** Backward shift of the arch at depth z (m). */
export const archSetback = (z: number) => 0.005 * sstep(0.022, 0.075, z);
/** Upward shift of the upper front teeth / alveolar process at (set-back) depth z. */
export const upperRaise = (z: number) => 0.0016 * sstep(0.045, 0.072, z);
/** Downward shift (negative) of the lower front teeth / alveolar crest at (set-back) depth z. */
export const lowerDrop = (z: number) => -0.0022 * sstep(0.026, 0.068, z);
/** Arch control point after the set-back. */
export function setBackArch(p: V3, upper: boolean): V3 {
  const z = p[2] - archSetback(p[2]);
  return [p[0], p[1] + (upper ? upperRaise(z) : lowerDrop(z)), z];
}
const UPPER_ARCH = UPPER_ARCH0.map((p) => setBackArch(p, true));
const LOWER_ARCH = LOWER_ARCH0.map((p) => setBackArch(p, false));
/** Alveolar process radius along the upper arch control points (thinner at the incisors). */
export const UPPER_ALVEOLAR_RS = [0.0054, 0.0055, 0.0058, 0.0060, 0.0062, 0.0062, 0.0062, 0.0062];
/** Oral cavity volumes set back with the arches (palatal vault, floor). */
const MOUTH = {
  ...MOUTH0,
  vault: { c: [0, MOUTH0.vault.c[1], MOUTH0.vault.c[2] - 0.003] as V3, r: MOUTH0.vault.r },
  floor: { c: [0, MOUTH0.floor.c[1], MOUTH0.floor.c[2] - 0.003] as V3, r: MOUTH0.floor.r },
  upperIncisalY: MOUTH0.upperIncisalY + 0.0016,
  lowerIncisalY: MOUTH0.lowerIncisalY - 0.0028,
};
/**
 * Faucial isthmus and the link into the oropharynx in the TRUE frame (not lifted): under the
 * sloping soft palate, above the back of the tongue; the link overlaps the respiratory oropharynx.
 */
const FAUCES = {
  isthmus: { c: DIGESTIVE.fauces, r: [0.0150, 0.0112, 0.0135] as V3 },
  link: { c: [0, 1.5530, 0.0168] as V3, r: [0.0125, 0.0088, 0.0060] as V3 },
};
/** Soft palate + uvula keep-out: the respiratory module's own geometry. */
const PALATE_PROXY = { softPalate: PHARYNX.softPalate, uvula: PHARYNX.uvula };

type Kind = 'incisor' | 'canine' | 'premolar' | 'molar';
interface ToothSpec {
  kind: Kind;
  /** mesiodistal width, labio-lingual thickness, crown height, root length (m) */
  w: number; t: number; h: number; root: number;
  /** labial inclination of the crown axis (tan of the angle) */
  tilt: number;
  /** y of the incisal edge / cusp tips */
  tip: number;
  cusps?: number;
}

const UPPER_TEETH: ToothSpec[] = [
  { kind: 'incisor', w: 0.0075, t: 0.0062, h: 0.0092, root: 0.0092, tilt: 0.22, tip: 1.5560 },
  { kind: 'incisor', w: 0.0058, t: 0.0054, h: 0.0080, root: 0.0086, tilt: 0.18, tip: 1.5562 },
  { kind: 'canine', w: 0.0067, t: 0.0070, h: 0.0090, root: 0.0100, tilt: 0.10, tip: 1.5557 },
  { kind: 'premolar', w: 0.0062, t: 0.0078, h: 0.0072, root: 0.0086, tilt: 0.05, tip: 1.5556 },
  { kind: 'premolar', w: 0.0058, t: 0.0078, h: 0.0068, root: 0.0084, tilt: 0.04, tip: 1.5555 },
  { kind: 'molar', w: 0.0090, t: 0.0096, h: 0.0062, root: 0.0078, tilt: 0.0, tip: 1.5553, cusps: 4 },
  { kind: 'molar', w: 0.0080, t: 0.0092, h: 0.0060, root: 0.0072, tilt: -0.02, tip: MOUTH.upperMolarY + 0.0002, cusps: 4 },
  { kind: 'molar', w: 0.0072, t: 0.0088, h: 0.0056, root: 0.0064, tilt: -0.04, tip: MOUTH.upperMolarY, cusps: 4 },
];

const LOWER_TEETH: ToothSpec[] = [
  { kind: 'incisor', w: 0.0046, t: 0.0052, h: 0.0080, root: 0.0085, tilt: 0.25, tip: 1.5496 },
  { kind: 'incisor', w: 0.0050, t: 0.0055, h: 0.0082, root: 0.0088, tilt: 0.22, tip: 1.5497 },
  { kind: 'canine', w: 0.0060, t: 0.0068, h: 0.0092, root: 0.0100, tilt: 0.10, tip: 1.5500 },
  { kind: 'premolar', w: 0.0061, t: 0.0068, h: 0.0072, root: 0.0088, tilt: 0.03, tip: 1.5503 },
  { kind: 'premolar', w: 0.0062, t: 0.0071, h: 0.0070, root: 0.0088, tilt: 0.0, tip: 1.5506 },
  { kind: 'molar', w: 0.0097, t: 0.0092, h: 0.0066, root: 0.0082, tilt: -0.06, tip: 1.5509, cusps: 5 },
  { kind: 'molar', w: 0.0090, t: 0.0088, h: 0.0064, root: 0.0078, tilt: -0.08, tip: 1.5512, cusps: 4 },
  { kind: 'molar', w: 0.0086, t: 0.0085, h: 0.0060, root: 0.0068, tilt: -0.10, tip: MOUTH.lowerMolarY, cusps: 4 },
];

const LABEL: Record<Kind, string> = {
  incisor: 'dig_incisor', canine: 'dig_canine', premolar: 'dig_premolar', molar: 'dig_molar',
};

/** Smooth arch curve (left half) with arc-length parametrisation. */
function archCurve(ctrl: V3[]) {
  const pts = catmullRom(ctrl.map((p) => [p[0], 0, p[2]] as V3), 8);
  const cum = arcLengths(pts);
  const ys = catmullRom(ctrl, 8).map((p) => p[1]);
  return {
    pts, cum, length: cum[cum.length - 1],
    at(s: number): V3 { return pointAt(pts, cum, s); },
    yAt(s: number): number {
      const i = Math.max(0, Math.min(ys.length - 1, Math.round((s / cum[cum.length - 1]) * (ys.length - 1))));
      return ys[i];
    },
    tangent(s: number): V3 {
      const t = tangentAt(pts, cum, Math.max(0.0005, s), 0.0008);
      return norm([t[0], 0, t[2]]);
    },
    /** outward (labial / buccal) horizontal normal */
    normal(s: number): V3 { return norm(cross(this.tangent(s), [0, 1, 0])); },
  };
}
type Arch = ReturnType<typeof archCurve>;

interface PlacedTooth { spec: ToothSpec; C: V3; m: M3; axis: V3; labial: V3; s: number }

/** Place teeth of one quadrant (left side) along an arch. */
function placeTeeth(arch: Arch, specs: ToothSpec[], upper: boolean): PlacedTooth[] {
  const out: PlacedTooth[] = [];
  let s = 0.0002;
  for (const sp of specs) {
    const step = sp.w * 0.97;
    const sc = s + step / 2;
    s += step;
    const P = arch.at(sc);
    const nrm = arch.normal(sc);
    const axis = norm(add([0, upper ? -1 : 1, 0], mul(nrm, sp.tilt)));
    // incisal edges follow the raised / lowered front of the arch (incisors 0.6 mm extra down)
    const tip = sp.tip + (upper ? upperRaise(P[2]) : lowerDrop(P[2]) - (sp.kind === 'incisor' ? 0.0006 : 0));
    const C: V3 = [P[0], tip - axis[1] * sp.h, P[2]];
    const ez = norm(sub(nrm, mul(axis, dot(nrm, axis))));
    const ex = cross(axis, ez);
    out.push({ spec: sp, C, m: frame(ex, axis, ez), axis, labial: ez, s: sc });
  }
  return out;
}

/** Plane in tooth-local coordinates: outward normal n (local), through local point p. */
function localPlane(T: PlacedTooth, n: V3, p: V3): SdfNode {
  const nw = toWorld([0, 0, 0], T.m, n);
  return halfSpace(nw, toWorld(T.C, T.m, p));
}

function toothNode(T: PlacedTooth, upper: boolean): SdfNode {
  const { w, t, h, root, kind } = T.spec;
  const W = (l: V3) => toWorld(T.C, T.m, l);
  const m = T.m;
  const rootR = 0.34 * Math.min(w, t);
  const rootCone = (dx: number, dz: number, r0: number, spread: number) =>
    S.cone(W([dx, 0.12 * h, dz]), W([dx * (1 + spread), -root, dz * (1 + spread)]), r0, 0.0006);
  let crown: SdfNode;
  let roots: SdfNode[];
  switch (kind) {
    case 'incisor': {
      const body = S.ellipsoid(W([0, 0.62 * h, 0]), [0.54 * w, 0.95 * h, 0.62 * t], { m });
      const lab = localPlane(T, norm([0, 0.38 * t, 0.75 * h]), [0, 0.25 * h, 0.5 * t]);
      const lin = localPlane(T, norm([0, 0.40 * t, -0.75 * h]), [0, 0.25 * h, -0.5 * t]);
      const edge = localPlane(T, [0, 1, 0], [0, h, 0]);
      crown = S.smoothInter(0.0005, body, lab, lin, edge);
      roots = [rootCone(0, 0, rootR, 0)];
      break;
    }
    case 'canine': {
      const body = S.ellipsoid(W([0, 0.42 * h, 0]), [0.50 * w, 0.62 * h, 0.52 * t], { m });
      const cusp = S.cone(W([0, 0.50 * h, 0.02 * t]), W([0, h - 0.0008, 0.06 * t]), 0.40 * w, 0.0008);
      crown = S.smooth(0.0012, body, cusp);
      roots = [rootCone(0, 0, rootR, 0)];
      break;
    }
    case 'premolar': {
      const body = S.smoothInter(0.0006,
        S.ellipsoid(W([0, 0.45 * h, 0]), [0.52 * w, 0.62 * h, 0.52 * t], { m }),
        localPlane(T, [0, 1, 0], [0, 0.80 * h, 0]));
      const rc = 0.20 * t;
      crown = S.smooth(0.0010, body,
        S.sphere(W([0, h - rc, 0.20 * t]), rc),
        S.sphere(W([0, h - rc - 0.0004, -0.20 * t]), 0.92 * rc));
      roots = [rootCone(0, 0, rootR, 0)];
      break;
    }
    case 'molar': {
      const body = S.box(W([0, 0.40 * h, 0]), [0.47 * w, 0.40 * h, 0.45 * t], { m, round: 0.0016 });
      const rc = 0.21 * Math.min(w, t);
      const cusps: SdfNode[] = [];
      if ((T.spec.cusps ?? 4) === 5) {
        for (const fx of [-0.30, 0, 0.30]) cusps.push(S.sphere(W([fx * w, h - rc * 0.9, 0.21 * t]), rc * 0.9));
        for (const fx of [-0.22, 0.22]) cusps.push(S.sphere(W([fx * w, h - rc - 0.0003, -0.21 * t]), rc));
      } else {
        for (const fx of [-0.23, 0.23]) for (const fz of [-0.21, 0.21])
          cusps.push(S.sphere(W([fx * w, h - rc - (fz < 0 ? 0.0003 : 0), fz * t]), rc));
      }
      crown = S.smooth(0.0012, body, ...cusps);
      const rr = 0.20 * Math.min(w, t);
      roots = upper
        ? [rootCone(0.25 * w, 0.24 * t, rr, 0.25), rootCone(-0.25 * w, 0.24 * t, rr, 0.25), rootCone(0, -0.28 * t, rr * 1.1, 0.25)]
        : [rootCone(0.28 * w, 0, rr * 1.1, 0.15), rootCone(-0.28 * w, 0, rr * 1.1, 0.15)];
      break;
    }
  }
  return S.tag(S.union(crown, ...roots), 'tooth', LABEL[kind]);
}

/** Gingival collar around a tooth neck. */
function collar(T: PlacedTooth): SdfNode {
  const { w, t } = T.spec;
  return S.ellipsoid(toWorld(T.C, T.m, [0, -0.0008, 0]), [0.5 * w + 0.0004, 0.0028, 0.5 * t + 0.0011], { m: T.m });
}

/** Interdental papilla between two neighbouring teeth. */
function papilla(a: PlacedTooth, b: PlacedTooth): SdfNode {
  const axis = norm(add(a.axis, b.axis));
  const lab = norm(add(a.labial, b.labial));
  const c = add(lerp(a.C, b.C, 0.5), mul(axis, 0.0014));
  const ez = norm(sub(lab, mul(axis, dot(lab, axis))));
  const m = frame(cross(axis, ez), axis, ez);
  return S.ellipsoid(c, [0.0017, 0.0030, 0.5 * Math.min(a.spec.t, b.spec.t) + 0.0006], { m });
}

/** Full horseshoe tube along an arch (left half control points mirrored to the right). */
function horseshoe(ctrl: V3[], r: number | number[], o: { t: string; l: string }): SdfNode {
  const left = catmullRom(ctrl, 4);
  const right = left.slice(1).map((p) => [-p[0], p[1], p[2]] as V3).reverse();
  if (typeof r === 'number') return S.tube([...right, ...left], r, o);
  const rl = catmullRomRadii(r, 4);
  return S.tube([...right, ...left], [...rl.slice(1).reverse(), ...rl], o);
}

/** Band of oriented ellipsoids following an arch (vestibule, occlusal gap). */
function archBand(
  arch: Arch, s0: number, s1: number, step: number,
  f: (u: number, s: number) => { rIn: number; rOut: number; yBot: number; yTop: number; along: number },
  o: { t: string; l: string },
): SdfNode[] {
  const out: SdfNode[] = [];
  const n = Math.max(1, Math.round((s1 - s0) / step));
  for (let i = 0; i <= n; i++) {
    const s = s0 + ((s1 - s0) * i) / n;
    const u = (s - s0) / (s1 - s0 || 1);
    const q = f(u, s);
    const P = arch.at(s), tg = arch.tangent(s), nr = arch.normal(s);
    const cn = (q.rIn + q.rOut) / 2;
    const c: V3 = [P[0] + nr[0] * cn, (q.yBot + q.yTop) / 2, P[2] + nr[2] * cn];
    out.push(S.ellipsoid(c, [q.along, (q.yTop - q.yBot) / 2, (q.rOut - q.rIn) / 2], { m: frame(tg, [0, 1, 0], nr), ...o }));
  }
  return out;
}

/** Height of the top surface of a compiled solid at (x, z) by bisection (for placing papillae). */
function topY(root: ReturnType<typeof compile>, x: number, z: number, y0: number, y1: number): number {
  // scan down from y1 to the first inside sample, then bisect
  let hi = y1, lo = y1;
  while (lo > y0 && evalD(root, x, lo, z) > 0) { hi = lo; lo -= 0.0008; }
  if (lo <= y0) return y0;
  for (let i = 0; i < 30; i++) {
    const m = (lo + hi) / 2;
    if (evalD(root, x, m, z) < 0) lo = m; else hi = m;
  }
  return lo;
}

const RES = { tissue: () => 0, label: () => 0 };
const mixN = (a: number, b: number, u: number) => a + (b - a) * u;
const mirrorTooth = (t: PlacedTooth): PlacedTooth => ({
  ...t,
  C: [-t.C[0], t.C[1], t.C[2]],
  axis: [-t.axis[0], t.axis[1], t.axis[2]],
  labial: [-t.labial[0], t.labial[1], t.labial[2]],
});

function tongue(): { solid: SdfNode; body: SdfNode } {
  const T = { t: 'tongue', l: 'dig_tongue' };
  // the tongue follows the set-back, slightly lowered lower arch (apex stays behind the incisors);
  // its oral part rises with the oral complex (ORAL_LIFT), the back less: it slopes down to the
  // unchanged oropharynx, vallecula and hyoid
  const zb = (z: number) => z - archSetback(z);
  const L = ORAL_LIFT;
  const up = (c: V3, k = 1): V3 => [c[0], c[1] + k * L, c[2]];
  const mv = (c: V3): V3 => up([c[0], c[1] + lowerDrop(zb(c[2])), zb(c[2])]);
  const raw = S.smooth(0.006,
    // apex resting behind the lower incisors (front ≈ 1 mm behind their lingual surfaces)
    S.ellipsoid(up([0, 1.5385, 0.0640]), [0.0120, 0.0040, 0.0060], T),
    // oral (anterior two-thirds) part
    S.ellipsoid(up([0, 1.5355, 0.0545]), [0.0200, 0.0080, 0.0160], T),
    S.ellipsoid(mv([0, 1.5355, 0.0460]), [0.0222, 0.0110, 0.0175], T),
    // dorsum curving back towards the oropharynx (behind the arches: not set back)
    S.ellipsoid(up([0, 1.5345, 0.0335], 0.8), [0.0180, 0.0085, 0.0090], T),
    // root (pharyngeal part) descending to the hyoid (keeps clear of the larynx corridor)
    S.ellipsoid(up([0, 1.5240, 0.0420], 0.6), [0.0165, 0.0110, 0.0110], T),
  );
  const C = compile(raw, RES);
  // circumvallate papillae: a V-shaped row in front of the sulcus terminalis
  const papillae: SdfNode[] = [];
  const vPts: [number, number][] = [[0, 0.0318], [0.0042, 0.0336], [0.0083, 0.0356], [0.0120, 0.0378]];
  for (const [x, z0] of vPts) for (const sx of x === 0 ? [1] : [1, -1]) {
    const z = zb(z0);
    const y = topY(C, sx * x, z, 1.520, 1.580);
    papillae.push(S.sphere([sx * x, y + 0.0002, z], 0.0011, T));
  }
  // median sulcus on the dorsum
  const zs0 = zb(0.072), zs1 = zb(0.042);
  const sulcus = S.capsule([0, topY(C, 0, zs0, 1.52, 1.58) + 0.0006, zs0], [0, topY(C, 0, zs1, 1.52, 1.58) + 0.0006, zs1], 0.0011, T);
  const body = S.subtract(S.smooth(0.0008, raw, ...papillae), sulcus, 0.0008);
  // keep clear of the respiratory pharynx lumen (oropharynx, vallecula, laryngopharynx)
  const P = PHARYNX_PROXY;
  const keepOut = S.offset(S.union(
    S.box(P.oropharynx.c, P.oropharynx.h, { round: P.oropharynx.round }),
    S.ellipsoid(P.vallecula.c, P.vallecula.r),
    S.box(P.laryngopharynx.c, P.laryngopharynx.h, { round: P.laryngopharynx.round }),
  ), 0.0012);
  const solid = S.tag(S.subtract(body, keepOut, 0.001), 'tongue', 'dig_tongue');
  return { solid, body: solid };
}

/** Transverse palatine folds, incisive papilla and median raphe on the anterior palate. */
function palatalRugae(): SdfNode[] {
  const V = MOUTH.vault;
  const roof = (x: number, z: number) => {
    const k = 1 - (x / V.r[0]) ** 2 - ((z - V.c[2]) / V.r[2]) ** 2;
    return V.c[1] + V.r[1] * Math.sqrt(Math.max(0, k));
  };
  const o = { t: 'oral_mucosa', l: 'dig_hard_palate' };
  const out: SdfNode[] = [];
  const rows: [number, number, number][] = [[0.0790, 0.0020, 0.0105], [0.0745, 0.0022, 0.0125], [0.0700, 0.0025, 0.0140]];
  for (const [z0, x0, x1] of rows) for (const s of [1, -1]) {
    const z = z0 - archSetback(z0);
    const a: V3 = [s * x0, roof(x0, z) - 0.0002, z + 0.0006];
    const m: V3 = [s * (x0 + x1) / 2, roof((x0 + x1) / 2, z - 0.0012) - 0.0002, z - 0.0012];
    const b: V3 = [s * x1, roof(x1, z - 0.0004) - 0.0002, z - 0.0004];
    out.push(S.tube([a, m, b], [0.0008, 0.0010, 0.0007], { ...o, smooth: 3 }));
  }
  const zi = 0.0815 - archSetback(0.0815), zr0 = 0.077 - archSetback(0.077), zr1 = 0.045 - archSetback(0.045);
  out.push(S.ellipsoid([0, roof(0, zi) - 0.0003, zi], [0.0018, 0.0012, 0.0024], o));
  out.push(S.capsule([0, roof(0, zr0) - 0.0002, zr0], [0, roof(0, zr1) - 0.0002, zr1], 0.0006, o));
  return out;
}

export interface MouthParts {
  lumen: SdfNode;
  teeth: SdfNode;
  gums: SdfNode;
  tongue: SdfNode;
}

export function buildMouth(): MouthParts {
  const ua = archCurve(UPPER_ARCH);
  const la = archCurve(LOWER_ARCH);
  const upper = placeTeeth(ua, UPPER_TEETH, true);
  const lower = placeTeeth(la, LOWER_TEETH, false);

  // ── teeth (left quadrants authored, mirrored) ──
  const teethL = S.union(...upper.map((t) => toothNode(t, true)), ...lower.map((t) => toothNode(t, false)));
  const teeth = lifted(S.bilateral(teethL));

  // ── gingiva ──
  const G = { t: 'gum', l: 'dig_gum' };
  const gumParts: SdfNode[] = [];
  for (const q of [upper, lower]) {
    q.forEach((t, i) => {
      gumParts.push(collar(t));
      if (i + 1 < q.length) gumParts.push(papilla(t, q[i + 1]));
    });
  }
  const midPapillae = S.tag(S.union(
    papilla(upper[0], mirrorTooth(upper[0])),
    papilla(lower[0], mirrorTooth(lower[0])),
  ), G.t, G.l);
  const gums = lifted(S.union(S.tag(S.bilateral(S.smooth(0.0008, ...gumParts)), G.t, G.l), midPapillae));
  // alveolar ridges covered by mucosa (they enclose the skeleton's alveolar bone with ≥ 1 mm)
  const ridges = lifted(S.union(
    horseshoe(UPPER_ARCH, UPPER_ALVEOLAR_RS.map((r) => r + 0.0010), G),
    horseshoe(LOWER_ARCH, LOWER_CREST_R + 0.0010, G),
  ));

  const tg = tongue();

  // ── cavity volume (before removing the structures that face it) ──
  const OM = (l: string) => ({ t: 'oral_mucosa', l });
  const occMid = (u: number) => mixN((MOUTH.upperIncisalY + MOUTH.lowerIncisalY) / 2, (MOUTH.upperMolarY + MOUTH.lowerMolarY) / 2, u);
  const sEnd = 0.058;
  const upperVest = archBand(ua, 0.0, sEnd, 0.0045, (u, s) => ({
    rIn: mixN(0.0021, 0.0040, u),
    rOut: mixN(0.0094, 0.0094, u),
    yBot: occMid(u) - 0.0015,
    yTop: mixN(1.5735, 1.5700, u) + upperRaise(ua.at(s)[2]),
    along: 0.0046,
  }), OM('dig_vestibule'));
  const lowerVest = archBand(la, 0.0, sEnd - 0.002, 0.0045, (u, s) => ({
    rIn: mixN(0.0016, 0.0034, u),
    rOut: mixN(0.0086, 0.0092, u),
    yBot: mixN(1.5418, 1.5385, u) + lowerDrop(la.at(s)[2]),
    yTop: occMid(u) + 0.0015,
    along: 0.0046,
  }), OM('dig_vestibule'));
  const occlusal = archBand(ua, 0.0, sEnd, 0.0045, (u) => ({
    rIn: -0.0085, rOut: 0.0094,
    yBot: occMid(u) - 0.0030, yTop: occMid(u) + 0.0030,
    along: 0.0048,
  }), OM('dig_oral_cavity'));
  const mirrorBand = (parts: SdfNode[]) => S.bilateral(S.union(...parts));

  // oral fissure between the lips (5.4 mm open at the midline, ±17 mm wide: matches body/head.ts;
  // layout frame: centre ORAL_LIFT below HEAD.mouthCenter)
  const slit = S.ellipsoid([0, 1.5522, 0.0880], [0.0165, 0.0027, 0.0190], OM('dig_mouth_opening'));
  const proper = lifted(S.smooth(0.0025,
    slit,
    S.ellipsoid(MOUTH.vault.c, MOUTH.vault.r, OM('dig_oral_cavity')),
    S.ellipsoid(MOUTH.floor.c, MOUTH.floor.r, OM('dig_oral_cavity')),
    mirrorBand(occlusal),
    mirrorBand(upperVest),
    mirrorBand(lowerVest),
  ));
  const cav = S.smooth(0.0025,
    proper,
    S.ellipsoid(FAUCES.isthmus.c, FAUCES.isthmus.r, OM('dig_fauces')),
    S.ellipsoid(FAUCES.link.c, FAUCES.link.r, OM('dig_fauces')),
  );

  // soft palate + uvula of the respiratory module: keep our cavity just under them
  const P = PALATE_PROXY;
  const softPalate = S.tag(S.offset(S.union(
    S.ellipsoid(P.softPalate.c, P.softPalate.r, { m: frameZ(P.softPalate.dir, [0, 1, 0]) }),
    S.capsule(P.uvula.a, P.uvula.b, P.uvula.r),
  ), 0.0008), 'oral_mucosa', 'dig_soft_palate');

  const cuts = S.union(
    teeth,
    gums,
    ridges,
    tg.body,
    softPalate,
    lifted(S.union(...palatalRugae())),
  );
  const lumen = S.subtract(cav, cuts, 0.0006);

  return {
    lumen,
    teeth,
    gums,
    tongue: tg.solid,
  };
}
