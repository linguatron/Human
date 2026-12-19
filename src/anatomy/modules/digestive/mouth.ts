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
import { add, sub, mul, dot, cross, norm, len, lerp, catmullRom, catmullRomRadii, frame, frameZ } from '../../../sdf/math';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { arcLengths, pointAt, tangentAt, toWorld, halfSpace } from './util';
import {
  MOUTH as MOUTH0, UPPER_ARCH, UPPER_ALVEOLAR_RS, UPPER_ALVEOLAR_LINE, LOWER_ARCH, LOWER_ARCH_OCC, LOWER_CREST_RS,
  LOWER_CREST_LINE, PHARYNX_PROXY,
  UPPER_TIPS, LOWER_TIPS_OCC, jawRest, jawRestDir,
} from './layout';
import { DIGESTIVE } from '../../landmarks';
import { PHARYNX } from '../respiratory/pharynx';
import { surfacePoint } from './gut';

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

// ───────────────────────── dental arches & occlusion ─────────────────────────
/*
 * The arches, tooth heights and the jaw's rest position come from layout.ts (shared with
 * skeleton/skull.ts, whose alveolar processes follow the same curves). The upper teeth stand on
 * UPPER_ARCH; the lower ones are placed on the occlusion arch LOWER_ARCH_OCC (overbite / overjet
 * ≈ 2 mm) and turned with the mandible into the rest position (jawRest): ≈ 3 mm between the incisal
 * edges, the upper incisors showing ≈ 2 mm below the upper lip.
 */
/** Oral cavity volumes (palatal vault, floor); the front of the vault follows the arch (1 mm back). */
const MOUTH = {
  ...MOUTH0,
  vault: { c: [0, MOUTH0.vault.c[1], MOUTH0.vault.c[2] - 0.001] as V3, r: MOUTH0.vault.r },
  floor: { c: [0, MOUTH0.floor.c[1], MOUTH0.floor.c[2] - 0.001] as V3, r: MOUTH0.floor.r },
};
/**
 * Faucial isthmus and the link into the oropharynx in the TRUE frame (not lifted): under the
 * sloping soft palate, above the back of the tongue; the link overlaps the respiratory oropharynx.
 */
const FAUCES = {
  isthmus: { c: DIGESTIVE.fauces, r: [0.0150, 0.0112, 0.0135] as V3 },
  link: { c: [0, 1.5530, 0.0168] as V3, r: [0.0125, 0.0088, 0.0060] as V3 },
};
/**
 * Palatoglossal arch: traced on the lateral wall of the isthmus by rays from (0, y, z) at angles th
 * (above the horizontal) from the soft palate (thTop, zTop) down to the side of the tongue (thBottom, zBottom).
 */
const ARCH = { y: 1.5560, thTop: 1.15, thBottom: -1.0, zTop: 0.0200, zBottom: 0.0265 };
/** Soft palate + uvula keep-out: the respiratory module's own geometry. */
const PALATE_PROXY = { softPalate: PHARYNX.softPalate, uvula: PHARYNX.uvula };
/**
 * How far the oral lumen carved from the body layer (MouthParts.bodyLumen) reaches into the teeth, gums and
 * tongue (m). The cavity's wall is the body layer, and the lumen cut by those solids gave the body their
 * very surfaces, meshed a second time beside the skeleton's and the organs' own: the two meshings of one
 * surface fought in the depth buffer (dark flecks across the upper incisors the parted scan lips bare,
 * flicker on the gums and the tongue as the levels of detail change). 0.3 mm inside them the body's copy
 * stays hidden at every level the mouth is seen at closely (chord error ≪ 0.3 mm), and still draws them
 * with those layers off.
 */
export const BODY_CARVE_INSET = 0.0003;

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

/** Upper teeth (I1 → M3); incisal edges / cusp tips from layout.ts UPPER_TIPS. */
const UPPER_TEETH: ToothSpec[] = [
  { kind: 'incisor', w: 0.0075, t: 0.0062, h: 0.0092, root: 0.0110, tilt: 0.22, tip: UPPER_TIPS[0] },
  { kind: 'incisor', w: 0.0058, t: 0.0054, h: 0.0080, root: 0.0100, tilt: 0.18, tip: UPPER_TIPS[1] },
  { kind: 'canine', w: 0.0067, t: 0.0070, h: 0.0090, root: 0.0110, tilt: 0.10, tip: UPPER_TIPS[2] },
  { kind: 'premolar', w: 0.0062, t: 0.0078, h: 0.0072, root: 0.0086, tilt: 0.05, tip: UPPER_TIPS[3] },
  { kind: 'premolar', w: 0.0058, t: 0.0078, h: 0.0068, root: 0.0084, tilt: 0.04, tip: UPPER_TIPS[4] },
  { kind: 'molar', w: 0.0090, t: 0.0096, h: 0.0062, root: 0.0078, tilt: 0.0, tip: UPPER_TIPS[5], cusps: 4 },
  { kind: 'molar', w: 0.0080, t: 0.0092, h: 0.0060, root: 0.0072, tilt: -0.02, tip: UPPER_TIPS[6], cusps: 4 },
  { kind: 'molar', w: 0.0072, t: 0.0088, h: 0.0056, root: 0.0064, tilt: -0.04, tip: UPPER_TIPS[7], cusps: 4 },
];

/** Lower teeth (I1 → M3) in occlusion; tips from layout.ts LOWER_TIPS_OCC (turned to rest later). */
const LOWER_TEETH: ToothSpec[] = [
  { kind: 'incisor', w: 0.0046, t: 0.0052, h: 0.0085, root: 0.0100, tilt: 0.25, tip: LOWER_TIPS_OCC[0] },
  { kind: 'incisor', w: 0.0050, t: 0.0055, h: 0.0087, root: 0.0105, tilt: 0.22, tip: LOWER_TIPS_OCC[1] },
  { kind: 'canine', w: 0.0060, t: 0.0068, h: 0.0095, root: 0.0110, tilt: 0.10, tip: LOWER_TIPS_OCC[2] },
  { kind: 'premolar', w: 0.0061, t: 0.0068, h: 0.0074, root: 0.0090, tilt: 0.03, tip: LOWER_TIPS_OCC[3] },
  { kind: 'premolar', w: 0.0062, t: 0.0071, h: 0.0072, root: 0.0090, tilt: 0.0, tip: LOWER_TIPS_OCC[4] },
  { kind: 'molar', w: 0.0097, t: 0.0092, h: 0.0066, root: 0.0082, tilt: -0.06, tip: LOWER_TIPS_OCC[5], cusps: 5 },
  { kind: 'molar', w: 0.0090, t: 0.0088, h: 0.0064, root: 0.0078, tilt: -0.08, tip: LOWER_TIPS_OCC[6], cusps: 4 },
  { kind: 'molar', w: 0.0086, t: 0.0085, h: 0.0060, root: 0.0068, tilt: -0.10, tip: LOWER_TIPS_OCC[7], cusps: 4 },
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
    const C: V3 = [P[0], sp.tip - axis[1] * sp.h, P[2]];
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

/**
 * Spacing (m, along the arch) of the ellipsoids of the vestibule and occlusal bands. Each ellipsoid
 * reaches ±4.6 mm along the arch, and the next one is wider and turned with the arch: at 4.5 mm their
 * hard union left a crease every 4.5 mm on the inner surface of the lips and cheeks (terraces up to
 * 2.7 mm deep, seen from the mouth opening). At 1.5 mm the union is the smooth envelope of the band
 * (sags ≈ 9× shallower, steps 3× lower); a smooth union instead would widen the whole vestibule.
 */
const BAND_STEP = 0.0015;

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
/** A lower tooth placed in occlusion, turned with the mandible into the rest position. */
const restTooth = (t: PlacedTooth): PlacedTooth => {
  const r = (k: number) => jawRestDir([t.m[k], t.m[k + 1], t.m[k + 2]]);
  return { ...t, C: jawRest(t.C), m: frame(r(0), r(3), r(6)), axis: jawRestDir(t.axis), labial: jawRestDir(t.labial) };
};
const mirrorTooth = (t: PlacedTooth): PlacedTooth => ({
  ...t,
  C: [-t.C[0], t.C[1], t.C[2]],
  axis: [-t.axis[0], t.axis[1], t.axis[2]],
  labial: [-t.labial[0], t.labial[1], t.labial[2]],
});

function tongue(): { solid: SdfNode; body: SdfNode } {
  const T = { t: 'tongue', l: 'dig_tongue' };
  // the tongue rests in the lower jaw (layout frame, lifted with the oral complex by ORAL_LIFT): the
  // apex just behind the lower incisors, the dorsum a little below the occlusal plane; the back less
  // lifted: it slopes down to the unchanged oropharynx, vallecula and hyoid
  const L = ORAL_LIFT;
  const up = (c: V3, k = 1): V3 => [c[0], c[1] + k * L, c[2]];
  const raw = S.smooth(0.006,
    // apex resting behind the lower incisors (front ≈ 2 mm behind their lingual surfaces)
    S.ellipsoid(up([0, 1.5412, 0.0678]), [0.0120, 0.0040, 0.0060], T),
    // oral (anterior two-thirds) part
    S.ellipsoid(up([0, 1.5380, 0.0570]), [0.0200, 0.0080, 0.0160], T),
    S.ellipsoid(up([0, 1.5365, 0.0450]), [0.0222, 0.0110, 0.0175], T),
    // dorsum curving back towards the oropharynx
    S.ellipsoid(up([0, 1.5355, 0.0335], 0.8), [0.0180, 0.0085, 0.0090], T),
    // root (pharyngeal part) descending to the hyoid (keeps clear of the larynx corridor)
    S.ellipsoid(up([0, 1.5240, 0.0420], 0.6), [0.0165, 0.0110, 0.0110], T),
  );
  const C = compile(raw, RES);
  // circumvallate papillae: a V-shaped row in front of the sulcus terminalis — each a low flat-topped
  // drum (r 1.1 mm, top ≈ 0.3 mm above the dorsum) sunk in a circular trench
  const papillae: SdfNode[] = [], trenches: SdfNode[] = [];
  const vPts: [number, number][] = [[0, 0.0318], [0.0042, 0.0336], [0.0083, 0.0356], [0.0120, 0.0378]];
  const h = 1e-4;
  for (const [x, z0] of vPts) for (const sx of x === 0 ? [1] : [1, -1]) {
    const z = z0;
    const top: V3 = [sx * x, topY(C, sx * x, z, 1.520, 1.580), z];
    const nrm = norm([
      evalD(C, top[0] + h, top[1], top[2]) - evalD(C, top[0] - h, top[1], top[2]),
      evalD(C, top[0], top[1] + h, top[2]) - evalD(C, top[0], top[1] - h, top[2]),
      evalD(C, top[0], top[1], top[2] + h) - evalD(C, top[0], top[1], top[2] - h),
    ]);
    papillae.push(S.cylinder(add(top, mul(nrm, -0.0010)), add(top, mul(nrm, 0.0003)), 0.0011, { ...T, round: 0.0003 }));
    trenches.push(S.torus(add(top, mul(nrm, -0.0001)), 0.00155, 0.00035, { axis: nrm, ...T }));
  }
  // median sulcus on the dorsum
  const zs0 = 0.0710, zs1 = 0.0420;
  const sulcus = S.capsule([0, topY(C, 0, zs0, 1.52, 1.58) + 0.0006, zs0], [0, topY(C, 0, zs1, 1.52, 1.58) + 0.0006, zs1], 0.0011, T);
  const body = S.subtract(S.subtract(S.union(raw, ...papillae), S.union(...trenches), 0.0002), sulcus, 0.0008);
  // keep clear of the respiratory pharynx lumen (oropharynx, vallecula, laryngopharynx)
  const P = PHARYNX_PROXY;
  const keepOut = S.offset(S.union(
    S.box(P.oropharynx.c, P.oropharynx.h, { round: P.oropharynx.round }),
    S.ellipsoid(P.vallecula.c, P.vallecula.r),
    S.offset(S.ellipsoid(PHARYNX.fauces.c, PHARYNX.fauces.r), 0.0008),
    S.box(P.laryngopharynx.c, P.laryngopharynx.h, { round: P.laryngopharynx.round }),
  ), 0.0012);
  const solid = S.tag(S.subtract(body, keepOut, 0.001), 'tongue', 'dig_tongue');
  return { solid, body: solid };
}

/** The upper arch front lies 1 mm behind the arch of the first layout (rugae positions are given in it). */
const ARCH_BACK = 0.0010;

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
    const z = z0 - ARCH_BACK;
    const a: V3 = [s * x0, roof(x0, z) - 0.0002, z + 0.0006];
    const m: V3 = [s * (x0 + x1) / 2, roof((x0 + x1) / 2, z - 0.0012) - 0.0002, z - 0.0012];
    const b: V3 = [s * x1, roof(x1, z - 0.0004) - 0.0002, z - 0.0004];
    out.push(S.tube([a, m, b], [0.0008, 0.0010, 0.0007], { ...o, smooth: 3 }));
  }
  const zi = 0.0815 - ARCH_BACK, zr0 = 0.077 - ARCH_BACK, zr1 = 0.045 - ARCH_BACK;
  out.push(S.ellipsoid([0, roof(0, zi) - 0.0003, zi], [0.0018, 0.0012, 0.0024], o));
  // median raphe: a low ridge lying on the vaulted roof along its whole length (≈ 0.6 mm high in front,
  // fading out towards the soft palate)
  const raphe: V3[] = [], rapheR: number[] = [];
  for (let i = 0; i <= 9; i++) {
    const u = i / 9, z = zr0 + (zr1 - zr0) * u;
    raphe.push([0, roof(0, z) - 0.0001 + 0.0002 * u * u, z]);
    rapheR.push(0.00055 - 0.00025 * u);
  }
  out.push(S.tube(raphe, rapheR, o));
  return out;
}

export interface MouthParts {
  lumen: SdfNode;
  /** The lumen as carved from the body layer: into the teeth, gums and tongue by BODY_CARVE_INSET. */
  bodyLumen: SdfNode;
  teeth: SdfNode;
  gums: SdfNode;
  tongue: SdfNode;
}

export function buildMouth(): MouthParts {
  const ua = archCurve(UPPER_ARCH);
  const la = archCurve(LOWER_ARCH);
  const upper = placeTeeth(ua, UPPER_TEETH, true);
  const lower = placeTeeth(archCurve(LOWER_ARCH_OCC), LOWER_TEETH, false).map(restTooth);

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
    horseshoe(UPPER_ALVEOLAR_LINE, UPPER_ALVEOLAR_RS.map((r) => r + 0.0010), G),
    horseshoe(LOWER_CREST_LINE, LOWER_CREST_RS.map((r) => r + 0.0010), G),
  ));

  const tg = tongue();

  // ── cavity volume (before removing the structures that face it) ──
  const OM = (l: string) => ({ t: 'oral_mucosa', l });
  const occMid = (u: number) => mixN((MOUTH.upperIncisalY + MOUTH.lowerIncisalY) / 2, (MOUTH.upperMolarY + MOUTH.lowerMolarY) / 2, u);
  const sEnd = 0.058;
  const upperVest = archBand(ua, 0.0, sEnd, BAND_STEP, (u, s) => ({
    rIn: mixN(0.0021, 0.0040, u),
    // the lip rests ≈ 2.5 mm in front of the incisors (the cheeks further out at the molars)
    rOut: mixN(0.0056, 0.0094, Math.min(1, 1.6 * u)),
    yBot: occMid(u) - 0.0015,
    // labial / buccal fornix relative to the alveolar centre line
    yTop: ua.yAt(s) + mixN(0.0040, -0.0012, u),
    along: 0.0046,
  }), OM('dig_vestibule'));
  const lowerVest = archBand(la, 0.0, sEnd - 0.002, BAND_STEP, (u, s) => ({
    rIn: mixN(0.0016, 0.0034, u),
    rOut: mixN(0.0056, 0.0092, Math.min(1, 1.6 * u)),
    yBot: la.yAt(s) + mixN(0.0038, -0.0021, u),
    yTop: occMid(u) + 0.0015,
    along: 0.0046,
  }), OM('dig_vestibule'));
  const occlusal = archBand(ua, 0.0, sEnd, BAND_STEP, (u) => ({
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
    S.offset(S.ellipsoid(PHARYNX.fauces.c, PHARYNX.fauces.r, OM('dig_fauces')), 0.0008),
  );

  // soft palate + uvula of the respiratory module: keep our cavity just under them
  const P = PALATE_PROXY;
  const softPalate = S.tag(S.offset(S.union(
    S.ellipsoid(P.softPalate.c, P.softPalate.r, { m: frameZ(P.softPalate.dir, [0, 1, 0]) }),
    S.capsule(P.uvula.a, P.uvula.b, P.uvula.r),
  ), 0.0008), 'oral_mucosa', 'dig_soft_palate');

  const rugae = lifted(S.union(...palatalRugae()));
  /** The cavity less the structures facing it; those another layer draws shrunk by `inset`. */
  const carveCavity = (inset: number) => {
    const own = (n: SdfNode) => (inset ? S.offset(n, -inset) : n);
    return S.subtract(cav, S.union(own(teeth), own(gums), ridges, own(tg.body), softPalate, rugae), 0.0006);
  };
  const lumen0 = carveCavity(0);

  // palatoglossal arches: on each side a fold from the soft palate arching down and forward to the side
  // of the tongue — the lateral boundary of the faucial isthmus, in front of the palatine tonsil (the
  // palatopharyngeal arch behind the tonsil lies in the respiratory oropharynx)
  const L0 = compile(lumen0, RES);
  const arches: SdfNode[] = [];
  for (const sx of [1, -1]) {
    const qs: V3[] = [], ds: V3[] = [];
    const n = 12;
    for (let i = 0; i <= n; i++) {
      const u = i / n;
      const th = ARCH.thTop + (ARCH.thBottom - ARCH.thTop) * u;
      const o: V3 = [0, ARCH.y, ARCH.zTop + (ARCH.zBottom - ARCH.zTop) * u];
      const dir = norm([sx * Math.cos(th), Math.sin(th), 0]);
      const q = surfacePoint(L0, o, dir, 0.03);
      if (!q || (qs.length && len(sub(q, qs[qs.length - 1])) > 0.004)) break;
      qs.push(q);
      ds.push(dir);
    }
    // r 1.7 mm, its centre 0.4 mm behind the wall (≈ 1.3 mm high); both ends thin out into the wall
    const m = qs.length - 1;
    const e = (i: number) => Math.min(1, (i / m) * 5, ((m - i) / m) * 4);
    const ap = qs.map((q, i) => add(q, mul(ds[i], 0.0004 + 0.0012 * (1 - e(i)))));
    if (qs.length >= 3) arches.push(S.tube(ap, qs.map((_, i) => 0.0006 + 0.0011 * e(i)), { t: 'oral_mucosa', l: 'dig_fauces', smooth: 3 }));
  }
  const archCut = arches.length ? S.union(...arches) : null;
  const withArches = (l: SdfNode) => (archCut ? S.subtract(l, archCut, 0.0010) : l);

  return {
    lumen: withArches(lumen0),
    bodyLumen: withArches(carveCavity(BODY_CARVE_INSET)),
    teeth,
    gums,
    tongue: tg.solid,
  };
}
