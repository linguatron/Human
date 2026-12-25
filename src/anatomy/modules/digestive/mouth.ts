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
  /** labial (buccal) face in front of the arch line (m): one even curve along the arch, no steps from tooth to tooth */
  lab: number;
  /** y of the incisal edge / cusp tips */
  tip: number;
  cusps?: number;
}

/** Upper teeth (I1 → M3); incisal edges / cusp tips from layout.ts UPPER_TIPS. */
const UPPER_TEETH: ToothSpec[] = [
  { kind: 'incisor', w: 0.0075, t: 0.0062, h: 0.0092, root: 0.0110, tilt: 0.22, lab: 0.00310, tip: UPPER_TIPS[0] },
  { kind: 'incisor', w: 0.0058, t: 0.0054, h: 0.0080, root: 0.0100, tilt: 0.18, lab: 0.00305, tip: UPPER_TIPS[1] },
  { kind: 'canine', w: 0.0067, t: 0.0070, h: 0.0090, root: 0.0110, tilt: 0.10, lab: 0.00335, tip: UPPER_TIPS[2] },
  { kind: 'premolar', w: 0.0062, t: 0.0078, h: 0.0072, root: 0.0086, tilt: 0.05, lab: 0.00375, tip: UPPER_TIPS[3] },
  { kind: 'premolar', w: 0.0058, t: 0.0078, h: 0.0068, root: 0.0084, tilt: 0.04, lab: 0.00395, tip: UPPER_TIPS[4] },
  { kind: 'molar', w: 0.0090, t: 0.0096, h: 0.0062, root: 0.0078, tilt: 0.0, lab: 0.00460, tip: UPPER_TIPS[5], cusps: 4 },
  { kind: 'molar', w: 0.0080, t: 0.0092, h: 0.0060, root: 0.0072, tilt: -0.02, lab: 0.00450, tip: UPPER_TIPS[6], cusps: 4 },
  { kind: 'molar', w: 0.0072, t: 0.0088, h: 0.0056, root: 0.0064, tilt: -0.04, lab: 0.00430, tip: UPPER_TIPS[7], cusps: 4 },
];

/** Lower teeth (I1 → M3) in occlusion; tips from layout.ts LOWER_TIPS_OCC (turned to rest later). */
const LOWER_TEETH: ToothSpec[] = [
  { kind: 'incisor', w: 0.0046, t: 0.0052, h: 0.0085, root: 0.0100, tilt: 0.25, lab: 0.00260, tip: LOWER_TIPS_OCC[0] },
  { kind: 'incisor', w: 0.0050, t: 0.0055, h: 0.0087, root: 0.0105, tilt: 0.22, lab: 0.00270, tip: LOWER_TIPS_OCC[1] },
  { kind: 'canine', w: 0.0060, t: 0.0068, h: 0.0095, root: 0.0110, tilt: 0.10, lab: 0.00320, tip: LOWER_TIPS_OCC[2] },
  { kind: 'premolar', w: 0.0061, t: 0.0068, h: 0.0074, root: 0.0090, tilt: 0.03, lab: 0.00350, tip: LOWER_TIPS_OCC[3] },
  { kind: 'premolar', w: 0.0062, t: 0.0071, h: 0.0072, root: 0.0090, tilt: 0.0, lab: 0.00370, tip: LOWER_TIPS_OCC[4] },
  { kind: 'molar', w: 0.0097, t: 0.0092, h: 0.0066, root: 0.0082, tilt: -0.06, lab: 0.00450, tip: LOWER_TIPS_OCC[5], cusps: 5 },
  { kind: 'molar', w: 0.0090, t: 0.0088, h: 0.0064, root: 0.0078, tilt: -0.08, lab: 0.00440, tip: LOWER_TIPS_OCC[6], cusps: 4 },
  { kind: 'molar', w: 0.0086, t: 0.0085, h: 0.0060, root: 0.0068, tilt: -0.10, lab: 0.00430, tip: LOWER_TIPS_OCC[7], cusps: 4 },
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

interface PlacedTooth {
  spec: ToothSpec; C: V3; m: M3; axis: V3; labial: V3; s: number;
  /** contact faces with the neighbours (mesial, distal), tooth-local: outward normal and a point */
  sides: { n: V3; p: V3 }[];
}

/**
 * How far a crown reaches into its neighbour's half of the contact (m): the crowns overlap there, so between them runs
 * a groove, not a slit (faces nearly touching left a wedge thinner than a mesh cell: jagged crumbs along the joint).
 */
const CONTACT = 0.0005;
/** Rounding (m) of the edges along the contact faces: with CONTACT and CREASE a soft groove 0.5–0.7 mm deep. */
const JOINT = 0.0014;
/** Blend (m) of neighbouring crowns at the bottom of that groove. */
const CREASE = 0.0004;
/**
 * The same three between the front teeth (up to the canine): a deeper and sharper groove. Lit and seen straight from
 * the front, a shallow one vanishes, and the two central incisors read as one wide tooth.
 */
const FRONT = { contact: 0.00025, joint: 0.0014, crease: 0.0002 };
/** Joints of a quadrant between front teeth: the midline, I1–I2, I2–canine. */
const FRONT_JOINTS = 3;
/**
 * Place teeth of one quadrant (left side) along an arch. Neighbours share the vertical plane across the arch at
 * their border as contact face (the crowns are wedges, wider in front, as the arch turns), so they stand side by
 * side without gaps or steps; towards the neck the faces lean back a little under the gum papilla.
 */
function placeTeeth(arch: Arch, specs: ToothSpec[], upper: boolean): PlacedTooth[] {
  const out: PlacedTooth[] = [];
  let s = 0;
  for (const [k, sp] of specs.entries()) {
    const s0 = s, s1 = s + sp.w * 0.97, sc = (s0 + s1) / 2;
    s = s1;
    const P = arch.at(sc);
    const nrm = arch.normal(sc);
    const axis = norm(add([0, upper ? -1 : 1, 0], mul(nrm, sp.tilt)));
    const C: V3 = [P[0], sp.tip - axis[1] * sp.h, P[2]];
    const ez = norm(sub(nrm, mul(axis, dot(nrm, axis))));
    const ex = cross(axis, ez);
    const local = (v: V3): V3 => [dot(v, ex), dot(v, axis), dot(v, ez)];
    const sides = [s0, s1].map((sb, i) => {
      const t: V3 = sb === 0 ? [1, 0, 0] : arch.tangent(sb), out = mul(t, i ? 1 : -1), B = arch.at(sb);
      const n = local(out), p = local(sub([B[0], C[1], B[2]], C));
      // (the face leans to the neck about the contact at 0.62 h)
      const lean = norm([n[0], n[1] - 0.03, n[2]]);
      const yc = 0.62 * sp.h;
      return { n: lean, p: add([p[0] - (n[1] * (yc - p[1])) / n[0], yc, p[2]], mul(n, k + i < FRONT_JOINTS ? FRONT.contact : CONTACT)) };
    });
    out.push({ spec: sp, C, m: frame(ex, axis, ez), axis, labial: ez, s: sc, sides });
  }
  return out;
}

/** Plane in tooth-local coordinates: outward normal n (local), through local point p. */
function localPlane(T: PlacedTooth, n: V3, p: V3): SdfNode {
  const nw = toWorld([0, 0, 0], T.m, n);
  return halfSpace(nw, toWorld(T.C, T.m, p));
}

/**
 * A tooth: the crown is cut out of a gently curved labial (buccal) face, a lingual one, the two contact faces and
 * the incisal edge or the cusps; every edge is rounded.
 */
function toothNode(T: PlacedTooth, upper: boolean): SdfNode {
  const { w, t, h, root, lab, kind } = T.spec;
  const W = (l: V3) => toWorld(T.C, T.m, l);
  const rootR = 0.34 * Math.min(w, t);
  const rootCone = (dx: number, dz: number, r0: number, spread: number) =>
    S.cone(W([dx, -0.0006 - 0.6 * r0, dz]), W([dx * (1 + spread), -root, dz * (1 + spread)]), r0, 0.0006);
  /** Curved face through z = `z` (sg: +1 labial, −1 lingual), radii of curvature cx across and cy along the crown. */
  const face = (z: number, sg: number, cx: number, cy: number, y = 0.42 * h) => {
    const Rz = 0.75 * t;
    return S.ellipsoid(W([0, y, z - sg * Rz]), [Math.sqrt(cx * Rz), Math.sqrt(cy * Rz), Rz], { m: T.m });
  };
  const neck = localPlane(T, [0, -1, 0], [0, -0.0007, 0]);
  const sides = T.sides.map((q) => localPlane(T, q.n, q.p));
  /** Cusp: a blunt cone, the slopes 32° to the occlusal plane. */
  const cusp = (x: number, y: number, z: number, r = 0.0009) => {
    const d = 0.0038;
    return S.cone(W([x, y - r, z]), W([x, y - r - d, z]), r, r + d * 0.85);
  };
  // towards the midline
  const mes = Math.sign(T.sides[0].n[0]);
  let crown: SdfNode;
  let roots: SdfNode[];
  switch (kind) {
    case 'incisor': {
      const zl = lab - 0.5 * t;
      crown = S.smoothInter(FRONT.joint, S.smoothInter(0.0010, face(lab, 1, 2.2 * w, 1.6 * h),
        // the lingual face slants from the cingulum to an edge ≈ 1.6 mm thick
        localPlane(T, norm([0, 0.5 * t - 0.0016, -0.80 * h]), [0, h, lab - 0.0026]),
        face(lab - 0.92 * t, -1, 1.6 * w, 2 * h, 0.2 * h),
        neck, localPlane(T, norm([-mes * 0.06, 1, 0]), [0, h, 0])), ...sides);
      roots = [rootCone(0, zl, rootR, 0)];
      break;
    }
    case 'canine': {
      const zl = lab - 0.5 * t;
      crown = S.smoothInter(JOINT, S.smoothInter(0.0011, face(lab, 1, 1.15 * w, 1.5 * h),
        localPlane(T, norm([0, 0.5 * t - 0.0016, -0.80 * h]), [0, h, lab - 0.0032]),
        face(lab - 0.95 * t, -1, 0.9 * w, 2 * h, 0.2 * h), neck,
        localPlane(T, norm([mes * 0.34, 1, 0]), [mes * 0.0003, h + 0.0004, 0]),
        localPlane(T, norm([-mes * 0.42, 1, 0]), [mes * 0.0003, h + 0.0004, 0])), ...sides);
      roots = [rootCone(0, zl, rootR, 0)];
      break;
    }
    case 'premolar': {
      const zc = lab - 0.5 * t;
      crown = S.smoothInter(JOINT, S.smoothInter(0.0012, face(lab, 1, 1.1 * w, 1.3 * h), face(lab - t, -1, 1.0 * w, 1.3 * h), neck,
        S.smooth(0.0006, cusp(0, h, zc + 0.23 * t), cusp(0, h - 0.0007, zc - 0.24 * t))), ...sides);
      roots = [rootCone(0, zc, rootR, 0)];
      break;
    }
    case 'molar': {
      const zc = lab - 0.5 * t;
      const cusps: SdfNode[] = [];
      if ((T.spec.cusps ?? 4) === 5) {
        for (const fx of [-0.32, 0, 0.32]) cusps.push(cusp(fx * w, h - (fx === 0 ? 0 : 0.0002), zc + 0.25 * t));
        for (const fx of [-0.23, 0.23]) cusps.push(cusp(fx * w, h - 0.0003, zc - 0.25 * t));
      } else {
        for (const fx of [-0.24, 0.24]) for (const fz of [-0.24, 0.24]) cusps.push(cusp(fx * w, h - (fz < 0 ? 0.0003 : 0), zc + fz * t));
      }
      crown = S.smoothInter(JOINT, S.smoothInter(0.0014, face(lab, 1, 1.8 * w, 1.4 * h), face(lab - t, -1, 1.6 * w, 1.4 * h), neck,
        S.smooth(0.0005, ...cusps)), ...sides);
      const rr = 0.20 * Math.min(w, t);
      roots = upper
        ? [rootCone(0.25 * w, zc + 0.24 * t, rr, 0.25), rootCone(-0.25 * w, zc + 0.24 * t, rr, 0.25), rootCone(0, zc - 0.28 * t, rr * 1.1, 0.25)]
        : [rootCone(0.28 * w, zc, rr * 1.1, 0.15), rootCone(-0.28 * w, zc, rr * 1.1, 0.15)];
      break;
    }
  }
  return S.tag(S.union(crown, ...roots), 'tooth', LABEL[kind]);
}

/** Gingival margin around a tooth neck: a low, even roll. */
function collar(T: PlacedTooth): SdfNode {
  const { w, t, lab } = T.spec;
  return S.ellipsoid(toWorld(T.C, T.m, [0, -0.0016, lab - 0.5 * t]), [0.5 * w + 0.0010, 0.0034, 0.5 * t + 0.0006], { m: T.m });
}

/** Interdental papilla: fills the embrasure between two neighbouring teeth up to their contact. */
function papilla(a: PlacedTooth, b: PlacedTooth): SdfNode {
  const axis = norm(add(a.axis, b.axis));
  const lab = norm(add(a.labial, b.labial));
  const ez = norm(sub(lab, mul(axis, dot(lab, axis))));
  const m = frame(cross(axis, ez), axis, ez);
  const mid = (q: PlacedTooth) => add(q.C, mul(q.labial, q.spec.lab - 0.5 * q.spec.t));
  const t = Math.min(a.spec.t, b.spec.t), c = add(lerp(mid(a), mid(b), 0.5), add(mul(axis, 0.0006), mul(ez, 0.06 * t)));
  return S.ellipsoid(c, [0.0016, 0.0040, 0.42 * t], { m });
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

/** Where the bands of the vestibule end, along the arch (m). */
const VEST_END = 0.058;
/** Height midway between the upper and the lower teeth, u = 0 at the incisors … 1 at the last molar. */
const occMid = (u: number) => mixN((MOUTH.upperIncisalY + MOUTH.lowerIncisalY) / 2, (MOUTH.upperMolarY + MOUTH.lowerMolarY) / 2, u);

/** Upper vestibule (left half, layout frame): between the upper gum and the lip / cheek; the maxilla keeps behind it (skeleton/skull.ts). */
export function upperVestibule(): SdfNode[] {
  const ua = archCurve(UPPER_ARCH);
  return archBand(ua, 0.0, VEST_END, BAND_STEP, (u, s) => ({
    rIn: mixN(0.0021, 0.0040, u),
    // the lip rests ≈ 1.8 mm in front of the incisors (the cheeks further out at the molars)
    rOut: mixN(0.0056, 0.0094, Math.min(1, 1.6 * u)),
    yBot: occMid(u) - 0.0015,
    // labial / buccal fornix relative to the alveolar centre line
    yTop: ua.yAt(s) + mixN(0.0040, -0.0012, u),
    along: 0.0046,
  }), { t: 'oral_mucosa', l: 'dig_vestibule' });
}

/** Lower vestibule (left half, layout frame): between the lower gum and the lip / cheek; the mandible keeps behind it (skeleton/skull.ts). */
export function lowerVestibule(): SdfNode[] {
  const la = archCurve(LOWER_ARCH);
  return archBand(la, 0.0, VEST_END - 0.002, BAND_STEP, (u, s) => ({
    rIn: mixN(0.0016, 0.0034, u),
    rOut: mixN(0.0056, 0.0092, Math.min(1, 1.6 * u)),
    yBot: la.yAt(s) + mixN(0.0038, -0.0021, u),
    yTop: occMid(u) + 0.0015,
    along: 0.0046,
  }), { t: 'oral_mucosa', l: 'dig_vestibule' });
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
  const upper = placeTeeth(ua, UPPER_TEETH, true);
  const lower = placeTeeth(archCurve(LOWER_ARCH_OCC), LOWER_TEETH, false).map(restTooth);

  // ── teeth (left quadrants authored, mirrored) ──
  // (the crowns of a jaw blend at the contacts, across the midline too: a hard crease there was meshed as a ragged line)
  const row = (q: PlacedTooth[], up: boolean) => {
    const n = q.map((t) => toothNode(t, up));
    const left = S.smooth(CREASE, S.smooth(FRONT.crease, ...n.slice(0, FRONT_JOINTS)), ...n.slice(FRONT_JOINTS));
    return S.smooth(FRONT.crease, left, S.mirrorX(left));
  };
  const teeth = lifted(S.union(row(upper, true), row(lower, false)));

  // ── gingiva ──
  const G = { t: 'gum', l: 'dig_gum' };
  const gumParts: SdfNode[] = [];
  for (const q of [upper, lower]) {
    q.forEach((t, i) => {
      gumParts.push(collar(t));
      if (i + 1 < q.length) gumParts.push(papilla(t, q[i + 1]));
    });
  }
  gumParts.push(papilla(upper[0], mirrorTooth(upper[0])), papilla(lower[0], mirrorTooth(lower[0])));
  // alveolar ridges covered by mucosa (1 mm around the crest tube of the alveolar bone; the rest of the jaws stays
  // ≥ 0.5 mm behind the surface: BONE_BEHIND_MUCOSA in skeleton/skull.ts): one smooth body with the margins and
  // papillae, not a row of beads
  const ridge = (line: V3[], rs: number[], n = line.length) => horseshoe(line.slice(0, n), rs.slice(0, n).map((r) => r + 0.0010), G);
  const upperRidge = ridge(UPPER_ALVEOLAR_LINE, UPPER_ALVEOLAR_RS), lowerRidge = ridge(LOWER_CREST_LINE, LOWER_CREST_RS);
  // (behind the last molars the lines run on out of the mouth, up into the ramus and back into the pterygoid muscles:
  // no gum there)
  const gumRidges = [ridge(UPPER_ALVEOLAR_LINE, UPPER_ALVEOLAR_RS, UPPER_ALVEOLAR_LINE.length - 2), ridge(LOWER_CREST_LINE, LOWER_CREST_RS, LOWER_CREST_LINE.length - 1)];
  // in front the symphysis stands forward of the thin crest: the gum under the lower incisors covers it too
  // (it thins out into the ridge under the premolars: a round end there left a 4 mm step in the gum's lower border)
  const FY = [0.0010, 0.0010, 0.0006, 0, 0], FZ = [0.0014, 0.0012, 0.0002, 0, 0], FR = [0.0008, 0.0008, 0.0006, 0.0002, -0.0010];
  const front = horseshoe(FY.map((dy, i) => [LOWER_CREST_LINE[i][0], LOWER_CREST_LINE[i][1] - dy, LOWER_CREST_LINE[i][2] + FZ[i]] as V3), FR.map((dr, i) => LOWER_CREST_RS[i] + dr), G);
  const gums = lifted(S.tag(S.bilateral(S.smooth(0.0018, ...gumRidges, front, ...gumParts)), G.t, G.l));
  const ridges = lifted(S.union(upperRidge, lowerRidge));

  const tg = tongue();

  // ── cavity volume (before removing the structures that face it) ──
  const OM = (l: string) => ({ t: 'oral_mucosa', l });
  const sEnd = VEST_END;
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
    mirrorBand(upperVestibule()),
    mirrorBand(lowerVestibule()),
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
    return S.subtract(cav, S.union(own(teeth), own(gums), own(ridges), own(tg.body), softPalate, rugae), 0.0006);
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
