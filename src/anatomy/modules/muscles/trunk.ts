/**
 * Muscles of the chest, abdomen and back (LEFT side; muscles.ts mirrors them) and the midline
 * aponeuroses (linea alba).
 *
 * Broad trunk muscles are built as fans of fascicles: chains of flattened spindles laid along the body
 * surface at a chosen depth under the skin (skin.ts skinProjector), clipped by the trunk skin region.
 * Their fascicles give the surface its fibre relief. Deep layers (internal oblique, transversus,
 * pectoralis minor, rhomboids, erector spinae, intercostals) lie under the superficial ones.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { VERTEBRAE } from '../../landmarks';
import { ribPath } from '../skeleton/thorax';
import { ILIAC_CREST } from '../skeleton/pelvis';
import { torsoSection } from '../skeleton/util';
import {
  add, sub, mul, norm, lerp, cross, dot, halfSpace, fanApex, GAP, spindle, roundSpindle, flatTendon, tendon, skinClip, muscle, assemble, envOf, band, sheet, sheetPoly,
  APONEUROSIS, MUSCLE, INSET, type MPart, type Seg,
} from './util';
import { skinProjector, type SkinRegions } from './skin';
import { backDiaphragmKeepout, diaphragmKeepout, spinalCanalSegs } from './keepouts';
import { SCAP, HUM, bladeAt, BLADE_N } from './upperLimb';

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
/** Edge rounding of the sheets (their borders taper instead of ending in a cliff as thick as the band). */
const SHEET_K = 0.005;

/** Point fixed in space (bone attachment): fascicle() keeps it instead of projecting it. */
const fixed = (p: V3): [V3, number] => [p, Number.NaN];

function fixProj(P: Proj): Proj {
  return (p, d) => (Number.isNaN(d) ? p : P(p, d));
}

// ───────────────────────── chest ─────────────────────────

function chest(sk: SkinRegions, P: Proj, cor: { arm: Seg[]; chest: Seg[] }): { nodes: SdfNode[]; front: MPart[] } {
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
  // pectoralis minor: ribs III–V near their cartilages → coracoid process (under the pectoralis major)
  const cor0 = add(SCAP.coracoidTip, [-0.004, -0.004, -0.002]);
  const pmin = muscle('musc_pectoralis_minor', [S.smooth(0.006, ...[3, 4, 5].map((n) => {
    const R = ribPath(n, 1);
    const p = R.reduce((a, b) => (Math.abs(b[0] - 0.090) < Math.abs(a[0] - 0.090) && b[2] > 0 ? b : a));
    return spindle(add(p, mul(ribOut(p), 0.0065)), cor0, 0.020, 0.008, norm([0.25, 0.1, 1]), 0.004);
  }))], {});
  // subclavius: first costal cartilage → underside of the clavicle
  const subcl = muscle('musc_subclavius', [roundSpindle([0.0320, 1.4180, 0.0560], [0.1050, 1.4380, 0.0350], 0.0050, 0.003)], {});
  // serratus anterior: digitations from ribs I–IX around the lateral wall to the medial border of the scapula
  const serr: SdfNode[] = [];
  for (let n = 1; n <= 9; n++) {
    const R = ribPath(n, 1);
    const lat = R.reduce((a, b) => (b[0] > a[0] ? b : a));
    const ant = R.filter((p) => p[2] > lat[2]).reduce((a, b) => (Math.abs(b[0] - 0.85 * lat[0]) < Math.abs(a[0] - 0.85 * lat[0]) ? b : a), lat);
    const post = R.filter((p) => p[2] < lat[2] - 0.02).reduce((a, b) => (Math.abs(b[0] - 0.105) < Math.abs(a[0] - 0.105) ? b : a), lat);
    const yb = n <= 4 ? 1.425 - 0.026 * (n - 1) : 1.262 + 0.008 * (9 - n);
    const blade = bladeAt(n <= 4 ? 0.080 : 0.090, yb, -0.0060);
    const o = 0.0050, t = n <= 4 ? 0.007 : 0.009;
    // along the rib (its arc sampled so the chords stay outside the cage), then to the scapula
    const ia = R.indexOf(ant), il = R.indexOf(lat), ip = R.indexOf(post);
    const lo = Math.min(ia, il, ip), hi = Math.max(ia, il, ip);
    let arc = R.slice(lo, hi + 1).map((p) => add(p, mul(ribOut(p), o + t / 2)));
    if (ia > ip) arc.reverse();
    // at most 3 stations along the rib (the chords stay within ≈ 2 mm of the arc)
    if (arc.length > 3) arc = [0, 1, 2].map((k) => arc[Math.round((k * (arc.length - 1)) / 2)]);
    const pts = [...arc, blade];
    const sp: SdfNode[] = [];
    for (let i = 1; i < pts.length; i++) sp.push(spindle(pts[i - 1], pts[i], i === pts.length - 1 ? 0.024 : 0.020, t, i === pts.length - 1 ? BLADE_N : ribOut(pts[i]), 0.005));
    serr.push(S.smooth(0.005, ...sp));
  }
  const serratus = muscle('musc_serratus_anterior', [S.union(...serr)]);
  // external intercostals: bands between the ribs, just outside the rib cage (fibres down and forward)
  const ic: SdfNode[] = [];
  for (let n = 1; n <= 9; n++) {
    const A = ribPath(n, 1), Bp = ribPath(n + 1, 1);
    // (plates reaching past both ribs and overlapping along the space: no lens-shaped gaps at the ribs)
    for (const f of [0.36, 0.52, 0.68, 0.84]) {
      const ia = Math.round(f * (A.length - 1)), a = A[ia], b = Bp[Math.round(f * (Bp.length - 1))];
      const c = lerp(a, b, 0.5);
      const o = ribOut(c);
      // fibres from the lower border of the rib above obliquely down and forward to the rib below
      // (45° between the rib-to-rib direction and the rib's course towards the sternum)
      const fwd = norm(sub(A[Math.min(ia + 1, A.length - 1)], A[Math.max(ia - 1, 0)]));
      const fd = norm(add(norm(sub(b, a)), fwd));
      ic.push(S.fiber(spindle(add(a, mul(o, 0.0058)), add(b, mul(o, 0.0058)), 0.056, 0.0040, o, 0.006), fd));
    }
  }
  const intercostals = muscle('musc_external_intercostal', [S.union(...ic)]);
  // (the intercostal nerves run in the costal grooves under it: in this lean body they come within
  // ≈ 1 cm of the skin over the anterior ribs, so a channel around them would hole the sheet — they stay
  // covered by it instead, 4–5 mm deep to its outer surface; muscles and nerves are separate layers)
  const nodes = assemble([pec], { clip: band(sk.trunk, INSET, INSET + PEC_T), segs: cor.arm, k: SHEET_K });
  return { nodes, front: [pmin, subcl, serratus, intercostals] };
}

// ───────────────────────── abdomen ─────────────────────────

function abdomen(P: Proj): { parts: MPart[]; deep: MPart[]; eo: MPart } {
  // rectus abdominis: four segments between the tendinous intersections (pubis → cartilages V–VII)
  const recSeg = (y0: number, y1: number, x0: number, x1: number, d = 0.012, t = 0.013) => {
    const a = P(trunkPt((x0 + x1) / 2, y0, 'front'), d), b = P(trunkPt((x0 + x1) / 2, y1, 'front'), d);
    return spindle(a, b, x1 - x0, t, skinN(lerp(a, b, 0.5)), 0.006);
  };
  const intersections = [1.212, 1.150, 1.082];
  const rectus = muscle('musc_rectus_abdominis', [S.union(
    recSeg(1.272, 1.207, 0.010, 0.082, 0.0095, 0.0090), recSeg(1.212, 1.146, 0.010, 0.078, 0.0110, 0.0115), recSeg(1.150, 1.078, 0.010, 0.072),
    recSeg(1.085, 0.985, 0.010, 0.064), recSeg(1.000, 0.885, 0.008, 0.044),
  )], {
    tendons: intersections.map((y) => {
      const x0 = 0.010, x1 = y > 1.2 ? 0.080 : y > 1.12 ? 0.076 : 0.070;
      const a = P(trunkPt(x0, y, 'front'), 0.0122), b = P(trunkPt(x1, y, 'front'), 0.0122);
      // (fibrous like the sheath: one tissue, one clip for the aponeuroses of the abdominal wall)
      return flatTendon(a, b, 0.004, 0.012, skinN(lerp(a, b, 0.5)), APONEUROSIS);
    }),
  });
  // external oblique: fleshy fascicles from ribs V–XII down and forward to its aponeurosis and the iliac crest
  const eoRib = (n: number): V3 => {
    const R = ribPath(n, 1);
    const lat = R.reduce((a, b) => (b[0] > a[0] ? b : a));
    return n <= 8 ? R.filter((p) => p[2] > lat[2]).reduce((a, b) => (Math.abs(b[0] - 0.9 * lat[0]) < Math.abs(a[0] - 0.9 * lat[0]) ? b : a), lat) : lat;
  };
  const semilunar = (y: number): V3 => trunkPt(0.090 - 0.035 * Math.max(0, (1.20 - y) / 0.30), y, 'front');
  // (a sheet in its own band: rays from the ribs down and forward, ending short of the semilunar line
  // and the iliac crest by about their radius)
  const em = INSET + EO_T / 2;
  const eoRays: V3[][] = [];
  for (let n = 5; n <= 12; n++) {
    const o = eoRib(n);
    const end = n <= 9 ? add(semilunar(1.16 - 0.04 * (n - 5)), [0.016, 0, 0]) : add(lerp(ILIAC_CREST[1], ILIAC_CREST[3], (n - 10) / 2), [0, 0.016, 0]);
    eoRays.push([P(o, em), P(lerp(o, end, 0.5), em), P(end, em)]);
  }
  const eo = sheet('musc_external_oblique', eoRays, 0.0165, { k: 0.016 });
  // its aponeurosis next to the rectus (the anterior wall of the rectus sheath) and the inguinal ligament
  const sheath: SdfNode[] = [];
  for (const [y0, y1] of [[1.24, 1.14], [1.14, 1.04], [1.04, 0.95], [0.95, 0.89]]) {
    const d = y1 < 0.9 ? 0.0084 : 0.0077;
    const a = P(semilunar(y0), d), b = P(semilunar(y1), d);
    sheath.push(flatTendon(a, b, 0.022, 0.0024, skinN(lerp(a, b, 0.5)), APONEUROSIS));
  }
  // the aponeurosis of the external oblique over the lower abdomen (between its fleshy part, the
  // rectus sheath and the inguinal ligament)
  const eoApo = ([[[0.082, 0.998], [0.047, 0.906], 0.030], [[0.106, 0.978], [0.070, 0.918], 0.026]] as [[number, number], [number, number], number][]).map(([a0, b0, w]) => {
    const a = P(trunkPt(a0[0], a0[1], 'front'), 0.0096), b = P(trunkPt(b0[0], b0[1], 'front'), 0.0096);
    return flatTendon(a, b, w, 0.0024, skinN(lerp(a, b, 0.5)), APONEUROSIS);
  });
  const inguinal = tendon([P(ILIAC_CREST[0], 0.0090), P(lerp(ILIAC_CREST[0], [0.025, 0.8815, 0.0760], 0.5), 0.0092), P([0.0280, 0.8830, 0.0780], 0.0090)],
    0.0026, APONEUROSIS);
  // internal oblique and transversus abdominis (deep layers of the lateral wall)
  const io: SdfNode[] = [];
  const ta: SdfNode[] = [];
  for (let i = 0; i < 3; i++) {
    const y = 1.00 + 0.06 * i;
    const lat = trunkPt(0.135, y - 0.02, 'front'), med = add(semilunar(y + 0.05), [0.012, 0, 0]);
    io.push(fascicle(P, [lat, lerp(lat, med, 0.5), med], 0.0165, 0.042, 0.0065));
    const lat2 = trunkPt(0.140, y + 0.03, 'front'), med2 = add(semilunar(y + 0.03), [0.018, 0, 0]);
    ta.push(fascicle(P, [lat2, lerp(lat2, med2, 0.5), med2], 0.0215, 0.042, 0.0045));
  }
  return {
    parts: [
      rectus,
      // (the anterior wall of the sheath and the aponeurosis continue the fibres of the external
      // oblique: down and medially)
      muscle('musc_rectus_sheath', [], { tendons: sheath, tendonFb: EO_APO_FIBRES }),
      muscle('musc_inguinal_ligament', [], { tendons: [inguinal] }),
      muscle('musc_external_oblique', [], { tendons: eoApo, tendonFb: EO_APO_FIBRES }),
    ],
    // (the deep layers of the lateral wall, ≥ 13 mm under the skin)
    deep: [fan('musc_internal_oblique', io), fan('musc_transversus', ta)],
    eo,
  };
}

/** Fibres of the aponeurosis of the external oblique (left side): down, medially and a little forward. */
const EO_APO_FIBRES: V3 = [-0.55, -0.80, 0.20];

/** Midline aponeuroses (not mirrored): the linea alba. */
export function midlineTrunk(sk: SkinRegions): SdfNode[] {
  const { P } = skinProjector(sk.trunk);
  const a = P(trunkPt(0, 1.205, 'front'), 0.0068), m = P(trunkPt(0, 1.045, 'front'), 0.0068), b = P(trunkPt(0, 0.885, 'front'), 0.0068);
  return assemble([muscle('musc_linea_alba', [], {
    tendons: [flatTendon(a, m, 0.016, 0.0022, [0, 0, 1], APONEUROSIS), flatTendon(m, b, 0.007, 0.0022, [0, 0, 1], APONEUROSIS)],
  })], { clip: skinClip(sk.trunk) });
}

// ───────────────────────── back ─────────────────────────

function back(sk: SkinRegions, P: Proj, cor: { arm: Seg[]; chest: Seg[] }): SdfNode[] {
  const clip = skinClip(sk.trunk);
  const bk = (x: number, y: number) => trunkPt(x, y, 'back');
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
  const latPoly: V3[] = [bk(0.042, 1.305), bk(0.112, 1.302), [0.150, 1.300, -0.062], [0.162, 1.255, -0.024], [0.158, 1.120, -0.014],
    [0.146, 1.034, -0.036], bk(0.104, 1.012)];
  // (its fibres converge on the floor of the intertubercular sulcus)
  const lat = sheetPoly('musc_latissimus', latPoly.map((p) => P(p, bm)), skinN, { extra: [trapEdge], fb: S.fan(fanApex(HUM.sulcus, latPoly, 0.030)) });
  // infraspinatus: infraspinous fossa → greater tubercle (between the spine of the scapula, the teres
  // muscles and the latissimus; its lateral end under the deltoid)
  const isPoly: V3[] = [bk(0.090, 1.378), [0.150, 1.418, -0.060], [0.170, 1.392, -0.040], [0.140, 1.318, -0.068], bk(0.102, 1.276), bk(0.088, 1.322)];
  const infra = sheetPoly('musc_infraspinatus', isPoly.map((p) => P(p, bm)), skinN, { extra: [trapEdge], fb: S.fan(fanApex(HUM.greaterTubercle, isPoly, 0.020)) });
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
  // (the tapered rim of the outer plates reaches 2.5 mm under the rounded border of the latissimus: no
  // groove opens between them)
  const EDGE: [number, number][] = [[1.300, latBorder(1.300) - 0.0035], [1.030, latBorder(1.030) - 0.0035], [1.000, 0.112], [0.940, 0.050]];
  const edge = (y: number) => {
    for (let i = 1; i < EDGE.length; i++) {
      const [ya, xa] = EDGE[i - 1], [yb, xb] = EDGE[i];
      if (y >= yb) return xa + ((xb - xa) * (ya - y)) / (ya - yb);
    }
    return EDGE[EDGE.length - 1][1];
  };
  const TLF_T = 0.016;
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
    // (the outer face of the fascia lies 0.8 mm under that of the band: where the latissimus and the
    // trapezius overlap it their surface is on top — coincident faces of two tissues broke into red and
    // white specks — and the fascia yields their names to them)
    ...assemble([trap, lat, infra, muscle('musc_thoracolumbar_fascia', [], { tendons: tlf, labelParts: [S.neg(envOf(lat)), S.neg(envOf(trap))], tendonFb: S.fan(fanApex(HUM.sulcus, latPoly, 0.030)) })],
      { clip: band(sk.trunk, INSET, INSET + BACK_T), segs: [...cor.arm, ...canal], carve: [backDiaphragmKeepout()], k: SHEET_K, tendonClip: band(sk.trunk, INSET + 0.0008, INSET + BACK_T) }),
    // erector spinae: under the sheets, ≥ 7 mm under the skin by construction (no skin clip)
    ...assemble([
      muscle('musc_spinalis', [spinalis]),
      muscle('musc_longissimus', [longissimus]),
      muscle('musc_iliocostalis', [iliocostalis]),
    ], { segs, carve: [backDiaphragmKeepout()] }),
    // rhomboids (they end on the medial border of the scapula, close under the skin) and the levator
    // scapulae (it reaches the skin of the posterior triangle of the neck)
    ...assemble([rhMin, rhMaj, levator], { clip, segs }),
  ];
}

/** All muscles of the left half of the trunk. */
export function trunkL(sk: SkinRegions, cor: { arm: Seg[]; leg: Seg[]; chest: Seg[] }): SdfNode[] {
  const proj = skinProjector(sk.full);
  skinN = proj.normal;
  const P = fixProj(proj.P);
  const ch = chest(sk, P, cor);
  // chest wall under the pectoralis major and the abdominal wall: one group (one skin clip)
  const ab = abdomen(P);
  // (the intercostal nerves run in the costal grooves between the layers of the intercostal muscles:
  // the muscles of the chest wall cover them — no channels, which would open the intercostal spaces)
  const front = assemble([...ch.front, ...ab.parts, ...ab.deep], { clip: skinClip(sk.trunk), segs: [...cor.arm, ...cor.leg], carve: [diaphragmKeepout()] });
  // (as the pectoralis major: the intercostal nerves stay covered, no channels)
  const eo = assemble([ab.eo], { clip: band(sk.trunk, INSET, INSET + EO_T), segs: cor.leg, carve: [diaphragmKeepout()], k: SHEET_K });
  return [...ch.nodes, ...front, ...eo, ...back(sk, P, cor)];
}

