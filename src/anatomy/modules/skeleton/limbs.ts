/**
 * Limb bones (left side authored, mirrored): humerus, radius, ulna, carpals, metacarpals, phalanges;
 * femur, patella, tibia, fibula, tarsals, metatarsals, phalanges. Positions come from LIMBS,
 * handLayout() and footLayout(); bones lie on the joint lines with small joint gaps.
 */
import * as S from '../../../sdf/build';
import type { M3, SdfNode, V3 } from '../../../sdf/types';
import { frameY } from '../../../sdf/math';
import { LIMBS, handLayout, footLayout, type Digit } from '../../landmarks';
import { BONE, CART, add, sub, mul, norm, lerp, cross, dot, len, rows } from './util';
import { HUMERAL_HEAD_R } from './shoulder';

const T = (l: string) => ({ t: BONE, l });

/** Orthonormal limb frame: d along the segment, lat ≈ +x (away from the body), ant ≈ +z. */
function limbFrame(a: V3, b: V3) {
  const d = norm(sub(b, a));
  const lat = norm(sub([1, 0, 0], mul(d, d[0])));
  const ant = norm(cross(d, lat));
  return { d, lat, ant, P: (o: V3, along: number, l: number, n: number): V3 => add(add(add(o, mul(d, along)), mul(lat, l)), mul(ant, n)) };
}

// ───────────────────────── upper limb ─────────────────────────

/** Points the nervous/cardio modules may want: humerus line etc. (left). */
export function humerusAxis(): { top: V3; bottom: V3 } {
  const F = limbFrame(LIMBS.shoulder, LIMBS.elbow);
  return { top: F.P(LIMBS.shoulder, 0.035, 0.006, 0), bottom: F.P(LIMBS.elbow, -0.035, 0, 0) };
}

function humerus(): SdfNode {
  const Sh = LIMBS.shoulder, E = LIMBS.elbow;
  const F = limbFrame(Sh, E);
  const L = T('skel_humerus');
  const shaftTop = F.P(Sh, 0.040, 0.005, 0.000), shaftMid = F.P(Sh, 0.150, 0.0035, 0.002), shaftBot = F.P(E, -0.060, 0.000, -0.002);
  const prox = S.smooth(0.006,
    S.sphere(Sh, HUMERAL_HEAD_R, L),
    S.cone(F.P(Sh, 0.006, 0.0165, 0.004), F.P(Sh, 0.056, 0.0062, 0.001), 0.0118, 0.0096, L), // greater tubercle, running down into the shaft
    S.sphere(F.P(Sh, 0.012, 0.004, 0.0160), 0.0072, L), // lesser tubercle
    S.cone(F.P(Sh, 0.012, 0.006, 0.0), F.P(Sh, 0.062, 0.0045, 0.0005), 0.0170, 0.0100, L), // surgical neck
  );
  const shaft = S.smooth(0.004,
    S.tube([shaftTop, shaftMid, shaftBot], [0.0118, 0.0110, 0.0112], L),
    S.ellipsoid(F.P(Sh, 0.120, 0.0090, 0.003), [0.004, 0.016, 0.006], { ...L, m: frameY(F.d, F.lat) }), // deltoid tuberosity
  );
  const ME = F.P(E, -0.008, -0.0300, -0.002), LE = F.P(E, -0.008, 0.0235, -0.001);
  const dist = S.subtract(
    S.smooth(0.005,
      S.tube([shaftBot, F.P(E, -0.034, -0.0098, -0.002), ME], [0.0070, 0.0058, 0.0068], L), // (hollow above the epicondyle: the cubital nodes lie there)
      S.cone(shaftBot, LE, 0.0070, 0.0058, L),
      S.cone(shaftBot, F.P(E, -0.018, -0.0095, -0.001), 0.0100, 0.0080, L), S.cone(shaftBot, F.P(E, -0.018, 0.0070, -0.001), 0.0100, 0.0075, L),
      S.ellipsoid(F.P(E, -0.012, -0.003, -0.001), [0.022, 0.012, 0.0085], { ...L, m: rows(F.lat, F.d, F.ant) }),
      S.capsule(F.P(E, 0.001, -0.019, 0.001), F.P(E, 0.001, -0.004, 0.001), 0.0098, L), // trochlea
      S.sphere(F.P(E, 0.000, 0.0110, 0.0030), 0.0095, L), // capitulum
    ),
    S.union(
      S.sphere(F.P(E, -0.017, -0.004, -0.0150), 0.0072), // olecranon fossa
      S.torus(F.P(E, 0.002, -0.0115, 0.001), 0.0105, 0.0022, { axis: F.lat }), // trochlear groove
    ),
  );
  return S.tag(S.smooth(0.003, prox, shaft, dist), BONE, 'skel_humerus');
}

function forearm(): SdfNode {
  const E = LIMBS.elbow, W = LIMBS.wrist;
  const A = limbFrame(LIMBS.shoulder, E);
  const F = limbFrame(E, W);
  const fwd: V3 = [0, 0, 1];
  const trochlea = S.capsule(A.P(E, 0.001, -0.020, 0.001), A.P(E, 0.001, -0.003, 0.001), 0.0108);
  // ── ulna (medial at the elbow, little-finger side (−z) at the wrist)
  const U = T('skel_ulna');
  const O = A.P(E, -0.006, -0.0105, -0.0140);
  const u1 = F.P(E, 0.022, -0.0095, -0.0030), u2 = lerp(F.P(E, 0.13, -0.006, -0.009), add(W, [0, 0.03, -0.012]), 0.3);
  const uHead = add(add(W, mul(F.d, -0.0095)), mul(fwd, -0.0120));
  const ulna = S.subtract(
    S.smooth(0.004,
      S.ellipsoid(O, [0.0085, 0.0125, 0.0080], { ...U, m: frameY(A.d, A.lat) }), // olecranon
      S.capsule(O, u1, 0.0075, U),
      S.ellipsoid(F.P(E, 0.012, -0.0085, 0.0075), [0.006, 0.006, 0.005], U), // coronoid process
      S.tube([u1, u2, add(lerp(u2, uHead, 0.55), [0, 0, -0.0012]), uHead], [0.0072, 0.0058, 0.0050, 0.0052], U),
      S.sphere(uHead, 0.0062, U),
      S.cone(uHead, add(add(W, mul(F.d, -0.002)), mul(fwd, -0.0145)), 0.0038, 0.0022, U), // styloid
    ),
    trochlea,
  );
  // ── radius (lateral at the elbow, thumb side (+z) at the wrist)
  const R = T('skel_radius');
  const rh0 = F.P(E, 0.0110, 0.0112, 0.0025), rh1 = F.P(E, 0.0190, 0.0112, 0.0025);
  const rt = F.P(E, 0.036, 0.0095, 0.0010);
  // the distal end widens over the last 4 cm into a broad block (volar–dorsal ≈ 16 mm, across ≈ 29 mm)
  const wr = (along: number, across: number, out = 0): V3 => add(add(add(W, mul(F.d, along)), mul(fwd, across)), [out, 0, 0]);
  const rFlare = wr(-0.050, 0.0068); // (clear of the ulna: a slit narrower than a coarse mesh cell tears)
  const rMid = add(lerp(rt, rFlare, 0.5), mul(F.lat, 0.006));
  const radius = S.subtract(
    S.smooth(0.005,
      S.cylinder(rh0, rh1, 0.0102, { ...R, round: 0.002 }), // head
      S.cone(rh1, rt, 0.0066, 0.0070, R), // neck → tuberosity
      S.sphere(add(rt, mul(F.lat, -0.003)), 0.0068, R), // radial tuberosity
      S.tube([rt, rMid, rFlare, wr(-0.012, 0.0060)], [0.0068, 0.0068, 0.0066, 0.0080], { smooth: 3, ...R }),
      S.cone(rFlare, wr(-0.0055, 0.0000), 0.0040, 0.0080, R),
      S.cone(rFlare, wr(-0.0055, 0.0120), 0.0040, 0.0080, R),
      S.cone(wr(-0.0080, 0.0135), wr(0.0050, 0.0178), 0.0066, 0.0032, R), // styloid
      S.cone(wr(-0.0240, 0.0070, 0.0058), wr(-0.0070, 0.0060, 0.0066), 0.0012, 0.0026, R), // dorsal tubercle
    ),
    S.union(
      S.sphere(F.P(E, -0.0010, 0.0110, 0.0030), 0.0100), // concave head against the capitulum
      S.sphere(uHead, 0.0070), // ulnar notch
      carpalCondyle(0.0008),
    ),
  );
  return S.union(S.tag(ulna, BONE, 'skel_ulna'), S.tag(radius, BONE, 'skel_radius'));
}

// ───────────────────────── joints and blocks of the hand and foot ─────────────────────────

/** Joint gap between neighbouring small bones (m). */
const GAP = 0.0007;

/**
 * A cube-like bone of the wrist or ankle: a well-rounded box (half-sizes r in the frame m) cut by its neighbours,
 * except those of the indices `free`, whose rounded surface it takes up (`hollow`).
 */
interface Block { c: V3; r: V3; m: M3; add?: SdfNode[]; cut?: SdfNode[]; hollow?: SdfNode; free?: number[] }

/** Half-width of a block along the direction n. */
const reach = (b: Block, n: V3) => Math.hypot(...[0, 1, 2].map((i) => b.r[i] * dot([b.m[3 * i], b.m[3 * i + 1], b.m[3 * i + 2]], n)));

/**
 * Interlocking blocks: every pair that would overlap is parted by a plane between them, set by their
 * sizes, so that neighbours face each other with flat joint surfaces GAP apart instead of touching like pebbles.
 */
function blocks(bs: Block[], l: string): SdfNode[] {
  return bs.map((b, i) => {
    const planes: SdfNode[] = [...(b.cut ?? [])];
    bs.forEach((o, j) => {
      if (j === i || b.free?.includes(j) || o.free?.includes(i)) return;
      const v = sub(o.c, b.c), D = len(v), n = norm(v);
      const a = reach(b, n), c = reach(o, n);
      if (a + c <= D - GAP) return;
      planes.push(S.plane(n, dot(n, b.c) + (D * a) / (a + c) - GAP / 2));
    });
    const e = S.smoothInter(0.003, S.ellipsoid(b.c, mul(b.r, 1.16), { m: b.m }), S.box(b.c, mul(b.r, 0.95), { m: b.m, round: 0.5 * Math.min(...b.r) }));
    const solid = S.smoothInter(0.0016, b.add ? S.smooth(0.0025, e, ...b.add) : e, ...planes);
    return S.tag(b.hollow ? S.subtract(solid, b.hollow, 0.0010) : solid, BONE, l);
  });
}

/** The rolling end of a small long bone: two condyles side by side (or one round head: off = 0). */
interface Head { c: V3[]; r: number }
/** Head whose top lies GAP / 2 before the joint j on the axis d; w: the axis the joint turns about. */
const headAt = (j: V3, d: V3, w: V3, r: number, off: number): Head => {
  const c = sub(j, mul(d, r + GAP / 2));
  return { c: off ? [add(c, mul(w, off)), add(c, mul(w, -off))] : [c], r };
};
const headNodes = (h: Head, grow = 0) => h.c.map((c) => S.sphere(c, h.r + grow));

/**
 * A finger or toe bone from joint a to joint b (r: the size, n: towards the palm / sole): a broad base
 * hollowed by the head before it, a waisted shaft wider than deep, and two condyles; the last one ends
 * in a flat spade `tip` before b. Returns its own head for the next bone.
 */
function phalanx(a: V3, b: V3, r: number, n: V3, before: Head, l: string, tip = 0): { node: SdfNode; head: Head } {
  const d = norm(sub(b, a)), w = norm(cross(d, n));
  const m = rows(w, d, cross(w, d));
  const L = len(sub(b, a)) - tip;
  const P = (t: number, u = 0): V3 => add(add(a, mul(d, t)), mul(w, u * r));
  const head = headAt(b, d, w, r * 0.72, r * 0.42);
  const end = tip ? L - r * 0.55 : L - r * 1.1;
  const rs = (tip ? [0.86, 0.62, 0.50, 0.42] : [0.92, 0.72, 0.66, 0.70]).map((x) => x * r);
  const at = [r * 0.8, L * 0.32, L * 0.58, Math.max(end, L * 0.6)];
  const node = S.smooth(r * 0.45,
    S.ellipsoid(P(r * 0.75), [r * 1.28, r * 0.95, r * 1.00], { m }), // base
    ...[1, -1].map((s) => S.tube(at.map((t) => P(t, s * 0.24)), rs)),
    ...(tip ? [S.ellipsoid(P(end), [r * 0.98, r * 0.66, r * 0.44], { m })] : headNodes(head)),
  );
  return { node: S.tag(S.subtract(node, S.union(...headNodes(before, GAP)), 0.0005), BONE, l), head };
}

/**
 * A metacarpal or metatarsal from the centre of its base facet a to the joint b: a block-shaped base
 * (half-widths across × deep; back: its joint facet, sides: the facets towards the neighbouring bases), a waisted
 * shaft bowed away from the palm / sole, a round head.
 */
function metapodial(a: V3, b: V3, r: number, n: V3, base: [number, number], rh: number, back: SdfNode, sides: SdfNode[], l: string, extra: SdfNode[] = []): { node: SdfNode; head: Head } {
  const d = norm(sub(b, a)), w = norm(cross(d, n));
  const L = len(sub(b, a)), m = rows(w, d, cross(w, d));
  const P = (t: number, out = 0): V3 => add(add(a, mul(d, t)), mul(n, -out));
  const head = headAt(b, d, w, rh, 0);
  const node = S.smooth(r * 0.7,
    S.smoothInter(0.0012, S.ellipsoid(P(base[1] * 0.45), [base[0], base[1] * 1.15, base[1]], { m }), ...sides),
    S.tube([P(base[1] * 0.8), P(L * 0.35, r * 0.25), P(L * 0.62, r * 0.25), P(L - rh * 1.2)], [r * 0.92, r * 0.80, r * 0.78, r * 0.98]),
    ...headNodes(head),
    // the small tubercles beside the head
    ...[1, -1].map((s) => S.sphere(add(P(L - rh * 1.7), mul(w, s * rh * 0.55)), rh * 0.45)),
    ...extra,
  );
  return { node: S.tag(S.smoothInter(0.0016, node, back), BONE, l), head };
}

/** Plane facet: solid on the side of p away from n, `back` before p. */
const facet = (p: V3, n: V3, back: number): SdfNode => S.plane(n, dot(norm(n), p) - back);

/** Hand frame: ex ≈ palm normal, ey = down (towards the fingers), ez = forward (thumb side). */
function handFrame() {
  const H = handLayout();
  const m = frameY(H.down, H.palmNormal);
  const at = (along: number, across: number, out = 0): V3 =>
    add(add(add(H.wrist, mul(H.down, along)), mul(H.forward, across)), mul(H.palmNormal, out));
  return { H, m, at };
}

/** The rounded top of the proximal row of the wrist (scaphoid + lunate), which hollows the end of the radius. */
function carpalCondyle(grow: number): SdfNode {
  const { m, at } = handFrame();
  return S.ellipsoid(at(0.0145, 0.0050), [0.0100 + grow, 0.0125 + grow, 0.0180 + grow], { m });
}

function hand(): SdfNode {
  const { H, m, at } = handFrame();
  const thumb = H.digits[0].joints;
  const dTh = norm(sub(thumb[1], thumb[0]));
  const row = 0.0310; // joint line between the wrist and the metacarpals II–V
  const front = facet(at(row, 0), H.down, GAP / 2);
  // radii in the hand frame: [palm-normal, along, across]
  const C = (along: number, across: number, out: number, r: V3, o: Partial<Block> = {}): Block => ({ c: at(along, across, out), r, m, ...o });
  // the round head of the capitate, held by the scaphoid and the lunate
  const headC = at(0.0165, 0.0002), headR = 0.0062, hollow = S.sphere(headC, headR + GAP);
  const parts: SdfNode[] = blocks([
    C(0.0115, 0.0120, 0.0008, [0.0060, 0.0090, 0.0070], { m: frameY(add(H.down, mul(H.forward, 0.45)), H.palmNormal), hollow, free: [6] }), // scaphoid (oblique)
    C(0.0090, -0.0010, 0.0005, [0.0062, 0.0072, 0.0074], { hollow, free: [6] }), // lunate
    C(0.0125, -0.0118, 0.0000, [0.0054, 0.0066, 0.0066], { m: frameY(add(H.down, mul(H.forward, -0.35)), H.palmNormal) }), // triquetrum
    C(0.0125, -0.0125, 0.0070, [0.0038, 0.0044, 0.0040]), // pisiform (palmar)
    C(0.0205, 0.0195, 0.0045, [0.0062, 0.0070, 0.0070], { m: frameY(dTh, H.palmNormal), cut: [facet(thumb[0], dTh, GAP / 2)] }), // trapezium
    C(0.0252, 0.0092, 0.0005, [0.0056, 0.0072, 0.0056], { cut: [front] }), // trapezoid
    C(0.0250, -0.0006, 0.0000, [0.0062, 0.0090, 0.0066], { cut: [front], add: [S.sphere(headC, headR)] }), // capitate
    // hamate (a wedge between the triquetrum and the capitate) with its hook
    C(0.0250, -0.0122, 0.0002, [0.0060, 0.0088, 0.0074], { m: frameY(add(H.down, mul(H.forward, -0.25)), H.palmNormal), cut: [front], add: [S.capsule(at(0.0255, -0.0110, 0.0030), at(0.0270, -0.0105, 0.0072), 0.0022)] }),
  ], 'skel_carpals');
  const across = [0, 0.0085, -0.0010, -0.0100, -0.0178];
  const back = facet(at(row, 0), mul(H.down, -1), GAP / 2);
  H.digits.forEach((dg: Digit, k: number) => {
    const j = dg.joints;
    const r = dg.radius * 0.45;
    const isThumb = dg.name === 'thumb';
    // (the pad of the thumb faces the fingers, not the palm)
    const n = isThumb ? norm(add(mul(H.palmNormal, 0.66), mul(H.forward, -0.75))) : H.palmNormal;
    // side facets between the neighbouring bases
    const sides = isThumb ? [] : [k - 1, k + 1].filter((q) => q >= 1 && q <= 4)
      .map((q) => facet(at(row, (across[k] + across[q]) / 2), mul(H.forward, Math.sign(across[q] - across[k])), GAP / 2));
    const mc = isThumb
      ? metapodial(j[0], j[1], r, n, [r * 1.32, r * 1.20], r * 1.14, facet(j[0], mul(dTh, -1), GAP / 2), [], 'skel_metacarpals')
      : metapodial(at(row, across[k], 0.0003), j[0], r * 0.98, n, [k === 4 ? 0.0052 : 0.0060, 0.0056], r * 1.16, back, sides, 'skel_metacarpals');
    parts.push(mc.node);
    let prev = mc.head;
    const f = isThumb ? [0, 0.98, 0.85] : [0.95, 0.80, 0.71]; // (the first joint of the thumb is the base of its metacarpal)
    for (let i = isThumb ? 1 : 0; i < j.length - 1; i++) {
      const last = i === j.length - 2;
      const ph = phalanx(j[i], j[i + 1], r * f[i], n, prev, 'skel_phalanges_hand', last ? (isThumb ? 0.0035 : 0.0030) : 0);
      parts.push(ph.node); prev = ph.head;
    }
  });
  return S.union(...parts);
}

// ───────────────────────── lower limb ─────────────────────────

export const FEMORAL_HEAD_R = 0.0235;

function femur(): SdfNode {
  const Hp = LIMBS.hip, K = LIMBS.knee;
  const L = T('skel_femur');
  const neckEnd: V3 = [0.1200, 0.8845, -0.0010];
  const s0: V3 = [0.1285, 0.8600, -0.0030];
  const s1: V3 = [0.1130, 0.6800, 0.0040];
  const s2: V3 = add(K, [0.0000, 0.1050, -0.0030]);
  const prox = S.smooth(0.010,
    S.sphere(Hp, FEMORAL_HEAD_R, L),
    S.capsule(Hp, neckEnd, 0.0135, L), // neck
    S.cone([0.1285, 0.8680, -0.0060], [0.1372, 0.8985, -0.0110], 0.0140, 0.0095, L), // greater trochanter
    S.cone([0.1240, 0.8460, -0.0070], [0.1135, 0.8430, -0.0165], 0.0105, 0.0052, L), // lesser trochanter
    S.tube([[0.1340, 0.8900, -0.0170], [0.1240, 0.8660, -0.0165], [0.1150, 0.8460, -0.0165]], 0.0042, L), // intertrochanteric crest
    S.cone(neckEnd, s0, 0.0160, 0.0142, L),
  );
  const shaft = S.smooth(0.005,
    S.tube([s0, s1, s2, add(K, [0, 0.0400, -0.0020])], [0.0140, 0.0126, 0.0130, 0.0150], { smooth: 4, ...L }),
    // linea aspera: the rough ridge along the back of the shaft
    S.tube([[0.1245, 0.8250, -0.0140], [0.1130, 0.6900, -0.0075], add(K, [0.0010, 0.1250, -0.0130])], [0.0026, 0.0036, 0.0024], { smooth: 3, ...L }),
  );
  const dist = S.subtract(
    S.smooth(0.006,
      // the lower third flares into the two condyles, flat behind (the popliteal surface)
      // (the cones start inside the shaft, thinner than it by the blend: no step where they leave it)
      S.cone(lerp(s2, s1, 0.65), add(K, [-0.0165, 0.0340, -0.0040]), 0.0066, 0.0155, L),
      S.cone(lerp(s2, s1, 0.65), add(K, [0.0165, 0.0340, -0.0030]), 0.0066, 0.0150, L),
      S.ellipsoid(add(K, [-0.0205, 0.0195, -0.0060]), [0.0130, 0.0190, 0.0225], L), // medial condyle
      S.ellipsoid(add(K, [0.0205, 0.0200, -0.0050]), [0.0130, 0.0185, 0.0215], L), // lateral condyle
      S.ellipsoid(add(K, [0, 0.0310, 0.0110]), [0.0215, 0.0185, 0.0120], L), // patellar surface
      S.sphere(add(K, [-0.0300, 0.0300, -0.0040]), 0.0075, L), // medial epicondyle
      S.sphere(add(K, [0.0300, 0.0300, -0.0030]), 0.0068, L), // lateral epicondyle
    ),
    S.union(
      S.capsule(add(K, [0, 0.0110, -0.0300]), add(K, [0, 0.0130, 0.0020]), 0.0068), // intercondylar notch
      S.capsule(add(K, [-0.012, 0.0420, 0.0270]), add(K, [0.012, 0.0420, 0.0270]), 0.0030), // trochlear groove
    ),
  );
  return S.tag(S.smooth(0.005, prox, S.smooth(0.008, shaft, dist)), BONE, 'skel_femur');
}

function patella(): SdfNode {
  const K = LIMBS.knee;
  const m = frameY([0, 1, 0.25]);
  return S.tag(S.smooth(0.006,
    S.ellipsoid(add(K, [0.0005, 0.0310, 0.0395]), [0.0205, 0.0190, 0.0088], { m }),
    S.cone(add(K, [0.0005, 0.0260, 0.0385]), add(K, [0.0005, 0.0100, 0.0350]), 0.0095, 0.0036), // apex
    S.ellipsoid(add(K, [0.0025, 0.0310, 0.0350]), [0.0120, 0.0140, 0.0070], { m }), // ridge between the two facets behind
  ), BONE, 'skel_patella');
}

function legBones(): SdfNode {
  const K = LIMBS.knee, A = LIMBS.ankle;
  const Ti = T('skel_tibia');
  const tTop = add(K, [0, -0.050, 0.003]);
  const tBot = add(A, [-0.0025, 0.040, 0.0020]);
  // triangular shaft: a core and three rounded borders (the anterior one is the shin crest), fading out downwards
  const st = [0, 0.25, 0.5, 0.75, 1];
  const border = (dx: number, dz: number, r: number) =>
    S.tube(st.map((t, i) => add(lerp(tTop, tBot, t), mul([dx, 0, dz] as V3, [1.12, 1.05, 1, 0.90, 0.60][i]))), st.map((t) => r + 0.0015 * Math.max(0, t - 0.75) * 4), Ti);
  const shaft = S.smooth(0.004,
    S.tube([tTop, lerp(tTop, tBot, 0.5), tBot], [0.0112, 0.0094, 0.0100], Ti),
    border(0.0010, 0.0082, 0.0042),
    border(-0.0066, -0.0046, 0.0050),
    border(0.0066, -0.0046, 0.0050),
  );
  const tibia = S.subtract(S.smooth(0.006,
    // plateau: two condyles on flaring metaphysis, the tibial tuberosity a swelling at the top of the crest
    S.ellipsoid(add(K, [-0.0150, -0.0150, -0.0025]), [0.0208, 0.0112, 0.0235], Ti),
    S.ellipsoid(add(K, [0.0150, -0.0150, -0.0020]), [0.0205, 0.0110, 0.0220], Ti),
    S.cone(add(K, [-0.0165, -0.0210, -0.0030]), add(tTop, [0, -0.035, 0]), 0.0150, 0.0060, Ti),
    S.cone(add(K, [0.0165, -0.0210, -0.0030]), add(tTop, [0, -0.035, 0]), 0.0145, 0.0060, Ti),
    S.cone(add(K, [0, -0.0220, -0.0010]), add(tTop, [0, -0.020, 0]), 0.0190, 0.0065, Ti),
    S.sphere(add(K, [0.0, -0.0055, -0.0015]), 0.0048, Ti), // intercondylar eminence
    S.smooth(0.012, shaft, S.cone(add(K, [0.0005, -0.0370, 0.0170]), add(K, [0.0010, -0.0740, 0.0125]), 0.0085, 0.0040, Ti)),
    // distal end: widening over the last 4 cm, the medial malleolus running on from its side
    S.cone(add(tBot, [0, 0.030, 0]), add(A, [-0.0050, 0.0225, 0.0030]), 0.0055, 0.0145, Ti),
    S.cone(add(tBot, [0, 0.025, 0]), add(A, [0.0010, 0.0220, -0.0020]), 0.0055, 0.0140, Ti),
    S.cone(add(A, [-0.0135, 0.0230, 0.0010]), add(A, [-0.0200, -0.0040, 0.0010]), 0.0080, 0.0048, Ti), // medial malleolus
  ), S.offset(talus(), 0.0016), 0.0008);
  const Fi = T('skel_fibula');
  const fHead = add(K, [0.0300, -0.0355, -0.0135]);
  const fMall = add(A, [0.0215, -0.0060, -0.0085]);
  const fLow = add(fMall, [-0.0006, 0.008, 0.0004]);
  // (the lower third keeps ≥ 2.5 mm under the skin)
  const fAt = (t: number, k: number): V3 => add(lerp(fHead, fLow, t), [-0.0009 * k, 0, 0.0005 * k]);
  const fibula = S.subtract(S.smooth(0.004,
    S.cone(add(fHead, [0, -0.004, 0]), add(fHead, [0.0004, 0.0045, -0.0010]), 0.0064, 0.0046, Fi), // head with its apex
    S.tube([fHead, fAt(0.10, 0), fAt(0.5, 0), fAt(0.82, 1), fAt(0.93, 1), fLow],
      [0.0058, 0.0050, 0.0052, 0.0052, 0.0060, 0.0066], Fi),
    S.ellipsoid(fMall, [0.0065, 0.0142, 0.0080], Fi), // lateral malleolus
  ), S.offset(talus(), 0.0014), 0.0008);
  return S.union(S.tag(tibia, BONE, 'skel_tibia'), S.tag(fibula, BONE, 'skel_fibula'));
}

/** Talus: the pulley between the malleoli, the body and the neck down to the round head. */
function talus(): SdfNode {
  const A = LIMBS.ankle;
  const L = T('skel_talus');
  return S.subtract(S.smooth(0.006,
    S.cylinder(add(A, [-0.0125, -0.0085, -0.0015]), add(A, [0.0105, -0.0085, -0.0015]), 0.0160, { round: 0.004, ...L }), // trochlea
    S.ellipsoid(add(A, [-0.0010, -0.0150, -0.0025]), [0.0150, 0.0112, 0.0190], L), // body with the posterior process
    S.capsule(add(A, [-0.0030, -0.0110, 0.0100]), TALUS_HEAD, 0.0085, L), // neck
    S.sphere(TALUS_HEAD, 0.0102, L),
  ), S.torus(add(A, [-0.0010, -0.0085, -0.0015]), 0.0190, 0.0036, { axis: [1, 0, 0] }), 0.004);
}
const TALUS_HEAD: V3 = [0.0885, 0.0590, 0.0200];

function foot(): SdfNode {
  const F = footLayout();
  const L = T('skel_calcaneus');
  const tal = talus();
  const calc = S.subtract(S.smooth(0.009,
    S.ellipsoid([0.1000, 0.0290, -0.0570], [0.0145, 0.0185, 0.0140], L), // tuberosity (heel)
    S.capsule([0.1010, 0.0345, -0.0450], [0.1040, 0.0370, -0.0150], 0.0130, L), // body
    S.ellipsoid([0.1035, 0.0480, -0.0200], [0.0120, 0.0100, 0.0150], L), // posterior facet under the talus
    S.cone([0.1040, 0.0380, -0.0120], [0.1115, 0.0315, 0.0140], 0.0130, 0.0112, L), // anterior process
    S.cone([0.1000, 0.0460, -0.0140], [0.0870, 0.0490, -0.0120], 0.0060, 0.0042, L), // sustentaculum tali
  ), S.offset(tal, 0.0011), 0.0006);
  // the row of the metatarsal bases: along the front of the cuneiforms (I–III) and of the cuboid (IV–V)
  const mZ: V3 = [0, 0, 1], mCub: V3 = norm([0.40, 0, 0.92]);
  const bases: V3[] = [[0.0760, 0.0390, 0.0630], [0.0885, 0.0450, 0.0595], [0.0995, 0.0430, 0.0605], [0.1095, 0.0365, 0.0560], [0.1200, 0.0290, 0.0515]];
  const fronts = bases.map((p, k) => [p, k < 3 ? mZ : mCub] as const);
  const I: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const tarsals = blocks([
    { c: [0.0855, 0.0545, 0.0330], r: [0.0150, 0.0118, 0.0098], m: frameY([0.25, 1, 0]) }, // navicular
    { c: [0.0768, 0.0400, 0.0510], r: [0.0068, 0.0112, 0.0140], m: frameY([0.22, 1, 0]), cut: [facet(fronts[0][0], mZ, GAP / 2)] }, // medial cuneiform
    { c: [0.0880, 0.0465, 0.0500], r: [0.0076, 0.0100, 0.0125], m: I, cut: [facet(fronts[1][0], mZ, GAP / 2)] }, // intermediate cuneiform
    { c: [0.0992, 0.0440, 0.0495], r: [0.0076, 0.0108, 0.0135], m: I, cut: [facet(fronts[2][0], mZ, GAP / 2)] }, // lateral cuneiform
    { c: [0.1130, 0.0325, 0.0385], r: [0.0112, 0.0118, 0.0165], m: I, cut: [facet(fronts[3][0], mCub, GAP / 2)] }, // cuboid
  ], 'skel_tarsals').map((b) => S.tag(S.subtract(b, S.offset(S.union(tal, calc), 0.0009), 0.0006), BONE, 'skel_tarsals'));
  const parts: SdfNode[] = [S.tag(tal, BONE, 'skel_talus'), S.tag(calc, BONE, 'skel_calcaneus'), ...tarsals];
  const sole: V3 = [0, -1, 0];
  F.toes.forEach((t: Digit, k: number) => {
    const j = t.joints;
    const r = t.radius * 0.45;
    const head: V3 = add(j[0], [0, -0.0040, 0.0010]);
    const [a, back] = fronts[k];
    const sides = [k - 1, k + 1].filter((q) => q >= 0 && q <= 4).map((q) => {
      const mid = lerp(a, bases[q], 0.5), side = norm([bases[q][0] - a[0], 0, 0]);
      return facet(mid, side, GAP / 2);
    });
    const mt = metapodial(a, head, k === 0 ? 0.0062 : 0.0039, sole, k === 0 ? [0.0074, 0.0094] : [0.0064, 0.0078], k === 0 ? 0.0070 : 0.0050,
      facet(a, mul(back, -1), GAP / 2), sides, 'skel_metatarsals',
      k === 4 ? [S.cone([0.1215, 0.0280, 0.0550], [0.1272, 0.0250, 0.0490], 0.0055, 0.0042)] : []); // the tuberosity of the fifth
    parts.push(mt.node);
    let prev = mt.head;
    const jj = [head, ...j.slice(1)];
    for (let i = 0; i < jj.length - 1; i++) {
      const last = i === jj.length - 2;
      const ph = phalanx(jj[i], jj[i + 1], r * (k === 0 ? 0.95 : 1) * (1 - 0.12 * i), sole, prev, 'skel_phalanges_foot', last ? 0.0030 : 0);
      parts.push(ph.node); prev = ph.head;
    }
  });
  return S.union(...parts);
}

/** Thin articular cartilage caps + menisci, for joint surfaces (tissue 'cartilage'). */
function jointCartilage(): SdfNode {
  const K = LIMBS.knee;
  const men = (cx: number) => S.arc(add(K, [cx, -0.0020, -0.0020]), 0.0110, 0.0028, 2.4, { m: rows([1, 0, 0], [0, 0, -1], [0, 1, 0]) });
  return S.tag(S.union(men(-0.0190), men(0.0190)), CART, 'skel_meniscus');
}

export function limbs(): SdfNode {
  const left = S.union(humerus(), forearm(), hand(), femur(), patella(), legBones(), foot(), jointCartilage());
  return S.bilateral(left);
}

