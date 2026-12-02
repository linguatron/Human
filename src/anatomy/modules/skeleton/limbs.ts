/**
 * Limb bones (left side authored, mirrored): humerus, radius, ulna, carpals, metacarpals, phalanges;
 * femur, patella, tibia, fibula, tarsals, metatarsals, phalanges. Positions come from LIMBS,
 * handLayout() and footLayout(); bones lie on the joint lines with small joint gaps.
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import { frameY } from '../../../sdf/math';
import { LIMBS, handLayout, footLayout, type Digit } from '../../landmarks';
import { BONE, CART, add, sub, mul, norm, lerp, cross, rows } from './util';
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
  const shaftTop = F.P(Sh, 0.040, 0.005, 0.000), shaftMid = F.P(Sh, 0.150, 0.0035, 0.002), shaftBot = F.P(E, -0.040, 0.000, -0.002);
  const prox = S.smooth(0.004,
    S.sphere(Sh, HUMERAL_HEAD_R, L),
    S.sphere(F.P(Sh, 0.006, 0.0165, 0.004), 0.0125, L), // greater tubercle
    S.sphere(F.P(Sh, 0.012, 0.004, 0.0160), 0.0072, L), // lesser tubercle
    S.cone(F.P(Sh, 0.012, 0.006, 0.0), shaftTop, 0.0170, 0.0120, L), // surgical neck
  );
  const shaft = S.smooth(0.004,
    S.tube([shaftTop, shaftMid, shaftBot], [0.0118, 0.0110, 0.0112], L),
    S.ellipsoid(F.P(Sh, 0.120, 0.0090, 0.003), [0.004, 0.016, 0.006], { ...L, m: frameY(F.d, F.lat) }), // deltoid tuberosity
  );
  const ME = F.P(E, -0.008, -0.0300, -0.002), LE = F.P(E, -0.008, 0.0235, -0.001);
  const dist = S.subtract(
    S.smooth(0.005,
      S.cone(shaftBot, ME, 0.0095, 0.0068, L), S.cone(shaftBot, LE, 0.0090, 0.0058, L),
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
  const uHead = add(add(W, mul(F.d, -0.011)), mul(fwd, -0.0120));
  const ulna = S.subtract(
    S.smooth(0.004,
      S.ellipsoid(O, [0.0085, 0.0125, 0.0080], { ...U, m: frameY(A.d, A.lat) }), // olecranon
      S.capsule(O, u1, 0.0075, U),
      S.ellipsoid(F.P(E, 0.012, -0.0085, 0.0075), [0.006, 0.006, 0.005], U), // coronoid process
      S.tube([u1, u2, uHead], [0.0072, 0.0060, 0.0052], U),
      S.sphere(uHead, 0.0062, U),
      S.cone(uHead, add(add(W, mul(F.d, -0.002)), mul(fwd, -0.0145)), 0.0038, 0.0022, U), // styloid
    ),
    trochlea,
  );
  // ── radius (lateral at the elbow, thumb side (+z) at the wrist)
  const R = T('skel_radius');
  const rh0 = F.P(E, 0.0110, 0.0112, 0.0025), rh1 = F.P(E, 0.0190, 0.0112, 0.0025);
  const rt = F.P(E, 0.036, 0.0095, 0.0010);
  const rDist = add(add(W, mul(F.d, -0.012)), mul(fwd, 0.0060));
  const rMid = add(lerp(rt, rDist, 0.5), mul(F.lat, 0.006));
  const radius = S.subtract(
    S.smooth(0.004,
      S.cylinder(rh0, rh1, 0.0102, { ...R, round: 0.002 }), // head
      S.cone(rh1, rt, 0.0066, 0.0070, R), // neck → tuberosity
      S.sphere(add(rt, mul(F.lat, -0.003)), 0.0068, R), // radial tuberosity
      S.tube([rt, rMid, rDist], [0.0068, 0.0070, 0.0085], { smooth: 3, ...R }),
      S.ellipsoid(rDist, [0.0105, 0.0090, 0.0150], { ...R, m: frameY(F.d, [-1, 0, 0]) }), // broad distal end
      S.cone(rDist, add(add(W, mul(F.d, 0.004)), mul(fwd, 0.0175)), 0.0060, 0.0028, R), // styloid
    ),
    S.sphere(F.P(E, -0.0010, 0.0110, 0.0030), 0.0100), // concave head against the capitulum
  );
  return S.union(S.tag(ulna, BONE, 'skel_ulna'), S.tag(radius, BONE, 'skel_radius'));
}

/** Bone segment between two joint centres with ~gap mm free at each end, knobbed ends. */
function phalanx(a: V3, b: V3, r: number, gapA: number, gapB: number, lab: string, tipEnd = false): SdfNode {
  const d = norm(sub(b, a));
  const p0 = add(a, mul(d, gapA)), p1 = sub(b, mul(d, gapB));
  const L = T(lab);
  return S.smooth(0.0015,
    S.cone(p0, p1, r * 1.0, r * (tipEnd ? 0.8 : 0.78), L),
    S.sphere(add(p0, mul(d, r * 0.6)), r * 1.18, L), // base
    tipEnd ? S.ellipsoid(sub(p1, mul(d, r * 0.3)), [r * 1.05, r * 0.7, r * 0.9], { ...L, m: frameY(d) }) : S.sphere(sub(p1, mul(d, r * 0.55)), r * 1.05, L),
  );
}

function hand(): SdfNode {
  const H = handLayout();
  const m = frameY(H.down, H.palmNormal); // ex ≈ palm normal, ey = down, ez = forward (thumb side)
  const at = (along: number, across: number, out = 0): V3 =>
    add(add(add(H.wrist, mul(H.down, along)), mul(H.forward, across)), mul(H.palmNormal, out));
  const C = (c: V3, r: V3) => S.ellipsoid(c, r, { m, t: BONE, l: 'skel_carpals' });
  // radii order in local frame: [palm-normal, along, across]
  const carpals = S.union(
    C(at(0.0100, 0.0105, 0.0000), [0.0052, 0.0068, 0.0055]), // scaphoid
    C(at(0.0090, 0.0000, 0.0005), [0.0055, 0.0055, 0.0050]), // lunate
    C(at(0.0110, -0.0105, 0.0005), [0.0050, 0.0050, 0.0048]), // triquetrum
    C(at(0.0120, -0.0120, 0.0065), [0.0034, 0.0034, 0.0034]), // pisiform (palmar)
    C(at(0.0240, 0.0165, 0.0025), [0.0052, 0.0060, 0.0055]), // trapezium
    C(at(0.0250, 0.0072, 0.0005), [0.0050, 0.0055, 0.0042]), // trapezoid
    C(at(0.0260, -0.0015, 0.0000), [0.0058, 0.0080, 0.0050]), // capitate
    C(at(0.0250, -0.0115, 0.0005), [0.0055, 0.0068, 0.0050]), // hamate
    C(at(0.0270, -0.0105, 0.0060), [0.0028, 0.0030, 0.0025]), // hook of hamate
  );
  const parts: SdfNode[] = [carpals];
  H.digits.forEach((dg: Digit, k: number) => {
    const j = dg.joints;
    const r = dg.radius * 0.45;
    if (dg.name === 'thumb') {
      parts.push(phalanx(j[0], j[1], r * 1.02, 0.004, 0.0015, 'skel_metacarpals'));
      parts.push(phalanx(j[1], j[2], r * 0.98, 0.0015, 0.0012, 'skel_phalanges_hand'));
      parts.push(phalanx(j[2], j[3], r * 0.85, 0.0012, 0.0035, 'skel_phalanges_hand', true));
    } else {
      const across = [0, 0.0072, -0.0015, -0.0105, -0.0175][k];
      const base = at(0.031, across, 0.0005);
      parts.push(phalanx(base, j[0], r * 0.98, 0.0, 0.0015, 'skel_metacarpals'));
      parts.push(phalanx(j[0], j[1], r * 0.95, 0.0015, 0.0012, 'skel_phalanges_hand'));
      parts.push(phalanx(j[1], j[2], r * 0.82, 0.0012, 0.0010, 'skel_phalanges_hand'));
      parts.push(phalanx(j[2], j[3], r * 0.72, 0.0010, 0.0030, 'skel_phalanges_hand', true));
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
  const s2: V3 = add(K, [0.0000, 0.0700, -0.0030]);
  const prox = S.smooth(0.006,
    S.sphere(Hp, FEMORAL_HEAD_R, L),
    S.capsule(Hp, neckEnd, 0.0140, L), // neck
    S.ellipsoid([0.1365, 0.8930, -0.0090], [0.0110, 0.0175, 0.0145], L), // greater trochanter
    S.sphere([0.1135, 0.8430, -0.0175], 0.0070, L), // lesser trochanter
    S.cone(neckEnd, s0, 0.0165, 0.0145, L),
  );
  const shaft = S.tube([s0, s1, s2], [0.0140, 0.0128, 0.0140], { smooth: 4, ...L });
  const dist = S.subtract(
    S.smooth(0.006,
      S.cone(s2, add(K, [0, 0.032, -0.002]), 0.0145, 0.0200, L),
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
  return S.tag(S.smooth(0.005, prox, shaft, dist), BONE, 'skel_femur');
}

function patella(): SdfNode {
  const K = LIMBS.knee;
  return S.tag(S.ellipsoid(add(K, [0.0005, 0.0285, 0.0395]), [0.0205, 0.0225, 0.0092], { m: frameY([0, 1, 0.25]) }), BONE, 'skel_patella');
}

function legBones(): SdfNode {
  const K = LIMBS.knee, A = LIMBS.ankle;
  const Ti = T('skel_tibia');
  const tTop = add(K, [0, -0.040, 0.004]);
  const tBot = add(A, [-0.0025, 0.040, 0.0020]);
  const tibia = S.smooth(0.005,
    S.ellipsoid(add(K, [-0.0010, -0.0135, -0.0020]), [0.0360, 0.0105, 0.0245], Ti), // plateau (condyles)
    S.cone(add(K, [0, -0.020, -0.002]), tTop, 0.0220, 0.0145, Ti),
    S.sphere(add(K, [0.0, -0.0040, -0.0015]), 0.0045, Ti), // intercondylar eminence
    S.ellipsoid(add(K, [0.0005, -0.0410, 0.0255]), [0.0080, 0.0110, 0.0060], Ti), // tibial tuberosity
    S.tube([tTop, lerp(tTop, tBot, 0.5), tBot], [0.0135, 0.0118, 0.0120], Ti),
    // anterior border (shin crest)
    S.tube([add(K, [0, -0.050, 0.0150]), add(lerp(tTop, tBot, 0.45), [0, 0, 0.0085]), add(tBot, [0, 0.03, 0.0060])], [0.0040, 0.0040, 0.0030], Ti),
    S.ellipsoid(add(A, [-0.0030, 0.0215, 0.0010]), [0.0165, 0.0135, 0.0150], Ti), // distal end
    S.cone(add(A, [-0.0150, 0.0170, 0.0010]), add(A, [-0.0205, -0.0040, 0.0010]), 0.0068, 0.0046, Ti), // medial malleolus
  );
  const Fi = T('skel_fibula');
  const fHead = add(K, [0.0300, -0.0355, -0.0135]);
  const fMall = add(A, [0.0215, -0.0060, -0.0085]);
  const fibula = S.smooth(0.004,
    S.sphere(fHead, 0.0066, Fi),
    S.tube([fHead, lerp(fHead, fMall, 0.5), add(fMall, [0, 0.03, 0])], [0.0058, 0.0055, 0.0060], Fi),
    S.ellipsoid(fMall, [0.0065, 0.0140, 0.0080], Fi), // lateral malleolus
  );
  return S.union(S.tag(tibia, BONE, 'skel_tibia'), S.tag(fibula, BONE, 'skel_fibula'));
}

function foot(): SdfNode {
  const F = footLayout();
  const A = F.ankle;
  const E = (c: V3, r: V3, l: string, ax?: V3) => S.ellipsoid(c, r, { t: BONE, l, ...(ax ? { m: frameY(ax) } : {}) });
  const talus = S.smooth(0.003,
    E(add(A, [0, -0.0030, -0.0020]), [0.0140, 0.0118, 0.0170], 'skel_talus'),
    S.capsule(add(A, [-0.002, -0.004, 0.008]), [0.0890, 0.0590, 0.0200], 0.0088, T('skel_talus')),
    S.sphere([0.0885, 0.0590, 0.0215], 0.0102, T('skel_talus')),
  );
  const calc = S.smooth(0.005,
    E([0.1020, 0.0355, -0.0290], [0.0140, 0.0170, 0.0335], 'skel_calcaneus', [0, 1, -0.25]),
    E([0.1000, 0.0290, -0.0585], [0.0150, 0.0185, 0.0125], 'skel_calcaneus'), // tuberosity (heel)
    E([0.0870, 0.0500, -0.0200], [0.0065, 0.0042, 0.0090], 'skel_calcaneus'), // sustentaculum tali
    E([0.1100, 0.0300, 0.0080], [0.0110, 0.0110, 0.0120], 'skel_calcaneus'), // anterior process
  );
  const tarsals = S.union(
    E([0.0855, 0.0545, 0.0340], [0.0118, 0.0100, 0.0058], 'skel_tarsals'), // navicular
    E([0.0745, 0.0400, 0.0500], [0.0065, 0.0110, 0.0098], 'skel_tarsals'), // medial cuneiform
    E([0.0870, 0.0470, 0.0490], [0.0055, 0.0082, 0.0080], 'skel_tarsals'), // intermediate cuneiform
    E([0.0990, 0.0450, 0.0510], [0.0060, 0.0090, 0.0088], 'skel_tarsals'), // lateral cuneiform
    E([0.1145, 0.0320, 0.0395], [0.0090, 0.0100, 0.0120], 'skel_tarsals'), // cuboid
  );
  const bases: V3[] = [[0.0745, 0.0395, 0.0640], [0.0885, 0.0450, 0.0610], [0.0995, 0.0430, 0.0620], [0.1100, 0.0360, 0.0565], [0.1205, 0.0290, 0.0510]];
  const parts: SdfNode[] = [talus, calc, tarsals];
  F.toes.forEach((t: Digit, k: number) => {
    const j = t.joints;
    const r = t.radius * 0.45;
    const head: V3 = add(j[0], [0, -0.0040, -0.0010]);
    parts.push(phalanx(bases[k], head, k === 0 ? 0.0062 : 0.0039, 0.0, 0.0, 'skel_metatarsals'));
    if (k === 4) parts.push(S.sphere([0.1265, 0.0245, 0.0505], 0.0055, T('skel_metatarsals'))); // 5th MT tuberosity
    const jj = [head, ...j.slice(1)];
    for (let i = 0; i < jj.length - 1; i++) {
      const last = i === jj.length - 2;
      parts.push(phalanx(jj[i], jj[i + 1], r * (1 - 0.12 * i), i === 0 ? 0.0055 : 0.0010, last ? 0.0030 : 0.0010, 'skel_phalanges_foot', last));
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

