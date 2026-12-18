/**
 * Head & face of the body hull.
 *
 * The cranium is the shared brain envelope inflated by 14.5 mm (so the skull and brain built by other
 * modules always fit inside), with a soft-tissue filler that keeps the occiput convex. The face is
 * sculpted from a few large, strongly blended volumes (cheeks/zygoma, maxilla, mandible arch, masseters,
 * temples) plus finer details with small blend radii (brows, lids, nose, lips); their sizes keep a
 * realistic soft-tissue depth over the facial skeleton (checked with ./bones.ts head).
 * Orbital depressions are smooth-subtracted before the lids are added.
 * The palpebral fissures, eyeball pockets and the mouth slit are carved out at the very end so the
 * eyeballs (eye module) and the oral cavity (digestive module) open to the outside.
 * Only the left half is authored; S.bilateral()/S.mirrorX() produce the right half.
 */
import type { SdfNode, V3 } from '../../../sdf/types';
import * as S from '../../../sdf/build';
import { HEAD, brainEnvelope } from '../../landmarks';
import { half, ellRot, ellAlong, add } from './util';

/** Eyeball pocket radius (eyeball r = 12 mm + 0.35 mm conjunctival gap: the lids rest on the globe;
 *  body/check.ts wants ≥ 0.3 mm of clearance so the skin mesh never touches the eyeball). */
export const EYE_POCKET_R = HEAD.eyeRadius + 0.00035;
/** The pocket only covers the front of the eyeball (z > eye.z − POCKET_BACK) so that the skin shell
 *  does not wrap the back of the eyeball (which would reach into the orbit / brain envelope). */
export const POCKET_BACK = 0.003;

/** Hairline plane: scalp lies where y − 0.818·z > 1.658 (trichion ≈ 1.719 — ≈ 64 mm above the
 *  glabella, the upper facial third —, temples ≈ 1.685, nape ≈ 1.585). */
const HAIR = (): SdfNode => half([0, -1, 0.818], [0, 1.658, 0]);
/** Occipital part of the scalp: y + 0.9·z < 1.62. */
const OCC = (): SdfNode => half([0, 1, 0.9], [0, 1.62, 0]);

/**
 * Region cap: `n` inflated by `eps` (tens of µm) and hard-clipped by the half-spaces. It wins the
 * nearest-surface test (tissue/label) inside the region; the drawn surface does not move at all (the
 * copy is label-only), so there is no crease of a smooth fade and no step at the region border.
 */
function regionCap(n: SdfNode, eps: number, t: string, l: string, ...halves: SdfNode[]): SdfNode {
  // label-only (sdf/build.ts labelOnly): meshing, collisions and the hull depth skip the copy; it may
  // change the tissue (scalp over skin), so the mesher's material pass keeps it
  return S.labelOnly(S.tag(S.inter(S.offset(n, eps), ...halves), t, l), { tissue: true });
}

function cranium(): SdfNode {
  // the envelope's cerebrum and cerebellum leave a waist at the back; a soft-tissue filler over the
  // occipital squama/nuchal muscles keeps the back of the head convex
  const C = S.smooth(0.016,
    S.offset(brainEnvelope(), 0.0145),
    S.ellipsoid([0, 1.650, -0.050], [0.056, 0.040, 0.057]),
  );
  // region tagging with caps: copies inflated by a few tens of µm, hard-clipped to their region. The
  // copy is parallel to the surface, so the region border is only a tissue/label border (a smoothly
  // faded copy crossed the surface at a small angle there: a visible crease along the hairline).
  // below the hairline the cranium is temple at the sides and forehead only at the front (z > 4.5 cm)
  return S.union(
    S.tag(C, 'skin', 'body_temple'),
    regionCap(C, 0.00002, 'skin', 'body_forehead', half([0, 0, -1], [0, 0, 0.045])),
    regionCap(C, 0.00004, 'scalp', 'body_scalp', HAIR()),
    regionCap(C, 0.00006, 'scalp', 'body_occiput', HAIR(), OCC()),
  );
}

/** Large left-side volumes of the lateral head and face (mirrored later). */
function faceMassL(): SdfNode[] {
  return [
    // temporal region + skin around the ear canal opening (passes through HEAD.earCanalEntryL)
    S.ellipsoid([0.0377, 1.619, -0.012], [0.0315, 0.040, 0.048], { l: 'body_temple' }),
    // mastoid region behind the ear
    S.ellipsoid([0.040, 1.590, -0.036], [0.022, 0.030, 0.028], { l: 'body_mastoid' }),
    // lateral orbital rim / zygomatic body (fills the side of the face between the eye and the ear)
    ellRot([0.049, 1.6225, 0.040], [0.019, 0.021, 0.030], 0, 0.45, 0, { l: 'body_cheek' }),
  ];
}

/**
 * Side of the lower face (left): zygomatic arch, skin over the jaw joint, masseter, ramus.
 * Blended with a smaller radius than the head core so the skin at the ear canal entry stays put.
 */
function jawSideL(): SdfNode[] {
  return [
    // zygomatic arch (stops ~2 cm in front of the ear canal)
    S.capsule([0.0565, 1.6152, 0.040], [0.0625, 1.6150, 0.016], 0.0090, { l: 'body_cheek' }),
    // skin in front of the ear over the jaw joint (tragus region)
    S.ellipsoid([0.0565, 1.6010, 0.0110], [0.0115, 0.0150, 0.0110], { l: 'body_jaw' }),
  ];
}

/** Mandible arch: gonion → chin → gonion (the lower border rises towards the chin: menton ≈ 46 mm below the stomion). */
function jawArch(): SdfNode {
  const half1: [V3, number][] = [
    [[0.0468, 1.5530, 0.000], 0.0110],
    [[0.0398, 1.5402, 0.040], 0.0115],
    [[0.0225, 1.5352, 0.0595], 0.0124],
    [[0.0, 1.5352, 0.0685], 0.0126],
  ];
  const pts: V3[] = [], rs: number[] = [];
  for (const [p, r] of half1) { pts.push(p); rs.push(r); }
  for (let i = half1.length - 2; i >= 0; i--) { const [p, r] = half1[i]; pts.push([-p[0], p[1], p[2]]); rs.push(r); }
  return S.tube(pts, rs, { l: 'body_jaw', smooth: 3 });
}

function midFace(): SdfNode[] {
  return [
    // lower head: cheeks, masseters and the space behind the face (egg-shaped, narrowing to the jaw)
    S.ellipsoid([0, 1.589, 0.010], [0.0565, 0.062, 0.070], { l: 'body_cheek' }),
    // interior fillers (deep field inside the head and the top of the neck, no voids)
    S.ellipsoid([0, 1.600, -0.004], [0.046, 0.052, 0.056], { l: 'body_neck' }),
    S.ellipsoid([0, 1.568, -0.012], [0.046, 0.038, 0.048], { l: 'body_neck' }),
    // interior of the external nose (keeps the field deep behind the nasal surfaces)
    S.ellipsoid([0, 1.6045, 0.0765], [0.015, 0.029, 0.020], { l: 'body_nose' }),
    // maxillary region / skin of the upper lip (broad front of the dental arch)
    S.ellipsoid([0, 1.5835, 0.0505], [0.042, 0.0400, 0.0475], { l: 'body_face' }),
    // floor of the mouth / under the chin
    S.ellipsoid([0, 1.533, 0.029], [0.038, 0.0155, 0.040], { l: 'body_jaw' }),
  ];
}

function cheekDetailL(): SdfNode[] {
  return [
    // malar fat pad ("apple" of the cheek) over the zygoma and the infraorbital rim; it reaches up to
    // the lower lid so there is no tear-trough hollow under the eye
    S.ellipsoid([0.0330, 1.6065, 0.0595], [0.0250, 0.0200, 0.0250], { l: 'body_cheek' }),
    // mid-cheek between the cheekbone and the mouth corner (full, slightly convex: not gaunt)
    S.ellipsoid([0.0370, 1.5855, 0.0500], [0.0250, 0.0255, 0.0290], { l: 'body_cheek' }),
    // masseter: from the zygomatic arch down and back to the angle of the jaw
    ellAlong([0.0520, 1.5765, 0.0195], [0.0088, 0.0370, 0.0200], [-0.117, -0.947, -0.311], { l: 'body_jaw' }),
    // posterior border of the mandibular ramus
    S.cone([0.0505, 1.596, 0.004], [0.0468, 1.553, 0.000], 0.0105, 0.0108, { l: 'body_jaw' }),
    // perioral cheek lateral to the mouth corner (modiolus region)
    S.ellipsoid([0.0320, 1.5620, 0.0590], [0.0160, 0.0200, 0.0180], { l: 'body_cheek' }),
    // paranasal soft tissue (alar base → cheek) over the maxilla
    S.ellipsoid([0.0215, 1.5975, 0.0765], [0.0115, 0.0130, 0.0105], { l: 'body_cheek' }),
  ];
}

function lowerFaceDetail(): SdfNode[] {
  return [
    // base of the lower lip
    S.ellipsoid([0, 1.5550, 0.0712], [0.025, 0.0100, 0.0215], { l: 'body_chin' }),
    // mandible front below the lower lip (mentolabial region)
    S.ellipsoid([0, 1.5477, 0.0605], [0.035, 0.0182, 0.0245], { l: 'body_chin' }),
    // chin (pogonion ≈ HEAD.chin, ≈ 11 mm in front of the mental protuberance): it projects in front
    // of the mentolabial sulcus
    S.ellipsoid([0, HEAD.chin[1] - 0.0005, HEAD.chin[2] - 0.0142], [0.0175, 0.0140, 0.0140], { l: 'body_chin' }),
    // underside of the chin (soft-tissue menton ≈ 7 mm below the bony menton)
    S.ellipsoid([0, 1.5264, 0.0700], [0.0215, 0.0095, 0.0165], { l: 'body_chin' }),
  ];
}

/** Orbital depressions (smooth-subtracted before lids and brows are added). */
function socketL(): SdfNode {
  const E = HEAD.eyeL;
  return S.ellipsoid(add(E, [0.0025, 0.0035, 0.0140]), [0.0152, 0.0110, 0.0098], { l: 'body_eyelids' });
}

function browsAndLidsL(): SdfNode[] {
  const E = HEAD.eyeL;
  return [
    // medial brow / glabella above the root of the nose
    S.ellipsoid([0.0115, E[1] + 0.0215, 0.0798], [0.0125, 0.0100, 0.0085], { l: 'body_brow' }),
    // medial canthus (skin over the frontal process of the maxilla beside the nose root)
    S.ellipsoid([0.0135, E[1] + 0.0010, 0.0770], [0.0050, 0.0110, 0.0060], { l: 'body_eyelids' }),
    // brow ridge (superciliary arch), receding laterally
    ellRot([0.0280, E[1] + 0.0232, 0.0748], [0.0205, 0.0070, 0.0088], 0, 0.42, -0.10, { l: 'body_brow' }),
    // eyelids: a ball slightly larger than the eyeball; the fissure is carved later. Raised 2 mm and 1 mm
    // shorter below, narrower laterally (r 15.55 mm, 0.4 mm off-centre): with the face's 9 mm blend the lid
    // margins are ≈ 2 mm thick (radially, 0.5 mm from their edge: lower lid 2.0–2.2 mm from below the pupil
    // to its middle, 2.7 mm in its lateral third, 3.3–4.5 mm in the last 5 mm before the lateral canthus;
    // upper lid 1.5–2 mm, 2.7 mm laterally). The ball centred 0.4 mm up, r 15.2 mm below and 15.8 mm
    // laterally swelled the lower lid into a 3.5–5 mm thick shelf in front of the globe (the cheek mass
    // reaches up to it). The lacrimal gland (eye/orbit.ts) stays 0.44 mm under the skin of the lateral upper
    // lid (0.39 mm before); a narrower ball lets it bulge through.
    S.ellipsoid(add(E, [0.0004, 0.0020, 0.0005]), [0.01555, 0.0142, 0.0135], { l: 'body_eyelids' }),
  ];
}

function nose(): SdfNode {
  const l = 'body_nose';
  const parts = S.smooth(0.0035,
    // bony / cartilaginous dorsum from the nasion (soft-tissue nasion ≈ HEAD.nasion) to the supratip
    S.cone([0, 1.6350, 0.0802], [0, 1.6045, 0.1040], 0.0069, 0.0080, { l }),
    // bony upper third (over the nasal bones and the frontal processes of the maxillae, 2.5–4 mm)
    ellAlong([0, 1.6265, 0.0840], [0.0150, 0.0145, 0.0112], [0, 0.82, -0.57], { l }),
    // side walls (upper lateral cartilages) sloping down to the cheeks
    ellAlong([0, 1.6116, 0.0885], [0.0150, 0.0250, 0.0118], [0, 0.866, -0.5], { l }),
    // lateral crura over the internal nasal valve (keeps ≥ 2.5 mm of tissue over the airway)
    S.ellipsoid([0.0082, 1.6005, 0.0972], [0.0058, 0.0078, 0.0060], { l }),
    S.ellipsoid([-0.0082, 1.6005, 0.0972], [0.0058, 0.0078, 0.0060], { l }),
    // lobule / nose base (holds the nostrils)
    S.ellipsoid([0, 1.5930, 0.1030], [0.0142, 0.0082, 0.0112], { l }),
    // tip: the paired domes of the alar cartilages (pronasale ≈ HEAD.noseTip)
    S.sphere([0.0040, HEAD.noseTip[1], 0.1106], 0.0062, { l }),
    S.sphere([-0.0040, HEAD.noseTip[1], 0.1106], 0.0062, { l }),
    // alae (nostril wings): thickest at the free alar rim beside the nostril (≥ 2 mm of tissue
    // lateral to the naris down to the base, where the margin is rounded)
    ellRot([0.0121, 1.5900, 0.0985], [0.0064, 0.0070, 0.0105], 0, -0.38, 0, { l }),
    ellRot([-0.0121, 1.5900, 0.0985], [0.0064, 0.0070, 0.0105], 0, 0.38, 0, { l }),
  );
  // flat underside through the nostril centres (tilted ≈ 20°: columella–lip angle ≈ 105°); the
  // respiratory module carves the nares there. A 1.5 mm rounding keeps the alar rim soft.
  const base = half(HEAD.nostrilDir, HEAD.nostrilL, { l });
  return S.smoothInter(0.0015, parts, base);
}

/** Columella: from the subnasale along the nose base (≈ 20° up) to the tip lobule. */
function columella(): SdfNode {
  const l = 'body_nose';
  const sn = HEAD.subnasale;
  return S.smoothInter(0.0012,
    S.capsule([0, sn[1] + 0.0020, sn[2] + 0.0002], [0, sn[1] + 0.0055, 0.1090], 0.0031, { l }),
    half(HEAD.nostrilDir, HEAD.nostrilL, { l }));
}

/**
 * Mouth opening: the lips are apart only in the middle — 5.4 mm at the midline (1.1 / 1.5 mm closer
 * than HEAD.upperLipY / lowerLipY), closing towards ±MOUTH_OPEN_HALF_W; lateral to that the lips
 * touch up to the corners (HEAD.mouthCornerL). A relaxed, slightly open mouth: only a thin dark gap
 * shows, the teeth stay behind the lips, and the observer still flies in (digestive/mouth.ts matches).
 */
export const UPPER_LIP_Y = HEAD.upperLipY - 0.0011;
export const LOWER_LIP_Y = HEAD.lowerLipY + 0.0015;
export const MOUTH_OPEN_HALF_W = 0.0178;
const LIP_MID = (UPPER_LIP_Y + LOWER_LIP_Y) / 2;
/** Half gap between the lip edges at x (0 beyond MOUTH_OPEN_HALF_W). */
const lipHalfGap = (x: number) => 0.5 * (UPPER_LIP_Y - LOWER_LIP_Y) * Math.pow(Math.max(0, 1 - (x / MOUTH_OPEN_HALF_W) ** 2), 0.9);
/** Height of the line between the lips at x (rises slightly to the corners). */
const lipLineY = (x: number) => LIP_MID + (HEAD.mouthCornerL[1] - LIP_MID) * Math.min(1, (x / 0.0255) ** 2);

/**
 * Upper or lower lip vermilion as a tapered tube following the dental arch. The upper lip (labrale
 * superius) projects ≈ 2.5 mm in front of the subnasale (the lip leans slightly forward: columella–lip
 * angle ≈ 102°), the lower lip ≈ 3 mm behind it; vermilion heights ≈ 9 / 10 mm. Measured on the
 * profile: ≈ 4 / 3 mm in front of the Sn–Pg′ line (Burstone: 3.5 / 2.2 ± 1.5 mm) and ≈ 6 / 4 mm
 * behind the E-line (pronasale → pogonion; the long nose, 18 mm of projection, moves that line forward).
 */
function lip(upper: boolean): SdfNode {
  const xs = [-0.0246, -0.0215, -0.019, -0.016, -0.012, -0.008, -0.004, 0, 0.004, 0.008, 0.012, 0.016, 0.019, 0.0215, 0.0246];
  const pts: V3[] = [], rs: number[] = [];
  for (const x of xs) {
    const u = Math.min(1, Math.abs(x) / 0.0255);
    const body = Math.pow(Math.max(0, 1 - u * u), 0.6);
    if (upper) {
      const r = 0.0013 + 0.0033 * body;
      const zf = 0.0735 + Math.sqrt(0.028 * 0.028 - x * x);           // front of the lip
      const yEdge = lipLineY(x) + lipHalfGap(x);                        // lower edge of the upper lip
      // Cupid's bow: slight dip of the upper border at the midline
      pts.push([x, yEdge + r - 0.0004 * Math.exp(-(x * x) / 0.00002), zf - r]);
      rs.push(r);
    } else {
      const r = 0.0012 + 0.0035 * body;
      const zf = 0.0716 + Math.sqrt(0.027 * 0.027 - x * x);
      const yEdge = lipLineY(x) - lipHalfGap(x);                        // upper edge of the lower lip
      pts.push([x, yEdge - r, zf - r]);
      rs.push(r);
    }
  }
  return S.tube(pts, rs, { t: 'lip', l: 'body_lips', smooth: 3 });
}

/**
 * Circular cone with its apex at `apex` whose surface passes through the three unit directions `p1…p3`
 * from the apex (a lid margin runs along it on the globe), solid on the side of the direction `inside`.
 * A round cone from the apex to a sphere 12 cm away: an exact distance field.
 */
function marginCone(apex: V3, p1: V3, p2: V3, p3: V3, inside: V3): SdfNode {
  const sub3 = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const a = sub3(p2, p1), b = sub3(p3, p1);
  let n: V3 = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const ln = Math.hypot(n[0], n[1], n[2]);
  n = [n[0] / ln, n[1] / ln, n[2] / ln];
  let c = n[0] * p1[0] + n[1] * p1[1] + n[2] * p1[2]; // cosine of the half-angle
  if (n[0] * inside[0] + n[1] * inside[1] + n[2] * inside[2] < c) { n = [-n[0], -n[1], -n[2]]; c = -c; }
  const L = 0.12;
  return S.cone(apex, add(apex, [n[0] * L, n[1] * L, n[2] * L]), 0, L * Math.sqrt(1 - c * c));
}

/** Almond palpebral fissure + eyeball pocket for the LEFT eye. */
function eyeCarveL(): SdfNode {
  const E = HEAD.eyeL;
  // conjunctival sac: pale pink (the bulbar conjunctiva is transparent over the white sclera, a
  // saturated red lining read as "red eyes" at a distance). It follows the eyeball 0.35 mm off its
  // surface — the scleral sphere smoothly joined to the corneal dome (r 7.8 mm, centre 5.7 mm in front
  // of the eye centre, blend 1.5 mm: eye/globe.ts outerShape) —, so the lids rest on the globe and on
  // the upper cornea without a dark gap.
  const gap = EYE_POCKET_R - HEAD.eyeRadius;
  const globe = S.smooth(0.0015, S.sphere(E, EYE_POCKET_R), S.sphere([E[0], E[1], E[2] + 0.0057], 0.0078 + gap));
  const pocket = S.tag(S.inter(globe, half([0, 0, -1], [0, 0, E[2] - POCKET_BACK])), 'middle_ear_mucosa', 'body_conjunctiva');
  // fissure = intersection of two circular cones (upper and lower lid margins) with a common apex 8 mm
  // behind the eye centre, inside the globe. Each margin runs on the globe along a curve through the
  // canthi — the lateral one 78° from the axis (≈ 2.5 mm in front of the eye centre), 2 mm higher than
  // the medial one (68°, ≈ 4.5 mm) — and through the top of the upper margin (20° above the axis, a little
  // nasal) or the bottom of the lower one (24.6° below, a little temporal): the upper lid covers ≈ 1.4 mm
  // of the iris (no white sclera above it), the lower lid reaches the lower edge of the iris; ≈ 22 × 11.6 mm
  // of exposed globe in front view. Their faces are nearly square to the globe, so the margins follow the
  // globe round to the canthi as an even ≈ 2 mm strip, with no flat shelf on the lateral lower lid
  // (cylinders along +Z cut the lids obliquely where the globe turns back: a shelf up to 7 mm wide there).
  // With the apex behind the eye centre the lateral canthal angle points forward-laterally (54° from the
  // axis) and narrows to a point in the skin ≈ 14.5 mm lateral of the pupil; cones from the eye centre
  // itself sent it out along the skin of the temple, and the ellipsoid that stopped them left a blunt
  // vertical end. Medially the skin in front of the canthus is thick (≈ 1.7 cm in front of the eye
  // centre): there a wedge along +Z (80°, smoothly intersected, k 2 mm) closes the fissure in a pointed
  // medial angle round the caruncle ≈ 14.5 mm medial of the pupil, as seen from the front, instead of a
  // slit across the side of the nose. The fissure is ≈ 29 × 11 mm in the skin and ≥ 25 mm wide 6 mm in
  // front of the eye centre (body/check.ts). A plane 2.5 mm behind the eye centre keeps the cut out of
  // the hull behind the pocket.
  const apex: V3 = [E[0], E[1], E[2] - 0.008];
  const onGlobe = (thDeg: number, phDeg: number): V3 => {
    const th = (thDeg * Math.PI) / 180, ph = (phDeg * Math.PI) / 180;
    const d: V3 = [Math.sin(ph) * Math.cos(th), Math.sin(ph) * Math.sin(th), Math.cos(ph)];
    const p = add(E, [d[0] * HEAD.eyeRadius, d[1] * HEAD.eyeRadius, d[2] * HEAD.eyeRadius]);
    const v: V3 = [p[0] - apex[0], p[1] - apex[1], p[2] - apex[2]];
    const l = Math.hypot(v[0], v[1], v[2]);
    return [v[0] / l, v[1] / l, v[2] / l]; // direction from the apex
  };
  const lateral = onGlobe(4, 78), medial = onGlobe(186, 68);
  const lens = S.inter(
    marginCone(apex, lateral, medial, onGlobe(95, 19.9), [0, -0.2, 1]), // upper lid margin
    marginCone(apex, lateral, medial, onGlobe(-82, 24.6), [0, 0.2, 1]), // lower lid margin
    half([0, 0, -1], [0, 0, E[2] - 0.0025]),
  );
  const T: V3 = [E[0] - 0.0145, E[1] - 0.0013, 0]; // tip of the medial angle (front view)
  const wa = (40 * Math.PI) / 180;
  const medialAngle = S.inter(half([-Math.sin(wa), Math.cos(wa), 0], T), half([-Math.sin(wa), -Math.cos(wa), 0], T));
  const fissure = S.tag(S.smoothInter(0.002, lens, medialAngle), 'skin_dark', 'body_eyelids'); // darker lid margins read as the lash line
  // smooth union: the lid margins' inner edges are rounded and turn in onto the globe (a plain union
  // left flat shelves with sharp edges along the fissure)
  return S.smooth(0.0009, pocket, fissure);
}

/**
 * Mouth slit between the lips: an almond (lens) in the front view — intersection of two large
 * cylinders along Z (exact distance field) — from just behind the lips to in front of them.
 */
function mouthSlit(): SdfNode {
  const yc = LIP_MID;
  const s = (UPPER_LIP_Y - LOWER_LIP_Y) / 2;         // half gap at the midline
  const c = MOUTH_OPEN_HALF_W;                          // half width of the opening
  const R = (c * c + s * s) / (2 * s);
  // from the back of the lips forwards only (the oral lumen opens the rest): a lens reaching
  // further back would leave a shallow field behind the closed lateral parts of the lips
  const z0 = 0.079, z1 = 0.120;
  return S.tag(S.inter(
    S.cylinder([0, yc + s - R, z0], [0, yc + s - R, z1], R),
    S.cylinder([0, yc - s + R, z0], [0, yc - s + R, z1], R),
  ), 'oral_mucosa', 'body_lips');
}

/**
 * Lacrimal caruncle + semilunar fold in the medial angle of the LEFT eye: a small pink mound that
 * fills the medial canthus (it also hides the medial rectus, which inserts only 5.5 mm behind the
 * limbus, from view through the corner of the fissure). Kept ≥ 0.5 mm off the eyeball.
 */
function caruncleL(): SdfNode {
  const E = HEAD.eyeL;
  return S.ellipsoid(add(E, [-0.0130, -0.0009, 0.0058]), [0.0015, 0.0020, 0.0024], { t: 'mucosa', l: 'body_conjunctiva' });
}

export function buildHead(): SdfNode {
  const core = S.smooth(0.020, cranium(), jawArch(), ...faceMassL().map((n) => S.bilateral(n)), ...midFace());
  const sides = S.smooth(0.010, core, ...jawSideL().map((n) => S.bilateral(n)));
  const cheeks = S.smooth(0.019, sides, ...cheekDetailL().map((n) => S.bilateral(n)));
  const lower = S.smooth(0.009, cheeks, ...lowerFaceDetail());
  // a wide blend keeps the orbital hollow soft (a tight crease meshed as a dark ring at coarse LOD)
  const socketed = S.subtract(lower, S.bilateral(socketL()), 0.008);
  // the medial brows of both sides overlap at the glabella: a smooth mirror union (a hard one left a
  // V-groove along the midline that read as a light line from the forehead to the nose root)
  const eyes = S.smooth(0.009, socketed, ...browsAndLidsL().map((n) => S.bilateral(n, undefined, 0.004)));
  // the midline of the upper lip under the nose is flattened (philtral groove): the lip below the
  // subnasale stands upright instead of bulging towards the nose base
  const sn = HEAD.subnasale;
  const grooved = S.subtract(eyes, S.box([0, sn[1] + 0.0010, sn[2] + 0.0064], [0.0035, 0.0085, 0.0060], { round: 0.002 }), 0.0015);
  // the nose body blends softly into the cheeks (alar–facial groove, nasofacial angle) but meets the
  // upper lip in a tight curve: the soft blend leaves out a 6 mm ball around the subnasale, where the
  // whole nose is blended with a small radius (a defined subnasale, columella–lip angle ≈ 105°)
  const N = nose();
  const softN = S.subtract(N, S.sphere([0, sn[1] + 0.0020, sn[2] + 0.0010], 0.0060), 0.002);
  const nosed = S.smooth(0.0012, S.smooth(0.0045, grooved, softN), N);
  const withNose = S.smooth(0.0020, nosed, columella());
  // philtral columns: two low ridges from the Cupid's bow peaks up to the columella base
  const philtrum = S.bilateral(S.capsule([0.0041, HEAD.upperLipY + 0.0095, 0.0955], [0.0031, HEAD.subnasale[1] - 0.0030, 0.0970], 0.0016, { l: 'body_face' }));
  const withPhiltrum = S.smooth(0.0028, withNose, philtrum);
  const withLips = S.smooth(0.0024, withPhiltrum, lip(true), lip(false));
  return S.smooth(0.0006, S.subtract(withLips, headCarves(), HEAD_CARVE_K), S.bilateral(caruncleL()));
}

/** Smoothing radius of the face openings carved into the hull (buildHead; the scan hull: registry.ts). */
export const HEAD_CARVE_K = 0.0008;

/**
 * The face openings carved into the head: both palpebral fissures with their eyeball pockets and the
 * mouth slit. Also carved (through the rest map) into the scanned hull (scan mode, anatomy/registry.ts),
 * so the atlas eyeballs and the oral cavity stay connected to the scan's openings.
 */
export function headCarves(): SdfNode {
  return S.union(eyeCarveL(), S.mirrorX(eyeCarveL()), mouthSlit());
}
