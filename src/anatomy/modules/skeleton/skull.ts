/**
 * Skull (cranial vault + base, facial skeleton), mandible and hyoid.
 *
 * Construction:
 *   vault   = offset(brainEnvelope(), 8.5 mm) split into labelled regions (frontal, parietal,
 *             temporal, occipital, sphenoid) by box partitions (hard union → no seams);
 *   face    = brow ridges, orbital rims, zygomatic bones/arches, maxilla, nasal bones, palate,
 *             ethmoid block, temporal bone (tympanic part, petrous pyramid, mastoid), condyles;
 *   cavity  = offset(brainEnvelope(), 2 mm) minus the "skull-base keep-out" (orbit roofs, nasal roof,
 *             petrous ridges) — the same keep-out is used by the nervous module to keep the brain clear;
 *   skull   = (vault ⊕ face) − (cavity ∪ orbits ∪ piriform aperture ∪ foramina ∪ foreign corridors).
 * The nasal cavity, ear passages and oral cavity are carved automatically by the other modules' lumens.
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import { frameX, catmullRom, lerp } from '../../../sdf/math';
import { brainEnvelope, HEAD, FORAMEN_MAGNUM, CORRIDORS, CLEARANCE, mx } from '../../landmarks';
import { BONE, halfBox, plate, corridorKeepout, add, norm, polyAt } from './util';

// ───────────────────────── shared skull-base geometry ─────────────────────────

/** Orbit apex (optic canal entrance) on the left, ≈ 2.5 mm above the eye centre; the eye module's optic nerve ends here. */
export const ORBIT_APEX_L: V3 = [0.016, HEAD.eyeL[1] + 0.0025, 0.040];
/** Radius of the bony orbit around the eyeball centre (eyeball r = 12 mm → 2.5 mm clearance). */
export const ORBIT_R = HEAD.eyeRadius + 0.0025;
/** Optic chiasm position (nervous module). */
export const CHIASM: V3 = [0, 1.636, 0.028];
/** Jugular foramen (left): the vagus nerve leaves the skull here. */
export const JUGULAR_FORAMEN_L: V3 = [0.025, 1.604, -0.023];
/** Pituitary fossa (sella turcica) centre. */
export const SELLA: V3 = [0, 1.6245, 0.019];

const side = (p: V3, s: number): V3 => (s > 0 ? p : mx(p));

/**
 * Lift of the whole oral complex (dental arches, alveolar processes, palate, tongue, oral cavity,
 * lips) above the layout of digestive/layout.ts: the nasal floor / hard palate sit level with the
 * alar base and the upper lip is ≈ 22 mm tall. Same value as digestive/mouth.ts ORAL_LIFT.
 */
const ORAL_LIFT = 0.012;
const lift = (pts: V3[]): V3[] => pts.map((p) => [p[0], p[1] + ORAL_LIFT, p[2]]);
/**
 * Earlier positions of the eyes / orbit apex (before the face-proportion pass lowered the upper face
 * by 12 mm). The frontal lobes still rest where these orbits were: anteriorFossaKeepout() keeps the
 * bone between the lowered orbital roofs and the brain (the brain is not carved any differently).
 */
const OLD_EYE_L: V3 = [0.032, 1.645, 0.066];
const OLD_APEX_L: V3 = [0.016, 1.640, 0.040];
/**
 * Upper alveolar process centre line (left half) = digestive/layout.ts UPPER_ARCH after
 * digestive/mouth.ts setBackArch() (incisors 5 mm further back and 1.6 mm higher than the layout
 * arch so the lips cover the teeth) and the ORAL_LIFT. The teeth (digestive module) sit on exactly this curve.
 */
const UPPER_ALVEOLAR: V3[] = lift([[0, 1.5711, 0.08], [0.01, 1.5711, 0.0778], [0.017, 1.5711, 0.0725], [0.0215, 1.57089, 0.06305],
  [0.0245, 1.5703, 0.05247], [0.0263, 1.5702, 0.04213], [0.0268, 1.5705, 0.03244], [0.025, 1.5712, 0.02495]]);
const sstep = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
/**
 * digestive/layout.ts LOWER_ARCH after digestive/mouth.ts setBackArch(): front 5 mm back (archSetback)
 * and up to 2.2 mm lower (lowerDrop: the jaw is a little open) — keep in sync with mouth.ts.
 */
const MANDIBLE_CREST_SET_BACK: V3[] = ([
  [0, 1.5380, 0.0788], [0.0095, 1.5382, 0.0766], [0.0165, 1.5387, 0.0710], [0.0205, 1.5392, 0.0613],
  [0.0228, 1.5398, 0.0503], [0.0250, 1.5406, 0.0388], [0.0290, 1.5420, 0.0290], [0.0360, 1.5480, 0.0270],
] as V3[]).map((p) => {
  const z = p[2] - 0.005 * sstep(0.022, 0.075, p[2]);
  return [p[0], p[1] - 0.0022 * sstep(0.026, 0.068, z), z] as V3;
});
/** Mandibular alveolar crest (left half) = layout LOWER_ARCH after setBackArch() (front 5 mm back, 2.2 mm lower) + ORAL_LIFT. */
const MANDIBLE_CREST: V3[] = lift(MANDIBLE_CREST_SET_BACK);
/**
 * Lift of the mandible's lower border: ≈ 17.5 mm at the chin (oral lift + the less open jaw + 2.5 mm),
 * fading to ≈ 2 mm at the angle (gonion); follows the lifted lower border of the body hull
 * (body/head.ts jawArch) so the soft tissue under the border keeps ≥ 4 mm.
 */
const baseLift = (z: number) => 0.0105 * sstep(-0.012, 0.060, z) + 0.0070 * sstep(0.010, 0.068, z);

/** Bony orbit cavity (left s=1 / right s=-1): apex cone + sphere around the eye + forward opening. */
export function orbitCavity(s: number, eyeL: V3 = HEAD.eyeL, apexL: V3 = ORBIT_APEX_L): SdfNode {
  const E = side(eyeL, s);
  const A = side(apexL, s);
  const F = add(E, [0.007 * s, 0.001, 0.032]);
  return S.smooth(0.005,
    S.cone(A, E, 0.0032, ORBIT_R),
    S.sphere(E, ORBIT_R),
    // lateral recess: the lateral orbital wall lies further back than the medial one
    S.ellipsoid(add(E, [0.0045 * s, -0.001, 0.004]), [0.0135, 0.0150, 0.0130]),
    S.cone(E, F, ORBIT_R, 0.0225),
  );
}

/** Petrous / tympanic temporal bone mass that houses the ear (left s=1). Solid; the ear lumens carve it. */
function petrousMass(s: number): SdfNode {
  const p = (v: V3) => side(v, s);
  return S.smooth(0.004,
    // petrous pyramid: base at the mastoid region → apex near the sella
    S.cone(p([0.052, 1.618, -0.011]), p([0.017, 1.6165, 0.011]), 0.0135, 0.0065),
    // arcuate eminence over the superior semicircular canal
    S.sphere(p([0.041, 1.6255, -0.013]), 0.0074),
    // tympanic part around the bony ear canal (outer third of the canal is cartilage → stop at x≈0.064)
    S.capsule(p([0.044, 1.6162, -0.006]), p([0.0555, 1.6152, -0.0075]), 0.0088),
  );
}

/**
 * Orbit roofs + cribriform/ethmoid roof: bone inside the brain envelope under the frontal lobes.
 * The orbits at their earlier, 12 mm higher position stay in the keep-out: the anterior cranial fossa
 * floor (and with it the frontal lobes, nervous/brain.ts) keeps its height and the bone between it
 * and the lowered orbital roofs is solid.
 */
export function anteriorFossaKeepout(): SdfNode {
  return S.union(
    S.offset(orbitCavity(1), 0.002),
    S.offset(orbitCavity(-1), 0.002),
    S.offset(orbitCavity(1, OLD_EYE_L, OLD_APEX_L), 0.002),
    S.offset(orbitCavity(-1, OLD_EYE_L, OLD_APEX_L), 0.002),
    // roof of the nasal cavity (cribriform plate) between the orbits
    S.box([0, 1.6105, 0.066], [0.0175, 0.0375, 0.038], { round: 0.003 }),
  );
}

/** Petrous ridges (house the inner ear): bone inside the brain envelope under the temporal lobes. */
export function petrousKeepout(): SdfNode {
  return S.union(petrousMass(1), petrousMass(-1));
}

/**
 * Bone volumes that lie INSIDE the brain envelope (orbit roofs, cribriform/ethmoid roof, petrous ridges).
 * The cranial cavity excludes them; the brain must keep ≥ 3 mm away from them.
 */
export function skullBaseKeepout(): SdfNode {
  return S.union(anteriorFossaKeepout(), petrousKeepout());
}

// ───────────────────────── vault ─────────────────────────

function vault(): SdfNode {
  const outer = () => S.offset(brainEnvelope(), 0.0085);
  // region boundaries (box half-spaces so pruning can cull them)
  const bregma: V3 = [0, 1.739, 0.012];
  const lambda: V3 = [0, 1.716, -0.072];
  const front = halfBox(bregma, [0, 0.236, 0.972], 0.3);
  const back = halfBox(lambda, [0, -0.282, -0.959], 0.3);
  const tempL = S.box([0.142, 1.585, -0.010], [0.1, 0.082, 0.052]);
  const tempR = S.box([-0.142, 1.585, -0.010], [0.1, 0.082, 0.052]);
  // the sphenoid occupies the middle of the cranial base (body, greater wings, sella)
  const sph = S.box([0, 1.613, 0.019], [0.046, 0.017, 0.019], { round: 0.004 });
  const notT = S.union(tempL, tempR, sph);
  return S.union(
    S.tag(S.inter(outer(), tempL), BONE, 'skel_temporal'),
    S.tag(S.inter(outer(), tempR), BONE, 'skel_temporal'),
    S.tag(S.inter(outer(), sph), BONE, 'skel_sphenoid'),
    S.tag(S.subtract(S.inter(outer(), front), notT), BONE, 'skel_frontal'),
    S.tag(S.subtract(S.inter(outer(), back), notT), BONE, 'skel_occipital'),
    S.tag(S.subtract(outer(), S.union(front, back, notT)), BONE, 'skel_parietal'),
  );
}

// ───────────────────────── face (left half, mirrored) ─────────────────────────

function faceHalf(): SdfNode {
  const T = (l: string) => ({ t: BONE, l });
  // continuous facial mass; orbits, the piriform aperture and the nasal cavity are carved out of it later
  const mass = S.smooth(0.0055,
    // supraorbital margin / brow ridge, ≈ 22 mm above the eye centres
    // (soft tissue over it ≈ 5–7 mm medially, ≈ 3.5–4.5 mm laterally)
    S.tube([[0.002, 1.6559, 0.0782], [0.018, 1.6563, 0.0776], [0.032, 1.6553, 0.0738], [0.0440, 1.6510, 0.0644], [0.0500, 1.6431, 0.0545]],
      [0.0060, 0.0058, 0.0054, 0.0050, 0.0048], { smooth: 3, ...T('skel_frontal') }),
    // lateral orbital rim (frontal process of the zygomatic bone)
    S.tube([[0.0500, 1.6446, 0.0542], [0.0510, 1.6330, 0.0543], [0.0497, 1.6200, 0.0578]], 0.0046, { smooth: 3, ...T('skel_zygomatic') }),
    // zygomatic body (cheek bone)
    S.ellipsoid([0.0460, 1.6147, 0.0590], [0.0100, 0.0102, 0.0130], T('skel_zygomatic')),
    // infraorbital margin
    S.tube([[0.0475, 1.6190, 0.0630], [0.0380, 1.6165, 0.0710], [0.0265, 1.6175, 0.0750], [0.0170, 1.6225, 0.0750]], 0.0045, { smooth: 3, ...T('skel_maxilla') }),
    // frontal process of the maxilla (medial orbital rim → lateral margin of the piriform aperture)
    S.tube([[0.0115, 1.6500, 0.0762], [0.0120, 1.6340, 0.0742], [0.0137, 1.6180, 0.0750], [0.0170, 1.6067, 0.0785]],
      [0.0044, 0.0042, 0.0046, 0.0054], { smooth: 3, ...T('skel_maxilla') }),
    // nasal bone (the pair meets at the midline and forms the bony bridge of the nose): from the
    // bony nasion (≈ 4–5 mm under the skin) forward-down to the rhinion (≈ 3 mm under the dorsum skin)
    S.capsule([0.0018, 1.6450, 0.0770], [0.0026, 1.6290, 0.0900], 0.0021, T('skel_nasal_bone')),
    // side wall of the bony nose: nasal bone → frontal process of the maxilla (≥ 2.5 mm under the skin)
    S.capsule([0.0030, 1.6417, 0.0787], [0.0117, 1.6400, 0.0745], 0.0021, T('skel_nasal_bone')),
    S.capsule([0.0035, 1.6343, 0.0838], [0.0124, 1.6325, 0.0745], 0.0021, T('skel_maxilla')),
    S.capsule([0.0040, 1.6290, 0.0880], [0.0136, 1.6265, 0.0757], 0.0022, T('skel_maxilla')),
    // paranasal part of the maxilla (lateral rim of the piriform aperture)
    S.ellipsoid([0.0170, 1.5993, 0.0750], [0.0105, 0.0125, 0.0090], T('skel_maxilla')),
    // body of the maxilla (houses the maxillary sinus) and its orbital surface (orbit floor)
    S.ellipsoid([0.0235, 1.6013, 0.0600], [0.0195, 0.0150, 0.0200], T('skel_maxilla')),
    S.ellipsoid([0.0310, 1.6145, 0.0520], [0.0165, 0.0045, 0.0200], T('skel_maxilla')),
    // zygomatic buttress (zygoma → alveolar process above the first molar)
    S.capsule([0.0430, 1.6093, 0.0585], [0.0275, 1.5880, 0.0480], 0.0062, T('skel_maxilla')),
    // anterior maxilla around the incisor/canine roots, below the piriform aperture
    // (set back with the dental arch so the upper lip keeps 11–13 mm of soft tissue)
    S.ellipsoid([0.0105, 1.5920, 0.0725], [0.0150, 0.0125, 0.0085], T('skel_maxilla')),
    // upper alveolar process along the dental arch (teeth are built by the digestive module)
    S.tube(UPPER_ALVEOLAR, [0.0054, 0.0055, 0.0058, 0.0060, 0.0062, 0.0062, 0.0062, 0.0062], { smooth: 3, ...T('skel_maxilla') }),
  );
  return S.union(
    mass,
    // zygomatic arch (flat bar: two stacked tubes) — zygomatic part + temporal part
    S.smooth(0.002,
      S.tube([[0.0515, 1.6162, 0.0560], [0.0585, 1.6160, 0.0440], [0.0632, 1.6162, 0.0300], [0.0648, 1.6170, 0.0160], [0.0630, 1.6195, 0.0040]],
        [0.0040, 0.0032, 0.0030, 0.0030, 0.0040], { smooth: 3, ...T('skel_zygomatic') }),
      S.tube([[0.0515, 1.6122, 0.0560], [0.0585, 1.6122, 0.0440], [0.0632, 1.6124, 0.0300], [0.0648, 1.6133, 0.0160], [0.0630, 1.6155, 0.0040]],
        [0.0040, 0.0030, 0.0028, 0.0028, 0.0036], { smooth: 3, ...T('skel_temporal') }),
    ),
    // pterygoid process of the sphenoid
    plate([0.0195, 1.5965, 0.0305], [1, 0, 0.25], [0, 1, 0.15], 0.0105, 0.0068, 0.0025, T('skel_sphenoid')),
    // temporal bone: zygomatic process root above the jaw joint
    S.ellipsoid([0.0598, 1.6212, 0.0055], [0.0062, 0.0058, 0.0092], T('skel_temporal')),
    // squamous part of the temporal bone: lateral wall below the temporal lobe, down to the ear canal
    S.ellipsoid([0.0530, 1.6300, -0.0140], [0.0135, 0.0185, 0.0250], T('skel_temporal')),
    // mastoid process behind the ear canal
    S.ellipsoid([0.0568, 1.5975, -0.0205], [0.0074, 0.0125, 0.0088], T('skel_temporal')),
    S.tag(petrousMass(1), BONE, 'skel_temporal'),
    // styloid process
    S.cone([0.0470, 1.6010, -0.0080], [0.0400, 1.5840, 0.0030], 0.0016, 0.0009, T('skel_temporal')),
  );
}

function faceMid(): SdfNode {
  const T = (l: string) => ({ t: BONE, l });
  return S.union(
    // hard palate (palatine processes of the maxillae + palatine bones), front inside the set-back arch
    S.ellipsoid([0, 1.5735 + ORAL_LIFT, 0.0555], [0.0205, 0.0036, 0.0250], T('skel_palate')),
    // ethmoid (between the orbits, under the anterior cranial fossa) — carved by the nasal cavity
    // (front ≈ 3 mm behind the frontal processes: keeps the medial canthus soft tissue ≥ 3 mm)
    S.box([0, 1.6220, 0.0510], [0.0182, 0.0280, 0.0225], { round: 0.004, ...T('skel_ethmoid') }),
    // body of the sphenoid (under the sella) and the clivus sloping down to the foramen magnum
    S.box([0, 1.6100, 0.0180], [0.0125, 0.0095, 0.0125], { round: 0.003, ...T('skel_sphenoid') }),
    S.capsule([0, 1.6140, 0.0080], [0, 1.5985, -0.0175], 0.0068, T('skel_occipital')),
    // anterior nasal spine at the front of the nasal floor (≈ 10 mm behind the subnasale skin)
    S.cone([0, 1.5900, 0.0810], [0, 1.5896, 0.0885], 0.0030, 0.0013, T('skel_maxilla')),
    // external occipital protuberance (inion)
    S.ellipsoid([0, 1.6400, -0.0890], [0.0080, 0.0050, 0.0050], T('skel_occipital')),
  );
}

/** Occipital condyles (articulate with the atlas). Added after carving so the foramen does not remove them. */
function condyles(): SdfNode {
  return S.bilateral(S.ellipsoid([0.0160, 1.5960, -0.0310], [0.0046, 0.0036, 0.0085], { t: BONE, l: 'skel_occipital' }));
}

function carve(): SdfNode {
  const env = brainEnvelope();
  const cavity = S.tag(S.subtract(S.offset(env, 0.002), skullBaseKeepout()), BONE, 'skel_cranium');
  const orbits = S.tag(S.union(orbitCavity(1), orbitCavity(-1)), BONE, 'skel_orbit');
  // optic canals: orbit apex → middle cranial fossa
  // optic canals: orbit apex → chiasmatic sulcus, along the intracranial optic nerves
  const canal = S.union(S.capsule(ORBIT_APEX_L, [0.0085, 1.6370, 0.0335], 0.0026), S.capsule([0.0085, 1.6370, 0.0335], [0.0040, 1.6362, 0.0300], 0.0026));
  const optic = S.tag(S.union(canal, S.mirrorX(canal)), BONE, 'skel_orbit');
  // piriform (anterior nasal) aperture
  const aperture = S.tag(S.smooth(0.004,
    S.ellipsoid([0, 1.6093, 0.0965], [0.0098, 0.0170, 0.0240]),
    S.ellipsoid([0, 1.6005, 0.0960], [0.0118, 0.0088, 0.0240]),
  ), BONE, 'skel_nasal_aperture');
  // bony nasal cavity (inside AIRWAY.nasalCavity; the respiratory lumen and its wall sit inside it)
  const nasal = S.tag(S.union(
    S.box([0, 1.6065, 0.0520], [0.0150, 0.0160, 0.0220], { round: 0.005 }),
    S.box([0, 1.6310, 0.0600], [0.0085, 0.0135, 0.0200], { round: 0.003 }),
  ), BONE, 'skel_nasal_cavity');
  // foramen magnum + removal of the envelope's brainstem "collar" below the skull base
  const fm = FORAMEN_MAGNUM;
  const foramen = S.tag(S.union(
    S.ellipsoid([fm[0], fm[1] + 0.003, fm[2] - 0.001], [0.0148, 0.0120, 0.0172]),
    S.cylinder([fm[0], fm[1] - 0.04, fm[2] - 0.001], [fm[0], fm[1] - 0.0015, fm[2] - 0.001], 0.0215),
  ), BONE, 'skel_occipital');
  // jugular foramina (vagus nerve exits), sella turcica (pituitary fossa)
  const jl = JUGULAR_FORAMEN_L;
  const jug = S.tag(S.union(
    S.capsule([jl[0], jl[1] + 0.008, jl[2]], [jl[0] + 0.002, jl[1] - 0.012, jl[2] + 0.002], 0.0032),
    S.capsule([-jl[0], jl[1] + 0.008, jl[2]], [-jl[0] - 0.002, jl[1] - 0.012, jl[2] + 0.002], 0.0032),
  ), BONE, 'skel_occipital');
  const sella = S.tag(S.sphere(SELLA, 0.0058), BONE, 'skel_sphenoid');
  // chiasmatic sulcus: room for the optic chiasm and the intracranial optic nerves (nervous module)
  const chiasm = S.tag(S.smooth(0.002,
    S.ellipsoid([CHIASM[0], CHIASM[1] + 0.0005, CHIASM[2]], [0.0100, 0.0042, 0.0072]),
    S.capsule([0.0040, 1.6362, 0.0300], [0.0080, 1.6376, 0.0318], 0.0030),
    S.capsule([-0.0040, 1.6362, 0.0300], [-0.0080, 1.6376, 0.0318], 0.0030),
  ), BONE, 'skel_sphenoid');
  // posterior cranial fossa groove for the vagus nerve rootlets: medulla → jugular foramen
  const vagal = S.tag(S.bilateral(S.tube([[0.0080, 1.6092, -0.0262], [0.0160, 1.6077, -0.0240], [jl[0], jl[1] + 0.0010, jl[2]]], 0.0030)), BONE, 'skel_occipital');
  // jaw joint sockets (mandibular fossae)
  const fossae = S.tag(S.bilateral(S.sphere([0.058, 1.6095, 0.008], 0.0068)), BONE, 'skel_temporal');
  // corridors of other modules near the skull base (pharynx)
  const near = CORRIDORS.filter((c) => c.name === 'pharynx');
  const corr = S.tag(corridorKeepout(near, CLEARANCE + 0.0008), BONE, 'skel_sphenoid');
  return S.union(cavity, orbits, optic, aperture, nasal, foramen, jug, sella, chiasm, vagal, fossae, corr);
}

export function skull(): SdfNode {
  const mass = S.union(
    S.smooth(0.0035, vault(), S.bilateral(faceHalf()), faceMid()),
  );
  return S.union(S.subtract(mass, carve()), condyles());
}

// ───────────────────────── mandible ─────────────────────────

export function mandible(): SdfNode {
  const T = { t: BONE, l: 'skel_mandible' };
  // body: inferior border curve and alveolar crest curve (left half, from the midline back)
  // the alveolar crest is set back (≈ 5 mm at the incisors; soft tissue of the lower lip ≈ 11 mm) and
  // lowered by up to 5 mm (jaw slightly open); the lower border rises towards the chin with the oral
  // complex (mandibular plane ≈ 26°) and the symphysis is nearly upright: the mental protuberance
  // (bony pogonion) lies ≈ 2 mm in front of the concavity below the incisors (point B), ≈ 12 mm
  // behind the soft-tissue chin
  const baseC: V3[] = ([[0, 1.5125, 0.0700], [0.0120, 1.5135, 0.0668], [0.0230, 1.5160, 0.0575], [0.0312, 1.5200, 0.0447],
    [0.0368, 1.5240, 0.0328], [0.0410, 1.5310, 0.0212], [0.0436, 1.5390, 0.0125], [0.0452, 1.5470, 0.0075]] as V3[])
    .map((p) => [p[0], p[1] + baseLift(p[2]), p[2]] as V3);
  const crestC: V3[] = MANDIBLE_CREST;
  const base = catmullRom(baseC, 3), crest = catmullRom(crestC, 3);
  // vertical "ribs" between the two curves fill the body into a continuous plate
  const parts: SdfNode[] = [];
  const n = 15;
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const b = polyAt(base, t * 0.93), c = polyAt(crest, t);
    parts.push(S.cone(b, c, 0.0056, 0.0045, T));
  }
  // ramus plane through gonion G, condylar neck C, coronoid tip K and anterior-inferior point A
  // (C and K are lowered with the jaw joint / zygomatic arch, which follow the ear: EAR landmarks)
  const G: V3 = [0.0452, 1.5470, 0.0075], C: V3 = [0.0568, 1.5975, 0.0060], K: V3 = [0.0458, 1.5910, 0.0305], A: V3 = [0.0380, 1.5520 + ORAL_LIFT, 0.0280];
  const ramusRibs: SdfNode[] = [];
  for (let i = 0; i <= 11; i++) {
    const t = i / 11;
    const p0 = lerp(G, lerp(G, C, 0.74), t), p1 = lerp(A, lerp(A, K, 0.76), t);
    ramusRibs.push(S.capsule(p0, p1, 0.0029, T));
  }
  const half = S.smooth(0.004,
    ...parts,
    S.tube(base, 0.0050, T),
    S.tube(crest, 0.0045, T),
    // mental protuberance (chin)
    S.ellipsoid([0.0040, 1.5180 + baseLift(0.0730), 0.0730], [0.0085, 0.0072, 0.0050], T),
    // ramus: thin plate + thick posterior and anterior borders
    ...ramusRibs,
    S.tube([G, lerp(G, C, 0.35), lerp(G, C, 0.7), C], [0.0046, 0.0042, 0.0037, 0.0033], T),
    S.tube([[0.0290, 1.5480 + ORAL_LIFT - 0.009, 0.0290], A, lerp(A, K, 0.4), lerp(A, K, 0.75), K], [0.0042, 0.0040, 0.0034, 0.0028, 0.0022], { smooth: 3, ...T }),
    // condylar process (head sits in the mandibular fossa just in front of the ear canal)
    S.ellipsoid([0.0580, 1.6080, 0.0080], [0.0092, 0.0047, 0.0054], { ...T, m: frameX(norm([1, 0, -0.3])) }),
  );
  return S.smooth(0.003, half, S.mirrorX(half));
}

// ───────────────────────── hyoid ─────────────────────────

export function hyoid(): SdfNode {
  const T = { t: BONE, l: 'skel_hyoid' };
  const horn = S.union(
    S.tube([[0.0090, 1.5052, 0.0395], [0.0160, 1.5068, 0.0300], [0.0215, 1.5088, 0.0175]], [0.0020, 0.0016, 0.0013], { smooth: 3, ...T }),
    S.sphere([0.0218, 1.5090, 0.0168], 0.0018, T),
  );
  return S.smooth(0.002,
    S.tube([[-0.0105, 1.5050, 0.0390], [0, 1.5048, 0.0420], [0.0105, 1.5050, 0.0390]], 0.0030, { smooth: 3, ...T }),
    horn, S.mirrorX(horn),
  );
}

