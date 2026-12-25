/**
 * Skull (cranial vault + base, facial skeleton), mandible and hyoid.
 *
 * Construction:
 *   vault   = offset(brainEnvelope(), 8.5 mm), one solid; its bones (frontal, parietal, temporal,
 *             occipital, sphenoid) are label-only regions of it (pieces cut by a shared plane drew cracks),
 *             parted by the coronal, sagittal, lambdoid and squamous sutures;
 *   face    = brow ridges, orbital rims, zygomatic bones/arches, maxilla, nasal bones, palate,
 *             ethmoid block, temporal bone (tympanic part, petrous pyramid, mastoid), condyles;
 *   cavity  = offset(brainEnvelope(), 2 mm) minus the "skull-base keep-out" (orbit roofs, nasal roof,
 *             petrous ridges) — the same keep-out is used by the nervous module to keep the brain clear;
 *   skull   = (vault ⊕ face) − (cavity ∪ orbits ∪ piriform aperture ∪ foramina ∪ foreign corridors).
 * The nasal cavity, ear passages and oral cavity are carved automatically by the other modules' lumens.
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import { frameX, catmullRom, catmullRomRadii, lerp } from '../../../sdf/math';
import { brainEnvelope, HEAD, FORAMEN_MAGNUM, CORRIDORS, CLEARANCE, mx } from '../../landmarks';
import { BONE, halfBox, plate, corridorKeepout, add, norm, polyAt, prng } from './util';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { lowerVestibule, upperVestibule } from '../digestive/mouth';
import { MOUTH, UPPER_ALVEOLAR_LINE, UPPER_ALVEOLAR_RS, LOWER_CREST_LINE, LOWER_CREST_RS } from '../digestive/layout';
import { frontalSinusShape } from '../respiratory/frontalSinus';
import { OLFACTORY_CLEFT, POSTERIOR_ROOF } from '../respiratory/nose';

// ───────────────────────── shared skull-base geometry ─────────────────────────

/** Orbit apex (optic canal entrance) on the left, ≈ 2.5 mm above the eye centre; the eye module's optic nerve ends here. */
export const ORBIT_APEX_L: V3 = [0.016, HEAD.eyeL[1] + 0.0025, 0.040];
/** Radius of the bony orbit around the eyeball centre (eyeball r = 12 mm → 2.5 mm clearance). */
export const ORBIT_R = HEAD.eyeRadius + 0.0025;
/** Optic chiasm position (nervous module): over the sella, ≈ 10 mm of intracranial optic nerve behind the optic canals. */
export const CHIASM: V3 = [0, 1.6395, 0.0215];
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
 * Upper alveolar process centre line (left half) = digestive/layout.ts UPPER_ARCH + ORAL_LIFT, with
 * its radii: the upper teeth (digestive module) stand on exactly this curve, their crown necks ≈ 1 mm
 * below the alveolar margin.
 */
const UPPER_ALVEOLAR: V3[] = lift(UPPER_ALVEOLAR_LINE);
const sstep = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
/**
 * Mandibular alveolar crest (left half) = digestive/layout.ts LOWER_ARCH (the occlusion arch turned
 * open about the condylar axis into the rest position) + ORAL_LIFT; the lower teeth stand on it.
 */
const MANDIBLE_CREST: V3[] = lift(LOWER_CREST_LINE);
/**
 * Lift of the mandible's lower border: ≈ 16 mm at the chin, fading to ≈ 2 mm at the angle
 * (gonion); follows the lower border of the body hull (body/head.ts jawArch) so the soft tissue
 * under the border keeps ≥ 4 mm (≈ 7 mm under the menton). The symphysis (alveolar crest →
 * menton) is ≈ 31 mm tall.
 */
const baseLift = (z: number) => 0.0105 * sstep(-0.012, 0.060, z) + 0.0070 * sstep(0.010, 0.068, z) - 0.0008 * sstep(0.030, 0.070, z);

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

/** Thickness of the orbital plates of the frontal bone (orbital roofs) over the orbit cavities. */
const ORBITAL_PLATE = 0.0018;
/** Upper surface of the cribriform plate (floor of the olfactory fossae, ≈ AIRWAY.nasalCavity.yMax). */
export const CRIBRIFORM_Y = 1.6415;

/**
 * Floor of the anterior cranial fossa: the orbital roofs (thin orbital plates over the orbit cavities,
 * dome-shaped, sloping down to the lesser wings and the optic canals), the cribriform plate between
 * them (lower than the roofs: the olfactory fossae; the ethmoid under it is solid) and the inner table
 * behind the frontal sinuses. The cranial cavity (brainEnvelope({ base: true }) + 2 mm) excludes it and
 * the frontal lobes keep 3 mm above it (nervous/brain.ts). The crista galli (cristaGalli()) is not part
 * of the keep-out: it projects into the longitudinal fissure between the gyri recti. `k` blends the parts into
 * each other (a little larger there): the frontal lobes, which take its shape, get no ridges between them.
 */
export function anteriorFossaKeepout(k = 0): SdfNode {
  return S.smooth(k,
    S.offset(orbitCavity(1), ORBITAL_PLATE),
    S.offset(orbitCavity(-1), ORBITAL_PLATE),
    // cribriform plate and ethmoid between the orbits (its top: the olfactory fossae)
    S.box([0, CRIBRIFORM_Y - 0.020, 0.058], [0.0125, 0.020, 0.0245], { round: 0.0025 }),
    // inner table behind the frontal sinuses (the cavities with their lining + ≥ 1.5 mm of bone)
    S.offset(frontalSinusShape(), 0.0030),
  );
}

/** Crista galli: a thin midline crest on the cribriform plate (attachment of the falx cerebri). */
export function cristaGalli(): SdfNode {
  return S.inter(
    S.ellipsoid([0, CRIBRIFORM_Y + 0.0010, 0.0645], [0.0011, 0.0095, 0.0095]),
    S.plane([0, -1, 0], -(CRIBRIFORM_Y - 0.003)),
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

/** Bregma and lambda with the planes of the coronal and lambdoid sutures through them (normals out of the parietal bones). */
const BREGMA: V3 = [0, 1.739, 0.012], CORONAL_N: V3 = norm([0, 0.236, 0.972]);
const LAMBDA: V3 = [0, 1.716, -0.072], LAMBDOID_N: V3 = norm([0, -0.282, -0.959]);
/** Arch of the squamous suture seen from the side: centre and radius. */
const SQUAMA = { y: 1.613, z: -0.013, r: 0.059 };
const outerTable = () => S.offset(brainEnvelope(), 0.0085);

function vault(): SdfNode {
  // the outer table and, blended into it, the squamous part of the temporal bone: the lateral wall below the
  // temporal lobe, down to the ear canal
  const solid = () => S.smooth(0.009,
    S.tag(outerTable(), BONE, 'skel_parietal'),
    S.bilateral(S.ellipsoid([0.0530, 1.6300, -0.0140], [0.0135, 0.0185, 0.0250], { t: BONE, l: 'skel_temporal' })),
    // the occipital squama runs over the notch between the cerebrum and the cerebellum in one curve
    S.ellipsoid([0, 1.6480, -0.0600], [0.0460, 0.0340, 0.0365], { t: BONE, l: 'skel_occipital' }),
  );
  // region boundaries (box half-spaces so pruning can cull them)
  const front = halfBox(BREGMA, CORONAL_N, 0.3);
  const back = halfBox(LAMBDA, LAMBDOID_N, 0.3);
  // (the temporal squama ends above in the arch of its suture)
  const { r: sR, y: sY, z: sZ } = SQUAMA;
  const tempL = S.inter(S.box([0.142, 1.585, -0.010], [0.1, 0.087, 0.052]),
    S.union(S.box([0.142, 1.505, -0.010], [0.1, sY - 1.505, 0.06]), S.cylinder([0.042, sY, sZ], [0.242, sY, sZ], sR)));
  const tempR = S.mirrorX(tempL);
  // the sphenoid occupies the middle of the cranial base (body, greater wings, sella)
  const sph = S.box([0, 1.613, 0.019], [0.046, 0.017, 0.019], { round: 0.004 });
  const notT = S.union(tempL, tempR, sph);
  const name = (region: SdfNode, l: string) => S.labelOnly(S.tag(S.inter(region, S.offset(solid(), 0.00005)), BONE, l));
  return S.union(
    solid(),
    name(tempL, 'skel_temporal'), name(tempR, 'skel_temporal'), name(sph, 'skel_sphenoid'),
    name(S.subtract(front, notT), 'skel_frontal'), name(S.subtract(back, notT), 'skel_occipital'),
  );
}

/**
 * The sutures of the vault: shallow zigzag grooves along the borders of its bones — coronal and lambdoid
 * in their planes down to the temporal bones, sagittal between bregma and lambda, squamous above the temporal bones.
 */
function sutures(): SdfNode {
  const env = compile(brainEnvelope(), { tissue: () => 0, label: () => 0 });
  const C: V3 = [0, 1.680, -0.010];
  // the point of the outer table on the ray from the middle of the brain through q, raised by `up`
  const onVault = (q: V3, up: number): V3 => {
    const d = norm([q[0] - C[0], q[1] - C[1], q[2] - C[2]]);
    let lo = 0.03, hi = 0.13;
    for (let k = 0; k < 40; k++) {
      const m = (lo + hi) / 2;
      if (evalD(env, C[0] + d[0] * m, C[1] + d[1] * m, C[2] + d[2] * m) < 0.0085 + up) lo = m; else hi = m;
    }
    return [C[0] + d[0] * lo, C[1] + d[1] * lo, C[2] + d[2] * lo];
  };
  const TOOTH = 0.0042, AMP = 0.0019, R = 0.0020, UP = 0.0013;
  const rnd = prng(11);
  // along the line f(t), t ∈ [0, 1], teeth to both sides in the direction `across`
  const groove = (f: (t: number) => V3, across: V3, k = 1): SdfNode => {
    const base = Array.from({ length: 41 }, (_, i) => onVault(f(i / 40), UP));
    let L = 0;
    for (let i = 1; i < base.length; i++) L += Math.hypot(base[i][0] - base[i - 1][0], base[i][1] - base[i - 1][1], base[i][2] - base[i - 1][2]);
    const n = Math.round(L / TOOTH), pts: V3[] = [];
    for (let i = 0; i <= n; i++) {
      const a = i === 0 || i === n ? 0 : (i % 2 ? 1 : -1) * AMP * k * (0.55 + 0.9 * rnd());
      const p = polyAt(base, (i + (i && i < n ? 0.5 * (rnd() - 0.5) : 0)) / n);
      pts.push(onVault([p[0] + across[0] * a, p[1] + across[1] * a, p[2] + across[2] * a], UP));
    }
    return S.tube(pts, R);
  };
  // half of a suture in the plane (q0, n) from the midline down the left side to the angle `end` from upright
  const half = (q0: V3, n: V3, end: number) => {
    // the middle of the brain moved into the plane, and the upward direction in it
    const h = (C[0] - q0[0]) * n[0] + (C[1] - q0[1]) * n[1] + (C[2] - q0[2]) * n[2];
    const o: V3 = [C[0] - n[0] * h, C[1] - n[1] * h, C[2] - n[2] * h];
    const up = norm([0, n[2] * Math.sign(n[2]), -n[1] * Math.sign(n[2])]);
    return groove((t) => {
      const a = t * end, c = Math.cos(a) * 0.08, s = Math.sin(a) * 0.08;
      return [o[0] + s, o[1] + up[1] * c, o[2] + up[2] * c];
    }, n);
  };
  const mid = groove((t) => [0, BREGMA[1] + (LAMBDA[1] - BREGMA[1]) * t + 0.012 * Math.sin(Math.PI * t), BREGMA[2] + (LAMBDA[2] - BREGMA[2]) * t], [1, 0, 0]);
  // the squamous suture arches over the temporal bone from the end of the coronal to that of the lambdoid one
  const squamous = groove((t) => {
    const z = 0.0336 - 0.0881 * t;
    return [0.07, SQUAMA.y + Math.sqrt(SQUAMA.r ** 2 - (z - SQUAMA.z) ** 2), z];
  }, [0, 1, 0], 0.45);
  return S.union(mid, S.bilateral(S.union(half(BREGMA, CORONAL_N, 2.08), half(LAMBDA, LAMBDOID_N, 1.80), squamous)));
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
    // (follows the dental arch; ≈ 14 mm of soft tissue in front of point A)
    S.ellipsoid([0.0105, 1.5905, 0.0750], [0.0150, 0.0125, 0.0085], T('skel_maxilla')),
    // upper alveolar process along the dental arch (teeth are built by the digestive module)
    S.tube(UPPER_ALVEOLAR, UPPER_ALVEOLAR_RS, { smooth: 3, ...T('skel_maxilla') }),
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
    // medial pterygoid plate: the lateral border of the choana (respiratory nose.ts CHOANA reaches
    // x 14.2 mm), a 2.8 mm sagittal plate from the body of the sphenoid down to the hamulus level with
    // the posterior edge of the hard palate, its free posterior border ≈ 9 mm behind the choanal frame
    // (in front of the tubal torus); its root fills in up to the body of the sphenoid (whose box ends
    // ≈ 1.8 mm medial to the plate), leaving the vault of the nasopharynx to shape the bone between them
    S.smooth(0.0015,
      S.box([0.0157, 1.6010, 0.0250], [0.0014, 0.0140, 0.0065], { round: 0.0010, ...T('skel_sphenoid') }),
      S.box([0.0137, 1.6095, 0.0235], [0.0017, 0.0040, 0.0050], { round: 0.0010, ...T('skel_sphenoid') }),
    ),
    // temporal bone: zygomatic process root above the jaw joint
    S.ellipsoid([0.0598, 1.6212, 0.0055], [0.0062, 0.0058, 0.0092], T('skel_temporal')),
    S.tag(petrousMass(1), BONE, 'skel_temporal'),
    // styloid process
    S.cone([0.0470, 1.6010, -0.0080], [0.0400, 1.5840, 0.0030], 0.0016, 0.0009, T('skel_temporal')),
  );
}

function faceMid(): SdfNode {
  const T = (l: string) => ({ t: BONE, l });
  return S.union(
    // hard palate (palatine processes of the maxillae + palatine bones), front inside the set-back arch,
    // and the horizontal plates of the palatine bones: the back of the palate ends in a blunt 2.6 mm edge
    // under the choanae (their lower border, 1 mm under the airway's nasal floor); the soft palate hangs
    // from it. The plates blend into the thinning back of the palate (a hard union left a crevice
    // between them and the palate's tapering tip), the blend clipped at their upper surface.
    ...((): SdfNode[] => {
      const pal = S.ellipsoid([0, 1.5735 + ORAL_LIFT, 0.0555], [0.0205, 0.0036, 0.0250], T('skel_palate'));
      const plates = S.box([0, 1.5877, 0.0380], [0.0150, 0.0013, 0.0085], { round: 0.0012, ...T('skel_palate') });
      return [pal, S.inter(S.smooth(0.003, pal, plates), S.plane([0, 1, 0], 1.5890, T('skel_palate')))];
    })(),
    // ethmoid (between the orbits, under the anterior cranial fossa) — carved by the nasal cavity
    // (front ≈ 3 mm behind the frontal processes: keeps the medial canthus soft tissue ≥ 3 mm)
    S.box([0, 1.6220, 0.0510], [0.0182, 0.0280, 0.0225], { round: 0.004, ...T('skel_ethmoid') }),
    // body of the sphenoid (under the sella) and the clivus sloping down to the foramen magnum
    S.box([0, 1.6100, 0.0180], [0.0125, 0.0095, 0.0125], { round: 0.003, ...T('skel_sphenoid') }),
    S.capsule([0, 1.6140, 0.0080], [0, 1.5985, -0.0175], 0.0068, T('skel_occipital')),
    // anterior nasal spine at the front of the nasal floor (≈ 10 mm behind the subnasale skin)
    S.cone([0, 1.5900, 0.0810], [0, 1.5896, 0.0885], 0.0030, 0.0013, T('skel_maxilla')),
    // external occipital protuberance (inion)
    S.ellipsoid([0, 1.6390, -0.0920], [0.0080, 0.0050, 0.0050], T('skel_occipital')),
  );
}

/** Occipital condyles (articulate with the atlas). Added after carving so the foramen does not remove them. */
function condyles(): SdfNode {
  return S.bilateral(S.ellipsoid([0.0160, 1.5960, -0.0310], [0.0046, 0.0036, 0.0085], { t: BONE, l: 'skel_occipital' }));
}

/**
 * Posterior part of the vomer: a 2 mm midline plate from the horizontal plates of the palatine bones up
 * to the body of the sphenoid, ending behind in the free edge between the choanae (in the choanal frame,
 * respiratory nose.ts CHOANA: the choanae leave ≥ 1.2 mm of it on each side of the midline). Added after
 * carving, since the bony nasal cavity is carved across the midline; inside the mucosa of the septum
 * (respiratory nose.ts septumHalf 1.2 mm), so it shows with the soft tissue hidden. It ends in front
 * where the olfactory clefts (OLFACTORY_CLEFT, carved across the midline) rise above the posterior roof.
 * (Named as part of the bony nasal cavity: the skeleton has no label of its own for the vomer.)
 */
function vomer(): SdfNode {
  return S.box([0, 1.6037, 0.0333], [0.0010, 0.0157, 0.0048], { round: 0.0008, t: BONE, l: 'skel_nasal_cavity' });
}

/**
 * Lower part of the choanal frame (respiratory nose.ts CHOANA: z ≈ 27.5–31 mm): the posterior border of
 * the palatine bones and the lower end of the vomer's free edge, from the horizontal plates up into
 * the body of the sphenoid above (y ≥ 1.6005). The respiratory lumens carve both choanae out of it,
 * so each bony choana keeps the oval of the soft one down to its lower border and the vomer's edge
 * between them runs on to the palate (without it the lower corners of each bony choana stood open
 * under the airway wall, and the bottom of the mass above stuck out beside the vomer). Added after
 * carving, inside the airway wall (soft tissue hides it in the full view).
 */
function choanalSill(): SdfNode {
  // its back face, like the rest of the frame, keeps clear of the pharynx corridor (pharynxKeepout)
  return S.subtract(
    S.box([0, 1.5947, 0.0292], [0.0150, 0.0083, 0.0019], { round: 0.0006, t: BONE, l: 'skel_palate' }),
    S.tag(pharynxKeepout(), BONE, 'skel_palate'),
  );
}

/** Keep-out of the pharynx corridor (landmarks CORRIDORS) near the skull base, carved out of the skull. */
function pharynxKeepout(): SdfNode {
  return corridorKeepout(CORRIDORS.filter((c) => c.name === 'pharynx'), CLEARANCE + 0.0008);
}

function carve(): SdfNode {
  // the cranial cavity reaches down to the orbital roofs and the cribriform plate (base envelope)
  const env = brainEnvelope({ base: true });
  const cavity = S.tag(S.subtract(S.offset(env, 0.002), S.union(skullBaseKeepout(), cristaGalli())), BONE, 'skel_cranium');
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
  // bony nasal cavity (inside AIRWAY.nasalCavity; the respiratory lumen and its wall sit inside it),
  // under a roof ≈ 2.5 mm above the airway's (respiratory nose.ts POSTERIOR_ROOF: flat under the
  // sphenoid, ≈ 25 mm above the nasal floor back to the choanae, rising towards the cribriform plate):
  // the ethmoid above it is solid, without an empty gap over the olfactory region. The
  // olfactory clefts beside the septum (the slits of respiratory nose.ts OLFACTORY_CLEFT, 1.5 mm wider
  // and higher for the mucosa) reach up to the cribriform plate: 1.5 mm of bone under CRIBRIFORM_Y.
  const roofN = norm([0, 1, -0.917]);
  const PR = POSTERIOR_ROOF, prN = norm([0, 1, -PR.rise]);
  const cl = OLFACTORY_CLEFT;
  const clN = norm([0, 1, -cl.backSlope]), clL = norm([1, cl.taper, 0]), clR = norm([-1, cl.taper, 0]);
  const cleft = S.inter(
    S.plane(clL, clL[0] * cl.x + clL[1] * cl.baseY + 0.0015),
    S.plane(clR, -clR[0] * cl.x + clR[1] * cl.baseY + 0.0015),
    S.plane([0, 1, 0], cl.roofY + 0.0015),
    S.plane(clN, clN[1] * cl.backY + clN[2] * cl.backZ + 0.0015),
  );
  const nasal = S.tag(S.inter(
    S.union(
      S.box([0, 1.6065, 0.0520], [0.0150, 0.0160, 0.0220], { round: 0.005 }),
      S.box([0, 1.6310, 0.0600], [0.0085, 0.0135, 0.0200], { round: 0.003 }),
    ),
    S.union(
      S.plane([0, 1, 0], PR.y + 0.0025), S.plane(prN, prN[1] * (PR.y + 0.0025) + prN[2] * PR.z0),
      S.plane(roofN, roofN[1] * 1.6120 + roofN[2] * 0.045), cleft,
    ),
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
  const corr = S.tag(pharynxKeepout(), BONE, 'skel_sphenoid');
  return S.union(cavity, orbits, optic, aperture, nasal, foramen, jug, sella, chiasm, vagal, fossae, corr);
}

/** How far the jaws stay behind the mucosa of the mouth and the surface of the gums (m). */
const BONE_BEHIND_MUCOSA = 0.0005;
/** Parts of the oral cavity (layout frame) grown by it, in place: what the jaws are cut by. */
const behindMucosa = (parts: SdfNode[]) => S.translate(S.offset(S.union(...parts), BONE_BEHIND_MUCOSA), [0, ORAL_LIFT, 0]);

export function skull(): SdfNode {
  const mass = S.subtract(S.smooth(0.0035,
    S.smooth(0.006,
      vault(),
      // mastoid process behind the ear canal: a blunt cone growing down out of the squama
      S.bilateral(S.cone([0.0540, 1.6140, -0.0250], [0.0566, 1.5915, -0.0190], 0.0105, 0.0055, { t: BONE, l: 'skel_temporal' })),
    ),
    S.bilateral(faceHalf()), faceMid(),
  ), S.tag(sutures(), BONE, 'skel_parietal'), 0.0012);
  // the alveolar process keeps behind the mucosa of the upper vestibule (as the mandible below does)
  const crestIn = S.tube(catmullRom(UPPER_ALVEOLAR, 3), catmullRomRadii(UPPER_ALVEOLAR_RS, 3).map((r) => r + 0.0010 - BONE_BEHIND_MUCOSA));
  const cut = S.subtract(S.bilateral(behindMucosa(upperVestibule())), S.union(crestIn, S.mirrorX(crestIn)));
  return S.union(S.subtract(S.subtract(mass, carve()), S.tag(cut, BONE, 'skel_maxilla'), 0.0008), condyles(), vomer(), choanalSill());
}

// ───────────────────────── mandible ─────────────────────────

export function mandible(): SdfNode {
  const T = { t: BONE, l: 'skel_mandible' };
  // body: inferior border curve and alveolar crest curve (left half, from the midline back)
  // the alveolar crest follows the lower teeth in the rest position (jaw slightly open; thin over the
  // incisor roots, ≈ 0.8 mm below their crown necks); the lower border rises towards the chin with the
  // oral complex (mandibular plane ≈ 26°); the symphysis (≈ 31 mm) leans back along the incisor roots
  // to point B and the mental protuberance (bony pogonion) lies ≈ 2 mm in front of it, ≈ 11 mm behind
  // the soft-tissue chin
  const baseC: V3[] = ([[0, 1.5125, 0.0700], [0.0120, 1.5135, 0.0668], [0.0230, 1.5160, 0.0575], [0.0312, 1.5200, 0.0447],
    [0.0368, 1.5240, 0.0328], [0.0410, 1.5310, 0.0212], [0.0436, 1.5390, 0.0125], [0.0452, 1.5470, 0.0075]] as V3[])
    .map((p) => [p[0], p[1] + baseLift(p[2]), p[2]] as V3);
  const crestC: V3[] = MANDIBLE_CREST;
  const base = catmullRom(baseC, 3), crest = catmullRom(crestC, 3);
  const crestR = catmullRomRadii(LOWER_CREST_RS, 3);
  // crest radius at arc-length fraction t (the crest polyline and its radii have the same samples)
  const cum: number[] = [0];
  for (let i = 1; i < crest.length; i++) cum.push(cum[i - 1] + Math.hypot(crest[i][0] - crest[i - 1][0], crest[i][1] - crest[i - 1][1], crest[i][2] - crest[i - 1][2]));
  const rAt = (t: number) => {
    const s = t * cum[cum.length - 1];
    let i = 1;
    while (i < cum.length - 1 && cum[i] < s) i++;
    const u = Math.min(1, Math.max(0, (s - cum[i - 1]) / (cum[i] - cum[i - 1] || 1)));
    return crestR[i - 1] + (crestR[i] - crestR[i - 1]) * u;
  };
  // vertical "ribs" between the two curves fill the body into a continuous plate
  const parts: SdfNode[] = [];
  const n = 15;
  for (let i = 0; i <= n; i++) {
    const t = i / n;
    const b = polyAt(base, t * 0.93), c = polyAt(crest, t);
    parts.push(S.cone(b, c, 0.0056, rAt(t), T));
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
    S.tube(crest, crestR, T),
    // mental protuberance (chin): a low triangular eminence, its apex up at the midline, its base on
    // the lower border between the mental tubercles (broad soft blend: no knob)
    S.smooth(0.006,
      S.ellipsoid([0, 1.5180 + baseLift(0.0730), 0.0768], [0.0070, 0.0085, 0.0046], T),
      S.ellipsoid([0.0080, 1.5140 + baseLift(0.0730), 0.0738], [0.0050, 0.0042, 0.0038], T),
    ),
    // ramus: thin plate + thick posterior and anterior borders
    ...ramusRibs,
    S.tube([G, lerp(G, C, 0.35), lerp(G, C, 0.7), C], [0.0046, 0.0042, 0.0038, 0.0036], T),
    S.tube([[0.0290, 1.5480 + ORAL_LIFT - 0.009, 0.0290], A, lerp(A, K, 0.4), lerp(A, K, 0.75), K], [0.0042, 0.0040, 0.0034, 0.0028, 0.0022], { smooth: 3, ...T }),
    // condylar process (head sits in the mandibular fossa just in front of the ear canal)
    S.smooth(0.006,
      S.cone(C, [0.0578, 1.6060, 0.0074], 0.0036, 0.0044, T), // neck
      S.ellipsoid([0.0580, 1.6080, 0.0080], [0.0088, 0.0046, 0.0052], { ...T, m: frameX(norm([1, 0, -0.3])) }),
    ),
  );
  // point B: the shallow concavity of the symphysis below the incisor roots, above the chin
  const B = S.ellipsoid([0, 1.5460, 0.0860], [0.0150, 0.0052, 0.0065], T);
  // both sides under the teeth keep behind the mucosa of the mouth's floor and of the lower vestibule: the bone reached
  // up to 1.3 mm into the cavity, was carved by it to the gum's own surface and showed as a pale rim along the gum.
  // The crest stays whole inside the gum (digestive/mouth.ts: 1 mm around it)
  const crestIn = S.tube(crest, crestR.map((r) => r + 0.0010 - BONE_BEHIND_MUCOSA), T);
  const fl = MOUTH.floor;
  const cut = S.subtract(S.union(
    behindMucosa([S.ellipsoid([0, fl.c[1], fl.c[2] - 0.001], fl.r)]), S.bilateral(behindMucosa(lowerVestibule())),
  ), S.union(crestIn, S.mirrorX(crestIn)));
  return S.subtract(S.subtract(S.smooth(0.003, half, S.mirrorX(half)), B, 0.003), S.tag(cut, BONE, 'skel_mandible'), 0.0008);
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

