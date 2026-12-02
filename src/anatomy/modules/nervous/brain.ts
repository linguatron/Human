/**
 * Brain: cerebral hemispheres (lobes as labelled regions, gyri via ridged displacement,
 * longitudinal and lateral fissures), cerebellum with folia, brainstem, diencephalon base,
 * pituitary, olfactory bulbs and the optic pathway (optic nerves → chiasm → tracts).
 *
 * The brain fills offset(brainEnvelope(), −1.5 mm) but stays ≥ 3 mm clear of the bone that the
 * skeleton module places inside the envelope (orbit roofs, cribriform plate, petrous ridges).
 */
import * as S from '../../../sdf/build';
import type { SdfNode, V3 } from '../../../sdf/types';
import { compile } from '../../../sdf/compile';
import { evalD } from '../../../sdf/evalScalar';
import { catmullRom } from '../../../sdf/math';
import { FORAMEN_MAGNUM } from '../../landmarks';
import { halfBox, mxp } from '../skeleton/util';
import { anteriorFossaKeepout, petrousKeepout, ORBIT_APEX_L, CHIASM, SELLA } from '../skeleton/skull';

const GRAY = 'brain_gray', WHITE = 'brain_white', NERVE = 'nerve';

/** Cerebrum envelope pieces (from brainEnvelope(), without the cerebellum / brainstem). */
function cerebrumBase(): SdfNode {
  return S.offset(S.smooth(0.012,
    S.ellipsoid([0, 1.680, -0.010], [0.066, 0.058, 0.084]),
    S.ellipsoid([0, 1.668, 0.030], [0.055, 0.045, 0.045]),
    S.ellipsoid([0.048, 1.660, 0.006], [0.019, 0.019, 0.033]),
    S.ellipsoid([-0.048, 1.660, 0.006], [0.019, 0.019, 0.033]),
  ), -0.0015);
}

/** Cerebellum envelope (shrunk). */
export function cerebellumBase(): SdfNode {
  return S.offset(S.ellipsoid([0, 1.624, -0.058], [0.050, 0.025, 0.032]), -0.0015);
}

/** Brainstem axis (from the envelope's capsule). */
const BS_TOP: V3 = [0, 1.656, -0.019];
const BS_BOT: V3 = [FORAMEN_MAGNUM[0], FORAMEN_MAGNUM[1] + 0.001, FORAMEN_MAGNUM[2] + 0.0005];

/** Longitudinal fissure between the hemispheres (above the corpus callosum, full depth at the poles). */
function longitudinalFissure(): SdfNode {
  return S.union(
    S.box([0, 1.745, -0.010], [0.0010, 0.039, 0.110], { round: 0.0006 }),
    S.box([0, 1.660, 0.075], [0.0010, 0.060, 0.034], { round: 0.0006 }),
    S.box([0, 1.660, -0.093], [0.0010, 0.060, 0.040], { round: 0.0006 }),
  );
}

/**
 * Cerebral cortex split into labelled lobes WITHOUT internal seams: the whole cortex is one child
 * (labelled parietal) and each other lobe is the same surface inflated by 50 µm and clipped to its
 * region, so inside its region it wins the label while the geometry stays continuous.
 */
function cerebrum(): SdfNode {
  // gyri & sulci: ridged noise with negative amplitude → thin grooves (sulci) between broad gyri
  const gyri = S.disp(cerebrumBase(), 'ridged', -0.0014, 82, { seed: 7 });
  const core = S.subtract(gyri, S.union(longitudinalFissure(), S.offset(cerebellumBase(), 0.0022), S.capsule(BS_TOP, [0, 1.630, -0.026], 0.0115)), 0.0008);
  // lobe partitions (box half-spaces → finite bounds for pruning)
  const front = halfBox(CENTRAL_PLANE.p, CENTRAL_PLANE.n, 0.2);
  const back = halfBox([0, 1.712, -0.066], [0, -0.33, -0.944], 0.2);
  // temporal lobe: below the lateral fissure, behind the orbits
  const tempPlane = halfBox([0, 1.6606, 0], [0, -1, -0.353], 0.2);
  const temps = S.union(
    S.inter(tempPlane, S.box([0.126, 1.60, -0.044], [0.1, 0.1, 0.086])),
    S.inter(tempPlane, S.box([-0.126, 1.60, -0.044], [0.1, 0.1, 0.086])),
  );
  const EPS = 0.00005;
  const lobe = (region: SdfNode, label: string) => S.tag(S.inter(S.offset(core, EPS), region), GRAY, label);
  return S.union(
    S.tag(core, GRAY, 'nerv_parietal_lobe'),
    lobe(temps, 'nerv_temporal_lobe'),
    lobe(S.subtract(front, temps), 'nerv_frontal_lobe'),
    lobe(S.subtract(back, temps), 'nerv_occipital_lobe'),
  );
}

/** Frontal / parietal boundary (the central sulcus lies on it). */
const CENTRAL_PLANE = { p: [0, 1.736, -0.004] as V3, n: [0, 0.30, 0.954] as V3 };

let cerebrumC: ReturnType<typeof compile> | null = null;
/** March from `o` along `d` until leaving the (smooth, undisplaced) cerebrum; returns a point 0.4 mm inside. */
function toSurface(o: V3, d: V3): V3 {
  cerebrumC ??= compile(cerebrumBase(), { tissue: () => 0, label: () => 0 });
  let t = 0.005;
  while (t < 0.13 && evalD(cerebrumC, o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t) < 0) t += 0.0004;
  t -= 0.0004;
  return [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
}

/**
 * Central sulcus (left): on the frontal/parietal boundary from near the midline down and forward
 * towards the lateral fissure, with a gentle natural wave.
 */
function centralSulcusLine(): V3[] {
  const { p, n } = CENTRAL_PLANE;
  const zOn = (y: number) => p[2] - (n[1] / n[2]) * (y - p[1]);
  const pts: V3[] = [];
  for (let k = 0; k <= 9; k++) {
    const th = (6 + (72 * k) / 9) * (Math.PI / 180);
    const d: V3 = [Math.sin(th), Math.cos(th), 0];
    let q: V3 = [0, 1.665, zOn(1.70)];
    for (let it = 0; it < 3; it++) {
      const s = toSurface([0, 1.665, q[2]], d);
      q = [s[0], s[1], zOn(s[1]) + 0.0016 * Math.sin(k * 1.9)];
    }
    pts.push(toSurface([0, 1.665, q[2]], d));
  }
  return pts;
}

/**
 * Lateral (Sylvian) fissure on the left hemisphere: from the temporal pole back along the upper
 * border of the temporal lobe, ending with the short posterior ascending ramus. The control points
 * are projected onto the cerebral surface so the groove follows the curved hemisphere.
 */
const SYLVIAN_YZ: [number, number][] = [
  [1.6505, 0.0330], [1.6540, 0.0200], [1.6585, 0.0060], [1.6635, -0.0080], [1.6690, -0.0220],
  [1.6745, -0.0350], [1.6800, -0.0450], [1.6880, -0.0520],
];
function sylvianLine(): V3[] {
  return SYLVIAN_YZ.map(([y, z]) => toSurface([0.02, y, z], [1, 0, 0]));
}

/** A surface groove along `line`: a wide lip + a deep narrow slit `depth` metres further in along `inward`. */
function groove(line: V3[], r: number, inward: (p: V3) => V3, depth: number): SdfNode {
  const P = catmullRom(line, 3);
  const n = P.length;
  const w = (i: number) => Math.sin((Math.min(i, n - 1 - i) / (n - 1)) * Math.PI * 1.6 + 0.35);
  const rim = S.tube(P, P.map((_, i) => r * (0.75 + 0.35 * Math.min(1, w(i)))));
  const deep = S.tube(P.map((p) => { const d = inward(p); return [p[0] + d[0] * depth, p[1] + d[1] * depth, p[2] + d[2] * depth] as V3; }),
    P.map((_, i) => r * (0.45 + 0.25 * Math.min(1, w(i)))));
  return S.union(rim, deep);
}

/** Lateral (Sylvian) fissure and central sulcus on both hemispheres. */
function namedSulci(): SdfNode {
  const lateral = groove(sylvianLine(), 0.0013, () => [-1, 0, 0], 0.0022);
  const central = groove(centralSulcusLine(), 0.0010, (p) => {
    const l = Math.hypot(p[0], p[1] - 1.665) || 1;
    return [-p[0] / l, -(p[1] - 1.665) / l, 0];
  }, 0.0018);
  return S.union(
    S.tag(S.union(lateral, S.mirrorX(lateral)), GRAY, 'nerv_lateral_sulcus'),
    S.tag(S.union(central, S.mirrorX(central)), GRAY, 'nerv_central_sulcus'),
  );
}

function cerebellum(): SdfNode {
  const cb = S.disp(cerebellumBase(), 'waves', 0.00035, 1795, { axis: [0, 1, -0.38], seed: 1 });
  const carved = S.subtract(cb, S.union(
    S.capsule(BS_TOP, BS_BOT, 0.0125), // the brainstem lies in front of it
    S.box([0, 1.624, -0.0905], [0.0012, 0.020, 0.006], { round: 0.0008 }), // posterior notch between hemispheres
  ), 0.0015);
  const vermisBox = S.box([0, 1.624, -0.058], [0.0075, 0.03, 0.04]);
  return S.union(
    S.tag(S.inter(carved, vermisBox), 'cerebellum', 'nerv_vermis'),
    S.tag(S.subtract(carved, vermisBox), 'cerebellum', 'nerv_cerebellum'),
  );
}

function brainstem(): SdfNode {
  const W = { t: WHITE };
  const mid = S.smooth(0.003,
    S.capsule(BS_TOP, [0, 1.640, -0.0235], 0.0100, W),
    // cerebral peduncles diverging up and forward
    S.capsule([0.004, 1.639, -0.0175], [0.0115, 1.6555, -0.0060], 0.0052, W),
    S.capsule([-0.004, 1.639, -0.0175], [-0.0115, 1.6555, -0.0060], 0.0052, W),
    // colliculi (tectum) on the back
    ...[1, -1].flatMap((s) => [S.sphere([s * 0.0042, 1.6505, -0.0300], 0.0030, W), S.sphere([s * 0.0040, 1.6435, -0.0325], 0.0026, W)]),
  );
  const pons = S.ellipsoid([0, 1.6270, -0.0210], [0.0135, 0.0100, 0.0105], W);
  const medulla = S.smooth(0.003,
    S.cone([0, 1.6170, -0.0270], BS_BOT, 0.0088, 0.0062, W),
    S.ellipsoid([0.0064, 1.6090, -0.0245], [0.0026, 0.0052, 0.0028], W), // olives
    S.ellipsoid([-0.0064, 1.6090, -0.0245], [0.0026, 0.0052, 0.0028], W),
  );
  return S.union(
    S.tag(mid, WHITE, 'nerv_midbrain'),
    S.tag(pons, WHITE, 'nerv_pons'),
    S.tag(medulla, WHITE, 'nerv_medulla'),
  );
}

/** Optic nerves (chiasm → orbit apex, where the eye module's optic nerve begins), chiasm and tracts. */
function opticPathway(): SdfNode {
  const half = S.union(
    S.tag(S.tube([[0.0040, 1.6362, 0.0300], [0.0085, 1.6378, 0.0335], ORBIT_APEX_L, [0.0175, 1.6403, 0.0415]], 0.0019, { t: NERVE }), NERVE, 'nerv_optic_nerve'),
    S.tag(S.tube([[0.0045, 1.6365, 0.0245], [0.0110, 1.6395, 0.0140], [0.0170, 1.6435, 0.0020], [0.0205, 1.6475, -0.0080]], [0.0017, 0.0016, 0.0016, 0.0015], { smooth: 3, t: WHITE }), WHITE, 'nerv_optic_tract'),
  );
  return S.union(
    half, S.mirrorX(half),
    S.tag(S.ellipsoid(CHIASM, [0.0072, 0.0021, 0.0046]), NERVE, 'nerv_optic_chiasm'),
  );
}

function baseStructures(): SdfNode {
  return S.union(
    // pituitary gland in the sella turcica + infundibulum (stalk)
    S.tag(S.smooth(0.0015,
      S.ellipsoid([SELLA[0], SELLA[1] - 0.0002, SELLA[2]], [0.0055, 0.0038, 0.0045]),
      S.capsule([0, 1.6280, 0.0185], [0, 1.6400, 0.0150], 0.0012),
    ), 'brain_gray', 'nerv_pituitary'),
    // mammillary bodies (hypothalamus)
    S.tag(S.union(S.sphere([0.0028, 1.6410, 0.0040], 0.0024), S.sphere([-0.0028, 1.6410, 0.0040], 0.0024)), WHITE, 'nerv_hypothalamus'),
    // olfactory bulbs and tracts lying on the cribriform plate
    S.tag(S.union(...[1, -1].map((s) => S.smooth(0.001,
      S.ellipsoid([s * 0.0045, 1.6497, 0.0620], [0.0020, 0.0012, 0.0062]),
      S.tube([[s * 0.0045, 1.6500, 0.0560], [s * 0.0070, 1.6505, 0.0450], [s * 0.0095, 1.6510, 0.0360]], 0.0009),
    ))), 'brain_white', 'nerv_olfactory'),
  );
}

/** Whole brain (solid, nervous layer). Ventricles are carved by the csf lumen automatically. */
export function brain(): SdfNode {
  // basal cistern around the chiasm / pituitary stalk: exposes the optic pathway from below
  const cistern = S.ellipsoid([0, 1.6300, 0.0225], [0.0120, 0.0080, 0.0125]);
  // orbital surfaces of the frontal lobes: the brain rests on the orbit roofs. The carve opens
  // laterally and forwards (no "lip"), so the frontal poles curve smoothly over the orbits.
  const orbital = S.tag(S.smooth(0.008,
    S.ellipsoid([0.0370, 1.6395, 0.0640], [0.0330, 0.0245, 0.0420]),
    S.ellipsoid([-0.0370, 1.6395, 0.0640], [0.0330, 0.0245, 0.0420]),
    S.offset(anteriorFossaKeepout(), 0.003),
  ), GRAY, 'nerv_frontal_lobe');
  const cerebralParts = S.subtract(
    S.subtract(
      S.union(cerebrum(), cerebellum(), brainstem()),
      S.union(
        S.tag(S.offset(petrousKeepout(), 0.003), GRAY, 'nerv_temporal_lobe'),
        S.tag(cistern, GRAY, 'nerv_hypothalamus'),
        namedSulci(),
      ),
      0.0010,
    ),
    orbital,
    0.0035,
  );
  return S.union(cerebralParts, opticPathway(), baseStructures());
}

/** Exported for POIs / paths. */
export const BRAIN_CENTER: V3 = [0, 1.680, -0.010];
export { mxp };
