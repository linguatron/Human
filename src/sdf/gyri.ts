/**
 * Cortical folding: the displacement functions 'gyri' (cerebral hemispheres) and 'folia' (cerebellum)
 * of disp nodes (types.ts DispNode).
 *
 * 'gyri' carves all sulci, named and secondary, into the smooth hemisphere d = ch(p). Where they run is a
 * baked map (gyriMap.ts, made by tools/brain/bakeGyri.ts): the distance s along the cortex from a point to
 * the axis of the nearest sulcus (rounded at the junctions, larger on the axis of a shallow sulcus), as a
 * function of the direction from the apex of the hemisphere's gyral cones — six cube faces per hemisphere,
 * the right one mirrored to the left, with a pattern of its own. In the plane (s, d) a gyrus is a half-space
 * with a rounded shoulder: the corner between the surface d = 0 and the wall s = W0 is a quarter circle of
 * radius CROWN (about half the width of a gyrus, so a gyrus is a sausage and not a slab), which is an exact
 * distance; the floor of the sulcus is a smooth minimum with d + floor. It only ever carves (d ≤ d' ≤ d + amp:
 * the bound the culling of disp nodes relies on), so the hull stays the hull. Beyond NEAR_OUT / below NEAR_IN
 * of the surface the map is not read.
 *
 * 'folia' carves the cerebellum: planes fanning out from an axis inside each half of it cut fine rounded leaves
 * in three sizes; a few deeper fissures divide it into lobules.
 *
 * Both take the cell size of the mesh they are sampled for (0: full detail; meshing/coarseFolds.ts): a groove
 * narrower than about two cells turned into sawteeth and rows of beads, so its floor rises to where it is wide
 * enough, and leaves finer than a few cells fade out.
 */
import { GYRI_FACES, GYRI_MAP, GYRI_STEP, GYRI_APEX } from './gyriMap';
import { vnoise } from './prims';

/** Border texels around every face (support of the interpolation). */
export const GYRI_BORDER = 2;
const W0 = 0.00045, CROWN = 0.0042;
/** Depth of the sulci at full detail; roundness of their floors; half width of a sulcus at its floor, in cells. */
const FLOOR = 0.0052, FLOOR_K = 0.0016, FLOOR_CELLS = 1.0;
/** GYRI_SOFT as it comes out of the interpolation (it lifts the bottom of the narrow valleys). */
const SOFT = 0.00085;
/** The band around the smooth surface in which the carving is computed; it fades out over FADE_* at both ends. */
const NEAR_OUT = 0.0050, NEAR_IN = -0.0095, FADE_IN = 0.0030, FADE_OUT = 0.0025;

/** Plane of the medial wall (brain.ts GAP); width of the blend at its rounded edges. */
const MEDIAL = 0.0016, MEDIAL_K = 0.0015;

let MAP: Uint8Array | null = null;
const OFF: number[] = [];
let SIDE = 0;
function load(): Uint8Array {
  const b = atob(GYRI_MAP), m = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) m[i] = b.charCodeAt(i);
  let o = 0;
  for (const n of GYRI_FACES) { OFF.push(o); o += n * n; }
  SIDE = o;
  // undo the horizontal differencing (it only helps the transport compression)
  for (let s = 0, k = 0; s < 2; s++) for (const n of GYRI_FACES) for (let y = 0; y < n; y++) { k++; for (let x = 1; x < n; x++, k++) m[k] = (m[k] + m[k - 1]) & 255; }
  return m;
}

/** Distance (m) from the point to the axis of the nearest sulcus along the cortex; side 0: left, 1: right. */
export function sulcusDistance(side: number, x: number, y: number, z: number): number {
  const m = MAP ?? (MAP = load());
  const dx = (side ? -x : x) - GYRI_APEX[0], dy = y - GYRI_APEX[1], dz = z - GYRI_APEX[2];
  const ax = Math.abs(dx), ay = Math.abs(dy), az = Math.abs(dz);
  let f: number, u: number, v: number;
  if (ax >= ay && ax >= az) { f = dx >= 0 ? 0 : 1; const i = 1 / (ax || 1); u = dy * i; v = dz * i; }
  else if (ay >= az) { f = dy >= 0 ? 2 : 3; const i = 1 / ay; u = dx * i; v = dz * i; }
  else { f = dz >= 0 ? 4 : 5; const i = 1 / az; u = dx * i; v = dy * i; }
  const n = GYRI_FACES[f], h = (n - 1) / 2 - GYRI_BORDER, c = (n - 1) / 2;
  const tu = c + u * h, tv = c + v * h;
  const iu = Math.round(tu), iv = Math.round(tv), fu = tu - iu, fv = tv - iv;
  // quadratic B-spline
  const u0 = 0.5 * (0.5 - fu) * (0.5 - fu), u1 = 0.75 - fu * fu, u2 = 0.5 * (0.5 + fu) * (0.5 + fu);
  const v0 = 0.5 * (0.5 - fv) * (0.5 - fv), v1 = 0.75 - fv * fv, v2 = 0.5 * (0.5 + fv) * (0.5 + fv);
  const o = side * SIDE + OFF[f] + iv * n + iu, a = o - n, b = o + n;
  const q = GYRI_STEP * (
    v0 * (u0 * m[a - 1] + u1 * m[a] + u2 * m[a + 1])
    + v1 * (u0 * m[o - 1] + u1 * m[o] + u2 * m[o + 1])
    + v2 * (u0 * m[b - 1] + u1 * m[b] + u2 * m[b + 1]));
  const s2 = q * q - SOFT * SOFT;
  return s2 > 0 ? Math.sqrt(s2) : 0;
}

/** Depth of the floor of a sulcus in a mesh of the given cell size: where the sulcus is FLOOR_CELLS cells wide on either side. */
function floorAt(cell: number): number {
  const w = CROWN + W0 - FLOOR_CELLS * cell;
  return w >= CROWN ? FLOOR : w <= 0 ? 0 : Math.min(FLOOR, CROWN - Math.sqrt(CROWN * CROWN - w * w));
}
let CELL = 0, FLOOR_C = FLOOR;

/** Depth (m, 0 … amp) the folding carves at a point whose distance to the smooth hemisphere is d. */
export function gyriCarve(side: number, x: number, y: number, z: number, d: number, amp: number, cell: number): number {
  if (d > NEAR_OUT || d < NEAR_IN) return 0;
  // the medial wall lies askew to the directions from the apex: under it the map is read at the foot point on
  // the wall (where the wall is the nearest surface), or the sulci would lean and close to slanting slits
  const m = (side ? -x : x) - MEDIAL, e = m + d;
  if (e < MEDIAL_K) { let t = e <= 0 ? 1 : 1 - e / MEDIAL_K; t *= t * (3 - 2 * t); x -= (side ? -m : m) * t; }
  const px = CROWN + W0 - sulcusDistance(side, x, y, z);
  if (px <= 0) return 0;
  if (cell !== CELL) { CELL = cell; FLOOR_C = floorAt(cell); }
  const py = d + CROWN;
  let c = (py > 0 ? Math.sqrt(px * px + py * py) : px) - CROWN - d;
  // the floor
  const k = Math.min(FLOOR_K, FLOOR_C), h = 0.5 + (0.5 * (c - FLOOR_C)) / (k + 1e-9);
  if (h > 0) c = h >= 1 ? FLOOR_C : c + (FLOOR_C - c) * h - k * h * (1 - h);
  if (c > amp) c = amp;
  if (d < NEAR_IN + FADE_IN) c *= (d - NEAR_IN) / FADE_IN;
  else if (d > NEAR_OUT - FADE_OUT) c *= (NEAR_OUT - d) / FADE_OUT;
  return c > 0 ? c : 0;
}

// ───────────────────────── cerebellum ─────────────────────────
/**
 * Fans of the folia. In a hemisphere the leaves are planes through an axis that leaves the vermis outwards and
 * FORWARDS (TILT), so they sweep round the back and the side of the hemisphere and converge in front, at the
 * middle peduncle; the vermis has a fan of its own about the transverse axis. FAN_R* even out the width of the leaves.
 */
const FAN_Y = 1.6280, FAN_Z = -0.0350, FAN_RY = 0.0235, FAN_RZ = 0.0290, TILT = 0.62;
const TILT_S = Math.sin(TILT), TILT_C = Math.cos(TILT);
/** Half width of the vermis; the leaves fade over VERMIS_FADE into the groove beside it. */
export const VERMIS = 0.0064;
const VERMIS_FADE = 0.0011;
/** Leaves per radian; every second groove is deeper, and every leaf is split by a fine groove: depths and widths of the three. */
const FOLIA = 10.5, LEAF_A = 0.00095, LEAF_B = 0.00080, LEAF_C = 0.00034;
/** Leaves are drawn in full from LEAF_FULL cells per leaf, not at all below LEAF_NONE. */
const LEAF_FULL = 4.4, LEAF_NONE = 2.9;
/** Half width of a fissure. */
const FISSURE_W = 0.0023;
/** Fissures between the lobules: angle (0 = back, + = up), depth. The horizontal fissure and the primary fissure are the deepest. */
const FISSURES: [number, number][] = [
  [-1.80, 0.0016], [-1.36, 0.0022], [-0.92, 0.0018], [-0.50, 0.0021], [-0.14, 0.0034], [0.36, 0.0017], [0.74, 0.0020], [1.14, 0.0030], [1.62, 0.0018],
];
/** Where pairs of leaves end (dislocations of the pattern): angle, distance from the midline (m), sense; left and right side. */
const ENDS: [number, number, number][][] = [
  [[0.62, 0.021, 1], [0.16, 0.030, -1], [-0.33, 0.017, 1], [-0.72, 0.028, -1], [1.42, 0.015, -1]],
  [[0.52, 0.028, -1], [0.20, 0.017, 1], [-0.27, 0.029, -1], [-0.78, 0.019, 1], [1.38, 0.022, 1]],
];
/** The leaves flatten out within this distance of an end. */
const LEAF_END = 0.0022;
/** Leaves are full at every cell size up to this one, and the sulci too (floorAt). */
export const FOLDS_FULL = 0.00028;

const leaf = (width: number, cell: number): number => {
  if (cell <= 0) return width < 0.0008 ? 0 : 1;
  const t = (width / cell - LEAF_NONE) / (LEAF_FULL - LEAF_NONE);
  return t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t);
};

/** Profile of a groove between two leaves, 1 on its axis (integer n) and 0 on the crest; q rounds its floor. */
function groove(n: number, q: number): number {
  const c = Math.sin(Math.PI * n), o = Math.sqrt(1 + q * q);
  return (o - Math.sqrt(c * c + q * q)) / (o - q);
}

/** Depth (m, 0 … amp) of the cerebellar folia at a point at distance d from the smooth cerebellum. */
export function foliaCarve(x: number, y: number, z: number, d: number, amp: number, cell: number): number {
  if (d > 0.004 || d < -0.007) return 0;
  const X = Math.abs(x), v = X < VERMIS;
  const a = (y - FAN_Y) / FAN_RY, b = (v ? FAN_Z - z : TILT_S * (X - VERMIS) + TILT_C * (FAN_Z - z) + (1 - TILT_C) * 0.036) / FAN_RZ;
  const r = Math.sqrt(a * a + b * b), wide = r * 0.026; // metres per radian on the surface
  // gentle waves of the leaves, larger ones shared by a lobule
  const ang = Math.atan2(a, b) + 0.022 * vnoise(x * 120, y * 70, z * 70, 11) + 0.055 * vnoise(x * 45, y * 25, z * 25, 5) + (v ? 0.07 : 0);
  // (shallow where the cells are as wide as the fissure)
  let e = 0;
  const deep = 0.35 + 0.65 * leaf(2 * FISSURE_W, cell);
  for (const [t, dep] of FISSURES) {
    const s = Math.abs(ang - t) * wide / FISSURE_W;
    if (s < 1) e = Math.max(e, deep * dep * (1 - s) * (1 - s));
  }
  // away from the paravermian groove
  let w = Math.abs(X - VERMIS) / VERMIS_FADE;
  w = w >= 1 ? 1 : w * w * (3 - 2 * w);
  let n = FOLIA * (v ? 0.86 : 1) * ang;
  const width = wide / FOLIA, kA = LEAF_A * leaf(2 * width, cell), kB = LEAF_B * leaf(width, cell), kC = LEAF_C * leaf(0.5 * width, cell);
  if (kA > 0 && w > 0) {
    if (!v) for (const [t, u, k] of ENDS[x > 0 ? 0 : 1]) {
      const p = (ang - t) * 0.026, q = X - u, g = (p * p + q * q) / (LEAF_END * LEAF_END);
      n += (k / Math.PI) * Math.atan2(p, q);
      if (g < 1) w *= g * (2 - g);
    }
    const qA = 0.8 * cell / width, qB = 2 * qA;
    const f = kA * groove(0.5 * n, qA) + kB * groove(n, qB) + (kC > 0 ? kC * groove(2 * n, 2 * qB) : 0);
    e += f * w;
  }
  if (d > 0.001) e *= (0.004 - d) / 0.003;
  else if (d < -0.005) e *= (d + 0.007) / 0.002;
  return e > amp ? amp : e;
}
