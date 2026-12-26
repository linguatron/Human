/**
 * The scan space in the app (the default scan body; `?skin=procedural` turns it off; plan: out/tripo/design/plan.md, architecture R2).
 *
 * Loads the two dev assets the scan-space anatomy needs before it is built (anatomy/registry.ts ScanSpace):
 *  - `skin/scan_hull.bin`: the scanned hull as a sampled SDF grid in S (sdf/grid.ts; self-gzipped);
 *  - `skin/restmap.bin`: the fitted rest map M: S → P (sdf/restMapFitted.ts; self-gzipped);
 * and maps the app's authored P-space data to S once: the built-in teleport points, the tours' own path
 * points and look points, and the eye / head landmarks of the cavity lighting (the physiology field gets
 * the rest map itself: App → physio/field.ts setRestMap). The anatomy's own POIs and paths are mapped by
 * buildAnatomy itself.
 *
 * Default (no flag): nothing here runs.
 */
import { loadGridUrl } from '../sdf/gridLoad';
import { loadRestMapUrl } from '../sdf/restMapLoad';
import { getRestMap } from '../sdf/restMap';
import { pointToScan, poiToScan, type ScanSpace } from '../anatomy/registry';
import type { Poi } from '../anatomy/types';
import type { TourDef } from '../data/tours';
import { placeCavityLandmarks, setScanLampOpenings, setScanOpenings } from '../render/cavity';
import { placeEyeLook } from '../render/eyeLook';
import { HEAD } from '../anatomy/landmarks';
import type { Box, V3 } from '../sdf/types';
import type { ViewSpace } from '../tours/session';
import { viewDirection, yawPitchOf, type SavedView } from '../tours/views';
import { SCAN_SMOOTH_SIZES, setCinemaRoundCorners, setCinemaSmoothSizes } from '../tours/cinema';

export const SCAN_GRID_ID = 'scan_hull';
export const SCAN_MAP_ID = 'scan';

/** Fetch and register the scanned hull grid and the rest map (slow in dev: the grid is tens of MB). */
export async function loadScanSpace(base: string, progress?: (msg: string) => void): Promise<ScanSpace> {
  const dir = `${base.endsWith('/') ? base : `${base}/`}skin/`;
  progress?.('Загрузка скана…');
  const t0 = performance.now();
  const [g] = await Promise.all([
    loadGridUrl(`${dir}scan_hull.bin`, { id: SCAN_GRID_ID }),
    loadRestMapUrl(SCAN_MAP_ID, `${dir}restmap.bin`),
  ]);
  console.info(`[scan] hull grid ${(g.buf.byteLength / 1e6).toFixed(1)} MB and rest map loaded in ${(performance.now() - t0).toFixed(0)} ms`);
  return scanSpaceOf();
}

/** The scan space of the registered assets (with the POI overrides). */
export function scanSpaceOf(): ScanSpace {
  return { grid: SCAN_GRID_ID, map: SCAN_MAP_ID, pois: SCAN_POI_OVERRIDES, tissues: SCAN_TISSUE_OVERRIDES, trims: SCAN_TRIMS };
}

/**
 * Scan-mode tissue looks (ScanSpace.tissues): the atlas eyes stand behind the scan's lid fissures, so they
 * take the scanned person's eye colour.
 *  - iris: the scan's painted irises are dark brown — source colour texture (before the retouch that
 *    painted them over), texels 2–6 mm off the eye axes in front of the globe centres: median sRGB
 *    ≈ (58, 40, 30) at 2–4.5 mm, (80, 58, 46) at 4.5–6 mm (both eyes); a mid value of the ring, the
 *    texture's light being mostly the pupil-ward shade. The atlas iris is blue-grey (#5a7a96).
 *  - sclera: the atlas white (#f3f0ea, wet 0.7) read as glowing white in the shaded fissure next to the
 *    de-lit scan skin (out/tripo/skin/v2/delight.png); a natural, slightly warm off-white with a thinner film.
 *    The iris relief at half its amplitude (the atlas fibres read as an embossed coin at the scan's scale).
 *  - skin: the body chunks drawn next to the scan skin at its openings (LodManager skinWindows: the rims of
 *    the nostrils, ears, lips, lid fissures) had the atlas skin colour (#d9a184), lighter and pinker than the
 *    scan's: a colour seam at the rims. They take the scan's own face albedo — the de-lit colour texture
 *    (skin/v2/tex/color_2048), open-skin texels (mask class 0) within 3 cm of the face centre, mean in
 *    linear RGB (0.533, 0.260, 0.176).
 */
export const SCAN_TISSUE_OVERRIDES: Readonly<Record<string, { color?: string; wet?: number; rough?: number; bump?: number }>> = {
  iris: { color: '#5a3d2b', bump: 0.3 },
  sclera: { color: '#cbbfb2', wet: 0.4 },
  // (bump: the relief of the scan skin's skin class, render/skin/skinGlsl.ts SKIN_CLASS_BUMP — the chunks at
  // the openings and the textured skin look alike across the handover)
  skin: { color: '#c18b74', bump: 0.15 },
};

/**
 * Scan mode: weights of the skin relief's furrow network and pores (TissueMaterials.setSkinRelief) for the
 * chunks and the textured skin alike. The atlas' rhomboid furrows (1, 1) read as wavy "worms" on the scan's
 * smooth, normal-mapped face at close range; faint pores stay (at 0.8 they read as scattered dents on a cheek
 * 3 cm away; the fine creases left there are the scan's own normal map).
 */
export const SCAN_SKIN_RELIEF = { furrows: 0.15, pores: 0.5 } as const;

/**
 * Hull depth (m) below which the body chunks of the openings are drawn under the opaque scan skin
 * (TissueMaterials.setBodyUnderlay): the scan's collars end open (eyes, nostrils, ear canals, mouth), and
 * without the walls beyond them the anatomy under the body layer (cartilage, bone, the orbit) showed through
 * the opening, lit grey. The outer surface and the collars' caps (hull depth ≈ 0, within the meshing's
 * vertex error) are dropped: the textured skin is that surface.
 */
export const SCAN_UNDERLAY_DEPTH = 0.0004;

/**
 * The face openings of the scan skin set (skin/v2/openings.json, S-space metres): centre c of the opening
 * and its outward axis D, and V, the unit vector across the opening pointing up / forward. Copied from the
 * asset (fit v2 of the rest map); the POI overrides below are built on them.
 */
export const SCAN_OPENINGS = {
  nostrilL: { c: [0.008205, 1.572894, 0.128326], D: [0.045067, -0.833973, 0.549962], V: [0, 0.550521, 0.834821] },
  nostrilR: { c: [-0.010331, 1.573288, 0.124832], D: [-0.019393, -0.908814, 0.416750], V: [0, 0.416828, 0.908985] },
  earL: { c: [0.062988, 1.593830, 0.006860], D: [0.913267, -0.297804, 0.277951] },
  earR: { c: [-0.065697, 1.594048, 0.009682], D: [-0.913267, -0.297804, 0.277951] },
} as const;

/**
 * The ear canals' trim balls (ScanSpace.trims): 15 mm around a point 5 mm into each canal opening, which
 * covers the scan's canal (≈ 5 mm deep) and its junction with the atlas canal.
 */
export const SCAN_TRIMS = [SCAN_OPENINGS.earL, SCAN_OPENINGS.earR].map((o) => ({
  c: [o.c[0] - o.D[0] * 0.005, o.c[1] - o.D[1] * 0.005, o.c[2] - o.D[2] * 0.005], r: 0.015,
}));

/**
 * The nostrils for the cavity lighting's opening term (render/cavity.ts setScanOpenings): the axis through
 * the centroid of the scan's collar tube 4 mm in (the left one is elongated towards the tip), taken back to
 * the rim's level; the opening's axis; a lateral radius covering the collar (widest: left 7.5, right 4.4 mm).
 */
export const SCAN_NARES = [
  { c: [0.00864, 1.57221, 0.12725], D: SCAN_OPENINGS.nostrilL.D, r: 0.008 },
  { c: [-0.00982, 1.57326, 0.12478], D: SCAN_OPENINGS.nostrilR.D, r: 0.006 },
] as const;

/**
 * The mouth for the lighting switch (render/cavity.ts setScanLampOpenings). Between the parted lips a ~25 mm
 * channel past the teeth to the oral cavity lies OUTSIDE the scan hull (insideness 0 until ~3 mm before the
 * tongue): the studio lights do not reach in, and the lamp came on only past the teeth — «Путь пищи» went
 * dark (mean ≈ 15 of 255) for ≈ 3 s between the lips and the tongue. Rim: the middle of the lips' inner edges
 * at the midline (upper lip z 0.1164–0.1196 at y 1.5478, lower 0.116–0.120 at y 1.5430); axis: the channel
 * to the oral cavity (the tour's track from the lips to the tongue); radius: as the nostrils'. Approach
 * 2.5 mm: the tour's first stop between the lips' front edges (2.7 mm out on the axis) keeps the studio light,
 * the lamp takes over as the camera leaves it. Depth 35 mm: past the oral cavity (inside the hull anyway).
 */
export const SCAN_MOUTH = { c: [-0.0002, 1.5452, 0.117], D: [0, -0.05, 1], r: 0.008, approach: -0.0025, depth: 0.035 } as const;

/** The unit vector along a + b. */
const unit = (a: readonly number[], b: readonly number[]): number[] => {
  const v = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const L = Math.hypot(v[0], v[1], v[2]);
  return v.map((x) => x / L);
};

const along = (c: readonly number[], ...t: [readonly number[], number][]): number[] => {
  const o = [c[0], c[1], c[2]];
  for (const [v, s] of t) for (let k = 0; k < 3; k++) o[k] += v[k] * s;
  return o;
};

/**
 * Scan-mode POI placements (ScanSpace.pois): POIs whose subject is the scanned face, placed against the scan's
 * own openings instead of through W. Only positions and look points; names and texts are the atlas' own.
 *  - nose_entry: W put it 6.5 mm off the skin looking at the ala (the scanned naris faces more forward than the
 *    atlas one, and the nose tip is closer to it). The scanned naris opens downward (its axis is 57° below the
 *    horizontal): level with it and 16 mm in front, the camera saw it edge-on, hidden behind the ala. Holding W
 *    flies level (FlightModel: along the view's yaw), so the camera cannot sit far below the naris — it would
 *    fly into the upper lip. Placed 1.5 mm below the rim's centre and 8 mm in front, under the nose tip,
 *    looking 2 mm into the vestibule: the opening is seen in full from slightly below, and W enters it
 *    and reaches the nasal cavity in ≈ 9 s (tests/airway.test.ts; level and 16 mm in front: ≈ 14 s).
 */
export const SCAN_POI_OVERRIDES: Readonly<Record<string, { pos: number[]; look: number[] }>> = {
  nose_entry: {
    pos: along(SCAN_OPENINGS.nostrilL.c, [[0, -1, 0], 0.0015], [[0, 0, 1], 0.008]),
    look: along(SCAN_OPENINGS.nostrilL.c, [SCAN_OPENINGS.nostrilL.D, -0.002]),
  },
  // The eye tour's first two stops (2026-12-20). Through W the camera stood 16 / 12 mm from the eye: at that
  // range the scan's lids and lashes are a blur of a few texels, and the lid margins meet the atlas globe in
  // ragged white bits (the nasal sclera seen past them).
  //  - eye_tour_outside: W's pose (pos 41.96, 1617.21, 104.42 mm; look 29.86, 1613.37, 94.36 mm) pulled back
  //    1.5× along the view line, to 24 mm: the whole lid fissure with the brow's shadow.
  //  - eye_tour_cornea: from the temple, level with the lids and nearly square to the line of sight (some 72
  //    degrees off it), 17 mm from the cornea: the dome stands in profile before the iris like a watch glass, the
  //    clear gap of the anterior chamber behind it.
  eye_tour_outside: { pos: [0.04801, 1.61913, 0.10945], look: [0.02986, 1.61337, 0.09436] },
  eye_tour_cornea: { pos: [0.04846, 1.61314, 0.10217], look: [0.03226, 1.61434, 0.09717] },
  // Through W the palm was seen edge-on, past the thumb: from behind the thigh, square to the open hand.
  body_palm: { pos: [0.217, 0.792, -0.149], look: [0.296, 0.755, 0.037] },
};

/**
 * Map the app's authored P-space data to S (call once, after loadScanSpace and before the tours resolve).
 * Mutates the tours' own path points and look points in place (the definitions are module data, read
 * when a tour is resolved); returns the built-in POIs mapped.
 */
export function mapAppToScan(space: ScanSpace, builtins: readonly Poi[], tours: readonly TourDef[]): Poi[] {
  const map = getRestMap(space.map);
  const toS = (p: readonly number[]) => pointToScan(map, p as number[]);
  for (const t of tours) {
    for (const seg of t.segments) {
      if (seg.kind === 'path') {
        if (seg.points) (seg as { points: unknown }).points = seg.points.map((p) => toS(p));
        for (const st of seg.stops) if (st.look && 'point' in st.look) st.look = { point: toS(st.look.point) };
      } else if (seg.stop?.look && 'point' in seg.stop.look) {
        seg.stop.look = { point: toS(seg.stop.look.point) };
      }
    }
  }
  placeCavityLandmarks((p) => toS(p));
  placeEyeLook((p) => toS(p));
  setScanOpenings(SCAN_NARES);
  setScanLampOpenings([SCAN_MOUTH]);
  // the video camera's tracks: legs mapped to S can meet with a sharp jog (tours/cinema.ts roundCorners)
  setCinemaRoundCorners(true);
  setCinemaSmoothSizes(SCAN_SMOOTH_SIZES);
  return builtins.map((p) => poiToScan(map, p, space));
}

/**
 * Links and bookmarks in scan mode (tours/session.ts ViewSpace): kept in P like in the default mode, so a
 * link works in both. The position goes through W (pointToScan) / M (apply); the view direction through the
 * image of a point one observer size ahead (at least 1 mm); the size is kept.
 */
export function scanViewSpace(space: ScanSpace): ViewSpace {
  const map = getRestMap(space.map);
  const conv = (v: SavedView, f: (p: V3) => V3): SavedView => {
    const d = viewDirection(v.yaw, v.pitch), L = Math.max(1e-3, v.scale);
    const p = f(v.pos), q = f([v.pos[0] + d[0] * L, v.pos[1] + d[1] * L, v.pos[2] + d[2] * L]);
    const { yaw, pitch } = yawPitchOf([q[0] - p[0], q[1] - p[1], q[2] - p[2]]);
    return { ...v, pos: p, yaw, pitch };
  };
  const toP = (x: V3): V3 => { const o: V3 = [0, 0, 0]; map.apply(x[0], x[1], x[2], o, 0); return o; };
  return {
    toApp: (v) => conv(v, (p) => pointToScan(map, p) as V3),
    toShared: (v) => conv(v, toP),
  };
}

/** An atlas box in S (a box containing its image; LodManager's face detail box FACE_BOX). */
export function scanBox(space: ScanSpace, b: readonly number[]): Box {
  return getRestMap(space.map).toS([...b] as Box);
}

/**
 * The face openings of the scan as S boxes (LodManager.skinWindows): the atlas structures seen through
 * them from outside (eyeballs, the nasal vestibules, teeth and tongue, the ear canals) stay drawn while
 * the textured skin covers the rest.
 */
export function scanWindows(space: ScanSpace): Box[] {
  const map = getRestMap(space.map);
  /** S box from lo to hi (m) around the image of atlas point p. */
  const span = (p: readonly number[], lo: readonly number[], hi: readonly number[]): Box => {
    const c = pointToScan(map, p as number[]);
    return [c[0] + lo[0], c[1] + lo[1], c[2] + lo[2], c[0] + hi[0], c[1] + hi[1], c[2] + hi[2]];
  };
  const box = (p: readonly number[], r: number): Box => span(p, [-r, -r, -r], [r, r, r]);
  const m = HEAD.mouthCenter;
  return [
    box(HEAD.eyeL, 0.022), box(HEAD.eyeR, 0.022),
    box(HEAD.nostrilL, 0.015), box(HEAD.nostrilR, 0.015),
    box(m, 0.035),
    // the oral cavity and the pharynx behind the parted lips, as far as they are seen through the mouth slit
    // from outside (the cheeks' inner walls, the fauces, the back wall of the oropharynx): without them the
    // background showed through the slit (grey-blue) until the skin gave way to the body chunks at the lips,
    // and the slit went dark in one frame
    span(m, [-0.045, -0.035, -0.090], [0.045, 0.035, 0]),
    span(m, [-0.030, -0.035, -0.135], [0.030, 0.035, -0.090]),
    box(HEAD.earCanalEntryL, 0.02), box(HEAD.earCanalEntryR, 0.02),
  ];
}
