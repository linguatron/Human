/**
 * Bake the scanned body hull (a closed triangle mesh with its openings rolled in as blind tubes: eye fissures,
 * nostrils, ear canals, the parted lips) into a sampled SDF grid asset (src/sdf/grid.ts) with tools/grid/bake.ts.
 *
 *   npx tsx tools/grid/bakeScan.ts --hull …/hull_mesh/hull.npz --restmap …/restmap.bin --out …/scan_hull.bin
 *
 * Field: the exact signed distance to the triangles (tools/grid/meshSdf.ts: AABB tree, ray-parity sign — the hull
 * intersects itself at the inner eye corners, where a pseudonormal sign flips; the opening tubes are air by construction), prefetched on worker threads (tools/grid/scanField.ts) in bake.ts's
 * own sampling order and served to it; whatever the prefetch did not predict is computed on the spot.
 * Grid space = S (the scan's space, atlas metres: x left, y up, z forward); the leaf is placed at identity.
 *
 * Levels (S-space boxes below; the scan is fixed, so the boxes are constants of this asset). The bands and regions
 * bound where a level may go; the adaptive refinement (scanAdaptive(), bake.ts AdaptiveOptions) keeps only the
 * bricks where the coarser levels miss the tolerances (0.3 mm on the face and at the openings, 0.7 mm elsewhere,
 * 0.7 mm down to 4.5 mm inside for the skin shell), so most of each band stays at the coarser level:
 *   0  h0 = 8 mm, dense, quantum h/64;
 *   1  2.67 mm (×3), band 4.5 mm, everywhere;
 *   2  1.33 mm (×2), band 4.5 mm, everywhere;
 *   3  0.67 mm (×2), band 2.5 mm: head, hands, feet, armpits, groin, the briefs' waistband and leg hems;
 *   4  0.33 mm (×2), band 1.2 mm: face, ears, the openings (eye fissures, nostrils, lips, ear canal entries).
 * Levels 1–4 store their samples with a quantum of h/16 (grid.ts format 2: hierarchical residuals, rounded down).
 *
 * Labels: tools/grid/scanLabels.ts (atlas regions through the rest map M: S → P, the scan's classes and openings),
 * per sample from its closest face.
 *
 * Options:
 *   --hull FILE       hull.npz (V, F, face_class, face_opening, face_part)
 *   --restmap FILE    fitted rest map asset (HRM1) for the atlas region labels (omitted: classes / openings only)
 *   --out FILE        asset (gzipped unless --raw; default out/grid/scan_hull.bin)
 *   --id ID           grid id (default scan-hull)
 *   --workers N       worker threads (default: CPUs − 1)
 *   --preset P        full (default) | quick (levels 0–2 only, for trials)
 *   --report FILE     JSON report (default: <out>.json)
 *   --checks N        surface validation points per category (default 4000)
 *   --bake-checks N   bake.ts validation points per level (default 40000): its declared slack and per-level tol are
 *                     sampled maxima (× 1.5), so few points understate them (4000 gave a slack 6× too small)
 *   --adaptive false  keep every brick of the bands (default: adaptive, scanAdaptive(); the declared tol is then
 *                     measured within 1 mm of the surface)
 *   --version V       asset version (default 2: compact; 1: the plain arrays)
 *   --fillet-restmap FILE  round the creases where the warped atlas airway leaves the hull at the nostrils
 *                     (tools/grid/scanRound.ts), with the run-time rest map FILE (public/skin/restmap.bin)
 *   --fillet-k K      smooth-max radius of those fillets (m, default 0.002: a fillet radius ≈ 1.2 mm)
 *   --fillet-radius R / --fillet-depth D  balls around the nares (m, default 0.010) / carve depth below the
 *                     hull surface (m, default 0.0025)
 *   --fillet-blur R / --fillet-band B  blur radius of the hull distance within the fillets (m, default 0.0008;
 *                     0: none) and the blend band it fades over (m, default 0.004)
 */
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { cpus } from 'node:os';
import { pathToFileURL } from 'node:url';
import { inflateRawSync, gzipSync } from 'node:zlib';
import type { Box, V3 } from '../../src/sdf/types';
import { gridValueLocal, gridLabelLocal, gridProbe, type GridData } from '../../src/sdf/grid';
import { bakeSteps, type AdaptiveOptions, type BakeLevel, type BakeResult } from './bake';
import { MeshSdf, parseNpz } from './meshSdf';
import { ScanField } from './scanField';
import { scanFaceLabels, type FaceLabels, type ScanFaceInfo } from './scanLabels';
import { SUB } from './scanFieldShared';
import { NostrilFillet, nostrilCentres } from './scanRound';

// ── S-space regions of the approved scan (metres) ──
const mirror = (b: Box): Box => [-b[3], b[1], b[2], -b[0], b[4], b[5]];
const both = (b: Box): Box[] => [b, mirror(b)];
export const SCAN_REGIONS = {
  head: [[-0.115, 1.44, -0.135, 0.115, 1.76, 0.17]] as Box[],
  hands: both([0.195, 0.645, -0.075, 0.335, 0.905, 0.12]),
  feet: both([0.055, -0.005, -0.12, 0.245, 0.13, 0.175]),
  armpits: both([0.13, 1.20, -0.08, 0.21, 1.36, 0.06]),
  groin: [[-0.11, 0.72, -0.07, 0.11, 0.92, 0.10]] as Box[],
  // the briefs' waistband and leg hems (sharp scanned edges)
  briefsHems: [[-0.20, 0.935, -0.145, 0.20, 1.025, 0.155], [-0.20, 0.665, -0.14, 0.20, 0.745, 0.15]] as Box[],
  face: [[-0.072, 1.515, 0.052, 0.072, 1.678, 0.166]] as Box[],
  ears: both([0.044, 1.535, -0.045, 0.102, 1.665, 0.048]),
  fingers: both([0.232, 0.652, -0.045, 0.335, 0.80, 0.112]),
  toes: both([0.105, -0.005, 0.055, 0.228, 0.058, 0.168]),
  // the openings (eye fissures and their collars, nostril vestibules, the parted lips, ear canal entries)
  openings: [
    [0.014, 1.602, 0.085, 0.046, 1.628, 0.106], [-0.050, 1.602, 0.085, -0.018, 1.628, 0.106],
    [-0.020, 1.562, 0.112, 0.020, 1.588, 0.138],
    [-0.032, 1.533, 0.098, 0.032, 1.558, 0.130],
    [0.052, 1.584, -0.004, 0.073, 1.604, 0.017], [-0.076, 1.584, -0.001, -0.055, 1.604, 0.020],
  ] as Box[],
};

export function scanLevels(preset: 'full' | 'quick' = 'full'): BakeLevel[] {
  const R = SCAN_REGIONS;
  // (adaptive: the bands and regions bound where a level may go; bakeSteps keeps the bricks it needs)
  const lv: BakeLevel[] = [
    { ratio: 3, band: 0.0045, quantum: 0.008 / 3 / 16 },
    { ratio: 2, band: 0.0045, quantum: 0.008 / 6 / 16 },
  ];
  if (preset === 'full') {
    lv.push({ ratio: 2, band: 0.0025, quantum: 0.008 / 12 / 16, regions: [...R.head, ...R.hands, ...R.feet, ...R.armpits, ...R.groin, ...R.briefsHems] });
    lv.push({ ratio: 2, band: 0.0012, quantum: 0.008 / 24 / 16, regions: [...R.face, ...R.ears, ...R.openings] });
  }
  return lv;
}

/** Allowed zero-set error (m): 0.3 mm on the face and at the openings, 0.7 mm elsewhere. */
export const SCAN_TOL = { face: 0.0003, rest: 0.0007, inner: 0.0007, innerDepth: 0.0045 };
export function scanTolerance(x: number, y: number, z: number): number {
  return inBoxes(SCAN_REGIONS.face, x, y, z) || inBoxes(SCAN_REGIONS.openings, x, y, z) ? SCAN_TOL.face : SCAN_TOL.rest;
}

/** The adaptive refinement of the scan bake: the tolerances above, and the skin shell's inner surface (registry SKIN_T 4 mm). */
export function scanAdaptive(): AdaptiveOptions {
  return { tolerance: scanTolerance, near: 0.001, inner: SCAN_TOL.innerDepth, innerTolerance: SCAN_TOL.inner, fadeLip: 1, margin: 0.8 };
}

export interface ScanHull {
  V: Float64Array;
  F: Int32Array;
  info: ScanFaceInfo;
  openingNames: string[];
}

/** Read hull.npz (skin_assets/hull_mesh). */
export function loadScanHull(path: string): ScanHull {
  const z = parseNpz(new Uint8Array(readFileSync(path)), (b) => new Uint8Array(inflateRawSync(b)));
  const need = (k: string) => { if (!z[k]) throw new Error(`${path}: no ${k}`); return z[k].data; };
  return {
    V: need('V') as Float64Array, F: need('F') as Int32Array,
    info: { cls: need('face_class') as Int8Array, opening: need('face_opening') as Int8Array, part: need('face_part') as Int8Array },
    openingNames: (z.opening_names?.data as string[]) ?? [],
  };
}

export function meshBox(V: Float64Array): Box {
  const b: Box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (let i = 0; i < V.length; i += 3) for (let a = 0; a < 3; a++) { b[a] = Math.min(b[a], V[i + a]); b[a + 3] = Math.max(b[a + 3], V[i + a]); }
  return b;
}

export interface ScanBakeOptions {
  mesh: MeshSdf;
  id: string;
  levels: BakeLevel[];
  h0: number;
  /** Level 0 sample quantum (m; default h0 / 64). */
  quantum0?: number;
  /** Adaptive refinement (default: none, every brick in the bands). */
  adaptive?: AdaptiveOptions;
  /** bake.ts validation points per level (declared slack / tol; default bake.ts's 4000). */
  checks?: number;
  /** Zero-set band of the declared tolerances (m; default bake.ts's 2 cells per level). */
  tolBand?: number;
  /** Asset version (default grid.ts GRID_VERSION). */
  version?: number;
  /** Per-face labels (palette keys); omitted: no labels. */
  labels?: FaceLabels | null;
  /** Worker threads for the field (0: none, everything on this thread). */
  workers?: number;
  /** A change of the exact distance d at (x, y, z) (tools/grid/scanRound.ts), and the Lipschitz bound of the result. */
  post?: (x: number, y: number, z: number, d: number) => number;
  postL?: number;
  info?: Record<string, unknown>;
  log?: (s: string) => void;
}

/** Bake a closed mesh into a grid (bake.ts), the exact field computed on worker threads ahead of each step. */
export async function bakeScanGrid(o: ScanBakeOptions): Promise<BakeResult & { prefetch: { hits: number; misses: number; ms: number } }> {
  const log = o.log ?? (() => {});
  const mesh = o.mesh;
  const box = meshBox(mesh.V);
  const sf = new ScanField(mesh, log);
  let R = 1;
  for (const l of o.levels) R *= l.ratio;
  const hFine = o.h0 / R;
  const pad = Math.max(3 * o.h0, hFine + o.h0);
  const keys = o.labels?.keys, faceLab = o.labels?.face;
  const steps = bakeSteps({
    id: o.id,
    field: o.post ? (x, y, z) => o.post!(x, y, z, sf.value(x, y, z)) : (x, y, z) => sf.value(x, y, z),
    ...(keys && faceLab ? { label: (x: number, y: number, z: number) => keys[faceLab[sf.faceAt(x, y, z)]] || null } : {}),
    box,
    h0: o.h0,
    quantum0: o.quantum0 ?? o.h0 / 64,
    pad,
    levels: o.levels,
    adaptive: o.adaptive,
    sub: SUB,
    srcL: Math.max(1, o.postL ?? 1),
    checks: o.checks,
    tolBand: o.tolBand,
    version: o.version,
    info: o.info,
    log,
  });
  let tPre = 0;
  try {
    for (;;) {
      const r = steps.next();
      if (r.done) return { ...r.value, prefetch: { hits: sf.hits, misses: sf.misses, ms: tPre } };
      if (!o.workers || o.workers <= 0) continue;
      const t0 = performance.now();
      // (a request means the previous ones have been read: level 0 reads its lattice and sub-points together)
      if (r.value.level > 0) sf.forget(() => false);
      await sf.fetch(r.value, o.workers);
      tPre += performance.now() - t0;
    }
  } finally {
    await sf.close();
  }
}

// ── validation on the mesh surface ──

export interface CategoryStats {
  points: number;
  /** Largest |F| on the surface (the zero-set offset along the normal, m). */
  zeroMax: number;
  zeroP99: number;
  /** Largest |F − d| within 1 mm of the surface. */
  bandMax: number;
  /** Largest F − d (overestimate; ≤ slack). */
  overMax: number;
  /** Points whose grid sign disagrees with the exact sign (|d| ≥ 0.3 mm). */
  signErrors: number;
  /** Finest full-weight level seen (histogram). */
  levels: Record<string, number>;
}

export const inBoxes = (bs: Box[], x: number, y: number, z: number): boolean =>
  bs.some((b) => x >= b[0] && x <= b[3] && y >= b[1] && y <= b[4] && z >= b[2] && z <= b[5]);

/** Surface category of a face: openings, face, ears, fingers, toes, rest. */
export function faceCategory(info: ScanFaceInfo, x: number, y: number, z: number, f: number): string {
  if (info.opening[f] > 0 || inBoxes(SCAN_REGIONS.openings, x, y, z)) return 'openings';
  const R = SCAN_REGIONS;
  if (inBoxes(R.face, x, y, z)) return 'face';
  if (inBoxes(R.ears, x, y, z)) return 'ears';
  if (inBoxes(R.fingers, x, y, z)) return 'fingers';
  if (inBoxes(R.toes, x, y, z)) return 'toes';
  return 'rest';
}

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

/**
 * Per-category zero-set errors: random points on random faces of each category (|F| there: the grid's zero set
 * is that far along the normal), and points offset ±0.25…1 mm along the face normal (|F − d|).
 */
export function validateScanGrid(
  g: GridData, mesh: MeshSdf, info: ScanFaceInfo, checks = 4000, seed = 7,
  post?: (x: number, y: number, z: number, d: number) => number,
): Record<string, CategoryStats> {
  // the baked field: the exact distance, or its change by `post` (then |F − field| is measured on the mesh surface)
  const field = (x: number, y: number, z: number): number => (post ? post(x, y, z, mesh.signed(x, y, z)) : mesh.signed(x, y, z));
  const V = mesh.V, F = mesh.F, nf = mesh.nf, r = rng(seed);
  const cats: Record<string, number[]> = {};
  // collect face ids per category (all opening faces, a random subset of the rest)
  for (let f = 0; f < nf; f++) {
    const a = 3 * F[3 * f];
    const c = faceCategory(info, V[a], V[a + 1], V[a + 2], f);
    if (c === 'rest' && r() > 0.02) continue;
    (cats[c] ??= []).push(f);
  }
  const out: Record<string, CategoryStats> = {};
  const offs = [-0.001, -0.0005, -0.00025, 0.00025, 0.0005, 0.001];
  for (const [c, faces] of Object.entries(cats)) {
    const st: CategoryStats = { points: 0, zeroMax: 0, zeroP99: 0, bandMax: 0, overMax: -Infinity, signErrors: 0, levels: {} };
    const zs: number[] = [];
    for (let t = 0; t < checks; t++) {
      const f = faces[Math.floor(r() * faces.length)];
      let u = r(), v = r();
      if (u + v > 1) { u = 1 - u; v = 1 - v; }
      const a = 3 * F[3 * f], b = 3 * F[3 * f + 1], cc = 3 * F[3 * f + 2];
      const px = V[a] + u * (V[b] - V[a]) + v * (V[cc] - V[a]);
      const py = V[a + 1] + u * (V[b + 1] - V[a + 1]) + v * (V[cc + 1] - V[a + 1]);
      const pz = V[a + 2] + u * (V[b + 2] - V[a + 2]) + v * (V[cc + 2] - V[a + 2]);
      const F0 = gridValueLocal(g, px, py, pz) - (post ? field(px, py, pz) : 0);
      zs.push(Math.abs(F0));
      st.zeroMax = Math.max(st.zeroMax, Math.abs(F0));
      st.overMax = Math.max(st.overMax, F0);
      const pr = gridProbe(g, px, py, pz);
      let lv = 0;
      for (let l = pr.length - 1; l >= 1; l--) if (pr[l].present && pr[l].w >= 1) { lv = l; break; }
      st.levels[lv] = (st.levels[lv] ?? 0) + 1;
      const nx = mesh.fn[3 * f], ny = mesh.fn[3 * f + 1], nz = mesh.fn[3 * f + 2];
      for (const o of offs) {
        const x = px + o * nx, y = py + o * ny, z = pz + o * nz;
        const d = field(x, y, z), Fv = gridValueLocal(g, x, y, z);
        st.bandMax = Math.max(st.bandMax, Math.abs(Fv - d));
        st.overMax = Math.max(st.overMax, Fv - d);
        if (Math.abs(d) >= 0.0003 && Math.sign(d) !== Math.sign(Fv)) st.signErrors++;
      }
      st.points++;
    }
    zs.sort((p, q) => p - q);
    st.zeroP99 = zs[Math.floor(zs.length * 0.99)] ?? 0;
    out[c] = st;
  }
  return out;
}

export interface OpeningProbe { name: string; depthMm: number; exact: number; grid: number }

/** Points along each opening's axis, inward from its frame centre: exact distance and grid value (air > 0). */
export function probeOpenings(g: GridData, mesh: MeshSdf, openingsJson: string): OpeningProbe[] {
  const J = JSON.parse(readFileSync(openingsJson, 'utf8')) as { openings: Record<string, { kind: string; c: V3; D: V3 }> };
  const out: OpeningProbe[] = [];
  for (const [name, o] of Object.entries(J.openings)) {
    const depths = o.kind === 'nostril' ? [0, 2, 4, 6] : o.kind === 'ear' ? [0, 1.5, 3, 4.5] : o.kind === 'mouth' ? [0, 1, 2, 3] : [];
    for (const dm of depths) {
      const t = -dm / 1000;
      const x = o.c[0] + t * o.D[0], y = o.c[1] + t * o.D[1], z = o.c[2] + t * o.D[2];
      out.push({ name, depthMm: dm, exact: mesh.signed(x, y, z), grid: gridValueLocal(g, x, y, z) });
    }
  }
  return out;
}

// ── CLI ──
async function main(): Promise<void> {
  const a: Record<string, string> = {};
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    if (!argv[i].startsWith('--')) continue;
    const k = argv[i].slice(2);
    a[k] = argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[++i] : 'true';
  }
  if (!a.hull) throw new Error('--hull hull.npz is required');
  const out = a.out ?? 'out/grid/scan_hull.bin';
  const reportPath = a.report ?? out.replace(/\.bin$/, '') + '.json';
  const log = (s: string) => console.log(`[${new Date().toISOString().slice(11, 19)}] ${s}`);
  const t0 = performance.now();
  const hull = loadScanHull(a.hull);
  const mesh = new MeshSdf(hull.V, hull.F, true);
  log(`mesh: ${mesh.stats.faces} faces, ${mesh.stats.nodes} tree nodes, ${mesh.stats.open} open half-edges, ${(mesh.stats.ms / 1000).toFixed(1)} s`);
  if (mesh.stats.open) throw new Error('the hull is not closed: the sign would be undefined');

  // labels
  let labels: FaceLabels | null = null;
  if (a.labels !== 'false') {
    let atlas: ((x: number, y: number, z: number) => string | null) | null = null;
    if (a.restmap) {
      const { readRestMapFile } = await import('../restmap/node');
      const { decodeFitted, fittedApply } = await import('../../src/sdf/restMapFitted');
      const { loadModules } = await import('../lib/loadModules');
      const { buildAnatomy } = await import('../../src/anatomy/registry');
      const { evalInfo } = await import('../../src/sdf/evalScalar');
      const fd = decodeFitted(readRestMapFile(a.restmap));
      const A = buildAnatomy(await loadModules(['body', 'ear']));
      if (!A.hull) throw new Error('the atlas has no hull');
      const H = A.hull, keys = A.labels.map((l) => l?.key ?? '');
      const P = new Float64Array(3);
      atlas = (x, y, z) => { fittedApply(fd, x, y, z, P); return keys[evalInfo(H, P[0], P[1], P[2]).lid] || null; };
      log(`atlas hull built (${A.labels.length} labels)`);
    }
    labels = scanFaceLabels(mesh, hull.info, atlas, { log });
  }

  // nostril fillets (tools/grid/scanRound.ts): the warped airway of the P-space atlas, the run-time rest map
  let fillet: NostrilFillet | null = null;
  if (a['fillet-restmap']) {
    const { loadRestMapFile } = await import('../restmap/node');
    const { makeWarp } = await import('../../src/sdf/restMap');
    const { loadModules } = await import('../lib/loadModules');
    const { buildAnatomy } = await import('../../src/anatomy/registry');
    const m = loadRestMapFile('scan-fillet-map', a['fillet-restmap']);
    const A = buildAnatomy(await loadModules(), { scan: null });
    const air = A.lumenSystems.find((s) => s.id === 'airway');
    if (!air) throw new Error('the atlas has no airway lumen');
    fillet = new NostrilFillet(makeWarp(air.root, m), {
      centres: nostrilCentres(mesh.F, mesh.V, hull.info), radius: Number(a['fillet-radius'] ?? 0.010),
      k: Number(a['fillet-k'] ?? 0.002), depth: Number(a['fillet-depth'] ?? 0.0025),
      ...(Number(a['fillet-blur'] ?? 0.0008) > 0
        ? { blur: { radius: Number(a['fillet-blur'] ?? 0.0008), band: Number(a['fillet-band'] ?? 0.004), dist: (x: number, y: number, z: number) => mesh.signed(x, y, z) } }
        : {}),
    });
    log(`nostril fillets: k ${fillet.spec.k * 1e3} mm, balls ${fillet.spec.radius * 1e3} mm at ${fillet.spec.centres.map((v) => v.toFixed(4)).join(', ')}, warp L ${m.warpLip.toFixed(3)}, blur ${fillet.spec.blur ? `${fillet.spec.blur.radius * 1e3} mm over ${fillet.spec.blur.band * 1e3} mm` : 'none'}, field L ${fillet.lumenLip.toFixed(3)}`);
  }
  const post = fillet ? (x: number, y: number, z: number, d: number) => fillet!.apply(x, y, z, d) : undefined;
  const postL = fillet ? (fillet.lumenLip) : 1;

  const preset = (a.preset ?? 'full') as 'full' | 'quick';
  const levels = scanLevels(preset);
  const workers = Number(a.workers ?? Math.max(1, cpus().length - 1));
  const res = await bakeScanGrid({
    mesh, id: a.id ?? 'scan-hull', levels, h0: Number(a.h0 ?? 0.008), labels, workers, checks: Number(a['bake-checks'] ?? 40000), post, postL,
    ...(a.adaptive !== 'false' ? { adaptive: scanAdaptive(), tolBand: 0.001 } : {}),
    ...(a.version ? { version: Number(a.version) } : {}),
    info: {
      source: 'Tripo scan hull v2 (skin_assets/hull_mesh/hull.npz: closed, openings rolled in)', space: 'S',
      faces: mesh.nf, preset, restmap: a.restmap ?? null, date: new Date().toISOString(),
      ...(a.adaptive !== 'false' ? { tolerance: SCAN_TOL, tolBand: 0.001 } : {}),
      ...(fillet ? { nostrilFillet: { ...fillet.spec, blur: fillet.spec.blur ? { radius: fillet.spec.blur.radius, band: fillet.spec.blur.band } : null, restmap: a['fillet-restmap'], lumen: 'airway (P-space atlas, warped)' } } : {}),
    },
    log,
  });
  const gz = gzipSync(res.bytes, { level: 9 });
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, a.raw === 'true' ? res.bytes : gz);
  log(`${out}: ${(gz.length / 1e6).toFixed(2)} MB gzipped (${(res.bytes.length / 1e6).toFixed(2)} MB raw)`);

  // validation
  const tv = performance.now();
  const cats = validateScanGrid(res.grid, mesh, hull.info, Number(a.checks ?? 4000), 7, post);
  const probes = a.openings ? probeOpenings(res.grid, mesh, a.openings) : [];
  // labels at surface points of a few known places
  const labelAt = (x: number, y: number, z: number) => res.grid.palette[gridLabelLocal(res.grid, x, y, z)] ?? '';
  const labelSamples = {
    noseTip: labelAt(0, 1.585, 0.158), chin: labelAt(0, 1.50, 0.11), navel: labelAt(0, 1.06, 0.10),
  };
  const report = {
    out, gzBytes: gz.length, rawBytes: res.bytes.length,
    ...(fillet ? { fillet: { evaluated: fillet.evaluated, changed: fillet.changed, blurred: fillet.blurred, minDeltaMm: fillet.minDelta * 1e3 } } : {}),
    bakeSeconds: (performance.now() - t0) / 1000, prefetch: res.prefetch,
    L: res.stats.L, Lin: res.stats.Lin, Lb: res.stats.Lb, slack: res.stats.slack, overMax: res.stats.overMax, evals: res.stats.evals,
    levels: res.stats.levels, palette: res.grid.palette, labelCounts: labels?.counts ?? null,
    categories: cats, openingProbes: probes, labelSamples, validateSeconds: (performance.now() - tv) / 1000,
  };
  writeFileSync(reportPath, JSON.stringify(report, null, 1));
  log(`report ${reportPath}`);
  for (const [c, s] of Object.entries(cats)) {
    log(`  ${c.padEnd(9)} zero-set max ${(s.zeroMax * 1e3).toFixed(3)} mm (p99 ${(s.zeroP99 * 1e3).toFixed(3)}), band max ${(s.bandMax * 1e3).toFixed(3)} mm, ` +
      `over ${(s.overMax * 1e3).toFixed(4)} mm, sign errors ${s.signErrors}, levels ${JSON.stringify(s.levels)}`);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((e) => { console.error(e); process.exit(1); });
}
