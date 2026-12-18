/**
 * Survey of the atlas for the quizzes: which structures the HUD can name, and from which pose.
 *
 *  - every teleport point, with its own recommended layers / x-ray: the label the HUD names on arrival
 *    (the point's own view) and — where the HUD names the structure under the crosshair (outside the
 *    body, in the body cavity) — every structure a grid of view rays within ±24° × ±17° of the point's
 *    view hits, each with a view aimed at it (same position, look = the hit point);
 *  - every anatomy path (validated free space): each cavity region it runs through long enough, with
 *    a view on the path looking along it (like a tour teleport).
 *
 * A view counts only when the HUD's own logic (AnatomyRuntime.region / beginAim, ui/aim AimSelector,
 * ui/format describeRegion) names the structure at that pose and keeps naming it when the crosshair
 * moves ±0.8° — so a «Найди» target stays under a steady crosshair and a «Что это?» question asks
 * about what really is in the middle of the screen.
 *
 * Runs as a resumable task (time slices on the main thread) or to the end (worker, tests).
 */
import type { Anatomy } from '../anatomy/registry';
import { AnatomyRuntime } from '../anatomy/runtime';
import type { LayerId, Poi } from '../anatomy/types';
import { LAYERS } from '../anatomy/types';
import { AppState, type Region } from '../app/state';
import { probeTask } from '../app/probe';
import { evalInfo } from '../sdf/evalScalar';
import type { V3 } from '../sdf/types';
import { PathSpline } from '../tours/spline';
import { AimSelector, type AimCandidate } from '../ui/aim';
import { describeRegion, distanceToBody, isFarFromBody } from '../ui/format';

/** Where a view comes from. */
export type ViewSource = { kind: 'poi'; poi: string } | { kind: 'path'; path: string };

export interface SurveyView {
  src: ViewSource;
  pos: V3;
  look: V3;
  /** Observer size on arrival (m). */
  scale: number;
  layers: Record<LayerId, boolean>;
  xray: boolean;
  /** Key of the label the HUD names at this pose. */
  key: string;
  /** HUD wording: the structure in the crosshair (true) or the place itself (false). */
  aimed: boolean;
  where: Region['where'];
  /** Layer of the surface in the crosshair (aimed views). */
  layer?: LayerId;
  /** Angle between this view and the teleport point's own view (rad; 0 for the point's view). */
  angle: number;
  /** Distance to the structure in the crosshair (m; aimed views). */
  dist?: number;
}

export interface SurveyResult {
  views: SurveyView[];
  /** Labels of the outer body shape: regions of the skin (they are never options of an organ). */
  skin: string[];
  /** Time spent (ms). */
  ms: number;
  /** View rays traced. */
  rays: number;
}

/**
 * Grids of view rays around a point's view direction (tangent-plane offsets, yaw × pitch): a wide one
 * (±24° × ±17°, 8° apart) and a fine central one (±8° × ±6°, 2° apart) for the organs of distant views.
 */
const steps = (n: number, d: number) => Array.from({ length: 2 * n + 1 }, (_, i) => (i - n) * d);
const GRIDS: [number[], number[]][] = [
  [steps(3, 0.14), steps(2, 0.15)],
  [steps(4, 0.035), steps(3, 0.035)],
];
/**
 * Steadiness check: the label must stay under the crosshair this far (rad, ≈ 9 px on a 768 px high
 * screen) in four directions.
 */
const JITTER = 0.014;
/** Candidate rays per label tried for steadiness. */
const TRIES = 6;
/** Sampling step along the paths (m) and the shortest run of one cavity label that becomes a view. */
const PATH_STEP = 0.003;
const PATH_MIN_RUN = 0.006;
/** Observer size limits of path views (the tours' cap), fraction of the free space it fills. */
const PATH_MAX_SCALE = 0.03;
const MIN_SCALE = 5e-6;
const AUTO_FILL = 0.8;

export interface SurveyBudget { ms: number }

/** Every layer visible: the paths are validated against all walls. */
const ALL_LAYERS = Object.fromEntries(LAYERS.map((l) => [l, true])) as Record<LayerId, boolean>;

/**
 * The survey as a resumable task. `budget.ms` > 0: yields whenever that much time was spent since
 * the last resume. The anatomy is only read (an own runtime / state — the app's are not touched).
 */
export function* surveyTask(anatomy: Anatomy, pois: readonly Poi[], budget: SurveyBudget): Generator<void, SurveyResult> {
  const t0 = performance.now();
  let ms = 0, slice = performance.now(), rays = 0;
  const state = new AppState();
  const rt = new AnatomyRuntime(anatomy, state);
  const labels = anatomy.labels;
  const keyOf = (lid: number) => (lid > 0 ? labels[lid]?.key ?? '' : '');
  const views: SurveyView[] = [];
  const spent = () => budget.ms > 0 && performance.now() - slice > budget.ms;
  const resume = () => { slice = performance.now(); };
  const setView = (layers: Record<LayerId, boolean>, xray: boolean) => {
    // the runtime caches per layers-object identity
    if (LAYERS.some((l) => state.layers[l] !== layers[l])) state.layers = { ...layers };
    state.xray = xray;
  };

  // ── teleport points
  for (const poi of pois) {
    const layers = { ...ALL_LAYERS, ...(poi.layers ?? {}) } as Record<LayerId, boolean>;
    const xray = !!poi.xray;
    setView(layers, xray);
    const pos: V3 = [poi.pos[0], poi.pos[1], poi.pos[2]];
    const d0 = unit([poi.look[0] - pos[0], poi.look[1] - pos[1], poi.look[2] - pos[2]]);
    if (!d0) continue;
    // auto-scale shrinks the observer in tight spots (FlightModel: autoFill × the free space)
    const free = rt.free(pos[0], pos[1], pos[2]);
    const scale = Math.max(MIN_SCALE, Math.min(poi.scale, Number.isFinite(free) && free > 0 ? AUTO_FILL * free : poi.scale));
    const far = isFarFromBody(distanceToBody(pos), false);
    const base = { src: { kind: 'poi', poi: poi.id } as ViewSource, pos, scale, layers, xray };

    // the point's own view: exactly the HUD probe (region, central ray, rings of rays over a gap)
    const it = probeTask(rt, { p: pos, dir: d0, scale, layers, xray }, { ms: 0 });
    let s = it.next();
    while (!s.done) s = it.next();
    const a = s.value;
    rays++;
    const region: Region = { lid: a.region.lid, label: labels[a.region.lid] ?? null, where: a.region.where, layer: a.region.layer, dist: a.region.dist };
    const name = (hit: AimCandidate | null) => {
      const aim = new AimSelector().update(region, hit, scale);
      const w = describeRegion(region, far, aim);
      return { key: w.label ? w.label.key : '', aimed: !!w.aimed };
    };
    const cand = (lid: number, layer: LayerId, t: number, opening?: boolean, ring?: boolean): AimCandidate =>
      ({ lid, label: labels[lid] ?? null, layer, t, opening, ring });
    const own = name(a.aim ? cand(a.aim.lid, a.aim.layer, a.aim.t, a.aim.opening, a.aim.ring) : null);
    const aimMode = region.where === 'outside' || region.where === 'cavity';
    // one view ray as the HUD would name it (null: nothing named / not «в прицеле»)
    const trace = function* (d: V3): Generator<void, { key: string; t: number; layer: LayerId } | null> {
      if (spent()) { ms += performance.now() - slice; yield; resume(); }
      rays++;
      const tr = rt.beginAim(pos, d, scale);
      tr.run(0);
      const h = tr.hit;
      if (!h || !(h.lid > 0)) return null;
      const n = name(cand(h.lid, h.layer, h.t, h.opening));
      return n.aimed && n.key ? { key: n.key, t: h.t, layer: h.layer } : null;
    };
    const steady = function* (d: V3, key: string): Generator<void, boolean> {
      const [u, v] = basis(d);
      for (const [a1, a2] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const j = unit([d[0] + (u[0] * a1 + v[0] * a2) * JITTER, d[1] + (u[1] * a1 + v[1] * a2) * JITTER, d[2] + (u[2] * a1 + v[2] * a2) * JITTER])!;
        const h = yield* trace(j);
        if (!h || h.key !== key) return false;
      }
      return true;
    };

    if (own.key) {
      let ok = true;
      if (own.aimed) ok = !a.aim?.ring && (yield* steady(d0, own.key));
      if (ok) {
        views.push({
          ...base, look: [poi.look[0], poi.look[1], poi.look[2]], key: own.key, aimed: own.aimed, where: region.where,
          layer: own.aimed ? a.aim?.layer : undefined, angle: 0, dist: own.aimed ? a.aim?.t : undefined,
        });
      }
    }
    if (!aimMode) continue;
    // the structures around the point's view
    const [r, u] = camBasis(d0);
    const found = new Map<string, { d: V3; t: number; layer: LayerId; angle: number }[]>();
    for (const [gy, gp] of GRIDS) for (const py of gp) for (const yw of gy) {
      if (py === 0 && yw === 0) continue;
      const d = unit([d0[0] + r[0] * yw + u[0] * py, d0[1] + r[1] * yw + u[1] * py, d0[2] + r[2] * yw + u[2] * py])!;
      const h = yield* trace(d);
      if (!h || h.key === own.key) continue;
      let list = found.get(h.key);
      if (!list) found.set(h.key, (list = []));
      list.push({ d, t: h.t, layer: h.layer, angle: Math.acos(Math.min(1, dot(d, d0))) });
    }
    for (const [key, list] of found) {
      list.sort((x, y) => x.angle - y.angle);
      for (const c of list.slice(0, TRIES)) {
        if (!(yield* steady(c.d, key))) continue;
        const look: V3 = [pos[0] + c.d[0] * c.t, pos[1] + c.d[1] * c.t, pos[2] + c.d[2] * c.t];
        views.push({ ...base, look, key, aimed: true, where: region.where, layer: c.layer, angle: c.angle, dist: c.t });
        break;
      }
    }
  }

  // ── anatomy paths: the cavities they run through
  setView(ALL_LAYERS, false);
  const lumens = anatomy.lumens;
  const info = { d: 0, tid: 0, lid: 0 };
  if (lumens) for (const path of anatomy.paths) {
    let sp: PathSpline;
    try { sp = new PathSpline(path.points); } catch { continue; }
    const L = sp.length;
    const runs: { lid: number; s0: number; s1: number }[] = [];
    let cur: { lid: number; s0: number; s1: number } | null = null;
    const p: V3 = [0, 0, 0];
    for (let s = 0; s <= L; s += PATH_STEP) {
      if (spent()) { ms += performance.now() - slice; yield; resume(); }
      sp.pointAt(s, p);
      evalInfo(lumens, p[0], p[1], p[2], info, true);
      const lid = info.d < 0 ? info.lid : 0;
      if (cur && cur.lid === lid) { cur.s1 = s; continue; }
      if (cur && cur.lid > 0) runs.push(cur);
      cur = { lid, s0: s, s1: s };
    }
    if (cur && cur.lid > 0) runs.push(cur);
    // the longest run of each label
    const best = new Map<number, { lid: number; s0: number; s1: number }>();
    for (const run of runs) {
      const b = best.get(run.lid);
      if (!b || run.s1 - run.s0 > b.s1 - b.s0) best.set(run.lid, run);
    }
    for (const run of best.values()) {
      if (run.s1 - run.s0 < PATH_MIN_RUN || !keyOf(run.lid)) continue;
      const s = (run.s0 + run.s1) / 2;
      const pos = sp.pointAt(s, [0, 0, 0]);
      const f = rt.free(pos[0], pos[1], pos[2]);
      if (!(f > 0)) continue;
      const scale = Math.min(PATH_MAX_SCALE, Math.max(MIN_SCALE, AUTO_FILL * f));
      const ahead = s + Math.max(3 * scale, 0.002);
      let look: V3;
      if (ahead <= L) look = sp.pointAt(ahead, [0, 0, 0]);
      else { const t = sp.tangentAt(L); look = [pos[0] + t[0] * 0.01, pos[1] + t[1] * 0.01, pos[2] + t[2] * 0.01]; }
      const reg = rt.region(pos[0], pos[1], pos[2]);
      rays++;
      if (reg.where !== 'lumen' || !(reg.lid > 0)) continue;
      const key = keyOf(reg.lid);
      if (!key) continue;
      views.push({
        src: { kind: 'path', path: path.id }, pos, look, scale, layers: ALL_LAYERS, xray: false,
        key, aimed: false, where: 'lumen', angle: 0,
      });
    }
  }
  const skin = new Set<string>();
  if (anatomy.hull) for (const lid of labelIds(anatomy.hull)) { const k = keyOf(lid); if (k) skin.add(k); }
  ms += performance.now() - slice;
  void t0;
  return { views, skin: [...skin], ms, rays };
}

/** Run the survey to the end (worker, tests). */
export function surveyNow(anatomy: Anatomy, pois: readonly Poi[]): SurveyResult {
  const it = surveyTask(anatomy, pois, { ms: 0 });
  for (;;) {
    const s = it.next();
    if (s.done) return s.value;
  }
}

/** Label ids used by the leaves of a compiled tree (shared subtrees visited once; grid leaves: their palette too). */
export function labelIds(root: object): Set<number> {
  const out = new Set<number>();
  const seen = new Set<object>();
  const stack: object[] = [root];
  while (stack.length) {
    const n = stack.pop()!;
    if (seen.has(n)) continue;
    seen.add(n);
    const o = n as Record<string, unknown>;
    if (typeof o.lid === 'number' && o.lid > 0) out.add(o.lid);
    // a grid leaf's point-dependent labels (sdf/grid.ts: its palette resolved to label ids)
    if (Array.isArray(o.lids)) for (const l of o.lids) if (typeof l === 'number' && l > 0) out.add(l);
    for (const k of ['ch', 'a', 'b']) {
      const c = o[k];
      if (Array.isArray(c)) { for (const x of c) if (x && typeof x === 'object') stack.push(x); }
      else if (c && typeof c === 'object') stack.push(c);
    }
  }
  return out;
}

// ───────────────────────────── vectors ─────────────────────────────

function unit(v: V3): V3 | null {
  const l = Math.hypot(v[0], v[1], v[2]);
  return l > 1e-12 ? [v[0] / l, v[1] / l, v[2] / l] : null;
}

function dot(a: V3, b: V3): number { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

function cross(a: V3, b: V3): V3 {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** Screen right / up of a view direction (world up = +Y; straight up/down: −Z as up). */
function camBasis(f: V3): [V3, V3] {
  const up: V3 = Math.abs(f[1]) > 0.98 ? [0, 0, -1] : [0, 1, 0];
  const r = unit(cross(f, up))!;
  return [r, cross(r, f)];
}

/** Two unit vectors perpendicular to d. */
function basis(d: V3): [V3, V3] {
  const [r, u] = camBasis(d);
  return [r, u];
}
