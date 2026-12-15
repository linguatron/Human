/**
 * Resolves a tour definition (src/data/tours.ts) against the built anatomy: path splines, the arc
 * length of every stop, teleport points and structure cards. Pure given a RouteContext (the app
 * passes the runtime's lumen labels; tests pass the real anatomy in Node).
 */
import type { LabelDef, PathDef, Poi } from '../anatomy/types';
import type { V3 } from '../sdf/types';
import type { TourAnchor, TourDef, TourStop } from '../data/tours';
import { PathSpline } from './spline';
import { DEFAULT_PILOT, boostedTime } from './autopilot';

export interface RouteContext {
  paths: readonly PathDef[];
  pois: readonly Poi[];
  /** Anatomy labels (index = label id; index 0 unused). */
  labels: readonly (LabelDef | null | undefined)[];
  /** Key of the cavity (lumen) label at p, or null outside every cavity. */
  lumenLabel(p: V3): string | null;
  /** Free space at p (m), optional: only for the duration estimate. */
  free?(x: number, y: number, z: number): number;
}

export interface RouteStop {
  /** Position in the whole tour (0-based). */
  n: number;
  key: string;
  label: LabelDef | null;
  title: string;
  text: string;
  /** Arc length on its path leg (0 on a view leg). */
  s: number;
  /** View target while holding at the stop (path legs, TourStop.look), else undefined: along the path. */
  look?: V3;
}

export interface PathLeg {
  kind: 'path';
  title: string;
  pathId: string;
  spline: PathSpline;
  s0: number;
  s1: number;
  speed: number;
  stops: RouteStop[];
  /** Starts where the previous leg ended: flown on without a teleport. */
  continuous: boolean;
}

export interface ViewLeg {
  kind: 'view';
  title: string;
  poi: Poi;
  stops: RouteStop[];
}

export type RouteLeg = PathLeg | ViewLeg;

export interface Route {
  def: TourDef;
  legs: RouteLeg[];
  stops: RouteStop[];
  /** Total flown length (m). */
  length: number;
}

export class TourError extends Error {}

/** Two path legs closer than this (m) are joined without a teleport. */
export const JOIN_DISTANCE = 0.006;

/**
 * Resolves tours; caches splines and the lumen labels at control points per path (the expensive
 * part: one SDF evaluation of all cavities per point).
 */
export class RouteResolver {
  private readonly splines = new Map<string, PathSpline>();
  private readonly ctrlLabels = new Map<string, (string | null)[]>();
  private readonly byKey = new Map<string, LabelDef>();
  /** Paths given by a tour itself (TourPathSegment.points), by id. */
  private readonly inline = new Map<string, PathDef>();
  /** Lumen-label evaluations so far (diagnostics). */
  evals = 0;

  constructor(readonly ctx: RouteContext) {
    for (const l of ctx.labels) if (l && l.key) this.byKey.set(l.key, l);
  }

  label(key: string): LabelDef | null {
    return this.byKey.get(key) ?? null;
  }

  spline(id: string): PathSpline {
    let sp = this.splines.get(id);
    if (sp) return sp;
    const def = this.ctx.paths.find((p) => p.id === id) ?? this.inline.get(id);
    if (!def) throw new TourError(`нет маршрута «${id}»`);
    sp = new PathSpline(def.points);
    this.splines.set(id, sp);
    return sp;
  }

  resolve(def: TourDef): Route {
    const legs: RouteLeg[] = [];
    const stops: RouteStop[] = [];
    let length = 0;
    let prevEnd: V3 | null = null;
    const mkStop = (st: TourStop, s: number): RouteStop => {
      const label = this.label(st.label);
      if (!label) throw new TourError(`нет описания структуры «${st.label}»`);
      const r: RouteStop = { n: stops.length, key: st.label, label, title: label.name, text: st.text, s };
      stops.push(r);
      return r;
    };
    for (const seg of def.segments) {
      if (seg.kind === 'view') {
        const poi = this.ctx.pois.find((p) => p.id === seg.poi);
        if (!poi) throw new TourError(`нет точки «${seg.poi}»`);
        const leg: ViewLeg = { kind: 'view', title: seg.title ?? poi.name, poi, stops: [] };
        if (seg.stop) leg.stops.push(mkStop(seg.stop, 0));
        legs.push(leg);
        prevEnd = [poi.pos[0], poi.pos[1], poi.pos[2]];
        continue;
      }
      if (seg.points && !this.inline.has(seg.path)) {
        if (this.ctx.paths.some((p) => p.id === seg.path)) throw new TourError(`маршрут «${seg.path}» уже есть в анатомии`);
        this.inline.set(seg.path, { id: seg.path, name: seg.title ?? seg.path, points: seg.points.map((q) => [q[0], q[1], q[2]] as V3) });
      }
      const pathDef = this.ctx.paths.find((p) => p.id === seg.path) ?? this.inline.get(seg.path);
      if (!pathDef) throw new TourError(`нет маршрута «${seg.path}»`);
      const sp = this.spline(seg.path);
      const s0 = this.anchor(seg.path, sp, seg.from ?? 'start', 0, sp.length, prevEnd);
      const s1 = this.anchor(seg.path, sp, seg.to ?? 'end', s0, sp.length, prevEnd);
      if (!(s1 > s0 + 1e-4)) throw new TourError(`пустой отрезок маршрута «${seg.path}»`);
      const leg: PathLeg = {
        kind: 'path', title: seg.title ?? pathDef.name, pathId: seg.path, spline: sp, s0, s1,
        speed: seg.speed && seg.speed > 0 ? seg.speed : 1, stops: [], continuous: false,
      };
      if (prevEnd && legs[legs.length - 1]?.kind === 'path') {
        const p = sp.pointAt(s0);
        leg.continuous = Math.hypot(p[0] - prevEnd[0], p[1] - prevEnd[1], p[2] - prevEnd[2]) <= JOIN_DISTANCE;
      }
      let from = s0;
      for (const st of seg.stops) {
        const s = this.anchor(seg.path, sp, st.at ?? 'end', from, s1, prevEnd, s0, s1);
        if (s < from - 1e-6) throw new TourError(`остановка «${st.label}» раньше предыдущей`);
        const rs = mkStop(st, s);
        if (st.look) rs.look = this.lookPoint(st, sp, s);
        leg.stops.push(rs);
        from = s;
      }
      legs.push(leg);
      length += s1 - s0;
      prevEnd = sp.pointAt(s1);
    }
    if (!stops.length) throw new TourError('в экскурсии нет остановок');
    return { def, legs, stops, length };
  }

  /** World point a stop looks at (TourStop.look). */
  private lookPoint(st: TourStop, sp: PathSpline, s: number): V3 {
    const l = st.look!;
    if ('poi' in l) {
      const poi = this.ctx.pois.find((p) => p.id === l.poi);
      if (!poi) throw new TourError(`нет точки «${l.poi}» для взгляда с остановки «${st.label}»`);
      return [poi.look[0], poi.look[1], poi.look[2]];
    }
    if ('ahead' in l) {
      const t = s + l.ahead;
      if (t >= 0 && t <= sp.length) return sp.pointAt(t, [0, 0, 0]);
      // beyond the path: straight on along the end tangent
      const e = t < 0 ? 0 : sp.length, k = t < 0 ? t : t - sp.length;
      const p = sp.pointAt(e, [0, 0, 0]), tg = sp.tangentAt(e);
      return [p[0] + tg[0] * k, p[1] + tg[1] * k, p[2] + tg[2] * k];
    }
    const q = l.point;
    if (!q.every(Number.isFinite)) throw new TourError(`неверная точка взгляда у остановки «${st.label}»`);
    return [q[0], q[1], q[2]];
  }

  /**
   * Arc length of an anchor on a path. `lo` is where a forward search starts (segment start or the
   * previous stop), `hi` where it ends; the result is clamped to [clampLo, clampHi].
   */
  private anchor(
    id: string, sp: PathSpline, a: TourAnchor, lo: number, hi: number, prevEnd: V3 | null,
    clampLo = 0, clampHi = sp.length,
  ): number {
    const clamp = (s: number) => Math.min(clampHi, Math.max(clampLo, s));
    if (a === 'start') return clampLo;
    if (a === 'end') return clampHi;
    if (a === 'join') {
      if (!prevEnd) return 0;
      return sp.project(prevEnd).s;
    }
    if ('frac' in a) return clamp(clampLo + (clampHi - clampLo) * Math.min(1, Math.max(0, a.frac)));
    if ('s' in a) return clamp(a.s);
    if ('index' in a) return clamp(sp.sAtPoint(a.index) + (a.offset ?? 0));
    const s = this.findLabel(id, sp, a.label, lo, hi);
    if (s === null) throw new TourError(`маршрут «${id}» не проходит через «${a.label}»`);
    return clamp(s + (a.offset ?? 0));
  }

  private lumenAt(sp: PathSpline, s: number): string | null {
    this.evals++;
    return this.ctx.lumenLabel(sp.pointAt(s));
  }

  /**
   * Where the path ENTERS the cavity labelled `key`: the start of the run of that label which
   * contains lo, or else the first one after lo (≤ hi). Two stops anchored to the same cavity thus
   * measure their offsets from the same entry point.
   */
  findLabel(id: string, sp: PathSpline, key: string, lo: number, hi: number): number | null {
    let labels = this.ctrlLabels.get(id);
    if (!labels) { labels = []; this.ctrlLabels.set(id, labels); }
    const n = sp.ctrlIndex.length;
    if (this.lumenAt(sp, lo) === key) {
      // inside the run already: walk back over the control points to its entry
      let a = 0;
      for (let i = n - 1; i >= 0; i--) {
        const s = sp.sAtPoint(i);
        if (s >= lo) continue;
        if (labels[i] === undefined) labels[i] = this.lumenAt(sp, s);
        if (labels[i] !== key) { a = s; break; }
      }
      return a === 0 && this.lumenAt(sp, 0) === key ? 0 : this.bisect(sp, key, a, lo);
    }
    // control points first (cached per path), then bisection of the boundary before the first hit
    let prevS = lo;
    for (let i = 0; i < n; i++) {
      const s = sp.sAtPoint(i);
      if (s <= lo) continue;
      if (s > hi + 1e-9) break;
      if (labels[i] === undefined) labels[i] = this.lumenAt(sp, s);
      if (labels[i] === key) return this.bisect(sp, key, prevS, s);
      prevS = s;
    }
    // the cavity may lie entirely between two control points: scan at 1 mm
    for (let s = lo; s <= hi; s += 0.001) {
      if (this.lumenAt(sp, s) === key) return this.bisect(sp, key, Math.max(lo, s - 0.001), s);
    }
    return null;
  }

  /** Smallest s in (a, b] with the label (label(a) ≠ key, label(b) = key), to ≈ 0.05 mm. */
  private bisect(sp: PathSpline, key: string, a: number, b: number): number {
    for (let i = 0; i < 24 && b - a > 5e-5; i++) {
      const m = (a + b) / 2;
      if (this.lumenAt(sp, m) === key) b = m; else a = m;
    }
    return b;
  }

  /**
   * Rough duration (s) at speed factor 1: flight at cruise × observer size (autoFill × free space,
   * sampled ≤ 120 times per leg), dwell time at each stop, 0.5 s per teleport. Needs ctx.free.
   */
  estimate(route: Route, cruise = 2.5, autoFill = 0.8, maxScale = 0.03, dwell: (text: string) => number = dwellTime): number {
    const free = this.ctx.free;
    let t = 0;
    for (const leg of route.legs) {
      for (const st of leg.stops) t += dwell(st.text);
      if (leg.kind === 'view') { t += 0.5; continue; }
      if (!leg.continuous) t += 0.5;
      const base = cruise * leg.speed;
      if (!free) { t += boostedTime((leg.s1 - leg.s0) / (base * 0.004), base, DEFAULT_PILOT); continue; }
      // stretch by stretch between the halts (a long one flies faster, see autopilot stretchBoost)
      const halts = [leg.s0, ...leg.stops.map((s) => s.s).filter((s) => s > leg.s0 && s < leg.s1), leg.s1];
      for (let h = 1; h < halts.length; h++) {
        const a = halts[h - 1], b = halts[h];
        const n = Math.max(4, Math.min(120, Math.ceil((b - a) / 0.002)));
        const ds = (b - a) / n;
        let tau = 0;
        for (let i = 0; i < n; i++) {
          const p = leg.spline.pointAt(a + (i + 0.5) * ds);
          const scale = Math.min(maxScale, Math.max(1e-4, autoFill * free(p[0], p[1], p[2])));
          tau += ds / (base * scale);
        }
        t += boostedTime(tau, base, DEFAULT_PILOT);
      }
    }
    return t;
  }
}

/** Seconds a stop caption stays (speed factor 1, without speech): reading time of the text. */
export function dwellTime(text: string): number {
  return Math.min(18, Math.max(6, 3 + text.length * 0.055));
}
