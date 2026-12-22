/**
 * Autopilot: flies the observer along a validated path (PathDef → PathSpline) THROUGH the normal
 * flight model — it only supplies a world-space target velocity, a view direction and an observer
 * size cap each frame. Collision, sliding and auto-scale stay in FlightModel, so the autopilot can
 * never push the observer into a wall; membranes (glass) do not collide, so paths that cross them
 * (valves, eardrum, cornea) are flown straight through.
 *
 *   speed      ∝ observer size (sizes / s × user factor × leg factor), braking before every stop,
 *              slower in sharp bends, gentle ramp after a stop; a long stretch to the next halt (the
 *              cochlea: ≈ 40 s at ×1) flies up to ×2,5 faster, easing off toward the halt (stretchBoost;
 *              not at a user factor below ×1, never above `boostCap` sizes / s);
 *   steering   pure pursuit: the target is a point ~1 observer size ahead on the curve;
 *   size cap   autoFill × the free space at the path centre over the next few sizes (shrinks BEFORE
 *              a narrowing; the flight model's own auto-scale still applies at the observer);
 *   view       looks at a point ~3 sizes ahead, damped (τ 0.45 s) with angular-rate limits — no jerks
 *              at sharp bends, no fast spins when the path runs nearly vertical; a stop may name its own
 *              view target (leg.looks): the view turns to it while braking into the stop and holding;
 *   picture up carried along with the view (parallel transport → body.roll), so the picture never
 *              turns over when the path runs through the vertical (nasopharynx → larynx → trachea);
 *              eased back to level (world up) at ≤ 0.6 rad/s where the view is not steep;
 *   stops      the observer halts at each stop's arc length; `go()` flies on;
 *   recovery   no progress for 2.5 s → steer straight back to the curve; for 6 s → `rescue` event
 *              (the player places the observer on the curve — validated free space).
 *
 * Pure (no DOM / three.js): unit-tested against FlightModel with fake fields (tests/tours.test.ts).
 */
import type { V3 } from '../sdf/types';
import type { PathSpline } from './spline';

/** The observer as the autopilot sees it (FlightModel implements it). */
export interface PilotBody {
  readonly pos: V3;
  readonly scale: number;
  yaw: number;
  pitch: number;
  /** Roll of the picture about the view axis (rad; FlightModel.roll). */
  roll: number;
  direction(out?: V3): V3;
  /** Speed in observer sizes per second. */
  readonly relSpeed: number;
}

/** One stretch of path flown without a teleport. */
export interface PilotLeg {
  spline: PathSpline;
  /** Arc-length range flown (s0 < s1). */
  s0: number;
  s1: number;
  /** Arc lengths of the stops (ascending, within [s0, s1]); the leg end is always a halt too. */
  stops: number[];
  /**
   * View target of each stop (same order as `stops`; null: along the path). The view turns to it
   * from ~2 observer sizes before the stop and while holding there.
   */
  looks?: readonly (V3 | null | undefined)[];
  /** Speed multiplier of this leg (default 1). */
  speed?: number;
}

export interface PilotParams {
  /** Cruise speed in observer sizes per second (speed factor 1). */
  cruise: number;
  /** Fraction of the free space the observer may fill (FlightModel.params.autoFill). */
  autoFill: number;
  minScale: number;
  /** Largest observer during a tour (m). */
  maxScale: number;
  /** Pursuit distance (observer sizes). */
  pursuit: number;
  /** Look-ahead distance (observer sizes). */
  lookAhead: number;
  /** View damping time constant (s) and angular-rate limits (rad/s). */
  lookTau: number;
  maxTurnRate: number;
  maxYawRate: number;
  /** Acceleration after a stop (sizes / s²). */
  accel: number;
  /** Braking: target speed = brake × remaining distance (sizes / s per size) + arriveSpeed. */
  brake: number;
  arriveSpeed: number;
  /** Seconds without progress before steering back to the curve / before a rescue. */
  stuckRecover: number;
  stuckRescue: number;
  /** Free-space samples evaluated per frame for the size cap (each is one runtime.free()). */
  freeEvalsPerFrame: number;
  /**
   * Long stretches: from `boostT0` seconds to the next halt (at the unboosted speed) the speed rises
   * as √(t / boostT0), at most ×`boostMax` and at most `boostCap` sizes / s (the LOD keeps up with the
   * speeds the intestine is already flown at).
   */
  boostT0: number;
  boostMax: number;
  boostCap: number;
}

export const DEFAULT_PILOT: Readonly<PilotParams> = Object.freeze({
  cruise: 2.5,
  autoFill: 0.8,
  minScale: 5e-6,
  maxScale: 0.03,
  pursuit: 1.0,
  lookAhead: 3.0,
  lookTau: 0.45,
  maxTurnRate: 1.3,
  maxYawRate: 1.6,
  accel: 2.5,
  brake: 1.1,
  arriveSpeed: 0.12,
  stuckRecover: 2.5,
  stuckRescue: 6,
  freeEvalsPerFrame: 3,
  boostT0: 8,
  boostMax: 2.5,
  boostCap: 5,
});

/**
 * Speed multiplier of a long stretch: `tau` = seconds to the next halt at the unboosted speed `base`
 * (sizes / s). 1 up to boostT0 s, then √(tau / boostT0), capped by boostMax and by boostCap / base.
 */
export function stretchBoost(tau: number, base: number, p: Pick<PilotParams, 'boostT0' | 'boostMax' | 'boostCap'>): number {
  if (!(tau > p.boostT0) || !(base > 0)) return 1;
  return Math.max(1, Math.min(p.boostMax, Math.sqrt(tau / p.boostT0), p.boostCap / base));
}

/**
 * Seconds to fly a stretch that takes `tau` s at the unboosted speed `base` (route estimates): with
 * the boost b(τ) = min(B, √(τ / T0)), dτ/dt = −b — linear above B²·T0, then 2√T0 (√τ − √T0), then 1:1.
 */
export function boostedTime(tau: number, base: number, p: Pick<PilotParams, 'boostT0' | 'boostMax' | 'boostCap'>): number {
  const T0 = p.boostT0;
  const B = Math.max(1, Math.min(p.boostMax, base > 0 ? p.boostCap / base : 1));
  if (!(tau > T0) || B <= 1) return Math.max(0, tau);
  const knee = B * B * T0;
  if (tau <= knee) return T0 + 2 * Math.sqrt(T0) * (Math.sqrt(tau) - Math.sqrt(T0));
  return (tau - knee) / B + T0 + 2 * T0 * (B - 1);
}

export type PilotEvent =
  | { type: 'stop'; index: number }
  | { type: 'end' }
  | { type: 'rescue'; pos: V3; look: V3 };

/** Grid of the free-space profile along the curve (m). */
const FREE_STEP = 0.0005;
/** Where the size cap samples the free space ahead (observer sizes). */
const SIZE_PROBES = [0, 0.75, 1.5, 2.5];
const MAX_PITCH = (89 * Math.PI) / 180;
/** The picture is eased back to level only where |view · up| is below this (≈ 53° pitch)… */
const LEVEL_STEEP = 0.8;
/** …at most this fast (rad/s); faster while holding at a stop (the picture settles before the narration runs on). */
const LEVEL_RATE = 0.6;
const LEVEL_RATE_HOLD = 1.6;
/** Easing of the look-ahead share in view (s). */
const AHEAD_TAU = 0.6;

export class Autopilot {
  readonly params: PilotParams;
  /** User speed factor (×0.5 … ×4). */
  speedFactor = 1;
  /** Progress: arc length of the observer's projection on the curve (m). */
  s: number;
  /** 'fly' toward the next halt, 'hold' at a stop / paused, 'done' at the leg end. */
  phase: 'fly' | 'hold' | 'done' = 'fly';
  /** Index (into leg.stops) of the stop flown to next; stops.length = the leg end. */
  next = 0;
  /** Externally requested halt (pause, dialog open): the observer brakes and stays. */
  paused = false;
  /** Diagnostics. */
  rescues = 0;
  readonly events: PilotEvent[] = [];

  private ramp = 0;
  private best: number;
  /** Observer size when `best` last advanced: progress is measured against it, so creeping toward
   * an obstruction while shrinking (each step a fraction of an ever smaller size) counts as stuck. */
  private bestScale = 0;
  private stuckT = 0;
  /** The size cap while holding at a stop: the smallest since the arrival (Infinity in flight). */
  private holdCap = Infinity;
  private slowT = 0;
  private readonly freeCache = new Map<number, number>();
  private readonly tmpA: V3 = [0, 0, 0];
  private readonly tmpB: V3 = [0, 0, 0];
  private readonly tmpD: V3 = [0, 0, 0];
  private readonly tmpC: V3 = [0, 0, 0];
  private readonly tmpE: V3 = [0, 0, 0];
  /** The picture's «up» carried along with the view (world, ⟂ the view); null: take the body's. */
  private up: V3 | null = null;
  /** Eased share of the look-ahead distance in view (visibleAhead). */
  private aheadShare = 1;

  constructor(
    readonly leg: PilotLeg,
    /** Distance to the nearest solid at a point (positive = free), e.g. AnatomyRuntime.free. */
    private readonly free: (x: number, y: number, z: number) => number,
    params: Partial<PilotParams> = {},
  ) {
    this.params = { ...DEFAULT_PILOT, ...params };
    this.s = leg.s0;
    this.best = leg.s0;
    // stops at (or before) the start are reached right away
    while (this.next < leg.stops.length && leg.stops[this.next] < leg.s0 - 1e-9) this.next++;
  }

  /** Arc length of the next halt (stop or leg end). */
  get goal(): number {
    const st = this.leg.stops;
    return this.next < st.length ? Math.min(st[this.next], this.leg.s1) : this.leg.s1;
  }

  /** Leave the stop the observer is holding at and fly on. */
  go(): void {
    if (this.phase !== 'hold') return;
    if (this.next < this.leg.stops.length) this.next++;
    this.phase = this.next > this.leg.stops.length ? 'done' : 'fly';
    this.ramp = 0.3;
    this.stuckT = 0;
  }

  /**
   * The observer was moved to arc length s (skip to the next stop, rescue): continue from there.
   * Stops before s are skipped.
   */
  resetAt(s: number): void {
    const L = this.leg;
    this.s = Math.min(L.s1, Math.max(L.s0, s));
    this.best = this.s;
    this.bestScale = 0;
    this.up = null; // the observer was placed anew (level)
    while (this.next < L.stops.length && L.stops[this.next] < this.s - 1e-6) this.next++;
    if (this.phase === 'hold') this.phase = 'fly';
    this.stuckT = 0;
    this.ramp = 0.3;
  }

  /**
   * One frame. Fills `world` with the target velocity (observer sizes / s, world space), turns the
   * body's view, and returns the observer size cap (m) for the flight model's auto-scale.
   */
  drive(dt: number, body: PilotBody, world: V3): number {
    const P = this.params, L = this.leg, sp = L.spline;
    const scale = Math.max(body.scale, P.minScale);
    const pos = body.pos;
    // ── progress: nearest point of the curve in a window around the last one (paths that loop back
    // near themselves — cochlea, intestine loops — must not jump to another turn)
    const back = 2 * scale + 0.0005, fwd = 4 * scale + 0.001;
    const pr = sp.project(pos, Math.max(L.s0, this.s - back), Math.min(L.s1, this.s + fwd));
    this.s = pr.s;
    let cap = this.sizeCap(scale);
    // holding: the size only settles downwards. The probes ahead are measured in sizes on a 0.5 mm grid, so the
    // size and its own cap could chase each other (grow → the farthest probe steps into a narrower cell → shrink →
    // grow …): the lamp follows the size, and the still picture at the aqueduct pulsed by 4 % every 0.6 s
    if (this.phase === 'hold') cap = this.holdCap = Math.min(this.holdCap, cap);
    else this.holdCap = Infinity;

    world[0] = world[1] = world[2] = 0;
    this.look(dt, body, scale);
    if (!(dt > 0)) return cap;
    if (this.phase !== 'fly' || this.paused) { this.ramp = Math.min(this.ramp, 0.3); return cap; }

    const goal = this.goal;
    const remaining = goal - this.s;
    const gp = sp.pointAt(goal, this.tmpA);
    const gd = Math.hypot(gp[0] - pos[0], gp[1] - pos[1], gp[2] - pos[2]);
    // ── arrival
    if ((remaining < Math.max(0.05 * scale, 2e-5) && gd < 0.6 * scale) || this.arrivedSlowly(dt, remaining, gd, scale, body)) {
      this.arrive();
      return cap;
    }
    // ── stuck watch (progress = the best arc length reached, in sizes of that moment)
    if (!(this.bestScale > 0)) this.bestScale = scale;
    if (this.s > this.best + 0.05 * this.bestScale) { this.best = this.s; this.bestScale = scale; this.stuckT = 0; } else this.stuckT += dt;
    if (this.stuckT > P.stuckRescue) {
      const s = this.rescuePoint(goal);
      const p = sp.pointAt(s, [0, 0, 0]);
      const look = sp.pointAt(Math.min(L.s1, s + P.lookAhead * this.bestScale), [0, 0, 0]);
      this.events.push({ type: 'rescue', pos: p, look });
      this.rescues++;
      this.resetAt(s);
      return cap;
    }
    const recovering = this.stuckT > P.stuckRecover;

    // ── speed (sizes / s); a long stretch to the next halt flies faster (not when the user slowed down,
    // not through a sharp bend: the intestinal loops)
    const t0 = sp.tangentAt(this.s, Math.max(0.5 * scale, 2e-4), this.tmpB);
    const t1 = sp.tangentAt(Math.min(L.s1, this.s + 2 * scale), Math.max(0.5 * scale, 2e-4), this.tmpD);
    const cosA = t0[0] * t1[0] + t0[1] * t1[1] + t0[2] * t1[2];
    const base0 = P.cruise * this.speedFactor * (L.speed ?? 1);
    const base = base0 * (this.speedFactor >= 1 && cosA >= 0.87 ? stretchBoost(Math.max(remaining, 0) / scale / base0, base0, P) : 1);
    this.ramp = Math.min(base, this.ramp + P.accel * dt * Math.max(1, this.speedFactor));
    let v = Math.min(base, this.ramp, P.brake * (Math.max(remaining, 0) / scale) + P.arriveSpeed);
    // sharp bend ahead: slow down (up to ×0.5 at ≥ 90°)
    if (cosA < 0.87) v *= Math.max(0.5, 1 - 0.5 * ((0.87 - cosA) / 0.87));
    if (recovering) v = Math.min(v, 1);

    // ── steering: pure pursuit toward a point on the curve ahead (straight back to the curve
    // while recovering)
    const look = recovering ? 0.3 * scale : P.pursuit * scale;
    const sc = Math.min(goal, this.s + look);
    const c = sp.pointAt(sc, this.tmpA);
    let dx = c[0] - pos[0], dy = c[1] - pos[1], dz = c[2] - pos[2];
    let dl = Math.hypot(dx, dy, dz);
    if (dl < 1e-3 * scale) {
      // on the carrot (goal very close): head along the curve
      const t = sp.tangentAt(this.s, Math.max(0.5 * scale, 2e-4), this.tmpB);
      dx = t[0]; dy = t[1]; dz = t[2]; dl = 1;
    }
    world[0] = (dx / dl) * v;
    world[1] = (dy / dl) * v;
    world[2] = (dz / dl) * v;
    return cap;
  }

  /**
   * Where to put a stuck observer: the first point past the obstruction (≥ 1 size beyond the best
   * progress) whose free space is at least half of that at the best point — or the goal.
   */
  private rescuePoint(goal: number): number {
    const sp = this.leg.spline, t = this.tmpB;
    const ref = sp.pointAt(this.best, t);
    const need = Math.max(2e-4, 0.5 * this.free(ref[0], ref[1], ref[2]));
    const step = Math.max(0.5 * this.bestScale, 2e-4);
    let s = this.best + this.bestScale;
    for (let i = 0; i < 400 && s < goal; i++, s += step) {
      const p = sp.pointAt(s, t);
      if (this.free(p[0], p[1], p[2]) >= need) return s;
    }
    return goal;
  }

  /** Free-space evaluations made for the size cap (diagnostics / tests). */
  freeEvals = 0;

  /** autoFill × the smallest free space at the path centre over the next ~2.5 sizes. */
  private sizeCap(scale: number): number {
    const P = this.params, L = this.leg;
    let budget = P.freeEvalsPerFrame;
    let m = Infinity;
    for (const k of SIZE_PROBES) {
      // free space at the path centre, cached on a 0.5 mm grid (≤ freeEvalsPerFrame new ones per frame)
      const key = Math.round(Math.min(L.s1, this.s + k * scale) / FREE_STEP);
      let f = this.freeCache.get(key);
      if (f === undefined) {
        if (budget <= 0) continue;
        budget--;
        const p = L.spline.pointAt(key * FREE_STEP, this.tmpB);
        f = this.free(p[0], p[1], p[2]);
        this.freeEvals++;
        if (!Number.isFinite(f)) f = f > 0 ? 1 : 0;
        if (this.freeCache.size > 20000) this.freeCache.clear();
        this.freeCache.set(key, f);
      }
      m = Math.min(m, f);
    }
    const cap = Number.isFinite(m) ? P.autoFill * Math.max(m, 0) : P.maxScale;
    return Math.min(P.maxScale, Math.max(P.minScale, cap));
  }

  /** Slow, near the goal and not getting closer for a second (a wall right at the stop): arrive. */
  private arrivedSlowly(dt: number, remaining: number, gd: number, scale: number, body: PilotBody): boolean {
    if (remaining < 0.6 * scale && gd < 1.2 * scale && body.relSpeed < 0.05) this.slowT += dt; else this.slowT = 0;
    return this.slowT > 1;
  }

  private arrive(): void {
    this.slowT = 0;
    this.stuckT = 0;
    this.ramp = 0;
    if (this.next < this.leg.stops.length) {
      this.phase = 'hold';
      this.events.push({ type: 'stop', index: this.next });
    } else {
      this.phase = 'done';
      this.events.push({ type: 'end' });
    }
  }

  /**
   * How far ahead along the curve to look (≤ dist): in a tight bend (a hairpin of the small intestine)
   * the point `dist` ahead lies behind the wall, so take the farthest point whose straight line from the
   * camera stays near the curve (deviation ≤ ~the free radius, size / autoFill) — a purely geometric
   * test on the spline, no field evaluations. The chosen share of `dist` is eased (τ AHEAD_TAU): a test
   * that flips between two shares from frame to frame (the observer on the edge of the limit) must not
   * shake the view.
   */
  private visibleAhead(dt: number, pos: V3, dist: number, scale: number): number {
    // paused or holding: the observer stands still, keep the target (no dithering of a still view)
    if (this.paused || this.phase !== 'fly') return dist * this.aheadShare;
    const f = this.visibleShare(pos, dist, scale);
    this.aheadShare += (f - this.aheadShare) * (1 - Math.exp(-dt / AHEAD_TAU));
    return dist * this.aheadShare;
  }

  private visibleShare(pos: V3, dist: number, scale: number): number {
    const L = this.leg, sp = L.spline, lim = (0.7 * scale) / this.params.autoFill;
    const e = this.tmpC, q = this.tmpE;
    for (const f of [1, 0.75, 0.55, 0.4]) {
      const d = dist * f;
      const s1 = Math.min(L.s1, this.s + d);
      sp.pointAt(s1, e);
      const ex = e[0] - pos[0], ey = e[1] - pos[1], ez = e[2] - pos[2];
      const el = Math.hypot(ex, ey, ez);
      if (!(el > 1e-9)) return f;
      let worst = 0;
      for (let k = 1; k < 6; k++) {
        sp.pointAt(this.s + ((s1 - this.s) * k) / 6, q);
        const qx = q[0] - pos[0], qy = q[1] - pos[1], qz = q[2] - pos[2];
        const u = Math.max(0, Math.min(1, (qx * ex + qy * ey + qz * ez) / (el * el)));
        worst = Math.max(worst, Math.hypot(qx - ex * u, qy - ey * u, qz - ez * u));
      }
      if (worst <= lim) return f;
    }
    return 0.3;
  }

  /** The view target of the stop flown to / held at, once within ~2 sizes of it (else null). */
  private stopLook(scale: number): V3 | null {
    const L = this.leg;
    if (this.next >= L.stops.length) return null;
    const t = L.looks?.[this.next];
    if (!t) return null;
    if (this.phase === 'hold' || (this.phase === 'fly' && L.stops[this.next] - this.s < 2 * scale)) return t;
    return null;
  }

  /**
   * Turn the view toward a point ~lookAhead sizes ahead on the curve (or the stop's own view target),
   * damped and rate-limited; then carry the picture's «up» along (roll).
   */
  private look(dt: number, body: PilotBody, scale: number): void {
    if (!(dt > 0)) return;
    this.turn(dt, body, scale);
    this.rollView(dt, body);
  }

  private turn(dt: number, body: PilotBody, scale: number): void {
    const P = this.params, L = this.leg, sp = L.spline;
    const ahead = this.s + this.visibleAhead(dt, body.pos, Math.max(P.lookAhead * scale, 3e-4), scale);
    const tgt = this.tmpA;
    const own = this.stopLook(scale);
    if (own) { tgt[0] = own[0]; tgt[1] = own[1]; tgt[2] = own[2]; }
    else if (ahead <= L.s1) sp.pointAt(ahead, tgt);
    else {
      // past the end: continue straight along the end tangent
      sp.pointAt(L.s1, tgt);
      const t = sp.tangentAt(L.s1, Math.max(0.5 * scale, 2e-4), this.tmpB);
      const k = ahead - L.s1;
      tgt[0] += t[0] * k; tgt[1] += t[1] * k; tgt[2] += t[2] * k;
    }
    const p = body.pos;
    let dx = tgt[0] - p[0], dy = tgt[1] - p[1], dz = tgt[2] - p[2];
    const dl = Math.hypot(dx, dy, dz);
    if (!(dl > 1e-9)) return;
    dx /= dl; dy /= dl; dz /= dl;
    // at the pole (pitch at its limit) with the target on the other side of the vertical: a yaw /
    // pitch view cannot lean over the pole, so swing the heading over at once — the roll (rollView)
    // keeps the picture still — and lean toward the target from there
    // (only for a target the view can reach — not inside the cone around the vertical beyond MAX_PITCH, where
    // its heading is noise — and with a margin past 90°, else the heading would flip to and fro every frame)
    if (Math.abs(body.pitch) > MAX_PITCH - 0.002 && Math.abs(dy) < Math.sin(MAX_PITCH - 0.02)) {
      const ty = Math.atan2(-dx, -dz);
      let dh = ty - body.yaw;
      dh -= 2 * Math.PI * Math.round(dh / (2 * Math.PI));
      if (Math.abs(dh) > (100 * Math.PI) / 180) body.yaw = ty;
    }
    const c = body.direction(this.tmpD);
    const dot = Math.max(-1, Math.min(1, c[0] * dx + c[1] * dy + c[2] * dz));
    const ang = Math.acos(dot);
    if (ang < 1e-6) return;
    const step = Math.min(ang * (1 - Math.exp(-dt / P.lookTau)), P.maxTurnRate * dt);
    // slerp c → d by `step`
    let nx: number, ny: number, nz: number;
    const sinA = Math.sin(ang);
    if (sinA < 1e-6) {
      // opposite directions: turn through the horizontal perpendicular
      nx = -c[2]; ny = 0; nz = c[0];
      const l = Math.hypot(nx, nz) || 1;
      nx /= l; nz /= l;
      const a = step;
      nx = c[0] * Math.cos(a) + nx * Math.sin(a); ny = c[1] * Math.cos(a); nz = c[2] * Math.cos(a) + nz * Math.sin(a);
    } else {
      const a = Math.sin(ang - step) / sinA, b = Math.sin(step) / sinA;
      nx = c[0] * a + dx * b; ny = c[1] * a + dy * b; nz = c[2] * a + dz * b;
    }
    const pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, Math.asin(Math.max(-1, Math.min(1, ny / (Math.hypot(nx, ny, nz) || 1))))));
    body.pitch = pitch;
    // a direction inside the cone around the vertical (beyond MAX_PITCH) has no meaningful heading: keep the yaw
    if (Math.hypot(nx, nz) > 1e-6 && Math.abs(ny) / (Math.hypot(nx, ny, nz) || 1) < Math.sin(MAX_PITCH)) {
      const yaw = Math.atan2(-nx, -nz);
      let dYaw = yaw - body.yaw;
      dYaw -= 2 * Math.PI * Math.round(dYaw / (2 * Math.PI));
      const lim = P.maxYawRate * dt;
      body.yaw += Math.max(-lim, Math.min(lim, dYaw));
      if (body.yaw > Math.PI) body.yaw -= 2 * Math.PI; else if (body.yaw < -Math.PI) body.yaw += 2 * Math.PI;
    }
  }

  /**
   * Roll: the picture's «up» is carried along with the view (its component along the new view is
   * removed), so a yaw swing through the vertical turns the camera without turning the picture; where
   * the view is not steep it is eased back toward world up. body.roll = the angle of that «up» from the
   * level up of the current yaw / pitch.
   */
  private rollView(dt: number, body: PilotBody): void {
    const f = body.direction(this.tmpB);
    const sy = Math.sin(body.yaw), cy = Math.cos(body.yaw), sp = Math.sin(body.pitch), cp = Math.cos(body.pitch);
    // camera up and right at roll 0 (three.js Euler 'YXZ')
    const u0x = sp * sy, u0y = cp, u0z = sp * cy;
    const rx = cy, rz = -sy;
    let u = this.up;
    if (!u) {
      const cr = Math.cos(body.roll), sr = Math.sin(body.roll);
      u = this.up = [cr * u0x - sr * rx, cr * u0y, cr * u0z - sr * rz];
    }
    // transport onto the new view
    const d = u[0] * f[0] + u[1] * f[1] + u[2] * f[2];
    let ux = u[0] - d * f[0], uy = u[1] - d * f[1], uz = u[2] - d * f[2];
    let ul = Math.hypot(ux, uy, uz);
    if (!(ul > 1e-6)) { ux = u0x; uy = u0y; uz = u0z; ul = 1; }
    ux /= ul; uy /= ul; uz /= ul;
    // ease toward level where the view is not steep
    const steep = Math.abs(f[1]);
    if (steep < LEVEL_STEEP) {
      // level up = world up minus its component along the view
      let lx = -f[1] * f[0], ly = 1 - f[1] * f[1], lz = -f[1] * f[2];
      const ll = Math.hypot(lx, ly, lz);
      if (ll > 1e-6) {
        lx /= ll; ly /= ll; lz /= ll;
        // signed angle u → level about f
        const cx = uy * lz - uz * ly, cyy = uz * lx - ux * lz, cz = ux * ly - uy * lx;
        const ang = Math.atan2(cx * f[0] + cyy * f[1] + cz * f[2], ux * lx + uy * ly + uz * lz);
        const rate = this.phase === 'hold' ? LEVEL_RATE_HOLD : LEVEL_RATE * (1 - steep / LEVEL_STEEP);
        const step = Math.sign(ang) * Math.min(Math.abs(ang), rate * dt);
        if (step !== 0) {
          // rotate u about f by step: u cos + (f × u) sin
          const c = Math.cos(step), s = Math.sin(step);
          const fx = f[1] * uz - f[2] * uy, fy = f[2] * ux - f[0] * uz, fz = f[0] * uy - f[1] * ux;
          ux = ux * c + fx * s; uy = uy * c + fy * s; uz = uz * c + fz * s;
        }
      }
    }
    u[0] = ux; u[1] = uy; u[2] = uz;
    // up(roll) = cos·up0 − sin·right
    body.roll = Math.atan2(-(ux * rx + uz * rz), ux * u0x + uy * u0y + uz * u0z);
  }
}
