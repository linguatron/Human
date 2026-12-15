/**
 * Pure observer flight model: Minecraft-creative movement, SDF collision with sliding, auto-scale.
 *
 * No DOM / three.js dependencies so it can be unit-tested in Node against a fake distance field.
 * FlyControls feeds it keyboard input + settings each frame and copies the result to the camera.
 *
 * Conventions (match the anatomy): metres, +Y up. Camera looks along −Z at yaw = 0 (three.js),
 * yaw rotates around +Y, pitch around the camera's local X (Euler order YXZ, no roll).
 *
 * Velocity is stored in OBSERVER SIZES per second (absolute velocity = vel × scale), so the flight
 * feels identical at 2 m and at 5 µm, and shrinking instantly slows the observer down.
 */
import type { V3 } from '../sdf/types';
import { MIN_SCALE, MAX_SCALE } from '../app/state';

/** Anything that can tell the distance to the nearest solid surface (AnatomyRuntime fits). */
export interface FreeField {
  /** Signed distance to the nearest solid (positive = free space). */
  free(x: number, y: number, z: number): number;
  /**
   * Changes whenever free() may answer differently at the same point (the physiology animation moves
   * the walls every frame): cached clearances and normals are dropped. Absent = a static field.
   */
  readonly epoch?: number;
  /**
   * Moving walls: a bound (m) of how much the clearance anywhere within r of (x,y,z) can change between
   * any two moments (0: the walls there are still). A cached clearance then survives the field's epochs
   * (lowered by it) instead of costing a query every frame — far from the beating heart, at the overview.
   * Absent: every epoch drops it.
   */
  drift?(x: number, y: number, z: number, r: number): number;
  /**
   * Motion of the drawn space at (x,y,z) since the previous update (moving walls): written to `out`;
   * false = none. An observer within a few collision radii of a wall is carried along with it, so a
   * wall faster than the push-out (a heartbeat at cell scale) can neither swallow nor squeeze it.
   */
  carry?(x: number, y: number, z: number, out: V3): boolean;
  /**
   * Where a point of the rest anatomy is drawn now (moving walls): poses (teleport points, paths) are
   * given in rest space and placed at their drawn position. Absent = identity.
   */
  toDrawn?(x: number, y: number, z: number, out: V3): void;
  /** The inverse: rest point of a drawn point (FlightModel.restPos). Absent = identity. */
  toRestPoint?(x: number, y: number, z: number, out: V3): void;
}

/** Per-frame movement intent, each axis in [-1, 1]. */
export interface MoveInput {
  /** +1 = forward (W), −1 = backward (S). Along the view yaw, horizontal plane. */
  forward: number;
  /** +1 = right (D), −1 = left (A). */
  right: number;
  /** +1 = up (Space), −1 = down (Shift). World Y. */
  up: number;
  sprint: boolean;
  /**
   * Guided motion (autopilot, src/tours): target velocity in WORLD space, observer sizes per second.
   * When set, forward/right/up/sprint are ignored; acceleration, auto-scale and collision act on it
   * exactly as on keyboard input (its length is capped at MAX_GUIDED sizes/s).
   */
  world?: V3 | null;
}

/** Cap of the guided velocity (observer sizes per second): 4 × the cruise speed. */
export const MAX_GUIDED = 16;

export const NO_INPUT: Readonly<MoveInput> = Object.freeze({ forward: 0, right: 0, up: 0, sprint: false });

export interface FlightSettings {
  collision: boolean;
  autoScale: boolean;
  /** Observer size chosen by the user (upper bound for the effective size). */
  userScale: number;
}

export interface FlightParams {
  /** Cruise speed in observer sizes per second (absolute speed = speed × scale). */
  speed: number;
  /** Sprint multiplier. */
  sprint: number;
  /** Velocity easing time constant (s) — small = snappy start/stop. */
  accelTau: number;
  /** Collision radius in observer sizes. */
  radius: number;
  /** Auto-scale fills this fraction of the distance to the nearest wall. */
  autoFill: number;
  /** Scale easing time constants (s, in log space). */
  shrinkTau: number;
  growTau: number;
  /** Softer shrinking when collision is off, so the observer can still reach and cross walls. */
  ghostShrinkTau: number;
  /**
   * Gliding: while moving toward the nearest wall without looking at it (cosine between the view
   * and the direction to the wall below `glideFacing`), auto-scale does not shrink — the observer
   * bumps into the wall and slides along it instead of zooming into it.
   */
  glideFacing: number;
  /** Max collision substep in collision radii. */
  substep: number;
  maxSubsteps: number;
  /** Upper bound on distance-field queries per update (each costs ~10–200 µs on real anatomy). */
  maxQueries: number;
  /** Collision work per update stops after this many milliseconds (the rest of the motion is dropped). */
  timeBudgetMs: number;
  minScale: number;
  maxScale: number;
}

export const DEFAULT_FLIGHT: Readonly<FlightParams> = Object.freeze({
  speed: 4,
  sprint: 2.5,
  accelTau: 0.08,
  radius: 0.3,
  autoFill: 0.8,
  shrinkTau: 0.1,
  growTau: 0.2,
  ghostShrinkTau: 0.35,
  glideFacing: 0.5,
  substep: 0.5,
  maxSubsteps: 10,
  maxQueries: 80,
  timeBudgetMs: 3,
  minScale: MIN_SCALE,
  maxScale: MAX_SCALE,
});

/** Pitch limit: ±89°. */
export const MAX_PITCH = (89 * Math.PI) / 180;

/** Collision sphere must fit with this much margin before the observer may grow. */
const FIT_MARGIN = 1.02;
/** Accept a resolved position whose clearance is at least this fraction of the radius. */
const ACCEPT = 0.9;

const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);

export class FlightModel {
  readonly params: FlightParams;
  /** Camera position (m). */
  readonly pos: V3 = [0, 0, 0];
  yaw = 0;
  pitch = 0;
  /**
   * Roll of the picture about the view axis (rad, three.js 'YXZ' z angle). Only the tour autopilot
   * sets it (it carries the picture's «up» through vertical stretches instead of spinning the yaw);
   * the controls ease it back to 0 when the user flies, a placement resets it.
   */
  roll = 0;
  /** Velocity in observer sizes per second. */
  readonly vel: V3 = [0, 0, 0];
  /** Effective observer size (m). */
  scale = 0.25;
  /**
   * The observer started inside a solid with collision on (e.g. collision was re-enabled while
   * passing through a wall): it flies freely until it is clear of all surfaces.
   */
  ghost = false;

  // ── diagnostics of the last update / place ──
  /** Distance to the nearest solid at the start of the last update (Infinity if not queried). */
  lastFree = Infinity;
  /** The collision sphere touched a surface during the last update. */
  contact = false;
  /** Distance-field queries made by the last update. */
  queries = 0;

  private readonly g: V3 = [0, 0, 0];
  /** |∇free| measured with `g` (1 for an exact distance field). */
  private gLen = 1;
  private readonly u: V3 = [0, 0, 0];
  /** Contact normals touched during the current update (max 3). */
  private readonly planes = new Float64Array(9);
  private nPlanes = 0;
  /** Clearance known at a position (end of the last sweep) — saves the next frame's first query. */
  private readonly cache = { x: NaN, y: NaN, z: NaN, f: NaN, f0: NaN };
  /**
   * The last surface normal measured (where, direction, |∇|). While the observer slides along a
   * wall it is reused nearby instead of spending 6 queries on a fresh gradient every substep.
   */
  private readonly nc = { x: NaN, y: NaN, z: NaN, gx: 0, gy: 0, gz: 0, len: 1 };
  private readonly clock: () => number;

  constructor(public field: FreeField, params: Partial<FlightParams> = {}, clock?: () => number) {
    this.params = { ...DEFAULT_FLIGHT, ...params };
    this.clock = clock ?? (typeof performance !== 'undefined' ? () => performance.now() : () => Date.now());
  }

  /** The distance field changed (e.g. a layer was hidden/shown): forget cached clearances / normals. */
  invalidate(): void { this.cache.x = NaN; this.nc.x = NaN; }
  /** field.epoch at the last update (see FreeField.epoch). */
  private epoch: number | undefined = undefined;

  private remember(f: number): void {
    const c = this.cache;
    c.x = this.pos[0]; c.y = this.pos[1]; c.z = this.pos[2]; c.f = f; c.f0 = f;
  }

  private freeHere(): number {
    const c = this.cache, p = this.pos;
    return c.x === p[0] && c.y === p[1] && c.z === p[2] ? c.f : this.query(p[0], p[1], p[2]);
  }

  /** Collision radius (m). */
  get radius(): number { return this.params.radius * this.scale; }

  /** Absolute speed (m/s). */
  get speed(): number { return Math.hypot(this.vel[0], this.vel[1], this.vel[2]) * this.scale; }

  /** Speed in observer sizes per second. */
  get relSpeed(): number { return Math.hypot(this.vel[0], this.vel[1], this.vel[2]); }

  /** Unit view direction. */
  direction(out: V3 = [0, 0, 0]): V3 {
    const cp = Math.cos(this.pitch);
    out[0] = -Math.sin(this.yaw) * cp;
    out[1] = Math.sin(this.pitch);
    out[2] = -Math.cos(this.yaw) * cp;
    return out;
  }

  /** Orient along a direction (needs not be normalised). Degenerate input keeps the current view. */
  setDirection(dx: number, dy: number, dz: number): void {
    const l = Math.hypot(dx, dy, dz);
    if (!(l > 1e-12)) return;
    dx /= l; dy /= l; dz /= l;
    this.pitch = clamp(Math.asin(clamp(dy, -1, 1)), -MAX_PITCH, MAX_PITCH);
    // Looking straight up/down: yaw is undefined, keep the current one.
    if (Math.hypot(dx, dz) > 1e-9) this.yaw = Math.atan2(-dx, -dz);
  }

  /** Mouse look: add yaw/pitch (radians). */
  look(dYaw: number, dPitch: number): void {
    if (!Number.isFinite(dYaw) || !Number.isFinite(dPitch)) return;
    let y = this.yaw + dYaw;
    // keep yaw bounded to avoid precision loss over long sessions
    if (y > Math.PI) y -= 2 * Math.PI * Math.ceil((y - Math.PI) / (2 * Math.PI));
    else if (y < -Math.PI) y += 2 * Math.PI * Math.ceil((-Math.PI - y) / (2 * Math.PI));
    this.yaw = y;
    this.pitch = clamp(this.pitch + dPitch, -MAX_PITCH, MAX_PITCH);
  }

  stop(): void { this.vel[0] = this.vel[1] = this.vel[2] = 0; }

  /**
   * Place the observer immediately (teleport / initial pose). The effective scale is set to what
   * auto-scale / the collision sphere allow at the new spot right away, so a large user scale
   * inside a narrow cavity never starts with a collision sphere bigger than the cavity.
   */
  place(pos: V3, look: V3 | null, userScale: number, s: FlightSettings): void {
    const P = this.params;
    // poses are rest-space anatomy points: placed where they are drawn now (physiology animation)
    if (this.field.toDrawn) {
      const a: V3 = [0, 0, 0], b: V3 = [0, 0, 0];
      this.field.toDrawn(pos[0], pos[1], pos[2], a);
      if (look) { this.field.toDrawn(look[0], look[1], look[2], b); look = b; }
      pos = a;
    }
    // a malformed pose must never poison the state with NaN/Infinity
    if (Number.isFinite(pos[0]) && Number.isFinite(pos[1]) && Number.isFinite(pos[2])) {
      this.pos[0] = pos[0]; this.pos[1] = pos[1]; this.pos[2] = pos[2];
    }
    if (look && Number.isFinite(look[0]) && Number.isFinite(look[1]) && Number.isFinite(look[2])) {
      this.setDirection(look[0] - this.pos[0], look[1] - this.pos[1], look[2] - this.pos[2]);
    }
    this.stop();
    this.roll = 0;
    this.queries = 0;
    this.contact = false;
    this.nc.x = NaN; // a normal measured elsewhere is meaningless here
    const f = s.collision || s.autoScale ? this.query(this.pos[0], this.pos[1], this.pos[2]) : Infinity;
    let e = clamp(Number.isFinite(userScale) && userScale > 0 ? userScale : P.minScale, P.minScale, P.maxScale);
    if (f >= 0) {
      if (s.autoScale) e = Math.min(e, Math.max(P.minScale, P.autoFill * f));
      if (s.collision) e = Math.min(e, this.fitScale(f));
    }
    this.scale = e;
    this.ghost = s.collision && f < 0;
    this.lastFree = f;
    if (Number.isFinite(f)) this.remember(f); else this.invalidate();
  }

  /**
   * Set the whole pose at once, as given (the video camera, tours/cinema.ts): a rest-space position (drawn
   * where it is now), the view as yaw / pitch / roll and the observer size, with no motion, auto-scale or
   * collision response — the camera's track is checked for free space when it is planned.
   */
  rig(pos: V3, yaw: number, pitch: number, roll: number, scale: number): void {
    if (!(Number.isFinite(pos[0]) && Number.isFinite(pos[1]) && Number.isFinite(pos[2]))) return;
    if (this.field.toDrawn) this.field.toDrawn(pos[0], pos[1], pos[2], this.pos);
    else { this.pos[0] = pos[0]; this.pos[1] = pos[1]; this.pos[2] = pos[2]; }
    if (Number.isFinite(yaw)) this.yaw = yaw;
    if (Number.isFinite(pitch)) this.pitch = pitch;
    if (Number.isFinite(roll)) this.roll = roll;
    this.scale = clamp(Number.isFinite(scale) && scale > 0 ? scale : this.scale, this.params.minScale, this.params.maxScale);
    this.stop();
    this.contact = false;
    this.ghost = false;
    this.lastFree = this.query(this.pos[0], this.pos[1], this.pos[2]);
  }

  /** Integrate one frame: input → velocity, auto-scale, collision → position. */
  update(dt: number, input: Readonly<MoveInput>, s: FlightSettings): void {
    this.queries = 0;
    this.contact = false;
    this.nPlanes = 0;
    // a moving field (physiology animation): last frame's clearance / normal are stale
    const ep = this.field.epoch;
    if (ep !== this.epoch) {
      this.epoch = ep;
      // (the clearance measured then, less how far the walls around can have moved since: still a
      // lower bound of the distance to them — kept while that is a small correction)
      const c = this.cache, F = this.field;
      const dr = c.x === c.x && c.f0 > 0 && Number.isFinite(c.f0) && F.drift ? F.drift(c.x, c.y, c.z, c.f0) : Infinity;
      if (dr === 0) { /* the walls within reach are still */ }
      else if (dr < 0.1 * c.f0) { c.f = c.f0 - dr; this.nc.x = NaN; }
      else this.invalidate();
    }
    if (!(dt > 0)) return;
    const P = this.params;
    const user = clamp(Number.isFinite(s.userScale) && s.userScale > 0 ? s.userScale : this.scale, P.minScale, P.maxScale);
    const t0 = this.clock();
    this.carryAlong(s, dt);
    const [px, py, pz] = this.pos;
    let f = s.collision || s.autoScale ? this.freeHere() : Infinity;
    this.lastFree = f;

    // ── ghost state: never trap an observer that is already inside a solid
    if (!s.collision) this.ghost = false;
    else if (f < 0) this.ghost = true;
    else if (this.ghost && f > this.radius) this.ghost = false;
    const collide = s.collision && !this.ghost;

    // ── input target velocity (observer sizes / s)
    let tx: number, ty: number, tz: number;
    const w = input.world;
    if (w) {
      // guided (autopilot): world-space velocity, finite and bounded
      tx = Number.isFinite(w[0]) ? w[0] : 0; ty = Number.isFinite(w[1]) ? w[1] : 0; tz = Number.isFinite(w[2]) ? w[2] : 0;
      const wl = Math.hypot(tx, ty, tz);
      if (wl > MAX_GUIDED) { const k = MAX_GUIDED / wl; tx *= k; ty *= k; tz *= k; }
    } else {
      const fw = clamp(input.forward, -1, 1), rt = clamp(input.right, -1, 1), up = clamp(input.up, -1, 1);
      const hl = Math.hypot(fw, rt);
      const hn = hl > 1 ? 1 / hl : 1;
      const sp = P.speed * (input.sprint ? P.sprint : 1);
      const sy = Math.sin(this.yaw), cy = Math.cos(this.yaw);
      // forward = (−sin yaw, 0, −cos yaw), right = (cos yaw, 0, −sin yaw)
      tx = (-fw * sy + rt * cy) * hn * sp;
      tz = (-fw * cy - rt * sy) * hn * sp;
      ty = up * sp;
    }

    // ── effective scale
    const prev = this.scale;
    let target = user;
    if (s.autoScale) {
      // Inside a solid there is no meaningful "space": hold the size (only honour shrink requests).
      target = f < 0 ? Math.min(user, prev) : Math.min(user, Math.max(P.minScale, P.autoFill * f));
    }
    if (s.autoScale && target < prev && f > 0) {
      // the motion: the input intent, or the coast after the keys were released
      const coast = tx === 0 && ty === 0 && tz === 0;
      const v = this.vel;
      if (coast ? this.gliding(px, py, pz, f, v[0], v[1], v[2]) : this.gliding(px, py, pz, f, tx, ty, tz)) target = prev;
    }
    let e = prev;
    if (target !== prev) {
      const tau = target < prev ? (s.collision ? P.shrinkTau : P.ghostShrinkTau) : P.growTau;
      const k = 1 - Math.exp(-dt / tau);
      e = Math.exp(Math.log(prev) + (Math.log(target) - Math.log(prev)) * k);
      if (Math.abs(e / target - 1) < 1e-4) e = target;
    }
    if (collide) {
      const fit = this.fitScale(f);
      // never grow into a wall
      if (e > prev) e = Math.max(prev, Math.min(e, fit));
      // Overlapping a surface at the start of the frame. A deep overlap (a layer was switched
      // on, collision re-enabled next to a wall, …) with auto-scale: shrink to fit, no jump.
      // Otherwise push out first and shrink only if that does not resolve it. (The slight
      // overlap a sweep may leave on bumpy walls must be pushed out, not shrunk away: shrinking
      // a few % every frame would feed back into an endless zoom into any wall the observer
      // keeps pushing against.)
      if (f < P.radius * e) {
        if (s.autoScale && f < ACCEPT * P.radius * e) e = Math.min(e, fit);
        else {
          f = this.depenetrate(P.radius * e, f, t0);
          if (f < ACCEPT * P.radius * e) e = Math.min(e, this.fitScale(f));
        }
      }
    }
    if (!Number.isFinite(e) || e <= 0) e = user;
    this.scale = e = clamp(e, P.minScale, P.maxScale);

    // ── velocity: ease toward the input target
    const ka = 1 - Math.exp(-dt / P.accelTau);
    const v = this.vel;
    v[0] += (tx - v[0]) * ka;
    v[1] += (ty - v[1]) * ka;
    v[2] += (tz - v[2]) * ka;
    // the exponential tail is invisible below 1 % of cruise speed: stop for real
    const stopV = 0.01 * P.speed;
    if (tx === 0 && ty === 0 && tz === 0 && v[0] * v[0] + v[1] * v[1] + v[2] * v[2] < stopV * stopV) this.stop();

    // ── displacement
    const dx = v[0] * e * dt, dy = v[1] * e * dt, dz = v[2] * e * dt;
    if (dx === 0 && dy === 0 && dz === 0) {
      if (Number.isFinite(f)) this.remember(f); // depenetrate() may have moved us
      return;
    }
    if (!collide) {
      this.pos[0] += dx; this.pos[1] += dy; this.pos[2] += dz;
      this.invalidate();
      return;
    }
    this.remember(this.sweep(dx, dy, dz, f, t0));
  }

  /**
   * Moving walls (FreeField.carry): the observer is carried with the drawn space by a weight that is
   * 1 up to 5 collision radii from the nearest wall (auto-scale keeps the observer at ≈ 4.2) and fades
   * to 0 at 10 — far from walls it watches them move. (Carried, it keeps its place in the tissue: no
   * endless shrinking before a wall that comes closer with every breath.)
   */
  private carryAlong(s: FlightSettings, dt: number): void {
    const F = this.field, p = this.pos, c = this.u;
    if (!s.collision || this.ghost || !F.carry || !F.carry(p[0], p[1], p[2], c)) return;
    const f = this.freeHere();
    const r = this.radius;
    // also when the tissue sweeps past faster than ≈ 20–60 observer sizes per second (a red cell in a
    // breathing abdominal aorta would see the whole vessel rush by): then the observer rides along
    const v = Math.hypot(c[0], c[1], c[2]) / (Math.max(dt, 1e-6) * this.scale);
    const tv = clamp((v - 20) / 40, 0, 1);
    const wv = tv * tv * (3 - 2 * tv);
    const t = clamp((f - 5 * r) / (5 * r), 0, 1);
    const w = Math.max(1 - t * t * (3 - 2 * t), wv);
    if (!(w > 0)) return;
    p[0] += c[0] * w; p[1] += c[1] * w; p[2] += c[2] * w;
    this.invalidate();
  }

  /** The observer's rest-space position (= pos without a moving field): what a saved pose records. */
  restPos(out: V3 = [0, 0, 0]): V3 {
    if (this.field.toRestPoint) this.field.toRestPoint(this.pos[0], this.pos[1], this.pos[2], out);
    else { out[0] = this.pos[0]; out[1] = this.pos[1]; out[2] = this.pos[2]; }
    return out;
  }

  /**
   * The observer seen in REST space (pos = restPos(); size, view and speed are the model's own), for
   * code that steers along rest-space anatomy while the physiology animation moves the walls: the
   * tour autopilot follows rest-space paths (tours/player.ts passes this body to Autopilot.drive).
   * Without a moving field it is the model itself.
   */
  readonly restBody = ((m: FlightModel) => {
    const rp: V3 = [0, 0, 0];
    return {
      get pos(): V3 { return m.restPos(rp); },
      get scale(): number { return m.scale; },
      get yaw(): number { return m.yaw; },
      set yaw(v: number) { m.yaw = v; },
      get pitch(): number { return m.pitch; },
      set pitch(v: number) { m.pitch = v; },
      get roll(): number { return m.roll; },
      set roll(v: number) { m.roll = v; },
      direction: (out?: V3): V3 => m.direction(out),
      get relSpeed(): number { return m.relSpeed; },
    };
  })(this);

  /** Largest observer whose collision sphere fits at clearance f. */
  fitScale(f: number): number {
    const P = this.params;
    if (!(f > 0)) return P.minScale;
    return clamp(f / (P.radius * FIT_MARGIN), P.minScale, P.maxScale);
  }

  // ───────────────────────────── internals ─────────────────────────────

  /**
   * Is the observer moving toward the nearest wall without looking at it (drifting into a tube
   * wall, W + Shift down a vertical tube, strafing or backing into something)? Without this,
   * auto-scale = 0.8·free turns any such motion into an endless zoom (speed ∝ size, so the wall
   * is approached asymptotically and never touched, down to 5 µm); with it the observer keeps its
   * size, bumps into the wall and slides along it. Approaching a wall while looking at it (an
   * intended close-up) still zooms in, and moving along a wall or into a narrowing tube (the
   * nearest wall is then beside the path, or ahead in view) still shrinks normally.
   * (tx,ty,tz) is the motion: the input intent, or the velocity while coasting. Costs 3 queries,
   * none while sliding along a wall (the last contact normal is reused).
   */
  private gliding(x: number, y: number, z: number, f: number, tx: number, ty: number, tz: number): boolean {
    const P = this.params;
    const tl = Math.hypot(tx, ty, tz);
    if (tl === 0 || !Number.isFinite(f) || this.queries + 3 > P.maxQueries) return false;
    let gx: number, gy: number, gz: number;
    if (this.recentNormal(x, y, z, 0.5 * this.radius)) {
      gx = this.g[0]; gy = this.g[1]; gz = this.g[2]; // sliding along a wall: free
    } else {
      const eps = Math.max(f * 0.1, 1e-9);
      gx = this.query(x + eps, y, z) - f; gy = this.query(x, y + eps, z) - f; gz = this.query(x, y, z + eps) - f;
    }
    const gl = Math.hypot(gx, gy, gz);
    if (!(gl > 0) || !Number.isFinite(gl)) return false;
    const toward = -(tx * gx + ty * gy + tz * gz) / (tl * gl); // sin of the angle into the wall
    if (toward <= 0.03) return false;
    const d = this.direction();
    const facing = -(d[0] * gx + d[1] * gy + d[2] * gz) / gl;
    return facing < P.glideFacing;
  }

  private query(x: number, y: number, z: number): number {
    this.queries++;
    const f = this.field.free(x, y, z);
    return f === f ? f : Infinity; // NaN → treat as open space
  }

  /**
   * Normalised gradient of free() by central differences (6 queries). False if degenerate.
   * Central differences (unlike a tetrahedral stencil) stay in the span of the wall normals at the
   * crease where two surfaces meet, so they never invent a sideways push along the crease.
   */
  private gradient(x: number, y: number, z: number, eps: number): boolean {
    const gx = this.query(x + eps, y, z) - this.query(x - eps, y, z);
    const gy = this.query(x, y + eps, z) - this.query(x, y - eps, z);
    const gz = this.query(x, y, z + eps) - this.query(x, y, z - eps);
    const l = Math.hypot(gx, gy, gz);
    if (!(l > 0) || !Number.isFinite(l)) return false;
    this.g[0] = gx / l; this.g[1] = gy / l; this.g[2] = gz / l;
    this.gLen = l / (2 * eps);
    const n = this.nc;
    n.x = x; n.y = y; n.z = z; n.gx = this.g[0]; n.gy = this.g[1]; n.gz = this.g[2]; n.len = this.gLen;
    return true;
  }

  /** Load the last measured normal into `g` if it was taken within maxDist of (x,y,z). */
  private recentNormal(x: number, y: number, z: number, maxDist: number): boolean {
    const n = this.nc;
    const dx = x - n.x, dy = y - n.y, dz = z - n.z;
    if (!(dx * dx + dy * dy + dz * dz <= maxDist * maxDist)) return false; // also false while unset (NaN)
    this.g[0] = n.gx; this.g[1] = n.gy; this.g[2] = n.gz; this.gLen = n.len;
    return true;
  }

  /**
   * Normal for a push-out at (x,y,z): the recent one on the first try (free), a fresh gradient
   * (6 queries) otherwise. False if none could be measured or the query budget is exhausted.
   */
  private pushNormal(x: number, y: number, z: number, r: number, first: boolean): boolean {
    if (first && this.recentNormal(x, y, z, 0.5 * r)) return this.queries + 1 <= this.params.maxQueries;
    return this.queries + 7 <= this.params.maxQueries && this.gradient(x, y, z, Math.max(r * 0.2, 1e-9));
  }

  /** Distance to push along `g` to raise the clearance by `deficit` (Newton step on |∇free|). */
  private pushLen(deficit: number): number {
    return deficit / clamp(this.gLen, 0.7, 1.5);
  }

  /**
   * Clip vector v (in place) against the contact plane with outward normal g and against the
   * planes already touched this frame (Quake-style): two conflicting planes → slide along their
   * crease, three → stop. Returns the length factor applied to v.
   */
  private clip(v: V3, g: V3): number {
    const l0 = Math.hypot(v[0], v[1], v[2]);
    if (l0 === 0) return 1;
    const vn = v[0] * g[0] + v[1] * g[1] + v[2] * g[2];
    if (vn < 0) { v[0] -= vn * g[0]; v[1] -= vn * g[1]; v[2] -= vn * g[2]; }
    const P = this.planes;
    for (let i = 0; i < this.nPlanes; i++) {
      const mx = P[i * 3], my = P[i * 3 + 1], mz = P[i * 3 + 2];
      if (mx * g[0] + my * g[1] + mz * g[2] > 0.999) continue; // same plane
      if (v[0] * mx + v[1] * my + v[2] * mz >= -1e-12 * l0) continue;
      // slide along the crease of g and m
      let cx = g[1] * mz - g[2] * my, cy = g[2] * mx - g[0] * mz, cz = g[0] * my - g[1] * mx;
      const cl = Math.hypot(cx, cy, cz);
      if (cl < 1e-6) { v[0] = v[1] = v[2] = 0; return 0; }
      cx /= cl; cy /= cl; cz /= cl;
      const vc = v[0] * cx + v[1] * cy + v[2] * cz;
      v[0] = cx * vc; v[1] = cy * vc; v[2] = cz * vc;
      for (let j = 0; j < this.nPlanes; j++) {
        if (j === i) continue;
        if (v[0] * P[j * 3] + v[1] * P[j * 3 + 1] + v[2] * P[j * 3 + 2] < -1e-12 * l0) { v[0] = v[1] = v[2] = 0; return 0; }
      }
      break;
    }
    return Math.hypot(v[0], v[1], v[2]) / l0;
  }

  /** Remember a contact normal for crease handling within this update. */
  private addPlane(g: V3): void {
    const P = this.planes;
    for (let i = 0; i < this.nPlanes; i++) {
      if (P[i * 3] * g[0] + P[i * 3 + 1] * g[1] + P[i * 3 + 2] * g[2] > 0.999) return;
    }
    const slot = this.nPlanes < 3 ? this.nPlanes++ : 2;
    P[slot * 3] = g[0]; P[slot * 3 + 1] = g[1]; P[slot * 3 + 2] = g[2];
  }

  /** Remove the velocity component pointing into the surface with outward normal g (+ creases). */
  private slideVelocity(): void {
    this.clip(this.vel, this.g);
  }

  /** Push the observer out of an overlapping surface in place. Returns the new clearance. */
  private depenetrate(r: number, f: number, t0: number): number {
    const p = this.pos, P = this.params;
    for (let it = 0; it < 4 && f < r * 0.999; it++) {
      if (it > 0 && this.clock() - t0 > P.timeBudgetMs) break;
      if (!this.pushNormal(p[0], p[1], p[2], r, it === 0)) break;
      const push = this.pushLen(r - f);
      const nx = p[0] + this.g[0] * push, ny = p[1] + this.g[1] * push, nz = p[2] + this.g[2] * push;
      const fn = this.query(nx, ny, nz);
      if (!(fn > f)) break; // squeezed: pushing does not help
      p[0] = nx; p[1] = ny; p[2] = nz; f = fn;
      this.slideVelocity();
      this.addPlane(this.g);
      this.contact = true;
    }
    return f;
  }

  /**
   * Move by (dx,dy,dz) with the collision sphere: substeps no longer than half the radius (or
   * the clearance the distance field guarantees), push-out along the gradient and slide.
   */
  private sweep(dx: number, dy: number, dz: number, f: number, t0: number): number {
    const P = this.params;
    const r = this.radius;
    const g = this.g, v = this.vel, u = this.u;
    let len = Math.hypot(dx, dy, dz);
    u[0] = dx / len; u[1] = dy / len; u[2] = dz / len;
    let [x, y, z] = this.pos;
    const minLen = r * 1e-6;
    for (let i = 0; i < P.maxSubsteps && len > minLen; i++) {
      if (this.queries + 1 > P.maxQueries || (i > 0 && this.clock() - t0 > P.timeBudgetMs)) break;
      const step = Math.min(len, Math.max(P.substep * r, 0.5 * (f - r)));
      let nx = x + u[0] * step, ny = y + u[1] * step, nz = z + u[2] * step;
      let fn = this.query(nx, ny, nz);
      len -= step;
      if (fn < r) {
        this.contact = true;
        for (let it = 0; it < 3 && fn < r * 0.999; it++) {
          if (!this.pushNormal(nx, ny, nz, r, it === 0)) break;
          const push = this.pushLen(r - fn);
          nx += g[0] * push; ny += g[1] * push; nz += g[2] * push;
          // slide: drop the into-surface part of the velocity and of the remaining motion
          this.slideVelocity();
          const k = this.clip(u, g);
          if (k > 1e-9) { len *= k; u[0] /= k; u[1] /= k; u[2] /= k; } else len = 0;
          this.addPlane(g);
          fn = this.query(nx, ny, nz);
        }
        if (fn < ACCEPT * Math.min(r, f)) {
          // Could not resolve (wedged into a gap narrower than the observer): stay put and
          // stop pushing in that direction.
          const vu = v[0] * u[0] + v[1] * u[1] + v[2] * u[2];
          if (vu > 0) { v[0] -= vu * u[0]; v[1] -= vu * u[1]; v[2] -= vu * u[2]; }
          break;
        }
      }
      x = nx; y = ny; z = nz; f = fn;
    }
    this.pos[0] = x; this.pos[1] = y; this.pos[2] = z;
    return f;
  }
}
