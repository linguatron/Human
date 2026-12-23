/**
 * Tour player: runs a resolved tour (route.ts) — teleports between legs, hands each path leg to an
 * Autopilot that drives the flight model through FlyControls.pilot, halts at stops (caption, optional
 * speech, reading-time countdown), and gives control back on Stop / take-over.
 *
 *   phases: teleport (fade running) → fly (autopilot) → stop (caption) → fly … → done
 *   pause:  the autopilot brakes and holds, the countdown and speech stop; an open dialog holds too.
 *   next:   at a stop — go on now; while flying — jump (fade) to the next stop.
 *
 * DOM-free apart from the optional Narrator (speech) and localStorage for the user's speed / voice.
 */
import type { LabelDef, LayerId, SystemId } from '../anatomy/types';
import { LAYERS } from '../anatomy/types';
import type { AppState } from '../app/state';
import type { FlyControls } from '../controls/FlyControls';
import type { V3 } from '../sdf/types';
import { TOURS, type TourDef } from '../data/tours';
import { Autopilot, DEFAULT_PILOT } from './autopilot';
import { CinemaPilot, planCinema } from './cinema';
import { Narrator } from './narrator';
import { RouteResolver, TourError, dwellTime, type PathLeg, type Route, type RouteLeg, type RouteStop } from './route';

/** Largest observer during a tour (m): big cavities (stomach) still show their walls up close. */
export const TOUR_MAX_SCALE = 0.03;
/** User speed factors offered by the UI. */
export const TOUR_SPEEDS = [0.5, 1, 2, 4] as const;
const PREFS_KEY = 'hv-tour';

/** Every layer visible, no x-ray: the walls the paths were validated against. */
const TOUR_LAYERS: Record<LayerId, boolean> = Object.fromEntries(LAYERS.map((l) => [l, true])) as Record<LayerId, boolean>;

export interface TourTeleport {
  pos: V3;
  look: V3;
  scale: number;
  /** Toast after the fade (leg title). */
  name: string;
  layers?: Partial<Record<LayerId, boolean>>;
  xray?: boolean;
}

export interface TourHost {
  readonly controls: FlyControls;
  readonly state: AppState;
  readonly resolver: RouteResolver;
  /** Free space at a point (visible solid layers), m. */
  free(x: number, y: number, z: number): number;
  /**
   * Free space at a point with every tour layer shown (TOUR_LAYERS: all solid layers, no x-ray), m.
   * The path-leg teleports are sized with it: they are computed before the jump, while the layers of
   * the view before (e.g. a stop that hides the skin and the bones) are still on screen.
   */
  freeAll(x: number, y: number, z: number): number;
  /**
   * Free space for sizing the video camera (tours/session.ts tourFreeView: inside the body an estimate of the
   * warped walls' distance, not the certified bound); absent: freeAll.
   */
  freeView?(x: number, y: number, z: number): number;
  /** Fade-teleport; the player waits while controls.teleporter is busy. */
  teleport(t: TourTeleport): void;
  /** A dialog is open (the tour holds). */
  modalOpen(): boolean;
  toast(msg: string): void;
  /** The view model changed (null: no tour). */
  onChange(view: TourView | null): void;
}

export type TourPhase = 'teleport' | 'fly' | 'stop' | 'done';

export interface TourView {
  id: string;
  title: string;
  system: SystemId;
  phase: TourPhase;
  paused: boolean;
  legTitle: string;
  /** The stop being shown (phase 'stop'). */
  stop: RouteStop | null;
  /** The stop ahead while moving. */
  next: RouteStop | null;
  /** 1-based number of the current stop, or of the next one while moving. */
  stopNumber: number;
  stopCount: number;
  /** 0..1 along the whole tour. */
  progress: number;
  /** 0..1 of the stop's reading time (auto-continue). */
  dwell: number;
  /** Waiting for the narration to finish. */
  speaking: boolean;
  speed: number;
  voice: boolean;
  voiceAvailable: boolean;
}

/** One entry of the tours list. */
export interface TourInfo {
  def: TourDef;
  /** Stop titles (null until resolved). */
  stops: string[] | null;
  /** Estimated duration at ×1 (s), null until computed. */
  seconds: number | null;
  error: string | null;
}

/** Measurements of the current / last run (end-to-end checks). */
export interface TourStats {
  tour: string;
  /** Simulated time (s) spent flying / at stops / teleporting. */
  flyTime: number;
  stopTime: number;
  teleportTime: number;
  /** Smallest clearance between the observer centre and the nearest solid, m, and in collision radii. */
  minClear: number;
  minClearRel: number;
  /** Frames in which the collision sphere touched a wall. */
  contactFrames: number;
  frames: number;
  rescues: number;
  stopsReached: number;
  finished: boolean;
}

const newStats = (tour: string): TourStats => ({
  tour, flyTime: 0, stopTime: 0, teleportTime: 0, minClear: Infinity, minClearRel: Infinity,
  contactFrames: 0, frames: 0, rescues: 0, stopsReached: 0, finished: false,
});

export class TourPlayer {
  readonly narrator: Narrator;
  speed = 1;
  voice = false;
  /** Multiplier of the reading time at stops (tests / automation). */
  dwellScale = 1;
  /**
   * Videos (tools/video): the whole tour as one continuous camera move (cinema.ts) instead of the autopilot
   * and the fades — set before start(); a tour whose track cannot be planned falls back to the normal flight.
   */
  cinema = false;
  /**
   * Why the last start() with cinema set fell back to the normal flight (the planner's error), null when the
   * video camera is flying it (or cinema is off). tools/video/plate.js refuses to record such a fallback.
   */
  cinemaFailure: string | null = null;
  stats: TourStats = newStats('');

  private route: Route | null = null;
  private legIndex = -1;
  private pilot: Autopilot | null = null;
  private cine: CinemaPilot | null = null;
  /** The video camera turned the X-ray on for a view stop (its point asks for it); off again on leaving. */
  private cineXray = false;
  private phase: TourPhase | 'idle' = 'idle';
  private paused = false;
  private stop: RouteStop | null = null;
  /** Number (RouteStop.n) of the last stop reached, −1 before the first. */
  private lastN = -1;
  private dwellT = 0;
  private dwellTotal = 1;
  private speechDone = true;
  private speechT = 0;
  private afterTeleport: (() => void) | null = null;
  private teleportFrames = 0;
  private doneLen = 0;
  private emitT = 0;
  private readonly infos = new Map<string, TourInfo>();
  private warming = false;

  constructor(private readonly host: TourHost, narrator?: Narrator) {
    this.narrator = narrator ?? new Narrator();
    this.loadPrefs();
  }

  get active(): boolean { return this.phase !== 'idle'; }
  /** The autopilot is driving (not at a stop, not finished). */
  get flying(): boolean { return this.phase === 'fly' || this.phase === 'teleport'; }
  get currentRoute(): Route | null { return this.route; }

  // ───────────────────────────── catalog ─────────────────────────────

  /** Tours with stop lists and duration estimates (filled lazily, see warm()). */
  catalog(): TourInfo[] {
    return TOURS.map((def) => this.infos.get(def.id) ?? { def, stops: null, seconds: null, error: null });
  }

  /**
   * Resolve the tours and estimate their durations in the background, one tour per task
   * (≈ 10–100 ms each), calling `onUpdate` after each.
   */
  warm(onUpdate: () => void): void {
    if (this.warming) return;
    const todo = TOURS.filter((d) => !this.infos.has(d.id));
    if (!todo.length) return;
    this.warming = true;
    const step = () => {
      const def = todo.shift();
      if (!def) { this.warming = false; return; }
      this.info(def);
      onUpdate();
      setTimeout(step, 0);
    };
    setTimeout(step, 0);
  }

  private info(def: TourDef): TourInfo {
    let inf = this.infos.get(def.id);
    if (inf) return inf;
    try {
      const r = this.host.resolver.resolve(def);
      inf = { def, stops: r.stops.map((s) => s.title), seconds: this.host.resolver.estimate(r, DEFAULT_PILOT.cruise, DEFAULT_PILOT.autoFill, TOUR_MAX_SCALE), error: null };
    } catch (e) {
      inf = { def, stops: null, seconds: null, error: e instanceof Error ? e.message : String(e) };
    }
    this.infos.set(def.id, inf);
    return inf;
  }

  // ───────────────────────────── control ─────────────────────────────

  /** Start a tour (by id from TOURS, or a definition). Returns false (with a toast) if it cannot be resolved. */
  start(tour: string | TourDef): boolean {
    const def = typeof tour === 'string' ? TOURS.find((t) => t.id === tour) : tour;
    if (!def) return false;
    const id = def.id;
    let route: Route;
    try {
      route = this.host.resolver.resolve(def);
    } catch (e) {
      console.warn('[tours]', e);
      this.host.toast(`Экскурсия недоступна: ${e instanceof TourError ? e.message : 'ошибка маршрута'}`);
      return false;
    }
    this.halt();
    this.cine = null;
    const s = this.host.state;
    // the flight model must collide and auto-scale during a tour (the paths are validated for it)
    const forced: string[] = [];
    if (!s.collision) { s.set('collision', true); forced.push('столкновения'); }
    if (!s.autoScale) { s.set('autoScale', true); forced.push('автомасштаб'); }
    if (forced.length) this.host.toast(`Экскурсия: включены ${forced.join(' и ')}`);
    this.route = route;
    this.legIndex = -1;
    this.lastN = -1;
    this.doneLen = 0;
    this.paused = false;
    this.stats = newStats(id);
    this.phase = 'teleport';
    this.cinemaFailure = null;
    if (this.cinema && this.startCinema(route)) { this.emit(); return true; }
    this.nextLeg();
    this.emit();
    return true;
  }

  /** End the tour and give control back. */
  stopTour(message?: string): void {
    if (this.phase === 'idle') return;
    this.halt();
    this.cine = null;
    this.route = null;
    this.phase = 'idle';
    this.host.onChange(null);
    if (message) this.host.toast(message);
  }

  togglePause(): void {
    if (!this.active || this.phase === 'done') return;
    this.paused = !this.paused;
    if (this.paused) {
      this.narrator.cancel();
      this.speechDone = true;
    }
    if (this.pilot) this.pilot.paused = this.paused;
    this.emit();
  }

  /** At a stop: fly on now. While flying: jump to the next stop. */
  next(): void {
    if (this.phase === 'stop') { this.leaveStop(); return; }
    if (this.cine) { if (this.phase === 'fly') this.cine.skip(); return; }
    if (this.phase !== 'fly' || !this.pilot) return;
    const leg = this.leg;
    if (!leg || leg.kind !== 'path') return;
    const ap = this.pilot;
    const s = ap.goal;
    const target = leg.stops.find((st) => Math.abs(st.s - s) < 1e-6);
    const pose = this.poseAt(leg, s, target?.title ?? leg.title, target?.look);
    this.paused = false;
    ap.paused = false;
    this.teleportTo(pose, () => {
      ap.resetAt(s);
      this.attach(ap);
      this.phase = 'fly';
    });
    this.emit();
  }

  setSpeed(k: number): void {
    if (!(k > 0) || !Number.isFinite(k)) return;
    this.speed = Math.min(8, Math.max(0.25, k));
    if (this.pilot) this.pilot.speedFactor = this.speed;
    this.savePrefs();
    this.emit();
  }

  /** One step along TOUR_SPEEDS (−1 slower, +1 faster). */
  stepSpeed(dir: number): void {
    const i = TOUR_SPEEDS.findIndex((v) => v >= this.speed - 1e-9);
    const j = Math.min(TOUR_SPEEDS.length - 1, Math.max(0, (i < 0 ? TOUR_SPEEDS.length - 1 : i) + Math.sign(dir)));
    this.setSpeed(TOUR_SPEEDS[j]);
  }

  setVoice(on: boolean): void {
    this.voice = on && this.narrator.available;
    this.savePrefs();
    if (!this.voice) {
      this.narrator.cancel();
      this.speechDone = true;
    } else if (this.phase === 'stop' && this.stop && !this.paused) {
      this.speak(this.stop);
    }
    this.emit();
  }

  /** Per frame, after FlyControls.update(). */
  update(dt: number): void {
    if (this.phase === 'idle' || !this.route) return;
    dt = Number.isFinite(dt) ? Math.min(Math.max(dt, 0), 0.1) : 0;
    const hold = this.paused || this.host.modalOpen();
    const ap = this.pilot;
    if (ap) ap.paused = hold;
    const st = this.stats;
    if (!hold) {
      st.frames++;
      if (this.phase === 'fly') st.flyTime += dt;
      else if (this.phase === 'stop') st.stopTime += dt;
      else if (this.phase === 'teleport') st.teleportTime += dt;
    }
    const cine = this.cine;
    if (cine && this.phase !== 'teleport') {
      // the video camera: the pose of this frame, then its events (a stop reached, the end)
      cine.paused = hold;
      cine.speedFactor = this.speed;
      const p = cine.update(dt);
      this.host.controls.rig(p.pos, p.yaw, p.pitch, p.roll, p.scale);
      if (!hold && this.phase === 'fly') {
        const m = this.host.controls.model, f = m.lastFree;
        if (Number.isFinite(f)) {
          st.minClear = Math.min(st.minClear, f);
          st.minClearRel = Math.min(st.minClearRel, f / Math.max(m.radius, 1e-12));
        }
      }
      for (const e of cine.events.splice(0)) {
        if (e.type === 'stop') this.enterStop(e.stop);
        else if (this.phase !== 'done') this.finish();
      }
    }
    if (ap && this.host.controls.pilot && this.phase === 'fly') {
      const m = this.host.controls.model;
      const f = m.lastFree;
      if (Number.isFinite(f)) {
        st.minClear = Math.min(st.minClear, f);
        st.minClearRel = Math.min(st.minClearRel, f / Math.max(m.radius, 1e-12));
      }
      if (m.contact) st.contactFrames++;
    }
    if (ap) {
      for (const e of ap.events.splice(0)) {
        if (e.type === 'stop') {
          const leg = this.leg;
          const stop = leg?.stops[e.index];
          if (stop) this.enterStop(stop);
        } else if (e.type === 'end') {
          if (this.leg?.kind === 'path') this.doneLen += this.leg.s1 - this.leg.s0;
          this.nextLeg();
        } else if (e.type === 'rescue') {
          st.rescues++;
          console.warn('[tours] observer stuck — placed back on the path', e.pos);
          this.host.controls.nudge(e.pos, e.look);
        }
      }
    }
    switch (this.phase) {
      case 'teleport':
        this.teleportFrames++;
        if (!this.host.controls.teleporter.busy && this.teleportFrames > 1 && this.afterTeleport) {
          const f = this.afterTeleport;
          this.afterTeleport = null;
          f();
          this.emit();
        }
        break;
      case 'stop':
        if (hold) break;
        if (!this.speechDone) {
          this.speechT += dt;
          if (this.speechT > 45) this.speechDone = true; // speech that never reports its end
          break;
        }
        this.dwellT += dt;
        if (this.dwellT >= this.dwellTotal) this.leaveStop();
        break;
    }
    // the progress bar / countdown: 8 updates per second
    this.emitT -= dt;
    if (this.emitT <= 0) this.emit();
  }

  /** Current view model (null without a tour). */
  view(): TourView | null {
    const r = this.route;
    if (!r || this.phase === 'idle') return null;
    const leg = this.leg;
    const next = this.phase !== 'stop' && this.phase !== 'done' ? r.stops[this.lastN + 1] ?? null : null;
    const cur = this.phase === 'stop' ? this.stop : null;
    const number = cur ? cur.n + 1 : next ? next.n + 1 : r.stops.length;
    return {
      id: r.def.id, title: r.def.title, system: r.def.system, phase: this.phase, paused: this.paused,
      legTitle: leg?.title ?? '', stop: cur, next, stopNumber: number, stopCount: r.stops.length,
      progress: this.progress(), dwell: this.phase === 'stop' && this.speechDone ? Math.min(1, this.dwellT / this.dwellTotal) : 0,
      speaking: this.phase === 'stop' && !this.speechDone && !this.paused, speed: this.speed, voice: this.voice,
      voiceAvailable: this.narrator.available,
    };
  }

  /** The label of the stop on screen (the info card shows it). */
  get stopLabel(): LabelDef | null {
    return this.phase === 'stop' ? this.stop?.label ?? null : null;
  }

  /** Polylines of the path legs (mini-map). */
  routeLines(): V3[][] {
    const r = this.route;
    if (!r) return [];
    return r.legs.filter((l): l is PathLeg => l.kind === 'path').map((l) => l.spline.polyline(l.s0, l.s1, Math.max(0.002, (l.s1 - l.s0) / 300)));
  }

  // ───────────────────────────── internals ─────────────────────────────

  private get leg(): RouteLeg | null {
    return this.route?.legs[this.legIndex] ?? null;
  }

  private progress(): number {
    const r = this.route;
    if (!r) return 0;
    if (this.phase === 'done') return 1;
    if (this.cine) return this.cine.progress;
    const leg = this.leg;
    let cur = 0;
    if (leg?.kind === 'path' && this.pilot && this.pilot.leg.spline === leg.spline && this.phase !== 'teleport') cur = Math.max(0, this.pilot.s - leg.s0);
    return r.length > 0 ? Math.min(1, (this.doneLen + cur) / r.length) : 0;
  }

  private emit(): void {
    this.emitT = 0.125;
    this.host.onChange(this.view());
  }

  private attach(ap: Autopilot): void {
    this.pilot = ap;
    ap.speedFactor = this.speed;
    // the autopilot follows rest-space paths: it steers the observer's rest point (physiology animation)
    this.host.controls.pilot = { drive: (dt, model, input) => ap.drive(dt, model.restBody, input.world ?? (input.world = [0, 0, 0])) };
  }

  private detach(): void {
    if (this.host.controls.pilot) this.host.controls.pilot = null;
  }

  /** Detach the autopilot and silence everything (keeps the route). */
  private halt(): void {
    this.cineXrayOff();
    this.detach();
    this.narrator.cancel();
    this.pilot = null;
    this.stop = null;
    this.afterTeleport = null;
    this.speechDone = true;
  }

  private cineXrayOff(): void {
    if (!this.cineXray) return;
    this.cineXray = false;
    this.host.state.set('xray', false);
  }

  private teleportTo(t: TourTeleport, then: () => void): void {
    this.detach();
    this.phase = 'teleport';
    this.teleportFrames = 0;
    this.afterTeleport = then;
    this.host.teleport(t);
  }

  /**
   * The teleport onto a path point: observer size autoFill × the free space there, view along the path
   * (3 sizes ahead) or at `own`. Sized with TOUR_LAYERS (host.freeAll), the layers the pose restores —
   * not with the layers of the view on screen while it is computed.
   */
  private poseAt(leg: PathLeg, s: number, name: string, own?: V3): TourTeleport {
    const sp = leg.spline;
    const p = sp.pointAt(s, [0, 0, 0]);
    const f = this.host.freeAll(p[0], p[1], p[2]);
    const scale = Math.min(TOUR_MAX_SCALE, Math.max(DEFAULT_PILOT.minScale, DEFAULT_PILOT.autoFill * (Number.isFinite(f) && f > 0 ? f : 0.001)));
    const ahead = s + Math.max(3 * scale, 0.002);
    let look: V3;
    if (own) look = [own[0], own[1], own[2]];
    else if (ahead <= leg.s1) look = sp.pointAt(ahead, [0, 0, 0]);
    else {
      const t = sp.tangentAt(leg.s1);
      look = [p[0] + t[0] * 0.01, p[1] + t[1] * 0.01, p[2] + t[2] * 0.01];
    }
    return { pos: p, look, scale, name, layers: TOUR_LAYERS, xray: false };
  }

  /** Whether the video camera (cinema) is flying the current tour. */
  get cinemaActive(): boolean {
    return this.cine !== null;
  }

  /**
   * The video camera: plan the track (the establishing shot TourDef.opening, the legs, the links between them),
   * fade in at its start and hold there until the first stop or go(). False: cannot be planned (normal flight).
   */
  private startCinema(route: Route): boolean {
    const host = this.host;
    const free = host.freeView ? (x: number, y: number, z: number) => host.freeView!(x, y, z) : (x: number, y: number, z: number) => host.freeAll(x, y, z);
    let cine: CinemaPilot;
    try {
      const op = route.def.opening;
      const opening = op ? this.host.resolver.ctx.pois.find((p) => p.id === op) ?? null : null;
      if (op && !opening) console.warn(`[tours] cinema: no point «${op}» — no opening shot`);
      cine = new CinemaPilot(planCinema(route, free, opening, { maxScale: TOUR_MAX_SCALE }), free, { maxScale: TOUR_MAX_SCALE });
    } catch (e) {
      console.warn('[tours] cinema: the track cannot be planned — normal flight', e);
      this.cinemaFailure = e instanceof Error ? e.message : String(e);
      return false;
    }
    this.cine = cine;
    const p = cine.startPose();
    const cp = Math.cos(p.pitch);
    const look: V3 = [p.pos[0] - Math.sin(p.yaw) * cp * p.scale, p.pos[1] + Math.sin(p.pitch) * p.scale, p.pos[2] - Math.cos(p.yaw) * cp * p.scale];
    const first = cine.track.marks[0].stop;
    this.teleportTo({ pos: p.pos, look, scale: p.scale, name: route.legs[0]?.title ?? route.def.title, layers: TOUR_LAYERS, xray: false }, () => {
      // keeps FlyControls in guided mode (no user input, no roll easing); the pose comes from rig() in update()
      this.host.controls.pilot = { drive: (_dt, model, input) => { const w = input.world ?? (input.world = [0, 0, 0]); w[0] = w[1] = w[2] = 0; return model.scale; } };
      if (first) this.enterStop(first);
      else { this.phase = 'fly'; cine.go(); }
    });
    return true;
  }

  private nextLeg(): void {
    const r = this.route;
    if (!r) return;
    this.legIndex++;
    this.stop = null;
    const leg = r.legs[this.legIndex];
    if (!leg) { this.finish(); return; }
    if (leg.kind === 'view') {
      const p = leg.poi;
      this.pilot = null;
      this.teleportTo({ pos: p.pos, look: p.look, scale: p.scale, name: leg.title, layers: p.layers, xray: p.xray }, () => {
        if (leg.stops[0]) this.enterStop(leg.stops[0]); else this.nextLeg();
      });
      return;
    }
    const ap = new Autopilot({ spline: leg.spline, s0: leg.s0, s1: leg.s1, stops: leg.stops.map((s) => s.s), looks: leg.stops.map((s) => s.look ?? null), speed: leg.speed },
      (x, y, z) => this.host.free(x, y, z), { maxScale: TOUR_MAX_SCALE });
    if (leg.continuous && this.host.controls.pilot && this.phase === 'fly') {
      // the previous leg ended where this one starts: fly on without a fade
      this.attach(ap);
      this.phase = 'fly';
      return;
    }
    this.pilot = null;
    this.teleportTo(this.poseAt(leg, leg.s0, leg.title), () => {
      this.attach(ap);
      this.phase = 'fly';
    });
  }

  private enterStop(stop: RouteStop): void {
    // the video camera does not teleport into a view: a view whose point shows the organs through the X-ray
    // wall (e.g. the left atrium from the oesophagus) fades the X-ray in on arrival and out on leaving
    if (this.cine && !this.host.state.xray) {
      const leg = this.route?.legs.find((l) => l.kind === 'view' && l.stops.includes(stop));
      if (leg?.kind === 'view' && leg.poi.xray) { this.host.state.set('xray', true); this.cineXray = true; }
    }
    this.stop = stop;
    this.lastN = Math.max(this.lastN, stop.n);
    this.phase = 'stop';
    this.dwellT = 0;
    this.stats.stopsReached++;
    this.dwellTotal = Math.max(0.05, (this.voice ? 1.5 : dwellTime(stop.text) / Math.sqrt(this.speed)) * this.dwellScale);
    this.speechDone = true;
    if (this.voice && !this.paused) this.speak(stop);
    this.emit();
  }

  private speak(stop: RouteStop): void {
    this.speechDone = false;
    this.speechT = 0;
    this.dwellT = 0;
    this.dwellTotal = Math.max(0.05, 1.5 * this.dwellScale);
    this.narrator.speak(`${stop.title}. ${stop.text}`, () => { this.speechDone = true; });
  }

  private leaveStop(): void {
    this.narrator.cancel();
    this.speechDone = true;
    const leg = this.leg, at = this.stop;
    this.stop = null;
    if (this.cine) { this.cineXrayOff(); this.phase = 'fly'; this.cine.go(); this.emit(); return; }
    if (!leg || leg.kind === 'view' || !this.pilot) { this.nextLeg(); this.emit(); return; }
    // the last stop of the tour lies at the end of its path: nothing left to fly (one more frame of flight
    // turned the view from the stop's own target toward the path's end — a jerk before the closing line)
    if (this.legIndex === (this.route?.legs.length ?? 0) - 1 && at && at.s >= leg.s1 - 1e-6) {
      this.doneLen += leg.s1 - leg.s0;
      this.finish();
      return;
    }
    this.pilot.go();
    this.phase = 'fly';
    this.emit();
  }

  private finish(): void {
    this.halt();
    this.stats.finished = true;
    this.phase = 'done';
    this.emit();
  }

  private loadPrefs(): void {
    try {
      const v = JSON.parse(globalThis.localStorage?.getItem(PREFS_KEY) ?? 'null') as unknown;
      if (!v || typeof v !== 'object') return;
      const o = v as { speed?: unknown; voice?: unknown };
      if (typeof o.speed === 'number' && (TOUR_SPEEDS as readonly number[]).includes(o.speed)) this.speed = o.speed;
      this.voice = o.voice === true && this.narrator.available;
    } catch { /* untrusted / unavailable storage */ }
  }

  private savePrefs(): void {
    try { globalThis.localStorage?.setItem(PREFS_KEY, JSON.stringify({ speed: this.speed, voice: this.voice })); } catch { /* ignore */ }
  }
}
