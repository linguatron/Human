/**
 * Cinema camera for the tour videos (tools/video, TourPlayer.cinema): the whole tour as ONE continuous camera
 * move — no fades, no cuts. The route is joined into a single track:
 *
 *   track      the path legs along their validated splines; the teleport points of the view legs and the
 *              video's establishing shot (TourDef.opening) reached by smooth links (cubic Hermite between the
 *              directions of travel), every sample checked for free space (planCinema throws otherwise);
 *   size       autoFill × the free space, the smallest over the next few sizes (shrinks BEFORE a narrowing),
 *              smoothed in log; a teleport point keeps its curated size; over the whole joined track the size
 *              changes by at most `sizeRate` per distance travelled (no jump where two legs meet; along a link
 *              to a small size the size shrinks with the distance left — a zoom of constant pace, the micro
 *              view a continuous dive down to cell size);
 *   speed      constant in observer sizes / s, so the picture moves at one pace at any size (between two samples
 *              the size changes exponentially and the camera moves at its current size: the optical length of a
 *              segment is its length over the logarithmic mean of its sizes), slower through bends (the view
 *              turns at most ~`bendRate`); every move starts and ends with a cosine ramp (zero speed and
 *              acceleration at both ends); a long stretch flies up to ×2.5 faster; a change of the user's speed
 *              factor is eased, never a jump;
 *   view       ~3–5 sizes ahead along the track; a stop's view target fades in during the approach (the subject
 *              is found on the way, not swung to on arrival); leaving a stop the camera keeps the direction it
 *              held (not the target point, which the track may pass through) and then turns to the track; a
 *              short move between two framed views is one pan from the first view to the second. The pans are
 *              timed so the view turns at most ~`panRate` (a move is slowed down for a big one);
 *   hold       at a stop the camera keeps creeping toward the subject (a slow push-in of ≤ `pushIn` sizes, only
 *              where the space ahead is free); the offset fades out along the next move;
 *   up         carried along with the view (parallel transport: no spin through the vertical), eased toward
 *              level where the view is not steep (the roll speeds up and settles smoothly).
 *
 * Pure (no DOM / three.js). planCinema() samples the free space a few thousand times (once per tour);
 * CinemaPilot.update() is cheap and deterministic, frame by frame.
 */
import type { Poi } from '../anatomy/types';
import type { V3 } from '../sdf/types';
import type { Route, RouteStop } from './route';

export interface CinemaParams {
  /** Speed in observer sizes per second (speed factor 1). */
  cruise: number;
  /** Observer size = autoFill × free space (as the flight model's auto-scale). */
  autoFill: number;
  minScale: number;
  maxScale: number;
  /** The size is the smallest over this many sizes ahead (and 1 behind). */
  sizeAhead: number;
  /** Look-ahead (sizes). */
  ahead: number;
  /** Shortest pans (s): from the held view to the track after a stop, from the track to a stop's view. */
  departT: number;
  approachT: number;
  /** Peak turn rate of a pan (rad / s): longer pans for bigger turns, the move slowed down (≤ ×2.5) if needed. */
  panRate: number;
  /** Turn rate of the view in a bend at cruise speed (rad / s): sharper bends are flown slower. */
  bendRate: number;
  /** Ramp times (s) at cruise speed (longer in proportion for a faster move): out of a stop, into a stop. */
  accelS: number;
  decelS: number;
  /** Long moves: from boostT0 s at cruise the speed rises as √(t / boostT0), at most ×boostMax and boostCap sizes / s. */
  boostT0: number;
  boostMax: number;
  boostCap: number;
  /** Push-in while holding (sizes) and its time constant (s). */
  pushIn: number;
  pushTau: number;
  /** Collision radius in sizes (FlightModel.params.radius): the track keeps free ≥ radius × size. */
  radius: number;
  /** Damping of the view direction (s): removes the sampling jitter only. */
  viewTau: number;
  /** Largest change of the size per distance travelled (m / m): a log rate of this much per size. */
  sizeRate: number;
  /** Levelling of the horizon: time constant (s), top roll rate (rad / s), its ramp (s). */
  levelTau: number;
  levelRate: number;
  levelRamp: number;
  /**
   * Arrive level: a move is flown ahead once when it starts (go()), and the roll it would arrive with — a
   * steep stretch (down the throat) carries the up along without levelling, up to 140° off — is spread over
   * the whole move as an extra roll (smootherstep), so the camera reaches the stop level and holds still
   * instead of levelling out during the narration.
   */
  arriveLevel: boolean;
  /**
   * The levelling fades out over the last `levelEnd` s before a stop (at most half the move): the picture has
   * stopped turning when the camera arrives. What it leaves is part of the extra roll (arriveLevel).
   */
  levelEnd: number;
  /**
   * Round the sharp corners of the joined track (roundCorners). Off in the atlas: its tracks have no such
   * corners and stay exactly as they were; the scan mode turns it on (setCinemaRoundCorners: its legs are
   * mapped to S, where two legs can meet with a jog).
   */
  roundCorners: boolean;
  /**
   * Smooth the size along the joined track (smoothSizes): half-width in sizes of optical length, 0 = off. Off
   * in the atlas (its tracks stay exactly as they were); the scan mode turns it on (setCinemaSmoothSizes): the
   * free space next to the scanned skin comes from a sampled grid whose far field is clamped per level, so
   * autoFill × free stalls and drops in steps on an approach to the face, and the picture zooms in jerks.
   */
  smoothSizes: number;
}

export const DEFAULT_CINEMA: Readonly<CinemaParams> = Object.freeze({
  cruise: 2.5,
  autoFill: 0.8,
  minScale: 5e-6,
  maxScale: 0.03,
  sizeAhead: 3,
  ahead: 4,
  departT: 2.5,
  approachT: 3.5,
  panRate: 0.55,
  bendRate: 0.6,
  accelS: 2.0,
  decelS: 2.8,
  boostT0: 8,
  boostMax: 2.5,
  boostCap: 5,
  pushIn: 0.5,
  pushTau: 6,
  radius: 0.3,
  viewTau: 0.12,
  sizeRate: 0.4,
  levelTau: 1.2,
  levelRate: 0.45,
  levelRamp: 0.5,
  arriveLevel: true,
  levelEnd: 3,
  roundCorners: false,
  smoothSizes: 0,
});

/** The process-wide default of CinemaParams.roundCorners (app/scanSpace.ts mapAppToScan turns it on). */
let roundDefault = false;
export function setCinemaRoundCorners(on: boolean): void {
  roundDefault = on;
}
/** The process-wide default of CinemaParams.smoothSizes (app/scanSpace.ts mapAppToScan sets it). */
let smoothDefault = 0;
export function setCinemaSmoothSizes(w: number): void {
  smoothDefault = w > 0 ? w : 0;
}
/** The half-width the scan mode smooths the sizes over (sizes of optical length: ~1 s at cruise speed). */
export const SCAN_SMOOTH_SIZES = 3;

/** A point of the track with a view target: a stop (held) or the opening shot (passed through). */
export interface CinemaMark {
  /** Sample index on the track. */
  i: number;
  /** Optical length there (sizes from the start). */
  u: number;
  stop: RouteStop | null;
  /** View target (null: along the track). */
  look: V3 | null;
}

export interface CinemaTrack {
  /**
   * Samples: position (x,y,z interleaved), observer size, paced length u = ∫ pace · ds / size (the pilot moves
   * at a constant rate in u), pace ≥ 1 (slower through bends; linear between samples).
   */
  pos: Float64Array;
  scale: Float64Array;
  u: Float64Array;
  pace: Float64Array;
  /**
   * Optical length without the pace (sizes from the start): the view looks a fixed number of sizes ahead in it,
   * not in the paced length — a bend flown slowly keeps its look-ahead, the view does not follow every curl.
   */
  opt: Float64Array;
  count: number;
  /** In track order; the first is the start (a stop, the opening shot or a plain start). */
  marks: CinemaMark[];
  /** Direction of travel at the end (the view looks on past the end). */
  endDir: V3;
  /** Smallest free space / (radius × size) over the track samples (≥ 1: the collision sphere fits everywhere). */
  minFit: number;
}

export interface CinemaPose {
  pos: V3;
  yaw: number;
  pitch: number;
  roll: number;
  scale: number;
}

export type CinemaEvent = { type: 'stop'; stop: RouteStop } | { type: 'end' };

export class CinemaError extends Error {}

type Free = (x: number, y: number, z: number) => number;

const smoother = (x: number) => (x <= 0 ? 0 : x >= 1 ? 1 : x * x * x * (x * (6 * x - 15) + 10));
const norm3 = (v: V3): V3 => { const l = Math.hypot(v[0], v[1], v[2]) || 1; v[0] /= l; v[1] /= l; v[2] /= l; return v; };
const sub = (a: ArrayLike<number>, b: ArrayLike<number>): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

interface Piece {
  pts: V3[];
  /** Fixed size of a sample (a teleport point), else null: from the free space. */
  fixed: (number | null)[];
  marks: { k: number; stop: RouteStop | null; look: V3 | null }[];
  startDir: V3;
  endDir: V3;
}

/** A teleport point as a one-sample piece; its view target is a mark (with the stop, if any). */
function pointPiece(poi: Poi, stop: RouteStop | null): Piece {
  const d = norm3(sub(poi.look, poi.pos));
  return { pts: [[poi.pos[0], poi.pos[1], poi.pos[2]]], fixed: [poi.scale], marks: [{ k: 0, stop, look: [poi.look[0], poi.look[1], poi.look[2]] }], startDir: d, endDir: [d[0], d[1], d[2]] };
}

/**
 * Plan the camera track of a resolved route. `free` is the free space with every tour layer shown (the walls
 * the paths are validated against); `opening` the establishing shot's teleport point, if any. Throws
 * CinemaError where a link between two legs cannot be flown (a wall in the way).
 */
export function planCinema(route: Route, free: Free, opening: Poi | null = null, params: Partial<CinemaParams> = {}): CinemaTrack {
  const P = { ...DEFAULT_CINEMA, roundCorners: roundDefault, smoothSizes: smoothDefault, ...params };
  const rawSize = (p: V3) => {
    const f = free(p[0], p[1], p[2]);
    return Math.min(P.maxScale, Math.max(P.minScale, P.autoFill * (Number.isFinite(f) && f > 0 ? f : P.minScale / P.autoFill)));
  };
  // ── pieces: the opening shot, the legs
  const pieces: Piece[] = [];
  if (opening) pieces.push(pointPiece(opening, null));
  for (const leg of route.legs) {
    if (leg.kind === 'view') { pieces.push(pointPiece(leg.poi, leg.stops[0] ?? null)); continue; }
    const sp = leg.spline;
    // arc lengths: a step of ¼ of the local size (≤ 0.3 mm; the camera moves linearly between samples), plus
    // the stops exactly
    const ss: number[] = [];
    for (let s = leg.s0; ; ) {
      ss.push(s);
      if (s >= leg.s1) break;
      s = Math.min(leg.s1, s + Math.min(3e-4, Math.max(1e-6, 0.25 * rawSize(sp.pointAt(s)))));
    }
    const stops = leg.stops.map((st) => ({ st, s: Math.min(leg.s1, Math.max(leg.s0, st.s)) }));
    for (const { s } of stops) if (!ss.some((x) => Math.abs(x - s) < 1e-7)) ss.push(s);
    ss.sort((a, b) => a - b);
    const pts = ss.map((s) => sp.pointAt(s)), fixed: (number | null)[] = ss.map(() => null);
    const marks: Piece['marks'] = stops
      .map(({ st, s }) => {
        let k = 0;
        for (let j = 1; j < ss.length; j++) if (Math.abs(ss[j] - s) < Math.abs(ss[k] - s)) k = j;
        return { k, stop: st, look: st.look ? [st.look[0], st.look[1], st.look[2]] as V3 : null };
      })
      .sort((a, b) => a.k - b.k);
    pieces.push({ pts, fixed, marks, startDir: sp.tangentAt(leg.s0), endDir: sp.tangentAt(leg.s1) });
  }
  if (!pieces.length) throw new CinemaError('пустой маршрут');
  // a teleport point is passed along the route (the chord from the leg before to the leg after), not along its
  // view: the view turns by the pans, the track does not loop to arrive facing the subject
  pieces.forEach((pc, q) => {
    if (pc.pts.length !== 1) return;
    const prev = pieces[q - 1]?.pts.at(-1), next = pieces[q + 1]?.pts[0];
    if (!prev && !next) return;
    const d = sub(next ?? pc.pts[0], prev ?? pc.pts[0]);
    if (Math.hypot(...d) < 1e-9) return;
    norm3(d);
    pc.startDir = d; pc.endDir = [d[0], d[1], d[2]];
  });

  // ── sizes of the path samples: autoFill × free, the smallest over the next sizes, smoothed in log
  const sizeOf = (pc: Piece) => {
    const n = pc.pts.length, raw = pc.pts.map((p, i) => pc.fixed[i] ?? rawSize(p));
    if (pc.fixed.every((f) => f !== null)) return raw;
    const s: number[] = [0];
    for (let i = 1; i < n; i++) s.push(s[i - 1] + Math.hypot(...sub(pc.pts[i], pc.pts[i - 1])));
    const lo = raw.map((r, i) => {
      let m = r;
      for (let j = i + 1; j < n && s[j] - s[i] <= P.sizeAhead * r; j++) m = Math.min(m, raw[j]);
      for (let j = i - 1; j >= 0 && s[i] - s[j] <= r; j--) m = Math.min(m, raw[j]);
      return m;
    });
    // moving average of log size over ±2 sizes, never above the look-ahead minimum by more than 15 %
    return lo.map((m, i) => {
      let acc = 0, w = 0;
      for (let j = i; j >= 0 && s[i] - s[j] <= 2 * m; j--) { acc += Math.log(lo[j]); w++; }
      for (let j = i + 1; j < n && s[j] - s[i] <= 2 * m; j++) { acc += Math.log(lo[j]); w++; }
      return Math.min(Math.exp(acc / w), 1.15 * m, raw[i] / P.autoFill / (P.radius * 1.5));
    });
  };

  // ── join: piece, link, piece, …
  const pos: number[] = [], scale: number[] = [], marks: { i: number; stop: RouteStop | null; look: V3 | null }[] = [];
  const push = (p: V3, sc: number) => { pos.push(p[0], p[1], p[2]); scale.push(sc); };
  let prevEnd: V3 | null = null, prevDir: V3 | null = null, prevScale = 0;
  for (const pc of pieces) {
    const sizes = sizeOf(pc);
    const a = pc.pts[0];
    // two legs that meet (closer than 2 % of a size: rounding of the joint) continue without a link, the
    // piece's first sample dropped as a duplicate of the last
    const joined = !!prevEnd && Math.hypot(...sub(a, prevEnd)) <= 0.02 * Math.min(prevScale, sizes[0]);
    if (prevEnd && prevDir && !joined) link(prevEnd, prevDir, prevScale, a, pc.startDir, sizes[0], Math.hypot(...sub(a, prevEnd)));
    const base = scale.length;
    const skip = joined ? 1 : 0;
    for (let k = skip; k < pc.pts.length; k++) push(pc.pts[k], sizes[k]);
    for (const m of pc.marks) marks.push({ i: Math.max(0, base + m.k - skip), stop: m.stop, look: m.look });
    prevEnd = pc.pts[pc.pts.length - 1]; prevDir = pc.endDir; prevScale = sizes[sizes.length - 1];
  }

  function link(p0: V3, d0: V3, s0: number, p1: V3, d1: V3, s1: number, d: number): void {
    // Hermite between the directions of travel; shorter tangents if a wall is in the way
    for (const k of [1, 0.6, 0.3, 0]) {
      const n = Math.min(20000, Math.max(4, Math.ceil(d / (0.2 * Math.min(s0, s1)))));
      const pts: V3[] = [], arc: number[] = [];
      let len = 0, q = p0;
      for (let j = 1; j < n; j++) {
        const t = j / n, t2 = t * t, t3 = t2 * t;
        const h00 = 2 * t3 - 3 * t2 + 1, h10 = t3 - 2 * t2 + t, h01 = -2 * t3 + 3 * t2, h11 = t3 - t2;
        const m = k * d;
        const p: V3 = [0, 1, 2].map((c) => h00 * p0[c] + h10 * m * d0[c] + h01 * p1[c] + h11 * m * d1[c]) as V3;
        len += Math.hypot(...sub(p, q)); q = p;
        pts.push(p); arc.push(len);
      }
      len += Math.hypot(...sub(p1, q));
      // the size grows from either end by at most sizeRate per distance (a zoom of constant pace: flying at a
      // target the size shrinks with the distance left), never above autoFill × free or maxScale
      const sz: number[] = [];
      let ok = true;
      for (let j = 0; j < pts.length; j++) {
        const p = pts[j], f = free(p[0], p[1], p[2]);
        const want = Math.min(P.maxScale, s0 + P.sizeRate * arc[j], s1 + P.sizeRate * (len - arc[j]));
        const sc = Math.max(P.minScale, Math.min(want, P.autoFill * Math.max(f, 0)));
        if (!(f > P.radius * sc * 1.02) || !(sc >= Math.min(s0, s1) * 0.2)) { ok = false; break; }
        sz.push(sc);
      }
      if (!ok) continue;
      // the dips under the eased size (a link brushing a wall) are smoothed in log
      const lg = sz.map(Math.log);
      for (let pass = 0; pass < 3; pass++) for (let j = 1; j < lg.length - 1; j++) lg[j] = Math.min(lg[j], (lg[j - 1] + lg[j] + lg[j + 1]) / 3 + 0.02);
      pts.forEach((p, j) => push(p, Math.exp(lg[j])));
      return;
    }
    throw new CinemaError(`нет свободного пути между ${p0.map((x) => x.toFixed(4)).join(',')} и ${p1.map((x) => x.toFixed(4)).join(',')}`);
  }

  if (P.roundCorners) roundCorners(pos, scale, free, P.radius);

  // ── sizes over the whole track: at most sizeRate × the distance of change (backward: shrink before a
  // narrowing of the next leg too; forward: grow gently after one). Only ever smaller: the fit only improves.
  const n0 = scale.length;
  const seg = (q: number[], i: number) => Math.hypot(q[3 * i] - q[3 * i - 3], q[3 * i + 1] - q[3 * i - 2], q[3 * i + 2] - q[3 * i - 1]);
  for (let i = n0 - 2; i >= 0; i--) scale[i] = Math.min(scale[i], scale[i + 1] + P.sizeRate * seg(pos, i + 1));
  for (let i = 1; i < n0; i++) scale[i] = Math.min(scale[i], scale[i - 1] + P.sizeRate * seg(pos, i));
  if (P.smoothSizes > 0) smoothSizes(pos, scale, marks.filter((m) => m.stop).map((m) => m.i), P.smoothSizes);
  // ── no two samples more than half a size apart (linear in position, exponential in size)
  const Q: number[] = [], S: number[] = [], at: number[] = [];
  for (let i = 0; i < n0; i++) {
    if (i > 0) {
      const a = scale[i - 1], b = scale[i], k = Math.min(1000, Math.ceil(seg(pos, i) / (0.5 * Math.min(a, b))));
      for (let j = 1; j < k; j++) {
        const w = j / k;
        for (let c = 0; c < 3; c++) Q.push(pos[3 * i - 3 + c] + (pos[3 * i + c] - pos[3 * i - 3 + c]) * w);
        S.push(a * Math.pow(b / a, w));
      }
    }
    at.push(S.length);
    Q.push(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]); S.push(scale[i]);
  }
  // ── fit and optical length (∫ ds / size with the size exponential along the segment: ds / logmean)
  const count = S.length;
  const u = new Float64Array(count);
  let minFit = Infinity;
  for (let i = 0; i < count; i++) {
    const f = free(Q[3 * i], Q[3 * i + 1], Q[3 * i + 2]);
    minFit = Math.min(minFit, Number.isFinite(f) ? f / (P.radius * S[i]) : Infinity);
    if (i > 0) u[i] = u[i - 1] + seg(Q, i) / logMean(S[i - 1], S[i]);
  }
  // ── pace: the optical length is stretched (×W ≥ 1) where the view would turn faster than bendRate at the top
  // speed (boostCap), from 1 size before to 5 sizes after the bend (the view looks ahead), then smoothed (three
  // passes of a ±2-size mean: the speed c / W changes gently)
  const U0 = Float64Array.from(u);
  const posAt = (uu: number, out: V3): V3 => {
    let lo = 0, hi = count - 1;
    if (uu <= U0[0]) hi = 1; else if (uu >= U0[hi]) lo = hi - 1;
    else while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (U0[mid] <= uu) lo = mid; else hi = mid; }
    if (count < 2) { out[0] = Q[0]; out[1] = Q[1]; out[2] = Q[2]; return out; }
    const w = Math.min(1, Math.max(0, (uu - U0[lo]) / Math.max(1e-12, U0[hi] - U0[lo])));
    for (let c = 0; c < 3; c++) out[c] = Q[3 * lo + c] + (Q[3 * hi + c] - Q[3 * lo + c]) * w;
    return out;
  };
  const Wb = new Float64Array(count);
  const pa: V3 = [0, 0, 0], pb: V3 = [0, 0, 0], pc0: V3 = [0, 0, 0];
  for (let i = 0; i < count; i++) {
    posAt(U0[i] - 1.5, pa); posAt(U0[i], pb); posAt(U0[i] + 1.5, pc0);
    const d1 = sub(pb, pa), d2 = sub(pc0, pb), l1 = Math.hypot(...d1), l2 = Math.hypot(...d2);
    // turn per size
    const k = l1 > 0 && l2 > 0 ? Math.acos(Math.max(-1, Math.min(1, (d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / (l1 * l2)))) / 1.5 : 0;
    Wb[i] = Math.max(1, (k * Math.max(P.cruise, P.boostCap)) / P.bendRate);
  }
  const Wm = new Float64Array(count), W = new Float64Array(count);
  for (let i = 0, lo = 0, hi = 0; i < count; i++) {
    while (U0[lo] < U0[i] - 1) lo++;
    while (hi + 1 < count && U0[hi + 1] <= U0[i] + 5) hi++;
    let m = 1;
    for (let j = lo; j <= hi; j++) m = Math.max(m, Wb[j]);
    Wm[i] = m;
  }
  for (let pass = 0; pass < 3; pass++) {
    const src = pass === 0 ? Wm : Float64Array.from(W);
    for (let i = 0, lo = 0, hi = 0; i < count; i++) {
      while (U0[lo] < U0[i] - 2) lo++;
      while (hi + 1 < count && U0[hi + 1] <= U0[i] + 2) hi++;
      let acc = 0, wsum = 0;
      // weighted by the optical length each sample stands for (samples are not evenly spaced)
      for (let j = lo; j <= hi; j++) { const w = (U0[Math.min(count - 1, j + 1)] - U0[Math.max(0, j - 1)]) || 1e-9; acc += src[j] * w; wsum += w; }
      W[i] = acc / wsum;
    }
  }
  for (let i = 1; i < count; i++) u[i] = u[i - 1] + (U0[i] - U0[i - 1]) * 0.5 * (W[i] + W[i - 1]);
  for (let i = 0; i < count; i++) if (!(W[i] >= 1)) W[i] = 1;
  const ms = marks.map((m) => ({ ...m, i: at[m.i] }));
  if (!ms.length || ms[0].i !== 0) ms.unshift({ i: 0, stop: null, look: null });
  const last = pieces[pieces.length - 1];
  return {
    pos: Float64Array.from(Q), scale: Float64Array.from(S), u, pace: W, opt: U0, count,
    marks: ms.map((m) => ({ ...m, u: u[m.i] })), endDir: [...last.endDir] as V3, minFit,
  };
}

/**
 * Rounds the sharp corners of the joined track in place (samples where it turns by more than CORNER between
 * two segments): a hairpin at a teleport point passed between two legs that meet it from the same side, or
 * the small back-and-forth jog where two legs end and start a few hundredths of a size apart (legs mapped to
 * the scan space, scan mode). The camera moves linearly between samples, so at such a corner the chord of one
 * frame is shorter than its path and the speed seen jumps (cinema-calm, tests/cinema.test.ts). Laplacian
 * passes on the corner samples and their neighbours only (a fillet a few samples wide); a sample is moved
 * only where the collision sphere still fits (free > 1.02 · radius · size). A track without such corners is
 * left as it is.
 */
function roundCorners(pos: number[], scale: number[], free: Free, radius: number): void {
  const n = scale.length;
  if (n < 3) return;
  const CORNER = (25 * Math.PI) / 180;
  const turn = (i: number): number => {
    const a = 3 * i;
    const ux = pos[a] - pos[a - 3], uy = pos[a + 1] - pos[a - 2], uz = pos[a + 2] - pos[a - 1];
    const vx = pos[a + 3] - pos[a], vy = pos[a + 4] - pos[a + 1], vz = pos[a + 5] - pos[a + 2];
    const lu = Math.hypot(ux, uy, uz), lv = Math.hypot(vx, vy, vz);
    if (!(lu > 0 && lv > 0)) return 0;
    return Math.acos(Math.max(-1, Math.min(1, (ux * vx + uy * vy + uz * vz) / (lu * lv))));
  };
  // the samples to smooth: within 6 samples of a sharp corner (grown as the corner spreads)
  const active = new Uint8Array(n);
  let any = false;
  for (let i = 1; i < n - 1; i++) if (turn(i) > CORNER) { any = true; for (let j = Math.max(1, i - 6); j <= Math.min(n - 2, i + 6); j++) active[j] = 1; }
  if (!any) return;
  for (let pass = 0; pass < 400; pass++) {
    let sharp = false;
    for (let i = 1; i < n - 1; i++) {
      if (!active[i]) continue;
      const a = 3 * i;
      const q: V3 = [0, 0, 0];
      for (let c = 0; c < 3; c++) q[c] = 0.5 * pos[a + c] + 0.25 * (pos[a - 3 + c] + pos[a + 3 + c]);
      const f = free(q[0], q[1], q[2]);
      if (f > 1.02 * radius * scale[i]) { pos[a] = q[0]; pos[a + 1] = q[1]; pos[a + 2] = q[2]; }
    }
    if (pass % 20 === 19) {
      for (let i = 1; i < n - 1; i++) if (active[i] && turn(i) > CORNER / 4) {
        sharp = true;
        for (let j = Math.max(1, i - 6); j <= Math.min(n - 2, i + 6); j++) active[j] = 1;
      }
      if (!sharp) break;
    }
  }
}

/** Logarithmic mean of two sizes: the mean size along a segment whose size changes exponentially. */
/**
 * Smooth the log size along a track (CinemaParams.smoothSizes), never above the given size: the log size is
 * eroded (the smallest within ±w sizes of optical length) and then averaged with a triangle of the same
 * half-width — every sample averaged lies within w of this one, so its eroded value is at most this one's
 * size: the fit only improves. The rate of the zoom becomes continuous (no stall, no sudden dive, no sudden
 * halt where a dive meets a path). The windows end at the stops (pin: sample indices), whose curated size
 * is kept, blended in over ±w.
 */
function smoothSizes(pos: number[], scale: number[], pin: number[], w: number): void {
  const n = scale.length;
  if (n < 3) return;
  const lg = scale.map(Math.log);
  const u = new Float64Array(n);
  for (let i = 1; i < n; i++) {
    const d = Math.hypot(pos[3 * i] - pos[3 * i - 3], pos[3 * i + 1] - pos[3 * i - 2], pos[3 * i + 2] - pos[3 * i - 1]);
    u[i] = u[i - 1] + d / logMean(scale[i - 1], scale[i]);
  }
  // the windows end at the stops (a stop's size does not leak into the moves on either side of it)
  const seg0 = new Int32Array(n), seg1 = new Int32Array(n);
  {
    const cuts = [...new Set(pin.filter((p) => p > 0 && p < n - 1))].sort((a, b) => a - b);
    let a = 0;
    for (const c of [...cuts, n - 1]) { for (let i = a; i <= c; i++) { if (i > a || a === 0) seg0[i] = a; seg1[i] = c; } a = c; }
  }
  const lo = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let m = lg[i];
    for (let j = i - 1; j >= seg0[i] && u[i] - u[j] <= w; j--) m = Math.min(m, lg[j]);
    for (let j = i + 1; j <= seg1[i] && u[j] - u[i] <= w; j++) m = Math.min(m, lg[j]);
    lo[i] = m;
  }
  // triangle weights × the optical length each sample stands for (the samples are not evenly spaced)
  const du = (j: number) => 0.5 * ((j > 0 ? u[j] - u[j - 1] : 0) + (j < n - 1 ? u[j + 1] - u[j] : 0)) + 1e-9;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let acc = lo[i] * du(i), ws = du(i);
    for (let j = i - 1; j >= seg0[i] && u[i] - u[j] < w; j--) { const k = (1 - (u[i] - u[j]) / w) * du(j); acc += lo[j] * k; ws += k; }
    for (let j = i + 1; j <= seg1[i] && u[j] - u[i] < w; j++) { const k = (1 - (u[j] - u[i]) / w) * du(j); acc += lo[j] * k; ws += k; }
    out[i] = Math.min(lg[i], acc / ws);
  }
  // near a stop its curated size comes back, blended in over ±w (toward the stop's own size, not toward the
  // raw sizes around it: no bump on the way in or out; never above the raw size)
  for (let i = 0; i < n; i++) {
    let b = 0, k = -1;
    for (const p of pin) { const x = 1 - smoother(Math.abs(u[i] - u[p]) / w); if (x > b) { b = x; k = p; } }
    const target = k >= 0 ? Math.min(lg[i], lg[k]) : lg[i];
    scale[i] = Math.exp(out[i] + (target - out[i]) * b);
  }
}

function logMean(a: number, b: number): number {
  const r = b / a;
  return Math.abs(r - 1) > 1e-6 ? (b - a) / Math.log(r) : Math.sqrt(a * b);
}

interface Move {
  from: number;
  to: number;
  ua: number;
  D: number;
  c: number;
  ta: number;
  tc: number;
  td: number;
  T: number;
  /** Pans (s): from the held view to the track, from the track to the next stop's view. */
  Ta: number;
  Tb: number;
  /** One pan from the held view straight to the next stop's view (two framed views close together). */
  direct: boolean;
  /** Extra roll (rad) reached at the end of the move, eased in along it (arriveLevel). */
  roll: number;
  /**
   * The stop's view looks back, almost against the direction of flight (the caecum: in through the ileocaecal
   * valve, then back at it): the pan is steered from frame to frame (steerPan). A blend of the two directions
   * passes near the point where they are opposite, and there it swung round 75° in 0.4 s.
   */
  back: boolean;
}

/** Directions further apart than this (rad) on the way into a stop: Move.back. */
const BACK_ANGLE = 2.4;

/**
 * Flies a CinemaTrack: holds at the start until go(), then move → stop event → hold (push-in) → go() → … →
 * end event, holding (pushing in) at the end for as long as it is updated.
 */
export class CinemaPilot {
  /** User speed factor (eased). */
  speedFactor = 1;
  paused = false;
  readonly events: CinemaEvent[] = [];
  private rate = 1;
  /** Index of the mark held at / moved from. */
  private at = 0;
  private move: Move | null = null;
  private tau = 0;
  private holdT = 0;
  private holdDir: V3 = [0, 0, -1];
  private push = 0;
  /** Push-in offset left from the last hold, faded out along the move. */
  private carry: V3 = [0, 0, 0];
  private dir: V3 | null = null;
  /** The view held when the move began: kept while leaving, then turned to the track. */
  private departDir: V3 | null = null;
  /** State of a steered pan (Move.back): the view, the track's direction and the blend of the last frame. */
  private pan: { v: V3; ahead: V3; w: number } | null = null;
  private up: V3 | null = null;
  private rollVel = 0;
  private yaw = 0;
  private uNow = 0;
  private ended = false;
  private readonly P: CinemaParams;
  private readonly holds: number[];

  constructor(readonly track: CinemaTrack, private readonly free: Free, params: Partial<CinemaParams> = {}) {
    this.P = { ...DEFAULT_CINEMA, ...params };
    // the marks the camera halts at: the stops (the opening shot and a plain start are passed through)
    const t = track;
    this.holds = t.marks.map((m, k) => (k === 0 || m.stop ? k : -1)).filter((k) => k >= 0);
    if (t.marks[this.holds[this.holds.length - 1]].i !== t.count - 1) {
      t.marks.push({ i: t.count - 1, u: t.u[t.count - 1], stop: null, look: null });
      this.holds.push(t.marks.length - 1);
    }
    this.startHold(0);
  }

  /** 0..1 along the track. */
  get progress(): number { const U = this.track.u[this.track.count - 1]; return U > 0 ? Math.min(1, this.uNow / U) : 1; }
  /** Moving between two marks (not holding). */
  get moving(): boolean { return this.move !== null; }

  /** Leave the hold: fly to the next stop (or the end). */
  go(): void {
    if (this.move || this.ended) return;
    const k = this.holds.indexOf(this.at);
    const next = this.holds[k + 1];
    if (next === undefined) { this.end(); return; }
    const t = this.track, a = t.marks[this.at], b = t.marks[next];
    const D = Math.max(1e-6, b.u - a.u), P = this.P;
    let c = P.cruise;
    const Tc = D / c;
    if (Tc > P.boostT0) c *= Math.max(1, Math.min(P.boostMax, Math.sqrt(Tc / P.boostT0), P.boostCap / P.cruise));
    // ramps as long as the speed asks: the same peak acceleration at any boost
    let ta = P.accelS * (c / P.cruise), td = P.decelS * (c / P.cruise);
    if (D < (c * (ta + td)) / 2) { const s = Math.sqrt(D / ((c * (ta + td)) / 2)); ta *= s; td *= s; c *= s; }
    let tc = Math.max(0, (D - (c * (ta + td)) / 2) / c);
    let T = ta + tc + td;
    // the offset of the push-in fades out along the move
    const o = this.offsetNow();
    this.carry = o;
    const dep: V3 | null = this.dir ? [this.dir[0], this.dir[1], this.dir[2]] : null;
    this.departDir = dep;
    // pans, each long enough to turn at most panRate (smootherstep peaks at 1.875 × the mean rate)
    const angle = (x: V3, y: V3) => Math.acos(Math.max(-1, Math.min(1, x[0] * y[0] + x[1] * y[1] + x[2] * y[2])));
    const pa = this.pointAt(a.u, [0, 0, 0]);
    pa[0] += o[0]; pa[1] += o[1]; pa[2] += o[2];
    const angA = dep ? angle(dep, this.aheadDir(a.u, pa)) : 0;
    const panT = (ang: number, min: number) => Math.max(min, (1.875 * ang) / P.panRate);
    let Ta = panT(angA, P.departT), Tb = 0, direct = false, need = T;
    if (b.look) {
      const pb = this.pointAt(b.u, [0, 0, 0]), lookB = norm3(sub(b.look, pb));
      const arrive = norm3(sub(pb, this.pointAtOpt(this.optAt(b.u) - 2, [0, 0, 0])));
      Tb = panT(angle(arrive, lookB), P.approachT);
      if (a.look && dep && Ta + Tb > T) {
        direct = true;
        need = panT(angle(dep, norm3(sub(b.look, pa))), P.approachT);
      } else need = (angA > 0.15 ? Ta : 0) + Tb;
    } else if (a.look) need = Ta / 0.6;
    // slow the whole move down (time stretched, distance kept) for a pan that needs longer
    const slow = Math.min(2.5, Math.max(1, need / T));
    if (slow > 1) { c /= slow; ta *= slow; tc *= slow; td *= slow; T *= slow; }
    this.move = { from: this.at, to: next, ua: a.u, D, c, ta, tc, td, T, Ta: Math.min(Ta, T), Tb: Math.min(Tb, T), direct, roll: 0, back: false };
    this.tau = 0;
    this.pan = null;
    if (b.look && !direct) this.move.back = this.looksBack(b.look);
    if (P.arriveLevel) this.move.roll = this.arrivalRoll();
  }

  private end(): void {
    if (this.ended) return;
    this.ended = true;
    this.events.push({ type: 'end' });
  }

  /** Skip to the end of the current move (the next stop is reached on the next update). */
  skip(): void { if (this.move) this.tau = this.move.T; }

  /** One frame: advances (unless paused) and returns the camera pose. */
  update(dt: number): CinemaPose {
    if (!(dt >= 0) || !Number.isFinite(dt)) dt = 0;
    const P = this.P;
    let u: number;
    let off: V3;
    if (!this.paused) this.rate += (this.speedFactor - this.rate) * (1 - Math.exp(-dt / 0.8));
    const mv = this.move;
    if (mv) {
      if (!this.paused) this.tau = Math.min(mv.T, this.tau + dt * this.rate);
      u = mv.ua + this.dist(mv, this.tau);
      const f = 1 - smoother(this.tau / Math.max(1e-6, mv.Ta));
      off = [this.carry[0] * f, this.carry[1] * f, this.carry[2] * f];
      if (this.tau >= mv.T) {
        // the extra roll is all in: it becomes the state's (the hold has nothing left to level)
        if (mv.roll !== 0 && this.up && this.dir) this.up = rotAbout(this.up, this.dir, mv.roll);
        if (P.arriveLevel) this.rollVel = 0;
        this.move = null;
        this.carry = [0, 0, 0];
        u = this.track.marks[mv.to].u;
        this.startHold(mv.to);
        off = [0, 0, 0];
        const m = this.track.marks[mv.to];
        // a stop is held until go(); the end without a stop ends the tour at once
        if (m.stop) this.events.push({ type: 'stop', stop: m.stop });
        else if (this.holds.indexOf(mv.to) === this.holds.length - 1) this.end();
      }
    } else {
      if (!this.paused) this.holdT += dt;
      u = this.track.marks[this.at].u;
      off = this.offsetNow();
    }
    this.uNow = u;
    return this.pose(u, off, dt);
  }

  /**
   * The roll (rad, about the view) the current move would arrive with against the level of the stop's view:
   * the move flown ahead on a copy of the pilot at 60 fps. 0 for a steep arrival view (no level there, and
   * the hold does not level it either).
   */
  private arrivalRoll(): number {
    const mv = this.move;
    if (!mv) return 0;
    const sim = Object.assign(Object.create(Object.getPrototypeOf(this)) as CinemaPilot, this);
    (sim as unknown as { events: CinemaEvent[] }).events = [];
    sim.move = { ...mv, roll: 0 };
    sim.paused = false;
    const steps = Math.ceil((mv.T / Math.max(0.05, Math.min(this.rate, this.speedFactor))) * 60) + 120;
    for (let i = 0; i < steps && sim.move; i++) sim.update(1 / 60);
    const d = sim.dir, up = sim.up;
    if (sim.move || !d || !up || Math.abs(d[1]) >= 0.8) return 0;
    const lv = levelUp(d);
    if (!lv) return 0;
    // signed angle up → lv about d
    const cx = up[1] * lv[2] - up[2] * lv[1], cy = up[2] * lv[0] - up[0] * lv[2], cz = up[0] * lv[1] - up[1] * lv[0];
    return Math.atan2(cx * d[0] + cy * d[1] + cz * d[2], up[0] * lv[0] + up[1] * lv[1] + up[2] * lv[2]);
  }

  /** Whether the current move's track turns away from the target `look` by more than BACK_ANGLE during the final pan. */
  private looksBack(look: V3): boolean {
    const mv = this.move;
    if (!mv) return false;
    for (let k = 0; k <= 40; k++) {
      const u = mv.ua + this.dist(mv, mv.T - mv.Tb * (1 - k / 40)), p = this.pointAt(u, [0, 0, 0]);
      const a = this.aheadDir(u, p), b = norm3(sub(look, p));
      if (Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]))) > BACK_ANGLE) return true;
    }
    return false;
  }

  /**
   * The final pan of a move that looks back (Move.back), blend w of 1: the view of the last frame, carried along
   * with the track's own turn (less and less), then turned on toward the target by this frame's share of what is
   * left. Arrives exactly like the plain blend, always by the short way from where the camera looks now.
   */
  private steerPan(ahead: V3, toB: V3, w: number): V3 {
    const last = this.pan;
    if (!last) { this.pan = { v: ahead, ahead, w: 0 }; return this.steerPan(ahead, toB, w); }
    let v = last.v;
    const a = last.ahead, x: V3 = [a[1] * ahead[2] - a[2] * ahead[1], a[2] * ahead[0] - a[0] * ahead[2], a[0] * ahead[1] - a[1] * ahead[0]];
    const s = Math.hypot(x[0], x[1], x[2]);
    if (s > 1e-9) v = rotate(v, [x[0] / s, x[1] / s, x[2] / s], Math.atan2(s, a[0] * ahead[0] + a[1] * ahead[1] + a[2] * ahead[2]) * (1 - w));
    v = norm3(slerp(v, toB, last.w >= 1 ? 1 : Math.min(1, Math.max(0, (w - last.w) / (1 - last.w)))));
    this.pan = { v, ahead, w };
    return v;
  }

  /** The pose at the start (for the opening teleport). */
  startPose(): CinemaPose { return this.pose(this.track.marks[0].u, [0, 0, 0], 0); }

  // ───────────────────────────── internals ─────────────────────────────

  private dist(m: Move, t: number): number {
    const { c, ta, tc, td } = m;
    if (t <= ta) return c * (t / 2 - (ta / (2 * Math.PI)) * Math.sin((Math.PI * t) / ta));
    if (t <= ta + tc) return (c * ta) / 2 + c * (t - ta);
    const x = Math.min(td, t - ta - tc);
    return (c * ta) / 2 + c * tc + c * (x / 2 + (td / (2 * Math.PI)) * Math.sin((Math.PI * x) / td));
  }

  private startHold(k: number): void {
    this.at = k;
    this.holdT = 0;
    const t = this.track, m = t.marks[k];
    const p = this.pointAt(m.u, [0, 0, 0]);
    const d = this.dir ? [...this.dir] as V3 : this.aheadDir(m.u, p);
    const look = m.look ? norm3(sub(m.look, p)) : d;
    this.holdDir = look;
    // push in only as far as the space ahead is free
    const sc = this.scaleAt(m.u);
    let push = this.P.pushIn * sc;
    while (push > 0.05 * sc) {
      const q = [p[0] + look[0] * push * 1.5, p[1] + look[1] * push * 1.5, p[2] + look[2] * push * 1.5];
      if (this.free(q[0], q[1], q[2]) > this.P.radius * sc * 2) break;
      push *= 0.5;
    }
    this.push = push > 0.05 * sc ? push : 0;
  }

  private offsetNow(): V3 {
    const t = this.holdT, g = (1 - Math.exp(-t / this.P.pushTau)) * (t >= 1.5 ? 1 : smoother(t / 1.5));
    const d = this.holdDir, k = this.push * g;
    return [d[0] * k, d[1] * k, d[2] * k];
  }

  /** Track index of optical length u (binary search). */
  private index(u: number): number {
    const U = this.track.u;
    let lo = 0, hi = this.track.count - 1;
    if (u <= U[0]) return 0;
    if (u >= U[hi]) return hi - 1 < 0 ? 0 : hi - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (U[mid] <= u) lo = mid; else hi = mid; }
    return lo;
  }

  private pointAt(u: number, out: V3): V3 {
    const t = this.track, n = t.count;
    if (n === 1) { out[0] = t.pos[0]; out[1] = t.pos[1]; out[2] = t.pos[2]; return out; }
    const U = t.u[n - 1];
    if (u > U) {
      // past the end: on along the end direction
      const k = (n - 1) * 3, sc = t.scale[n - 1];
      out[0] = t.pos[k] + t.endDir[0] * (u - U) * sc; out[1] = t.pos[k + 1] + t.endDir[1] * (u - U) * sc; out[2] = t.pos[k + 2] + t.endDir[2] * (u - U) * sc;
      return out;
    }
    const i = this.index(u);
    return this.lerp(i, this.within(i, u), out);
  }

  /** Position at fraction w (of optical length) of segment i. */
  private lerp(i: number, w: number, out: V3): V3 {
    const t = this.track;
    // the size grows exponentially along the segment and the camera moves at its current size
    const r = t.scale[i + 1] / t.scale[i];
    const f = Math.abs(r - 1) > 1e-6 ? (Math.pow(r, w) - 1) / (r - 1) : w;
    const a = i * 3, b = a + 3;
    out[0] = t.pos[a] + (t.pos[b] - t.pos[a]) * f;
    out[1] = t.pos[a + 1] + (t.pos[b + 1] - t.pos[a + 1]) * f;
    out[2] = t.pos[a + 2] + (t.pos[b + 2] - t.pos[a + 2]) * f;
    return out;
  }

  private scaleAt(u: number): number {
    const t = this.track;
    if (t.count === 1) return t.scale[0];
    const i = this.index(Math.min(u, t.u[t.count - 1])), w = this.within(i, Math.min(u, t.u[t.count - 1]));
    return Math.exp(Math.log(t.scale[i]) + (Math.log(t.scale[i + 1]) - Math.log(t.scale[i])) * w);
  }

  /**
   * Fraction (in optical length) of segment i at paced length u: the pace is linear along the segment, so u
   * is quadratic in the fraction x — pa·L·x + (pb − pa)·L·x²/2 = u − u[i] with L = 2Δu / (pa + pb).
   */
  private within(i: number, u: number): number {
    const t = this.track, du = t.u[i + 1] - t.u[i];
    if (!(du > 0)) return 0;
    const e = Math.min(du, Math.max(0, u - t.u[i]));
    const pa = t.pace[i], pb = t.pace[i + 1], L = (2 * du) / (pa + pb);
    const A = ((pb - pa) * L) / 2, B = pa * L;
    const x = (2 * e) / (B + Math.sqrt(Math.max(0, B * B + 4 * A * e)));
    return Math.min(1, Math.max(0, x));
  }

  /** Optical length (unpaced) at paced length u; past the end the two run on together. */
  private optAt(u: number): number {
    const t = this.track, n = t.count, U = t.u[n - 1];
    if (n === 1) return u;
    if (u >= U) return t.opt[n - 1] + (u - U);
    const i = this.index(u), w = this.within(i, u);
    return t.opt[i] + (t.opt[i + 1] - t.opt[i]) * w;
  }

  /** Position at optical length o (unpaced); past the end on along the end direction. */
  private pointAtOpt(o: number, out: V3): V3 {
    const t = this.track, n = t.count, O = t.opt;
    if (n === 1 || o > O[n - 1]) {
      const k = (n - 1) * 3, sc = t.scale[n - 1], e = n === 1 ? 0 : o - O[n - 1];
      out[0] = t.pos[k] + t.endDir[0] * e * sc; out[1] = t.pos[k + 1] + t.endDir[1] * e * sc; out[2] = t.pos[k + 2] + t.endDir[2] * e * sc;
      return out;
    }
    let lo = 0, hi = n - 1;
    if (o <= O[0]) hi = 1;
    else while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (O[mid] <= o) lo = mid; else hi = mid; }
    const du = O[hi] - O[lo];
    return this.lerp(lo, du > 0 ? Math.min(1, Math.max(0, (o - O[lo]) / du)) : 0, out);
  }

  /** Along the track: the mean direction to the points 3–5 sizes ahead (optical length, not paced). */
  private aheadDir(u: number, p: V3): V3 {
    const a = this.P.ahead, q: V3 = [0, 0, 0], d: V3 = [0, 0, 0], o = this.optAt(u);
    for (const k of [a - 1, a, a + 1]) {
      this.pointAtOpt(o + k, q);
      const v = norm3(sub(q, p));
      d[0] += v[0]; d[1] += v[1]; d[2] += v[2];
    }
    if (Math.hypot(d[0], d[1], d[2]) < 1e-9) return [...this.track.endDir] as V3;
    return norm3(d);
  }

  private pose(u: number, off: V3, dt: number): CinemaPose {
    const t = this.track, P = this.P;
    const p = this.pointAt(u, [0, 0, 0]);
    p[0] += off[0]; p[1] += off[1]; p[2] += off[2];
    const sc = this.scaleAt(u);
    // ── view: along the track, the stop targets faded in / out
    let want: V3;
    const mv = this.move;
    if (!mv) {
      const m = t.marks[this.at];
      want = m.look ? norm3(sub(m.look, p)) : this.dir ? [...this.dir] as V3 : this.aheadDir(u, p);
    } else {
      const b = t.marks[mv.to], dep = this.departDir;
      const toB = b.look ? norm3(sub(b.look, p)) : null;
      if (toB && dep && mv.direct) {
        // two framed views close together: one pan from the first to the second (no glance down the track)
        want = slerp(dep, toB, smoother(this.tau / mv.T));
      } else {
        want = this.aheadDir(u, p);
        if (dep) {
          const w = 1 - smoother(this.tau / Math.max(1e-6, mv.Ta));
          if (w > 0) want = slerp(want, dep, w);
        }
        if (toB) {
          const w = smoother((this.tau - (mv.T - mv.Tb)) / Math.max(1e-6, mv.Tb));
          if (w > 0) want = mv.back ? this.steerPan(want, toB, w) : slerp(want, toB, w);
        }
      }
    }
    // light damping (sampling jitter only)
    let d: V3;
    if (!this.dir || !(dt > 0)) d = want;
    else d = norm3(slerp(this.dir, want, 1 - Math.exp(-dt / P.viewTau)));
    this.dir = d;
    // ── up: transported along, eased toward level where the view is not steep
    let up = this.up;
    if (!up) up = levelUp(d) ?? [0, 0, -1];
    const k = up[0] * d[0] + up[1] * d[1] + up[2] * d[2];
    let ux = up[0] - k * d[0], uy = up[1] - k * d[1], uz = up[2] - k * d[2];
    const ul = Math.hypot(ux, uy, uz);
    if (ul < 1e-6) { const l = levelUp(d) ?? [0, 0, -1]; ux = l[0]; uy = l[1]; uz = l[2]; } else { ux /= ul; uy /= ul; uz /= ul; }
    const steep = Math.abs(d[1]);
    const lv = levelUp(d);
    if (dt > 0) {
      // the roll rate eases toward ang / levelTau (≤ levelRate, none where the view is steep): it speeds up
      // and settles smoothly, never a constant-rate swing that starts and stops at once
      let ang = 0;
      if (lv && steep < 0.8) {
        const cx = uy * lv[2] - uz * lv[1], cy = uz * lv[0] - ux * lv[2], cz = ux * lv[1] - uy * lv[0];
        ang = Math.atan2(cx * d[0] + cy * d[1] + cz * d[2], ux * lv[0] + uy * lv[1] + uz * lv[2]);
      }
      const target = Math.max(-P.levelRate, Math.min(P.levelRate, ang / P.levelTau)) * (lv && steep < 0.8 ? 1 - steep / 0.8 : 0);
      this.rollVel += (target - this.rollVel) * (1 - Math.exp(-dt / P.levelRamp));
      // fading out before a stop (levelEnd): no turn is left to cut off there
      const le = mv && P.arriveLevel ? Math.min(P.levelEnd, mv.T / 2) : 0;
      const fade = le > 0 && mv ? 1 - smoother((this.tau - (mv.T - le)) / le) : 1;
      let step = this.rollVel * fade * dt;
      if (ang !== 0 && Math.sign(step) === Math.sign(ang) && Math.abs(step) > Math.abs(ang)) step = ang;
      if (step !== 0) {
        const c = Math.cos(step), s = Math.sin(step);
        const fx = d[1] * uz - d[2] * uy, fy = d[2] * ux - d[0] * uz, fz = d[0] * uy - d[1] * ux;
        ux = ux * c + fx * s; uy = uy * c + fy * s; uz = uz * c + fz * s;
      }
    }
    this.up = [ux, uy, uz];
    // the move's extra roll (arriveLevel): on the output only, the state flies on as planned
    if (mv && mv.roll !== 0) {
      const th = mv.roll * smoother(this.tau / Math.max(1e-6, mv.T));
      const c = Math.cos(th), s = Math.sin(th);
      const fx = d[1] * uz - d[2] * uy, fy = d[2] * ux - d[0] * uz, fz = d[0] * uy - d[1] * ux;
      ux = ux * c + fx * s; uy = uy * c + fy * s; uz = uz * c + fz * s;
    }
    // ── yaw / pitch / roll (three.js 'YXZ', as FlightModel)
    const pitch = Math.asin(Math.max(-1, Math.min(1, d[1])));
    if (Math.hypot(d[0], d[2]) > 1e-4) this.yaw = Math.atan2(-d[0], -d[2]);
    const yaw = this.yaw;
    const sy = Math.sin(yaw), cy = Math.cos(yaw), sp = Math.sin(pitch), cp = Math.cos(pitch);
    const u0x = sp * sy, u0y = cp, u0z = sp * cy, rx = cy, rz = -sy;
    const roll = Math.atan2(-(ux * rx + uz * rz), ux * u0x + uy * u0y + uz * u0z);
    return { pos: p, yaw, pitch, roll, scale: sc };
  }
}

/** v rotated by angle a about the unit axis k (any v: Rodrigues). */
function rotate(v: V3, k: V3, a: number): V3 {
  const c = Math.cos(a), s = Math.sin(a), kv = (k[0] * v[0] + k[1] * v[1] + k[2] * v[2]) * (1 - c);
  return [
    v[0] * c + (k[1] * v[2] - k[2] * v[1]) * s + k[0] * kv,
    v[1] * c + (k[2] * v[0] - k[0] * v[2]) * s + k[1] * kv,
    v[2] * c + (k[0] * v[1] - k[1] * v[0]) * s + k[2] * kv,
  ];
}

/** v rotated by angle a about the unit axis k (v ⟂ k: the up about the view). */
function rotAbout(v: V3, k: V3, a: number): V3 {
  const c = Math.cos(a), s = Math.sin(a);
  const fx = k[1] * v[2] - k[2] * v[1], fy = k[2] * v[0] - k[0] * v[2], fz = k[0] * v[1] - k[1] * v[0];
  return [v[0] * c + fx * s, v[1] * c + fy * s, v[2] * c + fz * s];
}

/** World up minus its component along d (null where d is vertical). */
function levelUp(d: V3): V3 | null {
  const lx = -d[1] * d[0], ly = 1 - d[1] * d[1], lz = -d[1] * d[2];
  const l = Math.hypot(lx, ly, lz);
  return l > 1e-6 ? [lx / l, ly / l, lz / l] : null;
}

/** Unit-vector slerp a → b by w (through a perpendicular when opposite). */
export function slerp(a: V3, b: V3, w: number): V3 {
  const dot = Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
  const ang = Math.acos(dot);
  if (ang < 1e-6) return [b[0], b[1], b[2]];
  const s = Math.sin(ang);
  if (s < 1e-6) {
    // opposite: turn through the horizontal perpendicular
    let px = -a[2], pz = a[0];
    const l = Math.hypot(px, pz) || 1;
    px /= l; pz /= l;
    const t = ang * w;
    return [a[0] * Math.cos(t) + px * Math.sin(t), a[1] * Math.cos(t), a[2] * Math.cos(t) + pz * Math.sin(t)];
  }
  const ka = Math.sin((1 - w) * ang) / s, kb = Math.sin(w * ang) / s;
  return [a[0] * ka + b[0] * kb, a[1] * ka + b[1] * kb, a[2] * ka + b[2] * kb];
}
