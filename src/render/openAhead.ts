/**
 * «A larger cavity ahead» for the headlamp (Lighting, LIGHT.open*). The lamp is set to the nearest wall, so from a
 * narrow place — the ileocaecal valve, the glottis, the pylorus — the large cavity behind the opening was black, and
 * the camera flew into the dark until the exposure caught up. Pure: `free` is the clearance (m) at a point.
 */
type Free = (x: number, y: number, z: number) => number;

/**
 * How far ahead (observer sizes) and in how many steps at most the view axis is followed; the shortest step (sizes):
 * where the axis grazes a wall the clearance says nothing, and a step of a whole size jumped over a thin one, into the
 * next loop of the gut or out of the body.
 */
export const OPEN_AHEAD = { sizes: 26, steps: 40, step: 0.25 };

/** How many times wider the space gets behind the narrowing ahead (≥ 1), and the distance (m) to the end of that narrowing. */
export interface OpenAhead { ratio: number; at: number }

/**
 * How much wider the space gets on the view axis ahead of p: the largest clearance behind a narrowing over the
 * narrowest one before it (≥ 1; a narrowing below one observer size counts as one size, so the folds and bends of
 * a tube as wide as the observer say nothing). Only through free space: a wall across the axis ends the search.
 * The narrowing ends where the space is a quarter wider than its narrowest place: in an even tube that place alone
 * jumps from one query to the next.
 */
export function openAhead(free: Free, p: ArrayLike<number>, d: ArrayLike<number>, scale: number, out: OpenAhead = { ratio: 1, at: 0 }): OpenAhead {
  const march = openAheadMarch(free, p, d, scale, out);
  while (!march.next().done);
  return out;
}

/** The same in single clearance queries (one per next()), for a few of them a frame; `out` is written at the end. */
export function* openAheadMarch(free: Free, p: ArrayLike<number>, d: ArrayLike<number>, scale: number, out: OpenAhead): Generator<void, void> {
  let f = free(p[0], p[1], p[2]), narrow = Math.max(f, scale), ratio = 1, t = narrow, tn = narrow, at = narrow;
  yield;
  for (let i = 0; i < OPEN_AHEAD.steps && t <= OPEN_AHEAD.sizes * scale; i++) {
    f = free(p[0] + d[0] * t, p[1] + d[1] * t, p[2] + d[2] * t);
    if (!(f > 0.05 * scale)) break;
    yield;
    if (f / narrow > ratio) { ratio = f / narrow; at = tn; }
    const w = Math.max(f, scale);
    if (w < narrow) narrow = w;
    if (w <= 1.25 * narrow) tn = t;
    t += Math.max(f, OPEN_AHEAD.step * scale);
  }
  out.ratio = ratio;
  out.at = at;
}
