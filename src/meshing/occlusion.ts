/**
 * Which cavities can the camera see into? (LodManager "Occlusion".)
 *
 * The anatomy is opaque except for its lumens: seen from outside, the skin hides everything but what
 * shows through the openings (nostrils, mouth, ear canals, eyes, anus); seen from inside a lumen, its
 * walls hide everything but the lumen itself, the lumens it opens into (portals: the pharynx, the
 * eardrum, the heart valves…) and, through an opening, the outside.
 *
 * Openings (lumen ∩ the region OPEN_DEPTH outside the hull — lumens open by starting a few mm
 * outside the skin) and portals (lumen A ∩ lumen B) are found by box subdivision with interval
 * culling (cull.ts) and kept as a few sample points; the searches are resumable and run in small
 * time slices (prepare()). From inside a lumen, a portal / opening counts as visible when the
 * straight segment from the camera to one of its points stays inside the lumens of its component
 * (sphere tracing) — then the systems behind it (recursively) and / or the outside are visible too.
 * Undecided searches count as visible, so the result over-estimates what can be seen rather than
 * under-estimates it (up to the sampling of the portals).
 *
 * The searches take ≈0.3–0.7 s of CPU on the full anatomy: LodManager runs them in the occlusion
 * worker (occlusion.worker.ts) and imports the results (importContacts); prepare() time-slices them
 * on the main thread only when no worker is available.
 */
import type { Box, CNode, V3 } from '../sdf/types';
import { INF_BOX } from '../sdf/types';
import { evalD } from '../sdf/evalScalar';
import { atLeast } from '../sdf/bounds';
import { cull, EMPTY, FULL } from './cull';

/** Subdivision budget per contact search, smallest box (m), points kept per contact. */
const CONTACT_BOXES = 6000;
const CONTACT_MIN_BOX = 0.002;
const CONTACT_POINTS = 8;
/** An opening must reach this far outside the hull (lumen openings start 3–5 mm outside the skin). */
const OPEN_DEPTH = 0.0015;
/** Sight test: max steps (beyond: assume visible). */
const SIGHT_STEPS = 300;

export interface CavityView {
  /** Lumen systems (indices) the camera may see. */
  systems: number[];
  /** The outside of the body may be visible (through an opening). */
  outside: boolean;
}

/**
 * Resumable search for sample points where the field x is negative, by subdividing a box.
 * result: the points (≤ CONTACT_POINTS, spread over the contact region; [] = no contact) or null
 * (undecided within the box budget).
 */
export class ContactSearch {
  done = false;
  result: V3[] | null = null;
  /** Boxes visited so far (statistics). */
  get visited(): number {
    return this.boxes;
  }
  private readonly stack: Box[];
  private readonly pts: V3[] = [];
  private boxes = 0;

  constructor(private readonly x: CNode, bb: Box, clamp: Box) {
    this.stack = [[
      Math.max(bb[0], clamp[0]), Math.max(bb[1], clamp[1]), Math.max(bb[2], clamp[2]),
      Math.min(bb[3], clamp[3]), Math.min(bb[4], clamp[4]), Math.min(bb[5], clamp[5]),
    ]];
  }

  /** Work until the search is done or performance.now() passes `deadline`. */
  run(deadline = Infinity): boolean {
    const { stack, pts, x } = this;
    let k = 0;
    while (!this.done) {
      if (!stack.length) return this.finish(thin(pts));
      if ((++k & 15) === 0 && performance.now() > deadline) return false;
      const b = stack.pop()!;
      if (!(b[3] > b[0] && b[4] > b[1] && b[5] > b[2])) continue;
      if (++this.boxes > CONTACT_BOXES) return this.finish(pts.length ? thin(pts) : null);
      const r = cull(x, b, 0);
      if (r === EMPTY) continue;
      const ex = b[3] - b[0], ey = b[4] - b[1], ez = b[5] - b[2];
      const e = Math.max(ex, ey, ez);
      if (r === FULL || e < CONTACT_MIN_BOX) {
        const c: V3 = [(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2];
        if (r === FULL || evalD(x, c[0], c[1], c[2]) < 0) pts.push(c);
        continue;
      }
      const a = e === ex ? 0 : e === ey ? 1 : 2, mid = (b[a] + b[a + 3]) / 2;
      const l = b.slice() as Box, h = b.slice() as Box;
      l[a + 3] = mid;
      h[a] = mid;
      stack.push(l, h);
    }
    return true;
  }

  /** Mark the search done with a result computed elsewhere (the occlusion worker). */
  finish(r: V3[] | null): boolean {
    this.result = r;
    this.done = true;
    this.stack.length = 0;
    return true;
  }
}

/** Results of all contact searches of a Cavities (transferable between threads). */
export interface ContactResults {
  /** Per system: opening points ([] = closed, null = undecided). */
  openings: (V3[] | null)[];
  /** Portal searches: [key i·4096 + j, points]. */
  portals: [number, V3[] | null][];
}

/** Keep at most CONTACT_POINTS points: greedy farthest-point sampling. */
function thin(pts: V3[]): V3[] {
  if (pts.length <= CONTACT_POINTS) return pts;
  const out: V3[] = [pts[0]];
  const d = pts.map((p) => dist2(p, pts[0]));
  while (out.length < CONTACT_POINTS) {
    let bi = 0;
    for (let i = 1; i < pts.length; i++) if (d[i] > d[bi]) bi = i;
    if (d[bi] <= 0) break;
    out.push(pts[bi]);
    for (let i = 0; i < pts.length; i++) d[i] = Math.min(d[i], dist2(pts[i], pts[bi]));
  }
  return out;
}

const dist2 = (a: V3, b: V3): number => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;

const overlap = (a: Box, b: Box): boolean =>
  a[0] <= b[3] && b[0] <= a[3] && a[1] <= b[4] && b[1] <= a[4] && a[2] <= b[5] && b[2] <= a[5];

const unionBox = (bs: Box[]): Box => {
  const b: Box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (const x of bs) for (let a = 0; a < 3; a++) { b[a] = Math.min(b[a], x[a]); b[a + 3] = Math.max(b[a + 3], x[a + 3]); }
  return b;
};

export class Cavities {
  /** Per system: opening search. */
  private readonly openings: ContactSearch[];
  /** Portal searches of system pairs of a component with overlapping boxes, key i·4096 + j (i < j). */
  private readonly portals = new Map<number, ContactSearch>();
  private readonly queue: ContactSearch[];
  /** Union of the lumens of each component (sight tests). */
  private readonly compTrees: CNode[];
  /** The outside of the body (−hull). */
  private readonly outside: CNode;

  constructor(
    hull: CNode,
    private readonly systems: readonly CNode[],
    /** Component of each system (0…; systems of different components never touch). */
    private readonly comp: readonly number[],
    clamp: Box,
  ) {
    this.outside = { op: 'neg', ch: hull, bb: INF_BOX };
    // outside = the hull offset by OPEN_DEPTH, complemented
    const out: CNode = { op: 'neg', ch: { op: 'offset', ch: hull, r: OPEN_DEPTH, bb: INF_BOX }, bb: INF_BOX };
    this.openings = systems.map((s) => new ContactSearch({ op: 'inter', ch: [s, out], k: 0, bb: s.bb }, s.bb, clamp));
    for (let i = 0; i < systems.length; i++)
      for (let j = i + 1; j < systems.length; j++) {
        const a = systems[i], b = systems[j];
        if (comp[i] !== comp[j] || !overlap(a.bb, b.bb)) continue;
        const bb: Box = [
          Math.max(a.bb[0], b.bb[0]), Math.max(a.bb[1], b.bb[1]), Math.max(a.bb[2], b.bb[2]),
          Math.min(a.bb[3], b.bb[3]), Math.min(a.bb[4], b.bb[4]), Math.min(a.bb[5], b.bb[5]),
        ];
        this.portals.set(i * 4096 + j, new ContactSearch({ op: 'inter', ch: [a, b], k: 0, bb }, bb, clamp));
      }
    this.queue = [...this.openings, ...this.portals.values()];
    const nComp = Math.max(-1, ...comp) + 1;
    this.compTrees = [];
    for (let k = 0; k < nComp; k++) {
      const roots = systems.filter((_, i) => comp[i] === k);
      this.compTrees.push(roots.length === 1 ? roots[0] : { op: 'union', ch: roots, k: 0, bb: unionBox(roots.map((r) => r.bb)) });
    }
  }

  /** All openings and portals are known. */
  get ready(): boolean {
    return this.queue.length === 0;
  }

  /** Results of the finished searches (call when ready). */
  exportContacts(): ContactResults {
    return {
      openings: this.openings.map((s) => (s.done ? s.result : null)),
      portals: [...this.portals].map(([k, s]) => [k, s.done ? s.result : null]),
    };
  }

  /** Take the results of the same searches run elsewhere (same hull / systems / components). */
  importContacts(r: ContactResults): void {
    r.openings.forEach((o, i) => this.openings[i]?.finish(o));
    for (const [k, p] of r.portals) this.portals.get(k)?.finish(p);
    this.queue.length = 0;
  }

  /**
   * Free space seen from a camera in the lumen components `comps` (negative inside): the union of
   * their lumens, plus the outside of the body (−hull) when an opening is in sight, plus `clear`
   * (transparent solids the eye sees through: the glass layer — eardrum, cornea, lens, valves).
   */
  freeField(comps: readonly number[], outside: boolean, clear: CNode | null = null): CNode {
    const parts = [...new Set(comps)].map((k) => this.compTrees[k]).filter((t): t is CNode => !!t);
    if (outside) parts.push(this.outside);
    if (clear) parts.push(clear);
    return parts.length === 1 ? parts[0] : { op: 'union', ch: parts, k: 0, bb: unionBox(parts.map((p) => p.bb)) };
  }

  /** Advance the searches until `deadline` (performance.now() ms); true when everything is known. */
  prepare(deadline: number): boolean {
    while (this.queue.length) {
      if (!this.queue[0].run(deadline)) return false;
      this.queue.shift();
    }
    return true;
  }

  /** Opening points of system i ([] = closed, null = undecided or not searched yet). */
  opening(i: number): V3[] | null {
    const s = this.openings[i];
    return s.done ? s.result : null;
  }

  /** The system has an opening to the outside (undecided counts as open). */
  isOpen(i: number): boolean {
    const o = this.opening(i);
    return o === null || o.length > 0;
  }

  /** Contact points of systems i and j ([] = none, null = undecided / not searched yet). */
  portal(i: number, j: number): V3[] | null {
    if (i > j) [i, j] = [j, i];
    if (this.comp[i] !== this.comp[j]) return [];
    const s = this.portals.get(i * 4096 + j);
    if (!s) return [];
    return s.done ? s.result : null;
  }

  /** Lumen systems whose lumen contains c (cheap static bounds settle the far ones). */
  ownAt(c: V3): number[] {
    const out: number[] = [];
    for (let i = 0; i < this.systems.length; i++) {
      const s = this.systems[i];
      if (atLeast(s, c[0], c[1], c[2], 0)) continue;
      if (evalD(s, c[0], c[1], c[2]) < 0) out.push(i);
    }
    return out;
  }

  /** Sorted lumen components of the systems `own`. */
  compsOf(own: readonly number[]): number[] {
    return [...new Set(own.map((i) => this.comp[i]))].sort((a, b) => a - b);
  }

  /** Systems of the components that have an opening (what the outside can see into). */
  openSystems(): number[] {
    const open = new Set<number>();
    for (let i = 0; i < this.systems.length; i++) if (this.isOpen(i)) open.add(this.comp[i]);
    return this.systems.map((_, i) => i).filter((i) => open.has(this.comp[i]));
  }

  /**
   * What a camera at c inside the lumen systems `own` can see: those systems, the systems behind
   * portals in its line of sight (recursively) and whether an opening is in sight. `step` is the
   * smallest marching step (m), about a quarter of the observer size; contacts closer than `near`
   * count as visible.
   * `slack` (m): the answer holds for every camera position within `slack` of c (the free fields are
   * 1-Lipschitz: a segment from c' within slack of c that stays free is within tolerance + slack of
   * the free region along the segment from c) — the occlusion worker answers for where the camera
   * will be when the answer arrives. The caller adds `slack` to `near`.
   */
  fromLumen(c: V3, own: readonly number[], step: number, near: number, slack = 0): CavityView {
    const seen = new Set(own);
    const queue = [...own];
    let outside = false;
    const near2 = near * near;
    // a contact within `near` counts as visible whatever the line of sight (sampling safety)
    const sight = (pts: V3[] | null, k: number): boolean =>
      pts === null || pts.some((p) => dist2(c, p) < near2 || this.sight(c, p, step, this.compTrees[k], slack));
    while (queue.length) {
      const s = queue.shift()!;
      const k = this.comp[s];
      if (!outside && this.isOpen(s) && sight(this.opening(s), k)) outside = true;
      for (let t = 0; t < this.systems.length; t++) {
        if (seen.has(t) || this.comp[t] !== k) continue;
        const p = this.portal(s, t);
        if (p !== null && !p.length) continue;
        if (sight(p, k)) {
          seen.add(t);
          queue.push(t);
        }
      }
    }
    return { systems: [...seen].sort((a, b) => a - b), outside };
  }

  /** The segment c → p stays inside the field (sphere tracing; tolerance ¾ step + slack). */
  sight(c: V3, p: V3, step: number, field: CNode, slack = 0): boolean {
    const dx = p[0] - c[0], dy = p[1] - c[1], dz = p[2] - c[2];
    const L = Math.hypot(dx, dy, dz);
    if (!(L > 0)) return true;
    const tol = 0.75 * step + slack;
    let t = 0;
    for (let k = 0; k < SIGHT_STEPS; k++) {
      if (t >= L) return true;
      const f = t / L;
      const d = evalD(field, c[0] + dx * f, c[1] + dy * f, c[2] + dz * f);
      if (d > tol) return false;
      t += Math.max(-d, step);
    }
    return true;
  }
}
