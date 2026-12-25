/**
 * Blood cells floating in blood-filled lumens (vessels, heart chambers): red cells, with a platelet
 * for every ~20 of them and a white cell for every ~600.
 *
 * The cells sit on a jittered lattice that is translated by the accumulated flow displacement
 * (so every cell moves continuously — no jumps when crossing lattice cells), drift slightly and
 * tumble. The flow axis is estimated from the lumen SDF around the observer (the direction in
 * which the lumen stays deepest ≈ along the vessel). Cells are validated against the lumen SDF
 * (round-robin, time-budgeted) and fade in/out at the lumen boundary and at the region edge.
 * Cells drift around the observer, not through the lens: near ones are pushed outwards.
 */
import type { V3 } from '../sdf/types';
import type { Info } from '../sdf/evalScalar';
import type { TissueDef } from '../anatomy/types';
import type { LumenQuery } from './surface';
import { hash4, Rng, unitVector } from './random';

/** What floats in a lattice cell. */
export const BLOOD_KIND = { RBC: 0, PLATELET: 1, LEUKOCYTE: 2 } as const;
/** Share of the lattice cells holding a platelet / a white cell (in life ≈ 1 : 18 and ≈ 1 : 700 to the red cells). */
export const PLATELET_SHARE = 0.055;
export const LEUKOCYTE_SHARE = 0.0018;

export interface BloodWriter {
  /**
   * Write one instance: kind, world position, distance to the camera, rotation columns (9), relative
   * size, tint, visibility 0..1, three random numbers of the cell.
   */
  (kind: number, x: number, y: number, z: number, dist: number, rot: Float32Array | number[], scale: number, tint: number, f: number, r1: number, r2: number, r3: number): boolean;
}

interface Cell {
  ok: boolean; t: number; f: number; seen: number;
  kind: number;
  /** Constant random numbers: place in the lattice cell (3), phase, spin axis (3), spin rate, spin phase, rotation (4), size, tint, 3 seeds. */
  r: Float32Array;
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export class BloodField {
  /** Accumulated flow displacement (world, metres). */
  readonly offset: V3 = [0, 0, 0];
  /** Unit flow direction. */
  readonly axis: V3 = [0, 0, 1];
  /** Observer currently inside a blood-filled lumen. */
  inBlood = false;
  /** Smoothed 0..1 presence (fades the whole field in/out). */
  presence = 0;
  checks = 0;

  private cells = new Map<number, Cell>();
  private checkTimer = 0;
  private axisTimer = 0;
  private sweep = 0;
  private readonly info: Info = { d: 0, tid: 0, lid: 0 };
  private readonly rot = new Float32Array(9);
  private queue: [number, number, number, number][] = [];

  /** Relative flow speed in the lumen with this lining tissue / label (1 = steady; physio sets it). */
  flowOf: ((tid: number, lid: number) => number) | null = null;

  constructor(private readonly lumens: LumenQuery | null, private readonly tissues: TissueDef[]) {}

  private isBlood(tid: number): boolean {
    return this.tissues[tid]?.micro === 'rbc';
  }

  reset(): void {
    this.cells.clear();
    this.presence = 0;
  }

  /** Per frame: lumen detection, flow axis, flow displacement. */
  step(cam: V3, s: number, dt: number): void {
    const L = this.lumens;
    if (!L) { this.inBlood = false; return; }
    this.checkTimer -= dt;
    if (this.checkTimer <= 0) {
      this.checkTimer = 0.2;
      L.lumenInfo(cam[0], cam[1], cam[2], this.info);
      this.inBlood = this.info.d < 0 && this.isBlood(this.info.tid);
    }
    const target = this.inBlood ? 1 : 0;
    this.presence += (target - this.presence) * (1 - Math.exp(-dt * 4));
    if (!this.inBlood && this.presence < 0.01) { this.presence = 0; return; }

    this.axisTimer -= dt;
    if (this.axisTimer <= 0 && this.inBlood) {
      this.axisTimer = 0.5;
      this.estimateAxis(L, cam, s);
    }
    // flow speed ∝ observer size (followable at every scale)
    // (physiology animation: pulsatile in the arteries and ventricles, see physio bloodFlow)
    const v = 2.2 * s * dt * (this.flowOf ? this.flowOf(this.info.tid, this.info.lid) : 1);
    this.offset[0] += this.axis[0] * v; this.offset[1] += this.axis[1] * v; this.offset[2] += this.axis[2] * v;
  }

  private estimateAxis(L: LumenQuery, cam: V3, s: number): void {
    const d0 = L.lumenD(cam[0], cam[1], cam[2]);
    const r = Math.max(Math.min(Math.abs(d0) * 3, s * 30), s * 2);
    // gradient of the lumen SDF (towards the wall)
    const e = Math.max(Math.abs(d0) * 0.2, s * 0.2);
    const gx = L.lumenD(cam[0] + e, cam[1], cam[2]) - L.lumenD(cam[0] - e, cam[1], cam[2]);
    const gy = L.lumenD(cam[0], cam[1] + e, cam[2]) - L.lumenD(cam[0], cam[1] - e, cam[2]);
    const gz = L.lumenD(cam[0], cam[1], cam[2] + e) - L.lumenD(cam[0], cam[1], cam[2] - e);
    const gl = Math.hypot(gx, gy, gz);
    let g: V3 = gl > 0 ? [gx / gl, gy / gl, gz / gl] : [0, 1, 0];
    if (!g.every(Number.isFinite)) g = [0, 1, 0];
    const ref: V3 = Math.abs(g[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    let e1: V3 = [ref[1] * g[2] - ref[2] * g[1], ref[2] * g[0] - ref[0] * g[2], ref[0] * g[1] - ref[1] * g[0]];
    const l1 = Math.hypot(...e1) || 1;
    e1 = [e1[0] / l1, e1[1] / l1, e1[2] / l1];
    const e2: V3 = [g[1] * e1[2] - g[2] * e1[1], g[2] * e1[0] - g[0] * e1[2], g[0] * e1[1] - g[1] * e1[0]];
    let best = Infinity, bd: V3 = [...this.axis];
    for (let k = 0; k < 8; k++) {
      const a = (k / 8) * Math.PI; // directions are ± symmetric: sample half circle, evaluate both ends
      const dx = Math.cos(a) * e1[0] + Math.sin(a) * e2[0];
      const dy = Math.cos(a) * e1[1] + Math.sin(a) * e2[1];
      const dz = Math.cos(a) * e1[2] + Math.sin(a) * e2[2];
      const v = Math.max(L.lumenD(cam[0] + dx * r, cam[1] + dy * r, cam[2] + dz * r), L.lumenD(cam[0] - dx * r, cam[1] - dy * r, cam[2] - dz * r));
      if (v < best) { best = v; bd = [dx, dy, dz]; }
    }
    // keep the sign consistent with the current axis, then turn smoothly towards it
    if (bd[0] * this.axis[0] + bd[1] * this.axis[1] + bd[2] * this.axis[2] < 0) bd = [-bd[0], -bd[1], -bd[2]];
    const ax: V3 = [this.axis[0] * 0.5 + bd[0] * 0.5, this.axis[1] * 0.5 + bd[1] * 0.5, this.axis[2] * 0.5 + bd[2] * 0.5];
    const al = Math.hypot(...ax);
    if (al > 1e-6) { this.axis[0] = ax[0] / al; this.axis[1] = ax[1] / al; this.axis[2] = ax[2] / al; }
  }

  /** Random constants of the lattice cell (i, j, k). */
  private create(i: number, j: number, k: number, time: number): Cell {
    const rng = new Rng(hash4(i, j, k, 991));
    const pick = rng.next();
    const kind = pick < LEUKOCYTE_SHARE ? BLOOD_KIND.LEUKOCYTE : pick < LEUKOCYTE_SHARE + PLATELET_SHARE ? BLOOD_KIND.PLATELET : BLOOD_KIND.RBC;
    // the window keeps neighbouring red cells apart; the big white cell sits in the middle of its cell
    const w = kind === BLOOD_KIND.LEUKOCYTE ? 0.05 : 0.27;
    const r = new Float32Array(18);
    for (let a = 0; a < 3; a++) r[a] = rng.range(0.5 - w, 0.5 + w);
    r[3] = rng.next() * Math.PI * 2;
    const u = unitVector(rng.next(), rng.next(), [0, 0, 0]);
    r[4] = u[0]; r[5] = u[1]; r[6] = u[2];
    r[7] = rng.range(0.2, 0.85) * (rng.next() < 0.5 ? -1 : 1) * (kind === BLOOD_KIND.LEUKOCYTE ? 0.3 : 1);
    r[8] = rng.next() * 6.283;
    r.set(randomQuat(rng.next(), rng.next(), rng.next()), 9);
    r[13] = rng.range(0.92, 1.08);
    r[14] = 1 + rng.sym(0.16);
    r[15] = rng.next(); r[16] = rng.next(); r[17] = rng.next();
    return { ok: false, t: -1, f: 0, seen: time, kind, r };
  }

  /** Radius (m) of the cloud of cells for a lattice spacing and an instance budget. */
  static radius(spacing: number, budget: number): number {
    return spacing * Math.cbrt((3 * budget) / (4 * Math.PI)) * 0.95;
  }

  /**
   * Enumerate visible cells around the camera and write them via `write`.
   * `spacing`: lattice spacing; `size`: red cell diameter; `clear`: radius (m) kept free around the
   * lens; `budget`: max instances; `deadline`: performance.now() limit for SDF checks.
   * Returns the number written.
   */
  collect(cam: V3, R: number, spacing: number, size: number, clear: number, budget: number, time: number, dt: number, deadline: number, vis: number, write: BloodWriter): number {
    if (this.presence <= 0 || budget <= 0 || !this.lumens) return 0;
    const sp = spacing;
    const Rb = Math.min(R, BloodField.radius(sp, budget));
    const q = [cam[0] - this.offset[0], cam[1] - this.offset[1], cam[2] - this.offset[2]];
    const i0 = Math.floor((q[0] - Rb) / sp), i1 = Math.floor((q[0] + Rb) / sp);
    const j0 = Math.floor((q[1] - Rb) / sp), j1 = Math.floor((q[1] + Rb) / sp);
    const k0 = Math.floor((q[2] - Rb) / sp), k1 = Math.floor((q[2] + Rb) / sp);
    const fadeStep = dt / 0.35;
    let written = 0;
    this.queue.length = 0;
    const wob = 0.1 * sp;
    const tq: [number, number, number, number] = [0, 0, 0, 1];
    const bq: [number, number, number, number] = [0, 0, 0, 1];
    for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) for (let k = k0; k <= k1; k++) {
      // (cheap reject before the random numbers: the corners of the box)
      const cx = (i + 0.5) * sp - q[0], cy = (j + 0.5) * sp - q[1], cz = (k + 0.5) * sp - q[2];
      if (cx * cx + cy * cy + cz * cz > (Rb + sp) * (Rb + sp)) continue;
      const key = hash4(i, j, k, 7);
      let c = this.cells.get(key);
      if (!c) { c = this.create(i, j, k, time); this.cells.set(key, c); }
      c.seen = time;
      const r = c.r, ph = r[3];
      let dx = (i + r[0]) * sp + wob * Math.sin(time * 0.7 + ph) - q[0];
      let dy = (j + r[1]) * sp + wob * Math.sin(time * 0.53 + ph * 1.7) - q[1];
      let dz = (k + r[2]) * sp + wob * Math.sin(time * 0.61 + ph * 2.3) - q[2];
      const d0 = Math.max(Math.hypot(dx, dy, dz), sp * 1e-3);
      if (d0 > Rb) continue;
      // room around the lens: |p| → √(p² + c²), the push fades with the distance
      const room = c.kind === BLOOD_KIND.LEUKOCYTE ? clear * 1.6 : clear;
      const dist = Math.sqrt(d0 * d0 + room * room), push = dist / d0;
      dx *= push; dy *= push; dz *= push;
      if (c.t < 0 || time - c.t > 1.2) this.queue.push([key, cam[0] + dx, cam[1] + dy, cam[2] + dz]);
      c.f = Math.min(1, Math.max(0, c.f + (c.ok ? fadeStep : -fadeStep)));
      if (c.f <= 0.01 || written >= budget) continue;
      const f = c.f * (1 - smooth(Rb * 0.78, Rb, d0)) * vis * this.presence;
      if (f < 0.02) continue;
      // orientation: random base rotation × tumbling about a random axis
      const ang = time * r[7] + r[8];
      const sa = Math.sin(ang / 2);
      tq[0] = r[4] * sa; tq[1] = r[5] * sa; tq[2] = r[6] * sa; tq[3] = Math.cos(ang / 2);
      bq[0] = r[9]; bq[1] = r[10]; bq[2] = r[11]; bq[3] = r[12];
      quatToCols(quatMul(tq, bq), this.rot);
      if (write(c.kind, cam[0] + dx, cam[1] + dy, cam[2] + dz, dist, this.rot, r[13], r[14], f, r[15], r[16], r[17])) written++;
    }
    // validate cells against the lumen SDF (time budgeted, nearest first is not required)
    const L = this.lumens;
    const rIn = size * 0.5;
    const n = this.queue.length;
    for (let t = 0; t < n; t++) {
      if ((t & 7) === 0 && performance.now() > deadline) break;
      const e = this.queue[(this.sweep + t) % n];
      L.lumenInfo(e[1], e[2], e[3], this.info);
      this.checks++;
      const c = this.cells.get(e[0])!;
      c.ok = this.info.d < -rIn && this.isBlood(this.info.tid);
      c.t = time;
    }
    this.sweep = (this.sweep + 97) % Math.max(1, n);
    // forget cells not seen for a while
    if (this.cells.size > 20000) {
      for (const [k, c] of this.cells) if (time - c.seen > 2) this.cells.delete(k);
    }
    return written;
  }
}

/** Uniform random rotation (Shoemake). */
function randomQuat(u1: number, u2: number, u3: number): [number, number, number, number] {
  const a = Math.sqrt(1 - u1), b = Math.sqrt(u1);
  return [a * Math.sin(2 * Math.PI * u2), a * Math.cos(2 * Math.PI * u2), b * Math.sin(2 * Math.PI * u3), b * Math.cos(2 * Math.PI * u3)];
}

function quatMul(a: number[], b: number[]): [number, number, number, number] {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}

/** Quaternion (x,y,z,w) → rotation matrix columns X, Y, Z. */
export function quatToCols(q: number[], out: Float32Array | number[]): void {
  const [x, y, z, w] = q;
  const x2 = x + x, y2 = y + y, z2 = z + z;
  const xx = x * x2, xy = x * y2, xz = x * z2, yy = y * y2, yz = y * z2, zz = z * z2, wx = w * x2, wy = w * y2, wz = w * z2;
  out[0] = 1 - (yy + zz); out[1] = xy + wz; out[2] = xz - wy;
  out[3] = xy - wz; out[4] = 1 - (xx + zz); out[5] = yz + wx;
  out[6] = xz + wy; out[7] = yz - wx; out[8] = 1 - (xx + yy);
}
