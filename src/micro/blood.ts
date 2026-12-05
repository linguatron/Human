/**
 * Red blood cells floating in blood-filled lumens (vessels, heart chambers).
 *
 * The cells sit on a jittered lattice that is translated by the accumulated flow displacement
 * (so every cell moves continuously — no jumps when crossing lattice cells), drift slightly and
 * tumble. The flow axis is estimated from the lumen SDF around the observer (the direction in
 * which the lumen stays deepest ≈ along the vessel). Cells are validated against the lumen SDF
 * (round-robin, time-budgeted) and fade in/out at the lumen boundary and at the region edge.
 */
import type { V3 } from '../sdf/types';
import type { Info } from '../sdf/evalScalar';
import type { TissueDef } from '../anatomy/types';
import type { LumenQuery } from './surface';
import { hash4, Rng, unitVector } from './random';

export interface RbcWriter {
  /** Write one instance: world position, rotation columns (9), scale (m), tint, visibility 0..1. */
  (x: number, y: number, z: number, rot: Float32Array | number[], scale: number, tint: number, f: number): boolean;
}

interface Cell { ok: boolean; t: number; f: number; seen: number }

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

  /**
   * Enumerate visible cells around the camera and write them via `write` (nearest region first).
   * `spacing`: lattice spacing; `size`: cell diameter; `budget`: max instances; `deadline`: performance.now() limit for SDF checks.
   * Returns the number written.
   */
  collect(cam: V3, R: number, spacing: number, size: number, budget: number, time: number, dt: number, deadline: number, vis: number, write: RbcWriter): number {
    if (this.presence <= 0 || budget <= 0 || !this.lumens) return 0;
    const sp = spacing;
    const Rb = Math.min(R, sp * Math.cbrt((3 * budget) / (4 * Math.PI)) * 0.95);
    const q = [cam[0] - this.offset[0], cam[1] - this.offset[1], cam[2] - this.offset[2]];
    const i0 = Math.floor((q[0] - Rb) / sp), i1 = Math.floor((q[0] + Rb) / sp);
    const j0 = Math.floor((q[1] - Rb) / sp), j1 = Math.floor((q[1] + Rb) / sp);
    const k0 = Math.floor((q[2] - Rb) / sp), k1 = Math.floor((q[2] + Rb) / sp);
    const fadeStep = dt / 0.35;
    let written = 0;
    this.queue.length = 0;
    const p = [0, 0, 0];
    const u = [0, 0, 0];
    for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) for (let k = k0; k <= k1; k++) {
      const rng = new Rng(hash4(i, j, k, 991));
      const jx = rng.range(0.15, 0.85), jy = rng.range(0.15, 0.85), jz = rng.range(0.15, 0.85);
      const ph = rng.next() * Math.PI * 2, wob = 0.12 * sp;
      p[0] = (i + jx) * sp + this.offset[0] + wob * Math.sin(time * 0.7 + ph);
      p[1] = (j + jy) * sp + this.offset[1] + wob * Math.sin(time * 0.53 + ph * 1.7);
      p[2] = (k + jz) * sp + this.offset[2] + wob * Math.sin(time * 0.61 + ph * 2.3);
      const dx = p[0] - cam[0], dy = p[1] - cam[1], dz = p[2] - cam[2];
      const dist = Math.hypot(dx, dy, dz);
      if (dist > Rb) continue;
      const key = hash4(i, j, k, 7);
      let c = this.cells.get(key);
      if (!c) {
        c = { ok: false, t: -1, f: 0, seen: time };
        this.cells.set(key, c);
      }
      c.seen = time;
      if (c.t < 0 || time - c.t > 1.2) this.queue.push([key, p[0], p[1], p[2]]);
      c.f = Math.min(1, Math.max(0, c.f + (c.ok ? fadeStep : -fadeStep)));
      if (c.f <= 0.01 || written >= budget) continue;
      const edge = 1 - smooth(Rb * 0.7, Rb, dist);
      const f = c.f * edge * vis * this.presence;
      if (f < 0.02) continue;
      // orientation: random base rotation × tumbling about a random axis
      unitVector(rng.next(), rng.next(), u);
      const w = rng.range(0.25, 1.1) * (rng.next() < 0.5 ? -1 : 1);
      const ang = time * w + rng.next() * 6.283;
      const bq = randomQuat(rng.next(), rng.next(), rng.next());
      const sa = Math.sin(ang / 2);
      const tq: [number, number, number, number] = [u[0] * sa, u[1] * sa, u[2] * sa, Math.cos(ang / 2)];
      quatToCols(quatMul(tq, bq), this.rot);
      const sc = size * rng.range(0.93, 1.07);
      const tint = 1 + rng.sym(0.07);
      if (write(p[0], p[1], p[2], this.rot, sc, tint, f)) written++;
    }
    // validate cells against the lumen SDF (time budgeted, nearest first is not required)
    const L = this.lumens;
    const rIn = size * 0.45;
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
