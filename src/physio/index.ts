/**
 * Physiology animation (heartbeat, breathing, peristalsis, pulsatile blood flow) — the controller.
 *
 * The anatomy stays the static meshed SDF (no remeshing): every vertex of every tissue layer and every
 * micro-structure instance is moved in the vertex shader by one analytic displacement field d(p, t)
 * (field.ts in JS, glsl.ts in GLSL, same formulas). The spatial queries follow what is drawn:
 * AnatomyRuntime.free() (collision, auto-scale, autopilot) evaluates the static SDF at the inverse-
 * deformed point and scales the distance by the local distortion bound (`Deform` below); App maps the
 * observer to its rest point for «где я» / «в прицеле» / insideness and the micro-structure placement.
 *
 * CONTRACT for LOD / culling (meshing, engine agent): a chunk drawn from a rest-space box B may move by
 * at most `maxDisplacement(B)` (metres, 0 while the animation is off) — expand frustum and
 * occlusion-query boxes by it: `import { maxDisplacement } from '../physio'`. `MAX_DISPLACEMENT` is
 * the global bound (≈ 7 cm summed over all components; any single point moves ≤ ≈ 3 cm). SDF-based
 * visibility decisions (lumen / line of sight at the camera) should use the camera's REST position
 * `physio.restCam` while `physio.active` (in a breathing bronchus the drawn camera may lie inside the
 * rest-space wall).
 *
 * Poses and paths are REST-space points: FlightModel.place() draws a pose where its rest point is
 * now (toDrawn); what records a pose must store FlightModel.restPos(), and whatever steers along a
 * rest-space path must look at FlightModel.restBody (the tour autopilot) — the drawn position is
 * offset by d (up to ≈ 2 cm in the chest while breathing).
 */
import type { Box } from '../sdf/types';
import {
  BREATH_PERIOD, BREATH_PHASE_NAMES, breathPhase, CARDIAC, CARDIAC_PERIOD, CARDIAC_PHASE_NAMES, cardiacPhase, driveAt,
  ESO_AMP, ESO_PERIOD, HEART_RATE, BREATH_RATE, STOMACH_PERIOD, ZERO_DRIVE, type BreathPhase, type CardiacPhase, type Drive,
} from './cycle';
import {
  ANCHORS, BOUND, BOUND_CHORDAE, CHORDAE_BOX, COMPONENTS, displace, ESO_LEN, inverseWork, jacobian, MAX_DISPLACEMENT, maxDisplacementIn, restPoint,
  sigmaMin, STO_LEN, SUPPORT, SUPPORT_ALL, fieldBox, pushBound, restTable, type ComponentId,
} from './field';
import { PHYSIO_UNIFORMS, setMapTexture } from './uniforms';

export { MAX_DISPLACEMENT } from './field';
export { HEART_RATE, BREATH_RATE } from './cycle';

/** Playback speeds offered in the UI. */
export const PHYSIO_SPEEDS = [0.25, 0.5, 1] as const;
/** Fade of the whole animation when it is switched on / off (s). */
const FADE = 0.6;

/** What the HUD shows. */
export interface PhysioInfo {
  on: boolean;
  cardiac: CardiacPhase;
  /** «Систола предсердий» / «Систола желудочков» / «Диастола». */
  heart: string;
  /** Sub-phase («изгнание крови …»). */
  heartSub: string;
  breath: BreathPhase;
  /** «Вдох» / «Выдох». */
  breathName: string;
  /** Rates at ×1 (per minute) and the playback speed. */
  hr: number;
  rr: number;
  speed: number;
  /** Cycle fractions (0…1). */
  phi: number;
  psi: number;
}

/** Deformed-space queries for AnatomyRuntime (anatomy/runtime.ts Deform). */
export interface DeformLike {
  readonly active: boolean;
  readonly epoch: number;
  toRest(x: number, y: number, z: number, out: Float64Array | number[]): number;
}

const ARTERIAL_LABELS = new Set([
  'cardio_lv', 'cardio_lvot', 'cardio_rv', 'cardio_rvot', 'cardio_aortic_root', 'cardio_pt', 'cardio_pulmonary_trunk',
  'cardio_lpa', 'cardio_rpa', 'cardio_pa_lobar', 'cardio_pulm_art', 'cardio_pulmonary_left',
]);

const fround = Math.fround;

export class Physio implements DeformLike {
  /** The animation is wanted (state.physio). */
  enabled = false;
  /** Playback speed (×0.25 … ×1). */
  speed = 1;
  /** Master fade 0…1. */
  master = 0;
  /** Cardiac (0…1 from atrial systole) and breathing (0…1 from inspiration) phases; peristalsis clocks (s). */
  phi = CARDIAC.isoRelaxationEnd + 0.05;
  psi = 0;
  te = 0;
  ts = 0;
  /** Current drive (amplitudes × master). */
  readonly drive: Drive = { ...ZERO_DRIVE };
  /** The drive of the previous frame (carry: how the drawn space moved since). */
  readonly prev: Drive = { ...ZERO_DRIVE };
  /** The drive without the AV-cusp closure (distance factor, see toRest). */
  private readonly noAv: Drive = { ...ZERO_DRIVE };
  /** Advances on every frame in which the field moved (query caches key on it). */
  epoch = 0;
  /** Camera rest position (= the camera while inactive). */
  readonly restCam = new Float64Array(3);
  /** Shared GPU uniforms. */
  readonly uniforms = PHYSIO_UNIFORMS;
  /** Diagnostics: field evaluations of the last frame's queries. */
  evals = 0;

  private readonly wq = inverseWork();
  private readonly wc = inverseWork();
  private readonly jw = new Float64Array(9);
  private sigmaAt = { x: NaN, y: NaN, z: NaN, epoch: -1, s: 1 };
  private readonly tmp = new Float64Array(3);
  private readonly wp = inverseWork();
  private readonly cx = new Float64Array(3);

  /** The field is drawn (on, or fading out). */
  get active(): boolean {
    return this.drive.m > 0;
  }

  setEnabled(on: boolean): void {
    this.enabled = on;
  }

  setSpeed(s: number): void {
    this.speed = Number.isFinite(s) && s > 0 ? Math.min(s, 4) : 1;
  }

  /** Per frame (real seconds). Pauses while the tab is hidden. */
  update(dt: number): void {
    if (!(dt > 0) || (typeof document !== 'undefined' && document.hidden)) dt = 0;
    const target = this.enabled ? 1 : 0;
    if (this.master !== target) {
      const step = dt / FADE;
      this.master = target > this.master ? Math.min(target, this.master + step) : Math.max(target, this.master - step);
    }
    if (this.master > 0) {
      const t = dt * this.speed;
      this.phi = (this.phi + t / CARDIAC_PERIOD) % 1;
      this.psi = (this.psi + t / BREATH_PERIOD) % 1;
      this.te = (this.te + t) % ESO_PERIOD;
      this.ts = (this.ts + t) % STOMACH_PERIOD;
    }
    const was = this.drive.m > 0;
    Object.assign(this.prev, this.drive);
    driveAt(this.phi, this.psi, this.te, this.ts, this.master, ESO_LEN, STO_LEN, this.drive);
    if (this.drive.m > 0 && (dt > 0 || !was)) this.epoch++;
    else if (was && !(this.drive.m > 0)) this.epoch++;
    this.writeDrive();
  }

  /** Set the phases directly (tests, captures): phi / psi in cycles, peristalsis clocks in seconds. */
  setPhase(phi: number, psi = this.psi, te = this.te, ts = this.ts, master = this.master): void {
    this.phi = phi - Math.floor(phi);
    this.psi = psi - Math.floor(psi);
    this.te = te; this.ts = ts;
    this.master = Math.max(0, Math.min(1, master));
    driveAt(this.phi, this.psi, this.te, this.ts, this.master, ESO_LEN, STO_LEN, this.drive);
    Object.assign(this.prev, this.drive); // a jump, not a motion: nothing to carry
    this.epoch++;
    this.writeDrive();
  }

  private writeDrive(): void {
    const D = this.drive, U = this.uniforms;
    U.uPhA.value.set(D.cv, D.ca, D.bd, D.ao);
    U.uPhB.value.set(D.br, D.avc, D.so, D.m > 0 ? 1 : 0);
    U.uPhW.value.set(D.ew, D.ea, D.sw, D.sa);
  }

  /**
   * Per frame, after the camera moved: the camera's rest point and the shader's reference frame
   * (anchors and boxes relative to a float32 point near it).
   */
  setCamera(x: number, y: number, z: number): void {
    const r = this.restCam;
    if (!this.active) { r[0] = x; r[1] = y; r[2] = z; return; }
    restPoint(this.drive, x, y, z, r, this.wc, this.epoch);
    const U = this.uniforms;
    const rx = fround(r[0]), ry = fround(r[1]), rz = fround(r[2]);
    U.uPhRef.value.set(rx, ry, rz);
    const P = U.uPhP.value;
    // (the field's anchors and boxes are P-space constants, relative to the same reference point: in the scan
    // space the shader evaluates the field at M̃(y) − ref, glsl.ts PHYSIO_MAP)
    for (let i = 0; i < ANCHORS.length; i++) { const a = ANCHORS[i]; P[i].set(fround(a[0] - rx), fround(a[1] - ry), fround(a[2] - rz)); }
    const B = U.uPhBox.value;
    const boxes: Box[] = [SUPPORT_ALL, ...COMPONENTS.map((c) => SUPPORT[c])];
    boxes.forEach((b, i) => {
      B[2 * i].set(fround(b[0] - rx), fround(b[1] - ry), fround(b[2] - rz));
      B[2 * i + 1].set(fround(b[3] - rx), fround(b[4] - ry), fround(b[5] - rz));
    });
    // the scan space: the rest map's table (texture) and the reference in its node coordinates
    const T = restTable();
    if (T) {
      setMapTexture(T);
      U.uPhMapO.value.set((rx - T.o[0]) / T.h, (ry - T.o[1]) / T.h, (rz - T.o[2]) / T.h, 1 / T.h);
    }
  }

  /** Rest point of a drawn point (identity while inactive). */
  rest(x: number, y: number, z: number, out: Float64Array | number[] = new Float64Array(3)): Float64Array | number[] {
    if (!this.active) { out[0] = x; out[1] = y; out[2] = z; return out; }
    restPoint(this.drive, x, y, z, out, this.wq, this.epoch);
    return out;
  }

  /** Displacement d at a rest point (m). */
  displacement(x: number, y: number, z: number, out: Float64Array | number[] = new Float64Array(3), glass = false): Float64Array | number[] {
    return displace(this.drive, x, y, z, out, glass);
  }

  /**
   * DeformLike: rest point of (x,y,z) into out, and the factor (≤ 1) that turns a rest-space distance
   * near it into a lower bound of the drawn distance: the smallest singular value of I + ∇d at the rest
   * point (the map can shrink lengths by that much), with 25 % of the distortion as extra margin.
   */
  toRest(x: number, y: number, z: number, out: Float64Array | number[]): number {
    const W = this.wq;
    restPoint(this.drive, x, y, z, out, W, this.epoch);
    this.evals += W.evals;
    const X = out[0], Y = out[1], Z = out[2];
    displace(this.drive, X, Y, Z, this.tmp);
    if (this.tmp[0] === 0 && this.tmp[1] === 0 && this.tmp[2] === 0) return 1;
    const c = this.sigmaAt;
    if (!(c.epoch === this.epoch && Math.abs(c.x - X) < 0.001 && Math.abs(c.y - Y) < 0.001 && Math.abs(c.z - Z) < 0.001)) {
      // the Newton steps may have measured the Jacobian right here
      // (without the AV-cusp closure: it squeezes the free space of the orifice towards the valve
      // axis, away from the walls — a local Jacobian would read that as a wall closing in)
      Object.assign(this.noAv, this.drive).avc = 0;
      const J = jacobian(this.noAv, X, Y, Z, this.jw);
      c.x = X; c.y = Y; c.z = Z; c.epoch = this.epoch; c.s = sigmaMin(J);
    }
    return Math.max(0.05, Math.min(1, c.s));
  }

  /**
   * Motion of the drawn point (x,y,z) since the previous frame: its rest point under the previous
   * drive, drawn now (FlightModel carries an observer near a moving wall with it).
   */
  carry(x: number, y: number, z: number, out: Float64Array | number[]): boolean {
    if (!this.active) return false;
    const X = this.cx;
    restPoint(this.prev, x, y, z, X, this.wp, -1 - this.epoch);
    displace(this.drive, X[0], X[1], X[2], this.tmp);
    out[0] = X[0] + this.tmp[0] - x; out[1] = X[1] + this.tmp[1] - y; out[2] = X[2] + this.tmp[2] - z;
    return out[0] !== 0 || out[1] !== 0 || out[2] !== 0;
  }

  /** Where rest point (x,y,z) is drawn now: X + d(X) (teleport poses, paths are rest-space points). */
  toDrawn(x: number, y: number, z: number, out: Float64Array | number[]): void {
    displace(this.drive, x, y, z, this.tmp);
    out[0] = x + this.tmp[0]; out[1] = y + this.tmp[1]; out[2] = z + this.tmp[2];
  }

  /**
   * Deform.drift (FlightModel's clearance cache): how far any drawn wall within r of (x,y,z) can move
   * between two moments — twice the full-amplitude bound of the rest box that can reach there (0 far
   * from the moving organs).
   */
  drift(x: number, y: number, z: number, r: number): number {
    // (scan space: the drawn motion is the field's pushed forward, up to pushBound() times larger)
    const R = r + MAX_POINT_DISPLACEMENT * pushBound();
    const b = this.dbox;
    b[0] = x - R; b[1] = y - R; b[2] = z - R; b[3] = x + R; b[4] = y + R; b[5] = z + R;
    return 2 * maxDisplacementIn(b);
  }
  private readonly dbox: Box = [0, 0, 0, 0, 0, 0];

  /** Upper bound of the displacement of anything inside a rest-space box (m); 0 while off. */
  maxDisplacement(box: Box | ArrayLike<number>): number {
    return maxDisplacementIn(box, this.drive);
  }

  /** Engine contract (LodManager motion): the box's strain bound through the motion, see physioResidual. */
  residual(box: Box | ArrayLike<number>, glass = false): number {
    return physioResidual(box, glass);
  }

  /**
   * Relative speed of the blood around the observer (red cells of the micro level): pulsatile in the
   * ventricles, the aorta and the arteries (fast in ejection, slow in diastole, mean ≈ 1), steady in
   * the veins and atria (slightly faster in inspiration: the venous return rises).
   */
  bloodFlow(tissueKey: string | undefined, labelKey: string | undefined): number {
    const m = this.drive.m;
    if (!(m > 0)) return 1;
    const arterial = tissueKey === 'artery_lumen' || (labelKey !== undefined && ARTERIAL_LABELS.has(labelKey));
    let q: number;
    if (arterial) {
      const C = CARDIAC;
      const x = (this.phi - C.isoContractionEnd) / (C.ejectionEnd - C.isoContractionEnd);
      const s = x > 0 && x < 1 ? Math.sin(Math.PI * x) : 0;
      q = 0.3 + 3.2 * s * Math.sqrt(s);
    } else {
      q = 1 + 0.15 * (this.drive.br / Math.max(m, 1e-6) - 0.5);
    }
    return 1 + m * (q - 1);
  }

  /** HUD / info panel. */
  info(): PhysioInfo {
    const cp = cardiacPhase(this.phi), bp = breathPhase(this.psi);
    return {
      on: this.enabled, cardiac: cp, heart: CARDIAC_PHASE_NAMES[cp].main, heartSub: CARDIAC_PHASE_NAMES[cp].sub,
      breath: bp, breathName: BREATH_PHASE_NAMES[bp], hr: HEART_RATE, rr: BREATH_RATE, speed: this.speed,
      phi: this.phi, psi: this.psi,
    };
  }
}

/** The application's physiology clock / field (one per page: the shader uniforms are shared). */
export const physio = new Physio();

/** CONTRACT (engine): displacement bound of a rest-space box under the current animation (m). */
export function maxDisplacement(box: Box | ArrayLike<number>): number {
  return physio.maxDisplacement(box);
}

/**
 * The same bound at full amplitude — static (independent of the phase), so per-chunk culling pads
 * can be memoised: App passes it to LodManager.setDisplacement while the animation is drawn.
 */
export const physioBound = (box: Box | ArrayLike<number>): number => maxDisplacementIn(box);

/** Global bound of the displacement of any point (m). */
export const MAX_POINT_DISPLACEMENT = 0.035;

// ───────────────────────────── culling residual (engine contract) ─────────────────────────────

const unitDrive = (p: Partial<Drive>): Drive => ({ ...ZERO_DRIVE, m: 1, ...p });
/** The heart alone through one cardiac cycle (12 phases, full amplitude). */
const RES_HEART: Drive[] = Array.from({ length: 12 }, (_, k) => {
  const d: Drive = { ...ZERO_DRIVE };
  driveAt(k / 12, 0, 0, 0, 1, ESO_LEN, STO_LEN, d);
  d.br = 0; d.ao = 0; d.so = 0; d.ea = 0; d.ew = -1; d.sa = 0; d.sw = -1;
  return d;
});
/** The peristaltic rings at every position along their centrelines (spacing ≤ ¾ of the ring width). */
const ringDrives = (len: number, from: number, to: number, step: number, mk: (s: number) => Partial<Drive>): Drive[] => {
  const n = Math.max(2, Math.ceil((len + to - from) / step) + 1);
  return Array.from({ length: n }, (_, k) => unitDrive(mk(from + ((len + to - from) * k) / (n - 1))));
};
const RES_COMPONENTS: { c: ComponentId; drives: Drive[]; glassOnly?: boolean }[] = [
  { c: 'heart', drives: RES_HEART },
  { c: 'breath', drives: [unitDrive({ br: 1 })] },
  { c: 'arteries', drives: [unitDrive({ ao: 1 })] },
  { c: 'eso', drives: ringDrives(ESO_LEN, -0.03, 0.01, 0.015, (s) => ({ ew: s, ea: ESO_AMP })) },
  { c: 'stomach', drives: ringDrives(STO_LEN, -0.015, 0.015, 0.012, (s) => ({ sw: s, sa: 0.5 })) },
  { c: 'valves', drives: [], glassOnly: true },
];
const RQ = new Float64Array(3), RC = new Float64Array(3);

/**
 * CONTRACT (engine: LodManager.setDisplacement's motion): a bound of |d(p) − d(c)| over a rest-space box
 * (c = its centre) through the whole motion at full amplitude. A chunk's culling sphere moves by d(c)
 * each frame and grows by this instead of the full displacement bound (40–55 mm around the heart):
 * the bulk motion (the heart riding the diaphragm, the AV plane) is a shift, only the strain inside the
 * box widens it. Sampled per component (the corners and face centres of the box × the cardiac phases,
 * the breath, the pulse, every position of the peristaltic rings), + 25 % + 0.5 mm; ≥ 2 × the component
 * bound means "no better than the bound". Glass: the every-layer components as for any layer plus
 * twice the bound of the glass layer's own share d_glass − d (≤ BOUND.valves through the cycle, the
 * valves composed with the rest; the triangle inequality bounds the sum): the cusps and leaflets move
 * by up to 18 mm within a few mm of the valve, which 14 samples of a box would miss. The other layers,
 * in boxes meeting CHORDAE_BOX: plus the bound of the chordae's own share (BOUND_CHORDAE; their
 * tendon vertices take displaceChordae, the box centre moves by d). Costly (≈ 50–150 µs for a box in
 * the heart): memoise per box.
 */
export function physioResidual(qbox: Box | ArrayLike<number>, glass = false): number {
  // (support tests in the field's space P: the box's rest points; displace() takes query-space points; in the
  // scan space the bounds of the field's own shares grow by the push-forward's factor)
  const box = fieldBox(qbox);
  if (!box || !boxesMeetAll(box)) return 0;
  const k = pushBound(qbox);
  const cx = (qbox[0] + qbox[3]) / 2, cy = (qbox[1] + qbox[4]) / 2, cz = (qbox[2] + qbox[5]) / 2;
  const hx = (qbox[3] - qbox[0]) / 2, hy = (qbox[4] - qbox[1]) / 2, hz = (qbox[5] - qbox[2]) / 2;
  let sum = 0;
  for (const { c, drives, glassOnly } of RES_COMPONENTS) {
    if (glassOnly && !glass) continue;
    const S = SUPPORT[c];
    if (!(box[0] <= S[3] && box[3] >= S[0] && box[1] <= S[4] && box[4] >= S[1] && box[2] <= S[5] && box[5] >= S[2])) continue;
    if (glassOnly) { sum += 2 * BOUND[c] * k; continue; }
    let m = 0;
    for (const D of drives) {
      displace(D, cx, cy, cz, RC);
      // the 8 corners and 6 face centres
      for (let i = 0; i < 14; i++) {
        let qx = cx, qy = cy, qz = cz;
        if (i < 8) { qx += i & 1 ? hx : -hx; qy += i & 2 ? hy : -hy; qz += i & 4 ? hz : -hz; }
        else { const a = (i - 8) >> 1, s = i & 1 ? 1 : -1; if (a === 0) qx += s * hx; else if (a === 1) qy += s * hy; else qz += s * hz; }
        displace(D, qx, qy, qz, RQ);
        const e = Math.hypot(RQ[0] - RC[0], RQ[1] - RC[1], RQ[2] - RC[2]);
        if (e > m) m = e;
      }
    }
    sum += Math.min(1.25 * m + 0.0005, 2 * BOUND[c] * k);
  }
  const C = CHORDAE_BOX;
  if (!glass && box[0] <= C[3] && box[3] >= C[0] && box[1] <= C[4] && box[4] >= C[1] && box[2] <= C[5] && box[5] >= C[2]) sum += BOUND_CHORDAE * k;
  return sum;
}

function boxesMeetAll(b: Box | ArrayLike<number>): boolean {
  const S = SUPPORT_ALL;
  return b[0] <= S[3] && b[3] >= S[0] && b[1] <= S[4] && b[4] >= S[1] && b[2] <= S[5] && b[5] >= S[2];
}
