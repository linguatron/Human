/**
 * Look by turning the device («обзор поворотом телефона», touch layouts, off by default).
 *
 * `deviceorientation` gives the device attitude as intrinsic Z-X'-Y'' angles (alpha, beta, gamma) in
 * the Earth frame East-North-Up (W3C). The back camera looks along −Z of the device; the screen's up
 * direction depends on the screen orientation angle. Only CHANGES of the view heading / elevation are
 * used: they are fed to the flight model like a look drag, so the stick, the drag and the gyro add up
 * and the absolute compass heading does not matter (no calibration, no magnetometer drift jumps).
 *
 * The heading is taken from forward·cos(p) − up·sin(p) (horizontal parts), which equals the view
 * heading for any elevation p when the device is not rolled — it stays continuous when the phone
 * points straight down or up, where the heading of the forward vector alone is undefined.
 *
 * Permission: iOS 13+ asks through DeviceOrientationEvent.requestPermission(), which must run inside a
 * user gesture — enable() calls it first thing, synchronously from the click that switches it on.
 */

const D2R = Math.PI / 180;

export interface Attitude {
  /** View heading (rad, counter-clockwise from East seen from above: turning left increases it). */
  yaw: number;
  /** View elevation (rad, + up). */
  pitch: number;
}

/** Rotate a device-frame vector into the Earth frame (ENU): R = Rz(α)·Rx(β)·Ry(γ). */
function toEarth(a: number, b: number, g: number, v: [number, number, number]): [number, number, number] {
  let [x, y, z] = v;
  // Ry(γ)
  const cg = Math.cos(g), sg = Math.sin(g);
  [x, z] = [cg * x + sg * z, -sg * x + cg * z];
  // Rx(β)
  const cb = Math.cos(b), sb = Math.sin(b);
  [y, z] = [cb * y - sb * z, sb * y + cb * z];
  // Rz(α)
  const ca = Math.cos(a), sa = Math.sin(a);
  [x, y] = [ca * x - sa * y, sa * x + ca * y];
  return [x, y, z];
}

/**
 * View heading / elevation of the back camera for a device attitude (degrees, as in the event) and
 * the screen orientation angle (degrees: 0 portrait, 90 / −90 landscape, 180 upside down).
 */
export function attitude(alpha: number, beta: number, gamma: number, screenAngle = 0): Attitude {
  const a = alpha * D2R, b = beta * D2R, g = gamma * D2R, t = screenAngle * D2R;
  const f = toEarth(a, b, g, [0, 0, -1]);
  const u = toEarth(a, b, g, [Math.sin(t), Math.cos(t), 0]);
  const sp = Math.max(-1, Math.min(1, f[2]));
  const cp = Math.sqrt(Math.max(0, 1 - sp * sp));
  const hx = f[0] * cp - u[0] * sp, hy = f[1] * cp - u[1] * sp;
  return { yaw: Math.atan2(hy, hx), pitch: Math.asin(sp) };
}

/** Shortest signed angle difference a − b (rad). */
export function angleDelta(a: number, b: number): number {
  let d = (a - b) % (2 * Math.PI);
  if (d > Math.PI) d -= 2 * Math.PI;
  else if (d < -Math.PI) d += 2 * Math.PI;
  return d;
}

/**
 * Accumulates the change of the view direction between orientation samples. A sample after a
 * reset (enable, screen rotation, a gap) only sets the reference; implausible jumps (> 25° between
 * two events, e.g. a compass re-alignment on iOS) are dropped.
 */
export class GyroLook {
  private last: Attitude | null = null;
  private yaw = 0;
  private pitch = 0;
  /** Gain on the device rotation (1: the view turns exactly as much as the phone). */
  gain = 1;

  reset(): void { this.last = null; }

  /** One orientation sample (degrees). */
  sample(alpha: number | null, beta: number | null, gamma: number | null, screenAngle = 0): void {
    if (alpha === null || beta === null || gamma === null || !Number.isFinite(alpha + beta + gamma)) return;
    const at = attitude(alpha, beta, gamma, screenAngle);
    const prev = this.last;
    this.last = at;
    if (!prev) return;
    const dy = angleDelta(at.yaw, prev.yaw), dp = at.pitch - prev.pitch;
    if (Math.abs(dy) > 25 * D2R || Math.abs(dp) > 25 * D2R) return;
    this.yaw += dy * this.gain;
    this.pitch += dp * this.gain;
  }

  /** Rotation since the last call (rad: +yaw turns left, +pitch looks up); resets it. */
  take(): [number, number] {
    const r: [number, number] = [this.yaw, this.pitch];
    this.yaw = this.pitch = 0;
    return r;
  }
}

export type GyroResult = 'on' | 'denied' | 'unsupported';

interface OrientationEventCtor {
  requestPermission?: () => Promise<'granted' | 'denied' | 'default'>;
}

/** The browser exposes device orientation at all (the sensor itself may still be missing). */
export function gyroSupported(): boolean {
  return typeof window !== 'undefined' && 'DeviceOrientationEvent' in window;
}

/** DOM side: listens to `deviceorientation` while on. */
export class DeviceGyro {
  readonly look = new GyroLook();
  private on_ = false;
  private gotSample = false;

  get on(): boolean { return this.on_; }

  private onEvent = (e: Event): void => {
    const o = e as DeviceOrientationEvent;
    if (o.alpha === null || o.beta === null || o.gamma === null) return;
    this.gotSample = true;
    this.look.sample(o.alpha, o.beta, o.gamma, screenAngle());
  };

  private onRotate = (): void => this.look.reset();

  /**
   * Switch on. Call directly from a click / tap handler: iOS shows its permission prompt only inside
   * a user gesture. Resolves 'unsupported' when no sample arrives within `waitMs` (no sensor).
   */
  enable(waitMs = 1200): Promise<GyroResult> {
    if (this.on_) return Promise.resolve('on');
    if (!gyroSupported()) return Promise.resolve('unsupported');
    const ctor = (window as unknown as { DeviceOrientationEvent: OrientationEventCtor }).DeviceOrientationEvent;
    // (requested before any await: the prompt needs the gesture's activation)
    const permission = typeof ctor.requestPermission === 'function'
      ? ctor.requestPermission().catch(() => 'denied' as const)
      : Promise.resolve('granted' as const);
    return permission.then((p) => {
      if (p !== 'granted') return 'denied';
      this.look.reset();
      this.gotSample = false;
      window.addEventListener('deviceorientation', this.onEvent);
      window.addEventListener('orientationchange', this.onRotate);
      this.on_ = true;
      return new Promise<GyroResult>((resolve) => {
        setTimeout(() => {
          if (!this.on_) { resolve('unsupported'); return; }
          if (this.gotSample) { resolve('on'); return; }
          this.disable();
          resolve('unsupported');
        }, waitMs);
      });
    });
  }

  disable(): void {
    if (!this.on_) return;
    this.on_ = false;
    window.removeEventListener('deviceorientation', this.onEvent);
    window.removeEventListener('orientationchange', this.onRotate);
    this.look.reset();
    this.look.take();
  }

  /** Rotation since the last call (rad); zero while off. */
  take(): [number, number] {
    return this.look.take();
  }
}

function screenAngle(): number {
  try {
    const a = screen.orientation?.angle;
    if (typeof a === 'number') return a;
  } catch { /* old browsers */ }
  const w = (window as unknown as { orientation?: number }).orientation;
  return typeof w === 'number' ? w : 0;
}
