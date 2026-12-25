/**
 * Camera of the front door: the loading picture (figure.ts) and the title screen over the live scene
 * (title.ts) frame the body with the same function, so the point figure dissolves into the real one in place.
 *
 * Landscape: the menu takes the left third, the body stands right of the middle. Portrait: the body takes the
 * upper half, the menu the lower one (front.css switches at the same aspect ratio, 1/1). A long lens: the
 * flight's 70° would bend a body that stands off the axis.
 */
import type { V3 } from '../sdf/types';

export interface FrontPose { pos: V3; yaw: number; pitch: number; /** Vertical field of view, degrees. */ fov: number }

/** The body: feet on y = 0, 1.75 m tall. */
const BODY_H = 1.75;
const CENTRE: V3 = [0, BODY_H / 2, 0.01];
/** Three-quarter view from the figure's left, as in the «Обзор» point. */
export const FRONT_YAW = 0.36;
const FOV = 30;
/** Camera above the body's middle (rad). */
const LIFT = 0.055;

/** Body middle in NDC and its height as a share of the picture's height. */
export function frontLayout(aspect: number): { cx: number; cy: number; h: number } {
  if (aspect >= 1) return { cx: 0.36, cy: -0.02, h: 0.8 };
  // (on short phones the name starts higher: front.css, max-height 640px)
  const k = Math.min(1, Math.max(0, (aspect - 0.47) / 0.09));
  return { cx: 0, cy: 0.47 + 0.07 * k, h: 0.45 - 0.04 * k };
}

/**
 * The «Обзор» point as a portrait screen needs it: farther away along its line of sight, so that the whole body stands
 * between the panel above and the touch controls below (at the point's own distance the panel covered the head).
 */
export function fitOverview<T extends { pos: V3; look: V3 }>(o: T, aspect: number): T {
  if (aspect >= 1) return o;
  const k = 1.95, at = (i: 0 | 1 | 2): number => o.look[i] + (o.pos[i] - o.look[i]) * k;
  return { ...o, pos: [at(0), at(1), at(2)] };
}

/** The pose at `turn` radians around the body from the three-quarter view. */
export function frontPose(aspect: number, turn: number): FrontPose {
  const { cx, cy, h } = frontLayout(aspect);
  const t = Math.tan((FOV * Math.PI) / 360);
  const d = BODY_H / (2 * h * t);
  const a = FRONT_YAW + turn;
  return {
    pos: [
      CENTRE[0] + d * Math.sin(a) * Math.cos(LIFT),
      CENTRE[1] + d * Math.sin(LIFT),
      CENTRE[2] + d * Math.cos(a) * Math.cos(LIFT),
    ],
    yaw: a + Math.atan(cx * aspect * t),
    pitch: -LIFT - Math.atan(cy * t),
    fov: FOV,
  };
}

/** The title's first pose as a teleport target. */
export function frontView(aspect: number): { pos: V3; look: V3 } {
  const { pos, yaw, pitch } = frontPose(aspect, 0), c = Math.cos(pitch);
  return { pos, look: [pos[0] - Math.sin(yaw) * c, pos[1] + Math.sin(pitch), pos[2] - Math.cos(yaw) * c] };
}

/** Slow swing around the body: `t` seconds since it began (starts and turns back gently, never shows the back for long). */
export function frontTurn(t: number): number {
  const s = Math.min(1, Math.max(0, t) / 5);
  return 0.95 * Math.sin((2 * Math.PI * t) / 76) * s * s * (3 - 2 * s);
}
