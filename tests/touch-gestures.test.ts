/**
 * Touch gesture recogniser (src/controls/touchGestures.ts) and the device-orientation look maths
 * (src/controls/touchGyro.ts): pure, DOM-free.
 */
import { describe, it, expect } from 'vitest';
import {
  DEFAULT_TOUCH, TouchGestures, joyRadius, lookGain, stickAxes, zoneAt,
} from '../src/controls/touchGestures';
import { GyroLook, angleDelta, attitude } from '../src/controls/touchGyro';
import { touchBand } from '../src/ui/touchpad';

const C = DEFAULT_TOUCH;
const W = 375, H = 812;
/** A recogniser with the default 56 px stick. */
const make = () => new TouchGestures();

describe('touch: stick maths', () => {
  it('dead zone, direction (screen up = forward), response curve, rim sprint', () => {
    expect(stickAxes(0, 0, C)).toEqual({ forward: 0, right: 0, mag: 0, sprint: false });
    // inside the dead zone (12 % of 56 px ≈ 6.7 px): nothing
    expect(stickAxes(5, -3, C).mag).toBe(0);
    const up = stickAxes(0, -56, C);
    expect(up.forward).toBeCloseTo(1, 9);
    expect(up.right).toBeCloseTo(0, 9);
    expect(up.sprint).toBe(false);
    const right = stickAxes(28, 0, C);
    expect(right.forward).toBeCloseTo(0, 9);
    expect(right.right).toBeGreaterThan(0);
    // curve > 1: half deflection gives less than half speed (fine control near the centre)
    expect(right.mag).toBeLessThan(0.5);
    expect(right.mag).toBeGreaterThan(0.2);
    // monotonic in the distance
    let prev = 0;
    for (let d = 8; d <= 56; d += 4) {
      const m = stickAxes(0, d, C).mag;
      expect(m).toBeGreaterThan(prev);
      prev = m;
    }
    // past the rim: full speed; past 1.4 radii: sprint
    expect(stickAxes(0, 70, C).mag).toBe(1);
    expect(stickAxes(0, 70, C).sprint).toBe(false);
    expect(stickAxes(0, -80, C).sprint).toBe(true);
    expect(stickAxes(0, 80, C).forward).toBeCloseTo(-1, 9); // pulled down = backwards
  });

  it('radius from the viewport, stick zone, reserved band', () => {
    expect(joyRadius(375, 812)).toBe(53);
    expect(joyRadius(320, 568)).toBe(46);
    expect(joyRadius(1024, 768)).toBe(64);
    expect(joyRadius(0, 0)).toBe(C.radius);
    expect(zoneAt(50, 700, W, H)).toBe('joy');
    expect(zoneAt(50, 100, W, H)).toBe('look'); // the HUD / toolbar rows look around
    expect(zoneAt(300, 700, W, H)).toBe('look');
    expect(touchBand(53)).toBe(156);
    expect(touchBand(64)).toBe(172);
  });

  it('look gain: precise when slow, faster for flicks', () => {
    expect(lookGain(100, C)).toBe(1);
    expect(lookGain(C.lookAccelFrom, C)).toBe(1);
    expect(lookGain(1000, C)).toBeGreaterThan(1);
    expect(lookGain(5000, C)).toBeCloseTo(1 + C.lookAccel, 9);
    expect(lookGain(1500, C)).toBeGreaterThan(lookGain(1000, C));
  });
});

describe('touch: gestures', () => {
  it('a thumb in the lower left becomes the stick; the axes follow it; up releases it', () => {
    const g = make();
    expect(g.down(1, 60, 700, 0, zoneAt(60, 700, W, H))).toBe('joy');
    g.move(1, 60, 672, 16);
    const a = g.axes();
    expect(a.forward).toBeGreaterThan(0.25); // half deflection → ≈ 0.28 (response curve)
    expect(a.right).toBeCloseTo(0, 9);
    expect(a.up).toBe(0);
    expect(g.steering).toBe(true);
    const v = g.view();
    expect(v.joy).toMatchObject({ ox: 60, oy: 700, kx: 60, ky: 672 });
    expect(g.dirty).toBe(false);
    // the knob stays on the rim when the thumb goes further
    g.move(1, 60, 500, 32);
    expect(g.view().joy!.ky).toBeCloseTo(700 - C.radius, 6);
    g.up(1);
    expect(g.axes().forward).toBe(0);
    expect(g.steering).toBe(false);
    expect(g.view().joy).toBeNull();
    // the stick does not turn the view
    expect(g.takeLook()).toEqual([0, 0]);
  });

  it('look: taps never rotate, the slop is not a jump, drags accumulate until taken', () => {
    const g = make();
    expect(g.down(2, 250, 400, 0, 'look')).toBe('look');
    g.move(2, 253, 402, 16);
    expect(g.takeLook()).toEqual([0, 0]); // a tap with a little jitter
    g.move(2, 260, 400, 32); // 10 px: 4 px past the 6 px slop
    const [x1, y1] = g.takeLook();
    expect(x1).toBeCloseTo(4, 6);
    expect(y1).toBeCloseTo(0, 6);
    // slow drags 1:1, both axes
    g.move(2, 265, 405, 1032);
    expect(g.takeLook()).toEqual([5, 5]);
    expect(g.takeLook()).toEqual([0, 0]);
    // a flick turns more per pixel
    g.move(2, 305, 405, 1042);
    expect(g.takeLook()[0]).toBeGreaterThan(40);
    g.up(2);
    expect(g.count).toBe(0);
  });

  it('stick and look at the same time (two thumbs)', () => {
    const g = make();
    g.down(1, 60, 700, 0, 'joy');
    g.move(1, 100, 700, 16); // the stick moved: a later finger is not a pinch partner
    expect(g.down(2, 300, 500, 300, 'look')).toBe('look');
    g.move(2, 330, 500, 316);
    g.move(1, 100, 660, 316);
    const a = g.axes();
    expect(a.forward).toBeGreaterThan(0);
    expect(a.right).toBeGreaterThan(0);
    expect(g.takeLook()[0]).toBeGreaterThan(20);
    expect(g.takePinch()).toBe(0);
  });

  it('pinch: spreading gives ln(distance ratio) past the slop; the remaining finger looks on', () => {
    const g = make();
    g.down(1, 200, 400, 0, 'look');
    expect(g.down(2, 300, 400, 10, 'look')).toBe('pinch');
    expect(g.role(1)).toBe('pinch');
    expect(g.view().pinch).toEqual({ x: 250, y: 400 });
    g.move(2, 305, 400, 20); // within the 8 px slop
    expect(g.takePinch()).toBe(0);
    g.move(2, 400, 400, 40); // 100 → 200 px
    const p = g.takePinch();
    // from the slop boundary (108 px) to 200 px
    expect(p).toBeCloseTo(Math.log(200 / 108), 6);
    g.move(1, 100, 400, 60); // 200 → 300 px
    expect(g.takePinch()).toBeCloseTo(Math.log(300 / 200), 6);
    // a pinch does not look around
    expect(g.takeLook()).toEqual([0, 0]);
    // a third finger is ignored while pinching
    expect(g.down(3, 50, 700, 70, 'joy')).toBe('ignored');
    g.move(3, 50, 600, 80);
    expect(g.axes().forward).toBe(0);
    g.up(3);
    // lifting one finger: the other continues as a look finger — from where it is, after the slop
    g.up(2);
    expect(g.role(1)).toBe('look');
    g.move(1, 104, 400, 100);
    expect(g.takeLook()).toEqual([0, 0]);
    g.move(1, 120, 400, 2000);
    expect(g.takeLook()[0]).toBeCloseTo(14, 6);
  });

  it('pinching together makes the ratio negative', () => {
    const g = make();
    g.down(1, 100, 400, 0, 'look');
    g.down(2, 300, 400, 0, 'look');
    g.move(1, 150, 400, 10);
    g.move(2, 250, 400, 20); // 200 → 100 px
    expect(g.takePinch()).toBeCloseTo(Math.log(100 / 192), 6);
  });

  it('two fingers landing together in the stick zone pinch instead of driving', () => {
    const g = make();
    expect(g.down(1, 60, 650, 0, 'joy')).toBe('joy');
    expect(g.down(2, 150, 700, 80, 'joy')).toBe('pinch');
    g.move(2, 250, 750, 100);
    expect(g.axes().forward).toBe(0);
    expect(g.takePinch()).toBeGreaterThan(0);
    // but a stick that has been held a while keeps driving; the new finger looks
    const h = make();
    h.down(1, 60, 650, 0, 'joy');
    expect(h.down(2, 150, 700, 600, 'joy')).toBe('look');
  });

  it('pointercancel / cancelAll drop everything; a lost pointerup restarts the finger', () => {
    const g = make();
    g.down(1, 60, 700, 0, 'joy');
    g.move(1, 60, 600, 10);
    g.cancel(1);
    expect(g.axes().forward).toBe(0);
    g.down(1, 60, 700, 20, 'joy');
    g.move(1, 60, 650, 30);
    // the same id lands again without an up (the browser lost it): a fresh stick at the new point
    g.down(1, 80, 720, 40, 'joy');
    expect(g.view().joy).toMatchObject({ ox: 80, oy: 720 });
    g.down(2, 300, 300, 50, 'look');
    g.move(2, 340, 300, 60);
    g.setButton('up', true, 7);
    g.cancelAll();
    expect(g.count).toBe(0);
    expect(g.active).toBe(false);
    expect(g.takeLook()).toEqual([0, 0]);
    expect(g.axes()).toEqual({ forward: 0, right: 0, up: 0, sprint: false });
    // garbage coordinates are ignored
    expect(g.down(5, Number.NaN, 3, 0, 'look')).toBe('ignored');
    expect(g.count).toBe(0);
  });

  it('buttons: up / down held per pointer, the sprint switch toggles on press', () => {
    const g = make();
    g.setButton('up', true, 1);
    expect(g.axes().up).toBe(1);
    expect(g.steering).toBe(true);
    g.setButton('up', true, 2);
    g.setButton('up', false, 1);
    expect(g.axes().up).toBe(1); // another finger still holds it
    g.setButton('down', true, 3);
    expect(g.axes().up).toBe(0); // both: cancel out
    g.setButton('up', false, 2);
    expect(g.axes().up).toBe(-1);
    g.setButton('down', false, 3);
    expect(g.axes().up).toBe(0);
    expect(g.sprint).toBe(false);
    g.setButton('sprint', true);
    g.setButton('sprint', false); // release: no effect
    expect(g.axes().sprint).toBe(true);
    expect(g.view().sprint).toBe(true);
    g.setButton('sprint', true);
    expect(g.sprint).toBe(false);
    g.setSprint(true);
    expect(g.sprint).toBe(true);
  });
});

describe('touch: device orientation look', () => {
  const deg = Math.PI / 180;
  it('attitude: upright phone looks at the horizon, tilting and turning change it', () => {
    // upright portrait, facing north: heading 90° (north of east), level
    const a = attitude(0, 90, 0, 0);
    expect(a.yaw / deg).toBeCloseTo(90, 6);
    expect(a.pitch / deg).toBeCloseTo(0, 6);
    // top tilted back 10°: looking 10° up
    expect(attitude(0, 100, 0, 0).pitch / deg).toBeCloseTo(10, 6);
    // turning the phone counter-clockwise (seen from above) by 30°: the view turns left
    expect(angleDelta(attitude(30, 90, 0, 0).yaw, a.yaw) / deg).toBeCloseTo(30, 6);
    // flat on the table: looking straight down — heading from the top edge, still defined
    const flat = attitude(0, 0, 0, 0);
    expect(flat.pitch / deg).toBeCloseTo(-90, 6);
    expect(flat.yaw / deg).toBeCloseTo(90, 6);
    // landscape (screen turned 90°): the screen's up is the device's +x
    // held up in landscape (rolled 90° about the long axis): the back camera faces east, level
    const land = attitude(0, 0, -90, 90);
    expect(land.pitch / deg).toBeCloseTo(0, 6);
    expect(land.yaw / deg).toBeCloseTo(0, 6);
    // …and turning it about the vertical turns the view the same way
    expect(angleDelta(attitude(20, 0, -90, 90).yaw, land.yaw) / deg).toBeCloseTo(20, 6);
  });

  it('heading stays continuous through looking straight down', () => {
    const g = new GyroLook();
    g.sample(0, 60, 0, 0);
    let yaw = 0;
    let pitch = 0;
    for (let b = 58; b >= 0; b -= 2) {
      g.sample(0, b, 0, 0);
      const [dy, dp] = g.take();
      yaw += dy;
      pitch += dp;
      expect(Math.abs(dy)).toBeLessThan(1e-6); // tilting only: no heading change on the way over the pole
    }
    expect(pitch / deg).toBeCloseTo(-60, 4); // −30° → −90° (straight down)
    expect(yaw).toBeCloseTo(0, 6);
  });

  it('accumulates turns, skips the first sample, glitches and gaps', () => {
    const g = new GyroLook();
    g.sample(10, 90, 0);
    expect(g.take()).toEqual([0, 0]);
    g.sample(15, 90, 0);
    g.sample(20, 92, 0);
    const [dy, dp] = g.take();
    expect(dy / deg).toBeCloseTo(10, 6);
    expect(dp / deg).toBeCloseTo(2, 6);
    g.sample(80, 92, 0); // a 60° jump in one event: dropped
    expect(g.take()).toEqual([0, 0]);
    g.sample(null, 92, 0);
    g.sample(82, 92, 0);
    expect(g.take()[0] / deg).toBeCloseTo(2, 6);
    // wrap-around 359° → 1°
    g.reset();
    g.sample(359, 90, 0);
    g.sample(1, 90, 0);
    expect(g.take()[0] / deg).toBeCloseTo(2, 6);
    expect(angleDelta(-3, 3)).toBeCloseTo(-6 + 2 * Math.PI, 9);
  });
});
