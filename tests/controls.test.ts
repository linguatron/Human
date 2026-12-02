import { describe, it, expect } from 'vitest';
import { FlightModel, NO_INPUT, MAX_PITCH, type FreeField, type FlightSettings, type MoveInput } from '../src/controls/FlightModel';
import { MIN_SCALE } from '../src/app/state';
import * as S from '../src/sdf/build';
import { compile } from '../src/sdf/compile';
import { evalD } from '../src/sdf/evalScalar';

// ───────────── fake distance fields (positive = free space) ─────────────

const field = (fn: (x: number, y: number, z: number) => number): FreeField & { calls: number } => {
  const f = { calls: 0, free: (x: number, y: number, z: number) => { f.calls++; return fn(x, y, z); } };
  return f;
};
/** Solid half-space x > w. */
const wallX = (w: number) => field((x) => w - x);
/** Thin solid slab |x − w| < t/2 with free space on both sides. */
const slabX = (w: number, t: number) => field((x) => Math.abs(x - w) - t / 2);

function boxSdf(x: number, y: number, z: number, c: number[], h: number[]): number {
  const qx = Math.abs(x - c[0]) - h[0], qy = Math.abs(y - c[1]) - h[1], qz = Math.abs(z - c[2]) - h[2];
  const out = Math.hypot(Math.max(qx, 0), Math.max(qy, 0), Math.max(qz, 0));
  return out + Math.min(Math.max(qx, qy, qz), 0);
}
function cylZSdf(x: number, y: number, z: number, R: number, z0: number, z1: number): number {
  const d0 = Math.hypot(x, y) - R;
  const d1 = Math.abs(z - (z0 + z1) / 2) - (z1 - z0) / 2;
  return Math.min(Math.max(d0, d1), 0) + Math.hypot(Math.max(d0, 0), Math.max(d1, 0));
}
/** A 1 m room (z ∈ [0, 1]) with a 5 mm-radius, 30 cm-long tube leaving through its z = 0 wall. */
const ROOM = { c: [0, 0, 0.5], h: [0.5, 0.5, 0.5] };
const TUBE_R = 0.005;
const roomAndTube = () => field((x, y, z) => -Math.min(boxSdf(x, y, z, ROOM.c, ROOM.h), cylZSdf(x, y, z, TUBE_R, -0.3, 0.02)));

const input = (o: Partial<MoveInput> = {}): MoveInput => ({ forward: 0, right: 0, up: 0, sprint: false, ...o });
const settings = (o: Partial<FlightSettings> = {}): FlightSettings => ({ collision: true, autoScale: false, userScale: 0.25, ...o });

/** Facing +X: forward = (−sin yaw, 0, −cos yaw). */
const YAW_PX = -Math.PI / 2;

function run(m: FlightModel, seconds: number, inp: MoveInput, s: FlightSettings, dt = 1 / 60, each?: () => void): void {
  const n = Math.round(seconds / dt);
  for (let i = 0; i < n; i++) { m.update(dt, inp, s); each?.(); }
}

function make(f: FreeField, pos: [number, number, number], yaw: number, s: FlightSettings): FlightModel {
  const m = new FlightModel(f);
  m.place(pos, null, s.userScale, s);
  m.yaw = yaw;
  m.pitch = 0;
  return m;
}

describe('flight: movement', () => {
  it('W moves along the view yaw in the horizontal plane, even when looking up', () => {
    const s = settings({ collision: false });
    const m = make(field(() => 10), [0, 1, 0], 0, s);
    m.pitch = (80 * Math.PI) / 180;
    run(m, 1, input({ forward: 1 }), s);
    expect(m.pos[1]).toBeCloseTo(1, 9);
    expect(m.pos[0]).toBeCloseTo(0, 9);
    expect(m.pos[2]).toBeLessThan(-0.8); // yaw 0 looks toward −Z
  });

  it('A/D strafe, Space/Shift move along world Y', () => {
    const s = settings({ collision: false });
    const m = make(field(() => 10), [0, 1, 0], 0, s);
    run(m, 0.5, input({ right: 1 }), s);
    expect(m.pos[0]).toBeGreaterThan(0.3);
    expect(Math.abs(m.pos[2])).toBeLessThan(1e-9);
    const x = m.pos[0];
    run(m, 0.5, input({ up: 1 }), s);
    expect(m.pos[1]).toBeGreaterThan(1.3);
    run(m, 1.5, input({ up: -1 }), s);
    expect(m.pos[1]).toBeLessThan(0.9);
    // only the short coast of the strafe (≈ v·τ = 0.08 m) adds to x
    expect(m.pos[0] - x).toBeGreaterThan(0);
    expect(m.pos[0] - x).toBeLessThan(0.1);
  });

  it('cruise speed = 4 × scale, sprint ×2.5, diagonal not faster', () => {
    const s = settings({ collision: false, userScale: 0.1 });
    const m = make(field(() => 10), [0, 0, 0], 0.3, s);
    run(m, 1, input({ forward: 1 }), s);
    expect(m.speed).toBeCloseTo(0.4, 4);
    run(m, 1, input({ forward: 1, right: 1 }), s);
    expect(m.speed).toBeCloseTo(0.4, 4);
    run(m, 1, input({ forward: 1, sprint: true }), s);
    expect(m.speed).toBeCloseTo(1.0, 4);
  });

  it('accelerates and stops quickly (τ ≈ 0.08 s)', () => {
    const s = settings({ collision: false, userScale: 0.1 });
    const m = make(field(() => 10), [0, 0, 0], 0, s);
    run(m, 0.08, input({ forward: 1 }), s, 0.001);
    expect(m.speed / 0.4).toBeGreaterThan(0.55);
    expect(m.speed / 0.4).toBeLessThan(0.7);
    run(m, 1, input({ forward: 1 }), s);
    run(m, 0.3, NO_INPUT, s);
    expect(m.speed / 0.4).toBeLessThan(0.05);
    run(m, 1, NO_INPUT, s);
    expect(m.speed).toBe(0);
  });

  it('pitch is clamped to ±89°, look direction matches yaw/pitch', () => {
    const m = new FlightModel(field(() => 1));
    m.look(0, 10);
    expect(m.pitch).toBeCloseTo(MAX_PITCH, 12);
    m.look(0, -20);
    expect(m.pitch).toBeCloseTo(-MAX_PITCH, 12);
    m.setDirection(1, 0, 0);
    expect(m.yaw).toBeCloseTo(-Math.PI / 2, 12);
    const d = m.direction();
    expect(d[0]).toBeCloseTo(1, 12);
    m.setDirection(0, 1, -1);
    expect(m.pitch).toBeCloseTo(Math.PI / 4, 12);
    expect(m.direction()[2]).toBeLessThan(0);
    // straight up keeps the current yaw and is clamped
    m.yaw = 1.2;
    m.setDirection(0, 1, 0);
    expect(m.yaw).toBe(1.2);
    expect(m.pitch).toBeCloseTo(MAX_PITCH, 12);
  });
});

describe('flight: collision', () => {
  it('cannot pass through a wall at high speed (large dt, sprint)', () => {
    const s = settings({ userScale: 1 }); // r = 0.3 m, sprint speed 10 m/s
    const f = wallX(1);
    const m = make(f, [0, 0, 0], YAW_PX, s);
    for (let i = 0; i < 60; i++) {
      m.update(0.1, input({ forward: 1, sprint: true }), s);
      expect(f.free(...m.pos)).toBeGreaterThan(m.radius * 0.9);
    }
    expect(m.pos[0]).toBeGreaterThan(1 - m.radius * 1.05);
    expect(m.pos[0]).toBeLessThan(1 - m.radius * 0.95);
  });

  it('cannot tunnel through a 1 mm membrane-thin solid slab', () => {
    for (const scale of [1, 0.05, 0.002]) {
      const s = settings({ userScale: scale });
      const f = slabX(1, 0.001);
      const m = make(f, [1 - 20 * scale, 0, 0], YAW_PX, s);
      for (let i = 0; i < 200; i++) {
        m.update(0.1, input({ forward: 1, sprint: true }), s);
        expect(m.pos[0]).toBeLessThan(1);
      }
      expect(f.free(...m.pos)).toBeGreaterThan(m.radius * 0.9);
    }
  });

  it('slides along a wall instead of stopping', () => {
    const s = settings({ userScale: 0.2 }); // speed 0.8 m/s, r = 0.06
    const f = wallX(0.3);
    const m = make(f, [0, 0, 0], -Math.PI / 4, s); // forward = (+0.707, 0, −0.707)
    let touched = false;
    run(m, 3, input({ forward: 1 }), s, 1 / 60, () => { touched ||= m.contact; });
    expect(touched).toBe(true);
    expect(m.pos[0]).toBeCloseTo(0.3 - m.radius, 2);
    expect(m.pos[2]).toBeLessThan(-1.4); // kept moving along the wall
    expect(m.speed).toBeGreaterThan(0.8 * Math.SQRT1_2 * 0.95);
    expect(m.speed).toBeLessThan(0.8 * Math.SQRT1_2 * 1.05);
  });

  it('handles a concave corner (two walls)', () => {
    const s = settings({ userScale: 0.2 });
    const f = field((x, _y, z) => Math.min(0.5 - x, z + 0.5)); // walls x = 0.5 and z = −0.5
    const m = make(f, [0, 0, 0], -Math.PI / 4, s);
    run(m, 4, input({ forward: 1, sprint: true }), s, 1 / 30, () => {
      expect(f.free(...m.pos)).toBeGreaterThan(m.radius * 0.85);
    });
    expect(m.pos[0]).toBeCloseTo(0.5 - m.radius, 2);
    expect(m.pos[2]).toBeCloseTo(-0.5 + m.radius, 2);
    expect(Math.abs(m.pos[1])).toBeLessThan(1e-6); // no drift along the crease
    expect(m.speed).toBeLessThan(0.05);
  });

  it('slides along a tilted crease (V-groove) and never penetrates either wall', () => {
    const n = (v: number[]) => { const l = Math.hypot(v[0], v[1], v[2]); return v.map((c) => c / l); };
    const n1 = n([1, 0.3, 0.2]), n2 = n([-0.2, 0.25, -1]);
    const d = (p: number[], q: number[]) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    const f = field((x, y, z) => Math.min(0.5 - d([x, y, z], n1), 0.5 - d([x, y, z], n2)));
    const s = settings({ userScale: 0.2 });
    const m = make(f, [0, 0, 0], -Math.PI / 4, s);
    run(m, 6, input({ forward: 1, sprint: true }), s, 1 / 30, () => {
      expect(f.free(...m.pos)).toBeGreaterThan(m.radius * 0.9);
    });
    // crease direction c = n1 × n2; the observer ends up moving along it
    const c = n([n1[1] * n2[2] - n1[2] * n2[1], n1[2] * n2[0] - n1[0] * n2[2], n1[0] * n2[1] - n1[1] * n2[0]]);
    const p0 = [...m.pos];
    run(m, 1, input({ forward: 1, sprint: true }), s, 1 / 30);
    const moved = [m.pos[0] - p0[0], m.pos[1] - p0[1], m.pos[2] - p0[2]];
    expect(Math.hypot(moved[0], moved[1], moved[2])).toBeGreaterThan(0.3);
    expect(Math.abs(d(n(moved), c))).toBeGreaterThan(0.999);
  });

  it('collision off: free flight through walls', () => {
    const s = settings({ collision: false, userScale: 0.2 });
    const f = wallX(0.3);
    const m = make(f, [0, 0, 0], YAW_PX, s);
    run(m, 1, input({ forward: 1 }), s);
    expect(m.pos[0]).toBeGreaterThan(0.6);
    expect(f.calls).toBe(0); // no queries needed without collision and auto-scale
  });

  it('starting inside a solid does not trap the observer; collision resumes once clear', () => {
    const s = settings({ userScale: 0.1 });
    const f = wallX(0);
    const m = make(f, [0.2, 0, 0], YAW_PX, s); // 20 cm deep inside the solid
    expect(m.ghost).toBe(true);
    run(m, 2, input({ forward: -1 }), s); // fly backward, out of the solid
    expect(m.pos[0]).toBeLessThan(-m.radius);
    expect(m.ghost).toBe(false);
    run(m, 3, input({ forward: 1, sprint: true }), s); // try to re-enter: blocked
    expect(f.free(...m.pos)).toBeGreaterThan(m.radius * 0.9);
  });

  it('re-enabling collision next to a wall pushes out (fixed scale) or shrinks to fit (auto-scale)', () => {
    const f = wallX(0);
    const fixed = settings({ userScale: 0.1 });
    const a = make(f, [-0.01, 0, 0], 0, settings({ collision: false, userScale: 0.1 }));
    a.update(1 / 60, NO_INPUT, fixed);
    expect(a.scale).toBeCloseTo(0.1, 9);
    expect(f.free(...a.pos)).toBeGreaterThan(a.radius * 0.95);

    const auto = settings({ userScale: 0.1, autoScale: true });
    const b = make(f, [-0.01, 0, 0], 0, settings({ collision: false, userScale: 0.1 }));
    b.scale = 0.1;
    b.update(1 / 60, NO_INPUT, auto);
    expect(b.pos[0]).toBeCloseTo(-0.01, 12);
    expect(b.radius).toBeLessThanOrEqual(0.01);
  });

  it('keeps distance-field queries per frame bounded', () => {
    const s = settings({ userScale: 1 });
    const f = field((x, _y, z) => Math.min(0.5 - x, z + 0.5));
    const m = make(f, [0, 0, 0], -Math.PI / 4, s);
    let worst = 0;
    run(m, 3, input({ forward: 1, sprint: true }), s, 0.1, () => { worst = Math.max(worst, m.queries); });
    expect(worst).toBeLessThanOrEqual(m.params.maxQueries);
    const m2 = make(f, [0, 0, 0], Math.PI, s); // open space, moving away from walls
    run(m2, 0.5, input({ forward: 1 }), s, 1 / 60, () => { worst = Math.max(worst, m2.queries); });
    expect(m2.queries).toBeLessThanOrEqual(3);
  });

  it('sliding along a wall reuses the contact normal (few queries per frame)', () => {
    const s = settings({ userScale: 0.2, autoScale: true });
    const f = field((x, y) => 0.3 - Math.hypot(x, y)); // inside a 30 cm tube along z
    const m = make(f, [0, 0, 0], 0.4, s); // drifting into the wall, looking along the tube
    run(m, 2, input({ forward: 1 }), s);
    let q = 0, contacts = 0;
    run(m, 2, input({ forward: 1 }), s, 1 / 60, () => { q += m.queries; contacts += m.contact ? 1 : 0; });
    expect(contacts).toBeGreaterThan(100); // sliding the whole time
    expect(q / 120).toBeLessThan(6); // ≈ 4: a fresh 6-query gradient only every ~0.5 r of travel (was 11)
    expect(f.free(...m.pos)).toBeGreaterThan(m.radius * 0.95);
  });

  it('caches the clearance between frames; invalidate() forces a fresh query', () => {
    const s = settings({ userScale: 0.1 });
    const f = field(() => 10);
    const m = make(f, [0, 0, 0], 0, s);
    run(m, 0.5, input({ forward: 1 }), s);
    expect(m.queries).toBe(1); // only the substep: the frame start reuses the last sweep's value
    m.invalidate();
    m.update(1 / 60, input({ forward: 1 }), s);
    expect(m.queries).toBe(2);
  });

  it('stops collision work when a frame runs over its time budget', () => {
    let t = 0;
    const slow = field((x) => { t += 1; return 0.3 - x; }); // every query "costs" 1 ms on the fake clock
    const m = new FlightModel(slow, { timeBudgetMs: 3 }, () => t);
    const s = settings({ userScale: 1 });
    m.place([0, 0, 0], [1, 0, 0], 1, s);
    m.update(0.1, input({ forward: 1, sprint: true }), s);
    expect(m.queries).toBeLessThanOrEqual(12); // instead of up to 80
    expect(slow.free(...m.pos)).toBeGreaterThan(m.radius * 0.9);
  });

  it('works against a compiled SDF scene (real evaluator)', () => {
    // free space = a capsule-shaped corridor carved out of a solid block
    const solid = compile(S.subtract(S.box([0, 0, 0], [1, 1, 1]), S.capsule([0, 0, 0.6], [0, 0, -0.6], 0.05)), {
      tissue: () => 0, label: () => 0,
    });
    const f = field((x, y, z) => evalD(solid, x, y, z));
    const s = settings({ userScale: 0.1, autoScale: true });
    const m = make(f, [0, 0, 0.3], 0.15, s); // slightly off-axis heading: grazes the corridor wall
    run(m, 6, input({ forward: 1, sprint: true }), s, 1 / 60, () => {
      expect(f.free(...m.pos)).toBeGreaterThan(0);
    });
    expect(m.pos[2]).toBeLessThan(0.2);
  });
});

describe('flight: scale', () => {
  it('auto-scale shrinks inside a narrow tube and grows back outside', () => {
    const f = roomAndTube();
    const s = settings({ userScale: 0.1, autoScale: true });
    const m = make(f, [0, 0, 0.5], 0, s); // facing −Z, straight at the tube mouth
    expect(m.scale).toBeCloseTo(0.1, 9);
    let t = 0;
    while (m.pos[2] > -0.05 && t < 20) { m.update(1 / 60, input({ forward: 1, sprint: true }), s); t += 1 / 60; }
    expect(m.pos[2]).toBeLessThan(-0.05); // got into the tube
    run(m, 0.5, input({ forward: 1 }), s);
    expect(m.scale).toBeGreaterThan(0.8 * TUBE_R * 0.85);
    expect(m.scale).toBeLessThan(0.8 * TUBE_R * 1.02);
    expect(Math.hypot(m.pos[0], m.pos[1]) + m.radius).toBeLessThan(TUBE_R);
    expect(m.speed).toBeCloseTo(4 * m.scale, 3);

    // turn around and fly back out into the room
    m.yaw = Math.PI;
    t = 0;
    while (m.pos[2] < 0.4 && t < 30) { m.update(1 / 60, input({ forward: 1, sprint: true }), s); t += 1 / 60; }
    expect(m.pos[2]).toBeGreaterThanOrEqual(0.4);
    run(m, 3, NO_INPUT, s);
    expect(m.scale / 0.1).toBeCloseTo(1, 3);
  });

  it('auto-scale never exceeds the user scale and approaching a wall zooms in smoothly', () => {
    const f = wallX(0.5);
    const s = settings({ userScale: 0.05, autoScale: true });
    const m = make(f, [0, 0, 0], YAW_PX, s);
    let prev = m.scale, maxJump = 1;
    run(m, 3, input({ forward: 1 }), s, 1 / 60, () => {
      expect(m.scale).toBeLessThanOrEqual(0.05);
      maxJump = Math.max(maxJump, prev / m.scale);
      prev = m.scale;
      expect(f.free(...m.pos)).toBeGreaterThan(m.radius * 0.9);
    });
    expect(m.scale).toBeLessThan(0.005);
    expect(maxJump).toBeLessThan(1.25); // per-frame change stays gentle
    run(m, 30, input({ forward: 1, sprint: true }), s);
    expect(m.scale).toBeCloseTo(MIN_SCALE, 9);
    expect(f.free(...m.pos)).toBeGreaterThan(0);
  });

  it('gliding along a tube wall keeps the size: the observer slides instead of zooming in', () => {
    // 2 cm tube along z; fly along it looking down the tube but drifting 10° toward the wall
    const R = 0.02;
    const f = field((x, y) => R - Math.hypot(x, y));
    const s = settings({ userScale: 0.25, autoScale: true });
    const m = make(f, [0, 0, 0], 0, s);
    const start = m.scale;
    expect(start).toBeCloseTo(0.8 * R, 9);
    m.yaw = (10 * Math.PI) / 180; // forward = (−sin, 0, −cos): drifts toward −x
    let touched = false;
    run(m, 3, input({ forward: 1 }), s, 1 / 60, () => { touched ||= m.contact; });
    expect(touched).toBe(true); // reached the wall and slides
    expect(m.scale).toBeGreaterThan(start * 0.5);
    expect(m.pos[2]).toBeLessThan(-0.15); // kept going down the tube (≈ 64 mm/s)
    expect(f.free(...m.pos)).toBeGreaterThan(m.radius * 0.9);
    // Minecraft-style vertical input (full Shift while the tube is only slightly sloped) also glides
    const m2 = make(f, [0, 0, 0], 0, s);
    m2.pitch = -0.2;
    run(m2, 3, input({ forward: 1, up: -0.25 }), s);
    expect(m2.scale).toBeGreaterThan(start * 0.5);
  });

  it('W + Shift down a vertical tube (looking down it) bumps and slides, no zoom into the wall', () => {
    // 7 mm vertical tube (an oesophagus); Minecraft-style: W pushes horizontally into the wall
    const R = 0.007;
    const f = field((x, _y, z) => R - Math.hypot(x, z));
    const s = settings({ userScale: 0.002, autoScale: true });
    const m = make(f, [0, 1, 0], 0.3, s);
    m.pitch = (-80 * Math.PI) / 180;
    const start = m.scale;
    let touched = false;
    run(m, 4, input({ forward: 1, up: -1 }), s, 1 / 60, () => {
      touched ||= m.contact;
      expect(f.free(...m.pos)).toBeGreaterThan(m.radius * 0.9);
    });
    expect(touched).toBe(true);
    expect(m.scale).toBeGreaterThan(start * 0.7); // was: endless zoom down to 5 µm
    expect(m.pos[1]).toBeLessThan(1 - 0.02); // kept descending (≈ 8 mm/s)
    // keys released: the coast does not chase the wall; at rest the size settles to 0.8·free
    const free0 = f.free(...m.pos);
    run(m, 2, NO_INPUT, s);
    expect(m.speed).toBe(0);
    expect(f.free(...m.pos)).toBeGreaterThan(free0 * 0.9);
    expect(m.scale / (0.8 * f.free(...m.pos))).toBeCloseTo(1, 2);
  });

  it('strafing or backing into a wall without looking at it bumps instead of zooming', () => {
    const s = settings({ userScale: 0.05, autoScale: true });
    for (const inp of [input({ right: 1 }), input({ forward: -1 }), input({ up: 1 })]) {
      // the wall is to the right / behind / above, the view looks elsewhere
      const f = inp.right ? wallX(0.2) : inp.forward ? field((_x, _y, z) => 0.2 - z) : field((_x, y) => 0.2 - y);
      const m = make(f, [0, 0, 0], 0, s);
      run(m, 3, inp, s);
      expect(m.contact || f.free(...m.pos) < m.radius * 1.01).toBe(true);
      expect(m.scale).toBeGreaterThan(0.05 * 0.7);
    }
  });

  it('sliding along a bumpy wall (inexact distance field) keeps the size, no creeping shrink', () => {
    // 0.2 mm bumps: push-out after a contact leaves the clearance slightly below r; shrinking to
    // fit that every frame used to creep the observer smaller and smaller along the wall
    const f = field((x, y, z) => 0.3 - x + 0.0002 * Math.sin(y * 200) * Math.sin(z * 160));
    const s = settings({ userScale: 0.01, autoScale: true });
    const m = make(f, [0.3 - 0.01, 0, 0], (-20 * Math.PI) / 180, s); // heading 20° into the wall, looking that way
    const start = m.scale;
    let touched = false;
    run(m, 6, input({ forward: 1, sprint: true }), s, 1 / 60, () => {
      touched ||= m.contact;
      expect(f.free(...m.pos)).toBeGreaterThan(m.radius * 0.9);
    });
    expect(touched).toBe(true);
    expect(m.scale).toBeGreaterThan(start * 0.97);
    expect(m.pos[2]).toBeLessThan(-0.4); // slid along at full speed
  });

  it('looking at the wall while drifting into it still zooms in (intended close-up)', () => {
    const R = 0.02;
    const f = field((x, y) => R - Math.hypot(x, y));
    const s = settings({ userScale: 0.25, autoScale: true });
    const m = make(f, [0, 0, 0], 0, s);
    m.setDirection(-1, 0, -0.2); // looking at the wall (−x), flying forward (horizontal) into it
    run(m, 3, input({ forward: 1 }), s);
    expect(m.scale).toBeLessThan(0.8 * R * 0.1);
    expect(f.free(...m.pos)).toBeGreaterThan(0);
  });

  it('collision off + auto-scale: the observer still reaches and crosses a wall', () => {
    const f = slabX(0.5, 0.004);
    const s = settings({ collision: false, autoScale: true, userScale: 0.25 });
    const m = make(f, [0, 0, 0], YAW_PX, s);
    let t = 0;
    while (m.pos[0] < 0.6 && t < 20) { m.update(1 / 60, input({ forward: 1 }), s); t += 1 / 60; }
    expect(m.pos[0]).toBeGreaterThanOrEqual(0.6);
    expect(t).toBeLessThan(6);
  });

  it('without auto-scale: effective follows the user scale but does not grow into walls', () => {
    const f = wallX(0.05);
    const s = settings({ userScale: 0.02 });
    const m = make(f, [0, 0, 0], 0, s);
    expect(m.scale).toBeCloseTo(0.02, 12);
    s.userScale = 0.4;
    run(m, 3, NO_INPUT, s);
    // fits: r = 0.3·scale ≤ free = 0.05
    expect(m.radius).toBeLessThanOrEqual(0.05);
    expect(m.scale).toBeGreaterThan(0.15);
    expect(m.pos[0]).toBeCloseTo(0, 12);
    s.userScale = 0.01;
    run(m, 1, NO_INPUT, s);
    expect(m.scale / 0.01).toBeCloseTo(1, 3);
  });

  it('place() ignores a malformed pose instead of producing NaN', () => {
    const s = settings({ collision: false });
    const m = make(field(() => 1), [1, 2, 3], 0.5, s);
    m.place([NaN, 0, 0], [Infinity, 0, 0], NaN, s);
    expect(m.pos).toEqual([1, 2, 3]);
    expect(m.yaw).toBe(0.5);
    expect(Number.isFinite(m.scale)).toBe(true);
    m.update(1 / 60, input({ forward: 1 }), s);
    expect(m.pos.every(Number.isFinite)).toBe(true);
  });

  it('place() fits the observer into a narrow cavity immediately', () => {
    const f = field((x, y) => 0.004 - Math.hypot(x, y)); // 4 mm tube along z
    const auto = settings({ userScale: 0.25, autoScale: true });
    const m = new FlightModel(f);
    m.place([0, 0, 0], [0, 0, -1], 0.25, auto);
    expect(m.scale).toBeCloseTo(0.8 * 0.004, 12);
    const fixed = settings({ userScale: 0.25 });
    m.place([0, 0, 0], [0, 0, -1], 0.25, fixed);
    expect(m.radius).toBeLessThan(0.004);
    expect(m.speed).toBe(0);
  });
});
