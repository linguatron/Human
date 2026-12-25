/** Loading screen, title screen, place titles: the parts that work without a DOM. */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { MODULES } from '../src/anatomy/modules';
import { buildAnatomy, type Anatomy } from '../src/anatomy/registry';
import { AppState } from '../src/app/state';
import { BUILTIN_POIS } from '../src/data/pois';
import { FIGURE_BOX, FIGURE_KINDS } from '../src/ui/figureFormat';
import { fitOverview, frontLayout, frontPose, frontTurn, frontView } from '../src/ui/frontCamera';
import { glue, groupName } from '../src/ui/format';
import { LOADING_FACTS } from '../src/ui/loadingFacts';
import { PLACE_GAP, PLACE_REPEAT, PlaceGate, placeWords } from '../src/ui/placeTitle';

let A: Anatomy;
beforeAll(() => { A = buildAnatomy(MODULES); }, 180_000);

describe('loading screen', () => {
  it('shows facts of the structure cards, word for word', () => {
    for (const f of LOADING_FACTS) {
      const l = A.labels.find((x) => x?.name === f.name && x.facts?.includes(f.text));
      expect(l, `${f.name}: ${f.text}`).toBeTruthy();
    }
  });

  it('keeps numbers with their units and short prepositions with their words', () => {
    const nb = '\u00a0';
    expect(glue('За одно сокращение выбрасывает около 70 мл крови — примерно 5 л в минуту.'))
      .toBe(`За${nb}одно сокращение выбрасывает около 70${nb}мл${nb}крови${nb}— примерно 5${nb}л${nb}в${nb}минуту.`);
    expect(glue('нерв у внутреннего слухового прохода')).toBe(`нерв у${nb}внутреннего слухового прохода`);
    for (const f of LOADING_FACTS) {
      expect(glue(f.text)).not.toMatch(/\d /);
      // (only the spaces change)
      expect(glue(f.text).replace(/\u00a0/g, ' ')).toBe(f.text.replace(/\u00a0/g, ' '));
    }
  });

  it('has a figure file that matches the format and stands on the floor', () => {
    const b = readFileSync(resolve(import.meta.dirname, '../public/ui/figure.bin'));
    const n = FIGURE_KINDS.map((_, i) => b.readUInt16LE(i * 2));
    expect(n.every((c) => c > 500)).toBe(true);
    const total = n.reduce((a, c) => a + c, 0);
    expect(b.length).toBe(16 + total * 8);
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n[0]; i++) {
      const y = FIGURE_BOX[1][0] + (b.readUInt16LE(16 + i * 8 + 2) / 65535) * (FIGURE_BOX[1][1] - FIGURE_BOX[1][0]);
      lo = Math.min(lo, y); hi = Math.max(hi, y);
    }
    expect(lo).toBeGreaterThan(-0.02);
    expect(lo).toBeLessThan(0.03);
    expect(hi).toBeGreaterThan(1.7);
    expect(hi).toBeLessThan(1.8);
  });
});

describe('title camera', () => {
  /** NDC of a world point (three.js 'YXZ' camera without roll). */
  const project = (aspect: number, turn: number, w: [number, number, number]) => {
    const { pos, yaw, pitch, fov } = frontPose(aspect, turn);
    const d = [w[0] - pos[0], w[1] - pos[1], w[2] - pos[2]];
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x = cy * d[0] - sy * d[2], z0 = sy * d[0] + cy * d[2];
    const y = cp * d[1] + sp * z0, z = -sp * d[1] + cp * z0;
    const t = Math.tan((fov * Math.PI) / 360);
    return [x / (-z * t * aspect), y / (-z * t)];
  };

  it('keeps the whole body beside the menu at every angle of the swing', () => {
    for (const aspect of [1.33, 1.6, 16 / 9, 2.2]) for (let t = 0; t < 80; t += 2) {
      const turn = frontTurn(t);
      const head = project(aspect, turn, [0, 1.76, 0.02]), feet = project(aspect, turn, [0, 0, 0.05]);
      const arm = project(aspect, turn, [-0.33, 0.9, 0]), arm2 = project(aspect, turn, [0.33, 0.9, 0]);
      expect(head[1]).toBeLessThan(0.93);
      expect(feet[1]).toBeGreaterThan(-0.95);
      // (the menu takes the left third: NDC −1 … −0.3)
      expect(Math.min(arm[0], arm2[0], head[0], feet[0])).toBeGreaterThan(-0.12);
      expect(Math.max(arm[0], arm2[0])).toBeLessThan(0.99);
    }
  });

  it('puts the body into the upper half of a portrait screen', () => {
    for (const aspect of [0.46, 0.56, 0.75]) {
      const head = project(aspect, 0, [0, 1.76, 0.02]), feet = project(aspect, 0, [0, 0, 0.05]);
      expect(head[1]).toBeLessThan(0.98);
      expect(feet[1]).toBeGreaterThan(-0.02);
      expect(Math.abs(head[0])).toBeLessThan(0.1);
      expect(frontLayout(aspect).cx).toBe(0);
    }
  });

  it('keeps the feet above the name on a short phone (320 x 568: the name starts at 44 %)', () => {
    const feet = project(320 / 568, 0, [0, 0, 0.05]);
    expect((1 - feet[1]) / 2).toBeLessThan(0.445);
  });

  it('starts the flight farther away on a portrait screen, on the same line of sight', () => {
    const o = { pos: [0.66, 1.02, 1.52] as [number, number, number], look: [0, 0.87, 0.01] as [number, number, number] };
    expect(fitOverview(o, 16 / 9)).toBe(o);
    const p = fitOverview(o, 375 / 812).pos, d = (q: number[]) => Math.hypot(q[0], q[1] - 0.87, q[2] - 0.01);
    // the body (1.75 m) takes less than half of the height through the flight's 70° lens
    expect(1.75 / (2 * d(p) * Math.tan((35 * Math.PI) / 180))).toBeLessThan(0.46);
    expect(p[0] / d(p)).toBeCloseTo(o.pos[0] / d(o.pos), 6);
  });

  it('is a teleport target too: the way back to the menu ends in its first pose', () => {
    for (const aspect of [0.46, 1.6]) {
      const { pos, look } = frontView(aspect), p = frontPose(aspect, 0);
      const d = [look[0] - pos[0], look[1] - pos[1], look[2] - pos[2]];
      expect(pos).toEqual(p.pos);
      expect(Math.atan2(-d[0], -d[2])).toBeCloseTo(p.yaw, 9);
      expect(Math.asin(d[1])).toBeCloseTo(p.pitch, 9);
    }
  });

  it('starts the swing from rest', () => {
    expect(frontTurn(-1)).toBeCloseTo(0, 9);
    expect(frontTurn(0)).toBe(0);
    expect(Math.abs(frontTurn(0.5))).toBeLessThan(0.002);
  });
});

describe('place titles', () => {
  /** Runs the gate at 10 Hz: [name, seconds, quiet]…; returns what was announced and when. */
  const run = (steps: [string | null, number, boolean?][], g = new PlaceGate(), t0 = 100) => {
    const out: [string, number][] = [];
    let t = t0;
    for (const [name, dur, quiet] of steps) {
      for (const end = t + dur; t < end - 1e-6; t += 0.1) {
        const s = g.step(t, name, !!quiet);
        if (s) out.push([s, +(t - t0).toFixed(1)]);
      }
    }
    return { out, g, t };
  };

  it('announces a name that stands for a second, once', () => {
    const { out } = run([['Трахея', 20]]);
    expect(out.map((x) => x[0])).toEqual(['Трахея']);
    expect(out[0][1]).toBeGreaterThanOrEqual(1);
    expect(out[0][1]).toBeLessThan(1.2);
  });

  it('ignores names passed in less than a second', () => {
    expect(run([['Трахея', 0.6], ['Гортань', 0.6], [null, 3]]).out).toEqual([]);
  });

  it('keeps a distance between two titles and does not repeat a place within a minute', () => {
    const { out } = run([['Трахея', 2], ['Правый главный бронх', 10], ['Трахея', 10], ['Гортань', PLACE_REPEAT], ['Трахея', 5]]);
    expect(out.map((x) => x[0])).toEqual(['Трахея', 'Правый главный бронх', 'Гортань', 'Трахея']);
    expect(out[1][1] - out[0][1]).toBeGreaterThanOrEqual(PLACE_GAP - 1e-6);
  });

  it('stays silent under a dialog, a tour, a quiz — also afterwards, for the place entered then', () => {
    expect(run([['Трахея', 5, true], ['Трахея', 10], ['Гортань', 10]]).out.map((x) => x[0])).toEqual(['Гортань']);
  });

  it('names the place a teleport point shows, not the camera', () => {
    const camera = /снаружи|изнутри|вблизи|сверху|снизу|сзади|в профиль|целиком|крупным планом|(^|\s)вид\s|^Внутри|обзор|рентген|без кожи/i;
    let views = 0;
    for (const p of [...BUILTIN_POIS, ...A.pois]) {
      const w = placeWords(p.name, groupName(p.group));
      // a view of the whole body from some side: the small toast
      if (!w) { views++; expect(p.name).toMatch(/^(Вид|Обзор|Рентген)/); continue; }
      expect(w.name, p.name).not.toMatch(camera);
      expect(`${w.kicker} ${w.sub}`.replace(/^Снаружи /, ''), p.name).not.toMatch(camera);
      expect(w.name.length, p.name).toBeGreaterThan(1);
      expect(w.name.length, p.name).toBeLessThan(50);
      expect(w.name[0], p.name).toBe(w.name[0].toUpperCase());
      expect(w.kicker, p.name).not.toBe(w.name);
    }
    expect(views).toBe(4);
    expect(placeWords('Лицо крупным планом', 'Снаружи')).toEqual({ kicker: 'Снаружи', name: 'Лицо', sub: '' });
    expect(placeWords('Сердце: левый желудочек', 'Сердце и сосуды')).toEqual({ kicker: 'Сердце', name: 'Левый желудочек', sub: '' });
    expect(placeWords('Тонкая кишка (тощая)', 'Пищеварительная система')).toEqual({ kicker: 'Пищеварительная система', name: 'Тонкая кишка', sub: 'тощая' });
  });

  it('leaves the names of the structures as they are', () => {
    // (flying into a hollow announces the label's own name)
    const cut = A.labels.filter((l) => l?.name && !/^[^:(]{2,30}: /.test(l.name) && !/\)$/.test(l.name) && placeWords(l.name, '')?.name !== l.name).map((l) => l!.name);
    expect(cut).toEqual([]);
  });

  it('does not add a second title to a teleport arrival', () => {
    const g = new PlaceGate();
    g.arrive(100);
    const { out } = run([['Левый желудочек', 12], ['Аортальный клапан', 5]], g);
    expect(out.map((x) => x[0])).toEqual(['Аортальный клапан']);
  });
});

describe('«Показатели»', () => {
  it('is off by default and kept with the settings', () => {
    const store = new Map<string, string>();
    const g = globalThis as unknown as { localStorage?: unknown };
    const had = g.localStorage;
    g.localStorage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => { store.set(k, v); } };
    try {
      const a = new AppState();
      a.load();
      expect(a.stats).toBe(false);
      a.set('stats', true);
      a.save();
      const b = new AppState();
      b.load();
      expect(b.stats).toBe(true);
    } finally {
      g.localStorage = had;
    }
  });
});
